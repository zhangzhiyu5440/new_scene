"""Time released GraspGenX on the reference cloud and a recorded parcel cloud."""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.utils.checkpoint_io import load_model_cfg


def synthetic_points():
    index = np.arange(3500, dtype=np.float32)
    z = np.float32(0.08) * (2 * (index + 0.5) / 3500 - 1)
    angle = np.float32(2.39996323) * index
    radius = np.float32(0.04) * np.sqrt(np.maximum(0, 1 - z * z))
    return np.stack((radius * np.cos(angle), radius * np.sin(angle), z), axis=1)


def summary(samples):
    return {
        "mean": float(np.mean(samples)),
        "p50": float(np.median(samples)),
        "p95": float(np.quantile(samples, 0.95)),
        "max": float(np.max(samples)),
    }


def benchmark(sampler, cloud, warmup, repeats, expected, fast):
    if fast:
        def infer():
            out = sampler.native_runtime.infer(cloud, sampler._native_gripper)
            return out.grasps, out.confidence, out.ptv3_topology_overflow
    else:
        def infer():
            poses, scores, _ = sampler.sample(cloud, num_grasps=100)
            order = scores.argsort(descending=True)
            return poses[order], scores[order], None

    def validate(output):
        poses, scores, overflow = output
        if tuple(poses.shape) != (expected, 4, 4) or scores.numel() != expected:
            raise ValueError(f"Unexpected output shapes: {poses.shape}, {scores.shape}")
        if not (torch.isfinite(poses).all() and torch.isfinite(scores).all()):
            raise ValueError("Non-finite grasp output")
        if not (scores.flatten()[:-1] >= scores.flatten()[1:]).all():
            raise ValueError("Scores are not ranked")
        if overflow is not None and overflow.any():
            raise ValueError("PTV3 topology overflow")

    gpu_ms, wall_ms = [], []
    with torch.inference_mode():
        for _ in range(warmup):
            output = infer()
        torch.cuda.synchronize()
        validate(output)
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        for _ in range(repeats):
            t0 = time.perf_counter()
            start.record()
            output = infer()
            stop.record()
            stop.synchronize()
            wall_ms.append((time.perf_counter() - t0) * 1000)
            gpu_ms.append(start.elapsed_time(stop))
        validate(output)
    return dict(points=len(cloud), candidates=expected, repeats=repeats, warmup=warmup,
                cuda_elapsed_ms=summary(gpu_ms), synchronized_wall_ms=summary(wall_ms),
                first_score=float(output[1].flatten()[0].cpu()), samples_wall_ms=wall_ms,
                samples_cuda_ms=gpu_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--parcel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=60)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    torch.manual_seed(7)
    torch.set_num_threads(4)
    release = args.repo / "ext/graspgenx_checkpoints/release"
    cfg = load_model_cfg(release / "gen", release / "dis")
    cfg.diffusion.num_diffusion_iters_eval = 20
    parcel = np.load(args.parcel, allow_pickle=False).reshape(-1, 2048, 3)[0]
    inputs = [("synthetic", "robotiq_2f_85", synthetic_points()),
              ("parcel", "robotiq_2f_140", parcel)]
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                  backend="native_tensorrt" if args.fast else "pytorch_eager",
                  ddpm_steps=20, samples={})
    if args.fast:
        import tensorrt
        report["tensorrt"] = tensorrt.__version__
    model = None
    for name, gripper, points in inputs:
        sampler = GraspGenXSampler(cfg, gripper, str(args.repo / "assets"),
                                   use_fast_inference=args.fast, diffusion_grasps=100,
                                   obb_grasps=50, model=model)
        model = sampler.model
        cloud = torch.as_tensor(points.copy(), device="cuda", dtype=torch.float32)
        result = benchmark(sampler, cloud, args.warmup, args.repeats,
                           150 if args.fast else 100, args.fast)
        report["samples"][name] = dict(gripper=gripper, **result)
        print(name, result["cuda_elapsed_ms"], result["synchronized_wall_ms"], flush=True)
        runtime = sampler.native_runtime
    if runtime is not None:
        runtime.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
