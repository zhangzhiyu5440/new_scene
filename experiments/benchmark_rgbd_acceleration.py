"""Compare the deployed perception computation with experimental RGB-D paths."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
DEPLOYED = Path(__file__).resolve().parents[1]
GGX = Path(os.environ.get("GRASPGENX_ROOT", WORK / "GraspGenX")).resolve()
ARTIFACTS = Path(os.environ.get("GRASPGENX_ARTIFACTS", GGX / "cpp_runtime/artifacts/ddpm20-p3500-2048-1024-512-512")).resolve()
sys.path[:0] = [str(DEPLOYED / p) for p in ("source", "mujoco_scene/scripts", "third_party/GraspGen")]
sys.path.insert(0, str(GGX))
from isaaclab_pipeline import grasp_perception as pipeline
from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
from isaaclab_pipeline import grasp_sam_client
import benchmark_perception_chain as bench
import run_perception_source as sim

EXACT_BOXES = pipeline.points_inside_oriented_boxes
ORIGINAL_FILTER = pipeline.official_filter_cloud
ORIGINAL_SAMPLE = pipeline.stable_sample_cloud
DEV = "cuda:0"


def tight_boxes(points, boxes, margin_m=0.0):
    inside = np.zeros(len(points), dtype=bool)
    order = np.argsort(points[:, 0], kind="stable")
    sorted_x = points[order, 0]
    for box in boxes:
        center = np.asarray(box["center"], dtype=np.float64)
        dims = np.asarray(box["dimensions"], dtype=np.float64) * .5 + margin_m
        extent = np.abs(quat_wxyz_to_matrix(box["quaternion_wxyz"])) @ dims
        pad = 64 * np.finfo(float).eps * max(1., np.max(np.abs(center)), np.max(extent))
        low, high = center - extent - pad, center + extent + pad
        start = np.searchsorted(sorted_x, low[0], side="left")
        end = np.searchsorted(sorted_x, high[0], side="right")
        ids = order[start:end]
        yz = points[ids, 1:]
        ids = ids[(~inside[ids]) & np.all((yz >= low[1:]) & (yz <= high[1:]), axis=1)]
        if len(ids):
            inside[ids] |= EXACT_BOXES(points[ids], [box], margin_m)
    return inside


def compiled_boxes(boxes, margin):
    rows = []
    for box in boxes:
        center = np.asarray(box["center"], float)
        dims = np.asarray(box["dimensions"], float) * .5 + margin
        rotation = quat_wxyz_to_matrix(box["quaternion_wxyz"])
        extent = np.abs(rotation) @ dims
        extent += 64 * np.finfo(float).eps * max(1., np.max(np.abs(center)), np.max(extent))
        rows.append(np.r_[center, dims, rotation.ravel(), extent])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 18)


class CudaGeometry:
    def __init__(self):
        self.library = C.CDLL(str(WORK / "rgbd_cuda_geometry.so"))
        self.launch = self.library.ggx_filter_geometry
        pointer, integer = C.c_void_p, C.c_int
        self.launch.argtypes = ([pointer] + [integer] * 5 + [pointer, pointer, integer, integer]
                                + [pointer] * 4)
        self.launch.restype = integer
        self.key = None

    def prepare(self, depth, request):
        params = request["camera_params"]
        if params.get("depth_encoding") != "metric" or depth.dtype != np.float32:
            raise ValueError("The experimental CUDA path uses metric float32 depth")
        transform = request["camera_to_robot"]
        bounds = request["workspace_bounds_robot_m"]
        static = request.get("static_exclusion_boxes_robot_m", [])
        robot = request.get("robot_exclusion_boxes_robot_m", [])
        margin = request.get("static_surface_tolerance_m", .002)
        key = json.dumps([depth.shape, params, transform, bounds, static, robot, margin], sort_keys=True)
        if key != self.key:
            self.roi = pipeline.workspace_roi(depth.shape, params, transform, bounds)
            x, y, z, w = transform["quaternion_xyzw"]
            matrix = quat_wxyz_to_matrix((w, x, y, z))
            self.params = torch.as_tensor(np.r_[
                [params[k] for k in ("fx", "fy", "cx", "cy", "depth_scale")],
                matrix.ravel(), transform["translation_m"], bounds["min"], bounds["max"],
            ], device=DEV)
            self.boxes = torch.as_tensor(
                np.concatenate((compiled_boxes(static, margin), compiled_boxes(robot, .005))), device=DEV)
            self.static_count = len(static)
            x0, y0, x1, y1 = self.roi
            count = (x1 - x0) * (y1 - y0)
            self.camera = torch.empty((count, 3), dtype=torch.float64, device=DEV)
            self.robot = torch.empty_like(self.camera)
            self.states = torch.empty(count, dtype=torch.uint8, device=DEV)
            self.depth = torch.empty(depth.shape, dtype=torch.float32, device=DEV)
            self.key = key

        self.depth.copy_(torch.from_numpy(depth))
        x0, y0, x1, _ = self.roi
        pitch = x1 - x0
        error = self.launch(
            self.depth.data_ptr(), depth.shape[1], x0, y0, pitch, self.states.numel(),
            self.params.data_ptr(), self.boxes.data_ptr(), self.static_count, len(self.boxes),
            self.camera.data_ptr(), self.robot.data_ptr(), self.states.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if error:
            raise RuntimeError(f"RGB-D geometry CUDA launch failed: {error}")
        valid = torch.nonzero(self.states == 1, as_tuple=True)[0]
        points = torch.cat((self.camera[valid], self.robot[valid]), dim=1).cpu().numpy()
        ids = valid.cpu().numpy().astype(np.int32, copy=False)
        pixels = np.column_stack((x0 + ids % pitch, y0 + ids // pitch))
        removed = int(torch.count_nonzero(self.states == 2).item())
        return points[:, :3], points[:, 3:], pixels, removed, self.roi


class InlineYolo:
    """Benchmark using the production YOLO loader without file-based mask IPC."""
    backend = "yoloe26"

    def __init__(self):
        from cv2 import imread
        spec = importlib.util.spec_from_file_location("inline_yolo_worker", DEPLOYED / "yoloe26/worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.segmenter = module.Segmenter()
        self.read = imread
        self.stream = torch.cuda.Stream(device=DEV)
        self.ready = dict(pid=os.getpid())

    def segment(self, request):
        started = time.perf_counter()
        image = self.read(request["rgb"])
        if image is None:
            raise ValueError("Cannot read benchmark RGB image")
        yolo = self.segmenter
        with torch.cuda.stream(self.stream):
            result = yolo.model.predict(
                image, device=str(yolo.device), half=yolo.half, imgsz=yolo.imgsz,
                conf=yolo.confidence, retina_masks=True, verbose=False,
            )[0]
            if result.masks is None or not len(result.masks):
                raise ValueError("YOLOE-26 produced no accepted masks")
            masks = result.masks.data.bool()
            scores = result.boxes.conf.detach().float().cpu().numpy()
        self.stream.synchronize()
        return dict(masks=masks, scores=scores), dict(
            sam_bridge_wall_s=time.perf_counter() - started,
            model_inference_s=result.speed["inference"] / 1000,
        )

    def close(self):
        self.stream.synchronize()


def prepare_cuda(worker, request):
    future = worker.executor.submit(worker.sam.segment, request)
    started = time.perf_counter()
    depth = np.load(request["depth_npy"], allow_pickle=False)
    camera, robot, pixels, removed, roi = worker.cuda_geometry.prepare(depth, request)
    geometry_wall = time.perf_counter() - started
    instances, sam_times = future.result()
    raw_masks = instances["masks"]
    tensor_masks = raw_masks if isinstance(raw_masks, torch.Tensor) else None
    masks = tensor_masks if tensor_masks is not None else raw_masks.astype(bool)
    scores = np.asarray(instances["scores"], dtype=float).reshape(-1)
    object_points, indices, heights, support_rows = [], [], [], []
    use_gpu_masks = os.environ.get("GGX_GPU_MASK_REDUCTIONS") == "1"
    if use_gpu_masks:
        tensors = torch.as_tensor(masks.reshape(len(masks), -1), device=DEV)
        domain = torch.as_tensor(pixels[:, 1] * masks.shape[2] + pixels[:, 0], device=DEV)
        selected = tensors.index_select(1, domain)
        totals = tensors.sum(1, dtype=torch.int32)
        counts = selected.sum(1, dtype=torch.int32)
        supported = (counts >= 80) & (counts * 2 >= totals)
        valid_indices = torch.nonzero(supported, as_tuple=True)[0]
        chosen_masks = selected.index_select(0, valid_indices).cpu().numpy()
        total_cpu, count_cpu = torch.stack((totals, counts)).cpu().numpy()
        selected_indices = np.flatnonzero((count_cpu >= 80) & (count_cpu * 2 >= total_cpu))
        chosen_by_index = dict(zip(selected_indices, chosen_masks))
    if tensor_masks is not None:
        masks = tensor_masks.cpu().numpy()
    for index, mask in enumerate(masks):
        if use_gpu_masks:
            count, total = int(count_cpu[index]), int(total_cpu[index])
            support = dict(passed=count >= 80 and 2 * count >= total, foreground_points=count,
                           mask_pixels=total, foreground_fraction=count / max(1, total),
                           criterion="At least half of the observed mask has valid nonrobot workspace depth")
            chosen = chosen_by_index.get(index)
        else:
            chosen = mask[pixels[:, 1], pixels[:, 0]]
            support = pipeline.instance_geometry_support(mask, pixels)
        support_rows.append(dict(mask_index=index, **support))
        if support["passed"]:
            object_points.append(camera[chosen])
            indices.append(index)
            heights.append(float(np.quantile(robot[chosen, 2], .95)))
    if not indices:
        raise ValueError("No valid parcel after CUDA workspace filtering")
    distinct = pipeline.rank_distinct_instances(masks[indices], scores[indices], heights)
    return dict(masks=masks, sam_scores=scores, indices=indices, heights=heights,
                unique=distinct, instance_support=support_rows, object_points=object_points,
                points_camera=camera, points_robot=robot, pixels=pixels,
                robot_removed=removed, roi=roi, geometry_wall=geometry_wall,
                sam_timings=sam_times, source_request_id=request["id"])


class NativeSampler:
    def __init__(self, count):
        from graspgenx.fast_inference.cpp_runtime import NativeCppRuntime, NativeGripperEmbeddings
        self.cfg = SimpleNamespace(data=SimpleNamespace(num_points=2048))
        with np.load(ARTIFACTS / "robotiq_2f_140_embeddings.npz", allow_pickle=False) as data:
            self.gripper = NativeGripperEmbeddings(
                torch.as_tensor(data["generator_embedding"].reshape(-1), dtype=torch.float16, device=DEV),
                torch.as_tensor(data["discriminator_embedding"].reshape(-1), dtype=torch.float32, device=DEV),
                float(data["gripper_depth"]),
            )
        self.runtime = NativeCppRuntime(
            artifact_directory=ARTIFACTS,
            library_path=GGX / "graspgenx/fast_inference/lib/libgraspgenx_runtime.so",
            diffusion_grasps=count - 50, obb_grasps=50, device=DEV, seed=42,
        )
        self.last = None

    @staticmethod
    def run_inference_batch(inputs, model, *, num_grasps, topk_num_grasps, remove_outliers):
        if len(inputs) != 1 or num_grasps != model.runtime.grasp_count:
            raise ValueError("The experimental runtime accepts one parcel and a fixed candidate count")
        output = model.runtime.infer(torch.from_numpy(inputs[0]), model.gripper, seed=42, sequence_offset=0)
        model.last = output
        return [(output.grasps, output.confidence)]

    def validate(self):
        assert self.last.valid.all().item() and not self.last.ptv3_topology_overflow.any().item()
        assert torch.isfinite(self.last.grasps).all().item() and torch.isfinite(self.last.confidence).all().item()
        scores = self.last.confidence.flatten()
        assert (scores[:-1] >= scores[1:]).all().item()


def no_external_filter(cloud):
    return np.asarray(cloud, dtype=np.float32), dict(filter_wall_s=0., model_wall_s=0.)


def no_external_sample(cloud, count, seed):
    return cloud


def summarize(rows):
    keys = [key for key in rows[0] if key.endswith("_ms")]
    return {key: dict(p50=float(np.median([row[key] for row in rows])),
                      p95=float(np.quantile([row[key] for row in rows], .95)))
            for key in keys}


class MemoryOutput:
    """Keep candidate and observation arrays for a same-process planner."""
    def __init__(self):
        self.saved = {}

    def save_npz(self, filename, **data):
        self.saved[Path(filename).name] = data

    def save_npy(self, filename, array, **kwargs):
        self.saved[Path(filename).name] = array


class ModuleOverride:
    def __init__(self, base, **overrides):
        self.base = base
        self.overrides = overrides

    def __getattr__(self, name):
        if name in self.overrides:
            return self.overrides[name]
        return getattr(self.base, name)


def result_snapshot(out):
    with np.load(out / "observed_instances.npz", allow_pickle=False) as data:
        return {key: data[key] for key in ("pixels", "target_mask_index", "masks", "points_camera_m", "points_robot_m")}


def verify(reference, measured):
    for key in ("pixels", "target_mask_index", "masks"):
        np.testing.assert_array_equal(reference[key], measured[key], err_msg=key)
    return max(float(np.max(np.abs(reference[key] - measured[key]))) for key in ("points_camera_m", "points_robot_m"))


def run_case(worker, root, request, poses, name, geom_mode, filter_mode, candidate_count, warmups, repeats, reference):
    gpu = geom_mode == "gpu"
    worker.prepare_observation = (lambda r: prepare_cuda(worker, r)) if gpu else worker.normal_prepare
    optimized = geom_mode == "cpu_fast"
    pipeline.points_inside_oriented_boxes = tight_boxes if optimized else EXACT_BOXES
    os.environ["GRASP_SELF_FILTER_BROADPHASE"] = "1" if optimized else "0"
    os.environ["GRASP_POINT_FILTER_WORKERS"] = "4" if optimized or gpu else "1"
    pipeline.official_filter_cloud = no_external_filter if filter_mode == "native" else ORIGINAL_FILTER
    pipeline.stable_sample_cloud = no_external_sample if filter_mode == "native" else ORIGINAL_SAMPLE
    # Each request still decodes the same RGB file and reruns segmentation.
    # Reuse output paths only for the scratch debug files, not observations.
    out = root / name
    rows = []
    memory_output = None
    if os.environ.get("GGX_MEMORY_OUTPUT") == "1":
        memory_output = MemoryOutput()
        pipeline.np = ModuleOverride(np, savez=memory_output.save_npz, save=memory_output.save_npy)
        import cv2
        pipeline.cv2 = ModuleOverride(cv2, imwrite=lambda *a, **k: True)
    for index in range(warmups + repeats):
        payload = dict(request, id=f"{name}_{index}", out_dir=str(out), num_grasps=candidate_count)
        start = time.perf_counter()
        result = worker.process(payload)
        wall_ms = (time.perf_counter() - start) * 1000
        if isinstance(worker.model, NativeSampler):
            worker.model.validate()
        meta = result["metadata"]
        times = meta["timings"]
        expected = meta["retained_candidates"]
        if expected != candidate_count:
            raise RuntimeError(f"Expected {candidate_count} finite poses, got {expected}")
        row = dict(wall_ms=wall_ms, model_ms=1000 * times["graspgen_inference_synchronized_wall_s"],
                   segmentation_ipc_ms=1000 * times["sam_report"]["sam_bridge_wall_s"],
                   segmentation_inference_ms=1000 * times["sam_report"].get("model_inference_s", 0.),
                   observation_ms=1000 * times["observation_prepare_wall_s"],
                   geometry_ms=1000 * times["geometry_cpu_s"],
                   knn_filter_ms=1000 * times["graspgen_outlier_filter_wall_s"],
                   model_input_points=meta["model_input_points_per_instance"][0])
        if index >= warmups:
            rows.append(row)
    if memory_output is not None:
        arrays = memory_output.saved["grasp_predictions.npz"]
        assert arrays["poses_robot_m"].shape == (candidate_count, 4, 4)
        assert np.isfinite(arrays["poses_robot_m"]).all()
        assert np.isfinite(arrays["scores"]).all()
        # Persist just the final observation outside timing for the same audit.
        np.savez(out / "observed_instances.npz", **memory_output.saved["observed_instances.npz"])
    measured = result_snapshot(out)
    if reference is None:
        reference = measured
    difference_m = verify(reference, measured)
    association = sim.instance_map(out, poses).get(0)
    if association is None:
        raise ValueError(f"Selected mask in {name} could not be associated with a simulated parcel")
    report = dict(mode=name, geometry=geom_mode, filter=filter_mode,
                  candidate_count=candidate_count, associated_parcel=association["parcel"],
                  max_point_difference_m=difference_m,
                  selected_mask_sha256=hashlib.sha256(measured["masks"][int(measured["target_mask_index"])]).hexdigest(),
                  accepted_pixels_sha256=hashlib.sha256(measured["pixels"]).hexdigest(),
                  stats_ms=summarize(rows), frames=rows)
    print(json.dumps({k:v for k,v in report.items() if k != "frames"}), flush=True)
    return report, reference


def main():
    out = Path(sys.argv[1])
    warmups, repeats = 5, int(sys.argv[2]) if len(sys.argv) > 2 else 25
    cases = set(sys.argv[3:])
    torch.set_num_threads(4)
    if os.environ.get("GGX_SEGMENT_SHM") == "1":
        def masks_on_shm(*args, dir=None, **kwargs):
            return tempfile.TemporaryDirectory(*args, dir=dir or "/dev/shm", **kwargs)
        grasp_sam_client.tempfile = SimpleNamespace(TemporaryDirectory=masks_on_shm)
    with tempfile.TemporaryDirectory(prefix="rgbd-comparison-") as temp:
        tmp = Path(temp)
        rgb, depth, joints, poses = sim.capture_scene(tmp / "capture")
        boxes, sha = sim.self_filter_boxes(joints)
        request = bench.request_payload(rgb, depth, boxes, sha, tmp, 0, 512)
        worker = pipeline.GraspPerception()
        if os.environ.get("GGX_INLINE_YOLO") == "1":
            worker.sam.close()
            worker.sam = InlineYolo()
        worker.normal_prepare = worker.prepare_observation
        reference = None
        rows = []
        try:
            def measure(name, geometry, pfilter, n):
                nonlocal reference
                if not cases or name in cases:
                    row, reference = run_case(worker, tmp, request, poses, name, geometry,
                                              pfilter, n, warmups, repeats, reference)
                    rows.append(row)
                    save()
            def save():
                out.write_text(json.dumps(dict(
                    device=torch.cuda.get_device_name(), masks_model="YOLOE-26m FP16",
                    imgsz=int(os.environ.get("YOLOE26_IMGSZ", "1280")), warmups=warmups,
                    measured_requests=repeats, workflow="same MuJoCo frame on disk, PNG/NPZ mask IPC and normal output files",
                    gpu_mask_reductions=os.environ.get("GGX_GPU_MASK_REDUCTIONS") == "1",
                    mask_ipc_tmpfs=os.environ.get("GGX_SEGMENT_SHM") == "1",
                    inline_yolo=os.environ.get("GGX_INLINE_YOLO") == "1",
                    memory_output=os.environ.get("GGX_MEMORY_OUTPUT") == "1",
                    runs=rows), indent=2) + "\n")
            measure("original_512", "cpu", "legacy", 512)
            measure("cpu_geometry_original_512", "cpu_fast", "legacy", 512)
            worker.model = None
            torch.cuda.empty_cache()
            worker.cuda_geometry = CudaGeometry()
            for count in (512, 150):
                names = [f"cpu_geometry_x_{count}", f"gpu_geometry_x_{count}", f"gpu_geometry_x_native_filter_{count}"]
                if cases and not set(names) & cases:
                    continue
                worker.model = NativeSampler(count)
                worker.sampler_type = NativeSampler
                measure(names[0], "cpu_fast", "legacy", count)
                measure(names[1], "gpu", "legacy", count)
                measure(names[2], "gpu", "native", count)
                worker.model.runtime.close()
                worker.model = None
                torch.cuda.empty_cache()
        finally:
            worker.close()


if __name__ == "__main__":
    main()
