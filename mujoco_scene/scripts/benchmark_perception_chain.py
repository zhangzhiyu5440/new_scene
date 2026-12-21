#!/usr/bin/env python3
"""Measure the live per-pick segmentation + GraspGen chain.

The offline source run predicts grasps for all eight instances in one request
(needed to build the replay), but a live pipeline only needs the next target
parcel.  This script captures the feed scene once and sends one request per
pick with ``predict_all_instances=False`` for that pick's instance rank, with
``reuse_frame_observation=False`` so each request pays the segmentation pass
while replaying the captured RGB-D frame.  It writes ``perception_chain_test.csv`` for
``make_maxspeed_gantt.py`` (``new_frame_warm`` and ``cold_first`` rows).

Run with the configured GraspGen Python and export GRASP_SEGMENTATION_BACKEND,
YOLOE26_PYTHON and YOLOE26_CHECKPOINT before invoking this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG.parent / "source"))

import run_perception_source as rps  # noqa: E402


def request_payload(rgb, depth, boxes, sha, out_dir, rank, num_grasps):
    world = json.loads((rps.PLANNING / "planning_world.json").read_text())
    return dict(
        id=f"chain_rank_{rank}",
        rgb=str(rgb),
        depth_npy=str(depth),
        camera_params=rps.CAMERA_PARAMS,
        camera_to_robot=rps.CAMERA_TO_ROBOT,
        out_dir=str(out_dir),
        workspace_bounds_robot_m=rps.WORKSPACE,
        static_exclusion_boxes_robot_m=[
            dict(name=row["name"], center=row["center"],
                 dimensions=row["dimensions"],
                 quaternion_wxyz=row["quaternion_wxyz"])
            for row in world
        ],
        static_surface_tolerance_m=0.002,
        robot_exclusion_boxes_robot_m=boxes,
        robot_self_filter_urdf_sha256=sha,
        robot_self_filter_source="URDF bounds and measured robot joints",
        grasp_input_mode="official-filtered-batch",
        stable_point_sampling=True,
        preserve_original_grasps=True,
        predict_all_instances=False,
        instance_rank=int(rank),
        num_grasps=int(num_grasps),
        max_candidates=64,
        max_grasp_width_m=0.128,
        model_instance_batch_size=2,
        reuse_frame_observation=False,
        seed=42,
        timeout=600,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path,
                        default=PKG / "runs/perception_source_yoloe26_compat_g512")
    parser.add_argument("--out", type=Path,
                        default=PKG / "runs/perception_chain_local.csv")
    parser.add_argument("--num-grasps", type=int, default=512)
    parser.add_argument("--instance-rank", type=int,
                        help="Measure the same ranked instance for every request.")
    parser.add_argument("--requests", type=int, default=8)
    args = parser.parse_args(argv)
    if args.requests < 2:
        parser.error("--requests must be at least two")
    if args.instance_rank is not None and args.instance_rank < 0:
        parser.error("--instance-rank must be non-negative")
    if args.instance_rank is None and args.requests != 8:
        parser.error("--requests requires --instance-rank when different from eight")
    os.environ.setdefault("P1_GRASPGEN_PYTHON", sys.executable)
    os.environ.setdefault("P1_GRASPGEN_REPO", str(PKG.parent / "third_party/GraspGen"))
    with tempfile.TemporaryDirectory(prefix="new-scene-perception-") as directory:
        return benchmark(args, Path(directory))


def benchmark(args, capture):
    from isaaclab_pipeline.grasp_worker_client import GraspWorker
    rgb, depth, arm_q, poses = rps.capture_scene(capture)
    boxes, sha = rps.self_filter_boxes(arm_q)
    if args.instance_rank is not None:
        ranks = [args.instance_rank] * args.requests
    else:
        sequence = json.loads((args.source_run / "sequence.json").read_text())["cycles"]
        ranks = [min(int(cycle["target"].get("instance_rank", 0)), 7) for cycle in sequence]
        if len(ranks) != 8:
            raise RuntimeError(f"source run has {len(ranks)} cycles, expected 8")

    worker_dir = capture / "worker"
    worker_dir.mkdir()
    rows = []
    worker = None
    try:
        worker = GraspWorker(worker_dir)
        worker.request_timeout = 600
        for index, rank in enumerate(ranks):
            out_dir = capture / f"request_{index:02d}"
            request = request_payload(rgb, depth, boxes, sha, out_dir, rank,
                                      args.num_grasps)
            request["id"] = f"chain_request_{index}"
            started = time.perf_counter()
            response = worker.request(request, retry=False)
            wall = time.perf_counter() - started
            timings = response["metadata"]["timings"]
            sam = timings["sam_report"]
            # Audit the selected mask against the simulated scene after timing.
            # The reference poses are never supplied to the perception worker.
            association = rps.instance_map(out_dir, poses).get(0)
            rows.append(dict(
                pick=index + 1,
                instance_rank=rank,
                associated_parcel=association["parcel"] if association else None,
                parcel_centroid_distance_m=association["distance_m"] if association else None,
                grasp_candidates=int(response["metadata"]["retained_candidates"]),
                distinct_instances=int(response["metadata"]["distinct_instance_count"]),
                backend=response["metadata"].get("segmentation_backend", "sam3"),
                segmentation_bridge_s=float(sam.get("sam_bridge_wall_s", 0.0)),
                segmentation_model_s=float(sam.get("model_inference_s", 0.0)),
                graspgen_s=float(timings.get("graspgen_inference_synchronized_wall_s", 0.0)),
                observation_prepare_s=float(timings.get("observation_prepare_wall_s", 0.0)),
                end_to_end_s=float(timings.get("end_to_end_wall_s", 0.0)),
                wall_s=wall,
            ))
            print(json.dumps(rows[-1]), flush=True)
    except Exception:
        log = worker_dir / "grasp_worker.log"
        if log.is_file():
            print(log.read_text(), file=sys.stderr)
        raise
    finally:
        if worker is not None:
            worker.close()

    backend = rows[0]["backend"]
    warm = rows[1:] if len(rows) > 1 else rows
    median = lambda key: statistics.median(row[key] for row in warm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "sam3_s", "graspgen_s", "other_s",
                         "end_to_end_s", "segmentation_model_s", "backend",
                         "picks", "note"])
        writer.writerow([
            "cold_first", f"{rows[0]['segmentation_bridge_s']:.4f}",
            f"{rows[0]['graspgen_s']:.4f}",
            f"{max(0.0, rows[0]['end_to_end_s']-rows[0]['segmentation_bridge_s']-rows[0]['graspgen_s']):.4f}",
            f"{rows[0]['end_to_end_s']:.4f}",
            f"{rows[0]['segmentation_model_s']:.4f}", backend, 1,
            "first request after worker start"])
        writer.writerow([
            "new_frame_warm", f"{median('segmentation_bridge_s'):.4f}",
            f"{median('graspgen_s'):.4f}",
            f"{max(0.0, median('end_to_end_s')-median('segmentation_bridge_s')-median('graspgen_s')):.4f}",
            f"{median('end_to_end_s'):.4f}",
            f"{median('segmentation_model_s'):.4f}", backend, len(warm),
            "per-pick single-instance median (same RGB-D capture, no observation cache)"])
    report = dict(
        frames=rows,
        warm_stats_s={
            key: {name: float(np.percentile([row[key] for row in warm], q))
                  for name, q in (("p50", 50), ("p95", 95), ("max", 100))}
            for key in warm[0] if key.endswith("_s")
        },
    )
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(
        out=str(args.out.resolve()), backend=backend, picks=len(rows),
        cold_first_s=round(rows[0]["end_to_end_s"], 4),
        warm_median_s=round(median("end_to_end_s"), 4),
        warm_graspgen_s=round(median("graspgen_s"), 4),
        warm_max_s=round(max(row["end_to_end_s"] for row in warm), 4)),
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
