"""Replay a recorded parcel observation without invoking GPU models."""
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "source"), str(root / "mujoco_scene/scripts")]
import benchmark_perception_chain as bench
import run_perception_source as scene
from isaaclab_pipeline import grasp_perception as pipeline

scene_dir = root / "mujoco_scene/runs/perception_source_yoloe26_compat_g512/perception"
with np.load(scene_dir / "observed_instances.npz", allow_pickle=False) as obs:
    masks = np.array(obs["masks"], dtype=bool)
    scores = obs["sam_scores"]

model = mujoco.MjModel.from_xml_path(str(scene.PKG / "scene.xml"))
data = mujoco.MjData(model)
key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "authored_zero")
mujoco.mj_resetDataKeyframe(model, data, key)
mujoco.mj_forward(model, data)
for _ in range(500):
    mujoco.mj_step(model, data)
joints = {name: float(data.qpos[model.jnt_qposadr[
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]])
    for name in scene.ARM_JOINTS}
boxes, sha = scene.self_filter_boxes(joints)
request = bench.request_payload(scene_dir / "rgb.png", scene_dir / "depth.npy", boxes, sha, Path("."), 0, 512)

perception = pipeline.GraspPerception.__new__(pipeline.GraspPerception)
perception.projector = pipeline.CachedProjector()
perception.sam = SimpleNamespace(segment=lambda _: ({"masks": masks, "scores": scores}, {}))
perception.executor = SimpleNamespace(submit=lambda method, arg: SimpleNamespace(result=lambda: method(arg)))
perception.sam.backend = "yoloe26"

exact_obb = pipeline.points_inside_oriented_boxes
broad_obb = pipeline.self_points_inside_boxes
rank_old = pipeline.rank_distinct_instances
project = perception.projector.project

def packed_rank(masks, confidence, heights, iou_threshold=.65):
    """Compute the same IoU using packed mask intersections."""
    flat = masks.reshape(len(masks), -1)
    area = np.count_nonzero(flat, axis=1)
    packed = np.packbits(flat, axis=1)
    distinct = []
    for index in np.argsort(-confidence, kind="stable"):
        for old in distinct:
            small = min(area[index], area[old])
            large = max(area[index], area[old])
            if small / max(1, large) <= iou_threshold:
                continue
            intersection = np.bitwise_count(packed[index] & packed[old]).sum(dtype=np.int64)
            union = area[index] + area[old] - intersection
            if intersection / max(1, union) > iou_threshold:
                break
        else:
            distinct.append(int(index))
    return sorted(distinct, key=lambda index: -heights[index])

def tight_obb(points, boxes, margin_m=0.0):
    """Prune by each rotated box's axis-aligned bounds before the exact test."""
    inside = np.zeros(len(points), dtype=bool)
    order = np.argsort(points[:, 0], kind="stable")
    sorted_x = points[order, 0]
    for box in boxes:
        center = np.asarray(box["center"], dtype=np.float64)
        dims = np.asarray(box["dimensions"], dtype=np.float64) * 0.5 + margin_m
        rotation = pipeline.Rotation.from_quat(box["quaternion_wxyz"], scalar_first=True).as_matrix()
        extent = np.abs(rotation) @ dims
        pad = 64 * np.finfo(float).eps * max(1.0, np.max(np.abs(center)), np.max(extent))
        low, high = center - extent - pad, center + extent + pad
        start = np.searchsorted(sorted_x, low[0], side="left")
        end = np.searchsorted(sorted_x, high[0], side="right")
        ids = order[start:end]
        yz = points[ids, 1:]
        subset = ids[(~inside[ids]) & np.all((yz >= low[1:]) & (yz <= high[1:]), axis=1)]
        if len(subset):
            inside[subset] |= exact_obb(points[subset], [box], margin_m)
    return inside

def measure_one(static_obb, fast_robot, rank, filter_workers=1):
    stamps = {}
    def timed(key, f):
        def invoke(*args, **kwargs):
            start = time.perf_counter()
            result = f(*args, **kwargs)
            stamps[key] = (time.perf_counter() - start) * 1000
            return result
        return invoke

    def fixture_or_robot(points, geometry, margin_m):
        key = "static_obb" if geometry is request["static_exclusion_boxes_robot_m"] else "robot_obb"
        f = static_obb if key == "static_obb" else exact_obb
        return timed(key, f)(points, geometry, margin_m)

    pipeline.points_inside_oriented_boxes = fixture_or_robot
    pipeline.self_points_inside_boxes = timed("robot_obb", broad_obb)
    pipeline.rank_distinct_instances = timed("mask_dedup", rank)
    perception.projector.project = timed("projection", project)
    os.environ["GRASP_SELF_FILTER_BROADPHASE"] = "1" if fast_robot else "0"
    start = time.perf_counter()
    frame = perception.prepare_observation(request)
    stamps["observation_cpu_total"] = (time.perf_counter() - start) * 1000
    stamps["geometry_until_mask"] = frame["geometry_wall"] * 1000
    target = frame["object_points"][frame["unique"][0]]
    os.environ["GRASP_POINT_FILTER_WORKERS"] = str(filter_workers)
    filtered, _ = timed("outlier_filter", pipeline.official_filter_cloud)(target)
    sampled = timed("sample_2048", pipeline.stable_sample_cloud)(filtered, 2048, 42)
    stamps["cpu_total_through_sampling"] = (time.perf_counter() - start) * 1000
    return stamps, frame, sampled

def verify(reference, candidate):
    for key in ("masks", "indices", "unique", "heights", "instance_support", "pixels",
                "points_camera", "points_robot", "robot_removed"):
        if key == "instance_support":
            assert reference[1][key] == candidate[1][key]
        else:
            np.testing.assert_array_equal(reference[1][key], candidate[1][key], err_msg=key)
    np.testing.assert_array_equal(reference[2], candidate[2])

torch.set_num_threads(4)
with threadpool_limits(limits=1, user_api="blas"):
    modes = {"current": (exact_obb, False, rank_old),
             "broadphase_only": (broad_obb, True, rank_old),
             "tight_boxes": (tight_obb, True, rank_old),
             "tight_boxes_and_four_filter_workers": (tight_obb, True, rank_old, 4)}
    rows = {name: [] for name in modes}
    reference = measure_one(*modes["current"])
    for _ in range(12):
        for name, args in modes.items():
            result = measure_one(*args)
            verify(reference, result)
            rows[name].append(result[0])
report = {
    "scope": "CPU-only replay of a saved MuJoCo RGB-D frame and decoded YOLOE-26 masks; no segmentation IPC, GPU inference or output files",
    "repeats_per_variant": 12,
    "masks": len(masks),
    "supported_mask_indices": len(reference[1]["indices"]),
    "fixtures": len(request["static_exclusion_boxes_robot_m"]),
    "robot_boxes": len(boxes),
    "identical_ranked_masks_geometry_and_grasp_input": True,
    "p50_ms": {name: {key: round(statistics.median(v[key] for v in trials), 3)
              for key in trials[0]} for name, trials in rows.items()},
    "raw_ms": rows,
}
print(json.dumps({k:v for k,v in report.items() if k != "raw_ms"}, indent=2))
Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
