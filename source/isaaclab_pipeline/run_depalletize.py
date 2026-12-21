#!/usr/bin/env python3
"""Run closed-loop parcel depalletizing with IsaacLab and Diffusion-Suction."""

from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from isaaclab.app import AppLauncher

from isaaclab_pipeline.piper_asset import (
    PIPER_ARM_JOINT_NAMES,
    PIPER_EE_TO_SUCTION_TCP_M,
    PIPER_EE_TO_SURFACE_GRIPPER_M,
    PIPER_JOINT_COMMAND_MARGIN_RAD,
    PIPER_JOINT_LIMITS,
    PIPER_JOINT_SPEED_LIMITS_RAD_S,
    PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M,
    create_piper_surface_gripper,
)


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_DIR / "train" / "logs" / "aaaa" / "corrected_v1" / "checkpoint.tar"
PERCEPTION_TARGET_POINT_COUNT = 16384
DEFAULT_PERCEPTION_FPS_CANDIDATE_COUNT = 20480
# Rotate the shoulder away from the pickup volume before every RGB-D capture.
HOME_JOINTS = [1.5707, -1.5707, 1.5707, -1.5707, 1.5707, 0.0]


def cpu_frequency_governors():
    governors = {}
    for path in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")):
        try:
            governors[path.parts[-3]] = path.read_text(encoding="ascii").strip()
        except OSError:
            continue
    return governors


def cpu_energy_performance_preferences():
    preferences = {}
    for path in sorted(
        Path("/sys/devices/system/cpu").glob(
            "cpu[0-9]*/cpufreq/energy_performance_preference"
        )
    ):
        try:
            preferences[path.parts[-3]] = path.read_text(
                encoding="ascii"
            ).strip()
        except OSError:
            continue
    return preferences


def cpu_power_profile():
    try:
        result = subprocess.run(
            ["powerprofilesctl", "get"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    profile = result.stdout.strip()
    return profile or None
EE_TO_SUCTION_TCP_M = PIPER_EE_TO_SUCTION_TCP_M
EE_TO_SURFACE_GRIPPER_M = PIPER_EE_TO_SURFACE_GRIPPER_M
SURFACE_GRIPPER_CLEARANCE_M = 0.003
SURFACE_GRIPPER_MAX_DISTANCE_M = 0.0075
SURFACE_GRIPPER_CLOSE_GUARD_DISTANCE_M = SURFACE_GRIPPER_MAX_DISTANCE_M
# The PhysX raycast is authoritative for cup range. Keep a secondary 15 mm
# bound against a severely mismatched Diffusion point without rejecting a
# valid local mesh hit on an inclined or partially visible parcel surface.
SURFACE_GRIPPER_MAX_NORMAL_CLEARANCE_M = 0.015
SURFACE_GRIPPER_REFINE_TARGET_M = 0.0065
SURFACE_GRIPPER_FINALIZE_TARGET_M = 0.001
# SurfaceGripper's attachment anchor sits behind the rendered cup face. A
# raycast distance equal to this offset puts the visible cup face on the parcel
# without pushing the dynamic parcel before the attachment is closed.
SCENE2_SURFACE_GRIPPER_VISUAL_TARGET_M = (
    EE_TO_SUCTION_TCP_M - EE_TO_SURFACE_GRIPPER_M
)
SCENE2_VISUAL_CONTACT_TOLERANCE_M = 0.0005
SCENE2_TOP_FACING_NORMAL_Z = 0.85
# A 25 mm collision-clear terminal standoff is used before final contact.
# The raycast may therefore begin slightly beyond 20 mm; this bound controls
# only guarded servo refinement, never the 7.5 mm SurfaceGripper closure.
CONTACT_RAYCAST_REFINE_MAX_DISTANCE_M = 0.030
# SAM3 can correctly isolate only a visible portion of an inclined parcel.
# Its OBB is therefore deliberately conservative, while a Diffusion point can
# still lie on the same physical parcel just outside that fitted surface. This
# tolerance is used only to choose the temporary perceived collision proxy;
# the terminal PhysX raycast and SurfaceGripper closure still decide contact.
SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M = 0.050
SCENE2_ATTACH_SETTLE_MIN_STEPS = 6
SCENE2_ATTACH_SETTLE_MAX_STEPS = 12
SCENE2_ATTACH_SETTLE_MAX_JOINT_SPEED_RAD_S = 0.05
SCENE2_ATTACH_WORLD_REUSE_MAX_DRIFT_M = 0.012
SCENE2_LIFT_STARTUP_PHASE_BLEND = 0.35
SCENE2_LIFT_COLLISION_SAMPLE_COUNT = 8
LIFT_HEIGHT_M = 0.18
MIN_PHYSICAL_LIFT_M = 0.10
PIPER_LIFT_CLEARANCE_MARGIN_M = 0.010
MIN_ACCEPTED_PHYSICAL_LIFT_M = 0.095
PHYSICAL_LIFT_MEASUREMENT_TOLERANCE_M = 0.0
MAX_LIFT_LATERAL_ERROR_M = 0.06
MAX_LIFT_ROTATION_ERROR_RAD = 0.12
SHORT_LIFT_TCP_TOLERANCE_M = 0.04
MIN_CONTINUOUS_HOLD_TCP_Z_M = 0.68
TRANSPORT_CLEARANCE_TCP_Z_M = 0.74
FREE_SPACE_TCP_TOLERANCE_M = 0.012
JOINT_TRACKING_TOLERANCE_RAD = 0.03
JOINT_TRACKING_FULL_SPEED_ERROR_RAD = 0.018
JOINT_TRACKING_HOLD_ERROR_RAD = 0.04
JOINT_TRACKING_BLOCKED_TIMEOUT_S = 0.50
JOINT_TRACKING_RECOVERY_TIME_S = 0.18
ROBOT_JOINT_SPEED_LIMITS_RAD_S = PIPER_JOINT_SPEED_LIMITS_RAD_S
EXECUTION_JOINT_SPEED_LIMIT_RAD_S = max(ROBOT_JOINT_SPEED_LIMITS_RAD_S)
EXECUTION_JOINT_ACCELERATION_LIMIT_RAD_S2 = 4.00
TRACKING_GOVERNOR_ACCELERATION_PER_S = 6.00
TRACKING_GOVERNOR_BRAKING_PER_S = 6.00
# The original UR10 specifies a typical tool speed of 1.0 m/s. Free-space
# stages use that physical ceiling; slower values below are process limits for
# first contact and newly attached/released parcels.
ROBOT_TCP_SPEED_LIMIT_M_S = 1.00
# Isaac's implicit position drive can deviate from the commanded Cartesian
# path by one rendered sample while carrying a constrained parcel. Reserve
# tracking margin only for that loaded free-space leg; the physical monitor
# below continues to enforce the UR10's 1.0 m/s tool limit.
PREDROP_COMMAND_TCP_SPEED_LIMIT_M_S = 0.65
EXECUTION_TCP_SPEED_LIMIT_M_S = {
    "pregrasp": ROBOT_TCP_SPEED_LIMIT_M_S,
    "contact_planned": 0.35,
    "contact_rgbd_merged": 0.33,
    "transport_raise": 0.60,
    "lift_planned": 0.65,
    "predrop": ROBOT_TCP_SPEED_LIMIT_M_S,
    "predrop_recovery": ROBOT_TCP_SPEED_LIMIT_M_S,
    "release_lower": 0.60,
    "release_transition": 0.60,
    "release_retreat": ROBOT_TCP_SPEED_LIMIT_M_S,
    "lift_failure_clearance_retreat": 0.60,
    "perception_transit": ROBOT_TCP_SPEED_LIMIT_M_S,
    "next_candidate_planning_transit": ROBOT_TCP_SPEED_LIMIT_M_S,
}
# Piper's 130 mm side-mounted tool reaches the upper slope workspace near its
# elbow limit. Recorded RGB-D poses show that a 60 mm standoff loses the
# continuous analytic branch while 35 mm preserves it. The cup lip remains
# 35 mm clear of the surface before the collision-sampled terminal approach.
SCENE2_PREGRASP_OFFSET_M = 0.015
# SurfaceGripper's scene query is most repeatable with a small positive ray
# length; sub-millimetre placement can start the query inside the parcel mesh.
SCENE2_RGBD_CONTACT_CLEARANCE_M = 0.002
CONTACT_APPROACH_MIN_DURATION_S = 0.30
CONTACT_APPROACH_JOINT_TOLERANCE_RAD = 0.025
# Keep the endpoint-only singularity fallback within the same branch-continuity
# envelope used by ``continuous_analytic_route``. Larger changes over the last
# 58 mm are a different IK branch, not a valid suction approach.
PIPER_MAX_CONTACT_ENDPOINT_DELTA_RAD = 0.40
# The Cartesian IK samples can be locally continuous while the first-to-last
# wrist solution still crosses a compact-wrist branch. Such a path is valid in
# kinematics but cannot be tracked reliably during the attached 100 mm lift.
# This is a branch-quality check, not a velocity cap; accepted trajectories are
# still retimed from the URDF joint limits.
PIPER_MAX_SHORT_LIFT_ENDPOINT_DELTA_RAD = 1.25
CONTACT_REFINE_MIN_DURATION_S = 0.12
CONTACT_REFINE_MAX_JOINT_SPEED_RAD_S = 0.80
CONTACT_FINALIZE_MIN_DURATION_S = 0.08
# Track long free-space paths without letting the position drive accumulate a
# governor-triggering lag. Contact and release stages retain their lower
# generic feedforward values.
PREGRASP_VELOCITY_FEEDFORWARD = 0.875
CONTACT_VELOCITY_FEEDFORWARD = 0.70
LIFT_VELOCITY_FEEDFORWARD = 1.0
PREDROP_VELOCITY_FEEDFORWARD = 1.0
RELEASE_LOWER_VELOCITY_FEEDFORWARD = 0.80
RELEASE_RETREAT_VELOCITY_FEEDFORWARD = 0.80
TCP_SPEED_GOVERNOR_SOFT_LIMIT_RATIO = 0.95
TCP_SPEED_GOVERNOR_FILTER_ALPHA = 0.25
# Reorienting a freshly lifted parcel changes the wrist load abruptly.  The
# default 0.5 feedforward leaves a persistent small joint lag, which makes the
# governor consume the whole trajectory time budget even though it never
# reaches the hard stop threshold.
TRANSPORT_REORIENT_VELOCITY_FEEDFORWARD = 0.80
NEXT_CANDIDATE_TRANSIT_VELOCITY_FEEDFORWARD = 0.875
# A direct joint interpolation can spin several UR10 joints through another IK
# branch even though the TCP target is nearby. Such a route is slower than
# waiting for the full multi-candidate planner and should never be used merely
# to overlap planning with motion.
MAX_OVERLAP_TRANSIT_TCP_PATH_M = 1.25
# A suction pregrasp is in open space above the slope. Routes longer than this
# indicate an avoidable UR10 IK branch wrap rather than useful obstacle
# avoidance. Try another physically equivalent cup-axis roll instead.
MAX_PREGRASP_TCP_PATH_M = 1.50
# Validated Scene 2 transfers can require a modest U-shaped wrist path around
# the slope edge. Values through 2.25 have completed physical placement with
# the segmented 0.35 m/s predrop controller; larger paths remain unsafe.
MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY = 2.25
SCENE2_PACKAGE_FALLBACK_LIMIT = 3
SCENE2_DIRECT_RAISE_MIN_ELBOW_MARGIN_RAD = 0.08
MAX_CARTESIAN_TRACKING_ERROR_M = 0.04
MAX_DROP_PREDROP_DISTANCE_M = 1.20
# This task-space pose folds the arm beside the robot base while inference runs.
# Its cuRobo collision spheres do not overlap the RGB-D pickup workspace, which
# prevents SAM from turning visible robot links into parcel obstacles.
PERCEPTION_TRANSIT_TCP_M = [0.30, -0.20, 0.80]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=("depalletize", "conveyor"),
        default="conveyor",
        help="Physical workspace profile; defaults to the existing pallet-to-bin scene.",
    )
    parser.add_argument(
        "--suction-ik-solver",
        choices=("analytic", "numeric"),
        default=os.environ.get("DIFFUSION_SUCTION_IK_SOLVER", "analytic"),
        help=(
            "Use the Piper IKFast analytic solver or the cuRobo numerical "
            "fallback for suction pose generation."
        ),
    )
    parser.add_argument(
        "--filter-static-fixture-candidates",
        action="store_true",
        help=(
            "Exclude NMS contacts that lie on calibrated static fixture OBBs. "
            "This is enabled by default for the conveyor scenario and remains "
            "opt-in for the legacy depalletize scene."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--perception-foreground-mode",
        choices=("auto", "sam3", "geometry"),
        default="auto",
        help=(
            "Source of the Diffusion-Suction point cloud. auto uses geometry "
            "with parallel SAM3 in Scene 2 and preserves SAM3 masks in Scene 1."
        ),
    )
    parser.add_argument(
        "--perception-sampling-mode",
        choices=("balanced_fps", "direct_random"),
        default="direct_random",
        help=(
            "balanced_fps keeps the current candidate FPS; direct_random "
            "selects 16384 points directly and skips high-ratio FPS."
        ),
    )
    parser.add_argument(
        "--perception-fps-candidate-count",
        type=int,
        default=DEFAULT_PERCEPTION_FPS_CANDIDATE_COUNT,
        help="Candidate count used by balanced_fps before sampling to 16384 points.",
    )
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--benchmark-depth-noise-mm", type=float, default=0.0)
    parser.add_argument("--benchmark-depth-hole-rate", type=float, default=0.0)
    parser.add_argument("--benchmark-depth-edge-erosion-px", type=int, default=0)
    parser.add_argument("--benchmark-depth-local-dropout-regions", type=int, default=0)
    parser.add_argument("--benchmark-depth-local-dropout-radius-px", type=int, default=0)
    parser.add_argument("--benchmark-calibration-translation-mm", type=float, default=0.0)
    parser.add_argument("--benchmark-calibration-rotation-deg", type=float, default=0.0)
    parser.add_argument("--benchmark-mass-scale-min", type=float, default=1.0)
    parser.add_argument("--benchmark-mass-scale-max", type=float, default=1.0)
    parser.add_argument("--benchmark-friction-min", type=float, default=1.0)
    parser.add_argument("--benchmark-friction-max", type=float, default=1.0)
    parser.add_argument("--benchmark-com-shift-mm", type=float, default=0.0)
    parser.add_argument(
        "--benchmark-asset-split",
        choices=(
            "all",
            "train",
            "heldout",
            "heldout_variants",
            "execution_train",
            "execution_val",
            "execution_test",
        ),
        default="all",
    )
    parser.add_argument(
        "--benchmark-seen-assets-manifest",
        type=Path,
        help=(
            "content-hashed training-asset/variant manifest required for strict "
            "heldout or heldout_variants evaluation"
        ),
    )
    parser.add_argument("--parcel-count", type=int, default=8)
    parser.add_argument("--max-picks", type=int, default=8)
    parser.add_argument("--max-empty-cycles", type=int, default=3)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    parser.add_argument(
        "--release-settle-seconds",
        type=float,
        default=0.5,
        help="Time to let a released parcel settle before the next RGB-D capture.",
    )
    parser.add_argument(
        "--disable-perception-transit",
        action="store_true",
        help="Keep the release-retreat pose while waiting for next-cycle inference.",
    )
    parser.add_argument(
        "--perception-transit-seconds",
        type=float,
        default=0.0,
        help="Minimum trajectory duration for the post-release transit.",
    )
    parser.add_argument(
        "--record-ik-diagnostics",
        action="store_true",
        help="Run extra non-execution cuRobo IK probes for debugging.",
    )
    parser.add_argument(
        "--record-contact-diagnostics",
        action="store_true",
        help="Record simulation contact pairs for diagnosis only; no control feedback.",
    )
    parser.add_argument(
        '--parcel-collision-fidelity', choices=('authored', 'surface-aligned'), default='surface-aligned',
        help='Surface-aligned session colliders by default; authored keeps legacy regression geometry.',
    )
    parser.add_argument(
        "--execution-label-collection",
        action="store_true",
        help=(
            "Offline supervision mode: keep evaluating the frozen scene after "
            "the first feasible suction so planning labels cover a fixed candidate set."
        ),
    )
    parser.add_argument(
        "--execution-label-candidates",
        type=int,
        default=64,
        help="Candidate contacts evaluated per scene in execution-label collection mode.",
    )
    parser.add_argument(
        "--dls-stall-seconds",
        type=float,
        default=0.25,
        help="Abort final DLS settling when its pose error stops improving.",
    )
    parser.add_argument(
        "--cartesian-linear-speed",
        type=float,
        default=0.22,
        help="Peak linear speed in m/s for minimum-jerk Cartesian servoing.",
    )
    parser.add_argument(
        "--cartesian-angular-speed",
        type=float,
        default=1.2,
        help="Peak angular speed in rad/s for Cartesian servoing.",
    )
    parser.add_argument(
        "--cartesian-min-duration",
        type=float,
        default=0.12,
        help="Minimum duration of each minimum-jerk Cartesian segment.",
    )
    parser.add_argument(
        "--dls-max-joint-speed",
        type=float,
        default=1.5,
        help="Maximum joint target change rate during DLS servoing in rad/s.",
    )
    parser.add_argument(
        "--release-lower-duration",
        type=float,
        default=0.44,
        help="Minimum duration in seconds for the collision-checked lowering path.",
    )
    parser.add_argument(
        "--release-retreat-duration",
        type=float,
        default=0.4,
        help="Minimum duration in seconds for the post-release retreat path.",
    )
    parser.add_argument(
        "--transport-min-duration",
        type=float,
        default=0.0,
        help="Optional minimum duration for pickup-to-drop transport; defaults to disabled.",
    )
    parser.add_argument(
        "--transport-tcp-speed",
        type=float,
        default=ROBOT_TCP_SPEED_LIMIT_M_S,
        help="TCP ceiling for pickup-to-drop transport, capped at the UR10 tool limit.",
    )
    parser.add_argument(
        "--transport-clearance-tcp-z",
        type=float,
        default=TRANSPORT_CLEARANCE_TCP_Z_M,
        help="TCP height cleared before crossing the drop-bin wall, in robot-base meters.",
    )
    parser.add_argument(
        "--drop-predrop-clearance",
        type=float,
        default=0.17,
        help="Vertical TCP clearance above each release pose, in meters.",
    )
    parser.add_argument(
        "--lift-min-duration",
        type=float,
        default=0.58,
        help="Minimum lift duration; also overlaps asynchronous drop planning.",
    )
    parser.add_argument(
        "--execution-joint-speed-limit",
        type=float,
        default=EXECUTION_JOINT_SPEED_LIMIT_RAD_S,
        help=(
            "Optional global ceiling on the URDF per-joint speed limits. The "
            "default 3.2 rad/s leaves every URDF limit active."
        ),
    )
    parser.add_argument(
        "--motion-limit-policy",
        choices=("joint-model", "legacy"),
        default="joint-model",
        help=("joint-model: retime using URDF joint speeds only; ignore process "
              "TCP/acceleration caps and minimum motion durations. Actuator "
              "effort, tracking, collision and failure watchdogs remain active."),
    )
    parser.add_argument(
        "--free-space-timing",
        choices=("source", "cruise"),
        default="source",
        help="Piper free-space reference timing experiment; physical tracking guards remain active.",
    )
    parser.add_argument(
        "--unramped-joint-timing", action="store_true",
        help="Experimental speed-only timing without fixed ramps or feedforward discounts; not validated for stable parcel release.",
    )
    parser.add_argument(
        "--record-dynamics", action="store_true",
        help="Export measured simulator payload inertia for offline dynamics validation.",
    )
    parser.add_argument(
        "--execution-joint-acceleration-limit",
        type=float,
        default=EXECUTION_JOINT_ACCELERATION_LIMIT_RAD_S2,
        help="Uniform peak joint-acceleration limit applied to every executed trajectory.",
    )
    parser.add_argument(
        "--tracking-governor-acceleration",
        type=float,
        default=TRACKING_GOVERNOR_ACCELERATION_PER_S,
        help="Maximum trajectory-rate recovery per second after tracking catches up.",
    )
    parser.add_argument(
        "--tracking-governor-braking",
        type=float,
        default=TRACKING_GOVERNOR_BRAKING_PER_S,
        help="Maximum protective trajectory-rate braking per second.",
    )
    parser.add_argument(
        "--trajectory-velocity-feedforward",
        type=float,
        default=0.50,
        help=(
            "Scale applied to planned joint-velocity targets; position targets "
            "remain unchanged. Lower values reduce inertia and TCP overshoot."
        ),
    )
    parser.add_argument(
        "--transition-velocity-feedforward",
        type=float,
        default=0.55,
        help=(
            "Velocity-target scale for the unloaded release-retreat and "
            "perception-transit paths, which may move faster than loaded motion."
        ),
    )
    parser.add_argument(
        "--interpolated-joint-speed",
        type=float,
        default=EXECUTION_JOINT_SPEED_LIMIT_RAD_S,
        help="Peak joint speed for minimum-jerk interpolated paths in rad/s.",
    )
    parser.add_argument(
        "--drop-plan-attempts",
        type=int,
        default=2,
        help="Maximum cuRobo attempts for each drop alternative.",
    )
    parser.add_argument(
        "--drop-plan-timeout",
        type=float,
        default=2.0,
        help="cuRobo timeout in seconds for each drop alternative.",
    )
    parser.add_argument(
        "--drop-plan-total-timeout",
        type=float,
        default=4.0,
        help="Total wall-time budget in seconds for one drop planning pass.",
    )
    parser.add_argument(
        "--suction-plan-total-timeout",
        type=float,
        default=10.0,
        help="Soft wall-time budget for one Scene 2 suction feasibility search.",
    )
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument(
        "--viewport-render-hz",
        type=float,
        default=30.0,
        help="Maximum GUI viewport refresh rate; physics remains at 100 Hz.",
    )
    parser.add_argument(
        "--viewport-min-render-hz",
        type=float,
        default=15.0,
        help="Minimum adaptive GUI refresh rate under rendering load.",
    )
    parser.add_argument(
        "--disable-adaptive-viewport-rendering",
        action="store_true",
        help="Keep the viewport at its requested fixed rate regardless of render cost.",
    )
    parser.add_argument(
        "--disable-realtime-pacing",
        action="store_true",
        help="Run GUI physics as fast as possible instead of matching wall-clock time.",
    )
    parser.add_argument('--headless-realtime-pacing', action='store_true',
                        help='Headless 100 Hz execution pacing to measure real controller compute overlap without GUI rendering')
    parser.add_argument(
        "--return-home-between-picks",
        action="store_true",
        help="Use the legacy home return between picks instead of continuous staging.",
    )
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--skip-perception", action="store_true", help="Scene-only smoke test.")
    parser.add_argument("--skip-curobo", action="store_true", help="Scene and perception smoke test.")
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument(
        "--fk-check-samples",
        type=int,
        default=0,
        help="Compare Isaac and cuRobo TCP FK at nearby joint states, then exit normally.",
    )
    parser.add_argument(
        "--graceful-shutdown",
        action="store_true",
        help="Use Kit cleanup in headless mode instead of immediate process exit.",
    )
    parser.add_argument(
        "--hold-gui-after-run",
        action="store_true",
        help="Keep stepping the completed GUI scene until the window is closed.",
    )
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument('--dynamics-timing', action='store_true',
                        help='Execute torque-constrained simulation timing instead of fixed cruise ramps')
    parser.add_argument('--piper-control-mode', choices=('acceleration', 'mit'), default='acceleration',
                        help='User interface profile: 5 rad/s^2 reference acceleration or 16 Nm MIT torque ceiling')
    parser.add_argument('--piper-acceleration-timing', choices=('local', 'dynamics'), default='dynamics',
                        help='Acceleration profile: sampled-path time optimization or torque-constrained spline timing')
    parser.add_argument('--piper-dynamics-interpolation', choices=('pchip', 'natural'), default='natural',
                        help='Continuous-curvature path fit with actual-curve collision checks; pchip retains the baseline')
    parser.add_argument('--piper-precommit-delivery', action='store_true',
                        help='Experimental direct delivery preflight; disabled by default.')
    parser.add_argument('--piper-refine-precommit', action='store_true',
                        help='Experimental asynchronous refinement of precommitted routes; disabled by default')
    parser.add_argument('--piper-loaded-route-hints', action=argparse.BooleanOptionalAction, default=True,
                        help='Prepare checked loaded routes during approach; disable for baseline comparison')
    parser.add_argument('--piper-speculative-capture-rise', type=float, default=.03,
                        help='Measured TCP rise before disposable next-frame capture, in meters')
    parser.add_argument('--piper-early-refresh', action=argparse.BooleanOptionalAction, default=False,
                        help='Experiment: overlap a clear-camera replacement frame with failed fast lookahead search')
    parser.add_argument('--piper-early-refresh-camera-policy', choices=('strict', 'kinematic'), default='strict',
                        help='Backup capture: whole ROI clear or the existing measured-FK depth-exclusion contract')
    parser.add_argument('--piper-early-refresh-selection-policy', choices=('exhaust', 'latest'), default='exhaust',
                        help='Keep old search to exhaustion or supersede unfinished search with a successful fresh frame')
    args = parser.parse_args()
    if not math.isfinite(args.piper_speculative_capture_rise) or args.piper_speculative_capture_rise <= 0.:
        parser.error('--piper-speculative-capture-rise must be finite and positive')
    args.dynamics_timing = bool(args.dynamics_timing or args.piper_control_mode == 'mit'
                               or args.piper_acceleration_timing == 'dynamics')
    args.motion_limit_policy = 'joint-model'
    if args.dynamics_timing:
        if args.unramped_joint_timing:
            parser.error('--dynamics-timing and --unramped-joint-timing are mutually exclusive')
    if args.scenario != "conveyor":
        raise ValueError("the Piper migration branch supports Scene 2 only")
    args.enable_cameras = True
    if args.device != "cpu":
        raise ValueError("SurfaceGripper requires --device cpu")
    if args.parcel_count < 1 or args.max_picks < 1:
        raise ValueError("parcel count and max picks must be positive")
    if args.perception_fps_candidate_count < PERCEPTION_TARGET_POINT_COUNT:
        raise ValueError(
            "--perception-fps-candidate-count must be at least "
            f"{PERCEPTION_TARGET_POINT_COUNT}"
        )
    if args.execution_label_candidates < 1:
        raise ValueError("execution label candidate count must be positive")
    if (
        args.benchmark_depth_noise_mm < 0
        or not 0.0 <= args.benchmark_depth_hole_rate < 1.0
        or args.benchmark_depth_edge_erosion_px < 0
        or args.benchmark_depth_local_dropout_regions < 0
        or args.benchmark_depth_local_dropout_radius_px < 0
        or args.benchmark_calibration_translation_mm < 0
        or args.benchmark_calibration_rotation_deg < 0
        or args.benchmark_mass_scale_min <= 0
        or args.benchmark_mass_scale_max < args.benchmark_mass_scale_min
        or args.benchmark_friction_min < 0
        or args.benchmark_friction_max < args.benchmark_friction_min
        or args.benchmark_com_shift_mm < 0
    ):
        raise ValueError("invalid ParcelSort-Hard corruption configuration")
    if args.release_settle_seconds < 0:
        raise ValueError("release settle seconds must be non-negative")
    if args.perception_transit_seconds < 0:
        raise ValueError("perception transit seconds must be non-negative")
    if args.dls_stall_seconds <= 0:
        raise ValueError("DLS stall seconds must be positive")
    if args.cartesian_linear_speed <= 0 or args.cartesian_angular_speed <= 0:
        raise ValueError("Cartesian speeds must be positive")
    if args.cartesian_min_duration <= 0 or args.dls_max_joint_speed <= 0:
        raise ValueError("Cartesian minimum duration and DLS joint speed must be positive")
    if (
        args.release_lower_duration <= 0
        or args.release_retreat_duration <= 0
        or args.transport_min_duration < 0
        or args.transport_tcp_speed <= 0
        or args.lift_min_duration <= 0
        or args.interpolated_joint_speed <= 0
        or args.execution_joint_speed_limit <= 0
        or args.execution_joint_acceleration_limit <= 0
        or args.tracking_governor_acceleration <= 0
        or args.tracking_governor_braking <= 0
        or not 0.0 <= args.trajectory_velocity_feedforward <= 1.0
        or not 0.0 <= args.transition_velocity_feedforward <= 1.0
    ):
        raise ValueError("release durations and interpolated joint speed must be positive")
    if (
        args.drop_plan_attempts < 1
        or args.drop_plan_timeout <= 0
        or args.drop_plan_total_timeout <= 0
        or args.suction_plan_total_timeout <= 0
    ):
        raise ValueError("drop planning attempts and timeout must be positive")
    if (
        args.viewport_render_hz <= 0
        or args.viewport_min_render_hz <= 0
        or args.viewport_min_render_hz > args.viewport_render_hz
    ):
        raise ValueError("viewport render rates must satisfy 0 < minimum <= maximum")
    return args


ARGS = parse_args()
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app


import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.controllers import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import compute_pose_error, subtract_frame_transforms

from isaaclab_pipeline.curobo_planner import (
    PlannedTrajectory,
    Ur10CuroboPlanner,
    tcp_path_needs_quality_fallback,
)
from isaaclab_pipeline.async_video import AsyncVideoWriter
from isaaclab_pipeline.geometry import (
    associate_candidate_to_obb,
    box_fits_xy_bounds,
    camera_to_robot_extrinsic,
    choose_drop_target,
    filter_suction_candidates,
    invert_transform,
    matrix_to_quat_wxyz,
    obb_vertical_top_z,
    pose_matrix,
    quat_wxyz_to_matrix,
    scene2_transport_rule_preflight,
    suction_tcp_orientations,
    transform_points,
)
from isaaclab_pipeline.motion_profiles import (
    blend_joint_path_through_waypoint,
    cartesian_profile_duration,
    continuous_velocity_target,
    interpolate_timed_joint_trajectory,
    interpolate_pose,
    joint_tracking_progress_scale,
    predicted_joint_tracking_error,
    smooth_tracking_recovery_stage,
    smooth_path_prefix,
    joint_tracking_recovery_active,
    local_trajectory_timing,
    joint_model_trajectory_timing,
    cruise_phase_timing,
    minimum_jerk,
    rate_limit_progress_scale,
    tcp_speed_progress_scale,
)
from isaaclab_pipeline.perception_client import PerceptionWorkerClient
from isaaclab_pipeline.render_scheduler import (
    AdaptiveRenderScheduler,
    RealtimePacer,
)
from isaaclab_pipeline.scene import (
    DROP_INTERIOR_MAX_B,
    DROP_INTERIOR_MIN_B,
    PICKUP_MAX_B,
    PICKUP_MIN_B,
    build_scene_cfg,
    convert_parcel_assets,
    d435_intrinsics_contract,
    static_world_cuboids,
    verify_training_asset_variant_manifest,
)
from isaaclab_pipeline.scene2_conveyor import (
    SCENE2_CONVEYOR_ADVANCE_SPEED_M_S,
    SCENE2_ROBOT_ROTATION_W,
    SCENE2_CONVEYOR_PARK_FAR_X_W_M,
    SCENE2_BELT_TOP_Z_M,
    SCENE2_CAMERA_EGRESS_TCP_B_M,
    SCENE2_CAMERA_CLEAR_MAX_Y_B_M,
    SCENE2_ESCAPE_TCP_Z_M,
    SCENE2_HOME_JOINTS,
    SCENE2_MIN_CAMERA_CLEAR_TCP_Z_M,
    SCENE2_PERCEPTION_MAX_B,
    SCENE2_PERCEPTION_MIN_B,
    SCENE2_PICKUP_MAX_B,
    SCENE2_PICKUP_MIN_B,
    SCENE2_RELEASE_RETREAT_TCP_Z_M,
    SCENE2_SLOPE_HIGH_X_M,
    SCENE2_SLOPE_LOW_X_M,
    SCENE2_BELT_WIDTH_M,
    SCENE2_TRANSPORT_CLEARANCE_TCP_Z_M,
    SCENE2_TRANSFER_MAX_B,
    SCENE2_TRANSFER_MIN_B,
    build_scene2_cfg,
    scene2_conveyor_parking_x,
    scene2_released_parcel_on_main_belt,
    scene2_static_cuboids_robot,
    scene2_robot_links_clear_of_slope_camera,
    scene2_tcp_clear_of_slope_camera,
    scene2_camera_egress_required,
    changed_scene2_collision_boxes,
)
from isaaclab_pipeline.visualization import (
    write_cycle_summary,
    write_execution_overlay,
    write_run_overview,
)


# The Scene 2 task code is unchanged from the UR10 snapshot. Coordinates below
# are expressed in the Piper base_footprint frame.
ACTIVE_SCENE_NAME = ARGS.scenario
ACTIVE_BUILD_SCENE_CFG = build_scene_cfg
ACTIVE_STATIC_WORLD_CUBOIDS = static_world_cuboids
if ARGS.scenario == "conveyor":
    PICKUP_MIN_B = SCENE2_PICKUP_MIN_B
    PICKUP_MAX_B = SCENE2_PICKUP_MAX_B
    DROP_INTERIOR_MIN_B = SCENE2_TRANSFER_MIN_B
    DROP_INTERIOR_MAX_B = SCENE2_TRANSFER_MAX_B
    HOME_JOINTS = list(SCENE2_HOME_JOINTS)
    MAX_DROP_PREDROP_DISTANCE_M = 1.35

    def ACTIVE_BUILD_SCENE_CFG(assets, seed, include_monitor_camera=True):
        return build_scene2_cfg(
            assets,
            seed,
            freeze_parcels=False,
            include_approval_camera=False,
            include_monitor_camera=include_monitor_camera,
        )

    ACTIVE_STATIC_WORLD_CUBOIDS = scene2_static_cuboids_robot


# Permanent fixtures have calibrated poses in the robot frame. They are not
# semantic labels. The perception worker retains its established model-input
# distribution, then removes NMS contacts that lie on these fixture OBBs.
STATIC_PERCEPTION_EXCLUSION_NAMES = {
    "conveyor": {"slope_stop"},
    "depalletize": set(),
}


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot JSON serialize {type(value).__name__}")


def drop_plan_is_trackable(plan_result):
    """Accept ordinary paths or an explicitly validated overhead corridor."""
    if not plan_result or plan_result.get("trajectory") is None:
        return False
    if not str(plan_result.get("status", "")).startswith(
        "HIGH_CURVATURE_FALLBACK:"
    ):
        return True
    # Corridor efficiency is measured against the direct TCP chord, so a
    # deliberate lift-traverse-lower route naturally exceeds the direct-path
    # threshold. Every leg must still pass collision-checked interpolation.
    for attempt in plan_result.get("attempts", []):
        corridor = attempt.get("overhead_corridor") or {}
        leg_statuses = corridor.get("leg_statuses", [])
        if (
            corridor.get("selected")
            and leg_statuses
            and all(
                status == "INTERPOLATED_COLLISION_FREE"
                for status in leg_statuses
            )
        ):
            return True
    return False


def scene2_fixed_drop_option(option):
    """Apply Scene 2's single low-precision conveyor placement contract."""
    entry_x = float(
        np.clip(
            0.28,
            DROP_INTERIOR_MIN_B[0] + 0.08,
            DROP_INTERIOR_MAX_B[0] - 0.08,
        )
    )
    # With the Scene 2 base rotated +90 degrees, decreasing base-frame Y
    # increases world X. Keep the release center 50 mm farther downstream
    # from the slope/belt seam while preserving the lateral reach envelope.
    entry_y = float(DROP_INTERIOR_MAX_B[1] - 0.27)
    return {
        **option,
        "release_position": [
            entry_x,
            entry_y,
            option["release_position"][2],
        ],
        "predrop_position": [
            entry_x,
            entry_y,
            option["predrop_position"][2],
        ],
    }


def piper_short_lift_displacement_candidates(normal, clearance_margin_m=PIPER_LIFT_CLEARANCE_MARGIN_M,
                                             transport_direction=None):
    """Try delivery-leading lifts when requested, retaining normal/escape routes."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    # The spring-supported cup can extend through its authored axial stroke
    # as the parcel leaves support. A rigid TCP rise alone is not parcel rise.
    stroke_z = PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * max(float(normal[2]), 0.)
    minimum_height = (MIN_PHYSICAL_LIFT_M + clearance_margin_m + stroke_z) / max(
        float(normal[2]), 1.0e-6
    )
    heights = []
    for value in (minimum_height, 0.13, 0.15, LIFT_HEIGHT_M):
        if minimum_height > LIFT_HEIGHT_M:
            break
        value = float(np.clip(value, minimum_height, LIFT_HEIGHT_M))
        if not any(math.isclose(value, item, abs_tol=1.0e-6) for item in heights):
            heights.append(value)
    minimum_vertical_lift = MIN_PHYSICAL_LIFT_M + clearance_margin_m + stroke_z
    result = []
    if heights and transport_direction is not None:
        direction = np.asarray(transport_direction, dtype=np.float64).copy()
        direction[2] = 0.
        length = float(np.linalg.norm(direction))
        if np.isfinite(direction).all() and length > 1e-6:
            for ratio in (1., .5):
                delta = normal * heights[0]
                delta[:2] += direction[:2] / length * min(
                    minimum_vertical_lift * ratio, length * .35)
                result.append(('transport_lead_extraction', delta))
    result.extend(("surface_normal", normal * height) for height in heights)
    # Near-base parcels need to unfold the wrist, unlike high/far parcels
    # which need to move inward. Test both, under the same payload checks.
    workspace_escapes = [
        np.asarray([0.0, 0.0, height], dtype=np.float64)
        for height in (minimum_vertical_lift, 0.15, LIFT_HEIGHT_M)
        if height >= minimum_vertical_lift
    ]
    workspace_escapes.extend(
        np.asarray([dx, dy, LIFT_HEIGHT_M], dtype=np.float64)
        for dx, dy in ((0.04, 0.0), (0.04, -0.025), (0.0, -0.04))
    )
    result.extend(("workspace_escape", delta) for delta in workspace_escapes)
    result.extend(
        (
            "diagonal_singularity_escape",
            np.asarray([dx, dy, minimum_vertical_lift], dtype=np.float64),
        )
        for dx, dy in (
            (-0.040, 0.000),
            (-0.040, -0.015),
            (-0.050, -0.025),
            # High parcels can put Piper's compact wrist at the upper
            # workspace singularity. Move directly toward the open
            # robot/conveyor side while gaining the required lift clearance;
            # the cup orientation is unchanged throughout this one segment.
            (-0.090, -0.050),
            (-0.100, -0.040),
        )
    )
    return result


def rank_scene2_candidates(
    candidates,
    boxes,
    execution_boxes=None,
    package_fallback_limit=SCENE2_PACKAGE_FALLBACK_LIMIT,
    per_package_limit=5,
    retain_angled_fallback=False,
):
    """Apply the shared highest-package/top-surface Scene 2 ordering."""
    visible_boxes_by_name = {box["name"]: box for box in boxes}
    candidate_groups = {name: [] for name in visible_boxes_by_name}
    for candidate in candidates:
        if execution_boxes is not None:
            execution_target, _ = associate_candidate_to_obb(
                candidate,
                execution_boxes,
                max_surface_distance_m=0.070,
            )
            if execution_target is None:
                continue
        visible_target_name, visible_distance = associate_candidate_to_obb(
            candidate,
            boxes,
            max_surface_distance_m=SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M,
        )
        if visible_target_name in candidate_groups:
            candidate_groups[visible_target_name].append(
                (candidate, float(visible_distance))
            )
    all_target_order = sorted(
        visible_boxes_by_name,
        key=lambda name: -obb_vertical_top_z(visible_boxes_by_name[name]),
    )
    no_candidate_targets = [
        name for name in all_target_order if not candidate_groups[name]
    ]
    target_order = [
        name for name in all_target_order if candidate_groups[name]
    ][: int(package_fallback_limit)]
    ordered_candidates = []
    required_target_by_candidate = {}
    target_plan_order = []
    for target_rank, target_name in enumerate(target_order):
        package_candidates = candidate_groups[target_name]
        top_facing_candidates = [
            item
            for item in package_candidates
            if float(item[0].normal[2]) >= SCENE2_TOP_FACING_NORMAL_Z
        ]
        ranking_pool = (package_candidates if retain_angled_fallback
                        else top_facing_candidates or package_candidates)
        ranked_candidates = sorted(
            ranking_pool,
            key=lambda item: (
                int(retain_angled_fallback and float(item[0].normal[2])
                    < SCENE2_TOP_FACING_NORMAL_Z),
                -item[0].selection_score,
                -item[0].normal_quality,
            ),
        )
        selected_candidates = ranked_candidates[: int(per_package_limit)]
        for candidate, _ in selected_candidates:
            required_target_by_candidate[candidate.source_index] = target_name
            ordered_candidates.append(candidate)
        target_plan_order.append(
            {
                "target": target_name,
                "rank": target_rank,
                "top_z_m": obb_vertical_top_z(visible_boxes_by_name[target_name]),
                "eligible_candidate_count": len(package_candidates),
                "top_facing_candidate_count": len(top_facing_candidates),
                "candidate_surface_policy": (
                    "top_facing_then_angled_fallback"
                    if retain_angled_fallback
                    else "top_facing_only"
                    if top_facing_candidates
                    else "angled_surface_fallback"
                ),
                "top_facing_min_normal_z": SCENE2_TOP_FACING_NORMAL_Z,
                "planning_candidate_count": len(selected_candidates),
                "maximum_association_distance_m": max(
                    (distance for _, distance in ranked_candidates),
                    default=None,
                ),
            }
        )
    return {
        "ordered_candidates": ordered_candidates,
        "required_target_by_candidate": required_target_by_candidate,
        "target_plan_order": target_plan_order,
        "visible_package_count": len(all_target_order),
        "ignored_no_candidate_targets": no_candidate_targets,
    }


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, default=json_default,
                               separators=(',', ':')) + '\n', encoding='utf-8')


def runtime_source_manifest():
    from isaaclab_pipeline.native_rnea import native_rnea_files
    relative_paths = (
        "isaaclab_pipeline/run_depalletize.py",
        "isaaclab_pipeline/curobo_planner.py",
        "isaaclab_pipeline/geometry.py",
        "isaaclab_pipeline/motion_profiles.py",
        "isaaclab_pipeline/dynamic_retiming.py",
        "isaaclab_pipeline/command_continuity.py",
        "isaaclab_pipeline/cuboid_sphere_fit.py",
        "isaaclab_pipeline/dynamics_worker.py",
        "isaaclab_pipeline/dynamics_client.py",
        "isaaclab_pipeline/config/piper_dynamics_simulation.json",
        "isaaclab_pipeline/delivery_roll.py",
        "isaaclab_pipeline/perception_worker.py",
        "isaaclab_pipeline/scene.py",
        "train/tools/aaaa/infer_from_rgbd.py",
        "train/tools/aaaa/suction_nms.py",
    )
    if ARGS.scenario == "conveyor":
        relative_paths = (*relative_paths, "isaaclab_pipeline/scene2_conveyor.py")
    relative_paths = (
        *relative_paths,
        "isaaclab_pipeline/piper_asset.py",
        "isaaclab_pipeline/piper_analytic_ik.py",
        "isaaclab_pipeline/candidate_reachability.py",
        "isaaclab_pipeline/cartesian_batch.py",
        "isaaclab_pipeline/contact_escape.py",
        "isaaclab_pipeline/gc_pause_profile.py",
        "isaaclab_pipeline/release_tangents.py",
        "isaaclab_pipeline/extraction_routes.py",
        "isaaclab_pipeline/piper_camera_kinematics.py",
        "isaaclab_pipeline/piper_control_profiles.py",
        "isaaclab_pipeline/parcel_collision.py",
        "isaaclab_pipeline/lookahead.py",
        "isaaclab_pipeline/config/piper_suction.yml",
        "isaaclab_pipeline/config/piper_suction_spheres.yml",
        "isaaclab_pipeline/third_party/piper_ikfast/piper_ikfast_solver.cpp",
        "isaaclab_pipeline/third_party/piper_ikfast/piper_ikfast_server.cpp",
        "isaaclab_pipeline/third_party/piper_ikfast/piper_ikfast_model.urdf",
        "piper_urdf/generated/piper_scene2_suction.urdf",
        "isaaclab_pipeline/convert_piper_tool_cad.py",
        "piper_urdf/tool/manifest.json",
        "piper_urdf/tool/adapter_visual.stl",
        "piper_urdf/tool/hpe4_rubber.stl",
        "piper_urdf/tool/hpe4_fitting.stl",
        "piper_urdf/tool/hpe4_collision.stl",
        "piper_urdf/tool/extension_rod.stl",
    )
    return {
        relative: hashlib.sha256((REPO_DIR / relative).read_bytes()).hexdigest()
        for relative in (*relative_paths, 'isaaclab_pipeline/native_rnea.py',
                         *(str(path.relative_to(REPO_DIR)) for path in native_rnea_files()))
    }


class DepalletizeRunner:
    def __init__(self, args):
        self.args = args
        self.dense_stack_mode = args.parcel_count >= 12
        self.transport_clearance_tcp_z = float(args.transport_clearance_tcp_z)
        self.minimum_continuous_hold_tcp_z = MIN_CONTINUOUS_HOLD_TCP_Z_M
        self.drop_predrop_clearance = float(args.drop_predrop_clearance)
        if ACTIVE_SCENE_NAME == "conveyor":
            if math.isclose(
                self.transport_clearance_tcp_z,
                TRANSPORT_CLEARANCE_TCP_Z_M,
                abs_tol=1e-9,
            ):
                self.transport_clearance_tcp_z = (
                    SCENE2_TRANSPORT_CLEARANCE_TCP_Z_M
                )
            self.minimum_continuous_hold_tcp_z = (
                SCENE2_BELT_TOP_Z_M + 0.08
            )
            # Piper's camera looks only at the slope. Require all moving
            # links outside that footprint, not the legacy 330 mm high hover.
            # Physical transport/payload clearances are checked separately.
            # The transfer belt is open above the support surface. A 100 mm
            # controlled downstroke remains visually clear and keeps tall
            # parcels inside the side-mounted UR10's reachable height band.
            self.drop_predrop_clearance = min(self.drop_predrop_clearance, 0.07)
        self.same_frame_retry_limit = 3
        self.planning_retry_limit = 2
        random.seed(args.seed)
        np.random.seed(args.seed % (2**32))
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_run_root = (
            "isaaclab_conveyor_sort"
            if args.scenario == "conveyor"
            else "isaaclab_depalletize"
        )
        self.out_dir = (
            args.out_dir or REPO_DIR / "test_previews" / default_run_root / stamp
        ).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[depalletize] selecting {args.parcel_count} parcel assets", flush=True)
        self.seen_assets_manifest = None
        seen_asset_ids = None
        seen_variant_ids = None
        if args.benchmark_seen_assets_manifest is not None:
            manifest_path = args.benchmark_seen_assets_manifest.resolve()
            self.seen_assets_manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            if not self.seen_assets_manifest.get("complete", False):
                raise ValueError(f"incomplete training-asset manifest: {manifest_path}")
            seen_asset_ids = set(self.seen_assets_manifest["seen_asset_ids"])
            seen_variant_ids = set(
                self.seen_assets_manifest.get("seen_variant_ids", [])
            )
        if args.benchmark_asset_split == "heldout" and seen_asset_ids is None:
            raise ValueError(
                "strict heldout assets require --benchmark-seen-assets-manifest"
            )
        if args.benchmark_asset_split == "heldout_variants":
            if self.seen_assets_manifest is None:
                raise ValueError(
                    "heldout_variants requires --benchmark-seen-assets-manifest"
                )
            seen_asset_ids, seen_variant_ids = verify_training_asset_variant_manifest(
                self.seen_assets_manifest
            )
        self.assets = convert_parcel_assets(
            args.parcel_count,
            args.seed,
            asset_split=args.benchmark_asset_split,
            seen_asset_ids=seen_asset_ids,
            seen_variant_ids=seen_variant_ids,
        )
        print(f"[{ACTIVE_SCENE_NAME}] constructing IsaacLab scene", flush=True)
        print("[depalletize] creating SimulationContext", flush=True)
        self.sim = SimulationContext(
            sim_utils.SimulationCfg(
                dt=0.01,
                render_interval=2,
                device="cpu",
                gravity=(0.0, 0.0, -9.81),
                enable_scene_query_support=True,
            )
        )
        print("[depalletize] creating InteractiveScene", flush=True)
        scene_cfg_kwargs = {}
        if ACTIVE_SCENE_NAME == "conveyor":
            # The GUI viewport is the live operator view. A second 1280x720
            # monitor render product is needed only by the MP4 recorder.
            scene_cfg_kwargs["include_monitor_camera"] = bool(args.record_video)
        self.scene = InteractiveScene(
            ACTIVE_BUILD_SCENE_CFG(self.assets, args.seed, **scene_cfg_kwargs)
        )
        self.parcel_collision_accuracy = None
        if args.scenario == 'conveyor' and args.parcel_collision_fidelity == 'surface-aligned':
            import omni.usd
            from isaaclab_pipeline.parcel_collision import configure_surface_aligned_collisions
            self.parcel_collision_accuracy = configure_surface_aligned_collisions(
                omni.usd.get_context().get_stage(),
                [f'{self.scene.env_prim_paths[0]}/Parcel_{index:02d}' for index in range(args.parcel_count)])
        create_piper_surface_gripper(
            f"{self.scene.env_prim_paths[0]}/Robot/ee_link"
        )
        self.contact_diagnostics = None
        if args.record_contact_diagnostics:
            import omni.usd
            from isaaclab_pipeline.contact_diagnostics import SimulationContactRecorder

            self.contact_diagnostics = SimulationContactRecorder(
                omni.usd.get_context().get_stage(),
                self.scene.env_prim_paths[0],
                lambda: (getattr(self, "frame_count", 0), getattr(self, "active_stage", "idle")),
            )
        self.scene2_contact_material = None
        if args.scenario == "conveyor":
            self.scene2_contact_material = self._bind_scene2_contact_materials()
        print("[depalletize] resetting simulation", flush=True)
        if args.scenario == "conveyor":
            self.sim.set_camera_view(
                eye=(-1.55, -1.75, 1.45), target=(0.55, 0.0, 0.27)
            )
        else:
            self.sim.set_camera_view(
                eye=(2.0, -2.1, 1.65), target=(0.65, -0.1, 0.35)
            )
        self.sim.reset()
        self.scene.reset()
        print("[depalletize] IsaacLab scene ready", flush=True)
        self.dt = self.sim.get_physics_dt()
        self.realtime_pacing = bool(
            (not args.headless or args.headless_realtime_pacing)
            and not args.disable_realtime_pacing
        )
        self.realtime_pacer = RealtimePacer(
            self.dt,
            # Recover at most one physics frame after a viewport overrun. This
            # absorbs an ordinary 20 ms render without allowing a rare long
            # frame to trigger a burst of back-to-back physics updates.
            max_catchup_s=self.dt,
            idle_rebase_s=max(0.03, 1.0 / args.viewport_render_hz),
        )
        self.pacing_sleep_seconds = 0.0
        self.pacing_overrun_steps = 0
        self.maximum_pacing_overrun_seconds = 0.0
        self.pacing_rebase_steps = 0
        self.pacing_dropped_lag_seconds = 0.0
        self.pacing_catchup_steps = 0
        self.render_scheduler = AdaptiveRenderScheduler(
            self.dt,
            target_hz=args.viewport_render_hz,
            minimum_hz=args.viewport_min_render_hz,
            adaptive=not args.disable_adaptive_viewport_rendering,
        )
        self.viewport_render_stride = self.render_scheduler.effective_stride
        self.render_metrics = {
            "requested_steps": 0,
            "rendered_steps": 0,
            "viewport_rendered_steps": 0,
            "forced_rendered_steps": 0,
            "video_rendered_steps": 0,
            "skipped_viewport_steps": 0,
            "render_wall_seconds": 0.0,
            "nonrender_wall_seconds": 0.0,
            "maximum_render_step_wall_s": 0.0,
            "maximum_nonrender_step_wall_s": 0.0,
        }
        self.robot = self.scene["robot"]
        self.parcels = self.scene["parcels"]
        self.benchmark_dynamics = self._apply_benchmark_dynamics()
        self.camera = self.scene["rgbd_camera"]
        self.monitor_camera = (
            self.scene["monitor_camera"]
            if "monitor_camera" in self.scene.sensors
            else None
        )
        self.gripper = self.scene["surface_gripper"]
        self.arm_joint_ids, self.arm_joint_names = self.robot.find_joints(
            list(PIPER_ARM_JOINT_NAMES),
            preserve_order=True,
        )
        self.arm_joint_command_lower = torch.as_tensor(
            [
                PIPER_JOINT_LIMITS[name][0] + PIPER_JOINT_COMMAND_MARGIN_RAD
                for name in self.arm_joint_names
            ],
            dtype=torch.float32,
        )
        self.arm_joint_command_upper = torch.as_tensor(
            [
                PIPER_JOINT_LIMITS[name][1] - PIPER_JOINT_COMMAND_MARGIN_RAD
                for name in self.arm_joint_names
            ],
            dtype=torch.float32,
        )
        self.ee_body_id = self.robot.find_bodies("ee_link")[0][0]
        self.camera_clear_body_ids = [
            self.robot.find_bodies(name)[0][0]
            for name in ("link2", "link3", "link4", "link5", "link6", "ee_link")
        ]
        self.ee_jacobian_id = self.ee_body_id - 1
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls"
            ),
            num_envs=1,
            device="cpu",
        )
        self.blacklist = []
        from isaaclab_pipeline.execution_failures import FailedExtractionRegistry
        self.failed_extractions = FailedExtractionRegistry()
        self.execution_failure_streak = 0
        self.perceived_boxes = []
        self.prediction_normal_metrics = None
        self.delivered_boxes = []
        self.robot_released_parcels = set()
        self.trajectories = []
        self.active_tcp_trace = None
        self.active_stage = "idle"
        self.events = []
        self.stage_timings = []
        self.successful_picks = 0
        self.empty_cycles = 0
        self.exception_cycles = 0
        self.frame_count = 0
        self.video = None
        self.video_summary = None
        if args.record_video:
            self.video = AsyncVideoWriter(
                self.out_dir / "run.mp4", 20.0, (1280, 720)
            )
        self.perception = None
        self.prefetched_perception = None
        self.conveyor_advance_tasks = []
        self.conveyor_advance_records = []
        self.planner = None
        self.planner_executor = None
        self.scene2_predrop_cache = []
        self.io_executor = None
        self.diagnostic_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="diagnostics")
        self.diagnostic_futures = []
        home_tensor = torch.as_tensor([HOME_JOINTS], dtype=torch.float32)
        zero_velocity = torch.zeros_like(home_tensor)
        self.robot.write_joint_state_to_sim(
            home_tensor,
            zero_velocity,
            joint_ids=self.arm_joint_ids,
        )
        self.robot.set_joint_position_target(home_tensor, joint_ids=self.arm_joint_ids)
        self.robot.set_joint_velocity_target(
            zero_velocity, joint_ids=self.arm_joint_ids
        )
        self.robot.write_data_to_sim()
        self._settle_scene(max(0, int(args.settle_seconds / self.dt)))
        self.initial_scene2_parcel_audit = None
        if args.scenario == "conveyor":
            self.initial_scene2_parcel_audit = self.audit_scene2_parcel_states(
                self.out_dir / "initial_settle"
            )
        if args.dynamics_timing and not args.skip_curobo:
            from isaaclab_pipeline.dynamics_client import DynamicsClient
            self.dynamics_client = DynamicsClient()
            self.lookahead_dynamics_client = DynamicsClient()
        if not args.skip_perception:
            print("[depalletize] starting persistent perception workers", flush=True)
            self.perception = PerceptionWorkerClient(args.checkpoint)
            self.io_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="perception-receive"
            )
        if not args.skip_curobo:
            print("[depalletize] warming up cuRobo", flush=True)
            self.planner = Ur10CuroboPlanner(seed=args.seed, warmup=True)
            self.planner.reuse_loaded_collision_proofs = bool(args.dynamics_timing)
            self.planner.reuse_unloaded_collision_proofs = bool(args.dynamics_timing)
            self.planner.motion_reference_speed_limits = ROBOT_JOINT_SPEED_LIMITS_RAD_S
            self.planner.motion_reference_acceleration_limits = (
                np.full(6, 5.) if args.piper_control_mode == 'acceleration' else None)
            self.planner_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="curobo-planner"
            )
            if ACTIVE_SCENE_NAME == "conveyor":
                self._initialize_scene2_predrop_cache()
            self.lookahead_planner = None
            if ACTIVE_SCENE_NAME == "conveyor" and self.planner.robot_family == "piper":
                self.lookahead_planner = Ur10CuroboPlanner(seed=args.seed, warmup=True)
                self.lookahead_planner.motion_reference_speed_limits = ROBOT_JOINT_SPEED_LIMITS_RAD_S
                self.lookahead_planner.motion_reference_acceleration_limits = self.planner.motion_reference_acceleration_limits
                self.lookahead_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="next-pick")
            self.next_pick_context = None
            self.next_pick_future = None
            print("[depalletize] cuRobo ready", flush=True)
        self._write_run_configuration()
        if args.fk_check_samples:
            print(
                f"[depalletize] checking FK at {args.fk_check_samples} states", flush=True
            )
            self.validate_fk(args.fk_check_samples)
            print("[depalletize] FK check complete", flush=True)

    def _initialize_scene2_predrop_cache(self):
        """Precompute three fixed-height upright conveyor placement branches."""
        from isaaclab_pipeline.piper_camera_kinematics import camera_link_points
        fixed = scene2_fixed_drop_option(
            {
                "release_position": [0.0, 0.0, SCENE2_BELT_TOP_Z_M + 0.20],
                "predrop_position": [
                    0.0,
                    0.0,
                    SCENE2_TRANSPORT_CLEARANCE_TCP_Z_M,
                ],
            }
        )
        base_height = max(
            float(self.transport_clearance_tcp_z),
            float(SCENE2_TRANSPORT_CLEARANCE_TCP_Z_M),
        ) + 0.01
        heights = [base_height + 0.03 * index for index in range(3)]
        upright_quaternions = tuple(
            suction_tcp_orientations([0.0, 0.0, 1.0], roll_count=8)
        )
        targets = [
            (
                [
                    float(fixed["predrop_position"][0]),
                    float(fixed["predrop_position"][1]),
                    float(height),
                ],
                roll_index,
                tuple(quaternion),
            )
            for height in heights
            for roll_index, quaternion in enumerate(upright_quaternions)
        ]
        joint_names, joint_positions = self.joint_state()
        started = time.perf_counter()
        if (
            self.args.suction_ik_solver == "analytic"
            and self.planner.robot_family == "piper"
        ):
            analytic_records = self.planner.analytic_batch_goal_candidates(
                joint_names,
                joint_positions,
                [target[0] for target in targets],
                [target[2] for target in targets],
            )
            records = [
                {
                    "success": bool(candidates),
                    "joint_positions": (
                        candidates[0]["joint_positions"] if candidates else None
                    ),
                    "joint_candidates": [
                        candidate["joint_positions"] for candidate in candidates
                    ],
                    "solution_count": len(candidates),
                    "continuity_cost": (
                        candidates[0]["continuity_cost"] if candidates else None
                    ),
                    "ik_solver": "piper_ikfast",
                }
                for candidates in analytic_records
            ]
        else:
            records = self.planner.batch_pose_solutions(
                joint_names,
                joint_positions,
                [target[0] for target in targets],
                [target[2] for target in targets],
                return_seeds=24,
            )
        elapsed = time.perf_counter() - started
        self.scene2_predrop_cache = [
            {
                "height_m": float(position[2]),
                "position_m": position,
                "drop_roll_index": int(roll_index),
                "quaternion_wxyz": quaternion,
                "success": bool(record["success"]),
                "joint_positions": record.get("joint_positions"),
                "joint_candidates": record.get("joint_candidates", []),
                "solution_count": int(record.get("solution_count", 0)),
                "continuity_cost": record.get("continuity_cost"),
                "ik_solver": record.get("ik_solver", "curobo_numeric"),
                "warmup_batch_wall_s": elapsed,
            }
            for (position, roll_index, quaternion), record in zip(targets, records)
        ]
        for item in self.scene2_predrop_cache:
            item["camera_clear"] = bool(
                item["success"] and scene2_robot_links_clear_of_slope_camera(
                    camera_link_points(item["joint_positions"])
                )
            )
        # Cache warmup must not perturb the deterministic suction IK sequence.
        self.planner.reset_seed()

    def _scene2_cached_drop_options(self, option):
        """Return every cached wrist roll at the lowest usable drop height."""
        requested_height = float(option["predrop_position"][2])
        compatible = [
            item
            for item in self.scene2_predrop_cache
            if item["success"] and item["height_m"] >= requested_height - 1e-6
        ]
        if (
            not compatible
            and self.planner.robot_family == "piper"
            and self.args.suction_ik_solver == "analytic"
        ):
            # Piper's fixed upright wrist workspace ends just below the tallest
            # parcel-specific predrop request.  Its 600 mm cached branch still
            # leaves the carried parcel clear of the belt for these requests;
            # use it only within this bounded 30 mm clearance adjustment.
            compatible = [
                item
                for item in self.scene2_predrop_cache
                if item["success"] and item["height_m"] >= requested_height - 0.030
            ]
        if not compatible:
            if self.planner.robot_family == "piper" and self.args.suction_ik_solver == "analytic":
                return [
                    {**option, "drop_roll_index": index,
                     "drop_quaternion_wxyz": tuple(quaternion)}
                    for index, quaternion in enumerate(
                        suction_tcp_orientations([0., 0., 1.], roll_count=8)
                    )
                ]
            return [option]
        # Keep the lowest usable cached predrop for every equivalent wrist
        # roll. A single roll can reach the predrop but fail at the parcel-
        # specific low release height, forcing an avoidable 50 mm drop.
        selected_by_roll = {}
        for item in compatible:
            roll_index = int(item["drop_roll_index"])
            key = (
                float(item["height_m"]),
                not item.get("camera_clear", False),
                float(item.get("continuity_cost") or 0.0),
            )
            previous = selected_by_roll.get(roll_index)
            if previous is None or key < previous[0]:
                selected_by_roll[roll_index] = (key, item)
        selected = [
            pair[1]
            for pair in sorted(
                selected_by_roll.values(),
                key=lambda pair: (
                    not pair[1].get("camera_clear", False),
                    pair[0][0],
                    pair[0][2],
                ),
            )
        ]
        return [
            {
                **option,
                "predrop_position": list(item["position_m"]),
                "drop_roll_index": int(item["drop_roll_index"]),
                "drop_quaternion_wxyz": tuple(item["quaternion_wxyz"]),
                "predrop_joint_positions": list(item["joint_positions"]),
                "predrop_joint_candidates": list(item["joint_candidates"]),
                "predrop_joint_source": "startup_fixed_height_cache",
                "predrop_camera_clear": bool(item.get("camera_clear", False)),
                "requested_predrop_height_m": requested_height,
                "cached_predrop_height_m": float(item["height_m"]),
            }
            for item in selected
        ]

    def _scene2_cached_drop_option(self, option):
        """Compatibility helper returning the startup-nearest cached roll."""
        return self._scene2_cached_drop_options(option)[0]

    def _scene2_early_drop_contract(
        self,
        target_name,
        target_box,
        contact_tcp_position,
        lift_position,
        drop_quaternion,
    ):
        """Build Scene 2's fixed placement before the short lift executes."""
        target_box_at_lift = dict(target_box)
        target_box_at_lift["center"] = (
            np.asarray(target_box["center"], dtype=np.float64)
            + np.asarray(lift_position, dtype=np.float64)
            - np.asarray(contact_tcp_position, dtype=np.float64)
        ).tolist()
        drop_target = choose_drop_target(
            [target_box_at_lift],
            target_name,
            lift_position,
            DROP_INTERIOR_MIN_B,
            DROP_INTERIOR_MAX_B,
            predrop_clearance_m=self.drop_predrop_clearance,
            minimum_release_tcp_z=SCENE2_BELT_TOP_Z_M + 0.01,
            support_floor_z=SCENE2_BELT_TOP_Z_M,
        )
        target_rotation = quat_wxyz_to_matrix(target_box["quaternion_wxyz"])
        target_vertical_extent_m = float(
            2.0
            * (
                np.abs(target_rotation)
                @ (np.asarray(target_box["dimensions"], dtype=np.float64) * 0.5)
            )[2]
        )
        options = [
            {
                **option,
                "drop_roll_index": int(option.get("drop_roll_index", 0)),
                "drop_quaternion_wxyz": tuple(
                    option.get("drop_quaternion_wxyz", drop_quaternion)
                ),
                "force_overhead_corridor": target_vertical_extent_m >= 0.15,
            }
            for option in self._scene2_cached_drop_options(
                scene2_fixed_drop_option(drop_target["alternatives"][0])
            )
        ]
        if (
            options
            and getattr(getattr(self, "args", None), "suction_ik_solver", None)
            == "analytic"
            and getattr(getattr(self, "planner", None), "robot_family", None)
            == "piper"
        ):
            joint_names, joint_positions = self.joint_state()
            release_records = self.planner.analytic_batch_goal_candidates(
                joint_names,
                joint_positions,
                [option["release_position"] for option in options],
                [option["drop_quaternion_wxyz"] for option in options],
            )
            options = sorted(
                (
                    {
                        **option,
                        "exact_release_analytic_ik": bool(candidates),
                        "exact_release_analytic_solution_count": len(candidates),
                    }
                    for option, candidates in zip(options, release_records)
                ),
                key=lambda option: (
                    not option["exact_release_analytic_ik"],
                    not option.get("predrop_camera_clear", False),
                    float(option.get("cached_predrop_height_m", float("inf"))),
                    int(option.get("drop_roll_index", 0)),
                ),
            )
            if not any(option['exact_release_analytic_ik'] for option in options):
                from isaaclab_pipeline.geometry import cached_release_height_options
                reachable = cached_release_height_options(
                    scene2_fixed_drop_option(drop_target['alternatives'][0]),
                    getattr(self, 'scene2_predrop_cache', []))
                options = [*reachable, *options]
        option = options[0]
        drop_target.update(
            {
                "release_position": option["release_position"],
                "predrop_position": option["predrop_position"],
                "early_fixed_contract": True,
                "target_vertical_extent_m": target_vertical_extent_m,
            }
        )
        return {"target": drop_target, "options": options}

    def _bind_scene2_contact_materials(self):
        """Apply one explicit, high-friction material to the chute and parcels.

        Parcel USDs carry their own nested collision meshes, so configuring only
        the top-level RigidObject leaves PhysX using the authored default on the
        actual contact geometry.  IsaacLab's nested binding utility resolves
        those collision descendants before the first simulation reset.
        """
        material_path = "/World/PhysicsMaterials/Scene2ParcelChuteFriction"
        material_cfg = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.20,
            dynamic_friction=1.05,
            restitution=0.0,
            friction_combine_mode="max",
        )
        material_cfg.func(material_path, material_cfg)
        env_path = self.scene.env_prim_paths[0]
        targets = [f"{env_path}/feed_slope"]
        targets.extend(
            f"{env_path}/Parcel_{index:02d}" for index in range(self.args.parcel_count)
        )
        # ``bind_physics_material`` is a nested utility and intentionally
        # returns ``None``. Enumerate collision prims first so the run record
        # proves which physical contact shapes were targeted.
        from pxr import UsdPhysics

        collision_paths = []
        for target_path in targets:
            collision_paths.extend(
                prim.GetPath().pathString
                for prim in sim_utils.get_all_matching_child_prims(
                    target_path,
                    lambda prim: prim.HasAPI(UsdPhysics.CollisionAPI),
                )
            )
            sim_utils.bind_physics_material(target_path, material_path)
        result = {
            "material_path": material_path,
            "static_friction": material_cfg.static_friction,
            "dynamic_friction": material_cfg.dynamic_friction,
            "friction_combine_mode": material_cfg.friction_combine_mode,
            "bound_target_paths": targets,
            "bound_collision_paths": collision_paths,
            "bound_collision_count": len(collision_paths),
            "requested_target_count": len(targets),
        }
        print(
            "[conveyor] bound Scene 2 contact material to "
            f"{len(collision_paths)} collision prims under {len(targets)} roots",
            flush=True,
        )
        return result

    def _apply_benchmark_dynamics(self):
        """Apply deterministic mass, material, and CoM shifts to parcel bodies."""
        enabled = bool(
            not math.isclose(self.args.benchmark_mass_scale_min, 1.0)
            or not math.isclose(self.args.benchmark_mass_scale_max, 1.0)
            or not math.isclose(self.args.benchmark_friction_min, 1.0)
            or not math.isclose(self.args.benchmark_friction_max, 1.0)
            or self.args.benchmark_com_shift_mm > 0
        )
        if not enabled:
            return {
                "enabled": False,
                "mass_scale_range": [1.0, 1.0],
                "friction_range": [1.0, 1.0],
                "com_shift_limit_mm": 0.0,
            }
        view = self.parcels.root_physx_view
        generator = torch.Generator(device="cpu").manual_seed(
            int(self.args.seed) + 6700417
        )
        masses = view.get_masses().clone()
        body_count = masses.shape[0]
        indices = torch.arange(body_count, dtype=torch.int64, device="cpu")
        mass_scale = torch.empty_like(masses).uniform_(
            self.args.benchmark_mass_scale_min,
            self.args.benchmark_mass_scale_max,
            generator=generator,
        )
        masses *= mass_scale
        view.set_masses(masses, indices)
        inertias = view.get_inertias().clone()
        inertias *= mass_scale.reshape(body_count, 1)
        view.set_inertias(inertias, indices)

        coms = view.get_coms().clone()
        com_limit_m = self.args.benchmark_com_shift_mm / 1000.0
        com_shift = torch.empty((body_count, 3), dtype=coms.dtype).uniform_(
            -com_limit_m, com_limit_m, generator=generator
        )
        coms[:, :3] += com_shift
        view.set_coms(coms, indices)

        materials = view.get_material_properties().clone()
        static_friction = torch.empty(
            materials.shape[:2], dtype=materials.dtype
        ).uniform_(
            self.args.benchmark_friction_min,
            self.args.benchmark_friction_max,
            generator=generator,
        )
        dynamic_friction = torch.empty_like(static_friction).uniform_(
            self.args.benchmark_friction_min,
            self.args.benchmark_friction_max,
            generator=generator,
        )
        dynamic_friction = torch.minimum(dynamic_friction, static_friction)
        materials[..., 0] = static_friction
        materials[..., 1] = dynamic_friction
        materials[..., 2] = 0.0
        view.set_material_properties(materials, indices)
        return {
            "enabled": True,
            "seed": int(self.args.seed) + 6700417,
            "mass_scale_range": [
                self.args.benchmark_mass_scale_min,
                self.args.benchmark_mass_scale_max,
            ],
            "mass_scales": mass_scale.reshape(-1).tolist(),
            "masses_kg": masses.reshape(-1).tolist(),
            "friction_range": [
                self.args.benchmark_friction_min,
                self.args.benchmark_friction_max,
            ],
            "static_friction": static_friction.tolist(),
            "dynamic_friction": dynamic_friction.tolist(),
            "com_shift_limit_mm": self.args.benchmark_com_shift_mm,
            "com_shift_m": com_shift.tolist(),
            "network_observes_dynamics_truth": False,
        }

    def _write_run_configuration(self):
        frequency_governors = cpu_frequency_governors()
        energy_preferences = cpu_energy_performance_preferences()
        power_profile = cpu_power_profile()
        governor_performance = bool(
            frequency_governors
            and set(frequency_governors.values()) == {"performance"}
        )
        write_json(
            self.out_dir / "run_config.json",
            {
                "seed": self.args.seed,
                "runtime_source_sha256": runtime_source_manifest(),
                "random_seed_scope": ["python", "numpy", "torch", "torch_cuda", "curobo"],
                "parcel_count": self.args.parcel_count,
                "max_picks": self.args.max_picks,
                "return_home_between_picks": self.args.return_home_between_picks,
                "pick_transition_mode": (
                    "legacy_home"
                    if self.args.return_home_between_picks
                    else "continuous_prefetch"
                ),
                "scenario": ACTIVE_SCENE_NAME,
                "scene2_contact_material": self.scene2_contact_material,
                "parcel_collision_accuracy": self.parcel_collision_accuracy,
                "benchmark_dynamics": self.benchmark_dynamics,
                "benchmark_asset_split": self.args.benchmark_asset_split,
                "benchmark_seen_assets_manifest": (
                    str(self.args.benchmark_seen_assets_manifest.resolve())
                    if self.args.benchmark_seen_assets_manifest is not None
                    else None
                ),
                "benchmark_seen_assets_manifest_sha256": (
                    self.seen_assets_manifest.get("sha256")
                    if self.seen_assets_manifest is not None
                    else None
                ),
                "benchmark_asset_variants": [
                    {
                        "asset_id": asset.asset_id,
                        "variant_id": asset.variant_id,
                        "variant_protocol": asset.variant_protocol,
                        "dimension_scale": list(asset.dimension_scale),
                        "appearance_id": asset.appearance_id,
                        "appearance_sha256": asset.appearance_sha256,
                    }
                    for asset in self.assets
                ],
                "initial_scene2_parcel_audit": self.initial_scene2_parcel_audit,
                "checkpoint": self.args.checkpoint.resolve(),
                "simulation_device": "cpu",
                "cpu_frequency_governors": frequency_governors,
                "cpu_energy_performance_preferences": energy_preferences,
                "cpu_power_profile": power_profile,
                "cpu_performance_mode_active": governor_performance,
                "planner_device": "cuda:0" if self.planner else None,
                "perception_home_joints_rad": HOME_JOINTS,
                "release_settle_seconds": self.args.release_settle_seconds,
                "minimum_continuous_hold_tcp_z_m": self.minimum_continuous_hold_tcp_z,
                "perception_transit_enabled": not self.args.disable_perception_transit,
                "perception_transit_tcp_m": PERCEPTION_TRANSIT_TCP_M,
                "perception_transit_seconds": self.args.perception_transit_seconds,
                "record_ik_diagnostics": self.args.record_ik_diagnostics,
                "dls_stall_seconds": self.args.dls_stall_seconds,
                "cartesian_motion_profile": "minimum_jerk",
                "cartesian_linear_speed_m_s": self.args.cartesian_linear_speed,
                "cartesian_angular_speed_rad_s": self.args.cartesian_angular_speed,
                "cartesian_min_duration_s": self.args.cartesian_min_duration,
                "dls_max_joint_speed_rad_s": self.args.dls_max_joint_speed,
                "release_lower_duration_s": self.args.release_lower_duration,
                "release_retreat_duration_s": self.args.release_retreat_duration,
                "transport_min_duration_s": self.args.transport_min_duration,
                "transport_tcp_speed_m_s": self.args.transport_tcp_speed,
                "transport_clearance_tcp_z_m": self.transport_clearance_tcp_z,
                "drop_predrop_clearance_m": self.drop_predrop_clearance,
                "scene2_predrop_cache": self.scene2_predrop_cache,
                "dense_stack_mode": self.dense_stack_mode,
                "same_frame_retry_limit": self.same_frame_retry_limit,
                "planning_retry_limit": self.planning_retry_limit,
                "lift_min_duration_s": self.args.lift_min_duration,
                "scene2_short_lift_ik": (
                    "piper_ikfast"
                    if self.planner is not None
                    and self.planner.robot_family == "piper"
                    and self.args.suction_ik_solver == "analytic"
                    else "curobo_numeric"
                ),
                "scene2_short_lift_collision_samples": (
                    SCENE2_LIFT_COLLISION_SAMPLE_COUNT
                ),
                "scene2_short_lift_startup_phase_blend": (
                    SCENE2_LIFT_STARTUP_PHASE_BLEND
                ),
                "scene2_attach_settle_steps": {
                    "minimum": (1 if self.args.motion_limit_policy == "joint-model"
                                else SCENE2_ATTACH_SETTLE_MIN_STEPS),
                    "maximum": SCENE2_ATTACH_SETTLE_MAX_STEPS,
                },
                "scene2_attach_settle_max_joint_speed_rad_s": (
                    SCENE2_ATTACH_SETTLE_MAX_JOINT_SPEED_RAD_S
                ),
                "scene2_attach_world_reuse_max_drift_m": (
                    SCENE2_ATTACH_WORLD_REUSE_MAX_DRIFT_M
                ),
                "execution_joint_speed_limit_rad_s": np.minimum(
                    ROBOT_JOINT_SPEED_LIMITS_RAD_S,
                    np.inf if self.args.motion_limit_policy == "joint-model"
                    else float(self.args.execution_joint_speed_limit),
                ).tolist(),
                "motion_limit_policy": self.args.motion_limit_policy,
                "piper_control_mode": self.args.piper_control_mode,
                "piper_acceleration_timing": self.args.piper_acceleration_timing,
                "piper_dynamics_interpolation": self.args.piper_dynamics_interpolation,
                "piper_loaded_route_hints": self.args.piper_loaded_route_hints,
                "piper_precommit_delivery": self.args.piper_precommit_delivery,
                "piper_speculative_capture_rise_m": self.args.piper_speculative_capture_rise,
                "piper_early_refresh_enabled": self.args.piper_early_refresh,
                "piper_early_refresh_camera_policy": self.args.piper_early_refresh_camera_policy,
                "piper_early_refresh_selection_policy": self.args.piper_early_refresh_selection_policy,
                "actuator_torque_limit_nm": 16.0,
                "robot_gravity_enabled": True,
                "reference_acceleration_limit_rad_s2": (
                    5.0 if self.args.piper_control_mode == 'acceleration' else None
                ),
                "execution_joint_acceleration_limit_rad_s2": (
                    None
                    if self.args.motion_limit_policy == "joint-model"
                    else float(self.args.execution_joint_acceleration_limit)
                ),
                "robot_tcp_speed_limit_m_s": (
                    None if self.args.motion_limit_policy == "joint-model"
                    else ROBOT_TCP_SPEED_LIMIT_M_S),
                "predrop_command_tcp_speed_limit_m_s": (
                    None if self.args.motion_limit_policy == "joint-model"
                    else PREDROP_COMMAND_TCP_SPEED_LIMIT_M_S
                ),
                "tcp_speed_governor_soft_limit_ratio": (
                    TCP_SPEED_GOVERNOR_SOFT_LIMIT_RATIO
                ),
                "trajectory_timing_mode": self.args.motion_limit_policy,
                "execution_tcp_speed_limits_m_s": (
                    {} if self.args.motion_limit_policy == "joint-model"
                    else EXECUTION_TCP_SPEED_LIMIT_M_S),
                "tracking_controller_mode": (
                    "time_law_with_endpoint_convergence"
                    if self.args.motion_limit_policy == "joint-model"
                    else "adaptive_progress_governor"
                ),
                "tracking_governor_acceleration_per_s": self.args.tracking_governor_acceleration,
                "tracking_governor_braking_per_s": self.args.tracking_governor_braking,
                "trajectory_velocity_feedforward": self.args.trajectory_velocity_feedforward,
                "transition_velocity_feedforward": self.args.transition_velocity_feedforward,
                "short_lift_tcp_tolerance_m": SHORT_LIFT_TCP_TOLERANCE_M,
                "maximum_physical_lift_lateral_error_m": (
                    MAX_LIFT_LATERAL_ERROR_M
                ),
                "maximum_physical_lift_rotation_error_rad": (
                    MAX_LIFT_ROTATION_ERROR_RAD
                ),
                "interpolated_joint_speed_rad_s": self.args.interpolated_joint_speed,
                "free_space_tcp_tolerance_m": FREE_SPACE_TCP_TOLERANCE_M,
                "joint_tracking_tolerance_rad": JOINT_TRACKING_TOLERANCE_RAD,
                "maximum_cartesian_tracking_error_m": MAX_CARTESIAN_TRACKING_ERROR_M,
                "drop_planning_mode": "parallel_with_lift",
                "drop_plan_attempts": self.args.drop_plan_attempts,
                "drop_plan_timeout_s": self.args.drop_plan_timeout,
                "drop_plan_total_timeout_s": self.args.drop_plan_total_timeout,
                "suction_plan_total_timeout_s": (
                    self.args.suction_plan_total_timeout
                ),
                "viewport_render_hz": self.args.viewport_render_hz,
                "viewport_render_stride": self.viewport_render_stride,
                "viewport_min_render_hz": self.args.viewport_min_render_hz,
                "adaptive_viewport_rendering": bool(
                    not self.args.disable_adaptive_viewport_rendering
                ),
                "recording_render_hz": 20.0 if self.video is not None else None,
                "render_schedule_mode": (
                    "shared_viewport_and_video"
                    if self.video is not None
                    else "adaptive_budgeted_viewport"
                    if not self.args.disable_adaptive_viewport_rendering
                    else "fixed_rate_viewport"
                ),
                "realtime_pacing": self.realtime_pacing,
                "realtime_pacing_mode": "single_physics_step_catchup",
                "rendering_mode": self.args.rendering_mode,
                "monitor_render_product_enabled": self.monitor_camera is not None,
                "perception_workspace_robot_m": {
                    "min": PICKUP_MIN_B,
                    "max": PICKUP_MAX_B,
                },
                "sam_prompts": ["package", "box", "parcel", "object"],
                "camera_intrinsics_contract": d435_intrinsics_contract(),
                "assets": [asdict(asset) for asset in self.assets],
                "perception_ready": self.perception.ready if self.perception else None,
                "surface_gripper_prims": self.surface_gripper_prim_diagnostics(),
            },
        )

    def surface_gripper_prim_diagnostics(self):
        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        records = []
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if "SurfaceGripper" not in path:
                continue
            record = {"path": path, "type": prim.GetTypeName()}
            if prim.IsA(UsdGeom.Xformable):
                transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
                translation = transform.ExtractTranslation()
                quaternion = transform.ExtractRotationQuat()
                imaginary = quaternion.GetImaginary()
                record["position_w"] = list(translation)
                record["quaternion_wxyz"] = [
                    quaternion.GetReal(),
                    imaginary[0],
                    imaginary[1],
                    imaginary[2],
                ]
            record["attributes"] = {
                attribute.GetName(): attribute.Get()
                for attribute in prim.GetAttributes()
                if any(
                    token in attribute.GetName().lower()
                    for token in ("grip", "distance", "axis", "direction")
                )
            }
            record["relationships"] = {
                relationship.GetName(): [str(target) for target in relationship.GetTargets()]
                for relationship in prim.GetRelationships()
            }
            records.append(record)
            for relationship in prim.GetRelationships():
                if relationship.GetName() != "isaac:attachmentPoints":
                    continue
                for target in relationship.GetTargets():
                    target_prim = stage.GetPrimAtPath(target)
                    target_record = {
                        "path": str(target),
                        "type": target_prim.GetTypeName(),
                        "attributes": {
                            attribute.GetName(): str(attribute.Get())
                            for attribute in target_prim.GetAttributes()
                        },
                        "relationships": {
                            relation.GetName(): [str(item) for item in relation.GetTargets()]
                            for relation in target_prim.GetRelationships()
                        },
                    }
                    if target_prim.IsA(UsdGeom.Xformable):
                        transform = UsdGeom.Xformable(
                            target_prim
                        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        translation = transform.ExtractTranslation()
                        quaternion = transform.ExtractRotationQuat()
                        imaginary = quaternion.GetImaginary()
                        target_record["position_w"] = list(translation)
                        target_record["quaternion_wxyz"] = [
                            quaternion.GetReal(),
                            imaginary[0],
                            imaginary[1],
                            imaginary[2],
                        ]
                    records.append(target_record)
        return records

    def _step(self, render=False, force_render=False):
        step_started = time.perf_counter()
        next_frame = self.frame_count + 1
        video_frame_due = bool(self.video is not None and next_frame % 5 == 0)
        render_requested = bool(render or force_render or video_frame_due)
        render_reason = None
        if force_render:
            render = True
            render_reason = "forced_sensor"
        elif self.video is not None:
            # One render services both the viewport and the 20 Hz recorder. Taking
            # the union of both schedules can exceed the requested GUI rate.
            render = video_frame_due
            render_reason = "video" if render else None
        elif render and not self.args.headless:
            render = self.render_scheduler.should_render(
                next_frame, requested=True
            )
            if render:
                render_reason = "viewport"
            else:
                self.render_metrics["skipped_viewport_steps"] += 1
        else:
            render = bool(render)
            render_reason = "explicit" if render else None
        if render_requested:
            self.render_metrics["requested_steps"] += 1
        self._service_conveyor_advance_before_step()
        self.scene.write_data_to_sim()
        simulation_step_started = time.perf_counter()
        # Kit's rendered step advances by rendering_dt (two physics ticks in
        # this scene). Commands and scene buffers must advance exactly one dt.
        self.sim.step(render=False)
        if render:
            self.sim.render()
        simulation_step_wall = time.perf_counter() - simulation_step_started
        self.scene.update(self.dt)
        self.frame_count += 1
        self._service_conveyor_advance_after_step()
        if render:
            self.render_metrics["rendered_steps"] += 1
            self.render_metrics["render_wall_seconds"] += simulation_step_wall
            self.render_metrics["maximum_render_step_wall_s"] = max(
                self.render_metrics["maximum_render_step_wall_s"],
                simulation_step_wall,
            )
            if render_reason == "viewport":
                self.render_metrics["viewport_rendered_steps"] += 1
                self.render_scheduler.record_render_cost(simulation_step_wall)
                self.viewport_render_stride = (
                    self.render_scheduler.effective_stride
                )
            elif render_reason == "forced_sensor":
                self.render_metrics["forced_rendered_steps"] += 1
            elif render_reason == "video":
                self.render_metrics["video_rendered_steps"] += 1
        else:
            self.render_metrics["nonrender_wall_seconds"] += simulation_step_wall
            self.render_metrics["maximum_nonrender_step_wall_s"] = max(
                self.render_metrics["maximum_nonrender_step_wall_s"],
                simulation_step_wall,
            )
        if self.active_tcp_trace is not None and (self.args.record_dynamics or self.frame_count % 2 == 0):
            _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
            tcp_position = ee_position + quat_wxyz_to_matrix(
                ee_quaternion
            ) @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
            ee_quaternion_w = (
                self.robot.data.body_quat_w[0, self.ee_body_id]
                .detach()
                .cpu()
                .numpy()
            )
            tcp_offset_w = quat_wxyz_to_matrix(ee_quaternion_w) @ np.asarray(
                [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
            )
            tcp_velocity_w = (
                self.robot.data.body_lin_vel_w[0, self.ee_body_id]
                .detach()
                .cpu()
                .numpy()
                + np.cross(
                    self.robot.data.body_ang_vel_w[0, self.ee_body_id]
                    .detach()
                    .cpu()
                    .numpy(),
                    tcp_offset_w,
                )
            )
            root_rotation_w = quat_wxyz_to_matrix(
                self.robot.data.root_quat_w[0].detach().cpu().numpy()
            )
            tcp_velocity_b = root_rotation_w.T @ tcp_velocity_w
            joint_positions = (
                self.robot.data.joint_pos[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )
            joint_velocities = (
                self.robot.data.joint_vel[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )
            # SurfaceGripper commands do not issue an arm command. Depending
            # on the IsaacLab articulation cache, the corresponding target
            # tensors can therefore be ``None`` for this telemetry frame.
            # Tracing must never interrupt a valid physical grasp; record a
            # hold-position/zero-velocity fallback for that observation.
            position_target_tensor = self.robot.data.joint_pos_target
            velocity_target_tensor = self.robot.data.joint_vel_target
            joint_position_targets = (
                position_target_tensor[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
                .copy()
                if position_target_tensor is not None
                else joint_positions.copy()
            )
            joint_velocity_targets = (
                velocity_target_tensor[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
                .copy()
                if velocity_target_tensor is not None
                else np.zeros_like(joint_positions)
            )
            applied_torque_tensor = self.robot.data.applied_torque
            computed_torque_tensor = self.robot.data.computed_torque
            joint_applied_torques = (
                applied_torque_tensor[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
                .copy()
                if applied_torque_tensor is not None
                else np.full_like(joint_positions, np.nan)
            )
            joint_computed_torques = (
                computed_torque_tensor[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
                .copy()
                if computed_torque_tensor is not None
                else np.full_like(joint_positions, np.nan)
            )
            dynamics_sample = None
            if self.args.record_dynamics:
                matrix = self.robot.root_physx_view.get_generalized_mass_matrices()[0]
                matrix = matrix[self.arm_joint_ids, :][:, self.arm_joint_ids]
                dynamics_sample = {
                    "acceleration": self.robot.data.joint_acc[0, self.arm_joint_ids].cpu().numpy().copy(),
                    "mass_matrix": matrix.cpu().numpy().copy(),
                    "gripper_state": float(self.gripper.state[0]),
                }
            self.active_tcp_trace.append(
                (
                    self.frame_count,
                    self.active_stage,
                    tcp_position.copy(),
                    ee_quaternion.copy(),
                    time.perf_counter(),
                    joint_positions,
                    joint_velocities,
                    joint_position_targets,
                    joint_velocity_targets,
                    joint_applied_torques,
                    joint_computed_torques,
                    tcp_velocity_b.copy(),
                    dynamics_sample,
                )
            )
        if self.video is not None and render and self.frame_count % 5 == 0:
            try:
                rgb = (
                    self.monitor_camera.data.output["rgb"][0]
                    .cpu()
                    .numpy()[..., :3]
                )
                self.video.write(cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR))
            except Exception:
                pass
        if self.realtime_pacing:
            now = time.perf_counter()
            decision = self.realtime_pacer.schedule(step_started, now)
            if decision.rebased:
                self.pacing_rebase_steps += 1
            if decision.dropped_lag_s > 0.0:
                self.pacing_dropped_lag_seconds += decision.dropped_lag_s
            elif decision.lag_s > 0.0:
                self.pacing_catchup_steps += 1
            if decision.sleep_s > 0.0:
                time.sleep(decision.sleep_s)
                self.pacing_sleep_seconds += decision.sleep_s
            if decision.lag_s > 0.0:
                self.maximum_pacing_overrun_seconds = max(
                    self.maximum_pacing_overrun_seconds, decision.lag_s
                )
                if decision.lag_s >= 0.005:
                    self.pacing_overrun_steps += 1

    def _step_many(self, count, render_every=0, force_render_last=False):
        for index in range(count):
            render = not self.args.headless
            if render_every and index % render_every == 0:
                render = True
            self._step(
                render=render,
                force_render=bool(force_render_last and index == count - 1),
            )

    def start_conveyor_advance(self, target_index, cycle_dir, *, parking_slot=None):
        """Queue downstream transport without taking over an airborne parcel."""
        if ACTIVE_SCENE_NAME != "conveyor":
            return None
        start_position = (
            self.parcels.data.object_link_pos_w[0, target_index]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        start_quaternion = (
            self.parcels.data.object_link_quat_w[0, target_index]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        completed_count = len(self.robot_released_parcels) if parking_slot is None else parking_slot
        target_world_x = scene2_conveyor_parking_x(completed_count)
        target_world_x = max(
            target_world_x,
            min(
                SCENE2_CONVEYOR_PARK_FAR_X_W_M,
                float(start_position[0]) + 0.10,
            ),
        )
        object_ids = torch.tensor([target_index], dtype=torch.long)
        zero_velocity = torch.zeros((1, 1, 6), dtype=torch.float32)
        dimensions = np.asarray(
            self.assets[target_index].dimensions_m, dtype=np.float64
        )
        vertical_half_extent = float(
            (np.abs(quat_wxyz_to_matrix(start_quaternion)) @ (0.5 * dimensions))[2]
        )
        belt_support_center_z = SCENE2_BELT_TOP_Z_M + vertical_half_extent
        expected_steps = int(
            math.ceil(
                max(0.0, target_world_x - float(start_position[0]))
                / (SCENE2_CONVEYOR_ADVANCE_SPEED_M_S * self.dt)
            )
        )
        max_steps = expected_steps + int(round(1.0 / self.dt))
        record = {
            "enabled": True,
            "pending": True,
            "world_direction": [1.0, 0.0, 0.0],
            "transport_mode": "analytic_gravity_then_pose_interpolated_orientation_locked",
            "gravity_m_s2": 9.81,
            "command_speed_m_s": SCENE2_CONVEYOR_ADVANCE_SPEED_M_S,
            "parking_slot_index": completed_count,
            "target_world_x_m": target_world_x,
            "locked_quaternion_wxyz": start_quaternion,
            "maximum_orientation_drift_rad": 0.0,
            "steps": 0,
            "free_fall_steps": 0,
            "free_fall_start_z_m": float(start_position[2]),
            "belt_support_center_z_m": belt_support_center_z,
            "belt_engage_position_w": None,
            "start_position_w": start_position,
            "end_position_w": None,
            "travel_m": None,
        }
        self.conveyor_advance_tasks.append({
            "target_index": int(target_index),
            "cycle_dir": Path(cycle_dir),
            "start": start_position,
            "free_fall_start_position": start_position.copy(),
            "free_fall_start_quaternion": start_quaternion.copy(),
            "locked_y": float(start_position[1]),
            "locked_quaternion": start_quaternion,
            "target_world_x": target_world_x,
            "zero_velocity": zero_velocity,
            "object_ids": object_ids,
            "max_steps": max_steps,
            "free_fall_max_steps": int(round(2.0 / self.dt)),
            "steps": 0,
            "drive_steps": 0,
            "free_fall_steps": 0,
            "belt_support_center_z": belt_support_center_z,
            "gravity_m_s2": 9.81,
            "phase": "free_fall",
            "drive_complete": False,
            "settle_steps_remaining": 20,
            "record": record,
        })
        return dict(record)

    def _service_conveyor_advance_before_step(self):
        """Apply analytic gravity in air, then drive landed parcels."""
        for task in self.conveyor_advance_tasks:
            if task["phase"] == "free_fall":
                # Command the exact ballistic state at the beginning of this
                # physics interval; the following step advances it to t + dt.
                elapsed_s = task["free_fall_steps"] * self.dt
                gravity = task["gravity_m_s2"]
                next_z = max(
                    task["belt_support_center_z"],
                    float(task["free_fall_start_position"][2])
                    - 0.5 * gravity * elapsed_s * elapsed_s,
                )
                position_tensor = self.parcels.data.object_link_pos_w[
                    0, task["target_index"]
                ]
                pose = torch.zeros(
                    (1, 1, 7),
                    dtype=position_tensor.dtype,
                    device=position_tensor.device,
                )
                pose[0, 0, :3] = torch.as_tensor(
                    task["free_fall_start_position"],
                    dtype=position_tensor.dtype,
                    device=position_tensor.device,
                )
                pose[0, 0, 2] = next_z
                pose[0, 0, 3:] = torch.as_tensor(
                    task["free_fall_start_quaternion"],
                    dtype=position_tensor.dtype,
                    device=position_tensor.device,
                )
                velocity = torch.zeros(
                    (1, 1, 6),
                    dtype=position_tensor.dtype,
                    device=position_tensor.device,
                )
                if next_z > task["belt_support_center_z"]:
                    velocity[0, 0, 2] = -gravity * elapsed_s
                self.parcels.write_object_pose_to_sim(
                    pose, object_ids=task["object_ids"]
                )
                self.parcels.write_object_velocity_to_sim(
                    velocity, object_ids=task["object_ids"]
                )
                continue
            position_tensor = self.parcels.data.object_link_pos_w[
                0, task["target_index"]
            ]
            current_position = position_tensor.detach().cpu().numpy()
            next_x = float(current_position[0])
            if not task["drive_complete"]:
                next_x = min(
                    task["target_world_x"],
                    next_x + SCENE2_CONVEYOR_ADVANCE_SPEED_M_S * self.dt,
                )
            pose = torch.zeros(
                (1, 1, 7),
                dtype=position_tensor.dtype,
                device=position_tensor.device,
            )
            pose[0, 0, :3] = position_tensor
            pose[0, 0, 0] = next_x
            pose[0, 0, 1] = task["locked_y"]
            pose[0, 0, 3:] = torch.as_tensor(
                task["locked_quaternion"],
                dtype=position_tensor.dtype,
                device=position_tensor.device,
            )
            self.parcels.write_object_pose_to_sim(
                pose, object_ids=task["object_ids"]
            )
            self.parcels.write_object_velocity_to_sim(
                task["zero_velocity"], object_ids=task["object_ids"]
            )

    def _service_conveyor_advance_after_step(self):
        """Advance and finalize all non-blocking physical conveyor tasks."""
        completed_tasks = []
        for task in self.conveyor_advance_tasks:
            if self._update_conveyor_advance_after_step(task):
                completed_tasks.append(task)
        if completed_tasks:
            completed_ids = {id(task) for task in completed_tasks}
            self.conveyor_advance_tasks = [
                task
                for task in self.conveyor_advance_tasks
                if id(task) not in completed_ids
            ]

    def _update_conveyor_advance_after_step(self, task):
        """Update one released parcel and return whether its task completed."""
        current = (
            self.parcels.data.object_link_pos_w[0, task["target_index"]]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        current_quaternion = (
            self.parcels.data.object_link_quat_w[0, task["target_index"]]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        quaternion_dot = float(
            np.clip(
                abs(np.dot(current_quaternion, task["locked_quaternion"])),
                0.0,
                1.0,
            )
        )
        task["record"]["maximum_orientation_drift_rad"] = max(
            task["record"]["maximum_orientation_drift_rad"],
            2.0 * math.acos(quaternion_dot),
        )
        task["steps"] += 1
        if task["phase"] == "free_fall":
            task["free_fall_steps"] += 1
            task["record"]["free_fall_steps"] = task["free_fall_steps"]
            if float(current[2]) <= task["belt_support_center_z"] + 0.008:
                # Begin horizontal transport only after gravity has brought the
                # parcel onto the belt. From this point orientation locking is
                # intentional: it models a non-rolling conveyor transfer.
                task["phase"] = "drive"
                task["locked_y"] = float(current[1])
                task["locked_quaternion"] = current_quaternion
                task["record"]["locked_quaternion_wxyz"] = current_quaternion
                task["record"]["belt_engage_position_w"] = current
                return False
            if task["free_fall_steps"] < task["free_fall_max_steps"]:
                return False
            task["drive_complete"] = True
            task["settle_steps_remaining"] = 0
            completed_by = "free_fall_timeout"
        else:
            completed_by = None
        if not task["drive_complete"]:
            task["drive_steps"] += 1
            if (
                float(current[0]) >= task["target_world_x"] - 1e-4
                or task["drive_steps"] >= task["max_steps"]
            ):
                task["drive_complete"] = True
            return False
        if completed_by is None:
            task["settle_steps_remaining"] -= 1
            if task["settle_steps_remaining"] > 0:
                return False
        record = task["record"]
        record.update(
            {
                "pending": False,
                "steps": task["steps"],
                "end_position_w": current,
                "end_quaternion_wxyz": current_quaternion,
                "travel_m": float(current[0] - task["start"][0]),
                "completed_by": completed_by or (
                    "target_distance"
                    if float(current[0]) >= task["target_world_x"] - 1e-4
                    else "maximum_duration"
                ),
            }
        )
        self.stage_timings.append(
            {
                "stage": "conveyor_advance",
                "category": "physical_belt_transport",
                "wall_duration_s": 0.0,
                "simulation_duration_s": task["steps"] * self.dt,
                "steps": task["steps"],
                "ok": bool(
                    completed_by != "free_fall_timeout"
                    and current[0] >= task["start"][0] + 0.20
                ),
            }
        )
        self.conveyor_advance_records.append(dict(record))
        write_json(task["cycle_dir"] / "conveyor_advance.json", record)
        return True

    def _drain_conveyor_advance(self):
        """Finish outstanding belt moves before final artifacts."""
        while self.conveyor_advance_tasks:
            self._step(render=not self.args.headless)

    def _settle_scene(self, count):
        """Advance PhysX without paying the RGB-D readback cost every step."""
        if count == 0:
            return
        for _ in range(count):
            self.robot.write_data_to_sim()
            self.sim.step(render=False)
            self.frame_count += 1
        self.scene.update(count * self.dt)

    def joint_state(self):
        positions = self.robot.data.joint_pos[0, self.arm_joint_ids].detach().cpu().numpy()
        return list(self.arm_joint_names), positions.astype(float).tolist()

    def _return_home(self, cycle_dir, stage, artifact_name):
        if ACTIVE_SCENE_NAME == "conveyor" and self.planner.robot_family == "piper":
            write_json(cycle_dir / artifact_name, {
                "ok": False, "mode": "fixed_home_disabled",
                "reason": "Piper Scene 2 requires current-state planning or a checked local withdrawal",
            })
            return False
        joint_names, joint_positions = self.joint_state()
        error = float(
            np.max(
                np.abs(
                    np.asarray(joint_positions, dtype=np.float64)
                    - np.asarray(HOME_JOINTS, dtype=np.float64)
                )
            )
        )
        if error < 0.03:
            self.active_stage = stage
            self._step_many(20, render_every=5)
            write_json(
                cycle_dir / artifact_name,
                {"required": False, "ok": True, "initial_joint_error_rad": error},
            )
            return True
        self.planner.update_world(self.planner_world())
        home_plan = self.planner.plan_joint_positions(
            joint_names, joint_positions, HOME_JOINTS
        )
        initial_planner_status = home_plan.status
        recovery_attempted = False
        recovery_target_reached = False
        if not home_plan.success:
            recovery_attempted = True
            tcp_position, tcp_quaternion = self.planner.tcp_pose(
                joint_names, joint_positions
            )
            retract_position = np.asarray(tcp_position, dtype=np.float64)
            retract_position[2] = min(1.0, retract_position[2] + 0.16)
            recovery_target_reached = self.move_tcp_recovery(
                f"{stage}_retract",
                retract_position,
                tcp_quaternion,
                timeout=8.0,
            )
            self._step_many(20, render_every=5)
            joint_names, joint_positions = self.joint_state()
            self.planner.update_world(self.planner_world())
            home_plan = self.planner.plan_joint_positions(
                joint_names, joint_positions, HOME_JOINTS
            )
        ok = self.execute_trajectory(stage, home_plan, cycle_dir)
        self.events.append(
            {
                "stage": stage,
                "ok": ok,
                "initial_joint_error_rad": error,
                "initial_planner_status": initial_planner_status,
                "planner_status": home_plan.status,
                "recovery_attempted": recovery_attempted,
                "recovery_target_reached": recovery_target_reached,
            }
        )
        write_json(
            cycle_dir / artifact_name,
            {
                "required": True,
                "ok": ok,
                "initial_joint_error_rad": error,
                "initial_planner_status": initial_planner_status,
                "planner_status": home_plan.status,
                "recovery_attempted": recovery_attempted,
                "recovery_target_reached": recovery_target_reached,
            },
        )
        return ok

    def ensure_home(self, cycle_dir):
        return self._return_home(
            cycle_dir,
            stage="pre_perception_home",
            artifact_name="home_return.json",
        )

    def recover_piper_camera_clearance(self, cycle_dir, home_stage="failed_pick_camera_clearance"):
        """Recover locally without a fixed home or side waypoint."""
        if float(self.gripper.state[0]) == 1.0:
            return False
        self.planner.update_world(self.planner_world())
        names, joints = self.joint_state()
        valid, status = self.planner.check_state(names, joints)
        attempts = []
        if not valid:
            position, quaternion = self.planner.tcp_pose(names, joints)
            outward = -quat_wxyz_to_matrix(quaternion)[:, 0]
            displacements = [outward * distance for distance in (.025, .05, .08)]
            displacements += [np.asarray([0., 0., .025]), np.asarray([0., 0., .05])]
            for delta in displacements:
                trajectory = self.planner.plan_contact_escape_interpolated(
                    names, joints, np.asarray(position) + delta, quaternion,
                    target_name=None, contact_link_names=None,
                    minimum_duration_s=0., maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                    sample_spacing_m=.003,
                )
                record = {"delta_m": delta, "status": trajectory.status,
                          "contact_check": self.planner.last_contact_escape_report}
                attempts.append(record)
                if not trajectory.success:
                    continue
                record["executed"] = self.execute_trajectory(
                    "failed_pick_local_retreat", trajectory, cycle_dir,
                    dynamics_recovery_link_names=None)
                names, joints = self.joint_state()
                valid, status = self.planner.check_state(names, joints)
                if valid:
                    break
        ok = False
        if valid:
            clear, _ = self._scene2_moving_links_clear_of_camera()
            if clear:
                self.recovery_robot_mask_required = False
                write_json(cycle_dir / "failed_pick_camera_recovery.json", {
                    "ok": True, "valid_after_local_retreat": True,
                    "state_status": status, "attempts": attempts,
                    "fixed_high_tcp_target_used": False,
                    "mode": "already_camera_clear_no_motion",
                })
                return True
            # A collision-clear empty arm can remain in part of the view.
            # Remove only its calibrated collision geometry from depth, just
            # as a deployed system does using joint encoders and its URDF.
            from isaaclab_pipeline.piper_camera_kinematics import robot_exclusion_boxes
            boxes = robot_exclusion_boxes(joints)
            if boxes:
                self.recovery_robot_mask_required = True
                write_json(cycle_dir / "failed_pick_camera_recovery.json", {
                    "ok": True, "valid_after_local_retreat": True,
                    "state_status": status, "attempts": attempts,
                    "fixed_high_tcp_target_used": False,
                    "mode": "partial_view_with_urdf_fk_robot_exclusion",
                    "kinematic_robot_exclusion": True, "robot_exclusion_box_count": len(boxes),
                    "uses_gt_mask_or_raycast": False,
                })
                return True
        write_json(cycle_dir / "failed_pick_camera_recovery.json", {
            "ok": ok, "valid_after_local_retreat": valid, "state_status": status,
            "attempts": attempts, "fixed_high_tcp_target_used": False,
            "mode": "local_withdrawal" if ok else "safe_stop_no_local_clearance",
        })
        return ok

    def _hold_release_retreat_for_perception(self, cycle_dir, release_retreat_ok):
        """Keep the actual post-release retreat pose for the next perception pass."""
        _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
        tcp_position = ee_position + quat_wxyz_to_matrix(ee_quaternion) @ np.asarray(
            [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
        )
        outside_pickup_xy = bool(
            tcp_position[0] < PICKUP_MIN_B[0]
            or tcp_position[0] > PICKUP_MAX_B[0]
            or tcp_position[1] < PICKUP_MIN_B[1]
            or tcp_position[1] > PICKUP_MAX_B[1]
        )
        moving_links_clear = True
        moving_link_points_b = None
        if ACTIVE_SCENE_NAME == "conveyor":
            outside_pickup_xy = scene2_tcp_clear_of_slope_camera(
                tcp_position, minimum_tcp_z_m=self.minimum_continuous_hold_tcp_z)
            moving_links_clear, moving_link_points_b = (
                self._scene2_moving_links_clear_of_camera()
            )
        safe_for_perception = bool(
            tcp_position[2] >= self.minimum_continuous_hold_tcp_z
            and outside_pickup_xy
            and moving_links_clear
        )
        joint_names, joint_positions = self.joint_state()
        payload = {
            "mode": "continuous_hold",
            "ok": safe_for_perception,
            "release_retreat_controller_ok": bool(release_retreat_ok),
            "accepted_from_actual_safe_pose": bool(
                safe_for_perception and not release_retreat_ok
            ),
            "no_motion_command_after_release_retreat": True,
            "actual_tcp_m": tcp_position,
            "outside_pickup_xy": outside_pickup_xy,
            "moving_links_clear": moving_links_clear,
            "moving_link_points_b_m": moving_link_points_b,
            "minimum_tcp_z_m": self.minimum_continuous_hold_tcp_z,
            "actual_tcp_z_m": float(tcp_position[2]),
            "joint_names": joint_names,
            "joint_positions_rad": joint_positions,
        }
        write_json(cycle_dir / "post_pick_transition.json", payload)
        self.events.append({"stage": "continuous_hold", **payload})
        return payload["ok"]

    def _recover_failed_attached_lift(self, cycle_dir, target_name):
        """Release a failed payload and clear the camera from the measured pose."""
        recovery_started = time.perf_counter()
        self.command_gripper(close=False)
        self.planner.detach_object()
        if ACTIVE_SCENE_NAME == "conveyor" and self.planner.robot_family == "piper":
            ok = self.recover_piper_camera_clearance(cycle_dir)
            payload = {
                "stage": "lift_failure_recovery", "ok": bool(ok),
                "mode": "checked_local_withdrawal_only",
                "planning_and_execution_wall_s": time.perf_counter() - recovery_started,
                "recovery_artifact": "failed_pick_camera_recovery.json",
            }
            self.events.append(payload)
            write_json(cycle_dir / "lift_failure_recovery.json", payload)
            return bool(ok)
        # The just-released parcel can still overlap the cup for a few PhysX
        # steps. Exclude only that parcel while the empty tool exits; all
        # supports and neighboring parcels remain collision checked.
        self.planner.enable_obstacle(target_name, False)
        joint_names, joint_positions = self.joint_state()
        start_valid, start_status = self.planner.check_state(
            joint_names, joint_positions
        )
        _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
        start_tcp = ee_position + quat_wxyz_to_matrix(ee_quaternion) @ np.asarray(
            [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
        )
        initial_state_valid = start_valid
        initial_state_status = start_status
        initial_tcp = start_tcp.copy()
        retreat_target = start_tcp.copy()
        retreat_target[0] = min(float(retreat_target[0]), 0.42)
        retreat_target[1] = -0.36
        retreat_target[2] = max(
            float(retreat_target[2]), SCENE2_ESCAPE_TCP_Z_M
        )
        vertical_escape_target = start_tcp.copy()
        vertical_escape_target[2] = min(1.02, float(start_tcp[2]) + 0.12)
        vertical_escape_attempted = False
        vertical_escape_ok = False
        if not start_valid:
            vertical_escape_attempted = True
            vertical_escape_ok = self.move_tcp_recovery(
                "lift_failure_vertical_escape",
                vertical_escape_target,
                ee_quaternion,
                timeout=5.0,
                position_tolerance=0.025,
                minimum_duration_s=1.0,
            )
            joint_names, joint_positions = self.joint_state()
            start_valid, start_status = self.planner.check_state(
                joint_names, joint_positions
            )
            _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
            start_tcp = (
                ee_position
                + quat_wxyz_to_matrix(ee_quaternion)
                @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
            )
        already_clear = bool(
            start_valid
            and start_tcp[1] < PICKUP_MIN_B[1]
            and start_tcp[2] >= self.minimum_continuous_hold_tcp_z
        )
        trajectory = None
        execution_ok = already_clear
        clearance_dls_attempted = False
        clearance_dls_ok = False
        if start_valid and not already_clear:
            trajectory = self.planner.plan_pose_interpolated(
                joint_names,
                joint_positions,
                retreat_target,
                ee_quaternion,
                minimum_duration_s=1.2,
                maximum_joint_speed_rad_s=min(
                    0.55, self.args.interpolated_joint_speed
                ),
                allow_start_state_collision=True,
            )
            execution_ok = bool(
                trajectory.success
                and self.execute_trajectory(
                    "lift_failure_clearance_retreat",
                    trajectory,
                    cycle_dir,
                    minimum_duration_s=1.2,
                    joint_tracking_tolerance_rad=0.04,
                )
            )
        if not execution_ok:
            # A collision-state query can remain invalid after the vertical
            # escape when an elbow or wrist link touches the slope support.
            # Continue away from the pickup volume without descending; once
            # clear, the next cycle returns to collision-checked planning.
            retreat_target[2] = max(
                float(retreat_target[2]), float(start_tcp[2])
            )
            clearance_dls_attempted = True
            clearance_dls_ok = self.move_tcp_recovery(
                "lift_failure_clearance_dls",
                retreat_target,
                ee_quaternion,
                timeout=8.0,
                position_tolerance=0.025,
                minimum_duration_s=2.0,
            )
            execution_ok = clearance_dls_ok
        recovery_wall = time.perf_counter() - recovery_started
        self.planner.enable_obstacle(target_name, True)
        final_joint_names, final_joint_positions = self.joint_state()
        final_valid, final_status = self.planner.check_state(
            final_joint_names, final_joint_positions
        )
        _, final_ee_position, final_ee_quaternion = self.surface_gripper_tip_pose()
        final_tcp = (
            final_ee_position
            + quat_wxyz_to_matrix(final_ee_quaternion)
            @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
        )
        payload = {
            "stage": "lift_failure_recovery",
            "ok": bool(execution_ok and final_valid),
            "start_state_valid": bool(initial_state_valid),
            "start_state_status": initial_state_status,
            "start_tcp_m": initial_tcp,
            "post_vertical_escape_state_valid": bool(start_valid),
            "post_vertical_escape_state_status": start_status,
            "post_vertical_escape_tcp_m": start_tcp,
            "target_tcp_m": retreat_target,
            "vertical_escape_target_tcp_m": vertical_escape_target,
            "vertical_escape_attempted": vertical_escape_attempted,
            "vertical_escape_ok": vertical_escape_ok,
            "clearance_dls_attempted": clearance_dls_attempted,
            "clearance_dls_ok": clearance_dls_ok,
            "already_camera_clear": already_clear,
            "planner_status": (
                trajectory.status
                if trajectory is not None
                else ("ALREADY_CLEAR" if already_clear else "START_STATE_INVALID")
            ),
            "planning_and_execution_wall_s": recovery_wall,
            "final_state_valid": bool(final_valid),
            "final_state_status": final_status,
            "final_tcp_m": final_tcp,
        }
        self.events.append(payload)
        write_json(cycle_dir / "lift_failure_recovery.json", payload)
        return payload["ok"]

    def _record_continuous_perception_start(self, cycle_dir):
        _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
        tcp_position = ee_position + quat_wxyz_to_matrix(ee_quaternion) @ np.asarray(
            [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
        )
        joint_names, joint_positions = self.joint_state()
        write_json(
            cycle_dir / "perception_start.json",
            {
                "mode": "continuous_current_state",
                "tcp_m": tcp_position,
                "joint_names": joint_names,
                "joint_positions_rad": joint_positions,
            },
        )

    def _scene2_moving_links_clear_of_camera(self):
        root_pose = pose_matrix(
            self.robot.data.root_pos_w[0].detach().cpu().numpy(),
            self.robot.data.root_quat_w[0].detach().cpu().numpy(),
        )
        link_positions_w = (
            self.robot.data.body_pos_w[0, self.camera_clear_body_ids]
            .detach()
            .cpu()
            .numpy()
        )
        link_positions_b = transform_points(
            invert_transform(root_pose), link_positions_w
        )
        ee_quaternion_w = (
            self.robot.data.body_quat_w[0, self.ee_body_id]
            .detach()
            .cpu()
            .numpy()
        )
        tcp_position_b = link_positions_b[-1] + (
            root_pose[:3, :3].T
            @ quat_wxyz_to_matrix(ee_quaternion_w)
            @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
        )
        points_b = np.vstack([link_positions_b, tcp_position_b])
        return scene2_robot_links_clear_of_slope_camera(points_b), points_b

    def _prefetch_next_perception(
        self,
        cycle_index,
        transit_trajectory=None,
        source="post_release",
        capture_refresh_steps=0,
        frame_subdir=None,
        publish_as_primary=True,
    ):
        next_cycle = cycle_index + 1
        if self.successful_picks + 1 >= self.args.max_picks:
            return None
        cycle_dir = self.out_dir / f"cycle_{next_cycle:04d}"
        if frame_subdir is not None:
            cycle_dir = cycle_dir / frame_subdir
        cycle_dir.mkdir(parents=True, exist_ok=True)
        self._record_continuous_perception_start(cycle_dir)
        capture = self.capture(cycle_dir, refresh_steps=capture_refresh_steps)
        if frame_subdir is None:
            request = self.start_perception(next_cycle, cycle_dir, capture)
        else:
            request = self._perception_request(next_cycle, cycle_dir, capture)
            request['id'] += '_' + frame_subdir
            self.perception.submit(request)
        receive_future = (self.io_executor.submit(self.perception.receive, request)
                          if publish_as_primary else
                          self.io_executor.submit(self.perception.receive, request, retry=False))
        receive_state = {"ready_at": None}

        def mark_perception_ready(_future):
            receive_state["ready_at"] = time.time()

        receive_future.add_done_callback(mark_perception_ready)
        prefetched = {
            "cycle": next_cycle,
            "cycle_dir": cycle_dir,
            "capture": capture,
            "request": request,
            "response_future": receive_future,
            "receive_state": receive_state,
            "submitted_at": time.time(),
            "source": source,
            "capture_refresh_steps": int(capture_refresh_steps),
            "transit_trajectory": transit_trajectory,
            "capture_collision_snapshot": copy.deepcopy(self.parcel_boxes()),
        }
        if publish_as_primary:
            self.prefetched_perception = prefetched
            if getattr(self.args, 'piper_early_refresh', False):
                from threading import Event
                prefetched['early_refresh_request'] = Event()
                prefetched['superseded_by_refresh'] = Event()
        write_json(
            cycle_dir / "perception_prefetch.json",
            {
                "cycle": next_cycle,
                "source": source,
                "capture_refresh_steps": int(capture_refresh_steps),
                "submitted_at": prefetched["submitted_at"],
                "receive_started_immediately": True,
            },
        )
        return prefetched

    def _maybe_start_early_refresh(self, cycle_index, context, prefetched):
        """Keep the old search, but photograph a genuinely unobscured backup."""
        signal = prefetched.get('early_refresh_request')
        if (signal is None or not signal.is_set() or prefetched.get('early_refresh') is not None
                or context.get('early_refresh_count', 0) or float(self.gripper.state[0]) != 1.):
            return
        clear, _ = self._scene2_moving_links_clear_of_camera()
        if context.get('corners_ee') is None:
            return
        from isaaclab_pipeline.lookahead import payload_outside_camera
        _, position, quaternion = self.surface_gripper_tip_pose()
        corners = transform_points(pose_matrix(position, quaternion), context['corners_ee'])
        strict_clear = clear and payload_outside_camera(corners)
        depth_exclusion = bool(context.get('lift_confirmed') or context.get('kinematic_capture_ready'))
        policy = getattr(getattr(self, 'args', None), 'piper_early_refresh_camera_policy', 'strict')
        if not strict_clear and not (policy == 'kinematic' and depth_exclusion):
            return
        backup = self._prefetch_next_perception(cycle_index,
            source='camera_clear_during_transport', capture_refresh_steps=0,
            frame_subdir='lookahead_early_refresh_01', publish_as_primary=False)
        if backup is None:
            return
        context['early_refresh_count'] = 1
        prefetched['early_refresh'] = backup
        write_json(prefetched['cycle_dir'] / 'lookahead_early_refresh.json', {
            'status': 'submitted_during_primary_search', 'frame': self.frame_count,
            'primary_request_id': prefetched['request']['id'],
            'backup_request_id': backup['request']['id'],
            'backup_frame_dir': backup['cycle_dir'],
            'requested_at': prefetched.get('early_refresh_requested_at'),
            'request_reason': prefetched.get('early_refresh_reason'),
            'submitted_at': backup['submitted_at'],
            'old_search_continues': True, 'strict_camera_clear': strict_clear,
            'capture_policy': policy, 'measured_fk_depth_exclusion': depth_exclusion})

    def _request_lookahead_supersession(self, context, prefetched):
        """A new successful frame can retire work, never authorize robot motion."""
        if getattr(getattr(self, 'args', None), 'piper_early_refresh_selection_policy', 'exhaust') != 'latest':
            return
        backup = prefetched.get('early_refresh')
        signal = prefetched.get('superseded_by_refresh')
        if backup is None or signal is None or signal.is_set() or not backup['response_future'].done():
            return
        future = backup['response_future']
        if future.cancelled() or future.exception() is not None:
            return
        response = future.result()
        if not response.get('ok') or int(response.get('candidate_count', 0)) <= 0:
            return
        from isaaclab_pipeline.lookahead import stationary_pickup_snapshot
        released = set(self.robot_released_parcels) | {context['target']}
        if not stationary_pickup_snapshot(backup['capture_collision_snapshot'], self.parcel_boxes(), released):
            return
        prefetched['superseded_at'] = time.time()
        signal.set()
        write_json(prefetched['cycle_dir'] / 'lookahead_supersession_request.json', {
            'frame': self.frame_count, 'requested_at': prefetched['superseded_at'],
            'backup_request_id': backup['request']['id'], 'backup_response_ok': True,
            'pickup_scene_unchanged': True, 'robot_motion_authorized': False})

    def _resolve_early_refresh_at_cycle_start(self, cycle_index):
        frame = self.prefetched_perception
        future = getattr(self, 'next_pick_future', None)
        if (not frame or frame.get('cycle') != cycle_index or not frame.get('early_refresh')
                or future is None):
            return
        if not future.done():
            if getattr(getattr(self, 'args', None), 'piper_early_refresh_selection_policy', 'exhaust') == 'latest':
                self._await_planner_while_rendering(future, 'lookahead_endpoint_wait',
                    step_hook=lambda: self._request_lookahead_supersession(self.next_pick_context, frame))
            else:
                self._await_planner_while_rendering(future, 'lookahead_endpoint_wait')
        self._submit_next_pick_if_ready(cycle_index - 1)

    def _set_next_pick_release_context(self, cycle_index, target_name, actual_target_name,
                                       joint_names, release_goal=None):
        previous = getattr(self, 'next_pick_context', None)
        if (previous is not None and previous.get('cycle') == cycle_index + 1
                and previous.get('target') == actual_target_name):
            context = dict(previous)
        else:
            corners_ee = None
            capture_start_tcp = None
            observed = next((b for b in self.perceived_boxes if b['name'] == target_name), None)
            if observed is not None:
                signs = np.asarray([[x, y, z] for x in (-1., 1.)
                                    for y in (-1., 1.) for z in (-1., 1.)])
                corners_b = transform_points(pose_matrix(observed['center'], observed['quaternion_wxyz']),
                                             signs * np.asarray(observed['dimensions']) * .5)
                _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
                corners_ee = transform_points(invert_transform(pose_matrix(ee_position, ee_quaternion)), corners_b)
                capture_start_tcp = np.asarray(ee_position) + quat_wxyz_to_matrix(ee_quaternion) @ np.asarray(
                    [EE_TO_SUCTION_TCP_M, 0., 0.])
            context = {'cycle': cycle_index + 1, 'target': actual_target_name,
                       'corners_ee': corners_ee, 'lift_confirmed': False,
                       'capture_start_tcp_m': capture_start_tcp,
                       'kinematic_capture_ready': False,
                       'release_plan_ready': False}
        if release_goal is not None:
            release_tcp, release_q = self.planner.tcp_pose(joint_names, release_goal)
            release_ee = np.asarray(release_tcp) - quat_wxyz_to_matrix(release_q) @ np.asarray(
                [EE_TO_SUCTION_TCP_M, 0., 0.])
            context.update(release_joints=np.asarray(release_goal, dtype=np.float64).copy(),
                           release_pose=pose_matrix(release_ee, release_q), joint_names=joint_names,
                           departure_mode='direct_next_pick', post_release_transit_positions=None,
                           release_plan_ready=True)
        self.next_pick_context = context

    def _start_scene2_prefetch_when_camera_clear(self, cycle_index):
        """Capture the next slope frame as soon as the tool clears its view."""
        self._submit_next_pick_if_ready(cycle_index)
        if (
            ACTIVE_SCENE_NAME != "conveyor"
            or self.prefetched_perception is not None
            or self.successful_picks + 1 >= self.args.max_picks
            or self.args.return_home_between_picks
            or self.args.disable_perception_transit
        ):
            return None
        _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
        tcp_position = ee_position + quat_wxyz_to_matrix(ee_quaternion) @ np.asarray(
            [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
        )
        links_clear, link_points_b = self._scene2_moving_links_clear_of_camera()
        capture_minimum_z = (
            SCENE2_MIN_CAMERA_CLEAR_TCP_Z_M
            if float(self.gripper.state[0]) == 1.0
            else self.minimum_continuous_hold_tcp_z
        )
        # A low transport can still be outside the camera footprint. Use the
        # observed attached box, not a simulator segmentation or object pose.
        context = getattr(self, "next_pick_context", None)
        if context and float(self.gripper.state[0]) == 1.0:
            from isaaclab_pipeline.lookahead import payload_outside_camera, speculative_lift_capture_ready
            if speculative_lift_capture_ready(context, tcp_position, self.gripper.state[0],
                    minimum_rise_m=getattr(self.args, 'piper_speculative_capture_rise', .03)):
                context['kinematic_capture_ready'] = True
            corners = context.get("corners_ee")
            if corners is not None and payload_outside_camera(
                    transform_points(pose_matrix(ee_position, ee_quaternion), corners)):
                capture_minimum_z = self.minimum_continuous_hold_tcp_z
        safe_for_capture = bool(
            scene2_tcp_clear_of_slope_camera(
                tcp_position, minimum_tcp_z_m=capture_minimum_z)
            and links_clear
        )
        if context and (context.get("lift_confirmed") or context.get('kinematic_capture_ready')):
            # Robot and held-payload depth is removed using measured FK and
            # the observed RGB-D box. No simulator object mask enters inference.
            safe_for_capture = True
        if not safe_for_capture:
            return None
        prefetched = self._prefetch_next_perception(
            cycle_index,
            source="camera_clear_during_transport",
            # Refresh RTX at the measured pose without advancing physics
            # under the last trajectory velocity command.
            capture_refresh_steps=0,
        )
        if prefetched is not None:
            prefetched['speculative_before_lift_validation'] = bool(
                context and context.get('kinematic_capture_ready') and not context.get('lift_confirmed'))
            write_json(
                prefetched["cycle_dir"] / "camera_clearance.json",
                {
                    "source": "predrop_trajectory_step",
                    "ok": True,
                    "tcp_m": tcp_position,
                    "clearance_policy": "dedicated_slope_camera_roi",
                    "kinematic_depth_exclusion": bool(context and (
                        context.get("lift_confirmed") or context.get('kinematic_capture_ready'))),
                    "speculative_before_lift_validation": prefetched['speculative_before_lift_validation'],
                    "speculative_capture_minimum_rise_m": getattr(self.args, 'piper_speculative_capture_rise', .03),
                    "maximum_camera_roi_y_b_m": SCENE2_CAMERA_CLEAR_MAX_Y_B_M,
                    "minimum_tcp_z_m": capture_minimum_z,
                    "actual_tcp_z_m": float(tcp_position[2]),
                    "moving_links_clear": links_clear,
                    "moving_link_points_b_m": link_points_b,
                    "frame": self.frame_count,
                },
            )
        return prefetched

    def _submit_next_pick_if_ready(self, cycle_index):
        context = getattr(self, "next_pick_context", None)
        prefetched = self.prefetched_perception
        if (not context or not context.get('release_plan_ready')
                or context["cycle"] != cycle_index + 1
                or not prefetched):
            return
        if self.next_pick_future is not None:
            if not self.next_pick_future.done():
                if getattr(getattr(self, 'args', None), 'piper_early_refresh', False):
                    self._maybe_start_early_refresh(cycle_index, context, prefetched)
                    self._request_lookahead_supersession(context, prefetched)
                return
            from isaaclab_pipeline.lookahead import stationary_pickup_snapshot
            prepared = self.next_pick_future.result()
            released = set(self.robot_released_parcels) | {context["target"]}
            current = self.parcel_boxes()
            scene_unchanged = stationary_pickup_snapshot(prepared["actual_boxes"], current, released)
            plan_available = prepared["selected"][0] is not None
            same_release = np.allclose(prepared['release_joints'], context['release_joints'], atol=1e-6, rtol=0.)
            if scene_unchanged and plan_available and same_release:
                return
            if scene_unchanged and plan_available and not same_release:
                self.next_pick_future = None
                return self._submit_next_pick_if_ready(cycle_index)
            # Update a settling or still-occluded early frame during transport.
            # A completed unsuccessful plan must not wait until release to retry.
            refresh_index = context.get("refresh_count", 0) + 1
            context["refresh_count"] = refresh_index
            superseded = prefetched.get('superseded_by_refresh')
            superseded = bool(superseded is not None and superseded.is_set())
            write_json(prefetched["cycle_dir"] / f"lookahead_refresh_{refresh_index:02d}.json", {
                "reason": ("superseded_by_fresh_rgbd" if superseded else
                           "pickup_geometry_changed_during_transport" if not scene_unchanged
                           else "no_feasible_lookahead"),
                "frame": self.frame_count, "actual_boxes_before": prepared["actual_boxes"],
                "actual_boxes_now": current,
                "rejected_planning_attempts": prepared["selected"][5]
                    if len(prepared["selected"]) > 5 else [],
            })
            self.next_pick_future = None
            backup = prefetched.get('early_refresh')
            if backup is not None and stationary_pickup_snapshot(
                    backup['capture_collision_snapshot'], current, released):
                self.prefetched_perception = backup
                write_json(prefetched['cycle_dir'] / 'lookahead_early_refresh_adoption.json', {
                    'adopted': True, 'frame': self.frame_count,
                    'primary_plan_failed': not plan_available and not superseded,
                    'primary_search_superseded': superseded,
                    'primary_scene_unchanged': scene_unchanged,
                    'backup_request_id': backup['request']['id'],
                    'backup_frame_dir': backup['cycle_dir'],
                    'backup_response_ready': backup['response_future'].done(),
                    'old_full_search_finished': True})
            else:
                self.prefetched_perception = None
            return
        from isaaclab_pipeline.lookahead import preplanning_frame_status
        response_future = prefetched.get('response_future')
        if response_future is not None and not response_future.done():
            return
        current = self.parcel_boxes()
        released = set(self.robot_released_parcels) | {context['target']}
        frame_status = preplanning_frame_status(prefetched, current, released)
        if frame_status == 'waiting':
            return
        if frame_status == 'refresh':
            # The completed response is consumed by its receive future. No
            # inference file or planner task is still using this frame here.
            refresh_index = context.get('refresh_count', 0) + 1
            context['refresh_count'] = refresh_index
            write_json(prefetched['cycle_dir'] / f'lookahead_refresh_{refresh_index:02d}.json', {
                'reason': 'pickup_geometry_changed_before_planning',
                'frame': self.frame_count,
                'actual_boxes_before': prefetched['capture_collision_snapshot'],
                'actual_boxes_now': current,
                'skipped_stale_planning': True,
            })
            self.prefetched_perception = None
            return
        # Snapshot physics only on the simulation thread. The isolated planner
        # never reads live Isaac tensors and never mutates the loaded planner.
        snapshot = copy.copy(self)
        snapshot.planner = self.lookahead_planner
        snapshot.failed_extractions = copy.deepcopy(self.failed_extractions)
        snapshot.blacklist = []
        snapshot.robot_released_parcels = set(self.robot_released_parcels) | {context["target"]}
        actual_boxes = copy.deepcopy(self.parcel_boxes())
        _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
        delta = context["release_pose"] @ invert_transform(pose_matrix(ee_position, ee_quaternion))
        for box in actual_boxes:
            if box["name"] == context["target"]:
                box["center"] = transform_points(delta, np.asarray(box["center"])[None])[0]
                rotation = delta[:3, :3] @ quat_wxyz_to_matrix(box["quaternion_wxyz"])
                from scipy.spatial.transform import Rotation
                q = Rotation.from_matrix(rotation).as_quat()
                box["quaternion_wxyz"] = [q[3], *q[:3]]
        snapshot.parcel_boxes = lambda: copy.deepcopy(actual_boxes)
        self.next_pick_future = self.lookahead_executor.submit(
            snapshot._prepare_next_pick, copy.deepcopy(context), prefetched, actual_boxes)

    def _prepare_next_pick(self, context, prefetched, actual_boxes):
        response = prefetched["response_future"].result()
        if not response.get("ok"):
            if prefetched.get('speculative_before_lift_validation'):
                reason = {'reason': 'speculative_perception_unavailable',
                          'error': response.get('error', 'early frame unavailable')}
                write_json(prefetched['cycle_dir']/'lookahead_planning.json', {
                    'cycle': context['cycle'], 'ok': False, 'attempts': [reason],
                    'requires_fresh_frame': True})
                return {'cycle': context['cycle'], 'selected': (None,None,None,None,None,[reason]),
                        'candidates': [], 'actual_boxes': actual_boxes,
                        'joint_names': context['joint_names'], 'release_joints': context['release_joints'],
                        'wall_s': 0.}
            raise RuntimeError(response.get("error", "lookahead perception failed"))
        started = time.perf_counter()
        with np.load(response["robot_predictions"], allow_pickle=False) as data:
            predictions = data["predictions"].astype(np.float32)
        with np.load(response["normal_quality"], allow_pickle=False) as data:
            self.prediction_normal_metrics = {name: data[name].astype(np.float32)
                for name in ("quality", "curvature", "residual_mm", "planarity")}
        payload = json.loads(Path(response["perceived_obbs"]).read_text())
        if payload.get("uses_simulator_ground_truth") is not False:
            raise RuntimeError("lookahead requires observed RGB-D boxes")
        self.perceived_boxes = payload["boxes"]
        world = self.planner_world()
        released_name = self.planner_world_collision_names.get(context["target"])
        self.planner.update_world(world)
        # Only existing contacts may monotonically separate after release.
        # The released parcel remains an obstacle for every later path sample.
        self.planner.release_departure_obstacle = released_name
        # The loaded-route gate targets a later instant than the departure.
        # Retain the current obstacle for the approach; forecast it only inside
        # the speculative loaded preflight and restore it before continuing.
        self.preflight_release_reference = {
            'obstacle': released_name, 'joint_names': tuple(context['joint_names']),
            'release_joints': np.asarray(context['release_joints']).copy(),
        }
        self.planner.release_departure_reports = []
        self.planner.release_query_profiles = []
        self.planner.release_batch_profiles = []
        self.planner.payload_fit_profiles = []
        def request_early_refresh(reason):
            refresh_request = prefetched.get('early_refresh_request')
            if refresh_request is not None and not refresh_request.is_set():
                prefetched['early_refresh_requested_at'] = time.time()
                prefetched['early_refresh_reason'] = reason
                refresh_request.set()
        self.lookahead_refresh_progress = request_early_refresh
        signal = prefetched.get('superseded_by_refresh')
        self.lookahead_search_superseded = (signal.is_set if signal is not None else lambda: False)
        candidates = self.suction_candidates(predictions, prefetched["capture"]["camera_position_b"])
        self.validate_full_transit_before_departure = True
        self.lookahead_full_selection = None
        transit, _, _, _, _ = self._candidate_transit(candidates, self.perceived_boxes,
            context["joint_names"], context["release_joints"])
        if self.lookahead_full_selection is not None:
            from isaaclab_pipeline.lookahead import redundant_stationary_continuation
            selected = list(self.lookahead_full_selection)
            if (transit is not None and transit.success
                    and selected[3] is not None and selected[3].success
                    and redundant_stationary_continuation(transit.positions[-1], selected[3].positions)):
                selected[3] = transit
            else:
                selected[3] = self._concatenate_trajectories("LOOKAHEAD_CHECKED_APPROACH", transit, selected[3])
            selected = tuple(selected)
        else:
            request_early_refresh('fast_candidate_search_exhausted')
            selected = self.select_plan(candidates, self.perceived_boxes,
                                        context["joint_names"], context["release_joints"])
        approach_curve_check = None
        if (selected[0] is not None and selected[3] is not None and selected[4] is not None
                and self.args.dynamics_timing):
            checked, approach_curve_check = self.planner.checked_complete_approach(
                selected[3], selected[4], released_name,
                tuple(dict.fromkeys((selected[1], *self.contact_approach_obstacle_names()))),
                getattr(self.args, 'piper_dynamics_interpolation', 'pchip'),
                speed=self.args.interpolated_joint_speed)
            selected = (tuple([*selected[:3], checked, *selected[4:]]) if checked is not None else
                        (None, None, None, None, None, [*selected[5], {
                            'reason': 'complete_approach_curve_rejected',
                            'curve_check': approach_curve_check}]))
        timing_prepare_wall_s = 0.0
        dynamics_prepare_wall_s = 0.0
        dynamics_prepare_error = None
        if (selected[0] is not None and selected[3] is not None and selected[4] is not None
                and self.args.dynamics_timing):
            approach = self._concatenate_trajectories(
                'PREPARED_DYNAMICS_APPROACH', selected[3], selected[4])
            if approach.success and len(approach.positions) > 1:
                from isaaclab_pipeline.dynamics_client import prepare_dynamics_result
                from isaaclab_pipeline.piper_control_profiles import control_parameters
                parameters = control_parameters(json.loads((REPO_DIR /
                    'isaaclab_pipeline/config/piper_dynamics_simulation.json').read_text()),
                    self.args.piper_control_mode)
                parameters['path_interpolation'] = getattr(self.args, 'piper_dynamics_interpolation', 'pchip')
                dynamics_started = time.perf_counter()
                try:
                    curve, report = self.lookahead_dynamics_client.compute(
                        approach.positions, approach.joint_names, parameters)
                    dynamics_prepare_wall_s = time.perf_counter() - dynamics_started
                    selected[3].prepared_dynamics = prepare_dynamics_result(
                        approach.positions, approach.joint_names, parameters, curve, report,
                        dynamics_prepare_wall_s, self.lookahead_dynamics_client.model_signature)
                except (RuntimeError, ValueError) as exc:
                    # This is an optional timing hint, not permission to execute
                    # an invalid curve. The main worker still solves and checks it.
                    dynamics_prepare_wall_s = time.perf_counter() - dynamics_started
                    dynamics_prepare_error = f'{type(exc).__name__}: {exc}'
        if (selected[0] is not None and selected[3] is not None and selected[4] is not None
                and self.args.piper_control_mode == 'acceleration'
                and not self.args.dynamics_timing):
            approach = self._concatenate_trajectories(
                'PREPARED_APPROACH_CONTACT', selected[3], selected[4])
            if approach.success and len(approach.positions) > 1:
                timing_started = time.perf_counter()
                timing = joint_model_trajectory_timing(
                    approach.positions, approach.velocities, approach.interpolation_dt,
                    ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.))
                timing_prepare_wall_s = time.perf_counter() - timing_started
                selected[3].prepared_approach_timing = {
                    'positions': np.asarray(approach.positions, dtype=np.float64).copy(),
                    'speed_limits': np.asarray(ROBOT_JOINT_SPEED_LIMITS_RAD_S).copy(),
                    'acceleration_limits': np.full(6, 5.),
                    'timing': timing, 'wall_s': timing_prepare_wall_s,
                }
        result = {"cycle": context["cycle"], "selected": selected,
                  "input_frame_dir": prefetched['cycle_dir'],
                  "approach_curve_check": approach_curve_check,
                  "candidates": candidates,
                  "actual_boxes": actual_boxes, "joint_names": context["joint_names"],
                  "release_joints": context["release_joints"],
                  "wall_s": time.perf_counter() - started}
        if selected[0] is None:
            write_json(prefetched['cycle_dir'] / ('lookahead_superseded.json'
                if self.lookahead_search_superseded() else 'lookahead_collision_failure.json'), {
                'schema_version': 2,
                'source': 'isolated_planner_diagnostic_only',
                'release_joints': context['release_joints'], 'joint_names': context['joint_names'],
                'released_obstacle': released_name, 'cuboids': world,
                'snapshot': self.planner.collision_diagnostic_snapshot(),
                # A refresh overwrites the cycle's inference files. Preserve
                # the rejected inputs, not paths that will point at a new frame.
                'candidates': [asdict(candidate) for candidate in candidates],
                'perceived_boxes': self.perceived_boxes,
                'actual_boxes': actual_boxes,
                'planning_args': vars(self.args),
                'robot_released_parcels': sorted(self.robot_released_parcels),
                'failed_extractions': vars(self.failed_extractions),
                'collision_names': self.planner_world_collision_names,
                'collision_boxes': self.planner_world_collision_boxes,
            })
        write_json(prefetched["cycle_dir"] / "lookahead_planning.json", {
            "cycle": context["cycle"], "ok": selected[0] is not None,
            "wall_s": result["wall_s"], "ready_at": time.time(),
            "approach_timing_prepare_wall_s": timing_prepare_wall_s,
            "approach_dynamics_prepare_wall_s": dynamics_prepare_wall_s,
            "approach_dynamics_prepare_error": dynamics_prepare_error,
            "approach_curve_check": approach_curve_check,
            "departure_reports": self.planner.release_departure_reports,
            "release_query_profiles": self.planner.release_query_profiles,
            "release_batch_profiles": self.planner.release_batch_profiles,
            "payload_fit_profiles": self.planner.payload_fit_profiles,
            "attempts": selected[5], "full_extraction_checked_before_departure": True})
        return result

    def _record_prefetch_transition(self, cycle_dir, prefetched, transit_event):
        _, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
        tcp_position = ee_position + quat_wxyz_to_matrix(ee_quaternion) @ np.asarray(
            [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
        )
        joint_names, joint_positions = self.joint_state()
        payload = {
            "mode": (
                "camera_clear_prefetch"
                if prefetched["source"] == "camera_clear_during_transport"
                else "continuous_prefetch_transit"
            ),
            "ok": bool(transit_event.get("execution_ok")),
            "prefetched_cycle": prefetched["cycle"],
            "prefetch_source": prefetched["source"],
            "uses_home_joint_target": False,
            "actual_tcp_m": tcp_position,
            "joint_names": joint_names,
            "joint_positions_rad": joint_positions,
        }
        write_json(cycle_dir / "post_pick_transition.json", payload)
        self.events.append({"stage": "continuous_prefetch_transit", **payload})
        return payload["ok"]

    def _transit_during_perception(
        self,
        cycle_dir,
        minimum_duration_s=None,
        preplanned_trajectory=None,
    ):
        """Move toward the pickup volume while the already-captured frame is inferred."""
        if minimum_duration_s is None:
            minimum_duration_s = self.args.perception_transit_seconds
        event = {
            "stage": "perception_transit",
            "target_tcp_m": list(PERCEPTION_TRANSIT_TCP_M),
            "uses_home_joint_target": False,
        }
        try:
            planning_started = time.perf_counter()
            trajectory = preplanned_trajectory
            planner_mode = "preplanned_interpolated"
            if trajectory is None or not trajectory.success:
                joint_names, joint_positions = self.joint_state()
                _, current_quaternion = self.planner.tcp_pose(
                    joint_names, joint_positions
                )
                self.planner.update_world(self.planner_world())
                trajectory = self.planner.plan_pose_interpolated(
                    joint_names,
                    joint_positions,
                    PERCEPTION_TRANSIT_TCP_M,
                    current_quaternion,
                    minimum_duration_s=max(0.9, float(minimum_duration_s)),
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                )
                planner_mode = "runtime_interpolated"
                if not trajectory.success:
                    trajectory = self.planner.plan_pose_continuous(
                        joint_names,
                        joint_positions,
                        PERCEPTION_TRANSIT_TCP_M,
                        current_quaternion,
                    )
                    planner_mode = "runtime_trajopt_fallback"
            planning_wall = time.perf_counter() - planning_started
            event["planner_success"] = bool(trajectory.success)
            event["planner_status"] = trajectory.status
            event["planner_mode"] = planner_mode
            event["planning_wall_duration_s"] = planning_wall
            self.stage_timings.append(
                {
                    "stage": "perception_transit_planning",
                    "category": planner_mode,
                    "wall_duration_s": planning_wall,
                    "simulation_duration_s": 0.0,
                    "steps": 0,
                    "ok": bool(trajectory.success),
                }
            )
            event["execution_ok"] = bool(
                trajectory.success
                and self.execute_trajectory(
                    "perception_transit",
                    trajectory,
                    cycle_dir,
                    minimum_duration_s=minimum_duration_s,
                )
            )
            event["minimum_duration_s"] = minimum_duration_s
        except Exception as exc:
            event.update(
                {
                    "planner_success": False,
                    "execution_ok": False,
                    "planner_status": f"{type(exc).__name__}: {exc}",
                }
            )
        self.active_stage = "perception_wait"
        self.events.append(event)
        write_json(cycle_dir / "perception_transit.json", event)
        return event

    def validate_fk(self, sample_count):
        rng = np.random.default_rng(self.args.seed)
        records = []
        targets = [np.asarray(HOME_JOINTS, dtype=np.float64)]
        for _ in range(max(0, sample_count - 1)):
            targets.append(
                np.asarray(HOME_JOINTS, dtype=np.float64)
                + rng.uniform(-0.12, 0.12, size=len(HOME_JOINTS))
            )
        for index, target in enumerate(targets):
            target_tensor = torch.as_tensor(target[None], dtype=torch.float32)
            self.robot.write_joint_state_to_sim(
                target_tensor,
                torch.zeros_like(target_tensor),
                joint_ids=self.arm_joint_ids,
            )
            self.sim.forward()
            self.robot.update(0.0)
            joint_names, joint_positions = self.joint_state()
            curobo_position, curobo_quaternion = self.planner.tcp_pose(
                joint_names, joint_positions
            )
            root_pose = pose_matrix(
                self.robot.data.root_pos_w[0].detach().cpu().numpy(),
                self.robot.data.root_quat_w[0].detach().cpu().numpy(),
            )
            ee_pose_w = pose_matrix(
                self.robot.data.body_pos_w[0, self.ee_body_id].detach().cpu().numpy(),
                self.robot.data.body_quat_w[0, self.ee_body_id].detach().cpu().numpy(),
            )
            tcp_from_ee = np.eye(4)
            tcp_from_ee[0, 3] = EE_TO_SUCTION_TCP_M
            tcp_pose_b = invert_transform(root_pose) @ ee_pose_w @ tcp_from_ee
            isaac_position = tcp_pose_b[:3, 3]
            isaac_quaternion = matrix_to_quat_wxyz(tcp_pose_b[:3, :3])
            quaternion_dot = float(
                np.clip(abs(np.dot(isaac_quaternion, curobo_quaternion)), 0.0, 1.0)
            )
            records.append(
                {
                    "sample": index,
                    "joint_positions": joint_positions,
                    "position_error_m": float(
                        np.linalg.norm(isaac_position - curobo_position)
                    ),
                    "rotation_error_rad": float(2.0 * math.acos(quaternion_dot)),
                }
            )
        home_tensor = torch.as_tensor([HOME_JOINTS], dtype=torch.float32)
        self.robot.write_joint_state_to_sim(
            home_tensor,
            torch.zeros_like(home_tensor),
            joint_ids=self.arm_joint_ids,
        )
        self.sim.forward()
        self.robot.update(0.0)
        write_json(
            self.out_dir / "fk_validation.json",
            {
                "sample_count": len(records),
                "max_position_error_m": max(item["position_error_m"] for item in records),
                "max_rotation_error_rad": max(item["rotation_error_rad"] for item in records),
                "position_tolerance_m": 0.002,
                "rotation_tolerance_rad": 0.01,
                "passed": all(
                    item["position_error_m"] < 0.002
                    and item["rotation_error_rad"] < 0.01
                    for item in records
                ),
                "samples": records,
            },
        )

    def execute_trajectory(
        self,
        stage,
        trajectory,
        cycle_dir,
        minimum_duration_s=0.0,
        settle_steps=100,
        joint_tracking_tolerance_rad=JOINT_TRACKING_TOLERANCE_RAD,
        step_hook=None,
        playback_start_hook=None,
        waypoint_events=None,
        trace_stage=None,
        motion_phases=None,
        accept_physical_contact_stop=False,
        completion_condition=None,
        dynamics_contact_obstacles=(),
        dynamics_recovery_link_names=(),
    ):
        wall_started = time.perf_counter()
        if not trajectory.success or trajectory.positions is None:
            return False
        joint_model_timing = self.args.motion_limit_policy == "joint-model"
        self.active_stage = trace_stage or stage
        positions = np.atleast_2d(trajectory.positions)
        velocities = np.atleast_2d(trajectory.velocities)
        if positions.shape[1] != len(self.arm_joint_ids):
            raise ValueError(f"trajectory shape does not match Piper arm: {positions.shape}")
        source_waypoint_count = len(positions)
        normalized_phases = []
        for phase in motion_phases or []:
            source_index = int(phase["waypoint_index"])
            if source_index < 0 or source_index >= source_waypoint_count:
                raise ValueError("motion phase waypoint is outside the trajectory")
            normalized_phases.append(
                {
                    **phase,
                    "waypoint_index": source_index,
                    "stage": str(phase["stage"]),
                }
            )
        normalized_phases.sort(key=lambda item: item["waypoint_index"])
        if normalized_phases and normalized_phases[0]["waypoint_index"] != 0:
            raise ValueError("the first motion phase must start at waypoint zero")
        if len({item["waypoint_index"] for item in normalized_phases}) != len(
            normalized_phases
        ):
            raise ValueError("motion phases must have unique waypoint boundaries")
        measured_start = (
            self.robot.data.joint_pos[0, self.arm_joint_ids]
            .detach()
            .cpu()
            .numpy()
        )
        planned_start_error = float(
            np.max(np.abs(measured_start - positions[0]))
        )
        command_continuity_preserved = False
        reference = getattr(trajectory, 'command_start_reference', None)
        if (reference is not None and stage == 'approach_contact'
                and self.planner.robot_family == 'piper' and self.args.dynamics_timing
                and joint_model_timing):
            from isaaclab_pipeline.command_continuity import checked_reference_matches
            command_continuity_preserved = checked_reference_matches(
                reference, tuple(self.arm_joint_names), positions, measured_start,
                self.robot.data.joint_pos_target[0, self.arm_joint_ids].detach().cpu().numpy(),
                self.robot.data.joint_vel_target[0, self.arm_joint_ids].detach().cpu().numpy())
        bridge_steps = 0
        if 0.005 < planned_start_error <= 0.20 and not command_continuity_preserved:
            bridge_duration = max(0.20, planned_start_error / 0.8)
            bridge_steps = max(
                2,
                int(math.ceil(bridge_duration / trajectory.interpolation_dt)),
            )
            bridge = np.asarray(
                [
                    measured_start
                    + minimum_jerk(index / bridge_steps)
                    * (positions[0] - measured_start)
                    for index in range(1, bridge_steps + 1)
                ]
            )
            bridge_velocities = np.gradient(
                bridge, trajectory.interpolation_dt, axis=0
            )
            positions = np.vstack([bridge, positions[1:]])
            velocities = np.vstack([bridge_velocities, velocities[1:]])
        elif planned_start_error > 0.20:
            self.stage_timings.append(
                {
                    "stage": stage,
                    "category": "joint_trajectory",
                    "wall_duration_s": time.perf_counter() - wall_started,
                    "simulation_duration_s": 0.0,
                    "steps": 0,
                    "planned_start_joint_error_rad": planned_start_error,
                    "ok": False,
                    "reason": "planned_start_discontinuity",
                }
            )
            return False
        if len(positions) == 1 and planned_start_error <= 0.005:
            # Direct tilted transport commonly resolves both the reorientation
            # and clearance target to the measured lift state. Advancing one
            # or two PhysX frames for this zero-length trajectory creates a
            # visible stage hitch and serves no control purpose.
            if playback_start_hook is not None:
                playback_start_hook()
            path = cycle_dir / f"trajectory_{len(self.trajectories):02d}_{stage}.npz"
            np.savez_compressed(
                path,
                positions=positions,
                velocities=velocities,
                joint_names=np.asarray(trajectory.joint_names),
                interpolation_dt=np.asarray(trajectory.interpolation_dt),
                waypoint_times_s=np.zeros(1, dtype=np.float64),
            )
            motion_stage = (
                "predrop" if stage.startswith("predrop_segment_") else stage
            )
            self.trajectories.append(
                {
                    "stage": stage,
                    "path": str(path),
                    "waypoints": 1,
                    "command_duration_s": 0.0,
                    "minimum_duration_s": float(minimum_duration_s),
                    "trajectory_timing_scale": 0.0,
                    "joint_timing_scale": 0.0,
                    "tcp_timing_scale": 0.0,
                    "timing_mode": "measured_state_zero_motion_skip",
                    "tcp_limited_segment_count": 0,
                    "joint_speed_limited_segment_count": 0,
                    "acceleration_limited_segment_count": 0,
                    "acceleration_correction_scale": 1.0,
                    "maximum_local_timing_scale": 0.0,
                    "mean_local_timing_scale": 0.0,
                    "planned_tcp_path_length_m": 0.0,
                    "planned_tcp_peak_speed_m_s": 0.0,
                    "planned_tcp_p95_speed_m_s": 0.0,
                    "execution_tcp_speed_limit_m_s": (
                        EXECUTION_TCP_SPEED_LIMIT_M_S.get(motion_stage)
                    ),
                    "execution_joint_speed_limit_rad_s": np.minimum(
                        ROBOT_JOINT_SPEED_LIMITS_RAD_S,
                        float(self.args.execution_joint_speed_limit),
                    ).tolist(),
                    "execution_joint_acceleration_limit_rad_s2": (
                        self.args.execution_joint_acceleration_limit
                    ),
                    "trajectory_velocity_feedforward": (
                        self.args.trajectory_velocity_feedforward
                    ),
                    "applied_velocity_feedforward": 0.0,
                    "adaptive_settle_steps": 0,
                    "continuity_bridge_steps": 0,
                    "planned_start_joint_error_rad": planned_start_error,
                    "final_joint_error_rad": planned_start_error,
                    "joint_tracking_tolerance_rad": joint_tracking_tolerance_rad,
                    "maximum_joint_tracking_error_rad": planned_start_error,
                    "tracking_limited_steps": 0,
                    "governor_limited_steps": 0,
                    "tracking_recovery_hold_steps": 0,
                    "tracking_abort_reason": None,
                    "wall_duration_s": time.perf_counter() - wall_started,
                    "playback_rate": 0.0,
                    "ok": True,
                }
            )
            self.stage_timings.append(
                {
                    "stage": stage,
                    "category": "measured_state_zero_motion_skip",
                    "wall_duration_s": self.trajectories[-1]["wall_duration_s"],
                    "simulation_duration_s": 0.0,
                    "command_duration_s": 0.0,
                    "playback_rate": 0.0,
                    "steps": 0,
                    "ok": True,
                }
            )
            return True
        source_duration = max(
            self.dt,
            (len(positions) - 1) * float(trajectory.interpolation_dt),
        )
        effective_joint_speed_limits = np.minimum(
            ROBOT_JOINT_SPEED_LIMITS_RAD_S,
            np.inf if joint_model_timing else float(self.args.execution_joint_speed_limit),
        )
        effective_joint_acceleration_limits = np.full(
            len(effective_joint_speed_limits),
            5.0 if self.args.piper_control_mode == 'acceleration' else np.inf if joint_model_timing else float(
                self.args.execution_joint_acceleration_limit
            ),
            dtype=np.float64,
        )
        motion_stage = "predrop" if stage.startswith("predrop_segment_") else stage
        use_dynamics_timing = bool(self.args.dynamics_timing)

        def stage_tcp_speed_limit(stage_name):
            if joint_model_timing:
                return None
            limit = EXECUTION_TCP_SPEED_LIMIT_M_S.get(stage_name)
            if stage_name in {"predrop", "predrop_recovery"} and limit is not None:
                limit = min(
                    float(limit),
                    float(self.args.transport_tcp_speed),
                    ROBOT_TCP_SPEED_LIMIT_M_S,
                )
            return limit

        def stage_command_tcp_speed_limit(stage_name):
            limit = stage_tcp_speed_limit(stage_name)
            if stage_name in {"predrop", "predrop_recovery"} and limit is not None:
                return min(float(limit), PREDROP_COMMAND_TCP_SPEED_LIMIT_M_S)
            return limit

        playback_phases = []
        for phase in normalized_phases:
            playback_index = (
                0
                if phase["waypoint_index"] == 0
                else min(
                    len(positions) - 1,
                    phase["waypoint_index"] + max(0, bridge_steps - 1),
                )
            )
            playback_phases.append({**phase, "playback_index": playback_index})
        if not playback_phases:
            playback_phases = [
                {
                    "stage": motion_stage,
                    "waypoint_index": 0,
                    "playback_index": 0,
                    "minimum_duration_s": float(minimum_duration_s),
                }
            ]

        segment_tcp_speed_limits = np.full(
            max(0, len(positions) - 1), np.inf, dtype=np.float64
        )
        minimum_phase_durations = []
        for phase_index, phase in enumerate(playback_phases):
            start = int(phase["playback_index"])
            end = (
                int(playback_phases[phase_index + 1]["playback_index"])
                if phase_index + 1 < len(playback_phases)
                else len(positions) - 1
            )
            phase_limit = phase.get("tcp_speed_limit_m_s")
            if joint_model_timing:
                phase_limit = None
            if phase_limit is None:
                phase_limit = stage_command_tcp_speed_limit(phase["stage"])
            if end > start and phase_limit is not None:
                segment_tcp_speed_limits[start:end] = float(phase_limit)
            phase_minimum = float(phase.get("minimum_duration_s", 0.0))
            if joint_model_timing:
                phase_minimum = 0.0
            if end > start and phase_minimum > 0.0:
                minimum_phase_durations.append((start, end, phase_minimum))

        tcp_profile = self.planner.joint_path_tcp_metrics(
            trajectory.joint_names,
            positions,
            trajectory.interpolation_dt,
        )
        finite_tcp_limits = segment_tcp_speed_limits[
            np.isfinite(segment_tcp_speed_limits)
        ]
        tcp_speed_limit = (
            float(np.max(finite_tcp_limits)) if len(finite_tcp_limits) else None
        )
        local_tcp_speed_limits = (
            segment_tcp_speed_limits if len(finite_tcp_limits) else None
        )
        tcp_timing_scale = (
            max(1.0, tcp_profile["peak_speed_m_s"] / tcp_speed_limit)
            if tcp_speed_limit is not None
            else 1.0
        )
        parameterization_started = time.perf_counter()
        if joint_model_timing:
            local_timing = joint_model_trajectory_timing(
                positions, velocities, trajectory.interpolation_dt,
                effective_joint_speed_limits,
                (effective_joint_acceleration_limits
                 if self.args.piper_control_mode == 'acceleration' and not use_dynamics_timing
                 else None),
                phase_waypoint_indices=(
                    [p["playback_index"] for p in playback_phases]
                    if len(playback_phases) > 1 else None
                ),
                preserve_first_phase=False,
                saturate_speed_only=(self.planner.robot_family == "piper"
                                     and self.args.unramped_joint_timing),
                prepared_timing=(trajectory.prepared_approach_timing
                                 or trajectory.prepared_transport_timing),
            )
        else:
            local_timing = local_trajectory_timing(
                positions, velocities, trajectory.interpolation_dt,
                effective_joint_speed_limits,
                self.args.execution_joint_acceleration_limit,
                tcp_cumulative_path_m=tcp_profile["cumulative_path_m"],
                maximum_tcp_speed_m_s=local_tcp_speed_limits,
                minimum_duration_s=(0.0 if normalized_phases else minimum_duration_s),
                minimum_phase_durations_s=minimum_phase_durations,
            )
        if (joint_model_timing and self.planner.robot_family == "piper"
                and self.args.piper_control_mode != 'acceleration'
                and not self.args.unramped_joint_timing and not use_dynamics_timing):
            if stage == "lift_transport_continuous":
                ranges = [(0, len(positions) - 1)]
                strategy = "continuous_attached_chain_urdf_joint_speed"
            else:
                free_stages = {"pregrasp", "next_candidate_planning_transit",
                               "perception_transit", "release_retreat"}
                ranges = [(p["playback_index"],
                           playback_phases[i + 1]["playback_index"]
                           if i + 1 < len(playback_phases) else len(positions) - 1)
                          for i, p in enumerate(playback_phases)
                          if p["stage"] in free_stages
                          and p["playback_index"] < len(positions) - 1]
                strategy = "continuous_empty_arm_urdf_joint_speed"
            local_timing = cruise_phase_timing(
                positions, local_timing, effective_joint_speed_limits,
                ranges, ramp_fraction=0.20, joint_acceleration_limits=None,
            )
            if local_timing.get("cruise_phase_ranges"):
                local_timing["retiming_strategy"] = strategy
        if not use_dynamics_timing:
            self.stage_timings.append({
                "stage": "trajectory_parameterization",
                "motion_stage": stage,
                "category": "synchronous_parameterization",
                "wall_duration_s": time.perf_counter() - parameterization_started,
                "simulation_duration_s": 0.0,
                "ok": True,
            })
        dynamic_curve = None
        dynamic_report = None
        if use_dynamics_timing:
            dynamics_prepare_started = time.perf_counter()
            if self.planner.robot_family != 'piper' or not joint_model_timing:
                raise ValueError('Dynamics timing requires Piper and --motion-limit-policy joint-model')
            from isaaclab_pipeline.dynamics_client import DynamicsClient, reuse_prepared_dynamics
            if not hasattr(self, 'dynamics_client'):
                self.dynamics_client = DynamicsClient()
            parameters_path = REPO_DIR / 'isaaclab_pipeline/config/piper_dynamics_simulation.json'
            if float(self.gripper.state[0]) == 1.:
                parameters_path = cycle_dir / 'dynamics_parameters.json'
                if not parameters_path.exists():
                    raise RuntimeError('Loaded dynamics timing requires measured payload parameters')
            parameters = json.loads(parameters_path.read_text())
            from isaaclab_pipeline.piper_control_profiles import control_parameters
            parameters = control_parameters(parameters, self.args.piper_control_mode)
            parameters['path_interpolation'] = getattr(self.args, 'piper_dynamics_interpolation', 'pchip')
            if self.args.record_dynamics:
                write_json(cycle_dir / f'dynamics_request_{len(self.trajectories):02d}_{stage}.json', {
                    'positions': positions, 'joint_names': list(trajectory.joint_names),
                    'parameters': parameters,
                })
            try:
                prepared_dynamics = reuse_prepared_dynamics(
                    trajectory.prepared_dynamics, positions, trajectory.joint_names, parameters)
                if prepared_dynamics is None:
                    dynamic_curve, dynamic_report = self.dynamics_client.compute(
                        positions, trajectory.joint_names, parameters)
                else:
                    dynamic_curve, dynamic_report = prepared_dynamics
            except RuntimeError as exc:
                raise RuntimeError(
                    f'{self.args.piper_control_mode} retiming failed at {stage}; '
                    f'unconstrained timing is disabled: {exc}'
                ) from exc
            if dynamic_curve is None:
                dynamic_report["playback_phases"] = playback_phases
                dynamic_report["execution_preparation_wall_s"] = (
                    time.perf_counter() - dynamics_prepare_started
                )
            else:
                dynamic_report['execution_geometry'] = 'toppra_cubic_spline'
                curve_check_started = time.perf_counter()
                curve_samples = dynamic_curve.collision_samples()
                if dynamics_recovery_link_names != ():
                    curve_collision = self.planner.check_recovery_curve(
                        trajectory.joint_names, curve_samples, dynamics_recovery_link_names)
                else:
                    curve_collision = self.planner.check_execution_curve(
                        trajectory.joint_names, curve_samples, dynamics_contact_obstacles)
                dynamic_report['collision_revalidation'] = 'sampled_executed_cubic_spline'
                dynamic_report['curve_collision_check'] = curve_collision
                dynamic_report['curve_collision_sample_count'] = len(curve_samples)
                dynamic_report['curve_collision_wall_s'] = time.perf_counter() - curve_check_started
                dynamic_report['curve_collision_call_profiles'] = copy.deepcopy(
                    getattr(self.planner, 'collision_call_profiles', {}))
                dynamic_report['curve_collision_phase_profile'] = copy.deepcopy(
                    getattr(self.planner, 'execution_curve_phase_profile', {}))
                if not curve_collision['passed']:
                    write_json(cycle_dir / f'rejected_dynamics_curve_{stage}.json', dynamic_report)
                    raise RuntimeError(f'Retimed execution curve failed collision validation at {stage}')
                dynamic_report['playback_phases'] = playback_phases
                dynamic_report['stage'] = stage
                dynamic_report['source_positions_sha256'] = hashlib.sha256(
                    np.asarray(positions, dtype='<f8').tobytes()).hexdigest()
                dynamic_report['source_joint_names'] = list(trajectory.joint_names)
                local_timing['waypoint_times_s'] = dynamic_curve.waypoint_times(positions)
                velocities = dynamic_curve.sample_many(local_timing['waypoint_times_s'])[1]
                dynamic_report['batch_waypoint_velocity_sampling'] = True
                local_timing['duration_s'] = float(dynamic_curve.times[-1])
                local_timing['joint_timing_scale'] = local_timing['duration_s'] / source_duration
                local_timing['retiming_strategy'] = 'inverse_dynamics_toppra_source_polyline'
                if self.args.record_dynamics:
                    np.savez_compressed(cycle_dir / f'dynamics_{len(self.trajectories):02d}_{stage}.npz', **dynamic_curve.values)
                dynamic_report['execution_preparation_wall_s'] = time.perf_counter() - dynamics_prepare_started
            if self.args.record_dynamics:
                dynamic_report['execution_preparation_started_monotonic_s'] = dynamics_prepare_started
                write_json(cycle_dir / f'dynamics_{len(self.trajectories):02d}_{stage}.json', dynamic_report)
            self.stage_timings.append({
                "stage": "trajectory_parameterization",
                "motion_stage": stage,
                "category": "synchronous_parameterization",
                "wall_duration_s": dynamic_report["execution_preparation_wall_s"],
                "simulation_duration_s": 0.0,
                "ok": True,
            })
        waypoint_times = local_timing["waypoint_times_s"]
        joint_timing_scale = local_timing["joint_timing_scale"]
        intended_duration = local_timing["duration_s"]
        timing_scale = intended_duration / source_duration
        def stage_velocity_feedforward(stage_name):
            if dynamic_curve is not None:
                return 1.0
            value = (
                self.args.transition_velocity_feedforward
                if stage_name in {"release_retreat", "perception_transit"}
                else self.args.trajectory_velocity_feedforward
            )
            if (
                self.planner.robot_family == "piper"
                and self.args.motion_limit_policy == "joint-model"
                and (self.args.unramped_joint_timing or stage_name in {
                    "pregrasp", "next_candidate_planning_transit",
                    "perception_transit", "release_retreat",
                })
            ):
                # Match velocity targets to the retimed position path.
                return 1.0
            if stage_name == "pregrasp":
                return max(value, PREGRASP_VELOCITY_FEEDFORWARD)
            if stage_name in {
                "contact_planned",
                "contact_rgbd_merged",
                "contact_refine_planned",
                "contact_finalize_planned",
            }:
                return max(value, CONTACT_VELOCITY_FEEDFORWARD)
            if stage_name == "lift_planned":
                return max(value, LIFT_VELOCITY_FEEDFORWARD)
            if stage_name in {"predrop", "predrop_recovery"}:
                return max(value, PREDROP_VELOCITY_FEEDFORWARD)
            if stage_name == "release_lower":
                return max(value, RELEASE_LOWER_VELOCITY_FEEDFORWARD)
            if stage_name == "release_transition":
                return max(
                    value,
                    RELEASE_LOWER_VELOCITY_FEEDFORWARD,
                    RELEASE_RETREAT_VELOCITY_FEEDFORWARD,
                )
            if stage_name == "release_retreat":
                return max(value, RELEASE_RETREAT_VELOCITY_FEEDFORWARD)
            if stage_name == "transport_reorient":
                return max(value, TRANSPORT_REORIENT_VELOCITY_FEEDFORWARD)
            if stage_name == "next_candidate_planning_transit":
                return max(value, NEXT_CANDIDATE_TRANSIT_VELOCITY_FEEDFORWARD)
            return value

        velocity_feedforward = stage_velocity_feedforward(
            playback_phases[0]["stage"]
        )

        # All planner-dependent trajectory inspection is complete above.
        # Scene 2 uses this boundary to launch the next suction query while an
        # already planned, unloaded transit is visibly playing back. cuRobo is
        # therefore never called concurrently from two threads.
        if playback_start_hook is not None:
            playback_start_hook()

        previous_command_position = measured_start.copy()
        previous_measured_velocity = (
            self.robot.data.joint_vel[0, self.arm_joint_ids]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        initial_velocity_target = self.robot.data.joint_vel_target
        # Input acceleration is command-to-command. Residual measured motion
        # is tracked separately; it is not the last issued velocity reference.
        previous_command_velocity = (
            initial_velocity_target[0, self.arm_joint_ids].detach().cpu().numpy().copy()
            if dynamic_curve is not None and initial_velocity_target is not None
            else previous_measured_velocity.copy())
        maximum_commanded_joint_speed = np.abs(previous_command_velocity)
        maximum_commanded_joint_acceleration = np.zeros_like(
            previous_command_velocity
        )
        maximum_actual_joint_speed = np.abs(previous_measured_velocity)
        maximum_actual_joint_acceleration = np.zeros_like(
            previous_measured_velocity
        )
        velocity_hold_brake_steps = 0

        def command_row(
            row,
            velocity,
            progress_scale=1.0,
            local_velocity_scale=1.0,
            apply_trajectory_velocity_scaling=True,
        ):
            nonlocal previous_command_position, previous_command_velocity
            nonlocal maximum_commanded_joint_speed
            nonlocal maximum_commanded_joint_acceleration
            nonlocal velocity_hold_brake_steps
            commanded_velocity = np.asarray(velocity, dtype=np.float64)
            if apply_trajectory_velocity_scaling:
                target_delta = np.asarray(row, dtype=np.float64) - (
                    previous_command_position
                )
                target_is_held = bool(
                    progress_scale <= 1.0e-6
                    or np.max(np.abs(target_delta)) <= 1.0e-8
                )
                if target_is_held:
                    # A stationary position reference must remove velocity
                    # feedforward immediately. The articulation drive enforces
                    # its own effort/dynamic response while the software avoids
                    # carrying stale velocity into a hold.
                    commanded_velocity = np.zeros_like(
                        previous_command_velocity
                    )
                    velocity_hold_brake_steps += 1
                else:
                    raw_velocity = np.clip(
                        velocity_feedforward
                        * target_delta
                        / self.dt,
                        -effective_joint_speed_limits,
                        effective_joint_speed_limits,
                    )
                    commanded_velocity = continuous_velocity_target(
                        previous_command_position,
                        row,
                        self.dt,
                        previous_command_velocity,
                        effective_joint_speed_limits,
                        effective_joint_acceleration_limits,
                        feedforward=velocity_feedforward,
                    )
                    braking = (
                        np.sign(raw_velocity) != np.sign(previous_command_velocity)
                    ) | (
                        np.abs(raw_velocity) < np.abs(previous_command_velocity)
                    )
                    commanded_velocity[braking] = raw_velocity[braking]
            else:
                commanded_velocity = np.clip(
                    commanded_velocity,
                    -effective_joint_speed_limits,
                    effective_joint_speed_limits,
                )
            maximum_commanded_joint_speed = np.maximum(
                maximum_commanded_joint_speed, np.abs(commanded_velocity)
            )
            maximum_commanded_joint_acceleration = np.maximum(
                maximum_commanded_joint_acceleration,
                np.abs(commanded_velocity - previous_command_velocity) / self.dt,
            )
            self.robot.set_joint_position_target(
                torch.as_tensor(row[None], dtype=torch.float32),
                joint_ids=self.arm_joint_ids,
            )
            self.robot.set_joint_velocity_target(
                torch.as_tensor(
                    commanded_velocity[None],
                    dtype=torch.float32,
                ),
                joint_ids=self.arm_joint_ids,
            )
            previous_command_position = np.asarray(row, dtype=np.float64).copy()
            previous_command_velocity = commanded_velocity.copy()
            pending = getattr(self, "pending_release_motion", None)
            if pending and np.max(np.abs(commanded_velocity)) > .001:
                profiler = pending.get('profiler')
                if profiler is not None:
                    profiler.disable()
                    self.diagnostic_futures.append(self.diagnostic_executor.submit(
                        profiler.dump_stats, str(pending['cycle_dir'] / 'release_handoff.pstats')))
                write_json(pending["cycle_dir"] / "release_to_next_motion.json", {
                    "wall_s": time.perf_counter() - pending["wall"],
                    "simulation_s": (self.frame_count - pending["frame"]) * self.dt,
                    "next_stage": stage, "next_cycle_dir": str(cycle_dir),
                    "measurement": "open_feedback_to_first_nonzero_joint_velocity_command",
                })
                self.pending_release_motion = None
            self._step(render=not self.args.headless)
            if step_hook is not None:
                step_hook()

        command_steps = 0
        sensor_completion = False
        playback_elapsed = 0.0
        previous_target = measured_start.copy()
        governed_progress_scale = 1.0
        maximum_tracking_error = 0.0
        previous_tracking_vector = None
        tracking_limited_steps = 0
        governor_limited_steps = 0
        blocked_steps = 0
        recovery_hold_steps = 0
        recovery_active = False
        active_phase_index = 0
        velocity_feedforward = stage_velocity_feedforward(
            playback_phases[active_phase_index]["stage"]
        )
        self.active_stage = playback_phases[active_phase_index]["stage"]
        filtered_tcp_speed = 0.0
        maximum_measured_tcp_speed = 0.0
        tcp_governor_limited_steps = 0
        blocked_timeout_s = (
            0.08
            if accept_physical_contact_stop
            else 1.0
            if stage.startswith("predrop_segment_")
            else JOINT_TRACKING_BLOCKED_TIMEOUT_S
        )
        maximum_blocked_steps = max(
            1, int(math.ceil(blocked_timeout_s / self.dt))
        )
        maximum_command_steps = max(
            2,
            int(
                math.ceil(
                    (intended_duration + blocked_timeout_s + 1.0)
                    / self.dt
                )
            ),
        )
        playback_abort_reason = None
        event_records = []
        event_callback_wall_duration = 0.0
        first_dynamics_tick = None
        pending_events = []
        for event in waypoint_events or []:
            source_index = int(event["waypoint_index"])
            playback_index = min(
                len(waypoint_times) - 1,
                max(0, source_index + max(0, bridge_steps - 1)),
            )
            pending_events.append(
                {
                    **event,
                    "playback_index": playback_index,
                    "playback_time_s": float(waypoint_times[playback_index]),
                    "triggered": False,
                }
            )
        while True:
            measured = (
                self.robot.data.joint_pos[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
            )
            measured_velocity = (
                self.robot.data.joint_vel[0, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
            )
            maximum_actual_joint_speed = np.maximum(
                maximum_actual_joint_speed, np.abs(measured_velocity)
            )
            maximum_actual_joint_acceleration = np.maximum(
                maximum_actual_joint_acceleration,
                np.abs(measured_velocity - previous_measured_velocity) / self.dt,
            )
            previous_measured_velocity = measured_velocity.copy()
            tracking_error = float(np.max(np.abs(previous_target - measured)))
            tracking_vector = previous_target - measured
            predictive_tracking_error = predicted_joint_tracking_error(
                tracking_vector, previous_tracking_vector)
            previous_tracking_vector = tracking_vector.copy()
            maximum_tracking_error = max(maximum_tracking_error, tracking_error)
            if (completion_condition is not None
                    and maximum_tracking_error <= JOINT_TRACKING_HOLD_ERROR_RAD
                    and completion_condition()):
                sensor_completion = True
                self.robot.set_joint_position_target(
                    torch.as_tensor(measured[None], dtype=torch.float32), joint_ids=self.arm_joint_ids)
                self.robot.set_joint_velocity_target(
                    torch.zeros((1, len(measured)), dtype=torch.float32), joint_ids=self.arm_joint_ids)
                break
            active_control_stage = playback_phases[active_phase_index]["stage"]
            smooth_recovery = smooth_tracking_recovery_stage(active_control_stage)
            governor_tracking_error = (
                predictive_tracking_error if smooth_recovery else tracking_error)
            full_speed_tracking_error = JOINT_TRACKING_FULL_SPEED_ERROR_RAD
            tracking_hold_error = JOINT_TRACKING_HOLD_ERROR_RAD
            adaptive_tracking = bool(
                not joint_model_timing
                or (
                    accept_physical_contact_stop
                    and active_control_stage in {
                        "contact_planned", "contact_rgbd_merged",
                        "contact_refine_planned", "contact_finalize_planned",
                        "contact_close_retry",
                    }
                )
            )
            requested_progress_scale = (
                joint_tracking_progress_scale(
                    governor_tracking_error,
                    full_speed_tracking_error,
                    tracking_hold_error,
                )
                if adaptive_tracking
                else 1.0
            )
            ee_quaternion_w = (
                self.robot.data.body_quat_w[0, self.ee_body_id]
                .detach()
                .cpu()
                .numpy()
            )
            tcp_offset_w = quat_wxyz_to_matrix(ee_quaternion_w) @ np.asarray(
                [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
            )
            ee_linear_velocity_w = (
                self.robot.data.body_lin_vel_w[0, self.ee_body_id]
                .detach()
                .cpu()
                .numpy()
            )
            ee_angular_velocity_w = (
                self.robot.data.body_ang_vel_w[0, self.ee_body_id]
                .detach()
                .cpu()
                .numpy()
            )
            instantaneous_tcp_speed = float(
                np.linalg.norm(
                    ee_linear_velocity_w
                    + np.cross(ee_angular_velocity_w, tcp_offset_w)
                )
            )
            filtered_tcp_speed += TCP_SPEED_GOVERNOR_FILTER_ALPHA * (
                instantaneous_tcp_speed - filtered_tcp_speed
            )
            maximum_measured_tcp_speed = max(
                maximum_measured_tcp_speed, instantaneous_tcp_speed
            )
            active_tcp_speed_limit = stage_tcp_speed_limit(
                playback_phases[active_phase_index]["stage"]
            )
            if active_tcp_speed_limit is not None:
                tcp_progress_scale = tcp_speed_progress_scale(
                    max(filtered_tcp_speed, instantaneous_tcp_speed),
                    active_tcp_speed_limit,
                    soft_limit_ratio=TCP_SPEED_GOVERNOR_SOFT_LIMIT_RATIO,
                )
                requested_progress_scale = min(
                    requested_progress_scale, tcp_progress_scale
                )
                if tcp_progress_scale < 1.0:
                    tcp_governor_limited_steps += 1
            # A command advances one PhysX step. Wall-clock timing includes GUI
            # rendering and must not make the target outrun the simulated arm.
            nominal_step = self.dt
            governed_progress_scale = (
                rate_limit_progress_scale(
                    governed_progress_scale,
                    requested_progress_scale,
                    nominal_step,
                    self.args.tracking_governor_acceleration,
                    self.args.tracking_governor_braking,
                )
                if adaptive_tracking
                else 1.0
            )
            # TCP protection is a hard physical envelope, unlike ordinary
            # tracking-rate recovery. Apply its braking request immediately;
            # continuous_velocity_target still acceleration-limits the joint
            # velocity feedforward, while recovery toward full speed remains
            # governed above.
            if active_tcp_speed_limit is not None:
                governed_progress_scale = min(
                    governed_progress_scale, tcp_progress_scale
                )
            # A true hold threshold must freeze trajectory time immediately.
            # Gradually braking the progress scale still advances a lagging
            # target for several frames, which is particularly harmful on a
            # long predrop transfer. The recovery branch below commands only
            # the already-issued target until the measured joints catch up.
            recovery_active = (
                joint_tracking_recovery_active(
                    recovery_active,
                    governor_tracking_error,
                    trigger_error_rad=0.036,
                    release_error_rad=full_speed_tracking_error,
                )
                if adaptive_tracking
                else False
            )
            holding_for_recovery = recovery_active
            if holding_for_recovery:
                governed_progress_scale = 0.0
            if requested_progress_scale < 1.0:
                tracking_limited_steps += 1
            if governed_progress_scale < 1.0:
                governor_limited_steps += 1
            if command_steps >= maximum_command_steps:
                playback_abort_reason = "joint_tracking_timeout"
                break

            # Do not abort before the simulated arm has received a chance to
            # converge to the last commanded target. The previous code broke
            # as soon as the governor reached zero, which made a temporary
            # tracking excursion on a long transport path unrecoverable.
            # Holding the current target advances PhysX but never advances
            # trajectory time, so this cannot move the TCP through a planned
            # collision boundary.
            if holding_for_recovery:
                blocked_steps += 1
                recovery_hold_steps += 1
                # Keep the joint target fixed, but command a bounded velocity
                # toward it. A zero velocity target acts as a brake for the
                # Isaac position/velocity actuator, so a lagging joint cannot
                # recover even though the path has stopped advancing.
                recovery_velocity = np.clip(
                    (previous_target - measured) / JOINT_TRACKING_RECOVERY_TIME_S,
                    -effective_joint_speed_limits,
                    effective_joint_speed_limits,
                )
                command_row(
                    previous_target,
                    recovery_velocity,
                    apply_trajectory_velocity_scaling=False,
                )
                command_steps += 1
                if blocked_steps >= maximum_blocked_steps:
                    playback_abort_reason = (
                        "expected_physical_contact_stop"
                        if accept_physical_contact_stop
                        else "joint_tracking_blocked"
                    )
                    break
                continue
            blocked_steps = 0

            if command_steps:
                playback_elapsed = min(
                    intended_duration,
                    playback_elapsed + nominal_step * governed_progress_scale,
                )
                if intended_duration - playback_elapsed <= 1e-12:
                    playback_elapsed = intended_duration
            elif dynamic_curve is not None:
                from isaaclab_pipeline.dynamics_client import first_feasible_dynamics_time
                playback_elapsed = first_feasible_dynamics_time(
                    dynamic_curve, intended_duration, self.dt, governed_progress_scale,
                    previous_command_velocity, effective_joint_acceleration_limits)
                first_dynamics_tick = {
                    'reference_time_s': float(playback_elapsed),
                    'full_reference_time_s': min(intended_duration, self.dt*governed_progress_scale),
                    'physics_interval_s': self.dt,
                    'previous_velocity_rad_s': previous_command_velocity.copy(),
                    'measured_velocity_rad_s': previous_measured_velocity.copy(),
                    'velocity_origin': ('last_command_target' if initial_velocity_target is not None
                                        else 'measured_fallback'),
                    'acceleration_limits_rad_s2': effective_joint_acceleration_limits.copy(),
                }
            if dynamic_curve is not None:
                row, velocity, local_velocity_scale = dynamic_curve.sample(playback_elapsed)
                velocity = velocity * governed_progress_scale
            else:
                row, velocity, local_velocity_scale = interpolate_timed_joint_trajectory(
                    positions, velocities, waypoint_times, playback_elapsed, trajectory.interpolation_dt)
            while active_phase_index + 1 < len(playback_phases):
                next_phase = playback_phases[active_phase_index + 1]
                boundary_time = float(
                    waypoint_times[int(next_phase["playback_index"])]
                )
                if playback_elapsed + 1e-9 < boundary_time:
                    break
                active_phase_index += 1
                self.active_stage = playback_phases[active_phase_index]["stage"]
                velocity_feedforward = stage_velocity_feedforward(
                    playback_phases[active_phase_index]["stage"]
                )
            previous_target = np.asarray(row, dtype=np.float64)
            terminal_stop = bool(
                joint_model_timing and self.planner.robot_family == "piper"
                and self.args.unramped_joint_timing
                and playback_elapsed >= intended_duration
            )
            command_row(
                row,
                np.zeros_like(velocity) if terminal_stop else velocity,
                governed_progress_scale,
                local_velocity_scale=local_velocity_scale,
                apply_trajectory_velocity_scaling=not terminal_stop and dynamic_curve is None,
            )
            command_steps += 1
            for event in pending_events:
                if event["triggered"] or playback_elapsed + 1e-9 < event["playback_time_s"]:
                    continue
                event["triggered"] = True
                trigger_wall_elapsed = time.perf_counter() - wall_started
                event_started = time.perf_counter()
                callback_result = event["callback"]()
                callback_wall_duration = time.perf_counter() - event_started
                event_callback_wall_duration += callback_wall_duration
                if event.get("stage_after"):
                    self.active_stage = event["stage_after"]
                event_ok = bool(
                    callback_result.get("ok", True)
                    if isinstance(callback_result, dict)
                    else callback_result is not False
                )
                event_records.append(
                    {
                        "name": event.get("name", "waypoint_event"),
                        "source_waypoint_index": int(event["waypoint_index"]),
                        "playback_waypoint_index": int(event["playback_index"]),
                        "planned_time_s": event["playback_time_s"],
                        "actual_playback_time_s": float(playback_elapsed),
                        "trigger_wall_elapsed_s": trigger_wall_elapsed,
                        "frame": int(self.frame_count),
                        "stage_before": trace_stage or stage,
                        "stage_after": event.get("stage_after"),
                        "callback_wall_duration_s": callback_wall_duration,
                        "ok": event_ok,
                    }
                )
                if not event_ok and event.get("abort_on_failure", False):
                    playback_abort_reason = (
                        f"waypoint_event_failed:{event.get('name', 'waypoint_event')}"
                    )
                    break
            if playback_abort_reason is not None:
                break
            if playback_elapsed >= intended_duration:
                break
        final = self.robot.data.joint_pos[0, self.arm_joint_ids].detach().cpu().numpy()
        completion_target = positions[-1]
        error = float(np.max(np.abs(final - completion_target)))
        actual_settle_steps = 0
        if (joint_model_timing and self.planner.robot_family == "piper"
                and accept_physical_contact_stop and not sensor_completion):
            # Transit tolerance is not contact evidence in either timing mode.
            # Vacuum feedback can terminate immediately; otherwise converge to
            # the checked endpoint before the separate attachment decision.
            joint_tracking_tolerance_rad = min(joint_tracking_tolerance_rad, .001)
            settle_steps = max(settle_steps, maximum_blocked_steps)
        if (
            playback_abort_reason is None
            and not sensor_completion
            and error >= joint_tracking_tolerance_rad
            and settle_steps
        ):
            final_target = torch.as_tensor(completion_target[None], dtype=torch.float32)
            self.robot.set_joint_position_target(
                final_target, joint_ids=self.arm_joint_ids
            )
            self.robot.set_joint_velocity_target(
                torch.zeros_like(final_target), joint_ids=self.arm_joint_ids
            )
            for actual_settle_steps in range(1, settle_steps + 1):
                self._step(render=not self.args.headless)
                final = (
                    self.robot.data.joint_pos[0, self.arm_joint_ids]
                    .detach()
                    .cpu()
                    .numpy()
                )
                error = float(np.max(np.abs(final - completion_target)))
                if (completion_condition is not None
                        and error <= JOINT_TRACKING_HOLD_ERROR_RAD
                        and completion_condition()):
                    sensor_completion = True
                    self.robot.set_joint_position_target(
                        torch.as_tensor(final[None], dtype=torch.float32),
                        joint_ids=self.arm_joint_ids,
                    )
                    break
                if error < joint_tracking_tolerance_rad:
                    break
        playback_wall_duration = time.perf_counter() - wall_started
        controller_wall_duration = max(
            1e-9, playback_wall_duration - event_callback_wall_duration
        )
        waypoint_events_ok = all(event["triggered"] for event in pending_events) and all(
            event["ok"] for event in event_records
        )
        physical_contact_stop_accepted = bool(
            accept_physical_contact_stop
            and playback_abort_reason == "expected_physical_contact_stop"
        )
        trajectory_ok = bool(
            waypoint_events_ok
            and (
                physical_contact_stop_accepted
                or sensor_completion
                or (
                    playback_abort_reason is None
                    and error < joint_tracking_tolerance_rad
                )
            )
        )
        path = cycle_dir / f"trajectory_{len(self.trajectories):02d}_{stage}.npz"
        np.savez_compressed(
            path,
            positions=positions,
            velocities=velocities,
            joint_names=np.asarray(trajectory.joint_names),
            interpolation_dt=np.asarray(trajectory.interpolation_dt),
            waypoint_times_s=waypoint_times,
        )
        self.trajectories.append(
            {
                "stage": stage,
                "path": str(path),
                "dynamics_timing_report": dynamic_report,
                "first_dynamics_tick": first_dynamics_tick,
                "waypoints": len(positions),
                "command_duration_s": intended_duration,
                "minimum_duration_s": 0.0 if joint_model_timing else float(minimum_duration_s),
                "requested_minimum_duration_s": float(minimum_duration_s),
                "trajectory_timing_scale": timing_scale,
                "joint_timing_scale": joint_timing_scale,
                "tcp_timing_scale": tcp_timing_scale,
                "timing_mode": (
                    "inverse_dynamics_toppra" if dynamic_curve is not None
                    else "joint_model_acceleration_constrained"
                    if joint_model_timing and self.args.piper_control_mode == 'acceleration'
                    else "joint_model_speed_saturated" if joint_model_timing
                    else "local_segment_retiming"
                ),
                "free_space_timing": self.args.free_space_timing,
                "cruise_phase_ranges": local_timing.get("cruise_phase_ranges", []),
                "tcp_limited_segment_count": local_timing[
                    "tcp_limited_segment_count"
                ],
                "joint_speed_limited_segment_count": local_timing[
                    "joint_speed_limited_segment_count"
                ],
                "acceleration_limited_segment_count": local_timing[
                    "acceleration_limited_segment_count"
                ],
                "acceleration_correction_scale": local_timing[
                    "acceleration_correction_scale"
                ],
                "maximum_local_timing_scale": local_timing[
                    "maximum_local_timing_scale"
                ],
                "mean_local_timing_scale": local_timing[
                    "mean_local_timing_scale"
                ],
                "planned_tcp_path_length_m": tcp_profile["path_length_m"],
                "planned_tcp_peak_speed_m_s": tcp_profile["peak_speed_m_s"],
                "planned_tcp_p95_speed_m_s": tcp_profile["p95_speed_m_s"],
                "execution_tcp_speed_limit_m_s": tcp_speed_limit,
                "motion_phases": [
                    {
                        "stage": phase["stage"],
                        "source_waypoint_index": phase["waypoint_index"],
                        "playback_waypoint_index": phase["playback_index"],
                        "command_tcp_speed_limit_m_s": stage_command_tcp_speed_limit(
                            phase["stage"]
                        ),
                        "physical_tcp_speed_limit_m_s": stage_tcp_speed_limit(
                            phase["stage"]
                        ),
                        "minimum_duration_s": 0.0 if joint_model_timing else float(
                            phase.get("minimum_duration_s", 0.0)
                        ),
                    }
                    for phase in playback_phases
                ],
                "execution_joint_speed_limit_rad_s": effective_joint_speed_limits.tolist(),
                "execution_joint_acceleration_limit_rad_s2": (
                    None
                    if not np.isfinite(effective_joint_acceleration_limits).all()
                    else effective_joint_acceleration_limits.tolist()
                ),
                "planned_joint_speed_utilization": local_timing.get(
                    "planned_joint_speed_utilization"
                ),
                "planned_joint_acceleration_utilization": local_timing.get(
                    "planned_joint_acceleration_utilization"
                ),
                "limiting_constraint": local_timing.get("limiting_constraint"),
                "retiming_strategy": local_timing.get("retiming_strategy"),
                "local_candidate_duration_s": local_timing.get(
                    "local_candidate_duration_s"
                ),
                "uniform_candidate_duration_s": local_timing.get(
                    "uniform_candidate_duration_s"
                ),
                "source_time_topp_candidate_duration_s": local_timing.get(
                    "source_time_topp_candidate_duration_s"
                ),
                "constrained_candidate_duration_s": local_timing.get(
                    "constrained_candidate_duration_s"
                ),
                "acceleration_refinement_wall_s": local_timing.get(
                    "acceleration_refinement_wall_s", 0.0
                ),
                "prepared_timing_reused": local_timing.get('prepared_timing_reused', False),
                "prepared_timing_start_repaired": local_timing.get('prepared_timing_start_repaired', False),
                "background_parameterization_wall_s": local_timing.get('background_parameterization_wall_s', 0.0),
                "maximum_commanded_joint_speed_rad_s": (
                    maximum_commanded_joint_speed.tolist()
                ),
                "maximum_commanded_joint_acceleration_rad_s2": (
                    maximum_commanded_joint_acceleration.tolist()
                ),
                "maximum_actual_joint_speed_rad_s": (
                    maximum_actual_joint_speed.tolist()
                ),
                "maximum_actual_joint_acceleration_rad_s2": (
                    maximum_actual_joint_acceleration.tolist()
                ),
                "actual_joint_speed_utilization": (
                    maximum_actual_joint_speed / effective_joint_speed_limits
                ).tolist(),
                "actual_joint_acceleration_utilization": (
                    None
                    if joint_model_timing
                    else (
                        maximum_actual_joint_acceleration
                        / effective_joint_acceleration_limits
                    ).tolist()
                ),
                "trajectory_velocity_feedforward": self.args.trajectory_velocity_feedforward,
                "applied_velocity_feedforward": velocity_feedforward,
                "velocity_feedforward_mode": (
                    "position_consistent_urdf_speed_bounded_with_fast_braking"
                    if joint_model_timing
                    else "position_consistent_acceleration_bounded_with_fast_braking"
                ),
                "velocity_hold_brake_steps": velocity_hold_brake_steps,
                "maximum_measured_tcp_speed_m_s": maximum_measured_tcp_speed,
                "tcp_speed_governor_soft_limit_ratio": (
                    TCP_SPEED_GOVERNOR_SOFT_LIMIT_RATIO
                ),
                "tcp_speed_governor_limited_steps": tcp_governor_limited_steps,
                "adaptive_settle_steps": actual_settle_steps,
                "continuity_bridge_steps": bridge_steps,
                "command_continuity_preserved": command_continuity_preserved,
                "planned_start_joint_error_rad": planned_start_error,
                "final_joint_error_rad": error,
                "joint_tracking_tolerance_rad": joint_tracking_tolerance_rad,
                "maximum_joint_tracking_error_rad": maximum_tracking_error,
                "tracking_limited_steps": tracking_limited_steps,
                "governor_limited_steps": governor_limited_steps,
                "tracking_recovery_hold_steps": recovery_hold_steps,
                "tracking_abort_reason": playback_abort_reason,
                "physical_contact_stop_accepted": physical_contact_stop_accepted,
                "sensor_completion": sensor_completion,
                "waypoint_events": event_records,
                "missing_waypoint_events": [
                    event.get("name", "waypoint_event")
                    for event in pending_events
                    if not event["triggered"]
                ],
                "wall_duration_s": playback_wall_duration,
                "controller_wall_duration_s": controller_wall_duration,
                "event_callback_wall_duration_s": event_callback_wall_duration,
                "playback_rate": intended_duration
                / controller_wall_duration,
                "ok": trajectory_ok,
            }
        )
        self.stage_timings.append(
            {
                "stage": stage,
                "category": "joint_trajectory",
                "wall_duration_s": self.trajectories[-1]["wall_duration_s"],
                "simulation_duration_s": (
                    command_steps + actual_settle_steps
                )
                * self.dt,
                "command_duration_s": intended_duration,
                "playback_rate": self.trajectories[-1]["playback_rate"],
                "steps": command_steps + actual_settle_steps,
                "ok": trajectory_ok,
            }
        )
        if len(event_records) == 1 and event_records[0].get("stage_after"):
            event = event_records[0]
            lower_wall = event["trigger_wall_elapsed_s"]
            retreat_wall = max(
                0.0,
                playback_wall_duration
                - lower_wall
                - event["callback_wall_duration_s"],
            )
            for phase_stage, phase_wall, phase_duration in (
                (
                    event["stage_before"],
                    lower_wall,
                    event["actual_playback_time_s"],
                ),
                (
                    event["stage_after"],
                    retreat_wall,
                    max(
                        0.0,
                        intended_duration - event["actual_playback_time_s"],
                    ),
                ),
            ):
                self.stage_timings.append(
                    {
                        "stage": phase_stage,
                        "category": "event_driven_joint_trajectory_phase",
                        "wall_duration_s": phase_wall,
                        "simulation_duration_s": phase_duration,
                        "command_duration_s": phase_duration,
                        "steps": int(round(phase_duration / self.dt)),
                        "ok": self.trajectories[-1]["ok"],
                        "parent_stage": stage,
                    }
                )
        return trajectory_ok

    def _target_ee_pose(self, tcp_position_b, tcp_quaternion_wxyz):
        rotation = quat_wxyz_to_matrix(tcp_quaternion_wxyz)
        ee_position = np.asarray(tcp_position_b) - rotation @ np.asarray(
            [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
        )
        return ee_position, np.asarray(tcp_quaternion_wxyz)

    def move_tcp_recovery(
        self,
        stage,
        tcp_position_b,
        tcp_quaternion_wxyz,
        timeout=6.0,
        position_tolerance=0.004,
        minimum_duration_s=0.0,
    ):
        """Use analytic Piper IK for recovery; retain DLS for other robots."""
        if not (
            self.planner.robot_family == "piper"
            and self.args.suction_ik_solver == "analytic"
        ):
            return self.move_tcp_dls(
                stage,
                tcp_position_b,
                tcp_quaternion_wxyz,
                timeout=timeout,
                position_tolerance=position_tolerance,
                minimum_duration_s=minimum_duration_s,
            )

        wall_started = time.perf_counter()
        joint_names, joint_positions = self.joint_state()
        disabled_obstacles = self.lift_contact_obstacle_names()
        self.planner.set_obstacle_states(
            [(name, False) for name in dict.fromkeys(disabled_obstacles)]
        )
        try:
            trajectory = self.planner.plan_contact_escape_interpolated(
                joint_names,
                joint_positions,
                tcp_position_b,
                tcp_quaternion_wxyz,
                target_name=None,
                contact_link_names=("ee_link", "ee_suction_link"),
                minimum_duration_s=minimum_duration_s,
                maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                sample_spacing_m=0.005,
            )
            if not trajectory.success and "lift" not in stage:
                trajectory = self.planner.plan_pose_interpolated(
                    joint_names,
                    joint_positions,
                    tcp_position_b,
                    tcp_quaternion_wxyz,
                    minimum_duration_s=minimum_duration_s,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                    collision_sample_count=24,
                    allow_start_state_collision=True,
                    allow_start_world_collision_escape=True,
                )
        finally:
            self.planner.set_obstacle_states(
                [(name, True) for name in dict.fromkeys(disabled_obstacles)]
            )
        recovery_dir = self.out_dir / "analytic_recovery"
        recovery_dir.mkdir(parents=True, exist_ok=True)
        ok = bool(
            trajectory.success
            and self.execute_trajectory(
                stage,
                trajectory,
                recovery_dir,
                dynamics_recovery_link_names=("ee_link", "ee_suction_link"),
                minimum_duration_s=minimum_duration_s,
                settle_steps=24,
                joint_tracking_tolerance_rad=max(0.025, position_tolerance),
            )
        )
        self.events.append(
            {
                "stage": stage,
                "controller": "piper_ikfast_analytic_recovery",
                "planner_status": trajectory.status,
                "ok": ok,
                "wall_duration_s": time.perf_counter() - wall_started,
            }
        )
        return ok

    def move_tcp_dls(
        self,
        stage,
        tcp_position_b,
        tcp_quaternion_wxyz,
        timeout=6.0,
        position_tolerance=0.004,
        minimum_duration_s=0.0,
    ):
        wall_started = time.perf_counter()
        self.active_stage = stage
        target_tcp = np.asarray(tcp_position_b, dtype=np.float64)
        target_quaternion = np.asarray(tcp_quaternion_wxyz, dtype=np.float64)
        _, start_ee_position, start_ee_quaternion = self.surface_gripper_tip_pose()
        start_tcp = start_ee_position + quat_wxyz_to_matrix(
            start_ee_quaternion
        ) @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
        distance = float(np.linalg.norm(target_tcp - start_tcp))
        profile_duration = cartesian_profile_duration(
            start_tcp,
            target_tcp,
            start_ee_quaternion,
            target_quaternion,
            self.args.cartesian_linear_speed,
            self.args.cartesian_angular_speed,
            self.args.cartesian_min_duration,
        )
        profile_duration = max(profile_duration, float(minimum_duration_s))
        self.ik.reset()
        max_steps = int(timeout / self.dt)
        profile_steps = min(
            max_steps,
            max(1, int(math.ceil(profile_duration / self.dt))),
        )
        stall_limit = max(1, int(round(self.args.dls_stall_seconds / self.dt)))
        best_error = float("inf")
        stalled_steps = 0
        stalled = False
        tracking_diverged = False
        position_error_m = float("inf")
        rotation_error_rad = float("inf")
        maximum_joint_target_delta = 0.0
        maximum_cross_track_error = 0.0
        final_path_projection = 0.0
        step_count = 0
        executed_profile_steps = 0
        path_delta = target_tcp - start_tcp
        path_length = float(np.linalg.norm(path_delta))
        path_direction = (
            path_delta / path_length
            if path_length > 1e-9
            else np.zeros(3, dtype=np.float64)
        )
        def command_pose(tcp_position, quaternion):
            target_position, target_ee_quaternion = self._target_ee_pose(
                tcp_position, quaternion
            )
            command = torch.as_tensor(
                [[*target_position, *target_ee_quaternion]], dtype=torch.float32
            )
            self.ik.set_command(command)
            root_pose = self.robot.data.root_pose_w
            ee_pose_w = self.robot.data.body_pose_w[:, self.ee_body_id]
            ee_position_b, ee_quaternion_b = subtract_frame_transforms(
                root_pose[:, :3],
                root_pose[:, 3:7],
                ee_pose_w[:, :3],
                ee_pose_w[:, 3:7],
            )
            jacobian = self.robot.root_physx_view.get_jacobians()[
                :, self.ee_jacobian_id, :, self.arm_joint_ids
            ]
            joint_position = self.robot.data.joint_pos[:, self.arm_joint_ids]
            desired = self.ik.compute(
                ee_position_b, ee_quaternion_b, jacobian, joint_position
            )
            # The DLS rate limit is defined in simulation time. Using rendered
            # wall time here allows a slow viewport to create oversized joint
            # target steps and then trigger a corrective stall.
            max_delta = self.args.dls_max_joint_speed * self.dt
            delta = torch.clamp(
                desired - joint_position, min=-max_delta, max=max_delta
            )
            bounded_target = torch.clamp(
                joint_position + delta,
                min=self.arm_joint_command_lower,
                max=self.arm_joint_command_upper,
            )
            self.robot.set_joint_position_target(
                bounded_target, joint_ids=self.arm_joint_ids
            )
            self.robot.set_joint_velocity_target(
                torch.zeros_like(joint_position), joint_ids=self.arm_joint_ids
            )
            self._step(render=(not self.args.headless or step_count % 5 == 0))
            updated_root_pose = self.robot.data.root_pose_w
            updated_ee_pose_w = self.robot.data.body_pose_w[:, self.ee_body_id]
            updated_position_b, updated_quaternion_b = subtract_frame_transforms(
                updated_root_pose[:, :3],
                updated_root_pose[:, 3:7],
                updated_ee_pose_w[:, :3],
                updated_ee_pose_w[:, 3:7],
            )
            position_error, rotation_error = compute_pose_error(
                updated_position_b,
                updated_quaternion_b,
                command[:, :3],
                command[:, 3:7],
                rot_error_type="axis_angle",
            )
            updated_ee_position = updated_position_b[0].detach().cpu().numpy()
            updated_ee_quaternion = updated_quaternion_b[0].detach().cpu().numpy()
            updated_tcp = updated_ee_position + quat_wxyz_to_matrix(
                updated_ee_quaternion
            ) @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
            return (
                float(torch.linalg.norm(position_error)),
                float(torch.linalg.norm(rotation_error)),
                float(torch.max(torch.abs(delta))),
                updated_tcp,
            )

        profile_step = 0
        while profile_step < max_steps:
            profile_step += 1
            progress = min(1.0, profile_step / profile_steps)
            profile_tcp, profile_quaternion = interpolate_pose(
                start_tcp,
                target_tcp,
                start_ee_quaternion,
                target_quaternion,
                progress,
            )
            (
                position_error_m,
                rotation_error_rad,
                joint_delta,
                actual_tcp,
            ) = command_pose(profile_tcp, profile_quaternion)
            maximum_joint_target_delta = max(maximum_joint_target_delta, joint_delta)
            step_count += 1
            executed_profile_steps += 1
            if path_length > 1e-9:
                actual_from_start = actual_tcp - start_tcp
                final_path_projection = float(
                    np.dot(actual_from_start, path_direction)
                )
                cross_track = float(
                    np.linalg.norm(
                        actual_from_start - final_path_projection * path_direction
                    )
                )
                maximum_cross_track_error = max(
                    maximum_cross_track_error, cross_track
                )
            else:
                cross_track = float(np.linalg.norm(actual_tcp - start_tcp))
                final_path_projection = 0.0
            if (
                cross_track > MAX_CARTESIAN_TRACKING_ERROR_M
                or final_path_projection < -0.03
                or final_path_projection > path_length + 0.03
                or rotation_error_rad > 0.25
            ):
                tracking_diverged = True
                joint_position = self.robot.data.joint_pos[:, self.arm_joint_ids].clone()
                self.robot.set_joint_position_target(
                    joint_position, joint_ids=self.arm_joint_ids
                )
                self.robot.set_joint_velocity_target(
                    torch.zeros_like(joint_position), joint_ids=self.arm_joint_ids
                )
                break
            if profile_step >= profile_steps:
                break

        best_error = position_error_m + 0.05 * rotation_error_rad
        remaining_steps = 0 if tracking_diverged else max_steps - step_count
        for _ in range(remaining_steps):
            if position_error_m < position_tolerance and rotation_error_rad < 0.06:
                break
            (
                position_error_m,
                rotation_error_rad,
                joint_delta,
                actual_tcp,
            ) = command_pose(target_tcp, target_quaternion)
            maximum_joint_target_delta = max(maximum_joint_target_delta, joint_delta)
            step_count += 1
            if path_length > 1e-9:
                actual_from_start = actual_tcp - start_tcp
                final_path_projection = float(
                    np.dot(actual_from_start, path_direction)
                )
                cross_track = float(
                    np.linalg.norm(
                        actual_from_start - final_path_projection * path_direction
                    )
                )
                maximum_cross_track_error = max(
                    maximum_cross_track_error, cross_track
                )
                if (
                    cross_track > MAX_CARTESIAN_TRACKING_ERROR_M
                    or final_path_projection < -0.03
                    or final_path_projection > path_length + 0.03
                    or rotation_error_rad > 0.25
                ):
                    tracking_diverged = True
                    break
            combined_error = position_error_m + 0.05 * rotation_error_rad
            if combined_error < best_error - 0.0002:
                best_error = combined_error
                stalled_steps = 0
            else:
                stalled_steps += 1
            if stalled_steps >= stall_limit:
                stalled = True
                break
        ok = bool(
            not tracking_diverged
            and position_error_m < position_tolerance
            and rotation_error_rad < 0.06
        )
        _, final_ee_position, final_ee_quaternion = self.surface_gripper_tip_pose()
        final_tcp = final_ee_position + quat_wxyz_to_matrix(
            final_ee_quaternion
        ) @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
        wall_duration = time.perf_counter() - wall_started
        event = {
            "stage": stage,
            "controller": "differential_ik_dls",
            "motion_profile": "minimum_jerk",
            "ok": ok,
            "steps": step_count,
            "profile_steps": profile_steps,
            "executed_profile_steps": executed_profile_steps,
            "final_settle_steps": step_count - executed_profile_steps,
            "profile_duration_s": profile_duration,
            "wall_duration_s": wall_duration,
            "playback_rate": profile_duration / max(wall_duration, 1e-9),
            "timeout_s": float(timeout),
            "position_tolerance_m": float(position_tolerance),
            "rotation_tolerance_rad": 0.06,
            "distance_m": distance,
            "start_tcp_m": start_tcp.tolist(),
            "target_tcp_m": target_tcp.tolist(),
            "final_tcp_m": final_tcp.tolist(),
            "target_quaternion_wxyz": target_quaternion.tolist(),
            "final_quaternion_wxyz": final_ee_quaternion.tolist(),
            "position_error_m": position_error_m,
            "rotation_error_rad": rotation_error_rad,
            "best_combined_error": best_error,
            "stalled_steps": stalled_steps,
            "maximum_joint_target_delta_rad": maximum_joint_target_delta,
            "joint_target_speed_limit_rad_s": self.args.dls_max_joint_speed,
            "linear_speed_limit_m_s": self.args.cartesian_linear_speed,
            "maximum_cross_track_error_m": maximum_cross_track_error,
            "final_path_projection_m": final_path_projection,
            "path_length_m": path_length,
        }
        if not ok:
            event["reason"] = (
                "tracking_diverged"
                if tracking_diverged
                else "stalled" if stalled else "timeout"
            )
        self.events.append(event)
        self.stage_timings.append(
            {
                "stage": stage,
                "category": "cartesian_servo",
                "wall_duration_s": event["wall_duration_s"],
                "simulation_duration_s": step_count * self.dt,
                "command_duration_s": profile_duration,
                "playback_rate": event["playback_rate"],
                "steps": step_count,
                "ok": ok,
            }
        )
        return ok

    def start_contact_vacuum(self):
        self.gripper.set_grippers_command(torch.tensor([1.0], dtype=torch.float32))
        return {"ok": True, "source": "vacuum_request_at_contact_boundary"}

    def contact_attachment_reached(self, candidate):
        if float(self.gripper.state[0]) != 1.0:
            return False
        tip, _, _ = self.surface_gripper_tip_pose()
        delta = np.asarray(tip) - np.asarray(candidate.contact_m)
        return bool(np.linalg.norm(delta) <= 0.020
                    and abs(float(np.dot(delta, candidate.normal))) <= SURFACE_GRIPPER_MAX_NORMAL_CLEARANCE_M)

    def command_gripper(self, close, timeout=1.5, emit_completion_frame=True):
        wall_started = time.perf_counter()
        self.active_stage = "gripper_close" if close else "gripper_open"
        command = 1.0 if close else -1.0
        expected = 1.0 if close else -1.0
        # The position reference is held throughout this feedback wait. Do
        # not keep driving with the preceding moving trajectory's velocity.
        self.robot.set_joint_velocity_target(
            torch.zeros((1, len(self.arm_joint_ids)), dtype=torch.float32),
            joint_ids=self.arm_joint_ids,
        )
        self.gripper.set_grippers_command(torch.tensor([command], dtype=torch.float32))
        ok = False
        steps = 0
        for steps in range(1, int(timeout / self.dt) + 1):
            self._step(render=not self.args.headless)
            if float(self.gripper.state[0]) == expected:
                ok = True
                break
        self.gripper.set_grippers_command(torch.tensor([0.0], dtype=torch.float32))
        if emit_completion_frame:
            # Scene 2 close immediately enters its feedback settle loop, which
            # supplies this completion frame without a duplicate GUI stall.
            self._step(render=not self.args.headless)
            steps += 1
        self.stage_timings.append(
            {
                "stage": self.active_stage,
                "category": "surface_gripper",
                "wall_duration_s": time.perf_counter() - wall_started,
                "simulation_duration_s": steps * self.dt,
                "steps": steps,
                "ok": ok,
            }
        )
        return ok

    def surface_gripper_tip_pose(self):
        root_pose = self.robot.data.root_pose_w
        ee_pose_w = self.robot.data.body_pose_w[:, self.ee_body_id]
        ee_position_b, ee_quaternion_b = subtract_frame_transforms(
            root_pose[:, :3],
            root_pose[:, 3:7],
            ee_pose_w[:, :3],
            ee_pose_w[:, 3:7],
        )
        ee_position = ee_position_b[0].detach().cpu().numpy()
        ee_quaternion = ee_quaternion_b[0].detach().cpu().numpy()
        tip_position = ee_position + quat_wxyz_to_matrix(ee_quaternion) @ np.asarray(
            [EE_TO_SURFACE_GRIPPER_M, 0.0, 0.0]
        )
        return tip_position, ee_position, ee_quaternion

    def surface_gripper_raycast(self, tip_position, ee_quaternion, distance=0.05):
        import omni.physx

        # ``tip_position`` and ``ee_quaternion`` are expressed in the UR10
        # base frame. PhysX scene queries always require world coordinates.
        # Scene 1's base is the world origin, which masked this distinction;
        # Scene 2 deliberately has a translated, side-mounted base.
        root_position = self.robot.data.root_pos_w[0].detach().cpu().numpy()
        root_rotation = quat_wxyz_to_matrix(
            self.robot.data.root_quat_w[0].detach().cpu().numpy()
        )
        tip_position_w = root_position + root_rotation @ np.asarray(
            tip_position, dtype=np.float64
        )
        axis = root_rotation @ (
            quat_wxyz_to_matrix(ee_quaternion) @ np.asarray([1.0, 0.0, 0.0])
        )
        query = omni.physx.get_physx_scene_query_interface()
        results = {}
        for name, direction in (("forward", axis), ("reverse", -axis)):
            hits = []
            ignored_robot_hits = 0

            def report_hit(hit):
                nonlocal ignored_robot_hits
                rigid_body = str(getattr(hit, "rigid_body", ""))
                collision = str(getattr(hit, "collision", ""))
                if "/Robot/" in rigid_body or "/Robot/" in collision:
                    ignored_robot_hits += 1
                else:
                    hits.append(
                        {
                            "distance_m": float(getattr(hit, "distance")),
                            "rigid_body": rigid_body,
                            "collision": collision,
                        }
                    )
                return True

            query.raycast_all(
                tuple(float(value) for value in tip_position_w),
                tuple(float(value) for value in direction),
                distance,
                report_hit,
            )
            hits.sort(key=lambda hit: hit["distance_m"])
            hit = hits[0] if hits else None
            results[name] = {
                "hit": hit is not None,
                "distance_m": hit["distance_m"] if hit else None,
                "rigid_body": hit["rigid_body"] if hit else "",
                "collision": hit["collision"] if hit else "",
                "ignored_robot_hits": ignored_robot_hits,
            }
        return results

    def parcel_boxes(self):
        robot_pose = pose_matrix(
            self.robot.data.root_pos_w[0].detach().cpu().numpy(),
            self.robot.data.root_quat_w[0].detach().cpu().numpy(),
        )
        robot_from_world = invert_transform(robot_pose)
        boxes = []
        positions = self.parcels.data.object_link_pos_w[0].detach().cpu().numpy()
        quaternions = self.parcels.data.object_link_quat_w[0].detach().cpu().numpy()
        for index, name in enumerate(self.parcels.object_names):
            world_rotation = quat_wxyz_to_matrix(quaternions[index])
            base_rotation = robot_from_world[:3, :3] @ world_rotation
            center = transform_points(robot_from_world, positions[index][None])[0]
            boxes.append(
                {
                    "name": name,
                    "center": center.tolist(),
                    "quaternion_wxyz": matrix_to_quat_wxyz(base_rotation).tolist(),
                    "dimensions": list(self.assets[index].dimensions_m),
                    "asset_id": self.assets[index].asset_id,
                    "index": index,
                }
            )
        return boxes

    def audit_scene2_parcel_states(self, cycle_dir):
        """Write simulator-only task-state evidence; never feed perception."""
        if ACTIVE_SCENE_NAME != "conveyor":
            return None
        positions = self.parcels.data.object_link_pos_w[0].detach().cpu().numpy()
        states = []
        escaped = []
        recoverable = []
        for index, name in enumerate(self.parcels.object_names):
            position = positions[index]
            on_slope = bool(
                SCENE2_SLOPE_HIGH_X_M - 0.08 <= position[0]
                <= SCENE2_SLOPE_LOW_X_M + 0.08
                and abs(position[1]) <= SCENE2_BELT_WIDTH_M * 0.5 + 0.05
                and position[2] >= SCENE2_BELT_TOP_Z_M - 0.04
            )
            on_recovery_belt = bool(
                SCENE2_SLOPE_LOW_X_M - 0.08 <= position[0] <= 0.60
                and abs(position[1]) <= SCENE2_BELT_WIDTH_M * 0.5 + 0.05
                and position[2] >= SCENE2_BELT_TOP_Z_M - 0.04
            )
            released = name in self.robot_released_parcels
            state = (
                "released_by_robot"
                if released
                else "on_slope"
                if on_slope
                else "recoverable_on_conveyor"
                if on_recovery_belt
                else "escaped"
            )
            states.append({"name": name, "position_w": position, "state": state})
            if state == "escaped":
                escaped.append(name)
            elif state == "recoverable_on_conveyor":
                recoverable.append(name)
        payload = {
            "states": states,
            "recoverable_unreleased_parcels": recoverable,
            "escaped_without_robot_release": escaped,
        }
        write_json(cycle_dir / "scene2_parcel_state_audit.json", payload)
        return payload

    def scene2_collision_name_map(self, actual_boxes=None):
        """Map live parcel names to the matching planner-world obstacle name."""
        actual_boxes = self.parcel_boxes() if actual_boxes is None else actual_boxes
        unused = {
            index
            for index, box in enumerate(actual_boxes)
            if box["name"] not in self.robot_released_parcels
        }
        names = {box["name"]: box["name"] for box in actual_boxes}
        for perceived in self.perceived_boxes:
            if not unused:
                break
            center = np.asarray(perceived["center"], dtype=np.float64)
            index = min(
                unused,
                key=lambda item: float(
                    np.linalg.norm(
                        center
                        - np.asarray(actual_boxes[item]["center"], dtype=np.float64)
                    )
                ),
            )
            names[actual_boxes[index]["name"]] = perceived["name"]
            unused.remove(index)
        return names

    def planner_world(self):
        boxes = ACTIVE_STATIC_WORLD_CUBOIDS()
        boxes.append(
            {
                "name": "ground",
                "center": [0.0, 0.0, -0.03],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "dimensions": [3.0, 3.0, 0.05],
            }
        )
        if ACTIVE_SCENE_NAME == "conveyor":
            # Diffusion/SAM remains the sole source of suction candidates and
            # perceived dimensions.  In simulation, however, the collision
            # world must represent the meshes that PhysX will actually move.
            # Match each visible SAM instance to its nearest live parcel and
            # retain the perceived name so candidate-specific obstacle
            # disabling continues to work.  This prevents overlapping partial
            # SAM OBBs from falsely invalidating the robot's current state.
            actual_boxes = self.parcel_boxes()
            collision_names = self.scene2_collision_name_map(actual_boxes)
            # ``select_plan`` runs concurrently while the main thread keeps
            # PhysX responsive. Preserve the exact name mapping used to build
            # this cuRobo world; recomputing a greedy map after even a tiny
            # parcel motion can refer to a non-existent ``perceived_N``.
            self.planner_world_collision_names = dict(collision_names)
            self.planner_world_collision_boxes = {}
            perceived_by_name = {box["name"]: box for box in self.perceived_boxes}
            for actual in actual_boxes:
                collision_name = collision_names[actual["name"]]
                perceived = perceived_by_name.get(collision_name)
                collision_box = {
                    **actual,
                    "name": collision_name,
                    "source": (
                        "sim_collision_sync_visible"
                        if perceived is not None
                        else "sim_collision_sync_unseen"
                    ),
                    "actual_sim_target": actual["name"],
                    "perception_score": (
                        perceived.get("score") if perceived is not None else None
                    ),
                }
                boxes.append(collision_box)
                self.planner_world_collision_boxes[collision_name] = dict(
                    collision_box
                )
            # Keep unseen parcels as collision obstacles too. They are never
            # candidates, but they can still block a transport trajectory.
            return boxes
        boxes.extend(self.perceived_boxes)
        boxes.extend(self.delivered_boxes)
        return boxes

    def sync_attached_target_collision(self, target_name, actual_target_name):
        """Replace a confirmed SAM OBB with Isaac's exact collision proxy.

        This runs only after the SurfaceGripper has physically closed on a
        named parcel. It never changes the RGB-D/SAM/Diffusion input or the
        candidate ranking; it supplies the execution planner with the same
        parcel dimensions and pose used by the simulator's contact world.
        """
        actual_box = next(
            box
            for box in self.parcel_boxes()
            if box["name"] == actual_target_name
        )
        synced_box = {
            **actual_box,
            "name": target_name,
            "source": "sim_collision_sync_attached",
            "actual_sim_target": actual_target_name,
        }
        self.perceived_boxes = [
            synced_box if box["name"] == target_name else box
            for box in self.perceived_boxes
        ]
        self.planner.update_world(self.planner_world())
        return synced_box

    def attached_target_collision(self, target_name, actual_target_name):
        """Reuse Scene 2's cycle collision world unless the parcel actually moved.

        The conveyor world is already built from live Isaac parcel boxes at
        the start of suction planning. Rebuilding every obstacle after contact
        adds a visible pause and is unnecessary when the selected parcel stayed
        within the conservative drift tolerance during approach.
        """
        if ACTIVE_SCENE_NAME != "conveyor":
            return self.sync_attached_target_collision(
                target_name, actual_target_name
            )
        actual_box = next(
            box
            for box in self.parcel_boxes()
            if box["name"] == actual_target_name
        )
        planned_box = getattr(self, "planner_world_collision_boxes", {}).get(
            target_name
        )
        drift_m = (
            float(
                np.linalg.norm(
                    np.asarray(actual_box["center"], dtype=np.float64)
                    - np.asarray(planned_box["center"], dtype=np.float64)
                )
            )
            if planned_box is not None
            else float("inf")
        )
        if drift_m > SCENE2_ATTACH_WORLD_REUSE_MAX_DRIFT_M:
            synced_box = self.sync_attached_target_collision(
                target_name, actual_target_name
            )
            synced_box["planner_world_reused"] = False
            synced_box["planner_world_target_drift_m"] = drift_m
            return synced_box
        synced_box = {
            **actual_box,
            "name": target_name,
            "source": "sim_collision_sync_attached_reused_cycle_world",
            "actual_sim_target": actual_target_name,
            "planner_world_reused": True,
            "planner_world_target_drift_m": drift_m,
        }
        self.perceived_boxes = [
            synced_box if box["name"] == target_name else box
            for box in self.perceived_boxes
        ]
        return synced_box

    def settle_surface_gripper_attachment(self):
        """Wait for transferable gripper/joint feedback, with a hard cap."""
        started = time.perf_counter()
        stable_steps = 0
        closed_steps = 0
        maximum_joint_speed = 0.0
        minimum_closed_steps = (
            1 if self.args.motion_limit_policy == "joint-model"
            else SCENE2_ATTACH_SETTLE_MIN_STEPS
        )
        for steps in range(1, SCENE2_ATTACH_SETTLE_MAX_STEPS + 1):
            self.active_stage = "surface_gripper_attach_settle"
            self._step(render=not self.args.headless)
            closed = float(self.gripper.state[0]) == 1.0
            closed_steps = closed_steps + 1 if closed else 0
            joint_speed = float(
                torch.max(
                    torch.abs(
                        self.robot.data.joint_vel[0, self.arm_joint_ids]
                    )
                )
                .detach()
                .cpu()
                .item()
            )
            maximum_joint_speed = max(maximum_joint_speed, joint_speed)
            stable_steps = (
                stable_steps + 1
                if joint_speed <= SCENE2_ATTACH_SETTLE_MAX_JOINT_SPEED_RAD_S
                else 0
            )
            if (
                steps >= minimum_closed_steps
                and closed_steps >= minimum_closed_steps
            ):
                break
        ok = float(self.gripper.state[0]) == 1.0
        self.stage_timings.append(
            {
                "stage": "surface_gripper_attach_settle",
                "category": "state_driven_surface_gripper_settle",
                "wall_duration_s": time.perf_counter() - started,
                "simulation_duration_s": steps * self.dt,
                "steps": steps,
                "minimum_steps": minimum_closed_steps,
                "maximum_steps": SCENE2_ATTACH_SETTLE_MAX_STEPS,
                "closed_steps": closed_steps,
                "stable_joint_velocity_steps": stable_steps,
                "maximum_joint_speed_rad_s": maximum_joint_speed,
                "joint_speed_threshold_rad_s": (
                    SCENE2_ATTACH_SETTLE_MAX_JOINT_SPEED_RAD_S
                ),
                "joint_speed_is_diagnostic_only": True,
                "uses_simulator_parcel_pose": False,
                "ok": ok,
            }
        )
        return ok

    def _check_loaded_dynamics_geometry(self, lift, drop):
        from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
        if drop is None:
            chain = lift
        else:
            direct = drop.get('direct_release_trajectory')
            chain = drop.get('optimized_loaded_chain') or self._concatenate_trajectories(
                'DYNAMICS_COMPLETE_GEOMETRY', lift,
                direct if direct is not None else drop['trajectory'],
                None if direct is not None else drop['release_trajectory'])
        samples = source_cubic_collision_samples(chain.positions,
            interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))
        limit_check = self.planner.check_source_joint_limits(chain.joint_names, chain.positions,
            getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))
        if not limit_check['passed']:
            return limit_check
        proof = self.planner.check_execution_curve(chain.joint_names, samples)
        return {**proof, 'curve_sample_count': len(samples)}

    def nominal_loaded_ranking_clock(self):
        """Rank checked geometry using C2 dynamics, never reuse it as loaded timing."""
        from isaaclab_pipeline.piper_control_profiles import control_parameters
        parameters = control_parameters(json.loads((REPO_DIR /
            'isaaclab_pipeline/config/piper_dynamics_simulation.json').read_text()),
            self.args.piper_control_mode)
        parameters['payload'] = None
        parameters['path_interpolation'] = getattr(self.args, 'piper_dynamics_interpolation', 'natural')
        def evaluate(positions, names):
            _, report = self.lookahead_dynamics_client.compute(positions, names, parameters)
            return {'duration_s': report['duration_s'], 'ranking_only': True}
        return evaluate

    def _check_loaded_dynamics_geometry_batch(self, lift, drops):
        from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
        fit = getattr(self.args, 'piper_dynamics_interpolation', 'pchip')
        reports, paths, owners = {}, [], []
        for i,drop in enumerate(drops):
            direct = drop.get('direct_release_trajectory')
            chain = drop.get('optimized_loaded_chain') or self._concatenate_trajectories(
                'DYNAMICS_COMPLETE_GEOMETRY', lift, direct if direct is not None else drop['trajectory'],
                None if direct is not None else drop['release_trajectory'])
            samples = source_cubic_collision_samples(chain.positions, interpolation=fit)
            limit = self.planner.check_source_joint_limits(chain.joint_names, chain.positions, fit)
            if not limit['passed']:
                reports[i] = limit
            else:
                paths.append(samples)
                owners.append(i)
        if paths:
            payload = self.planner._attached_payload_box
            checked = self.planner.check_attached_transfer_batch(lift.joint_names, paths,
                payload['name'], first_valid_only=True)
            if (not checked or len(checked)>len(paths)
                    or (len(checked)<len(paths) and not checked[-1]['passed'])):
                raise RuntimeError('Incomplete complete-loaded-curve batch')
            for owner,path,proof in zip(owners,paths,checked):
                reports[owner] = {**proof, 'curve_sample_count':len(path)}
        result = []
        for i in range(len(drops)):
            if i not in reports:
                break
            result.append(reports[i])
            if reports[i]['passed']:
                break
        return result

    def prepare_scene2_attached_lift(
        self,
        joint_names,
        joint_positions,
        target_name,
        lift_position,
        lift_quaternion,
        disabled_obstacles,
        drop_quaternion=None,
        drop_options=None,
        lift_position_alternatives=None,
        optimize_route=False,
        prepared_route=None,
        precommit_only=False,
        prepared_route_future=None,
        initial_preparation_callback=None,
        prepared_route_accepted=None,
        refinement_stop_requested=None,
    ):
        """Fit the payload and preplan lift plus delivery during PhysX settle."""
        started = time.perf_counter()
        attach_started = time.perf_counter()
        attached = self.planner.attach_object(
            joint_names, joint_positions, target_name
        )
        attach_duration = time.perf_counter() - attach_started
        attach_profile = copy.deepcopy(getattr(self.planner, 'last_payload_attach_profile', None))
        if not attached:
            return {
                "success": False,
                "attached": False,
                "trajectory": None,
                "status": "CUROBO_ATTACH_FAILED",
                "attach_duration_s": attach_duration,
                "attach_profile": attach_profile,
                "analytic_ik_duration_s": 0.0,
                "ik_solver": None,
                "planning_duration_s": 0.0,
                "wall_duration_s": time.perf_counter() - started,
            }
        actual_start_quaternion = self.planner.tcp_pose(joint_names, joint_positions)[1]
        outward_z = max(0., float(-quat_wxyz_to_matrix(actual_start_quaternion)[2, 0]))
        required_rigid_lift = MIN_PHYSICAL_LIFT_M + (
            PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * outward_z
            if self.planner.robot_family == 'piper' else 0.)
        cached_validation = None
        self.planner.record_loaded_reuse_failure = bool(getattr(self.args, 'record_dynamics', False))
        if prepared_route is not None:
            from isaaclab_pipeline.extraction_routes import reuse_loaded_preparation
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
            reused, cached_validation = reuse_loaded_preparation(
                self.planner, prepared_route, joint_names, joint_positions, target_name,
                ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.), minimum_lift_m=required_rigid_lift,
                defer_timing=bool(self.args.dynamics_timing),
                interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'),
                collision_positions=(lambda q: source_cubic_collision_samples(q,
                    interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip')))
                    if self.args.dynamics_timing else None)
            if reused is not None:
                if prepared_route_accepted is not None:
                    prepared_route_accepted()
                reused.update(attach_duration_s=attach_duration,
                              attach_profile=attach_profile,
                              wall_duration_s=time.perf_counter() - started)
                return reused
        obstacle_updates = [
            (name, False)
            for name in dict.fromkeys((target_name, *disabled_obstacles))
        ]
        self.planner.set_obstacle_states(obstacle_updates)
        if self.planner.robot_family == "piper":
            # Keep the actual attached orientation during extraction. Restoring
            # the pre-contact orientation can rotate a carton into its support.
            _, lift_quaternion = self.planner.tcp_pose(joint_names, joint_positions)
        analytic_started = time.perf_counter()
        analytic_candidates = self.planner.analytic_goal_candidates(
            joint_names,
            joint_positions,
            lift_position,
            lift_quaternion,
        )
        analytic_duration = time.perf_counter() - analytic_started
        planning_started = time.perf_counter()
        piper_analytic_only = bool(
            self.planner.robot_family == "piper"
            and self.args.suction_ik_solver == "analytic"
        )
        extraction_attempts = []
        cached_extraction_drop = None
        delivery_repair_attempted = False
        deferred_delivery_repair = None
        lift_endpoint_screen = None
        late_hint_checked = set()
        def reuse_completed_hint():
            nonlocal late_hint_checked, cached_validation
            if prepared_route_future is None or not prepared_route_future.done():
                return None
            from isaaclab_pipeline.lookahead import completed_loaded_route
            from isaaclab_pipeline.extraction_routes import reuse_loaded_preparation
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
            cached, readiness = completed_loaded_route(prepared_route_future, target_name)
            stage = readiness.get('hint_stage') or 'final'
            if stage in late_hint_checked:
                return None
            late_hint_checked.add(stage)
            if cached is None:
                extraction_attempts.append({'mode': 'late_completed_hint', **readiness, 'accepted': False})
                return None
            # The local search may have support obstacles disabled. A late
            # hint is only reusable against the full current loaded world.
            self.planner.set_obstacle_states(
                [(name, True) for name in dict.fromkeys(disabled_obstacles)
                 if name != target_name] + [(target_name, False)])
            reused, cached_validation = reuse_loaded_preparation(
                self.planner, cached, joint_names, joint_positions, target_name,
                ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.), minimum_lift_m=required_rigid_lift,
                defer_timing=bool(self.args.dynamics_timing),
                interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'),
                collision_positions=(lambda q: source_cubic_collision_samples(q,
                    interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip')))
                    if self.args.dynamics_timing else None)
            extraction_attempts.append({'mode': 'late_completed_hint', **readiness,
                                        'accepted': reused is not None, 'validation': cached_validation})
            if reused is None:
                self.planner.set_obstacle_states(obstacle_updates)
                return None
            if prepared_route_accepted is not None:
                prepared_route_accepted()
            reused.update(attach_duration_s=attach_duration,
                          attach_profile=attach_profile,
                          planning_duration_s=time.perf_counter() - planning_started,
                          wall_duration_s=time.perf_counter() - started,
                          late_loaded_hint_reused=True,
                          local_search_attempts_before_hint=extraction_attempts.copy())
            return reused
        if piper_analytic_only:
            from isaaclab_pipeline.extraction_routes import workspace_lift_displacements, LIFT_CHECKPOINT_RESERVE_M

            measured_start, _ = self.planner.tcp_pose(joint_names, joint_positions)
            extraction_positions = [lift_position]
            if not precommit_only:
                extraction_positions.extend(lift_position_alternatives or [])
            # Keep the fast existing routes first. Only blocked extractions
            # search the inward fan; all routes use the same payload checks.
            extraction_positions.extend(
                np.asarray(measured_start) + delta
                for delta in (workspace_lift_displacements(measured_start,
                    max(.12, required_rigid_lift + LIFT_CHECKPOINT_RESERVE_M)) if not precommit_only else [])
            )
            endpoint_screen_started = time.perf_counter()
            lift_endpoint_solutions = self.planner.analytic_batch_goal_candidates(
                joint_names, joint_positions, extraction_positions,
                [lift_quaternion] * len(extraction_positions))
            extraction_positions = [position for position, solutions in zip(
                extraction_positions, lift_endpoint_solutions) if solutions]
            lift_endpoint_screen = {
                'input_count': len(lift_endpoint_solutions),
                'reachable_count': len(extraction_positions),
                'wall_s': time.perf_counter() - endpoint_screen_started,
                'path_and_payload_checks_still_required': True,
            }
            trajectory = PlannedTrajectory(
                False, 'NO_REACHABLE_LOADED_LIFT_ENDPOINT', tuple(joint_names))
            cached_lift_prefix = None
            cached_prefix_check = None
            cached_block = (cached_validation or {}).get('collision_check', {})
            cached_blocker = cached_block.get('payload_obb', cached_block).get('obstacle')
            released_obstacles = {getattr(self, 'planner_world_collision_names', {}).get(name, name)
                                  for name in getattr(self, 'robot_released_parcels', ())}
            fixture_suffix_collision = bool(
                cached_block.get('other_obstacles_and_self_clear') is True
                and cached_block.get('payload_obb', {}).get('reason') == 'payload_obb_penetration_increased'
                and cached_blocker in {box['name'] for box in ACTIVE_STATIC_WORLD_CUBOIDS()})
            source_limit_rejection = bool(
                cached_validation is not None
                and cached_validation.get('reason') == 'actual_loaded_joint_limits_rejected'
                and cached_validation.get('joint_limit_check', {}).get('passed') is False
                and cached_validation.get('joint_limit_check', {}).get('geometry') == 'analytic_source_cubic_extrema')
            if (self.args.dynamics_timing and cached_validation is not None
                    and cached_validation.get('lift_prefix_proposal')
                    and (cached_blocker in released_obstacles or fixture_suffix_collision or source_limit_rejection)):
                from isaaclab_pipeline.extraction_routes import revalidate_cached_lift_prefix
                from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
                self.planner.set_obstacle_states(
                    [(name, True) for name in dict.fromkeys(disabled_obstacles)
                     if name != target_name] + [(target_name, False)])
                try:
                    cached_lift_prefix, cached_prefix_check = revalidate_cached_lift_prefix(
                        self.planner, cached_validation, joint_names, joint_positions, target_name,
                        required_rigid_lift,
                        lambda q: source_cubic_collision_samples(q,
                            interpolation=getattr(self.args,'piper_dynamics_interpolation','natural')),
                        getattr(self.args,'piper_dynamics_interpolation','natural'))
                finally:
                    self.planner.set_obstacle_states(obstacle_updates)
                cached_validation['lift_prefix_check'] = cached_prefix_check
                cached_validation['lift_prefix_trigger'] = (
                    'cached_source_joint_limits' if source_limit_rejection else
                    'fixture_payload_suffix_collision' if fixture_suffix_collision else 'released_obstacle')
                if cached_lift_prefix is not None:
                    prefix_goal, _ = self.planner.tcp_pose(joint_names, cached_lift_prefix.selected_goal)
                    extraction_positions.insert(0, np.asarray(prefix_goal))
            batched_lifts = {}
            for extraction_index, position in enumerate(extraction_positions):
                if prepared_route_future is not None:
                    reused = reuse_completed_hint()
                    if reused is not None:
                        return reused
                batch_planner = getattr(self.planner, 'plan_contact_escape_batch', None)
                fresh_index = extraction_index-int(cached_lift_prefix is not None)
                if (fresh_index >= 2 and not optimize_route and not precommit_only
                        and callable(batch_planner) and extraction_index not in batched_lifts):
                    batch = batch_planner(joint_names, joint_positions,
                        extraction_positions[extraction_index:extraction_index+4], lift_quaternion,
                        target_name=target_name, minimum_duration_s=self.args.lift_min_duration,
                        maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=.005)
                    batched_lifts.update({extraction_index+i: item for i, item in enumerate(batch)})
                used_batch_lift = extraction_index in batched_lifts
                used_cached_prefix = cached_lift_prefix is not None and extraction_index==0
                if used_cached_prefix:
                    trajectory = cached_lift_prefix
                    self.planner.last_contact_escape_report = cached_prefix_check['curve_check']
                elif used_batch_lift:
                    trajectory, self.planner.last_contact_escape_report = batched_lifts.pop(extraction_index)
                else:
                    trajectory = self.planner.plan_contact_escape_interpolated(
                        joint_names, joint_positions, position, lift_quaternion,
                        target_name=target_name, minimum_duration_s=self.args.lift_min_duration,
                        maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                        sample_spacing_m=.005)
                extraction_attempts.append({
                    "planning_mode": ("reused_checked_lift_prefix" if used_cached_prefix else
                                      "batched_contact_escape" if used_batch_lift else "serial_contact_escape"),
                    "position_m": np.asarray(position).tolist(),
                    "status": trajectory.status,
                    "success": bool(trajectory.success),
                    "contact_escape_check": getattr(self.planner, "last_contact_escape_report", None),
                })
                current_extraction = extraction_attempts[-1]
                if trajectory.success:
                    # Delivery checks can mutate the model's contact scope;
                    # never reuse pending proposals across that work.
                    batched_lifts.clear()
                    self.planner.set_obstacle_states(
                        [(name, True) for name in dict.fromkeys(disabled_obstacles)
                         if name != target_name] + [(target_name, False)]
                    )
                    exit_valid, exit_status = self.planner.check_state(
                        trajectory.joint_names, trajectory.selected_goal,
                    )
                    if not exit_valid:
                        current_extraction.update(success=False, exit_status=exit_status)
                        trajectory = PlannedTrajectory(
                            False, f"ATTACHED_LIFT_EXIT_COLLISION:{exit_status}",
                            tuple(joint_names),
                        )
                        self.planner.set_obstacle_states(obstacle_updates)
                        continue
                    if drop_quaternion is not None and drop_options:
                        proposed_drop = self._plan_drop_from_actual_lift(
                            joint_names, np.asarray(trajectory.selected_goal).tolist(),
                            tuple(drop_quaternion), drop_options, fast_path_only=True,
                            direct_release_only=precommit_only or used_cached_prefix,
                            loaded_prefix=trajectory if used_cached_prefix else None)
                        complete = drop_plan_is_trackable(proposed_drop)
                        if complete and self.args.dynamics_timing:
                            curve_proof = self._check_loaded_dynamics_geometry(trajectory, proposed_drop)
                            complete = curve_proof['passed']
                            current_extraction['complete_curve_check'] = curve_proof
                            if (not complete and not used_cached_prefix
                                    and not precommit_only and not delivery_repair_attempted):
                                if prepared_route_future is not None:
                                    reused = reuse_completed_hint()
                                    if reused is not None:
                                        return reused
                                    self.planner.set_obstacle_states(
                                        [(name, True) for name in dict.fromkeys(disabled_obstacles)
                                         if name != target_name] + [(target_name, False)])
                                from isaaclab_pipeline.extraction_routes import repair_loaded_delivery
                                delivery_repair_attempted = True
                                repaired, repair_report = repair_loaded_delivery(
                                    self.planner, trajectory, proposed_drop,
                                    self._check_loaded_dynamics_geometry,
                                    MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY,
                                    prefix_check=lambda first: self._check_loaded_dynamics_geometry(first, None))
                                current_extraction['fixed_endpoint_delivery_repair'] = repair_report
                                if repair_report.get('deferred'):
                                    deferred_delivery_repair = (
                                        copy.deepcopy(trajectory), copy.deepcopy(proposed_drop),
                                        np.asarray(position).copy(), current_extraction)
                                if repaired is not None:
                                    proposed_drop, complete = repaired, True
                        current_extraction.update(
                            complete_delivery=complete, delivery_status=proposed_drop.get('status'))
                        if not complete:
                            current_extraction['delivery_attempts'] = proposed_drop.get('attempts', [])
                            trajectory = PlannedTrajectory(
                                False, 'ATTACHED_EXTRACTION_WITHOUT_DELIVERY', tuple(joint_names))
                            self.planner.set_obstacle_states(obstacle_updates)
                            continue
                        cached_extraction_drop = proposed_drop
                        if used_cached_prefix:
                            proposed_drop['direct_release_diagnostics']['checked_cached_lift_prefix'] = True
                            cached_validation['lift_prefix_delivery_rebuilt'] = True
                    lift_position = np.asarray(position, dtype=np.float64)
                    break
            if deferred_delivery_repair is not None:
                deferred_lift, deferred_drop, deferred_position, deferred_record = deferred_delivery_repair
                if trajectory.success:
                    deferred_record['deferred_repair_not_needed_after_alternative'] = True
                else:
                    if prepared_route_future is not None:
                        reused = reuse_completed_hint()
                        if reused is not None:
                            return reused
                    # Preserve the original single fixed-endpoint fallback if
                    # every direct lift/delivery failed, including spline coupling.
                    self.planner.set_obstacle_states(
                        [(name, True) for name in dict.fromkeys(disabled_obstacles)
                         if name != target_name] + [(target_name, False)])
                    try:
                        repaired, repair_report = repair_loaded_delivery(
                            self.planner, deferred_lift, deferred_drop,
                            self._check_loaded_dynamics_geometry,
                            MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY)
                    finally:
                        self.planner.set_obstacle_states(obstacle_updates)
                    deferred_record['deferred_fixed_endpoint_delivery_repair'] = repair_report
                    if repaired is not None:
                        trajectory = deferred_lift
                        lift_position = deferred_position
                        cached_extraction_drop = repaired
                        deferred_record.update(complete_delivery=True,
                            complete_curve_check=repair_report['complete_curve_check'])
            if not trajectory.success and not precommit_only:
                if prepared_route_future is not None:
                    reused = reuse_completed_hint()
                    if reused is not None:
                        return reused
                from isaaclab_pipeline.extraction_routes import separated_lift_route

                bent_deliveries = {}
                def complete_bent_delivery(path):
                    if drop_quaternion is None or not drop_options:
                        return True
                    proposed = self._plan_drop_from_actual_lift(
                        joint_names, np.asarray(path.selected_goal).tolist(),
                        tuple(drop_quaternion), drop_options, fast_path_only=True)
                    if not drop_plan_is_trackable(proposed):
                        return False
                    if (self.args.dynamics_timing
                            and not self._check_loaded_dynamics_geometry(path, proposed)['passed']):
                        return False
                    bent_deliveries[tuple(path.selected_goal)] = proposed
                    return True

                bent, bent_target, bent_attempts = separated_lift_route(
                    self.planner, joint_names, joint_positions,
                    [lift_position, *(lift_position_alternatives or [])], lift_quaternion,
                    target_name, disabled_obstacles, self._concatenate_trajectories,
                    self.args.lift_min_duration, self.args.interpolated_joint_speed,
                    continuation=complete_bent_delivery,
                )
                extraction_attempts.append({'mode': 'separate_then_lift', 'attempts': bent_attempts,
                                            'success': bent is not None})
                if bent is not None:
                    trajectory, lift_position = bent, bent_target
                    cached_extraction_drop = bent_deliveries.get(tuple(bent.selected_goal))
        else:
            trajectory = PlannedTrajectory(
                False,
                "NO_ANALYTIC_LIFT_SOLUTION",
                tuple(joint_names),
                ik_candidates=analytic_candidates,
            )
            for analytic_candidate in analytic_candidates[:1]:
                trajectory = self.planner.plan_pose_interpolated(
                    joint_names,
                    joint_positions,
                    lift_position,
                    lift_quaternion,
                    minimum_duration_s=self.args.lift_min_duration,
                    maximum_joint_speed_rad_s=min(
                        0.55, self.args.interpolated_joint_speed
                    ),
                    collision_sample_count=SCENE2_LIFT_COLLISION_SAMPLE_COUNT,
                    startup_phase_blend=SCENE2_LIFT_STARTUP_PHASE_BLEND,
                    selected_goal_positions=analytic_candidate[
                        "joint_positions"
                    ],
                )
                if trajectory.success:
                    break
        numeric_fallback = False
        if not analytic_candidates and not piper_analytic_only:
            numeric_fallback = True
            trajectory = self.planner.plan_pose_interpolated(
                joint_names,
                joint_positions,
                lift_position,
                lift_quaternion,
                minimum_duration_s=self.args.lift_min_duration,
                maximum_joint_speed_rad_s=min(
                    0.55, self.args.interpolated_joint_speed
                ),
                collision_sample_count=SCENE2_LIFT_COLLISION_SAMPLE_COUNT,
                startup_phase_blend=SCENE2_LIFT_STARTUP_PHASE_BLEND,
            )
        # A continuity-best analytic branch can very occasionally make the
        # interpolated path collide even though another numeric branch exists.
        # Preserve the established numerical query as a bounded fallback.
        if (
            not trajectory.success
            and analytic_candidates
            and not piper_analytic_only
        ):
            numeric_fallback = True
            trajectory = self.planner.plan_pose_interpolated(
                joint_names,
                joint_positions,
                lift_position,
                lift_quaternion,
                minimum_duration_s=self.args.lift_min_duration,
                maximum_joint_speed_rad_s=min(
                    0.55, self.args.interpolated_joint_speed
                ),
                collision_sample_count=SCENE2_LIFT_COLLISION_SAMPLE_COUNT,
                startup_phase_blend=SCENE2_LIFT_STARTUP_PHASE_BLEND,
            )
        planning_duration = time.perf_counter() - planning_started
        drop_plan_result = None
        drop_planning_duration = 0.0
        if piper_analytic_only:
            # Initial payload/support contact exemptions end at extraction.
            # Preplanning the joined delivery while they remain disabled can
            # send the wrist or payload through a neighboring parcel.
            self.planner.set_obstacle_states(
                [(name, True) for name in dict.fromkeys(disabled_obstacles)
                 if name != target_name]
                + [(target_name, False)]
            )
        if trajectory.success and drop_quaternion is not None and drop_options:
            drop_started = time.perf_counter()
            drop_plan_result = cached_extraction_drop or self._plan_drop_from_actual_lift(
                joint_names,
                np.asarray(trajectory.selected_goal, dtype=np.float64).tolist(),
                tuple(drop_quaternion),
                drop_options,
                fast_path_only=True,
            )
            checked_raw_drop = copy.deepcopy(drop_plan_result) if self.args.dynamics_timing else None
            if (piper_analytic_only and not precommit_only
                    and drop_plan_is_trackable(drop_plan_result)
                    and not drop_plan_result.get('direct_release_diagnostics', {}).get('checked_cached_lift_prefix')):
                release = drop_plan_result["release_trajectory"]
                release_position, release_quaternion = self.planner.tcp_pose(
                    joint_names, release.selected_goal
                )
                direct_started = time.perf_counter()
                direct = self.planner.plan_pose_interpolated(
                    joint_names, trajectory.selected_goal,
                    release_position, release_quaternion,
                    selected_goal_positions=release.selected_goal,
                    minimum_duration_s=0.0,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                    collision_sample_count=64,
                )
                efficiency = (
                    self.planner.trajectory_tcp_path_efficiency(direct)
                    if direct.success else None
                )
                accepted = bool(
                    direct.success and efficiency is not None
                    and efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
                )
                drop_plan_result["direct_release_diagnostics"] = {
                    "accepted": accepted, "status": direct.status,
                    "tcp_path_efficiency": efficiency,
                    "wall_duration_s": time.perf_counter() - direct_started,
                    "endpoint": "checked_release_pose",
                    "release_position_m": np.asarray(release_position).tolist(),
                    "release_quaternion_wxyz": np.asarray(release_quaternion).tolist(),
                    "fallback": None if accepted else "checked_predrop_and_descent",
                }
                if accepted:
                    drop_plan_result["direct_release_trajectory"] = direct
                from isaaclab_pipeline.delivery_roll import select_continuous_delivery_roll
                from isaaclab_pipeline.piper_camera_kinematics import camera_link_points
                from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples

                def delivery_handoff_clear(joints):
                    points = camera_link_points(joints)
                    return not scene2_camera_egress_required(
                        points[-1], scene2_robot_links_clear_of_slope_camera(points),
                        next_frame_captured=False,
                        minimum_tcp_z_m=self.minimum_continuous_hold_tcp_z,
                    )

                roll, roll_report = select_continuous_delivery_roll(
                    self.planner, joint_names, trajectory, drop_plan_result,
                    release_position, self.args.interpolated_joint_speed, target_name,
                    goal_clear=delivery_handoff_clear,
                    collision_positions=(lambda q: source_cubic_collision_samples(q,
                        interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip')))
                        if self.args.dynamics_timing else None,
                    maximum_efficiency=MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY)
                drop_plan_result["direct_release_diagnostics"]["roll_selection"] = roll_report
                if roll is not None:
                    roll_efficiency = self.planner.trajectory_tcp_path_efficiency(roll["direct"])
                    roll_report["selected"] = bool(
                        roll_efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY)
                    if roll_efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY:
                        goal = np.asarray(roll["direct"].selected_goal)
                        drop_plan_result["release_trajectory"] = PlannedTrajectory(
                            True, "RELEASE_AT_TRANSPORT_ENDPOINT", joint_names,
                            positions=goal[None].copy(), velocities=np.zeros((1, len(joint_names))),
                            selected_goal=goal.copy(), interpolation_dt=roll["direct"].interpolation_dt)
                        drop_plan_result["trajectory"] = roll["direct"]
                        drop_plan_result["direct_release_trajectory"] = roll["direct"]
                        drop_plan_result["retreat_trajectory"] = None
                        drop_plan_result["release_segment"] = {
                            'success': True, 'acceptable': True, 'distance_m': 0.,
                            'release_position': np.asarray(release_position).tolist(),
                            'status': 'RELEASE_AT_TRANSPORT_ENDPOINT',
                            'support_contact_exemption': False}
                        drop_plan_result["selected_option"] = {
                            **drop_plan_result["selected_option"],
                            **roll['option'],
                            "predrop_position": np.asarray(release_position).tolist(),
                            "release_goal_policy": "direct_checked_transport_endpoint",
                        }
                        drop_plan_result["direct_release_diagnostics"].update(
                            accepted=True, status=roll["direct"].status,
                            tcp_path_efficiency=roll_efficiency, fallback=None,
                            release_quaternion_wxyz=list(roll["quaternion"]))
            if self.args.dynamics_timing and drop_plan_is_trackable(drop_plan_result):
                optimized_curve = self._check_loaded_dynamics_geometry(trajectory, drop_plan_result)
                if not optimized_curve['passed']:
                    raw_curve = self._check_loaded_dynamics_geometry(trajectory, checked_raw_drop)
                    if raw_curve['passed']:
                        drop_plan_result = checked_raw_drop
                        drop_plan_result['direct_release_diagnostics'] = {
                            'accepted': False, 'fallback': 'checked_complete_source_curve',
                            'rejected_direct_curve': optimized_curve}
                        optimized_curve = raw_curve
                    else:
                        trajectory = PlannedTrajectory(
                            False, 'NO_CHECKED_DYNAMICS_DELIVERY', tuple(joint_names))
                drop_plan_result['complete_curve_check'] = optimized_curve
            drop_planning_duration = time.perf_counter() - drop_started
        def preparation_result():
            return {
                'success': bool(trajectory.success), 'attached': bool(trajectory.success),
                'lift_position': lift_position, 'trajectory': trajectory, 'status': trajectory.status,
                'attach_duration_s': attach_duration,
                'attach_profile': attach_profile,
                'contact_escape_check': getattr(self.planner, 'last_contact_escape_report', None),
                'extraction_quaternion_wxyz': np.asarray(lift_quaternion).tolist(),
                'extraction_attempts': extraction_attempts, 'lift_endpoint_screen': lift_endpoint_screen,
                'analytic_ik_duration_s': analytic_duration,
                'ik_solver': ('curobo_numeric_fallback' if numeric_fallback else
                              'piper_ikfast' if self.planner.robot_family == 'piper' else 'ur10_closed_form'),
                'planning_duration_s': planning_duration, 'drop_planning_duration_s': drop_planning_duration,
                'drop_plan_status': drop_plan_result.get('status') if drop_plan_result else 'NOT_REQUESTED',
                'drop_plan_trackable': bool(drop_plan_is_trackable(drop_plan_result)),
                'drop_plan_attempts': drop_plan_result.get('attempts', []) if drop_plan_result else [],
                'drop_plan_result': drop_plan_result, 'cached_loaded_route_validation': cached_validation,
                'wall_duration_s': time.perf_counter()-started,
            }

        def publish_initial_route(route):
            initial = preparation_result()
            initial.update(trajectory=route['lift'], lift_position=route['lift_position'],
                           contact_escape_check=route['initial_curve_check'])
            initial['drop_plan_result'] = {**drop_plan_result,
                'optimized_loaded_chain': route['chain'], 'direct_release_trajectory': route['delivery'],
                'loaded_chain_alternatives': [], 'extraction_route_comparison': route['report']}
            # Refinement continues to mutate its own route records and buffers.
            initial_preparation_callback(copy.deepcopy(initial))

        if (piper_analytic_only and trajectory.success and drop_plan_is_trackable(drop_plan_result)
                and self.args.piper_control_mode == 'acceleration'):
            from isaaclab_pipeline.extraction_routes import optimize_loaded_extraction
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples

            original_delivery = drop_plan_result.get('direct_release_trajectory')
            if original_delivery is None:
                original_delivery = self._concatenate_trajectories(
                    'CHECKED_PREDROP_AND_RELEASE', drop_plan_result['trajectory'],
                    drop_plan_result['release_trajectory'])
            if original_delivery.success:
                optimized = optimize_loaded_extraction(
                    self.planner, trajectory, original_delivery, target_name,
                    disabled_obstacles, extraction_positions if optimize_route else [],
                    self._concatenate_trajectories,
                    ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.),
                    MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY,
                    minimum_lift_m=required_rigid_lift,
                    candidate_count=6 if optimize_route else 0,
                    blend_half_window=(24 if self.args.piper_loaded_route_hints else 5),
                    collision_positions=(lambda q: source_cubic_collision_samples(q,
                        interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip')))
                        if self.args.dynamics_timing else None,
                    defer_timing=bool(self.args.dynamics_timing and not optimize_route and not precommit_only),
                    interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'),
                    initial_route_callback=publish_initial_route if initial_preparation_callback is not None else None,
                    refinement_stop_requested=refinement_stop_requested,
                    timing_evaluator=(self.nominal_loaded_ranking_clock()
                        if self.args.dynamics_timing and optimize_route
                        and self.planner is self.lookahead_planner else None),
                    delivery_goal_clear=(delivery_handoff_clear if optimize_route
                        and not precommit_only else None))
                trajectory, lift_position = optimized['lift'], optimized['lift_position']
                if optimized['changed']:
                    drop_plan_result['direct_release_trajectory'] = optimized['delivery']
                if optimized['report']['delivery_roll_refinement']['selected']:
                    from isaaclab_pipeline.delivery_roll import apply_composed_delivery_roll
                    apply_composed_delivery_roll(drop_plan_result, optimized)
                drop_plan_result['optimized_loaded_chain'] = optimized['chain']
                drop_plan_result['loaded_chain_alternatives'] = optimized['alternatives']
                drop_plan_result['extraction_route_comparison'] = optimized['report']
        if (piper_analytic_only and trajectory.success and drop_quaternion is not None
                and drop_options and not drop_plan_is_trackable(drop_plan_result)):
            trajectory = PlannedTrajectory(False, 'ATTACHED_NO_COMPLETE_DELIVERY', tuple(joint_names))
        if not trajectory.success:
            self.planner.detach_object()
            self.planner.set_obstacle_states(
                [(name, True) for name in dict.fromkeys(disabled_obstacles)]
                + [(target_name, True)]
            )
        return preparation_result()

    def preflight_scene2_complete_route(self, names, contact_joints, target_name,
                                       lift_position, quaternion, drop_options,
                                       normal):
        """Prove delivery before contact and retain that work for actual-start reuse."""
        started = time.perf_counter()
        checker = self.planner.motion_gen.world_collision
        flags = checker._cube_tensor_list[2][0].detach().cpu().numpy().copy()
        previous = [(name, bool(flags[i]))
                    for i, name in enumerate(checker._env_obbs_names[0]) if name]
        released = getattr(self.planner, 'release_departure_obstacle', None)
        original_box = None
        forecast = None
        try:
            self.planner.release_departure_obstacle = None
            contact_tcp, _ = self.planner.tcp_pose(names, contact_joints)
            from isaaclab_pipeline.extraction_routes import preflight_loaded_route
            from isaaclab_pipeline.piper_camera_kinematics import camera_link_points

            reference = getattr(self, 'preflight_release_reference', None)
            if (reference and tuple(names) == reference['joint_names']
                    and reference['obstacle'] in self.planner._collision_cuboids):
                from isaaclab_pipeline.lookahead import forecast_released_collision_box
                from isaaclab_pipeline.motion_profiles import joint_travel_time_hint
                from isaaclab_pipeline.scene2_conveyor import SCENE2_ROBOT_BASE_W
                original_box = copy.deepcopy(self.planner._collision_cuboids[reference['obstacle']])
                horizon = joint_travel_time_hint(reference['release_joints'], contact_joints,
                    ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.))
                world_center = SCENE2_ROBOT_ROTATION_W @ np.asarray(original_box['center']) + SCENE2_ROBOT_BASE_W
                parking_x = scene2_conveyor_parking_x(max(0, len(self.robot_released_parcels)-1))
                predicted_box, forecast = forecast_released_collision_box(original_box, horizon,
                    SCENE2_BELT_TOP_Z_M, SCENE2_ROBOT_ROTATION_W.T @ np.array(
                        [SCENE2_CONVEYOR_ADVANCE_SPEED_M_S, 0., 0.]),
                    max(0., parking_x-world_center[0]))
                self.planner.update_obstacle_poses([predicted_box])

            def handoff_clear(joints):
                points = camera_link_points(joints)
                return not scene2_camera_egress_required(
                    points[-1], scene2_robot_links_clear_of_slope_camera(points),
                    next_frame_captured=False,
                    minimum_tcp_z_m=self.minimum_continuous_hold_tcp_z)

            alternatives = [lift_position, *(np.asarray(contact_tcp) + delta for _, delta in
                piper_short_lift_displacement_candidates(normal))]
            outward_z = max(0., float(np.asarray(normal)[2]))
            result = preflight_loaded_route(self.planner, names, contact_joints, target_name,
                alternatives, drop_options, self.lift_contact_obstacle_names(),
                self._concatenate_trajectories, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6,5.),
                MIN_PHYSICAL_LIFT_M + PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M*outward_z,
                maximum_efficiency=MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY,
                interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'),
                defer_timing=bool(self.args.dynamics_timing), goal_clear=handoff_clear,
                release_height_cache=getattr(self, 'scene2_predrop_cache', ()))
            ok = bool(result['success'] and drop_plan_is_trackable(result.get('drop_plan_result')))
            return {'ok': ok, 'status': result.get('status'), 'target': target_name,
                'lift_delta_m': (np.asarray(result.get('lift_position', lift_position))
                                 - contact_tcp).tolist(),
                'prepared_route': {'target': target_name, 'preparation': copy.deepcopy(result)}
                    if ok else None,
                'drop_status': result.get('drop_plan_status'),
                'nominal_contact_joint_names': list(names),
                'nominal_contact_joints_rad': np.asarray(contact_joints).tolist(),
                'nominal_contact_tcp_m': np.asarray(contact_tcp).tolist(),
                'lift_endpoint_screen': result.get('lift_endpoint_screen'),
                'extraction_attempts': result.get('extraction_attempts', []),
                'release_option_counts': {key: result.get(key) for key in (
                    'input_release_option_count', 'unique_release_position_count',
                    'expanded_release_option_count', 'fallback_release_option_count')},
                'joint_space_queries': result.get('joint_space_queries', 0),
                'released_collision_forecast': forecast,
                'wall_s': time.perf_counter() - started}
        finally:
            try:
                self.planner.detach_object()
            finally:
                if original_box is not None:
                    self.planner.update_obstacle_poses([original_box])
                self.planner.set_obstacle_states(previous)
                self.planner.release_departure_obstacle = released

    def refine_scene2_checked_route_hint(self, world, names, contact_joints, checked,
                                         refinement_stop_requested=None):
        """Improve a ready checked route during approach, never delay its adoption."""
        from isaaclab_pipeline.extraction_routes import (
            optimize_loaded_extraction, workspace_lift_displacements, planned_lift_gains,
            LIFT_CHECKPOINT_RESERVE_M)
        from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
        from isaaclab_pipeline.lookahead import forecast_released_collision_box
        from isaaclab_pipeline.scene2_conveyor import SCENE2_ROBOT_BASE_W

        started = time.perf_counter()
        planner = self.lookahead_planner
        target = checked['target']
        try:
            world = copy.deepcopy(world)
            forecast = checked.get('released_collision_forecast')
            previous = (getattr(self, 'next_pick_context', None) or {}).get('target')
            released_name = getattr(self, 'planner_world_collision_names', {}).get(previous)
            if forecast and released_name:
                for index, box in enumerate(world):
                    if box['name'] == released_name:
                        world_x = (SCENE2_ROBOT_ROTATION_W @ np.asarray(box['center']) + SCENE2_ROBOT_BASE_W)[0]
                        parking_x = scene2_conveyor_parking_x(max(0, len(self.robot_released_parcels)-1))
                        world[index], _ = forecast_released_collision_box(box, forecast['horizon_s'],
                            SCENE2_BELT_TOP_Z_M, SCENE2_ROBOT_ROTATION_W.T @ np.array(
                                [SCENE2_CONVEYOR_ADVANCE_SPEED_M_S, 0., 0.]), max(0., parking_x-world_x))
            planner.update_world(world)
            planner.release_departure_obstacle = None
            if not planner.attach_object(names, contact_joints, target):
                return {'ok': False, 'error': 'refinement_attach_failed'}
            preparation = copy.deepcopy(checked['prepared_route']['preparation'])
            drop = preparation['drop_plan_result']
            start, quaternion = planner.tcp_pose(names, contact_joints)
            minimum = MIN_PHYSICAL_LIFT_M + PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * max(
                0., -quat_wxyz_to_matrix(quaternion)[2, 0])
            supports = self.lift_contact_obstacle_names()
            planner.set_obstacle_states([(name, True) for name in supports]+[(target, False)])
            fit = getattr(self.args, 'piper_dynamics_interpolation', 'natural')
            route = optimize_loaded_extraction(planner, preparation['trajectory'],
                drop['direct_release_trajectory'], target, supports,
                [start+delta for delta in workspace_lift_displacements(
                    start, max(.12, minimum + LIFT_CHECKPOINT_RESERVE_M))],
                self._concatenate_trajectories, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6,5.),
                MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY, minimum_lift_m=minimum,
                candidate_count=6, blend_half_window=24,
                collision_positions=lambda q: source_cubic_collision_samples(q, interpolation=fit),
                refinement_stop_requested=refinement_stop_requested, interpolation=fit,
                timing_evaluator=self.nominal_loaded_ranking_clock() if self.args.dynamics_timing else None)
            proof = planner.check_source_joint_limits(names, route['chain'].positions, fit)
            gains = planned_lift_gains(planner, names, route['chain'].positions[0],
                                      route['chain'].positions[len(route['lift'].positions)-1])
            if min(gains) < minimum:
                return {'ok': False, 'error': 'refined_lift_checkpoint_below_required'}
            if proof['passed']:
                proof = planner.check_attached_transfer(names,
                    source_cubic_collision_samples(route['chain'].positions, interpolation=fit), target)
            if not proof['passed']:
                return {'ok': False, 'error': 'refined_complete_curve_rejected', 'proof': proof}
            drop.update(trajectory=route['delivery'], direct_release_trajectory=route['delivery'],
                optimized_loaded_chain=route['chain'], loaded_chain_alternatives=route['alternatives'],
                extraction_route_comparison=route['report'], complete_curve_check=proof)
            if route['report']['delivery_roll_refinement']['selected']:
                from isaaclab_pipeline.delivery_roll import apply_composed_delivery_roll
                apply_composed_delivery_roll(drop, route)
            preparation.update(trajectory=route['lift'], lift_position=route['lift_position'],
                contact_escape_check=proof, wall_duration_s=time.perf_counter()-started)
            return {**checked, 'hint_stage': 'refined',
                'lift_delta_m': (np.asarray(route['lift_position'])-start).tolist(),
                'prepared_route': {'target': target, 'preparation': preparation},
                'comparison': route['report'], 'wall_s': time.perf_counter()-started}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}',
                    'wall_s': time.perf_counter()-started}
        finally:
            planner.detach_object()

    def prepare_scene2_loaded_route_hint(self, world, names, contact_joints,
                                        target_name, target_box, normal, lift_delta,
                                        released_motion=None, initial_hint_callback=None,
                                        refinement_stop_requested=None):
        """Plan in the isolated lookahead model, never execute its virtual start."""
        started = time.perf_counter()
        snapshot = copy.copy(self)
        snapshot.planner = self.lookahead_planner
        try:
            snapshot.planner.release_departure_obstacle = None
            if released_motion:
                delta = (np.asarray(released_motion['velocity_m_s'])
                         * released_motion['horizon_s'])
                world = copy.deepcopy(world)
                for box in world:
                    if box['name'] in released_motion['obstacle_names']:
                        box['center'] = (np.asarray(box['center']) + delta).tolist()
            snapshot.planner.update_world(world)
            snapshot.joint_state = lambda: (tuple(names), np.asarray(contact_joints).copy())
            contact_tcp, quaternion = snapshot.planner.tcp_pose(names, contact_joints)
            lift_target = np.asarray(contact_tcp) + np.asarray(lift_delta)
            drop_quaternion = suction_tcp_orientations([0., 0., 1.])[0]
            contract = snapshot._scene2_early_drop_contract(
                target_name, target_box, contact_tcp, lift_target, drop_quaternion)
            drop = scene2_fixed_drop_option({'release_position': contact_tcp,
                                             'predrop_position': contact_tcp})
            alternatives = [np.asarray(contact_tcp) + delta for _, delta in
                piper_short_lift_displacement_candidates(normal, transport_direction=(
                    np.asarray(drop['release_position']) - contact_tcp))]
            def publish_initial(preparation):
                initial_hint_callback({'ok': True, 'target': target_name, 'hint_stage': 'initial',
                    'lift_delta_m': (np.asarray(preparation['lift_position'])-contact_tcp).tolist(),
                    'prepared_route': {'target': target_name, 'preparation': preparation},
                    'lift_status': preparation['status'], 'drop_status': preparation['drop_plan_status'],
                    'wall_s': time.perf_counter()-started})
            result = snapshot.prepare_scene2_attached_lift(
                names, contact_joints, target_name, lift_target, quaternion,
                snapshot.lift_contact_obstacle_names(), drop_quaternion,
                contract['options'], alternatives, optimize_route=True,
                initial_preparation_callback=publish_initial if initial_hint_callback is not None else None,
                refinement_stop_requested=refinement_stop_requested)
            comparison = (result.get('drop_plan_result') or {}).get('extraction_route_comparison')
            return {'ok': bool(result['success'] and comparison),
                    'target': target_name, 'hint_stage': 'refined',
                    'lift_delta_m': (np.asarray(result.get('lift_position', lift_target))
                                     - contact_tcp).tolist(),
                    'comparison': comparison, 'wall_s': time.perf_counter() - started,
                    'prepared_route': {'target': target_name, 'preparation': copy.deepcopy(result)}
                        if result['success'] and comparison else None,
                    'lift_status': result.get('status'), 'drop_status': result.get('drop_plan_status'),
                    'released_motion_prediction': released_motion,
                    'execution_source': 'measured_start_revalidation_or_hint_fallback'}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}',
                    'wall_s': time.perf_counter() - started}
        finally:
            snapshot.planner.detach_object()

    def release_egress_obstacle_names(self):
        """Temporarily remove only the support under a just-released parcel."""
        if ACTIVE_SCENE_NAME == "conveyor":
            return ["conveyor_section_a", "conveyor_section_b"]
        return ["drop_floor", "drop_back", "drop_front", "drop_left", "drop_right"]

    def lift_contact_obstacle_names(self):
        """Support geometry allowed to contact the payload at lift start."""
        if ACTIVE_SCENE_NAME != "conveyor":
            return []
        if self.planner.robot_family == "piper":
            # A neighboring parcel can be above the selected payload. It is
            # never a contact exemption: lifting through it ejects the stack.
            return ["feed_slope", "conveyor_section_a", "conveyor_section_b"]
        # Perception OBBs are deliberately conservative and often overlap in
        # a settled pile. Their temporary removal applies only while PhysX
        # resolves the real short escape with full mesh collision enabled.
        collision_names = getattr(self, "planner_world_collision_names", {})
        names = list(
            dict.fromkeys(
                [
                    *(box["name"] for box in ACTIVE_STATIC_WORLD_CUBOIDS()),
                    *sorted(set(collision_names.values())),
                ]
            )
        )
        return names

    def contact_approach_obstacle_names(self):
        """Keep neighboring parcels and the mount active before attachment."""
        if self.planner.robot_family == "piper":
            return []
        return self.lift_contact_obstacle_names()

    def transport_contact_obstacle_names(self):
        """No stack contact exemptions after Piper has extracted its payload."""
        if self.planner.robot_family == "piper":
            return []
        return self.lift_contact_obstacle_names()

    def _try_overhead_conveyor_corridor(
        self,
        joint_names,
        start_joint_positions,
        target_position,
        target_quaternion,
        direct_trajectory,
        direct_efficiency,
        force=False,
    ):
        """Replace a folding direct transport with a clearance-preserving route."""
        if (
            ACTIVE_SCENE_NAME != "conveyor"
            or (
                not force
                and
                direct_trajectory.success
                and direct_efficiency is not None
                and direct_efficiency
                <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
            )
        ):
            return direct_trajectory, direct_efficiency, None
        start_position, _ = self.planner.tcp_pose(joint_names, start_joint_positions)
        target_position = np.asarray(target_position, dtype=np.float64)
        clearance_base = max(
            float(start_position[2]),
            float(target_position[2]),
            self.transport_clearance_tcp_z,
        )
        routes = []
        for clearance_offset in (0.06, 0.12):
            clearance_z = clearance_base + clearance_offset
            # Do not combine the elevation change with the long cross-belt
            # translation. This keeps each IK query locally conditioned and
            # produces an inspectable lift, traverse, lower route.
            waypoints = (
                np.asarray(
                    [start_position[0], start_position[1], clearance_z],
                    dtype=np.float64,
                ),
                np.asarray(
                    [target_position[0], target_position[1], clearance_z],
                    dtype=np.float64,
                ),
                target_position,
            )
            legs = []
            current_joints = start_joint_positions
            for waypoint in waypoints:
                leg = self.planner.plan_pose_interpolated(
                    joint_names,
                    current_joints,
                    waypoint,
                    target_quaternion,
                    minimum_duration_s=0.75,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                )
                legs.append(leg)
                if not leg.success:
                    break
                current_joints = leg.selected_goal
            route = {
                "waypoints_m": [waypoint.tolist() for waypoint in waypoints],
                "leg_statuses": [leg.status for leg in legs],
            }
            if len(legs) != len(waypoints) or not all(leg.success for leg in legs):
                routes.append(route)
                continue
            corridor_trajectory = PlannedTrajectory(
                success=True,
                status="CORRIDOR_" + str(legs[-1].status),
                joint_names=direct_trajectory.joint_names,
                positions=np.vstack(
                    [
                        np.atleast_2d(legs[0].positions),
                        *[np.atleast_2d(leg.positions)[1:] for leg in legs[1:]],
                    ]
                ),
                velocities=np.vstack(
                    [
                        np.atleast_2d(legs[0].velocities),
                        *[np.atleast_2d(leg.velocities)[1:] for leg in legs[1:]],
                    ]
                ),
                selected_goal=legs[-1].selected_goal,
                ik_candidates=[
                    candidate
                    for leg in legs
                    for candidate in (leg.ik_candidates or [])
                ],
                interpolation_dt=legs[0].interpolation_dt,
            )
            corridor_efficiency = self.planner.trajectory_tcp_path_efficiency(
                corridor_trajectory
            )
            route["tcp_path_efficiency"] = corridor_efficiency
            route["selected"] = bool(
                force
                or not direct_trajectory.success
                or direct_efficiency is None
                or corridor_efficiency < direct_efficiency
            )
            routes.append(route)
            if route["selected"]:
                return corridor_trajectory, corridor_efficiency, route
        return direct_trajectory, direct_efficiency, {"routes": routes}

    def _refresh_rgbd_sensor(self, refresh_steps):
        if refresh_steps:
            self._step_many(refresh_steps, force_render_last=True)
        else:
            # IsaacLab render() flushes transforms without stepping PhysX.
            # Two render frames flush RTX latency at one physical timestamp.
            if self.camera.cfg.update_period != 0.0:
                raise ValueError("Render-only capture requires an every-step camera")
            for _ in range(2):
                self.sim.render()
            self.camera.update(0.0, force_recompute=True)

    def capture(self, cycle_dir, refresh_steps=4):
        wall_started = time.perf_counter()
        capture_start_frame = self.frame_count
        self._refresh_rgbd_sensor(refresh_steps)
        rgb = self.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3]
        depth = self.camera.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
        depth = np.squeeze(depth).astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        rgb = rgb.astype(np.uint8)
        rgb_path = cycle_dir / "rgb.png"
        depth_path = cycle_dir / "depth.npy"
        cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(depth_path, depth, allow_pickle=False)
        semantic_path = None
        semantic_labels_path = None
        semantic = self.camera.data.output.get("semantic_segmentation")
        if semantic is not None:
            semantic_array = np.squeeze(semantic[0].detach().cpu().numpy()).astype(np.int32)
            semantic_path = cycle_dir / "semantic_ground_truth.npy"
            np.save(semantic_path, semantic_array, allow_pickle=False)
            semantic_info = self.camera.data.info[0].get("semantic_segmentation") or {}
            semantic_labels_path = cycle_dir / "semantic_labels.json"
            write_json(semantic_labels_path, semantic_info.get("idToLabels", {}))

        intrinsic = self.camera.data.intrinsic_matrices[0].detach().cpu().numpy()
        camera_position = self.camera.data.pos_w[0].detach().cpu().numpy()
        camera_quaternion = self.camera.data.quat_w_ros[0].detach().cpu().numpy()
        robot_position = self.robot.data.root_pos_w[0].detach().cpu().numpy()
        robot_quaternion = self.robot.data.root_quat_w[0].detach().cpu().numpy()
        extrinsic = camera_to_robot_extrinsic(
            camera_position,
            camera_quaternion,
            robot_position,
            robot_quaternion,
        )
        params = {
            "fx": float(intrinsic[0, 0]),
            "fy": float(intrinsic[1, 1]),
            "cx": float(intrinsic[0, 2]),
            "cy": float(intrinsic[1, 2]),
            "depth_encoding": "metric",
            "depth_scale": 1.0,
            "simulation_camera_contract": d435_intrinsics_contract(intrinsic),
        }
        write_json(cycle_dir / "camera_params.json", params)
        write_json(cycle_dir / "camera_to_robot.json", extrinsic)
        result = {
            "rgb": rgb_path,
            "depth": depth_path,
            "semantic": semantic_path,
            "semantic_labels": semantic_labels_path,
            "params": params,
            "extrinsic": extrinsic,
            "camera_position_b": np.asarray(extrinsic["translation_m"]),
        }
        self.stage_timings.append(
            {
                "stage": "rgbd_capture",
                "category": "sensor_io",
                "wall_duration_s": time.perf_counter() - wall_started,
                "simulation_duration_s": refresh_steps * self.dt,
                "steps": refresh_steps,
                "actual_physics_steps": self.frame_count - capture_start_frame,
                "refresh_mode": "physics" if refresh_steps else "render_only",
                "ok": True,
            }
        )
        return result

    def _perception_request(self, cycle_index, cycle_dir, capture):
        _, perception_joint_positions = self.joint_state()
        _, perception_ee_position, perception_ee_quaternion = (
            self.surface_gripper_tip_pose()
        )
        perception_tcp_position = perception_ee_position + quat_wxyz_to_matrix(
            perception_ee_quaternion
        ) @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
        perception_robot_state = np.zeros(16, dtype=np.float32)
        perception_robot_state[: min(6, len(perception_joint_positions))] = np.asarray(
            perception_joint_positions[:6], dtype=np.float32
        )
        perception_robot_state[6:9] = perception_tcp_position
        filter_static_fixture_candidates = (
            ACTIVE_SCENE_NAME == "conveyor"
            or self.args.filter_static_fixture_candidates
        )
        static_exclusions = [
            box
            for box in ACTIVE_STATIC_WORLD_CUBOIDS()
            if box["name"]
            in STATIC_PERCEPTION_EXCLUSION_NAMES[ACTIVE_SCENE_NAME]
        ] if filter_static_fixture_candidates else []
        dynamic_exclusions = []
        if getattr(self, 'recovery_robot_mask_required', False):
            from isaaclab_pipeline.piper_camera_kinematics import robot_exclusion_boxes
            dynamic_exclusions.extend(robot_exclusion_boxes(perception_joint_positions))
        context = getattr(self, "next_pick_context", None)
        if (context and (context.get("lift_confirmed") or context.get('kinematic_capture_ready'))
                and float(self.gripper.state[0]) == 1.0):
            _, points = self._scene2_moving_links_clear_of_camera()
            for index, (a, b) in enumerate(zip(points[:-1], points[1:])):
                dynamic_exclusions.append({"name": f"robot_segment_{index}",
                    "center": ((a + b) * .5).tolist(), "dimensions": (np.abs(b - a) + .10).tolist(),
                    "quaternion_wxyz": [1., 0., 0., 0.]})
            corners = context.get("corners_ee")
            if corners is not None:
                corners = transform_points(pose_matrix(perception_ee_position, perception_ee_quaternion), corners)
                low, high = corners.min(axis=0), corners.max(axis=0)
                dynamic_exclusions.append({"name": "observed_held_payload",
                    "center": ((low + high) * .5).tolist(), "dimensions": (high - low + .05).tolist(),
                    "quaternion_wxyz": [1., 0., 0., 0.]})
        model_foreground_source = self.args.perception_foreground_mode
        if model_foreground_source == "auto":
            model_foreground_source = (
                "geometry" if ACTIVE_SCENE_NAME == "conveyor" else "sam3"
            )
        return {
            "id": f"cycle_{cycle_index:04d}",
            "rgb": str(capture["rgb"]),
            "depth_npy": str(capture["depth"]),
            "camera_params": capture["params"],
            "camera_to_robot": capture["extrinsic"],
            "robot_state": perception_robot_state.tolist(),
            "depth_corruption": {
                "noise_std_mm": self.args.benchmark_depth_noise_mm,
                "hole_rate": self.args.benchmark_depth_hole_rate,
                "edge_erosion_px": self.args.benchmark_depth_edge_erosion_px,
                "local_dropout_regions": self.args.benchmark_depth_local_dropout_regions,
                "local_dropout_radius_px": self.args.benchmark_depth_local_dropout_radius_px,
                "seed": self.args.seed + cycle_index,
            },
            "calibration_shift": {
                "translation_mm": self.args.benchmark_calibration_translation_mm,
                "rotation_deg": self.args.benchmark_calibration_rotation_deg,
                "seed": self.args.seed + cycle_index,
            },
            "out_dir": str(cycle_dir),
            # "object" recovers texture-poor mailing bags; the robot-frame
            # workspace crop removes the support plane and parked tool.
            "sam_prompts": ["package", "box", "parcel", "object"],
            "model_foreground_source": model_foreground_source,
            "sampling_mode": self.args.perception_sampling_mode,
            "fps_candidate_count": self.args.perception_fps_candidate_count,
            "workspace_bounds_robot_m": {
                "min": (
                    SCENE2_PERCEPTION_MIN_B.tolist()
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else PICKUP_MIN_B.tolist()
                ),
                "max": (
                    SCENE2_PERCEPTION_MAX_B.tolist()
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else PICKUP_MAX_B.tolist()
                ),
            },
            "static_exclusion_boxes_robot_m": static_exclusions,
            "dynamic_exclusion_boxes_robot_m": dynamic_exclusions,
            "static_exclusion_margin_m": 0.003 if static_exclusions else 0.0,
            "exclude_static_depth_points": False,
            # The planner consumes NPZ/OBB outputs, not the matplotlib 3D
            # preview. Generate that artifact on the worker's background
            # thread while the current pick is already executing.
            "defer_3d_preview": True,
            "seed": self.args.seed + cycle_index,
            "timeout": 90.0,
        }

    def start_perception(self, cycle_index, cycle_dir, capture):
        request = self._perception_request(cycle_index, cycle_dir, capture)
        self.perception.submit(request)
        return request

    def finish_perception(
        self, request, cycle_dir, capture, response_future=None, submitted_at=None
    ):
        wall_started = time.perf_counter()
        receive_future = response_future
        if receive_future is None:
            receive_future = self.io_executor.submit(self.perception.receive, request)
        wait_steps = 0
        if not receive_future.done():
            joint_position = self.robot.data.joint_pos[:, self.arm_joint_ids].clone()
            self.robot.set_joint_position_target(
                joint_position, joint_ids=self.arm_joint_ids
            )
            self.robot.set_joint_velocity_target(
                torch.zeros_like(joint_position), joint_ids=self.arm_joint_ids
            )
        while not receive_future.done():
            self.active_stage = "perception_wait"
            self._step(render=True)
            wait_steps += 1
        response = receive_future.result()
        receive_wall_duration = time.perf_counter() - wall_started
        self.stage_timings.append(
            {
                "stage": "perception_receive",
                "category": "worker_wait_with_render",
                "wall_duration_s": receive_wall_duration,
                "simulation_duration_s": wait_steps * self.dt,
                "steps": wait_steps,
                "ok": bool(response.get("ok")),
                "receive_started_at_submission": response_future is not None,
                "request_to_consume_wall_s": (
                    max(0.0, time.time() - submitted_at)
                    if submitted_at is not None
                    else receive_wall_duration
                ),
            }
        )
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "perception failed"))
        input_dir = Path(request['out_dir'])
        if input_dir.resolve() != Path(cycle_dir).resolve():
            from isaaclab_pipeline.lookahead import publish_refreshed_frame
            publish_refreshed_frame(input_dir, cycle_dir)
        predictions_path = response.get("robot_predictions")
        if not predictions_path:
            raise RuntimeError("perception did not return robot-frame predictions")
        with np.load(predictions_path, allow_pickle=False) as data:
            predictions = data["predictions"].astype(np.float32)
        quality_path = response.get("normal_quality")
        if quality_path:
            with np.load(quality_path, allow_pickle=False) as data:
                self.prediction_normal_metrics = {
                    name: data[name].astype(np.float32)
                    for name in ("quality", "curvature", "residual_mm", "planarity")
                }
            if any(
                values.shape != (len(predictions),)
                for values in self.prediction_normal_metrics.values()
            ):
                raise RuntimeError("normal-quality output does not match predictions")
        else:
            self.prediction_normal_metrics = None
        perceived_obbs_path = response.get("perceived_obbs")
        if not perceived_obbs_path:
            raise RuntimeError("perception did not return RGB-D instance OBBs")
        perceived_payload = json.loads(
            Path(perceived_obbs_path).read_text(encoding="utf-8")
        )
        if perceived_payload.get("uses_simulator_ground_truth") is not False:
            raise RuntimeError("deployment OBBs must explicitly exclude simulator GT")
        self.perceived_boxes = perceived_payload.get("boxes", [])
        if not self.perceived_boxes and ACTIVE_SCENE_NAME != "conveyor":
            raise RuntimeError("perception returned no RGB-D instance OBBs")
        if capture["semantic"]:
            self.diagnostic_futures.append(self.diagnostic_executor.submit(
                self._score_segmentation_iou,
                cycle_dir, capture["semantic"], capture["semantic_labels"]))
        return predictions, response

    def perceive(self, cycle_index, cycle_dir, capture):
        request = self.start_perception(cycle_index, cycle_dir, capture)
        return self.finish_perception(request, cycle_dir, capture)

    def write_suction_diagnostics(
        self, cycle_dir, candidates, selected=None, target=None, result=None
    ):
        camera_path = cycle_dir / "suction_predictions_camera.npz"
        if not camera_path.is_file():
            return
        with np.load(camera_path, allow_pickle=False) as data:
            predictions_camera = data["predictions"].astype(np.float32)
        params = json.loads(
            (cycle_dir / "camera_params.json").read_text(encoding="utf-8")
        )
        self.diagnostic_futures.append(self.diagnostic_executor.submit(
            write_execution_overlay,
            cycle_dir / "suction_execution_overlay.png",
            cycle_dir / "rgb.png",
            predictions_camera,
            params,
            [candidate.source_index for candidate in candidates],
            selected_index=(selected.source_index if selected is not None else None),
            target=target,
            result=result,
        ))

    def _score_segmentation_iou(self, cycle_dir, semantic_path, labels_path):
        foreground = cv2.imread(str(cycle_dir / "foreground_mask.png"), cv2.IMREAD_GRAYSCALE)
        if foreground is None:
            return
        semantic = np.load(semantic_path, allow_pickle=False)
        labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        parcel_ids = [
            int(label_id)
            for label_id, label in labels.items()
            if "parcel" in json.dumps(label).lower()
        ]
        if parcel_ids:
            gt = np.isin(semantic, parcel_ids)
            gt_source = "idToLabels:class=parcel"
        else:
            # Semantic IDs are only a diagnostic signal. If Replicator omits
            # its mapping, exclude the dominant unlabeled/background ID.
            ids, counts = np.unique(semantic, return_counts=True)
            background_id = int(ids[int(np.argmax(counts))])
            gt = semantic != background_id
            gt_source = f"non_background_id:{background_id}"
        prediction = foreground > 0
        effective = cv2.imread(
            str(cycle_dir / "workspace_mask.png"), cv2.IMREAD_GRAYSCALE
        )
        if gt.shape != prediction.shape:
            return
        effective_prediction = effective > 0 if effective is not None else prediction

        def metrics(value):
            intersection = np.logical_and(gt, value).sum()
            union = np.logical_or(gt, value).sum()
            return {
                "iou": float(intersection / union) if union else 1.0,
                "precision": float(intersection / value.sum()) if value.any() else 0.0,
                "recall": float(intersection / gt.sum()) if gt.any() else 1.0,
                "foreground_pixels": int(value.sum()),
            }

        raw_metrics = metrics(prediction)
        effective_metrics = metrics(effective_prediction)
        write_json(
            cycle_dir / "segmentation_metrics.json",
            {
                "sam3_gt_iou": raw_metrics["iou"],
                "effective_gt_iou": effective_metrics["iou"],
                "gt_source": gt_source,
                "gt_foreground_pixels": int(gt.sum()),
                "sam_foreground_pixels": int(prediction.sum()),
                "effective_foreground_pixels": int(effective_prediction.sum()),
                "sam3": raw_metrics,
                "effective_workspace": effective_metrics,
            },
        )

    def validate_transit_extraction(self, transit, candidate, quaternion, boxes):
        """Check the chosen branch through contact and lift before approaching."""
        actual_target, _ = associate_candidate_to_obb(
            candidate, boxes, max_surface_distance_m=.060)
        collision_name = self.planner_world_collision_names.get(actual_target)
        if collision_name is None:
            return {"success": False, "status": "UNASSOCIATED_TRANSIT_TARGET"}
        contact_obstacles = tuple(dict.fromkeys(
            (collision_name, *self.contact_approach_obstacle_names())))
        self.planner.set_obstacle_states([(name, False) for name in contact_obstacles])
        try:
            contact = self.planner.plan_cartesian_line_interpolated(
                transit.joint_names, transit.selected_goal,
                np.asarray(candidate.contact_m) + np.asarray(candidate.normal) * SCENE2_RGBD_CONTACT_CLEARANCE_M,
                quaternion, minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                maximum_joint_speed_rad_s=min(.65, self.args.interpolated_joint_speed),
                sample_spacing_m=.005)
        finally:
            self.planner.set_obstacle_states([(name, True) for name in contact_obstacles])
        if not contact.success:
            return {"success": False, "status": contact.status, "stage": "contact"}
        lift_obstacles = tuple(dict.fromkeys((collision_name, *self.lift_contact_obstacle_names())))
        self.planner.set_obstacle_states([(name, False) for name in lift_obstacles])
        try:
            drop = scene2_fixed_drop_option({'release_position': candidate.tcp_contact_m,
                                            'predrop_position': candidate.tcp_contact_m})
            lift_candidates = piper_short_lift_displacement_candidates(
                    candidate.normal, transport_direction=(
                        np.asarray(drop['release_position']) - candidate.tcp_contact_m))
            endpoint_mask = None
            endpoint_screen = getattr(self.planner, 'cartesian_line_endpoint_mask', None)
            for index, (mode, delta) in enumerate(lift_candidates):
                if (index == 1 and getattr(self.planner, 'robot_family', None) == 'piper'
                        and callable(endpoint_screen)):
                    endpoint_mask = endpoint_screen(contact.joint_names, contact.selected_goal,
                        [np.asarray(candidate.tcp_contact_m) + item[1] for item in lift_candidates[1:]],
                        quaternion)
                if index > 0 and endpoint_mask is not None and not endpoint_mask[index-1]:
                    continue
                lift = self.planner.plan_cartesian_line_interpolated(
                    contact.joint_names, contact.selected_goal,
                    np.asarray(candidate.tcp_contact_m) + delta, quaternion,
                    minimum_duration_s=self.args.lift_min_duration,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                    sample_spacing_m=.005)
                if lift.success and np.max(np.abs(lift.positions[-1] - lift.positions[0])) <= PIPER_MAX_SHORT_LIFT_ENDPOINT_DELTA_RAD:
                    return {"success": True, "status": lift.status, "lift_mode": mode}
            return {"success": False, "status": "NO_CONTINUOUS_SHORT_LIFT", "stage": "lift"}
        finally:
            self.planner.set_obstacle_states([(name, True) for name in lift_obstacles])

    def select_plan(
        self,
        candidates,
        boxes,
        joint_names,
        joint_positions,
        preferred_candidate_source_index=None,
        preferred_roll_index=None,
    ):
        attempts = []
        planning_started = time.perf_counter()
        planning_budget_recorded = False
        label_collection = bool(self.args.execution_label_collection)
        piper_analytic_only = bool(
            self.planner.robot_family == "piper"
            and self.args.suction_ik_solver == "analytic"
        )
        label_candidate_limit = int(self.args.execution_label_candidates)
        evaluated_label_candidates = set()
        best_validated_plan = None
        profile_timings = {}
        profile_counts = {
            "input_candidates": len(candidates),
            "visible_boxes": len(boxes),
        }

        def add_profile_time(name, started):
            profile_timings[name] = profile_timings.get(name, 0.0) + (
                time.perf_counter() - started
            )

        def increment_profile_count(name, amount=1):
            profile_counts[name] = profile_counts.get(name, 0) + int(amount)

        def profile_call(name, function, *args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                add_profile_time(name, started)
                increment_profile_count(f"{name}_calls")

        def plan_piper_short_lift(
            start_joint_names,
            start_joint_positions,
            contact_position,
            normal,
            quaternion,
            cartesian_profile_name,
            displacement_candidates=None,
        ):
            """Require a continuous analytic line while clearing the stack."""
            last_plan = PlannedTrajectory(
                False,
                "PIPER_IKFAST_NO_REACHABLE_LIFT_HEIGHT",
                tuple(start_joint_names),
            )
            contact_position = np.asarray(contact_position, dtype=np.float64)
            drop = scene2_fixed_drop_option({'release_position': contact_position,
                                            'predrop_position': contact_position})
            candidates_to_check = (
                piper_short_lift_displacement_candidates(
                    normal, transport_direction=(
                        np.asarray(drop['release_position']) - contact_position))
                if displacement_candidates is None
                else displacement_candidates
            )
            endpoint_mask = None
            endpoint_screen = getattr(self.planner, 'cartesian_line_endpoint_mask', None)
            for index, (path_mode, delta) in enumerate(candidates_to_check):
                if (index == 1 and getattr(self.planner, 'robot_family', None) == 'piper'
                        and callable(endpoint_screen)):
                    endpoint_mask = profile_call('short_lift_endpoint_screen', endpoint_screen,
                        start_joint_names, start_joint_positions,
                        [contact_position + item[1] for item in candidates_to_check[1:]], quaternion)
                    increment_profile_count('short_lift_unreachable_endpoints',
                                            sum(not value for value in endpoint_mask))
                if index > 0 and endpoint_mask is not None and not endpoint_mask[index-1]:
                    last_plan = PlannedTrajectory(False, 'CARTESIAN_LINE:ANALYTIC_CARTESIAN_IK_FAIL',
                                                  self.planner.joint_names)
                    continue
                position = contact_position + delta
                last_plan = profile_call(
                    cartesian_profile_name,
                    self.planner.plan_cartesian_line_interpolated,
                    start_joint_names,
                    start_joint_positions,
                    position,
                    quaternion,
                    minimum_duration_s=self.args.lift_min_duration,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                    sample_spacing_m=0.005,
                )
                if last_plan.success:
                    positions = np.asarray(last_plan.positions, dtype=np.float64)
                    endpoint_delta = float(
                        np.max(np.abs(positions[-1] - positions[0]))
                    )
                    if endpoint_delta > PIPER_MAX_SHORT_LIFT_ENDPOINT_DELTA_RAD:
                        last_plan = PlannedTrajectory(
                            False,
                            "PIPER_IKFAST_SHORT_LIFT_BRANCH_DISCONTINUITY",
                            tuple(start_joint_names),
                        )
                        continue
                    return (
                        last_plan,
                        float(np.linalg.norm(delta)),
                        position,
                        delta,
                        path_mode,
                    )

            # A clear endpoint does not imply a clear extraction: joint-space
            # interpolation can bow into the adjacent stack before rising.
            return last_plan, None, None, None, None

        def set_obstacles(names, enabled):
            unique_names = tuple(dict.fromkeys(str(name) for name in names))
            if not unique_names:
                return 0
            increment_profile_count("obstacle_state_update_items", len(unique_names))
            return profile_call(
                "obstacle_state_updates",
                self.planner.set_obstacle_states,
                [(name, enabled) for name in unique_names],
            )

        def set_obstacle(name, enabled):
            return set_obstacles((name,), enabled)

        def finish_profile(
            candidate=None,
            target_name=None,
            quaternion=None,
            trajectory=None,
            contact_trajectory=None,
        ):
            total_wall = time.perf_counter() - planning_started
            attributed = sum(profile_timings.values())
            profile_timings["unattributed_python_and_control"] = max(
                0.0, total_wall - attributed
            )
            profile_timings["total"] = total_wall
            profile_counts["attempt_records"] = len(attempts)
            attempts.append(
                {
                    "reason": "suction_planning_profile",
                    "schema_version": 1,
                    "timing_seconds": dict(profile_timings),
                    "counts": dict(profile_counts),
                    "selected_candidate": (
                        int(candidate.source_index) if candidate is not None else None
                    ),
                    "selected_target": target_name,
                }
            )
            return (
                candidate,
                target_name,
                quaternion,
                trajectory,
                contact_trajectory,
                attempts,
            )

        def planning_budget_exhausted():
            if label_collection:
                return False
            return bool(
                ACTIVE_SCENE_NAME == "conveyor"
                and time.perf_counter() - planning_started
                >= self.args.suction_plan_total_timeout
            )

        def record_planning_budget():
            nonlocal planning_budget_recorded
            if planning_budget_recorded:
                return
            planning_budget_recorded = True
            attempts.append(
                {
                    "reason": "suction_planning_budget_exhausted",
                    "budget_s": self.args.suction_plan_total_timeout,
                    "elapsed_s": time.perf_counter() - planning_started,
                }
            )

        scene_snapshot_started = time.perf_counter()
        actual_boxes = self.parcel_boxes() if ACTIVE_SCENE_NAME == "conveyor" else []
        target_actual_boxes = [
            box
            for box in actual_boxes
            if box["name"] not in self.robot_released_parcels
        ]
        visible_boxes_by_name = {box["name"]: box for box in boxes}
        boxes_by_name = {
            box["name"]: box for box in (*boxes, *actual_boxes)
        }
        collision_names = (
            dict(getattr(self, "planner_world_collision_names", {}))
            if ACTIVE_SCENE_NAME == "conveyor"
            else {}
        )
        if ACTIVE_SCENE_NAME == "conveyor" and set(collision_names) != {
            box["name"] for box in actual_boxes
        }:
            # Defensive fallback for an invocation before the first planner
            # world install. Normal execution always takes the snapshot path.
            collision_names = self.scene2_collision_name_map(actual_boxes)
        if ACTIVE_SCENE_NAME == "conveyor":
            # The contact point is the more reliable cue in a two-high slope
            # pile: a partial visible OBB center can belong to an adjacent
            # parcel. Use the matched live payload dimensions for transport
            # and placement checks while retaining its planner-world name.
            for actual in actual_boxes:
                collision_name = collision_names[actual["name"]]
                boxes_by_name[collision_name] = {
                    **actual,
                    "name": collision_name,
                }
        add_profile_time("scene_state_snapshot", scene_snapshot_started)
        profile_counts["live_actual_boxes"] = len(actual_boxes)
        profile_counts["eligible_actual_boxes"] = len(target_actual_boxes)

        def associate(candidate):
            target_name, surface_distance = associate_candidate_to_obb(
                candidate,
                boxes,
                max_surface_distance_m=(
                    SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else 0.020
                ),
            )
            actual_target = None
            actual_distance = None
            if ACTIVE_SCENE_NAME == "conveyor":
                actual_target, actual_distance = associate_candidate_to_obb(
                    candidate,
                    target_actual_boxes,
                    max_surface_distance_m=(0.070 if not boxes else 0.060),
                )
                if actual_target is not None:
                    return collision_names[actual_target], actual_distance
                # Isaac parcel poses are used only for execution association
                # and collision sync. A SAM mask over an already delivered,
                # moving conveyor parcel must never become the next target.
                return None, actual_distance
            if target_name is not None:
                return target_name, surface_distance
            return None, surface_distance

        if ACTIVE_SCENE_NAME == "conveyor":
            # Prioritize the highest visible parcel, then fall back through
            # lower visible parcels only when its bounded candidate set is
            # infeasible. Instance OBBs are fitted from this RGB-D frame, so
            # this order uses neither simulator pose nor a single noisy point.
            ranking_candidates = candidates
            if (piper_analytic_only and not label_collection
                    and preferred_candidate_source_index is not None
                    and preferred_roll_index is not None):
                # The later commitment filter admits this point only. Do not
                # repeat endpoint IK/ranking for points that cannot be used.
                ranking_candidates = [candidate for candidate in candidates
                    if int(candidate.source_index) == int(preferred_candidate_source_index)]
                profile_counts['committed_screening_candidates'] = len(ranking_candidates)
            if self.planner.robot_family == "piper" and not label_collection:
                from isaaclab_pipeline.candidate_reachability import reachable_candidate_ids

                reachable_ids = profile_call(
                    "analytic_endpoint_screening", reachable_candidate_ids,
                    ranking_candidates, joint_positions,
                )
                ranking_candidates = [candidate for candidate in ranking_candidates
                                      if candidate.source_index in reachable_ids
                                      and candidate.normal_quality >= 0.65]
                attempts.append({
                    "reason": "analytic_screen_before_score_truncation",
                    "input_candidates": len(candidates),
                    "endpoint_reachable_candidates": len(ranking_candidates),
                    "path_and_collision_checks_required": True,
                })
            candidate_ranking = profile_call(
                "candidate_ranking",
                rank_scene2_candidates,
                ranking_candidates,
                boxes,
                target_actual_boxes,
                (
                    len(boxes)
                    if label_collection or self.planner.robot_family == "piper"
                    else SCENE2_PACKAGE_FALLBACK_LIMIT
                ),
                (
                    max(5, math.ceil(label_candidate_limit / max(len(boxes), 1)))
                    if label_collection
                    else (len(ranking_candidates) if self.planner.robot_family == "piper" else 5)
                ),
                retain_angled_fallback=self.planner.robot_family == "piper",
            )
            ordered_candidates = candidate_ranking["ordered_candidates"]
            required_target_by_candidate = candidate_ranking[
                "required_target_by_candidate"
            ]
            target_plan_order = candidate_ranking["target_plan_order"]
            if boxes:
                attempts.append(
                    {
                        "selection_policy": "highest_visible_rgbd_package_then_fallback",
                        "target_plan_order": target_plan_order,
                        "planning_candidate_limit": (
                            label_candidate_limit if label_collection else 5
                        ),
                        "execution_label_collection": label_collection,
                        "planning_candidate_count": len(ordered_candidates),
                        "visible_package_count": candidate_ranking[
                            "visible_package_count"
                        ],
                        "ignored_no_candidate_targets": candidate_ranking[
                            "ignored_no_candidate_targets"
                        ],
                        "package_fallback_limit": (
                            len(boxes)
                            if label_collection or self.planner.robot_family == "piper"
                            else SCENE2_PACKAGE_FALLBACK_LIMIT
                        ),
                        "planning_budget_s": self.args.suction_plan_total_timeout,
                    }
                )
                if not ordered_candidates:
                    attempts.append(
                        {
                            "selection_policy": "highest_visible_rgbd_package_then_fallback",
                            "reason": "no_visible_package_has_suction_candidate",
                        }
                    )
                    return finish_profile()
            else:
                attempts.append(
                    {
                        "selection_policy": "highest_visible_rgbd_package_then_fallback",
                        "reason": "no_separable_rgbd_package_instances",
                    }
                )
                return finish_profile()
        else:
            ordered_candidates = candidates
            target_plan_order = []
        if (
            ACTIVE_SCENE_NAME == "conveyor"
            and preferred_candidate_source_index is not None
        ):
            # Commit the package, not a preliminary wrist roll. Full contact
            # and loaded-path validation finishes before the close approach.
            committed_target = required_target_by_candidate.get(preferred_candidate_source_index)
            if committed_target is None:
                preferred = next((item for item in candidates
                    if int(item.source_index) == int(preferred_candidate_source_index)), None)
                if preferred is not None:
                    committed_target, _ = associate_candidate_to_obb(
                        preferred, boxes,
                        max_surface_distance_m=SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M)
            ordered_candidates = [item for item in ordered_candidates
                if committed_target is not None
                and required_target_by_candidate.get(item.source_index) == committed_target]
            if preferred_roll_index is not None:
                ordered_candidates = [item for item in ordered_candidates
                    if int(item.source_index) == int(preferred_candidate_source_index)]
            ordered_candidates = sorted(
                ordered_candidates,
                key=lambda item: (
                    int(item.source_index)
                    != int(preferred_candidate_source_index),
                ),
            )
            attempts.append(
                {
                    "selection_policy": "committed_package_before_final_approach",
                    "committed_point_and_roll": preferred_roll_index is not None,
                    "committed_target": committed_target,
                    "preferred_candidate_source_index": int(
                        preferred_candidate_source_index
                    ),
                    "preferred_roll_index": (
                        int(preferred_roll_index)
                        if preferred_roll_index is not None
                        else None
                    ),
                }
            )
        rule_transport_boxes = [
            visible_boxes_by_name[item["target"]]
            for item in target_plan_order
            if item["target"] in visible_boxes_by_name
        ]
        profile_counts["ordered_candidates"] = len(ordered_candidates)
        short_lift_validation_count = 0
        short_lift_validation_limit = label_candidate_limit if label_collection else 6
        transport_preflight_count = 0
        transport_preflight_limit = (
            max(12, label_candidate_limit) if label_collection else 12
        )
        dls_raycast_fallback = None
        transport_unverified_fallback = None
        deferred_quality_plan = None
        active_package_target = None
        active_package_planning_started = planning_started
        package_budget_recorded = set()
        package_reachability_cache = {}
        package_admitted_candidates = {}
        from isaaclab_pipeline.candidate_reachability import group_by_execution_target

        execution_candidate_groups = group_by_execution_target(ordered_candidates, associate)
        package_planning_budget_s = min(
            3.0, float(self.args.suction_plan_total_timeout)
        )

        def package_planning_budget_exhausted():
            if label_collection:
                return False
            return bool(
                ACTIVE_SCENE_NAME == "conveyor"
                and time.perf_counter() - active_package_planning_started
                >= package_planning_budget_s
            )

        def record_package_planning_budget():
            if active_package_target in package_budget_recorded:
                return
            package_budget_recorded.add(active_package_target)
            attempts.append(
                {
                    "reason": "package_planning_budget_exhausted",
                    "target": active_package_target,
                    "budget_s": package_planning_budget_s,
                    "elapsed_s": (
                        time.perf_counter() - active_package_planning_started
                    ),
                }
            )

        for candidate in ordered_candidates:
            superseded = getattr(self, 'lookahead_search_superseded', None)
            if superseded is not None and superseded():
                attempts.append({'reason': 'superseded_by_fresh_rgbd', 'motion_authorized': False})
                return finish_profile()
            if (
                label_collection
                and len(evaluated_label_candidates) >= label_candidate_limit
                and best_validated_plan is not None
            ):
                selected_attempt = best_validated_plan[-1]
                selected_attempt["selected"] = True
                selected_attempt["selected_after_label_collection"] = True
                return finish_profile(*best_validated_plan[:-1])
            increment_profile_count("candidates_examined")
            evaluated_label_candidates.add(int(candidate.source_index))
            candidate_package_target = (
                required_target_by_candidate.get(candidate.source_index)
                if ACTIVE_SCENE_NAME == "conveyor"
                else None
            )
            if candidate_package_target != active_package_target:
                active_package_target = candidate_package_target
                active_package_planning_started = time.perf_counter()
            if package_planning_budget_exhausted():
                record_package_planning_budget()
                continue
            if planning_budget_exhausted():
                record_planning_budget()
                break
            if (
                ACTIVE_SCENE_NAME == "conveyor"
                and candidate.normal_quality < 0.65
            ):
                attempts.append(
                    {
                        "candidate": candidate.source_index,
                        "score": candidate.score,
                        "reason": "low_normal_quality",
                        "normal_quality": candidate.normal_quality,
                    }
                )
                continue
            target_name, surface_distance = profile_call(
                "candidate_association", associate, candidate
            )
            if target_name is None:
                attempts.append(
                    {
                        "candidate": candidate.source_index,
                        "reason": "no_target_association",
                        "surface_distance_m": surface_distance,
                    }
                )
                continue
            visible_target_name = None
            if ACTIVE_SCENE_NAME == "conveyor":
                visible_target_name, _ = profile_call(
                    "candidate_association",
                    associate_candidate_to_obb,
                    candidate,
                    boxes,
                    max_surface_distance_m=SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M,
                )
            if (
                ACTIVE_SCENE_NAME == "conveyor"
                and visible_target_name
                != required_target_by_candidate.get(candidate.source_index)
            ):
                attempts.append(
                    {
                        "candidate": candidate.source_index,
                        "target": target_name,
                        "visible_target": visible_target_name,
                        "required_target": required_target_by_candidate.get(
                            candidate.source_index
                        ),
                        "reason": "package_association_mismatch",
                        "surface_distance_m": surface_distance,
                    }
                )
                continue
            if self.failed_extractions.blocked(boxes_by_name[target_name]):
                attempts.append({"candidate": candidate.source_index, "target": target_name,
                                 "reason": "repeated_extraction_failure_same_geometry"})
                continue
            if not box_fits_xy_bounds(
                boxes_by_name[target_name],
                DROP_INTERIOR_MIN_B,
                DROP_INTERIOR_MAX_B,
            ):
                attempts.append(
                    {
                        "candidate": candidate.source_index,
                        "target": target_name,
                        "reason": "target_footprint_exceeds_drop_bin",
                        "surface_distance_m": surface_distance,
                    }
                )
                continue
            if ACTIVE_SCENE_NAME == "conveyor":
                reachability_key = target_name
                if reachability_key not in package_reachability_cache:
                    package_candidates = execution_candidate_groups[target_name]
                    package_reachability_cache[reachability_key] = {}
                    profile_counts["batch_ik_candidates_available"] = (
                        profile_counts.get("batch_ik_candidates_available", 0)
                        + len(package_candidates)
                    )
                    package_pair_goals = [
                        (
                            item,
                            roll_index,
                            quaternion,
                            np.asarray(item.contact_m, dtype=np.float64)
                            + np.asarray(item.normal, dtype=np.float64)
                            * SCENE2_RGBD_CONTACT_CLEARANCE_M,
                        )
                        for item in package_candidates
                        for roll_index, quaternion in enumerate(
                            item.orientations_wxyz
                        )
                    ]
                    profile_counts["package_batch_pair_ik_poses"] = (
                        profile_counts.get("package_batch_pair_ik_poses", 0)
                        + len(package_pair_goals)
                    )
                    pair_prefilter_obstacles = (
                        target_name,
                        *self.contact_approach_obstacle_names(),
                    )
                    set_obstacles(pair_prefilter_obstacles, False)
                    try:
                        pair_ik_solver = (
                            self.planner.analytic_batch_continuous_goal_pairs
                            if ARGS.suction_ik_solver == "analytic"
                            else self.planner.batch_continuous_goal_pairs
                        )
                        package_pair_records = profile_call(
                            "package_batch_pair_ik",
                            pair_ik_solver,
                            joint_names,
                            joint_positions,
                            [item.pregrasp_m for item, _, _, _ in package_pair_goals],
                            [quaternion for _, _, quaternion, _ in package_pair_goals],
                            [standoff for _, _, _, standoff in package_pair_goals],
                            [quaternion for _, _, quaternion, _ in package_pair_goals],
                        )
                    except Exception as exc:
                        package_pair_records = []
                        attempts.append(
                            {
                                "target": target_name,
                                "reason": "package_batch_pair_ik_unavailable",
                                "candidate_count": len(package_candidates),
                                "pose_count": len(package_pair_goals),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    finally:
                        set_obstacles(pair_prefilter_obstacles, True)
                    for goal_index, (item, roll_index, _, _) in enumerate(
                        package_pair_goals
                    ):
                        record = (
                            package_pair_records[goal_index]
                            if goal_index < len(package_pair_records)
                            else {
                                "success": False,
                                "joint_positions": None,
                                "contact_joint_positions": None,
                                "solution_count": 0,
                                "continuity_cost": float("inf"),
                                "continuation_cost": float("inf"),
                                "ik_score": float("inf"),
                            }
                        )
                        package_reachability_cache[reachability_key][
                            (item.source_index, roll_index)
                        ] = record
                    attempts.append(
                        {
                            "target": target_name,
                            "reason": "package_batch_pair_ik",
                            "candidate_count": len(package_candidates),
                            "pose_count": len(package_pair_goals),
                            "feasible_pose_count": sum(
                                bool(record.get("success"))
                                for record in package_pair_records
                            ),
                            "ik_solver": ARGS.suction_ik_solver,
                            "numeric_fallback_count": sum(
                                bool(record.get("numeric_fallback"))
                                for record in package_pair_records
                            ),
                            "analytic_endpoint_solution_counts": [
                                {
                                    "candidate": item.source_index,
                                    "roll_index": roll_index,
                                    "pregrasp_raw": record.get("analytic_solution_count"),
                                    "contact_raw": record.get("analytic_continuation_solution_count"),
                                    "pregrasp_collision_free": record.get("solution_count"),
                                    "contact_collision_free": record.get("continuation_solution_count"),
                                }
                                for (item, roll_index, _, _), record in zip(
                                    package_pair_goals, package_pair_records
                                )
                            ],
                            "roll_policy": "joint_continuity_ranked_axial_rolls",
                        }
                    )
            if self.planner.robot_family == "piper" and ACTIVE_SCENE_NAME == "conveyor" and not label_collection:
                from isaaclab_pipeline.candidate_reachability import admitted_candidate_ids

                if target_name not in package_admitted_candidates:
                    package_admitted_candidates[target_name] = admitted_candidate_ids(
                        execution_candidate_groups[target_name],
                        package_reachability_cache[target_name],
                    )
                    attempts.append({
                        "reason": "top_five_after_collision_pair_screening",
                        "target": target_name,
                        "admitted_candidate_ids": sorted(package_admitted_candidates[target_name]),
                    })
                if candidate.source_index not in package_admitted_candidates[target_name]:
                    continue
            roll_order = list(enumerate(candidate.orientations_wxyz))
            if preferred_roll_index is not None:
                roll_order = [item for item in roll_order if item[0] == preferred_roll_index]
            if ACTIVE_SCENE_NAME == "conveyor":
                # The normal path preloads all five points and all axial rolls
                # for this package in one GPU batch. Retain a batch-only cache
                # repair for defensive callers that provide a partial group.
                contact_standoff_position = np.asarray(
                    candidate.contact_m, dtype=np.float64
                ) + np.asarray(
                    candidate.normal, dtype=np.float64
                ) * SCENE2_RGBD_CONTACT_CLEARANCE_M
                reachability_key = target_name
                missing_rolls = [
                    (roll_index, quaternion)
                    for roll_index, quaternion in roll_order
                    if (candidate.source_index, roll_index)
                    not in package_reachability_cache[reachability_key]
                ]
                if missing_rolls:
                    profile_counts["batch_pair_ik_cache_repair_poses"] = (
                        profile_counts.get("batch_pair_ik_cache_repair_poses", 0)
                        + len(missing_rolls)
                    )
                    pair_prefilter_obstacles = (
                        target_name,
                        *self.contact_approach_obstacle_names(),
                    )
                    set_obstacles(pair_prefilter_obstacles, False)
                    try:
                        pair_ik_solver = (
                            self.planner.analytic_batch_continuous_goal_pairs
                            if ARGS.suction_ik_solver == "analytic"
                            else self.planner.batch_continuous_goal_pairs
                        )
                        batch_records = profile_call(
                            "batch_pair_ik_cache_repair",
                            pair_ik_solver,
                            joint_names,
                            joint_positions,
                            [candidate.pregrasp_m] * len(missing_rolls),
                            [item[1] for item in missing_rolls],
                            [contact_standoff_position] * len(missing_rolls),
                            [item[1] for item in missing_rolls],
                        )
                        for (roll_index, _), record in zip(
                            missing_rolls, batch_records
                        ):
                            package_reachability_cache[reachability_key][
                                (candidate.source_index, roll_index)
                            ] = record
                    except Exception as exc:
                        attempts.append(
                            {
                                "target": target_name,
                                "candidate": candidate.source_index,
                                "reason": "batch_pair_ik_unavailable",
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        for roll_index, _ in missing_rolls:
                            package_reachability_cache[reachability_key][
                                (candidate.source_index, roll_index)
                            ] = {
                                "success": False,
                                "joint_positions": None,
                                "contact_joint_positions": None,
                                "solution_count": 0,
                                "continuity_cost": float("inf"),
                                "continuation_cost": float("inf"),
                                "ik_score": float("inf"),
                            }
                    finally:
                        set_obstacles(pair_prefilter_obstacles, True)
                roll_order.sort(
                    key=lambda item: (
                        not package_reachability_cache[reachability_key][
                            (candidate.source_index, item[0])
                        ]["success"],
                        not (
                            preferred_roll_index is not None
                            and int(candidate.source_index)
                            == int(preferred_candidate_source_index)
                            and int(item[0]) == int(preferred_roll_index)
                        ),
                        package_reachability_cache[reachability_key][
                            (candidate.source_index, item[0])
                        ].get('execution_time_score', package_reachability_cache[reachability_key][
                            (candidate.source_index, item[0])]["ik_score"]),
                        item[0],
                    )
                )
                attempts.append(
                    {
                        "target": target_name,
                        "candidate": candidate.source_index,
                        "reason": "axial_roll_ik_ranking",
                        "roll_order": [int(item[0]) for item in roll_order],
                        "ik_scores": {
                            str(index): package_reachability_cache[reachability_key][
                                (candidate.source_index, index)
                            ]["ik_score"]
                            for index, _ in roll_order
                        },
                    }
                )
            feasible_rolls = []
            for roll_index, quaternion in roll_order:
                superseded = getattr(self, 'lookahead_search_superseded', None)
                if superseded is not None and superseded():
                    attempts.append({'reason': 'superseded_by_fresh_rgbd', 'motion_authorized': False})
                    return finish_profile()
                increment_profile_count("rolls_examined")
                if package_planning_budget_exhausted():
                    record_package_planning_budget()
                    break
                if planning_budget_exhausted():
                    record_planning_budget()
                    break
                reachability_record = None
                if ACTIVE_SCENE_NAME == "conveyor":
                    reachability_key = target_name
                    reachability_record = package_reachability_cache[
                        reachability_key
                    ].get((candidate.source_index, roll_index))
                    if reachability_record is None:
                        attempts.append(
                            {
                                "target": target_name,
                                "candidate": candidate.source_index,
                                "roll_index": roll_index,
                                "reason": "package_batch_pair_ik_cache_miss",
                            }
                        )
                        continue
                if reachability_record is not None and not reachability_record[
                    "success"
                ]:
                    increment_profile_count("rolls_rejected_by_lazy_pair_ik")
                    attempts.append(
                        {
                            "candidate": candidate.source_index,
                            "score": candidate.score,
                            "target": target_name,
                            "surface_distance_m": surface_distance,
                            "roll_index": roll_index,
                            "planner_mode": "lazy_pair_ik_prefilter",
                            "planner_success": False,
                            "planner_status": "PAIR_IK_UNREACHABLE",
                        }
                    )
                    continue
                reused_pregrasp_goal = (
                    reachability_record.get("joint_positions")
                    if reachability_record is not None
                    else None
                )
                reused_contact_goal = (
                    reachability_record.get("contact_joint_positions")
                    if reachability_record is not None
                    else None
                )
                attempt = {
                    "candidate": candidate.source_index,
                    "score": candidate.score,
                    "target": target_name,
                    "surface_distance_m": surface_distance,
                    "roll_index": roll_index,
                }
                set_obstacle(target_name, False)
                try:
                    pair_candidates = (
                        reachability_record.get("pair_candidates", [])
                        if reachability_record is not None
                        else []
                    )
                    if piper_analytic_only and pair_candidates:
                        trajectory = profile_call(
                            "pregrasp_interpolated_planning",
                            self.planner.plan_joint_goal_candidates_interpolated,
                            joint_names,
                            joint_positions,
                            [item["joint_positions"] for item in pair_candidates],
                            minimum_duration_s=1.1,
                            maximum_joint_speed_rad_s=(
                                self.args.interpolated_joint_speed
                            ),
                        )
                        selected_pair_index = next(
                            (
                                int(item["selected_candidate_index"])
                                for item in (trajectory.ik_candidates or [])
                                if "selected_candidate_index" in item
                            ),
                            None,
                        )
                        if selected_pair_index is not None:
                            selected_pair = pair_candidates[selected_pair_index]
                            reused_pregrasp_goal = selected_pair["joint_positions"]
                            reused_contact_goal = selected_pair[
                                "contact_joint_positions"
                            ]
                        planner_mode = "ikfast_branch_batch_interpolated"
                    else:
                        trajectory = profile_call(
                            "pregrasp_interpolated_planning",
                            self.planner.plan_pose_interpolated,
                            joint_names,
                            joint_positions,
                            candidate.pregrasp_m,
                            quaternion,
                            candidate.tcp_contact_m,
                            quaternion,
                            minimum_duration_s=1.1,
                            maximum_joint_speed_rad_s=(
                                self.args.interpolated_joint_speed
                            ),
                            selected_goal_positions=reused_pregrasp_goal,
                        )
                        planner_mode = "interpolated_collision_checked"
                    interpolated_path_geometry = (
                        profile_call(
                            "pregrasp_path_metrics",
                            self.planner.trajectory_tcp_path_geometry,
                            trajectory,
                        )
                        if trajectory.success
                        else None
                    )
                    interpolated_efficiency = (
                        float(interpolated_path_geometry["efficiency"])
                        if interpolated_path_geometry is not None
                        else None
                    )
                    quality_fallback_requested = bool(
                        interpolated_path_geometry is not None
                        and tcp_path_needs_quality_fallback(
                            interpolated_path_geometry["path_length_m"],
                            interpolated_path_geometry["chord_length_m"],
                        )
                    )
                    # A successful analytic Piper path is already fully
                    # collision checked. Do not launch trajopt before contact,
                    # lift, and loaded-transport validation: most indirect
                    # branches are rejected by those cheaper checks anyway.
                    # Keep a fully validated indirect path as a last resort.
                    quality_fallback_deferred = bool(
                        quality_fallback_requested
                        and piper_analytic_only
                        and trajectory.success
                    )
                    quality_fallback = bool(
                        quality_fallback_requested
                        and not quality_fallback_deferred
                    )
                    if not trajectory.success or quality_fallback:
                        increment_profile_count("pregrasp_trajopt_fallbacks")
                        checked_trajectory = trajectory
                        checked_contact_goal = reused_contact_goal
                        checked_planner_mode = planner_mode
                        # The paired contact endpoint was selected relative to
                        # the reused pregrasp branch. A trajopt replacement can
                        # end on another branch, so solve contact again below.
                        reused_contact_goal = None
                        trajectory = profile_call(
                            "pregrasp_trajopt_fallback",
                            self.planner.plan_pose_continuous,
                            joint_names,
                            joint_positions,
                            candidate.pregrasp_m,
                            quaternion,
                            continuation_position=candidate.tcp_contact_m,
                            continuation_quaternion_wxyz=quaternion,
                        )
                        planner_mode = (
                            "ikfast_goal_trajopt_quality_fallback"
                            if quality_fallback
                            else "ikfast_goal_trajopt_fallback"
                            if piper_analytic_only
                            else "trajopt_fallback"
                        )
                        if quality_fallback and not trajectory.success:
                            attempt["quality_optimization_failure"] = str(trajectory.status)
                            trajectory = checked_trajectory
                            reused_contact_goal = checked_contact_goal
                            planner_mode = checked_planner_mode
                finally:
                    set_obstacle(target_name, True)
                attempt.update(
                    {
                        "planner_mode": planner_mode,
                        "planner_success": trajectory.success,
                        "planner_status": trajectory.status,
                        "interpolated_tcp_path_efficiency": interpolated_efficiency,
                        "interpolated_tcp_path_geometry": interpolated_path_geometry,
                        "trajopt_quality_fallback": quality_fallback,
                        "pregrasp_quality_fallback_requested": (
                            quality_fallback_requested
                        ),
                        "pregrasp_quality_fallback_deferred": (
                            quality_fallback_deferred
                        ),
                        "pregrasp_pair_ik_solution_reused": bool(
                            reused_pregrasp_goal is not None
                        ),
                        "contact_pair_ik_solution_reused": bool(
                            reused_contact_goal is not None
                        ),
                    }
                )
                if not trajectory.success:
                    attempts.append(attempt)
                    continue
                final_pregrasp_geometry = profile_call(
                    "final_pregrasp_path_metrics",
                    self.planner.trajectory_tcp_path_geometry,
                    trajectory,
                )
                attempt["final_pregrasp_tcp_path_geometry"] = final_pregrasp_geometry
                if (
                    ACTIVE_SCENE_NAME == "conveyor"
                    and final_pregrasp_geometry["path_length_m"]
                    > MAX_PREGRASP_TCP_PATH_M
                ):
                    attempt.update(
                        {
                            "planner_success": False,
                            "planner_status": "REJECTED_INDIRECT_IK_BRANCH",
                            "reason": "pregrasp_tcp_path_too_long",
                            "maximum_tcp_path_m": MAX_PREGRASP_TCP_PATH_M,
                        }
                    )
                    increment_profile_count("pregrasp_indirect_branches_rejected")
                    attempts.append(attempt)
                    continue
                contact_trajectory = None
                if ACTIVE_SCENE_NAME == "conveyor":
                    # The slope makes the final 120 mm especially sensitive
                    # to DLS tracking. Validate the exact pregrasp-to-contact
                    # path while choosing the candidate and roll. The target
                    # parcel, immediate slope support, and conservative
                    # RGB-D OBBs are removed only from this terminal-contact
                    # query. In a compact pile these OBBs overlap materially
                    # and can reject a physically clear terminal approach. PhysX
                    # keeps every real parcel mesh and the slope active during
                    # execution, followed by raycast/attachment validation.
                    contact_support_obstacles = self.contact_approach_obstacle_names()
                    # Plan the deployment RGB-D contact clearance during
                    # candidate selection so pregrasp and terminal approach
                    # can share one controller clock during execution.
                    contact_disabled_obstacles = (
                        target_name,
                        *contact_support_obstacles,
                    )
                    set_obstacles(contact_disabled_obstacles, False)
                    try:
                        contact_standoff_position = np.asarray(
                            candidate.contact_m, dtype=np.float64
                        ) + np.asarray(
                            candidate.normal, dtype=np.float64
                        ) * SCENE2_RGBD_CONTACT_CLEARANCE_M
                        contact_trajectory = profile_call(
                            "contact_standoff_planning",
                            self.planner.plan_cartesian_line_interpolated,
                            trajectory.joint_names,
                            trajectory.selected_goal,
                            contact_standoff_position,
                            quaternion,
                            minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                            maximum_joint_speed_rad_s=min(
                                0.65, self.args.interpolated_joint_speed
                            ),
                            sample_spacing_m=0.005,
                        )
                        contact_endpoint_delta_rad = (
                            float(
                                np.max(
                                    np.abs(
                                        np.asarray(
                                            reused_contact_goal,
                                            dtype=np.float64,
                                        )
                                        - np.asarray(
                                            trajectory.selected_goal,
                                            dtype=np.float64,
                                        )
                                    )
                                )
                            )
                            if reused_contact_goal is not None
                            and trajectory.selected_goal is not None
                            else None
                        )
                        if (
                            piper_analytic_only
                            and not contact_trajectory.success
                            and reused_contact_goal is not None
                            and contact_endpoint_delta_rad
                            <= PIPER_MAX_CONTACT_ENDPOINT_DELTA_RAD
                        ):
                            # IKFast has already selected a continuous endpoint
                            # pair. A compact-wrist singularity between samples
                            # must not redirect Piper into numerical DLS.
                            contact_trajectory = profile_call(
                                "contact_analytic_endpoint_planning",
                                self.planner.plan_pose_interpolated,
                                trajectory.joint_names,
                                trajectory.selected_goal,
                                contact_standoff_position,
                                quaternion,
                                minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                                maximum_joint_speed_rad_s=min(
                                    0.65, self.args.interpolated_joint_speed
                                ),
                                collision_sample_count=24,
                                selected_goal_positions=reused_contact_goal,
                            )
                    finally:
                        set_obstacles(contact_disabled_obstacles, True)
                    attempt.update(
                        {
                            "contact_planner_success": contact_trajectory.success,
                            "contact_planner_status": contact_trajectory.status,
                            "contact_standoff_position_m": contact_standoff_position,
                            "contact_pair_max_joint_delta_rad": (
                                contact_endpoint_delta_rad
                            ),
                            "contact_endpoint_fallback_rejected": bool(
                                piper_analytic_only
                                and not contact_trajectory.success
                                and contact_endpoint_delta_rad is not None
                                and contact_endpoint_delta_rad
                                > PIPER_MAX_CONTACT_ENDPOINT_DELTA_RAD
                            ),
                        }
                    )
                    if not contact_trajectory.success:
                        # Keep a fully collision-checked pregrasp fallback.
                        # If no candidate can be solved into the final 12 mm
                        # standoff, execution uses the existing bounded DLS
                        # and PhysX-raycast refinement path. It still must
                        # pass SurfaceGripper contact and physical-lift checks.
                        attempt["contact_execution_mode"] = (
                            "analytic_contact_unavailable"
                            if piper_analytic_only
                            else "dls_raycast_fallback"
                        )
                        attempt["selected"] = False
                        attempts.append(attempt)
                        fallback_cost = (
                            -float(candidate.selection_score)
                            + 0.02 * float(roll_index)
                        )
                        if not piper_analytic_only and (
                            dls_raycast_fallback is None
                            or fallback_cost < dls_raycast_fallback[0]
                        ):
                            dls_raycast_fallback = (
                                fallback_cost,
                                candidate,
                                target_name,
                                quaternion,
                                trajectory,
                                attempt,
                            )
                        continue
                    # Reject a grasp before contact when its predicted lifted
                    # state has no continuous upright branch to any nearby
                    # conveyor predrop. Previously this was only discovered
                    # after SurfaceGripper close and physical lift, leaving a
                    # released/perturbed slope pile on ``predrop_plan_failed``.
                    if transport_preflight_count >= transport_preflight_limit:
                        attempt.update(
                            {
                                "transport_preflight_success": False,
                                "transport_preflight_status": "BUDGET_EXHAUSTED",
                            }
                        )
                        attempts.append(attempt)
                        continue
                    transport_preflight_count += 1
                    transport_preflight_started = time.perf_counter()
                    piper_lift_preflight = None
                    if piper_analytic_only:
                        disabled = (target_name, *self.lift_contact_obstacle_names())
                        set_obstacles(disabled, False)
                        try:
                            piper_lift_preflight = plan_piper_short_lift(
                                contact_trajectory.joint_names,
                                contact_trajectory.selected_goal,
                                candidate.tcp_contact_m, candidate.normal, quaternion,
                                "short_lift_before_transport_preflight",
                            )
                        finally:
                            set_obstacles(disabled, True)
                        if not piper_lift_preflight[0].success:
                            attempt.update({
                                "short_lift_validation_success": False,
                                "short_lift_validation_status": piper_lift_preflight[0].status,
                            })
                            attempts.append(attempt)
                            continue
                    drop_geometry_started = time.perf_counter()
                    predicted_transport_position = np.asarray(
                        candidate.tcp_contact_m, dtype=np.float64
                    ) + np.asarray(candidate.normal, dtype=np.float64) * LIFT_HEIGHT_M
                    predicted_transport_position[2] = max(
                        float(predicted_transport_position[2]),
                        self.transport_clearance_tcp_z,
                    )
                    predicted_transport_position[0] = min(
                        float(predicted_transport_position[0]), 0.68
                    )
                    if piper_lift_preflight is not None:
                        predicted_transport_position = np.asarray(piper_lift_preflight[2]).copy()
                        attempt["planned_lift_height_m"] = piper_lift_preflight[1]
                        attempt["planned_lift_delta_m"] = piper_lift_preflight[3]
                        attempt["transport_pose_source"] = "validated_analytic_lift_endpoint"
                    predicted_target_box = dict(boxes_by_name[target_name])
                    predicted_target_box["center"] = (
                        np.asarray(predicted_target_box["center"], dtype=np.float64)
                        + predicted_transport_position
                        - np.asarray(candidate.tcp_contact_m, dtype=np.float64)
                    ).tolist()
                    planner_boxes = [
                        boxes_by_name[name]
                        for name in sorted(set(collision_names.values()))
                        if name != target_name and name in boxes_by_name
                    ]
                    planner_boxes.append(predicted_target_box)
                    try:
                        if piper_analytic_only:
                            # Match the execution contract. A just-released
                            # airborne parcel is an obstacle, not a new support
                            # surface to stack the next parcel on. This does
                            # not alter the planner's live collision world.
                            contract = self._scene2_early_drop_contract(
                                target_name, boxes_by_name[target_name],
                                candidate.tcp_contact_m, predicted_transport_position,
                                suction_tcp_orientations([0., 0., 1.])[0])
                            predicted_drop_target = contract["target"]
                            predicted_drop_options = contract["options"]
                            attempt["drop_geometry_contract"] = "execution_fixed_conveyor"
                        else:
                            predicted_drop_target = choose_drop_target(
                                planner_boxes,
                                target_name,
                                predicted_transport_position,
                                DROP_INTERIOR_MIN_B,
                                DROP_INTERIOR_MAX_B,
                                predrop_clearance_m=self.drop_predrop_clearance,
                                minimum_release_tcp_z=SCENE2_BELT_TOP_Z_M + 0.01,
                                support_floor_z=SCENE2_BELT_TOP_Z_M,
                            )
                            ranked_predicted_drop_options = sorted(
                                predicted_drop_target["alternatives"],
                                key=lambda option: float(
                                    np.linalg.norm(
                                        np.asarray(
                                            option["predrop_position"][:2],
                                            dtype=np.float64,
                                        )
                                    )
                                ),
                            )
                            predicted_drop_options = self._scene2_cached_drop_options(
                                scene2_fixed_drop_option(
                                    ranked_predicted_drop_options[0]
                                )
                            )
                    except Exception as exc:
                        predicted_drop_options = []
                        attempt["transport_preflight_exception"] = (
                            f"{type(exc).__name__}: {exc}"
                        )
                    add_profile_time("drop_target_geometry", drop_geometry_started)
                    rule_started = time.perf_counter()
                    if predicted_drop_options:
                        # ``target_name`` belongs to the live collision world.
                        # It can differ from the SAM instance name when one
                        # visible OBB covers two stacked parcels.  Highest-
                        # package policy must use the visible instance that
                        # ranked this candidate, not the collision alias used
                        # to disable/attach the physical parcel.
                        visible_rule_target = visible_boxes_by_name[
                            visible_target_name
                        ]
                        short_lift_position = np.asarray(
                            candidate.tcp_contact_m, dtype=np.float64
                        ) + np.asarray(candidate.normal, dtype=np.float64) * LIFT_HEIGHT_M
                        if piper_lift_preflight is not None:
                            short_lift_position = np.asarray(piper_lift_preflight[2]).copy()
                        rule_preflight = scene2_transport_rule_preflight(
                            candidate.tcp_contact_m,
                            candidate.normal,
                            short_lift_position,
                            predicted_transport_position,
                            visible_rule_target,
                            rule_transport_boxes,
                            predicted_drop_options[0],
                            DROP_INTERIOR_MIN_B,
                            DROP_INTERIOR_MAX_B,
                            SCENE2_BELT_TOP_Z_M,
                            minimum_normal_z=SCENE2_TOP_FACING_NORMAL_Z,
                            minimum_short_lift_z_m=MIN_PHYSICAL_LIFT_M,
                            direct_release=piper_analytic_only,
                            # Ranking already tries the highest parcel first.
                            # A permitted fallback still gets a full payload
                            # escape probe; height rank is not a collision test.
                            require_highest=not piper_analytic_only,
                        )
                    else:
                        rule_preflight = {
                            "success": False,
                            "status": "RULE_NO_DROP_OPTION",
                            "failed_checks": ["drop_option"],
                        }
                    add_profile_time("rule_transport_preflight", rule_started)
                    attempt["rule_transport_preflight"] = rule_preflight
                    attempt["visible_rule_target"] = visible_target_name
                    attempt["collision_target"] = target_name
                    if rule_preflight["success"] and not label_collection:
                        if piper_analytic_only:
                            lift_validation_disabled_obstacles = (
                                target_name,
                                *self.lift_contact_obstacle_names(),
                            )
                            set_obstacles(
                                lift_validation_disabled_obstacles, False
                            )
                            try:
                                (
                                    lift_validation,
                                    planned_lift_height_m,
                                    short_lift_position,
                                    planned_lift_delta_m,
                                    planned_lift_mode,
                                ) = piper_lift_preflight
                            finally:
                                set_obstacles(
                                    lift_validation_disabled_obstacles, True
                                )
                            attempt.update(
                                {
                                    "short_lift_validation_success": (
                                        lift_validation.success
                                    ),
                                    "short_lift_validation_status": (
                                        lift_validation.status
                                    ),
                                    "short_lift_ik_solver": "piper_ikfast",
                                    "planned_lift_height_m": planned_lift_height_m,
                                    "planned_lift_delta_m": planned_lift_delta_m,
                                    "planned_lift_mode": planned_lift_mode,
                                }
                            )
                            if not lift_validation.success:
                                attempts.append(attempt)
                                continue
                            if self.args.piper_precommit_delivery:
                                complete = profile_call(
                                    "complete_loaded_route_preflight",
                                    self.preflight_scene2_complete_route,
                                    contact_trajectory.joint_names, contact_trajectory.selected_goal,
                                    target_name, short_lift_position, quaternion,
                                    predicted_drop_options, candidate.normal)
                                attempt['complete_loaded_route_preflight'] = {
                                    key: value for key, value in complete.items()
                                    if key != 'prepared_route'}
                                if not complete['ok']:
                                    attempts.append(attempt)
                                    continue
                                contact_trajectory.prepared_loaded_route = complete
                                planned_lift_delta_m = np.asarray(complete['lift_delta_m'])
                                planned_lift_height_m = float(np.linalg.norm(planned_lift_delta_m))
                                attempt.update(planned_lift_delta_m=planned_lift_delta_m,
                                               planned_lift_height_m=planned_lift_height_m)
                            else:
                                from isaaclab_pipeline.extraction_routes import attached_lift_probe
                                probe = profile_call(
                                    'rule_attached_lift_probe', attached_lift_probe,
                                    self.planner, contact_trajectory.joint_names,
                                    contact_trajectory.selected_goal, short_lift_position,
                                    quaternion, target_name, self.args.interpolated_joint_speed,
                                    disabled_obstacles=self.lift_contact_obstacle_names())
                                fallbacks = []
                                retries = [item for item in piper_short_lift_displacement_candidates(
                                    candidate.normal) if item[0] != 'surface_normal'][:4]
                                while not probe['success'] and retries:
                                    set_obstacles(lift_validation_disabled_obstacles, False)
                                    try:
                                        alternate = plan_piper_short_lift(
                                            contact_trajectory.joint_names, contact_trajectory.selected_goal,
                                            candidate.tcp_contact_m, candidate.normal, quaternion,
                                            'short_lift_payload_fallback', displacement_candidates=retries)
                                    finally:
                                        set_obstacles(lift_validation_disabled_obstacles, True)
                                    if not alternate[0].success:
                                        break
                                    alternate_probe = profile_call(
                                        'rule_attached_lift_probe_fallback', attached_lift_probe,
                                        self.planner, contact_trajectory.joint_names,
                                        contact_trajectory.selected_goal, alternate[2], quaternion,
                                        target_name, self.args.interpolated_joint_speed,
                                        disabled_obstacles=self.lift_contact_obstacle_names())
                                    fallbacks.append({'mode': alternate[4], 'delta_m': alternate[3],
                                                      **alternate_probe})
                                    retries = [item for item in retries if not np.allclose(
                                        np.asarray(item[1]), alternate[3], atol=1.e-6)]
                                    if alternate_probe['success']:
                                        probe = alternate_probe
                                        (lift_validation, planned_lift_height_m, short_lift_position,
                                         planned_lift_delta_m, planned_lift_mode) = alternate
                                        attempt.update(short_lift_validation_status=lift_validation.status,
                                            planned_lift_height_m=planned_lift_height_m,
                                            planned_lift_delta_m=planned_lift_delta_m,
                                            planned_lift_mode=planned_lift_mode)
                                attempt['rule_attached_lift_probe'] = probe
                                attempt['rule_attached_lift_probe_fallbacks'] = fallbacks
                                if not probe['success']:
                                    attempts.append(attempt)
                                    continue
                        increment_profile_count("rule_transport_fast_path_accepts")
                        final_efficiency = profile_call(
                            "final_path_metrics",
                            self.planner.trajectory_tcp_path_efficiency,
                            trajectory,
                        )
                        selection_scoring_started = time.perf_counter()
                        selected_goal = trajectory.selected_goal
                        joint_travel = (
                            float(
                                np.linalg.norm(
                                    np.asarray(selected_goal, dtype=np.float64)
                                    - np.asarray(joint_positions, dtype=np.float64)
                                )
                            )
                            if selected_goal is not None
                            else float("inf")
                        )
                        ik_records = trajectory.ik_candidates or []
                        minimum_margin = (
                            float(
                                ik_records[0].get(
                                    "minimum_joint_limit_margin_rad", 0.0
                                )
                            )
                            if ik_records
                            else 0.0
                        )
                        canonical_roll_distance = min(
                            roll_index,
                            len(candidate.orientations_wxyz) - roll_index,
                        )
                        roll_preference_penalty = 0.02 * canonical_roll_distance
                        roll_cost = (
                            float(final_efficiency)
                            + 0.03 * joint_travel
                            + 0.2 * max(0.0, 0.12 - minimum_margin)
                            + roll_preference_penalty
                        )
                        add_profile_time(
                            "selection_scoring", selection_scoring_started
                        )
                        attempt.update(
                            {
                                "transport_preflight_success": True,
                                "transport_preflight_status": (
                                    "RULE_CLEARANCE_FAST_PATH"
                                ),
                                "transport_preflight_target_tcp_m": (
                                    predicted_transport_position
                                ),
                                "transport_ik_skipped": True,
                                "predrop_ik_skipped": True,
                                "short_lift_validation_success": True,
                                "short_lift_validation_status": (
                                    lift_validation.status if piper_analytic_only
                                    else "RULE_HIGHEST_TOP_FACING_VERTICAL_CLEARANCE"
                                ),
                                "attached_transport_preflight": bool(
                                    piper_analytic_only and self.args.piper_precommit_delivery),
                                "attached_transport_preflight_status": (
                                    "COMPLETE_ROUTE_RECHECK_AT_MEASURED_STATE"
                                    if piper_analytic_only and self.args.piper_precommit_delivery
                                    else "DEFERRED_TO_MEASURED_ATTACHED_STATE"
                                ),
                                "contact_execution_mode": (
                                    "rule_clearance_then_actual_state_collision_check"
                                ),
                                "final_tcp_path_efficiency": float(
                                    final_efficiency
                                ),
                                "joint_travel_rad": joint_travel,
                                "minimum_joint_limit_margin_rad": minimum_margin,
                                "canonical_roll_distance": canonical_roll_distance,
                                "roll_preference_penalty": roll_preference_penalty,
                                "roll_selection_cost": roll_cost,
                                "selected": True,
                                "early_accept_rule_transport_fast_path": True,
                            }
                        )
                        attempts.append(attempt)
                        return finish_profile(
                            candidate,
                            target_name,
                            quaternion,
                            trajectory,
                            contact_trajectory,
                        )
                    transport_preflight_records = []
                    transport_preflight_pairs = []
                    transport_drop_quaternions = (
                        [tuple(option["drop_quaternion_wxyz"])
                         for option in predicted_drop_options]
                        if piper_analytic_only else suction_tcp_orientations([0., 0., 1.])[:1]
                    )
                    for drop_roll_index, drop_quaternion in enumerate(
                        transport_drop_quaternions
                    ):
                        if piper_lift_preflight is not None:
                            transport_joints = self.planner.torch.as_tensor(
                                np.asarray(piper_lift_preflight[0].selected_goal)[None],
                                device=self.planner.tensor_args.device,
                            )
                            transport_records = [{"source": "validated_analytic_lift_endpoint"}]
                        else:
                            _, transport_joints, transport_records = profile_call(
                                "transport_ik", self.planner.solve_continuous_goal,
                                contact_trajectory.joint_names,
                                contact_trajectory.selected_goal,
                                predicted_transport_position, drop_quaternion,
                            )
                        if transport_joints is None:
                            transport_preflight_records.append(
                                {
                                    "drop_roll_index": drop_roll_index,
                                    "transport_ik_success": False,
                                    "transport_ik_candidates": len(transport_records),
                                }
                            )
                            continue
                        transport_joint_values = (
                            transport_joints[0].detach().cpu().numpy().astype(float)
                        )
                        transport_joint_travel = float(
                            np.linalg.norm(
                                transport_joint_values
                                - np.asarray(
                                    contact_trajectory.selected_goal,
                                    dtype=np.float64,
                                )
                            )
                        )
                        for option_index, option in enumerate(predicted_drop_options):
                            if piper_analytic_only and option_index != drop_roll_index:
                                continue
                            _, predrop_joints, predrop_records = profile_call(
                                "predrop_ik",
                                self.planner.solve_continuous_goal,
                                contact_trajectory.joint_names,
                                transport_joint_values,
                                option["predrop_position"],
                                drop_quaternion,
                                **({
                                    "continuation_position": option["release_position"],
                                    "continuation_quaternion_wxyz": drop_quaternion,
                                } if piper_analytic_only else {}),
                            )
                            record = {
                                "drop_roll_index": drop_roll_index,
                                "drop_option_index": option_index,
                                "transport_ik_success": True,
                                "transport_ik_candidates": len(transport_records),
                                "predrop_ik_success": predrop_joints is not None,
                                "predrop_ik_candidates": len(predrop_records),
                                "transport_joint_travel_rad": transport_joint_travel,
                            }
                            if predrop_joints is not None:
                                predrop_joint_values = (
                                    predrop_joints[0]
                                    .detach()
                                    .cpu()
                                    .numpy()
                                    .astype(float)
                                )
                                predrop_joint_travel = float(
                                    np.linalg.norm(
                                        predrop_joint_values - transport_joint_values
                                    )
                                )
                                pair_cost = (
                                    transport_joint_travel + predrop_joint_travel
                                )
                                record["predrop_joint_travel_rad"] = (
                                    predrop_joint_travel
                                )
                                record["transport_predrop_joint_cost_rad"] = pair_cost
                                transport_preflight_pairs.append(
                                    (
                                        pair_cost,
                                        option_index,
                                        drop_roll_index,
                                        tuple(drop_quaternion),
                                        transport_joint_values.tolist(),
                                        predrop_joint_values.tolist(),
                                    )
                                )
                            transport_preflight_records.append(record)
                    transport_preflight_success = bool(transport_preflight_pairs)
                    selected_transport_pairs = sorted(
                        transport_preflight_pairs,
                        key=lambda item: (
                            not predicted_drop_options[item[1]].get("predrop_camera_clear", False),
                            item[0],
                        ),
                    )
                    if not piper_analytic_only:
                        selected_transport_pairs = selected_transport_pairs[:1]
                    attempt.update(
                        {
                            "transport_preflight_success": transport_preflight_success,
                            "transport_preflight_wall_s": (
                                time.perf_counter() - transport_preflight_started
                            ),
                            "transport_preflight_target_tcp_m": predicted_transport_position,
                            "transport_preflight_records": transport_preflight_records,
                            "transport_preflight_selected_pairs": [
                                {
                                    "joint_cost_rad": pair_cost,
                                    "drop_option_index": option_index,
                                    "drop_roll_index": drop_roll_index,
                                }
                                for (
                                    pair_cost,
                                    option_index,
                                    drop_roll_index,
                                    _,
                                    _,
                                    _,
                                ) in selected_transport_pairs
                            ],
                        }
                    )
                    if not transport_preflight_success:
                        # This is still a materially stronger execution
                        # fallback than a candidate whose terminal contact IK
                        # failed. The live post-lift state can differ enough
                        # from the RGB-D preflight to admit an actual drop
                        # plan, so defer the transport decision until then.
                        attempt["contact_execution_mode"] = (
                            "actual_state_transport_replan"
                        )
                        fallback_cost = (
                            -float(candidate.selection_score)
                            + 0.02 * float(roll_index)
                        )
                        if not piper_analytic_only and (
                            transport_unverified_fallback is None
                            or fallback_cost < transport_unverified_fallback[0]
                        ):
                            transport_unverified_fallback = (
                                fallback_cost,
                                candidate,
                                target_name,
                                quaternion,
                                trajectory,
                                contact_trajectory,
                                attempt,
                            )
                        attempts.append(attempt)
                        continue
                    # Only candidates with a continuous fixed-drop IK chain
                    # receive the more expensive collision-sampled short-lift
                    # and attached-payload transport checks. This preserves all
                    # five points and all axial rolls while rejecting an
                    # impossible placement branch earlier.
                    if short_lift_validation_count >= short_lift_validation_limit:
                        attempt.update(
                            {
                                "short_lift_validation_success": False,
                                "short_lift_validation_status": "BUDGET_EXHAUSTED",
                            }
                        )
                        attempts.append(attempt)
                        continue
                    short_lift_validation_count += 1
                    lift_validation_obstacles = self.lift_contact_obstacle_names()
                    lift_validation_disabled_obstacles = (
                        *lift_validation_obstacles,
                        target_name,
                    )
                    set_obstacles(lift_validation_disabled_obstacles, False)
                    short_lift_validation_started = time.perf_counter()
                    try:
                        if piper_analytic_only:
                            (
                                lift_validation,
                                planned_lift_height_m,
                                candidate_lift_position,
                                planned_lift_delta_m,
                                _,
                            ) = piper_lift_preflight
                        else:
                            planned_lift_height_m = LIFT_HEIGHT_M
                            candidate_lift_position = np.asarray(
                                candidate.tcp_contact_m, dtype=np.float64
                            ) + np.asarray(
                                candidate.normal, dtype=np.float64
                            ) * planned_lift_height_m
                            planned_lift_delta_m = (
                                candidate_lift_position
                                - np.asarray(candidate.tcp_contact_m, dtype=np.float64)
                            )
                            lift_validation = profile_call(
                                "short_lift_planning",
                                self.planner.plan_pose_interpolated,
                                contact_trajectory.joint_names,
                                contact_trajectory.selected_goal,
                                candidate_lift_position,
                                quaternion,
                                minimum_duration_s=self.args.lift_min_duration,
                                maximum_joint_speed_rad_s=min(
                                    0.55, self.args.interpolated_joint_speed
                                ),
                                collision_sample_count=24,
                            )
                    finally:
                        set_obstacles(lift_validation_disabled_obstacles, True)
                    attempt.update(
                        {
                            "short_lift_validation_success": lift_validation.success,
                            "short_lift_validation_status": lift_validation.status,
                            "short_lift_validation_wall_s": (
                                time.perf_counter() - short_lift_validation_started
                            ),
                            "planned_lift_height_m": planned_lift_height_m,
                            "planned_lift_delta_m": planned_lift_delta_m,
                        }
                    )
                    if not lift_validation.success:
                        attempts.append(attempt)
                        continue
                    # Empty-robot IK alone does not prove that the carried
                    # parcel clears the chute and conveyor. Temporarily bind
                    # the candidate target to the predicted contact state and
                    # run the same drop planner used after a real lift. This
                    # changes only cuRobo's in-memory collision model; it is
                    # detached before the next candidate is considered.
                    attached_preflight = False
                    attached_drop_plan = None
                    attached_preflight_started = time.perf_counter()
                    attached_drop_options = [
                        {
                            **predicted_drop_options[option_index],
                            "drop_roll_index": drop_roll_index,
                            "drop_quaternion_wxyz": tuple(drop_quaternion),
                        }
                        for (
                            _,
                            option_index,
                            drop_roll_index,
                            drop_quaternion,
                            transport_joint_values,
                            predrop_joint_values,
                        ) in selected_transport_pairs
                    ]
                    for option, pair in zip(
                        attached_drop_options, selected_transport_pairs
                    ):
                        option["transport_joint_positions"] = pair[4]
                        option["predrop_joint_positions"] = pair[5]
                    lift_preflight_obstacles = [
                        name
                        for name in self.lift_contact_obstacle_names()
                        if name != target_name
                    ]
                    set_obstacles(lift_preflight_obstacles, False)
                    try:
                        attached_preflight = profile_call(
                            "attach_object",
                            self.planner.attach_object,
                            contact_trajectory.joint_names,
                            contact_trajectory.selected_goal,
                            target_name,
                        )
                        if attached_preflight:
                            set_obstacle(target_name, False)
                            if piper_analytic_only:
                                extraction = profile_call(
                                    "attached_extraction_preflight",
                                    self.planner.plan_contact_escape_interpolated,
                                    contact_trajectory.joint_names,
                                    contact_trajectory.selected_goal,
                                    candidate_lift_position,
                                    quaternion,
                                    target_name=target_name,
                                    minimum_duration_s=self.args.lift_min_duration,
                                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                                    sample_spacing_m=0.005,
                                )
                                attempt["attached_extraction_status"] = extraction.status
                                attempt["contact_escape_check"] = self.planner.last_contact_escape_report
                                if not extraction.success:
                                    from isaaclab_pipeline.extraction_routes import workspace_lift_displacements

                                    extraction_start, _ = self.planner.tcp_pose(
                                        contact_trajectory.joint_names,
                                        contact_trajectory.selected_goal,
                                    )
                                    fallback_records = []
                                    for delta in [np.array([0., 0., .12]),
                                                  *workspace_lift_displacements(extraction_start)]:
                                        alternate = np.asarray(extraction_start) + delta
                                        extraction = profile_call(
                                            "attached_extraction_preflight",
                                            self.planner.plan_contact_escape_interpolated,
                                            contact_trajectory.joint_names,
                                            contact_trajectory.selected_goal,
                                            alternate, quaternion, target_name=target_name,
                                            minimum_duration_s=self.args.lift_min_duration,
                                            maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                                            sample_spacing_m=.005,
                                        )
                                        fallback_records.append({
                                            "delta_m": delta.tolist(), "status": extraction.status,
                                            "contact_escape_check": self.planner.last_contact_escape_report,
                                        })
                                        if extraction.success:
                                            candidate_lift_position = alternate
                                            predicted_transport_position = alternate
                                            attempt.update(
                                                planned_lift_delta_m=delta.tolist(),
                                                planned_lift_height_m=float(np.linalg.norm(delta)),
                                                attached_extraction_status=extraction.status,
                                                contact_escape_check=self.planner.last_contact_escape_report,
                                            )
                                            break
                                    attempt["extraction_direction_fallbacks"] = fallback_records
                                if not extraction.success:
                                    attempts.append(attempt)
                                    continue
                                lift_validation = extraction
                            # Contact neighbors are exempt only while the cup
                            # extracts from the stack. Restore them at the
                            # validated lift endpoint before accepting the
                            # loaded transport route. Otherwise a lower parcel
                            # can be selected even though its carried box is
                            # already intersecting the package above it.
                            set_obstacles(lift_preflight_obstacles, True)
                            attached_drop_plan = profile_call(
                                "attached_drop_planning",
                                self._plan_drop_from_predicted_lift,
                                contact_trajectory.joint_names,
                                contact_trajectory.selected_goal,
                                predicted_transport_position,
                                quaternion,
                                tuple(suction_tcp_orientations([0.0, 0.0, 1.0])[0]),
                                attached_drop_options,
                                predicted_lift_joint_positions=(
                                    lift_validation.selected_goal
                                ),
                            )
                    finally:
                        if attached_preflight:
                            profile_call(
                                "detach_object", self.planner.detach_object
                            )
                        set_obstacles(
                            (target_name, *lift_preflight_obstacles),
                            True,
                        )
                    # A generic high-curvature fallback is not an execution
                    # contract. A selected overhead corridor is accepted only
                    # when all of its legs are independently collision checked.
                    attached_preflight_success = drop_plan_is_trackable(
                        attached_drop_plan
                    )
                    attempt.update(
                        {
                            "attached_transport_preflight": True,
                            "attached_transport_preflight_wall_s": (
                                time.perf_counter() - attached_preflight_started
                            ),
                            "attached_transport_preflight_attach_success": attached_preflight,
                            "neighbor_collisions_restored_after_extraction": True,
                            "attached_transport_preflight_success": attached_preflight_success,
                            "attached_transport_preflight_status": (
                                attached_drop_plan["status"]
                                if attached_drop_plan is not None
                                else "ATTACH_FAILED"
                            ),
                            "attached_transport_preflight_attempts": (
                                attached_drop_plan["attempts"]
                                if attached_drop_plan is not None
                                else []
                            ),
                            "attached_drop_planning_profile": (
                                attached_drop_plan.get("planning_profile")
                                if attached_drop_plan is not None
                                else None
                            ),
                        }
                    )
                    if not attached_preflight_success:
                        high_curvature_preflight = bool(
                            attached_drop_plan
                            and str(attached_drop_plan["status"]).startswith(
                                "HIGH_CURVATURE_FALLBACK:"
                            )
                        )
                        attempt["high_curvature_preflight_rejected"] = (
                            high_curvature_preflight
                        )
                        if not high_curvature_preflight:
                            attempt["contact_execution_mode"] = (
                                "actual_state_transport_replan"
                            )
                            fallback_cost = (
                                -float(candidate.selection_score)
                                + 0.02 * float(roll_index)
                            )
                            if not piper_analytic_only and (
                                transport_unverified_fallback is None
                                or fallback_cost < transport_unverified_fallback[0]
                            ):
                                transport_unverified_fallback = (
                                    fallback_cost,
                                    candidate,
                                    target_name,
                                    quaternion,
                                    trajectory,
                                    contact_trajectory,
                                    attempt,
                                )
                        attempts.append(attempt)
                        continue
                final_efficiency = profile_call(
                    "final_path_metrics",
                    self.planner.trajectory_tcp_path_efficiency,
                    trajectory,
                )
                selection_scoring_started = time.perf_counter()
                selected_goal = trajectory.selected_goal
                joint_travel = (
                    float(
                        np.linalg.norm(
                            np.asarray(selected_goal, dtype=np.float64)
                            - np.asarray(joint_positions, dtype=np.float64)
                        )
                    )
                    if selected_goal is not None
                    else float("inf")
                )
                ik_records = trajectory.ik_candidates or []
                minimum_margin = (
                    float(ik_records[0].get("minimum_joint_limit_margin_rad", 0.0))
                    if ik_records
                    else 0.0
                )
                roll_cost = (
                    float(final_efficiency)
                    + 0.03 * joint_travel
                    + 0.2 * max(0.0, 0.12 - minimum_margin)
                )
                canonical_roll_distance = min(
                    roll_index, len(candidate.orientations_wxyz) - roll_index
                )
                roll_preference_penalty = 0.02 * canonical_roll_distance
                roll_cost += roll_preference_penalty
                add_profile_time("selection_scoring", selection_scoring_started)
                attempt.update(
                    {
                        "final_tcp_path_efficiency": float(final_efficiency),
                        "joint_travel_rad": joint_travel,
                        "minimum_joint_limit_margin_rad": minimum_margin,
                        "canonical_roll_distance": canonical_roll_distance,
                        "roll_preference_penalty": roll_preference_penalty,
                        "roll_selection_cost": roll_cost,
                        "selected": False,
                    }
                )
                attempts.append(attempt)
                feasible_rolls.append(
                    (roll_cost, quaternion, trajectory, contact_trajectory, attempt)
                )
                if ACTIVE_SCENE_NAME == "conveyor":
                    # Axial cup rolls are physically equivalent. Once one roll
                    # passes every approach, lift, placement-IK, and attached
                    # transport gate, additional rolls only delay execution.
                    attempt["early_accept_first_fully_validated_roll"] = True
                    break
                if minimum_margin >= 0.25 and (
                    final_efficiency <= 1.15
                    or (roll_index == 0 and final_efficiency <= 2.1)
                ):
                    attempt["early_accept_quality_solution"] = True
                    break
            if feasible_rolls:
                (selected_roll_cost, quaternion, trajectory,
                 contact_trajectory, selected_attempt) = min(
                    feasible_rolls, key=lambda item: item[0]
                )
                if label_collection:
                    if best_validated_plan is None:
                        best_validated_plan = (
                            candidate,
                            target_name,
                            quaternion,
                            trajectory,
                            contact_trajectory,
                            selected_attempt,
                        )
                    continue
                if selected_attempt.get("pregrasp_quality_fallback_deferred"):
                    if (
                        deferred_quality_plan is None
                        or selected_roll_cost < deferred_quality_plan[0]
                    ):
                        deferred_quality_plan = (
                            selected_roll_cost,
                            candidate,
                            target_name,
                            quaternion,
                            trajectory,
                            contact_trajectory,
                            selected_attempt,
                        )
                    selected_attempt["deferred_for_more_direct_candidate"] = True
                    continue
                selected_attempt["selected"] = True
                return finish_profile(
                    candidate,
                    target_name,
                    quaternion,
                    trajectory,
                    contact_trajectory,
                )
        if best_validated_plan is not None:
            selected_attempt = best_validated_plan[-1]
            selected_attempt["selected"] = True
            selected_attempt["selected_after_label_collection"] = True
            return finish_profile(*best_validated_plan[:-1])
        if deferred_quality_plan is not None:
            (
                _,
                candidate,
                target_name,
                quaternion,
                trajectory,
                contact_trajectory,
                selected_attempt,
            ) = deferred_quality_plan
            selected_attempt["selected"] = True
            selected_attempt["selected_as_deferred_quality_fallback"] = True
            return finish_profile(
                candidate,
                target_name,
                quaternion,
                trajectory,
                contact_trajectory,
            )
        if transport_unverified_fallback is not None:
            (
                _,
                candidate,
                target_name,
                quaternion,
                trajectory,
                contact_trajectory,
                selected_attempt,
            ) = transport_unverified_fallback
            selected_attempt["selected"] = True
            selected_attempt["selected_as_transport_unverified_fallback"] = True
            return finish_profile(
                candidate,
                target_name,
                quaternion,
                trajectory,
                contact_trajectory,
            )
        if dls_raycast_fallback is not None:
            (
                _,
                candidate,
                target_name,
                quaternion,
                trajectory,
                selected_attempt,
            ) = dls_raycast_fallback
            selected_attempt["selected"] = True
            selected_attempt["selected_as_fallback"] = True
            return finish_profile(
                candidate,
                target_name,
                quaternion,
                trajectory,
                None,
            )
        return finish_profile()

    def _plan_release_egress(
        self,
        joint_names,
        release_joint_positions,
        retreat_position,
        quaternion,
    ):
        """Plan the short upward egress without conservative bin obstacles."""
        # Scene 2's planner world uses the live Isaac parcel names as the
        # collision source; delivered perception proxies are intentionally not
        # present there. Scene 1 still needs to remove its delivered OBBs.
        disabled = list(self.release_egress_obstacle_names())
        if ACTIVE_SCENE_NAME != "conveyor":
            disabled.extend(box["name"] for box in self.delivered_boxes)
        for name in disabled:
            self.planner.enable_obstacle(name, False)
        try:
            trajectory = self.planner.plan_pose_interpolated(
                joint_names,
                release_joint_positions,
                retreat_position,
                quaternion,
                minimum_duration_s=self.args.release_retreat_duration,
                maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
            )
        finally:
            for name in disabled:
                self.planner.enable_obstacle(name, True)
        if trajectory.success and trajectory.positions is not None:
            positions = np.atleast_2d(trajectory.positions)
            joint_span = float(np.max(np.abs(positions[-1] - positions[0])))
            if joint_span > 1.2:
                return PlannedTrajectory(
                    False,
                    f"RELEASE_EGRESS_JOINT_SPAN:{joint_span:.3f}",
                    trajectory.joint_names,
                    selected_goal=trajectory.selected_goal,
                    ik_candidates=trajectory.ik_candidates,
                )
        return trajectory

    @staticmethod
    def _concatenate_trajectories(status, *trajectories):
        """Join collision-checked legs without a controller stop at their boundary."""
        legs = [trajectory for trajectory in trajectories if trajectory is not None]
        if not legs or not all(
            trajectory.success and trajectory.positions is not None
            for trajectory in legs
        ):
            joint_names = legs[0].joint_names if legs else ()
            return PlannedTrajectory(False, status, joint_names)
        interpolation_dt = float(legs[0].interpolation_dt)
        if any(
            tuple(trajectory.joint_names) != tuple(legs[0].joint_names)
            or not math.isclose(
                float(trajectory.interpolation_dt), interpolation_dt
            )
            for trajectory in legs[1:]
        ):
            return PlannedTrajectory(
                False,
                f"{status}_INCOMPATIBLE_LEGS",
                legs[0].joint_names,
            )
        positions = np.vstack(
            [
                np.atleast_2d(legs[0].positions),
                *[
                    np.atleast_2d(trajectory.positions)[1:]
                    for trajectory in legs[1:]
                ],
            ]
        )
        # Each independently generated leg has a zero-speed endpoint. Keeping
        # those endpoint velocities would command an artificial stop at every
        # internal waypoint even though the collision-checked positions are
        # continuous. Derive one velocity field over the combined path.
        velocities = (
            np.gradient(positions, interpolation_dt, axis=0)
            if len(positions) > 1
            else np.zeros_like(positions)
        )
        return PlannedTrajectory(
            success=True,
            status=status,
            joint_names=legs[0].joint_names,
            positions=positions,
            velocities=velocities,
            selected_goal=np.asarray(legs[-1].selected_goal, dtype=np.float64),
            ik_candidates=[
                candidate
                for trajectory in legs
                for candidate in (trajectory.ik_candidates or [])
            ],
            interpolation_dt=interpolation_dt,
        )

    def _plan_release_segment(
        self,
        joint_names,
        predrop_joint_positions,
        option_predrop,
        option_release,
        option_quaternion,
    ):
        """Plan a collision-checked drop descent with bounded hover fallback.

        Parcel height comes from the perceived OBB, so the nominal belt-contact
        release point can occasionally fall on an unreachable UR10 IK boundary.
        A conveyor can safely accept a short free drop; retain the exact target
        first, then only raise it in small, fully planned increments.
        """
        requested = np.asarray(option_release, dtype=np.float64)
        predrop = np.asarray(option_predrop, dtype=np.float64)
        candidates = []
        release_support_obstacles = (
            self.release_egress_obstacle_names()
            if ACTIVE_SCENE_NAME == "conveyor"
            else []
        )
        planning_passes = [([], False)]
        if release_support_obstacles:
            planning_passes.append((release_support_obstacles, True))
        for disabled_obstacles, support_contact_exemption in planning_passes:
            for name in disabled_obstacles:
                self.planner.enable_obstacle(name, False)
            try:
                for offset_m in (0.0, 0.025, 0.050, 0.075, 0.080, 0.085):
                    release = requested.copy()
                    release[2] += offset_m
                    # Cached predrop heights can leave a short valid descent.
                    # Require downward motion, not a visual minimum stroke;
                    # the loaded planner still checks every accepted path.
                    if release[2] >= predrop[2] - 1e-6:
                        continue
                    if ACTIVE_SCENE_NAME == "conveyor":
                        trajectory = self.planner.plan_cartesian_line_interpolated(
                            joint_names,
                            predrop_joint_positions,
                            tuple(release),
                            option_quaternion,
                            minimum_duration_s=self.args.release_lower_duration,
                            maximum_joint_speed_rad_s=(
                                self.args.interpolated_joint_speed
                            ),
                            sample_spacing_m=0.005,
                            startup_phase_blend=(
                                0.5 if self.planner.robot_family == "piper" else 0.0
                            ),
                        )
                    else:
                        trajectory = self.planner.plan_pose_interpolated(
                            joint_names,
                            predrop_joint_positions,
                            tuple(release),
                            option_quaternion,
                            minimum_duration_s=self.args.release_lower_duration,
                            maximum_joint_speed_rad_s=(
                                self.args.interpolated_joint_speed
                            ),
                        )
                    record = {
                        "release_position": release.tolist(),
                        "height_offset_m": offset_m,
                        "success": bool(trajectory.success),
                        "acceptable": bool(trajectory.success),
                        "status": trajectory.status,
                        "sample_count": (
                            len(np.atleast_2d(trajectory.positions))
                            if trajectory.positions is not None
                            else 0
                        ),
                        "distance_m": float(np.linalg.norm(predrop - release)),
                        "support_contact_exemption": support_contact_exemption,
                        "temporarily_disabled_obstacles": disabled_obstacles,
                    }
                    candidates.append(record)
                    if trajectory.success:
                        return trajectory, record, candidates
            finally:
                for name in disabled_obstacles:
                    self.planner.enable_obstacle(name, True)
        return None, None, candidates

    def _plan_drop_from_predicted_lift(
        self,
        joint_names,
        contact_joint_positions,
        lift_position,
        lift_quaternion,
        drop_quaternion,
        drop_options,
        predicted_lift_joint_positions=None,
    ):
        """Plan from the predicted lift IK state while Isaac executes the lift."""
        wall_started = time.perf_counter()
        profile_timings = {}
        profile_counts = {}

        def profile_call(name, function, *args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                profile_timings[name] = profile_timings.get(name, 0.0) + (
                    time.perf_counter() - started
                )
                profile_counts[f"{name}_calls"] = (
                    profile_counts.get(f"{name}_calls", 0) + 1
                )

        def finish(result):
            total_wall = time.perf_counter() - wall_started
            profile_timings["unattributed_python_and_control"] = max(
                0.0, total_wall - sum(profile_timings.values())
            )
            profile_timings["total"] = total_wall
            result["planning_profile"] = {
                "timing_seconds": dict(profile_timings),
                "counts": dict(profile_counts),
            }
            result["wall_duration_s"] = total_wall
            return result

        if predicted_lift_joint_positions is None:
            _, selected_lift, lift_ik_records = profile_call(
                "predicted_lift_ik",
                self.planner.solve_continuous_goal,
                joint_names,
                contact_joint_positions,
                lift_position,
                lift_quaternion,
            )
            predicted_lift_joints = (
                selected_lift[0].detach().cpu().numpy().astype(float).tolist()
                if selected_lift is not None
                else None
            )
        else:
            predicted_lift_joints = np.asarray(
                predicted_lift_joint_positions, dtype=np.float64
            ).tolist()
            selected_lift = predicted_lift_joints
            lift_ik_records = [
                {
                    "source": "reused_short_lift_validation_goal",
                    "joint_positions": predicted_lift_joints,
                }
            ]
            profile_counts["predicted_lift_ik_reused"] = 1
        attempts = []
        high_curvature_fallbacks = []
        if selected_lift is None:
            return finish({
                "trajectory": None,
                "release_trajectory": None,
                "release_segment": None,
                "selected_option": None,
                "attempts": attempts,
                "lift_ik_candidates": lift_ik_records,
                "status": "LIFT_IK_FAIL",
            })
        reference_lift_joints = np.asarray(
            predicted_lift_joints, dtype=np.float64
        )

        def cached_drop_joint_distance(option):
            selected = self.planner.nearest_cached_joint_candidate(
                joint_names,
                reference_lift_joints,
                option.get("predrop_joint_candidates", []),
            )
            if selected is None:
                selected = option.get("predrop_joint_positions")
            return (
                float(
                    np.linalg.norm(
                        np.asarray(selected, dtype=np.float64)
                        - reference_lift_joints
                    )
                )
                if selected is not None
                else float("inf")
            )

        for option in sorted(drop_options, key=lambda option: (
                not option.get("predrop_camera_clear", False), cached_drop_joint_distance(option))):
            elapsed = time.perf_counter() - wall_started
            if attempts and elapsed >= self.args.drop_plan_total_timeout:
                break
            option_predrop = tuple(option["predrop_position"])
            option_release = tuple(option["release_position"])
            option_quaternion = tuple(
                option.get("drop_quaternion_wxyz", drop_quaternion)
            )
            attempt_started = time.perf_counter()
            cached_predrop_goal = self.planner.nearest_cached_joint_candidate(
                joint_names,
                predicted_lift_joints,
                option.get("predrop_joint_candidates", []),
            )
            trajectory = profile_call(
                "predrop_interpolated_planning",
                self.planner.plan_pose_interpolated,
                joint_names,
                predicted_lift_joints,
                option_predrop,
                option_quaternion,
                minimum_duration_s=1.1,
                maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                selected_goal_positions=(
                    cached_predrop_goal
                    or option.get("predrop_joint_positions")
                ),
            )
            interpolated_efficiency = (
                profile_call(
                    "path_metrics",
                    self.planner.trajectory_tcp_path_efficiency,
                    trajectory,
                )
                if trajectory.success
                else None
            )
            interpolated_status = trajectory.status
            cartesian_line_status = None
            if (
                trajectory.success
                and interpolated_efficiency
                > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
            ):
                cartesian_line_status = "SKIPPED_HIGH_CURVATURE"
            elif not trajectory.success or interpolated_efficiency > 1.35:
                cartesian_line = profile_call(
                    "predrop_cartesian_fallback",
                    self.planner.plan_cartesian_line_interpolated,
                    joint_names,
                    predicted_lift_joints,
                    option_predrop,
                    option_quaternion,
                    minimum_duration_s=1.1,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                )
                cartesian_line_status = cartesian_line.status
                if cartesian_line.success:
                    trajectory = cartesian_line
                else:
                    continuous_trajectory = profile_call(
                        "predrop_trajopt_fallback",
                        self.planner.plan_pose_continuous,
                        joint_names,
                        predicted_lift_joints,
                        option_predrop,
                        option_quaternion,
                        max_attempts=self.args.drop_plan_attempts,
                        timeout=min(
                            self.args.drop_plan_timeout,
                            max(0.25, self.args.drop_plan_total_timeout - elapsed),
                        ),
                    )
                    # A collision-sampled minimum-jerk path is a valid fallback
                    # when neither a TCP line nor trajopt can improve the route.
                    if continuous_trajectory.success or not trajectory.success:
                        trajectory = continuous_trajectory
            final_efficiency = (
                profile_call(
                    "path_metrics",
                    self.planner.trajectory_tcp_path_efficiency,
                    trajectory,
                )
                if trajectory.success
                else None
            )
            # Interpolation can remain collision-free while folding the arm
            # through an execution-hostile branch. Ask MotionGen for a
            # continuous route before considering a geometric corridor; keep
            # it only when it materially shortens the physical TCP path.
            if (
                ACTIVE_SCENE_NAME == "conveyor"
                and trajectory.success
                and final_efficiency is not None
                and final_efficiency > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
            ):
                continuous_trajectory = profile_call(
                    "high_curvature_trajopt",
                    self.planner.plan_pose_continuous,
                    joint_names,
                    predicted_lift_joints,
                    option_predrop,
                    option_quaternion,
                    max_attempts=self.args.drop_plan_attempts,
                    timeout=min(
                        self.args.drop_plan_timeout,
                        max(0.25, self.args.drop_plan_total_timeout - elapsed),
                    ),
                )
                if continuous_trajectory.success:
                    continuous_efficiency = profile_call(
                        "path_metrics",
                        self.planner.trajectory_tcp_path_efficiency,
                        continuous_trajectory,
                    )
                    if continuous_efficiency < final_efficiency:
                        trajectory = continuous_trajectory
                        final_efficiency = continuous_efficiency
                        cartesian_line_status = "TRAJOPT_LOW_CURVATURE"
            trajectory, final_efficiency, corridor_route = (
                profile_call(
                    "overhead_corridor_check",
                    self._try_overhead_conveyor_corridor,
                    joint_names,
                    predicted_lift_joints,
                    option_predrop,
                    option_quaternion,
                    trajectory,
                    final_efficiency,
                    force=bool(option.get("force_overhead_corridor", False)),
                )
            )
            if corridor_route and corridor_route.get("selected"):
                cartesian_line_status = "OVERHEAD_CORRIDOR"
            release_trajectory = None
            release_segment = None
            release_candidates = []
            if trajectory.success:
                (
                    release_trajectory,
                    release_segment,
                    release_candidates,
                ) = profile_call(
                    "release_segment_planning",
                    self._plan_release_segment,
                    joint_names,
                    trajectory.selected_goal,
                    option_predrop,
                    option_release,
                    option_quaternion,
                )
            release_segment_acceptable = bool(
                release_trajectory and release_trajectory.success
            )
            retreat_trajectory = None
            retreat_planned_without_payload = False
            if release_segment_acceptable and ACTIVE_SCENE_NAME != "conveyor":
                # Keep the payload attached until Isaac opens the SurfaceGripper.
                # Bin and delivered-parcel obstacles are disabled inside the
                # egress planner, so the conservative payload does not prevent
                # preplanning the post-release vertical retreat.
                retreat_trajectory = profile_call(
                    "release_egress_planning",
                    self._plan_release_egress,
                    joint_names,
                    release_trajectory.selected_goal,
                    (
                        option_predrop[0],
                        option_predrop[1],
                        SCENE2_RELEASE_RETREAT_TCP_Z_M
                        if ACTIVE_SCENE_NAME == "conveyor"
                        else TRANSPORT_CLEARANCE_TCP_Z_M,
                    ),
                    option_quaternion,
                )
            planned_option = {
                **option,
                "drop_quaternion_wxyz": tuple(option_quaternion),
                "release_position": (
                    release_segment["release_position"]
                    if release_segment is not None
                    else list(option_release)
                ),
                "release_height_offset_m": (
                    release_segment["height_offset_m"]
                    if release_segment is not None
                    else None
                ),
            }
            attempts.append(
                {
                    **planned_option,
                    "planner_success": trajectory.success,
                    "planner_status": trajectory.status,
                    "interpolated_status": interpolated_status,
                    "cartesian_line_status": cartesian_line_status,
                    "interpolated_tcp_path_efficiency": interpolated_efficiency,
                    "final_tcp_path_efficiency": final_efficiency,
                    "overhead_corridor": corridor_route,
                    "wall_duration_s": time.perf_counter() - attempt_started,
                    "release_segment_success": bool(
                        release_segment and release_segment["success"]
                    ),
                    "release_segment_acceptable": release_segment_acceptable,
                    "release_segment_status": (
                        release_segment["status"]
                        if release_segment is not None
                        else ("NO_RELEASE_CANDIDATE" if trajectory.success
                              else "PREDROP_PLAN_FAILED")
                    ),
                    "release_height_candidates": release_candidates,
                    "retreat_segment_success": bool(
                        retreat_trajectory and retreat_trajectory.success
                    ),
                    "retreat_segment_status": (
                        retreat_trajectory.status
                        if retreat_trajectory is not None
                        else (
                            "DEFERRED_UNTIL_POST_DETACH"
                            if release_segment_acceptable
                            and ACTIVE_SCENE_NAME == "conveyor"
                            else "RELEASE_SEGMENT_FAILED"
                        )
                    ),
                    "retreat_planned_without_payload": retreat_planned_without_payload,
                }
            )
            if trajectory.success and release_segment_acceptable:
                result = {
                    "trajectory": trajectory,
                    "release_trajectory": release_trajectory,
                    "release_segment": release_segment,
                    "retreat_trajectory": retreat_trajectory,
                    "selected_option": planned_option,
                    "attempts": attempts,
                    "lift_ik_candidates": lift_ik_records,
                    "predicted_lift_joints": predicted_lift_joints,
                    "status": trajectory.status,
                    "wall_duration_s": time.perf_counter() - wall_started,
                }
                if (
                    final_efficiency is not None
                    and final_efficiency
                    <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
                ):
                    return finish(result)
                high_curvature_fallbacks.append((float(final_efficiency), result))
        if high_curvature_fallbacks:
            _, result = min(high_curvature_fallbacks, key=lambda item: item[0])
            result["attempts"] = attempts
            result["status"] = f"HIGH_CURVATURE_FALLBACK:{result['status']}"
            result["wall_duration_s"] = time.perf_counter() - wall_started
            return finish(result)
        return finish({
            "trajectory": None,
            "release_trajectory": None,
            "release_segment": None,
            "retreat_trajectory": None,
            "selected_option": None,
            "attempts": attempts,
            "lift_ik_candidates": lift_ik_records,
            "predicted_lift_joints": predicted_lift_joints,
            "status": attempts[-1]["planner_status"] if attempts else "NO_DROP_OPTIONS",
        })

    def _plan_drop_from_actual_lift(
        self,
        joint_names,
        joint_positions,
        quaternion,
        drop_options,
        fast_path_only=False,
        direct_release_only=False,
        loaded_prefix=None,
    ):
        """Retry drop planning from measured lift joints when prediction differs."""
        wall_started = time.perf_counter()
        attempts = []
        graph_recovery_count = 0
        high_curvature_fallbacks = []
        if (ACTIVE_SCENE_NAME == 'conveyor' and self.planner.robot_family == 'piper'
                and self.args.suction_ik_solver == 'analytic'
                and getattr(self.planner, '_attached_payload_box', None) is not None):
            from isaaclab_pipeline.extraction_routes import (
                payload_release_options, plan_direct_loaded_release, intermediate_release_height_options)
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
            drop_options = payload_release_options(
                [{'drop_quaternion_wxyz': tuple(quaternion), **option} for option in drop_options],
                self.planner._attached_payload_box, ACTIVE_STATIC_WORLD_CUBOIDS(),
                require_supported_center=True)
            direct = plan_direct_loaded_release(
                self.planner, joint_names, joint_positions,
                drop_options,
                self.planner._attached_payload_box['name'], self.args.interpolated_joint_speed,
                MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY,
                collision_positions=(lambda q: source_cubic_collision_samples(q,
                    interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural')))
                    if self.args.dynamics_timing else None,
                loaded_prefix=loaded_prefix.positions if loaded_prefix is not None else None,
                complete_check=(lambda drop: self._check_loaded_dynamics_geometry(loaded_prefix, drop))
                    if loaded_prefix is not None and self.args.dynamics_timing else None,
                complete_batch_check=(lambda drops: self._check_loaded_dynamics_geometry_batch(loaded_prefix,drops))
                    if (loaded_prefix is not None and self.args.dynamics_timing
                        and callable(getattr(self, '_check_loaded_dynamics_geometry_batch', None))) else None,
                complete_execution_only=bool(loaded_prefix is not None and self.args.dynamics_timing),
                interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'))
            if direct is None and drop_options and getattr(self, 'scene2_predrop_cache', None):
                from isaaclab_pipeline.geometry import cached_release_height_options
                higher = cached_release_height_options(drop_options[0], self.scene2_predrop_cache)
                higher = payload_release_options(
                    higher, self.planner._attached_payload_box, ACTIVE_STATIC_WORLD_CUBOIDS(),
                    require_supported_center=True)
                intermediate = intermediate_release_height_options(drop_options, higher)
                for release_options, policy in ((intermediate, 'checked_intermediate_height'),
                                                (higher, 'checked_cached_endpoint_fallback')):
                    if not release_options:
                        continue
                    direct = plan_direct_loaded_release(
                        self.planner, joint_names, joint_positions, release_options,
                        self.planner._attached_payload_box['name'], self.args.interpolated_joint_speed,
                        MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY,
                        collision_positions=(lambda q: source_cubic_collision_samples(q,
                            interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural')))
                            if self.args.dynamics_timing else None,
                        loaded_prefix=loaded_prefix.positions if loaded_prefix is not None else None,
                        complete_check=(lambda drop: self._check_loaded_dynamics_geometry(loaded_prefix, drop))
                            if loaded_prefix is not None and self.args.dynamics_timing else None,
                        complete_batch_check=(lambda drops: self._check_loaded_dynamics_geometry_batch(loaded_prefix,drops))
                            if (loaded_prefix is not None and self.args.dynamics_timing
                                and callable(getattr(self, '_check_loaded_dynamics_geometry_batch', None))) else None,
                        complete_execution_only=bool(loaded_prefix is not None and self.args.dynamics_timing),
                        interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'))
                    if direct is not None:
                        direct['direct_release_diagnostics']['height_policy'] = policy
                        break
            if direct is not None:
                direct['wall_duration_s'] = time.perf_counter()-wall_started
                return direct
            if direct_release_only:
                return {'trajectory': None, 'status': 'NO_DIRECT_PRECOMMIT_DELIVERY',
                        'attempts': [], 'wall_duration_s': time.perf_counter()-wall_started}
        actual_start_quaternion = None
        preserve_transport_roll = False
        if ACTIVE_SCENE_NAME == "conveyor":
            # The preceding transport raise has already selected a collision-
            # free upright wrist roll.  Retaining it avoids combining a full
            # roll about the suction axis with the long belt translation. The
            # latter was the source of the high-curvature paths rejected by
            # the attached-payload safety gate.
            _, actual_start_quaternion = self.planner.tcp_pose(
                joint_names, joint_positions
            )
            suction_axis = quat_wxyz_to_matrix(actual_start_quaternion) @ np.asarray(
                [1.0, 0.0, 0.0], dtype=np.float64
            )
            preserve_transport_roll = bool(
                float(np.dot(suction_axis, [0.0, 0.0, -1.0]))
                >= math.cos(math.radians(10.0))
            )
        reference_lift_joints = np.asarray(joint_positions, dtype=np.float64)

        def cached_drop_joint_distance(option):
            selected = self.planner.nearest_cached_joint_candidate(
                joint_names,
                reference_lift_joints,
                option.get("predrop_joint_candidates", []),
            )
            if selected is None:
                selected = option.get("predrop_joint_positions")
            return (
                float(
                    np.linalg.norm(
                        np.asarray(selected, dtype=np.float64)
                        - reference_lift_joints
                    )
                )
                if selected is not None
                else float("inf")
            )

        ranked_options = sorted(drop_options, key=lambda option: (
            not option.get("predrop_camera_clear", False), cached_drop_joint_distance(option)))
        options_to_try = ranked_options
        if fast_path_only:
            # Piper has a narrow wrist range, so equal placement cells with a
            # different suction-axis roll are materially different branches.
            # Try the reachable cached rolls in continuity order.
            options_to_try = []
            seen_cells = set()
            for option in ranked_options:
                cell_key = (
                    *tuple(
                        np.round(
                            np.asarray(
                                option["predrop_position"], dtype=np.float64
                            ),
                            decimals=4,
                        )
                    ),
                    int(option.get("drop_roll_index", -1)),
                )
                if cell_key in seen_cells:
                    continue
                seen_cells.add(cell_key)
                options_to_try.append(option)
                if len(options_to_try) == 8:
                    break
        for option in options_to_try:
            elapsed = time.perf_counter() - wall_started
            if attempts and elapsed >= self.args.drop_plan_total_timeout:
                break
            option_predrop = tuple(option["predrop_position"])
            option_release = tuple(option["release_position"])
            requested_quaternion = tuple(
                option.get("drop_quaternion_wxyz", quaternion)
            )
            option_preserves_transport_roll = preserve_transport_roll
            option_quaternion = (
                tuple(actual_start_quaternion)
                if option_preserves_transport_roll
                else requested_quaternion
            )
            attempt_started = time.perf_counter()
            cached_predrop_goal = self.planner.nearest_cached_joint_candidate(
                joint_names,
                joint_positions,
                option.get("predrop_joint_candidates", []),
            )
            selected_predrop_goal = (
                cached_predrop_goal or option.get("predrop_joint_positions")
            )
            if option_preserves_transport_roll:
                # Cached conveyor goals use the startup wrist roll.  Once a
                # carried parcel has reached an equivalent upright pose with
                # another roll, reusing that cached joint branch would rotate
                # the cup at predrop and make the fixed-attitude downstroke
                # start from the wrong orientation.
                roll_matched_candidates = self.planner.analytic_goal_candidates(
                    joint_names,
                    joint_positions,
                    option_predrop,
                    option_quaternion,
                )
                selected_predrop_goal = (
                    roll_matched_candidates[0]["joint_positions"]
                    if roll_matched_candidates
                    else None
                )
                if selected_predrop_goal is None:
                    # Piper's wrist limits are narrower than UR10's. Preserve
                    # the contact roll when it remains reachable; otherwise
                    # use the already cached upright placement branch and
                    # perform the required reorientation during free-space
                    # transport instead of invoking numerical IK.
                    option_preserves_transport_roll = False
                    option_quaternion = requested_quaternion
                    selected_predrop_goal = (
                        cached_predrop_goal
                        or option.get("predrop_joint_positions")
                    )
            batched_release_trajectory = None
            batched_collision_wall_s = 0.0
            if (
                ACTIVE_SCENE_NAME == "conveyor"
                and selected_predrop_goal is not None
                and (
                    fast_path_only
                    or (
                        self.planner.robot_family == "piper"
                        and self.args.suction_ik_solver == "analytic"
                    )
                )
            ):
                batch_started = time.perf_counter()
                batched_segments = self.planner.plan_joint_goal_segments_interpolated(
                    joint_names,
                    joint_positions,
                    [selected_predrop_goal],
                    [1.1],
                    [self.args.interpolated_joint_speed],
                    collision_sample_counts=[24],
                )
                batched_collision_wall_s = time.perf_counter() - batch_started
                if len(batched_segments) == 1 and batched_segments[0].success:
                    trajectory = batched_segments[0]
                    # Joint interpolation is sufficient for free-space transfer,
                    # but it can rotate the TCP between equal-orientation
                    # endpoints. Keep the complete release downstroke Cartesian;
                    # its reversed retreat then preserves the same cup attitude.
                    cartesian_release = self.planner.plan_cartesian_line_interpolated(
                        joint_names,
                        trajectory.selected_goal,
                        option_release,
                        option_quaternion,
                        minimum_duration_s=self.args.release_lower_duration,
                        maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                        sample_spacing_m=0.005,
                    )
                    if cartesian_release.success:
                        batched_release_trajectory = cartesian_release
            if batched_release_trajectory is not None:
                start_state_valid = True
                start_state_status = "BATCH_INTERPOLATED_COLLISION_FREE"
                start_state_overlaps = []
            else:
                start_state_valid, start_state_status = self.planner.check_state(
                    joint_names, joint_positions
                )
                start_state_overlaps = (
                    self.planner.self_collision_overlaps(
                        joint_names, joint_positions
                    )[:16]
                    if not start_state_valid
                    else []
                )
                trajectory = self.planner.plan_pose_interpolated(
                    joint_names,
                    joint_positions,
                    option_predrop,
                    option_quaternion,
                    minimum_duration_s=1.1,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                    allow_start_state_collision=True,
                    selected_goal_positions=selected_predrop_goal,
                    # A carried parcel magnifies the UR10 extended-elbow branch's
                    # tracking error. Record this branch for audit below, but
                    # retain the physically validated route when it tracks.
                )
            interpolated_efficiency = (
                self.planner.trajectory_tcp_path_efficiency(trajectory)
                if trajectory.success
                else None
            )
            interpolated_status = trajectory.status
            cartesian_line_status = None
            self_collision_route_rejected = (
                not trajectory.success
                and "INVALID_START_STATE_SELF_COLLISION" in str(interpolated_status)
            )
            if (
                not fast_path_only
                and
                trajectory.success
                and interpolated_efficiency
                > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
            ):
                cartesian_line = self.planner.plan_cartesian_line_interpolated(
                    joint_names,
                    joint_positions,
                    option_predrop,
                    option_quaternion,
                    minimum_duration_s=1.1,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                )
                cartesian_line_status = cartesian_line.status
                if cartesian_line.success:
                    cartesian_efficiency = self.planner.trajectory_tcp_path_efficiency(
                        cartesian_line
                    )
                    if cartesian_efficiency < interpolated_efficiency:
                        trajectory = cartesian_line
                        interpolated_efficiency = cartesian_efficiency
                        cartesian_line_status = "CARTESIAN_LOW_CURVATURE"
            elif (
                not fast_path_only
                and
                not self_collision_route_rejected
                and (not trajectory.success or interpolated_efficiency > 1.35)
            ):
                cartesian_line = self.planner.plan_cartesian_line_interpolated(
                    joint_names,
                    joint_positions,
                    option_predrop,
                    option_quaternion,
                    minimum_duration_s=1.1,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                )
                cartesian_line_status = cartesian_line.status
                if cartesian_line.success:
                    trajectory = cartesian_line
                else:
                    continuous_trajectory = self.planner.plan_pose_continuous(
                        joint_names,
                        joint_positions,
                        option_predrop,
                        option_quaternion,
                        max_attempts=self.args.drop_plan_attempts,
                        timeout=min(
                            self.args.drop_plan_timeout,
                            max(0.25, self.args.drop_plan_total_timeout - elapsed),
                        ),
                    )
                    if continuous_trajectory.success or not trajectory.success:
                        trajectory = continuous_trajectory
            final_efficiency = (
                self.planner.trajectory_tcp_path_efficiency(trajectory)
                if trajectory.success
                else None
            )
            if (
                not fast_path_only
                and
                ACTIVE_SCENE_NAME == "conveyor"
                and trajectory.success
                and final_efficiency is not None
                and final_efficiency > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
            ):
                continuous_trajectory = self.planner.plan_pose_continuous(
                    joint_names,
                    joint_positions,
                    option_predrop,
                    option_quaternion,
                    max_attempts=self.args.drop_plan_attempts,
                    timeout=min(
                        self.args.drop_plan_timeout,
                        max(0.25, self.args.drop_plan_total_timeout - elapsed),
                    ),
                )
                if continuous_trajectory.success:
                    continuous_efficiency = self.planner.trajectory_tcp_path_efficiency(
                        continuous_trajectory
                    )
                    if continuous_efficiency < final_efficiency:
                        trajectory = continuous_trajectory
                        final_efficiency = continuous_efficiency
                        cartesian_line_status = "TRAJOPT_LOW_CURVATURE"
            corridor_route = None
            if not fast_path_only:
                trajectory, final_efficiency, corridor_route = (
                    self._try_overhead_conveyor_corridor(
                        joint_names,
                        joint_positions,
                        option_predrop,
                        option_quaternion,
                        trajectory,
                        final_efficiency,
                        force=bool(option.get("force_overhead_corridor", False)),
                    )
                )
            if corridor_route and corridor_route.get("selected"):
                cartesian_line_status = "OVERHEAD_CORRIDOR"
            graph_recovery = None
            remaining_budget = self.args.drop_plan_total_timeout - (
                time.perf_counter() - wall_started
            )
            if (
                self.planner.robot_family == "piper"
                and not fast_path_only
                and not trajectory.success
                and start_state_valid
                and selected_predrop_goal is not None
                and graph_recovery_count < 2
                and remaining_budget >= 0.25
            ):
                # Keep the analytic endpoint; use a roadmap only to route the
                # loaded arm around the stack when direct trajopt is trapped.
                graph_recovery_count += 1
                graph_started = time.perf_counter()
                graph_plan = self.planner.plan_joint_positions(
                    joint_names, joint_positions, selected_predrop_goal,
                    max_attempts=self.args.drop_plan_attempts,
                    timeout=min(self.args.drop_plan_timeout, remaining_budget),
                    enable_graph=True,
                )
                graph_recovery = {
                    "success": graph_plan.success,
                    "status": graph_plan.status,
                    "wall_s": time.perf_counter() - graph_started,
                    "endpoint_source": "analytic_ik",
                }
                if graph_plan.success:
                    trajectory = graph_plan
                    final_efficiency = self.planner.trajectory_tcp_path_efficiency(trajectory)
            elbow_singularity_margin_rad = None
            elbow_singularity_rejected = False
            if trajectory.success and ACTIVE_SCENE_NAME == "conveyor":
                elbow_index = tuple(joint_names).index("joint3")
                elbow_singularity_margin_rad = float(
                    np.min(np.abs(np.atleast_2d(trajectory.positions)[:, elbow_index]))
                )
                # This is diagnostic only. Some validated Scene 2 transfers
                # cross the extended-elbow configuration; PhysX tracking and
                # the final physical placement test remain the safety gate.
                elbow_singularity_rejected = False
            release_trajectory = None
            release_segment = None
            release_candidates = []
            if trajectory.success and batched_release_trajectory is not None:
                release_trajectory = batched_release_trajectory
                release_segment = {
                    "release_position": list(option_release),
                    "height_offset_m": 0.0,
                    "success": True,
                    "acceptable": True,
                    "status": batched_release_trajectory.status,
                    "sample_count": len(
                        np.atleast_2d(batched_release_trajectory.positions)
                    ),
                    "distance_m": float(
                        np.linalg.norm(
                            np.asarray(option_predrop, dtype=np.float64)
                            - np.asarray(option_release, dtype=np.float64)
                        )
                    ),
                    "support_contact_exemption": False,
                    "temporarily_disabled_obstacles": [],
                    "batched_with_predrop": True,
                    "batched_collision_wall_s": batched_collision_wall_s,
                }
                release_candidates = [release_segment]
            elif trajectory.success:
                (
                    release_trajectory,
                    release_segment,
                    release_candidates,
                ) = self._plan_release_segment(
                    joint_names,
                    trajectory.selected_goal,
                    option_predrop,
                    option_release,
                    option_quaternion,
                )
            release_segment_acceptable = bool(
                release_trajectory and release_trajectory.success
            )
            retreat_trajectory = None
            retreat_planned_without_payload = False
            if release_segment_acceptable and ACTIVE_SCENE_NAME != "conveyor":
                retreat_trajectory = self._plan_release_egress(
                    joint_names,
                    release_trajectory.selected_goal,
                    (
                        option_predrop[0],
                        option_predrop[1],
                        SCENE2_RELEASE_RETREAT_TCP_Z_M
                        if ACTIVE_SCENE_NAME == "conveyor"
                        else TRANSPORT_CLEARANCE_TCP_Z_M,
                    ),
                    option_quaternion,
                )
            planned_option = {
                **option,
                "release_position": (
                    release_segment["release_position"]
                    if release_segment is not None
                    else list(option_release)
                ),
                "release_height_offset_m": (
                    release_segment["height_offset_m"]
                    if release_segment is not None
                    else None
                ),
            }
            attempts.append(
                {
                    **planned_option,
                    "planner_success": trajectory.success,
                    "planner_status": trajectory.status,
                    "requested_drop_quaternion_wxyz": requested_quaternion,
                    "preserved_transport_roll": option_preserves_transport_roll,
                    "start_state_valid": start_state_valid,
                    "start_state_status": start_state_status,
                    "start_state_self_collision_overlaps": start_state_overlaps,
                    "interpolated_status": interpolated_status,
                    "self_collision_route_rejected": self_collision_route_rejected,
                    "elbow_singularity_margin_rad": elbow_singularity_margin_rad,
                    "elbow_singularity_rejected": elbow_singularity_rejected,
                    "cartesian_line_status": cartesian_line_status,
                    "batched_predrop_release_collision_wall_s": (
                        batched_collision_wall_s
                    ),
                    "batched_predrop_release_used": bool(
                        batched_release_trajectory is not None
                    ),
                    "interpolated_tcp_path_efficiency": interpolated_efficiency,
                    "final_tcp_path_efficiency": final_efficiency,
                    "overhead_corridor": corridor_route,
                    "graph_recovery": graph_recovery,
                    "wall_duration_s": time.perf_counter() - attempt_started,
                    "release_segment_success": bool(
                        release_segment and release_segment["success"]
                    ),
                    "release_segment_acceptable": release_segment_acceptable,
                    "release_segment_status": (
                        release_segment["status"]
                        if release_segment is not None
                        else ("NO_RELEASE_CANDIDATE" if trajectory.success
                              else "PREDROP_PLAN_FAILED")
                    ),
                    "release_height_candidates": release_candidates,
                    "retreat_segment_success": bool(
                        retreat_trajectory and retreat_trajectory.success
                    ),
                    "retreat_segment_status": (
                        retreat_trajectory.status
                        if retreat_trajectory is not None
                        else (
                            "DEFERRED_UNTIL_POST_DETACH"
                            if release_segment_acceptable
                            and ACTIVE_SCENE_NAME == "conveyor"
                            else "RELEASE_SEGMENT_FAILED"
                        )
                    ),
                    "retreat_planned_without_payload": retreat_planned_without_payload,
                }
            )
            if (
                trajectory.success
                and release_segment_acceptable
            ):
                result = {
                    "trajectory": trajectory,
                    "release_trajectory": release_trajectory,
                    "release_segment": release_segment,
                    "retreat_trajectory": retreat_trajectory,
                    "selected_option": planned_option,
                    "attempts": attempts,
                    "lift_ik_candidates": [],
                    "status": trajectory.status,
                    "wall_duration_s": time.perf_counter() - wall_started,
                }
                if (
                    final_efficiency is not None
                    and final_efficiency
                    <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY
                ):
                    return result
                high_curvature_fallbacks.append((float(final_efficiency), result))
        if high_curvature_fallbacks:
            _, result = min(high_curvature_fallbacks, key=lambda item: item[0])
            result["attempts"] = attempts
            result["status"] = f"HIGH_CURVATURE_FALLBACK:{result['status']}"
            result["wall_duration_s"] = time.perf_counter() - wall_started
            return result
        return {
            "trajectory": None,
            "release_trajectory": None,
            "release_segment": None,
            "retreat_trajectory": None,
            "selected_option": None,
            "attempts": attempts,
            "lift_ik_candidates": [],
            "status": attempts[-1]["planner_status"] if attempts else "NO_DROP_OPTIONS",
            "wall_duration_s": time.perf_counter() - wall_started,
        }

    def _await_planner_while_rendering(self, future, stage, step_hook=None):
        """Keep PhysX and the viewport responsive if planning outlasts overlap motion."""
        wait_started = time.perf_counter()
        wait_steps = 0
        if not future.done():
            joint_position = self.robot.data.joint_pos[:, self.arm_joint_ids].clone()
            self.robot.set_joint_position_target(
                joint_position, joint_ids=self.arm_joint_ids
            )
            self.robot.set_joint_velocity_target(
                torch.zeros_like(joint_position), joint_ids=self.arm_joint_ids
            )
        while not future.done():
            self.active_stage = stage
            if step_hook is not None:
                step_hook()
            self._step(render=True)
            wait_steps += 1
        wall_duration = time.perf_counter() - wait_started
        self.stage_timings.append(
            {
                "stage": stage,
                "category": "planner_wait_with_render",
                "wall_duration_s": wall_duration,
                "simulation_duration_s": wait_steps * self.dt,
                "steps": wait_steps,
                "ok": True,
            }
        )
        return future.result(), wall_duration, wait_steps

    def _select_plan_after_checked_release_departure(
        self,
        candidates,
        boxes,
        joint_names,
        joint_positions,
        required_candidate_source_index,
        required_roll_index,
    ):
        """Plan beyond a checked release departure without a stale parcel OBB."""
        released_name = getattr(self.planner, "release_departure_obstacle", None)
        if released_name is None:
            return self.select_plan(
                candidates,
                boxes,
                joint_names,
                joint_positions,
                required_candidate_source_index,
                required_roll_index,
            )
        self.planner.set_obstacle_states([(released_name, False)])
        self.planner.release_departure_obstacle = None
        try:
            return self.select_plan(
                candidates,
                boxes,
                joint_names,
                joint_positions,
                required_candidate_source_index,
                required_roll_index,
            )
        finally:
            self.planner.release_departure_obstacle = released_name
            self.planner.set_obstacle_states([(released_name, True)])

    def _candidate_transit(self, candidates, boxes, joint_names, joint_positions,
                           prepared_selected=None, require_complete=False):
        if prepared_selected is not None:
            return None, None, None, joint_positions, {"enabled": False, "mode": "lookahead_full_plan_reused"}
        overlap_transit = None
        selected_transit_candidate = None
        selected_transit_roll_index = None
        planning_joint_positions = joint_positions
        overlap_record = {
            "enabled": False,
            "mode": "stationary_planning",
            "target_tcp_m": None,
        }
        if ACTIVE_SCENE_NAME == "conveyor":
            transit_execution_boxes = [
                box
                for box in self.parcel_boxes()
                if box["name"] not in self.robot_released_parcels
            ]
            transit_ranking_candidates = candidates
            if self.planner.robot_family == "piper":
                from isaaclab_pipeline.candidate_reachability import reachable_candidate_ids
                reachable_ids = reachable_candidate_ids(candidates, joint_positions)
                transit_ranking_candidates = [item for item in candidates
                    if item.source_index in reachable_ids and item.normal_quality >= .65]
            transit_ranking = rank_scene2_candidates(
                transit_ranking_candidates, boxes, transit_execution_boxes,
                len(boxes) if self.planner.robot_family == "piper" else SCENE2_PACKAGE_FALLBACK_LIMIT,
                len(transit_ranking_candidates) if self.planner.robot_family == "piper" else 5,
            )
            transit_candidates = transit_ranking["ordered_candidates"]
            transit_required_target = transit_ranking[
                "required_target_by_candidate"
            ]
        else:
            transit_candidates = candidates
            transit_required_target = {}
        if (
            ACTIVE_SCENE_NAME == "conveyor"
            and transit_candidates
            and prepared_selected is None
            and not self.args.return_home_between_picks
            and not self.args.disable_perception_transit
        ):
            transit_planning_started = time.perf_counter()
            # Keep package priority, but prepare a bounded fallback for every
            # visible package. Full lookahead validation still exhausts the
            # highest package first; a lower package is considered only when
            # the higher package has no complete contact/lift/delivery chain.
            from isaaclab_pipeline.lookahead import bounded_candidates_per_target
            transit_batch_candidates = bounded_candidates_per_target(
                transit_candidates,
                transit_required_target,
                per_target_limit=5,
            )
            transit_pose_goals = [
                (candidate_rank, item, roll_index, quaternion)
                for candidate_rank, item in enumerate(transit_batch_candidates)
                for roll_index, quaternion in enumerate(item.orientations_wxyz)
            ]
            if (
                self.planner.robot_family == "piper"
                and self.args.suction_ik_solver == "analytic"
            ):
                transit_contact_positions = [
                    np.asarray(item.contact_m, dtype=np.float64)
                    + np.asarray(item.normal, dtype=np.float64)
                    * SCENE2_RGBD_CONTACT_CLEARANCE_M
                    for _, item, _, _ in transit_pose_goals
                ]
                # Use the same live collision association as select_plan.
                # SAM instance names may not exist in the collision world.
                transit_groups = {}
                for index, (_, item, _, _) in enumerate(transit_pose_goals):
                    actual_target, _ = associate_candidate_to_obb(
                        item, transit_execution_boxes,
                        max_surface_distance_m=(0.070 if not boxes else 0.060),
                    )
                    collision_name = self.planner_world_collision_names.get(actual_target)
                    if collision_name is not None:
                        transit_groups.setdefault(collision_name, []).append(index)
                transit_pose_solutions = [{"success": False} for _ in transit_pose_goals]
                for collision_name, indices in transit_groups.items():
                    transit_prefilter_obstacles = tuple(dict.fromkeys(
                        [collision_name, *self.contact_approach_obstacle_names()]))
                    self.planner.set_obstacle_states(
                        [(name, False) for name in transit_prefilter_obstacles])
                    try:
                        solutions = self.planner.analytic_batch_continuous_goal_pairs(
                            joint_names, joint_positions,
                            [transit_pose_goals[i][1].pregrasp_m for i in indices],
                            [transit_pose_goals[i][3] for i in indices],
                            [transit_contact_positions[i] for i in indices],
                            [transit_pose_goals[i][3] for i in indices],
                            fallback_to_numerical=False,
                        )
                        for i, solution in zip(indices, solutions):
                            transit_pose_solutions[i] = solution
                    finally:
                        self.planner.set_obstacle_states(
                            [(name, True) for name in transit_prefilter_obstacles])
            else:
                transit_pose_solutions = self.planner.batch_pose_solutions(
                    joint_names,
                    joint_positions,
                    [item.pregrasp_m for _, item, _, _ in transit_pose_goals],
                    [quaternion for _, _, _, quaternion in transit_pose_goals],
                )
            ranked_transit_goals = sorted(
                (
                    (*goal, record)
                    for goal, record in zip(
                        transit_pose_goals, transit_pose_solutions
                    )
                    if record["success"]
                ),
                key=lambda item: (
                    item[0],
                    float(item[4].get('execution_time_score',
                                     item[4].get("continuity_cost", float("inf")))),
                    item[2],
                ),
            )
            transit_roll_attempts = []
            for (
                candidate_rank,
                transit_candidate,
                transit_roll_index,
                transit_quaternion,
                transit_roll_record,
            ) in ranked_transit_goals[:8]:
                superseded = getattr(self, 'lookahead_search_superseded', None)
                if superseded is not None and superseded():
                    break
                transit_target = np.asarray(
                    transit_candidate.pregrasp_m, dtype=np.float64
                )
                if (
                    self.planner.robot_family == "piper"
                    and self.args.suction_ik_solver == "analytic"
                ):
                    transit_plan = (
                        self.planner.plan_joint_goal_candidates_interpolated(
                            joint_names,
                            joint_positions,
                            [
                                item["joint_positions"]
                                for item in transit_roll_record.get(
                                    "pair_candidates", [transit_roll_record]
                                )
                            ],
                            minimum_duration_s=max(
                                0.0, float(self.args.perception_transit_seconds)
                            ),
                            maximum_joint_speed_rad_s=(
                                self.args.interpolated_joint_speed
                            ),
                        )
                    )
                else:
                    transit_plan = self.planner.plan_pose_interpolated(
                        joint_names,
                        joint_positions,
                        transit_target,
                        transit_quaternion,
                        minimum_duration_s=max(
                            0.0, float(self.args.perception_transit_seconds)
                        ),
                        maximum_joint_speed_rad_s=(
                            self.args.interpolated_joint_speed
                        ),
                        selected_goal_positions=transit_roll_record[
                            "joint_positions"
                        ],
                    )
                transit_attempt = {
                    "candidate_rank": int(candidate_rank),
                    "candidate_source_index": int(
                        transit_candidate.source_index
                    ),
                    "candidate_score": float(transit_candidate.score),
                    "roll_index": int(transit_roll_index),
                    "continuity_cost": float(
                        transit_roll_record.get("continuity_cost", float("inf"))
                    ),
                    "planner_success": bool(transit_plan.success),
                    "planner_status": transit_plan.status,
                }
                if transit_plan.success:
                    transit_geometry = self.planner.trajectory_tcp_path_geometry(
                        transit_plan
                    )
                    transit_attempt["tcp_path_geometry"] = transit_geometry
                    if (
                        transit_geometry["path_length_m"]
                        <= MAX_OVERLAP_TRANSIT_TCP_PATH_M
                    ):
                        continuation = self.validate_transit_extraction(
                            transit_plan, transit_candidate, transit_quaternion,
                            transit_execution_boxes)
                        transit_attempt["extraction_precheck"] = continuation
                        if not continuation["success"]:
                            refresh = getattr(self, 'lookahead_refresh_progress', None)
                            if refresh is not None:
                                refresh('first_extraction_precheck_failed')
                            transit_roll_attempts.append(transit_attempt)
                            continue
                        if (require_complete or getattr(self, "validate_full_transit_before_departure", False)
                                or (self.planner.robot_family == 'piper'
                                    and self.args.piper_precommit_delivery)):
                            # ``transit_plan`` has already passed the monotonic
                            # contact-exit check against the released parcel.
                            # That parcel starts moving downstream as this leg
                            # executes, so its release-time OBB is stale for the
                            # remaining path from the verified-clear endpoint.
                            selection = self._select_plan_after_checked_release_departure(
                                candidates,
                                boxes,
                                joint_names,
                                transit_plan.selected_goal,
                                transit_candidate.source_index,
                                transit_roll_index,
                            )
                            complete = bool(selection[0] is not None and selection[3] is not None
                                and selection[3].success and selection[4] is not None and selection[4].success)
                            transit_attempt["complete_plan_validated"] = complete
                            if not complete:
                                refresh = getattr(self, 'lookahead_refresh_progress', None)
                                if refresh is not None:
                                    refresh('first_complete_candidate_failed')
                                transit_roll_attempts.append(transit_attempt)
                                continue
                            self.lookahead_full_selection = selection
                        overlap_transit = transit_plan
                        selected_transit_candidate = transit_candidate
                        selected_transit_roll_index = transit_roll_index
                        transit_roll_attempts.append(transit_attempt)
                        break
                transit_roll_attempts.append(transit_attempt)
            overlap_record.update(
                {
                    "mode": "package_batch_candidate_continuation",
                    "target_tcp_m": (
                        np.asarray(
                            selected_transit_candidate.pregrasp_m,
                            dtype=np.float64,
                        )
                        if selected_transit_candidate is not None
                        else np.asarray(
                            transit_batch_candidates[0].pregrasp_m,
                            dtype=np.float64,
                        )
                    ),
                    "batch_candidate_count": len(transit_batch_candidates),
                    "batch_pose_count": len(transit_pose_goals),
                    "candidate_score": (
                        float(selected_transit_candidate.score)
                        if selected_transit_candidate is not None
                        else None
                    ),
                    "candidate_source_index": (
                        int(selected_transit_candidate.source_index)
                        if selected_transit_candidate is not None
                        else None
                    ),
                    "selected_roll_index": selected_transit_roll_index,
                    "roll_attempts": transit_roll_attempts,
                    "enabled": bool(
                        overlap_transit is not None and overlap_transit.success
                    ),
                    "planner_status": (
                        overlap_transit.status
                        if overlap_transit is not None
                        else "NO_DIRECT_AXIAL_ROLL"
                    ),
                    "planning_wall_duration_s": (
                        time.perf_counter() - transit_planning_started
                    ),
                }
            )
            if overlap_transit is not None:
                overlap_geometry = self.planner.trajectory_tcp_path_geometry(
                    overlap_transit
                )
                overlap_record["tcp_path_geometry"] = overlap_geometry
                planning_joint_positions = np.asarray(
                    overlap_transit.selected_goal, dtype=np.float64
                )

        return (overlap_transit, selected_transit_candidate, selected_transit_roll_index,
                planning_joint_positions, overlap_record)

    def suction_candidates(self, predictions, camera_position_b):
        normal_metrics = self.prediction_normal_metrics or {}
        # Piper's compact wrist has narrow continuous-IK bands near the top of
        # the slope. These are axial rotations around the same suction normal,
        # so eight rolls improve branch coverage without changing the contact
        # direction or loosening the collision checks.
        orientation_roll_count = (
            8
            if (
                self.planner.robot_family == "piper"
                and self.args.suction_ik_solver == "analytic"
            )
            else 4
        )
        candidates = filter_suction_candidates(
            predictions,
            camera_position_b,
            PICKUP_MIN_B,
            PICKUP_MAX_B,
            blacklisted_points=self.blacklist,
            # A compact slope pile can place several high-scoring, visible
            # points on the same upper parcel while every associated approach
            # is blocked by a neighboring package. Search a broader bounded
            # set in Scene 2; each candidate still requires a collision-free
            # cuRobo approach and the physical SurfaceGripper contact check.
            # Select the highest RGB-D package only after candidate geometry
            # is built. Keep enough NMS points that a lower Diffusion score
            # on that package is not discarded before the object constraint.
            max_candidates=len(predictions) if ACTIVE_SCENE_NAME == "conveyor" else 20,
            pregrasp_offset_m=(
                SCENE2_PREGRASP_OFFSET_M
                if ACTIVE_SCENE_NAME == "conveyor"
                else 0.12
            ),
            contact_clearance_m=(
                SCENE2_RGBD_CONTACT_CLEARANCE_M
                if ACTIVE_SCENE_NAME == "conveyor"
                else SURFACE_GRIPPER_CLEARANCE_M
                - (EE_TO_SUCTION_TCP_M - EE_TO_SURFACE_GRIPPER_M)
            ),
            normal_quality=normal_metrics.get("quality"),
            normal_curvature=normal_metrics.get("curvature"),
            normal_residual_mm=normal_metrics.get("residual_mm"),
            orientation_roll_count=orientation_roll_count,
        )
        return candidates

    def attempt_one_pick(self, cycle_index, cycle_dir, predictions, camera_position_b):
        boxes = self.perceived_boxes
        candidate_future = getattr(self, 'next_pick_future', None)
        prepared_candidates = (
            candidate_future.result()
            if candidate_future is not None and candidate_future.done() and not self.blacklist
            else None
        )
        candidate_geometry_reused = bool(
            prepared_candidates is not None
            and prepared_candidates.get('cycle') == cycle_index
            and 'candidates' in prepared_candidates
        )
        candidates = (prepared_candidates['candidates'] if candidate_geometry_reused
                      else self.suction_candidates(predictions, camera_position_b))
        if not candidates:
            write_json(cycle_dir / "ik_diagnostics.json", {"candidate_count": 0})
            self.write_suction_diagnostics(
                cycle_dir, candidates, result="no_geometric_suction"
            )
            return False, "no_geometric_suction"

        joint_names, joint_positions = self.joint_state()
        joint_targets = (
            self.robot.data.joint_pos_target[0, self.arm_joint_ids]
            .detach()
            .cpu()
            .numpy()
        )
        joint_velocities = (
            self.robot.data.joint_vel[0, self.arm_joint_ids].detach().cpu().numpy()
        )
        diagnostics = {
            "candidate_count": len(candidates),
            "joint_names": joint_names,
            "measured_joint_positions": joint_positions,
            "joint_position_targets": joint_targets,
            "measured_joint_velocities": joint_velocities,
            "extra_ik_probes_enabled": self.args.record_ik_diagnostics,
        }
        if self.args.record_ik_diagnostics:
            self.planner.update_world([])
            current_tcp_position, current_tcp_quaternion = self.planner.tcp_pose(
                joint_names, joint_positions
            )
            current_state_valid, current_state_status = self.planner.check_state(
                joint_names, joint_positions
            )
            home_tcp_position, home_tcp_quaternion = self.planner.tcp_pose(
                joint_names, HOME_JOINTS
            )
            home_state_valid, home_state_status = self.planner.check_state(
                joint_names, HOME_JOINTS
            )
            home_self_collision_overlaps = self.planner.self_collision_overlaps(
                joint_names, HOME_JOINTS
            )
            _, home_selected, home_records = self.planner.solve_continuous_goal(
                joint_names,
                HOME_JOINTS,
                home_tcp_position,
                home_tcp_quaternion,
            )
            _, current_selected, current_records = self.planner.solve_continuous_goal(
                joint_names,
                joint_positions,
                current_tcp_position,
                current_tcp_quaternion,
            )
            _, empty_selected, empty_records = self.planner.solve_continuous_goal(
                joint_names,
                joint_positions,
                candidates[0].pregrasp_m,
                candidates[0].orientations_wxyz[0],
            )
            diagnostics.update(
                {
                    "current_state_valid": current_state_valid,
                    "current_state_status": current_state_status,
                    "current_tcp_position": current_tcp_position,
                    "current_tcp_quaternion_wxyz": current_tcp_quaternion,
                    "current_tcp_ik_candidates": len(current_records),
                    "current_tcp_ik_success": current_selected is not None,
                    "home_state_valid": home_state_valid,
                    "home_state_status": home_state_status,
                    "home_self_collision_overlaps": home_self_collision_overlaps,
                    "home_tcp_ik_candidates": len(home_records),
                    "home_tcp_ik_success": home_selected is not None,
                    "first_candidate_pregrasp": candidates[0].pregrasp_m,
                    "first_candidate_quaternion_wxyz": candidates[0].orientations_wxyz[0],
                    "first_candidate_empty_world_ik_candidates": len(empty_records),
                    "first_candidate_empty_world_ik_success": empty_selected is not None,
                }
            )
        write_json(cycle_dir / "ik_diagnostics.json", diagnostics)
        cycle_world = self.planner_world()
        self.planner.update_world(cycle_world)
        if self.planner.robot_family == 'piper':
            release_context = getattr(self, 'next_pick_context', None) or {}
            release_target = (
                release_context.get('target')
                if (release_context.get('cycle') == cycle_index
                    and release_context.get('departure_mode') == 'direct_next_pick'
                    and release_context.get('target') in self.robot_released_parcels
                    and float(self.gripper.state[0]) == -1.)
                else None)
            # Failed lookahead must retain the same checked contact-exit
            # policy as successful lookahead, not retry an invalid start for
            # every IK branch. The released parcel is never globally disabled.
            self.planner.release_departure_obstacle = getattr(
                self, 'planner_world_collision_names', {}).get(release_target)
        write_json(cycle_dir / "planner_world.json", {
            "source": "simulation_collision_sync_only",
            "cuboids": cycle_world,
            "collision_names": getattr(self, "planner_world_collision_names", {}),
            "joint_names": joint_names,
            "joint_positions": joint_positions,
        })
        if ACTIVE_SCENE_NAME == "conveyor":
            planning_start_valid, planning_start_status = self.planner.check_state(
                joint_names, joint_positions
            )
            planning_start_recovery = {
                "required": not planning_start_valid,
                "initial_state_valid": planning_start_valid,
                "initial_state_status": planning_start_status,
                "ok": planning_start_valid,
            }
            pending_direct_release = bool(
                self.planner.robot_family == "piper"
                and getattr(self.planner, 'release_departure_obstacle', None) is not None
                and float(self.gripper.state[0]) == -1.0)
            if not planning_start_valid and not pending_direct_release:
                if self.planner.robot_family == "piper":
                    recovered = self.recover_piper_camera_clearance(cycle_dir)
                    planning_start_recovery.update({
                        "ok": recovered, "mode": "checked_local_withdrawal_only",
                        "requires_rgbd_recapture": recovered,
                    })
                    write_json(cycle_dir / "planning_start_recovery.json", planning_start_recovery)
                    return False, "perception_recovery_required" if recovered else "no_feasible_suction"
                start_tcp_position, start_tcp_quaternion = self.planner.tcp_pose(
                    joint_names, joint_positions
                )
                recovery_target = np.asarray(
                    start_tcp_position, dtype=np.float64
                ).copy()
                recovery_target[0] = min(float(recovery_target[0]), 0.42)
                recovery_target[1] = -0.36
                recovery_target[2] = max(
                    float(recovery_target[2]), SCENE2_ESCAPE_TCP_Z_M
                )
                recovery_ok = self.move_tcp_recovery(
                    "planning_start_clearance_escape",
                    recovery_target,
                    start_tcp_quaternion,
                    timeout=8.0,
                    position_tolerance=0.02,
                    minimum_duration_s=1.2,
                )
                joint_names, joint_positions = self.joint_state()
                self.planner.update_world(self.planner_world())
                recovered_state_valid, recovered_state_status = (
                    self.planner.check_state(joint_names, joint_positions)
                )
                planning_start_recovery.update(
                    {
                        "target_tcp_m": recovery_target,
                        "controller_ok": recovery_ok,
                        "recovered_state_valid": recovered_state_valid,
                        "recovered_state_status": recovered_state_status,
                        "ok": bool(recovery_ok and recovered_state_valid),
                    }
                )
            write_json(
                cycle_dir / "planning_start_recovery.json",
                planning_start_recovery,
            )
        prepared_selected = None
        departure_repair = None
        handoff_validation_wall_s = 0.
        handoff_validation_geometry = None
        future = getattr(self, "next_pick_future", None)
        if future is not None:
            from isaaclab_pipeline.lookahead import stationary_pickup_snapshot
            lookahead_wait_steps = 0
            if future.done():
                prepared = future.result()
            else:
                prepared, _, lookahead_wait_steps = self._await_planner_while_rendering(
                    future, "lookahead_endpoint_wait"
                )
            self.next_pick_future = None
            if lookahead_wait_steps > 0 and ACTIVE_SCENE_NAME == 'conveyor':
                # The hold advances gravity/conveyor physics. Do not search or
                # validate against pre-wait collision poses of released parcels.
                moved_boxes = changed_scene2_collision_boxes(self.parcel_boxes(),
                    self.planner_world_collision_names, self.planner_world_collision_boxes)
                if moved_boxes:
                    self.planner.update_obstacle_poses(moved_boxes)
                    self.planner_world_collision_boxes.update({box['name']:box for box in moved_boxes})
                write_json(cycle_dir/'lookahead_collision_pose_refresh.json', {
                    'wait_steps':lookahead_wait_steps, 'boxes':moved_boxes,
                    'source':'live_collision_sync_after_physics_wait',
                    'grasp_inputs_changed':False})
            if prepared.get('input_frame_dir') is not None:
                from isaaclab_pipeline.lookahead import publish_refreshed_frame
                publish_refreshed_frame(prepared['input_frame_dir'], cycle_dir, planning_only=True)
            # Planner waiting may advance physics under gravity. Validate and
            # repair the approach from the state after that wait, not its start.
            joint_names, joint_positions = self.joint_state()
            selected_plan = prepared["selected"]
            release_joint_error = float(
                np.max(
                    np.abs(
                        np.asarray(joint_positions)
                        - prepared["release_joints"]
                    )
                )
            )
            pickup_scene_unchanged = stationary_pickup_snapshot(
                prepared["actual_boxes"],
                self.parcel_boxes(),
                self.robot_released_parcels,
            )
            matches = bool(prepared["cycle"] == cycle_index and selected_plan[0] is not None
                and selected_plan[3] is not None and selected_plan[3].success
                and selected_plan[3].positions is not None
                and release_joint_error <= .04
                and pickup_scene_unchanged)
            if matches:
                handoff_validation_started = time.perf_counter()
                complete_fit = bool(self.args.dynamics_timing and selected_plan[4] is not None)
                handoff_validation_geometry = 'complete_executable_curve' if complete_fit else 'waypoints'
                positions = np.asarray(selected_plan[3].positions).copy()
                command_reference = None
                if (complete_fit and self.planner.robot_family == 'piper'
                        and release_joint_error > .005
                        and tuple(selected_plan[3].joint_names) == tuple(joint_names)):
                    from isaaclab_pipeline.command_continuity import continuous_reference_snapshot
                    command_reference = continuous_reference_snapshot(joint_names, positions,
                        joint_positions,
                        self.robot.data.joint_pos_target[0, self.arm_joint_ids].detach().cpu().numpy(),
                        self.robot.data.joint_vel_target[0, self.arm_joint_ids].detach().cpu().numpy())
                # Keep an unchanged actuator reference only after proving its
                # complete nominal curve and actual lead-in below.
                keep_nominal_start = release_joint_error <= .005 or command_reference is not None
                if not keep_nominal_start:
                    positions[0] = np.asarray(joint_positions)
                if not complete_fit:
                    # Legacy timing executes the waypoints. Dynamics timing
                    # instead proves the full cubic/contact/lead-in below.
                    validation_positions = (
                        np.vstack([joint_positions,
                                   .5 * (np.asarray(joint_positions) + positions[0]), positions])
                        if keep_nominal_start else positions)
                    self.planner.set_obstacle_states([(selected_plan[1], False)])
                    try:
                        matches = bool(all(self.planner.check_states(joint_names, validation_positions)))
                        if not matches and float(self.gripper.state[0]) == -1.0:
                            released_name = self.planner_world_collision_names.get(self.next_pick_context["target"])
                            departure = self.planner.check_release_departure(joint_names, validation_positions, released_name)
                            matches = bool(departure["passed"])
                            write_json(cycle_dir / "release_departure_collision.json", departure)
                            if (not matches and self.planner.robot_family == 'piper'
                                    and tuple(selected_plan[3].joint_names) == tuple(joint_names)):
                                repair_started = time.perf_counter()
                                repaired = self.planner.plan_release_departure_to_goal(
                                    joint_names, joint_positions, selected_plan[3].positions[-1],
                                    released_name, self.args.interpolated_joint_speed,
                                    selected_plan[3].interpolation_dt)
                                departure_repair = {
                                    'accepted': bool(repaired.success), 'status': repaired.status,
                                    'wall_s': time.perf_counter() - repair_started,
                                    'preserves_selected_grasp_and_contact': True}
                                if repaired.success:
                                    selected_plan = tuple([*selected_plan[:3], repaired, *selected_plan[4:]])
                                    positions = repaired.positions
                                    matches = True
                    finally:
                        self.planner.set_obstacle_states([(selected_plan[1], True)])
                if matches:
                    selected_plan[3].positions = positions
                    if complete_fit:
                        released_name = self.planner_world_collision_names.get(self.next_pick_context['target'])
                        checked, curve_report = self.planner.checked_complete_approach(
                            selected_plan[3], selected_plan[4], released_name,
                            tuple(dict.fromkeys((selected_plan[1], *self.contact_approach_obstacle_names()))),
                            getattr(self.args, 'piper_dynamics_interpolation', 'pchip'),
                            measured_start=joint_positions, speed=self.args.interpolated_joint_speed)
                        write_json(cycle_dir / 'approach_curve_handoff.json', curve_report)
                        matches = checked is not None
                        if matches:
                            if command_reference is not None:
                                from isaaclab_pipeline.command_continuity import bind_checked_reference
                                checked.command_start_reference = bind_checked_reference(
                                    command_reference,
                                    np.vstack([checked.positions, selected_plan[4].positions[1:]]),
                                    curve_report)
                            selected_plan = tuple([*selected_plan[:3], checked, *selected_plan[4:]])
                handoff_validation_wall_s = time.perf_counter()-handoff_validation_started
            if matches:
                prepared_selected = selected_plan
            write_json(cycle_dir / "lookahead_handoff.json", {
                "accepted": matches, "cycle": prepared["cycle"], "planning_wall_s": prepared["wall_s"],
                "candidate_geometry_reused": candidate_geometry_reused,
                "measured_start_joint_error_rad": release_joint_error,
                "pickup_scene_unchanged": pickup_scene_unchanged,
                "departure_repair": departure_repair,
                "validation_geometry": handoff_validation_geometry,
                "validation_wall_s": handoff_validation_wall_s,
            })
        self.lookahead_full_selection = None
        if (prepared_selected is None and self.planner.robot_family == 'piper'
                and self.args.piper_precommit_delivery):
            context = getattr(self, 'next_pick_context', None) or {}
            previous_target = context.get('target')
            released_obstacle = getattr(self, 'planner_world_collision_names', {}).get(previous_target)
            self.preflight_release_reference = (
                {'obstacle': released_obstacle, 'joint_names': tuple(joint_names),
                 'release_joints': np.asarray(joint_positions).copy()}
                if previous_target in self.robot_released_parcels and released_obstacle
                else None)
        checked_fallback = bool(cycle_index > 0 and self.planner.robot_family == 'piper'
                                and prepared_selected is None)
        transit_prepare_started = time.perf_counter()
        if checked_fallback:
            # The background search did not supply an executable chain. Search
            # once from the measured state, not once per speculative arrival.
            fallback_selection = self.select_plan(candidates, boxes, joint_names, joint_positions)
            complete_fallback = bool(fallback_selection[0] is not None
                and fallback_selection[3] is not None and fallback_selection[3].success
                and fallback_selection[4] is not None and fallback_selection[4].success)
            prepared_selected = (fallback_selection if complete_fallback
                else (None, None, None, None, None, fallback_selection[5]))
            overlap_transit = selected_transit_candidate = selected_transit_roll_index = None
            planning_joint_positions = joint_positions
            overlap_record = dict(enabled=False, mode='fallback_full_search_from_measured_state',
                complete_plan_validated=complete_fallback)
        else:
            (overlap_transit, selected_transit_candidate, selected_transit_roll_index,
             planning_joint_positions, overlap_record) = self._candidate_transit(
                 candidates, boxes, joint_names, joint_positions, prepared_selected)
        self.stage_timings.append({
            'stage': 'candidate_transit_preparation', 'category': 'synchronous_planning',
            'cycle': cycle_index, 'wall_duration_s': time.perf_counter() - transit_prepare_started,
            'simulation_duration_s': 0., 'steps': 0,
            'complete_fallback_required': checked_fallback,
            'full_selection_reused': (prepared_selected is not None
                                      or self.lookahead_full_selection is not None)})
        if ((cycle_index == 0 or self.args.piper_precommit_delivery
                or self.lookahead_full_selection is not None)
                and self.planner.robot_family == 'piper'
                and prepared_selected is None and overlap_transit is not None
                and overlap_transit.success):
            initial_plan_started = time.perf_counter()
            initial_selected = self.lookahead_full_selection
            if initial_selected is None:
                initial_selected = self.select_plan(
                    candidates, boxes, joint_names, planning_joint_positions,
                    selected_transit_candidate.source_index, selected_transit_roll_index)
            if (initial_selected[0] is not None and initial_selected[3] is not None
                    and initial_selected[3].success and initial_selected[4] is not None
                    and initial_selected[4].success):
                from isaaclab_pipeline.lookahead import redundant_stationary_continuation
                merged_selection = list(initial_selected)
                merged_selection[3] = (
                    overlap_transit
                    if redundant_stationary_continuation(
                        overlap_transit.positions[-1], initial_selected[3].positions)
                    else self._concatenate_trajectories(
                        'INITIAL_CHECKED_APPROACH', overlap_transit, initial_selected[3]))
                if merged_selection[3].success:
                    prepared_selected = tuple(merged_selection)
                    overlap_transit = None
                    overlap_record.update(enabled=False, mode=(
                        'fallback_checked_approach_merged' if checked_fallback
                        else 'initial_checked_approach_merged'))
            self.stage_timings.append({
                'stage': 'initial_approach_preparation', 'category': 'synchronous_planning',
                'wall_duration_s': time.perf_counter() - initial_plan_started,
                'simulation_duration_s': 0., 'steps': 0,
                'ok': prepared_selected is not None})
        planning_future = None

        suction_planning_started = time.perf_counter()
        def submit_suction_planning():
            nonlocal planning_future
            if planning_future is None:
                if prepared_selected is not None:
                    from concurrent.futures import Future
                    planning_future = Future()
                    planning_future.set_result(prepared_selected)
                    return
                planning_future = self.planner_executor.submit(
                    self.select_plan,
                    candidates,
                    boxes,
                    joint_names,
                    planning_joint_positions,
                    (
                        selected_transit_candidate.source_index
                        if selected_transit_candidate is not None
                        else None
                    ),
                    selected_transit_roll_index,
                )

        overlap_execution_ok = False
        if overlap_transit is not None and overlap_transit.success:
            overlap_execution_ok = self.execute_trajectory(
                "next_candidate_planning_transit",
                overlap_transit,
                cycle_dir,
                minimum_duration_s=self.args.perception_transit_seconds,
                settle_steps=10,
                playback_start_hook=submit_suction_planning,
            )
            overlap_record["execution_ok"] = overlap_execution_ok
        else:
            submit_suction_planning()
        write_json(cycle_dir / "suction_planning_overlap.json", overlap_record)
        if not overlap_execution_ok and overlap_record["enabled"]:
            # The query was seeded from the planned transit endpoint. A failed
            # playback can leave a materially different start state, so do
            # not execute a stale approach trajectory.
            discarded_plan, _, _ = self._await_planner_while_rendering(
                planning_future, "suction_planner_discard_wait"
            )
            write_json(
                cycle_dir / "discarded_planning_attempts.json",
                discarded_plan[5],
            )
            actual_joint_names, actual_joint_positions = self.joint_state()
            planning_future = self.planner_executor.submit(
                self.select_plan,
                candidates,
                boxes,
                actual_joint_names,
                actual_joint_positions,
                selected_transit_candidate.source_index if selected_transit_candidate is not None else None,
                selected_transit_roll_index,
            )
        selected, suction_wait_wall, suction_wait_steps = (
            self._await_planner_while_rendering(
                planning_future, "suction_planner_wait"
            )
        )
        suction_planning_wall = time.perf_counter() - suction_planning_started
        self.stage_timings.append(
            {
                "stage": "suction_planning",
                "category": "planning_with_render",
                "wall_duration_s": suction_planning_wall,
                "simulation_duration_s": suction_wait_steps * self.dt,
                "steps": suction_wait_steps,
                "render_pump_wall_s": suction_wait_wall,
                "ok": selected[0] is not None,
            }
        )
        (
            candidate,
            target_name,
            quaternion,
            pregrasp_plan,
            selected_contact_plan,
            planning_attempts,
        ) = selected
        write_json(cycle_dir / "planning_attempts.json", planning_attempts)
        if candidate is None:
            if overlap_execution_ok:
                # No contact/payload change has happened: withdraw over the
                # checked approach, not through a fixed side waypoint.
                names, actual = self.joint_state()
                reversed_positions = overlap_transit.positions[::-1].copy()
                reversed_positions[0] = actual
                reverse_ok = bool(all(self.planner.check_states(names, reversed_positions)))
                if reverse_ok:
                    reverse_ok = self.execute_trajectory(
                        "uncommitted_approach_withdrawal",
                        PlannedTrajectory(True, "CHECKED_APPROACH_REVERSAL", tuple(names),
                            positions=reversed_positions,
                            velocities=np.gradient(reversed_positions, overlap_transit.interpolation_dt, axis=0),
                            selected_goal=reversed_positions[-1],
                            interpolation_dt=overlap_transit.interpolation_dt), cycle_dir)
                write_json(cycle_dir / "uncommitted_approach_withdrawal.json", {"ok": reverse_ok})
            self.write_suction_diagnostics(
                cycle_dir, candidates, result="no_feasible_suction"
            )
            return False, "no_feasible_suction"
        selected_planning_attempt = next(
            (
                attempt
                for attempt in reversed(planning_attempts)
                if attempt.get("selected")
                and int(attempt.get("candidate", -1))
                == int(candidate.source_index)
            ),
            {},
        )
        planned_lift_height_m = float(
            selected_planning_attempt.get("planned_lift_height_m")
            or LIFT_HEIGHT_M
        )
        planned_lift_delta_value = selected_planning_attempt.get(
            "planned_lift_delta_m"
        )
        if planned_lift_delta_value is None:
            planned_lift_delta_value = (
                np.asarray(candidate.normal, dtype=np.float64)
                * planned_lift_height_m
            )
        planned_lift_delta_m = np.asarray(
            planned_lift_delta_value, dtype=np.float64
        )
        planned_lift_height_m = float(np.linalg.norm(planned_lift_delta_m))
        minimum_physical_lift_m = MIN_ACCEPTED_PHYSICAL_LIFT_M
        before_positions = (
            self.parcels.data.object_link_pos_w[0].detach().cpu().numpy().copy()
        )
        selection_record = {
            "candidate": asdict(candidate),
            "target": target_name,
            "target_source": "sam3_rgbd_obb",
            "actual_sim_target": None,
            "tcp_quaternion_wxyz": quaternion,
            "planned_lift_height_m": planned_lift_height_m,
            "planned_lift_delta_m": planned_lift_delta_m,
            "minimum_physical_lift_m": minimum_physical_lift_m,
            "physical_lift_measurement_tolerance_m": (
                PHYSICAL_LIFT_MEASUREMENT_TOLERANCE_M
            ),
        }
        write_json(cycle_dir / "selected_suction.json", selection_record)
        self.write_suction_diagnostics(
            cycle_dir, candidates, selected=candidate, target=target_name
        )
        speculative_route_future = None
        checked_route = getattr(selected_contact_plan, 'prepared_loaded_route', None)
        if checked_route is not None:
            from concurrent.futures import Future
            speculative_route_future = Future()
            speculative_route_future.set_result({**checked_route, 'hint_stage': 'initial'})
            if (getattr(self.args, 'piper_refine_precommit', False)
                    and self.args.piper_loaded_route_hints and self.lookahead_planner is not None):
                from threading import Event
                from isaaclab_pipeline.lookahead import ProgressiveLoadedHint
                consumed = Event()
                refined = self.lookahead_executor.submit(self.refine_scene2_checked_route_hint,
                    copy.deepcopy(cycle_world), selected_contact_plan.joint_names,
                    selected_contact_plan.selected_goal.copy(), copy.deepcopy(checked_route), consumed.is_set)
                speculative_route_future = ProgressiveLoadedHint(refined, speculative_route_future, consumed)
        if (speculative_route_future is None
                and self.planner.robot_family == 'piper' and self.lookahead_planner is not None
                and self.args.piper_loaded_route_hints
                and self.args.suction_ik_solver == 'analytic'
                and self.args.piper_control_mode == 'acceleration'
                and selected_contact_plan is not None and selected_contact_plan.success):
            target_box = self.planner_world_collision_boxes.get(target_name)
            if target_box is not None:
                from concurrent.futures import Future
                from threading import Event
                from isaaclab_pipeline.lookahead import ProgressiveLoadedHint, loaded_hint_completion_summary
                from isaaclab_pipeline.motion_profiles import joint_travel_time_hint
                initial_route_future = Future()
                initial_consumed = Event()
                def publish_initial_hint(result):
                    initial_route_future.set_result(result)
                    if self.args.record_dynamics:
                        write_json(cycle_dir / 'initial_loaded_hint_completion.json', {
                            'completed_at': time.time(), 'result': loaded_hint_completion_summary(result),
                            'diagnostic_only': True, 'awaited_by_controller': False})
                released_motion = {
                    'obstacle_names': [self.planner_world_collision_names[name]
                        for name in self.robot_released_parcels
                        if name in self.planner_world_collision_names],
                    'velocity_m_s': (SCENE2_ROBOT_ROTATION_W.T @ np.array(
                        [SCENE2_CONVEYOR_ADVANCE_SPEED_M_S, 0., 0.])).tolist(),
                    'horizon_s': joint_travel_time_hint(joint_positions,
                        selected_contact_plan.selected_goal, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.)),
                    'scope': 'speculative_hint_only_actual_world_rechecked_after_attachment'}
                final_route_future = self.lookahead_executor.submit(
                    self.prepare_scene2_loaded_route_hint, copy.deepcopy(cycle_world),
                    selected_contact_plan.joint_names, selected_contact_plan.selected_goal.copy(),
                    target_name, copy.deepcopy(target_box), candidate.normal,
                    np.asarray(planned_lift_delta_m).copy(), released_motion,
                    initial_hint_callback=publish_initial_hint,
                    refinement_stop_requested=initial_consumed.is_set)
                speculative_route_future = ProgressiveLoadedHint(
                    final_route_future, initial_route_future, initial_consumed)
        if speculative_route_future is not None and self.args.record_dynamics:
            def record_loaded_hint_completion(done):
                from isaaclab_pipeline.lookahead import loaded_hint_completion_summary
                try:
                    result = loaded_hint_completion_summary(done.result())
                except Exception as exc:
                    result = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
                write_json(cycle_dir / 'loaded_hint_completion.json', {
                    'completed_at': time.time(), 'result': result,
                    'diagnostic_only': True, 'awaited_by_controller': False})
            speculative_route_future.add_done_callback(record_loaded_hint_completion)

        pregrasp_already_reached = False
        pregrasp_transition = {
            "mode": "execute_planned_pregrasp",
            "skipped_zero_motion_trajectory": False,
        }
        if (
            ACTIVE_SCENE_NAME == "conveyor"
            and pregrasp_plan.selected_goal is not None
        ):
            measured_joint_names, measured_joint_positions = self.joint_state()
            measured_tcp_position, measured_tcp_quaternion = self.planner.tcp_pose(
                measured_joint_names, measured_joint_positions
            )
            joint_error = float(
                np.max(
                    np.abs(
                        np.asarray(measured_joint_positions, dtype=np.float64)
                        - np.asarray(pregrasp_plan.selected_goal, dtype=np.float64)
                    )
                )
            )
            position_error = float(
                np.linalg.norm(
                    np.asarray(measured_tcp_position, dtype=np.float64)
                    - np.asarray(candidate.pregrasp_m, dtype=np.float64)
                )
            )
            quaternion_dot = float(
                abs(
                    np.dot(
                        np.asarray(measured_tcp_quaternion, dtype=np.float64),
                        np.asarray(quaternion, dtype=np.float64),
                    )
                )
            )
            orientation_error = float(
                2.0 * math.acos(np.clip(quaternion_dot, -1.0, 1.0))
            )
            state_valid, state_status = self.planner.check_state(
                measured_joint_names, measured_joint_positions
            )
            pregrasp_already_reached = bool(
                state_valid
                and joint_error <= 0.02
                and position_error <= 0.008
                and orientation_error <= 0.04
            )
            pregrasp_transition.update(
                {
                    "mode": (
                        "measured_goal_already_reached"
                        if pregrasp_already_reached
                        else "execute_planned_pregrasp"
                    ),
                    "skipped_zero_motion_trajectory": pregrasp_already_reached,
                    "joint_error_rad": joint_error,
                    "position_error_m": position_error,
                    "orientation_error_rad": orientation_error,
                    "state_valid": state_valid,
                    "state_status": state_status,
                    "thresholds": {
                        "joint_error_rad": 0.02,
                        "position_error_m": 0.008,
                        "orientation_error_rad": 0.04,
                    },
                }
            )
        contact_plan = selected_contact_plan
        contact_plan_executed = False
        contact_plan_attempted = False
        approach_contact_merged = False
        approach_contact_played = False
        # Standalone/replanned contact must use the same vacuum feedback as
        # the merged approach; it has no pregrasp prefix, so start at index 0.
        contact_feedback_kwargs = {}
        if ACTIVE_SCENE_NAME == "conveyor" and self.planner.robot_family == "piper":
            contact_feedback_kwargs = {
                "waypoint_events": [{
                    "name": "contact_vacuum_start", "waypoint_index": 0,
                    "callback": self.start_contact_vacuum,
                }],
                "completion_condition": lambda: self.contact_attachment_reached(candidate),
            }
        pregrasp_path_length_m = None
        pregrasp_joint_path_span_rad = None
        pregrasp_covered_by_transit = False
        if (
            ACTIVE_SCENE_NAME == "conveyor"
            and contact_plan is not None
            and contact_plan.success
            and pregrasp_plan.success
        ):
            pregrasp_path_length_m = float(
                self.planner.trajectory_tcp_path_geometry(pregrasp_plan)[
                    "path_length_m"
                ]
            )
            pregrasp_positions = np.atleast_2d(
                np.asarray(pregrasp_plan.positions, dtype=np.float64)
            )
            pregrasp_joint_path_span_rad = float(
                np.max(np.abs(pregrasp_positions[-1] - pregrasp_positions[0]))
            )
            pregrasp_covered_by_transit = bool(
                pregrasp_path_length_m <= 0.03
                and pregrasp_joint_path_span_rad <= 0.04
            )
            pregrasp_transition.update(
                {
                    "planned_tcp_path_length_m": pregrasp_path_length_m,
                    "planned_joint_path_span_rad": pregrasp_joint_path_span_rad,
                    "covered_by_planning_transit": pregrasp_covered_by_transit,
                }
            )
        write_json(cycle_dir / "pregrasp_transition.json", pregrasp_transition)
        if pregrasp_already_reached:
            self.stage_timings.append(
                {
                    "stage": "pregrasp_already_reached",
                    "category": "measured_state_zero_motion_skip",
                    "wall_duration_s": 0.0,
                    "simulation_duration_s": 0.0,
                    "steps": 0,
                    "ok": True,
                }
            )
        elif (
            ACTIVE_SCENE_NAME == "conveyor"
            and contact_plan is not None
            and contact_plan.success
        ):
            contact_boundary = (
                0
                if pregrasp_covered_by_transit
                else len(np.atleast_2d(pregrasp_plan.positions)) - 1
            )
            approach_plan = (
                contact_plan
                if pregrasp_covered_by_transit
                else self._concatenate_trajectories(
                    "PREGRASP_AND_RGBD_CONTACT",
                    pregrasp_plan,
                    contact_plan,
                )
            )
            if approach_plan.success:
                approach_plan.prepared_approach_timing = pregrasp_plan.prepared_approach_timing
                approach_plan.prepared_dynamics = pregrasp_plan.prepared_dynamics
                approach_plan.command_start_reference = pregrasp_plan.command_start_reference
                approach_contact_played = True
                contact_plan_attempted = True
                approach_phases = []
                if not pregrasp_covered_by_transit:
                    approach_phases.append(
                        {
                            "stage": "pregrasp",
                            "waypoint_index": 0,
                        }
                    )
                approach_phases.append(
                    {
                        "stage": "contact_rgbd_merged",
                        "waypoint_index": contact_boundary,
                        "minimum_duration_s": CONTACT_APPROACH_MIN_DURATION_S,
                    }
                )
                approach_contact_merged = self.execute_trajectory(
                    "approach_contact",
                    approach_plan,
                    cycle_dir,
                    dynamics_contact_obstacles=tuple(dict.fromkeys((target_name, *self.contact_approach_obstacle_names()))),
                    settle_steps=(60 if self.planner.robot_family == "piper" else 0),
                    joint_tracking_tolerance_rad=(
                        CONTACT_APPROACH_JOINT_TOLERANCE_RAD
                        if self.planner.robot_family == "piper"
                        else 0.025
                    ),
                    motion_phases=approach_phases,
                    waypoint_events=([{
                        "name": "contact_vacuum_start", "waypoint_index": contact_boundary,
                        "callback": self.start_contact_vacuum,
                    }] if self.planner.robot_family == "piper" else None),
                    completion_condition=(lambda: self.contact_attachment_reached(candidate))
                    if self.planner.robot_family == "piper" else None,
                    accept_physical_contact_stop=(
                        self.planner.robot_family == "piper"
                    ),
                )
                if self.planner.robot_family == "piper":
                    self.gripper.set_grippers_command(torch.tensor([0.0], dtype=torch.float32))
                contact_plan_executed = approach_contact_merged
        if (
            not pregrasp_already_reached
            and not approach_contact_played
            and not self.execute_trajectory("pregrasp", pregrasp_plan, cycle_dir)
        ):
            return False, "pregrasp_tracking_failed"
        if ACTIVE_SCENE_NAME == "conveyor":
            # Keep deployment contact independent of simulator scene queries:
            # Diffusion-Suction's RGB-D point and normal define the complete
            # terminal approach. SurfaceGripper state is checked later only as
            # the simulated equivalent of hardware vacuum feedback.
            rgbd_contact_tcp = np.asarray(candidate.contact_m, dtype=np.float64) + (
                np.asarray(candidate.normal, dtype=np.float64)
                * SCENE2_RGBD_CONTACT_CLEARANCE_M
            )
            if (
                not approach_contact_played
                and contact_plan is not None
                and contact_plan.success
            ):
                contact_plan_attempted = True
                contact_plan_executed = self.execute_trajectory(
                    "contact_rgbd_merged",
                    contact_plan,
                    cycle_dir,
                    **contact_feedback_kwargs,
                    dynamics_contact_obstacles=tuple(dict.fromkeys((target_name, *self.contact_approach_obstacle_names()))),
                    minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                    settle_steps=(60 if self.planner.robot_family == "piper" else 0),
                    joint_tracking_tolerance_rad=(
                        CONTACT_APPROACH_JOINT_TOLERANCE_RAD
                        if self.planner.robot_family == "piper"
                        else 0.025
                    ),
                    accept_physical_contact_stop=(
                        self.planner.robot_family == "piper"
                    ),
                )
            if not approach_contact_played and not contact_plan_attempted:
                contact_joint_names, contact_joint_positions = self.joint_state()
                contact_support_obstacles = self.contact_approach_obstacle_names()
                self.planner.enable_obstacle(target_name, False)
                for name in contact_support_obstacles:
                    self.planner.enable_obstacle(name, False)
                try:
                    contact_plan = self.planner.plan_cartesian_line_interpolated(
                        contact_joint_names,
                        contact_joint_positions,
                        rgbd_contact_tcp,
                        quaternion,
                        minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                        maximum_joint_speed_rad_s=min(
                            CONTACT_REFINE_MAX_JOINT_SPEED_RAD_S,
                            self.args.interpolated_joint_speed,
                        ),
                        sample_spacing_m=0.005,
                    )
                finally:
                    self.planner.enable_obstacle(target_name, True)
                    for name in contact_support_obstacles:
                        self.planner.enable_obstacle(name, True)
                if contact_plan.success:
                    contact_plan_attempted = True
                    contact_plan_executed = self.execute_trajectory(
                        "contact_rgbd_merged",
                        contact_plan,
                        cycle_dir,
                        **contact_feedback_kwargs,
                        dynamics_contact_obstacles=(target_name, *contact_support_obstacles),
                        minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                        settle_steps=(60 if self.planner.robot_family == "piper" else 0),
                        joint_tracking_tolerance_rad=(
                            CONTACT_APPROACH_JOINT_TOLERANCE_RAD
                            if self.planner.robot_family == "piper"
                            else 0.025
                        ),
                        accept_physical_contact_stop=(
                            self.planner.robot_family == "piper"
                        ),
                    )
            contact_controller_ok = bool(contact_plan_executed)
        elif contact_plan is not None:
            contact_plan_executed = self.execute_trajectory(
                "contact_planned",
                contact_plan,
                cycle_dir,
                **contact_feedback_kwargs,
                dynamics_contact_obstacles=(target_name,),
                minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                settle_steps=150,
                joint_tracking_tolerance_rad=CONTACT_APPROACH_JOINT_TOLERANCE_RAD,
                accept_physical_contact_stop=(
                    self.planner.robot_family == "piper"
                ),
            )
            contact_controller_ok = contact_plan_executed
        else:
            # A fallback candidate has a collision-checked pregrasp but no
            # exact terminal IK. Do not first issue a long open-loop command
            # to the RGB-D contact point: inspect the real PhysX ray from the
            # stable pregrasp pose and let the guarded refinement below make
            # only the required millimetre-scale advances.
            contact_controller_ok = False
        # Sloped parcels can make the final DLS segment settle against a
        # neighboring package before reaching its pose tolerance. Keep the
        # target package disabled in cuRobo and retry the same short segment
        # with collision-sampled IK rather than accepting a loose contact.
        if not contact_controller_ok and not contact_plan_attempted:
            contact_joint_names, contact_joint_positions = self.joint_state()
            self.planner.enable_obstacle(target_name, False)
            try:
                if ACTIVE_SCENE_NAME == "conveyor":
                    contact_plan = self.planner.plan_cartesian_line_interpolated(
                        contact_joint_names,
                        contact_joint_positions,
                        candidate.tcp_contact_m,
                        quaternion,
                        minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                        maximum_joint_speed_rad_s=min(
                            0.65, self.args.interpolated_joint_speed
                        ),
                        sample_spacing_m=0.005,
                    )
                else:
                    contact_plan = self.planner.plan_pose_interpolated(
                        contact_joint_names,
                        contact_joint_positions,
                        candidate.tcp_contact_m,
                        quaternion,
                        minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                        maximum_joint_speed_rad_s=min(
                            0.65, self.args.interpolated_joint_speed
                        ),
                        collision_sample_count=32,
                    )
            finally:
                self.planner.enable_obstacle(target_name, True)
            if contact_plan.success:
                contact_plan_attempted = True
                contact_plan_executed = self.execute_trajectory(
                    "contact_planned",
                    contact_plan,
                    cycle_dir,
                    **contact_feedback_kwargs,
                    dynamics_contact_obstacles=(target_name,),
                    minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S,
                    settle_steps=150,
                    joint_tracking_tolerance_rad=CONTACT_APPROACH_JOINT_TOLERANCE_RAD,
                    accept_physical_contact_stop=(
                        self.planner.robot_family == "piper"
                    ),
                )
                contact_controller_ok = contact_plan_executed
        if contact_feedback_kwargs and not approach_contact_played:
            self.gripper.set_grippers_command(torch.tensor([0.0], dtype=torch.float32))
        tip_position, ee_position, ee_quaternion = self.surface_gripper_tip_pose()
        initial_tip_position = tip_position.copy()
        contact = np.asarray(candidate.contact_m)
        normal = np.asarray(candidate.normal)
        contact_delta = tip_position - contact
        if ACTIVE_SCENE_NAME == "conveyor":
            mapped_actual_target = next(
                (
                    actual_name
                    for actual_name, collision_name in getattr(
                        self, "planner_world_collision_names", {}
                    ).items()
                    if collision_name == target_name
                ),
                None,
            )
            direct_actual_target, _ = associate_candidate_to_obb(
                candidate,
                [
                    box
                    for box in self.parcel_boxes()
                    if box["name"] not in self.robot_released_parcels
                ],
                max_surface_distance_m=0.060,
            )
            initial_actual_target = direct_actual_target or mapped_actual_target
            initial_raycast = {
                "control_source": "not_used_scene2_rgbd_deployment",
                "forward": {
                    "hit": False,
                    "distance_m": None,
                    "rigid_body": "",
                    "collision": "",
                    "ignored_robot_hits": 0,
                },
                "reverse": {
                    "hit": False,
                    "distance_m": None,
                    "rigid_body": "",
                    "collision": "",
                    "ignored_robot_hits": 0,
                },
            }
            initial_forward_raycast = initial_raycast["forward"]
            initial_raycast_target_match = initial_actual_target is not None
            initial_raycast_refinable = False
            initial_raycast_in_gripper_range = False
        else:
            initial_raycast = self.surface_gripper_raycast(
                tip_position, ee_quaternion
            )
            initial_forward_raycast = initial_raycast["forward"]
            initial_actual_target = Path(
                initial_forward_raycast["rigid_body"]
            ).name.lower()
            initial_raycast_target_match = (
                initial_actual_target in self.parcels.object_names
            )
            initial_raycast_refinable = bool(
                initial_forward_raycast["hit"]
                and initial_raycast_target_match
                and initial_forward_raycast["distance_m"]
                <= CONTACT_RAYCAST_REFINE_MAX_DISTANCE_M
            )
            initial_raycast_in_gripper_range = bool(
                initial_forward_raycast["hit"]
                and initial_raycast_target_match
                and initial_forward_raycast["distance_m"]
                <= SURFACE_GRIPPER_MAX_DISTANCE_M
            )
        merged_contact_accepted = bool(
            ACTIVE_SCENE_NAME == "conveyor"
            and contact_plan_executed
            and initial_actual_target is not None
        )
        guarded_physical_contact_stop = bool(
            ACTIVE_SCENE_NAME == "conveyor"
            and (approach_contact_played or contact_plan_attempted)
            and initial_actual_target is not None
            and abs(float(np.dot(contact_delta, normal)))
            <= SURFACE_GRIPPER_MAX_NORMAL_CLEARANCE_M
            and float(np.linalg.norm(contact_delta)) <= 0.020
        )
        if guarded_physical_contact_stop:
            # A stiff position drive cannot converge to an IK endpoint that is
            # a few millimetres inside the rendered/collision surface. Treat the
            # bounded residual as expected contact; SurfaceGripper feedback and
            # the measured physical lift remain the acceptance criteria.
            contact_controller_ok = True
            merged_contact_accepted = True
        if (
            not contact_controller_ok
            and np.linalg.norm(contact_delta) > 0.020
            and not initial_raycast_refinable
        ):
            self.blacklist.append(candidate.contact_m)
            self.move_tcp_recovery("contact_retreat", candidate.pregrasp_m, quaternion)
            return False, "contact_dls_failed"
        initial_normal_clearance = float(np.dot(contact_delta, normal))
        ee_rotation = quat_wxyz_to_matrix(ee_quaternion)
        actual_tcp = ee_position + ee_rotation @ np.asarray(
            [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
        )
        corrected_tcp = actual_tcp.copy()
        refine_controller_ok = True
        refinement_source = None
        refinement_steps = []
        surface_refine_target_m = (
            SCENE2_SURFACE_GRIPPER_VISUAL_TARGET_M
            if ACTIVE_SCENE_NAME == "conveyor"
            else SURFACE_GRIPPER_REFINE_TARGET_M
        )
        if (
            not merged_contact_accepted
            and
            initial_raycast_refinable
            and (
                not initial_raycast_in_gripper_range
                or ACTIVE_SCENE_NAME == "conveyor"
            )
            and initial_forward_raycast["distance_m"]
            > surface_refine_target_m + 0.0005
        ):
            tool_axis = ee_rotation @ np.asarray([1.0, 0.0, 0.0])
            corrected_tcp = actual_tcp + tool_axis * (
                initial_forward_raycast["distance_m"]
                - surface_refine_target_m
            )
            refinement_source = "surface_raycast"
        elif (
            ACTIVE_SCENE_NAME != "conveyor"
            and
            not initial_raycast_in_gripper_range
            and initial_normal_clearance > SURFACE_GRIPPER_CLEARANCE_M + 0.0005
        ):
            corrected_tcp = actual_tcp - normal * (
                initial_normal_clearance - SURFACE_GRIPPER_CLEARANCE_M
            )
            refinement_source = "predicted_contact"
        refine_plan = None
        refine_plan_executed = False
        if refinement_source is not None:
            # Use one monotonic, collision-sampled advance from the measured
            # pose. Repeated 1 mm DLS commands reset the Cartesian controller
            # on every step and visibly reverse the wrist as PhysX settles.
            refine_joint_names, refine_joint_positions = self.joint_state()
            contact_support_obstacles = self.lift_contact_obstacle_names()
            self.planner.enable_obstacle(target_name, False)
            for name in contact_support_obstacles:
                self.planner.enable_obstacle(name, False)
            try:
                refine_plan = self.planner.plan_pose_interpolated(
                    refine_joint_names,
                    refine_joint_positions,
                    corrected_tcp,
                    quaternion,
                    minimum_duration_s=CONTACT_REFINE_MIN_DURATION_S,
                    maximum_joint_speed_rad_s=min(
                        CONTACT_REFINE_MAX_JOINT_SPEED_RAD_S,
                        self.args.interpolated_joint_speed,
                    ),
                )
            finally:
                self.planner.enable_obstacle(target_name, True)
                for name in contact_support_obstacles:
                    self.planner.enable_obstacle(name, True)
            if refine_plan.success:
                refine_plan_executed = self.execute_trajectory(
                    "contact_refine_planned",
                    refine_plan,
                    cycle_dir,
                    minimum_duration_s=CONTACT_REFINE_MIN_DURATION_S,
                    settle_steps=40,
                    joint_tracking_tolerance_rad=0.004,
                )
                tip_position, ee_position, ee_quaternion = (
                    self.surface_gripper_tip_pose()
                )
                contact_delta = tip_position - contact
            else:
                refine_controller_ok = False
            updated_raycast = self.surface_gripper_raycast(
                tip_position, ee_quaternion
            )["forward"]
            refinement_steps.append(
                {
                    "controller": "collision_sampled_joint_trajectory",
                    "commanded_distance_m": float(
                        np.linalg.norm(corrected_tcp - actual_tcp)
                    ),
                    "controller_ok": refine_plan_executed,
                    "distance_before_m": (
                        float(initial_forward_raycast["distance_m"])
                        if initial_forward_raycast["hit"]
                        else None
                    ),
                    "distance_after_m": (
                        float(updated_raycast["distance_m"])
                        if updated_raycast["hit"]
                        else None
                    ),
                }
            )
            refine_controller_ok = refine_plan_executed
        if ACTIVE_SCENE_NAME == "conveyor":
            raycast = initial_raycast
            forward_raycast = initial_forward_raycast
            actual_target_name = initial_actual_target
            raycast_target_match = False
            raycast_contact_in_range = False
        else:
            raycast = self.surface_gripper_raycast(tip_position, ee_quaternion)
            forward_raycast = raycast["forward"]
            actual_target_name = Path(forward_raycast["rigid_body"]).name.lower()
            raycast_target_match = actual_target_name in self.parcels.object_names
            raycast_contact_in_range = bool(
                forward_raycast["hit"]
                and raycast_target_match
                and forward_raycast["distance_m"] <= SURFACE_GRIPPER_MAX_DISTANCE_M
            )
        point_contact_in_range = bool(
            float(np.linalg.norm(contact_delta)) <= SURFACE_GRIPPER_MAX_DISTANCE_M
        )
        finalize_plan = None
        finalize_plan_executed = False
        finalize_target_clearance_m = (
            SCENE2_SURFACE_GRIPPER_VISUAL_TARGET_M
            if ACTIVE_SCENE_NAME == "conveyor"
            else SURFACE_GRIPPER_FINALIZE_TARGET_M
        )
        visual_finalize_required = bool(
            ACTIVE_SCENE_NAME == "conveyor"
            and not merged_contact_accepted
            and forward_raycast["hit"]
            and raycast_target_match
            and forward_raycast["distance_m"]
            > finalize_target_clearance_m
            + SCENE2_VISUAL_CONTACT_TOLERANCE_M
        )
        if (
            (not raycast_contact_in_range or visual_finalize_required)
            and forward_raycast["hit"]
            and raycast_target_match
            and forward_raycast["distance_m"] <= CONTACT_RAYCAST_REFINE_MAX_DISTANCE_M
        ):
            ee_rotation = quat_wxyz_to_matrix(ee_quaternion)
            actual_tcp = ee_position + ee_rotation @ np.asarray(
                [EE_TO_SUCTION_TCP_M, 0.0, 0.0]
            )
            tool_axis = ee_rotation @ np.asarray([1.0, 0.0, 0.0])
            finalize_tcp = actual_tcp + tool_axis * (
                forward_raycast["distance_m"] - finalize_target_clearance_m
            )
            finalize_joint_names, finalize_joint_positions = self.joint_state()
            contact_support_obstacles = self.lift_contact_obstacle_names()
            self.planner.enable_obstacle(target_name, False)
            for name in contact_support_obstacles:
                self.planner.enable_obstacle(name, False)
            try:
                finalize_plan = self.planner.plan_pose_interpolated(
                    finalize_joint_names,
                    finalize_joint_positions,
                    finalize_tcp,
                    quaternion,
                    minimum_duration_s=CONTACT_FINALIZE_MIN_DURATION_S,
                    maximum_joint_speed_rad_s=min(
                        0.45, self.args.interpolated_joint_speed
                    ),
                )
            finally:
                self.planner.enable_obstacle(target_name, True)
                for name in contact_support_obstacles:
                    self.planner.enable_obstacle(name, True)
            if finalize_plan.success:
                finalize_plan_executed = self.execute_trajectory(
                    "contact_finalize_planned",
                    finalize_plan,
                    cycle_dir,
                    minimum_duration_s=CONTACT_FINALIZE_MIN_DURATION_S,
                    settle_steps=40,
                    joint_tracking_tolerance_rad=0.004,
                )
                tip_position, ee_position, ee_quaternion = (
                    self.surface_gripper_tip_pose()
                )
                contact_delta = tip_position - contact
                raycast = self.surface_gripper_raycast(tip_position, ee_quaternion)
                forward_raycast = raycast["forward"]
                actual_target_name = Path(forward_raycast["rigid_body"]).name.lower()
                raycast_target_match = actual_target_name in self.parcels.object_names
                raycast_contact_in_range = bool(
                    forward_raycast["hit"]
                    and raycast_target_match
                    and forward_raycast["distance_m"] <= SURFACE_GRIPPER_MAX_DISTANCE_M
                )
                point_contact_in_range = bool(
                    float(np.linalg.norm(contact_delta))
                    <= SURFACE_GRIPPER_MAX_DISTANCE_M
                )
        grip_record = {
            "contact_m": candidate.contact_m,
            "normal": candidate.normal,
            "commanded_curobo_tcp_m": (
                rgbd_contact_tcp
                if ACTIVE_SCENE_NAME == "conveyor"
                else candidate.tcp_contact_m
            ),
            "contact_geometry_source": (
                "rgbd_point_normal"
                if ACTIVE_SCENE_NAME == "conveyor"
                else "surface_gripper_raycast"
            ),
            "physx_raycast_used_for_control": ACTIVE_SCENE_NAME != "conveyor",
            "refined_curobo_tcp_m": corrected_tcp,
            "initial_surface_gripper_tip_m": initial_tip_position,
            "contact_controller_ok": contact_controller_ok,
            "contact_plan_status": (
                contact_plan.status if contact_plan is not None else None
            ),
            "contact_plan_executed": contact_plan_executed,
            "contact_plan_attempted": contact_plan_attempted,
            "merged_contact_accepted": merged_contact_accepted,
            "guarded_physical_contact_stop": guarded_physical_contact_stop,
            "accepted_near_contact_for_refinement": bool(
                not contact_controller_ok
            ),
            "initial_normal_clearance_m": initial_normal_clearance,
            "initial_raycast": initial_raycast,
            "initial_raycast_refinable": initial_raycast_refinable,
            "refinement_source": refinement_source,
            "refinement_target_clearance_m": (
                surface_refine_target_m
                if refinement_source == "surface_raycast"
                else SURFACE_GRIPPER_CLEARANCE_M
                if refinement_source == "predicted_contact"
                else None
            ),
            "refine_controller_ok": refine_controller_ok,
            "refinement_steps": refinement_steps,
            "refine_plan_status": (
                refine_plan.status if refine_plan is not None else None
            ),
            "refine_plan_executed": refine_plan_executed,
            "visual_cup_face_offset_m": (
                EE_TO_SUCTION_TCP_M - EE_TO_SURFACE_GRIPPER_M
            ),
            "visual_surface_gap_m": (
                max(
                    0.0,
                    float(forward_raycast["distance_m"])
                    - (EE_TO_SUCTION_TCP_M - EE_TO_SURFACE_GRIPPER_M),
                )
                if forward_raycast["hit"] and raycast_target_match
                else None
            ),
            "visual_finalize_required": visual_finalize_required,
            "finalize_target_clearance_m": finalize_target_clearance_m,
            "finalize_plan_status": (
                finalize_plan.status if finalize_plan is not None else None
            ),
            "finalize_plan_executed": finalize_plan_executed,
            "actual_ee_position_m": ee_position,
            "actual_ee_quaternion_wxyz": ee_quaternion,
            "actual_surface_gripper_tip_m": tip_position,
            "tip_to_contact_distance_m": float(np.linalg.norm(contact_delta)),
            "normal_clearance_m": float(
                np.dot(contact_delta, normal)
            ),
            "refine_contact_in_range": point_contact_in_range,
            "raycast_contact_in_range": raycast_contact_in_range,
            "raycast_target_match": raycast_target_match,
            "simulation_target_association_match": actual_target_name is not None,
            "planning_target": target_name,
            "actual_sim_target": actual_target_name,
            "raycast": raycast,
            "state_before_close": float(self.gripper.state[0]),
        }
        normal_clearance_m = float(np.dot(contact_delta, normal))
        if ACTIVE_SCENE_NAME == "conveyor":
            close_attempt_allowed = bool(
                contact_controller_ok
                and actual_target_name is not None
                and abs(normal_clearance_m) <= SURFACE_GRIPPER_MAX_NORMAL_CLEARANCE_M
                and float(np.linalg.norm(contact_delta)) <= 0.020
            )
        else:
            close_attempt_allowed = bool(
                forward_raycast["hit"]
                and raycast_target_match
                and forward_raycast["distance_m"]
                <= SURFACE_GRIPPER_CLOSE_GUARD_DISTANCE_M
                and normal_clearance_m <= SURFACE_GRIPPER_MAX_NORMAL_CLEARANCE_M
            )
        grip_record["close_guard_distance_m"] = (
            SURFACE_GRIPPER_CLOSE_GUARD_DISTANCE_M
        )
        grip_record["close_max_normal_clearance_m"] = (
            SURFACE_GRIPPER_MAX_NORMAL_CLEARANCE_M
        )
        grip_record["close_attempt_allowed"] = close_attempt_allowed
        if not close_attempt_allowed:
            grip_record["closed"] = False
            grip_record["failure"] = "surface_gripper_tip_out_of_range"
            write_json(cycle_dir / "surface_gripper_contact.json", grip_record)
            self.blacklist.append(candidate.contact_m)
            self.move_tcp_recovery("contact_retreat", candidate.pregrasp_m, quaternion)
            return False, "surface_gripper_tip_out_of_range"
        target_index = self.parcels.object_names.index(actual_target_name)
        before_pose = before_positions[target_index]
        selection_record["actual_sim_target"] = actual_target_name
        selection_record["actual_sim_target_index"] = target_index
        write_json(cycle_dir / "selected_suction.json", selection_record)

        lift_direction = (
            np.asarray(candidate.normal, dtype=np.float64)
            if ACTIVE_SCENE_NAME == "conveyor"
            else np.asarray([0.0, 0.0, 1.0])
        )
        lift_position = (
            np.asarray(candidate.tcp_contact_m, dtype=np.float64)
            + planned_lift_delta_m
        )
        gripper_closed = self.command_gripper(
            close=True,
            timeout=(self.dt if ACTIVE_SCENE_NAME == "conveyor" and approach_contact_played
                     else 0.60 if ACTIVE_SCENE_NAME == "conveyor" else 1.5),
            emit_completion_frame=ACTIVE_SCENE_NAME != "conveyor",
        )
        grip_record["close_retry"] = {
            "attempted": False,
            "success": False,
            "control_source": "rgbd_point_normal",
            "physx_raycast_used": False,
        }
        if not gripper_closed and ACTIVE_SCENE_NAME == "conveyor":
            # A contact drive can stop against the rendered/collision surface
            # before its measured joints converge to the already selected
            # IKFast endpoint. Continue to that same analytic endpoint while
            # the vacuum command remains active. This uses only RGB-D geometry
            # and vacuum feedback, matching the deployable UR10 v4 contract.
            retry_target = np.asarray(candidate.tcp_contact_m, dtype=np.float64)
            retry_joint_names, retry_joint_positions = self.joint_state()
            retry_obstacles = self.contact_approach_obstacle_names()
            self.planner.enable_obstacle(target_name, False)
            for name in retry_obstacles:
                self.planner.enable_obstacle(name, False)
            try:
                close_retry_plan = self.planner.plan_pose_interpolated(
                    retry_joint_names,
                    retry_joint_positions,
                    retry_target,
                    quaternion,
                    minimum_duration_s=0.08,
                    maximum_joint_speed_rad_s=min(
                        CONTACT_REFINE_MAX_JOINT_SPEED_RAD_S,
                        self.args.interpolated_joint_speed,
                    ),
                    collision_sample_count=24,
                    selected_goal_positions=(
                        contact_plan.selected_goal
                        if contact_plan is not None
                        and contact_plan.selected_goal is not None
                        else None
                    ),
                )
            finally:
                self.planner.enable_obstacle(target_name, True)
                for name in retry_obstacles:
                    self.planner.enable_obstacle(name, True)
            retry_motion_executed = False
            retry_attachment_detected = False
            if close_retry_plan.success:
                # Keep vacuum enabled during the bounded continuation. On the
                # real tool this is the ordinary vacuum-search sequence; in
                # simulation it lets SurfaceGripper latch as soon as the cup
                # enters its physical 7.5 mm range instead of waiting until a
                # compliant contact drive has fully settled.
                self.gripper.set_grippers_command(
                    torch.tensor([1.0], dtype=torch.float32)
                )
                try:
                    retry_motion_executed = self.execute_trajectory(
                        "contact_close_retry",
                        close_retry_plan,
                        cycle_dir,
                        dynamics_contact_obstacles=(target_name, *retry_obstacles),
                        minimum_duration_s=0.08,
                        settle_steps=60,
                        joint_tracking_tolerance_rad=(
                            CONTACT_APPROACH_JOINT_TOLERANCE_RAD
                        ),
                        accept_physical_contact_stop=True,
                        completion_condition=lambda: self.contact_attachment_reached(candidate),
                    )
                    retry_attachment_detected = (
                        float(self.gripper.state[0]) == 1.0
                    )
                finally:
                    self.gripper.set_grippers_command(
                        torch.tensor([0.0], dtype=torch.float32)
                    )
            close_retry_executed = bool(
                retry_motion_executed or retry_attachment_detected
            )
            if retry_attachment_detected:
                gripper_closed = True
            elif retry_motion_executed:
                gripper_closed = self.command_gripper(
                    close=True,
                    timeout=0.60,
                    emit_completion_frame=False,
                )
            grip_record["close_retry"] = {
                "attempted": True,
                "success": bool(gripper_closed),
                "control_source": "rgbd_point_normal",
                "physx_raycast_used": False,
                "target_tcp_m": retry_target,
                "plan_status": close_retry_plan.status,
                "plan_executed": close_retry_executed,
                "motion_endpoint_reached": bool(retry_motion_executed),
                "vacuum_active_during_advance": True,
                "attachment_detected_during_advance": bool(
                    retry_attachment_detected
                ),
            }
        grip_record["state_after_close"] = float(self.gripper.state[0])
        grip_record["closed"] = gripper_closed
        grip_record["surface_gripper_feedback_closed"] = bool(gripper_closed)
        write_json(cycle_dir / "surface_gripper_contact.json", grip_record)
        if not gripper_closed:
            self.blacklist.append(candidate.contact_m)
            self.command_gripper(close=False)
            self.move_tcp_recovery("suction_retreat", candidate.pregrasp_m, quaternion)
            return False, "surface_gripper_failed"

        measured_lift_alternatives = []
        prepared_loaded_route = None
        pending_loaded_route_future = None
        if self.planner.robot_family == "piper":
            _, measured_ee_position, measured_ee_quaternion = self.surface_gripper_tip_pose()
            measured_contact_tcp = measured_ee_position + (
                quat_wxyz_to_matrix(measured_ee_quaternion)
                @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
            )
            predicted_lift_position = lift_position.copy()
            # Contact compliance/refinement can leave the measured TCP above
            # the RGB-D goal. Lift the requested distance from actual contact.
            lift_position = measured_contact_tcp + planned_lift_delta_m
            stroke_z = PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * max(float(lift_direction[2]), 0.)
            minimum_distance = (MIN_PHYSICAL_LIFT_M + PIPER_LIFT_CLEARANCE_MARGIN_M + stroke_z) / max(
                float(lift_direction[2]), 1.0e-6
            )
            normal_lift_delta = lift_direction * planned_lift_height_m
            is_normal_lift = bool(
                np.linalg.norm(planned_lift_delta_m - normal_lift_delta) <= 1.0e-6
            )
            if is_normal_lift:
                measured_lift_alternatives = [
                    measured_contact_tcp + lift_direction * distance
                    for distance in sorted(
                        {0.15, 0.13, 0.115, minimum_distance}, reverse=True
                    )
                    if minimum_distance <= distance < planned_lift_height_m - 1.0e-6
                ]
            # Contact settling changes the usable wrist branch. Reuse the
            # preflight's alternative directions instead of retrying the same
            # blocked normal indefinitely. Every route is payload-checked.
            drop = scene2_fixed_drop_option({'release_position': measured_contact_tcp,
                                            'predrop_position': measured_contact_tcp})
            for _, delta in piper_short_lift_displacement_candidates(
                    lift_direction, transport_direction=(
                        np.asarray(drop['release_position']) - measured_contact_tcp)):
                position = measured_contact_tcp + delta
                if not any(np.allclose(position, other, atol=1.0e-6, rtol=0.)
                           for other in [lift_position, *measured_lift_alternatives]):
                    measured_lift_alternatives.append(position)
            route_hint = None
            hint_ready = bool(speculative_route_future is not None and speculative_route_future.done())
            if hint_ready:
                route_hint = speculative_route_future.result()
                if route_hint.get('target') != target_name:
                    route_hint = None
                else:
                    route_hint = dict(route_hint)
                    prepared_loaded_route = route_hint.pop('prepared_route', None)
            if not hint_ready:
                pending_loaded_route_future = speculative_route_future
            elif route_hint is not None and route_hint.get('hint_stage') == 'initial':
                pending_loaded_route_future = getattr(speculative_route_future, 'final_future', None)
            from isaaclab_pipeline.extraction_routes import loaded_route_hint_target
            lift_position, measured_lift_alternatives, hint_applied = loaded_route_hint_target(
                route_hint, measured_contact_tcp, lift_position, measured_lift_alternatives,
                minimum_lift_m=MIN_PHYSICAL_LIFT_M + stroke_z)
            write_json(cycle_dir / 'speculative_loaded_route.json', {
                'observed_at_contact': time.time(),
                'ready_at_contact': hint_ready, 'applied_as_hint': hint_applied,
                'result': route_hint, 'waited_for_hint': False,
                'actual_collision_validation_required': True})
            write_json(cycle_dir / "lift_target_geometry.json", {
                "source": "measured_robot_fk_after_vacuum_close",
                "measured_contact_tcp_m": measured_contact_tcp,
                "predicted_lift_target_m": predicted_lift_position,
                "lift_target_m": lift_position,
                "lift_direction": lift_direction,
                "planned_lift_delta_m": planned_lift_delta_m,
                "path_mode": "surface_normal" if is_normal_lift else "diagonal_singularity_escape",
                "planned_distance_m": planned_lift_height_m,
            })

        if ACTIVE_SCENE_NAME == "conveyor":
            refresh_started = time.perf_counter()
            moved_boxes = changed_scene2_collision_boxes(
                self.parcel_boxes(), self.planner_world_collision_names,
                self.planner_world_collision_boxes,
            )
            self.planner.update_obstacle_poses(moved_boxes)
            self.planner_world_collision_boxes.update(
                {box["name"]: dict(box) for box in moved_boxes}
            )
            write_json(cycle_dir / "collision_pose_refresh.json", {
                "source": "simulation_collision_sync_only",
                "boxes": moved_boxes,
                "wall_s": time.perf_counter() - refresh_started,
                "preserved_collision_names_and_enable_flags": True,
            })

        attached_collision_box = self.attached_target_collision(
            target_name, actual_target_name
        )
        selection_record["attached_collision_source"] = attached_collision_box[
            "source"
        ]
        selection_record["attached_collision_dimensions_m"] = attached_collision_box[
            "dimensions"
        ]
        selection_record["attached_planner_world_reused"] = bool(
            attached_collision_box.get("planner_world_reused", False)
        )
        selection_record["attached_planner_world_target_drift_m"] = (
            attached_collision_box.get("planner_world_target_drift_m")
        )
        write_json(cycle_dir / "selected_suction.json", selection_record)

        early_scene2_drop_contract = None
        if ACTIVE_SCENE_NAME == "conveyor":
            early_drop_quaternion = tuple(
                suction_tcp_orientations([0.0, 0.0, 1.0])[0]
            )
            early_scene2_drop_contract = self._scene2_early_drop_contract(
                target_name,
                attached_collision_box,
                candidate.tcp_contact_m,
                lift_position,
                early_drop_quaternion,
            )

        joint_names, joint_positions = self.joint_state()
        lift_contact_obstacles = self.lift_contact_obstacle_names()
        attached_lift_future = None
        attached_lift_submitted = None
        if ACTIVE_SCENE_NAME == "conveyor":
            # cuRobo payload fitting and short-lift collision checks are
            # independent of PhysX constraint propagation. Run them while the
            # newly closed SurfaceGripper is settling instead of serializing
            # both waits in the viewport.
            attached_lift_submitted = time.perf_counter()
            attached_lift_future = self.planner_executor.submit(
                self.prepare_scene2_attached_lift,
                joint_names,
                joint_positions,
                target_name,
                lift_position,
                quaternion,
                lift_contact_obstacles,
                early_drop_quaternion,
                early_scene2_drop_contract["options"],
                measured_lift_alternatives,
                prepared_route=prepared_loaded_route,
                prepared_route_future=pending_loaded_route_future,
                prepared_route_accepted=getattr(speculative_route_future, 'mark_consumed', None),
            )

        # SurfaceGripper reports closed before its PhysX constraint has had
        # time to propagate. Scene 2 exits as soon as the closed state and
        # parcel pose are stable; Scene 1 retains its established fixed wait.
        if ACTIVE_SCENE_NAME == "conveyor":
            attachment_stable = self.settle_surface_gripper_attachment()
        else:
            settle_started = time.perf_counter()
            self.active_stage = "surface_gripper_attach_settle"
            self._step_many(12, render_every=3)
            attachment_stable = float(self.gripper.state[0]) == 1.0
            self.stage_timings.append(
                {
                    "stage": "surface_gripper_attach_settle",
                    "category": "fixed_surface_gripper_settle",
                    "wall_duration_s": time.perf_counter() - settle_started,
                    "simulation_duration_s": 12 * self.dt,
                    "steps": 12,
                    "ok": attachment_stable,
                }
            )

        attached_lift_preparation = None
        if attached_lift_future is not None:
            try:
                attached_lift_preparation, prepare_wait_wall, prepare_wait_steps = (
                    self._await_planner_while_rendering(
                        attached_lift_future, "attached_lift_prepare_wait"
                    )
                )
            except Exception as exc:
                attached_lift_preparation = {
                    "success": False,
                    "attached": False,
                    "trajectory": None,
                    "status": f"{type(exc).__name__}: {exc}",
                    "attach_duration_s": 0.0,
                    "planning_duration_s": 0.0,
                    "wall_duration_s": time.perf_counter()
                    - attached_lift_submitted,
                }
                prepare_wait_wall = 0.0
                prepare_wait_steps = 0
            self.stage_timings.append(
                {
                    "stage": "attached_lift_prepare",
                    "category": "async_attached_lift_planning",
                    **{
                        key: attached_lift_preparation.get(key)
                        for key in (
                            "attach_duration_s",
                            "attach_profile",
                            "analytic_ik_duration_s",
                            "ik_solver",
                            "planning_duration_s",
                            "drop_planning_duration_s",
                            "drop_plan_status",
                            "drop_plan_trackable",
                            "drop_plan_attempts",
                            "wall_duration_s",
                            "status",
                            "contact_escape_check",
                            "extraction_attempts",
                            "lift_endpoint_screen",
                            "cached_loaded_route_reused",
                            "cached_loaded_route_validation",
                            "late_loaded_hint_reused",
                            "local_search_attempts_before_hint",
                        )
                    },
                    "request_to_result_wall_s": time.perf_counter()
                    - attached_lift_submitted,
                    "post_settle_wait_wall_s": prepare_wait_wall,
                    "post_settle_wait_steps": prepare_wait_steps,
                    "ok": bool(attached_lift_preparation.get("success")),
                }
            )
            cached_check = attached_lift_preparation.get('cached_loaded_route_validation')
            if cached_check is not None:
                write_json(cycle_dir / 'cached_loaded_route_validation.json', cached_check)

        if (self.args.record_dynamics or self.args.dynamics_timing) and gripper_closed:
            dynamics_parameters = json.loads(
                (REPO_DIR / "isaaclab_pipeline/config/piper_dynamics_simulation.json").read_text()
            )
            from isaaclab_pipeline.piper_control_profiles import control_parameters
            dynamics_parameters = control_parameters(dynamics_parameters, self.args.piper_control_mode)
            dynamics_parameters['path_interpolation'] = getattr(self.args, 'piper_dynamics_interpolation', 'pchip')
            view = self.parcels.root_physx_view
            mass = float(view.get_masses().reshape(-1)[target_index])
            inertia_actor = view.get_inertias()[target_index].cpu().numpy().reshape(3, 3)
            actor_rotation = quat_wxyz_to_matrix(
                self.parcels.data.object_link_quat_w[0, target_index].cpu().numpy())
            tool_rotation = quat_wxyz_to_matrix(
                self.robot.data.body_quat_w[0, self.ee_body_id].cpu().numpy())
            tool_position = self.robot.data.body_pos_w[0, self.ee_body_id].cpu().numpy()
            com_world = self.parcels.data.object_com_pos_w[0, target_index].cpu().numpy()
            rotation = tool_rotation.T @ actor_rotation
            dynamics_parameters["payload"] = {
                "tool_frame": "ee_link", "mass_kg": mass,
                "com_tool_m": (tool_rotation.T @ (com_world-tool_position)).tolist(),
                "inertia_com_tool_kg_m2": (rotation @ inertia_actor @ rotation.T).tolist(),
                "source": "measured_physx_mass_inertia_and_fk_after_attachment",
                "target_index": int(target_index),
            }
            write_json(cycle_dir / "dynamics_parameters.json", dynamics_parameters)

        if attached_lift_preparation is not None and attached_lift_preparation.get("success"):
            lift_position = np.asarray(attached_lift_preparation["lift_position"])
            if self.planner.robot_family == "piper":
                planned_lift_height_m = float(np.linalg.norm(lift_position - measured_contact_tcp))
                planned_lift_delta_m = lift_position - measured_contact_tcp
                write_json(cycle_dir / "measured_lift_selection.json", {
                    "source": "attached_collision_checked_analytic_line",
                    "lift_target_m": lift_position,
                    "planned_distance_m": planned_lift_height_m,
                    "planned_lift_delta_m": planned_lift_delta_m,
                    "minimum_vertical_lift_m": MIN_PHYSICAL_LIFT_M,
                })

        if not attachment_stable:
            if attached_lift_preparation is not None and attached_lift_preparation.get(
                "attached"
            ):
                self.planner.detach_object()
                self.planner.set_obstacle_states(
                    [
                        (name, True)
                        for name in dict.fromkeys(lift_contact_obstacles)
                    ]
                    + [(target_name, True)]
                )
            self.blacklist.append(candidate.contact_m)
            self.command_gripper(close=False)
            self.move_tcp_recovery("suction_attach_settle_retreat", candidate.pregrasp_m, quaternion)
            return False, "surface_gripper_attachment_lost"

        if (
            self.planner.robot_family == "piper"
            and attached_lift_preparation is not None
            and not attached_lift_preparation.get("success")
        ):
            # Do not fall through to an unvalidated lift after the attached
            # planner rejected all extraction endpoints. The parcel is still
            # supported here, so release and recapture before any transport.
            rejected_collision_snapshot = self.planner.collision_diagnostic_snapshot()
            self.planner.detach_object()
            self.planner.set_obstacle_states(
                [(name, True) for name in dict.fromkeys(lift_contact_obstacles)]
                + [(target_name, True)]
            )
            write_json(cycle_dir / "attached_lift_rejected.json", {
                "status": attached_lift_preparation.get("status"),
                "contact_escape_check": attached_lift_preparation.get("contact_escape_check"),
                "extraction_attempts": attached_lift_preparation.get("extraction_attempts"),
                "lift_endpoint_screen": attached_lift_preparation.get("lift_endpoint_screen"),
                "planner_collision_snapshot": rejected_collision_snapshot,
                "planning_joint_names": joint_names,
                "planning_joint_positions": joint_positions,
                "physical_lift_executed": False,
                "fallback_to_unvalidated_lift": False,
            })
            self.failed_extractions.record(next(
                (box for box in self.perceived_boxes if box["name"] == target_name), None))
            self.blacklist.append(candidate.contact_m)
            self.command_gripper(close=False)
            self.move_tcp_recovery("rejected_lift_retreat", candidate.pregrasp_m, quaternion)
            return False, "attached_lift_infeasible"

        lift_plan = (
            attached_lift_preparation.get("trajectory")
            if attached_lift_preparation is not None
            and attached_lift_preparation.get("success")
            else None
        )
        curobo_attached = bool(
            attached_lift_preparation is not None
            and attached_lift_preparation.get("attached")
        )
        if not curobo_attached:
            attach_started = time.perf_counter()
            curobo_attached = self.planner.attach_object(
                joint_names, joint_positions, target_name
            )
            self.stage_timings.append(
                {
                    "stage": "attached_object_fallback",
                    "category": "synchronous_attachment",
                    "wall_duration_s": time.perf_counter() - attach_started,
                    "simulation_duration_s": 0.0,
                    "steps": 0,
                    "ok": curobo_attached,
                }
            )
        if not curobo_attached:
            self.command_gripper(close=False)
            self.move_tcp_recovery("attach_failure_retreat", candidate.pregrasp_m, quaternion)
            return False, "curobo_attach_failed"
        # The parcel now exists in cuRobo as attached collision spheres. Keeping
        # its stale perceived OBB enabled duplicates the same object and can put
        # the lift start state in world collision.
        self.planner.set_obstacle_states([(target_name, False)])
        if self.planner.robot_family == 'piper' and self.lookahead_planner is not None:
            # Preserve observed payload geometry in the contact frame even if
            # delivery planning becomes available only after the short lift.
            self._set_next_pick_release_context(
                cycle_index, target_name, actual_target_name, joint_names)

        # In Scene 2 the lift was prepared while PhysX settled. Execute it now,
        # before placement geometry and transport planning, so the parcel
        # visibly leaves the pile immediately after a confirmed attachment.
        lift_plan_executed = False
        lift_controller_ok = False
        early_lift_executed = False
        early_transport_executed = False
        early_release_position_reached = False
        release_arrival_wall = None
        release_arrival_frame = None
        early_open_event = None
        conveyor_advance = None

        def start_released_parcel_transport(event):
            if (
                ACTIVE_SCENE_NAME != "conveyor"
                or not event.get("ok")
                or not scene2_released_parcel_on_main_belt(
                    np.asarray(event["parcel_position_w"], dtype=np.float64)
                )
            ):
                return None
            return self.start_conveyor_advance(target_index, cycle_dir)

        early_lift_event = {}
        lift_reference_audit = None
        if ACTIVE_SCENE_NAME == 'conveyor':
            lift_reference_audit = {
                'scope': 'simulation_validation_only_not_planner_input',
                'pre_approach_parcel_position_w': np.asarray(before_pose).copy(),
                'attached_parcel_position_w': self.parcels.data.object_link_pos_w[
                    0, target_index].detach().cpu().numpy().copy(),
                'gripper_state_at_lift_start': float(self.gripper.state[0]),
                'frame_at_lift_start': int(self.frame_count),
            }
        lift_started = time.perf_counter()
        if ACTIVE_SCENE_NAME == "conveyor" and lift_plan is not None:
            prepared_attached_drop = (
                attached_lift_preparation.get("drop_plan_result")
                if attached_lift_preparation is not None
                else None
            )
            prepared_predrop_plan = (
                prepared_attached_drop.get("trajectory")
                if drop_plan_is_trackable(prepared_attached_drop)
                else None
            )
            lift_transport_chain = self._concatenate_trajectories(
                "ATTACHED_LIFT_TO_PREDROP",
                lift_plan,
                prepared_predrop_plan,
            )
            prepared_release_plan = (
                prepared_attached_drop.get("release_trajectory")
                if prepared_attached_drop is not None
                else None
            )
            complete_prepared_transport = bool(
                drop_plan_is_trackable(prepared_attached_drop)
                and prepared_predrop_plan is not None
                and prepared_release_plan is not None
            )
            deliver_to_release = bool(
                complete_prepared_transport and self.planner.robot_family == "piper"
            )
            if deliver_to_release:
                direct_release = prepared_attached_drop.get("direct_release_trajectory")
                lift_transport_chain = self._concatenate_trajectories(
                    "ATTACHED_LIFT_TO_RELEASE", lift_plan,
                    direct_release if direct_release is not None else prepared_predrop_plan,
                    None if direct_release is not None else prepared_release_plan,
                )
                write_json(cycle_dir / "direct_release_transport.json",
                           prepared_attached_drop.get("direct_release_diagnostics", {
                               "accepted": False, "status": "NOT_PREPARED",
                           }))
            prepared_loaded_chain = (
                prepared_attached_drop.get('optimized_loaded_chain')
                if prepared_attached_drop is not None else None)
            if deliver_to_release and prepared_loaded_chain is not None:
                lift_transport_chain = prepared_loaded_chain
                write_json(cycle_dir / 'extraction_route_comparison.json',
                           prepared_attached_drop['extraction_route_comparison'])
            if lift_transport_chain.success and complete_prepared_transport:
                lift_boundary_index = len(np.atleast_2d(lift_plan.positions)) - 1
                boundary_blend = {
                    "attempted": False,
                    "accepted": False,
                    "waypoint_index": int(lift_boundary_index),
                }
                if prepared_loaded_chain is not None:
                    boundary_blend = prepared_attached_drop['extraction_route_comparison']['blend']
                elif self.planner.robot_family == "piper":
                    boundary_blend["attempted"] = True
                    try:
                        blended_positions, blend_range = (
                            blend_joint_path_through_waypoint(
                                lift_transport_chain.positions,
                                lift_boundary_index,
                                half_window=5,
                            )
                        )
                        blend_start, blend_end = blend_range
                        blend_valid = bool(
                            all(
                                self.planner.check_states(
                                    lift_transport_chain.joint_names,
                                    blended_positions[
                                        blend_start : blend_end + 1
                                    ],
                                )
                            )
                        )
                        if blend_valid and self.args.dynamics_timing:
                            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
                            curve_check = self.planner.check_source_joint_limits(
                                lift_transport_chain.joint_names, blended_positions,
                                getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))
                            if curve_check['passed']:
                                curve_check = self.planner.check_execution_curve(
                                    lift_transport_chain.joint_names,
                                    source_cubic_collision_samples(blended_positions,
                                        interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip')))
                            boundary_blend['complete_curve_check'] = curve_check
                            blend_valid = curve_check['passed']
                        boundary_blend.update(
                            {
                                "range": [int(blend_start), int(blend_end)],
                                "collision_free": blend_valid,
                            }
                        )
                        if blend_valid:
                            lift_transport_chain = PlannedTrajectory(
                                success=True,
                                status=(
                                    f"{lift_transport_chain.status}_BLENDED"
                                ),
                                joint_names=lift_transport_chain.joint_names,
                                positions=blended_positions,
                                velocities=np.gradient(
                                    blended_positions,
                                    lift_transport_chain.interpolation_dt,
                                    axis=0,
                                ),
                                selected_goal=lift_transport_chain.selected_goal,
                                ik_candidates=lift_transport_chain.ik_candidates,
                                interpolation_dt=(
                                    lift_transport_chain.interpolation_dt
                                ),
                            )
                            boundary_blend["accepted"] = True
                    except ValueError as exc:
                        boundary_blend["reason"] = str(exc)
                write_json(
                    cycle_dir / "transport_boundary_blend.json",
                    boundary_blend,
                )
                if deliver_to_release and self.lookahead_planner is not None:
                    self._set_next_pick_release_context(
                        cycle_index, target_name, actual_target_name,
                        lift_transport_chain.joint_names, lift_transport_chain.selected_goal)

                def validate_attached_short_lift():
                    nonlocal early_lift_event
                    parcel_position = (
                        self.parcels.data.object_link_pos_w[0, target_index]
                        .detach()
                        .cpu()
                        .numpy()
                        .copy()
                    )
                    physical_delta_m = float(parcel_position[2] - before_pose[2])
                    early_lift_event = {
                        # A closed gripper alone does not prove extraction.
                        # Match the standalone lift's physical acceptance.
                        "ok": bool(float(self.gripper.state[0]) == 1.0
                                   and physical_delta_m >= minimum_physical_lift_m),
                        "parcel_position_w": parcel_position,
                        "physical_lift_delta_m": physical_delta_m,
                        "rise_from_attachment_m": float(parcel_position[2]
                            - lift_reference_audit['attached_parcel_position_w'][2]),
                        "gripper_state": float(self.gripper.state[0]),
                    }
                    if getattr(self, "next_pick_context", None) is not None:
                        self.next_pick_context["lift_confirmed"] = early_lift_event["ok"]
                    return early_lift_event

                lift_plan_executed = self.execute_trajectory(
                    "lift_transport_continuous",
                    lift_transport_chain,
                    cycle_dir,
                    minimum_duration_s=self.args.lift_min_duration,
                    # Preserve the checked branch through arrival. Piper now
                    # reaches the release pose here; other robots stop at predrop.
                    joint_tracking_tolerance_rad=(
                        0.040
                        if self.planner.robot_family == "piper"
                        else 0.005
                    ),
                    waypoint_events=[
                        {
                            "name": "physical_short_lift_validation",
                            "waypoint_index": lift_boundary_index,
                            "callback": validate_attached_short_lift,
                            "abort_on_failure": True,
                            "stage_after": "predrop",
                        }
                    ],
                    trace_stage="lift_planned",
                    motion_phases=[
                        {
                            "stage": "lift_planned",
                            "waypoint_index": 0,
                            "minimum_duration_s": self.args.lift_min_duration,
                        },
                        {
                            "stage": "predrop",
                            "waypoint_index": lift_boundary_index,
                            "minimum_duration_s": 0.0,
                        },
                        *([{
                            "stage": "release_lower",
                            "waypoint_index": lift_boundary_index
                                + len(np.atleast_2d(prepared_predrop_plan.positions)) - 1,
                            "minimum_duration_s": 0.0,
                        }] if deliver_to_release and direct_release is None else []),
                    ],
                    step_hook=lambda: self._start_scene2_prefetch_when_camera_clear(
                        cycle_index
                    ),
                )
                early_transport_executed = bool(lift_plan_executed)
                early_release_position_reached = bool(deliver_to_release and lift_plan_executed)
                if early_release_position_reached:
                    release_arrival_wall = time.perf_counter()
                    release_arrival_frame = self.frame_count
            elif lift_plan.success:
                lift_plan_executed = self.execute_trajectory(
                    "lift_planned",
                    lift_plan,
                    cycle_dir,
                    minimum_duration_s=self.args.lift_min_duration,
                    joint_tracking_tolerance_rad=SHORT_LIFT_TCP_TOLERANCE_M,
                )
            lift_controller_ok = lift_plan_executed
            if not lift_controller_ok and not lift_transport_chain.success:
                lift_controller_ok = self.move_tcp_recovery(
                    "lift_dls_fallback",
                    lift_position,
                    quaternion,
                    timeout=8.0,
                    position_tolerance=SHORT_LIFT_TCP_TOLERANCE_M,
                    minimum_duration_s=self.args.lift_min_duration,
                )
            early_lift_executed = True
            self.planner.set_obstacle_states(
                [
                    (name, True)
                    for name in dict.fromkeys(lift_contact_obstacles)
                    if name != target_name
                ]
                + [(target_name, False)]
            )
        lift_wall_duration = time.perf_counter() - lift_started
        if lift_reference_audit is not None:
            write_json(cycle_dir / 'lift_reference_audit.json', {
                **lift_reference_audit, 'validation_event': early_lift_event,
                'existing_pre_approach_acceptance_unchanged': True})
        early_after_lift = (
            early_lift_event.get("parcel_position_w")
            if early_lift_event
            else self.parcels.data.object_link_pos_w[0, target_index]
                .detach()
                .cpu()
                .numpy()
                .copy()
            if early_lift_executed
            else None
        )
        transport_lift_position = lift_position.copy()
        # RGB-D sees the parcel top but not its full thickness. Clear the bin
        # wall before lateral transport so a partial OBB cannot catch the
        # physical parcel on the front lip.
        transport_lift_position[2] = max(
            float(transport_lift_position[2]),
            self.transport_clearance_tcp_z,
        )
        if ACTIVE_SCENE_NAME == "conveyor":
            # The remote end of the slope remains visible to the camera but
            # lies on the UR10's wrist-orientation boundary.  Move a held
            # parcel into the central handoff corridor before changing from
            # its slope-aligned contact orientation to the upright transport
            # orientation.  This is a collision-planned robot motion, not a
            # change to the Diffusion-Suction contact selection.
            transport_lift_position[0] = min(
                float(transport_lift_position[0]), 0.68
            )
        # Once the gripper has confirmed a physical parcel, use its exact
        # execution collision proxy for placement footprint and height. The
        # perception OBB is still the sole source for choosing the suction.
        target_box = next(
            (box for box in self.perceived_boxes if box["name"] == target_name),
            None,
        )
        if target_box is None and ACTIVE_SCENE_NAME == "conveyor":
            target_box = next(
                box for box in self.parcel_boxes() if box["name"] == target_name
            )
        if target_box is None:
            raise RuntimeError(f"missing collision box for selected target {target_name}")
        target_box_at_lift = dict(target_box)
        target_box_at_lift["center"] = (
            np.asarray(target_box["center"], dtype=np.float64)
            + transport_lift_position
            - np.asarray(candidate.tcp_contact_m, dtype=np.float64)
        ).tolist()
        drop_boxes = [
            box for box in self.perceived_boxes if box["name"] != target_name
        ] + self.delivered_boxes + [target_box_at_lift]
        drop_target = choose_drop_target(
            drop_boxes,
            target_name,
            transport_lift_position,
            DROP_INTERIOR_MIN_B,
            DROP_INTERIOR_MAX_B,
            predrop_clearance_m=self.drop_predrop_clearance,
            minimum_release_tcp_z=(
                SCENE2_BELT_TOP_Z_M + 0.01
                if ACTIVE_SCENE_NAME == "conveyor"
                else 0.55
            ),
            support_floor_z=(SCENE2_BELT_TOP_Z_M if ACTIVE_SCENE_NAME == "conveyor" else None),
        )
        # Grasp roll is selected for a continuous approach. In free space the
        # suction axis has four equivalent wrist rolls; keep roll zero first to
        # preserve the established release posture, then try the other branches.
        drop_quaternions = tuple(suction_tcp_orientations([0.0, 0.0, 1.0]))
        drop_quaternion = tuple(drop_quaternions[0])
        drop_target["grasp_quaternion_wxyz"] = tuple(quaternion)
        drop_target["drop_quaternions_wxyz"] = drop_quaternions
        target_rotation = quat_wxyz_to_matrix(target_box["quaternion_wxyz"])
        target_vertical_extent_m = float(
            2.0
            * (np.abs(target_rotation) @ (
                np.asarray(target_box["dimensions"], dtype=np.float64) * 0.5
            ))[2]
        )
        # The near conveyor entry is the most valuable reachable placement
        # area for tall parcels. Dispatch compact parcels downstream first so
        # a later tall parcel is not made infeasible by an earlier low parcel.
        tall_transfer_parcel = (
            ACTIVE_SCENE_NAME == "conveyor" and target_vertical_extent_m >= 0.15
        )
        drop_target["placement_policy"] = {
            "name": (
                "reserve_near_entry_for_tall_parcels"
                if ACTIVE_SCENE_NAME == "conveyor"
                else "default_bin_priority"
            ),
            "target_vertical_extent_m": target_vertical_extent_m,
            "tall_transfer_parcel": tall_transfer_parcel,
        }
        reachable_drop_options = [
            option
            for option in drop_target["alternatives"]
            if np.linalg.norm(
                np.asarray(option["predrop_position"], dtype=np.float64)
            )
            <= MAX_DROP_PREDROP_DISTANCE_M
        ]
        drop_target["reach_filter"] = {
            "maximum_predrop_distance_m": MAX_DROP_PREDROP_DISTANCE_M,
            "input_count": len(drop_target["alternatives"]),
            "accepted_count": len(reachable_drop_options),
            "mode": "priority_only",
        }
        ranked_drop_options = sorted(
            drop_target["alternatives"],
            key=lambda option: (
                np.linalg.norm(
                    np.asarray(option["predrop_position"], dtype=np.float64)
                )
                > MAX_DROP_PREDROP_DISTANCE_M,
                float(option["support_top_m"]),
                int(option["overlap_count"]),
                # Each released parcel is physically advanced downstream
                # before the next capture.  Start at the center of the first
                # transfer section: it has the largest clearance to both belt
                # rails and avoids selecting the base-side corner merely
                # because it has the smallest base-frame norm.
                (
                    float(
                        np.linalg.norm(
                            np.asarray(
                                option["predrop_position"][:2], dtype=np.float64
                            )
                            - 0.5
                            * (
                                np.asarray(DROP_INTERIOR_MIN_B[:2], dtype=np.float64)
                                + np.asarray(DROP_INTERIOR_MAX_B[:2], dtype=np.float64)
                            )
                        )
                    )
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else 0.0
                ),
                # Prefer the near side of an equally occupied bin.  This is
                # materially more reachable for the base-mounted UR10 and
                # avoids spending several seconds rejecting far-side IK goals.
                (
                    float(
                        np.linalg.norm(
                            np.asarray(
                                option["predrop_position"][:2], dtype=np.float64
                            )
                        )
                    )
                    if ACTIVE_SCENE_NAME != "conveyor"
                    else 0.0
                ),
                float(
                    np.linalg.norm(
                        np.asarray(option["release_position"][:2])
                        - 0.5
                        * (
                            np.asarray(DROP_INTERIOR_MIN_B[:2])
                            + np.asarray(DROP_INTERIOR_MAX_B[:2])
                        )
                    )
                ),
            ),
        )
        if ACTIVE_SCENE_NAME == "conveyor":
            # Scene 2 drops onto an open conveyor rather than packing a bin.
            # Placement precision is intentionally low: use one fixed target
            # at the belt-width center and well inside the main section. This
            # avoids recomputing a different lateral channel for every grasp.
            # Reserve 50 mm for the small back-settle observed when the cup
            # opens. The commanded center is about 340 mm inside the main
            # conveyor and remains at least 300 mm inside after settling.
            entry_options = (
                early_scene2_drop_contract["options"]
                if early_scene2_drop_contract is not None
                else self._scene2_cached_drop_options(
                    scene2_fixed_drop_option(ranked_drop_options[0])
                )
            )
            entry_option = entry_options[0]
            entry_x, entry_y = entry_option["release_position"][:2]
            entry_option = {
                **entry_option,
                "force_overhead_corridor": tall_transfer_parcel,
            }
            drop_target["release_position"] = entry_option["release_position"]
            drop_target["predrop_position"] = entry_option["predrop_position"]
            drop_options = [
                {
                    **option,
                    "force_overhead_corridor": tall_transfer_parcel,
                    "drop_roll_index": int(option.get("drop_roll_index", 0)),
                    "drop_quaternion_wxyz": tuple(
                        option.get("drop_quaternion_wxyz", drop_quaternion)
                    ),
                }
                for option in entry_options
            ]
            drop_target["execution_placement_policy"] = {
                "mode": "single_fixed_main_belt_center",
                "candidate_count": 1,
                "drop_roll_count": len(drop_options),
                "target_xy_b": [entry_x, entry_y],
            }
        else:
            # Near the end of a dense stack, the preferred wrist roll can be
            # unreachable for every placement. Try all equivalent free-space
            # rolls for each highest-priority slot before the next slot.
            drop_options = [
                {
                    **option,
                    "drop_roll_index": roll_index,
                    "drop_quaternion_wxyz": tuple(drop_roll),
                }
                for option in ranked_drop_options
                for roll_index, drop_roll in enumerate(drop_quaternions)
            ]
        # Suction planning consumes cuRobo's Halton streams.  Restart the
        # independent drop query so its result does not depend on how many
        # suction candidates or wrist rolls were evaluated in this cycle.
        # Scene 2 carries an inclined package directly to the vertical drop
        # pose. Its measured lift joints are therefore the only useful start
        # state for the attached-payload route. A parallel plan from the
        # predicted tilted state consumed several seconds and was replaced by
        # the measured-state plan later anyway.
        direct_tilted_transport = ACTIVE_SCENE_NAME == "conveyor"
        drop_future = None
        drop_planning_submitted = None
        if not direct_tilted_transport:
            self.planner.reset_seed()
            drop_planning_submitted = time.perf_counter()
            drop_future = self.planner_executor.submit(
                self._plan_drop_from_predicted_lift,
                joint_names,
                joint_positions,
                transport_lift_position,
                quaternion,
                drop_quaternion,
                drop_options,
            )
        if not early_lift_executed:
            lift_started = time.perf_counter()
            # Piper must clear the stack along the same analytic Cartesian
            # extraction used in preflight, including this late fallback.
            lift_plan = None
            lift_plan_executed = False
            lift_joint_names, lift_joint_positions = self.joint_state()
            lift_contact_obstacles = self.lift_contact_obstacle_names()
            self.planner.set_obstacle_states(
                [(name, False) for name in lift_contact_obstacles]
            )
            try:
                piper_analytic_lift = (
                    self.planner.robot_family == "piper"
                    and self.args.suction_ik_solver == "analytic"
                )
                lift_method = (
                    self.planner.plan_cartesian_line_interpolated
                    if piper_analytic_lift
                    else self.planner.plan_pose_interpolated
                )
                lift_options = (
                    {"sample_spacing_m": 0.005}
                    if piper_analytic_lift
                    else {
                        "collision_sample_count": 32,
                        "allow_start_state_collision": False,
                        "allow_start_world_collision_escape": False,
                        "startup_phase_blend": (
                            SCENE2_LIFT_STARTUP_PHASE_BLEND
                            if ACTIVE_SCENE_NAME == "conveyor" else 0.0
                        ),
                    }
                )
                lift_plan = lift_method(
                    lift_joint_names,
                    lift_joint_positions,
                    lift_position,
                    quaternion,
                    minimum_duration_s=self.args.lift_min_duration,
                    maximum_joint_speed_rad_s=(
                        self.args.interpolated_joint_speed
                        if self.planner.robot_family == "piper"
                        else min(0.55, self.args.interpolated_joint_speed)
                    ),
                    **lift_options,
                )
                if lift_plan.success:
                    lift_plan_executed = self.execute_trajectory(
                        "lift_planned",
                        lift_plan,
                        cycle_dir,
                        minimum_duration_s=self.args.lift_min_duration,
                        joint_tracking_tolerance_rad=SHORT_LIFT_TCP_TOLERANCE_M,
                    )
            finally:
                self.planner.set_obstacle_states(
                    [
                        (name, True)
                        for name in dict.fromkeys(lift_contact_obstacles)
                        if name != target_name
                    ]
                    + [(target_name, False)]
                )
            lift_controller_ok = lift_plan_executed
            if not lift_controller_ok and not (
                self.planner.robot_family == "piper"
                and self.args.suction_ik_solver == "analytic"
            ):
                lift_controller_ok = self.move_tcp_recovery(
                    "lift_dls_fallback",
                    lift_position,
                    quaternion,
                    timeout=8.0,
                    position_tolerance=SHORT_LIFT_TCP_TOLERANCE_M,
                    minimum_duration_s=self.args.lift_min_duration,
                )
            lift_wall_duration = time.perf_counter() - lift_started
            after_lift = (
                self.parcels.data.object_link_pos_w[0, target_index]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )
        else:
            after_lift = early_after_lift
        lift_delta = float(after_lift[2] - before_pose[2])
        short_lift_delta = lift_delta
        prepared_drop_plan_result = (
            attached_lift_preparation.get("drop_plan_result")
            if attached_lift_preparation is not None
            else None
        )
        if drop_plan_is_trackable(prepared_drop_plan_result):
            drop_plan_result = prepared_drop_plan_result
            drop_wait_wall = 0.0
            drop_wait_steps = 0
            drop_planning_elapsed = float(
                attached_lift_preparation.get("drop_planning_duration_s", 0.0)
            )
        elif drop_future is None:
            drop_plan_result = {
                "trajectory": None,
                "release_trajectory": None,
                "release_segment": None,
                "selected_option": None,
                "attempts": [],
                "lift_ik_candidates": [],
                "status": "DEFERRED_TO_ACTUAL_LIFT",
                "wall_duration_s": 0.0,
            }
            drop_wait_wall = 0.0
            drop_wait_steps = 0
            drop_planning_elapsed = 0.0
        else:
            try:
                drop_plan_result, drop_wait_wall, drop_wait_steps = (
                    self._await_planner_while_rendering(
                        drop_future, "drop_planner_wait"
                    )
                )
            except Exception as exc:
                drop_wait_wall = max(
                    0.0, time.perf_counter() - (lift_started + lift_wall_duration)
                )
                drop_wait_steps = 0
                drop_plan_result = {
                    "trajectory": None,
                    "release_trajectory": None,
                    "release_segment": None,
                    "selected_option": None,
                    "attempts": [],
                    "lift_ik_candidates": [],
                    "status": f"{type(exc).__name__}: {exc}",
                    "wall_duration_s": time.perf_counter() - drop_planning_submitted,
                }
            drop_planning_elapsed = time.perf_counter() - drop_planning_submitted
        self.stage_timings.append(
            {
                "stage": "drop_planning",
                "category": "async_planning",
                "wall_duration_s": drop_plan_result["wall_duration_s"],
                "overlap_with_lift_s": min(
                    drop_plan_result["wall_duration_s"], lift_wall_duration
                ),
                "post_lift_wait_wall_s": drop_wait_wall,
                "post_lift_wait_steps": drop_wait_steps,
                "request_to_result_wall_s": drop_planning_elapsed,
                "ok": drop_plan_result["trajectory"] is not None,
            }
        )
        if not lift_controller_ok:
            # The physical SurfaceGripper can constrain a free-space DLS
            # segment before it reaches its final pose. Replan from the actual
            # state after that bounded attempt, with the held parcel attached
            # to cuRobo, so the recovery remains collision checked.
            lift_joint_names, lift_joint_positions = self.joint_state()
            lift_contact_obstacles = self.lift_contact_obstacle_names()
            self.planner.set_obstacle_states(
                [(name, False) for name in lift_contact_obstacles]
            )
            try:
                if (
                    self.planner.robot_family == "piper"
                    and self.args.suction_ik_solver == "analytic"
                ):
                    lift_plan = self.planner.plan_cartesian_line_interpolated(
                        lift_joint_names,
                        lift_joint_positions,
                        lift_position,
                        quaternion,
                        minimum_duration_s=self.args.lift_min_duration,
                        maximum_joint_speed_rad_s=(
                            self.args.interpolated_joint_speed
                        ),
                        sample_spacing_m=0.005,
                    )
                    if not lift_plan.success:
                        lift_plan = self.planner.plan_pose_interpolated(
                            lift_joint_names,
                            lift_joint_positions,
                            lift_position,
                            quaternion,
                            minimum_duration_s=self.args.lift_min_duration,
                            maximum_joint_speed_rad_s=(
                                self.args.interpolated_joint_speed
                            ),
                            collision_sample_count=(
                                SCENE2_LIFT_COLLISION_SAMPLE_COUNT
                            ),
                            allow_start_state_collision=True,
                            allow_start_world_collision_escape=True,
                            startup_phase_blend=SCENE2_LIFT_STARTUP_PHASE_BLEND,
                        )
                else:
                    lift_plan = self.planner.plan_pose_interpolated(
                        lift_joint_names,
                        lift_joint_positions,
                        lift_position,
                        quaternion,
                        minimum_duration_s=self.args.lift_min_duration,
                        maximum_joint_speed_rad_s=min(
                            0.55, self.args.interpolated_joint_speed
                        ),
                        collision_sample_count=(
                            SCENE2_LIFT_COLLISION_SAMPLE_COUNT
                            if ACTIVE_SCENE_NAME == "conveyor"
                            else 32
                        ),
                        startup_phase_blend=(
                            SCENE2_LIFT_STARTUP_PHASE_BLEND
                            if ACTIVE_SCENE_NAME == "conveyor"
                            else 0.0
                        ),
                    )
                if lift_plan.success:
                    lift_plan_executed = self.execute_trajectory(
                        "lift_planned",
                        lift_plan,
                        cycle_dir,
                        minimum_duration_s=self.args.lift_min_duration,
                        joint_tracking_tolerance_rad=SHORT_LIFT_TCP_TOLERANCE_M,
                    )
                    lift_controller_ok = lift_plan_executed
                    after_lift = (
                        self.parcels.data.object_link_pos_w[0, target_index]
                        .detach()
                        .cpu()
                        .numpy()
                        .copy()
                    )
                    lift_delta = float(after_lift[2] - before_pose[2])
                    short_lift_delta = lift_delta
            finally:
                self.planner.set_obstacle_states(
                    [
                        (name, True)
                        for name in dict.fromkeys(lift_contact_obstacles)
                        if name != target_name
                    ]
                    + [(target_name, False)]
                )
        if not lift_controller_ok:
            failed_pose = (
                self.parcels.data.object_link_pos_w[0, target_index]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )
            _, failed_ee_position, failed_ee_quaternion = self.surface_gripper_tip_pose()
            failed_tcp = failed_ee_position + quat_wxyz_to_matrix(
                failed_ee_quaternion
            ) @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
            lateral_error = float(
                np.linalg.norm(failed_tcp[:2] - lift_position[:2])
            )
            quaternion_dot = float(
                abs(
                    np.dot(
                        failed_ee_quaternion / np.linalg.norm(failed_ee_quaternion),
                        np.asarray(quaternion, dtype=np.float64)
                        / np.linalg.norm(quaternion),
                    )
                )
            )
            rotation_error = float(
                2.0 * math.acos(np.clip(quaternion_dot, -1.0, 1.0))
            )
            physical_acceptance = bool(
                lift_delta
                >= minimum_physical_lift_m - PHYSICAL_LIFT_MEASUREMENT_TOLERANCE_M
                and float(self.gripper.state[0]) == 1.0
                and lateral_error <= MAX_LIFT_LATERAL_ERROR_M
                and rotation_error <= MAX_LIFT_ROTATION_ERROR_RAD
            )
            write_json(
                cycle_dir
                / (
                    "lift_physical_acceptance.json"
                    if physical_acceptance
                    else "lift_failure.json"
                ),
                {
                    "target": target_name,
                    "accepted": physical_acceptance,
                    "commanded_lift_height_m": planned_lift_height_m,
                    "minimum_physical_lift_m": minimum_physical_lift_m,
                    "measurement_tolerance_m": PHYSICAL_LIFT_MEASUREMENT_TOLERANCE_M,
                    "maximum_lateral_error_m": MAX_LIFT_LATERAL_ERROR_M,
                    "maximum_rotation_error_rad": MAX_LIFT_ROTATION_ERROR_RAD,
                    "target_tcp_m": lift_position,
                    "actual_tcp_m": failed_tcp,
                    "parcel_position_w": failed_pose,
                    "physical_lift_delta_m": lift_delta,
                    "lateral_error_m": lateral_error,
                    "rotation_error_rad": rotation_error,
                    "gripper_state": float(self.gripper.state[0]),
                    "lift_plan_status": (
                        lift_plan.status if lift_plan is not None else None
                    ),
                    "lift_plan_executed": lift_plan_executed,
                },
            )
            write_json(
                cycle_dir / "short_lift_physics.json",
                {
                    "protocol": "executed_short_lift_physics_v1",
                    "candidate": int(candidate.source_index),
                    "feasible": physical_acceptance,
                    "source": "executed_surface_gripper_physics",
                    "physical_lift_delta_m": lift_delta,
                    "minimum_physical_lift_m": minimum_physical_lift_m,
                    "measurement_tolerance_m": PHYSICAL_LIFT_MEASUREMENT_TOLERANCE_M,
                    "gripper_state": float(self.gripper.state[0]),
                    "lateral_error_m": lateral_error,
                    "rotation_error_rad": rotation_error,
                },
            )
            if physical_acceptance:
                self.events.append(
                    {
                        "stage": "lift_physical_acceptance",
                        "ok": True,
                        "controller_target_reached": False,
                        "physical_lift_delta_m": lift_delta,
                        "lateral_error_m": lateral_error,
                        "rotation_error_rad": rotation_error,
                    }
                )
            else:
                self.blacklist.append(candidate.contact_m)
                self._recover_failed_attached_lift(cycle_dir, target_name)
                return False, "lift_failed"
        if float(self.gripper.state[0]) != 1.0:
            write_json(
                cycle_dir / "short_lift_physics.json",
                {
                    "protocol": "executed_short_lift_physics_v1",
                    "candidate": int(candidate.source_index),
                    "feasible": False,
                    "source": "executed_surface_gripper_physics",
                    "physical_lift_delta_m": lift_delta,
                    "minimum_physical_lift_m": minimum_physical_lift_m,
                    "gripper_state": float(self.gripper.state[0]),
                    "reason": "surface_gripper_attachment_lost",
                },
            )
            self.blacklist.append(candidate.contact_m)
            self._recover_failed_attached_lift(cycle_dir, target_name)
            return False, "physical_lift_validation_failed"

        actual_joint_names, actual_joint_positions = self.joint_state()
        short_lift_pose = (
            np.asarray(early_lift_event["parcel_position_w"], dtype=np.float64)
            if early_transport_executed and early_lift_event
            else self.parcels.data.object_link_pos_w[0, target_index]
                .detach()
                .cpu()
                .numpy()
                .copy()
        )
        short_lift_delta_m = (
            float(early_lift_event["physical_lift_delta_m"])
            if early_transport_executed and early_lift_event
            else float(short_lift_pose[2] - before_pose[2])
        )
        # Keep the slope-aligned grasp orientation through the clearance
        # raise. The wrist becomes vertical only as the attached-object
        # planner approaches predrop.
        transport_contact_obstacles = self.transport_contact_obstacle_names()
        for name in transport_contact_obstacles:
            self.planner.enable_obstacle(name, False)
        try:
            transport_start_valid, transport_start_status = self.planner.check_state(
                actual_joint_names, actual_joint_positions
            )
            transport_orientation_attempts = []
            transport_reorient_plan = None
            transport_raise_plan = None
            transport_quaternion = None
            selected_transport_position = None
            transport_reorient_position = None
            transport_candidates = []
            direct_raise_fallback_stationary = False
            if direct_tilted_transport:
                short_lift_tcp_position, _ = self.planner.tcp_pose(
                    actual_joint_names, actual_joint_positions
                )
                direct_raise_position = np.asarray(
                    short_lift_tcp_position, dtype=np.float64
                ).copy()
                if not early_transport_executed:
                    direct_raise_position[2] = max(
                        float(direct_raise_position[2]),
                        self.transport_clearance_tcp_z,
                    )
                stationary_plan = PlannedTrajectory(
                    success=True,
                    status="DIRECT_TILTED_TRANSPORT",
                    joint_names=tuple(actual_joint_names),
                    positions=np.asarray(actual_joint_positions, dtype=np.float64)[None],
                    velocities=np.zeros((1, len(actual_joint_positions)), dtype=np.float64),
                    selected_goal=np.asarray(actual_joint_positions, dtype=np.float64),
                    interpolation_dt=self.dt,
                )
                direct_raise_delta_m = max(
                    0.0,
                    float(direct_raise_position[2] - short_lift_tcp_position[2]),
                )
                if direct_raise_delta_m <= 0.005:
                    direct_raise_plan = stationary_plan
                else:
                    direct_raise_plan = self.planner.plan_pose_interpolated(
                        actual_joint_names,
                        actual_joint_positions,
                        direct_raise_position,
                        quaternion,
                        minimum_duration_s=max(
                            0.35,
                            1.875 * direct_raise_delta_m / 0.18,
                        ),
                        maximum_joint_speed_rad_s=min(
                            0.45, self.args.interpolated_joint_speed
                        ),
                        collision_sample_count=32,
                        allow_start_state_collision=True,
                    )
                direct_raise_quality_rejected = False
                direct_raise_elbow_margin_rad = None
                direct_raise_path_geometry = None
                if (
                    direct_raise_plan.success
                    and direct_raise_plan.selected_goal is not None
                ):
                    elbow_index = tuple(actual_joint_names).index("joint3")
                    direct_raise_elbow_margin_rad = float(
                        abs(
                            np.asarray(
                                direct_raise_plan.selected_goal, dtype=np.float64
                            )[elbow_index]
                        )
                    )
                    direct_raise_quality_rejected = bool(
                        direct_raise_delta_m > 0.005
                        and direct_raise_elbow_margin_rad
                        < SCENE2_DIRECT_RAISE_MIN_ELBOW_MARGIN_RAD
                    )
                    if direct_raise_delta_m > 0.005:
                        direct_raise_path_geometry = (
                            self.planner.trajectory_tcp_path_geometry(
                                direct_raise_plan
                            )
                        )
                        direct_raise_quality_rejected = bool(
                            direct_raise_quality_rejected
                            or tcp_path_needs_quality_fallback(
                                direct_raise_path_geometry["path_length_m"],
                                direct_raise_path_geometry["chord_length_m"],
                            )
                        )
                direct_raise_cartesian_fallback_status = None
                if direct_raise_plan.success and direct_raise_quality_rejected:
                    cartesian_raise_plan = (
                        self.planner.plan_cartesian_line_interpolated(
                            actual_joint_names,
                            actual_joint_positions,
                            direct_raise_position,
                            quaternion,
                            minimum_duration_s=max(
                                0.35,
                                1.875 * direct_raise_delta_m / 0.18,
                            ),
                            maximum_joint_speed_rad_s=min(
                                0.45, self.args.interpolated_joint_speed
                            ),
                            sample_spacing_m=0.01,
                        )
                    )
                    direct_raise_cartesian_fallback_status = (
                        cartesian_raise_plan.status
                    )
                    if cartesian_raise_plan.success:
                        cartesian_geometry = (
                            self.planner.trajectory_tcp_path_geometry(
                                cartesian_raise_plan
                            )
                        )
                        if not tcp_path_needs_quality_fallback(
                            cartesian_geometry["path_length_m"],
                            cartesian_geometry["chord_length_m"],
                        ):
                            direct_raise_plan = cartesian_raise_plan
                            direct_raise_path_geometry = cartesian_geometry
                            direct_raise_quality_rejected = False
                transport_orientation_attempts.append(
                    {
                        "stage": "direct_clearance_raise",
                        "start_position_m": short_lift_tcp_position,
                        "target_position_m": direct_raise_position,
                        "target_quaternion_wxyz": quaternion,
                        "vertical_delta_m": direct_raise_delta_m,
                        "success": direct_raise_plan.success,
                        "status": direct_raise_plan.status,
                        "elbow_margin_rad": direct_raise_elbow_margin_rad,
                        "minimum_elbow_margin_rad": (
                            SCENE2_DIRECT_RAISE_MIN_ELBOW_MARGIN_RAD
                        ),
                        "tcp_path_geometry": direct_raise_path_geometry,
                        "cartesian_fallback_status": (
                            direct_raise_cartesian_fallback_status
                        ),
                        "quality_rejected": direct_raise_quality_rejected,
                    }
                )
                if direct_raise_plan.success and not direct_raise_quality_rejected:
                    transport_candidates.append(
                        (
                            0.0,
                            0.0,
                            0.0,
                            -1,
                            -1,
                            stationary_plan,
                            direct_raise_plan,
                            None,
                            direct_raise_position,
                            tuple(drop_quaternion),
                        )
                    )
                else:
                    # The package has already completed the physically
                    # validated short lift. A separate vertical-clearance IK
                    # is optional in the open Scene 2 workspace; let the
                    # attached-object drop planner validate a direct route
                    # from this measured pose instead of rejecting the pick.
                    direct_raise_fallback_stationary = True
                    transport_orientation_attempts.append(
                        {
                            "stage": "direct_clearance_raise_fallback",
                            "reason": (
                                "clearance_raise_indirect_or_singular"
                                if direct_raise_quality_rejected
                                else "clearance_raise_ik_unreachable"
                            ),
                            "target_position_m": short_lift_tcp_position,
                            "success": True,
                            "status": "USE_VALIDATED_SHORT_LIFT_STATE",
                        }
                    )
                    transport_candidates.append(
                        (
                            0.0,
                            0.0,
                            0.0,
                            -1,
                            -1,
                            stationary_plan,
                            stationary_plan,
                            None,
                            short_lift_tcp_position,
                            tuple(drop_quaternion),
                        )
                    )
            reorient_position_options = [] if direct_tilted_transport else [
                np.asarray(transport_lift_position, dtype=np.float64)
                + np.asarray(offset, dtype=np.float64)
                for offset in (
                    [0.0, 0.0, 0.02],
                    [0.0, 0.0, 0.06],
                    [-0.05, 0.0, 0.02],
                    [0.0, -0.05, 0.02],
                    [-0.05, -0.05, 0.02],
                )
            ]
            for position_index, reorient_position in enumerate(
                reorient_position_options
            ):
                for roll_index, upright_quaternion in enumerate(drop_quaternions):
                    reorient_plan = self.planner.plan_pose_interpolated(
                        actual_joint_names,
                        actual_joint_positions,
                        reorient_position,
                        upright_quaternion,
                        minimum_duration_s=0.9,
                        maximum_joint_speed_rad_s=min(
                            0.65, self.args.interpolated_joint_speed
                        ),
                        collision_sample_count=32,
                        elbow_singularity_weight=25.0,
                    )
                    transport_orientation_attempts.append(
                        {
                            "stage": "reorient",
                            "position_index": position_index,
                            "target_position_m": reorient_position,
                            "target_quaternion_wxyz": upright_quaternion,
                            "success": reorient_plan.success,
                            "status": reorient_plan.status,
                        }
                    )
                    if not reorient_plan.success:
                        continue
                    for raise_position_index, raise_position in enumerate(
                        (
                            np.asarray(transport_lift_position, dtype=np.float64),
                            np.asarray(transport_lift_position, dtype=np.float64)
                            + np.asarray([-0.06, 0.0, 0.0]),
                            np.asarray(transport_lift_position, dtype=np.float64)
                            + np.asarray([0.0, -0.06, 0.0]),
                            np.asarray(transport_lift_position, dtype=np.float64)
                            + np.asarray([-0.06, -0.06, 0.0]),
                        )
                    ):
                        raise_plan = self.planner.plan_pose_interpolated(
                            actual_joint_names,
                            reorient_plan.selected_goal,
                            raise_position,
                            upright_quaternion,
                            minimum_duration_s=self.args.lift_min_duration,
                            maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                            collision_sample_count=32,
                            elbow_singularity_weight=25.0,
                        )
                        elbow_margin = None
                        if raise_plan.success:
                            elbow_index = tuple(actual_joint_names).index("joint3")
                            elbow_margin = float(
                                np.min(
                                    np.abs(
                                        np.vstack(
                                            [
                                                np.atleast_2d(reorient_plan.positions),
                                                np.atleast_2d(raise_plan.positions)[1:],
                                            ]
                                        )[:, elbow_index]
                                    )
                                )
                            )
                        reorient_positions = np.atleast_2d(reorient_plan.positions)
                        reorient_joint_travel = float(
                            np.sum(np.abs(np.diff(reorient_positions, axis=0)))
                        )
                        raise_joint_travel = None
                        if raise_plan.success:
                            raise_positions = np.atleast_2d(raise_plan.positions)
                            raise_joint_travel = float(
                                np.sum(np.abs(np.diff(raise_positions, axis=0)))
                            )
                        transport_orientation_attempts.append(
                            {
                                "stage": "raise",
                                "reorient_position_index": position_index,
                                "roll_index": roll_index,
                                "position_index": raise_position_index,
                                "target_position_m": raise_position,
                                "target_quaternion_wxyz": upright_quaternion,
                                "success": raise_plan.success,
                                "status": raise_plan.status,
                                "minimum_elbow_margin_rad": elbow_margin,
                                "reorient_joint_travel_rad": reorient_joint_travel,
                                "raise_joint_travel_rad": raise_joint_travel,
                                "singularity_rejected": bool(
                                    elbow_margin is not None and elbow_margin < 0.20
                                ),
                            }
                        )
                        if raise_plan.success and elbow_margin is not None and elbow_margin >= 0.20:
                            transport_candidates.append(
                                (
                                    # All retained branches have adequate elbow
                                    # margin.  Prefer the shortest continuous
                                    # loaded wrist reorientation; choosing the
                                    # largest margin alone can select a long
                                    # roll around the wrist singularity.
                                    reorient_joint_travel,
                                    reorient_joint_travel + raise_joint_travel,
                                    -elbow_margin,
                                    position_index,
                                    raise_position_index,
                                    reorient_plan,
                                    raise_plan,
                                    reorient_position,
                                    raise_position,
                                    tuple(upright_quaternion),
                                )
                            )
            if transport_candidates:
                (
                    _,
                    _,
                    _,
                    _,
                    _,
                    transport_reorient_plan,
                    transport_raise_plan,
                    transport_reorient_position,
                    selected_transport_position,
                    transport_quaternion,
                ) = min(transport_candidates, key=lambda item: item[:5])

            # The early drop plan was launched from the tilted grasp pose so
            # it can overlap the short lift.  It is no longer a valid start
            # once this branch selects an upright carrying wrist.  Plan again
            # from the verified transport-raise endpoint while the two short
            # carry segments execute; this preserves the overlap without
            # bridging a large joint-state discontinuity at predrop.
            post_transport_drop_future = None
            post_transport_drop_submitted = None
            post_transport_drop_launch_hook = None

            def submit_post_transport_drop():
                nonlocal post_transport_drop_future
                nonlocal post_transport_drop_submitted
                if post_transport_drop_future is not None:
                    return
                self.planner.reset_seed()
                post_transport_drop_submitted = time.perf_counter()
                post_transport_drop_future = self.planner_executor.submit(
                    self._plan_drop_from_actual_lift,
                    actual_joint_names,
                    np.asarray(
                        transport_raise_plan.selected_goal, dtype=np.float64
                    ).tolist(),
                    transport_quaternion,
                    drop_options,
                    fast_path_only=True,
                )

            if (
                transport_raise_plan is not None
                and transport_raise_plan.success
                and transport_quaternion is not None
                and getattr(transport_raise_plan, "selected_goal", None) is not None
                and not early_transport_executed
                and not drop_plan_is_trackable(prepared_drop_plan_result)
            ):
                if ACTIVE_SCENE_NAME == "conveyor":
                    # Launch only after execute_trajectory has completed its
                    # planner-dependent path inspection. The planner then runs
                    # in parallel with visible clearance motion without two
                    # threads touching cuRobo at once.
                    post_transport_drop_launch_hook = (
                        submit_post_transport_drop
                    )
                else:
                    submit_post_transport_drop()

            transport_stages_merged = False
            transport_reorient_ok = False
            transport_raise_ok = False
            if (
                transport_reorient_plan is not None
                and transport_raise_plan is not None
                and transport_quaternion is not None
            ):
                transport_chain = self._concatenate_trajectories(
                    "TRANSPORT_REORIENT_AND_RAISE",
                    transport_reorient_plan,
                    transport_raise_plan,
                )
                if transport_chain.success:
                    # No attachment or collision-world event exists between
                    # these legs. Execute them with one controller clock so a
                    # zero-length tilted carry disappears entirely and a real
                    # reorientation cannot pause before the clearance raise.
                    transport_stages_merged = True
                    transport_duration_s = (
                        0.0
                        if direct_tilted_transport
                        else 0.9 + self.args.lift_min_duration
                    )
                    transport_raise_ok = self.execute_trajectory(
                        "transport_raise",
                        transport_chain,
                        cycle_dir,
                        minimum_duration_s=transport_duration_s,
                        playback_start_hook=post_transport_drop_launch_hook,
                    )
                    transport_reorient_ok = transport_raise_ok
            if not transport_stages_merged and transport_reorient_plan is not None:
                transport_reorient_ok = self.execute_trajectory(
                    "transport_reorient",
                    transport_reorient_plan,
                    cycle_dir,
                    minimum_duration_s=0.0 if direct_tilted_transport else 0.9,
                )
                if transport_reorient_ok and transport_raise_plan is not None:
                    direct_raise_duration_s = (
                        0.0
                        if direct_tilted_transport
                        else self.args.lift_min_duration
                    )
                    transport_raise_ok = self.execute_trajectory(
                        "transport_raise",
                        transport_raise_plan,
                        cycle_dir,
                        minimum_duration_s=direct_raise_duration_s,
                        playback_start_hook=post_transport_drop_launch_hook,
                    )
            write_json(
                cycle_dir / "transport_raise_diagnostics.json",
                {
                    "start_joint_state_valid": transport_start_valid,
                    "start_joint_state_status": transport_start_status,
                    "short_lift_parcel_position_w": short_lift_pose,
                    "short_lift_physical_delta_z_m": short_lift_delta_m,
                    "reorient_target_tcp_m": transport_reorient_position,
                    "target_tcp_m": transport_lift_position,
                    "selected_raise_target_tcp_m": selected_transport_position,
                    "reorient_success": transport_reorient_ok,
                    "reorient_and_raise_merged": transport_stages_merged,
                    "lift_to_predrop_executed_with_one_controller": bool(
                        early_transport_executed
                    ),
                    "standalone_transport_raise_elided": bool(
                        early_transport_executed
                    ),
                    "planner_success": bool(
                        transport_raise_plan and transport_raise_plan.success
                    ),
                    "planner_status": (
                        transport_raise_plan.status
                        if transport_raise_plan is not None
                        else "NO_REACHABLE_TRANSPORT_RAISE"
                    ),
                    "orientation_attempts": transport_orientation_attempts,
                    "temporarily_disabled_obstacles": transport_contact_obstacles,
                },
            )
        finally:
            for name in transport_contact_obstacles:
                self.planner.enable_obstacle(name, True)
            self.planner.enable_obstacle(target_name, False)
        if not transport_raise_ok or float(self.gripper.state[0]) != 1.0:
            write_json(
                cycle_dir / "short_lift_physics.json",
                {
                    "protocol": "executed_short_lift_physics_v1",
                    "candidate": int(candidate.source_index),
                    "feasible": False,
                    "source": "executed_surface_gripper_physics",
                    "physical_lift_delta_m": short_lift_delta_m,
                    "minimum_physical_lift_m": minimum_physical_lift_m,
                    "gripper_state": float(self.gripper.state[0]),
                    "reason": "transport_raise_or_attachment_failed",
                },
            )
            self.blacklist.append(candidate.contact_m)
            self._recover_failed_attached_lift(cycle_dir, target_name)
            return False, "transport_raise_failed"
        after_lift = (
            np.asarray(early_lift_event["parcel_position_w"], dtype=np.float64)
            if early_transport_executed and early_lift_event
            else self.parcels.data.object_link_pos_w[0, target_index]
                .detach()
                .cpu()
                .numpy()
                .copy()
        )
        lift_delta = float(after_lift[2] - before_pose[2])
        if (
            lift_delta
            < minimum_physical_lift_m - PHYSICAL_LIFT_MEASUREMENT_TOLERANCE_M
            and not early_transport_executed
        ):
            write_json(
                cycle_dir / "short_lift_physics.json",
                {
                    "protocol": "executed_short_lift_physics_v1",
                    "candidate": int(candidate.source_index),
                    "feasible": False,
                    "source": "executed_surface_gripper_physics",
                    "physical_lift_delta_m": lift_delta,
                    "minimum_physical_lift_m": minimum_physical_lift_m,
                    "gripper_state": float(self.gripper.state[0]),
                    "reason": "minimum_physical_lift_not_reached",
                },
            )
            self.blacklist.append(candidate.contact_m)
            self._recover_failed_attached_lift(cycle_dir, target_name)
            return False, "physical_lift_validation_failed"
        write_json(
            cycle_dir / "short_lift_physics.json",
            {
                "protocol": "executed_short_lift_physics_v1",
                "candidate": int(candidate.source_index),
                "feasible": True,
                "source": "executed_surface_gripper_physics",
                "physical_lift_delta_m": lift_delta,
                "initial_short_lift_delta_m": short_lift_delta_m,
                "minimum_physical_lift_m": minimum_physical_lift_m,
                "gripper_state": float(self.gripper.state[0]),
            },
        )

        context = getattr(self, 'next_pick_context', None)
        if context is not None and context.get('cycle') == cycle_index + 1:
            context['lift_confirmed'] = True
        if early_release_position_reached:
            # Arrival, physical lift and attachment checks have all passed.
            # Open before bookkeeping/planner diagnostics delay the handoff.
            opened = self.command_gripper(close=False, emit_completion_frame=False)
            early_open_event = {
                "ok": bool(opened), "frame": int(self.frame_count),
                "mode": "validated_release_arrival", "transport_ends_at_release": True,
                "arrival_to_open_wall_s": time.perf_counter() - release_arrival_wall,
                "arrival_to_open_sim_s": (self.frame_count-release_arrival_frame)*self.dt,
                "parcel_position_w": (
                    self.parcels.data.object_link_pos_w[0, target_index]
                    .detach().cpu().numpy().copy()
                ),
            }
            write_json(cycle_dir / "release_handoff.json", early_open_event)
            if opened:
                conveyor_advance = start_released_parcel_transport(
                    early_open_event
                )
                self.pending_release_motion = {"cycle_dir": cycle_dir,
                    "wall": time.perf_counter(), "frame": self.frame_count}
                if (os.environ.get('PIPER_PROFILE_RELEASE_HANDOFF') == '1'
                        and cycle_index + 1 < self.args.max_picks):
                    import cProfile
                    profiler = cProfile.Profile()
                    self.pending_release_motion['profiler'] = profiler
                    profiler.enable()

        predicted_drop_attempts = drop_plan_result["attempts"]
        actual_drop_retry = None
        nominal_lift_state_retry = None
        support_contact_drop_retry = None
        transport_aligned_drop_plan = None

        if post_transport_drop_future is not None:
            (
                transport_aligned_drop_plan,
                transport_aligned_wait_wall,
                transport_aligned_wait_steps,
            ) = self._await_planner_while_rendering(
                post_transport_drop_future, "drop_transport_aligned_plan_wait"
            )
            self.stage_timings.append(
                {
                    "stage": "drop_transport_aligned_plan",
                    "category": "planning_with_render",
                    "wall_duration_s": transport_aligned_drop_plan[
                        "wall_duration_s"
                    ],
                    "request_to_result_wall_s": time.perf_counter()
                    - post_transport_drop_submitted,
                    "render_pump_wall_s": transport_aligned_wait_wall,
                    "simulation_duration_s": transport_aligned_wait_steps * self.dt,
                    "steps": transport_aligned_wait_steps,
                    "ok": drop_plan_is_trackable(transport_aligned_drop_plan),
                    "start_joint_source": "transport_raise_selected_goal",
                    "transport_quaternion_wxyz": transport_quaternion,
                }
            )
            if drop_plan_is_trackable(transport_aligned_drop_plan):
                drop_plan_result = transport_aligned_drop_plan

        actual_joint_names, actual_joint_positions = self.joint_state()
        predicted_start_error = None
        predicted_trajectory = drop_plan_result["trajectory"]
        if early_transport_executed:
            predicted_start_error = 0.0
        elif predicted_trajectory is not None and predicted_trajectory.positions is not None:
            predicted_start = np.atleast_2d(predicted_trajectory.positions)[0]
            predicted_start_error = float(
                np.max(
                    np.abs(
                        np.asarray(actual_joint_positions, dtype=np.float64)
                        - np.asarray(predicted_start, dtype=np.float64)
                    )
                )
            )
        drop_target["predicted_actual_start_joint_error_rad"] = predicted_start_error
        retry_from_actual = bool(
            not early_transport_executed
            and (
            predicted_trajectory is None
            or predicted_start_error is None
            or predicted_start_error > 0.05
            or str(drop_plan_result.get("status", "")).startswith(
                "HIGH_CURVATURE_FALLBACK:"
            )
            )
        )
        if retry_from_actual:
            # The held package is still immediately above the slope pile.
            # These conservative RGB-D OBBs are intentionally disabled for
            # the attached-object preflight, but used to be re-enabled for
            # this measured-state retry. That made an otherwise valid lifted
            # state look like a world collision before the planner could
            # produce a transport path. PhysX meshes remain enabled while the
            # returned path is executed; this exemption only unblocks the
            # collision-model start state at the pickup boundary.
            actual_retry_contact_obstacles = [
                name
                for name in self.transport_contact_obstacle_names()
                if name != target_name
            ]
            for name in actual_retry_contact_obstacles:
                self.planner.enable_obstacle(name, False)
            try:
                self.planner.reset_seed()
                retry_future = self.planner_executor.submit(
                    self._plan_drop_from_actual_lift,
                    actual_joint_names,
                    actual_joint_positions,
                    drop_quaternion,
                    drop_options,
                )
                actual_drop_retry, retry_wait_wall, retry_wait_steps = (
                    self._await_planner_while_rendering(
                        retry_future, "drop_actual_state_retry_wait"
                    )
                )
            finally:
                for name in actual_retry_contact_obstacles:
                    self.planner.enable_obstacle(name, True)
            self.stage_timings.append(
                {
                    "stage": "drop_actual_state_retry",
                    "category": "planning_with_render",
                    "wall_duration_s": actual_drop_retry["wall_duration_s"],
                    "render_pump_wall_s": retry_wait_wall,
                    "simulation_duration_s": retry_wait_steps * self.dt,
                    "steps": retry_wait_steps,
                    "ok": drop_plan_is_trackable(actual_drop_retry),
                    "predicted_start_joint_error_rad": predicted_start_error,
                    "temporarily_disabled_start_contact_obstacles": (
                        actual_retry_contact_obstacles
                    ),
                }
            )
            if drop_plan_is_trackable(actual_drop_retry):
                drop_plan_result = actual_drop_retry

        # The transport raise trajectory itself was collision checked with the
        # attached payload.  PhysX can settle a position-drive endpoint a few
        # milliradians away from that nominal goal, which is enough for the
        # conservative sphere model to reject the measured start.  When the
        # deviation remains small, rebuild the next path from the verified
        # nominal endpoint; execution still starts from and tracks the real
        # Isaac state, so this is not a state teleport or a collision bypass.
        nominal_lift_joint_error = None
        nominal_lift_joints = getattr(transport_raise_plan, "selected_goal", None)
        if (
            ACTIVE_SCENE_NAME == "conveyor"
            and not direct_tilted_transport
            and not drop_plan_is_trackable(drop_plan_result)
            and nominal_lift_joints is not None
        ):
            nominal_lift_joints = np.asarray(nominal_lift_joints, dtype=np.float64)
            nominal_lift_joint_error = float(
                np.max(
                    np.abs(
                        np.asarray(actual_joint_positions, dtype=np.float64)
                        - nominal_lift_joints
                    )
                )
            )
            if nominal_lift_joint_error <= 0.012:
                nominal_retry_contact_obstacles = [
                    name
                    for name in self.transport_contact_obstacle_names()
                    if name != target_name
                ]
                for name in nominal_retry_contact_obstacles:
                    self.planner.enable_obstacle(name, False)
                try:
                    self.planner.reset_seed()
                    nominal_retry_future = self.planner_executor.submit(
                        self._plan_drop_from_actual_lift,
                        actual_joint_names,
                        nominal_lift_joints.tolist(),
                        drop_quaternion,
                        drop_options,
                    )
                    (
                        nominal_lift_state_retry,
                        nominal_retry_wait_wall,
                        nominal_retry_wait_steps,
                    ) = self._await_planner_while_rendering(
                        nominal_retry_future, "drop_nominal_lift_state_retry_wait"
                    )
                finally:
                    for name in nominal_retry_contact_obstacles:
                        self.planner.enable_obstacle(name, True)
                self.stage_timings.append(
                    {
                        "stage": "drop_nominal_lift_state_retry",
                        "category": "planning_with_render",
                        "wall_duration_s": nominal_lift_state_retry[
                            "wall_duration_s"
                        ],
                        "render_pump_wall_s": nominal_retry_wait_wall,
                        "simulation_duration_s": nominal_retry_wait_steps * self.dt,
                        "steps": nominal_retry_wait_steps,
                        "ok": drop_plan_is_trackable(nominal_lift_state_retry),
                        "nominal_lift_joint_error_rad": nominal_lift_joint_error,
                        "temporarily_disabled_start_contact_obstacles": (
                            nominal_retry_contact_obstacles
                        ),
                    }
                )
                if drop_plan_is_trackable(nominal_lift_state_retry):
                    drop_plan_result = nominal_lift_state_retry

        # Planning overlaps simulated time so the viewport and PhysX remain
        # responsive. A carried parcel can nevertheless settle the position
        # drive far enough during that wait that the valid plan no longer
        # starts at the measured joint state. Stop at the measured pose, then
        # rebuild once from that exact state; never bridge a large mismatch.
        predrop_start_replan = None
        predrop_start_error = None
        if drop_plan_is_trackable(drop_plan_result) and not early_transport_executed:
            current_joint_names, current_joint_positions = self.joint_state()
            planned_start = np.atleast_2d(drop_plan_result["trajectory"].positions)[0]
            predrop_start_error = float(
                np.max(
                    np.abs(
                        np.asarray(current_joint_positions, dtype=np.float64)
                        - np.asarray(planned_start, dtype=np.float64)
                    )
                )
            )
            if predrop_start_error > 0.20:
                held_joints = torch.as_tensor(
                    np.asarray(current_joint_positions, dtype=np.float32)[None]
                )
                self.robot.set_joint_position_target(
                    held_joints, joint_ids=self.arm_joint_ids
                )
                self.robot.set_joint_velocity_target(
                    torch.zeros_like(held_joints), joint_ids=self.arm_joint_ids
                )
                self._step_many(12, render_every=3)
                current_joint_names, current_joint_positions = self.joint_state()
                start_replan_obstacles = [
                    name
                    for name in self.transport_contact_obstacle_names()
                    if name != target_name
                ]
                for name in start_replan_obstacles:
                    self.planner.enable_obstacle(name, False)
                try:
                    self.planner.reset_seed()
                    start_replan_future = self.planner_executor.submit(
                        self._plan_drop_from_actual_lift,
                        current_joint_names,
                        current_joint_positions,
                        drop_quaternion,
                        drop_options,
                    )
                    (
                        predrop_start_replan,
                        start_replan_wait_wall,
                        start_replan_wait_steps,
                    ) = self._await_planner_while_rendering(
                        start_replan_future, "predrop_start_state_replan_wait"
                    )
                finally:
                    for name in start_replan_obstacles:
                        self.planner.enable_obstacle(name, True)
                self.stage_timings.append(
                    {
                        "stage": "predrop_start_state_replan",
                        "category": "planning_with_render",
                        "wall_duration_s": predrop_start_replan["wall_duration_s"],
                        "render_pump_wall_s": start_replan_wait_wall,
                        "simulation_duration_s": start_replan_wait_steps * self.dt,
                        "steps": start_replan_wait_steps,
                        "ok": drop_plan_is_trackable(predrop_start_replan),
                        "initial_start_error_rad": predrop_start_error,
                        "temporarily_disabled_start_contact_obstacles": (
                            start_replan_obstacles
                        ),
                    }
                )
                if drop_plan_is_trackable(predrop_start_replan):
                    drop_plan_result = predrop_start_replan
        elif early_transport_executed:
            predrop_start_error = 0.0

        predrop_plan = drop_plan_result["trajectory"]
        release_plan = drop_plan_result.get("release_trajectory")
        selected_drop_option = drop_plan_result["selected_option"]
        executed_drop_quaternion = tuple(
            selected_drop_option.get("drop_quaternion_wxyz", drop_quaternion)
        ) if selected_drop_option is not None else drop_quaternion
        predrop_position = (
            tuple(selected_drop_option["predrop_position"])
            if selected_drop_option is not None
            else None
        )
        release_position = (
            tuple(selected_drop_option["release_position"])
            if selected_drop_option is not None
            else None
        )
        if selected_drop_option is not None:
            drop_target['requested_release_position'] = list(drop_target['release_position'])
            drop_target['release_position'] = list(release_position)
            drop_target['predrop_position'] = list(predrop_position)
            drop_target['payload_release_geometry'] = selected_drop_option.get('payload_release_geometry')
        drop_target["planning_mode"] = (
            "parallel_actual_state_nominal_lift_retry"
            if nominal_lift_state_retry is not None
            and nominal_lift_state_retry["trajectory"] is not None
            else
            "parallel_actual_state_support_contact_retry"
            if support_contact_drop_retry is not None
            and support_contact_drop_retry["trajectory"] is not None
            else
            "parallel_then_actual_state_retry"
            if actual_drop_retry is not None
            else "parallel_with_lift"
        )
        drop_target["support_contact_retry"] = {
            "attempted": support_contact_drop_retry is not None,
            "success": bool(
                support_contact_drop_retry
                and support_contact_drop_retry["trajectory"] is not None
            ),
            "temporarily_disabled_obstacles": (
                self.release_egress_obstacle_names()
                if support_contact_drop_retry is not None
                else []
            ),
        }
        drop_target["nominal_lift_state_retry"] = {
            "attempted": nominal_lift_state_retry is not None,
            "success": bool(
                nominal_lift_state_retry
                and nominal_lift_state_retry["trajectory"] is not None
            ),
            "nominal_lift_joint_error_rad": nominal_lift_joint_error,
        }
        drop_target["actual_drop_retry"] = {
            "attempted": actual_drop_retry is not None,
            "success": drop_plan_is_trackable(actual_drop_retry),
            "status": (
                actual_drop_retry.get("status")
                if actual_drop_retry is not None
                else None
            ),
            "wall_duration_s": (
                actual_drop_retry.get("wall_duration_s")
                if actual_drop_retry is not None
                else None
            ),
            "attempts": (
                actual_drop_retry.get("attempts", [])
                if actual_drop_retry is not None
                else []
            ),
        }
        drop_target["predrop_start_state_replan"] = {
            "attempted": predrop_start_replan is not None,
            "success": drop_plan_is_trackable(predrop_start_replan),
            "initial_start_error_rad": predrop_start_error,
        }
        drop_target["planning_attempts"] = drop_plan_result["attempts"]
        drop_target["predicted_lift_planning_attempts"] = predicted_drop_attempts
        drop_target["lift_ik_candidate_count"] = len(
            drop_plan_result["lift_ik_candidates"]
        )
        release_segment = drop_plan_result.get("release_segment")
        drop_target["release_segment_validation"] = (
            {
                "success": release_segment["success"],
                "acceptable": bool(release_segment["acceptable"]),
                "status": release_segment["status"],
                "sample_count": release_segment.get("sample_count", 0),
                "distance_m": release_segment.get("distance_m", 0.0),
            }
            if release_segment is not None
            else None
        )
        drop_target["planning_wall_duration_s"] = drop_plan_result["wall_duration_s"]
        drop_target["post_lift_wait_wall_s"] = drop_wait_wall
        drop_target["post_lift_wait_steps"] = drop_wait_steps
        if predrop_plan is not None and predrop_plan.positions is not None:
            _, actual_lift_joints = self.joint_state()
            planned_start = np.atleast_2d(predrop_plan.positions)[0]
            drop_target["actual_to_planned_start_joint_error_rad"] = float(
                np.max(
                    np.abs(
                        np.asarray(actual_lift_joints, dtype=np.float64)
                        - np.asarray(planned_start, dtype=np.float64)
                    )
                )
            )
        write_json(cycle_dir / "drop_target.json", drop_target)
        predrop_tcp_path_length = (
            self.planner.trajectory_tcp_path_efficiency(predrop_plan)
            * float(
                np.linalg.norm(
                    np.asarray(predrop_position, dtype=np.float64)
                    - np.asarray(lift_position, dtype=np.float64)
                )
            )
            if predrop_plan is not None and predrop_position is not None
            else 0.0
        )
        transport_duration = max(
            self.args.transport_min_duration,
            predrop_tcp_path_length
            / min(self.args.transport_tcp_speed, ROBOT_TCP_SPEED_LIMIT_M_S),
        )
        drop_target["predrop_tcp_path_length_m"] = predrop_tcp_path_length
        drop_target["transport_execution_duration_s"] = transport_duration
        write_json(cycle_dir / "drop_target.json", drop_target)
        predrop_ready = bool(
            drop_plan_is_trackable(drop_plan_result)
            and predrop_plan is not None
            and release_plan is not None
        )
        if predrop_ready and self.planner.robot_family == 'piper' and self.lookahead_planner is not None:
            self._set_next_pick_release_context(
                cycle_index, target_name, actual_target_name,
                release_plan.joint_names, release_plan.selected_goal)
            self._submit_next_pick_if_ready(cycle_index)
        predrop_ok = bool(
            predrop_ready
            and (
                early_transport_executed
                or self.execute_trajectory(
                "predrop",
                predrop_plan,
                cycle_dir,
                minimum_duration_s=transport_duration,
                step_hook=(
                    lambda: self._start_scene2_prefetch_when_camera_clear(
                        cycle_index
                    )
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else None
                ),
                )
            )
        )
        predrop_recovery = None
        if ACTIVE_SCENE_NAME == "conveyor" and predrop_ready and not predrop_ok:
            recovery_joint_names, recovery_joint_positions = self.joint_state()
            recovery_obstacles = list(
                dict.fromkeys(
                    [
                        *self.release_egress_obstacle_names(),
                        *[
                            name
                            for name in self.transport_contact_obstacle_names()
                            if name != target_name
                        ],
                    ]
                )
            )
            for name in recovery_obstacles:
                self.planner.enable_obstacle(name, False)
            recovery_started = time.perf_counter()
            try:
                self.planner.reset_seed()
                predrop_recovery = self._plan_drop_from_actual_lift(
                    recovery_joint_names,
                    recovery_joint_positions,
                    executed_drop_quaternion,
                    [selected_drop_option],
                    fast_path_only=True,
                )
            finally:
                for name in recovery_obstacles:
                    self.planner.enable_obstacle(name, True)
            recovery_plan = predrop_recovery.get("trajectory")
            recovery_release = predrop_recovery.get("release_trajectory")
            recovery_trackable = bool(
                drop_plan_is_trackable(predrop_recovery)
                and recovery_plan is not None
                and recovery_release is not None
            )
            self.stage_timings.append(
                {
                    "stage": "predrop_execution_replan",
                    "category": "planning_with_render",
                    "wall_duration_s": time.perf_counter() - recovery_started,
                    "simulation_duration_s": 0.0,
                    "steps": 0,
                    "ok": recovery_trackable,
                    "temporarily_disabled_obstacles": recovery_obstacles,
                }
            )
            if recovery_trackable:
                recovery_path_length = self.planner.joint_path_tcp_metrics(
                    recovery_plan.joint_names,
                    np.atleast_2d(recovery_plan.positions),
                    recovery_plan.interpolation_dt,
                )["path_length_m"]
                predrop_ok = self.execute_trajectory(
                    "predrop_recovery",
                    recovery_plan,
                    cycle_dir,
                    minimum_duration_s=max(
                        1.2,
                        recovery_path_length / 0.35,
                    ),
                    step_hook=lambda: self._start_scene2_prefetch_when_camera_clear(
                        cycle_index
                    ),
                )
                if predrop_ok:
                    release_plan = recovery_release
            write_json(
                cycle_dir / "predrop_execution_recovery.json",
                {
                    "attempted": True,
                    "planner_status": predrop_recovery.get("status"),
                    "planner_success": recovery_trackable,
                    "execution_success": predrop_ok,
                    "temporarily_disabled_obstacles": recovery_obstacles,
                },
            )
        if not predrop_ok:
            self.blacklist.append(candidate.contact_m)
            # The payload is physically attached at this point. Returning to
            # a stale pregrasp target and opening the cup can release it above
            # the floor if the transport has already crossed the chute edge.
            # Hold the measured pose and terminate this run for an operator or
            # higher-level recovery policy rather than converting a planning
            # miss into an unsafe dropped parcel.
            self.active_stage = "payload_safe_stop"
            held_joints = self.robot.data.joint_pos[:, self.arm_joint_ids].clone()
            self.robot.set_joint_position_target(
                held_joints, joint_ids=self.arm_joint_ids
            )
            self.robot.set_joint_velocity_target(
                torch.zeros_like(held_joints), joint_ids=self.arm_joint_ids
            )
            self._step_many(20, render_every=5)
            _, safe_stop_ee_position, safe_stop_ee_quaternion = (
                self.surface_gripper_tip_pose()
            )
            safe_stop_tcp_position = (
                safe_stop_ee_position
                + quat_wxyz_to_matrix(safe_stop_ee_quaternion)
                @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
            )
            write_json(
                cycle_dir / "payload_safe_stop.json",
                {
                    "reason": "predrop_execution_failed",
                    "planner_collision_snapshot": self.planner.collision_diagnostic_snapshot(),
                    "payload_attached": True,
                    "target": actual_target_name,
                    "joint_positions": held_joints[0].detach().cpu().numpy(),
                    "tcp_position_b": safe_stop_tcp_position,
                    "parcel_position_w": (
                        self.parcels.data.object_link_pos_w[0, target_index]
                        .detach()
                        .cpu()
                        .numpy()
                    ),
                    "parcel_quaternion_wxyz": (
                        self.parcels.data.object_link_quat_w[0, target_index]
                        .detach()
                        .cpu()
                        .numpy()
                    ),
                },
            )
            return False, "payload_safe_stop"
        retreat_position = (
            predrop_position[0],
            predrop_position[1],
            (
                predrop_position[2]
                if ACTIVE_SCENE_NAME == "conveyor"
                else TRANSPORT_CLEARANCE_TCP_Z_M
            ),
        )
        retreat_future = None
        retreat_submitted_at = None
        release_transition_used = False
        release_transition_ok = False
        release_event = {}
        release_execution_plan = release_plan
        if early_release_position_reached:
            # The loaded transport already traversed the checked downstroke.
            # Release at its endpoint; retain the original reverse path for retreat.
            endpoint = np.atleast_2d(release_plan.positions)[-1:].copy()
            release_execution_plan = PlannedTrajectory(
                True, "ALREADY_AT_CHECKED_RELEASE_POSE", release_plan.joint_names,
                positions=endpoint, velocities=np.zeros_like(endpoint),
                selected_goal=endpoint[0], interpolation_dt=release_plan.interpolation_dt,
            )

        def submit_release_retreat_plan():
            nonlocal retreat_future, retreat_submitted_at
            if ACTIVE_SCENE_NAME != "conveyor" or retreat_future is not None:
                return
            # cuRobo is no longer needed by trajectory playback after this
            # hook. Remove only its collision proxy while the physical cup
            # continues the already checked lowering path, then plan egress
            # from the exact planned endpoint in parallel with that motion.
            self.planner.detach_object()
            retreat_submitted_at = time.perf_counter()
            retreat_future = self.planner_executor.submit(
                self.planner.plan_pose_interpolated,
                release_plan.joint_names,
                release_plan.selected_goal,
                retreat_position,
                executed_drop_quaternion,
                minimum_duration_s=self.args.release_retreat_duration,
                maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                allow_start_state_collision=True,
                # Scene 2 retreats to the exact predrop pose. Reuse the
                # already executed lower segment's start joint state instead
                # of solving the same Cartesian goal again and risking a
                # longer equivalent UR10 IK branch.
                selected_goal_positions=np.atleast_2d(
                    release_plan.positions
                )[0],
            )

        direct_release_handoff = False
        retreat_plan_started = time.perf_counter()
        if ACTIVE_SCENE_NAME == "conveyor":
            overlapped_retreat_plan = None
            overlap_wait_wall = 0.0
            overlap_wait_steps = 0
            # The collision-checked lower segment is reversible. After release
            # the robot has no payload, so replay its exact joint path backward
            # instead of running another IK/collision query at this event.
            self.planner.detach_object()
            retreat_positions = np.atleast_2d(release_plan.positions)[::-1].copy()
            next_frame_captured = bool(
                self.prefetched_perception is not None
                and self.prefetched_perception["cycle"] == cycle_index + 1
                and self.prefetched_perception["source"] == "camera_clear_during_transport"
            )
            short_retreat = False
            next_pick_overlap_transit = False
            context = getattr(self, 'next_pick_context', None)
            pending_direct_release = bool(
                self.planner.robot_family == 'piper'
                and not early_open_event and context is not None
                and context.get('cycle') == cycle_index + 1
                and context.get('release_plan_ready')
                and not self.args.return_home_between_picks)
            if pending_direct_release:
                direct_release_handoff = True
                retreat_positions = np.atleast_2d(release_plan.positions)[-1:].copy()
            if self.planner.robot_family == "piper" and early_open_event and early_open_event["ok"]:
                measured_names, measured_positions = self.joint_state()
                measured_valid, _ = self.planner.check_state(measured_names, measured_positions)
                context = getattr(self, "next_pick_context", None)
                overlap_positions = (
                    np.asarray(
                        context.get("post_release_transit_positions"),
                        dtype=np.float64,
                    ).copy()
                    if context is not None
                    and context.get("cycle") == cycle_index + 1
                    and context.get("post_release_transit_positions") is not None
                    else None
                )
                if measured_valid and overlap_positions is not None and len(overlap_positions) > 1:
                    overlap_positions[0] = np.asarray(
                        measured_positions, dtype=np.float64
                    )
                    next_pick_overlap_transit = bool(
                        all(
                            self.planner.check_states(
                                measured_names, overlap_positions
                            )
                        )
                    )
                    if next_pick_overlap_transit:
                        retreat_positions = overlap_positions
                direct_context_matches = bool(
                    context is not None
                    and context.get("cycle") == cycle_index + 1
                    and context.get("departure_mode") == "direct_next_pick"
                    and np.max(np.abs(np.asarray(context["release_joints"])
                                      - measured_positions)) <= .04
                )
                # A stationary handoff does not execute an unchecked escape.
                # Existing cup/parcel overlap is validated on the next full
                # approach by check_release_departure before any motion.
                direct_release_handoff = bool(
                    (measured_valid or direct_context_matches)
                    and not next_pick_overlap_transit
                )
                if direct_release_handoff:
                    retreat_positions = np.asarray(measured_positions)[None].copy()
            if (
                self.planner.robot_family == "piper"
                and not direct_release_handoff
                and not next_pick_overlap_transit
            ):
                from isaaclab_pipeline.piper_camera_kinematics import camera_link_points
                release_tcp, _ = self.planner.tcp_pose(
                    release_plan.joint_names, retreat_positions[0])
                for index, row in enumerate(retreat_positions[1:-1], 1):
                    endpoint_tcp, _ = self.planner.tcp_pose(release_plan.joint_names, row)
                    if endpoint_tcp[2] - release_tcp[2] < .04:
                        continue
                    if scene2_camera_egress_required(
                        endpoint_tcp,
                        scene2_robot_links_clear_of_slope_camera(camera_link_points(row)),
                        next_frame_captured=next_frame_captured,
                        minimum_tcp_z_m=self.minimum_continuous_hold_tcp_z,
                    ):
                        continue
                    prefix = smooth_path_prefix(retreat_positions, index)
                    if all(self.planner.check_states(release_plan.joint_names, prefix)):
                        retreat_positions = prefix
                        short_retreat = True
                    break
            retreat_plan = PlannedTrajectory(
                success=True,
                status=("NEXT_PICK_OVERLAP_TRANSIT" if next_pick_overlap_transit else
                        "DIRECT_FROM_MEASURED_RELEASE" if direct_release_handoff else
                        "SHORT_CHECKED_RELEASE_RETREAT" if short_retreat
                        else "REVERSED_COLLISION_CHECKED_RELEASE_PATH"),
                joint_names=release_plan.joint_names,
                positions=retreat_positions,
                velocities=(
                    np.gradient(
                        retreat_positions,
                        release_plan.interpolation_dt,
                        axis=0,
                    )
                    if len(retreat_positions) > 1
                    else np.zeros_like(retreat_positions)
                ),
                selected_goal=retreat_positions[-1],
                interpolation_dt=release_plan.interpolation_dt,
            )
            links_clear, link_points_b = self._scene2_moving_links_clear_of_camera()
            # The decision concerns the end of the reversed downstroke, not
            # the current low release pose. Predict all links from URDF FK;
            # actual capture still checks all live links independently.
            retreat_tcp_b, _ = self.planner.tcp_pose(
                retreat_plan.joint_names, retreat_plan.selected_goal
            )
            from isaaclab_pipeline.piper_camera_kinematics import camera_link_points
            planned_link_points_b = camera_link_points(retreat_plan.selected_goal)
            planned_links_clear = scene2_robot_links_clear_of_slope_camera(planned_link_points_b)
            next_frame_captured = bool(
                self.prefetched_perception is not None
                and self.prefetched_perception["cycle"] == cycle_index + 1
                and self.prefetched_perception["source"] == "camera_clear_during_transport"
            )
            egress_required = scene2_camera_egress_required(
                retreat_tcp_b, planned_links_clear,
                next_frame_captured=next_frame_captured,
                minimum_tcp_z_m=self.minimum_continuous_hold_tcp_z,
            )
            camera_egress_plan = PlannedTrajectory(
                False, "CAMERA_EGRESS_NOT_REQUIRED", retreat_plan.joint_names
            )
            if egress_required and self.planner.robot_family != "piper":
                camera_egress_plan = self.planner.plan_pose_interpolated(
                    retreat_plan.joint_names,
                    retreat_plan.selected_goal,
                    SCENE2_CAMERA_EGRESS_TCP_B_M,
                    executed_drop_quaternion,
                    minimum_duration_s=self.args.release_retreat_duration,
                    maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
                    allow_start_state_collision=True,
                )
            write_json(cycle_dir / "camera_egress_decision.json", {
                "direct_release_handoff": direct_release_handoff,
                "next_pick_overlap_transit": next_pick_overlap_transit,
                "short_retreat": short_retreat,
                "minimum_release_withdrawal_m": .04 if short_retreat else None,
                "required": egress_required,
                "next_frame_captured": next_frame_captured,
                "predrop_links_clear": links_clear,
                "predrop_link_points_b_m": link_points_b,
                "planned_retreat_tcp_b_m": retreat_tcp_b,
                "planned_retreat_links_clear": planned_links_clear,
                "planned_retreat_link_points_b_m": planned_link_points_b,
                "planner_status": camera_egress_plan.status,
                "appended": bool(camera_egress_plan.success),
            })
            release_transition = self._concatenate_trajectories(
                "EVENT_DRIVEN_RELEASE_TRANSITION",
                release_execution_plan,
                retreat_plan,
                camera_egress_plan if camera_egress_plan.success else None,
            )
            retreat_plan_wall = time.perf_counter() - retreat_plan_started
            if direct_release_handoff and early_open_event and early_open_event['ok']:
                release_transition_used = True
                release_transition_ok = True
                release_event = early_open_event
                release_frame = int(release_event["frame"])
                retreat_planner_mode = "direct_from_measured_release"
                self._start_scene2_prefetch_when_camera_clear(cycle_index)
            elif release_transition.success:
                release_transition_used = True
                release_boundary_index = len(
                    np.atleast_2d(release_execution_plan.positions)
                ) - 1
                camera_egress_boundary_index = (
                    release_boundary_index
                    + len(np.atleast_2d(retreat_plan.positions))
                    - 1
                )

                def release_at_boundary():
                    nonlocal release_event, conveyor_advance
                    if early_open_event is not None and early_open_event["ok"]:
                        release_event = early_open_event
                        return release_event
                    opened = self.command_gripper(
                        close=False,
                        emit_completion_frame=False,
                    )
                    release_event = {
                        "ok": bool(opened),
                        "frame": int(self.frame_count),
                        "mode": "continuous_velocity_waypoint_event",
                        "transport_ends_at_release": early_release_position_reached,
                        "parcel_position_w": (
                            self.parcels.data.object_link_pos_w[0, target_index]
                            .detach().cpu().numpy().copy()
                        ),
                        "arrival_to_open_wall_s": (
                            time.perf_counter() - release_arrival_wall
                            if release_arrival_wall is not None else None
                        ),
                        "arrival_to_open_sim_s": (
                            (self.frame_count - release_arrival_frame) * self.dt
                            if release_arrival_frame is not None else None
                        ),
                    }
                    write_json(cycle_dir / "release_handoff.json", release_event)
                    conveyor_advance = start_released_parcel_transport(
                        release_event
                    )
                    if opened:
                        self.pending_release_motion = {'cycle_dir': cycle_dir,
                                                       'wall': time.perf_counter(), 'frame': self.frame_count}
                    return release_event

                release_transition_ok = self.execute_trajectory(
                    "release_transition",
                    release_transition,
                    cycle_dir,
                    minimum_duration_s=(
                        self.args.release_lower_duration
                        + self.args.release_retreat_duration
                    ),
                    settle_steps=0,
                    joint_tracking_tolerance_rad=0.05,
                    waypoint_events=[
                        {
                            "name": "surface_gripper_release",
                            "waypoint_index": release_boundary_index,
                            "callback": release_at_boundary,
                            "stage_after": (
                                "next_candidate_planning_transit"
                                if next_pick_overlap_transit
                                else "release_retreat"
                            ),
                        }
                    ],
                    trace_stage=(
                        "release_lower"
                        if release_boundary_index > 0
                        else "next_candidate_planning_transit"
                        if next_pick_overlap_transit
                        else "release_retreat"
                    ),
                    motion_phases=[
                        *([{
                            "stage": "release_lower",
                            "waypoint_index": 0,
                            "minimum_duration_s": self.args.release_lower_duration,
                        }] if release_boundary_index > 0 else []),
                        {
                            "stage": (
                                "next_candidate_planning_transit"
                                if next_pick_overlap_transit
                                else "release_retreat"
                            ),
                            "waypoint_index": release_boundary_index,
                            "minimum_duration_s": self.args.release_retreat_duration,
                        },
                        *(
                            [
                                {
                                    "stage": "perception_transit",
                                    "waypoint_index": camera_egress_boundary_index,
                                    "minimum_duration_s": 0.0,
                                }
                            ]
                            if camera_egress_plan.success
                            else []
                        ),
                    ],
                    step_hook=lambda: self._start_scene2_prefetch_when_camera_clear(
                        cycle_index
                    ),
                )
                if not release_event:
                    # A tracking abort before the event boundary must not leave
                    # the payload attached while the recovery path is planned.
                    opened = self.command_gripper(close=False)
                    release_event = {
                        "ok": bool(opened),
                        "frame": int(self.frame_count),
                        "mode": "transition_abort_release_fallback",
                        "parcel_position_w": (
                            self.parcels.data.object_link_pos_w[0, target_index]
                            .detach().cpu().numpy().copy()
                        ),
                    }
                    conveyor_advance = start_released_parcel_transport(
                        release_event
                    )
                release_frame = int(
                    release_event.get("frame", self.frame_count)
                )
                retreat_planner_mode = (
                    "event_driven_reversed_release_with_camera_egress"
                    if camera_egress_plan.success
                    else "event_driven_reversed_release_leg"
                )
            else:
                retreat_planner_mode = "event_driven_transition_plan_failed"
        else:
            retreat_plan = drop_plan_result.get("retreat_trajectory")
            retreat_planner_mode = "preplanned_with_drop"
            if retreat_plan is None or not retreat_plan.success:
                retreat_joint_names, retreat_joint_positions = self.joint_state()
                retreat_plan = self._plan_release_egress(
                    retreat_joint_names,
                    retreat_joint_positions,
                    retreat_position,
                    executed_drop_quaternion,
                )
                retreat_planner_mode = "runtime_fallback"
        if not release_transition_used:
            retreat_plan_wall = time.perf_counter() - retreat_plan_started
        if release_transition_used:
            release_lower_ok = bool(release_transition_ok and release_event.get("ok"))
            release_mode = (
                "direct_from_measured_release" if direct_release_handoff and release_lower_ok else
                "event_driven_lower_release_retreat"
                if release_lower_ok
                else "event_driven_release_failed"
            )
        else:
            release_lower_ok = self.execute_trajectory(
                "release_lower",
                release_execution_plan,
                cycle_dir,
                minimum_duration_s=self.args.release_lower_duration,
                settle_steps=20,
                joint_tracking_tolerance_rad=0.05,
                playback_start_hook=submit_release_retreat_plan,
            )
            release_mode = "lowered" if release_lower_ok else "predrop_fallback"
            opened = self.command_gripper(close=False)
            release_lower_ok = bool(release_lower_ok and opened)
            release_event = {
                "ok": bool(opened),
                "frame": int(self.frame_count),
                "mode": "separate_release_fallback",
                "parcel_position_w": (
                    self.parcels.data.object_link_pos_w[0, target_index]
                    .detach().cpu().numpy().copy()
                ),
            }
            conveyor_advance = start_released_parcel_transport(release_event)
            if retreat_future is None:
                self.planner.detach_object()
            release_frame = int(release_event["frame"])
            if ACTIVE_SCENE_NAME == "conveyor" and retreat_future is not None:
                retreat_plan, overlap_wait_wall, overlap_wait_steps = (
                    self._await_planner_while_rendering(
                        retreat_future, "release_retreat_plan_wait"
                    )
                )
                retreat_planner_mode = "separate_release_fallback"
        transit_plan = None
        transit_plan_wall = 0.0
        if (
            retreat_plan.success
            and ACTIVE_SCENE_NAME != "conveyor"
            and cycle_index + 1 < self.args.max_picks
            and not self.args.return_home_between_picks
            and not self.args.disable_perception_transit
        ):
            transit_plan_started = time.perf_counter()
            transit_plan = self.planner.plan_pose_interpolated(
                retreat_plan.joint_names,
                retreat_plan.selected_goal,
                PERCEPTION_TRANSIT_TCP_M,
                executed_drop_quaternion,
                minimum_duration_s=max(0.9, self.args.perception_transit_seconds),
                maximum_joint_speed_rad_s=self.args.interpolated_joint_speed,
            )
            transit_plan_wall = time.perf_counter() - transit_plan_started
        self.stage_timings.append(
            {
                "stage": "release_retreat_planning",
                "category": retreat_planner_mode,
                "wall_duration_s": retreat_plan_wall,
                "simulation_duration_s": 0.0,
                "steps": 0,
                "ok": bool(retreat_plan.success),
                "status": retreat_plan.status,
                "submitted_during_release_lower": bool(
                    retreat_submitted_at is not None
                ),
                "request_to_result_wall_s": (
                    time.perf_counter() - retreat_submitted_at
                    if retreat_submitted_at is not None
                    else retreat_plan_wall
                ),
                "residual_wait_wall_s": (
                    overlap_wait_wall
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else 0.0
                ),
                "residual_wait_steps": (
                    overlap_wait_steps
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else 0
                ),
            }
        )
        if transit_plan is not None:
            self.stage_timings.append(
                {
                    "stage": "perception_transit_preplanning",
                    "category": "collision_checked_interpolation",
                    "wall_duration_s": transit_plan_wall,
                    "simulation_duration_s": 0.0,
                    "steps": 0,
                    "ok": bool(transit_plan.success),
                    "status": transit_plan.status,
                }
            )
        prefetched = (
            self.prefetched_perception
            if ACTIVE_SCENE_NAME == "conveyor"
            else None
        )
        if (
            ACTIVE_SCENE_NAME != "conveyor"
            and
            not self.args.return_home_between_picks
            and not self.args.disable_perception_transit
        ):
            # Keep model inference off the visible lowering stage. The worker
            # can overlap retreat and transit without slowing the release.
            prefetched = self._prefetch_next_perception(
                cycle_index, transit_trajectory=transit_plan
            )
        retreat_stage = (
            "release_retreat" if release_lower_ok else "release_fallback_retreat"
        )
        retreat_controller_ok = bool(release_transition_ok)
        if not release_transition_used:
            retreat_controller_ok = bool(
                retreat_plan.success
                and self.execute_trajectory(
                    retreat_stage,
                    retreat_plan,
                    cycle_dir,
                    settle_steps=10,
                )
            )
        if not retreat_controller_ok and ACTIVE_SCENE_NAME == "conveyor":
            recovery_joint_names, recovery_joint_positions = self.joint_state()
            retreat_recovery_started = time.perf_counter()
            retreat_recovery = self.planner.plan_pose_interpolated(
                recovery_joint_names,
                recovery_joint_positions,
                retreat_position,
                executed_drop_quaternion,
                minimum_duration_s=self.args.release_retreat_duration,
                maximum_joint_speed_rad_s=min(
                    0.55, self.args.interpolated_joint_speed
                ),
                allow_start_state_collision=True,
            )
            self.stage_timings.append(
                {
                    "stage": "release_retreat_measured_replan",
                    "category": "collision_checked_interpolation",
                    "wall_duration_s": (
                        time.perf_counter() - retreat_recovery_started
                    ),
                    "simulation_duration_s": 0.0,
                    "steps": 0,
                    "ok": bool(retreat_recovery.success),
                    "status": retreat_recovery.status,
                }
            )
            retreat_controller_ok = bool(
                retreat_recovery.success
                and self.execute_trajectory(
                    "release_retreat_recovery",
                    retreat_recovery,
                    cycle_dir,
                    settle_steps=10,
                )
            )
        if not retreat_controller_ok:
            retreat_controller_ok = self.move_tcp_recovery(
                f"{retreat_stage}_dls_fallback",
                retreat_position,
                executed_drop_quaternion,
                timeout=8.0,
                position_tolerance=FREE_SPACE_TCP_TOLERANCE_M,
            )
        settle_steps = int(round(self.args.release_settle_seconds / self.dt))
        retreat_settle_steps = self.frame_count - release_frame
        remaining_settle_steps = (
            0
            if ACTIVE_SCENE_NAME == "conveyor"
            else max(0, settle_steps - retreat_settle_steps)
        )
        settle_budget_steps = remaining_settle_steps
        stable_observations = 0
        stable_observations_at_retreat_end = 0
        settle_wait_started = time.perf_counter()
        if remaining_settle_steps:
            self.active_stage = "release_settle_remainder"
            self._step_many(remaining_settle_steps, render_every=5)
        self.stage_timings.append({
            "stage": "release_stability_wait", "category": "release_feedback",
            "wall_duration_s": time.perf_counter() - settle_wait_started,
            "simulation_duration_s": remaining_settle_steps * self.dt,
            "steps": remaining_settle_steps,
            "observations_during_retreat": stable_observations_at_retreat_end,
            "stable_observations": stable_observations,
        })
        post_retreat_joint_names, post_retreat_joint_positions = self.joint_state()
        post_retreat_state_valid, post_retreat_state_status = (
            self.planner.check_state(
                post_retreat_joint_names, post_retreat_joint_positions
            )
        )
        post_retreat_clearance_escape = False
        if (ACTIVE_SCENE_NAME == "conveyor" and not post_retreat_state_valid
                and self.planner.robot_family == "piper"):
            post_retreat_clearance_escape = self.recover_piper_camera_clearance(cycle_dir)
            post_retreat_joint_names, post_retreat_joint_positions = self.joint_state()
            post_retreat_state_valid, post_retreat_state_status = self.planner.check_state(
                post_retreat_joint_names, post_retreat_joint_positions)
        elif ACTIVE_SCENE_NAME == "conveyor" and not post_retreat_state_valid:
            _, escape_ee_position, escape_ee_quaternion = (
                self.surface_gripper_tip_pose()
            )
            escape_tcp = (
                escape_ee_position
                + quat_wxyz_to_matrix(escape_ee_quaternion)
                @ np.asarray([EE_TO_SUCTION_TCP_M, 0.0, 0.0])
            )
            escape_target = escape_tcp.copy()
            # Raising alone can leave the side-mounted arm extended across
            # the belt edge. Retract into the previously validated near-side
            # corridor while climbing; this is a continuous transition toward
            # the next pickup workspace, not a return-home motion.
            escape_target[0] = min(float(escape_target[0]), 0.42)
            escape_target[1] = -0.36
            escape_target[2] = max(
                float(escape_target[2]), SCENE2_ESCAPE_TCP_Z_M
            )
            post_retreat_clearance_escape = self.move_tcp_recovery(
                "release_retreat_clearance_escape",
                escape_target,
                executed_drop_quaternion,
                timeout=8.0,
                position_tolerance=0.02,
                minimum_duration_s=1.2,
            )
            post_retreat_joint_names, post_retreat_joint_positions = (
                self.joint_state()
            )
            post_retreat_state_valid, post_retreat_state_status = (
                self.planner.check_state(
                    post_retreat_joint_names, post_retreat_joint_positions
                )
            )
        final_pose = (
            self.parcels.data.object_link_pos_w[0, target_index]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        # Drop bounds are always defined in the UR10 base frame. Scene 1's
        # base happens to be the world origin, whereas Scene 2 is side-mounted
        # beside the conveyor; compare a transformed physical pose so the
        # latter is not falsely reported as an out-of-bin release.
        robot_pose = pose_matrix(
            self.robot.data.root_pos_w[0].detach().cpu().numpy(),
            self.robot.data.root_quat_w[0].detach().cpu().numpy(),
        )
        final_pose_b = transform_points(
            invert_transform(robot_pose), final_pose[None]
        )[0]
        release_pose = np.asarray(
            release_event.get("parcel_position_w", final_pose), dtype=np.float64
        )
        release_pose_b = transform_points(
            invert_transform(robot_pose), release_pose[None]
        )[0]
        if ACTIVE_SCENE_NAME == "conveyor":
            # DROP_INTERIOR_* is the TCP planning workspace, not the physical
            # conveyor footprint. A large parcel grasped away from its center
            # can settle laterally outside that compact TCP region while still
            # being fully supported by the belt. Validate the released parcel
            # center against the actual main-belt surface in world coordinates.
            in_bin = scene2_released_parcel_on_main_belt(release_pose)
            target_zone_name = "conveyor_transfer_zone"
        else:
            in_bin = bool(
                DROP_INTERIOR_MIN_B[0] - 0.02
                <= release_pose_b[0]
                <= DROP_INTERIOR_MAX_B[0] + 0.02
                and DROP_INTERIOR_MIN_B[1] - 0.02
                <= release_pose_b[1]
                <= DROP_INTERIOR_MAX_B[1] + 0.02
                and 0.10 <= release_pose_b[2] <= 0.78
            )
            target_zone_name = "drop_bin"
        if in_bin and ACTIVE_SCENE_NAME == "conveyor":
            # Belt motion is serviced by every subsequent physics step. Do
            # not make the robot wait for the released parcel to reach its
            # downstream parking location before beginning the next pick.
            if conveyor_advance is None:
                conveyor_advance = self.start_conveyor_advance(
                    target_index, cycle_dir
                )
            if prefetched is None:
                # Normally the predrop trajectory has already started the
                # next RGB-D request. This is a safe fallback for an unusual
                # path that did not clear the slope camera until its retreat.
                prefetched = self._start_scene2_prefetch_when_camera_clear(
                    cycle_index
                )
        write_json(
            cycle_dir / "physical_validation.json",
            {
                "target": target_name,
                "actual_sim_target": actual_target_name,
                "before_position_w": before_pose,
                "after_lift_position_w": after_lift,
                "short_lift_delta_m": short_lift_delta,
                "lift_delta_m": lift_delta,
                "release_lower_ok": release_lower_ok,
                "release_mode": release_mode,
                "release_settle_mode": (
                    "no_post_release_tracking"
                    if ACTIVE_SCENE_NAME == "conveyor"
                    else "overlapped_with_retreat"
                ),
                "release_settle_steps": settle_steps,
                "retreat_overlap_steps": min(settle_steps, retreat_settle_steps),
                "remaining_settle_steps": remaining_settle_steps,
                "settle_budget_steps": settle_budget_steps,
                "release_stable_observations": stable_observations,
                "release_stable_observations_at_retreat_end": stable_observations_at_retreat_end,
                "retreat_controller_ok": retreat_controller_ok,
                "post_retreat_state_valid": post_retreat_state_valid,
                "post_retreat_state_status": post_retreat_state_status,
                "post_retreat_clearance_escape": post_retreat_clearance_escape,
                "release_position_w": release_pose,
                "release_position_b": release_pose_b,
                "final_position_w": final_pose,
                "final_position_b": final_pose_b,
                "conveyor_advance": conveyor_advance,
                "target_zone": target_zone_name,
                "in_bin": in_bin,
                "in_target_zone": in_bin,
            },
        )
        self.perceived_boxes = [
            box for box in self.perceived_boxes if box["name"] != target_name
        ]
        if in_bin:
            if ACTIVE_SCENE_NAME == "conveyor":
                self.robot_released_parcels.add(actual_target_name)
            # The simulator is the authoritative collision world after a
            # physical release. Do not carry forward the partial RGB-D OBB:
            # it can be much taller/wider for an occluded parcel and make a
            # valid later drop appear blocked. This state is never fed into
            # Diffusion-Suction or SAM3.
            delivered = next(
                box
                for box in self.parcel_boxes()
                if int(box["index"]) == int(target_index)
            )
            delivered["name"] = f"delivered_{len(self.delivered_boxes):02d}"
            delivered["source"] = "sim_collision_sync"
            self.delivered_boxes.append(delivered)
        self.planner.update_world(self.planner_world())
        if not in_bin:
            # The arm has already completed its collision-checked retreat.
            # Do not obscure a physical placement miss with the subsequent
            # continuous-hold policy, and never reuse a frame captured before
            # the failed release settled.
            self.prefetched_perception = None
            return (
                False,
                "released_outside_transfer_zone"
                if ACTIVE_SCENE_NAME == "conveyor" and release_lower_ok
                else "released_outside_bin"
                if release_lower_ok
                else "release_dls_failed",
            )
        if self.successful_picks + 1 >= self.args.max_picks:
            write_json(cycle_dir / "post_pick_transition.json", {
                "mode": "terminal_completion", "ok": bool(retreat_controller_ok),
                "no_motion_command_after_release_retreat": True,
                "next_capture_required": False,
            })
            return True, "success" if release_lower_ok else "success_fallback_release"
        if self.args.return_home_between_picks:
            home_ok = self._return_home(
                cycle_dir,
                stage="home",
                artifact_name="post_pick_home.json",
            )
            if not home_ok:
                return False, "post_pick_home_failed"
        elif prefetched is not None and in_bin:
            if ACTIVE_SCENE_NAME == "conveyor":
                # The narrow Scene 2 RGB-D camera sees only the slope. The
                # capture was triggered as the TCP left that view during
                # predrop, so no extra motion is needed before the next plan.
                transit_event = {
                    "stage": "camera_clear_prefetch",
                    "execution_ok": True,
                    "uses_home_joint_target": False,
                }
            else:
                transit_event = self._transit_during_perception(
                    cycle_dir,
                    minimum_duration_s=0.0,
                    preplanned_trajectory=prefetched.get("transit_trajectory"),
                )
            if not self._record_prefetch_transition(
                cycle_dir, prefetched, transit_event
            ) and not self._hold_release_retreat_for_perception(
                cycle_dir, retreat_controller_ok
            ):
                return False, "post_pick_prefetch_transit_failed"
        else:
            hold_ok = self._hold_release_retreat_for_perception(
                cycle_dir, retreat_controller_ok
            )
            if not hold_ok and self.planner.robot_family == "piper":
                hold_ok = self.recover_piper_camera_clearance(cycle_dir)
                write_json(cycle_dir / "post_pick_local_recovery.json", {
                    "ok": bool(hold_ok), "mode": "checked_local_withdrawal_only",
                    "recovery_artifact": "failed_pick_camera_recovery.json",
                })
            if not hold_ok:
                return False, "post_pick_hold_failed"
        return True, "success" if release_lower_ok else "success_fallback_release"

    def run(self):
        if self.args.skip_perception:
            cycle_dir = self.out_dir / "cycle_0000"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            capture = self.capture(cycle_dir)
            cycle_record = {
                "cycle": 0,
                "result": "scene_smoke_test",
                "ok": True,
            }
            write_json(cycle_dir / "cycle_result.json", cycle_record)
            write_json(
                self.out_dir / "run_summary.json",
                {
                    "stop_reason": "scene_smoke_test",
                    "successful_picks": 0,
                    "cycles": 1,
                    "events": [cycle_record],
                    "capture": capture,
                },
            )
            write_run_overview(self.out_dir)
            return
        cycle_index = 0
        stop_reason = "max_picks"
        from isaaclab_pipeline.gc_pause_profile import TaskGCState
        self.task_gc_state = TaskGCState()
        self.task_gc_state.begin()
        if self.args.record_dynamics:
            from isaaclab_pipeline.gc_pause_profile import GCPauseProfile
            self.gc_pause_profile = GCPauseProfile(lambda: self.active_stage)
        task_started = time.perf_counter()
        task_start_frame = self.frame_count
        while self.successful_picks < self.args.max_picks:
            if self.args.max_cycles and cycle_index >= self.args.max_cycles:
                stop_reason = "max_cycles"
                break
            cycle_dir = self.out_dir / f"cycle_{cycle_index:04d}"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            cycle_record = {"cycle": cycle_index, "started_at": time.time()}
            try:
                if getattr(self.args, 'piper_early_refresh', False):
                    self._resolve_early_refresh_at_cycle_start(cycle_index)
                prefetched = self.prefetched_perception
                use_prefetched = bool(
                    prefetched is not None and prefetched["cycle"] == cycle_index
                )
                if use_prefetched:
                    capture = prefetched["capture"]
                    perception_request = prefetched["request"]
                    perception_response_future = prefetched.get("response_future")
                    perception_submitted_at = prefetched.get("submitted_at")
                    cycle_record["perception_prefetched"] = {
                        "source": prefetched["source"],
                        "submitted_at": prefetched["submitted_at"],
                        "ready_at": prefetched.get("receive_state", {}).get(
                            "ready_at"
                        ),
                        "ready_before_cycle_start": bool(
                            perception_response_future is not None
                            and perception_response_future.done()
                        ),
                    }
                    self.prefetched_perception = None
                elif self.planner is not None:
                    if self.args.return_home_between_picks:
                        if not self.ensure_home(cycle_dir):
                            raise RuntimeError("failed to return home before perception")
                    else:
                        if (cycle_index > 0 and ACTIVE_SCENE_NAME == "conveyor"
                                and self.planner.robot_family == "piper"):
                            clear, _ = self._scene2_moving_links_clear_of_camera()
                            if not clear and not self.recover_piper_camera_clearance(cycle_dir):
                                raise RuntimeError("failed to clear Piper contact state before RGB-D recapture")
                        # A failed contact leaves the tool near the pickup
                        # volume.  Move it clear before capturing; moving only
                        # while inference runs lets SAM segment robot links.
                        if (
                            cycle_index > 0
                            and ACTIVE_SCENE_NAME != "conveyor"
                            and not self.args.disable_perception_transit
                        ):
                            cycle_record["perception_transit"] = (
                                self._transit_during_perception(cycle_dir)
                            )
                        self._record_continuous_perception_start(cycle_dir)
                if not use_prefetched:
                    capture = self.capture(cycle_dir)
                    perception_request = self.start_perception(
                        cycle_index, cycle_dir, capture
                    )
                    perception_response_future = None
                    perception_submitted_at = None
                predictions, response = self.finish_perception(
                    perception_request,
                    cycle_dir,
                    capture,
                    response_future=perception_response_future,
                    submitted_at=perception_submitted_at,
                )
                cycle_record["perception"] = response
                cycle_record["scene2_parcel_state_audit"] = (
                    self.audit_scene2_parcel_states(cycle_dir)
                )
                audit = cycle_record["scene2_parcel_state_audit"]
                if audit and audit["escaped_without_robot_release"]:
                    cycle_record["result"] = "scene2_unreleased_parcel_escaped"
                    cycle_record["ok"] = False
                    self.events.append(cycle_record)
                    write_json(cycle_dir / "cycle_result.json", cycle_record)
                    write_cycle_summary(cycle_dir)
                    stop_reason = cycle_record["result"]
                    break
                if self.args.skip_curobo:
                    cycle_record["result"] = "perception_smoke_test"
                    self.events.append(cycle_record)
                    write_json(cycle_dir / "cycle_result.json", cycle_record)
                    write_cycle_summary(cycle_dir)
                    stop_reason = "perception_smoke_test"
                    break
                self.active_tcp_trace = []
                self.active_stage = "planning"
                try:
                    pick_attempts = []
                    retryable_contact_failures = {
                        "contact_dls_failed",
                        "surface_gripper_failed",
                        "surface_gripper_tip_out_of_range",
                    }
                    # Only a pregrasp tracking miss is guaranteed not to have
                    # touched a parcel. Every other execution failure may
                    # have closed the cup, lifted/released a payload, or
                    # nudged the slope pile, and must be followed by RGB-D
                    # re-acquisition rather than a stale-frame retry.
                    retryable_same_frame_failures = {
                        "pregrasp_tracking_failed",
                    }
                    for local_attempt in range(self.same_frame_retry_limit):
                        attempt_started = time.perf_counter()
                        ok, reason = self.attempt_one_pick(
                            cycle_index,
                            cycle_dir,
                            predictions,
                            capture["camera_position_b"],
                        )
                        pick_attempts.append(
                            {
                                "attempt": local_attempt,
                                "ok": ok,
                                "result": reason,
                                "wall_duration_s": (
                                    time.perf_counter() - attempt_started
                                ),
                            }
                        )
                        if ok:
                            break
                        if reason in retryable_contact_failures:
                            # Contact refinement, a failed cup close, or a
                            # tip-distance miss can physically perturb a
                            # slope stack. The RGB-D points and SAM OBBs used
                            # by this attempt are no longer a valid snapshot,
                            # so defer the next candidate to a fresh capture
                            # instead of making up to two stale-frame contacts.
                            pick_attempts[-1]["requires_recapture"] = True
                            break
                        if reason not in retryable_same_frame_failures:
                            pick_attempts[-1]["requires_recapture"] = True
                            break
                        if local_attempt + 1 >= self.planning_retry_limit:
                            break
                    cycle_record["pick_attempts"] = pick_attempts
                finally:
                    trace = self.active_tcp_trace
                    if self.contact_diagnostics is not None:
                        self.contact_diagnostics.save_cycle(cycle_dir)
                    self.active_tcp_trace = None
                    self.active_stage = "idle"
                    if trace:
                        self.diagnostic_futures.append(self.diagnostic_executor.submit(
                            np.savez_compressed,
                            cycle_dir / "tcp_trace.npz",
                            frames=np.asarray([item[0] for item in trace]),
                            stages=np.asarray([item[1] for item in trace]),
                            tcp_positions_m=np.asarray([item[2] for item in trace]),
                            tcp_quaternions_wxyz=np.asarray(
                                [item[3] for item in trace]
                            ),
                            wall_times_s=np.asarray(
                                [item[4] - trace[0][4] for item in trace],
                                dtype=np.float64,
                            ),
                            simulation_times_s=np.asarray(
                                [
                                    (item[0] - trace[0][0]) * self.dt
                                    for item in trace
                                ],
                                dtype=np.float64,
                            ),
                            joint_positions_rad=np.asarray(
                                [item[5] for item in trace], dtype=np.float64
                            ),
                            joint_velocities_rad_s=np.asarray(
                                [item[6] for item in trace], dtype=np.float64
                            ),
                            joint_position_targets_rad=np.asarray(
                                [item[7] for item in trace], dtype=np.float64
                            ),
                            joint_velocity_targets_rad_s=np.asarray(
                                [item[8] for item in trace], dtype=np.float64
                            ),
                            joint_applied_torques_nm=np.asarray(
                                [item[9] for item in trace], dtype=np.float64
                            ),
                            joint_computed_torques_nm=np.asarray(
                                [item[10] for item in trace], dtype=np.float64
                            ),
                            tcp_velocities_m_s=np.asarray(
                                [item[11] for item in trace], dtype=np.float64
                            ),
                            **({
                                "joint_accelerations_rad_s2": np.asarray([item[12]["acceleration"] for item in trace]),
                                "robot_mass_matrices": np.asarray([item[12]["mass_matrix"] for item in trace]),
                                "gripper_states": np.asarray([item[12]["gripper_state"] for item in trace]),
                                "joint_names": np.asarray([self.robot.joint_names[i] for i in self.arm_joint_ids]),
                                "torque_measurement_kind": np.asarray("implicit_actuator_pd_estimate_not_measured_drive_torque"),
                                "acceleration_measurement_kind": np.asarray("isaaclab_physics_step_velocity_finite_difference"),
                            } if self.args.record_dynamics else {}),
                        ))
                cycle_record["result"] = reason
                cycle_record["ok"] = ok
                write_json(cycle_dir / "cycle_result.json", cycle_record)
                if ok:
                    self.successful_picks += 1
                    self.execution_failure_streak = 0
                    self.failed_extractions.scene_progress()
                    self.empty_cycles = 0
                    self.exception_cycles = 0
                    self.blacklist.clear()
                else:
                    self.exception_cycles = 0
                    if reason != "no_feasible_suction":
                        self.execution_failure_streak += 1
                    if (reason != "payload_safe_stop"
                            and self.execution_failure_streak >= self.args.max_empty_cycles):
                        stop_reason = "repeated_execution_failure"
                        cycle_record["stop_reason"] = stop_reason
                        cycle_record["consecutive_execution_failures"] = self.execution_failure_streak
                        self.prefetched_perception = None
                        self.events.append(cycle_record)
                        write_json(cycle_dir / "cycle_result.json", cycle_record)
                        write_cycle_summary(cycle_dir)
                        break
                    if reason == "payload_safe_stop":
                        stop_reason = reason
                        self.events.append(cycle_record)
                        write_cycle_summary(cycle_dir)
                        break
                    if reason == "no_feasible_suction":
                        self.empty_cycles += 1
                    else:
                        self.empty_cycles = 0
                    if (
                        reason == "no_feasible_suction"
                        and self.empty_cycles >= self.args.max_empty_cycles
                    ):
                        stop_reason = reason
                        self.events.append(cycle_record)
                        write_cycle_summary(cycle_dir)
                        break
            except Exception as exc:
                cycle_record["ok"] = False
                error = f"{type(exc).__name__}: {exc}"
                perception_empty = any(
                    marker in error.lower()
                    for marker in (
                        "produced no accepted masks",
                        "no depth points inside the robot workspace",
                    )
                )
                cycle_record["result"] = (
                    "perception_empty" if perception_empty else "exception"
                )
                cycle_record["error"] = error
                cycle_record["traceback"] = traceback.format_exc()
                if perception_empty:
                    self.empty_cycles += 1
                    self.exception_cycles = 0
                else:
                    self.empty_cycles = 0
                    self.exception_cycles += 1
                stop_streak = (
                    self.empty_cycles if perception_empty else self.exception_cycles
                )
                if stop_streak >= self.args.max_empty_cycles:
                    stop_reason = (
                        "perception_empty" if perception_empty else "repeated_exception"
                    )
                    self.events.append(cycle_record)
                    write_json(cycle_dir / "cycle_result.json", cycle_record)
                    write_cycle_summary(cycle_dir)
                    break
            self.events.append(cycle_record)
            write_json(cycle_dir / "cycle_result.json", cycle_record)
            self.diagnostic_futures.append(
                self.diagnostic_executor.submit(write_cycle_summary, cycle_dir))
            cycle_index += 1

        task_wall_duration_s = time.perf_counter() - task_started
        task_simulation_duration_s = (self.frame_count - task_start_frame) * self.dt
        if getattr(self, 'gc_pause_profile', None) is not None:
            self.gc_pause_profile.close()
        self.task_gc_state.close()
        self._drain_conveyor_advance()
        final_dir = self.out_dir / "final"
        final_dir.mkdir(exist_ok=True)
        final_capture = self.capture(final_dir)
        if self.monitor_camera is not None:
            monitor_rgb = (
                self.monitor_camera.data.output["rgb"][0]
                .detach()
                .cpu()
                .numpy()[..., :3]
                .astype(np.uint8)
            )
        else:
            monitor_rgb = cv2.cvtColor(
                cv2.imread(str(final_capture["rgb"]), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
        final_scene_path = self.out_dir / "final_scene.png"
        cv2.imwrite(
            str(final_scene_path), cv2.cvtColor(monitor_rgb, cv2.COLOR_RGB2BGR)
        )
        video_summary = self._finalize_video()
        timing_summary = {
            "stages": self.stage_timings,
            "gc_pauses": getattr(getattr(self, 'gc_pause_profile', None), 'events', []),
            "task_gc_policy": self.task_gc_state.report,
            "realtime_pacing": {
                "enabled": self.realtime_pacing,
                "mode": "single_physics_step_catchup",
                "sleep_seconds": self.pacing_sleep_seconds,
                "overrun_steps": self.pacing_overrun_steps,
                "maximum_overrun_s": self.maximum_pacing_overrun_seconds,
                "catchup_steps": self.pacing_catchup_steps,
                "rebase_steps": self.pacing_rebase_steps,
                "dropped_lag_seconds": self.pacing_dropped_lag_seconds,
            },
            "render_schedule": {
                **self.render_scheduler.snapshot(),
                **self.render_metrics,
            },
            "motion_playback": [
                {
                    "stage": item["stage"],
                    "command_duration_s": item["command_duration_s"],
                    "wall_duration_s": item["wall_duration_s"],
                    "playback_rate": item["playback_rate"],
                    "ok": item["ok"],
                }
                for item in self.stage_timings
                if "command_duration_s" in item and "playback_rate" in item
            ],
            "maximum_wall_duration_s": max(
                (item.get("wall_duration_s", 0.0) for item in self.stage_timings),
                default=0.0,
            ),
            "maximum_post_lift_planner_wait_s": max(
                (
                    item.get("post_lift_wait_wall_s", 0.0)
                    for item in self.stage_timings
                    if item.get("stage") == "drop_planning"
                ),
                default=0.0,
            ),
            "drop_planning_runs": [
                item
                for item in self.stage_timings
                if item.get("stage") == "drop_planning"
            ],
        }
        write_json(self.out_dir / "timing_summary.json", timing_summary)
        write_json(
            self.out_dir / "run_summary.json",
            {
                "stop_reason": stop_reason,
                "successful_picks": self.successful_picks,
                "task_wall_duration_s": task_wall_duration_s,
                "task_simulation_duration_s": task_simulation_duration_s,
                "task_timing_scope": "first perception through final robot cycle; excludes startup, final conveyor drain and screenshots",
                "cycles": sum(1 for event in self.events if "cycle" in event),
                "events": self.events,
                "trajectories": self.trajectories,
                "conveyor_advance_records": self.conveyor_advance_records,
                "timing_summary": str(self.out_dir / "timing_summary.json"),
                "final_capture": final_capture,
                "final_scene": str(final_scene_path),
                "video": video_summary,
            },
        )
        write_run_overview(self.out_dir)

    def _finalize_video(self):
        if self.video is None:
            return self.video_summary
        self.video.close()
        self.video_summary = {
            **self.video.stats(),
            "path": str(self.out_dir / "run.mp4"),
            "finalized_before_gui_shutdown": True,
        }
        write_json(self.out_dir / "video_writer.json", self.video_summary)
        self.video = None
        return self.video_summary

    def close(self):
        gc_profile = getattr(self, 'gc_pause_profile', None)
        if gc_profile is not None:
            gc_profile.close()
        task_gc = getattr(self, 'task_gc_state', None)
        if task_gc is not None:
            task_gc.close()
        if getattr(self, "diagnostic_executor", None) is not None:
            self.diagnostic_executor.shutdown(wait=True, cancel_futures=False)
            for future in self.diagnostic_futures:
                try:
                    future.result()
                except Exception as exc:
                    print(f"[diagnostics] artifact generation failed: {exc}", flush=True)
        if getattr(self, "lookahead_executor", None) is not None:
            self.lookahead_executor.shutdown(wait=True, cancel_futures=False)
        if self.contact_diagnostics is not None:
            self.contact_diagnostics.close()
        if self.planner_executor is not None:
            self.planner_executor.shutdown(wait=True, cancel_futures=False)
        for name in ('dynamics_client', 'lookahead_dynamics_client'):
            client = getattr(self, name, None)
            if client is not None:
                client.close()
        if self.io_executor is not None:
            self.io_executor.shutdown(wait=True, cancel_futures=False)
        if self.perception is not None:
            self.perception.close()
        self._finalize_video()


def main():
    runner = None
    exit_code = 0
    try:
        runner = DepalletizeRunner(ARGS)
        runner.run()
        print(f"output_dir={runner.out_dir}")
        print(f"successful_picks={runner.successful_picks}")
        if ARGS.hold_gui_after_run and not ARGS.headless:
            print("GUI run complete; close the Isaac Sim window to exit.")
            while SIMULATION_APP.is_running():
                # Keep the completed frame interactive without advancing
                # physics, conveyor tasks, or robot state after the run.
                SIMULATION_APP.update()
                time.sleep(1.0 / 60.0)
    except BaseException:
        exit_code = 1
        traceback.print_exc()
    finally:
        if runner is not None:
            runner.close()
        if not ARGS.graceful_shutdown:
            # Camera annotators can leave Replicator in STOPPING indefinitely.
            # All run artifacts and child workers have already been flushed.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)
        SIMULATION_APP.close(wait_for_replicator=False)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
