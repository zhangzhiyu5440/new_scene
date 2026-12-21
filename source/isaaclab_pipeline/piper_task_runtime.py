"""Piper task loop and playback, mechanically exported; see scripts/sync_piper_runtime.py."""
import copy
import hashlib
import json
import math
import time
import traceback
import numpy as np
import cv2
import torch
from .piper_asset import PIPER_JOINT_SPEED_LIMITS_RAD_S
from .geometry import quat_wxyz_to_matrix
from .motion_profiles import (
    continuous_velocity_target, interpolate_timed_joint_trajectory,
    joint_tracking_progress_scale, predicted_joint_tracking_error,
    smooth_tracking_recovery_stage, joint_tracking_recovery_active,
    local_trajectory_timing, joint_model_trajectory_timing, cruise_phase_timing,
    minimum_jerk, rate_limit_progress_scale, tcp_speed_progress_scale,
)
from .visualization import write_cycle_summary, write_run_overview
from .grasp_runtime_io import write_json
ACTIVE_SCENE_NAME = 'conveyor'

UPSTREAM_SHA256 = 'b674fab3de3bc94ed540c831ab04d2355556644432119bd758ddd2805c7a9169'
UPSTREAM_METHOD_SHA256 = {'execute_trajectory': '4f3c6c8799dff4d41e532cf162580dd37cdc59b14292e47a867a204e1e6aa536', 'run': '60e8044455c229a21db21b3d715d5e998dfca60b809e35638fd991430d67835b', '_await_planner_while_rendering': '1699de48f183490f6e1c96994e6478259952a81d84f74388662d8d26f5d8d47d'}
PIPER_RETRY_LIMITS = {'same_frame_retry_limit': 3, 'planning_retry_limit': 2}
PIPER_EXECUTION_CALL_PROFILES = {'approach_contact': {'minimum_duration_s': 0.0, 'settle_steps': 60, 'joint_tracking_tolerance_rad': 0.025}, 'lift_transport_continuous': {'minimum_duration_s': 0.58, 'settle_steps': 100, 'joint_tracking_tolerance_rad': 0.04}}
PIPER_RUNTIME_ARGUMENT_DEFAULTS = {'max_picks': 8, 'max_empty_cycles': 3, 'disable_perception_transit': False, 'transport_tcp_speed': 1.0, 'execution_joint_speed_limit': 5.0, 'motion_limit_policy': 'joint-model', 'free_space_timing': 'source', 'unramped_joint_timing': False, 'record_dynamics': False, 'execution_joint_acceleration_limit': 4.0, 'tracking_governor_acceleration': 6.0, 'tracking_governor_braking': 6.0, 'trajectory_velocity_feedforward': 0.5, 'transition_velocity_feedforward': 0.55, 'return_home_between_picks': False, 'skip_perception': False, 'skip_curobo': False, 'max_cycles': 0, 'dynamics_timing': False, 'piper_control_mode': 'acceleration', 'piper_acceleration_timing': 'dynamics', 'piper_dynamics_interpolation': 'natural', 'piper_early_refresh': False}
PIPER_PLANNING_ARGUMENT_DEFAULTS = {'disable_perception_transit': False, 'perception_transit_seconds': 0.0, 'execution_label_collection': False, 'execution_label_candidates': 64, 'release_lower_duration': 0.44, 'release_retreat_duration': 0.4, 'lift_min_duration': 0.58, 'record_dynamics': False, 'drop_plan_attempts': 2, 'drop_plan_timeout': 2.0, 'drop_plan_total_timeout': 4.0, 'suction_plan_total_timeout': 10.0, 'return_home_between_picks': False, 'piper_control_mode': 'acceleration', 'piper_dynamics_interpolation': 'natural', 'piper_precommit_delivery': False, 'piper_refine_precommit': False, 'piper_loaded_route_hints': True, 'piper_early_refresh': False}
TASK_TOOL_BOUNDARY_REWRITES = {'verified_reposition_outcome': 1}
JOINT_TRACKING_TOLERANCE_RAD = 0.03
JOINT_TRACKING_FULL_SPEED_ERROR_RAD = 0.018
JOINT_TRACKING_HOLD_ERROR_RAD = 0.04
JOINT_TRACKING_BLOCKED_TIMEOUT_S = 0.50
JOINT_TRACKING_RECOVERY_TIME_S = 0.18
ROBOT_JOINT_SPEED_LIMITS_RAD_S = PIPER_JOINT_SPEED_LIMITS_RAD_S
ROBOT_TCP_SPEED_LIMIT_M_S = 1.00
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
PREGRASP_VELOCITY_FEEDFORWARD = 0.875
CONTACT_VELOCITY_FEEDFORWARD = 0.70
LIFT_VELOCITY_FEEDFORWARD = 1.0
PREDROP_VELOCITY_FEEDFORWARD = 1.0
RELEASE_LOWER_VELOCITY_FEEDFORWARD = 0.80
RELEASE_RETREAT_VELOCITY_FEEDFORWARD = 0.80
TCP_SPEED_GOVERNOR_SOFT_LIMIT_RATIO = 0.95
TCP_SPEED_GOVERNOR_FILTER_ALPHA = 0.25
TRANSPORT_REORIENT_VELOCITY_FEEDFORWARD = 0.80
NEXT_CANDIDATE_TRANSIT_VELOCITY_FEEDFORWARD = 0.875

def apply_piper_runtime_arguments(args):
    for name,value in PIPER_RUNTIME_ARGUMENT_DEFAULTS.items():
        if not hasattr(args,name):setattr(args,name,value)
    args.dynamics_timing = bool(args.dynamics_timing or args.piper_control_mode == 'mit' or args.piper_acceleration_timing == 'dynamics')
    args.motion_limit_policy = 'joint-model'

class PiperTaskRuntime:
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
            parameters = self.execution_dynamics_parameters(cycle_dir)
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
            tcp_offset_w = quat_wxyz_to_matrix(ee_quaternion_w) @ np.asarray(self.tool_tcp_offset_local_m)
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
                if self.tool_scene_progress(reason):
                    self.execution_failure_streak = 0
                    self.empty_cycles = 0
                    self.exception_cycles = 0
                    self.failed_extractions.scene_progress()
                    self.blacklist.clear()
                    cycle_record["observed_reposition_progress"] = True
                elif ok:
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
