"""Detached next-pick planning, following Piper's immutable-snapshot pattern."""
import copy
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from .curobo_planner import Ur10CuroboPlanner
from .dynamics_client import DynamicsClient
from .grasp_kinematics import GraspHandKinematics
from .grasp_progress import TaskProgress
from .piper_asset import PIPER_ARM_JOINT_NAMES
from .grasp_departure import departure_start_report
from .piper_selection_runtime import PiperSelectionRuntime


def profiled_call(environment_flag,path,function,*args):
    import os
    if os.environ.get(environment_flag,'0')!='1':return function(*args)
    import cProfile
    import pstats
    profiler=cProfile.Profile()
    try:
        return profiler.runcall(function,*args)
    finally:
        from .grasp_runtime_io import write_json
        stats=pstats.Stats(profiler)
        rows=[dict(file=file,line=line,function=name,calls=calls,own_s=own,cumulative_s=cumulative)
            for (file,line,name),(_,calls,own,cumulative,_) in stats.stats.items()]
        write_json(path,dict(total_s=stats.total_tt,functions=sorted(rows,key=lambda row:-row['cumulative_s'])[:80]))


EMPTY_PERCEPTION_MARKERS=('produced no accepted masks','no depth points inside the robot workspace',
    'produced no valid parcel point cloud')


def is_empty_perception_error(error):
    return error is not None and any(marker in str(error).lower() for marker in EMPTY_PERCEPTION_MARKERS)


def discard_empty_lookahead_frame(pending):
    """An empty early frame only cancels look-ahead; the held payload keeps moving."""
    future=pending['future']
    if not future.done() or not is_empty_perception_error(future.exception()):return False
    pending.update(valid=False,perception_empty=True)
    from .grasp_runtime_io import write_json
    write_json(Path(pending['request']['out_dir']).parent/'lookahead_perception_empty.json',dict(
        request_id=pending['request']['id'],error=str(future.exception()),
        action='discard_early_frame_and_recapture_after_release'))
    return True


class PreparedFutureView:
    """Read-only schema bridge; never waits unless the source policy does."""
    def __init__(self,future,task=None):self.future=future;self.task=task
    def done(self):return self.future.done()
    def result(self):
        try:
            value=self.future.result()
        except CancelledError:
            raise
        except Exception as error:
            # A background planning fault is a failed look-ahead, not a fault of
            # the payload currently held; the next pick replans in foreground.
            if self.task is None:raise
            import traceback
            from .grasp_runtime_io import write_json
            pending=self.task.pending_perception or {}
            directory=pending.get('planning_directory') or (
                Path(pending['request']['out_dir']).parent if pending.get('request') else self.task.cycle_dir)
            write_json(Path(directory)/'lookahead_planning_error.json',dict(
                error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc(),
                action='discard_lookahead_and_replan_in_foreground'))
            context=self.task.next_release_context or {}
            return dict(actual_boxes=self.task.boxes(),release_joints=context.get('joints',self.task.q()),
                selected=(None,None,None,None,None,[dict(stage='lookahead_planning_error',
                    error=f'{type(error).__name__}: {error}')]))
        return dict(actual_boxes=value['boxes'],release_joints=value['release_joints'],
            selected=(value['choice'],None,None,None,None,value.get('records',[])))


class SourceLookaheadDispatch(PiperSelectionRuntime):
    """Original Piper scheduler with sensor/result schemas adapted, not rewritten."""
    def __init__(self,task):self.task=task;self.args=task.args

    def submit_sensor_pending_snapshot(self, cycle_index):
        """Queue private preparation while inference is still in flight."""
        context = self.next_pick_context
        pending = self.task.pending_perception
        if (not context or not context.get('release_plan_ready') or
                context['cycle'] != cycle_index + 1 or not pending or
                not pending.get('valid') or pending.get('planning_future') is not None or
                pending['future'].done()):
            return False
        from .lookahead import stationary_pickup_snapshot
        current = self.parcel_boxes()
        released = set(self.robot_released_parcels) | {context['target']}
        captured = pending.get('capture_collision_snapshot')
        if captured is None or not stationary_pickup_snapshot(captured, current, released):
            return False
        self.task.submit_next_planning_snapshot(context, pending, current)
        return True

    @property
    def next_pick_context(self):
        context=self.task.next_release_context
        if context is not None:
            target=self.task.parcels.object_names[self.task.attached]
            context.update(cycle=self.task.active_cycle+1,target=target,
                release_joints=context['joints'],release_plan_ready=True)
        return context

    @property
    def prefetched_perception(self):
        pending=self.task.pending_perception
        if pending is None or not pending['valid']:return None
        if discard_empty_lookahead_frame(pending):return None
        return dict(pending,response_future=pending['future'],
            cycle_dir=Path(pending['request']['out_dir']).parent)

    @prefetched_perception.setter
    def prefetched_perception(self,value):
        if value is not None:raise ValueError('Unexpected unadapted source backup capture')
        self.task.pending_perception['valid']=False

    @property
    def next_pick_future(self):
        future=self.task.pending_perception.get('planning_future')
        return None if future is None else PreparedFutureView(future,self.task)

    @next_pick_future.setter
    def next_pick_future(self,value):
        if value is not None:raise ValueError('Use the source immutable snapshot boundary')
        pending=self.task.pending_perception
        for name in ('planning_future','initial_plan_future','planning_cancel','planning_directory'):
            pending.pop(name,None)

    @property
    def robot_released_parcels(self):
        return {box['name'] for box in self.task.boxes() if box['index'] in self.task.finished}

    @property
    def frame_count(self):return round(self.task.sim.current_time/self.task.args.physics_dt)

    def parcel_boxes(self):return self.task.boxes()

    def tool_submit_snapshot(self,context,prefetched,current):
        return self.task.submit_next_planning_snapshot(context,prefetched,current)


def planning_resources(robot_config):
    planner=Ur10CuroboPlanner(robot_config=robot_config,warmup=False)
    from .grasp_piper_planning import configure_planner
    configure_planner(planner)
    dynamics=DynamicsClient()
    return SimpleNamespace(planner=planner,hand=GraspHandKinematics(planner),dynamics=dynamics)


def bind_planning_resources(snapshot,resources):
    """Reuse immutable mesh hulls, then rebind all dynamic geometry per request."""
    snapshot.planner=resources.planner;snapshot.hand=resources.hand;snapshot.dynamics=resources.dynamics
    snapshot.planner.detach_object()
    if not getattr(snapshot,'assets',None):
        snapshot.configure_pad_refiner()
        return
    assets=[]
    for asset in snapshot.assets:
        path=Path(asset.obj_path);stat=path.stat()
        assets.append((str(path.resolve()),stat.st_size,stat.st_mtime_ns,
            tuple(asset.dimensions_m),tuple(asset.dimension_scale),tuple(asset.mesh_center_m)))
    key=(getattr(snapshot.args,'target_pad_collision_model','conservative'),
        getattr(snapshot.args,'parcel_collision_proxy','obb'),
        getattr(snapshot.args,'grasp_clearance_profile','strict'),tuple(assets))
    model_files=[]
    for label in ('robot_urdf','robot_config','collision_spheres'):
        source=getattr(resources.planner,'model_provenance',{}).get(label)
        if isinstance(source,str):
            stat=Path(source).stat();model_files.append((source,stat.st_size,stat.st_mtime_ns))
    key=(*key,tuple(model_files))
    if getattr(resources,'pad_refiner_key',None)==key:
        snapshot.pad_refiner=resources.pad_refiner
        if snapshot.pad_refiner is not None:snapshot.pad_refiner.clear()
        snapshot.planner.grasp_pad_refiner=snapshot.pad_refiner
    else:
        snapshot.configure_pad_refiner()
        resources.pad_refiner=snapshot.pad_refiner;resources.pad_refiner_key=key


def warm_planning_geometry(resources_future,snapshot):
    """Build private immutable hull caches before any robot cycle begins."""
    began=time.perf_counter();resources=resources_future.result()
    if resources.planner.model_provenance!=snapshot.expected_model_provenance:
        raise RuntimeError('Warmup planning model differs from execution model')
    bind_planning_resources(snapshot,resources)
    snapshot.sync_world()
    positions=np.repeat(np.asarray(snapshot.q())[None],64,axis=0)
    valid=np.asarray(snapshot.planner.check_states(PIPER_ARM_JOINT_NAMES,positions),dtype=bool)
    if valid.shape!=(len(positions),):raise RuntimeError('Incomplete planning geometry warmup')
    return dict(wall_s=time.perf_counter()-began,states=len(positions),
        clear_states=int(valid.sum()),execution_authorized=False,world_rebound_per_real_query=True)


def after_release_retry_snapshot(snapshot):
    """Predict only the successful-release history used by the next cycle."""
    snapshot.failed_poses=[]
    registry=getattr(snapshot,'source_failed_extractions',None)
    if registry is not None:registry.scene_progress()


def detached_snapshot(task,joints,boxes,frame,directory,cancel):
    """Called on the simulation thread; no live scene objects reach the worker."""
    snapshot=copy.copy(task)
    snapshot.expected_model_provenance=copy.deepcopy(task.planner.model_provenance)
    joints=np.asarray(joints,dtype=float).copy()
    frame=np.asarray(frame,dtype=float).copy()
    boxes=copy.deepcopy(boxes)
    values=task.robot.data.joint_pos.detach().cpu().clone()
    values[0,task.arm_ids]=torch.as_tensor(joints,dtype=values.dtype)
    values[0,task.hand_ids]=0.
    snapshot.robot=SimpleNamespace(data=SimpleNamespace(joint_pos=values))
    snapshot.scene=None;snapshot.sim=None;snapshot.parcels=None;snapshot.worker=None
    snapshot.conveyor=None;snapshot.executor=None;snapshot.planning_executor=None
    snapshot.loaded_hint_executor=None;snapshot.loaded_hint_resources_future=None
    snapshot.pending_perception=None;snapshot.ready_next_planning=None
    def forbidden(*args,**kwargs):
        raise RuntimeError('Detached planning cannot capture images, execute or advance physics')
    snapshot.step=forbidden;snapshot.capture=forbidden;snapshot.execute=forbidden
    snapshot._piper_runtime=None;snapshot.piper_runtime=forbidden
    snapshot.command_hand=forbidden;snapshot.stop_arm=forbidden
    snapshot.planner=None;snapshot.hand=None;snapshot.dynamics=None
    snapshot.pad_refiner=None
    snapshot.q=lambda:joints.copy()
    snapshot.frame=lambda:frame.copy()
    snapshot.boxes=lambda:copy.deepcopy(boxes)
    snapshot.args=copy.copy(task.args)
    snapshot.args.parcel_reposition=False
    snapshot.parameters=copy.deepcopy(task.parameters)
    snapshot.failed_poses=[pose.copy() for pose in task.failed_poses]
    if hasattr(task,'source_failed_extractions'):
        snapshot.source_failed_extractions=copy.deepcopy(task.source_failed_extractions)
    snapshot.finished=set(task.finished)
    snapshot.deferred=set(task.deferred)
    snapshot.contact_refinements=copy.deepcopy(task.contact_refinements)
    snapshot.reposition_observations={}
    snapshot.attached=None;snapshot.held_relative_reference=None
    snapshot.payload_adsorbed=False
    snapshot.payload_latch=None
    snapshot.adsorbed_aperture_rad=None
    snapshot.collision_target_index=None
    snapshot.cycle_dir=Path(directory)
    snapshot.cycle_dir.mkdir(parents=True,exist_ok=True)
    snapshot.progress=TaskProgress(directory)
    snapshot.planning_cancel=cancel
    return snapshot


def plan_next_snapshot(resources_future,snapshot,pending,io_executor,worker):
    """Only private solvers and immutable sensor inputs are used here."""
    began=time.perf_counter()
    if snapshot.planning_cancel.is_set():raise CancelledError('Next-pick snapshot superseded before startup')
    from .grasp_runtime_io import write_json
    write_json(snapshot.cycle_dir/'planning_queue.json',dict(
        queue_wait_s=max(0.,began-pending.get('planning_submitted_monotonic',began)),
        request_id=pending['request'].get('id'),cancelled_before_start=snapshot.planning_cancel.is_set()))
    if snapshot.planning_cancel.is_set():raise CancelledError('Next-pick snapshot superseded before startup')
    resources=resources_future.result()
    if snapshot.planning_cancel.is_set():raise CancelledError('Next-pick snapshot superseded during startup')
    expected=getattr(snapshot,'expected_model_provenance',None)
    if expected is not None and resources.planner.model_provenance!=expected:
        raise RuntimeError('Background planning model differs from the execution model')
    bind_planning_resources(snapshot,resources)
    # Prepare the private world while sensor inference is still in flight.
    snapshot.sync_world()
    clear,status=snapshot.planner.check_state(PIPER_ARM_JOINT_NAMES,snapshot.q())
    response=pending['future'].result()
    if snapshot.planning_cancel.is_set():raise CancelledError('Next-pick observation superseded')
    base_request=copy.deepcopy(pending['request'])
    request=base_request
    primary_response=response
    records=[]
    if not clear:
        context=departure_start_report(snapshot)
        records.append(dict(stage='forecast_start_contact_exit',**context))
        from .grasp_runtime_io import write_json
        write_json(snapshot.cycle_dir/'forecast_start_contact_exit.json',dict(
            **context,start_status=status,arm_joints_rad=snapshot.q(),
            boxes=snapshot.boxes(),robot_frame_world_m=snapshot.frame()))
        if context['search_allowed']:
            clear=True
    if not clear:
        return dict(choice=None,response=primary_response,request=base_request,boxes=snapshot.boxes(),
            release_joints=snapshot.q(),frame=snapshot.frame(),directory=str(snapshot.cycle_dir),
            records=[dict(stage='forecast_start',passed=False,status=status)]+records,
            wall_s=time.perf_counter()-began)
    from .grasp_piper_planning import enabled,PlanningPassBudget
    pass_budget=PlanningPassBudget() if enabled(snapshot) else None
    snapshot.planning_pass_budget=pass_budget
    instance_passes=1 if response['metadata'].get('all_instances_predicted',False) else response['metadata']['distinct_instance_count']
    for rank in range(instance_passes):
        if pass_budget is not None and pass_budget.exhausted(records):break
        if snapshot.planning_cancel.is_set():
            raise CancelledError('Next-pick snapshot superseded')
        if rank:
            request=dict(base_request,instance_rank=rank,
                out_dir=base_request['out_dir']+f'_lookahead_rank_{rank}')
            model_started=time.perf_counter()
            response=io_executor.submit(worker.request,request).result()
            if pass_budget is not None:
                pass_budget.exclude_model_wait(time.perf_counter()-model_started)
        snapshot.reposition_workspace=request['workspace_bounds_robot_m']
        choice=snapshot.select(response)
        records.append(dict(instance_rank=rank,choice_available=choice is not None))
        if choice is not None:
            result=dict(choice=choice,response=response,request=request,boxes=snapshot.boxes(),
                release_joints=snapshot.q(),frame=snapshot.frame(),directory=str(snapshot.cycle_dir),
                records=records,wall_s=time.perf_counter()-began,hint_stage='initial_checked')
            initial=pending.get('initial_plan_future')
            if initial is not None and not initial.done():initial.set_result(copy.deepcopy(result))
            from .grasp_execution import write_json
            write_json(snapshot.cycle_dir/'prepared_choice.json',{
                key:value for key,value in choice.items() if key not in ('pregrasp','contact')})
            np.savez(snapshot.cycle_dir/'prepared_unloaded_curves.npz',
                pregrasp=choice['pregrasp'].positions,contact=choice['contact'].positions)
            from .grasp_piper_planning import enabled,refine_ready_choice
            if (enabled(snapshot) and getattr(snapshot.args,'piper_refine_precommit',False)
                    and not snapshot.planning_cancel.is_set()):
                try:
                    refined=refine_ready_choice(snapshot,choice)
                    if refined is not None:
                        result=dict(result,choice=refined,hint_stage='refined',wall_s=time.perf_counter()-began)
                except Exception as error:
                    # The separately published checked initial route remains
                    # usable even if optional background refinement fails.
                    write_json(snapshot.cycle_dir/'optional_refinement_error.json',dict(error=str(error)))
            return result
    return dict(choice=None,response=primary_response,request=base_request,boxes=snapshot.boxes(),
        release_joints=snapshot.q(),frame=snapshot.frame(),directory=str(snapshot.cycle_dir),
        records=records,wall_s=time.perf_counter()-began)
