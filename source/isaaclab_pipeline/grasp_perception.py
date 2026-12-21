"""RGB-D/SAM3 -> real GraspGen 2F140 base poses, no suction or GT fallback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from isaaclab_pipeline.grasp_sam_client import SamClient
from isaaclab_pipeline.perception_fast_geometry import CachedProjector,workspace_roi
from isaaclab_pipeline.geometry import camera_points_to_robot_m
from isaaclab_pipeline.perception_geometry import points_inside_oriented_boxes
from isaaclab_pipeline.grasp_geometry_fast import points_inside_oriented_boxes as self_points_inside_boxes
from isaaclab_pipeline.grasp_observation import instance_geometry_support,rank_distinct_instances
from isaaclab_pipeline.grasp_frame_cache import LastObservationCache
from isaaclab_pipeline.grasp_limits import MAX_GRASP_WIDTH_M,validate_grasp_width
from isaaclab_pipeline.grasp_input import INPUT_MODES,official_full_instance,official_filter_cloud,stable_sample_cloud

ROOT=Path(__file__).resolve().parents[1]


def pose_nms(poses,scores,translation_threshold=.02,angular_threshold_deg=15.,limit=64):
    kept=[];cosine=np.cos(np.deg2rad(angular_threshold_deg))
    for i in np.argsort(scores)[::-1]:
        if any(np.linalg.norm(poses[i,:3,3]-poses[j,:3,3])<translation_threshold
               and np.dot(poses[i,:3,2],poses[j,:3,2])>cosine
               and abs(np.dot(poses[i,:3,0],poses[j,:3,0]))>cosine for j in kept):
            continue
        kept.append(int(i))
        if len(kept)>=limit:
            break
    return np.asarray(kept,dtype=np.int64)


def retained_prediction_indices(poses,scores,widths,maximum_width,*,original=False,limit=64):
    """Original mode keeps every finite learned pose, without width or NMS gates."""
    poses=np.asarray(poses);scores=np.asarray(scores);widths=np.asarray(widths)
    if poses.shape!=(len(scores),4,4) or scores.ndim!=1 or widths.shape!=scores.shape:
        raise ValueError('Expected aligned grasp poses, scores and width estimates')
    finite=np.isfinite(poses).all(axis=(1,2))&np.isfinite(scores)
    if not original:
        finite&=np.isfinite(widths)&(widths>=0.)&(widths<=maximum_width)
    indices=np.flatnonzero(finite)
    if original:
        return indices[np.argsort(-scores[indices],kind='stable')]
    return indices[pose_nms(poses[indices],scores[indices],limit=limit)]


def infer_instance_batches(sampler,model,inputs,count,*,batch_size=2):
    """Object-model boundary: one raw result per instance, no pose/score edits."""
    if batch_size<1:raise ValueError('Grasp model batch size must be positive')
    results=[]
    for start in range(0,len(inputs),batch_size):
        batch=inputs[start:start+batch_size]
        # The single API Python-sorts CUDA scalar scores. Batch-one returns
        # the same raw results without per-comparison device synchronization;
        # retained_prediction_indices already ranks all outputs once on CPU.
        result=sampler.run_inference_batch(batch,model,num_grasps=count,
            topk_num_grasps=count,remove_outliers=False)
        if len(result)!=len(batch):raise ValueError('Incomplete instance grasp batch')
        results.extend(result)
    return results


class GraspPerception:
    def __init__(self,config=None):
        from grasp_gen.grasp_server import load_grasp_cfg,GraspGenSampler
        self.sampler_type=GraspGenSampler
        self.config=Path(config or ROOT/'models/graspgen/graspgen_robotiq_2f_140.yml').resolve()
        cfg=load_grasp_cfg(str(self.config))
        if cfg.data.gripper_name!='robotiq_2f_140':
            raise ValueError('Only the matching Robotiq 2F-140 checkpoint is permitted')
        self.model=GraspGenSampler(cfg)
        torch.set_num_threads(int(os.environ.get('DIFFUSION_SUCTION_CPU_THREADS','4')))
        from threadpoolctl import threadpool_limits
        self.cpu_thread_limit=threadpool_limits(limits=1,user_api='blas')
        self.sam=SamClient()
        self.projector=CachedProjector()
        self.observations=LastObservationCache()
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sam3-grasp')
        self.checkpoints={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for p in (cfg.eval.checkpoint,cfg.discriminator.checkpoint)}

    def prepare_observation(self,request):
        segmentation=self.executor.submit(self.sam.segment,request)
        started=time.perf_counter()
        depth=np.load(request['depth_npy'],allow_pickle=False)
        params=request['camera_params']
        bounds=request.get('workspace_bounds_robot_m')
        roi=workspace_roi(depth.shape,params,request['camera_to_robot'],bounds)
        points_mm,pixels,_=self.projector.project(depth,params,params,roi)
        points_camera=points_mm.astype(np.float64)*.001
        extrinsic=request['camera_to_robot']
        points_robot=camera_points_to_robot_m(points_mm,extrinsic)
        valid=np.isfinite(points_robot).all(1)
        if bounds:
            valid&=(points_robot>=np.asarray(bounds['min'])).all(1)&(points_robot<=np.asarray(bounds['max'])).all(1)
        fixtures=request.get('static_exclusion_boxes_robot_m',[])
        if fixtures:
            domain=np.flatnonzero(valid)
            # A rendered/measured surface is rarely bit-exactly inside its
            # analytic fixture. This is a support-surface tolerance, not mask
            # erosion or an object-size filter.
            valid[domain]&=~points_inside_oriented_boxes(points_robot[domain],fixtures,
                margin_m=float(request.get('static_surface_tolerance_m',.002)))
        robot_boxes=request.get('robot_exclusion_boxes_robot_m',[])
        robot_removed=0
        if robot_boxes:
            domain=np.flatnonzero(valid)
            self_filter=(self_points_inside_boxes if os.environ.get('GRASP_SELF_FILTER_BROADPHASE','0')=='1'
                else points_inside_oriented_boxes)
            self_points=self_filter(points_robot[domain],robot_boxes,margin_m=.005)
            robot_removed=int(np.count_nonzero(self_points))
            valid[domain]&=~self_points
        points_camera=points_camera[valid];points_robot=points_robot[valid];pixels=pixels[valid]
        geometry_wall=time.perf_counter()-started
        instances,sam_timings=segmentation.result();masks=instances['masks'].astype(bool)
        object_points=[];indices=[];heights=[];instance_support=[]
        for i,mask in enumerate(masks):
            selected=mask[pixels[:,1],pixels[:,0]]
            support=instance_geometry_support(mask,pixels)
            instance_support.append(dict(mask_index=i,**support))
            if not support['passed']:
                continue
            object_points.append(points_camera[selected]);indices.append(i)
            heights.append(float(np.quantile(points_robot[selected,2],.95)))
        if not indices:
            raise ValueError(f'{self.sam.backend} produced no valid parcel point cloud; no GT or suction fallback')
        sam_scores=np.asarray(instances['scores'],dtype=float).reshape(-1)
        if sam_scores.shape!=(len(masks),):
            raise ValueError('SAM confidence does not match instance masks')
        unique=rank_distinct_instances(masks[indices],sam_scores[indices],heights)
        return dict(masks=masks,sam_scores=sam_scores,object_points=object_points,indices=indices,
            unique=unique,heights=heights,instance_support=instance_support,roi=roi,
            points_camera=points_camera,points_robot=points_robot,pixels=pixels,
            robot_removed=robot_removed,geometry_wall=geometry_wall,sam_timings=sam_timings,
            source_request_id=request.get('id'))

    def process(self,request):
        input_mode=request.get('grasp_input_mode','budget-batch')
        stable_sampling=bool(request.get('stable_point_sampling',False))
        if input_mode not in INPUT_MODES:raise ValueError('Unknown GraspGen object input mode')
        maximum_width=validate_grasp_width(request.get('max_grasp_width_m',MAX_GRASP_WIDTH_M))
        total=time.perf_counter();out=Path(request['out_dir']).resolve();out.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter()
        frame,cache_hit,frame_key=self.observations.prepare(request,self.prepare_observation)
        observation_wall=time.perf_counter()-started
        masks=frame['masks'];sam_scores=frame['sam_scores'];object_points=frame['object_points']
        indices=frame['indices'];unique=frame['unique'];heights=frame['heights']
        instance_support=frame['instance_support'];roi=frame['roi'];pixels=frame['pixels']
        points_camera=frame['points_camera'];points_robot=frame['points_robot']
        robot_removed=frame['robot_removed'];robot_boxes=request.get('robot_exclusion_boxes_robot_m',[])
        extrinsic=request['camera_to_robot']
        geometry_wall=0. if cache_hit else frame['geometry_wall']
        sam_timings=({'sam_bridge_wall_s':0.,'observation_reused':True} if cache_hit else frame['sam_timings'])
        rank=int(request.get('instance_rank',0))
        if not 0<=rank<len(unique):
            raise ValueError(f'Instance rank {rank} outside {len(unique)} distinct observed parcels')
        original=bool(request.get('preserve_original_grasps',False))
        all_instances=bool(original and request.get('predict_all_instances',False))
        ranks=list(range(len(unique))) if all_instances else [rank]
        batch_size=int(request.get('model_instance_batch_size',2))
        if all_instances and request.get('first_instance_batch_only',False):
            ranks=ranks[:max(1,batch_size)]
        selected_index=unique[rank];target_mask_index=indices[selected_index]
        # Keep the existing2048-point mode by default. The explicit original
        # single-object mode preserves the complete visible object cloud.
        budget=int(self.model.cfg.data.num_points)
        inputs=[];input_timings=[]
        targets=[object_points[unique[instance_rank]] for instance_rank in ranks]
        filter_started=time.perf_counter()
        if input_mode=='official-filtered-batch':
            if len(targets)>1:
                with ThreadPoolExecutor(min(8,len(targets))) as pool:
                    filtered=list(pool.map(official_filter_cloud,targets))
            else:filtered=[official_filter_cloud(target) for target in targets]
            targets=[target for target,_ in filtered];input_timings.extend(timing for _,timing in filtered)
        filter_wall=time.perf_counter()-filter_started
        for target in targets:
            if input_mode in ('budget-batch','official-filtered-batch'):
                seed=int(request.get('seed',42))
                if stable_sampling:
                    target=stable_sample_cloud(target,budget,seed)
                else:
                    rng=np.random.default_rng(seed)
                    target=target[rng.choice(len(target),budget,replace=len(target)<budget)]
            inputs.append(target.astype(np.float32))
        torch.manual_seed(int(request.get('seed',42)))
        count=int(request.get('num_grasps',128))
        torch.cuda.synchronize();started=time.perf_counter()
        if input_mode in ('official-full','official-full-fast'):
            outputs=[];filtered=[]
            for cloud in inputs:
                options=dict(filter_backend='kdtree') if input_mode=='official-full-fast' else {}
                result,points,timing=official_full_instance(self.model,cloud,count,int(request.get('seed',42)),**options)
                outputs.append(result);filtered.append(points);input_timings.append(timing)
            inputs=filtered;batch_size=1
        else:outputs=infer_instance_batches(self.sampler_type,self.model,inputs,count,batch_size=batch_size)
        torch.cuda.synchronize();model_wall=time.perf_counter()-started
        pose_parts=[];score_parts=[];mask_parts=[];rank_parts=[];widths=[];counts=[];centered=[]
        for instance_rank,(pose_tensor,score_tensor) in zip(ranks,outputs):
            part=pose_tensor.detach().cpu().numpy();confidence=score_tensor.detach().cpu().numpy().reshape(-1)
            if part.shape!=(len(confidence),4,4):raise ValueError('Unexpected GraspGen output shape')
            pose_parts.append(part);score_parts.append(confidence)
            mask_parts.append(np.full(len(part),indices[unique[instance_rank]],dtype=np.int64))
            rank_parts.append(np.full(len(part),instance_rank,dtype=np.int64))
            if original:
                # Width is not a model output or an original-mode admission
                # gate. Resolve geometry only for the chosen physical grasp.
                widths.extend([np.inf]*len(part));counts.extend([0]*len(part));centered.extend([False]*len(part))
                continue
            target=object_points[unique[instance_rank]]
            for pose in part:
                local=(target-pose[:3,3])@pose[:3,:3]
                region=(local[:,2]>.165)&(local[:,2]<.225)&(np.abs(local[:,1])<.02)
                counts.append(int(region.sum()))
                span=np.quantile(local[region,0],[.02,.98]) if region.sum()>=12 else np.asarray([np.inf,np.inf])
                widths.append(float(span[1]-span[0]) if np.isfinite(span).all() else float('inf'))
                centered.append(bool(span[0]<-.004 and span[1]>.004))
        poses=np.concatenate(pose_parts);scores=np.concatenate(score_parts);widths=np.asarray(widths)
        candidate_masks=np.concatenate(mask_parts);candidate_ranks=np.concatenate(rank_parts)
        np.savez(out/'raw_grasp_predictions.npz',poses_camera_m=poses,scores=scores,
            widths_m=widths,observed_center_straddled=np.asarray(centered),patch_point_counts=np.asarray(counts),
            candidate_mask_indices=candidate_masks,candidate_instance_ranks=candidate_ranks)
        # A single top view cannot observe the underside of a valid side grip.
        # Its visible span is only a lower bound; actual aperture is checked
        # after effort-limited physical closure, before any carried motion.
        raw_indices=retained_prediction_indices(poses,scores,widths,maximum_width,
            original=original,limit=int(request.get('max_candidates',64)))
        poses,scores,widths=poses[raw_indices],scores[raw_indices],widths[raw_indices]
        transform=np.eye(4);transform[:3,:3]=Rotation.from_quat(extrinsic['quaternion_xyzw']).as_matrix()
        transform[:3,3]=extrinsic['translation_m']
        poses_robot=transform[None]@poses
        # Preserve masks and point association as primary observations. OBBs
        # will be created by the existing geometry helper at planner integration.
        np.savez(out/'grasp_predictions.npz',poses_camera_m=poses,poses_robot_m=poses_robot,
                 scores=scores,estimated_observed_width_m=widths,target_mask_index=target_mask_index,
                 raw_candidate_indices=raw_indices,candidate_mask_indices=candidate_masks[raw_indices],
                 candidate_instance_ranks=candidate_ranks[raw_indices])
        np.savez(out/'observed_instances.npz',masks=masks,sam_scores=sam_scores,pixels=pixels,points_robot_m=points_robot,
                 points_camera_m=points_camera,target_mask_index=target_mask_index,
                 predicted_mask_indices=np.asarray([indices[unique[i]] for i in ranks],dtype=np.int64))
        if input_mode in ('official-full','official-full-fast'):
            np.savez(out/'graspgen_input_points_camera_m.npz',**{
                f'instance_{index}':points for index,points in enumerate(inputs)})
        else:np.save(out/'graspgen_input_points_camera_m.npy',np.stack(inputs) if all_instances else inputs[0],allow_pickle=False)
        cv2.imwrite(str(out/'target_mask.png'),masks[target_mask_index].astype(np.uint8)*255)
        metadata=dict(model='GraspGen/robotiq_2f_140',source=f'RGB-D + {self.sam.backend.upper()} only',
            segmentation_backend=self.sam.backend,
            model_input_points=budget if input_mode in ('budget-batch','official-filtered-batch') else None,
            model_training_point_budget=budget,model_input_points_per_instance=[len(points) for points in inputs],
            model_input_instance_ranks=ranks,model_input_mode=input_mode,model_input_preprocessing=input_timings,
            stable_point_sampling=stable_sampling and input_mode in ('budget-batch','official-filtered-batch'),
            model_input_instances=len(inputs),model_instance_batch_size=batch_size,
            all_instances_predicted=all_instances and len(ranks)==len(unique),
            model_points_unit='m',model_pose_frame='gripper_base',
            model_pose_convention='approach +Z; closing X; not suction-normal candidates',
            observed_width_is_lower_bound=True,actual_closed_aperture_check_required=True,
            selected_sam_instance=target_mask_index,instance_height_quantile95_robot_m=heights,
            instance_confidence=sam_scores.tolist(),
            distinct_sam_indices=[indices[i] for i in unique],
            instance_deduplication='confidence-first IoU; distinct parcels ranked by height',
            instance_geometry_support=instance_support,
            selected_instance_rank=rank,distinct_instance_count=len(unique),
            robot_self_filter=dict(box_count=len(robot_boxes),removed_points=robot_removed,
                urdf_sha256=request.get('robot_self_filter_urdf_sha256'),
                source=request.get('robot_self_filter_source','not_supplied')),
            retained_candidates=len(scores),width_limit_m=maximum_width,width_is_observed_geometry_estimate=not original,
            original_predictions_preserved=original,width_estimate_filter_enabled=not original,
            pose_nms_enabled=not original,
            sam_pid=self.sam.ready.get('pid'),worker_pid=os.getpid(),checkpoints=self.checkpoints,
            observation_cache=dict(enabled=request.get('reuse_frame_observation',True),hit=cache_hit,
                frame_key=frame_key,source_request_id=frame['source_request_id'],
                source_geometry_cpu_s=frame['geometry_wall'],source_sam_report=frame['sam_timings']),
            projection_roi_xyxy=list(roi),timings=dict(geometry_cpu_s=geometry_wall,
                         graspgen_inference_synchronized_wall_s=(sum(row['model_wall_s'] for row in input_timings)
                             if input_mode in ('official-full','official-full-fast') else model_wall),
                         graspgen_outlier_filter_wall_s=(filter_wall if input_mode=='official-filtered-batch'
                             else sum(row['filter_wall_s'] for row in input_timings)),
                         graspgen_outlier_filter_instance_sum_s=sum(row['filter_wall_s'] for row in input_timings),
                         graspgen_prepare_and_model_wall_s=(model_wall+
                             (filter_wall if input_mode=='official-filtered-batch' else 0.)),
                         observation_prepare_wall_s=observation_wall,
                         sam_report=sam_timings,end_to_end_wall_s=time.perf_counter()-total),
            h5_used=False,diffusion_suction_used=False,gt_used=False)
        (out/'grasp_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        return dict(id=request['id'],ok=True,predictions=str(out/'grasp_predictions.npz'),metadata=metadata)

    def close(self):
        self.executor.shutdown(wait=True);self.sam.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-json',type=Path)
    args=parser.parse_args()
    backend=os.environ.get('GRASP_PERCEPTION_BACKEND','graspgen')
    if backend=='graspnet':
        from isaaclab_pipeline.graspnet_perception import GraspNetPerception
        engine=GraspNetPerception()
    elif backend=='graspgen':engine=GraspPerception()
    else:raise ValueError('Unknown GRASP_PERCEPTION_BACKEND; expected graspgen or graspnet')
    try:
        if args.request_json:
            result=engine.process(json.loads(args.request_json.read_text()))
            print('GRASP_JSON:'+json.dumps(result),flush=True)
        else:
            print('GRASP_JSON:'+json.dumps(dict(type='ready',pid=os.getpid(),backend=backend)),flush=True)
            for line in sys.stdin:
                request=json.loads(line)
                if request.get('command')=='shutdown':
                    break
                try:
                    result=engine.process(request)
                except Exception as error:
                    traceback.print_exc(file=sys.stderr)
                    result=dict(id=request.get('id'),ok=False,error=str(error))
                print('GRASP_JSON:'+json.dumps(result),flush=True)
    finally:
        engine.close()


if __name__=='__main__':
    main()
