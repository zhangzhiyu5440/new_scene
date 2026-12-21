"""Preview the supplied P1 assets without running the LiteArm sorter."""

import argparse
import os
from pathlib import Path, PurePosixPath
import sys
import traceback
from zipfile import ZipFile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
ROBOT = Path('p1/ER7_910_URDF/er7_910_description/er7_910.urdf')
SCENE = Path('p1/scene.usd')
CONVEYOR_REFERENCE = '../assets/scene/Sence/urdf/conveyor_module/conveyor_module.usd'
COLLECTED_SCENE = Path('Collected_all/all.usd')
COLLECTED_BASE = COLLECTED_SCENE.parent / (
    'assets/scene/Sence/urdf/conveyor_module/configuration/conveyor_module_base.usd')
COLLECTED_ARM = '/World/estun_er7_910_geometric'
ARM_JOINTS = tuple(f'joint_{i}' for i in range(1, 7))
FINGER_SPEED_RAD_S = 2.


def extract_collected(archive, cache):
    cache = cache.resolve()
    with ZipFile(archive) as source:
        source.getinfo(COLLECTED_SCENE.as_posix())
        for member in source.infolist():
            path = PurePosixPath(member.filename)
            if (not path.parts or path.parts[0] != COLLECTED_SCENE.parts[0]
                    or '..' in path.parts or '\\' in member.filename):
                raise ValueError(f'Unexpected collected asset path: {member.filename}')
            source.extract(member, cache)
    return cache / COLLECTED_SCENE


def repair_collected_reference(scene):
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(scene.parent.parent / COLLECTED_BASE))
    if not layer:
        raise ValueError('Missing collected conveyor base layer')
    visuals = layer.GetPrimAtPath('/conveyor_module/world/visuals')
    arc = Sdf.Reference(primPath=Sdf.Path('/visuals/world'))
    if visuals and list(visuals.referenceList.prependedItems) == [arc]:
        if not layer.GetPrimAtPath('/visuals/world'):
            visuals.referenceList.prependedItems = []
            if not layer.Save():
                raise RuntimeError('Could not repair cached conveyor layer')


def extract_assets(archive, cache):
    cache = cache.resolve()
    with ZipFile(archive) as source:
        for name in (ROBOT, SCENE):
            source.extract(name.as_posix(), cache)
        root = ET.parse(cache / ROBOT).getroot()
        for mesh in root.iter('mesh'):
            path = PurePosixPath(mesh.attrib['filename'])
            if not path.parts or path.parts[0] != 'meshes' or '..' in path.parts:
                raise ValueError(f'Unsupported mesh path: {path}')
            source.extract(ROBOT.parent.joinpath(*path.parts).as_posix(), cache)
    return cache / ROBOT


def resolve_scene(cache, supplied):
    from pxr import Sdf, Usd, UsdGeom

    original = Sdf.Layer.FindOrOpen(str(cache / SCENE))
    scene = cache / 'p1_resolved.usda'
    # Anchor the archive's single external reference without editing it.
    derived = Sdf.Layer.CreateAnonymous('p1_resolved.usda')
    derived.TransferContent(original)
    if not derived.UpdateExternalReference(CONVEYOR_REFERENCE, str(supplied)):
        raise ValueError('Could not resolve the P1 conveyor reference')
    stage = Usd.Stage.Open(derived)
    errors = getattr(stage, 'GetCompositionErrors', tuple)()
    if errors:
        raise ValueError(f'Incomplete conveyor USD: {errors[0]}')
    for name in ('conveyor_belt', 'placement_belt'):
        belt = stage.GetPrimAtPath(f'/Root/conveyor_module/{name}')
        if not belt or not any(p.IsA(UsdGeom.Gprim) for p in
                               Usd.PrimRange(belt, Usd.TraverseInstanceProxies())):
            raise ValueError(f'Conveyor reference has no geometry for {name}')
    if not derived.Export(str(scene)):
        raise ValueError(f'Could not export composed P1 layer: {scene}')
    return scene


def spawn_er7(robot, position, orientation=(1., 0., 0., 0.), tool=False):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    import omni.usd

    names = ARM_JOINTS
    limits = {joint.attrib['name']: joint.find('limit').attrib
              for joint in ET.parse(robot).getroot().findall('joint') if joint.attrib['name'] in names}
    drive = sim_utils.UrdfConverterCfg.JointDriveCfg(
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0., damping=0.))
    actuators = {'arm': ImplicitActuatorCfg(
        joint_names_expr=list(names), stiffness=400., damping=40.,
        effort_limit_sim={n: float(limits[n]['effort']) for n in names},
        velocity_limit_sim={n: float(limits[n]['velocity']) for n in names})}
    if tool:
        from isaaclab_pipeline.grasp_asset import GRIPPER_JOINTS, grasp_force_profile
        actuators['finger'] = ImplicitActuatorCfg(joint_names_expr=[GRIPPER_JOINTS[0]],
            stiffness=40., damping=1., velocity_limit_sim=FINGER_SPEED_RAD_S,
            effort_limit_sim=grasp_force_profile('catalog-per-jaw')['virtual_joint_torque_limit_nm'])
        actuators['passive'] = ImplicitActuatorCfg(joint_names_expr=GRIPPER_JOINTS[1:],
            stiffness=0., damping=0.)
    arm = Articulation(ArticulationCfg(
        prim_path='/World/ER7',
        spawn=sim_utils.UrdfFileCfg(asset_path=str(robot), fix_base=True, merge_fixed_joints=True,
                                  joint_drive=drive, collider_type='convex_hull',
                                  activate_contact_sensors=tool),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(position), rot=tuple(orientation)),
        actuators=actuators))
    if tool:
        from isaaclab_pipeline.grasp_asset import configure_mimic_constraints, configure_pad_contacts
        stage = omni.usd.get_context().get_stage()
        configure_mimic_constraints(stage, '/World/ER7')
        pads = configure_pad_contacts(stage, '/World/ER7')
        from isaaclab_pipeline.grasp_materials import material_preset
        from pxr import UsdShade

        static, dynamic = material_preset('separated-pad')['finger']
        material = '/World/P1FingerPadMaterial'
        cfg = sim_utils.RigidBodyMaterialCfg(static_friction=static, dynamic_friction=dynamic,
                                           restitution=0., friction_combine_mode='max')
        cfg.func(material, cfg)
        for pad in pads:
            sim_utils.bind_physics_material(pad['prim'], material)
            bound, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(pad['prim'])).ComputeBoundMaterial('physics')
            if not bound or str(bound.GetPath()) != material:
                raise RuntimeError(f"Could not bind P1 finger pad material: {pad['prim']}")
    return arm


def preview(args, robot, scene):
    import isaaclab.sim as sim_utils
    import omni.usd

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1. / 120, device='cpu'))
    floor = sim_utils.GroundPlaneCfg()
    floor.func('/World/Ground', floor)
    light = sim_utils.DomeLightCfg(intensity=2200.)
    light.func('/World/Light', light)
    if scene is not None:
        cfg = sim_utils.UsdFileCfg(usd_path=str(scene))
        cfg.func('/World/P1', cfg)
    arm = spawn_er7(robot, args.robot_base or (0., 0., 0.))
    sim.set_camera_view(eye=(3., -4., 2.6), target=(0., 0., .8))
    sim.reset()
    if tuple(arm.joint_names) != ARM_JOINTS:
        raise RuntimeError(f'Unexpected ER7 articulation joints: {arm.joint_names}')
    print(f'P1 preview ready: ER7 joints={arm.joint_names}, conveyor={scene is not None}', flush=True)
    stage = omni.usd.get_context().get_stage()
    if scene is not None and not stage.GetPrimAtPath('/World/P1/conveyor_module/placement_belt'):
        raise RuntimeError('P1 conveyor did not compose into the simulation stage')
    for _ in range(args.steps):
        sim.step(render=False)
    while not args.headless and args.app.is_running():
        sim.step()


def preview_collected(args, scene, tool_urdf=None, worker_future=None):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    import omni.usd
    from pxr import Sdf, Usd, UsdGeom

    repair_collected_reference(scene)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1. / 120, device='cpu'))
    stage = omni.usd.get_context().get_stage()
    stage.DefinePrim('/World', 'Xform').GetReferences().AddReference(str(scene), Sdf.Path('/World'))
    if errors := getattr(stage, 'GetCompositionErrors', tuple)():
        raise ValueError(f'Incomplete collected USD: {errors[0]}')
    for name in ('conveyor_belt', 'placement_belt', 'parcel_1', 'parcel_2'):
        prim = stage.GetPrimAtPath(f'/World/conveyor_module/{name}')
        if not prim or not any(p.IsA(UsdGeom.Gprim) for p in
                               Usd.PrimRange(prim, Usd.TraverseInstanceProxies())):
            raise RuntimeError(f'Collected geometry missing: {name}')

    floor = sim_utils.GroundPlaneCfg()
    floor.func('/World/PreviewGround', floor)
    light = sim_utils.DomeLightCfg(intensity=2200.)
    light.func('/World/PreviewLight', light)
    base = UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath(COLLECTED_ARM + '/base_link'))
    if tool_urdf is None:
        arm = Articulation(ArticulationCfg(prim_path=COLLECTED_ARM, actuators={}))
    else:
        quat = base.ExtractRotationQuat()
        stage.GetPrimAtPath(COLLECTED_ARM).SetActive(False)
        arm = spawn_er7(tool_urdf, base.ExtractTranslation(),
                        (quat.GetReal(), *quat.GetImaginary()), tool=True)
    if args.capture_rgbd is not None:
        from .rgbd import capture, create_camera
        from .task_assets import scene_report

        feed = scene_report(scene, tool_urdf)
        camera = create_camera(feed)
        if args.test_parcel_asset is not None or args.test_parcel_assets:
            from .fixture import spawn_sample, record_settling

            ids = args.test_parcel_assets or [args.test_parcel_asset]
            if args.second_test_parcel_asset is not None:
                ids.append(args.second_test_parcel_asset)
            samples = [spawn_sample(feed, asset, args.cache, index=i, indexed=bool(args.test_parcel_assets))
                       for i, asset in enumerate(ids)]
            if args.contact_candidate_report is not None or args.online_delivery:
                from .contact_probe import create_sensors, run as contact_trial

                samples = [(parcel, record, create_sensors(record['path'])) for parcel, record in samples]
        feeder = None
        if args.test_parcel_assets:
            from .fixture import conveyor_drive

            feeder = conveyor_drive(stage, feed, rubber_belt=args.feed_rubber_belt)
    sim.set_camera_view(eye=(4.5, -5.3, 4.), target=(.65, 0., 1.5))
    sim.reset()
    if tuple(n for n in arm.joint_names if n in ARM_JOINTS) != ARM_JOINTS:
        raise RuntimeError(f'Unexpected collected articulation joints: {arm.joint_names}')
    if tool_urdf is not None:
        from isaaclab_pipeline.grasp_asset import GRIPPER_JOINTS
        if set(arm.joint_names) != set(ARM_JOINTS) | set(GRIPPER_JOINTS):
            raise RuntimeError('Collected ER7 is missing gripper joints')
    print(f'Collected preview ready: ER7 joints={arm.joint_names}, base_m={tuple(base.ExtractTranslation())}, '
          'feed and placement belts, two parcels', flush=True)
    for _ in range(args.steps):
        sim.step(render=False)
    if args.online_delivery:
        from .online_loop import run as online_trials

        online_trials(args, sim, camera, arm, feed, samples, worker_future, feeder=feeder)
    elif args.capture_rgbd is not None:
        capture(camera, sim, arm, feed, args.capture_rgbd)
        if args.test_parcel_asset is not None:
            parcel, parcel_record, *sensors = samples[0]
            parcel.update(args.steps * sim.get_physics_dt())
            record_settling(parcel, parcel_record, args.capture_rgbd)
            if args.contact_candidate_report is not None:
                contact_trial(args.contact_candidate_report, args.contact_rank, args.cache.resolve(),
                              args.capture_rgbd, sim, arm, parcel, sensors[0], render=not args.headless,
                              dynamics_control=args.contact_dynamics_control,
                              transport_plan=args.contact_transport_plan,
                              event_handoff=args.contact_event_handoff,
                              blend_transport=args.contact_blended_transport, adaptive_lift=args.adaptive_lift)
    if args.headless:
        print(f'Collected preview completed {args.steps} physics steps', flush=True)
    while not args.headless and args.app.is_running():
        sim.step()


def main():
    from inspect import signature

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'p1.zip')
    parser.add_argument('--collected', type=Path, nargs='?', const=ROOT / 'Collected_all.zip')
    parser.add_argument('--robotiq', action='store_true', help='Preview the derived ER7 jaw assembly')
    parser.add_argument('--capture-rgbd', type=Path, help='Export one P1 pick-zone RGB-D observation')
    parser.add_argument('--test-parcel-asset', help='Add one real OBJ parcel for an opt-in physics/vision test')
    parser.add_argument('--second-test-parcel-asset', help='Add a second physical parcel for online timing')
    parser.add_argument('--test-parcel-assets', nargs=8, metavar='ASSET',
                        help='Eight physical parcels, supplied in four indexed feed rows')
    parser.add_argument('--contact-candidate-report', type=Path, help='Run a physical single-parcel contact trial')
    parser.add_argument('--contact-rank', type=int, default=5)
    parser.add_argument('--contact-dynamics-control', action='store_true')
    parser.add_argument('--contact-transport-plan', type=Path)
    parser.add_argument('--contact-event-handoff', action='store_true')
    parser.add_argument('--contact-blended-transport', action='store_true')
    parser.add_argument('--online-delivery', action='store_true',
                        help='One P1 test delivery from fresh RGB-D without replaying saved grasp poses')
    parser.add_argument('--online-lookahead', action='store_true', help='Capture during checked transport')
    parser.add_argument('--overlap-row-feed', action='store_true',
                        help='Start the next indexed row only after the loaded arm clears the pickup view')
    parser.add_argument('--feed-rubber-belt', action='store_true',
                        help='Compare a separately modeled rubber feed surface in the indexed scene')
    parser.add_argument('--smooth-feed-brake', action='store_true',
                        help='Opt into the cosine brake experiment for indexed rubber-belt rows')
    parser.add_argument('--adaptive-lift', action='store_true', help='Adapt the loaded lift phase to drive saturation')
    parser.add_argument('--recover-low-slip', action='store_true',
                        help='In indexed simulation, retry after a verified empty grasp or low-slip recovery')
    parser.add_argument('--centered-contact', action='store_true', help='Test a point-cloud-centered closing axis')
    parser.add_argument('--cache', type=Path, default=ROOT / 'p1_migration/generated')
    parser.add_argument('--robot-only', action='store_true')
    parser.add_argument('--conveyor-usd', type=Path)
    parser.add_argument('--robot-base', type=float, nargs=3, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--steps', type=int, default=20)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.capture_rgbd is not None and not (args.collected and args.robotiq and args.enable_cameras):
        parser.error('--capture-rgbd requires --collected --robotiq --enable_cameras.')
    if args.test_parcel_asset is not None and args.capture_rgbd is None:
        parser.error('--test-parcel-asset requires --capture-rgbd.')
    if args.test_parcel_assets and (not args.online_delivery or args.test_parcel_asset or args.second_test_parcel_asset):
        parser.error('--test-parcel-assets requires online delivery and replaces the single and second asset options.')
    if args.online_delivery and (not (args.test_parcel_asset or args.test_parcel_assets)
                                 or args.contact_candidate_report is not None):
        parser.error('--online-delivery requires a test parcel and cannot replay contact candidates.')
    if args.second_test_parcel_asset is not None and not args.online_delivery:
        parser.error('--second-test-parcel-asset requires --online-delivery.')
    if args.online_lookahead and not (args.second_test_parcel_asset or args.test_parcel_assets):
        parser.error('--online-lookahead requires --second-test-parcel-asset.')
    if args.overlap_row_feed and not (args.online_lookahead and args.test_parcel_assets):
        parser.error('--overlap-row-feed requires indexed parcels and --online-lookahead.')
    if args.smooth_feed_brake and not (args.feed_rubber_belt and args.test_parcel_assets):
        parser.error('--smooth-feed-brake requires indexed parcels and --feed-rubber-belt.')
    if args.recover_low_slip and not (args.test_parcel_assets and args.adaptive_lift):
        parser.error('--recover-low-slip requires indexed parcels and --adaptive-lift.')
    if args.adaptive_lift and not (args.online_delivery or args.contact_transport_plan is not None):
        parser.error('--adaptive-lift requires an online or recorded loaded route.')
    if args.centered_contact and not (args.second_test_parcel_asset or args.test_parcel_assets):
        parser.error('--centered-contact requires --second-test-parcel-asset.')
    if args.contact_candidate_report is not None and args.test_parcel_asset is None:
        parser.error('--contact-candidate-report requires --test-parcel-asset.')
    if args.contact_dynamics_control and args.contact_candidate_report is None:
        parser.error('--contact-dynamics-control requires --contact-candidate-report.')
    if args.contact_transport_plan is not None and not args.contact_dynamics_control:
        parser.error('--contact-transport-plan requires --contact-dynamics-control.')
    if args.contact_event_handoff and args.contact_candidate_report is None:
        parser.error('--contact-event-handoff requires --contact-candidate-report.')
    if args.contact_blended_transport and args.contact_transport_plan is None:
        parser.error('--contact-blended-transport requires --contact-transport-plan.')
    if args.robotiq and args.collected is None:
        parser.error('--robotiq requires --collected.')
    if args.collected is not None:
        if args.robot_only or args.conveyor_usd or args.robot_base:
            parser.error('--collected uses the archive scene and installed robot as authored.')
        try:
            scene = extract_collected(args.collected, args.cache)
            tool_urdf = None
            if args.robotiq:
                from .task_assets import build_assembly
                robot = extract_assets(args.archive, args.cache)
                tool_urdf = args.cache.resolve() / 'er7_910_robotiq_sim.urdf'
                build_assembly(robot, tool_urdf)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
        pool = worker_future = None
        if args.online_delivery:
            from concurrent.futures import ThreadPoolExecutor
            from .online_probe import start_worker

            pool = ThreadPoolExecutor(max_workers=1)
            worker_future = pool.submit(start_worker, args.capture_rgbd.resolve())
        try:
            try:
                args.app = AppLauncher(args).app
                preview_collected(args, scene, tool_urdf, worker_future)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)
                    if worker_future.exception() is None:
                        worker_future.result()[0].close()
        except Exception:
            traceback.print_exc()
            if hasattr(args, 'app'):
                if args.headless:
                    # Kit's fast close exits with status zero, even after an error.
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(1)
                args.app.close(wait_for_replicator=False)
            raise
        else:
            close_options = {"wait_for_replicator": False}
            if "skip_cleanup" in signature(args.app.close).parameters:
                close_options["skip_cleanup"] = True
            args.app.close(**close_options)
        return
    supplied = None
    if not args.robot_only:
        supplied = (args.conveyor_usd or (args.cache / SCENE).parent / CONVEYOR_REFERENCE).resolve()
        if not supplied.is_file():
            parser.error(f'P1 scene dependency missing: {CONVEYOR_REFERENCE}. '
                         'Supply --conveyor-usd or use --robot-only.')
        if args.robot_base is None:
            parser.error('P1 has no ER7 installation transform. Supply --robot-base X Y Z.')
    try:
        robot = extract_assets(args.archive, args.cache)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    args.app = AppLauncher(args).app
    try:
        scene = resolve_scene(args.cache.resolve(), supplied) if supplied else None
        preview(args, robot, scene)
    finally:
        args.app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == '__main__':
    main()
