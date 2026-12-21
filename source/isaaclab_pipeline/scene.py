"""IsaacLab parcel scene construction and OBJ conversion."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil

import numpy as np

from isaaclab_pipeline.geometry import matrix_to_quat_wxyz


REPO_DIR = Path(__file__).resolve().parents[1]
OBJ_ROOT = REPO_DIR / "data_new" / "merged_assets" / "OBJ"
USD_CACHE = REPO_DIR / "data_new" / "isaaclab_usd_cache"
NATIVE_ASSET_VARIANT_PROTOCOL = "parcel_native_source_variant_v1"
HELDOUT_ASSET_VARIANT_PROTOCOL = "parcel_heldout_size_material_texture_v1"
USER_SCALED_ASSET_VARIANT_PROTOCOL = "parcel_user_uniform_scale_v1"
D435_INTRINSICS = [924.277380, 0.0, 640.0, 0.0, 925.738464, 360.0, 0.0, 0.0, 1.0]
MONITOR_INTRINSICS = [700.0, 0.0, 640.0, 0.0, 700.0, 360.0, 0.0, 0.0, 1.0]
MONITOR_EYE_W = np.asarray([2.0, -2.1, 1.65])
MONITOR_TARGET_W = np.asarray([0.65, -0.20, 0.35])
PICKUP_CENTER_W = np.asarray([0.74, 0.14, 0.20])
PICKUP_SIZE = np.asarray([0.62, 0.62, 0.04])
# Start 1 mm above the pallet top to exclude the known support fixture.
PICKUP_MIN_B = np.asarray([0.41, -0.19, 0.221])
PICKUP_MAX_B = np.asarray([1.07, 0.47, 0.95])
DROP_CENTER_W = np.asarray([0.70, -0.63, 0.12])
DROP_INTERIOR_MIN_B = np.asarray([0.44, -0.85, 0.14])
DROP_INTERIOR_MAX_B = np.asarray([0.96, -0.41, 0.78])


def ros_camera_look_at_quaternion(eye, target):
    """Return a world quaternion for ROS camera axes looking at a target."""
    eye = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.column_stack([right, down, forward])
    return matrix_to_quat_wxyz(rotation)


def d435_intrinsics_contract(actual_intrinsic=None):
    """Describe the calibrated D435 request and Isaac's square-pixel equivalent."""
    requested = np.asarray(D435_INTRINSICS, dtype=np.float64).reshape(3, 3)
    equivalent_focal = float((requested[0, 0] + requested[1, 1]) * 0.5)
    equivalent = requested.copy()
    equivalent[0, 0] = equivalent_focal
    equivalent[1, 1] = equivalent_focal
    record = {
        "requested": {
            "fx": float(requested[0, 0]),
            "fy": float(requested[1, 1]),
            "cx": float(requested[0, 2]),
            "cy": float(requested[1, 2]),
        },
        "renderer_equivalent": {
            "fx": equivalent_focal,
            "fy": equivalent_focal,
            "cx": float(equivalent[0, 2]),
            "cy": float(equivalent[1, 2]),
        },
        "renderer_model": "omniverse_pinhole_square_pixels",
        "non_square_pixel_request": not np.isclose(
            requested[0, 0], requested[1, 1], atol=1e-4
        ),
        "maximum_requested_relative_focal_error": float(
            np.max(
                np.abs(
                    np.asarray([equivalent_focal, equivalent_focal])
                    - np.asarray([requested[0, 0], requested[1, 1]])
                )
                / np.asarray([requested[0, 0], requested[1, 1]])
            )
        ),
    }
    if actual_intrinsic is not None:
        actual = np.asarray(actual_intrinsic, dtype=np.float64)
        if actual.shape != (3, 3) or not np.all(np.isfinite(actual)):
            raise ValueError("actual camera intrinsic must be a finite 3x3 matrix")
        error = np.asarray(
            [
                actual[0, 0] - equivalent[0, 0],
                actual[1, 1] - equivalent[1, 1],
                actual[0, 2] - equivalent[0, 2],
                actual[1, 2] - equivalent[1, 2],
            ],
            dtype=np.float64,
        )
        record["actual"] = {
            "fx": float(actual[0, 0]),
            "fy": float(actual[1, 1]),
            "cx": float(actual[0, 2]),
            "cy": float(actual[1, 2]),
        }
        record["maximum_equivalent_parameter_error_px"] = float(
            np.max(np.abs(error))
        )
        record["actual_matches_renderer_equivalent"] = bool(
            np.max(np.abs(error)) <= 1e-3
        )
    return record


@dataclass(frozen=True)
class ParcelAsset:
    asset_id: str
    obj_path: Path
    usd_path: Path
    dimensions_m: tuple[float, float, float]
    mesh_center_m: tuple[float, float, float]
    mass_kg: float
    conversion_dimension_error_m: float = 0.0
    variant_id: str = ""
    variant_protocol: str = NATIVE_ASSET_VARIANT_PROTOCOL
    dimension_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    appearance_id: str = "source_material_texture"
    appearance_sha256: str | None = None
    layout_dimensions_m: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ParcelVariantSpec:
    """Auditable held-out size and appearance transform for one base mesh."""

    variant_id: str
    protocol: str
    dimension_scale: tuple[float, float, float]
    checker_colors_rgb: tuple[tuple[int, int, int], tuple[int, int, int]]
    checker_tile_px: int
    roughness: float
    appearance_id: str


def validate_uniform_parcel_scale(value):
    value=float(value)
    if not math.isfinite(value) or not 0.<value<=1.:
        raise ValueError('Parcel scale must be finite and within (0,1]')
    return value


def parcel_relative_scales(values,count):
    result={}
    for index,factor in values or []:
        if not math.isfinite(index) or int(index)!=index or not 0<=index<count:
            raise ValueError('Parcel scale index must identify an existing parcel')
        if int(index) in result:raise ValueError('Duplicate parcel scale index')
        result[int(index)]=validate_uniform_parcel_scale(factor)
    return result


def native_asset_variant_id(asset_id,uniform_scale=1.):
    uniform_scale=validate_uniform_parcel_scale(uniform_scale)
    native=f"{asset_id}::{NATIVE_ASSET_VARIANT_PROTOCOL}"
    if uniform_scale==1.:return native
    return f"{native}::{USER_SCALED_ASSET_VARIANT_PROTOCOL}::{uniform_scale.hex()}"


def verify_training_asset_variant_manifest(payload):
    """Validate a frozen v2 manifest and return its declared exposure sets."""
    if payload.get("protocol") != "parcel_training_asset_variant_universe_v2":
        raise ValueError(
            f"unsupported training asset-variant protocol: {payload.get('protocol')!r}"
        )
    if not payload.get("complete", False):
        raise ValueError("training asset-variant manifest is incomplete")
    declared_sha = payload.get("sha256")
    semantic = {key: value for key, value in payload.items() if key != "sha256"}
    observed_sha = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if declared_sha != observed_sha:
        raise ValueError(
            f"training asset-variant manifest hash mismatch: {declared_sha} != {observed_sha}"
        )
    if payload.get("training_variant_protocol") != NATIVE_ASSET_VARIANT_PROTOCOL:
        raise ValueError("unexpected native training variant protocol")
    if (
        payload.get("heldout_evaluation_variant_protocol")
        != HELDOUT_ASSET_VARIANT_PROTOCOL
    ):
        raise ValueError("unexpected held-out evaluation variant protocol")
    asset_ids = {str(value) for value in payload.get("seen_asset_ids", [])}
    variant_ids = {str(value) for value in payload.get("seen_variant_ids", [])}
    if not asset_ids or not variant_ids:
        raise ValueError("training asset-variant manifest has an empty exposure set")
    expected_variants = {native_asset_variant_id(value) for value in asset_ids}
    if variant_ids != expected_variants:
        raise ValueError("seen_variant_ids do not exactly match native seen_asset_ids")
    if int(payload.get("seen_asset_count", -1)) != len(asset_ids):
        raise ValueError("seen_asset_count does not match seen_asset_ids")
    if int(payload.get("seen_variant_count", -1)) != len(variant_ids):
        raise ValueError("seen_variant_count does not match seen_variant_ids")
    return asset_ids, variant_ids


def heldout_variant_spec(asset_id, dimensions_m, seed, ordinal):
    """Return a deterministic variant outside the native training protocol.

    The Parcel generator uses the source mesh at unit scale with its source
    material and texture.  This protocol changes every object's dimensions
    and replaces its complete material set with a generated checker texture.
    Reusing base geometry is intentional and is recorded explicitly; the
    benchmark measures generalization to unseen parcel variants, not unseen
    mesh topology.
    """
    dimensions = np.asarray(dimensions_m, dtype=np.float64)
    if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions)):
        raise ValueError("dimensions_m must be a finite 3-vector")
    if np.any(dimensions <= 0):
        raise ValueError("dimensions_m must be positive")
    scale_palette = np.asarray(
        [
            (0.92, 1.08, 1.04),
            (1.08, 0.94, 1.03),
            (0.95, 1.07, 0.91),
            (1.06, 1.03, 0.93),
            (1.04, 0.91, 1.07),
        ],
        dtype=np.float64,
    )
    color_palette = (
        ((24, 163, 184), (242, 184, 38)),
        ((181, 55, 127), (50, 194, 116)),
        ((63, 92, 201), (231, 111, 45)),
        ((126, 67, 188), (211, 196, 54)),
        ((30, 137, 92), (216, 72, 84)),
    )
    selector = int(
        hashlib.sha256(f"{asset_id}:{seed}:{ordinal}".encode("utf-8")).hexdigest()[:8],
        16,
    )
    palette_index = selector % len(scale_palette)
    # Keep transformed cartons inside the validated scene-size envelope while
    # guaranteeing a non-native physical size on every axis.
    target_dimensions = np.clip(
        dimensions * scale_palette[palette_index], 0.047, 0.270
    )
    scale = target_dimensions / dimensions
    if np.allclose(scale, 1.0, atol=1e-6):
        raise RuntimeError(f"held-out size transform collapsed to native scale: {asset_id}")
    tile_px = (4, 8, 16)[(selector // len(scale_palette)) % 3]
    roughness = (0.18, 0.52, 0.86)[(selector // 17) % 3]
    appearance_id = (
        f"procedural_checker_{palette_index}_tile{tile_px}_rough{roughness:.2f}"
    )
    identity = {
        "asset_id": str(asset_id),
        "protocol": HELDOUT_ASSET_VARIANT_PROTOCOL,
        "dimension_scale": [round(float(value), 9) for value in scale],
        "checker_colors_rgb": color_palette[palette_index],
        "checker_tile_px": tile_px,
        "roughness": roughness,
        "appearance_id": appearance_id,
    }
    suffix = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return ParcelVariantSpec(
        variant_id=f"{asset_id}::{HELDOUT_ASSET_VARIANT_PROTOCOL}::{suffix}",
        protocol=HELDOUT_ASSET_VARIANT_PROTOCOL,
        dimension_scale=tuple(float(value) for value in scale),
        checker_colors_rgb=color_palette[palette_index],
        checker_tile_px=tile_px,
        roughness=roughness,
        appearance_id=appearance_id,
    )


def _write_checker_ppm(path, colors, tile_px, size_px=64):
    """Write a dependency-free P6 texture and return its content hash."""
    first, second = (np.asarray(color, dtype=np.uint8) for color in colors)
    yy, xx = np.indices((size_px, size_px))
    mask = ((xx // tile_px + yy // tile_px) % 2).astype(bool)
    pixels = np.where(mask[..., None], first, second)
    content = f"P6\n{size_px} {size_px}\n255\n".encode("ascii") + pixels.tobytes()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _stage_heldout_obj(obj_path, output_dir, spec):
    """Create an OBJ/MTL pair whose materials all use the held-out texture."""
    source = obj_path.read_text(encoding="utf-8", errors="ignore")
    material_names = sorted(
        {
            fields[1]
            for line in source.splitlines()
            if (fields := shlex.split(line, comments=True))
            and fields[0].lower() == "usemtl"
            and len(fields) >= 2
        }
    )
    if not material_names:
        material_names = ["heldout_material"]
        source = "usemtl heldout_material\n" + source
    lines = [
        line
        for line in source.splitlines()
        if not line.lstrip().lower().startswith("mtllib ")
    ]
    staged_dir = output_dir / "heldout_source"
    staged_dir.mkdir(parents=True, exist_ok=True)
    texture_path = staged_dir / "heldout_checker.ppm"
    appearance_sha256 = _write_checker_ppm(
        texture_path, spec.checker_colors_rgb, spec.checker_tile_px
    )
    obj_output = staged_dir / "object.obj"
    obj_output.write_text(
        "mtllib heldout.mtl\n" + "\n".join(lines) + "\n", encoding="utf-8"
    )
    # Wavefront Ns is not a linear roughness measure.  It is used only to make
    # the material shift visible; the exact benchmark identity is the recorded
    # protocol, generated texture bytes, and roughness value below.
    ns = max(1.0, 2.0 / max(spec.roughness**2, 1e-6) - 2.0)
    material_blocks = []
    for name in material_names:
        material_blocks.extend(
            [
                f"newmtl {name}",
                "Ka 0.250000 0.250000 0.250000",
                "Kd 1.000000 1.000000 1.000000",
                "Ks 0.120000 0.120000 0.120000",
                f"Ns {ns:.6f}",
                "map_Kd heldout_checker.ppm",
                "",
            ]
        )
    (staged_dir / "heldout.mtl").write_text(
        "\n".join(material_blocks), encoding="utf-8"
    )
    return obj_output, appearance_sha256


def read_obj_bounds(path):
    vertices = []
    with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("v "):
                continue
            fields = line.split()
            if len(fields) >= 4:
                vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
    if not vertices:
        raise ValueError(f"OBJ contains no vertices: {path}")
    vertices = np.asarray(vertices, dtype=np.float64)
    return vertices.min(axis=0), vertices.max(axis=0)


def obj_material_textures(obj_path):
    """Return texture files referenced by OBJ material libraries."""
    obj_path = Path(obj_path)
    material_paths = []
    with obj_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            fields = shlex.split(line, comments=True)
            if not fields:
                continue
            directive = fields[0].lower()
            if directive == "mtllib":
                material_paths.extend(obj_path.parent / item for item in fields[1:])
            elif directive in {"v", "vt", "vn", "f"}:
                break
    textures = []
    for material_path in material_paths:
        if not material_path.is_file():
            raise FileNotFoundError(material_path)
        with material_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                fields = shlex.split(line, comments=True)
                if fields and fields[0].lower().startswith("map_") and len(fields) >= 2:
                    texture = material_path.parent / fields[-1]
                    if not texture.is_file():
                        raise FileNotFoundError(texture)
                    textures.append(texture)
    return textures


def select_parcel_sources(
    count,
    seed,
    obj_root=OBJ_ROOT,
    asset_split="all",
    seen_asset_ids=None,
    asset_overrides=None,
):
    valid_splits = {
        "all",
        "train",
        "heldout",
        "heldout_variants",
        "execution_train",
        "execution_val",
        "execution_test",
    }
    if asset_split not in valid_splits:
        raise ValueError(f"asset_split must be one of {sorted(valid_splits)}")
    candidates = []
    for obj_path in sorted(Path(obj_root).glob("*/object.obj")):
        try:
            minimum, maximum = read_obj_bounds(obj_path)
            obj_material_textures(obj_path)
        except (OSError, ValueError):
            continue
        dimensions = (maximum - minimum) * 0.001
        if np.any(dimensions < 0.045) or np.any(dimensions > 0.28):
            continue
        if float(dimensions.max() / dimensions.min()) > 4.0:
            continue
        hash_value = int(
            hashlib.sha256(obj_path.parent.name.encode("utf-8")).hexdigest()[:8], 16
        )
        if seen_asset_ids is not None and asset_split in {"train", "heldout"}:
            is_seen = obj_path.parent.name in seen_asset_ids
            if asset_split == "train" and not is_seen:
                continue
            if asset_split == "heldout" and is_seen:
                continue
        else:
            bucket = hash_value % 5
            if asset_split == "train" and bucket == 0:
                continue
            if asset_split == "heldout" and bucket != 0:
                continue
        execution_bucket = hash_value % 20
        if asset_split == "execution_train" and execution_bucket >= 14:
            continue
        if asset_split == "execution_val" and not 14 <= execution_bucket < 17:
            continue
        if asset_split == "execution_test" and execution_bucket < 17:
            continue
        candidates.append((obj_path, minimum, maximum))
    if len(candidates) < count:
        raise RuntimeError(f"only {len(candidates)} usable parcel meshes for requested count {count}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), size=count, replace=False)
    selected = [candidates[int(index)] for index in chosen]
    by_id = {path.parent.name: (path, minimum, maximum) for path, minimum, maximum in candidates}
    for ordinal, asset_id in (asset_overrides or {}).items():
        if asset_id not in by_id:
            raise ValueError(f"Parcel asset override {asset_id} is not a usable parcel mesh")
        if any(path.parent.name == asset_id for i, (path, _, _) in enumerate(selected) if i != ordinal):
            raise ValueError(f"Parcel asset override {asset_id} duplicates another selected parcel")
        selected[ordinal] = by_id[asset_id]
    return selected


def parcel_asset_overrides(values, count):
    result = {}
    for index, asset_id in values or []:
        index = int(index)
        if not 0 <= index < count:
            raise ValueError("Parcel asset override index must identify an existing parcel")
        if index in result:
            raise ValueError("Duplicate parcel asset override index")
        result[index] = str(asset_id)
    return result


def convert_parcel_assets(
    count,
    seed,
    cache_dir=USD_CACHE,
    asset_split="all",
    seen_asset_ids=None,
    seen_variant_ids=None,
    uniform_scale=1.,
    relative_scales=None,
    asset_overrides=None,
):
    """Convert selected OBJ files after the Isaac application has launched."""
    uniform_scale=validate_uniform_parcel_scale(uniform_scale)
    relative_scales=parcel_relative_scales(list((relative_scales or {}).items()),count)
    if (uniform_scale!=1. or relative_scales) and asset_split=='heldout_variants':
        raise ValueError('User scale must not alter the held-out benchmark variant protocol')
    import isaaclab.sim as sim_utils
    from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
    from pxr import Sdf, Usd, UsdGeom

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    assets = []
    for ordinal, (obj_path, minimum_mm, maximum_mm) in enumerate(select_parcel_sources(
        count,
        seed,
        asset_split=asset_split,
        seen_asset_ids=seen_asset_ids,
        asset_overrides=asset_overrides,
    )):
        asset_id = obj_path.parent.name
        native_dimensions = (maximum_mm - minimum_mm) * 0.001
        native_center_m = (minimum_mm + maximum_mm) * 0.0005
        variant_spec = None
        if asset_split == "heldout_variants":
            variant_spec = heldout_variant_spec(
                asset_id, native_dimensions, seed, ordinal
            )
            if seen_variant_ids is None:
                raise ValueError(
                    "heldout_variants requires a training variant manifest"
                )
            if variant_spec.variant_id in seen_variant_ids:
                raise ValueError(
                    f"held-out variant leaked into training manifest: {variant_spec.variant_id}"
                )
            dimension_scale = np.asarray(variant_spec.dimension_scale)
            variant_id = variant_spec.variant_id
            variant_protocol = variant_spec.protocol
            appearance_id = variant_spec.appearance_id
        else:
            effective_scale=uniform_scale*relative_scales.get(ordinal,1.)
            dimension_scale = np.full(3,effective_scale,dtype=np.float64)
            variant_id = native_asset_variant_id(asset_id,effective_scale)
            variant_protocol = (NATIVE_ASSET_VARIANT_PROTOCOL if effective_scale==1.
                else USER_SCALED_ASSET_VARIANT_PROTOCOL)
            appearance_id = "source_material_texture"
        dimensions = native_dimensions * dimension_scale
        center_m = native_center_m * dimension_scale
        cache_key = hashlib.sha256(variant_id.encode("utf-8")).hexdigest()[:16]
        output_dir = cache_dir / asset_id / cache_key
        output_name = "parcel.usd"
        texture_dir = output_dir / "textures"
        texture_dir.mkdir(parents=True, exist_ok=True)
        appearance_sha256 = None
        conversion_obj_path = obj_path
        if variant_spec is not None:
            conversion_obj_path, appearance_sha256 = _stage_heldout_obj(
                obj_path, output_dir, variant_spec
            )
        else:
            for texture in obj_material_textures(obj_path):
                destination = texture_dir / texture.name
                if not destination.is_file() or destination.stat().st_size != texture.stat().st_size:
                    shutil.copy2(texture, destination)
        mass = float(np.clip(np.prod(dimensions) * 180.0, 0.15, 2.5))
        usd_path = output_dir / output_name
        # Older Isaac Lab installs lack the current decomposition config.
        # The deployment already ships the cooked native parcel meshes.
        use_packaged_usd = (
            not hasattr(sim_utils, "ConvexDecompositionPropertiesCfg")
            and variant_spec is None and np.all(dimension_scale == 1.0)
            and usd_path.is_file()
        )
        if not use_packaged_usd:
            converter = MeshConverter(
                MeshConverterCfg(
                    asset_path=str(conversion_obj_path.absolute()),
                    usd_dir=str(output_dir.resolve()),
                    usd_file_name=output_name,
                    force_usd_conversion=False,
                    make_instanceable=False,
                    translation=tuple(-center_m),
                    scale=tuple(float(value) * 0.001 for value in dimension_scale),
                    mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=False,
                        solver_position_iteration_count=16,
                        solver_velocity_iteration_count=2,
                        max_depenetration_velocity=2.0,
                    ),
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        contact_offset=0.003,
                        rest_offset=0.0,
                    ),
                    mesh_collision_props=sim_utils.ConvexDecompositionPropertiesCfg(
                        max_convex_hulls=16,
                        hull_vertex_limit=64,
                        min_thickness=0.001,
                    ),
                )
            )
            usd_path = Path(converter.usd_path)
        if not usd_path.is_file():
            raise RuntimeError(f"mesh conversion did not produce {usd_path}")
        stage = Usd.Stage.Open(str(usd_path))
        if stage is None or not stage.GetDefaultPrim().IsValid():
            raise RuntimeError(f"could not inspect converted USD dimensions: {usd_path}")
        if use_packaged_usd:
            for prim in stage.Traverse():
                for attribute in prim.GetAttributes():
                    if attribute.GetTypeName() != Sdf.ValueTypeNames.Asset:
                        continue
                    value = attribute.Get()
                    if value and Path(value.path).is_absolute():
                        texture = texture_dir / Path(value.path).name
                        if texture.is_file():
                            attribute.Set(Sdf.AssetPath(f"./textures/{texture.name}"))
            if stage.GetRootLayer().dirty:
                stage.GetRootLayer().Save()
        bounds = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        ).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedBox()
        converted_dimensions = np.asarray(bounds.GetSize(), dtype=np.float64)
        dimension_error = float(np.max(np.abs(converted_dimensions - dimensions)))
        if dimension_error >= 0.001:
            raise RuntimeError(
                f"converted USD dimension error {dimension_error:.6f} m exceeds 1 mm: "
                f"{usd_path}"
            )
        assets.append(
            ParcelAsset(
                asset_id=asset_id,
                obj_path=obj_path.absolute(),
                usd_path=usd_path.resolve(),
                dimensions_m=tuple(float(value) for value in dimensions),
                mesh_center_m=tuple(float(value) for value in center_m),
                mass_kg=mass,
                conversion_dimension_error_m=dimension_error,
                variant_id=variant_id,
                variant_protocol=variant_protocol,
                dimension_scale=tuple(float(value) for value in dimension_scale),
                appearance_id=appearance_id,
                appearance_sha256=appearance_sha256,
                layout_dimensions_m=(tuple(native_dimensions*uniform_scale)
                    if relative_scales.get(ordinal,1.)!=1. else None),
            )
        )
    return assets


def initial_parcel_poses(assets, seed):
    """Place parcels in four stable columns using their measured dimensions."""
    rng = np.random.default_rng(seed)
    poses = [None] * len(assets)
    pallet_top = float(PICKUP_CENTER_W[2] + PICKUP_SIZE[2] * 0.5)
    x_slots = [0.55, 0.85]
    y_slots = [-0.01, 0.29]
    slot_centers = [
        np.asarray([x_slots[slot % 2], y_slots[slot // 2]], dtype=np.float64)
        for slot in range(4)
    ]
    stack_tops = np.full(4, pallet_top, dtype=np.float64)

    oriented = []
    for asset in assets:
        dimensions = np.asarray(asset.dimensions_m, dtype=np.float64)
        vertical_axis = int(np.argmin(dimensions))
        horizontal_axes = [axis for axis in range(3) if axis != vertical_axis]
        base_rotation = np.zeros((3, 3), dtype=np.float64)
        base_rotation[0, horizontal_axes[0]] = 1.0
        base_rotation[1, horizontal_axes[1]] = 1.0
        base_rotation[2, vertical_axis] = 1.0
        if np.linalg.det(base_rotation) < 0:
            base_rotation[1] *= -1.0
        world_dimensions = np.abs(base_rotation) @ dimensions
        oriented.append((base_rotation, world_dimensions))

    # Larger footprints form the first layer. Pair similarly sized parcels in
    # each column so that upper parcels do not start with a large overhang.
    footprint_order = sorted(
        range(len(assets)),
        key=lambda index: float(oriented[index][1][0] * oriented[index][1][1]),
        reverse=True,
    )
    placement_order = []
    for layer_start in range(0, len(footprint_order), 4):
        placement_order.extend(footprint_order[layer_start : layer_start + 4])

    support_centers = [center.copy() for center in slot_centers]
    pallet_min_xy = PICKUP_CENTER_W[:2] - PICKUP_SIZE[:2] * 0.5 + 0.004
    pallet_max_xy = PICKUP_CENTER_W[:2] + PICKUP_SIZE[:2] * 0.5 - 0.004
    for rank, index in enumerate(placement_order):
        asset = assets[index]
        base_rotation, world_dimensions = oriented[index]
        layer = rank // 4
        slot = rank % 4
        yaw = float(rng.uniform(-math.radians(8.0), math.radians(8.0)))
        if layer == 0:
            center_xy = slot_centers[slot] + rng.uniform(-0.004, 0.004, size=2)
            support_centers[slot] = center_xy.copy()
        else:
            center_xy = support_centers[slot] + rng.uniform(-0.003, 0.003, size=2)
        dx, dy = (float(value) for value in world_dimensions[:2])
        footprint_half_extent = 0.5 * np.asarray(
            [
                abs(math.cos(yaw)) * dx + abs(math.sin(yaw)) * dy,
                abs(math.sin(yaw)) * dx + abs(math.cos(yaw)) * dy,
            ]
        )
        center_xy = np.clip(
            center_xy,
            pallet_min_xy + footprint_half_extent,
            pallet_max_xy - footprint_half_extent,
        )
        height = float(world_dimensions[2])
        z = stack_tops[slot] + height * 0.5 + 0.003
        stack_tops[slot] = z + height * 0.5
        yaw_rotation = np.asarray(
            [
                [math.cos(yaw), -math.sin(yaw), 0.0],
                [math.sin(yaw), math.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        quat = tuple(matrix_to_quat_wxyz(yaw_rotation @ base_rotation))
        poses[index] = ((float(center_xy[0]), float(center_xy[1]), z), quat)
    return poses


def drop_bin_parts():
    """Return bin collision geometry derived from the configured center."""
    center_x, center_y, _ = (float(value) for value in DROP_CENTER_W)
    return {
        "drop_floor": ((center_x, center_y, 0.12), (0.56, 0.48, 0.04)),
        "drop_back": ((center_x, center_y - 0.24, 0.31), (0.56, 0.04, 0.42)),
        "drop_front": ((center_x, center_y + 0.24, 0.31), (0.56, 0.04, 0.42)),
        "drop_left": ((center_x - 0.28, center_y, 0.31), (0.04, 0.44, 0.42)),
        "drop_right": ((center_x + 0.28, center_y, 0.31), (0.04, 0.44, 0.42)),
    }


def build_scene_cfg(assets, seed):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import (
        AssetBaseCfg,
        RigidObjectCfg,
        RigidObjectCollectionCfg,
        SurfaceGripperCfg,
    )
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass
    from isaaclab_assets.robots.universal_robots import UR10_SHORT_SUCTION_CFG

    @configclass
    class ParcelSceneCfg(InteractiveSceneCfg):
        pass

    cfg = ParcelSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=False)
    cfg.lazy_sensor_update = True
    robot_cfg = UR10_SHORT_SUCTION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot_cfg.init_state.pos = (0.0, 0.0, 0.0)
    cfg.robot = robot_cfg
    cfg.surface_gripper = SurfaceGripperCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ee_link/SurfaceGripper",
        max_grip_distance=0.0075,
        shear_force_limit=5000.0,
        coaxial_force_limit=5000.0,
        retry_interval=0.05,
    )
    cfg.ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    cfg.pickup_pallet = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PickupPallet",
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(PICKUP_CENTER_W)),
        spawn=sim_utils.CuboidCfg(
            size=tuple(PICKUP_SIZE),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.38, 0.27, 0.16)),
        ),
    )
    bin_color = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.35, 0.48))
    for name, (position, size) in drop_bin_parts().items():
        setattr(
            cfg,
            name,
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                init_state=AssetBaseCfg.InitialStateCfg(pos=position),
                spawn=sim_utils.CuboidCfg(
                    size=size,
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=bin_color,
                ),
            ),
        )

    rigid_objects = {}
    for index, (asset, (position, quaternion)) in enumerate(
        zip(assets, initial_parcel_poses(assets, seed))
    ):
        rigid_objects[f"parcel_{index:02d}"] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Parcel_{index:02d}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=quaternion),
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(asset.usd_path),
                semantic_tags=[
                    ("class", "parcel"),
                    ("asset_id", asset.asset_id),
                    ("variant_id", asset.variant_id),
                ],
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=2,
                    max_depenetration_velocity=2.0,
                ),
            ),
        )
    cfg.parcels = RigidObjectCollectionCfg(rigid_objects=rigid_objects)
    cfg.rgbd_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
        colorize_semantic_segmentation=False,
        depth_clipping_behavior="zero",
        offset=CameraCfg.OffsetCfg(
            pos=(float(PICKUP_CENTER_W[0]), float(PICKUP_CENTER_W[1]), 1.25),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros",
        ),
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=D435_INTRINSICS,
            width=1280,
            height=720,
            clipping_range=(0.05, 2.0),
        ),
    )
    cfg.monitor_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/MonitorCamera",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in MONITOR_EYE_W),
            rot=tuple(
                float(value)
                for value in ros_camera_look_at_quaternion(
                    MONITOR_EYE_W, MONITOR_TARGET_W
                )
            ),
            convention="ros",
        ),
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=MONITOR_INTRINSICS,
            width=1280,
            height=720,
            clipping_range=(0.05, 4.0),
        ),
    )
    cfg.dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.88, 0.91, 1.0)),
    )
    cfg.key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.2, 0.1, 2.2)),
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0),
    )
    return cfg


def static_world_cuboids():
    cuboids = [
        {
            "name": "pickup_pallet",
            "center": PICKUP_CENTER_W.tolist(),
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "dimensions": PICKUP_SIZE.tolist(),
        }
    ]
    for name, (position, size) in drop_bin_parts().items():
        cuboids.append(
            {
                "name": name,
                "center": list(position),
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "dimensions": list(size),
            }
        )
    return cuboids
