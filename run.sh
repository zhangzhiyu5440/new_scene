#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -n "${P1_ENV_FILE:-}" ]]; then
    # The operator controls this optional local Bash environment file.
    source "$P1_ENV_FILE"
fi
mode="${1:---headless}"
seed="${2:-42}"
case "$mode" in
    --headless) display_args=(--headless) ;;
    --gui) display_args=() ;;
    --check) ;;
    *) printf 'Usage: %s --check | [--headless|--gui] [seed] [new-output-dir]\n' "$0" >&2; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]+$ ]] || { printf 'Invalid seed: %s\n' "$seed" >&2; exit 2; }
export GRASP_SEGMENTATION_BACKEND="${GRASP_SEGMENTATION_BACKEND:-yoloe26}"
case "$GRASP_SEGMENTATION_BACKEND" in
    yoloe26)
        segmentation_python=YOLOE26_PYTHON
        export YOLOE26_CHECKPOINT="$(realpath -m -- "${YOLOE26_CHECKPOINT:-$root/yoloe26/yoloe-26m-seg-pf.pt}")"
        if [[ ! -r "$YOLOE26_CHECKPOINT" ]]; then
            printf 'YOLOE-26 checkpoint not found: %s\n' "$YOLOE26_CHECKPOINT" >&2
            exit 2
        fi
        ;;
    sam3)
        segmentation_python=SAM3_PYTHON
        export SAM3_WORKER_SCRIPT="$root/sam3/worker/sam3_trt_worker.py"
        sam3_plan="$(realpath -e -- "${SAM3_TRT_ENGINE:-$root/sam3/sam3_fp16_scores.plan}")"
        export SAM3_TRT_ENGINE="$sam3_plan"
        test -r "$(dirname -- "$SAM3_TRT_ENGINE")/manifest.json"
        ;;
    *) printf 'Unknown GRASP_SEGMENTATION_BACKEND: %s\n' "$GRASP_SEGMENTATION_BACKEND" >&2; exit 2 ;;
esac
for name in P1_ISAAC_PYTHON P1_GRASPGEN_PYTHON P1_DYNAMICS_PYTHON "$segmentation_python"; do
    executable="${!name:-}"
    if [[ "$executable" != /* || ! -x "$executable" ]]; then
        printf 'Set %s to the absolute path of its Python interpreter.\n' "$name" >&2
        exit 2
    fi
    export "$name"
done
export P1_GRASPGEN_REPO="$root/third_party/GraspGen"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
export P1_ARM_ACCELERATION_RAD_S2=30 GRASP_PERCEPTION_BACKEND=graspgen
cd -- "$root/source"
export PYTHONPATH="$PWD"

if [[ "$mode" == --check ]]; then
    if [[ "$GRASP_SEGMENTATION_BACKEND" == yoloe26 ]]; then
        "$YOLOE26_PYTHON" -c 'from isaaclab_pipeline.grasp_sam_client import SamClient; client = SamClient(); print("YOLOE-26 ready:", client.ready); client.close()'
    else
        PYTHONPATH="$root/sam3/worker" "$SAM3_PYTHON" -c 'import os, tensorrt; from sam3_trt_runtime import TensorRTDetector; TensorRTDetector(os.environ["SAM3_TRT_ENGINE"]); print("TensorRT engine OK:", tensorrt.__version__)'
    fi
    for weight in gen dis; do
        checkpoint="$root/source/models/graspgen/graspgen_robotiq_2f_140_${weight}.pth"
        [[ -r "$checkpoint" ]] || { printf 'GraspGen checkpoint not found: %s\n' "$checkpoint" >&2; exit 2; }
    done
    "$P1_ISAAC_PYTHON" -c 'from importlib.metadata import version; from isaaclab.app import AppLauncher; print("Isaac Sim", version("isaacsim"), "| Isaac Lab", version("isaaclab"))'
    PYTHONPATH="$P1_GRASPGEN_REPO:$PYTHONPATH" "$P1_GRASPGEN_PYTHON" -c 'import torch, pointnet2_ops.pointnet2_utils; from grasp_gen.grasp_server import GraspGenSampler; assert torch.cuda.is_available(); print("GraspGen CUDA", torch.__version__, torch.cuda.get_device_name(0))'
    "$P1_DYNAMICS_PYTHON" -c 'import pinocchio; print("Pinocchio", pinocchio.__version__)'
    exit 0
fi
if [[ "$mode" == --gui && -z "${DISPLAY:-}" ]]; then
    printf 'GUI requires an active X11 display (DISPLAY). Use --headless on a remote server.\n' >&2
    exit 2
fi
out="${3:-$root/runs/seed${seed}_$(date +%Y%m%d_%H%M%S_%N)}"
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
out="$(cd -- "$out" && pwd -P)"
cache="$out/runtime_cache"
cp -a -- "$root/cache" "$cache"
"$P1_ISAAC_PYTHON" "$root/tools/prepare_cache.py" "$cache"
render_args=()
if [[ -n "${P1_RENDERING_MODE:-}" ]]; then
    render_args=(--rendering_mode "$P1_RENDERING_MODE")
fi
exec env -u HEADLESS -u LIVESTREAM P1_TEST_SEED="$seed" "$P1_ISAAC_PYTHON" "$root/tools/launch.py" \
    "${display_args[@]}" "${render_args[@]}" --enable_cameras --collected --robotiq --steps 240 \
    --cache "$cache" --capture-rgbd "$out" --test-parcel-assets 32 91 20 25 31 32 25 91 \
    --online-delivery --online-lookahead --adaptive-lift --centered-contact \
    --feed-rubber-belt --overlap-row-feed --recover-low-slip
