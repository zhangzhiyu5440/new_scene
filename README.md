# ER7 快递包裹分拣仿真

默认感知链路使用 YOLOE-26m FP16 实例分割，从 RGB-D 图像生成包裹点云，再用 GraspGen 生成抓取位姿和分数。完整 Isaac Lab 仿真还会执行 ER7 逆解、碰撞检查、Robotiq 2F-140 抓取、运输和放置，默认连续处理八件。GraspGen-X TensorRT 加速可通过独立的 MuJoCo RGB-D 基准复现。

[部署](#1-克隆与环境准备) · [下载权重](#2-下载模型权重) · [TensorRT 复测](#4-构建-graspgen-x-tensorrt-并复测) · [RTX 5060 实测](#5-rtx-5060-实测延迟)

## 1. 克隆与环境准备

使用有私有仓库访问权限的 GitHub 账号克隆。以下命令以 Linux x86_64、NVIDIA GPU、Python 3.11 和 Bash 为例，均从仓库根目录执行。只复测 RGB-D 延迟时，可跳过 Isaac Sim 和动力学环境。

```bash
git clone https://github.com/zhangzhiyu5440/new_scene.git
cd new_scene
nvidia-smi
```

先装可识别 GPU 的 NVIDIA 驱动、CUDA Toolkit 12.8（含 `nvcc`）、C++ 编译器和 Python 3.11 的 `venv` 支持。MuJoCo 无界面渲染还需要可用的 NVIDIA EGL。RTX 5060 实测使用驱动 `580.196.07` 和 CUDA Toolkit `12.8.93`。

### YOLOE-26 和 GraspGen

```bash
python3.11 -m venv .venvs/yoloe26
python3.11 -m venv .venvs/graspgen
export CUDA_HOME=/usr/local/cuda-12.8   # 按实际安装位置调整
export TORCH_CUDA_ARCH_LIST=12.0       # RTX 5060；其他 GPU 按实际算力填写

for env_name in yoloe26 graspgen; do
  ".venvs/$env_name/bin/python" -m pip install --upgrade pip
done
.venvs/yoloe26/bin/python -m pip install \
  torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.venvs/yoloe26/bin/python -m pip install -r yoloe26/requirements.txt

.venvs/graspgen/bin/python -m pip install \
  torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venvs/graspgen/bin/python -m pip install setuptools wheel ninja \
  'diffusers==0.11.1' 'huggingface-hub==0.25.2' \
  'yourdfpy==0.0.56' 'torch-geometric==2.8.1' \
  opencv-python h5py omegaconf matplotlib meshcat webdataset scikit-learn \
  scikit-image scipy trimesh tensorboard timm addict imageio pyyaml tqdm \
  'open3d==0.19.0' 'python-fcl==0.7.0.11' \
  -r mujoco_scene/requirements.txt
.venvs/graspgen/bin/python -m pip install --no-build-isolation \
  ./third_party/GraspGen/pointnet2_ops
PYTHONPATH="$PWD/third_party/GraspGen" .venvs/graspgen/bin/python -c \
  'import torch, pointnet2_ops.pointnet2_utils; from grasp_gen.grasp_server import GraspGenSampler; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

### Isaac Lab 和动力学（完整分拣仿真）

```bash
python3.11 -m venv .venvs/isaac
python3.11 -m venv .venvs/dynamics
.venvs/isaac/bin/python -m pip install --upgrade pip
.venvs/isaac/bin/python -m pip install \
  torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.venvs/isaac/bin/python -m pip install 'isaacsim[all,extscache]==5.1.0' \
  --extra-index-url https://pypi.nvidia.com
git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git .venvs/IsaacLab
(
  source .venvs/isaac/bin/activate
  cd .venvs/IsaacLab
  ./isaaclab.sh --install none
)
.venvs/isaac/bin/python -m pip install 'trimesh==4.5.1' 'scipy==1.15.3' \
  -r source/isaaclab_pipeline/config/grasp_collision_requirements.txt
.venvs/dynamics/bin/python -m pip install \
  -r source/isaaclab_pipeline/config/dynamics_requirements.txt
```

首次运行时按 NVIDIA 的提示接受 Isaac Sim 许可。已阅读并同意许可时，可在无界面 Shell 中设置 `OMNI_KIT_ACCEPT_EULA=YES`。版本清单在 [environment/](environment/) 中。安装参考 [Isaac Sim 5.1 文档](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)、[Isaac Lab v2.3.2](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.2)。

### 配置本机路径

下面的配置适用于前面创建的环境。已有环境时，将对应变量改为其 Python 的绝对路径。也可参考 [local.env.example](environment/local.env.example)。

```bash
cat > local.env <<ENV
P1_ISAAC_PYTHON="$PWD/.venvs/isaac/bin/python"
P1_GRASPGEN_PYTHON="$PWD/.venvs/graspgen/bin/python"
P1_DYNAMICS_PYTHON="$PWD/.venvs/dynamics/bin/python"
GRASP_SEGMENTATION_BACKEND=yoloe26
YOLOE26_PYTHON="$PWD/.venvs/yoloe26/bin/python"
YOLOE26_CHECKPOINT="$PWD/yoloe26/yoloe-26m-seg-pf.pt"
YOLOE26_DEVICE=0
YOLOE26_IMGSZ=1280
YOLOE26_HALF=1
YOLO_CONFIG_DIR="$PWD/.ultralytics"
YOLO_AUTOINSTALL=false
PYTHONNOUSERSITE=1
P1_RENDERING_MODE=performance
ENV
export P1_ENV_FILE="$PWD/local.env"
set -a
source "$P1_ENV_FILE"
set +a
```

## 2. 下载模型权重

默认分割模型为 YOLOE-26m prompt-free。原版 GraspGen 的 Robotiq 2F-140 配置随仓库提供，需下载生成器与判别器两份权重。当前加速脚本启动时也会先加载这两份 GraspGen 权重。模型及其许可证见 [Ultralytics 权重发布页](https://github.com/ultralytics/assets/releases/tag/v8.4.0)、[GraspGenModels](https://huggingface.co/adithyamurali/GraspGenModels/tree/main/checkpoints)。

```bash
curl --fail --location --retry 3 \
  --output yoloe26/yoloe-26m-seg-pf.pt \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26m-seg-pf.pt

mkdir -p source/models/graspgen
for part in gen dis; do
  name="graspgen_robotiq_2f_140_${part}.pth"
  curl --fail --location --retry 3 --output "source/models/graspgen/$name" \
    "https://huggingface.co/adithyamurali/GraspGenModels/resolve/main/checkpoints/$name"
done
```

三份文件下载完成后应分别位于 `yoloe26/yoloe-26m-seg-pf.pt`、`source/models/graspgen/graspgen_robotiq_2f_140_gen.pth`、`source/models/graspgen/graspgen_robotiq_2f_140_dis.pth`。GraspGen-X 另用一套权重，见第 4 节。

## 3. 启动完整仿真与原版基准

```bash
export P1_ENV_FILE="$PWD/local.env"
bash run.sh --check
bash run.sh --headless 42
# 有 X11 桌面时，也可以运行 bash run.sh --gui 42
```

默认输出在 `runs/`。查看 `online_run_summary.json` 的 `verified`、`requested`、`task_wall_s` 和 `cycles`，分别核对完成件数、目标件数、任务耗时及每轮统计。可在种子后传入一个尚不存在的输出目录。完整仿真同时为渲染和推理分配显存，RTX 5060 8 GB 上曾遇到 CUDA 显存分配失败，下节的 MuJoCo 延迟基准可独立运行。

在已导出 `local.env` 的 Shell 中，可以单独运行 YOLOE + 原版 GraspGen 回放。该脚本产生逐次请求 CSV，首个请求含启动开销。

```bash
mkdir -p runs
MUJOCO_GL=egl "$P1_GRASPGEN_PYTHON" mujoco_scene/scripts/benchmark_perception_chain.py \
  --instance-rank 0 --num-grasps 512 --requests 30 --out runs/perception-chain.csv
```

## 4. 构建 GraspGen-X TensorRT 并复测

在目标 GPU 上安装 CUDA Toolkit 和 TensorRT 开发包（含 `NvInfer.h` 和 `libnvinfer.so`）。下例使用与 RTX 5060 实测一致的 TensorRT 10.16.1.11（CUDA 12），需要按实际布局设置 `TENSORRT_ROOT` 和 `TENSORRT_LIB`。换 GPU 架构或 TensorRT 版本后重新构建引擎。上游说明见 [GraspGen-X C++ 运行指南](https://github.com/NVlabs/GraspGenX/blob/16349a5c5d5cea1da6c3b0541d60c8312f0b0db6/cpp_runtime/README.md)、[TensorRT 兼容性表](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)。

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export TENSORRT_ROOT=/opt/TensorRT-10.16.1.11
export TENSORRT_LIB="$TENSORRT_ROOT/lib"  # 系统包安装时通常为 /usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$TENSORRT_LIB:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GRASPGENX_ROOT="$PWD/experiments/GraspGenX"
export GRASPGENX_ARTIFACTS="$GRASPGENX_ROOT/cpp_runtime/artifacts/ddpm20-p3500-2048-1024-512-512"

git clone https://github.com/NVlabs/GraspGenX.git "$GRASPGENX_ROOT"
git -C "$GRASPGENX_ROOT" checkout 16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
python3.11 -m venv .venvs/graspgenx
ggx_python="$PWD/.venvs/graspgenx/bin/python"
"$ggx_python" -m pip install \
  torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
"$ggx_python" -m pip install -e "$GRASPGENX_ROOT" \
  'cmake>=3.24' ninja 'onnx==1.23.2' 'onnxscript==0.7.1' 'ml-dtypes==0.5.4' \
  'tensorrt-cu12==10.16.1.11' huggingface-hub
export PATH="$PWD/.venvs/graspgenx/bin:$CUDA_HOME/bin:$PATH"

hf download adithyamurali/GraspGenXModel --include 'release/*' \
  --local-dir "$GRASPGENX_ROOT/ext/graspgenx_checkpoints"
hf download adithyamurali/gripper_descriptions --repo-type dataset \
  --include 'gripper_descriptions/assets/x_grippers/robotiq_2f_140/*' \
  --local-dir "$GRASPGENX_ROOT/ext/gripper_descriptions"

ggx_release="$GRASPGENX_ROOT/ext/graspgenx_checkpoints/release"
for diffusion_count in 100 462; do
  graspgenx-install-fast-inference --release-root "$ggx_release" \
    --artifact-directory "$GRASPGENX_ARTIFACTS" \
    --cuda-root "$CUDA_HOME" --tensorrt-root "$TENSORRT_ROOT" \
    --diffusion-grasps "$diffusion_count" --obb-grasps 50
done
"$ggx_python" "$GRASPGENX_ROOT/cpp_runtime/tools/export_gripper_embeddings.py" \
  --release-root "$ggx_release" --gripper-name robotiq_2f_140 \
  --output "$GRASPGENX_ARTIFACTS/robotiq_2f_140_embeddings.npz"
```

两组引擎分别返回 150 个（100 扩散 + 50 OBB）和 512 个候选（462 扩散 + 50 OBB）。实验脚本从同一个产物目录读取两组引擎。权重和夹爪描述来源见 [GraspGenXModel](https://huggingface.co/adithyamurali/GraspGenXModel/tree/main/release)、[gripper_descriptions](https://huggingface.co/datasets/adithyamurali/gripper_descriptions)。

编译 RTX 5060 用的 CUDA 几何模块，安装同进程运行 YOLOE 的依赖，再执行基准。其他 GPU 将 `sm_120` 换成对应的 CUDA 架构。

```bash
nvcc -O3 --fmad=false -arch=sm_120 -Xcompiler=-fPIC --shared \
  experiments/rgbd_cuda_geometry.cu -o experiments/rgbd_cuda_geometry.so
"$P1_GRASPGEN_PYTHON" -m pip install -r yoloe26/requirements.txt
mkdir -p runs

export MUJOCO_GL=egl GGX_INLINE_YOLO=1 GGX_GPU_MASK_REDUCTIONS=1 GGX_MEMORY_OUTPUT=1
YOLOE26_IMGSZ=1280 "$P1_GRASPGEN_PYTHON" experiments/benchmark_rgbd_acceleration.py \
  runs/rgbd-1280.json 30 gpu_geometry_x_native_filter_512
YOLOE26_IMGSZ=640 "$P1_GRASPGEN_PYTHON" experiments/benchmark_rgbd_acceleration.py \
  runs/rgbd-640.json 30 gpu_geometry_x_native_filter_512 gpu_geometry_x_native_filter_150
```

结果 JSON 中的 `runs[].stats_ms.wall_ms` 是端到端 P50 / P95。将 `GGX_MEMORY_OUTPUT` 设为 `0` 可测保留文件输出时的延迟。若要在同一脚本中测原始链路，可将 `GGX_INLINE_YOLO`、`GGX_GPU_MASK_REDUCTIONS` 和 `GGX_MEMORY_OUTPUT` 都设为 `0`，使用 `YOLOE26_IMGSZ=1280` 和 `original_512` 测例。更多实验入口见 [experiments/](experiments/)。

## 5. RTX 5060 实测延迟

输入是一帧由 MuJoCo 生成的 **1280 × 720 RGB-D**，生成后落盘，热态反复回放。计时从读取该帧开始，覆盖 YOLOE 分割、深度反投影与几何过滤、抓取生成及候选返回。相机采集、首次加载、机器人规划与动作均在这个计时范围之外。`1280` 和 `640` 是 YOLOE 的 `imgsz` 设置，原始 RGB-D 帧在两组实验中都是 1280 × 720。

| 路径 | YOLOE `imgsz` | 候选数 | P50（ms） | P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| 原始链路，CPU 几何 + GraspGen | 1280 | 512 | 514.60 | 523.11 |
| CPU 几何优化 + GraspGen | 1280 | 512 | 242.34 | 248.05 |
| GPU 几何 + GraspGen-X 自带过滤 | 1280 | 512 | 157.17 | 171.66 |
| GPU 几何 + GraspGen-X + YOLOE 同进程，文件输出 | 1280 | 512 | 95.51 | 104.43 |
| GPU 几何 + GraspGen-X + YOLOE 同进程，内存返回 | 1280 | 512 | 68.83 | 70.55 |
| GPU 几何 + GraspGen-X + YOLOE 同进程，文件输出 | 640 | 512 | 74.24 | 75.99 |
| GPU 几何 + GraspGen-X + YOLOE 同进程，内存返回 | 640 | 512 | **50.47** | **52.03** |
| GPU 几何 + GraspGen-X + YOLOE 同进程，内存返回 | 640 | 150 | **43.28** | **44.01** |

每组预热 5 次，随后记录 25 或 30 个请求。640 设置下，512 候选内存返回时 YOLOE 推理 P50 为 6.94 ms，GraspGen-X 阶段 P50 为 12.81 ms。其余耗时来自图像读取、分割后处理、点云和结果处理等环节，部分阶段并行。原始链路的 CPU 几何耗时 P50 为 307.29 ms，是初始延迟的主要来源。完整记录见 [对照汇总](benchmarks/rgbd-gpu-acceleration-summary.json)、[1280 内存返回](benchmarks/rgbd-1280-inline-memory.json)、[640 内存返回](benchmarks/rgbd-640-inline-memory.json)。

两个 `imgsz` 在该帧上把不同包裹排在首位。GraspGen-X 自带过滤也会改变点云采样。调整分辨率和候选数后，应重新验证目标选择与抓取成功率。NVIDIA 在 RTX 6000 Ada 上公布的 3.178 ms 对应 GPU 常驻点云到 150 个候选的 CUDA Graph 计时，范围从点云输入开始。详见 [上游性能说明](https://github.com/NVlabs/GraspGenX/blob/16349a5c5d5cea1da6c3b0541d60c8312f0b0db6/cpp_runtime/README.md#default-profile-performance)。

## 6. 可选 SAM3 后端与许可证

如果需要回归 SAM3，在 `local.env` 中设置 `GRASP_SEGMENTATION_BACKEND=sam3`、`SAM3_PYTHON` 和 `SAM3_TRT_ENGINE`。参考 [SAM3 环境清单](environment/sam3_trt.txt)。从 [Meta SAM 3](https://github.com/facebookresearch/sam3) 获取权重并导出与 [manifest.json](sam3/manifest.json) 提示词顺序一致的 ONNX，再在目标 GPU 上构建引擎。

```bash
mkdir -p sam3_rebuilt
cp sam3/manifest.json sam3_rebuilt/
"$SAM3_PYTHON" tools/build_sam3_trt.py --onnx sam3/sam3.onnx \
  --engine sam3_rebuilt/sam3_fp16_scores.plan --protect-scores
```

仓库源码适用 [MIT 许可证](LICENSE)，第三方代码、模型与场景素材适用各自的许可。原版 GraspGen 的代码和权重限研究或评估使用，详见 [第三方许可](licenses/) 和 [GraspGen 许可](https://github.com/NVlabs/GraspGen/blob/main/LICENSE)。本项目交付范围为仿真与离线感知复测。
