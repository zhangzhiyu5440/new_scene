# 新场景 v1：ER7 包裹分拣仿真交付

版本：2026-11-22。适用于 Linux x86_64 上的 IsaacLab 仿真评估，不含真机控制程序，不用于生产设备直接上线。

> 公开仓库说明：模型权重与 TensorRT 引擎不随仓库提供（获取方法见第 3 节）；仓库自身代码以 MIT 许可证发布（见 LICENSE），`third_party/` 下的第三方组件与模型权重仍适用各自许可证（见 `licenses/`）。

## 1. 链路

固定 RGB-D 相机 → YOLOE-26m FP16 实例分割（与深度反投影并行）→ 实例点云稳定采样到 2048 点 → GraspGen 输出 6D 抓取位姿及分数 → ER7 解析 IK、碰撞和带载可行性检查 → Robotiq 2F-140 双侧夹持 → 抬升、运输、释放到放置带 → 处理下一件。当前件离开取件视野后开始下一帧感知和前瞻规划。无训练、无需 H5 标签，也不使用仿真 GT 掩码生成候选。

默认连续处理八件，场景由 Collected_all 导入。固定包裹模型 ID 为 32、91、20、25、31、32、25、91，仿真关节加速度上限 30 rad/s²。运输阶段不因内指节接触单独停机；返回预抓取阶段仅对指垫与场景固定包裹允许最多 5 mm 碰撞模型重叠。滑移、跟踪和其他碰撞检查仍在。

## 2. 部署与启动

克隆仓库后进入部署目录。

**环境不在压缩包内。** 先安装 NVIDIA 驱动，再准备四个独立 Python 环境。原机为 Ubuntu 22.04、RTX 5090 32 GB、驱动 580.159.03；不同 GPU/驱动需要现场复测。环境目录可自行指定。

| 环境变量 | 验证版本及安装要点 |
| --- | --- |
| P1_ISAAC_PYTHON | Python 3.11，Isaac Sim 5.1.0.0、Isaac Lab 2.3.2，PyTorch 2.7.0+cu128。参照 [Isaac Lab 2.3.2 发布页](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.2) 安装。原机另有 trimesh 4.5.1、python-fcl 0.7.0.11、SciPy 1.15.3。 |
| P1_GRASPGEN_PYTHON | Python 3.10，PyTorch 2.9.1+cu128。按包内 third_party/GraspGen/README.md 安装推理依赖。先装 PyTorch，再安装该目录下的 PointNet2 扩展；CUDA Toolkit 和 PyTorch 编译版本需匹配。原机版本见 environment/graspgen.txt。 |
| YOLOE26_PYTHON | 安装适配目标 GPU 的 CUDA 版 PyTorch 和 torchvision，再安装 `yoloe26/requirements.txt`。默认使用 YOLOE-26m prompt-free 权重。 |
| SAM3_PYTHON（可选） | Python 3.12，PyTorch 2.9.0+cu130、torchvision 0.24.0+cu130、tensorrt-cu13 10.14.1.48.post1，另需 NumPy 1.26.4、OpenCV 和 Pillow。带 TensorRT 引擎即可运行，不需要另外下载 PyTorch 格式的 sam3.pt。 |
| P1_DYNAMICS_PYTHON | Python 3.11，Pinocchio（PyPI 包名 pin）3.7.0、NumPy 2.3.5、SciPy 1.17.1。若导入时报 cmeel/Boost/URDF 库错误，对照 environment/piper_dynamics_py311.txt。 |

environment/ 中的四份清单是原机版本记录，不是可不加检查地跨环境混装的安装脚本。安装 PointNet2 扩展的示例（在 GraspGen 环境中执行）：

    export CUDA_HOME=/usr/local/cuda-12.8
    python -m pip install setuptools wheel ninja
    python -m pip install --no-build-isolation ./third_party/GraspGen/pointnet2_ops

准备默认分割模型，再复制配置模板并填写 Python 路径。YOLOE-26 以原始 RGB 分辨率输出实例掩码，经现有 RGB-D 几何过滤传入 GraspGen。`YOLOE26_IMGSZ`、`YOLOE26_DEVICE`、`YOLOE26_CONFIDENCE_THRESHOLD` 可在 `local.env` 中调整。

    curl -fL -o yoloe26/yoloe-26m-seg-pf.pt \
      https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26m-seg-pf.pt

    cp environment/local.env.example local.env
    export P1_ENV_FILE="$PWD/local.env"
    bash run.sh --check
    bash run.sh --headless 42
    bash run.sh --gui 42

服务器无桌面时使用无界面模式。GUI 要求发起终端可访问 X11。可指定一个尚不存在的输出目录，例如：

    bash run.sh --headless 42 "$HOME/p1-results/seed42-run1"

默认输出到交付目录下 runs/。任务汇总在 online_run_summary.json；verified 是实际完成件数，requested 是目标件数，task_wall_s 不含启动。每轮目录保留 RGB、深度、模型输出和规划/接触日志。不要把进程正常退出等同于 8/8。

SAM3 版本在原服务器验证：环境检查通过，无界面 seed 42 完成 8/8，任务耗时 16.62 秒。未在甲方服务器测试。

## 3. 权重、计时与 SAM3 配置

分割基准重复读取所给 RGB 图像，记录首帧及热态的模型推理和掩码 IPC 时延。RGB-D 基准在 MuJoCo 采集一帧，然后关闭观测缓存，重复运行分割、点云准备和 GraspGen，测量到抓取候选输出的延迟。两项计时均使用常驻 worker。

    set -a
    source ./local.env
    set +a
    export YOLOE26_CHECKPOINT="${YOLOE26_CHECKPOINT:-$PWD/yoloe26/yoloe-26m-seg-pf.pt}"
    "$YOLOE26_PYTHON" tools/benchmark_segmentation.py \
      mujoco_scene/runs/perception_source_yoloe26_compat_g512/perception/rgb.png \
      --out runs/segmentation_benchmark.json
    MUJOCO_GL=egl "$P1_GRASPGEN_PYTHON" mujoco_scene/scripts/benchmark_perception_chain.py \
      --instance-rank 0 --requests 30 --out runs/perception_chain_local.csv

运行完整仿真后，可从 `online_run_summary.json` 的 `cycles` 查看感知加规划、抓放执行和预取等待时间。实时相机到夹爪闭合的延迟需要在目标设备上用相机和夹爪反馈单独计时。

使用 SAM3 时，在 `local.env` 中设置 `GRASP_SEGMENTATION_BACKEND=sam3` 并填写 `SAM3_PYTHON`。

- 公开仓库不含 `sam3/sam3.onnx`、`sam3/*.plan` 与 `source/models/graspgen/*.pth`。SAM3 权重请从 Meta 获取并导出 ONNX（保留 `sam3/manifest.json` 中的提示词顺序），再用 `tools/build_sam3_trt.py` 重建 TensorRT 引擎；GraspGen 权重从 [GraspGenModels](https://huggingface.co/adithyamurali/GraspGenModels) 下载后放入 `source/models/graspgen/`。
- 原机 FP16 引擎随包提供。若 `--check` 无法加载引擎，先核对 GPU 架构、驱动和 TensorRT 版本。需要时在甲方机器用随包 ONNX 重建。参照 [NVIDIA TensorRT 兼容性说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)。

      mkdir -p sam3_rebuilt
      cp sam3/manifest.json sam3_rebuilt/
      "$SAM3_PYTHON" tools/build_sam3_trt.py --onnx sam3/sam3.onnx --engine sam3_rebuilt/sam3_fp16_scores.plan --protect-scores
      export SAM3_TRT_ENGINE="$PWD/sam3_rebuilt/sam3_fp16_scores.plan"
      bash run.sh --check

  重建前请在当前 shell 设置 SAM3_PYTHON；如只写在 local.env，可执行 `source ./local.env`。保留 manifest.json 中固定的提示词顺序。新引擎需重新检查掩码、完成件数和耗时。
- 种子固定的是抓取推理随机数。渲染、接触仿真和规划时序仍可能改变结果，不能承诺任意种子都完成八件。真机投用前需另做安装、标定、速度/力矩约束及安全验证。
- [GraspGen 代码与权重](https://github.com/NVlabs/GraspGen/blob/main/LICENSE)仅供研究或评估，不授予商业生产使用权；权重来源为 [GraspGenModels](https://huggingface.co/adithyamurali/GraspGenModels)。代码基于包内 UPSTREAM_COMMIT，原机局部修改见 LOCAL_CHANGES.patch。SAM3 许可证及 GraspGen 许可证均在 licenses/。场景 CAD 与包裹素材在对外使用前应确认授权范围。
- 本包不复制 Isaac Sim、系统驱动、Conda 环境或训练数据。部署只访问当前包和所配置的环境，不要求建立原服务器的 /data1、/data2 工程目录。
