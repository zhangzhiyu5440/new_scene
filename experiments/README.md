# GPU 加速实验

完整链路的对照结果在 [benchmarks](../benchmarks/rgbd-gpu-acceleration-summary.json)。
部署自检和原版抓取入口见 [项目说明](../README.md)。模型权重和 TensorRT
引擎由各上游渠道提供，运行环境说明见项目说明。

1. 在目标 GPU 上准备 NVIDIA CUDA Toolkit 和 TensorRT。安装部署环境，并按
   [NVIDIA GraspGen-X 原生运行指南](https://github.com/NVlabs/GraspGenX/blob/main/cpp_runtime/README.md)
   准备 GraspGen-X，实验使用源码提交
   `16349a5c5d5cea1da6c3b0541d60c8312f0b0db6`。
2. 用官方工具构建默认 PTV3 点云容量的两组引擎。150 候选配置为
   100 扩散 + 50 OBB，512 候选配置为 462 扩散 + 50 OBB。两组可以共用
   PTV3 引擎。导出 `robotiq_2f_140_embeddings.npz` 并放在引擎产物根目录。
3. 按目标 GPU 更换下面的编译架构。RTX 5060 使用 `sm_120`。

   ```bash
   nvcc -O3 --fmad=false -arch=sm_120 -Xcompiler=-fPIC --shared \
     experiments/rgbd_cuda_geometry.cu -o experiments/rgbd_cuda_geometry.so
   ```

4. 导出项目自检所用的 YOLOE 环境变量，以及 `GRASPGENX_ROOT`、
   `GRASPGENX_ARTIFACTS` 和包含 TensorRT/CUDA 动态库的 `LD_LIBRARY_PATH`。
   在部署的 GraspGen Python 环境中安装 MuJoCo。在同进程模式中也需要将
   `yoloe26/requirements.txt` 安装到该环境。

   ```bash
   export YOLOE26_CHECKPOINT="$PWD/yoloe26/yoloe-26m-seg-pf.pt"
   export GGX_INLINE_YOLO=1 GGX_GPU_MASK_REDUCTIONS=1 GGX_MEMORY_OUTPUT=1 MUJOCO_GL=egl
   "$P1_GRASPGEN_PYTHON" experiments/benchmark_rgbd_acceleration.py \
     ./rgbd-result.json 30 gpu_geometry_x_native_filter_512
   ```

压测使用仿真 RGB-D 回放。CPU 点云对照入口为
`profile_rgbd_geometry.py`，单独的 GraspGen-X 模型对照入口为
`benchmark_graspgenx.py`。
