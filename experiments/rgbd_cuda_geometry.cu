#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void filter_geometry(
    const float* depth, int width, int x0, int y0, int roi_width, int n,
    const double* params, const double* boxes, int n_static, int n_boxes,
    double* camera, double* robot, uint8_t* states) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int u = x0 + i % roi_width, v = y0 + i / roi_width;
  double z = static_cast<double>(depth[v * width + u]);
  states[i] = 0;
  if (!(z > 0.0) || !isfinite(z)) return;
  z = z * params[4] * 1000.0;
  double cx = static_cast<float>((u - params[2]) * z / params[0]) * 0.001;
  double cy = static_cast<float>((v - params[3]) * z / params[1]) * 0.001;
  double cz = static_cast<float>(z) * 0.001;
  double x = cx * params[5] + cy * params[6] + cz * params[7] + params[14];
  double y = cx * params[8] + cy * params[9] + cz * params[10] + params[15];
  double zz = cx * params[11] + cy * params[12] + cz * params[13] + params[16];
  if (x < params[17] || y < params[18] || zz < params[19] ||
      x > params[20] || y > params[21] || zz > params[22]) return;
  for (int index = 0; index < n_boxes; ++index) {
    const double* b = boxes + index * 18;
    double dx = x - b[0], dy = y - b[1], dz = zz - b[2];
    if (fabs(dx) > b[15] || fabs(dy) > b[16] || fabs(dz) > b[17]) continue;
    double lx = dx * b[6] + dy * b[9] + dz * b[12];
    double ly = dx * b[7] + dy * b[10] + dz * b[13];
    double lz = dx * b[8] + dy * b[11] + dz * b[14];
    if (fabs(lx) <= b[3] && fabs(ly) <= b[4] && fabs(lz) <= b[5]) {
      if (index >= n_static) states[i] = 2;
      return;
    }
  }
  camera[3*i] = cx; camera[3*i+1] = cy; camera[3*i+2] = cz;
  robot[3*i] = x; robot[3*i+1] = y; robot[3*i+2] = zz;
  states[i] = 1;
}

extern "C" int ggx_filter_geometry(
    const float* depth, int width, int x0, int y0, int roi_width, int n,
    const double* params, const double* boxes, int n_static, int n_boxes,
    double* camera, double* robot, uint8_t* states, cudaStream_t stream) {
  filter_geometry<<<(n + 255) / 256, 256, 0, stream>>>(
      depth, width, x0, y0, roi_width, n, params, boxes, n_static, n_boxes, camera, robot, states);
  return cudaGetLastError();
}
