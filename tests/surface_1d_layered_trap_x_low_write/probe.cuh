// Shared by capture.cu (nvcc, sm_121a) and consumer/consumer.cpp (emulator). Unchanged CUDA source.
#pragma once
#include <cstdint>

constexpr int kWidth = 4;
constexpr int kLayers = 3;
constexpr int kCells = kWidth * kLayers;
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kEdgeX = 0;
constexpr int kEdgeY = 1;
constexpr int kProbes = 3;
constexpr int kProbeX[kProbes] = {-4, -8, -2147483648};
constexpr int kProbeY[kProbes] = {1, 1, 1};
constexpr uint32_t kSeedTag = 0xD1150000u;
constexpr uint32_t kStoreTag = 0x8E150000u;

__host__ __device__ constexpr uint32_t seed_word(int x, int y) { return kSeedTag | (uint32_t(y) << 8) | uint32_t(x); }
// Probe index -1 is the legal edge probe.
__host__ __device__ constexpr uint32_t store_word(int probe) { return kStoreTag | uint32_t(probe + 1); }

__global__ void seed_kernel(cudaSurfaceObject_t s) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int y = 0; y < kLayers; ++y)
    for (int x = 0; x < kWidth; ++x) surf1DLayeredwrite(seed_word(x, y), s, x * kStep, y, cudaBoundaryModeTrap);
}

// form 0: both read forms, 1: pointer-out only, 2: value-return only.
template <cudaSurfaceBoundaryMode mode>
__global__ void read_kernel(cudaSurfaceObject_t s, int x, int y, int form, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (form != 2) {
    uint32_t v = 0xDEADBEEFu;
    surf1DLayeredread(&v, s, x, y, mode);
    out[0] = v;
  }
  if (form != 1) out[1] = surf1DLayeredread<uint32_t>(s, x, y, mode);
}

template <cudaSurfaceBoundaryMode mode>
__global__ void write_kernel(cudaSurfaceObject_t s, int x, int y, uint32_t value) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf1DLayeredwrite(value, s, x, y, mode);
}
