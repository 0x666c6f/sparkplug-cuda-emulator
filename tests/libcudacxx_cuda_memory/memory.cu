// SPDX-License-Identifier: Apache-2.0
// <cuda/memory> in a kernel: align_up, align_down, is_aligned, ptr_rebind, ptr_in_range, ranges_overlap, device::is_address_from of global, shared and
// local pointers for four address spaces, and discard_memory, which may drop only whole 128-byte lines of global memory. The same source for nvcc and for the emulator.
// memory IN OUT: IN has 2,048 rows of 8 words of 4 bytes; OUT gets 8 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/memory>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std; namespace cd = cuda::device;
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks, kRegion = 4096;
__device__ uint8_t pattern(uint32_t i) { return uint8_t(i * 151u + (i >> 8) * 7u + 13u); }
struct Kernel { __device__ void operator()(const uint32_t* in, uint64_t* out, uint8_t* buf) const {
  __shared__ uint32_t sh[kThreads]; __shared__ uint32_t cut[2];
  const uint32_t t = threadIdx.x, r = blockIdx.x * blockDim.x + t; const uint32_t* x = in + 8 * r; uint64_t* o = out + 8 * r;
  uint8_t* region = buf + kRegion * blockIdx.x; uint8_t* p = region + x[0] % kRegion; const size_t a = size_t(1) << (x[1] % 9);
  o[0] = uint64_t(cuda::align_up(p, a) - region); o[1] = uint64_t(cuda::align_down(p, a) - region);
  o[2] = uint64_t(cuda::is_aligned(p, a)) | uint64_t(cuda::is_aligned(static_cast<const volatile void*>(p), a)) << 1;
  o[3] = uint64_t(static_cast<void*>(cuda::ptr_rebind<uint32_t>(p)) == p) | uint64_t(static_cast<const void*>(cuda::ptr_rebind<uint16_t>(static_cast<const uint8_t*>(p))) == p) << 1;
  const uint32_t lo = x[2] % kRegion, hi = lo + x[3] % (kRegion - lo + 1);
  o[4] = uint64_t(cuda::ptr_in_range(p, region + lo, region + hi));
  const uint32_t a1 = x[4] % kRegion, a2 = a1 + x[5] % 64, b1 = x[6] % kRegion, b2 = b1 + x[7] % 64;
#ifdef FAULT_CLOSED  // ranges that only touch are taken to overlap
  o[5] = uint64_t(a1 <= b2 && b1 <= a2 && a1 != a2 && b1 != b2);
#else
  o[5] = uint64_t(cuda::ranges_overlap(region + a1, region + a2, region + b1, region + b2));
#endif
  uint32_t local = x[0]; sh[t] = local;
  const cd::address_space spaces[] = {cd::address_space::global, cd::address_space::shared, cd::address_space::constant, cd::address_space::local};
  const void* ptrs[] = {p, sh + t, &local};  // a __constant__ variable is not here: see README.md
  uint64_t m = 0;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) m |= uint64_t(cd::is_address_from(ptrs[i], spaces[j])) << (4 * i + j);
  o[6] = m | uint64_t(cd::is_address_from(static_cast<const volatile void*>(sh + t), cd::address_space::shared)) << 16;
  // discard_memory: thread 0 drops a range of the block's region; no byte outside the whole lines in it may change, and later stores stay
  if (t == 0) {
    const uint32_t from = x[2] % 640, n = x[3] % 3000; cut[0] = (from + 127) / 128 * 128; cut[1] = (from + n) / 128 * 128;
    cuda::discard_memory(region + from, n);
  }
  __syncthreads();
  uint64_t changed = 0;
  for (uint32_t i = 16 * t; i < 16 * t + 16; ++i)
    if ((i < cut[0] || i >= cut[1]) && region[i] != pattern(kRegion * blockIdx.x + i)) ++changed;
  __syncthreads();
  region[16 * t + 5] = uint8_t(t);
  __syncthreads();
  o[7] = changed | uint64_t(region[16 * ((t + 3) % kThreads) + 5]) << 32;
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t* in; uint64_t* out; uint8_t* buf; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  std::vector<uint32_t> x(kRows * 8); std::vector<uint64_t> h(kRows * 8); std::vector<uint8_t> b(kRegion * kBlocks);
  for (uint32_t i = 0; i < b.size(); ++i) b[i] = uint8_t(i * 151u + (i >> 8) * 7u + 13u);
  if (!from || !to || std::fread(x.data(), 4, kRows * 8, from) != kRows * 8 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 64) || cudaMalloc(&buf, b.size())
      || cudaMemcpy(in, x.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemcpy(buf, b.data(), b.size(), cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 64)) return 1;
  if (reinterpret_cast<uintptr_t>(buf) % 512 != 0) return 3;  // the offsets of align_up and align_down are those of an aligned region
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint32_t*)in, out, buf); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 64, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 8, to) != kRows * 8) return 1;
  return std::fclose(to);
}
