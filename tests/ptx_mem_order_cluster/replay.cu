// SPDX-License-Identifier: Apache-2.0
// The 132 memory-ordered loads and stores of .cluster scope (forms.py), one block for each, 32 lanes with values of their own, and a release/acquire
// handoff across the two blocks of a cluster. One source for nvcc and for the emulator. replay forms OUT, replay handoff OUT.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef CUDA_EMU_NVCC
#include "launch_ex.h"
#include "ptx_traps.h"
#endif
#include "kinds.inc"
constexpr unsigned kLanes = 32, kSlots = kForms * kLanes;

__global__ void forms(const uint64_t* src, uint64_t* dst, uint64_t* out) {
  __shared__ uint64_t s_src[kLanes], s_dst[kLanes];
  const unsigned f = blockIdx.x, t = threadIdx.x, i = f * kLanes + t;
  s_src[t] = src[i];
  s_dst[t] = 0xA5A5A5A5A5A5A5A5ull;
  __syncthreads();
  const uint64_t* const gsrc = src + i;
  uint64_t* const gdst = dst + i;
  const unsigned ssrc = unsigned(__cvta_generic_to_shared(&s_src[t])), sdst = unsigned(__cvta_generic_to_shared(&s_dst[t]));
  const void* const vsrc = &s_src[t];
  unsigned char* const o = reinterpret_cast<unsigned char*>(out + i);
  switch (f) {
#include "forms.inc"
  }
  __syncthreads();
  if (kKind[f] == 1) memcpy(o, gdst, 8);   // the whole slot: what the store wrote, and the guard behind it
  if (kKind[f] == 2) memcpy(o, &s_dst[t], 8);
}

/* Block 1 of a cluster of two stores four words with st.relaxed.cluster and then a flag with st.release.cluster; after the cluster barrier block 0
 * takes the flag with ld.acquire.cluster and the words with ld.relaxed.cluster. In shared memory warp 1 hands four words to warp 0 the same way. */
__global__ void handoff(uint64_t* g, uint64_t* out) {
  __shared__ uint64_t s[8];
  const unsigned rank = blockIdx.x % 2, t = threadIdx.x;
  if (rank == 1 && t == 0) {
    asm volatile("st.relaxed.cluster.global.u16 [%0], %1;" :: "l"(g + 1), "h"((unsigned short)0x8123) : "memory");
    asm volatile("st.relaxed.cluster.global.u32 [%0], %1;" :: "l"(g + 2), "r"(0xC0FFEE01u) : "memory");
    asm volatile("st.relaxed.cluster.global.u64 [%0], %1;" :: "l"(g + 3), "l"(0x8000000000000001ull) : "memory");
    asm volatile("st.relaxed.cluster.global.f64 [%0], %1;" :: "l"(g + 4), "d"(-0.0) : "memory");
    asm volatile("st.release.cluster.global.u32 [%0], %1;" :: "l"(g), "r"(1u) : "memory");
  }
  if (t == 32) {
    const unsigned a = unsigned(__cvta_generic_to_shared(s));
    asm volatile("st.relaxed.cluster.shared.u32 [%0], %1;" :: "r"(a + 8), "r"(0x5EED0001u + rank) : "memory");
    asm volatile("st.relaxed.cluster.shared::cta.u64 [%0], %1;" :: "r"(a + 16), "l"(0x7FF0000000000001ull) : "memory");
    asm volatile("st.release.cluster.shared.u32 [%0], %1;" :: "r"(a), "r"(2u) : "memory");
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (rank == 0 && t == 0) {
    uint32_t flag, w32; unsigned short w16; uint64_t w64; double d;
    asm volatile("ld.acquire.cluster.global.u32 %0, [%1];" : "=r"(flag) : "l"(g) : "memory");
    asm volatile("ld.relaxed.cluster.global.u16 %0, [%1];" : "=h"(w16) : "l"(g + 1) : "memory");
    asm volatile("ld.relaxed.cluster.global.u32 %0, [%1];" : "=r"(w32) : "l"(g + 2) : "memory");
    asm volatile("ld.relaxed.cluster.global.u64 %0, [%1];" : "=l"(w64) : "l"(g + 3) : "memory");
    asm volatile("ld.relaxed.cluster.global.f64 %0, [%1];" : "=d"(d) : "l"(g + 4) : "memory");
    out[0] = flag; out[1] = w16; out[2] = w32; out[3] = w64; memcpy(&out[4], &d, 8);
  }
  __syncthreads();
  if (t == 0) {
    const unsigned a = unsigned(__cvta_generic_to_shared(s));
    uint32_t flag, w; uint64_t x;
    asm volatile("ld.acquire.cluster.shared::cta.u32 %0, [%1];" : "=r"(flag) : "r"(a) : "memory");
    asm volatile("ld.relaxed.cluster.shared.u32 %0, [%1];" : "=r"(w) : "r"(a + 8) : "memory");
    asm volatile("ld.relaxed.cluster.shared.u64 %0, [%1];" : "=l"(x) : "r"(a + 16) : "memory");
    out[8 + 4 * rank] = flag; out[9 + 4 * rank] = w; out[10 + 4 * rank] = x;
  }
  __cluster_barrier_arrive();   // no block leaves while the other may still read
  __cluster_barrier_wait();
}

/* The value of lane t of form f: its own bits, and in some lanes a signaling NaN, the sign alone or all ones, in the low bytes; the rest a guard. */
static uint64_t value(unsigned f, unsigned t) {
  uint64_t x = (f * 32ull + t + 1) * 0x9E3779B97F4A7C15ull; x ^= x >> 29;
  if (t % 8 == 1) x = 0x7FF0000000000001ull ^ (uint64_t(f) << 8);
  if (t % 8 == 2) x = 0x8000000000000000ull;
  if (t % 8 == 3) x = ~0ull;
  if (t % 8 == 4) x = 0x7F8000017C01ull;   // a signaling NaN of 32 bits, and of 16 below it
  return x;
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool forms_mode = !strcmp(argv[1], "forms");
  static uint64_t host[kSlots], got[kSlots];
  for (unsigned f = 0; f < kForms; ++f) for (unsigned t = 0; t < kLanes; ++t) host[f * kLanes + t] = value(f, t);
  uint64_t *src, *dst, *out;
  const size_t n = forms_mode ? kSlots : 16;
  if (cudaMalloc(&src, sizeof host) || cudaMalloc(&dst, sizeof host) || cudaMalloc(&out, n * 8) || cudaMemcpy(src, host, sizeof host, cudaMemcpyHostToDevice) ||
      cudaMemset(dst, 0xA5, sizeof host) || cudaMemset(out, 0xA5, n * 8)) return 3;
#ifdef CUDA_EMU_NVCC
  alignas(128) static unsigned char region[65536];
  emu::shared_region(region, sizeof region);
#endif
  if (forms_mode) {
#ifdef CUDA_EMU_NVCC
    emu::run_grid(dim3(kForms), dim3(kLanes), 0, [&] { forms(src, dst, out); });
#else
    forms<<<kForms, kLanes>>>(src, dst, out);
#endif
  } else {
    if (cudaMemset(src, 0, 64)) return 3;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = 2; attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
    const cudaLaunchConfig_t cfg{dim3(2), dim3(64), 0, nullptr, &attr, 1};
#ifdef CUDA_EMU_NVCC
    emu::blocks_together(2, [] { alignas(128) static thread_local unsigned char r[65536]; emu::shared_region(r, sizeof r); });   // the two blocks of the cluster at once
#endif
    if (cudaLaunchKernelEx(&cfg, handoff, src, out)) return 4;
  }
  if (cudaDeviceSynchronize() || cudaMemcpy(got, out, n * 8, cudaMemcpyDeviceToHost)) return 5;
  FILE* file = fopen(argv[2], "wb");
  return file && fwrite(got, 8, n, file) == n && !fclose(file) ? 0 : 6;
}
