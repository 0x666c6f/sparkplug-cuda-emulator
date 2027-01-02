// SPDX-License-Identifier: Apache-2.0
// The 800 FP16, BF16 and f32-vector atom/red .add spellings of forms.py, one block for each. Lanes 0-15 each add to a word of their own
// (edges and mixed bits: rounding, subnormals, infinities, NaNs); lanes 16-31 all add to one word, with sums exact in any order. One source
// for nvcc and for the emulator. replay forms OUT
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef CUDA_EMU_NVCC
#include "ptx_traps.h"
#endif
#include "kinds.inc"
constexpr unsigned kLanes = 32, kSlot = 16, kSlots = 17, kOld = kLanes * kSlot, kMem = kSlots * kSlot, kOut = kOld + kMem;

/* A lane adds its operand to its word (lanes 16-31: the one word of slot 16) and writes the old value it gets (atom) to its 16 bytes. */
__global__ void forms(const unsigned char* operand, unsigned char* mem, unsigned char* old) {
  alignas(16) __shared__ unsigned char s_mem[kMem];
  const unsigned f = blockIdx.x, t = threadIdx.x, slot = t < 16 ? t : 16;
  unsigned char* const g = mem + f * kMem;
  if (kShared[f])
    for (unsigned i = t; i < kMem; i += kLanes) s_mem[i] = g[i];
  __syncthreads();
  unsigned char* const ga = g + slot * kSlot;
  const unsigned sa = unsigned(__cvta_generic_to_shared(&s_mem[slot * kSlot]));
  unsigned char v[kSlot];
  memcpy(v, operand + (f * kLanes + t) * kSlot, kSlot);
  unsigned char* const o = old + (f * kLanes + t) * kSlot;
  switch (f) {
#include "cases.inc"
  }
  __syncthreads();
  if (kShared[f])
    for (unsigned i = t; i < kMem; i += kLanes) g[i] = s_mem[i];
}

static const uint32_t kEdges[3][16] = {
    {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7D01, 0x3C01, 0x1400},
    {0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0x3F81, 0x3B80},
    {0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000,
     0xFF800000, 0x7FC00000, 0x7F800001, 0x3F800001, 0x33800000}};
static const uint32_t kContended[3][4] = {{0x3E00, 0x3A00}, {0x3FC0, 0x3F40}, {0x3FC00000, 0x3F400000, 0x40400000, 0x3EC00000}};

/* forms.py value(): what memory holds first (which 0) and what a lane adds (which 1). */
static uint32_t value(unsigned f, unsigned t, unsigned c, unsigned which, unsigned fmt) {
  if (t < 8) return kEdges[fmt][(t * 5 + c * 3 + which * 7 + f) % 16];
  uint64_t h = ((((f * 32ull + t) * 8 + c) * 2 + which + 1) * 0x9E3779B97F4A7C15ull);
  h ^= h >> 29;
  return fmt != 2 ? uint32_t(h >> 48) & 0xFFFF : uint32_t(h >> 32);
}

static void put(unsigned char* p, uint32_t x, unsigned bytes) {
  for (unsigned i = 0; i < bytes; ++i) p[i] = (unsigned char)(x >> (8 * i));
}

int main(int argc, char** argv) {
  if (argc != 3 || strcmp(argv[1], "forms")) return 2;
  static unsigned char operand[kForms * kLanes * kSlot], mem[kForms * kMem], old[kForms * kOld], file_bytes[kForms * kOut];
  memset(operand, 0, sizeof operand);
  memset(mem, 0xA5, sizeof mem);
  for (unsigned f = 0; f < kForms; ++f) {
    const unsigned n = kComps[f], b = kBytes[f], fmt = kFormat[f];
    for (unsigned c = 0; c < n; ++c) {
      for (unsigned t = 0; t < 16; ++t) {
        put(mem + f * kMem + t * kSlot + c * b, value(f, t, c, 0, fmt), b);
        put(operand + (f * kLanes + t) * kSlot + c * b, value(f, t, c, 1, fmt), b);
      }
      put(mem + f * kMem + 16 * kSlot + c * b, 0, b);
      for (unsigned t = 16; t < kLanes; ++t) put(operand + (f * kLanes + t) * kSlot + c * b, kContended[fmt][c], b);
    }
  }
  unsigned char *d_operand, *d_mem, *d_old;
  if (cudaMalloc(&d_operand, sizeof operand) || cudaMalloc(&d_mem, sizeof mem) || cudaMalloc(&d_old, sizeof old) ||
      cudaMemcpy(d_operand, operand, sizeof operand, cudaMemcpyHostToDevice) || cudaMemcpy(d_mem, mem, sizeof mem, cudaMemcpyHostToDevice) ||
      cudaMemset(d_old, 0xA5, sizeof old)) return 3;
#ifdef CUDA_EMU_NVCC
  alignas(128) static unsigned char region[65536];
  emu::shared_region(region, sizeof region);
  emu::run_grid(dim3(kForms), dim3(kLanes), 0, [&] { forms(d_operand, d_mem, d_old); });
#else
  forms<<<kForms, kLanes>>>(d_operand, d_mem, d_old);
#endif
  if (cudaDeviceSynchronize() || cudaMemcpy(mem, d_mem, sizeof mem, cudaMemcpyDeviceToHost) ||
      cudaMemcpy(old, d_old, sizeof old, cudaMemcpyDeviceToHost)) return 5;
  /* The old values of lanes 16-31 depend on the order in which they meet: each component's 16 are sorted, so that a multiset is kept. */
  for (unsigned f = 0; f < kForms; ++f) {
    const unsigned n = kComps[f], b = kBytes[f];
    for (unsigned c = 0; c < n; ++c) {
      uint32_t x[16];
      for (unsigned t = 0; t < 16; ++t) {
        x[t] = 0;
        memcpy(&x[t], old + (f * kLanes + 16 + t) * kSlot + c * b, b);
      }
      for (unsigned i = 1; i < 16; ++i)
        for (unsigned j = i; j > 0 && x[j - 1] > x[j]; --j) { const uint32_t s = x[j]; x[j] = x[j - 1]; x[j - 1] = s; }
      for (unsigned t = 0; t < 16; ++t) memcpy(old + (f * kLanes + 16 + t) * kSlot + c * b, &x[t], b);
    }
    memcpy(file_bytes + f * kOut, old + f * kOld, kOld);
    memcpy(file_bytes + f * kOut + kOld, mem + f * kMem, kMem);
  }
  FILE* file = fopen(argv[2], "wb");
  return file && fwrite(file_bytes, 1, sizeof file_bytes, file) == sizeof file_bytes && !fclose(file) ? 0 : 6;
}
