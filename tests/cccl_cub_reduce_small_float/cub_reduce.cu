// SPDX-License-Identifier: Apache-2.0
// cub::DeviceReduce::Sum, Max and Min of __half and __nv_bfloat16 (the SIMD pairs of CUB's thread_simd.cuh), for 11 lengths from 1 to
// 65,537. The same source for nvcc and for the emulator.
// cub_reduce IN OUT: IN has 65,537 half words, then 65,537 bfloat16 words; OUT gets, for each type, length and Sum, Max, Min, one word of 8 bytes.
#include <cub/device/device_reduce.cuh>
#include <cuda/std/bit>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr int kMost = 65537;
constexpr int kLengths[] = {1, 2, 3, 4, 5, 31, 32, 33, 1023, 4099, kMost};

template <class T> bool reduce(const T* d, int n, T* out, std::vector<uint64_t>& words) {
#ifdef FAULT_SHORT  // one element fewer
  n = n > 1 ? n - 1 : n;
#endif
  size_t bytes = 0, most = 0;
  for (int op = 0; op < 3; ++op) {
    if (op == 0) cub::DeviceReduce::Sum(nullptr, bytes, d, out, n);
    if (op == 1) cub::DeviceReduce::Max(nullptr, bytes, d, out, n);
    if (op == 2) cub::DeviceReduce::Min(nullptr, bytes, d, out, n);
    most = bytes > most ? bytes : most;
  }
  void* tmp; if (cudaMalloc(&tmp, most)) return false;
  for (int op = 0; op < 3; ++op) {
    bytes = most;
    cudaError_t e = op == 0 ? cub::DeviceReduce::Sum(tmp, bytes, d, out, n) : op == 1 ? cub::DeviceReduce::Max(tmp, bytes, d, out, n) : cub::DeviceReduce::Min(tmp, bytes, d, out, n);
    T r; if (e || cudaMemcpy(&r, out, sizeof r, cudaMemcpyDeviceToHost)) return false;
    words.push_back(uint64_t(cuda::std::bit_cast<uint16_t>(r)));
  }
  return cudaFree(tmp) == cudaSuccess;
}
template <class T> bool one_type(const uint16_t* host, std::vector<uint64_t>& words) {
  T *d, *out;
  if (cudaMalloc(&d, kMost * sizeof(T)) || cudaMalloc(&out, sizeof(T)) || cudaMemcpy(d, host, kMost * sizeof(T), cudaMemcpyHostToDevice)) return false;
  for (int n : kLengths) if (!reduce(d, n, out, words)) return false;
  return cudaFree(d) == cudaSuccess && cudaFree(out) == cudaSuccess;
}
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  std::vector<uint16_t> in(2 * kMost); std::vector<uint64_t> words; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || std::fread(in.data(), 2, in.size(), from) != in.size()) return 1;
  if (!one_type<__half>(in.data(), words) || !one_type<__nv_bfloat16>(in.data() + kMost, words)) return 1;
  if (std::fwrite(words.data(), 8, words.size(), to) != words.size()) return 1;
  return std::fclose(to);
}
