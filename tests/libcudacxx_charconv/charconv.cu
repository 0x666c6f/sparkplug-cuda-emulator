// SPDX-License-Identifier: Apache-2.0
// cuda::std::to_chars and from_chars of whole numbers in a kernel: the same source for nvcc and for the emulator.
// charconv IN OUT: 2,560 inputs for each case, to_chars and then from_chars of each of 11 types
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/charconv>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
using U = unsigned __int128; using S = __int128;
struct Row { U value; int32_t base, size; char text[152]; };  // IN: the range is size bytes from text + 8. OUT: base is the offset of ptr in the range, size is ec
static_assert(sizeof(Row) == 176 && std::is_same_v<decltype(cuda::std::to_chars(nullptr, nullptr, 1)), cuda::std::to_chars_result>);
constexpr int parsed() { const char t[] = "-7fz"; int v = 1; const auto r = cuda::std::from_chars(t, t + 4, v, 16); return r.ptr == t + 3 && r ? v : 0; }
static_assert(parsed() == -127);
template <class T, bool To> struct Kernel { __device__ void operator()(const Row* in, Row* out) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const Row& a = in[i]; Row& r = out[i];
  if constexpr (To) {
    char* first = r.text + 8; const auto q = cuda::std::to_chars(first, first + a.size, T(a.value), a.base); r.base = int(q.ptr - first); r.size = int(q.ec);
#ifdef FAULT_TOUCH     // ends the text with a zero, as itoa does
    if (q) *q.ptr = 0;
#endif
  } else {
    const char* first = a.text + 8; T v = T(a.value); const auto q = cuda::std::from_chars(first, first + a.size, v, a.base); r.base = int(q.ptr - first); r.size = int(q.ec);
#ifdef FAULT_TOUCH     // sets the number after an error too, as strtol does
    if (!q) v = T(0);
#endif
    r.value = U(S(v));
  }
} };
constexpr uint32_t kThreads = 256, kBlocks = 10, kInputs = kThreads * kBlocks;
struct Run { cuda::stream_ref stream; Row *in, *out; FILE *from, *to;
  template <class K> void one(K kernel) const {
    std::vector<Row> v(kInputs); if (std::fread(v.data(), sizeof(Row), kInputs, from) != kInputs || cudaMemcpy(in, v.data(), kInputs * sizeof(Row), cudaMemcpyHostToDevice)) std::exit(1);
    cudaMemset(out, 0xC3, kInputs * sizeof(Row)); cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), kernel, (const Row*)in, out); stream.sync();
    if (cudaMemcpy(v.data(), out, kInputs * sizeof(Row), cudaMemcpyDeviceToHost) || std::fwrite(v.data(), sizeof(Row), kInputs, to) != kInputs) std::exit(1);
  }
  template <class... T> void all() const { ((one(Kernel<T, true>{}), one(Kernel<T, false>{})), ...); }
};
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; Row *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); if (!from || !to || cudaMalloc(&in, kInputs * sizeof(Row)) || cudaMalloc(&out, kInputs * sizeof(Row))) return 1;
  const Run run{stream, in, out, from, to}; run.all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S, char>();
  run.all<signed char>();  // the inputs of char again: what char gives where it is signed, as on x86-64
  return std::fclose(to);
}
