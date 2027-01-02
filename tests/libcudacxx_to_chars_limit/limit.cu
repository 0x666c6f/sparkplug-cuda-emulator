// SPDX-License-Identifier: Apache-2.0
// cuda::std::to_chars into a range that is exactly long enough, and into one a byte short, in a kernel: the same source for nvcc and for the emulator.
// limit IN OUT: IN has for each of 11 types the count of rows (16 bytes), then rows of the number, the base and the size. OUT: 8 bytes before the range, the range and the bytes behind it, 152 in all; the offset of ptr; ec
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/charconv>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
using U = unsigned __int128;
struct In { U value; int32_t base, size; int64_t zero; }; struct Out { char text[152]; int32_t ptr, ec; };
constexpr int limit(int size) { char t[4] = {'.', '.', '.', '.'}; const auto r = cuda::std::to_chars(t, t + size, 100); return int(r.ptr - t) * 10 + (t[3] == '.') + (r ? 100 : 0); }
static_assert(limit(3) == 131 && limit(2) == 21);
template <class T> struct Kernel { __device__ void operator()(const In* in, Out* out, uint32_t rows) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= rows) return;
  char *first = out[i].text + 8, *last = first + in[i].size;
#if defined FAULT_PAST      // writes a byte past the end
  ++last;
#elif defined FAULT_EXACT   // refuses a range that is exactly long enough
  if (last > first) --last;
#endif
  const auto r = cuda::std::to_chars(first, last, T(in[i].value), in[i].base); out[i].ptr = int(r.ptr - first); out[i].ec = int(r.ec);
} };
template <class T> bool one(cuda::stream_ref stream, FILE* from, FILE* to) {
  uint64_t n[2]; if (std::fread(n, 16, 1, from) != 1 || n[0] > 65536) return false;
  const uint32_t rows = n[0]; std::vector<In> v(rows); std::vector<Out> w(rows); In* in; Out* out;
  if (std::fread(v.data(), sizeof(In), rows, from) != rows || cudaMalloc(&in, rows * sizeof(In)) || cudaMalloc(&out, rows * sizeof(Out)) || cudaMemcpy(in, v.data(), rows * sizeof(In), cudaMemcpyHostToDevice)) return false;
  cudaMemset(out, 0xC3, rows * sizeof(Out)); cuda::launch(stream, cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims(int(rows + 255) / 256)), Kernel<T>{}, (const In*)in, out, rows); stream.sync();
  return !cudaMemcpy(w.data(), out, rows * sizeof(Out), cudaMemcpyDeviceToHost) && std::fwrite(w.data(), sizeof(Out), rows, to) == rows && !cudaFree(in) && !cudaFree(out);
}
template <class... T> bool all(cuda::stream_ref stream, FILE* from, FILE* to) { return (one<T>(stream, from, to) && ...); }
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; return !all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, __int128, char>(stream, from, to) || std::fclose(to);
}
