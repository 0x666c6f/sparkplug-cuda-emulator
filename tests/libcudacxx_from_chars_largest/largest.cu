// SPDX-License-Identifier: Apache-2.0
// cuda::std::from_chars at the largest number of an unsigned type, in a kernel: the same source for nvcc and for the emulator.
// largest IN OUT: IN has for each of 5 types the count of rows (16 bytes), then rows of the number before, the base, the size, the text.
// OUT: 48 bytes, the number at 16 and the bytes around it; the bytes consumed; ec
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/charconv>
#include <cuda/std/limits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
using U = unsigned __int128;
struct In { U before; int32_t base, size; char text[152]; }; struct Out { alignas(16) unsigned char cell[48]; int32_t used, ec; int64_t zero; };
static_assert(sizeof(In) == 176 && sizeof(Out) == 64);
constexpr int edge(int size) { const char t[] = "1111111121"; uint8_t v = 7; const auto r = cuda::std::from_chars(t, t + size, v, 2); return v * 1000 + int(r.ptr - t) * 10 + (r ? 1 : 0); }
static_assert(edge(8) == 255081 && edge(10) == 255081);  // the largest number, to the end of the range and to a byte that is no digit
template <class T> struct Kernel { __device__ void operator()(const In* in, Out* out, uint32_t rows) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= rows) return;
  const In& a = in[i]; T& v = *reinterpret_cast<T*>(out[i].cell + 16); v = T(a.before);
  auto r = cuda::std::from_chars(a.text, a.text + a.size, v, a.base);
#if defined FAULT_NEXT     // also takes the byte that is no digit
  if (r.ptr != a.text + a.size) ++r.ptr;
#elif defined FAULT_LIMIT  // leaves the limit of the type after an error, as strtoul does
  if (!r) v = cuda::std::numeric_limits<T>::max();
#elif defined FAULT_WIDE   // writes a byte behind the number
  reinterpret_cast<unsigned char*>(&v)[sizeof(T)] = 0;
#endif
  out[i].used = int(r.ptr - a.text); out[i].ec = int(r.ec);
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
  cuda::stream stream{cuda::devices[0]}; return !all<uint8_t, uint16_t, uint32_t, uint64_t, U>(stream, from, to) || std::fclose(to);
}
