// SPDX-License-Identifier: Apache-2.0
// cuda::std::from_chars and written prefixes (0x, 0b, 0o, 0), in a kernel: the same source for nvcc and for the emulator.
// prefix IN OUT: IN is a list of rows (base, size, 24 bytes of text); OUT gets for each of 11 types and each row the number (16 bytes), the bytes consumed, and ec
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/charconv>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
using U = unsigned __int128; using S = __int128;
struct In { int32_t base, size; char text[24]; }; struct Out { U value; int32_t used, ec; int64_t zero; };
constexpr int hex() { const char t[] = "0x1f"; int v = 77; const auto r = cuda::std::from_chars(t, t + 4, v, 16); return v * 10 + int(r.ptr - t); }
static_assert(hex() == 1);  // the number is 0 and one byte is consumed: x is no digit
template <class T> struct Kernel { __device__ void operator()(const In* in, Out* out, uint32_t rows) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= rows) return;
  const In& a = in[i]; const char *first = a.text, *last = first + a.size; T v = T(77); int skip = 0;
#ifdef FAULT_PREFIX    // takes a prefix that fits the base, as strtol does
  if (a.size > 1 && first[0] == '0') { const char c = first[1] | 32; if ((a.base == 16 && c == 'x') || (a.base == 2 && c == 'b') || (a.base == 8 && c == 'o')) skip = 2; }
#endif
  auto r = cuda::std::from_chars(first + skip, last, v, a.base);
#ifdef FAULT_INVALID   // after no digits: behind the sign and 0, not the start and the number as it was
  if (r.ec == cuda::std::errc::invalid_argument) { v = T(0); r.ptr += a.size > 0 && *first == '-'; }
#endif
  out[i] = {U(S(v)), int(r.ptr - first), int(r.ec), 0};
} };
template <class T> bool one(cuda::stream_ref stream, const In* in, Out* out, uint32_t rows, FILE* f) {
  cudaMemset(out, 0xC3, rows * sizeof(Out)); cuda::launch(stream, cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims(int(rows + 255) / 256)), Kernel<T>{}, in, out, rows); stream.sync();
  std::vector<Out> v(rows); return !cudaMemcpy(v.data(), out, rows * sizeof(Out), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Out), rows, f) == rows;
}
template <class... T> bool all(cuda::stream_ref stream, const In* in, Out* out, uint32_t rows, FILE* f) { return (one<T>(stream, in, out, rows, f) && ...); }
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  std::vector<In> v(65536); v.resize(std::fread(v.data(), sizeof(In), v.size(), from)); const uint32_t rows = v.size();
  cuda::stream stream{cuda::devices[0]}; In* in; Out* out; if (!rows || cudaMalloc(&in, rows * sizeof(In)) || cudaMalloc(&out, rows * sizeof(Out)) || cudaMemcpy(in, v.data(), rows * sizeof(In), cudaMemcpyHostToDevice)) return 1;
  return !all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S, char>(stream, in, out, rows, to) || std::fclose(to);
}
