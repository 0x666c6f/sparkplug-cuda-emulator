// SPDX-License-Identifier: Apache-2.0
// cuda::std::from_chars where the number does not fit, in a kernel: the same source for nvcc and for the emulator.
// overflow IN OUT: 2,560 rows for each of 10 types: the number before, the base, the size, the text. OUT: the number after, the bytes consumed, ec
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
using U = unsigned __int128; using S = __int128;
struct In { U before; int32_t base, size; char text[152]; }; struct Out { U after; int32_t used, ec; int64_t zero; };
constexpr int consumed() { const char t[] = "99999999999/9"; int v = 5; const auto r = cuda::std::from_chars(t, t + 13, v); return r.ec == cuda::std::errc::result_out_of_range && v == 5 ? int(r.ptr - t) : -1; }
static_assert(consumed() == 11);  // all digits, also those behind the one that is too many
template <class T> struct Kernel { __device__ void operator()(const In* in, Out* out) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const In& a = in[i]; const char* first = a.text; T v = T(a.before);
  auto r = cuda::std::from_chars(first, first + a.size, v, a.base);
#ifdef FAULT_STOP     // stops at the digit that is too many
  if (r.ec == cuda::std::errc::result_out_of_range) for (int n = 1; n <= a.size; ++n) { T w{}; if (cuda::std::from_chars(first, first + n, w, a.base).ec == r.ec) { r.ptr = first + n; break; } }
#endif
#ifdef FAULT_LIMIT    // leaves the limit of the type, as strtol does
  if (r.ec == cuda::std::errc::result_out_of_range) v = *first == '-' ? cuda::std::numeric_limits<T>::min() : cuda::std::numeric_limits<T>::max();
#endif
  out[i] = {U(S(v)), int(r.ptr - first), int(r.ec), 0};
} };
constexpr uint32_t kRows = 2560;
template <class T> bool one(cuda::stream_ref stream, In* in, Out* out, FILE* from, FILE* to) {
  std::vector<In> v(kRows); std::vector<Out> w(kRows); if (std::fread(v.data(), sizeof(In), kRows, from) != kRows || cudaMemcpy(in, v.data(), kRows * sizeof(In), cudaMemcpyHostToDevice)) return false;
  cudaMemset(out, 0xC3, kRows * sizeof(Out)); cuda::launch(stream, cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims(int(kRows / 256))), Kernel<T>{}, (const In*)in, out); stream.sync();
  return !cudaMemcpy(w.data(), out, kRows * sizeof(Out), cudaMemcpyDeviceToHost) && std::fwrite(w.data(), sizeof(Out), kRows, to) == kRows;
}
template <class... T> bool all(cuda::stream_ref stream, In* in, Out* out, FILE* from, FILE* to) { return (one<T>(stream, in, out, from, to) && ...); }
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; In* in; Out* out; if (cudaMalloc(&in, kRows * sizeof(In)) || cudaMalloc(&out, kRows * sizeof(Out))) return 1;
  return !all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S>(stream, in, out, from, to) || std::fclose(to);
}
