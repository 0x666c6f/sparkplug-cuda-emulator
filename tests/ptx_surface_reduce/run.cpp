// SPDX-License-Identifier: Apache-2.0
// The sured.b statements of reduce.cu (make.py) over surfaces, on a GB10 (nvcc) and on the emulator (inline_ptx.py).
//   run all        the final bytes of the surface of every form, one after the other
//   run F          the same for form F alone
//   run stop N     one statement that a GB10 does not complete (stops[] below); exit 70 for error 700, 71 for 716
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifndef __CUDACC__
#include "api.h"
#include "cuda_builtins.h"
#endif
#include "reduce.cu"

namespace {
constexpr int kLanes = 256;
struct Extent { int w, h, d; };
constexpr Extent extents[] = {{16, 1, 1}, {8, 5, 1}, {4, 3, 3}};  // 1d, 2d, 3d

struct Rng {  // splitmix64; check.py has the same one
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
};

struct Case {
  int form, lanes, bytes;
  Extent e;
  std::vector<unsigned char> data;
  std::vector<int> places;  // x in bytes, y, z for each lane
  std::vector<unsigned long long> values;
};

// Places: three of four from 12 that many lanes share, the others anywhere; with clamp and zero a quarter of them are moved
// outside on one axis, by 1 to 3 places or by 2^20. Values: one in eight is one of the specials.
Case make_case(int form) {
  const Form& f = forms[form];
  Case c{form, kLanes, f.bytes, extents[f.axes - 1], {}, {}, {}};
  Rng r{0x5eed0000ull + uint64_t(form)};
  const int dims[3] = {c.e.w, c.e.h, c.e.d};
  c.data.resize(size_t(c.e.w) * c.e.h * c.e.d * f.bytes);
  for (auto& b : c.data) b = (unsigned char)(r.next() & 0xff);
  int hot[12][3];
  for (auto& h : hot)
    for (int a = 0; a < 3; ++a) h[a] = int(r.next() % uint64_t(dims[a]));
  const unsigned long long specials[] = {0, ~0ull, 0x80000000ull, 0x7fffffffull, 0x8000000000000000ull, 0x7fffffffffffffffull, 1, 0xffffffffull};
  for (int j = 0; j < kLanes; ++j) {
    int at[3];
    if (r.next() % 4 == 0)
      for (int a = 0; a < 3; ++a) at[a] = int(r.next() % uint64_t(dims[a]));
    else
      memcpy(at, hot[r.next() % 12], sizeof at);
    if (f.mode != 0 && r.next() % 4 == 0) {
      const int axis = int(r.next() % uint64_t(f.axes)), u = int(r.next() % 8);
      at[axis] = u < 3 ? -(1 + u) : u < 6 ? dims[axis] + u - 3 : u == 6 ? -(1 << 20) : (1 << 20);
    }
    c.places.push_back(at[0] * f.bytes);
    c.places.push_back(at[1]);
    c.places.push_back(at[2]);
    unsigned long long v = r.next();
    if (r.next() % 8 == 0) v = specials[r.next() % 8];
    c.values.push_back(v);
  }
  return c;
}

#ifdef __CUDACC__
void check(cudaError_t error) {
  if (error == cudaSuccess) return;
  fprintf(stderr, "CUDA error %d: %s\n", int(error), cudaGetErrorString(error));
  exit(error == cudaErrorIllegalAddress ? 70 : error == cudaErrorMisalignedAddress ? 71 : 1);
}
#endif

// Run the kernel of the form over the case and give the bytes of the surface after it. The element is as wide as the value,
// unless element is given (a stop case).
std::vector<unsigned char> run(Case c, int element = 0) {
  const int step = element ? element : c.bytes;
  const Extent e = c.e;
  if (element) c.data.assign(size_t(e.w) * e.h * e.d * step, 0x5a);
#ifdef __CUDACC__
  auto desc = cudaCreateChannelDesc(32, step >= 8 ? 32 : 0, step == 16 ? 32 : 0, step == 16 ? 32 : 0, cudaChannelFormatKindUnsigned);
  cudaArray_t a;
  check(cudaMalloc3DArray(&a, &desc, make_cudaExtent(e.w, e.h == 1 && e.d == 1 ? 0 : e.h, e.d == 1 ? 0 : e.d), cudaArraySurfaceLoadStore));
  cudaMemcpy3DParms copy{};
  copy.srcPtr = make_cudaPitchedPtr(c.data.data(), size_t(e.w) * step, e.w, e.h);
  copy.dstArray = a;
  copy.extent = make_cudaExtent(e.w, e.h, e.d);
  copy.kind = cudaMemcpyHostToDevice;
  check(cudaMemcpy3D(&copy));
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = a;
  cudaSurfaceObject_t s;
  check(cudaCreateSurfaceObject(&s, &resource));
  int* places;
  unsigned long long* values;
  check(cudaMalloc(&places, c.places.size() * sizeof(int)));
  check(cudaMalloc(&values, c.values.size() * sizeof(unsigned long long)));
  check(cudaMemcpy(places, c.places.data(), c.places.size() * sizeof(int), cudaMemcpyHostToDevice));
  check(cudaMemcpy(values, c.values.data(), c.values.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
  kernels[c.form]<<<1, c.lanes>>>(s, places, values);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  copy = cudaMemcpy3DParms{};
  copy.srcArray = a;
  copy.dstPtr = make_cudaPitchedPtr(c.data.data(), size_t(e.w) * step, e.w, e.h);
  copy.extent = make_cudaExtent(e.w, e.h, e.d);
  copy.kind = cudaMemcpyDeviceToHost;
  check(cudaMemcpy3D(&copy));
  check(cudaDestroySurfaceObject(s));
  check(cudaFreeArray(a));
  check(cudaFree(places));
  check(cudaFree(values));
#else
  const int kinds[] = {cudaSurfaceType1D, cudaSurfaceType2D, cudaSurfaceType3D};
  emu::Surface binding(kinds[forms[c.form].axes - 1], c.data.data(), c.data.size(), step, e.w, e.h, e.d);
  const cudaSurfaceObject_t s = binding.object();
  const int* places = c.places.data();
  const unsigned long long* values = c.values.data();
  emu::run_grid(1, c.lanes, 0, [&] { kernels[c.form](s, places, values); });
#endif
  return c.data;
}

int find(const char* name) {
  for (int i = 0; i < int(sizeof forms / sizeof forms[0]); ++i)
    if (!strcmp(forms[i].name, name)) return i;
  fprintf(stderr, "no form %s\n", name);
  exit(2);
}

// One lane, one place. On a GB10 the first eight end with error 700 or 716; the last one runs there (a 32-bit part of an 8-byte
// element) and stops in the emulator, which takes only elements as wide as the value.
struct Stop { const char* form; int x, y, z, element; };
constexpr Stop stops[] = {
    {"sured.b.add.1d.u32.trap", 64, 0, 0, 0},   {"sured.b.add.1d.u32.trap", -4, 0, 0, 0}, {"sured.b.min.2d.s32.trap", 4, 5, 0, 0},
    {"sured.b.max.3d.u64.trap", 8, 1, 3, 0},    {"sured.b.add.1d.u32.zero", 2, 0, 0, 0},  {"sured.b.add.1d.u32.clamp", 2, 0, 0, 0},
    {"sured.b.or.1d.b32.trap", 6, 0, 0, 0},     {"sured.b.min.2d.u64.clamp", 4, 1, 0, 0}, {"sured.b.add.1d.u32.clamp", 12, 0, 0, 8}};
}  // namespace

int main(int argc, char** argv) {
#ifndef __CUDACC__
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
#endif
  if (argc == 3 && !strcmp(argv[1], "stop")) {
    const Stop& s = stops[atoi(argv[2])];
    Case c = make_case(find(s.form));
    c.lanes = 1;
    c.places = {s.x, s.y, s.z};
    c.values = {5};
    auto out = run(c, s.element);
    fwrite(out.data(), 1, out.size(), stdout);
    return 0;
  }
  if (argc != 2) {
    fprintf(stderr, "usage: run all | run F | run stop N\n");
    return 2;
  }
  const int count = int(sizeof forms / sizeof forms[0]);
  const bool all = !strcmp(argv[1], "all");
  for (int f = all ? 0 : atoi(argv[1]); f < (all ? count : atoi(argv[1]) + 1); ++f) {
    auto out = run(make_case(f));
    if (fwrite(out.data(), 1, out.size(), stdout) != out.size()) return 1;
  }
  return 0;
}
