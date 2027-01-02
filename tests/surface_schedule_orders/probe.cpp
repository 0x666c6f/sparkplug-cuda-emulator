// SPDX-License-Identifier: Apache-2.0
// Surfaces written by many threads of many blocks and warps, then read back by another launch. Unchanged CUDA source:
// nvcc builds it for a GB10 (cudaMalloc3DArray and surface objects), the host compiler for the emulator (emu::Surface
// over host bytes). Every scenario is deterministic on hardware: each texel has one writer, or writers of one value, and
// a surface is read only by a later launch (a surface read after a write in the same launch is undefined in CUDA).
//   probe NAME      one scenario; probe all: every scenario; probe all 5: all of them 5 times, runs 2-5 compared with run 1
// The output is the bytes of every surface after the writes and of every read, in hex.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "api.h"
#include "cuda_builtins.h"
#include "surface.h"
#endif

__host__ __device__ inline uint32_t mix(uint32_t g) { return (g * 2654435761u) ^ 0x5A5A0000u ^ (g >> 3); }

__global__ void w1d(cudaSurfaceObject_t s) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  surf1Dwrite(mix(g), s, int(g * 4));
}
__global__ void r1d(cudaSurfaceObject_t s, uint32_t* out, int n) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  out[g] = surf1Dread<uint32_t>(s, int((g * 37 + 11) % n) * 4);
}
__global__ void w2d(cudaSurfaceObject_t s) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  surf2Dwrite((unsigned short)mix(uint32_t(y * 64 + x)), s, x * 2, y);
}
__global__ void r2d(cudaSurfaceObject_t s, uint32_t* out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  out[y * 64 + x] = surf2Dread<unsigned short>(s, ((x + 7) % 64) * 2, (y * 5) % 24);
}
__global__ void w3d(cudaSurfaceObject_t s) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z * blockDim.z + threadIdx.z;
  surf3Dwrite(__uint_as_float(mix(uint32_t((z * 8 + y) * 16 + x)) & 0x3FFFFFFFu), s, x * 4, y, z);
}
__global__ void r3d(cudaSurfaceObject_t s, uint32_t* out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z * blockDim.z + threadIdx.z;
  out[(z * 8 + y) * 16 + x] = __float_as_uint(surf3Dread<float>(s, (15 - x) * 4, (y + 3) % 8, (z + 5) % 8));
}
__global__ void w1dl(cudaSurfaceObject_t s) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, layer = blockIdx.z;
  surf1DLayeredwrite((unsigned long long)mix(uint32_t(layer * 128 + x)) << 32 | mix(uint32_t(x + 1000 * layer)), s, x * 8, layer);
}
__global__ void r1dl(cudaSurfaceObject_t s, unsigned long long* out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, layer = blockIdx.z;
  out[layer * 128 + x] = surf1DLayeredread<unsigned long long>(s, ((x * 3) % 128) * 8, (layer + 1) % 4);
}
__global__ void w2dl(cudaSurfaceObject_t s) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, layer = blockIdx.z;
  surf2DLayeredwrite((unsigned char)mix(uint32_t((layer * 16 + y) * 16 + x)), s, x, y, layer);
}
__global__ void r2dl(cudaSurfaceObject_t s, uint32_t* out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, layer = blockIdx.z;
  out[(layer * 16 + y) * 16 + x] = surf2DLayeredread<unsigned char>(s, y, x, 2 - layer);
}
__global__ void wcube(cudaSurfaceObject_t s) {
  const int x = threadIdx.x, y = threadIdx.y, face = blockIdx.z;
  surfCubemapwrite(mix(uint32_t((face * 8 + y) * 8 + x)), s, x * 4, y, face);
}
__global__ void rcube(cudaSurfaceObject_t s, uint32_t* out) {
  const int x = threadIdx.x, y = threadIdx.y, face = blockIdx.z;
  out[(face * 8 + y) * 8 + x] = surfCubemapread<uint32_t>(s, (7 - y) * 4, x, (face + 2) % 6);
}
__global__ void wcubel(cudaSurfaceObject_t s) {
  const int x = threadIdx.x, y = threadIdx.y, lf = blockIdx.z;
  surfCubemapLayeredwrite((unsigned short)mix(uint32_t((lf * 4 + y) * 4 + x)), s, x * 2, y, lf);
}
__global__ void rcubel(cudaSurfaceObject_t s, uint32_t* out) {
  const int x = threadIdx.x, y = threadIdx.y, lf = blockIdx.z;
  out[(lf * 4 + y) * 4 + x] = surfCubemapLayeredread<unsigned short>(s, x * 2, (y + 1) % 4, 11 - lf);
}
// Many writers of one value per texel; writers outside the row in Zero mode; readers outside it in Clamp mode.
__global__ void woverlap(cudaSurfaceObject_t s) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  surf1Dwrite(mix(g % 16) | 1u, s, int(g % 16) * 4, cudaBoundaryModeTrap);
  if (g % 5 == 0) surf1Dwrite(0xBADu, s, int(16 + g) * 4, cudaBoundaryModeZero);
}
__global__ void roverlap(cudaSurfaceObject_t s, uint32_t* out) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  out[g] = surf1Dread<uint32_t>(s, (int(g) - 100) * 4, cudaBoundaryModeClamp);
}

struct Shape { int kind, elem, w, h, d; };
const int k1D = 0x01, k2D = 0x02, k3D = 0x03, kCube = 0x0C, k1DL = 0xF1, k2DL = 0xF2, kCubeL = 0xFC;

struct Surf {
  Shape shape;
  std::vector<unsigned char> host;
  cudaSurfaceObject_t object = 0;
#ifdef __CUDACC__
  cudaArray_t array = nullptr;
#else
  emu::Surface* binding = nullptr;
#endif
  size_t bytes() const { return size_t(shape.elem) * shape.w * shape.h * shape.d; }
};

static void fail(const char* what, int code) { std::printf("error %s %d\n", what, code); std::exit(3); }

#ifdef __CUDACC__
static void check(cudaError_t e, const char* what) { if (e != cudaSuccess) fail(what, int(e)); }
static cudaMemcpy3DParms copy_of(Surf& s, bool up) {
  cudaMemcpy3DParms c{};
  const cudaPitchedPtr p = make_cudaPitchedPtr(s.host.data(), size_t(s.shape.elem) * s.shape.w, s.shape.w, s.shape.h);
  if (up) c.srcPtr = p, c.dstArray = s.array; else c.srcArray = s.array, c.dstPtr = p;
  c.extent = make_cudaExtent(s.shape.w, s.shape.h, s.shape.d);
  c.kind = up ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
  return c;
}
#endif

static void make(Surf& s, Shape shape) {
  s.shape = shape;
  s.host.assign(s.bytes(), 0xEE);
#ifdef __CUDACC__
  const int e = shape.elem;
  cudaChannelFormatDesc d = cudaCreateChannelDesc(e == 8 ? 32 : e * 8, e == 8 ? 32 : 0, 0, 0, cudaChannelFormatKindUnsigned);
  unsigned flags = cudaArraySurfaceLoadStore;
  if (shape.kind == k1DL || shape.kind == k2DL || shape.kind == kCubeL) flags |= cudaArrayLayered;
  if (shape.kind == kCube || shape.kind == kCubeL) flags |= cudaArrayCubemap;
  const bool one = shape.kind == k1D || shape.kind == k1DL;
  const bool flat = shape.kind == k1D || shape.kind == k2D;
  check(cudaMalloc3DArray(&s.array, &d, make_cudaExtent(shape.w, one ? 0 : shape.h, flat ? 0 : shape.d), flags), "array");
  cudaMemcpy3DParms c = copy_of(s, true);
  check(cudaMemcpy3D(&c), "upload");
  cudaResourceDesc r{};
  r.resType = cudaResourceTypeArray;
  r.res.array.array = s.array;
  check(cudaCreateSurfaceObject(&s.object, &r), "surface");
#else
  s.binding = new emu::Surface(shape.kind, s.host.data(), s.host.size(), shape.elem, shape.w, shape.h, shape.d);
  s.object = s.binding->object();
#endif
}

static void finish(Surf& s) {
#ifdef __CUDACC__
  cudaMemcpy3DParms c = copy_of(s, false);
  check(cudaMemcpy3D(&c), "download");
  check(cudaDestroySurfaceObject(s.object), "destroy");
  check(cudaFreeArray(s.array), "free");
#else
  delete s.binding;
#endif
}

template <class T>
struct Out {
  std::vector<T> host;
  T* device = nullptr;
  explicit Out(size_t n) : host(n, T(0)) {
#ifdef __CUDACC__
    check(cudaMalloc(&device, n * sizeof(T)), "malloc");
    check(cudaMemset(device, 0, n * sizeof(T)), "memset");
#else
    device = host.data();
#endif
  }
  void fetch() {
#ifdef __CUDACC__
    check(cudaMemcpy(host.data(), device, host.size() * sizeof(T), cudaMemcpyDeviceToHost), "fetch");
    check(cudaFree(device), "cudafree");
#endif
  }
};

#ifdef __CUDACC__
#define LAUNCH(kernel, grid, block, ...) do { kernel<<<grid, block>>>(__VA_ARGS__); check(cudaDeviceSynchronize(), #kernel); } while (0)
#else
#define LAUNCH(kernel, grid, block, ...) emu::run_grid(grid, block, 0, [&] { kernel(__VA_ARGS__); })
#endif

static std::string hex(const void* p, size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s;
  const unsigned char* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; i++) {
    if (i && i % 64 == 0) s += '\n';
    s += d[b[i] >> 4], s += d[b[i] & 15];
  }
  return s + '\n';
}

template <class T>
static std::string report(const char* name, Surf& s, Out<T>& out) {
  return std::string("scenario ") + name + "\nsurface " + std::to_string(s.bytes()) + "\n" + hex(s.host.data(), s.bytes()) +
         "reads " + std::to_string(out.host.size() * sizeof(T)) + "\n" + hex(out.host.data(), out.host.size() * sizeof(T));
}

static std::string scenario(const std::string& name) {
  Surf s;
  if (name == "surface_1d") {
    make(s, {k1D, 4, 768, 1, 1});
    Out<uint32_t> out(768);
    LAUNCH(w1d, dim3(8), dim3(96), s.object);
    LAUNCH(r1d, dim3(8), dim3(96), s.object, out.device, 768);
    finish(s), out.fetch();
    return report("surface_1d", s, out);
  }
  if (name == "surface_2d") {
    make(s, {k2D, 2, 64, 24, 1});
    Out<uint32_t> out(64 * 24);
    LAUNCH(w2d, dim3(4, 3), dim3(16, 8), s.object);
    LAUNCH(r2d, dim3(4, 3), dim3(16, 8), s.object, out.device);
    finish(s), out.fetch();
    return report("surface_2d", s, out);
  }
  if (name == "surface_3d") {
    make(s, {k3D, 4, 16, 8, 8});
    Out<uint32_t> out(16 * 8 * 8);
    LAUNCH(w3d, dim3(2, 2, 2), dim3(8, 4, 4), s.object);
    LAUNCH(r3d, dim3(2, 2, 2), dim3(8, 4, 4), s.object, out.device);
    finish(s), out.fetch();
    return report("surface_3d", s, out);
  }
  if (name == "surface_1d_layered") {
    make(s, {k1DL, 8, 128, 1, 4});
    Out<unsigned long long> out(128 * 4);
    LAUNCH(w1dl, dim3(2, 1, 4), dim3(64), s.object);
    LAUNCH(r1dl, dim3(2, 1, 4), dim3(64), s.object, out.device);
    finish(s), out.fetch();
    return report("surface_1d_layered", s, out);
  }
  if (name == "surface_2d_layered") {
    make(s, {k2DL, 1, 16, 16, 3});
    Out<uint32_t> out(16 * 16 * 3);
    LAUNCH(w2dl, dim3(2, 2, 3), dim3(8, 8), s.object);
    LAUNCH(r2dl, dim3(2, 2, 3), dim3(8, 8), s.object, out.device);
    finish(s), out.fetch();
    return report("surface_2d_layered", s, out);
  }
  if (name == "surface_cubemap") {
    make(s, {kCube, 4, 8, 8, 6});
    Out<uint32_t> out(8 * 8 * 6);
    LAUNCH(wcube, dim3(1, 1, 6), dim3(8, 8), s.object);
    LAUNCH(rcube, dim3(1, 1, 6), dim3(8, 8), s.object, out.device);
    finish(s), out.fetch();
    return report("surface_cubemap", s, out);
  }
  if (name == "surface_cubemap_layered") {
    make(s, {kCubeL, 2, 4, 4, 12});
    Out<uint32_t> out(4 * 4 * 12);
    LAUNCH(wcubel, dim3(1, 1, 12), dim3(4, 4), s.object);
    LAUNCH(rcubel, dim3(1, 1, 12), dim3(4, 4), s.object, out.device);
    finish(s), out.fetch();
    return report("surface_cubemap_layered", s, out);
  }
  if (name == "surface_overlap") {
    make(s, {k1D, 4, 16, 1, 1});
    Out<uint32_t> out(6 * 64);
    LAUNCH(woverlap, dim3(6), dim3(64), s.object);
    LAUNCH(roverlap, dim3(6), dim3(64), s.object, out.device);
    finish(s), out.fetch();
    return report("surface_overlap", s, out);
  }
  std::printf("unknown scenario %s\n", name.c_str());
  std::exit(2);
}

static const char* const kScenarios[] = {"surface_1d", "surface_2d", "surface_3d", "surface_1d_layered", "surface_2d_layered",
                                         "surface_cubemap", "surface_cubemap_layered", "surface_overlap"};

int main(int argc, char** argv) {
#ifndef __CUDACC__
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
#endif
  if (argc < 2 || argc > 3) return 2;
  const int runs = argc == 3 ? std::atoi(argv[2]) : 1;
  std::string first;
  for (int run = 0; run < runs; run++) {
    std::string text;
    if (!std::strcmp(argv[1], "all"))
      for (const char* n : kScenarios) text += scenario(n);
    else
      text = scenario(argv[1]);
    if (run == 0) first = text, std::fputs(text.c_str(), stdout);
    else std::printf("run %d %s\n", run + 1, text == first ? "identical" : "DIFFERS");
  }
  return 0;
}
