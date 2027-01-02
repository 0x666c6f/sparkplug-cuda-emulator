// read_modes.cuh: one texture read on FP16 and sRGB texels in every address mode, with point and linear filtering, with and without normalized coordinates. 96 textures: FP16 and sRGB bytes,
// each with one, two and four channels, times wrap, clamp, mirror and border (the same on every axis), times point and linear, times normalizedCoords 0 and 1. The texels are NaN with a payload,
// signed zeros, subnormals and infinities first, and drawn after; the border colour has a value that FP16 and 8 bits do not hold. 96 places reach outside on every side, with NaN and infinity.
// A line for each texture: its number, its name, and the digest of the float4 reads at all places, or the error of cudaCreateTextureObject.
//
// The file that includes it defines SHAPE (one of the shapes below), LEVELS (1 for a CUDA array, more for a mipmapped one), READ(object, q), the float4 read at the Place q, and NAME, the name
// of the read. replay.cpp may define MOVE(v) to move each coordinate and MODE_OF(m) to take another address mode.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#ifndef MOVE
#define MOVE(v) (v)
#endif
#ifndef MODE_OF
#define MODE_OF(m) (m)
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
enum Shape { LINE, PLANE, LINE_LAYERS, PLANE_LAYERS, VOLUME, GATHER };

constexpr int kPlaces = 96, kFormats = 6, kLines = kFormats * 4 * 2 * 2;
constexpr int kWidth = 8, kHeight = SHAPE == LINE || SHAPE == LINE_LAYERS ? 1 : SHAPE == VOLUME ? 4 : 5;
constexpr int kDepth = SHAPE == VOLUME ? 3 : SHAPE == LINE_LAYERS || SHAPE == PLANE_LAYERS ? 3 : 1;

struct Place {
  float x, y, z;
  int layer; // the layer, or the component of tex2Dgather
  float level, dx[3], dy[3];
};
__device__ inline float2 two(const float* d) { return make_float2(d[0], d[1]); }

static unsigned long long digest(const void* bytes, size_t n) {
  unsigned long long h = 0xcbf29ce484222325ull; // FNV-1a
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)bytes)[i]) * 0x100000001b3ull;
  return h;
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
__global__ void read_all(cudaTextureObject_t t, const Place* places, float4* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Place q = places[i];
  out[i] = READ(t, q);
}

static unsigned state = 1400u;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
static float coordinate(int side) { // on the edges and the middles of texels, between them, and outside on both sides; all exact in FP32
  const float at[] = {-1.25f, -0.5f, -0.0f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.375f, 0.5f * side, side - 0.5f, side - 0.25f, (float)side, side + 0.75f, 2.0f * side + 0.25f};
  return draw(48) == 0 ? (draw(2) ? NAN : -INFINITY) : at[draw(16)];
}
static std::vector<Place> places(bool normalized) {
  std::vector<Place> all(kPlaces);
  const int layers[] = {0, 1, 2, -1, 3, 1000};
  const float levels[] = {-1.0f, 0.0f, 0.0f, 0.5f, 1.0f, 1.5f, 2.75f, 10.0f, NAN};
  const float steps[] = {0.0f, 0.5f, 1.0f, 2.0f, 3.0f, -2.0f, 6.5f, 16.0f}; // in texels of the first level
  const int sides[3] = {kWidth, kHeight, kDepth};
  for (Place& p : all) {
    p.x = coordinate(kWidth), p.y = coordinate(kHeight), p.z = coordinate(kDepth);
    if (normalized) p.x /= kWidth, p.y /= kHeight, p.z /= kDepth; // both sides divide in FP32
    p.x = MOVE(p.x);
    p.layer = SHAPE == GATHER ? (int)draw(4) : layers[draw(6)];
    p.level = levels[draw(9)];
    for (int a = 0; a < 3; a++) {
      p.dx[a] = steps[draw(8)], p.dy[a] = steps[draw(8)];
      if (normalized) p.dx[a] /= sides[a], p.dy[a] /= sides[a];
    }
  }
  return all;
}
static const unsigned kHalf[] = {0x7e01, 0xfc00, 0x8000, 0x0001, 0x7c00, 0x3c00, 0xfdff, 0x03ff, 0x0000, 0x7bff, 0xbc00, 0x8001};
static const unsigned kBytes[] = {0x00, 0xff, 0x80, 0x7f, 0x01, 0xfe, 0x40, 0xc0};

int capture() {
  Place* at = nullptr;
  float4* out = nullptr;
  ok(cudaMalloc((void**)&at, kPlaces * sizeof(Place)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kPlaces * sizeof(float4)), "cudaMalloc");
  const char* const modes[] = {"wrap", "clamp", "mirror", "border"};
  for (int line = 0; line < kLines; line++) {
    const int format = line % kFormats, mode = line / kFormats % 4, linear = line / (kFormats * 4) % 2, normalized = line / (kFormats * 8);
    const bool half = format < 3;
    const int channels = format % 3 == 0 ? 1 : format % 3 == 1 ? 2 : 4, size = half ? 2 : 1;
    const cudaChannelFormatKind kind = half ? cudaChannelFormatKindFloat : cudaChannelFormatKindUnsigned;
    const int bits = 8 * size;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(bits, channels > 1 ? bits : 0, channels > 2 ? bits : 0, channels > 2 ? bits : 0, kind);
    const unsigned flags = SHAPE == GATHER ? cudaArrayTextureGather : SHAPE == LINE_LAYERS || SHAPE == PLANE_LAYERS ? cudaArrayLayered : 0;
    const bool flat = SHAPE == LINE || SHAPE == LINE_LAYERS, deep = SHAPE == VOLUME || SHAPE == LINE_LAYERS || SHAPE == PLANE_LAYERS;
    const cudaExtent extent = make_cudaExtent(kWidth, flat ? 0 : kHeight, deep ? kDepth : 0);
    cudaArray_t array = nullptr;
    cudaMipmappedArray_t mipmap = nullptr;
    if (LEVELS > 1) ok(cudaMallocMipmappedArray(&mipmap, &c, extent, LEVELS, flags), "cudaMallocMipmappedArray");
    else ok(cudaMalloc3DArray(&array, &c, extent, flags), "cudaMalloc3DArray");
    for (int l = 0; l < LEVELS; l++) {
      const int w = std::max(1, kWidth >> l), h = std::max(1, kHeight >> l), d = SHAPE == VOLUME ? std::max(1, kDepth >> l) : kDepth;
      const size_t elements = (size_t)w * h * d * channels;
      std::vector<unsigned char> bytes(elements * size);
      for (size_t e = 0; e < elements; e++) {
        state = state * 1664525u + 1013904223u;
        const unsigned v = e < 12 ? (half ? kHalf[(e + l) % 12] : kBytes[(e + l) % 8]) : state >> 7;
        memcpy(&bytes[e * size], &v, size);
      }
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.dstArray = array;
      if (mipmap) ok(cudaGetMipmappedArrayLevel(&p.dstArray, mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(bytes.data(), (size_t)w * channels * size, w, h);
      p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    if (mipmap) r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mipmap;
    else r.resType = cudaResourceTypeArray, r.res.array.array = array;
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    for (int i = 0; i < 3; i++) t.addressMode[i] = (cudaTextureAddressMode)MODE_OF(mode);
    const float border[] = {0.3f, -0.0f, 1.0f, -2.0f}; // 0.3 is held by neither FP16 nor 8 bits
    for (int i = 0; i < 4; i++) t.borderColor[i] = border[i];
    t.filterMode = t.mipmapFilterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint;
    t.readMode = half ? cudaReadModeElementType : cudaReadModeNormalizedFloat, t.sRGB = !half, t.normalizedCoords = normalized;
    t.maxMipmapLevelClamp = (float)(LEVELS - 1);
    printf("%d %s/%s/%d/%s/%s/%s", line, NAME, half ? "f16" : "srgb8", channels, modes[mode], linear ? "linear" : "point", normalized ? "normalized" : "texels");
    cudaTextureObject_t object = 0;
    const cudaError_t made = cudaCreateTextureObject(&object, &r, &t, 0);
    if (made != cudaSuccess) {
      printf(" error %d\n", (int)made); // not a sticky error
    } else {
      const std::vector<Place> q = places(normalized);
      ok(cudaMemcpy(at, q.data(), kPlaces * sizeof(Place), cudaMemcpyHostToDevice), "cudaMemcpy");
      LAUNCH(read_all, kPlaces)(object, at, out, kPlaces);
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      std::vector<float4> got(kPlaces);
      ok(cudaMemcpy(got.data(), out, got.size() * sizeof(float4), cudaMemcpyDeviceToHost), "cudaMemcpy");
      printf(" %016llx\n", digest(got.data(), got.size() * sizeof(float4)));
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    }
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
    if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(at), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main() { return capture(); }
#endif
