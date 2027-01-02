// read_resident.cuh: a read through the form with `bool* isResident` into each of the 29 types CUDA declares for it, on CUDA arrays (mipmapped ones for a level or derivatives) of 36 formats,
// each twice: whole numbers of 8, 16 and 32 bits, signed and unsigned, FP16 and FP32, those of 8 and 16 bits also read as normalized floats, with one, two and four channels. The first texels
// are NaN with a payload, signed zeros, subnormals, infinities and the ends of whole numbers. The first time a line has point filtering, the second linear filtering where the read gives floats;
// address mode, normalizedCoords and 96 places change from line to line, and reach outside on every side. A line for each: its number, its name, the digest of the bytes of all 29 types at all
// places, the digests of four ways to make each type from the four words of uint4 reads of the same form (the low bits, the nearest number the type has, the high bits, the next word), that of
// the uint4 reads, and how many of the 30 * 96 flags isResident gives are true, with the digest of all of them.
//
// The file that includes it defines SHAPE (PLANE, PLANE_LAYERS, VOLUME or GATHER), LEVELS (1, or more for a mipmapped array), READ(T, object, q, resident), the read of type T at the Place q,
// and NAME. replay.cpp may define MOVE(v) to move each coordinate.
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <limits>
#include <vector>

#ifndef MOVE
#define MOVE(v) (v)
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
enum Shape { PLANE, PLANE_LAYERS, VOLUME, GATHER };

// The type, its element and how many it has. Plain char is made as unsigned char, as on the AArch64 host of the GB10, so that the ways are the same on x86-64.
#define TYPES(X)                                                                                                                                                            \
  X(char, unsigned char, 1) X(signed char, signed char, 1) X(char1, signed char, 1) X(char2, signed char, 2) X(char4, signed char, 4) X(unsigned char, unsigned char, 1)  \
  X(uchar1, unsigned char, 1) X(uchar2, unsigned char, 2) X(uchar4, unsigned char, 4) X(short, short, 1) X(short1, short, 1) X(short2, short, 2) X(short4, short, 4)       \
  X(unsigned short, unsigned short, 1) X(ushort1, unsigned short, 1) X(ushort2, unsigned short, 2) X(ushort4, unsigned short, 4) X(int, int, 1) X(int1, int, 1)            \
  X(int2, int, 2) X(int4, int, 4) X(unsigned int, unsigned int, 1) X(uint1, unsigned int, 1) X(uint2, unsigned int, 2) X(uint4, unsigned int, 4) X(float, float, 1)       \
  X(float1, float, 1) X(float2, float, 2) X(float4, float, 4)
#define SIZE_OF(T, E, N) +(int)sizeof(T)
constexpr int kTypeBytes = 0 TYPES(SIZE_OF);
#undef SIZE_OF
constexpr int kLevels = LEVELS, kPlaces = 96, kFormats = 12, kLines = 2 * 3 * kFormats;
constexpr int kWidth = 8, kHeight = SHAPE == VOLUME ? 4 : 5;
constexpr int kDepth = SHAPE == VOLUME || SHAPE == PLANE_LAYERS ? 3 : 1;

struct Place {
  float x, y, z;
  int layer;
  float level, dx[3], dy[3];
};
// The derivatives of READ: as one float, a float2 or a float4.
__device__ inline float2 two(const float* d) { return make_float2(d[0], d[1]); }
__device__ inline float4 four(const float* d) { return make_float4(d[0], d[1], d[2], 0.0f); }

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned long long digest(const void* bytes, size_t n) {
  unsigned long long h = 0xcbf29ce484222325ull; // FNV-1a
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)bytes)[i]) * 0x100000001b3ull;
  return h;
}

template <class T>
__device__ int put(unsigned char* to, int at, T v) {
  memcpy(to + at, &v, sizeof v);
  return at + (int)sizeof v;
}
__global__ void read_types(cudaTextureObject_t t, const Place* places, unsigned char* out, unsigned char* flags, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Place q = places[i];
  unsigned char* const to = out + (size_t)i * kTypeBytes;
  int at = 0, k = 0;
  bool resident;
#define ONE(T, E, N) resident = false, at = put(to, at, READ(T, t, q, &resident)), flags[i * 30 + k++] = resident;
  TYPES(ONE)
#undef ONE
}
__global__ void read_words(cudaTextureObject_t t, const Place* places, uint4* out, unsigned char* flags, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Place q = places[i];
  bool resident = false;
  out[i] = READ(uint4, t, q, &resident);
  flags[i * 30 + 29] = resident;
}

enum Way { LOW, NEAREST, HIGH, NEXT, WAYS };
template <class E, int N>
static int made(unsigned char* to, int at, const unsigned* words, Way way) {
  for (int i = 0; i < N; i++) {
    unsigned w = words[way == NEXT ? (i + 1) % 4 : i];
    if (sizeof(E) < 4 && way == HIGH) w >>= 32 - 8 * sizeof(E);
    if (sizeof(E) < 4 && way == NEAREST)
      w = std::numeric_limits<E>::is_signed ? (unsigned)std::min(std::max((int)w, (int)std::numeric_limits<E>::min()), (int)std::numeric_limits<E>::max())
                                            : std::min(w, (unsigned)std::numeric_limits<E>::max());
    memcpy(to + at, &w, sizeof(E)); // the low bytes: little-endian
    at += (int)sizeof(E);
  }
  return at;
}

struct Format {
  const char* name;
  cudaChannelFormatKind kind;
  int bits;
  cudaTextureReadMode mode;
};
static const Format kAll[kFormats] = {
    {"u8", cudaChannelFormatKindUnsigned, 8, cudaReadModeElementType},      {"s8", cudaChannelFormatKindSigned, 8, cudaReadModeElementType},
    {"u16", cudaChannelFormatKindUnsigned, 16, cudaReadModeElementType},    {"s16", cudaChannelFormatKindSigned, 16, cudaReadModeElementType},
    {"u32", cudaChannelFormatKindUnsigned, 32, cudaReadModeElementType},    {"s32", cudaChannelFormatKindSigned, 32, cudaReadModeElementType},
    {"f16", cudaChannelFormatKindFloat, 16, cudaReadModeElementType},       {"f32", cudaChannelFormatKindFloat, 32, cudaReadModeElementType},
    {"unorm8", cudaChannelFormatKindUnsigned, 8, cudaReadModeNormalizedFloat}, {"snorm8", cudaChannelFormatKindSigned, 8, cudaReadModeNormalizedFloat},
    {"unorm16", cudaChannelFormatKindUnsigned, 16, cudaReadModeNormalizedFloat}, {"snorm16", cudaChannelFormatKindSigned, 16, cudaReadModeNormalizedFloat},
};
static const unsigned kSpecial8[] = {0x00, 0x7f, 0x80, 0xff, 0x01, 0xfe, 0x81, 0x40};
static const unsigned kSpecial16[] = {0x0000, 0x7fff, 0x8000, 0xffff, 0x7e01, 0xfc00, 0x8001, 0x0001, 0x7c00, 0x3c00, 0xfdff, 0x03ff};
static const unsigned kSpecial32[] = {0x00000000u, 0x7fffffffu, 0x80000000u, 0xffffffffu, 0x7fc00001u, 0xff800000u, 0x00000001u, 0x7f800000u,
                                      0x80000001u, 0x3f800000u, 0xffbfffffu, 0x007fffffu, 0x7f7fffffu, 0x00800000u};

static unsigned state = 1300u;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
// A coordinate in texels of a side: on the edges and the middles of texels, between them, and outside on both sides. Every one is exact in FP32.
static float coordinate(int side) {
  const float at[] = {-1.25f, -0.5f, -0.0f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.375f, 0.5f * side, side - 0.5f, side - 0.25f, (float)side, side + 0.75f, 2.0f * side + 0.25f};
  return draw(48) == 0 ? (draw(2) ? NAN : -INFINITY) : at[draw(16)];
}
static std::vector<Place> places(bool normalized) {
  std::vector<Place> all(kPlaces);
  const int layers[] = {0, 1, 2, -1, 3, 1000};
  for (Place& p : all) {
    p.x = coordinate(kWidth), p.y = coordinate(kHeight), p.z = coordinate(kDepth);
    if (normalized) p.x /= kWidth, p.y /= kHeight, p.z /= kDepth; // both sides divide in FP32
    p.x = MOVE(p.x);
    p.layer = SHAPE == GATHER ? (int)draw(4) : layers[draw(6)];
    const float levels[] = {-1.0f, 0.0f, 0.0f, 0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 2.75f, 3.0f, 10.0f, NAN};
    p.level = levels[draw(12)];
    const float steps[] = {0.0f, 0.5f, 1.0f, 1.0f, 2.0f, 3.0f, 4.0f, -2.0f, 6.5f, 16.0f}; // in texels of the first level
    const int sides[3] = {kWidth, kHeight, kDepth};
    for (int a = 0; a < 3; a++) {
      p.dx[a] = steps[draw(10)], p.dy[a] = steps[draw(10)];
      if (normalized) p.dx[a] /= sides[a], p.dy[a] /= sides[a];
    }
  }
  return all;
}

int capture(int only) {
  Place* at = nullptr;
  unsigned char* types = nullptr;
  uint4* words = nullptr;
  unsigned char* flags_of = nullptr;
  ok(cudaMalloc((void**)&flags_of, kPlaces * 30), "cudaMalloc");
  ok(cudaMalloc((void**)&at, kPlaces * sizeof(Place)), "cudaMalloc");
  ok(cudaMalloc((void**)&types, (size_t)kPlaces * kTypeBytes), "cudaMalloc");
  ok(cudaMalloc((void**)&words, kPlaces * sizeof(uint4)), "cudaMalloc");
  const char* const modes[] = {"wrap", "clamp", "mirror", "border"};
  for (int line = 0; line < kLines; line++) {
    const Format& f = kAll[line % kFormats];
    const int channels = (line / kFormats) % 3 == 0 ? 1 : (line / kFormats) % 3 == 1 ? 2 : 4, size = f.bits / 8, second = line >= kLines / 2;
    const bool floats = f.kind == cudaChannelFormatKindFloat || f.mode == cudaReadModeNormalizedFloat, linear = second && floats && SHAPE != GATHER;
    const int mode = (line + second) % 4;
    const bool normalized = mode == 0 || mode == 2 || line % 3 == 0; // wrap and mirror only with normalized coordinates
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(f.bits, channels > 1 ? f.bits : 0, channels > 2 ? f.bits : 0, channels > 2 ? f.bits : 0, f.kind);
    const unsigned flags = SHAPE == GATHER ? cudaArrayTextureGather : SHAPE == PLANE_LAYERS ? cudaArrayLayered : 0;
    const bool deep = SHAPE == VOLUME || SHAPE == PLANE_LAYERS; // an array with a depth
    cudaArray_t array = nullptr;
    cudaMipmappedArray_t mipmap = nullptr;
    if (kLevels > 1) ok(cudaMallocMipmappedArray(&mipmap, &c, make_cudaExtent(kWidth, kHeight, deep ? kDepth : 0), kLevels, flags), "cudaMallocMipmappedArray");
    else ok(cudaMalloc3DArray(&array, &c, make_cudaExtent(kWidth, kHeight, deep ? kDepth : 0), flags), "cudaMalloc3DArray");
    const unsigned* const special = size == 1 ? kSpecial8 : size == 2 ? kSpecial16 : kSpecial32;
    const size_t specials = size == 1 ? 8 : size == 2 ? 12 : 14;
    for (int l = 0; l < kLevels; l++) {
      const int w = std::max(1, kWidth >> l), h = std::max(1, kHeight >> l), d = SHAPE == VOLUME ? std::max(1, kDepth >> l) : kDepth;
      const size_t elements = (size_t)w * h * d * channels;
      std::vector<unsigned char> bytes(elements * size);
      for (size_t e = 0; e < elements; e++) {
        state = state * 1664525u + 1013904223u;
        const unsigned v = e < specials ? special[(e + l) % specials] : state;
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
    for (int i = 0; i < 3; i++) t.addressMode[i] = (cudaTextureAddressMode)((mode + i) % 4 == 0 || (mode + i) % 4 == 2 ? (normalized ? (mode + i) % 4 : 1) : (mode + i) % 4);
    const float border[] = {0.5f, -0.0f, 1.0f, -2.0f};
    for (int i = 0; i < 4; i++) t.borderColor[i] = border[i];
    t.filterMode = t.mipmapFilterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint, t.readMode = f.mode, t.normalizedCoords = normalized;
    t.maxMipmapLevelClamp = (float)(kLevels - 1);
    cudaTextureObject_t object = 0;
    ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
    const std::vector<Place> q = places(normalized);
    ok(cudaMemcpy(at, q.data(), kPlaces * sizeof(Place), cudaMemcpyHostToDevice), "cudaMemcpy");
    ok(cudaMemset(flags_of, 0xEE, kPlaces * 30), "cudaMemset");
    LAUNCH(read_types, kPlaces)(object, at, types, flags_of, kPlaces);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    LAUNCH(read_words, kPlaces)(object, at, words, flags_of, kPlaces);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<unsigned char> got((size_t)kPlaces * kTypeBytes);
    std::vector<uint4> four(kPlaces);
    ok(cudaMemcpy(got.data(), types, got.size(), cudaMemcpyDeviceToHost), "cudaMemcpy");
    ok(cudaMemcpy(four.data(), words, four.size() * sizeof(uint4), cudaMemcpyDeviceToHost), "cudaMemcpy");
    printf("%d %s/%s/%d/%s-%s-%s/%s/%s %016llx", line, NAME, f.name, channels, modes[t.addressMode[0]], modes[t.addressMode[1]], modes[t.addressMode[2]], linear ? "linear" : "point",
           normalized ? "normalized" : "texels", digest(got.data(), got.size()));
    for (int way = 0; way < WAYS; way++) {
      std::vector<unsigned char> other(got.size());
      for (int i = 0; i < kPlaces; i++) {
        const unsigned w[4] = {four[i].x, four[i].y, four[i].z, four[i].w};
        int k = 0;
#define ONE(T, E, N) k = made<E, N>(&other[(size_t)i * kTypeBytes], k, w, (Way)way);
        TYPES(ONE)
#undef ONE
      }
      printf(" %016llx", digest(other.data(), other.size()));
    }
    std::vector<unsigned char> flags_got(kPlaces * 30);
    ok(cudaMemcpy(flags_got.data(), flags_of, flags_got.size(), cudaMemcpyDeviceToHost), "cudaMemcpy");
    printf(" %016llx %d %016llx\n", digest(four.data(), four.size() * sizeof(uint4)), (int)std::count(flags_got.begin(), flags_got.end(), 1), digest(flags_got.data(), flags_got.size()));
    if (line == only)
      for (int i = 0; i < kPlaces; i++) {
        printf("%a %a %a %d %a", q[i].x, q[i].y, q[i].z, q[i].layer, q[i].level);
        for (int b = 0; b < kTypeBytes; b++) printf(" %02x", got[(size_t)i * kTypeBytes + b]);
        printf("\n");
      }
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
  }
  ok(cudaFree(at), "cudaFree");
  ok(cudaFree(types), "cudaFree");
  ok(cudaFree(words), "cudaFree");
  ok(cudaFree(flags_of), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main(int argc, char** argv) { return capture(argc > 1 ? atoi(argv[1]) : -1); }
#endif
