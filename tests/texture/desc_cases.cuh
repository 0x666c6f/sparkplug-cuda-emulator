// desc_cases.cuh: texture objects made with the fields of cudaTextureDesc at their edges, and read. For each case: its number, its name, what cudaCreateTextureObject answers, and when it
// makes the object, the digest of the cudaTextureDesc that cudaGetTextureObjectTextureDesc gives back (its border colour only where an axis has the border) and the digest of uint4 reads at 32 places (tex1Dfetch for linear memory, tex2D for
// pitched memory and arrays, tex2DLod for mipmapped arrays, texCubemap for cubemaps; with GRADS also tex2DGrad). Texels hold NaN with a payload, signed zeros, subnormals, infinities and the
// ends of whole numbers first. The file that includes it defines cases(), which calls one() for each case. replay.cpp may define DESC_OF(t) to change a description before it is used.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#ifndef DESC_OF
#define DESC_OF(t) (t)
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

enum Resource { ARRAY, LINEAR, PITCH, MIPMAP, CUBE };
static const char* const kResources[] = {"array", "linear", "pitch", "mipmap", "cube"};
struct Kind {
  const char* name;
  cudaChannelFormatKind kind;
  int bits;
};
static const Kind kKinds[] = {{"u8", cudaChannelFormatKindUnsigned, 8},  {"s8", cudaChannelFormatKindSigned, 8},  {"u16", cudaChannelFormatKindUnsigned, 16},
                              {"s16", cudaChannelFormatKindSigned, 16}, {"u32", cudaChannelFormatKindUnsigned, 32}, {"s32", cudaChannelFormatKindSigned, 32},
                              {"f16", cudaChannelFormatKindFloat, 16},  {"f32", cudaChannelFormatKindFloat, 32}};
constexpr int kKindCount = 8, kPlaces = 32, kSide = 8, kLevels = 4;

struct Place {
  float x, y, z, level, dx[2], dy[2];
};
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
__global__ void read_all(cudaTextureObject_t t, const Place* places, uint4* out, int resource, int grads, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Place q = places[i];
  uint4 v;
  if (grads) v = tex2DGrad<uint4>(t, q.x, q.y, make_float2(q.dx[0], q.dx[1]), make_float2(q.dy[0], q.dy[1]));
  else if (resource == LINEAR) v = tex1Dfetch<uint4>(t, (int)floorf(q.x * kSide) - 2);
  else if (resource == MIPMAP) v = tex2DLod<uint4>(t, q.x, q.y, q.level);
  else if (resource == CUBE) v = texCubemap<uint4>(t, q.x * 2 - 1, q.y * 2 - 1, q.z);
  else v = tex2D<uint4>(t, q.x, q.y);
  out[i] = v;
}

static unsigned state = 1500u;
static unsigned next() { return state = state * 1664525u + 1013904223u; }
static std::vector<Place> places(bool normalized) {
  // Normalized places: from outside on one side to outside on the other, on edges and middles of texels; in texels when not normalized.
  const float at[] = {-0.3125f, -0.0625f, -0.0f, 0.0f, 0.03125f, 0.0625f, 0.125f, 0.3f, 0.5f, 0.71875f, 0.9375f, 1.0f, 1.0625f, 1.5f, NAN, INFINITY};
  const float levels[] = {-1.0f, 0.0f, 0.5f, 1.0f, 1.75f, 3.0f, 10.0f, NAN};
  const float steps[] = {0.0f, 0.0625f, 0.125f, 0.25f, 0.5f, 1.0f, -0.25f, 2.0f};
  std::vector<Place> all(kPlaces);
  for (int i = 0; i < kPlaces; i++) {
    Place& p = all[i];
    p.x = at[next() >> 8 & 15], p.y = at[next() >> 8 & 15], p.z = (next() >> 8 & 1) ? 1.0f : -0.5f, p.level = levels[next() >> 8 & 7];
    for (int a = 0; a < 2; a++) p.dx[a] = steps[next() >> 8 & 7], p.dy[a] = steps[next() >> 8 & 7];
    if (!normalized) {
      p.x *= kSide, p.y *= kSide;
      for (int a = 0; a < 2; a++) p.dx[a] *= kSide, p.dy[a] *= kSide;
    }
  }
  return all;
}
static std::vector<unsigned char> texels(const Kind& k, int channels, size_t count) {
  static const unsigned special8[] = {0x00, 0x7f, 0x80, 0xff, 0x01, 0xfe};
  static const unsigned special16[] = {0x7e01, 0xfc00, 0x8000, 0x0001, 0x7c00, 0x3c00, 0x7fff, 0xffff};
  static const unsigned special32[] = {0x7fc00001u, 0xff800000u, 0x80000000u, 0x00000001u, 0x7f800000u, 0x3f800000u, 0x7fffffffu, 0xffffffffu};
  const int size = k.bits / 8;
  std::vector<unsigned char> bytes(count * channels * size);
  for (size_t e = 0; e < count * channels; e++) {
    const unsigned v = e < 6 ? (size == 1 ? special8[e] : size == 2 ? special16[e] : special32[e]) : next();
    memcpy(&bytes[e * size], &v, size);
  }
  return bytes;
}

static Place* g_at = nullptr;
static uint4* g_out = nullptr;
static int g_number = 0;
// One case: a texture of the kind, channels and resource, described by t, made and read.
static void one(const char* name, const Kind& k, int channels, Resource resource, cudaTextureDesc t, bool grads = false) {
  t = DESC_OF(t);
  const int number = g_number++;
  state = 1500u + 7919u * (unsigned)number; // every case draws its own texels and places, whatever the others did
  if (!g_at) {
    ok(cudaMalloc((void**)&g_at, kPlaces * sizeof(Place)), "cudaMalloc");
    ok(cudaMalloc((void**)&g_out, kPlaces * sizeof(uint4)), "cudaMalloc");
  }
  const cudaChannelFormatDesc c = cudaCreateChannelDesc(k.bits, channels > 1 ? k.bits : 0, channels > 2 ? k.bits : 0, channels > 2 ? k.bits : 0, k.kind);
  const size_t texel = (size_t)channels * k.bits / 8;
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  cudaArray_t array = nullptr;
  cudaMipmappedArray_t mipmap = nullptr;
  void* memory = nullptr;
  if (resource == LINEAR || resource == PITCH) {
    const size_t pitch = 128, bytes = resource == LINEAR ? kSide * texel : pitch * kSide;
    std::vector<unsigned char> data = texels(k, channels, bytes / texel);
    ok(cudaMalloc(&memory, bytes), "cudaMalloc");
    ok(cudaMemcpy(memory, data.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    r.resType = resource == LINEAR ? cudaResourceTypeLinear : cudaResourceTypePitch2D;
    if (resource == LINEAR) r.res.linear.devPtr = memory, r.res.linear.desc = c, r.res.linear.sizeInBytes = bytes;
    else r.res.pitch2D.devPtr = memory, r.res.pitch2D.desc = c, r.res.pitch2D.width = kSide, r.res.pitch2D.height = kSide, r.res.pitch2D.pitchInBytes = pitch;
  } else {
    const int levels = resource == MIPMAP ? kLevels : 1, faces = resource == CUBE ? 6 : 0;
    if (resource == MIPMAP) ok(cudaMallocMipmappedArray(&mipmap, &c, make_cudaExtent(kSide, kSide, 0), levels, 0), "cudaMallocMipmappedArray");
    else ok(cudaMalloc3DArray(&array, &c, make_cudaExtent(kSide, kSide, faces), resource == CUBE ? cudaArrayCubemap : 0), "cudaMalloc3DArray");
    for (int l = 0; l < levels; l++) {
      const int side = std::max(1, kSide >> l), depth = std::max(1, faces);
      std::vector<unsigned char> data = texels(k, channels, (size_t)side * side * depth);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.dstArray = array;
      if (mipmap) ok(cudaGetMipmappedArrayLevel(&p.dstArray, mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(data.data(), side * texel, side, side);
      p.extent = make_cudaExtent(side, side, depth), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    if (mipmap) r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mipmap;
    else r.resType = cudaResourceTypeArray, r.res.array.array = array;
  }
  printf("%d %s/%s/%d/%s", number, name, k.name, channels, kResources[resource]);
  cudaTextureObject_t object = 0;
  const cudaError_t e = cudaCreateTextureObject(&object, &r, &t, 0);
  if (e != cudaSuccess) {
    printf(" error %d\n", (int)e); // not a sticky error
  } else {
    cudaTextureDesc back;
    memset(&back, 0xA5, sizeof back);
    ok(cudaGetTextureObjectTextureDesc(&back, object), "cudaGetTextureObjectTextureDesc");
    // A GB10 gives back a border colour that is not what was set when no axis has the border: only one that is used counts.
    if (back.addressMode[0] != cudaAddressModeBorder && back.addressMode[1] != cudaAddressModeBorder && back.addressMode[2] != cudaAddressModeBorder)
      memset(back.borderColor, 0, sizeof back.borderColor);
    const std::vector<Place> q = places(t.normalizedCoords != 0);
    ok(cudaMemcpy(g_at, q.data(), kPlaces * sizeof(Place), cudaMemcpyHostToDevice), "cudaMemcpy");
    LAUNCH(read_all, kPlaces)(object, g_at, g_out, resource, grads, kPlaces);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<uint4> got(kPlaces);
    ok(cudaMemcpy(got.data(), g_out, got.size() * sizeof(uint4), cudaMemcpyDeviceToHost), "cudaMemcpy");
    printf(" made %016llx %016llx\n", digest(&back, sizeof back), digest(got.data(), got.size() * sizeof(uint4)));
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
  }
  if (array) ok(cudaFreeArray(array), "cudaFreeArray");
  if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
  if (memory) ok(cudaFree(memory), "cudaFree");
}
static cudaTextureDesc plain(int mode = cudaAddressModeClamp) {
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (int i = 0; i < 3; i++) t.addressMode[i] = (cudaTextureAddressMode)mode;
  t.normalizedCoords = 1, t.readMode = cudaReadModeElementType;
  return t;
}
static void cases();
int capture() {
  cases();
  return 0;
}
#ifdef __CUDACC__
int main() { return capture(); }
#endif
