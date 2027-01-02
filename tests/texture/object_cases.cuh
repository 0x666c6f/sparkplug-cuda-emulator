// object_cases.cuh: texture objects at the edges of what CUDA takes: channel format kinds, arguments of cudaCreateTextureObject, destroy and give-back.
// A line has its number, its name and what the calls answer; where a texture is made, the digest of uint4 reads at 80 places and the four words of two of them.
// Texels are bytes (i * 37 + 11) mod 256 of a buffer of the device, with the ends of 8 and 16 bits first. The file that includes it defines cases().
#include <cuda_runtime.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<1, n>>>
#endif
#ifndef PLACE_OF
#define PLACE_OF(i) (i) // replay.cpp may move the places
#endif
#ifndef CODE
#define CODE(e) (e) // replay.cpp may answer another error
#endif
#ifndef KIND_OF
#define KIND_OF(k) (k) // replay.cpp may ask for another kind
#endif
#ifndef GIVE_BACK
#define GIVE_BACK(back, given) // replay.cpp may give back what it was given
#endif

constexpr int kW = 16, kH = 4, kPlaces = 80;
enum Shape { FETCH, PLANE, PLANE_NORMALIZED, LAYER, LEVEL };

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
__global__ void read_all(cudaTextureObject_t t, uint4* out, int shape) {
  const int i = threadIdx.x;
  if (i >= kPlaces) return;
  const int at = PLACE_OF(i);
  // the middles of all 64 texels of a plane, then 16 places across row 1 from -0.5 by 0.3125 texels
  const float x = at < 64 ? (at % 16) + 0.5f : (at - 64) * 0.3125f - 0.5f, y = at < 64 ? (at / 16) + 0.5f : 1.25f;
  uint4 v;
  switch (shape) {
    case FETCH: v = tex1Dfetch<uint4>(t, at - 4); break;
    case PLANE: v = tex2D<uint4>(t, x, y); break;
    case PLANE_NORMALIZED: v = tex2D<uint4>(t, x / kW, y / kH); break;
    case LAYER: v = tex2DLayered<uint4>(t, x, y, 1); break;
    default: v = tex2DLod<uint4>(t, x / kW, y / kH, 1.0f);
  }
  out[i] = v;
}

static unsigned char* g_mem = nullptr; // 1 MiB of the device: the texels from 0, nothing from 512 KiB
static uint4* g_out = nullptr;
static unsigned char g_texels[4096];
static int g_line = 0;

static void say(const char* format, ...) {
  printf("%d ", g_line++);
  va_list a;
  va_start(a, format);
  vprintf(format, a);
  va_end(a);
}
static void setup() {
  ok(cudaMalloc(&g_mem, 1 << 20), "cudaMalloc");
  ok(cudaMalloc(&g_out, kPlaces * sizeof(uint4)), "cudaMalloc");
  for (int i = 0; i < 4096; i++) g_texels[i] = (unsigned char)(i * 37 + 11);
  const unsigned short ends[] = {0x0000, 0x8000, 0x8001, 0x7fff, 0xffff, 0x0001, 0x7f80, 0x80ff};
  memcpy(g_texels, ends, sizeof ends);
  const unsigned char bytes[] = {0x80, 0x81, 0x7f, 0xff, 0x00, 0x01, 0xfe, 0x02, 0x03, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0xc0};
  memcpy(g_texels + 16, bytes, sizeof bytes);
  ok(cudaMemset(g_mem, 0, 1 << 20), "cudaMemset");
  ok(cudaMemcpy(g_mem, g_texels, sizeof g_texels, cudaMemcpyHostToDevice), "cudaMemcpy");
}
// the reads of a texture, after what the line has said
static void reads(cudaTextureObject_t t, Shape shape) {
  LAUNCH(read_all, kPlaces)(t, g_out, (int)shape);
  ok(cudaDeviceSynchronize(), "read_all");
  uint4 v[kPlaces];
  ok(cudaMemcpy(v, g_out, sizeof v, cudaMemcpyDeviceToHost), "cudaMemcpy");
  printf(" read %016llx %08x %08x %08x %08x %08x %08x %08x %08x", digest(v, sizeof v), v[4].x, v[4].y, v[4].z, v[4].w, v[69].x, v[69].y, v[69].z, v[69].w);
}
static cudaTextureDesc texture_desc(int mode) { // mode: bit 0 linear filtering, bit 1 normalized float
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  t.filterMode = mode & 1 ? cudaFilterModeLinear : cudaFilterModePoint;
  t.readMode = mode & 2 ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
  return t;
}
static cudaResourceDesc linear_desc(cudaChannelFormatDesc c, size_t size = 256) {
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = g_mem, r.res.linear.desc = c, r.res.linear.sizeInBytes = size;
  return r;
}
static cudaResourceDesc pitch_desc(cudaChannelFormatDesc c) {
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = g_mem, r.res.pitch2D.desc = c;
  r.res.pitch2D.width = kW, r.res.pitch2D.height = kH, r.res.pitch2D.pitchInBytes = 256;
  return r;
}
static cudaResourceDesc array_desc(cudaArray_t a) {
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  return r;
}
static cudaResourceDesc mipmap_desc(cudaMipmappedArray_t m) {
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = m;
  return r;
}
static size_t texel_bytes(const cudaChannelFormatDesc& c) {
  const int bits = c.x + c.y + c.z + c.w;
  return bits >= 8 ? size_t(bits / 8) : 1;
}
// the texels, a row of 256 bytes each, into an array of up to 8 layers (each layer the same) and what that answers
static cudaError_t fill(cudaArray_t a, const cudaChannelFormatDesc& c, int layers) {
  cudaMemcpy3DParms p;
  memset(&p, 0, sizeof p);
  static unsigned char rows[256 * kH * 8];
  for (int l = 0; l < layers; l++) memcpy(rows + 256 * kH * l, g_texels, 256 * kH);
  p.srcPtr = make_cudaPitchedPtr(rows, 256, kW * texel_bytes(c), kH);
  p.dstArray = a;
  p.extent = make_cudaExtent(kW, kH, layers);
  p.kind = cudaMemcpyHostToDevice;
  return cudaMemcpy3D(&p);
}
// make a texture, say what it answers, read it when it is made, and destroy it
static void made(const cudaResourceDesc& r, const cudaTextureDesc& t, Shape shape, const cudaResourceViewDesc* view = nullptr) {
  cudaTextureObject_t o = 0;
  const cudaError_t e = cudaCreateTextureObject(&o, &r, &t, view);
  printf(" create %d", (int)CODE(e));
  if (e == cudaSuccess) {
    cudaTextureDesc back;
    ok(cudaGetTextureObjectTextureDesc(&back, o), "cudaGetTextureObjectTextureDesc");
    printf(" readMode %d", (int)back.readMode);
    reads(o, shape);
    ok(cudaDestroyTextureObject(o), "cudaDestroyTextureObject");
  }
  printf("\n");
}
static void hex(const void* bytes, size_t n) {
  for (size_t i = 0; i < n; i++) printf("%02x", ((const unsigned char*)bytes)[i]);
}

/* ---- channel format kinds ---------------------------------------------------------------------------------- */
// The channels CUDA's channel_descriptor.h gives each kind, and others: each kind with each, over linear memory, pitched memory, a plane, layers of
// planes and levels. Modes 0 to 3: point or linear filtering, elements or normalized floats; on a plane also 4, linear filtering of normalized
// floats at normalized coordinates with wrap, and 5, a border of 0.25, -0.5, 2 and NaN.
static void the_desc(int kind, int d[4]) {
  static const int k[][4] = {{8, 0, 0, 0}, {8, 8, 0, 0}, {8, 8, 8, 8}, {16, 0, 0, 0}, {16, 16, 0, 0}, {16, 16, 16, 16}};
  d[0] = d[1] = d[2] = d[3] = 0;
  if (kind >= 5 && kind <= 16) memcpy(d, k[(kind - 5) % 6], sizeof k[0]);
  const int bc[][4] = {{8, 8, 8, 8}, {8, 8, 8, 8}, {8, 8, 8, 8}, {8, 8, 8, 8}, {8, 8, 8, 8}, {8, 8, 8, 8}, {8, 0, 0, 0}, {8, 0, 0, 0}, {8, 8, 0, 0}, {8, 8, 0, 0},
                       {16, 16, 16, 0}, {16, 16, 16, 0}, {8, 8, 8, 8}, {8, 8, 8, 8}};
  if (kind >= 17 && kind <= 30) memcpy(d, bc[kind - 17], sizeof bc[0]);
  if (kind == 31) d[0] = d[1] = d[2] = 10, d[3] = 2;
  if (kind == 4) d[0] = d[1] = d[2] = 8;
  if (kind == 32 || kind == 33) d[0] = d[1] = d[2] = d[3] = 8;
  if (kind >= 34 && kind <= 45) d[0] = d[1] = d[2] = kind % 2 ? 16 : 8;
}
static void kind_cases(const int* kinds, int n) {
  static const int others[][4] = {{8, 0, 0, 0}, {8, 8, 8, 8}, {16, 16, 0, 0}, {16, 16, 16, 0}, {32, 0, 0, 0}, {10, 10, 10, 2}};
  for (int i = 0; i < n; i++) {
    const int kind = kinds[i];
    int descs[7][4], count = 1;
    the_desc(kind, descs[0]);
    for (const auto& o : others)
      if (memcmp(o, descs[0], sizeof o)) memcpy(descs[count++], o, sizeof o);
    for (int d = 0; d < count; d++) {
      const int* b = descs[d];
      const cudaChannelFormatDesc c = cudaCreateChannelDesc(b[0], b[1], b[2], b[3], (cudaChannelFormatKind)KIND_OF(kind));
      char name[64];
      snprintf(name, sizeof name, "kind%d/%d,%d,%d,%d%s", kind, b[0], b[1], b[2], b[3], d ? "" : "/its-own");
      for (int mode = 0; mode < 4; mode++) say("%s linear mode%d", name, mode), made(linear_desc(c), texture_desc(mode), FETCH);
      for (int mode = 0; mode < 4; mode++) say("%s pitch mode%d", name, mode), made(pitch_desc(c), texture_desc(mode), PLANE);
      // Arrays of compressed blocks are made and read on a GB10, and the emulator stops at them (EMU-TEXTURE-BLOCK-COMPRESSED-01): not here.
      const int asked = KIND_OF(kind);
      int own[4];
      the_desc(asked, own);
      if (asked >= cudaChannelFormatKindUnsignedBlockCompressed1 && asked <= cudaChannelFormatKindUnsignedBlockCompressed7SRGB && !memcmp(own, b, sizeof own)) continue;
      cudaArray_t a = nullptr;
      cudaError_t e = cudaMallocArray(&a, &c, kW, kH);
      say("%s plane cudaMallocArray %d", name, (int)CODE(e));
      if (e == cudaSuccess) {
        cudaChannelFormatDesc back;
        cudaExtent extent;
        unsigned flags;
        printf(" fill %d", (int)fill(a, c, 1));
        ok(cudaArrayGetInfo(&back, &extent, &flags, a), "cudaArrayGetInfo");
        printf(" desc %d,%d,%d,%d,%d\n", back.x, back.y, back.z, back.w, (int)back.f);
        for (int mode = 0; mode < 6; mode++) {
          cudaTextureDesc t = texture_desc(mode & 3);
          Shape shape = PLANE;
          if (mode == 4) t = texture_desc(3), t.normalizedCoords = 1, t.addressMode[0] = t.addressMode[1] = cudaAddressModeWrap, shape = PLANE_NORMALIZED;
          if (mode == 5) {
            t = texture_desc(2), t.addressMode[0] = t.addressMode[1] = cudaAddressModeBorder;
            const unsigned nan = 0x7fc00001u;
            t.borderColor[0] = 0.25f, t.borderColor[1] = -0.5f, t.borderColor[2] = 2.0f, memcpy(&t.borderColor[3], &nan, 4);
          }
          say("%s plane mode%d", name, mode), made(array_desc(a), t, shape);
        }
        ok(cudaFreeArray(a), "cudaFreeArray");
      } else {
        printf("\n");
      }
      e = cudaMalloc3DArray(&a, &c, make_cudaExtent(kW, kH, 3), cudaArrayLayered);
      say("%s layers cudaMalloc3DArray %d", name, (int)CODE(e));
      if (e == cudaSuccess) {
        printf(" fill %d", (int)fill(a, c, 3));
        made(array_desc(a), texture_desc(3), LAYER);
        ok(cudaFreeArray(a), "cudaFreeArray");
      } else {
        printf("\n");
      }
      cudaMipmappedArray_t m = nullptr;
      e = cudaMallocMipmappedArray(&m, &c, make_cudaExtent(kW, kH, 0), 3);
      say("%s levels cudaMallocMipmappedArray %d", name, (int)CODE(e));
      if (e == cudaSuccess) {
        cudaArray_t level = nullptr;
        ok(cudaGetMipmappedArrayLevel(&level, m, 1), "cudaGetMipmappedArrayLevel");
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        p.srcPtr = make_cudaPitchedPtr(g_texels, 256, kW / 2 * texel_bytes(c), kH / 2);
        p.dstArray = level, p.extent = make_cudaExtent(kW / 2, kH / 2, 1), p.kind = cudaMemcpyHostToDevice;
        printf(" fill %d", (int)cudaMemcpy3D(&p));
        cudaTextureDesc t = texture_desc(2);
        t.normalizedCoords = 1, t.mipmapFilterMode = cudaFilterModePoint, t.maxMipmapLevelClamp = 2;
        made(mipmap_desc(m), t, LEVEL);
        ok(cudaFreeMipmappedArray(m), "cudaFreeMipmappedArray");
      } else {
        printf("\n");
      }
    }
  }
}
