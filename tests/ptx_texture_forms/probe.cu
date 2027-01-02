// SPDX-License-Identifier: Apache-2.0
// tex and tld4 of inline PTX with offsets, whole coordinates and the operand layouts that ptxas 13.5 takes for an sm_121a (forms.inc, from gen.py),
// over 12 textures. One source for nvcc and, through tools/inline_ptx.py, for the emulator.   probe: a digest of the words of each form.
//   probe N: the words of form N, one line for each of the 64 threads.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

struct Query {
  float x, y, z, lf, c, c2, dx[3], dy[3];
  int ix, iy, iz, layer, ox, oy, oz, g, li, rc;
};
#include "forms.inc"

constexpr int kThreads = 64, kTextures = 12;
static void ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) printf("%s: error %d\n", what, int(e)), exit(3);
}
static unsigned mix(unsigned x) {
  x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
  return x;
}
static float uniform(unsigned k, float lo, float hi) { return lo + (hi - lo) * float(mix(k) >> 8) / 16777216.0f; }
static int whole(unsigned k, int lo, int hi) { return lo + int(mix(k) % unsigned(hi - lo + 1)); }

/* A texture: channels of FP32 (or of 8 bits for kind 7 and 8), the flags of its array, its sides, levels and filter */
static cudaTextureObject_t make(int which) {
  struct Spec { int w, h, d, levels, flags, channels, kind, linear, memory; };
  static const Spec specs[kTextures] = {
      {16, 16, 0, 3, 0, 4, 0, 1, 0},                                   // 0: 2D, float4, mipmapped
      {32, 0, 0, 3, 0, 1, 0, 1, 0},                                    // 1: 1D, mipmapped
      {16, 0, 4, 1, cudaArrayLayered, 2, 0, 1, 0},                     // 2: 1D layered, float2
      {8, 8, 3, 1, cudaArrayLayered, 1, 0, 1, 0},                      // 3: 2D layered
      {8, 8, 8, 2, 0, 1, 0, 1, 0},                                     // 4: 3D, mipmapped
      {64, 0, 0, 1, 0, 1, 0, 0, 1},                                    // 5: linear memory
      {8, 8, 6, 1, cudaArrayCubemap, 1, 0, 1, 0},                      // 6: cubemap
      {16, 16, 0, 1, 0, 4, 1, 0, 0},                                   // 7: 2D, uchar4
      {16, 16, 0, 1, 0, 4, 2, 0, 0},                                   // 8: 2D, char4
      {16, 0, 0, 1, 0, 1, 0, 0, 0},                                    // 9: 1D array
      {8, 8, 12, 1, cudaArrayCubemap | cudaArrayLayered, 1, 0, 1, 0},  // 10: layered cubemap
      {16, 16, 0, 1, 0, 4, 0, 1, 0},                                   // 11: 2D, float4, one level (tld4 with an offset)
  };
  const Spec& s = specs[which];
  const int bits = s.kind ? 8 : 32;
  const cudaChannelFormatKind kind = s.kind == 0 ? cudaChannelFormatKindFloat : s.kind == 1 ? cudaChannelFormatKindUnsigned : cudaChannelFormatKindSigned;
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(bits, s.channels > 1 ? bits : 0, s.channels > 2 ? bits : 0, s.channels > 3 ? bits : 0, kind);
  const size_t texel = size_t(s.channels) * bits / 8;
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  unsigned key = 1000u * (which + 1);
  auto fill = [&](size_t bytes) {
    unsigned char* h = (unsigned char*)malloc(bytes);
    for (size_t i = 0; i < bytes; i += 4) {
      float v = uniform(key++, -2.0f, 2.0f);
      unsigned u = mix(key++);
      memcpy(h + i, s.kind ? (const void*)&u : (const void*)&v, 4);
    }
    return h;
  };
  if (s.memory) {
    void* p;
    const size_t bytes = size_t(s.w) * texel;
    unsigned char* h = fill(bytes);
    ok(cudaMalloc(&p, bytes), "cudaMalloc"), ok(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    free(h);
    r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = p, r.res.linear.desc = f, r.res.linear.sizeInBytes = bytes;
  } else {
    cudaMipmappedArray_t m = 0;
    cudaArray_t a = 0;
    const cudaExtent size = make_cudaExtent(s.w, s.h, s.d);
    if (s.levels > 1) ok(cudaMallocMipmappedArray(&m, &f, size, s.levels, s.flags), "cudaMallocMipmappedArray");
    else ok(cudaMalloc3DArray(&a, &f, size, s.flags), "cudaMalloc3DArray");
    for (int l = 0; l < s.levels; l++) {
      cudaArray_t to = a;
      if (m) ok(cudaGetMipmappedArrayLevel(&to, m, l), "cudaGetMipmappedArrayLevel");
      const size_t w = s.w >> l ? s.w >> l : 1, h = s.h ? (s.h >> l ? s.h >> l : 1) : 1;
      const size_t d = s.d ? (s.flags ? s.d : (s.d >> l ? s.d >> l : 1)) : 1;
      unsigned char* bytes = fill(w * h * d * texel);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr = make_cudaPitchedPtr(bytes, w * texel, w, h), p.dstArray = to, p.extent = make_cudaExtent(w, s.h ? h : 1, s.d ? d : 1), p.kind = cudaMemcpyHostToDevice;
      if (!s.h && !s.d) p.extent = make_cudaExtent(w, 1, 1);
      if (!s.h && s.d) p.extent = make_cudaExtent(w, 1, d);
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
      free(bytes);
    }
    if (m) r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = m;
    else r.resType = cudaResourceTypeArray, r.res.array.array = a;
  }
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  t.addressMode[0] = cudaAddressModeClamp, t.addressMode[1] = cudaAddressModeBorder, t.addressMode[2] = cudaAddressModeClamp;
  t.borderColor[0] = 0.25f, t.borderColor[1] = -1.0f, t.borderColor[2] = 3.0f, t.borderColor[3] = 0.5f;
  t.filterMode = s.linear ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = cudaFilterModeLinear;
  t.readMode = cudaReadModeElementType, t.maxMipmapLevelClamp = 8;
  t.normalizedCoords = which == 6 || which == 10;  // cubemaps need them
  cudaTextureObject_t id;
  ok(cudaCreateTextureObject(&id, &r, &t, 0), "cudaCreateTextureObject");
  return id;
}

__global__ void run(int form, unsigned long long t, const Query* q, unsigned* out) {
  const int i = threadIdx.x;
  read(form, t, q[i], out + 5 * i);
}

int main(int argc, char** argv) {
  cudaTextureObject_t textures[kTextures];
  for (int i = 0; i < kTextures; i++) textures[i] = make(i);
  Query h[kThreads];
  for (int i = 0; i < kThreads; i++) {
    const unsigned k = 7919u * i;
    Query& q = h[i];
    q.x = uniform(k + 1, -3.0f, 19.0f), q.y = uniform(k + 2, -3.0f, 19.0f), q.z = uniform(k + 3, -2.0f, 10.0f), q.lf = uniform(k + 4, -0.5f, 3.2f);
    q.c = uniform(k + 5, -1, 1), q.c2 = uniform(k + 6, -1, 1);
    for (int d = 0; d < 3; d++) q.dx[d] = uniform(k + 7 + d, -4, 4), q.dy[d] = uniform(k + 10 + d, -4, 4);
    q.ix = whole(k + 13, -3, 20), q.iy = whole(k + 14, -3, 20), q.iz = whole(k + 15, -2, 10), q.layer = whole(k + 16, 0, 2);
    q.ox = whole(k + 17, -8, 7), q.oy = whole(k + 18, -8, 7), q.oz = whole(k + 19, -8, 7), q.g = int(mix(k + 20)), q.li = whole(k + 21, -1, 3), q.rc = int(mix(k + 22));
  }
  Query* dq;
  unsigned* dout;
  ok(cudaMalloc(&dq, sizeof h), "cudaMalloc"), ok(cudaMalloc(&dout, 5 * kThreads * sizeof(unsigned)), "cudaMalloc");
  ok(cudaMemcpy(dq, h, sizeof h, cudaMemcpyHostToDevice), "cudaMemcpy");
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  for (int form = 0; form < kForms; form++) {
    if (only >= 0 && form != only) continue;
    const int texture = kTexture[form];
    // the cubemaps take normalized coordinates: the same numbers, scaled
    Query hq[kThreads];
    memcpy(hq, h, sizeof h);
    if (texture == 6 || texture == 10)
      for (Query& q : hq) q.x = q.x / 8 - 1, q.y = q.y / 8 - 1, q.z = q.z / 4 - 1;
    ok(cudaMemcpy(dq, hq, sizeof hq, cudaMemcpyHostToDevice), "cudaMemcpy");
    ok(cudaMemset(dout, 0xC3, 5 * kThreads * sizeof(unsigned)), "cudaMemset");
#ifdef CUDA_EMU_NVCC
    cuda_emu_launch_of(run, dim3(1), dim3(kThreads))(form, (unsigned long long)textures[texture], (const Query*)dq, dout);
#else
    run<<<1, kThreads>>>(form, textures[texture], dq, dout);
#endif
    const cudaError_t e = cudaDeviceSynchronize();
    unsigned w[5 * kThreads];
    ok(cudaMemcpy(w, dout, sizeof w, cudaMemcpyDeviceToHost), "cudaMemcpy");
    if (only >= 0) {
      for (int i = 0; i < kThreads; i++) printf("%d: %08x %08x %08x %08x %u\n", i, w[5 * i], w[5 * i + 1], w[5 * i + 2], w[5 * i + 3], w[5 * i + 4]);
      return 0;
    }
    unsigned long long d = 0xCBF29CE484222325ull;
    for (unsigned x : w)
      for (int b = 0; b < 4; b++) d = (d ^ (x >> 8 * b & 0xffu)) * 0x100000001B3ull;
    printf("%d %s|%s|%d %016llx\n", form, kGroup[form], kText[form], int(e), d);
  }
}
