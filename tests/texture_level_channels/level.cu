// Derivatives with several samples (maxAnisotropy over 1) from texels of one and two channels, where the texture object moves the level: a level bias, a lowest and a highest level. Planes, layers
// and cubemaps, mixed with formats, filters and limits. On a GB10 this makes gb10.txt, a digest of 512 reads a line.   level [LINE]: the words of that line too.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#ifndef CHANNEL_SEED
#define CHANNEL_SEED 90210u
#endif
#define ANISO_SEED CHANNEL_SEED
#include "../texture/aniso_blend.h"
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef MADE
#define MADE(channels) channels // replay.cpp makes textures of other channel counts with it
#endif
#ifndef CHANGE
#define CHANGE(texture) // replay.cpp asks for other levels with it
#endif

constexpr int kLines = 480, kReads = 512;
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned state = CHANNEL_SEED;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
static float number(int e) { return ldexpf((float)((int)draw(2097153) - 1048576), e - 20); } // up to 2^e
enum Shape { PLANE, PLANES, CUBE, CUBES };
struct Read {
  float at[3], dx[3], dy[3];
  int layer;
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float4* out, int shape, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& q = reads[i];
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  const float4 wide = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), high = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  out[i] = shape == PLANE ? tex2DGrad<float4>(t, q.at[0], q.at[1], dx, dy) : shape == PLANES ? tex2DLayeredGrad<float4>(t, q.at[0], q.at[1], q.layer, dx, dy)
           : shape == CUBE ? texCubemapGrad<float4>(t, q.at[0], q.at[1], q.at[2], wide, high) : texCubemapLayeredGrad<float4>(t, q.at[0], q.at[1], q.at[2], q.layer, wide, high);
}
static std::vector<Read> reads(bool cube) {
  std::vector<Read> all(kReads);
  for (Read& r : all) {
    const int size = -(int)draw(9), thin = size - (int)draw(6), face = (int)draw(3);
    for (int a = 0; a < 3; a++) {
      r.at[a] = cube ? number(0) : 0.5f + number(0);
      r.dx[a] = number(size);
      r.dy[a] = number(thin);
    }
    if (cube) { // mostly on one face
      r.at[face] = draw(2) ? 1.0f : -1.0f;
      if (draw(8)) r.dx[face] = r.dy[face] = 0;
    }
    if (draw(6) == 0) r.dx[(face + 1) % 3] = r.dy[(face + 2) % 3] = 0;
    r.layer = (int)draw(4) - 1;
  }
  return all;
}
static int levels_moved(int only) {
  const int sides[][2] = {{320, 160}, {117, 43}, {64, 64}, {257, 255}, {16, 8}, {1, 200}}, cubes[] = {64, 117, 21, 128, 5};
  const unsigned limits[] = {2, 3, 4, 6, 7, 8, 10, 12, 16, 1000};
  const float biases[] = {0.37f, -1.2f, 0.004f, 3, -3, 1.5f, -0.5f, 15.99f, -40, 40, NAN, INFINITY, -INFINITY};
  const float lows[] = {0.3f, 1, 1.75f, 2.5f, 0.004f, -1, 9, NAN}, highs[] = {2.5f, 1.6f, 0.7f, 0, 1, 2, -1, NAN};
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  for (int line = 0; line < kLines; line++) {
    const int count = 1 + line / FORMATS % 2, channels = MADE(count);
    const int format = line % FORMATS, shape = (int)draw(4), *const side = sides[draw(6)], edge = cubes[draw(5)];
    const bool cube = shape == CUBE || shape == CUBES, layered = shape == PLANES || shape == CUBES;
    const int w = cube ? edge : side[0], h = cube ? edge : side[1], d = shape == PLANES ? 3 : shape == CUBE ? 6 : shape == CUBES ? 12 : 0;
    int most = 1;
    while (w >> most || h >> most) most++;
    const int levels = 1 + (int)draw((unsigned)most), width = bits_of(format), size = width / 8;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(width, channels > 1 ? width : 0, channels > 2 ? width : 0, channels > 2 ? width : 0, is_float(format) ? cudaChannelFormatKindFloat : format == SNORM8 || format == SNORM16 ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned);
    cudaResourceDesc of;
    memset(&of, 0, sizeof of);
    of.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&of.res.mipmap.mipmap, &c, make_cudaExtent(w, h, d), levels, (layered ? cudaArrayLayered : 0) | (cube ? cudaArrayCubemap : 0)), "cudaMallocMipmappedArray");
    for (int l = 0; l < levels; l++) {
      const size_t lw = w >> l ? w >> l : 1, lh = h >> l ? h >> l : 1, ld = d ? d : 1;
      const size_t row = lw * channels * size;
      std::vector<unsigned char> texels(row * lh * ld);
      for (size_t i = 0; i < lw * lh * ld * channels; i++) {
        const size_t p = i / channels;
        const unsigned v = raw_texel(format, l, (int)(p % lw), (int)(p / lw % lh), (int)(p / lw / lh), std::min((int)(i % channels), count - 1));
        memcpy(&texels[i * size], &v, size);
      }
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      ok(cudaGetMipmappedArrayLevel(&p.dstArray, of.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), row, lw, lh), p.extent = make_cudaExtent(lw, lh, ld), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    for (int i = 0; i < 3; i++) t.addressMode[i] = cube ? cudaAddressModeClamp : (cudaTextureAddressMode)draw(4);
    for (float& b : t.borderColor) b = number(1);
    t.normalizedCoords = 1, t.maxAnisotropy = limits[draw(10)], t.sRGB = is_srgb(format), t.disableTrilinearOptimization = draw(4) == 0;
    t.readMode = is_float(format) ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    t.filterMode = draw(2) ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = draw(3) ? cudaFilterModeLinear : cudaFilterModePoint;
    t.seamlessCubemap = cube && draw(2);
    const unsigned moved = 1 + draw(7); // 1: a bias, 2: a lowest level, 4: a highest one
    t.maxMipmapLevelClamp = 99;
    if (moved & 1) t.mipmapLevelBias = biases[draw(13)];
    if (moved & 2) t.minMipmapLevelClamp = lows[draw(8)];
    if (moved & 4) t.maxMipmapLevelClamp = highs[draw(8)];
    const std::vector<Read> r = reads(cube);
    ok(cudaMemcpy(from, r.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
    printf("%d/%s/%dx%d/%d/%s-%s/%s%u/bias%g/%g-%g", count, kFormats[format], w, h, levels, t.filterMode ? "linear" : "point", t.mipmapFilterMode ? "linear" : "point", t.disableTrilinearOptimization ? "plain" : "", t.maxAnisotropy,
           moved & 1 ? t.mipmapLevelBias : 0.0f, t.minMipmapLevelClamp, t.maxMipmapLevelClamp);
    CHANGE(t)
    cudaTextureObject_t object = 0;
    ok(cudaCreateTextureObject(&object, &of, &t, 0), "cudaCreateTextureObject");
    LAUNCH(read_all, kReads)(object, from, out, shape, kReads);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<unsigned> words(kReads * 4);
    ok(cudaMemcpy(words.data(), out, words.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
    unsigned long long digest = 14695981039346656037ull;
    for (const unsigned word : words)
      for (int i = 0; i < 32; i += 8) digest = (digest ^ (word >> i & 255)) * 1099511628211ull;
    const char* const shapes[] = {"plane", "planes", "cube", "cubes"};
    printf("/%s %016llx\n", shapes[shape], digest);
    for (size_t i = 0; line == only && i < words.size(); i++) printf("%08x%c", words[i], i % 4 == 3 ? '\n' : ' ');
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    ok(cudaFreeMipmappedArray(of.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main(int argc, char** argv) { return levels_moved(argc > 1 ? atoi(argv[1]) : -1); }
#endif
