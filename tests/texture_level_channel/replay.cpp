// The levels of the textures of ../texture/aniso_level.cu, of one channel, with the public headers of an installed emulator: planes, layers and cubemaps, without a bias. A line for each: its
// number and 768 words, or - for a read with a derivative that is NaN, infinite or subnormal, where the emulator stops.
//   replay level: each mipmap level holds the number of the next.   replay channel: the number is in y, and x is 0.   replay stop NUMBER: one read with this derivative
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include "cuda_emu.h"
#include "cuda_builtins.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(uint32_t(n + 255) / 256), dim3(256), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#include "../texture/aniso_level.h"

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
__global__ void read_levels(cudaTextureObject_t t, const Footprint* f, float* out, const bool* taken, int form, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || !taken[i]) return;
  const Footprint& q = f[i];
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  const float4 dx4 = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), dy4 = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  switch (form) {
    case PLANE: out[i] = tex2DGrad<float>(t, q.at[0], q.at[1], dx, dy); break;
    case PLANES: out[i] = tex2DLayeredGrad<float>(t, q.at[0], q.at[1], i % 2, dx, dy); break;
    case FACES: out[i] = texCubemapGrad<float>(t, q.at[0], q.at[1], q.at[2], dx4, dy4); break;
    default: out[i] = texCubemapLayeredGrad<float>(t, q.at[0], q.at[1], q.at[2], i % 2, dx4, dy4);
  }
}
int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  int number = 0;
  for (int shape = 0; shape < kShapeCount; shape++) {
    const Shape& s = kShapes[shape];
    if (s.form == LINE) { // tex1DGrad is not there
      number += kWayCount * kLimitCount;
      continue;
    }
    std::vector<Footprint> f = footprints(shape);
    if (mode == "stop" && argc > 2) f[0].dx[0] = strtof(argv[2], 0);
    bool taken[kReads];
    for (int i = 0; i < kReads; i++) {
      taken[i] = true;
      for (int a = 0; a < (s.form >= FACES ? 3 : 2); a++)
        for (const float d : {f[i].dx[a], f[i].dy[a]}) taken[i] &= d == 0 || isnormal(d);
    }
    if (mode == "stop") taken[0] = true;
    const unsigned flags = (s.form == PLANES || s.form == CUBES ? cudaArrayLayered : 0) | (s.form == FACES || s.form == CUBES ? cudaArrayCubemap : 0);
    const int channels = mode == "channel" ? 2 : 1;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(32, channels == 2 ? 32 : 0, 0, 0, cudaChannelFormatKindFloat);
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, make_cudaExtent(s.w, s.h, s.d), s.levels, flags), "cudaMallocMipmappedArray");
    for (int l = 0; l < s.levels; l++) {
      const size_t w = extent(s.w, l), h = extent(s.h, l), d = s.d ? s.d : 1;
      std::vector<float> flat(w * h * d * channels, 0.0f);
      for (size_t i = channels - 1; i < flat.size(); i += channels) flat[i] = 256.0f * (l + (mode == "level"));
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      ok(cudaGetMipmappedArrayLevel(&p.dstArray, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(flat.data(), w * 4 * channels, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    for (const Way& way : kWays)
      for (const unsigned limit : kLimits) {
        number++;
        if (way.bias != 0) continue; // a bias is not there
        cudaTextureDesc t;
        memset(&t, 0, sizeof t);
        for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
        t.normalizedCoords = 1, t.maxAnisotropy = limit;
        t.filterMode = (cudaTextureFilterMode)way.texels, t.mipmapFilterMode = (cudaTextureFilterMode)way.between;
        t.disableTrilinearOptimization = way.plain, t.minMipmapLevelClamp = way.low, t.maxMipmapLevelClamp = way.high;
        cudaTextureObject_t object = 0;
        ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
        std::vector<float> levels(kReads);
        LAUNCH(read_levels, kReads)(object, f.data(), levels.data(), taken, s.form, kReads);
        ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        printf("%d", number - 1);
        for (int i = 0; i < kReads; i++) {
          unsigned word;
          memcpy(&word, &levels[i], 4);
          taken[i] ? printf(" %08x", word) : printf(" -");
        }
        printf("\n");
      }
    ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  return 0;
}
