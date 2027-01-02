// capture.cu, aniso.cu and copies.cu on the emulator: the launch, which stands for <<<>>>. With TEXTURE_COPIES_BY_KIND, copies.cu takes the
// side of the memory from `kind` (a control for tests/texture/check.py).
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#ifdef __CUDACC__ // for TEXTURE_VIEW_GRADIENTS, which a GB10 runs from here
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#else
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
#endif

#ifdef TEXTURE_ANISO
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#include "fetch.cuh"
/* Whether the read stops the program with its name: it is done in a process of its own. */
static bool rejected(cudaTextureObject_t object, int op, const Query& q) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends)) exit(6);
  const pid_t child = fork();
  if (child < 0) exit(6);
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0); // no core file
    dup2(ends[1], 2);
    fetch<float4>(op, object, q);
    _exit(0);
  }
  close(ends[1]);
  std::string said;
  char part[256];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, (size_t)n);
  close(ends[0]);
  int status = 0;
  waitpid(child, &status, 0);
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && said.find("a gradient read with maxAnisotropy over 1 is not there") != said.npos;
}
#include "aniso.cu"
#elif defined(TEXTURE_VIEWS)
#include "views.cu"
#elif defined(TEXTURE_VIEW_GRADIENTS)
/* Derivatives through views that start at each level, one or several samples: a digest of 256 reads a line. check.py has those of a GB10. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "fetch.cuh"
static void ok(cudaError_t e, const char* what) {
  if (e) printf("%s: error %d\n", what, (int)e), exit(3);
}
static unsigned state = 249;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
static float number(int e) { return ldexpf((float)((int)draw(2097153) - 1048576), e - 20); } // up to 2^e
__global__ void read_gradients(cudaTextureObject_t t, const Query* q, float4* out, int op, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = fetch<float4>(op, t, q[i]);
}
int main() {
  constexpr int kReads = 256, kLevels = 4;
  const struct {
    const char* name;
    int op, w, h, d;
    unsigned flags;
  } kinds[] = {{"plane", G2D, 117, 21, 0, 0}, {"planes", G2DL, 21, 50, 3, cudaArrayLayered}, {"volume", G3D, 21, 13, 11, 0}, {"cube", GCUBE, 21, 21, 6, cudaArrayCubemap}, {"cubes", GCUBEL, 51, 51, 12, cudaArrayCubemap | cudaArrayLayered}};
  Query* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Query)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  int line = 0;
  for (const auto& k : kinds) {
    const bool cube = k.flags & cudaArrayCubemap;
    const cudaChannelFormatDesc f = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &f, make_cudaExtent(k.w, k.h, k.d), kLevels, k.flags), "cudaMallocMipmappedArray");
    for (int l = 0; l < kLevels; l++) {
      const size_t w = k.w >> l, h = k.h >> l, d = !k.d ? 1 : k.flags ? k.d : k.d >> l;
      std::vector<unsigned char> texels(w * h * d * 4);
      for (unsigned char& byte : texels) byte = (unsigned char)draw(256);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      ok(cudaGetMipmappedArrayLevel(&p.dstArray, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), w * 4, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    for (int first = 0; first < kLevels; first++)
      for (const unsigned limit : {0u, 2u, 16u})
        for (int linear = 0; linear < 2; linear++) {
          cudaResourceViewDesc v;
          memset(&v, 0, sizeof v);
          v.format = limit == 2 ? cudaResViewFormatSignedChar4 : cudaResViewFormatUnsignedChar4, v.width = k.w, v.height = k.h, v.depth = k.d;
          v.firstMipmapLevel = first, v.lastMipmapLevel = kLevels - 1, v.lastLayer = k.flags & cudaArrayLayered ? k.d / (cube ? 6 : 1) - 1 : 0;
          cudaTextureDesc t;
          memset(&t, 0, sizeof t);
          for (auto& mode : t.addressMode) mode = cudaAddressModeClamp;
          t.readMode = cudaReadModeNormalizedFloat, t.normalizedCoords = 1, t.maxMipmapLevelClamp = 9, t.maxAnisotropy = limit;
          t.filterMode = t.mipmapFilterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint;
          cudaTextureObject_t object = 0;
          ok(cudaCreateTextureObject(&object, &r, &t, &v), "cudaCreateTextureObject");
          std::vector<Query> all(kReads);
          for (Query& q : all) {
            for (float* at : {&q.x, &q.y, &q.z}) *at = number(0);
            q.layer = (int)draw(3);
            const int size = -(int)draw(7), thin = size - (int)draw(5);
            for (int i = 0; i < 3; i++) {
              q.dx[i] = number(size);
              q.dy[i] = number(thin);
            }
            if (cube) q.z = 1, q.dx[2] = q.dy[2] = 0;
          }
          ok(cudaMemcpy(from, all.data(), kReads * sizeof(Query), cudaMemcpyHostToDevice), "cudaMemcpy");
          LAUNCH(read_gradients, kReads)(object, from, out, k.op, kReads);
          ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
          std::vector<unsigned> words(kReads * 4);
          ok(cudaMemcpy(words.data(), out, words.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
          unsigned long long digest = 14695981039346656037ull;
          for (const unsigned word : words)
            for (int i = 0; i < 32; i += 8) digest = (digest ^ (word >> i & 255)) * 1099511628211ull;
          printf("%d %s/levels%d-3/%u/%s %016llx\n", line++, k.name, first, limit, linear ? "linear" : "point", digest);
          ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        }
    ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
#elif defined(TEXTURE_VIEWS_MIXED)
#include "views_mixed.cu"
#elif defined(TEXTURE_POINT_ANISO)
#include "point_aniso.cu"
#elif defined(TEXTURE_BLEND)
#include "aniso_blend.cu"
#elif defined(TEXTURE_CUBE)
#include "aniso_cube.cu"
#elif defined(TEXTURE_MIXED_CUBE)
#include "aniso_mixed_cube.cu"
#elif defined(TEXTURE_MIXED)
#include "aniso_mixed.cu"
#elif defined(TEXTURE_ZERO)
#include "zero_weight.cu"
#elif defined(TEXTURE_LONG)
#include "long_sides.cu"
#elif defined(TEXTURE_LIMITS)
#include "side_limits.cu"
#elif defined(TEXTURE_LONG_FILTER)
#include "long_filter.cu"
#elif defined(TEXTURE_COPIES)
#ifdef TEXTURE_COPIES_BY_KIND // a control: the side of the memory from `kind`, as before the runtime asked the pointer
#include <cuda_runtime_api.h>
#include "texture.h"
static cudaError_t copy_by_kind(const cudaMemcpy3DParms* p) {
  return p && (p->srcArray || p->dstArray) ? emu::copy_with_arrays(p) : cudaMemcpy3D(p);
}
#define cudaMemcpy3D copy_by_kind
#endif
#include "copies.cu"
#else
#include "capture.cu"
#endif
