// sparse.cu on the emulator, with the launch that stands for <<<>>>. Its lines, or those of a fault:
//   replay tile: a tile is twice as wide
//   replay device: the requirements are asked of the device, which has to be device 0
//   replay kept: an answer with an error leaves what it gives as it was, where a GB10 sets it to 0
// and what stops, as a deferred-mapping array has no memory before cudaMemMapArrayAsync, which the emulator does not have:
//   replay deferred-copy, replay deferred-texture, replay deferred-mipmap-texture
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string.h>

#include <string>

#include "cuda_builtins.h"
#include "cuda_emu.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(1), dim3(uint32_t(n)), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)

static std::string wrong;
template <class Out, class Of>
static int asked(cudaError_t (*call)(Out*, Of), Out* out, Of of) {
  Out before;
  if (out) before = *out;
  const cudaError_t e = call(out, of);
  if (e && out && wrong == "kept") *out = before;
  return e;
}
template <class Out, class Of>
static int asked(cudaError_t (*call)(Out*, Of, int), Out* out, Of of, int device) {
  Out before;
  if (out) before = *out;
  const cudaError_t e = wrong == "device" && device != 0 ? cudaErrorInvalidDevice : call(out, of, device);
  if (e && out && wrong == "device") memset(out, 0, sizeof *out);
  if (e && out && wrong == "kept") *out = before;
  return e;
}
#define TILE_SCALE(n) (wrong == "tile" ? 2 * (n) : (n))
#define ARRAY_SPARSE(p, a) asked<cudaArraySparseProperties, cudaArray_t>(cudaArrayGetSparseProperties, p, a)
#define MIPMAP_SPARSE(p, m) asked<cudaArraySparseProperties, cudaMipmappedArray_t>(cudaMipmappedArrayGetSparseProperties, p, m)
#define ARRAY_REQUIREMENTS(r, a, d) asked<cudaArrayMemoryRequirements, cudaArray_t>(cudaArrayGetMemoryRequirements, r, a, d)
#define MIPMAP_REQUIREMENTS(r, m, d) asked<cudaArrayMemoryRequirements, cudaMipmappedArray_t>(cudaMipmappedArrayGetMemoryRequirements, r, m, d)
#define main fixture_main
#include "sparse.cu"
#undef main

static int deferred() {
  const cudaChannelFormatDesc f = cudaCreateChannelDesc<float>();
  cudaArray_t a = nullptr;
  cudaMipmappedArray_t m = nullptr;
  if (cudaMalloc3DArray(&a, &f, make_cudaExtent(256, 256, 0), cudaArrayDeferredMapping) ||
      cudaMallocMipmappedArray(&m, &f, make_cudaExtent(64, 64, 0), 3, cudaArrayDeferredMapping))
    return 2;
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  cudaTextureDesc d;
  memset(&d, 0, sizeof d);
  cudaTextureObject_t t = 0;
  if (wrong == "deferred-copy") {
    static float host[256];
    cudaMemcpy3DParms c;
    memset(&c, 0, sizeof c);
    c.srcPtr = make_cudaPitchedPtr(host, 1024, 256, 1), c.dstArray = a, c.extent = make_cudaExtent(256, 1, 1), c.kind = cudaMemcpyHostToDevice;
    cudaMemcpy3D(&c);
  } else if (wrong == "deferred-texture") {
    cudaCreateTextureObject(&t, &r, &d, nullptr);
  } else {
    r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = m;
    cudaCreateTextureObject(&t, &r, &d, nullptr);
  }
  return 0; // not reached
}

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return wrong.rfind("deferred", 0) == 0 ? deferred() : fixture_main();
}
