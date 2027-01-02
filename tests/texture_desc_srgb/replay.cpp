// desc.cu on the emulator, with the public headers of an installed one.
//   replay swap: the address modes of x and y swapped, and point filtering for linear and back
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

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
static std::string wrong;
static cudaTextureDesc changed(cudaTextureDesc t) {
  if (wrong != "swap") return t;
  const cudaTextureAddressMode x = t.addressMode[0];
  t.addressMode[0] = t.addressMode[1], t.addressMode[1] = x;
  t.filterMode = t.filterMode == cudaFilterModePoint ? cudaFilterModeLinear : t.filterMode == cudaFilterModeLinear ? cudaFilterModePoint : t.filterMode;
  return t;
}
#define DESC_OF(t) changed(t)
#include "desc.cu"

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
