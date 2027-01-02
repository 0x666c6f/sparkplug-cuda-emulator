// gather.cu on the emulator, with the public headers of an installed one.
//   replay normalized: normalizedCoords = 1 for 0.   replay wrap: wrap for clamp, and clamp for wrap
//   replay corner: each gather begins at another corner ({0, 0}, {1, 0}, {1, 1}, {0, 1} for {0, 1}, {1, 1}, {1, 0}, {0, 0}): the four words of each read come back backwards
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>
#include <utility>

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
#define NORMALIZED(n) (wrong == "normalized" && !(n) ? 1 : n)
#define MODE_OF(mode) (wrong == "wrap" && (mode) < 2 ? 1 - (mode) : mode)
static cudaError_t copy(void* to, const void* from, size_t bytes, cudaMemcpyKind kind) {
  const cudaError_t e = cudaMemcpy(to, from, bytes, kind);
  if (!e && wrong == "corner" && kind == cudaMemcpyDeviceToHost && bytes % 16 == 0)
    for (unsigned* w = static_cast<unsigned*>(to); w < static_cast<unsigned*>(to) + bytes / 4; w += 4) std::swap(w[0], w[3]), std::swap(w[1], w[2]);
  return e;
}
#define cudaMemcpy copy
#include "gather.cu"

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
