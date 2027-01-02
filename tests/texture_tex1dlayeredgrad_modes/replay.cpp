// read.cu (tex1DLayeredGrad) on the emulator, with the public headers of an installed one.
//   replay move: every x coordinate moved by 1/64.   replay swap: wrap for mirror, clamp for border, and back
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
#define MOVE(v) (wrong == "move" ? (v) + 0x1p-6f : (v))
#define MODE_OF(m) (wrong == "swap" ? (m) ^ 2 : (m))
#include "read.cu"

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
