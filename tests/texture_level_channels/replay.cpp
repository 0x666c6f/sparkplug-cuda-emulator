// level.cu on the emulator, with the public headers of an installed one.   replay [FAULT]: as if the texels had another number of channels, or the texture object asked for other levels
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

/* check.py wants each to be noticed, and only in the lines that have what it changes. */
enum Fault { NONE, OTHER_CHANNELS, ONE_LEVEL_UP, NO_BIAS, NO_LOWEST, NO_HIGHEST };
static int fault = NONE;
#define MADE(channels) (fault == OTHER_CHANNELS ? 3 - channels : channels)
#define CHANGE(texture)                                                  \
  if (fault == ONE_LEVEL_UP) texture.mipmapLevelBias += 1;               \
  if (fault == NO_BIAS) texture.mipmapLevelBias = 0;                     \
  if (fault == NO_LOWEST) texture.minMipmapLevelClamp = 0;               \
  if (fault == NO_HIGHEST) texture.maxMipmapLevelClamp = 99;
#include "level.cu"

int main(int argc, char** argv) {
  if (argc > 1) fault = atoi(argv[1]);
  return levels_moved(argc > 2 ? atoi(argv[2]) : -1);
}
