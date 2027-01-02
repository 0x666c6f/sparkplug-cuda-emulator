// kinds.cu on the emulator, with the public headers of an installed one. Its lines, or those of a fault:
//   replay swap: each kind asks for another (normalized ones of the other sign, compressed and video kinds each other, 10-10-10-2 unsigned)
//   replay move: every place one further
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
    emu::run_grid(dim3(1), dim3(uint32_t(n)), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)
static std::string wrong;
static int swapped_kind(int k) {
  if (k >= 5 && k <= 16) return k < 11 ? k + 6 : k - 6;
  if (k >= 17 && k <= 45 && k != 31) return k < 31 ? k + 15 : k - 15;
  return k == 31 ? 1 : k == 3 ? 4 : k == 4 ? 3 : k;
}
#define PLACE_OF(i) (wrong == "move" ? (i) + 1 : (i))
#define CODE(e) (wrong == "loose" && (e) == cudaErrorInvalidResourceHandle ? cudaErrorInvalidValue : (e))
#define KIND_OF(k) (wrong == "swap" ? swapped_kind(k) : (k))
#define GIVE_BACK(back, given) \
  if (wrong == "raw") memcpy(back, given, sizeof *(back))
#define main fixture_main
#include "kinds.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}
