// width.cu on the emulator. Its lines, or those of a fault:
//   replay device: the device is asked about first, before the format and the width
//   replay bits: the width is 2^32 / the bytes of the bits of the four channels, without the cap of 2^30 and without the blocks of the compressed kinds
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

static std::string wrong;
static cudaError_t width_of(size_t* width, const cudaChannelFormatDesc* format, int device) {
  if (wrong == "device" && device != 0) return cudaErrorInvalidDevice;
  const cudaError_t e = cudaDeviceGetTexture1DLinearMaxWidth(width, format, device);
  if (wrong == "bits" && e == cudaSuccess) *width = (size_t(1) << 32) / size_t((format->x + format->y + format->z + format->w) / 8);
  return e;
}
#define WIDTH_OF(width, format, device) width_of(width, format, device)
#define main fixture_main
#include "width.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}
