// cudaDeviceGetTexture1DLinearMaxWidth over channel formats and its errors. A line has its number, what is asked (the five numbers of the format
// and the device), the error and the width, which is 388062927450 (0x5a5a5a5a5a) where the call left it alone.
#include <cuda_runtime.h>
#include <stdio.h>

#ifndef WIDTH_OF
#define WIDTH_OF(width, format, device) cudaDeviceGetTexture1DLinearMaxWidth(width, format, device) // replay.cpp may ask another way
#endif

static int line = 0;
static void one(const char* what, cudaChannelFormatDesc d, int device) {
  size_t width = 0x5a5a5a5a5aull;
  const cudaError_t e = WIDTH_OF(&width, &d, device);
  printf("%d %s %d,%d,%d,%d,%d device%d -> %d %zu\n", line++, what, d.x, d.y, d.z, d.w, (int)d.f, device, (int)e, width);
}
static void ask(const char* what, int x, int y, int z, int w, int kind, int device) {
  one(what, cudaCreateChannelDesc(x, y, z, w, (cudaChannelFormatKind)kind), device);
}

int main() {
  // every kind from -1 to 46 with 1 to 4 channels of the same width
  const int bits[] = {0, 1, 7, 8, 16, 24, 32, 64, 128};
  for (int kind = -1; kind <= 46; kind++)
    for (int c = 1; c <= 4; c++)
      for (int b : bits) ask("sweep", b, c > 1 ? b : 0, c > 2 ? b : 0, c > 3 ? b : 0, kind, 0);
  ask("mixed", 8, 16, 0, 0, 0, 0);
  ask("mixed", 16, 8, 0, 0, 2, 0);
  ask("mixed", 32, 32, 32, 0, 2, 0);
  ask("gap", 8, 0, 8, 0, 1, 0);
  ask("gap", 0, 8, 0, 0, 1, 0);
  ask("gap", 32, 32, 0, 32, 2, 0);
  ask("negative", -8, 0, 0, 0, 1, 0);
  for (int kind : {0, 1, 2, 31}) ask("packed", 10, 10, 10, 2, kind, 0);
  ask("packed", 2, 10, 10, 10, 31, 0);
  ask("packed", 8, 8, 8, 8, 31, 0);
  one("float", cudaCreateChannelDesc<float>(), 0);
  one("uchar4", cudaCreateChannelDesc<uchar4>(), 0);
  one("half", cudaCreateChannelDescHalf(), 0);
  one("half4", cudaCreateChannelDescHalf4(), 0);
  one("float2", cudaCreateChannelDesc<float2>(), 0);
  one("int4", cudaCreateChannelDesc<int4>(), 0);
  for (int device : {-1, 1, 2, 1000}) one("device", cudaCreateChannelDesc<float>(), device);
  ask("bad_format_bad_device", 24, 0, 0, 0, 1, 1);
  ask("bad_format_negative_device", 24, 0, 0, 0, 1, -1);
  ask("video_bad_device", 8, 8, 8, 0, 34, 1);
  const cudaChannelFormatDesc good = cudaCreateChannelDesc<float>(), bad = cudaCreateChannelDesc(24, 0, 0, 0, cudaChannelFormatKindUnsigned);
  const cudaChannelFormatDesc video = cudaCreateChannelDesc(8, 8, 8, 0, (cudaChannelFormatKind)34);
  size_t width = 9;
  cudaError_t e = WIDTH_OF(nullptr, &good, 0);
  printf("%d null_width -> %d\n", line++, (int)e);
  e = WIDTH_OF(nullptr, &good, 1);
  printf("%d null_width_bad_device -> %d\n", line++, (int)e);
  e = WIDTH_OF(nullptr, &bad, 0);
  printf("%d null_width_bad_format -> %d\n", line++, (int)e);
  e = WIDTH_OF(nullptr, &video, 0);
  printf("%d null_width_video -> %d\n", line++, (int)e);
  e = WIDTH_OF(&width, nullptr, 0);
  printf("%d null_format -> %d %zu\n", line++, (int)e, width);
  e = WIDTH_OF(&width, nullptr, 1);
  printf("%d null_format_bad_device -> %d %zu\n", line++, (int)e, width);
  e = WIDTH_OF(nullptr, nullptr, 0);
  printf("%d null_both -> %d\n", line++, (int)e);
  return 0;
}
