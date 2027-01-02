// Raw CUarray_format values on cuArrayCreate / cuArray3DCreate: one line per case.
#include <cuda.h>
#include <cstdio>
#include <initializer_list>
static const unsigned kFormats[] = {0x01, 0x20, 0xc0, 0xcb, 0xcc, 0xdf, 0xe0, 0xe1, 0xff, 0x7};
int main() {
  CUresult r = cuInit(0);
  std::printf("init %d\n", int(r));
  CUdevice dev = 0;
  r = cuDeviceGet(&dev, 0);
  CUcontext ctx = nullptr;
  r = cuDevicePrimaryCtxRetain(&ctx, dev);
  r = cuCtxSetCurrent(ctx);
  std::printf("ctx %d\n", int(r));
  for (unsigned f : kFormats) {
    for (unsigned ch : {1u, 4u}) {
      CUDA_ARRAY_DESCRIPTOR d = {};
      d.Width = 16; d.Height = 16; d.Format = CUarray_format(f); d.NumChannels = ch;
      CUarray a = nullptr;
      const CUresult c2 = cuArrayCreate(&a, &d);
      const int made2 = a != nullptr;
      if (a) cuArrayDestroy(a);
      CUDA_ARRAY3D_DESCRIPTOR e = {};
      e.Width = 16; e.Height = 16; e.Depth = 2; e.Format = CUarray_format(f); e.NumChannels = ch;
      CUarray b = nullptr;
      const CUresult c3 = cuArray3DCreate(&b, &e);
      const int made3 = b != nullptr;
      if (b) cuArrayDestroy(b);
      std::printf("format 0x%02x ch %u array %d made %d array3d %d made %d\n", f, ch, int(c2), made2, int(c3), made3);
    }
  }
  cuDevicePrimaryCtxRelease(dev);
  return 0;
}
