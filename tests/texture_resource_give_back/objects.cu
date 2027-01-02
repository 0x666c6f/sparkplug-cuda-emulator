// cudaGetTextureObjectResourceDesc after cudaCreateTextureObject of each resource type, with the bytes the resource does not use filled with 00, a5
// and ff, flags of 0, 1 and 80000000, given back into bytes of 00 and 5a: all 144 bytes, the pointer as [same] or [other]. (Pitched memory
// with a height of 0 comes back as linear memory of one pitch: it waits for the rules of pitched memory, EMU-TEXTURE-PITCH-HEIGHT-ZERO-GIVE-BACK-01.)
// See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void cases() {
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  const cudaChannelFormatDesc h = cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat);
  const cudaChannelFormatDesc u = cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized8X4>();
  cudaArray_t a = nullptr;
  ok(cudaMallocArray(&a, &f, kW, kH), "cudaMallocArray");
  cudaArray_t n = nullptr;
  ok(cudaMallocArray(&n, &u, kW, kH), "cudaMallocArray");
  cudaMipmappedArray_t m = nullptr;
  ok(cudaMallocMipmappedArray(&m, &f, make_cudaExtent(kW, kH, 0), 3), "cudaMallocMipmappedArray");
  for (int res : {0, 1, 2, 3, 4, 6}) // 5: pitched memory of half2 (see below)
    for (int fill_with : {0x00, 0xa5, 0xff})
      for (unsigned flags : {0u, 1u, 0x80000000u}) {
        cudaResourceDesc r;
        memset(&r, fill_with, sizeof r);
        r.flags = flags;
        cudaTextureDesc t = texture_desc(0);
        void* pointer = nullptr;
        if (res == 0) r.resType = cudaResourceTypeArray, r.res.array.array = a, pointer = a;
        if (res == 1) r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = m, t.normalizedCoords = 1, pointer = m;
        if (res == 2 || res == 4) {
          r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = g_mem + 512, r.res.linear.desc = res == 2 ? f : h, pointer = g_mem + 512;
          r.res.linear.sizeInBytes = res == 2 ? 4000 : 6;
        }
        if (res == 3) {
          r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = g_mem + 1024, r.res.pitch2D.desc = f, pointer = g_mem + 1024;
          r.res.pitch2D.width = 7, r.res.pitch2D.height = 3, r.res.pitch2D.pitchInBytes = 96;
        }
        if (res == 6) r.resType = cudaResourceTypeArray, r.res.array.array = n, t.readMode = cudaReadModeNormalizedFloat, pointer = n;
        cudaTextureObject_t o;
        const cudaError_t e = cudaCreateTextureObject(&o, &r, &t, nullptr);
        say("res%d fill%02x flags%x create %d", res, fill_with, flags, (int)CODE(e));
        if (e == cudaSuccess) {
          for (int back_with : {0x00, 0x5a}) {
            cudaResourceDesc back;
            memset(&back, back_with, sizeof back);
            const cudaError_t g = cudaGetTextureObjectResourceDesc(&back, o);
            GIVE_BACK(&back, &r);
            void* got;
            memcpy(&got, back.res.reserved.reserved, sizeof got);
            const unsigned char* b = (const unsigned char*)&back;
            const size_t at = (const unsigned char*)back.res.reserved.reserved - b;
            printf(" back%02x %d ", back_with, (int)CODE(g));
            hex(b, at);
            printf(got == pointer ? "[same]" : "[other]");
            hex(b + at + sizeof got, sizeof back - at - sizeof got);
          }
          ok(cudaDestroyTextureObject(o), "cudaDestroyTextureObject");
        }
        printf("\n");
      }
  say("sizeof %zu %zu %zu\n", sizeof(cudaResourceDesc), sizeof(cudaTextureDesc), sizeof(cudaResourceViewDesc));
  ok(cudaFreeArray(a), "cudaFreeArray");
  ok(cudaFreeArray(n), "cudaFreeArray");
  ok(cudaFreeMipmappedArray(m), "cudaFreeMipmappedArray");
}

int main() {
  setup();
  cases();
  return 0;
}
