// cudaGetTextureObjectResourceViewDesc after cudaCreateTextureObject of planes, levels, layers, linear and pitched memory, without a view and with
// views of other formats, sizes, levels, layers and reserved words: all 112 bytes when a view was taken, else whether the bytes it was given were
// written; then what the texture reads. See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void cases() {
  const cudaChannelFormatDesc c4 = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
  cudaArray_t a = nullptr, l = nullptr;
  ok(cudaMallocArray(&a, &c4, kW, kH), "cudaMallocArray");
  ok(fill(a, c4, 1), "fill");
  cudaMipmappedArray_t m = nullptr;
  ok(cudaMallocMipmappedArray(&m, &c4, make_cudaExtent(kW, kH, 0), 3), "cudaMallocMipmappedArray");
  ok(cudaMalloc3DArray(&l, &c4, make_cudaExtent(kW, kH, 5), cudaArrayLayered), "cudaMalloc3DArray");
  ok(fill(l, c4, 5), "fill");
  for (int res = 0; res < 5; res++)
    for (int what = 0; what < 12; what++) {
      cudaResourceDesc r = res == 0 ? array_desc(a) : res == 1 ? mipmap_desc(m) : res == 2 ? array_desc(l) : res == 3 ? linear_desc(c4) : pitch_desc(c4);
      cudaTextureDesc t = texture_desc(0);
      if (res == 1) t.normalizedCoords = 1;
      cudaResourceViewDesc v;
      memset(&v, 0, sizeof v);
      v.format = cudaResViewFormatUnsignedChar4, v.width = kW, v.height = kH, v.depth = res == 2 ? 5 : 0, v.lastMipmapLevel = res == 1 ? 2 : 0;
      if (res == 2) v.lastLayer = 4;
      cudaResourceViewDesc* pv = &v;
      switch (what) {
        case 0: pv = nullptr; break;
        case 1: break;
        case 2: v.format = cudaResViewFormatUnsignedInt1; break;
        case 3: v.format = cudaResViewFormatSignedChar4; break;
        case 4: v.width = kW / 2, v.height = kH / 2; break;
        case 5: if (res == 1) v.firstMipmapLevel = 1, v.width = kW / 2, v.height = kH / 2; if (res == 2) v.firstLayer = 1, v.lastLayer = 3; break;
        case 6: v.reserved[0] = 7, v.reserved[15] = 0xffffffffu; break;
        case 7: v.format = (cudaResourceViewFormat)0x23; break;
        case 8: v.format = cudaResViewFormatHalf2; break;
        case 9: v.format = cudaResViewFormatUnsignedChar1, v.width = kW * 4; break;
        case 10: v.depth = 9; break;
        case 11: v.lastMipmapLevel = 1, v.lastLayer = 2; break;
      }
      cudaTextureObject_t o;
      const cudaError_t e = cudaCreateTextureObject(&o, &r, &t, pv);
      say("res%d view%d create %d", res, what, (int)CODE(e));
      if (e == cudaSuccess) {
        cudaResourceViewDesc back;
        memset(&back, 0x5a, sizeof back);
        const cudaError_t g = cudaGetTextureObjectResourceViewDesc(&back, o);
        GIVE_BACK(&back, pv ? pv : &back);
        printf(" back %d ", (int)CODE(g));
        if (pv && res < 3) {
          hex(&back, sizeof back);
        } else {
          bool left = true;
          for (size_t i = 0; i < sizeof back; i++) left = left && ((const unsigned char*)&back)[i] == 0x5a;
          printf(left ? "left" : "written");
        }
        cudaTextureDesc tb;
        ok(cudaGetTextureObjectTextureDesc(&tb, o), "cudaGetTextureObjectTextureDesc");
        printf(" readMode %d", (int)tb.readMode);
        if (res != 1) reads(o, res == 3 ? FETCH : res == 2 ? LAYER : PLANE);
        ok(cudaDestroyTextureObject(o), "cudaDestroyTextureObject");
      }
      printf("\n");
    }
  ok(cudaFreeArray(a), "cudaFreeArray");
  ok(cudaFreeArray(l), "cudaFreeArray");
  ok(cudaFreeMipmappedArray(m), "cudaFreeMipmappedArray");
}

int main() {
  setup();
  cases();
  return 0;
}
