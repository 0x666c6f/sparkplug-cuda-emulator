// sparse.cu: sparse and deferred-mapping CUDA arrays of the runtime and what cudaArrayGetSparseProperties, cudaMipmappedArrayGetSparseProperties,
// cudaArrayGetMemoryRequirements and cudaMipmappedArrayGetMemoryRequirements answer about them and about plain arrays, the errors, and what
// copies and textures do with them before any of their memory is mapped. A line has its number, its name and what the calls answer.
// This makes gb10.txt.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<1, (n)>>>
#endif
__global__ void read_four(cudaTextureObject_t t, float* out) {
  const float at[4][2] = {{0.5f, 0.5f}, {100.5f, 7.25f}, {-3.0f, -3.0f}, {300.0f, 1.0f}};
  const int i = threadIdx.x;
  out[i] = tex2D<float>(t, at[i][0], at[i][1]);
}
#ifndef TILE_SCALE // replay.cpp changes these for its faults
#define TILE_SCALE(n) (n)
#define ARRAY_SPARSE cudaArrayGetSparseProperties
#define MIPMAP_SPARSE cudaMipmappedArrayGetSparseProperties
#define ARRAY_REQUIREMENTS cudaArrayGetMemoryRequirements
#define MIPMAP_REQUIREMENTS cudaMipmappedArrayGetMemoryRequirements
#endif
static int line = 0;
static void sparse_of(const char* what, int e, const cudaArraySparseProperties& p) {
  printf("%d %s sparse %d tile %u %u %u miptail %u %llu flags %u\n", line++, what, e, TILE_SCALE(p.tileExtent.width), p.tileExtent.height, p.tileExtent.depth,
         p.miptailFirstLevel, p.miptailSize, p.flags);
}
static void req_of(const char* what, int dev, int e, const cudaArrayMemoryRequirements& r) {
  printf("%d %s requirements_device%d %d size %zu alignment %zu\n", line++, what, dev, e, r.size, r.alignment);
}
int main() {
  cudaFree(0);
  const cudaChannelFormatDesc descs[] = {cudaCreateChannelDesc<unsigned char>(), cudaCreateChannelDesc<ushort2>(), cudaCreateChannelDesc<float>(),
                                         cudaCreateChannelDesc<float2>(), cudaCreateChannelDesc<float4>(), cudaCreateChannelDesc<uchar4>(), cudaCreateChannelDesc<unsigned short>()};
  const char* dn[] = {"u8", "u16x2", "f32", "f32x2", "f32x4", "u8x4", "u16"};
  const size_t shapes[][3] = {{64, 0, 0}, {1000, 0, 0}, {64, 64, 0}, {100, 37, 0}, {1024, 1024, 0}, {64, 64, 64}, {33, 17, 9}, {256, 256, 32}};
  const unsigned flags[] = {0, cudaArraySparse, cudaArrayDeferredMapping, cudaArraySparse | cudaArrayDeferredMapping, cudaArraySparse | cudaArrayLayered,
                            cudaArraySparse | cudaArrayCubemap, cudaArraySparse | cudaArraySurfaceLoadStore, cudaArraySparse | cudaArrayTextureGather,
                            cudaArrayDeferredMapping | cudaArrayLayered, cudaArrayDeferredMapping | cudaArraySurfaceLoadStore,
                            cudaArrayDeferredMapping | cudaArrayCubemap, cudaArrayDeferredMapping | cudaArrayTextureGather};
  for (int k = 0; k < 7; k++)
    for (const auto& s : shapes)
      for (unsigned f : flags) {
        size_t d = s[2];
        if (f & cudaArrayCubemap) d = 6;
        cudaArray_t a = nullptr;
        const int e = (int)cudaMalloc3DArray(&a, &descs[k], make_cudaExtent(s[0], (f & cudaArrayCubemap) ? s[0] : s[1], d), f);
        char what[96];
        snprintf(what, sizeof what, "array_%s_%zux%zux%zu_flags%x", dn[k], s[0], (f & cudaArrayCubemap) ? s[0] : s[1], d, f);
        printf("%d %s create %d\n", line++, what, e);
        if (e) continue;
        cudaArraySparseProperties p;
        memset(&p, 0x5a, sizeof p);
        sparse_of(what, (int)ARRAY_SPARSE(&p, a), p);
        cudaArrayMemoryRequirements r;
        memset(&r, 0x5a, sizeof r);
        req_of(what, 0, (int)ARRAY_REQUIREMENTS(&r, a, 0), r);
        cudaFreeArray(a);
      }
  // mipmapped
  const unsigned mflags[] = {0, cudaArraySparse, cudaArrayDeferredMapping, cudaArraySparse | cudaArrayLayered, cudaArrayDeferredMapping | cudaArrayLayered,
                             cudaArraySparse | cudaArraySurfaceLoadStore, cudaArraySparse | cudaArrayDeferredMapping};
  const size_t mshapes[][3] = {{256, 256, 0}, {1024, 1024, 0}, {100, 100, 0}, {64, 64, 64}, {4096, 0, 0}, {256, 256, 4}};
  for (int k : {0, 2, 4, 6})
    for (const auto& s : mshapes)
      for (unsigned f : mflags)
        for (unsigned levels : {1u, 3u, 20u}) {
          cudaMipmappedArray_t m = nullptr;
          const int e = (int)cudaMallocMipmappedArray(&m, &descs[k], make_cudaExtent(s[0], s[1], s[2]), levels, f);
          char what[96];
          snprintf(what, sizeof what, "mipmap_%s_%zux%zux%zu_l%u_flags%x", dn[k], s[0], s[1], s[2], levels, f);
          printf("%d %s create %d\n", line++, what, e);
          if (e) continue;
          cudaArraySparseProperties p;
          memset(&p, 0x5a, sizeof p);
          sparse_of(what, (int)MIPMAP_SPARSE(&p, m), p);
          cudaArrayMemoryRequirements r;
          memset(&r, 0x5a, sizeof r);
          req_of(what, 0, (int)MIPMAP_REQUIREMENTS(&r, m, 0), r);
          cudaArray_t l;
          const int g = (int)cudaGetMipmappedArrayLevel(&l, m, 0);
          printf("%d %s level0 %d\n", line++, what, g);
          if (!g) {
            memset(&p, 0x5a, sizeof p);
            sparse_of("  level0", (int)ARRAY_SPARSE(&p, l), p);
            memset(&r, 0x5a, sizeof r);
            req_of("  level0", 0, (int)ARRAY_REQUIREMENTS(&r, l, 0), r);
          }
          cudaFreeMipmappedArray(m);
        }
  // errors, with a sparse and a deferred-mapping array
  {
    cudaArray_t sp, df;
    const int e1 = (int)cudaMalloc3DArray(&sp, &descs[2], make_cudaExtent(256, 256, 0), cudaArraySparse);
    const int e2 = (int)cudaMalloc3DArray(&df, &descs[2], make_cudaExtent(256, 256, 0), cudaArrayDeferredMapping);
    printf("%d made %d %d\n", line++, e1, e2);
    cudaArraySparseProperties p;
    cudaArrayMemoryRequirements r;
    printf("%d sparse_null_out %d\n", line++, (int)ARRAY_SPARSE(nullptr, sp));
    printf("%d sparse_null_array %d\n", line++, (int)ARRAY_SPARSE(&p, nullptr));
    printf("%d requirements_null_out %d\n", line++, (int)ARRAY_REQUIREMENTS(nullptr, df, 0));
    printf("%d requirements_null_array %d\n", line++, (int)ARRAY_REQUIREMENTS(&r, nullptr, 0));
    for (int dev : {1, -1, 7}) {
      memset(&r, 0x5a, sizeof r);
      req_of("bad_device", dev, (int)ARRAY_REQUIREMENTS(&r, df, dev), r);
    }
    printf("%d mip_sparse_null_mipmap %d\n", line++, (int)MIPMAP_SPARSE(&p, nullptr));
    printf("%d mip_requirements_null_mipmap %d\n", line++, (int)MIPMAP_REQUIREMENTS(&r, nullptr, 0));
    cudaMipmappedArray_t dm;
    cudaMallocMipmappedArray(&dm, &descs[2], make_cudaExtent(64, 64, 0), 3, cudaArrayDeferredMapping);
    printf("%d mip_sparse_null_out %d\n", line++, (int)MIPMAP_SPARSE(nullptr, dm));
    printf("%d mip_requirements_null_out %d\n", line++, (int)MIPMAP_REQUIREMENTS(nullptr, dm, 0));
    for (int dev : {1, -1}) {
      memset(&r, 0x5a, sizeof r);
      req_of("mip_bad_device", dev, (int)MIPMAP_REQUIREMENTS(&r, dm, dev), r);
    }
    cudaFreeMipmappedArray(dm);
    // what the arrays do with copies and textures before any mapping
    // (copies and textures of a deferred-mapping array without memory end the context with 719 on a GB10: not asked here)
    for (int which = 0; which < 1; which++) {
      cudaArray_t a = sp;
      const char* name = "sparse";
      static float host[256 * 256], back[256 * 256];
      for (int i = 0; i < 256 * 256; i++) host[i] = (float)i;
      cudaMemcpy3DParms c;
      memset(&c, 0, sizeof c);
      c.srcPtr = make_cudaPitchedPtr(host, 1024, 256, 256), c.dstArray = a, c.extent = make_cudaExtent(256, 256, 1), c.kind = cudaMemcpyHostToDevice;
      printf("%d %s_copy_to %d\n", line++, name, (int)cudaMemcpy3D(&c));
      memset(back, 0x5a, sizeof back);
      cudaMemcpy3DParms d2;
      memset(&d2, 0, sizeof d2);
      d2.srcArray = a, d2.dstPtr = make_cudaPitchedPtr(back, 1024, 256, 256), d2.extent = make_cudaExtent(256, 256, 1), d2.kind = cudaMemcpyDeviceToHost;
      printf("%d %s_copy_from %d first %08x\n", line++, name, (int)cudaMemcpy3D(&d2), *(unsigned*)back);
      cudaResourceDesc rd;
      memset(&rd, 0, sizeof rd);
      rd.resType = cudaResourceTypeArray, rd.res.array.array = a;
      cudaTextureDesc td;
      memset(&td, 0, sizeof td);
      cudaTextureObject_t t = 0;
      printf("%d %s_texture %d\n", line++, name, (int)cudaCreateTextureObject(&t, &rd, &td, nullptr));
      float* out = nullptr;
      cudaMalloc((void**)&out, 4 * sizeof(float));
      cudaMemset(out, 0x5a, 4 * sizeof(float));
      LAUNCH(read_four, 4)(t, out);
      unsigned got[4];
      const int k = (int)cudaDeviceSynchronize();
      cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost);
      printf("%d %s_reads %d %08x %08x %08x %08x\n", line++, name, k, got[0], got[1], got[2], got[3]);
      cudaFree(out);
      if (t) cudaDestroyTextureObject(t);
      cudaChannelFormatDesc cf;
      cudaExtent ex;
      unsigned fl = 0;
      printf("%d %s_info %d flags %u\n", line++, name, (int)cudaArrayGetInfo(&cf, &ex, &fl, a), fl);
      printf("%d %s_free %d\n", line++, name, (int)cudaFreeArray(a));
    }
    cudaChannelFormatDesc cf;
    cudaExtent ex;
    unsigned fl = 0;
    printf("%d deferred_info %d flags %u\n", line++, (int)cudaArrayGetInfo(&cf, &ex, &fl, df), fl);
    printf("%d deferred_free %d\n", line++, (int)cudaFreeArray(df));
  }
  printf("%d end\n", line++);
  return 0;
}
