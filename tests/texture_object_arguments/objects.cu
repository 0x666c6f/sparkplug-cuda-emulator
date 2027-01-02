// cudaCreateTextureObject with null pointers, flags, resource types, null handles, views and texture fields it does not take, alone and two at a
// time, for each of the four resource types: what it answers and whether the object it was given is left, made or set to zero.
// See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void cases() {
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaArray_t a = nullptr;
  ok(cudaMallocArray(&a, &f, kW, kH), "cudaMallocArray");
  cudaMipmappedArray_t m = nullptr;
  ok(cudaMallocMipmappedArray(&m, &f, make_cudaExtent(kW, kH, 0), 3), "cudaMallocMipmappedArray");
  const char* const names[] = {"valid", "null-object", "null-resource", "null-texture", "null-all", "flags1", "flags80000000", "resType4", "resType-1",
                               "null-handle", "null-handle-null-texture", "resType4-null-texture", "flags1-null-texture", "flags1-resType4", "flags1-null-handle",
                               "view", "view-null-resource", "view-reserved", "view-none", "view-format35", "view-wide", "view-levels", "view-null-texture",
                               "view-none-null-handle", "address9", "address9-null-handle", "filter5", "filter5-flags1", "filter5-resType4",
                               "mipmapFilter2", "linear-of-ints", "normalized-of-floats", "seamless", "seamless-view-none", "view-none-filter5",
                               "linear-of-ints-view-none", "null-texture-null-object"};
  for (int res = 0; res < 4; res++)
    for (int what = 0; what < int(sizeof names / sizeof names[0]); what++) {
      cudaResourceDesc r = res == 0 ? array_desc(a) : res == 1 ? mipmap_desc(m) : res == 2 ? linear_desc(f) : pitch_desc(f);
      cudaTextureDesc t = texture_desc(0);
      if (res == 1) t.normalizedCoords = 1;
      cudaResourceViewDesc v;
      memset(&v, 0, sizeof v);
      v.format = cudaResViewFormatFloat1, v.width = kW, v.height = kH, v.lastMipmapLevel = res == 1 ? 2 : 0;
      cudaTextureObject_t o = 0x5a5a5a5a5a5a5a5aull;
      cudaTextureObject_t* po = &o;
      cudaResourceDesc* pr = &r;
      cudaTextureDesc* pt = &t;
      cudaResourceViewDesc* pv = nullptr;
      const std::string name = names[what];
      if (name.find("null-object") != std::string::npos || name == "null-all") po = nullptr;
      if (name.find("null-resource") != std::string::npos || name == "null-all") pr = nullptr;
      if (name.find("null-texture") != std::string::npos || name == "null-all") pt = nullptr;
      if (name.find("flags1") != std::string::npos) r.flags = 1;
      if (name == "flags80000000") r.flags = 0x80000000u;
      if (name.find("resType4") != std::string::npos) r.resType = (cudaResourceType)4;
      if (name == "resType-1") r.resType = (cudaResourceType)-1;
      if (name.find("null-handle") != std::string::npos) r.res.array.array = nullptr; // the first word of the resource: also the mipmap and devPtr
      if (name.find("view") != std::string::npos && name != "view-null-resource") pv = &v;
      if (name == "view-null-resource") pv = &v;
      if (name == "view-reserved") v.reserved[3] = 1;
      if (name.find("view-none") != std::string::npos) v.format = cudaResViewFormatNone;
      if (name == "view-format35") v.format = (cudaResourceViewFormat)0x23;
      if (name == "view-wide") v.width = kW * 2;
      if (name == "view-levels") v.lastMipmapLevel = 5;
      if (name.find("address9") != std::string::npos) t.addressMode[0] = (cudaTextureAddressMode)9;
      if (name.find("filter5") != std::string::npos) t.filterMode = (cudaTextureFilterMode)5;
          if (name == "mipmapFilter2") t.mipmapFilterMode = (cudaTextureFilterMode)2;
      if (name.find("linear-of-ints") != std::string::npos) {
        const cudaChannelFormatDesc i = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindSigned);
        if (res == 2) r.res.linear.desc = i;
        if (res == 3) r.res.pitch2D.desc = i;
        t.filterMode = cudaFilterModeLinear;
        if (res < 2) v.format = cudaResViewFormatSignedInt1;
      }
      if (name == "normalized-of-floats") t.readMode = cudaReadModeNormalizedFloat;
      if (name.find("seamless") != std::string::npos) t.seamlessCubemap = 1;
      const cudaError_t e = cudaCreateTextureObject(po, pr, pt, pv);
      say("res%d %s create %d object %s\n", res, names[what], (int)CODE(e),
          o == 0x5a5a5a5a5a5a5a5aull ? "left" : o == 0 ? "zero" : e ? "written" : "made");
      if (e == cudaSuccess && po) ok(cudaDestroyTextureObject(o), "cudaDestroyTextureObject");
    }
  ok(cudaFreeArray(a), "cudaFreeArray");
  ok(cudaFreeMipmappedArray(m), "cudaFreeMipmappedArray");
}

int main() {
  setup();
  cases();
  return 0;
}
