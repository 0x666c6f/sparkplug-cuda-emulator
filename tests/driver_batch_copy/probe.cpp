// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define check(call) check_at((call), __LINE__)
static void check_at(int rc, int line) {
  if (rc != 0) {
    std::printf("setup failed at line %d: %d\n", line, rc);
    std::fflush(stdout);
    std::_Exit(2);
  }
}

static size_t page;
static CUmemAccessDesc desc;

static CUdevice start() {
  check(cuInit(0));
  CUdevice dev;
  check(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  check(cuDevicePrimaryCtxRetain(&ctx, dev));
  check(cuCtxSetCurrent(ctx));
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = dev;
  return dev;
}

static CUmemGenericAllocationHandle create(size_t pages) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location = desc.location;
  check(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUmemGenericAllocationHandle handle;
  check(cuMemCreate(&handle, pages * page, &prop, 0));
  return handle;
}

#include <vector>

constexpr size_t N = 16;
static CUstream stream;
static CUdeviceptr a, b, v, r, n, source, over, hidden, readable;  // the places of check.py, then the sources

static void grant(CUdeviceptr q, CUmemAccess_flags access) {
  desc.flags = access;
  check(cuMemSetAccess(q, page, &desc, 1));
}

static void prepare() {
  check(cuMemsetD8(source, 7, 2 * N));
  for (const CUdeviceptr q : {a, b, v}) check(cuMemsetD8(q, 0, N));
  for (const CUdeviceptr q : {r, n}) {
    grant(q, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
    check(cuMemsetD8(q, 0, N));
    check(cuMemsetD8(q + 64, 7, N));
  }
  grant(r, CU_MEM_ACCESS_FLAGS_PROT_READ);
  grant(n, CU_MEM_ACCESS_FLAGS_PROT_NONE);
}

static void show(const char* kind, const char* name, const char* api, int rc) {
  check(cuStreamSynchronize(stream));
  std::printf("%s %s %s %d ", kind, name, api, rc);
  grant(n, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  const CUdeviceptr places[] = {a, b, v, r, n};
  for (int i = 0; i < 5; ++i) {
    unsigned char got[N];
    check(cuMemcpyDtoH(got, places[i], N));
    size_t now = 0, old = 0;
    for (const unsigned char byte : got) now += byte == 7, old += byte == 0;
    std::putchar(now == N ? "abvrn"[i] : old == N ? '-' : '?');
  }
  std::putchar('\n');
  std::fflush(stdout);
}

struct Entry {
  CUdeviceptr dst, src;
  size_t size;
};
struct Attribute {
  size_t index;
  int order;
  unsigned flags;
};

static void flat(const char* name, const std::vector<Entry>& entries, const std::vector<Attribute>& attributes = {{0, 1, 0}}, bool legacy = false) {
  CUdeviceptr dst[4] = {}, src[4] = {};
  size_t size[4] = {}, index[4] = {};
  CUmemcpyAttributes cu[4] = {};
  cudaMemcpyAttributes rt[4] = {};
  void* to[4] = {};
  const void* from[4] = {};
  for (size_t i = 0; i < entries.size(); ++i) {
    dst[i] = entries[i].dst, src[i] = entries[i].src, size[i] = entries[i].size;
    to[i] = reinterpret_cast<void*>(dst[i]), from[i] = reinterpret_cast<const void*>(src[i]);
  }
  for (size_t i = 0; i < attributes.size(); ++i) {
    index[i] = attributes[i].index;
    cu[i].srcAccessOrder = static_cast<CUmemcpySrcAccessOrder>(attributes[i].order);
    rt[i].srcAccessOrder = static_cast<cudaMemcpySrcAccessOrder>(attributes[i].order);
    cu[i].flags = rt[i].flags = attributes[i].flags;
  }
  const CUstream on = legacy ? nullptr : stream;
  prepare();
  show("flat", name, "driver", cuMemcpyBatchAsync(dst, src, size, entries.size(), cu, index, attributes.size(), on));
  prepare();
  show("flat", name, "runtime", cudaMemcpyBatchAsync(to, from, size, entries.size(), rt, index, attributes.size(), on));
}

struct Rows {  // two layers of two rows of four bytes
  CUdeviceptr dst, src;
  size_t width = 4, height = 2, depth = 2, row = 0, layer = 0;
  int type = 1, order = 1;
  unsigned flags = 0;
  Rows(CUdeviceptr to, CUdeviceptr from) : dst(to), src(from) {}
};

template <class Op, class Type, class Order>
static Op fill(const Rows& x) {
  Op o{};
  o.src.type = static_cast<Type>(1);
  o.dst.type = static_cast<Type>(x.type);
  std::memcpy(&o.src.op.ptr.ptr, &x.src, sizeof(x.src));
  std::memcpy(&o.dst.op.ptr.ptr, &x.dst, sizeof(x.dst));
  o.dst.op.ptr.rowLength = x.row, o.dst.op.ptr.layerHeight = x.layer;
  o.extent.width = x.width, o.extent.height = x.height, o.extent.depth = x.depth;
  o.srcAccessOrder = static_cast<Order>(x.order);
  o.flags = x.flags;
  return o;
}

static void rows(const char* name, const std::vector<Rows>& list, unsigned long long flags = 0, bool legacy = false) {
  CUDA_MEMCPY3D_BATCH_OP cu[4] = {};
  cudaMemcpy3DBatchOp rt[4] = {};
  for (size_t i = 0; i < list.size(); ++i) {
    cu[i] = fill<CUDA_MEMCPY3D_BATCH_OP, CUmemcpy3DOperandType, CUmemcpySrcAccessOrder>(list[i]);
    rt[i] = fill<cudaMemcpy3DBatchOp, cudaMemcpy3DOperandType, cudaMemcpySrcAccessOrder>(list[i]);
  }
  const CUstream on = legacy ? nullptr : stream;
  prepare();
  show("rows", name, "driver", cuMemcpy3DBatchAsync(list.size(), cu, flags, on));
  prepare();
  show("rows", name, "runtime", cudaMemcpy3DBatchAsync(list.size(), rt, flags, on));
}

template <class Change>
static Rows with(Change change) {
  Rows x(b, source);
  change(x);
  return x;
}

int main() {
  const CUdevice dev = start();
  CUdeviceptr edge, far, area;
  const CUmemGenericAllocationHandle handles[4] = {create(1), create(1), create(1), create(1)};
  check(cuMemAlloc(&a, 4096));
  check(cuMemAlloc(&b, 4096));
  check(cuMemAlloc(&source, 4096));
  check(cuStreamCreate(&stream, 0));
  check(cuMemAddressReserve(&edge, 3 * page, 0, 0, 0));  // mapping, hole, mapping
  check(cuMemAddressReserve(&area, 2 * page, 0, 0, 0));
  far = edge + 2 * page;
  const CUdeviceptr pages[4] = {edge, far, area, area + page};
  for (int i = 0; i < 4; ++i) {
    check(cuMemMap(pages[i], page, 0, handles[i], 0));
    grant(pages[i], CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  }
  v = edge + page - N, over = edge + page - N / 2, r = area, n = area + page, readable = r + 64, hidden = n + 64;

  const Entry good{a, source, N}, next{b, source, N};
  flat("two", {good, next});
  flat("end", {good, {v, source, N}});
  flat("over", {good, {over, source, N}, next});
  flat("over_first", {{over, source, N}, good});
  flat("source_over", {good, {b, over, N}});
  flat("null_target", {good, {0, source, N}});
  flat("null_source", {good, {b, 0, N}});
  flat("size0", {good, {b, source, 0}});
  flat("size0_first", {{a, source, 0}, next});
  flat("size0_null", {good, {0, 0, 0}});
  flat("read_only", {good, {r, source, N}, next});
  flat("no_access", {good, {n, source, N}, next});
  flat("source_no_access", {good, {b, hidden, N}});
  flat("source_read_only", {good, {b, readable, N}});
  flat("attributes2", {good, next}, {{0, 1, 0}, {1, 3, 1}});
  flat("order2", {good}, {{0, 2, 0}});
  flat("order3", {good}, {{0, 3, 0}});
  flat("flag1", {good}, {{0, 1, 1}});
  flat("no_attributes", {good}, {});
  flat("empty", {}, {});
  flat("first_index1", {good, next}, {{1, 1, 0}});
  flat("index00", {good, next}, {{0, 1, 0}, {0, 1, 0}});
  flat("index10", {good, next}, {{1, 1, 0}, {0, 1, 0}});
  flat("index02", {good, next}, {{0, 1, 0}, {2, 1, 0}});
  flat("too_many", {good}, {{0, 1, 0}, {1, 1, 0}});
  flat("order0", {good}, {{0, 0, 0}});
  flat("order4", {good}, {{0, 4, 0}});
  flat("second_order0", {good, next}, {{0, 1, 0}, {1, 0, 0}});
  flat("flag2", {good}, {{0, 1, 2}});
  flat("flag4", {good}, {{0, 1, 4}});
  flat("over_and_order0", {good, {over, source, N}}, {{0, 1, 0}, {1, 0, 0}});
  flat("legacy_stream", {good}, {{0, 1, 0}}, true);

  const Rows first(a, source), second(b, source);
  rows("two", {first, second});
  rows("end", {first, {v, source}});
  rows("over", {first, {over, source}, second});
  rows("over_first", {{over, source}, first});
  rows("source_over", {first, {b, over}});
  rows("null_target", {first, {0, source}});
  rows("null_source", {first, {b, 0}});
  rows("read_only", {first, {r, source}, second});
  rows("no_access", {first, {n, source}, second});
  rows("gap_in_hole", {first, with([&](Rows& x) { x.dst = v, x.row = 2 * page, x.depth = 1; })});  // both rows have memory
  rows("flag1", {with([&](Rows& x) { x.dst = a, x.flags = 1; })});
  rows("width0", {first, with([](Rows& x) { x.width = 0; })});
  rows("height0", {first, with([](Rows& x) { x.height = 0; })});
  rows("depth0", {first, with([](Rows& x) { x.depth = 0; })});
  rows("short_row", {first, with([](Rows& x) { x.row = 3; })});
  rows("short_layer", {first, with([](Rows& x) { x.layer = 1; })});
  rows("type7", {first, with([](Rows& x) { x.type = 7; })});
  rows("order0", {first, with([](Rows& x) { x.order = 0; })});
  rows("order4", {first, with([](Rows& x) { x.order = 4; })});
  rows("flag2", {first, with([](Rows& x) { x.flags = 2; })});
  rows("flag4", {first, with([](Rows& x) { x.flags = 4; })});
  rows("over_and_width0", {first, {over, source}, with([](Rows& x) { x.width = 0; })});
  rows("list_flags", {first}, 1);
  rows("empty", {});
  rows("legacy_stream", {first}, 0, true);

  for (const CUdeviceptr q : pages) check(cuMemUnmap(q, page));
  check(cuMemAddressFree(edge, 3 * page));
  check(cuMemAddressFree(area, 2 * page));
  for (const auto handle : handles) check(cuMemRelease(handle));
  for (const CUdeviceptr q : {a, b, source}) check(cuMemFree(q));
  check(cuStreamDestroy(stream));
  check(cuDevicePrimaryCtxRelease(dev));
}
