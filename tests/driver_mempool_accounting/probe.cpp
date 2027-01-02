#include <cuda.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

constexpr size_t MiB = 1u << 20u;

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup failed: %d\n", status);
    std::exit(2);
  }
}

static void stats(const char* label, CUmemoryPool pool) {
  constexpr CUmemPool_attribute keys[] = {
    CU_MEMPOOL_ATTR_USED_MEM_CURRENT, CU_MEMPOOL_ATTR_USED_MEM_HIGH,
    CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
  };
  std::printf("%s", label);
  for (auto key : keys) {
    uint64_t value = ~uint64_t{0};
    check(cuMemPoolGetAttribute(pool, key, &value));
    std::printf(" %llu", static_cast<unsigned long long>(value));
  }
  std::puts("");
}

static void reset(CUmemoryPool pool, uint64_t value) {
  const auto status = cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH, &value);
  std::printf("reset %llu %d\n", static_cast<unsigned long long>(value), status);
}

static CUmemoryPool create_pool(bool managed) {
  CUmemPoolProps props{};
  props.allocType = managed ? CU_MEM_ALLOCATION_TYPE_MANAGED : CU_MEM_ALLOCATION_TYPE_PINNED;
  props.location.type = managed ? CU_MEM_LOCATION_TYPE_NONE : CU_MEM_LOCATION_TYPE_DEVICE;
  props.location.id = 0;
  CUmemoryPool pool = nullptr;
  check(cuMemPoolCreate(&pool, &props));
  return pool;
}

static void exercise(CUstream stream, uint64_t threshold, bool managed) {
  CUmemoryPool pool = create_pool(managed);
  std::printf("threshold %llu\n", static_cast<unsigned long long>(threshold));
  check(cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold));
  stats("empty", pool);
  check(cuMemPoolTrimTo(pool, 4 * MiB));
  stats("empty-trim-above", pool);

  CUdeviceptr small = 0, medium = 0;
  check(cuMemAllocFromPoolAsync(&small, 1000, pool, stream));
  check(cuStreamSynchronize(stream));
  stats("small-live", pool);
  check(cuMemAllocFromPoolAsync(&medium, 3 * MiB, pool, stream));
  check(cuStreamSynchronize(stream));
  stats("two-live", pool);
  check(cuMemPoolTrimTo(pool, 0));
  stats("trim-live", pool);
  check(cuMemFreeAsync(small, stream));
  check(cuMemFreeAsync(medium, stream));
  check(cuStreamSynchronize(stream));
  stats("both-freed", pool);
  check(cuMemPoolTrimTo(pool, 0));
  stats("trim-freed", pool);
  reset(pool, 1);
  stats("failed-reset", pool);
  reset(pool, 0);
  stats("valid-reset", pool);

  std::array<CUdeviceptr, 11> allocations{};
  for (auto& ptr : allocations) check(cuMemAllocFromPoolAsync(&ptr, 3 * MiB, pool, stream));
  check(cuStreamSynchronize(stream));
  stats("second-quantum-live", pool);
  for (size_t i = 1; i < allocations.size(); ++i) check(cuMemFreeAsync(allocations[i], stream));
  check(cuStreamSynchronize(stream));
  stats("one-of-many-live", pool);
  check(cuMemPoolTrimTo(pool, 0));
  stats("trim-one-live", pool);
  check(cuMemFreeAsync(allocations[0], stream));
  check(cuStreamSynchronize(stream));
  stats("many-freed", pool);
  check(cuMemPoolTrimTo(pool, 33 * MiB));
  stats("trim-many-33m", pool);
  check(cuMemPoolTrimTo(pool, 1));
  stats("trim-many-one", pool);
  check(cuMemPoolTrimTo(pool, 0));
  stats("trim-many-freed", pool);
  reset(pool, 0);
  stats("reset-after-many", pool);
  CUstream other = nullptr;
  check(cuStreamCreate(&other, CU_STREAM_NON_BLOCKING));
  check(cuMemAllocFromPoolAsync(&small, 1000, pool, stream));
  check(cuStreamSynchronize(stream));
  check(cuMemFreeAsync(small, stream));
  stats("queued-free", pool);
  check(cuMemPoolTrimTo(pool, 0));
  stats("trim-queued-free", pool);
  reset(pool, 0);
  stats("reset-queued-free", pool);
  check(cuStreamSynchronize(other));
  check(cuMemPoolTrimTo(pool, 0));
  stats("trim-after-unrelated-fence", pool);
  check(cuCtxSynchronize());
  check(cuMemPoolTrimTo(pool, 0));
  stats("trim-after-context-fence", pool);
  check(cuStreamDestroy(other));
  check(cuMemPoolDestroy(pool));
}

int main(int argc, char** argv) {
  const bool managed = argc == 2 && std::strcmp(argv[1], "managed") == 0;
  if (argc != 1 && !managed) return 2;
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  check(cuInit(0));
  CUcontext ctx = nullptr;
  check(cuCtxCreate(&ctx, nullptr, 0, 0));
  CUstream stream = nullptr;
  check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  exercise(stream, 0, managed);
  exercise(stream, 64 * MiB, managed);
  check(cuStreamDestroy(stream));
  check(cuCtxDestroy(ctx));
}
