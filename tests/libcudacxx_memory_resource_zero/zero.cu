// SPDX-License-Identifier: Apache-2.0
// <cuda/memory_resource>: allocate_sync of 0 bytes on legacy_managed_memory_resource (global and attached to the host) and on
// legacy_pinned_memory_resource, an invalid alignment with 0 bytes, and nonzero allocations before and after, in two rounds.
// The same source for nvcc and for the emulator. zero IN OUT writes one line per case to OUT; a message drops the file and line in
// front of it. FAULT_STATUS asks the managed resource for 1 byte where 0 is asked.
#include <cuda/launch>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace mr = cuda::mr;

#ifdef FAULT_STATUS
constexpr size_t kManagedZero = 1;
#else
constexpr size_t kManagedZero = 0;
#endif

struct Add { __device__ void operator()(int* p, int n) const { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += 1; } };

static FILE* out;

static std::string message(const char* what) {  // "<file>:<line> invalid argument(1): ..." -> "invalid argument(1): ..."
  const std::string s(what);
  const size_t space = s.find(' ');
  return space == std::string::npos ? s : s.substr(space + 1);
}

template <class R>
static void zero(const char* name, R& r, size_t bytes, size_t align) {
  void* p = reinterpret_cast<void*>(uintptr_t(0x1234));
  std::string what;
  try {
    p = r.allocate_sync(bytes, align);
    what = std::string("returned ") + (p ? "non-null" : "null");
  } catch (const cuda::cuda_error& e) {
    what = "cuda_error status " + std::to_string(int(e.status())) + " \"" + message(e.what()) + "\"";
  } catch (const std::invalid_argument& e) {
    what = std::string("invalid_argument \"") + e.what() + "\"";
  } catch (...) {
    what = "other exception";
  }
  const int peek = int(cudaPeekAtLastError()), last = int(cudaGetLastError());
  std::fprintf(out, "%s 0 bytes align %zu: %s; peek %d last %d\n", name, align, what.c_str(), peek, last);
  if (what.rfind("returned", 0) == 0) {
    r.deallocate_sync(p, bytes, align);
    std::fprintf(out, "%s 0 bytes freed: last %d\n", name, int(cudaGetLastError()));
  }
}

template <class R>
static void control(const char* name, R& r, bool kernel) {
  const int n = 1000;
  int* p = static_cast<int*>(r.allocate_sync(n * sizeof(int)));
  for (int i = 0; i < n; ++i) p[i] = i;
  if (kernel) {
    cuda::stream stream{cuda::devices[0]};
    cuda::launch(stream, cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims(4)), Add{}, p, n);
    stream.sync();
  }
  long long s = 0;
  for (int i = 0; i < n; ++i) s += p[i];
  const bool aligned = reinterpret_cast<uintptr_t>(p) % 256 == 0;
  r.deallocate_sync(p, n * sizeof(int));
  std::fprintf(out, "%s %d ints: aligned %d sum %lld last %d\n", name, n, int(aligned), s, int(cudaGetLastError()));
}

int main(int argc, char** argv) {
  if (argc != 3 || !(out = std::fopen(argv[2], "w"))) return 2;
  int version = 0;
  cudaRuntimeGetVersion(&version);
  std::fprintf(out, "runtime %d\n", version);
  for (int round = 1; round <= 2; ++round) {
    std::fprintf(out, "round %d\n", round);
    mr::legacy_pinned_memory_resource pinned;
    mr::legacy_managed_memory_resource managed, host_attached{cudaMemAttachHost};
    control("pinned", pinned, false);
    control("managed", managed, true);
    zero("managed", managed, kManagedZero, 256);
    zero("managed host-attached", host_attached, 0, 256);
    zero("managed", managed, 0, 3);
    zero("pinned", pinned, 0, 256);
    zero("pinned", pinned, 0, 3);
    control("managed after", managed, true);
    control("pinned after", pinned, false);
  }
  return std::fclose(out);
}
