// SPDX-License-Identifier: Apache-2.0
// <cuda/memory_resource> used directly: allocate_sync and deallocate_sync of legacy_pinned_memory_resource and
// legacy_managed_memory_resource, their alignment rule, equality, properties, and synchronous_resource_ref.
// resource.cu IN OUT writes one line per case to OUT. FAULT_ALIGNMENT asks for alignment 512 where 128 is asked,
// FAULT_RESOURCE binds the second reference to the managed resource instead of a second pinned one.
#include <cuda/launch>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace mr = cuda::mr;

#ifdef FAULT_ALIGNMENT
constexpr size_t kAccepted = 512;
#else
constexpr size_t kAccepted = 128;
#endif

struct Add { __device__ void operator()(int* p, int n, int v) const {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] += v + i;
} };

static std::vector<std::string> out;
static void line(const std::string& s) { out.push_back(s); }

template <class R>
static std::string alignment(R& r, size_t bytes, size_t align) {
  try {
    void* p = r.allocate_sync(bytes, align);
    const bool ok = p != nullptr && reinterpret_cast<uintptr_t>(p) % (align > 256 ? 256 : align) == 0;
    r.deallocate_sync(p, bytes, align);
    return ok ? "allocated" : "misaligned";
  } catch (const std::invalid_argument&) {
    return "invalid_argument";
  }
}

template <class R>
static void resource(const char* name, R& r, bool kernel) {
  const int n = 1000;
  int* p = static_cast<int*>(r.allocate_sync(n * sizeof(int)));
  line(std::string(name) + " default alignment 256: " + std::to_string(reinterpret_cast<uintptr_t>(p) % 256 == 0));
  for (int i = 0; i < n; ++i) p[i] = 3 * i;
  long long sum = 0;
  if (kernel) {
    cuda::stream stream{cuda::devices[0]};
    cuda::launch(stream, cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims(4)), Add{}, p, n, 7);
    stream.sync();
    line(std::string(name) + " kernel sync: " + std::to_string(int(cudaGetLastError())));
  }
  for (int i = 0; i < n; ++i) sum += p[i];
  line(std::string(name) + " sum: " + std::to_string(sum));
  r.deallocate_sync(p, n * sizeof(int));
  for (size_t a : {size_t(1), size_t(2), size_t(16), kAccepted, size_t(256), size_t(3), size_t(48), size_t(512), size_t(4096)})
    line(std::string(name) + " alignment " + std::to_string(a) + ": " + alignment(r, 64, a));
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  mr::legacy_pinned_memory_resource pinned, pinned2;
  mr::legacy_managed_memory_resource managed, managed2, attach_host{cudaMemAttachHost};
  resource("pinned", pinned, false);
  resource("managed", managed, true);

  line("pinned == pinned: " + std::to_string(pinned == pinned2));
  line("managed == managed: " + std::to_string(managed == managed2));
  line("managed == managed attached to the host: " + std::to_string(managed == attach_host));
  line("pinned host_accessible: " + std::to_string(cuda::has_property<mr::legacy_pinned_memory_resource, mr::host_accessible>));
  line("pinned device_accessible: " + std::to_string(cuda::has_property<mr::legacy_pinned_memory_resource, mr::device_accessible>));
  line("managed host_accessible: " + std::to_string(cuda::has_property<mr::legacy_managed_memory_resource, mr::host_accessible>));
  line("managed device_accessible: " + std::to_string(cuda::has_property<mr::legacy_managed_memory_resource, mr::device_accessible>));

  mr::synchronous_resource_ref<mr::host_accessible> a{pinned};
#ifdef FAULT_RESOURCE
  mr::synchronous_resource_ref<mr::host_accessible> b{managed};
#else
  mr::synchronous_resource_ref<mr::host_accessible> b{pinned2};
#endif
  mr::synchronous_resource_ref<mr::host_accessible> c{managed};
  line("ref pinned == ref pinned: " + std::to_string(a == b));
  line("ref pinned == ref managed: " + std::to_string(a == c));
  int* q = static_cast<int*>(a.allocate_sync(64 * sizeof(int), 64));
  for (int i = 0; i < 64; ++i) q[i] = i * i;
  long long s = 0;
  for (int i = 0; i < 64; ++i) s += q[i];
  a.deallocate_sync(q, 64 * sizeof(int), 64);
  line("ref pinned sum: " + std::to_string(s));

  FILE* f = std::fopen(argv[2], "w");
  if (!f) return 3;
  for (const auto& l : out) std::fprintf(f, "%s\n", l.c_str());
  std::fclose(f);
  return 0;
}
