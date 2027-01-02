// SPDX-License-Identifier: Apache-2.0
// cuda::managed_mdspan with layout_stride in a kernel and then on the host, and the address space of four kinds of memory:
// the same source for nvcc and for the emulator.   managed IN OUT   IN from check.py --inputs has the cases, OUT the answers
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/mdspan>
#include <cuda/memory>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
using Ext = cuda::std::dextents<int, 2>;
using Map = cuda::std::layout_stride::mapping<Ext>;
using Managed = cuda::managed_mdspan<uint32_t, Ext, cuda::std::layout_stride>;
using Device = cuda::device_mdspan<uint32_t, Ext, cuda::std::layout_stride>;
using Host = cuda::host_mdspan<uint32_t, Ext, cuda::std::layout_stride>;
// What each kind of view says of itself, as CUDA 13.5 declares it
static_assert(cuda::is_managed_accessor_v<Managed::accessor_type> && !cuda::is_device_accessor_v<Managed::accessor_type> && !cuda::is_host_accessor_v<Managed::accessor_type>);
static_assert(cuda::is_device_accessor_v<Device::accessor_type> && cuda::is_host_accessor_v<Host::accessor_type>);
static_assert(cuda::is_host_device_managed_accessor_v<Managed::accessor_type> && !cuda::is_host_device_managed_accessor_v<cuda::std::default_accessor<uint32_t>>);
static_assert(cuda::is_host_accessible_v<Managed::accessor_type> && cuda::is_device_accessible_v<Managed::accessor_type>);
static_assert(cuda::is_device_accessible_v<Device::accessor_type> && !cuda::is_host_accessible_v<Device::accessor_type>);
static_assert(cuda::is_host_accessible_v<Host::accessor_type> && !cuda::is_device_accessible_v<Host::accessor_type>);
template <class V> using Base = cuda::std::mdspan<uint32_t, Ext, cuda::std::layout_stride, typename V::accessor_type>;
static_assert(std::is_base_of_v<Base<Managed>, Managed> && cuda::is_host_accessible_v<Base<Managed>> && cuda::is_device_accessible_v<Base<Managed>>);
static_assert(!cuda::is_host_accessible_v<Base<Device>> && cuda::is_device_accessible_v<Base<Device>> && cuda::is_host_accessible_v<Base<Host>> && !cuda::is_device_accessible_v<Base<Host>>);
// CCCL 3.5 declares the two traits for cuda::std::mdspan and for the accessors: the classes managed_mdspan, device_mdspan and host_mdspan,
// which derive from cuda::std::mdspan, match neither, so both traits are false for them, with nvcc as here
static_assert(!cuda::is_host_accessible_v<Managed> && !cuda::is_device_accessible_v<Managed> && !cuda::is_device_accessible_v<Device> && !cuda::is_host_accessible_v<Host>);
static_assert(std::is_same_v<Managed::element_type, uint32_t> && Managed::rank() == 2 && Managed::rank_dynamic() == 2);
__host__ __device__ inline uint32_t mix(uint32_t v) { v ^= v >> 16; v *= 0x85EBCA6Bu; v ^= v >> 13; v *= 0xC2B2AE35u; return v ^ v >> 16; }
struct Case { int rows, cols, s0, s1; };
inline Map mapping(const Case& c) {
#ifdef FAULT_TRANSPOSE  // the strides of the two extents swapped
  return Map(Ext(c.rows, c.cols), cuda::std::array<int, 2>{c.s1, c.s0});
#else
  return Map(Ext(c.rows, c.cols), cuda::std::array<int, 2>{c.s0, c.s1});
#endif
}
// Each thread reads its elements through the managed view, writes where the mapping puts them, and then changes them in place
struct Kernel { template <class Config> __device__ void operator()(Config, Managed m, uint32_t* read, uint32_t* where) const {
  const int n = m.extent(0) * m.extent(1);
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
    const int i = k / m.extent(1), j = k % m.extent(1);
    read[k] = m(i, j); where[k] = uint32_t(m.mapping()(i, j)); m(i, j) = m(i, j) * 3u + uint32_t(k);
  }
} };
int main(int argc, char** argv) {
  FILE* from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; uint32_t count = 0;
  if (!from || std::fread(&count, 4, 1, from) != 1 || count == 0 || count > 64) return 1;
  std::vector<Case> cases(count); if (std::fread(cases.data(), sizeof(Case), count, from) != count) return 1; std::fclose(from);
  FILE* to = std::fopen(argv[2], "wb"); if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; std::vector<uint32_t> out;
  for (uint32_t c = 0; c < count; c++) {
    const Map map = mapping(cases[c]); const int n = cases[c].rows * cases[c].cols, span = int(map.required_span_size());
    uint32_t *buffer = nullptr, *read = nullptr, *where = nullptr;
    if (cudaMallocManaged(&buffer, (span + 1) * 4) || cudaMalloc(&read, n * 4) || cudaMalloc(&where, n * 4)) return 1;
    for (int k = 0; k < span; k++) buffer[k] = mix(uint32_t(k) + (c << 16));
    const Managed m(buffer, map);
    out.insert(out.end(), {uint32_t(m.extent(0)), uint32_t(m.extent(1)), uint32_t(m.stride(0)), uint32_t(m.stride(1)), uint32_t(span), uint32_t(m.size()),
                           uint32_t(m.is_unique()), uint32_t(m.is_exhaustive()), uint32_t(m.is_strided())});
    cuda::launch(stream, cuda::make_config(cuda::block_dims<64>(), cuda::grid_dims(3)), Kernel{}, m, read, where); stream.sync();
    std::vector<uint32_t> r(n), w(n); cudaMemcpy(r.data(), read, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(w.data(), where, n * 4, cudaMemcpyDeviceToHost);
    out.insert(out.end(), r.begin(), r.end()); out.insert(out.end(), w.begin(), w.end());
    for (int i = 0; i < m.extent(0); i++) for (int j = 0; j < m.extent(1); j++) out.push_back(m(i, j));  // on the host, through the same view
    for (int k = 0; k < span; k++) out.push_back(buffer[k]);  // every word of the buffer, those no element names too
    cudaFree(buffer); cudaFree(read); cudaFree(where);
  }
  // The address space: managed, device, plain host and pinned host memory
  uint32_t *m = nullptr, *d = nullptr, *p = nullptr, *h = static_cast<uint32_t*>(std::malloc(64));
  if (cudaMallocManaged(&m, 64) || cudaMalloc(&d, 64) || cudaMallocHost(&p, 64) || !h) return 1;
  for (const void* q : {(const void*)m, (const void*)d, (const void*)h, (const void*)p})
    out.insert(out.end(), {uint32_t(cuda::is_managed(q)), uint32_t(cuda::is_host_accessible(q)), uint32_t(cuda::is_device_accessible(q, cuda::devices[0]))});
  return std::fwrite(out.data(), 4, out.size(), to) != out.size() || std::fclose(to) || cudaGetLastError();
}
