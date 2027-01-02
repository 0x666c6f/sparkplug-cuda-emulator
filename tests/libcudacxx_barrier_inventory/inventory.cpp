// SPDX-License-Identifier: Apache-2.0
// Isolated declaration and overload inventory for CUDA 13.5 cuda::barrier,
// cuda::std::barrier, cuda::memcpy_async (barrier and pipeline overloads),
// and SM90+ cuda::device::barrier_* / memcpy_async_tx.
//
// Compiles cleanly with both:
//   - nvcc 13.5 (-x cu -arch=sm_121a -std=c++17 -c) for real CUDA 13.5 device verification
//   - g++ against the emulator headers (-std=c++17 -c) without modifying scheduling primitives.
#ifndef __CUDACC__
#include "cuda_builtins.h"
#endif

#include <cuda/barrier>
#include <cuda/pipeline>
#include <cuda/std/barrier>
#include <cuda/std/chrono>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace emu_barrier_inventory {

#ifdef __CUDACC__
#define INV_HD __host__ __device__
#define INV_DEV __device__
#else
#define INV_HD
#define INV_DEV
#endif

struct ExplicitCompletion {
  int* counter = nullptr;
  INV_HD void operator()() const noexcept {
    if (counter) ++(*counter);
  }
};

struct MinimalGroup {
  INV_HD void sync() const {}
  INV_HD cuda::std::size_t size() const { return 1; }
  INV_HD cuda::std::size_t thread_rank() const { return 0; }
};

// SFINAE trait detectors for barrier member availability across implicit vs explicit completion.
template <class B, class = void>
struct has_wait_parity : cuda::std::false_type {};
template <class B>
struct has_wait_parity<B, cuda::std::void_t<decltype(cuda::std::declval<const B&>().wait_parity(false))>>
    : cuda::std::true_type {};

template <class B, class = void>
struct has_try_wait_for : cuda::std::false_type {};
template <class B>
struct has_try_wait_for<
    B,
    cuda::std::void_t<decltype(cuda::std::declval<B&>().try_wait_for(
        cuda::std::declval<typename B::arrival_token>(), cuda::std::chrono::nanoseconds(0)))>>
    : cuda::std::true_type {};

template <class B, class = void>
struct has_try_wait_until : cuda::std::false_type {};
template <class B>
struct has_try_wait_until<
    B,
    cuda::std::void_t<decltype(cuda::std::declval<B&>().try_wait_until(
        cuda::std::declval<typename B::arrival_token>(),
        cuda::std::chrono::high_resolution_clock::time_point{}))>>
    : cuda::std::true_type {};

template <class B, class = void>
struct has_try_wait_parity_for : cuda::std::false_type {};
template <class B>
struct has_try_wait_parity_for<
    B,
    cuda::std::void_t<decltype(cuda::std::declval<B&>().try_wait_parity_for(
        false, cuda::std::chrono::nanoseconds(0)))>>
    : cuda::std::true_type {};

template <class B, class = void>
struct has_try_wait_parity_until : cuda::std::false_type {};
template <class B>
struct has_try_wait_parity_until<
    B,
    cuda::std::void_t<decltype(cuda::std::declval<B&>().try_wait_parity_until(
        false, cuda::std::chrono::high_resolution_clock::time_point{}))>>
    : cuda::std::true_type {};

// Arrival token types: uint64_t for implicit (__empty_completion), bool for explicit completion.
static_assert(cuda::std::is_same_v<cuda::std::barrier<>::arrival_token, cuda::std::uint64_t>);
static_assert(cuda::std::is_same_v<cuda::barrier<cuda::thread_scope_system>::arrival_token, cuda::std::uint64_t>);
static_assert(cuda::std::is_same_v<cuda::barrier<cuda::thread_scope_device>::arrival_token, cuda::std::uint64_t>);
static_assert(cuda::std::is_same_v<cuda::barrier<cuda::thread_scope_block>::arrival_token, cuda::std::uint64_t>);
// Note: cuda::barrier<thread_scope_thread> inherits privately from barrier<thread_scope_block>
// and omits `using __base::arrival_token;`, so the nested typedef is inaccessible in CUDA 13.5,
// while arrive() still returns uint64_t.
static_assert(cuda::std::is_same_v<
    decltype(cuda::std::declval<cuda::barrier<cuda::thread_scope_thread>&>().arrive()),
    cuda::std::uint64_t>);

static_assert(cuda::std::is_same_v<cuda::std::barrier<ExplicitCompletion>::arrival_token, bool>);
static_assert(cuda::std::is_same_v<cuda::barrier<cuda::thread_scope_system, ExplicitCompletion>::arrival_token, bool>);
static_assert(cuda::std::is_same_v<cuda::barrier<cuda::thread_scope_device, ExplicitCompletion>::arrival_token, bool>);
static_assert(cuda::std::is_same_v<cuda::barrier<cuda::thread_scope_block, ExplicitCompletion>::arrival_token, bool>);
static_assert(cuda::std::is_same_v<cuda::barrier<cuda::thread_scope_thread, ExplicitCompletion>::arrival_token, bool>);

// wait_parity availability: implicit system/device/block/std only; absent on thread_scope_thread and all explicit completion barriers.
static_assert(has_wait_parity<cuda::std::barrier<>>::value);
static_assert(has_wait_parity<cuda::barrier<cuda::thread_scope_system>>::value);
static_assert(has_wait_parity<cuda::barrier<cuda::thread_scope_device>>::value);
static_assert(has_wait_parity<cuda::barrier<cuda::thread_scope_block>>::value);
static_assert(!has_wait_parity<cuda::barrier<cuda::thread_scope_thread>>::value);

static_assert(!has_wait_parity<cuda::std::barrier<ExplicitCompletion>>::value);
static_assert(!has_wait_parity<cuda::barrier<cuda::thread_scope_system, ExplicitCompletion>>::value);
static_assert(!has_wait_parity<cuda::barrier<cuda::thread_scope_device, ExplicitCompletion>>::value);
static_assert(!has_wait_parity<cuda::barrier<cuda::thread_scope_block, ExplicitCompletion>>::value);
static_assert(!has_wait_parity<cuda::barrier<cuda::thread_scope_thread, ExplicitCompletion>>::value);

// Timed try_wait_* availability: ONLY on implicit cuda::barrier<thread_scope_block>.
static_assert(has_try_wait_for<cuda::barrier<cuda::thread_scope_block>>::value);
static_assert(has_try_wait_until<cuda::barrier<cuda::thread_scope_block>>::value);
static_assert(has_try_wait_parity_for<cuda::barrier<cuda::thread_scope_block>>::value);
static_assert(has_try_wait_parity_until<cuda::barrier<cuda::thread_scope_block>>::value);

static_assert(!has_try_wait_for<cuda::std::barrier<>>::value);
static_assert(!has_try_wait_for<cuda::barrier<cuda::thread_scope_system>>::value);
static_assert(!has_try_wait_for<cuda::barrier<cuda::thread_scope_device>>::value);
static_assert(!has_try_wait_for<cuda::barrier<cuda::thread_scope_thread>>::value);
static_assert(!has_try_wait_for<cuda::barrier<cuda::thread_scope_block, ExplicitCompletion>>::value);
static_assert(!has_try_wait_parity_for<cuda::barrier<cuda::thread_scope_block, ExplicitCompletion>>::value);

// Exercise all 6 cuda::memcpy_async(..., barrier<Sco, CompF>&) overloads.
template <cuda::thread_scope Sco, class CompF>
INV_HD void check_memcpy_async_barrier_overloads(
    cuda::barrier<Sco, CompF>& bar,
    uint32_t* td,
    const uint32_t* ts,
    void* vd,
    const void* vs) {
  MinimalGroup g{};
  cuda::aligned_size_t<16> asz(16);
  cuda::std::size_t sz = 16;

  // 1. (group, T*, const T*, aligned_size_t<Align>, barrier&)
  auto r1 = cuda::memcpy_async(g, td, ts, asz, bar);
  // 2a/2b. (T*, const T*, Size, barrier&) for size_t and aligned_size_t
  auto r2a = cuda::memcpy_async(td, ts, sz, bar);
  auto r2b = cuda::memcpy_async(td, ts, asz, bar);
  // 3. (group, T*, const T*, size_t, barrier&)
  auto r3 = cuda::memcpy_async(g, td, ts, sz, bar);
  // 4. (group, void*, const void*, size_t, barrier&)
  auto r4 = cuda::memcpy_async(g, vd, vs, sz, bar);
  // 5. (group, void*, const void*, aligned_size_t<Align>, barrier&)
  auto r5 = cuda::memcpy_async(g, vd, vs, asz, bar);
  // 6a/6b. (void*, const void*, Size, barrier&) for size_t and aligned_size_t
  auto r6a = cuda::memcpy_async(vd, vs, sz, bar);
  auto r6b = cuda::memcpy_async(vd, vs, asz, bar);

  static_assert(cuda::std::is_same_v<decltype(r1), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r2a), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r2b), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r3), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r4), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r5), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r6a), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r6b), cuda::async_contract_fulfillment>);
  (void)r1; (void)r2a; (void)r2b; (void)r3; (void)r4; (void)r5; (void)r6a; (void)r6b;
}

// Exercise implicit-completion barrier operations + all 6 memcpy_async overloads.
template <cuda::thread_scope Sco>
INV_HD void check_implicit_barrier(uint32_t* td, const uint32_t* ts, void* vd, const void* vs) {
  using B = cuda::barrier<Sco>;
  B b1(1);
  B b2;
  init(&b2, 1);

  auto m = B::max();
  auto t1 = b1.arrive();
  b1.wait(cuda::std::move(t1));
  auto t2 = b2.arrive(1);
  b2.wait(cuda::std::move(t2));
  b1.arrive_and_wait();
  b2.arrive_and_drop();

  if constexpr (has_wait_parity<B>::value) {
    b1.wait_parity(false);
  }
  if constexpr (has_try_wait_for<B>::value) {
    auto tok = b1.arrive();
    (void)b1.try_wait_for(cuda::std::move(tok), cuda::std::chrono::nanoseconds(0));
    auto tok2 = b1.arrive();
    (void)b1.try_wait_until(cuda::std::move(tok2), cuda::std::chrono::high_resolution_clock::now());
    (void)b1.try_wait_parity_for(false, cuda::std::chrono::nanoseconds(0));
    (void)b1.try_wait_parity_until(false, cuda::std::chrono::high_resolution_clock::now());
  }

  check_memcpy_async_barrier_overloads(b1, td, ts, vd, vs);
  (void)m;
}

// Exercise explicit-completion barrier operations + all 6 memcpy_async overloads.
template <cuda::thread_scope Sco>
INV_HD void check_explicit_barrier(int* hits, uint32_t* td, const uint32_t* ts, void* vd, const void* vs) {
  using B = cuda::barrier<Sco, ExplicitCompletion>;
  ExplicitCompletion comp{hits};
  B b1(1);
  B b2(1, comp);
  B b3;
  init(&b3, 1);
  B b4;
  init(&b4, 1, comp);

  auto m = B::max();
  auto t1 = b1.arrive();
  b1.wait(cuda::std::move(t1));
  auto t2 = b2.arrive(1);
  b2.wait(cuda::std::move(t2));
  b3.arrive_and_wait();
  b4.arrive_and_drop();

  check_memcpy_async_barrier_overloads(b2, td, ts, vd, vs);
  (void)m;
}

// Exercise cuda::std::barrier (implicit & explicit completion).
INV_HD void check_std_barriers(int* hits) {
  cuda::std::barrier<> bi(1);
  auto ti = bi.arrive();
  bi.wait(cuda::std::move(ti));
  bi.wait_parity(false);
  bi.arrive_and_wait();
  bi.arrive_and_drop();
  (void)cuda::std::barrier<>::max();

  cuda::std::barrier<ExplicitCompletion> be(1, ExplicitCompletion{hits});
  auto te = be.arrive();
  be.wait(cuda::std::move(te));
  be.arrive_and_wait();
  be.arrive_and_drop();
  (void)cuda::std::barrier<ExplicitCompletion>::max();
}

// Exercise all 6 cuda::memcpy_async(..., pipeline<Scope>&) overloads + pipeline helpers.
template <cuda::thread_scope Sco>
INV_HD void check_memcpy_async_pipeline_overloads(
    cuda::pipeline<Sco>& pipe,
    uint32_t* td,
    const uint32_t* ts,
    void* vd,
    const void* vs) {
  MinimalGroup g{};
  cuda::aligned_size_t<16> asz(16);
  cuda::std::size_t sz = 16;

  auto r1 = cuda::memcpy_async(g, td, ts, sz, pipe);
  auto r2 = cuda::memcpy_async(g, td, ts, asz, pipe);
  auto r3a = cuda::memcpy_async(td, ts, sz, pipe);
  auto r3b = cuda::memcpy_async(td, ts, asz, pipe);
  auto r4 = cuda::memcpy_async(g, vd, vs, sz, pipe);
  auto r5 = cuda::memcpy_async(g, vd, vs, asz, pipe);
  auto r6a = cuda::memcpy_async(vd, vs, sz, pipe);
  auto r6b = cuda::memcpy_async(vd, vs, asz, pipe);

  static_assert(cuda::std::is_same_v<decltype(r1), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r2), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r3a), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r3b), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r4), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r5), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r6a), cuda::async_contract_fulfillment>);
  static_assert(cuda::std::is_same_v<decltype(r6b), cuda::async_contract_fulfillment>);
  (void)r1; (void)r2; (void)r3a; (void)r3b; (void)r4; (void)r5; (void)r6a; (void)r6b;
}

INV_HD void check_pipelines(uint32_t* td, const uint32_t* ts, void* vd, const void* vs) {
  auto pt = cuda::make_pipeline();
  pt.producer_acquire();
  check_memcpy_async_pipeline_overloads(pt, td, ts, vd, vs);
  pt.producer_commit();
  pt.consumer_wait();
  cuda::pipeline_consumer_wait_prior<0>(pt);
  pt.consumer_release();

  cuda::barrier<cuda::thread_scope_block> bb(1);
  cuda::pipeline_producer_commit(pt, bb);

  MinimalGroup g{};
  cuda::pipeline_shared_state<cuda::thread_scope_block, 2> s1;
  auto pb1 = cuda::make_pipeline(g, &s1);
  check_memcpy_async_pipeline_overloads(pb1, td, ts, vd, vs);
  (void)pb1.quit();

  cuda::pipeline_shared_state<cuda::thread_scope_block, 2> s2;
  auto pb2 = cuda::make_pipeline(g, &s2, cuda::std::size_t{1});
  (void)pb2.quit();

  cuda::pipeline_shared_state<cuda::thread_scope_block, 2> s3;
  auto pb3 = cuda::make_pipeline(g, &s3, cuda::pipeline_role::producer);
  (void)pb3.quit();
}

INV_HD void instantiate_all_host_device(int* hits, uint32_t* td, const uint32_t* ts, void* vd, const void* vs) {
  check_std_barriers(hits);

  check_implicit_barrier<cuda::thread_scope_system>(td, ts, vd, vs);
  check_implicit_barrier<cuda::thread_scope_device>(td, ts, vd, vs);
  check_implicit_barrier<cuda::thread_scope_block>(td, ts, vd, vs);
  check_implicit_barrier<cuda::thread_scope_thread>(td, ts, vd, vs);

  check_explicit_barrier<cuda::thread_scope_system>(hits, td, ts, vd, vs);
  check_explicit_barrier<cuda::thread_scope_device>(hits, td, ts, vd, vs);
  check_explicit_barrier<cuda::thread_scope_block>(hits, td, ts, vd, vs);
  check_explicit_barrier<cuda::thread_scope_thread>(hits, td, ts, vd, vs);

  check_pipelines(td, ts, vd, vs);
}

#ifdef __CUDACC__
// Device-only SM90+ transaction-count barrier & memcpy_async_tx forms (CUDA 13.5 nvcc sm_121a).
__global__ void verify_device_inventory_kernel(int* hits, uint32_t* td, const uint32_t* ts, void* vd, const void* vs) {
  instantiate_all_host_device(hits, td, ts, vd, vs);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> smem_bar;
#pragma nv_diag_default static_var_with_dynamic_init
  if (threadIdx.x == 0) {
    init(&smem_bar, 1);
  }
  __syncthreads();
  cuda::std::uint64_t* handle = cuda::device::barrier_native_handle(smem_bar);
  cuda::device::barrier_expect_tx(smem_bar, 16);
  auto tx_tok = cuda::device::barrier_arrive_tx(smem_bar, 1, 16);
  auto tx_res = cuda::device::memcpy_async_tx(td, ts, cuda::aligned_size_t<16>(16), smem_bar);
  static_assert(cuda::std::is_same_v<decltype(handle), cuda::std::uint64_t*>);
  static_assert(cuda::std::is_same_v<decltype(tx_tok), cuda::barrier<cuda::thread_scope_block>::arrival_token>);
  static_assert(cuda::std::is_same_v<decltype(tx_res), cuda::async_contract_fulfillment>);
  (void)handle; (void)tx_tok; (void)tx_res;
#endif
}
#endif

}  // namespace emu_barrier_inventory
