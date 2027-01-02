// SPDX-License-Identifier: Apache-2.0
// <cuda/std/version>: the 82 feature macros __cccl_lib_* and the version of CCCL, as a kernel and as the host see them.
// The same source for nvcc and for the emulator. A macro that is not defined counts as 0.
// version IN OUT: IN has 2,048 numbers of 8 bytes; for each OUT gets 3 words of 8 bytes: the number of a macro (the number modulo 86),
// its value in the kernel and its value on the host.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/version>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
constexpr uint32_t kMacros = 86;
#ifdef FAULT_STALE  // the feature macros of an older libcu++, without saturation arithmetic
#undef __cccl_lib_saturation_arithmetic
#endif
__host__ __device__ inline uint64_t macro(uint32_t i) {
  constexpr uint64_t values[kMacros] = {
#ifdef __cccl_lib_addressof_constexpr
  __cccl_lib_addressof_constexpr,
#else
  0,
#endif
#ifdef __cccl_lib_apply
  __cccl_lib_apply,
#else
  0,
#endif
#ifdef __cccl_lib_array_constexpr
  __cccl_lib_array_constexpr,
#else
  0,
#endif
#ifdef __cccl_lib_as_const
  __cccl_lib_as_const,
#else
  0,
#endif
#ifdef __cccl_lib_atomic_flag_test
  __cccl_lib_atomic_flag_test,
#else
  0,
#endif
#ifdef __cccl_lib_atomic_float
  __cccl_lib_atomic_float,
#else
  0,
#endif
#ifdef __cccl_lib_atomic_is_always_lock_free
  __cccl_lib_atomic_is_always_lock_free,
#else
  0,
#endif
#ifdef __cccl_lib_atomic_lock_free_type_aliases
  __cccl_lib_atomic_lock_free_type_aliases,
#else
  0,
#endif
#ifdef __cccl_lib_atomic_ref
  __cccl_lib_atomic_ref,
#else
  0,
#endif
#ifdef __cccl_lib_atomic_value_initialization
  __cccl_lib_atomic_value_initialization,
#else
  0,
#endif
#ifdef __cccl_lib_atomic_wait
  __cccl_lib_atomic_wait,
#else
  0,
#endif
#ifdef __cccl_lib_barrier
  __cccl_lib_barrier,
#else
  0,
#endif
#ifdef __cccl_lib_bind_front
  __cccl_lib_bind_front,
#else
  0,
#endif
#ifdef __cccl_lib_bit_cast
  __cccl_lib_bit_cast,
#else
  0,
#endif
#ifdef __cccl_lib_bitops
  __cccl_lib_bitops,
#else
  0,
#endif
#ifdef __cccl_lib_bool_constant
  __cccl_lib_bool_constant,
#else
  0,
#endif
#ifdef __cccl_lib_bounded_array_traits
  __cccl_lib_bounded_array_traits,
#else
  0,
#endif
#ifdef __cccl_lib_byte
  __cccl_lib_byte,
#else
  0,
#endif
#ifdef __cccl_lib_byteswap
  __cccl_lib_byteswap,
#else
  0,
#endif
#ifdef __cccl_lib_char8_t
  __cccl_lib_char8_t,
#else
  0,
#endif
#ifdef __cccl_lib_chrono
  __cccl_lib_chrono,
#else
  0,
#endif
#ifdef __cccl_lib_chrono_udls
  __cccl_lib_chrono_udls,
#else
  0,
#endif
#ifdef __cccl_lib_clamp
  __cccl_lib_clamp,
#else
  0,
#endif
#ifdef __cccl_lib_complex_udls
  __cccl_lib_complex_udls,
#else
  0,
#endif
#ifdef __cccl_lib_concepts
  __cccl_lib_concepts,
#else
  0,
#endif
#ifdef __cccl_lib_constexpr_complex
  __cccl_lib_constexpr_complex,
#else
  0,
#endif
#ifdef __cccl_lib_constexpr_functional
  __cccl_lib_constexpr_functional,
#else
  0,
#endif
#ifdef __cccl_lib_destroying_delete
  __cccl_lib_destroying_delete,
#else
  0,
#endif
#ifdef __cccl_lib_endian
  __cccl_lib_endian,
#else
  0,
#endif
#ifdef __cccl_lib_exchange_function
  __cccl_lib_exchange_function,
#else
  0,
#endif
#ifdef __cccl_lib_expected
  __cccl_lib_expected,
#else
  0,
#endif
#ifdef __cccl_lib_forward_like
  __cccl_lib_forward_like,
#else
  0,
#endif
#ifdef __cccl_lib_gcd_lcm
  __cccl_lib_gcd_lcm,
#else
  0,
#endif
#ifdef __cccl_lib_has_unique_object_representations
  __cccl_lib_has_unique_object_representations,
#else
  0,
#endif
#ifdef __cccl_lib_hypot
  __cccl_lib_hypot,
#else
  0,
#endif
#ifdef __cccl_lib_integer_comparison_functions
  __cccl_lib_integer_comparison_functions,
#else
  0,
#endif
#ifdef __cccl_lib_integer_sequence
  __cccl_lib_integer_sequence,
#else
  0,
#endif
#ifdef __cccl_lib_integral_constant_callable
  __cccl_lib_integral_constant_callable,
#else
  0,
#endif
#ifdef __cccl_lib_invoke
  __cccl_lib_invoke,
#else
  0,
#endif
#ifdef __cccl_lib_invoke_r
  __cccl_lib_invoke_r,
#else
  0,
#endif
#ifdef __cccl_lib_is_aggregate
  __cccl_lib_is_aggregate,
#else
  0,
#endif
#ifdef __cccl_lib_is_constant_evaluated
  __cccl_lib_is_constant_evaluated,
#else
  0,
#endif
#ifdef __cccl_lib_is_final
  __cccl_lib_is_final,
#else
  0,
#endif
#ifdef __cccl_lib_is_invocable
  __cccl_lib_is_invocable,
#else
  0,
#endif
#ifdef __cccl_lib_is_layout_compatible
  __cccl_lib_is_layout_compatible,
#else
  0,
#endif
#ifdef __cccl_lib_is_nothrow_convertible
  __cccl_lib_is_nothrow_convertible,
#else
  0,
#endif
#ifdef __cccl_lib_is_null_pointer
  __cccl_lib_is_null_pointer,
#else
  0,
#endif
#ifdef __cccl_lib_is_pointer_interconvertible
  __cccl_lib_is_pointer_interconvertible,
#else
  0,
#endif
#ifdef __cccl_lib_is_scoped_enum
  __cccl_lib_is_scoped_enum,
#else
  0,
#endif
#ifdef __cccl_lib_is_swappable
  __cccl_lib_is_swappable,
#else
  0,
#endif
#ifdef __cccl_lib_is_virtual_base_of
  __cccl_lib_is_virtual_base_of,
#else
  0,
#endif
#ifdef __cccl_lib_launder
  __cccl_lib_launder,
#else
  0,
#endif
#ifdef __cccl_lib_logical_traits
  __cccl_lib_logical_traits,
#else
  0,
#endif
#ifdef __cccl_lib_make_from_tuple
  __cccl_lib_make_from_tuple,
#else
  0,
#endif
#ifdef __cccl_lib_make_reverse_iterator
  __cccl_lib_make_reverse_iterator,
#else
  0,
#endif
#ifdef __cccl_lib_math_constants
  __cccl_lib_math_constants,
#else
  0,
#endif
#ifdef __cccl_lib_mdspan
  __cccl_lib_mdspan,
#else
  0,
#endif
#ifdef __cccl_lib_not_fn
  __cccl_lib_not_fn,
#else
  0,
#endif
#ifdef __cccl_lib_null_iterators
  __cccl_lib_null_iterators,
#else
  0,
#endif
#ifdef __cccl_lib_optional
  __cccl_lib_optional,
#else
  0,
#endif
#ifdef __cccl_lib_reference_from_temporary
  __cccl_lib_reference_from_temporary,
#else
  0,
#endif
#ifdef __cccl_lib_result_of_sfinae
  __cccl_lib_result_of_sfinae,
#else
  0,
#endif
#ifdef __cccl_lib_robust_nonmodifying_seq_ops
  __cccl_lib_robust_nonmodifying_seq_ops,
#else
  0,
#endif
#ifdef __cccl_lib_saturation_arithmetic
  __cccl_lib_saturation_arithmetic,
#else
  0,
#endif
#ifdef __cccl_lib_shift
  __cccl_lib_shift,
#else
  0,
#endif
#ifdef __cccl_lib_source_location
  __cccl_lib_source_location,
#else
  0,
#endif
#ifdef __cccl_lib_span
  __cccl_lib_span,
#else
  0,
#endif
#ifdef __cccl_lib_string_view
  __cccl_lib_string_view,
#else
  0,
#endif
#ifdef __cccl_lib_submdspan
  __cccl_lib_submdspan,
#else
  0,
#endif
#ifdef __cccl_lib_to_address
  __cccl_lib_to_address,
#else
  0,
#endif
#ifdef __cccl_lib_to_array
  __cccl_lib_to_array,
#else
  0,
#endif
#ifdef __cccl_lib_to_underlying
  __cccl_lib_to_underlying,
#else
  0,
#endif
#ifdef __cccl_lib_transformation_trait_aliases
  __cccl_lib_transformation_trait_aliases,
#else
  0,
#endif
#ifdef __cccl_lib_transparent_operators
  __cccl_lib_transparent_operators,
#else
  0,
#endif
#ifdef __cccl_lib_tuple_element_t
  __cccl_lib_tuple_element_t,
#else
  0,
#endif
#ifdef __cccl_lib_tuples_by_type
  __cccl_lib_tuples_by_type,
#else
  0,
#endif
#ifdef __cccl_lib_type_identity
  __cccl_lib_type_identity,
#else
  0,
#endif
#ifdef __cccl_lib_type_trait_variable_templates
  __cccl_lib_type_trait_variable_templates,
#else
  0,
#endif
#ifdef __cccl_lib_unreachable
  __cccl_lib_unreachable,
#else
  0,
#endif
#ifdef __cccl_lib_unwrap_ref
  __cccl_lib_unwrap_ref,
#else
  0,
#endif
#ifdef __cccl_lib_variant
  __cccl_lib_variant,
#else
  0,
#endif
#ifdef __cccl_lib_void_t
  __cccl_lib_void_t,
#else
  0,
#endif
#ifdef CCCL_VERSION
  CCCL_VERSION,
#else
  0,
#endif
#ifdef CCCL_MAJOR_VERSION
  CCCL_MAJOR_VERSION,
#else
  0,
#endif
#ifdef CCCL_MINOR_VERSION
  CCCL_MINOR_VERSION,
#else
  0,
#endif
#ifdef CCCL_PATCH_VERSION
  CCCL_PATCH_VERSION,
#else
  0,
#endif
};
  return values[i];
}
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out, const uint64_t* host) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint32_t i = uint32_t(in[r] % kMacros); uint64_t* o = out + 3 * r;
  o[0] = i; o[1] = macro(i); o[2] = host[i];
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out, *host; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 3), m(kMacros);
  for (uint32_t i = 0; i < kMacros; ++i) m[i] = macro(i);
  if (!from || !to || std::fread(h.data(), 8, kRows, from) != kRows || cudaMalloc(&in, kRows * 8) || cudaMalloc(&out, kRows * 24) || cudaMalloc(&host, kMacros * 8) || cudaMemcpy(in, h.data(), kRows * 8, cudaMemcpyHostToDevice)
      || cudaMemcpy(host, m.data(), kMacros * 8, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 24)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out, (const uint64_t*)host); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 24, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 3, to) != kRows * 3) return 1;
  return std::fclose(to);
}
