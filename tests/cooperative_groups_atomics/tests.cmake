# SPDX-License-Identifier: Apache-2.0
# The cooperative-groups fixtures that reduce or scan into cuda::atomic and cuda::atomic_ref. They include <cuda/atomic>, so they need libcu++ in
# CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES
  cg_async_reduce_gb10
  cg_scan_update_forms_gb10
  cg_sparse_async_atomic_store_gb10
  cg_sparse_async_ref_gb10
  cg_sparse_async_ref_store_gb10
  cg_sparse_async_update_gb10
  cg_sparse_signed_atomic_store_gb10
  cg_sparse_signed_max_store_gb10
  cg_sparse_signed_min_store_gb10
  cg_sparse_signed_update_gb10
  cg_sparse_unsigned_ref_and_update_gb10
  cg_sparse_unsigned_ref_max_update_gb10
  cg_sparse_unsigned_ref_min_update_gb10
  cg_sparse_unsigned_ref_or_update_gb10
  cg_sparse_unsigned_ref_xor_update_gb10
  NEEDS CUDA_EMULATOR_LIBCUDACXX)
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/async_reduce/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/scan_update_forms/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_async_atomic_store/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_async_ref/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_async_ref_store/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_async_update/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_signed_atomic_store/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_signed_max_store/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_signed_min_store/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_signed_update/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_unsigned_ref_and_update/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_unsigned_ref_max_update/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_unsigned_ref_min_update/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_unsigned_ref_or_update/replay.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_unsigned_ref_xor_update/replay.cmake")
