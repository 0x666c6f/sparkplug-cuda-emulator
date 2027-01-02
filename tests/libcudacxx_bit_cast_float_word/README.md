# `libcudacxx_bit_cast_float_word`

Standalone test-only CTest fixture verifying CUDA 13.5 C++20 `cuda::std::bit_cast` scalar float-to-word round trips (`float <-> uint32_t/int32_t`, `double <-> uint64_t/int64_t`, signed zeros, representative qNaN/sNaN payloads, subnormals, `+/-inf`, and `constexpr` `bit_cast`) in both build-tree and relocated C++20 `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## Coverage & Controls
- **32 cases** across 4 groups (`float32_signed_zero_and_nan_roundtrip`, `float32_subnormal_inf_and_signed_word`, `float64_signed_zero_and_nan_roundtrip`, `float64_subnormal_inf_and_signed_word`).
- **4 CTest targets** under `CUDA_EMULATOR_LIBCUDACXX`:
  - `libcudacxx_bit_cast_float_word_replay`: 32/32 exact across 4 warp schedules (`TOTAL=93f43c04b81d61456826c7e69e438a7ce1668d34be3ab8ff3cdd5b120158e5dd`).
  - `libcudacxx_bit_cast_float_word_canonicalize_specials`: planted signed-zero canonicalization control caught strictly in `float32_signed_zero_and_nan_roundtrip`.
  - `libcudacxx_bit_cast_float_word_wrong_signatures`: rejects wrong-size (`bit_cast<uint64_t>(float)`, `bit_cast<uint32_t>(double)`) and non-trivially-copyable controls.
  - `libcudacxx_bit_cast_float_word_installed`: relocated C++20 `find_package(cuda_emulator REQUIRED CONFIG)` consumer verifying `tools/check_core.py --package`, `ldd`, `-H` header isolation, replay, signed-zero, and compile-time controls.
