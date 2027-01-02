# `libcudacxx_optional_value_or`

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/optional>` `value_or` distinguishing disengaged optionals from engaged zero payloads (`0`, `false`, `nullptr`, bit-exact signed `+0.0`/`-0.0`/`+0.0f`/`-0.0f`, zero structs across `reset()`/`emplace()`/`nullopt`, convertible fallbacks, and rvalue `&&` move-only zero payloads) in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

- **Exact replay (`libcudacxx_optional_value_or_replay`):** 32 words across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) verified against frozen SHA-256 digests in `golden.txt`.
- **Inverted-engagement control (`libcudacxx_optional_value_or_inverted`):** `-DCUDA_EMU_OPTVOR_FAULT_INVERTED` substitutes disengaged `OptU32{}` for engaged `OptU32{0u}` in case 0 and is caught strictly in `engaged_zero_vs_disengaged_scalar`.
- **Compile controls (`libcudacxx_optional_value_or_wrong_signatures`):** verifies exact prvalue return types and rejects `CUDA_EMU_OPTVOR_FAULT_NONCONVERTIBLE`, `CUDA_EMU_OPTVOR_FAULT_LVALUE_MOVE_ONLY`, and `CUDA_EMU_OPTVOR_FAULT_RETURN_REF`.
- **Installed consumer (`libcudacxx_optional_value_or_installed`):** installs into an isolated prefix, runs `tools/check_core.py --package`, verifies zero source-tree links/header leaks, and replays all runtime and compile controls.
