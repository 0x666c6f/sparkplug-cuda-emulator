# `libcudacxx_span_empty_subspan`

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/span>` zero-length, one-past-end `subspan` views on valid backing ranges (`Item[6]` and `int32_t[8]`), including static and dynamic extents, nonzero-offset parent slices, chained empty views, `const` conversions, and `as_bytes` tail-offset preservation in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

- **Exact replay (`libcudacxx_span_empty_subspan_replay`):** 32 words across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) verified against frozen SHA-256 digests in `golden.txt`.
- **Wrong-offset control (`libcudacxx_span_empty_subspan_wrong_offset`):** `-DCUDA_EMU_SPANES_FAULT_WRONG_OFFSET` substitutes `s6.subspan<5, 0>()` for `s6.subspan<6>()` in case 0 and is caught strictly in `static_one_past_end`.
- **OOB & constness compile controls (`libcudacxx_span_empty_subspan_wrong_signatures`):** verifies exact return types and rejects `CUDA_EMU_SPANES_FAULT_OFFSET_OOB`, `CUDA_EMU_SPANES_FAULT_NONZERO_COUNT`, and `CUDA_EMU_SPANES_FAULT_DROP_CONST`.
- **Installed consumer (`libcudacxx_span_empty_subspan_installed`):** installs into an isolated prefix, runs `tools/check_core.py --package`, verifies zero source-tree links/header leaks, and replays all runtime and compile controls.
