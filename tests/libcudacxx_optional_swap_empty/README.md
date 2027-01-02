# `libcudacxx_optional_swap_empty`

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/optional>` member, non-member, and ADL `swap` across engaged-to-empty, empty-to-engaged, empty-to-empty, engaged-to-engaged, self-swap, `MoveOnlyPayload`, 3-way chains, nested `optional<optional<Payload>>`, and `noexcept` traits with exact payload and move/dtor/ADL-swap lifetime counts in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

- **Exact replay (`libcudacxx_optional_swap_empty_replay`):** 32 words across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) verified against frozen SHA-256 digests in `golden.txt`.
- **Wrong-side control (`libcudacxx_optional_swap_empty_wrong_side`):** `-DCUDA_EMU_OPTSWP_FAULT_WRONG_SIDE` leaves engagement on `a` instead of transferring to `b` in case 0 and is caught strictly in `engaged_to_empty_member_swap`.
- **Compile controls (`libcudacxx_optional_swap_empty_wrong_signatures`):** verifies `is_swappable_v` / `is_nothrow_swappable_v` traits and rejects `CUDA_EMU_OPTSWP_FAULT_CONST`, `CUDA_EMU_OPTSWP_FAULT_NONMOVABLE`, and `CUDA_EMU_OPTSWP_FAULT_MISMATCH`.
- **Installed consumer (`libcudacxx_optional_swap_empty_installed`):** installs into an isolated prefix, runs `tools/check_core.py --package`, verifies zero source-tree links/header leaks, and replays all runtime and compile controls.
