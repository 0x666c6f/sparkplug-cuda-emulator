# `<cuda/std/optional>` Move-Only Value Transfer & Engaged-to-Empty Replay

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/optional>` move-only value transfer (`optional<MoveOnly>`), all 4 move-assign and `swap` engagement transitions, engaged-to-empty resets (`a = OptM{}`, `reset()`, `nullopt`, `{}`, `move(empty)`), rvalue `value_or`/`operator*`/`value()`, and monadic ops in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## CTests
- `libcudacxx_optional_move_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_optional_move_wrong_engagement`: verifies `-DCUDA_EMU_OPTM_FAULT_WRONG_ENGAGEMENT` is caught strictly in `engaged_to_empty`.
- `libcudacxx_optional_move_wrong_signatures`: verifies exact move-only signatures compile and 3 compile-time copy/lvalue controls (`COPY_CTOR`, `COPY_ASSIGN`, `LVALUE_VALUE_OR`) are rejected.
- `libcudacxx_optional_move_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the wrong-engagement and copy/lvalue controls across 4 schedules.
