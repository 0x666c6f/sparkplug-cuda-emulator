# `cuda::device::lane_mask::all_active()` GB10 Replay

Verifies CUDA 13.5's public `<cuda/warp>` `cuda::device::lane_mask::all_active()` against GB10 `gpuq` job 606 (`sm_121a`, 8 warp masks x 6 direct/helper full and sparse cases = 1,536 words / 1,212 active-lane masks).

- **Public headers added:** `emu/include/cuda/__ptx/instructions/get_sreg.h` and `emu/include/cuda/__warp/lane_mask.h` (opt-in via `-DCUDA_EMU_ENABLE_LIBCUDACXX_WARP` and transparent pass-through when `_CCCL_CUDA_COMPILATION()` is already enabled, so existing `nvcc_libcu_matrix` and PR #331 probes are unaffected).
- **Signature & host-call checks:** `static_assert` enforces `cuda::device::lane_mask (*)() noexcept`; host-thread calls fail closed at runtime (`SIGABRT`, `"__activemask outside a running lane"`) and are rejected at compile time by `nvcc 13.5 -arch=sm_121a`.
- **Wrong-group control:** `-DPROBE_WRONG_GROUP` reconverges `helper_split` before calling the `__noinline__` helper and is caught strictly in `helper_split` (224 mismatches across the 7 non-full warps).
- **Pinned CUDA 13.5 flags & consumer note:** Requires `-DCUDA_EMU_ENABLE_LIBCUDACXX_WARP`, `-DCCCL_DISABLE_FP16_SUPPORT` (until FP16/CCCL compatibility lands), `-DCUDA_EMU_ENABLE_VECTORS`, and `-DCUDA_EMU_ENABLE_ACTIVEMASK`. Installed `find_package(cuda_emulator)` consumers must place `cuda-emulator` headers before `SYSTEM` CCCL headers (e.g., `NO_SYSTEM_FROM_IMPORTED ON`).
