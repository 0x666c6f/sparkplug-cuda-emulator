# cuCtxSetLimit and cuCtxSetCacheConfig while a stream records, against a GB10

`probe.cpp` is one source for nvcc and the emulator. GPU gate 2632 (CUDA 13.5, driver 580.196.07) ran it twice with the same output, `gb10.txt`. Gates 2116, 2627 and 2629 measured the same calls before.

On a GB10, beside a global recording (of any thread) or a thread-local one of the same thread, in this or another context:
- `cuCtxSetLimit` (stack and printf FIFO) and `cuCtxSetCacheConfig` return 900 (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`).
- The recording is invalidated, and its end returns 901.
- The setting is not changed.
- The refusal comes before the arguments are looked at: an unknown limit, an L2 fetch granularity of 256 and an unknown cache configuration also give 900, and 1 outside a recording.

Left alone: relaxed recordings, another thread's thread-local recording, and the getters `cuCtxGetLimit` and `cuCtxGetCacheConfig`.

The emulator calls the shared guard `check_capture_global_sync_locked` (from #1300, used by the driver calls of `tests/driver_capture_global_calls`) at the top of both bodies.

`driver_context_capture_settings_installed`:
1. `check.py` checks the capture against independent rules.
2. It requires six wrong models to differ from it: another thread's thread-local recording refused, relaxed refused, getters refused, a refused setting that takes effect, arguments looked at first, and another context's recordings kept.
3. It then builds the probe against a relocated install and compares it byte for byte.

Without the guard, every setting returns 0 and the recording stays active.
