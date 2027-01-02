# The exported capture guard

`emu::rt::refuse_beside_capture()`, declared in `emu/runtime_state.h`, lets other parts of the emulator refuse a call next to a recording the way a GB10 does, without copying the guard. Emu Texture calls it for arrays and texture objects, and Emu Surface for surface objects. It locks the runtime state and calls the guard that `emu/runtime_core.cpp` already uses for allocations (#1300), and in #1451 for 12 driver calls. The rule is from gpuq job 2577 (tests/driver_capture_global_calls):

- In global mode, on any thread, and in thread-local mode, on the recording thread, it ends the recording. The recording becomes invalidated, its end returns 901, and the call returns 900.
- Relaxed recordings and other threads' thread-local ones stay.
- With no such recording it returns 0.
- It does not set the last error; the caller does that, as for its other errors.

`probe.cpp` calls it next to a recording in each mode, on the recording thread and on another thread, and next to no recording. It does the same for `cuMemAlloc`, which main already guards. `check.py` requires both to follow the rule line by line. It also checks that a global and a relaxed recording at the same time end only the global one, and that the last error stays 0. Four wrong rules have to differ from the output: other threads refused, relaxed refused, a refusal with no recording, the last error set.

**Build control:** `nm` has to show the wrapper as exactly one global text symbol of the library. The guard it wraps, `check_capture_global_sync_locked`, must not be global.
