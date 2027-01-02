# Loads with a cache hint, and the copies of sm_80_rt.h by their own names

[loads.cu](loads.cu) is one source for nvcc and for the emulator.

- **`loads`:** `__ldca`, `__ldcg`, `__ldcs`, `__ldcv` and `__ldlu` of 32 types: 13 scalars, and the 19 vectors of [../cache_hints/guards](../cache_hints/guards/kernel.cu), with `__half2` and `__nv_bfloat162`. Each of 32 lanes loads at every place that its alignment allows in 16 bytes of global memory. The bytes hold zeros, ones, -0 and signaling NaNs of 16, 32 and 64 bits, and mixed values. The value goes to a cell of 32 bytes between guards: 163,840 bytes.
- **`impl`:** CUDA's `__nv_memcpy_async_shared_global_{4,8,16}` call functions of the same name with `_impl`, which a program can declare `extern` and call. Here each is called with 0, half and all of its bytes, into shared memory between guards, and the zeros behind the bytes are checked. `__nv_associate_access_property_impl` gives the pointer back, and a load through it. 14,080 bytes. The emulator had none of the four `_impl` names. Now they are the copies, and the old names call them, as in CUDA.

**GB10:** CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2476, two equal runs. [gb10.txt](gb10.txt) has a line with the SHA-256 of the answers of each of the 9 names. `check.py` also works them out by a rule, and the GB10 is that rule.

| Test | What |
|---|---|
| `cache_hint_loads` | the 9 names in the orders legacy, descending and interleaved:3: the answers of the GB10 |
| `cache_hint_loads_faults` | five faults put into the emulator: every load the next element; `__ldcs` alone; a copy of 8 bytes that takes all of them; a copy of 16 without its zeros; advice that moves the pointer. Each must change exactly the names it is about |

A synthetic CPU test: the hints change nothing in the emulator, which has no cache, and nothing is claimed about a device's caches or timing.
