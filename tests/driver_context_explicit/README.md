# cuCtxGetDevice_v2 and cuCtxSynchronize_v2

CUDA 13 added `cuCtxGetDevice_v2(CUdevice*, CUcontext)` and `cuCtxSynchronize_v2(CUcontext)`, which name the context they work on. [probe.cpp](probe.cpp) calls them with the current, a NULL and another context, with no current context, with a null output, before `cuInit`, from a host callback, and with recordings in two contexts. One source builds with nvcc and with the emulator. The cases that may end the process run alone (`preinit`, `noprimary`, `nocontext`).

On a GB10 (gpuq job 2618, CUDA 13.5, driver 580.196.07, two identical runs, `gb10.txt`):

- **Named context:** works whether or not a context is current, in this thread or in another one. NULL means the current context (the top of the stack), and none current is 201. This holds even when the primary context exists, or when only a created context does. Note that `cuCtxSetCurrent(NULL)` only pops the top of the stack, so the probe pops until nothing is current.
- **Errors:**
  - a null output is 1;
  - before `cuInit` both calls return 3;
  - from a host callback every call is 800.
  - On an error, the device output is not written.
- **`cuCtxSynchronize_v2` with recordings:** it ends the recordings of the named context in every mode, relaxed included, and from any thread. It returns 900, and those recordings end with 901. Recordings of another context stay active.
- **Work in another context:** host work there has finished when `cuCtxSynchronize_v2` of that context returns.

**Unsupported, no parity claimed.** On a GB10, a destroyed context or a handle the driver never made ends the process inside the driver: both segfault (gpuq job 2614, run once, not repeated). The emulator refuses both with 201 and goes on, and `check.py` checks that separately.

`check.py` first checks the capture against independent rules. Each of these wrong models has to give another text:

- NULL means the primary context;
- a named context needs a current one;
- calls are allowed in a callback;
- a synchronize ends every context's recordings;
- relaxed recordings are spared;
- the output is written on failure;
- there is no check before `cuInit`.

Then `check.py` builds the probe against a relocated install and compares every run byte for byte. Main had neither function, so the probe did not compile there.
