# Driver calls beside a recording

While a stream records, a GB10 refuses some driver calls that are not stream work. The call returns 900 (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`), the recording becomes invalidated, and its end returns 901. [probe.cpp](probe.cpp) makes each call during a global, a thread-local and a relaxed recording, both from the recording thread and from another thread. It prints the result, the capture status, the result of the end, and what the call left behind. One source builds with nvcc and with the emulator.

On a GB10 (gpuq job 2577, CUDA 13.5, driver 580.196.07, two identical runs, `gb10.txt`, sha256 536e702a…):

- **The 12 calls:** `cuMemHostRegister`, `cuMemHostUnregister`, `cuMemPoolCreate`, `cuMemPoolDestroy`, `cuMemPoolTrimTo`, `cuMemPoolGetAttribute`, `cuMemPoolSetAttribute`, `cuDeviceSetMemPool`, `cuModuleUnload`, `cuMemAdvise`, `cuGraphExecDestroy` and `cuStreamAttachMemAsync` are refused:
  - in global mode, from any thread;
  - in thread-local mode, only from the recording thread.
- **Relaxed mode:** a relaxed recording, or another thread's thread-local one, is not touched.
- **A refused call does nothing.** Nothing is registered or unregistered, no pool is made, an output stays as it was, pools, modules and execs stay alive, and no advice or attribute is set.
- **Refusal before argument checks:** each call is refused even with a bad argument (null pointers and handles, an unregistered address). The one exception is `cuModuleUnload(nullptr)`: it returns 400 and leaves the recording alone.
- **Calls that do not touch a recording:** `cuModuleLoadData`, `cuMemAddressReserve` and `cuStreamCreate` work normally.
- **`cuCtxSynchronize`:** it ends only the recordings of the current context, in every mode. A recording in another context stays active and ends with 0.

`check.py` first checks the capture against independent rules. Each of these wrong models has to give another text:

- another thread's thread-local recording is ended too;
- relaxed recordings are ended too;
- the free calls are refused;
- a refused call takes effect anyway;
- the arguments are checked first;
- a null module is refused like the rest;
- `cuCtxSynchronize` ends the recordings of all contexts.

Then `check.py` builds the probe against a relocated install and compares its output byte for byte.

Not here:

- `cuEventQuery` and `cuEventSynchronize` (#1254).
- `cuCtxSetLimit` and `cuCtxSetCacheConfig`, near `driver_context_settings`.
- Array, texture and surface creation (other lanes).
- The runtime `cuda*` forms, which were not measured.
