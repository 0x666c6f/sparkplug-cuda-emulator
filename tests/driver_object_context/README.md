# Driver calls that name their object, with no current context

On a GB10 a driver call that names a created stream, an event or memory works with no current
context: it uses the context of that object, also while another context is current. libcu++ relies
on this. [probe.cpp](probe.cpp) is one source for nvcc and the emulator. It retains the primary
context, creates a stream, three events, device and pinned memory, then pops the context and calls:

- stream queries (priority, flags, id, context, device) and their null outputs;
- copies and sets on the stream (HtoD, DtoD, D8, D32, generic copy, DtoH) and the bytes they leave;
- event record, query, synchronize and elapsed time, including an event without timing;
- stream-ordered allocation from the default pool and from `cuMemAllocAsync`, with a set and a read;
- the same kinds of call on the built-in streams (null, `CU_STREAM_LEGACY`, `CU_STREAM_PER_THREAD`);
- frees and pointer attributes of known, null and unknown addresses;
- the stream and pointers while a second context is current, then destruction of everything;
- calls that create objects or use the current context, which stay refused.

On a GB10 (CUDA 13.5.79, driver 580.196.07, nonexclusive gpuq gate job 2275, two identical runs,
SHA-256 `5dccf800f453fc16e4b97510caa48c85fa32796dbae4b8531581f5dc90ee7385`) every call on a created
object returns 0 and does its work; the built-in streams and the creating calls return 201
(`CUDA_ERROR_INVALID_CONTEXT`); a null output or an unknown address gives 1 and an event without
timing gives 400, not 201. [gb10.txt](gb10.txt) is that output.

Unsupported, no parity claimed: with no current context, `cuMemcpyHtoDAsync` to an unmapped address
ends the process inside the driver on a GB10 (gpuq job 2274, run once and not repeated), so there is
no result to match and the probe leaves it out. The emulator also ends the process there, with or
without a current context, because it treats an address it does not track as host memory, which a
GB10 can reach directly. A clear refusal of unmapped addresses is a separate open item
(EMU-DRIVER-UNMAPPED-COPY-01).

`check.py` first rebuilds `gb10.txt` from independent rules (return codes by kind of call, the copied
bytes from the ramp and both sets, and their FNV-1a hash), and requires two wrong rules to differ from
the capture: every call needs a current context (the emulator's earlier rule, 37 lines differ), and
built-in streams need none (13 lines differ). It then builds the probe against a relocated install
and compares stdout byte for byte.

Capture: `nvcc -std=c++17 -x cu probe.cpp -o probe -lcuda && ./probe`.
