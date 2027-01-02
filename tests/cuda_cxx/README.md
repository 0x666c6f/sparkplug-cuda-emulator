# CUDA's C++ runtime

`<cuda/launch>`, `<cuda/stream>`, `<cuda/devices>`, `<cuda/buffer>` and what belongs to them are part of libcu++ and work on the driver. [docs/CCCL.md](../../docs/CCCL.md) says how a program with them is built. CTest runs `check.py` with the
headers of `tests/cccl_headers/cccl-3.5.0.tar.xz`, which has the CUB that `<cuda/buffer>` needs, so also in hosted CI, or with the `include/cccl` of a toolkit that `CUDA_EMULATOR_LIBCUDACXX` names.

| Part | What it holds |
|---|---|
| `replay` | [program.cu](program.cu) prints the 30 lines of a GB10, with the blocks in two orders: device attributes, stream priorities, ten launches with a digest of all that their kernels wrote, work taken from blocks that had not started in one, two and three dimensions, four launches that throw, events, buffers, copies and calls of the host |
| `replay`, too | [sync.cu](sync.cu) prints its 16 lines: every function of `cuda::atomic` and `cuda::atomic_ref` on ten types with NaNs and the ends of each, in the scopes of a block, the device and the system and in all orders; words that 5,120 threads update; `wait` and `notify_all`; a lock and loops that look at a word until it changes; `cuda::pipeline`, `cuda::latch` and `cuda::counting_semaphore` |
| `faults` | Six changes of the emulator that must show, such as one functor for all threads, a block that does not know its cluster, and a block that is taken and lost |
| `stops` | Two launches that the emulator does not have |

One GB10 (`sm_121a`, CUDA 13.5) gave [program.gb10.txt](program.gb10.txt) and [sync.gb10.txt](sync.gb10.txt) on 30 December 2026, three times the same. For `sync.cu` replace the name:

```sh
nvcc -O2 -std=c++17 -I/usr/local/cuda-13.5/include/cccl -gencode arch=compute_121a,code=sm_121a program.cu -o program && ./program
```

**Without a current context** a GB10 answers 39 driver functions that get a stream, an event or memory of a context, such as `cuStreamGetPriority`, `cuEventRecord` and `cuMemcpyAsync`. libcu++ relies on it. The emulator's own functions want a current context,
so [driver_api.h](../../emu/include/cuda/__driver/driver_api.h) makes the device's current for the call.
