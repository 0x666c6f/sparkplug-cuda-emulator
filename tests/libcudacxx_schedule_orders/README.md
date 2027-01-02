# libcu++ concurrency under the emulator's schedule orders

`orders.py` builds a kernel that calls libcu++ once, by the steps of docs/CCCL.md, and runs it under 6 pairs of `CUDA_EMU_BLOCK_ORDER` and `CUDA_EMU_WARP_ORDER` ([docs/CUDA_SCOPE.md](../../docs/CUDA_SCOPE.md#adversarial-scheduling-and-byte-comparison)): unset, ascending, descending, `seeded:5`/`seeded:7`, `seeded:11`/`interleaved:3` and descending/`interleaved:1`. Under each one the program has to exit with 0, its answers have to be those of the GB10 in the fixture's gb10.txt, and its bytes those of the default order.

| Fixture | What it holds | GB10 |
|---|---|---|
| [libcudacxx_barrier](../libcudacxx_barrier/README.md) | `cuda::std::barrier` with a completion function, `arrive_and_drop` | gate 2360 |
| [libcudacxx_latch](../libcudacxx_latch/README.md) | `cuda::std::latch`: `count_down`, `wait`, `arrive_and_wait`, `try_wait` | gate 2360 |
| [libcudacxx_semaphore](../libcudacxx_semaphore/README.md) | `cuda::std::counting_semaphore<4>` and `binary_semaphore` | gate 2365 |
| [atomic](atomic/atomic.cu) | `cuda::std::atomic`, `cuda::atomic`, `cuda::std::atomic_ref`, `cuda::atomic_ref` and `cuda::std::atomic_flag` at block and device scope: add, and, or, xor, min, max, exchange, weak and strong compare-exchange, tickets | gate 2853 |
| [cuda_barrier](cuda_barrier/barrier.cu) | `cuda::barrier<thread_scope_block>` in shared memory, with and without a completion function: `arrive_and_wait`, `arrive` and `wait` of its token, `arrive(2)`, `wait_parity`, `arrive_and_drop` | gate 2853 |
| [pipeline](pipeline/pipeline.cu) | `cuda::pipeline` of a block with 2 stages whose producer and consumer warps are apart, and of each thread, with `cuda::memcpy_async` and `pipeline_consumer_wait_prior` | gate 2853 |

The three new ones give the same words in any order of threads and blocks; their check.py also holds every word to what C++ says. On a GB10 each ran twice with the same bytes (CUDA 13.5, V13.5.79, `nvcc -O3 -std=c++17 -arch=sm_121a`, then `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`).

- **Controls of the fixtures:** `-DFAULT_NEW_VALUE` takes the result of `fetch_add` for the new value, `-DFAULT_NO_COMPLETION` leaves out the completion of one phase, and `-DFAULT_STAGE` lets the consumers read the other stage. Each misses.
- **Control of the orders:** in [ticket](ticket/ticket.cu) each block draws a ticket of the device with `cuda::atomic_ref`, and the first lane of each warp one of its block. Which gets which depends on the order they ran in. The control requires 6 different answers, all of them tickets, of which at least one is not what the GB10 drew (gate 2853). It gives 6 different ones, none that of the GB10, so the orders do reach libcu++'s atomics.

CTest: `libcudacxx_schedule_orders_barrier`, `libcudacxx_schedule_orders_latch`, `libcudacxx_schedule_orders_semaphore`, `libcudacxx_schedule_orders_atomic`, `libcudacxx_schedule_orders_cuda_barrier` and `libcudacxx_schedule_orders_pipeline` run the fixtures under the orders; `libcudacxx_schedule_orders_atomic_faults`, `libcudacxx_schedule_orders_cuda_barrier_faults` and `libcudacxx_schedule_orders_pipeline_faults` build them with their control through `tests/libcudacxx_replay.py` and require that it misses; `libcudacxx_schedule_orders_control` is the ticket; `libcudacxx_schedule_orders_installed` runs the pipeline under the orders from the package of a build that was moved.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
