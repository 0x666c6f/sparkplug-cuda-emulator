# Pipeline forms, block tile memory and the tile conversion operator

Two blocks of 64 threads, each two `thread_block_tile<32>`, run five CUDA 13.5 names that no other fixture calls:

- `this_thread_block(block_tile_memory<64>&)`. On sm_80 and later CUDA keeps the scratch of multi-warp tiles in reserved
  shared memory, so `block_tile_memory` holds no bytes: size 8 and alignment 8, for every maximum block size.
- `operator thread_block_tile<32>()` of a tile, called by name, and the same conversion done implicitly for a 16-thread
  tile of a 32-thread tile. Each thread records rank and meta group of both, two shuffles, a ballot and an `any`.
- The deprecated `memcpy_async(group, dst, dstCount, src, srcCount, pipeline&)`, `wait_prior<N>(group, pipeline&)`
  and `wait(group, pipeline&, stage)`. Each tile copies 37 of 41 `int`s, 50 of 64 `int`s and 23 of 30 `short`s into
  shared memory in three batches, and other lanes read each batch after `wait_prior<1>`, `wait(tile, pipe, 2)` and
  `wait_prior<0>`. `pipeline::wait(2)` with three batches committed waits for all but the last one, as CUDA's does.

`check.py` derives all 4,688 bytes independently.

## GB10 results

Spark A gpuq job 2509 compiled `fixture.cu` with CUDA 13.5.79 (`nvcc -O3 -std=c++17 -arch=sm_121a -x cu`; nvcc warns
that the pipeline forms are deprecated). `gb10.bin` (SHA-256
`a2ff273ca1efad5bea0df452a22d1c803b0bc433cdb10c68be335c77967dc0c8`) equals the oracle, and a second run gave the same
bytes. A 16-thread tile of a 32-thread tile has meta group size 2 and its rank within that tile.

`cg_pipeline_forms_gb10` replays it in ascending, descending and seeded:17 orders, and runs the CPU build that reads the
second batch without the wait before it (`fixture early-read`), whose bytes must then differ.

## Installed replay

Configure this directory as a standalone CMake project with `CMAKE_PREFIX_PATH` set to an installed emulator prefix,
build it and run CTest.
