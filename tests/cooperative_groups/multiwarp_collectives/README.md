# Multi-warp tile collectives

Two blocks of 1,024 threads each partition themselves into `thread_block_tile<64>`, `<128>`, `<256>` and `<512>`
in turn. Every tile calls CUDA 13.5's `shfl` of an `unsigned long long` and of an `int`, `any`, `all` and two
`sync` calls between a shared-memory write and a read of a word that another warp of the tile wrote. Odd tiles call
`sync` once more between the rounds, so the tiles of one width only stay in step if each has a barrier of its own.
Each thread then converts its tile to a parent-erased `thread_block_tile<W>` and shuffles once more. Every tile names
one source rank for all its threads, as CUDA's shared-memory exchange expects.

The emulator runs the steps of CUDA's own implementation: one word of warp bits for each width and one 8-byte slot for
each warp of the block, the tile constructor clearing its warps' bits and meeting the parent, and the last warp to
arrive doing the work between the warps.

Each thread writes ten little-endian 32-bit words for each width: thread rank, meta-group rank and size; the two
halves of the 64-bit shuffle; the `int` shuffle; `any`; `all`; the two reads after `sync`; and the two halves of the
erased shuffle. `check.py` derives all 327,680 bytes independently.

## GB10 results

Spark A gpuq job 2471 compiled `fixture.cu` with CUDA 13.5.79 (`nvcc -O3 -std=c++17 -arch=sm_121a -x cu`) and ran it on
the GB10 (driver 580.196.07). `gb10.bin` (SHA-256
`6db782b9e73efc84f75a0e35372d9281a5658922dd5055c9a7e4e2f168d5596e`) equals the oracle, and a second run gave the same
bytes. `any` and `all` return 1 for true. The control run (`fixture control`: every first shuffle source one rank later,
and one more raised predicate) gave SHA-256 `1e7c2afe1896119f4bcf7277345903003a4690f29b930945b7f7664d5e8cc4da`, kept
in `gb10-control.sha256`; the oracle of the control has the same digest.

`cg_multiwarp_collectives_gb10` replays both in ascending, descending and seeded:17 orders. It also runs the CPU build
with the tile syncs made `__syncwarp()` and requires that the reads then differ.

## Installed replay

Configure this directory as a standalone CMake project with `CMAKE_PREFIX_PATH` set to an installed emulator prefix,
build it and run CTest.
