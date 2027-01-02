# Coalesced group sync

Each of 64 blocks keeps the lanes of one mask (all 32 lanes in block 0, lane 0 always present) and forms
`cg::coalesced_threads()`. Each member writes a shared word, calls `group.sync()`, and reads the word of the member at
the mirrored rank; a second round reads the next rank. Each lane writes four little-endian 32-bit words: rank and size,
the two reads, and `num_threads()`. Lanes outside the mask write `0xdeadbeef`. `check.py` derives all 32,768 bytes
independently.

## GB10 results

Spark A gpuq job 2473 compiled `fixture.cu` with CUDA 13.5.79 (`nvcc -O3 -std=c++17 -arch=sm_121a -x cu`).
`gb10.bin` (SHA-256 `97e6a12343cb32b2cb4f74efd54ab139ffaa00f62ed96560ba42affd43d464e2`) equals the oracle, and a
second run gave the same bytes.

`cg_coalesced_sync_gb10` replays it in ascending, descending and seeded:17 orders, and runs the CPU build without the
two syncs (`fixture skip-sync`), whose reads must then differ.

## Installed replay

Configure this directory as a standalone CMake project with `CMAKE_PREFIX_PATH` set to an installed emulator prefix,
build it and run CTest.
