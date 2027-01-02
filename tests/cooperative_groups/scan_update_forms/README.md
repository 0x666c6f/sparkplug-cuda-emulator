# Scan updates into atomics

Four blocks of 64 threads call all eight CUDA 13.5 overloads of `inclusive_scan_update` and `exclusive_scan_update`:
into a `cuda::atomic<T, cuda::thread_scope_device>&` and a `const cuda::atomic_ref<T, cuda::thread_scope_device>&`,
each with an operator and with the default sum. The groups are a 32-thread tile (block 0), four 8-thread tiles
(block 1) and the coalesced groups of masks `0xa5f00f5a` and `0x80000001` (blocks 2 and 3). The operators cover each
way CUDA updates the destination: `fetch_add` (`plus` and the default sum of `int`, `unsigned` and `long long`),
`fetch_max` (`greater<unsigned>`), `fetch_xor` (`bit_xor<unsigned>`) and the compare-exchange loop (a signed minimum of
`long long` that is not `cg::less`).

Each group's lanes record rank, size and group, and the eight results. After the block meets, threads of the other warp
read every destination. Block 1 scans in its second warp and the others in their first, so a read without the block
sync sees a destination before its update whichever warp runs first. `check.py` derives all 5,912 bytes independently.

Multi-warp tiles (`thread_block_tile<64>` and wider) are refused at compile time, as the emulator has no multi-warp scan
yet.

The fixture includes `<cuda/atomic>`: configure the standalone project with CUDA_EMULATOR_LIBCUDACXX set to a libcu++
include directory, such as `include/cccl` of a CUDA toolkit, and CMAKE_PREFIX_PATH set to an installed emulator.

## GB10 results

Spark A gpuq job 2602 compiled `fixture.cu` with CUDA 13.5.79 (`nvcc -O3 -std=c++17 -arch=sm_121a -x cu`).
`gb10.bin` (SHA-256 `cbaa4780a07e8dc9562ec4f4f641431d0dcaca45d15ac4e9fcaf3e9049975057`) equals the oracle, and a
second run gave the same bytes.

`cg_scan_update_forms_gb10` replays it in ascending, descending and seeded:17 orders, and runs the CPU build that reads
the destinations without the block sync (`fixture early-read`), whose bytes must then differ.
