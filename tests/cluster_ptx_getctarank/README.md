# cluster_ptx_getctarank: getctarank through CUDA's own <cuda/ptx>, against a GB10

`both.cu` is the unchanged program of the cluster probe (special registers, cluster barrier, a peer's word through
`__cluster_map_shared_rank`, `cuda::ptx::getctarank` of the peer address and of the block's own address, `elect_sync`,
`__cluster_query_shared_rank`) over 9 cluster geometries, 4,864 threads. nvcc builds it for a GB10; on the emulator
it is built behind `-include nvcc.h` and translated by tools/inline_ptx.py, as `check.py` does.

CCCL's `getctarank` passes `__cvta_generic_to_shared(p)` to `getctarank.shared::cluster.u32`. On the emulator that word
is the lower half of the host address, the form that `ld.shared::cluster` already takes (emu::bulk::window). The
32-bit `getctarank` and `mapa` now take it too, besides the window word of a GB10 (rank * 2^24 + offset); before, they
stopped for every such address.

`gb10.json` holds what GB10 gate 2411 wrote (CUDA 13.5, sm_121a), byte-identical to the earlier gate 2252. `both.cu`
sets 21 of the 24 words of each thread; the other 3 keep each side's fill (0xEFEFEFEF from cudaMemset on the GB10,
0xDEADBEEF on the emulator). The replay compares the 21 words of every record by SHA-256, requires the emulator's
fill in the 3 others, and has to find a changed field 17. `controls.cu`: a global address and the window word of
rank 2 in a cluster of 2 have to stop with the getctarank diagnostic, and the window word of rank 1 has to give 1.
