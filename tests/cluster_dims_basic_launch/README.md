# cluster_dims_basic_launch: cudaLaunchKernel of __cluster_dims__ kernels, against a GB10

`check.cpp` is one source for nvcc (`-x cu`, sm_121a) and for the emulator. Six kernels declare their cluster with
`__cluster_dims__`: (2,1,1), (2,2,1), (2,2,2), (8,1,1) and twice (3,4,1), one with
cudaFuncAttributeNonPortableClusterSizeAllowed. Each is launched with `cudaLaunchKernel` (the template of
cuda_runtime.h), which has no cluster argument: the cluster comes from the kernel. Every block writes a word to its
shared memory, waits on the cluster barrier, reads the word of the next rank through `__cluster_map_shared_rank`,
and writes its rank, cluster size, `__clusterDim`, `__clusterRelativeBlockIdx`, `__clusterIdx` and the peer's word.

`gb10-2453-CASE.txt` is the `--capture` output of GB10 gate job 2453 (CUDA 13.5) for this source. Job 2448, on an
earlier revision, gave the same lines. On a GB10 the 5 shapes run. More than 8 blocks without the attribute, and
grids of partial clusters (3 blocks for (2,1,1), 4x3 for (2,2,1)), are refused with 912
(cudaErrorInvalidClusterSize), which cudaGetLastError then returns once. Before, the emulator refused every such
kernel with cudaErrorNotSupported.

Each `cluster_dims_basic_launch_CASE` test requires the case's lines. A case that runs has to fail its
`--wrong-peer` control (reading rank + 2) as on the GB10, and a refused case has to stay refused. For every case the
comparison has to find a changed launch status. `cluster_dims_basic_launch_installed` replays all 8 from a relocated
install.
