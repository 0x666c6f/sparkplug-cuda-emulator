# cluster_driver_preferred_dim: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION, against a GB10

`probe.cpp` is unchanged Driver API source: an empty kernel of a PTX module, once with
CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED. It passes 20 launch configurations to
cuOccupancyMaxPotentialClusterSize, cuOccupancyMaxActiveClusters and cuLaunchKernelEx (then cuCtxSynchronize). The
configurations cover a preferred cluster dimension (11) alone, after or before a cluster dimension, of 1 to 3
dimensions, of up to 16 blocks, not a multiple of the cluster, with another z, with a zero, and over grids that are
not whole preferred clusters.

`gb10-2485.txt` is the output of GB10 gate job 2485 (driver 580, CUDA 13.5); two runs gave the same lines. On a GB10
the attribute needs a cluster dimension, blocks in every dimension, multiples of the cluster's in x and y, the
cluster's z, and a grid of whole preferred clusters in x and y. Otherwise all three calls give 912 and leave their
output untouched. It changes no answer: a cluster of 2 stays 8 and 48, also with a preferred 16 for a portable
kernel. Before, emu/include/cuda.h had no attribute 11 and no `preferredClusterDim`, so this source did not compile.
