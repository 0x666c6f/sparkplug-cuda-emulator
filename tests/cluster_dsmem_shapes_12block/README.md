# Cluster queries and peer loads in four 12-block shapes

Clusters of 6x2x1, 3x4x1, 2x3x2 and 1x4x3 blocks, each launched as 2 clusters side by side in x: 96 blocks in all, the non-portable size a GB10 runs once the kernel allows it.

Each block records:
- `__clusterRelativeBlockRank`, `__clusterRelativeBlockIdx`, `__clusterIdx`, `__clusterDim`, `__clusterGridDimInClusters` and `__clusterSizeInBlocks`;
- the word it loads through `__cluster_map_shared_rank` from its neighbour at (x+1, y, z+1), wrapped in the cluster, with CUDA's rank x + dim.x·(y + dim.y·z);
- `__cluster_query_shared_rank` of that pointer.

That is 1,536 fields in all.

**Control (`--swapped`):** it computes the rank with x and y swapped, and 56 of the 96 peers then move. GB10 gate 2318 gave the records of both modes in `gb10-2318.txt`.

`check.cpp` builds unchanged with nvcc for sm_121a, and with the host compiler for the emulator.
