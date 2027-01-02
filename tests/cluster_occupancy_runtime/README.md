# cluster_occupancy_runtime: the cluster occupancy queries of CUDA's cluster samples, against a GB10

`check.cpp` is one source for nvcc (`-x cu`, sm_121a) and for the emulator. It asks
`cudaOccupancyMaxPotentialClusterSize` and `cudaOccupancyMaxActiveClusters` about 320 combinations of block size
(32 to 1024 threads), dynamic shared memory (0 to 101,377 bytes, with and without the 101,376-byte opt-in) and kernel
(portable or with the non-portable attribute), each for 16 cluster shapes from 1 to 16 blocks in 1-D, 2-D and 3-D.
It then asks about launches without a cluster, grids that are not whole clusters, zero dimensions, too many threads,
`__cluster_dims__` kernels, the other launch attributes, a configuration that counts attributes and gives none, and
null outputs, and asks once with the kernel as `(void *)`, as the Programming Guide does. Each line has the status, the last error after the call, and the output (-99: left untouched).

`gb10-2367.txt` is the output of GB10 gate job 2367 (CUDA 13.5, driver 580) for this source; jobs 2355, 2358 and 2361, on earlier
revisions without the `(void *)` query, gave the same other lines.
`replay.py` requires the same runs, exit statuses and lines from the emulator, in the build tree and from a relocated
install, and requires its comparison to find one changed active count. On a GB10 a null configuration crashes the
process; the emulator refuses it with a diagnostic, and the test requires that.

What the GB10 answers (emu/launch_ex.h): a cluster launch has at most 2 blocks on each processor, 1 from 769 threads
or when two blocks with 1,024 bytes reserved each exceed 102,400 bytes, and the 48 processors form 4 groups of 12 with
whole clusters: `4 * (12 * blocks / cluster size)`, 0 above 12 blocks. The potential size is 8, or 12 with the
non-portable attribute, and 0 above 1,024 threads or the kernel's shared memory limit. The model is measured for a
kernel with few registers; the emulator does not know a kernel's registers (as in emu/device_names.h).
