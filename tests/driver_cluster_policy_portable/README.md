# Cluster scheduling policy and portable cluster size mode in the Driver API

`probe.cpp` uses CUDA 13.5's own `cuda.h` names: `CUclusterSchedulingPolicy` (`_enum`) with
`CU_CLUSTER_SCHEDULING_POLICY_DEFAULT`, `_SPREAD`, `_LOAD_BALANCING` and `_RUBIN_DSMEM_LOCALITY`;
`CUlaunchAttributePortableClusterMode` (`_enum`) with `CU_LAUNCH_PORTABLE_CLUSTER_MODE_DEFAULT`, `_REQUIRE_PORTABLE`
and `_ALLOW_NON_PORTABLE`; `CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE`; and the kernel-node names
`CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION` and `CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE`.
It prints their values, `cuFuncSetAttribute`/`cuFuncGetAttribute` of the policy, `cuLaunchKernelEx` with every
policy and every portable mode (cluster widths 8, 16 and none, with the non-portable function attribute off and on),
and `cuGraphKernelNodeSetAttribute`/`GetAttribute` with the two kernel-node names.

`gb10.txt` is its stdout on a GB10 (driver 580.196.07), gpuq gate 2812, 3 runs with one output, built unchanged with
g++ against CUDA 13.5's `cuda.h` and libcuda. What the GB10 does:

- A launch with a scheduling policy above `LOAD_BALANCING` (so `RUBIN_DSMEM_LOCALITY` too) or below 0 is
  `CUDA_ERROR_INVALID_VALUE`, with or without a cluster; the function attribute refuses the same values.
- A launch with `CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE` is `CUDA_ERROR_INVALID_VALUE` for every mode, valid
  or not, before the cluster's size is looked at (width 16 gives 1 with it, 912 without it).
- The kernel-node names set and read back the cluster dimension and every policy value, 3 included.

Tests: `driver_cluster_policy_portable` (the probe's stdout is `gb10.txt` byte for byte),
`driver_cluster_policy_portable_control` (the comparison rejects the emulator's answers before this change: policies
3, 4 and -1 taken and attribute 17 ignored) and `driver_cluster_policy_portable_installed` (the probe built against a
relocated install). The probe does not launch the graph: the emulator does not run a graph's kernel nodes yet
(EMU-GRAPH-KERNEL-NODE-EXEC-01); on the GB10 that graph launched and synchronized with 0 (gate 2807).

`CU_KERNEL_NODE_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION` needs `CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION`, which
comes with tests/cluster_driver_preferred_dim.
