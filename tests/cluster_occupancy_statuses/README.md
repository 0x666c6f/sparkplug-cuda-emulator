# Cluster occupancy queries with scheduling policies and attribute numbers CUDA does not define

`check.cpp` asks `cudaOccupancyMaxPotentialClusterSize` and `cudaOccupancyMaxActiveClusters` for a kernel without and
with `__cluster_dims__(2, 1, 1)`, with the cluster scheduling policy set to each of 0, 1, 2, 3, 4, 7, 255, 2^31 - 1,
2^31 and 2^32 - 1. The policy comes alone, after a cluster attribute and before one. The same queries then use the
launch attribute numbers 15, 19 and 99, which CUDA 13.5's `cudaLaunchAttributeID` does not have. Each line has the
status, the last error after it and the answer (-99: untouched).

`gb10.txt` is the stdout of GB10 gpuq gate 3161 (built and run by `gb10-probe`), twice the same. On the GB10:

- policies 0 to 2 answer as without a policy;
- every other policy, `cudaClusterSchedulingPolicyRubinDsmemLocality` (3) among them, gives `cudaErrorInvalidValue` (1),
  records it for `cudaGetLastError()`, and leaves the answer untouched;
- so do the attribute numbers 15, 19 and 99.

The emulator stopped on all of these before. It now answers as the GB10 does. An attribute that CUDA defines and the
emulator does not have still stops. `--wrong-policy` gives policy 2 where the list says 3: the GB10's output for that
control is `gb10-wrong-policy.txt`, which differs in the policy-3 lines alone, and the emulator prints it too.

A launch with these attributes also gets `cudaErrorInvalidValue` on the GB10 (gpuq gate 3155). `cudaLaunchKernelEx`
of the emulator stops on any refused launch instead (`emu/launch_ex.h`); that rule is not changed here.

Tests: `cluster_occupancy_statuses`, `cluster_occupancy_statuses_control`, `cluster_occupancy_statuses_installed`.
