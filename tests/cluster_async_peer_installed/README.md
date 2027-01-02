# cluster_async_peer_installed: the async-copy peer read of cluster_async_peer from a relocated install

`tests/cluster_async_peer` checks a cluster peer reading distributed shared memory after `__pipeline_memcpy_async`,
`__pipeline_commit`, `__pipeline_wait_prior(0)` and the cluster barrier: 4 layouts under 4 block and warp orders (16
launches, 5,376 bytes), two fault controls, and a `cuda_emulator::races` build whose 64 launches stop with the expected
messages. Until now it ran only in the build tree.

- `cluster_async_peer_installed` installs the build, moves the package, builds the unchanged `check.cpp` against it as a
  plain consumer and as a `cuda_emulator::races` consumer, deletes the consumer source and build trees, and requires
  both PASS lines.
- `cluster_async_peer_installed_wrong_rank` builds the same source with `CLUSTER_ASYNC_PEER_HOP=2`, so each block reads
  rank + 2 instead of its next rank. All 16 launches have to fail the defined reference (exit 1). The macro defaults to
  1, so the in-tree tests are unchanged.

This is a CPU check of the emulator against CUDA's defined semantics. The fixture has no GB10 capture, because its faulty
modes are undefined on a device.
