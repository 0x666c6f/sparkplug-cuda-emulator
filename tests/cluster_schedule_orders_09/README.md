# The last cluster folders under every block and warp order

Each test runs a fixture's own registered command under the 6 orders of `CUDA_EMU_BLOCK_ORDER` and
`CUDA_EMU_WARP_ORDER` (default, ascending/ascending, descending/descending, seeded:5/seeded:7,
seeded:11/interleaved:3, descending/interleaved:1). A fixture has to end with exit 0 and an empty stderr and print
what it prints in the default order under every one of them.

The fixtures already hold their results to GB10 captures in the tree, so none is captured again here:

| Test | Fixture and the GB10 data it compares with |
| --- | --- |
| cluster_schedule_orders_09_geometry_reject | cluster_geometry_reject: tests/cluster/preferred.json, tests/cluster_occupancy/gb10.txt |
| cluster_schedule_orders_09_preferred_fallback | cluster_preferred_fallback: tests/cluster/preferred.json |
| cluster_schedule_orders_09_dims | cluster_dims: tests/cluster_occupancy/gb10.txt |
| cluster_schedule_orders_09_peer_mapping | cluster_peer_mapping: tests/cluster/gb10.json, extra_gb10.txt word for word |
| cluster_schedule_orders_09_geometry_fixed | cluster_geometry_fixed: its gb10.txt, tests/cluster_occupancy/gb10.txt |
| cluster_schedule_orders_09_mode_job170 | cluster_mode_job170: tests/cluster_occupancy/gb10.txt |
| cluster_schedule_orders_09_occupancy_replay | cluster_occupancy/check.py: the probe's stdout byte for byte against gb10.txt |
| cluster_schedule_orders_09_mode_installed | cluster_mode_installed/check.py: a relocated install against tests/cluster/launches.txt |
| cluster_schedule_orders_09_dsmem_range | cluster_dsmem_range: emulator-only checks of multicast targets and address round trips |
| cluster_schedule_orders_09_dsmem_bounds | cluster_dsmem_bounds: emulator-only refusals (undefined behavior on a GB10) |

`cluster_schedule_orders_09_control` runs the atomicAdd ticket control of `cluster_schedule_orders_02`: its results
have to differ between the orders, so a harness that did not set them would fail. `cluster_schedule_orders_09_installed`
builds the 7 single-file fixtures and the control against a relocated install and runs them the same way.

The three driver_cluster_*_installed folders make driver occupancy queries and launch no kernel, so they have no
order to vary; their reason is kept with the rank-1 list.
