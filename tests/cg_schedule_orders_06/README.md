# cg_schedule_orders_06: cooperative-groups fixtures under the emulator's block and warp orders, against a GB10

The replays in `tests/cooperative_groups` run their fixture under three orders, each with the same block and warp
order (ascending, descending, seeded:17). This folder runs 14 of them under the 6 orders of the cluster lane's
`cluster_schedule_orders` folders, which add the default, different block and warp orders and the interleaved warp
orders:

- the default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

The fixtures are sparse_scan_wrap, sparse_signed_wide_exclusive_add, sparse_signed_wide_exclusive_add_borrow,
sparse_signed_wide_exclusive_add_boundary, sparse_signed_wide_exclusive_add_cancel,
sparse_signed_wide_exclusive_add_nine, sparse_signed_wide_exclusive_and,
sparse_signed_wide_exclusive_max_progression, sparse_signed_wide_exclusive_min_transition,
sparse_signed_wide_exclusive_or, sparse_signed_wide_exclusive_xor, sparse_signed_wide_inclusive_max_equal_low,
sparse_signed_wide_inclusive_min_equal_low and sparse_signed_wide_inclusive_xor. Under every order, a fixture's
stdout has to equal its `gb10.bin`, the bytes its unchanged source printed on a GB10, with exit status 0 and the
same stderr. No new capture was needed.

`tickets.cu` is the control, the same source as in `cg_schedule_orders_01` to `_05`. In 8 blocks of 64 threads, the
thread of rank 0 of each tile of 16 takes a ticket with `atomicAdd` on one counter. `cg_schedule_orders_06_control`
requires at least 2 different ticket lists under the 6 orders. CUDA promises no order, so the GB10's result is not a
golden for the control: in GB10 job 2858 the source ran 20 times, all with exit status 0, and gave 13 different
ticket lists (`gb10-tickets-2858.txt`).

`cg_schedule_orders_06_installed` installs the package to a relocated prefix and builds the 14 fixtures and the
control against it with `find_package`. Each fixture has to give its GB10 bytes under the 6 orders, the control has
to differ between them, and the first fixture's output held to the second fixture's capture has to be refused.
