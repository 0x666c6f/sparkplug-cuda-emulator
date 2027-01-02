# cg_schedule_orders_07: cooperative-groups fixtures under the emulator's block and warp orders, against a GB10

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

The fixtures are async_reduce, sparse_async_atomic_store, sparse_async_ref, sparse_async_ref_store,
sparse_async_update, sparse_signed_atomic_store, sparse_signed_max_store, sparse_signed_min_store,
sparse_signed_update, sparse_unsigned_ref_and_update, sparse_unsigned_ref_max_update,
sparse_unsigned_ref_min_update, sparse_unsigned_ref_or_update and sparse_unsigned_ref_xor_update. Under every order,
a fixture's stdout has to equal its `gb10.bin`, the bytes its unchanged source printed on a GB10, with exit status 0
and the same stderr. No new capture was needed. These fixtures include `<cuda/atomic>`, so the folder needs libcu++ in
`CUDA_EMULATOR_LIBCUDACXX`, as `tests/cooperative_groups_atomics` does; the installed test builds them against the same
libcu++ folder.

`tickets.cu` is the control, the same source as in `cg_schedule_orders_01` to `_06`. In 8 blocks of 64 threads, the
thread of rank 0 of each tile of 16 takes a ticket with `atomicAdd` on one counter. `cg_schedule_orders_07_control`
requires at least 2 different ticket lists under the 6 orders. CUDA promises no order, so the GB10's result is not a
golden for the control: in GB10 job 2858 the source ran 20 times, all with exit status 0, and gave 13 different
ticket lists (`gb10-tickets-2858.txt`).

`cg_schedule_orders_07_installed` installs the package to a relocated prefix and builds the 14 fixtures and the
control against it with `find_package`. Each fixture has to give its GB10 bytes under the 6 orders, the control has
to differ between them, and the first fixture's output held to the second fixture's capture has to be refused.
