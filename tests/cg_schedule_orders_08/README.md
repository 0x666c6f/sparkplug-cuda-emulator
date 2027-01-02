# cg_schedule_orders_08: cooperative-groups fixtures with their own setup, under the emulator's block and warp orders

These 11 folders of `tests/cooperative_groups` start differently from those of `cg_schedule_orders_01` to `_07`: a
fixture needs arguments or compile definitions, reads its input from stdin, or its folder holds several fixtures.
This folder runs their 13 fixtures under the 6 orders of `cg_schedule_orders_01`:

- the default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

`FIXTURES` in `orders.py` gives each fixture's source, compile definitions, arguments, stdin and capture:

| Test | Setup | Capture |
|---|---|---|
| `async_copy` | none | `async-copy-gb10.bin` |
| `cluster` | `CUDA_EMU_ENABLE_CLUSTER`, arguments `12 1` (workers, seed) | `cg-cluster-gb10.bin` |
| `coalesced_sync` | none | `gb10.bin` |
| `collectives_fp64` | stdin: the 576 pairs that `check_fp64.py --inputs` prints | `fp64-gb10.bin` |
| `collectives_scans` | none | `scan-gb10.bin` |
| `collectives_reduce_probe11` | none | `reduce_probe11-gb10.bin` |
| `grid_query` | none | `grid-query-gb10.bin` |
| `invoke` | argument `0`, stdin `invoke-masks.bin` | `invoke-gb10.bin` |
| `multiwarp_collectives` | none | `gb10.bin` |
| `multiwarp_sync` | none | `sibling-sync-gb10.bin` |
| `multiwarp_tiles` | none | `multiwarp-gb10.bin` |
| `sparse_partition` | none | `sparse-partition-gb10.bin` |
| `sparse_sync` | none | `sparse-sync-gb10.bin` |

Under every order, a fixture's stdout has to equal its capture, the bytes its unchanged source printed on a GB10, with
exit status 0 and the same stderr. No new capture was needed.

`tickets.cu` is the control, the same source as in `cg_schedule_orders_01` to `_07`. In 8 blocks of 64 threads, the
thread of rank 0 of each tile of 16 takes a ticket with `atomicAdd` on one counter. `cg_schedule_orders_08_control`
requires at least 2 different ticket lists under the 6 orders. CUDA promises no order, so the GB10's result is not a
golden for the control: in GB10 job 2858 the source ran 20 times, all with exit status 0, and gave 13 different
ticket lists (`gb10-tickets-2858.txt`).

`cg_schedule_orders_08_installed` installs the package to a relocated prefix and builds the 13 fixtures and the
control against it with `find_package`, from their sources in place so that headers beside them are found. Each
fixture has to give its GB10 bytes under the 6 orders, the control has to differ between them, and coalesced_sync's
output held to multiwarp_collectives' capture has to be refused.
