# cluster_schedule_orders_10: dsmem_ptx_engine under the emulator's block and warp orders, against a GB10

`tests/dsmem_ptx_engine` (plain `ld`, `st`, `atom` and `red` of `.shared::cluster` on `mapa` addresses, 2 clusters of 4
blocks) came to main after the rank-1 list of batches 01-09, and no test ran it under another `CUDA_EMU_BLOCK_ORDER` or
`CUDA_EMU_WARP_ORDER`. Here it runs under 6 orders:

- the default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

Under every order its stdout has to have the SHA-256 in `gb10.json`, with exit status 0 and an empty stderr, both for the
plain run (`tests/dsmem_ptx_engine/gb10.txt`) and for `--wrong-rank`. Both digests are those of GB10 gpuq gate 2873 (5
identical plain runs, 1 wrong-rank run), whose frozen source is the committed `check.cpp` byte for byte (its SHA-256 is in
`gb10.json`). The wrong-rank digest was not in the tree before; `dsmem_ptx_engine_control` only checks which lines
change. On a mismatch the test prints `GB10 mismatch: expected=<sha256> observed=<sha256>`.

`cluster_schedule_orders_10_control` runs `cluster_schedule_orders_09`'s ticket kernel, whose results have to differ
between the orders, so the orders take effect in this build. `cluster_schedule_orders_10_installed` builds the fixture
and that control against a relocated install and runs them the same way.
