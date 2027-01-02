# cluster_dsmem_5x1x2_zpartner: DSMEM payloads in a non-portable 5x1x2 cluster (GB10 gpuq job 4340)

**The missing row.** No fixture exchanges payload in a non-portable asymmetric 3D cluster whose x is not a power of two.
- The only GB10 evidence for 5x1x2 is `place 10x3x2 by 5x1x2` in `tests/cluster/gb10.json`. It covers rank, coordinates and the pointer functions, with no payload.
- `tests/cluster_dsmem_range` round-trips its ranks on the CPU only.

**Shape and ranks.** The grid is 10x2x2, with 32 threads and 256 B of dynamic shared memory per block, giving 4 clusters of 5x1x2. Each cluster has 10 ranks, numbered `rank = x + 5 * z`. The kernel needs `cudaFuncAttributeNonPortableClusterSizeAllowed`.

**Payload and guards.** The block number is `b = x + 10 * (y + 2 * z)`. Each block:
- fills its 64 shared words with `guard_word(b, w) = 0xA5000000 | b << 12 | w`, except words 16..23, which hold `src_word(b, i) = 0x5C000000 | b << 12 | 0x100 * (i + 1) | i`;
- after a cluster barrier, stores `store_word(b, i) = 0xE2000000 | b << 12 | 0x300 * (i + 1) | i` into words 8..15 of its z-plane partner, rank `(r + 5) % 10` (that is rel `(x, 0, z ^ 1)`);
- loads the source words of rank `(r + 1) % 10`.

**The record** has 88 words per block, 3,520 in total:
- rank, rel x/y/z and size;
- the target rank, with what `__cluster_query_shared_rank`, `__isClusterShared` and `__isCtaShared` say of its address, and whether it maps back;
- the source rank, queried the same way, with its map-back;
- the cluster index x/y;
- the 8 loaded words;
- its own 64 words after the second barrier: guards, the 8 words stored by its partner, and its own source words.

`check.cpp` holds every word to CUDA's x-major order and this routing.

**Wrong-peer control (`--wrong-peer`).** Stores go to `(r + 4) % 10` and loads come from `(r + 2) % 10`. 752 of the 3,520 words then differ, in all 40 blocks, and the program exits 1.

**GB10 capture: gpuq job 4340** (`gb10.txt`). It ran `probe.cu` with the unchanged `check.cpp` (sha256 `de23477d…`), each mode twice, in its own process.
- The non-portable launch was accepted.
- Both `--capture` runs exit 0: on the device, every word equals CUDA's x-major ranks, the routing, the payload tags and the guards. Both repetitions are identical.
- Both `--wrong-peer` runs exit 1 with 752 of 3,520 words off, identical between repetitions.
- `gb10.txt` keeps repetition 0 of each mode: 40 + 40 complete records of 88 words.
- An earlier job, 4339, lost the tail of each run, because `_Exit` skipped the stdio flush; `probe.cu` now flushes first. That job is not used here.

**Tests:**
- `cluster_dsmem_5x1x2_zpartner` checks the reference.
- `cluster_dsmem_5x1x2_zpartner_gb10` runs `gb10.py` under the 6 block and warp orders of `tests/cluster_schedule_orders/orders.py`. The emulator has to print exactly the GB10's 40 right and 40 wrong-peer records, with the same exit statuses and FAIL count. The GB10's wrong-peer records have to differ from the right ones in all 40 blocks.
- `cluster_dsmem_5x1x2_zpartner_installed` installs and moves the package and builds the unchanged `check.cpp` against it alone. It then runs `gb10.py` on the relocated binary and `gb10.txt`, refuses a copy with one changed word, and pins the SHA-256 of `gb10.txt` and `check.cpp`.

GB10 driver: `gb10-probe --owner <owner> --name cluster-dsmem-5x1x2-zpartner --max-minutes 5 probe.cu`.
