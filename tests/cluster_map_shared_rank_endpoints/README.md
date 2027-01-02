# Noncubic cluster shared-memory rank-mapping endpoints fixture

CPU-first standalone fixture (`cluster_map_shared_rank_endpoints`) and relocated installed-package consumer (`cluster_map_shared_rank_endpoints_installed`) verifying `__cluster_map_shared_rank` at the first (`0`) and last (`size - 1`) valid ranks across 3 noncubic cluster shapes (`1x2x4`, `4x2x1`, `1x3x2`).

## Coverage
- **Exact rank & address semantics:** `__cluster_query_shared_rank`, self-rank pointer identity, distinctness between rank `0` and rank `size - 1`, round-trip mapping back to own rank, `__isClusterShared`, and `__isCtaShared`.
- **Independent local control:** Separate per-block local `__shared__` sentinel (`g_local_only[0]`) verified untouched across all remote endpoint reads.
- **OOB refusal & wrong control:** Out-of-bounds rank `size` aborts cleanly; `--wrong-endpoint-control` fails non-zero.

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block before its summary.
gb10-2688.txt is what GB10 gate 2688 printed for the unchanged file, the same in 5 runs, and the emulator prints it
byte for byte; tests/cluster_schedule_orders_06 holds it to that under 6 block and warp orders. On the GB10 the
control gave exit 1 with the same FAIL lines as the emulator.
The refusal of rank size runs only on the emulator (on a GB10 it is undefined behavior), so --capture and the
nvcc build leave it out and say so in their summary line.
