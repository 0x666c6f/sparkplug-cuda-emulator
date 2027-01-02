# Every rank to every rank in a 12-block cluster

In 2 clusters of 12 blocks, every block maps the first and the last byte of its 200 bytes of dynamic shared memory to all 12 ranks with `__cluster_map_shared_rank`. For each of the 576 mappings it records one word holding:
- the queried rank;
- `__isClusterShared` and `__isCtaShared`;
- whether mapping back to its own rank gives the original pointer;
- whether a hop to rank t+1 and back gives the same pointer;
- the byte read through the pointer.

**Control (`--wrong-rank`):** it maps to t+1 where it means t, and all 576 mappings then differ.

GB10: sm_121a emits `mapa`, `isspacep` and `ld.shared::cluster.b8`. Gate 2318 gave `gb10-2318.txt`. `check.cpp` builds unchanged for both sides.
