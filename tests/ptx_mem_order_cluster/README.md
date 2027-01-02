# Memory-ordered ld/st of .cluster scope

`tools/inline_ptx.py` lowers `ld`/`st` with `.relaxed`, `.acquire`, `.release` or
`.volatile` semantics and `.cluster` scope like `.gpu`: the emulator keeps every
block of a cluster in one address space, so the same sequentially consistent
access is a valid implementation of the weaker cluster order. The 44
`shared::cluster` forms (distributed shared memory) are not part of this change.

| Test | What it checks |
|---|---|
| `inline_ptx_mem_order_cluster` | the 132 forms of `forms.py`, 32 lanes each, in 3 schedules, equal the bytes a GB10 wrote (`gb10.txt`) |
| `inline_ptx_mem_order_cluster_handoff` | a release/acquire flag handoff between the two blocks of a cluster equals the GB10 |
| `inline_ptx_mem_order_cluster_hinted` | the 1,276 hinted spellings of the 44 global bases (`hinted.txt`) each lower to the code of their base, `.L2::cache_hint` ones also reading their policy operand |
| `inline_ptx_mem_order_cluster_faults` | removing `.cluster` from the translator, or flipping a bit in ordered loads or stores, is caught |

`gb10.txt` holds SHA-256 digests of what the same `replay.cu` printed on a GB10
(two equal runs). `check.py digests` rewrites it from a new GB10 output.
