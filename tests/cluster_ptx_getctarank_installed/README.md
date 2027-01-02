# cluster_ptx_getctarank from a relocated install

The same check as `tests/cluster_ptx_getctarank` (#1410), built against an installed and moved emulator package: its
headers (`nvcc.h` and `emu/`) and `libcuda_emulator_sim.a`, with CUDA's own `<cuda/ptx>` and `tools/inline_ptx.py`.
`both.cu`, `controls.cu`, `gb10.json` (GB10 gate 2411) and the comparison come from that folder unchanged; nothing
is captured again.

- `cluster_ptx_getctarank_installed`: the 21 set words of 4,864 records equal gate 2411, and a changed field 17
  (getctarank of the block's own address) and field 16 (of the peer's address) are both found.
- `cluster_ptx_getctarank_installed_controls`: a global address (wrong space) and rank 2 of a cluster of 2 (wrong rank)
  stop with the getctarank diagnostic; the window word of rank 1 gives 1.

With `emu/ptx_inline.h` as before #1410, the installed replay stops with that diagnostic and fails.
