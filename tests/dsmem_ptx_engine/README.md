# Plain ld, st, atom and red of .shared::cluster

`check.cpp` exercises distributed shared memory through `mapa.shared::cluster.u32` addresses in 2 clusters of 4
blocks of 32 threads:

- loads from rank r+1: u8, s8, u16, s16, u32, u64, v2.u32 and v4.u32;
- stores to rank r+2: u8, u16, u32, u64 and v4.u32;
- atom on rank r+3: add.u32/.s32, min and max .u32/.s32, inc.u32, dec.u32, and/or/xor/exch/cas .b32, add.u64, min and
  max .u64/.s64, and/or/xor/exch/cas .b64, each thread on slots of its own, so every old value is fixed;
- red on rank 0: the same 11 32-bit forms and add.u64 by every thread of the cluster on one counter each, and the
  other 7 64-bit forms on a slot of each thread.

It prints every thread's loads and old values and every block's 20 KiB of shared memory. nvcc builds the inline PTX
for a GB10. The emulator builds the same steps on `emu/ptx_dsmem.h`, the engine that the inline-PTX translator will call
for these forms (its table entries are lane 5's: EMU-DSMEM-INLINE-PTX-01 translator handoff in the shared backlog).

`gb10.txt` is the stdout of GB10 gpuq gate 2873 for the unchanged file, 5 runs with one output; the emulator prints it
byte for byte. With `--wrong-rank` the loads come from rank r+3: the GB10 and the emulator again print the same
bytes, and `dsmem_ptx_engine_control` checks that this changes thread records and nothing else.

What the first capture (gate 2869) showed: when the 32 threads of a warp aim a 64-bit `red.shared::cluster` `min`, `or`
or `xor` at one word of another block, the GB10 keeps only some of the contributions (the same ones in every run);
`add.u64`, every 32-bit form and every thread on a word of its own keep all of them. ptxas 13.5 lowers these reds
to `ATOM.E.*.64` with an `ATOMS.CAST.SPIN.64` path. The emulator keeps every contribution, as PTX defines `red`, so this
test does not aim those 7 forms at one word.

Tests: `dsmem_ptx_engine`, `dsmem_ptx_engine_control`, `dsmem_ptx_engine_installed` (built against a relocated install).
