# Ordered ld and st, and FP16, BF16 and FP32 atom and red, of .shared::cluster

`check.cpp` exercises distributed shared memory through `mapa.shared::cluster.u32` addresses in 2 clusters of 4
blocks of 32 threads:

- loads from rank r+1: `ld.relaxed` and `ld.acquire` `.u32` at `.cta`, `.cluster`, `.gpu` and `.sys`, and u8, s8, b16,
  s16, u64, f64, f32, b128, v2.u32, v4.u32, v2.u64, v4.u16, v4.u8, v2.u8, v2.s8 and v2.s16;
- stores to rank r+2: `st.relaxed` and `st.release` `.u32` at the 4 scopes, and u8, s8, b16, b64, b128, v2.u32,
  v4.u16, v4.u8, v4.u32, v2.u64, v4.b16, v2.b16 and v2.u8;
- a message to rank r+1: a payload with `st.relaxed.cluster`, then a flag with `st.release.cluster`, which the thread
  of the same number there waits for with `ld.acquire.cluster` before it loads the payload;
- `atom` and `red` `.add` with and without an order and a scope: `.noftz.f16`, `.noftz.bf16` and `.f32` on rank r+3,
  `.noftz.f16x2` and `.noftz.bf16x2` on the block's own shared memory (by mapa to its own rank and by the address of
  cvta), 6 forms of each type, on slots of the thread's own that hold zeros, subnormals, the largest numbers,
  infinities and NaNs with payloads, signaling ones too; 4 more on the block's own shared memory;
- counters: every thread of the cluster adds FP16, BF16 and FP32 numbers to counters of rank 0, and the threads of each
  block add pairs to counters of their own, with sums that are exact in any order.

It prints every thread's loads and old values and every block's 12 KiB of shared memory. nvcc builds the inline PTX
for a GB10. The emulator builds the same steps on `emu/ptx_dsmem.h`, the engine that the inline-PTX translator will
call for these forms (its table entries are lane 5's: EMU-DSMEM-INLINE-PTX-01 translator handoff in the shared
backlog).

`gb10.txt` is the stdout of GB10 gpuq gate 3097 (built and run by `gb10-probe`) for the unchanged file: 5 runs, each
a process of its own, with one output. The emulator prints it byte for byte, in Release, in Debug and from a
relocated install. The GB10's outputs for the two controls are in `gb10-controls.txt` by SHA-256, and the emulator
prints those too:

- `--wrong-rank` loads from rank r+3: only the loaded words of the thread records change;
- `--wrong-order` loads the payload of the message before the barrier after which the producer stores it, so it finds
  what was there first: only the payload words change.

## What the emulator refuses, and why

`gb10-refused.txt` holds the lines in which the GB10's output for three more modes differs from `gb10.txt`:

- `--remote-pair`: `red.shared::cluster.add.noftz.f16x2` and `.bf16x2` of (1, 1) on (1, 1) in the shared memory of
  rank r+1. The GB10 gives `78007800` and `7f007f00`, the sums of the two words as integers of 32 bits, where PTX
  defines (2, 2). The first capture, gate 3069, showed the same for every remote pair form of the fixture, atom and red
  with every order and scope (the old values were right; the new ones were the integer sums), and for the
  counters that threads of other blocks shared. ptxas 13.5 builds the remote path as `ATOM.E.ADD.F16x2...`; the block's
  own shared memory goes through `ATOMS.CAST.SPIN` and adds each half as `__hadd` does. `atomicAdd` on `__half2` in
  another block's shared memory does the same (`emu/atomics.h` stops there too).
- `--v8-load`, `--v8-store`: `ld.relaxed.cta.shared::cluster.v8.u8` and `st.release.cluster.shared::cluster.v8.b16`.
  ptxas 13.5 builds them as one `LD.E.U8` and one `ST.E.U16`, an access of element 0 alone: the load gives byte 0 and
  then zeros and copies of it, and the store leaves the other 7 elements as they were.

The emulator stops on each with the reason, and the three tests check that it does and that `gb10-refused.txt` shows
the GB10's behaviour. The 64-bit `red` `min`, `or` and `xor` finding of `tests/dsmem_ptx_engine` does not apply here:
none of these forms is a 64-bit reduction, and the FP16, BF16 and FP32 counters shared by every thread of the cluster
keep all their contributions.

Seen in the same capture: on the GB10 `atom` and `red` `.add.f32` on another block's shared memory keep subnormal
numbers (ptxas names the instruction `ATOM.E.ADD.F32.FTZ.RN`), and a NaN of FP16, BF16 or FP32 comes out as the one
NaN of its type (`7fff`, `7fffffff`), also from signaling NaNs and payloads. The engine adds as `__hadd` and
`__fadd_rn` do.

Tests: `dsmem_ptx_ordered_fp`, `dsmem_ptx_ordered_fp_wrong_rank`, `dsmem_ptx_ordered_fp_wrong_order`,
`dsmem_ptx_ordered_fp_remote_pair`, `dsmem_ptx_ordered_fp_v8_load`, `dsmem_ptx_ordered_fp_v8_store`,
`dsmem_ptx_ordered_fp_installed` (built against a relocated install).
