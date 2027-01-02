# Loops that wait, from inline PTX

One lane of warp 0 waits in a plain loop, with no `__nanosleep`, for a word that a lane of warp 1 sets. It waits by one of eight forms:

| Form | Instruction |
|---|---|
| 0 | `ld.relaxed.gpu.global.u32` |
| 1 | `ld.acquire.gpu.global.u32` |
| 2 | `ld.relaxed.sys.global.u64` |
| 3 | `ld.acquire.cta.shared.u32` |
| 4 | `atom.global.or.b32` with 0 |
| 5 | `atom.global.add.u32` with 0 |
| 6 | `atom.global.cas.b32` 1 → 1 (it fails until the word is 1) |
| 7 | `atom.shared.max.u32` with 0 |

On a GB10 each ends with out = 42: CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2465, two runs, `gb10.txt`.

The emulator runs one warp until it waits. A lane that loads the same word again and again, and finds the same there, has to give the others their turn (`emu::polled`). Generic loads and `nv_atomics` did. The ordered loads of `.global` and `.shared` (`emu/ptx_mem_order.h`) and the plain scalar atomics (`emu/ptx_atom_scalar.h`) did not, so warp 1 never ran, and each of the eight forms hung: on main before this change all eight runs were killed after 20 s. Now an ordered load is such a load, and so is an atom that leaves the word as it was: add or xor with 0, an and/or that changes no bit, exch, min, max, inc or dec with the same value, and a cas that fails or writes what was there. That is the rule of `emu::nv_atomics`.

| Test | What |
|---|---|
| `inline_ptx_spin_waits` | the eight forms in the orders legacy, descending and interleaved:3 each end with the 42 of the GB10 |
| `inline_ptx_spin_waits_never` | with nobody to set the word, a load and an atom each stop with "what they wait for never comes". The emulator's bound is a count of turns, not a time, so a real hang is caught the same way on a busy machine |
| `inline_ptx_spin_waits_faults` | each turn taken out again (ordered load, atom, failed cas): its forms do not end, and are stopped by 5 s of processor time |

Each run has a limit in processor time, which does not grow with the load of the machine. A synthetic CPU test of the emulator's scheduling: it holds the results and that the waits end, and claims nothing about a device's order or timing.
