# ldu: lanes that meet must read one address

PTX ISA 9.5 Section 9.7.10.10 defines `ldu` as a load of read-only data "where the address is guaranteed to be the same across all threads in the warp". A GB10
compiles it to a plain weak load (`LDG.E`, `LDG.E.64`, `LDG.E.128`, `LDG.E.U8`, `LDG.E.U16`, and `LD.E` for generic `ldu`), so on the device a program that
breaks the rule still gets ordinary load results. `emu::uniform_load<N>(out, p, site)` (emu/cuda_emu.h) gives the same bytes and also checks the rule:

- The lanes that meet are those at this site when no lane of the warp can do anything else, as for `__activemask()`. One of them with another address stops.
- An address that is not a weight stops (`check_weight`, as `.nc` does; not in a CCCL build), and so does one that is not a multiple of the size.

tools/inline_ptx.py does not lower `ldu` yet: its entries, and a GB10 replay of all 78 spellings, come next and call this function with one site for each asm
statement. [ldu.cu](ldu.cu) stands in for it: each expansion of `LOAD` is a site of its own, and on the device it is inline PTX.

Ten forms (`ldu.global` u8, u16, u32, u64, f32, f64, v2.u32, v4.u32, v2.u64, and generic `ldu.u32`), one block each. The scenarios:

| | Lanes | Address |
|---|---|---|
| 0 | all 32 | one |
| 1 | the two halves, in two branches (two sites) | one per half |
| 2 | all 32, after they went apart in a branch and met again | one |
| 3 | a warp of 32 and one of 16 (48 threads) | one per warp |
| 4 | all 32, a loop of four | a new one in each turn |
| 5 | all 32 | each lane its own: **stops** |
| 6 | the two halves choose their address in a branch, then load at one site | two: **stops** |
| 7 | all 32 | memory the kernel wrote, no weight: **stops** |

**GB10:** CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2656, two equal runs. [gb10.txt](gb10.txt) has the SHA-256 of what scenarios 0 to 4
wrote. `check.py` also works them out by a rule (each lane gets the bytes at its address, u8 zero-extended), and the GB10 is that rule. The GB10 runs 5 to 7
too and gives ordinary load results, which the emulator does not imitate: they are outside the definition of `ldu`.

| Test | What |
|---|---|
| `ldu_uniform` | scenarios 0 to 4 in 4 orders of the lanes: the bytes of the GB10 |
| `ldu_uniform_stops` | scenarios 5, 6 and 7 stop with their reason, in the same orders |
| `ldu_uniform_faults` | four faults, each caught, with all other scenarios unchanged: lanes that do not compare addresses (5 and 6 end); all lanes at any ldu meet, not those at one site (1 stops); no read-only check (7 ends); the bytes of the next place (0 to 4 unlike the GB10) |

A synthetic CPU test of the emulator's convergence model: it claims nothing about which lanes a GB10 runs together, or about its caches or timing.
