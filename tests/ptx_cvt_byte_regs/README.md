# Integer cvt with an 8-bit type on wider registers (`sm_121a`)

Inline asm has no 8-bit register, so every `cvt` with an `s8` or `u8` source or destination type binds a 16-, 32- or 64-bit register. This test covers all **288** register shapes `ptxas sm_121a` accepts for the **45** integer-to-integer `cvt[.sat]` forms with an 8-bit type: each register at least as wide as its type. Before this change `tools/inline_ptx.py` lowered 47 of them and refused 241.

GB10 rule, the same for all 288 shapes:

- The source is the low bits of its register, cut to the source type and read by its signedness.
- `.sat` clamps to the destination type; without it the value is cut to the destination type.
- The destination is extended to its register by the signedness of the destination type (`cvt.s16.s8` into a 64-bit register sign-extends from bit 15).

## Inputs

8,192 64-bit words: every low byte under 16 patterns of the other bits, the 256 values around each 8-, 16- and 32-bit limit, and seeded random words. Each register gets the word cast to its own width.

## Checks

`check.py` regenerates `cvt_byte_regs.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 288 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, an exact integer rule written from PTX ISA 9.5 Section 9.7.9;
3. checks that two wrong rules differ on the exact number of words: signed destinations zero-extended (314,523) and source high bits kept (781,607);
4. checks that two wrong sources change the exact number of words (`gb10.json`);
5. checks that registers narrower than the type (`cvt.s32.s8` into 16 bits, `cvt.u8.u64` from 32 bits; `ptxas` rejects both) stay refused.

## Reproducing the GB10 digest

GPU job 2424, two fresh processes, byte-identical:

```sh
python3 generate.py cvt_byte_regs.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false cvt_byte_regs.cu -o regs
./regs out.bin
sha256sum out.bin
```
