# sad on 16- and 64-bit integers and cvt.pack.sat (`sm_121a`)

The 12 forms `ptxas sm_121a` accepts that `tools/inline_ptx.py` refused before this change:

- `sad.{u16,s16,u64,s64} d, a, b, c`: `c + |a - b|` in the register width; the signed forms compare `a` and `b` as signed.
- `cvt.pack.sat.{u16,s16}.s32 d, a, b`: `a` and `b` read as signed 32-bit, clamped to the 16-bit type, `a` in bits 31..16 and `b` in bits 15..0.
- `cvt.pack.sat.{u2,s2,u4,s4,u8,s8}.s32.b32 d, a, b, c`: the same for an N-bit type, `a` in bits 2N-1..N, `b` in bits N-1..0, and `c` shifted left by 2N above them (bits of `c` past 32 are dropped).

GB10 GPU job 2470 (two fresh processes, byte-identical) gives these rules on every row.

## Inputs

8,192 rows of three 64-bit words: every pair of 64 boundary words for `a` and `b` (signed and unsigned limits of 2, 4, 8, 16, 32 and 64 bits and their negations), `c` from the same list, then seeded random words. Each register gets the word cast to its own width.

## Checks

`check.py` regenerates `sad_pack.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 12 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, exact integer rules written from PTX ISA 9.5;
3. checks that three wrong rules differ on the exact number of words: signed `sad` as unsigned (8,084), `a` and `b` swapped (38,464), `c` ignored (45,056);
4. checks that two wrong sources change the exact number of words (`gb10.json`);
5. checks that two spellings `ptxas` rejects (`cvt.pack.sat.u8.s32` without `c`, `cvt.pack.sat.u32.s32`) stay refused.

## Reproducing the GB10 digest

```sh
python3 generate.py sad_pack.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false sad_pack.cu -o sad_pack
./sad_pack out.bin
sha256sum out.bin
```
