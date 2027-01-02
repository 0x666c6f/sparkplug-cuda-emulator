# Cache policies: `createpolicy`

libcu++ makes the cache policies of `cuda::access_property` and `cuda::annotated_ptr` with `createpolicy`
(`cuda/__annotated_ptr/createpolicy.h`), and loads, stores, copies and prefetches take the word as a hint.
The emulator gives the word a GB10 gives, for every operand of the 37 spellings that ptxas 13.5 takes for an `sm_121a`.
It has no model of the L2 cache: the word is checked, not used.

## Spellings

- `createpolicy.fractional.L2::P{.L2::S}.b64 d{, fraction}`: 12 forms. The fraction is an FP32 register or a literal in
  (0, 1]; without it, 1.0.
- `createpolicy.range{.global}.L2::P{.L2::S}.b64 d, [a], primary, total`: 24 forms. Sizes are 32-bit registers, literals or
  `"n"` operands.
- `createpolicy.cvt.L2.b64 d, a`: the GB10 copies the word.

Here P is `evict_last`, `evict_normal`, `evict_first` or `evict_unchanged`, and S is `evict_first` or `evict_unchanged`
(the default). ptxas refuses the other secondaries, `no_allocate`, a literal fraction outside (0, 1] and literal
sizes with primary > total. The translator refuses each of these by name.

## The word

ptxas 13.5 lowers `createpolicy` to ordinary arithmetic. The word is a function of the operands everywhere except in
2,568 totals of the range form, where it also depends on the compilation (below).

| Bits | Fractional | Range |
|---|---|---|
| 59-63 | `10`: mode 2 | `11`: mode 3 |
| 57-58, 56 | primary (unchanged 0, first 1, last 2, normal 3), secondary (first 1) | same |
| 52-55 | the integer part of `fraction * 15.99f` (FP32, nearest), low 4 bits; NaN and negatives 0, saturating at 32 bits | size class c, block 2^(12+c) bytes |
| 44-50 | 0 | `address >> (12+c)`, low 7 bits |
| 37-43 | 0 | `min(end - start, 127)`, where end = `(address + (uint32)(primary + 2^(12+c) - 1)) >> (12+c)` in 64 bits |

A total of 0 gives `0x1800000000000000` in every form. A count of 0 occurs: there is no lower clamp.

### The size class

The size class is `ceil(lg2(total)) - 19`, at least 0. At run time ptxas computes it with MUFU.LG2, so each class
starts a few bytes past its power of two. When ptxas knows the total, it computes the logarithm itself, with other steps.
libcu++'s host encoding uses the exact logarithm, which matches neither.

| Class | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Run time: first total | 2^19+1 | 2^20+2 | 2^21+3 | 2^22+6 | 2^23+11 | 2^24+22 | 2^25+43 | 2^26+85 | 2^27+169 | 2^28+337 | 2^29+673 | 2^30+1345 | 2^31+2689 |
| Known to ptxas | 2^19+1 | 2^20+1 | 2^21+2 | 2^22+3 | 2^23+6 | 2^24+11 | 2^25+22 | 2^26+44 | 2^27+88 | 2^28+176 | 2^29+352 | 2^30+704 | 2^31+1408 |

The rows differ in 2,568 totals: from the second row's step up to the first row's, in classes 2 to 13. There the
GB10's word does not follow from the PTX instruction and its operands. The same kernel was built 13 ways, and each
build ran twice on a GB10 ([compiled.tsv](../tests/ptx_createpolicy/compiled.tsv), one line per total):

| How the total reaches createpolicy | ptxas -O0, nvcc -G | ptxas -O1 | ptxas -O2, -O3 (default) |
|---|---|---|---|
| Loaded from memory | first row (2,568) | — | first row (2,568) |
| PTX literal | first row (2,568) | — | second row (2,535), neither row (33) |
| Register set from a C++ constant | first row (2,568) | second row (2,568) | second row (2,535), neither row (33) |
| Register computed in the asm from a run-time 0 (`and 0`, then `or`) | first row (2,568) | — | second row (2,535), neither row (33) |
| `cuda::access_property(p, 1, total, persisting)` with a constant total | first row (2,568) | — | second row (2,535), neither row (33) |

So the word follows the optimization level and how much ptxas can work out about the total, not the PTX text: a
literal is computed at run time under -O0, and a register is folded when ptxas can derive its value. The 33 words that
match neither row have a wrong block start or count. The same 33 totals give the second row when each statement is in
a kernel of its own, so they also depend on the code around them. The 300 control totals outside the band give the
same word in all 13 builds. The emulator does not know the ptxas options or what ptxas derives. So it stops on every
total of the band, whether register or literal: "on a GB10 the block size of this total depends on how ptxas compiled it".

### Words in loads and stores

A GB10 takes every word that createpolicy makes. It stops some other words with an illegal instruction (715), for
example a range word of class 14 or 15, mode 1 or all ones, and ignores others, such as 0. The emulator takes only the
words createpolicy makes, and stops the others with "unsupported cache policy".

## Not supported (fail closed)

- **A total in one of the 2,568 values where the two size-class rows differ, register or literal.** The PTX ISA allows
  these operands (primary at most total, total at most 4 GB) and calls the word opaque. On a GB10 the word depends on
  the compilation (table above), which the emulator cannot know. It stops by name. Before this rule, a literal total
  here took the second row; that held only for ptxas -O1 or higher and not in every kernel.
- **A hint word that createpolicy cannot make.** The PTX ISA defines the cache-policy operand of a load or store only as
  a policy that createpolicy makes. Of 104 such words tried on a GB10, 99 stopped the kernel with error 715 and 5 were
  taken (0 among them). No rule for the rest of the 2^64 words can be measured, so the emulator models neither case: it
  stops on every such word.

These are not covered behavior. Coverage here means the 37 spellings with every other operand.

## Evidence (Spark A, GB10 sm_121a, CUDA 13.5, gpuq gate)

- **Job 2272:** every change of the word over all 2^32 totals (14 steps) and over all 2^32 primaries for 15 sizes and
  4 addresses, plus 262,144 drawn cases of all 36 forms and `cvt`. Two runs equal. 792,432 sampled transitions and all
  12.8 million drawn words equal the model.
- **Job 2276:** every one of the 2^32 fractions of each of the 12 fractional forms equals the model (0 mismatches each).
  4,521 literal fractions near each n/15.99 equal the run-time rule. 904 policy words were tried in loads and stores,
  one process each.
- **ptxas 13.5 on CPU:** the folded size class of 141,116 literal totals, ±3000 around each power of two from 2^12 to 2^32
  plus 20,000 drawn totals. It is monotone, with the steps above.
- **Job 2277:** [tests/ptx_createpolicy/policy.cu](../tests/ptx_createpolicy/policy.cu), unchanged, with and without
  `MUTANT`, before the band stop (332 literal words).
- **Job 2519:** 2,868 totals (the 2,568 band totals, every class edge and drawn totals) in 13 builds of one kernel; two
  runs equal; [compiled.tsv](../tests/ptx_createpolicy/compiled.tsv). Job 2522 ran the 33 totals that matched neither row and
  33 others of the band, each in a kernel of its own (all 66 gave the second row under -O3 and -O1).
- **Job 2525:** `policy.cu` as it is now, with and without `MUTANT`: 65,536 rows of 38 words and 188 literal words, two
  runs equal, digests in `gb10.json`. Its `band` and `literal` modes record the register (class 1) and -O3 literal
  (class 2) words of total 0x100001.

`inline_ptx_createpolicy` builds the same source against the emulator and requires:
- the file to equal the GB10's;
- every word to equal an independent model (`oracle.py`, exact rationals);
- the mutant to change exactly its three columns;
- six refused spellings;
- compiled.tsv to change with the build in exactly the band totals, and to give the run-time row there under -O0,
  -G and for a loaded total;
- the stops of a register and a literal band total, and of a foreign word;
- the first and last total of each band to stop and the totals just outside to give the run-time class (52 runs);
- four changed models to be caught: libcu++'s exact logarithm, a factor of 16, a count of at least 1, and no band stop.
