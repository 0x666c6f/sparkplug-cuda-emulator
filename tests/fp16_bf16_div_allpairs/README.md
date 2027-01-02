# `__hdiv` and `__h2div` of `__half` and `__nv_bfloat16` over all ordered pairs

CUDA 13.5 divides `__half` and `__nv_bfloat16` through an FP32 reciprocal (`rcp.approx.ftz.f32`) and a correction, so the GB10's quotient is not settled by IEEE rounding alone. `allpairs.cu` is unchanged CUDA source: for each first word `a` it computes `__hdiv(a, b)` for every `b` of 0 .. 65535, and `__h2div` with `(a, b)` in its low lane and `(P(a), Q(b))` in its high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once. For each of the 6 results and each `a` it writes the SHA-256 of the 65,536 result words.

On a GB10 (nvcc 13.5, `-arch=sm_121`, gpuq gate job 2810, all rows twice with identical bytes) these are the row digests; `gb10.txt` holds, for each result, the SHA-256 of the row digests of the CTest rows, of the opt-in subset, of 4 control rows, and of all 65,536 rows. The emulator's answers equal the GB10's for all 4,294,967,296 pairs of each of the 6 results (see `evidence.json`, which gives for each result its capture digest next to the controls refused against that capture). Only row digests are kept: each row is hashed as soon as it is computed (256 rows at a time), on the GB10 and here; no matrix of all results is written.

| Test | Holds |
| --- | --- |
| `fp16_bf16_div_allpairs` | 210 rows equal GB10 for all 6 results: for each type ±0, ±infinity, the smallest and largest subnormal and 32 between, 4 NaN payloads (quiet and signalling, both signs), `0x3C00`, the largest finite word, and 64 seeded rows. Refused on the 4 control rows: one result bit changed in row `0x3C00` of each of the 6 results (`FAULT_FLIP`), and the lanes of `__h2div` exchanged (`FAULT_SWAP`) |
| `fp16_bf16_div_allpairs_installed` | the control rows and both controls, with the headers of the build's package, installed and then moved |

The hosted CI jobs are at their 60-minute limit, so the larger proofs are opt-in; `evidence.json` records their command, time and exit code next to each result's capture digest and its refused controls:

    python3 -IB tests/fp16_bf16_div_allpairs/check.py subset g++   # 4,333 rows: every zero, subnormal, infinity and NaN first word of both types, 0x3C00, 256 seeded rows
    python3 -IB tests/fp16_bf16_div_allpairs/check.py full g++     # all 4,294,967,296 pairs, about 10 minutes on 20 cores
