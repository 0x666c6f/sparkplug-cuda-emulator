# Add, subtract, multiply, min and max of `__half` and `__nv_bfloat16` over all ordered pairs

`allpairs.cu` is unchanged CUDA source. For one type and each first word `a` it computes, for every `b` of 0 .. 65535, the 26 two-operand results of that type: `__hadd_rn`, `__hadd_sat`, `__hsub`, `__hsub_rn`, `__hsub_sat`, `__hmul`, `__hmul_rn`, `__hmul_sat`, `__hmax`, `__hmin`, `__hmax_nan`, `__hmin_nan`, and both lanes of `__hadd2`, `__hsub2`, `__hmul2`, `__hmax2`, `__hmin2`, `__hmax2_nan` and `__hmin2_nan`. The x2 forms get `(a, b)` in their low lane and `(P(a), Q(b))` in their high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once. Each row is hashed as soon as it is computed, as 16-bit words, so NaN payloads and signed zeros count bit for bit; only the SHA-256 of each row is kept, never a matrix of all results.

On a GB10 (nvcc 13.5, `-arch=sm_121`, gpuq gate jobs 2865 for `__half` and 2879 for `__nv_bfloat16`, each twice with identical bytes) these are the row digests. `gb10.txt` holds, for each of the 52 results, the SHA-256 of its row digests over the CTest rows, the opt-in subset, the control rows and all 65,536 rows.

| Test | Holds |
| --- | --- |
| `fp16_bf16_arith_allpairs` | 108 rows per type equal GB10 for all 52 results: ±0, ±infinity, the smallest and largest subnormal and 32 between, 4 NaN payloads (quiet and signalling, both signs), `0x3C00`, the largest finite word, and 64 seeded rows. Four controls are refused in exactly the results they change, on the control rows: one bit changed in every result (`FAULT_FLIP`), `__hmul` rounded toward zero (`FAULT_RZ`), min and max with the NaN rule of the other variant (`FAULT_NANRULE`), and the `_sat` forms without their clamp (`FAULT_SAT`) |
| `fp16_bf16_arith_allpairs_installed` | the control rows and the four controls, with the headers of the build's package, installed and then moved |

The claim over all pairs rests on the opt-in runs, not on CI; `evidence.json` records their command, time and exit code next to each result's capture digest and its refused controls:

    python3 -IB tests/fp16_bf16_arith_allpairs/check.py subset g++   # 4,336 rows of __half and 768 of __nv_bfloat16: every zero, subnormal, infinity and NaN first word, 0x3C00, 256 seeded rows
    python3 -IB tests/fp16_bf16_arith_allpairs/check.py full g++     # all 4,294,967,296 pairs of each of the 52 results
