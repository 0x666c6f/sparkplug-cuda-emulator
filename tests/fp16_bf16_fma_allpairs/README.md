# The fma family of `__half` and `__nv_bfloat16` on every (a, b) with 16 fixed third operands

`allpairs.cu` is unchanged CUDA source. For each type it computes 7 results:
- `__hfma`, `__hfma_sat` and `__hfma_relu` of (a, b, C[k]);
- `__hfma2`, `__hfma2_sat`, `__hfma2_relu` and `__hcmadd` of A = (P(a), a), B = (Q(b), b), C = (C[15−k], C[k]), as (low, high), with P(a) = (a·40503+17) mod 2^16 and Q(b) = (b·109+12345) mod 2^16. The result is the whole storage word, both lanes.

The 16 fixed third operands C[k], per type:
- ±0, ±infinity, a quiet NaN, a negative signalling NaN with payload;
- ±1, ± the smallest subnormal, ± the largest finite, ± the smallest normal;
- 1 − ulp and 0.5.

A row is a first operand a, over all 65,536 b and all 16 C[k]. For each result, its row digest is the SHA-256 of 16 cell digests, one per C[k], each the SHA-256 of the results for all b. So NaN payloads and signed zeros count bit for bit, and no matrix of results is kept.

GB10 (nvcc 13.5, `-arch=sm_121`, driver 580.196.11, through `gb10-probe`) ran every row of both types:
- one pilot of 64 rows per type (gpuq gate job 3317);
- four shards of 16,368 rows per type (`__half`: 3335, 3358, 3384, 3400; `__nv_bfloat16`: 3420, 3458, 3496, 3520).

Each job computed its rows twice with the same bytes. `gb10.txt` holds, for each type and result, the SHA-256 of the row digests over the CTest rows, the control rows and all 65,536 rows.

| Test | Holds |
| --- | --- |
| `fp16_bf16_fma_allpairs` | **a sample**: 48 rows per type equal GB10 for all 7 results. They are the control rows, the 16 C words as first operands, and 28 seeded rows, each with all 65,536 b and 16 C. Five controls are each refused in exactly the results they change, on the control rows: one bit in every result at a = b = C[k] = 1 (`FAULT_FLIP`, 7), `_sat` without its clamp (`FAULT_SAT`, 2), `_relu` without ReLU (`FAULT_RELU`, 2), the lanes of A, B and C exchanged (`FAULT_LANES`, 4), and each fma as a rounded product, then a rounded sum (`FAULT_SPLIT`, 7) |
| `fp16_bf16_fma_allpairs_installed` | the control rows and the five controls, with the headers of the build's package, installed and then moved |

The claim over every row rests on the offline comparison, not on CI. The emulator's row digests were compared with GB10 for all 65,536 rows of each type, shard by shard, and are equal. `evidence.json` records each job, its digest and the controls. To repeat it:

    python3 -IB tests/fp16_bf16_fma_allpairs/check.py full g++   # all 65,536 rows of both types: hours on a CPU
