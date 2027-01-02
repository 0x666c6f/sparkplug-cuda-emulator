# Short and unsigned short to `__half` and `__nv_bfloat16`, and the one-operand x2 functions: every 16-bit input

`allinputs.cu` is unchanged CUDA source. For every 16-bit word `a` it computes 56 results:
- `__short2half_{rn,rz,rd,ru}`, `__ushort2half_{rn,rz,rd,ru}`, `__short2bfloat16_{rn,rz,rd,ru}` and `__ushort2bfloat16_{rn,rz,rd,ru}` of `a`, as the 16-bit storage word (16);
- for `__half2` and `__nv_bfloat162`, on the pair with high lane `a` and low lane `P(a) = (a * 40503 + 17) mod 65536`, as the whole 32-bit storage word: `h2trunc`, `h2ceil`, `h2floor`, `h2rint`, `h2sqrt`, `h2rsqrt`, `h2rcp`, `h2log`, `h2log2`, `h2log10`, `h2exp`, `h2exp2`, `h2exp10`, `h2sin`, `h2cos`, `h2tanh`, `h2tanh_approx`, `__habs2`, `__hneg2` and `__hisnan2` (40).

So every word is seen in the high lane, and, as `P` is a permutation, in the low lane too.

GB10 references:
- The 16 conversions compile on sm_121 to `cvt.{rn,rz,rm,rp}.{f16,bf16}.{s16,u16}` (`_rd` is `rm`, `_ru` is `rp`). They are held to that form's column digest in [`tests/ptx_int16_to_short/gb10.json`](../ptx_int16_to_short/gb10.json), the GB10 capture of all 65,536 words from #931, with nothing copied. The GB10 run below gave the same 16 digests.
- The 40 x2 results are held to `gb10.txt`, from one GB10 run: nvcc 13.5, `-arch=sm_121`, through `gb10-probe`, gpuq gate job 3241.

| Test | Holds |
| --- | --- |
| `fp16_bf16_short_x2_allinputs` | all 65,536 inputs of the 56 results equal GB10. Three controls are each refused in exactly the results they change: one bit in every result at `a = 0x3C00` (`FAULT_FLIP`, 56), `_rd` and `_ru` exchanged (`FAULT_DIRECTION`, 8), and the operand's lanes exchanged (`FAULT_LANES`, 40) |
| `fp16_bf16_short_x2_allinputs_installed` | the same, with the headers of the build's package, installed and then moved |

CI runs every input, so no opt-in sweep is needed. `evidence.json` records the capture digests next to the controls refused against them.
