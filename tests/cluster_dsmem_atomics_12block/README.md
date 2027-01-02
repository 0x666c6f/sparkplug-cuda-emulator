# Atomics on peer shared memory in a 12-block cluster, against a GB10

The atomic fixtures on main (`cluster_dsmem_rank_remap_atomic_*`, `*_scalar_atomic_*`, `*_u64_atomic_add`) use clusters
of 4. Among the 12-block fixtures, only the Programming Guide histogram in `cluster_dsmem_samples` uses an atomic
(`atomicAdd`). This one runs 2 clusters of 12 blocks, the non-portable size a GB10 runs once the kernel allows it.

Rank r works on the inbox of rank (5r + 7) mod 12, a permutation, in slots of its own, so every old value and every
final word is fixed:
- 32 bits: `atomicAdd`, `atomicSub`, `atomicMin`, `atomicMax`, `atomicInc`, `atomicDec`, `atomicExch`, `atomicCAS`
  (a hit and a miss), `atomicAnd`, `atomicOr` and `atomicXor`;
- 64 bits: `atomicAdd`, `atomicCAS`, `atomicMin` and `atomicMax`.

Each block records its 16 old values and, after the cluster barrier, its 197 inbox fields (148 32-bit words and 49
64-bit words). That includes 2 guard words at each end of the 32-bit part and a 64-bit guard, all untouched. In total:
5,112 fields against a reference computed from the defined semantics.

- `cluster_dsmem_atomics_12block`: `--capture` equals `gb10-3976.txt`, and every field equals the reference.
- `cluster_dsmem_atomics_12block_control`: `--wrong-rank` works on rank (5r + 8) mod 12. The result has to be exactly
  that mapping's (`gb10-3976-wrong-rank.txt`), and 1,008 fields have to differ from the intended one (exit 1).
- `cluster_dsmem_atomics_12block_installed`: both, built against a relocated install.

`check.cpp` is one source. nvcc 13.5 builds it unchanged for the GB10, with `cudaFuncSetAttribute(...,
cudaFuncAttributeNonPortableClusterSizeAllowed, 1)`, and the host compiler builds it for the emulator.

GB10 gpuq gate 3976 (built and run by `gb10-probe`) ran `--capture` twice and `--capture --wrong-rank` once.
- The two nominal runs are byte-identical: `gb10-3976.txt`, 24 records and the summary line. The GB10 itself equals the
  reference in all 5,112 fields.
- The wrong-rank run exits 1 with `FAIL: 1008 of 5112 fields differ`: `gb10-3976-wrong-rank.txt`.

The emulator prints both files byte for byte. The tests compare `--capture` with them, and print `GB10 mismatch:
expected=<sha256> observed=<sha256>` on a difference.
