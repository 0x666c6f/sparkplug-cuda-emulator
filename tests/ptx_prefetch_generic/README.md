# Generic and local prefetch through the translator

`ptxas` 13.5 takes 8 prefetch spellings for an `sm_121a` besides `prefetch.global.*`: generic `prefetch.L1`,
`prefetch.L2`, `prefetch.L2::evict_last`, `prefetch.L2::evict_normal` and `prefetch.L1::32B.valid_addr`, then
`prefetchu.L1`, `prefetch.local.L1` and `prefetch.local.L2`. tools/inline_ptx.py refused them before.

[probe.cu](probe.cu) runs one spelling on one address kind in its own process, with 32 threads that store before and
after the prefetch. The same source ran on a GB10 (gpuq gate job 2727, two identical runs; CUDA 13.5,
`nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a probe.cu`). [gb10.txt](gb10.txt) has its 36 lines. Generic
spellings take a global, shared, local, null and unmapped address; the `.local` ones a local offset inside the
window, offset 0 and offset 0x7ffff000.

On the GB10, seven of them are cache hints (`CCTL.E.PF1`, `CCTL.E.PF2`, `CCTL.E.PML2`, `CCTLL.PF1`, `CCTLL.PF2` in
the SASS): no fault on any address, and every store lands. `prefetch.L1::32B.valid_addr` is a real byte load
(`LDG.E.U8`): it runs on a global address and faults elsewhere, 717 on shared and local addresses, 700 on null and
unmapped ones. The translator lowers the seven hints to a read of the address operand and nothing else, and the
`valid_addr` form to a stop unless the address lies in a bound global region, as inline PTX tests bind global
memory. On shared, local, null and unmapped addresses the emulator therefore stops where the GB10 faults.

Each of the 8 tests, `inline_ptx_prefetch_l1` to `inline_ptx_prefetch_local_l2`, translates probe.cu, runs its
spelling on every address kind and compares each run with the GB10 line, a stop where the GB10 faulted. Controls in
each test: 8 look-alikes that `ptxas` refuses (`.shared`, `.const`, `.param`, `.L2::evict_first`, `prefetchu.L2`,
`prefetchu.global.L1`, `prefetch.local.L1::32B.valid_addr`, `.L3`) stay refused by name, and a copy of the translator
with a wrong lowering (a hint that reads its byte, or a `valid_addr` form without its check) must fail the same
comparison.
