# Memory-ordered ld/st vectors of 32- and 64-bit elements

`tools/inline_ptx.py` lowers `ld.relaxed`, `ld.acquire`, `st.relaxed` and `st.release` vectors at cta, cluster, gpu and sys scope
(`MEM_ORDER_VEC`, 704 forms, all that ptxas 13.5 accepts for sm_121a in this family):
- `.v2` of b32, u32, s32, f32, b64, u64, s64 and f64, and `.v4` of the 32-bit ones, in global, shared and shared::cta memory;
- the 256-bit `.v4` of the 64-bit ones and `.v8` of the 32-bit ones, in global memory only (ptxas refuses them in shared memory).

`emu/ptx_mem_order.h` (`load_vec`, `store_vec`) makes each element an access of the order, at an address that must be a multiple of the whole vector.
In shared memory the whole vector must lie in this block's memory. `.cluster` orders as `.gpu` here: one device, and a cluster is in it. Vectors of
8- and 16-bit elements, and generic addresses, come next: ptxas 13.5 crashes at random on `.v8` of 8- and 16-bit elements, so those are left out.

[forms.py](forms.py) makes one case for each form, as one block of 32 lanes. Each lane has a 32-byte slot whose bytes hold NaN payloads of 32 and 64
bits, -0, the sign bit and all ones in whole elements, and mixed bytes. A load gives the vector of its slot. A store writes its slot's bytes as a vector
into a slot that holds a guard. Each lane writes the 32 bytes it sees.

**GB10:** CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2845, three equal runs (720,896 bytes, sha256 615aed6b). [gb10.txt](gb10.txt)
has the SHA-256 of each form's 32 lanes. `check.py` also works them out by the rule: the vector's bytes, whole and in their order, then the guard. The
GB10 is that rule.

| Test | What |
|---|---|
| `inline_ptx_mem_order_vectors` | the 704 forms in 3 orders of warps and blocks: the bytes of the GB10 |
| `inline_ptx_mem_order_vectors_faults` | three faults, each caught: no vectors in the translator (the program is refused); the elements of a load in the wrong order (exactly the 352 loads miss); a store one element short (exactly the 352 stores miss) |

A synthetic CPU test: it holds values, widths and element order, and claims nothing about a device's memory order or timing.
