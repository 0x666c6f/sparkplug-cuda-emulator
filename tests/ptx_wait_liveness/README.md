# Waiting with ld.volatile.global and ordered atom

`run.cu` has one lane wait for a word that another lane of the same block writes. The waiting lane reads the word with one of seven inline PTX forms:

- `ld.volatile.global.u32`, `.v4.u32` and `.u64`
- `atom.relaxed.gpu.global.or.b32` and `atom.acquire.gpu.global.add.u64` with 0
- `atom.relaxed.gpu.global.cas.b32` and `atom.acquire.gpu.global.cas.b64` with a compare value that is never there

It does this in two orders: lane 0 waits for lane 1 of its own warp, and lane 32 (warp 1) waits for lane 0 (warp 0).

On a GB10 every wait ends (gpuq job 2387, CUDA 13.5 nvcc for sm_121a, driver 580.196.07). Both runs gave the same output, `gb10.txt` (sha256 13373eb0…). On the emulator, a lane runs until it lets another one run. Before this change, these forms never did that, so a waiting lane looped for ever. This was measured in both orders with `ld.volatile.global.u32`, the OR and the 32-bit CAS. The other forms take the same code path. Now they work like the generic loads and the atomics of `nv_atomics.h`: a load, or an atom that leaves memory unchanged (a CAS that fails, an OR with 0), that finds the same word with the same value again and again goes through `emu::polled`, and the other lanes get their turn. `red` has no result to wait on, so it stays as it was.

`check.py` builds `run.cu` through `tools/inline_ptx.py`. It requires all seven forms to be lowered, then compares the output byte for byte with `gb10.txt`. Controls:

- **Wrong capture:** a copy of the capture with one wait marked missing has to differ.
- **Wait for nothing:** `--never` waits for a word that nobody writes. A GB10 would hang there, so this case was not run on it. The emulator has to stop with "what they wait for never comes" well within 60 s. Without this change it is still waiting after 60 s, and the test fails that way.
