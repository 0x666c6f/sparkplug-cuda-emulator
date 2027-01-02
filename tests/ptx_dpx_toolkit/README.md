# The inline PTX of CUDA's DPX intrinsics, against a GB10

CUDA 13.5 writes its 36 DPX intrinsics (`__vimax3_*`, `__vimin3_*`, `__viaddmax_*`, `__viaddmin_*`, `__vibmax_*`, `__vibmin_*` and the `_relu` forms of
`__vimax`/`__vimin`) in `crt/device_functions.hpp` as inline PTX for sm_90 and later. The emulator has its own versions of these names; this test
is of the other path, a program that brings that PTX itself: `tools/inline_ptx.py --strict` has to take all of it and give what a GB10 gave.

`forms.txt` has one line for each intrinsic: the outputs and inputs by role and the PTX, with the registers of the statement as they are.
`forms.py` writes an asm statement from a line, and reads the statements of a header into lines. `check.py`:

- builds one function for each line through the translator, calls it on the 2,048 inputs of `gb10_replay_source` (`capture.py` works them out)
  with the columns of its `kernel.cu`, and compares the sha256 of each declaration's columns with the GB10 digest of that declaration in
  `tests/gb10_replay/source/golden.txt`. The GB10 ran CUDA's own header there, so the two programs have the same PTX.
- finds six wrong forms (one opcode, comparison, type, clamp or pair of outputs each), each as the one declaration that differs, and a
  translator whose `op.s32.relu` / `op.s16x2.relu` spelling has no clamp, as the 12 `_relu` declarations;
- has the translator refuse a predicate that nothing sets, and the compiler stop at asm that was not translated.

```sh
python3 -IB tests/ptx_dpx_toolkit/check.py CXX LIBRARY OPT
python3 -IB tests/ptx_dpx_toolkit/check.py header /usr/local/cuda-13.5/include   # forms.txt is that header's PTX
```

With `CUDA_EMU_CUDA_INCLUDE` set to an include directory the first also does the second; without it no header is read and the test says so.
The header check finds three changed copies of the header (a comparison, a type, the two outputs exchanged). The PTX of these statements is the
same in CUDA 13.0 and 13.5.
