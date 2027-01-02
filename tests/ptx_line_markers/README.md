# Line markers through the inline PTX translator

Without `-P`, `g++ -E` keeps the line markers (`# 149 "file" 3`) that tell the
compiler of the `.ii` file the source line and file of each line. Then
`__LINE__`, `__builtin_LINE()`, `__builtin_FILE()` and
`cuda::std::source_location::current()` in a kernel give the lines and the file
a GB10 gives. With `-P` they give those of the `.ii` file.

A macro of a system header that writes an `asm` statement makes GCC put line
markers inside the statement, between its tokens; libcu++, CUB and Thrust do
this. `tools/inline_ptx.py` skips them there and leaves them out of operand
expressions, and after the translated statement it states the line and file of
the rest of that line again, without the include flags 1 and 2.

`kernel.cu` records six lines and two file names: around an `asm` statement
over four lines of the kernel, and after one over three lines of
`include/sysasm.h`, a system header. GPU job 2398 (CUDA 13.5, GB10; job 2391
before the emulator's shared-region lines were added at the end of the file)
gave `29 34 35 9 10 36 kernel.cu kernel.cu`.

Two CTests:

- `inline_ptx_line_markers_line`: the emulator's six lines equal the GB10's; with `-P`
  they differ; without the restated marker the two lines inside the header (3 and 4) change.
- `inline_ptx_line_markers_file`: both file names equal the GB10's; with `-P`
  `__builtin_FILE()` gives the name of the `.ii` file.

`docs/CCCL.md` now preprocesses without `-P`. Translation of `-P` output is unchanged.
