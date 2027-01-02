# Stack manipulation of inline PTX

The [inline pass](INLINE_PTX.md) takes `stacksave`, `stackrestore` and `alloca` (PTX ISA 9.5, 9.7.19) in the 40
spellings that ptxas 13.5 takes for an `sm_121a`: the `.u32` and `.u64` forms, the size as a literal or register,
and an optional alignment that is a literal power of 2 up to 2^23. Other spellings are refused, as by ptxas.

## What a GB10 does (gpuq gates 2804, 2822, 2833)

- The stack pointer of a thread starts at `0xfffdc0` in the local window. `alloca` gives
  `ptr = (sp - size) & ~(max(align, 8) - 1)` and sets `sp = ptr`; `stacksave` gives `sp`. An alignment of 1, 2 or 4
  is taken as 8. `alloca` of 0 bytes leaves `sp`.
- The `.u32` forms give the low 32 bits of the same local address. `cvta.local` of the result is the window base
  with those bits, and `isspacep.local` is true for it.
- A `__noinline__` function gives its memory back when it returns.
- 512 and 1024 bytes are used without a fault. 2048 bytes or more, or an alignment of 2^23, end the kernel with
  error 700 when the memory is used.
- ptxas 13.5 once left out the first `stackrestore` of a kernel (the next `alloca` was 8 bytes below the one
  before). In one kernel that had all properties at once, a GB10 ended with error 716 (misaligned address) only
  when the 512-byte section came after the others; split into two kernels, every property holds. The test keeps
  them apart.

## What the emulator does

`emu/ptx_stack.h` keeps one stack pointer of PTX for each lane of each launch, over the lowest bytes of the lane's
own stack, so the memory is local memory of the lane: `__cvta_local_to_generic`, `isspacep.local`, `ld.local` and
`st.local` work on it. It has 1024 bytes, the default `cudaLimitStackSize` of a GB10; it does not read a limit that
the program sets.

| Case | What happens |
|---|---|
| More than 1024 bytes, an alignment above 1024, or no room left | Stops: a GB10 ends the kernel with error 700 when the memory is used |
| `stackrestore` of a value outside the lane's stack | Stops: PTX leaves it undefined |
| Return from a C++ function that took memory without `stackrestore` | The memory stays until the lane ends. Which C++ functions nvcc keeps as PTX functions is not known to the pass |
| `cvta.local.u64` of the result in inline PTX | Not taken by the address lowering yet; use `__cvta_local_to_generic` |

The absolute addresses differ from those of a GB10; the test checks only properties that do not depend on them.
See [tests/ptx_stack](../tests/ptx_stack/README.md).
