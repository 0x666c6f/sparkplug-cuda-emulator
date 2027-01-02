# Installed inline `fma.rn.ftz.f32` replay of a GB10's fmaf answers

`tests/fma_edges` and `tests/fma_cancel` keep 329 and 293 sets with a GB10's `fmaf` answers, with subnormals kept and with
`-ftz=true`. They come out of the 2^32 sets whose `fmaf` digests a GB10 gave in `tests/fast_math`. nvcc 13.0.88 and 13.5.79 turn
`fmaf` into `fma.rn.f32`, and with `-ftz=true` into `fma.rn.ftz.f32` (`FFMA.FTZ`). Those tests replay the words through
`device_math.h`. This one sends the same 622 sets through the inline PTX translator, as `fma.rn.f32` and `fma.rn.ftz.f32`, on an
installed package moved to another path, and needs all 1,244 words. 52 of them are -0 with `-ftz=true`.

The control rounds and flushes the product first (`mul.rn.ftz.f32`, then `add.rn.ftz.f32`). It has to differ from the GB10's fused
answer on exactly 107 sets. These include flushes to ±0, subnormal ties, cancellations and the two-rounding cases.
Seven of those sets are products just below 2^-126 that would round up to it. The emulator flushes a lone `mul.rn.ftz.f32` on the
exact product, as a GB10's `fma.rn.ftz.f32` does in the `tiny-ftz` sets, so the count is 107. Rounding first would make it 114.
No GB10 word of a lone `mul.rn.ftz.f32` at that point is kept.

A wrong word names the instruction and counts it. Faults in the installed `ptx_inline.h`, each limited to FP32 `fma`/`mad` with FTZ, reach
the `fma.rn.ftz.f32` comparison and leave `fma.rn.f32` at 0, in Debug and in Release:

| Fault | `fma.rn.ftz.f32` words refused | `fma.rn.f32` |
|---|---:|---:|
| product rounded and flushed first (`mul.rn.ftz` then `add.rn.ftz`) | 107 | 0 |
| FTZ left out (plain `fma.rn`) | 88 | 0 |

The two are different faults: 35 sets refuse both, 72 only the first, 53 only the second.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build
    ctest --test-dir build -R '^ptx_fma_ftz_installed$' --output-on-failure
