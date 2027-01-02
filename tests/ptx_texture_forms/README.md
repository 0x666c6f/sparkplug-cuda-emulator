# Texture offsets, whole coordinates and operand layouts of inline PTX

`tex` and `tld4` take operands after the coordinates in more layouts than the PTX ISA text shows. `matrix.py` tries 10,440 layouts of
unified-mode `tex`, `tex.level`, `tex.grad` and `tld4.2d`, and ptxas 13.5 takes 2,412 of them for an `sm_121a` (`matrix.tsv.xz`).
`usage.py` gives each trailing operand a kernel parameter of its own, so ptxas drops the load of an operand it does not use.
It then records which operands the SASS uses and the modifiers of the texture instruction (`usage.tsv.xz`):

| After the coordinates (and the level or derivatives) | What ptxas makes of it |
|---|---|
| `{dx}`, `{dx, _}` or `{dx, _, _, _}` for `.1d` and `.a1d` | The offset dx (`AOFFI`); the rest dropped |
| `{dx, dy}` or `{dx, dy, _, _}` for `.2d`, `.a2d` and `tld4.2d` | The offset (dx, dy) |
| `{dx, dy, dz, _}` for `.3d` | The offset (dx, dy, dz); `tex.grad.3d` calls a routine of the driver with all four, and on the GB10 the fourth changes nothing |
| A number, with `.f32` coordinates | The value to compare with (`DC`); a second number is dropped. Cubemaps take only this |
| A number, with `.s32` coordinates | Dropped. It must be a `.b32` register; ptxas refuses an `.f32` one |
| A number after an offset | The value to compare with |

With `.s32` coordinates, `tex.level` takes a whole-number level. Offsets are 4 bits in the SASS; outside -8 to 7 nothing was measured, so the texture engine stops there.

## GB10 evidence

- `probe.cu` and `forms.inc` (from `gen.py`) run 86 forms over 12 textures, with 64 threads each.
- `gb10.txt` has the GB10's digest of each form (gpuq 2975 and 2976, the same). The probe was built by Fleet Ops' `gb10-probe` with nvcc 13.5 for `sm_121`.
- The forms of a group are layouts that ptxas compiles alike, and the GB10 gives each group one digest (30 groups).
- `gb10_form68.txt` has the words of form 68 (gpuq 2980). `tex.level.1d` with whole coordinates on linear memory reads as `tex1Dfetch`, but below 0 it
  gives the first texel, and the level does not count. Above the end it was not measured.
- `tests/texture_modes/modes.cu` is the GB10 source behind `tests/texture_modes/gb10.txt` (1,200 cases of offsets and whole coordinates, in inline PTX).

## Parts

- `modes`: `tests/texture_modes/modes.cu`, as it is, through the translator, prints `tests/texture_modes/gb10.txt` exactly. Before this, the translator refused it.
- `forms`: each of the 85 forms but form 68 gives the GB10's digest, and on the GB10 each group has one digest.
- `stops`: form 68 stops with its reason. `texture.cpp` would give 0 there, and the GB10 gives texels.
- `statements`: of the 10,440 layouts, the translator takes the 2,152 that ptxas takes, except the 260 that stay refused, and no other.
  The refused 260: anything but an offset after the derivatives of `.grad` (the value to compare with there needs a GB10 measurement), and derivatives of
  two components for cubemaps.
- `faults`: 4 changes of the translator are caught: offsets the other way (`modes`), offsets from the last components, the layer of whole
  coordinates from the last one, and a whole level as the bits of FP32 (`forms`).

`check.py` rewrites the `<<<blocks, threads>>>` launches of a `.cu` file to `cuda_emu_launch_of` (`launch.h`) after the preprocessor.

## Reproducing

```sh
python3 gen.py > forms.inc
gb10-probe --owner OWNER probe.cu            # gb10.txt, after the guard's first line
gb10-probe --owner OWNER probe.cu -- 68      # gb10_form68.txt
python3 matrix.py matrix.tsv && python3 usage.py matrix.tsv usage.tsv
```
