# cudaFuncSetAttribute with cudaFuncAttributeNonPortableClusterSizeAllowed, against a GB10

`program.cu` is one source for a GB10 (nvcc) and for the emulator (host compiler, `device_names.h` and `launch_ex.h`). GPU gates 2576 and 2582 ran it twice each, with the same output, `gb10.txt`.
On a GB10 `cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, value)` takes every value (0, 1, 2, -1, 12, INT_MAX, INT_MIN) with no error, and a successful call leaves no earlier error for `cudaGetLastError`.
A value other than 0 lets a cluster of 12 blocks launch, for that kernel alone, and 0 takes that back: `refused.cu` (`gb10-refused.txt`) shows the GB10's error 912 for 12 blocks after 0.

| Test | What it checks |
|---|---|
| `func_attribute_nonportable_installed` | `program.cu` on the relocated install gives `gb10.txt` line for line; `--wrong` leaves out the attribute after an error, and must differ |
| `func_attribute_nonportable_refusal_installed` | 12 blocks after the attribute is 0 again, which the GB10 refuses with 912, stop the emulator with its message about the portable size |

The emulator's own code for this is `emu::non_portable_clusters` (cluster.h), which the `cudaFuncSetAttribute` of `device_names.h` now calls. Before, it gave `cudaErrorInvalidValue` for this attribute.
