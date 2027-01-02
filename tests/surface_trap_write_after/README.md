# What a surface's memory holds after a refused Trap write

The surface_*_trap_*_write fixtures check that a Trap write outside a surface stops, with the words of the stop, as a
GB10 faults with 700. Only the cubemap layered uint4 ones look at memory afterwards; the others pass with an emulator that
stores the value first and then stops (EMU-CI-SURFACE-WRITE-FOOTPRINT-ADJACENT-GUARD-AUDIT-01, after.cpp).

`surface_trap_write_after_installed` runs, from a relocated install, one surf*write in Trap mode per case in a process of
its own, on texels in a file mapped MAP_SHARED with 256-byte guards on both sides, and reads every byte after the stop:

- 7 shapes (1D, 2D, 3D, 1D and 2D layered, cubemap, cubemap layered) of 4-byte texels, one write below and one above the
  range on every axis the shape has: each stops with "surface boundary trap" and leaves every word as it was.
- One legal write per shape changes exactly its 4 bytes.
- Control: an emulator that stores before it refuses (a Clamp write at the same place, then the Trap write) is refused for
  every case.

A GB10 loses its context at the fault, so the bytes after it cannot be read there; what it gives is the fault (700), held by
the other fixtures.
