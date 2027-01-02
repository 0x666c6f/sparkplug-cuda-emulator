# The 3D Trap writes of GB10 jobs 933, 948, 903, 919 and 882, and the memory after the stop

The surface_3d_trap_{x_low,x_high,y_low,y_high,z_low} fixtures replay their GB10 jobs (3x2x3 `uint32_t`) and check that
the Trap writes stop; they do not look at memory afterwards. One literal test per fixture does, from a relocated install,
on texels and 16-byte guards in a file mapped MAP_SHARED, with the fixture's own guard bytes, value and GB10 words
(`../surface_3d_trap_<fixture>/captures/`):

| Test | GB10 job | Trap place (x bytes, y, z) |
|---|---|---|
| `surface_3d_trap_x_low_write_after_installed` | 933 | (-4, 1, 1) |
| `surface_3d_trap_x_high_write_after_installed` | 948 | (12, 0, 2) |
| `surface_3d_trap_y_low_write_after_installed` | 903 | (4, -1, 1) |
| `surface_3d_trap_y_high_write_after_installed` | 919 | (8, 2, 1) |
| `surface_3d_trap_z_low_write_after_installed` | 882 | (8, 0, -1) |

Each: the Trap write with the mode given and with the default mode stops (GB10: 700) and leaves the 18 words exactly as
the job's baseline and both guards intact; the Clamp write at the same place gives the job's payload; an emulator that
stores before it refuses (the Clamp write, then the Trap write) is refused. The high-Z case (job 863) is
surface_3d_trap_z_high_write_after. A GB10 loses its context at the fault, so the bytes after the stop are the emulator's
contract; what the GB10 gives is the fault and the words of the writes that complete.
