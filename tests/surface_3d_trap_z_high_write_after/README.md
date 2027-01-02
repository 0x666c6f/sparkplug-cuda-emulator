# The high-Z 3D Trap write of GB10 job 863, and the memory after the stop

`surface_3d_trap_z_high` replays GB10 job 863 (3x2x3 `uint32_t`, write at x = 4 bytes, y = 1, z = 3) and checks that its
Trap writes stop; it does not look at memory afterwards. `surface_3d_trap_z_high_write_after_installed` does, from a
relocated install, on texels and 16-byte guards in a file mapped MAP_SHARED:

- the Trap write with the mode given and with the default mode stops (GB10: 700) and leaves the 18 words exactly as job
  863's baseline (sha256 987703eb…) and both guards (0xE5, 0x5E) intact;
- the Clamp write at the same place and the legal write at z = 2 give job 863's payloads (word 16 becomes c0def00d);
- control: an emulator that stores before it refuses (the Clamp write, then the Trap write) is refused.

The words come from `../surface_3d_trap_z_high/captures/job863_results.txt`. A GB10 loses its context at the fault, so the
bytes after the stop are the emulator's contract; what the GB10 gives is the fault and the words of the writes that complete.
Unlike surface_trap_write_after (#1571), this holds the default-mode write and job 863's own shape and words.
