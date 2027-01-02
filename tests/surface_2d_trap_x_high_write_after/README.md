# The 2D Trap writes of GB10 job 2341 and the memory after the stop

surface_2d_trap_x_high_write replays GB10 job 2341 (4x3 `uint32_t`, positive-X writes) and checks that the Trap writes
stop; it does not look at memory afterwards. `surface_2d_trap_x_high_write_after_installed` does, from a relocated
install, with the fixture's own kernels, on the GB10's seeded words and the fixture's 16-byte guards (0x36, 0xD6) in a
file mapped MAP_SHARED. For each probe (x bytes 16, 20, 2147483644; y 1), it checks three things:
- The Trap write stops (GB10: 700) and leaves the 12 words and both guards unchanged.
- The Clamp write gives the GB10's payload.
- An emulator that stores before it refuses is refused.

A GB10 loses its context at the fault, so the bytes after the stop are the emulator's contract.
