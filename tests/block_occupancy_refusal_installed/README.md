# Installed public Runtime block occupancy

Both C entry points replay the zero-block-size refusal and one-thread
control from GB10 job 246, with zero dynamic shared memory. The two
WithFlags settings are 0 and 1. Each of the 12 retained status/count rows
is checked, including the two different refusal sentinels. The consumer
verifies the error slot, output guards, and an intentional overwrite
control.

The same consumer replays the nine retained default shared-memory limit
rows for 32 threads from `tests/block_occupancy/gb10.txt`. At 49151, 49152
and 49153 bytes, both C entry points return success with 2, 2 and 0
blocks, a clear error slot, and intact output guards. The flagged entry
runs with each supported flag value. The wrong-limit control clamps the
first above-limit request to the limit and must change exactly the
three 49153-byte rows.

The public signatures use the existing shared Runtime error slot. The
calculation is limited to the captured empty four-register GB10 kernel
with zero static shared memory and the default dynamic limit. The
emulator caller must supply that profile with EmptyKernelOccupancyBinding.
A valid-sized call for an unbound kernel returns cudaErrorNotSupported
and preserves its output. The fixture checks that after the binding
ends. General kernel resource metadata and shared-memory opt-in are
outside this candidate.

Run block_occupancy_public_installed with CUDA_EMULATOR_FIXTURES=ON,
or run installed.sh BUILD CONFIG SDK NEW_EVIDENCE_DIRECTORY. The
standalone command compares both C symbol references with CUDA 13.5.
