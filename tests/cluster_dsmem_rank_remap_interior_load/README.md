# Interior shared-memory load after two peer mappings

Each block maps its own static shared-memory word to an interior peer of
opposite parity. It then maps that peer pointer to a different interior peer
of matching parity and reads the remapped word and its two neighbors. Host
tables specify the final rank independently of the kernel's selection. Each
rank and cluster has a distinct payload.

The existing peer mapping fixture checks the rank and round trip of a second
mapping. This case dereferences the second result on three noncubic grids.
The installed consumer checks 44 remapped payloads, 88 adjacent guards and
44 independent local values. In the wrong-peer control, the load uses the
first mapping while the rank checks still exercise both mappings. All 44
payload checks must fail while the guards remain valid.

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
