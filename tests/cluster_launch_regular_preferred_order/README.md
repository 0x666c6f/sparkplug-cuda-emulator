

## GB10
The same check.cpp builds with nvcc for a GB10. With --capture it runs the valid launches only and prints one line
per block of each (numbered in launch order) before its summary; the refusals abort the emulator's process, so
they run only in the plain emulator run. gb10-2753.txt is what GB10 gate 2753 printed for the unchanged file, the
same in 5 runs, and the emulator prints it byte for byte; tests/cluster_schedule_orders_08 holds it to that under
6 block and warp orders.
