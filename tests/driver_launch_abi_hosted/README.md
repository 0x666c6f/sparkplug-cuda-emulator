# The Driver launch layout check without a toolkit

`check.py` runs [installed_driver_launch_attribute_abi](../installed_driver_launch_attribute_abi/README.md) as it is, in CTest. Its reference
is made from [cuda-13.5.txt](cuda-13.5.txt): sizes, alignments and places that its probe printed with the headers of CUDA 13.5.1 on 64-bit
Arm. On x86-64 the same numbers are expected, as both have the same sizes and alignments for these types. The x86-64 job checks the emulator against them.

`driver_launch_abi_package` compares the emulator after build, install and move. `driver_launch_abi_faults` moves one member at a time, three
in the emulator's `cuda.h` and one in the record, and each has to be found as a report that differs. The controls of the check itself ask for a
place that no layout can have, so they show that a wrong assertion is refused, not that a member that moved is seen.

With a toolkit: `python3 -IB tests/driver_launch_abi_hosted/check.py record gcc /usr/local/cuda-13.5/include` writes the numbers again.
