# The memory pool descriptor check without a toolkit

`check.py` runs [installed_memory_pool_descriptor_abi](../installed_memory_pool_descriptor_abi/README.md) as it is, in CTest. Its reference is
made from [cuda-13.5.txt](cuda-13.5.txt): the sizes, alignments and places that its probe printed with the headers of CUDA 13.5.1 on 64-bit
Arm. The x86-64 job checks the emulator against the same numbers.

`memory_pool_descriptor_package` compares the emulator after build, install and move, with the check's two controls. `memory_pool_descriptor_faults`
changes one thing at a time, three in the emulator's `driver_types.h` and one in the record, and the check has to name it.

With a toolkit: `python3 -IB tests/memory_pool_descriptor_hosted/check.py record g++ /usr/local/cuda-13.5/include` writes the numbers again.
