# The Driver JIT option check without a toolkit

`check.py` runs [installed_driver_jit_option_abi](../installed_driver_jit_option_abi/README.md) as it is, in CTest. Its reference is made
from [cuda-13.5.txt](cuda-13.5.txt): the 37 values that its probe printed with the headers of CUDA 13.5.1, and the declarations of
`cuModuleLoadDataEx` and `cuLinkCreate` in them.

`driver_jit_option_package` compares the emulator after build, install and move. `driver_jit_option_faults` changes one thing at a time, four in
the emulator's `cuda.h` and two in the record, and the check has to stop at exactly that value or signature.

With a toolkit: `python3 -IB tests/driver_jit_option_hosted/check.py record gcc /usr/local/cuda-13.5/include` writes the record again.
