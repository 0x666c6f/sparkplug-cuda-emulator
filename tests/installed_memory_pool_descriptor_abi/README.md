# Installed memory-pool descriptor ABI and round trip

This standalone, CPU-only fixture checks the public runtime descriptor layouts
against the local CUDA 13.5 host headers. It compares size, alignment, and every
field offset for `cudaMemPoolProps` and `cudaMemAccessDesc`, including the nested
`cudaMemLocation` layout and reserved storage. It does not use a GPU or a CUDA
runtime library.

`producer.cpp` and `consumer.cpp` are separate translation units. The producer
writes patterned values of both descriptor types, and the consumer reads them
back and checks every field. The Python checker independently reads the raw
bytes using CUDA 13.5 offsets. Thus consistent but swapped C++ field names
cannot hide.

The runner installs to one prefix, renames it to `relocated-prefix`, verifies
that the original prefix is absent, and compiles both translation units only
against the relocated headers. Dependency files must name the relocated
`driver_types.h`.

Two private-header controls are required to be rejected:

- add padding before `cudaMemPoolProps.maxSize`, shifting its later fields;
- add padding before `cudaMemAccessDesc.flags`.

The checker records absent `cudaMemLocation`, `cudaMemAccessDesc`, or
`cudaMemPoolProps` declarations as `RESULT: GAP` and exits 1 without modifying
the source or relocated baseline header. With all declarations present, a
successful run produces `RESULT: PASS` and exit status 0.

## Run

```sh
bash tests/installed_memory_pool_descriptor_abi/run.sh /path/to/cuda-emulator /path/to/new-results
```

The results directory must be new. The runner discovers
`/usr/local/cuda-13.5/targets/*/include`; set `CUDA13_INCLUDE` to select another
local CUDA 13.5 host include directory. It requires a C++17 compiler, CMake,
Make, and Python 3.10 or later. The checker writes `result.json` with the ABI
reports, raw-byte hashes, missing-declaration report, and control results.

On the 64-bit little-endian reference ABI:

| Type | Size | Alignment | Field offsets |
| --- | ---: | ---: | --- |
| `cudaMemLocation` | 8 | 4 | `type=0`, `id=4`, `deviceId=4`, `localityDomainId=5` |
| `cudaMemAccessDesc` | 12 | 4 | `location=0`, `flags=8` |
| `cudaMemPoolProps` | 88 | 8 | `allocType=0`, `handleTypes=4`, `location=8`, `win32SecurityAttributes=16`, `maxSize=24`, `usage=32`, `reserved=34`, `reserved1=87` |

The pool fixture also checks the pointer-sized security-attributes field,
53 reserved bytes, and the final reserved byte. The raw checks require a
64-bit little-endian host ABI.
