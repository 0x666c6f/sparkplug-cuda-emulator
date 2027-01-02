# Driver context creation lookup versions

The CUDA 13.5 Driver SDK describes four generations of the canonical
`cuCtxCreate` lookup in `cudaTypedefs.h`. GB10 changes pointers at versions
3020, 11040 and 12050. The 2000 and 3020 types have three arguments, the
11040 type has five, and the 12050 type has four. Literal versioned names
are linked spellings and the tested driver does not resolve them through
`cuGetProcAddress`.

The test calls the matching typed entries. Successful creation in the three
newer versions pushes a secondary context with the requested scheduling
flags, and destroying it restores the previous primary context. Invalid
flags and null output return an error without changing the stack.
The original 2000 route refuses creation on GB10 for the tested valid
arguments with OUT_OF_MEMORY, while invalid inputs are validated first.
The fixture reproduces these refusals and makes no successful-creation
claim for this oldest ABI or for untested affinity and CIG configurations.

GB10 gate 3382 ran this unchanged probe twice with identical output.
The capture SHA-256 is
`f2cfd1f634d09b8e56d4c22cf40d8c909e24fb88494e182f5901434b00822ca7`.
The safe baseline stops before calling an incompatible pointer. The
relocated test catches two live controls, a collapsed version boundary
and an incorrect refusal for the oldest ABI.
