# Driver typed graph kernel lookup

The CUDA 13.5 Driver SDK uses `CUDA_KERNEL_NODE_PARAMS_v1` for the
dedicated add/get/set lookups starting at CUDA 10.0 and executable set
starting at CUDA 10.1. All four canonical lookup names switch to the
larger v2 structure at CUDA 12.0. The linked v2 API remains separate
from the driver lookup of a literal versioned spelling.

Gate 3455 ran this source twice on GB10 under CUDA 13.5. The 39-row
capture has SHA-256
`4c93702a4ef966a407efb2917979981a9829e5c8539ddcab086eaee1214d2e87`.
It exercises all four old calls with a driver-loaded no-op kernel and
checks the caller's guard bytes and the original node after an
executable-only update. Failed getters preserve the prior output.
The baseline stops safely when the version pointers collapse.

The installed test catches both a modern ABI erroneously returned
to an older caller and clobbering the output of a failed getter.
This fixture checks node state and ABI transfer boundaries. It does
not execute the graph or claim kernel replay coverage.
