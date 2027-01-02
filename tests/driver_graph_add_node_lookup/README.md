# Versioned graph-node add lookup

GB10 gate 3276 compiled the same consumer with CUDA 13.5 for sm_121a and
produced identical output on two runs. CUDA 12.2 selects the five-argument
form. CUDA 12.3 selects the six-argument form with dependency edge data.
The probe checks both sides of that boundary and queries with legacy and
per-thread stream flags. Each callable form creates a node, and the graph
reports the expected dependency.

On the baseline both versions returned one address. The consumer detects
this before attempting to call either pointer through an incompatible
signature. The installed replay rejects a collapsed version boundary and
acceptance of an earlier version. This check uses empty nodes and can run
independently of generic kernel-node support.

The SHA-256 of `gb10.txt` is `39d88f57f9441c972ee6f18d6392d2f1c113a2eaa6036de2c6f2cff3ec16de2c`.
