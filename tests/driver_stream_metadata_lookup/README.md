# Per-thread Driver stream metadata lookup

The CUDA 13.5 Driver SDK defines separate per-thread default-stream
lookup versions for flags, priority, ID and device. Flags and priority
start at CUDA 7.0 in per-thread mode, while their legacy mode starts at
5.5. Both routes start at 12.0 for ID and 12.8 for device.

GB10 gate 3551 ran the unchanged probe twice with identical output.
The 38-row SHA-256 is
`5cd69f373aed865fbaf8cc686e28d8137f1c186247032a35f99f79d74c517b66`.
The probe compares stream identity and metadata without asserting any
device-assigned numeric ID. Legacy null and explicit legacy have the
same ID. In the per-thread route, a null stream and explicit per-thread
stream share an ID distinct from legacy. Explicit created streams keep
their identity in either route.

The relocated test rejects early per-thread flags admission and routing
the per-thread ID lookup through the legacy default. It leaves stream
ownership and capture semantics to their separately validated tests.
