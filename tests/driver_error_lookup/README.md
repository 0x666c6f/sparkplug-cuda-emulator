# Driver error lookup output semantics

`codes.inc` enumerates all 106 values declared in CUDA 13.5's Driver
`CUresult` enum. The standalone host probe calls both Driver lookup
APIs before initialization and starts each output at a non-null
sentinel. A value unknown to the running driver returns INVALID_VALUE
and clears each supplied pointer. The two context error codes
INVALID_CONTEXT and CONTEXT_IS_DESTROYED have distinct names and
descriptions.

Spark A GB10 gate 3856 ran the unchanged source twice. It matched 115
rows, SHA-256
`bc68dc3c5825ff8f9ef57158c22661e2db8c362b2843c5c384727687ef108f6f`.
The driver recognizes 101 of the 106 declared codes. It refuses 47,
227, 917, 918, and 919, plus all nine undeclared controls. Those five
header names remain declared; successful text lookup for them is not
claimed. The test only passes writable, non-null output pointers.

The relocated package rejects mutations that preserve an invalid name
output and alias the destroyed-context description to invalid context.
