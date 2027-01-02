# Batch copies on a stream that records a graph

Spark A GB10 gate 1548 captured two identical 2,083-byte traces under CUDA 13.5.79 for thirteen batches with the Driver and the Runtime API.
A batch cannot be recorded: the call returns STREAM_CAPTURE_UNSUPPORTED (900), nothing moves, no node is made, **and the capture goes on**.
Wrong arguments come first and return INVALID_VALUE (1). Wrong memory does not matter, for the call never gets to it.

Before, the Driver calls and the 3D Runtime call copied at once and left nothing in the graph, and the flat Runtime call made a node.

The headers of 13.5 have a node type for batches. The driver of this GB10 (13.0) does not record one, and a later driver may.
