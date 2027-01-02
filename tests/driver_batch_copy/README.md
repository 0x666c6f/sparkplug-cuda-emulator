# When a batch copy fails, and what has moved by then

Spark A GB10 gate 1518 captured two identical 3,401-byte traces under CUDA 13.5.79: 57 batches, each with the Driver and the Runtime API,
for `cuMemcpyBatchAsync` and `cuMemcpy3DBatchAsync`. Each row has the return code and the places that changed.

1. The arguments of the whole batch come first. If one is wrong, nothing moves: no entries, no attributes, a first attribute that is not
   for entry 0, indexes out of order, an unknown access order or flag, an empty extent, a row or layer shorter than the extent.
2. Then the entries, in order. The first one with wrong memory (null, past its end, without the access, or of size 0 in a flat batch)
   ends the call with INVALID_VALUE (1). **The entries before it have moved.** It is not a transaction, on GB10 as here.
3. An entry with rows moves as a whole or not at all. The span from its first to its last byte has to be there, gaps included.

The base accepted batches with wrong arguments, wrote to read-only pages (a crash), and crashed when a later row began in a hole. Models that check all memory first, or
the arguments of each entry when it is due, do not match the capture.

Batches on a stream that records are in `tests/driver_batch_recording`. One that starts at a reserved address without a mapping is not part
of the capture.
