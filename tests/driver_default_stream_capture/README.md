# Asynchronous calls on the default stream while a stream records

Spark A GB10 gate 1998 captured two identical 7,763-byte traces under CUDA 13.5.79: 42 asynchronous calls of the Driver and the Runtime with
valid arguments and buffers of 64 bytes.

- The default stream waits for all streams that are not CU_STREAM_NON_BLOCKING. While such a stream records, a call on the default stream
  returns STREAM_CAPTURE_IMPLICIT (906) and does nothing. All those recordings are then an error until cuStreamEndCapture, which returns 901.
  The base made the call and let the recordings go on.
- The mode of the capture and the thread do not matter. The null handle and CU_STREAM_LEGACY are the same.
- Recordings on streams with CU_STREAM_NON_BLOCKING go on, and so do calls on other streams and on the default stream of the thread.

Not here: allocations, frees and waits beside a non-blocking recording, which return 900 on a GB10 unless the mode is relaxed. Calls that are
not asynchronous, launches of graphs, and cuStreamGetFlags, cuStreamGetId and cuStreamIsCapturing also return 906 on a GB10.
