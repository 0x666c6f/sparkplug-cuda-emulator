# Synchronous copies and sets while a stream records

Spark A GB10 gate 2012 captured two identical 3,760-byte traces under CUDA 13.5.79: 31 calls of the Driver and the Runtime with valid arguments and
buffers of at most 128 bytes.

- A synchronous copy or set uses the default stream, which waits for all streams that are not CU_STREAM_NON_BLOCKING. While such a stream
  records, the call returns STREAM_CAPTURE_IMPLICIT (906) and moves nothing. The recording is then an error until cuStreamEndCapture, which
  returns 901. The base made the call and let the recording go on.
- This holds in each mode of capture, from any thread, and for a copy between two buffers of the host.
- The Driver refuses also sizes of 0. The Runtime returns success for them and leaves the recording alone.
- Beside a recording on a stream with CU_STREAM_NON_BLOCKING the calls work.

Not here: copies of symbols and arrays, and what wins when an argument is wrong too.
