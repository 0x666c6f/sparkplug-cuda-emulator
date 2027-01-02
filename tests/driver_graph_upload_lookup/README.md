# Driver graph upload lookup

Spark A gate 3349 compiled the unchanged probe with CUDA 13.5 for sm_121a
and produced two identical 22-row captures. Their SHA-256 is
`47ccb63aeb68ae0a0ba6a6686f2d7a94487e664252ab2a1fd5df2a5a1e3d6b68`.

Both lookup routes start at CUDA 11.1. The default lookup and explicit
legacy lookup return the same function. The per-thread lookup returns a
distinct function and interprets a null stream as the per-thread default.
An explicit stream retains its identity in either route.

A legacy upload beside capture on a blocking stream reports 906 and
invalidates capture. An upload to the capturing stream reports 900,
including when the executable is null. An unrelated per-thread or
nonblocking stream can upload and leaves the capture valid. Ending
invalidated capture reports 901 and returns no graph.

The baseline differs on five rows. Live controls route the per-thread
default through the legacy function and suppress the same-stream error.
The test exercises capture on created streams with the Driver calls.
It makes no claim about beginning capture on per-thread default streams.
