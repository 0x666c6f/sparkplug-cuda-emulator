# Events of a recording, and how it ends

Spark A GB10 gate 1992 captured two identical 24,382-byte traces under CUDA 13.5.79: 40 short programs in each mode of capture, with the Driver
and the Runtime. `check.py` runs the same programs on a model of streams, events and the work that each stream waits for.

- A query of an event that a recording stream recorded, or a wait for it by the program, returns CAPTURED_EVENT (907) and ends the recording.
  After the recording such an event returns 1, until a stream that does not record records it again.
- An event from outside of the recording cannot be waited for in it: STREAM_CAPTURE_ISOLATION (905). One that was never recorded can.
- A query of an event from outside, or a wait, returns 900 and ends the recording in global mode, and in thread-local mode in the same thread.
- `cuStreamEndCapture` returns 903 on a stream that only joined the recording, which is then an error until it ends where it began. It returns
  904 if a stream has work that the first one does not wait for, and 908 in another thread unless the mode is relaxed. The graph is null
  after each error.

The base returned success for all of these but 903, which ended the recording there.

Rechecked on main 01a03b07 (31 Dec): merged there together with #1254, #1289, #1300, #1313 and #1324, this folder's tests and all of this pull request's named tests passed in Release, with 270 of the 275 driver_, runtime_, cu_, inline_ptx_, ptx_, kernel-name, libcu++ and CCCL tests (the 5 others are heavy PTX tests that hit their time limit at machine load 140 and are rerun on their own). The earlier hosted jobs were cancelled at the 30 minute limit of that time; this head reruns both checks on the repaired main.
