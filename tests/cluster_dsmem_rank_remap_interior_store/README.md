# Interior shared-memory store after two peer mappings

Each interior block first maps its inbox address two ranks backward in the
interior ring. It then remaps that peer pointer to the next interior rank
after the original writer, and stores two rank-specific words. This tests a
store through the second mapping. The host checks both peer address queries
and verifies the expected predecessor's words, six adjacent words per block,
and the two inbox words at each endpoint.

The first-peer control sends both words to the first mapped peer. Both
routes are permutations, so each destination has one writer in either case.
The installed test requires all 64 destination words to fail against the
normal route, with the 288 untouched words still intact. It validates the
moved package and runs both cases from a relocated consumer.

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
