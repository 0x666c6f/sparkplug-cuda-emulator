# Unsigned 64-bit minimum on four-lane tiles

This fixture uses Cooperative Groups `reduce`, `tiled_partition<4>` and
`less<unsigned long long>`. Earlier GB10 job 357 covered unsigned minimum
with high and low words derived from a common input. The new vectors include
mixed and uniform sign bits, candidates tied in the upper word, and a
comparison where the upper and lower words order the operands differently.

Each 2,048-byte record has four blocks of 32 lanes. Only the first tile
in each block writes its result. The checker compares all 16 active
results, 112 inactive values and 256 guards against frozen CPU expectations.
Comparing as signed changes eight active results. CTest runs ascending,
descending and seeded schedules from the installed package.

Spark A GB10 job 1136 captured both records with CUDA 13.5.79. CTest
checks each capture against the frozen CPU expectation before replay.
To rebuild the capture executable, run
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_min`.

Two CPU-only controls compare only one 32-bit word of each candidate
in block 3. The upper-word control keeps the first candidate in rank
zero's reduction on ties and returns `0x0000000500000003`. The
lower-word control returns `0x0000000600000000`. Both values are
broadcast from rank zero to all four lanes. The checker requires each
control to change exactly those four results from the captured minimum
`0x0000000500000001`. Every other active value, inactive value and
guard must match the capture.
