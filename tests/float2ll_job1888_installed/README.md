# FP32 positive signaling NaN to signed int64 with round-up and FTZ

GB10 gate 1888 captured three inputs with plain and explicit flush-to-zero
round-up conversions. The positive signaling NaN `7f800001` returns the raw
signed-minimum word `8000000000000000`, positive infinity saturates to
`7fffffffffffffff`, and 1.25 rounds to 2 in both settings.

The installed replay checks all six round-up words. It separately checks
that replacing the NaN with positive infinity and rounding 1.25 to nearest
even each changes one FTZ word. The capture records the nearest-even FTZ
column alongside the two round-up columns.

Raw capture SHA-256 is `533d308e83d2400bd0b1957240d3725319e9f18ca2854821148eff33b833ac9a`.
