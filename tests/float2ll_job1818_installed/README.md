# FP32 negative signaling NaN to signed int64 with nearest-even and FTZ

GB10 gate 1818 captured the three inputs with plain and explicit flush-to-zero
nearest-even conversions. The negative signaling NaN `ff800001` returns the
raw signed-minimum word `8000000000000000`, positive infinity saturates to
`7fffffffffffffff`, and 1.5 returns `0000000000000002` in both settings.

The installed replay checks all six nearest-even words. It separately checks
that replacing the NaN with positive infinity and rounding 1.5 toward zero
each changes one FTZ word. The capture records the toward-zero FTZ column
alongside the two nearest-even columns.

Raw capture SHA-256 is `533d308e83d2400bd0b1957240d3725319e9f18ca2854821148eff33b833ac9a`.
