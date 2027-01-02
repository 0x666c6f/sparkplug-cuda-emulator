# FP32 positive signaling NaN to signed int64 with nearest-even and FTZ

GB10 gate 1852 captured three inputs with plain and explicit flush-to-zero
nearest-even conversions. The positive signaling NaN `7f800001` returns the
raw signed-minimum word `8000000000000000`, positive infinity saturates to
`7fffffffffffffff`, and -1.5 returns `fffffffffffffffe` (-2) in both settings.

The installed replay checks all six nearest-even words. It separately checks
that replacing the NaN with positive infinity and rounding -1.5 toward zero
each changes one FTZ word. The capture records the toward-zero FTZ column
alongside the two nearest-even columns.

Raw capture SHA-256 is `2d2a2320d38a18bc7918045e2daf0292751cc52fe1af5ab7d7ccddf4e1a1ef69`.
