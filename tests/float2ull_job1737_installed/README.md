# FP32 positive signaling NaN to uint64 with round-up and explicit FTZ

GB10 gate 1737 captured `7f800001` and `7f800000` through plain and explicit
flush-to-zero round-up conversions. The signaling NaN returns
`8000000000000000` and positive infinity returns `ffffffffffffffff` in
both settings. The relocated test checks all four words. Replacing the
NaN with positive infinity only for the FTZ conversion must produce one
mismatch.

Raw capture SHA-256 is `e86433279c7fd030138e0605860374cce04c15e6b15914700744a700b5714602`.
