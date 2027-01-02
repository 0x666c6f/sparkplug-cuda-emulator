# FP32 NaN-to-uint64 nearest-even with explicit FTZ

GB10 job 1620 captured plain and explicit flush-to-zero conversions for a
positive quiet NaN, positive signaling NaN, and negative quiet NaN. Each
returns `8000000000000000` in both settings.

Raw capture SHA-256 is `2a550d9a95c0c03abf7f6ccf7fb90498582da06c6a5d6bf1ceff02a13d7c1999`.
The relocated installed-package test checks all six words and requires a
deliberate FTZ zero substitution to disagree at all three encodings.
