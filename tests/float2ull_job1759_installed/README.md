# Positive FP32 signaling NaN to uint64 with toward-zero and explicit FTZ

GB10 gate 1759 captured the FP32 encodings `7f800001`, `7f800000`, and
`3fc00000` through plain and explicit flush-to-zero toward-zero
conversions. Positive signaling NaN returns `8000000000000000`, positive
infinity returns `ffffffffffffffff`, and 1.5 returns `0000000000000001`
in both settings.

The installed replay checks all six words and exercises three deliberate
substitutions. Positive infinity replaces the NaN, and round-up and
nearest-even each replace toward-zero for 1.5. Each changes one FTZ word.

Raw capture SHA-256 is `f2b101d5de4033ad86732ef6cc091347c3860e14783b236ad37a08318a12f024`.
The input encodings and the results are pinned together by `SHA256SUMS`.
