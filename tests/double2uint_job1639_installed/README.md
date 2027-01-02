# FP64-to-uint32 nonfinite conversion replay

This installed-package CTest checks seven FP64 encodings through round-down,
round-up, nearest-even and toward-zero. Each row contains four unsigned and
four signed words in that order. Both quiet and signaling NaNs produce
`80000000` in the unsigned conversion. Infinity and zero serve as controls.

GB10 gate 1639 captured the two signaling NaNs. Its raw capture SHA-256 is
`e934b9aeb6eaf0271902e69a0cfcda47707bc09759059ff16a160179bbb8f72a`.
The other five inputs are pinned to retained GB10 rounding columns.
The relocated test checks 56 words. NaN-to-zero changes four results per
mode and signed substitution changes two per mode.
