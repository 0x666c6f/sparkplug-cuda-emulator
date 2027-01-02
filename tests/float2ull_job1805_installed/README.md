# FP32 negative signaling NaN to uint64 with nearest-even and explicit FTZ

GB10 gate 1805 captured three inputs with plain and explicit flush-to-zero
nearest-even conversions. The negative signaling NaN `ff800001` returns
`8000000000000000`, positive infinity returns `ffffffffffffffff`, and 1.5
returns `0000000000000002` in both settings.

The installed replay checks all six words and exercises two substitutions
independently. Replacing the NaN with positive infinity changes one FTZ word.
Using toward-zero for 1.5 changes one FTZ word from 2 to 1, as captured in
GB10 gate 1698.

Raw capture SHA-256 is `90b3ef20d3f00ef2ccddc0928864dfc72780a5b61a61c9bf92c3e1f319f06b9a`.
