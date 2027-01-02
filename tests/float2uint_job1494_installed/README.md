# GB10 FP32 to uint32 with and without flush-to-zero

GPU gate 1494 captured the nine FP32 words in the second column of `words.tsv`.
Each row has four unsigned plain, four unsigned FTZ, four signed plain, and
four signed FTZ output words, in round-down, round-up, nearest-even, and
toward-zero order. Input tags record the earlier plain reference provenance.
The full device capture confirmed every output, including the signed controls.

The SHA-256 of the 576-byte row-major, little-endian device capture is
`bf0d11a6221135ed93fbc3c9c8def81251fdcca6e2b169fc3fa5e223eb199cf4`.
To reproduce it on a GB10, take column two into `inputs.tsv`, compile
`capture.cu` with `nvcc -arch=sm_121a -O2 capture.cu -o capture`, and run
`./capture inputs.tsv gb10.bin`.

The installed replay checks the 72 unsigned words and all 72 signed controls.
Signed substitution changes four plain and one flushed word. Omitting flushing
changes two positive-subnormal round-up words.
