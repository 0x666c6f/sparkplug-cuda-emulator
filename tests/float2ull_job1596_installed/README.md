# FP32-to-uint64 explicit flush-to-zero replay

GB10 job 1596 captured ten FP32 inputs in plain and explicit FTZ conversion,
with round-down, round-up, nearest-even and toward-zero. Each row has the raw
FP32 input, eight unsigned results and eight signed control results. Within each
set, the plain words precede the FTZ words.

The smallest and largest positive subnormals round up to one in plain mode and
zero with FTZ. The smallest positive normal rounds up to one in both settings.
The signed substitution changes eight plain and five FTZ outputs.

Raw capture SHA-256 is `78c450410a011e68bd27e8c5d2e59b5bb6da478c28c26ea54125d623066b2292`. The words file is pinned by
`SHA256SUMS`. The installed replay uses the relocated package and consumer
and checks 80 unsigned words, 80 signed words and both deliberate faults.
