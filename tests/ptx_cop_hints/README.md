# Hinted global loads and stores with a cache operator or `.nc`

Eviction priorities, an L2 cache policy and prefetch sizes on `ld.global.{ca,cg,cs,lu,cv}`, `ld.global.nc` and
`st.global.{wb,cg,cs,wt}`. Like the plain forms of [ptx_global_hints](../ptx_global_hints/README.md), they change where
a GB10 keeps a line, not the bytes. [docs/PTX_GLOBAL_HINTS.md](../../docs/PTX_GLOBAL_HINTS.md) has the rules.

- [forms.py](forms.py): the 153,408 candidate spellings, ptxas 13.5's rule for the 12,780 it takes for `sm_121a`
  (equal to ptxas on every one, `DIGEST`), and the 3,014 in scope: a cache operator or `.nc`, at least one hint, and
  a hint-free access that main lowers.
- [generate.py](generate.py) writes `hints.cu`: each in-scope spelling once, against fixed bytes.
  `generate.py mutant.cu mutant` reads one `.nc` `.s8` as `.u8`.
- [oracle.py](oracle.py): the 96,448 record bytes from PTX's rules, without the emulator.
- [check.py](check.py): the translator over all candidates, and the emulator's records against the GB10's
  (gpuq gate 2568, `gb10.json`), the model, the mutant, refused spellings and a wrong lowering.

```sh
python3 generate.py hints.cu && nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -DHINTS='"hints.cu"' run.cu -o run && ./run && sha256sum hints.bin
```
