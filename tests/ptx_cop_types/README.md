# Global loads and stores with a cache operator or `.nc`, in every type

`ld.global.{ca,cg,cs,lu,cv}`, `ld.global.nc`, `ld.global.{ca,cg,cs}.nc` and `st.global.{wb,cg,cs,wt}`, without hints,
in all 47 types (scalars, `v2`, `v4` including 32-byte `v4` of 64-bit types, `v8` of 32-bit types, `b128`).
[docs/PTX_CACHE_TYPES.md](../../docs/PTX_CACHE_TYPES.md) has the scope.

- [forms.py](forms.py): the 705 candidates, ptxas 13.5's rule for the 611 it takes for `sm_121a` (`DIGEST`), and the 601 in scope.
- [generate.py](generate.py) writes `hints.cu`: each of the 601 once, against fixed bytes, 8- and 16-bit elements in
  16-, 32- and 64-bit registers in turn, FP values in FP and integer registers. `generate.py mutant.cu mutant` reads
  one `.nc` `.s8` as `.u8`.
- [oracle.py](oracle.py): the 38,464 record bytes (601 records of 64) from PTX's rules, without the emulator.
- [check.py](check.py): the translator over all candidates, and the emulator's records against the GB10's
  (gpuq gate 2597, `gb10.json`), the model, the mutant, refused spellings and a wrong lowering.

```sh
python3 generate.py hints.cu && nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -DHINTS='"hints.cu"' run.cu -o run && ./run && sha256sum hints.bin
```
