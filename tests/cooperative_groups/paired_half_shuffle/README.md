# Paired 16-bit types are rejected by group shuffles

CUDA 13.5 does not accept `__half2` or `__nv_bfloat162` in a group shuffle, reduction or scan: they are not trivially copyable in its headers, and nvcc 13.5.79 for `sm_121a` stops with "Type is not compatible with device shuffle". This was checked on Spark A for all 16 forms of [forms.cpp](forms.cpp): `shfl`, `reduce`, `inclusive_scan` and `exclusive_scan`, each on a static tile and on a coalesced group, for both types. The scalar controls with `__half` and `__nv_bfloat16` compile.

The emulator now rejects the same forms with the same message. `check.py` builds each form as a separate target, which must fail with that message, and the controls, which must compile. Removing the check from `<cooperative_groups.h>` makes this test fail.

```sh
for pair in 0 1; do for form in 0 1 2 3 4 5 6 7; do
  nvcc -std=c++17 -arch=sm_121a -x cu -DPAIR=$pair -DFORM=$form -c forms.cpp -o /dev/null
done; done
nvcc -std=c++17 -arch=sm_121a -x cu -DACCEPTED -c forms.cpp -o /dev/null
```
