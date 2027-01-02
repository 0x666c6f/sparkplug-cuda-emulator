# The libcu++, CUB and Thrust headers for the tests

`cccl-3.5.0.tar.xz` has headers and licenses of [NVIDIA/cccl](https://github.com/NVIDIA/cccl), unchanged. Its SHA-256, which CMake checks before it unpacks the file, is `90dd0ff461ec64a207be8e404686746f529488de2c26f393fb7886a7176799bb`:

- `libcudacxx/include`, `cub/cub` and `thrust/thrust` of tag v3.5.0, commit 28101b07413743e1dcca8ca8af1cfc63e8cff2d1, the version that CUDA 13.5 has, with the licenses of the three;
- in it `cuda/ptx`, `cuda/ptxs` and `cuda/__ptx` of tag v3.6.1, commit 51ff67e003ddce4f4e54250fb18b3b4906bfc7ef. CUDA 13.5 has these newer than its version says: with those of v3.5.0
  `cuda_ptx_header` does not compile.

Without comments and spaces, CUDA's own copy differs from this in `cuda/ptx`, below `cuda/__ptx` and in `cuda/std/__cccl/ptx_isa.h` alone. Its `cub` and `thrust` are these files, byte for byte.

With `CUDA_EMULATOR_FIXTURES=ON` CMake unpacks it, into the build folder or, if that is inside the source tree, below `TMPDIR` or `/tmp`, and the tests of libcu++ run, so hosted CI runs them without a toolkit.
`-DCUDA_EMULATOR_LIBCUDACXX=DIR` takes another copy. The library and the installed package do not have or need it.

CUB and Thrust are in it, so `cccl_replay`, `cccl_faults` and `cccl_stops`, and `cuda_cxx_replay` and `cuda_cxx_faults` (`<cuda/buffer>` includes a header of CUB) run in hosted CI too. On four cores of a GB10 machine, Debug, the five and `cuda_cxx_stops` take 7 minutes and about 10 minutes of processor time. `<cuda/std/execution>` needs CUB as well. `cccl_bundle` (`check.py`) makes sure that the unpacked folder has CUB and Thrust and that `cub/cub.cuh`, `thrust/device_vector.h`, `thrust/sort.h`, `<cuda/buffer>` and `<cuda/std/execution>` compile from it behind `nvcc.h` and `cccl.h`; the same folder without `cub/` must be refused for each, and the earlier archive, which had no CUB, fails it. CMake still leaves the five out when a folder given with `-DCUDA_EMULATOR_LIBCUDACXX` has no CUB, and says so.

Made again, byte for byte, with GNU tar 1.35 and xz 5.4:

```sh
git clone https://github.com/NVIDIA/cccl
mkdir -p new cccl-3.5.0
git -C cccl archive v3.5.0 LICENSE libcudacxx/LICENSE.TXT libcudacxx/include | tar -x -C cccl-3.5.0
git -C cccl archive v3.6.1 libcudacxx/include/cuda | tar -x -C new
git -C cccl archive v3.5.0 cub/LICENSE.TXT cub/cub thrust/LICENSE thrust/thrust | tar -x -C new
cd cccl-3.5.0 && mv libcudacxx/include . && mv libcudacxx/LICENSE.TXT LICENSE-libcudacxx.txt && rmdir libcudacxx && cd ..
rm -r cccl-3.5.0/include/cuda/__ptx && cp -r new/libcudacxx/include/cuda/{__ptx,ptx,ptxs} cccl-3.5.0/include/cuda/
cp -r new/cub/cub new/thrust/thrust cccl-3.5.0/include/ && cp new/cub/LICENSE.TXT cccl-3.5.0/LICENSE-cub.txt && cp new/thrust/LICENSE cccl-3.5.0/LICENSE-thrust.txt
chmod -R u=rwX,go=rX cccl-3.5.0
tar --sort=name --mtime='2026-01-01 00:00Z' --owner=0 --group=0 --numeric-owner --format=ustar -cf - cccl-3.5.0 | xz -9e -T1 > cccl-3.5.0.tar.xz
```
