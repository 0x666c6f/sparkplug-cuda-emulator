# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py CXX INCLUDE   INCLUDE: the include folder that CMake unpacked from cccl-3.5.0.tar.xz

The bundle has CUB and Thrust beside libcu++, so that hosted CI, which has no toolkit, can build what needs them: each
header below compiles behind nvcc.h and cccl.h from INCLUDE alone. Control: the same folder without cub/ must be refused
for each header, with CUB named as what is missing, so this test cannot pass on a bundle without CUB."""
import concurrent.futures, os, pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-w', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES', '-ffp-contract=off', '-fsyntax-only']
HEADERS = ['cub/cub.cuh', 'thrust/device_vector.h', 'thrust/sort.h', 'cuda/buffer', 'cuda/std/execution']
OWN = ['cub/cub.cuh', 'cub/version.cuh', 'thrust/version.h', 'thrust/device_vector.h', 'cuda/std/execution']
bad = []


def say(name, ok, text):
    print(f'{name}: {text}{"" if ok else "   NOT AS EXPECTED"}', flush=True)
    bad.extend([] if ok else [name])


def build(cxx, include, header):
    """The compiler's exit and its first error, for a source that includes the header alone."""
    p = subprocess.run([cxx, *FLAGS, f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-isystem', str(include), '-include', 'nvcc.h', '-include', 'cccl.h',
                        '-x', 'c++', '-'], input=f'#include <{header}>\n', capture_output=True, text=True, timeout=600)
    return p.returncode, next((l for l in p.stderr.splitlines() if 'error' in l), '')


def main():
    cxx, include = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
    for f in OWN:
        say(f'has {f}', (include / f).is_file(), 'there' if (include / f).is_file() else 'missing')
    with tempfile.TemporaryDirectory() as d, concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        without = pathlib.Path(d) / 'include'
        shutil.copytree(include, without, ignore=lambda folder, names: ['cub'] if pathlib.Path(folder) == include else [])
        whole = dict(zip(HEADERS, pool.map(lambda h: build(cxx, include, h), HEADERS)))
        bare = dict(zip(HEADERS, pool.map(lambda h: build(cxx, without, h), HEADERS)))
    for h in HEADERS:
        code, error = whole[h]
        say(h, code == 0, 'compiles from the bundle' if code == 0 else error[:300])
        code, error = bare[h]
        say(f'control, {h} without cub/', code != 0 and 'cub/' in error, f'refused: {error[:200]}' if code else 'compiles')
    print(len(bad), 'not as expected')
    return bool(bad)


if __name__ == '__main__':
    sys.exit(main())
