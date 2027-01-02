# SPDX-License-Identifier: Apache-2.0
"""cluster_ptx_getctarank, built against a relocated install of the emulator.

    check.py replay BUILD CONFIG CXX LIBDIR LIBCUDACXX    both.cu against GB10 gate 2411 (../cluster_ptx_getctarank/gb10.json)
    check.py controls BUILD CONFIG CXX LIBDIR LIBCUDACXX  the wrong-space and wrong-rank refusals of controls.cu

The sources, the GB10 data and the comparison are those of tests/cluster_ptx_getctarank, unchanged: this test installs
the build, moves the package, and compiles both.cu and controls.cu with its headers and libcuda_emulator_sim.a alone.
Besides the field-17 control of that test (getctarank of the block's own address), the replay has to find a changed
field 16 (getctarank of the peer's address)."""
import importlib.util
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'cluster_ptx_getctarank'
spec = importlib.util.spec_from_file_location('getctarank_check', SOURCE / 'check.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def main():
    if len(sys.argv) != 7 or sys.argv[1] not in ('replay', 'controls'):
        sys.exit(__doc__)
    mode, build, config, cxx, libdir, libcudacxx = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix='cluster-ptx-getctarank-installed-') as tmp:
        work = Path(tmp)
        subprocess.run(['cmake', '--install', build, '--config', config or 'Release', '--prefix', str(work / 'stage')],
                       check=True, stdout=subprocess.DEVNULL)
        package = (work / 'stage').rename(work / 'relocated package')
        include = package / 'include/cuda-emulator'
        library = package / libdir / 'libcuda_emulator_sim.a'
        if not (include / 'nvcc.h').is_file() or not library.is_file():
            sys.exit(f'FAIL the install has no nvcc.h or libcuda_emulator_sim.a under {package}')
        base.FLAGS = [f for f in base.FLAGS if not f.startswith('-I')] + [f'-I{include}', f'-I{include / "include"}']
        base.HERE = SOURCE
        opt = '0' if config == 'Debug' else '2'
        if mode == 'controls':
            base.controls(work, cxx, opt, library, libcudacxx)
            return
        base.replay(work, cxx, opt, library, libcudacxx)
        words, digest = base.normal((work / 'emu.bin').read_bytes())
        wrong = list(words)
        wrong[16] ^= 1  # the first thread's getctarank of its peer's address
        if base.normal(struct.pack(f'<{len(wrong)}I', *wrong))[1] == base.GOLD['set_sha256']:
            sys.exit('FAIL the comparison did not find a changed field 16')
        print('PASS installed: a changed field 16 (peer rank) was found too')


if __name__ == '__main__':
    main()
