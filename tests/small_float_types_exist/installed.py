# SPDX-License-Identifier: Apache-2.0
"""Replay the small-float type macros from a relocated installation, then remove each macro from its installed header."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MACROS = (('cuda_fp8.h', 'FP8', 1), ('cuda_fp6.h', 'FP6', 2), ('cuda_fp4.h', 'FP4', 4))
GUARDED = {1: (2, 3, 4, 5), 2: (6, 7), 4: (8, 9, 10)}  # words that each macro's code path writes


def expected_without(golden, bit):
    """GB10's lines with one macro absent: its bit clears, its spelling becomes the macro name, and its conversions fall back."""
    host, *out = [int(row, 16) for row in golden.split()]
    name, shift = {1: ('FP8', 0), 2: ('FP6', 4), 4: ('FP4', 8)}[bit]
    host &= ~bit
    out[0] &= ~bit
    out[1] += (len(f'__CUDA_{name}_TYPES_EXIST__') + 1 - 1) << shift
    for index in GUARDED[bit]:
        out[index] = 0xee
    return ''.join(f'{value:x}\n' for value in [host] + out).encode('ascii')


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)
    golden = (HERE / 'gb10.txt').read_bytes()

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        stage = root / 'stage'
        install = [cmake, '--install', build, '--prefix', '/package']
        if config:
            install += ['--config', config]
        subprocess.run(install, check=True, capture_output=True, env=dict(env, DESTDIR=str(stage)))
        relocated = root / 'relocated'
        shutil.move(stage / 'package', relocated)
        include_path = Path(includedir)
        if include_path.is_absolute():
            include_path = include_path.relative_to('/package')
        headers = relocated / include_path / 'include'
        for header, _, _ in MACROS:
            if relocated.resolve() not in (headers / header).resolve().parents:
                raise SystemExit(f'{header} resolved outside the relocated installation')

        consumer = root / 'consumer'
        consumer.mkdir()
        shutil.copyfile(HERE / 'probe.cu', consumer / 'probe.cpp')
        shutil.copyfile(HERE / 'consumer.cmake', consumer / 'CMakeLists.txt')
        compiled = root / 'build'
        subprocess.run([cmake, '-S', str(consumer), '-B', str(compiled),
                        f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}',
                        f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, capture_output=True, env=env)

        def replay():
            subprocess.run([cmake, '--build', str(compiled), '--parallel'], check=True, capture_output=True, env=env)
            return subprocess.check_output([str(compiled / 'probe')], env=env)

        output = replay()
        if output != golden:
            raise SystemExit('installed small-float type macros differ from GB10:\n' + output.decode())

        for header, name, bit in MACROS:
            path = headers / header
            original = path.read_text()
            define = f'#define __CUDA_{name}_TYPES_EXIST__\n'
            if original.count(define) != 1:
                raise SystemExit(f'could not locate the {name} macro in the installed {header}')
            path.write_text(original.replace(define, ''))
            control = replay()
            path.write_text(original)
            if control == golden:
                raise SystemExit(f'removing the {name} macro was not detected')
            if control != expected_without(golden, bit):
                raise SystemExit(f'removing the {name} macro changed unexpected words:\n' + control.decode())
        if replay() != golden:
            raise SystemExit('restored headers do not replay GB10')
    print('installed small-float type macros match GB10; removing each of the three macros is detected')


if __name__ == '__main__':
    main()
