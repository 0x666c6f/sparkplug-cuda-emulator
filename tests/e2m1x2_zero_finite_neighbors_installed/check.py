# SPDX-License-Identifier: Apache-2.0
"""Replay FP32 neighbors of the 3.5 midpoint against the relocated installation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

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
        header = (relocated / include_path / 'small_float.h').resolve()
        if relocated.resolve() not in header.parents:
            raise SystemExit('small_float.h resolved outside the relocated installation')

        consumer = root / 'consumer'
        consumer.mkdir()
        shutil.copyfile(HERE / 'neighbors.cu', consumer / 'neighbors.cpp')
        shutil.copyfile(HERE / 'consumer.cmake', consumer / 'CMakeLists.txt')
        compiled = root / 'build'
        subprocess.run([cmake, '-S', str(consumer), '-B', str(compiled),
                        f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}',
                        f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, env=env)

        def replay():
            subprocess.run([cmake, '--build', str(compiled), '--parallel'], check=True, env=env)
            return subprocess.check_output([str(compiled / 'neighbors')], env=env)

        golden = (HERE / 'golden.hex').read_bytes()
        if replay() != golden:
            raise SystemExit('E2M1 signed-zero neighbor bytes differ from CUDA host and GB10')
        source = consumer / 'neighbors.cpp'
        original = source.read_text()
        negative_zero = '0x80000000u'
        if original.count(negative_zero) != 4:
            raise SystemExit('could not locate the four negative-zero inputs')
        source.write_text(original.replace(negative_zero, '0x00000000u'))
        words = [int(row, 16) for row in golden.splitlines()]
        zero_signs = (0x08, 0x80, 0x08, 0x80, 0, 0, 0, 0) * 4
        if len(words) != len(zero_signs) or any(word & mask != mask for word, mask in zip(words, zero_signs)):
            raise SystemExit('golden bytes do not preserve the negative-zero input signs')
        expected = ''.join(f'{word ^ mask:02x}\n' for word, mask in zip(words, zero_signs)).encode('ascii')
        if replay() != expected:
            raise SystemExit('replacing negative zero did not clear just its own sign bit')
        source.write_text(original)

        # Each pair also runs with its lanes reversed, so the GB10 bytes themselves give the lane-swap result:
        # every byte with its two nibbles exchanged, which is the byte of the reversed pair.
        codes = [int(row, 16) for row in golden.split()]
        swapped = [((c & 15) << 4) | (c >> 4) for c in codes]
        if any(swapped[i] != codes[i ^ 1] or swapped[i] == codes[i] for i in range(len(codes))):
            raise SystemExit('reversed pairs are not distinct lane mirrors in the GB10 bytes')
        fp4 = (header.parent / 'include/cuda_fp4.h').resolve()
        if relocated.resolve() not in fp4.parents:
            raise SystemExit('cuda_fp4.h resolved outside the relocated installation')
        lanes = ('const unsigned lo = __nv_cvt_float_to_fp4(x.x, kind, mode);\n'
                 '  return lo | (__nv_cvt_float_to_fp4(x.y, kind, mode) << 4);')
        installed = fp4.read_text()
        if installed.count(lanes) != 1:
            raise SystemExit('could not locate the float2 to FP4x2 lane order')
        fp4.write_text(installed.replace(lanes, lanes.replace('x.x', 'x.@').replace('x.y', 'x.x').replace('x.@', 'x.y')))
        wrong = ''.join(f'{c:02x}\n' for c in swapped).encode('ascii')
        if replay() != wrong or wrong == golden:
            raise SystemExit('narrowing lane swap did not exchange exactly the two nibbles of every byte')
        fp4.write_text(installed)
        if replay() != golden:
            raise SystemExit('restored header differs from CUDA host and GB10')

    print('Thirty-two E2M1 bytes match CUDA host and GB10; the control clears only the negative-zero input sign; '
          'a lane swap in the installed header exchanged exactly the nibbles of every byte; restored header exact')


if __name__ == '__main__':
    main()
