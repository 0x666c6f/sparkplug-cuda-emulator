# SPDX-License-Identifier: Apache-2.0
"""Replay E2M3 the FP32 neighbors of the last finite E2M3 midpoint against the relocated installation."""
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
        shutil.copyfile(HERE / 'underflow.cu', consumer / 'underflow.cpp')
        shutil.copyfile(HERE / 'consumer.cmake', consumer / 'CMakeLists.txt')
        compiled = root / 'build'
        subprocess.run([cmake, '-S', str(consumer), '-B', str(compiled),
                        f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}',
                        f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, env=env)

        def replay():
            subprocess.run([cmake, '--build', str(compiled), '--parallel'], check=True, env=env)
            return subprocess.check_output([str(compiled / 'underflow')], env=env)

        golden = (HERE / 'golden.hex').read_bytes()
        if replay() != golden:
            raise SystemExit('E2M3 upper-transition words differ from CUDA host and GB10')
        source = consumer / 'underflow.cpp'
        original = source.read_text()
        nearest = 'cudaRoundNearest, cudaRoundZero'
        if original.count(nearest) != 1:
            raise SystemExit('could not locate the nearest-even rounding mode')
        source.write_text(original.replace(nearest, 'cudaRoundZero, cudaRoundZero'))
        rows = golden.splitlines(keepends=True)
        wrong = b''.join(rows[4:8] + rows[4:])
        if replay() != wrong or wrong == golden:
            raise SystemExit('substituting toward-zero did not change just the nearest-even words')
        source.write_text(original)

        # Each pair also runs with its lanes reversed, so the GB10 words themselves give the lane-swap result:
        # every word with its two bytes exchanged, which is the word of the reversed pair.
        codes = [int(w, 16) for w in golden.split()]
        swapped = [((c & 0xff) << 8) | (c >> 8) for c in codes]
        if any(swapped[i] != codes[i ^ 1] or swapped[i] == codes[i] for i in range(len(codes))):
            raise SystemExit('reversed pairs are not distinct lane mirrors in the GB10 words')
        fp6 = (header.parent / 'include/cuda_fp6.h').resolve()
        if relocated.resolve() not in fp6.parents:
            raise SystemExit('cuda_fp6.h resolved outside the relocated installation')
        lanes = ('const unsigned lo = __nv_cvt_float_to_fp6(x.x, kind, mode);\n'
                 '  return lo | (__nv_cvt_float_to_fp6(x.y, kind, mode) << 8);')
        packed = fp6.read_text()
        if packed.count(lanes) != 1:
            raise SystemExit('could not locate the float2 to FP6x2 lane order')
        fp6.write_text(packed.replace(lanes, lanes.replace('x.x', 'x.@').replace('x.y', 'x.x').replace('x.@', 'x.y')))
        wrong = ''.join(f'{c:04x}\n' for c in swapped).encode()
        if replay() != wrong or wrong == golden:
            raise SystemExit('narrowing lane swap did not exchange exactly the two lanes of every word')
        fp6.write_text(packed)
        if replay() != golden:
            raise SystemExit('restored header differs from CUDA host and GB10')

    print('Sixteen E2M3 words match CUDA host and GB10; the control distinguishes nearest-even from toward-zero; '
          'a lane swap in the installed header exchanged exactly the lanes of every word; restored header exact')


if __name__ == '__main__':
    main()
