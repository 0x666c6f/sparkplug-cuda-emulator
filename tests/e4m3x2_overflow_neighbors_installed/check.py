# SPDX-License-Identifier: Apache-2.0
"""Replay E4M3 FP32 neighbors of the overflow midpoint against the relocated installation."""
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
        header = (relocated / include_path / 'include/cuda_fp8.h').resolve()
        if relocated.resolve() not in header.parents:
            raise SystemExit('cuda_fp8.h resolved outside the relocated installation')

        consumer = root / 'consumer'
        consumer.mkdir()
        shutil.copyfile(HERE / 'overflow.cu', consumer / 'overflow.cpp')
        shutil.copyfile(HERE / 'consumer.cmake', consumer / 'CMakeLists.txt')
        compiled = root / 'build'
        subprocess.run([cmake, '-S', str(consumer), '-B', str(compiled),
                        f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}',
                        f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, env=env)

        def replay():
            subprocess.run([cmake, '--build', str(compiled), '--parallel'], check=True, env=env)
            return subprocess.check_output([str(compiled / 'overflow')], env=env)

        golden = (HERE / 'golden.hex').read_bytes()
        if replay() != golden:
            raise SystemExit('E4M3 overflow-neighbor words differ from CUDA host and GB10')
        orig = header.read_text()
        target = 'if (code > limit) code = sat == __NV_NOSAT ? limit + 1 : limit;'
        if orig.count(target) != 1:
            raise SystemExit('could not locate the FP8 saturation branch')
        wrong_source = 'if (code > limit) code = e5 && sat == __NV_NOSAT ? limit + 1 : limit;'
        header.write_text(orig.replace(target, wrong_source))
        words = golden.splitlines(keepends=True)
        wrong = b''.join(words[4:] * 2)
        if replay() != wrong or wrong == golden:
            raise SystemExit('forced saturation did not change exactly the unsaturated words')
        # Each pair also runs with its lanes reversed, so the GB10 words themselves give the lane-swap result:
        # every word with its two bytes exchanged, which is the word of the reversed pair.
        codes = [int(w, 16) for w in golden.split()]
        swapped = [((c & 0xff) << 8) | (c >> 8) for c in codes]
        if any(swapped[i] != codes[i ^ 1] for i in range(len(codes))):
            raise SystemExit('reversed pairs are not lane mirrors in the GB10 words')
        narrow = ('return __nv_cvt_float_to_fp8(x.x, sat, kind) |\n'
                  '         (__nv_cvt_float_to_fp8(x.y, sat, kind) << 8);')
        if orig.count(narrow) != 1:
            raise SystemExit('could not locate the float2 to FP8x2 lane order')
        header.write_text(orig.replace(narrow, narrow.replace('x.x', 'x.@').replace('x.y', 'x.x').replace('x.@', 'x.y')))
        wrong = ''.join(f'{c:04x}\n' for c in swapped).encode()
        if replay() != wrong or wrong == golden:
            raise SystemExit('narrowing lane swap did not exchange exactly the two lanes of every word')
        header.write_text(orig)
        if replay() != golden:
            raise SystemExit('restored header differs from CUDA host and GB10')
    print('Eight E4M3 words match CUDA host and GB10; the fault changed only unsaturated overflow lanes; '
          'a lane swap exchanged exactly the lanes of every word; restored header exact')



if __name__ == '__main__':
    main()
