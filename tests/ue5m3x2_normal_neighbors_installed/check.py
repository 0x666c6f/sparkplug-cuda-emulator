# SPDX-License-Identifier: Apache-2.0
"""Replay UE5M3 FP32 midpoint neighbors against the relocated installation."""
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
            raise SystemExit('UE5M3 midpoint-neighbor words differ from CUDA host and GB10')
        orig = header.read_text()
        target = 'return emu::small_float::ue5m3<8, 23>(emu::bits<uint32_t>(x), sat, mode);'
        if orig.count(target) != 1:
            raise SystemExit('could not locate the FP32 to UE5M3 narrowing')
        header.write_text(orig.replace(target, target.replace(
            'sat, mode)', 'sat, mode == cudaRoundNearest ? cudaRoundZero : mode)')))
        lines = golden.decode().split()
        # Toward-zero in place of nearest-even turns each above-midpoint code 08
        # into the largest subnormal 07 and leaves every other word unchanged.
        wrong = ''.join(f'{"0707" if i % 16 < 4 else w}\n' for i, w in enumerate(lines)).encode()
        if replay() != wrong or wrong == golden:
            raise SystemExit('nearest-to-zero fault did not change exactly the above-midpoint lanes')
        # Each pair also runs with its lanes reversed, so the GB10 words themselves give the lane-swap result:
        # every word with its two bytes exchanged, which is the word of the reversed pair.
        codes = [int(w, 16) for w in golden.split()]
        swapped = [((c & 0xff) << 8) | (c >> 8) for c in codes]
        if any(swapped[i] != codes[i ^ 1] for i in range(len(codes))):
            raise SystemExit('reversed pairs are not lane mirrors in the GB10 words')
        narrow = ('return __nv_cvt_float_to_ue5m3(x.x, sat, mode) |\n'
                  '         (__nv_cvt_float_to_ue5m3(x.y, sat, mode) << 8);')
        if orig.count(narrow) != 1:
            raise SystemExit('could not locate the float2 to UE5M3x2 lane order')
        header.write_text(orig.replace(narrow, narrow.replace('x.x', 'x.@').replace('x.y', 'x.x').replace('x.@', 'x.y')))
        wrong = ''.join(f'{c:04x}\n' for c in swapped).encode()
        if replay() != wrong or wrong == golden:
            raise SystemExit('narrowing lane swap did not exchange exactly the two lanes of every word')
        header.write_text(orig)
        if replay() != golden:
            raise SystemExit('restored header differs from CUDA host and GB10')
    print('32 UE5M3 words match CUDA host and GB10; the rounding fault changed only the above-midpoint lanes; '
          'a lane swap exchanged exactly the lanes of every word; restored header exact')


if __name__ == '__main__':
    main()
