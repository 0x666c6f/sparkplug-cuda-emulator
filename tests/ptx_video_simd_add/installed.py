# SPDX-License-Identifier: Apache-2.0
"""Replay SIMD video add and subtract (GB10 job 2546) against a relocated installed package instead of the build tree."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import check  # noqa: E402
import generate  # noqa: E402
import oracle  # noqa: E402

# One wrong source, counted in the output words; the build-tree check holds the same count.
MUTANT = 'vadd2.s32.sat as u32'


def main():
    cc, cmake, build, config, opt = sys.argv[1:]
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'LIBRARY_PATH'):
        os.environ.pop(key, None)
    cases = list(generate.forms())
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        stage = work / 'stage'
        subprocess.run([cmake, '--install', build, '--config', config, '--prefix', '/package'], check=True,
                       stdout=subprocess.DEVNULL, env={**os.environ, 'DESTDIR': str(stage)}, timeout=240)
        package = work / 'relocated package'
        shutil.move(str(stage / 'package'), str(package))
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        headers = list(package.rglob('ptx_video.h'))
        check.need(len(archives) == len(headers) == 1, f'installed package: {archives} {headers}')
        include = headers[0].parent
        flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
                 '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', include, '-I', include / 'include']

        source = work / 'video_simd_add.cu'
        check.run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        check.need(hashlib.sha256(text.encode()).hexdigest() == check.GOLD['source']['video_simd_add.cu'],
                   'generated source differs from the captured one')
        # Every header the replay reads comes from the relocated package or the system, never from this checkout.
        deps = subprocess.run([*flags, '-x', 'c++', '-M', '-DCUDA_EMULATOR_TRANSLATE_PTX', source], cwd=work,
                              check=True, capture_output=True, text=True, timeout=240).stdout
        # Make escapes spaces in paths ('relocated package') as '\ '.
        used = [p.replace('\0', ' ') for p in deps.replace('\\\n', ' ').replace('\\ ', '\0').split()[1:]]
        check.need(not [p for p in used if str(ROOT) in os.path.realpath(p)], 'a header came from the source tree')
        check.need(any(os.path.realpath(p) == os.path.realpath(headers[0]) for p in used), 'installed ptx_video.h unused')

        words, report = check.build(work, flags, archives[0], 'video', text)
        check.need(report == {'lowered': dict.fromkeys(cases, 1), 'refused': {}}, report)
        check.need(hashlib.sha256(words.tobytes()).hexdigest() == check.GOLD['sha256']['video_simd_add.out'],
                   'installed emulator differs from the GB10 words')
        inputs, outputs = words[:3 * check.ROWS], words[3 * check.ROWS:]
        check.need(outputs == oracle.expected(inputs), 'GB10 words differ from the exact integer rule')
        for rule, count in check.RULES.items():
            wrong = sum(a != b for a, b in zip(outputs, oracle.expected(inputs, rule)))
            check.need(wrong == count, f'rule {rule}: {wrong} words differ, expected {count}')
        old, new = check.MUTANTS[MUTANT]
        check.need(text.count(old) == 1, 'cannot locate ' + old)
        mutant, _ = check.build(work, flags, archives[0], 'mutant', text.replace(old, new))
        changed = sum(a != b for a, b in zip(words, mutant))
        check.need(changed == check.GOLD['mutants'][MUTANT], f'mutant {MUTANT}: {changed} words differ')
    print(f'installed package: {len(cases)} forms match GB10 on {check.ROWS} rows; '
          f'{len(check.RULES)} wrong rules and 1 wrong source rejected')


if __name__ == '__main__':
    main()
