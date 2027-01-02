# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


UNSUPPORTED = 'flat flat_size0 flat_null_target flat_null_source flat_past_end rows rows_null_target'.split()
WRONG = 'flat_order0 flat_no_attributes flat_empty rows_width0 rows_order0 rows_empty'.split()


def expected(ends=False, memory_first=False):
    out = []
    for name in UNSUPPORTED + WRONG:
        rc = 1 if name in WRONG or (memory_first and name not in ('flat', 'rows')) else 900
        for api in ('driver', 'runtime'):
            state = '2 next 901 end 901 early 00' if ends and rc == 900 else '1 next 0 end 0 early 00 nodes launch 0 late 00'
            out.append(f'{name} {api} rc {rc} status {state}')
    return '\n'.join(out) + '\n'


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(ends=True), 'a refusal that ends the capture must differ'
    assert golden != expected(memory_first=True), 'a check of the memory before the refusal must differ'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        assert len(archives) == 1, archives
        exe = work / 'probe'
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', package / 'include/cuda-emulator/include',
                        HERE / 'probe.cpp', archives[0], '-pthread', '-o', exe], check=True)
        run = subprocess.run([exe], timeout=60, stdout=subprocess.PIPE, text=True)
        if run.stdout != golden or run.returncode != 0:
            raise AssertionError(f'exit {run.returncode}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), run.stdout.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
