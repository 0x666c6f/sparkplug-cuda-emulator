# SPDX-License-Identifier: Apache-2.0
"""Replay the GB10 cudaChooseDevice probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CASES = ('first_zero', 'null_prop', 'null_device', 'both_null', 'sm_121', 'sm_120', 'sm_99_9', 'sm_1_0',
         'negative', 'impossible', 'all_ones')
NULL = ('null_prop', 'null_device', 'both_null')


def expected(writes_on_error=False, refuses_in_callback=False):
    """One device: every non-null description chooses device 0; a null pointer is cudaErrorInvalidValue (1)."""
    text = ''
    for name in CASES:
        bad = name in NULL
        text += f'{name} {1 if bad else 0} {0 if not bad or writes_on_error else -7} current 0 0\n'
    return text + ('callback 0 0 800 -7\n' if refuses_in_callback else 'callback 0 0 0 0\n')


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    assert golden != expected(writes_on_error=True), 'a failed call must leave the output alone'
    assert golden != expected(refuses_in_callback=True), 'a host callback may choose a device'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        assert len(archives) == 1, archives
        inside = package / 'include/cuda-emulator'
        exe = work / 'probe'
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', inside, '-I', inside / 'include',
                        '-include', 'nvcc.h', '-include', 'device_names.h', '-x', 'c++', HERE / 'probe.cpp', '-x', 'none', archives[0], '-pthread',
                        '-o', exe], check=True)
        run = subprocess.run([exe], timeout=60, stdout=subprocess.PIPE, text=True)
        if run.stdout != golden or run.returncode != 0:
            raise AssertionError(f'exit {run.returncode}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), run.stdout.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
