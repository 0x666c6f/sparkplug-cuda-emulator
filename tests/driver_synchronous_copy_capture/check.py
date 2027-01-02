# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

CALLS = '''cuMemcpy cuMemcpyHtoD cuMemcpyHtoD_plain cuMemcpyDtoH cuMemcpyDtoH_plain cuMemcpyDtoD cuMemcpyPeer cuMemcpy2D cuMemcpy2DUnaligned
cuMemcpy3D cuMemsetD8 cuMemsetD16 cuMemsetD32 cuMemsetD2D8 cuMemsetD2D16 cuMemsetD2D32 cudaMemcpy cudaMemcpy_to_device cudaMemcpy_to_host
cudaMemcpy_host_to_host cudaMemcpy2D cudaMemcpy3D cudaMemcpyPeer cudaMemset cudaMemset2D cudaMemset3D cuMemcpyHtoD_nothing
cuMemsetD8_nothing cudaMemcpy_nothing cudaMemcpy2D_nothing cudaMemset_nothing'''


def expected(wrong=None):
    """Each call uses the default stream, which waits for all blocking streams. The Runtime does nothing for nothing."""
    text = ''
    for name in CALLS.split():
        nothing = name.endswith('_nothing')
        text += name
        for blocking in (True, False):
            for mode in ('global', 'thread', 'relaxed'):
                for elsewhere in (False, True):
                    bad = blocking or wrong == 'flags'
                    if nothing and (name.startswith('cuda') or wrong == 'nothing'):
                        bad = False
                    if wrong == 'mode' and (mode == 'relaxed' or mode == 'thread' and elsewhere):
                        bad = False
                    if wrong == 'host' and name == 'cudaMemcpy_host_to_host':
                        bad = False
                    broken = bad and wrong != 'goes_on'
                    text += f' {906 if bad else 0}/{2 if broken else 1}/{901 if broken else 0}'
                    text += '+' if not nothing and (not bad or wrong == 'moves') else ''
        text += '\n'
    for mode in range(3):
        text += f'several {mode} 906 212 again 906 end 901 still 906 end 901 then 0 end 0 changed 1\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # also for non-blocking streams, not for nothing, by mode and thread, not between buffers of the host, a recording
    # that goes on, a call that still acts
    for wrong in ('flags', 'nothing', 'mode', 'host', 'goes_on', 'moves'):
        assert golden != expected(wrong), wrong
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
