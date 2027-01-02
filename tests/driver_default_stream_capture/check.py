# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MOVES = '''cuMemcpyAsync cuMemcpyHtoDAsync cuMemcpyDtoHAsync cuMemcpyDtoDAsync cuMemcpyPeerAsync cuMemcpy2DAsync cuMemcpy3DAsync cuMemsetD8Async
cuMemsetD16Async cuMemsetD32Async cuMemsetD2D8Async cuMemsetD2D16Async cuMemsetD2D32Async cuStreamWriteValue32 cuStreamWaitValue32-
cuStreamBatchMemOp cuLaunchHostFunc cuStreamAddCallback cuEventRecord- cuStreamWaitEvent- cuStreamWaitEvent_fresh- cuMemPrefetchAsync-
cuMemAllocAsync* cuMemAllocFromPoolAsync* cuMemFreeAsync* cuStreamSynchronize* cuStreamQuery* cudaMemcpyAsync cudaMemcpy2DAsync cudaMemcpy3DAsync
cudaMemsetAsync cudaMemset2DAsync cudaMemset3DAsync cudaLaunchHostFunc cudaStreamAddCallback cudaEventRecord- cudaStreamWaitEvent-
cudaMemPrefetchAsync- cudaMallocAsync* cudaFreeAsync* cudaStreamSynchronize* cudaStreamQuery*'''


def expected(wrong=None):
    """The default stream waits for all blocking streams, so a call on it is an error while one of them records."""
    text = ''
    for word in MOVES.split():
        name, waits, moves = word.rstrip('*-'), word[-1] == '*', word[-1] not in '*-'
        text += name
        for stream in ('null', 'legacy', 'per_thread', 'idle'):
            for blocking in (True, False):
                if waits and (not blocking or stream in ('per_thread', 'idle')):
                    continue
                for mode in ('global', 'thread', 'relaxed'):
                    default = stream in ('null', 'legacy') if wrong != 'null' else stream == 'null'
                    bad = default and (blocking or wrong == 'flags') and not (wrong == 'relaxed' and mode == 'relaxed')
                    error = 906 if bad else 0
                    broken = bad and wrong != 'goes_on'
                    text += f' {error}/{2 if broken else 1}/{901 if broken else 0}'
                    text += '+' if moves and (not bad or wrong == 'moves') else ''
        text += '\n'
    for mode in range(3):
        for elsewhere in (0, 1):
            bad = not (wrong == 'thread' and mode == 1 and elsewhere)
            r, state, first = (906, '212', 901) if bad else (0, '111', 0)
            text += f'several {mode} {elsewhere} {r} {state} again 906 end 901 still 906 end 901 then 0 end 0 changed 1\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # only the null handle, also for non-blocking streams, not in relaxed mode, a recording that goes on, a call that still
    # acts, only in the thread that records
    for wrong in ('null', 'flags', 'relaxed', 'goes_on', 'moves', 'thread'):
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
