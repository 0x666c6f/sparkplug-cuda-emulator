# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install, after checking the GB10 capture against rules."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SETTERS = ['cuCtxSetLimit_stack', 'cuCtxSetLimit_fifo', 'cuCtxSetCacheConfig']
GETTERS = ['cuCtxGetLimit', 'cuCtxGetCacheConfig']  # these do not touch a recording
BAD = ['cuCtxSetLimit_unknown_limit', 'cuCtxSetLimit_l2_fetch_256', 'cuCtxSetCacheConfig_unknown']


def expected(wrong=None):
    def refuses(mode, elsewhere):
        # global: every thread; thread-local: only the recording thread; relaxed: never
        return mode == 0 or mode == 1 and (not elsewhere or wrong == 'thread') or mode == 2 and wrong == 'relaxed'

    text = ''
    for name in SETTERS + GETTERS:
        done = 'set' if name in SETTERS else 'written'
        kept = 'unset' if name in SETTERS else 'kept'
        text += f'{name} outside 0:{done}'
        for mode in (0, 1, 2):
            for elsewhere in (0, 1):
                bad = refuses(mode, elsewhere) and (name in SETTERS or wrong == 'getters')
                text += f" 900/2/901:{done if wrong == 'effect' else kept}" if bad else f' 0/1/0:{done}'
        text += '\n'
    for name in BAD:
        # A refusal comes before the arguments are looked at.
        text += f'{name} 1/1/0' if wrong == 'arguments' else f'{name} 900/2/901'
        text += ' outside 1\n'
    for mode in (0, 1, 2):
        for call in ('cuCtxSetLimit', 'cuCtxSetCacheConfig'):
            ended = mode != 2 and wrong != 'contexts'  # the same thread, so a thread-local recording of the other context ends too
            text += f'other context {call} mode {mode} ' + ('900/2/901' if ended else '0/1/0') + '\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # another thread's thread-local recording refused, relaxed refused, getters refused, a refused setting that takes effect anyway,
    # arguments looked at first, recordings of another context kept
    for wrong in ('thread', 'relaxed', 'getters', 'effect', 'arguments', 'contexts'):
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
        print(f'{config} matched {len(golden)} GB10 bytes; 6 wrong models differ')


if __name__ == '__main__':
    replay(*sys.argv[1:])
