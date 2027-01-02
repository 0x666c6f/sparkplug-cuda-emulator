# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install, after checking the GB10 capture against rules."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
# Each call that ends a recording, with what it leaves when it takes place and when it is refused.
CALLS = [('cuMemHostRegister', 'registered', 'not'), ('cuMemHostUnregister', 'not', 'registered'),
         ('cuMemPoolCreate', 'new', 'kept'), ('cuMemPoolDestroy', 'gone', 'alive'), ('cuMemPoolTrimTo', 'alive', 'alive'),
         ('cuMemPoolGetAttribute', 'written', 'kept'), ('cuMemPoolSetAttribute', 'set', 'unset'),
         ('cuDeviceSetMemPool', 'set', 'unset'), ('cuModuleUnload', 'unloaded', 'loaded'), ('cuMemAdvise', 'advised', 'not'),
         ('cuGraphExecDestroy', 'gone', 'alive'), ('cuStreamAttachMemAsync', '-', '-')]
FREE = ['cuModuleLoadData', 'cuMemAddressReserve', 'cuStreamCreate']  # these do not touch a recording
BAD = [('cuMemHostRegister_null', 1), ('cuMemHostUnregister_unknown', 713), ('cuMemPoolCreate_null', 1),
       ('cuMemPoolDestroy_null', 1), ('cuMemPoolTrimTo_null', 1), ('cuMemPoolGetAttribute_null', 1),
       ('cuMemPoolSetAttribute_null', 1), ('cuDeviceSetMemPool_null', 1), ('cuModuleUnload_null', 400),
       ('cuMemAdvise_null', 1), ('cuGraphExecDestroy_null', 1), ('cuStreamAttachMemAsync_null', 1)]


def expected(wrong=None):
    def refuses(mode, elsewhere):
        # global: every thread; thread-local: only the recording thread; relaxed: never
        return mode == 0 or mode == 1 and (not elsewhere or wrong == 'thread') or mode == 2 and wrong == 'relaxed'

    text = ''
    for name, done, kept in CALLS + [(n, 'new', 'new') for n in FREE]:
        text += f'{name} outside 0:{done}'
        for mode in (0, 1, 2):
            for elsewhere in (0, 1):
                bad = refuses(mode, elsewhere) and (name not in FREE or wrong == 'free')
                text += f" 900/2/901:{done if wrong == 'effect' else kept}" if bad else f' 0/1/0:{done}'
        text += '\n'
    for name, outside in BAD:
        # A refusal comes before the other arguments, except for a null module, which is looked at first.
        first = wrong == 'arguments' or name == 'cuModuleUnload_null' and wrong != 'module'
        text += f'{name} {outside}/1/0' if first else f'{name} 900/2/901'
        text += f' outside {outside}\n'
    for current in (0, 1):
        for mode in (0, 1, 2):
            own, other = ('2', '1') if wrong != 'contexts' else ('2', '2')
            states = own + other if current == 0 else other + own
            ends = ('901' if s == '2' else '0' for s in states)
            text += f'cuCtxSynchronize current {current} mode {mode} 900 {states} end {" ".join(ends)}\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # another thread's thread-local recording, relaxed mode, calls that do not touch a recording, a refused call that
    # takes effect anyway, arguments looked at first, a null module refused like the rest, all contexts ended
    for wrong in ('thread', 'relaxed', 'free', 'effect', 'arguments', 'module', 'contexts'):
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
        # One call per statement where order matters; tests/probe_argument_order checks this probe too.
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
