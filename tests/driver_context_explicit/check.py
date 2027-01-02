# SPDX-License-Identifier: Apache-2.0
"""Replay cuCtxGetDevice_v2 and cuCtxSynchronize_v2 against a relocated CPU install, after checking the GB10 capture
(gpuq job 2618) against rules. A destroyed or never-made context ends the process inside the driver on a GB10, so those
two cases have no capture: the emulator has to refuse them with 201 and keep running."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CASES = ('preinit', 'noprimary', 'nocontext')  # each in its own process, after the main run


def expected(wrong=None):
    def rc(ctx, current):
        """ctx: 'current', 'null', 'other'; current: is a context current?"""
        if ctx == 'null' and not current:
            return 0 if wrong == 'null_primary' else 201
        if not current and wrong == 'needs_current':
            return 201
        return 0

    def get(name, ctx, current):
        r = rc(ctx, current)
        return f'get {name} {r} {0 if r == 0 or wrong == "output" else -7}\n'

    text = get('primary', 'current', True) + get('null', 'null', True) + get('other', 'other', True)
    text += 'get null_output 1\n'
    text += ''.join(f'sync {n} {rc(c, True)}\n' for n, c in (('primary', 'current'), ('null', 'null'), ('other', 'other')))
    for n, c in (('no_current_null', 'null'), ('no_current_primary', 'current'), ('no_current_other', 'other')):
        text += get(n, c, False)
    for n, c in (('no_current_null', 'null'), ('no_current_primary', 'current'), ('no_current_other', 'other')):
        text += f'sync {n} {rc(c, False)}\n'
    text += 'work other sync 0 done 1\n'
    cb = 0 if wrong == 'callback' else 800
    text += f'callback get {cb} {0 if cb == 0 else -7} sync {cb} other {cb}\n'
    for mode in (0, 1, 2):
        for target in (0, 1, 2):  # primary, other, null (= primary)
            hit = {0: 0, 1: 1, 2: 0}[target]
            ended = [i == hit or wrong == 'all_contexts' for i in (0, 1)]
            if mode == 2 and wrong == 'relaxed':
                ended = [False, False]
            r = 900 if any(ended) else 0
            text += (f'capture mode {mode} target {target} {r} {"".join("2" if e else "1" for e in ended)} '
                     f'end {" ".join("901" if e else "0" for e in ended)}\n')
    for mode in (0, 1, 2):
        text += f'capture no_current mode {mode} {0 if wrong == "null_primary" else 201} 1 end 0\n' if wrong != 'null_primary' \
            else f'capture no_current mode {mode} 900 2 end 901\n'
    for mode in (0, 1, 2):
        text += (f'capture thread mode {mode} 201 1 end 0\n' if wrong == 'needs_current'
                 else f'capture thread mode {mode} 900 2 end 901\n')
    pre = 0 if wrong == 'preinit' else 3
    text += f'preinit get {pre} {0 if pre == 0 else -7} sync {pre}\n'
    for case in ('noprimary', 'nocontext'):
        r = 0 if wrong == 'null_primary' else 201
        text += f'{case} get {r} {0 if r == 0 else -7} sync {r} primary_active 0\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # NULL as the primary context, a named context that needs a current one, calls allowed in a callback, a synchronize
    # that ends every context's recording or spares relaxed ones, an output written on failure, no check before cuInit
    for wrong in ('null_primary', 'needs_current', 'callback', 'all_contexts', 'relaxed', 'output', 'preinit'):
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
        out, code = '', 0
        for args in [[]] + [[c] for c in CASES]:
            run = subprocess.run([exe, *args], timeout=60, stdout=subprocess.PIPE, text=True)
            out += run.stdout
            code = code or run.returncode
        if out != golden or code != 0:
            raise AssertionError(f'exit {code}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), out.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        # not GB10 behavior (the driver ends the process there): refused, and the process goes on
        for case in ('destroyed', 'never'):
            run = subprocess.run([exe, case], timeout=60, stdout=subprocess.PIPE, text=True)
            assert run.returncode == 0 and run.stdout == f'{case} get 201 -7 sync 201\n', (case, run.returncode, run.stdout)
        print(f'{config} matched {len(golden)} GB10 bytes; destroyed and never-made contexts refused with 201')


if __name__ == '__main__':
    replay(*sys.argv[1:])
