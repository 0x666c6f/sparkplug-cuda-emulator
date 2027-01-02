# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


class Capture:
    def __init__(self, origin, mode):
        self.origin, self.mode, self.valid = origin, mode, True
        self.last = {origin: set()}  # per stream: its last work, which new work waits for
        self.before = {}             # per node: all nodes that it waits for
        self.edges = 0

    def add(self, stream):
        node = len(self.before)
        self.before[node] = set().union(*[self.before[n] | {n} for n in self.last[stream]])
        self.edges += len(self.last[stream])
        self.last[stream] = {node}


def play(text, mode, wrong):
    captures, events, out = [], {}, ''

    def of(stream):
        return next((c for c in captures if stream in c.last), None)

    for step in text.split(';'):
        op, *names = step.split()
        first = names[0]
        here = op not in ('other', 'ask')
        r, shown = 0, ''
        if op == 'begin':
            if of(first):
                r = 401
            else:
                captures.append(Capture(first, mode))
        elif op in ('work', 'rec', 'wait'):
            stream = names[1] if op == 'rec' else first
            c = of(stream)
            if c and not c.valid:
                r = 901
            elif op == 'work':
                if c:
                    c.add(stream)
            elif op == 'rec':
                events[first] = (c, set(c.last[stream])) if c else 'work'
            else:
                event = events.get(names[1])
                if event is None:
                    pass
                elif event == 'work':
                    if c and wrong != 'isolation':
                        c.valid, r = False, 905
                elif event[0] not in captures or not event[0].valid:
                    r = 0 if wrong == 'ended' else 1
                    if c:
                        c.valid = r == 0
                elif c is None:
                    event[0].last[stream] = set(event[1])
                elif c is not event[0]:
                    c.valid = event[0].valid = False
                    r = 902
                else:
                    c.last[stream] |= event[1]
        elif op in ('query', 'sync', 'ask'):
            event = events.get(first)
            if isinstance(event, tuple):
                if event[0] in captures and event[0].valid:
                    r, event[0].valid = 907, False
                else:
                    r = 0 if wrong == 'ended' else 1
            else:
                for c in captures:
                    if c.mode == 0 or c.mode == 1 and (here or wrong == 'thread'):
                        r, c.valid = 900, False
        else:
            c = of(first)
            waited = set().union(*[c.before[n] | {n} for n in c.last[c.origin]]) if c else set()
            if not c:
                r = 401
            elif first != c.origin:
                r, c.valid = 903, False
            else:
                captures.remove(c)
                if not c.valid:
                    r = 901
                elif any(not last <= waited for last in c.last.values()) and wrong != 'joined':
                    r = 904
                elif not here and mode != 2 and wrong != 'other':
                    r = 908
            shown = ' null' if r else f' {len(c.before)}n{c.edges}e'
        states = ''.join('0' if not of(s) else '1' if of(s).valid else '2' for s in 'abc')
        out += f'{shown} {op}={r}/{states}'
    return out + '\n'


def expected(wrong=None):
    cases = re.findall(r'^CASE\("(.*)"\)$', (HERE / 'cases.inc').read_text(), re.M)
    return ''.join(f'{mode} {api} {i}' + play(case, mode, wrong)
                   for mode in range(3) for api in ('driver', 'runtime') for i, case in enumerate(cases))


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # waits for outside work, events that live on, all threads alike, forks that nobody waits for, an end in any thread
    for wrong in ('isolation', 'ended', 'thread', 'joined', 'other'):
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
