# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def scenarios():
    text = (HERE / 'scenarios.inc').read_text()
    return [line.split() for line in text.split('R"(')[1].split(')"')[0].strip().splitlines()]


def expected(born_with_the_node=False, launch_over_live=False, goes_with_the_graph=False):
    """The rules: memory of a graph is there from a launch to a free. Its address stays while a graph or executable graph has it."""
    out = []
    for name, *steps in scenarios():
        graphs, execs, live, value = {}, {}, set(), 0
        size = {}

        def add(g, memory):
            graphs[g] = {'made': [], 'freed': []}
            for m, bytes_ in memory:
                graphs[g]['made'].append(m)
                size[m] = bytes_
                if born_with_the_node:
                    live.add(m)

        for step in steps:
            op = step.rstrip('0123456789:')
            a, _, b = step[len(op):].partition(':')
            a, b = int(a or 0), int(b or 0)
            rc = 0
            if op in ('graph', 'record', 'record_free'):
                add(a, [(a, 4096)])
                if op == 'record_free':
                    graphs[a]['freed'].append(a)
                    rc = '0 again 1 plain 1'
            elif op == 'two':
                add(a, [(a, 4096), (a + 8, 100)])
            elif op == 'empty':
                add(a, [])
            elif op == 'free_node':
                rc = int(b in graphs[a]['freed'])
                if not rc:
                    graphs[a]['freed'].append(b)
            elif op in ('free_plain', 'free_inner', 'free_null'):
                rc = 1
            elif op in ('exec', 'auto'):
                rc = 801 if any(e['from'] == b for e in execs.values()) else 0
                if not rc:
                    execs[a] = {'from': b, 'auto': op == 'auto', **{k: list(v) for k, v in graphs[b].items()}}
            elif op == 'launch':
                e = execs[a]
                other = [m for m in e['freed'] if m not in e['made']]
                rc = int(any(m not in live for m in other) or
                         (not e['auto'] and not launch_over_live and any(m in live for m in e['made'])))
                if not rc:
                    live.update(e['made'])
                    live.difference_update(e['freed'])
                    value = 5 if e['made'] else value
            elif op in ('free', 'free_async'):
                rc = int(a not in live)
                live.discard(a)
            elif op == 'size':
                rc = size[a] if a in live else -500
            elif op == 'read':
                rc = 5
            elif op == 'value':
                rc = value
            elif op == 'zero':
                value = 0
            elif op == 'used':
                rc = int(bool(live))
            elif op == 'drop_graph':
                if goes_with_the_graph:
                    live.difference_update(graphs[a]['made'])
                del graphs[a]
            elif op == 'drop_exec':
                del execs[a]
            else:
                assert op in ('clone', 'child', 'drop_node', 'drop_edge'), op
                rc = 801
            out.append(f'{name} {step} {rc}')
    return '\n'.join(out) + '\n'


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(born_with_the_node=True), 'memory that is there before a launch must differ'
    assert golden != expected(launch_over_live=True), 'a second launch over live memory must differ'
    assert golden != expected(goes_with_the_graph=True), 'memory that goes with its graph must differ'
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
