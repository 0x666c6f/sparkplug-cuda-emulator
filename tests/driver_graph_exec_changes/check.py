# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

SIZE = 4096
SOURCE = bytes((i * 7 + 1) & 255 for i in range(SIZE))


def digest(data):
    h = 2166136261
    for c in data:
        h = ((h ^ c) * 16777619) & 0xffffffff
    return f'{h:08x}'


def cases(kind):
    """The rows of cases.inc with a macro name, as (name, numbers)."""
    for m in re.finditer(rf'^{kind}\((\w+), (.*)\)$', (HERE / 'cases.inc').read_text(), re.M):
        yield m[1], [int(x, 0) for x in re.findall(r'-?\b(?:0x[0-9a-fA-F]+|\d+)\b', m[2])]


def box(side, w, h, d, tight=False):
    """Addresses of the rows of one side in its buffer, or None where the box does not fit its pitch or height."""
    _, at, x, y, z, pitch, height = side
    if (pitch and x + w > pitch) or (height and y + h > height):
        return None
    pitch, height = pitch or (w if tight else x + w), height or (h if tight else y + h)
    return [at + x + (y + j + (z + k) * height) * pitch for k in range(d) for j in range(h)]


def copied(side_from, side_to, w, h, d, tight=False):
    data = bytearray(SIZE)
    for a, b in zip(box(side_from, w, h, d, tight), box(side_to, w, h, d, tight)):
        data[b:b + w] = SOURCE[a:a + w]
    return digest(data)


def sets(*all_sets):
    data = bytearray(SIZE)
    for at, value, w, h, pitch, e in all_sets:
        for y in range(h):
            data[at + y * pitch:at + y * pitch + w * e] = value.to_bytes(e, 'little') * w
    return digest(data)


def row(ways, r, before, after, valid):
    text = ''.join(f' {how} {r} launch 0 {before if r else after}' for how in ways)
    if valid:
        text += f' update {910 if r else 0} launch 0 {before if r else after} result {5 if r else 0} node {"new" if r else "none"}'
    return text + '\n'


def kinds(any_shape):
    zero = [0] * 6
    copy16, copy24 = [copied([0, *zero], [0, *zero], n, 1, 1) for n in (16, 24)]
    text = ''
    for a in range(5):
        text += f'kind {a} to'
        for b in (0, 1, 2, 3, 4, 9):
            r = 21 if b == 9 else int(a != b and not any_shape)
            text += f' {b}: {r} launch 0 {copy16 if r else copy24}'
        text += '\n'
    refused = lambda pairs: ''.join(f' {how} {r} launch 0 {copy16 if r else copy24}' for how, r in pairs)
    text += 'line' + refused([('from_null', 1), ('to_null', 1), ('empty', 1), ('empty_kind_9', 1), ('null_kind_9', 21)]) + '\n'
    return text + 'area' + refused([('row', 0), ('rows', 1), ('rows_pitch_short', 12), ('row_pitch_short', 1), ('no_rows', 1), ('kind_9', 21)]) + '\n'


def lives(dead_nodes):
    calls, held, text = 0, 0, ''

    def show(when, value, gone=()):
        nonlocal calls, held, text
        r = {n: int(n in gone and not dead_nodes) for n in ('set', 'copy', 'host')}
        held = held if r['set'] else value
        calls += 1
        text += (f'{when} set {r["set"]} {r["set"]} copy {r["copy"]} host {r["host"]} enable {r["set"]} enabled {r["set"]} {9 if r["set"] else 1}'
                 f' launch 0 {chain(held)} calls {calls}\n')

    def chain(value):
        return sets((0, value, 16, 1, 0, 1), (64, value, 16, 1, 0, 1))

    show('whole', 2)
    show('set_destroyed', 3, ('set',))
    show('host_destroyed', 4, ('set', 'host'))
    text += f'update_after 910 2 launch 0 {chain(held)}\n'
    held, calls = 1, calls + 1  # that launch, and a new chain
    show('graph_destroyed', 5, ('set', 'copy', 'host'))
    text += f'clone before 1 update 0 after {int(not dead_nodes)}\n'
    show('original', 6)
    show('clone_destroyed', 7)
    return text


def together(any_shape, partly):
    text = ''
    for inside in (0, 1):
        for bad in (0, 1):
            old = sets(*[(64 * i, 1, 8, 1, 0, 1) for i in range(3)])
            new = sets(*[(64 * i, 2, 8, 1 + (bad and i == 1), 16, 1) for i in range(3)])
            r = bad and not any_shape
            kept = sets((0, 2, 8, 1, 0, 1), (64, 1, 8, 1, 0, 1), (128, 1, 8, 1, 0, 1)) if partly else old
            text += (f'together inside {inside} bad {bad}: ' + ('910 5 node second' if r else '0 0 node none') + f' launch 0 {kept if r else new}')
            text += (f' direct {910 if r else 0} launch 0 {kept if r else new}' if inside else '') + '\n'
    return text


def expected(any_shape=False, partly=False, dead_nodes=False):
    """any_shape: a change can have another shape. partly: an update leaves the nodes before a refusal changed. dead_nodes: destroyed nodes still work."""
    text = ''
    for name, v in cases('SET'):
        a, b, valid = v[:6], v[6:12], v[12]
        keeps = b[3] == 1 if a[3] == 1 else a[2:] == b[2:]
        r = int(not valid or not (keeps or any_shape))
        text += f'set {name}' + row(('driver', 'any', 'runtime'), r, sets(a), None if r else sets(b), valid)
    for name, v in cases('COPY'):
        a, b, valid = v[:17], v[17:34], v[34]
        single = a[15:] == [1, 1]
        keeps = a[0] == b[0] and a[7] == b[7] and (b[15:] == [1, 1] if single else a == b)
        r = int(not valid or not (keeps or any_shape))
        whole = lambda c: copied(c[:7], c[7:14], *c[14:])
        text += f'copy {name}' + row(('driver', 'any'), r, whole(a), None if r else whole(b), valid)
    return text + kinds(any_shape) + lives(dead_nodes) + together(any_shape, partly)


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    assert golden != expected(any_shape=True), 'nodes that take another shape must differ'
    assert golden != expected(partly=True), 'an update that stops halfway must differ'
    assert golden != expected(dead_nodes=True), 'nodes that work after they are destroyed must differ'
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
