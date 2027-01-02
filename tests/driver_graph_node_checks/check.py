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


def both(how, r, data):
    launch = f' launch 0 {data}' if data else ''
    if r:
        return f' {how} {r} untouched nodes 0 change {r} old'
    return f' {how} 0 written nodes 1{launch} change 0 new{launch}'


def set_row(name, at, value, w, h, pitch, e, late, masked):
    row = w * e
    bad = at < 0 or e not in (1, 2, 4) or not w or not h
    bad = bad or at % e != 0 or (h > 1 and (pitch < row or pitch % e != 0)) or at + (h - 1) * pitch * (h > 1) + row > SIZE
    data = bytearray(SIZE)
    if not bad:
        if masked:
            value &= (1 << 8 * e) - 1
        for i in range(e, 4, e):
            value |= value << 8 * i if e == 1 and i == 1 or e == 2 else 0
        if e == 1:
            value |= value << 16
        word = (value & 0xffffffff).to_bytes(4, 'little')
        for y in range(h):
            data[at + y * pitch:at + y * pitch + row] = (word * row)[:row]
    r, data = (0 if late else int(bad)), None if bad else digest(data)
    return f'set {name}' + both('driver', r, data) + both('any', r, None) + both('runtime', r, data) + '\n'


def refuses(a, b, w, h, d):
    if not (w and h and d) or any(s[0] not in (1, 2, 4) or s[1] < 0 for s in (a, b)):
        return True
    rows = [box(s, w, h, d) for s in (a, b)]
    return None in rows or any(r[-1] + w > SIZE for r in rows)


KINDS = {0: (1, 1), 1: (1, 2), 2: (2, 1), 3: (2, 2), 4: (4, 4)}


def runtime_row(what, name, a, b, w, h, d, kind, pitch_error=12):
    if not (w and h and d):
        r = 1
    elif kind not in KINDS:
        r = 21
    else:
        short = [(h > 1 or d > 1) and side[5] < w or d > 1 and side[6] < h for side in (a, b)]
        steps = [r for side, bad in zip((a, b), short) for r in (int(side[1] < 0), pitch_error * bad)]
        a, b = [KINDS[kind][0], *a[1:]], [KINDS[kind][1], *b[1:]]
        r = next(filter(None, steps), int(refuses(a, b, w, h, d)))
    text = f'{what} {name}' + both('runtime', r, None if r else copied(a, b, w, h, d)) + '\n'
    if r == 0:
        text += f'view {name} driver {a[0]} {b[0]} {a[5]} {a[6]} {b[5]} {b[6]} size {w} {h} {d} runtime {kind} {a[5]} {a[6]} {b[5]} {b[6]}\n'
    return text


def expected(late=False, masked=False, one_error=False):
    """late: sets are only looked at when they run. masked: a value loses its high bits. one_error: a short pitch is an invalid value."""
    text = ''.join(set_row(name, *v, late, masked) for name, v in cases('SET'))
    for name, v in cases('COPY'):
        a, b, size = v[:7], v[7:14], v[14:]
        r = int(refuses(a, b, *size))
        text += f'copy {name}' + both('driver', r, None if r else copied(a, b, *size)) + both('any', r, None) + '\n'
    for name, (a, b, n, kind) in cases('LINE'):
        text += runtime_row('line', name, [0, a] + [0] * 5, [0, b] + [0] * 5, n, 1, 1, kind)
    for name, v in cases('AREA'):
        text += runtime_row('area', name, v[:7], v[7:14], *v[14:], pitch_error=1 if one_error else 12)
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    assert golden != expected(late=True), 'sets that are only looked at when they run must differ'
    assert golden != expected(masked=True), 'values without their high bits must differ'
    assert golden != expected(one_error=True), 'one error for all sizes must differ'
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
