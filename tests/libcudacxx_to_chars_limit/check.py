# SPDX-License-Identifier: Apache-2.0
"""cuda::std::to_chars into a range that just fits and into one a byte short, against a GB10. README.md says what is held.

check.py replay CXX OPT LIBRARY CCCL           limit.cu with a toolkit's own libcu++, by the steps of docs/CCCL.md
check.py faults CXX OPT LIBRARY CCCL           two wrong programs, and the answers that must miss
check.py installed CXX OPT BUILD CONFIG CCCL   as replay, from the package of a build that was moved
check.py inputs FILE, check.py answers FILE    the rows for a GB10, and what it gave"""
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-w', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread']
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128 char'.split()
WORD, TOO_LARGE, ROW = (1 << 128) - 1, 75, 160
DIGITS = '0123456789abcdefghijklmnopqrstuvwxyz'
WANT = [line.split() for line in (HERE / 'gb10.txt').read_text().splitlines()[1:]]


def ends(kind):
    if kind == 'char':
        return 0, 127  # signed or not is the host's choice: only what is the same for both
    bits, signed = int(kind[1:]), kind[0] == 'i'
    return (-(1 << bits - 1) if signed else 0), (1 << bits - signed) - 1


def text(value, base):
    out, left = '', abs(value)
    while True:
        out = DIGITS[left % base] + out
        left //= base
        if not left:
            return ('-' if value < 0 else '') + out


def rows(kind):
    """The smallest and the largest number of each length, in each base and with each sign: with the size of its text, and with a byte less."""
    low, high = ends(kind)
    out = []
    for base in range(2, 37):
        for sign, top in ((1, high), (-1, -low)):
            power, points = 1, [0] if sign == 1 else []
            while power <= top:
                points += [power, min(power * base - 1, top)]
                power *= base
            for value in dict.fromkeys(points):
                full = text(sign * value, base).encode()
                out += [(sign * value, base, size, full) for size in (len(full), len(full) - 1)]
    return out


ROWS = {kind: rows(kind) for kind in TYPES}


def exact(value, base, size, full):
    """The 152 bytes, the offset of ptr, ec. Where it does not fit nothing is written but the minus sign, if there is a byte for it."""
    fits = size == len(full)
    put = full if fits else b'-' if value < 0 and size else b''
    return b'\xC3' * 8 + put + b'\xC3' * (144 - len(put)), size, 0 if fits else TOO_LARGE


def write_inputs(path):
    with open(path, 'wb') as out:
        for kind in TYPES:
            out.write(struct.pack('<QQ', len(ROWS[kind]), 0))
            out.write(b''.join((value & WORD).to_bytes(16, 'little') + struct.pack('<iiq', base, size, 0) for value, base, size, _ in ROWS[kind]))


def judge(data):
    """The types that are not the GB10's, and the answers that are not exact: in ranges that fit, and in those a byte short."""
    assert len(data) == ROW * sum(map(len, ROWS.values())), len(data)
    other, long_enough, short, at = [], 0, 0, 0
    for kind, want in zip(TYPES, WANT):
        part = data[at:at + ROW * len(ROWS[kind])]
        at += len(part)
        assert want[1:] == [str(len(ROWS[kind])), kind], want
        if hashlib.sha256(part).hexdigest() != want[0]:
            other.append(kind)
        for i, row in enumerate(ROWS[kind]):
            got = part[i * ROW:][:ROW]
            if (got[:152], *struct.unpack('<ii', got[152:])) != exact(*row):
                long_enough, short = long_enough + (row[2] == len(row[3])), short + (row[2] < len(row[3]))
    return other, long_enough, short


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=500, check=True, **more)


def program(at, emu, library, cccl, *defines):
    cxx, opt = sys.argv[2:4]
    run(cxx, *FLAGS, *defines, '-include', 'nvcc.h', '-include', 'cccl.h', f'-I{emu}', f'-I{emu / "include"}', '-isystem', cccl, '-x', 'c++', '-E', '-P',
        '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'limit.cu', '-o', f'{at}.in.ii')
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', f'{at}.in.ii', '-o', f'{at}.ii', stdout=subprocess.DEVNULL)
    run(cxx, *FLAGS, f'-I{emu}', f'-I{emu / "include"}', f'-O{opt}', '-c', f'{at}.ii', '-o', f'{at}.o')
    run(cxx, '-pthread', f'{at}.o', library, '-ldl', '-latomic', '-o', at)
    write_inputs(f'{at}.in')
    run(at, f'{at}.in', f'{at}.out')
    return judge(Path(f'{at}.out').read_bytes())


def version(cccl):
    """A stand-in has no version: these tests are for the library itself."""
    found = re.search(r'^#\s*define\s+CCCL_VERSION\s+(\d+)', (Path(cccl) / 'cuda/std/__cccl/version.h').read_text(), re.M)
    assert found, f'{cccl} has no version of CCCL'
    number = int(found[1])
    return f'libcu++ of CCCL {number // 1000000}.{number // 1000 % 1000}.{number % 1000}'


def hold(work, emu, library, cccl):
    count = sum(map(len, ROWS.values()))
    assert program(work / 'limit', emu, library, cccl) == ([], 0, 0), 'not the answers of a GB10'
    print(f'{version(cccl)}: {count} answers of 11 types with every byte of a GB10, half in ranges that just fit, half a byte short')


def replay(work):
    hold(work, ROOT / 'emu', Path(sys.argv[4]).resolve(), sys.argv[5])


def faults(work):
    library, cccl = Path(sys.argv[4]).resolve(), sys.argv[5]
    half = sum(map(len, ROWS.values())) // 2
    with ThreadPoolExecutor(2) as pool:
        past, refused = pool.map(lambda name: program(work / name, ROOT / 'emu', library, cccl, f'-D{name}'), ('FAULT_PAST', 'FAULT_EXACT'))
    assert past == (TYPES, 0, half), past  # a byte past the end: each short range, and no other
    assert refused[:2] == (TYPES, half), refused  # a range that just fits is refused: each of those
    print(f'{version(cccl)}: a byte past the end misses in all {half} short ranges alone, a refusal of the last byte in all {half} that just fit')


def installed(work):
    build, config, cccl = sys.argv[4:]
    run('cmake', '--install', build, '--config', config, '--prefix', work / 'first', stdout=subprocess.DEVNULL)
    (work / 'first').rename(work / 'moved')
    found = list((work / 'moved').rglob('libcuda_emulator_sim.a'))
    assert len(found) == 1, found
    hold(work, work / 'moved/include/cuda-emulator', found[0], cccl)


def answers(_):
    result = judge(Path(sys.argv[2]).read_bytes())
    print(*result)
    sys.exit(result != ([], 0, 0))


if __name__ == '__main__':
    parts = {'replay': (replay, 6), 'faults': (faults, 6), 'installed': (installed, 7), 'inputs': (lambda _: write_inputs(sys.argv[2]), 3), 'answers': (answers, 3)}
    if len(sys.argv) < 2 or sys.argv[1] not in parts or len(sys.argv) != parts[sys.argv[1]][1]:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as folder:
        parts[sys.argv[1]][0](Path(folder))
