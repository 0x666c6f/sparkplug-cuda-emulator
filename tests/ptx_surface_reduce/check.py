"""sured.b as inline PTX against the bytes that a GB10 gave. README.md says what each part holds.

check.py replay|oracle|faults|stops CXX OPT LIBRARY     (oracle needs no compiler)
check.py digests CAPTURE                                print gb10.txt from the output of a GB10 build, `capture all`"""
import hashlib
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import make  # noqa: E402

FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
EXTENTS = [(16, 1, 1), (8, 5, 1), (4, 3, 3)]
LANES = 256
NAMES = [make.name(f) for f in make.FORMS]
WANT = dict(reversed(line.split()) for line in (HERE / 'gb10.txt').read_text().splitlines() if line and not line.startswith('#'))
# Changes of the PTX, one at a time, and the one form whose bytes each must change
FAULTS = {
    'min for max': ('sured.b.max.1d.u32.clamp', 'sured.b.min.1d.u32.clamp'),
    'unsigned for signed': ('sured.b.min.2d.s32.zero', 'sured.b.min.2d.u32.zero'),
    'clamp for zero': ('sured.b.add.3d.u64.zero', 'sured.b.add.3d.u64.clamp'),
    'and for or': ('sured.b.or.2d.b32.clamp', 'sured.b.and.2d.b32.clamp'),
}
# run.cpp stops[]: what the emulator says, and what the GB10 did (gb10.txt)
STOPS = ['surface boundary trap'] * 4 + ['misaligned surface byte offset'] * 4 + ['surface access size differs from element size']


class Rng:
    """splitmix64, as in run.cpp"""
    def __init__(self, seed):
        self.s = seed

    def next(self):
        self.s = (self.s + 0x9e3779b97f4a7c15) % 2**64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) % 2**64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) % 2**64
        return z ^ (z >> 31)


def expected(index, wrong=None):
    """The bytes after the kernel of a form, from the PTX ISA reduction and the boundary rules measured on a GB10, without the emulator.
    wrong names one rule of WRONG to break, for the controls."""
    op, geometry, ctype, mode = make.FORMS[index]
    axes, size = make.GEOMETRIES[geometry], 8 if ctype.endswith('64') else 4
    dims = EXTENTS[axes - 1]
    r = Rng(0x5eed0000 + index)
    data = bytearray(r.next() & 0xff for _ in range(dims[0] * dims[1] * dims[2] * size))
    hot = [[r.next() % dims[a] for a in range(3)] for _ in range(12)]
    specials = [0, 2**64 - 1, 0x80000000, 0x7fffffff, 2**63, 2**63 - 1, 1, 0xffffffff]
    bits = 8 * size
    seen = set()
    for _ in range(LANES):
        at = [r.next() % dims[a] for a in range(3)] if r.next() % 4 == 0 else list(hot[r.next() % 12])
        if mode != 'trap' and r.next() % 4 == 0:
            axis, u = r.next() % axes, r.next() % 8
            at[axis] = -(1 + u) if u < 3 else dims[axis] + u - 3 if u < 6 else -(1 << 20) if u == 6 else 1 << 20
        v = r.next()
        if r.next() % 8 == 0:
            v = specials[r.next() % 8]
        v %= 2**bits
        if any(not 0 <= at[a] < dims[a] for a in range(3)):
            assert mode != 'trap'
            if (mode == 'zero') != (wrong == 'clamp for zero and zero for clamp'):
                continue
            at = [min(max(at[a], 0), dims[a] - 1) for a in range(3)]
        place = ((at[2] * dims[1] + at[1]) * dims[0] + at[0]) * size
        old = int.from_bytes(data[place:place + size], 'little')
        signed = lambda x: x - 2**bits if ctype[0] == 's' and x >= 2**(bits - 1) and wrong != 'unsigned order' else x
        if wrong == '32 bits of a 64-bit value' and bits == 64:
            v %= 2**32
        if wrong == 'the first of two lanes at one place only' and place in seen:
            continue
        seen.add(place)
        new = {'add': lambda: (old + v) % 2**bits, 'and': lambda: old & v, 'or': lambda: old | v,
               'min': lambda: min(old, v, key=signed), 'max': lambda: max(old, v, key=signed)}[op]()
        data[place:place + size] = new.to_bytes(size, 'little')
    return bytes(data)


def sizes():
    return [EXTENTS[make.GEOMETRIES[g] - 1][0] * EXTENTS[make.GEOMETRIES[g] - 1][1] * EXTENTS[make.GEOMETRIES[g] - 1][2] * (8 if t.endswith('64') else 4)
            for _, g, t, _ in make.FORMS]


def split(stream):
    out, at = {}, 0
    for name, n in zip(NAMES, sizes()):
        out[name] = stream[at:at + n]
        at += n
    assert at == len(stream), (at, len(stream))
    return out


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def build(work, change=None):
    cxx, opt, library = sys.argv[2:]
    make.Path(work).mkdir(exist_ok=True)
    (work / 'reduce.cu').write_text(make.source())
    (work / 'run.cpp').write_text((HERE / 'run.cpp').read_text())
    raw, low = work / 'raw.ii', work / 'low.ii'
    run(cxx, *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', work / 'run.cpp', '-o', raw, check=True)
    text = raw.read_text()
    if change:
        assert text.count(change[0]) == 1, change
        text = text.replace(change[0], change[1])
    raw.write_text(text)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', check=True)
    run(cxx, *FLAGS, f'-O{opt}', '-c', low, '-o', work / 'low.o', check=True)
    run(cxx, '-pthread', work / 'low.o', Path(library).resolve(), '-ldl', '-o', work / 'program', check=True)
    return work / 'program'


def differ(program):
    got = split(run(program, 'all', stdout=subprocess.PIPE, check=True).stdout)
    return [name for name in NAMES if digest(got[name]) != WANT[name]], sum(map(len, got.values()))


def replay(work):
    wrong, total = differ(build(work))
    assert not wrong, wrong
    print(f'{len(NAMES)} forms of sured.b, {LANES} lanes each: {total} bytes as on a GB10')


WRONG = ['clamp for zero and zero for clamp', 'unsigned order', '32 bits of a 64-bit value', 'the first of two lanes at one place only']


def oracle(_):
    wrong = [name for i, name in enumerate(NAMES) if digest(expected(i)) != WANT[name]]
    assert not wrong, wrong
    print(f'{len(NAMES)} GB10 digests equal the exact reductions of the PTX ISA with the measured boundary rules')
    for rule in WRONG:  # the oracle sees each rule it holds
        missed = sum(digest(expected(i, rule)) != WANT[name] for i, name in enumerate(NAMES))
        assert missed, rule
        print(f'  with {rule}: {missed} digests differ')


def faults(work):
    for what, (old, new) in FAULTS.items():
        wrong, _ = differ(build(work / what.replace(' ', '_'), (f'"{old} ', f'"{new} ')))
        assert wrong == [old], (what, wrong)
        print(f'{what}: only {old} differs')


def stops(work):
    program = build(work)
    for i, words in enumerate(STOPS):
        done = run(program, 'stop', i, capture_output=True, text=True, errors='replace')
        assert done.returncode and words in done.stderr, (i, done.returncode, done.stderr[-300:])
    print(f'{len(STOPS)} statements stop, each with its reason')


def digests(capture):
    for name, data in split(Path(capture).read_bytes()).items():
        print(digest(data), name)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1] == 'digests':
        digests(sys.argv[2])
        sys.exit(0)
    with tempfile.TemporaryDirectory(prefix='ptx-surface-reduce-') as folder:
        {'replay': replay, 'oracle': oracle, 'faults': faults, 'stops': stops}[sys.argv[1]](Path(folder))
