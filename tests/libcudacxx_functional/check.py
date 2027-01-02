# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the pairs. check.py FILE holds the answers of functional.cu to gb10.txt, and those of whole numbers
and of the comparisons to Python. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, math, pathlib, random, struct, sys
N, K = 1024, 23
TYPES = 'i8 u8 i16 u16 i32 u32 i64 u64 f32 f64'.split()
SPECIAL32 = [0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FA00001, 0xFFC00001, 0x40490FDB, 0x3EAAAAAB]
SPECIAL64 = [0, 1 << 63, 1, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x3FF0000000000000, 0xBFF0000000000000, 0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000, 0x7FF4000000000001, 0x400921FB54442D18]


def ends(t):
    b = int(t[1:]); s = t[0] == 'i'
    return (-(1 << b - 1) if s else 0), (1 << b - s) - 1


def safe(t, a, b):
    """No undefined behaviour in C++: signed types of 32 and 64 bits do not overflow in +, -, *, /, % or unary -."""
    if t[0] != 'i' or int(t[1:]) < 32:
        return True
    lo, hi = ends(t)
    return all(lo <= v <= hi for v in (a + b, a - b, a * b, -a)) and not (b == -1 and a == lo)


def pairs(t):
    r = random.Random(f'functional {t}')
    if t[0] == 'f':
        sp, bits = (SPECIAL32, 32) if t == 'f32' else (SPECIAL64, 64)
        out = [(x, y) for x in sp for y in sp]
        while len(out) < N:
            out.append((r.getrandbits(bits), r.getrandbits(bits)) if r.random() < .5 else (r.choice(sp) ^ r.getrandbits(8), r.getrandbits(bits)))
        return out[:N]
    lo, hi = ends(t)
    edge = [v for v in dict.fromkeys([0, 1, -1, 2, -2, 3, 7, -7, lo, lo + 1, hi, hi - 1, hi // 2, lo // 2, 1 << 15, -(1 << 15), 1 << 31, 255, 256]) if lo <= v <= hi]
    out = [(x, y) for x in edge for y in edge if safe(t, x, y)]
    while len(out) < N:
        n = int(t[1:]); x, y = (r.randint(lo, hi) >> r.randint(0, n - 1) if r.random() < .5 else r.randint(lo, hi) for _ in range(2))
        if safe(t, x, y):
            out.append((x, y))
    return out[:N]


def words(t, p):
    bits = int(t[1:])
    return [v & ((1 << bits) - 1) if t[0] != 'f' else v for v in p]


def wrap(t, v):
    bits = int(t[1:]); v &= (1 << bits) - 1
    return v - (1 << bits) if t[0] == 'i' and v >> bits - 1 else v


def exact(t, a, b):
    """What C++ gives, word by word, for whole numbers; None where only the GB10 is held."""
    bits = int(t[1:]); m = (1 << bits) - 1; promoted = 'i32' if bits < 32 else t
    trunc = lambda x, y: (abs(x) // abs(y)) * (1 if (x < 0) == (y < 0) else -1)
    res = [wrap(t, a + b), wrap(t, a - b), wrap(t, a * b), wrap(t, trunc(a, b)) if b else 0xD1D1, wrap(t, a - trunc(a, b) * b) if b else 0xD1D1, wrap(t, -a),
           a == b, a != b, a > b, a < b, a >= b, a <= b, bool(a) and bool(b), bool(a) or bool(b), not a,
           wrap(t, a & b), wrap(t, a | b), wrap(t, a ^ b), wrap(t, ~a), wrap(promoted, a + b), not (a < b), wrap(t, a - b), b]
    sizes = [bits] * 6 + [1] * 9 + [bits] * 4 + [max(bits, 32), 1, bits, bits]
    if not b:
        sizes[3] = sizes[4] = 16  # 0xD1D1: no division by 0
    return [(int(v) & ((1 << s) - 1)) if s > 1 else int(v) for v, s in zip(res, sizes)]


def floats(t, a, b):
    """The comparisons and logical operators of two floats, which do not round."""
    x, y = (struct.unpack('<f' if t == 'f32' else '<d', struct.pack('<I' if t == 'f32' else '<Q', v))[0] for v in (a, b))
    return {6: x == y, 7: x != y, 8: x > y, 9: x < y, 10: x >= y, 11: x <= y, 12: bool(x) and bool(y), 13: bool(x) or bool(y), 14: not x, 20: not (x < y), 22: b}


FLOAT_SLOTS = (0, 1, 2, 3, 5, 19, 21)  # plus, minus, multiplies, divides, negate, plus<>, bind_front(minus): operators of the host's compiler in the emulator


def held(t, part):
    """The words the GB10 is held to: all of them for whole numbers; for floats, a NaN that an operator gives counts as one word, whatever its sign and
    payload, as in tests/libcudacxx_cmath. Every other bit of a float answer, and every comparison, is held."""
    if t[0] != 'f':
        return part
    rows = [list(r) for r in struct.iter_unpack(f'<{K}Q', part)]; e, m = (0x7F800000, 0x7FFFFF) if t == 'f32' else (0x7FF0000000000000, 0xFFFFFFFFFFFFF)
    for r in rows:
        for k in FLOAT_SLOTS:
            if r[k] & e == e and r[k] & m:
                r[k] = 0x7FC00000 if t == 'f32' else 0x7FF8000000000000
    return b''.join(struct.pack(f'<{K}Q', *r) for r in rows)


def inputs():
    return b''.join(struct.pack('<QQ', *words(t, p)) for t in TYPES for p in pairs(t))


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(inputs()); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); size = N * K * 8; assert len(data) == len(TYPES) * size, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split() for l in g.read_text().splitlines()[1:]] if g.exists() else None
    other = wrong = 0; lines = []
    for c, t in enumerate(TYPES):
        part = data[c * size:][:size]; X = pairs(t); given = hashlib.sha256(b''.join(struct.pack('<QQ', *words(t, p)) for p in X)).hexdigest()
        lines.append(f'{hashlib.sha256(held(t, part)).hexdigest()} {given} {t}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        got = list(struct.iter_unpack(f'<{K}Q', part)); bad = 0
        for i, p in enumerate(X):
            if t[0] == 'f':
                want = floats(t, *words(t, p)); bad += any(got[i][k] != int(v) for k, v in want.items())
            else:
                bad += list(got[i]) != exact(t, *p)
        miss = bool(gold) and lines[-1].split()[0] != gold[c][0]; other += miss; wrong += bool(bad)
        if bad or miss: print(t, bad, 'pairs not as C++ says', 'NOT the GB10' if miss else '')
    if sys.argv[2:] == ['--digests']:
        g.write_text('# GB10, CUDA 13.5 (V13.5.79), gate 2340, twice the same: SHA-256 of the 1,024 answers of 23 words (for floats with any NaN of an operator as one word), and of the inputs, of each type\n' + '\n'.join(lines) + '\n')
    print(f'{len(TYPES)} types, {len(TYPES) * N} pairs of 23 answers: {other if gold else "?"} types are not the GB10, {wrong} are not as C++ says'); sys.exit(bool(other or wrong))
