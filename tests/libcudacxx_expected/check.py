# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of expected.cu to gb10.txt, and to what C++ says of
expected<int32_t, uint16_t>: value_or, error, and_then, transform, or_else, transform_error, comparisons and assignment of an unexpected.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 12
EDGE = [0, 1, 2, 3, -1, -2, 0x7FFFFFFF, -0x80000000, 0x55555555, 0xFF, 0x100, 0xFFFF, 0x10000, -0x10000]


def rows():
    r = random.Random('expected'); out = []
    for has in (0, 1):
        for v in EDGE:
            for e in (0, 1, 0xFF, 0x100, 0xBAD, 0xFFFF):
                out.append((has, v & 0xFFFFFFFF, e, r.choice([v, v + 1, e, 0, -1]) & 0xFFFFFFFF))
    while len(out) < N:
        v = r.choice(EDGE) if r.random() < .2 else r.getrandbits(32); e = r.getrandbits(16); w = v if r.random() < .25 else (e if r.random() < .3 else r.getrandbits(32))
        out.append((r.getrandbits(1), v & 0xFFFFFFFF, e, w & 0xFFFFFFFF))
    return out[:N]


def s32(u): return u - (1 << 32) if u >> 31 else u
def bits(e): return e[1] & 0xFFFFFFFF if e[0] else e[1] | 1 << 32


def exact(has, vu, err, wu):
    v, w = s32(vu), s32(wu); a = (True, v) if has else (False, err)
    trunc = lambda y: abs(y) // 2 * (1 if y >= 0 else -1)
    and_then = ((True, trunc(v)) if v % 2 == 0 else (False, 0xBAD)) if has else a
    transform = (True, s32(vu * 3 & 0xFFFFFFFF)) if has else a
    or_else = a if has else ((True, err) if err < 0x100 else (False, err ^ 0xFFFF))
    transform_error = a if has else (False, (err + 1) & 0xFFFF)
    return [int(has), int(has), (v if has else w) & 0xFFFFFFFF, err if not has else wu & 0xFFFF, bits(and_then), bits(transform), bits(or_else), bits(transform_error),
            int(has and v == w), int(not has and err == err), int(has and v == w), bits((False, wu & 0xFFFF))]


def packed(rs): return b''.join(struct.pack('<4Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [k for k, x in enumerate(X) if list(got[k]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as C++ says, the first:', X[bad[0]], [hex(v) for v in got[bad[0]]], [hex(v) for v in exact(*X[bad[0]])])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 12 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
