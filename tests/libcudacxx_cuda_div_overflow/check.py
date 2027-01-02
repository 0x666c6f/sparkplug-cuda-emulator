# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of div.cu to gb10.txt, and every word to what
<cuda/numeric> of CCCL 3.5.0 does for cuda::div_overflow<R>(l, r): the quotient truncated toward zero, as R wraps it, with
overflow set when it does not fit R; where one operand is unsigned, the other negative and R unsigned, overflow is set whenever
l is not 0, and the value is the quotient negated in the unsigned type of |l| / |r| before it is cast to R
(cuda/__numeric/div_overflow.h). check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
OPS = [(8, True), (8, False), (32, True), (32, False), (64, True), (64, False)]
RESULTS = [(8, True), (8, False), (16, True), (32, True), (32, False), (64, True), (64, False)]
M64 = (1 << 64) - 1


def limits(bits, signed): return (-(1 << bits - 1), (1 << bits - 1) - 1) if signed else (0, (1 << bits) - 1)


def near(t):
    lo, hi = limits(*t)
    return sorted({v for v in (lo, lo + 1, -2, -1, 0, 1, 2, 3, 7, hi - 1, hi) if lo <= v <= hi})


def arith(l, t):  # the type of l / r in C++: both promoted, then the usual arithmetic conversions
    p = lambda x: (32, True) if x[0] < 32 else x
    a, b = p(l), p(t)
    if a[1] == b[1]: return max(a, b)
    s, u = (a, b) if a[1] else (b, a)
    if u[0] >= s[0]: return u
    return s


def common(l, t): return l if l == t else arith(l, t)  # common_type of one type is that type itself


def wrap(v, r):
    bits, signed = r; v &= (1 << bits) - 1
    if signed and v >> bits - 1: v -= 1 << bits
    return v


def fits(v, r): lo, hi = limits(*r); return lo <= v <= hi


def representable(r, l, t):
    return (r[0] > l[0] and r[0] > t[0] and r[1]) or (r[0] >= l[0] and r[0] >= t[0] and not l[1] and not t[1] and not r[1])


def div(r, l, t, a, b):
    q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
    if representable(r, l, t): return wrap(q, r), 0
    if l[1] and t[1] or a >= 0 and b >= 0: return wrap(q, r), int(not fits(q, r))
    # |l| / |r| in the unsigned types of uabs, negated in the type of that division, then cast to R
    a_t = arith((l[0], False), (t[0], False))
    return wrap(wrap(q, a_t), r), int(a != 0) if not r[1] else int(not fits(q, r))


def rows():
    return [(6 * i + j, a, b) for i, l in enumerate(OPS) for j, t in enumerate(OPS) for a in near(l) for b in near(t) if b != 0]


def expected(p, a, b):
    l, t = OPS[p // 6], OPS[p % 6]; c = common(l, t); w = []
    for r in [c] + RESULTS:
        v, o = div(r, l, t, a, b); w += [v & M64, o]
    v, o = div((32, True), l, t, a, b)
    return w + [v & M64, o, c[0] // 8 | int(c[1]) << 8 | 1 << 9]


def packed(rs): return struct.pack('<Q', len(rs)) + b''.join(struct.pack('<QQQ', p, a & M64, b & M64) for p, a, b in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    R = rows(); K = 19
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == len(R) * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(R) if list(got[i]) != expected(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(R)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as CCCL 3.5.0 says; the first', R[bad[0]], [hex(x) for x in got[bad[0]]], [hex(x) for x in expected(*R[bad[0]])])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5: SHA-256 of the answers for {len(R)} rows of {K} words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{len(R)} rows x 9 results: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as CCCL 3.5.0 says'); sys.exit(bool(miss or bad))
