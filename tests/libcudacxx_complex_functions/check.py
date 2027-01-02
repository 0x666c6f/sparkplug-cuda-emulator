# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of complex_functions.cu to gb10.txt, and every value near Python's
cmath (in double; within 2^-18 of the size of the result times 1 + the largest argument of a sine, cosine or
exponential in it, as the parts of a complex value come out of several rounded steps); none
is NaN, and no input gives a result of 1e30 or more. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import cmath, hashlib, math, pathlib, random, struct, sys
N, K = 4096, 26
S = [1.0, -1.0, 0.5, 2.0, 3.0, -2.5, 1e-3, 1e-20, 1.4e-45, 10.0, -10.0, 0.75, 3.1415927, -1.5707964, 1e-38, -7.25]


def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]
def word(u): return struct.unpack('<f', struct.pack('<I', u))[0]


def rows():
    r = random.Random('complex_functions'); out = []
    while len(out) < N:
        i = len(out)
        v = [r.choice(S) for _ in range(4)] if i < 1024 else [r.choice([1, -1]) * r.uniform(1, 8) * 10 ** r.uniform(-3, 0.5) for _ in range(4)]
        if i < 1024 and r.random() < .25: v[r.randrange(2)] = r.choice([0.0, -0.0])  # one part zero, never both
        v[2], v[3] = max(min(v[2], 4.0), -4.0), max(min(v[3], 4.0), -4.0)
        if v[2] == 0: v[2] = 0.5  # pow(w.real(), z) of 0 is not here
        t = tuple(f32(t) for t in v)
        try:
            if exact(*t)[2] < 1e30: out.append(t)  # no result near the end of float, where an infinity could make a NaN
        except (OverflowError, ValueError):
            pass
    return out


def exact(a, b, c, d):
    z, w = complex(a, b), complex(c, d)
    vals = [abs(z), cmath.phase(z), cmath.exp(z), cmath.log(z), cmath.log10(z), cmath.sqrt(z), cmath.exp(c * cmath.log(z)),
            cmath.exp(z * cmath.log(complex(c, 0))), cmath.rect(abs(a), b), cmath.sin(z), cmath.cos(z), cmath.sinh(z), cmath.cosh(z), cmath.exp(w) * z]
    out = []
    for v in vals:
        out += [v] if isinstance(v, float) else [v.real, v.imag]
    # how far float rounding of the arguments moves a value: the largest argument that a sine, cosine or exponential gets
    big = 1 + max(abs(a), abs(b), abs(c), abs(d), abs(cmath.log(z)) * (abs(w) + 1), abs(z) * abs(math.log(abs(c))))
    return out, [abs(v) * big for v in vals for _ in ((0,) if isinstance(v, float) else (0, 1))], max(abs(v) for v in vals)


def near(got, want, size):
    g = word(got)
    if math.isnan(g): return False
    if math.isinf(g) or abs(want) > 3e38: return abs(want) > 3e38 and math.isinf(g) or abs(g - want) <= 2 ** -18 * size
    return abs(g - want) <= 2 ** -18 * size + 2e-44


def packed(rs): return b''.join(struct.pack('<4f', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}I', data)); far = []
    for i, x in enumerate(X):
        want, size, _ = exact(*x)
        far += [(i, j) for j in range(K) if not near(got[i][j], want[j], size[j])]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if far: print(len(far), 'values far from cmath; the first row', far[0][0], X[far[0][0]], 'word', far[0][1], word(got[far[0][0]][far[0][1]]), exact(*X[far[0][0]])[0][far[0][1]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 4,096 answers of 26 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(far)} values far from cmath'); sys.exit(bool(miss or far))
