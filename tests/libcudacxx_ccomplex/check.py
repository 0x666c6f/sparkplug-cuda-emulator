# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of ccomplex.cu to gb10.txt, and every word to IEEE 754
arithmetic: complex<float> multiplies as (fl(ac) - fl(bd), fl(ad) + fl(bc)), each rounded to float; complex<double> as the same in double.
No input is infinite or NaN and no result overflows, so no operator gives a NaN. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 25
S = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x40000000, 0x3F000000,
     0x40490FDB, 0x3EAAAAAB, 0x5F000000, 0xDF000000, 0x1F000000, 0x42F60000, 0x33800000]


def rows():
    r = random.Random('ccomplex'); out = []
    for i in range(N):
        if i < 1024: out.append(tuple(r.choice(S) for _ in range(4)))
        else: out.append(tuple((r.getrandbits(32) & 0x807FFFFF) | (r.randrange(100, 155) << 23) for _ in range(4)))
    return out


def f(u): return struct.unpack('<f', struct.pack('<I', u))[0]
def u(x): return struct.unpack('<I', struct.pack('<f', x))[0]  # rounds a double to float, once: exact for one +, - or * of floats
def q(x): v = struct.unpack('<Q', struct.pack('<d', x))[0]; return [v & 0xFFFFFFFF, v >> 32]


def exact(*bits):
    a, b, c, d = map(f, bits); r32 = lambda x: f(u(x))
    mul = [u(r32(a * c) - r32(b * d)), u(r32(a * d) + r32(b * c))]
    cmp = (a == c and b == d) | (not (a == c and b == d)) << 1 | (b == 0) << 2 | 1 << 3
    return [u(a + c), u(b + d), u(a - c), u(b - d), *mul, bits[0], u(-b), bits[0], bits[1], u(a * c), u(b * c), u(c + a), bits[1], u(-a), u(-b), cmp,
            *q(a * c - b * d), *q(a * d + b * c), *q(a + c), *q(b + d)]


def packed(rs): return b''.join(struct.pack('<4I', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}I', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as IEEE 754 says; the first', [hex(v) for v in X[bad[0]]], 'words', [j for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 25 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as IEEE 754 says'); sys.exit(bool(miss or bad))
