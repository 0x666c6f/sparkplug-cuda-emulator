# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the floats. check.py FILE holds the answers of float_whole.cu to gb10.txt, and every word to what CUDA says:
lrint and llrint round a half to even, lround and llround away from zero; past the range of long long the nearest end of it, for a NaN
the least long long (long has 64 bits here). The last word has to be 1: on the host every call has the C library's answer.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, math, pathlib, random, struct, sys
N, K = 8192, 5
LEAST, MOST = -(1 << 63), (1 << 63) - 1


def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]
def word(u): return struct.unpack('<f', struct.pack('<I', u))[0]


EDGES = [0.0, -0.0, word(1), word(0x80000001), 0.49999997, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, 8388607.5, 8388608.5, -8388609.0,
         2.0 ** 62, -2.0 ** 62, 2.0 ** 63, -2.0 ** 63, word(0x5EFFFFFF), word(0xDEFFFFFF), 2.0 ** 64, -2.0 ** 64, 1e19, -1e19, 1e30, -1e30,
         word(0x7F7FFFFF), word(0xFF7FFFFF), math.inf, -math.inf, word(0x7FC00000), word(0xFFC00000), word(0x7FA00001), word(0x7F800001), word(0xFFFFFFFF)]


def rows():
    r = random.Random('float_whole'); out = [f32(x) for x in EDGES]
    while len(out) < N:
        k = len(out) % 4
        x = r.uniform(-8, 8) if k == 0 else r.randrange(-100, 100) + 0.5 if k == 1 else r.choice([1, -1]) * 2.0 ** r.uniform(0, 66) if k == 2 else word(r.getrandbits(32))
        out.append(f32(x))
    return out


def whole(x, even):
    if math.isnan(x): return LEAST
    if math.isinf(x): return MOST if x > 0 else LEAST
    if even: v = round(x)  # Python's round of a float: a half to the even one, exactly
    else:
        q = math.floor(abs(x)); v = int(math.copysign(q + (abs(x) - q >= 0.5), x))
    return MOST if v > MOST else LEAST if v < LEAST else int(v)


def want(x): return [whole(x, True)] * 2 + [whole(x, False)] * 2


def packed(rs): return b''.join(struct.pack('<f', x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}q', data))
    bad = [(i, j) for i, x in enumerate(X) for j in range(4) if got[i][j] != want(x)[j]]
    for i, j in bad[:6]: print('not as CUDA says:', X[i], j, got[i][j], want(X[i])[j])
    host = sum(w[4] != 1 for w in got)
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 8,192 answers of 5 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} floats: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} words not as CUDA says, {host} rows with other answers on the host')
    sys.exit(bool(miss or bad or host))
