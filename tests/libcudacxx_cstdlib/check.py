# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of cstdlib.cu to gb10.txt, and every word to what C++ says:
abs of the least number is left out, division truncates toward zero, and heap memory that was written reads back.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 10
M32, M64 = (1 << 32) - 1, (1 << 64) - 1
E32 = [0, 1, -1, 2, -2, 3, 7, -7, 0x7FFFFFFF, -0x7FFFFFFF, 1 << 30, -(1 << 30), 100, -100]
E64 = [0, 1, -1, 2, -2, 3, -3, (1 << 63) - 1, -(1 << 63) + 1, 1 << 40, -(1 << 40), 10 ** 18, -(10 ** 18)]


def rows():
    r = random.Random('cstdlib'); out = []
    for i in range(N):
        a = r.choice(E32) if i % 3 == 0 else r.randint(-0x7FFFFFFF, 0x7FFFFFFF); b = r.choice([v for v in E32 if v]) if i % 2 else r.randint(-0x7FFFFFFF, 0x7FFFFFFF) or 1
        c = r.choice(E64) if i % 3 == 1 else r.randint(-(1 << 63) + 1, (1 << 63) - 1) >> r.randrange(64); d = r.choice([v for v in E64 if v]) if i % 2 == 0 else (r.randint(-(1 << 63) + 1, (1 << 63) - 1) >> r.randrange(64)) or 3
        out.append((a, b, c, d))
    return out


def tdiv(x, y): q = abs(x) // abs(y); q = q if (x < 0) == (y < 0) else -q; return q, x - q * y


def exact(a, b, c, d):
    q, rem = tdiv(a, b); pq, pr = tdiv(c, d); s = 0
    for i in range(16): s += ((a * i) & M32) ^ ((c + 4 * i) & M64)
    return [abs(a) & M32, abs(c) & M64, abs(c) & M64, (q & M32) | (rem & M32) << 32, pq & M64, pr & M64, pr & M64, 1, 1, s & M64]


def packed(rs): return b''.join(struct.pack('<4Q', a & M32, b & M32, c & M64, d & M64) for a, b, c, d in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as C++ says; the first', X[bad[0]], 'words', [j for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 10 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
