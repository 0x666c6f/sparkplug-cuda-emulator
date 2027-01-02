# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of initializer_list.cu to gb10.txt, and every word to what C++ says:
the elements in order and backwards, size, empty, and min, max and minmax of a list (minmax gives the first smallest and the last largest).
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 8
M32, M64 = (1 << 32) - 1, (1 << 64) - 1


def rows():
    r = random.Random('initializer_list')
    return [[r.randrange(-5, 5) if i % 2 else r.getrandbits(32) - (1 << 31) for _ in range(8)] for i in range(N)]


def walk(l):
    h = len(l)
    for v in l: h = (h * 1000003 + (v & M32)) & M64
    return h


def back(l):
    h = 0
    for v in reversed(l): h = (h * 31 + (v & M32)) & M64
    return h


def exact(x):
    t = x[4:]; lo = min(t); hi = max(t)
    return [walk(x), walk([]), walk([x[3]]), back(x[:5]), min(x) & M32, max(x) & M32, (lo & M32) | (hi & M32) << 32, 3 | 1 << 32]


def packed(rs): return b''.join(struct.pack('<8I', *(v & M32 for v in r)) for r in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(X[bad[0]]); print(len(bad), 'rows not as C++ says; the first differs in words', [j for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 8 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
