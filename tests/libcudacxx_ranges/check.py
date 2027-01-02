# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of ranges.cu to gb10.txt, and every word to what C++ says of each view:
a fold of the elements it gives (FNV over their 32-bit words), their count, and size and empty. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, KIN, K = 2048, 18, 16
M32, M64 = (1 << 32) - 1, (1 << 64) - 1


def rows():
    r = random.Random('ranges'); out = []
    for i in range(N):
        v = [r.randrange(-20, 20) for _ in range(16)] if i % 2 else [r.getrandbits(32) - (1 << 31) for _ in range(16)]
        out.append(v + [r.getrandbits(32) if i >= 17 * 8 else i % 17, r.choice(v) if r.random() < .5 else r.randrange(-25, 25)])
    return out


def fold(xs):
    h = 0x811C9DC5
    for x in xs: h = ((h ^ (x & M32)) * 0x100000001B3) & M64
    return h


def s32(u): u &= M32; return u - (1 << 32) if u >> 31 else u


def take_while(a, p):
    out = []
    for x in a:
        if not p(x): break
        out.append(x)
    return out


def exact(row):
    a, k, b = row[:16], (row[16] & M32) % 17, row[17]; small = lambda v: v < b
    o = [fold(range(b, b + k)), fold(a[:k]), fold(a[k:]), fold([x for x in a if small(x)]), sum(1 for x in a if small(x)), fold([s32(x * 3 + 1) for x in a]), fold(a[::-1]),
         fold(take_while(a, small)), fold(a[len(take_while(a, small)):]), fold([b]), fold([b] * k), fold(a[16 - k:]), fold(a[k // 2:16 - k // 2]), k | int(k == 16) << 32,
         fold([x ^ 0x5A5A for x in a[k // 3:][:5][::-1]]), fold([s32(x + i) for i, x in enumerate(a)])]
    return o


def packed(rs): return b''.join(struct.pack(f'<{KIN}I', *(x & M32 for x in r)) for r in rs)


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
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 16 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
