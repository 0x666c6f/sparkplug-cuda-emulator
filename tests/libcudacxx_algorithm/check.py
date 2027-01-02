# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of algorithm.cu to gb10.txt, and every word to what C++ says
(minmax_element gives the first smallest and the last largest).
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import bisect, hashlib, itertools, pathlib, random, struct, sys
N, KIN, KOUT = 2048, 18, 68
M = 0xFFFFFFFF


def rows():
    r = random.Random('algorithm'); out = []
    for i in range(N):
        kind = i % 4
        if kind == 0: v = [r.randrange(8) for _ in range(16)]
        elif kind == 1: v = sorted(r.randrange(-50, 50) for _ in range(16))
        elif kind == 2: v = [r.getrandbits(32) - (1 << 31) for _ in range(16)]
        else: v = list(range(16)); r.shuffle(v); v = [x - 8 for x in v]
        if i % 37 == 0: v = sorted(v, reverse=True)
        key = r.choice(v) if r.random() < .6 else r.randrange(-60, 60)
        out.append(v + [key, r.getrandbits(32)])
    return out


def next_permutation(a):
    a = list(a); i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]: i -= 1
    if i < 0: return False, a[::-1]
    j = len(a) - 1
    while a[j] <= a[i]: j -= 1
    a[i], a[j] = a[j], a[i]; a[i + 1:] = reversed(a[i + 1:])
    return True, a


def exact(row):
    v, key, k = row[:16], row[16], row[17] % 16; s = sorted(v); t = v[k:] + v[:k]
    first_min = v.index(min(v)); first_max = v.index(max(v)); last_max = len(v) - 1 - v[::-1].index(max(v))
    adj = next((i for i in range(15) if v[i] == v[i + 1]), 16); ok, p = next_permutation(v)
    o = s + t + [len(set(s)), s[k], first_min, first_max, v.count(key), v.index(key) if key in v else 16, bisect.bisect_left(s, key), bisect.bisect_right(s, key),
                 key in s, v == s, all(y >= 0 for y in v), key in v, all(y >= 0 for y in v), v < s, v == s, ok] + p + [min(max(key, s[0]), s[15]), adj, True, first_min | last_max << 8]
    return [int(x) & M for x in o]


def packed(rs): return b''.join(struct.pack(f'<{KIN}I', *(x & M for x in r)) for r in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * KOUT * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{KOUT}I', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(X[bad[0]]); print(len(bad), 'rows not as C++ says; the first differs in words', [j for j in range(KOUT) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 68 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
