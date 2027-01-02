# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of inplace_vector.cu to gb10.txt, and every word to what C++ says
of inplace_vector<int32_t, 8>: push_back, try_push_back when full, insert, erase, resize with a value, front, back, comparison and pop_back.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 16
M = 0xFFFFFFFF


def rows():
    r = random.Random('inplace_vector'); out = []
    for i in range(N):
        x = [r.getrandbits(32) if r.random() < .5 else r.randrange(-4, 4) & M for _ in range(12)] + [i % 9 if i < 1000 else r.getrandbits(32), r.getrandbits(32), r.getrandbits(32), (i // 9) % 9 if i < 1000 else r.getrandbits(32)]
        out.append(x)
    return out


def s32(u): return u - (1 << 32) if u >> 31 else u


def exact(x):
    v = [s32(x[i]) for i in range(x[12] % 9)]; o = [0] * K
    o[0] = int(len(v) < 8)
    if len(v) < 8: v.append(s32(x[8]))
    if len(v) < 8: v.insert(x[13] % (len(v) + 1), s32(x[9]))
    if v: del v[x[14] % len(v)]
    n = x[15] % 9; v = v[:n] + [-1] * (n - len(v))
    o[1], o[2] = len(v), int(not v); o[3] = v[0] & M if v else 0xEEEE; o[4] = v[-1] & M if v else 0xEEEE
    for i in range(8): o[5 + i] = v[i] & M if i < len(v) else 0xEEEE
    w = v[:-1] if v else []; o[13], o[14], o[15] = 1, int(w < v), len(w)
    return o


def packed(rs): return b''.join(struct.pack(f'<{K}I', *r) for r in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}I', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(X[bad[0]]); print(len(bad), 'rows not as C++ says; the first:', X[bad[0]], 'words', [j for j in range(K) if got[bad[0]][j] != e[j]], [hex(v) for v in got[bad[0]]], [hex(v) for v in e])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 16 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
