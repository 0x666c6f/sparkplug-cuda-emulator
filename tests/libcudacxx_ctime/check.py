# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of ctime.cu to gb10.txt, and every word to what C++ says:
the clock does not go back, time and timespec_get agree and count the seconds of the global timer
(on a GB10 the host's monotonic clock and some seconds more, not the calendar), timespec_get refuses another base and no
timespec, and difftime is the difference as a double. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 4
M64 = (1 << 64) - 1
E = [0, 1, -1, 2, 1 << 31, -(1 << 31), (1 << 53) + 1, -(1 << 53) - 1, (1 << 62) - 1, -(1 << 62), 1767225600, 1767225599, 10 ** 15, 3]


def rows():
    r = random.Random('ctime'); out = []
    for i in range(N):
        a = r.choice(E) if i % 2 else r.randint(-(1 << 62), (1 << 62) - 1) >> r.randrange(62)
        b = r.choice(E) if i % 3 == 0 else r.randint(-(1 << 62), (1 << 62) - 1) >> r.randrange(62)
        out.append((a, b, r.randint(-(1 << 40), 1 << 40), r.randint(-999999999, 999999999)))
    return out


def exact(end, start, sec, nsec):
    return [0xFF, struct.unpack('<Q', struct.pack('<d', float(end - start)))[0], sec & M64, nsec & M64]


def packed(rs): return b''.join(struct.pack('<4q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as C++ says; the first', X[bad[0]], 'words', [j for j in range(K) if got[bad[0]][j] != e[j]], 'flags', hex(got[bad[0]][0]))
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 4 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
