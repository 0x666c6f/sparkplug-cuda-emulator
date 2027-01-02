# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of annotated_ptr.cu to gb10.txt, and every word to the
memory it reads: a property changes where a word may stay in L2, never its value. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K, T = 2048, 24, 256
M32 = (1 << 32) - 1


def rows():
    r = random.Random('annotated_ptr'); return [tuple(r.getrandbits(32) if r.random() < .8 else r.choice([0, M32, 1, 1 << 31]) for _ in range(8)) for _ in range(N)]


def exact(X, i):
    x = X[i]; t, blk = i % T, i // T; whole = [w for row in X[blk * T:(blk + 1) * T] for w in row]
    return [x[0], x[1], x[2], x[3], x[4], x[5], x[6], 5, 15, x[7], x[1], X[blk * T + (t + 1) % T][2] ^ 0xA5A5A5A5, x[3], x[4],
            whole[(8 * t + 61) % (8 * T)], whole[(8 * t + 1000) % (8 * T)]] + [(x[7 - k] * 2654435761) & M32 for k in range(8)]


def packed(rs): return b''.join(struct.pack('<8I', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}I', data)); bad = [i for i in range(N) if list(got[i]) != exact(X, i)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(X, bad[0]); print(len(bad), 'rows not as the memory says; the first', bad[0], 'words', [j for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 24 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as the memory says'); sys.exit(bool(miss or bad))
