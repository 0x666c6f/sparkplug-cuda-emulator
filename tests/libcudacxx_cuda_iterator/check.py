# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of iterator.cu to gb10.txt, and every word but those of the
shuffle to what libcu++ documents; the shuffle of 0..n-1 is held to be a permutation: its first eight differ and are below n, and for
n <= 32 its values are all of 0..n-1. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 32
M32 = (1 << 32) - 1


def mix(a, b): return a ^ (((b << 7) | (b >> 25)) & M32)


def rows():
    r = random.Random('iterator'); return [tuple(r.getrandbits(32) if r.random() < .8 else r.choice([0, 1, M32, 1 << 31]) for _ in range(8)) for _ in range(N)]


def exact(x):
    k = x[7] % 8; idx = [x[3] % 8, x[0] % 8, 7, 0]
    # word 10: libcu++ 3.5 takes the difference of two discard_iterators as rhs - lhs, so (d + 9) - d is -9
    w = [(x[0] + k) & M32, 21, x[1] ^ 2, (3 * x[k] + 1) & M32, (x[k % 4] + x[4 + k % 4]) & M32, mix(x[k % 7], x[k % 7 + 1]), mix(x[2], x[3]),
         x[idx[k % 4]], x[3 * (k % 3)], x[2 * (k % 4)], -9 & M32] + [x[i] ^ (i * 0x9E3779B9 & M32) for i in range(8)] + [x[6] >> 1, x[7] >> 1, (3 * x[2] + 1) & M32, x[3] >> 1]
    return w


def shuffle_ok(x, got):
    n = x[6] % 64 + 1; first = got[23:31]; m = min(n, 8)
    if any(v >= n for v in first[:m]) or len(set(first[:m])) != m or any(v != M32 for v in first[m:]): return False
    return n > 32 or got[31] == (1 << n) - 1


def packed(rs): return b''.join(struct.pack('<8I', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}I', data)); bad = [i for i, x in enumerate(X) if list(got[i][:23]) != exact(x) or not shuffle_ok(x, got[i])]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(X[bad[0]]); print(len(bad), 'rows not as libcu++ says; the first', bad[0], 'words', [j for j in range(23) if got[bad[0]][j] != e[j]], 'shuffle', shuffle_ok(X[bad[0]], got[bad[0]]))
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 32 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as libcu++ says'); sys.exit(bool(miss or bad))
