# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the numbers. check.py FILE holds the answers of cassert.cu to gb10.txt, and to the steps of Collatz
from each odd number to 1, at most 1,000, with the condition of each assert evaluated once.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 3
M64 = (1 << 64) - 1


def rows():
    r = random.Random('cassert'); return [i if i < 64 else r.getrandbits(r.choice([8, 16, 32, 48, 62])) for i in range(N)]


def exact(x):
    x |= 1; s = 0
    while x != 1 and s < 1000:
        x = 3 * (x >> 1) + 2 if x & 1 else x >> 1; x &= M64; s += 1
    return [x, s, s]


def packed(rs): return b''.join(struct.pack('<Q', x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        print(len(bad), 'not as C++ says; the first', X[bad[0]], got[bad[0]], exact(X[bad[0]]))
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 3 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} numbers: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
