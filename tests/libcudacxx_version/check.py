# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the numbers. check.py FILE holds the answers of version.cu to gb10.txt, and every macro, in the kernel
and on the host, to its value in macros.txt: that of <cuda/std/version> of CCCL 3.5.0 for C++17, 0 for one that is not defined.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 3
HERE = pathlib.Path(__file__).parent
TABLE = [(n, int(v)) for n, v in (line.split() for line in (HERE / 'macros.txt').read_text().splitlines() if line and not line.startswith('#'))]
M = len(TABLE)


def rows():
    r = random.Random('version'); return [i if i < M else r.getrandbits(64) for i in range(N)]


def exact(x): i = x % M; return [i, TABLE[i][1], TABLE[i][1]]


def packed(rs): return b''.join(struct.pack('<Q', x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = HERE / 'gb10.txt'; gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    for i in sorted({X[b] % M for b in bad})[:8]:
        b = next(b for b in bad if X[b] % M == i); print(TABLE[i][0], 'is', TABLE[i][1], 'but', got[b][1], 'in the kernel and', got[b][2], 'on the host')
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 3 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} macros: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as macros.txt says'); sys.exit(bool(miss or bad))
