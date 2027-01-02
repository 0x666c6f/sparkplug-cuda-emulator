# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: the answers of sm121_features.cu against nvcc -arch=sm_121a's target questions, exact saturating
and lane arithmetic, and gb10.txt."""
import hashlib, pathlib, random, struct, sys
N, K, M64 = 4096, 12, (1 << 64) - 1
# bits of questions(): NV_HAS_FEATURE_SM_ 90a 100a 103a 107a 110a 120a 121a 100f 103f 107f 110f 120f 121f, NV_PROVIDES_SM_120,
# NV_IS_EXACTLY_SM_121, NV_IS_DEVICE, NV_IS_HOST. An sm_121a kernel has 121a and the families 120f and 121f; the host has NV_IS_HOST alone.
KERNEL = 1 << 6 | 1 << 11 | 1 << 12 | 1 << 13 | 1 << 14 | 1 << 15
HOST = 1 << 16


def rows():
    r = random.Random('sm121_features'); edges = [0x00, 0x01, 0x7F, 0x80, 0x81, 0xFF]
    out = []
    for i in range(N):
        if i % 4 == 0: a, b = (sum(r.choice(edges) << 8 * k for k in range(8)) for _ in range(2))
        elif i % 4 == 1: a, b = (sum((r.choice([0x7F, 0x80, 0xFF, 0x00]) if k % 2 else r.choice([0xFF, 0x00])) << 8 * k for k in range(8)) for _ in range(2))
        else: a, b = r.getrandbits(64), r.getrandbits(64)
        out.append((a, b))
    return out


def sx(v, n): v &= (1 << n) - 1; return v - (1 << n) if v >> (n - 1) else v
def sat(v, n, signed): lo, hi = (-(1 << n - 1), (1 << n - 1) - 1) if signed else (0, (1 << n) - 1); return min(max(v, lo), hi) & ((1 << n) - 1)
def part(x, k, n, signed): v = (x >> k) & ((1 << n) - 1); return sx(v, n) if signed else v


def lanes(f): return sum((f(i) & 0xFF) << 8 * i for i in range(8))


def model(a, b):
    w = [KERNEL]
    w.append(sat(part(a, 0, 8, 1) + part(b, 0, 8, 1), 8, 1) | sat(part(a, 8, 8, 1) - part(b, 8, 8, 1), 8, 1) << 8 |
             sat(part(a, 16, 8, 0) + part(b, 16, 8, 0), 8, 0) << 16 | sat(part(a, 24, 8, 0) - part(b, 24, 8, 0), 8, 0) << 24)
    w.append(sat(part(a, 0, 16, 1) + part(b, 0, 16, 1), 16, 1) | sat(part(a, 16, 16, 1) - part(b, 16, 16, 1), 16, 1) << 16 |
             sat(part(a, 32, 16, 0) + part(b, 32, 16, 0), 16, 0) << 32 | sat(part(a, 48, 16, 0) - part(b, 48, 16, 0), 16, 0) << 48)
    w.append(sat(part(a, 0, 32, 1) + part(b, 0, 32, 1), 32, 1) | sat(part(a, 32, 32, 0) + part(b, 32, 32, 0), 32, 0) << 32)
    w.append(sat(part(a, 0, 32, 1) - part(b, 0, 32, 1), 32, 1) | sat(part(a, 32, 32, 0) - part(b, 32, 32, 0), 32, 0) << 32)
    u = lambda x, i: part(x, 8 * i, 8, 0); s = lambda x, i: part(x, 8 * i, 8, 1)
    w.append(lanes(lambda i: u(a, i) + u(b, i))); w.append(lanes(lambda i: u(a, i) - u(b, i)))
    w.append(lanes(lambda i: min(s(a, i), s(b, i)))); w.append(lanes(lambda i: max(u(a, i), u(b, i))))
    w.append(lanes(lambda i: -s(a, i))); w.append(lanes(lambda i: u(a, i) + 1))
    w.append((lanes(lambda i: min(u(a, i), u(b, i))) ^ lanes(lambda i: max(s(a, i), s(b, i))) << 1) & M64)
    return w


def packed(rs): return b''.join(struct.pack('<2Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 8 * (N * K + 1), len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); words = struct.unpack(f'<{N * K + 1}Q', data); got = [words[K * i:K * i + K] for i in range(N)]
    bad = [(i, [j for j in range(K) if got[i][j] != model(*x)[j]]) for i, x in enumerate(X) if list(got[i]) != model(*x)]
    host = words[-1] != HOST
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as sm_121a and the arithmetic say; the first', bad[0][0], 'words', bad[0][1], [hex(got[bad[0][0]][j]) for j in bad[0][1]])
    if host: print('the host answers', hex(words[-1]), 'where nvcc\'s host code has', hex(HOST))
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {N:,} rows of 12 words and the host word, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as sm_121a says, host {"wrong" if host else "right"}'); sys.exit(bool(miss or bad or host))
