# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of sub.cu to gb10.txt, and every word to what
<cuda/numeric> of CCCL 3.5.0 does for cuda::saturating_sub_overflow(x, y): x - y where it fits; else overflow is set and the value
is the minimum of a signed type when y > 0, its maximum when y < 0, and 0 for an unsigned type (cuda/__numeric/
saturating_sub_overflow.h). Both forms give the same. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
TYPES = [(8, True), (8, False), (16, True), (16, False), (32, True), (32, False), (64, True), (64, False)]
M64 = (1 << 64) - 1


def limits(bits, signed): return (-(1 << bits - 1), (1 << bits - 1) - 1) if signed else (0, (1 << bits) - 1)


def near(t):
    lo, hi = limits(*t); mid = hi // 2 + 1
    return sorted({v for v in (lo, lo + 1, lo + 2, -2, -1, 0, 1, 2, mid - 1, mid, hi - 1, hi) if lo <= v <= hi})


def rows(): return [(i, x, y) for i, t in enumerate(TYPES) for x in near(t) for y in near(t)]


def expected(i, x, y):
    lo, hi = limits(*TYPES[i]); d = x - y
    if lo <= d <= hi: v, o = d, 0
    elif TYPES[i][1]: v, o = (lo if y > 0 else hi), 1
    else: v, o = 0, 1
    return [v & M64, o, v & M64, o]


def packed(rs): return struct.pack('<Q', len(rs)) + b''.join(struct.pack('<QQQ', i, x & M64, y & M64) for i, x, y in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    R = rows(); K = 4
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == len(R) * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [j for j, r in enumerate(R) if list(got[j]) != expected(*r)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(R)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as CCCL 3.5.0 says; the first', R[bad[0]], [hex(x) for x in got[bad[0]]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5: SHA-256 of the answers for {len(R)} rows of {K} words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{len(R)} rows, 2 forms: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as CCCL 3.5.0 says'); sys.exit(bool(miss or bad))
