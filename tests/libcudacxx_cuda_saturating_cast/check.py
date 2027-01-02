# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of cast.cu to gb10.txt, and every word to what
<cuda/numeric> of CCCL 3.5.0 documents for cuda::saturating_overflow_cast: the value itself when it fits, else the nearest limit
of the target type with overflow set. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
TYPES = [(8, True), (8, False), (16, True), (16, False), (32, True), (32, False), (64, True), (64, False)]


def limits(bits, signed): return (-(1 << bits - 1), (1 << bits - 1) - 1) if signed else (0, (1 << bits) - 1)


def rows():
    near = {0, 1, -1, 2, -2}
    for bits, signed in TYPES:
        lo, hi = limits(bits, signed)
        near |= {lo - 1, lo, lo + 1, hi - 1, hi, hi + 1}
    out = []
    for t, (bits, signed) in enumerate(TYPES):
        lo, hi = limits(bits, signed)
        out += [(t, v) for v in sorted(near) if lo <= v <= hi]
    return out


def expected(v):
    words = []
    for bits, signed in TYPES:
        lo, hi = limits(bits, signed)
        r, o = (lo, 1) if v < lo else (hi, 1) if v > hi else (v, 0)
        words += [r & (1 << 64) - 1, o]
    return words


def packed(rs): return struct.pack('<Q', len(rs)) + b''.join(struct.pack('<QQ', t, v & (1 << 64) - 1) for t, v in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    R = rows(); K = 2 * len(TYPES)
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == len(R) * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, (t, v) in enumerate(R) if list(got[i]) != expected(v)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(R)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as CCCL 3.5.0 says; the first', R[bad[0]], got[bad[0]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5: SHA-256 of the answers for {len(R)} rows of {K} words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{len(R)} rows x 8 types: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as CCCL 3.5.0 says'); sys.exit(bool(miss or bad))
