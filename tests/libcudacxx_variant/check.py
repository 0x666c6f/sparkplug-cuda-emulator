# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of variant.cu to gb10.txt, and to what C++ says of each
variant (index, value, comparison by index and then by value, swap, emplace, visit of two after the swap). check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, math, pathlib, random, struct, sys
N, K = 2048, 12
SIZE = [1, 4, 8, 4, 8]
SPECIAL = [0, 1, 0x80, 0xFF, 0x7FFFFFFF, 0x80000000, 0x3F800000, 0xBF800000, 0x7FC00000, 0x7F800000, 0x3FF0000000000000, 0x7FF8000000000000, 0x8000000000000000, (1 << 64) - 1]


def rows():
    r = random.Random('variant'); out = [(i, w, j, v) for i in range(5) for j in range(5) for w in SPECIAL[:8] for v in SPECIAL[:8]][:1600]
    while len(out) < N:
        i, j = r.randrange(5), r.randrange(5); w = r.choice(SPECIAL) if r.random() < .3 else r.getrandbits(64); v = w if r.random() < .3 else r.choice(SPECIAL) if r.random() < .3 else r.getrandbits(64)
        out.append((i, w, j, v))
    return out[:N]


def held(i, w):
    """The bits the variant keeps, and its value as Python sees it."""
    bits = w & ((1 << 8 * SIZE[i]) - 1)
    if i == 0: return bits, bits - 256 if bits >> 7 else bits
    if i == 1: return bits, bits - (1 << 32) if bits >> 31 else bits
    if i == 2: return bits, bits
    if i == 3: return bits, struct.unpack('<f', struct.pack('<I', bits))[0]
    return bits, struct.unpack('<d', struct.pack('<Q', bits))[0]


def exact(i, w, j, v):
    (ab, av), (bb, bv) = held(i, w), held(j, v)
    lt = i < j or (i == j and av < bv); eq = i == j and av == bv; gt = i > j or (i == j and av > bv)
    e = (w >> 8) & 0xFF
    return [i, ab, int(i == 3), ab if i == 1 else 0xEEEE, int(eq), int(lt), int(not eq), int(gt or eq), j, bb, e << 8, SIZE[i] * 17]  # after the swap b holds what a held


def packed(rs):
    return b''.join(struct.pack('<4Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [k for k, x in enumerate(X) if list(got[k]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as C++ says, the first:', X[bad[0]], [hex(v) for v in got[bad[0]]], [hex(v) for v in exact(*X[bad[0]])])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 12 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
