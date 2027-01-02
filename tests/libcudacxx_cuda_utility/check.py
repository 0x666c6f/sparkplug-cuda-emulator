# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of utility.cu to gb10.txt, and every word to what libcu++
documents: in_range(v, start, end) is start <= v <= end (false when a float is NaN), and static_for calls its functor for each index in turn.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, math, pathlib, random, struct, sys
N, K = 2048, 4
M64 = (1 << 64) - 1
INTS = [(8, True), (8, False), (16, True), (16, False), (32, True), (32, False), (64, True), (64, False)]
F32 = [0x00000000, 0x80000000, 0x00000001, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x40490FDB]
F64 = [0, 1 << 63, 1, 0x3FF0000000000000, 0xBFF0000000000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000, 0xFFF4000000000001]


def value(t, bits):
    if t < 8:
        b, s = INTS[t]; v = bits & ((1 << b) - 1); return v - (1 << b) if s and v >> (b - 1) else v
    return struct.unpack('<f', struct.pack('<I', bits & 0xFFFFFFFF))[0] if t == 8 else struct.unpack('<d', struct.pack('<Q', bits))[0]


def rows():
    r = random.Random('utility'); out = []
    for i in range(N):
        t = i % 10
        if t < 8:
            b = INTS[t][0]; pick = lambda: r.getrandbits(b) if r.random() < .6 else r.choice([0, 1, (1 << b) - 1, 1 << (b - 1), (1 << (b - 1)) - 1])
            s, e, v = pick(), pick(), pick()
            if value(t, e) < value(t, s): s, e = e, s
            if r.random() < .3: v = r.choice([s, e])
        else:
            sp, bits = (F32, 32) if t == 8 else (F64, 64); pick = lambda: r.choice(sp) if r.random() < .5 else r.getrandbits(bits)
            s, e, v = pick(), pick(), pick()
            if not (math.isnan(value(t, s)) or math.isnan(value(t, e))) and value(t, e) < value(t, s): s, e = e, s
        out.append((i + 10 * r.getrandbits(20), v, s, e))
    return out


def exact(t, v, s, e):
    t %= 10; a = value(t, v); lo = value(t, s); hi = value(t, e)
    acc = 0
    for i in range(8): acc = (acc * 31 + (v >> (8 * i) & 0xFF) * (i + 1)) & M64
    b = sum(((s + e) & M64) << i for i in range(2, 20, 3)) & M64
    c = 0
    for i in range(5): c ^= (e * (i + 7)) & M64
    d = 0
    for i in range(10, 0, -2): d = (d * 3 + (v >> i) % 5) & M64
    return [int(lo <= a <= hi), acc, b, (c ^ d << 40) & M64]


def packed(rs): return b''.join(struct.pack('<4Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as libcu++ says; the first', bad[0], 'type', X[bad[0]][0] % 10, 'words', [j for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 4 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as libcu++ says'); sys.exit(bool(miss or bad))
