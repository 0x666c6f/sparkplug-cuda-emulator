# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: cub_reduce.cu's Sum, Max and Min of __half and __nv_bfloat16 against the values and gb10.txt."""
import hashlib, math, pathlib, random, struct, sys
MOST, LENGTHS = 65537, [1, 2, 3, 4, 5, 31, 32, 33, 1023, 4099, 65537]
K = 2 * len(LENGTHS) * 3


def half(w): return struct.unpack('<e', struct.pack('<H', w))[0]
def bf16(w): return struct.unpack('<f', struct.pack('<I', w << 16))[0]


def inputs():
    r = random.Random(20270101)
    h = [struct.unpack('<H', struct.pack('<e', r.uniform(-1, 1)))[0] for _ in range(MOST)]
    b = [struct.unpack('<I', struct.pack('<f', r.uniform(-1, 1)))[0] >> 16 for _ in range(MOST)]
    for i in (7, 100, 4000): h[i] = b[i] = 0x8000  # a negative zero among them
    return h, b


def check(got):
    """Max and Min have the value of the largest and smallest element; Sum is near the exact sum: a tree of n - 1 roundings, each within
    half an ulp of its result, whose size is at most the sum of the magnitudes."""
    h, b = inputs(); bad = []; at = 0
    for name, words, value, ulp in (('half', h, half, 2.0**-11), ('bf16', b, bf16, 2.0**-8)):
        for n in LENGTHS:
            xs = [value(w) for w in words[:n]]; s, mx, mn = (value(got[at + k]) for k in range(3))
            bound = (n - 1) * ulp * sum(abs(x) for x in xs) + 1e-30
            if not abs(s - math.fsum(xs)) <= bound: bad.append(f'{name} n={n} sum')
            if mx != max(xs): bad.append(f'{name} n={n} max')
            if mn != min(xs): bad.append(f'{name} n={n} min')
            at += 3
    return bad


def packed():
    h, b = inputs(); return struct.pack(f'<{2 * MOST}H', *h, *b)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed()); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 8 * K, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    bad = check(struct.unpack(f'<{K}Q', data))
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed()).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'answers not as the values say; the first', bad[0])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {K} answers of 8 bytes, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{K} answers: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as the values say'); sys.exit(bool(miss or bad))
