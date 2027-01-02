"""Independent bit rules for the GB10 capture of sign.cu: abs, neg, copysign and testp on FP32 and FP64."""
import struct

ROWS, COLS = 1 << 18, 16
M32, S32, M64, S64, Q64 = 0xffffffff, 1 << 31, (1 << 64) - 1, 1 << 63, 1 << 51


def inputs():
    """The generator of sign.cu, word for word."""
    seed = 0x5eed1e55
    def step():
        nonlocal seed
        seed ^= (seed << 13) & M32; seed ^= seed >> 17; seed ^= (seed << 5) & M32
        return seed
    rows = []
    for i in range(ROWS):
        hi, part, r = i >> 2, i & 3, step()
        p0 = hi << 16 | (0, 1, 0xffff, r & 0xffff)[part]
        p1 = step()
        low = (0, 1, M32, step())[part]
        p3 = hi << 16 | (0, 1, 0xffff, r >> 16)[part]
        rows.append((p0, p1, low | p3 << 32, step() | step() << 32))
    return rows


def kind32(x):
    e, m = x >> 23 & 255, x & 0x7fffff
    return 'nan' if e == 255 and m else 'inf' if e == 255 else 'zero' if not e and not m else 'sub' if not e else 'norm'


def kind64(y):
    e, m = y >> 52 & 2047, y & (Q64 * 2 - 1)
    return 'nan' if e == 2047 and m else 'inf' if e == 2047 else 'zero' if not e and not m else 'sub' if not e else 'norm'


def expected(x, s, y, z, rule=''):
    """One output row. rule names a deliberately wrong variant for the controls."""
    nan32, nan64 = kind32(x) == 'nan', kind64(y) == 'nan'
    flush = x & S32 if kind32(x) == 'sub' else x
    canon = 0x7fffffff
    if rule == 'ieee-sign':  # IEEE 754 sign-bit operations: no NaN treatment at all
        abs32, absf, neg32, negf = x & ~S32, flush & ~S32, x ^ S32, flush ^ S32
        abs64, neg64 = y & ~S64, y ^ S64
    else:
        abs32, absf = (canon, canon) if nan32 else (x & ~S32, flush & ~S32)
        neg32, negf = (canon, canon) if nan32 else (x ^ S32, flush ^ S32)
        # FP64 NaNs are quieted and keep their own sign, for abs and for neg.
        abs64, neg64 = (y | Q64, y | Q64) if nan64 else (y & ~S64, y ^ S64)
    copy32 = (x & ~S32) | (s & S32)
    copy64 = (y & ~S64) | (z & S64)
    if rule == 'copysign-canonical':
        copy32 = canon if nan32 else copy32
    out = [abs32, absf, neg32, negf, copy32, abs64 & M32, abs64 >> 32, neg64 & M32, neg64 >> 32, copy64 & M32, copy64 >> 32]
    mask = 0
    for base, k in ((0, kind32(x)), (8, kind64(y))):
        # testp.normal is true for zero too: neither NaN, infinity nor subnormal.
        normal = k in ('norm', 'zero') if rule != 'normal-excludes-zero' else k == 'norm'
        for bit, ok in enumerate((k not in ('nan', 'inf'), k == 'inf', k != 'nan', k == 'nan', normal, k == 'sub')):
            mask |= ok << (base + bit)
    return out + [mask, x, s, y & M32, y >> 32]


def compare(data, rule=''):
    if len(data) != ROWS * COLS * 4:
        raise ValueError('wrong output size')
    words = struct.unpack(f'<{ROWS * COLS}I', data)
    wrong = 0
    for i, (x, s, y, z) in enumerate(inputs()):
        exp = expected(x, s, y, z, rule)
        wrong += sum(a != b for a, b in zip(words[COLS * i:COLS * i + COLS], exp))
    return wrong


if __name__ == '__main__':
    import sys
    data = open(sys.argv[1], 'rb').read()
    print('nominal', compare(data))
    for rule in ('ieee-sign', 'copysign-canonical', 'normal-excludes-zero'):
        print(rule, compare(data, rule))
