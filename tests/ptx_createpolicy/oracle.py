# SPDX-License-Identifier: Apache-2.0
"""An independent model of the createpolicy words of a GB10, and the inputs of policy.cu.

It shares no code with the emulator: the FP32 product is rounded with exact rationals, and the block
arithmetic is Python integers. The step tables are measured data (README.md).
"""
from fractions import Fraction
import struct

M64 = (1 << 64) - 1
PRIMARY = {'evict_unchanged': 0, 'evict_first': 1, 'evict_last': 2, 'evict_normal': 3}
FORMS = [(p, s) for p in ('evict_last', 'evict_normal', 'evict_first', 'evict_unchanged')
         for s in ('', 'evict_first', 'evict_unchanged')]
# The first total of each block-size class: at run time (GB10, all 2^32 totals) and when ptxas folds a known total.
# Between the two the word depends on the compilation (compiled.tsv), and the emulator stops.
RUN = (0x80001, 0x100002, 0x200003, 0x400006, 0x80000b, 0x1000016, 0x200002b, 0x4000055, 0x80000a9,
       0x10000151, 0x200002a1, 0x40000541, 0x80000a81)
FOLD = (0x80001, 0x100001, 0x200002, 0x400003, 0x800006, 0x100000b, 0x2000016, 0x400002c, 0x8000058,
        0x100000b0, 0x20000160, 0x400002c0, 0x80000580)


def f32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def f32_bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def round_f32(q):
    """Round a nonnegative rational to nearest-even FP32. None past the largest finite value."""
    if q == 0:
        return Fraction(0)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    while Fraction(2) ** e > q:
        e -= 1
    while Fraction(2) ** (e + 1) <= q:
        e += 1
    ulp = Fraction(2) ** (max(e, -126) - 23)
    n = q / ulp
    whole = n.numerator // n.denominator
    rest = n - whole
    whole += rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2)
    v = whole * ulp
    return None if v >= Fraction(2) ** 128 else v


K = Fraction(f32(f32_bits(15.99)))


def fraction_count(bits):
    """Integer part of the rounded product with 15.99: NaN and negatives give 0, saturating at 32 bits."""
    if (bits >> 23) & 0xff == 0xff:
        return 0xffffffff if bits == 0x7f800000 else 0
    if bits >> 31:
        return 0
    p = round_f32(Fraction(f32(bits)) * K)
    if p is None:
        return 0xffffffff
    return min(p.numerator // p.denominator, 0xffffffff)


def top(mode, form):
    p, s = FORMS[form]
    return mode | PRIMARY[p] << 5 | (s == 'evict_first') << 4


def fractional(form, bits):
    return (top(0x100, form) | fraction_count(bits) & 15) << 52


def size_class(steps, total):
    return sum(total >= t for t in steps)


def range_word(form, address, primary, total, steps=RUN):
    if total == 0:
        return 0x18 << 56
    c = size_class(steps, total)
    shift = 12 + c
    start = address >> shift
    end = ((address + ((primary + (1 << shift) - 1) & 0xffffffff)) & M64) >> shift
    count = min((end - start) & M64, 127)
    return (top(0x180, form) | c) << 52 | (start & 0x7f) << 44 | count << 37


def mix(z):
    z = (z + 0x9e3779b97f4a7c15) & M64
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & M64
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & M64
    return z ^ (z >> 31)


SPECIAL = (0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x3f800000, 0x3f800001, 0x3f7fffff, 0x40000000,
           0x41800000, 0x4f800000, 0x4f7fffff, 0x4f8000ff, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000,
           0x7f800001, 0xffffffff, 0xbf800000, 0xbe000000, 0x3d800000)


def folded_differently(t):
    return size_class(RUN, t) != size_class(FOLD, t)


def pick(i):
    """The inputs of row i, as pick() in policy.cu."""
    a = mix(i)
    b = mix(a)
    c = mix(b)
    fraction, primary, total, address = a & 0xffffffff, b & 0xffffffff, b >> 32, c
    if i % 4 == 1:
        n = 1 + (i // 4) % 15
        centre = f32_bits(float(round_f32(Fraction(n) / K)))
        fraction = (centre + ((a >> 40 & 15) - 8)) & 0xffffffff
    elif i % 4 == 2:
        fraction = SPECIAL[(i // 4) % len(SPECIAL)]
    elif i % 4 == 3:
        fraction = a >> 41
    shift = c >> 58
    if i % 3 == 0:
        p = 11 + b % 21
        total = ((1 << p) + ((b >> 20 & 0xfff) - 0x800)) & 0xffffffff
    elif i % 3 == 1:
        total >>= b >> 59
    if i % 5 == 0:
        primary = total
    if i % 5 == 1:
        primary = ((((b >> 40) & 127) << (12 + (a >> 60))) + ((a >> 32 & 3) - 1)) & 0xffffffff
    if i % 5 == 2:
        primary >>= a >> 59
    if i % 7 == 0:
        address >>= shift
    if i % 7 == 1:
        address &= ~0xfff & M64
    if i % 7 == 2:
        address = (M64 - (address >> 40)) & M64
    if i % 11 == 0:
        total = 0
    while folded_differently(total):
        total = (total + 4096) & 0xffffffff
    return fraction, primary, total, address


DATA = [mix(1000 + i) & 0xffffffff for i in range(64)]


def row(i):
    fraction, primary, total, address = pick(i)
    words = [fractional(k, fraction) for k in range(12)]
    words += [range_word(k, address, primary, total) for k in range(12)] * 2
    s = 0
    for j in range(36):
        s = (s * 31 + DATA[(i + j) % 64]) & 0xffffffff
    return words + [address, s]


LITERAL_TOTALS = [0, 1, 4096] + [t for f, r in zip(FOLD, RUN) for t in (f - 1, r, r + 1)] + [0xffffffff]
assert not any(folded_differently(t) for t in LITERAL_TOTALS)
ADDRESSES = (0, 0x7f1234567000, 0xfedc89abcdef, M64)


def literals(address):
    """The literal panel of policy.cu for one address: evict_last with evict_first."""
    form = FORMS.index(('evict_last', 'evict_first'))
    head = [fractional(FORMS.index(('evict_normal', 'evict_first')), 0x3f800000),
            fractional(FORMS.index(('evict_last', '')), f32_bits(0.5)),
            fractional(FORMS.index(('evict_first', '')), 0x3d800000),
            fractional(FORMS.index(('evict_unchanged', 'evict_first')), f32_bits(0.06251))]
    return head + [range_word(form, address, min(t, 1), t) for t in LITERAL_TOTALS]
