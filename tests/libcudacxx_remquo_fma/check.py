# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: remquo_fma.cu's answers against the exact values and gb10.txt. remquo's value is the exact
remainder x - n*y with n the nearest whole number to x/y (ties to even), and its quotient has the sign of x/y and the low 3 bits of |n|
(CUDA gives at least those); fma is x*y+z rounded once. A NaN answer is the GB10's canonical NaN 0x7FFFFFFF. The last word is 1: on the
host every call has the C library's bits."""
import hashlib, math, pathlib, random, struct, sys
from fractions import Fraction
N, K = 8192, 4


def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]
def word(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def flt(u): return struct.unpack('<f', struct.pack('<I', u))[0]


def round32(v):
    """The float nearest to the Fraction v, ties to even; infinity above the largest."""
    if v == 0: return 0.0
    s = -1 if v < 0 else 1; a = abs(v); e = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** e > a: e -= 1
    while Fraction(2) ** (e + 1) <= a: e += 1
    e = max(e, -126); q = a / Fraction(2) ** (e - 23); n = math.floor(q); r = q - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n % 2): n += 1
    m = Fraction(n) * Fraction(2) ** (e - 23)
    return s * math.inf if m > Fraction(flt(0x7F7FFFFF)) else s * float(m)


def rows():
    r = random.Random('remquo_fma'); out = []; specials = [0.0, -0.0, math.inf, -math.inf, math.nan, flt(1), flt(0x80000001), flt(0x7F7FFFFF)]
    for i in range(N):
        k = i % 8
        if k == 0: x, y, z = (r.choice(specials) for _ in range(3))
        elif k == 1: x, y, z = r.uniform(-1e6, 1e6), r.uniform(-3, 3), r.uniform(-1, 1)
        elif k == 2: x, y, z = math.ldexp(r.uniform(1, 2), r.randint(-140, 127)) * r.choice([1, -1]), math.ldexp(r.uniform(1, 2), r.randint(-140, 127)), r.uniform(-1, 1)
        elif k == 3: a = r.uniform(1, 2); x, y, z = a, 1 / a, -1.0  # a sum that cancels
        else: x, y, z = r.uniform(-100, 100), r.uniform(-10, 10), r.uniform(-1000, 1000)
        out.append(tuple(f32(v) if not math.isnan(v) else math.nan for v in (x, y, z)))
    return out


def model(x, y, z):
    if math.isnan(x) or math.isnan(y) or math.isinf(x) or y == 0: rem, quo = None, None
    elif math.isinf(y): rem, quo = x, 0
    else:
        t = Fraction(x) / Fraction(y); n = math.floor(t); d = t - n
        if d > Fraction(1, 2) or (d == Fraction(1, 2) and n % 2): n += 1
        rem = float(Fraction(x) - n * Fraction(y)); rem = math.copysign(0.0, x) if rem == 0 else rem
        quo = n
    fm = None if math.isnan(x) or math.isnan(y) or math.isnan(z) or (math.isinf(x) or math.isinf(y)) and (x == 0 or y == 0) else \
         (x * y + z if any(map(math.isinf, (x, y, z))) else round32(Fraction(x) * Fraction(y) + Fraction(z)))
    if fm is not None and math.isnan(fm): fm = None
    return rem, quo, fm


def ok(x, y, z, w):
    rem, quo, fm = model(x, y, z)
    good = (w[0] == 0x7FFFFFFF) if rem is None else w[0] == word(rem)
    if quo is not None:
        q = w[1] - (1 << 32) if w[1] >> 31 else w[1]
        good &= abs(q) % 8 == abs(quo) % 8 and (quo == 0 or (q < 0) == (quo < 0) or abs(q) % 8 == 0)
    if fm is None: good &= w[2] == 0x7FFFFFFF
    else: good &= w[2] == word(fm) or (fm == 0 and (w[2] & 0x7FFFFFFF) == 0)
    return good and w[3] == 1


def packed(rs): return b''.join(struct.pack('<3f', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}I', data)); bad = [i for i, (x, w) in enumerate(zip(X, got)) if not ok(*x, w)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as the exact values say; the first', X[bad[0]], [hex(v) for v in got[bad[0]]], model(*X[bad[0]]))
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 8,192 answers of 4 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as the exact values say'); sys.exit(bool(miss or bad))
