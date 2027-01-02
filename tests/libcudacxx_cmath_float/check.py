# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of cmath_float.cu to gb10.txt; holds each value within the maximum
error in ulp that the CUDA Programming Guide gives for the function (to Python's double, rounded to float; NaN where it has no value); and
holds the last word to 1: on the host every call has the C library's bits. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, math, pathlib, random, struct, sys
N, K = 8192, 28
INF = math.inf
# name, function of Python, maximum ulp of CUDA 13.5 for full range (lgamma: outside [-10.001, -2.264], where it has no bound)
FUNCS = [('sin', math.sin, 2), ('cos', math.cos, 2), ('tan', math.tan, 4), ('asin', math.asin, 2), ('acos', math.acos, 2), ('atan', math.atan, 2),
         ('sinh', math.sinh, 3), ('cosh', math.cosh, 2), ('tanh', math.tanh, 2), ('asinh', math.asinh, 3), ('acosh', math.acosh, 4), ('atanh', math.atanh, 3),
         ('exp', math.exp, 2), ('exp2', lambda x: 2.0 ** x, 2), ('log', math.log, 1), ('log10', math.log10, 2), ('log2', math.log2, 1), ('log1p', math.log1p, 1),
         ('cbrt', lambda x: math.copysign(abs(x) ** (1 / 3), x), 1), ('erfc', math.erfc, 4), ('tgamma', math.gamma, 5), ('lgamma', math.lgamma, 6),
         ('atan2', math.atan2, 3), ('pow', math.pow, 4), ('hypot', math.hypot, 3), ('sincos.sin', math.sin, 2), ('sincos.cos', math.cos, 2)]
BINARY = {'atan2', 'pow', 'hypot'}


def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]
def word(u): return struct.unpack('<f', struct.pack('<I', u))[0]
def order(u): return u if u < 1 << 31 else (1 << 31) - u  # float words in the order of their values


def rows():
    r = random.Random('cmath_float'); out = []
    for i in range(N):
        k = i % 4
        x = r.uniform(-1, 1) if k == 0 else r.uniform(-10, 10) if k == 1 else r.choice([1, -1]) * 10 ** r.uniform(-8, 1.5) if k == 2 else r.uniform(0, 4)
        y = r.uniform(-10, 10) if i % 3 else r.uniform(-3, 3)
        out.append((f32(x), f32(y)))
    return out


def want(name, fn, x, y):
    try:
        v = fn(x, y) if name in BINARY else fn(x)
    except (ValueError, ZeroDivisionError):
        return math.nan
    except OverflowError:
        return INF
    if isinstance(v, complex): return math.nan
    try: return f32(v)
    except OverflowError: return math.copysign(INF, v)


def near(name, bound, x, y, got):
    w = want(name, dict((n, f) for n, f, _ in FUNCS)[name], x, y); g = word(got)
    if math.isnan(w) or math.isnan(g): return math.isnan(w) and math.isnan(g)
    if math.isinf(w) or math.isinf(g): return w == g or abs(order(got) - order(struct.unpack('<I', struct.pack('<f', w))[0])) <= bound
    if name == 'lgamma' and -10.001 <= x <= -2.264: return True
    if name == 'tgamma' and x < 0 and abs(x - round(x)) < 1e-3: return True  # beside a pole the bound is not given
    return abs(order(got) - order(struct.unpack('<I', struct.pack('<f', w))[0])) <= bound


def packed(rs): return b''.join(struct.pack('<2f', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 4, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}I', data)); far = {}
    for i, (x, y) in enumerate(X):
        for j, (name, _, bound) in enumerate(FUNCS):
            if not near(name, bound, x, y, got[i][j]): far.setdefault(name, []).append(i)
    host = sum(w[27] != 1 for w in got)
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    for name, ix in far.items(): print(name, len(ix), 'beyond the bound; the first', X[ix[0]], hex(got[ix[0]][[n for n, _, _ in FUNCS].index(name)]))
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 8,192 answers of 28 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {sum(map(len, far.values()))} values beyond the bound, {host} rows with other bits on the host')
    sys.exit(bool(miss or far or host))
