# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: exp2 and log10 of every __half and __nv_bfloat16 from half_exp2_log10.cu, against the values and
gb10.txt. Each finite answer is within 1 ulp of the exact value (CUDA's bound for hexp2 and hlog10); NaN for a NaN or a negative argument,
infinities and zeros where the function has them."""
import hashlib, math, pathlib, struct, sys
N = 65536


def half(w): return struct.unpack('<e', struct.pack('<H', w))[0]
def bf16(w): return struct.unpack('<f', struct.pack('<I', w << 16))[0]
def order(w): return w if w < 0x8000 else 0x8000 - w


def near(x, got, value, fn):
    """got is the exact value rounded to the format, or one of its two neighbours."""
    try: want = fn(x)
    except (ValueError, OverflowError): want = math.nan if math.isnan(x) or x < 0 else math.inf
    g = value(got)
    if math.isnan(want) or math.isnan(g): return math.isnan(want) and math.isnan(g)
    top = value(0x7BFF) if value is half else value(0x7F7F)  # the largest finite value
    if math.isinf(want) or abs(want) > top: return g == math.copysign(math.inf, want) or abs(g) == top
    if math.isinf(g): return abs(want) >= top * (1 - 2 ** -9)
    up = got + 1 if got < 0x8000 else got - 1 if got != 0x8000 else 0x0001
    dn = got - 1 if 0 < got < 0x8000 else got + 1 if got >= 0x8000 else 0x8001
    lo, hi = sorted((value(dn), value(up)))
    return lo <= want <= hi


def exp2(x): return 2.0 ** x
def log10(x): return -math.inf if x == 0 else math.log10(x)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(bytes(8)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 2 * 2 * N * 2, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1:] if g.exists() else None
    w = struct.unpack(f'<{4 * N}H', data); bad = []
    for t, (name, value) in enumerate((('half', half), ('bf16', bf16))):
        for i in range(N):
            x = value(i)
            for k, (fname, fn) in enumerate((('exp2', exp2), ('log10', log10))):
                if not near(x, w[(t * N + i) * 2 + k], value, fn): bad.append((name, fname, hex(i), hex(w[(t * N + i) * 2 + k])))
    digest = hashlib.sha256(data).hexdigest()
    if bad: print(len(bad), 'answers not within 1 ulp; the first', bad[0])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {4 * N:,} answers of 2 bytes\n{digest}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{4 * N} answers: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not within 1 ulp'); sys.exit(bool(miss or bad))
