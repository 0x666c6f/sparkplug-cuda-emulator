# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: the answers of small_float_cmath.cu for every pattern of __half, __nv_bfloat16, __nv_fp8_e4m3,
__nv_fp8_e5m2 and __nv_fp8_e8m0, against the formats themselves and against gb10.txt."""
import hashlib, pathlib, struct, sys
FP_NAN, FP_INFINITE, FP_ZERO, FP_SUBNORMAL, FP_NORMAL = 0, 1, 2, 3, 4  # the values of <cmath> that libcu++ takes
# name, bits, exponent bits, has infinities, NaN patterns: 'ieee' (all ones exponent, nonzero mantissa) or 'fn' (only S.1111.111)
TYPES = [('half', 16, 5, True, 'ieee'), ('bf16', 16, 8, True, 'ieee'), ('e4m3', 8, 4, False, 'fn'), ('e5m2', 8, 5, True, 'ieee'), ('e8m0', 8, 8, False, 'e8m0')]
N = sum(1 << t[1] for t in TYPES)


def model(bits, ebits, inf, nan, c):
    if nan == 'e8m0':  # 2 to the power c - 127: no sign, no zero, no infinity, 0xFF alone is NaN; fabs and copysign give it back
        kind = FP_NAN if c == 0xFF else FP_NORMAL
        return c | (int(c == 0xFF) | int(c != 0xFF) << 2 | int(c != 0xFF) << 3 | kind << 5) << 16 | c << 25 | c << 41
    m_bits = bits - 1 - ebits; sign = 1 << (bits - 1); e = (c >> m_bits) & ((1 << ebits) - 1); m = c & ((1 << m_bits) - 1); top = (1 << ebits) - 1
    is_nan = (e == top and m != 0) if nan == 'ieee' else (e == top and m == (1 << m_bits) - 1)
    is_inf = inf and e == top and m == 0
    kind = FP_NAN if is_nan else FP_INFINITE if is_inf else FP_ZERO if e == 0 and m == 0 else FP_SUBNORMAL if e == 0 else FP_NORMAL
    flags = int(is_nan) | int(is_inf) << 1 | int(not is_nan and not is_inf) << 2 | int(kind == FP_NORMAL) << 3 | int(bool(c & sign)) << 4 | kind << 5
    absolute = 0x7FFF if is_nan and bits == 16 else c & ~sign  # fabs of a 16-bit NaN is the canonical NaN on a GB10 (abs.f16, abs.bf16)
    return c | flags << 16 | absolute << 25 | (c | sign) << 41


def want():
    return [model(b, e, i, n, c) for _, b, e, i, n in TYPES for c in range(1 << b)]


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(bytes(8)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 8 * N, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1:] if g.exists() else None
    got = struct.unpack(f'<{N}Q', data); bad = [i for i, (a, b) in enumerate(zip(got, want())) if a != b]
    if bad:
        at = bad[0]; t = 0
        while at >= 1 << TYPES[t][1]: at -= 1 << TYPES[t][1]; t += 1
        print(len(bad), 'patterns not as the formats say; the first', TYPES[t][0], hex(at), hex(got[bad[0]]), hex(want()[bad[0]]))
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {N:,} answers of 8 bytes\n{digest}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} patterns: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as the formats say'); sys.exit(bool(miss or bad))
