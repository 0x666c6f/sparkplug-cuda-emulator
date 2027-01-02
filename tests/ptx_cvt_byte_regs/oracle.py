"""Exact integer rule for tests/ptx_cvt_byte_regs, written from PTX ISA 9.5 Section 9.7.9 and checked against the GB10 words."""
import array
import generate

WIDTH = generate.WIDTH


def convert(op, dreg, sreg, x, rule=None):
    """The source is the low bits of its register, cut to the source type; the destination is extended
    to its register by the signedness of the destination type. A rule name gives a deliberately wrong variant."""
    parts = op.split('.')
    sat, d, s = 'sat' in parts, parts[-2], parts[-1]
    sw, dw = int(s[1:]), int(d[1:])
    v = x & ((1 << WIDTH[sreg]) - 1)
    if rule != 'high-bits-kept':
        v &= (1 << sw) - 1
        if s[0] == 's' and v >> (sw - 1):
            v -= 1 << sw
    if sat:
        lo, hi = generate.lo_hi(d)
        v = min(max(v, lo), hi)
    v &= (1 << dw) - 1
    if d[0] == 's' and v >> (dw - 1) and rule != 'zero-extended':
        v -= 1 << dw
    return v & ((1 << WIDTH[dreg]) - 1)


def expected(inputs, rule=None):
    cases = list(generate.cases())
    return array.array('Q', (convert(op, d, s, x, rule) for x in inputs for op, d, s in cases))
