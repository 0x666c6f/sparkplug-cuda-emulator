"""Exact rules for tests/ptx_video_simd_set, written from PTX ISA 9.5 Section 9.7.17.7 (vset2, vset4)."""
import array
import operator
import generate

CMP = {'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt, 'le': operator.le, 'gt': operator.gt, 'ge': operator.ge}


def lanes(v, width, signed):
    out = []
    for i in range(32 // width):
        x = (v >> (i * width)) & ((1 << width) - 1)
        out.append(x - (1 << width) if signed and x >> (width - 1) else x)
    return out


def value(op, a, b, c, rule=None):
    """PTX ISA rule: each 16-bit (vset2) or 8-bit (vset4) lane of a and b is read by the type of its operand and compared
    exactly, giving 1 or 0. Without .add, each result goes into its lane of d (the default mask selects every lane).
    With .add, d is c plus the sum of the lane results, in 32 bits. A rule name gives a deliberately wrong variant."""
    p = op.split('.')
    width = 16 if p[0] == 'vset2' else 8
    wa = width if rule != 'word-compare' else 32
    x = lanes(a, wa, p[1] == 's32' if rule != 'a-unsigned' else False)
    y = lanes(b, wa, p[2] == 's32' if rule != 'b-unsigned' else False)
    t = [int(CMP[p[3]](u, v)) for u, v in zip(x, y)]
    if rule == 'word-compare':
        t = t * (32 // width)
    if p[-1] == 'add':
        return (c + sum(t)) & 0xffffffff
    return sum(v << (i * width) for i, v in enumerate(t))


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
