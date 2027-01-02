"""Exact rules for tests/ptx_video_simd_accumulate, written from PTX ISA 9.5 Section 9.7.17.7 (SIMD video instructions)."""
import array
import generate


def lanes(v, width, signed):
    out = []
    for i in range(32 // width):
        x = (v >> (i * width)) & ((1 << width) - 1)
        out.append(x - (1 << width) if signed and x >> (width - 1) else x)
    return out


def lane(op, x, y, rule=None):
    if op == 'vadd':
        return x + y
    if op == 'vsub':
        return x - y
    if op == 'vavrg':
        s = x + y
        if rule == 'avrg-half-up':
            return (s + 1) >> 1
        return (s + 1) >> 1 if s >= 0 else -((1 - s) >> 1)
    if op == 'vabsdiff':
        return abs(x - y)
    return min(x, y) if op == 'vmin' else max(x, y)


def value(op, a, b, c, rule=None):
    """PTX ISA rule: each 16-bit (2) or 8-bit (4) lane of a and b is read by the type of its operand; the lane results
    are exact (vavrg halves the exact sum with a tie rounded away from zero, as a GB10 does); with .add, d is c plus the sum of the lane results, in 32 bits. A rule name gives a
    deliberately wrong variant."""
    p = op.split('.')
    name, width = p[0][:-1], 16 if p[0][-1] == '2' else 8
    x = lanes(a, width, p[2] == 's32' if rule != 'a-unsigned' else False)
    y = lanes(b, width, p[3] == 's32' if rule != 'b-unsigned' else False)
    t = [lane(name, u, v, rule) for u, v in zip(x, y)]
    if rule in ('lane-wrap-d', 'lane-wrap-u'):
        m = (1 << width) - 1
        s = rule == 'lane-wrap-d' and p[1] == 's32'
        t = [(v & m) - ((1 << width) if s and (v & m) >> (width - 1) else 0) for v in t]
    return (c + sum(t)) & 0xffffffff


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
