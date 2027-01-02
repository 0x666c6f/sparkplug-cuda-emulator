"""Exact rules for tests/ptx_video_scalar_mixed, written from PTX ISA 9.5 Section 9.7.17 (scalar video instructions)."""
import array
import generate


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, c=0, rule=None):
    """PTX ISA rule: a and b are read as 32-bit words by their types and combined exactly (vabsdiff: the absolute
    difference; vmin and vmax: the smaller and the larger); .sat clamps that result to the destination type; otherwise
    the low 32 bits are kept. A rule name gives a deliberately wrong variant."""
    p = op.split('.')
    x = word(a, p[2] == 's32' if rule != 'a-unsigned' else False)
    y = word(b, p[3] == 's32' if rule != 'b-unsigned' else False)
    r = {'vadd': x + y, 'vsub': x - y, 'vabsdiff': abs(x - y), 'vmin': min(x, y), 'vmax': max(x, y)}[p[0]]
    if p[-1] == 'sat' and rule != 'no-sat':
        dsigned = (p[1] == 's32') != (rule == 'sat-other-sign')
        lo, hi = (-(1 << 31), (1 << 31) - 1) if dsigned else (0, (1 << 32) - 1)
        r = min(max(r, lo), hi)
    return r & 0xffffffff


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 2], rule=rule) for i in range(len(inputs) // 3) for op in fs))
