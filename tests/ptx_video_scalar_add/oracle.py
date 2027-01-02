"""Exact rules for tests/ptx_video_scalar_add, written from PTX ISA 9.5 Section 9.7.17 and checked against the GB10 words."""
import array
import generate


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, c, rule=None):
    """a and b read as 32-bit words by their type; added, subtracted or their absolute difference taken exactly;
    .sat clamps to the destination type and without it the low 32 bits are kept."""
    parts = op.split('.')
    signed = parts[1] == 's32'
    x, y = word(a, signed), word(b, signed if rule != 'b-unsigned' else False)
    r = x + y if parts[0] == 'vadd' else x - y
    if parts[0] == 'vabsdiff' and rule != 'no-abs':
        r = abs(r)
    if 'sat' in parts and rule != 'no-clamp':
        lo, hi = (-(1 << 31), (1 << 31) - 1) if signed else (0, (1 << 32) - 1)
        r = min(max(r, lo), hi)
    return r & 0xffffffff


def expected(inputs, rule=None):
    fs = list(generate.forms())
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
