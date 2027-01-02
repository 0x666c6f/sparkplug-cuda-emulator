"""Exact rules for tests/ptx_sad_pack, written from PTX ISA 9.5 (sad, cvt.pack) and checked against the GB10 words."""
import array
import generate

W = {'h': 16, 'r': 32, 'l': 64}


def signed(v, w):
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def value(op, d, s, x, rule=None):
    x = [v & ((1 << W[k]) - 1) for v, k in zip(x, s)]
    if op.startswith('sad.'):
        w = W[d]
        a, b = (signed(v, w) for v in x[:2]) if op[4] == 's' and rule != 'unsigned-difference' else x[:2]
        return (abs(a - b) + x[2]) & ((1 << w) - 1)
    t = op.split('.')[3]
    w = int(t[1:])
    lo, hi = (-(1 << w - 1), (1 << w - 1) - 1) if t[0] == 's' else (0, (1 << w) - 1)
    a, b = (min(max(signed(v, 32), lo), hi) & ((1 << w) - 1) for v in x[:2])
    if rule == 'swapped':
        a, b = b, a
    packed = a << w | b
    if len(s) == 3 and rule != 'c-ignored':
        packed |= x[2] << 2 * w
    return packed & 0xffffffff


def expected(inputs, rule=None):
    fs = list(generate.forms())
    rows = len(inputs) // 3
    return array.array('Q', (value(op, d, s, inputs[3 * i:3 * i + 3], rule) for i in range(rows) for op, d, s in fs))
