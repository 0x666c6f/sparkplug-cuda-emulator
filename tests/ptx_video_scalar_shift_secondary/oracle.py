"""Exact rules for tests/ptx_video_scalar_shift_secondary, written from PTX ISA 9.5 Section 9.7.17 (vshl, vshr)."""
import array
import generate


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def clamp(r, d):
    lo, hi = (-(1 << 31), (1 << 31) - 1) if d == 's32' else (0, (1 << 32) - 1)
    return min(max(r, lo), hi)


def value(op, a, b, c, rule=None):
    """PTX ISA rule: a is read by its type; the u32 count is clamped to 32 (.clamp) or taken modulo 32 (.wrap); the shift
    is exact (vshr of a signed a is arithmetic); .sat clamps the shifted value to the destination type; c is read by the
    destination type; the secondary operation adds c or takes the smaller or the larger exactly; the low 32 bits are
    kept. A rule name gives a deliberately wrong variant."""
    p = op.split('.')
    name, d, ta = p[0], p[1], p[2]
    x = word(a, ta == 's32')
    n = min(b, 32) if p[4] == 'clamp' else b & 31
    if rule == 'shift-32-bit':
        r = word(((a << n) & 0xffffffff) if name == 'vshl' else (x >> n) & 0xffffffff, ta == 's32') if n < 32 else \
            (0 if name == 'vshl' or x >= 0 else -1)
    else:
        r = x << n if name == 'vshl' else x >> n
    sat = 'sat' in p
    if sat and rule != 'sat-after-op2':
        r = clamp(r, d)
    z = word(c, d == 's32' if rule != 'c-signed' else True)
    op2 = p[-1]
    r = r + z if op2 == 'add' else min(r, z) if op2 == 'min' else max(r, z)
    if sat and rule == 'sat-after-op2':
        r = clamp(r, d)
    return r & 0xffffffff


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
