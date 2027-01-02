"""Exact rules for tests/ptx_video_scalar_shift, written from PTX ISA 9.5 Section 9.7.17 (vshl, vshr)."""
import array
import generate


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, rule=None):
    """PTX ISA rule: a is read by its type; the u32 count is clamped to 32 (.clamp) or taken modulo 32 (.wrap); the shift
    is exact (vshr of a signed a is arithmetic); .sat clamps the shifted value to the destination type; otherwise the
    low 32 bits are kept. A rule name gives a deliberately wrong variant."""
    p = op.split('.')
    x = word(a, p[2] == 's32' if rule != 'a-unsigned' else False)
    mode = p[4] if rule != 'mode-swapped' else ('wrap' if p[4] == 'clamp' else 'clamp')
    n = min(b, 32) if mode == 'clamp' else b & 31
    r = x << n if p[0] == 'vshl' else x >> n
    if p[-1] == 'sat' and rule != 'no-sat':
        lo, hi = (-(1 << 31), (1 << 31) - 1) if p[1] == 's32' else (0, (1 << 32) - 1)
        r = min(max(r, lo), hi)
    return r & 0xffffffff


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, inputs[3 * i], inputs[3 * i + 1], rule) for i in range(len(inputs) // 3) for op in fs))
