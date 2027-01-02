"""Exact lane rules for tests/ptx_video_simd_minmax_sat, written from PTX ISA 9.5 Section 9.7.17 and checked against the GB10 words."""
import array
import generate


def lane(v, i, w, signed):
    x = v >> (i * w) & ((1 << w) - 1)
    return x - (1 << w) if signed and x >> (w - 1) else x


def value(op, a, b, c, rule=None):
    """Each lane: a and b read by their type; vmin and vmax the smaller and larger; vavrg half the exact sum with a
    tie rounded away from zero (so (a + b + 1) >> 1 for unsigned lanes); cut to the lane. Every lane of d is written,
    so c does not change d. .sat changes nothing: every result already fits the lane."""
    parts = op.split('.')
    w = 16 if parts[0][-1] == '2' else 8
    signed = parts[1] == 's32' and rule != 'unsigned'
    d = 0
    for i in range(32 // w):
        x, y = lane(a, i, w, signed), lane(b, i, w, signed)
        if parts[0].startswith('vmin'):
            r = min(x, y)
        elif parts[0].startswith('vmax'):
            r = max(x, y)
        else:
            s = x + y
            if rule == 'truncated-average':
                r = s >> 1
            elif rule == 'half-up':
                r = (s + 1) >> 1
            else:
                r = (abs(s) + 1) >> 1
                r = -r if s < 0 else r
        d |= (r & ((1 << w) - 1)) << (i * w)
    return d


def expected(inputs, rule=None):
    fs = list(generate.forms())
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
