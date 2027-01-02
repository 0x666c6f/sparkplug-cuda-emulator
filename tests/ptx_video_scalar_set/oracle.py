"""Exact rules for tests/ptx_video_scalar_set, written from PTX ISA 9.5 Section 9.7.17.6 (vset)."""
import array
import operator
import generate

CMP = {'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt, 'le': operator.le, 'gt': operator.gt, 'ge': operator.ge}


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, rule=None):
    """PTX ISA rule: a and b are read by their types and compared exactly; d is 1 or 0. A rule name gives a deliberately
    wrong variant."""
    _, ta, tb, cmp = op.split('.')
    x = word(a, ta == 's32' if rule != 'a-unsigned' else False)
    y = word(b, tb == 's32' if rule != 'b-unsigned' else False)
    if rule == 'b-by-a':
        y = word(b, ta == 's32')
    return int(CMP[cmp](x, y))


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, inputs[3 * i], inputs[3 * i + 1], rule) for i in range(len(inputs) // 3) for op in fs))
