"""Exact rules for tests/ptx_video_scalar_set_secondary, written from PTX ISA 9.5 Section 9.7.17.6 (vset)."""
import array
import operator
import generate

CMP = {'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt, 'le': operator.le, 'gt': operator.gt, 'ge': operator.ge}


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, c, rule=None):
    """PTX ISA rule, with the signedness the ISA leaves open taken from the GB10 words: a and b are read by their types
    and compared exactly; the result is 1 or 0; c is read by the type of a; the secondary operation adds c or takes the
    smaller or the larger of the result and c exactly; the low 32 bits are kept. A rule name gives a deliberately wrong
    variant."""
    _, ta, tb, cmp, op2 = op.split('.')
    x = word(a, ta == 's32' if rule != 'a-unsigned' else False)
    y = word(b, tb == 's32' if rule != 'b-unsigned' else False)
    t = int(CMP[cmp](x, y))
    z = word(c, {'c-signed': True, 'c-unsigned': False, 'c-by-b': tb == 's32'}.get(rule, ta == 's32'))
    r = t + z if op2 == 'add' else min(t, z) if op2 == 'min' else max(t, z)
    return r & 0xffffffff


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
