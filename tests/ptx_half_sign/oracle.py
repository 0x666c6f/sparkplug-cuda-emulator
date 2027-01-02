"""Bit rules for abs and neg on FP16 and BF16: a NaN becomes 0x7fff; .ftz first makes a subnormal a zero of its sign."""
import array

ROWS, COLS = 65536, 12
FORMS = [('abs', False, False), ('abs', False, True), ('neg', False, False), ('neg', False, True), ('abs', True, False), ('neg', True, False)]


def lane(x, op, bfloat, ftz, rule=''):
    top, frac = (0x7f80, 0x7f) if bfloat else (0x7c00, 0x3ff)
    if (x & 0x7fff) > top:
        if rule == 'ieee-sign':
            return x & 0x7fff if op == 'abs' else x ^ 0x8000
        return 0x7fff
    if ftz and not x & top and x & frac and rule != 'no-flush':
        x &= 0x8000
    return x & 0x7fff if op == 'abs' else x ^ 0x8000


def expected(rule=''):
    out = array.array('I', bytes(4 * ROWS * COLS))
    for i in range(ROWS):
        hi = (40503 * i + 12345) & 0xffff
        for j, (op, bf, ftz) in enumerate(FORMS):
            out[COLS * i + j] = lane(i, op, bf, ftz, rule)
            out[COLS * i + 6 + j] = lane(i, op, bf, ftz, rule) | lane(hi, op, bf, ftz, rule) << 16
    return out


if __name__ == '__main__':
    import sys
    got = array.array('I'); got.frombytes(open(sys.argv[1], 'rb').read())
    for rule in ('', 'ieee-sign', 'no-flush'):
        print(rule or 'nominal', sum(a != b for a, b in zip(got, expected(rule))))
