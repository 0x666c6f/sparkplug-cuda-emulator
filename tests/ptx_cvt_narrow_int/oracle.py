"""Exact rule for cvt from 8- and 16-bit integers: take the low 8 or 16 bits of the register, extend by the source sign, convert exactly."""
import array
import struct
import generate


def value(word, src):
    bits = int(src[1:])
    v = word & ((1 << bits) - 1)
    return v - (1 << bits) if src[0] == 's' and v >> (bits - 1) else v


def encode(v, dest):
    fmt, size = {'f16': ('<e', 2), 'f32': ('<f', 4), 'f64': ('<d', 8)}[dest]
    return int.from_bytes(struct.pack(fmt, float(v)), 'little')  # every such integer is exact in the destination


def expected(rule=''):
    fs = list(generate.forms())
    out = array.array('Q', bytes(8 * 65536 * len(fs)))
    for j, (op, _) in enumerate(fs):
        dest, src = op.split('.')[-2:]
        if rule == 'signed-as-unsigned':
            src = 'u' + src[1:]
        if rule == 'high-bits-kept' and src.endswith('8') and dest != 'f16':
            src = src[0] + '16'
        for w in range(65536):
            out[w * len(fs) + j] = encode(value(w, src), dest)
    return out


if __name__ == '__main__':
    import sys
    got = array.array('Q'); got.frombytes(open(sys.argv[1], 'rb').read())
    for rule in ('', 'signed-as-unsigned', 'high-bits-kept'):
        print(rule or 'nominal', sum(a != b for a, b in zip(got, expected(rule))))
