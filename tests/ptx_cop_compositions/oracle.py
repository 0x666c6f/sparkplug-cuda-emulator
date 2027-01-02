# SPDX-License-Identifier: Apache-2.0
"""An independent model of comp.bin, from the PTX ISA: a guarded instruction runs only when its guard holds, an
address is the register plus the signed displacement, a narrow element is sign-extended (.s) or zero-extended (.b, .u)
into a wider register, a store writes the element's low bytes, and a float register holds an element's bits."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forms  # noqa: E402
import generate  # noqa: E402

F32 = (0x7f800001, 0x7fbfffff, 0xffc00001, 0x7fc00000, 0x7f800000, 0xff800000, 0x80000000, 0x00000001, 0x807fffff,
       0x3f800000)
F64 = (0x7ff0000000000001, 0x7ff7ffffffffffff, 0xfff8000000000123, 0x7ff0000000000000, 0x8000000000000000,
       0x0000000000000001, 0x800fffffffffffff, 0xbff0000000000000)


def data():
    z, mask, out = 0x243f6a8885a308d3, (1 << 64) - 1, bytearray()
    for _ in range(8192):
        z ^= (z << 13) & mask
        z ^= z >> 7
        z ^= (z << 17) & mask
        out.append((z >> 24) & 0xff)
    for w in range((8192 - generate.FLOATS) // 8):
        v = F64[(w // 2) % 8] if w % 2 else F32[(w // 2) % 10] | F32[(w // 2 + 3) % 10] << 32
        out[generate.FLOATS + 8 * w:generate.FLOATS + 8 * w + 8] = struct.pack('<Q', v)
    return bytes(out)


def widen(element, t, size):
    bits = 8 * len(element)
    v = int.from_bytes(element, 'little')
    if t == 's' and v >> (bits - 1):
        v -= 1 << bits
    return (v % (1 << (8 * size))).to_bytes(size, 'little')


def records(spellings, mutant=False):
    src = data()
    out = bytearray([0xa5] * (generate.RECORD * len(spellings)))
    jl, js = generate.mutants(spellings)
    for j, op in enumerate(spellings):
        n, t, w = forms.shape(op)
        L = generate.layout(j, op)
        e = w // 8
        rec = generate.RECORD * j

        def slot(s, kind, where):
            size = forms.SIZE[kind]
            at = rec + generate.SLOT * s
            if op.startswith('ld.'):
                sentinel = L['sentinel'] + 4 * s
                for i in range(n):
                    if where is None:
                        value = src[sentinel + size * i:sentinel + size * (i + 1)]
                    else:
                        value = widen(src[where + e * i:where + e * (i + 1)], t, size)
                    out[at + size * i:at + size * (i + 1)] = value
            elif where is not None:
                values = (L['a4'] if s == 4 else L['a0']) + 4 * s
                for i in range(n):
                    out[at + e * i:at + e * (i + 1)] = src[values + size * i:values + size * i + e]

        k = forms.natural(op)
        shift = n * e if mutant and j == jl else 0
        slot(0, k, L['a0'] + shift)
        slot(1, k, L['a1'] if mutant and j == js else None)
        slot(2, k, L['a2'])
        slot(3, k, None)
        if forms.float_kind(op):
            slot(4, forms.float_kind(op), L['a4'])
    return bytes(out)
