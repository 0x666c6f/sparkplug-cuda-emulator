# SPDX-License-Identifier: Apache-2.0
"""The records run.cu writes, from PTX ISA 9.5 alone: each lane gets the bytes at the warp's address, a signed
element sign-extended and the others zero-extended to the register."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forms  # noqa: E402
import generate as g  # noqa: E402

REGISTER = dict(h=2, r=4, l=8, f=4, d=8, q=16)


def source():
    z, m, out = 0x243f6a8885a308d3, (1 << 64) - 1, bytearray(g.INPUT)
    for i in range(g.INPUT):
        z ^= (z << 13) & m
        z ^= z >> 7
        z ^= (z << 17) & m
        out[i] = (z >> 24) & 0xff
    return bytes(out)


def records(shift=0):
    data = source()
    out = bytearray(b'\xa5' * (g.THREADS * g.COUNT * g.RECORD))
    for t in range(g.THREADS):
        for j, (op, n, ty, w) in enumerate(g.FORMS):
            at, size = g.offset(j, t // 32, shift), REGISTER[forms.kind(j, ty, w)]
            base = (t * g.COUNT + j) * g.RECORD
            for i in range(n):
                value = int.from_bytes(data[at + i * w:at + (i + 1) * w], 'little', signed=ty[0] == 's')
                out[base + 8 * i:base + 8 * i + size] = (value % (1 << 8 * size)).to_bytes(size, 'little')
    return bytes(out)
