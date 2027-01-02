# SPDX-License-Identifier: Apache-2.0
"""The bytes run.cu writes, from PTX ISA 9.5 alone: a model apart from the translator and the engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forms  # noqa: E402
import generate as g  # noqa: E402

REGISTER = dict(h=2, r=4, l=8, f=4, d=8, q=16)


def source():
    z, out = 0x243f6a8885a308d3, bytearray(g.INPUT)
    mask = (1 << 64) - 1
    for i in range(g.INPUT):
        z ^= (z << 13) & mask
        z ^= z >> 7
        z ^= (z << 17) & mask
        out[i] = (z >> 24) & 0xff
    return bytes(out)


def extend(raw, signed, size):
    value = int.from_bytes(raw, 'little', signed=signed)
    return (value % (1 << 8 * size)).to_bytes(size, 'little')


def offset(j, t):
    _, family, data = g.FORMS[j]
    if family == 'ld':
        s = g.size(data)
        return ((t * 29 + j * 11) % 255) * 16 + (t % (16 // s)) * s
    if family == 'st':
        return g.STORE + (g.STORES.index(j) * 32 + t) * 16
    return g.ATOM + (g.ATOMICS.index(j) * 32 + t) * 8


def atom(name, signed, size, old, b, c):
    bits = 8 * size
    top = (1 << bits) - 1
    s = lambda x: x - (1 << bits) if signed and x >> (bits - 1) else x
    if name == 'add':
        return (old + b) & top
    if name == 'min':
        return b if s(b) < s(old) else old
    if name == 'max':
        return b if s(b) > s(old) else old
    if name == 'inc':
        return 0 if old >= b else old + 1
    if name == 'dec':
        return b if old == 0 or old > b else old - 1
    if name == 'and':
        return old & b
    if name == 'or':
        return old | b
    if name == 'xor':
        return old ^ b
    if name == 'exch':
        return b
    return c if old == b else old  # cas


def records(shift=0, data=None):
    data = data or source()
    init = [data[b * g.SMEM:(b + 1) * g.SMEM] for b in range(g.BLOCKS)]
    smem = [bytearray(x) for x in init]
    rec = bytearray(b'\xa5' * (g.BLOCKS * g.THREADS * g.COUNT * g.RECORD))
    for block in range(g.BLOCKS):
        cluster, rank = divmod(block, g.RANKS)
        for t in range(g.THREADS):
            for j, (op, family, form) in enumerate(g.FORMS):
                target = cluster * g.RANKS + (rank + j + shift) % g.RANKS
                at = offset(j, t)
                v = data[g.VALUES + ((block * g.COUNT + j) * 32 + t) * 32:][:32]
                out = ((block * g.THREADS + t) * g.COUNT + j) * g.RECORD
                k = forms.kind(j, family, form)
                size = REGISTER[k]
                if family == 'ld':
                    n, ty, w = form
                    for i in range(n):
                        raw = init[target][at + i * w:at + (i + 1) * w]
                        rec[out + 8 * i:out + 8 * i + size] = raw if w == size else extend(raw, ty[0] == 's', size)
                elif family == 'st':
                    n, ty, w = form
                    for i in range(n):
                        smem[target][at + i * w:at + (i + 1) * w] = v[8 * i:8 * i + size][:w]
                else:
                    name, ty = form
                    b = int.from_bytes(v[:size], 'little')
                    c = int.from_bytes(v[8:8 + size], 'little')
                    if name == 'cas' and t % 2 == 0:
                        first = cluster * g.RANKS + (rank + j) % g.RANKS
                        b = int.from_bytes(init[first][at:at + size], 'little')
                    old = int.from_bytes(smem[target][at:at + size], 'little')
                    smem[target][at:at + size] = atom(name, ty[0] == 's', size, old, b, c).to_bytes(size, 'little')
                    if family == 'atom':
                        rec[out:out + size] = old.to_bytes(size, 'little')
    return bytes(rec) + b''.join(smem)
