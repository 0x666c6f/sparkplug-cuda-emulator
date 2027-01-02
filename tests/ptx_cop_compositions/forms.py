# SPDX-License-Identifier: Apache-2.0
"""The 564 global cache-operator spellings and how each composes, from the PTX ISA grammar (independent of the
translator's tables).

ld.global.{ca,cg,cs,lu,cv}, ld.global.{ca,cg,cs}.nc and st.global.{wb,cg,cs,wt}, each with the 47 types that ptxas
13.5 takes for sm_121a: scalars of 8 to 64 bits and b128, v2 and v4 of 8- to 64-bit types up to 32 bytes, and v8 of
32-bit types."""
import re

LOAD_HEADS = ('ld.global.ca', 'ld.global.cg', 'ld.global.cs', 'ld.global.lu', 'ld.global.cv',
              'ld.global.ca.nc', 'ld.global.cg.nc', 'ld.global.cs.nc')
STORE_HEADS = ('st.global.wb', 'st.global.cg', 'st.global.cs', 'st.global.wt')
SCALARS = tuple(f'{k}{w}' for w in (8, 16, 32, 64) for k in 'bsuf' if not (k == 'f' and w < 32))
TYPES = SCALARS + ('b128',) + tuple(f'v{n}.{t}' for n in (2, 4) for t in SCALARS if n * int(t[1:]) <= 256) + \
    tuple(f'v8.{k}32' for k in 'bsuf')
# Register kinds of the inline asm constraints, their C types and sizes.
CTYPE = {'h': 'uint16_t', 'r': 'uint32_t', 'l': 'uint64_t', 'f': 'float', 'd': 'double', 'q': 'unsigned __int128'}
SIZE = {'h': 2, 'r': 4, 'l': 8, 'f': 4, 'd': 8, 'q': 16}


def spellings():
    return sorted(f'{h}.{t}' for h in LOAD_HEADS + STORE_HEADS for t in TYPES)


def shape(op):
    """(lanes, type letter, element bits)"""
    m = re.search(r'(?:\.v(\d))?\.([bsuf])(\d+)$', op)
    return int(m[1] or 1), m[2], int(m[3])


def natural(op):
    """The register kind a kernel would use: a 16-bit register for 8-bit elements."""
    _, t, w = shape(op)
    return {('f', 32): 'f', ('f', 64): 'd'}.get((t, w), {8: 'h', 16: 'h', 32: 'r', 64: 'l', 128: 'q'}[w])


def float_kind(op):
    """The float register that holds a 32- or 64-bit bit or integer element's bits, or None."""
    _, t, w = shape(op)
    return {32: 'f', 64: 'd'}[w] if t != 'f' and w in (32, 64) else None


def other_kinds(op):
    """Register kinds that stay refused by name: float registers wider than the element (ptxas 13.5 takes them; no
    capture here defines what they hold) and the kinds ptxas refuses."""
    return {8: 'fd', 16: 'fd', 32: 'dh', 64: 'frh', 128: 'fdl'}[shape(op)[2]]
