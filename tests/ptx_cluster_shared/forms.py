# SPDX-License-Identifier: Apache-2.0
"""The forms of ld, st, atom and red of .shared::cluster in this test, in their order, and how each is used.

The list is written out here, apart from the translator: plain ld and st of the 15 types as scalars, .v2 and .v4
(at most 16 bytes), then the integer atom and red forms of PTX ISA 9.5 Section 9.7.13.5 (PTX ISA 9.5 Sections 9.7.9.8
and 9.7.13.3 for ld and st)."""

TYPES = (('b8', 1), ('u8', 1), ('s8', 1), ('b16', 2), ('u16', 2), ('s16', 2), ('b32', 4), ('u32', 4), ('s32', 4),
         ('f32', 4), ('b64', 8), ('u64', 8), ('s64', 8), ('f64', 8), ('b128', 16))
ATOMS = (('add', ('u32', 's32', 'u64')), ('min', ('u32', 's32', 'u64', 's64')), ('max', ('u32', 's32', 'u64', 's64')),
         ('inc', ('u32',)), ('dec', ('u32',)), ('and', ('b32', 'b64')), ('or', ('b32', 'b64')),
         ('xor', ('b32', 'b64')), ('exch', ('b32', 'b64')), ('cas', ('b32', 'b64')))


def forms():
    """[(op, family, data)]: family 'ld', 'st', 'atom' or 'red'; for ld/st data is (lanes, type, width)."""
    out = []
    for head in ('ld', 'st'):
        for vec, n in (('', 1), ('.v2', 2), ('.v4', 4)):
            for t, w in TYPES:
                if n * w <= 16:
                    out.append((f'{head}.shared::cluster{vec}.{t}', head, (n, t, w)))
    for head in ('atom', 'red'):
        for op, types in ATOMS:
            if head == 'red' and op in ('exch', 'cas'):
                continue
            for t in types:
                out.append((f'{head}.shared::cluster.{op}.{t}', head, (op, t)))
    return out


def kind(j, family, data):
    """The inline-asm register kind of form j: every width meets each register it may have."""
    if family in ('atom', 'red'):
        return 'l' if data[1].endswith('64') else 'r'
    _, t, w = data
    if w == 16:
        return 'q'
    if t == 'f32':
        return 'fr'[j % 2]
    if t == 'f64':
        return 'dl'[j % 2]
    return {1: 'hrl', 2: 'hrl', 4: 'rl', 8: 'l'}[w][j % {1: 3, 2: 3, 4: 2, 8: 1}[w]]


def mode(j):
    """The address of form j: 0 [r], 1 [r+d], 2 [l], 3 [l+d]; d a multiple of 16, negative for odd j."""
    return j % 4


def displacement(j):
    return 16 * (j % 5 + 1) * (1 if j % 2 == 0 else -1)
