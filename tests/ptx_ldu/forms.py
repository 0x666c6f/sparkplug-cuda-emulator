# SPDX-License-Identifier: Apache-2.0
"""The 78 ldu spellings of this test (PTX ISA 9.5 Section 9.7.10.10), written out apart from the translator, in their
order, and the register kind and address shape of each."""

TYPES = (('b8', 1), ('u8', 1), ('s8', 1), ('b16', 2), ('u16', 2), ('s16', 2), ('b32', 4), ('u32', 4), ('s32', 4),
         ('f32', 4), ('b64', 8), ('u64', 8), ('s64', 8), ('f64', 8), ('b128', 16))


def forms():
    """[(op, lanes, type, width)]: ldu and ldu.global, scalars, .v2 and .v4 of at most 16 bytes."""
    return [(f'ldu{space}{vec}.{t}', n, t, w) for space in ('', '.global') for vec, n in (('', 1), ('.v2', 2), ('.v4', 4))
            for t, w in TYPES if n * w <= 16]


def kind(j, t, w):
    """The inline-asm register of form j: every width meets each register it may have."""
    if w == 16:
        return 'q'
    if t == 'f32':
        return 'fr'[j % 2]
    if t == 'f64':
        return 'dl'[j % 2]
    options = {1: 'hrl', 2: 'hrl', 4: 'rl', 8: 'l'}[w]
    return options[j % len(options)]


def displacement(j):
    """0 for [l]; otherwise [l+d], d a multiple of 16, negative for every other one."""
    return 0 if j % 3 == 0 else 16 * (j % 5 + 1) * (1 if j % 2 else -1)
