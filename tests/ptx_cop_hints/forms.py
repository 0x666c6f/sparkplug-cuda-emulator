# SPDX-License-Identifier: Apache-2.0
"""Hinted global loads with a cache operator or .nc, and hinted global stores with a cache operator: every
candidate spelling, the ones ptxas 13.5 takes for sm_121a, the rule that predicts them, and the ones in scope.
ptxas itself is not needed here: DIGEST is the SHA-256 of its accepted list."""
import hashlib
import itertools
import re

SCALARS = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'b64', 'u64', 's64', 'f32', 'f64')
TYPES = ('b128',) + SCALARS + tuple(f'v{n}.{t}' for n in (2, 4) for t in SCALARS) + \
    tuple(f'v8.{t}' for t in ('b32', 'u32', 's32', 'f32'))  # v8 of a 16-bit type crashes ptxas 13.5
L1 = ('', '.L1::evict_normal', '.L1::evict_unchanged', '.L1::evict_first', '.L1::evict_last', '.L1::no_allocate')
L2 = ('', '.L2::evict_normal', '.L2::evict_first', '.L2::evict_last')
HINT = ('', '.L2::cache_hint')
SIZE = ('', '.L2::64B', '.L2::128B', '.L2::256B')
# SHA-256 of '\n'.join(sorted(accepted)) for ptxas 13.5 (V13.5.79), --gpu-name sm_121a, over candidates().
DIGEST = 'a4e91da565b4cbe806cccf7434630a80f8c646b9971ace4966989630ba56413c'
# The hint-free accesses that main lowers: every cache operator in 29 types, .nc in 37.
COP_FIELDS = ('b16', 'b32', 'f32', 'f64', 's16', 's32', 's64', 's8', 'u16', 'u32', 'u64', 'u8', 'v2.f32', 'v2.f64', 'v2.s16', 'v2.s32', 'v2.s64', 'v2.s8', 'v2.u16', 'v2.u32', 'v2.u64', 'v2.u8', 'v4.f32', 'v4.s16', 'v4.s32', 'v4.s8', 'v4.u16', 'v4.u32', 'v4.u8')
NC_FIELDS = ('b128', 'b16', 'b32', 'b64', 'b8', 'f32', 'f64', 's16', 's32', 's64', 's8', 'u16', 'u32', 'u64', 'u8', 'v2.b32', 'v2.b64', 'v2.b8', 'v2.f32', 'v2.f64', 'v2.s16', 'v2.s32', 'v2.s64', 'v2.s8', 'v2.u16', 'v2.u32', 'v2.u64', 'v2.u8', 'v4.b32', 'v4.b64', 'v4.f32', 'v4.s16', 'v4.s32', 'v4.s8', 'v4.u16', 'v4.u32', 'v4.u8')
SPELLING = re.compile(r'(ld|st)\.global((?:\.(?:ca|cg|cs|lu|cv|wb|wt))?)((?:\.nc)?)((?:\.L1::\w+)?)((?:\.L2::evict_\w+)?)'
                      r'((?:\.L2::cache_hint)?)((?:\.L2::\d+B)?)\.((?:v\d\.)?\w+)')


def candidates():
    for cop, nc, l1, l2, hint, size, field in itertools.product(('', '.ca', '.cg', '.cs', '.lu', '.cv'), ('', '.nc'), L1, L2,
                                                                HINT, SIZE, TYPES):
        yield f'ld.global{cop}{nc}{l1}{l2}{hint}{size}.{field}'
    for cop, l1, l2, hint, size, field in itertools.product(('', '.wb', '.cg', '.cs', '.wt'), L1, L2, HINT, SIZE, TYPES):
        yield f'st.global{cop}{l1}{l2}{hint}{size}.{field}'


def accepted(spelling):
    """ptxas's rule, equal to its answer on every candidate (DIGEST)."""
    op, cop, nc, l1, l2, hint, size, field = SPELLING.fullmatch(spelling).groups()
    if op == 'st' and size or cop and l1 or nc and cop in ('.lu', '.cv'):
        return False
    if field.startswith('v8.') and not re.fullmatch(r'v8\.[bsuf]32', field):
        return False
    return not l2 or bool(re.fullmatch(r'v4\.[bsuf]64|v8\.[bsuf]32', field))


def digest(names):
    return hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()


def base(spelling):
    op, cop, nc, *_, field = SPELLING.fullmatch(spelling).groups()
    return f'{op}.global{cop}{nc}.{field}'


def in_scope(spelling):
    """Accepted, with a cache operator or .nc, at least one hint, and a hint-free access that main lowers."""
    if not accepted(spelling):
        return False
    op, cop, nc, l1, l2, hint, size, field = SPELLING.fullmatch(spelling).groups()
    if not (cop or nc) or not (l1 or l2 or hint or size):
        return False
    return field in (NC_FIELDS if nc and not cop else COP_FIELDS if not nc else ())


def scope():
    return [c for c in candidates() if in_scope(c)]
