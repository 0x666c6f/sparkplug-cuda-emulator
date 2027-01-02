# SPDX-License-Identifier: Apache-2.0
"""Global loads with a cache operator or .nc and global stores with a cache operator, without hints: every candidate
spelling, the ones ptxas 13.5 takes for sm_121a and the rule that predicts them. ptxas itself is not needed here:
DIGEST is the SHA-256 of its accepted list. In scope: every accepted spelling except 10 types of plain ld.global.nc."""
import hashlib

SCALARS = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'b64', 'u64', 's64', 'f32', 'f64')
TYPES = ('b128',) + SCALARS + tuple(f'v{n}.{t}' for n in (2, 4) for t in SCALARS) + \
    tuple(f'v8.{t}' for t in ('b32', 'u32', 's32', 'f32'))  # v8 of a 16-bit type crashes ptxas 13.5
HEADS = tuple(f'ld.global{c}{n}' for c in ('', '.ca', '.cg', '.cs', '.lu', '.cv') for n in ('', '.nc') if c or n) + \
    tuple(f'st.global{c}' for c in ('.wb', '.cg', '.cs', '.wt'))
# SHA-256 of '\n'.join(sorted(accepted)) for ptxas 13.5 (V13.5.79), --gpu-name sm_121a, over candidates().
DIGEST = 'e5aa3776a9ec3b3bc9058dff5b141024f8bc316221a39631831a0a1e8f539d87'


def candidates():
    for head in HEADS:
        for field in TYPES:
            yield f'{head}.{field}'


def accepted(spelling):
    """ptxas's rule, equal to its answer on every candidate (DIGEST): .lu and .cv take no .nc."""
    return not spelling.startswith(('ld.global.lu.nc.', 'ld.global.cv.nc.'))


def digest(names):
    return hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()


# Plain ld.global.nc in these types stays refused: its type set belongs to tests/ptx_global_nc_displacement.
NC_LEFT = tuple(f'ld.global.nc.{t}' for t in ('v2.b16', 'v4.b16', 'v4.b8', 'v4.f64', 'v4.s64', 'v4.u64', 'v8.b32', 'v8.u32',
                                               'v8.s32', 'v8.f32'))


def in_scope(spelling):
    return accepted(spelling) and spelling not in NC_LEFT


def scope():
    return [c for c in candidates() if in_scope(c)]
