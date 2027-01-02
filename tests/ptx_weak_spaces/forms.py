# SPDX-License-Identifier: Apache-2.0
"""Loads and stores with an explicit .weak in generic, shared, shared::cta, local and constant memory: every candidate
spelling, the ones ptxas 13.5 takes for sm_121a and the rule that predicts them. ptxas itself is not needed here:
DIGEST is the SHA-256 of its accepted list. In scope: every accepted spelling except v8 of an 8- or 16-bit type and
a generic 256-bit access."""
import hashlib
import re

SCALARS = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'b64', 'u64', 's64', 'f32', 'f64', 'b128')
TYPES = SCALARS + tuple(f'v{n}.{t}' for n in (2, 4, 8) for t in SCALARS)
SPACES = ('', '.shared', '.shared::cta', '.local', '.const')
HEADS = tuple(f'ld.weak{s}' for s in SPACES) + tuple(f'st.weak{s}' for s in SPACES if s != '.const')
# SHA-256 of '\n'.join(sorted(accepted)) for ptxas 13.5 (V13.5.79), --gpu-name sm_121a, over candidates().
DIGEST = '4048387c60cf26fd3df62884726cdb3046cd136ac49d093927b941db7e99ec05'


def width(spelling):
    return int(re.search(r'(\d+)$', spelling)[1])


def vector(spelling):
    m = re.search(r'\.v(\d)\.', spelling)
    return int(m[1]) if m else 1


def candidates():
    """Every head with every type, except v8 of an 8- or 16-bit type in a load: ptxas 13.5 crashes on some of them,
    and on v8 of an 8-bit constant load it crashes in one run and takes the spelling in another."""
    for head in HEADS:
        for field in TYPES:
            if head.startswith('ld') and field.startswith('v8.') and width(field) <= 16:
                continue
            yield f'{head}.{field}'


def accepted(spelling):
    """ptxas's rule, equal to its answer on every candidate (DIGEST): no vector of b128; at most 256 bits in generic
    memory and at most 128 bits in the others, except that a store of v8 of an 8- or 16-bit type is always taken."""
    n, w = vector(spelling), width(spelling)
    if n > 1 and spelling.endswith('.b128'):
        return False
    if n == 8 and w <= 16:
        return True
    return n * w <= (256 if space(spelling) == '' else 128)


def digest(names):
    return hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()


def in_scope(spelling):
    """v8 of an 8- or 16-bit type is outside the PTX ISA 9.5 grammar of ld and st and has no plain lowering. A generic
    256-bit access faults on a GB10 at a shared or local address (gpuq 2832), which the plain generic lowering does
    not model."""
    n, w = vector(spelling), width(spelling)
    return accepted(spelling) and not (n == 8 and w <= 16) and not (space(spelling) == '' and n * w == 256)


def scope():
    return [c for c in candidates() if in_scope(c)]


def plain(spelling):
    """The same access without .weak, the order that ld and st take when none is spelled."""
    return spelling.replace('.weak', '', 1)


def space(spelling):
    """'', 'shared', 'local' or 'const': the memory that the spelling names (shared::cta is shared)."""
    s = spelling.split('.')[2].split(':')[0]
    return s if s in ('shared', 'local', 'const') else ''
