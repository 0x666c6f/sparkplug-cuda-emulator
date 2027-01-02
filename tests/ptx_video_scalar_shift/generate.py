"""Write video_scalar_shift.cu from template.cu: scalar vshl and vshr without a secondary operation, u32/s32 destination
and a, u32 count, .clamp and .wrap, with and without .sat, except the two plain .u32.u32.u32.clamp forms (lowered with
tests/ptx_video_scalar_misc): the 22 of those 30 forms whose GB10 result is the PTX ISA rule. The 8 vshl forms with .sat
(refused.json) stay refused (README.md). With --all it writes all 30, as captured in GB10 jobs 3688 and 3689."""
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REFUSED = set(json.loads((HERE / 'refused.json').read_text()))


def all_forms():
    for op in ('vshl', 'vshr'):
        for d, a in itertools.product(('u32', 's32'), repeat=2):
            for mode in ('clamp', 'wrap'):
                for sat in ('', '.sat'):
                    name = f'{op}.{d}.{a}.u32.{mode}{sat}'
                    if name not in ('vshl.u32.u32.u32.clamp', 'vshr.u32.u32.u32.clamp'):
                        yield name


def forms():
    return [op for op in all_forms() if op not in REFUSED]


if __name__ == '__main__':
    fs = list(all_forms() if len(sys.argv) > 3 and sys.argv[3] == '--all' else forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2;" : "=r"(o) : "r"(x[0]), "r"(x[1])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
