"""Write video_scalar_shift_secondary.cu from template.cu: scalar vshl and vshr with a secondary operation (.add, .min,
.max), u32/s32 destination and a, u32 count, .clamp and .wrap, with and without .sat: the 58 of those 96 forms whose
GB10 result is the PTX ISA rule. The other 38 (refused.json) stay refused: GB10 job 3411 gave other words for them
(README.md). With --all it writes all 96 forms, as captured in GB10 jobs 3411 and 3412."""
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
                    for op2 in ('add', 'min', 'max'):
                        yield f'{op}.{d}.{a}.u32.{mode}{sat}.{op2}'


def forms():
    return [op for op in all_forms() if op not in REFUSED]


if __name__ == '__main__':
    fs = list(all_forms() if len(sys.argv) > 3 and sys.argv[3] == '--all' else forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
