"""Write video_scalar_mixed.cu from template.cu: scalar vadd, vsub, vabsdiff, vmin and vmax with and without .sat for the
six u32/s32 type triples whose types are not all the same: the 55 of those 60 forms whose GB10 result is the PTX ISA
rule. The other 5 (refused.json) stay refused (README.md). With --all it writes all 60, as captured in GB10 jobs 3650
and 3652."""
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REFUSED = set(json.loads((HERE / 'refused.json').read_text()))
OPS = ('vadd', 'vsub', 'vabsdiff', 'vmin', 'vmax')


def all_forms():
    for op in OPS:
        for d, a, b in itertools.product(('u32', 's32'), repeat=3):
            if d == a == b:
                continue
            for sat in ('', '.sat'):
                yield f'{op}.{d}.{a}.{b}{sat}'


def forms():
    return [op for op in all_forms() if op not in REFUSED]


if __name__ == '__main__':
    fs = list(all_forms() if len(sys.argv) > 3 and sys.argv[3] == '--all' else forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2;" : "=r"(o) : "r"(x[0]), "r"(x[1])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
