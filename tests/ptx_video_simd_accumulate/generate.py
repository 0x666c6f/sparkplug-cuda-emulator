"""Write video_simd_accumulate.cu from template.cu: vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2 and their four-lane
forms with .add (default lane selectors and mask), every u32/s32 type triple: all 96 forms, as captured in GB10 jobs
3573 and 3574."""
import itertools
import sys

OPS = ('vadd', 'vsub', 'vavrg', 'vabsdiff', 'vmin', 'vmax')


def all_forms():
    for op in OPS:
        for n in ('2', '4'):
            for d, a, b in itertools.product(('u32', 's32'), repeat=3):
                yield f'{op}{n}.{d}.{a}.{b}.add'


def forms():
    return list(all_forms())


if __name__ == '__main__':
    fs = forms()
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
