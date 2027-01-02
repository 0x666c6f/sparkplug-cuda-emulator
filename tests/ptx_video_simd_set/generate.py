"""Write video_simd_set.cu from template.cu: SIMD vset2 and vset4 with u32/s32 a and b, every comparison, without and
with .add (default lane selectors and mask): all 96 forms, as captured in GB10 jobs 3510 and 3511."""
import itertools
import sys

CMPS = ('eq', 'ne', 'lt', 'le', 'gt', 'ge')


def all_forms():
    for n in ('2', '4'):
        for a, b in itertools.product(('u32', 's32'), repeat=2):
            for cmp in CMPS:
                for sfx in ('', '.add'):
                    yield f'vset{n}.{a}.{b}.{cmp}{sfx}'


def forms():
    return list(all_forms())


if __name__ == '__main__':
    fs = forms()
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
