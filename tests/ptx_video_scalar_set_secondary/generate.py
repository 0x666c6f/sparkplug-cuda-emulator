"""Write video_scalar_set_secondary.cu from template.cu: scalar vset with a secondary operation (.add, .min, .max), u32/s32
a and b, every comparison: all 72 forms, as captured in GB10 jobs 3435 and 3436."""
import itertools
import sys

CMPS = ('eq', 'ne', 'lt', 'le', 'gt', 'ge')


def all_forms():
    for a, b in itertools.product(('u32', 's32'), repeat=2):
        for cmp in CMPS:
            for op2 in ('add', 'min', 'max'):
                yield f'vset.{a}.{b}.{cmp}.{op2}'


def forms():
    return list(all_forms())


if __name__ == '__main__':
    fs = forms()
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
