"""Write video_scalar_set.cu from template.cu: scalar vset without a secondary operation, u32/s32 a and b, every
comparison, except vset.u32.u32.eq (lowered with tests/ptx_video_scalar_misc): 23 forms, as captured in GB10 jobs 3731
and 3732."""
import itertools
import sys

CMPS = ('eq', 'ne', 'lt', 'le', 'gt', 'ge')


def all_forms():
    for a, b in itertools.product(('u32', 's32'), repeat=2):
        for cmp in CMPS:
            if (a, b, cmp) != ('u32', 'u32', 'eq'):
                yield f'vset.{a}.{b}.{cmp}'


def forms():
    return list(all_forms())


if __name__ == '__main__':
    fs = forms()
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2;" : "=r"(o) : "r"(x[0]), "r"(x[1])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
