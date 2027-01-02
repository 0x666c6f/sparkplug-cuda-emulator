"""Write video_simd_add.cu: vadd2, vsub2, vadd4 and vsub4 on u32 and s32, and vadd2 and vadd4 with .sat."""
import sys


def forms():
    for op in ('vadd2', 'vsub2', 'vadd4', 'vsub4'):
        for t in ('u32', 's32'):
            yield f'{op}.{t}.{t}.{t}'
    for op in ('vadd2', 'vadd4'):
        for t in ('u32', 's32'):
            yield f'{op}.{t}.{t}.{t}.sat'


if __name__ == '__main__':
    fs = list(forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
