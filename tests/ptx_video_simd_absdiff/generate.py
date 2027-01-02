"""Write video_simd_absdiff.cu: vsub2 and vsub4 with .sat, and vabsdiff2 and vabsdiff4 with and without .sat, on u32 and s32."""
import sys


def forms():
    for op in ('vsub2', 'vsub4'):
        for t in ('u32', 's32'):
            yield f'{op}.{t}.{t}.{t}.sat'
    for op in ('vabsdiff2', 'vabsdiff4'):
        for t in ('u32', 's32'):
            for sat in ('', '.sat'):
                yield f'{op}.{t}.{t}.{t}{sat}'


if __name__ == '__main__':
    fs = list(forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
