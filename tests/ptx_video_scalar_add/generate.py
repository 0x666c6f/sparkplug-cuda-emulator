"""Write video_scalar_add.cu: scalar vadd, vsub and vabsdiff on u32 and s32, with and without .sat, except
vadd.u32.u32.u32.sat, whose upper clamp ptxas 13.0 and 13.5 drop (README.md); it stays refused."""
import sys


def forms():
    for op in ('vadd', 'vsub', 'vabsdiff'):
        for t in ('u32', 's32'):
            for sat in ('', '.sat'):
                if (op, t, sat) != ('vadd', 'u32', '.sat'):
                    yield f'{op}.{t}.{t}.{t}{sat}'


if __name__ == '__main__':
    fs = list(forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2;" : "=r"(o) : "r"(x[0]), "r"(x[1])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
