"""Write sad_pack.cu: sad on 16- and 64-bit integers and cvt.pack.sat, the 12 forms ptxas sm_121a accepts that the translator refused."""
import sys

C = {'h': 'unsigned short', 'r': 'unsigned', 'l': 'unsigned long long'}


def forms():
    """(op, destination register, source registers)."""
    for t in ('u16', 's16', 'u64', 's64'):
        k = 'h' if t.endswith('16') else 'l'
        yield f'sad.{t}', k, k * 3
    for t in ('u16', 's16'):
        yield f'cvt.pack.sat.{t}.s32', 'r', 'rr'
    for t in ('u2', 's2', 'u4', 's4', 'u8', 's8'):
        yield f'cvt.pack.sat.{t}.s32.b32', 'r', 'rrr'


if __name__ == '__main__':
    fs = list(forms())
    lines = []
    for j, (op, d, s) in enumerate(fs):
        operands = ', '.join(f'%{i + 1}' for i in range(len(s)))
        ins = ', '.join(f'"{k}"(({C[k]})x[{i}])' for i, k in enumerate(s))
        lines.append(f'  {{ {C[d]} o; asm volatile("{op} %0, {operands};" : "={d}"(o) : {ins}); out[{j}] = o; }}')
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
