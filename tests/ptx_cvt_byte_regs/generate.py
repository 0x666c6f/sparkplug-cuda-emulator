"""Write cvt_byte_regs.cu: integer cvt with an 8-bit source or destination type on every register at least as wide as each type."""
import sys

WIDTH = {'h': 16, 'r': 32, 'l': 64}
TYPES = ('u8', 's8', 'u16', 's16', 'u32', 's32', 'u64', 's64')


def lo_hi(t):
    w = int(t[1:])
    return (-(1 << w - 1), (1 << w - 1) - 1) if t[0] == 's' else (0, (1 << w) - 1)


def cases():
    """(op, dest register, source register); ptxas sm_121a rejects .sat where the destination holds every source value."""
    for sat in ('', '.sat'):
        for d in TYPES:
            for s in TYPES:
                if '8' not in (d[1:], s[1:]) or sat and lo_hi(d)[0] <= lo_hi(s)[0] and lo_hi(d)[1] >= lo_hi(s)[1]:
                    continue
                for dr in 'hrl':
                    for sr in 'hrl':
                        if WIDTH[dr] >= int(d[1:]) and WIDTH[sr] >= int(s[1:]):
                            yield f'cvt{sat}.{d}.{s}', dr, sr


if __name__ == '__main__':
    C = {'h': 'unsigned short', 'r': 'unsigned', 'l': 'unsigned long long'}
    cs = list(cases())
    lines = [f'  {{ {C[d]} o; asm volatile("{op} %0, %1;" : "={d}"(o) : "{s}"(({C[s]})x)); out[{j}] = o; }}'
             for j, (op, d, s) in enumerate(cs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(cs)))
    open(sys.argv[1], 'w').write(text)
    print(len(cs), 'register shapes')
