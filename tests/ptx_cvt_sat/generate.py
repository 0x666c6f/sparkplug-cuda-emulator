"""Write cvt_sat.cu: every float-to-integer cvt with .sat that the emulator lacked, next to the same form without .sat."""
import sys
MODES = ('rni', 'rzi', 'rmi', 'rpi')
K = {'s8': 'h', 'u8': 'h', 's16': 'h', 'u16': 'h', 's32': 'r', 'u32': 'r', 's64': 'l', 'u64': 'l'}
C = {'h': 'unsigned short', 'r': 'unsigned', 'l': 'unsigned long long'}
def forms():
    for m in MODES:
        for ftz in ('', '.ftz'):
            for d in ('s8', 'u8', 's16', 'u16'):
                yield 'f32', f'cvt.{m}{ftz}.sat.{d}.f32', f'cvt.{m}{ftz}.{d}.f32', d
    for m in MODES:
        for d in ('s8', 'u8', 's16', 'u16'):
            yield 'f64', f'cvt.{m}.sat.{d}.f64', f'cvt.{m}.{d}.f64', d
    for m in MODES:
        for d in ('s8', 'u8', 's16', 'u16', 's32', 'u32', 's64', 'u64'):
            yield 'f16', f'cvt.{m}.sat.{d}.f16', f'cvt.{m}.{d}.f16', d
def kernel(src, items):
    reg, ctype, load = {'f32': ('f', 'float', '__uint_as_float(U(in[i]))'), 'f64': ('d', 'double', 'as_double(in[i])'),
                        'f16': ('h', 'unsigned short', '(unsigned short)in[i]')}[src]
    lines = [f'__global__ void cvt_{src}(const L* in, L* out, U n) {{', '  const U i = blockIdx.x * blockDim.x + threadIdx.x;',
             '  if (i >= n) return;', f'  const {ctype} x = {load};', f'  L* o = out + size_t(i) * {2 * len(items)};']
    for j, (_, sat, plain, d) in enumerate(items):
        k = K[d]
        for col, op in ((2 * j, sat), (2 * j + 1, plain)):
            lines.append(f'  {{ {C[k]} v; asm volatile("{op} %0, %1;" : "={k}"(v) : "{reg}"(x)); o[{col}] = L(v); }}')
    return lines + ['}']
if __name__ == '__main__':
    all_forms = list(forms())
    body = []
    for src in ('f32', 'f64', 'f16'):
        body += kernel(src, [f for f in all_forms if f[0] == src])
    open(sys.argv[1], 'w').write(open(sys.argv[2]).read().replace('// KERNELS', '\n'.join(body)))
    print(len(all_forms), 'forms')
