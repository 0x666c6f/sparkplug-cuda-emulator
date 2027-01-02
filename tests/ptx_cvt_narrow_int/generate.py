"""Write cvt_narrow.cu: cvt to FP16, FP32 and FP64 from 8- and 16-bit integers in the rounding modes the emulator lacked."""
import sys
def forms():
    for m in ('rn', 'rz', 'rm', 'rp'):
        for s in ('s8', 'u8'):
            yield f'cvt.{m}.f16.{s}', 'h'
    for m in ('rz', 'rm', 'rp'):
        for d, k in (('f32', 'f'), ('f64', 'd')):
            for s in ('s8', 'u8', 's16', 'u16'):
                yield f'cvt.{m}.{d}.{s}', k
if __name__ == '__main__':
    fs = list(forms())
    C = {'h': 'unsigned short', 'f': 'float', 'd': 'double'}
    lines = ['__global__ void narrow(L* out) {', '  const U i = blockIdx.x * blockDim.x + threadIdx.x;',
             '  const unsigned short x = (unsigned short)i;', f'  L* o = out + size_t(i) * {len(fs)};']
    for j, (op, k) in enumerate(fs):
        store = {'h': 'L(v)', 'f': 'L(f2u(v))', 'd': 'd2u(v)'}[k]
        lines.append(f'  {{ {C[k]} v; asm volatile("{op} %0, %1;" : "={k}"(v) : "h"(x)); o[{j}] = {store}; }}')
    lines.append('}')
    open(sys.argv[1], 'w').write(open(sys.argv[2]).read().replace('// KERNEL', '\n'.join(lines)))
    print(len(fs), 'forms')
