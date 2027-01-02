# SPDX-License-Identifier: Apache-2.0
"""Writes comp.cu: each of the 564 global cache-operator spellings in five compositions, one thread, one 160-byte
record per spelling (five 32-byte slots, filled with 0xa5 first).

  slot 0  @q, q true, [B+D]: it runs; D is a signed literal up to +-2^31 that varies by spelling
  slot 1  @q, q false, [B+D'] at a valid address: a load leaves its registers, a store leaves the slot
  slot 2  @!q, q false, [B]: it runs
  slot 3  @q, q false, [bad+D], bad an address of no space: nothing may happen, or a GB10 would stop the run
  slot 4  a 32- or 64-bit bit or integer element in a .f32 or .f64 register, [B]: its bits (the input there holds
          NaN payloads, infinities, signed zeros and subnormals); other spellings leave the slot

A load's registers start as sentinel bytes from the input and go whole to the slot (a narrow element in a 16-bit
register shows its extension). A store's registers come whole from the input; only the element's low bytes may land.
q comes from setp on a kernel argument. Usage: generate.py OUT.cu [mutant]
  mutant: the first scalar 32-bit load reads one element further in slot 0, and the first scalar 32-bit store runs
  slot 1 under @!q: those two records change, in those slots only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forms  # noqa: E402

RECORD, SLOT = 160, 32
CHUNK = 48
DATA, SENTINEL, FLOATS = 0, 6144, 7168  # input regions: load sources, sentinels, float bit patterns


def disp(j, size):
    """Slot 0's displacement: small or at the ends of the signed 32-bit range, positive or negative, decimal or hex."""
    if j % 5 == 4:
        return '0x7fffffe0' if j % 2 == 0 else '-2147483648'
    d = size * (1 + (j * 7) % 61)
    return (f'0x{d:x}' if j % 3 == 0 else str(d)) if j % 2 == 0 else (f'-0x{d:x}' if j % 3 == 0 else f'-{d}')


def layout(j, op):
    """Byte offsets that generate.py and oracle.py share."""
    n, _, w = forms.shape(op)
    size = n * w // 8
    a0 = (j * 96) % 6144 // 32 * 32
    return {
        'a0': a0, 'a1': (a0 + 1056) % 6144 // 32 * 32, 'a2': (a0 + 2080) % 6144 // 32 * 32,
        'a4': FLOATS + (j * 32) % 960, 'sentinel': SENTINEL + (j * 160) % 1024,
        'd0': disp(j, size), 'd1': str(size * (1 + j % 3)),
    }


def literal(d):
    return int(d, 0)


def statement(j, op, mutant=None):
    n, _, w = forms.shape(op)
    k = forms.natural(op)
    L = layout(j, op)
    rec = RECORD * j
    load = op.startswith('ld.')
    d0 = L['d0']
    if mutant == 'address':
        d0 = str(literal(d0) + n * w // 8)
    guard1 = '@!q' if mutant == 'predicate' else '@q'
    lines = [f'  {{ // {j} {op}']

    def one(slot, kind, guard, cond, base, offset):
        ty, sz = forms.CTYPE[kind], forms.SIZE[kind]
        regs = [f'v{slot}_{i}' for i in range(n)]
        src = f'in + {L["sentinel"]}' if load else f'in + {L["a0"] if slot != 4 else L["a4"]}'
        lines.append(f'    {ty} {", ".join(regs)};')
        lines.extend([f'    memcpy(&{r}, {src} + {sz * i + 4 * slot}, {sz});' for i, r in enumerate(regs)])
        addr = f'[%{n}{"" if offset is None else "+" + offset}]' if load else \
            f'[%0{"" if offset is None else "+" + offset}]'
        place = [f'%{i}' for i in range(n)] if load else [f'%{i + 1}' for i in range(n)]
        vals = '{' + ', '.join(place) + '}' if n > 1 else place[0]
        body = f'{op} {vals}, {addr};' if load else f'{op} {addr}, {vals};'
        if guard:
            body = '{ .reg .pred q; setp.ne.u32 q, %' + str(n + 1) + f', 0; {guard} ' + body + ' }'
        if load:
            cons = ', '.join(f'"+{kind}"({r})' for r in regs) + f' : "l"({base})'
        else:
            cons = f' : "l"({base}), ' + ', '.join(f'"{kind}"({r})' for r in regs)
        if guard:
            cons += f', "r"({cond})'
        lines.append(f'    asm volatile("{body}" : {cons} : "memory");')
        if load:
            lines.extend([f'    keep(out + {rec + SLOT * slot + sz * i}, {r});' for i, r in enumerate(regs)])

    def base(slot, where, offset):
        if not load:
            where = f'out + {rec + SLOT * slot}'
        address = f'(unsigned long long)({where})'
        return address if offset is None else f'{address} - (unsigned long long)({literal(offset)}ll)'

    one(0, k, '@q', 'one', base(0, f'in + {L["a0"]}', L['d0']), d0)
    one(1, k, guard1, 'zero', base(1, f'in + {L["a1"]}', L['d1']), L['d1'])
    one(2, k, '@!q', 'zero', base(2, f'in + {L["a2"]}', None), None)
    one(3, k, '@q', 'zero', f'bad - (unsigned long long)({literal(L["d0"])}ll)', L['d0'])
    if forms.float_kind(op):
        one(4, forms.float_kind(op), '', '', base(4, f'in + {L["a4"]}', None), None)
    lines.append('  }')
    return lines


def mutants(spellings):
    """(the first scalar 32-bit load, the first scalar 32-bit store)"""
    load = next(j for j, s in enumerate(spellings) if s.startswith('ld.') and s.endswith(('.b32', '.u32'))
                and forms.shape(s)[0] == 1)
    store = next(j for j, s in enumerate(spellings) if s.startswith('st.') and s.endswith(('.b32', '.u32'))
                 and forms.shape(s)[0] == 1)
    return load, store


def main():
    spellings = forms.spellings()
    mutant = len(sys.argv) > 2 and sys.argv[2] == 'mutant'
    jl, js = mutants(spellings)
    out = ['// SPDX-License-Identifier: Apache-2.0', '// Generated by generate.py from forms.py. Do not edit.',
           f'constexpr unsigned spellings = {len(spellings)}, record = {RECORD};']
    chunks = [range(i, min(i + CHUNK, len(spellings))) for i in range(0, len(spellings), CHUNK)]
    for c, chunk in enumerate(chunks):
        out.append(f'__device__ COMP_NOINLINE void part{c}(const unsigned char* in, unsigned char* out, '
                   'unsigned one, unsigned zero, unsigned long long bad) {')
        for j in chunk:
            which = ('address' if j == jl else 'predicate' if j == js else None) if mutant else None
            out += statement(j, spellings[j], which)
        out.append('}')
    out.append('__device__ void all_parts(const unsigned char* in, unsigned char* out, unsigned one, unsigned zero, '
               'unsigned long long bad) {')
    out += [f'  part{c}(in, out, one, zero, bad);' for c in range(len(chunks))]
    out.append('}')
    Path(sys.argv[1]).write_text('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
