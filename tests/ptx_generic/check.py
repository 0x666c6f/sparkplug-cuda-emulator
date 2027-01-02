# SPDX-License-Identifier: Apache-2.0
"""Atomics, loads and stores at generic addresses with an order and a scope, from inline PTX. README.md says what each part holds.

check.py replay|faults|stops CXX OPT LIBRARY RACES
check.py names PTXAS          asks ptxas about every name that the grammar could have
check.py digests FILE...      gb10.txt from what the four programs of forms.py printed there"""
import collections
import itertools
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forms  # noqa: E402

PARTS = 4
FLAGS = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-include', 'nvcc.h']
RACES = ['-DCUDA_EMU_SHARED_RACES', '-fno-lto', '-fsanitize=thread', '--param=tsan-distinguish-volatile=1', '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset']


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def built(work, source, change=None, flags=(), libraries=None):
    cxx, opt, *more = sys.argv[2:]
    work.mkdir(exist_ok=True)
    run(cxx, *FLAGS, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', work / 'in.ii', check=True)
    if change:
        text = (work / 'in.ii').read_text()
        assert text.count(change[0]) == 1, (change, text.count(change[0]))
        (work / 'in.ii').write_text(text.replace(*change))
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', work / 'in.ii', '-o', work / 'out.ii', '--strict', check=True, stdout=subprocess.DEVNULL)
    run(cxx, *FLAGS, *flags, f'-O{opt}', '-c', work / 'out.ii', '-o', work / 'one.o', check=True)
    run(cxx, '-pthread', work / 'one.o', *(Path(x).resolve() for x in libraries or more[:1]), '-o', work / 'program', check=True)
    return work / 'program'


def kind(name, wide, place):
    first, field, op = forms.split(name)
    return ' '.join(x for x in (first, op, field, wide, place) if x)


def grouped(lines):
    """The orders and scopes of one operation have to give the same bytes, so gb10.txt has a line for all of them."""
    seen = collections.defaultdict(collections.Counter)
    for line in lines:
        name, *wide, place, digest = line.split()
        seen[kind(name, ''.join(wide), place)][digest] += 1
    return [f'{k}: {digest} {n}' for k in sorted(seen) for digest, n in sorted(seen[k].items())]


def replay(work, change=None):
    def one(part):
        source = work / f'forms{part}.cu'
        source.write_text(forms.program(part, PARTS))
        return run(built(work / str(part), source, change), stdout=subprocess.PIPE, text=True, check=True).stdout.splitlines()
    with ThreadPoolExecutor(PARTS) as pool:
        lines = [x for part in pool.map(one, range(PARTS)) for x in part]
    want, got = (HERE / 'gb10.txt').read_text().splitlines(), grouped(lines)
    return len(lines), len(want), sorted(set(want) - set(got))


FAULTS = {  # a change of the program, and all kinds that must differ
    'a sum that keeps subnormal numbers': (('return shared ? add_rn(a, b) : flushed(add_rn(flushed(a), flushed(b)));', 'return add_rn(a, b);'), {'atom add f32 global', 'red add f32 global'}),
    'a number without its sign': (('else return R(v);', 'else return R(std::make_unsigned_t<T>(v));'), {'ld s16 wide global', 'ld s16 wide shared', 'ld s32 wide global', 'ld s32 wide shared', 'ld s8 global', 'ld s8 shared', 'ld s8 wide global', 'ld s8 wide shared'}),
    'a store of all of the register': (('memcpy(static_cast<void*>(&v), &value, sizeof v);', 'memcpy(static_cast<void*>(&v), (const char*)&value + sizeof value - sizeof v, sizeof v);'),
                                       {f'st {t} wide {p}' for t in ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32') for p in ('global', 'shared')} | {f'st {t} {p}' for t in ('b8', 'u8', 's8') for p in ('global', 'shared')}),
}


def faults(work):
    for i, (what, (change, kinds)) in enumerate(FAULTS.items()):
        (work / str(i)).mkdir()
        differ = {x.split(':')[0] for x in replay(work / str(i), change)[2]}
        assert differ == kinds, (what, differ ^ kinds)
        print(f'{what}: {len(differ)} kinds differ, and no other')


def stops(work):
    library, races = sys.argv[4:]
    plain = built(work / 'plain', HERE / 'order.cu')
    for mode, words in enumerate(['misaligned', 'misaligned', 'null', 'local memory has no atomics', 'outside the shared memory', '']):
        done = run(plain, mode, capture_output=True, text=True)
        assert done.returncode == (-6 if words else 0) and words in done.stderr, (mode, done)
    checked = built(work / 'checked', HERE / 'order.cu', None, RACES, [races, library])
    for mode, safe in (('release', True), ('atomics', True), ('relaxed', False)):
        assert run(plain, mode, stdout=subprocess.PIPE, text=True, check=True).stdout == '42\n'
        done = run(checked, mode, capture_output=True, text=True)
        assert (done.returncode == 0 and done.stdout == '42\n') if safe else (done.returncode and 'race' in done.stderr), (mode, done)
    print('5 mistakes stop, and the race check knows a release from a relaxed store')


def names(ptxas):
    """Every order, scope, type and place of the operation that could be"""
    types = [s + b for s in 'bus' for b in ('8', '16', '32', '64')] + ['b128', 'f16', 'bf16', 'f32', 'f64', 'f16x2', 'bf16x2']
    register = {'8': '%rs', '16': '%rs', '32': '%r', '64': '%rd', '128': '%rq', 'f32': '%f', 'f64': '%fd', '16x2': '%r'}
    scopes = ('', '.cta', '.cluster', '.gpu', '.sys')
    lines = {}
    for order, scope, t in itertools.product(('', '.relaxed', '.acquire', '.release', '.acq_rel', '.seq_cst'), scopes, types):
        r = register.get(t) or register[t.lstrip('busf')]
        for op in ('add', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor', 'exch', 'cas'):
            for name in (f'{order}{scope}.{op}.{t}', f'.{op}{order}{scope}.{t}'):
                lines['atom' + name] = f'atom{name} {r}2, [%rd1], {r}3{f", {r}4" if op == "cas" else ""};'
                lines['red' + name] = f'red{name} [%rd1], {r}3;'
    for how, scope, t in itertools.product(('', '.relaxed', '.acquire', '.release', '.acq_rel', '.volatile', '.mmio', '.mmio.relaxed'), scopes, types):
        r = register.get(t) or register[t.lstrip('busf')]
        lines[f'ld{how}{scope}.{t}'] = f'ld{how}{scope}.{t} {r}2, [%rd1];'
        lines[f'st{how}{scope}.{t}'] = f'st{how}{scope}.{t} [%rd1], {r}2;'
    with tempfile.TemporaryDirectory(prefix='ptx-generic-') as folder:
        def ask(item):
            file = Path(folder) / f'{item[0]}.ptx'
            file.write_text('.version 9.3\n.target sm_121a\n.address_size 64\n.visible .entry k() {\n.reg .b16 %rs<9>; .reg .b32 %r<9>; .reg .b64 %rd<9>; .reg .b128 %rq<9>; .reg .f32 %f<9>; .reg .f64 %fd<9>;\n'
                            + item[1] + '\nret;\n}\n')
            return run(ptxas, '-arch=sm_121a', '-c', '-o', '/dev/null', file, capture_output=True).returncode == 0
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            takes = {name for name, yes in zip(lines, pool.map(ask, lines.items())) if yes}
    tables = forms.inline_ptx
    plain = {x for x in takes if re.fullmatch(r'(atom|red)\.[a-z]+\.[a-z0-9]+', x)}
    rest = takes - plain - set(tables.ATOM128) - set(tables.FLOAT_ADDS) - set(tables.FLOAT_ADD_ORDERS)
    assert rest == set(tables.GENERIC), (sorted(rest ^ set(tables.GENERIC))[:20])
    print(f'ptxas takes {len(takes)} of {len(lines)} names. {len(rest)} are here, and {len(plain)} are atomics without an order and a scope')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'names':
        names(sys.argv[2])
    elif mode == 'digests':
        print(*grouped(line for file in sys.argv[2:] for line in Path(file).read_text().splitlines()), sep='\n')
    else:
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
        with tempfile.TemporaryDirectory(prefix='ptx-generic-') as folder:
            if mode == 'replay':
                forms_run, kinds, wrong = replay(Path(folder))
                assert not wrong, wrong
                print(f'{forms_run // 2} instructions at addresses of two memories, {kinds} kinds, with the bytes of a GB10')
            else:
                {'faults': faults, 'stops': stops}[mode](Path(folder))
