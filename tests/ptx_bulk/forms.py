"""Names of bulk copies and reductions, also of tensors, st.async, red.async, mbarrier and tensormap, and those beside them, each with operands.

forms.py PTXAS writes names.txt: those that ptxas takes for an sm_121a."""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from pathlib import Path

TX = '.mbarrier::complete_tx::bytes'
SPACES = ['', '.global', '.shared', '.shared::cta', '.shared::cluster']


def statements():
    """{name: operands}, where a register is a letter of its kind and a number."""
    out = {}

    def add(name, *args):
        out[name] = ', '.join(args)

    def orders(head, needed, more, args):
        for n in range(len(more) + 1):
            for some in permutations([needed, *more], n + 1):
                if needed in some:
                    add(head + ''.join(some), *args(some))

    place = lambda space, n: f'[%{"r" if "shared" in space else "l"}{n}]'
    for to, source in product(SPACES, SPACES):
        orders(f'cp.async.bulk{to}{source}', TX, ['.L2::cache_hint', '.multicast::cluster', '.ignore_oob'], lambda some: [
            place(to, 1), place(source, 2), '%r3', *(['%r5', '%r6'] if '.ignore_oob' in some else []), place(to, 4), *(['%h1'] if '.multicast::cluster' in some else []),
            *(['%l5'] if '.L2::cache_hint' in some else [])])
        orders(f'cp.async.bulk{to}{source}', '.bulk_group', ['.L2::cache_hint', '.cp_mask', '.bytemask'], lambda some: [
            place(to, 1), place(source, 2), '%r3', *(['%h1'] if '.cp_mask' in some or '.bytemask' in some else []), *(['%l5'] if '.L2::cache_hint' in some else [])])
    types = ['f16', 'bf16', 'f32', 'f64', 'u32', 's32', 'u64', 's64', 'b32', 'b64', 'u16', 'f16x2']
    for op, t in product(['add', 'add.noftz', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor', 'cas', 'exch'], types):
        hint = ['%l5']
        for h in ('', '.L2::cache_hint'):
            for tail in (f'.bulk_group{h}.{op}.{t}', f'.bulk_group.{op}.{t}{h}', f'.{op}.{t}.bulk_group{h}'):
                add('cp.reduce.async.bulk.global.shared::cta' + tail, '[%l1]', '[%r2]', '%r3', *(hint if h else []))
        for tail in (f'{TX}.{op}.{t}', f'.{op}.{t}{TX}'):
            add('cp.reduce.async.bulk.shared::cluster.shared::cta' + tail, '[%r1]', '[%r2]', '%r3', '[%r4]')
        value = '%l3' if t.endswith('64') else '%h3' if t in ('f16', 'bf16', 'u16') else '%r3'
        for tail in (f'.shared::cluster{TX}', f'{TX}.shared::cluster'):
            add(f'red.async.relaxed.cluster{tail}.{op}.{t}', '[%r1]', value, '[%r4]')
    for t, (vector, n) in product(types + ['b8', 'b16', 's16'], [('', 1), ('.v2', 2), ('.v4', 4), ('.v8', 8)]):
        kind = 'l' if t.endswith('64') else 'h' if t in ('f16', 'bf16', 'u16', 'b16', 's16', 'b8') else 'r'
        value = ', '.join(f'%{kind}{i % 4 + 1}' for i in range(n))
        add(f'st.async.weak.shared::cluster{TX}{vector}.{t}', '[%r5]', value if n == 1 else '{' + value + '}', '[%r6]')
    # The other spellings around them: with or without .weak, a scope or a state space (then generic addresses of 64 bits), each order,
    # and st.async and red.async to global memory, with each order semantics and scope, and .mmio.
    rtypes = types + ['b8', 'b16', 's16', 'b128']
    reg = lambda t: 'l' if t.endswith('64') else 'q' if t == 'b128' else 'h' if t in ('f16', 'bf16', 'u16', 'b16', 's16', 'b8') else 'r'
    for sem, scope, (a, b) in product(['', '.weak', '.relaxed', '.release'], ['', '.cluster', '.gpu'], [('.shared::cluster', TX), (TX, '.shared::cluster'), ('', TX), ('.shared::cluster', '')]):
        shared = 'shared' in a + b
        for t, (vector, n) in product(rtypes, [('', 1), ('.v2', 2), ('.v4', 4), ('.v8', 8)]):
            value = ', '.join(f'%{reg(t)}{i % 4 + 1}' for i in range(n))
            out.setdefault(f'st.async{sem}{scope}{a}{b}{vector}.{t}', ', '.join(['[%r5]' if shared else '[%l5]', value if n == 1 else '{' + value + '}', '[%r6]' if shared else '[%l6]']))
        if sem in ('', '.relaxed') and scope in ('', '.cluster'):
            for op, t in product(['add', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor'], ['u32', 's32', 'u64', 's64', 'b32', 'b64']):
                out.setdefault(f'red.async{sem}{scope}{a}{b}.{op}.{t}', ', '.join(['[%r1]' if shared else '[%l1]', f'%{reg(t)}3', '[%r4]' if shared else '[%l4]']))
    for mmio, sem, scope, space in product(['', '.mmio'], ['', '.weak', '.relaxed', '.release'], ['', '.cta', '.cluster', '.gpu', '.sys'], ['', '.global']):
        for t, vector in [(t, '') for t in rtypes + ['u8', 's8']] + [('b32', '.v2'), ('b64', '.v2')]:
            r = {'f32': 'f', 'f64': 'd'}.get(t, reg(t))  # the translator takes a float store from a float register, as CUDA source has it
            value = f'%{r}3' if not vector else '{' + f'%{r}3, %{r}4' + '}'
            add(f'st.async{mmio}{sem}{scope}{space}{vector}.{t}', '[%l1]', value)
        for op, t in product(['add', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor'], ['u32', 's32', 'u64', 's64', 'b32', 'b64', 'f32']):
            add(f'red.async{mmio}{sem}{scope}{space}.{op}.{t}', '[%l1]', '%f3' if t == 'f32' else f'%{reg(t)}3')
    for tail in ('commit_group', 'commit_group.read', 'wait_group', 'wait_group.read', 'wait_group.sync_restrict::proxy::async', 'wait_group.read.sync_restrict::proxy::async'):
        add('cp.async.bulk.' + tail, *(['3'] if 'wait' in tail else []))
    for space, h in product(['', '.global', '.shared'], ['', '.L2::cache_hint', '.L2::evict_last']):
        add(f'cp.async.bulk.prefetch.L2{space}{h}', '[%l1]', '%r2', *(['%l5'] if 'hint' in h else []))
    for x in ['alias', 'alias.acquire.sys', 'alias.release.sys', 'async', 'async.global', 'async.shared', 'async.shared::cta', 'async.shared::cluster', 'generic']:
        add('fence.proxy.' + x)
    for sem, s, c in product(['acquire', 'release'], ['shared::cta', 'shared::cta::read', 'shared::cluster', 'shared::cluster::read'], ['cta', 'cluster', 'gpu']):
        add(f'fence.proxy.async::generic.{sem}.sync_restrict::{s}.{c}')
    for c in ('cta', 'cluster', 'gpu'):
        add('fence.mbarrier_init.release.' + c)

    for space in ['', '.shared', '.shared::cta', '.shared::cluster']:
        word = place(space, 1)
        add(f'mbarrier.init{space}.b64', word, '%r2')
        add(f'mbarrier.inval{space}.b64', word)
        for sem, scope in product(['', '.relaxed', '.release', '.acquire'], ['', '.cta', '.cluster', '.gpu']):
            for op in ('arrive', 'arrive_drop'):
                state = '_' if space.endswith('cluster') else '%l5'
                add(f'mbarrier.{op}{sem}{scope}{space}.b64', state, word, '%r2')
                add(f'mbarrier.{op}.expect_tx{sem}{scope}{space}.b64', state, word, '%r2')
            for op in ('expect_tx', 'complete_tx'):
                add(f'mbarrier.{op}{sem}{scope}{space}.b64', word, '%r2')
            for op, parity in product(['test_wait', 'try_wait'], ['', '.parity']):
                add(f'mbarrier.{op}{parity}{sem}{scope}{space}.b64', '%p1', word, '%r2' if parity else '%l5')
    add('mbarrier.pending_count.b64', '%r1', '%l5')

    # ---- tiles of tensors ----
    hints = ['.L2::cache_hint', '.L2::evict_last']
    for n in range(6):
        at = '{' + ', '.join(f'%r{i + 1}' for i in range(n)) + '}'
        map_, kinds = f'[%l1, {at}]', ['.tile', '.im2col', '']
        if n == 2:
            kinds += ['.tile::gather4', '.tile::scatter4', '.tile::scatter128']
        def tile(head, needed, more, args):
            for kind, k in product(kinds, range(len(more) + 1)):
                where = '[%l1, {%r1, %r2, %r3, %r4, %r5}]' if '4' in kind else map_
                for some in permutations([needed, *more], k + 1):
                    if needed in some:
                        for place_ in range(len(some) + 1):
                            if place_ == 0 or kind and k < 2:
                                add(head + ''.join([*some[:place_], kind, *some[place_:]]), *args(some, where))
        d = f'.{n}d' if n else ''
        for space in ['', '.shared', '.shared::cta', '.shared::cluster', '.global']:
            tile(f'cp.async.bulk.tensor{d}{space}.global', TX, [*hints[:1], '.multicast::cluster'], lambda some, where: [
                place(space, 6), where, '[%r7]' if 'shared' in space else '[%l7]', *(['%h1'] if '.multicast::cluster' in some else []), *(['%l5'] if hints[0] in some else [])])
            tile(f'cp.async.bulk.tensor{d}.global{space}', '.bulk_group', hints[:1], lambda some, where: [where, place(space, 6), *(['%l5'] if hints[0] in some else [])])
        for op in ['add', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor', 'cas', 'exch', 'add.noftz', 'add.f32']:
            tile(f'cp.reduce.async.bulk.tensor{d}.global.shared::cta.{op}', '.bulk_group', hints[:1], lambda some, where: [where, '[%r6]', *(['%l5'] if hints[0] in some else [])])
            add(f'cp.reduce.async.bulk.tensor{d}.global.shared::cta.tile.bulk_group.{op}', map_, '[%r6]')
        for space, kind, h in product(['', '.global'], [*kinds, '.tile::gather4'], ['', *hints]):
            add(f'cp.async.bulk.prefetch.tensor{d}.L2{space}{kind}{h}', '[%l1, {%r1, %r2, %r3, %r4, %r5}]' if '4' in kind else map_, *(['%l5'] if h == hints[0] else []))
            add(f'cp.async.bulk.prefetch.tensor{d}.L2{space}{h}{kind}', '[%l1, {%r1, %r2, %r3, %r4, %r5}]' if '4' in kind else map_, *(['%l5'] if h == hints[0] else []))
    fields = {'global_address': 'l', 'rank': 'r', 'box_dim': 'nr', 'global_dim': 'nr', 'global_stride': 'nl', 'element_stride': 'nr', 'elemtype': 'n', 'interleave_layout': 'n', 'swizzle_mode': 'n', 'fill_mode': 'n',
              'swizzle_atomicity': 'n', 'im2col_wrap': 'r', 'element_type': 'n', 'size': 'r'}
    for (field, kinds), mode, space, t in product(fields.items(), ['', '.tile', '.im2col'], SPACES, ['b32', 'b64', 'u32']):
        add(f'tensormap.replace{mode}.{field}{space}.b1024.{t}', place(space, 1), *({'l': '%l2', 'r': '%r2', 'n': '1'}[k] for k in kinds))
    for to, source, sem, scope in product(['.global', '', '.shared::cta'], ['.shared::cta', '.shared', '', '.global'], ['release', 'acquire'], ['cta', 'cluster', 'gpu', 'sys']):
        for tail in ['.sync.aligned', '']:
            add(f'tensormap.cp_fenceproxy{to}{source}.tensormap::generic.{sem}.{scope}{tail}', place(to, 1), place(source, 2), '128')
    for scope, sem in product(['cta', 'cluster', 'gpu', 'sys'], ['release', 'acquire']):
        add(f'fence.proxy.tensormap::generic.{sem}.{scope}', *(['[%l1]', '128'] if sem == 'acquire' else []))
    for x in ['tensormap', 'tensormap.L1', 'tensormap.L2', 'tensormap.global', 'L1.tensormap', 'global.tensormap', 'global.L2.tensormap']:
        add('prefetch.' + x, '[%l1]')
    return out


ASYNC_STORE = {'b32', 'b64', 'b128', 'u32', 'u64', 's32', 's64', 'f32', 'f64'}
ASYNC_GLOBAL = {'b8', 'b16', 'b32', 'b64', 'u8', 'u16', 'u32', 'u64', 's8', 's16', 's32', 's64', 'f32', 'f64'}
ASYNC_REDUCE = {'inc.u32', 'dec.u32', 'min.u32', 'max.u32', 'min.s32', 'max.s32', 'and.b32', 'or.b32', 'xor.b32', 'add.u32', 'add.s32', 'add.u64'}
# add.s64 is not in that grammar, but ptxas takes it, the translator took it before, and a GB10 adds its bits as add.u64 does (tests/ptx_async_forms).
ASYNC_REDUCE.add('add.s64')


def isa(name):
    """False for an st.async or red.async that the grammar of PTX ISA 9.5 (9.7.10.12, 9.7.15.7) does not have, True for every other name.
    The modifiers stand in any order, as ptxas takes them."""
    m = re.fullmatch(r'(st|red)\.async((?:\.[a-z_0-9:]+)*?)((?:\.v[248])?)\.([a-z]+\d+)', name)
    if not m:
        return True
    words = m[2][1:].split('.') if m[2] else []
    if m[1] == 'red':
        op, words = (words[-1], words[:-1]) if words else ('', [])
        t = f'{op}.{m[4]}'
    else:
        t = m[4]
    if len(set(words)) != len(words):
        return False
    have = set(words)
    if TX[1:] in have:  # with an mbarrier: shared::cluster or generic addresses
        if m[1] == 'st':
            vector = m[3]
            fits = not vector and t in ASYNC_STORE or vector == '.v2' and t in ASYNC_STORE - {'b128'} or vector == '.v4' and t in {'b32', 's32', 'u32', 'f32'}
            return fits and have - {TX[1:], 'shared::cluster'} <= {'weak'}
        return not m[3] and t in ASYNC_REDUCE and {'relaxed', 'cluster'} <= have <= {'relaxed', 'cluster', TX[1:], 'shared::cluster'}
    # to global memory: .release at .gpu or .sys, .mmio only at .sys
    scope = have & {'gpu', 'sys'}
    if m[3] or 'release' not in have or len(scope) != 1 or have - {'mmio', 'release', 'gpu', 'sys', 'global'} or 'mmio' in have and 'sys' not in have:
        return False
    return t in ASYNC_GLOBAL if m[1] == 'st' else t in {'add.u32', 'add.s32', 'add.u64', 'add.s64'}


def takes(ptxas, name, args):
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / 'a.ptx'
        file.write_text('.version 9.5\n.target sm_121a\n.address_size 64\n.visible .entry k() {\n.reg .b16 %h<9>; .reg .b32 %r<9>; .reg .b64 %l<9>; .reg .b128 %q<9>; .reg .f32 %f<9>; .reg .f64 %d<9>; .reg .pred %p<9>;\n' + f'{name} {args};\nret;\n}}\n')
        return not subprocess.run([ptxas, '-arch=sm_121a', file, '-o', file.with_suffix('.o')], capture_output=True).returncode


if __name__ == '__main__':
    every = statements()
    with ThreadPoolExecutor() as pool:
        good = [name for name, ok in zip(every, pool.map(lambda x: takes(sys.argv[1], *x), every.items())) if ok]
    Path(__file__).with_name('names.txt').write_text('\n'.join(sorted(good)) + '\n')
    print(f'{len(every)} names, {len(good)} taken')
