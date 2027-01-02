# SPDX-License-Identifier: Apache-2.0
"""The 564 global cache-operator spellings with a guard predicate, a [reg+imm] address and float registers, held to
a GB10.

    check.py build CC LIBRARY OPT       the translator's spellings are those of forms.py; the refusals that stay are
                                        refused by name; comp.cu translated and run = the GB10 (gb10.json) and the
                                        model of oracle.py; the mutant changes its two records, as on the GB10; four
                                        faults (displacement dropped, guard ignored, guard inverted, float bits
                                        through an add) are each detected
    check.py installed BUILD CONFIG CC  the same source built from a relocated install = the GB10 and the model"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forms  # noqa: E402
import generate  # noqa: E402
import oracle  # noqa: E402

RECORD, SLOT = generate.RECORD, generate.SLOT
DISPLACED = '        return f\'({self.read(base, "l")} + static_cast<::uint64_t>({delta}))\'\n'
GUARD = "        self.code.append(f'if ({guard[1]}{truth}) {{')\n"
BITS = '    memcpy(result.v, ptr, Width * N);\n  } else {\n'
# Faults in a copy of the translator or of the headers: (name, file, anchor, replacement)
FAULTS = (
    ('displacement dropped', 'tools/inline_ptx.py', DISPLACED, '        return self.read(base, "l")\n'),
    ('guard ignored', 'tools/inline_ptx.py', GUARD, "        self.code.append('if (true) {')\n"),
    ('guard inverted', 'tools/inline_ptx.py', GUARD,
     "        self.code.append(f'if ({\"\" if guard[1] else \"!\"}{truth}) {{')\n"),
    ('float bits through an add', 'emu/ptx_inline.h', BITS, '    memcpy(result.v, ptr, Width * N);\n    if constexpr '
     '(std::is_floating_point_v<Reg>) for (unsigned i = 0; i < N; ++i) result.v[i] = result.v[i] + Reg(0);\n'
     '  } else {\n'),
)


def need(condition, message):
    if not condition:
        sys.exit(f'FAIL {message}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statement(op, kind, address='[%A]', guard='', inout=True):
    n = forms.shape(op)[0]
    load = op.startswith('ld.')
    place = [f'%{i}' for i in range(n)] if load else [f'%{i + 1}' for i in range(n)]
    vals = '{' + ', '.join(place) + '}' if n > 1 else place[0]
    address = address.replace('%A', f'%{n}' if load else '%0')
    text = f'{guard}{op} {vals}, {address};' if load else f'{guard}{op} {address}, {vals};'
    if guard:
        text = '{ .reg .pred q; setp.ne.u32 q, %' + str(n + 1) + ', 0; ' + text + ' }'
    if load:
        ops = ', '.join(f'"{"+" if inout else "="}{kind}"(v{i})' for i in range(n)) + ' : "l"(p)'
    else:
        ops = ' : "l"(p), ' + ', '.join(f'"{kind}"(v{i})' for i in range(n))
    ops += ', "r"(c)' if guard else ''
    return f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile({json.dumps(text)} : {ops});'


def inventory():
    t = runpy.run_path(str(ROOT / 'tools' / 'inline_ptx.py'))
    spellings = forms.spellings()
    need(len(spellings) == 564 and set(spellings) == set(t['GLOBAL_COP']), 'GLOBAL_COP differs from forms.py')

    def refused(op, source):
        try:
            t['translate'](source, True)
        except t['Refuse'] as error:
            return f'unsupported PTX {op}:' in str(error)
        return False

    count = 0
    for op in spellings:
        k = forms.natural(op)
        # Kept: other register kinds, displacements past signed 32 bits, sums and a minus sign, which ptxas refuses,
        # and a guarded load into an output that holds no value before it.
        sources = [statement(op, other) for other in forms.other_kinds(op)]
        sources += [statement(op, k, a) for a in ('[%A+0x80000000]', '[%A+-2147483649]', '[%A+4096+8]', '[%A-8]')]
        if op.startswith('ld.'):
            sources.append(statement(op, k, guard='@q ', inout=False))
        for source in sources:
            need(refused(op, source), f'not refused by name: {source}')
        count += len(sources)
    return spellings, count


def build(work, flags, library, source, include, tool=ROOT / 'tools' / 'inline_ptx.py', spare=False):
    raw, low, binary = work / 'raw.ii', work / 'low.ii', work / 'run'
    shutil.copy(HERE / 'run.cu', work)
    subprocess.run([*flags, '-I', include, '-I', include / 'include', '-x', 'c++', '-E', '-P',
                    '-DCUDA_EMULATOR_TRANSLATE_PTX', f'-DCOMP="{source.name}"', work / 'run.cu', '-o', raw],
                   cwd=work, check=True, timeout=300)
    subprocess.run([sys.executable, '-IB', tool, raw, '-o', low, '--strict'], cwd=work, check=True, timeout=300)
    subprocess.run([*flags, '-I', include, '-I', include / 'include', low, library, '-o', binary], cwd=work,
                   check=True, timeout=900)
    (work / 'comp.bin').unlink(missing_ok=True)
    ran = subprocess.run([binary, *(['spare'] if spare else [])], cwd=work, timeout=300, capture_output=True, text=True)
    if ran.returncode == 0:
        return (work / 'comp.bin').read_bytes()
    said = (ran.stdout + ran.stderr).strip().splitlines()
    return f'exit {ran.returncode}' + (f': {said[-1][:80]}' if said else '')


def flags_for(cc, opt):
    return [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
            '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread']


def sources(gold, work):
    for name, extra in (('comp.cu', []), ('mutant.cu', ['mutant'])):
        subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / name, *extra], check=True, timeout=120)
        need(sha((work / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
    need(sha((HERE / 'run.cu').read_bytes()) == gold['sources']['run.cu'], 'run.cu differs from the GB10 source')


def rows(a, b):
    return [j for j in range(len(a) // RECORD) if a[RECORD * j:RECORD * (j + 1)] != b[RECORD * j:RECORD * (j + 1)]]


def build_mode(cc, library, opt):
    gold = json.loads((HERE / 'gb10.json').read_text())
    spellings, kept = inventory()
    library, flags = str(Path(library).resolve()), flags_for(cc, opt)
    with tempfile.TemporaryDirectory(prefix='cop-compositions-') as path:
        work = Path(path)
        sources(gold, work)
        normal = build(work, flags, library, work / 'comp.cu', ROOT / 'emu')
        need(isinstance(normal, bytes), f'the emulator stopped: {normal}')
        need(normal == oracle.records(spellings), 'a record differs from the independent model')
        need(sha(normal) == gold['normal'], 'records differ from the GB10')
        mutant = build(work, flags, library, work / 'mutant.cu', ROOT / 'emu')
        need(isinstance(mutant, bytes) and sha(mutant) == gold['mutant'], 'mutant records differ from the GB10')
        need(mutant == oracle.records(spellings, mutant=True), 'a mutant record differs from the independent model')
        need(rows(normal, mutant) == sorted(generate.mutants(spellings)), rows(normal, mutant))
        shown = []
        for name, file, anchor, wrong in FAULTS:
            faulty = work / f'fault-{len(shown)}'
            for part in ('emu', 'tools'):
                shutil.copytree(ROOT / part, faulty / part)
            target = faulty / file
            text = target.read_text()
            need(text.count(anchor) >= 1, f'fault anchor for {name}')
            target.write_text(text.replace(anchor, wrong))
            bad = build(work, flags, library, work / 'comp.cu', faulty / 'emu', faulty / 'tools' / 'inline_ptx.py',
                        spare='guard' in name)
            if isinstance(bad, bytes):
                changed = rows(normal, bad)
                need(changed, f'the {name} fault was not detected')
                shown.append(f'{name}: {len(changed)} records')
            else:
                shown.append(f'{name}: the run stops ({bad})')
    print(f'{len(spellings)} global cache-operator spellings in 5 compositions: {len(normal):,} bytes equal to the '
          f'GB10 and to the model; {kept:,} other forms refused by name; mutant: records {rows(normal, mutant)} '
          f'only; faults: {"; ".join(shown)}')


def installed_mode(build_dir, config, cc):
    gold = json.loads((HERE / 'gb10.json').read_text())
    spellings = forms.spellings()
    with tempfile.TemporaryDirectory(prefix='cop-compositions-installed-') as path:
        work = Path(path)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build_dir, '--config', config or 'Release', '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        headers = list(package.rglob('ptx_inline.h'))
        need(len(archives) == len(headers) == 1, 'the install has one library and one ptx_inline.h')
        sources(gold, work)
        data = build(work, flags_for(cc, '2'), archives[0], work / 'comp.cu', headers[0].parent)
        need(isinstance(data, bytes), f'installed: the emulator stopped: {data}')
        need(data == oracle.records(spellings), 'installed: a record differs from the independent model')
        need(sha(data) == gold['normal'], 'installed: records differ from the GB10')
    print(f'{len(spellings)} global cache-operator spellings in 5 compositions from the relocated install equal to '
          'the GB10 and to the model')


def main():
    if len(sys.argv) == 5 and sys.argv[1] == 'build':
        build_mode(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == 'installed':
        installed_mode(*sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    os.environ.pop('CUDA_EMU_BLOCK_ORDER', None)
    main()
