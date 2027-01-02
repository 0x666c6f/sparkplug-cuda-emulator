# SPDX-License-Identifier: Apache-2.0
"""The inline PTX of CUDA 13.5's 36 DPX intrinsics, through tools/inline_ptx.py --strict, against the GB10 of gb10_replay_source.

python3 -IB check.py CXX LIBRARY OPT               the forms of forms.txt, on the 2,048 inputs of tests/gb10_replay/source, give the
                                                  digests that a GB10 gave for the same intrinsics (golden.txt), and the controls are found
python3 -IB check.py header CUDA_INCLUDE          forms.txt is what crt/device_functions.hpp of that include directory has
CUDA_EMU_CUDA_INCLUDE=DIR makes the first do the second as well. Without it the header is not read, and the test says so."""
import array
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'tests' / 'gb10_replay' / 'source'
sys.path.insert(0, str(HERE))
import forms  # noqa: E402

FORMS = forms.parse(HERE / 'forms.txt')
THREADS = 2048
# Wrong PTX in one form: the declarations that must then differ from the GB10.
SOURCE_FAULTS = {
    'max as min': ('__vimax3_s32', 'max.s32 d, t1, c', 'min.s32 d, t1, c', {'__vimax3_s32'}),
    'ge as gt': ('__vibmax_s32', 'setp.ge.s32', 'setp.gt.s32', {'__vibmax_s32'}),
    'no relu': ('__vimax_s16x2_relu', 'max.s16x2.relu', 'max.s16x2', {'__vimax_s16x2_relu'}),
    'u16x2 as s16x2': ('__vimax3_u16x2', 'max.u16x2 d', 'max.s16x2 d', {'__vimax3_u16x2'}),
    'add as sub': ('__viaddmax_s32', 'add.s32', 'sub.s32', {'__viaddmax_s32'}),
    'halves exchanged': ('__vibmin_u16x2', 'selp.b32 ph, 1, 0, pu; selp.b32 pl, 1, 0, pv', 'selp.b32 ph, 1, 0, pv; selp.b32 pl, 1, 0, pu', {'__vibmin_u16x2'}),
}
# A predicate that nothing sets is refused, never read as false.
REFUSED = ('__vibmax_s16x2', 'setp.eq.s16 pv, rs0, rs2', 'setp.eq.s16 pu, rs0, rs2', 'expected initialized p register, got pv')
# The translator with the spelling of CUDA's header (op.s32.relu, op.s16x2.relu) and no clamp.
TRANSLATOR_FAULT = ("                    table[spelling] = kind, w, op, True, True",
                    "                    table[spelling] = kind, w, op, True, spelling.startswith(op + '.relu')")
RELU = {n for n in FORMS if n.endswith('_relu')}


def need(ok, message):
    if not ok:
        sys.exit(message)


def golden():
    """name -> (GB10 digest, declaration, number) of golden.txt"""
    rows = {}
    for line in (SOURCE / 'golden.txt').read_text().splitlines():
        digest, rest = line.split(' ', 1)
        declaration, number = rest.rsplit(' ', 1)
        name = declaration.split('(')[0]
        if name in FORMS:
            need(name not in rows, f'golden.txt: {name} twice')
            rows[name] = (digest, declaration, int(number))
    need(sorted(rows) == sorted(FORMS), f'golden.txt lacks {sorted(set(FORMS) - set(rows))}')
    return rows


def inputs():
    """the input words of the GB10 capture, from capture.py, which works them out on its own"""
    sys.path.insert(0, str(SOURCE))
    import capture
    need(capture.THREADS == THREADS, 'gb10_replay_source has another number of threads')
    return capture.inputs()


def program(table, rows):
    """C++ with one function for each form, and a main() that writes its columns for each thread, as kernel.cu does"""
    functions, calls = [], []
    for k, (name, form) in enumerate(sorted(table.items())):
        outs, ins, _ = form
        declaration = rows[name][1]
        kind = 'int' if declaration.split('(', 1)[1].startswith('const int') else 'unsigned int'
        params = ', '.join(f'const {kind} {i}' for i in ins)
        flags = [o for o in outs if o != 'd']
        pointers = ''.join(f', bool* const {f}_out' for f in flags)
        functions.append(f'static inline {kind} dpx{k}({params}{pointers}) {{\n  {kind} d; unsigned int {", ".join(flags) or "unused"};\n  '
                         f'{forms.render(form)}\n' + ''.join(f'  *{f}_out = (bool){f};\n' for f in flags) + '  return d;\n}')
        args = ', '.join(f'({kind})in[4 * t + {j}]' for j in range(len(ins)))
        first, second = (['&first', '&second'][:len(flags)] + ['', ''])[:2]
        extra = ''.join(', ' + x for x in (first, second) if x)
        calls.append(f'  for (int t = 0; t < {THREADS}; t++) {{ bool first = false, second = false; const {kind} r = dpx{k}({args}{extra}); '
                     f'out[{2 * k} * {THREADS} + t] = (unsigned int)r; out[{2 * k + 1} * {THREADS} + t] = '
                     f'(unsigned long long)first << 32 | (unsigned long long)second << 33; }}')
    return ('#include "ptx_traps.h"\n#include <stdio.h>\n\n' + '\n\n'.join(functions) + f'\n\nstatic unsigned long long in[4 * {THREADS}], out[{2 * len(table)} * {THREADS}];\n'
            'int main(int, char** argv) {\n  FILE* f = fopen(argv[1], "rb");\n  if (!f || fread(in, 1, sizeof in, f) != sizeof in) return 2;\n  fclose(f);\n'
            + '\n'.join(calls) + '\n  f = fopen(argv[2], "wb");\n  return !f || fwrite(out, 1, sizeof out, f) != sizeof out || fclose(f);\n}\n')


def translate(work, flags, code, translator):
    source, raw, done, report = (work / n for n in ('dpx.cpp', 'raw.ii', 'out.ii', 'report.json'))
    work.mkdir()
    source.write_text(code)
    subprocess.run([*flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw], check=True, timeout=300)
    p = subprocess.run([sys.executable, '-IB', translator, raw, '-o', done, '--report', report, '--strict'], capture_output=True, text=True, timeout=300)
    return p, done, report


def run(work, flags, library, code, translator, given):
    """name -> (result column, flag column) and the translator's report"""
    p, done, report = translate(work, flags, code, translator)
    need(p.returncode == 0, f'{work.name}: translation failed: {p.stderr[-500:]}')
    subprocess.run([*flags, done, library, '-o', work / 'dpx'], check=True, timeout=300)
    subprocess.run([work / 'dpx', given, work / 'out.bin'], check=True, timeout=120)
    words = array.array('Q', (work / 'out.bin').read_bytes())
    columns = {name: (words[2 * k * THREADS:(2 * k + 1) * THREADS], words[(2 * k + 1) * THREADS:(2 * k + 2) * THREADS]) for k, name in enumerate(sorted(FORMS))}
    return columns, json.loads(report.read_text())


def differing(columns, rows):
    """the names whose digest, as replay.py takes it of their columns, is not the GB10's"""
    bad = set()
    for name, (result, flag) in columns.items():
        words = result + flag if len(FORMS[name][0]) > 1 else result
        bad |= {name} if hashlib.sha256(words.tobytes()).hexdigest() != rows[name][0] else set()
    return bad


def header(include):
    path = Path(include) / 'crt' / 'device_functions.hpp'
    need(path.is_file(), f'{path}: no such header')
    try:
        found = forms.normalize(path.read_text())
    except ValueError as e:
        sys.exit(f'{path}: {e}')
    need(found == FORMS, 'forms.txt is not what the header has: ' + ', '.join(sorted(n for n in set(found) | set(FORMS) if found.get(n) != FORMS.get(n))))
    text = path.read_text()
    for old, new in (('setp.ge.s32', 'setp.gt.s32'), ('max.u16x2 %0, t1, %3', 'max.s16x2 %0, t1, %3'), ('"=r"(predicate_local_hi),"=r"(predicate_local_lo)', '"=r"(predicate_local_lo),"=r"(predicate_local_hi)')):
        need(text.count(old) >= 1 and forms.normalize(text.replace(old, new, 1)) != FORMS, f'a header with {new} for {old} is not told apart')
    return f'forms.txt is the {len(found)} DPX statements of {path.name} of that toolkit'


def main():
    if len(sys.argv) == 3 and sys.argv[1] == 'header':
        print(header(sys.argv[2]))
        return
    cc, library, opt = sys.argv[1:]
    include = os.environ.get('CUDA_EMU_CUDA_INCLUDE')
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off',
             '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    rows = golden()
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        given = work / 'input.bin'
        given.write_bytes(inputs())
        translator = ROOT / 'tools' / 'inline_ptx.py'
        mutant = work / 'mutant_inline_ptx.py'
        text = translator.read_text()
        need(text.count(TRANSLATOR_FAULT[0]) == 1, 'cannot locate the translator fault')
        mutant.write_text(text.replace(*TRANSLATOR_FAULT))
        jobs = {'forms': (FORMS, translator), 'translator without relu': (FORMS, mutant)}
        for what, (name, old, new, _) in SOURCE_FAULTS.items():
            outs, ins, ptx = FORMS[name]
            need(ptx.count(old) == 1, f'{what}: cannot locate {old}')
            jobs[what] = ({**FORMS, name: (outs, ins, ptx.replace(old, new))}, translator)
        with concurrent.futures.ThreadPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as pool:
            done = {what: pool.submit(run, work / f'job{k}', flags, library, program(table, rows), used, given) for k, (what, (table, used)) in enumerate(jobs.items())}
            results = {what: future.result() for what, future in done.items()}
        columns, report = results.pop('forms')
        instructions = sum(1 for _, _, ptx in FORMS.values() for s in ptx.split(';') if s.strip() and not s.strip().startswith('.reg'))
        need(report.get('refused') == {} and sum(report.get('lowered', {}).values()) == instructions, f'translator report: {report}, expected {instructions} lowered')
        bad = differing(columns, rows)
        need(not bad, f'{len(bad)} of {len(FORMS)} differ from the GB10: {sorted(bad)}')
        for what, (_, _, _, expected) in SOURCE_FAULTS.items():
            got = differing(results[what][0], rows)
            need(got == expected, f'source fault {what}: {sorted(got)} differ, expected {sorted(expected)}')
        got = differing(results['translator without relu'][0], rows)
        need(got == RELU, f'translator fault: {sorted(got)} differ, expected the {len(RELU)} relu forms')
        name, old, new, says = REFUSED
        outs, ins, ptx = FORMS[name]
        need(ptx.count(old) == 1, f'cannot locate {old}')
        p, _, _ = translate(work / 'refused', flags, program({**FORMS, name: (outs, ins, ptx.replace(old, new))}, rows), translator)
        need(p.returncode != 0 and says in p.stderr, f'an unset predicate was not refused: {p.stderr[-300:]}')
        skipped = subprocess.run([*flags, '-c', work / 'job0' / 'raw.ii', '-o', work / 'skipped.o'], capture_output=True, text=True, timeout=300)
        need(skipped.returncode != 0 and 'cuda_emu_ptx_translation_required' in skipped.stderr, 'untranslated asm compiled')
    print(f'{len(FORMS)} DPX forms of CUDA 13.5 give the GB10 digests of golden.txt on {THREADS} threads; {len(SOURCE_FAULTS)} wrong sources and a translator '
          f'without the relu clamp ({len(RELU)} forms) found; an unset predicate refused; untranslated asm stopped')
    print(header(include) if include else 'CUDA_EMU_CUDA_INCLUDE is not set: forms.txt was not compared with a toolkit header')


if __name__ == '__main__':
    main()
