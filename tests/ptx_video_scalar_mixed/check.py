# SPDX-License-Identifier: Apache-2.0
"""Replay scalar vadd, vsub, vabsdiff, vmin and vmax with mixed operand types, with and without .sat, through
tools/inline_ptx.py against GB10 jobs 3650 and 3652 (gb10.json)."""
import array
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import generate  # noqa: E402
import oracle  # noqa: E402

GOLD = json.loads((HERE / 'gb10.json').read_text())
ROWS = 16384
# Wrong sources, never a wrong expectation: three .sat controls, a destination-signedness control, three operand-signedness
# controls and three operation controls. Counts are of the 16,384 rows.
MUTANTS = {
    'vadd.s32.u32.s32.sat as vadd.s32.u32.s32': ('"vadd.s32.u32.s32.sat ', '"vadd.s32.u32.s32 '),
    'vsub.s32.s32.u32.sat as vsub.s32.s32.u32': ('"vsub.s32.s32.u32.sat ', '"vsub.s32.s32.u32 '),
    'vmin.u32.s32.s32.sat as vmin.s32.s32.u32.sat': ('"vmin.u32.s32.s32.sat ', '"vmin.s32.s32.u32.sat '),
    'vabsdiff.s32.u32.u32.sat as vabsdiff.s32.u32.u32': ('"vabsdiff.s32.u32.u32.sat ', '"vabsdiff.s32.u32.u32 '),
    'vadd.s32.s32.u32.sat as vadd.s32.u32.u32.sat': ('"vadd.s32.s32.u32.sat ', '"vadd.s32.u32.u32.sat '),
    'vmax.s32.u32.s32 as vmax.s32.u32.u32': ('"vmax.s32.u32.s32 ', '"vmax.s32.u32.u32 '),
    'vmin.u32.u32.s32 as vmin.u32.s32.u32': ('"vmin.u32.u32.s32 ', '"vmin.u32.s32.u32 '),
    'vsub.s32.u32.u32 as vadd.s32.u32.u32': ('"vsub.s32.u32.u32 ', '"vadd.s32.u32.u32 '),
    'vmax.u32.s32.u32.sat as vmin.u32.s32.u32.sat': ('"vmax.u32.s32.u32.sat ', '"vmin.u32.s32.u32.sat '),
    'vabsdiff.s32.s32.u32 as vsub.s32.s32.u32': ('"vabsdiff.s32.s32.u32 ', '"vsub.s32.s32.u32 '),
}
RULES = {'no-sat': 168266, 'sat-other-sign': 226236, 'a-unsigned': 146397, 'b-unsigned': 136393}
# The 5 forms a GB10 does not give by the PTX ISA rule stay refused, as does a spelling ptxas rejects.
REFUSED = json.loads((HERE / 'refused.json').read_text())
INVALID = {'vadd on u16': ('"vadd.s32.u32.s32 ', '"vadd.u16.u16.s32 ')}


def need(ok, message):
    if not ok:
        sys.exit(message)


def run(work, *command, **kw):
    return subprocess.run(command, cwd=work, check=True, timeout=240, **kw)


def translate(work, flags, name, code, **kw):
    source, raw, translated, report = (work / (name + s) for s in ('.cu', '.raw.ii', '.ii', '.json'))
    source.write_text(code)
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', translated, '--report', report, '--strict']
    return subprocess.run(command, cwd=work, timeout=240, **kw), translated, report


def build(work, flags, library, name, text):
    done, translated, report = translate(work, flags, name, text)
    need(done.returncode == 0, name + ': translation failed')
    exe = work / name
    run(work, *flags, translated, library, '-o', exe)
    out = work / (name + '.bin')
    run(work, exe, out)
    words = array.array('I')
    words.frombytes(out.read_bytes())
    return words, json.loads(report.read_text())


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    cases = list(generate.forms())
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        source = work / 'video_scalar_mixed.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['video_scalar_mixed.cu'], 'generated source differs from the captured one')
        words, report = build(work, flags, library, 'video', text)
        forms = dict.fromkeys(cases, 1)
        need(report == {'lowered': forms, 'refused': {}}, report)
        need(hashlib.sha256(words.tobytes()).hexdigest() == GOLD['sha256']['video_scalar_mixed.out'], 'emulator differs from the GB10 words')
        inputs, outputs = words[:3 * ROWS], words[3 * ROWS:]
        need(outputs == oracle.expected(inputs), 'GB10 words differ from the exact integer rule')
        for rule, count in RULES.items():
            wrong = sum(a != b for a, b in zip(outputs, oracle.expected(inputs, rule)))
            need(wrong == count, f'rule {rule}: {wrong} words differ, expected {count}')
        # Each wrong source changes one form (one column), so all of them go into one build and each column is counted.
        mutated = text
        for name, (old, new) in MUTANTS.items():
            need(mutated.count(old) == 1, 'cannot locate ' + old)
            mutated = mutated.replace(old, new)
        mutant, _ = build(work, flags, library, 'mutant', mutated)
        n = len(cases)
        need(len(mutant) == len(words), 'mutant output size')
        changed = {}
        for name in MUTANTS:
            j = cases.index(name.split(' as ')[0])
            changed[name] = sum(words[3 * ROWS + i * n + j] != mutant[3 * ROWS + i * n + j] for i in range(ROWS))
        untouched = set(range(n)) - {cases.index(name.split(' as ')[0]) for name in MUTANTS}
        need(all(words[3 * ROWS + i * n + j] == mutant[3 * ROWS + i * n + j] for i in range(ROWS) for j in untouched),
             'a wrong source changed another form')
        print(json.dumps(changed))
        need(all(changed.values()) and changed == GOLD['mutants'], f'mutants {changed}, expected {GOLD["mutants"]}')
        sys.path.insert(0, str(ROOT / 'tools'))
        import inline_ptx  # noqa: E402
        need(sorted(inline_ptx.VIDEO_SCALAR_MIXED_REFUSED) == sorted(REFUSED), 'translator and refused.json disagree')
        # Each refused form on a statement of its own: reported as refused, and rejected under --strict.
        for op in REFUSED:
            stmt = ('cuda_emu_ptx_translation_required\n'
                    f'cuda_emu_ptx_asm volatile("{op} %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));')
            code, report = inline_ptx.translate(stmt)
            need(not report['lowered'] and dict(report['refused']) == {op: 1}, (op, report))
            try:
                inline_ptx.translate(stmt, strict=True)
            except inline_ptx.Refuse:
                pass
            else:
                need(False, op + ' was lowered under --strict')
        for name, (old, new) in INVALID.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            done, _, _ = translate(work, flags, 'invalid', text.replace(old, new), capture_output=True, text=True)
            need(done.returncode == 1 and 'unsupported PTX ' + new.strip('" ') in done.stderr, (name, done.stderr[-300:]))
    print(f'{len(forms)} forms match GB10 and the exact rules on {ROWS} rows; '
          f'{len(RULES)} wrong rules and {len(MUTANTS)} wrong sources rejected; {len(INVALID)} invalid spelling and {len(REFUSED)} non-PTX-ISA forms refused')


if __name__ == '__main__':
    main()
