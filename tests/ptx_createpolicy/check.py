# SPDX-License-Identifier: Apache-2.0
"""Replay every createpolicy form against a GB10 and an independent model, with faults that must show."""
import array
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import oracle  # noqa: E402

ROWS, WORDS = 65536, 38
REFUSED = (  # spellings and operands that ptxas 13.5 refuses for sm_121a, refused here by name
    ('createpolicy.fractional.L2::evict_last.b64 %0, 0.5;', 'createpolicy.fractional.L2::evict_last.L2::evict_last.b64 %0, 0.5;',
     'unsupported PTX createpolicy.fractional.L2::evict_last.L2::evict_last.b64: unsupported opcode'),
    ('createpolicy.fractional.L2::evict_last.b64 %0, 0.5;', 'createpolicy.fractional.L2::no_allocate.b64 %0, 0.5;',
     'unsupported PTX createpolicy.fractional.L2::no_allocate.b64: unsupported opcode'),
    ('createpolicy.fractional.L2::evict_last.b64 %0, 0.5;', 'createpolicy.fractional.L2::evict_last.b64 %0, 1.5;',
     'fraction outside (0, 1]'),
    ('createpolicy.fractional.L2::evict_last.b64 %0, 0.5;', 'createpolicy.fractional.L2::evict_last.b64 %0, 0f00000000;',
     'fraction outside (0, 1]'),
    ('createpolicy.range.L2::evict_last.b64 %0, [%1], 1, %2;', 'createpolicy.range.L2::evict_last.b64 %0, [%1], 8, 4;',
     'primary size above total size'),
    ('createpolicy.range.L2::evict_last.b64 %0, [%1], 1, %2;', 'createpolicy.range.L2::evict_last.b64 %0, %1, 1, %2;',
     'expected [register] address'),
)
# Changes of the emulator that must not match the GB10: the rules of libcu++'s own host encoding.
FAULTS = (
    ('exact logarithm (libcu++ host)', 'for (uint32_t step : steps) c += total >= step;',
     'for (uint32_t k = 19; k < 32; ++k) c += total > (1u << k);'),
    ('fraction times 16', 'bits<float>(fraction_bits) * 15.99f', 'bits<float>(fraction_bits) * 16.0f'),
    ('count of at least one', 'const uint64_t count = end - start < 127u ? end - start : 127u;',
     'const uint64_t count = end - start < 1u ? 1u : end - start < 127u ? end - start : 127u;'),
)


def need(condition, message):
    if not condition:
        sys.exit(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def columns(raw):
    words = array.array('Q')
    words.frombytes(raw[:ROWS * WORDS * 8])
    return [digest(words[j::WORDS].tobytes()) for j in range(WORDS)]


def compiled():
    """compiled.tsv, the GB10's words for 2,868 totals in 13 builds: exactly the totals where the two size classes
    differ change their word with the build, and the emulator must stop on exactly those."""
    lines = [line.split('\t') for line in (HERE / 'compiled.tsv').read_text().splitlines() if not line.startswith('#')]
    builds, rows = lines[0][1:], lines[1:]
    band = 0
    for total, *codes in rows:
        t = int(total, 16)
        if oracle.folded_differently(t):
            band += 1
            run_time = [c for b, c in zip(builds, codes) if b.startswith('mem') or b.endswith(('-O0', '-G'))]
            need(set(run_time) == {'R'} and len(set(codes)) > 1, (total, codes))
        else:
            need(set(codes) == {'B'}, (total, codes))
    expected = sum(r - f for f, r in zip(oracle.FOLD, oracle.RUN))
    need(band == expected == 2568, (band, expected))
    return len(rows), len(builds), band


def build(work, flags, library, emu, defines=()):
    raw, translated, report = (work / f for f in ('raw.ii', 'translated.ii', 'report.json'))
    subprocess.run([*flags, '-I', emu, '-I', emu / 'include', '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                    *defines, HERE / 'policy.cu', '-o', raw], cwd=work, check=True, timeout=120)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', translated, '--report', report, '--strict']
    subprocess.run(command, cwd=work, check=True, timeout=120)
    lowered = json.loads(report.read_text())
    exe = work / 'policy'
    subprocess.run([*flags, '-I', emu, '-I', emu / 'include', translated, library, '-o', exe], cwd=work, check=True,
                   timeout=300)
    return exe, raw, command, lowered


def run(work, exe, *args):
    (work / 'policy.bin').unlink(missing_ok=True)
    subprocess.run([exe, *args], cwd=work, check=True, timeout=300)
    return (work / 'policy.bin').read_bytes()


def main():
    gold = json.loads((HERE / 'gb10.json').read_text())
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread']
    need(gold['source'] == digest((HERE / 'policy.cu').read_bytes()), 'capture source digest mismatch')
    need(gold['compiled']['file'] == digest((HERE / 'compiled.tsv').read_bytes()), 'compiled.tsv digest mismatch')
    totals, builds, band = compiled()
    with tempfile.TemporaryDirectory(prefix='createpolicy-') as path:
        work = Path(path)
        exe, raw, command, lowered = build(work, flags, library, ROOT / 'emu')
        forms = {op for op in lowered['lowered'] if op.startswith('createpolicy.')}
        need(len(forms) == 37 and not lowered['refused'], lowered)
        normal = run(work, exe)
        # The independent model, word by word.
        words = array.array('Q')
        words.frombytes(normal)
        for i in range(ROWS):
            need(list(words[WORDS * i:WORDS * i + WORDS]) == oracle.row(i), f'row {i} differs from the model')
        literal = list(words[ROWS * WORDS:])
        need(literal == sum((oracle.literals(a) for a in oracle.ADDRESSES), []), 'literal panel differs from the model')
        # The GB10.
        need(columns(normal) == gold['normal']['columns'], 'a column differs from the GB10')
        need(digest(normal) == gold['normal']['file'], 'file differs from the GB10')
        band_stop = 'PTX createpolicy.range: on a GB10 the block size of this total depends on how ptxas compiled it'
        for args, message in ((['band'], band_stop), (['literal'], band_stop),
                              (['word'], 'PTX L2::cache_hint: unsupported cache policy')):
            stop = subprocess.run([exe, *args], cwd=work, capture_output=True, text=True, timeout=60)
            need(stop.returncode == -signal.SIGABRT and message in stop.stderr, (args, stop.returncode, stop.stderr))
        # The edges of each band: its first and last total stop, the totals just outside give the run-time class.
        edges = 0
        for f, r in zip(oracle.FOLD, oracle.RUN):
            for t, inside in ((f - 1, False), (f, f < r), (r - 1, f < r), (r, False)):
                got = subprocess.run([exe, 'band', hex(t)], cwd=work, capture_output=True, text=True, timeout=60)
                if inside:
                    need(got.returncode == -signal.SIGABRT and band_stop in got.stderr, (hex(t), got.returncode))
                else:
                    need(got.returncode == 0, (hex(t), got.returncode, got.stderr))
                    w = int(got.stdout.split()[0], 16)
                    need(w >> 56 == 0x1c and (w >> 52) & 15 == oracle.size_class(oracle.RUN, t), (hex(t), hex(w)))
                edges += 1
        # A changed statement shows in its own three columns only, as on the GB10.
        exe_m, _, _, _ = build(work, flags, library, ROOT / 'emu', ['-DMUTANT'])
        mutant = run(work, exe_m)
        need(digest(mutant) == gold['mutant']['file'], 'mutant differs from the GB10')
        changed = [j for j, (x, y) in enumerate(zip(columns(normal), columns(mutant))) if x != y]
        need(changed == gold['mutant']['changed'], changed)
        # Refused spellings, by name.
        text = raw.read_text()
        for before, after, message in REFUSED:
            need(before in text, before)
            raw.write_text(text.replace(before, after, 1))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=120)
            need(refused.returncode == 1 and message in refused.stderr, (after, refused.stderr))
        raw.write_text(text)
        # Faults in a copy of the emulator's model: each must differ from the GB10.
        shown = []
        for name, before, after in FAULTS:
            emu = work / 'emu-fault'
            shutil.rmtree(emu, ignore_errors=True)
            shutil.copytree(ROOT / 'emu', emu)
            header = emu / 'ptx_inline.h'
            source = header.read_text()
            need(source.count(before) == 1, name)
            header.write_text(source.replace(before, after))
            faulty, _, _, _ = build(work, flags, library, emu)
            got = run(work, faulty)
            rows = sum(a != b for a, b in zip(columns(got), gold['normal']['columns']))
            need(digest(got) != gold['normal']['file'] and rows, f'fault not detected: {name}')
            shown.append(f'{name} ({rows} columns)')
        # The model of #1341, which folded a literal total: the literal band case must then run, and is caught.
        shutil.rmtree(emu, ignore_errors=True)
        shutil.copytree(ROOT / 'emu', emu)
        header = emu / 'ptx_inline.h'
        source = header.read_text()
        before = 'if (c != size_class(fold_steps, total))'
        need(source.count(before) == 1, 'band stop')
        header.write_text(source.replace(before, 'if (false)'))
        faulty, _, _, _ = build(work, flags, library, emu)
        got = subprocess.run([faulty, 'literal'], cwd=work, capture_output=True, text=True, timeout=60)
        need(got.returncode == 0, 'the band fault did not change the literal case')
        shown.append('no band stop (the literal case runs)')
    print(f'{len(forms)} createpolicy spellings: {ROWS:,} rows of {WORDS} words and {len(literal)} literal words equal '
          f'to the GB10 and to the model; loads take every word. Refused: {len(REFUSED)} spellings, a register and a '
          f'literal total of the {band:,} that depend on the compilation ({totals:,} totals in {builds} GB10 builds), '
          f'{edges} band edges and a foreign word. Faults shown: mutant columns {changed}; {"; ".join(shown)}')


if __name__ == '__main__':
    main()
