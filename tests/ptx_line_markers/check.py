# SPDX-License-Identifier: Apache-2.0
"""Lines and file names in a kernel after tools/inline_ptx.py on g++ -E output with line markers, against GPU job 2398."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())


def need(ok, message):
    if not ok:
        sys.exit(message)


def run(work, *command, **kw):
    return subprocess.run(command, cwd=work, check=True, timeout=240, **kw)


def build(work, flags, library, name, keep_lines=True, restated=True):
    """Preprocess with or without -P, translate, compile, run. Returns (lines, files, report)."""
    raw, translated, report = (work / (name + s) for s in ('.raw.ii', '.ii', '.json'))
    run(work, *flags, '-isystem', HERE / 'include', '-x', 'c++', '-E', *([] if keep_lines else ['-P']),
        '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'kernel.cu', '-o', raw)
    run(work, sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', translated, '--report', report, '--strict')
    if not restated:
        # Mutation: drop the line marker the translator writes after a statement that held markers.
        text = translated.read_text()
        text, n = re.subn(r'(while \(false\)\n)# \d+ "[^"\n]*"(?: \d)*\n', r'\1', text)
        need(n, 'no restated marker to drop')
        translated.write_text(text)
    exe = work / name
    run(work, *flags, translated, library, '-o', exe)
    words = run(work, exe, capture_output=True, text=True).stdout.split()
    return [int(w) for w in words[:6]], words[6:], json.loads(report.read_text())


def main():
    what, cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    for name, digest in GOLD['source'].items():
        need(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name + ' differs from the source run on the GB10')
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        lines, files, report = build(work, flags, library, 'marked')
        need(report == {'lowered': {'add.u32': 2}, 'refused': {}}, report)
        flat_lines, flat_files, _ = build(work, flags, library, 'flat', keep_lines=False)
        if what == 'line':
            need(lines == GOLD['lines'], f'lines {lines}, GB10 {GOLD["lines"]}')
            need(flat_lines != GOLD['lines'], 'control: -P output should give the lines of the .ii file')
            cut_lines, _, _ = build(work, flags, library, 'cut', restated=False)
            wrong = [i for i, (a, b) in enumerate(zip(cut_lines, GOLD['lines'])) if a != b]
            need(wrong == GOLD['without_restated_marker'], f'mutation changed {wrong}, expected {GOLD["without_restated_marker"]}')
            print(f'lines {lines} match the GB10; -P gives {flat_lines}; without the restated marker lines {wrong} change')
        else:
            need(files == GOLD['files'], f'files {files}, GB10 {GOLD["files"]}')
            need(flat_files != GOLD['files'], 'control: -P output should give the .ii file name')
            print(f'files {files} match the GB10; -P gives {flat_files}')


if __name__ == '__main__':
    main()
