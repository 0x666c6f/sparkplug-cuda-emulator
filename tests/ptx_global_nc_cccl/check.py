"""ld.global.nc in CUB's mode: every form loads input that is bound as no weight, with the bytes of a GB10; outside that mode
the same program stops at the first form. The forms, the GB10 bytes and the byte oracle are those of ptx_global_nc_displacement.

check.py CXX LIBRARY OPT [EMU]"""

import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORMS = ROOT / 'tests' / 'ptx_global_nc_displacement'
sys.path[:0] = [str(FORMS), str(ROOT / 'tools')]
import forms
import inline_ptx
from check import compare, expected  # the byte oracle and the comparison of the displacement fixture


def build(compiler, opt, lib, include, work, cccl):
    forms.generate(work / 'forms.inc')
    raw = subprocess.check_output([compiler, '-x', 'c++', '-E', '-P', '-std=c++20', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                                   *(['-DCUDA_EMU_CCCL'] if cccl else []), f'-I{include}', f'-I{include / "include"}',
                                   f'-I{work}', str(HERE / 'run.cu')], text=True)
    low, report = inline_ptx.translate(raw, strict=True)
    assert not report['refused'], report['refused']
    assert sum(n for op, n in report['lowered'].items() if op.startswith('ld.global.nc.')) == len(forms.cases()) + 1
    cpp, exe = work / 'lowered.ii', work / ('cccl' if cccl else 'plain')
    cpp.write_text(low)
    subprocess.run([compiler, '-x', 'c++-cpp-output', '-std=c++20', f'-O{opt}', cpp, '-x', 'none', lib, '-pthread', '-o', exe],
                   check=True)
    return exe


def run(compiler, lib, opt, include):
    cases = forms.cases()
    golden = (FORMS / 'gb10_golden.bin').read_bytes()
    compare(golden, expected(cases), 'independent oracle', cases)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        path = work / 'out.bin'
        exe = build(compiler, opt, lib, include, work, True)
        for order in ('ascending', 'descending', 'seeded:7'):
            proc = subprocess.run([exe, path], capture_output=True, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            assert proc.returncode == 0, (order, proc.returncode, proc.stderr[-300:])
            compare(path.read_bytes(), golden, f'CUB mode, {order}', cases)
        proc = subprocess.run([exe, path, 'misaligned'], capture_output=True)  # the exemption is of the weights only
        assert proc.returncode == -signal.SIGABRT and b'null or misaligned' in proc.stderr, proc.stderr[-300:]
        plain = build(compiler, opt, lib, include, work, False)
        proc = subprocess.run([plain, path], capture_output=True)
        assert proc.returncode == -signal.SIGABRT and b'no weight' in proc.stderr, proc.stderr[-300:]
    print(f'CUB mode: {len(cases)} forms read input that is no weight with the {len(golden):,} bytes of a GB10 in three orders; '
          'a misaligned vector still stops; outside CUB mode the first form stops as no weight')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    run(*sys.argv[1:4], Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / 'emu')
