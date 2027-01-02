# SPDX-License-Identifier: Apache-2.0
"""Loops that wait, by ordered loads and by atomics that change nothing, from inline PTX. README.md says what each part holds.

check.py replay|never|faults CXX LIBRARY OPT"""
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORMS = range(8)
ORDERS = ('legacy', 'descending', 'interleaved:3')
CPU = 20        # seconds of a processor for one run: a run that ends takes a small part of one; a load does not change it
FAULT_CPU = 5   # a fault spins until it is stopped: five seconds tell it from a run that ends
# Without the turn that a waiting load gives (emu::polled), warp 1 never sets the word: the faults take the calls out again
FAULTS = {
    'ordered load without a turn': ('emu/ptx_mem_order.h', '  polled_value(ptr, bits_val);', '', (0, 1, 2, 3)),
    'atom without a turn': ('emu/ptx_atom_scalar.h', '::emu::polled(uint64_t(uintptr_t(ptr)), uint64_t(old)); return old;', 'return old;', (4, 5, 7)),
    'failed cas without a turn': ('emu/ptx_atom_scalar.h', '    ::emu::polled(uint64_t(uintptr_t(ptr)), uint64_t(expected));', '    (void)0;', (6,)),
}


def limit(cpu=CPU):
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def build(work, emu):
    cxx, library, opt = sys.argv[2:5]
    flags = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{emu}', f'-I{emu / "include"}', '-include', 'nvcc.h']
    work.mkdir()
    subprocess.run([cxx, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'spin.cu', '-o', work / 'in.ii'], check=True)
    subprocess.run([sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', work / 'in.ii', '-o', work / 'out.ii', '--strict'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([cxx, *flags, f'-O{opt}', '-c', work / 'out.ii', '-o', work / 'one.o'], check=True)
    subprocess.run([cxx, '-pthread', work / 'one.o', Path(library).resolve(), '-o', work / 'spin'], check=True)
    return work / 'spin'


def run(program, form, *more, order='legacy', cpu=CPU):
    return subprocess.run([program, str(form), *more], capture_output=True, text=True, preexec_fn=lambda: limit(cpu), timeout=600,
                          env={**os.environ, 'CUDA_EMU_WARP_ORDER': order})


def main(work):
    mode = sys.argv[1]
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    assert sorted(gb10) == [str(f) for f in FORMS] and set(gb10.values()) == {'42'}, gb10
    if mode == 'replay':
        spin = build(work / 'plain', ROOT / 'emu')
        for order in ORDERS:
            for form in FORMS:
                p = run(spin, form, order=order)
                assert p.returncode == 0 and p.stdout.strip() == gb10[str(form)], (order, form, p.returncode, p.stdout, p.stderr[-300:])
        print(f'{len(FORMS)} forms that wait, {len(ORDERS)} orders of the warps: each ends with the {gb10["0"]} of the GB10')
    elif mode == 'never':
        spin = build(work / 'plain', ROOT / 'emu')
        for form in (0, 4):   # one load, one atom: nobody sets the word, so the wait has to stop, by a count of turns and not by the time
            p = run(spin, form, 'never')
            assert p.returncode == -signal.SIGABRT and 'what they wait for never comes' in p.stderr, (form, p.returncode, p.stderr[-300:])
        print('a wait for a word that nobody sets stops, by a load and by an atom, with the reason')
    elif mode == 'faults':
        for name, (file, old, new, forms) in FAULTS.items():
            emu = work / name.replace(' ', '_') / 'emu'
            shutil.copytree(ROOT / 'emu', emu)
            text = (emu / Path(file).name).read_text()
            assert text.count(old) == 1, (name, text.count(old))
            (emu / Path(file).name).write_text(text.replace(old, new))
            spin = build(emu.parent / 'build', emu)
            for form in forms:
                p = run(spin, form, cpu=FAULT_CPU)
                assert p.returncode in (-signal.SIGXCPU, -signal.SIGKILL) and not p.stdout, (name, form, p.returncode, p.stdout, p.stderr[-200:])  # the limit of processor time, never an end
            print(f'{name}: forms {list(forms)} do not end (stopped after {FAULT_CPU} s of a processor)')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
