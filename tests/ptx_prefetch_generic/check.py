#!/usr/bin/env python3
"""Generic and .local prefetch and prefetchu.L1 through the translator, against GB10 gate job 2727 (gb10.txt).

check.py SPELLING CXX LIBRARY OPT, SPELLING 0-7 as probe.cu numbers them. The spelling's own runs must give the GB10's
line where the GB10 ran on, and stop with a diagnostic where it faulted. Controls: the look-alikes ptxas 13.5 refuses
stay refused by name, and a copy of the translator with a wrong lowering (a hint that reads its byte, or a valid_addr
form without its check) must fail the same comparison."""
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPELLINGS = ('prefetch.L1', 'prefetch.L2', 'prefetch.L2::evict_last', 'prefetch.L2::evict_normal',
             'prefetch.L1::32B.valid_addr', 'prefetchu.L1', 'prefetch.local.L1', 'prefetch.local.L2')
ADDRESSES = ('global', 'shared', 'local', 'null', 'unmapped')
LOCAL_ADDRESSES = ('local', 'zero', 'far')
# ptxas 13.5 refuses these for sm_121a; each must stop by name.
REFUSED = ('prefetch.shared.L1', 'prefetch.const.L2', 'prefetch.param.L1', 'prefetch.L2::evict_first',
           'prefetchu.L2', 'prefetchu.global.L1', 'prefetch.local.L1::32B.valid_addr', 'prefetch.L3')
# A wrong lowering: a hint that reads the byte it names. On null and unmapped addresses it must not give the GB10's line.
FAULT = ("            self.code.append(f'static_cast<void>({self.address(args[0], \"l\")});')",
         "            self.code.append(f'static_cast<void>(*reinterpret_cast<const volatile unsigned char*>({self.address(args[0], \"l\")}));')")
# For the valid_addr form, a wrong lowering that drops its check: it must run on where the GB10 faulted.
FAULT_VALID = ("            self.code.append(f'if (!{ns}address<", "            self.code.append(f'if (false && !{ns}address<")


def need(condition, message):
    if not condition:
        sys.exit(message)


def gb10():
    out = {}
    for line in (HERE / 'gb10.txt').read_text().splitlines():
        if line.startswith('spelling='):
            kv = dict(t.split('=', 1) for t in line.split())
            out[(kv['spelling'], kv['address'])] = (kv, line)
    return out


def build(work, flags, library, tool, name):
    raw, translated, binary = work / f'{name}.ii', work / f'{name}.translated.ii', work / name
    subprocess.run([*flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'probe.cu', '-o', raw],
                   check=True, timeout=300)
    subprocess.run([sys.executable, '-IB', tool, raw, '-o', translated, '--strict'], check=True, timeout=300)
    subprocess.run([*flags, translated, library, '-o', binary], check=True, timeout=900)
    return binary


def runs(binary, s):
    got = {}
    for address in (LOCAL_ADDRESSES if s >= 6 else ADDRESSES):
        proc = subprocess.run([binary, str(s), address], capture_output=True, text=True, timeout=120)
        got[address] = proc
    return got


def agrees(ref, proc):
    kv, line = ref
    if kv['error'] == '0':
        return proc.returncode == 0 and proc.stdout.strip() == line
    return proc.returncode != 0 and 'not a bound global address' in proc.stderr and not proc.stdout.strip()


def main():
    s, cc, library, opt = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    spelling, table = SPELLINGS[s], gb10()
    need(len(table) == 36, f'expected 36 GB10 lines, got {len(table)}')
    # What the GB10 did, stated: only the generic valid_addr form faults, 717 on shared and local, 700 elsewhere.
    for (sp, address), (kv, _) in table.items():
        want = {'shared': '717', 'local': '717', 'null': '700', 'unmapped': '700'}.get(address, '0') if sp.endswith('valid_addr') else '0'
        need(kv['error'] == want and kv['stores'] == ('1' if want == '0' else '0'), f'GB10 {sp} {address}: unexpected record')
    tool = ROOT / 'tools' / 'inline_ptx.py'
    translator = runpy.run_path(str(tool))
    statement = lambda op: f'cuda_emu_ptx_asm volatile("{op} [%0];" :: "l"(p) : "memory");'
    translator['translate'](statement(spelling), True)
    for op in REFUSED:
        try:
            translator['translate'](statement(op), True)
            sys.exit(f'{op} was taken')
        except translator['Refuse'] as error:
            need(f'unsupported PTX {op}:' in str(error), str(error))
    with tempfile.TemporaryDirectory(prefix='ptx-prefetch-generic-') as path:
        work = Path(path)
        got = runs(build(work, flags, library, tool, 'probe'), s)
        for address, proc in got.items():
            ref = table[(spelling, address)]
            need(agrees(ref, proc), f'{spelling} {address}: rc={proc.returncode} {proc.stdout.strip()!r} '
                                    f'{proc.stderr.strip()[:120]!r} differs from GB10 {ref[1]!r}')
        fault = FAULT_VALID if spelling.endswith('valid_addr') else FAULT
        faulty = work / 'inline_ptx_fault.py'
        source = tool.read_text()
        need(source.count(fault[0]) == 1, 'fault anchor')
        faulty.write_text(source.replace(fault[0], fault[1]))
        wrong = runs(build(work, flags, library, faulty, 'wrong'), s)
        caught = sum(not agrees(table[(spelling, a)], p) for a, p in wrong.items())
        need(caught, f'{spelling}: the wrong lowering was not detected')
    print(f'PASS: {spelling}: {len(got)} address kinds equal to GB10 gate job 2727; {len(REFUSED)} refused look-alikes '
          f'stop by name; a wrong lowering changes {caught} run(s)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
