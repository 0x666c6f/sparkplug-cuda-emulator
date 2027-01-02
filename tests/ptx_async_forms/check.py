"""st.async and red.async in the spellings of forms.cu through tools/inline_ptx.py, against the digests of a GB10 (gb10.txt). README.md says what each part holds.

check.py global|cluster|faults|defects CXX OPT LIBRARY, or check.py digests OUT"""
import hashlib
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-DCUDA_EMU_ATOMICS', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
SOURCE = (HERE / 'forms.cu').read_text()
NAMES = {part: re.search(r'k' + part.title() + r'Names\[\] = \{([^}]*)\}', SOURCE)[1].replace('"', '').split(', ') for part in ('global', 'cluster')}
SIZE = {'global': 2048, 'cluster': 2048}
# Each changes the PTX of one case, in the C++ before the translator. Only the digest of that case differs.
FAULTS = [('global', 'red.async.mmio.release.sys.add.s64', 'asm volatile("red.async.mmio.release.sys.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d)',
           'asm volatile("red.async.mmio.release.sys.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d + 1)'),
          ('global', 'st.async.release.gpu.global.s16', 'asm volatile("st.async.release.gpu.global.s16 [%0], %1;" : : "l"(o + t * 2)', 'asm volatile("st.async.release.gpu.global.s16 [%0], %1;" : : "l"(o + (t ^ 1) * 2)'),
          ('cluster', 'st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.b64', 'st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.b64 [%0], {%1, %2}', 'st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.b64 [%0], {%2, %1}'),
          ('cluster', 'red.async.relaxed.cluster.mbarrier::complete_tx::bytes.max.s32', 'red.async.relaxed.cluster.mbarrier::complete_tx::bytes.max.s32 [%0]', 'red.async.relaxed.cluster.mbarrier::complete_tx::bytes.max.u32 [%0]')]


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=600, **more)


def built(work, name, changes=()):
    cxx, opt, *libraries = sys.argv[2:]
    raw, low = work / f'{name}.raw.ii', work / f'{name}.ii'
    run(cxx, *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'forms.cu', '-o', raw, check=True)
    text = raw.read_text()
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    raw.write_text(text)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', check=True)
    run(cxx, *FLAGS, f'-O{opt}', '-c', low, '-o', work / f'{name}.o', check=True)
    run(cxx, '-pthread', work / f'{name}.o', *(Path(x).resolve() for x in libraries), '-o', work / name, check=True)
    return work / name


def digests(part, data):
    """{name: 16 hex digits of the SHA-256 of what the case left in memory}"""
    size, names = SIZE[part], NAMES[part]
    assert len(data) == size * len(names), (part, len(data))
    return {name: hashlib.sha256(data[i * size:(i + 1) * size]).hexdigest()[:16] for i, name in enumerate(names)}


def measured(program, part, work):
    out = work / f'{part}.bin'
    run(program, part, out, check=True)
    return digests(part, out.read_bytes())


def golden():
    rows = [line.split() for line in (HERE / 'gb10.txt').read_text().splitlines()]
    return {(part, name): digest for digest, part, name in rows}


def replay(work, part):
    want, got = golden(), measured(built(work, 'forms'), part, work)
    wrong = [name for name in NAMES[part] if got[name] != want[part, name]]
    assert not wrong, wrong
    print(f'{part}: all {len(got)} cases equal the GB10')


def faults(work):
    want = golden()
    for i, (part, name, old, new) in enumerate(FAULTS):
        got = measured(built(work, f'fault{i}', [(old, new)]), part, work)
        wrong = [n for n in NAMES[part] if got[n] != want[part, n]]
        assert wrong == [name], (name, wrong)
    print(f'{len(FAULTS)} changes of the PTX, each seen in its own case and in no other')


def defects(_):
    """What GB10 gate 2640 gave (ptxas_probe.cu, one process a case) for the spellings that ptxas 13.5 takes but PTX does not have: the reason the translator refuses them.
    Memory 0x8012f0f5 (and 0x92345678 above it), value 0x00000f3c (64 bits: 0x8000000100000f3c)."""
    rows = {}
    for line in (HERE / 'gb10_ptxas.txt').read_text().splitlines():
        m = re.fullmatch(r'(\S+) \[%0\], %1;\s+w=(\d) ptrhi=yes err=(\d+)(?: \|(.*))?', line)
        assert m, line
        rows[m[1]] = (int(m[3]), bytes(int(x.split(':')[1], 16) for x in (m[4] or '').split()))
    old, value, old64, value64 = 0x8012f0f5, 0x00000f3c, 0x923456788012f0f5, 0x8000000100000f3c
    isa = {'add': lambda a, b: a + b, 'min': min, 'max': max, 'and': lambda a, b: a & b, 'or': lambda a, b: a | b, 'xor': lambda a, b: a ^ b,
           'inc': lambda a, b: 0 if a >= b else a + 1, 'dec': lambda a, b: b if a == 0 or a > b else a - 1}
    signed = lambda x: x - (1 << 32) if x >> 31 else x
    checked = {'add': 0, 'other': 0, 'control': 0, 'dropped': 0, 'stored': 0}
    for name, (error, got) in rows.items():
        m = re.fullmatch(r'(red|st)(\.async)?((?:\.[a-z]+)*?)\.global\.(?:(\w+)\.)?([bsuf])(\d+)', name)
        kind, asynchronous, quals, op, sign, bits = m[1], bool(m[2]), m[3][1:], m[4], m[5], int(m[6])
        if kind == 'red':
            a, b = (old64, value64) if bits == 64 else (old, value)
            if sign == 's' and op in ('min', 'max'):
                a, b = signed(a), signed(b)
            want_isa = isa[op](a, b) % (1 << bits)
            after = int.from_bytes(got[:bits // 8], 'little') if got else None
            if not asynchronous:  # red without .async: the instruction of the ISA, a control of the reading
                assert error == 0 and after == want_isa, (name, error, after)
                checked['control'] += 1
            elif op == 'add':
                assert error == 0 and after == want_isa, name
                checked['add'] += 1
            else:
                assert error == 0 and after == (a + b) % (1 << bits) != want_isa, (name, hex(after))
                checked['other'] += 1
        else:
            width, before = bits // 8, (old64).to_bytes(8, 'little')
            assert error == 0 and len(got) == 8 and got[width:] == before[width:], name
            if quals in ('', 'weak') and asynchronous:
                assert got == before, name
                checked['dropped'] += 1
            else:
                assert got[:width] == value64.to_bytes(8, 'little')[:width], name
                checked['stored'] += 1
    assert checked == {'add': 12, 'other': 27, 'control': 11, 'dropped': 22, 'stored': 56}, checked
    print(f'GB10 gate 2640: {checked["other"]} red.async to global memory with min, max, inc, dec, and, or or xor add instead, {checked["dropped"]} st.async to global memory '
          f'without an order store nothing; {checked["add"]} adds, {checked["stored"]} stores and {checked["control"]} red without .async as PTX has them')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':  # check.py digests OUT: the lines of gb10.txt from what forms.cu wrote on a GB10
        print('\n'.join(f'{d} {part} {name}' for part in NAMES for name, d in digests(part, (Path(sys.argv[2]) / part).read_bytes()).items()))
        sys.exit(0)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-async-forms-') as folder:
        part = sys.argv[1]
        replay(Path(folder), part) if part in NAMES else {'faults': faults, 'defects': defects}[part](Path(folder))
