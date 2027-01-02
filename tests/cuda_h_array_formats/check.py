# SPDX-License-Identifier: Apache-2.0
"""Every CUarray_format value that the installed <cuda.h> declares is a CUDA 13.5 value under the same name
(cuda135.txt, read from /usr/local/cuda-13.5/include/cuda.h). CUDA 13.5 has no CU_AD_FORMAT_BFLOAT16, and a GB10
refuses the raw value 0xe0 in cuArrayCreate and cuArray3DCreate with CUDA_ERROR_INVALID_VALUE, as it refuses 0xdf and
0xe1 (gb10.txt). So a consumer that names CU_AD_FORMAT_BFLOAT16 does not compile, as with CUDA 13.5, and no declared
value is 0xe0. The compiler confirms each parsed value with a static assertion. Controls: four wrong headers (the
name restored, a changed value, an invented name, a value outside CUDA 13.5) are rejected, and the consumer that
names CU_AD_FORMAT_BFLOAT16 compiles against the restored header, so the compile check can fail."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ENUM = re.compile(r'typedef enum CUarray_format_enum \{(.*?)\} CUarray_format;', re.S)
ITEM = re.compile(r'(CU_AD_FORMAT_\w+)\s*=\s*(0x[0-9A-Fa-f]+|\d+)')
LAST = '  CU_AD_FORMAT_SNORM_INT16X4 = 0xcb\n} CUarray_format;'


def reference():
    rows = [line.split() for line in (HERE / 'cuda135.txt').read_text().splitlines() if not line.startswith('#')]
    return {name: int(value, 16) for name, value in rows}


def declared(text):
    found = ENUM.findall(text)
    assert len(found) == 1, f'{len(found)} CUarray_format enums'
    body = re.sub(r'/\*.*?\*/|//[^\n]*', '', found[0], flags=re.S)
    items = ITEM.findall(body)
    assert len(items) == body.count('='), 'an enumerator the rule cannot read'
    return [(name, int(value, 0)) for name, value in items]


def problems(text, cuda):
    bad = []
    names = set()
    for name, value in declared(text):
        if name in names:
            bad.append(f'{name} twice')
        names.add(name)
        if name not in cuda:
            bad.append(f'{name} is not in CUDA 13.5')
        elif cuda[name] != value:
            bad.append(f'{name} = {value:#x}, CUDA 13.5 has {cuda[name]:#x}')
        if value not in cuda.values():
            bad.append(f'{value:#x} is not a CUDA 13.5 value')
    return bad


def compile_cxx(cxx, include, source, out):
    cmd = [cxx, '-x', 'c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-fsyntax-only', '-I', str(include), str(source)]
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def main(build_dir, config, cxx):
    cuda = reference()
    assert 'CU_AD_FORMAT_BFLOAT16' not in cuda and 0xe0 not in cuda.values()
    gb10 = (HERE / 'gb10.txt').read_text()
    for raw in ('0xdf', '0xe0', '0xe1'):
        for ch in (1, 4):
            assert f'format {raw} ch {ch} array 1 made 0 array3d 1 made 0\n' in gb10, (raw, ch)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build_dir, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        include = package / 'include/cuda-emulator/include'
        text = (include / 'cuda.h').read_text()
        assert problems(text, cuda) == [], problems(text, cuda)
        items = declared(text)
        assert 0xe0 not in [v for _, v in items]
        # The compiler sees the values the rule read, and a raw value stays a plain conversion.
        good = work / 'good.cpp'
        good.write_text('#include <cuda.h>\n' + ''.join(
            f'static_assert({name} == {value:#x}, "{name}");\n' for name, value in items) +
            'int main() { CUarray_format raw = static_cast<CUarray_format>(0xe0); return raw == 0xe0 ? 0 : 1; }\n')
        r = compile_cxx(cxx, include, good, work / 'good.o')
        assert r.returncode == 0, r.stderr[-1500:]
        bf16 = work / 'bf16.cpp'
        bf16.write_text('#include <cuda.h>\nint main() { return CU_AD_FORMAT_BFLOAT16 == 0xe0 ? 0 : 1; }\n')
        r = compile_cxx(cxx, include, bf16, work / 'bf16.o')
        assert r.returncode != 0 and 'CU_AD_FORMAT_BFLOAT16' in r.stderr, 'CU_AD_FORMAT_BFLOAT16 compiled'
        # Controls: wrong headers are rejected, and the restored name compiles.
        assert text.count(LAST) == 1
        wrong = {
            'restored': LAST.replace('0xcb\n', '0xcb,\n  CU_AD_FORMAT_BFLOAT16 = 0xe0\n'),
            'changed': LAST.replace('0xcb', '0xcc'),
            'invented': LAST.replace('0xcb\n', '0xcb,\n  CU_AD_FORMAT_SNORM_INT32X1 = 0xcc\n'),
            'outside': LAST.replace('0xcb\n', '0xcb,\n  CU_AD_FORMAT_MAX = 0xe0\n'),
        }
        for label, replacement in wrong.items():
            assert problems(text.replace(LAST, replacement), cuda), f'the {label} header passed'
        restored = work / 'restored'
        shutil.copytree(include, restored)
        (restored / 'cuda.h').write_text(text.replace(LAST, wrong['restored']))
        r = compile_cxx(cxx, restored, bf16, work / 'restored.o')
        assert r.returncode == 0, 'the control consumer does not compile against the restored name:\n' + r.stderr[-800:]
    print(f'{config}: {len(items)} CUarray_format values, all CUDA 13.5 names and values, no CU_AD_FORMAT_BFLOAT16; '
          f'{len(cuda) - len(items)} CUDA 13.5 names not declared; 4 wrong headers and the restored name rejected')


if __name__ == '__main__':
    main(*sys.argv[1:])
