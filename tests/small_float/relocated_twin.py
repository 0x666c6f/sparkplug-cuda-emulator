# SPDX-License-Identifier: Apache-2.0
"""Replay a build-tree small-float class test against a moved installation of the package.

The test's own CUDA source is built with find_package(cuda_emulator) against the moved package, and the test's own check.py, with its
GB10 golden and one-bit fault controls, judges the programs. Then one constructor of the class is changed in the installed header: the
check must refuse the rebuilt programs. With the header restored, the programs must pass again."""
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

TESTS = Path(__file__).resolve().parent.parent


def run(cmd, env, ok=True):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, env=env)
    if ok and r.returncode:
        raise SystemExit(f'command failed ({r.returncode}): {cmd}\n{r.stdout.decode(errors="replace")[-3000:]}{r.stderr.decode(errors="replace")[-3000:]}')
    return r


def replay(case, programs, check_args, header, struct, mutation, argv, optimized=()):
    """programs: name -> source file of tests/<case>; check_args: the arguments of tests/<case>/check.py, with names of programs, 'CXX' and 'EMU'."""
    cxx, cmake, build, includedir, config = argv
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)
    source = TESTS / case
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        stage = root / 'stage'
        run([cmake, '--install', build, '--prefix', '/package', *(['--config', config] if config else [])], dict(env, DESTDIR=str(stage)))
        moved = root / 'moved'
        shutil.move(str(stage / 'package'), str(moved))
        include = Path(includedir)
        emu = (moved / (include.relative_to('/package') if include.is_absolute() else include)).resolve()
        path = emu / 'include' / header
        if moved.resolve() not in path.resolve().parents or not path.is_file():
            raise SystemExit(f'{header} is not in the moved installation')

        consumer, compiled = root / 'consumer', root / 'build'
        consumer.mkdir()
        lines = ['cmake_minimum_required(VERSION 3.16)', f'project({case}_installed LANGUAGES CXX)', 'set(CMAKE_CXX_STANDARD 17)',
                 'find_package(cuda_emulator CONFIG REQUIRED)']
        for name, file in programs.items():
            shutil.copyfile(source / file, consumer / f'{name}.cpp')
            lines += [f'add_executable({name} {name}.cpp)', f'target_link_libraries({name} PRIVATE cuda_emulator::cuda_emulator)']
            if name in optimized:  # as the build tree does
                lines.append(f'target_compile_options({name} PRIVATE $<$<CONFIG:Debug>:-O2>)')
        (consumer / 'CMakeLists.txt').write_text('\n'.join(lines) + '\n')
        run([cmake, '-S', consumer, '-B', compiled, f'-DCMAKE_CXX_COMPILER={cxx}', f'-DCMAKE_PREFIX_PATH={moved}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env)
        args = [compiled / a if a in programs else cxx if a == 'CXX' else emu if a == 'EMU' else a for a in check_args]
        check = [sys.executable, '-IB', source / 'check.py', *args]

        def judged():
            run([cmake, '--build', compiled, '--parallel'], env)
            return run(check, env, ok=False)

        good = judged()
        if good.returncode:
            raise SystemExit(f'{case} from the moved installation differs from GB10:\n{good.stdout.decode()}{good.stderr.decode()[-3000:]}')

        original = path.read_text()
        found = re.search(r'struct\b[^;{]*\b' + re.escape(struct) + r'\s*\{', original)
        if not found:
            raise SystemExit(f'{struct} is not defined in the installed {header}')
        start = found.start()
        end = original.index('\n};', start)
        old, new = mutation
        if original[start:end].count(old) != 1:
            raise SystemExit(f'the control does not find its constructor in {header}')
        path.write_text(original[:start] + original[start:end].replace(old, new) + original[end:])
        try:
            bad = judged()
        finally:
            path.write_text(original)
        if bad.returncode == 0:
            raise SystemExit(f'{case}: the changed installed constructor was not refused')
        if judged().returncode:
            raise SystemExit(f'{case}: the restored installation no longer passes')
        print(good.stdout.decode().strip())
        print(f'{case} from a moved installation equals GB10; {new.strip()} in the installed header is refused')
