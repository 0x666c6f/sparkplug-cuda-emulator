# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


# Places of 16 bytes: a and b are plain memory, v the last 16 of a page before a hole, r a page to read only, n one without access.
# An entry is a place and what is wrong with its memory ('' when nothing is).
FLAT = {
    'two': 'a b', 'end': 'a v', 'over': 'a !v b', 'over_first': '!v a', 'source_over': 'a !b', 'null_target': 'a !b', 'null_source': 'a !b',
    'size0': 'a !b', 'size0_first': '!a b', 'size0_null': 'a !b', 'read_only': 'a !r b', 'no_access': 'a !n b', 'source_no_access': 'a !b',
    'source_read_only': 'a b', 'attributes2': 'a b', 'order2': 'a', 'order3': 'a', 'flag1': 'a',
}
FLAT_ARGUMENTS = ('no_attributes empty first_index1 index00 index10 index02 too_many order0 order4 second_order0 flag2 flag4 over_and_order0 '
                  'legacy_stream').split()
ROWS = {
    'two': 'a b', 'end': 'a v', 'over': 'a !v b', 'over_first': '!v a', 'source_over': 'a !b', 'null_target': 'a !b', 'null_source': 'a !b',
    'read_only': 'a !r b', 'no_access': 'a !n b', 'gap_in_hole': 'a !v', 'flag1': 'a',
}
ROWS_ARGUMENTS = ('width0 height0 depth0 short_row short_layer type7 order0 order4 flag2 flag4 over_and_width0 list_flags empty '
                  'legacy_stream').split()


def expected(check_all_first=False, arguments_first=True):
    rows = []
    for kind, runs, arguments in (('flat', FLAT, FLAT_ARGUMENTS), ('rows', ROWS, ROWS_ARGUMENTS)):
        cases = [(name, 0, entries.split()) for name, entries in runs.items()]
        cases += [(name, 1, ['a'] if name not in ('empty', 'legacy_stream') and not arguments_first else []) for name in arguments]
        for name, rc, entries in cases:
            moved = set()
            if not (check_all_first and any(e[0] == '!' for e in entries)):
                for e in entries:
                    if e[0] == '!':
                        break
                    moved.add(e)
            rc = rc or int(any(e[0] == '!' for e in entries))
            for api in ('driver', 'runtime'):
                rows.append(f'{kind} {name} {api} {rc} ' + ''.join(p if p in moved else '-' for p in 'abvrn'))
    return '\n'.join(rows) + '\n'


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(check_all_first=True), 'a check of all memory before the first copy must differ'
    assert golden != expected(arguments_first=False), 'a check of the arguments of each entry when it is due must differ'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        assert len(archives) == 1, archives
        exe = work / 'probe'
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', package / 'include/cuda-emulator/include',
                        HERE / 'probe.cpp', archives[0], '-pthread', '-o', exe], check=True)
        run = subprocess.run([exe], timeout=60, stdout=subprocess.PIPE, text=True)
        if run.stdout != golden or run.returncode != 0:
            raise AssertionError(f'exit {run.returncode}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), run.stdout.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
