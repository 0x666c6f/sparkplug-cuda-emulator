# SPDX-License-Identifier: Apache-2.0
"""Replay what is left of a module after cuModuleUnload against a relocated CPU install, after checking the GB10 capture
(gpuq job 2677) against rules. Each case runs in its own process, as on the GB10."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CASES = '''before loaded_unknown_global loaded_unknown_function null_module_global loaded_global_only_size get_function
get_global unload_again function_count func_attribute func_module func_name launch global_pointer other_module
second'''.split()


def expected(wrong=None):
    gone = 0 if wrong == 'stale_alive' else 400  # a handle of an unloaded module, or a function taken from it
    missing = 400 if wrong == 'not_found' else 500

    def global_out(r):  # cuModuleGetGlobal clears both outputs when it fails
        return ' kept 6' if wrong == 'global_keeps' else ' null 0'

    def function_out(loaded):  # cuModuleGetFunction clears its output only for an unknown name of a known module
        clears = (loaded and wrong != 'function_keeps') or (not loaded and wrong == 'function_clears_first')
        return ' null' if clears else ' kept'

    lines = {
        'before': '0 0:set 0 same 0 k 0 1 42 4',
        'loaded_unknown_global': f'{missing}{global_out(missing)}',
        'loaded_unknown_function': f'{missing}{function_out(True)}',
        'null_module_global': f'400{global_out(400)}',
        'loaded_global_only_size': '0 4 0 same',
        'get_function': f'{gone}{function_out(False)}' if gone else '0 set',
        'get_global': f'{gone}{global_out(gone)}' if gone else '0 set 4',
        'unload_again': f'{gone}',
        'function_count': f'{gone} 99' if gone else '0 1',
        'func_attribute': f'{gone} kept' if gone else '0 set',
        'func_module': f'{gone} kept' if gone else '0 same',
        'func_name': f'{gone} kept' if gone else '0 k',
        'launch': f'{gone} 0' if gone else '0 0',
        'global_pointer': '0 ctx' if wrong == 'pointer_alive' else '1 kept',
        'other_module': '42 0:set 0 same' if wrong != 'shared_image' else '42 400:kept 400 other',
        'second': '42 0:set',
    }
    return ''.join(f'{c} {lines[c]}\n' for c in CASES)


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # handles that outlive the unload, 400 for an unknown name, outputs kept by cuModuleGetGlobal, an output kept by
    # cuModuleGetFunction for an unknown name or cleared before the module is checked, a global whose memory stays
    # known, modules of one image that share a lifetime
    for wrong in ('stale_alive', 'not_found', 'global_keeps', 'function_keeps', 'function_clears_first',
                  'pointer_alive', 'shared_image'):
        assert golden != expected(wrong), wrong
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
        out = ''
        for case in CASES:
            run = subprocess.run([exe, case], timeout=60, stdout=subprocess.PIPE, text=True)
            out += run.stdout if run.returncode == 0 else f'{run.stdout} [exit {run.returncode}]\n'
        if out != golden:
            raise AssertionError(''.join(difflib.unified_diff(
                golden.splitlines(True), out.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes in {len(CASES)} processes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
