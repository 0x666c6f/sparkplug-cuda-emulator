# SPDX-License-Identifier: Apache-2.0
"""Replay the GB10 probe of driver calls made with no current context against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

# Calls that fail on a GB10 for a reason other than the missing context.
ERRORS = {
    'cuStreamGetPriority(s, nullptr)': 1,
    'cuStreamGetFlags(s, nullptr)': 1,
    'cuEventElapsedTime(&ms, e, g)': 400,  # g has CU_EVENT_DISABLE_TIMING
    'cuMemFree(0x1234)': 1,
    'cuMemFreeHost(b)': 1,
    'cuPointerGetAttribute(&v, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, 0x1234)': 1,
}
BUILTIN = ('(nullptr)', '(nullptr, ', ', nullptr)', 'CU_STREAM_LEGACY', 'CU_STREAM_PER_THREAD')
NEEDS_CURRENT = ('cuMemAlloc(', 'cuStreamCreate(', 'cuEventCreate(', 'cuCtxSynchronize(', 'cuMemcpyHtoD(')
NO_STREAM = ('cuMemFree(', 'cuMemFreeHost(', 'cuCtxGetCurrent(')


def fnv(data):
    h = 2166136261
    for byte in data:
        h = ((h ^ byte) * 16777619) & 0xffffffff
    return h


def copied_bytes():
    """The 256 bytes the probe reads back: a ramp, 16 bytes of 0xA5 at 64 and four words 0x01020304 at 128."""
    r = bytearray((i * 7 + 3) & 0xff for i in range(256))
    r[64:80] = b'\xa5' * 16
    r[128:144] = (0x01020304).to_bytes(4, 'little') * 4
    return r


VALUES = {
    'current': '0', 'priority': '-1', 'flags': '1', 'stream_ctx_is_primary': '1', 'stream_device': '0',
    'elapsed_nonnegative': '1', 'pool_bytes': '3c 3c', 'pointer_ctx_is_primary': '1', 'pointer_memory_type': '2',
    'pointer_ordinal': '0', 'host_memory_type': '1', 'other_stream_ctx_is_primary': '1',
    'other_pointer_ctx_is_primary': '1', 'current_after_destroy': '0',
}


def rule(call, objects_need_context=False, builtin_needs_context=True):
    """The return code of one call when no context is current (another one during the cuCtxCreate block)."""
    if call in ERRORS:
        return ERRORS[call]
    if call.startswith(NEEDS_CURRENT):
        return 201
    builtin = call.startswith('cuLaunchHostFunc(nullptr') or (
        not call.startswith(NO_STREAM) and any(mark in call for mark in BUILTIN))
    if builtin and builtin_needs_context:
        return 201
    if objects_need_context and not call.startswith(('cuCtxGetCurrent(', 'cuMemFree(0)', 'cuMemFreeHost(nullptr)')):
        return 201
    return 0


def expected(golden, **wrong):
    """Rebuild the capture from the rules above, keeping only its call texts. While the second
    context exists (cuCtxCreate to cuCtxDestroy) a context is current, so every call there succeeds."""
    out, other = [], False
    for line in golden.splitlines():
        if '(' in line.split(' ', 1)[0]:
            call = line.rsplit(' ', 1)[0].rstrip()
            other = other or call.startswith('cuCtxCreate(')
            out.append(f'{call:<58} {0 if other else rule(call, **wrong)}')
            other = other and not call.startswith('cuCtxDestroy(')
        elif line.startswith('bytes '):
            r = copied_bytes()
            out.append(f'bytes {r[0]:02x} {r[64]:02x} {r[128]:02x} {r[255]:02x} fnv {fnv(r):08x}')
        else:
            key = line.split(' ', 1)[0]
            out.append(f'{key} {VALUES[key]}')
    return '\n'.join(out) + '\n'


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    rules = expected(golden)
    assert golden == rules, 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), rules.splitlines(True), fromfile='GB10', tofile='rules', n=0))
    assert golden != expected(golden, objects_need_context=True), 'a created stream, event or pointer needs no current context'
    assert golden != expected(golden, builtin_needs_context=False), 'a built-in stream still needs a current context'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        assert len(archives) == 1, archives
        inside = package / 'include/cuda-emulator'
        exe = work / 'probe'
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', inside, '-I', inside / 'include',
                        '-include', 'nvcc.h', '-x', 'c++', HERE / 'probe.cpp', '-x', 'none', archives[0], '-pthread',
                        '-o', exe], check=True)
        run = subprocess.run([exe], timeout=60, stdout=subprocess.PIPE, text=True)
        if run.stdout != golden or run.returncode != 0:
            raise AssertionError(f'exit {run.returncode}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), run.stdout.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
