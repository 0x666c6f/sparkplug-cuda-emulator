# SPDX-License-Identifier: Apache-2.0
"""emu::rt::refuse_beside_capture() (emu/runtime_state.h) refuses as the GB10 rule of tests/driver_capture_global_calls
(gpuq job 2577) says, agrees with cuMemAlloc, which main already guards, and is the one exported symbol: the guard it
wraps stays internal to the library."""

import re
import subprocess
import sys


def expected(wrong=None):
    def refuses(mode, elsewhere):
        return mode == 0 or mode == 1 and (not elsewhere or wrong == 'thread') or mode == 2 and wrong == 'relaxed'

    text = ''
    for who in ('guard', 'cuMemAlloc'):
        text += f'{who} none {900 if wrong == "always" else 0}\n'
        for mode in (0, 1, 2):
            for elsewhere in (0, 1):
                text += f'{who} {mode} {elsewhere} ' + ('900/2/901' if refuses(mode, elsewhere) else '0/1/0') + '\n'
    relaxed_ends = wrong == 'relaxed'
    text += f'two 900 2{2 if relaxed_ends else 1} end 901 {901 if relaxed_ends else 0} last_error {900 if wrong == "records" else 0}\n'
    return text


def main(probe, library, nm):
    out = subprocess.run([probe], timeout=60, stdout=subprocess.PIPE, text=True)
    assert out.returncode == 0, out
    rules = expected()
    if out.stdout != rules:
        sys.exit(f'differs from the rules:\n{out.stdout}\nexpected:\n{rules}')
    # other threads refused, relaxed refused, a refusal with no recording, the last error recorded
    for wrong in ('thread', 'relaxed', 'always', 'records'):
        assert expected(wrong) != out.stdout, wrong
    # Build control: the wrapper is a global symbol of the library, the guard it wraps is not.
    symbols = subprocess.run([nm, '-C', library], stdout=subprocess.PIPE, text=True, check=True).stdout
    exported = [l for l in symbols.splitlines() if re.search(r' T emu::rt::refuse_beside_capture\(\)$', l)]
    assert len(exported) == 1, 'emu::rt::refuse_beside_capture() is not a global text symbol of the library'
    leaked = [l for l in symbols.splitlines() if 'check_capture_global_sync_locked' in l and re.search(r' [TDBR] ', l)]
    assert not leaked, f'the guard itself is global: {leaked}'
    print(f'{len(rules.splitlines())} lines as the GB10 rule, the same for cuMemAlloc; one exported symbol')


if __name__ == '__main__':
    main(*sys.argv[1:])
