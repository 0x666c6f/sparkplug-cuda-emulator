"""check.py REPLAY: tex2Dgather has the digests of a GB10 in ../texture/golden.txt, takes nothing of other channels than the one asked for, and the next channel and another corner
first are noticed."""
import subprocess, sys
from pathlib import Path

CHANNELS = {'x1': 32, 'x2': 47, 'x4': 65}
THERE, APART, ABSENT = 55519, 53771, 18209  # reads of a channel that the texels have, those of them that differ on the next one, and reads of one they do not have
TURNED, FLAT = 36980, 21  # reads that another corner first changes, and cases it cannot change: one texel high and not border in y, so both rows are one texel


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = []
    for line in done.stdout.splitlines():
        number, rest = line.split(' ', 1)
        cases.append([number, *rest.rsplit(' ', 8)])  # a name may have a space
    if len({case[0] for case in cases}) != len(cases) or any(len(case) != 10 for case in cases):
        sys.exit('lines that are not whole, or twice there')
    counts = {channels: sum(case[1].split('/')[1].endswith(channels) for case in cases) for channels in CHANNELS}
    if counts != CHANNELS or len(cases) != sum(CHANNELS.values()):
        sys.exit(f'the cases are not those that were checked: {counts}')
    wrong = [case for case in cases if case[2] != golden[int(case[0])]]
    for number, name, *_ in wrong[:20]:
        print(f'unlike the GB10: case {number}, {name}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases differ')
    for number, name, exact, following, there, apart, absent, leaks, corner, turned in cases:
        if (corner == exact) != (int(turned) == 0) or (int(turned) == 0 and name.split('/')[2].split('x')[1] != '1'):
            sys.exit(f'another corner first goes unnoticed: case {number}, {name}')
        if int(leaks):
            sys.exit(f'{leaks} reads take something of another channel: case {number}, {name}')
        if following == exact or not int(apart):
            sys.exit(f'the next channel goes unnoticed: case {number}, {name}')
    found = tuple(sum(int(case[i]) for case in cases) for i in (4, 5, 6))
    if found != (THERE, APART, ABSENT):
        sys.exit(f'the reads are not those that were checked: {found}')
    turned = (sum(int(case[9]) for case in cases), sum(case[8] == case[2] for case in cases))
    if turned != (TURNED, FLAT):
        sys.exit(f'another corner first changes other reads than those that were checked: {turned}')
    print(f'{len(cases)} cases like the GB10: {THERE} reads of a channel that the texels have, {APART} of them unlike the next channel, and {ABSENT} of one that they do not have; '
          f'none takes anything of another channel, the next channel changes all cases, and another corner first {TURNED} reads in all {len(cases) - FLAT} cases that have two different rows')


if __name__ == '__main__':
    main()
