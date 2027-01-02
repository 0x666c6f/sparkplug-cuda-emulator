"""check.py REPLAY: several samples from one and two channels, with a level bias and a lowest and highest level, give the digests of a GB10; another number of channels and wrong levels do not."""
import re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LINE = re.compile(r'(?P<channels>[12])/.*/bias(?P<bias>[^/]+)/(?P<low>-?[^-/]+)-(?P<high>[^/]+)/\w+ [0-9a-f]{16}')
# What is asked for instead, and the lines that this can change: those that ask for it.
FAULTS = [('one channel for two and two for one', lambda line: True), ('one level more of bias', lambda line: True), ('no bias', lambda line: line['bias'] != '0'), ('no lowest level', lambda line: line['low'] != '0'),
          ('no highest level', lambda line: line['high'] != '99')]


def run(program, *args):
    done = subprocess.run([program, *map(str, args)], capture_output=True, text=True, timeout=250)
    if done.returncode:
        sys.exit(f'{args} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ')[-1] for line in done.stdout.splitlines()]


def main():
    lines = (Path(__file__).parent / 'gb10.txt').read_text().splitlines()
    golden, names = [line.split(' ')[-1] for line in lines], [LINE.fullmatch(line) for line in lines]
    if not all(names) or [sum(name['channels'] == count for name in names) for count in '12'] != [240, 240]:
        sys.exit('gb10.txt is not whole')
    with ThreadPoolExecutor(3) as pool:
        exact, *faulty = pool.map(lambda fault: run(sys.argv[1], *[fault] * bool(fault)), range(len(FAULTS) + 1))
    if any(len(got) != len(golden) for got in (exact, *faulty)):
        sys.exit('other lines than those of the GB10')
    wrong = [n for n, (a, b) in enumerate(zip(exact, golden)) if a != b]
    for n in wrong[:20]:
        print(f'unlike the GB10: line {n}: {lines[n]}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines differ')
    for (name, asks), got in zip(FAULTS, faulty):
        changed = [names[n] for n, (a, b) in enumerate(zip(got, golden)) if a != b]
        if {line['channels'] for line in changed} != {'1', '2'} or not all(map(asks, changed)):
            sys.exit(f'{name}: went unnoticed with one or two channels, or changed lines that do not ask for it')
        if asks is FAULTS[0][1] and len(changed) != len(golden):
            sys.exit(f'{name}: {len(golden) - len(changed)} lines do not change')
        print(f'{name}: {len(changed)} lines differ')
    print(f'{len(golden)} lines of 512 reads like the GB10')


if __name__ == '__main__':
    main()
