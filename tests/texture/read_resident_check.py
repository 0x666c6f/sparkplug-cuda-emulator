"""read_resident_check.py: what check.py of each folder with a read of read_resident.cuh asks. Each line of the replay is that of a GB10 in gb10.txt, the isResident flags too. On the GB10
each type has the low bits of the four words of a uint4 read of the same form; the nearest number, the high bits and the next word give it only in the lines that a folder names as `same`, where
they make the same bytes. Coordinates moved by 1/64 change the lines that the folder names as `moved`."""
import subprocess, sys
from pathlib import Path

LINES, FIELDS = 72, 10  # number, name, types, the four ways, the words, the flags that are true, the digest of the flags


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def check(folder, replay, moved, same=0):
    golden = [line.split(' ') for line in (Path(folder) / 'gb10.txt').read_text().splitlines()]
    if [line[0] for line in golden] != [str(n) for n in range(LINES)] or any(len(line) != FIELDS for line in golden):
        sys.exit('gb10.txt is not whole')
    other, unlike = sum(line[2] in line[4:7] for line in golden), sum(line[3] != line[2] for line in golden)
    if other != same or unlike:
        sys.exit(f'on the GB10 another way gives the types in {other} lines, not {same}, and the low bits of the words are unlike them in {unlike}')
    exact, move = run(replay), run(replay, 'move')
    wrong = [' '.join(line[:2]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != LINES:
        sys.exit(f'{len(wrong)} of {LINES} lines are unlike the GB10: ' + '; '.join(wrong[:8]))
    changed = sum(line[2] != taken[2] for line, taken in zip(move, golden))
    if len(move) != LINES or changed != moved:
        sys.exit(f'coordinates moved by 1/64 change {changed} lines, not {moved}')
    flags = sum(int(line[8]) for line in golden)
    print(f'{LINES} lines of {golden[0][1].split("/")[0]} with isResident into 29 types like the GB10, {flags} of {LINES * 96 * 30} flags true; coordinates moved by 1/64 change {moved}')
