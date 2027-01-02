"""read_types_check.py: what check.py of each folder with a read of read_types.cuh asks. Each line of the replay is that of a GB10 in gb10.txt. On the GB10 each type has the low bits of
the four words of a uint4 read at the same places; the nearest number, the high bits and the next word do not give it. Coordinates moved by 1/64 change the lines that the folder names."""
import subprocess, sys
from pathlib import Path

LINES, FIELDS = 72, 8  # number, name, types, then made from the words: low bits, nearest number, high bits, next word, and last the words


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def check(folder, replay, moved):
    golden = [line.split(' ') for line in (Path(folder) / 'gb10.txt').read_text().splitlines()]
    if [line[0] for line in golden] != [str(n) for n in range(LINES)] or any(len(line) != FIELDS for line in golden):
        sys.exit('gb10.txt is not whole')
    if any(line[3] != line[2] or line[2] in line[4:7] for line in golden):
        sys.exit('on the GB10 a type does not have the low bits of its word, or another way gives it too')
    exact, move = run(replay), run(replay, 'move')
    wrong = [' '.join(line[:2]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != LINES:
        sys.exit(f'{len(wrong)} of {LINES} lines are unlike the GB10: ' + '; '.join(wrong[:8]))
    changed = sum(line[2] != taken[2] for line, taken in zip(move, golden))
    if len(move) != LINES or changed != moved:
        sys.exit(f'coordinates moved by 1/64 change {changed} lines, not {moved}')
    name = golden[0][1].split('/')[0]
    print(f'{LINES} lines of {name} into 29 types like the GB10, each the low bits of its word; coordinates moved by 1/64 change {moved}')
