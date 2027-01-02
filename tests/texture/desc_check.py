"""desc_check.py: what check.py of each folder with cases of desc_cases.cuh asks. Each line of the replay is that of a GB10 in gb10.txt: what cudaCreateTextureObject answers for a
description at its edges, and when it makes the object, the description it gives back and the reads. Swapping the address modes of x and y and the filter changes the lines the folder names."""
import subprocess, sys
from pathlib import Path


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def check(folder, replay, swapped):
    golden = (Path(folder) / 'gb10.txt').read_text().splitlines()
    if [line.split(' ')[0] for line in golden] != [str(n) for n in range(len(golden))] or not golden:
        sys.exit('gb10.txt is not whole')
    exact, swap = run(replay), run(replay, 'swap')
    wrong = [' '.join(line.split(' ')[:4]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10: ' + '; '.join(wrong[:6]))
    changed = sum(a != b for a, b in zip(swap, golden))
    if len(swap) != len(golden) or changed != swapped:
        sys.exit(f'swapped address modes and filter change {changed} lines, not {swapped}')
    made = sum(' made ' in line for line in golden)
    codes = sorted({line.split(' ')[3] for line in golden if ' error ' in line}, key=int)
    print(f'{len(golden)} descriptions like the GB10: {made} made, the others refused with {", ".join(codes) or "nothing"}; swapped address modes and filter change {swapped}')
