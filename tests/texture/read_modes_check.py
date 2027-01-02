"""read_modes_check.py: what check.py of each folder with a read of read_modes.cuh asks. Each line of the replay is that of a GB10 in gb10.txt: the float4 reads of 96 textures of FP16 and
sRGB texels in every address mode, filter and kind of coordinate, or the error of cudaCreateTextureObject. Coordinates moved by 1/64, and address modes swapped (wrap with mirror, clamp with
border), change the numbers of lines that the folder names."""
import subprocess, sys
from pathlib import Path

LINES = 96


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def check(folder, replay, moved, swapped):
    golden = (Path(folder) / 'gb10.txt').read_text().splitlines()
    if [line.split(' ')[0] for line in golden] != [str(n) for n in range(LINES)]:
        sys.exit('gb10.txt is not whole')
    exact, move, swap = run(replay), run(replay, 'move'), run(replay, 'swap')
    wrong = [' '.join(line.split(' ')[:2]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != LINES:
        sys.exit(f'{len(wrong)} of {LINES} lines are unlike the GB10: ' + '; '.join(wrong[:8]))
    found = sum(a != b for a, b in zip(move, golden)), sum(a != b for a, b in zip(swap, golden))
    if (len(move), len(swap)) != (LINES, LINES) or found != (moved, swapped):
        sys.exit(f'moved coordinates and swapped address modes change {found} lines, not {(moved, swapped)}')
    errors = sum(line.split(' ')[2] == 'error' for line in golden)
    name = golden[0].split(' ')[1].split('/')[0]
    print(f'{LINES} textures of {name} like the GB10 ({errors} refused); coordinates moved by 1/64 change {moved}, swapped address modes {swapped}')
