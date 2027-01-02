"""check.py REPLAY REFERENCE: the mipmap levels of reads with several samples from one channel. Those of the emulator, and of the rule where the emulator stops, have the digests of a GB10
in ../texture/aniso_level.txt, line by line. The number of the next level and another channel do not."""
import struct, subprocess, sys
from pathlib import Path

LINES, READS = 308, 768
TAKEN, BETWEEN, OTHER = 130350, 40128, 85237  # reads that the emulator takes in 198 lines; of these, between two levels, and not of the first level alone, so that another channel shows
STOP = 'a gradient read with maxAnisotropy over 1 is not there'


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    lines = {int(number): words for number, *words in (line.split(' ') for line in done.stdout.splitlines())}
    if any(len(words) != READS for words in lines.values()):
        sys.exit(f'{command[1:]}: lines that are not whole')
    return lines


def digest(words):
    h = 0xCBF29CE484222325
    for byte in b''.join(int(word, 16).to_bytes(4, 'little') for word in words):
        h = (h ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f'{h:016x}'


def number(word):
    return struct.unpack('>f', bytes.fromhex(word))[0]


def main():
    golden = (Path(__file__).resolve().parent.parent / 'texture' / 'aniso_level.txt').read_text().split()
    exact, rule, next_level, channel = run(sys.argv[1]), run(sys.argv[2]), run(sys.argv[1], 'level'), run(sys.argv[1], 'channel')
    # Lines without tex1DGrad, the first 44, and without a bias, the last 11 of each 44.
    if len(golden) != LINES or list(exact) != [n for n in range(44, LINES) if n % 44 < 33] or any(list(other) != list(exact) for other in (next_level, channel)):
        sys.exit('other lines than those of the GB10')
    wrong = [n for n, words in exact.items() if digest(there if there != '-' else rule[n][i] for i, there in enumerate(words)) != golden[n]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(exact)} lines are unlike the GB10: {wrong[:20]}')
    taken = [(number(word), number(next_level[n][i]), number(channel[n][i])) for n, words in exact.items() for i, word in enumerate(words) if word != '-']
    if any(b != a + 256 for a, b, _ in taken) or any(c for *_, c in taken):
        sys.exit('the number of the next level, or another channel, goes unnoticed')
    counts = len(taken), sum(a % 256 != 0 for a, *_ in taken), sum(a != 0 for a, *_ in taken)
    if counts != (TAKEN, BETWEEN, OTHER):
        sys.exit(f'the reads are not those that were checked: {counts}')
    for derivative in ('nan', 'inf', '-inf', '1e-40'):
        done = subprocess.run([sys.argv[1], 'stop', derivative], capture_output=True, text=True, timeout=100)
        if not done.returncode or STOP not in done.stderr:
            sys.exit(f'the derivative {derivative} does not stop with its name')
    print(f'{len(exact)} lines like the GB10. The emulator takes {TAKEN} reads; the number of the next level changes all, another channel {OTHER}. Four derivatives stop with their name')


if __name__ == '__main__':
    main()
