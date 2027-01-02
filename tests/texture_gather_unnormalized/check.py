"""check.py REPLAY: each line of gather.cu is that of a GB10 in gb10.txt, and normalizedCoords = 1 for 0, or wrap for clamp, changes the reads that it must."""
import subprocess, sys
from pathlib import Path

KINDS = ['array', 'levels1', 'levels3', 'view0-1of3', 'view1-2of3']
NAMES = [f'{kind}/{size}/{texel}/{mode}/normalized{normalized}' for size in ('12x20', '33x7') for texel in ('f32x4', 'f16x2', 'un8x4', 'u32x1') for kind in KINDS
         for mode in ('wrap', 'clamp', 'mirror', 'border') for normalized in (0, 1)]
CORNER_BOTH = 280  # lines where another corner first changes both digests, of reads in shares of a side and in texels


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def main():
    golden = [line.split(' ') for line in (Path(__file__).resolve().parent / 'gb10.txt').read_text().splitlines()]
    if [line[0] for line in golden] != NAMES or any(line[1:3] != ['error', '0'] or len(line) != 5 for line in golden):
        sys.exit('gb10.txt is not whole')
    exact, one, wrap, corner = run(sys.argv[1]), run(sys.argv[1], 'normalized'), run(sys.argv[1], 'wrap'), run(sys.argv[1], 'corner')
    wrong = [line[0] for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10: ' + ' '.join(wrong[:10]))
    several = 0
    for taken, with_one, with_wrap in zip(golden, one, wrap):
        kind, _, _, mode, normalized = taken[0].split('/')
        off, texels = normalized == 'normalized0', kind in ('array', 'levels1')
        # With 0 arrays of several levels have shares of a side as with 1, but wrap and mirror are clamp. The others take texels.
        if (taken[3:] != with_one[3:]) != (off and (texels or mode in ('wrap', 'mirror'))):
            sys.exit(f'normalizedCoords = 1 goes unnoticed, or changes other reads: {taken[0]}')
        if (taken[3:] != with_wrap[3:]) != (not off and mode in ('wrap', 'clamp')):
            sys.exit(f'wrap for clamp goes unnoticed, or changes other reads: {taken[0]}')
        several += off and not texels
    # A gather that begins at another corner: every line changes, 280 of them in both digests and the other 40 in one (as measured).
    turned = [(a[3:] != b[3:], a[3] != b[3] and a[4] != b[4]) for a, b in zip(golden, corner)]
    if len(corner) != len(golden) or not all(t for t, _ in turned) or sum(both for _, both in turned) != CORNER_BOTH:
        sys.exit(f'a gather that begins at another corner goes unnoticed: {sum(t for t, _ in turned)} lines, {sum(b for _, b in turned)} with both digests')
    print(f'{len(golden)} lines like the GB10, {several} of them gathers from several levels with normalizedCoords = 0: shares of a side, and clamp for wrap and mirror; '
          f'another corner first changes all {len(golden)}')


if __name__ == '__main__':
    main()
