"""check.py REPLAY: texture objects with addressMode: wrap, clamp, mirror, border and two values that are none of them, on x and on y apart, with normalizedCoords 0, 1 and 2, in arrays, pitched and linear memory, like a GB10 in gb10.txt. See ../texture/desc_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from desc_check import check

SWAPPED = 192  # lines that swapped address modes of x and y, and the other filter, change

if __name__ == '__main__':
    check(HERE, sys.argv[1], SWAPPED)
