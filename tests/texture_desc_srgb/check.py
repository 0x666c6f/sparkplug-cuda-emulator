"""check.py REPLAY: texture objects with sRGB: 0, 1 and other numbers, with each read mode and filter, on all eight kinds of texels with one, two and four channels, in arrays and linear memory, like a GB10 in gb10.txt. See ../texture/desc_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from desc_check import check

SWAPPED = 672  # lines that swapped address modes of x and y, and the other filter, change

if __name__ == '__main__':
    check(HERE, sys.argv[1], SWAPPED)
