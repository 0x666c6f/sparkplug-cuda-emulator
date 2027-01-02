"""check.py REPLAY: texture objects with borderColor with zeros of both signs, NaN, infinities, a large number, numbers that the texels do not hold and a subnormal, on all eight kinds of texels with four channels, each read mode and filter, in arrays and pitched memory, like a GB10 in gb10.txt. See ../texture/desc_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from desc_check import check

SWAPPED = 448  # lines that swapped address modes of x and y, and the other filter, change

if __name__ == '__main__':
    check(HERE, sys.argv[1], SWAPPED)
