"""check.py REPLAY: texture objects with mipmapFilterMode (point, linear, 2), mipmapLevelBias, minMipmapLevelClamp and maxMipmapLevelClamp at their edges (negative, past the levels, NaN, infinities, the lowest over the highest), in mipmapped arrays and in arrays, like a GB10 in gb10.txt. See ../texture/desc_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from desc_check import check

SWAPPED = 490  # lines that swapped address modes of x and y, and the other filter, change

if __name__ == '__main__':
    check(HERE, sys.argv[1], SWAPPED)
