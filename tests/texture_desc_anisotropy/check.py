"""check.py REPLAY: texture objects with maxAnisotropy from 0 to 2^32-1, with point and linear filtering in a level and between levels, in arrays and mipmapped arrays, read with tex2D or tex2DLod and with tex2DGrad, like a GB10 in gb10.txt. See ../texture/desc_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from desc_check import check

SWAPPED = 192  # lines that swapped address modes of x and y, and the other filter, change

if __name__ == '__main__':
    check(HERE, sys.argv[1], SWAPPED)
