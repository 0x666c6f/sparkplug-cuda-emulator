"""check.py REPLAY: tex1DLayeredGrad on FP16 and sRGB texels in every address mode, filter and kind of coordinate, like a GB10 in gb10.txt. See ../texture/read_modes_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from read_modes_check import check

MOVED, SWAPPED = 39, 72  # lines that coordinates moved by 1/64 change, and swapped address modes

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED, SWAPPED)
