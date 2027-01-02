"""check.py REPLAY: texCubemapLayeredGrad into all 29 types, like a GB10 in gb10.txt. See ../texture/read_level_types_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from read_level_types_check import check

MOVED, SAME, QUIRK = 72, 0, 72  # lines that coordinates moved by 1/64 change, where another way gives the types, where the low bits do not

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED, SAME, QUIRK)
