"""check.py REPLAY: texCubemapLayered into all 29 types, like a GB10 in gb10.txt. See ../texture/read_types_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from read_types_check import check

MOVED = 72  # lines that coordinates moved by 1/64 change

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED)
