"""check.py REPLAY: tex2DLayeredGrad with isResident into all 29 types, like a GB10 in gb10.txt. See ../texture/read_resident_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from read_resident_check import check

MOVED, SAME = 15, 0  # lines that coordinates moved by 1/64 change, and where another way gives the types

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED, SAME)
