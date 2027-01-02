"""Replay a GB10's atan2 of doubles on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/atan2_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"pi/4 and 3pi/4 swapped": ("v = right ? 0x1.921fb54442d18p-1 : 0x1.2d97c7f3321d2p+1;", "v = right ? 0x1.2d97c7f3321d2p+1 : 0x1.921fb54442d18p-1;"),
            "swap y and x": ("return emu::device_math::fp64::hostlibc::atan2(double(y), double(x));", "return emu::device_math::fp64::hostlibc::atan2(double(x), double(y));"),
            "drop the sign of y": ("return sum != sum ? sum : with_sign_of(v, y);", "return sum != sum ? sum : v;"),
            "the host's atan2": ("return emu::device_math::fp64::hostlibc::atan2(double(y), double(x));", "return ::atan2(double(y), double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "atan2", CONTROLS, arity=2, multi_nan_as_class=True))
