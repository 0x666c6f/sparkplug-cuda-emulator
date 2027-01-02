"""Replay a GB10's normcdfinv of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/normcdfinv_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"sqrt(2) in one part": ("fma(e, -0x1.6a09e667f3bccp+0, mul(e, -0x1.21165f626cdd5p-53))", "fma(e, -0x1.6a09e667f3bccp+0, mul(e, 0.0))"),
            "no 0 added": ("    return add(fma(e, -0x1.6a09e667f3bccp+0, mul(e, -0x1.21165f626cdd5p-53)), 0.0);", "    return fma(e, -0x1.6a09e667f3bccp+0, mul(e, -0x1.21165f626cdd5p-53));"),
            "erfcinv of x, not of 2x": ("const double e = erfcinv(add(x, x));", "const double e = erfcinv(x);"),
            "erfcinv's middle range from 2^-9": ("if (x >= 0x1.fa4d2ad8f904dp-11 && x <= 0x1.ffc0b65aa4e0ep+0) {", "if (x >= 0x1p-9 && x <= 0x1.ffc0b65aa4e0ep+0) {"),
            "a NaN's sign turned at the end of erfcinv": ("    return upper && v == v ? -v : v;", "    return upper ? -v : v;")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "normcdfinv", CONTROLS))
