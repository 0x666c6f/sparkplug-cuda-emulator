"""Replay a GB10's exp2 of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/exp2_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"ln 2 in one part": ("F::fma(f, 0x1.62e42fefa39efp-1, F::mul(f, 0x1.abc9e3b39803fp-56))", "F::mul(f, 0x1.62e42fefa39efp-1)"),
            "one factor of 2^j up to 1075": ("    if (hs < 0x1.2198p+2f) {", "    if (hs != hs) {"),
            "zero cutoff one high word early": ("    if (hs < 0x1.2198p+2f) {", "    if (hs < 0x1.2197fep+2f) {"),
            "the host's exp2": ("return emu::device_math::fp64::hostlibc::exp2(double(x));", "return ::exp2(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "exp2", CONTROLS))
