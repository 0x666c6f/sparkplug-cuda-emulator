"""Replay a GB10's exp of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/exp_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"one factor of 2^j up to 745": ("    if (hs < 0x1.0e9p+2f) {", "    if (hs != hs) {"),
            "zero cutoff one high word early": ("    if (hs < 0x1.0e9p+2f) {", "    if (hs < 0x1.0e8ffep+2f) {"),
            "the host's exp": ("return emu::device_math::fp64::gamma::exp_core(double(x));", "return ::exp(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "exp", CONTROLS))
