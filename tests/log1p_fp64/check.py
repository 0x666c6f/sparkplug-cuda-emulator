"""Replay a GB10's log1p of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/log1p_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"every number the second way": ("    if (high < 0x1.caaaaap+0f && high > -0x1.b33332p+0f) {", "    if (high != high && false) {"),
            "the split at 1.5, not at the root of 2": ("if (top >= 0x3FF6A09Fu) top -= 0x100000u, ++e;", "if (top >= 0x3FF80000u) top -= 0x100000u, ++e;"),
            "one refinement of the seed less": ("rr = fma(fma(e1, e1, e1), r0, r0)", "rr = fma(e1, r0, r0)"),
            "ln 2 without its low part": ("fma(n, 0x1.abc9e3b39803fp-56, sub(corr, g))", "sub(corr, g)"),
            "the host's log1p": ("return emu::device_math::Fp64::log1p(double(x));", "return ::log1p(double(x));")}


if __name__ == "__main__": sys.exit(replay.run(HERE, "log1p", CONTROLS))
