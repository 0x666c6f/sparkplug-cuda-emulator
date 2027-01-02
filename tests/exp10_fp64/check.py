"""Replay a GB10's exp10 of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/exp10_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"log10 2 in one part": ("fma(n, 0x1.9dc1da994fd21p-59, fma(n, -0x1.34413509f79ffp-2, x))", "fma(n, 0.0, fma(n, -0x1.34413509f79ffp-2, x))"),
            "ln 10 in one part": ("fma(g, 0x1.26bb1bbb55516p+1, mul(g, -0x1.f48ad494ea3e9p-53))", "mul(g, 0x1.26bb1bbb55516p+1)"),
            "one factor of 2^j up to 323.6": ("      if (hs < 0x1.e8737p+1f) {", "      if (hs != hs) {"),
            "0 for a NaN": ("v = x != x ? add(x, x) :", "v = x != x ? 0.0 :"),
            "the host's pow(10, x)": ("return emu::device_math::Fp64::exp10(double(x));", "return ::pow(10.0, double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "exp10", CONTROLS))
