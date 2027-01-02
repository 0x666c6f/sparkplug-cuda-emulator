"""Replay a GB10's erfcx of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/erfcx_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the polynomial up to |x| = 64": ("< 0x40400000u) y = erfc_scaled", "< 0x40500000u) y = erfc_scaled"),
            "exp(x^2) in one factor up to 745": ("      if (bits<float>(hs) < bits<float>(0x40874800u)) {", "      if (hs == 0u) {"),
            "2 exp(x^2) without the rounding error of x^2": ("sub(fma(d, fma(x, x, -s), d), y)", "sub(fma(d, 0.0 * s, d), y)"),
            "a negative x as a positive one": ("    if (int32_t(w >> 32) > -1) return y;", "    if (w | 1u) return y;"),
            "the series with 0.5625 for 1/sqrt(pi)": ("mul(r, 0x1.20dd750429b6dp-1)", "mul(r, 0x1.2p-1)")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "erfcx", CONTROLS))
