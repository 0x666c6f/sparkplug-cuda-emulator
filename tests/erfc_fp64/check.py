"""Replay a GB10's erfc of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/erfc_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"0 from 26.5 on": ("wa >> 32 > 0x403B4000u ? 0.0", "wa >> 32 > 0x403A8000u ? 0.0"),
            "exp(-a^2) without the rounding error of a^2": ("    return fma(v, fma(-a, a, -s), v);", "    return fma(v, 0.0 * s, v);"),
            "the quotient over 1 + 2a not corrected": ("    return fma(sub(fma(a, mul(m, -2.0), p), m), cc, m);", "    return fma(sub(fma(a, mul(m, -2.0), p), m), 0.0, m);"),
            "a negative x not taken from 2": ("    return negative ? sub(2.0, v) : v;", "    return v;"),
            "the host's erfc": ("return emu::device_math::Fp64::erfc(double(x));", "return ::erfc(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "erfc", CONTROLS))
