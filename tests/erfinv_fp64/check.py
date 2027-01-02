"""Replay a GB10's erfinv of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/erfinv_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the middle polynomial down to -6.375": ("<= 0xC018FFFFu) p = erfinv_middle(", "<= 0xC0197FFFu) p = erfinv_middle("),
            "the far polynomial from sqrt(-L) = 4.5": ("int32_t(bits<uint64_t>(s) >> 32) > 0x400FFFFF ?", "int32_t(bits<uint64_t>(s) >> 32) > 0x4011FFFF ?"),
            "the logarithm without its corrected quotient": ("const double u = fma(fma(-q, a, fma(q, -2.0, a)), rr, q)", "const double u = fma(fma(-q, a, fma(q, -2.0, a)), 0.0, q)"),
            "1 gives a NaN": ("a == 0x3FF0000000000000u ? __builtin_inf()", "a == 0x3FF0000000000000u ? bits<double>(uint64_t(0xFFF8000000000000u))"),
            "the last coefficient of the middle polynomial in FP32": ("0x1.a755e7c99ae86p+0}", "0x1.a755e8p+0}")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "erfinv", CONTROLS))
