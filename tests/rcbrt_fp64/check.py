"""Replay a GB10's rcbrt of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/rcbrt_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"no correction step": ("fma(fma(d, 0x1.c71c71c71c71cp-3, 0x1.5555555555555p-2), mul(d, c), c)", "fma(fma(d, 0.0, 0.0), mul(d, c), c)"),
            "the correction without its 2/9": ("fma(d, 0x1.c71c71c71c71cp-3, 0x1.5555555555555p-2)", "fma(d, 0.0, 0x1.5555555555555p-2)"),
            "d without the rounding error of m c": ("fma(c2, -fma(m, c, -p), fma(c2, -p, 1.0))", "fma(c2, -0.0, fma(c2, -p, 1.0))"),
            "0 and the infinities computed": ("const uint64_t out = xx == x ?", "const uint64_t out = xx != xx && xx == x ?"),
            "the reciprocal of the host's cbrt": ("return emu::device_math::Fp64::rcbrt(double(x));", "return 1.0 / ::cbrt(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "rcbrt", CONTROLS))
