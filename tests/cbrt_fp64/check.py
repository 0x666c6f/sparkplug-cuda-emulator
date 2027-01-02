"""Replay a GB10's cbrt of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/cbrt_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"no step of Halley's": ("const double y = plus_high(fma(c, mul(fma(c2, -c, m), q), c),", "const double y = plus_high(fma(0.0, mul(fma(c2, -c, m), q), c),"),
            "one refinement of the quotient less": ("q = fma(fma(g, g, g), r, r)", "q = fma(g, r, r)"),
            "a subnormal not scaled": ("if (!(v >> 52)) v = bits<uint64_t>(mul(bits<double>(v), 0x1p54)), k0 = -18;", "if (v >> 63) k0 = -18;"),
            "0 and the specials computed": ("return xx == x || xx != xx ? xx :", "return xx != xx ? xx :"),
            "the host's cbrt": ("return emu::device_math::Fp64::cbrt(double(x));", "return ::cbrt(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "cbrt", CONTROLS))
