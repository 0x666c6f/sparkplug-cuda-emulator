"""Replay a GB10's sinpi of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/sinpi_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the cosine series for every n": ("  const bool odd = i & 1;", "  const bool odd = i | 1;"),
            "no sign from the second bit of n": ("  return i & 2 ? Fp64::sub(0.0, v) : v;", "  return v;"),
            "pi in one part": ("Fp64::fma(t, 0x1.921fb54442d18p+1, Fp64::mul(t, 0x1.1a62633145c07p-53))", "Fp64::mul(t, 0x1.921fb54442d18p+1)"),
            "a whole x computed": ("return x == whole_fp64<kCut>(x) ? Fp64::mul(x, 0.0) : w;", "return w;"),
            "the host's sin of pi x": ("return emu::device_math::fp64::sinpi(double(x));", "return ::sin(0x1.921fb54442d18p+1 * double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "sinpi", CONTROLS))
