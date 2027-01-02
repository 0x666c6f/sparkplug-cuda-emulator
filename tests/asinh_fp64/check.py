"""Replay a GB10's asinh of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/asinh_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the root without its refinement": ("fma(fma(e, 0.375, 0.5), mul(e, r), r)", "fma(0.0, e, r)"),
            "the shortcut from 2^63, not 2^62": ("const bool big = (w >> 32 & 0x7FFFFFFFu) > 0x43DFFFFFu;", "const bool big = (w >> 32 & 0x7FFFFFFFu) > 0x43EFFFFFu;"),
            "no sign given back": ("    return bits<double>((bits<uint64_t>(v) & 0x7FFFFFFFFFFFFFFFu) | (w & 0x8000000000000000u));", "    return v;"),
            "ln 2 left out for a large x": (", v = big ? add(l, 0x1.62e42fefa39efp-1) : l;", ", v = l;"),
            "the host's asinh": ("return emu::device_math::Fp64::asinh(double(x));", "return ::asinh(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "asinh", CONTROLS))
