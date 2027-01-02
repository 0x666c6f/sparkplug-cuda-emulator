"""Replay a GB10's acosh of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/acosh_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the root without its last refinement": ("root = fma(fma(q, -q, s), z, q)", "root = fma(0.0, z, q)"),
            "x - 1 up to 2^53 the first way": ("const bool big = th > 0x432FFFFFu;", "const bool big = th > 0x433FFFFFu;"),
            "a root for x - 1 = 0 too": ("th == 0u ? 0.0 : root", "root"),
            "ln 2 left out for a large x": ("return big ? add(l, 0x1.62e42fefa39efp-1) : l;", "return l;"),
            "the host's acosh": ("return emu::device_math::Fp64::acosh(double(x));", "return ::acosh(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "acosh", CONTROLS))
