"""Replay a GB10's erfcinv of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/erfcinv_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the middle range from 2^-9": ("if (x >= 0x1.fa4d2ad8f904dp-11 && x <= 0x1.ffc0b65aa4e0ep+0) {", "if (x >= 0x1p-9 && x <= 0x1.ffc0b65aa4e0ep+0) {"),
            "the far tail up to 2^-301": (">= bits<float>(0x2B2BFF2Fu)", ">= bits<float>(0x2D2BFF2Fu)"),
            "the near root not refined": ("r = fma(fma(e, 0.375, 0.5), mul(e, t), t)", "r = fma(fma(e, 0.375, 0.5), 0.0, t)"),
            "a NaN's sign turned at the end": ("    return upper && v == v ? -v : v;", "    return upper ? -v : v;"),
            "the far quotient over t + 1.3125": ("add(t, 0x1.59895c30baa54p+0)", "add(t, 0x1.5p+0)")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "erfcinv", CONTROLS))
