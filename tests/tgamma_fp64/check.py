"""Replay a GB10's tgamma of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/tgamma_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"Stirling's formula from 3.5 on": ("    if (hf < 0x1.2p+1f) {", "    if (hf < 0x1.18p+1f) {"),
            "the pow in one factor down to -185": ("hf > -0x1.c3c8p+1f || hf != hf ? d241 : F::plus_high(d241, 0xFFF00000u)", "hf == hf ? d241 : F::plus_high(d241, 0xFFF00000u)"),
            "the zeros below -185 with the other sign": ("return F::sub(f, F::add(h, h)) == 1.0 ? -0.0 : 0.0;", "return F::sub(f, F::add(h, h)) == 1.0 ? 0.0 : -0.0;"),
            "the logarithm without its low part": ("  lo = F::add(l74, F::sub(h70, h75));", "  lo = F::sub(l74, l74);"),
            "the host's tgamma": ("return emu::device_math::fp64::tgamma(double(x));", "return ::tgamma(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "tgamma", CONTROLS))
