"""Replay a GB10's normcdf of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/normcdf_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the cut at 30": ("bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu) > 38.5 ?", "bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu) > 30.0 ?"),
            "no correction by the slope": ("if (uint32_t(bits<uint64_t>(y) >> 32) >= 0xBFF00001u) e =", "if (uint32_t(bits<uint64_t>(y) >> 32) > 0xFFFFFFFEu) e ="),
            "-x / sqrt(2) in one part": ("l = fma(y, 0x1.bdd3413b26456p-55, fma(", "l = fma(y, 0.0, fma("),
            "a NaN's sign turned": ("h != h ? h : -h", "-h"),
            "the host's erfc": ("return emu::device_math::Fp64::normcdf(double(x));", "return 0.5 * ::erfc(-double(x) / 1.4142135623730951);")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "normcdf", CONTROLS))
