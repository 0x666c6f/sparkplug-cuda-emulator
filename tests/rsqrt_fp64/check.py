"""Replay a GB10's rsqrt of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/rsqrt_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the seed not refined": ("y = fma(fma(err, 0.375, 0.5), mul(r, err), r)", "y = fma(fma(err, 0.375, 0.5), 0.0, r)"),
            "a subnormal not scaled": ("    if (small) x = mul(x, 0x1p54);", "    if (small && x != x) x = mul(x, 0x1p54);"),
            "0 for a negative number": ("    if (a != raw) return bits<double>(uint64_t(0xFFF8000000000000u));", "    if (a != raw) return 0.0;"),
            "the high-word seed alone": ("    const double r = high_unit<true>(x), err = fma(-mul(r, r), x, 1.0), y =", "    const double r = high_unit<true>(x), err = 0.0 * fma(-mul(r, r), x, 1.0), y ="),
            "the host's 1 / sqrt": ("return emu::device_math::Fp64::rsqrt_refined(double(x));", "return 1.0 / ::sqrt(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "rsqrt", CONTROLS))
