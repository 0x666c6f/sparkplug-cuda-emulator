"""Replay a GB10's cospi of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/cospi_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"sin for an even n, as sinpi": ("  const double v = i & 1 ? sin_series(a, s) : cos_series(s);", "  const double v = i & 1 ? cos_series(s) : sin_series(a, s);"),
            "the sign from n, not n + 1": ("  return (uint32_t(i) + 1u) & 2u ? Fp64::sub(0.0, v) : v;", "  return (uint32_t(i) + 0u) & 2u ? Fp64::sub(0.0, v) : v;"),
            "no x * 0 from 2^53 on": ("  if ((uint32_t(bits<uint64_t>(x) >> 32) << 1) > 0x86800000u) x = Fp64::mul(x, 0.0);", "  if (x != x) x = Fp64::mul(x, 0.0);"),
            "the cosine's last step to 1 - 2^-53": ("return Fp64::fma(Fp64::poly(s, -0x1.8ff8320fd8164p-37, kC), s, 1.0);", "return Fp64::fma(Fp64::poly(s, -0x1.8ff8320fd8164p-37, kC), s, 0x1.fffffffffffffp-1);"),
            "the host's cos of pi x": ("return emu::device_math::fp64::cospi(double(x));", "return ::cos(0x1.921fb54442d18p+1 * double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "cospi", CONTROLS))
