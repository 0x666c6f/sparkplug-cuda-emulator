"""Replay a GB10's sincospi of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/sincospi_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement), for each answer
BOTH = {"no sign from the second bit of n": ("const uint64_t flip = i & 2 ? 0x8000000000000000u : 0u;", "const uint64_t flip = i & 2 ? 0u : 0u;"),
        "pi in one part": ("Fp64::fma(d, 0x1.921fb54442d18p+1, Fp64::mul(d, 0x1.1a62633145c07p-53))", "Fp64::mul(d, 0x1.921fb54442d18p+1)")}
SINE = {**BOTH, "no swap for an odd n": ("bits<uint64_t>(i & 1 ? c : si) ^ flip", "bits<uint64_t>(si) ^ flip"),
        "the sine of a whole x computed": ("  *sp = x == whole_fp64<kCut>(x) ? Fp64::mul(x, 0.0) : sv;", "  *sp = sv;")}
COSINE = {**BOTH, "no x * 0 from 2^53 on": ("  if ((uint32_t(bits<uint64_t>(x) >> 32) << 1) > 0x86800000u) x = Fp64::mul(x, 0.0);", "  if (x != x) x = Fp64::mul(x, 0.0);"),
          "the swapped sine not negated": ("bits<double>(bits<uint64_t>(si) ^ 0x8000000000000000u)", "si"),
          "no + 0 for the cosine": ("  *cp = Fp64::add(cv, 0.0);", "  *cp = cv;")}


if __name__ == "__main__":
    sine = replay.run(HERE, "sincospi_sin", SINE, "edges-sin.txt", "families-sin.txt")
    sys.exit(replay.run(HERE, "sincospi_cos", COSINE, "edges-cos.txt", "families-cos.txt") or sine)
