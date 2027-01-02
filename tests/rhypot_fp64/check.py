"""Replay a GB10's rhypot of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/rhypot_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {
    'the words not ordered': ('const double lo = bits<double>(ay < ax ? ay : ax), hi = bits<double>(ax > ay ? ax : ay);', 'const double lo = bits<double>(ay), hi = bits<double>(ax);'),
    'the root not refined': ('v = F::mul(scale, F::fma(F::fma(e, 0.375, 0.5), F::mul(e, r), r));', 'v = F::mul(scale, F::fma(F::fma(e, 0.375, 0.5), 0.0, r));'),
    'no 0 for an infinite smaller one': ('  return lo == __builtin_inf() ? 0.0 : s;', '  return s;'),
    "a NaN's sign cleared by abs": ('const uint64_t ax = x != x ? bits<uint64_t>(x) : bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu, ay = y != y ? bits<uint64_t>(y) : bits<uint64_t>(y) & 0x7FFFFFFFFFFFFFFFu;', 'const uint64_t ax = bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu, ay = bits<uint64_t>(y) & 0x7FFFFFFFFFFFFFFFu;'),
    "the host's 1 / hypot": ('return emu::device_math::rhypot_fp64(double(x), double(y));', 'return 1.0 / ::hypot(double(x), double(y));')}


if __name__ == "__main__": sys.exit(replay.run(HERE, "rhypot", CONTROLS, arity=2, multi_nan_as_class=True))
