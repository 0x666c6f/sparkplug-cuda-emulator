"""Replay a GB10's norm3d of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/norm3d_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {
    "a NaN's sign cleared by abs": ('  for (int k = 0; k < N; ++k) a[k] = v[k] != v[k] ? v[k] : bits<double>(bits<uint64_t>(v[k]) & 0x7FFFFFFFFFFFFFFFu);', '  for (int k = 0; k < N; ++k) a[k] = bits<double>(bits<uint64_t>(v[k]) & 0x7FFFFFFFFFFFFFFFu);'),
    'the scale one power of 2 off': (
        '  const double scale = bits<double>(uint64_t(top ^ 0x7FD00000u) << 32), ms = F::mul(m, scale);',
        '  const double scale = bits<double>(uint64_t(top ^ 0x7FC00000u) << 32), ms = F::mul(m, scale);'),
    'the scale back one power of 2 off': ('bits<double>(uint64_t(top | 0x100000u) << 32)', 'bits<double>(uint64_t((top | 0x100000u) + 0x100000u) << 32)'),
    'the sum not compared': ('(sum > m ? back : sum)', 'back'),
    "the host's root of the sum": ('return emu::device_math::norm_fp64<3>({double(x), double(y), double(z)}, false);', 'return ::sqrt(double(x) * double(x) + double(y) * double(y) + double(z) * double(z));')}


if __name__ == "__main__": sys.exit(replay.run(HERE, "norm3d", CONTROLS, arity=3, multi_nan_as_class=True))
