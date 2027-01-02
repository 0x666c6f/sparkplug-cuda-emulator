"""Replay a GB10's expm1 of a double on the CPU and by itself: it needs g++ and the headers alone. See README.md and ../fp64_replay/replay.py.

    python3 -IB tests/expm1_fp64/check.py [PREFIX]
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("replay", HERE.parent / "fp64_replay" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# name: (text in the header, its replacement)
CONTROLS = {"the series from |x| = 0.4055 on": ("  const bool big = twice >= 0x7FB3E647u;", "  const bool big = twice >= 0x7FC00000u;"),
            "-1 for a NaN": ("return x != x ? F::add(x, x) : int32_t(hi) < 0 ? -1.0 : __builtin_inf();", "return x != x ? -1.0 : int32_t(hi) < 0 ? -1.0 : __builtin_inf();"),
            "subtract one after rounded exp": ("return emu::device_math::fp64::hostlibc::expm1(double(x));", "return emu::device_math::fp64::gamma::exp_core(double(x)) - 1.0;"),
            "the host's expm1": ("return emu::device_math::fp64::hostlibc::expm1(double(x));", "return ::expm1(double(x));")}

if __name__ == "__main__": sys.exit(replay.run(HERE, "expm1", CONTROLS))
