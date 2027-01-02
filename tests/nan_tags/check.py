"""Replay a GB10's nan of a double for 53 tags on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/nan_tags/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with copies that read the tag
in another way. Each control has to be refused for exactly the answers that it changes, as a model of the rule tells. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [(bytes.fromhex("" if t == "-" else t).decode(), int(w, 16)) for t, w in map(str.split, (HERE / "tags.txt").read_text().splitlines())]


def rule(tag, octal=True, whole=True, saturate=True, bits=51):
    """the word of nan(tag) by the rule that the header follows, or by one changed part of it"""
    base, digits = 10, tag
    if tag[:2] in ("0x", "0X") and tag[2:]: base, digits = 16, tag[2:]
    elif tag[:1] == "0" and octal: base = 8
    n = 0
    for c in digits:
        d = int(c, 16) if c in "0123456789abcdefABCDEF" else 99
        if d >= base:
            if whole: return 0x7FF8000000000000
            break
        n = n * base + d
    if n >> 64: n = 2**64 - 1 if saturate else n % 2**64
    return 0x7FF8000000000000 | (n & (1 << bits) - 1)


# name: (text in the header, its replacement, the rule of the copy)
FIX = "static inline double cuda_emu_nan(const char* tag) { return emu::bits<double>(0x7FF8000000000000u | (cuda_emu_nan_tag(tag) & 0x7FFFFFFFFFFFFu)); }"
TOP = "  return high ? ~uint64_t(0) : n;"
CONTROLS = {"a leading 0 read as decimal": ("  else if (tag[0] == '0') base = 8;", "  else if (false) base = 8;", dict(octal=False)),
            "the characters behind a number left out": ("    if (d >= base) return 0;", "    if (d >= base) break;", dict(whole=False)),
            "a number too large taken modulo 2^64": (TOP, "  return n;", dict(saturate=False)),
            "a payload of 50 bits": (FIX, FIX.replace("0x7FFFFFFFFFFFFu", "0x3FFFFFFFFFFFFu"), dict(bits=50))}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    due = 0
    if control:
        text, (old, new, how) = (emu / "device_math.h").read_text(), CONTROLS[control]
        if text.count(old) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
        due = 2 * sum(rule(t, **how) != w for t, w in ROWS)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "tags.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 2 * len(ROWS) and refused == (total if wrong else due)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else f', NOT as due ({due})'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 53 and all(rule(t) == w for t, w in ROWS)  # the table is the rule
    assert all(2 * sum(rule(t, **how) != w for t, w in ROWS) for _, _, how in CONTROLS.values())  # each control changes an answer
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
