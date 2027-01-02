# SPDX-License-Identifier: Apache-2.0
"""Hold check.cpp to what it printed on a GB10 (gb10.txt, one line per case; gpuq gate in README.md).

    python3 -IB check.py BINARY                    each case: a line that the GB10 printed with no error is the
                                                   emulator's stdout byte for byte; where the GB10 gave 716 or 700,
                                                   the emulator stops with that number and the instruction's name
    python3 -IB check.py --control BINARY          a model of rank 1's bytes, reading the low 32 bits of the
                                                   address, gives the GB10's lines; the same model honouring the high
                                                   bits does not, and neither does the emulator
    python3 -IB check.py --installed BUILD CONFIG  check.cpp built against a relocated install, held to gb10.txt

gpuq3086.txt is an earlier GB10 run of cases 0 to 8 by another probe; gb10.txt has to agree with it."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
GB10 = (HERE / "gb10.txt").read_text().splitlines()
EARLIER = (HERE / "gpuq3086.txt").read_text().splitlines()
ILLEGAL = "700 an illegal memory access was encountered"
STOPS = {"716": ("misaligned address", "(716)"), "700": ("an illegal memory access was encountered", "(700)")}
NAMES = {0: "ld.", 1: "ld.", 2: "ld.", 6: "atom/red.", 7: "st.", 8: "ld."}
HIGH = {3: 1 << 32, 4: 1 << 40, 9: 1 << 32, 10: 1 << 40, 11: (1 << 32) | (1 << 40), 12: 0xFFFFFFFF << 32}


def lines_agree():
    if len(GB10) != 13 or any(not GB10[c].startswith(f"case {c}: ") for c in range(13)):
        sys.exit("FAIL gb10.txt does not have cases 0 to 12")
    for c, line in enumerate(EARLIER):
        if GB10[c] != line:
            sys.exit(f"FAIL case {c}: gb10.txt and gpuq 3086 differ\n  {GB10[c]}\n  {line}")


def case(binary, c):
    return subprocess.run([binary, str(c)], capture_output=True, text=True, timeout=120)


def model(c, honour):
    """The line of case c, from rank 1's bytes i * 7 + 1 and the mapa address that the GB10 printed."""
    at = int(GB10[5].split()[11], 16)
    if honour and c in HIGH:
        return f"case {c}: {ILLEGAL}"
    mem = bytearray((i * 7 + 1) & 0xFF for i in range(1024))
    word = lambda b: int.from_bytes(mem[b:b + 4], "little")
    v = [0xDEADBEEF] * 4
    offset = {3: 0, 4: 0, 5: 0, 9: 4, 10: 8, 11: 12, 12: 0}[c]
    address = (at + offset) | HIGH.get(c, 0)
    byte = (address & 0xFFFFFFFF) - (at - 64)  # rank 1's window starts 64 bytes below the mapa address
    if c == 10:
        mem[byte:byte + 4] = (0x11223344).to_bytes(4, "little")
    elif c == 11:
        v[0] = word(byte)
        mem[byte:byte + 4] = ((v[0] + 0x01010101) & 0xFFFFFFFF).to_bytes(4, "little")
    else:
        v[0] = word(byte)
    words = v + [0xDEADBEEF, 0xDEADBEEF, at, 0] + [word(64 + 4 * i) for i in range(4)]
    return f"case {c}: 0 no error " + " ".join(f"{w:08x}" for w in words)


def check(binary):
    lines_agree()
    for c, line in enumerate(GB10):
        done = case(binary, c)
        code = line.split()[2]
        if code == "0":
            if done.returncode != 0 or done.stderr or done.stdout != line + "\n":
                sys.exit(f"FAIL case {c}: the emulator printed\n  {done.stdout.strip()}\n  {done.stderr[-300:]}\n"
                         f"where the GB10 printed\n  {line}")
        else:
            text, number = STOPS[code]
            if line != f"case {c}: {code} {text}":
                sys.exit(f"FAIL gb10.txt case {c}: {line}")
            if done.returncode == 0 or number not in done.stderr or NAMES[c] not in done.stderr:
                sys.exit(f"FAIL case {c}: the GB10 gave {code}, and the emulator ended with {done.returncode}:"
                         f" {done.stderr[-300:]}")
    print(f"dsmem_ptx_high_bits PASS: 13 cases as on the GB10, 7 of them with the high bits of the register set or"
          f" none, 6 stops")


def control(binary):
    lines_agree()
    for c in [3, 4, 5, 9, 10, 11, 12]:
        if model(c, False) != GB10[c]:
            sys.exit(f"FAIL the low-32-bit model gives\n  {model(c, False)}\nfor case {c}, not\n  {GB10[c]}")
    honoured = [c for c in HIGH if model(c, True) != GB10[c]]
    if len(honoured) != len(HIGH):
        sys.exit("FAIL honouring the high bits gives the GB10's line for some case: the control sees nothing")
    emulator = [c for c in HIGH if case(binary, c).stdout.strip() != model(c, False)]
    if emulator:
        sys.exit(f"FAIL the emulator does not read the low 32 bits alone in cases {emulator}")
    print(f"dsmem_ptx_high_bits_control PASS: honouring the high bits would change {len(honoured)} of the GB10's lines")


def installed(build, config):
    with tempfile.TemporaryDirectory(prefix="dsmem-ptx-high-bits-") as tmp:
        work = Path(tmp)
        subprocess.run(["cmake", "--install", build, "--prefix", str(work / "stage"), "--config", config or "Release"],
                       check=True, capture_output=True, text=True)
        prefix = work / "relocated package"
        shutil.move(str(work / "stage"), str(prefix))
        src = work / "consumer"
        src.mkdir()
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(dsmem_ptx_high_bits_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\nadd_executable(check check.cpp)\n"
            "target_link_libraries(check PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(work / "build"), f"-DCMAKE_BUILD_TYPE={config or 'Release'}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(work / "build")], check=True, capture_output=True, text=True)
        check(str(work / "build" / "check"))
    print("dsmem_ptx_high_bits_installed PASS: the relocated install's build gave the GB10's lines")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check(sys.argv[1])
    elif len(sys.argv) == 3 and sys.argv[1] == "--control":
        control(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
