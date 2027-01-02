"""Runs tests/installed_driver_launch_attribute_abi/check.py, unchanged, on a machine without CUDA.

    python3 -IB check.py PART CC CXX             package or faults
    python3 -IB check.py record CC CUDA_INCLUDE  writes cuda-13.5.txt from the headers of CUDA 13.5

That check compares the installed cuda.h with CUDA's headers, which continuous integration does not have. cuda-13.5.txt is what its
probe prints with them. Here two headers are made from these numbers alone, with every member at its recorded place, and stand in for
CUDA's. Nothing of the emulator is in them, so a layout that moves in the emulator does not move in what it is compared with.

package   the check with the emulator built, installed and moved
faults    the check with the headers alone, which has to pass, and with one place wrong in the emulator or in the record, which has to fail"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = Path("tests/installed_driver_launch_attribute_abi")
RECORD = HERE / "cuda-13.5.txt"
PASSED = "8 positive probes passed; 8 wrong-offset controls were rejected; 4 ABI reports matched"
HEADERS_ONLY = """cmake_minimum_required(VERSION 3.16)
project(headers LANGUAGES NONE)
install(DIRECTORY emu/ DESTINATION include/cuda-emulator FILES_MATCHING PATTERN "*.h")
"""


def stand_in(record, folder):
    """cuda.h with the three types at the recorded places, and an empty cuda_runtime_api.h."""
    types = {}
    for line in record.splitlines():
        kind, member, value = re.fullmatch(r"(\w+)\.(\w+)=(\d+)", line).groups()
        types.setdefault(kind, {})[member] = int(value)
    text = "#ifndef STAND_IN\n#define STAND_IN\n#define CUDA_VERSION 13050\n"
    for kind, places in types.items():
        text += f"typedef union __attribute__((aligned({places.pop('align')}))) {{\n  char all[{places.pop('size')}];\n"
        for member, at in places.items():
            text += f"  struct {{ {f'char before_{member}[{at}]; ' if at else ''}char {member}; }};\n"
        text += f"}} {kind};\n"
    folder.mkdir()
    (folder / "cuda.h").write_text(text + "#endif\n")
    (folder / "cuda_runtime_api.h").write_text("")
    return folder


def run(tree, work, cc, cxx, reference):
    """The exit code and the words of the check in that tree."""
    done = subprocess.run([sys.executable, "-IB", tree / FIXTURE / "check.py", work, cc, cxx, reference], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return done.returncode, done.stdout


def once(text, old, new):
    assert text.count(old) == 1, f"{old!r} is there {text.count(old)} times"
    return text.replace(old, new)


def package(cc, cxx, work):
    code, words = run(ROOT, work / "run", cc, cxx, stand_in(RECORD.read_text(), work / "reference"))
    print(words)
    assert code == 0 and PASSED in words, code


def faults(cc, cxx, work):
    record = RECORD.read_text()
    reference = stand_in(record, work / "reference")
    cuda = (ROOT / "emu/include/cuda.h").read_text()
    pad = "  char pad[8 - sizeof(CUlaunchAttributeID)];\n"
    cases = {
        "as it is": (cuda, record),
        "value 8 bytes later in the emulator": (once(cuda, pad, pad + "  char wrong[8];\n"), record),
        "pad 2 bytes later in the emulator": (once(cuda, pad, "  char wrong[2];\n  char pad[2];\n"), record),
        "attrs 8 bytes later in the emulator": (once(cuda, "  CUlaunchAttribute* attrs;\n  unsigned int numAttrs;\n} CUlaunchConfig;", "  void* wrong;\n  CUlaunchAttribute* attrs;\n  unsigned int numAttrs;\n} CUlaunchConfig;"), record),
        "value 4 bytes earlier in the record": (cuda, once(record, "CUlaunchAttribute.value=8\n", "CUlaunchAttribute.value=4\n")),
    }
    for number, (name, (header, numbers)) in enumerate(cases.items()):
        tree = work / f"tree {number}"
        shutil.copytree(ROOT / "emu", tree / "emu")
        shutil.copytree(ROOT / FIXTURE, tree / FIXTURE)
        for folder in ("cmake", "LICENSES"):
            (tree / folder).mkdir()
        for file in ("LICENSE", "NOTICE"):
            (tree / file).write_text("")
        (tree / "CMakeLists.txt").write_text(HEADERS_ONLY)
        (tree / "emu/include/cuda.h").write_text(header)
        used = reference if numbers == record else stand_in(numbers, work / f"reference {number}")
        code, words = run(tree, work / f"run {number}", cc, cxx, used)
        print(f"{name}: exit {code}, {words.strip().splitlines()[0]}")
        if name == "as it is":
            assert code == 0 and PASSED in words
        else:
            assert code != 0 and "ABI report mismatch for c11/driver_first" in words


def record(cc, include):
    assert re.search(r"(?m)^\s*#define\s+CUDA_VERSION\s+13050\b", (Path(include) / "cuda.h").read_text()), "not the headers of CUDA 13.5"
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([cc, "-std=c11", "-w", "-I", include, ROOT / FIXTURE / "probes/c11_driver_first_positive.c", "-o", Path(d) / "a"], check=True)
        RECORD.write_text(subprocess.run([Path(d) / "a"], check=True, text=True, stdout=subprocess.PIPE).stdout)


if __name__ == "__main__":
    part, first, second = sys.argv[1:]
    if part == "record":
        record(first, second)
    else:
        with tempfile.TemporaryDirectory(prefix="driver launch abi ") as d:
            {"package": package, "faults": faults}[part](first, second, Path(d))
