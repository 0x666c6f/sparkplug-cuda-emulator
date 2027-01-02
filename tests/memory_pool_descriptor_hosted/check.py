"""Runs tests/installed_memory_pool_descriptor_abi, unchanged, on a machine without CUDA.

    python3 -IB check.py PART CXX                 package or faults
    python3 -IB check.py record CXX CUDA_INCLUDE  writes cuda-13.5.txt from the headers of CUDA 13.5

That check compares the installed driver_types.h with CUDA's, which continuous integration does not have. cuda-13.5.txt is what its probe
prints with CUDA's. Here a driver_types.h is made from these numbers alone, with every member at its recorded place, and stands in for CUDA's.

package   run.sh: the emulator built, installed and moved, then the check
faults    the check with the headers alone, which has to pass, and with one thing wrong in the emulator or in the record, which has to fail"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = ROOT / "tests/installed_memory_pool_descriptor_abi"
RECORD = HERE / "cuda-13.5.txt"
ENUMS = {"cudaMemLocationType": "location_type_size", "cudaMemAccessFlags": "access_flags_size",
         "cudaMemAllocationType": "allocation_type_size", "cudaMemAllocationHandleType": "handle_type_size"}
SIZE_OF = {"win32SecurityAttributes": "pointer_size"}  # the others are NAME_size


def stand_in(record, folder):
    """driver_types.h with the three types at the recorded places, and cuda.h with the version."""
    rows = {}
    for line in record.splitlines():
        name, *fields = line.split()
        rows[name] = {key: int(value) for key, value in (field.split("=") for field in fields)}
    assert list(rows) == ["host", "cudaMemLocation", "cudaMemAccessDesc", "cudaMemPoolProps"], "the record is not whole"
    whole = {1: "unsigned char", 2: "unsigned short", 4: "unsigned int", 8: "unsigned long long"}
    text = "#pragma once\n" + "".join(f"enum {name} : {whole[rows['host'][size]]} {{}};\n" for name, size in ENUMS.items())
    for kind, row in list(rows.items())[1:]:
        def member(name):
            size = row[SIZE_OF.get(name, name + "_size")]
            return f"struct {{ {f'char before_{name}[{row[name]}]; ' if row[name] else ''}char {name}[{size}]; }};"
        names = [key for key in row if key not in ("size", "align", "pointer_size") and not key.endswith(("_size", "_align"))]
        inner = [name for name in names if name in ("deviceId", "localityDomainId")]
        text += f"union alignas({row['align']}) {kind} {{\n  char all[{row['size']}];\n"
        text += "".join(f"  {member(name)}\n" for name in names if name not in inner)
        if inner:
            text += "  union { " + " ".join(member(name) for name in inner) + " } localized;\n"
        text += "};\n"
    folder.mkdir()
    (folder / "driver_types.h").write_text(text)
    (folder / "cuda.h").write_text("#define CUDA_VERSION 13050\n")
    return folder


def run(cxx, *command, **more):
    done = subprocess.run([str(part) for part in command], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "CXX": cxx, **more})
    return done.returncode, done.stdout


def once(text, old, new):
    assert text.count(old) == 1, f"{old!r} is there {text.count(old)} times"
    return text.replace(old, new)


def package(cxx, work):
    code, words = run(cxx, "bash", FIXTURE / "run.sh", ROOT, work / "run", CUDA13_INCLUDE=str(stand_in(RECORD.read_text(), work / "reference")))
    print(words)
    assert code == 0 and "RESULT: PASS\n" in words, code


def faults(cxx, work):
    record = RECORD.read_text()
    types = (ROOT / "emu/include/driver_types.h").read_text()
    start = types.index("struct cudaMemPoolProps {")
    end = types.index("};", start)
    pool = types[start:end]

    def in_pool(old, new):
        return types[:start] + once(pool, old, new) + types[end:]
    cases = {  # the emulator's header, the record, what the check has to say
        "as it is": (types, record, "RESULT: PASS\n"),
        "one reserved byte less in the emulator": (in_pool("reserved[53]", "reserved[52]"), record, "cudaMemPoolProps.reserved1: installed 86, CUDA 87"),
        "two members swapped in the emulator": (in_pool(ALLOC + "\n  " + HANDLE, HANDLE + "\n  " + ALLOC), record, "raw cudaMemPoolProps.allocType: expected 2, got 8"),
        "no cudaMemPoolProps in the emulator": (once(types, "struct cudaMemPoolProps {", "struct cudaMemPoolPropsGone {"), record, "baseline GAP: missing declarations: cudaMemPoolProps"),
        "flags at another place in the record": (types, once(record, " flags=8 ", " flags=4 "), "cudaMemAccessDesc.flags: installed 8, CUDA 4"),
    }
    for number, (name, (header, numbers, said)) in enumerate(cases.items()):
        prefix = work / f"prefix{number}"
        shutil.copytree(ROOT / "emu/include", prefix / "include/cuda-emulator/include")
        (prefix / "include/cuda-emulator/include/driver_types.h").write_text(header)
        code, words = run(cxx, sys.executable, "-IB", FIXTURE / "check.py", prefix, stand_in(numbers, work / f"reference{number}"), work / f"run{number}")
        print(f"{name}: exit {code}")
        assert said in words and (code == 0) == (name == "as it is"), words


ALLOC = "enum cudaMemAllocationType allocType;"
HANDLE = "enum cudaMemAllocationHandleType handleTypes;"


def record(cxx, include):
    assert re.search(r"(?m)^\s*#define\s+CUDA_VERSION\s+13050\b", (Path(include) / "cuda.h").read_text()), "not the headers of CUDA 13.5"
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([cxx, "-std=c++17", "-I", include, FIXTURE / "abi_probe.cpp", "-o", Path(d) / "a"], check=True)
        RECORD.write_text(subprocess.run([Path(d) / "a"], check=True, text=True, stdout=subprocess.PIPE).stdout)


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(*sys.argv[2:])
    else:
        with tempfile.TemporaryDirectory(prefix="memory_pool_descriptor_") as d:  # without a space: the check reads names from a dependency file
            {"package": package, "faults": faults}[sys.argv[1]](sys.argv[2], Path(d))
