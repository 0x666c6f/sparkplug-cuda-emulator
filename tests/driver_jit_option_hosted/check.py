"""Runs tests/installed_driver_jit_option_abi/check.py, unchanged, on a machine without CUDA.

    python3 -IB check.py PART CC CXX             package or faults
    python3 -IB check.py record CC CUDA_INCLUDE  writes cuda-13.5.txt from the headers of CUDA 13.5

That check compares the installed cuda.h with CUDA's headers, which continuous integration does not have. cuda-13.5.txt has the values
that its probe prints with them and their two declarations. Here a cuda.h is made from that record alone and stands in for CUDA's.

package   the check with the emulator built, installed and moved
faults    the check with the headers alone, which has to pass, and with one thing wrong in the emulator or in the record, which has to fail"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = Path("tests/installed_driver_jit_option_abi")
RECORD = HERE / "cuda-13.5.txt"
PASSED = "8 positive probes passed; 8 incompatible-signature/wrong-enum controls were rejected; 4 ABI reports matched"
HEADERS_ONLY = """cmake_minimum_required(VERSION 3.16)
project(headers LANGUAGES NONE)
install(DIRECTORY emu/ DESTINATION include/cuda-emulator FILES_MATCHING PATTERN "*.h")
"""


def stand_in(record, folder):
    """cuda.h with the recorded values and declarations, and an empty cuda_runtime_api.h."""
    values = [line for line in record.splitlines() if "=" in line]
    declarations = [line for line in record.splitlines() if line.endswith(");")]
    assert len(values) == 37 and len(declarations) == 2, "the record is not whole"
    folder.mkdir()
    (folder / "cuda.h").write_text("\n".join([
        "#ifndef STAND_IN", "#define STAND_IN", "#define CUDA_VERSION 13050", "#define CUDAAPI", "typedef enum { CUDA_SUCCESS = 0 } CUresult;",
        "typedef struct CUmod_st* CUmodule;", "typedef struct CUlinkState_st* CUlinkState;",
        "typedef enum { " + ", ".join(values) + " } CUjit_option;",
        "#ifdef __cplusplus", 'extern "C" {', "#endif", *declarations, "#ifdef __cplusplus", "}", "#endif", "#endif", ""]))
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
    if code:  # its logs go with the temporary folder
        last = max((work / "run/logs").glob("*.log"), key=lambda log: log.stat().st_mtime_ns)
        print(last.name, *[line for line in last.read_text().splitlines() if "error" in line][:20], sep="\n")
    assert code == 0 and PASSED in words, code


def faults(cc, cxx, work):
    record = RECORD.read_text()
    reference = stand_in(record, work / "reference")
    cuda = (ROOT / "emu/include/cuda.h").read_text()
    load = "cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned int numOptions, "
    link = "cuLinkCreate_v2(unsigned int numOptions, CUjit_option* options, void** optionValues, CUlinkState* stateOut"
    # name: the emulator's header, the record, what the first probe that fails says in its log
    cases = {
        "as it is": (cuda, record, None),
        "one value wrong in the emulator": (once(cuda, "CU_JIT_PREC_DIV = 22,", "CU_JIT_PREC_DIV = 23,"), record, "CU_JIT_PREC_DIV_value"),
        "one option more in the emulator": (once(cuda, "  CU_JIT_NUM_OPTIONS\n", "  CU_JIT_WRONG,\n  CU_JIT_NUM_OPTIONS\n"), record, "CU_JIT_NUM_OPTIONS_value"),
        "cuModuleLoadDataEx with another count in the emulator": (once(cuda, load, load.replace("unsigned int", "size_t")), record, "cuModuleLoadDataEx_signature"),
        "cuLinkCreate with const options in the emulator": (once(cuda, link, link.replace("CUjit_option*", "const CUjit_option*")), record, "cuLinkCreate_signature"),
        "one value wrong in the record": (cuda, once(record, "CU_JIT_LTO=20\n", "CU_JIT_LTO=21\n"), "CU_JIT_LTO_value"),
        "cuLinkCreate with const options in the record": (cuda, once(record, "cuLinkCreate(unsigned int numOptions, CUjit_option", "cuLinkCreate(unsigned int numOptions, const CUjit_option"), "cuLinkCreate_signature"),
    }
    for number, (name, (header, words_of_cuda, found)) in enumerate(cases.items()):
        tree = work / f"tree {number}"
        shutil.copytree(ROOT / "emu", tree / "emu")
        shutil.copytree(ROOT / FIXTURE, tree / FIXTURE)
        for folder in ("cmake", "LICENSES"):
            (tree / folder).mkdir()
        for file in ("LICENSE", "NOTICE"):
            (tree / file).write_text("")
        (tree / "CMakeLists.txt").write_text(HEADERS_ONLY)
        (tree / "emu/include/cuda.h").write_text(header)
        used = reference if words_of_cuda == record else stand_in(words_of_cuda, work / f"reference {number}")
        code, words = run(tree, work / f"run {number}", cc, cxx, used)
        print(f"{name}: exit {code}, {words.strip().splitlines()[0]}")
        if found is None:
            assert code == 0 and PASSED in words
        else:
            step = ("installed" if words_of_cuda == record else "cuda") + "-c11-driver_first-positive"
            log = (work / f"run {number}" / "logs" / f"{step}-compile.log").read_text()
            asserted = set(re.findall(r'static assertion failed: "(\w+)"', log))
            assert code != 0 and f"{step} did not compile" in words and asserted == {found}, asserted


def record(cc, include):
    cuda = (Path(include) / "cuda.h").read_text()
    assert re.search(r"(?m)^\s*#define\s+CUDA_VERSION\s+13050\b", cuda), "not the headers of CUDA 13.5"
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([cc, "-std=c11", "-w", "-I", include, ROOT / FIXTURE / "probes/c11_driver_first_positive.c", "-o", Path(d) / "a"], check=True)
        values = subprocess.run([Path(d) / "a"], check=True, text=True, stdout=subprocess.PIPE).stdout
    lines = [line for line in values.splitlines() if ".signature=" not in line]
    for name in ("cuModuleLoadDataEx", "cuLinkCreate"):  # the first declaration is the one that a program sees
        lines.append(" ".join(re.search(r"^CUresult CUDAAPI\s+" + name + r"\([^;]*;", cuda, re.M)[0].split()))
    RECORD.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    part, first, second = sys.argv[1:]
    if part == "record":
        record(first, second)
    else:
        with tempfile.TemporaryDirectory(prefix="driver jit option ") as d:
            {"package": package, "faults": faults}[part](first, second, Path(d))
