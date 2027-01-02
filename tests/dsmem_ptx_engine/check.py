# SPDX-License-Identifier: Apache-2.0
"""Hold check.cpp to what it printed on a GB10 (gb10.txt; gpuq gate in README.md).

    python3 -IB check.py BINARY                    stdout is gb10.txt byte for byte, exit 0, empty stderr
    python3 -IB check.py --control BINARY          with --wrong-rank the loads come from another rank: the thread
                                                   records have to differ from gb10.txt, and nothing else
    python3 -IB check.py --installed BUILD CONFIG  check.cpp built against a relocated install, held to gb10.txt"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
GB10 = (HERE / "gb10.txt").read_text()


def run(argv):
    done = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    if done.returncode != 0 or done.stderr:
        sys.exit(f"FAIL {' '.join(argv)} ended with {done.returncode}\n{done.stderr[-2000:]}")
    return done.stdout


def same(observed, what):
    if observed != GB10:
        wrong = [(e, o) for e, o in zip(GB10.splitlines(), observed.splitlines()) if e != o]
        shown = "\n".join(f"  gb10: {e[:150]}\n  emu:  {o[:150]}" for e, o in wrong[:6])
        sys.exit(f"FAIL {what}: {len(wrong)} line(s) differ from the GB10\n{shown}")


def main():
    if len(sys.argv) == 2:
        same(run([sys.argv[1]]), "dsmem_ptx_engine")
        print(f"dsmem_ptx_engine PASS: {len(GB10.splitlines())} lines equal to the GB10")
    elif len(sys.argv) == 3 and sys.argv[1] == "--control":
        wrong = run([sys.argv[2], "--wrong-rank"])
        lines = [(e, o) for e, o in zip(GB10.splitlines(), wrong.splitlines()) if e != o]
        if not lines or any(not e.startswith("THREAD ") for e, _ in lines):
            sys.exit(f"FAIL the wrong-rank control changed {len(lines)} line(s), not only thread records")
        print(f"control PASS: loading from the wrong rank changes {len(lines)} thread records")
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        with tempfile.TemporaryDirectory(prefix="dsmem-ptx-engine-") as tmp:
            work = Path(tmp)
            subprocess.run(["cmake", "--install", sys.argv[2], "--prefix", str(work / "stage"), "--config",
                            sys.argv[3] or "Release"], check=True, capture_output=True, text=True)
            prefix = work / "relocated package"
            shutil.move(str(work / "stage"), str(prefix))
            src = work / "consumer"
            src.mkdir()
            shutil.copy2(HERE / "check.cpp", src / "check.cpp")
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\nproject(dsmem_ptx_engine_consumer LANGUAGES CXX)\n"
                "find_package(cuda_emulator 0.2 REQUIRED)\nadd_executable(check check.cpp)\n"
                "target_link_libraries(check PRIVATE cuda_emulator::cuda_emulator)\n")
            subprocess.run(["cmake", "-S", str(src), "-B", str(work / "build"),
                            f"-DCMAKE_BUILD_TYPE={sys.argv[3] or 'Release'}", f"-DCMAKE_PREFIX_PATH={prefix}"],
                           check=True, capture_output=True, text=True)
            subprocess.run(["cmake", "--build", str(work / "build")], check=True, capture_output=True, text=True)
            same(run([str(work / "build" / "check")]), "installed dsmem_ptx_engine")
        print("dsmem_ptx_engine_installed PASS: the relocated install's build printed the GB10's lines")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
