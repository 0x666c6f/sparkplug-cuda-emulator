# SPDX-License-Identifier: Apache-2.0
"""cluster_dsmem_atomics_12block against GB10 gate 3976: the check, its wrong-rank control, and both from a relocated install.

    python3 -IB check.py BINARY                      --capture prints gb10-3976.txt byte for byte (24 block records, 5112
                                                     fields, and the summary: every field equals the reference), exit 0
    python3 -IB check.py --control BINARY            --capture --wrong-rank: exit 1, stdout gb10-3976-wrong-rank.txt byte
                                                     for byte, and exactly 1008 of the 5112 fields differ from the intended
                                                     mapping (each equal to the wrong mapping's)
    python3 -IB check.py --installed BUILD CONFIG    check.cpp built against a relocated install: both of the above"""

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SUMMARY = ("cluster_dsmem_atomics_12block: 24 blocks in 2 clusters of 12, 12 32-bit and 4 64-bit atomics on peer rank "
           "(5r + 7) mod 12, 5112 fields equal to the reference\n")
CONTROL = "FAIL: 1008 of 5112 fields differ from the intended mapping\n"
GB10 = (HERE / "gb10-3976.txt").read_text()
GB10_WRONG = (HERE / "gb10-3976-wrong-rank.txt").read_text()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fields(text):
    return [w for l in text.splitlines() if l.startswith("BLOCK ") for w in l.split()[3:]]


def run(argv):
    return subprocess.run(argv, capture_output=True, text=True, timeout=120)


def nominal(binary, what):
    done = run([str(binary), "--capture"])
    if done.returncode or done.stderr or not done.stdout.endswith(SUMMARY):
        sys.exit(f"FAIL {what} (exit {done.returncode})\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    if done.stdout != GB10:
        print(f"GB10 mismatch: expected={digest(GB10)} observed={digest(done.stdout)}", flush=True)
        sys.exit(f"FAIL {what}: the block records are not those of GB10 gate 3976")


def control(binary, what):
    done = run([str(binary), "--capture", "--wrong-rank"])
    if done.returncode != 1 or done.stderr != CONTROL:
        sys.exit(f"FAIL {what}: the wrong-rank control was not found as required (exit {done.returncode})\n{done.stderr[-2000:]}")
    if done.stdout != GB10_WRONG:
        print(f"GB10 mismatch: expected={digest(GB10_WRONG)} observed={digest(done.stdout)}", flush=True)
        sys.exit(f"FAIL {what}: the wrong-rank records are not those of GB10 gate 3976")
    moved = sum(a != b for a, b in zip(fields(GB10), fields(done.stdout)))
    if moved != 1008 or len(fields(done.stdout)) != 5112:
        sys.exit(f"FAIL {what}: {moved} fields moved, not 1008 of 5112")


def installed(build, config):
    with tempfile.TemporaryDirectory(prefix="cluster-dsmem-atomics-12block-") as tmp:
        work = Path(tmp)
        subprocess.run(["cmake", "--install", build, "--prefix", str(work / "stage"), "--config", config],
                       check=True, capture_output=True, text=True)
        prefix = work / "relocated package"
        shutil.move(str(work / "stage"), str(prefix))
        src = work / "consumer"
        src.mkdir()
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(cluster_dsmem_atomics_12block_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\nadd_executable(check check.cpp)\n"
            "target_link_libraries(check PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(work / "build"), f"-DCMAKE_BUILD_TYPE={config}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(work / "build")], check=True, capture_output=True, text=True)
        binary = work / "check"
        shutil.move(str(work / "build" / "check"), str(binary))
        shutil.rmtree(work / "build")
        shutil.rmtree(src)
        nominal(binary, "installed cluster_dsmem_atomics_12block")
        control(binary, "installed cluster_dsmem_atomics_12block")
    print(f"cluster_dsmem_atomics_12block_installed PASS ({config}): the relocated install's build gave GB10 gate "
          "3976's 5112 fields; the wrong-rank control gave the GB10's and moved 1008")


def main():
    if len(sys.argv) == 2:
        nominal(sys.argv[1], "cluster_dsmem_atomics_12block")
        print("cluster_dsmem_atomics_12block PASS: 24 block records, 5112 fields, equal to GB10 gate 3976 and to the reference")
    elif len(sys.argv) == 3 and sys.argv[1] == "--control":
        control(sys.argv[2], "cluster_dsmem_atomics_12block")
        print("cluster_dsmem_atomics_12block_control PASS: rank (5r + 8) mod 12 moved 1008 of 5112 fields")
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(sys.argv[2], sys.argv[3] or "Release")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
