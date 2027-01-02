# SPDX-License-Identifier: Apache-2.0
"""Hold probe.cpp to what it printed on a GB10 (gb10.txt, gpuq gate in README.md).

    python3 -IB check.py PROBE                     the probe's stdout has to be gb10.txt byte for byte, exit 0
    python3 -IB check.py --control PROBE           the comparison has to reject the emulator's old answers (a
                                                   scheduling policy of 3 or more accepted, attribute 17 ignored)
    python3 -IB check.py --installed BUILD CONFIG  the same probe built against a relocated install"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GB10 = (HERE / "gb10.txt").read_text()


def run(probe):
    done = subprocess.run([str(probe)], capture_output=True, text=True, timeout=120)
    if done.returncode != 0 or done.stderr:
        sys.exit(f"FAIL the probe ended with {done.returncode}\n{done.stderr}")
    return done.stdout


def compare(observed, expected, what):
    if observed != expected:
        lines = [f"  gb10: {e}\n  emu:  {o}" for e, o in zip(expected.splitlines(), observed.splitlines()) if e != o]
        sys.exit(f"FAIL {what}: {len(lines)} line(s) differ from the GB10\n" + "\n".join(lines[:20]))


def old_answers(text):
    """What the emulator printed before it refused them: policies above LOAD_BALANCING taken, attribute 17 ignored."""
    out = []
    for line in text.splitlines():
        f = line.split()
        if f[:2] == ["launch", "policy"] and f[2] not in ("0", "1", "2"):
            f[6] = "0"
        elif f[:2] == ["launch", "portable"] and f[2] != "none":
            f[8] = "912" if f[4] == "16" else "0"
        out.append(" ".join(f))
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) == 2:
        compare(run(sys.argv[1]), GB10, "driver_cluster_policy_portable")
        print(f"driver_cluster_policy_portable PASS: {len(GB10.splitlines())} lines equal to the GB10")
    elif len(sys.argv) == 3 and sys.argv[1] == "--control":
        wrong = old_answers(GB10)
        if wrong == GB10:
            sys.exit("FAIL the control changed nothing")
        if run(sys.argv[2]) == wrong:
            sys.exit("FAIL the emulator still gives its old answers")
        try:
            compare(wrong, GB10, "control")
        except SystemExit as stop:
            print(f"control PASS: the old answers are rejected ({str(stop).splitlines()[0]})")
            return
        sys.exit("FAIL the comparison accepted the old answers")
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        with tempfile.TemporaryDirectory(prefix="driver-cluster-policy-portable-") as tmp:
            work = Path(tmp)
            subprocess.run(["cmake", "--install", sys.argv[2], "--prefix", str(work / "stage"), "--config",
                            sys.argv[3] or "Release"], check=True, capture_output=True, text=True)
            prefix = work / "relocated package"
            shutil.move(str(work / "stage"), str(prefix))
            src = work / "consumer"
            src.mkdir()
            shutil.copy2(HERE / "probe.cpp", src / "probe.cpp")
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\nproject(driver_cluster_policy_portable_consumer LANGUAGES CXX)\n"
                "find_package(cuda_emulator 0.2 REQUIRED)\nadd_executable(probe probe.cpp)\n"
                "target_link_libraries(probe PRIVATE cuda_emulator::cuda_emulator)\n")
            subprocess.run(["cmake", "-S", str(src), "-B", str(work / "build"), f"-DCMAKE_BUILD_TYPE={sys.argv[3] or 'Release'}",
                            f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
            subprocess.run(["cmake", "--build", str(work / "build")], check=True, capture_output=True, text=True)
            compare(run(work / "build" / "probe"), GB10, "installed probe")
        print("driver_cluster_policy_portable_installed PASS: the relocated install's probe printed the GB10's lines")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
