# SPDX-License-Identifier: Apache-2.0
"""tests/cluster_async_peer/check.cpp built against a relocated install.

    python3 -IB installed.py BUILD_DIR CONFIG             the plain build and the cuda_emulator::races build pass
    python3 -IB installed.py --wrong-rank BUILD_DIR CONFIG  built with CLUSTER_ASYNC_PEER_HOP=2 (each block reads rank + 2):
                                                            all 16 launches have to fail the defined reference

The check is the emulator's own: a peer reads distributed shared memory after __pipeline_memcpy_async, commit,
wait_prior(0) and the cluster barrier, in 4 layouts under 4 block and warp orders, against a reference computed from the
defined semantics. The fixture has no GB10 capture (its faulty modes are undefined on a device)."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "tests" / "cluster_async_peer" / "check.cpp"
PASS = "cluster_async_peer PASS: 16 launches (5376 bytes) across 4 layouts x 4 schedules match defined reference"
RACES = "cluster_async_peer_races PASS: 64 launches, 16 clean and 48 stopped with the expected message"


def consumers(build_dir, build_type, work, hop):
    stage, prefix = work / "stage-prefix", work / "relocated-package"
    src, bld, run_dir = work / "consumer", work / "consumer-build", work / "relocated-run"
    src.mkdir()
    run_dir.mkdir()
    subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(stage), "--config", build_type],
                   check=True, capture_output=True, text=True)
    shutil.move(str(stage), str(prefix))
    if stage.exists():
        sys.exit(f"FAIL staging prefix still exists after relocation: {stage}")
    subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)
    shutil.copy2(SOURCE, src / "check.cpp")
    define = f"target_compile_definitions({{0}} PRIVATE CLUSTER_ASYNC_PEER_HOP={hop}u)\n" if hop != 1 else ""
    lists = ["cmake_minimum_required(VERSION 3.16)\nproject(cluster_async_peer_consumer LANGUAGES CXX)\n",
             "find_package(cuda_emulator 0.2 REQUIRED)\n"]
    for name, library in (("cluster_async_peer", "cuda_emulator"), ("cluster_async_peer_races", "races")):
        lists.append(f"add_executable({name} check.cpp)\ntarget_link_libraries({name} PRIVATE cuda_emulator::{library})\n")
        lists.append(define.format(name))
    (src / "CMakeLists.txt").write_text("".join(lists))
    subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                    f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
    built = subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], capture_output=True, text=True)
    if built.returncode != 0:
        sys.exit(f"FAIL the installed consumers did not build\n{built.stdout[-3000:]}{built.stderr[-3000:]}")
    for name in ("cluster_async_peer", "cluster_async_peer_races"):
        shutil.move(str(bld / name), str(run_dir / name))
    shutil.rmtree(bld)
    shutil.rmtree(src)
    return run_dir


def run(binary):
    return subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)


def nominal(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-async-peer-installed-") as tmp:
        run_dir = consumers(build_dir, build_type, Path(tmp), 1)
        plain, races = run(run_dir / "cluster_async_peer"), run(run_dir / "cluster_async_peer_races")
        if plain.returncode or plain.stderr or not plain.stdout.startswith(PASS):
            sys.exit(f"FAIL relocated cluster_async_peer (rc={plain.returncode})\n{plain.stdout}{plain.stderr[-3000:]}")
        if races.returncode or races.stderr or races.stdout.strip() != RACES:
            sys.exit(f"FAIL relocated cluster_async_peer_races (rc={races.returncode})\n{races.stdout}{races.stderr[-3000:]}")
        print(f"relocated installed consumers ({build_type}) PASS: {plain.stdout.strip()}; {races.stdout.strip()}")


def wrong_rank(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-async-peer-installed-wrong-rank-") as tmp:
        run_dir = consumers(build_dir, build_type, Path(tmp), 2)
        plain = run(run_dir / "cluster_async_peer")
        refused = [l for l in plain.stderr.splitlines() if l.startswith("FAIL defined reference ")]
        if plain.returncode != 1 or len(refused) != 16:
            sys.exit(f"FAIL reading rank + 2 was not refused in all 16 launches (rc={plain.returncode}, "
                     f"{len(refused)} refused)\n{plain.stdout}{plain.stderr[-3000:]}")
        print(f"wrong-rank control ({build_type}) PASS: reading rank + 2 fails the defined reference in all 16 launches")


def main():
    if len(sys.argv) == 3:
        nominal(Path(sys.argv[1]).resolve(), sys.argv[2] or "Release")
    elif len(sys.argv) == 4 and sys.argv[1] == "--wrong-rank":
        wrong_rank(Path(sys.argv[2]).resolve(), sys.argv[3] or "Release")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
