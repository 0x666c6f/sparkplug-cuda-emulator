# SPDX-License-Identifier: Apache-2.0
"""The 3D 2x2x2 cluster exchange of tests/cluster, from a relocated install, under the 6 schedule orders of
tests/cluster_schedule_orders/orders.py.

    python3 -IB installed.py BUILD_DIR [BUILD_TYPE]

It installs the build, moves the package, checks it with tools/check_core.py --package, builds the unchanged
../cluster/replay.cpp and ../cluster/kernels.h against that package alone, moves the binary and removes the trees.
Under each order (the default, ascending/ascending, descending/descending, seeded:5/seeded:7,
seeded:11/interleaved:3 and descending/interleaved:1), "exchange 4x2x4 by 2x2x2, 96 threads" (32 blocks in 4
clusters of 2x2x2; in 10 rounds of steps 1 to 10, each block reads from rank (r + step) % 8 and writes to
rank (r - step) % 8, so every block reaches each of its 7 peers, across the z planes too) has to have the SHA-256 that
../cluster/gb10.json holds from the GB10, and its bytes have to be the same in every order.

Control (1D, out of range of the right peer): the launch that reads one block further ("exchange 6x1x1 by 3x1x1,
64 threads, the wrong block", which the GB10 ran too) has to match its own GB10 digest and fail the right one, in
every order.

Control (same shape, wrong z peer): in the 2x2x2 words, the records of the blocks at rel (0,0,0) and (0,0,1) of the
first cluster (ranks 0 and 4, blocks 0 and 8) are swapped in all 10 rounds, as if the z planes were exchanged. Every
changed word has to be one of theirs, the SHA-256 is no longer the GB10's, and swapping back has to give the GB10's
bytes, in every order."""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLUSTER = ROOT / "tests" / "cluster"
# (block order, warp order); None: the variable is not set. As in tests/cluster_schedule_orders/orders.py.
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]
CASE = "exchange 4x2x4 by 2x2x2, 96 threads"
WRONG, RIGHT = "exchange 6x1x1 by 3x1x1, 64 threads, the wrong block", "exchange 6x1x1 by 3x1x1, 64 threads"


def build_type_of(build_dir, explicit):
    if explicit:
        return explicit
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("CMAKE_BUILD_TYPE:") and line.split("=", 1)[1].strip():
                return line.split("=", 1)[1].strip()
    return "Release"


def results(data):
    found, at = {}, 0
    while at < len(data):
        name, words = struct.unpack_from("<2I", data, at)
        at += 8
        key = data[at:at + name].decode()
        at += name
        if key in found or at + 4 * words > len(data) or not words:
            sys.exit(f"FAIL a damaged replay output at {key!r}")
        found[key] = data[at:at + 4 * words]
        at += 4 * words
    return found


def shape(text):
    return tuple(int(v) for v in text.split("x"))


THREADS, ROUNDS, BLOCKS = 96, 10, 32
PEERS = (0, 8)  # blocks (0,0,0) and (0,0,1): ranks 0 and 4 of cluster (0,0,0)


def swap_peers(raw):
    """The two blocks' words exchanged in every round; applying it twice gives the words back."""
    out = bytearray(raw)
    a, b = (4 * p * THREADS for p in PEERS)
    for r in range(ROUNDS):
        base = 4 * r * BLOCKS * THREADS
        n = 4 * THREADS
        out[base + a:base + a + n], out[base + b:base + b + n] = raw[base + b:base + b + n], raw[base + a:base + a + n]
    return bytes(out)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    build_dir = Path(sys.argv[1]).resolve()
    build_type = build_type_of(build_dir, sys.argv[2] if len(sys.argv) == 3 else "")
    golden = json.loads((CLUSTER / "gb10.json").read_text())
    if golden[WRONG] == golden[RIGHT] or golden[CASE][0] != 32 * 96 * 10:
        sys.exit("FAIL gb10.json lacks the 3D exchange or a wrong block that differs from the right one")
    with tempfile.TemporaryDirectory(prefix="cluster-exchange-3d-installed-") as tmp:
        work = Path(tmp)
        stage, package, src, bld, run_dir = (work / n for n in ("stage", "package", "consumer", "consumer-build", "run"))
        src.mkdir()
        run_dir.mkdir()
        cmd = ["cmake", "--install", str(build_dir), "--prefix", str(stage)] + (["--config", build_type] if build_type else [])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        shutil.move(str(stage), str(package))
        if stage.exists():
            sys.exit("FAIL the staging prefix still exists after the move")
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(package)], check=True)
        for f in ("replay.cpp", "kernels.h"):
            shutil.copy2(CLUSTER / f, src / f)
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_exchange_3d_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_replay_consumer replay.cpp)\n"
            "target_link_libraries(cluster_replay_consumer PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={package}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], check=True, capture_output=True, text=True)
        binary = run_dir / "cluster_replay_consumer"
        shutil.move(str(bld / "cluster_replay_consumer"), str(binary))
        shutil.rmtree(bld)
        shutil.rmtree(src)

        first = None
        for blocks_order, warps_order in ORDERS:
            label = f"block order {blocks_order} and warp order {warps_order}"
            out = run_dir / "out"
            env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
            if blocks_order:
                env["CUDA_EMU_BLOCK_ORDER"] = blocks_order
            if warps_order:
                env["CUDA_EMU_WARP_ORDER"] = warps_order
            done = subprocess.run([str(binary), str(out), "12", "1"], env=env, capture_output=True, text=True, timeout=120)
            if done.returncode or done.stderr:
                sys.exit(f"FAIL the relocated replay under {label} returned {done.returncode}\n{done.stderr[:2000]}")
            found = results(out.read_bytes())
            out.unlink()
            digest = lambda name: [len(found.get(name, b"")) // 4, hashlib.sha256(found.get(name, b"")).hexdigest()]
            if digest(CASE) != golden[CASE]:
                sys.exit(f"FAIL {CASE} under {label} is not the GB10's words")
            if first is None:
                first = found[CASE]
            elif found[CASE] != first:
                sys.exit(f"FAIL {CASE} under {label} differs from the default order")
            if digest(WRONG) != golden[WRONG] or digest(WRONG) == golden[RIGHT]:
                sys.exit(f"FAIL the wrong block under {label} is not told from the right one")
            words = found[CASE]
            swapped = swap_peers(words)
            pairs = list(zip(struct.iter_unpack("<I", words), struct.iter_unpack("<I", swapped)))
            changed = [i for i, (x, y) in enumerate(pairs) if x != y]
            theirs = all((i % (BLOCKS * THREADS)) // THREADS in PEERS for i in changed)
            if not changed or not theirs or hashlib.sha256(swapped).hexdigest() == golden[CASE][1]:
                sys.exit(f"FAIL the swapped z peers under {label} were not told from the GB10's words "
                         f"({len(changed)} words changed, all theirs: {theirs})")
            restored = swap_peers(swapped)
            if restored != words or [len(restored) // 4, hashlib.sha256(restored).hexdigest()] != golden[CASE]:
                sys.exit(f"FAIL swapping the peers back under {label} did not give the GB10's words")
            changed_words = len(changed)
    print(f"relocated installed consumer ({build_type}) PASS: {CASE} ({golden[CASE][0]} words) equals the GB10's under "
          f"{len(ORDERS)} block and warp orders; the wrong block matched its own GB10 digest, not the right one; "
          f"swapping the z peers of one cluster changed {changed_words} of their words and was refused, and swapping "
          "back gave the GB10's words")


if __name__ == "__main__":
    main()
