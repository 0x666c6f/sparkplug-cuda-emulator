# SPDX-License-Identifier: Apache-2.0
"""Replay Driver pool backing accounting from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(quantum=32 << 20, drop_pending=False, reset_to_zero=False, unrelated_observes=False):
    mib = 1 << 20
    first_used = 3 * mib + 1000
    peak = 33 * mib
    first = ((first_used + quantum - 1) // quantum) * quantum
    second = ((peak + quantum - 1) // quantum) * quantum
    small = ((1000 + quantum - 1) // quantum) * quantum
    one = ((3 * mib + quantum - 1) // quantum) * quantum

    def snapshot(label, used, high, reserved, reserved_high):
        return f"{label} {used} {high} {reserved} {reserved_high}"

    rows = []
    for threshold in (0, 64 * mib):
        retained = first if threshold else 0
        multi_live = second if threshold else one
        multi_freed = one if threshold else 0
        pending = 0 if drop_pending else small
        rows.extend([
            f"threshold {threshold}",
            snapshot("empty", 0, 0, 0, 0),
            snapshot("empty-trim-above", 0, 0, 0, 0),
            snapshot("small-live", 1000, 1000, small, small),
            snapshot("two-live", first_used, first_used, first, first),
            snapshot("trim-live", first_used, first_used, first, first),
            snapshot("both-freed", 0, first_used, retained, first),
            snapshot("trim-freed", 0, first_used, 0, first),
            "reset 1 1",
            snapshot("failed-reset", 0, first_used, 0, first),
            "reset 0 0",
            snapshot("valid-reset", 0, first_used, 0, 0),
            snapshot("second-quantum-live", peak, peak, second, second),
            snapshot("one-of-many-live", 3 * mib, peak, multi_live, second),
            snapshot("trim-one-live", 3 * mib, peak, one, second),
            snapshot("many-freed", 0, peak, multi_freed, second),
            snapshot("trim-many-33m", 0, peak, multi_freed, second),
            snapshot("trim-many-one", 0, peak, multi_freed, second),
            snapshot("trim-many-freed", 0, peak, 0, second),
            "reset 0 0",
            snapshot("reset-after-many", 0, peak, 0, 0),
            snapshot("queued-free", 0, peak, small, small),
            snapshot("trim-queued-free", 0, peak, pending, small),
            "reset 0 0",
            snapshot("reset-queued-free", 0, peak, pending, 0 if reset_to_zero else pending),
            snapshot("trim-after-unrelated-fence", 0, peak,
                     0 if unrelated_observes else pending, 0 if reset_to_zero else pending),
            snapshot("trim-after-context-fence", 0, peak, 0, 0 if reset_to_zero else pending),
        ])
    return rows


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ({"quantum": 1}, {"drop_pending": True}, {"reset_to_zero": True},
                  {"unrelated_observes": True}):
        assert golden != expected(**fault), fault
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / "staging", work / "relocated package"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob("lib*/libcuda_emulator_sim.a"))
        assert len(archives) == 1, archives
        executable = work / "probe"
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", package / "include/cuda-emulator/include",
                        HERE / "probe.cpp", archives[0], "-pthread", "-o", executable], check=True)
        for args in ([], ["managed"]):
            run = subprocess.run([executable, *args], check=True, capture_output=True, text=True, timeout=30)
            assert not run.stderr, run.stderr
            assert run.stdout.splitlines() == golden, (args, run.stdout, golden)
    print(f"{config}: {2 * len(golden)} GB10 rows across pinned and managed pools; four wrong backing rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
