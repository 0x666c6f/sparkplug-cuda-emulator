# SPDX-License-Identifier: Apache-2.0
"""Hold check.cpp to what it printed on a GB10 (gb10.txt, gb10-controls.txt; gpuq gate in README.md).

    python3 -IB check.py BINARY                    stdout is gb10.txt byte for byte, exit 0, empty stderr
    python3 -IB check.py --wrong-rank BINARY       the loads come from rank r+3: the output is the GB10's for that
                                                   control (its SHA-256 in gb10-controls.txt), and differs from
                                                   gb10.txt in the loaded words of thread records alone
    python3 -IB check.py --wrong-order BINARY      the payload of the message is loaded before it is stored: the same,
                                                   for the payload words alone
    python3 -IB check.py --refused MODE BINARY     MODE is --remote-pair, --v8-load or --v8-store: the emulator stops
                                                   with its reason, and gb10-refused.txt, the lines in which the GB10's
                                                   output for MODE differs from gb10.txt, shows what PTX does not define
    python3 -IB check.py --installed BUILD CONFIG  check.cpp built against a relocated install, held to gb10.txt"""

from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
GB10 = (HERE / "gb10.txt").read_text()
CONTROLS = dict(line.split()[::-1] for line in (HERE / "gb10-controls.txt").read_text().splitlines() if line.strip())
LOADS, MAIL = 37, 5  # words of a thread record: loads, then the flag and payload of the message, then FP old values
KFP, SLOT, STORE = 7168, 160, 2048  # byte offsets of check.cpp
REASONS = {
    "--remote-pair": "add.noftz.f16x2/bf16x2 on the shared memory of another block, where a GB10 adds the two words as integers",
    "--v8-load": "ld.shared::cluster.v8: ptxas 13.5 builds it for a GB10 as a load of element 0 alone",
    "--v8-store": "st.shared::cluster.v8: ptxas 13.5 builds it for a GB10 as a store of element 0 alone",
}


def init_word(cluster, rank, w):
    return ((0x9E3779B9 * (w + 1)) & 0xFFFFFFFF) ^ (rank << 24) ^ (cluster << 28) ^ 0x00A50000 ^ ((w << 7) & 0xFFFFFFFF)


def refused_lines(mode):
    lines = [l for l in (HERE / "gb10-refused.txt").read_text().splitlines() if l.startswith(mode + " ")]
    if not lines:
        sys.exit(f"FAIL gb10-refused.txt has no line of {mode}")
    plain = {" ".join(l.split()[:3]): l for l in GB10.splitlines()}
    for l in lines:
        line = l[len(mode) + 1:]
        key = " ".join(line.split()[:3])
        if key not in plain or plain[key] == line:
            sys.exit(f"FAIL gb10-refused.txt: {key} is not a changed line of gb10.txt")
    return [(plain[" ".join(l.split()[1:4])].split(), l.split()[1:]) for l in lines]


def refused(mode, binary):
    done = subprocess.run([binary, mode], capture_output=True, text=True, timeout=300)
    if done.returncode == 0 or REASONS[mode] not in done.stderr:
        sys.exit(f"FAIL {mode}: the emulator ended with {done.returncode} and did not stop with its reason\n{done.stderr[-500:]}")
    pairs = refused_lines(mode)
    seen = 0
    for was, now in pairs:
        changed = [i for i in range(3, len(was)) if was[i] != now[i]]
        if mode == "--remote-pair":  # (1, 1) plus (1, 1): the integer sum of the words, where PTX gives (2, 2)
            if was[0] != "SMEM":
                sys.exit(f"FAIL --remote-pair changed a thread record on the GB10: {' '.join(now[:3])}")
            base = int(was[2], 16)
            for i in changed:
                offset = (base + 4 * (i - 3) - KFP) % SLOT
                want = {136: "78007800", 140: "7f007f00"}.get(offset)
                if now[i] != want:
                    sys.exit(f"FAIL --remote-pair: {now[i]} at slot byte {offset}, not the integer sum {want}")
                seen += 1
        elif mode == "--v8-load":  # words 34 and 35: 8 bytes from rank r+1 at 384 + 8 (t % 8), as PTX defines them
            if was[0] != "THREAD" or set(changed) - {3 + 34, 3 + 35}:
                sys.exit(f"FAIL --v8-load changed more than the loaded words: {' '.join(now[:3])}")
            block, t = int(now[1]), int(now[2])
            cluster, rank = block // 4, block % 4
            w = (384 + 8 * (t % 8)) // 4
            ptx = [init_word(cluster, (rank + 1) % 4, w), init_word(cluster, (rank + 1) % 4, w + 1)]
            got = [int(now[3 + 34], 16), int(now[3 + 35], 16)]
            if got[0] & 0xFF != ptx[0] & 0xFF or got == ptx:
                sys.exit(f"FAIL --v8-load: the GB10's {got} are not element 0 of {ptx} alone")
            seen += 1
        else:  # st.v8.b16 of the complements over 16 bytes at 112 of the thread's store slot: element 0 alone changes
            if was[0] != "SMEM":
                sys.exit(f"FAIL --v8-store changed a thread record on the GB10: {' '.join(now[:3])}")
            base = int(was[2], 16)
            for i in changed:
                offset = (base + 4 * (i - 3) - STORE) % 128
                old, new = int(was[i], 16), int(now[i], 16)
                if offset != 112 or new != (old & 0xFFFF0000) | (~old & 0xFFFF):
                    sys.exit(f"FAIL --v8-store: {now[i]} at store slot byte {offset} is not element 0 alone")
                seen += 1
    print(f"{mode} PASS: the emulator stops with its reason; on the GB10 {seen} words show it")


def run(argv):
    done = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    if done.returncode != 0 or done.stderr:
        sys.exit(f"FAIL {' '.join(argv)} ended with {done.returncode}\n{done.stderr[-2000:]}")
    return done.stdout


def same(observed, what):
    if observed != GB10:
        wrong = [(e, o) for e, o in zip(GB10.splitlines(), observed.splitlines()) if e != o]
        shown = "\n".join(f"  gb10: {e[:150]}\n  emu:  {o[:150]}" for e, o in wrong[:6])
        sys.exit(f"FAIL {what}: {len(wrong)} line(s) differ from the GB10 (of {len(GB10.splitlines())})\n{shown}")


def control(flag, binary, fields):
    out = run([binary, flag])
    digest = hashlib.sha256(out.encode()).hexdigest()
    if digest != CONTROLS[flag]:
        sys.exit(f"FAIL {flag}: sha256 {digest} is not the GB10's {CONTROLS[flag]}")
    changed = 0
    for e, o in zip(GB10.splitlines(), out.splitlines()):
        if e == o:
            continue
        a, b = e.split(), o.split()
        if a[0] != "THREAD" or len(a) != len(b) or a[:3] != b[:3]:
            sys.exit(f"FAIL {flag} changed a line that is not a thread record: {e[:80]}")
        moved = {i for i in range(3, len(a)) if a[i] != b[i]}
        if not moved <= fields:
            sys.exit(f"FAIL {flag} changed words {sorted(i - 3 for i in moved - fields)} of a thread record")
        changed += 1
    if not changed:
        sys.exit(f"FAIL {flag} changed nothing: the comparison would not see it")
    print(f"{flag} PASS: the GB10's output for the control, {changed} thread records differ from gb10.txt")


def main():
    if len(sys.argv) == 2:
        same(run([sys.argv[1]]), "dsmem_ptx_ordered_fp")
        print(f"dsmem_ptx_ordered_fp PASS: {len(GB10.splitlines())} lines equal to the GB10")
    elif len(sys.argv) == 3 and sys.argv[1] == "--wrong-rank":
        control("--wrong-rank", sys.argv[2], set(range(3, 3 + LOADS)))
    elif len(sys.argv) == 3 and sys.argv[1] == "--wrong-order":
        control("--wrong-order", sys.argv[2], set(range(3 + LOADS + 1, 3 + LOADS + MAIL)))
    elif len(sys.argv) == 4 and sys.argv[1] == "--refused" and sys.argv[2] in REASONS:
        refused(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        with tempfile.TemporaryDirectory(prefix="dsmem-ptx-ordered-fp-") as tmp:
            work = Path(tmp)
            subprocess.run(["cmake", "--install", sys.argv[2], "--prefix", str(work / "stage"), "--config",
                            sys.argv[3] or "Release"], check=True, capture_output=True, text=True)
            prefix = work / "relocated package"
            shutil.move(str(work / "stage"), str(prefix))
            src = work / "consumer"
            src.mkdir()
            shutil.copy2(HERE / "check.cpp", src / "check.cpp")
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\nproject(dsmem_ptx_ordered_fp_consumer LANGUAGES CXX)\n"
                "find_package(cuda_emulator 0.2 REQUIRED)\nadd_executable(check check.cpp)\n"
                "target_link_libraries(check PRIVATE cuda_emulator::cuda_emulator)\n")
            subprocess.run(["cmake", "-S", str(src), "-B", str(work / "build"),
                            f"-DCMAKE_BUILD_TYPE={sys.argv[3] or 'Release'}", f"-DCMAKE_PREFIX_PATH={prefix}"],
                           check=True, capture_output=True, text=True)
            subprocess.run(["cmake", "--build", str(work / "build")], check=True, capture_output=True, text=True)
            same(run([str(work / "build" / "check")]), "installed dsmem_ptx_ordered_fp")
        print("dsmem_ptx_ordered_fp_installed PASS: the relocated install's build printed the GB10's lines")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
