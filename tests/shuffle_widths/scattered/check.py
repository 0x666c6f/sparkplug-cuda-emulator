# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py --judge FILE [--wrong]   compares what a GPU gave with gb10.txt

The four shuffles over scattered lanes with a width below 32, for 12 types. cases.py names the lane that each lane reads, and gb10.txt has a SHA-256 for each type of what a GB10 gave.
Controls: a wrong width, as on the GB10, and three faults in the headers of the moved package."""
import concurrent.futures, hashlib, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
cases = {"__name__": "cases", "__file__": str(HERE / "cases.py")}; exec((HERE / "cases.py").read_text(), cases)
INDEX, PART = "return emu::shuffle_index(mask, v, uint32_t(lane)", "  uint32_t words[2] = {}, in[4] = {mask, operand, width};"
FAULTS = {
    "index: the mask left out": ("nvcc.h", INDEX, INDEX.replace("mask", "0xFFFFFFFFu")),
    "the mask left out for 16 bits": ("cuda_emu.h", PART, "  if (sizeof(T) == 2) mask = 0xFFFFFFFFu;\n" + PART),
    "the width left out for 16 bits where a mask is not full": ("cuda_emu.h", PART, "  if (sizeof(T) == 2 && mask != 0xFFFFFFFFu) width = 32;\n" + PART),
}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want, lanes):
    """How many answers of each shuffle, and how many places of lanes that do not call"""
    if len(got) != len(want): return {"length": len(got)}
    u = {}
    for i in range(0, len(want), 8):
        if got[i:i + 8] != want[i:i + 8]: c = lanes[i // 256 % len(lanes)]; k = cases["WAYS"][c[0]] if i // 8 % 32 in c[6] else "idle lanes"; u[k] = u.get(k, 0) + 1
    return u
def text(u): return ", ".join(f"{u[k]} of {k}" for k in sorted(u)) + " unlike" if u else "the bytes of the GB10"
def of_a_gb10(data):
    """Which of the two records of gb10.txt these bytes are, by the digests of all types"""
    size = len(data) // 12; got = [hashlib.sha256(data[i * size:(i + 1) * size]).hexdigest() for i in range(12)]; lines = [l.split() for l in (HERE / "gb10.txt").read_text().splitlines()]
    return next((k for k in ("right", "wrong_width") if [d for kind, _, d in lines if kind == k] == got), None)
def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def words(program, file, order="legacy"):
    p = subprocess.run([program, file], capture_output=True, timeout=120, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}); return p.stdout, p.stderr.decode().strip()[-160:]
def plant(core, name):
    file, old, new = FAULTS[name]; t = (core / file).read_text()
    if t.count(old) != 1: sys.exit(f"{name}: not in {file}")
    (core / file).write_text(t.replace(old, new))
def program(work, config, moved, name, *targets):
    own = work / name; own.mkdir(); [shutil.copy(HERE / f, own) for f in ("CMakeLists.txt", "kernel.cu", "main.cpp")]
    run("cmake", "-S", own, "-B", own / "out", f"-DCMAKE_BUILD_TYPE={config}", f"-DCMAKE_PREFIX_PATH={moved}"); run("cmake", "--build", own / "out", "--parallel", 2, *targets)
    if str(moved) not in (own / "out/CMakeCache.txt").read_text(): sys.exit("the project took another package")
    return own / "out"
def faulty(work, config, moved, n, name): other = work / f"fault{n}"; shutil.copytree(moved, other); plant(other / "include/cuda-emulator", name); return program(work, config, other, f"faulty{n}", "--target", "plain")


def main():
    if sys.argv[1] == "--judge": kind = of_a_gb10(pathlib.Path(sys.argv[2]).read_bytes()); print(kind or "not what the GB10 gave"); sys.exit(kind != ("wrong_width" if "--wrong" in sys.argv else "right"))
    lanes = cases["make"](); right, wrong = cases["expected"](lanes), cases["expected"](lanes, True); config = sys.argv[2]
    say("cases.py", of_a_gb10(right) == "right", f"{len(lanes):,} cases, {12 * sum(len(c[6]) for c in lanes):,} answers and {12 * sum(32 - len(c[6]) for c in lanes):,} places of other lanes, the digests of the GB10: {of_a_gb10(right) == 'right'}")
    say("wrong width on the GB10", of_a_gb10(wrong) == "wrong_width", text(unlike(wrong, right, lanes)))
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(2) as pool:
        work = pathlib.Path(folder); file = work / "cases.bin"; file.write_bytes(cases["packed"](lanes)); run("cmake", "--install", pathlib.Path(sys.argv[1]).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        built = pool.submit(program, work, config, moved, "right"); faults = {n: pool.submit(faulty, work, config, moved, i, n) for i, n in enumerate(FAULTS)}; out = built.result()
        for k in ("plain", "races", "classes"):
            got = list(pool.map(lambda o: words(out / k, file, o)[0], ORDERS)); u = [unlike(g, right, lanes) for g in got]; say(k, all(of_a_gb10(g) == "right" for g in got) and not any(u), f"{text(next(filter(None, u), {}))}, in {len(ORDERS)} orders of the lanes")
        got = words(out / "wrong_width", file)[0]; say("wrong width", of_a_gb10(got) == "wrong_width", f"{text(unlike(got, right, lanes))}, the same as on the GB10: {got == wrong}")
        for name, f in faults.items(): got, why = words(f.result() / "plain", file); say(f"fault, {name}", got != right and (bool(got) or "cuda_emu: " in why), text(unlike(got, right, lanes)) if got else f"stops: {why}")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
