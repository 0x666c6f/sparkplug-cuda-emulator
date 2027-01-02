# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py BUILD CONFIG           BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py --faults COMPILER LIBRARY   four faults in the scheduler, which must be noticed
python3 -IB check.py --controls                  writes controls.txt from the rules in Python

Votes, matches, shuffles and reductions over masks that name lanes which have ended: the kernels and cases of three other tests, unchanged and behind nvcc.h, against the digests of a GB10."""
import concurrent.futures, hashlib, os, pathlib, resource, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TESTS = HERE.parent; EMU = TESTS.parent / "emu"; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
FAULTS = {
    "a lane that has ended still counts": [("    if (!there) continue;\n    B.cur = f[i];", "    if (!there) continue;\n    for (uint32_t j = 0; j < 32; ++j) if (named & ended & (1u << j)) lanes[j] = &f[j]->lane;\n    B.cur = f[i];"),
                                           ("      if (lanes[j]) f[j]->state = RUN;\n    open &= ~mask;", "      if (lanes[j] && f[j]->state != DONE) f[j]->state = RUN;\n    open &= ~mask;")],
    "a lane that has ended is waited for": [("mask = named & ~ended;", "mask = named;")],
    "a match names the lanes that have ended": [("    l[i]->out[0] = same;\n", "    for (uint32_t j = 0; j < 32; j++) if (!l[j]) same |= l[i]->in[0] & (1u << j);\n    l[i]->out[0] = same;\n")],
    "the last value of a lane that has ended still has to match": [
        ("    f[i]->fn(lanes);\n    B.cur = nullptr;\n", "    Lane was[32];\n    const bool all = f[i]->fn == match_warp<true, 1> || f[i]->fn == match_warp<true, 2>;\n"
         "    for (uint32_t j = 0; j < 32; ++j)\n      if (all && named & ended & (1u << j) && f[j]->fn == f[i]->fn) was[j] = f[j]->lane, lanes[j] = &was[j];\n"
         "    f[i]->fn(lanes);\n    for (uint32_t j = 0; j < 32; ++j)\n      if (all && lanes[j]) lanes[j]->out[0] &= mask;\n    B.cur = nullptr;\n"),
        ("      if (lanes[j]) f[j]->state = RUN;\n    open &= ~mask;", "      if (lanes[j] && f[j]->state != DONE) f[j]->state = RUN;\n    open &= ~mask;")],
}
MATCHES = list(FAULTS)[2:]  # these two are in the matches alone
KERNELS = {"votes": "partial_votes", "shuffles": "partial_shuffles", "reductions": "ended_reductions"}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def rules(set_):
    file = TESTS / KERNELS[set_] / "check.py"; m = {"__name__": "rules", "__file__": str(file)}; exec(file.read_text(), m); return m
def table(file): return dict(l.rsplit(" ", 1) for l in file.read_text().splitlines() if l[0] != "#")


class Part:
    """Some operations on one set of cases"""
    def __init__(self, name, set_, of, cases, first, rule, golden, wrong):
        self.name, self.set, self.cases, self.first, self.names, self.wrong = name, set_, of["packed"](cases), first, list(of["OPS"])[first:first + rule], wrong
        self.golden = [golden[n] for n in self.names]; self.each = 32 if set_ == "reductions" else 64; self.bytes = 4 * self.each * len(cases)
def parts():
    v, s, r = (rules(k) for k in KERNELS); gold = lambda k, f="golden.txt": table(TESTS / KERNELS[k] / f); c = v["make"](); out = []
    five = [(k, [(32 if l == 5 else m & ~32) if m & 32 else m for l, m in enumerate(mask)], p, x, e) for k, mask, p, x, e in c]  # -DWRONG_MASK
    out.append(Part("votes and matches", "votes", v, c, 0, 12, gold("votes"), lambda op: v["expected"](five, op)))
    for n, way in enumerate(s["WAYS"]):
        for what, of, file in (("", "make", "golden.txt"), (" at edges", "edges", "golden_edges.txt")):
            mine = s[of](way); out.append(Part(f"shuffles {way}{what}", "shuffles", s, mine, 4 * n, 4, gold("shuffles", file), lambda op, mine=mine: s["expected"](mine, op, True)))
    c = r["make"](); out.append(Part("reductions", "reductions", r, c, 0, 9, gold("reductions"), lambda op: r["expected"](c, list(r["OPS"])[op], True))); return out
def digests(part, got): return [hashlib.sha256(got[i:i + part.bytes]).hexdigest() for i in range(0, len(got), part.bytes)]
def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def answers(work, program, part, order="legacy"):
    """The digest of each operation, or why the program stopped. It looks at its guard words itself."""
    p = subprocess.run([program, work / part.name, str(part.first), str(part.first + len(part.names) - 1)], capture_output=True, timeout=200, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_WARP_ORDER": order})
    return digests(part, p.stdout) if not p.returncode else p.stderr.decode().strip()[-160:] or f"exit {p.returncode}"
def unlike(part, got, want): return f"{part.name}: {got}" if isinstance(got, str) else ", ".join(n for n, a, b in zip(part.names, got, want) if a != b) or ("" if len(got) == len(want) else "too few words")
def sources(to):
    shutil.copy(HERE / "main.cpp", to)
    for name, folder in KERNELS.items(): shutil.copy(TESTS / folder / "kernel.h", to / f"{name}.h")
def package(work, build, config):
    run("cmake", "--install", build, "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
    own = work / "project"; own.mkdir(); sources(own); shutil.copy(HERE / "CMakeLists.txt", own)
    run("cmake", "-S", own, "-B", own / "out", f"-DCMAKE_BUILD_TYPE={config}", f"-DCMAKE_PREFIX_PATH={moved}"); run("cmake", "--build", own / "out", "--parallel", 3)
    if str(moved) not in (own / "out/CMakeCache.txt").read_text(): sys.exit("the project took another package")
    return own / "out"
def faulty(work, cxx, library, name):
    """The programs with a scheduler of their own, in front of that of the library"""
    folder = work / f"fault{list(FAULTS).index(name)}"; folder.mkdir(); sources(folder); t = (EMU / "cuda_emu.cpp").read_text()
    for old, new in FAULTS[name]:
        if t.count(old) != 1: sys.exit(f"{name}: {t.count(old)} times in cuda_emu.cpp")
        t = t.replace(old, new)
    (folder / "cuda_emu.cpp").write_text(t); flags = "-std=c++17", "-O1", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", f"-I{EMU}", f"-I{EMU}/include"
    run(cxx, *flags, "-c", folder / "cuda_emu.cpp", "-o", folder / "cuda_emu.o")
    for k in ["votes"] if name in MATCHES else KERNELS: run(cxx, *flags, "-include", "nvcc.h", f'-DKERNEL="{k}.h"', f"-DSET_{k}", folder / "main.cpp", folder / "cuda_emu.o", library, "-o", folder / k)
    return folder


def main():
    all_ = parts()
    if sys.argv[1] == "--controls":
        text = "".join(f"{p.name}, {n} {hashlib.sha256(struct.pack(f'<{p.bytes // 4}I', *p.wrong(p.first + i))).hexdigest()}\n" for p in all_ for i, n in enumerate(p.names)); (HERE / "controls.txt").write_text(text); return
    controls = table(HERE / "controls.txt")
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); [(work / p.name).write_bytes(p.cases) for p in all_]
        if sys.argv[1] == "--faults":
            for name, out in zip(FAULTS, pool.map(lambda n: faulty(work, *sys.argv[2:4], n), FAULTS)):
                there = [p for p in all_ if name not in MATCHES or p.set == "votes"]
                u = [x for x in pool.map(lambda p: unlike(p, answers(work, out / p.set, p), p.golden), there) if x]; say(f"fault, {name}", u, f"noticed in {len(u)} of {len(there)} parts, first: {u[0] if u else ''}")
        else:
            out = package(work, pathlib.Path(sys.argv[1]).resolve(), sys.argv[2])
            for kind in ("plain", "races"):
                jobs = [(p, o) for p in all_ for o in ORDERS]; u = [f"{x} ({o})" for (p, o), x in zip(jobs, pool.map(lambda j: unlike(j[0], answers(work, out / f"{j[0].set}_{kind}", *j), j[0].golden), jobs)) if x]
                say(kind, not u, u[0] if u else f"{sum(len(p.names) * p.bytes // 4 for p in all_)} words of the GB10 in {len(ORDERS)} orders of the lanes, and no guard word changed")
            for p, got in zip(all_, pool.map(lambda p: answers(work, out / f"{p.set}_control", p), all_)):
                want = [controls[f"{p.name}, {n}"] for n in p.names]; say(f"control, {p.name}", got == want and not set(want) & set(p.golden), unlike(p, got, want) or f"other words for each of {len(want)} operations, those of controls.txt")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
