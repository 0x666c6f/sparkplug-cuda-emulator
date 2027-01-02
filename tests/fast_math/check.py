"""python3 -IB check.py PROGRAM KIND keep|ftz [JOBS]            compares the program's sample with golden.txt and with the special values below
python3 -IB check.py PROGRAM KIND keep|ftz --every [JOBS]    compares its answers for every input with golden.txt
python3 -IB check.py PROGRAM KIND keep|ftz --freeze [JOBS]   prints the lines of golden.txt from a program that asks the GPU

KIND is fast, accurate, several, accurate-13.5, bessel-13.0 or bessel-13.5. The last three have files of their own in the place of golden.txt, for the CUDA toolkit of that name.
A line of golden.txt has the mode, the function, the SHA-256 of a GB10's answers for the 2^20 inputs of the sample, and the one for all 2^32 inputs:
of the 256 digests, as text, of 2^24 answers each. The words are little-endian, as on every host that the emulator supports."""
import hashlib, math, os, pathlib, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SAMPLE, INF, NAN = 4 << 20, math.inf, 0x7FFFFFFF
FAST = "__sinf __cosf __tanf __sincosf_sin __sincosf_cos __expf __exp10f __logf __log2f __log10f __tanhf __powf".split()
ACCURATE = """sinf cosf tanf sinpif cospif expf exp2f exp10f expm1f sinhf coshf tanhf logf log2f log10f log1pf logbf asinhf acoshf atanhf asinf acosf atanf rsqrtf cbrtf rcbrtf
    erff erfcf erfcxf normcdff erfinvf erfcinvf normcdfinvf lgammaf tgammaf sqrtf floorf ceilf truncf rintf nearbyintf roundf""".split()
SEVERAL = """powf atan2f fmodf remainderf remquof remquof_quo hypotf rhypotf norm3df rnorm3df norm4df rnorm4df fmaf fdimf fmaxf fminf copysignf nextafterf ldexpf scalbnf scalblnf
    frexpf frexpf_exp modff modff_whole sincosf_sin sincosf_cos sincospif_sin sincospif_cos""".split()
BESSEL = "j0f j1f y0f y1f cyl_bessel_i0f cyl_bessel_i1f".split()
ACCURATE_13_5 = ["expm1f", "erff"]  # those of ACCURATE that 13.5 computes in another way, and the emulator has
# Inputs where the two toolkits part, with a GB10's answers for 13.0 and 13.5, the same in both modes. erff takes another polynomial from 3F8060FE on in 13.0 and from 3F807B28 on
# in 13.5, and is 1 from 407A807F and 407AA81C on. The digest of the sample alone would show a wrong switch in few of its inputs.
NAMED = {"erff": {
    0x3F8060FD: (0x3F580B86, 0x3F580B86), 0x3F8060FE: (0x3F580B86, 0x3F580B87), 0x3F806E00: (0x3F581642, 0x3F581641), 0x3F807B21: (0x3F582114, 0x3F582115),
    0x3F807B27: (0x3F582119, 0x3F582119), 0x3F807B28: (0x3F58211A, 0x3F58211A), 0x407A807E: (0x3F7FFFFF, 0x3F7FFFFF), 0x407A807F: (0x3F800000, 0x3F7FFFFF),
    0x407A9000: (0x3F800000, 0x3F7FFFFF), 0x407AA81B: (0x3F800000, 0x3F7FFFFF), 0x407AA81C: (0x3F800000, 0x3F800000), 0x00800008: (0x00906EC3, 0x00906EC4)}}
EXACT = "logbf sqrtf floorf ceilf truncf rintf nearbyintf roundf".split()  # one right answer, so the C library has it too
# What the functions give at 0, -0, 1, -1, inf, -inf: from the definitions, but for the ones that a comment names. NaN is one word.
SPECIAL = {
    "__sinf": (0.0, -0.0, None, None, NAN, NAN), "__cosf": (1.0, 1.0, None, None, NAN, NAN), "__tanf": (0.0, -0.0, None, None, NAN, NAN),
    "__expf": (1.0, 1.0, None, None, INF, 0.0), "__exp10f": (1.0, 1.0, None, None, INF, 0.0),
    "__logf": (-INF, -INF, 0.0, NAN, INF, NAN), "__log2f": (-INF, -INF, 0.0, NAN, INF, NAN), "__log10f": (-INF, -INF, 0.0, NAN, INF, NAN),
    "__tanhf": (0.0, -0.0, None, None, 1.0, -1.0)}
SPECIAL["__sincosf_sin"], SPECIAL["__sincosf_cos"] = SPECIAL["__sinf"], SPECIAL["__cosf"]
SPECIAL |= {name[2:]: v for name, v in SPECIAL.items() if name[2:] in ACCURATE} | {
    "sinpif": (0.0, -0.0, 0.0, -0.0, NAN, NAN), "cospif": (1.0, 1.0, -1.0, -1.0, NAN, NAN), "exp2f": (1.0, 1.0, 2.0, 0.5, INF, 0.0), "expm1f": (0.0, -0.0, None, None, INF, -1.0),
    "sinhf": (0.0, -0.0, None, None, INF, -INF), "coshf": (1.0, 1.0, None, None, INF, INF), "log1pf": (0.0, -0.0, None, -INF, INF, NAN), "logbf": (-INF, -INF, 0.0, 0.0, INF, INF),
    "asinhf": (0.0, -0.0, None, None, INF, -INF), "acoshf": (NAN, NAN, 0.0, NAN, INF, NAN), "atanhf": (0.0, -0.0, INF, -INF, NAN, NAN),
    "asinf": (0.0, -0.0, None, None, NAN, NAN), "acosf": (None, None, 0.0, None, NAN, NAN), "atanf": (0.0, -0.0, None, None, None, None),
    "rsqrtf": (INF, -INF, 1.0, NAN, 0.0, NAN), "cbrtf": (0.0, -0.0, 1.0, -1.0, INF, -INF), "rcbrtf": (INF, -INF, 1.0, -1.0, 0.0, -0.0),
    "erff": (0.0, -0.0, None, None, 1.0, -1.0), "erfcf": (1.0, 1.0, None, None, 0.0, 2.0), "erfcxf": (1.0, 1.0, None, None, 0.0, INF), "normcdff": (0.5, 0.5, None, None, 1.0, 0.0),
    "erfinvf": (0.0, -0.0, INF, -INF, NAN, NAN), "erfcinvf": (INF, INF, 0.0, NAN, NAN, NAN), "normcdfinvf": (-INF, -INF, INF, NAN, NAN, NAN),
    "lgammaf": (INF, INF, 0.0, INF, INF, INF), "tgammaf": (INF, -INF, 1.0, NAN, INF, NAN), "sqrtf": (0.0, -0.0, 1.0, NAN, INF, NAN),
    "roundf": (0.0, -0.0, 1.0, -1.0, INF, -INF)}
SPECIAL |= {name: SPECIAL["roundf"] for name in ("floorf", "ceilf", "truncf", "rintf", "nearbyintf")}
SPECIAL |= {"sincosf_sin": SPECIAL["sinf"], "sincosf_cos": SPECIAL["cosf"], "sincospif_sin": SPECIAL["sinpif"], "sincospif_cos": SPECIAL["cospif"], "modff_whole": SPECIAL["roundf"],
    "modff": (0.0, -0.0, 0.0, -0.0, 0.0, -0.0), "frexpf": (0.0, -0.0, 0.5, -0.5, INF, -INF), "frexpf_exp": (0.0, 0.0, 1.0, 1.0, 0.0, 0.0)}
SPECIAL |= {"j0f": (1.0, 1.0, None, None, 0.0, 0.0), "j1f": (0.0, -0.0, None, None, 0.0, -0.0), "y0f": (-INF, -INF, None, NAN, 0.0, NAN), "y1f": (-INF, -INF, None, NAN, 0.0, NAN),
    "cyl_bessel_i0f": (1.0, 1.0, None, None, INF, INF), "cyl_bessel_i1f": (0.0, -0.0, None, None, INF, -INF)}
J0_OF_13_0 = (0x3F800001, 0x3F800001) + SPECIAL["j0f"][2:]  # its polynomial about the first zero is one place too large at 0; 13.5 returns 1 there
WHERE = (0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000)


def word(v): return v if isinstance(v, int) else struct.unpack("<I", struct.pack("<f", v))[0]
def place(x): return (x >> 23) * 9 + 4  # in the sample, of a power of two


def run(*args): return subprocess.run([str(a) for a in args], stdout=subprocess.PIPE, check=True, timeout=600).stdout


def sampled(program, what):
    out, at, found = run(program, what), 0, {}
    while at < len(out):
        end = out.index(b"\n", at)
        found[out[at:end].decode()] = out[end + 1:end + 1 + SAMPLE]
        at = end + 1 + SAMPLE
    return found


def part(program, names, f, n):
    """The digests of 16 times 2^24 answers."""
    digests = []
    with subprocess.Popen([program, "every", str(f), str(n)], stdout=subprocess.PIPE) as p:
        while block := p.stdout.read(4 << 24): digests.append(hashlib.sha256(block).hexdigest())
    if p.returncode or len(digests) != 16: sys.exit(f"{names[f]}: part {n} failed")
    return digests


def every(program, names, jobs):
    with ThreadPoolExecutor(jobs) as pool: parts = list(pool.map(lambda k: part(program, names, k // 16, k % 16), range(16 * len(names))))
    return {name: hashlib.sha256("".join(sum(parts[16 * f:16 * f + 16], [])).encode()).hexdigest() for f, name in enumerate(names)}


def main():
    program, kind, mode, *rest = sys.argv[1:]
    names = {"fast": FAST, "accurate": ACCURATE, "several": SEVERAL, "accurate-13.5": ACCURATE_13_5, "bessel-13.0": BESSEL, "bessel-13.5": BESSEL}[kind]
    file = f"{kind}.txt" if "-" in kind else "golden.txt"
    options = [a for a in rest if a.startswith("--")]
    jobs = int(next((a for a in rest if not a.startswith("--")), os.cpu_count()))
    path = pathlib.Path(__file__).with_name(file)
    lines = [line.split() for line in (path.read_text() if path.exists() else "").splitlines()]
    golden = {name: (a, b) for m, name, a, b in lines if m == mode and name in names}
    if options == ["--freeze"]:
        sample, full = sampled(program, "sample"), every(program, names, jobs)
        for name in names: print(mode, name, hashlib.sha256(sample[name]).hexdigest(), full[name])
        return 0
    if set(golden) != set(names): return print(f"{file} lacks functions for {mode}") or 1
    if options == ["--every"]:
        full = every(program, names, jobs)
        wrong = [f"{name}: not the answers of the GPU" for name in names if full[name] != golden[name][1]]
        print(*wrong, f"{len(names)} functions, 2^32 answers each, {len(wrong)} wrong", sep="\n")
        return bool(wrong)
    sample, wrong, special = sampled(program, "sample"), [], 0
    if list(sample) != names: wrong.append(f"other functions: {list(sample)}")
    for name, words in sample.items():
        if hashlib.sha256(words).hexdigest() != golden[name][0]: wrong.append(f"{name}: not the answers of the GPU")
        for x, want in zip(WHERE, J0_OF_13_0 if (kind, name) == ("bessel-13.0", "j0f") else SPECIAL.get(name, ())):
            if want is None: continue
            is_ = struct.unpack_from("<I", words, 4 * place(x))[0]
            special += 1
            if is_ != word(want): wrong.append(f"{name}({x:08X}) is {is_:08X}, not {word(want):08X}")
    # The digests tell the C library's functions, which are nearer to the exact answer, from the GPU's.
    for name, words in sampled(program, "host").items():
        if name not in EXACT and hashlib.sha256(words).hexdigest() == golden[name][0]: wrong.append(f"{name}: the control has the digest too")
    if kind == "accurate" or names is BESSEL:
        # bessel-edges.txt has four answers: 13.0 in the two modes, then 13.5.
        # edges.txt: the inputs on both sides of each comparison with a constant, which the sample mostly misses. Function, input, a GB10's answers with subnormals kept and with -ftz=true.
        edges = [line.split() for line in path.with_name("edges.txt" if kind == "accurate" else "bessel-edges.txt").read_text().splitlines()]
        if len(edges) < (100 if kind == "accurate" else 71): wrong.append(f"only {len(edges)} inputs by name")
        for name in dict.fromkeys(line[0] for line in edges):
            table = [(x, want[2 * (kind == "bessel-13.5") + (mode == "ftz")]) for n, x, *want in edges if n == name]
            words = run(program, "at", names.index(name), *(x for x, _ in table)).decode().split()
            if len(words) != len(table): wrong.append(f"{name}: {len(words)} answers for {len(table)} inputs")
            for (x, want), is_ in zip(table, words):
                special += 1
                if is_ != want: wrong.append(f"{name}({x}) is {is_}, not {want}")
    if kind == "accurate-13.5":  # the names of the header are 13.5's; the functions of 13.0 beside them have to miss here
        lines = [line.split() for line in path.with_name("golden.txt").read_text().splitlines()]
        old = {name: a for m, name, a, _ in lines if m == mode and name in names}
        for name, words in sampled(program, "other").items():
            digest = hashlib.sha256(words).hexdigest()
            if digest != old[name]: wrong.append(f"{name}: expm1<13000> or erf<13000> is not the function of 13.0")
            if digest == golden[name][0]: wrong.append(f"{name}: the function of 13.0 has the digest too")
        for name, table in NAMED.items():
            both = {x ^ sign: tuple(v ^ sign for v in want) for x, want in table.items() for sign in (0, 0x80000000)}  # both are odd
            lines = run(program, "at", names.index(name), *(f"{x:08X}" for x in both)).decode().split("\n")
            for (x, (old_, new)), line in zip(both.items(), lines):
                special += 2
                if line != f"{new:08X} {old_:08X}": wrong.append(f"{name}({x:08X}) is {line} for 13.5 and 13.0, not {new:08X} {old_:08X}")
    print(*wrong, f"{len(sample)} functions: {len(sample) << 20:,} answers against the GPU's digests, {special} special values, {len(wrong)} wrong", sep="\n")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main())
