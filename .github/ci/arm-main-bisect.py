"""Find and independently recheck the first failing first-parent main commit."""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import subprocess as sp
import tempfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
IMPACT = runpy.run_path(str(HERE / "cpu-impact.py"))
SHA = re.compile(r"[0-9a-f]{40}")
MAX_RANGE = 16


def git(*args):
    return sp.check_output(["git", *args], text=True).strip()


def revisions(main, last_green, failing):
    history = git("rev-list", "--first-parent", "-n", str(MAX_RANGE + 1), failing).splitlines()
    if not SHA.fullmatch(last_green) or last_green not in history[1:]:
        raise ValueError(f"no recorded green first-parent endpoint within {MAX_RANGE} main commits")
    if failing not in git("rev-list", "--first-parent", main).splitlines():
        raise ValueError("failed workflow head is outside first-parent main history")
    return list(reversed(history[:history.index(last_green) + 1]))


def junit_outcome(path, expected, code):
    suite = ET.parse(path).getroot()
    cases = suite.findall("testcase")
    names = [c.get("name") for c in cases]
    if (suite.tag != "testsuite" or sorted(names) != expected or
            suite.get("tests") != str(len(expected)) or
            any(suite.get(key, "0") != "0" for key in ("errors", "disabled", "skipped"))):
        raise ValueError("incomplete or contradictory main probe JUnit")
    failures = set()
    for case in cases:
        markers = [child for child in case if child.tag not in {"properties", "system-out"}]
        state = case.get("status")
        if state == "run" and not markers:
            continue
        if state != "fail" or [marker.tag for marker in markers] != ["failure"]:
            raise ValueError("non-functional CTest result")
        reason = " ".join((markers[0].get("message", ""), markers[0].text or "",
                           case.findtext("system-out", default="")))
        if re.search(r"timeout|timed out|not run|unable to find executable|bad command|terminated|subprocess killed|no space left|resource temporarily unavailable|no such file or directory|exception:", reason, re.I):
            raise ValueError("infrastructure or timeout marker in main probe")
        failures.add(case.get("name"))
    if suite.get("failures") != str(len(failures)) or code != (8 if failures else 0):
        raise ValueError("JUnit and CTest process disagree")
    return failures


def probe(sha, scratch, jobs, suspect):
    # This job has read-only credentials. Each revision gets a fresh source and build.
    scratch.mkdir()
    with sp.Popen(["git", "archive", sha], stdout=sp.PIPE) as archive:
        sp.run(["tar", "-x", "-C", str(scratch)], stdin=archive.stdout, check=True)
        archive.stdout.close()
        if archive.wait():
            raise ValueError("could not archive main revision")
    build = scratch / "_bisect_build"
    sp.run(["cmake", "-S", str(scratch), "-B", str(build), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DCUDA_EMULATOR_FIXTURES=ON",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"], check=True, timeout=600)
    sp.run(["cmake", "--build", str(build), "--parallel", str(jobs)], check=True, timeout=1800)
    discover = ["ctest", "--test-dir", str(build), "--show-only=json-v1"]
    registered = json.loads(sp.check_output(discover, timeout=60))["tests"]
    rows = {row["name"]: {"properties": {p["name"]: p["value"] for p in row.get("properties", [])}}
            for row in registered}
    if len(rows) != len(registered) or not suspect <= rows.keys():
        raise ValueError(f"failure names missing at {sha}: {sorted(suspect - rows.keys())}")
    expected = sorted(IMPACT["fixture_closure"](rows, suspect))
    pattern = "^(" + "|".join(re.escape(name) for name in expected) + ")$"
    filtered = json.loads(sp.check_output([*discover, "-R", pattern], timeout=60))["tests"]
    if sorted(row["name"] for row in filtered) != expected:
        raise ValueError("main probe discovery differs from the intended fixture closure")
    junit = scratch / "probe.xml"
    result = sp.run(["timeout", "--kill-after=10s", "15m", "ctest", "--test-dir", str(build),
                     "-R", pattern, "--parallel", str(jobs), "--no-tests=error", "--output-on-failure",
                     "--output-junit", str(junit)])
    if result.returncode not in (0, 8):
        raise ValueError(f"incomplete main probe (CTest status {result.returncode})")
    failures = junit_outcome(junit, expected, result.returncode)
    if not failures <= suspect:
        raise ValueError("probe failed in a prerequisite outside the reported regressions")
    return failures


def bisect(chain, run):
    failed = run(chain[-1])
    if not failed or run(chain[0]):
        raise ValueError("endpoints did not reproduce a passing-to-failing transition")
    lo, hi = 0, len(chain) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        failures = run(chain[mid])
        if failures and failures != failed:
            raise ValueError("distinct failures inside the range")
        if failures:
            hi = mid
        else:
            lo = mid
    if run(chain[lo]) or run(chain[hi]) != failed:
        raise ValueError("adjacent endpoints did not repeat the same failure")
    return chain[hi], sorted(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("green")
    parser.add_argument("failure")
    parser.add_argument("jobs", type=int)
    parser.add_argument("names", type=Path)
    args = parser.parse_args()
    if not SHA.fullmatch(args.failure):
        raise ValueError("invalid failed main revision")
    suspect = set(args.names.read_text().splitlines())
    if not 1 <= len(suspect) <= 32 or not all(IMPACT["NAME"].fullmatch(name) for name in suspect):
        raise ValueError("missing, excessive, or invalid failed-test names")
    chain = revisions("origin/main", args.green, args.failure)

    def run(sha):
        print(f"Bisect probing {sha}", flush=True)
        with tempfile.TemporaryDirectory(prefix="arm-main-bisect-") as directory:
            failures = probe(sha, Path(directory) / "source", args.jobs, suspect)
        print(f"Bisect probe {sha} failures: {sorted(failures)}", flush=True)
        return failures

    culprit, failed = bisect(chain, run)
    if set(failed) != suspect:
        raise ValueError("the complete hosted failure set did not reproduce consistently")
    if len(git("show", "-s", "--format=%P", culprit).split()) != 1:
        raise ValueError("culprit requires an operator-selected revert mainline")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"culprit={culprit}", file=out)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(f"ARM Release probes reproduced {failed!r} at `{culprit}`.", file=summary)


if __name__ == "__main__":
    main()
