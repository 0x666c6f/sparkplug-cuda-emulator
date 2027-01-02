"""Run supplemental local feedback for one pinned rounding checker change."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


BASE = "7893aed933cf80d30f22cffe1d96914bf4e6e8e2"
BASE_TREE = "85516bbe8a400b88661d81c726dbb3c985f886ba"
CHECKER = "tests/rounding/check.py"
LITERAL = "rounding_functions"
FILTER = f"^{LITERAL}$"


class FullValidationRequired(ValueError):
    """The local path could not establish its exact scope."""


def git(repo, *args):
    return subprocess.check_output(["git", "--git-dir", str(repo), *args])


def selection(repo, candidate):
    if not re.fullmatch(r"[a-f0-9]{40}", candidate):
        raise FullValidationRequired("candidate must be an exact commit ID")
    if git(repo, "rev-parse", f"{candidate}^{{commit}}").decode().strip() != candidate:
        raise FullValidationRequired("candidate is not the exact commit")
    if git(repo, "rev-parse", f"{BASE}^{{tree}}").decode().strip() != BASE_TREE:
        raise FullValidationRequired("signed-base tree differs")
    if git(repo, "show", "-s", "--format=%P", candidate).decode().split() != [BASE]:
        raise FullValidationRequired("candidate must have the single pinned base parent")
    raw = git(repo, "diff", "--raw", "--no-abbrev", "--no-renames", "-z", BASE, candidate, "--")
    match = re.fullmatch(rb":100644 100644 ([a-f0-9]{40}) ([a-f0-9]{40}) M\0" +
                         CHECKER.encode().replace(b".", rb"\.") + rb"\0", raw)
    if not match:
        raise FullValidationRequired("only a regular-file rounding checker edit is covered")
    return {"base": BASE, "base_tree": BASE_TREE, "head": candidate,
            "tree": git(repo, "rev-parse", f"{candidate}^{{tree}}").decode().strip(),
            "old_checker_blob": match[1].decode(), "new_checker_blob": match[2].decode(),
            "path": CHECKER, "target": LITERAL, "required_names": [LITERAL]}


def discover(build, source):
    command = ["ctest", "--test-dir", str(build), "-R", FILTER]
    rows = json.loads(subprocess.check_output([*command, "--show-only=json-v1"]))["tests"]
    if [row["name"] for row in rows] != [LITERAL]:
        raise FullValidationRequired("CTest discovery did not return the exact required name")
    row = rows[0]
    props = {prop["name"]: prop["value"] for prop in row["properties"]}
    actual = row.get("command", [])
    if (props != {"TIMEOUT": 90.0, "WORKING_DIRECTORY": str(build)} or not actual or
            Path(actual[0]).name != "python3" or
            actual[1:] != ["-IB", str(source / CHECKER), str(build / LITERAL)]):
        raise FullValidationRequired("CTest command or fixture properties differ")
    return command, row


def observed_cases(junit, returncode, names):
    if not junit.is_file():
        raise FullValidationRequired("CTest did not emit execution evidence")
    suite = ET.parse(junit).getroot()
    cases = list(suite.iter("testcase"))
    if (suite.tag != "testsuite" or cases != suite.findall("testcase") or
            sorted(case.get("name", "") for case in cases) != sorted(names)):
        raise FullValidationRequired("execution evidence omits or duplicates a required name")
    outcomes = {}
    for case in cases:
        markers = case.findall("failure")
        status = case.get("status"), len(markers)
        if status not in {("run", 0), ("fail", 1)} or any(m.get("message") != "Failed" for m in markers):
            raise FullValidationRequired("CTest did not record a completed pass or failure")
        outcomes[case.get("name")] = "failed" if markers else "passed"
    failures = sum(value == "failed" for value in outcomes.values())
    expected = {"tests": str(len(names)), "failures": str(failures), "disabled": "0", "skipped": "0"}
    if (len(list(suite.iter("failure"))) != failures or
            any(next(suite.iter(marker), None) is not None for marker in ("error", "skipped", "disabled")) or
            any(suite.get(key) != value for key, value in expected.items()) or suite.get("errors", "0") != "0" or
            returncode != (8 if failures else 0)):
        raise FullValidationRequired("CTest status, suite counters and failure markers disagree")
    return outcomes


def observed_case(junit, returncode):
    return observed_cases(junit, returncode, [LITERAL])[LITERAL]


# Only reviewed, existing golden data files can change under selective Release.
# Pin every other tracked input except this policy and its workflow, whose
# changes are rejected for PRs by both the workflow and the raw diff check.
PR_GOLDENS = {
    "tests/rounding/golden.txt": ("rounding_functions",),
    "tests/texture_steep_levels/gb10.txt": (
        "texture_steep_levels", "texture_steep_levels_installed",
    ),
}
PR_POLICY = {".github/ci/cpu-feedback.py", ".github/workflows/cpu.yml"}
PR_DEPENDENCIES = "bb778b742c90e59282011fafb361de7e578967c11a9fbb3769e6a0a58b3a7d8a"


def dependency_digest(repo, base):
    entries = git(repo, "ls-tree", "-r", "-z", "--full-tree", base).split(b"\0")
    excluded = {path.encode() for path in PR_GOLDENS.keys() | PR_POLICY}
    return hashlib.sha256(b"".join(
        entry + b"\0" for entry in entries if entry and entry.split(b"\t", 1)[1] not in excluded
    )).hexdigest()


def validate_golden(path, before, after):
    if len(after) > 65536 or not after.endswith(b"\n"):
        raise FullValidationRequired(f"unsupported golden framing: {path}")
    old, new = before.splitlines(), after.splitlines()
    if not new or len(old) != len(new):
        raise FullValidationRequired(f"golden row count changed: {path}")
    for previous, current in zip(old, new, strict=True):
        if path == "tests/rounding/golden.txt":
            match = re.fullmatch(rb"[0-9a-f]{64} ([A-Za-z_][A-Za-z_0-9]*)", current)
            valid = match and previous.partition(b" ")[2] == match[1]
        else:
            word = rb"[0-9a-f]{8}(?:\*[1-9][0-9]{0,3})?"
            match = re.fullmatch(rb"([^ ]+) (" + word + rb"(?: " + word + rb")*)", current)
            valid = (match and previous.partition(b" ")[0] == match[1] and sum(
                int(word.partition(b"*")[2] or 1) for word in match[2].split()
            ) == 1024)
        if not valid:
            raise FullValidationRequired(f"unsupported golden records: {path}")


def pr_selection(repo, base, head, checkout):
    if not all(re.fullmatch(r"[a-f0-9]{40}", oid) for oid in (base, head, checkout)):
        raise FullValidationRequired("missing exact PR identity")
    if (git(repo, "rev-parse", "HEAD").decode().strip() != checkout or
            git(repo, "show", "-s", "--format=%P", checkout).decode().split() != [base, head]):
        raise FullValidationRequired("checkout or exact PR parents differ")
    raw = git(repo, "diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, checkout, "--")
    fields = raw[:-1].split(b"\0")
    if not raw.endswith(b"\0") or len(fields) % 2:
        raise FullValidationRequired("missing or malformed PR delta")
    selected = set()
    for header, raw_path in zip(fields[::2], fields[1::2], strict=True):
        path = raw_path.decode()
        if path not in PR_GOLDENS:
            raise FullValidationRequired(f"no reviewed impact mapping: {path}")
        if not re.fullmatch(rb":100644 100644 [a-f0-9]{40} [a-f0-9]{40} M", header):
            raise FullValidationRequired(f"expected an existing regular-file edit: {path}")
        old = git(repo, "show", f"{base}:{path}")
        validate_golden(path, old, git(repo, "show", f"{checkout}:{path}"))
        selected.update(PR_GOLDENS[path])
    if not selected or dependency_digest(repo, base) != PR_DEPENDENCIES:
        raise FullValidationRequired("exact base dependency snapshot is unreviewed")
    return sorted(selected)


def pr_release(argv):
    parser = argparse.ArgumentParser(description="Run reviewed impacted ARM Release tests.")
    parser.add_argument("build", type=Path)
    parser.add_argument("jobs", type=int)
    args = parser.parse_args(argv)
    try:
        if (os.environ.get("GITHUB_EVENT_NAME") != "pull_request" or os.environ.get("BUILD_TYPE") != "Release"
                or os.environ.get("GITHUB_BASE_REF") != "main" or args.jobs < 1):
            raise FullValidationRequired("selective Release requires an exact main PR")
        repo = Path(subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], text=True).strip())
        names = pr_selection(repo, *(os.environ.get(key, "") for key in ("PR_BASE", "PR_HEAD", "GITHUB_SHA")))
        command = ["ctest", "--test-dir", str(args.build), "-R", "^(" + "|".join(map(re.escape, names)) + ")$"]
        rows = json.loads(subprocess.check_output([*command, "--show-only=json-v1"]))["tests"]
        if (sorted(row["name"] for row in rows) != names or
                any(not row.get("command") or any(p["name"] == "DISABLED" and p["value"]
                    for p in row.get("properties", [])) for row in rows)):
            raise FullValidationRequired("effective CTest rules omit, disable or expand the reviewed names")
        with tempfile.TemporaryDirectory(prefix="impacted-release-") as directory:
            junit = Path(directory) / "ctest.xml"
            result = subprocess.run([*command, "--parallel", str(args.jobs), "--no-tests=error",
                                     "--output-on-failure", "--output-junit", str(junit)])
            verdict = observed_cases(junit, result.returncode, names)
        print(json.dumps({"route": "impacted", "checkout": os.environ["GITHUB_SHA"],
                          "required_names": names, "executed": verdict}), flush=True)
        return 8 if "failed" in verdict.values() else 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, ET.ParseError) as error:
        print(json.dumps({"route": "full_required", "executed": {}, "reason": str(error)}), flush=True)
        return 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("git_dir", type=Path)
    parser.add_argument("candidate")
    parser.add_argument("scratch", type=Path, help="new, private path for this run")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    evidence = {"scope": "supplemental local ARM Debug", "executed": []}
    try:
        if platform.machine() not in {"aarch64", "arm64"} or args.jobs < 1:
            raise FullValidationRequired("requires a local ARM64 build and positive parallelism")
        repo, scratch = args.git_dir.resolve(), args.scratch.resolve()
        evidence.update(selection(repo, args.candidate))
        scratch.mkdir(mode=0o700)
        source, build = scratch / "source", scratch / "Debug"
        source.mkdir()
        archive = scratch / "source.tar"
        git(repo, "archive", "-o", str(archive), args.candidate)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(source)], check=True)
        subprocess.run(["cmake", "-S", str(source), "-B", str(build), "-G", "Ninja",
                        "-DCMAKE_BUILD_TYPE=Debug", "-DCUDA_EMULATOR_FIXTURES=ON"], check=True)
        subprocess.run(["cmake", "--build", str(build), "--target", LITERAL,
                        "--parallel", str(args.jobs)], check=True)
        command, evidence["registration"] = discover(build, source)
        evidence["binary_sha256"] = hashlib.sha256((build / LITERAL).read_bytes()).hexdigest()
        junit = scratch / "junit.xml"
        result = subprocess.run([*command, "--output-on-failure", "--no-tests=error",
                                 "--output-junit", str(junit)])
        verdict = observed_case(junit, result.returncode)
        evidence.update(route="supplemental", executed=[{"name": LITERAL, "verdict": verdict}])
        code = result.returncode
    except (OSError, ValueError, subprocess.SubprocessError, ET.ParseError) as error:
        evidence.update(route="full_required", reason=str(error))
        code = 10
    print(json.dumps(evidence, sort_keys=True))
    return code


if __name__ == "__main__":
    if sys.argv[1:2] == ["--pr-release"]:
        sys.exit(pr_release(sys.argv[2:]))
    sys.exit(main())
