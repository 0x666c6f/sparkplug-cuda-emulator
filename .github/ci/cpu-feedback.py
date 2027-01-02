"""Run supplemental local feedback for one pinned rounding checker change."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


BASE = "7893aed933cf80d30f22cffe1d96914bf4e6e8e2"
BASE_TREE = "85516bbe8a400b88661d81c726dbb3c985f886ba"
CHECKER = "tests/rounding/check.py"
LITERAL = "rounding_functions"
FILTER = f"^{LITERAL}$"
NARROW_INPUTS = {
    "CMakeLists.txt": "0422cebc850464e8eee4702c95992870efae77bc",
    "cmake": "69b9698b7d579dda1a3a8d8b714eef40b84b2758",
    CHECKER: "bbe493a988572c3823705581f10aca4433bb653d",
}
NARROW_TARGETS = (LITERAL, "cuda_emulator_sim", "cuda_emulator_races", "cuda_emulator_device_error_text")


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


def pr_release(argv):
    """Validate the exact PR closure, then execute only its verified CTest names."""
    parser = argparse.ArgumentParser(description="Run dependency-selected ARM Release tests.")
    parser.add_argument("build", type=Path)
    parser.add_argument("jobs", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--narrow-build", action="store_true")
    mode.add_argument("--built-narrow", action="store_true")
    args = parser.parse_args(argv)
    narrow = args.narrow_build or args.built_narrow
    impact = runpy.run_path(str(Path(__file__).with_name("cpu-impact.py")))
    try:
        if (os.environ.get("GITHUB_EVENT_NAME") != "pull_request" or os.environ.get("BUILD_TYPE") != "Release"
                or os.environ.get("GITHUB_BASE_REF") != "main" or args.jobs < 1):
            raise FullValidationRequired("selective Release requires an exact main PR")
        repo = Path(subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], text=True).strip())
        source = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
        build = args.build.resolve()
        base, head, checkout = (os.environ.get(key, "") for key in ("PR_BASE", "PR_HEAD", "GITHUB_SHA"))
        impact["validate_checkout"](repo, base, head, checkout)
        paths = impact["classify_paths"](repo, base, checkout)
        impact["changed_leaf_references"](repo, checkout, paths)
        if narrow:
            if impact["read_delta"](repo, base, checkout) != {"tests/rounding/golden.txt": "M"}:
                raise FullValidationRequired("narrow build only covers the reviewed rounding golden")
            subprocess.run(["git", "diff", "--quiet", checkout, "--"], check=True, cwd=source)
            for path, oid in NARROW_INPUTS.items():
                if git(repo, "rev-parse", f"{checkout}:{path}").decode().strip() != oid:
                    raise FullValidationRequired(f"reviewed build or test input differs: {path}")
        with tempfile.TemporaryDirectory(prefix="impacted-release-") as directory:
            scratch = Path(directory)
            base_source, base_build = scratch / "source", scratch / "baseline"
            base_source.mkdir()
            archive = scratch / "base.tar"
            git(repo, "archive", "-o", str(archive), base)
            subprocess.run(["tar", "-xf", str(archive), "-C", str(base_source)], check=True)
            impact["configure"](base_source, base_build, launcher="ccache")
            earlier = impact["snapshot"](base_source, base_build, placeholders=True)
            temporary_artifacts = []
            try:
                current = impact["snapshot"](source, build, placeholders=narrow,
                                             temporary_artifacts=temporary_artifacts)
            finally:
                for artifact in temporary_artifacts:
                    artifact.unlink()
            compiled_paths = [*paths["engine"], *paths["headers"],
                              *(path for path in paths["changes"] if path.startswith("tests/")
                                and Path(path).suffix.lower() in impact["COMPILE_SOURCE"])]
            targets = (impact["compiler_consumers"](source, build, compiled_paths, current["targets"])
                       if compiled_paths else None)
            plan = impact["graph_plan"](paths, earlier, current, targets)
            if narrow:
                if plan["selected"] != [LITERAL] or plan["fixture_expansion"]:
                    raise FullValidationRequired("narrow target closure differs")
                if args.narrow_build:
                    subprocess.run(["cmake", "--build", str(build), "--target", *NARROW_TARGETS,
                                    "--parallel", str(args.jobs)], check=True)
                discover(build, source)
            impact["verify_filtered"](build, plan)
            if args.narrow_build:
                print(json.dumps({"route": "narrow_build", "checkout": checkout,
                                  "configured_count": plan["full_count"],
                                  "configured_sha256": plan["full_sha256"], "targets": NARROW_TARGETS,
                                  "required_names": plan["selected"]}), flush=True)
                return 0
            junit = scratch / "ctest.xml"
            result = subprocess.run(["ctest", "--test-dir", str(build), "-R", plan["filter"], "--parallel",
                                     str(args.jobs), "--no-tests=error", "--output-on-failure",
                                     "--output-junit", str(junit)])
            verdict = observed_cases(junit, result.returncode, plan["selected"])
        print(json.dumps({"route": "impacted", "checkout": checkout, "required_names": plan["selected"],
                          "configured_count": plan["full_count"], "configured_sha256": plan["full_sha256"],
                          "fixture_expansion": plan["fixture_expansion"], "engine_targets": plan["engine_targets"],
                          "executed": verdict}), flush=True)
        return 8 if "failed" in verdict.values() else 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError, ET.ParseError) as error:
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
