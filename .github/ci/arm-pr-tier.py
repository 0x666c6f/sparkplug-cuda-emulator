"""Plan and verify a bounded ARM Release PR test sample."""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
IMPACT = runpy.run_path(str(HERE / "cpu-impact.py"))
SHARDS = runpy.run_path(str(HERE / "arm-release-shards.py"))
ROSTER = SHARDS["ROSTER"]
CAP = 150


def direct_matches(source, build, discovery, codemodel, changes):
    """Follow explicit test arguments, registration files and executable source edges."""
    configs = codemodel["configurations"]
    if codemodel["paths"] != {"source": str(source), "build": str(build)} or len(configs) != 1:
        raise ValueError("unexpected CMake codemodel")
    inputs = {}
    reply = build / ".cmake/api/v1/reply"
    for ref in configs[0]["targets"]:
        target = json.loads((reply / Path(ref["jsonFile"]).name).read_text())
        paths = {source / item["path"] for item in target.get("sources", [])
                 if not item.get("isGenerated")}
        for artifact in target.get("artifacts", []):
            inputs[(build / artifact["path"]).resolve()] = paths

    frames = discovery["backtraceGraph"]
    for row in discovery["tests"]:
        frame = row.get("backtrace")
        paths = set()
        while frame is not None:
            node = frames["nodes"][frame]
            paths.add(source / frames["files"][node["file"]])
            parent = node.get("parent")
            if parent is not None and parent >= frame:
                raise ValueError("invalid CTest backtrace")
            frame = parent
        for word in row.get("command", []):
            for arg in (word, word.partition("=")[2]):
                if not arg.startswith("/"):
                    continue
                path = Path(arg)
                paths.add(path)
                paths.update(inputs.get(path.resolve(), ()))
        # A registered checker owns fixtures in its immediate test folder.
        # Paths outside tests/ participate only through literal direct edges.
        fixture_dirs = {path if path.is_dir() else path.parent for path in paths
                        if path.is_relative_to(source / "tests") and
                        len(path.relative_to(source).parts) >= 3}
        matched = {str(path.relative_to(source)) for path in changes
                   if path in paths or any(path.is_relative_to(folder) for folder in fixture_dirs)}
        if matched:
            yield row["name"], matched


def select(rows, smoke, matches, weights):
    close = IMPACT["fixture_closure"]
    if len(set(smoke)) != len(smoke) or not set(smoke) <= rows.keys():
        raise ValueError(f"duplicate or missing fixed smoke tests: {sorted(set(smoke) - rows.keys())}")
    selected = close(rows, smoke)
    if len(selected) > CAP:
        raise ValueError("smoke fixture closure exceeds the PR cap")
    deferred = []
    for name in sorted(matches, key=lambda n: (weights.get(n, 60), n)):
        group = close(rows, [name])
        if len(selected | group) <= CAP:
            selected.update(group)
        else:
            deferred.append(name)
    return sorted(selected), sorted(set(deferred) - selected)


def prepare(source, build, base, head, checkout, smoke_path):
    repo = source / ".git"
    IMPACT["validate_checkout"](repo, base, head, checkout)
    raw = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", base, checkout, "--"])
    changes = {source / os.fsdecode(path) for path in raw.split(b"\0") if path}
    discovery = IMPACT["ctest_rows"](build)
    rows = {row["name"]: {"properties": {item["name"]: item["value"]
                                        for item in row.get("properties", [])}}
            for row in discovery["tests"]}
    reply = build / ".cmake/api/v1/reply"
    index, = reply.glob("index-*.json")
    ref = json.loads(index.read_text())["reply"]["codemodel-v2"]
    model = json.loads((reply / Path(ref["jsonFile"]).name).read_text())
    matches = dict(direct_matches(source, build, discovery, model, changes))
    smoke = [line for line in smoke_path.read_text().splitlines() if line and not line.startswith("#")]
    selected, deferred = select(rows, smoke, matches, SHARDS["read_weights"]())
    mapped = set().union(*matches.values())
    plan = {"checkout": checkout, "configured_count": len(rows),
            "configured_sha256": ROSTER["roster_digest"](rows), "fixed_smoke_count": len(smoke),
            "direct": {name: sorted(paths) for name, paths in sorted(matches.items())},
            "deferred_direct": deferred, "no_direct_match": sorted(
                str(path.relative_to(source)) for path in changes if str(path.relative_to(source)) not in mapped),
            "selected": selected}
    pattern = "^(" + "|".join(re.escape(name) for name in selected) + ")$"
    if ROSTER["roster"](build, pattern) != selected:
        raise ValueError("PR filter does not discover exactly the bounded fixture closure")
    return plan, pattern


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("jobs", type=int)
    args = parser.parse_args()
    source = Path.cwd().resolve()
    base, head, checkout = (os.environ[key] for key in ("PR_BASE", "PR_HEAD", "GITHUB_SHA"))
    plan, pattern = prepare(source, args.build.resolve(), base, head, checkout, HERE / "arm-pr-smoke.txt")
    print("ARM PR bounded plan " + json.dumps(plan, sort_keys=True), flush=True)
    with tempfile.TemporaryDirectory(prefix="arm-pr-tier-") as directory:
        junit = Path(directory) / "ctest.xml"
        subprocess.run(["timeout", "--kill-after=5s", "285s",
                        "ctest", "--test-dir", str(args.build), "-R", pattern, "--parallel", str(args.jobs),
                        "--no-tests=error", "--output-on-failure", "--output-junit", str(junit)], check=True)
        SHARDS["passing_names"](junit, plan["selected"])


if __name__ == "__main__":
    main()
