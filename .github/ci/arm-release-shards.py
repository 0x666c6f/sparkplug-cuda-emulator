"""Plan full ARM main-push sharding and verify the current attempt's exact union."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import xml.etree.ElementTree as ET

ROSTER = runpy.run_path(str(Path(__file__).with_name("cpu-roster.py")))
SHARDS = 56
WEIGHTS = Path(__file__).with_name("arm-release-weights.tsv")
CONSTRAINTS = ("DEPENDS", "FIXTURES_SETUP", "FIXTURES_REQUIRED", "FIXTURES_CLEANUP",
               "RESOURCE_LOCK", "RESOURCE_GROUPS", "RUN_SERIAL", "PROCESSORS", "TIMEOUT")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def list_property(props, key):
    value = props.get(key, [])
    if isinstance(value, str):
        return [v for v in value.split(";") if v]
    require(isinstance(value, list) and all(isinstance(v, str) and v for v in value),
            f"unsupported {key} value")
    return value


def manifest(rows, weights, count=SHARDS):
    properties = {row["name"]: {p["name"]: p["value"] for p in row["properties"]} for row in rows}
    require(len(properties) == len(rows) and all(ROSTER["VALID_NAME"].fullmatch(n) for n in properties),
            "duplicate or invalid configured name")
    require(not any(p.get("DISABLED") for p in properties.values()), "disabled configured test")
    parent = {name: name for name in properties}

    def leader(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def join(names):
        ordered = sorted(names)
        for name in ordered[1:]:
            parent[leader(name)] = leader(ordered[0])

    fixtures, setup, required, locks = defaultdict(set), set(), set(), defaultdict(set)
    resources = set()
    for name, props in properties.items():
        depends = list_property(props, "DEPENDS")
        require(all(other in properties for other in depends), f"unknown DEPENDS for {name}")
        join({name, *depends})
        for key in ("FIXTURES_SETUP", "FIXTURES_REQUIRED", "FIXTURES_CLEANUP"):
            names = list_property(props, key)
            for fixture in names:
                fixtures[fixture].add(name)
            if key == "FIXTURES_SETUP":
                setup.update(names)
            if key == "FIXTURES_REQUIRED":
                required.update(names)
        for lock in list_property(props, "RESOURCE_LOCK"):
            locks[lock].add(name)
        if props.get("RESOURCE_GROUPS"):
            resources.add(name)
    require(required <= setup, f"unresolved fixture setup: {sorted(required - setup)}")
    for group in [*fixtures.values(), *locks.values(), resources]:
        join(group)

    components = defaultdict(list)
    estimates, unknown = {}, []
    for name, props in properties.items():
        components[leader(name)].append(name)
        if name in weights:
            estimates[name] = weights[name]
        else:
            unknown.append(name)
            timeout = float(props.get("TIMEOUT") or 300)
            estimates[name] = min(timeout, 300.0)

    require(len(components) >= count, "cannot fill all configured shard slots")
    groups = sorted((sorted(names) for names in components.values()),
                    key=lambda names: (-sum(estimates[n] for n in names), names))
    shards = [dict(names=[], projected_test_seconds=0.0) for _ in range(count)]
    for group in groups:
        shard = min(shards, key=lambda x: (x["projected_test_seconds"], len(x["names"])))
        shard["names"].extend(group)
        shard["projected_test_seconds"] += sum(estimates[name] for name in group)
    for shard in shards:
        shard["names"].sort()
        shard["projected_test_seconds"] = round(shard["projected_test_seconds"], 2)

    names = sorted(properties)
    require(Counter(n for shard in shards for n in shard["names"]) == Counter(names),
            "partition omits or duplicates a configured test")
    identity = {n: {key: properties[n][key] for key in CONSTRAINTS if key in properties[n]} for n in names}
    return {"roster_count": len(names), "roster_sha256": ROSTER["roster_digest"](names),
            "constraints_sha256": fingerprint(identity), "unknown": sorted(unknown), "shards": shards}


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_weights():
    weights = {}
    for line in WEIGHTS.read_text().splitlines():
        name, raw = line.split("\t")
        require(name not in weights and ROSTER["VALID_NAME"].fullmatch(name)
                and re.fullmatch(r"[0-9]+\.[0-9]{2}", raw), "invalid duration entry")
        weights[name] = float(raw)
    return weights


def checkout_identity():
    sha = os.environ["GITHUB_SHA"]
    require(re.fullmatch(r"[a-f0-9]{40}", sha) is not None, "invalid workflow checkout SHA")
    head, tree = subprocess.check_output(["git", "rev-parse", "HEAD", "HEAD^{tree}"], text=True).splitlines()
    require(head == sha, "runner checkout differs from the workflow SHA")
    return {"checkout": sha, "tree": tree, "run": os.environ["GITHUB_RUN_ID"],
            "attempt": os.environ["GITHUB_RUN_ATTEMPT"]}


def passing_names(junit, expected):
    suite = ET.parse(junit).getroot()
    cases = suite.findall("testcase")
    require(suite.tag == "testsuite" and cases == list(suite.iter("testcase"))
            and suite.get("tests") == str(len(expected))
            and all(suite.get(key) == "0" for key in ("failures", "disabled", "skipped"))
            and suite.get("errors", "0") == "0", "incomplete or failing JUnit suite")
    for marker in ("failure", "error", "skipped", "disabled"):
        require(next(suite.iter(marker), None) is None, f"JUnit contains {marker}")
    names = sorted(case.get("name", "") for case in cases)
    require(names == expected and all(case.get("status") == "run" for case in cases),
            "JUnit did not record every selected test passing exactly once")
    return names


def run(build, debug, shard, jobs, receipt):
    identity = checkout_identity()
    ROSTER["parity"](build, debug)
    rows = json.loads(subprocess.check_output(
        ["ctest", "--test-dir", str(build), "--show-only=json-v1"]))["tests"]
    plan = manifest(rows, read_weights())
    configured = ROSTER["roster"](build)
    require(len(configured) == plan["roster_count"]
            and ROSTER["roster_digest"](configured) == plan["roster_sha256"], "full Release roster differs")
    expected = plan["shards"][shard]["names"]
    pattern = "^(" + "|".join(re.escape(name) for name in expected) + ")$"
    require(len(pattern) < 100000 and ROSTER["roster"](build, pattern) == expected,
            "filtered discovery omits or expands the selected shard")
    junit = receipt.with_suffix(".xml").resolve()
    require(not receipt.exists() and not junit.exists(), "stale shard evidence")
    subprocess.run(["ctest", "--test-dir", str(build), "-R", pattern, "--parallel", str(jobs),
                    "--no-tests=error", "--output-on-failure", "--output-junit", str(junit)], check=True)
    observed = passing_names(junit, expected)
    receipt.write_text(json.dumps({**identity, "shard": shard, "plan_sha256": fingerprint(plan),
                                   "roster_count": plan["roster_count"], "roster_sha256": plan["roster_sha256"],
                                   "passed": observed}, sort_keys=True) + "\n")


def union(directory, identity, count=SHARDS):
    prefix = f"arm-release-{identity['run']}-{identity['attempt']}-"
    paths = {path.name: path for path in directory.iterdir()}
    require(set(paths) == {prefix + str(i) for i in range(count)}, "missing or unexpected shard artifact")
    passed = []
    contracts = set()
    for i in range(count):
        folder = paths[prefix + str(i)]
        require(folder.is_dir() and set(p.name for p in folder.iterdir()) == {"arm-release-receipt.json"},
                f"missing or unexpected receipt in shard {i}")
        receipt = json.loads((folder / "arm-release-receipt.json").read_bytes())
        require(all(receipt.get(k) == v for k, v in identity.items())
                and type(receipt.get("shard")) is int and receipt["shard"] == i, "stale or mislabelled shard")
        require(type(receipt.get("roster_count")) is int and receipt["roster_count"] > 0
                and all(re.fullmatch(r"[a-f0-9]{64}", receipt.get(k, "")) for k in ("plan_sha256", "roster_sha256")),
                "invalid roster contract")
        contracts.add((receipt["plan_sha256"], receipt["roster_count"], receipt["roster_sha256"]))
        names = receipt.get("passed")
        require(isinstance(names, list) and names and all(isinstance(n, str) and
                ROSTER["VALID_NAME"].fullmatch(n) for n in names), "invalid shard pass list")
        passed.extend(names)
    require(len(contracts) == 1, "shards disagree on the exact plan or full roster")
    _, total, digest = contracts.pop()
    require(len(passed) == len(set(passed)) == total and ROSTER["roster_digest"](passed) == digest,
            "shard union omits, duplicates or adds a configured test")
    print(f"CPU CTest shard union {total} {digest}: all passed exactly once")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    shard = subparsers.add_parser("run")
    shard.add_argument("build", type=Path)
    shard.add_argument("debug", type=Path)
    shard.add_argument("shard", type=int, choices=range(SHARDS))
    shard.add_argument("jobs", type=int)
    shard.add_argument("receipt", type=Path)
    verify = subparsers.add_parser("verify")
    verify.add_argument("directory", type=Path)
    options = parser.parse_args()
    if options.action == "run":
        require(options.jobs > 0, "CTest concurrency must be positive")
        run(options.build, options.debug, options.shard, options.jobs, options.receipt)
    else:
        union(options.directory, checkout_identity())


if __name__ == "__main__":
    main()
