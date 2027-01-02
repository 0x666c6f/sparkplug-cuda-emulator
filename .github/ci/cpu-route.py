"""Classify a same-repository CI checkout without weakening required validation."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


ROSTER = Path(__file__).with_name("cpu-roster.py")
OID = re.compile(r"[0-9a-f]{40}")
RAW = re.compile(rb":([0-7]{6}) ([0-7]{6}) [0-9a-f]{40} [0-9a-f]{40} ([AMDT])")
# Reviewed prose only. Root README, generated coverage and referenced build docs stay full.
PROSE = {"docs/PTX_ADDRESS.md"}


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def read_changes(raw):
    if not raw or not raw.endswith(b"\0"):
        raise ValueError("empty or incomplete diff")
    fields = raw[:-1].split(b"\0")
    if len(fields) % 2:
        raise ValueError("incomplete diff entry")
    entries = []
    for header, path in zip(fields[::2], fields[1::2], strict=True):
        match = RAW.fullmatch(header)
        name = path.decode("utf-8")
        if not match or not name or any(part in {"", ".", ".."} for part in name.split("/")):
            raise ValueError("invalid diff entry")
        entries.append((name, *match.groups()))
    if len({entry[0] for entry in entries}) != len(entries):
        raise ValueError("duplicate diff path")
    return entries


def reviewed_prose(entry):
    name, old, new, status = entry
    return name in PROSE and old == new == b"100644" and status == b"M"


def classify(event, checkout, base, head):
    if not OID.fullmatch(checkout) or git("rev-parse", "HEAD").decode().strip() != checkout:
        raise ValueError("checkout identity differs from event")
    if event in {"push", "schedule", "workflow_dispatch"}:
        return "full", "full", "main or periodic event"
    if event != "pull_request" or not all(OID.fullmatch(sha) and set(sha) != {"0"} for sha in (base, head)):
        raise ValueError("missing exact pull-request identity")
    parents = git("show", "-s", "--format=%P", checkout).decode().split()
    if parents != [base, head]:
        raise ValueError("checkout parents differ from the event base and head")
    raw = git("diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, checkout, "--")
    entries = read_changes(raw)
    if all(map(reviewed_prose, entries)):
        return "docs", "skip", "existing reviewed prose only; full Release gate retained"
    if any(old in {b"120000", b"160000"} or new in {b"120000", b"160000"} or status == b"T"
           or (status == b"M" and old != new) for _, old, new, status in entries):
        return "unknown", "full", "mode or type change needs review"
    return "full", "full", "non-prose changes require full validation"


def main():
    checkout = os.environ.get("GITHUB_SHA", "")
    base = os.environ.get("PR_BASE", "")
    head = os.environ.get("PR_HEAD", "")
    try:
        route, debug, reason = classify(os.environ.get("GITHUB_EVENT_NAME", ""), checkout, base, head)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        route, debug, reason = "unknown", "full", f"classification failed ({type(exc).__name__})"
    print(json.dumps({"route": route, "debug": debug, "reason": reason, "checkout": checkout,
                      "base": base, "head": head, "classifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "selector_sha256": hashlib.sha256(ROSTER.read_bytes()).hexdigest()}))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        verified_checkout = checkout if route != "unknown" else ""
        out.write(f"route={route}\ndebug={debug}\ncheckout={verified_checkout}\n")


if __name__ == "__main__":
    main()
