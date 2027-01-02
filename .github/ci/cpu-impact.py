"""Conservative impacted Release planning using the exact configured CTest/build graphs."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess as sp


class FullRequired(ValueError):
    """The available metadata cannot establish a closed subset."""


OID = re.compile(r"[0-9a-f]{40}")
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")
PATH = re.compile(r"[A-Za-z0-9_.+/-]+")
RAW = re.compile(rb":([0-7]{6}) ([0-7]{6}) [0-9a-f]{40} [0-9a-f]{40} ([AM])")
LEAF = re.compile(r"(?:^|/)tests/([A-Za-z0-9_.+-]+)(?:/|$)")
COMPILE_SOURCE = {".c", ".cc", ".cpp", ".cxx", ".cu"}
LEAF_HEADER = {".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".cuh", ".tpp", ".ipp"}
LIMIT = 100000
# Existing compile-only users of calls.h are independent of rounding/golden.txt.
ROUNDING_INCLUDE_SOURCES = {
    "tests/cycles/check.cpp": "3e9cf38493d5bbf4838119eac83efa1c5150604fc754b0b3dcfbbd61b2826a60",
    "tests/cycles/device.cu": "8383018f14ad9d3d8fa8e065c3b05dc083fd7c1953428b07016098073759f909",
    "tests/double_modes/inputs.h": "1bf893974f55dde3fa68998cb2a8cba3dfcc7e5944973ce36340f3710457c4f4",
}
ROUNDING_CALLS_SHA256 = "1066a337b55abda0c92bfcd87d48631d18068716ca92740b2720343bf163db49"


def git(repo, *args):
    return sp.check_output(["git", "--git-dir", str(repo), *args])


def require(condition, reason):
    if not condition:
        raise FullRequired(reason)


def validate_checkout(repo, base, head, checkout):
    require(all(OID.fullmatch(oid) for oid in (base, head, checkout)), "missing exact PR identity")
    actual = git(repo, "rev-parse", "HEAD").decode().strip()
    parents = git(repo, "show", "-s", "--format=%P", checkout).decode().split()
    require(actual == checkout and parents == [base, head], "checkout or exact PR parents differ")


def read_delta(repo, base, checkout):
    raw = git(repo, "diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, checkout, "--")
    fields = raw[:-1].split(b"\0")
    require(raw.endswith(b"\0") and not len(fields) % 2, "empty or malformed exact diff")
    changes = {}
    for header, path in zip(fields[::2], fields[1::2], strict=True):
        match = RAW.fullmatch(header)
        name = path.decode()
        require(PATH.fullmatch(name) and not any(p in {"", ".", ".."} for p in name.split("/")),
                "unsupported path in exact diff")
        require(match, f"deleted, renamed, type-changed or unsupported path: {name}")
        old, new, operation = match.groups()
        require(new in {b"100644", b"100755"} and (old == new if operation == b"M" else old == b"000000"),
                f"file mode or type changed: {name}")
        require(name not in changes, f"duplicate exact diff path: {name}")
        changes[name] = operation.decode()
    return changes


# Only literal local registrations or changes to the local executable defined
# beside them are permitted to alter the root configure. This grammar accepts
# standard quoted CMake arguments and deliberately refuses bracket arguments.
TOKEN = re.compile(r'\s+|#[^\n]*|"(?:[^"\\]|\\.)*"|[()]|[^\s()#"]+')
TARGET_COMMANDS = {"target_link_libraries", "target_compile_definitions", "target_compile_features"}
TARGET_ARGUMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:+-]*(?:=[A-Za-z0-9_.+-]+)?")


def local_registration(text, path):
    tokens = []
    end = 0
    require(not re.search(r"\[=*\[|\$(?:ENV|CACHE)\{|\\[\n\r]", text), f"unsupported local CMake grammar: {path}")
    for match in TOKEN.finditer(text):
        require(match.start() == end, f"unparsed local CMake: {path}")
        end = match.end()
        raw = match.group()
        if raw.startswith("#") or raw.isspace():
            continue
        tokens.append(raw)
    require(end == len(text), f"unparsed local CMake tail: {path}")
    calls = []
    cursor = 0
    while cursor < len(tokens):
        command = tokens[cursor].lower()
        require(cursor + 1 < len(tokens) and tokens[cursor + 1] == "(", f"non-declarative local CMake: {path}")
        args = []
        cursor += 2
        while cursor < len(tokens) and tokens[cursor] != ")":
            arg = tokens[cursor]
            require(arg != "(", f"unsupported nested local CMake: {path}")
            args.append(arg[1:-1] if arg.startswith('"') else arg)
            cursor += 1
        require(cursor < len(tokens) and args, f"invalid local CMake command: {path}")
        calls.append((command, args))
        cursor += 1
    declarations = [args for command, args in calls if command == "fixture_tests"]
    require(len(declarations) == 1 and declarations[0][0] == "NAMES", f"missing literal fixture declaration: {path}")
    declared = declarations[0][1:]
    if "NEEDS" in declared:
        declared = declared[:declared.index("NEEDS")]
    require(declared and len(set(declared)) == len(declared) and all(NAME.fullmatch(n) for n in declared),
            f"unsupported fixture names: {path}")
    targets = set()
    actual = set()
    for command, args in calls:
        if command == "fixture_tests":
            continue
        if command == "add_test":
            require(len(args) >= 4 and args[0] == "NAME" and args[1] in declared and args[2] == "COMMAND",
                    f"registration outside its own folder: {path}")
            actual.add(args[1])
        elif command == "set_tests_properties":
            indices = [i for i, value in enumerate(args) if value == "PROPERTIES"]
            require(indices and indices[0] > 0 and set(args[:indices[0]]).issubset(declared),
                    f"property update outside its own folder: {path}")
        elif command == "add_executable":
            require(len(args) > 1 and NAME.fullmatch(args[0]) and args[0] not in targets and
                    not any(word in {"ALIAS", "IMPORTED"} for word in args[1:]),
                    f"unreviewed local build target: {path}")
            folder = path.rsplit("/", 1)[0]
            for arg in args[1:]:
                local = arg.replace("${CMAKE_CURRENT_LIST_DIR}/", folder + "/")
                local = local.removeprefix("${CMAKE_CURRENT_SOURCE_DIR}/")
                require(local.startswith(folder + "/") and
                        not any(part in {"", ".", ".."} for part in local.split("/")) and
                        PATH.fullmatch(local) and PurePosixPath(local).suffix.lower() in COMPILE_SOURCE,
                        f"unproven executable source boundary: {path}")
            targets.add(args[0])
        elif command in TARGET_COMMANDS:
            require(args[0] in targets and len(args) > 2 and args[1] in {"PRIVATE", "PUBLIC", "INTERFACE"} and
                    all(TARGET_ARGUMENT.fullmatch(arg) for arg in args[2:]),
                    f"unreviewed target update or build flags: {path}")
        elif command == "set":
            require(re.fullmatch(r"replay|[a-z][a-z0-9_]*_check", args[0]) and
                    not any(word in {"CACHE", "PARENT_SCOPE", "FORCE"} for word in args[1:]),
                    f"nonlocal variable or cache change: {path}")
        else:
            raise FullRequired(f"unsupported local CMake command {command}: {path}")
    require(set(declared) == actual, f"fixture names do not match literal registrations: {path}")


def classify_paths(repo, base, checkout):
    changes = read_delta(repo, base, checkout)
    folders, engine = set(), set()
    headers = set()
    for path in changes:
        bits = path.split("/")
        name = bits[-1]
        suffix = PurePosixPath(path).suffix.lower()
        if bits[0] == "emu":
            require(len(bits) == 2 and suffix in COMPILE_SOURCE and not name.startswith(("api.", "cuda_emu.")),
                    f"shared or unsupported emulator dependency: {path}")
            engine.add(path)
            continue
        require(len(bits) >= 3 and bits[0] == "tests" and NAME.fullmatch(bits[1]),
                f"shared, policy or unmapped path: {path}")
        require(not any(re.match(r"^(?:gen(?:erate)?|generator|freeze)(?:[_.-]|$)", part, re.I)
                        for part in bits[2:]), f"fixture generator change: {path}")
        if suffix == ".cmake" or name == "CMakeLists.txt":
            if len(bits) == 3 and name == "tests.cmake":
                local_registration(git(repo, "show", f"{checkout}:{path}").decode(), path)
            else:
                require(name == "CMakeLists.txt", f"unreviewed fixture registration or build helper: {path}")
        if suffix in LEAF_HEADER:
            headers.add(path)
        folders.add(bits[1])
    return {"changes": sorted(changes), "folders": sorted(folders), "engine": sorted(engine), "headers": sorted(headers)}


def changed_leaf_references(repo, checkout, scope):
    """Outside references to a changed fixture are not covered by its local rule."""
    for leaf in scope["folders"]:
        result = sp.run(["git", "--git-dir", str(repo), "grep", "-l", "-z", "-I", "-F",
                         "-e", f"tests/{leaf}/", "-e", f"../{leaf}/", checkout, "--", "tests", "emu", "tools", "cmake"],
                        stdout=sp.PIPE, check=False)
        require(result.returncode in {0, 1}, "cannot inspect external fixture references")
        for entry in result.stdout.split(b"\0"):
            if not entry:
                continue
            path = entry.decode().split(":", 1)[1]
            if path.startswith(f"tests/{leaf}/") or path.endswith(".md"):
                continue
            # The deployed rounding-golden scope remains valid when the
            # cycles test includes its unchanged input generator, calls.h.
            changed = {name for name in scope["changes"] if name.startswith(f"tests/{leaf}/")}
            if (path in ROUNDING_INCLUDE_SOURCES and changed == {"tests/rounding/golden.txt"} and
                    hashlib.sha256(git(repo, "show", f"{checkout}:{path}")).hexdigest()
                    == ROUNDING_INCLUDE_SOURCES[path] and
                    hashlib.sha256(git(repo, "show", f"{checkout}:tests/rounding/calls.h")).hexdigest()
                    == ROUNDING_CALLS_SHA256):
                continue
            raise FullRequired(f"fixture {leaf} is referenced outside its folder: {path}")


def read_json(path):
    return json.loads(path.read_bytes())


def normalize(source, build):
    unpack = build / ("cuda-emulator-cccl-" + hashlib.sha256(str(build).encode()).hexdigest()[:16])

    def clean(value):
        if isinstance(value, str):
            return value.replace(str(unpack), "$CCCL").replace(str(build), "$BUILD").replace(str(source), "$SOURCE")
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if key not in {"backtrace", "backtraceGraph"}}
        return value

    return clean


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def query(build):
    path = build / ".cmake/api/v1/query"
    path.mkdir(parents=True, exist_ok=True)
    for name in ("codemodel-v2", "cmakeFiles-v1"):
        (path / name).touch()


def configure(source, build, launcher=None):
    query(build)
    command = ["cmake", "-S", str(source), "-B", str(build), "-G", "Ninja",
               "-DCMAKE_BUILD_TYPE=Release", "-DCUDA_EMULATOR_FIXTURES=ON"]
    if launcher:
        command.append(f"-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}")
    sp.run(command, check=True)


def ctest_rows(build, pattern=None):
    args = ["ctest", "--test-dir", str(build), "--show-only=json-v1"]
    if pattern:
        args += ["-R", pattern]
    response = json.loads(sp.check_output(args))
    require(response["kind"] == "ctestInfo" and response["version"]["major"] == 1, "unknown CTest discovery format")
    names = [row["name"] for row in response["tests"]]
    require(names and len(set(names)) == len(names) and all(NAME.fullmatch(name) for name in names),
            "empty, duplicate or unrecognized CTest names")
    for row in response["tests"]:
        require(row.get("command") and not any(p["name"] == "DISABLED" and p["value"] for p in row.get("properties", [])),
                f"unavailable or disabled CTest command: {row['name']}")
    return response


def under_leaf(values):
    return {match[1] for value in values for match in LEAF.finditer(value)}


def closure(seeds, graph):
    visited = set(seeds)
    pending = list(visited)
    while pending:
        for target in graph[pending.pop()]:
            if target not in visited:
                visited.add(target)
                pending.append(target)
    return visited


def snapshot(source, build, *, placeholders=False, temporary_artifacts=None):
    """Read CMake file API and json-v1 CTest registrations, including backtraces."""
    source, build = source.resolve(), build.resolve()
    clean = normalize(source, build)
    reply = build / ".cmake/api/v1/reply"
    indexes = sorted(reply.glob("index-*.json"))
    require(len(indexes) == 1, "missing or ambiguous CMake file API reply")

    def read_reply(ref):
        name = ref["jsonFile"]
        require(Path(name).name == name and name.endswith(".json"), "unsupported CMake reply path")
        return read_json(reply / name)

    index = read_json(indexes[0])["reply"]
    model = read_reply(index["codemodel-v2"])
    cmake_inputs = read_reply(index["cmakeFiles-v1"])
    require(model["paths"] == {"source": str(source), "build": str(build)},
            "CMake reply paths do not match the exact build")
    configs = model["configurations"]
    require(len(configs) == 1 and configs[0]["name"] == "Release", "expected a single Release codemodel")
    refs = configs[0]["targets"]
    ids = {ref["id"]: ref["name"] for ref in refs}
    require(len(ids) == len(refs) == len(set(ids.values())), "ambiguous CMake target IDs")
    leaf_dirs = {path.name for path in (source / "tests").iterdir() if path.is_dir()}
    targets, artifacts = {}, {}
    for ref in refs:
        item = read_reply(ref)
        dependencies = sorted(ids[dep["id"]] for dep in item.get("dependencies", []))
        sources = [clean(entry["path"]).removeprefix("$SOURCE/") for entry in item.get("sources", [])]
        owner = (under_leaf(sources) | under_leaf([clean(item["paths"]["source"])])) & leaf_dirs
        for artifact in item.get("artifacts", []):
            path = (build / artifact["path"]).resolve()
            require(path.is_relative_to(build), f"build artifact outside the recorded build: {ref['name']}")
            key = clean(str(path))
            require(key not in artifacts or artifacts[key] == ref["name"], "ambiguous CMake artifact producer")
            artifacts[key] = ref["name"]
            if placeholders and item["type"] == "EXECUTABLE" and not path.exists():
                # CTest show-only drops absent executable commands. These files
                # exist only in the configure-only tree and are never executed.
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch(mode=0o700, exist_ok=False)
                if temporary_artifacts is not None:
                    temporary_artifacts.append(path)
        facts = {key: item[key] for key in ("type", "artifacts", "sources", "compileGroups", "link", "archive", "install")
                 if key in item}
        targets[ref["name"]] = {"sources": sources, "leaves": sorted(owner), "dependencies": dependencies,
                                 "type": item["type"], "fingerprint": digest(clean(facts) | {"dependencies": dependencies})}
    graph = {name: target["dependencies"] for name, target in targets.items()}
    dependencies = {name: closure([name], graph) for name in graph}
    tests = ctest_rows(build)
    frames = tests["backtraceGraph"]
    rows = {}
    for row in tests["tests"]:
        origin = []
        frame = row.get("backtrace")
        while frame is not None:
            node = frames["nodes"][frame]
            origin.append(clean(frames["files"][node["file"]]))
            parent = node.get("parent")
            require(parent is None or parent < frame, "invalid CTest backtrace")
            frame = parent
        command = clean(row["command"])
        visible = {artifacts[arg] for word in command for arg in (word, word.partition("=")[2]) if arg in artifacts}
        used = {name for target in visible for name in dependencies[target]}
        props = {key["name"]: clean(key["value"]) for key in row.get("properties", [])}
        leaves = under_leaf(origin + command + [str(props.get("WORKING_DIRECTORY", ""))]) & leaf_dirs
        leaves |= {leaf for target in used for leaf in targets[target]["leaves"]}
        rows[row["name"]] = {"leaves": sorted(leaves), "targets": sorted(used),
                               "direct": artifacts.get(command[0]), "command": command, "properties": props,
                               "fingerprint": digest({"command": command, "properties": props, "origin": origin})}
    inputs = sorted({clean(item["path"]).removeprefix("$SOURCE/")
                     for item in cmake_inputs["inputs"] if not item.get("isGenerated")})
    global_files = {}
    observer_inputs = set()
    for relative in ("Release/plain_programs.txt", "tests-not-registered.txt", "cmake_install.cmake"):
        path = build / relative
        if path.is_file():
            contents = clean(path.read_text())
            global_files[relative] = digest(contents)
            if relative == "Release/plain_programs.txt":
                programs = contents.splitlines()
                require(set(programs) <= artifacts.keys() and "shared_races_absent" in rows,
                        "unmapped binary inputs to the global race-symbol observer")
                observer_inputs = {target for name in programs for target in dependencies[artifacts[name]]}
    return {"tests": rows, "targets": targets, "inputs": inputs, "global_files": global_files,
            "observer_inputs": sorted(observer_inputs)}


def compiler_consumers(source, build, changed, targets):
    """Include actual Ninja/GCC dependency-log users of edited source or headers."""
    source, build = source.resolve(), build.resolve()
    text = sp.check_output(["ninja", "-C", str(build), "-t", "deps"], text=True)
    require("#deps " in text and "deps mtime" in text, "missing compiled Ninja dependencies")
    wanted = {source / name for name in changed}
    affected = set()
    objects_seen = 0
    target = None
    valid = False
    for line in text.splitlines():
        if line and not line.startswith(" "):
            match = re.search(r"(?:^|/)CMakeFiles/([^/]+)\.dir/.*: #deps \d+, deps mtime .* \((VALID|STALE)\)$", line)
            target = match[1] if match else None
            valid = bool(match and match[2] == "VALID")
            objects_seen += int(valid)
        elif line.startswith("    ") and (build / line.strip()).resolve() in wanted:
            require(target in targets and valid, "ambiguous or stale compiler dependency for an edited path")
            affected.add(target)
    require(objects_seen, "no valid Ninja object dependencies")
    return affected


def property_names(row, name):
    value = row["properties"].get(name, [])
    if isinstance(value, str):
        return [v for v in value.split(";") if v]
    require(isinstance(value, list) and all(isinstance(v, str) for v in value), f"unsupported CTest {name} property")
    return value


def fixture_closure(rows, names):
    graph = {}
    fixtures = {}
    setup_fixtures = set()
    for name, row in rows.items():
        graph[name] = set(property_names(row, "DEPENDS"))
        for property in ("FIXTURES_SETUP", "FIXTURES_CLEANUP"):
            for fixture in property_names(row, property):
                fixtures.setdefault(fixture, set()).add(name)
                if property == "FIXTURES_SETUP":
                    setup_fixtures.add(fixture)
    pending = list(names)
    effective = set(names)
    while pending:
        test = pending.pop()
        dependencies = graph[test]
        for fixture in property_names(rows[test], "FIXTURES_REQUIRED"):
            require(fixture in setup_fixtures, f"unresolved CTest fixture setup: {fixture} (required by {test})")
            dependencies.update(fixtures[fixture])
        for name in dependencies:
            require(name in rows, f"unresolved CTest dependency: {name}")
            if name not in effective:
                pending.append(name)
                effective.add(name)
    return effective


def graph_plan(paths, earlier, current, compiler_targets=None):
    before, after = earlier["tests"], current["tests"]
    folders, engine = set(paths["folders"]), set(paths["engine"])
    require(before.keys() <= after.keys(), "configured registration removed a CTest name")
    require(earlier["global_files"] == current["global_files"], "global generated, installation or test-observer input changed")
    for path in paths["changes"]:
        if path in current["inputs"] or path in earlier["inputs"]:
            require(path.startswith("tests/") and path.count("/") == 2 and path.endswith("/tests.cmake"),
                    f"shared configure input changed: {path}")
    if paths["headers"] or engine:
        require(compiler_targets is not None, "affected compiled paths need the exact Ninja dependency log")

    impacted = {name for name, row in after.items() if folders.intersection(row["leaves"])}
    for folder in folders:
        require(any(folder in after[name]["leaves"] for name in impacted), f"no configured CTest owner for tests/{folder}")

    before_targets, after_targets = earlier["targets"], current["targets"]
    require(before_targets.keys() <= after_targets.keys(), "configured build target disappeared")
    for name, item in after_targets.items():
        old = before_targets.get(name)
        if old is None or old["fingerprint"] != item["fingerprint"]:
            require(folders.intersection(item["leaves"]) and all(
                not source.startswith("tests/") or under_leaf([source]) <= folders
                for source in item["sources"]), f"build graph changes outside touched fixture folders: {name}")
    for name, row in after.items():
        old = before.get(name)
        if old is None or old["fingerprint"] != row["fingerprint"]:
            require(name in impacted, f"registration outside touched fixture folders changed: {name}")

    compiled = set(compiler_targets or ())
    compiled.update(name for name, target in after_targets.items()
                    if set(target["sources"]).intersection(paths["changes"]))
    if not engine:
        require(not compiled.intersection(current["observer_inputs"]),
                "edited binary is an input to the global shared_races_absent check")
    if engine:
        for path in engine:
            direct = {name for name, target in after_targets.items() if path in target["sources"]}
            require(direct, f"emulator source has no configured producer: {path}")
            compiled.update(direct)
    dependency_only = {name for name, row in after.items() if compiled.intersection(row["targets"])}
    if not engine:
        require(dependency_only <= impacted, "compiled dependency reaches outside the touched fixture registrations")
    impacted.update(dependency_only)
    if engine:
        # Keep script/driver invocations, installed consumers and dynamic
        # build-directory arguments in scope. The static graph does not
        # prove that these invocations are independent at runtime.
        impacted.update(name for name, row in after.items() if
                        row["direct"] is None or "installed" in name.lower() or any(
                            "$BUILD" in arg for arg in row["command"][1:]))
    for name in list(impacted):
        peer = name.removesuffix("_installed") if name.endswith("_installed") else name + "_installed"
        if peer in after:
            impacted.add(peer)

    require(impacted, "no impacted test names were established")
    effective = sorted(fixture_closure(after, impacted))
    require(len(effective) < len(after), "dependency closure covers the entire configured Release roster")
    pattern = "^(" + "|".join(re.escape(name) for name in effective) + ")$"
    require(len(pattern) < LIMIT, "exact impacted CTest filter exceeds the supported command size")
    return {"selected": effective, "direct_names": sorted(impacted), "filter": pattern,
            "full_count": len(after), "full_sha256": hashlib.sha256(
                ("\n".join(sorted(after)) + "\n").encode()).hexdigest(),
            "engine_targets": sorted(compiled) if engine else [],
            "fixture_expansion": sorted(set(effective) - impacted)}


def verify_filtered(build, plan):
    rows = ctest_rows(build, plan["filter"])["tests"]
    require(sorted(row["name"] for row in rows) == plan["selected"],
            "effective CTest rules omit or expand the proven dependency closure")
