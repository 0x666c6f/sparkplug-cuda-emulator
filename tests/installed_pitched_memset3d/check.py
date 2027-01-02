"""Exercise pitched 3D memset through a relocated installed CMake package."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")


class Failure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Failure(message)


def words(text):
    return shlex.split(text.replace("\\\n", " "))


def main(work):
    require(not work.exists(), "the work directory must not exist yet")
    require(work != ROOT and ROOT not in work.parents,
            "the work directory must be outside the source tree")
    work.mkdir()
    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()

    # Do not inherit package, compiler, or CMake search settings from the caller.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"),
        "LC_ALL": "C",
    }
    record = {
        "status": "running",
        "steps": {},
        "nominal": None,
        "wrong_plane_stride": None,
        "errors": [],
    }

    def save():
        (work / "result.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )

    def run(step, *command):
        argv = [str(part) for part in command]
        done = subprocess.run(
            argv,
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (work / "logs" / f"{step}.log").write_text(
            f"{shlex.join(argv)}\n{done.stdout}exit {done.returncode}\n"
        )
        record["steps"][step] = {
            "command": argv,
            "returncode": done.returncode,
            "output": done.stdout,
        }
        save()
        return done

    def must(step, *command):
        done = run(step, *command)
        require(done.returncode == 0,
                f"{step} returned {done.returncode}\n{done.stdout}")
        return done

    try:
        # Use a disposable source copy so the original prefixes can be removed.
        source = work / "library source"
        build = work / "library build"
        first = work / "original install"
        source.mkdir()
        for name in LIBRARY:
            origin = ROOT / name
            if origin.is_dir():
                shutil.copytree(origin, source / name)
            else:
                shutil.copy2(origin, source / name)

        must(
            "library-configure",
            "cmake", "-G", "Unix Makefiles",
            "-S", source, "-B", build,
            "-DBUILD_TESTING=OFF",
            f"-DCMAKE_INSTALL_PREFIX={first}",
        )
        must("library-build", "cmake", "--build", build, "--parallel", "2")
        must("library-install", "cmake", "--install", build)

        # Moving the prefix and deleting its origins makes accidental reuse visible.
        moved_parent = work / "relocated install"
        moved_parent.mkdir()
        moved = moved_parent / "with spaces"
        first.rename(moved)
        shutil.rmtree(source)
        shutil.rmtree(build)
        require(not source.exists() and not build.exists() and not first.exists(),
                "an original source, build or install prefix still exists")

        configs = list(moved.rglob("cuda_emulator-config.cmake"))
        target_files = list(moved.rglob("cuda_emulator-targets.cmake"))
        require(len(configs) == 1 and len(target_files) == 1,
                "the moved install does not contain one package and target export")
        for script in moved.rglob("*.cmake"):
            text = script.read_text()
            for old in (ROOT, source, build, first):
                require(str(old) not in text,
                        f"{script.name} names an original prefix: {old}")
        record["relocated_prefix"] = str(moved)
        save()
        print("positive: install moved; original source, build and prefix are absent")

        consumer = work / "consumer source"
        shutil.copytree(HERE / "consumer", consumer)
        used = work / "consumer build"
        must(
            "consumer-configure",
            "cmake", "-G", "Unix Makefiles",
            "-S", consumer, "-B", used,
            f"-DCMAKE_PREFIX_PATH={moved}",
        )
        must("consumer-build", "cmake", "--build", used, "--parallel", "2")

        # Check actual records, rather than inferring use from a successful build.
        link = (used / "CMakeFiles" / "consumer.dir" / "link.txt").read_text()
        dependencies = (
            used / "CMakeFiles" / "consumer.dir" / "main.cpp.o.d"
        ).read_text()
        require(any(str(moved) in word for word in words(link)),
                "the link record does not name the moved install")
        require(any(str(moved) in word for word in words(dependencies)),
                "the dependency record does not name the moved install")
        for old in (ROOT, source, build, first):
            require(str(old) not in link and str(old) not in dependencies,
                    f"consumer records name an original prefix: {old}")
        record["link_record"] = link
        record["dependency_record"] = dependencies
        save()
        print("positive: external consumer configured and linked from the moved install")

        nominal = run("nominal-run", used / "consumer")
        record["nominal"] = {
            "returncode": nominal.returncode,
            "output": nominal.stdout,
        }
        save()
        require(nominal.returncode == 0,
                f"nominal consumer returned {nominal.returncode}\n{nominal.stdout}")
        require("pitched 3D memset: PASS" in nominal.stdout and
                "zero extents: cudaSuccess; allocation unchanged" in nominal.stdout,
                f"nominal consumer did not complete both checks\n{nominal.stdout}")
        print("nominal: touched bytes and all guards matched; zero extents changed nothing")

        wrong = run("wrong-plane-stride-run", used / "consumer", "--wrong-plane-stride")
        record["wrong_plane_stride"] = {
            "returncode": wrong.returncode,
            "output": wrong.stdout,
        }
        save()
        require(wrong.returncode != 0,
                f"wrong-plane-stride control unexpectedly succeeded\n{wrong.stdout}")
        require("wrong-plane-stride mismatch" in wrong.stdout,
                f"wrong-plane-stride control failed without a byte mismatch\n{wrong.stdout}")
        print("negative: deliberate wrong plane stride produced the required byte mismatch")

        record["status"] = "passed"
        save()
        print("installed_pitched_memset3d: PASS")
        return 0
    except Failure as error:
        record["status"] = "failed"
        record["errors"].append(str(error))
        save()
        print(f"installed_pitched_memset3d: FAIL: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # Keep a machine-readable record of harness errors too.
        record["status"] = "error"
        record["errors"].append(f"{type(error).__name__}: {error}")
        record["traceback"] = traceback.format_exc()
        save()
        print(f"installed_pitched_memset3d: ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "usage: python3 -B tests/installed_pitched_memset3d/check.py NEW_DIRECTORY"
        )
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
