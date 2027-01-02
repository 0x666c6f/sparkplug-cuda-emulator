#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG SECTION   Installs the package, builds replay.cpp against it and compares SECTION with gb10.txt (gate 2395).
set -euo pipefail
build=$(realpath "$1")
config=$2
section=$3
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
pick() {  # the lines of one section, and for names and strings the one column
  case "$section" in
    names) grep '^declared ' | cut -f1,2 ;;
    strings) grep '^declared ' | cut -f1,3 ;;
    undeclared) grep '^undeclared ' ;;
    latest) grep -E '^(two failures|in the other order):' ;;
    kept) grep -E '^(last after text|failure then success|failure then text)' ;;
    *) echo "unknown section $section" >&2; exit 2 ;;
  esac
}
pick < "$here/gb10.txt" > "$work/expected.txt"
test -s "$work/expected.txt"
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include" -I"$include/include" -I"$here" -c "$here/replay.cpp" -o "$work/replay.o"
for symbol in cudaGetErrorName cudaGetErrorString; do
  nm -u "$work/replay.o" | awk -v sym="$symbol" '$NF == sym { found=1 } END { exit !found }'
done
c++ "$work/replay.o" "$archive" -pthread -o "$work/replay"
"$work/replay" | pick > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
"$work/replay" --wrong | pick > "$work/wrong.txt" || true
if cmp -s "$work/expected.txt" "$work/wrong.txt"; then
  echo "the wrong control was not detected in $section" >&2
  exit 1
fi
echo "$config $section: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong control differs"
