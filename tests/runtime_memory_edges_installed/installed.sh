#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG SECTION   Installs the package, builds program.cu (GPU gates 2516 to 2521) against it as C++ and compares
# SECTION of its output with gb10.txt line for line. program.cu --wrong must then differ in that section.
set -euo pipefail
build=$(realpath "$1")
config=$2
section=$3
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
case "$section" in
  pitch) pattern='^pitch ' ;;
  copy2d) pattern='^copy2d ' ;;
  set2d) pattern='^set2d ' ;;
  set3d) pattern='^set3d ' ;;
  copy3d) pattern='^copy3d ' ;;
  info) pattern='^info ' ;;
  attributes) pattern='^attributes ' ;;
  host) pattern='^(host alloc |malloc host |then free host|free host |free of |end: )' ;;
  *) echo "unknown section $section" >&2; exit 2 ;;
esac
grep -E "$pattern" "$here/gb10.txt" > "$work/expected.txt"
test -s "$work/expected.txt"
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include" -I"$include/include" -x c++ -c "$here/program.cu" -o "$work/program.o"
c++ "$work/program.o" "$archive" -pthread -o "$work/program"
"$work/program" | grep -E "$pattern" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
"$work/program" --wrong | grep -E "$pattern" > "$work/wrong.txt" || true
if cmp -s "$work/expected.txt" "$work/wrong.txt"; then
  echo "the wrong control was not detected in $section" >&2
  exit 1
fi
echo "$config $section: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong control differs"
