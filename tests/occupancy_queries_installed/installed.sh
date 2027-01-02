#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG SECTION   Installs the package, builds replay.cpp against it and compares SECTION with the GB10 records.
set -euo pipefail
build=$(realpath "$1")
config=$2
section=$3
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
case "$section" in
  available) pattern='^available -?[0-9]+ -?[0-9]+:' ;;
  flags) pattern='^activeflags ([0-9]+ |null:)' ;;
  refusals) pattern='^(available null function|available outputs|active null function|activeflags null function|active outputs|then )' ;;
  *) echo "unknown section $section" >&2; exit 2 ;;
esac
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include" -I"$include/include" -c "$here/replay.cpp" -o "$work/replay.o"
for symbol in cudaOccupancyAvailableDynamicSMemPerBlock cudaOccupancyMaxActiveBlocksPerMultiprocessor cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags; do
  nm -u "$work/replay.o" | awk -v sym="$symbol" '$NF == sym { found=1 } END { exit !found }'
done
c++ "$work/replay.o" "$archive" -pthread -o "$work/replay"
cat "$here/gb10.txt" "$here/gb10-2300-flags.txt" | grep -E "$pattern" > "$work/expected.txt"
test -s "$work/expected.txt"
"$work/replay" | grep -E "$pattern" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
"$work/replay" --wrong | grep -E "$pattern" > "$work/wrong.txt" || true
if cmp -s "$work/expected.txt" "$work/wrong.txt"; then
  echo "the control with one block more was not detected in $section" >&2
  exit 1
fi
echo "$config $section: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong-size control differs"
