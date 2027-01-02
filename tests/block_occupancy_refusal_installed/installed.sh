#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(realpath "$1")
config=$2
sdk=$3
if [[ -n ${4:-} ]]; then
  work=$(realpath -m "$4")
  mkdir "$work"
else
  work=$(mktemp -d)
  trap 'cmake -E rm -rf "$work"' EXIT
fi
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
test ! -e "$work/original"
python3 -IB "$here/../../tools/check_core.py" --package "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"

awk '$2==49152 && ($3==0 || $3==1) && $4==0 && ($1=="B" || ($1=="F" && $5<=1)) && !seen[$1,$3,$5]++' \
  "$here/../block_occupancy/gb10.txt" > "$work/expected.txt"
test "$(wc -l < "$work/expected.txt")" -eq 6
objects=(consumer)
if [[ -n "$sdk" ]]; then
  c++ -std=c++17 -DCHECK_CUDA_13_5 -I"$sdk/include" -c "$here/replay.cpp" -o "$work/sdk.o"
  objects+=(sdk)
fi
c++ -std=c++17 -I"$include" -I"$include/include" -c "$here/replay.cpp" -o "$work/consumer.o"
for object in "${objects[@]}"; do
  for symbol in cudaOccupancyMaxActiveBlocksPerMultiprocessor cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags; do
    nm -u "$work/$object.o" | awk -v sym="$symbol" '$NF == sym { found=1 } END { exit !found }'
  done
done
c++ "$work/consumer.o" "$archive" -pthread -o "$work/consumer"
"$work/consumer" > "$work/observed.txt"
"$work/consumer" --alternate > "$work/alternate.txt"
"$work/consumer" --clobber > "$work/fault.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
diff -u "$here/gb10-alternate.txt" "$work/alternate.txt"
awk '$6 == 1 { $7 = 0 } { print }' "$work/expected.txt" > "$work/expected-fault.txt"
if cmp -s "$work/expected.txt" "$work/fault.txt"; then
  echo "Output-clobber control escaped detection" >&2
  exit 1
fi
diff -u "$work/expected-fault.txt" "$work/fault.txt"
echo "$config: twelve GB10 rows matched, including six preserved refusal outputs"

awk '$2==49152 && $3==32 && $4>=49151 && $4<=49153 && ($1=="B" || ($1=="F" && $5<=1)) && !seen[$1,$4,$5]++' \
  "$here/../block_occupancy/gb10.txt" > "$work/expected-limit.txt"
test "$(wc -l < "$work/expected-limit.txt")" -eq 9
"$work/consumer" --default-limit > "$work/observed-limit.txt"
diff -u "$work/expected-limit.txt" "$work/observed-limit.txt"
"$work/consumer" --wrong-limit > "$work/wrong-limit.txt"
if cmp -s "$work/expected-limit.txt" "$work/wrong-limit.txt"; then
  echo "Wrong default shared-memory limit escaped detection" >&2
  exit 1
fi
# Accepting 49153 bytes as if they were 49152 changes exactly the three upper rows.
awk '$4 == 49153 { $7 = 2 } { print }' "$work/expected-limit.txt" > "$work/expected-wrong-limit.txt"
diff -u "$work/expected-wrong-limit.txt" "$work/wrong-limit.txt"
echo "$config: nine GB10 default-limit rows matched; the wrong-limit control changed the three upper rows"
