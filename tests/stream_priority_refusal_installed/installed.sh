#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(realpath "$1")
config=$2
if [[ -n ${3:-} ]]; then
    work=$(realpath -m "$3")
    mkdir "$work"
else
    work=$(mktemp -d)
    trap 'cmake -E rm -rf "$work"' EXIT
fi
cmake --install "$build" --config "$config" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$work/relocated"
test ! -e "$work/original"
python3 -IB "$here/../../tools/check_core.py" --package "$work/relocated"
cmake -S "$here" -B "$work/consumer" -DCMAKE_BUILD_TYPE="$config" \
    -Dcuda_emulator_ROOT="$work/relocated" > "$work/configure.log"
cmake --build "$work/consumer" > "$work/build.log"
for mode in legacy per-thread; do
    "$work/consumer/replay-$mode" > "$work/replay-$mode.log"
    diff -u "$here/gb10-replay-$mode.txt" "$work/replay-$mode.log"
    status=0
    "$work/consumer/control-$mode" > "$work/control-$mode.log" 2>&1 || status=$?
    if [[ $status != 1 ]]; then
        printf '%s valid-flags substitution returned %s, expected 1\n' "$mode" "$status" >&2
        exit 1
    fi
    diff -u "$here/gb10-control-$mode.txt" "$work/control-$mode.log"
    printf '%s matched GB10 nominal replay and rejected valid-flags substitution\n' "$mode"
done
