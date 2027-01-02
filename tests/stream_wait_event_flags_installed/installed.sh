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
    "$work/consumer/$mode" > "$work/$mode.log"
    diff -u "$here/gb10-$mode.txt" "$work/$mode.log"
    status=0
    "$work/consumer/control-$mode" > "$work/control-$mode.log" 2>&1 || status=$?
    test "$status" -eq 1
    diff -u <(printf '%s\n' 'wait flags 99 must return invalid value') "$work/control-$mode.log"
    printf '%s matched GB10 wait statuses, passed handle reuse and caught the default-flags substitution\n' "$mode"
done
