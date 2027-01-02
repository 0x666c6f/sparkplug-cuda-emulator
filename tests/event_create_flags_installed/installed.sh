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
    -DCMAKE_PREFIX_PATH="$work/relocated" > "$work/configure.log"
cmake --build "$work/consumer" > "$work/build.log"
"$work/consumer/replay" | tee "$work/replay.log"
status=0
"$work/consumer/valid_instead" > "$work/control.log" 2>&1 || status=$?
test "$status" -eq 1
diff -u "$here/gb10-nominal.txt" "$work/replay.log"
diff -u "$here/gb10-control.txt" "$work/control.log"
cat "$work/control.log"
