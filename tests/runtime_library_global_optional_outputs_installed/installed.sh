#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
build=$1
config=$2
libdir=$3
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
archive="$prefix/$libdir/libcuda_emulator_sim.a"
test -f "$archive"

for mode in legacy per-thread; do
    options=()
    if [[ "$mode" == per-thread ]]; then
        options=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM)
    fi
    c++ -std=c++17 -Wall -Wextra -Werror "${options[@]}" \
        -I"$prefix/include/cuda-emulator/include" "$here/probe.cpp" \
        "$archive" -pthread -o "$work/probe"
    "$work/probe" > "$work/observed.txt"
    diff -u "$here/gb10.txt" "$work/observed.txt"
    # Each control corrupts one aspect of a refused lookup.
    sed '/^missing-address-only /s/guards=1/guards=0/' "$here/gb10.txt" > "$work/wrong-guard.txt"
    sed '/^missing-size-only /s/size_preserved=1/size_preserved=0/' "$here/gb10.txt" > "$work/wrong-size.txt"
    if cmp -s "$work/wrong-guard.txt" "$work/observed.txt" ||
       cmp -s "$work/wrong-size.txt" "$work/observed.txt"; then
        echo "the comparison accepted a changed guard or size" >&2
        exit 1
    fi
    printf '%s %s matches GB10\n' "$config" "$mode"
    cat "$work/observed.txt"
done
