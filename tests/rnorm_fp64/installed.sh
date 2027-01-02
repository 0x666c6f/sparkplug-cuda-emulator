#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cmake --install "$1" --config "$2" --prefix "$work/first" >/dev/null
mv "$work/first" "$work/moved package"
header_dir="$work/moved package/$3"
[[ -f "$header_dir/device_math.h" && ! -e "$work/first" ]]
printf 'Installed headers moved to %s; configuration %s\n' "$header_dir" "$2"
cd "$work"
CUDA_EMU_RNORM_BUILD="$2" python3 -IB "$here/check.py" "$header_dir"
