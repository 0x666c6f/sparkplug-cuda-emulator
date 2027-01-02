#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# installed.sh BUILD CONFIG PACKAGE_INCLUDE: check.py on the headers of a package that was installed in one place and moved to another
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake --install "$1" --config "$2" --prefix "$work/first" >/dev/null
mv "$work/first" "$work/moved package"
header="$work/moved package/$3/cuda_emu.h"
[[ -f $header ]] || { echo "the package has not one cuda_emu.h: $header"; exit 1; }
cd "$work"
python3 -IB "$here/check.py" "$(dirname "$header")"
