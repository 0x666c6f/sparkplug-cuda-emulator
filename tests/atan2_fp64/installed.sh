#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# installed.sh BUILD CONFIG: check.py on the headers of a package that was installed in one place and moved to another
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake --install "$1" --config "$2" --prefix "$work/first" >/dev/null
mv "$work/first" "$work/moved package"
include_dir=$(sed -n 's/^CMAKE_INSTALL_INCLUDEDIR:PATH=//p' "$1/CMakeCache.txt")
case "$include_dir" in
  ""|/*|..|../*|*/..|*/../*) echo "Expected a relative package include directory" >&2; exit 1 ;;
esac
header="$work/moved package/$include_dir/cuda-emulator/device_math.h"
[[ -f $header && ! -e "$work/first" ]]
printf 'Installed %s headers moved to %s\n' "$2" "$(dirname "$header")"
sha256sum "$header"
cd "$work"
python3 -IB "$here/check.py" "$(dirname "$header")"
