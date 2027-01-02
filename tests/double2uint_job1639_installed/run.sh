#!/usr/bin/env bash
set -euo pipefail
fixture=$(cd "$(dirname "$0")" && pwd)
build=$(cd "${1:?pass an emulator package build directory}" && pwd)
mode=${2:?pass Debug or Release}
mkdir "${3:?pass a fresh replay output directory}"
out=$(cd "$3" && pwd)
(
  cd "$fixture"
  sha256sum -c SHA256SUMS
)
cmake --install "$build" --config "$mode" --prefix "$out/staged-package"
prefix="$out/relocated package"
mv "$out/staged-package" "$prefix"
env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
  cmake -S "$fixture" -B "$out/build" -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
  -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$out/build"
escaped_prefix=${prefix// /\\ }
obj="$out/build/CMakeFiles/double2uint_nonfinite_replay.dir"
grep -Fq -- "$escaped_prefix/include/cuda-emulator/rounding.h" "$obj/replay.cpp.o.d"
grep -Fq -- "$prefix/lib/libcuda_emulator_sim.a" "$obj/link.txt"
cmake --install "$out/build" --prefix "$out/staged-consumer"
mv "$out/staged-consumer" "$out/relocated consumer"
cd "$out/relocated consumer"
bin/double2uint_nonfinite_replay "$fixture/words.tsv"
if bin/double2uint_nonfinite_replay "$fixture/words.tsv" --signed-conversion > "$out/control.log"; then
  echo 'signed-conversion control escaped detection' >&2
  exit 1
else
  [[ $? == 1 ]]
fi
grep -Fx 'differences rd 2/7, ru 2/7, rn 2/7, rz 2/7' "$out/control.log"

if bin/double2uint_nonfinite_replay "$fixture/words.tsv" --zero-nan > "$out/zero-nan.log"; then
  echo 'NaN-to-zero control escaped detection' >&2
  exit 1
else
  [[ $? == 1 ]]
fi
grep -Fx 'differences rd 4/7, ru 4/7, rn 4/7, rz 4/7' "$out/zero-nan.log"
