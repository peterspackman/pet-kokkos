#!/bin/bash
# Add the unified MLIP-KK package (pair_style mlip, mlip/kk, pet, pet/kk) to a
# LAMMPS source tree, then build LAMMPS with -D PKG_MLIP-KK=ON.
#
#   patch_lammps.sh /path/to/lammps          copy the sources in
#   patch_lammps.sh /path/to/lammps --link   symlink them, for working on them
#
# Running it again updates the tree.
set -euo pipefail
lammps=$(cd "${1:?usage: patch_lammps.sh /path/to/lammps [--link]}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
mlip=$(dirname "$here")
[ -f "$lammps/cmake/CMakeLists.txt" ] && [ -d "$lammps/src/KOKKOS" ] || { echo "not a LAMMPS source tree: $lammps" >&2; exit 1; }

link=0; [ "${2:-}" = "--link" ] && link=1
put() {  # put SRC DST: copy, or symlink with --link
  rm -rf "$2"
  if [ $link = 1 ]; then ln -s "$1" "$2"; else cp -r "$1" "$2"; fi
}

mkdir -p "$lammps/src/MLIP-KK"
for f in "$here/MLIP-KK/"*; do
  [ -e "$f" ] || continue
  put "$f" "$lammps/src/MLIP-KK/$(basename "$f")"
done

put "$here/KOKKOS/pair_mlip_kokkos.h" "$lammps/src/KOKKOS/pair_mlip_kokkos.h"
put "$here/KOKKOS/pair_mlip_kokkos.cpp" "$lammps/src/KOKKOS/pair_mlip_kokkos.cpp"
sed "s|@MLIP_KK_DIR@|$mlip|" "$here/cmake/MLIP-KK.cmake" > "$lammps/cmake/Modules/Packages/MLIP-KK.cmake"

# Register MLIP-KK right after KOKKOS so mlip-kk finds LAMMPS's Kokkos.
cmake="$lammps/cmake/CMakeLists.txt"
if ! grep -q "^\s*MLIP-KK$" "$cmake"; then
  sed -i 's/^\(\s*\)ML-PACE$/&\n\1MLIP-KK/' "$cmake"
fi
if ! grep -q "KOKKOS MLIP-KK" "$cmake"; then
  sed -i 's/\(foreach(PKG_WITH_INCL .*KOKKOS\) /\1 MLIP-KK /' "$cmake"
fi
grep -q "^\s*MLIP-KK$" "$cmake" && grep -q "KOKKOS MLIP-KK" "$cmake" || { echo "could not register MLIP-KK in $cmake" >&2; exit 1; }
echo "MLIP-KK added to $lammps (mlip-kk: $mlip). Configure LAMMPS with -D PKG_MLIP-KK=ON."
