#!/bin/bash
# Add unified ML-MLIP package (pair_style mlip, mlip/kk, pet, pet/kk) to a LAMMPS
# source tree, then build LAMMPS with -D PKG_ML-MLIP=ON.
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

mkdir -p "$lammps/src/ML-MLIP"
for f in "$here/ML-PET/"* "$here/ML-MLIP/"*; do
  [ -e "$f" ] || continue
  put "$f" "$lammps/src/ML-MLIP/$(basename "$f")"
done

put "$here/KOKKOS/pair_pet_kokkos.h" "$lammps/src/KOKKOS/pair_pet_kokkos.h"
put "$here/KOKKOS/pair_pet_kokkos.cpp" "$lammps/src/KOKKOS/pair_pet_kokkos.cpp"
put "$here/KOKKOS/pair_mlip_kokkos.h" "$lammps/src/KOKKOS/pair_mlip_kokkos.h"
put "$here/KOKKOS/pair_mlip_kokkos.cpp" "$lammps/src/KOKKOS/pair_mlip_kokkos.cpp"
sed "s|@MLIP_KOKKOS_DIR@|$mlip|" "$here/cmake/ML-MLIP.cmake" > "$lammps/cmake/Modules/Packages/ML-MLIP.cmake"

# Register ML-MLIP right after KOKKOS so mlip-kokkos finds LAMMPS's Kokkos.
cmake="$lammps/cmake/CMakeLists.txt"
if ! grep -q "ML-MLIP" "$cmake"; then
  sed -i -e 's/^\(\s*\)ML-PACE$/&\n\1ML-MLIP/' \
         -e 's/\(foreach(PKG_WITH_INCL CORESHELL .*KOKKOS\) /\1 ML-MLIP /' "$cmake"
fi
grep -q "^\s*ML-MLIP$" "$cmake" && grep -q "KOKKOS ML-MLIP" "$cmake" || { echo "could not register ML-MLIP in $cmake" >&2; exit 1; }
echo "ML-MLIP added to $lammps (mlip-kokkos: $mlip). Configure LAMMPS with -D PKG_ML-MLIP=ON."
