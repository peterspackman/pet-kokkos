/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

#include "pair_mlip.h"

#include "atom.h"
#include "error.h"

using namespace LAMMPS_NS;

PairMLIP::PairMLIP(LAMMPS *lmp) : PairPET(lmp) {}

void PairMLIP::settings(int narg, char **arg)
{
  if (narg < 1)
    error->all(FLERR, "Illegal pair_style mlip command: pair_style mlip MODEL [options...]");

  std::string json_path, st_path;
  if (MlipMaceBridge::is_pet_model(lmp, arg[0], json_path, st_path)) {
    mace.active = false;
    PairPET::settings(narg, arg);
    return;
  }

  no_virial_fdotr_compute = 1;
  ghostneigh = 0;
  mace.settings(lmp, json_path, st_path, narg, arg);
  cutoff = mace.cutoff;
}

void PairMLIP::coeff(int narg, char **arg)
{
  if (!mace.active) {
    PairPET::coeff(narg, arg);
    return;
  }
  if (!allocated) allocate();
  mace.coeff(lmp, narg, arg);
  const int n = atom->ntypes;
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) setflag[i][j] = 1;
}

void PairMLIP::init_style()
{
  if (!mace.active) {
    PairPET::init_style();
    return;
  }
  mace.init_style(lmp);
}

double PairMLIP::init_one(int i, int j)
{
  if (!mace.active) return PairPET::init_one(i, j);
  cutghost[i][j] = cutghost[j][i] = cutoff;
  return cutoff;
}

void PairMLIP::compute(int eflag, int vflag)
{
  if (!mace.active) {
    PairPET::compute(eflag, vflag);
    return;
  }
  ev_init(eflag, vflag);
  const bool forces = !energy_only(0);
  mace.compute_host(lmp, eflag_global != 0, eflag_atom != 0, vflag_global != 0, forces, eng_vdwl,
                    eatom, virial);
}
