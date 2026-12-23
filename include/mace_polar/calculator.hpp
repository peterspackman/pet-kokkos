#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "mace_polar/config.hpp"
#include "mace_polar/gemm.hpp"
#include "mace_polar/kokkos.hpp"
#include "mace_polar/model.hpp"

namespace mlip {
class Exchange;
class PolarComm;
}

namespace mace_polar {

struct Options {
  // GEMM execution mode: Native (exact FP32/FP64) or TF32 (CUDA Tensor Cores, ~0.1 meV/atom).
  // Unset respects MACE_POLAR_TF32=1, else Native.
  std::optional<GemmMode> gemm;
  // Enable Verlet-skin candidate neighbor caching across calls (disable for unrelated batches).
  bool cache_neighbors = true;
  // Verlet skin thickness in Angstrom (<= 0 disables skin caching; default 0.5).
  double neighbor_skin = 0.5;
};

// External prebuilt neighbor list view on device (e.g. from LAMMPS pair_style_kokkos).
// Edges must be sorted by sender (edge_src) with CSR offsets src_offsets [Ntot + 1].
// If dst_offsets / dst_edges are empty, Calculator constructs the receiver CSR automatically.
struct EdgeListView {
  IView1D edge_src;     // [E] sender atom index in [0, Ntot)
  IView1D edge_dst;     // [E] receiver atom index in [0, Ntot)
  RView2D edge_vec;     // [E, 3] displacement r_dst - r_src (+ periodic shift), Angstrom
  RView1D edge_dist;    // [E] edge length |edge_vec|, Angstrom
  IView1D src_offsets;  // [Ntot + 1] sender CSR offsets
  IView1D dst_offsets;  // [Ntot + 1] optional receiver CSR offsets
  IView1D dst_edges;    // [E] optional receiver CSR edge indices
  int n_edges = 0;
  bool provided = false;
};

// Device-resident batched geometry for stepping loops (e.g. klasp::device_relax, MD, LAMMPS).
// Update pos [Ntot, 3] and scell [B, 9] in place on device between compute_device() calls.
// Views returned by stage() are standalone owned Kokkos views (do not alias Calculator::ws).
struct DeviceGeom {
  RView2D pos;        // [Ntot, 3] Cartesian, Angstrom
  IView1D sid;        // [Ntot] owning structure index
  IView1D spec;       // [Ntot] species index into model.atomic_numbers
  IView1D soff;       // [B] atom offset per structure
  IView1D scnt;       // [B] atom count per structure
  IView1D sper;       // [B] periodic axis bitmask (bit d for lattice vector d; 0 = molecule)
  RView2D scell;      // [B, 9] lattice vectors as rows, Angstrom
  RView1D charge;     // [B] total charge
  RView1D spin;       // [B] spin multiplicity 2S + 1
  RView2D ext_field;  // [B, 3] external electric field, V/A
  EdgeListView edges; // optional prebuilt neighbor list (when edges.provided == true)
  int Ntot = 0;
  int B = 0;
  int n_local = -1;               // -1: all atoms owned; >= 0: owned count (B == 1)
  bool compute_atom_virial = false;  // populate DeviceResults::atom_virial [Ntot, 6]
  bool force_virial = false;         // compute dEdstrain even if sper == 0 (MD ghosts mode)
  mlip::PolarComm* polar_comm = nullptr;  // optional MPI collective hook (distributed PolarMACE)
  mlip::Exchange* node_exchange = nullptr;  // optional 1-cutoff node halo exchange (MACE / PolarMACE)
  bool staged = false;
};

// Device-resident evaluation outputs (views owned by Calculator's Workspace, valid until next call).
struct DeviceResults {
  RView1D energy;           // [B] total energy (eV)
  RView1D per_atom_energy;  // [Ntot] per-atom short-range energy (eV; exact for non-polar models)
  RView2D forces;           // [Ntot, 3] F = -dE/dr (eV/A)
  RView2D dEdstrain;        // [B, 6] dE/d(strain), Voigt [xx, yy, zz, xy, xz, yz] (eV)
  RView2D virial;           // [B, 6] W = -dE/d(strain), Voigt [xx, yy, zz, xy, xz, yz] (eV)
  RView2D atom_virial;      // [Ntot, 6] per-atom dE/d(strain) share (+0.5 sym(v (x) g)), when requested
  RView1D charges;          // [Ntot] total atomic charge
  RView2D dipole;           // [B, 3] total dipole (e*A)
};

// Evaluation results on host for a batch of B structures (Ntot atoms total).
// Units: Angstrom, eV, eV/A, eV/A^3 (matching PyTorch PolarMACE / ASE).
struct Results {
  std::vector<double> energy;                // [B] total energy (eV)
  std::vector<double> per_atom_energy;       // [Ntot] per-atom energy (eV; non-polar models)
  std::vector<double> interaction_energy;    // [B] short-range interaction energy (eV)
  std::vector<double> electrostatic_energy;  // [B] Coulomb GTO energy (eV)
  std::vector<double> electron_energy;       // [B] local electron energy (eV)
  std::vector<double> forces;                // [Ntot * 3] F = -dE/dr (eV/A)
  // dE/d(strain) in symmetric Voigt order [xx, yy, zz, xy, xz, yz] (= V * stress; 0 for open)
  std::vector<double> dEdstrain;             // [B * 6] eV
  // Virial W = -dE/d(strain) in Voigt order [xx, yy, zz, xy, xz, yz]
  std::vector<double> virial;                // [B * 6] eV
  // Stress = dE/d(strain) / V in ASE Voigt order [xx, yy, zz, yz, xz, xy] (0 for open)
  std::vector<double> stress_ase_voigt;      // [B * 6] eV/A^3
  std::vector<double> charges;               // [Ntot] total atomic charge
  std::vector<double> spins;                 // [Ntot] total atomic spin
  std::vector<double> dipole;                // [B * 3] total dipole (e*A)
  std::vector<double> density_coefficients;  // [Ntot * 4] [q, p_y, p_z, p_x]
  std::vector<double> fukui_functions;       // [Ntot * 2] final normalized Fukui weights
  std::vector<int> n_atoms;                  // [B]
};

class Calculator {
 public:
  Calculator(const std::string& json_path, const std::string& safetensors_path, Options opts = {});
  ~Calculator();
  Calculator(Calculator&&) noexcept;
  Calculator& operator=(Calculator&&) noexcept;
  Calculator(const Calculator&) = delete;
  Calculator& operator=(const Calculator&) = delete;

  Results compute(const System& system, bool compute_forces = true) const;
  Results compute(const std::vector<System>& systems, bool compute_forces = true) const;

  // Stage a batch of structures on device for zero-host-copy stepping loops.
  DeviceGeom stage(const std::vector<System>& systems) const;
  // Evaluate staged device geometry; forces/virial/energy remain on device (zero D2H copy on hit).
  DeviceResults compute_device(const DeviceGeom& geom, bool compute_forces = true) const;

  // Query or release internal grow-only Workspace & caches (e.g. after evaluating a huge structure).
  std::size_t workspace_bytes() const;
  std::vector<std::pair<std::string, std::size_t>> workspace_breakdown() const;
  void release_workspace() const;

  const Model& model() const;
  double cutoff() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mace_polar
