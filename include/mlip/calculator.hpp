#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "mlip/config.hpp"
#include "mlip/engine.hpp"
#include "mlip/kokkos.hpp"

#if defined(MLIP_HAVE_PET)
namespace pet {
class Calculator;
}
#endif

#if defined(MLIP_HAVE_MACE)
namespace mace_polar {
class Calculator;
}
#endif

namespace mlip {

// GEMM precision/kernel mode (architecture/backend falls back cleanly to Native where unsupported).
enum class GemmMode {
  Native,
  TF32,
  BF16,
  FP16,
  TF32x3,
  FP8,
  Ozaki,
};

enum class AttentionMode {
  Native,
  TF32,
  TF32x3,
  FP16,
};

struct Options {
  // Architecture to load; Auto inspects the model JSON.
  Architecture architecture = Architecture::Auto;

  // Optional GEMM precision override (unset keeps backend/env default).
  std::optional<GemmMode> gemm;

  // Optional attention precision override (PET only; unset keeps backend/env default).
  std::optional<AttentionMode> attention;

  // Enable Verlet-skin neighbor caching across repeated calls (unset uses each backend's safe default:
  // true for MACE/PolarMACE, false for PET). Set true for stepping loops (MD, relaxation).
  std::optional<bool> cache_neighbors;

  // Verlet skin thickness in Angstrom (MACE/PolarMACE; <= 0 disables skin caching).
  double neighbor_skin = 0.5;

  // Optional Grimme DFT-D3 dispersion correction added to energy, forces, virial, and stress.
  std::optional<D3Options> d3;

  // PET-specific options (ignored for MACE/PolarMACE):
  bool device_neighbors = true;
  bool graphs = true;
  bool non_conservative = false;
  bool smooth_cutoff = false;
  int device_share = 1;
  bool md_fixed_shapes = false;
};

// Optional prebuilt device CSR neighbor list (e.g. from LAMMPS pair_style_kokkos).
// Currently consumed zero-copy by MACE / PolarMACE backends.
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

// Device-resident batched geometry for stepping loops (klasp::device_relax, MD, LAMMPS).
// Update pos [Ntot, 3] and scell [B, 9] in place on device between compute_device() calls.
struct DeviceGeom {
  RView2D pos;        // [Ntot, 3] Cartesian, Angstrom
  IView1D sid;        // [Ntot] owning structure index
  IView1D spec;       // [Ntot] model-specific species index
  IView1D soff;       // [B] atom offset per structure
  IView1D scnt;       // [B] atom count per structure
  IView1D sper;       // [B] periodic axis bitmask (bit d for lattice vector d; 0 = molecule)
  RView2D scell;      // [B, 9] lattice vectors as rows, Angstrom
  RView1D charge;     // [B] total charge (MACE-POLAR)
  RView1D spin;       // [B] spin multiplicity 2S + 1 (MACE-POLAR)
  RView2D ext_field;  // [B, 3] external electric field, V/A (MACE-POLAR)
  IView1D int_charge; // [B] integer charge (PET)
  IView1D int_spin;   // [B] integer spin multiplicity (PET)
  IView1D staged;     // [B] staged structure index per slot (PET shrinking-batch cache)
  EdgeListView edges; // optional prebuilt neighbor list (when edges.provided == true)
  int Ntot = 0;
  int B = 0;
  bool is_staged = false;
};

// Device-resident evaluation outputs (views owned by Calculator's Workspace, valid until next call).
// Sign conventions are uniform across PET, MACE, and PolarMACE:
//   forces    = -dE/dr
//   dEdstrain = +V * stress = +dE/d(strain), symmetric Voigt [xx, yy, zz, xy, xz, yz]
//   virial    = -V * stress = -dEdstrain,    symmetric Voigt [xx, yy, zz, xy, xz, yz]
struct DeviceResults {
  RView1D energy;           // [B] total energy (eV)
  RView1D per_atom_energy;  // [Ntot] per-atom energy (eV)
  RView2D forces;           // [Ntot, 3] F = -dE/dr (eV/A)
  RView2D dEdstrain;        // [B, 6] +V * stress, Voigt [xx, yy, zz, xy, xz, yz] (eV)
  RView2D virial;           // [B, 6] -V * stress, Voigt [xx, yy, zz, xy, xz, yz] (eV)
  RView1D charges;          // [Ntot] atomic charges (PolarMACE; empty otherwise)
  RView2D dipole;           // [B, 3] total dipole (PolarMACE; empty otherwise)
};

// Host evaluation results for a batch of B structures (Ntot atoms total).
// Units: Angstrom, eV, eV/A, eV/A^3.
struct Results {
  std::vector<double> energy;                // [B] total energy (eV)
  std::vector<double> per_atom_energy;       // [Ntot] per-atom energy (eV)
  std::vector<double> interaction_energy;    // [B] short-range energy (eV; equals energy for PET/MACE)
  std::vector<double> electrostatic_energy;  // [B] Coulomb GTO energy (eV; 0 for PET/MACE)
  std::vector<double> electron_energy;       // [B] local electron energy (eV; 0 for PET/MACE)
  std::vector<double> forces;                // [Ntot * 3] F = -dE/dr (eV/A)
  std::vector<double> dEdstrain;             // [B * 6] +V * stress, Voigt [xx, yy, zz, xy, xz, yz] (eV)
  std::vector<double> virial;                // [B * 6] -V * stress, Voigt [xx, yy, zz, xy, xz, yz] (eV)
  std::vector<double> stress_ase_voigt;      // [B * 6] dEdstrain / V, ASE Voigt [xx, yy, zz, yz, xz, xy] (eV/A^3)
  std::vector<double> charges;               // [Ntot] atomic charges (PolarMACE)
  std::vector<double> spins;                 // [Ntot] atomic spins (PolarMACE)
  std::vector<double> dipole;                // [B * 3] total dipole (PolarMACE)
  std::vector<int> n_atoms;                  // [B]
  // Engine compute_step() optional outputs (in dEdstrain sign, +V*stress):
  // PET populates edge_gradient [E*3] (and atom_virial [N*6] for D3 when enabled);
  // MACE populates atom_virial [N*6] directly (including D3 when enabled).
  std::vector<double> edge_gradient;         // [n_edges * 3] eV/A
  std::vector<double> atom_virial;           // [Ntot * 6] eV, Voigt [xx, yy, zz, xy, xz, yz]
};

// Unified high-level calculator auto-dispatching to PET, MACE, or MACE-POLAR.
// Kokkos must be initialized before constructing a Calculator and remain initialized while it lives.
class Calculator {
 public:
  // Construct from explicit checkpoint paths (.json and .safetensors).
  Calculator(const std::string& json_path, const std::string& safetensors_path, Options opts = {});
  // Construct from a model prefix (<prefix>.json + <prefix>.safetensors) or named PET model spec.
  explicit Calculator(const std::string& model_spec, Options opts = {});
  ~Calculator();
  Calculator(Calculator&&) noexcept;
  Calculator& operator=(Calculator&&) noexcept;
  Calculator(const Calculator&) = delete;
  Calculator& operator=(const Calculator&) = delete;

  Results compute(const System& system, bool compute_forces = true) const;
  Results compute(const std::vector<System>& systems, bool compute_forces = true) const;

  // Stage a batch of structures on device for zero-host-copy stepping loops.
  DeviceGeom stage(const std::vector<System>& systems) const;
  // Evaluate staged device geometry; results stay on device.
  DeviceResults compute_device(const DeviceGeom& geom, bool compute_forces = true) const;

  // ---- MD engine stepping interface (LAMMPS MLIP-KK, etc.) ----
  // Register an engine neighbor list (host CSR or device 2D strided) at rebuild.
  void set_neighbors(const EngineEdgeListView& list);
  void set_neighbors(const DeviceEdgeListView& list);
  // Step positions on host using the last registered neighbor list.
  Results compute_step(const double* positions, const double* cell = nullptr,
                       bool compute_forces = true, bool atom_virial = false) const;
  // Step positions on device using the last registered neighbor list; accumulates
  // into arrays.forces/per_atom_energy/per_atom_virial and returns scalar totals.
  Totals compute_step(const DeviceArrays& arrays, const double* cell = nullptr) const;

  // Required ghost shell depth past owned atoms for multi-rank domain decomposition:
  //   ghost_cutoff()          : deep-ghost mode (no edge exchange between ranks)
  //   exchange_ghost_cutoff() : 1-cutoff exchange mode (when supports_exchange() is true)
  double ghost_cutoff() const;
  double exchange_ghost_cutoff() const;
  int max_node_comm_width() const;
  void set_md_fixed_shapes(bool fixed);
  bool supports_exchange() const;
  bool supports_ghosts() const;
  bool has_d3() const;
  // Optional diagnostic line when memory recompute tier changes (PET); empty otherwise.
  std::string memory_plan_summary(int& last_tier) const;

  Architecture architecture() const;
  double cutoff() const;
  std::vector<int> atomic_types() const;
  bool supports(int atomic_number) const;

  std::size_t workspace_bytes() const;
  std::vector<std::pair<std::string, std::size_t>> workspace_breakdown() const;
  void release_workspace() const;

#if defined(MLIP_HAVE_PET)
  // Direct access to the underlying pet::Calculator (nullptr if this Calculator is not PET).
  pet::Calculator* as_pet() const;
#endif

#if defined(MLIP_HAVE_MACE)
  // Direct access to the underlying mace_polar::Calculator (nullptr if this Calculator is not MACE/PolarMACE).
  mace_polar::Calculator* as_mace() const;
#endif

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mlip
