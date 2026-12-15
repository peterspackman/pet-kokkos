// As in metatrain's test_energy_is_continuous_when_an_atom_enters_the_cutoff,
// move one carbon across the cutoff of a compact cluster.
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "pet/calculator.hpp"
#include "test_support.hpp"

using namespace pet_test;

namespace {

// Only atom 0 is within reach of the last carbon as it crosses the cutoff.
pet::System cluster_with_far_atom(double distance) {
  pet::System s;
  s.positions = {0.0, 0.0, 0.0, 1.4, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.3, 1.2, 1.3, 0.2, -distance, 0.0, 0.0};
  s.n_atoms = 6;
  s.atomic_numbers.assign(6, 6);
  return s;
}

double energy(const pet::Calculator& calc, double distance) {
  return calc.compute(cluster_with_far_atom(distance), false).energy[0];
}

}  // namespace

TEST_CASE("smooth attention keeps the energy continuous as an atom enters the cutoff", "[smooth]") {
  for (const auto& model : smooth_models()) {
    pet::Calculator* calcp = shared_calculator(model);
    if (!calcp) {
      WARN("model '" << model << "' is not installed; skipping (tools/make_random_pet.py makes it)");
      continue;
    }
    const pet::Calculator& calc = *calcp;
    REQUIRE(calc.hypers().smooth_attention_cutoff);

    const double outside = energy(calc, 50.0);
    const double cutoff = calc.hypers().cutoff;
    double boundary = cutoff;

    // For an adaptive cutoff, locate the pair cutoff by bisection.
    if (calc.hypers().num_neighbors_adaptive > 0) {
      double lower = 1.5, upper = cutoff + 0.5;
      for (int i = 0; i < 40; ++i) {
        const double middle = 0.5 * (lower + upper);
        if (energy(calc, middle) == outside)
          upper = middle;
        else
          lower = middle;
      }
      boundary = upper;
    }

    const double inside = energy(calc, boundary - 1e-3);
    const double just_outside = energy(calc, boundary + 1e-3);
    const double well_inside = energy(calc, boundary - 0.5 * calc.hypers().cutoff_width);

    DYNAMIC_SECTION(model) {
      INFO("boundary " << boundary << " A, E well inside " << well_inside << ", just inside " << inside
                       << ", just outside " << just_outside << ", far away " << outside);
      CHECK(std::fabs(well_inside - outside) > 1e-3);
      CHECK(just_outside == outside);
      CHECK(std::fabs(inside - outside) < 1e-4);
    }
  }
}
