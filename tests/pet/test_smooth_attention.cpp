#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <vector>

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
    const bool adaptive = calc.hypers().num_neighbors_adaptive > 0;
    double boundary = cutoff;

    if (adaptive) {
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

    DYNAMIC_SECTION(model) {
      INFO("boundary " << boundary << " A, just inside " << inside
                       << ", just outside " << just_outside << ", far away " << outside);
      CHECK(just_outside == outside);
      CHECK(std::fabs(inside - outside) < 1e-4);

      // The last carbon is at x = -d, so its x force is dE/dd.
      const double d = adaptive ? 2.6 : 3.5;
      const pet::System s = cluster_with_far_atom(d);
      const double h = 0.005;
      const double fd = (energy(calc, d + h) - energy(calc, d - h)) / (2 * h);
      CHECK(std::fabs(calc.compute(s, true).forces[3 * (s.n_atoms - 1)] - fd) < 1e-2);

      // Python's method="auto" uses this message to fall back to finite differences.
      const std::vector<double> displacements(3 * s.n_atoms, 1.0);
      REQUIRE_THROWS_WITH(calc.response(s, 1, displacements, {}),
                          Catch::Matchers::ContainsSubstring("Hessian-vector product") &&
                              Catch::Matchers::ContainsSubstring("smooth attention"));
    }
  }
}
