#pragma once

#include <Kokkos_Core.hpp>
#include <cmath>

namespace mace_polar {

// Exact real spherical harmonics (e3nn component normalization, l = 0..3)
// evaluated on v_perm = (v_y, v_z, v_x) / |v|, matching PolarMACE's
// `self.spherical_harmonics(_permute_to_e3nn_convention(vectors))`.
//
// Also supports computing the exact Cartesian VJP:
// given grad_Y[0..15] (dE/dY_lm), accumulates dE/d(vx, vy, vz).
template <typename T>
KOKKOS_INLINE_FUNCTION void eval_sh_l3(T vx, T vy, T vz, T inv_r, T Y[16]) {
  // Unit vector in e3nn order: (a, b, c) = (vy, vz, vx) / r
  const T a = vy * inv_r;
  const T b = vz * inv_r;
  const T c = vx * inv_r;

  constexpr T s3 = static_cast<T>(1.73205080756887729353);
  constexpr T s5 = static_cast<T>(2.23606797749978969641);
  constexpr T s7 = static_cast<T>(2.64575131106459059050);
  constexpr T s15 = static_cast<T>(3.87298334620741688518);
  constexpr T s105 = static_cast<T>(10.2469507659595983832);
  constexpr T half_s10_5 = static_cast<T>(1.62018517460196505644);   // 0.5 * sqrt(10.5)
  constexpr T half_s17_5 = static_cast<T>(2.09165006633518886495);   // 0.5 * sqrt(17.5)

  const T a2 = a * a;
  const T b2 = b * b;
  const T c2 = c * c;

  // l = 0
  Y[0] = T(1);
  // l = 1
  Y[1] = s3 * a;
  Y[2] = s3 * b;
  Y[3] = s3 * c;
  // l = 2
  Y[4] = s15 * a * c;
  Y[5] = s15 * a * b;
  Y[6] = T(0.5) * s5 * (T(3) * b2 - T(1));
  Y[7] = s15 * b * c;
  Y[8] = T(0.5) * s15 * (c2 - a2);
  // l = 3
  Y[9] = half_s17_5 * a * (T(3) * c2 - a2);
  Y[10] = s105 * a * b * c;
  Y[11] = half_s10_5 * a * (T(5) * b2 - T(1));
  Y[12] = T(0.5) * s7 * b * (T(5) * b2 - T(3));
  Y[13] = half_s10_5 * c * (T(5) * b2 - T(1));
  Y[14] = T(0.5) * s105 * b * (c2 - a2);
  Y[15] = half_s17_5 * c * (c2 - T(3) * a2);
}

// VJP of eval_sh_l3: given gY[0..15] = dE/dY, computes dv[3] = dE/d(vx, vy, vz).
template <typename T>
KOKKOS_INLINE_FUNCTION void vjp_sh_l3(T vx, T vy, T vz, T inv_r, const T gY[16], T dv[3]) {
  const T a = vy * inv_r;
  const T b = vz * inv_r;
  const T c = vx * inv_r;

  constexpr T s3 = static_cast<T>(1.73205080756887729353);
  constexpr T s5 = static_cast<T>(2.23606797749978969641);
  constexpr T s7 = static_cast<T>(2.64575131106459059050);
  constexpr T s15 = static_cast<T>(3.87298334620741688518);
  constexpr T s105 = static_cast<T>(10.2469507659595983832);
  constexpr T half_s10_5 = static_cast<T>(1.62018517460196505644);
  constexpr T half_s17_5 = static_cast<T>(2.09165006633518886495);

  const T a2 = a * a;
  const T b2 = b * b;
  const T c2 = c * c;

  // Accumulate ga = dE/da, gb = dE/db, gc = dE/dc
  T ga = T(0), gb = T(0), gc = T(0);

  // l = 1
  ga += gY[1] * s3;
  gb += gY[2] * s3;
  gc += gY[3] * s3;

  // l = 2
  ga += gY[4] * s15 * c;
  gc += gY[4] * s15 * a;

  ga += gY[5] * s15 * b;
  gb += gY[5] * s15 * a;

  gb += gY[6] * T(3) * s5 * b;

  gb += gY[7] * s15 * c;
  gc += gY[7] * s15 * b;

  gc += gY[8] * s15 * c;
  ga -= gY[8] * s15 * a;

  // l = 3
  ga += gY[9] * half_s17_5 * (T(3) * c2 - T(3) * a2);
  gc += gY[9] * half_s17_5 * T(6) * a * c;

  ga += gY[10] * s105 * b * c;
  gb += gY[10] * s105 * a * c;
  gc += gY[10] * s105 * a * b;

  ga += gY[11] * half_s10_5 * (T(5) * b2 - T(1));
  gb += gY[11] * half_s10_5 * T(10) * a * b;

  gb += gY[12] * T(0.5) * s7 * (T(15) * b2 - T(3));

  gc += gY[13] * half_s10_5 * (T(5) * b2 - T(1));
  gb += gY[13] * half_s10_5 * T(10) * c * b;

  gb += gY[14] * T(0.5) * s105 * (c2 - a2);
  gc += gY[14] * s105 * b * c;
  ga -= gY[14] * s105 * b * a;

  gc += gY[15] * half_s17_5 * (T(3) * c2 - T(3) * a2);
  ga -= gY[15] * half_s17_5 * T(6) * c * a;

  // Project onto sphere tangent plane: dE/dv = (g_u - (g_u . u) u) / r
  // u = (c, a, b), g_u = (gc, ga, gb)
  const T dot = gc * c + ga * a + gb * b;
  dv[0] = (gc - dot * c) * inv_r;
  dv[1] = (ga - dot * a) * inv_r;
  dv[2] = (gb - dot * b) * inv_r;
}

}  // namespace mace_polar
