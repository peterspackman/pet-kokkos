#pragma once
// Auto-generated register-resident CG contractions for L=2 MACE (17 canonical paths).
#include "mace_polar/kokkos.hpp"

namespace mace_polar {
namespace detail {

KOKKOS_INLINE_FUNCTION void l2_fwd_ins0(Net x0, Net w, Net sh0, Net& a0) {
  a0 += w * (x0 * sh0);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins0(Net x0, Net w, Net dm0, Net sh0, Net& dsh0) {
  Net gw = Net(0);
  { const Net p = x0 * dm0; gw += p * sh0; dsh0 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins0(Net w, Net dm0, Net sh0, Net& gx0) {
  gx0 += w * (sh0 * dm0);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins1(Net x1_0, Net x1_1, Net x1_2, Net w, Net sh1, Net sh2, Net sh3, Net& a0) {
  a0 += w * (Net(0.57735026918962584) * x1_0 * sh1 + Net(0.57735026918962562) * x1_1 * sh2 + Net(0.57735026918962584) * x1_2 * sh3);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins1(Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = Net(0.57735026918962584) * x1_0 * dm0; gw += p * sh1; dsh1 += w * p; }
  { const Net p = Net(0.57735026918962562) * x1_1 * dm0; gw += p * sh2; dsh2 += w * p; }
  { const Net p = Net(0.57735026918962584) * x1_2 * dm0; gw += p * sh3; dsh3 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins1(Net w, Net dm0, Net sh1, Net sh2, Net sh3, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(0.57735026918962584) * sh1 * dm0);
  gx1_1 += w * (Net(0.57735026918962562) * sh2 * dm0);
  gx1_2 += w * (Net(0.57735026918962584) * sh3 * dm0);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins2(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& a0) {
  a0 += w * (Net(0.44721359549995771) * x2_0 * sh4 + Net(0.44721359549995815) * x2_1 * sh5 + Net(0.44721359549995787) * x2_2 * sh6 + Net(0.44721359549995798) * x2_3 * sh7 + Net(0.44721359549995821) * x2_4 * sh8);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins2(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net dm0, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = Net(0.44721359549995771) * x2_0 * dm0; gw += p * sh4; dsh4 += w * p; }
  { const Net p = Net(0.44721359549995815) * x2_1 * dm0; gw += p * sh5; dsh5 += w * p; }
  { const Net p = Net(0.44721359549995787) * x2_2 * dm0; gw += p * sh6; dsh6 += w * p; }
  { const Net p = Net(0.44721359549995798) * x2_3 * dm0; gw += p * sh7; dsh7 += w * p; }
  { const Net p = Net(0.44721359549995821) * x2_4 * dm0; gw += p * sh8; dsh8 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins2(Net w, Net dm0, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx2_0, Net& gx2_1, Net& gx2_2, Net& gx2_3, Net& gx2_4) {
  gx2_0 += w * (Net(0.44721359549995771) * sh4 * dm0);
  gx2_1 += w * (Net(0.44721359549995815) * sh5 * dm0);
  gx2_2 += w * (Net(0.44721359549995787) * sh6 * dm0);
  gx2_3 += w * (Net(0.44721359549995798) * sh7 * dm0);
  gx2_4 += w * (Net(0.44721359549995821) * sh8 * dm0);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins3(Net x0, Net w, Net sh1, Net sh2, Net sh3, Net& a0, Net& a1, Net& a2) {
  a0 += w * (x0 * sh1);
  a1 += w * (x0 * sh2);
  a2 += w * (x0 * sh3);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins3(Net x0, Net w, Net dm0, Net dm1, Net dm2, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = x0 * dm0; gw += p * sh1; dsh1 += w * p; }
  { const Net p = x0 * dm1; gw += p * sh2; dsh2 += w * p; }
  { const Net p = x0 * dm2; gw += p * sh3; dsh3 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins3(Net w, Net dm0, Net dm1, Net dm2, Net sh1, Net sh2, Net sh3, Net& gx0) {
  gx0 += w * (sh1 * dm0 + sh2 * dm1 + sh3 * dm2);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins4(Net x1_0, Net x1_1, Net x1_2, Net w, Net sh0, Net& a0, Net& a1, Net& a2) {
  a0 += w * (x1_0 * sh0);
  a1 += w * (x1_1 * sh0);
  a2 += w * (x1_2 * sh0);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins4(Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net sh0, Net& dsh0) {
  Net gw = Net(0);
  { const Net p = x1_0 * dm0 + x1_1 * dm1 + x1_2 * dm2; gw += p * sh0; dsh0 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins4(Net w, Net dm0, Net dm1, Net dm2, Net sh0, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (sh0 * dm0);
  gx1_1 += w * (sh0 * dm1);
  gx1_2 += w * (sh0 * dm2);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins5(Net x1_0, Net x1_1, Net x1_2, Net w, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& a0, Net& a1, Net& a2) {
  a0 += w * (Net(-0.31622776601683766) * x1_0 * sh6 + Net(-0.54772255750516652) * x1_0 * sh8 + Net(0.54772255750516585) * x1_1 * sh5 + Net(0.54772255750516652) * x1_2 * sh4);
  a1 += w * (Net(0.54772255750516585) * x1_0 * sh5 + Net(0.63245553203367566) * x1_1 * sh6 + Net(0.54772255750516574) * x1_2 * sh7);
  a2 += w * (Net(0.54772255750516663) * x1_0 * sh4 + Net(0.54772255750516696) * x1_1 * sh7 + Net(-0.316227766016838) * x1_2 * sh6 + Net(0.54772255750516652) * x1_2 * sh8);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins5(Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = Net(0.54772255750516663) * x1_0 * dm2 + Net(0.54772255750516652) * x1_2 * dm0; gw += p * sh4; dsh4 += w * p; }
  { const Net p = Net(0.54772255750516585) * x1_0 * dm1 + Net(0.54772255750516585) * x1_1 * dm0; gw += p * sh5; dsh5 += w * p; }
  { const Net p = Net(-0.31622776601683766) * x1_0 * dm0 + Net(0.63245553203367566) * x1_1 * dm1 + Net(-0.316227766016838) * x1_2 * dm2; gw += p * sh6; dsh6 += w * p; }
  { const Net p = Net(0.54772255750516696) * x1_1 * dm2 + Net(0.54772255750516574) * x1_2 * dm1; gw += p * sh7; dsh7 += w * p; }
  { const Net p = Net(-0.54772255750516652) * x1_0 * dm0 + Net(0.54772255750516652) * x1_2 * dm2; gw += p * sh8; dsh8 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins5(Net w, Net dm0, Net dm1, Net dm2, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(0.54772255750516663) * sh4 * dm2 + Net(0.54772255750516585) * sh5 * dm1 + Net(-0.31622776601683766) * sh6 * dm0 + Net(-0.54772255750516652) * sh8 * dm0);
  gx1_1 += w * (Net(0.54772255750516585) * sh5 * dm0 + Net(0.63245553203367566) * sh6 * dm1 + Net(0.54772255750516696) * sh7 * dm2);
  gx1_2 += w * (Net(0.54772255750516652) * sh4 * dm0 + Net(-0.316227766016838) * sh6 * dm2 + Net(0.54772255750516574) * sh7 * dm1 + Net(0.54772255750516652) * sh8 * dm2);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins6(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net sh1, Net sh2, Net sh3, Net& a0, Net& a1, Net& a2) {
  a0 += w * (Net(0.54772255750516663) * x2_0 * sh3 + Net(0.54772255750516585) * x2_1 * sh2 + Net(-0.31622776601683766) * x2_2 * sh1 + Net(-0.54772255750516652) * x2_4 * sh1);
  a1 += w * (Net(0.54772255750516585) * x2_1 * sh1 + Net(0.63245553203367566) * x2_2 * sh2 + Net(0.54772255750516696) * x2_3 * sh3);
  a2 += w * (Net(0.54772255750516652) * x2_0 * sh1 + Net(-0.316227766016838) * x2_2 * sh3 + Net(0.54772255750516574) * x2_3 * sh2 + Net(0.54772255750516652) * x2_4 * sh3);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins6(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net dm0, Net dm1, Net dm2, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = Net(0.54772255750516652) * x2_0 * dm2 + Net(0.54772255750516585) * x2_1 * dm1 + Net(-0.31622776601683766) * x2_2 * dm0 + Net(-0.54772255750516652) * x2_4 * dm0; gw += p * sh1; dsh1 += w * p; }
  { const Net p = Net(0.54772255750516585) * x2_1 * dm0 + Net(0.63245553203367566) * x2_2 * dm1 + Net(0.54772255750516574) * x2_3 * dm2; gw += p * sh2; dsh2 += w * p; }
  { const Net p = Net(0.54772255750516663) * x2_0 * dm0 + Net(-0.316227766016838) * x2_2 * dm2 + Net(0.54772255750516696) * x2_3 * dm1 + Net(0.54772255750516652) * x2_4 * dm2; gw += p * sh3; dsh3 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins6(Net w, Net dm0, Net dm1, Net dm2, Net sh1, Net sh2, Net sh3, Net& gx2_0, Net& gx2_1, Net& gx2_2, Net& gx2_3, Net& gx2_4) {
  gx2_0 += w * (Net(0.54772255750516652) * sh1 * dm2 + Net(0.54772255750516663) * sh3 * dm0);
  gx2_1 += w * (Net(0.54772255750516585) * sh1 * dm1 + Net(0.54772255750516585) * sh2 * dm0);
  gx2_2 += w * (Net(-0.31622776601683766) * sh1 * dm0 + Net(0.63245553203367566) * sh2 * dm1 + Net(-0.316227766016838) * sh3 * dm2);
  gx2_3 += w * (Net(0.54772255750516574) * sh2 * dm2 + Net(0.54772255750516696) * sh3 * dm1);
  gx2_4 += w * (Net(-0.54772255750516652) * sh1 * dm0 + Net(0.54772255750516652) * sh3 * dm2);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins7(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& a0, Net& a1, Net& a2) {
  a0 += w * (Net(-0.11952286093343929) * x2_0 * sh13 + Net(-0.46291004988627599) * x2_0 * sh15 + Net(-0.29277002188455969) * x2_1 * sh12 + Net(-0.37796447300922742) * x2_1 * sh14 + Net(0.41403933560541267) * x2_2 * sh11 + Net(0.37796447300922725) * x2_3 * sh10 + Net(0.46291004988627593) * x2_4 * sh9 + Net(0.11952286093343917) * x2_4 * sh11);
  a1 += w * (Net(0.37796447300922725) * x2_0 * sh10 + Net(0.47809144373375734) * x2_1 * sh11 + Net(0.50709255283710986) * x2_2 * sh12 + Net(0.47809144373375723) * x2_3 * sh13 + Net(0.37796447300922731) * x2_4 * sh14);
  a2 += w * (Net(0.46291004988627638) * x2_0 * sh9 + Net(-0.11952286093343931) * x2_0 * sh11 + Net(0.37796447300922748) * x2_1 * sh10 + Net(0.41403933560541267) * x2_2 * sh13 + Net(-0.29277002188455986) * x2_3 * sh12 + Net(0.37796447300922764) * x2_3 * sh14 + Net(-0.11952286093343931) * x2_4 * sh13 + Net(0.46291004988627649) * x2_4 * sh15);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins7(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net dm0, Net dm1, Net dm2, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& dsh9, Net& dsh10, Net& dsh11, Net& dsh12, Net& dsh13, Net& dsh14, Net& dsh15) {
  Net gw = Net(0);
  { const Net p = Net(0.46291004988627638) * x2_0 * dm2 + Net(0.46291004988627593) * x2_4 * dm0; gw += p * sh9; dsh9 += w * p; }
  { const Net p = Net(0.37796447300922725) * x2_0 * dm1 + Net(0.37796447300922748) * x2_1 * dm2 + Net(0.37796447300922725) * x2_3 * dm0; gw += p * sh10; dsh10 += w * p; }
  { const Net p = Net(-0.11952286093343931) * x2_0 * dm2 + Net(0.47809144373375734) * x2_1 * dm1 + Net(0.41403933560541267) * x2_2 * dm0 + Net(0.11952286093343917) * x2_4 * dm0; gw += p * sh11; dsh11 += w * p; }
  { const Net p = Net(-0.29277002188455969) * x2_1 * dm0 + Net(0.50709255283710986) * x2_2 * dm1 + Net(-0.29277002188455986) * x2_3 * dm2; gw += p * sh12; dsh12 += w * p; }
  { const Net p = Net(-0.11952286093343929) * x2_0 * dm0 + Net(0.41403933560541267) * x2_2 * dm2 + Net(0.47809144373375723) * x2_3 * dm1 + Net(-0.11952286093343931) * x2_4 * dm2; gw += p * sh13; dsh13 += w * p; }
  { const Net p = Net(-0.37796447300922742) * x2_1 * dm0 + Net(0.37796447300922764) * x2_3 * dm2 + Net(0.37796447300922731) * x2_4 * dm1; gw += p * sh14; dsh14 += w * p; }
  { const Net p = Net(-0.46291004988627599) * x2_0 * dm0 + Net(0.46291004988627649) * x2_4 * dm2; gw += p * sh15; dsh15 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins7(Net w, Net dm0, Net dm1, Net dm2, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& gx2_0, Net& gx2_1, Net& gx2_2, Net& gx2_3, Net& gx2_4) {
  gx2_0 += w * (Net(0.46291004988627638) * sh9 * dm2 + Net(0.37796447300922725) * sh10 * dm1 + Net(-0.11952286093343931) * sh11 * dm2 + Net(-0.11952286093343929) * sh13 * dm0 + Net(-0.46291004988627599) * sh15 * dm0);
  gx2_1 += w * (Net(0.37796447300922748) * sh10 * dm2 + Net(0.47809144373375734) * sh11 * dm1 + Net(-0.29277002188455969) * sh12 * dm0 + Net(-0.37796447300922742) * sh14 * dm0);
  gx2_2 += w * (Net(0.41403933560541267) * sh11 * dm0 + Net(0.50709255283710986) * sh12 * dm1 + Net(0.41403933560541267) * sh13 * dm2);
  gx2_3 += w * (Net(0.37796447300922725) * sh10 * dm0 + Net(-0.29277002188455986) * sh12 * dm2 + Net(0.47809144373375723) * sh13 * dm1 + Net(0.37796447300922764) * sh14 * dm2);
  gx2_4 += w * (Net(0.46291004988627593) * sh9 * dm0 + Net(0.11952286093343917) * sh11 * dm0 + Net(-0.11952286093343931) * sh13 * dm2 + Net(0.37796447300922731) * sh14 * dm1 + Net(0.46291004988627649) * sh15 * dm2);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins8(Net x0, Net w, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4) {
  a0 += w * (x0 * sh4);
  a1 += w * (x0 * sh5);
  a2 += w * (x0 * sh6);
  a3 += w * (x0 * sh7);
  a4 += w * (x0 * sh8);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins8(Net x0, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = x0 * dm0; gw += p * sh4; dsh4 += w * p; }
  { const Net p = x0 * dm1; gw += p * sh5; dsh5 += w * p; }
  { const Net p = x0 * dm2; gw += p * sh6; dsh6 += w * p; }
  { const Net p = x0 * dm3; gw += p * sh7; dsh7 += w * p; }
  { const Net p = x0 * dm4; gw += p * sh8; dsh8 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins8(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx0) {
  gx0 += w * (sh4 * dm0 + sh5 * dm1 + sh6 * dm2 + sh7 * dm3 + sh8 * dm4);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins9(Net x1_0, Net x1_1, Net x1_2, Net w, Net sh1, Net sh2, Net sh3, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4) {
  a0 += w * (Net(0.70710678118654824) * x1_0 * sh3 + Net(0.70710678118654813) * x1_2 * sh1);
  a1 += w * (Net(0.70710678118654724) * x1_0 * sh2 + Net(0.70710678118654735) * x1_1 * sh1);
  a2 += w * (Net(-0.40824829046386268) * x1_0 * sh1 + Net(0.81649658092772592) * x1_1 * sh2 + Net(-0.40824829046386313) * x1_2 * sh3);
  a3 += w * (Net(0.70710678118654868) * x1_1 * sh3 + Net(0.70710678118654713) * x1_2 * sh2);
  a4 += w * (Net(-0.70710678118654813) * x1_0 * sh1 + Net(0.70710678118654813) * x1_2 * sh3);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins9(Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = Net(-0.40824829046386268) * x1_0 * dm2 + Net(-0.70710678118654813) * x1_0 * dm4 + Net(0.70710678118654735) * x1_1 * dm1 + Net(0.70710678118654813) * x1_2 * dm0; gw += p * sh1; dsh1 += w * p; }
  { const Net p = Net(0.70710678118654724) * x1_0 * dm1 + Net(0.81649658092772592) * x1_1 * dm2 + Net(0.70710678118654713) * x1_2 * dm3; gw += p * sh2; dsh2 += w * p; }
  { const Net p = Net(0.70710678118654824) * x1_0 * dm0 + Net(0.70710678118654868) * x1_1 * dm3 + Net(-0.40824829046386313) * x1_2 * dm2 + Net(0.70710678118654813) * x1_2 * dm4; gw += p * sh3; dsh3 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins9(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh1, Net sh2, Net sh3, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(-0.40824829046386268) * sh1 * dm2 + Net(-0.70710678118654813) * sh1 * dm4 + Net(0.70710678118654724) * sh2 * dm1 + Net(0.70710678118654824) * sh3 * dm0);
  gx1_1 += w * (Net(0.70710678118654735) * sh1 * dm1 + Net(0.81649658092772592) * sh2 * dm2 + Net(0.70710678118654868) * sh3 * dm3);
  gx1_2 += w * (Net(0.70710678118654813) * sh1 * dm0 + Net(0.70710678118654713) * sh2 * dm3 + Net(-0.40824829046386313) * sh3 * dm2 + Net(0.70710678118654813) * sh3 * dm4);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins10(Net x1_0, Net x1_1, Net x1_2, Net w, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4) {
  a0 += w * (Net(-0.15430334996209183) * x1_0 * sh13 + Net(-0.59761430466719723) * x1_0 * sh15 + Net(0.48795003647426671) * x1_1 * sh10 + Net(0.59761430466719778) * x1_2 * sh9 + Net(-0.15430334996209186) * x1_2 * sh11);
  a1 += w * (Net(-0.37796447300922692) * x1_0 * sh12 + Net(-0.48795003647426688) * x1_0 * sh14 + Net(0.61721339984836754) * x1_1 * sh11 + Net(0.48795003647426693) * x1_2 * sh10);
  a2 += w * (Net(0.53452248382484902) * x1_0 * sh11 + Net(0.65465367070797709) * x1_1 * sh12 + Net(0.53452248382484902) * x1_2 * sh13);
  a3 += w * (Net(0.48795003647426671) * x1_0 * sh10 + Net(0.61721339984836743) * x1_1 * sh13 + Net(-0.37796447300922714) * x1_2 * sh12 + Net(0.48795003647426721) * x1_2 * sh14);
  a4 += w * (Net(0.59761430466719712) * x1_0 * sh9 + Net(0.15430334996209166) * x1_0 * sh11 + Net(0.48795003647426677) * x1_1 * sh14 + Net(-0.15430334996209186) * x1_2 * sh13 + Net(0.59761430466719789) * x1_2 * sh15);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins10(Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& dsh9, Net& dsh10, Net& dsh11, Net& dsh12, Net& dsh13, Net& dsh14, Net& dsh15) {
  Net gw = Net(0);
  { const Net p = Net(0.59761430466719712) * x1_0 * dm4 + Net(0.59761430466719778) * x1_2 * dm0; gw += p * sh9; dsh9 += w * p; }
  { const Net p = Net(0.48795003647426671) * x1_0 * dm3 + Net(0.48795003647426671) * x1_1 * dm0 + Net(0.48795003647426693) * x1_2 * dm1; gw += p * sh10; dsh10 += w * p; }
  { const Net p = Net(0.53452248382484902) * x1_0 * dm2 + Net(0.15430334996209166) * x1_0 * dm4 + Net(0.61721339984836754) * x1_1 * dm1 + Net(-0.15430334996209186) * x1_2 * dm0; gw += p * sh11; dsh11 += w * p; }
  { const Net p = Net(-0.37796447300922692) * x1_0 * dm1 + Net(0.65465367070797709) * x1_1 * dm2 + Net(-0.37796447300922714) * x1_2 * dm3; gw += p * sh12; dsh12 += w * p; }
  { const Net p = Net(-0.15430334996209183) * x1_0 * dm0 + Net(0.61721339984836743) * x1_1 * dm3 + Net(0.53452248382484902) * x1_2 * dm2 + Net(-0.15430334996209186) * x1_2 * dm4; gw += p * sh13; dsh13 += w * p; }
  { const Net p = Net(-0.48795003647426688) * x1_0 * dm1 + Net(0.48795003647426677) * x1_1 * dm4 + Net(0.48795003647426721) * x1_2 * dm3; gw += p * sh14; dsh14 += w * p; }
  { const Net p = Net(-0.59761430466719723) * x1_0 * dm0 + Net(0.59761430466719789) * x1_2 * dm4; gw += p * sh15; dsh15 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins10(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(0.59761430466719712) * sh9 * dm4 + Net(0.48795003647426671) * sh10 * dm3 + Net(0.53452248382484902) * sh11 * dm2 + Net(0.15430334996209166) * sh11 * dm4 + Net(-0.37796447300922692) * sh12 * dm1 + Net(-0.15430334996209183) * sh13 * dm0 + Net(-0.48795003647426688) * sh14 * dm1 + Net(-0.59761430466719723) * sh15 * dm0);
  gx1_1 += w * (Net(0.48795003647426671) * sh10 * dm0 + Net(0.61721339984836754) * sh11 * dm1 + Net(0.65465367070797709) * sh12 * dm2 + Net(0.61721339984836743) * sh13 * dm3 + Net(0.48795003647426677) * sh14 * dm4);
  gx1_2 += w * (Net(0.59761430466719778) * sh9 * dm0 + Net(0.48795003647426693) * sh10 * dm1 + Net(-0.15430334996209186) * sh11 * dm0 + Net(-0.37796447300922714) * sh12 * dm3 + Net(0.53452248382484902) * sh13 * dm2 + Net(-0.15430334996209186) * sh13 * dm4 + Net(0.48795003647426721) * sh14 * dm3 + Net(0.59761430466719789) * sh15 * dm4);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins11(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net sh0, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4) {
  a0 += w * (x2_0 * sh0);
  a1 += w * (x2_1 * sh0);
  a2 += w * (x2_2 * sh0);
  a3 += w * (x2_3 * sh0);
  a4 += w * (x2_4 * sh0);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins11(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh0, Net& dsh0) {
  Net gw = Net(0);
  { const Net p = x2_0 * dm0 + x2_1 * dm1 + x2_2 * dm2 + x2_3 * dm3 + x2_4 * dm4; gw += p * sh0; dsh0 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins11(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh0, Net& gx2_0, Net& gx2_1, Net& gx2_2, Net& gx2_3, Net& gx2_4) {
  gx2_0 += w * (sh0 * dm0);
  gx2_1 += w * (sh0 * dm1);
  gx2_2 += w * (sh0 * dm2);
  gx2_3 += w * (sh0 * dm3);
  gx2_4 += w * (sh0 * dm4);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins12(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4) {
  a0 += w * (Net(-0.53452248382484924) * x2_0 * sh6 + Net(0.46291004988627615) * x2_1 * sh7 + Net(-0.5345224838248489) * x2_2 * sh4 + Net(0.46291004988627588) * x2_3 * sh5);
  a1 += w * (Net(0.46291004988627643) * x2_0 * sh7 + Net(0.26726124191242445) * x2_1 * sh6 + Net(-0.46291004988627543) * x2_1 * sh8 + Net(0.26726124191242429) * x2_2 * sh5 + Net(0.46291004988627571) * x2_3 * sh4 + Net(-0.4629100498862756) * x2_4 * sh5);
  a2 += w * (Net(-0.53452248382484835) * x2_0 * sh4 + Net(0.2672612419124249) * x2_1 * sh5 + Net(0.5345224838248489) * x2_2 * sh6 + Net(0.26726124191242473) * x2_3 * sh7 + Net(-0.53452248382484857) * x2_4 * sh8);
  a3 += w * (Net(0.4629100498862756) * x2_0 * sh5 + Net(0.4629100498862756) * x2_1 * sh4 + Net(0.26726124191242451) * x2_2 * sh7 + Net(0.26726124191242401) * x2_3 * sh6 + Net(0.46291004988627538) * x2_3 * sh8 + Net(0.46291004988627577) * x2_4 * sh7);
  a4 += w * (Net(-0.46291004988627604) * x2_1 * sh5 + Net(-0.53452248382484924) * x2_2 * sh8 + Net(0.46291004988627621) * x2_3 * sh7 + Net(-0.53452248382484935) * x2_4 * sh6);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins12(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = Net(-0.53452248382484835) * x2_0 * dm2 + Net(0.4629100498862756) * x2_1 * dm3 + Net(-0.5345224838248489) * x2_2 * dm0 + Net(0.46291004988627571) * x2_3 * dm1; gw += p * sh4; dsh4 += w * p; }
  { const Net p = Net(0.4629100498862756) * x2_0 * dm3 + Net(0.2672612419124249) * x2_1 * dm2 + Net(-0.46291004988627604) * x2_1 * dm4 + Net(0.26726124191242429) * x2_2 * dm1 + Net(0.46291004988627588) * x2_3 * dm0 + Net(-0.4629100498862756) * x2_4 * dm1; gw += p * sh5; dsh5 += w * p; }
  { const Net p = Net(-0.53452248382484924) * x2_0 * dm0 + Net(0.26726124191242445) * x2_1 * dm1 + Net(0.5345224838248489) * x2_2 * dm2 + Net(0.26726124191242401) * x2_3 * dm3 + Net(-0.53452248382484935) * x2_4 * dm4; gw += p * sh6; dsh6 += w * p; }
  { const Net p = Net(0.46291004988627643) * x2_0 * dm1 + Net(0.46291004988627615) * x2_1 * dm0 + Net(0.26726124191242451) * x2_2 * dm3 + Net(0.26726124191242473) * x2_3 * dm2 + Net(0.46291004988627621) * x2_3 * dm4 + Net(0.46291004988627577) * x2_4 * dm3; gw += p * sh7; dsh7 += w * p; }
  { const Net p = Net(-0.46291004988627543) * x2_1 * dm1 + Net(-0.53452248382484924) * x2_2 * dm4 + Net(0.46291004988627538) * x2_3 * dm3 + Net(-0.53452248382484857) * x2_4 * dm2; gw += p * sh8; dsh8 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins12(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx2_0, Net& gx2_1, Net& gx2_2, Net& gx2_3, Net& gx2_4) {
  gx2_0 += w * (Net(-0.53452248382484835) * sh4 * dm2 + Net(0.4629100498862756) * sh5 * dm3 + Net(-0.53452248382484924) * sh6 * dm0 + Net(0.46291004988627643) * sh7 * dm1);
  gx2_1 += w * (Net(0.4629100498862756) * sh4 * dm3 + Net(0.2672612419124249) * sh5 * dm2 + Net(-0.46291004988627604) * sh5 * dm4 + Net(0.26726124191242445) * sh6 * dm1 + Net(0.46291004988627615) * sh7 * dm0 + Net(-0.46291004988627543) * sh8 * dm1);
  gx2_2 += w * (Net(-0.5345224838248489) * sh4 * dm0 + Net(0.26726124191242429) * sh5 * dm1 + Net(0.5345224838248489) * sh6 * dm2 + Net(0.26726124191242451) * sh7 * dm3 + Net(-0.53452248382484924) * sh8 * dm4);
  gx2_3 += w * (Net(0.46291004988627571) * sh4 * dm1 + Net(0.46291004988627588) * sh5 * dm0 + Net(0.26726124191242401) * sh6 * dm3 + Net(0.26726124191242473) * sh7 * dm2 + Net(0.46291004988627621) * sh7 * dm4 + Net(0.46291004988627538) * sh8 * dm3);
  gx2_4 += w * (Net(-0.4629100498862756) * sh5 * dm1 + Net(-0.53452248382484935) * sh6 * dm4 + Net(0.46291004988627577) * sh7 * dm3 + Net(-0.53452248382484857) * sh8 * dm2);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins13(Net x0, Net w, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4, Net& a5, Net& a6) {
  a0 += w * (x0 * sh9);
  a1 += w * (x0 * sh10);
  a2 += w * (x0 * sh11);
  a3 += w * (x0 * sh12);
  a4 += w * (x0 * sh13);
  a5 += w * (x0 * sh14);
  a6 += w * (x0 * sh15);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins13(Net x0, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& dsh9, Net& dsh10, Net& dsh11, Net& dsh12, Net& dsh13, Net& dsh14, Net& dsh15) {
  Net gw = Net(0);
  { const Net p = x0 * dm0; gw += p * sh9; dsh9 += w * p; }
  { const Net p = x0 * dm1; gw += p * sh10; dsh10 += w * p; }
  { const Net p = x0 * dm2; gw += p * sh11; dsh11 += w * p; }
  { const Net p = x0 * dm3; gw += p * sh12; dsh12 += w * p; }
  { const Net p = x0 * dm4; gw += p * sh13; dsh13 += w * p; }
  { const Net p = x0 * dm5; gw += p * sh14; dsh14 += w * p; }
  { const Net p = x0 * dm6; gw += p * sh15; dsh15 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins13(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& gx0) {
  gx0 += w * (sh9 * dm0 + sh10 * dm1 + sh11 * dm2 + sh12 * dm3 + sh13 * dm4 + sh14 * dm5 + sh15 * dm6);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins14(Net x1_0, Net x1_1, Net x1_2, Net w, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4, Net& a5, Net& a6) {
  a0 += w * (Net(0.70710678118654791) * x1_0 * sh8 + Net(0.70710678118654857) * x1_2 * sh4);
  a1 += w * (Net(0.57735026918962584) * x1_0 * sh7 + Net(0.57735026918962584) * x1_1 * sh4 + Net(0.57735026918962618) * x1_2 * sh5);
  a2 += w * (Net(0.63245553203367622) * x1_0 * sh6 + Net(0.18257418583505508) * x1_0 * sh8 + Net(0.73029674334022143) * x1_1 * sh5 + Net(-0.1825741858350553) * x1_2 * sh4);
  a3 += w * (Net(-0.44721359549995754) * x1_0 * sh5 + Net(0.77459666924148329) * x1_1 * sh6 + Net(-0.44721359549995787) * x1_2 * sh7);
  a4 += w * (Net(-0.18257418583505527) * x1_0 * sh4 + Net(0.73029674334022121) * x1_1 * sh7 + Net(0.63245553203367622) * x1_2 * sh6 + Net(-0.1825741858350553) * x1_2 * sh8);
  a5 += w * (Net(-0.57735026918962606) * x1_0 * sh5 + Net(0.57735026918962595) * x1_1 * sh8 + Net(0.57735026918962651) * x1_2 * sh7);
  a6 += w * (Net(-0.70710678118654802) * x1_0 * sh4 + Net(0.70710678118654879) * x1_2 * sh8);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins14(Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = Net(-0.18257418583505527) * x1_0 * dm4 + Net(-0.70710678118654802) * x1_0 * dm6 + Net(0.57735026918962584) * x1_1 * dm1 + Net(0.70710678118654857) * x1_2 * dm0 + Net(-0.1825741858350553) * x1_2 * dm2; gw += p * sh4; dsh4 += w * p; }
  { const Net p = Net(-0.44721359549995754) * x1_0 * dm3 + Net(-0.57735026918962606) * x1_0 * dm5 + Net(0.73029674334022143) * x1_1 * dm2 + Net(0.57735026918962618) * x1_2 * dm1; gw += p * sh5; dsh5 += w * p; }
  { const Net p = Net(0.63245553203367622) * x1_0 * dm2 + Net(0.77459666924148329) * x1_1 * dm3 + Net(0.63245553203367622) * x1_2 * dm4; gw += p * sh6; dsh6 += w * p; }
  { const Net p = Net(0.57735026918962584) * x1_0 * dm1 + Net(0.73029674334022121) * x1_1 * dm4 + Net(-0.44721359549995787) * x1_2 * dm3 + Net(0.57735026918962651) * x1_2 * dm5; gw += p * sh7; dsh7 += w * p; }
  { const Net p = Net(0.70710678118654791) * x1_0 * dm0 + Net(0.18257418583505508) * x1_0 * dm2 + Net(0.57735026918962595) * x1_1 * dm5 + Net(-0.1825741858350553) * x1_2 * dm4 + Net(0.70710678118654879) * x1_2 * dm6; gw += p * sh8; dsh8 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins14(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(-0.18257418583505527) * sh4 * dm4 + Net(-0.70710678118654802) * sh4 * dm6 + Net(-0.44721359549995754) * sh5 * dm3 + Net(-0.57735026918962606) * sh5 * dm5 + Net(0.63245553203367622) * sh6 * dm2 + Net(0.57735026918962584) * sh7 * dm1 + Net(0.70710678118654791) * sh8 * dm0 + Net(0.18257418583505508) * sh8 * dm2);
  gx1_1 += w * (Net(0.57735026918962584) * sh4 * dm1 + Net(0.73029674334022143) * sh5 * dm2 + Net(0.77459666924148329) * sh6 * dm3 + Net(0.73029674334022121) * sh7 * dm4 + Net(0.57735026918962595) * sh8 * dm5);
  gx1_2 += w * (Net(0.70710678118654857) * sh4 * dm0 + Net(-0.1825741858350553) * sh4 * dm2 + Net(0.57735026918962618) * sh5 * dm1 + Net(0.63245553203367622) * sh6 * dm4 + Net(-0.44721359549995787) * sh7 * dm3 + Net(0.57735026918962651) * sh7 * dm5 + Net(-0.1825741858350553) * sh8 * dm4 + Net(0.70710678118654879) * sh8 * dm6);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins15(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net sh1, Net sh2, Net sh3, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4, Net& a5, Net& a6) {
  a0 += w * (Net(0.70710678118654857) * x2_0 * sh3 + Net(0.70710678118654791) * x2_4 * sh1);
  a1 += w * (Net(0.57735026918962584) * x2_0 * sh2 + Net(0.57735026918962618) * x2_1 * sh3 + Net(0.57735026918962584) * x2_3 * sh1);
  a2 += w * (Net(-0.1825741858350553) * x2_0 * sh3 + Net(0.73029674334022143) * x2_1 * sh2 + Net(0.63245553203367622) * x2_2 * sh1 + Net(0.18257418583505508) * x2_4 * sh1);
  a3 += w * (Net(-0.44721359549995754) * x2_1 * sh1 + Net(0.77459666924148329) * x2_2 * sh2 + Net(-0.44721359549995787) * x2_3 * sh3);
  a4 += w * (Net(-0.18257418583505527) * x2_0 * sh1 + Net(0.63245553203367622) * x2_2 * sh3 + Net(0.73029674334022121) * x2_3 * sh2 + Net(-0.1825741858350553) * x2_4 * sh3);
  a5 += w * (Net(-0.57735026918962606) * x2_1 * sh1 + Net(0.57735026918962651) * x2_3 * sh3 + Net(0.57735026918962595) * x2_4 * sh2);
  a6 += w * (Net(-0.70710678118654802) * x2_0 * sh1 + Net(0.70710678118654879) * x2_4 * sh3);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins15(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = Net(-0.18257418583505527) * x2_0 * dm4 + Net(-0.70710678118654802) * x2_0 * dm6 + Net(-0.44721359549995754) * x2_1 * dm3 + Net(-0.57735026918962606) * x2_1 * dm5 + Net(0.63245553203367622) * x2_2 * dm2 + Net(0.57735026918962584) * x2_3 * dm1 + Net(0.70710678118654791) * x2_4 * dm0 + Net(0.18257418583505508) * x2_4 * dm2; gw += p * sh1; dsh1 += w * p; }
  { const Net p = Net(0.57735026918962584) * x2_0 * dm1 + Net(0.73029674334022143) * x2_1 * dm2 + Net(0.77459666924148329) * x2_2 * dm3 + Net(0.73029674334022121) * x2_3 * dm4 + Net(0.57735026918962595) * x2_4 * dm5; gw += p * sh2; dsh2 += w * p; }
  { const Net p = Net(0.70710678118654857) * x2_0 * dm0 + Net(-0.1825741858350553) * x2_0 * dm2 + Net(0.57735026918962618) * x2_1 * dm1 + Net(0.63245553203367622) * x2_2 * dm4 + Net(-0.44721359549995787) * x2_3 * dm3 + Net(0.57735026918962651) * x2_3 * dm5 + Net(-0.1825741858350553) * x2_4 * dm4 + Net(0.70710678118654879) * x2_4 * dm6; gw += p * sh3; dsh3 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins15(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh1, Net sh2, Net sh3, Net& gx2_0, Net& gx2_1, Net& gx2_2, Net& gx2_3, Net& gx2_4) {
  gx2_0 += w * (Net(-0.18257418583505527) * sh1 * dm4 + Net(-0.70710678118654802) * sh1 * dm6 + Net(0.57735026918962584) * sh2 * dm1 + Net(0.70710678118654857) * sh3 * dm0 + Net(-0.1825741858350553) * sh3 * dm2);
  gx2_1 += w * (Net(-0.44721359549995754) * sh1 * dm3 + Net(-0.57735026918962606) * sh1 * dm5 + Net(0.73029674334022143) * sh2 * dm2 + Net(0.57735026918962618) * sh3 * dm1);
  gx2_2 += w * (Net(0.63245553203367622) * sh1 * dm2 + Net(0.77459666924148329) * sh2 * dm3 + Net(0.63245553203367622) * sh3 * dm4);
  gx2_3 += w * (Net(0.57735026918962584) * sh1 * dm1 + Net(0.73029674334022121) * sh2 * dm4 + Net(-0.44721359549995787) * sh3 * dm3 + Net(0.57735026918962651) * sh3 * dm5);
  gx2_4 += w * (Net(0.70710678118654791) * sh1 * dm0 + Net(0.18257418583505508) * sh1 * dm2 + Net(0.57735026918962595) * sh2 * dm5 + Net(-0.1825741858350553) * sh3 * dm4 + Net(0.70710678118654879) * sh3 * dm6);
}

KOKKOS_INLINE_FUNCTION void l2_fwd_ins16(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& a0, Net& a1, Net& a2, Net& a3, Net& a4, Net& a5, Net& a6) {
  a0 += w * (Net(-0.28867513459481298) * x2_0 * sh13 + Net(0.45643546458763878) * x2_1 * sh14 + Net(-0.64549722436790202) * x2_2 * sh9 + Net(0.45643546458763901) * x2_3 * sh10 + Net(-0.28867513459481292) * x2_4 * sh11);
  a1 += w * (Net(-0.57735026918962584) * x2_0 * sh12 + Net(0.35355339059327368) * x2_1 * sh13 + Net(-0.45643546458763812) * x2_1 * sh15 + Net(0.4564354645876384) * x2_3 * sh9 + Net(0.35355339059327395) * x2_3 * sh11);
  a2 += w * (Net(0.44721359549995765) * x2_0 * sh13 + Net(0.28867513459481248) * x2_0 * sh15 + Net(0.18257418583505508) * x2_1 * sh12 + Net(-0.35355339059327345) * x2_1 * sh14 + Net(0.38729833462074231) * x2_2 * sh11 + Net(0.35355339059327323) * x2_3 * sh10 + Net(-0.28867513459481331) * x2_4 * sh9 + Net(-0.44721359549995821) * x2_4 * sh11);
  a3 += w * (Net(-0.57735026918962573) * x2_0 * sh10 + Net(0.18257418583505508) * x2_1 * sh11 + Net(0.51639777949432231) * x2_2 * sh12 + Net(0.18257418583505516) * x2_3 * sh13 + Net(-0.5773502691896264) * x2_4 * sh14);
  a4 += w * (Net(-0.2886751345948127) * x2_0 * sh9 + Net(0.44721359549995815) * x2_0 * sh11 + Net(0.35355339059327423) * x2_1 * sh10 + Net(0.38729833462074215) * x2_2 * sh13 + Net(0.18257418583505519) * x2_3 * sh12 + Net(0.35355339059327356) * x2_3 * sh14 + Net(0.44721359549995843) * x2_4 * sh13 + Net(-0.28867513459481259) * x2_4 * sh15);
  a5 += w * (Net(0.45643546458763812) * x2_1 * sh9 + Net(-0.35355339059327345) * x2_1 * sh11 + Net(0.35355339059327329) * x2_3 * sh13 + Net(0.45643546458763845) * x2_3 * sh15 + Net(-0.57735026918962651) * x2_4 * sh12);
  a6 += w * (Net(0.28867513459481292) * x2_0 * sh11 + Net(-0.45643546458763867) * x2_1 * sh10 + Net(-0.64549722436790236) * x2_2 * sh15 + Net(0.45643546458763906) * x2_3 * sh14 + Net(-0.28867513459481314) * x2_4 * sh13);
}
KOKKOS_INLINE_FUNCTION Net l2_bwd_edge_ins16(Net x2_0, Net x2_1, Net x2_2, Net x2_3, Net x2_4, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& dsh9, Net& dsh10, Net& dsh11, Net& dsh12, Net& dsh13, Net& dsh14, Net& dsh15) {
  Net gw = Net(0);
  { const Net p = Net(-0.2886751345948127) * x2_0 * dm4 + Net(0.45643546458763812) * x2_1 * dm5 + Net(-0.64549722436790202) * x2_2 * dm0 + Net(0.4564354645876384) * x2_3 * dm1 + Net(-0.28867513459481331) * x2_4 * dm2; gw += p * sh9; dsh9 += w * p; }
  { const Net p = Net(-0.57735026918962573) * x2_0 * dm3 + Net(0.35355339059327423) * x2_1 * dm4 + Net(-0.45643546458763867) * x2_1 * dm6 + Net(0.45643546458763901) * x2_3 * dm0 + Net(0.35355339059327323) * x2_3 * dm2; gw += p * sh10; dsh10 += w * p; }
  { const Net p = Net(0.44721359549995815) * x2_0 * dm4 + Net(0.28867513459481292) * x2_0 * dm6 + Net(0.18257418583505508) * x2_1 * dm3 + Net(-0.35355339059327345) * x2_1 * dm5 + Net(0.38729833462074231) * x2_2 * dm2 + Net(0.35355339059327395) * x2_3 * dm1 + Net(-0.28867513459481292) * x2_4 * dm0 + Net(-0.44721359549995821) * x2_4 * dm2; gw += p * sh11; dsh11 += w * p; }
  { const Net p = Net(-0.57735026918962584) * x2_0 * dm1 + Net(0.18257418583505508) * x2_1 * dm2 + Net(0.51639777949432231) * x2_2 * dm3 + Net(0.18257418583505519) * x2_3 * dm4 + Net(-0.57735026918962651) * x2_4 * dm5; gw += p * sh12; dsh12 += w * p; }
  { const Net p = Net(-0.28867513459481298) * x2_0 * dm0 + Net(0.44721359549995765) * x2_0 * dm2 + Net(0.35355339059327368) * x2_1 * dm1 + Net(0.38729833462074215) * x2_2 * dm4 + Net(0.18257418583505516) * x2_3 * dm3 + Net(0.35355339059327329) * x2_3 * dm5 + Net(0.44721359549995843) * x2_4 * dm4 + Net(-0.28867513459481314) * x2_4 * dm6; gw += p * sh13; dsh13 += w * p; }
  { const Net p = Net(0.45643546458763878) * x2_1 * dm0 + Net(-0.35355339059327345) * x2_1 * dm2 + Net(0.35355339059327356) * x2_3 * dm4 + Net(0.45643546458763906) * x2_3 * dm6 + Net(-0.5773502691896264) * x2_4 * dm3; gw += p * sh14; dsh14 += w * p; }
  { const Net p = Net(0.28867513459481248) * x2_0 * dm2 + Net(-0.45643546458763812) * x2_1 * dm1 + Net(-0.64549722436790236) * x2_2 * dm6 + Net(0.45643546458763845) * x2_3 * dm5 + Net(-0.28867513459481259) * x2_4 * dm4; gw += p * sh15; dsh15 += w * p; }
  return gw;
}
KOKKOS_INLINE_FUNCTION void l2_bwd_x_ins16(Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& gx2_0, Net& gx2_1, Net& gx2_2, Net& gx2_3, Net& gx2_4) {
  gx2_0 += w * (Net(-0.2886751345948127) * sh9 * dm4 + Net(-0.57735026918962573) * sh10 * dm3 + Net(0.44721359549995815) * sh11 * dm4 + Net(0.28867513459481292) * sh11 * dm6 + Net(-0.57735026918962584) * sh12 * dm1 + Net(-0.28867513459481298) * sh13 * dm0 + Net(0.44721359549995765) * sh13 * dm2 + Net(0.28867513459481248) * sh15 * dm2);
  gx2_1 += w * (Net(0.45643546458763812) * sh9 * dm5 + Net(0.35355339059327423) * sh10 * dm4 + Net(-0.45643546458763867) * sh10 * dm6 + Net(0.18257418583505508) * sh11 * dm3 + Net(-0.35355339059327345) * sh11 * dm5 + Net(0.18257418583505508) * sh12 * dm2 + Net(0.35355339059327368) * sh13 * dm1 + Net(0.45643546458763878) * sh14 * dm0 + Net(-0.35355339059327345) * sh14 * dm2 + Net(-0.45643546458763812) * sh15 * dm1);
  gx2_2 += w * (Net(-0.64549722436790202) * sh9 * dm0 + Net(0.38729833462074231) * sh11 * dm2 + Net(0.51639777949432231) * sh12 * dm3 + Net(0.38729833462074215) * sh13 * dm4 + Net(-0.64549722436790236) * sh15 * dm6);
  gx2_3 += w * (Net(0.4564354645876384) * sh9 * dm1 + Net(0.45643546458763901) * sh10 * dm0 + Net(0.35355339059327323) * sh10 * dm2 + Net(0.35355339059327395) * sh11 * dm1 + Net(0.18257418583505519) * sh12 * dm4 + Net(0.18257418583505516) * sh13 * dm3 + Net(0.35355339059327329) * sh13 * dm5 + Net(0.35355339059327356) * sh14 * dm4 + Net(0.45643546458763906) * sh14 * dm6 + Net(0.45643546458763845) * sh15 * dm5);
  gx2_4 += w * (Net(-0.28867513459481331) * sh9 * dm2 + Net(-0.28867513459481292) * sh11 * dm0 + Net(-0.44721359549995821) * sh11 * dm2 + Net(-0.57735026918962651) * sh12 * dm5 + Net(0.44721359549995843) * sh13 * dm4 + Net(-0.28867513459481314) * sh13 * dm6 + Net(-0.5773502691896264) * sh14 * dm3 + Net(-0.28867513459481259) * sh15 * dm4);
}

}  // namespace detail
}  // namespace mace_polar
