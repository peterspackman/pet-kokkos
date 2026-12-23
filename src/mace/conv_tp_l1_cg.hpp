#pragma once
// Auto-generated register-resident CG contractions for L=1 MACE (10 canonical paths).
// Every array index is a compile-time scalar variable -> zero local-memory spills on CUDA/HIP.
#include "mace_polar/kokkos.hpp"

namespace mace_polar {
namespace detail {

KOKKOS_INLINE_FUNCTION void l1_fwd_01_step(
    Net x0, Net x1_0, Net x1_1, Net x1_2,
    Net sh0, Net sh1, Net sh2, Net sh3, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8,
    Net w0, Net w1, Net w2, Net w3, Net w4,
    Net& a0_0, Net& a0_1,
    Net& a1_0_0, Net& a1_0_1, Net& a1_0_2,
    Net& a1_1_0, Net& a1_1_1, Net& a1_1_2,
    Net& a1_2_0, Net& a1_2_1, Net& a1_2_2) {
  a0_0 += w0 * (x0 * sh0);
  a0_1 += w1 * (Net(0.57735026918962584) * x1_0 * sh1 + Net(0.57735026918962562) * x1_1 * sh2 + Net(0.57735026918962584) * x1_2 * sh3);
  a1_0_0 += w2 * (x0 * sh1);
  a1_0_1 += w2 * (x0 * sh2);
  a1_0_2 += w2 * (x0 * sh3);
  a1_1_0 += w3 * (x1_0 * sh0);
  a1_1_1 += w3 * (x1_1 * sh0);
  a1_1_2 += w3 * (x1_2 * sh0);
  a1_2_0 += w4 * (Net(-0.31622776601683766) * x1_0 * sh6 + Net(-0.54772255750516652) * x1_0 * sh8 + Net(0.54772255750516585) * x1_1 * sh5 + Net(0.54772255750516652) * x1_2 * sh4);
  a1_2_1 += w4 * (Net(0.54772255750516585) * x1_0 * sh5 + Net(0.63245553203367566) * x1_1 * sh6 + Net(0.54772255750516574) * x1_2 * sh7);
  a1_2_2 += w4 * (Net(0.54772255750516663) * x1_0 * sh4 + Net(0.54772255750516696) * x1_1 * sh7 + Net(-0.316227766016838) * x1_2 * sh6 + Net(0.54772255750516652) * x1_2 * sh8);
}

KOKKOS_INLINE_FUNCTION void l1_fwd_23_step(
    Net x0, Net x1_0, Net x1_1, Net x1_2,
    Net sh1, Net sh2, Net sh3, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8,
    Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15,
    Net w5, Net w6, Net w7, Net w8, Net w9,
    Net& a2_0_0, Net& a2_0_1, Net& a2_0_2, Net& a2_0_3, Net& a2_0_4,
    Net& a2_1_0, Net& a2_1_1, Net& a2_1_2, Net& a2_1_3, Net& a2_1_4,
    Net& a2_2_0, Net& a2_2_1, Net& a2_2_2, Net& a2_2_3, Net& a2_2_4,
    Net& a3_0_0, Net& a3_0_1, Net& a3_0_2, Net& a3_0_3, Net& a3_0_4, Net& a3_0_5, Net& a3_0_6,
    Net& a3_1_0, Net& a3_1_1, Net& a3_1_2, Net& a3_1_3, Net& a3_1_4, Net& a3_1_5, Net& a3_1_6) {
  a2_0_0 += w5 * (x0 * sh4);
  a2_0_1 += w5 * (x0 * sh5);
  a2_0_2 += w5 * (x0 * sh6);
  a2_0_3 += w5 * (x0 * sh7);
  a2_0_4 += w5 * (x0 * sh8);
  a2_1_0 += w6 * (Net(0.70710678118654824) * x1_0 * sh3 + Net(0.70710678118654813) * x1_2 * sh1);
  a2_1_1 += w6 * (Net(0.70710678118654724) * x1_0 * sh2 + Net(0.70710678118654735) * x1_1 * sh1);
  a2_1_2 += w6 * (Net(-0.40824829046386268) * x1_0 * sh1 + Net(0.81649658092772592) * x1_1 * sh2 + Net(-0.40824829046386313) * x1_2 * sh3);
  a2_1_3 += w6 * (Net(0.70710678118654868) * x1_1 * sh3 + Net(0.70710678118654713) * x1_2 * sh2);
  a2_1_4 += w6 * (Net(-0.70710678118654813) * x1_0 * sh1 + Net(0.70710678118654813) * x1_2 * sh3);
  a2_2_0 += w7 * (Net(-0.15430334996209183) * x1_0 * sh13 + Net(-0.59761430466719723) * x1_0 * sh15 + Net(0.48795003647426671) * x1_1 * sh10 + Net(0.59761430466719778) * x1_2 * sh9 + Net(-0.15430334996209186) * x1_2 * sh11);
  a2_2_1 += w7 * (Net(-0.37796447300922692) * x1_0 * sh12 + Net(-0.48795003647426688) * x1_0 * sh14 + Net(0.61721339984836754) * x1_1 * sh11 + Net(0.48795003647426693) * x1_2 * sh10);
  a2_2_2 += w7 * (Net(0.53452248382484902) * x1_0 * sh11 + Net(0.65465367070797709) * x1_1 * sh12 + Net(0.53452248382484902) * x1_2 * sh13);
  a2_2_3 += w7 * (Net(0.48795003647426671) * x1_0 * sh10 + Net(0.61721339984836743) * x1_1 * sh13 + Net(-0.37796447300922714) * x1_2 * sh12 + Net(0.48795003647426721) * x1_2 * sh14);
  a2_2_4 += w7 * (Net(0.59761430466719712) * x1_0 * sh9 + Net(0.15430334996209166) * x1_0 * sh11 + Net(0.48795003647426677) * x1_1 * sh14 + Net(-0.15430334996209186) * x1_2 * sh13 + Net(0.59761430466719789) * x1_2 * sh15);
  a3_0_0 += w8 * (x0 * sh9);
  a3_0_1 += w8 * (x0 * sh10);
  a3_0_2 += w8 * (x0 * sh11);
  a3_0_3 += w8 * (x0 * sh12);
  a3_0_4 += w8 * (x0 * sh13);
  a3_0_5 += w8 * (x0 * sh14);
  a3_0_6 += w8 * (x0 * sh15);
  a3_1_0 += w9 * (Net(0.70710678118654791) * x1_0 * sh8 + Net(0.70710678118654857) * x1_2 * sh4);
  a3_1_1 += w9 * (Net(0.57735026918962584) * x1_0 * sh7 + Net(0.57735026918962584) * x1_1 * sh4 + Net(0.57735026918962618) * x1_2 * sh5);
  a3_1_2 += w9 * (Net(0.63245553203367622) * x1_0 * sh6 + Net(0.18257418583505508) * x1_0 * sh8 + Net(0.73029674334022143) * x1_1 * sh5 + Net(-0.1825741858350553) * x1_2 * sh4);
  a3_1_3 += w9 * (Net(-0.44721359549995754) * x1_0 * sh5 + Net(0.77459666924148329) * x1_1 * sh6 + Net(-0.44721359549995787) * x1_2 * sh7);
  a3_1_4 += w9 * (Net(-0.18257418583505527) * x1_0 * sh4 + Net(0.73029674334022121) * x1_1 * sh7 + Net(0.63245553203367622) * x1_2 * sh6 + Net(-0.1825741858350553) * x1_2 * sh8);
  a3_1_5 += w9 * (Net(-0.57735026918962606) * x1_0 * sh5 + Net(0.57735026918962595) * x1_1 * sh8 + Net(0.57735026918962651) * x1_2 * sh7);
  a3_1_6 += w9 * (Net(-0.70710678118654802) * x1_0 * sh4 + Net(0.70710678118654879) * x1_2 * sh8);
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins0(
    Net x0, Net w, Net dm0, Net sh0, Net& dsh0) {
  Net gw = Net(0);
  { const Net p = x0 * dm0; gw += p * sh0; dsh0 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins1(
    Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = Net(0.57735026918962584) * x1_0 * dm0; gw += p * sh1; dsh1 += w * p; }
  { const Net p = Net(0.57735026918962562) * x1_1 * dm0; gw += p * sh2; dsh2 += w * p; }
  { const Net p = Net(0.57735026918962584) * x1_2 * dm0; gw += p * sh3; dsh3 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins2(
    Net x0, Net w, Net dm0, Net dm1, Net dm2, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = x0 * dm0; gw += p * sh1; dsh1 += w * p; }
  { const Net p = x0 * dm1; gw += p * sh2; dsh2 += w * p; }
  { const Net p = x0 * dm2; gw += p * sh3; dsh3 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins3(
    Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net sh0, Net& dsh0) {
  Net gw = Net(0);
  { const Net p = x1_0 * dm0 + x1_1 * dm1 + x1_2 * dm2; gw += p * sh0; dsh0 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins4(
    Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = Net(0.54772255750516663) * x1_0 * dm2 + Net(0.54772255750516652) * x1_2 * dm0; gw += p * sh4; dsh4 += w * p; }
  { const Net p = Net(0.54772255750516585) * x1_0 * dm1 + Net(0.54772255750516585) * x1_1 * dm0; gw += p * sh5; dsh5 += w * p; }
  { const Net p = Net(-0.31622776601683766) * x1_0 * dm0 + Net(0.63245553203367566) * x1_1 * dm1 + Net(-0.316227766016838) * x1_2 * dm2; gw += p * sh6; dsh6 += w * p; }
  { const Net p = Net(0.54772255750516696) * x1_1 * dm2 + Net(0.54772255750516574) * x1_2 * dm1; gw += p * sh7; dsh7 += w * p; }
  { const Net p = Net(-0.54772255750516652) * x1_0 * dm0 + Net(0.54772255750516652) * x1_2 * dm2; gw += p * sh8; dsh8 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins5(
    Net x0, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = x0 * dm0; gw += p * sh4; dsh4 += w * p; }
  { const Net p = x0 * dm1; gw += p * sh5; dsh5 += w * p; }
  { const Net p = x0 * dm2; gw += p * sh6; dsh6 += w * p; }
  { const Net p = x0 * dm3; gw += p * sh7; dsh7 += w * p; }
  { const Net p = x0 * dm4; gw += p * sh8; dsh8 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins6(
    Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh1, Net sh2, Net sh3, Net& dsh1, Net& dsh2, Net& dsh3) {
  Net gw = Net(0);
  { const Net p = Net(-0.40824829046386268) * x1_0 * dm2 + Net(-0.70710678118654813) * x1_0 * dm4 + Net(0.70710678118654735) * x1_1 * dm1 + Net(0.70710678118654813) * x1_2 * dm0; gw += p * sh1; dsh1 += w * p; }
  { const Net p = Net(0.70710678118654724) * x1_0 * dm1 + Net(0.81649658092772592) * x1_1 * dm2 + Net(0.70710678118654713) * x1_2 * dm3; gw += p * sh2; dsh2 += w * p; }
  { const Net p = Net(0.70710678118654824) * x1_0 * dm0 + Net(0.70710678118654868) * x1_1 * dm3 + Net(-0.40824829046386313) * x1_2 * dm2 + Net(0.70710678118654813) * x1_2 * dm4; gw += p * sh3; dsh3 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins7(
    Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& dsh9, Net& dsh10, Net& dsh11, Net& dsh12, Net& dsh13, Net& dsh14, Net& dsh15) {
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

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins8(
    Net x0, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& dsh9, Net& dsh10, Net& dsh11, Net& dsh12, Net& dsh13, Net& dsh14, Net& dsh15) {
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

KOKKOS_INLINE_FUNCTION Net l1_bwd_edge_ins9(
    Net x1_0, Net x1_1, Net x1_2, Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& dsh4, Net& dsh5, Net& dsh6, Net& dsh7, Net& dsh8) {
  Net gw = Net(0);
  { const Net p = Net(-0.18257418583505527) * x1_0 * dm4 + Net(-0.70710678118654802) * x1_0 * dm6 + Net(0.57735026918962584) * x1_1 * dm1 + Net(0.70710678118654857) * x1_2 * dm0 + Net(-0.1825741858350553) * x1_2 * dm2; gw += p * sh4; dsh4 += w * p; }
  { const Net p = Net(-0.44721359549995754) * x1_0 * dm3 + Net(-0.57735026918962606) * x1_0 * dm5 + Net(0.73029674334022143) * x1_1 * dm2 + Net(0.57735026918962618) * x1_2 * dm1; gw += p * sh5; dsh5 += w * p; }
  { const Net p = Net(0.63245553203367622) * x1_0 * dm2 + Net(0.77459666924148329) * x1_1 * dm3 + Net(0.63245553203367622) * x1_2 * dm4; gw += p * sh6; dsh6 += w * p; }
  { const Net p = Net(0.57735026918962584) * x1_0 * dm1 + Net(0.73029674334022121) * x1_1 * dm4 + Net(-0.44721359549995787) * x1_2 * dm3 + Net(0.57735026918962651) * x1_2 * dm5; gw += p * sh7; dsh7 += w * p; }
  { const Net p = Net(0.70710678118654791) * x1_0 * dm0 + Net(0.18257418583505508) * x1_0 * dm2 + Net(0.57735026918962595) * x1_1 * dm5 + Net(-0.1825741858350553) * x1_2 * dm4 + Net(0.70710678118654879) * x1_2 * dm6; gw += p * sh8; dsh8 += w * p; }
  return gw;
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins0(
    Net w, Net dm0, Net sh0, Net& gx0) {
  gx0 += w * (sh0 * dm0);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins1(
    Net w, Net dm0, Net sh1, Net sh2, Net sh3, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(0.57735026918962584) * sh1 * dm0);
  gx1_1 += w * (Net(0.57735026918962562) * sh2 * dm0);
  gx1_2 += w * (Net(0.57735026918962584) * sh3 * dm0);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins2(
    Net w, Net dm0, Net dm1, Net dm2, Net sh1, Net sh2, Net sh3, Net& gx0) {
  gx0 += w * (sh1 * dm0 + sh2 * dm1 + sh3 * dm2);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins3(
    Net w, Net dm0, Net dm1, Net dm2, Net sh0, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (sh0 * dm0);
  gx1_1 += w * (sh0 * dm1);
  gx1_2 += w * (sh0 * dm2);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins4(
    Net w, Net dm0, Net dm1, Net dm2, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(0.54772255750516663) * sh4 * dm2 + Net(0.54772255750516585) * sh5 * dm1 + Net(-0.31622776601683766) * sh6 * dm0 + Net(-0.54772255750516652) * sh8 * dm0);
  gx1_1 += w * (Net(0.54772255750516585) * sh5 * dm0 + Net(0.63245553203367566) * sh6 * dm1 + Net(0.54772255750516696) * sh7 * dm2);
  gx1_2 += w * (Net(0.54772255750516652) * sh4 * dm0 + Net(-0.316227766016838) * sh6 * dm2 + Net(0.54772255750516574) * sh7 * dm1 + Net(0.54772255750516652) * sh8 * dm2);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins5(
    Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx0) {
  gx0 += w * (sh4 * dm0 + sh5 * dm1 + sh6 * dm2 + sh7 * dm3 + sh8 * dm4);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins6(
    Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh1, Net sh2, Net sh3, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(-0.40824829046386268) * sh1 * dm2 + Net(-0.70710678118654813) * sh1 * dm4 + Net(0.70710678118654724) * sh2 * dm1 + Net(0.70710678118654824) * sh3 * dm0);
  gx1_1 += w * (Net(0.70710678118654735) * sh1 * dm1 + Net(0.81649658092772592) * sh2 * dm2 + Net(0.70710678118654868) * sh3 * dm3);
  gx1_2 += w * (Net(0.70710678118654813) * sh1 * dm0 + Net(0.70710678118654713) * sh2 * dm3 + Net(-0.40824829046386313) * sh3 * dm2 + Net(0.70710678118654813) * sh3 * dm4);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins7(
    Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(0.59761430466719712) * sh9 * dm4 + Net(0.48795003647426671) * sh10 * dm3 + Net(0.53452248382484902) * sh11 * dm2 + Net(0.15430334996209166) * sh11 * dm4 + Net(-0.37796447300922692) * sh12 * dm1 + Net(-0.15430334996209183) * sh13 * dm0 + Net(-0.48795003647426688) * sh14 * dm1 + Net(-0.59761430466719723) * sh15 * dm0);
  gx1_1 += w * (Net(0.48795003647426671) * sh10 * dm0 + Net(0.61721339984836754) * sh11 * dm1 + Net(0.65465367070797709) * sh12 * dm2 + Net(0.61721339984836743) * sh13 * dm3 + Net(0.48795003647426677) * sh14 * dm4);
  gx1_2 += w * (Net(0.59761430466719778) * sh9 * dm0 + Net(0.48795003647426693) * sh10 * dm1 + Net(-0.15430334996209186) * sh11 * dm0 + Net(-0.37796447300922714) * sh12 * dm3 + Net(0.53452248382484902) * sh13 * dm2 + Net(-0.15430334996209186) * sh13 * dm4 + Net(0.48795003647426721) * sh14 * dm3 + Net(0.59761430466719789) * sh15 * dm4);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins8(
    Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh9, Net sh10, Net sh11, Net sh12, Net sh13, Net sh14, Net sh15, Net& gx0) {
  gx0 += w * (sh9 * dm0 + sh10 * dm1 + sh11 * dm2 + sh12 * dm3 + sh13 * dm4 + sh14 * dm5 + sh15 * dm6);
}

KOKKOS_INLINE_FUNCTION void l1_bwd_x_ins9(
    Net w, Net dm0, Net dm1, Net dm2, Net dm3, Net dm4, Net dm5, Net dm6, Net sh4, Net sh5, Net sh6, Net sh7, Net sh8, Net& gx1_0, Net& gx1_1, Net& gx1_2) {
  gx1_0 += w * (Net(-0.18257418583505527) * sh4 * dm4 + Net(-0.70710678118654802) * sh4 * dm6 + Net(-0.44721359549995754) * sh5 * dm3 + Net(-0.57735026918962606) * sh5 * dm5 + Net(0.63245553203367622) * sh6 * dm2 + Net(0.57735026918962584) * sh7 * dm1 + Net(0.70710678118654791) * sh8 * dm0 + Net(0.18257418583505508) * sh8 * dm2);
  gx1_1 += w * (Net(0.57735026918962584) * sh4 * dm1 + Net(0.73029674334022143) * sh5 * dm2 + Net(0.77459666924148329) * sh6 * dm3 + Net(0.73029674334022121) * sh7 * dm4 + Net(0.57735026918962595) * sh8 * dm5);
  gx1_2 += w * (Net(0.70710678118654857) * sh4 * dm0 + Net(-0.1825741858350553) * sh4 * dm2 + Net(0.57735026918962618) * sh5 * dm1 + Net(0.63245553203367622) * sh6 * dm4 + Net(-0.44721359549995787) * sh7 * dm3 + Net(0.57735026918962651) * sh7 * dm5 + Net(-0.1825741858350553) * sh8 * dm4 + Net(0.70710678118654879) * sh8 * dm6);
}

}  // namespace detail
}  // namespace mace_polar
