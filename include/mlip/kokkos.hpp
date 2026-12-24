#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace mlip {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
using HostSpace = Kokkos::HostSpace;
using LR = Kokkos::LayoutRight;

// Lightweight functor policy: avoids Kokkos's >512-byte constant-memory host sync
// per launch and keeps kernels graph-capture safe on CUDA and HIP.
using RangePolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
using TeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;

#if defined(KOKKOS_ENABLE_HIP)
constexpr int kWarpSize = 64;
constexpr int kLanes = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
constexpr int kWarpSize = 32;
constexpr int kLanes = 32;
#else
constexpr int kWarpSize = 1;
constexpr int kLanes = 32;
#endif

#if defined(MLIP_FP64) || defined(PET_KOKKOS_FP64) || defined(MACE_POLAR_FP64)
using Net = double;
using Real = double;
#elif defined(MLIP_FP32) || defined(PET_KOKKOS_FP32) || defined(MACE_POLAR_FP32)
using Net = float;
using Real = float;
#else
using Net = float;
using Real = double;
#endif

using View1D = Kokkos::View<Net*, LR, MemSpace>;
using View2D = Kokkos::View<Net**, LR, MemSpace>;
using View3D = Kokkos::View<Net***, LR, MemSpace>;
using RView1D = Kokkos::View<Real*, LR, MemSpace>;
using RView2D = Kokkos::View<Real**, LR, MemSpace>;
using IView1D = Kokkos::View<int*, LR, MemSpace>;
using IView2D = Kokkos::View<int**, LR, MemSpace>;
using I8View1D = Kokkos::View<int8_t*, LR, MemSpace>;
using I8View2D = Kokkos::View<int8_t**, LR, MemSpace>;
using U64View1D = Kokkos::View<uint64_t*, LR, MemSpace>;

inline View1D upload_net1(const std::string& label, const std::vector<double>& src) {
  View1D d(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), src.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < src.size(); ++i) h(i) = static_cast<Net>(src[i]);
  Kokkos::deep_copy(d, h);
  return d;
}

inline View2D upload_net2(const std::string& label, const std::vector<double>& src, int r, int c) {
  View2D d(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), r, c);
  auto h = Kokkos::create_mirror_view(d);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < c; ++j) h(i, j) = static_cast<Net>(src[std::size_t(i) * c + j]);
  Kokkos::deep_copy(d, h);
  return d;
}

inline RView1D upload_real1(const std::string& label, const std::vector<double>& src) {
  RView1D d(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), src.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < src.size(); ++i) h(i) = static_cast<Real>(src[i]);
  Kokkos::deep_copy(d, h);
  return d;
}

inline RView2D upload_real2(const std::string& label, const std::vector<double>& src, int r, int c) {
  RView2D d(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), r, c);
  auto h = Kokkos::create_mirror_view(d);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < c; ++j) h(i, j) = static_cast<Real>(src[std::size_t(i) * c + j]);
  Kokkos::deep_copy(d, h);
  return d;
}

inline IView1D upload_int1(const std::string& label, const std::vector<int>& src) {
  IView1D d(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), src.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < src.size(); ++i) h(i) = src[i];
  Kokkos::deep_copy(d, h);
  return d;
}

inline IView2D upload_int2(const std::string& label, const std::vector<int>& src, int r, int c) {
  IView2D d(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), r, c);
  auto h = Kokkos::create_mirror_view(d);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < c; ++j) h(i, j) = src[std::size_t(i) * c + j];
  Kokkos::deep_copy(d, h);
  return d;
}

}  // namespace mlip
