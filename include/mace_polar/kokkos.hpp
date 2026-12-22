#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mace_polar {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
using HostSpace = Kokkos::HostSpace;
using LR = Kokkos::LayoutRight;

using RangePolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
using TeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;

#if defined(KOKKOS_ENABLE_HIP)
constexpr int kWarpSize = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
constexpr int kWarpSize = 32;
#else
constexpr int kWarpSize = 1;
#endif

#if defined(MACE_POLAR_FP64)
using Net = double;
using Real = double;
#elif defined(MACE_POLAR_FP32)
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

// Grow-only scratch pool modeled after pet-kokkos's Workspace.
class Workspace {
 public:
  View2D n2(const std::string& k, int r, int c, bool zero = false) {
    auto v = get<View2D>(k, r, c);
    if (zero) Kokkos::deep_copy(ExecSpace(), v, Net(0));
    return v;
  }
  View1D n1(const std::string& k, int n, bool zero = false) {
    auto v = get<View1D>(k, n);
    if (zero) Kokkos::deep_copy(ExecSpace(), v, Net(0));
    return v;
  }
  RView2D r2(const std::string& k, int r, int c, bool zero = false) {
    auto v = get<RView2D>(k, r, c);
    if (zero) Kokkos::deep_copy(ExecSpace(), v, Real(0));
    return v;
  }
  RView1D r1(const std::string& k, int n, bool zero = false) {
    auto v = get<RView1D>(k, n);
    if (zero) Kokkos::deep_copy(ExecSpace(), v, Real(0));
    return v;
  }
  IView2D i2(const std::string& k, int r, int c, bool zero = false) {
    auto v = get<IView2D>(k, r, c);
    if (zero) Kokkos::deep_copy(ExecSpace(), v, 0);
    return v;
  }
  IView1D i1(const std::string& k, int n, bool zero = false) {
    auto v = get<IView1D>(k, n);
    if (zero) Kokkos::deep_copy(ExecSpace(), v, 0);
    return v;
  }

  void release() {
    ExecSpace().fence();
    named_.clear();
  }

  std::size_t allocated_bytes() const {
    std::size_t total = 0;
    for (const auto& kv : named_) total += kv.second.extent(0);
    return total;
  }

 private:
  using Bytes = Kokkos::View<std::byte*, MemSpace>;
  std::unordered_map<std::string, Bytes> named_;

  template <class V, class... Ext>
  V get(const std::string& k, Ext... n) {
    using T = typename V::non_const_value_type;
    const std::size_t elems = (std::size_t(n) * ...);
    const std::size_t bytes = std::max<std::size_t>(elems * sizeof(T), 16);
    auto& buf = named_[k];
    if (buf.extent(0) < bytes) {
      if (buf.extent(0) > 0) ExecSpace().fence();
      buf = Bytes(Kokkos::view_alloc(Kokkos::WithoutInitializing, k),
                  buf.extent(0) ? bytes + bytes / 4 : bytes);
    }
    return V(reinterpret_cast<T*>(buf.data()), n...);
  }
};

}  // namespace mace_polar
