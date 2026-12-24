// Kokkos types, shared Workspace, host->device upload helper, and PET device math.
#pragma once

#include "mlip/kokkos.hpp"
#include "mlip/workspace.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace pet {

using mlip::ExecSpace;
using mlip::I8View1D;
using mlip::I8View2D;
using mlip::IView1D;
using mlip::IView2D;
using mlip::kLanes;
using mlip::LR;
using mlip::MemSpace;
using mlip::Net;
using mlip::RangePolicy;
using mlip::Real;
using mlip::RView1D;
using mlip::RView2D;
using mlip::TeamPolicy;
using mlip::U64View1D;
using mlip::View1D;
using mlip::View2D;

// PET defaults its Workspace to zero-initializing buffers unless set_zero(false).
struct Workspace : mlip::Workspace {
  Workspace() : mlip::Workspace(/*default_zero=*/true) {}
};

// Many small host arrays to the device as one asynchronous copy. add() converts
// an array to its device type into a staging area; send() copies it all through
// pinned memory into a device buffer kept between calls; get() views an array
// where it landed. Views are valid until the next send().
class Upload {
 public:
  void clear() { host_.clear(); }
  template <class T, class U>
  std::size_t add(const std::vector<U>& v) {
    const std::size_t off = (host_.size() + 15) & ~std::size_t(15);
    host_.resize(off + v.size() * sizeof(T));
    T* dst = reinterpret_cast<T*>(host_.data() + off);
    for (std::size_t i = 0; i < v.size(); ++i) dst[i] = static_cast<T>(v[i]);
    return off;
  }
  void send() {
    const std::size_t n = host_.size();
    const auto all = std::make_pair(std::size_t(0), n);
    if (pinned_.extent(0) < n) pinned_ = Pinned(Kokkos::view_alloc(Kokkos::WithoutInitializing, "upload:host"), n);
    if (dev_.extent(0) < n) dev_ = Device(Kokkos::view_alloc(Kokkos::WithoutInitializing, "upload"), n);
    ExecSpace().fence();  // the previous send may still be reading pinned_
    std::copy(host_.begin(), host_.end(), pinned_.data());
    Kokkos::deep_copy(ExecSpace(), Kokkos::subview(dev_, all), Kokkos::subview(pinned_, all));
  }
  template <class V, class... Ext>
  V get(std::size_t off, Ext... n) const {
    return V(reinterpret_cast<typename V::pointer_type>(dev_.data() + off), n...);
  }

 private:
  using Pinned = Kokkos::View<char*, Kokkos::SharedHostPinnedSpace>;
  using Device = Kokkos::View<char*, MemSpace>;
  std::vector<char> host_;
  Pinned pinned_;
  Device dev_;
};

template <class T>
KOKKOS_INLINE_FUNCTION T sigmoid(T x) {
  return T(1) / (T(1) + Kokkos::exp(-x));
}
template <class T>
KOKKOS_INLINE_FUNCTION T silu(T x) {
  return x * sigmoid(x);
}

KOKKOS_INLINE_FUNCTION float sigmoid(float x, bool fast) {
#if defined(__HIP_DEVICE_COMPILE__)
  if (fast) return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
#endif
  (void) fast;
  return sigmoid(x);
}
KOKKOS_INLINE_FUNCTION double sigmoid(double x, bool) { return sigmoid(x); }

KOKKOS_INLINE_FUNCTION float fast_exp(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __expf(x);
#else
  return expf(x);
#endif
}
KOKKOS_INLINE_FUNCTION float fast_log(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __logf(x);
#else
  return logf(x);
#endif
}
KOKKOS_INLINE_FUNCTION double fast_exp(double x) { return Kokkos::exp(x); }
KOKKOS_INLINE_FUNCTION double fast_log(double x) { return Kokkos::log(x); }

}  // namespace pet
