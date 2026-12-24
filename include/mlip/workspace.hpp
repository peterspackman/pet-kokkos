#pragma once

#include "mlip/kokkos.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mlip {

// Grow-only scratch pool shared across PET and MACE / MACE-POLAR.
//
// Two allocation styles:
//   - Named: n2("key", r, c[, zero]) and friends. One flat buffer per key,
//     grown by 1.25x when needed and reused across calls without reallocating.
//     Saved activations can be recalled via peek2("key").
//   - Scoped: tmp(r, c) / tmp1(n) inside a Workspace::Scope. Released back to
//     the pool when the Scope exits so non-overlapping forward/backward
//     temporaries share memory deterministically.
//
// Set MLIP_WS_POISON=1 (or PET_WS_POISON=1) to fill unzeroed floating-point
// scratch buffers with NaN for uninitialized-read detection.
class Workspace {
 public:
  explicit Workspace(bool default_zero = false) : zero_(default_zero) {}

  View2D n2(const std::string& k, int r, int c) { return cur2_[k] = get<View2D>(k, zero_, r, c); }
  View2D n2(const std::string& k, int r, int c, bool zero) {
    return cur2_[k] = get<View2D>(k, zero, r, c);
  }
  View1D n1(const std::string& k, int n) { return get<View1D>(k, zero_, n); }
  View1D n1(const std::string& k, int n, bool zero) { return get<View1D>(k, zero, n); }
  RView2D r2(const std::string& k, int r, int c) { return get<RView2D>(k, zero_, r, c); }
  RView2D r2(const std::string& k, int r, int c, bool zero) { return get<RView2D>(k, zero, r, c); }
  RView1D r1(const std::string& k, int n) { return get<RView1D>(k, zero_, n); }
  RView1D r1(const std::string& k, int n, bool zero) { return get<RView1D>(k, zero, n); }
  IView2D i2(const std::string& k, int r, int c) { return get<IView2D>(k, zero_, r, c); }
  IView2D i2(const std::string& k, int r, int c, bool zero) { return get<IView2D>(k, zero, r, c); }
  IView1D i1(const std::string& k, int n) { return get<IView1D>(k, zero_, n); }
  IView1D i1(const std::string& k, int n, bool zero) { return get<IView1D>(k, zero, n); }
  I8View2D i8(const std::string& k, int r, int c) { return get<I8View2D>(k, zero_, r, c); }
  U64View1D u64(const std::string& k, int n) { return get<U64View1D>(k, zero_, n); }

  View2D peek2(const std::string& k) const { return cur2_.at(k); }

  class Scope {
   public:
    explicit Scope(Workspace& w) : ws_(w), mark_(w.held_.size()) {}
    ~Scope() {
      for (; ws_.held_.size() > mark_; ws_.held_.pop_back()) ws_.busy_[ws_.held_.back()] = false;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    Workspace& ws_;
    std::size_t mark_;
  };

  View2D tmp(int r, int c) {
    const std::size_t need = std::size_t(r) * c;
    int fit = -1, grow = -1;
    for (int i = 0; i < static_cast<int>(tmp_.size()); ++i) {
      if (busy_[i]) continue;
      const std::size_t cap = tmp_[i].extent(0);
      if (cap >= need && (fit < 0 || cap < tmp_[fit].extent(0))) fit = i;
      if (cap < need && (grow < 0 || cap > tmp_[grow].extent(0))) grow = i;
    }
    if (fit < 0) {
      fit = grow >= 0 ? grow : static_cast<int>(tmp_.size());
      if (grow < 0) tmp_.emplace_back(), busy_.push_back(false);
      const bool regrow = tmp_[fit].extent(0) > 0;
      if (regrow) ExecSpace().fence();
      tmp_[fit] = View1D();
      tmp_[fit] = View1D("ws:tmp", regrow ? need + need / 4 : need);
      ++generation_;
    }
    busy_[fit] = true;
    held_.push_back(fit);
    View2D v(tmp_[fit].data(), r, c);
    fill(v, zero_);
    return v;
  }
  View1D tmp1(int n) { return View1D(tmp(n, 1).data(), n); }

  void set_zero(bool z) { zero_ = z; }

  void release() {
    if (!named_.empty() || !tmp_.empty()) ExecSpace().fence();
    named_.clear();
    cur2_.clear();
    tmp_.clear();
    busy_.clear();
    held_.clear();
    ++generation_;
  }

  std::size_t generation() const { return generation_; }

  std::vector<std::pair<std::string, std::size_t>> capacity_breakdown() const {
    std::vector<std::pair<std::string, std::size_t>> v;
    for (const auto& [k, b] : named_) v.emplace_back(k, b.span());
    for (const auto& t : tmp_) v.emplace_back("ws:tmp", t.span() * sizeof(Net));
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    return v;
  }

  std::size_t capacity_bytes() const {
    std::size_t n = 0;
    for (const auto& [k, b] : capacity_breakdown()) n += b;
    return n;
  }
  std::size_t allocated_bytes() const { return capacity_bytes(); }

 private:
  static bool poison() {
    static const bool p = [] {
      const char* e1 = std::getenv("MLIP_WS_POISON");
      if (e1 && e1[0] == '1') return true;
      const char* e2 = std::getenv("PET_WS_POISON");
      return e2 && e2[0] == '1';
    }();
    return p;
  }

  template <class V, class... Ext>
  V get(const std::string& k, bool do_zero, Ext... n) {
    using T = typename V::non_const_value_type;
    const std::size_t bytes = (std::size_t(n) * ... * sizeof(T));
    const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 16);
    auto& buf = named_[k];
    if (buf.extent(0) < alloc_bytes) {
      const bool regrow = buf.extent(0) > 0;
      if (regrow) ExecSpace().fence();
      buf = Bytes(k, regrow ? alloc_bytes + alloc_bytes / 4 : alloc_bytes);
      ++generation_;
    }
    V v(reinterpret_cast<T*>(buf.data()), n...);
    fill(v, do_zero);
    return v;
  }

  template <class V>
  void fill(const V& v, bool do_zero) {
    using T = typename V::non_const_value_type;
    if (v.size() == 0) return;  // deep_copy fences on an empty view, which breaks graph capture
    if (do_zero) {
      Kokkos::deep_copy(ExecSpace(), v, T(0));
    } else if constexpr (std::is_floating_point_v<T>) {
      if (poison()) Kokkos::deep_copy(ExecSpace(), v, std::numeric_limits<T>::quiet_NaN());
    }
  }

  using Bytes = Kokkos::View<char*, MemSpace>;
  bool zero_ = false;
  std::size_t generation_ = 0;
  std::unordered_map<std::string, Bytes> named_;
  std::unordered_map<std::string, View2D> cur2_;
  std::vector<View1D> tmp_;
  std::vector<bool> busy_;
  std::vector<std::size_t> held_;
};

}  // namespace mlip
