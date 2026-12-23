#pragma once

#include <optional>

#include "mace_polar/kokkos.hpp"

namespace mace_polar {

enum class GemmMode { Native, TF32, BF16, FP16 };

void set_gemm_mode(GemmMode mode);
GemmMode get_gemm_mode();

// RAII thread-local override for per-Calculator GemmMode without mutating process-global state.
class ScopedGemmMode {
 public:
  explicit ScopedGemmMode(std::optional<GemmMode> mode);
  ~ScopedGemmMode();
  ScopedGemmMode(const ScopedGemmMode&) = delete;
  ScopedGemmMode& operator=(const ScopedGemmMode&) = delete;

 private:
  std::optional<GemmMode> prev_;
};

// Row-major GEMM on MemSpace:
//   C = alpha * op(A) * op(B) + beta * C
// where C is [M, N], op(A) is [M, K], op(B) is [K, N].
void gemm(View2D C, View2D A, View2D B, Net alpha = Net(1), Net beta = Net(0),
          bool transA = false, bool transB = false);

// Full-precision (Real = double in mixed/fp64) row-major GEMM on MemSpace.
void gemm_real(RView2D C, RView2D A, RView2D B, Real alpha = Real(1), Real beta = Real(0),
               bool transA = false, bool transB = false);

// Convenience: C = A * B^T + beta * C (standard linear layer Y = X * W^T).
inline void linear_fwd(View2D Y, View2D X, View2D W, Net beta = Net(0)) {
  gemm(Y, X, W, Net(1), beta, false, true);
}

// Convenience: dX = dY * W + beta * dX (backward w.r.t. input X).
inline void linear_bwd_x(View2D dX, View2D dY, View2D W, Net beta = Net(0)) {
  gemm(dX, dY, W, Net(1), beta, false, false);
}

// Add 1D bias b[C] to every row of Y[M, C].
void add_bias_rows(View2D Y, View1D b);

}  // namespace mace_polar
