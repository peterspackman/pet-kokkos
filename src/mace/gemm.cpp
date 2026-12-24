#include "mace_polar/gemm.hpp"

#include "mlip/blas.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cublas_v2.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <rocblas/rocblas.h>
#if defined(KOKKOS_ARCH_AMD_GFX90A) || defined(KOKKOS_ARCH_AMD_GFX940) || \
    defined(KOKKOS_ARCH_AMD_GFX942) || defined(KOKKOS_ARCH_AMD_GFX942_APU)
#define MACE_POLAR_HAVE_MFMA_LOWP 1
#include "mlip/mfma_gemm.hpp"
#endif
#elif defined(MACE_POLAR_HAVE_CBLAS)
#include <cblas.h>
#endif

namespace mace_polar {

namespace {

std::atomic<GemmMode>& global_gemm_mode() {
  static std::atomic<GemmMode> m = [] {
    if (const char* e = std::getenv("MACE_POLAR_FP16"); e && e[0] == '1')
      return GemmMode::FP16;
    if (const char* e = std::getenv("MACE_POLAR_BF16"); e && e[0] == '1')
      return GemmMode::BF16;
    if (const char* e = std::getenv("MACE_POLAR_TF32"); e && e[0] == '1')
      return GemmMode::TF32;
    return GemmMode::Native;
  }();
  return m;
}

thread_local std::optional<GemmMode> tls_gemm_mode;

GemmMode active_gemm_mode() {
  return tls_gemm_mode.has_value() ? *tls_gemm_mode : global_gemm_mode().load(std::memory_order_relaxed);
}

#if defined(KOKKOS_ENABLE_HIP) && defined(MACE_POLAR_HAVE_MFMA_LOWP)
struct ScaleAccumEpi {
  struct Col {};
  struct Row {
    float4 c;
  };
  float* C;
  int N;
  float alpha;
  float beta;
  __device__ void col(int, Col&) const {}
  __device__ void row(int r, int c, Row& in) const {
    if (beta != 0.0f) {
      in.c = *reinterpret_cast<const float4*>(C + size_t(r) * N + c);
    } else {
      in.c = float4{0.0f, 0.0f, 0.0f, 0.0f};
    }
  }
  __device__ void run(int r, int c, const float v[4], const Col&, const Row& in) const {
    float4 out{alpha * v[0], alpha * v[1], alpha * v[2], alpha * v[3]};
    if (beta != 0.0f) {
      out.x += beta * in.c.x;
      out.y += beta * in.c.y;
      out.z += beta * in.c.z;
      out.w += beta * in.c.w;
    }
    *reinterpret_cast<float4*>(C + size_t(r) * N + c) = out;
  }
};

template <class Low, bool NN>
void launch_mace_mfma(hipStream_t st, int M, int N, int K, const float* A, const float* B,
                      float* C, float alpha, float beta) {
  namespace mg = mlip::mfma_gemm;
  using Large = mg::Tile<128, 128, 64, 64>;
  using Mid = mg::Tile<128, 64, 64, 32>;
  using Small = mg::Tile<64, 64, 32, 32>;
  ScaleAccumEpi epi{C, N, alpha, beta};
  if (M >= 128 && N >= 128) {
    mg::launch_lowp_f32<Large, Low, NN>(st, M, N, K, A, B, epi);
  } else if (M >= 128 && N >= 64) {
    mg::launch_lowp_f32<Mid, Low, NN>(st, M, N, K, A, B, epi);
  } else {
    mg::launch_lowp_f32<Small, Low, NN>(st, M, N, K, A, B, epi);
  }
}

bool try_mfma_lowp_gemm(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                        float* C, int ldc, float alpha, float beta, bool transA, bool transB) {
  const GemmMode gm = active_gemm_mode();
  if (gm != GemmMode::BF16 && gm != GemmMode::FP16) return false;
  if (transA) return false;
  if (M < 32 || N < 32 || K < 16) return false;
  if ((K & 3) != 0 || (N & 3) != 0) return false;
  // Tight row-major layouts only (matches Kokkos::LayoutRight contiguous views).
  if (lda != K || ldc != N) return false;
  if (transB ? (ldb != K) : (ldb != N)) return false;
  const auto aligned16 = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; };
  if (!aligned16(A) || !aligned16(B) || !aligned16(C)) return false;
  // Require enough work to amortize matrix-core tile granularity.
  const std::size_t flops = std::size_t(M) * std::size_t(N) * std::size_t(K);
  if (flops < (1ULL << 19)) return false;

  const hipStream_t st = ExecSpace().hip_stream();
  if (gm == GemmMode::FP16) {
    if (transB) launch_mace_mfma<mlip::mfma_gemm::Fp16, false>(st, M, N, K, A, B, C, alpha, beta);
    else launch_mace_mfma<mlip::mfma_gemm::Fp16, true>(st, M, N, K, A, B, C, alpha, beta);
  } else {
    if (transB) launch_mace_mfma<mlip::mfma_gemm::Bf16, false>(st, M, N, K, A, B, C, alpha, beta);
    else launch_mace_mfma<mlip::mfma_gemm::Bf16, true>(st, M, N, K, A, B, C, alpha, beta);
  }
  return true;
}
#endif

template <typename T>
void gemm_dispatch(Kokkos::View<T**, LR, MemSpace> C, Kokkos::View<T**, LR, MemSpace> A,
                   Kokkos::View<T**, LR, MemSpace> B, T alpha, T beta, bool transA, bool transB) {
  const int M = static_cast<int>(C.extent(0));
  const int N = static_cast<int>(C.extent(1));
  const int K = static_cast<int>(transA ? A.extent(0) : A.extent(1));
  if (M == 0 || N == 0) return;
  if (K == 0) {
    if (beta == T(0)) Kokkos::deep_copy(C, T(0));
    return;
  }

  const int lda = static_cast<int>(A.extent(1));
  const int ldb = static_cast<int>(B.extent(1));
  const int ldc = static_cast<int>(C.extent(1));

#if defined(KOKKOS_ENABLE_CUDA)
  cublasHandle_t handle = mlip::blas::cublas_handle();
  const cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasStatus_t st;
  if constexpr (std::is_same_v<T, double>) {
    st = cublasDgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                     C.data(), ldc);
  } else {
    const GemmMode gm = active_gemm_mode();
    if (gm == GemmMode::TF32 || gm == GemmMode::BF16 || gm == GemmMode::FP16) {
      st = cublasGemmEx(handle, op_b, op_a, N, M, K, &alpha, B.data(), CUDA_R_32F, ldb, A.data(),
                        CUDA_R_32F, lda, &beta, C.data(), CUDA_R_32F, ldc,
                        CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
    } else {
      st = cublasSgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                       C.data(), ldc);
    }
  }
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS gemm failed");

#elif defined(KOKKOS_ENABLE_HIP)
  if constexpr (std::is_same_v<T, float>) {
#if defined(MACE_POLAR_HAVE_MFMA_LOWP)
    if (try_mfma_lowp_gemm(M, N, K, A.data(), lda, B.data(), ldb, C.data(), ldc, alpha, beta,
                           transA, transB)) {
      return;
    }
#endif
  }
  rocblas_handle handle = mlip::blas::rocblas_handle_get();
  const rocblas_operation op_b = transB ? rocblas_operation_transpose : rocblas_operation_none;
  const rocblas_operation op_a = transA ? rocblas_operation_transpose : rocblas_operation_none;
  rocblas_status st;
  if constexpr (std::is_same_v<T, double>) {
    st = rocblas_dgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                       C.data(), ldc);
  } else {
    st = rocblas_sgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                       C.data(), ldc);
  }
  if (st != rocblas_status_success) throw std::runtime_error("rocBLAS gemm failed");

#elif defined(MACE_POLAR_HAVE_CBLAS)
  mlip::blas::sync_host_blas_threads();
  ExecSpace().fence();
  const CBLAS_TRANSPOSE ta = transA ? CblasTrans : CblasNoTrans;
  const CBLAS_TRANSPOSE tb = transB ? CblasTrans : CblasNoTrans;
  if constexpr (std::is_same_v<T, double>) {
    cblas_dgemm(CblasRowMajor, ta, tb, M, N, K, alpha, A.data(), lda, B.data(), ldb, beta,
                C.data(), ldc);
  } else {
    cblas_sgemm(CblasRowMajor, ta, tb, M, N, K, alpha, A.data(), lda, B.data(), ldb, beta,
                C.data(), ldc);
  }

#else
  Kokkos::parallel_for(
      "mace_polar::gemm_fallback", RangePolicy(0, M * N), KOKKOS_LAMBDA(const int idx) {
        const int i = idx / N;
        const int j = idx % N;
        T acc = T(0);
        for (int k = 0; k < K; ++k) {
          const T a = transA ? A(k, i) : A(i, k);
          const T b = transB ? B(j, k) : B(k, j);
          acc += a * b;
        }
        C(i, j) = alpha * acc + (beta == T(0) ? T(0) : beta * C(i, j));
      });
#endif
}

}  // namespace

void set_gemm_mode(GemmMode mode) { global_gemm_mode().store(mode, std::memory_order_relaxed); }
GemmMode get_gemm_mode() { return active_gemm_mode(); }

ScopedGemmMode::ScopedGemmMode(std::optional<GemmMode> mode) : prev_(tls_gemm_mode) {
  if (mode.has_value()) tls_gemm_mode = mode;
}

ScopedGemmMode::~ScopedGemmMode() { tls_gemm_mode = prev_; }

void gemm(View2D C, View2D A, View2D B, Net alpha, Net beta, bool transA, bool transB) {
  gemm_dispatch<Net>(C, A, B, alpha, beta, transA, transB);
}

void gemm_real(RView2D C, RView2D A, RView2D B, Real alpha, Real beta, bool transA, bool transB) {
  gemm_dispatch<Real>(C, A, B, alpha, beta, transA, transB);
}

void add_bias_rows(View2D Y, View1D b) {
  const int M = static_cast<int>(Y.extent(0));
  const int C = static_cast<int>(Y.extent(1));
  if (M == 0 || C == 0) return;
  Kokkos::parallel_for(
      "mace_polar::add_bias", RangePolicy(0, M * C), KOKKOS_LAMBDA(const int idx) {
        const int i = idx / C;
        const int j = idx % C;
        Y(i, j) += b(j);
      });
}

}  // namespace mace_polar
