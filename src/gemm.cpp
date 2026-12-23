#include "mace_polar/gemm.hpp"

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cublas_v2.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <rocblas/rocblas.h>
#elif defined(MACE_POLAR_HAVE_CBLAS)
#include <cblas.h>
#endif

namespace mace_polar {

namespace {

std::atomic<GemmMode>& global_gemm_mode() {
  static std::atomic<GemmMode> m = [] {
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

#if defined(KOKKOS_ENABLE_CUDA)
struct CublasState {
  std::mutex mtx;
  cublasHandle_t handle = nullptr;
  cudaStream_t last_stream = nullptr;
  cublasMath_t last_math = CUBLAS_DEFAULT_MATH;
  bool hook_registered = false;
};

CublasState& cublas_state() {
  static CublasState st;
  return st;
}

cublasHandle_t get_cublas_handle() {
  auto& st = cublas_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.handle) {
    if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("cublasCreate failed");
    st.last_stream = nullptr;
    st.last_math = CUBLAS_DEFAULT_MATH;
    if (!st.hook_registered) {
      st.hook_registered = true;
      Kokkos::push_finalize_hook([]() {
        auto& s = cublas_state();
        std::lock_guard<std::mutex> g(s.mtx);
        if (s.handle) {
          cublasDestroy(s.handle);
          s.handle = nullptr;
          s.last_stream = nullptr;
        }
      });
    }
  }
  const cudaStream_t stream = ExecSpace().cuda_stream();
  if (stream != st.last_stream) {
    cublasSetStream(st.handle, stream);
    st.last_stream = stream;
  }
  const GemmMode gm = active_gemm_mode();
  const cublasMath_t math =
      (gm == GemmMode::TF32 || gm == GemmMode::BF16) ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH;
  if (math != st.last_math) {
    cublasSetMathMode(st.handle, math);
    st.last_math = math;
  }
  return st.handle;
}
#elif defined(KOKKOS_ENABLE_HIP)
struct RocblasState {
  std::mutex mtx;
  rocblas_handle handle = nullptr;
  hipStream_t last_stream = nullptr;
  bool hook_registered = false;
  Kokkos::View<rocblas_bfloat16*, MemSpace> bf16_a;
  Kokkos::View<rocblas_bfloat16*, MemSpace> bf16_b;
};

RocblasState& rocblas_state() {
  static RocblasState st;
  return st;
}

rocblas_handle get_rocblas_handle() {
  auto& st = rocblas_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.handle) {
    if (rocblas_create_handle(&st.handle) != rocblas_status_success)
      throw std::runtime_error("rocblas_create_handle failed");
    st.last_stream = nullptr;
    if (!st.hook_registered) {
      st.hook_registered = true;
      Kokkos::push_finalize_hook([]() {
        auto& s = rocblas_state();
        std::lock_guard<std::mutex> g(s.mtx);
        s.bf16_a = Kokkos::View<rocblas_bfloat16*, MemSpace>();
        s.bf16_b = Kokkos::View<rocblas_bfloat16*, MemSpace>();
        if (s.handle) {
          rocblas_destroy_handle(s.handle);
          s.handle = nullptr;
          s.last_stream = nullptr;
        }
      });
    }
  }
  const hipStream_t stream = ExecSpace().hip_stream();
  if (stream != st.last_stream) {
    rocblas_set_stream(st.handle, stream);
    st.last_stream = stream;
  }
  return st.handle;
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
  cublasHandle_t handle = get_cublas_handle();
  const cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasStatus_t st;
  if constexpr (std::is_same_v<T, double>) {
    st = cublasDgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                     C.data(), ldc);
  } else {
    st = cublasSgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                     C.data(), ldc);
  }
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS gemm failed");

#elif defined(KOKKOS_ENABLE_HIP)
  rocblas_handle handle = get_rocblas_handle();
  const rocblas_operation op_b = transB ? rocblas_operation_transpose : rocblas_operation_none;
  const rocblas_operation op_a = transA ? rocblas_operation_transpose : rocblas_operation_none;
  rocblas_status st;
  if constexpr (std::is_same_v<T, double>) {
    st = rocblas_dgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                       C.data(), ldc);
  } else {
    const std::size_t flops = std::size_t(M) * std::size_t(N) * std::size_t(K);
    if (active_gemm_mode() == GemmMode::BF16 && flops >= (1ULL << 23)) {
      const std::size_t na = std::size_t(A.extent(0)) * std::size_t(A.extent(1));
      const std::size_t nb = std::size_t(B.extent(0)) * std::size_t(B.extent(1));
      auto& rst = rocblas_state();
      Kokkos::View<rocblas_bfloat16*, MemSpace> ba, bb;
      {
        std::lock_guard<std::mutex> lk(rst.mtx);
        if (rst.bf16_a.extent(0) < na) {
          Kokkos::fence();
          rst.bf16_a = Kokkos::View<rocblas_bfloat16*, MemSpace>(
              Kokkos::view_alloc(Kokkos::WithoutInitializing, "mp:bf16_a"), na);
        }
        if (rst.bf16_b.extent(0) < nb) {
          Kokkos::fence();
          rst.bf16_b = Kokkos::View<rocblas_bfloat16*, MemSpace>(
              Kokkos::view_alloc(Kokkos::WithoutInitializing, "mp:bf16_b"), nb);
        }
        ba = rst.bf16_a;
        bb = rst.bf16_b;
      }
      const float* pa = A.data();
      const float* pb = B.data();
      Kokkos::parallel_for(
          "mp::f32_to_bf16_a", RangePolicy(0, na),
          KOKKOS_LAMBDA(const std::size_t i) { ba(i) = rocblas_bfloat16(pa[i]); });
      Kokkos::parallel_for(
          "mp::f32_to_bf16_b", RangePolicy(0, nb),
          KOKKOS_LAMBDA(const std::size_t i) { bb(i) = rocblas_bfloat16(pb[i]); });
      st = rocblas_gemm_ex(handle, op_b, op_a, N, M, K, &alpha, bb.data(),
                           rocblas_datatype_bf16_r, ldb, ba.data(), rocblas_datatype_bf16_r, lda,
                           &beta, C.data(), rocblas_datatype_f32_r, ldc, C.data(),
                           rocblas_datatype_f32_r, ldc, rocblas_datatype_f32_r,
                           rocblas_gemm_algo_standard, 0, 0);
    } else {
      st = rocblas_sgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                         C.data(), ldc);
    }
  }
  if (st != rocblas_status_success) throw std::runtime_error("rocBLAS gemm failed");

#elif defined(MACE_POLAR_HAVE_CBLAS)
  Kokkos::fence();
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
