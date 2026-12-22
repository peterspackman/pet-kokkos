#include "mace_polar/gemm.hpp"

#include <cstdlib>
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

GemmMode& global_gemm_mode() {
  static GemmMode m = [] {
    if (const char* e = std::getenv("MACE_POLAR_TF32"); e && e[0] == '1')
      return GemmMode::TF32;
    return GemmMode::Native;
  }();
  return m;
}

#if defined(KOKKOS_ENABLE_CUDA)
cublasHandle_t get_cublas_handle() {
  static struct Holder {
    cublasHandle_t h = nullptr;
    Holder() {
      if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasCreate failed");
    }
    ~Holder() {
      if (h) cublasDestroy(h);
    }
  } holder;
  cublasSetStream(holder.h, ExecSpace().cuda_stream());
  cublasSetMathMode(holder.h,
                    global_gemm_mode() == GemmMode::TF32 ? CUBLAS_TF32_TENSOR_OP_MATH
                                                         : CUBLAS_DEFAULT_MATH);
  return holder.h;
}
#elif defined(KOKKOS_ENABLE_HIP)
rocblas_handle get_rocblas_handle() {
  static struct Holder {
    rocblas_handle h = nullptr;
    Holder() {
      if (rocblas_create_handle(&h) != rocblas_status_success)
        throw std::runtime_error("rocblas_create_handle failed");
    }
    ~Holder() {
      if (h) rocblas_destroy_handle(h);
    }
  } holder;
  rocblas_set_stream(holder.h, ExecSpace().hip_stream());
  return holder.h;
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
    st = rocblas_sgemm(handle, op_b, op_a, N, M, K, &alpha, B.data(), ldb, A.data(), lda, &beta,
                       C.data(), ldc);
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

void set_gemm_mode(GemmMode mode) { global_gemm_mode() = mode; }
GemmMode get_gemm_mode() { return global_gemm_mode(); }

void gemm(View2D C, View2D A, View2D B, Net alpha, Net beta, bool transA, bool transB) {
  gemm_dispatch<Net>(C, A, B, alpha, beta, transA, transB);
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
