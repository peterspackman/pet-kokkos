#include "mlip/blas.hpp"

#include <cstdlib>
#include <mutex>
#include <stdexcept>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#elif defined(MLIP_HAVE_OPENBLAS_THREADS)
extern "C" void openblas_set_num_threads(int num_threads);
#endif

namespace mlip::blas {

namespace {

constexpr std::size_t kLtWorkspaceBytes = 32u << 20;

#if defined(KOKKOS_ENABLE_CUDA)
struct CudaBlasState {
  std::mutex mtx;
  cublasHandle_t handle = nullptr;
  cudaStream_t last_stream = nullptr;
  cublasLtHandle_t lt_handle = nullptr;
  void* lt_ws = nullptr;
  bool hook_registered = false;
};

CudaBlasState& cuda_state() {
  static CudaBlasState st;
  return st;
}

void ensure_cuda_finalize_hook(CudaBlasState& st) {
  if (st.hook_registered) return;
  st.hook_registered = true;
  Kokkos::push_finalize_hook([]() {
    auto& s = cuda_state();
    std::lock_guard<std::mutex> lk(s.mtx);
    if (s.lt_ws) {
      (void) cudaFree(s.lt_ws);
      s.lt_ws = nullptr;
    }
    if (s.lt_handle) {
      cublasLtDestroy(s.lt_handle);
      s.lt_handle = nullptr;
    }
    if (s.handle) {
      cublasDestroy(s.handle);
      s.handle = nullptr;
      s.last_stream = nullptr;
    }
  });
}
#elif defined(KOKKOS_ENABLE_HIP)
struct HipBlasState {
  std::mutex mtx;
  rocblas_handle handle = nullptr;
  hipStream_t last_stream = nullptr;
#if defined(MLIP_HAVE_HIPBLASLT) || defined(PET_HAVE_HIPBLASLT)
  hipblasLtHandle_t lt_handle = nullptr;
  void* lt_ws = nullptr;
#endif
  bool hook_registered = false;
};

HipBlasState& hip_state() {
  static HipBlasState st;
  return st;
}

void ensure_hip_finalize_hook(HipBlasState& st) {
  if (st.hook_registered) return;
  st.hook_registered = true;
  Kokkos::push_finalize_hook([]() {
    auto& s = hip_state();
    std::lock_guard<std::mutex> lk(s.mtx);
#if defined(MLIP_HAVE_HIPBLASLT) || defined(PET_HAVE_HIPBLASLT)
    if (s.lt_ws) {
      (void) hipFree(s.lt_ws);
      s.lt_ws = nullptr;
    }
    if (s.lt_handle) {
      hipblasLtDestroy(s.lt_handle);
      s.lt_handle = nullptr;
    }
#endif
    if (s.handle) {
      rocblas_destroy_handle(s.handle);
      s.handle = nullptr;
      s.last_stream = nullptr;
    }
  });
}
#endif

}  // namespace

#if defined(KOKKOS_ENABLE_CUDA)

cublasHandle_t cublas_handle() {
  auto& st = cuda_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.handle) {
    if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("mlip::blas: cublasCreate failed");
    st.last_stream = nullptr;
    ensure_cuda_finalize_hook(st);
  }
  const cudaStream_t stream = ExecSpace().cuda_stream();
  if (stream != st.last_stream) {
    cublasSetStream(st.handle, stream);
    st.last_stream = stream;
  }
  return st.handle;
}

cublasLtHandle_t cublaslt_handle() {
  auto& st = cuda_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.lt_handle) {
    if (cublasLtCreate(&st.lt_handle) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("mlip::blas: cublasLtCreate failed");
    ensure_cuda_finalize_hook(st);
  }
  return st.lt_handle;
}

void* cublaslt_workspace(std::size_t* bytes_out) {
  auto& st = cuda_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.lt_ws) {
    if (cudaMalloc(&st.lt_ws, kLtWorkspaceBytes) != cudaSuccess)
      throw std::runtime_error("mlip::blas: cudaMalloc failed for cuBLASLt workspace");
    ensure_cuda_finalize_hook(st);
  }
  if (bytes_out) *bytes_out = kLtWorkspaceBytes;
  return st.lt_ws;
}

#elif defined(KOKKOS_ENABLE_HIP)

rocblas_handle rocblas_handle_get() {
  auto& st = hip_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.handle) {
    if (rocblas_create_handle(&st.handle) != rocblas_status_success)
      throw std::runtime_error("mlip::blas: rocblas_create_handle failed");
    st.last_stream = nullptr;
    ensure_hip_finalize_hook(st);
  }
  const hipStream_t stream = ExecSpace().hip_stream();
  if (stream != st.last_stream) {
    rocblas_set_stream(st.handle, stream);
    st.last_stream = stream;
  }
  return st.handle;
}

#if defined(MLIP_HAVE_HIPBLASLT) || defined(PET_HAVE_HIPBLASLT)
hipblasLtHandle_t hipblaslt_handle() {
  auto& st = hip_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.lt_handle) {
    if (hipblasLtCreate(&st.lt_handle) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("mlip::blas: hipblasLtCreate failed");
    ensure_hip_finalize_hook(st);
  }
  return st.lt_handle;
}

void* hipblaslt_workspace(std::size_t* bytes_out) {
  auto& st = hip_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  if (!st.lt_ws) {
    if (hipMalloc(&st.lt_ws, kLtWorkspaceBytes) != hipSuccess)
      throw std::runtime_error("mlip::blas: hipMalloc failed for hipBLASLt workspace");
    ensure_hip_finalize_hook(st);
  }
  if (bytes_out) *bytes_out = kLtWorkspaceBytes;
  return st.lt_ws;
}
#endif

#else
void sync_host_blas_threads() {
  static std::once_flag once;
  std::call_once(once, []() {
#if defined(MLIP_HAVE_OPENBLAS_THREADS)
    if (std::getenv("OPENBLAS_NUM_THREADS") == nullptr) {
      const int n = std::max(1, ExecSpace().concurrency());
      openblas_set_num_threads(n);
    }
#endif
  });
}
#endif

}  // namespace mlip::blas
