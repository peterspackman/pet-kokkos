#pragma once

#include <cstddef>

#include "mlip/kokkos.hpp"

#if defined(KOKKOS_ENABLE_CUDA)
#include <cublasLt.h>
#include <cublas_v2.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <rocblas/rocblas.h>
#if defined(MLIP_HAVE_HIPBLASLT) || defined(PET_HAVE_HIPBLASLT)
#include <hipblaslt/hipblaslt.h>
#endif
#endif

namespace mlip::blas {

// Shared, thread-safe vendor BLAS handles bound to Kokkos's default execution
// stream and destroyed cleanly via Kokkos::push_finalize_hook.
//
// Sharing a single handle across PET and MACE / MACE-POLAR avoids allocating
// duplicate ~150-300 MB GPU BLAS contexts when both architectures coexist in
// one process. Callers must NOT mutate handle-global math mode; use per-call
// cublasGemmEx compute types instead.

#if defined(KOKKOS_ENABLE_CUDA)
cublasHandle_t cublas_handle();
cublasLtHandle_t cublaslt_handle();
void* cublaslt_workspace(std::size_t* bytes_out = nullptr);
#elif defined(KOKKOS_ENABLE_HIP)
rocblas_handle rocblas_handle_get();
#if defined(MLIP_HAVE_HIPBLASLT) || defined(PET_HAVE_HIPBLASLT)
hipblasLtHandle_t hipblaslt_handle();
void* hipblaslt_workspace(std::size_t* bytes_out = nullptr);
#endif
#else
// Sync host BLAS thread count (OpenBLAS) once to Kokkos ExecSpace concurrency
// unless the user explicitly set OPENBLAS_NUM_THREADS, avoiding pthread
// oversubscription under MPI or Kokkos::OpenMP.
void sync_host_blas_threads();
#endif

}  // namespace mlip::blas
