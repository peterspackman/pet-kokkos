#pragma once

#include <Kokkos_Core.hpp>

namespace mlip {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
using HostSpace = Kokkos::HostSpace;
using LR = Kokkos::LayoutRight;

#if defined(MLIP_FP64)
using Net = double;
using Real = double;
#elif defined(MLIP_FP32)
using Net = float;
using Real = float;
#else
using Net = float;
using Real = double;
#endif

using View1D = Kokkos::View<Net*, LR, MemSpace>;
using View2D = Kokkos::View<Net**, LR, MemSpace>;
using RView1D = Kokkos::View<Real*, LR, MemSpace>;
using RView2D = Kokkos::View<Real**, LR, MemSpace>;
using IView1D = Kokkos::View<int*, LR, MemSpace>;
using IView2D = Kokkos::View<int**, LR, MemSpace>;

}  // namespace mlip
