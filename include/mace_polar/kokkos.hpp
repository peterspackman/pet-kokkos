#pragma once

#include "mlip/kokkos.hpp"
#include "mlip/workspace.hpp"

namespace mace_polar {

using mlip::ExecSpace;
using mlip::HostSpace;
using mlip::IView1D;
using mlip::IView2D;
using mlip::kWarpSize;
using mlip::LR;
using mlip::MemSpace;
using mlip::Net;
using mlip::RangePolicy;
using mlip::Real;
using mlip::RView1D;
using mlip::RView2D;
using mlip::TeamPolicy;
using mlip::upload_int1;
using mlip::upload_int2;
using mlip::upload_net1;
using mlip::upload_net2;
using mlip::upload_real1;
using mlip::upload_real2;
using mlip::View1D;
using mlip::View2D;
using mlip::View3D;
using mlip::Workspace;

}  // namespace mace_polar
