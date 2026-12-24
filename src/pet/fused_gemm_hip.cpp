// The fp32 weight GEMMs on AMD's CDNA GPUs, every one in the network: our own
// main loop on the fp32 matrix cores (mfma_gemm.hpp) with the epilogue walking
// each lane's accumulators -- the bias, or the elementwise neighbours fused in,
// as fused_gemm.cpp does with CUTLASS on CUDA. rocBLAS and hipBLASLt have no
// SiLU-with-saved-input or SwiGLU epilogue, so without this each of those
// activations is a second pass over a wide activation.
//
// Every tile sums each output's k in the same order, and the few shapes the
// main loop does not take (a K or N not a multiple of four: the energy heads)
// go to a plain per-element loop, chosen by shape alone: so a row's answer does
// not depend on how many rows the GEMM has, and a structure gets the same bits
// whatever batch it is in (batch_invariant_gemms).
//
// Each function returns false where it does not run -- not a CDNA GPU, a
// double network, a 16-bit GEMM mode, PET_MFMA_GEMM=0, or an operand the kernels
// cannot read -- and the caller takes the unfused path (rocBLAS / hipBLASLt).
#include "ops.hpp"

#include "pet/gemm.hpp"

#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(PET_FUSED_HIP)
#include "mlip/mfma_gemm.hpp"

namespace pet {

namespace {

namespace mg = mlip::mfma_gemm;
struct RM {};  // B = W, a [K, N] weight
struct CM {};  // B = W^T, a [N, K] weight

bool aligned(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

bool enabled() {
  static const bool on = [] {
    const char* e = std::getenv("PET_MFMA_GEMM");
    return !(e && e[0] == '0');
  }();
  return on;
}
// BF16 16x16x16_1k MFMA exists on CDNA2/3 (gfx90a, gfx940, gfx942), not gfx908.
bool bf16_mfma_supported() {
#if defined(KOKKOS_ARCH_AMD_GFX90A) || defined(KOKKOS_ARCH_AMD_GFX940) || \
    defined(KOKKOS_ARCH_AMD_GFX942) || defined(KOKKOS_ARCH_AMD_GFX942_APU)
  return true;
#else
  return false;
#endif
}
// Modes handled by the fused MFMA kernels: fp32 (Native, TF32), FP16, and BF16.
bool fp32_mode() { return gemm_mode() == GemmMode::Native || gemm_mode() == GemmMode::TF32; }
bool lowp_mode() {
  return gemm_mode() == GemmMode::FP16 || (gemm_mode() == GemmMode::BF16 && bf16_mfma_supported());
}
bool supported_mode() { return fp32_mode() || lowp_mode(); }

// Pre-converted 16-bit weight in [N, ldw] row-major layout (K-contiguous for
// both NT and NN, ldw padded to a multiple of 8 with zeros), converted once on
// first use and kept for the process (never destroyed after Kokkos::finalize).
template <class Low>
struct CachedWeight {
  Kokkos::View<typename Low::Elem*, MemSpace> data;
  int ldw = 0;
};

template <class Low>
const CachedWeight<Low>& lowp_weight(const View2D& W, bool transpose) {
  static auto* cache = new std::map<std::pair<const void*, bool>, CachedWeight<Low>>;
  auto [it, fresh] = cache->try_emplace({W.data(), transpose});
  if (!fresh) return it->second;
  const int r = int(W.extent(0)), c = int(W.extent(1));
  const int N = transpose ? c : r;
  const int K = transpose ? r : c;
  const int ldw = (K + 7) & ~7;
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), W);
  std::vector<typename Low::Elem> q(std::size_t(N) * ldw, Low::from_scalar(0.0f));
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k)
      q[std::size_t(n) * ldw + k] = Low::from_scalar(float(transpose ? h(k, n) : h(n, k)));
  CachedWeight<Low>& cw = it->second;
  cw.ldw = ldw;
  cw.data = Kokkos::View<typename Low::Elem*, MemSpace>("mfma_lowp_w", q.size());
  Kokkos::deep_copy(cw.data, Kokkos::View<const typename Low::Elem*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                 q.data(), q.size()));
  return cw;
}

// detail::set_cutlass_tile: a pinned block tile (0 large, 1 mid, 2 small) or -1.
int& forced_tile() {
  static int t = [] {
    const char* e = std::getenv("PET_CUTLASS_TILE");
    if (!e) return -1;
    const std::string s(e);
    return s == "large" ? 0 : s == "mid" ? 1 : s == "small" ? 2 : -1;
  }();
  return t;
}

using Large = mg::Tile<128, 128, 64, 64>;
using Mid = mg::Tile<128, 64, 64, 32>;
using Small = mg::Tile<64, 64, 32, 32>;
using Wide = mg::Tile<64, 256, 64, 64>;

int cu_count() {
  static const int n = [] {
    int dev = 0, c = 0;
    (void) hipGetDevice(&dev);
    (void) hipDeviceGetAttribute(&c, hipDeviceAttributeMultiprocessorCount, dev);
    return c > 0 ? c : 110;
  }();
  return n;
}
template <class T>
long blocks(int M, int N) {
  return long(M + T::BM - 1) / T::BM * ((N + T::BN - 1) / T::BN);
}

// Reported to Kokkos Tools as a kernel called `name`, like any Kokkos kernel.
// The tile by shape (it changes the speed, never a bit of the answer): the
// largest that still gives every CU several blocks, so that one block's
// prologue and epilogue overlap others' main loops -- 128 x 128 from 9 blocks a
// CU, 128 x 64 from 4, else 64 x 64. Chosen in the network on an MI250X GCD
// over 15 structures of 250-5184 atoms (pet-mad-s, -xs, pet-omat-s): within 1%
// of each structure's best of eight rules on average, 3.8% at worst, against
// 2.2% and 5.8% for the previous rule (128 x 64 at k = 256, each tile while it
// gave two blocks a CU). Eight-wave 128 x 128 blocks were faster alone but 1%
// slower in the network.
template <class LayoutB, class Epi, class Pro>
void launch(const char* name, int M, int N, int K, Pro A, const View2D& W, Epi epi) {
  if (M == 0 || N == 0) return;
  constexpr bool NN = std::is_same_v<LayoutB, RM>;
  int t = forced_tile();
  if (t < 0) {
    const long cus = cu_count();
    t = blocks<Large>(M, N) >= 9 * cus ? 0 : blocks<Mid>(M, N) >= 4 * cus ? 1 : 2;
    // Where one 128 x 128 block spans N (pet-mad-xs's width 128) it reads each
    // activation row once, not twice: 23.8 -> 25.1 TF/s at E x 128 x 256 and
    // 27.0 -> 30.1 at E x 128 x 512 (E = 125k), so from 4 blocks a CU.
    if (t == 1 && N <= 128 && blocks<Large>(M, N) >= 4 * cus) t = 0;
    // An activation built as it loads (SwigluAdj: two sigmoids a pair) is built
    // once a row block when one block spans N: 64 x 256 there, 27.5 -> 29.3
    // TF/s at the SwiGLU backward's E x 256 x 1024.
    if (t == 0 && !std::is_same_v<Pro, mg::Rows> && N > 128 && N <= 256) t = 3;
  }
  uint64_t id = 0;
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::beginParallelFor(name, 0, &id);
  const hipStream_t st = ExecSpace().hip_stream();
  auto run_lowp = [&](auto tag) {
    using Low = decltype(tag);
    const auto& cw = lowp_weight<Low>(W, NN);
    if (t == 0) mg::launch_lowp<Large, Low>(st, M, N, K, A, cw.data.data(), cw.ldw, epi);
    else if (t == 1) mg::launch_lowp<Mid, Low>(st, M, N, K, A, cw.data.data(), cw.ldw, epi);
    else if (t == 3) mg::launch_lowp<Wide, Low>(st, M, N, K, A, cw.data.data(), cw.ldw, epi);
    else mg::launch_lowp<Small, Low>(st, M, N, K, A, cw.data.data(), cw.ldw, epi);
  };
  if (gemm_mode() == GemmMode::FP16) {
    run_lowp(mg::Fp16{});
  } else if (gemm_mode() == GemmMode::BF16 && bf16_mfma_supported()) {
    run_lowp(mg::Bf16{});
  } else {
    const float* B = W.data();
    if (t == 0) mg::launch<Large, NN>(st, M, N, K, A, B, epi);
    else if (t == 1) mg::launch<Mid, NN>(st, M, N, K, A, B, epi);
    else if (t == 3) mg::launch<Wide, NN>(st, M, N, K, A, B, epi);
    else mg::launch<Small, NN>(st, M, N, K, A, B, epi);
  }
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::endParallelFor(id);
}

// The main loop reads both operands' rows 16 bytes at a time and the epilogues
// write whole runs of four: contiguous, 16-byte aligned, K and N multiples of 4.
mg::Rows rows(const View2D& v) { return {v.data(), int(v.extent(1))}; }

// RMSNorm prologue: applies (x * inv_rms[r]) * norm_w[k..k+3] on load, exact
// bit-for-bit match to hip_rows::Fwd for RMSNorm, avoiding materialising the
// normed [R, D] matrix in DRAM.
struct RmsNormRows {
  const float *X, *inv, *nw;
  int K;
  __device__ float4 operator()(int r, int k) const {
    const float4 x = *reinterpret_cast<const float4*>(X + size_t(r) * K + k);
    const float4 w = *reinterpret_cast<const float4*>(nw + k);
    const float s = inv[r];
    return float4{(x.x * s) * w.x, (x.y * s) * w.y, (x.z * s) * w.z, (x.w * s) * w.w};
  }
};

// The SwiGLU backward's pre-activation adjoint, made as the next GEMM loads
// it: from h_adj [R, F] and pre [R, 2F] (v and gate interleaved), columns
// k..k+3 of pre_adj [R, 2F] -- the epilogue SwigluBwd's arithmetic, so the
// same bits, without writing pre_adj out and reading it back.
struct SwigluAdj {
  const float *h_adj, *pre;
  int F;
  bool fast;
  __device__ float4 operator()(int r, int k) const {
    const float2 ha = *reinterpret_cast<const float2*>(h_adj + size_t(r) * F + k / 2);
    const float4 p = *reinterpret_cast<const float4*>(pre + size_t(r) * 2 * F + k);
    const float s0 = sigmoid(p.y, fast), s1 = sigmoid(p.w, fast);
    return float4{ha.x * s0, ha.x * p.x * s0 * (1.0f - s0), ha.y * s1, ha.y * p.z * s1 * (1.0f - s1)};
  }
};

bool vec_ok(const View2D& v) { return v.span_is_contiguous() && v.extent(1) % 4 == 0 && aligned(v.data()); }
bool vec_ok(const View1D& v) { return aligned(v.data()); }
bool usable(const View2D& in, const View2D& w) { return enabled() && supported_mode() && vec_ok(in) && vec_ok(w); }

template <int L>
__device__ void load(const float* p, float* v) {
  static_assert(L == 4 || L == 2);
  if constexpr (L == 4) *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(p);
  else *reinterpret_cast<float2*>(v) = *reinterpret_cast<const float2*>(p);
}
template <int L>
__device__ void store(float* p, const float* v) {
  static_assert(L == 4 || L == 2);
  if constexpr (L == 4) *reinterpret_cast<float4*>(p) = *reinterpret_cast<const float4*>(v);
  else *reinterpret_cast<float2*>(p) = *reinterpret_cast<const float2*>(v);
}

// The epilogues, as fused_gemm.cpp's: run(r, c, v) gets output row r's
// columns c..c+3.

// pre = acc + b; h(j) = pre(2j) * sigmoid(pre(2j+1)).
struct NoRow {};
struct Bias {
  float b[4];
};

struct SwigluFwd {
  float *pre, *h;
  const float* b;
  int N;
  bool fast;
  using Col = Bias;
  using Row = NoRow;
  __device__ void col(int c, Col& x) const { load<4>(b + c, x.b); }
  __device__ void row(int, int, Row&) const {}
  __device__ void run(int r, int c, const float* v, const Col& bb, const Row&) const {
    float p[4], q[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j] = v[j] + bb.b[j];
    store<4>(pre + std::size_t(r) * N + c, p);
    if (!h) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) q[j] = p[2 * j] * sigmoid(p[2 * j + 1], fast);
    store<2>(h + std::size_t(r) * (N / 2) + c / 2, q);
  }
};

// acc = h_adj(r, c..c+3); pre_adj(2j) = h_adj * sg, pre_adj(2j+1) = h_adj v sg (1 - sg).
struct SwigluBwd {
  const float* pre;
  float* pre_adj;
  int F;
  bool fast;
  using Col = NoRow;
  struct Row {
    float p[8];
  };
  __device__ void col(int, Col&) const {}
  __device__ void row(int r, int c, Row& x) const {
    const std::size_t o = std::size_t(r) * 2 * F + 2 * c;
    load<4>(pre + o, x.p), load<4>(pre + o + 4, x.p + 4);
  }
  __device__ void run(int r, int c, const float* ha, const Col&, const Row& x) const {
    const std::size_t o = std::size_t(r) * 2 * F + 2 * c;
    const float* p = x.p;
    float q[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = p[2 * j], sg = sigmoid(p[2 * j + 1], fast);
      q[2 * j] = ha[j] * sg;
      q[2 * j + 1] = ha[j] * v * sg * (1.0f - sg);
    }
    store<4>(pre_adj + o, q), store<4>(pre_adj + o + 4, q + 4);
  }
};

// p = acc + b; out = silu(p), and pre = p when kept.
struct SiluFwd {
  float *out, *pre;
  const float* b;
  int N;
  bool fast;
  using Col = Bias;
  using Row = NoRow;
  __device__ void col(int c, Col& x) const {
    if (b) load<4>(b + c, x.b);
  }
  __device__ void row(int, int, Row&) const {}
  __device__ void run(int r, int c, const float* v, const Col& bb, const Row&) const {
    float p[4], o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j] = v[j];
    if (b) {
#pragma unroll
      for (int j = 0; j < 4; ++j) p[j] += bb.b[j];
    }
    const std::size_t at = std::size_t(r) * N + c;
    if (pre) store<4>(pre + at, p);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = p[j] * sigmoid(p[j], fast);
    store<4>(out + at, o);
  }
};

// acc = the adjoint of silu's output; grad = acc * silu'(pre).
struct SiluBwd {
  const float* pre;
  float* grad;
  int N;
  bool fast;
  using Col = NoRow;
  struct Row {
    float x[4];
  };
  __device__ void col(int, Col&) const {}
  __device__ void row(int r, int c, Row& in) const { load<4>(pre + std::size_t(r) * N + c, in.x); }
  __device__ void run(int r, int c, const float* a, const Col&, const Row& in) const {
    const std::size_t at = std::size_t(r) * N + c;
    const float* x = in.x;
    float g[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sg = sigmoid(x[j], fast);
      g[j] = a[j] * sg * (1.0f + x[j] * (1.0f - sg));
    }
    store<4>(grad + at, g);
  }
};

// out = acc + b (+ beta out): the GEMM with nothing fused.
struct Plain {
  float* out;
  const float* b;
  float beta;
  int N;
  using Col = Bias;
  struct Row {
    float y[4];
  };
  __device__ void col(int c, Col& x) const {
    if (b) load<4>(b + c, x.b);
  }
  __device__ void row(int r, int c, Row& x) const {
    if (beta != 0.0f) load<4>(out + std::size_t(r) * N + c, x.y);
  }
  __device__ void run(int r, int c, const float* v, const Col& bb, const Row& in) const {
    float* o = out + std::size_t(r) * N + c;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = v[j];
    if (b) {
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j] += bb.b[j];
    }
    if (beta != 0.0f) {
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j] += beta * in.y[j];
    }
    store<4>(o, x);
  }
};

// The shapes the main loop does not take. Against a [K, N] weight (K small: the
// energy heads' backward), an output a thread, its k in order. Against an
// [N, K] one (N small: the heads' forward), a wavefront a row, the lanes
// reading it together: lane l sums k = l, l + 64, ..., then a fixed tree.
__global__ void __launch_bounds__(256) gemm_plain_nn(int M, int N, int K, const float* A, int lda, const float* W,
                                                     float* out, int ldo, const float* b, float beta) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= std::size_t(M) * N) return;
  const int r = int(i / N), c = int(i % N);
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += A[std::size_t(r) * lda + k] * W[std::size_t(k) * N + c];
  float* o = out + std::size_t(r) * ldo + c;
  float x = acc;
  if (b) x += b[c];
  if (beta != 0.0f) x += beta * *o;
  *o = x;
}
__global__ void __launch_bounds__(256) gemm_plain_nt(int M, int N, int K, const float* A, int lda, const float* W,
                                                     float* out, int ldo, const float* b, float beta) {
  const int r = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64;
  if (r >= M) return;
  const float* a = A + std::size_t(r) * lda;
  for (int c = 0; c < N; ++c) {
    const float* w = W + std::size_t(c) * K;
    float acc = 0.0f;
    for (int k = l; k < K; k += 64) acc += a[k] * w[k];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (l == 0) {
      float* p = out + std::size_t(r) * ldo + c;
      float x = acc;
      if (b) x += b[c];
      if (beta != 0.0f) x += beta * *p;
      *p = x;
    }
  }
}

}  // namespace

bool batch_invariant_gemms() { return enabled() && gemm_mode() == GemmMode::Native; }
void detail::set_cutlass_tile(int tile) { forced_tile() = tile; }
int detail::tf32_tile_count() { return 0; }
int detail::x3_tile_count() { return 0; }
void detail::set_tf32_tile(int) {}

bool linear_fused(View2D out, View2D in, const View2D& w, bool w_transposed, View1D b, Net beta) {
  if (!enabled() || !supported_mode() || !w.span_is_contiguous()) return false;
  const int M = out.extent(0), N = out.extent(1), K = in.extent(1);
  if (K % 4 == 0 && N % 4 == 0) {  // the main loop's shapes: unless an operand is laid out oddly
    if (!usable(in, w) || !vec_ok(out) || (b.data() && !vec_ok(b))) return false;
    const Plain epi{out.data(), b.data(), float(beta), N};
    if (w_transposed) launch<CM>("linear", M, N, K, rows(in), w, epi);
    else launch<RM>("linear_bwd", M, N, K, rows(in), w, epi);
    return true;
  }
  if (!fp32_mode()) return false;  // tiny heads (N=1 or K=1) run exact fp32 via fallback
  if (in.stride(1) != 1 || out.stride(1) != 1) return false;
  if (M == 0 || N == 0) return true;
  uint64_t id = 0;
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::beginParallelFor("linear_plain", 0, &id);
  const std::size_t n = std::size_t(M) * N;
  if (w_transposed)
    hipLaunchKernelGGL(gemm_plain_nt, dim3((M + 3) / 4), dim3(256), 0, ExecSpace().hip_stream(), M, N, K, in.data(),
                       int(in.stride(0)), w.data(), out.data(), int(out.stride(0)), b.data(), float(beta));
  else
    hipLaunchKernelGGL(gemm_plain_nn, dim3((n + 255) / 256), dim3(256), 0, ExecSpace().hip_stream(), M, N, K,
                       in.data(), int(in.stride(0)), w.data(), out.data(), int(out.stride(0)), b.data(), float(beta));
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::endParallelFor(id);
  return true;
}

bool silu_in_fused(View2D out, View2D pre, View2D in, const View2D& w, View1D b) {
  if (!usable(in, w) || !vec_ok(out) || (pre.data() && !vec_ok(pre)) || (b.data() && !vec_ok(b))) return false;
  launch<CM>("fused linear_silu", out.extent(0), out.extent(1), in.extent(1), rows(in), w,
             SiluFwd{out.data(), pre.data(), b.data(), int(out.extent(1)), fast_sigmoid()});
  return true;
}

bool silu_bwd_fused(View2D grad, View2D out_adj, const View2D& w, View2D pre) {
  if (!usable(out_adj, w) || !vec_ok(grad) || !vec_ok(pre)) return false;
  launch<RM>("fused silu_bwd", grad.extent(0), grad.extent(1), out_adj.extent(1), rows(out_adj), w,
             SiluBwd{pre.data(), grad.data(), int(grad.extent(1)), fast_sigmoid()});
  return true;
}

bool swiglu_in_fused(View2D pre, View2D h, View2D in, const View2D& w, View1D b) {
  if (!usable(in, w) || !vec_ok(pre) || (h.data() && !vec_ok(h)) || !vec_ok(b)) return false;
  launch<CM>("fused swiglu_in", pre.extent(0), pre.extent(1), in.extent(1), rows(in), w,
             SwigluFwd{pre.data(), h.data(), b.data(), int(pre.extent(1)), fast_sigmoid()});
  return true;
}

bool swiglu_bwd_fused(View2D pre_adj, View2D out_adj, const View2D& w_out, View2D pre) {
  if (!usable(out_adj, w_out) || !vec_ok(pre) || !vec_ok(pre_adj) || w_out.extent(1) % 4) return false;
  launch<RM>("fused swiglu_bwd", out_adj.extent(0), w_out.extent(1), out_adj.extent(1), rows(out_adj), w_out,
             SwigluBwd{pre.data(), pre_adj.data(), int(w_out.extent(1)), fast_sigmoid()});
  return true;
}

bool swiglu_bwd_deferred(Workspace& ws, View2D in_adj, View2D out_adj, View2D pre, const WeightRef& w_in,
                         const WeightRef& w_out, Net beta) {
  const int R = out_adj.extent(0), F = pre.extent(1) / 2;
  // Below some 50k rows (a 648-molecule water's edges) the one-pass epilogue
  // is faster: 20.7 against 21.0 ms there, 138.6 against 137.3 at 5184. The
  // two give the same bits, so the choice by size keeps batch invariance.
  if (R < 50000) return false;
  if (w_in.split || w_out.split || !usable(out_adj, w_out.v) || !vec_ok(pre) || !vec_ok(in_adj) ||
      !vec_ok(w_in.v) || F % 4 || int(w_out.extent(1)) != F || int(w_in.extent(0)) != 2 * F)
    return false;
  Workspace::Scope scope(ws);
  View2D h_adj = ws.tmp(R, F);
  if (!vec_ok(h_adj)) return false;
  const int N = in_adj.extent(1);
  launch<RM>("swiglu_bwd h_adj", R, F, out_adj.extent(1), rows(out_adj), w_out.v,
             Plain{h_adj.data(), nullptr, 0.0f, F});
  launch<RM>("swiglu_bwd in_adj", R, N, 2 * F, SwigluAdj{h_adj.data(), pre.data(), F, fast_sigmoid()}, w_in.v,
             Plain{in_adj.data(), nullptr, float(beta), N});
  return true;
}

bool rmsnorm_gemm_ready(const View2D& in, const View2D& w, const View1D& norm_w, const View1D& b) {
  return usable(in, w) && vec_ok(norm_w) && (!b.data() || vec_ok(b)) && w.extent(0) % 4 == 0 && w.extent(1) % 4 == 0;
}

bool linear_rmsnorm_fused(View2D out, View2D in, View1D inv_rms, View1D norm_w, const View2D& w, View1D b, Net beta) {
  if (!rmsnorm_gemm_ready(in, w, norm_w, b) || !vec_ok(out)) return false;
  const int M = out.extent(0), N = out.extent(1), K = in.extent(1);
  launch<CM>("fused rmsnorm_linear", M, N, K, RmsNormRows{in.data(), inv_rms.data(), norm_w.data(), K}, w,
             Plain{out.data(), b.data(), float(beta), N});
  return true;
}

bool swiglu_in_rmsnorm_fused(View2D pre, View2D h, View2D in, View1D inv_rms, View1D norm_w, const View2D& w,
                             View1D b) {
  if (!rmsnorm_gemm_ready(in, w, norm_w, b) || !vec_ok(pre) || (h.data() && !vec_ok(h)) || !b.data()) return false;
  const int M = pre.extent(0), N = pre.extent(1), K = in.extent(1);
  launch<CM>("fused rmsnorm_swiglu_in", M, N, K, RmsNormRows{in.data(), inv_rms.data(), norm_w.data(), K}, w,
             SwigluFwd{pre.data(), h.data(), b.data(), N, fast_sigmoid()});
  return true;
}

}  // namespace pet

#endif
