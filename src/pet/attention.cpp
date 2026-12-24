// Multi-head attention over each atom's tokens, forward and backward.
//
// Atom n has tk.count(n) tokens: its own (s = 0) and one per kept edge, rows of
// the token matrix (Tokens, ops.hpp); S, the most any atom has, sizes the
// per-slot values. Per head, query q attends to key k with weight
// softmax_k(scale * q.k + log cf_k), where cf is the key's smooth cutoff factor;
// a key with cf <= 0 (a slot past the atom's tokens, or an edge exactly at its
// cutoff) is left out, and a query on such an edge produces zero.
//
// Each pass runs a team per (atom, head), a thread per token. The team first
// copies the rows every thread reads -- the keys and values, or in the keys pass
// the queries and output adjoints -- into scratch, so they are read from global
// memory once and not by each thread; then each thread holds its own row and
// accumulator in registers, sized exactly by a compile-time head_dim (16, 32,
// 48, 64 and 80, the sizes the published models use; anything else takes a
// generic path sized kMaxHeadDim).
#include "ops.hpp"

#include "pet/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace pet {

namespace {

// Call f with head_dim as a compile-time constant, 0 meaning "generic".
template <class F>
void with_head_dim(int hd, F&& f) {
  switch (hd) {
    case 16: return f(std::integral_constant<int, 16>{});
    case 32: return f(std::integral_constant<int, 32>{});
    case 48: return f(std::integral_constant<int, 48>{});
    case 64: return f(std::integral_constant<int, 64>{});
    case 80: return f(std::integral_constant<int, 80>{});
    default: return f(std::integral_constant<int, 0>{});
  }
}

// Four consecutive values as one load: a head's slice of a row starts on a
// multiple of 4 (head_dim is, and so are the widths), in buffers the pool and
// the scratch align, so the load is one 16-byte instruction rather than four.
// The loops are limited by load instructions, not arithmetic, and the compiler
// cannot see the alignment to do this itself.
struct alignas(4 * sizeof(Net)) Net4 {
  Net v[4];
};
KOKKOS_INLINE_FUNCTION Net4 ld4(const Net* p) { return *reinterpret_cast<const Net4*>(p); }
// Between a row's two uses in the dK pass: read it again rather than keep it in
// registers.
KOKKOS_INLINE_FUNCTION void reread() { asm volatile("" ::: "memory"); }

constexpr Net kOff = -Net(1e30);  // the log cf of a key no query sees
KOKKOS_INLINE_FUNCTION bool off(Net lc) { return lc < -Net(1e29); }

// The passes hold several head-sized arrays per thread. On HIP, bounding the
// team at 256 threads lets the compiler give each thread the registers for them:
// under the default bound of 1024 an MI250X GCD caps a thread at 128 and they
// spill (a pet-mols-s relaxation step 1.9x slower). On CUDA the same bound lets
// nvcc spend registers that occupancy needs more.
#if defined(KOKKOS_ENABLE_HIP)
using AttnPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 1>,
                                      Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
#else
using AttnPolicy = TeamPolicy;
#endif
using Member = AttnPolicy::member_type;

// A team per (atom, head), whole warps (wavefronts) enough for its S tokens, and
// `values` Nets of scratch: fast scratch where they fit, else global (level 1).
struct Teams {
  AttnPolicy policy;
  int level;
  std::size_t bytes;
};
Teams teams(int N, int H, int S, std::size_t values) {
  const std::size_t bytes = sizeof(Net) * values + 16;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  const int T = std::min(256, (S + kLanes - 1) / kLanes * kLanes);
#else
  const int T = 1;
#endif
  const int level = bytes <= std::size_t(AttnPolicy::scratch_size_max(0)) ? 0 : 1;
  return {AttnPolicy(N * H, T).set_scratch_size(level, Kokkos::PerTeam(bytes)), level, bytes};
}
KOKKOS_INLINE_FUNCTION Net* scratch(const Member& m, int level, std::size_t bytes) {
  return (Net*) m.team_scratch(level).get_shmem_aligned(bytes - 16, 16);
}

// Atom n's tokens' columns [col, col+hd) of src into dst [S][hd], the slots
// past its count zero.
template <int HD>
KOKKOS_INLINE_FUNCTION void stage(const Member& m, Net* dst, const View2D& src, const Tokens& tk, int n, int S,
                                  int col, int hd) {
  const int cnt = tk.count(n);
  if constexpr (HD > 0 && HD % 4 == 0) {
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S * (HD / 4)), [&](int t) {
      const int r = t / (HD / 4), c = (t % (HD / 4)) * 4;
      *reinterpret_cast<Net4*>(dst + r * HD + c) = r < cnt ? ld4(&src(tk.row(n, r), col + c)) : Net4{};
    });
  } else {
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S * hd), [&](int t) {
      const int r = t / hd;
      dst[t] = r < cnt ? src(tk.row(n, r), col + t % hd) : Net(0);
    });
  }
}
// A thread's own slice of a row into registers.
template <int HD>
KOKKOS_INLINE_FUNCTION void load_row(Net* reg, const Net* row, int nd) {
  if constexpr (HD > 0 && HD % 4 == 0) {
    for (int d = 0; d < HD; d += 4) {
      const Net4 x = ld4(row + d);
      for (int j = 0; j < 4; ++j) reg[d + j] = x.v[j];
    }
  } else {
    for (int d = 0; d < nd; ++d) reg[d] = row[d];
  }
}
// Each token's log cf, kOff for a key no query sees.
KOKKOS_INLINE_FUNCTION void stage_log_cf(const Member& m, Net* dst, const View2D& cf_seq, int n, int S) {
  Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S), [&](int r) {
    const Net cf = cf_seq(n, r);
    dst[r] = cf > Net(0) ? fast_log(cf) : kOff;
  });
}

// row . reg over a head's slice: row (in memory) four at a time where head_dim
// allows, reg a thread's own registers.
template <int HD>
KOKKOS_INLINE_FUNCTION Net dot_row(const Net* row, const Net* reg, int nd) {
  Net s = Net(0);
  if constexpr (HD > 0 && HD % 4 == 0) {
    for (int d = 0; d < HD; d += 4) {
      const Net4 x = ld4(row + d);
      s += x.v[0] * reg[d] + x.v[1] * reg[d + 1] + x.v[2] * reg[d + 2] + x.v[3] * reg[d + 3];
    }
  } else {
    for (int d = 0; d < nd; ++d) s += row[d] * reg[d];
  }
  return s;
}
// acc = acc * c + p * row, over a head's slice.
template <int HD>
KOKKOS_INLINE_FUNCTION void axpby_row(Net* acc, Net c, Net p, const Net* row, int nd) {
  if constexpr (HD > 0 && HD % 4 == 0) {
    for (int d = 0; d < HD; d += 4) {
      const Net4 x = ld4(row + d);
      for (int j = 0; j < 4; ++j) acc[d + j] = acc[d + j] * c + p * x.v[j];
    }
  } else {
    for (int d = 0; d < nd; ++d) acc[d] = acc[d] * c + p * row[d];
  }
}

// Where a pass reads the rows its threads share. On CUDA a team per (atom,
// head) copies them into scratch first (staged), so each is read from global
// memory once rather than by every thread: on an RTX 4080 the passes 15-35%
// faster. An MI250X CU has 64 KiB of LDS, which holds six such teams of one
// wavefront -- too few -- so there (and on the host) a flat range of threads
// reads them through L1 instead.
#if defined(KOKKOS_ENABLE_CUDA)
constexpr bool kStaged = true;
#else
constexpr bool kStaged = false;
#endif
#if defined(KOKKOS_ENABLE_HIP)
using FlatPolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<256, 1>,
                                       Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
#else
using FlatPolicy = RangePolicy;
#endif

// A head's slice of an atom's tokens: consecutive rows in scratch, or in the
// token matrix its own row and then its edges'.
struct Rows {
  const Net *own, *edges;
  std::size_t stride;
  KOKKOS_INLINE_FUNCTION const Net* operator()(int r) const { return r == 0 ? own : edges + (r - 1) * stride; }
};
KOKKOS_INLINE_FUNCTION Rows staged(const Net* base, int stride) { return {base, base + stride, std::size_t(stride)}; }
KOKKOS_INLINE_FUNCTION Rows rows(const View2D& v, const Tokens& tk, int n, int col) {
  const std::size_t ld = v.stride(0);
  return {v.data() + n * ld + col, v.data() + (tk.N + tk.off(n)) * ld + col, ld};
}
// Each key's log cf: staged, or from the cutoff factors.
struct LogCf {
  const Net* staged;
  const Net* cf;
  KOKKOS_INLINE_FUNCTION Net operator()(int k) const {
    if (staged) return staged[k];
    return cf[k] > Net(0) ? fast_log(cf[k]) : kOff;
  }
};

// Runs pass f over every (atom, head, token): staged teams, or a flat range.
template <class F>
void launch(const char* name, F f, int N, int H, int S, std::size_t scratch_values) {
  if constexpr (kStaged) {
    const Teams t = teams(N, H, S, scratch_values);
    f.level = t.level, f.bytes = t.bytes;
    Kokkos::parallel_for(name, t.policy, f);
  } else {
    Kokkos::parallel_for(name, FlatPolicy(0, N * H * S), f);
  }
}

// The forward: online softmax, one pass over the keys. Saves the output
// (key:merged) and each query's running max and 1/sum (key:ml) when `save`.
template <int HD>
struct Forward {
  View2D qkv, cf_seq, merged, ml;
  Tokens tk;
  int S, H, hd;
  Net sc;
  bool save;
  int level = 0;
  std::size_t bytes = 0;
  bool smooth = false;

  KOKKOS_INLINE_FUNCTION void token(int n, int h, int sq, Rows K, Rows V, LogCf lcf) const {
    constexpr int CAP = HD > 0 ? HD : kMaxHeadDim;
    const int nd = HD > 0 ? HD : hd, qo = h * hd, cnt = tk.count(n);
    const int si = (n * H + h) * S + sq;
    if (sq >= cnt) {  // a slot past the atom's tokens: no row
      if (save) ml(si, 0) = kOff, ml(si, 1) = Net(0);
      return;
    }
    const int row_q = tk.row(n, sq);
    if (sq > 0 && off(lcf(sq))) {  // a query on an edge at its cutoff
      for (int d = 0; d < nd; ++d) merged(row_q, qo + d) = Net(0);
      if (save) ml(si, 0) = kOff, ml(si, 1) = Net(0);
      return;
    }
    Net q[CAP], acc[CAP];
    load_row<HD>(q, &qkv(row_q, qo), nd);
    for (int d = 0; d < nd; ++d) acc[d] = Net(0);
    Net mx = kOff, l = Net(0);
    for (int k = 0; k < cnt; ++k) {
      const Net lc = smooth && k == sq ? Net(0) : lcf(k);
      if (off(lc)) continue;
      const Net s = dot_row<HD>(K(k), q, nd) * sc + lc;
      const Net nm = s > mx ? s : mx;
      const Net c = fast_exp(mx - nm), p = fast_exp(s - nm);
      l = l * c + p;
      axpby_row<HD>(acc, c, p, V(k), nd);
      mx = nm;
    }
    const Net invl = l > Net(0) ? Net(1) / l : Net(0);
    for (int d = 0; d < nd; ++d) merged(row_q, qo + d) = acc[d] * invl;
    if (save) ml(si, 0) = mx, ml(si, 1) = invl;
  }
  KOKKOS_INLINE_FUNCTION void operator()(const Member& m) const {
    const int n = m.league_rank() / H, h = m.league_rank() % H, nd = HD > 0 ? HD : hd, D = H * hd;
    Net* sk = scratch(m, level, bytes);
    Net* sv = sk + S * nd;
    Net* slc = sv + S * nd;
    stage<HD>(m, sk, qkv, tk, n, S, D + h * hd, nd);
    stage<HD>(m, sv, qkv, tk, n, S, 2 * D + h * hd, nd);
    stage_log_cf(m, slc, cf_seq, n, S);
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S), [&](int sq) {
      token(n, h, sq, staged(sk, nd), staged(sv, nd), LogCf{slc, nullptr});
    });
  }
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const int sq = i % S, h = (i / S) % H, n = i / (S * H), D = H * hd;
    token(n, h, sq, rows(qkv, tk, n, D + h * hd), rows(qkv, tk, n, 2 * D + h * hd), LogCf{nullptr, &cf_seq(n, 0)});
  }
};

#if defined(KOKKOS_ENABLE_HIP) && !defined(PET_KOKKOS_FP64) &&                                     \
    (defined(KOKKOS_ARCH_AMD_GFX908) || defined(KOKKOS_ARCH_AMD_GFX90A) || defined(KOKKOS_ARCH_AMD_GFX940) || \
     defined(KOKKOS_ARCH_AMD_GFX942) || defined(KOKKOS_ARCH_AMD_GFX942_APU))
#define PET_MFMA 1
// On AMD's CDNA GPUs the per-(atom, head) products run on the fp32 matrix cores
// (v_mfma_f32_16x16x4f32, exact fp32 products): one wavefront per (atom, head,
// block of 16 tokens). On an MI250X GCD this halves attention's time
// (pet-mols-s 2592 water 101 -> 82 ms; tested on gfx90a only). The
// instruction's lanes, measured on a GCD:
//   A [16][4]: A[i][k] in lane i + 16k;   B [4][16]: B[k][j] in lane j + 16k;
//   D [16][16]: D[i][j] in lane j + 16(i/4), register i%4.
// Lane l is (c, g) = (l%16, l/16). A product's four k-slots may take any four
// of the summed index as long as A and B agree, so in a dot over the head a
// lane's slot g walks its own contiguous slice [g W, g W + W), W = head_dim/4.
// Scores are formed transposed, S^T = K Q^T, so lane (c, g) holds query c
// against keys 4g + r: the softmax weights it ends with are then exactly its
// B operand for O^T = V^T P^T, and no shuffle or LDS sits between the two.
namespace mfma {

typedef float f4 __attribute__((ext_vector_type(4)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
__device__ inline f4 mma(float a, float b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, c, 0, 0, 0); }
__device__ inline h4 to_h4(const float* p) {
  return h4{static_cast<_Float16>(p[0]), static_cast<_Float16>(p[1]), static_cast<_Float16>(p[2]),
            static_cast<_Float16>(p[3])};
}
__device__ inline f4 mma16(h4 a, h4 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0); }
__device__ inline float max16(float x) {  // over the lanes with this c (g = 0..3)
  x = fmaxf(x, __shfl_xor(x, 16));
  return fmaxf(x, __shfl_xor(x, 32));
}
__device__ inline float sum16(float x) {
  x += __shfl_xor(x, 16);
  return x + __shfl_xor(x, 32);
}

// A block's atom: its token count and each slot's row (Tokens) -- in the token
// matrix (grow), or in a chunk's of the atoms from n0 on (row): their own rows
// first, then their edges', so edge k is row eb + k (eb = n1 - n0 - off[n0]).
// Unchunked, n0 = 0 and eb = N, and the two agree.
struct Atom {
  const int* off;
  int N, n, cnt, n0, eb;
  __device__ Atom(const int* o, int N_, int n_, int n0_, int eb_)  // eb is negative past the first run
      : off(o), N(N_), n(n_), cnt(o[n_ + 1] - o[n_] + 1), n0(n0_), eb(eb_) {}
  __device__ Atom(const int* o, int N_, int n_) : Atom(o, N_, n_, 0, N_) {}
  __device__ size_t row(int s) const { return s == 0 ? size_t(n - n0) : size_t(eb + off[n] + s - 1); }
  __device__ size_t grow(int s) const { return s == 0 ? size_t(n) : size_t(N + off[n] + s - 1); }
};
// A head's slice of an atom's tokens in a row-major token matrix (the chunk's,
// or the whole's when `whole`), the slots past its tokens reading zero.
struct Slice {
  const float* p;
  int ld;
  Atom a;
  bool whole = false;
  __device__ size_t row(int r) const { return whole ? a.grow(r) : a.row(r); }
  __device__ float at(int r, int d) const { return r < a.cnt ? p[row(r) * ld + d] : 0.0f; }
  template <int W>
  __device__ void chunk(int r, int d0, float* out) const {
    if (r >= a.cnt) {
      for (int j = 0; j < W; ++j) out[j] = 0.0f;
      return;
    }
    const float* q = p + row(r) * ld + d0;
    for (int j = 0; j < W; j += 4) {
      const float4 x = *reinterpret_cast<const float4*>(q + j);
      out[j] = x.x, out[j + 1] = x.y, out[j + 2] = x.z, out[j + 3] = x.w;
    }
  }
};
__device__ inline float log_cf(const float* cf, int j, int S) {
  if (j >= S) return -1e30f;
  const float c = cf[j];
  return c > 0.0f ? __logf(c) : -1e30f;
}

// A wavefront per (atom, head, 16-token block): blockIdx.x = (n H + h) NB + I,
// NB = ceil(S / 16) blocks an atom at most. A wave holds its own block's rows
// and streams the other side's blocks past, so it holds one block's arrays, not
// the atom's: on an MI250X GCD the backward held 246 registers a lane with three
// blocks (two waves a SIMD), latency-bound at 3.7 ms a pet-mad-s layer (5184
// water) against an MFMA bound of 0.4. Each output still sums the streamed
// blocks in the same order with the same instructions as when one wave held
// them all, so the bits are those of that kernel.
struct Block {
  int n, h, I;
  __device__ Block(int H, int NB) {
    const int b = blockIdx.x;
    I = b % NB, h = (b / NB) % H, n = b / NB / H;
  }
};

// A streamed 16-token block's slice, staged in the wave's LDS (the backward's)
// so the lanes can read it transposed -- lane (c, g) wants rows 4g..4g+3 at column 16t + c as an
// MFMA B operand -- from one coalesced load of its rows, rather than as single-
// float global loads (which kept the memory pipeline 98% busy at a fraction of
// the HBM bandwidth). Rows HD + 4 apart: a half-wave's transposed read then
// covers the 32 banks once.
template <int HD>
struct Stage {
  static constexpr int W = HD / 4, RS = HD + 4;
  float* p;
  // Rows 16B + c of the slice (zeros past the atom's tokens), as this lane holds
  // them for the row-layout operand: x[0..W) = row 16B + c, dims gW..gW+W.
  __device__ void put(const float* x, int c, int g) const {
    for (int j = 0; j < W; j += 4)
      *reinterpret_cast<float4*>(p + c * RS + g * W + j) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
  }
  // Row 4g + r, column 16t + c.
  __device__ float at(int r, int col) const { return p[r * RS + col]; }
};

// The forward: lane c of the wave's query block keeps its query's slice, and
// the key blocks stream past once, with a running max and sum (online softmax).
// Each block's keys, values and cutoff factors are loaded while the previous
// block is worked on. (Staging the values in LDS, as the backward does its
// transposed operands, was slower here: 3.1 against 2.9 ms a pet-mad-s
// evaluation at 5184 water.)
template <int HD, bool FP16 = false>
__global__ void __launch_bounds__(64) forward(const float* qkv, int ldq, const int* off, int N, int n0, int eb,
                                              const float* cf_seq, int ldc, float* merged, int ldm, float* ml, int S,
                                              int H, float sc, int save) {
  constexpr int W = HD / 4, DT = HD / 16;
  const int NB = (S + 15) / 16;
  const Block bk(H, NB);
  const int n = n0 + bk.n, h = bk.h, I = bk.I, l = threadIdx.x, c = l % 16, g = l / 16, D = H * HD;
  const Atom at(off, N, n, n0, eb);
  const int nb = (at.cnt + 15) / 16, i = 16 * I + c;
  float* mlq = save ? ml + 2 * ((size_t) (n * H + h) * S + i) : nullptr;
  if (I >= nb) {  // slots past the atom's tokens: no rows
    if (save && g == 0 && i < S) mlq[0] = -1e30f, mlq[1] = 0.0f;
    return;
  }
  const Slice Q{qkv + h * HD, ldq, at}, K{qkv + D + h * HD, ldq, at}, V{qkv + 2 * D + h * HD, ldq, at};
  const float* cf = cf_seq + (size_t) n * ldc;
  float q[W], mx = -1e30f, sum = 0.0f;
  f4 acc[DT];
  float kn[W], vn[DT][4], lcn;
  auto fetch = [&](int J) {  // key block J: lane c's key slice, the values it multiplies, key 16J + c's log cf
    K.chunk<W>(16 * J + c, g * W, kn);
    for (int r = 0; r < 4; ++r)
      for (int t = 0; t < DT; ++t) vn[t][r] = V.at(16 * J + 4 * g + r, 16 * t + c);
    lcn = log_cf(cf, 16 * J + c, S);
  };
  Q.chunk<W>(i, g * W, q);
  fetch(0);
  for (int t = 0; t < DT; ++t) acc[t] = f4{0, 0, 0, 0};
  for (int J = 0; J < nb; ++J) {
    float k[W], v[DT][4], lc[4];
    for (int t = 0; t < W; ++t) k[t] = kn[t];
    for (int t = 0; t < DT; ++t)
      for (int r = 0; r < 4; ++r) v[t][r] = vn[t][r];
    const float lcc = lcn;
    if (J + 1 < nb) fetch(J + 1);
    for (int r = 0; r < 4; ++r) lc[r] = __shfl(lcc, 4 * g + r);
    f4 s = {0, 0, 0, 0};
    if constexpr (FP16) {
      for (int t = 0; t < W; t += 4) s = mma16(to_h4(k + t), to_h4(q + t), s);
    } else {
      for (int t = 0; t < W; ++t) s = mma(k[t], q[t], s);  // s[r]: query i, key 16J + 4g + r
    }
    float x[4], bm = -1e30f;
    for (int r = 0; r < 4; ++r) {
      x[r] = lc[r] > -1e29f ? s[r] * sc + lc[r] : -1e30f;
      bm = fmaxf(bm, x[r]);
    }
    const float nm = fmaxf(mx, max16(bm));
    const float alpha = __expf(mx - nm);
    float p[4];
    for (int r = 0; r < 4; ++r) p[r] = lc[r] > -1e29f ? __expf(x[r] - nm) : 0.0f;
    sum = sum * alpha + p[0] + p[1] + p[2] + p[3];
    mx = nm;
    if constexpr (FP16) {
      const h4 ph = to_h4(p);
      for (int t = 0; t < DT; ++t) {
        acc[t] *= alpha;
        acc[t] = mma16(to_h4(v[t]), ph, acc[t]);
      }
    } else {
      for (int t = 0; t < DT; ++t) {
        acc[t] *= alpha;
        for (int r = 0; r < 4; ++r) acc[t] = mma(v[t][r], p[r], acc[t]);
      }
    }
  }
  const float tot = sum16(sum);
  if (i >= S) return;
  if (i >= at.cnt) {  // a slot past the atom's tokens: no row
    if (save && g == 0) mlq[0] = -1e30f, mlq[1] = 0.0f;
    return;
  }
  const bool live = i == 0 || cf[i] > 0.0f;  // else an edge at its cutoff: zero out
  const float invl = live && tot > 0.0f ? 1.0f / tot : 0.0f;
  float* o = merged + at.grow(i) * ldm + h * HD;  // the whole's rows: the backward reads them
  for (int t = 0; t < DT; ++t)  // acc[t][r]: query i, dim 16t + 4g + r
    *reinterpret_cast<float4*>(o + 16 * t + 4 * g) =
        make_float4(acc[t][0] * invl, acc[t][1] * invl, acc[t][2] * invl, acc[t][3] * invl);
  if (save && g == 0) mlq[0] = live ? mx : -1e30f, mlq[1] = invl;
}

// Dq = dO . O of query 16I + c, in every lane with that c, from the lanes'
// slices of its dO and O rows.
template <int W>
__device__ inline float dq_of(const float* go, const float* oo) {
  float dq = 0.0f;
  for (int t = 0; t < W; ++t) dq += go[t] * oo[t];
  return sum16(dq);
}

// The backward, with A = the weights recomputed from the saved max and 1/sum,
// dP = dO V^T and dS = A (dP - Dq). blockIdx.x = ((n H + h) NB + B) 2 + side:
//   side 0, queries (lane c query 16B + c, key blocks streamed): S^T and dP^T,
//     dQ^T += K^T dS^T;
//   side 1, keys (lane c key 16B + c, query blocks streamed): S and dP,
//     dK^T += Q^T dS, dV^T += dO^T A, and the key's dS summed over queries.
// qkv, dmerged and qkv_adj are a chunk's rows (Atom::row), merged the whole's.
template <int HD, bool FP16 = false>
__global__ void __launch_bounds__(64) backward(const float* qkv, int ldq, const int* off, int N, int n0, int eb,
                                               const float* dmerged, const float* merged, int ldm, const float* ml,
                                               const float* cf_seq, int ldc, float* qkv_adj, int lda, float* cfh,
                                               int S, int H, float sc) {
  constexpr int W = HD / 4, DT = HD / 16, RS = Stage<HD>::RS;
  __shared__ float lds[2 * 16 * RS];
  const int NB = (S + 15) / 16, side = blockIdx.x % 2;
  const int B = (blockIdx.x / 2) % NB, h = (blockIdx.x / 2 / NB) % H, n = n0 + blockIdx.x / 2 / NB / H;
  const int l = threadIdx.x, c = l % 16, g = l / 16, D = H * HD;
  const Atom at(off, N, n, n0, eb);
  const int nb = (at.cnt + 15) / 16;
  const Slice Q{qkv + h * HD, ldq, at}, K{qkv + D + h * HD, ldq, at}, V{qkv + 2 * D + h * HD, ldq, at};
  const Slice G{dmerged + h * HD, ldm, at}, O{merged + h * HD, ldm, at, true};
  const float* cf = cf_seq + (size_t) n * ldc;
  const float* mls = ml + 2 * (size_t) (n * H + h) * S;

  if (side == 0) {  // queries
    const Stage<HD> Ks{lds};
    const int I = B, i = 16 * I + c;
    if (I >= nb) return;
    float q[W], go[W], oo[W], kn[W], vn[W], lcn;
    f4 acc[DT];
    Q.chunk<W>(i, g * W, q);
    G.chunk<W>(i, g * W, go);
    O.chunk<W>(i, g * W, oo);
    K.chunk<W>(c, g * W, kn);  // key block 0, loaded with the query's own rows
    V.chunk<W>(c, g * W, vn);
    lcn = log_cf(cf, c, S);
    const float dqi = dq_of<W>(go, oo);
    const float mi = i < S ? mls[2 * i] : -1e30f, li = i < S ? mls[2 * i + 1] : 0.0f;
    for (int t = 0; t < DT; ++t) acc[t] = f4{0, 0, 0, 0};
    for (int J = 0; J < nb; ++J) {
      float k[W], v[W], lc[4];
      for (int t = 0; t < W; ++t) k[t] = kn[t], v[t] = vn[t];
      const float lcc = lcn;  // key 16J + c's
      if (J + 1 < nb) {  // the next block's rows while this one is worked on
        K.chunk<W>(16 * (J + 1) + c, g * W, kn);
        V.chunk<W>(16 * (J + 1) + c, g * W, vn);
        lcn = log_cf(cf, 16 * (J + 1) + c, S);
      }
      for (int r = 0; r < 4; ++r) lc[r] = __shfl(lcc, 4 * g + r);
      __syncthreads();
      Ks.put(k, c, g);
      __syncthreads();
      f4 s = {0, 0, 0, 0}, dp = {0, 0, 0, 0};
      if constexpr (FP16) {
        for (int t = 0; t < W; t += 4)
          s = mma16(to_h4(k + t), to_h4(q + t), s), dp = mma16(to_h4(v + t), to_h4(go + t), dp);
      } else {
        for (int t = 0; t < W; ++t) s = mma(k[t], q[t], s), dp = mma(v[t], go[t], dp);
      }
      float ds[4];
      for (int r = 0; r < 4; ++r) {  // query i, key 16J + 4g + r
        const float a = li > 0.0f && lc[r] > -1e29f ? __expf(s[r] * sc + lc[r] - mi) * li : 0.0f;
        ds[r] = a * (dp[r] - dqi);
      }
      if constexpr (FP16) {
        const h4 dsh = to_h4(ds);
        for (int t = 0; t < DT; ++t) {
          const int col = 16 * t + c;
          const h4 kh = h4{static_cast<_Float16>(Ks.at(4 * g + 0, col)), static_cast<_Float16>(Ks.at(4 * g + 1, col)),
                           static_cast<_Float16>(Ks.at(4 * g + 2, col)), static_cast<_Float16>(Ks.at(4 * g + 3, col))};
          acc[t] = mma16(kh, dsh, acc[t]);
        }
      } else {
        for (int t = 0; t < DT; ++t)
          for (int r = 0; r < 4; ++r) acc[t] = mma(Ks.at(4 * g + r, 16 * t + c), ds[r], acc[t]);
      }
    }
    if (i >= at.cnt) return;
    float* o = qkv_adj + at.row(i) * lda + h * HD;
    for (int t = 0; t < DT; ++t)
      *reinterpret_cast<float4*>(o + 16 * t + 4 * g) =
          make_float4(acc[t][0] * sc, acc[t][1] * sc, acc[t][2] * sc, acc[t][3] * sc);
    return;
  }

  // keys
  const Stage<HD> Qs{lds}, Gs{lds + 16 * RS};
  const int J = B, j = 16 * J + c;
  if (J >= nb) {  // slots past the atom's tokens: no rows, no cf share
    if (g == 0 && j < S) cfh[(size_t) (n * S + j) * H + h] = 0.0f;
    return;
  }
  float k[W], v[W], cfa = 0.0f;
  f4 dk[DT], dv[DT];
  K.chunk<W>(j, g * W, k);
  V.chunk<W>(j, g * W, v);
  const float lcj = log_cf(cf, j, S);
  for (int t = 0; t < DT; ++t) dk[t] = dv[t] = f4{0, 0, 0, 0};
  float qn[W], gn[W], on[W], mcn, licn;
  auto fetch = [&](int I) {  // query block I's rows, and each query's max and 1/sum
    const int ic = 16 * I + c;
    Q.chunk<W>(ic, g * W, qn);
    G.chunk<W>(ic, g * W, gn);
    O.chunk<W>(ic, g * W, on);
    mcn = ic < S ? mls[2 * ic] : -1e30f, licn = ic < S ? mls[2 * ic + 1] : 0.0f;
  };
  fetch(0);
  for (int I = 0; I < nb; ++I) {
    float q[W], go[W], oo[W], mi[4], li[4], dqi[4];
    for (int t = 0; t < W; ++t) q[t] = qn[t], go[t] = gn[t], oo[t] = on[t];
    const float mc = mcn, lic = licn;
    if (I + 1 < nb) fetch(I + 1);  // the next block's while this one is worked on
    const float dq = dq_of<W>(go, oo);  // query 16I + c's
    for (int r = 0; r < 4; ++r) {  // query 16I + 4g + r's
      mi[r] = __shfl(mc, 4 * g + r), li[r] = __shfl(lic, 4 * g + r);
      dqi[r] = __shfl(dq, 4 * g + r);
    }
    __syncthreads();
    Qs.put(q, c, g);
    Gs.put(go, c, g);
    __syncthreads();
    f4 s = {0, 0, 0, 0}, dp = {0, 0, 0, 0};
    if constexpr (FP16) {
      for (int t = 0; t < W; t += 4)
        s = mma16(to_h4(q + t), to_h4(k + t), s), dp = mma16(to_h4(go + t), to_h4(v + t), dp);
    } else {
      for (int t = 0; t < W; ++t) s = mma(q[t], k[t], s), dp = mma(go[t], v[t], dp);
    }
    float a[4], ds[4];
    for (int r = 0; r < 4; ++r) {  // query 16I + 4g + r, key j
      a[r] = li[r] > 0.0f && lcj > -1e29f ? __expf(s[r] * sc + lcj - mi[r]) * li[r] : 0.0f;
      ds[r] = a[r] * (dp[r] - dqi[r]);
      cfa += ds[r];
    }
    if constexpr (FP16) {
      const h4 dsh = to_h4(ds), ah = to_h4(a);
      for (int t = 0; t < DT; ++t) {
        const int col = 16 * t + c;
        const h4 qh = h4{static_cast<_Float16>(Qs.at(4 * g + 0, col)), static_cast<_Float16>(Qs.at(4 * g + 1, col)),
                         static_cast<_Float16>(Qs.at(4 * g + 2, col)), static_cast<_Float16>(Qs.at(4 * g + 3, col))};
        const h4 gh = h4{static_cast<_Float16>(Gs.at(4 * g + 0, col)), static_cast<_Float16>(Gs.at(4 * g + 1, col)),
                         static_cast<_Float16>(Gs.at(4 * g + 2, col)), static_cast<_Float16>(Gs.at(4 * g + 3, col))};
        dk[t] = mma16(qh, dsh, dk[t]);
        dv[t] = mma16(gh, ah, dv[t]);
      }
    } else {
      for (int t = 0; t < DT; ++t)
        for (int r = 0; r < 4; ++r) {
          dk[t] = mma(Qs.at(4 * g + r, 16 * t + c), ds[r], dk[t]);
          dv[t] = mma(Gs.at(4 * g + r, 16 * t + c), a[r], dv[t]);
        }
    }
  }
  const float cft = sum16(cfa);
  if (j >= S) return;
  if (j >= at.cnt) {  // no row; its cf share is zero
    if (g == 0) cfh[(size_t) (n * S + j) * H + h] = 0.0f;
    return;
  }
  float* o = qkv_adj + at.row(j) * lda + D + h * HD;
  for (int t = 0; t < DT; ++t) {  // dk[t][r]: key j, dim 16t + 4g + r
    *reinterpret_cast<float4*>(o + 16 * t + 4 * g) =
        make_float4(dk[t][0] * sc, dk[t][1] * sc, dk[t][2] * sc, dk[t][3] * sc);
    *reinterpret_cast<float4*>(o + D + 16 * t + 4 * g) = make_float4(dv[t][0], dv[t][1], dv[t][2], dv[t][3]);
  }
  if (g == 0) cfh[(size_t) (n * S + j) * H + h] = cft;
}

// Calls f with the number of 16-token blocks as a compile-time constant, for
// as many as the tangent kernels' register arrays hold (blocks x head_dim <= 256);
// false when there are more, for the general kernels. It is the batch's most;
// a block skips the blocks past its own atom's tokens.
template <int HD, class F>
bool with_blocks(int S, F&& f) {
  const int nb = (S + 15) / 16;
  bool done = false;
  auto try_nb = [&](auto c) {
    constexpr int NB = decltype(c)::value;
    if constexpr (NB * HD <= 256)
      if (nb == NB) f(c), done = true;
  };
  try_nb(std::integral_constant<int, 1>{}), try_nb(std::integral_constant<int, 2>{});
  try_nb(std::integral_constant<int, 3>{}), try_nb(std::integral_constant<int, 4>{});
  try_nb(std::integral_constant<int, 5>{}), try_nb(std::integral_constant<int, 6>{});
  try_nb(std::integral_constant<int, 7>{}), try_nb(std::integral_constant<int, 8>{});
  return done;
}

// ---- tangents, for the Hessian-vector product (hvp.cpp) ---------------------------
//
// Per (tangent, atom, head), from the forward's saved max m and 1/sum (so a
// weight is p = exp(s - m) / sum outright) and output O, with s' = sc (q'.k +
// q.k') + cf'/cf and p' = p (s' - pbar), pbar = sum_j p s':
//   forward:  o' = sum_j p s' v - pbar o + sum_j p v'
//   backward: dS = p (dP - Dq), dS' = p' (dP - Dq) + p (dP' - Dq'), dP' = dO' V^T
//     + dO V'^T, Dq' = dO'.o + dO.o';
//     queries: dQ' = sc (dS' K + dS K');
//     keys:    dK' = sc (dS'^T Q + dS^T Q'), dV' = p'^T dO + p^T dO', and the key's
//              dS and dS' summed over queries, for the cf adjoint's tangent.
// Tangent t's rows of a [K T, w] buffer are t T + the primal's. The lanes as in
// the passes above; the tangents' extra arrays halve the blocks a kernel holds.

template <int HD>
struct TanRows {  // a tangent's slices: tangent t's rows of a [K T, ld] buffer
  __device__ static Slice of(const float* p, size_t t, int T, int ld, int col, Atom a) {
    return Slice{p + t * size_t(T) * ld + col, ld, a};
  }
};

template <int HD, int NB>
__global__ void __launch_bounds__(64) tan_forward(const float* qkv, const float* qkv_t, int ldq, const int* off, int N,
                                                  int T, const float* merged, int ldm, const float* ml,
                                                  const float* cf_seq, const float* cf_t, int ldc, float* merged_t,
                                                  int ldmt, float* pbar, int S, int H, float sc) {
  constexpr int W = HD / 4, DT = HD / 16;
  const int b = blockIdx.x, h = b % H, n = (b / H) % N, tg = b / (H * N);
  const int l = threadIdx.x, c = l % 16, g = l / 16, D = H * HD;
  const Atom at(off, N, n);
  const Slice Q{qkv + h * HD, ldq, at}, K{qkv + D + h * HD, ldq, at}, V{qkv + 2 * D + h * HD, ldq, at};
  const Slice Qt = TanRows<HD>::of(qkv_t, tg, T, ldq, h * HD, at), Kt = TanRows<HD>::of(qkv_t, tg, T, ldq, D + h * HD, at),
              Vt = TanRows<HD>::of(qkv_t, tg, T, ldq, 2 * D + h * HD, at);
  const Slice O{merged + h * HD, ldm, at};
  const int nb = (at.cnt + 15) / 16;
  const float* cf = cf_seq + (size_t) n * ldc;
  const float* cft = cf_t + ((size_t) tg * N + n) * ldc;
  const float* mls = ml + 2 * (size_t) (n * H + h) * S;
  float q[NB][W], qt[NB][W], mi[NB], li[NB], ps[NB];
  f4 a1[NB][DT], a2[NB][DT];
  for (int I = 0; I < NB; ++I) {
    const int i = 16 * I + c;
    Q.chunk<W>(i, g * W, q[I]);
    Qt.chunk<W>(i, g * W, qt[I]);
    mi[I] = i < S ? mls[2 * i] : -1e30f, li[I] = i < S ? mls[2 * i + 1] : 0.0f, ps[I] = 0.0f;
    for (int u = 0; u < DT; ++u) a1[I][u] = a2[I][u] = f4{0, 0, 0, 0};
  }
  for (int J = 0; J < NB; ++J) {
    if (J >= nb) break;
    float k[W], kt[W], v[DT][4], vt[DT][4], lc[4], bt[4];
    K.chunk<W>(16 * J + c, g * W, k);
    Kt.chunk<W>(16 * J + c, g * W, kt);
    for (int r = 0; r < 4; ++r) {
      const int j = 16 * J + 4 * g + r;
      lc[r] = log_cf(cf, j, S);
      bt[r] = lc[r] > -1e29f ? cft[j] / cf[j] : 0.0f;
      for (int u = 0; u < DT; ++u) v[u][r] = V.at(j, 16 * u + c), vt[u][r] = Vt.at(j, 16 * u + c);
    }
    for (int I = 0; I < NB; ++I) {
      if (I >= nb) continue;
      f4 s = {0, 0, 0, 0}, st = {0, 0, 0, 0};
      for (int w = 0; w < W; ++w) {
        s = mma(k[w], q[I][w], s);  // s[r]: query 16I + c, key 16J + 4g + r
        st = mma(k[w], qt[I][w], st);
        st = mma(kt[w], q[I][w], st);
      }
      float p[4], pst[4];
      for (int r = 0; r < 4; ++r) {
        p[r] = li[I] > 0.0f && lc[r] > -1e29f ? __expf(s[r] * sc + lc[r] - mi[I]) * li[I] : 0.0f;
        pst[r] = p[r] * (st[r] * sc + bt[r]);
        ps[I] += pst[r];
      }
      for (int u = 0; u < DT; ++u)
        for (int r = 0; r < 4; ++r) a1[I][u] = mma(v[u][r], pst[r], a1[I][u]), a2[I][u] = mma(vt[u][r], p[r], a2[I][u]);
    }
  }
  for (int I = 0; I < NB; ++I) {
    const int i = 16 * I + c;
    const float pb = sum16(ps[I]);
    if (i >= S || i >= at.cnt) continue;
    float* o = merged_t + (size_t(tg) * T + at.row(i)) * ldmt + h * HD;
    for (int u = 0; u < DT; ++u) {  // a[I][u][r]: query i, dim 16u + 4g + r
      float x[4];
      for (int r = 0; r < 4; ++r) x[r] = a1[I][u][r] - pb * O.at(i, 16 * u + 4 * g + r) + a2[I][u][r];
      *reinterpret_cast<float4*>(o + 16 * u + 4 * g) = make_float4(x[0], x[1], x[2], x[3]);
    }
    if (g == 0) pbar[((size_t) (tg * N + n) * H + h) * S + i] = pb;
  }
}

// The backward's queries: dQ', and each query's Dq, Dq' for the keys pass.
template <int HD, int NB>
__global__ void __launch_bounds__(64) tan_queries(const float* qkv, const float* qkv_t, int ldq, const int* off, int N,
                                                  int T, const float* dm, const float* dm_t, const float* merged,
                                                  const float* merged_t, int ldm, const float* ml, const float* pbar,
                                                  const float* cf_seq, const float* cf_t, int ldc, float* qkv_adj_t,
                                                  int lda, float* dq_out, int S, int H, float sc) {
  constexpr int W = HD / 4, DT = HD / 16;
  const int b = blockIdx.x, h = b % H, n = (b / H) % N, tg = b / (H * N);
  const int l = threadIdx.x, c = l % 16, g = l / 16, D = H * HD;
  const Atom at(off, N, n);
  const Slice Q{qkv + h * HD, ldq, at}, K{qkv + D + h * HD, ldq, at}, V{qkv + 2 * D + h * HD, ldq, at};
  const Slice Qt = TanRows<HD>::of(qkv_t, tg, T, ldq, h * HD, at), Kt = TanRows<HD>::of(qkv_t, tg, T, ldq, D + h * HD, at),
              Vt = TanRows<HD>::of(qkv_t, tg, T, ldq, 2 * D + h * HD, at);
  const Slice G{dm + h * HD, ldm, at}, Gt = TanRows<HD>::of(dm_t, tg, T, ldm, h * HD, at);
  const Slice O{merged + h * HD, ldm, at}, Ot = TanRows<HD>::of(merged_t, tg, T, ldm, h * HD, at);
  const int nb = (at.cnt + 15) / 16;
  const float* cf = cf_seq + (size_t) n * ldc;
  const float* cft = cf_t + ((size_t) tg * N + n) * ldc;
  const float* mls = ml + 2 * (size_t) (n * H + h) * S;
  const size_t si0 = ((size_t) (tg * N + n) * H + h) * S;
  float q[NB][W], qt[NB][W], go[NB][W], got[NB][W], mi[NB], li[NB], pb[NB], dq[NB], dqt[NB];
  f4 acc[NB][DT];
  for (int I = 0; I < NB; ++I) {
    const int i = 16 * I + c;
    float o[W], ot[W];
    Q.chunk<W>(i, g * W, q[I]);
    Qt.chunk<W>(i, g * W, qt[I]);
    G.chunk<W>(i, g * W, go[I]);
    Gt.chunk<W>(i, g * W, got[I]);
    O.chunk<W>(i, g * W, o);
    Ot.chunk<W>(i, g * W, ot);
    float d = 0.0f, dt = 0.0f;
    for (int w = 0; w < W; ++w) d += go[I][w] * o[w], dt += got[I][w] * o[w] + go[I][w] * ot[w];
    dq[I] = sum16(d), dqt[I] = sum16(dt);
    mi[I] = i < S ? mls[2 * i] : -1e30f, li[I] = i < S ? mls[2 * i + 1] : 0.0f;
    pb[I] = i < at.cnt ? pbar[si0 + i] : 0.0f;  // written for the atom's tokens only
    for (int u = 0; u < DT; ++u) acc[I][u] = f4{0, 0, 0, 0};
  }
  for (int J = 0; J < NB; ++J) {
    if (J >= nb) break;
    float k[W], kt[W], v[W], vt[W], ka[DT][4], kta[DT][4], lc[4], bt[4];
    K.chunk<W>(16 * J + c, g * W, k);
    Kt.chunk<W>(16 * J + c, g * W, kt);
    V.chunk<W>(16 * J + c, g * W, v);
    Vt.chunk<W>(16 * J + c, g * W, vt);
    for (int r = 0; r < 4; ++r) {
      const int j = 16 * J + 4 * g + r;
      lc[r] = log_cf(cf, j, S);
      bt[r] = lc[r] > -1e29f ? cft[j] / cf[j] : 0.0f;
      for (int u = 0; u < DT; ++u) ka[u][r] = K.at(j, 16 * u + c), kta[u][r] = Kt.at(j, 16 * u + c);
    }
    for (int I = 0; I < NB; ++I) {
      if (I >= nb) continue;
      f4 s = {0, 0, 0, 0}, st = {0, 0, 0, 0}, dp = {0, 0, 0, 0}, dpt = {0, 0, 0, 0};
      for (int w = 0; w < W; ++w) {
        s = mma(k[w], q[I][w], s);  // query 16I + c, key 16J + 4g + r
        st = mma(k[w], qt[I][w], st), st = mma(kt[w], q[I][w], st);
        dp = mma(v[w], go[I][w], dp);
        dpt = mma(v[w], got[I][w], dpt), dpt = mma(vt[w], go[I][w], dpt);
      }
      float ds[4], dst[4];
      for (int r = 0; r < 4; ++r) {
        const float p = li[I] > 0.0f && lc[r] > -1e29f ? __expf(s[r] * sc + lc[r] - mi[I]) * li[I] : 0.0f;
        const float pt = p * (st[r] * sc + bt[r] - pb[I]);
        ds[r] = p * (dp[r] - dq[I]);
        dst[r] = pt * (dp[r] - dq[I]) + p * (dpt[r] - dqt[I]);
      }
      for (int u = 0; u < DT; ++u)
        for (int r = 0; r < 4; ++r) acc[I][u] = mma(ka[u][r], dst[r], acc[I][u]), acc[I][u] = mma(kta[u][r], ds[r], acc[I][u]);
    }
  }
  for (int I = 0; I < NB; ++I) {
    const int i = 16 * I + c;
    if (i >= S) continue;
    if (g == 0) dq_out[2 * (si0 + i)] = dq[I], dq_out[2 * (si0 + i) + 1] = dqt[I];
    if (i >= at.cnt) continue;
    float* o = qkv_adj_t + (size_t(tg) * T + at.row(i)) * lda + h * HD;
    for (int u = 0; u < DT; ++u)
      *reinterpret_cast<float4*>(o + 16 * u + 4 * g) =
          make_float4(acc[I][u][0] * sc, acc[I][u][1] * sc, acc[I][u][2] * sc, acc[I][u][3] * sc);
  }
}

// The backward's keys: dK', dV' and, per key and head, dS and dS' summed over
// the queries (cfh [K N S, 2 H]: the primal's share, then the tangent's).
template <int HD, int NB>
__global__ void __launch_bounds__(64) tan_keys(const float* qkv, const float* qkv_t, int ldq, const int* off, int N,
                                               int T, const float* dm, const float* dm_t, int ldm, const float* ml,
                                               const float* pbar, const float* dq_in, const float* cf_seq,
                                               const float* cf_t, int ldc, float* qkv_adj_t, int lda, float* cfh,
                                               int S, int H, float sc) {
  constexpr int W = HD / 4, DT = HD / 16;
  const int b = blockIdx.x, h = b % H, n = (b / H) % N, tg = b / (H * N);
  const int l = threadIdx.x, c = l % 16, g = l / 16, D = H * HD;
  const Atom at(off, N, n);
  const Slice Q{qkv + h * HD, ldq, at}, K{qkv + D + h * HD, ldq, at}, V{qkv + 2 * D + h * HD, ldq, at};
  const Slice Qt = TanRows<HD>::of(qkv_t, tg, T, ldq, h * HD, at), Kt = TanRows<HD>::of(qkv_t, tg, T, ldq, D + h * HD, at),
              Vt = TanRows<HD>::of(qkv_t, tg, T, ldq, 2 * D + h * HD, at);
  const Slice G{dm + h * HD, ldm, at}, Gt = TanRows<HD>::of(dm_t, tg, T, ldm, h * HD, at);
  const int nb = (at.cnt + 15) / 16;
  const float* cf = cf_seq + (size_t) n * ldc;
  const float* cft = cf_t + ((size_t) tg * N + n) * ldc;
  const float* mls = ml + 2 * (size_t) (n * H + h) * S;
  const size_t si0 = ((size_t) (tg * N + n) * H + h) * S;
  float k[NB][W], kt[NB][W], v[NB][W], vt[NB][W], lcj[NB], btj[NB], bb[NB], bbt[NB];
  f4 dk[NB][DT], dv[NB][DT];
  for (int J = 0; J < NB; ++J) {
    const int j = 16 * J + c;
    K.chunk<W>(j, g * W, k[J]);
    Kt.chunk<W>(j, g * W, kt[J]);
    V.chunk<W>(j, g * W, v[J]);
    Vt.chunk<W>(j, g * W, vt[J]);
    lcj[J] = log_cf(cf, j, S);
    btj[J] = lcj[J] > -1e29f ? cft[j] / cf[j] : 0.0f;
    bb[J] = bbt[J] = 0.0f;
    for (int u = 0; u < DT; ++u) dk[J][u] = dv[J][u] = f4{0, 0, 0, 0};
  }
  for (int I = 0; I < NB; ++I) {
    if (I >= nb) break;
    float q[W], qt[W], go[W], got[W], qa[DT][4], qta[DT][4], ga[DT][4], gta[DT][4];
    float mi[4], li[4], pb[4], dq[4], dqt[4];
    Q.chunk<W>(16 * I + c, g * W, q);
    Qt.chunk<W>(16 * I + c, g * W, qt);
    G.chunk<W>(16 * I + c, g * W, go);
    Gt.chunk<W>(16 * I + c, g * W, got);
    for (int r = 0; r < 4; ++r) {
      const int i = 16 * I + 4 * g + r;
      const bool in = i < S;
      mi[r] = in ? mls[2 * i] : -1e30f, li[r] = in ? mls[2 * i + 1] : 0.0f, pb[r] = i < at.cnt ? pbar[si0 + i] : 0.0f;
      dq[r] = in ? dq_in[2 * (si0 + i)] : 0.0f, dqt[r] = in ? dq_in[2 * (si0 + i) + 1] : 0.0f;
      for (int u = 0; u < DT; ++u) {
        qa[u][r] = Q.at(i, 16 * u + c), qta[u][r] = Qt.at(i, 16 * u + c);
        ga[u][r] = G.at(i, 16 * u + c), gta[u][r] = Gt.at(i, 16 * u + c);
      }
    }
    for (int J = 0; J < NB; ++J) {
      if (J >= nb) continue;
      f4 s = {0, 0, 0, 0}, st = {0, 0, 0, 0}, dp = {0, 0, 0, 0}, dpt = {0, 0, 0, 0};
      for (int w = 0; w < W; ++w) {
        s = mma(q[w], k[J][w], s);  // query 16I + 4g + r, key 16J + c
        st = mma(qt[w], k[J][w], st), st = mma(q[w], kt[J][w], st);
        dp = mma(go[w], v[J][w], dp);
        dpt = mma(got[w], v[J][w], dpt), dpt = mma(go[w], vt[J][w], dpt);
      }
      float p[4], pt[4], ds[4], dst[4];
      for (int r = 0; r < 4; ++r) {
        p[r] = li[r] > 0.0f && lcj[J] > -1e29f ? __expf(s[r] * sc + lcj[J] - mi[r]) * li[r] : 0.0f;
        pt[r] = p[r] * (st[r] * sc + btj[J] - pb[r]);
        ds[r] = p[r] * (dp[r] - dq[r]);
        dst[r] = pt[r] * (dp[r] - dq[r]) + p[r] * (dpt[r] - dqt[r]);
        bb[J] += ds[r], bbt[J] += dst[r];
      }
      for (int u = 0; u < DT; ++u)
        for (int r = 0; r < 4; ++r) {
          dk[J][u] = mma(qa[u][r], dst[r], dk[J][u]), dk[J][u] = mma(qta[u][r], ds[r], dk[J][u]);
          dv[J][u] = mma(ga[u][r], pt[r], dv[J][u]), dv[J][u] = mma(gta[u][r], p[r], dv[J][u]);
        }
    }
  }
  for (int J = 0; J < NB; ++J) {
    const int j = 16 * J + c;
    const float bs = sum16(bb[J]), bst = sum16(bbt[J]);
    if (j >= S) continue;
    if (g == 0) {
      float* ch = cfh + ((size_t) (tg * N + n) * S + j) * 2 * H;
      ch[h] = j < at.cnt ? bs : 0.0f, ch[H + h] = j < at.cnt ? bst : 0.0f;
    }
    if (j >= at.cnt) continue;
    float* o = qkv_adj_t + (size_t(tg) * T + at.row(j)) * lda + D + h * HD;
    for (int u = 0; u < DT; ++u) {  // dk[J][u][r]: key j, dim 16u + 4g + r
      *reinterpret_cast<float4*>(o + 16 * u + 4 * g) =
          make_float4(dk[J][u][0] * sc, dk[J][u][1] * sc, dk[J][u][2] * sc, dk[J][u][3] * sc);
      *reinterpret_cast<float4*>(o + D + 16 * u + 4 * g) = make_float4(dv[J][u][0], dv[J][u][1], dv[J][u][2], dv[J][u][3]);
    }
  }
}

// with_blocks for the tangents, whose kernels hold about twice the arrays: as
// many blocks as blocks x head_dim <= 128, where none of them spills (gfx90a,
// rocm 6.3), and only those instantiated.
template <int HD, class F>
bool with_tan_blocks(int S, F&& f) {
  const int nb = (S + 15) / 16;
  bool done = false;
  auto try_nb = [&](auto c) {
    constexpr int NB = decltype(c)::value;
    if constexpr (NB * HD <= 128)
      if (nb == NB) f(c), done = true;
  };
  try_nb(std::integral_constant<int, 1>{}), try_nb(std::integral_constant<int, 2>{});
  try_nb(std::integral_constant<int, 3>{}), try_nb(std::integral_constant<int, 4>{});
  try_nb(std::integral_constant<int, 5>{}), try_nb(std::integral_constant<int, 6>{});
  try_nb(std::integral_constant<int, 7>{}), try_nb(std::integral_constant<int, 8>{});
  return done;
}

// Launched on Kokkos's stream, and reported to Kokkos Tools as a kernel.
template <class F>
void run(const char* name, F&& f) {
  uint64_t id = 0;
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::beginParallelFor(name, 0, &id);
  f(ExecSpace().hip_stream());
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::endParallelFor(id);
}

}  // namespace mfma
#endif

#if defined(KOKKOS_ENABLE_CUDA) && !defined(PET_KOKKOS_FP64)
#define PET_TC 1
// On NVIDIA from compute capability 8.0, with PET_ATTN=tf32 (AttentionMode),
// the per-(atom, head) products on TF32 tensor cores (mma m16n8k8): a block per
// (atom, head), a warp per 16 queries (or keys), the shared rows staged once,
// rounded to TF32. The instruction's lanes, l = (g, t) = (l/4, l%4):
//   A [16][8]: a0 (g, t), a1 (g+8, t), a2 (g, t+4), a3 (g+8, t+4);
//   B [8][8]:  b0 (t, g), b1 (t+4, g);
//   C [16][8]: c0 (g, 2t), c1 (g, 2t+1), c2 (g+8, 2t), c3 (g+8, 2t+1).
// A product's eight k-slots may take the summed index in any order A and B
// agree on. Taking slot t as key (or query) 2t and slot t+4 as 2t+1, a score
// tile's C registers are, as they are, the A operand of the next product
// (P V, dS K, ...): (c0, c2, c1, c3).
namespace tc {

__device__ inline float tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return __uint_as_float(r);
#else
  // cvt.rna.tf32 needs sm_80; the same rounding on the integer pipe compiles anywhere
  return __uint_as_float((__float_as_uint(x) + 0x1000u) & 0xffffe000u);
#endif
}
// c += A B, the operands already TF32.
__device__ inline void mma(float (&c)[4], float a0, float a1, float a2, float a3, float b0, float b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(a2)), "r"(__float_as_uint(a3)),
        "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
#endif
}
// With PET_ATTN=3xtf32 (X3) the same kernels carry fp32-class products: each
// operand is split into a TF32 big part and a TF32 small part for what big
// leaves out, and each product accumulates small.big, big.small and big.big
// (small.small, ~2^-22 relative, dropped), as CUTLASS's 3xTF32 GEMMs do. The
// staged rows stay fp32, split as each fragment is loaded.
// (Rounded to nearest as cvt.rna.tf32.f32 does, on the integer pipe.)
__device__ inline float tf32i(float x) { return __uint_as_float((__float_as_uint(x) + 0x1000u) & 0xffffe000u); }
__device__ inline void split(float x, float& b, float& s) {
  b = tf32i(x);
  s = tf32i(x - b);
}
// An A fragment (a0..a3): TF32, or with X3 each value's two parts.
template <bool X3>
struct Frag {
  float v[4];
  __device__ void set(int j, float x) { v[j] = tf32(x); }
};
template <>
struct Frag<true> {
  float v[4], s[4];
  __device__ void set(int j, float x) { split(x, v[j], s[j]); }
};
// c += A B: b0 and b1 already TF32 (staged rounded), or with X3 fp32, split here.
template <bool X3>
__device__ inline void mmaf(float (&c)[4], const Frag<X3>& a, float b0, float b1) {
  if constexpr (X3) {
    float bb0, bs0, bb1, bs1;
    split(b0, bb0, bs0), split(b1, bb1, bs1);
    mma(c, a.s[0], a.s[1], a.s[2], a.s[3], bb0, bb1);
    mma(c, a.v[0], a.v[1], a.v[2], a.v[3], bs0, bs1);
    mma(c, a.v[0], a.v[1], a.v[2], a.v[3], bb0, bb1);
  } else {
    mma(c, a.v[0], a.v[1], a.v[2], a.v[3], b0, b1);
  }
}
__device__ inline float quad_max(float x) {  // over the four lanes with this g
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
__device__ inline float quad_sum(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1);
  return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
// Rows' pitch in shared memory: head_dim + 4 puts a fragment's eight rows on
// different banks.
template <int HD>
constexpr int pitch = HD + 4;
// A block's atom: its token count and each slot's row (Tokens).
struct Atom {
  const int* off;
  int N, n, cnt;
  __device__ Atom(const int* o, int N_, int n_) : off(o), N(N_), n(n_), cnt(o[n_ + 1] - o[n_] + 1) {}
  __device__ size_t row(int s) const { return s == 0 ? size_t(n) : size_t(N + off[n] + s - 1); }
};
// Slots [0, R) of a head's slice at column col of a row-major token matrix into
// dst, rounded to TF32 (with X3, kept fp32), slots past the atom's tokens zero.
template <int HD, bool X3 = false>
__device__ void stage(float* dst, const float* src, int ld, int col, const Atom& at, int R) {
  for (int i = threadIdx.x; i < R * (HD / 4); i += blockDim.x) {
    const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
    float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r < at.cnt) x = *reinterpret_cast<const float4*>(src + at.row(r) * ld + col + c);
    if constexpr (!X3) x = make_float4(tf32(x.x), tf32(x.y), tf32(x.z), tf32(x.w));
    *reinterpret_cast<float4*>(dst + r * pitch<HD> + c) = x;
  }
}
__device__ inline float log_cf(const float* cf, int j, int S) {
  if (j >= S) return -1e30f;
  const float c = cf[j];
  return c > 0.0f ? __logf(c) : -1e30f;
}

// Shared memory, in floats, for S slots: two head slices of rows (K and V; in
// the backward's keys pass, Q and dO in their place) and per-token values. A
// block uses what its atom's tokens need.
template <int HD>
std::size_t forward_floats(int S) { return std::size_t((S + 15) / 16 * 16) * (2 * pitch<HD> + 1); }
template <int HD>
std::size_t backward_floats(int S) { return std::size_t((S + 15) / 16 * 16) * (2 * pitch<HD> + 4); }

// The forward, online softmax over blocks of 8 keys. Warp w: queries 16w + g
// (row 0 of its C tiles) and 16w + g + 8 (row 1).
template <int HD, bool X3 = false>
__global__ void forward(const float* qkv, int ldq, const int* off, int N, const float* cf_seq, int ldc, float* merged,
                        int ldm, float* ml, int ldml, int S, int H, float sc, int smooth) {
  constexpr int P = pitch<HD>, DK = HD / 8;
  extern __shared__ float smem[];
  const int n = blockIdx.x / H, h = blockIdx.x % H, D = H * HD;
  const Atom at(off, N, n);
  const int R = (at.cnt + 15) / 16 * 16;
  float *sk = smem, *sv = sk + R * P, *slc = sv + R * P;
  const float* cf = cf_seq + (size_t) n * ldc;
  stage<HD, X3>(sk, qkv, ldq, D + h * HD, at, R);
  stage<HD, X3>(sv, qkv, ldq, 2 * D + h * HD, at, R);
  for (int r = threadIdx.x; r < R; r += blockDim.x) slc[r] = log_cf(cf, r, at.cnt);
  for (int q = at.cnt + threadIdx.x; ml && q < S; q += blockDim.x) {  // the slots past its tokens
    float* m = ml + (size_t) ((n * H + h) * S + q) * ldml;
    m[0] = -1e30f, m[1] = 0.0f;
  }
  const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l / 4, t = l % 4;
  const int qr[2] = {16 * w + g, 16 * w + g + 8};
  Frag<X3> qa[DK];
  for (int c = 0; c < DK; ++c)
    for (int j = 0; j < 4; ++j) {
      const int q = qr[j % 2], d = 8 * c + t + 4 * (j / 2);
      qa[c].set(j, q < at.cnt ? qkv[at.row(q) * ldq + h * HD + d] : 0.0f);
    }
  __syncthreads();
  if (16 * w >= at.cnt) return;  // a warp past the atom's tokens
  float acc[DK][4], mx[2] = {-1e30f, -1e30f}, sum[2] = {0.0f, 0.0f};
  for (int c = 0; c < DK; ++c)
    for (int j = 0; j < 4; ++j) acc[c][j] = 0.0f;
  for (int J = 0; J < R / 8; ++J) {
    const int k0 = 8 * J + 2 * t;  // this lane's keys: k0 and k0 + 1
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < DK; ++c)
      mmaf<X3>(s, qa[c], sk[(8 * J + g) * P + 8 * c + t], sk[(8 * J + g) * P + 8 * c + t + 4]);
    const float lc[2] = {slc[k0], slc[k0 + 1]};
    float p[4];
    for (int i = 0; i < 2; ++i) {  // query row i: s[2i], s[2i+1] against k0, k0 + 1
      float x[2];
      for (int j = 0; j < 2; ++j)
        x[j] = lc[j] > -1e29f ? s[2 * i + j] * sc + (smooth && k0 + j == qr[i] ? 0.0f : lc[j]) : -1e30f;
      const float nm = fmaxf(mx[i], quad_max(fmaxf(x[0], x[1])));
      const float alpha = __expf(mx[i] - nm);
      for (int j = 0; j < 2; ++j) p[2 * i + j] = lc[j] > -1e29f ? __expf(x[j] - nm) : 0.0f;
      sum[i] = sum[i] * alpha + p[2 * i] + p[2 * i + 1];
      mx[i] = nm;
      for (int c = 0; c < DK; ++c) acc[c][2 * i] *= alpha, acc[c][2 * i + 1] *= alpha;
    }
    Frag<X3> pa;
    pa.set(0, p[0]), pa.set(1, p[2]), pa.set(2, p[1]), pa.set(3, p[3]);
    for (int c = 0; c < DK; ++c) mmaf<X3>(acc[c], pa, sv[k0 * P + 8 * c + g], sv[(k0 + 1) * P + 8 * c + g]);
  }
  for (int i = 0; i < 2; ++i) {
    const int q = qr[i];
    const float tot = quad_sum(sum[i]);
    if (q >= at.cnt) continue;
    const bool live = q == 0 || cf[q] > 0.0f;  // else an edge at its cutoff: zero out
    const float invl = live && tot > 0.0f ? 1.0f / tot : 0.0f;
    float* o = merged + at.row(q) * ldm + h * HD;
    for (int c = 0; c < DK; ++c)  // acc[c][2i + j]: query q, dim 8c + 2t + j
      *reinterpret_cast<float2*>(o + 8 * c + 2 * t) = make_float2(acc[c][2 * i] * invl, acc[c][2 * i + 1] * invl);
    if (ml && t == 0) {
      float* m = ml + (size_t) ((n * H + h) * S + q) * ldml;
      m[0] = live ? mx[i] : -1e30f, m[1] = invl;
    }
  }
}

// The backward, with A recomputed from the saved max and 1/sum, dP = dO V^T,
// dS = A (dP - Dq) and Dq = dO . O:
//   queries (warp w: queries 16w + g, + 8; keys in blocks of 8): dQ = sc dS K;
//   keys (warp w: keys 16w + g, + 8; queries in blocks of 8): dK = sc dS^T Q,
//     dV = A^T dO, and each key's dS summed over queries (its cf share).
// Each pass reads two slices from shared memory and the other two only as its
// warp's own fragments, so one buffer holds K and V, then Q and dO: two blocks
// fit an SM where four slices would leave one.
template <int HD, bool X3 = false>
__global__ void backward(const float* qkv, int ldq, const int* off, int N, const float* dmerged, const float* merged,
                         int ldm, const float* ml, int ldml, const float* cf_seq, int ldc, float* qkv_adj, int lda,
                         float* cfh, int S, int H, float sc, int smooth) {
  constexpr int P = pitch<HD>, DK = HD / 8;
  extern __shared__ float smem[];
  const int n = blockIdx.x / H, h = blockIdx.x % H, D = H * HD;
  const Atom at(off, N, n);
  const int R = (at.cnt + 15) / 16 * 16;
  float *sk = smem, *sv = sk + R * P, *sq = sk, *sg = sv;  // K, V, then Q, dO
  float *sm = sv + R * P, *sl = sm + R, *sd = sl + R, *slc = sd + R;
  const float* cf = cf_seq + (size_t) n * ldc;
  stage<HD, X3>(sk, qkv, ldq, D + h * HD, at, R);
  stage<HD, X3>(sv, qkv, ldq, 2 * D + h * HD, at, R);
  for (int q = at.cnt + threadIdx.x; q < S; q += blockDim.x) cfh[(size_t) (n * S + q) * H + h] = 0.0f;
  for (int r = threadIdx.x; r < R; r += blockDim.x) {
    float dq = 0.0f, m = -1e30f, li = 0.0f;
    if (r < at.cnt) {  // Dq in fp32, from the unrounded rows
      const float *a = dmerged + at.row(r) * ldm + h * HD, *b = merged + at.row(r) * ldm + h * HD;
      for (int d = 0; d < HD; d += 4) {
        const float4 x = *reinterpret_cast<const float4*>(a + d), y = *reinterpret_cast<const float4*>(b + d);
        dq += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
      }
      const float* mm = ml + (size_t) ((n * H + h) * S + r) * ldml;
      m = mm[0], li = mm[1];
    }
    sd[r] = dq, sm[r] = m, sl[r] = li, slc[r] = log_cf(cf, r, at.cnt);
  }
  __syncthreads();
  const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l / 4, t = l % 4;
  const int r0 = 16 * w + g, rr[2] = {r0, r0 + 8};
  const bool busy = 16 * w < at.cnt;  // else a warp past the atom's tokens, there for the barriers
  // A fragments of rows r0, r0 + 8: of a staged slice, or from global memory.
  auto frags = [&](const float* x, Frag<X3> (&f)[DK]) {
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) f[c].set(j, x[rr[j % 2] * P + 8 * c + t + 4 * (j / 2)]);
  };
  auto global_frags = [&](const float* x, int ld, Frag<X3> (&f)[DK]) {
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) {
        const int r = rr[j % 2];
        f[c].set(j, r < at.cnt ? x[at.row(r) * ld + 8 * c + t + 4 * (j / 2)] : 0.0f);
      }
  };
  Frag<X3> ka[DK], va[DK];  // the keys pass's own rows, taken before Q and dO replace them

  if (busy) {  // Queries.
    Frag<X3> qa[DK], ga[DK];
    float dq[DK][4];
    global_frags(qkv + h * HD, ldq, qa), global_frags(dmerged + h * HD, ldm, ga);
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) dq[c][j] = 0.0f;
    const float mi[2] = {sm[rr[0]], sm[rr[1]]}, li[2] = {sl[rr[0]], sl[rr[1]]}, di[2] = {sd[rr[0]], sd[rr[1]]};
    for (int J = 0; J < R / 8; ++J) {
      const int k0 = 8 * J + 2 * t, kb = 8 * J + g;
      float s[4] = {0.0f, 0.0f, 0.0f, 0.0f}, dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int c = 0; c < DK; ++c) {
        mmaf<X3>(s, qa[c], sk[kb * P + 8 * c + t], sk[kb * P + 8 * c + t + 4]);
        mmaf<X3>(dp, ga[c], sv[kb * P + 8 * c + t], sv[kb * P + 8 * c + t + 4]);
      }
      Frag<X3> dsa;
      for (int e = 0; e < 4; ++e) {  // query rr[e / 2], key k0 + e % 2
        const int i = e / 2;
        const float lc = slc[k0 + e % 2], lcs = smooth && k0 + e % 2 == rr[i] ? 0.0f : lc;
        const float a = li[i] > 0.0f && lc > -1e29f ? __expf(s[e] * sc + lcs - mi[i]) * li[i] : 0.0f;
        dsa.set((e % 2) * 2 + e / 2, a * (dp[e] - di[i]));  // as A: (ds0, ds2, ds1, ds3)
      }
      for (int c = 0; c < DK; ++c) mmaf<X3>(dq[c], dsa, sk[k0 * P + 8 * c + g], sk[(k0 + 1) * P + 8 * c + g]);
    }
    for (int i = 0; i < 2; ++i) {
      if (rr[i] >= at.cnt) continue;
      float* o = qkv_adj + at.row(rr[i]) * lda + h * HD;
      for (int c = 0; c < DK; ++c)
        *reinterpret_cast<float2*>(o + 8 * c + 2 * t) = make_float2(dq[c][2 * i] * sc, dq[c][2 * i + 1] * sc);
    }
  }
  if (busy) frags(sk, ka), frags(sv, va);
  __syncthreads();
  stage<HD, X3>(sq, qkv, ldq, h * HD, at, R);
  stage<HD, X3>(sg, dmerged, ldm, h * HD, at, R);
  __syncthreads();

  if (busy) {  // Keys.
    float dk[DK][4], dv[DK][4];
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) dk[c][j] = dv[c][j] = 0.0f;
    const float lc[2] = {slc[rr[0]], slc[rr[1]]};
    float cfa[2] = {0.0f, 0.0f};
    for (int I = 0; I < R / 8; ++I) {
      const int q0 = 8 * I + 2 * t, qb = 8 * I + g;
      float s[4] = {0.0f, 0.0f, 0.0f, 0.0f}, dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int c = 0; c < DK; ++c) {
        mmaf<X3>(s, ka[c], sq[qb * P + 8 * c + t], sq[qb * P + 8 * c + t + 4]);
        mmaf<X3>(dp, va[c], sg[qb * P + 8 * c + t], sg[qb * P + 8 * c + t + 4]);
      }
      Frag<X3> aa, dsa;  // as A: (x0, x2, x1, x3)
      for (int e = 0; e < 4; ++e) {  // key rr[e / 2], query q0 + e % 2
        const int i = e / 2, q = q0 + e % 2, slot = (e % 2) * 2 + e / 2;
        const bool self = smooth && q == rr[i];
        const float lcs = self ? 0.0f : lc[i];
        const float a = sl[q] > 0.0f && lc[i] > -1e29f ? __expf(s[e] * sc + lcs - sm[q]) * sl[q] : 0.0f;
        const float ds = a * (dp[e] - sd[q]);
        if (!self) cfa[i] += ds;
        aa.set(slot, a), dsa.set(slot, ds);
      }
      for (int c = 0; c < DK; ++c) {
        mmaf<X3>(dk[c], dsa, sq[q0 * P + 8 * c + g], sq[(q0 + 1) * P + 8 * c + g]);
        mmaf<X3>(dv[c], aa, sg[q0 * P + 8 * c + g], sg[(q0 + 1) * P + 8 * c + g]);
      }
    }
    for (int i = 0; i < 2; ++i) {
      const float cft = quad_sum(cfa[i]);
      if (rr[i] >= at.cnt) continue;
      float* o = qkv_adj + at.row(rr[i]) * lda + D + h * HD;
      for (int c = 0; c < DK; ++c) {
        *reinterpret_cast<float2*>(o + 8 * c + 2 * t) = make_float2(dk[c][2 * i] * sc, dk[c][2 * i + 1] * sc);
        *reinterpret_cast<float2*>(o + D + 8 * c + 2 * t) = make_float2(dv[c][2 * i], dv[c][2 * i + 1]);
      }
      if (t == 0) cfh[(size_t) (n * S + rr[i]) * H + h] = cft;
    }
  }
}

// ---- tangents, for the Hessian-vector product (hvp.cpp) ---------------------------
//
// The same products as the matrix-core tangents above (see there), in TF32 with
// this file's tensor-core layout: a block per (tangent, atom, head), a warp per
// 16 queries (or keys). Tangent t's rows of a [K T, ld] buffer are t T + the
// primal's.

// Shared floats for S slots: four head slices and per-token values.
template <int HD>
std::size_t tan_floats(int S) { return std::size_t((S + 15) / 16 * 16) * (4 * pitch<HD> + 8); }

template <int HD>
__global__ void tan_forward(const float* qkv, const float* qkv_t, int ldq, const int* off, int N, int T,
                            const float* merged, int ldm, const float* ml, int ldml, const float* cf_seq,
                            const float* cf_t, int ldc, float* merged_t, int ldmt, float* pbar, int S, int H,
                            float sc) {
  constexpr int P = pitch<HD>, DK = HD / 8;
  extern __shared__ float smem[];
  const int b = blockIdx.x, h = b % H, n = (b / H) % N, tg = b / (H * N), D = H * HD;
  const Atom at(off, N, n);
  const int R = (at.cnt + 15) / 16 * 16;
  const float* qt_rows = qkv_t + (size_t) tg * T * ldq;
  float *sk = smem, *sv = sk + R * P, *skt = sv + R * P, *svt = skt + R * P, *slc = svt + R * P, *sbt = slc + R;
  const float* cf = cf_seq + (size_t) n * ldc;
  const float* cft = cf_t + ((size_t) tg * N + n) * ldc;
  stage<HD>(sk, qkv, ldq, D + h * HD, at, R);
  stage<HD>(sv, qkv, ldq, 2 * D + h * HD, at, R);
  stage<HD>(skt, qt_rows, ldq, D + h * HD, at, R);
  stage<HD>(svt, qt_rows, ldq, 2 * D + h * HD, at, R);
  for (int r = threadIdx.x; r < R; r += blockDim.x) {
    slc[r] = log_cf(cf, r, at.cnt);
    sbt[r] = slc[r] > -1e29f ? cft[r] / cf[r] : 0.0f;
  }
  const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l / 4, t = l % 4;
  const int qr[2] = {16 * w + g, 16 * w + g + 8};
  float qa[DK][4], qta[DK][4];
  for (int c = 0; c < DK; ++c)
    for (int j = 0; j < 4; ++j) {
      const int q = qr[j % 2], d = 8 * c + t + 4 * (j / 2);
      qa[c][j] = q < at.cnt ? tf32(qkv[at.row(q) * ldq + h * HD + d]) : 0.0f;
      qta[c][j] = q < at.cnt ? tf32(qt_rows[at.row(q) * ldq + h * HD + d]) : 0.0f;
    }
  __syncthreads();
  if (16 * w >= at.cnt) return;
  float mi[2], li[2];
  for (int i = 0; i < 2; ++i) {
    const bool in = qr[i] < at.cnt;
    const float* m = ml + (size_t) ((n * H + h) * S + (in ? qr[i] : 0)) * ldml;
    mi[i] = in ? m[0] : -1e30f, li[i] = in ? m[1] : 0.0f;
  }
  float a1[DK][4], a2[DK][4], ps[2] = {0.0f, 0.0f};
  for (int c = 0; c < DK; ++c)
    for (int j = 0; j < 4; ++j) a1[c][j] = a2[c][j] = 0.0f;
  for (int J = 0; J < R / 8; ++J) {
    const int k0 = 8 * J + 2 * t, kb = 8 * J + g;
    float s[4] = {0, 0, 0, 0}, st[4] = {0, 0, 0, 0};
    for (int c = 0; c < DK; ++c) {
      const float b0 = sk[kb * P + 8 * c + t], b1 = sk[kb * P + 8 * c + t + 4];
      mma(s, qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
      mma(st, qta[c][0], qta[c][1], qta[c][2], qta[c][3], b0, b1);
      mma(st, qa[c][0], qa[c][1], qa[c][2], qa[c][3], skt[kb * P + 8 * c + t], skt[kb * P + 8 * c + t + 4]);
    }
    float p[4], pst[4];
    for (int e = 0; e < 4; ++e) {  // query qr[e / 2], key k0 + e % 2
      const int i = e / 2, k = k0 + e % 2;
      p[e] = li[i] > 0.0f && slc[k] > -1e29f ? __expf(s[e] * sc + slc[k] - mi[i]) * li[i] : 0.0f;
      pst[e] = p[e] * (st[e] * sc + sbt[k]);
      ps[i] += pst[e];
    }
    const float x0 = tf32(pst[0]), x1 = tf32(pst[2]), x2 = tf32(pst[1]), x3 = tf32(pst[3]);
    const float y0 = tf32(p[0]), y1 = tf32(p[2]), y2 = tf32(p[1]), y3 = tf32(p[3]);
    for (int c = 0; c < DK; ++c) {
      mma(a1[c], x0, x1, x2, x3, sv[k0 * P + 8 * c + g], sv[(k0 + 1) * P + 8 * c + g]);
      mma(a2[c], y0, y1, y2, y3, svt[k0 * P + 8 * c + g], svt[(k0 + 1) * P + 8 * c + g]);
    }
  }
  for (int i = 0; i < 2; ++i) {
    const int q = qr[i];
    const float pb = quad_sum(ps[i]);
    if (q >= at.cnt) continue;
    const float* o = merged + at.row(q) * ldm + h * HD;
    float* ot = merged_t + ((size_t) tg * T + at.row(q)) * ldmt + h * HD;
    for (int c = 0; c < DK; ++c) {  // [c][2i + j]: query q, dim 8c + 2t + j
      const int d = 8 * c + 2 * t;
      *reinterpret_cast<float2*>(ot + d) = make_float2(a1[c][2 * i] - pb * o[d] + a2[c][2 * i],
                                                       a1[c][2 * i + 1] - pb * o[d + 1] + a2[c][2 * i + 1]);
    }
    if (t == 0) pbar[((size_t) (tg * N + n) * H + h) * S + q] = pb;
  }
}

template <int HD>
__global__ void tan_backward(const float* qkv, const float* qkv_t, int ldq, const int* off, int N, int T,
                             const float* dm, const float* dm_t, const float* merged, const float* merged_t, int ldm,
                             const float* ml, int ldml, const float* pbar, const float* cf_seq, const float* cf_t,
                             int ldc, float* qkv_adj_t, int lda, float* cfh, int S, int H, float sc) {
  constexpr int P = pitch<HD>, DK = HD / 8;
  extern __shared__ float smem[];
  const int b = blockIdx.x, h = b % H, n = (b / H) % N, tg = b / (H * N), D = H * HD;
  const Atom at(off, N, n);
  const int R = (at.cnt + 15) / 16 * 16;
  const size_t to = (size_t) tg * T;
  const float *qt_rows = qkv_t + to * ldq, *gt_rows = dm_t + to * ldm, *ot_rows = merged_t + to * ldm;
  // K, V, K', V', then Q, dO, Q', dO'; per token: m, 1/sum, pbar, Dq, Dq', log cf, cf'/cf
  float *s0 = smem, *s1 = s0 + R * P, *s2 = s1 + R * P, *s3 = s2 + R * P;
  float *sm = s3 + R * P, *sl = sm + R, *spb = sl + R, *sd = spb + R, *sdt = sd + R, *slc = sdt + R, *sbt = slc + R;
  const float* cf = cf_seq + (size_t) n * ldc;
  const float* cft = cf_t + ((size_t) tg * N + n) * ldc;
  const size_t si0 = ((size_t) (tg * N + n) * H + h) * S;
  stage<HD>(s0, qkv, ldq, D + h * HD, at, R);
  stage<HD>(s1, qkv, ldq, 2 * D + h * HD, at, R);
  stage<HD>(s2, qt_rows, ldq, D + h * HD, at, R);
  stage<HD>(s3, qt_rows, ldq, 2 * D + h * HD, at, R);
  for (int q = at.cnt + threadIdx.x; q < S; q += blockDim.x) {
    float* ch = cfh + ((size_t) (tg * N + n) * S + q) * 2 * H;
    ch[h] = ch[H + h] = 0.0f;
  }
  for (int r = threadIdx.x; r < R; r += blockDim.x) {
    float dq = 0.0f, dqt = 0.0f, m = -1e30f, li = 0.0f, pb = 0.0f;
    if (r < at.cnt) {  // Dq and Dq' in fp32, from the unrounded rows
      const size_t ro = at.row(r) * ldm + h * HD;
      for (int d = 0; d < HD; ++d) {
        dq += dm[ro + d] * merged[ro + d];
        dqt += gt_rows[ro + d] * merged[ro + d] + dm[ro + d] * ot_rows[ro + d];
      }
      const float* mm = ml + (size_t) ((n * H + h) * S + r) * ldml;
      m = mm[0], li = mm[1], pb = pbar[si0 + r];
    }
    sd[r] = dq, sdt[r] = dqt, sm[r] = m, sl[r] = li, spb[r] = pb;
    slc[r] = log_cf(cf, r, at.cnt);
    sbt[r] = slc[r] > -1e29f ? cft[r] / cf[r] : 0.0f;
  }
  __syncthreads();
  const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l / 4, t = l % 4;
  const int r0 = 16 * w + g, rr[2] = {r0, r0 + 8};
  const bool busy = 16 * w < at.cnt;
  auto frags = [&](const float* x, float (&f)[DK][4]) {
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) f[c][j] = x[rr[j % 2] * P + 8 * c + t + 4 * (j / 2)];
  };
  auto global_frags = [&](const float* x, int ld, float (&f)[DK][4]) {
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) {
        const int r = rr[j % 2];
        f[c][j] = r < at.cnt ? tf32(x[at.row(r) * ld + 8 * c + t + 4 * (j / 2)]) : 0.0f;
      }
  };
  float ka[DK][4], va[DK][4], kta[DK][4], vta[DK][4];  // the keys pass's rows, before Q and dO replace them

  if (busy) {  // Queries: dQ' = sc (dS' K + dS K').
    float qa[DK][4], qta[DK][4], ga[DK][4], gta[DK][4], acc[DK][4];
    global_frags(qkv + h * HD, ldq, qa), global_frags(qt_rows + h * HD, ldq, qta);
    global_frags(dm + h * HD, ldm, ga), global_frags(gt_rows + h * HD, ldm, gta);
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) acc[c][j] = 0.0f;
    for (int J = 0; J < R / 8; ++J) {
      const int k0 = 8 * J + 2 * t, kb = 8 * J + g;
      float s[4] = {0, 0, 0, 0}, st[4] = {0, 0, 0, 0}, dp[4] = {0, 0, 0, 0}, dpt[4] = {0, 0, 0, 0};
      for (int c = 0; c < DK; ++c) {
        const float k0b = s0[kb * P + 8 * c + t], k1b = s0[kb * P + 8 * c + t + 4];
        const float v0b = s1[kb * P + 8 * c + t], v1b = s1[kb * P + 8 * c + t + 4];
        mma(s, qa[c][0], qa[c][1], qa[c][2], qa[c][3], k0b, k1b);
        mma(st, qta[c][0], qta[c][1], qta[c][2], qta[c][3], k0b, k1b);
        mma(st, qa[c][0], qa[c][1], qa[c][2], qa[c][3], s2[kb * P + 8 * c + t], s2[kb * P + 8 * c + t + 4]);
        mma(dp, ga[c][0], ga[c][1], ga[c][2], ga[c][3], v0b, v1b);
        mma(dpt, gta[c][0], gta[c][1], gta[c][2], gta[c][3], v0b, v1b);
        mma(dpt, ga[c][0], ga[c][1], ga[c][2], ga[c][3], s3[kb * P + 8 * c + t], s3[kb * P + 8 * c + t + 4]);
      }
      float ds[4], dst[4];
      for (int e = 0; e < 4; ++e) {  // query rr[e / 2], key k0 + e % 2
        const int q = rr[e / 2], k = k0 + e % 2;
        const float p = sl[q] > 0.0f && slc[k] > -1e29f ? __expf(s[e] * sc + slc[k] - sm[q]) * sl[q] : 0.0f;
        const float pt = p * (st[e] * sc + sbt[k] - spb[q]);
        ds[e] = tf32(p * (dp[e] - sd[q]));
        dst[e] = tf32(pt * (dp[e] - sd[q]) + p * (dpt[e] - sdt[q]));
      }
      for (int c = 0; c < DK; ++c) {
        mma(acc[c], dst[0], dst[2], dst[1], dst[3], s0[k0 * P + 8 * c + g], s0[(k0 + 1) * P + 8 * c + g]);
        mma(acc[c], ds[0], ds[2], ds[1], ds[3], s2[k0 * P + 8 * c + g], s2[(k0 + 1) * P + 8 * c + g]);
      }
    }
    for (int i = 0; i < 2; ++i) {
      if (rr[i] >= at.cnt) continue;
      float* o = qkv_adj_t + (to + at.row(rr[i])) * lda + h * HD;
      for (int c = 0; c < DK; ++c)
        *reinterpret_cast<float2*>(o + 8 * c + 2 * t) = make_float2(acc[c][2 * i] * sc, acc[c][2 * i + 1] * sc);
    }
  }
  if (busy) frags(s0, ka), frags(s1, va), frags(s2, kta), frags(s3, vta);
  __syncthreads();
  stage<HD>(s0, qkv, ldq, h * HD, at, R);
  stage<HD>(s1, dm, ldm, h * HD, at, R);
  stage<HD>(s2, qt_rows, ldq, h * HD, at, R);
  stage<HD>(s3, gt_rows, ldm, h * HD, at, R);
  __syncthreads();

  if (busy) {  // Keys: dK' = sc (dS'^T Q + dS^T Q'), dV' = p'^T dO + p^T dO'.
    float dk[DK][4], dv[DK][4];
    for (int c = 0; c < DK; ++c)
      for (int j = 0; j < 4; ++j) dk[c][j] = dv[c][j] = 0.0f;
    const float lc[2] = {slc[rr[0]], slc[rr[1]]}, bt[2] = {sbt[rr[0]], sbt[rr[1]]};
    float bb[2] = {0.0f, 0.0f}, bbt[2] = {0.0f, 0.0f};
    for (int I = 0; I < R / 8; ++I) {
      const int q0 = 8 * I + 2 * t, qb = 8 * I + g;
      float s[4] = {0, 0, 0, 0}, st[4] = {0, 0, 0, 0}, dp[4] = {0, 0, 0, 0}, dpt[4] = {0, 0, 0, 0};
      for (int c = 0; c < DK; ++c) {
        const float q0b = s0[qb * P + 8 * c + t], q1b = s0[qb * P + 8 * c + t + 4];
        const float g0b = s1[qb * P + 8 * c + t], g1b = s1[qb * P + 8 * c + t + 4];
        mma(s, ka[c][0], ka[c][1], ka[c][2], ka[c][3], q0b, q1b);
        mma(st, kta[c][0], kta[c][1], kta[c][2], kta[c][3], q0b, q1b);
        mma(st, ka[c][0], ka[c][1], ka[c][2], ka[c][3], s2[qb * P + 8 * c + t], s2[qb * P + 8 * c + t + 4]);
        mma(dp, va[c][0], va[c][1], va[c][2], va[c][3], g0b, g1b);
        mma(dpt, vta[c][0], vta[c][1], vta[c][2], vta[c][3], g0b, g1b);
        mma(dpt, va[c][0], va[c][1], va[c][2], va[c][3], s3[qb * P + 8 * c + t], s3[qb * P + 8 * c + t + 4]);
      }
      float p[4], pt[4], ds[4], dst[4];
      for (int e = 0; e < 4; ++e) {  // key rr[e / 2], query q0 + e % 2
        const int i = e / 2, q = q0 + e % 2;
        p[e] = sl[q] > 0.0f && lc[i] > -1e29f ? __expf(s[e] * sc + lc[i] - sm[q]) * sl[q] : 0.0f;
        pt[e] = p[e] * (st[e] * sc + bt[i] - spb[q]);
        ds[e] = p[e] * (dp[e] - sd[q]);
        dst[e] = pt[e] * (dp[e] - sd[q]) + p[e] * (dpt[e] - sdt[q]);
        bb[i] += ds[e], bbt[i] += dst[e];
        p[e] = tf32(p[e]), pt[e] = tf32(pt[e]), ds[e] = tf32(ds[e]), dst[e] = tf32(dst[e]);
      }
      for (int c = 0; c < DK; ++c) {
        const float qr0 = s0[q0 * P + 8 * c + g], qr1 = s0[(q0 + 1) * P + 8 * c + g];
        const float gr0 = s1[q0 * P + 8 * c + g], gr1 = s1[(q0 + 1) * P + 8 * c + g];
        mma(dk[c], dst[0], dst[2], dst[1], dst[3], qr0, qr1);
        mma(dk[c], ds[0], ds[2], ds[1], ds[3], s2[q0 * P + 8 * c + g], s2[(q0 + 1) * P + 8 * c + g]);
        mma(dv[c], pt[0], pt[2], pt[1], pt[3], gr0, gr1);
        mma(dv[c], p[0], p[2], p[1], p[3], s3[q0 * P + 8 * c + g], s3[(q0 + 1) * P + 8 * c + g]);
      }
    }
    for (int i = 0; i < 2; ++i) {
      const float bs = quad_sum(bb[i]), bst = quad_sum(bbt[i]);
      if (rr[i] >= at.cnt) continue;
      float* o = qkv_adj_t + (to + at.row(rr[i])) * lda + D + h * HD;
      for (int c = 0; c < DK; ++c) {
        *reinterpret_cast<float2*>(o + 8 * c + 2 * t) = make_float2(dk[c][2 * i] * sc, dk[c][2 * i + 1] * sc);
        *reinterpret_cast<float2*>(o + D + 8 * c + 2 * t) = make_float2(dv[c][2 * i], dv[c][2 * i + 1]);
      }
      if (t == 0) {
        float* ch = cfh + ((size_t) (tg * N + n) * S + rr[i]) * 2 * H;
        ch[h] = bs, ch[H + h] = bst;
      }
    }
  }
}

// Whether the tensor-core kernels run here: the mode, the device, and shared
// memory for `floats`. The tangents have no 3xTF32 form: x3 says whether the
// caller has.
inline bool usable(std::size_t floats, bool x3 = false) {
  static const int smem_max = [] {
    int dev = 0, major = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return major >= 8 ? b : 0;
  }();
  const AttentionMode m = attention_mode();
  return (m == AttentionMode::TF32 || (x3 && m == AttentionMode::TF32x3)) &&
         sizeof(float) * floats <= std::size_t(smem_max);
}
// Launched on Kokkos's stream with `bytes` of shared memory, and reported to
// Kokkos Tools as a kernel.
template <class K, class... A>
void run(const char* name, K kernel, int blocks, int threads, std::size_t bytes, A... args) {
  static std::map<const void*, int> opted;  // the largest opt-in so far, per kernel
  int& set = opted[reinterpret_cast<const void*>(kernel)];
  if (int(bytes) > set) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)), set = int(bytes);
  uint64_t id = 0;
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::beginParallelFor(name, 0, &id);
  kernel<<<blocks, threads, bytes, ExecSpace().cuda_stream()>>>(args...);
  if (Kokkos::Tools::profileLibraryLoaded()) Kokkos::Tools::endParallelFor(id);
}

}  // namespace tc
#endif

// A capacity's dead edge rows of x (Tokens): no atom's, so no kernel above
// writes them; zero, so what reads every row reads numbers.
void zero_dead(View2D x, const Tokens& tk) {
  if (!tk.dead) return;
  const int N = tk.N, W = x.extent(1), E = x.extent(0) - N;
  auto off = tk.off;
  Kokkos::parallel_for(
      "attn_dead", RangePolicy(0, E * W), KOKKOS_LAMBDA(int i) {
        if (i / W >= off(N)) x(N + i / W, i % W) = Net(0);
      });
}

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
namespace cpu_attn {

// Thread-local L1/L2 scratch reused across all (atom, head) evaluations on CPU.
struct Scratch {
  std::vector<Net> q, k, v, d_o, lcf, mat, dp, dq_buf, dk_buf, dv_buf, m_vec, invl_vec, dq_dot, cf_acc;
  std::vector<int> q_idx, k_idx;
};

inline Scratch& scratch() {
  static thread_local Scratch s;
  return s;
}

// 4x4 register-blocked C[M, N] = A[M, K] @ B[N, K]^T with SIMD inner loop over K.
template <int HD>
inline void matmul_nt(Net* __restrict__ C, const Net* __restrict__ A, const Net* __restrict__ B,
                      int M, int N, int nd, Net sc) {
  const int K = HD > 0 ? HD : nd;
  int i = 0;
  for (; i + 3 < M; i += 4) {
    const Net* __restrict__ a0 = A + std::size_t(i + 0) * K;
    const Net* __restrict__ a1 = A + std::size_t(i + 1) * K;
    const Net* __restrict__ a2 = A + std::size_t(i + 2) * K;
    const Net* __restrict__ a3 = A + std::size_t(i + 3) * K;
    Net* __restrict__ c0 = C + std::size_t(i + 0) * N;
    Net* __restrict__ c1 = C + std::size_t(i + 1) * N;
    Net* __restrict__ c2 = C + std::size_t(i + 2) * N;
    Net* __restrict__ c3 = C + std::size_t(i + 3) * N;
    int j = 0;
    for (; j + 3 < N; j += 4) {
      const Net* __restrict__ b0 = B + std::size_t(j + 0) * K;
      const Net* __restrict__ b1 = B + std::size_t(j + 1) * K;
      const Net* __restrict__ b2 = B + std::size_t(j + 2) * K;
      const Net* __restrict__ b3 = B + std::size_t(j + 3) * K;
      Net s00 = 0, s01 = 0, s02 = 0, s03 = 0;
      Net s10 = 0, s11 = 0, s12 = 0, s13 = 0;
      Net s20 = 0, s21 = 0, s22 = 0, s23 = 0;
      Net s30 = 0, s31 = 0, s32 = 0, s33 = 0;
#if defined(_OPENMP)
#pragma omp simd reduction(+:s00,s01,s02,s03,s10,s11,s12,s13,s20,s21,s22,s23,s30,s31,s32,s33)
#endif
      for (int d = 0; d < K; ++d) {
        const Net av0 = a0[d], av1 = a1[d], av2 = a2[d], av3 = a3[d];
        const Net bv0 = b0[d], bv1 = b1[d], bv2 = b2[d], bv3 = b3[d];
        s00 += av0 * bv0; s01 += av0 * bv1; s02 += av0 * bv2; s03 += av0 * bv3;
        s10 += av1 * bv0; s11 += av1 * bv1; s12 += av1 * bv2; s13 += av1 * bv3;
        s20 += av2 * bv0; s21 += av2 * bv1; s22 += av2 * bv2; s23 += av2 * bv3;
        s30 += av3 * bv0; s31 += av3 * bv1; s32 += av3 * bv2; s33 += av3 * bv3;
      }
      c0[j + 0] = s00 * sc; c0[j + 1] = s01 * sc; c0[j + 2] = s02 * sc; c0[j + 3] = s03 * sc;
      c1[j + 0] = s10 * sc; c1[j + 1] = s11 * sc; c1[j + 2] = s12 * sc; c1[j + 3] = s13 * sc;
      c2[j + 0] = s20 * sc; c2[j + 1] = s21 * sc; c2[j + 2] = s22 * sc; c2[j + 3] = s23 * sc;
      c3[j + 0] = s30 * sc; c3[j + 1] = s31 * sc; c3[j + 2] = s32 * sc; c3[j + 3] = s33 * sc;
    }
    for (; j < N; ++j) {
      const Net* __restrict__ b0 = B + std::size_t(j) * K;
      Net s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if defined(_OPENMP)
#pragma omp simd reduction(+:s0,s1,s2,s3)
#endif
      for (int d = 0; d < K; ++d) {
        const Net bv = b0[d];
        s0 += a0[d] * bv; s1 += a1[d] * bv; s2 += a2[d] * bv; s3 += a3[d] * bv;
      }
      c0[j] = s0 * sc; c1[j] = s1 * sc; c2[j] = s2 * sc; c3[j] = s3 * sc;
    }
  }
  for (; i < M; ++i) {
    const Net* __restrict__ a0 = A + std::size_t(i) * K;
    Net* __restrict__ c0 = C + std::size_t(i) * N;
    int j = 0;
    for (; j + 3 < N; j += 4) {
      const Net* __restrict__ b0 = B + std::size_t(j + 0) * K;
      const Net* __restrict__ b1 = B + std::size_t(j + 1) * K;
      const Net* __restrict__ b2 = B + std::size_t(j + 2) * K;
      const Net* __restrict__ b3 = B + std::size_t(j + 3) * K;
      Net s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if defined(_OPENMP)
#pragma omp simd reduction(+:s0,s1,s2,s3)
#endif
      for (int d = 0; d < K; ++d) {
        const Net av = a0[d];
        s0 += av * b0[d]; s1 += av * b1[d]; s2 += av * b2[d]; s3 += av * b3[d];
      }
      c0[j + 0] = s0 * sc; c0[j + 1] = s1 * sc; c0[j + 2] = s2 * sc; c0[j + 3] = s3 * sc;
    }
    for (; j < N; ++j) {
      const Net* __restrict__ b0 = B + std::size_t(j) * K;
      Net s0 = 0;
#if defined(_OPENMP)
#pragma omp simd reduction(+:s0)
#endif
      for (int d = 0; d < K; ++d) s0 += a0[d] * b0[d];
      c0[j] = s0 * sc;
    }
  }
}

// C[M, K] = (A[M, N] @ B[N, K]) * scale; unit-stride SIMD along K, 4-unrolled along N.
template <int HD>
inline void matmul_nn_row(Net* __restrict__ out_row, const Net* __restrict__ a_row,
                          const Net* __restrict__ B, int N, int nd, Net scale) {
  const int K = HD > 0 ? HD : nd;
#if defined(_OPENMP)
#pragma omp simd
#endif
  for (int d = 0; d < K; ++d) out_row[d] = Net(0);
  int j = 0;
  for (; j + 3 < N; j += 4) {
    const Net w0 = a_row[j + 0], w1 = a_row[j + 1], w2 = a_row[j + 2], w3 = a_row[j + 3];
    const Net* __restrict__ b0 = B + std::size_t(j + 0) * K;
    const Net* __restrict__ b1 = B + std::size_t(j + 1) * K;
    const Net* __restrict__ b2 = B + std::size_t(j + 2) * K;
    const Net* __restrict__ b3 = B + std::size_t(j + 3) * K;
#if defined(_OPENMP)
#pragma omp simd
#endif
    for (int d = 0; d < K; ++d) out_row[d] += w0 * b0[d] + w1 * b1[d] + w2 * b2[d] + w3 * b3[d];
  }
  for (; j < N; ++j) {
    const Net w0 = a_row[j];
    const Net* __restrict__ b0 = B + std::size_t(j) * K;
#if defined(_OPENMP)
#pragma omp simd
#endif
    for (int d = 0; d < K; ++d) out_row[d] += w0 * b0[d];
  }
  if (scale != Net(1)) {
#if defined(_OPENMP)
#pragma omp simd
#endif
    for (int d = 0; d < K; ++d) out_row[d] *= scale;
  }
}

template <int HD>
void forward(Workspace& ws, View2D qkv, View2D cf_seq, View2D merged, View2D ml, const Tokens& tk,
             int S, int H, int hd, Net sc, bool save) {
  const int N = tk.N, D = H * hd;
  const int nd = HD > 0 ? HD : hd;
  // Precompute log(cf) ONCE per (atom, slot) instead of H*S times per atom!
  View2D log_cf = ws.tmp(N, S);
  Kokkos::parallel_for(
      "attn_logcf", RangePolicy(0, N), KOKKOS_LAMBDA(int n) {
        const Net* __restrict__ cfp = &cf_seq(n, 0);
        Net* __restrict__ lcp = &log_cf(n, 0);
        for (int k = 0; k < S; ++k) {
          const Net cf = cfp[k];
          lcp[k] = cf > Net(0) ? fast_log(cf) : kOff;
        }
      });

  Kokkos::parallel_for(
      "attention_cpu", RangePolicy(0, N * H), KOKKOS_LAMBDA(int nh) {
        const int n = nh / H, h = nh % H;
        const int qo = h * hd, ko = D + qo, vo = 2 * D + qo;
        const int cnt = tk.count(n);
        if (save) {
          for (int sq = cnt; sq < S; ++sq) {
            const int si = nh * S + sq;
            ml(si, 0) = kOff;
            ml(si, 1) = Net(0);
          }
        }
        if (cnt <= 0) return;

        Scratch& st = scratch();
        st.q_idx.clear();
        st.k_idx.clear();
        const Net* __restrict__ lcf_n = &log_cf(n, 0);
        for (int k = 0; k < cnt; ++k) {
          if (!off(lcf_n[k])) st.k_idx.push_back(k);
        }
        for (int q = 0; q < cnt; ++q) {
          if (q > 0 && off(lcf_n[q])) {
            const int rq = tk.row(n, q);
            Net* __restrict__ dst = &merged(rq, qo);
            for (int d = 0; d < nd; ++d) dst[d] = Net(0);
            if (save) {
              const int si = nh * S + q;
              ml(si, 0) = kOff;
              ml(si, 1) = Net(0);
            }
          } else {
            st.q_idx.push_back(q);
          }
        }
        const int nq = static_cast<int>(st.q_idx.size());
        const int nk = static_cast<int>(st.k_idx.size());
        if (nq == 0) return;
        if (nk == 0) {
          for (int qi = 0; qi < nq; ++qi) {
            const int q = st.q_idx[qi], rq = tk.row(n, q);
            Net* __restrict__ dst = &merged(rq, qo);
            for (int d = 0; d < nd; ++d) dst[d] = Net(0);
            if (save) {
              const int si = nh * S + q;
              ml(si, 0) = kOff;
              ml(si, 1) = Net(0);
            }
          }
          return;
        }

        st.q.resize(std::size_t(nq) * nd);
        st.k.resize(std::size_t(nk) * nd);
        st.v.resize(std::size_t(nk) * nd);
        st.lcf.resize(nk);
        st.mat.resize(std::size_t(nq) * nk);
        st.dq_buf.resize(nd);

        for (int qi = 0; qi < nq; ++qi) {
          const int rq = tk.row(n, st.q_idx[qi]);
          std::memcpy(st.q.data() + std::size_t(qi) * nd, &qkv(rq, qo), nd * sizeof(Net));
        }
        for (int ki = 0; ki < nk; ++ki) {
          const int k = st.k_idx[ki], rk = tk.row(n, k);
          st.lcf[ki] = lcf_n[k];
          std::memcpy(st.k.data() + std::size_t(ki) * nd, &qkv(rk, ko), nd * sizeof(Net));
          std::memcpy(st.v.data() + std::size_t(ki) * nd, &qkv(rk, vo), nd * sizeof(Net));
        }

        // S = (Q @ K^T) * sc
        matmul_nt<HD>(st.mat.data(), st.q.data(), st.k.data(), nq, nk, nd, sc);

        // 2-pass SIMD softmax + O = A @ V
        const Net* __restrict__ lcfp = st.lcf.data();
        for (int qi = 0; qi < nq; ++qi) {
          Net* __restrict__ row = st.mat.data() + std::size_t(qi) * nk;
          Net mx = kOff;
#if defined(_OPENMP)
#pragma omp simd reduction(max:mx)
#endif
          for (int ki = 0; ki < nk; ++ki) {
            const Net s = row[ki] + lcfp[ki];
            row[ki] = s;
            if (s > mx) mx = s;
          }
          Net sum = Net(0);
#if defined(_OPENMP)
#pragma omp simd reduction(+:sum)
#endif
          for (int ki = 0; ki < nk; ++ki) {
            const Net p = std::exp(row[ki] - mx);
            row[ki] = p;
            sum += p;
          }
          const Net invl = sum > Net(0) ? Net(1) / sum : Net(0);
#if defined(_OPENMP)
#pragma omp simd
#endif
          for (int ki = 0; ki < nk; ++ki) row[ki] *= invl;
          if (save) {
            const int si = nh * S + st.q_idx[qi];
            ml(si, 0) = mx;
            ml(si, 1) = invl;
          }
          matmul_nn_row<HD>(st.dq_buf.data(), row, st.v.data(), nk, nd, Net(1));
          const int rq = tk.row(n, st.q_idx[qi]);
          std::memcpy(&merged(rq, qo), st.dq_buf.data(), nd * sizeof(Net));
        }
      });
}

template <int HD>
void backward(Workspace& ws, View2D qkv, View2D dmerged, View2D merged, View2D ml, View2D cf_seq,
              View2D qkv_adj, View2D cfh, const Tokens& tk, int S, int H, int hd, Net sc) {
  const int N = tk.N, D = H * hd;
  const int nd = HD > 0 ? HD : hd;
  View2D log_cf = ws.tmp(N, S);
  Kokkos::parallel_for(
      "attn_bwd_logcf", RangePolicy(0, N), KOKKOS_LAMBDA(int n) {
        const Net* __restrict__ cfp = &cf_seq(n, 0);
        Net* __restrict__ lcp = &log_cf(n, 0);
        for (int k = 0; k < S; ++k) {
          const Net cf = cfp[k];
          lcp[k] = cf > Net(0) ? fast_log(cf) : kOff;
        }
      });

  Kokkos::parallel_for(
      "attn_bwd_cpu", RangePolicy(0, N * H), KOKKOS_LAMBDA(int nh) {
        const int n = nh / H, h = nh % H;
        const int qo = h * hd, ko = D + qo, vo = 2 * D + qo;
        const int cnt = tk.count(n);
        for (int sk = 0; sk < S; ++sk) cfh(n * S + sk, h) = Net(0);
        if (cnt <= 0) return;

        Scratch& st = scratch();
        st.q_idx.clear();
        st.k_idx.clear();
        const Net* __restrict__ lcf_n = &log_cf(n, 0);
        for (int k = 0; k < cnt; ++k) {
          if (!off(lcf_n[k])) {
            st.k_idx.push_back(k);
          } else {
            const int rk = tk.row(n, k);
            Net* __restrict__ dkp = &qkv_adj(rk, ko);
            Net* __restrict__ dvp = &qkv_adj(rk, vo);
            for (int d = 0; d < nd; ++d) dkp[d] = Net(0), dvp[d] = Net(0);
          }
        }
        for (int q = 0; q < cnt; ++q) {
          const int si = nh * S + q;
          if (ml(si, 1) > Net(0)) {
            st.q_idx.push_back(q);
          } else {
            const int rq = tk.row(n, q);
            Net* __restrict__ dqp = &qkv_adj(rq, qo);
            for (int d = 0; d < nd; ++d) dqp[d] = Net(0);
          }
        }
        const int nq = static_cast<int>(st.q_idx.size());
        const int nk = static_cast<int>(st.k_idx.size());
        if (nq == 0 || nk == 0) {
          for (int qi = 0; qi < nq; ++qi) {
            const int rq = tk.row(n, st.q_idx[qi]);
            Net* __restrict__ dqp = &qkv_adj(rq, qo);
            for (int d = 0; d < nd; ++d) dqp[d] = Net(0);
          }
          for (int ki = 0; ki < nk; ++ki) {
            const int rk = tk.row(n, st.k_idx[ki]);
            Net* __restrict__ dkp = &qkv_adj(rk, ko);
            Net* __restrict__ dvp = &qkv_adj(rk, vo);
            for (int d = 0; d < nd; ++d) dkp[d] = Net(0), dvp[d] = Net(0);
          }
          return;
        }

        st.q.resize(std::size_t(nq) * nd);
        st.d_o.resize(std::size_t(nq) * nd);
        st.k.resize(std::size_t(nk) * nd);
        st.v.resize(std::size_t(nk) * nd);
        st.lcf.resize(nk);
        st.m_vec.resize(nq);
        st.invl_vec.resize(nq);
        st.dq_dot.resize(nq);
        st.mat.resize(std::size_t(nq) * nk);  // holds A[nq, nk]
        st.dp.resize(std::size_t(nq) * nk);   // holds dP then dS[nq, nk]
        st.cf_acc.assign(nk, Net(0));
        st.dq_buf.resize(nd);
        st.dk_buf.resize(std::size_t(nk) * nd);
        st.dv_buf.resize(std::size_t(nk) * nd);

        for (int qi = 0; qi < nq; ++qi) {
          const int q = st.q_idx[qi], rq = tk.row(n, q), si = nh * S + q;
          const Net* __restrict__ qp = &qkv(rq, qo);
          const Net* __restrict__ dop = &dmerged(rq, qo);
          const Net* __restrict__ op = &merged(rq, qo);
          std::memcpy(st.q.data() + std::size_t(qi) * nd, qp, nd * sizeof(Net));
          std::memcpy(st.d_o.data() + std::size_t(qi) * nd, dop, nd * sizeof(Net));
          st.m_vec[qi] = ml(si, 0);
          st.invl_vec[qi] = ml(si, 1);
          Net dot = Net(0);
#if defined(_OPENMP)
#pragma omp simd reduction(+:dot)
#endif
          for (int d = 0; d < nd; ++d) dot += op[d] * dop[d];
          st.dq_dot[qi] = dot;
        }
        for (int ki = 0; ki < nk; ++ki) {
          const int k = st.k_idx[ki], rk = tk.row(n, k);
          st.lcf[ki] = lcf_n[k];
          std::memcpy(st.k.data() + std::size_t(ki) * nd, &qkv(rk, ko), nd * sizeof(Net));
          std::memcpy(st.v.data() + std::size_t(ki) * nd, &qkv(rk, vo), nd * sizeof(Net));
        }

        // Single pass: S = (Q @ K^T) * sc and dP = dO @ V^T
        matmul_nt<HD>(st.mat.data(), st.q.data(), st.k.data(), nq, nk, nd, sc);
        matmul_nt<HD>(st.dp.data(), st.d_o.data(), st.v.data(), nq, nk, nd, Net(1));

        // Zero dK, dV accumulators
        std::fill(st.dk_buf.begin(), st.dk_buf.end(), Net(0));
        std::fill(st.dv_buf.begin(), st.dv_buf.end(), Net(0));

        const Net* __restrict__ lcfp = st.lcf.data();
        Net* __restrict__ cf_accp = st.cf_acc.data();
        for (int qi = 0; qi < nq; ++qi) {
          Net* __restrict__ a_row = st.mat.data() + std::size_t(qi) * nk;
          Net* __restrict__ ds_row = st.dp.data() + std::size_t(qi) * nk;
          const Net mq = st.m_vec[qi], invlq = st.invl_vec[qi], dqq = st.dq_dot[qi];
#if defined(_OPENMP)
#pragma omp simd
#endif
          for (int ki = 0; ki < nk; ++ki) {
            const Net a = std::exp(a_row[ki] + lcfp[ki] - mq) * invlq;
            const Net ds = a * (ds_row[ki] - dqq);
            a_row[ki] = a;
            ds_row[ki] = ds;
            cf_accp[ki] += ds;
          }
          // dQ[qi] = (dS[qi] @ K) * sc
          matmul_nn_row<HD>(st.dq_buf.data(), ds_row, st.k.data(), nk, nd, sc);
          const int rq = tk.row(n, st.q_idx[qi]);
          std::memcpy(&qkv_adj(rq, qo), st.dq_buf.data(), nd * sizeof(Net));

          // Rank-1 outer updates into L1-resident dK and dV: unit-stride SIMD along nd!
          const Net* __restrict__ q_row = st.q.data() + std::size_t(qi) * nd;
          const Net* __restrict__ do_row = st.d_o.data() + std::size_t(qi) * nd;
          for (int ki = 0; ki < nk; ++ki) {
            const Net dsv = ds_row[ki] * sc;
            const Net av = a_row[ki];
            Net* __restrict__ dk_row = st.dk_buf.data() + std::size_t(ki) * nd;
            Net* __restrict__ dv_row = st.dv_buf.data() + std::size_t(ki) * nd;
#if defined(_OPENMP)
#pragma omp simd
#endif
            for (int d = 0; d < nd; ++d) {
              dk_row[d] += dsv * q_row[d];
              dv_row[d] += av * do_row[d];
            }
          }
        }

        for (int ki = 0; ki < nk; ++ki) {
          const int k = st.k_idx[ki], rk = tk.row(n, k);
          cfh(n * S + k, h) = cf_accp[ki];
          std::memcpy(&qkv_adj(rk, ko), st.dk_buf.data() + std::size_t(ki) * nd, nd * sizeof(Net));
          std::memcpy(&qkv_adj(rk, vo), st.dv_buf.data() + std::size_t(ki) * nd, nd * sizeof(Net));
        }
      });
}

}  // namespace cpu_attn
#endif

// Replace the central row with metatrain's smooth_cutoff_attention.
// For 0 < f < 1 its score is L + log f - softplus(log(1 - f) + L - O),
// where O = logsumexp(L + P log f) over the other keys.
constexpr Net kLogitCap = Net(5);
constexpr Net kEstablishedPower = Net(8);
constexpr Net kTinyFactor = Net(1e-15);  // below it, log f passes no gradient

KOKKOS_INLINE_FUNCTION Net softplus(Net u) {
  return u > Net(0) ? u + Kokkos::log1p(Kokkos::exp(-u)) : Kokkos::log1p(Kokkos::exp(u));
}
KOKKOS_INLINE_FUNCTION Net sigmoid(Net u) { return Net(1) / (Net(1) + Kokkos::exp(-u)); }

// Exclude j before summing to avoid cancellation when it dominates.
KOKKOS_INLINE_FUNCTION Net log_others(const Net* x, int cnt, int j) {
  Net mx = kOff;
  for (int k = 0; k < cnt; ++k)
    if (k != j && x[k] > mx) mx = x[k];
  if (off(mx)) return kOff;
  Net sum = Net(0);
  for (int k = 0; k < cnt; ++k)
    if (k != j && !off(x[k])) sum += Kokkos::exp(x[k] - mx);
  return mx + Kokkos::log(sum);
}

struct CentralRow {
  View2D qkv, cf_seq;
  Tokens tk;
  int S, H, hd;
  Net sc;
  int level;
  std::size_t bytes;

  KOKKOS_INLINE_FUNCTION static std::size_t values(int S) { return 7 * std::size_t(S); }

  KOKKOS_INLINE_FUNCTION void weights(const Member& m, int n, int h, Net* L, Net* x, Net* O, Net* w) const {
    const int D = H * hd, cnt = tk.count(n), row0 = tk.row(n, 0);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, cnt), [&](int j) {
      const int rj = tk.row(n, j);
      Net l = Net(0);
      for (int d = 0; d < hd; ++d) l += qkv(row0, h * hd + d) * qkv(rj, D + h * hd + d);
      const Net f = cf_seq(n, j);
      L[j] = kLogitCap * Kokkos::tanh(l * sc / kLogitCap);
      x[j] = f > Net(0) ? L[j] + kEstablishedPower * Kokkos::log(f) : kOff;
    });
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, cnt), [&](int j) {
      const Net f = cf_seq(n, j);
      const bool partial = f > Net(0) && f < Net(1);
      O[j] = partial ? log_others(x, cnt, j) : Net(0);
      w[j] = f >= Net(1) ? L[j] : partial ? L[j] + Kokkos::log(f) - softplus(Kokkos::log1p(-f) + L[j] - O[j]) : kOff;
    });
    m.team_barrier();
    Net mx = kOff, sum = Net(0);
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(m, cnt), [&](int j, Net& v) { v = w[j] > v ? w[j] : v; }, Kokkos::Max<Net>(mx));
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(m, cnt), [&](int j, Net& v) { v += off(w[j]) ? Net(0) : Kokkos::exp(w[j] - mx); }, sum);
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, cnt),
                         [&](int j) { w[j] = off(w[j]) ? Net(0) : Kokkos::exp(w[j] - mx) / sum; });
    m.team_barrier();
  }
};

struct CentralForward {
  CentralRow r;
  View2D merged;

  KOKKOS_INLINE_FUNCTION void operator()(const Member& m) const {
    const int n = m.league_rank() / r.H, h = m.league_rank() % r.H, hd = r.hd, D = r.H * hd;
    const int cnt = r.tk.count(n), row0 = r.tk.row(n, 0);
    Net* L = scratch(m, r.level, r.bytes);
    Net *x = L + r.S, *O = x + r.S, *w = O + r.S;
    r.weights(m, n, h, L, x, O, w);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, hd), [&](int d) {
      Net acc = Net(0);
      for (int j = 0; j < cnt; ++j) acc += w[j] * r.qkv(r.tk.row(n, j), 2 * D + h * hd + d);
      merged(row0, h * hd + d) = acc;
    });
  }
};

// a is the adjoint of O. X collects the contributions from the other keys.
struct CentralBackward {
  CentralRow r;
  View2D g0, qkv_adj, cfh;

  KOKKOS_INLINE_FUNCTION void operator()(const Member& m) const {
    const int n = m.league_rank() / r.H, h = m.league_rank() % r.H, hd = r.hd, D = r.H * hd, S = r.S;
    const int cnt = r.tk.count(n), row0 = r.tk.row(n, 0);
    Net* L = scratch(m, r.level, r.bytes);
    Net *x = L + S, *O = x + S, *w = O + S, *ds = w + S, *a = ds + S, *dl = a + S;
    r.weights(m, n, h, L, x, O, w);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, cnt), [&](int j) {
      const int rj = r.tk.row(n, j);
      Net dw = Net(0);
      for (int d = 0; d < hd; ++d) dw += g0(n, h * hd + d) * r.qkv(rj, 2 * D + h * hd + d);
      ds[j] = dw;
    });
    m.team_barrier();
    Net dq = Net(0);
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(m, cnt), [&](int j, Net& v) { v += w[j] * ds[j]; }, dq);
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, cnt), [&](int j) {
      const Net f = r.cf_seq(n, j);
      ds[j] = w[j] * (ds[j] - dq);
      a[j] = f > Net(0) && f < Net(1) ? ds[j] * sigmoid(Kokkos::log1p(-f) + L[j] - O[j]) : Net(0);
    });
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, cnt), [&](int k) {
      const Net f = r.cf_seq(n, k);
      dl[k] = Net(0);
      if (f <= Net(0)) return;
      Net X = Net(0);
      for (int j = 0; j < cnt; ++j)
        if (j != k && a[j] != Net(0)) X += a[j] * Kokkos::exp(x[k] - O[j]);
      Net dL = X, dlf = kEstablishedPower * X, share = Net(0);
      if (f >= Net(1)) {
        dL += ds[k];
      } else {
        const Net sg = sigmoid(Kokkos::log1p(-f) + L[k] - O[k]);
        dL += ds[k] * (Net(1) - sg);
        dlf += ds[k];
        share = f * ds[k] * sg / (Net(1) - f);
      }
      if (f > kTinyFactor) share += dlf;
      const Net t = L[k] / kLogitCap;
      dl[k] = dL * (Net(1) - t * t) * r.sc;
      cfh(n * S + k, h) += share;
      const int rk = r.tk.row(n, k);
      for (int d = 0; d < hd; ++d) {
        qkv_adj(rk, D + h * hd + d) += dl[k] * r.qkv(row0, h * hd + d);
        qkv_adj(rk, 2 * D + h * hd + d) += w[k] * g0(n, h * hd + d);
      }
    });
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, hd), [&](int d) {
      Net acc = Net(0);
      for (int k = 0; k < cnt; ++k) acc += dl[k] * r.qkv(r.tk.row(n, k), D + h * hd + d);
      qkv_adj(row0, h * hd + d) += acc;
    });
  }
};

template <int HD>
void attention_impl(Workspace& ws, const std::string& key, View2D out, View2D qkv, View2D cf_seq,
                    const WeightRef& w_out, View1D b_out, const Tokens& tk, int S, int H, int hd,
                    double temperature, bool save, bool smooth) {
  const int D = H * hd, N = tk.N, T = qkv.extent(0);
  const Net sc = Net(1.0 / (Kokkos::sqrt((double) hd) * temperature));
  Workspace::Scope scope(ws);
  View2D merged = save ? ws.n2(key + ":merged", T, D) : ws.tmp(T, D);
  View2D ml = save ? ws.n2(key + ":ml", N * H * S, 2) : View2D();
  auto finish = [&] {
    if (smooth) {
      const Teams t = teams(N, H, S, CentralRow::values(S));
      const CentralRow row{qkv, cf_seq, tk, S, H, hd, sc, t.level, t.bytes};
      Kokkos::parallel_for("attn_central", t.policy, CentralForward{row, merged});
    }
    zero_dead(merged, tk);
    linear(out, merged, w_out, b_out);
  };
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  if (N > 0 && !smooth) {
    cpu_attn::forward<HD>(ws, qkv, cf_seq, merged, ml, tk, S, H, hd, sc, save);
    return finish();
  }
#endif
#if defined(PET_MFMA)
  if constexpr (HD > 0 && HD % 16 == 0)
    if (N > 0 && !smooth) {
      const bool fp16 = attention_mode() == AttentionMode::FP16;
      mfma::run("attention", [&](hipStream_t st) {
        if (fp16)
          hipLaunchKernelGGL((mfma::forward<HD, true>), dim3(N * H * ((S + 15) / 16)), dim3(64), 0, st, qkv.data(),
                             int(qkv.stride(0)), tk.off.data(), N, 0, N, cf_seq.data(), int(cf_seq.stride(0)),
                             merged.data(), int(merged.stride(0)), save ? ml.data() : nullptr, S, H, float(sc),
                             int(save));
        else
          hipLaunchKernelGGL((mfma::forward<HD, false>), dim3(N * H * ((S + 15) / 16)), dim3(64), 0, st, qkv.data(),
                             int(qkv.stride(0)), tk.off.data(), N, 0, N, cf_seq.data(), int(cf_seq.stride(0)),
                             merged.data(), int(merged.stride(0)), save ? ml.data() : nullptr, S, H, float(sc),
                             int(save));
      });
      return finish();
    }
#endif
#if defined(PET_TC)
  if constexpr (HD > 0 && HD % 8 == 0)
    if (tc::usable(tc::forward_floats<HD>(S), true)) {
      const bool x3 = attention_mode() == AttentionMode::TF32x3;
      tc::run("attention", x3 ? tc::forward<HD, true> : tc::forward<HD, false>, N * H, (S + 15) / 16 * 32, sizeof(float) * tc::forward_floats<HD>(S),
              (const float*) qkv.data(), int(qkv.stride(0)), (const int*) tk.off.data(), N,
              (const float*) cf_seq.data(), int(cf_seq.stride(0)), merged.data(), int(merged.stride(0)),
              save ? ml.data() : nullptr, save ? int(ml.stride(0)) : 0, S, H, float(sc), int(smooth));
      return finish();
    }
#endif
  launch("attention", Forward<HD>{qkv, cf_seq, merged, ml, tk, S, H, hd, sc, save, 0, 0, smooth}, N, H, S,
         2 * std::size_t(S) * hd + S);
  finish();
}

// The backward, as the forward runs: nothing S x S is ever stored. With
// A = softmax weights (recomputed from the saved max m and 1/sum per query) and
// dS = A (dO.v - dO.out), the score adjoint before the scale:
//   queries, per (atom, head, query): dQ = sc sum_k dS K, and dO.out (Dq), kept;
//   keys, per (atom, head, key): dK = sc sum_q dS Q, dV = sum_q A dO, and the
//     key's dS summed over queries, the cf adjoint's share from this head;
//   cf, per (atom, key): those shares, summed over heads.
// Each pass recomputes q.k and dO.v for its pairs. Every sum has one owner and a
// fixed order: nothing is atomic.

template <int HD>
struct Queries {
  View2D qkv, dmerged, merged, ml, dq_out, cf_seq, qkv_adj;
  Tokens tk;
  int S, H, hd;
  Net sc;
  int level = 0;
  std::size_t bytes = 0;
  bool smooth = false;

  KOKKOS_INLINE_FUNCTION void token(int n, int h, int sq, Rows K, Rows V, LogCf lcf) const {
    constexpr int CAP = HD > 0 ? HD : kMaxHeadDim;
    const int nd = HD > 0 ? HD : hd, qo = h * hd, cnt = tk.count(n);
    const int si = (n * H + h) * S + sq;
    if (sq >= cnt) return (void) (dq_out(si, 0) = Net(0));  // no row
    const int row_q = tk.row(n, sq);
    const Net m = ml(si, 0), invl = ml(si, 1);
    Net q[CAP], dout[CAP], dq[CAP];
    load_row<HD>(q, &qkv(row_q, qo), nd);
    load_row<HD>(dout, &dmerged(row_q, qo), nd);
    const Net Dq = dot_row<HD>(&merged(row_q, qo), dout, nd);
    for (int d = 0; d < nd; ++d) dq[d] = Net(0);
    dq_out(si, 0) = Dq;
    if (invl > Net(0))  // else a query on an edge at its cutoff: no weights, no adjoints
      for (int k = 0; k < cnt; ++k) {
        const Net lc = smooth && k == sq ? Net(0) : lcf(k);
        if (off(lc)) continue;  // padding key
        const Net a = fast_exp(dot_row<HD>(K(k), q, nd) * sc + lc - m) * invl;
        const Net ds = a * (dot_row<HD>(V(k), dout, nd) - Dq) * sc;
        axpby_row<HD>(dq, Net(1), ds, K(k), nd);
      }
    for (int d = 0; d < nd; ++d) qkv_adj(row_q, qo + d) = dq[d];
  }
  KOKKOS_INLINE_FUNCTION void operator()(const Member& m) const {
    const int n = m.league_rank() / H, h = m.league_rank() % H, nd = HD > 0 ? HD : hd, D = H * hd;
    Net* sk = scratch(m, level, bytes);
    Net* sv = sk + S * nd;
    Net* slc = sv + S * nd;
    stage<HD>(m, sk, qkv, tk, n, S, D + h * hd, nd);
    stage<HD>(m, sv, qkv, tk, n, S, 2 * D + h * hd, nd);
    stage_log_cf(m, slc, cf_seq, n, S);
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S), [&](int sq) {
      token(n, h, sq, staged(sk, nd), staged(sv, nd), LogCf{slc, nullptr});
    });
  }
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const int sq = i % S, h = (i / S) % H, n = i / (S * H), D = H * hd;
    token(n, h, sq, rows(qkv, tk, n, D + h * hd), rows(qkv, tk, n, 2 * D + h * hd), LogCf{nullptr, &cf_seq(n, 0)});
  }
};

// The keys pass: dK and the key's cf share (DK), and dV (DV), from every query
// of its atom and head (their rows, output adjoints, max, 1/sum and Dq).
template <int HD, bool DK, bool DV>
struct Keys {
  View2D qkv, dmerged, ml, dq_out, cf_seq, qkv_adj, cfh;
  Tokens tk;
  int S, H, hd;
  Net sc;
  int level = 0;
  std::size_t bytes = 0;
  bool smooth = false;

  // Per query: max, 1/sum and Dq, each at its stride.
  struct Stats {
    const Net *m, *l, *d;
    std::size_t sm, sd;
  };
  KOKKOS_INLINE_FUNCTION void token(int n, int h, int sk, Rows Q, Rows G, Stats st) const {
    constexpr int CAP = HD > 0 ? HD : kMaxHeadDim;
    const int nd = HD > 0 ? HD : hd, D = H * hd, ko = D + h * hd, vo = 2 * D + h * hd, cnt = tk.count(n);
    if (sk >= cnt) {  // no row; its cf share is zero
      if constexpr (DK) cfh(n * S + sk, h) = Net(0);
      return;
    }
    const int row_k = tk.row(n, sk);
    Net k[CAP], v[DK ? CAP : 1], dk[DK ? CAP : 1], dv[DV ? CAP : 1];
    Net cf_acc = Net(0);
    for (int d = 0; d < nd; ++d) {
      if constexpr (DK) dk[d] = Net(0);
      if constexpr (DV) dv[d] = Net(0);
    }
    const Net cf = cf_seq(n, sk);
    if (cf > Net(0)) {  // else a padding key: no query sees it
      const Net lcf = fast_log(cf);
      load_row<HD>(k, &qkv(row_k, ko), nd);
      if constexpr (DK) load_row<HD>(v, &qkv(row_k, vo), nd);
      for (int q = 0; q < cnt; ++q) {
        const Net invl = st.l[q * st.sm];
        if (invl <= Net(0)) continue;  // padding query
        const bool self = smooth && q == sk;
        const Net a = fast_exp(dot_row<HD>(Q(q), k, nd) * sc + (self ? Net(0) : lcf) - st.m[q * st.sm]) * invl;
        Net ds = Net(0);
        if constexpr (DK) ds = a * (dot_row<HD>(G(q), v, nd) - st.d[q * st.sd]);
        if constexpr (!DV) reread();
        if constexpr (DK) axpby_row<HD>(dk, Net(1), ds * sc, Q(q), nd);
        if constexpr (DV) axpby_row<HD>(dv, Net(1), a, G(q), nd);
        if (!self) cf_acc += ds;
      }
    }
    for (int d = 0; d < nd; ++d) {
      if constexpr (DK) qkv_adj(row_k, ko + d) = dk[d];
      if constexpr (DV) qkv_adj(row_k, vo + d) = dv[d];
    }
    if constexpr (DK) cfh(n * S + sk, h) = cf_acc;
  }
  KOKKOS_INLINE_FUNCTION void operator()(const Member& m) const {
    const int n = m.league_rank() / H, h = m.league_rank() % H, nd = HD > 0 ? HD : hd;
    Net* sq_ = scratch(m, level, bytes);
    Net* sg = sq_ + S * nd;
    Net* sm = sg + S * nd;
    Net* sl = sm + S;
    Net* sd = sl + S;
    stage<HD>(m, sq_, qkv, tk, n, S, h * hd, nd);
    stage<HD>(m, sg, dmerged, tk, n, S, h * hd, nd);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S), [&](int r) {
      const int si = (n * H + h) * S + r;
      sm[r] = ml(si, 0), sl[r] = ml(si, 1), sd[r] = dq_out(si, 0);
    });
    m.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S), [&](int sk) {
      token(n, h, sk, staged(sq_, nd), staged(sg, nd), Stats{sm, sl, sd, 1, 1});
    });
  }
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const int sk = i % S, h = (i / S) % H, n = i / (S * H), b = (n * H + h) * S;
    token(n, h, sk, rows(qkv, tk, n, h * hd), rows(dmerged, tk, n, h * hd),
          Stats{&ml(b, 0), &ml(b, 1), &dq_out(b, 0), ml.stride(0), dq_out.stride(0)});
  }
};

// On CUDA, when they fit fast scratch, the backward as small dense products in
// one team of kPairThreads per (atom, head): its queries, keys, values and
// output adjoints staged once, and S x S tables of the weights A and of dS, a
// thread per (query, key) pair; then dQ, dK, dV and the cf shares, a thread per
// output and four dims, each a sum over the S tokens in order. The rows are
// staged with a pitch of head_dim + 4, so a pair phase's threads, which read
// different rows, hit different banks. On an RTX 4080 SUPER, pet-mad-s water
// 648, 773 -> 485 us per layer against the two passes below, at a quarter
// occupancy, held there by the scratch.
constexpr int kPairThreads = 128;

std::size_t shared_per_sm() {
  int b = 0;
#if defined(KOKKOS_ENABLE_CUDA)
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
#endif
  return std::size_t(b);
}

template <int HD>
struct Pairs {
  View2D qkv, dmerged, merged, ml, cf_seq, qkv_adj, cfh;
  Tokens tk;
  int S, H, hd;
  Net sc;
  int level = 0;
  std::size_t bytes = 0;
  bool smooth = false;

  static int pitch(int hd) { return hd + 4; }
  static std::size_t values(int S, int hd) { return 4 * std::size_t(S) * pitch(hd) + 2 * std::size_t(S) * S + 4 * S; }

  KOKKOS_INLINE_FUNCTION void operator()(const Member& m) const {
    const int n = m.league_rank() / H, h = m.league_rank() % H, nd = HD > 0 ? HD : hd, D = H * hd;
    const int P = HD > 0 ? HD + 4 : hd + 4;
    Net* sq_ = scratch(m, level, bytes);
    Net* sk = sq_ + S * P;
    Net* sv = sk + S * P;
    Net* sg = sv + S * P;
    Net* sa = sg + S * P;  // A[q][k]
    Net* sds = sa + S * S;  // dS[q][k], before the scale
    Net* slc = sds + S * S;
    Net* sm = slc + S;
    Net* sl = sm + S;
    Net* sd = sl + S;
    const int cnt = tk.count(n);
    // The four rows' slices together, so a thread has all its loads in flight;
    // the slots past the atom's tokens zero.
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S * (nd / 4)), [&](int t) {
      const int r = t / (nd / 4), c = (t % (nd / 4)) * 4, o = r * P + c, row = r < cnt ? tk.row(n, r) : 0;
      Net4 q{}, k{}, v{}, g{};
      if (r < cnt) {
        q = ld4(&qkv(row, h * hd + c)), k = ld4(&qkv(row, D + h * hd + c));
        v = ld4(&qkv(row, 2 * D + h * hd + c)), g = ld4(&dmerged(row, h * hd + c));
      }
      *reinterpret_cast<Net4*>(sq_ + o) = q, *reinterpret_cast<Net4*>(sk + o) = k;
      *reinterpret_cast<Net4*>(sv + o) = v, *reinterpret_cast<Net4*>(sg + o) = g;
    });
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S), [&](int r) {
      const int si = (n * H + h) * S + r;
      const Net cf = cf_seq(n, r);
      slc[r] = cf > Net(0) ? fast_log(cf) : kOff;
      sm[r] = ml(si, 0), sl[r] = ml(si, 1);
      Net dq = Net(0);  // Dq = dO.out, from global memory
      for (int d = 0; d < (r < cnt ? nd : 0); d += 4) {
        const int row = tk.row(n, r);
        const Net4 g = ld4(&dmerged(row, h * hd + d)), o = ld4(&merged(row, h * hd + d));
        dq += g.v[0] * o.v[0] + g.v[1] * o.v[1] + g.v[2] * o.v[2] + g.v[3] * o.v[3];
      }
      sd[r] = dq;
    });
    m.team_barrier();
    // A and dS per pair; zero for a padding query or key.
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S * S), [&](int t) {
      const int q = t / S, k = t % S;
      const Net invl = sl[q], lc = slc[k];
      Net a = Net(0), ds = Net(0);
      if (invl > Net(0) && !off(lc)) {
        Net s = Net(0), dp = Net(0);
        for (int d = 0; d < nd; d += 4) {
          const Net4 x = ld4(sq_ + q * P + d), y = ld4(sk + k * P + d), g = ld4(sg + q * P + d), v = ld4(sv + k * P + d);
          for (int j = 0; j < 4; ++j) s += x.v[j] * y.v[j], dp += g.v[j] * v.v[j];
        }
        a = fast_exp(s * sc + (smooth && q == k ? Net(0) : lc) - sm[q]) * invl;
        ds = a * (dp - sd[q]);
      }
      sa[t] = a, sds[t] = ds;
    });
    m.team_barrier();
    // dQ = sc dS K, dK = sc dS^T Q, dV = A^T dO: a thread per (token, four dims).
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, 3 * S * (nd / 4)), [&](int t) {
      const int which = t / (S * (nd / 4)), r = (t / (nd / 4)) % S, d = (t % (nd / 4)) * 4;
      if (r >= cnt) return;
      // Row r of dS (which 0), or column r of dS or A, against the rows of K, Q or dO.
      const Net* w = which == 0 ? sds + r * S : which == 1 ? sds + r : sa + r;
      const int ws = which == 0 ? 1 : S;
      const Net* x = (which == 0 ? sk : which == 1 ? sq_ : sg) + d;
      Net acc[4] = {Net(0), Net(0), Net(0), Net(0)};
      for (int j = 0; j < S; ++j) {
        const Net c = w[j * ws];
        const Net4 y = ld4(x + j * P);
        for (int i = 0; i < 4; ++i) acc[i] += c * y.v[i];
      }
      const Net f = which == 2 ? Net(1) : sc;
      *reinterpret_cast<Net4*>(&qkv_adj(tk.row(n, r), which * D + h * hd + d)) = {{acc[0] * f, acc[1] * f, acc[2] * f, acc[3] * f}};
    });
    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, S), [&](int k) {
      Net acc = Net(0);
      for (int q = 0; q < S; ++q)
        if (!(smooth && q == k)) acc += sds[q * S + k];
      cfh(n * S + k, h) = acc;
    });
  }
};

template <int HD>
void attention_bwd_impl(Workspace& ws, const std::string& key, View2D in_adj, View2D cf_seq_adj,
                        View2D out_adj, View2D qkv, View2D cf_seq, const WeightRef& w_in,
                        const WeightRef& w_out, const Tokens& tk, int S, int H, int hd, double temperature,
                        Net beta, bool smooth) {
  const int D = H * hd, N = tk.N, T = qkv.extent(0);
  const Net sc = Net(1.0 / (Kokkos::sqrt((double) hd) * temperature));
  Workspace::Scope scope(ws);
  View2D dmerged = ws.tmp(T, D);
  linear_bwd(dmerged, out_adj, w_out, 0);
  View2D qkv_adj = ws.tmp(T, 3 * D);
  View2D cfh = ws.tmp(N * S, H);  // per key and head: the cf adjoint's share
  View2D dq_out = ws.tmp(N * H * S, 1);  // per query and head: dO.out
  View2D merged = ws.peek2(key + ":merged"), ml = ws.peek2(key + ":ml");
  // Only CentralBackward should propagate the central row's adjoint.
  View2D g0 = smooth ? ws.tmp(N, D) : View2D();
  if (smooth)
    Kokkos::parallel_for(
        "attn_central_adj", RangePolicy(0, N * D), KOKKOS_LAMBDA(int i) {
          g0(i / D, i % D) = dmerged(i / D, i % D);
          dmerged(i / D, i % D) = Net(0);
        });
  // Last: the cf shares summed over heads, and the input's adjoint.
  auto cf_and_input_adjoint = [&] {
    if (smooth) {
      const Teams t = teams(N, H, S, CentralRow::values(S));
      const CentralRow row{qkv, cf_seq, tk, S, H, hd, sc, t.level, t.bytes};
      Kokkos::parallel_for("attn_central_bwd", t.policy, CentralBackward{row, g0, qkv_adj, cfh});
    }
    Kokkos::parallel_for(
        "attn_bwd_cf", RangePolicy(0, N * S), KOKKOS_LAMBDA(int i) {
          const int sk = i % S, n = i / S;
          const Net cf = cf_seq(n, sk);
          if (cf <= Net(0)) return;
          Net total = Net(0);
          for (int h = 0; h < H; ++h) total += cfh(n * S + sk, h);
          cf_seq_adj(n, sk) += total / cf;
        });
    zero_dead(qkv_adj, tk);
    linear_bwd(in_adj, qkv_adj, w_in, beta);
  };

#if defined(PET_MFMA)
  if constexpr (HD > 0 && HD % 16 == 0)
    if (N > 0 && !smooth) {
      const bool fp16 = attention_mode() == AttentionMode::FP16;
      mfma::run("attn_bwd", [&](hipStream_t st) {
        if (fp16)
          hipLaunchKernelGGL((mfma::backward<HD, true>), dim3(2 * N * H * ((S + 15) / 16)), dim3(64), 0, st, qkv.data(),
                             int(qkv.stride(0)), tk.off.data(), N, 0, N, dmerged.data(), merged.data(),
                             int(merged.stride(0)), ml.data(), cf_seq.data(), int(cf_seq.stride(0)), qkv_adj.data(),
                             int(qkv_adj.stride(0)), cfh.data(), S, H, float(sc));
        else
          hipLaunchKernelGGL((mfma::backward<HD, false>), dim3(2 * N * H * ((S + 15) / 16)), dim3(64), 0, st,
                             qkv.data(), int(qkv.stride(0)), tk.off.data(), N, 0, N, dmerged.data(), merged.data(),
                             int(merged.stride(0)), ml.data(), cf_seq.data(), int(cf_seq.stride(0)), qkv_adj.data(),
                             int(qkv_adj.stride(0)), cfh.data(), S, H, float(sc));
      });
      cf_and_input_adjoint();
      return;
    }
#endif
#if defined(PET_TC)
  if constexpr (HD > 0 && HD % 8 == 0)
    if (tc::usable(tc::backward_floats<HD>(S), true)) {
      const bool x3 = attention_mode() == AttentionMode::TF32x3;
      tc::run("attn_bwd", x3 ? tc::backward<HD, true> : tc::backward<HD, false>, N * H, (S + 15) / 16 * 32, sizeof(float) * tc::backward_floats<HD>(S),
              (const float*) qkv.data(), int(qkv.stride(0)), (const int*) tk.off.data(), N,
              (const float*) dmerged.data(), (const float*) merged.data(), int(merged.stride(0)),
              (const float*) ml.data(), int(ml.stride(0)),
              (const float*) cf_seq.data(), int(cf_seq.stride(0)), qkv_adj.data(), int(qkv_adj.stride(0)),
              cfh.data(), S, H, float(sc), int(smooth));
      cf_and_input_adjoint();
      return;
    }
#endif
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  if (N > 0 && !smooth) {
    cpu_attn::backward<HD>(ws, qkv, dmerged, merged, ml, cf_seq, qkv_adj, cfh, tk, S, H, hd, sc);
    cf_and_input_adjoint();
    return;
  }
#endif
  if constexpr (kStaged) {
    // Where two teams fit an SM's shared memory (with the driver's 1 KiB each),
    // or head_dim is 48 or more, where the two passes' per-thread arrays spill.
    // With one team per SM and a small head the two passes are faster: pet-mols-s
    // (S = 51, head_dim 32) 1.11 against 1.42 ms per layer; but pet-omat-l
    // (S = 49, head_dim 64) 4.9 against 2.3 for the pairs.
    static const std::size_t sm_bytes = shared_per_sm();
    const std::size_t pb = sizeof(Net) * Pairs<HD>::values(S, hd) + 16;
    if (hd % 4 == 0 && pb <= std::size_t(AttnPolicy::scratch_size_max(0)) && (2 * (pb + 1024) <= sm_bytes || hd >= 48)) {
      Kokkos::parallel_for("attn_bwd", AttnPolicy(N * H, kPairThreads).set_scratch_size(0, Kokkos::PerTeam(pb)),
                           Pairs<HD>{qkv, dmerged, merged, ml, cf_seq, qkv_adj, cfh, tk, S, H, hd, sc, 0, pb, smooth});
      cf_and_input_adjoint();
      return;
    }
  }
  launch("attn_bwd_queries",
         Queries<HD>{qkv, dmerged, merged, ml, dq_out, cf_seq, qkv_adj, tk, S, H, hd, sc, 0, 0, smooth}, N, H, S,
         2 * std::size_t(S) * hd + S);

  // From head_dim 32, one keys pass holding k, v, dk and dv takes 374 registers
  // on an MI250X GCD and runs one wave per SIMD; as two passes (dK with the cf
  // share, then dV) they run two and four, the keys' share of a pet-mols-s step
  // 40% less. At 16 the one pass already runs two, and on NVIDIA it fits.
#if defined(KOKKOS_ENABLE_HIP)
  constexpr bool split = HD >= 32;
#else
  constexpr bool split = false;
#endif
  const std::size_t kv = 2 * std::size_t(S) * hd + 3 * S;
  auto keys = [&](auto tag) {
    return decltype(tag){qkv, dmerged, ml, dq_out, cf_seq, qkv_adj, cfh, tk, S, H, hd, sc, 0, 0, smooth};
  };
  if constexpr (split) {
    launch("attn_bwd_keys", keys(Keys<HD, true, false>{}), N, H, S, kv);
    launch("attn_bwd_values", keys(Keys<HD, false, true>{}), N, H, S, kv);
  } else {
    launch("attn_bwd_keys", keys(Keys<HD, true, true>{}), N, H, S, kv);
  }

  cf_and_input_adjoint();
}

}  // namespace

bool attention_tan_fast(View2D merged_t, View2D pbar, View2D qkv, View2D qkv_t, View2D merged, View2D ml,
                        View2D cf_seq, View2D cf_t, const Tokens& tk, int S, int H, int hd, double temperature,
                        int K) {
#if defined(PET_TC)
  const int N = tk.N, T = qkv.extent(0);
  const float sc = float(1.0 / (std::sqrt((double) hd) * temperature));
  bool ran = false;
  with_head_dim(hd, [&](auto hdc) {
    constexpr int HD = decltype(hdc)::value;
    if constexpr (HD > 0 && HD % 8 == 0)
      if (tc::usable(tc::tan_floats<HD>(S))) {
        tc::run("hv_attn_tc", tc::tan_forward<HD>, K * N * H, (S + 15) / 16 * 32, sizeof(float) * tc::tan_floats<HD>(S),
                (const float*) qkv.data(), (const float*) qkv_t.data(), int(qkv.stride(0)), (const int*) tk.off.data(),
                N, T, (const float*) merged.data(), int(merged.stride(0)), (const float*) ml.data(), int(ml.stride(0)),
                (const float*) cf_seq.data(), (const float*) cf_t.data(), int(cf_seq.stride(0)), merged_t.data(),
                int(merged_t.stride(0)), pbar.data(), S, H, sc);
        ran = true;
      }
  });
  return ran;
#elif defined(PET_MFMA)
  const int N = tk.N, T = qkv.extent(0);
  const float sc = float(1.0 / (std::sqrt((double) hd) * temperature));
  bool ran = false;
  with_head_dim(hd, [&](auto hdc) {
    constexpr int HD = decltype(hdc)::value;
    if constexpr (HD > 0 && HD % 16 == 0)
      ran = mfma::with_tan_blocks<HD>(S, [&](auto nb) {
        mfma::run("hv_attn_mfma", [&](hipStream_t st) {
          hipLaunchKernelGGL((mfma::tan_forward<HD, decltype(nb)::value>), dim3(K * N * H), dim3(64), 0, st, qkv.data(),
                             qkv_t.data(), int(qkv.stride(0)), tk.off.data(), N, T, merged.data(),
                             int(merged.stride(0)), ml.data(), cf_seq.data(), cf_t.data(), int(cf_seq.stride(0)),
                             merged_t.data(), int(merged_t.stride(0)), pbar.data(), S, H, sc);
        });
      });
  });
  return ran;
#else
  (void) merged_t, (void) pbar, (void) qkv, (void) qkv_t, (void) merged, (void) ml, (void) cf_seq, (void) cf_t;
  (void) tk, (void) S, (void) H, (void) hd, (void) temperature, (void) K;
  return false;
#endif
}

bool attention_bwd_tan_fast(Workspace& ws, View2D qkv_adj_t, View2D cf_adj_t, View2D dm, View2D dm_t, View2D qkv,
                            View2D qkv_t, View2D merged, View2D merged_t, View2D ml, View2D pbar, View2D cf_seq,
                            View2D cf_t, const Tokens& tk, int S, int H, int hd, double temperature, int K) {
#if defined(PET_MFMA) || defined(PET_TC)
  const int N = tk.N, T = qkv.extent(0);
  const float sc = float(1.0 / (std::sqrt((double) hd) * temperature));
  Workspace::Scope scope(ws);
  View2D dq = ws.tmp(K * N * H * S, 2), cfh = ws.tmp(K * N * S, 2 * H);
  bool ran = false;
#if defined(PET_TC)
  (void) dq, (void) T;
  with_head_dim(hd, [&](auto hdc) {
    constexpr int HD = decltype(hdc)::value;
    if constexpr (HD > 0 && HD % 8 == 0)
      if (tc::usable(tc::tan_floats<HD>(S))) {
        tc::run("hv_attn_bwd_tc", tc::tan_backward<HD>, K * N * H, (S + 15) / 16 * 32,
                sizeof(float) * tc::tan_floats<HD>(S), (const float*) qkv.data(), (const float*) qkv_t.data(),
                int(qkv.stride(0)), (const int*) tk.off.data(), N, T, (const float*) dm.data(),
                (const float*) dm_t.data(), (const float*) merged.data(), (const float*) merged_t.data(),
                int(dm.stride(0)), (const float*) ml.data(), int(ml.stride(0)), (const float*) pbar.data(),
                (const float*) cf_seq.data(), (const float*) cf_t.data(), int(cf_seq.stride(0)), qkv_adj_t.data(),
                int(qkv_adj_t.stride(0)), cfh.data(), S, H, sc);
        ran = true;
      }
  });
#else
  with_head_dim(hd, [&](auto hdc) {
    constexpr int HD = decltype(hdc)::value;
    if constexpr (HD > 0 && HD % 16 == 0)
      ran = mfma::with_tan_blocks<HD>(S, [&](auto nb) {
        constexpr int NB = decltype(nb)::value;
        mfma::run("hv_attn_q_mfma", [&](hipStream_t st) {
          hipLaunchKernelGGL((mfma::tan_queries<HD, NB>), dim3(K * N * H), dim3(64), 0, st, qkv.data(), qkv_t.data(),
                             int(qkv.stride(0)), tk.off.data(), N, T, dm.data(), dm_t.data(), merged.data(),
                             merged_t.data(), int(dm.stride(0)), ml.data(), pbar.data(), cf_seq.data(), cf_t.data(),
                             int(cf_seq.stride(0)), qkv_adj_t.data(), int(qkv_adj_t.stride(0)), dq.data(), S, H, sc);
        });
        mfma::run("hv_attn_k_mfma", [&](hipStream_t st) {
          hipLaunchKernelGGL((mfma::tan_keys<HD, NB>), dim3(K * N * H), dim3(64), 0, st, qkv.data(), qkv_t.data(),
                             int(qkv.stride(0)), tk.off.data(), N, T, dm.data(), dm_t.data(), int(dm.stride(0)),
                             ml.data(), pbar.data(), dq.data(), cf_seq.data(), cf_t.data(), int(cf_seq.stride(0)),
                             qkv_adj_t.data(), int(qkv_adj_t.stride(0)), cfh.data(), S, H, sc);
        });
      });
  });
#endif
  if (!ran) return false;
  // The cf adjoint's tangent per key, the heads' shares summed:
  // d/dt (sum dS / cf) = (sum dS' - sum dS cf'/cf) / cf.
  Kokkos::parallel_for(
      "hv_attn_cf_mfma", RangePolicy(0, K * N * S), KOKKOS_LAMBDA(int i) {
        const int j = i % S, tn = i / S, n = tn % N;
        const Net c = cf_seq(n, j);
        if (c <= Net(0)) return;
        Net bs = Net(0), bst = Net(0);
        for (int h = 0; h < H; ++h) bs += cfh(i, h), bst += cfh(i, H + h);
        cf_adj_t(tn, j) += (bst - bs * cf_t(tn, j) / c) / c;
      });
  return true;
#else
  (void) ws, (void) qkv_adj_t, (void) cf_adj_t, (void) dm, (void) dm_t, (void) qkv, (void) qkv_t, (void) merged;
  (void) merged_t, (void) ml, (void) pbar, (void) cf_seq, (void) cf_t, (void) tk, (void) S, (void) H, (void) hd;
  (void) temperature, (void) K;
  return false;
#endif
}

bool detail::tf32_attention_available() {
#if defined(PET_TC)
  int dev = 0, major = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  return major >= 8;
#else
  return false;
#endif
}

bool detail::fast_tf32_device() {
#if defined(PET_TC)
  // The data-centre GPUs, whose TF32 tensor cores run several times their fp32
  // CUDA cores' rate (A100 8x, H100/H200 7x, B200 more): there three TF32
  // products for one fp32 one still win. On the others -- sm_86, sm_87, sm_89,
  // sm_12x -- TF32 runs at about the fp32 rate and 3xTF32 would lose.
  static const bool fast = [] {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return (major == 8 && minor == 0) || major == 9 || major == 10;
  }();
  return fast;
#else
  return false;
#endif
}

#if defined(PET_MFMA)
namespace {

// Runs of consecutive atoms, each of at most about `chunk` tokens (at least one
// atom), with their first edge: [n0, n1) and off(n0), off(n1).
struct Run {
  int n0, n1, e0, e1;
};
std::vector<Run> atom_runs(const Tokens& tk, int chunk) {
  auto off = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), IView1D(tk.off.data(), tk.N + 1));
  std::vector<Run> runs;
  for (int n0 = 0; n0 < tk.N;) {
    int n1 = n0 + 1;
    while (n1 < tk.N && (n1 + 1 - n0) + (off(n1 + 1) - off(n0)) <= chunk) ++n1;
    runs.push_back({n0, n1, off(n0), off(n1)});
    n0 = n1;
  }
  return runs;
}
View2D rows(const View2D& v, int r0, int r1) {
  return View2D(v.data() + std::size_t(r0) * v.extent(1), r1 - r0, v.extent(1));
}
// A run's qkv: its atoms' own rows, then their edges'.
void run_qkv(const QkvRows& make_qkv, View2D q, const Run& r, int N) {
  const int Nc = r.n1 - r.n0;
  make_qkv(rows(q, 0, Nc), r.n0, r.n1);
  if (r.e1 > r.e0) make_qkv(rows(q, Nc, Nc + r.e1 - r.e0), N + r.e0, N + r.e1);
}

}  // namespace
#endif

bool attention_chunks(int hd) {
#if defined(PET_MFMA)
  return hd % 16 == 0 && hd >= 16 && hd <= 80;  // with_head_dim's
#else
  return false;
#endif
}

bool attention_chunked(Workspace& ws, const std::string& key, View2D out, const QkvRows& make_qkv, View2D cf_seq,
                       const WeightRef& w_out, View1D b_out, const Tokens& tk, int S, int H, int hd,
                       double temperature, bool save, int chunk) {
#if defined(PET_MFMA)
  if (hd % 16 != 0 || tk.N == 0) return false;
  bool done = false;
  with_head_dim(hd, [&](auto hdc) {
    constexpr int HD = decltype(hdc)::value;
    if constexpr (HD > 0 && HD % 16 == 0) {
      const int D = H * hd, N = tk.N, T = out.extent(0);
      const float sc = float(Net(1.0 / (Kokkos::sqrt((double) hd) * temperature)));
      Workspace::Scope scope(ws);
      View2D merged = save ? ws.n2(key + ":merged", T, D) : ws.tmp(T, D);
      View2D ml = save ? ws.n2(key + ":ml", N * H * S, 2) : View2D();
      const bool fp16 = attention_mode() == AttentionMode::FP16;
      for (const Run& r : atom_runs(tk, chunk)) {
        Workspace::Scope run(ws);
        const int Nc = r.n1 - r.n0;
        View2D q = ws.tmp(Nc + r.e1 - r.e0, 3 * D);
        run_qkv(make_qkv, q, r, N);
        mfma::run("attention", [&](hipStream_t st) {
          if (fp16)
            hipLaunchKernelGGL((mfma::forward<HD, true>), dim3(Nc * H * ((S + 15) / 16)), dim3(64), 0, st, q.data(),
                               int(q.stride(0)), tk.off.data(), N, r.n0, Nc - r.e0, cf_seq.data(),
                               int(cf_seq.stride(0)), merged.data(), int(merged.stride(0)),
                               save ? ml.data() : nullptr, S, H, sc, int(save));
          else
            hipLaunchKernelGGL((mfma::forward<HD, false>), dim3(Nc * H * ((S + 15) / 16)), dim3(64), 0, st, q.data(),
                               int(q.stride(0)), tk.off.data(), N, r.n0, Nc - r.e0, cf_seq.data(),
                               int(cf_seq.stride(0)), merged.data(), int(merged.stride(0)),
                               save ? ml.data() : nullptr, S, H, sc, int(save));
        });
      }
      zero_dead(merged, tk);
      linear(out, merged, w_out, b_out);
      done = true;
    }
  });
  return done;
#else
  (void) ws, (void) key, (void) out, (void) make_qkv, (void) cf_seq, (void) w_out, (void) b_out, (void) tk, (void) S,
      (void) H, (void) hd, (void) temperature, (void) save, (void) chunk;
  return false;
#endif
}

bool attention_bwd_chunked(Workspace& ws, const std::string& key, View2D in_adj, View2D cf_seq_adj, View2D out_adj,
                           const QkvRows& make_qkv, View2D cf_seq, const WeightRef& w_in, const WeightRef& w_out,
                           const Tokens& tk, int S, int H, int hd, double temperature, Net beta, int chunk) {
#if defined(PET_MFMA)
  if (hd % 16 != 0 || tk.N == 0) return false;
  bool done = false;
  with_head_dim(hd, [&](auto hdc) {
    constexpr int HD = decltype(hdc)::value;
    if constexpr (HD > 0 && HD % 16 == 0) {
      const int D = H * hd, N = tk.N, T = in_adj.extent(0);
      const float sc = float(Net(1.0 / (Kokkos::sqrt((double) hd) * temperature)));
      Workspace::Scope scope(ws);
      View2D cfh = ws.tmp(N * S, H);  // per key and head: the cf adjoint's share
      View2D merged = ws.peek2(key + ":merged"), ml = ws.peek2(key + ":ml");
      const bool fp16 = attention_mode() == AttentionMode::FP16;
      for (const Run& r : atom_runs(tk, chunk)) {
        Workspace::Scope run(ws);
        const int Nc = r.n1 - r.n0, Tc = Nc + r.e1 - r.e0;
        View2D q = ws.tmp(Tc, 3 * D), dm = ws.tmp(Tc, D), qa = ws.tmp(Tc, 3 * D);
        run_qkv(make_qkv, q, r, N);
        linear_bwd(rows(dm, 0, Nc), rows(out_adj, r.n0, r.n1), w_out, 0);
        if (Tc > Nc) linear_bwd(rows(dm, Nc, Tc), rows(out_adj, N + r.e0, N + r.e1), w_out, 0);
        mfma::run("attn_bwd", [&](hipStream_t st) {
          if (fp16)
            hipLaunchKernelGGL((mfma::backward<HD, true>), dim3(2 * Nc * H * ((S + 15) / 16)), dim3(64), 0, st,
                               q.data(), int(q.stride(0)), tk.off.data(), N, r.n0, Nc - r.e0, dm.data(), merged.data(),
                               int(merged.stride(0)), ml.data(), cf_seq.data(), int(cf_seq.stride(0)), qa.data(),
                               int(qa.stride(0)), cfh.data(), S, H, sc);
          else
            hipLaunchKernelGGL((mfma::backward<HD, false>), dim3(2 * Nc * H * ((S + 15) / 16)), dim3(64), 0, st,
                               q.data(), int(q.stride(0)), tk.off.data(), N, r.n0, Nc - r.e0, dm.data(), merged.data(),
                               int(merged.stride(0)), ml.data(), cf_seq.data(), int(cf_seq.stride(0)), qa.data(),
                               int(qa.stride(0)), cfh.data(), S, H, sc);
        });
        linear_bwd(rows(in_adj, r.n0, r.n1), rows(qa, 0, Nc), w_in, beta);
        if (Tc > Nc) linear_bwd(rows(in_adj, N + r.e0, N + r.e1), rows(qa, Nc, Tc), w_in, beta);
      }
      Kokkos::parallel_for(
          "attn_bwd_cf", RangePolicy(0, N * S), KOKKOS_LAMBDA(int i) {
            const int sk = i % S, n = i / S;
            const Net cf = cf_seq(n, sk);
            if (cf <= Net(0)) return;
            Net total = Net(0);
            for (int h = 0; h < H; ++h) total += cfh(n * S + sk, h);
            cf_seq_adj(n, sk) += total / cf;
          });
      // A capacity's dead rows: what the whole's zeroed qkv adjoint gives them.
      auto off = tk.off;
      const int W = in_adj.extent(1);
      if (tk.dead)
        Kokkos::parallel_for(
            "attn_bwd_dead", RangePolicy(0, (T - N) * W), KOKKOS_LAMBDA(int i) {
              if (i / W >= off(N)) in_adj(N + i / W, i % W) = beta == Net(0) ? Net(0) : beta * in_adj(N + i / W, i % W);
            });
      done = true;
    }
  });
  return done;
#else
  (void) ws, (void) key, (void) in_adj, (void) cf_seq_adj, (void) out_adj, (void) make_qkv, (void) cf_seq, (void) w_in,
      (void) w_out, (void) tk, (void) S, (void) H, (void) hd, (void) temperature, (void) beta, (void) chunk;
  return false;
#endif
}

void attention(Workspace& ws, const std::string& key, View2D out, View2D qkv, View2D cf_seq,
               const WeightRef& w_out, View1D b_out, const Tokens& tk, int S, int heads, int head_dim,
               double temperature, bool save, bool smooth) {
  with_head_dim(head_dim, [&](auto hd) {
    attention_impl<decltype(hd)::value>(ws, key, out, qkv, cf_seq, w_out, b_out, tk, S, heads,
                                        head_dim, temperature, save, smooth);
  });
}

void attention_bwd(Workspace& ws, const std::string& key, View2D in_adj, View2D cf_seq_adj,
                   View2D out_adj, View2D qkv, View2D cf_seq, const WeightRef& w_in,
                   const WeightRef& w_out, const Tokens& tk, int S, int heads, int head_dim,
                   double temperature, Net beta, bool smooth) {
  with_head_dim(head_dim, [&](auto hd) {
    attention_bwd_impl<decltype(hd)::value>(ws, key, in_adj, cf_seq_adj, out_adj, qkv, cf_seq,
                                            w_in, w_out, tk, S, heads, head_dim, temperature, beta, smooth);
  });
}

}  // namespace pet
