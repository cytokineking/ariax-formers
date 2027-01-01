/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Thin Objective-C++ PyTorch MPS extension registering `TORCH_LIBRARY(ariax_formers_mps, ...)`.
 *
 * Zero-copy design invariants:
 *   - Borrows `id<MTLBuffer>` directly from `t.storage().data()` plus exact
 *     `t.storage_offset() * t.element_size()` byte offset.
 *   - Serializes onto `at::mps::getCurrentMPSStream()->queue()`, ends any
 *     prior coalesced encoder cleanly via `stream->endKernelCoalescing()`,
 *     encodes compute kernels onto `stream->commandEncoder()`, and calls
 *     `stream->markWorkEncoded()`.
 *   - NEVER calls `endEncoding`, `commit`, or `waitUntilCompleted`.
 *   - Delegates 100% of shader loading, pipeline caching, memory queries, and
 *     dispatch to `libariax_formers_core_metal.dylib` (`afm_metal_v1.h`).
 */
#include <ATen/ATen.h>
#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>
#include <c10/util/Optional.h>
#include <torch/library.h>

#include "../metal_core/afm_metal_v1.h"
#include "../metal_core/afm_metal_pairformer_v1.h"
#include "../metal_core/afm_metal_esmc_v1.h"
#include "../metal_core/afm_metal_msa_v1.h"
#include "../metal_core/afm_metal_diffusion_v1.h"
#include "../metal_core/afm_metal_bwd_v1.h"
#include "../metal_core/afm_metal_ipa_sm_v1.h"
#include "../metal_core/afm_metal_mpnn_sparse_v1.h"
#include "../metal_core/afm_metal_w8_v1.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

uint32_t scalar_type_to_afm_dtype(c10::ScalarType st) {
  switch (st) {
    case c10::kFloat:    return AFM_METAL_DTYPE_FP32;
    case c10::kHalf:     return AFM_METAL_DTYPE_FP16;
    case c10::kBFloat16: return AFM_METAL_DTYPE_BF16;
    case c10::kInt:      return AFM_METAL_DTYPE_I32;
    case c10::kByte:     return AFM_METAL_DTYPE_U8;
    default:
      TORCH_CHECK(false, "Unsupported dtype for ariax_formers_mps: ", st);
  }
}

AfmMetalSpanV1 span_from_tensor(const at::Tensor& t, uint64_t expected_elem_bytes) {
  TORCH_CHECK(t.is_mps(), "Tensor must reside on MPS device");
  TORCH_CHECK(t.is_contiguous(), "Tensor must be contiguous for zero-copy Metal span");
  TORCH_CHECK(
      static_cast<uint64_t>(t.element_size()) == expected_elem_bytes,
      "Unexpected tensor element_size");
  __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)t.storage().data();
  TORCH_CHECK(buf != nil, "MPS tensor has NULL MTLBuffer storage");
  uint64_t offset =
      static_cast<uint64_t>(t.storage_offset()) * static_cast<uint64_t>(t.element_size());
  uint64_t bytes =
      static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size());
  uint64_t buf_len = static_cast<uint64_t>(buf.length);
  TORCH_CHECK(offset <= buf_len && bytes <= (buf_len - offset),
              "Tensor storage span exceeds MTLBuffer length");
  AfmMetalSpanV1 s{};
  s.buffer = (__bridge void*)buf;
  s.offset = offset;
  s.bytes = bytes;
  return s;
}

AfmMetalSpanV1 opt_span_from_tensor(
    const std::optional<at::Tensor>& opt,
    uint64_t expected_elem_bytes) {
  if (!opt.has_value() || !opt->defined()) {
    return AfmMetalSpanV1{nullptr, 0u, 0u};
  }
  return span_from_tensor(*opt, expected_elem_bytes);
}

void ensure_core_initialized() {
  id<MTLDevice> dev = at::mps::MPSDevice::getInstance()->device();
  TORCH_CHECK(dev != nil, "No MPS Metal device available");
  AfmMetalStatusV1 st = afm_metal_init_v1((__bridge void*)dev, nullptr, nullptr);
  TORCH_CHECK(st == AFM_METAL_OK, "afm_metal_init_v1 failed: ", afm_metal_last_error_v1());
}

at::Tensor alloc_mps_scratch(
    uint64_t scratch_bytes,
    const at::Tensor& like,
    const char* op_name,
    AfmMetalSpanV1& span_out) {
  span_out = AfmMetalSpanV1{nullptr, 0u, 0u};
  if (scratch_bytes == 0u) {
    return at::Tensor();
  }
  TORCH_CHECK(
      scratch_bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
      op_name,
      ": scratch size exceeds int64_t max");
  at::Tensor scratch = at::empty(
      {static_cast<int64_t>(scratch_bytes)}, like.options().dtype(c10::kByte));
  span_out = span_from_tensor(scratch, 1u);
  return scratch;
}

at::Tensor ensure_mps_contig(const at::Tensor& t) {
  TORCH_CHECK(t.is_mps(), "Tensor must reside on MPS device");
  return t.is_contiguous() ? t : t.contiguous();
}

std::optional<at::Tensor> ensure_opt_mps_contig(const std::optional<at::Tensor>& opt) {
  if (!opt.has_value() || !opt->defined()) return std::nullopt;
  return ensure_mps_contig(*opt);
}

template <typename StreamT>
inline void maybe_mark_work_encoded(StreamT* stream) {
  if constexpr (requires { stream->markWorkEncoded(); }) {
    stream->markWorkEncoded();
  }
}

// PyTorch 2.16 MPSStream.h exposes commandEncoder(), endKernelCoalescing(), and
// markWorkEncoded(), without exposing internal coalesced encoder hazard/state
// guarantees for MPSGraph/MPS interop. Retain endKernelCoalescing() once per
// batch boundary; Wave 2 multi-op engines can call run_batch_on_current_mps_encoder
// to encode multiple dispatches onto a single MTLComputeCommandEncoder.
template <typename Fn, typename ErrFn>
void run_batch_on_current_mps_encoder_with_err(Fn&& fn, ErrFn&& err_fn) {
  ensure_core_initialized();
  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  TORCH_CHECK(stream != nullptr, "No active MPSStream");
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^{
    // End any prior coalesced encoder cleanly before dispatching our compute pass.
    // Never call [encoder endEncoding], [cmdBuf commit], or waitUntilCompleted!
    stream->endKernelCoalescing();
    id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
    TORCH_CHECK(encoder != nil, "Failed to obtain MPSStream compute command encoder");
    id<MTLDevice> dev = at::mps::MPSDevice::getInstance()->device();
    TORCH_CHECK(dev != nil, "No MPS Metal device available");
    AfmMetalStatusV1 st = fn((__bridge void*)dev, (__bridge void*)encoder);
    TORCH_CHECK(st == AFM_METAL_OK, "Metal core op failed: ", err_fn());
    maybe_mark_work_encoded(stream);
  });
}

template <typename Fn>
void run_batch_on_current_mps_encoder(Fn&& fn) {
  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return fn(enc); },
      &afm_metal_last_error_v1);
}

template <typename Fn>
void run_on_current_mps_encoder(Fn&& fn) {
  run_batch_on_current_mps_encoder(std::forward<Fn>(fn));
}

// ---------------------------------------------------------------------------
// Registered Ops
// ---------------------------------------------------------------------------

at::Tensor op_pair_swiglu(
    const at::Tensor& x_in,
    const std::optional<at::Tensor>& ln_gamma_opt,
    const std::optional<at::Tensor>& ln_beta_opt,
    const at::Tensor& w_gate_in,
    const at::Tensor& w_value_in,
    const at::Tensor& w_down_in,
    const std::optional<at::Tensor>& b_down_opt,
    const std::optional<at::Tensor>& residual_opt,
    double eps) {
  at::Tensor x = ensure_mps_contig(x_in);
  at::Tensor wg = ensure_mps_contig(w_gate_in);
  at::Tensor wv = ensure_mps_contig(w_value_in);
  at::Tensor wd = ensure_mps_contig(w_down_in);
  auto lg = ensure_opt_mps_contig(ln_gamma_opt);
  auto lb = ensure_opt_mps_contig(ln_beta_opt);
  auto bd = ensure_opt_mps_contig(b_down_opt);
  auto res = ensure_opt_mps_contig(residual_opt);

  TORCH_CHECK(x.dim() >= 2, "x must have rank >= 2");
  const int64_t C = x.size(-1);
  TORCH_CHECK(C > 0, "x trailing dim C must be > 0");
  const int64_t M = x.numel() / C;
  const int64_t H = wg.size(0);
  TORCH_CHECK(M <= std::numeric_limits<uint32_t>::max() && C <= 4096 && H <= 16384,
              "pair_swiglu: dimensions exceed Metal dispatch limits");
  const uint32_t dt = scalar_type_to_afm_dtype(x.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(x.element_size());
  TORCH_CHECK(wg.scalar_type() == x.scalar_type() &&
                  wv.scalar_type() == x.scalar_type() &&
                  wd.scalar_type() == x.scalar_type(),
              "x and weights must share dtype");
  if (res.has_value()) {
    TORCH_CHECK(res->scalar_type() == x.scalar_type(),
                "pair_swiglu: residual dtype must match x dtype");
    TORCH_CHECK(res->numel() == x.numel(),
                "pair_swiglu: residual numel must match x numel");
  }
  if (lg.has_value()) {
    TORCH_CHECK(lg->scalar_type() == c10::kFloat && lg->dim() == 1 && lg->size(0) == C,
                "pair_swiglu: ln_gamma must be float32 [C]");
  }
  if (lb.has_value()) {
    TORCH_CHECK(lb->scalar_type() == c10::kFloat && lb->dim() == 1 && lb->size(0) == C,
                "pair_swiglu: ln_beta must be float32 [C]");
  }
  if (bd.has_value()) {
    TORCH_CHECK(bd->scalar_type() == c10::kFloat && bd->dim() == 1 && bd->size(0) == C,
                "pair_swiglu: b_down must be float32 [C]");
  }

  at::Tensor out = at::empty(x.sizes(), x.options());

  uint32_t flags = 0u;
  if (lg.has_value()) {
    flags |= AFM_METAL_PSWIGLU_FLAG_HAS_LN;
    if (lb.has_value()) flags |= AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS;
  } else if (lb.has_value()) {
    TORCH_CHECK(false, "pair_swiglu: ln_beta requires ln_gamma");
  }
  if (bd.has_value()) flags |= AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN;
  if (res.has_value()) flags |= AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL;

  AfmMetalPairSwigluDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.M = static_cast<uint32_t>(M);
  desc.C = static_cast<uint32_t>(C);
  desc.H = static_cast<uint32_t>(H);
  desc.eps = static_cast<float>(eps);
  desc.x = span_from_tensor(x, eb);
  desc.ln_gamma = opt_span_from_tensor(lg, 4u);
  desc.ln_beta = opt_span_from_tensor(lb, 4u);
  desc.w_gate = span_from_tensor(wg, eb);
  desc.w_value = span_from_tensor(wv, eb);
  desc.w_down = span_from_tensor(wd, eb);
  desc.b_down = opt_span_from_tensor(bd, 4u);
  desc.residual = opt_span_from_tensor(res, eb);
  desc.out = span_from_tensor(out, eb);

  ensure_core_initialized();
  const uint64_t scratch_bytes = afm_metal_pair_swiglu_scratch_bytes_v1(&desc);
  at::Tensor scratch = alloc_mps_scratch(scratch_bytes, x, "pair_swiglu", desc.scratch);

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_pair_swiglu_v1(enc, &desc);
  });
  return out;
}

std::tuple<at::Tensor, at::Tensor> op_triattn_fwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& mask_opt,
    const std::optional<at::Tensor>& gate_opt,
    bool is_ending,
    bool bias_bhlh,
    bool bias_transpose,
    bool write_lse,
    double scale) {
  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  auto pb = ensure_opt_mps_contig(pair_bias_opt);
  auto msk = ensure_opt_mps_contig(mask_opt);
  auto gt = ensure_opt_mps_contig(gate_opt);

  TORCH_CHECK(q.dim() == 5, "triattn expects [B, L, L, H, D]");
  const int64_t B = q.size(0);
  const int64_t L = q.size(1);
  const int64_t H = q.size(3);
  const int64_t D = q.size(4);
  TORCH_CHECK(q.size(2) == L, "triattn expects square [B, L, L, H, D]");
  TORCH_CHECK(B <= std::numeric_limits<uint32_t>::max() && L <= std::numeric_limits<uint32_t>::max() &&
                  H <= 32 && D <= 64,
              "triattn: dimensions exceed Metal dispatch limits");
  TORCH_CHECK(k.sizes() == q.sizes(), "triattn: k shape must match q shape");
  TORCH_CHECK(v.sizes() == q.sizes(), "triattn: v shape must match q shape");
  TORCH_CHECK(k.scalar_type() == q.scalar_type(), "triattn: k dtype must match q dtype");
  TORCH_CHECK(v.scalar_type() == q.scalar_type(), "triattn: v dtype must match q dtype");
  if (pb.has_value()) {
    TORCH_CHECK(pb->scalar_type() == q.scalar_type(), "triattn: pair_bias dtype must match q dtype");
    if (bias_bhlh) {
      TORCH_CHECK(pb->dim() == 4 && pb->size(0) == B && pb->size(1) == H &&
                      pb->size(2) == L && pb->size(3) == L,
                  "triattn: pair_bias (bias_bhlh=true) must have shape [B, H, L, L]");
    } else {
      TORCH_CHECK(pb->dim() == 4 && pb->size(0) == B && pb->size(1) == L &&
                      pb->size(2) == L && pb->size(3) == H,
                  "triattn: pair_bias must have shape [B, L, L, H]");
    }
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat, "triattn: mask dtype must be float32");
    TORCH_CHECK(msk->dim() == 3 && msk->size(0) == B && msk->size(1) == L && msk->size(2) == L,
                "triattn: mask must have shape [B, L, L]");
  }
  if (gt.has_value()) {
    TORCH_CHECK(gt->scalar_type() == q.scalar_type(), "triattn: gate dtype must match q dtype");
    TORCH_CHECK(gt->sizes() == q.sizes(), "triattn: gate shape must match q shape");
  }
  const uint32_t dt = scalar_type_to_afm_dtype(q.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(q.element_size());

  at::Tensor out = at::empty(q.sizes(), q.options());
  at::Tensor lse = write_lse
      ? at::empty({B, L, L, H}, q.options().dtype(c10::kFloat))
      : at::empty({0}, q.options().dtype(c10::kFloat));

  uint32_t flags = 0u;
  if (is_ending) flags |= AFM_METAL_TRIATTN_FLAG_ENDING;
  if (pb.has_value()) flags |= AFM_METAL_TRIATTN_FLAG_HAS_BIAS;
  if (bias_bhlh) flags |= AFM_METAL_TRIATTN_FLAG_BIAS_BHLH;
  if (bias_transpose) flags |= AFM_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE;
  if (msk.has_value()) flags |= AFM_METAL_TRIATTN_FLAG_HAS_MASK;
  if (gt.has_value()) flags |= AFM_METAL_TRIATTN_FLAG_HAS_GATE;
  if (write_lse) flags |= AFM_METAL_TRIATTN_FLAG_WRITE_LSE;

  AfmMetalTriAttnDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.B = static_cast<uint32_t>(B);
  desc.L = static_cast<uint32_t>(L);
  desc.H = static_cast<uint32_t>(H);
  desc.D = static_cast<uint32_t>(D);
  desc.scale = static_cast<float>(scale);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.pair_bias = opt_span_from_tensor(pb, eb);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.gate = opt_span_from_tensor(gt, eb);
  desc.out = span_from_tensor(out, eb);
  desc.lse = write_lse ? span_from_tensor(lse, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_triattn_fwd_v1(enc, &desc);
  });
  return std::make_tuple(out, lse);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_trimul_in_pre(
    const at::Tensor& a_proj_in,
    const at::Tensor& ga_proj_in,
    const at::Tensor& b_proj_in,
    const at::Tensor& gb_proj_in,
    const std::optional<at::Tensor>& mask_opt) {
  at::Tensor ap = ensure_mps_contig(a_proj_in);
  at::Tensor gap = ensure_mps_contig(ga_proj_in);
  at::Tensor bp = ensure_mps_contig(b_proj_in);
  at::Tensor gbp = ensure_mps_contig(gb_proj_in);
  auto msk = ensure_opt_mps_contig(mask_opt);
  TORCH_CHECK(ap.dim() >= 1 && ap.size(-1) > 0, "a_proj trailing dim Cm must be > 0");
  const int64_t Cm = ap.size(-1);
  const int64_t M = ap.numel() / Cm;
  const uint32_t dt = scalar_type_to_afm_dtype(ap.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(ap.element_size());

  at::Tensor out_a = at::empty(ap.sizes(), ap.options());
  at::Tensor out_b = at::empty(bp.sizes(), bp.options());
  at::Tensor empty_xn = at::empty({0}, ap.options());

  uint32_t flags = AFM_METAL_TRIMUL_FLAG_PREPROJECTED;
  if (msk.has_value()) flags |= AFM_METAL_TRIMUL_FLAG_HAS_MASK;

  AfmMetalTriMulGateDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.mode = AFM_METAL_TRIMUL_MODE_IN_GATE;
  desc.M = static_cast<uint32_t>(M);
  desc.C = 0u;
  desc.Cm = static_cast<uint32_t>(Cm);
  desc.eps = 1e-5f;
  desc.a_proj = span_from_tensor(ap, eb);
  desc.ga_proj = span_from_tensor(gap, eb);
  desc.b_proj = span_from_tensor(bp, eb);
  desc.gb_proj = span_from_tensor(gbp, eb);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.out_a = span_from_tensor(out_a, eb);
  desc.out_b = span_from_tensor(out_b, eb);

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_trimul_gate_v1(enc, &desc);
  });
  return std::make_tuple(out_a, out_b, empty_xn);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_trimul_in_fused(
    const at::Tensor& z_in,
    const std::optional<at::Tensor>& mask_opt,
    const at::Tensor& ln_gamma_in,
    const at::Tensor& ln_beta_in,
    const at::Tensor& w_a_in,
    const std::optional<at::Tensor>& b_a_opt,
    const at::Tensor& w_ga_in,
    const std::optional<at::Tensor>& b_ga_opt,
    const at::Tensor& w_b_in,
    const std::optional<at::Tensor>& b_b_opt,
    const at::Tensor& w_gb_in,
    const std::optional<at::Tensor>& b_gb_opt,
    bool write_xnorm,
    double eps) {
  at::Tensor z = ensure_mps_contig(z_in);
  auto msk = ensure_opt_mps_contig(mask_opt);
  at::Tensor lg = ensure_mps_contig(ln_gamma_in);
  at::Tensor lb = ensure_mps_contig(ln_beta_in);
  at::Tensor wa = ensure_mps_contig(w_a_in);
  at::Tensor wga = ensure_mps_contig(w_ga_in);
  at::Tensor wb = ensure_mps_contig(w_b_in);
  at::Tensor wgb = ensure_mps_contig(w_gb_in);
  auto ba = ensure_opt_mps_contig(b_a_opt);
  auto bga = ensure_opt_mps_contig(b_ga_opt);
  auto bb = ensure_opt_mps_contig(b_b_opt);
  auto bgb = ensure_opt_mps_contig(b_gb_opt);

  TORCH_CHECK(z.dim() >= 1 && z.size(-1) > 0, "z trailing dim C must be > 0");
  const int64_t C = z.size(-1);
  const int64_t M = z.numel() / C;
  const int64_t Cm = wa.size(0);
  const uint32_t dt = scalar_type_to_afm_dtype(z.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(z.element_size());

  std::vector<int64_t> out_sizes(z.sizes().begin(), z.sizes().end());
  out_sizes.back() = Cm;
  at::Tensor out_a = at::empty(out_sizes, z.options());
  at::Tensor out_b = at::empty(out_sizes, z.options());
  at::Tensor out_xn = write_xnorm ? at::empty(z.sizes(), z.options()) : at::empty({0}, z.options());

  uint32_t flags = 0u;
  if (msk.has_value()) flags |= AFM_METAL_TRIMUL_FLAG_HAS_MASK;
  if (ba.has_value() && bga.has_value() && bb.has_value() && bgb.has_value()) {
    flags |= AFM_METAL_TRIMUL_FLAG_HAS_BIAS;
  }
  if (write_xnorm) flags |= AFM_METAL_TRIMUL_FLAG_WRITE_XNORM;

  AfmMetalTriMulGateDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.mode = AFM_METAL_TRIMUL_MODE_IN_GATE;
  desc.M = static_cast<uint32_t>(M);
  desc.C = static_cast<uint32_t>(C);
  desc.Cm = static_cast<uint32_t>(Cm);
  desc.eps = static_cast<float>(eps);
  desc.z = span_from_tensor(z, eb);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.ln_gamma = span_from_tensor(lg, 4u);
  desc.ln_beta = span_from_tensor(lb, 4u);
  desc.w_a = span_from_tensor(wa, eb);
  desc.b_a = opt_span_from_tensor(ba, 4u);
  desc.w_ga = span_from_tensor(wga, eb);
  desc.b_ga = opt_span_from_tensor(bga, 4u);
  desc.w_b = span_from_tensor(wb, eb);
  desc.b_b = opt_span_from_tensor(bb, 4u);
  desc.w_gb = span_from_tensor(wgb, eb);
  desc.b_gb = opt_span_from_tensor(bgb, 4u);
  desc.out_a = span_from_tensor(out_a, eb);
  desc.out_b = span_from_tensor(out_b, eb);
  desc.out_xnorm = write_xnorm ? span_from_tensor(out_xn, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_trimul_gate_v1(enc, &desc);
  });
  return std::make_tuple(out_a, out_b, out_xn);
}

at::Tensor op_trimul_out_gate(
    const at::Tensor& c_in_raw,
    const at::Tensor& ln_gamma_in,
    const at::Tensor& ln_beta_in,
    const std::optional<at::Tensor>& w_out_opt,
    const std::optional<at::Tensor>& b_out_opt,
    const at::Tensor& g_out_in,
    const std::optional<at::Tensor>& residual_opt,
    double eps) {
  at::Tensor c_in = ensure_mps_contig(c_in_raw);
  at::Tensor lg = ensure_mps_contig(ln_gamma_in);
  at::Tensor lb = ensure_mps_contig(ln_beta_in);
  auto wo = ensure_opt_mps_contig(w_out_opt);
  auto bo = ensure_opt_mps_contig(b_out_opt);
  at::Tensor go = ensure_mps_contig(g_out_in);
  auto res = ensure_opt_mps_contig(residual_opt);

  TORCH_CHECK(c_in.dim() >= 1 && c_in.size(-1) > 0, "c_in trailing dim Cm must be > 0");
  const int64_t Cm = c_in.size(-1);
  const int64_t M = c_in.numel() / Cm;
  const bool preproj = !wo.has_value();
  const int64_t C = preproj ? Cm : wo->size(0);
  const uint32_t dt = scalar_type_to_afm_dtype(c_in.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(c_in.element_size());

  std::vector<int64_t> out_sizes(c_in.sizes().begin(), c_in.sizes().end());
  out_sizes.back() = C;
  at::Tensor out = at::empty(out_sizes, c_in.options());

  uint32_t flags = 0u;
  if (preproj) flags |= AFM_METAL_TRIMUL_FLAG_PREPROJECTED;
  if (bo.has_value()) flags |= AFM_METAL_TRIMUL_FLAG_HAS_BIAS;
  if (res.has_value()) flags |= AFM_METAL_TRIMUL_FLAG_HAS_RESIDUAL;

  AfmMetalTriMulGateDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.mode = AFM_METAL_TRIMUL_MODE_OUT_GATE;
  desc.M = static_cast<uint32_t>(M);
  desc.C = static_cast<uint32_t>(C);
  desc.Cm = static_cast<uint32_t>(Cm);
  desc.eps = static_cast<float>(eps);
  desc.z = span_from_tensor(c_in, eb);
  desc.ln_gamma = span_from_tensor(lg, 4u);
  desc.ln_beta = span_from_tensor(lb, 4u);
  desc.w_out = opt_span_from_tensor(wo, eb);
  desc.b_out = opt_span_from_tensor(bo, 4u);
  desc.g_out = span_from_tensor(go, eb);
  desc.residual = opt_span_from_tensor(res, eb);
  desc.out_a = span_from_tensor(out, eb);

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_trimul_gate_v1(enc, &desc);
  });
  return out;
}

std::tuple<at::Tensor, at::Tensor> op_esmc_attn(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const std::optional<at::Tensor>& q_norm_gamma_opt,
    const std::optional<at::Tensor>& k_norm_gamma_opt,
    const std::optional<at::Tensor>& q_norm_beta_opt,
    const std::optional<at::Tensor>& k_norm_beta_opt,
    const std::optional<at::Tensor>& key_mask_u8_opt,
    const std::optional<at::Tensor>& seq_id_i32_opt,
    int64_t norm_kind,
    bool use_rope,
    bool rope_interleaved,
    bool causal,
    bool write_lse,
    double scale,
    double rope_base,
    double eps) {
  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  auto qg = ensure_opt_mps_contig(q_norm_gamma_opt);
  auto kg = ensure_opt_mps_contig(k_norm_gamma_opt);
  auto qb = ensure_opt_mps_contig(q_norm_beta_opt);
  auto kb = ensure_opt_mps_contig(k_norm_beta_opt);
  auto km = ensure_opt_mps_contig(key_mask_u8_opt);
  auto sid = ensure_opt_mps_contig(seq_id_i32_opt);

  TORCH_CHECK(q.dim() == 4, "esmc_attn expects [B, L, H, D]");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(),
              "esmc_attn: k and v shapes must match q shape");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
              "esmc_attn: k and v dtypes must match q dtype");
  TORCH_CHECK(!(km.has_value() && sid.has_value()),
              "esmc_attn: cannot supply both key_mask_u8 and seq_id_i32 simultaneously");
  const int64_t B = q.size(0);
  const int64_t L = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  if (km.has_value()) {
    TORCH_CHECK(km->scalar_type() == c10::kByte, "esmc_attn: key_mask_u8 must have dtype uint8");
    TORCH_CHECK(km->dim() == 2 && km->size(0) == B && km->size(1) == L,
                "esmc_attn: key_mask_u8 must have shape [B, L]");
  }
  if (sid.has_value()) {
    TORCH_CHECK(sid->scalar_type() == c10::kInt, "esmc_attn: seq_id_i32 must have dtype int32");
    TORCH_CHECK(sid->dim() == 2 && sid->size(0) == B && sid->size(1) == L,
                "esmc_attn: seq_id_i32 must have shape [B, L]");
  }
  const uint32_t dt = scalar_type_to_afm_dtype(q.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(q.element_size());

  at::Tensor out = at::empty(q.sizes(), q.options());
  at::Tensor lse = write_lse
      ? at::empty({B, L, H}, q.options().dtype(c10::kFloat))
      : at::empty({0}, q.options().dtype(c10::kFloat));

  uint32_t flags = 0u;
  if (use_rope) flags |= AFM_METAL_ESMC_FLAG_ROPE;
  if (rope_interleaved) flags |= AFM_METAL_ESMC_FLAG_ROPE_INTERLEAVED;
  if (causal) flags |= AFM_METAL_ESMC_FLAG_CAUSAL;
  if (km.has_value()) flags |= AFM_METAL_ESMC_FLAG_HAS_KEY_MASK_U8;
  if (sid.has_value()) flags |= AFM_METAL_ESMC_FLAG_HAS_SEQ_ID_I32;
  if (write_lse) flags |= AFM_METAL_ESMC_FLAG_WRITE_LSE;

  AfmMetalEsmcAttnDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.B = static_cast<uint32_t>(B);
  desc.L = static_cast<uint32_t>(L);
  desc.H = static_cast<uint32_t>(H);
  desc.D = static_cast<uint32_t>(D);
  desc.norm_kind = static_cast<uint32_t>(norm_kind);
  desc.scale = static_cast<float>(scale);
  desc.rope_base = static_cast<float>(rope_base);
  desc.eps = static_cast<float>(eps);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.q_norm_gamma = opt_span_from_tensor(qg, 4u);
  desc.k_norm_gamma = opt_span_from_tensor(kg, 4u);
  desc.q_norm_beta = opt_span_from_tensor(qb, 4u);
  desc.k_norm_beta = opt_span_from_tensor(kb, 4u);
  if (km.has_value()) {
    desc.mask_or_seqid = span_from_tensor(*km, 1u);
  } else if (sid.has_value()) {
    desc.mask_or_seqid = span_from_tensor(*sid, 4u);
  }
  // Allocate per-invocation FP32 stats scratch via PyTorch's caching MPSAllocator
  // so overlapping command buffers never alias across GPU lifetimes.
  const bool alloc_stats =
      (static_cast<uint32_t>(norm_kind) == AFM_METAL_ESMC_NORM_FULL_DIM_LN) &&
      (B > 0) && (L > 0);
  at::Tensor q_stats = alloc_stats
      ? at::empty({B, L, 2}, q.options().dtype(c10::kFloat))
      : at::Tensor();
  at::Tensor k_stats = alloc_stats
      ? at::empty({B, L, 2}, q.options().dtype(c10::kFloat))
      : at::Tensor();
  desc.q_stats = alloc_stats ? span_from_tensor(q_stats, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.k_stats = alloc_stats ? span_from_tensor(k_stats, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.out = span_from_tensor(out, eb);
  desc.lse = write_lse ? span_from_tensor(lse, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_esmc_attn_v1(enc, &desc);
  });
  return std::make_tuple(out, lse);
}

std::tuple<at::Tensor, at::Tensor> op_mpnn_decode(
    const at::Tensor& h_V_in,
    const at::Tensor& h_E_in,
    const at::Tensor& E_idx_in,
    const at::Tensor& h_S_in,
    const at::Tensor& decided_in,
    const at::Tensor& order_in,
    const at::Tensor& w1_in,
    const at::Tensor& b1_in,
    const at::Tensor& w2_in,
    const at::Tensor& b2_in,
    const at::Tensor& w3_in,
    const at::Tensor& b3_in,
    const at::Tensor& ln1_g_in,
    const at::Tensor& ln1_b_in,
    const at::Tensor& w_ff1_in,
    const at::Tensor& b_ff1_in,
    const at::Tensor& w_ff2_in,
    const at::Tensor& b_ff2_in,
    const at::Tensor& ln2_g_in,
    const at::Tensor& ln2_b_in,
    const at::Tensor& w_out_in,
    const at::Tensor& b_out_in,
    const std::optional<at::Tensor>& w_s_opt,
    const std::optional<at::Tensor>& bias_opt,
    const std::optional<at::Tensor>& gumbel_opt,
    const std::optional<at::Tensor>& omit_mask_opt,
    int64_t sample_vocab,
    int64_t step_start,
    int64_t num_steps,
    int64_t act_kind,
    bool write_logits,
    double msg_scale,
    double temp,
    double eps) {
  TORCH_CHECK(h_V_in.is_mps() && h_V_in.is_contiguous(), "mpnn_decode mutable h_V must be a contiguous MPS tensor");
  TORCH_CHECK(h_S_in.is_mps() && h_S_in.is_contiguous(), "mpnn_decode mutable h_S must be a contiguous MPS tensor");
  TORCH_CHECK(decided_in.is_mps() && decided_in.is_contiguous(), "mpnn_decode mutable decided must be a contiguous MPS tensor");
  at::Tensor h_V = h_V_in;
  at::Tensor h_E = ensure_mps_contig(h_E_in);
  at::Tensor E_idx = ensure_mps_contig(E_idx_in);
  at::Tensor h_S = h_S_in;
  at::Tensor decided = decided_in;
  at::Tensor order = ensure_mps_contig(order_in);
  TORCH_CHECK(h_V.scalar_type() == c10::kFloat, "mpnn_decode h_V tensor must be float32");
  TORCH_CHECK(h_S.scalar_type() == c10::kFloat, "mpnn_decode h_S tensor must be float32");
  TORCH_CHECK(E_idx.scalar_type() == c10::kInt, "mpnn_decode E_idx tensor must be int32");
  TORCH_CHECK(decided.scalar_type() == c10::kByte, "mpnn_decode decided tensor must be uint8");
  TORCH_CHECK(order.scalar_type() == c10::kInt, "mpnn_decode order tensor must be int32");
  at::Tensor w1 = ensure_mps_contig(w1_in);
  at::Tensor b1 = ensure_mps_contig(b1_in);
  at::Tensor w2 = ensure_mps_contig(w2_in);
  at::Tensor b2 = ensure_mps_contig(b2_in);
  at::Tensor w3 = ensure_mps_contig(w3_in);
  at::Tensor b3 = ensure_mps_contig(b3_in);
  at::Tensor ln1_g = ensure_mps_contig(ln1_g_in);
  at::Tensor ln1_b = ensure_mps_contig(ln1_b_in);
  at::Tensor w_ff1 = ensure_mps_contig(w_ff1_in);
  at::Tensor b_ff1 = ensure_mps_contig(b_ff1_in);
  at::Tensor w_ff2 = ensure_mps_contig(w_ff2_in);
  at::Tensor b_ff2 = ensure_mps_contig(b_ff2_in);
  at::Tensor ln2_g = ensure_mps_contig(ln2_g_in);
  at::Tensor ln2_b = ensure_mps_contig(ln2_b_in);
  at::Tensor w_out = ensure_mps_contig(w_out_in);
  at::Tensor b_out = ensure_mps_contig(b_out_in);
  auto w_s = ensure_opt_mps_contig(w_s_opt);
  auto bias = ensure_opt_mps_contig(bias_opt);
  auto gumbel = ensure_opt_mps_contig(gumbel_opt);
  auto omit = ensure_opt_mps_contig(omit_mask_opt);

  const int64_t B = h_V.size(0);
  const int64_t L = h_V.size(1);
  const int64_t C = h_V.size(2);
  const int64_t K = h_E.size(2);
  const int64_t FF = w_ff1.size(0);
  const int64_t vocab = w_out.size(0);
  const uint32_t dt = scalar_type_to_afm_dtype(h_E.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(h_E.element_size());

  at::Tensor logits_out = write_logits
      ? at::zeros({B, L, vocab}, h_V.options().dtype(c10::kFloat))
      : at::empty({0}, h_V.options().dtype(c10::kFloat));
  at::Tensor tokens_out = at::zeros({B, L}, h_V.options().dtype(c10::kInt));

  uint32_t flags = 0u;
  if (w_s.has_value()) flags |= AFM_METAL_MPNN_FLAG_HAS_EMBED;
  if (bias.has_value()) flags |= AFM_METAL_MPNN_FLAG_HAS_BIAS;
  if (gumbel.has_value()) flags |= AFM_METAL_MPNN_FLAG_HAS_GUMBEL;
  if (omit.has_value()) flags |= AFM_METAL_MPNN_FLAG_HAS_OMIT;
  if (write_logits) flags |= AFM_METAL_MPNN_FLAG_WRITE_LOGITS;

  AfmMetalMpnnStepDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.B = static_cast<uint32_t>(B);
  desc.L = static_cast<uint32_t>(L);
  desc.K = static_cast<uint32_t>(K);
  desc.C = static_cast<uint32_t>(C);
  desc.FF = static_cast<uint32_t>(FF);
  desc.vocab = static_cast<uint32_t>(vocab);
  desc.sample_vocab = static_cast<uint32_t>(sample_vocab);
  desc.step_start = static_cast<uint32_t>(step_start);
  desc.num_steps = static_cast<uint32_t>(num_steps);
  desc.act_kind = static_cast<uint32_t>(act_kind);
  desc.msg_scale = static_cast<float>(msg_scale);
  desc.temp = static_cast<float>(temp);
  desc.eps = static_cast<float>(eps);
  desc.h_V = span_from_tensor(h_V, 4u);
  desc.h_E = span_from_tensor(h_E, eb);
  desc.E_idx = span_from_tensor(E_idx, 4u);
  desc.h_S = span_from_tensor(h_S, 4u);
  desc.decided = span_from_tensor(decided, 1u);
  desc.order = span_from_tensor(order, 4u);
  desc.w1 = span_from_tensor(w1, eb);
  desc.b1 = span_from_tensor(b1, 4u);
  desc.w2 = span_from_tensor(w2, eb);
  desc.b2 = span_from_tensor(b2, 4u);
  desc.w3 = span_from_tensor(w3, eb);
  desc.b3 = span_from_tensor(b3, 4u);
  desc.ln1_g = span_from_tensor(ln1_g, 4u);
  desc.ln1_b = span_from_tensor(ln1_b, 4u);
  desc.w_ff1 = span_from_tensor(w_ff1, eb);
  desc.b_ff1 = span_from_tensor(b_ff1, 4u);
  desc.w_ff2 = span_from_tensor(w_ff2, eb);
  desc.b_ff2 = span_from_tensor(b_ff2, 4u);
  desc.ln2_g = span_from_tensor(ln2_g, 4u);
  desc.ln2_b = span_from_tensor(ln2_b, 4u);
  desc.w_out = span_from_tensor(w_out, eb);
  desc.b_out = span_from_tensor(b_out, 4u);
  desc.w_s = opt_span_from_tensor(w_s, eb);
  desc.bias = opt_span_from_tensor(bias, 4u);
  desc.gumbel = opt_span_from_tensor(gumbel, 4u);
  desc.omit_mask = opt_span_from_tensor(omit, 1u);
  desc.logits_out = write_logits ? span_from_tensor(logits_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.tokens_out = span_from_tensor(tokens_out, 4u);

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_mpnn_step_v1(enc, &desc);
  });
  return std::make_tuple(tokens_out, logits_out);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_flash_ipa_fwd(
    const at::Tensor& q_scalar_in,
    const at::Tensor& k_scalar_in,
    const at::Tensor& v_scalar_in,
    const std::optional<at::Tensor>& q_pts_opt,
    const std::optional<at::Tensor>& k_pts_opt,
    const at::Tensor& v_pts_in,
    const at::Tensor& rot_in,
    const at::Tensor& trans_in,
    const at::Tensor& head_weights_in,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& z_opt,
    const std::optional<at::Tensor>& mask_opt,
    bool raw_head_weights,
    bool no_pair_term_scale,
    bool write_pts_norm,
    bool write_lse,
    double logit_scale_scalar,
    double logit_scale_point,
    double logit_scale_pair,
    double norm_eps) {
  at::Tensor qs = ensure_mps_contig(q_scalar_in);
  at::Tensor ks = ensure_mps_contig(k_scalar_in);
  at::Tensor vs = ensure_mps_contig(v_scalar_in);
  auto qp = ensure_opt_mps_contig(q_pts_opt);
  auto kp = ensure_opt_mps_contig(k_pts_opt);
  at::Tensor vp = ensure_mps_contig(v_pts_in);
  at::Tensor rot = ensure_mps_contig(rot_in);
  at::Tensor tr = ensure_mps_contig(trans_in);
  at::Tensor hw = ensure_mps_contig(head_weights_in);
  auto pb = ensure_opt_mps_contig(pair_bias_opt);
  auto z = ensure_opt_mps_contig(z_opt);
  auto msk = ensure_opt_mps_contig(mask_opt);

  TORCH_CHECK(qs.scalar_type() == c10::kFloat, "flash_ipa_fwd requires strict IEEE-FP32 tensors");
  const int64_t B = qs.size(0);
  const int64_t N = qs.size(1);
  const int64_t H = qs.size(2);
  const int64_t C_h = qs.size(3);
  const int64_t N_qp = qp.has_value() ? qp->size(3) : 0;
  const int64_t N_vp = vp.size(3);
  const int64_t C_z = z.has_value() ? z->size(3) : 0;

  at::Tensor out_s = at::empty(qs.sizes(), qs.options());
  at::Tensor out_p = at::empty(vp.sizes(), vp.options());
  at::Tensor out_pn = write_pts_norm
      ? at::empty({B, N, H, N_vp}, qs.options())
      : at::empty({0}, qs.options());
  at::Tensor out_z = z.has_value()
      ? at::empty({B, N, H, C_z}, qs.options())
      : at::empty({0}, qs.options());
  at::Tensor lse = write_lse
      ? at::empty({B, N, H}, qs.options())
      : at::empty({0}, qs.options());

  uint32_t flags = 0u;
  if (pb.has_value()) flags |= AFM_METAL_IPA_FLAG_HAS_PAIR_BIAS;
  if (z.has_value()) flags |= AFM_METAL_IPA_FLAG_HAS_PAIR_VAL;
  if (msk.has_value()) flags |= AFM_METAL_IPA_FLAG_HAS_MASK;
  if (raw_head_weights) flags |= AFM_METAL_IPA_FLAG_RAW_HEAD_W;
  if (no_pair_term_scale) flags |= AFM_METAL_IPA_FLAG_NO_PAIR_TERM_SCALE;
  if (write_pts_norm) flags |= AFM_METAL_IPA_FLAG_WRITE_PTS_NORM;
  if (write_lse) flags |= AFM_METAL_IPA_FLAG_WRITE_LSE;

  AfmMetalFlashIpaDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = AFM_METAL_DTYPE_FP32;
  desc.flags = flags;
  desc.B = static_cast<uint32_t>(B);
  desc.N = static_cast<uint32_t>(N);
  desc.H = static_cast<uint32_t>(H);
  desc.C_h = static_cast<uint32_t>(C_h);
  desc.N_qp = static_cast<uint32_t>(N_qp);
  desc.N_vp = static_cast<uint32_t>(N_vp);
  desc.C_z = static_cast<uint32_t>(C_z);
  desc.logit_scale_scalar = static_cast<float>(logit_scale_scalar);
  desc.logit_scale_point = static_cast<float>(logit_scale_point);
  desc.logit_scale_pair = static_cast<float>(logit_scale_pair);
  desc.norm_eps = static_cast<float>(norm_eps);
  desc.q_scalar = span_from_tensor(qs, 4u);
  desc.k_scalar = span_from_tensor(ks, 4u);
  desc.v_scalar = span_from_tensor(vs, 4u);
  desc.q_pts = opt_span_from_tensor(qp, 4u);
  desc.k_pts = opt_span_from_tensor(kp, 4u);
  desc.v_pts = span_from_tensor(vp, 4u);
  desc.rot = span_from_tensor(rot, 4u);
  desc.trans = span_from_tensor(tr, 4u);
  desc.head_weights = span_from_tensor(hw, 4u);
  desc.pair_bias = opt_span_from_tensor(pb, 4u);
  desc.z = opt_span_from_tensor(z, 4u);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.out_scalar = span_from_tensor(out_s, 4u);
  desc.out_pts_local = span_from_tensor(out_p, 4u);
  desc.out_pts_norm = write_pts_norm ? span_from_tensor(out_pn, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.out_pair = z.has_value() ? span_from_tensor(out_z, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.lse = write_lse ? span_from_tensor(lse, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_flash_ipa_fwd_v1(enc, &desc);
  });
  return std::make_tuple(out_s, out_p, out_pn, out_z, lse);
}

at::Tensor op_gemm(
    const at::Tensor& x_in,
    const at::Tensor& w_in,
    const std::optional<at::Tensor>& bias_opt,
    const std::optional<at::Tensor>& residual_opt,
    const std::optional<at::Tensor>& gate_opt,
    const std::optional<at::Tensor>& ln_gamma_opt,
    const std::optional<at::Tensor>& ln_beta_opt,
    bool gate_silu,
    bool act_relu,
    bool act_silu,
    double eps,
    double alpha) {
  TORCH_CHECK(!(act_relu && act_silu), "gemm: cannot set both act_relu and act_silu");
  at::Tensor x = ensure_mps_contig(x_in);
  at::Tensor w = ensure_mps_contig(w_in);
  auto bias = ensure_opt_mps_contig(bias_opt);
  auto res = ensure_opt_mps_contig(residual_opt);
  auto gate = ensure_opt_mps_contig(gate_opt);
  auto lg = ensure_opt_mps_contig(ln_gamma_opt);
  auto lb = ensure_opt_mps_contig(ln_beta_opt);

  TORCH_CHECK(x.dim() >= 2, "gemm: x must have rank >= 2");
  TORCH_CHECK(w.dim() == 2, "gemm: w must have shape [N, K]");
  const int64_t K = x.size(-1);
  const int64_t N = w.size(0);
  TORCH_CHECK(K > 0 && N > 0 && w.size(1) == K, "gemm: incompatible x/w shapes");
  const int64_t M = x.numel() / K;
  TORCH_CHECK(M > 0 && M <= std::numeric_limits<uint32_t>::max() &&
                  N <= std::numeric_limits<uint32_t>::max() &&
                  K <= std::numeric_limits<int32_t>::max(),
              "gemm: M and N must fit uint32 and K must fit int32");
  const uint32_t dt = scalar_type_to_afm_dtype(x.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(x.element_size());
  TORCH_CHECK(x.scalar_type() == c10::kFloat ||
                  x.scalar_type() == c10::kHalf ||
                  x.scalar_type() == c10::kBFloat16,
              "gemm: unsupported dtype ", x.scalar_type());
  TORCH_CHECK(w.scalar_type() == x.scalar_type(), "gemm: w dtype must match x dtype");
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == x.scalar_type(), "gemm: bias dtype must match x dtype");
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == N, "gemm: bias must have shape [N]");
  }
  if (res.has_value()) {
    TORCH_CHECK(res->scalar_type() == x.scalar_type(), "gemm: residual dtype must match x dtype");
    TORCH_CHECK(res->numel() == M * N, "gemm: residual numel must equal M * N");
  }
  if (gate.has_value()) {
    TORCH_CHECK(gate->scalar_type() == x.scalar_type(), "gemm: gate dtype must match x dtype");
    TORCH_CHECK(gate->numel() == M * N, "gemm: gate numel must equal M * N");
  }
  if (lb.has_value() && !lg.has_value()) {
    TORCH_CHECK(false, "gemm: ln_beta requires ln_gamma");
  }
  if (lg.has_value()) {
    TORCH_CHECK(lg->scalar_type() == c10::kFloat && lg->dim() == 1 && lg->size(0) == K,
                "gemm: ln_gamma must be float32 [K]");
  }
  if (lb.has_value()) {
    TORCH_CHECK(lb->scalar_type() == c10::kFloat && lb->dim() == 1 && lb->size(0) == K,
                "gemm: ln_beta must be float32 [K]");
  }

  std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end());
  out_sizes.back() = N;
  at::Tensor out = at::empty(out_sizes, x.options());

  uint32_t flags = 0u;
  if (bias.has_value()) flags |= AFM_METAL_GEMM_FLAG_HAS_BIAS;
  if (res.has_value()) flags |= AFM_METAL_GEMM_FLAG_HAS_RESIDUAL;
  if (gate.has_value()) {
    flags |= AFM_METAL_GEMM_FLAG_HAS_GATE;
    if (gate_silu) flags |= AFM_METAL_GEMM_FLAG_GATE_SILU;
  }
  if (act_relu) flags |= AFM_METAL_GEMM_FLAG_ACT_RELU;
  if (act_silu) flags |= AFM_METAL_GEMM_FLAG_ACT_SILU;
  if (lg.has_value()) {
    flags |= AFM_METAL_GEMM_FLAG_HAS_LN;
    if (lb.has_value()) flags |= AFM_METAL_GEMM_FLAG_HAS_LN_BIAS;
  }

  AfmMetalGemmDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.M = static_cast<uint32_t>(M);
  desc.N = static_cast<uint32_t>(N);
  desc.K = static_cast<uint32_t>(K);
  desc.eps = static_cast<float>(eps);
  desc.alpha = static_cast<float>(alpha);
  desc.x = span_from_tensor(x, eb);
  desc.w = span_from_tensor(w, eb);
  desc.bias = opt_span_from_tensor(bias, eb);
  desc.residual = opt_span_from_tensor(res, eb);
  desc.gate = opt_span_from_tensor(gate, eb);
  desc.ln_gamma = opt_span_from_tensor(lg, 4u);
  desc.ln_beta = opt_span_from_tensor(lb, 4u);
  desc.out = span_from_tensor(out, eb);

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_gemm_v1(enc, &desc);
  });
  return out;
}

at::Tensor op_pair_relu(
    const at::Tensor& x_in,
    const std::optional<at::Tensor>& ln_gamma_opt,
    const std::optional<at::Tensor>& ln_beta_opt,
    const at::Tensor& w1_in,
    const std::optional<at::Tensor>& b1_opt,
    const at::Tensor& w2_in,
    const std::optional<at::Tensor>& b2_opt,
    const std::optional<at::Tensor>& residual_opt,
    double eps) {
  at::Tensor x = ensure_mps_contig(x_in);
  at::Tensor w1 = ensure_mps_contig(w1_in);
  at::Tensor w2 = ensure_mps_contig(w2_in);
  auto lg = ensure_opt_mps_contig(ln_gamma_opt);
  auto lb = ensure_opt_mps_contig(ln_beta_opt);
  auto b1 = ensure_opt_mps_contig(b1_opt);
  auto b2 = ensure_opt_mps_contig(b2_opt);
  auto res = ensure_opt_mps_contig(residual_opt);

  TORCH_CHECK(x.dim() >= 2, "pair_relu: x must have rank >= 2");
  const int64_t C = x.size(-1);
  TORCH_CHECK(C > 0, "pair_relu: trailing dim C must be > 0");
  const int64_t M = x.numel() / C;
  TORCH_CHECK(w1.dim() == 2 && w2.dim() == 2, "pair_relu: w1 and w2 must be 2D");
  const int64_t H = w1.size(0);
  TORCH_CHECK(H > 0 && w1.size(1) == C && w2.size(0) == C && w2.size(1) == H,
              "pair_relu: incompatible w1/w2 shapes");
  TORCH_CHECK(M <= std::numeric_limits<uint32_t>::max() &&
                  C <= std::numeric_limits<int32_t>::max() && H <= std::numeric_limits<int32_t>::max(),
              "pair_relu: M must fit uint32 and C and H must fit int32");
  TORCH_CHECK(x.scalar_type() == c10::kFloat ||
                  x.scalar_type() == c10::kHalf ||
                  x.scalar_type() == c10::kBFloat16,
              "pair_relu: unsupported dtype ", x.scalar_type());
  TORCH_CHECK(w1.scalar_type() == x.scalar_type() && w2.scalar_type() == x.scalar_type(),
              "pair_relu: x, w1, and w2 must share dtype");
  if (b1.has_value()) {
    TORCH_CHECK(b1->scalar_type() == x.scalar_type() && b1->dim() == 1 && b1->size(0) == H,
                "pair_relu: b1 must match x dtype and have shape [H]");
  }
  if (b2.has_value()) {
    TORCH_CHECK(b2->scalar_type() == x.scalar_type() && b2->dim() == 1 && b2->size(0) == C,
                "pair_relu: b2 must match x dtype and have shape [C]");
  }
  if (res.has_value()) {
    TORCH_CHECK(res->scalar_type() == x.scalar_type() && res->numel() == x.numel(),
                "pair_relu: residual must match x dtype and numel");
  }
  if (lb.has_value() && !lg.has_value()) {
    TORCH_CHECK(false, "pair_relu: ln_beta requires ln_gamma");
  }
  if (lg.has_value()) {
    TORCH_CHECK(lg->scalar_type() == c10::kFloat && lg->dim() == 1 && lg->size(0) == C,
                "pair_relu: ln_gamma must be float32 [C]");
  }
  if (lb.has_value()) {
    TORCH_CHECK(lb->scalar_type() == c10::kFloat && lb->dim() == 1 && lb->size(0) == C,
                "pair_relu: ln_beta must be float32 [C]");
  }

  const uint32_t dt = scalar_type_to_afm_dtype(x.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(x.element_size());
  at::Tensor out = at::empty(x.sizes(), x.options());

  uint32_t flags = 0u;
  if (lg.has_value()) {
    flags |= AFM_METAL_PRELU_FLAG_HAS_LN;
    if (lb.has_value()) flags |= AFM_METAL_PRELU_FLAG_HAS_LN_BIAS;
  }
  if (b1.has_value()) flags |= AFM_METAL_PRELU_FLAG_HAS_B1;
  if (b2.has_value()) flags |= AFM_METAL_PRELU_FLAG_HAS_B2;
  if (res.has_value()) flags |= AFM_METAL_PRELU_FLAG_HAS_RESIDUAL;

  AfmMetalPairReluDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.M = static_cast<uint32_t>(M);
  desc.C = static_cast<uint32_t>(C);
  desc.H = static_cast<uint32_t>(H);
  desc.eps = static_cast<float>(eps);
  desc.x = span_from_tensor(x, eb);
  desc.ln_gamma = opt_span_from_tensor(lg, 4u);
  desc.ln_beta = opt_span_from_tensor(lb, 4u);
  desc.w1 = span_from_tensor(w1, eb);
  desc.b1 = opt_span_from_tensor(b1, eb);
  desc.w2 = span_from_tensor(w2, eb);
  desc.b2 = opt_span_from_tensor(b2, eb);
  desc.residual = opt_span_from_tensor(res, eb);
  desc.out = span_from_tensor(out, eb);

  ensure_core_initialized();
  const uint64_t scratch_bytes = afm_metal_pair_relu_scratch_bytes_v1(&desc);
  at::Tensor scratch = alloc_mps_scratch(scratch_bytes, x, "pair_relu", desc.scratch);

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_pair_relu_v1(enc, &desc);
  });
  return out;
}

std::tuple<at::Tensor, at::Tensor> op_single_apb_fwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& seq_mask_opt,
    const std::optional<at::Tensor>& gate_opt,
    bool bias_bhlh,
    bool write_lse,
    double scale) {
  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  auto pb = ensure_opt_mps_contig(pair_bias_opt);
  auto sm = ensure_opt_mps_contig(seq_mask_opt);
  auto gt = ensure_opt_mps_contig(gate_opt);

  TORCH_CHECK(q.dim() == 4, "single_apb_fwd expects [B, L, H, D]");
  const int64_t B = q.size(0);
  const int64_t L = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  TORCH_CHECK(B > 0 && L > 0 && H >= 1 && H <= 32 && D >= 1 && D <= 128,
              "single_apb_fwd: require B>0, L>0, 1<=H<=32, 1<=D<=128");
  TORCH_CHECK(B <= std::numeric_limits<uint32_t>::max() && L <= std::numeric_limits<uint32_t>::max(),
              "single_apb_fwd: B and L must fit uint32");
  TORCH_CHECK(q.scalar_type() == c10::kFloat ||
                  q.scalar_type() == c10::kHalf ||
                  q.scalar_type() == c10::kBFloat16,
              "single_apb_fwd: unsupported dtype ", q.scalar_type());
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(),
              "single_apb_fwd: k and v shapes must match q shape");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
              "single_apb_fwd: k and v dtypes must match q dtype");
  if (pb.has_value()) {
    TORCH_CHECK(pb->scalar_type() == q.scalar_type(),
                "single_apb_fwd: pair_bias dtype must match q dtype");
    if (bias_bhlh) {
      TORCH_CHECK(pb->dim() == 4 && pb->size(0) == B && pb->size(1) == H &&
                      pb->size(2) == L && pb->size(3) == L,
                  "single_apb_fwd: pair_bias (bias_bhlh=true) must have shape [B, H, L, L]");
    } else {
      TORCH_CHECK(pb->dim() == 4 && pb->size(0) == B && pb->size(1) == L &&
                      pb->size(2) == L && pb->size(3) == H,
                  "single_apb_fwd: pair_bias must have shape [B, L, L, H]");
    }
  }
  if (sm.has_value()) {
    TORCH_CHECK(sm->scalar_type() == c10::kFloat,
                "single_apb_fwd: seq_mask dtype must be float32");
    TORCH_CHECK(sm->dim() == 2 && sm->size(0) == B && sm->size(1) == L,
                "single_apb_fwd: seq_mask must have shape [B, L]");
  }
  if (gt.has_value()) {
    TORCH_CHECK(gt->scalar_type() == q.scalar_type(),
                "single_apb_fwd: gate dtype must match q dtype");
    TORCH_CHECK(gt->sizes() == q.sizes(),
                "single_apb_fwd: gate shape must match q shape");
  }

  const uint32_t dt = scalar_type_to_afm_dtype(q.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(q.element_size());
  at::Tensor out = at::empty(q.sizes(), q.options());
  at::Tensor lse = write_lse
      ? at::empty({B, L, H}, q.options().dtype(c10::kFloat))
      : at::empty({0}, q.options().dtype(c10::kFloat));

  uint32_t flags = 0u;
  if (pb.has_value()) flags |= AFM_METAL_SAPB_FLAG_HAS_BIAS;
  if (sm.has_value()) flags |= AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK;
  if (gt.has_value()) flags |= AFM_METAL_SAPB_FLAG_HAS_GATE;
  if (bias_bhlh) flags |= AFM_METAL_SAPB_FLAG_BIAS_BHLH;
  if (write_lse) flags |= AFM_METAL_SAPB_FLAG_WRITE_LSE;

  AfmMetalSingleApbDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.B = static_cast<uint32_t>(B);
  desc.L = static_cast<uint32_t>(L);
  desc.H = static_cast<uint32_t>(H);
  desc.D = static_cast<uint32_t>(D);
  desc.scale = static_cast<float>(scale);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.pair_bias = opt_span_from_tensor(pb, eb);
  desc.seq_mask = opt_span_from_tensor(sm, 4u);
  desc.gate = opt_span_from_tensor(gt, eb);
  desc.out = span_from_tensor(out, eb);
  desc.lse = write_lse ? span_from_tensor(lse, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_single_apb_fwd_v1(enc, &desc);
  });
  return std::make_tuple(out, lse);
}

at::Tensor op_trimul_full(
    const at::Tensor& z_in,
    const std::optional<at::Tensor>& mask_opt,
    const std::optional<at::Tensor>& ln_in_g_opt,
    const std::optional<at::Tensor>& ln_in_b_opt,
    const at::Tensor& w_a_in,
    const at::Tensor& w_ga_in,
    const at::Tensor& w_b_in,
    const at::Tensor& w_gb_in,
    const std::optional<at::Tensor>& ln_out_g_opt,
    const std::optional<at::Tensor>& ln_out_b_opt,
    const at::Tensor& w_out_in,
    const at::Tensor& w_g_in,
    const std::optional<at::Tensor>& residual_opt,
    bool is_incoming,
    int64_t c_chunk,
    double eps_in,
    double eps_out) {
  at::Tensor z = ensure_mps_contig(z_in);
  auto msk = ensure_opt_mps_contig(mask_opt);
  auto lig = ensure_opt_mps_contig(ln_in_g_opt);
  auto lib = ensure_opt_mps_contig(ln_in_b_opt);
  at::Tensor wa = ensure_mps_contig(w_a_in);
  at::Tensor wga = ensure_mps_contig(w_ga_in);
  at::Tensor wb = ensure_mps_contig(w_b_in);
  at::Tensor wgb = ensure_mps_contig(w_gb_in);
  auto log_ = ensure_opt_mps_contig(ln_out_g_opt);
  auto lob = ensure_opt_mps_contig(ln_out_b_opt);
  at::Tensor wo = ensure_mps_contig(w_out_in);
  at::Tensor wg = ensure_mps_contig(w_g_in);
  auto res = ensure_opt_mps_contig(residual_opt);

  TORCH_CHECK(z.dim() == 4 && z.size(1) == z.size(2),
              "trimul_full expects square [B, L, L, C]");
  TORCH_CHECK(c_chunk >= 0 && c_chunk <= std::numeric_limits<uint32_t>::max(),
              "trimul_full: c_chunk must be >= 0");
  const int64_t B = z.size(0);
  const int64_t L = z.size(1);
  const int64_t C = z.size(3);
  TORCH_CHECK(wa.dim() == 2 && wa.size(1) == C, "trimul_full: w_a must have shape [Cm, C]");
  const int64_t Cm = wa.size(0);
  TORCH_CHECK(B > 0 && L > 0 && C > 0 && Cm > 0, "trimul_full: dimensions must be > 0");
  TORCH_CHECK(z.numel() / C <= std::numeric_limits<int32_t>::max() &&
                  C <= std::numeric_limits<int32_t>::max() && Cm <= std::numeric_limits<int32_t>::max(),
              "trimul_full: B * L * L, C and Cm must fit int32");
  TORCH_CHECK(z.scalar_type() == c10::kFloat ||
                  z.scalar_type() == c10::kHalf ||
                  z.scalar_type() == c10::kBFloat16,
              "trimul_full: unsupported dtype ", z.scalar_type());
  TORCH_CHECK(wga.sizes() == wa.sizes() && wb.sizes() == wa.sizes() && wgb.sizes() == wa.sizes(),
              "trimul_full: w_a, w_ga, w_b, w_gb must all have shape [Cm, C]");
  TORCH_CHECK(wo.dim() == 2 && wo.size(0) == C && wo.size(1) == Cm,
              "trimul_full: w_out must have shape [C, Cm]");
  TORCH_CHECK(wg.dim() == 2 && wg.size(0) == C && wg.size(1) == C,
              "trimul_full: w_g must have shape [C, C]");
  TORCH_CHECK(wa.scalar_type() == z.scalar_type() &&
                  wga.scalar_type() == z.scalar_type() &&
                  wb.scalar_type() == z.scalar_type() &&
                  wgb.scalar_type() == z.scalar_type() &&
                  wo.scalar_type() == z.scalar_type() &&
                  wg.scalar_type() == z.scalar_type(),
              "trimul_full: all weight tensors must share dtype with z");
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == L && msk->size(2) == L,
                "trimul_full: mask must be float32 [B, L, L]");
  }
  if (lib.has_value() && !lig.has_value()) {
    TORCH_CHECK(false, "trimul_full: ln_in_b requires ln_in_g");
  }
  if (lob.has_value() && !log_.has_value()) {
    TORCH_CHECK(false, "trimul_full: ln_out_b requires ln_out_g");
  }
  if (lig.has_value()) {
    TORCH_CHECK(lig->scalar_type() == c10::kFloat && lig->dim() == 1 && lig->size(0) == C,
                "trimul_full: ln_in_g must be float32 [C]");
  }
  if (lib.has_value()) {
    TORCH_CHECK(lib->scalar_type() == c10::kFloat && lib->dim() == 1 && lib->size(0) == C,
                "trimul_full: ln_in_b must be float32 [C]");
  }
  if (log_.has_value()) {
    TORCH_CHECK(log_->scalar_type() == c10::kFloat && log_->dim() == 1 && log_->size(0) == Cm,
                "trimul_full: ln_out_g must be float32 [Cm]");
  }
  if (lob.has_value()) {
    TORCH_CHECK(lob->scalar_type() == c10::kFloat && lob->dim() == 1 && lob->size(0) == Cm,
                "trimul_full: ln_out_b must be float32 [Cm]");
  }
  if (res.has_value()) {
    TORCH_CHECK(res->scalar_type() == z.scalar_type() && res->sizes() == z.sizes(),
                "trimul_full: residual must match z dtype and shape");
  }

  const uint32_t dt = scalar_type_to_afm_dtype(z.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(z.element_size());
  at::Tensor out = at::empty(z.sizes(), z.options());

  uint32_t flags = 0u;
  if (is_incoming) flags |= AFM_METAL_TRIMUL_FULL_FLAG_INCOMING;
  if (msk.has_value()) flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK;
  if (lig.has_value()) {
    flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN;
    if (lib.has_value()) flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS;
  }
  if (log_.has_value()) {
    flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN;
    if (lob.has_value()) flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS;
  }
  if (res.has_value()) flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL;

  AfmMetalTriMulFullDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dt;
  desc.flags = flags;
  desc.B = static_cast<uint32_t>(B);
  desc.L = static_cast<uint32_t>(L);
  desc.C = static_cast<uint32_t>(C);
  desc.Cm = static_cast<uint32_t>(Cm);
  desc.c_chunk = static_cast<uint32_t>(c_chunk);
  desc.eps_in = static_cast<float>(eps_in);
  desc.eps_out = static_cast<float>(eps_out);
  desc.z = span_from_tensor(z, eb);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.ln_in_g = opt_span_from_tensor(lig, 4u);
  desc.ln_in_b = opt_span_from_tensor(lib, 4u);
  desc.w_a = span_from_tensor(wa, eb);
  desc.w_ga = span_from_tensor(wga, eb);
  desc.w_b = span_from_tensor(wb, eb);
  desc.w_gb = span_from_tensor(wgb, eb);
  desc.ln_out_g = opt_span_from_tensor(log_, 4u);
  desc.ln_out_b = opt_span_from_tensor(lob, 4u);
  desc.w_out = span_from_tensor(wo, eb);
  desc.w_g = span_from_tensor(wg, eb);
  desc.residual = opt_span_from_tensor(res, eb);
  desc.out = span_from_tensor(out, eb);

  ensure_core_initialized();
  const uint64_t scratch_bytes = afm_metal_trimul_full_scratch_bytes_v1(&desc);
  at::Tensor scratch = alloc_mps_scratch(scratch_bytes, z, "trimul_full", desc.scratch);

  run_on_current_mps_encoder([&](void* enc) {
    return afm_metal_trimul_full_v1(enc, &desc);
  });
  return out;
}

constexpr int64_t kPfWeightsPerBlock = 64;
constexpr int64_t kEsmcWeightsPerBlock = 17;

inline uint32_t checked_u32(int64_t val, const char* op_name, const char* arg_name) {
  TORCH_CHECK(val >= 0 && val <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              op_name, ": ", arg_name, " out of uint32_t range: ", val);
  return static_cast<uint32_t>(val);
}

AfmMetalSpanV1 pin_opt_span_shape(
    const std::optional<at::Tensor>& opt,
    c10::ScalarType expected_dt,
    c10::IntArrayRef expected_shape,
    std::vector<at::Tensor>& pinned,
    const char* name,
    bool required) {
  if (!opt.has_value() || !opt->defined()) {
    TORCH_CHECK(!required, name, " is required");
    return AfmMetalSpanV1{nullptr, 0u, 0u};
  }
  TORCH_CHECK(opt->scalar_type() == expected_dt, name, " has unexpected dtype ", opt->scalar_type());
  TORCH_CHECK(opt->sizes() == expected_shape,
              name, " has unexpected shape ", opt->sizes(), "; expected ", expected_shape);
  at::Tensor t = ensure_mps_contig(*opt);
  const uint64_t eb = static_cast<uint64_t>(t.element_size());
  AfmMetalSpanV1 s = span_from_tensor(t, eb);
  pinned.push_back(std::move(t));
  return s;
}

AfmMetalSpanV1 pin_list_span_1d(
    const c10::List<std::optional<at::Tensor>>& list,
    int64_t idx,
    c10::ScalarType expected_dt,
    int64_t d0,
    std::vector<at::Tensor>& pinned,
    const char* name,
    bool required) {
  return pin_opt_span_shape(list.get(idx), expected_dt, {d0}, pinned, name, required);
}

AfmMetalSpanV1 pin_list_span_2d(
    const c10::List<std::optional<at::Tensor>>& list,
    int64_t idx,
    c10::ScalarType expected_dt,
    int64_t d0,
    int64_t d1,
    std::vector<at::Tensor>& pinned,
    const char* name,
    bool required) {
  return pin_opt_span_shape(list.get(idx), expected_dt, {d0, d1}, pinned, name, required);
}

std::tuple<at::Tensor, std::optional<at::Tensor>> op_pairformer_stack_fwd(
    const at::Tensor& z_in,
    const std::optional<at::Tensor>& s_opt,
    const std::optional<at::Tensor>& pair_mask_opt,
    const std::optional<at::Tensor>& seq_mask_opt,
    const c10::List<std::optional<at::Tensor>>& block_weights,
    int64_t n_blocks,
    int64_t n_passes,
    int64_t c_m,
    int64_t h_ta,
    int64_t d_ta,
    int64_t h_z_ff,
    int64_t h_s,
    int64_t d_s,
    int64_t h_s_ff,
    int64_t flags_in,
    double eps) {
  constexpr uint32_t kPfValidFlags = AFM_METAL_PF_FLAG_VALID_MASK;
  TORCH_CHECK((static_cast<uint64_t>(flags_in) & ~uint64_t{kPfValidFlags}) == 0u,
              "pairformer_stack_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  const bool has_single = (flags & AFM_METAL_PF_FLAG_HAS_SINGLE) != 0u;
  const bool pair_is_relu = (flags & AFM_METAL_PF_FLAG_TRANS_IS_RELU) != 0u;
  const bool single_is_relu = (flags & AFM_METAL_PF_FLAG_SINGLE_IS_RELU) != 0u;

  TORCH_CHECK(z_in.dim() == 4 && z_in.size(1) == z_in.size(2),
              "pairformer_stack_fwd: z must have shape [B, L, L, C_z]");
  const c10::ScalarType st = z_in.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "pairformer_stack_fwd: unsupported dtype ", st);
  const int64_t B = z_in.size(0);
  const int64_t L = z_in.size(1);
  const int64_t C_z = z_in.size(3);
  TORCH_CHECK(B > 0 && L > 0 && C_z > 0 && c_m > 0 && h_z_ff > 0,
              "pairformer_stack_fwd: B, L, C_z, c_m, h_z_ff must be > 0");
  TORCH_CHECK(n_blocks > 0 && n_passes >= 1,
              "pairformer_stack_fwd: require n_blocks > 0 and n_passes >= 1");
  TORCH_CHECK(n_blocks <= std::numeric_limits<int64_t>::max() / kPfWeightsPerBlock,
              "pairformer_stack_fwd: n_blocks overflow");
  TORCH_CHECK((h_ta == 0 && d_ta == 0) || (h_ta >= 1 && h_ta <= 32 && d_ta >= 1 && d_ta <= 64),
              "pairformer_stack_fwd: require (h_ta,d_ta)==(0,0) or 1<=h_ta<=32, 1<=d_ta<=64");
  TORCH_CHECK(static_cast<int64_t>(block_weights.size()) == n_blocks * kPfWeightsPerBlock,
              "pairformer_stack_fwd: block_weights length must equal n_blocks * 64");

  const bool has_ta = (h_ta > 0 && d_ta > 0);
  at::Tensor z_out = ensure_mps_contig(z_in).clone();
  at::Tensor s_out;
  int64_t C_s = 0;
  if (has_single) {
    TORCH_CHECK(s_opt.has_value() && s_opt->defined(),
                "pairformer_stack_fwd: s tensor is required when HAS_SINGLE is set");
    TORCH_CHECK(s_opt->dim() == 3 && s_opt->size(0) == B && s_opt->size(1) == L &&
                    s_opt->scalar_type() == st,
                "pairformer_stack_fwd: s must be [B, L, C_s] matching z dtype");
    C_s = s_opt->size(2);
    TORCH_CHECK(C_s > 0 && h_s >= 1 && h_s <= 32 && d_s >= 1 && d_s <= 128 && h_s_ff > 0,
                "pairformer_stack_fwd: invalid single-track dimensions");
    s_out = ensure_mps_contig(*s_opt).clone();
  }

  auto pm = ensure_opt_mps_contig(pair_mask_opt);
  auto sm = ensure_opt_mps_contig(seq_mask_opt);
  if (pm.has_value()) {
    TORCH_CHECK(pm->scalar_type() == c10::kFloat && pm->dim() == 3 &&
                    pm->size(0) == B && pm->size(1) == L && pm->size(2) == L,
                "pairformer_stack_fwd: pair_mask must be float32 [B, L, L]");
    flags |= AFM_METAL_PF_FLAG_HAS_PAIR_MASK;
  } else {
    flags &= ~AFM_METAL_PF_FLAG_HAS_PAIR_MASK;
  }
  if (sm.has_value()) {
    TORCH_CHECK(sm->scalar_type() == c10::kFloat && sm->dim() == 2 &&
                    sm->size(0) == B && sm->size(1) == L,
                "pairformer_stack_fwd: seq_mask must be float32 [B, L]");
    flags |= AFM_METAL_PF_FLAG_HAS_SEQ_MASK;
  } else {
    flags &= ~AFM_METAL_PF_FLAG_HAS_SEQ_MASK;
  }

  const uint32_t B_u32 = checked_u32(B, "pairformer_stack_fwd", "B");
  const uint32_t L_u32 = checked_u32(L, "pairformer_stack_fwd", "L");
  const uint32_t C_z_u32 = checked_u32(C_z, "pairformer_stack_fwd", "C_z");
  const uint32_t c_m_u32 = checked_u32(c_m, "pairformer_stack_fwd", "c_m");
  const uint32_t h_ta_u32 = checked_u32(h_ta, "pairformer_stack_fwd", "h_ta");
  const uint32_t d_ta_u32 = checked_u32(d_ta, "pairformer_stack_fwd", "d_ta");
  const uint32_t h_z_ff_u32 = checked_u32(h_z_ff, "pairformer_stack_fwd", "h_z_ff");
  const uint32_t C_s_u32 = checked_u32(C_s, "pairformer_stack_fwd", "C_s");
  const uint32_t h_s_u32 = has_single ? checked_u32(h_s, "pairformer_stack_fwd", "h_s") : 0u;
  const uint32_t d_s_u32 = has_single ? checked_u32(d_s, "pairformer_stack_fwd", "d_s") : 0u;
  const uint32_t h_s_ff_u32 = has_single ? checked_u32(h_s_ff, "pairformer_stack_fwd", "h_s_ff") : 0u;
  const uint32_t n_blocks_u32 = checked_u32(n_blocks, "pairformer_stack_fwd", "n_blocks");
  const uint32_t n_passes_u32 = checked_u32(n_passes, "pairformer_stack_fwd", "n_passes");
  const int64_t hd_ta = h_ta * d_ta;
  const int64_t hd_s = has_single ? (h_s * d_s) : 0;

  std::vector<at::Tensor> pinned;
  pinned.reserve(static_cast<size_t>(n_blocks * kPfWeightsPerBlock));
  std::vector<AfmMetalPairformerBlockV1> blocks(static_cast<size_t>(n_blocks));

  for (int64_t i = 0; i < n_blocks; ++i) {
    const int64_t base = i * kPfWeightsPerBlock;
    AfmMetalPairformerBlockV1& blk = blocks[static_cast<size_t>(i)];

    auto pack_tm = [&](AfmMetalTriMulWeightsV1& tm, int64_t off) {
      tm.ln_in_g  = pin_list_span_1d(block_weights, off + 0, c10::kFloat, C_z, pinned, "tm.ln_in_g", true);
      tm.ln_in_b  = pin_list_span_1d(block_weights, off + 1, c10::kFloat, C_z, pinned, "tm.ln_in_b", false);
      tm.w_a      = pin_list_span_2d(block_weights, off + 2, st, c_m, C_z, pinned, "tm.w_a", true);
      tm.w_ga     = pin_list_span_2d(block_weights, off + 3, st, c_m, C_z, pinned, "tm.w_ga", true);
      tm.w_b      = pin_list_span_2d(block_weights, off + 4, st, c_m, C_z, pinned, "tm.w_b", true);
      tm.w_gb     = pin_list_span_2d(block_weights, off + 5, st, c_m, C_z, pinned, "tm.w_gb", true);
      tm.ln_out_g = pin_list_span_1d(block_weights, off + 6, c10::kFloat, c_m, pinned, "tm.ln_out_g", true);
      tm.ln_out_b = pin_list_span_1d(block_weights, off + 7, c10::kFloat, c_m, pinned, "tm.ln_out_b", false);
      tm.w_out    = pin_list_span_2d(block_weights, off + 8, st, C_z, c_m, pinned, "tm.w_out", true);
      tm.w_g      = pin_list_span_2d(block_weights, off + 9, st, C_z, C_z, pinned, "tm.w_g", true);
    };
    pack_tm(blk.tm_out, base + 0);
    pack_tm(blk.tm_in, base + 10);

    if (has_ta) {
      auto pack_ta = [&](AfmMetalTriAttnWeightsV1& ta, int64_t off) {
        ta.ln_g = pin_list_span_1d(block_weights, off + 0, c10::kFloat, C_z, pinned, "ta.ln_g", true);
        ta.ln_b = pin_list_span_1d(block_weights, off + 1, c10::kFloat, C_z, pinned, "ta.ln_b", false);
        ta.w_q  = pin_list_span_2d(block_weights, off + 2, st, hd_ta, C_z, pinned, "ta.w_q", true);
        ta.w_k  = pin_list_span_2d(block_weights, off + 3, st, hd_ta, C_z, pinned, "ta.w_k", true);
        ta.w_v  = pin_list_span_2d(block_weights, off + 4, st, hd_ta, C_z, pinned, "ta.w_v", true);
        ta.w_g  = pin_list_span_2d(block_weights, off + 5, st, hd_ta, C_z, pinned, "ta.w_g", true);
        ta.w_b  = pin_list_span_2d(block_weights, off + 6, st, h_ta, C_z, pinned, "ta.w_b", true);
        ta.w_o  = pin_list_span_2d(block_weights, off + 7, st, C_z, hd_ta, pinned, "ta.w_o", true);
        ta.b_o  = pin_list_span_1d(block_weights, off + 8, st, C_z, pinned, "ta.b_o", false);
      };
      pack_ta(blk.ta_start, base + 20);
      pack_ta(blk.ta_end, base + 29);
    }

    auto pack_trans = [&](AfmMetalTransitionWeightsV1& tr, int64_t off, int64_t c_dim, int64_t h_dim, bool is_relu) {
      tr.ln_g        = pin_list_span_1d(block_weights, off + 0, c10::kFloat, c_dim, pinned, "tr.ln_g", true);
      tr.ln_b        = pin_list_span_1d(block_weights, off + 1, c10::kFloat, c_dim, pinned, "tr.ln_b", false);
      tr.w_gate_or_1 = pin_list_span_2d(block_weights, off + 2, st, h_dim, c_dim, pinned, "tr.w_gate_or_1", true);
      tr.w_val       = pin_list_span_2d(block_weights, off + 3, st, h_dim, c_dim, pinned, "tr.w_val", !is_relu);
      tr.b_1         = pin_list_span_1d(block_weights, off + 4, st, h_dim, pinned, "tr.b_1", false);
      tr.w_down_or_2 = pin_list_span_2d(block_weights, off + 5, st, c_dim, h_dim, pinned, "tr.w_down_or_2", true);
      tr.b_down_or_2 = pin_list_span_1d(
          block_weights, off + 6, is_relu ? st : c10::kFloat, c_dim, pinned, "tr.b_down_or_2", false);
    };
    pack_trans(blk.pair_trans, base + 38, C_z, h_z_ff, pair_is_relu);

    if (has_single) {
      AfmMetalSingleApbWeightsV1& apb = blk.single_apb;
      const int64_t off = base + 45;
      apb.s_ln_g = pin_list_span_1d(block_weights, off + 0, c10::kFloat, C_s, pinned, "apb.s_ln_g", true);
      apb.s_ln_b = pin_list_span_1d(block_weights, off + 1, c10::kFloat, C_s, pinned, "apb.s_ln_b", false);
      apb.z_ln_g = pin_list_span_1d(block_weights, off + 2, c10::kFloat, C_z, pinned, "apb.z_ln_g", false);
      apb.z_ln_b = pin_list_span_1d(block_weights, off + 3, c10::kFloat, C_z, pinned, "apb.z_ln_b", false);
      apb.w_q    = pin_list_span_2d(block_weights, off + 4, st, hd_s, C_s, pinned, "apb.w_q", true);
      apb.w_k    = pin_list_span_2d(block_weights, off + 5, st, hd_s, C_s, pinned, "apb.w_k", true);
      apb.w_v    = pin_list_span_2d(block_weights, off + 6, st, hd_s, C_s, pinned, "apb.w_v", true);
      apb.w_g    = pin_list_span_2d(block_weights, off + 7, st, hd_s, C_s, pinned, "apb.w_g", true);
      apb.b_q    = pin_list_span_1d(block_weights, off + 8, st, hd_s, pinned, "apb.b_q", false);
      apb.w_b    = pin_list_span_2d(block_weights, off + 9, st, h_s, C_z, pinned, "apb.w_b", true);
      apb.w_o    = pin_list_span_2d(block_weights, off + 10, st, C_s, hd_s, pinned, "apb.w_o", true);
      apb.b_o    = pin_list_span_1d(block_weights, off + 11, st, C_s, pinned, "apb.b_o", false);
      pack_trans(blk.single_trans, base + 57, C_s, h_s_ff, single_is_relu);
    }
  }

  const uint32_t dt = scalar_type_to_afm_dtype(st);
  const uint64_t eb = static_cast<uint64_t>(z_out.element_size());

  AfmMetalPairformerStackDescV1 desc{};
  desc.abi_version = AFM_METAL_ABI_VERSION;
  desc.struct_size = sizeof(desc);
  desc.B = B_u32;
  desc.L = L_u32;
  desc.C_z = C_z_u32;
  desc.C_m = c_m_u32;
  desc.H_ta = h_ta_u32;
  desc.D_ta = d_ta_u32;
  desc.H_z_ff = h_z_ff_u32;
  desc.C_s = C_s_u32;
  desc.H_s = h_s_u32;
  desc.D_s = d_s_u32;
  desc.H_s_ff = h_s_ff_u32;
  desc.n_blocks = n_blocks_u32;
  desc.n_passes = n_passes_u32;
  desc.dtype = dt;
  desc.flags = flags;
  desc.eps = static_cast<float>(eps);
  desc.blocks = blocks.data();
  desc.z_inout = span_from_tensor(z_out, eb);
  desc.s_inout = has_single ? span_from_tensor(s_out, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.pair_mask = opt_span_from_tensor(pm, 4u);
  desc.seq_mask = opt_span_from_tensor(sm, 4u);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_pairformer_workspace_bytes_v1(&desc);
  at::Tensor ws = alloc_mps_scratch(ws_bytes, z_out, "pairformer_stack_fwd", desc.workspace);

  run_batch_on_current_mps_encoder([&](void* enc) {
    return afm_metal_pairformer_stack_v1(enc, &desc);
  });
  return std::make_tuple(
      z_out,
      has_single ? std::optional<at::Tensor>(s_out) : std::nullopt);
}

std::tuple<at::Tensor, std::optional<at::Tensor>> op_esmc_stack_fwd(
    const at::Tensor& x_in,
    const at::Tensor& cos_buf_in,
    const at::Tensor& sin_buf_in,
    const std::optional<at::Tensor>& mask_or_seqid_opt,
    const std::optional<at::Tensor>& final_ln_g_opt,
    const std::optional<at::Tensor>& final_ln_b_opt,
    const c10::List<std::optional<at::Tensor>>& block_weights,
    const c10::List<double>& attn_res_scales,
    const c10::List<double>& ffn_res_scales,
    const c10::List<double>& s_combine_weights,
    int64_t n_blocks,
    int64_t h,
    int64_t d,
    int64_t h_ff,
    int64_t norm_kind,
    int64_t flags_in,
    double eps,
    double scale,
    double s_combine_w0,
    const std::optional<at::Tensor>& combine_ln_g_opt = std::nullopt,
    const std::optional<at::Tensor>& combine_ln_b_opt = std::nullopt,
    double combine_ln_eps = 0.0,
    bool combine_post_final_ln = false) {
  constexpr uint32_t kEsmcStackValidFlags = 0x7Fu;
  TORCH_CHECK((static_cast<uint64_t>(flags_in) & ~uint64_t{kEsmcStackValidFlags}) == 0u,
              "esmc_stack_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  const bool has_key_mask = (flags & AFM_METAL_ESMC_STACK_FLAG_HAS_KEY_MASK) != 0u;
  const bool has_seq_id = (flags & AFM_METAL_ESMC_STACK_FLAG_HAS_SEQ_ID) != 0u;
  const bool ffn_gelu = (flags & AFM_METAL_ESMC_STACK_FLAG_FFN_GELU) != 0u;
  const bool has_final_ln = (flags & AFM_METAL_ESMC_STACK_FLAG_HAS_FINAL_LN) != 0u;
  const bool has_s_combine = (flags & AFM_METAL_ESMC_STACK_FLAG_HAS_S_COMBINE) != 0u;
  TORCH_CHECK(!(has_key_mask && has_seq_id),
              "esmc_stack_fwd: HAS_KEY_MASK and HAS_SEQ_ID are mutually exclusive");
  TORCH_CHECK(norm_kind >= 0 && norm_kind <= AFM_METAL_ESMC_NORM_HEAD_LN,
              "esmc_stack_fwd: invalid norm_kind ", norm_kind);

  TORCH_CHECK(x_in.dim() == 3, "esmc_stack_fwd: x must have shape [B, L, C]");
  const c10::ScalarType st = x_in.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "esmc_stack_fwd: unsupported dtype ", st);
  const int64_t B = x_in.size(0);
  const int64_t L = x_in.size(1);
  const int64_t C = x_in.size(2);
  TORCH_CHECK(B > 0 && L > 0 && C > 0 && h > 0 && (d == 64 || d == 128) && h_ff > 0 && n_blocks > 0,
              "esmc_stack_fwd: require B,L,C,H,H_ff,n_blocks > 0 and D in {64, 128}");
  TORCH_CHECK(n_blocks <= std::numeric_limits<int64_t>::max() / kEsmcWeightsPerBlock,
              "esmc_stack_fwd: n_blocks overflow");
  TORCH_CHECK(h <= std::numeric_limits<int64_t>::max() / (3 * d),
              "esmc_stack_fwd: H * D overflow");
  const int64_t hd = h * d;
  const int64_t hd3 = 3 * hd;
  TORCH_CHECK(static_cast<int64_t>(block_weights.size()) == n_blocks * kEsmcWeightsPerBlock,
              "esmc_stack_fwd: block_weights length must equal n_blocks * 17");
  TORCH_CHECK(attn_res_scales.empty() || static_cast<int64_t>(attn_res_scales.size()) == n_blocks,
              "esmc_stack_fwd: attn_res_scales must be empty or length n_blocks");
  TORCH_CHECK(ffn_res_scales.empty() || static_cast<int64_t>(ffn_res_scales.size()) == n_blocks,
              "esmc_stack_fwd: ffn_res_scales must be empty or length n_blocks");
  TORCH_CHECK(s_combine_weights.empty() || static_cast<int64_t>(s_combine_weights.size()) == n_blocks,
              "esmc_stack_fwd: s_combine_weights must be empty or length n_blocks");

  at::Tensor cos_buf = ensure_mps_contig(cos_buf_in);
  at::Tensor sin_buf = ensure_mps_contig(sin_buf_in);
  TORCH_CHECK(cos_buf.scalar_type() == c10::kFloat && sin_buf.scalar_type() == c10::kFloat &&
                  cos_buf.dim() == 2 && sin_buf.dim() == 2 &&
                  cos_buf.size(0) == L && cos_buf.size(1) == d / 2 &&
                  sin_buf.sizes() == cos_buf.sizes(),
              "esmc_stack_fwd: cos_buf and sin_buf must be float32 [L, D/2]");

  auto mask_or_sid = ensure_opt_mps_contig(mask_or_seqid_opt);
  AfmMetalSpanV1 mask_span{nullptr, 0u, 0u};
  if (has_key_mask) {
    TORCH_CHECK(mask_or_sid.has_value() && mask_or_sid->scalar_type() == c10::kByte &&
                    mask_or_sid->dim() == 2 && mask_or_sid->size(0) == B && mask_or_sid->size(1) == L,
                "esmc_stack_fwd: mask_or_seqid must be uint8 [B, L] when HAS_KEY_MASK is set");
    mask_span = span_from_tensor(*mask_or_sid, 1u);
  } else if (has_seq_id) {
    TORCH_CHECK(mask_or_sid.has_value() && mask_or_sid->scalar_type() == c10::kInt &&
                    mask_or_sid->dim() == 2 && mask_or_sid->size(0) == B && mask_or_sid->size(1) == L,
                "esmc_stack_fwd: mask_or_seqid must be int32 [B, L] when HAS_SEQ_ID is set");
    mask_span = span_from_tensor(*mask_or_sid, 4u);
  }

  auto fln_g = ensure_opt_mps_contig(final_ln_g_opt);
  auto fln_b = ensure_opt_mps_contig(final_ln_b_opt);
  if (has_final_ln) {
    TORCH_CHECK(fln_g.has_value() && fln_g->scalar_type() == c10::kFloat &&
                    fln_g->dim() == 1 && fln_g->size(0) == C,
                "esmc_stack_fwd: final_ln_g must be float32 [C] when HAS_FINAL_LN is set");
    if (fln_b.has_value()) {
      TORCH_CHECK(fln_b->scalar_type() == c10::kFloat && fln_b->dim() == 1 && fln_b->size(0) == C,
                  "esmc_stack_fwd: final_ln_b must be float32 [C]");
    }
  }

  auto cln_g = ensure_opt_mps_contig(combine_ln_g_opt);
  auto cln_b = ensure_opt_mps_contig(combine_ln_b_opt);
  TORCH_CHECK(std::isfinite(combine_ln_eps),
              "esmc_stack_fwd: combine_ln_eps must be finite");
  if (cln_b.has_value()) {
    TORCH_CHECK(cln_g.has_value(),
                "esmc_stack_fwd: combine_ln_b requires combine_ln_g");
    TORCH_CHECK(cln_b->scalar_type() == c10::kFloat &&
                    cln_b->dim() == 1 && cln_b->size(0) == C,
                "esmc_stack_fwd: combine_ln_b must be float32 [C]");
  }
  if (cln_g.has_value()) {
    TORCH_CHECK(cln_g->scalar_type() == c10::kFloat &&
                    cln_g->dim() == 1 && cln_g->size(0) == C,
                "esmc_stack_fwd: combine_ln_g must be float32 [C]");
  }
  const bool use_combine_ln_opt = cln_g.has_value() || combine_post_final_ln;

  at::Tensor x_out = ensure_mps_contig(x_in).clone();
  at::Tensor s_comb_out;
  if (has_s_combine) {
    s_comb_out = at::empty({B, L, C}, x_out.options().dtype(c10::kFloat));
  }

  const uint32_t B_u32 = checked_u32(B, "esmc_stack_fwd", "B");
  const uint32_t L_u32 = checked_u32(L, "esmc_stack_fwd", "L");
  const uint32_t C_u32 = checked_u32(C, "esmc_stack_fwd", "C");
  const uint32_t h_u32 = checked_u32(h, "esmc_stack_fwd", "h");
  const uint32_t d_u32 = checked_u32(d, "esmc_stack_fwd", "d");
  const uint32_t h_ff_u32 = checked_u32(h_ff, "esmc_stack_fwd", "h_ff");
  const uint32_t n_blocks_u32 = checked_u32(n_blocks, "esmc_stack_fwd", "n_blocks");
  const uint32_t norm_kind_u32 = checked_u32(norm_kind, "esmc_stack_fwd", "norm_kind");
  (void)checked_u32(hd3, "esmc_stack_fwd", "3 * h * d");

  std::vector<at::Tensor> pinned;
  pinned.reserve(static_cast<size_t>(n_blocks * kEsmcWeightsPerBlock));
  std::vector<AfmMetalEsmcBlockV1> blocks(static_cast<size_t>(n_blocks));
  const bool need_qk_norm = (norm_kind_u32 != AFM_METAL_ESMC_NORM_NONE);
  const int64_t qk_norm_dim = (norm_kind_u32 == AFM_METAL_ESMC_NORM_FULL_DIM_LN) ? hd : d;

  for (int64_t i = 0; i < n_blocks; ++i) {
    const int64_t off = i * kEsmcWeightsPerBlock;
    AfmMetalEsmcBlockV1& blk = blocks[static_cast<size_t>(i)];
    blk.attn_ln_g   = pin_list_span_1d(block_weights, off + 0, c10::kFloat, C, pinned, "esmc.attn_ln_g", true);
    blk.attn_ln_b   = pin_list_span_1d(block_weights, off + 1, c10::kFloat, C, pinned, "esmc.attn_ln_b", false);
    blk.w_qkv       = pin_list_span_2d(block_weights, off + 2, st, hd3, C, pinned, "esmc.w_qkv", true);
    blk.b_qkv       = pin_list_span_1d(block_weights, off + 3, st, hd3, pinned, "esmc.b_qkv", false);
    blk.q_norm_g    = pin_list_span_1d(block_weights, off + 4, c10::kFloat, qk_norm_dim, pinned, "esmc.q_norm_g", need_qk_norm);
    blk.q_norm_b    = pin_list_span_1d(block_weights, off + 5, c10::kFloat, qk_norm_dim, pinned, "esmc.q_norm_b", false);
    blk.k_norm_g    = pin_list_span_1d(block_weights, off + 6, c10::kFloat, qk_norm_dim, pinned, "esmc.k_norm_g", need_qk_norm);
    blk.k_norm_b    = pin_list_span_1d(block_weights, off + 7, c10::kFloat, qk_norm_dim, pinned, "esmc.k_norm_b", false);
    blk.w_o         = pin_list_span_2d(block_weights, off + 8, st, C, hd, pinned, "esmc.w_o", true);
    blk.b_o         = pin_list_span_1d(block_weights, off + 9, st, C, pinned, "esmc.b_o", false);
    blk.ffn_ln_g    = pin_list_span_1d(block_weights, off + 10, c10::kFloat, C, pinned, "esmc.ffn_ln_g", true);
    blk.ffn_ln_b    = pin_list_span_1d(block_weights, off + 11, c10::kFloat, C, pinned, "esmc.ffn_ln_b", false);
    blk.w_gate_or_1 = pin_list_span_2d(block_weights, off + 12, st, h_ff, C, pinned, "esmc.w_gate_or_1", true);
    blk.w_val       = pin_list_span_2d(block_weights, off + 13, st, h_ff, C, pinned, "esmc.w_val", !ffn_gelu);
    blk.b_1         = pin_list_span_1d(block_weights, off + 14, st, h_ff, pinned, "esmc.b_1", false);
    blk.w_down_or_2 = pin_list_span_2d(block_weights, off + 15, st, C, h_ff, pinned, "esmc.w_down_or_2", true);
    blk.b_down_or_2 = pin_list_span_1d(
        block_weights, off + 16, ffn_gelu ? st : c10::kFloat, C, pinned, "esmc.b_down_or_2", false);
    blk.attn_res_scale = attn_res_scales.empty() ? 1.0f : static_cast<float>(attn_res_scales.get(i));
    blk.ffn_res_scale = ffn_res_scales.empty() ? 1.0f : static_cast<float>(ffn_res_scales.get(i));
    blk.s_combine_weight = s_combine_weights.empty() ? 0.0f : static_cast<float>(s_combine_weights.get(i));
    blk.reserved = 0u;
  }

  const uint32_t dt = scalar_type_to_afm_dtype(st);
  const uint64_t eb = static_cast<uint64_t>(x_out.element_size());

  AfmMetalEsmcStackDescV1 desc{};
  desc.abi_version = AFM_METAL_ABI_VERSION;
  desc.struct_size = sizeof(desc);
  desc.B = B_u32;
  desc.L = L_u32;
  desc.C = C_u32;
  desc.H = h_u32;
  desc.D = d_u32;
  desc.H_ff = h_ff_u32;
  desc.n_blocks = n_blocks_u32;
  desc.dtype = dt;
  desc.norm_kind = norm_kind_u32;
  desc.flags = flags;
  desc.eps = static_cast<float>(eps);
  desc.scale = static_cast<float>(scale);
  desc.blocks = blocks.data();
  desc.x_inout = span_from_tensor(x_out, eb);
  desc.cos_buf = span_from_tensor(cos_buf, 4u);
  desc.sin_buf = span_from_tensor(sin_buf, 4u);
  desc.mask_or_seqid = mask_span;
  desc.final_ln_g = has_final_ln ? opt_span_from_tensor(fln_g, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.final_ln_b = has_final_ln ? opt_span_from_tensor(fln_b, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.s_combine_out = has_s_combine ? span_from_tensor(s_comb_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.s_combine_w0 = static_cast<float>(s_combine_w0);
  desc.reserved = 0u;

  AfmMetalEsmcCombineLnOptV1 comb_opt{};
  if (use_combine_ln_opt) {
    comb_opt.struct_size = sizeof(comb_opt);
    comb_opt.post_final_ln = combine_post_final_ln ? 1u : 0u;
    comb_opt.ln_eps = static_cast<float>(combine_ln_eps);
    comb_opt.reserved = 0u;
    comb_opt.ln_g = opt_span_from_tensor(cln_g, 4u);
    comb_opt.ln_b = opt_span_from_tensor(cln_b, 4u);
  }

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_esmc_workspace_bytes_v1(&desc);
  at::Tensor ws = alloc_mps_scratch(ws_bytes, x_out, "esmc_stack_fwd", desc.workspace);

  run_batch_on_current_mps_encoder([&](void* enc) {
    return use_combine_ln_opt
        ? afm_metal_esmc_stack_combine_ln_v1(enc, &desc, &comb_opt)
        : afm_metal_esmc_stack_v1(enc, &desc);
  });
  return std::make_tuple(
      x_out,
      has_s_combine ? std::optional<at::Tensor>(s_comb_out) : std::nullopt);
}

// ---------------------------------------------------------------------------
// Wave 3A: MSA Module & Template Pair Stack Ops
// ---------------------------------------------------------------------------

constexpr int64_t kMsaWeightsPerBlock = 69;
constexpr int64_t kTmplWeightsPerBlock = 45;
constexpr int64_t kDiffWeightsPerBlock = 30;

at::Tensor op_opm_fwd(
    const at::Tensor& m_in,
    const std::optional<at::Tensor>& ln_g_opt,
    const std::optional<at::Tensor>& ln_b_opt,
    const at::Tensor& w_a_in,
    const std::optional<at::Tensor>& b_a_opt,
    const at::Tensor& w_b_in,
    const std::optional<at::Tensor>& b_b_opt,
    const at::Tensor& w_out_in,
    const std::optional<at::Tensor>& b_out_opt,
    const std::optional<at::Tensor>& msa_mask_opt,
    const std::optional<at::Tensor>& z_in_opt,
    double eps,
    double opm_eps,
    int64_t flags_in,
    int64_t chunk_s) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_OPM_FLAG_VALID_MASK}) == 0u,
              "opm_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  TORCH_CHECK((flags & AFM_METAL_OPM_FLAG_HAS_PAIR_MASK) == 0u,
              "opm_fwd: HAS_PAIR_MASK is not exposed in this bridge signature");

  at::Tensor m = ensure_mps_contig(m_in);
  at::Tensor w_a = ensure_mps_contig(w_a_in);
  at::Tensor w_b = ensure_mps_contig(w_b_in);
  at::Tensor w_out = ensure_mps_contig(w_out_in);
  auto ln_g = ensure_opt_mps_contig(ln_g_opt);
  auto ln_b = ensure_opt_mps_contig(ln_b_opt);
  auto b_a = ensure_opt_mps_contig(b_a_opt);
  auto b_b = ensure_opt_mps_contig(b_b_opt);
  auto b_out = ensure_opt_mps_contig(b_out_opt);
  auto msa_mask = ensure_opt_mps_contig(msa_mask_opt);
  auto z_in = ensure_opt_mps_contig(z_in_opt);

  TORCH_CHECK(m.dim() == 4, "opm_fwd: m must have shape [B, S, L, C_m]");
  const c10::ScalarType st = m.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "opm_fwd: unsupported dtype ", st);
  const int64_t B = m.size(0);
  const int64_t S = m.size(1);
  const int64_t L = m.size(2);
  const int64_t C_m = m.size(3);
  TORCH_CHECK(B > 0 && S > 0 && L > 0 && C_m > 0, "opm_fwd: B, S, L, C_m must be > 0");
  TORCH_CHECK(w_a.dim() == 2 && w_a.size(1) == C_m && w_a.scalar_type() == st,
              "opm_fwd: w_a must be [C_o, C_m] matching m dtype");
  const int64_t C_o = w_a.size(0);
  TORCH_CHECK(C_o > 0 && w_b.dim() == 2 && w_b.size(0) == C_o && w_b.size(1) == C_m &&
                  w_b.scalar_type() == st,
              "opm_fwd: w_b must be [C_o, C_m] matching m dtype");
  TORCH_CHECK(w_out.dim() == 2 && w_out.size(1) == C_o * C_o && w_out.scalar_type() == st,
              "opm_fwd: w_out must be [C_z, C_o * C_o] matching m dtype");
  const int64_t C_z = w_out.size(0);
  TORCH_CHECK(C_z > 0, "opm_fwd: C_z must be > 0");

  if (ln_b.has_value() && !ln_g.has_value()) {
    TORCH_CHECK(false, "opm_fwd: ln_b requires ln_g");
  }
  if (ln_g.has_value()) {
    TORCH_CHECK(ln_g->scalar_type() == c10::kFloat && ln_g->dim() == 1 && ln_g->size(0) == C_m,
                "opm_fwd: ln_g must be float32 [C_m]");
    flags |= AFM_METAL_OPM_FLAG_HAS_LN;
  } else {
    flags &= ~(AFM_METAL_OPM_FLAG_HAS_LN | AFM_METAL_OPM_FLAG_HAS_LN_BIAS);
  }
  if (ln_b.has_value()) {
    TORCH_CHECK(ln_b->scalar_type() == c10::kFloat && ln_b->dim() == 1 && ln_b->size(0) == C_m,
                "opm_fwd: ln_b must be float32 [C_m]");
    flags |= AFM_METAL_OPM_FLAG_HAS_LN_BIAS;
  } else {
    flags &= ~AFM_METAL_OPM_FLAG_HAS_LN_BIAS;
  }
  if (b_a.has_value()) {
    TORCH_CHECK(b_a->scalar_type() == st && b_a->dim() == 1 && b_a->size(0) == C_o,
                "opm_fwd: b_a must be [C_o] matching m dtype");
    flags |= AFM_METAL_OPM_FLAG_HAS_BA;
  } else {
    flags &= ~AFM_METAL_OPM_FLAG_HAS_BA;
  }
  if (b_b.has_value()) {
    TORCH_CHECK(b_b->scalar_type() == st && b_b->dim() == 1 && b_b->size(0) == C_o,
                "opm_fwd: b_b must be [C_o] matching m dtype");
    flags |= AFM_METAL_OPM_FLAG_HAS_BB;
  } else {
    flags &= ~AFM_METAL_OPM_FLAG_HAS_BB;
  }
  if (b_out.has_value()) {
    TORCH_CHECK(b_out->scalar_type() == st && b_out->dim() == 1 && b_out->size(0) == C_z,
                "opm_fwd: b_out must be [C_z] matching m dtype");
    flags |= AFM_METAL_OPM_FLAG_HAS_BOUT;
  } else {
    flags &= ~AFM_METAL_OPM_FLAG_HAS_BOUT;
  }
  if (msa_mask.has_value()) {
    TORCH_CHECK(msa_mask->scalar_type() == c10::kFloat && msa_mask->dim() == 3 &&
                    msa_mask->size(0) == B && msa_mask->size(1) == S && msa_mask->size(2) == L,
                "opm_fwd: msa_mask must be float32 [B, S, L]");
    flags |= AFM_METAL_OPM_FLAG_HAS_MSA_MASK;
  } else {
    flags &= ~AFM_METAL_OPM_FLAG_HAS_MSA_MASK;
  }

  at::Tensor z_out;
  if (z_in.has_value()) {
    TORCH_CHECK(z_in->scalar_type() == st && z_in->dim() == 4 &&
                    z_in->size(0) == B && z_in->size(1) == L &&
                    z_in->size(2) == L && z_in->size(3) == C_z,
                "opm_fwd: z_in must be [B, L, L, C_z] matching m dtype");
    z_out = z_in->clone();
    flags |= AFM_METAL_OPM_FLAG_ADD_RESIDUAL;
  } else {
    TORCH_CHECK((flags & AFM_METAL_OPM_FLAG_ADD_RESIDUAL) == 0u,
                "opm_fwd: ADD_RESIDUAL requires z_in");
    z_out = at::empty({B, L, L, C_z}, m.options());
  }

  const uint64_t eb = static_cast<uint64_t>(m.element_size());
  AfmMetalOpmDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "opm_fwd", "B");
  desc.S = checked_u32(S, "opm_fwd", "S");
  desc.L = checked_u32(L, "opm_fwd", "L");
  desc.C_m = checked_u32(C_m, "opm_fwd", "C_m");
  desc.C_o = checked_u32(C_o, "opm_fwd", "C_o");
  desc.C_z = checked_u32(C_z, "opm_fwd", "C_z");
  desc.chunk_s = checked_u32(chunk_s, "opm_fwd", "chunk_s");
  desc.eps = static_cast<float>(eps);
  desc.opm_eps = static_cast<float>(opm_eps);
  desc.m = span_from_tensor(m, eb);
  desc.msa_mask = opt_span_from_tensor(msa_mask, 4u);
  desc.ln_g = opt_span_from_tensor(ln_g, 4u);
  desc.ln_b = opt_span_from_tensor(ln_b, 4u);
  desc.w_a = span_from_tensor(w_a, eb);
  desc.b_a = opt_span_from_tensor(b_a, eb);
  desc.w_b = span_from_tensor(w_b, eb);
  desc.b_b = opt_span_from_tensor(b_b, eb);
  desc.w_out = span_from_tensor(w_out, eb);
  desc.b_out = opt_span_from_tensor(b_out, eb);
  desc.z_out = span_from_tensor(z_out, eb);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_opm_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "opm_fwd: unsupported shape or overflow in scratch planner");
  at::Tensor ws = alloc_mps_scratch(ws_bytes, m, "opm_fwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_opm_v1(dev, enc, &desc); },
      &afm_metal_msa_last_error_v1);
  return z_out;
}

at::Tensor op_msa_pwa_fwd(
    const at::Tensor& m_in,
    const at::Tensor& z_in,
    const std::optional<at::Tensor>& m_ln_g_opt,
    const std::optional<at::Tensor>& m_ln_b_opt,
    const std::optional<at::Tensor>& z_ln_g_opt,
    const std::optional<at::Tensor>& z_ln_b_opt,
    const at::Tensor& w_v_in,
    const at::Tensor& w_g_in,
    const at::Tensor& w_b_in,
    const at::Tensor& w_o_in,
    const std::optional<at::Tensor>& b_o_opt,
    const std::optional<at::Tensor>& pair_mask_opt,
    const std::optional<at::Tensor>& seq_mask_opt,
    double eps,
    int64_t flags_in,
    int64_t chunk_s,
    int64_t n_heads,
    int64_t head_dim) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_PWA_FLAG_VALID_MASK}) == 0u,
              "msa_pwa_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);

  at::Tensor m = ensure_mps_contig(m_in);
  at::Tensor z = ensure_mps_contig(z_in);
  auto m_ln_g = ensure_opt_mps_contig(m_ln_g_opt);
  auto m_ln_b = ensure_opt_mps_contig(m_ln_b_opt);
  auto z_ln_g = ensure_opt_mps_contig(z_ln_g_opt);
  auto z_ln_b = ensure_opt_mps_contig(z_ln_b_opt);
  at::Tensor w_v = ensure_mps_contig(w_v_in);
  at::Tensor w_g = ensure_mps_contig(w_g_in);
  at::Tensor w_b = ensure_mps_contig(w_b_in);
  at::Tensor w_o = ensure_mps_contig(w_o_in);
  auto b_o = ensure_opt_mps_contig(b_o_opt);
  auto pair_mask = ensure_opt_mps_contig(pair_mask_opt);
  auto seq_mask = ensure_opt_mps_contig(seq_mask_opt);

  TORCH_CHECK(m.dim() == 4, "msa_pwa_fwd: m must have shape [B, S, L, C_m]");
  const c10::ScalarType st = m.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "msa_pwa_fwd: unsupported dtype ", st);
  const int64_t B = m.size(0);
  const int64_t S = m.size(1);
  const int64_t L = m.size(2);
  const int64_t C_m = m.size(3);
  TORCH_CHECK(z.dim() == 4 && z.size(0) == B && z.size(1) == L && z.size(2) == L &&
                  z.scalar_type() == st,
              "msa_pwa_fwd: z must be [B, L, L, C_z] matching m dtype");
  const int64_t C_z = z.size(3);
  TORCH_CHECK(n_heads > 0 && head_dim > 0, "msa_pwa_fwd: n_heads and head_dim must be > 0");
  const int64_t hd = n_heads * head_dim;
  TORCH_CHECK(w_b.dim() == 2 && w_b.size(0) == n_heads && w_b.size(1) == C_z && w_b.scalar_type() == st,
              "msa_pwa_fwd: w_b must be [H, C_z] matching m dtype");
  TORCH_CHECK(w_v.dim() == 2 && w_v.size(0) == hd && w_v.size(1) == C_m && w_v.scalar_type() == st,
              "msa_pwa_fwd: w_v must be [H*D, C_m] matching m dtype");
  TORCH_CHECK(w_g.dim() == 2 && w_g.size(0) == hd && w_g.size(1) == C_m && w_g.scalar_type() == st,
              "msa_pwa_fwd: w_g must be [H*D, C_m] matching m dtype");
  TORCH_CHECK(w_o.dim() == 2 && w_o.size(0) == C_m && w_o.size(1) == hd && w_o.scalar_type() == st,
              "msa_pwa_fwd: w_o must be [C_m, H*D] matching m dtype");

  if (m_ln_b.has_value() && !m_ln_g.has_value()) TORCH_CHECK(false, "msa_pwa_fwd: m_ln_b requires m_ln_g");
  if (z_ln_b.has_value() && !z_ln_g.has_value()) TORCH_CHECK(false, "msa_pwa_fwd: z_ln_b requires z_ln_g");
  if (m_ln_g.has_value()) {
    TORCH_CHECK(m_ln_g->scalar_type() == c10::kFloat && m_ln_g->dim() == 1 && m_ln_g->size(0) == C_m,
                "msa_pwa_fwd: m_ln_g must be float32 [C_m]");
    flags |= AFM_METAL_PWA_FLAG_HAS_M_LN;
  } else {
    flags &= ~(AFM_METAL_PWA_FLAG_HAS_M_LN | AFM_METAL_PWA_FLAG_HAS_M_LN_BIAS);
  }
  if (m_ln_b.has_value()) {
    TORCH_CHECK(m_ln_b->scalar_type() == c10::kFloat && m_ln_b->dim() == 1 && m_ln_b->size(0) == C_m,
                "msa_pwa_fwd: m_ln_b must be float32 [C_m]");
    flags |= AFM_METAL_PWA_FLAG_HAS_M_LN_BIAS;
  } else {
    flags &= ~AFM_METAL_PWA_FLAG_HAS_M_LN_BIAS;
  }
  if (z_ln_g.has_value()) {
    TORCH_CHECK(z_ln_g->scalar_type() == c10::kFloat && z_ln_g->dim() == 1 && z_ln_g->size(0) == C_z,
                "msa_pwa_fwd: z_ln_g must be float32 [C_z]");
    flags |= AFM_METAL_PWA_FLAG_HAS_Z_LN;
  } else {
    flags &= ~(AFM_METAL_PWA_FLAG_HAS_Z_LN | AFM_METAL_PWA_FLAG_HAS_Z_LN_BIAS);
  }
  if (z_ln_b.has_value()) {
    TORCH_CHECK(z_ln_b->scalar_type() == c10::kFloat && z_ln_b->dim() == 1 && z_ln_b->size(0) == C_z,
                "msa_pwa_fwd: z_ln_b must be float32 [C_z]");
    flags |= AFM_METAL_PWA_FLAG_HAS_Z_LN_BIAS;
  } else {
    flags &= ~AFM_METAL_PWA_FLAG_HAS_Z_LN_BIAS;
  }
  if (b_o.has_value()) {
    TORCH_CHECK(b_o->scalar_type() == st && b_o->dim() == 1 && b_o->size(0) == C_m,
                "msa_pwa_fwd: b_o must be [C_m] matching m dtype");
    flags |= AFM_METAL_PWA_FLAG_HAS_BO;
  } else {
    flags &= ~AFM_METAL_PWA_FLAG_HAS_BO;
  }
  if (pair_mask.has_value()) {
    TORCH_CHECK(pair_mask->scalar_type() == c10::kFloat && pair_mask->dim() == 3 &&
                    pair_mask->size(0) == B && pair_mask->size(1) == L && pair_mask->size(2) == L,
                "msa_pwa_fwd: pair_mask must be float32 [B, L, L]");
    flags |= AFM_METAL_PWA_FLAG_HAS_PAIR_MASK;
  } else {
    flags &= ~AFM_METAL_PWA_FLAG_HAS_PAIR_MASK;
  }
  if (seq_mask.has_value()) {
    TORCH_CHECK(seq_mask->scalar_type() == c10::kFloat && seq_mask->dim() == 2 &&
                    seq_mask->size(0) == B && seq_mask->size(1) == L,
                "msa_pwa_fwd: seq_mask must be float32 [B, L]");
    flags |= AFM_METAL_PWA_FLAG_HAS_SEQ_MASK;
  } else {
    flags &= ~AFM_METAL_PWA_FLAG_HAS_SEQ_MASK;
  }

  at::Tensor m_out = ((flags & AFM_METAL_PWA_FLAG_ADD_RESIDUAL) != 0u)
      ? m.clone()
      : at::empty(m.sizes(), m.options());
  const uint64_t eb = static_cast<uint64_t>(m.element_size());

  AfmMetalMsaPwaDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "msa_pwa_fwd", "B");
  desc.S = checked_u32(S, "msa_pwa_fwd", "S");
  desc.L = checked_u32(L, "msa_pwa_fwd", "L");
  desc.C_m = checked_u32(C_m, "msa_pwa_fwd", "C_m");
  desc.C_z = checked_u32(C_z, "msa_pwa_fwd", "C_z");
  desc.H = checked_u32(n_heads, "msa_pwa_fwd", "n_heads");
  desc.D = checked_u32(head_dim, "msa_pwa_fwd", "head_dim");
  desc.chunk_s = checked_u32(chunk_s, "msa_pwa_fwd", "chunk_s");
  desc.eps = static_cast<float>(eps);
  desc.m = span_from_tensor(m, eb);
  desc.z = span_from_tensor(z, eb);
  desc.seq_mask = opt_span_from_tensor(seq_mask, 4u);
  desc.pair_mask = opt_span_from_tensor(pair_mask, 4u);
  desc.z_ln_g = opt_span_from_tensor(z_ln_g, 4u);
  desc.z_ln_b = opt_span_from_tensor(z_ln_b, 4u);
  desc.w_b = span_from_tensor(w_b, eb);
  desc.m_ln_g = opt_span_from_tensor(m_ln_g, 4u);
  desc.m_ln_b = opt_span_from_tensor(m_ln_b, 4u);
  desc.w_v = span_from_tensor(w_v, eb);
  desc.w_g = span_from_tensor(w_g, eb);
  desc.w_o = span_from_tensor(w_o, eb);
  desc.b_o = opt_span_from_tensor(b_o, eb);
  desc.m_out = span_from_tensor(m_out, eb);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_msa_pwa_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "msa_pwa_fwd: unsupported shape or overflow in scratch planner");
  at::Tensor ws = alloc_mps_scratch(ws_bytes, m, "msa_pwa_fwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_msa_pwa_v1(dev, enc, &desc); },
      &afm_metal_msa_last_error_v1);
  return m_out;
}

std::tuple<at::Tensor, at::Tensor> op_msa_attn_fwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& mask_opt,
    const std::optional<at::Tensor>& gate_opt,
    bool is_col,
    double scale,
    bool write_lse) {
  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  auto pb = ensure_opt_mps_contig(pair_bias_opt);
  auto msk = ensure_opt_mps_contig(mask_opt);
  auto gate = ensure_opt_mps_contig(gate_opt);

  TORCH_CHECK(q.dim() == 5, "msa_attn_fwd: q/k/v must have shape [B, S, L, H, D]");
  const c10::ScalarType st = q.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "msa_attn_fwd: unsupported dtype ", st);
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                  k.scalar_type() == st && v.scalar_type() == st,
              "msa_attn_fwd: k and v must match q shape and dtype");
  const int64_t B = q.size(0);
  const int64_t S = q.size(1);
  const int64_t L = q.size(2);
  const int64_t H = q.size(3);
  const int64_t D = q.size(4);
  TORCH_CHECK(B > 0 && S > 0 && L > 0 && H >= 1 && H <= 32 && D >= 1 && D <= 128,
              "msa_attn_fwd: require B,S,L>0, 1<=H<=32, 1<=D<=128");

  uint32_t flags = 0u;
  if (is_col) flags |= AFM_METAL_MSA_ATTN_FLAG_COL;
  if (pb.has_value()) {
    TORCH_CHECK(!is_col, "msa_attn_fwd: column attention does not accept pair_bias");
    TORCH_CHECK(pb->scalar_type() == st && pb->dim() == 4 && pb->size(0) == B,
                "msa_attn_fwd: pair_bias must be 4D [B,L,L,H] or [B,H,L,L] matching q dtype");
    if (pb->size(1) == L && pb->size(2) == L && pb->size(3) == H) {
      flags |= AFM_METAL_MSA_ATTN_FLAG_HAS_BIAS;
    } else if (pb->size(1) == H && pb->size(2) == L && pb->size(3) == L) {
      flags |= AFM_METAL_MSA_ATTN_FLAG_HAS_BIAS | AFM_METAL_MSA_ATTN_FLAG_BIAS_BHLH;
    } else {
      TORCH_CHECK(false, "msa_attn_fwd: unexpected pair_bias shape ", pb->sizes());
    }
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == S && msk->size(2) == L,
                "msa_attn_fwd: mask must be float32 [B, S, L]");
    flags |= AFM_METAL_MSA_ATTN_FLAG_HAS_MASK;
  }
  if (gate.has_value()) {
    TORCH_CHECK(gate->scalar_type() == st && gate->sizes() == q.sizes(),
                "msa_attn_fwd: gate must match q shape and dtype");
    flags |= AFM_METAL_MSA_ATTN_FLAG_HAS_GATE;
  }
  if (write_lse) flags |= AFM_METAL_MSA_ATTN_FLAG_WRITE_LSE;

  at::Tensor out = at::empty(q.sizes(), q.options());
  at::Tensor lse = write_lse
      ? at::empty({B, S, L, H}, q.options().dtype(c10::kFloat))
      : at::empty({0}, q.options().dtype(c10::kFloat));
  const uint64_t eb = static_cast<uint64_t>(q.element_size());

  AfmMetalMsaAttnDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "msa_attn_fwd", "B");
  desc.S = checked_u32(S, "msa_attn_fwd", "S");
  desc.L = checked_u32(L, "msa_attn_fwd", "L");
  desc.H = checked_u32(H, "msa_attn_fwd", "H");
  desc.D = checked_u32(D, "msa_attn_fwd", "D");
  desc.scale = static_cast<float>(scale);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.pair_bias = opt_span_from_tensor(pb, eb);
  desc.msa_mask = opt_span_from_tensor(msk, 4u);
  desc.gate = opt_span_from_tensor(gate, eb);
  desc.out = span_from_tensor(out, eb);
  desc.lse = write_lse ? span_from_tensor(lse, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_msa_attn_v1(dev, enc, &desc); },
      &afm_metal_msa_last_error_v1);
  return std::make_tuple(out, lse);
}

std::tuple<at::Tensor, at::Tensor> op_msa_stack_fwd(
    const at::Tensor& m_in,
    const at::Tensor& z_in,
    const std::optional<at::Tensor>& msa_mask_opt,
    const std::optional<at::Tensor>& pair_mask_opt,
    const std::optional<at::Tensor>& seq_mask_opt,
    const c10::List<std::optional<at::Tensor>>& flat_weights,
    int64_t n_blocks,
    int64_t c_o,
    int64_t h_pwa,
    int64_t d_pwa,
    int64_t h_m_ff,
    int64_t c_m_tm,
    int64_t h_ta,
    int64_t d_ta,
    int64_t h_z_ff,
    int64_t flags_in,
    double eps,
    double opm_eps,
    int64_t chunk_s) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_MSA_STACK_FLAG_VALID_MASK}) == 0u,
              "msa_stack_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  const bool skip_last_msa = (flags & AFM_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA) != 0u;
  const bool pair_is_relu = (flags & AFM_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU) != 0u;
  const bool msa_is_relu = (flags & AFM_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU) != 0u;

  TORCH_CHECK(m_in.dim() == 4 && z_in.dim() == 4 && z_in.size(1) == z_in.size(2),
              "msa_stack_fwd: m must be [B,S,L,C_m] and z must be [B,L,L,C_z]");
  const c10::ScalarType st = m_in.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "msa_stack_fwd: unsupported dtype ", st);
  TORCH_CHECK(z_in.scalar_type() == st && z_in.size(0) == m_in.size(0) &&
                  z_in.size(1) == m_in.size(2),
              "msa_stack_fwd: z dtype/B/L must match m");
  const int64_t B = m_in.size(0);
  const int64_t S = m_in.size(1);
  const int64_t L = m_in.size(2);
  const int64_t C_m = m_in.size(3);
  const int64_t C_z = z_in.size(3);
  TORCH_CHECK(B > 0 && S > 0 && L > 0 && C_m > 0 && C_z > 0 && c_o > 0 &&
                  h_pwa > 0 && d_pwa > 0 && h_m_ff > 0 && c_m_tm > 0 && h_z_ff > 0 && n_blocks > 0,
              "msa_stack_fwd: invalid dimensions");
  TORCH_CHECK((h_ta == 0 && d_ta == 0) || (h_ta >= 1 && h_ta <= 32 && d_ta >= 1 && d_ta <= 64),
              "msa_stack_fwd: require (h_ta,d_ta)==(0,0) or 1<=h_ta<=32, 1<=d_ta<=64");
  TORCH_CHECK(n_blocks <= std::numeric_limits<int64_t>::max() / kMsaWeightsPerBlock &&
                  static_cast<int64_t>(flat_weights.size()) == n_blocks * kMsaWeightsPerBlock,
              "msa_stack_fwd: flat_weights length must equal n_blocks * 69");

  at::Tensor m_out = ensure_mps_contig(m_in).clone();
  at::Tensor z_out = ensure_mps_contig(z_in).clone();
  auto mm = ensure_opt_mps_contig(msa_mask_opt);
  auto pm = ensure_opt_mps_contig(pair_mask_opt);
  auto sm = ensure_opt_mps_contig(seq_mask_opt);

  if (mm.has_value()) {
    TORCH_CHECK(mm->scalar_type() == c10::kFloat && mm->dim() == 3 &&
                    mm->size(0) == B && mm->size(1) == S && mm->size(2) == L,
                "msa_stack_fwd: msa_mask must be float32 [B, S, L]");
    flags |= AFM_METAL_MSA_STACK_FLAG_HAS_MSA_MASK;
  } else {
    flags &= ~AFM_METAL_MSA_STACK_FLAG_HAS_MSA_MASK;
  }
  if (pm.has_value()) {
    TORCH_CHECK(pm->scalar_type() == c10::kFloat && pm->dim() == 3 &&
                    pm->size(0) == B && pm->size(1) == L && pm->size(2) == L,
                "msa_stack_fwd: pair_mask must be float32 [B, L, L]");
    flags |= AFM_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK;
  } else {
    flags &= ~AFM_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK;
  }
  if (sm.has_value()) {
    TORCH_CHECK(sm->scalar_type() == c10::kFloat && sm->dim() == 2 &&
                    sm->size(0) == B && sm->size(1) == L,
                "msa_stack_fwd: seq_mask must be float32 [B, L]");
    flags |= AFM_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK;
  } else {
    flags &= ~AFM_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK;
  }

  const bool has_ta = (h_ta > 0 && d_ta > 0);
  const int64_t hd_pwa = h_pwa * d_pwa;
  const int64_t hd_ta = h_ta * d_ta;

  std::vector<at::Tensor> pinned;
  pinned.reserve(static_cast<size_t>(n_blocks * kMsaWeightsPerBlock));
  std::vector<AfmMetalMsaBlockV1> blocks(static_cast<size_t>(n_blocks));

  for (int64_t i = 0; i < n_blocks; ++i) {
    const int64_t base = i * kMsaWeightsPerBlock;
    AfmMetalMsaBlockV1& blk = blocks[static_cast<size_t>(i)];

    blk.opm.ln_g  = pin_list_span_1d(flat_weights, base + 0, c10::kFloat, C_m, pinned, "opm.ln_g", false);
    blk.opm.ln_b  = pin_list_span_1d(flat_weights, base + 1, c10::kFloat, C_m, pinned, "opm.ln_b", false);
    blk.opm.w_a   = pin_list_span_2d(flat_weights, base + 2, st, c_o, C_m, pinned, "opm.w_a", true);
    blk.opm.b_a   = pin_list_span_1d(flat_weights, base + 3, st, c_o, pinned, "opm.b_a", false);
    blk.opm.w_b   = pin_list_span_2d(flat_weights, base + 4, st, c_o, C_m, pinned, "opm.w_b", true);
    blk.opm.b_b   = pin_list_span_1d(flat_weights, base + 5, st, c_o, pinned, "opm.b_b", false);
    blk.opm.w_out = pin_list_span_2d(flat_weights, base + 6, st, C_z, c_o * c_o, pinned, "opm.w_out", true);
    blk.opm.b_out = pin_list_span_1d(flat_weights, base + 7, st, C_z, pinned, "opm.b_out", false);

    const bool skip_msa = skip_last_msa && (i + 1 == n_blocks);
    if (!skip_msa) {
      blk.pwa.z_ln_g = pin_list_span_1d(flat_weights, base + 8, c10::kFloat, C_z, pinned, "pwa.z_ln_g", false);
      blk.pwa.z_ln_b = pin_list_span_1d(flat_weights, base + 9, c10::kFloat, C_z, pinned, "pwa.z_ln_b", false);
      blk.pwa.w_b    = pin_list_span_2d(flat_weights, base + 10, st, h_pwa, C_z, pinned, "pwa.w_b", true);
      blk.pwa.m_ln_g = pin_list_span_1d(flat_weights, base + 11, c10::kFloat, C_m, pinned, "pwa.m_ln_g", false);
      blk.pwa.m_ln_b = pin_list_span_1d(flat_weights, base + 12, c10::kFloat, C_m, pinned, "pwa.m_ln_b", false);
      blk.pwa.w_v    = pin_list_span_2d(flat_weights, base + 13, st, hd_pwa, C_m, pinned, "pwa.w_v", true);
      blk.pwa.w_g    = pin_list_span_2d(flat_weights, base + 14, st, hd_pwa, C_m, pinned, "pwa.w_g", true);
      blk.pwa.w_o    = pin_list_span_2d(flat_weights, base + 15, st, C_m, hd_pwa, pinned, "pwa.w_o", true);
      blk.pwa.b_o    = pin_list_span_1d(flat_weights, base + 16, st, C_m, pinned, "pwa.b_o", false);

      blk.msa_trans.ln_g        = pin_list_span_1d(flat_weights, base + 17, c10::kFloat, C_m, pinned, "mt.ln_g", true);
      blk.msa_trans.ln_b        = pin_list_span_1d(flat_weights, base + 18, c10::kFloat, C_m, pinned, "mt.ln_b", false);
      blk.msa_trans.w_gate_or_1 = pin_list_span_2d(flat_weights, base + 19, st, h_m_ff, C_m, pinned, "mt.w_gate_or_1", true);
      blk.msa_trans.w_val       = msa_is_relu
          ? AfmMetalSpanV1{nullptr, 0u, 0u}
          : pin_list_span_2d(flat_weights, base + 20, st, h_m_ff, C_m, pinned, "mt.w_val", true);
      blk.msa_trans.b_1         = pin_list_span_1d(flat_weights, base + 21, st, h_m_ff, pinned, "mt.b_1", false);
      blk.msa_trans.w_down_or_2 = pin_list_span_2d(flat_weights, base + 22, st, C_m, h_m_ff, pinned, "mt.w_down_or_2", true);
      blk.msa_trans.b_down_or_2 = pin_list_span_1d(
          flat_weights, base + 23, msa_is_relu ? st : c10::kFloat, C_m, pinned, "mt.b_down_or_2", false);
    }

    auto pack_tm = [&](AfmMetalTriMulWeightsV1& tm, int64_t off) {
      tm.ln_in_g  = pin_list_span_1d(flat_weights, off + 0, c10::kFloat, C_z, pinned, "tm.ln_in_g", true);
      tm.ln_in_b  = pin_list_span_1d(flat_weights, off + 1, c10::kFloat, C_z, pinned, "tm.ln_in_b", false);
      tm.w_a      = pin_list_span_2d(flat_weights, off + 2, st, c_m_tm, C_z, pinned, "tm.w_a", true);
      tm.w_ga     = pin_list_span_2d(flat_weights, off + 3, st, c_m_tm, C_z, pinned, "tm.w_ga", true);
      tm.w_b      = pin_list_span_2d(flat_weights, off + 4, st, c_m_tm, C_z, pinned, "tm.w_b", true);
      tm.w_gb     = pin_list_span_2d(flat_weights, off + 5, st, c_m_tm, C_z, pinned, "tm.w_gb", true);
      tm.ln_out_g = pin_list_span_1d(flat_weights, off + 6, c10::kFloat, c_m_tm, pinned, "tm.ln_out_g", true);
      tm.ln_out_b = pin_list_span_1d(flat_weights, off + 7, c10::kFloat, c_m_tm, pinned, "tm.ln_out_b", false);
      tm.w_out    = pin_list_span_2d(flat_weights, off + 8, st, C_z, c_m_tm, pinned, "tm.w_out", true);
      tm.w_g      = pin_list_span_2d(flat_weights, off + 9, st, C_z, C_z, pinned, "tm.w_g", true);
    };
    pack_tm(blk.tm_out, base + 24);
    pack_tm(blk.tm_in, base + 34);

    if (has_ta) {
      auto pack_ta = [&](AfmMetalTriAttnWeightsV1& ta, int64_t off) {
        ta.ln_g = pin_list_span_1d(flat_weights, off + 0, c10::kFloat, C_z, pinned, "ta.ln_g", true);
        ta.ln_b = pin_list_span_1d(flat_weights, off + 1, c10::kFloat, C_z, pinned, "ta.ln_b", false);
        ta.w_q  = pin_list_span_2d(flat_weights, off + 2, st, hd_ta, C_z, pinned, "ta.w_q", true);
        ta.w_k  = pin_list_span_2d(flat_weights, off + 3, st, hd_ta, C_z, pinned, "ta.w_k", true);
        ta.w_v  = pin_list_span_2d(flat_weights, off + 4, st, hd_ta, C_z, pinned, "ta.w_v", true);
        ta.w_g  = pin_list_span_2d(flat_weights, off + 5, st, hd_ta, C_z, pinned, "ta.w_g", true);
        ta.w_b  = pin_list_span_2d(flat_weights, off + 6, st, h_ta, C_z, pinned, "ta.w_b", true);
        ta.w_o  = pin_list_span_2d(flat_weights, off + 7, st, C_z, hd_ta, pinned, "ta.w_o", true);
        ta.b_o  = pin_list_span_1d(flat_weights, off + 8, st, C_z, pinned, "ta.b_o", false);
      };
      pack_ta(blk.ta_start, base + 44);
      pack_ta(blk.ta_end, base + 53);
    }

    blk.pair_trans.ln_g        = pin_list_span_1d(flat_weights, base + 62, c10::kFloat, C_z, pinned, "pt.ln_g", true);
    blk.pair_trans.ln_b        = pin_list_span_1d(flat_weights, base + 63, c10::kFloat, C_z, pinned, "pt.ln_b", false);
    blk.pair_trans.w_gate_or_1 = pin_list_span_2d(flat_weights, base + 64, st, h_z_ff, C_z, pinned, "pt.w_gate_or_1", true);
    blk.pair_trans.w_val       = pair_is_relu
        ? AfmMetalSpanV1{nullptr, 0u, 0u}
        : pin_list_span_2d(flat_weights, base + 65, st, h_z_ff, C_z, pinned, "pt.w_val", true);
    blk.pair_trans.b_1         = pin_list_span_1d(flat_weights, base + 66, st, h_z_ff, pinned, "pt.b_1", false);
    blk.pair_trans.w_down_or_2 = pin_list_span_2d(flat_weights, base + 67, st, C_z, h_z_ff, pinned, "pt.w_down_or_2", true);
    blk.pair_trans.b_down_or_2 = pin_list_span_1d(
        flat_weights, base + 68, pair_is_relu ? st : c10::kFloat, C_z, pinned, "pt.b_down_or_2", false);
  }

  const uint64_t eb = static_cast<uint64_t>(m_out.element_size());
  AfmMetalMsaStackDescV1 desc{};
  desc.abi_version = AFM_METAL_ABI_VERSION;
  desc.struct_size = sizeof(desc);
  desc.B = checked_u32(B, "msa_stack_fwd", "B");
  desc.S = checked_u32(S, "msa_stack_fwd", "S");
  desc.L = checked_u32(L, "msa_stack_fwd", "L");
  desc.C_m = checked_u32(C_m, "msa_stack_fwd", "C_m");
  desc.C_z = checked_u32(C_z, "msa_stack_fwd", "C_z");
  desc.C_o = checked_u32(c_o, "msa_stack_fwd", "c_o");
  desc.H_pwa = checked_u32(h_pwa, "msa_stack_fwd", "h_pwa");
  desc.D_pwa = checked_u32(d_pwa, "msa_stack_fwd", "d_pwa");
  desc.H_m_ff = checked_u32(h_m_ff, "msa_stack_fwd", "h_m_ff");
  desc.C_tm = checked_u32(c_m_tm, "msa_stack_fwd", "c_m_tm");
  desc.H_ta = checked_u32(h_ta, "msa_stack_fwd", "h_ta");
  desc.D_ta = checked_u32(d_ta, "msa_stack_fwd", "d_ta");
  desc.H_z_ff = checked_u32(h_z_ff, "msa_stack_fwd", "h_z_ff");
  desc.chunk_s = checked_u32(chunk_s, "msa_stack_fwd", "chunk_s");
  desc.n_blocks = checked_u32(n_blocks, "msa_stack_fwd", "n_blocks");
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.eps = static_cast<float>(eps);
  desc.opm_eps = static_cast<float>(opm_eps);
  desc.blocks = blocks.data();
  desc.m_inout = span_from_tensor(m_out, eb);
  desc.z_inout = span_from_tensor(z_out, eb);
  desc.msa_mask = opt_span_from_tensor(mm, 4u);
  desc.pair_mask = opt_span_from_tensor(pm, 4u);
  desc.seq_mask = opt_span_from_tensor(sm, 4u);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_msa_stack_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "msa_stack_fwd: unsupported config or overflow in scratch planner");
  at::Tensor ws = alloc_mps_scratch(ws_bytes, m_out, "msa_stack_fwd", desc.workspace);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_msa_stack_v1(dev, enc, &desc); },
      &afm_metal_msa_last_error_v1);
  return std::make_tuple(m_out, z_out);
}

at::Tensor op_template_stack_fwd(
    const at::Tensor& tmpl_in,
    const std::optional<at::Tensor>& pair_mask_opt,
    const std::optional<at::Tensor>& tmpl_mask_opt,
    const c10::List<std::optional<at::Tensor>>& flat_weights,
    const std::optional<at::Tensor>& out_ln_g_opt,
    const std::optional<at::Tensor>& out_ln_b_opt,
    const std::optional<at::Tensor>& tail_w_opt,
    const std::optional<at::Tensor>& tail_b_opt,
    int64_t n_blocks,
    int64_t c_m_tm,
    int64_t h_ta,
    int64_t d_ta,
    int64_t h_pt_ff,
    int64_t c_z_out,
    int64_t flags_in,
    double eps) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_TMPL_FLAG_VALID_MASK}) == 0u,
              "template_stack_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  const bool no_tail = (flags & AFM_METAL_TMPL_FLAG_NO_TAIL) != 0u;
  const bool is_swiglu = (flags & AFM_METAL_TMPL_FLAG_SWIGLU) != 0u;

  at::Tensor tmpl = ensure_mps_contig(tmpl_in);
  auto pm = ensure_opt_mps_contig(pair_mask_opt);
  auto tm = ensure_opt_mps_contig(tmpl_mask_opt);
  auto out_ln_g = ensure_opt_mps_contig(out_ln_g_opt);
  auto out_ln_b = ensure_opt_mps_contig(out_ln_b_opt);
  auto tail_w = ensure_opt_mps_contig(tail_w_opt);
  auto tail_b = ensure_opt_mps_contig(tail_b_opt);

  TORCH_CHECK(tmpl.dim() == 5 && tmpl.size(2) == tmpl.size(3),
              "template_stack_fwd: tmpl must have shape [B, N_tmpl, L, L, C_t]");
  const c10::ScalarType st = tmpl.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "template_stack_fwd: unsupported dtype ", st);
  const int64_t B = tmpl.size(0);
  const int64_t N_tmpl = tmpl.size(1);
  const int64_t L = tmpl.size(2);
  const int64_t C_t = tmpl.size(4);
  TORCH_CHECK(B > 0 && N_tmpl > 0 && L > 0 && C_t > 0 && c_m_tm > 0 && h_pt_ff > 0 && n_blocks > 0,
              "template_stack_fwd: invalid dimensions");
  TORCH_CHECK((h_ta == 0 && d_ta == 0) || (h_ta >= 1 && h_ta <= 32 && d_ta >= 1 && d_ta <= 64),
              "template_stack_fwd: require (h_ta,d_ta)==(0,0) or 1<=h_ta<=32, 1<=d_ta<=64");
  TORCH_CHECK(n_blocks <= std::numeric_limits<int64_t>::max() / kTmplWeightsPerBlock &&
                  static_cast<int64_t>(flat_weights.size()) == n_blocks * kTmplWeightsPerBlock,
              "template_stack_fwd: flat_weights length must equal n_blocks * 45");

  if (pm.has_value()) {
    TORCH_CHECK(pm->scalar_type() == c10::kFloat && pm->dim() == 3 &&
                    pm->size(0) == B && pm->size(1) == L && pm->size(2) == L,
                "template_stack_fwd: pair_mask must be float32 [B, L, L]");
    flags |= AFM_METAL_TMPL_FLAG_HAS_PAIR_MASK;
  } else {
    flags &= ~AFM_METAL_TMPL_FLAG_HAS_PAIR_MASK;
  }

  at::Tensor out;
  if (no_tail) {
    out = at::empty(tmpl.sizes(), tmpl.options());
    flags &= ~(AFM_METAL_TMPL_FLAG_HAS_OUT_LN | AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS |
               AFM_METAL_TMPL_FLAG_HAS_TMPL_MASK | AFM_METAL_TMPL_FLAG_HAS_OUT_BIAS);
  } else {
    TORCH_CHECK(c_z_out > 0, "template_stack_fwd: c_z_out must be > 0 when !NO_TAIL");
    TORCH_CHECK(tail_w.has_value() && tail_w->scalar_type() == st && tail_w->dim() == 2 &&
                    tail_w->size(0) == c_z_out && tail_w->size(1) == C_t,
                "template_stack_fwd: tail_w must be [c_z_out, C_t] matching tmpl dtype");
    if (out_ln_b.has_value() && !out_ln_g.has_value()) {
      TORCH_CHECK(false, "template_stack_fwd: out_ln_b requires out_ln_g");
    }
    if (out_ln_g.has_value()) {
      TORCH_CHECK(out_ln_g->scalar_type() == c10::kFloat && out_ln_g->dim() == 1 && out_ln_g->size(0) == C_t,
                  "template_stack_fwd: out_ln_g must be float32 [C_t]");
      flags |= AFM_METAL_TMPL_FLAG_HAS_OUT_LN;
    } else {
      flags &= ~(AFM_METAL_TMPL_FLAG_HAS_OUT_LN | AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS);
    }
    if (out_ln_b.has_value()) {
      TORCH_CHECK(out_ln_b->scalar_type() == c10::kFloat && out_ln_b->dim() == 1 && out_ln_b->size(0) == C_t,
                  "template_stack_fwd: out_ln_b must be float32 [C_t]");
      flags |= AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS;
    } else {
      flags &= ~AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS;
    }
    if (tm.has_value()) {
      TORCH_CHECK(tm->scalar_type() == c10::kFloat && tm->dim() == 2 &&
                      tm->size(0) == B && tm->size(1) == N_tmpl,
                  "template_stack_fwd: tmpl_mask must be float32 [B, N_tmpl]");
      flags |= AFM_METAL_TMPL_FLAG_HAS_TMPL_MASK;
    } else {
      flags &= ~AFM_METAL_TMPL_FLAG_HAS_TMPL_MASK;
    }
    if (tail_b.has_value()) {
      TORCH_CHECK(tail_b->scalar_type() == st && tail_b->dim() == 1 && tail_b->size(0) == c_z_out,
                  "template_stack_fwd: tail_b must be [c_z_out] matching tmpl dtype");
      flags |= AFM_METAL_TMPL_FLAG_HAS_OUT_BIAS;
    } else {
      flags &= ~AFM_METAL_TMPL_FLAG_HAS_OUT_BIAS;
    }
    out = at::empty({B, L, L, c_z_out}, tmpl.options());
  }

  const bool has_ta = (h_ta > 0 && d_ta > 0);
  const int64_t hd_ta = h_ta * d_ta;

  std::vector<at::Tensor> pinned;
  pinned.reserve(static_cast<size_t>(n_blocks * kTmplWeightsPerBlock));
  std::vector<AfmMetalTemplateBlockV1> blocks(static_cast<size_t>(n_blocks));

  for (int64_t i = 0; i < n_blocks; ++i) {
    const int64_t base = i * kTmplWeightsPerBlock;
    AfmMetalTemplateBlockV1& blk = blocks[static_cast<size_t>(i)];

    auto pack_tm = [&](AfmMetalTriMulWeightsV1& tmw, int64_t off) {
      tmw.ln_in_g  = pin_list_span_1d(flat_weights, off + 0, c10::kFloat, C_t, pinned, "tm.ln_in_g", true);
      tmw.ln_in_b  = pin_list_span_1d(flat_weights, off + 1, c10::kFloat, C_t, pinned, "tm.ln_in_b", false);
      tmw.w_a      = pin_list_span_2d(flat_weights, off + 2, st, c_m_tm, C_t, pinned, "tm.w_a", true);
      tmw.w_ga     = pin_list_span_2d(flat_weights, off + 3, st, c_m_tm, C_t, pinned, "tm.w_ga", true);
      tmw.w_b      = pin_list_span_2d(flat_weights, off + 4, st, c_m_tm, C_t, pinned, "tm.w_b", true);
      tmw.w_gb     = pin_list_span_2d(flat_weights, off + 5, st, c_m_tm, C_t, pinned, "tm.w_gb", true);
      tmw.ln_out_g = pin_list_span_1d(flat_weights, off + 6, c10::kFloat, c_m_tm, pinned, "tm.ln_out_g", true);
      tmw.ln_out_b = pin_list_span_1d(flat_weights, off + 7, c10::kFloat, c_m_tm, pinned, "tm.ln_out_b", false);
      tmw.w_out    = pin_list_span_2d(flat_weights, off + 8, st, C_t, c_m_tm, pinned, "tm.w_out", true);
      tmw.w_g      = pin_list_span_2d(flat_weights, off + 9, st, C_t, C_t, pinned, "tm.w_g", true);
    };
    pack_tm(blk.tm_out, base + 0);
    pack_tm(blk.tm_in, base + 10);

    if (has_ta) {
      auto pack_ta = [&](AfmMetalTriAttnWeightsV1& ta, int64_t off) {
        ta.ln_g = pin_list_span_1d(flat_weights, off + 0, c10::kFloat, C_t, pinned, "ta.ln_g", true);
        ta.ln_b = pin_list_span_1d(flat_weights, off + 1, c10::kFloat, C_t, pinned, "ta.ln_b", false);
        ta.w_q  = pin_list_span_2d(flat_weights, off + 2, st, hd_ta, C_t, pinned, "ta.w_q", true);
        ta.w_k  = pin_list_span_2d(flat_weights, off + 3, st, hd_ta, C_t, pinned, "ta.w_k", true);
        ta.w_v  = pin_list_span_2d(flat_weights, off + 4, st, hd_ta, C_t, pinned, "ta.w_v", true);
        ta.w_g  = pin_list_span_2d(flat_weights, off + 5, st, hd_ta, C_t, pinned, "ta.w_g", true);
        ta.w_b  = pin_list_span_2d(flat_weights, off + 6, st, h_ta, C_t, pinned, "ta.w_b", true);
        ta.w_o  = pin_list_span_2d(flat_weights, off + 7, st, C_t, hd_ta, pinned, "ta.w_o", true);
        ta.b_o  = pin_list_span_1d(flat_weights, off + 8, st, C_t, pinned, "ta.b_o", false);
      };
      pack_ta(blk.ta_start, base + 20);
      pack_ta(blk.ta_end, base + 29);
    }

    blk.pair_trans.ln_g        = pin_list_span_1d(flat_weights, base + 38, c10::kFloat, C_t, pinned, "pt.ln_g", true);
    blk.pair_trans.ln_b        = pin_list_span_1d(flat_weights, base + 39, c10::kFloat, C_t, pinned, "pt.ln_b", false);
    blk.pair_trans.w_gate_or_1 = pin_list_span_2d(flat_weights, base + 40, st, h_pt_ff, C_t, pinned, "pt.w_gate_or_1", true);
    blk.pair_trans.w_val       = is_swiglu
        ? pin_list_span_2d(flat_weights, base + 41, st, h_pt_ff, C_t, pinned, "pt.w_val", true)
        : AfmMetalSpanV1{nullptr, 0u, 0u};
    blk.pair_trans.b_1         = pin_list_span_1d(flat_weights, base + 42, st, h_pt_ff, pinned, "pt.b_1", false);
    blk.pair_trans.w_down_or_2 = pin_list_span_2d(flat_weights, base + 43, st, C_t, h_pt_ff, pinned, "pt.w_down_or_2", true);
    blk.pair_trans.b_down_or_2 = pin_list_span_1d(
        flat_weights, base + 44, is_swiglu ? c10::kFloat : st, C_t, pinned, "pt.b_down_or_2", false);
  }

  const uint64_t eb = static_cast<uint64_t>(tmpl.element_size());
  AfmMetalTemplateStackDescV1 desc{};
  desc.abi_version = AFM_METAL_ABI_VERSION;
  desc.struct_size = sizeof(desc);
  desc.B = checked_u32(B, "template_stack_fwd", "B");
  desc.N_tmpl = checked_u32(N_tmpl, "template_stack_fwd", "N_tmpl");
  desc.L = checked_u32(L, "template_stack_fwd", "L");
  desc.C_t = checked_u32(C_t, "template_stack_fwd", "C_t");
  desc.C_z = no_tail ? 0u : checked_u32(c_z_out, "template_stack_fwd", "c_z_out");
  desc.C_m = checked_u32(c_m_tm, "template_stack_fwd", "c_m_tm");
  desc.H_ta = checked_u32(h_ta, "template_stack_fwd", "h_ta");
  desc.D_ta = checked_u32(d_ta, "template_stack_fwd", "d_ta");
  desc.H_ff = checked_u32(h_pt_ff, "template_stack_fwd", "h_pt_ff");
  desc.n_blocks = checked_u32(n_blocks, "template_stack_fwd", "n_blocks");
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.eps = static_cast<float>(eps);
  desc.blocks = blocks.data();
  desc.out_ln_g = no_tail ? AfmMetalSpanV1{nullptr, 0u, 0u} : opt_span_from_tensor(out_ln_g, 4u);
  desc.out_ln_b = no_tail ? AfmMetalSpanV1{nullptr, 0u, 0u} : opt_span_from_tensor(out_ln_b, 4u);
  desc.w_out = no_tail ? AfmMetalSpanV1{nullptr, 0u, 0u} : opt_span_from_tensor(tail_w, eb);
  desc.b_out = no_tail ? AfmMetalSpanV1{nullptr, 0u, 0u} : opt_span_from_tensor(tail_b, eb);
  desc.tmpl_in = span_from_tensor(tmpl, eb);
  desc.pair_mask = opt_span_from_tensor(pm, 4u);
  desc.tmpl_mask = no_tail ? AfmMetalSpanV1{nullptr, 0u, 0u} : opt_span_from_tensor(tm, 4u);
  desc.out = span_from_tensor(out, eb);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_template_stack_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "template_stack_fwd: unsupported config or overflow in scratch planner");
  at::Tensor ws = alloc_mps_scratch(ws_bytes, tmpl, "template_stack_fwd", desc.workspace);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_template_stack_v1(dev, enc, &desc); },
      &afm_metal_msa_last_error_v1);
  return out;
}

// ---------------------------------------------------------------------------
// Wave 3B: Diffusion, Windowed Atom Attention, Horn Alignment, EDM Step Ops
// ---------------------------------------------------------------------------

at::Tensor op_adaln_fwd(
    const at::Tensor& x_in,
    const std::optional<at::Tensor>& s_cond_opt,
    const std::optional<at::Tensor>& s_ln_g_opt,
    const std::optional<at::Tensor>& s_ln_b_opt,
    const std::optional<at::Tensor>& w_s_opt,
    const std::optional<at::Tensor>& b_s_opt,
    const std::optional<at::Tensor>& w_b_opt,
    const std::optional<at::Tensor>& b_b_opt,
    const std::optional<at::Tensor>& scale_in_opt,
    const std::optional<at::Tensor>& shift_in_opt,
    double eps,
    int64_t flags_in) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_ADALN_FLAG_VALID_MASK}) == 0u,
              "adaln_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  const bool preprojected = (flags & AFM_METAL_ADALN_FLAG_PREPROJECTED) != 0u;

  at::Tensor x = ensure_mps_contig(x_in);
  TORCH_CHECK(x.dim() >= 2, "adaln_fwd: x must have rank >= 2");
  const c10::ScalarType st = x.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "adaln_fwd: unsupported dtype ", st);
  const int64_t C = x.size(-1);
  TORCH_CHECK(C > 0 && x.numel() > 0, "adaln_fwd: x must be non-empty");
  const int64_t M = x.numel() / C;
  const uint64_t eb = static_cast<uint64_t>(x.element_size());

  auto s_cond = ensure_opt_mps_contig(s_cond_opt);
  auto s_ln_g = ensure_opt_mps_contig(s_ln_g_opt);
  auto s_ln_b = ensure_opt_mps_contig(s_ln_b_opt);
  auto w_s = ensure_opt_mps_contig(w_s_opt);
  auto b_s = ensure_opt_mps_contig(b_s_opt);
  auto w_b = ensure_opt_mps_contig(w_b_opt);
  auto b_b = ensure_opt_mps_contig(b_b_opt);
  auto scale_in = ensure_opt_mps_contig(scale_in_opt);
  auto shift_in = ensure_opt_mps_contig(shift_in_opt);

  int64_t C_s = 0;
  if (preprojected) {
    TORCH_CHECK(scale_in.has_value() && shift_in.has_value(),
                "adaln_fwd: scale_in and shift_in are required in PREPROJECTED mode");
    TORCH_CHECK(scale_in->scalar_type() == st && scale_in->sizes() == x.sizes() &&
                    shift_in->scalar_type() == st && shift_in->sizes() == x.sizes(),
                "adaln_fwd: scale_in and shift_in must match x shape and dtype");
    flags &= ~(AFM_METAL_ADALN_FLAG_HAS_S_LN | AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS |
               AFM_METAL_ADALN_FLAG_HAS_B_S | AFM_METAL_ADALN_FLAG_HAS_B_B);
  } else {
    TORCH_CHECK(s_cond.has_value() && w_s.has_value() && w_b.has_value(),
                "adaln_fwd: s_cond, w_s, w_b are required in fused mode");
    TORCH_CHECK(s_cond->dim() >= 2 && s_cond->scalar_type() == st,
                "adaln_fwd: s_cond must have rank >= 2 matching x dtype");
    C_s = s_cond->size(-1);
    TORCH_CHECK(C_s > 0 && s_cond->numel() == M * C_s,
                "adaln_fwd: s_cond leading rows must match x");
    TORCH_CHECK(w_s->dim() == 2 && w_s->size(0) == C && w_s->size(1) == C_s && w_s->scalar_type() == st,
                "adaln_fwd: w_s must be [C, C_s] matching x dtype");
    TORCH_CHECK(w_b->dim() == 2 && w_b->size(0) == C && w_b->size(1) == C_s && w_b->scalar_type() == st,
                "adaln_fwd: w_b must be [C, C_s] matching x dtype");
    if (s_ln_b.has_value() && !s_ln_g.has_value()) {
      TORCH_CHECK(false, "adaln_fwd: s_ln_b requires s_ln_g");
    }
    if (s_ln_g.has_value()) {
      TORCH_CHECK(s_ln_g->scalar_type() == c10::kFloat && s_ln_g->dim() == 1 && s_ln_g->size(0) == C_s,
                  "adaln_fwd: s_ln_g must be float32 [C_s]");
      flags |= AFM_METAL_ADALN_FLAG_HAS_S_LN;
    } else {
      flags &= ~(AFM_METAL_ADALN_FLAG_HAS_S_LN | AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS);
    }
    if (s_ln_b.has_value()) {
      TORCH_CHECK(s_ln_b->scalar_type() == c10::kFloat && s_ln_b->dim() == 1 && s_ln_b->size(0) == C_s,
                  "adaln_fwd: s_ln_b must be float32 [C_s]");
      flags |= AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS;
    } else {
      flags &= ~AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS;
    }
    if (b_s.has_value()) {
      TORCH_CHECK(b_s->scalar_type() == st && b_s->dim() == 1 && b_s->size(0) == C,
                  "adaln_fwd: b_s must be [C] matching x dtype");
      flags |= AFM_METAL_ADALN_FLAG_HAS_B_S;
    } else {
      flags &= ~AFM_METAL_ADALN_FLAG_HAS_B_S;
    }
    if (b_b.has_value()) {
      TORCH_CHECK(b_b->scalar_type() == st && b_b->dim() == 1 && b_b->size(0) == C,
                  "adaln_fwd: b_b must be [C] matching x dtype");
      flags |= AFM_METAL_ADALN_FLAG_HAS_B_B;
    } else {
      flags &= ~AFM_METAL_ADALN_FLAG_HAS_B_B;
    }
  }

  at::Tensor out = at::empty(x.sizes(), x.options());
  AfmMetalAdaLnDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.M = checked_u32(M, "adaln_fwd", "M");
  desc.C = checked_u32(C, "adaln_fwd", "C");
  desc.C_s = checked_u32(C_s, "adaln_fwd", "C_s");
  desc.eps_x = static_cast<float>(eps);
  desc.eps_s = static_cast<float>(eps);
  desc.x = span_from_tensor(x, eb);
  if (preprojected) {
    desc.scale = opt_span_from_tensor(scale_in, eb);
    desc.shift = opt_span_from_tensor(shift_in, eb);
  } else {
    desc.s_cond = opt_span_from_tensor(s_cond, eb);
    desc.s_ln_g = opt_span_from_tensor(s_ln_g, 4u);
    desc.s_ln_b = opt_span_from_tensor(s_ln_b, 4u);
    desc.w_s = opt_span_from_tensor(w_s, eb);
    desc.b_s = opt_span_from_tensor(b_s, eb);
    desc.w_b = opt_span_from_tensor(w_b, eb);
    desc.b_b = opt_span_from_tensor(b_b, eb);
  }
  desc.out = span_from_tensor(out, eb);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_adaln_scratch_bytes_v1(&desc);
  at::Tensor ws = alloc_mps_scratch(ws_bytes, x, "adaln_fwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_adaln_v1(enc, &desc); },
      &afm_metal_diffusion_last_error_v1);
  return out;
}

at::Tensor op_cond_trans_fwd(
    const at::Tensor& a_in,
    const at::Tensor& s_cond_in,
    const std::optional<at::Tensor>& s_ln_g_opt,
    const std::optional<at::Tensor>& s_ln_b_opt,
    const at::Tensor& w_s_in,
    const std::optional<at::Tensor>& b_s_opt,
    const at::Tensor& w_b_in,
    const std::optional<at::Tensor>& b_b_opt,
    const at::Tensor& w_gate_in,
    const at::Tensor& w_val_in,
    const at::Tensor& w_down_in,
    const at::Tensor& w_out_gate_in,
    const std::optional<at::Tensor>& b_out_gate_opt,
    double eps,
    int64_t flags_in) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_CTRANS_FLAG_VALID_MASK}) == 0u,
              "cond_trans_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  TORCH_CHECK((flags & AFM_METAL_CTRANS_FLAG_HAS_B_DOWN) == 0u,
              "cond_trans_fwd: HAS_B_DOWN is not exposed in this bridge signature");

  at::Tensor a = ensure_mps_contig(a_in);
  at::Tensor s_cond = ensure_mps_contig(s_cond_in);
  auto s_ln_g = ensure_opt_mps_contig(s_ln_g_opt);
  auto s_ln_b = ensure_opt_mps_contig(s_ln_b_opt);
  at::Tensor w_s = ensure_mps_contig(w_s_in);
  auto b_s = ensure_opt_mps_contig(b_s_opt);
  at::Tensor w_b = ensure_mps_contig(w_b_in);
  auto b_b = ensure_opt_mps_contig(b_b_opt);
  at::Tensor w_gate = ensure_mps_contig(w_gate_in);
  at::Tensor w_val = ensure_mps_contig(w_val_in);
  at::Tensor w_down = ensure_mps_contig(w_down_in);
  at::Tensor w_out_gate = ensure_mps_contig(w_out_gate_in);
  auto b_out_gate = ensure_opt_mps_contig(b_out_gate_opt);

  TORCH_CHECK(a.dim() >= 2 && s_cond.dim() >= 2, "cond_trans_fwd: a and s_cond must have rank >= 2");
  const c10::ScalarType st = a.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "cond_trans_fwd: unsupported dtype ", st);
  const int64_t C = a.size(-1);
  const int64_t C_s = s_cond.size(-1);
  TORCH_CHECK(C > 0 && C_s > 0 && a.numel() > 0, "cond_trans_fwd: invalid shapes");
  const int64_t M = a.numel() / C;
  TORCH_CHECK(s_cond.scalar_type() == st && s_cond.numel() == M * C_s,
              "cond_trans_fwd: s_cond must match a leading rows and dtype");
  TORCH_CHECK(w_s.dim() == 2 && w_s.size(0) == C && w_s.size(1) == C_s && w_s.scalar_type() == st &&
                  w_b.dim() == 2 && w_b.size(0) == C && w_b.size(1) == C_s && w_b.scalar_type() == st &&
                  w_out_gate.dim() == 2 && w_out_gate.size(0) == C && w_out_gate.size(1) == C_s &&
                  w_out_gate.scalar_type() == st,
              "cond_trans_fwd: w_s/w_b/w_out_gate must be [C, C_s] matching a dtype");
  TORCH_CHECK(w_gate.dim() == 2 && w_gate.size(1) == C && w_gate.scalar_type() == st,
              "cond_trans_fwd: w_gate must be [H, C] matching a dtype");
  const int64_t H = w_gate.size(0);
  TORCH_CHECK(H > 0 && w_val.sizes() == w_gate.sizes() && w_val.scalar_type() == st &&
                  w_down.dim() == 2 && w_down.size(0) == C && w_down.size(1) == H && w_down.scalar_type() == st,
              "cond_trans_fwd: w_val/w_down shape/dtype mismatch");

  if (s_ln_b.has_value() && !s_ln_g.has_value()) {
    TORCH_CHECK(false, "cond_trans_fwd: s_ln_b requires s_ln_g");
  }
  if (s_ln_g.has_value()) {
    TORCH_CHECK(s_ln_g->scalar_type() == c10::kFloat && s_ln_g->dim() == 1 && s_ln_g->size(0) == C_s,
                "cond_trans_fwd: s_ln_g must be float32 [C_s]");
    flags |= AFM_METAL_CTRANS_FLAG_HAS_S_LN;
  } else {
    flags &= ~(AFM_METAL_CTRANS_FLAG_HAS_S_LN | AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS);
  }
  if (s_ln_b.has_value()) {
    TORCH_CHECK(s_ln_b->scalar_type() == c10::kFloat && s_ln_b->dim() == 1 && s_ln_b->size(0) == C_s,
                "cond_trans_fwd: s_ln_b must be float32 [C_s]");
    flags |= AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS;
  } else {
    flags &= ~AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS;
  }
  if (b_s.has_value()) {
    TORCH_CHECK(b_s->scalar_type() == st && b_s->dim() == 1 && b_s->size(0) == C,
                "cond_trans_fwd: b_s must be [C] matching a dtype");
    flags |= AFM_METAL_CTRANS_FLAG_HAS_B_S;
  } else {
    flags &= ~AFM_METAL_CTRANS_FLAG_HAS_B_S;
  }
  if (b_b.has_value()) {
    TORCH_CHECK(b_b->scalar_type() == st && b_b->dim() == 1 && b_b->size(0) == C,
                "cond_trans_fwd: b_b must be [C] matching a dtype");
    flags |= AFM_METAL_CTRANS_FLAG_HAS_B_B;
  } else {
    flags &= ~AFM_METAL_CTRANS_FLAG_HAS_B_B;
  }
  if (b_out_gate.has_value()) {
    TORCH_CHECK(b_out_gate->scalar_type() == st && b_out_gate->dim() == 1 && b_out_gate->size(0) == C,
                "cond_trans_fwd: b_out_gate must be [C] matching a dtype");
    flags |= AFM_METAL_CTRANS_FLAG_HAS_B_OUT_GATE;
  } else {
    flags &= ~AFM_METAL_CTRANS_FLAG_HAS_B_OUT_GATE;
  }

  at::Tensor out = at::empty(a.sizes(), a.options());
  const uint64_t eb = static_cast<uint64_t>(a.element_size());
  AfmMetalCondTransDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.M = checked_u32(M, "cond_trans_fwd", "M");
  desc.C = checked_u32(C, "cond_trans_fwd", "C");
  desc.C_s = checked_u32(C_s, "cond_trans_fwd", "C_s");
  desc.H = checked_u32(H, "cond_trans_fwd", "H");
  desc.eps_a = static_cast<float>(eps);
  desc.eps_s = static_cast<float>(eps);
  desc.a = span_from_tensor(a, eb);
  desc.s_cond = span_from_tensor(s_cond, eb);
  desc.s_ln_g = opt_span_from_tensor(s_ln_g, 4u);
  desc.s_ln_b = opt_span_from_tensor(s_ln_b, 4u);
  desc.w_s = span_from_tensor(w_s, eb);
  desc.b_s = opt_span_from_tensor(b_s, eb);
  desc.w_b = span_from_tensor(w_b, eb);
  desc.b_b = opt_span_from_tensor(b_b, eb);
  desc.w_gate = span_from_tensor(w_gate, eb);
  desc.w_val = span_from_tensor(w_val, eb);
  desc.w_down = span_from_tensor(w_down, eb);
  desc.w_out_gate = span_from_tensor(w_out_gate, eb);
  desc.b_out_gate = opt_span_from_tensor(b_out_gate, eb);
  desc.out = span_from_tensor(out, eb);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_cond_trans_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "cond_trans_fwd: unsupported shape or overflow in scratch planner");
  at::Tensor ws = alloc_mps_scratch(ws_bytes, a, "cond_trans_fwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_cond_trans_v1(enc, &desc); },
      &afm_metal_diffusion_last_error_v1);
  return out;
}

std::tuple<at::Tensor, at::Tensor> op_atom_window_attn_fwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& mask_opt,
    const std::optional<at::Tensor>& gate_opt,
    int64_t window_radius,
    int64_t flags_in,
    double scale,
    bool write_lse) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_AWATTN_FLAG_VALID_MASK}) == 0u,
              "atom_window_attn_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  const bool is_swa = (flags & AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW) != 0u;

  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  auto pb = ensure_opt_mps_contig(pair_bias_opt);
  auto msk = ensure_opt_mps_contig(mask_opt);
  auto gate = ensure_opt_mps_contig(gate_opt);

  const c10::ScalarType st = q.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "atom_window_attn_fwd: unsupported dtype ", st);
  TORCH_CHECK(k.scalar_type() == st && v.scalar_type() == st,
              "atom_window_attn_fwd: k and v must match q dtype");

  int64_t B = 0, N_win = 0, W_q = 0, W_k = 0, L = 0, H = 0, D = 0;
  at::Tensor lse;
  if (is_swa) {
    TORCH_CHECK(q.dim() == 4 && k.sizes() == q.sizes() && v.sizes() == q.sizes(),
                "atom_window_attn_fwd (SWA): q,k,v must be [B, L, H, D]");
    B = q.size(0); L = q.size(1); H = q.size(2); D = q.size(3);
    TORCH_CHECK(B > 0 && L > 0 && H >= 1 && H <= 32 && D >= 1 && D <= 128 && window_radius >= 0,
                "atom_window_attn_fwd (SWA): invalid dimensions");
    if (pb.has_value()) {
      TORCH_CHECK(pb->scalar_type() == st && pb->dim() == 4 && pb->size(0) == B,
                  "atom_window_attn_fwd (SWA): pair_bias must be [B,L,L,H] or [B,H,L,L]");
      if (pb->size(1) == L && pb->size(2) == L && pb->size(3) == H) {
        flags = (flags | AFM_METAL_AWATTN_FLAG_HAS_BIAS) & ~AFM_METAL_AWATTN_FLAG_BIAS_BHQK;
      } else if (pb->size(1) == H && pb->size(2) == L && pb->size(3) == L) {
        flags |= AFM_METAL_AWATTN_FLAG_HAS_BIAS | AFM_METAL_AWATTN_FLAG_BIAS_BHQK;
      } else {
        TORCH_CHECK(false, "atom_window_attn_fwd (SWA): unexpected pair_bias shape ", pb->sizes());
      }
    } else {
      flags &= ~(AFM_METAL_AWATTN_FLAG_HAS_BIAS | AFM_METAL_AWATTN_FLAG_BIAS_BHQK);
    }
    if (msk.has_value()) {
      TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 2 &&
                      msk->size(0) == B && msk->size(1) == L,
                  "atom_window_attn_fwd (SWA): mask must be float32 [B, L]");
      flags |= AFM_METAL_AWATTN_FLAG_HAS_MASK;
    } else {
      flags &= ~AFM_METAL_AWATTN_FLAG_HAS_MASK;
    }
    lse = write_lse
        ? at::empty({B, L, H}, q.options().dtype(c10::kFloat))
        : at::empty({0}, q.options().dtype(c10::kFloat));
  } else {
    TORCH_CHECK(q.dim() == 5 && k.dim() == 5 && v.sizes() == k.sizes(),
                "atom_window_attn_fwd (block-local): q must be [B,N_win,W_q,H,D] and k/v [B,N_win,W_k,H,D]");
    B = q.size(0); N_win = q.size(1); W_q = q.size(2); H = q.size(3); D = q.size(4);
    W_k = k.size(2);
    TORCH_CHECK(k.size(0) == B && k.size(1) == N_win && k.size(3) == H && k.size(4) == D,
                "atom_window_attn_fwd (block-local): k shape mismatch");
    TORCH_CHECK(B > 0 && N_win > 0 && W_q >= 1 && W_q <= 64 && W_k >= 1 && W_k <= 256 &&
                    H >= 1 && H <= 32 && D >= 1 && D <= 128,
                "atom_window_attn_fwd (block-local): invalid dimensions");
    if (pb.has_value()) {
      TORCH_CHECK(pb->scalar_type() == st && pb->dim() == 5 &&
                      pb->size(0) == B && pb->size(1) == N_win,
                  "atom_window_attn_fwd (block-local): pair_bias must be 5D matching B,N_win and dtype");
      if (pb->size(2) == W_q && pb->size(3) == W_k && pb->size(4) == H) {
        flags = (flags | AFM_METAL_AWATTN_FLAG_HAS_BIAS) & ~AFM_METAL_AWATTN_FLAG_BIAS_BHQK;
      } else if (pb->size(2) == H && pb->size(3) == W_q && pb->size(4) == W_k) {
        flags |= AFM_METAL_AWATTN_FLAG_HAS_BIAS | AFM_METAL_AWATTN_FLAG_BIAS_BHQK;
      } else {
        TORCH_CHECK(false, "atom_window_attn_fwd (block-local): unexpected pair_bias shape ", pb->sizes());
      }
    } else {
      flags &= ~(AFM_METAL_AWATTN_FLAG_HAS_BIAS | AFM_METAL_AWATTN_FLAG_BIAS_BHQK);
    }
    if (msk.has_value()) {
      TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                      msk->size(0) == B && msk->size(1) == N_win && msk->size(2) == W_k,
                  "atom_window_attn_fwd (block-local): mask must be float32 [B, N_win, W_k]");
      flags |= AFM_METAL_AWATTN_FLAG_HAS_MASK;
    } else {
      flags &= ~AFM_METAL_AWATTN_FLAG_HAS_MASK;
    }
    lse = write_lse
        ? at::empty({B, N_win, W_q, H}, q.options().dtype(c10::kFloat))
        : at::empty({0}, q.options().dtype(c10::kFloat));
  }

  if (gate.has_value()) {
    TORCH_CHECK(gate->scalar_type() == st && gate->sizes() == q.sizes(),
                "atom_window_attn_fwd: gate must match q shape and dtype");
    flags |= AFM_METAL_AWATTN_FLAG_HAS_GATE;
  } else {
    flags &= ~AFM_METAL_AWATTN_FLAG_HAS_GATE;
  }
  if (write_lse) {
    flags |= AFM_METAL_AWATTN_FLAG_WRITE_LSE;
  } else {
    flags &= ~AFM_METAL_AWATTN_FLAG_WRITE_LSE;
  }

  at::Tensor out = at::empty(q.sizes(), q.options());
  const uint64_t eb = static_cast<uint64_t>(q.element_size());
  AfmMetalAtomWindowAttnDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "atom_window_attn_fwd", "B");
  desc.N_win = checked_u32(N_win, "atom_window_attn_fwd", "N_win");
  desc.W_q = checked_u32(W_q, "atom_window_attn_fwd", "W_q");
  desc.W_k = checked_u32(W_k, "atom_window_attn_fwd", "W_k");
  desc.L = checked_u32(L, "atom_window_attn_fwd", "L");
  desc.window_radius = checked_u32(window_radius, "atom_window_attn_fwd", "window_radius");
  desc.H = checked_u32(H, "atom_window_attn_fwd", "H");
  desc.D = checked_u32(D, "atom_window_attn_fwd", "D");
  desc.scale = static_cast<float>(scale);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.pair_bias = opt_span_from_tensor(pb, eb);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.gate = opt_span_from_tensor(gate, eb);
  desc.out = span_from_tensor(out, eb);
  desc.lse = write_lse ? span_from_tensor(lse, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_atom_window_attn_v1(enc, &desc); },
      &afm_metal_diffusion_last_error_v1);
  return std::make_tuple(out, lse);
}

at::Tensor op_diff_transformer_fwd(
    const at::Tensor& a_in,
    const at::Tensor& s_cond_in,
    const std::optional<at::Tensor>& z_opt,
    const std::optional<at::Tensor>& hoisted_bias_opt,
    const std::optional<at::Tensor>& seq_mask_opt,
    const c10::List<std::optional<at::Tensor>>& flat_weights,
    int64_t n_blocks,
    int64_t n_heads,
    int64_t head_dim,
    int64_t h_ff,
    int64_t flags_in,
    double eps,
    double scale) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_DTRANS_FLAG_VALID_MASK}) == 0u,
              "diff_transformer_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);

  at::Tensor a_out = ensure_mps_contig(a_in).clone();
  at::Tensor s_cond = ensure_mps_contig(s_cond_in);
  auto z = ensure_opt_mps_contig(z_opt);
  auto hbias = ensure_opt_mps_contig(hoisted_bias_opt);
  auto seq_mask = ensure_opt_mps_contig(seq_mask_opt);

  TORCH_CHECK(a_out.dim() == 3 && s_cond.dim() == 3,
              "diff_transformer_fwd: a and s_cond must be 3D [B, L, C]");
  const c10::ScalarType st = a_out.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "diff_transformer_fwd: unsupported dtype ", st);
  const int64_t B = a_out.size(0);
  const int64_t L = a_out.size(1);
  const int64_t C_a = a_out.size(2);
  const int64_t C_s = s_cond.size(2);
  TORCH_CHECK(s_cond.scalar_type() == st && s_cond.size(0) == B && s_cond.size(1) == L,
              "diff_transformer_fwd: s_cond must be [B, L, C_s] matching a dtype");
  TORCH_CHECK(B > 0 && L > 0 && C_a > 0 && C_s > 0 && n_blocks > 0 &&
                  n_heads >= 1 && n_heads <= 32 && head_dim >= 1 && head_dim <= 128 && h_ff > 0,
              "diff_transformer_fwd: invalid dimensions");
  TORCH_CHECK(!(z.has_value() && hbias.has_value()),
              "diff_transformer_fwd: z and hoisted_bias are mutually exclusive");
  TORCH_CHECK(n_blocks <= std::numeric_limits<int64_t>::max() / kDiffWeightsPerBlock &&
                  static_cast<int64_t>(flat_weights.size()) == n_blocks * kDiffWeightsPerBlock,
              "diff_transformer_fwd: flat_weights length must equal n_blocks * 30");

  int64_t C_z = 0;
  AfmMetalSpanV1 z_or_bias{nullptr, 0u, 0u};
  const uint64_t eb = static_cast<uint64_t>(a_out.element_size());
  if (z.has_value()) {
    TORCH_CHECK(z->scalar_type() == st && z->dim() == 4 &&
                    z->size(0) == B && z->size(1) == L && z->size(2) == L,
                "diff_transformer_fwd: z must be [B, L, L, C_z] matching a dtype");
    C_z = z->size(3);
    TORCH_CHECK(C_z > 0, "diff_transformer_fwd: C_z must be > 0");
    z_or_bias = span_from_tensor(*z, eb);
    flags = (flags | AFM_METAL_DTRANS_FLAG_HAS_Z) &
            ~(AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS | AFM_METAL_DTRANS_FLAG_BIAS_BHLL);
  } else if (hbias.has_value()) {
    TORCH_CHECK(hbias->scalar_type() == st && hbias->dim() == 5 &&
                    hbias->size(0) == B && hbias->size(1) == n_blocks,
                "diff_transformer_fwd: hoisted_bias must be 5D [B, n_blocks, ...] matching a dtype");
    if (hbias->size(2) == n_heads && hbias->size(3) == L && hbias->size(4) == L) {
      flags = (flags | AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS | AFM_METAL_DTRANS_FLAG_BIAS_BHLL) &
              ~AFM_METAL_DTRANS_FLAG_HAS_Z;
    } else if (hbias->size(2) == L && hbias->size(3) == L && hbias->size(4) == n_heads) {
      flags = (flags | AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS) &
              ~(AFM_METAL_DTRANS_FLAG_HAS_Z | AFM_METAL_DTRANS_FLAG_BIAS_BHLL);
    } else {
      TORCH_CHECK(false, "diff_transformer_fwd: unexpected hoisted_bias shape ", hbias->sizes());
    }
    z_or_bias = span_from_tensor(*hbias, eb);
  } else {
    flags &= ~(AFM_METAL_DTRANS_FLAG_HAS_Z | AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS |
               AFM_METAL_DTRANS_FLAG_BIAS_BHLL);
  }
  if (seq_mask.has_value()) {
    TORCH_CHECK(seq_mask->scalar_type() == c10::kFloat && seq_mask->dim() == 2 &&
                    seq_mask->size(0) == B && seq_mask->size(1) == L,
                "diff_transformer_fwd: seq_mask must be float32 [B, L]");
    flags |= AFM_METAL_DTRANS_FLAG_HAS_SEQ_MASK;
  } else {
    flags &= ~AFM_METAL_DTRANS_FLAG_HAS_SEQ_MASK;
  }

  const bool has_z = (flags & AFM_METAL_DTRANS_FLAG_HAS_Z) != 0u;
  const int64_t hd = n_heads * head_dim;

  std::vector<at::Tensor> pinned;
  pinned.reserve(static_cast<size_t>(n_blocks * kDiffWeightsPerBlock));
  std::vector<AfmMetalDiffTransformerBlockV1> blocks(static_cast<size_t>(n_blocks));

  for (int64_t i = 0; i < n_blocks; ++i) {
    const int64_t base = i * kDiffWeightsPerBlock;
    AfmMetalDiffTransformerBlockV1& blk = blocks[static_cast<size_t>(i)];

    blk.attn_s_ln_g = pin_list_span_1d(flat_weights, base + 0, c10::kFloat, C_s, pinned, "dt.attn_s_ln_g", false);
    blk.attn_s_ln_b = pin_list_span_1d(flat_weights, base + 1, c10::kFloat, C_s, pinned, "dt.attn_s_ln_b", false);
    blk.attn_w_s    = pin_list_span_2d(flat_weights, base + 2, st, C_a, C_s, pinned, "dt.attn_w_s", true);
    blk.attn_b_s    = pin_list_span_1d(flat_weights, base + 3, st, C_a, pinned, "dt.attn_b_s", false);
    blk.attn_w_b    = pin_list_span_2d(flat_weights, base + 4, st, C_a, C_s, pinned, "dt.attn_w_b", true);
    blk.attn_b_b    = pin_list_span_1d(flat_weights, base + 5, st, C_a, pinned, "dt.attn_b_b", false);

    if (has_z) {
      blk.z_ln_g = pin_list_span_1d(flat_weights, base + 6, c10::kFloat, C_z, pinned, "dt.z_ln_g", false);
      blk.z_ln_b = pin_list_span_1d(flat_weights, base + 7, c10::kFloat, C_z, pinned, "dt.z_ln_b", false);
      blk.w_pb   = pin_list_span_2d(flat_weights, base + 8, st, n_heads, C_z, pinned, "dt.w_pb", true);
    }

    blk.w_q  = pin_list_span_2d(flat_weights, base + 9, st, hd, C_a, pinned, "dt.w_q", true);
    blk.b_q  = pin_list_span_1d(flat_weights, base + 10, st, hd, pinned, "dt.b_q", false);
    blk.w_k  = pin_list_span_2d(flat_weights, base + 11, st, hd, C_a, pinned, "dt.w_k", true);
    blk.w_v  = pin_list_span_2d(flat_weights, base + 12, st, hd, C_a, pinned, "dt.w_v", true);
    blk.w_g  = pin_list_span_2d(flat_weights, base + 13, st, hd, C_a, pinned, "dt.w_g", false);
    blk.w_o  = pin_list_span_2d(flat_weights, base + 14, st, C_a, hd, pinned, "dt.w_o", true);
    blk.b_o  = pin_list_span_1d(flat_weights, base + 15, st, C_a, pinned, "dt.b_o", false);
    blk.w_ag = pin_list_span_2d(flat_weights, base + 16, st, C_a, C_s, pinned, "dt.w_ag", true);
    blk.b_ag = pin_list_span_1d(flat_weights, base + 17, st, C_a, pinned, "dt.b_ag", false);

    blk.ffn_s_ln_g = pin_list_span_1d(flat_weights, base + 18, c10::kFloat, C_s, pinned, "dt.ffn_s_ln_g", false);
    blk.ffn_s_ln_b = pin_list_span_1d(flat_weights, base + 19, c10::kFloat, C_s, pinned, "dt.ffn_s_ln_b", false);
    blk.ffn_w_s    = pin_list_span_2d(flat_weights, base + 20, st, C_a, C_s, pinned, "dt.ffn_w_s", true);
    blk.ffn_b_s    = pin_list_span_1d(flat_weights, base + 21, st, C_a, pinned, "dt.ffn_b_s", false);
    blk.ffn_w_b    = pin_list_span_2d(flat_weights, base + 22, st, C_a, C_s, pinned, "dt.ffn_w_b", true);
    blk.ffn_b_b    = pin_list_span_1d(flat_weights, base + 23, st, C_a, pinned, "dt.ffn_b_b", false);
    blk.ffn_w_gate = pin_list_span_2d(flat_weights, base + 24, st, h_ff, C_a, pinned, "dt.ffn_w_gate", true);
    blk.ffn_w_val  = pin_list_span_2d(flat_weights, base + 25, st, h_ff, C_a, pinned, "dt.ffn_w_val", true);
    blk.ffn_w_down = pin_list_span_2d(flat_weights, base + 26, st, C_a, h_ff, pinned, "dt.ffn_w_down", true);
    blk.ffn_b_down = pin_list_span_1d(flat_weights, base + 27, st, C_a, pinned, "dt.ffn_b_down", false);
    blk.ffn_w_tg   = pin_list_span_2d(flat_weights, base + 28, st, C_a, C_s, pinned, "dt.ffn_w_tg", true);
    blk.ffn_b_tg   = pin_list_span_1d(flat_weights, base + 29, st, C_a, pinned, "dt.ffn_b_tg", false);
  }

  AfmMetalDiffTransformerDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "diff_transformer_fwd", "B");
  desc.L = checked_u32(L, "diff_transformer_fwd", "L");
  desc.C_a = checked_u32(C_a, "diff_transformer_fwd", "C_a");
  desc.C_s = checked_u32(C_s, "diff_transformer_fwd", "C_s");
  desc.C_z = checked_u32(C_z, "diff_transformer_fwd", "C_z");
  desc.H = checked_u32(n_heads, "diff_transformer_fwd", "n_heads");
  desc.D = checked_u32(head_dim, "diff_transformer_fwd", "head_dim");
  desc.H_ff = checked_u32(h_ff, "diff_transformer_fwd", "h_ff");
  desc.n_blocks = checked_u32(n_blocks, "diff_transformer_fwd", "n_blocks");
  desc.eps_a = static_cast<float>(eps);
  desc.eps_s = static_cast<float>(eps);
  desc.scale = static_cast<float>(scale);
  desc.blocks = blocks.data();
  desc.a_inout = span_from_tensor(a_out, eb);
  desc.s_cond = span_from_tensor(s_cond, eb);
  desc.z_or_bias = z_or_bias;
  desc.seq_mask = opt_span_from_tensor(seq_mask, 4u);

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_diff_transformer_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "diff_transformer_fwd: unsupported config or overflow in scratch planner");
  at::Tensor ws = alloc_mps_scratch(ws_bytes, a_out, "diff_transformer_fwd", desc.workspace);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_diff_transformer_v1(enc, &desc); },
      &afm_metal_diffusion_last_error_v1);
  return a_out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_horn_align_fwd(
    const at::Tensor& x_src_in,
    const at::Tensor& x_dst_in,
    const std::optional<at::Tensor>& weights_opt,
    double eps) {
  TORCH_CHECK(std::isfinite(eps) && eps >= 0.0, "horn_align_fwd: eps must be finite and >= 0");
  at::Tensor x_src = ensure_mps_contig(x_src_in);
  at::Tensor x_dst = ensure_mps_contig(x_dst_in);
  auto weights = ensure_opt_mps_contig(weights_opt);

  TORCH_CHECK(x_src.scalar_type() == c10::kFloat && x_dst.scalar_type() == c10::kFloat,
              "horn_align_fwd: x_src and x_dst must be float32");
  TORCH_CHECK(x_src.dim() == 3 && x_src.size(2) == 3 && x_dst.sizes() == x_src.sizes(),
              "horn_align_fwd: x_src and x_dst must be [B, N, 3]");
  const int64_t B = x_src.size(0);
  const int64_t N = x_src.size(1);
  TORCH_CHECK(B >= 1 && B <= 65535 && N >= 1,
              "horn_align_fwd: require 1 <= B <= 65535 and N >= 1");

  uint32_t flags = AFM_METAL_HORN_FLAG_WRITE_ROT | AFM_METAL_HORN_FLAG_WRITE_TRANS;
  if (weights.has_value()) {
    TORCH_CHECK(weights->scalar_type() == c10::kFloat && weights->dim() == 2 &&
                    weights->size(0) == B && weights->size(1) == N,
                "horn_align_fwd: weights must be float32 [B, N]");
    flags |= AFM_METAL_HORN_FLAG_HAS_WEIGHTS;
  }

  at::Tensor x_aligned = at::empty(x_src.sizes(), x_src.options());
  at::Tensor rot = at::empty({B, 3, 3}, x_src.options());
  at::Tensor trans = at::empty({B, 3}, x_src.options());

  AfmMetalHornAlignDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = AFM_METAL_DTYPE_FP32;
  desc.flags = flags;
  desc.B = checked_u32(B, "horn_align_fwd", "B");
  desc.N = checked_u32(N, "horn_align_fwd", "N");
  desc.x_src = span_from_tensor(x_src, 4u);
  desc.x_dst = span_from_tensor(x_dst, 4u);
  desc.weights = opt_span_from_tensor(weights, 4u);
  desc.x_aligned = span_from_tensor(x_aligned, 4u);
  desc.rot_out = span_from_tensor(rot, 4u);
  desc.trans_out = span_from_tensor(trans, 4u);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_horn_align_v1(enc, &desc); },
      &afm_metal_diffusion_last_error_v1);
  return std::make_tuple(x_aligned, rot, trans);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_edm_step_fwd(
    const at::Tensor& x_in,
    const at::Tensor& x_denoised_in,
    const at::Tensor& sigma_sched_in,
    int64_t step_idx,
    int64_t key0,
    int64_t key1,
    int64_t key2,
    int64_t key3,
    double gamma,
    double noise_scale,
    double step_scale,
    double sigma_data,
    int64_t flags_in) {
  TORCH_CHECK(flags_in >= 0 &&
                  (static_cast<uint64_t>(flags_in) & ~uint64_t{AFM_METAL_EDM_FLAG_VALID_MASK}) == 0u,
              "edm_step_fwd: invalid flags bitmask");
  uint32_t flags = static_cast<uint32_t>(flags_in);
  TORCH_CHECK((flags & AFM_METAL_EDM_FLAG_HEUN_CORRECT) == 0u,
              "edm_step_fwd: HEUN_CORRECT requires x_euler/x_denoised_next (unsupported in this signature)");

  at::Tensor x = ensure_mps_contig(x_in);
  at::Tensor x_denoised = ensure_mps_contig(x_denoised_in);
  at::Tensor sigma_sched = ensure_mps_contig(sigma_sched_in);

  TORCH_CHECK(x.scalar_type() == c10::kFloat && x_denoised.scalar_type() == c10::kFloat &&
                  sigma_sched.scalar_type() == c10::kFloat,
              "edm_step_fwd: x, x_denoised, and sigma_sched must be float32");
  TORCH_CHECK(x.numel() > 0 && x_denoised.sizes() == x.sizes(),
              "edm_step_fwd: x must be non-empty and x_denoised must match x shape");
  TORCH_CHECK(sigma_sched.dim() == 1 && step_idx >= 0 &&
                  step_idx + 2 <= sigma_sched.size(0),
              "edm_step_fwd: sigma_sched must be 1D float32 with length >= step_idx + 2");

  // Mix key3 into rng_stream only when non-zero so key3==0 maps verbatim to key2.
  const uint32_t k0 = static_cast<uint32_t>(static_cast<uint64_t>(key0) & 0xFFFFFFFFull);
  const uint32_t k1 = static_cast<uint32_t>(static_cast<uint64_t>(key1) & 0xFFFFFFFFull);
  const uint32_t k2 = static_cast<uint32_t>(static_cast<uint64_t>(key2) & 0xFFFFFFFFull);
  const uint32_t k3 = static_cast<uint32_t>(static_cast<uint64_t>(key3) & 0xFFFFFFFFull);
  const uint32_t rng_stream = k2 ^ (k3 * 0x9E3779B9u);

  flags |= AFM_METAL_EDM_FLAG_HAS_SCHED_BUF | AFM_METAL_EDM_FLAG_WRITE_T_HAT;
  at::Tensor step_idx_buf = at::full({1}, step_idx, x.options().dtype(c10::kInt));
  at::Tensor x_next = at::empty(x.sizes(), x.options());
  at::Tensor x_hat = at::empty(x.sizes(), x.options());
  at::Tensor t_hat = at::empty({1}, x.options());

  AfmMetalEdmStepDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = AFM_METAL_DTYPE_FP32;
  desc.flags = flags;
  desc.n_elems = checked_u32(x.numel(), "edm_step_fwd", "n_elems");
  desc.step_idx = checked_u32(step_idx, "edm_step_fwd", "step_idx");
  desc.seed_k0 = k0;
  desc.seed_k1 = k1;
  desc.rng_stream = rng_stream;
  desc.t = 0.0f;
  desc.t_next = 0.0f;
  desc.gamma0 = static_cast<float>(gamma);
  desc.gamma_min = 0.0f;
  desc.noise_scale = static_cast<float>(noise_scale);
  desc.step_scale = static_cast<float>(step_scale);
  desc.sigma_data = static_cast<float>(sigma_data);
  desc.x = span_from_tensor(x, 4u);
  desc.x_denoised = span_from_tensor(x_denoised, 4u);
  desc.sigma_sched = span_from_tensor(sigma_sched, 4u);
  desc.step_idx_buf = span_from_tensor(step_idx_buf, 4u);
  desc.x_hat_out = span_from_tensor(x_hat, 4u);
  desc.x_out = span_from_tensor(x_next, 4u);
  desc.t_hat_out = span_from_tensor(t_hat, 4u);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_edm_step_v1(enc, &desc); },
      &afm_metal_diffusion_last_error_v1);
  return std::make_tuple(x_next, x_hat, t_hat);
}

// ---------------------------------------------------------------------------
// Wave 4 Ops: Native Deterministic Backward (4A), Flash-IPA v2 / SM (4B),
// Full MPNN & Sparse Edge (4C)
// ---------------------------------------------------------------------------

at::Tensor alloc_mps_scratch_aligned256(
    uint64_t scratch_bytes,
    const at::Tensor& like,
    const char* op_name,
    AfmMetalSpanV1& span_out) {
  if (scratch_bytes == 0u) {
    span_out = AfmMetalSpanV1{nullptr, 0u, 0u};
    return at::Tensor();
  }
  TORCH_CHECK(
      scratch_bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - 255u,
      op_name,
      ": scratch size overflow");
  // Add 255B headroom so internal 256B alignment always leaves >= scratch_bytes.
  return alloc_mps_scratch(scratch_bytes + 255u, like, op_name, span_out);
}

std::optional<at::Tensor> ensure_opt_nonempty_mps_contig(const std::optional<at::Tensor>& opt) {
  if (!opt.has_value() || !opt->defined() || opt->numel() == 0) return std::nullopt;
  return ensure_mps_contig(*opt);
}

at::Tensor ensure_mps_slab_aligned256(const at::Tensor& slab_in, const char* op_name) {
  at::Tensor slab = ensure_mps_contig(slab_in);
  TORCH_CHECK(slab.scalar_type() == c10::kByte && slab.dim() == 1 && slab.numel() >= 256,
              op_name, ": slab must be uint8 1D with >= 256 bytes");
  AfmMetalSpanV1 sp = span_from_tensor(slab, 1u);
  if ((sp.offset & 255u) != 0u) {
    slab = slab.clone();
    sp = span_from_tensor(slab, 1u);
    TORCH_CHECK((sp.offset & 255u) == 0u, op_name, ": cloned slab is not 256B aligned");
  }
  return slab;
}

uint32_t check_flags_u32(int64_t flags_in, uint32_t valid_mask, const char* op_name) {
  TORCH_CHECK(
      flags_in >= 0 && (static_cast<uint64_t>(flags_in) & ~static_cast<uint64_t>(valid_mask)) == 0u,
      op_name,
      ": invalid flags bitmask ",
      flags_in);
  return static_cast<uint32_t>(flags_in);
}

// --- 4A: Native Deterministic Backward ---

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_triattn_bwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const at::Tensor& out_in,
    const at::Tensor& lse_in,
    const at::Tensor& d_out_in,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& mask_opt,
    const std::optional<at::Tensor>& gate_opt,
    bool is_ending,
    bool bias_bhlh,
    bool bias_transpose,
    double scale,
    bool need_dq,
    bool need_dk,
    bool need_dv,
    bool need_dbias,
    bool need_dgate) {
  TORCH_CHECK(std::isfinite(scale), "triattn_bwd: scale must be finite");
  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  at::Tensor out = ensure_mps_contig(out_in);
  at::Tensor lse = ensure_mps_contig(lse_in);
  at::Tensor d_out = ensure_mps_contig(d_out_in);
  auto pb = ensure_opt_nonempty_mps_contig(pair_bias_opt);
  auto msk = ensure_opt_nonempty_mps_contig(mask_opt);
  auto gt = ensure_opt_nonempty_mps_contig(gate_opt);

  TORCH_CHECK(q.dim() == 5 && q.size(1) == q.size(2), "triattn_bwd: q must be [B, L, L, H, D]");
  const c10::ScalarType st = q.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "triattn_bwd: unsupported dtype ", st);
  const int64_t B = q.size(0);
  const int64_t L = q.size(1);
  const int64_t H = q.size(3);
  const int64_t D = q.size(4);
  TORCH_CHECK(B >= 1 && L >= 1 && H >= 1 && H <= 32 && D >= 1 && D <= 64,
              "triattn_bwd: dimensions exceed Metal limits");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                  out.sizes() == q.sizes() && d_out.sizes() == q.sizes(),
              "triattn_bwd: q, k, v, out, d_out must share shape");
  TORCH_CHECK(k.scalar_type() == st && v.scalar_type() == st &&
                  out.scalar_type() == st && d_out.scalar_type() == st,
              "triattn_bwd: q, k, v, out, d_out must share dtype");
  TORCH_CHECK(lse.scalar_type() == c10::kFloat && lse.dim() == 4 &&
                  lse.size(0) == B && lse.size(1) == L && lse.size(2) == L && lse.size(3) == H,
              "triattn_bwd: lse must be float32 [B, L, L, H]");

  uint32_t flags = 0u;
  if (is_ending) flags |= AFM_METAL_TRIATTN_FLAG_ENDING;
  if (bias_bhlh) flags |= AFM_METAL_TRIATTN_FLAG_BIAS_BHLH;
  if (bias_transpose) flags |= AFM_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE;
  if (pb.has_value()) {
    TORCH_CHECK(pb->scalar_type() == st && pb->dim() == 4, "triattn_bwd: pair_bias dtype/rank mismatch");
    if (bias_bhlh) {
      TORCH_CHECK(pb->size(0) == B && pb->size(1) == H && pb->size(2) == L && pb->size(3) == L,
                  "triattn_bwd: pair_bias (bias_bhlh=true) must be [B, H, L, L]");
    } else {
      TORCH_CHECK(pb->size(0) == B && pb->size(1) == L && pb->size(2) == L && pb->size(3) == H,
                  "triattn_bwd: pair_bias must be [B, L, L, H]");
    }
    flags |= AFM_METAL_TRIATTN_FLAG_HAS_BIAS;
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == L && msk->size(2) == L,
                "triattn_bwd: mask must be float32 [B, L, L]");
    flags |= AFM_METAL_TRIATTN_FLAG_HAS_MASK;
  }
  if (gt.has_value()) {
    TORCH_CHECK(gt->scalar_type() == st && gt->sizes() == q.sizes(),
                "triattn_bwd: gate must match q shape and dtype");
    flags |= AFM_METAL_TRIATTN_FLAG_HAS_GATE;
  }

  const bool w_db = need_dbias && pb.has_value();
  const bool w_dg = need_dgate && gt.has_value();
  at::Tensor dq = need_dq ? at::empty(q.sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor dk = need_dk ? at::empty(k.sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor dv = need_dv ? at::empty(v.sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor db = w_db ? at::empty(pb->sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor dg = w_dg ? at::empty(gt->sizes(), q.options()) : at::empty({0}, q.options());

  if (!need_dq && !need_dk && !need_dv && !w_db && !w_dg) {
    return std::make_tuple(dq, dk, dv, db, dg);
  }

  const uint64_t eb = static_cast<uint64_t>(q.element_size());
  AfmMetalTriAttnBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "triattn_bwd", "B");
  desc.L = checked_u32(L, "triattn_bwd", "L");
  desc.H = checked_u32(H, "triattn_bwd", "H");
  desc.D = checked_u32(D, "triattn_bwd", "D");
  desc.scale = static_cast<float>(scale);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.pair_bias = opt_span_from_tensor(pb, eb);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.gate = opt_span_from_tensor(gt, eb);
  desc.out = span_from_tensor(out, eb);
  desc.lse = span_from_tensor(lse, 4u);
  desc.d_out = span_from_tensor(d_out, eb);
  desc.d_q = need_dq ? span_from_tensor(dq, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_k = need_dk ? span_from_tensor(dk, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_v = need_dv ? span_from_tensor(dv, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_pair_bias = w_db ? span_from_tensor(db, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_gate = w_dg ? span_from_tensor(dg, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_triattn_bwd_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "triattn_bwd: scratch planning failed: ", afm_metal_bwd_last_error_v1());
  at::Tensor scratch = alloc_mps_scratch_aligned256(ws_bytes, q, "triattn_bwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_triattn_bwd_v1(enc, &desc); },
      &afm_metal_bwd_last_error_v1);
  return std::make_tuple(dq, dk, dv, db, dg);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_single_apb_bwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const at::Tensor& out_in,
    const at::Tensor& lse_in,
    const at::Tensor& d_out_in,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& seq_mask_opt,
    const std::optional<at::Tensor>& gate_opt,
    bool bias_bhlh,
    double scale,
    bool need_dq,
    bool need_dk,
    bool need_dv,
    bool need_dbias,
    bool need_dgate) {
  TORCH_CHECK(std::isfinite(scale), "single_apb_bwd: scale must be finite");
  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  at::Tensor out = ensure_mps_contig(out_in);
  at::Tensor lse = ensure_mps_contig(lse_in);
  at::Tensor d_out = ensure_mps_contig(d_out_in);
  auto pb = ensure_opt_nonempty_mps_contig(pair_bias_opt);
  auto sm = ensure_opt_nonempty_mps_contig(seq_mask_opt);
  auto gt = ensure_opt_nonempty_mps_contig(gate_opt);

  TORCH_CHECK(q.dim() == 4, "single_apb_bwd: q must be [B, L, H, D]");
  const c10::ScalarType st = q.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "single_apb_bwd: unsupported dtype ", st);
  const int64_t B = q.size(0);
  const int64_t L = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  TORCH_CHECK(B >= 1 && L >= 1 && H >= 1 && H <= 32 && D >= 1 && D <= 128,
              "single_apb_bwd: dimensions exceed Metal limits");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                  out.sizes() == q.sizes() && d_out.sizes() == q.sizes(),
              "single_apb_bwd: q, k, v, out, d_out must share shape");
  TORCH_CHECK(k.scalar_type() == st && v.scalar_type() == st &&
                  out.scalar_type() == st && d_out.scalar_type() == st,
              "single_apb_bwd: q, k, v, out, d_out must share dtype");
  TORCH_CHECK(lse.scalar_type() == c10::kFloat && lse.dim() == 3 &&
                  lse.size(0) == B && lse.size(1) == L && lse.size(2) == H,
              "single_apb_bwd: lse must be float32 [B, L, H]");

  uint32_t flags = 0u;
  if (bias_bhlh) flags |= AFM_METAL_SAPB_FLAG_BIAS_BHLH;
  if (pb.has_value()) {
    TORCH_CHECK(pb->scalar_type() == st && pb->dim() == 4, "single_apb_bwd: pair_bias dtype/rank mismatch");
    if (bias_bhlh) {
      TORCH_CHECK(pb->size(0) == B && pb->size(1) == H && pb->size(2) == L && pb->size(3) == L,
                  "single_apb_bwd: pair_bias (bias_bhlh=true) must be [B, H, L, L]");
    } else {
      TORCH_CHECK(pb->size(0) == B && pb->size(1) == L && pb->size(2) == L && pb->size(3) == H,
                  "single_apb_bwd: pair_bias must be [B, L, L, H]");
    }
    flags |= AFM_METAL_SAPB_FLAG_HAS_BIAS;
  }
  if (sm.has_value()) {
    TORCH_CHECK(sm->scalar_type() == c10::kFloat && sm->dim() == 2 &&
                    sm->size(0) == B && sm->size(1) == L,
                "single_apb_bwd: seq_mask must be float32 [B, L]");
    flags |= AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK;
  }
  if (gt.has_value()) {
    TORCH_CHECK(gt->scalar_type() == st && gt->sizes() == q.sizes(),
                "single_apb_bwd: gate must match q shape and dtype");
    flags |= AFM_METAL_SAPB_FLAG_HAS_GATE;
  }

  const bool w_db = need_dbias && pb.has_value();
  const bool w_dg = need_dgate && gt.has_value();
  at::Tensor dq = need_dq ? at::empty(q.sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor dk = need_dk ? at::empty(k.sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor dv = need_dv ? at::empty(v.sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor db = w_db ? at::empty(pb->sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor dg = w_dg ? at::empty(gt->sizes(), q.options()) : at::empty({0}, q.options());

  if (!need_dq && !need_dk && !need_dv && !w_db && !w_dg) {
    return std::make_tuple(dq, dk, dv, db, dg);
  }

  const uint64_t eb = static_cast<uint64_t>(q.element_size());
  AfmMetalSingleApbBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "single_apb_bwd", "B");
  desc.L = checked_u32(L, "single_apb_bwd", "L");
  desc.H = checked_u32(H, "single_apb_bwd", "H");
  desc.D = checked_u32(D, "single_apb_bwd", "D");
  desc.scale = static_cast<float>(scale);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.pair_bias = opt_span_from_tensor(pb, eb);
  desc.seq_mask = opt_span_from_tensor(sm, 4u);
  desc.gate = opt_span_from_tensor(gt, eb);
  desc.out = span_from_tensor(out, eb);
  desc.lse = span_from_tensor(lse, 4u);
  desc.d_out = span_from_tensor(d_out, eb);
  desc.d_q = need_dq ? span_from_tensor(dq, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_k = need_dk ? span_from_tensor(dk, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_v = need_dv ? span_from_tensor(dv, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_pair_bias = w_db ? span_from_tensor(db, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_gate = w_dg ? span_from_tensor(dg, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_single_apb_bwd_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "single_apb_bwd: scratch planning failed: ", afm_metal_bwd_last_error_v1());
  at::Tensor scratch = alloc_mps_scratch_aligned256(ws_bytes, q, "single_apb_bwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_single_apb_bwd_v1(enc, &desc); },
      &afm_metal_bwd_last_error_v1);
  return std::make_tuple(dq, dk, dv, db, dg);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
op_pair_swiglu_bwd(
    const at::Tensor& x_in,
    const at::Tensor& w_gate_in,
    const at::Tensor& w_val_in,
    const at::Tensor& w_down_in,
    const std::optional<at::Tensor>& ln_g_opt,
    const std::optional<at::Tensor>& ln_b_opt,
    const at::Tensor& d_out_in,
    double eps,
    bool has_ln,
    bool has_ln_bias,
    bool need_dx,
    bool need_dwg,
    bool need_dwv,
    bool need_dwd,
    bool need_dbd,
    bool need_dlng,
    bool need_dlnb) {
  TORCH_CHECK(std::isfinite(eps), "pair_swiglu_bwd: eps must be finite");
  TORCH_CHECK(!has_ln_bias || has_ln, "pair_swiglu_bwd: has_ln_bias requires has_ln");
  at::Tensor x = ensure_mps_contig(x_in);
  at::Tensor wg = ensure_mps_contig(w_gate_in);
  at::Tensor wv = ensure_mps_contig(w_val_in);
  at::Tensor wd = ensure_mps_contig(w_down_in);
  at::Tensor d_out = ensure_mps_contig(d_out_in);
  auto lg = ensure_opt_nonempty_mps_contig(ln_g_opt);
  auto lb = ensure_opt_nonempty_mps_contig(ln_b_opt);

  TORCH_CHECK(x.dim() >= 2 && d_out.sizes() == x.sizes(), "pair_swiglu_bwd: x and d_out shape mismatch");
  const c10::ScalarType st = x.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "pair_swiglu_bwd: unsupported dtype ", st);
  const int64_t C = x.size(-1);
  TORCH_CHECK(C >= 1 && C <= AFM_METAL_PSWIGLU_MAX_C, "pair_swiglu_bwd: C out of bounds");
  const int64_t M = x.numel() / C;
  const int64_t H = wg.size(0);
  TORCH_CHECK(M >= 1 && H >= 1 && H <= AFM_METAL_PSWIGLU_MAX_H, "pair_swiglu_bwd: M/H out of bounds");
  TORCH_CHECK(wg.dim() == 2 && wg.size(1) == C && wv.sizes() == wg.sizes() &&
                  wd.dim() == 2 && wd.size(0) == C && wd.size(1) == H,
              "pair_swiglu_bwd: weight shape mismatch");
  TORCH_CHECK(wg.scalar_type() == st && wv.scalar_type() == st &&
                  wd.scalar_type() == st && d_out.scalar_type() == st,
              "pair_swiglu_bwd: x, weights, and d_out must share dtype");

  uint32_t flags = 0u;
  if (has_ln) {
    TORCH_CHECK(lg.has_value() && lg->scalar_type() == c10::kFloat && lg->dim() == 1 && lg->size(0) == C,
                "pair_swiglu_bwd: ln_g must be float32 [C] when has_ln is true");
    flags |= AFM_METAL_PSWIGLU_FLAG_HAS_LN;
    if (has_ln_bias) {
      TORCH_CHECK(lb.has_value() && lb->scalar_type() == c10::kFloat && lb->dim() == 1 && lb->size(0) == C,
                  "pair_swiglu_bwd: ln_b must be float32 [C] when has_ln_bias is true");
      flags |= AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS;
    }
  }
  if (need_dbd) flags |= AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN;
  const bool w_dlng = need_dlng && has_ln;
  const bool w_dlnb = need_dlnb && has_ln_bias;

  auto f32_opts = x.options().dtype(c10::kFloat);
  at::Tensor dx = need_dx ? at::empty(x.sizes(), x.options()) : at::empty({0}, x.options());
  at::Tensor dwg = need_dwg ? at::empty(wg.sizes(), x.options()) : at::empty({0}, x.options());
  at::Tensor dwv = need_dwv ? at::empty(wv.sizes(), x.options()) : at::empty({0}, x.options());
  at::Tensor dwd = need_dwd ? at::empty(wd.sizes(), x.options()) : at::empty({0}, x.options());
  at::Tensor dbd = need_dbd ? at::empty({C}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor dlng = w_dlng ? at::empty({C}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor dlnb = w_dlnb ? at::empty({C}, f32_opts) : at::empty({0}, f32_opts);

  if (!need_dx && !need_dwg && !need_dwv && !need_dwd && !need_dbd && !w_dlng && !w_dlnb) {
    return std::make_tuple(dx, dwg, dwv, dwd, dbd, dlng, dlnb);
  }

  const uint64_t eb = static_cast<uint64_t>(x.element_size());
  AfmMetalPairSwigluBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.M = checked_u32(M, "pair_swiglu_bwd", "M");
  desc.C = checked_u32(C, "pair_swiglu_bwd", "C");
  desc.H = checked_u32(H, "pair_swiglu_bwd", "H");
  desc.chunk_m = 0u;
  desc.eps = static_cast<float>(eps);
  desc.x = span_from_tensor(x, eb);
  desc.ln_g = has_ln ? opt_span_from_tensor(lg, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.ln_b = has_ln_bias ? opt_span_from_tensor(lb, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.w_gate = span_from_tensor(wg, eb);
  desc.w_val = span_from_tensor(wv, eb);
  desc.w_down = span_from_tensor(wd, eb);
  desc.d_out = span_from_tensor(d_out, eb);
  desc.d_x = need_dx ? span_from_tensor(dx, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_gate = need_dwg ? span_from_tensor(dwg, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_val = need_dwv ? span_from_tensor(dwv, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_down = need_dwd ? span_from_tensor(dwd, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_b_down = need_dbd ? span_from_tensor(dbd, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_ln_g = w_dlng ? span_from_tensor(dlng, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_ln_b = w_dlnb ? span_from_tensor(dlnb, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_pair_swiglu_bwd_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "pair_swiglu_bwd: scratch planning failed: ", afm_metal_bwd_last_error_v1());
  at::Tensor scratch = alloc_mps_scratch_aligned256(ws_bytes, x, "pair_swiglu_bwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_pair_swiglu_bwd_v1(enc, &desc); },
      &afm_metal_bwd_last_error_v1);
  return std::make_tuple(dx, dwg, dwv, dwd, dbd, dlng, dlnb);
}

std::vector<at::Tensor> op_trimul_bwd(
    const at::Tensor& z_in_arg,
    const std::optional<at::Tensor>& ln_in_g_opt,
    const std::optional<at::Tensor>& ln_in_b_opt,
    const at::Tensor& w_a_in,
    const at::Tensor& w_ga_in,
    const at::Tensor& w_b_in,
    const at::Tensor& w_gb_in,
    const std::optional<at::Tensor>& ln_out_g_opt,
    const std::optional<at::Tensor>& ln_out_b_opt,
    const at::Tensor& w_out_in,
    const at::Tensor& w_g_in,
    const std::optional<at::Tensor>& mask_opt,
    const at::Tensor& d_out_in,
    bool is_incoming,
    bool add_residual,
    double eps_in,
    double eps_out,
    bool need_dz,
    bool need_dweights) {
  TORCH_CHECK(std::isfinite(eps_in) && std::isfinite(eps_out),
              "trimul_bwd: eps_in and eps_out must be finite");
  at::Tensor z = ensure_mps_contig(z_in_arg);
  at::Tensor wa = ensure_mps_contig(w_a_in);
  at::Tensor wga = ensure_mps_contig(w_ga_in);
  at::Tensor wb = ensure_mps_contig(w_b_in);
  at::Tensor wgb = ensure_mps_contig(w_gb_in);
  at::Tensor wo = ensure_mps_contig(w_out_in);
  at::Tensor wg = ensure_mps_contig(w_g_in);
  at::Tensor d_out = ensure_mps_contig(d_out_in);
  auto lig = ensure_opt_nonempty_mps_contig(ln_in_g_opt);
  auto lib = ensure_opt_nonempty_mps_contig(ln_in_b_opt);
  auto log_ = ensure_opt_nonempty_mps_contig(ln_out_g_opt);
  auto lob = ensure_opt_nonempty_mps_contig(ln_out_b_opt);
  auto msk = ensure_opt_nonempty_mps_contig(mask_opt);

  TORCH_CHECK(z.dim() == 4 && z.size(1) == z.size(2) && d_out.sizes() == z.sizes(),
              "trimul_bwd: z and d_out must be [B, L, L, C]");
  const c10::ScalarType st = z.scalar_type();
  TORCH_CHECK(st == c10::kFloat || st == c10::kHalf || st == c10::kBFloat16,
              "trimul_bwd: unsupported dtype ", st);
  const int64_t B = z.size(0);
  const int64_t L = z.size(1);
  const int64_t C = z.size(3);
  const int64_t Cm = wa.size(0);
  TORCH_CHECK(B >= 1 && L >= 1 && C >= 1 && Cm >= 1, "trimul_bwd: dims must be > 0");
  TORCH_CHECK(wa.dim() == 2 && wa.size(1) == C && wga.sizes() == wa.sizes() &&
                  wb.sizes() == wa.sizes() && wgb.sizes() == wa.sizes() &&
                  wo.dim() == 2 && wo.size(0) == C && wo.size(1) == Cm &&
                  wg.dim() == 2 && wg.size(0) == C && wg.size(1) == C,
              "trimul_bwd: weight shape mismatch");
  TORCH_CHECK(wa.scalar_type() == st && wga.scalar_type() == st && wb.scalar_type() == st &&
                  wgb.scalar_type() == st && wo.scalar_type() == st && wg.scalar_type() == st &&
                  d_out.scalar_type() == st,
              "trimul_bwd: z, weights, and d_out must share dtype");

  uint32_t flags = 0u;
  if (is_incoming) flags |= AFM_METAL_TRIMUL_FULL_FLAG_INCOMING;
  if (add_residual) flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL;
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == L && msk->size(2) == L,
                "trimul_bwd: mask must be float32 [B, L, L]");
    flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK;
  }
  if (lig.has_value()) {
    TORCH_CHECK(lig->scalar_type() == c10::kFloat && lig->dim() == 1 && lig->size(0) == C,
                "trimul_bwd: ln_in_g must be float32 [C]");
    flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN;
    if (lib.has_value()) {
      TORCH_CHECK(lib->scalar_type() == c10::kFloat && lib->dim() == 1 && lib->size(0) == C,
                  "trimul_bwd: ln_in_b must be float32 [C]");
      flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS;
    }
  } else if (lib.has_value()) {
    TORCH_CHECK(false, "trimul_bwd: ln_in_b requires ln_in_g");
  }
  if (log_.has_value()) {
    TORCH_CHECK(log_->scalar_type() == c10::kFloat && log_->dim() == 1 && log_->size(0) == Cm,
                "trimul_bwd: ln_out_g must be float32 [Cm]");
    flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN;
    if (lob.has_value()) {
      TORCH_CHECK(lob->scalar_type() == c10::kFloat && lob->dim() == 1 && lob->size(0) == Cm,
                  "trimul_bwd: ln_out_b must be float32 [Cm]");
      flags |= AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS;
    }
  } else if (lob.has_value()) {
    TORCH_CHECK(false, "trimul_bwd: ln_out_b requires ln_out_g");
  }

  auto f32_opts = z.options().dtype(c10::kFloat);
  at::Tensor dz = need_dz ? at::empty(z.sizes(), z.options()) : at::empty({0}, z.options());
  at::Tensor d_lig = (need_dweights && lig.has_value()) ? at::empty({C}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_lib = (need_dweights && lib.has_value()) ? at::empty({C}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_wa = need_dweights ? at::empty(wa.sizes(), z.options()) : at::empty({0}, z.options());
  at::Tensor d_wga = need_dweights ? at::empty(wga.sizes(), z.options()) : at::empty({0}, z.options());
  at::Tensor d_wb = need_dweights ? at::empty(wb.sizes(), z.options()) : at::empty({0}, z.options());
  at::Tensor d_wgb = need_dweights ? at::empty(wgb.sizes(), z.options()) : at::empty({0}, z.options());
  at::Tensor d_log = (need_dweights && log_.has_value()) ? at::empty({Cm}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_lob = (need_dweights && lob.has_value()) ? at::empty({Cm}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_wo = need_dweights ? at::empty(wo.sizes(), z.options()) : at::empty({0}, z.options());
  at::Tensor d_wg = need_dweights ? at::empty(wg.sizes(), z.options()) : at::empty({0}, z.options());

  std::vector<at::Tensor> out_vec{
      dz, d_lig, d_lib, d_wa, d_wga, d_wb, d_wgb, d_log, d_lob, d_wo, d_wg};
  if (!need_dz && !need_dweights) {
    return out_vec;
  }

  const uint64_t eb = static_cast<uint64_t>(z.element_size());
  AfmMetalTriMulBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = scalar_type_to_afm_dtype(st);
  desc.flags = flags;
  desc.B = checked_u32(B, "trimul_bwd", "B");
  desc.L = checked_u32(L, "trimul_bwd", "L");
  desc.C = checked_u32(C, "trimul_bwd", "C");
  desc.Cm = checked_u32(Cm, "trimul_bwd", "Cm");
  desc.c_chunk = 0u;
  desc.eps_in = static_cast<float>(eps_in);
  desc.eps_out = static_cast<float>(eps_out);
  desc.z_in = span_from_tensor(z, eb);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.ln_in_g = opt_span_from_tensor(lig, 4u);
  desc.ln_in_b = opt_span_from_tensor(lib, 4u);
  desc.w_a = span_from_tensor(wa, eb);
  desc.w_ga = span_from_tensor(wga, eb);
  desc.w_b = span_from_tensor(wb, eb);
  desc.w_gb = span_from_tensor(wgb, eb);
  desc.ln_out_g = opt_span_from_tensor(log_, 4u);
  desc.ln_out_b = opt_span_from_tensor(lob, 4u);
  desc.w_out = span_from_tensor(wo, eb);
  desc.w_g = span_from_tensor(wg, eb);
  desc.d_out = span_from_tensor(d_out, eb);
  desc.d_z_in = need_dz ? span_from_tensor(dz, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_a = need_dweights ? span_from_tensor(d_wa, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_ga = need_dweights ? span_from_tensor(d_wga, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_b = need_dweights ? span_from_tensor(d_wb, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_gb = need_dweights ? span_from_tensor(d_wgb, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_out = need_dweights ? span_from_tensor(d_wo, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_w_g = need_dweights ? span_from_tensor(d_wg, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_ln_in_g = (need_dweights && lig.has_value()) ? span_from_tensor(d_lig, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_ln_in_b = (need_dweights && lib.has_value()) ? span_from_tensor(d_lib, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_ln_out_g = (need_dweights && log_.has_value()) ? span_from_tensor(d_log, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_ln_out_b = (need_dweights && lob.has_value()) ? span_from_tensor(d_lob, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_trimul_bwd_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u, "trimul_bwd: scratch planning failed: ", afm_metal_bwd_last_error_v1());
  at::Tensor scratch = alloc_mps_scratch_aligned256(ws_bytes, z, "trimul_bwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_trimul_bwd_v1(enc, &desc); },
      &afm_metal_bwd_last_error_v1);
  return out_vec;
}

// --- 4B: Strict IEEE-FP32 Flash-IPA v2 & StructureModule ---

AfmMetalIpaConfigV2 build_ipa_cfg_v2(
    const at::Tensor& q_s,
    int64_t N_qp,
    int64_t N_vp,
    int64_t C_z,
    uint32_t flags,
    double s_sc,
    double s_pt,
    double s_pr,
    double eps,
    const char* op_name) {
  TORCH_CHECK(std::isfinite(s_sc) && s_sc >= 0.0 &&
                  std::isfinite(s_pt) && s_pt >= 0.0 &&
                  std::isfinite(s_pr) && s_pr >= 0.0 &&
                  std::isfinite(eps) && eps >= 0.0,
              op_name, ": logit scales and eps must be finite and >= 0");
  const int64_t B = q_s.size(0);
  const int64_t N = q_s.size(1);
  const int64_t H = q_s.size(2);
  const int64_t C_h = q_s.size(3);
  TORCH_CHECK(B >= 1 && B <= 65535 && N >= 1 && N <= AFM_METAL_IPA_V2_MAX_N &&
                  H >= 1 && H <= AFM_METAL_IPA_V2_MAX_H &&
                  C_h >= 1 && C_h <= AFM_METAL_IPA_V2_MAX_CH &&
                  N_qp >= 0 && N_qp <= AFM_METAL_IPA_V2_MAX_NQP &&
                  N_vp >= 0 && N_vp <= AFM_METAL_IPA_V2_MAX_NVP &&
                  C_z >= 0 && C_z <= AFM_METAL_IPA_V2_MAX_CZ,
              op_name, ": dimensions out of Metal IPA v2 bounds");
  AfmMetalIpaConfigV2 cfg{};
  cfg.struct_bytes = sizeof(cfg);
  cfg.version = AFM_METAL_VERSION;
  cfg.B = checked_u32(B, op_name, "B");
  cfg.N = checked_u32(N, op_name, "N");
  cfg.H = checked_u32(H, op_name, "H");
  cfg.C_h = checked_u32(C_h, op_name, "C_h");
  cfg.N_qp = checked_u32(N_qp, op_name, "N_qp");
  cfg.N_vp = checked_u32(N_vp, op_name, "N_vp");
  cfg.C_z = checked_u32(C_z, op_name, "C_z");
  cfg.flags = flags;
  cfg.logit_scale_scalar = static_cast<float>(s_sc);
  cfg.logit_scale_point = static_cast<float>(s_pt);
  cfg.logit_scale_pair = static_cast<float>(s_pr);
  cfg.eps = static_cast<float>(eps);
  return cfg;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_ipa_fwd_v2(
    const at::Tensor& q_s_in,
    const at::Tensor& k_s_in,
    const at::Tensor& v_s_in,
    const std::optional<at::Tensor>& q_pts_opt,
    const std::optional<at::Tensor>& k_pts_opt,
    const std::optional<at::Tensor>& v_pts_opt,
    const std::optional<at::Tensor>& rot_opt,
    const std::optional<at::Tensor>& trans_opt,
    const std::optional<at::Tensor>& head_w_opt,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& z_opt,
    const std::optional<at::Tensor>& mask_opt,
    int64_t flags_in,
    double s_sc,
    double s_pt,
    double s_pr,
    double eps,
    bool write_lse) {
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_IPA_V2_FLAG_VALID_MASK, "ipa_fwd_v2");
  const bool bf16_io = (flags & AFM_METAL_IPA_V2_FLAG_BF16_IO) != 0u;
  const c10::ScalarType s_st = bf16_io ? c10::kBFloat16 : c10::kFloat;
  const uint64_t s_eb = bf16_io ? 2u : 4u;

  at::Tensor q_s = ensure_mps_contig(q_s_in);
  at::Tensor k_s = ensure_mps_contig(k_s_in);
  at::Tensor v_s = ensure_mps_contig(v_s_in);
  auto q_pts = ensure_opt_nonempty_mps_contig(q_pts_opt);
  auto k_pts = ensure_opt_nonempty_mps_contig(k_pts_opt);
  auto v_pts = ensure_opt_nonempty_mps_contig(v_pts_opt);
  auto rot = ensure_opt_nonempty_mps_contig(rot_opt);
  auto trans = ensure_opt_nonempty_mps_contig(trans_opt);
  auto hw = ensure_opt_nonempty_mps_contig(head_w_opt);
  auto pb = ensure_opt_nonempty_mps_contig(pair_bias_opt);
  auto z = ensure_opt_nonempty_mps_contig(z_opt);
  auto msk = ensure_opt_nonempty_mps_contig(mask_opt);

  TORCH_CHECK(q_s.dim() == 4 && k_s.sizes() == q_s.sizes() && v_s.sizes() == q_s.sizes(),
              "ipa_fwd_v2: q_s, k_s, v_s must be [B, N, H, C_h]");
  TORCH_CHECK(q_s.scalar_type() == s_st && k_s.scalar_type() == s_st && v_s.scalar_type() == s_st,
              "ipa_fwd_v2: scalar tensor dtypes must match BF16_IO flag");
  const int64_t B = q_s.size(0);
  const int64_t N = q_s.size(1);
  const int64_t H = q_s.size(2);
  const int64_t C_h = q_s.size(3);
  const int64_t N_qp = q_pts.has_value() ? q_pts->size(3) : 0;
  const int64_t N_vp = v_pts.has_value() ? v_pts->size(3) : 0;
  const int64_t C_z = z.has_value() ? z->size(3) : 0;

  if (N_qp > 0) {
    TORCH_CHECK(q_pts->dim() == 5 && q_pts->scalar_type() == c10::kFloat &&
                    q_pts->size(0) == B && q_pts->size(1) == N && q_pts->size(2) == H && q_pts->size(4) == 3,
                "ipa_fwd_v2: q_pts must be float32 [B, N, H, N_qp, 3]");
    TORCH_CHECK(k_pts.has_value() && k_pts->scalar_type() == c10::kFloat && k_pts->sizes() == q_pts->sizes(),
                "ipa_fwd_v2: k_pts must match q_pts shape and be float32");
    TORCH_CHECK(hw.has_value() && hw->scalar_type() == c10::kFloat && hw->dim() == 1 && hw->size(0) == H,
                "ipa_fwd_v2: head_w must be float32 [H]");
  }
  if (N_vp > 0) {
    TORCH_CHECK(v_pts->dim() == 5 && v_pts->scalar_type() == c10::kFloat &&
                    v_pts->size(0) == B && v_pts->size(1) == N && v_pts->size(2) == H && v_pts->size(4) == 3,
                "ipa_fwd_v2: v_pts must be float32 [B, N, H, N_vp, 3]");
  }
  if (N_qp > 0 || N_vp > 0) {
    TORCH_CHECK(rot.has_value() && rot->scalar_type() == c10::kFloat && rot->dim() == 4 &&
                    rot->size(0) == B && rot->size(1) == N && rot->size(2) == 3 && rot->size(3) == 3,
                "ipa_fwd_v2: rot must be float32 [B, N, 3, 3]");
    TORCH_CHECK(trans.has_value() && trans->scalar_type() == c10::kFloat && trans->dim() == 3 &&
                    trans->size(0) == B && trans->size(1) == N && trans->size(2) == 3,
                "ipa_fwd_v2: trans must be float32 [B, N, 3]");
  }
  if (pb.has_value()) {
    TORCH_CHECK(pb->scalar_type() == s_st && pb->dim() == 4 &&
                    pb->size(0) == B && pb->size(1) == N && pb->size(2) == N && pb->size(3) == H,
                "ipa_fwd_v2: pair_bias must be [B, N, N, H] matching BF16_IO");
    flags |= AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS;
  } else {
    TORCH_CHECK((flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS) == 0u,
                "ipa_fwd_v2: HAS_PAIR_BIAS set but pair_bias is missing");
  }
  if (z.has_value() && C_z > 0) {
    TORCH_CHECK(z->scalar_type() == s_st && z->dim() == 4 &&
                    z->size(0) == B && z->size(1) == N && z->size(2) == N,
                "ipa_fwd_v2: z must be [B, N, N, C_z] matching BF16_IO");
    flags |= AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL;
  } else {
    TORCH_CHECK((flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL) == 0u,
                "ipa_fwd_v2: HAS_PAIR_VAL set but z is missing");
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 2 &&
                    msk->size(0) == B && msk->size(1) == N,
                "ipa_fwd_v2: mask must be float32 [B, N]");
    flags |= AFM_METAL_IPA_V2_FLAG_HAS_MASK;
  } else {
    TORCH_CHECK((flags & AFM_METAL_IPA_V2_FLAG_HAS_MASK) == 0u,
                "ipa_fwd_v2: HAS_MASK set but mask is missing");
  }

  AfmMetalIpaConfigV2 cfg = build_ipa_cfg_v2(q_s, N_qp, N_vp, C_z, flags, s_sc, s_pt, s_pr, eps, "ipa_fwd_v2");
  AfmMetalIpaSizesV2 sizes{};
  sizes.struct_bytes = sizeof(sizes);
  AfmMetalStatusV1 sz_st = afm_metal_ipa_sizes_v2(&cfg, &sizes);
  TORCH_CHECK(sz_st == AFM_METAL_OK, "ipa_fwd_v2: afm_metal_ipa_sizes_v2 failed: ", afm_metal_ipa_sm_last_error_v1());

  auto f32_opts = q_s.options().dtype(c10::kFloat);
  at::Tensor out_s = at::empty({B, N, H, C_h}, q_s.options());
  at::Tensor out_pl = (N_vp > 0) ? at::empty({B, N, H, N_vp, 3}, f32_opts) : at::empty({B, N, H, 0, 3}, f32_opts);
  at::Tensor out_pn = (N_vp > 0) ? at::empty({B, N, H, N_vp}, f32_opts) : at::empty({B, N, H, 0}, f32_opts);
  at::Tensor out_z = (C_z > 0) ? at::empty({B, N, H, C_z}, q_s.options()) : at::empty({0}, q_s.options());
  at::Tensor lse = write_lse ? at::empty({B, H, N}, f32_opts) : at::empty({0}, f32_opts);

  AfmMetalIpaFwdDescV2 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.cfg = cfg;
  desc.q_scalar = span_from_tensor(q_s, s_eb);
  desc.k_scalar = span_from_tensor(k_s, s_eb);
  desc.v_scalar = span_from_tensor(v_s, s_eb);
  desc.q_pts = (N_qp > 0) ? opt_span_from_tensor(q_pts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.k_pts = (N_qp > 0) ? opt_span_from_tensor(k_pts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.v_pts = (N_vp > 0) ? opt_span_from_tensor(v_pts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.rot = (N_qp > 0 || N_vp > 0) ? opt_span_from_tensor(rot, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.trans = (N_qp > 0 || N_vp > 0) ? opt_span_from_tensor(trans, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.head_weights = (N_qp > 0) ? opt_span_from_tensor(hw, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.pair_bias = opt_span_from_tensor(pb, s_eb);
  desc.z = (C_z > 0) ? opt_span_from_tensor(z, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.out_scalar = span_from_tensor(out_s, s_eb);
  desc.out_pts_local = (N_vp > 0) ? span_from_tensor(out_pl, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.out_pts_norm = (N_vp > 0) ? span_from_tensor(out_pn, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.out_pair = (C_z > 0) ? span_from_tensor(out_z, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.lse = write_lse ? span_from_tensor(lse, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  at::Tensor ws = alloc_mps_scratch_aligned256(sizes.fwd_ws_bytes, q_s, "ipa_fwd_v2", desc.ws);
  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_ipa_fwd_v2(enc, &desc); },
      &afm_metal_ipa_sm_last_error_v1);
  return std::make_tuple(out_s, out_pl, out_pn, out_z, lse);
}

std::vector<at::Tensor> op_ipa_bwd_v2(
    const at::Tensor& q_s_in,
    const at::Tensor& k_s_in,
    const at::Tensor& v_s_in,
    const std::optional<at::Tensor>& q_pts_opt,
    const std::optional<at::Tensor>& k_pts_opt,
    const std::optional<at::Tensor>& v_pts_opt,
    const std::optional<at::Tensor>& rot_opt,
    const std::optional<at::Tensor>& trans_opt,
    const std::optional<at::Tensor>& head_w_opt,
    const std::optional<at::Tensor>& pair_bias_opt,
    const std::optional<at::Tensor>& z_opt,
    const std::optional<at::Tensor>& mask_opt,
    const std::optional<at::Tensor>& out_s_opt,
    const std::optional<at::Tensor>& out_pts_l_opt,
    const std::optional<at::Tensor>& out_pts_n_opt,
    const at::Tensor& lse_in,
    const std::optional<at::Tensor>& d_out_s_opt,
    const std::optional<at::Tensor>& d_out_pts_l_opt,
    const std::optional<at::Tensor>& d_out_pts_n_opt,
    const std::optional<at::Tensor>& d_out_z_opt,
    int64_t flags_in,
    double s_sc,
    double s_pt,
    double s_pr,
    double eps,
    int64_t need_mask_i64) {
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_IPA_V2_FLAG_VALID_MASK, "ipa_bwd_v2");
  const bool bf16_io = (flags & AFM_METAL_IPA_V2_FLAG_BF16_IO) != 0u;
  const c10::ScalarType s_st = bf16_io ? c10::kBFloat16 : c10::kFloat;
  const uint64_t s_eb = bf16_io ? 2u : 4u;
  const uint32_t need = static_cast<uint32_t>(need_mask_i64 & 0x7FFll);

  at::Tensor q_s = ensure_mps_contig(q_s_in);
  at::Tensor k_s = ensure_mps_contig(k_s_in);
  at::Tensor v_s = ensure_mps_contig(v_s_in);
  at::Tensor lse = ensure_mps_contig(lse_in);
  auto q_pts = ensure_opt_nonempty_mps_contig(q_pts_opt);
  auto k_pts = ensure_opt_nonempty_mps_contig(k_pts_opt);
  auto v_pts = ensure_opt_nonempty_mps_contig(v_pts_opt);
  auto rot = ensure_opt_nonempty_mps_contig(rot_opt);
  auto trans = ensure_opt_nonempty_mps_contig(trans_opt);
  auto hw = ensure_opt_nonempty_mps_contig(head_w_opt);
  auto pb = ensure_opt_nonempty_mps_contig(pair_bias_opt);
  auto z = ensure_opt_nonempty_mps_contig(z_opt);
  auto msk = ensure_opt_nonempty_mps_contig(mask_opt);
  auto out_s = ensure_opt_nonempty_mps_contig(out_s_opt);
  auto out_pl = ensure_opt_nonempty_mps_contig(out_pts_l_opt);
  auto out_pn = ensure_opt_nonempty_mps_contig(out_pts_n_opt);
  auto d_os = ensure_opt_nonempty_mps_contig(d_out_s_opt);
  auto d_opl = ensure_opt_nonempty_mps_contig(d_out_pts_l_opt);
  auto d_opn = ensure_opt_nonempty_mps_contig(d_out_pts_n_opt);
  auto d_oz = ensure_opt_nonempty_mps_contig(d_out_z_opt);

  TORCH_CHECK(q_s.dim() == 4 && k_s.sizes() == q_s.sizes() && v_s.sizes() == q_s.sizes(),
              "ipa_bwd_v2: q_s, k_s, v_s must be [B, N, H, C_h]");
  TORCH_CHECK(q_s.scalar_type() == s_st && k_s.scalar_type() == s_st && v_s.scalar_type() == s_st,
              "ipa_bwd_v2: scalar tensor dtypes must match BF16_IO flag");
  const int64_t B = q_s.size(0);
  const int64_t N = q_s.size(1);
  const int64_t H = q_s.size(2);
  const int64_t C_h = q_s.size(3);
  int64_t N_qp = 0;
  if (q_pts.has_value()) {
    TORCH_CHECK(q_pts->dim() == 5 && q_pts->scalar_type() == c10::kFloat &&
                    q_pts->size(0) == B && q_pts->size(1) == N &&
                    q_pts->size(2) == H && q_pts->size(4) == 3,
                "ipa_bwd_v2: q_pts must be float32 [B, N, H, N_qp, 3]");
    N_qp = q_pts->size(3);
  }
  if (N_qp > 0) {
    TORCH_CHECK(k_pts.has_value() && k_pts->scalar_type() == c10::kFloat &&
                    k_pts->sizes() == q_pts->sizes(),
                "ipa_bwd_v2: k_pts must match q_pts shape and be float32");
    TORCH_CHECK(hw.has_value() && hw->scalar_type() == c10::kFloat &&
                    hw->dim() == 1 && hw->size(0) == H,
                "ipa_bwd_v2: head_w must be float32 [H]");
  }
  int64_t N_vp = 0;
  if (v_pts.has_value()) {
    TORCH_CHECK(v_pts->dim() == 5 && v_pts->scalar_type() == c10::kFloat &&
                    v_pts->size(0) == B && v_pts->size(1) == N &&
                    v_pts->size(2) == H && v_pts->size(4) == 3,
                "ipa_bwd_v2: v_pts must be float32 [B, N, H, N_vp, 3]");
    N_vp = v_pts->size(3);
  }
  if (N_qp > 0 || N_vp > 0) {
    TORCH_CHECK(rot.has_value() && rot->scalar_type() == c10::kFloat && rot->dim() == 4 &&
                    rot->size(0) == B && rot->size(1) == N &&
                    rot->size(2) == 3 && rot->size(3) == 3,
                "ipa_bwd_v2: rot must be float32 [B, N, 3, 3]");
    TORCH_CHECK(trans.has_value() && trans->scalar_type() == c10::kFloat && trans->dim() == 3 &&
                    trans->size(0) == B && trans->size(1) == N && trans->size(2) == 3,
                "ipa_bwd_v2: trans must be float32 [B, N, 3]");
  }
  int64_t C_z = 0;
  if (z.has_value()) {
    TORCH_CHECK(z->scalar_type() == s_st && z->dim() == 4 &&
                    z->size(0) == B && z->size(1) == N && z->size(2) == N,
                "ipa_bwd_v2: z shape/dtype mismatch");
    C_z = z->size(3);
  }
  TORCH_CHECK(lse.scalar_type() == c10::kFloat && lse.dim() == 3 &&
                  lse.size(0) == B && lse.size(1) == H && lse.size(2) == N,
              "ipa_bwd_v2: lse must be float32 [B, H, N]");
  if (pb.has_value()) {
    TORCH_CHECK(pb->scalar_type() == s_st && pb->dim() == 4 &&
                    pb->size(0) == B && pb->size(1) == N && pb->size(2) == N && pb->size(3) == H,
                "ipa_bwd_v2: pair_bias shape/dtype mismatch");
    flags |= AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS;
  } else {
    TORCH_CHECK((flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS) == 0u,
                "ipa_bwd_v2: HAS_PAIR_BIAS set without pair_bias");
  }
  if (C_z > 0) {
    flags |= AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL;
  } else {
    TORCH_CHECK((flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL) == 0u,
                "ipa_bwd_v2: HAS_PAIR_VAL set without z");
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 2 &&
                    msk->size(0) == B && msk->size(1) == N,
                "ipa_bwd_v2: mask must be float32 [B, N]");
    flags |= AFM_METAL_IPA_V2_FLAG_HAS_MASK;
  } else {
    TORCH_CHECK((flags & AFM_METAL_IPA_V2_FLAG_HAS_MASK) == 0u,
                "ipa_bwd_v2: HAS_MASK set without mask");
  }
  if (out_s.has_value()) {
    TORCH_CHECK(out_s->scalar_type() == s_st && out_s->dim() == 4 &&
                    out_s->size(0) == B && out_s->size(1) == N &&
                    out_s->size(2) == H && out_s->size(3) == C_h,
                "ipa_bwd_v2: out_s shape/dtype mismatch");
  }
  if (d_os.has_value()) {
    TORCH_CHECK(d_os->scalar_type() == s_st && d_os->dim() == 4 &&
                    d_os->size(0) == B && d_os->size(1) == N &&
                    d_os->size(2) == H && d_os->size(3) == C_h,
                "ipa_bwd_v2: d_out_s shape/dtype mismatch");
  }
  if (N_vp > 0) {
    if (out_pl.has_value()) {
      TORCH_CHECK(out_pl->scalar_type() == c10::kFloat && out_pl->dim() == 5 &&
                      out_pl->size(0) == B && out_pl->size(1) == N &&
                      out_pl->size(2) == H && out_pl->size(3) == N_vp && out_pl->size(4) == 3,
                  "ipa_bwd_v2: out_pts_l must be float32 [B, N, H, N_vp, 3]");
    }
    if (out_pn.has_value()) {
      TORCH_CHECK(out_pn->scalar_type() == c10::kFloat && out_pn->dim() == 4 &&
                      out_pn->size(0) == B && out_pn->size(1) == N &&
                      out_pn->size(2) == H && out_pn->size(3) == N_vp,
                  "ipa_bwd_v2: out_pts_n must be float32 [B, N, H, N_vp]");
    }
    if (d_opl.has_value()) {
      TORCH_CHECK(d_opl->scalar_type() == c10::kFloat && d_opl->dim() == 5 &&
                      d_opl->size(0) == B && d_opl->size(1) == N &&
                      d_opl->size(2) == H && d_opl->size(3) == N_vp && d_opl->size(4) == 3,
                  "ipa_bwd_v2: d_out_pts_l must be float32 [B, N, H, N_vp, 3]");
    }
    if (d_opn.has_value()) {
      TORCH_CHECK(d_opn->scalar_type() == c10::kFloat && d_opn->dim() == 4 &&
                      d_opn->size(0) == B && d_opn->size(1) == N &&
                      d_opn->size(2) == H && d_opn->size(3) == N_vp,
                  "ipa_bwd_v2: d_out_pts_n must be float32 [B, N, H, N_vp]");
      TORCH_CHECK(out_pl.has_value(),
                  "ipa_bwd_v2: out_pts_l required when N_vp > 0 and d_out_pts_n provided");
    }
  }
  if (C_z > 0 && d_oz.has_value()) {
    TORCH_CHECK(d_oz->scalar_type() == s_st && d_oz->dim() == 4 &&
                    d_oz->size(0) == B && d_oz->size(1) == N &&
                    d_oz->size(2) == H && d_oz->size(3) == C_z,
                "ipa_bwd_v2: d_out_z shape/dtype mismatch");
  }

  AfmMetalIpaConfigV2 cfg = build_ipa_cfg_v2(q_s, N_qp, N_vp, C_z, flags, s_sc, s_pt, s_pr, eps, "ipa_bwd_v2");
  AfmMetalIpaSizesV2 sizes{};
  sizes.struct_bytes = sizeof(sizes);
  AfmMetalStatusV1 sz_st = afm_metal_ipa_sizes_v2(&cfg, &sizes);
  TORCH_CHECK(sz_st == AFM_METAL_OK, "ipa_bwd_v2: afm_metal_ipa_sizes_v2 failed: ", afm_metal_ipa_sm_last_error_v1());

  const bool has_rt = (N_qp > 0 || N_vp > 0) && rot.has_value() && trans.has_value();
  auto f32_opts = q_s.options().dtype(c10::kFloat);
  const bool w_dqs = (need & (1u << 0)) != 0u;
  const bool w_dks = (need & (1u << 1)) != 0u;
  const bool w_dvs = (need & (1u << 2)) != 0u;
  const bool w_dqp = ((need & (1u << 3)) != 0u) && (N_qp > 0);
  const bool w_dkp = ((need & (1u << 4)) != 0u) && (N_qp > 0);
  const bool w_dvp = ((need & (1u << 5)) != 0u) && (N_vp > 0);
  const bool w_drot = ((need & (1u << 6)) != 0u) && has_rt;
  const bool w_dtr = ((need & (1u << 7)) != 0u) && has_rt;
  const bool w_dhw = ((need & (1u << 8)) != 0u) && (N_qp > 0);
  const bool w_dpb = ((need & (1u << 9)) != 0u) && pb.has_value();
  const bool w_dz = ((need & (1u << 10)) != 0u) && (C_z > 0);

  at::Tensor d_qs = w_dqs ? at::empty({B, N, H, C_h}, q_s.options()) : at::empty({0}, q_s.options());
  at::Tensor d_ks = w_dks ? at::empty({B, N, H, C_h}, q_s.options()) : at::empty({0}, q_s.options());
  at::Tensor d_vs = w_dvs ? at::empty({B, N, H, C_h}, q_s.options()) : at::empty({0}, q_s.options());
  at::Tensor d_qp = w_dqp ? at::empty({B, N, H, N_qp, 3}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_kp = w_dkp ? at::empty({B, N, H, N_qp, 3}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_vp = w_dvp ? at::empty({B, N, H, N_vp, 3}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_rot = w_drot ? at::empty({B, N, 3, 3}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_tr = w_dtr ? at::empty({B, N, 3}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_hw = w_dhw ? at::empty({H}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor d_pb = w_dpb ? at::empty({B, N, N, H}, q_s.options()) : at::empty({0}, q_s.options());
  at::Tensor d_z = w_dz ? at::empty({B, N, N, C_z}, q_s.options()) : at::empty({0}, q_s.options());

  std::vector<at::Tensor> out_vec{d_qs, d_ks, d_vs, d_qp, d_kp, d_vp, d_rot, d_tr, d_hw, d_pb, d_z};
  if (!(w_dqs || w_dks || w_dvs || w_dqp || w_dkp || w_dvp || w_drot || w_dtr || w_dhw || w_dpb || w_dz)) {
    return out_vec;
  }

  AfmMetalIpaBwdDescV2 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.cfg = cfg;
  desc.q_scalar = span_from_tensor(q_s, s_eb);
  desc.k_scalar = span_from_tensor(k_s, s_eb);
  desc.v_scalar = span_from_tensor(v_s, s_eb);
  desc.q_pts = (N_qp > 0) ? opt_span_from_tensor(q_pts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.k_pts = (N_qp > 0) ? opt_span_from_tensor(k_pts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.v_pts = (N_vp > 0) ? opt_span_from_tensor(v_pts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.rot = has_rt ? opt_span_from_tensor(rot, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.trans = has_rt ? opt_span_from_tensor(trans, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.head_weights = (N_qp > 0) ? opt_span_from_tensor(hw, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.pair_bias = opt_span_from_tensor(pb, s_eb);
  desc.z = (C_z > 0) ? opt_span_from_tensor(z, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.out_scalar = opt_span_from_tensor(out_s, s_eb);
  desc.out_pts_local = (N_vp > 0) ? opt_span_from_tensor(out_pl, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.out_pts_norm = (N_vp > 0) ? opt_span_from_tensor(out_pn, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.lse = span_from_tensor(lse, 4u);
  desc.d_out_scalar = opt_span_from_tensor(d_os, s_eb);
  desc.d_out_pts_local = (N_vp > 0) ? opt_span_from_tensor(d_opl, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_out_pts_norm = (N_vp > 0) ? opt_span_from_tensor(d_opn, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_out_pair = (C_z > 0) ? opt_span_from_tensor(d_oz, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_q_scalar = w_dqs ? span_from_tensor(d_qs, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_k_scalar = w_dks ? span_from_tensor(d_ks, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_v_scalar = w_dvs ? span_from_tensor(d_vs, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_q_pts = w_dqp ? span_from_tensor(d_qp, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_k_pts = w_dkp ? span_from_tensor(d_kp, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_v_pts = w_dvp ? span_from_tensor(d_vp, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_rot = w_drot ? span_from_tensor(d_rot, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_trans = w_dtr ? span_from_tensor(d_tr, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_head_weights = w_dhw ? span_from_tensor(d_hw, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_pair_bias = w_dpb ? span_from_tensor(d_pb, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_z = w_dz ? span_from_tensor(d_z, s_eb) : AfmMetalSpanV1{nullptr, 0u, 0u};

  at::Tensor ws = alloc_mps_scratch_aligned256(sizes.bwd_ws_bytes, q_s, "ipa_bwd_v2", desc.ws);
  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_ipa_bwd_v2(enc, &desc); },
      &afm_metal_ipa_sm_last_error_v1);
  return out_vec;
}

constexpr int64_t kSmWeightsPerLayer = 29;

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_structure_module_fwd(
    const at::Tensor& s_in_arg,
    const at::Tensor& z_in_arg,
    const std::optional<at::Tensor>& rot_opt,
    const std::optional<at::Tensor>& trans_opt,
    const std::optional<at::Tensor>& mask_opt,
    const c10::List<std::optional<at::Tensor>>& flat_weights,
    int64_t n_iters,
    int64_t n_weight_layers,
    int64_t h_ipa,
    int64_t c_h,
    int64_t n_qp,
    int64_t n_vp,
    int64_t flags_in,
    double eps,
    double ipa_eps) {
  TORCH_CHECK(std::isfinite(eps) && std::isfinite(ipa_eps) && ipa_eps >= 0.0,
              "structure_module_fwd: eps must be finite and ipa_eps >= 0");
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_SM_FLAG_VALID_MASK, "structure_module_fwd");
  at::Tensor s_in = ensure_mps_contig(s_in_arg);
  at::Tensor z = ensure_mps_contig(z_in_arg);
  auto rot = ensure_opt_nonempty_mps_contig(rot_opt);
  auto trans = ensure_opt_nonempty_mps_contig(trans_opt);
  auto msk = ensure_opt_nonempty_mps_contig(mask_opt);

  TORCH_CHECK(s_in.scalar_type() == c10::kFloat && z.scalar_type() == c10::kFloat,
              "structure_module_fwd: s and z must be float32");
  TORCH_CHECK(s_in.dim() == 3 && z.dim() == 4 &&
                  z.size(0) == s_in.size(0) && z.size(1) == s_in.size(1) && z.size(2) == s_in.size(1),
              "structure_module_fwd: s must be [B, N, C_s] and z must be [B, N, N, C_z]");
  const int64_t B = s_in.size(0);
  const int64_t N = s_in.size(1);
  const int64_t C_s = s_in.size(2);
  const int64_t C_z = z.size(3);
  TORCH_CHECK(B >= 1 && B <= 65535 && N >= 1 && N <= AFM_METAL_IPA_V2_MAX_N &&
                  C_s >= 1 && C_s <= 4096 && C_z >= 1 && C_z <= AFM_METAL_IPA_V2_MAX_CZ &&
                  h_ipa >= 1 && h_ipa <= AFM_METAL_IPA_V2_MAX_H &&
                  c_h >= 1 && c_h <= AFM_METAL_IPA_V2_MAX_CH &&
                  n_qp >= 0 && n_qp <= AFM_METAL_IPA_V2_MAX_NQP &&
                  n_vp >= 0 && n_vp <= AFM_METAL_IPA_V2_MAX_NVP &&
                  n_iters >= 1 && n_iters <= AFM_METAL_SM_MAX_ITERS,
              "structure_module_fwd: dimensions out of bounds");
  const bool shared_w = (flags & AFM_METAL_SM_FLAG_SHARED_WEIGHTS) != 0u;
  const int64_t expected_layers = shared_w ? 1 : n_iters;
  TORCH_CHECK(n_weight_layers == expected_layers,
              "structure_module_fwd: n_weight_layers must equal 1 iff SHARED_WEIGHTS else n_iters");
  TORCH_CHECK(static_cast<int64_t>(flat_weights.size()) == n_weight_layers * kSmWeightsPerLayer,
              "structure_module_fwd: flat_weights must have n_weight_layers * 29 entries");

  if (rot.has_value() || trans.has_value()) {
    TORCH_CHECK(rot.has_value() && trans.has_value() &&
                    rot->scalar_type() == c10::kFloat && rot->dim() == 4 &&
                    rot->size(0) == B && rot->size(1) == N && rot->size(2) == 3 && rot->size(3) == 3 &&
                    trans->scalar_type() == c10::kFloat && trans->dim() == 3 &&
                    trans->size(0) == B && trans->size(1) == N && trans->size(2) == 3,
                "structure_module_fwd: rot/trans must be float32 [B,N,3,3] and [B,N,3]");
    flags |= AFM_METAL_SM_FLAG_HAS_INIT_FRAME;
  } else {
    flags &= ~AFM_METAL_SM_FLAG_HAS_INIT_FRAME;
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 2 &&
                    msk->size(0) == B && msk->size(1) == N,
                "structure_module_fwd: mask must be float32 [B, N]");
    flags |= AFM_METAL_SM_FLAG_HAS_MASK;
  } else {
    flags &= ~AFM_METAL_SM_FLAG_HAS_MASK;
  }

  const auto tw1_opt = flat_weights.get(19);
  TORCH_CHECK(tw1_opt.has_value() && tw1_opt->defined() && tw1_opt->dim() == 2,
              "structure_module_fwd: layer 0 trans_w1 (slot 19) is required 2D tensor");
  const int64_t C_t = tw1_opt->size(0);
  TORCH_CHECK(C_t >= 1 && C_t <= 4096, "structure_module_fwd: C_t out of bounds");

  const int64_t h_ch = h_ipa * c_h;
  const int64_t h_qp3 = h_ipa * n_qp * 3;
  const int64_t h_vp3 = h_ipa * n_vp * 3;
  const int64_t c_ipa_out = h_ipa * (c_h + 4 * n_vp + C_z);

  std::vector<at::Tensor> pinned;
  pinned.reserve(static_cast<size_t>(n_weight_layers * kSmWeightsPerLayer));
  std::vector<AfmMetalStructureModuleLayerWeightsV1> layers(static_cast<size_t>(n_weight_layers));

  for (int64_t li = 0; li < n_weight_layers; ++li) {
    const int64_t base = li * kSmWeightsPerLayer;
    AfmMetalStructureModuleLayerWeightsV1& lw = layers[static_cast<size_t>(li)];
    lw.w_q_s = pin_list_span_2d(flat_weights, base + 0, c10::kFloat, h_ch, C_s, pinned, "sm.w_q_s", true);
    lw.b_q_s = pin_list_span_1d(flat_weights, base + 1, c10::kFloat, h_ch, pinned, "sm.b_q_s", false);
    lw.w_k_s = pin_list_span_2d(flat_weights, base + 2, c10::kFloat, h_ch, C_s, pinned, "sm.w_k_s", true);
    lw.b_k_s = pin_list_span_1d(flat_weights, base + 3, c10::kFloat, h_ch, pinned, "sm.b_k_s", false);
    lw.w_v_s = pin_list_span_2d(flat_weights, base + 4, c10::kFloat, h_ch, C_s, pinned, "sm.w_v_s", true);
    lw.b_v_s = pin_list_span_1d(flat_weights, base + 5, c10::kFloat, h_ch, pinned, "sm.b_v_s", false);
    if (n_qp > 0) {
      lw.w_q_pts = pin_list_span_2d(flat_weights, base + 6, c10::kFloat, h_qp3, C_s, pinned, "sm.w_q_pts", true);
      lw.b_q_pts = pin_list_span_1d(flat_weights, base + 7, c10::kFloat, h_qp3, pinned, "sm.b_q_pts", false);
      lw.w_k_pts = pin_list_span_2d(flat_weights, base + 8, c10::kFloat, h_qp3, C_s, pinned, "sm.w_k_pts", true);
      lw.b_k_pts = pin_list_span_1d(flat_weights, base + 9, c10::kFloat, h_qp3, pinned, "sm.b_k_pts", false);
      lw.head_weights = pin_list_span_1d(flat_weights, base + 14, c10::kFloat, h_ipa, pinned, "sm.head_weights", true);
    }
    if (n_vp > 0) {
      lw.w_v_pts = pin_list_span_2d(flat_weights, base + 10, c10::kFloat, h_vp3, C_s, pinned, "sm.w_v_pts", true);
      lw.b_v_pts = pin_list_span_1d(flat_weights, base + 11, c10::kFloat, h_vp3, pinned, "sm.b_v_pts", false);
    }
    lw.w_pb = pin_list_span_2d(flat_weights, base + 12, c10::kFloat, h_ipa, C_z, pinned, "sm.w_pb", false);
    lw.b_pb = pin_list_span_1d(flat_weights, base + 13, c10::kFloat, h_ipa, pinned, "sm.b_pb", false);
    TORCH_CHECK(lw.b_pb.buffer == nullptr || lw.w_pb.buffer != nullptr,
                "structure_module_fwd: b_pb requires w_pb");
    lw.w_o = pin_list_span_2d(flat_weights, base + 15, c10::kFloat, C_s, c_ipa_out, pinned, "sm.w_o", true);
    lw.b_o = pin_list_span_1d(flat_weights, base + 16, c10::kFloat, C_s, pinned, "sm.b_o", false);
    lw.ipa_ln_g = pin_list_span_1d(flat_weights, base + 17, c10::kFloat, C_s, pinned, "sm.ipa_ln_g", true);
    lw.ipa_ln_b = pin_list_span_1d(flat_weights, base + 18, c10::kFloat, C_s, pinned, "sm.ipa_ln_b", false);
    lw.trans_w1 = pin_list_span_2d(flat_weights, base + 19, c10::kFloat, C_t, C_s, pinned, "sm.trans_w1", true);
    lw.trans_b1 = pin_list_span_1d(flat_weights, base + 20, c10::kFloat, C_t, pinned, "sm.trans_b1", false);
    lw.trans_w2 = pin_list_span_2d(flat_weights, base + 21, c10::kFloat, C_t, C_t, pinned, "sm.trans_w2", true);
    lw.trans_b2 = pin_list_span_1d(flat_weights, base + 22, c10::kFloat, C_t, pinned, "sm.trans_b2", false);
    lw.trans_w3 = pin_list_span_2d(flat_weights, base + 23, c10::kFloat, C_s, C_t, pinned, "sm.trans_w3", true);
    lw.trans_b3 = pin_list_span_1d(flat_weights, base + 24, c10::kFloat, C_s, pinned, "sm.trans_b3", false);
    lw.trans_ln_g = pin_list_span_1d(flat_weights, base + 25, c10::kFloat, C_s, pinned, "sm.trans_ln_g", true);
    lw.trans_ln_b = pin_list_span_1d(flat_weights, base + 26, c10::kFloat, C_s, pinned, "sm.trans_ln_b", false);
    lw.w_bb = pin_list_span_2d(flat_weights, base + 27, c10::kFloat, 6, C_s, pinned, "sm.w_bb", true);
    lw.b_bb = pin_list_span_1d(flat_weights, base + 28, c10::kFloat, 6, pinned, "sm.b_bb", false);
  }

  const bool write_traj = (flags & AFM_METAL_SM_FLAG_WRITE_TRAJ) != 0u;
  auto opts = s_in.options();
  at::Tensor s_out = at::empty({B, N, C_s}, opts);
  at::Tensor rot_out = at::empty({B, N, 3, 3}, opts);
  at::Tensor trans_out = at::empty({B, N, 3}, opts);
  at::Tensor traj_rot = write_traj ? at::empty({n_iters, B, N, 3, 3}, opts) : at::empty({0}, opts);
  at::Tensor traj_trans = write_traj ? at::empty({n_iters, B, N, 3}, opts) : at::empty({0}, opts);

  AfmMetalStructureModuleDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = AFM_METAL_DTYPE_FP32;
  desc.flags = flags;
  desc.B = checked_u32(B, "structure_module_fwd", "B");
  desc.N = checked_u32(N, "structure_module_fwd", "N");
  desc.C_s = checked_u32(C_s, "structure_module_fwd", "C_s");
  desc.C_z = checked_u32(C_z, "structure_module_fwd", "C_z");
  desc.C_t = checked_u32(C_t, "structure_module_fwd", "C_t");
  desc.H = checked_u32(h_ipa, "structure_module_fwd", "h_ipa");
  desc.C_h = checked_u32(c_h, "structure_module_fwd", "c_h");
  desc.N_qp = checked_u32(n_qp, "structure_module_fwd", "n_qp");
  desc.N_vp = checked_u32(n_vp, "structure_module_fwd", "n_vp");
  desc.n_iters = checked_u32(n_iters, "structure_module_fwd", "n_iters");
  desc.n_weight_layers = checked_u32(n_weight_layers, "structure_module_fwd", "n_weight_layers");
  desc.ln_eps = static_cast<float>(eps);
  desc.ipa_eps = static_cast<float>(ipa_eps);
  desc.layers = layers.data();
  desc.s_in = span_from_tensor(s_in, 4u);
  desc.z = span_from_tensor(z, 4u);
  desc.rot_in = opt_span_from_tensor(rot, 4u);
  desc.trans_in = opt_span_from_tensor(trans, 4u);
  desc.mask = opt_span_from_tensor(msk, 4u);
  desc.s_out = span_from_tensor(s_out, 4u);
  desc.rot_out = span_from_tensor(rot_out, 4u);
  desc.trans_out = span_from_tensor(trans_out, 4u);
  desc.traj_rot = write_traj ? span_from_tensor(traj_rot, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.traj_trans = write_traj ? span_from_tensor(traj_trans, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  ensure_core_initialized();
  const uint64_t ws_bytes = afm_metal_structure_module_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u,
              "structure_module_fwd: scratch planning failed: ",
              afm_metal_ipa_sm_last_error_v1());
  at::Tensor ws = alloc_mps_scratch_aligned256(ws_bytes, s_in, "structure_module_fwd", desc.workspace);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* /*dev*/, void* enc) { return afm_metal_structure_module_fwd_v1(enc, &desc); },
      &afm_metal_ipa_sm_last_error_v1);
  return std::make_tuple(s_out, rot_out, trans_out, traj_rot, traj_trans);
}

// --- 4C: Full MPNN & Sparse Edge ---

void fill_mpnn_header(
    AfmMetalMpnnDescV1& desc,
    uint32_t flags,
    int64_t B,
    int64_t L,
    int64_t K,
    int64_t sample_mode,
    int64_t num_groups,
    int64_t seed_i64,
    int64_t rng_offset_i64,
    double scale,
    double eps,
    const char* op_name) {
  TORCH_CHECK(std::isfinite(scale) && std::isfinite(eps), op_name, ": scale and eps must be finite");
  TORCH_CHECK(B >= 1 && B <= AFM_METAL_MPNN_MAX_BATCH &&
                  L >= 1 && L <= AFM_METAL_MPNN_MAX_L &&
                  K >= 1 && K <= AFM_METAL_MPNN_MAX_K && K <= L,
              op_name, ": invalid B/L/K");
  TORCH_CHECK(sample_mode >= 0 && sample_mode <= 2, op_name, ": invalid sample_mode");
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.flags = flags;
  desc.B = checked_u32(B, op_name, "B");
  desc.L = checked_u32(L, op_name, "L");
  desc.K = checked_u32(K, op_name, "K");
  desc.C = AFM_METAL_MPNN_C;
  desc.num_enc = AFM_METAL_MPNN_NUM_ENC;
  desc.num_dec = AFM_METAL_MPNN_NUM_DEC;
  desc.num_rbf = AFM_METAL_MPNN_NUM_RBF;
  desc.vocab = AFM_METAL_MPNN_VOCAB;
  desc.sample_mode = checked_u32(sample_mode, op_name, "sample_mode");
  desc.num_groups = checked_u32(num_groups, op_name, "num_groups");
  desc.scale = static_cast<float>(scale);
  desc.eps = static_cast<float>(eps);
  desc.seed = static_cast<uint64_t>(seed_i64);
  desc.rng_offset = static_cast<uint64_t>(rng_offset_i64);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_mpnn_encode_fwd(
    const at::Tensor& slab_in,
    const std::optional<at::Tensor>& x_bb_opt,
    const at::Tensor& mask_in,
    const std::optional<at::Tensor>& res_idx_opt,
    const std::optional<at::Tensor>& chain_opt,
    const std::optional<at::Tensor>& h_v_in_opt,
    const std::optional<at::Tensor>& h_e_in_opt,
    const std::optional<at::Tensor>& e_idx_in_opt,
    int64_t B,
    int64_t L,
    int64_t K,
    int64_t flags_in,
    double scale,
    double eps) {
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_MPNN_FULL_FLAG_VALID_MASK, "mpnn_encode_fwd");
  const bool fast_bf16 = (flags & AFM_METAL_MPNN_FLAG_FAST_BF16) != 0u;
  const c10::ScalarType h_st = fast_bf16 ? c10::kBFloat16 : c10::kFloat;
  const uint64_t h_eb = fast_bf16 ? 2u : 4u;
  const int64_t G = ((flags & AFM_METAL_MPNN_FLAG_SHARED_GRAPH) != 0u) ? 1 : B;

  at::Tensor slab = ensure_mps_slab_aligned256(slab_in, "mpnn_encode_fwd");
  at::Tensor mask = ensure_mps_contig(mask_in);
  auto x_bb = ensure_opt_nonempty_mps_contig(x_bb_opt);
  auto r_idx = ensure_opt_nonempty_mps_contig(res_idx_opt);
  auto c_lbl = ensure_opt_nonempty_mps_contig(chain_opt);
  TORCH_CHECK(mask.scalar_type() == c10::kFloat && mask.dim() == 2 &&
                  mask.size(0) == G && mask.size(1) == L,
              "mpnn_encode_fwd: mask must be float32 [G, L]");

  at::Tensor h_v_out;
  at::Tensor h_e_out;
  at::Tensor e_idx_out;
  if (x_bb.has_value()) {
    TORCH_CHECK(x_bb->scalar_type() == c10::kFloat && x_bb->dim() == 4 &&
                    x_bb->size(0) == G && x_bb->size(1) == L && x_bb->size(2) == 4 && x_bb->size(3) == 3,
                "mpnn_encode_fwd: X_backbone must be float32 [G, L, 4, 3]");
    TORCH_CHECK(r_idx.has_value() && r_idx->scalar_type() == c10::kInt &&
                    r_idx->dim() == 2 && r_idx->size(0) == G && r_idx->size(1) == L,
                "mpnn_encode_fwd: residue_idx must be int32 [G, L]");
    TORCH_CHECK(c_lbl.has_value() && c_lbl->scalar_type() == c10::kInt &&
                    c_lbl->dim() == 2 && c_lbl->size(0) == G && c_lbl->size(1) == L,
                "mpnn_encode_fwd: chain_labels must be int32 [G, L]");
    h_v_out = at::empty({G, L, AFM_METAL_MPNN_C}, mask.options().dtype(h_st));
    h_e_out = at::empty({G, L, K, AFM_METAL_MPNN_C}, mask.options().dtype(h_st));
    e_idx_out = at::empty({G, L, K}, mask.options().dtype(c10::kInt));
  } else {
    auto hv = ensure_opt_nonempty_mps_contig(h_v_in_opt);
    auto he = ensure_opt_nonempty_mps_contig(h_e_in_opt);
    auto ei = ensure_opt_nonempty_mps_contig(e_idx_in_opt);
    TORCH_CHECK(hv.has_value() && he.has_value() && ei.has_value(),
                "mpnn_encode_fwd: h_V_in, h_E_in, E_idx_in required when X_backbone is None");
    TORCH_CHECK(hv->scalar_type() == h_st && hv->dim() == 3 &&
                    hv->size(0) == G && hv->size(1) == L && hv->size(2) == AFM_METAL_MPNN_C,
                "mpnn_encode_fwd: h_V_in shape/dtype mismatch");
    TORCH_CHECK(he->scalar_type() == h_st && he->dim() == 4 &&
                    he->size(0) == G && he->size(1) == L && he->size(2) == K && he->size(3) == AFM_METAL_MPNN_C,
                "mpnn_encode_fwd: h_E_in shape/dtype mismatch");
    TORCH_CHECK(ei->scalar_type() == c10::kInt && ei->dim() == 3 &&
                    ei->size(0) == G && ei->size(1) == L && ei->size(2) == K,
                "mpnn_encode_fwd: E_idx_in shape/dtype mismatch");
    // Clone inputs because encode_v1 updates h_V_enc and h_E_enc in place.
    h_v_out = hv->clone();
    h_e_out = he->clone();
    e_idx_out = *ei;
  }

  AfmMetalMpnnDescV1 desc{};
  fill_mpnn_header(desc, flags, B, L, K, 0, 0, 0, 0, scale, eps, "mpnn_encode_fwd");
  desc.slab = span_from_tensor(slab, 1u);
  desc.X_backbone = opt_span_from_tensor(x_bb, 4u);
  desc.mask = span_from_tensor(mask, 4u);
  desc.residue_idx = opt_span_from_tensor(r_idx, 4u);
  desc.chain_labels = opt_span_from_tensor(c_lbl, 4u);
  desc.h_V_enc = span_from_tensor(h_v_out, h_eb);
  desc.h_E_enc = span_from_tensor(h_e_out, h_eb);
  desc.E_idx = span_from_tensor(e_idx_out, 4u);

  const uint64_t ws_bytes = afm_metal_mpnn_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u,
              "mpnn_encode_fwd: scratch planning failed: ",
              afm_metal_mpnn_sparse_last_error_v1());
  at::Tensor ws = alloc_mps_scratch_aligned256(ws_bytes, mask, "mpnn_encode_fwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_mpnn_encode_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(h_v_out, h_e_out, e_idx_out);
}

static void validate_mpnn_decode_opts(
    const char* op_name,
    uint32_t flags,
    int64_t B,
    int64_t L,
    int64_t& num_groups_out,
    const std::optional<at::Tensor>& dec_order,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& temp,
    const std::optional<at::Tensor>& omit,
    const std::optional<at::Tensor>& grp_off,
    const std::optional<at::Tensor>& grp_nodes,
    const std::optional<at::Tensor>& grp_wts,
    const std::optional<at::Tensor>& noise) {
  const bool tie_groups = (flags & AFM_METAL_MPNN_FLAG_TIE_GROUPS) != 0u;
  const bool ext_noise = (flags & AFM_METAL_MPNN_FLAG_EXTERNAL_NOISE) != 0u;
  num_groups_out = 0;
  if (tie_groups) {
    TORCH_CHECK(grp_off.has_value() && grp_off->scalar_type() == c10::kInt &&
                    grp_off->dim() == 1 && grp_off->size(0) >= 2,
                op_name, ": group_offsets int32 [num_groups+1] required for TIE_GROUPS");
    num_groups_out = grp_off->size(0) - 1;
    TORCH_CHECK(grp_nodes.has_value() && grp_nodes->scalar_type() == c10::kInt &&
                    grp_nodes->dim() == 1 && grp_nodes->size(0) == L,
                op_name, ": group_nodes int32 [L] required for TIE_GROUPS");
    if (grp_wts.has_value()) {
      TORCH_CHECK(grp_wts->scalar_type() == c10::kFloat &&
                      grp_wts->dim() == 1 && grp_wts->size(0) == L,
                  op_name, ": group_weights must be float32 [L]");
    }
  } else {
    TORCH_CHECK(dec_order.has_value() && dec_order->scalar_type() == c10::kInt &&
                    dec_order->dim() == 2 && dec_order->size(0) == B && dec_order->size(1) == L,
                op_name, ": decoding_order int32 [B, L] required when TIE_GROUPS is clear");
  }
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == c10::kFloat && bias->dim() == 3 &&
                    bias->size(0) == B && bias->size(1) == L &&
                    bias->size(2) == AFM_METAL_MPNN_VOCAB,
                op_name, ": bias must be float32 [B, L, 21]");
  }
  if (temp.has_value()) {
    TORCH_CHECK(temp->scalar_type() == c10::kFloat && temp->dim() == 2 &&
                    temp->size(0) == B && temp->size(1) == L,
                op_name, ": temperature must be float32 [B, L]");
  }
  if (omit.has_value()) {
    TORCH_CHECK((omit->scalar_type() == c10::kByte || omit->scalar_type() == c10::kBool) &&
                    omit->dim() == 3 && omit->size(0) == B && omit->size(1) == L &&
                    omit->size(2) == AFM_METAL_MPNN_VOCAB,
                op_name, ": omit_aa_mask must be uint8/bool [B, L, 21]");
  }
  if (ext_noise) {
    TORCH_CHECK(noise.has_value() && noise->scalar_type() == c10::kFloat &&
                    noise->dim() == 3 && noise->size(0) == B && noise->size(1) == L &&
                    noise->size(2) == AFM_METAL_MPNN_VOCAB,
                op_name, ": external_noise float32 [B, L, 21] required for EXTERNAL_NOISE");
  } else if (noise.has_value()) {
    TORCH_CHECK(noise->scalar_type() == c10::kFloat && noise->dim() == 3 &&
                    noise->size(0) == B && noise->size(1) == L &&
                    noise->size(2) == AFM_METAL_MPNN_VOCAB,
                op_name, ": external_noise must be float32 [B, L, 21]");
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_mpnn_decode_sample_fwd(
    const at::Tensor& slab_in,
    const at::Tensor& h_v_in,
    const at::Tensor& h_e_in,
    const at::Tensor& e_idx_in,
    const at::Tensor& mask_in,
    const at::Tensor& chain_mask_in,
    const at::Tensor& s_in_arg,
    const std::optional<at::Tensor>& dec_order_opt,
    const std::optional<at::Tensor>& bias_opt,
    const std::optional<at::Tensor>& temp_opt,
    const std::optional<at::Tensor>& omit_opt,
    const std::optional<at::Tensor>& grp_off_opt,
    const std::optional<at::Tensor>& grp_nodes_opt,
    const std::optional<at::Tensor>& grp_wts_opt,
    const std::optional<at::Tensor>& noise_opt,
    int64_t seed_i64,
    int64_t rng_offset_i64,
    int64_t sample_mode,
    int64_t flags_in,
    double scale,
    double eps) {
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_MPNN_FULL_FLAG_VALID_MASK, "mpnn_decode_sample_fwd");
  const bool fast_bf16 = (flags & AFM_METAL_MPNN_FLAG_FAST_BF16) != 0u;
  const bool tie_groups = (flags & AFM_METAL_MPNN_FLAG_TIE_GROUPS) != 0u;
  const bool ret_probs = (flags & AFM_METAL_MPNN_FLAG_RETURN_PROBS) != 0u;
  const bool ret_lp = (flags & AFM_METAL_MPNN_FLAG_RETURN_LOG_PROBS) != 0u;
  const bool ret_logits = (flags & AFM_METAL_MPNN_FLAG_RETURN_LOGITS) != 0u;
  const c10::ScalarType h_st = fast_bf16 ? c10::kBFloat16 : c10::kFloat;
  const uint64_t h_eb = fast_bf16 ? 2u : 4u;

  at::Tensor slab = ensure_mps_slab_aligned256(slab_in, "mpnn_decode_sample_fwd");
  at::Tensor h_v = ensure_mps_contig(h_v_in);
  at::Tensor h_e = ensure_mps_contig(h_e_in);
  at::Tensor e_idx = ensure_mps_contig(e_idx_in);
  at::Tensor mask = ensure_mps_contig(mask_in);
  at::Tensor cm = ensure_mps_contig(chain_mask_in);
  at::Tensor s_in = ensure_mps_contig(s_in_arg);
  auto dec_order = ensure_opt_nonempty_mps_contig(dec_order_opt);
  auto bias = ensure_opt_nonempty_mps_contig(bias_opt);
  auto temp = ensure_opt_nonempty_mps_contig(temp_opt);
  auto omit = ensure_opt_nonempty_mps_contig(omit_opt);
  auto grp_off = ensure_opt_nonempty_mps_contig(grp_off_opt);
  auto grp_nodes = ensure_opt_nonempty_mps_contig(grp_nodes_opt);
  auto grp_wts = ensure_opt_nonempty_mps_contig(grp_wts_opt);
  auto noise = ensure_opt_nonempty_mps_contig(noise_opt);

  TORCH_CHECK(s_in.dim() == 2 && s_in.scalar_type() == c10::kInt,
              "mpnn_decode_sample_fwd: S_in must be int32 [B, L]");
  TORCH_CHECK(cm.dim() == 2 && cm.scalar_type() == c10::kFloat && cm.sizes() == s_in.sizes(),
              "mpnn_decode_sample_fwd: chain_mask must be float32 [B, L]");
  TORCH_CHECK(e_idx.dim() == 3 && e_idx.scalar_type() == c10::kInt,
              "mpnn_decode_sample_fwd: E_idx must be int32 [G, L, K]");
  const int64_t B = s_in.size(0);
  const int64_t L = s_in.size(1);
  const int64_t K = e_idx.size(2);
  const int64_t G = ((flags & AFM_METAL_MPNN_FLAG_SHARED_GRAPH) != 0u) ? 1 : B;
  TORCH_CHECK(h_v.scalar_type() == h_st && h_v.dim() == 3 &&
                  h_v.size(0) == G && h_v.size(1) == L && h_v.size(2) == AFM_METAL_MPNN_C,
              "mpnn_decode_sample_fwd: h_V_enc shape/dtype mismatch");
  TORCH_CHECK(h_e.scalar_type() == h_st && h_e.dim() == 4 &&
                  h_e.size(0) == G && h_e.size(1) == L && h_e.size(2) == K && h_e.size(3) == AFM_METAL_MPNN_C,
              "mpnn_decode_sample_fwd: h_E_enc shape/dtype mismatch");
  TORCH_CHECK(e_idx.size(0) == G && e_idx.size(1) == L &&
                  mask.scalar_type() == c10::kFloat && mask.dim() == 2 &&
                  mask.size(0) == G && mask.size(1) == L,
              "mpnn_decode_sample_fwd: E_idx/mask shape mismatch");
  int64_t num_groups = 0;
  validate_mpnn_decode_opts(
      "mpnn_decode_sample_fwd", flags, B, L, num_groups,
      dec_order, bias, temp, omit, grp_off, grp_nodes, grp_wts, noise);

  auto f32_opts = mask.options().dtype(c10::kFloat);
  at::Tensor s_out = at::empty({B, L}, mask.options().dtype(c10::kInt));
  at::Tensor probs_out = ret_probs ? at::empty({B, L, AFM_METAL_MPNN_VOCAB}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor lp_out = ret_lp ? at::empty({B, L, AFM_METAL_MPNN_VOCAB}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor logits_out = ret_logits ? at::empty({B, L, AFM_METAL_MPNN_VOCAB}, f32_opts) : at::empty({0}, f32_opts);

  AfmMetalMpnnDescV1 desc{};
  fill_mpnn_header(desc, flags, B, L, K, sample_mode, num_groups, seed_i64, rng_offset_i64, scale, eps, "mpnn_decode_sample_fwd");
  desc.slab = span_from_tensor(slab, 1u);
  desc.mask = span_from_tensor(mask, 4u);
  desc.h_V_enc = span_from_tensor(h_v, h_eb);
  desc.h_E_enc = span_from_tensor(h_e, h_eb);
  desc.E_idx = span_from_tensor(e_idx, 4u);
  desc.chain_mask = span_from_tensor(cm, 4u);
  desc.S_in = span_from_tensor(s_in, 4u);
  desc.decoding_order = tie_groups ? AfmMetalSpanV1{nullptr, 0u, 0u} : opt_span_from_tensor(dec_order, 4u);
  desc.bias = opt_span_from_tensor(bias, 4u);
  desc.temperature = opt_span_from_tensor(temp, 4u);
  desc.omit_aa_mask = opt_span_from_tensor(omit, 1u);
  desc.group_offsets = tie_groups ? opt_span_from_tensor(grp_off, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.group_nodes = tie_groups ? opt_span_from_tensor(grp_nodes, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.group_weights = tie_groups ? opt_span_from_tensor(grp_wts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.u_or_gumbel = opt_span_from_tensor(noise, 4u);
  desc.S_out = span_from_tensor(s_out, 4u);
  desc.probs_out = ret_probs ? span_from_tensor(probs_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.log_probs_out = ret_lp ? span_from_tensor(lp_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.logits_out = ret_logits ? span_from_tensor(logits_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  const uint64_t ws_bytes = afm_metal_mpnn_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u,
              "mpnn_decode_sample_fwd: scratch planning failed: ",
              afm_metal_mpnn_sparse_last_error_v1());
  at::Tensor ws = alloc_mps_scratch_aligned256(ws_bytes, mask, "mpnn_decode_sample_fwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_mpnn_decode_sample_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(s_out, probs_out, lp_out, logits_out);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
op_mpnn_full_fwd(
    const at::Tensor& slab_in,
    const std::optional<at::Tensor>& x_bb_opt,
    const at::Tensor& mask_in,
    const std::optional<at::Tensor>& res_idx_opt,
    const std::optional<at::Tensor>& chain_opt,
    const std::optional<at::Tensor>& h_v_in_opt,
    const std::optional<at::Tensor>& h_e_in_opt,
    const std::optional<at::Tensor>& e_idx_in_opt,
    const at::Tensor& chain_mask_in,
    const at::Tensor& s_in_arg,
    const std::optional<at::Tensor>& dec_order_opt,
    const std::optional<at::Tensor>& bias_opt,
    const std::optional<at::Tensor>& temp_opt,
    const std::optional<at::Tensor>& omit_opt,
    const std::optional<at::Tensor>& grp_off_opt,
    const std::optional<at::Tensor>& grp_nodes_opt,
    const std::optional<at::Tensor>& grp_wts_opt,
    const std::optional<at::Tensor>& noise_opt,
    int64_t K,
    int64_t seed_i64,
    int64_t rng_offset_i64,
    int64_t sample_mode,
    int64_t flags_in,
    double scale,
    double eps) {
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_MPNN_FULL_FLAG_VALID_MASK, "mpnn_full_fwd");
  const bool fast_bf16 = (flags & AFM_METAL_MPNN_FLAG_FAST_BF16) != 0u;
  const bool tie_groups = (flags & AFM_METAL_MPNN_FLAG_TIE_GROUPS) != 0u;
  const bool ret_probs = (flags & AFM_METAL_MPNN_FLAG_RETURN_PROBS) != 0u;
  const bool ret_lp = (flags & AFM_METAL_MPNN_FLAG_RETURN_LOG_PROBS) != 0u;
  const bool ret_logits = (flags & AFM_METAL_MPNN_FLAG_RETURN_LOGITS) != 0u;
  const c10::ScalarType h_st = fast_bf16 ? c10::kBFloat16 : c10::kFloat;
  const uint64_t h_eb = fast_bf16 ? 2u : 4u;

  at::Tensor slab = ensure_mps_slab_aligned256(slab_in, "mpnn_full_fwd");
  at::Tensor mask = ensure_mps_contig(mask_in);
  at::Tensor cm = ensure_mps_contig(chain_mask_in);
  at::Tensor s_in = ensure_mps_contig(s_in_arg);
  auto x_bb = ensure_opt_nonempty_mps_contig(x_bb_opt);
  auto r_idx = ensure_opt_nonempty_mps_contig(res_idx_opt);
  auto c_lbl = ensure_opt_nonempty_mps_contig(chain_opt);
  auto dec_order = ensure_opt_nonempty_mps_contig(dec_order_opt);
  auto bias = ensure_opt_nonempty_mps_contig(bias_opt);
  auto temp = ensure_opt_nonempty_mps_contig(temp_opt);
  auto omit = ensure_opt_nonempty_mps_contig(omit_opt);
  auto grp_off = ensure_opt_nonempty_mps_contig(grp_off_opt);
  auto grp_nodes = ensure_opt_nonempty_mps_contig(grp_nodes_opt);
  auto grp_wts = ensure_opt_nonempty_mps_contig(grp_wts_opt);
  auto noise = ensure_opt_nonempty_mps_contig(noise_opt);

  TORCH_CHECK(s_in.dim() == 2 && s_in.scalar_type() == c10::kInt,
              "mpnn_full_fwd: S_in must be int32 [B, L]");
  TORCH_CHECK(cm.dim() == 2 && cm.scalar_type() == c10::kFloat && cm.sizes() == s_in.sizes(),
              "mpnn_full_fwd: chain_mask must be float32 [B, L]");
  const int64_t B = s_in.size(0);
  const int64_t L = s_in.size(1);
  const int64_t G = ((flags & AFM_METAL_MPNN_FLAG_SHARED_GRAPH) != 0u) ? 1 : B;
  TORCH_CHECK(mask.scalar_type() == c10::kFloat && mask.dim() == 2 &&
                  mask.size(0) == G && mask.size(1) == L,
              "mpnn_full_fwd: mask must be float32 [G, L]");

  at::Tensor h_v_out;
  at::Tensor h_e_out;
  at::Tensor e_idx_out;
  if (x_bb.has_value()) {
    TORCH_CHECK(x_bb->scalar_type() == c10::kFloat && x_bb->dim() == 4 &&
                    x_bb->size(0) == G && x_bb->size(1) == L && x_bb->size(2) == 4 && x_bb->size(3) == 3,
                "mpnn_full_fwd: X_backbone must be float32 [G, L, 4, 3]");
    TORCH_CHECK(r_idx.has_value() && r_idx->scalar_type() == c10::kInt &&
                    r_idx->dim() == 2 && r_idx->size(0) == G && r_idx->size(1) == L,
                "mpnn_full_fwd: residue_idx must be int32 [G, L]");
    TORCH_CHECK(c_lbl.has_value() && c_lbl->scalar_type() == c10::kInt &&
                    c_lbl->dim() == 2 && c_lbl->size(0) == G && c_lbl->size(1) == L,
                "mpnn_full_fwd: chain_labels must be int32 [G, L]");
    h_v_out = at::empty({G, L, AFM_METAL_MPNN_C}, mask.options().dtype(h_st));
    h_e_out = at::empty({G, L, K, AFM_METAL_MPNN_C}, mask.options().dtype(h_st));
    e_idx_out = at::empty({G, L, K}, mask.options().dtype(c10::kInt));
  } else {
    auto hv = ensure_opt_nonempty_mps_contig(h_v_in_opt);
    auto he = ensure_opt_nonempty_mps_contig(h_e_in_opt);
    auto ei = ensure_opt_nonempty_mps_contig(e_idx_in_opt);
    TORCH_CHECK(hv.has_value() && he.has_value() && ei.has_value(),
                "mpnn_full_fwd: h_V_in, h_E_in, E_idx_in required when X_backbone is None");
    TORCH_CHECK(hv->scalar_type() == h_st && hv->dim() == 3 &&
                    hv->size(0) == G && hv->size(1) == L && hv->size(2) == AFM_METAL_MPNN_C,
                "mpnn_full_fwd: h_V_in shape/dtype mismatch");
    TORCH_CHECK(he->scalar_type() == h_st && he->dim() == 4 &&
                    he->size(0) == G && he->size(1) == L && he->size(2) == K && he->size(3) == AFM_METAL_MPNN_C,
                "mpnn_full_fwd: h_E_in shape/dtype mismatch");
    TORCH_CHECK(ei->scalar_type() == c10::kInt && ei->dim() == 3 &&
                    ei->size(0) == G && ei->size(1) == L && ei->size(2) == K,
                "mpnn_full_fwd: E_idx_in shape/dtype mismatch");
    h_v_out = hv->clone();
    h_e_out = he->clone();
    e_idx_out = *ei;
  }

  int64_t num_groups = 0;
  validate_mpnn_decode_opts(
      "mpnn_full_fwd", flags, B, L, num_groups,
      dec_order, bias, temp, omit, grp_off, grp_nodes, grp_wts, noise);

  auto f32_opts = mask.options().dtype(c10::kFloat);
  at::Tensor s_out = at::empty({B, L}, mask.options().dtype(c10::kInt));
  at::Tensor probs_out = ret_probs ? at::empty({B, L, AFM_METAL_MPNN_VOCAB}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor lp_out = ret_lp ? at::empty({B, L, AFM_METAL_MPNN_VOCAB}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor logits_out = ret_logits ? at::empty({B, L, AFM_METAL_MPNN_VOCAB}, f32_opts) : at::empty({0}, f32_opts);

  AfmMetalMpnnDescV1 desc{};
  fill_mpnn_header(desc, flags, B, L, K, sample_mode, num_groups, seed_i64, rng_offset_i64, scale, eps, "mpnn_full_fwd");
  desc.slab = span_from_tensor(slab, 1u);
  desc.X_backbone = opt_span_from_tensor(x_bb, 4u);
  desc.mask = span_from_tensor(mask, 4u);
  desc.residue_idx = opt_span_from_tensor(r_idx, 4u);
  desc.chain_labels = opt_span_from_tensor(c_lbl, 4u);
  desc.h_V_enc = span_from_tensor(h_v_out, h_eb);
  desc.h_E_enc = span_from_tensor(h_e_out, h_eb);
  desc.E_idx = span_from_tensor(e_idx_out, 4u);
  desc.chain_mask = span_from_tensor(cm, 4u);
  desc.S_in = span_from_tensor(s_in, 4u);
  desc.decoding_order = tie_groups ? AfmMetalSpanV1{nullptr, 0u, 0u} : opt_span_from_tensor(dec_order, 4u);
  desc.bias = opt_span_from_tensor(bias, 4u);
  desc.temperature = opt_span_from_tensor(temp, 4u);
  desc.omit_aa_mask = opt_span_from_tensor(omit, 1u);
  desc.group_offsets = tie_groups ? opt_span_from_tensor(grp_off, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.group_nodes = tie_groups ? opt_span_from_tensor(grp_nodes, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.group_weights = tie_groups ? opt_span_from_tensor(grp_wts, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.u_or_gumbel = opt_span_from_tensor(noise, 4u);
  desc.S_out = span_from_tensor(s_out, 4u);
  desc.probs_out = ret_probs ? span_from_tensor(probs_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.log_probs_out = ret_lp ? span_from_tensor(lp_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.logits_out = ret_logits ? span_from_tensor(logits_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  const uint64_t ws_bytes = afm_metal_mpnn_scratch_bytes_v1(&desc);
  TORCH_CHECK(ws_bytes > 0u,
              "mpnn_full_fwd: scratch planning failed: ",
              afm_metal_mpnn_sparse_last_error_v1());
  at::Tensor ws = alloc_mps_scratch_aligned256(ws_bytes, mask, "mpnn_full_fwd", desc.scratch);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_mpnn_full_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(s_out, probs_out, lp_out, logits_out, h_v_out, h_e_out, e_idx_out);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_edge_knn_build(
    const at::Tensor& coords_q_in,
    const at::Tensor& coords_k_in,
    const std::optional<at::Tensor>& mask_q_opt,
    const std::optional<at::Tensor>& mask_k_opt,
    int64_t K,
    int64_t num_rbf,
    double rbf_min,
    double rbf_max,
    double rbf_sigma,
    double eps,
    int64_t flags_in) {
  TORCH_CHECK(std::isfinite(rbf_min) && std::isfinite(rbf_max) &&
                  std::isfinite(rbf_sigma) && std::isfinite(eps) && eps >= 0.0,
              "edge_knn_build: RBF parameters and eps must be finite with eps >= 0");
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_EDGE_KNN_VALID_MASK, "edge_knn_build");
  at::Tensor cq = ensure_mps_contig(coords_q_in);
  at::Tensor ck = ensure_mps_contig(coords_k_in);
  auto mq = ensure_opt_nonempty_mps_contig(mask_q_opt);
  auto mk = ensure_opt_nonempty_mps_contig(mask_k_opt);

  TORCH_CHECK(cq.scalar_type() == c10::kFloat && ck.scalar_type() == c10::kFloat,
              "edge_knn_build: coords_q and coords_k must be float32");
  TORCH_CHECK(cq.dim() == 3 && ck.dim() == 3 && cq.size(0) == ck.size(0) &&
                  cq.size(2) == 3 && ck.size(2) == 3,
              "edge_knn_build: coords_q/coords_k must be [B, N_q, 3] / [B, N_k, 3]");
  const int64_t B = cq.size(0);
  const int64_t N_q = cq.size(1);
  const int64_t N_k = ck.size(1);
  TORCH_CHECK(B >= 1 && N_q >= 1 && N_k >= 1 &&
                  K >= 1 && K <= AFM_METAL_EDGE_MAX_K &&
                  num_rbf >= 0 && num_rbf <= AFM_METAL_EDGE_MAX_RBF,
              "edge_knn_build: dimensions out of bounds");
  if (mq.has_value()) {
    TORCH_CHECK(mq->scalar_type() == c10::kFloat && mq->dim() == 2 &&
                    mq->size(0) == B && mq->size(1) == N_q,
                "edge_knn_build: mask_q must be float32 [B, N_q]");
  }
  if (mk.has_value()) {
    TORCH_CHECK(mk->scalar_type() == c10::kFloat && mk->dim() == 2 &&
                    mk->size(0) == B && mk->size(1) == N_k,
                "edge_knn_build: mask_k must be float32 [B, N_k]");
  }

  const bool do_rbf = ((flags & AFM_METAL_EDGE_KNN_COMPUTE_RBF) != 0u) && (num_rbf > 0);
  const bool do_unit = (flags & AFM_METAL_EDGE_KNN_COMPUTE_UNIT) != 0u;
  auto f32_opts = cq.options();
  at::Tensor nbr_idx = at::empty({B, N_q, K}, f32_opts.dtype(c10::kInt));
  at::Tensor nbr_dist = at::empty({B, N_q, K}, f32_opts);
  at::Tensor nbr_mask = at::empty({B, N_q, K}, f32_opts);
  at::Tensor rbf_out = do_rbf ? at::empty({B, N_q, K, num_rbf}, f32_opts) : at::empty({0}, f32_opts);
  at::Tensor unit_out = do_unit ? at::empty({B, N_q, K, 3}, f32_opts) : at::empty({0}, f32_opts);

  AfmMetalEdgeKnnDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.flags = flags;
  desc.B = checked_u32(B, "edge_knn_build", "B");
  desc.N_q = checked_u32(N_q, "edge_knn_build", "N_q");
  desc.N_k = checked_u32(N_k, "edge_knn_build", "N_k");
  desc.K = checked_u32(K, "edge_knn_build", "K");
  desc.num_rbf = checked_u32(num_rbf, "edge_knn_build", "num_rbf");
  desc.rbf_min = static_cast<float>(rbf_min);
  desc.rbf_max = static_cast<float>(rbf_max);
  desc.rbf_sigma = static_cast<float>(rbf_sigma);
  desc.eps = static_cast<float>(eps);
  desc.coords_q = span_from_tensor(cq, 4u);
  desc.coords_k = span_from_tensor(ck, 4u);
  desc.mask_q = opt_span_from_tensor(mq, 4u);
  desc.mask_k = opt_span_from_tensor(mk, 4u);
  desc.nbr_idx = span_from_tensor(nbr_idx, 4u);
  desc.nbr_dist = span_from_tensor(nbr_dist, 4u);
  desc.nbr_mask = span_from_tensor(nbr_mask, 4u);
  desc.rbf_out = do_rbf ? span_from_tensor(rbf_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.unit_vec_out = do_unit ? span_from_tensor(unit_out, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_edge_knn_build_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(nbr_idx, nbr_dist, nbr_mask, rbf_out, unit_out);
}

std::tuple<at::Tensor, at::Tensor> op_edge_attn_fwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const at::Tensor& nbr_idx_in,
    const std::optional<at::Tensor>& edge_bias_opt,
    const std::optional<at::Tensor>& nbr_mask_opt,
    double scale,
    int64_t flags_in) {
  TORCH_CHECK(std::isfinite(scale), "edge_attn_fwd: scale must be finite");
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_EDGE_ATTN_VALID_MASK, "edge_attn_fwd");
  const bool is_bf16 = (flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const c10::ScalarType st = is_bf16 ? c10::kBFloat16 : c10::kFloat;
  const uint64_t eb = is_bf16 ? 2u : 4u;

  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  at::Tensor nbr_idx = ensure_mps_contig(nbr_idx_in);
  auto bias = ensure_opt_nonempty_mps_contig(edge_bias_opt);
  auto msk = ensure_opt_nonempty_mps_contig(nbr_mask_opt);

  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && nbr_idx.dim() == 3,
              "edge_attn_fwd: invalid tensor ranks");
  TORCH_CHECK(q.scalar_type() == st && k.scalar_type() == st && v.scalar_type() == st,
              "edge_attn_fwd: q, k, v dtypes must match BF16_IO flag");
  TORCH_CHECK(nbr_idx.scalar_type() == c10::kInt, "edge_attn_fwd: nbr_idx must be int32");
  const int64_t B = q.size(0);
  const int64_t N_q = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  const int64_t N_k = k.size(1);
  const int64_t K = nbr_idx.size(2);
  TORCH_CHECK(k.size(0) == B && k.size(2) == H && k.size(3) == D && v.sizes() == k.sizes() &&
                  nbr_idx.size(0) == B && nbr_idx.size(1) == N_q &&
                  B >= 1 && N_q >= 1 && N_k >= 1 &&
                  K >= 1 && K <= AFM_METAL_EDGE_MAX_K &&
                  H >= 1 && H <= AFM_METAL_EDGE_MAX_H &&
                  D >= 1 && D <= AFM_METAL_EDGE_MAX_D,
              "edge_attn_fwd: shape mismatch or out of bounds");
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == st && bias->dim() == 4 &&
                    bias->size(0) == B && bias->size(1) == N_q && bias->size(2) == K && bias->size(3) == H,
                "edge_attn_fwd: edge_bias shape/dtype mismatch");
    flags |= AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS) == 0u,
                "edge_attn_fwd: HAS_EDGE_BIAS set without edge_bias");
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == N_q && msk->size(2) == K,
                "edge_attn_fwd: nbr_mask must be float32 [B, N_q, K]");
    flags |= AFM_METAL_EDGE_FLAG_HAS_MASK;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_MASK) == 0u,
                "edge_attn_fwd: HAS_MASK set without nbr_mask");
  }

  at::Tensor out = at::empty({B, N_q, H, D}, q.options());
  at::Tensor lse = at::empty({B, N_q, H}, q.options().dtype(c10::kFloat));

  AfmMetalEdgeAttnFwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.flags = flags;
  desc.B = checked_u32(B, "edge_attn_fwd", "B");
  desc.N_q = checked_u32(N_q, "edge_attn_fwd", "N_q");
  desc.N_k = checked_u32(N_k, "edge_attn_fwd", "N_k");
  desc.K = checked_u32(K, "edge_attn_fwd", "K");
  desc.H = checked_u32(H, "edge_attn_fwd", "H");
  desc.D = checked_u32(D, "edge_attn_fwd", "D");
  desc.scale = static_cast<float>(scale);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.nbr_idx = span_from_tensor(nbr_idx, 4u);
  desc.edge_bias = opt_span_from_tensor(bias, eb);
  desc.nbr_mask = opt_span_from_tensor(msk, 4u);
  desc.out = span_from_tensor(out, eb);
  desc.lse = span_from_tensor(lse, 4u);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_edge_attn_fwd_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(out, lse);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_edge_attn_bwd(
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const at::Tensor& nbr_idx_in,
    const std::optional<at::Tensor>& edge_bias_opt,
    const std::optional<at::Tensor>& nbr_mask_opt,
    const std::optional<at::Tensor>& /*out_opt*/,
    const std::optional<at::Tensor>& lse_opt,
    const at::Tensor& d_out_in,
    double scale,
    int64_t flags_in,
    bool need_dbias) {
  TORCH_CHECK(std::isfinite(scale), "edge_attn_bwd: scale must be finite");
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_EDGE_ATTN_VALID_MASK, "edge_attn_bwd");
  const bool is_bf16 = (flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const c10::ScalarType st = is_bf16 ? c10::kBFloat16 : c10::kFloat;
  const uint64_t eb = is_bf16 ? 2u : 4u;

  at::Tensor q = ensure_mps_contig(q_in);
  at::Tensor k = ensure_mps_contig(k_in);
  at::Tensor v = ensure_mps_contig(v_in);
  at::Tensor nbr_idx = ensure_mps_contig(nbr_idx_in);
  at::Tensor d_out = ensure_mps_contig(d_out_in);
  auto bias = ensure_opt_nonempty_mps_contig(edge_bias_opt);
  auto msk = ensure_opt_nonempty_mps_contig(nbr_mask_opt);
  auto lse = ensure_opt_nonempty_mps_contig(lse_opt);

  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && nbr_idx.dim() == 3 &&
                  d_out.sizes() == q.sizes(),
              "edge_attn_bwd: invalid tensor ranks/shapes");
  TORCH_CHECK(q.scalar_type() == st && k.scalar_type() == st && v.scalar_type() == st &&
                  d_out.scalar_type() == st && nbr_idx.scalar_type() == c10::kInt,
              "edge_attn_bwd: dtype mismatch");
  const int64_t B = q.size(0);
  const int64_t N_q = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  const int64_t N_k = k.size(1);
  const int64_t K = nbr_idx.size(2);
  TORCH_CHECK(k.size(0) == B && k.size(2) == H && k.size(3) == D && v.sizes() == k.sizes() &&
                  nbr_idx.size(0) == B && nbr_idx.size(1) == N_q &&
                  B >= 1 && N_q >= 1 && N_k >= 1 &&
                  K >= 1 && K <= AFM_METAL_EDGE_MAX_K &&
                  H >= 1 && H <= AFM_METAL_EDGE_MAX_H &&
                  D >= 1 && D <= AFM_METAL_EDGE_MAX_D,
              "edge_attn_bwd: shape mismatch or out of bounds");
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == st && bias->dim() == 4 &&
                    bias->size(0) == B && bias->size(1) == N_q && bias->size(2) == K && bias->size(3) == H,
                "edge_attn_bwd: edge_bias shape/dtype mismatch");
    flags |= AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS) == 0u,
                "edge_attn_bwd: HAS_EDGE_BIAS set without edge_bias");
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == N_q && msk->size(2) == K,
                "edge_attn_bwd: nbr_mask must be float32 [B, N_q, K]");
    flags |= AFM_METAL_EDGE_FLAG_HAS_MASK;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_MASK) == 0u,
                "edge_attn_bwd: HAS_MASK set without nbr_mask");
  }
  if (lse.has_value()) {
    TORCH_CHECK(lse->scalar_type() == c10::kFloat && lse->dim() == 3 &&
                    lse->size(0) == B && lse->size(1) == N_q && lse->size(2) == H,
                "edge_attn_bwd: lse must be float32 [B, N_q, H]");
  }

  const bool w_db = need_dbias && bias.has_value();
  at::Tensor dq = at::empty({B, N_q, H, D}, q.options());
  at::Tensor dk = at::empty({B, N_k, H, D}, q.options());
  at::Tensor dv = at::empty({B, N_k, H, D}, q.options());
  at::Tensor db = w_db ? at::empty({B, N_q, K, H}, q.options()) : at::empty({0}, q.options());

  AfmMetalEdgeQueryV1 qv{};
  qv.struct_bytes = sizeof(qv);
  qv.op_kind = AFM_METAL_EDGE_OP_ATTN_BWD;
  qv.B = checked_u32(B, "edge_attn_bwd", "B");
  qv.N_q = checked_u32(N_q, "edge_attn_bwd", "N_q");
  qv.N_k = checked_u32(N_k, "edge_attn_bwd", "N_k");
  qv.K = checked_u32(K, "edge_attn_bwd", "K");
  qv.H = checked_u32(H, "edge_attn_bwd", "H");
  qv.D_or_C = checked_u32(D, "edge_attn_bwd", "D");
  qv.flags = flags;
  const uint64_t ws_bytes = afm_metal_edge_scratch_bytes_v1(&qv);
  TORCH_CHECK(ws_bytes > 0u, "edge_attn_bwd: scratch planning failed: ", afm_metal_mpnn_sparse_last_error_v1());

  AfmMetalEdgeAttnBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.flags = flags;
  desc.B = qv.B;
  desc.N_q = qv.N_q;
  desc.N_k = qv.N_k;
  desc.K = qv.K;
  desc.H = qv.H;
  desc.D = qv.D_or_C;
  desc.scale = static_cast<float>(scale);
  desc.d_out = span_from_tensor(d_out, eb);
  desc.q = span_from_tensor(q, eb);
  desc.k = span_from_tensor(k, eb);
  desc.v = span_from_tensor(v, eb);
  desc.nbr_idx = span_from_tensor(nbr_idx, 4u);
  desc.edge_bias = opt_span_from_tensor(bias, eb);
  desc.nbr_mask = opt_span_from_tensor(msk, 4u);
  desc.lse = opt_span_from_tensor(lse, 4u);
  desc.d_q = span_from_tensor(dq, eb);
  desc.d_k = span_from_tensor(dk, eb);
  desc.d_v = span_from_tensor(dv, eb);
  desc.d_edge_bias = w_db ? span_from_tensor(db, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};

  at::Tensor ws = alloc_mps_scratch_aligned256(ws_bytes, q, "edge_attn_bwd", desc.scratch);
  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_edge_attn_bwd_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(dq, dk, dv, db);
}

std::tuple<at::Tensor, at::Tensor> op_edge_reduce_fwd(
    const at::Tensor& src_in,
    const at::Tensor& nbr_idx_in,
    const std::optional<at::Tensor>& edge_feat_opt,
    const std::optional<at::Tensor>& gate_opt,
    const std::optional<at::Tensor>& nbr_mask_opt,
    int64_t reduce_op,
    int64_t flags_in) {
  TORCH_CHECK(reduce_op >= 0 && reduce_op <= static_cast<int64_t>(AFM_METAL_EDGE_REDUCE_MAX),
              "edge_reduce_fwd: invalid reduce_op");
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_EDGE_REDUCE_VALID_MASK, "edge_reduce_fwd");
  const bool is_bf16 = (flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const c10::ScalarType st = is_bf16 ? c10::kBFloat16 : c10::kFloat;
  const uint64_t eb = is_bf16 ? 2u : 4u;

  at::Tensor src = ensure_mps_contig(src_in);
  at::Tensor nbr_idx = ensure_mps_contig(nbr_idx_in);
  auto efeat = ensure_opt_nonempty_mps_contig(edge_feat_opt);
  auto gate = ensure_opt_nonempty_mps_contig(gate_opt);
  auto msk = ensure_opt_nonempty_mps_contig(nbr_mask_opt);

  TORCH_CHECK(src.dim() == 3 && src.scalar_type() == st &&
                  nbr_idx.dim() == 3 && nbr_idx.scalar_type() == c10::kInt &&
                  src.size(0) == nbr_idx.size(0),
              "edge_reduce_fwd: src/nbr_idx shape or dtype mismatch");
  const int64_t B = src.size(0);
  const int64_t N_k = src.size(1);
  const int64_t C = src.size(2);
  const int64_t N_q = nbr_idx.size(1);
  const int64_t K = nbr_idx.size(2);
  TORCH_CHECK(B >= 1 && N_q >= 1 && N_k >= 1 &&
                  K >= 1 && K <= AFM_METAL_EDGE_MAX_K &&
                  C >= 1 && C <= AFM_METAL_EDGE_MAX_C,
              "edge_reduce_fwd: dimensions out of bounds");
  if (efeat.has_value()) {
    TORCH_CHECK(efeat->scalar_type() == st && efeat->dim() == 4 &&
                    efeat->size(0) == B && efeat->size(1) == N_q &&
                    efeat->size(2) == K && efeat->size(3) == C,
                "edge_reduce_fwd: edge_feat must match [B, N_q, K, C] and dtype");
    flags |= AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT) == 0u,
                "edge_reduce_fwd: HAS_EDGE_FEAT set without edge_feat");
  }
  if (gate.has_value()) {
    TORCH_CHECK(gate->scalar_type() == st && gate->dim() == 4 &&
                    gate->size(0) == B && gate->size(1) == N_q &&
                    gate->size(2) == K && gate->size(3) == C,
                "edge_reduce_fwd: gate must match [B, N_q, K, C] and dtype");
    flags |= AFM_METAL_EDGE_FLAG_HAS_GATE;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_GATE) == 0u,
                "edge_reduce_fwd: HAS_GATE set without gate");
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == N_q && msk->size(2) == K,
                "edge_reduce_fwd: nbr_mask must be float32 [B, N_q, K]");
    flags |= AFM_METAL_EDGE_FLAG_HAS_MASK;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_MASK) == 0u,
                "edge_reduce_fwd: HAS_MASK set without nbr_mask");
  }

  const bool is_max = (static_cast<uint32_t>(reduce_op) == AFM_METAL_EDGE_REDUCE_MAX);
  at::Tensor out = at::empty({B, N_q, C}, src.options());
  at::Tensor argmax_idx = is_max
      ? at::empty({B, N_q, C}, src.options().dtype(c10::kInt))
      : at::empty({0}, src.options().dtype(c10::kInt));

  AfmMetalEdgeReduceFwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.flags = flags;
  desc.reduce_op = static_cast<uint32_t>(reduce_op);
  desc.B = checked_u32(B, "edge_reduce_fwd", "B");
  desc.N_q = checked_u32(N_q, "edge_reduce_fwd", "N_q");
  desc.N_k = checked_u32(N_k, "edge_reduce_fwd", "N_k");
  desc.K = checked_u32(K, "edge_reduce_fwd", "K");
  desc.C = checked_u32(C, "edge_reduce_fwd", "C");
  desc.src_nodes = span_from_tensor(src, eb);
  desc.nbr_idx = span_from_tensor(nbr_idx, 4u);
  desc.edge_feat = opt_span_from_tensor(efeat, eb);
  desc.gate = opt_span_from_tensor(gate, eb);
  desc.nbr_mask = opt_span_from_tensor(msk, 4u);
  desc.out = span_from_tensor(out, eb);
  desc.argmax_idx = is_max ? span_from_tensor(argmax_idx, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_edge_reduce_fwd_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(out, argmax_idx);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_edge_reduce_bwd(
    const std::optional<at::Tensor>& src_opt,
    const at::Tensor& nbr_idx_in,
    const std::optional<at::Tensor>& edge_feat_opt,
    const std::optional<at::Tensor>& gate_opt,
    const std::optional<at::Tensor>& nbr_mask_opt,
    const std::optional<at::Tensor>& argmax_opt,
    const at::Tensor& d_out_in,
    int64_t reduce_op,
    int64_t flags_in,
    bool need_dedge,
    bool need_dgate) {
  TORCH_CHECK(reduce_op >= 0 && reduce_op <= static_cast<int64_t>(AFM_METAL_EDGE_REDUCE_MAX),
              "edge_reduce_bwd: invalid reduce_op");
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_EDGE_REDUCE_VALID_MASK, "edge_reduce_bwd");
  const bool is_bf16 = (flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const c10::ScalarType st = is_bf16 ? c10::kBFloat16 : c10::kFloat;
  const uint64_t eb = is_bf16 ? 2u : 4u;

  auto src = ensure_opt_nonempty_mps_contig(src_opt);
  TORCH_CHECK(src.has_value(), "edge_reduce_bwd: src tensor is required to determine N_k");
  at::Tensor nbr_idx = ensure_mps_contig(nbr_idx_in);
  at::Tensor d_out = ensure_mps_contig(d_out_in);
  auto efeat = ensure_opt_nonempty_mps_contig(edge_feat_opt);
  auto gate = ensure_opt_nonempty_mps_contig(gate_opt);
  auto msk = ensure_opt_nonempty_mps_contig(nbr_mask_opt);
  auto am = ensure_opt_nonempty_mps_contig(argmax_opt);

  TORCH_CHECK(src->dim() == 3 && src->scalar_type() == st &&
                  d_out.dim() == 3 && d_out.scalar_type() == st &&
                  nbr_idx.dim() == 3 && nbr_idx.scalar_type() == c10::kInt,
              "edge_reduce_bwd: src, d_out, nbr_idx rank/dtype mismatch");
  const int64_t B = d_out.size(0);
  const int64_t N_q = d_out.size(1);
  const int64_t C = d_out.size(2);
  const int64_t N_k = src->size(1);
  const int64_t K = nbr_idx.size(2);
  TORCH_CHECK(src->size(0) == B && src->size(2) == C &&
                  nbr_idx.size(0) == B && nbr_idx.size(1) == N_q &&
                  B >= 1 && N_q >= 1 && N_k >= 1 &&
                  K >= 1 && K <= AFM_METAL_EDGE_MAX_K &&
                  C >= 1 && C <= AFM_METAL_EDGE_MAX_C,
              "edge_reduce_bwd: dimensions mismatch or out of bounds");

  const bool is_max = (static_cast<uint32_t>(reduce_op) == AFM_METAL_EDGE_REDUCE_MAX);
  const bool has_gate_flag = (flags & AFM_METAL_EDGE_FLAG_HAS_GATE) != 0u;
  if (efeat.has_value()) {
    TORCH_CHECK(efeat->scalar_type() == st && efeat->dim() == 4 &&
                    efeat->size(0) == B && efeat->size(1) == N_q &&
                    efeat->size(2) == K && efeat->size(3) == C,
                "edge_reduce_bwd: edge_feat must match [B, N_q, K, C] and dtype");
    flags |= AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT;
  }
  const bool has_efeat_flag = (flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  if (gate.has_value()) {
    TORCH_CHECK(gate->scalar_type() == st && gate->dim() == 4 &&
                    gate->size(0) == B && gate->size(1) == N_q &&
                    gate->size(2) == K && gate->size(3) == C,
                "edge_reduce_bwd: gate shape/dtype mismatch");
    flags |= AFM_METAL_EDGE_FLAG_HAS_GATE;
  } else {
    TORCH_CHECK(!has_gate_flag, "edge_reduce_bwd: HAS_GATE set without gate");
  }
  if (msk.has_value()) {
    TORCH_CHECK(msk->scalar_type() == c10::kFloat && msk->dim() == 3 &&
                    msk->size(0) == B && msk->size(1) == N_q && msk->size(2) == K,
                "edge_reduce_bwd: nbr_mask must be float32 [B, N_q, K]");
    flags |= AFM_METAL_EDGE_FLAG_HAS_MASK;
  } else {
    TORCH_CHECK((flags & AFM_METAL_EDGE_FLAG_HAS_MASK) == 0u,
                "edge_reduce_bwd: HAS_MASK set without nbr_mask");
  }
  if (is_max && am.has_value()) {
    TORCH_CHECK(am->scalar_type() == c10::kInt && am->dim() == 3 &&
                    am->size(0) == B && am->size(1) == N_q && am->size(2) == C,
                "edge_reduce_bwd: argmax_idx must be int32 [B, N_q, C]");
  }

  const bool w_de = need_dedge && has_efeat_flag;
  const bool w_dg = need_dgate && gate.has_value();
  if (has_efeat_flag && !efeat.has_value() && (w_dg || (is_max && !am.has_value()))) {
    TORCH_CHECK(false, "edge_reduce_bwd: HAS_EDGE_FEAT requires edge_feat when gate or MAX-without-argmax is used");
  }
  at::Tensor dsrc = at::empty({B, N_k, C}, d_out.options());
  at::Tensor dedge = w_de ? at::empty({B, N_q, K, C}, d_out.options()) : at::empty({0}, d_out.options());
  at::Tensor dgate = w_dg ? at::empty({B, N_q, K, C}, d_out.options()) : at::empty({0}, d_out.options());

  AfmMetalEdgeQueryV1 qv{};
  qv.struct_bytes = sizeof(qv);
  qv.op_kind = AFM_METAL_EDGE_OP_REDUCE_BWD;
  qv.B = checked_u32(B, "edge_reduce_bwd", "B");
  qv.N_q = checked_u32(N_q, "edge_reduce_bwd", "N_q");
  qv.N_k = checked_u32(N_k, "edge_reduce_bwd", "N_k");
  qv.K = checked_u32(K, "edge_reduce_bwd", "K");
  qv.H = 1u;
  qv.D_or_C = checked_u32(C, "edge_reduce_bwd", "C");
  qv.flags = flags;
  const uint64_t ws_bytes = afm_metal_edge_scratch_bytes_v1(&qv);
  TORCH_CHECK(ws_bytes > 0u, "edge_reduce_bwd: scratch planning failed: ", afm_metal_mpnn_sparse_last_error_v1());

  AfmMetalEdgeReduceBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.flags = flags;
  desc.reduce_op = static_cast<uint32_t>(reduce_op);
  desc.B = qv.B;
  desc.N_q = qv.N_q;
  desc.N_k = qv.N_k;
  desc.K = qv.K;
  desc.C = qv.D_or_C;
  desc.d_out = span_from_tensor(d_out, eb);
  desc.src_nodes = opt_span_from_tensor(src, eb);
  desc.nbr_idx = span_from_tensor(nbr_idx, 4u);
  desc.edge_feat = has_efeat_flag ? opt_span_from_tensor(efeat, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.gate = opt_span_from_tensor(gate, eb);
  desc.nbr_mask = opt_span_from_tensor(msk, 4u);
  desc.argmax_idx = is_max ? opt_span_from_tensor(am, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_src_nodes = span_from_tensor(dsrc, eb);
  desc.d_edge_feat = w_de ? span_from_tensor(dedge, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};
  desc.d_gate = w_dg ? span_from_tensor(dgate, eb) : AfmMetalSpanV1{nullptr, 0u, 0u};

  at::Tensor ws = alloc_mps_scratch_aligned256(ws_bytes, d_out, "edge_reduce_bwd", desc.scratch);
  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) { return afm_metal_edge_reduce_bwd_v1(dev, enc, &desc); },
      &afm_metal_mpnn_sparse_last_error_v1);
  return std::make_tuple(dsrc, dedge, dgate);
}

// ---------------------------------------------------------------------------
// Wave 5A Ops: Opt-In Metal W8A16 Quantization & Fused Dequant GEMM / SwiGLU
// ---------------------------------------------------------------------------

namespace {

AfmMetalW8PlanV1 make_w8_plan(
    int64_t format_in,
    int64_t scale_dtype_in,
    uint32_t flags,
    int64_t role_in,
    int64_t out_features_in,
    int64_t in_features_in,
    uint32_t m_tokens,
    AfmMetalW8RowV1& row_out,
    const char* op_name) {
  const uint32_t fmt = checked_u32(format_in, op_name, "format");
  const uint32_t sd_u32 = checked_u32(scale_dtype_in, op_name, "scale_dtype");
  TORCH_CHECK(sd_u32 <= static_cast<uint32_t>(AFM_METAL_W8_SCALE_UE8M0),
              op_name, ": invalid scale_dtype ", scale_dtype_in);
  const uint32_t role_u32 = checked_u32(role_in, op_name, "role");
  const uint32_t out_f = checked_u32(out_features_in, op_name, "out_features");
  const uint32_t in_f = checked_u32(in_features_in, op_name, "in_features");

  row_out = AfmMetalW8RowV1{};
  row_out.out_features = out_f;
  row_out.in_features = in_f;
  row_out.role = role_u32;
  row_out.scale_dtype = static_cast<uint8_t>(sd_u32);
  row_out.has_bias = ((flags & AFM_METAL_W8_FLAG_HAS_BIAS) != 0u) ? 1u : 0u;

  AfmMetalW8PlanV1 plan{};
  plan.struct_bytes = sizeof(AfmMetalW8PlanV1);
  plan.api_version = AFM_METAL_W8_VERSION;
  plan.format = fmt;
  plan.flags = flags;
  plan.m_tokens = m_tokens;
  plan.reserved = 0u;
  plan.slab_bytes = 0u;
  plan.row_desc = &row_out;
  return plan;
}

uint32_t w8_in_dtype_flag(c10::ScalarType st, const char* op_name) {
  switch (st) {
    case c10::kBFloat16: return 0u;
    case c10::kHalf:     return AFM_METAL_W8_FLAG_X_IN_FP16;
    case c10::kFloat:    return AFM_METAL_W8_FLAG_X_IN_FP32;
    default:
      TORCH_CHECK(false, op_name, ": unsupported input dtype ", st,
                  " (expected bfloat16, float16, or float32)");
  }
}

c10::ScalarType w8_out_scalar_type(uint32_t flags) {
  if ((flags & AFM_METAL_W8_FLAG_OUT_FP32) != 0u) return c10::kFloat;
  if ((flags & AFM_METAL_W8_FLAG_OUT_FP16) != 0u) return c10::kHalf;
  return c10::kBFloat16;
}

std::string w8_env_trimmed_lower(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr) return std::string();
  std::string out;
  for (const char* p = raw; *p != '\0'; ++p) {
    const unsigned char ch = static_cast<unsigned char>(*p);
    if (!std::isspace(ch)) {
      out.push_back(static_cast<char>(std::tolower(ch)));
    } else if (!out.empty()) {
      break;
    }
  }
  return out;
}

void check_w8_env_firewall(int64_t role_in, const char* op_name) {
  const std::string disabled = w8_env_trimmed_lower("AFM_DISABLE");
  TORCH_CHECK(
      !(disabled == "1" || disabled == "true" || disabled == "yes" || disabled == "on"),
      "ariax_formers_mps.", op_name,
      ": AFM_METAL_W8_ERR_PRECISION_FIREWALL: disabled by AFM_DISABLE");
  const std::string prec = w8_env_trimmed_lower("AFM_PRECISION");
  TORCH_CHECK(
      prec == "fast",
      "ariax_formers_mps.", op_name,
      ": AFM_METAL_W8_ERR_PRECISION_FIREWALL: requires AFM_PRECISION=fast (got '",
      prec.empty() ? "exact" : prec, "')");
  const std::string scope = w8_env_trimmed_lower("AFM_W8");
  TORCH_CHECK(
      scope == "esmc" || scope == "diff" || scope == "all",
      "ariax_formers_mps.", op_name,
      ": AFM_METAL_W8_ERR_PRECISION_FIREWALL: requires explicit AFM_W8 in {esmc, diff, all} (got '",
      scope, "')");
  if (role_in >= static_cast<int64_t>(AFM_METAL_W8_ROLE_ESMC_QKV) &&
      role_in <= static_cast<int64_t>(AFM_METAL_W8_ROLE_ESMC_FFN_DOWN)) {
    TORCH_CHECK(
        scope == "esmc" || scope == "all",
        "ariax_formers_mps.", op_name,
        ": AFM_METAL_W8_ERR_PRECISION_FIREWALL: role=", role_in,
        " incompatible with AFM_W8='", scope, "'");
  } else if (role_in >= static_cast<int64_t>(AFM_METAL_W8_ROLE_DIFF_QKV) &&
             role_in <= static_cast<int64_t>(AFM_METAL_W8_ROLE_DIFF_COND)) {
    TORCH_CHECK(
        scope == "diff" || scope == "all",
        "ariax_formers_mps.", op_name,
        ": AFM_METAL_W8_ERR_PRECISION_FIREWALL: role=", role_in,
        " incompatible with AFM_W8='", scope, "'");
  }
}

at::Tensor alloc_w8_slab_aligned256(
    uint64_t slab_bytes,
    const at::Tensor& like,
    const char* op_name,
    AfmMetalSpanV1& span_out) {
  TORCH_CHECK(
      slab_bytes > 0u &&
          slab_bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - AFM_METAL_W8_ALIGN,
      op_name, ": invalid W8 slab_bytes ", slab_bytes);
  auto byte_opts = like.options().dtype(c10::kByte).requires_grad(false);
  at::Tensor slab = at::zeros({static_cast<int64_t>(slab_bytes)}, byte_opts);
  span_out = span_from_tensor(slab, 1u);
  if ((span_out.offset & (AFM_METAL_W8_ALIGN - 1u)) != 0u) {
    // Handle sub-allocated MPS buffers whose base storage offset is not 256B aligned.
    at::Tensor raw = at::zeros({static_cast<int64_t>(slab_bytes + AFM_METAL_W8_ALIGN)}, byte_opts);
    const AfmMetalSpanV1 raw_sp = span_from_tensor(raw, 1u);
    const uint64_t rem = raw_sp.offset & (AFM_METAL_W8_ALIGN - 1u);
    const uint64_t pad = (rem == 0u) ? 0u : (AFM_METAL_W8_ALIGN - rem);
    slab = raw.narrow(0, static_cast<int64_t>(pad), static_cast<int64_t>(slab_bytes));
    span_out = span_from_tensor(slab, 1u);
    TORCH_CHECK((span_out.offset & (AFM_METAL_W8_ALIGN - 1u)) == 0u,
                op_name, ": failed to allocate 256B-aligned W8 slab");
  }
  return slab;
}

}  // namespace

int64_t op_w8_capabilities() {
  ensure_core_initialized();
  id<MTLDevice> dev = at::mps::MPSDevice::getInstance()->device();
  TORCH_CHECK(dev != nil, "No MPS Metal device available");
  return static_cast<int64_t>(afm_metal_w8_capabilities_v1((__bridge void*)dev));
}

at::Tensor op_w8_query(
    int64_t out_features,
    int64_t in_features,
    int64_t format,
    int64_t scale_dtype,
    int64_t flags_in,
    int64_t role) {
  const uint32_t flags = check_flags_u32(flags_in, AFM_METAL_W8_FLAG_ALL_KNOWN, "w8_query");
  AfmMetalW8RowV1 row{};
  AfmMetalW8PlanV1 plan = make_w8_plan(
      format, scale_dtype, flags, role, out_features, in_features, /*m_tokens=*/0u, row, "w8_query");
  const int32_t rc = afm_metal_w8_query_v1(&plan);
  TORCH_CHECK(rc == AFM_METAL_W8_OK,
              "w8_query failed (status=", rc, "): ", afm_metal_w8_last_error_v1());

  auto to_i64 = [](uint64_t v, const char* field) -> int64_t {
    TORCH_CHECK(v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "w8_query: ", field, " exceeds int64_t max: ", v);
    return static_cast<int64_t>(v);
  };
  at::Tensor out = at::empty({8}, at::TensorOptions().dtype(c10::kLong).device(c10::kCPU));
  int64_t* dst = out.data_ptr<int64_t>();
  dst[0] = to_i64(static_cast<uint64_t>(row.padded_in), "padded_in");
  dst[1] = to_i64(static_cast<uint64_t>(row.n_groups), "n_groups");
  dst[2] = to_i64(row.weight_off, "weight_off");
  dst[3] = to_i64(row.scale_off, "scale_off");
  dst[4] = to_i64(row.bias_off, "bias_off");
  dst[5] = to_i64(row.weight_bytes, "weight_bytes");
  dst[6] = to_i64(row.scale_bytes, "scale_bytes");
  dst[7] = to_i64(plan.slab_bytes, "slab_bytes");
  return out;
}

at::Tensor op_w8_pack(
    const at::Tensor& src_w_in,
    const std::optional<at::Tensor>& src_bias_opt,
    int64_t format,
    int64_t scale_dtype,
    int64_t flags_in,
    int64_t role) {
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_W8_FLAG_ALL_KNOWN, "w8_pack");
  const uint32_t in_dt_mask = AFM_METAL_W8_FLAG_X_IN_FP32 | AFM_METAL_W8_FLAG_X_IN_FP16;
  TORCH_CHECK((flags & in_dt_mask) != in_dt_mask,
              "w8_pack: conflicting X_IN_FP32 and X_IN_FP16 flags");

  const bool src_w_rg = src_w_in.requires_grad();
  const bool src_b_rg = src_bias_opt.has_value() && src_bias_opt->defined() && src_bias_opt->requires_grad();
  if (src_w_rg || src_b_rg) {
    flags |= AFM_METAL_W8_FLAG_REQUIRES_GRAD;
  }

  TORCH_CHECK(src_w_in.is_mps(), "w8_pack: src_w must reside on MPS device");
  TORCH_CHECK(src_w_in.dim() == 2, "w8_pack: src_w must be 2D [out_features, in_features]");
  const uint32_t src_dt_flag = w8_in_dtype_flag(src_w_in.scalar_type(), "w8_pack");
  const uint32_t caller_in_dt = flags & in_dt_mask;
  TORCH_CHECK(caller_in_dt == 0u || caller_in_dt == src_dt_flag,
              "w8_pack: X_IN dtype flags do not match src_w dtype ", src_w_in.scalar_type());
  flags = (flags & ~in_dt_mask) | src_dt_flag;

  const int64_t out_features = src_w_in.size(0);
  const int64_t in_features = src_w_in.size(1);

  auto bias_opt = ensure_opt_nonempty_mps_contig(src_bias_opt);
  const bool has_bias = bias_opt.has_value();
  const bool flag_has_bias = (flags & AFM_METAL_W8_FLAG_HAS_BIAS) != 0u;
  TORCH_CHECK(has_bias == flag_has_bias,
              "w8_pack: AFM_METAL_W8_FLAG_HAS_BIAS disagrees with src_bias presence");
  if (has_bias) {
    TORCH_CHECK(bias_opt->scalar_type() == c10::kFloat &&
                    bias_opt->dim() == 1 &&
                    bias_opt->size(0) == out_features,
                "w8_pack: src_bias must be 1D float32 [out_features]");
  }

  check_w8_env_firewall(role, "w8_pack");
  AfmMetalW8RowV1 row{};
  AfmMetalW8PlanV1 plan = make_w8_plan(
      format, scale_dtype, flags, role, out_features, in_features, /*m_tokens=*/0u, row, "w8_pack");
  const int32_t qrc = afm_metal_w8_query_v1(&plan);
  TORCH_CHECK(qrc == AFM_METAL_W8_OK,
              "w8_pack precision/layout validation failed (status=", qrc, "): ",
              afm_metal_w8_last_error_v1());

  at::Tensor src_w = ensure_mps_contig(src_w_in);
  TORCH_CHECK(
      at::isfinite(src_w).all().item<bool>(),
      "ariax_formers_mps.w8_pack: AFM_METAL_W8_ERR_NONFINITE_SCALE: non-finite values in weights/bias");
  if (has_bias) {
    TORCH_CHECK(
        at::isfinite(*bias_opt).all().item<bool>(),
        "ariax_formers_mps.w8_pack: AFM_METAL_W8_ERR_NONFINITE_SCALE: non-finite values in weights/bias");
  }
  const uint64_t src_eb = static_cast<uint64_t>(src_w.element_size());
  AfmMetalSpanV1 slab_span{};
  at::Tensor slab = alloc_w8_slab_aligned256(plan.slab_bytes, src_w, "w8_pack", slab_span);
  plan.x_or_src_w = span_from_tensor(src_w, src_eb);
  plan.out_or_bias = has_bias ? span_from_tensor(*bias_opt, 4u) : AfmMetalSpanV1{nullptr, 0u, 0u};
  plan.slab = slab_span;

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) {
        return static_cast<AfmMetalStatusV1>(afm_metal_w8_pack_v1(&plan, dev, enc));
      },
      &afm_metal_w8_last_error_v1);
  return slab;
}

at::Tensor op_w8_fwd(
    const at::Tensor& x_in,
    const at::Tensor& slab_in,
    int64_t out_features,
    int64_t in_features,
    int64_t format,
    int64_t scale_dtype,
    int64_t flags_in,
    int64_t role) {
  uint32_t flags = check_flags_u32(flags_in, AFM_METAL_W8_FLAG_ALL_KNOWN, "w8_fwd");
  const uint32_t in_dt_mask = AFM_METAL_W8_FLAG_X_IN_FP32 | AFM_METAL_W8_FLAG_X_IN_FP16;
  const uint32_t out_dt_mask = AFM_METAL_W8_FLAG_OUT_FP32 | AFM_METAL_W8_FLAG_OUT_FP16;
  TORCH_CHECK((flags & in_dt_mask) != in_dt_mask,
              "w8_fwd: conflicting X_IN_FP32 and X_IN_FP16 flags");
  TORCH_CHECK((flags & out_dt_mask) != out_dt_mask,
              "w8_fwd: conflicting OUT_FP32 and OUT_FP16 flags");

  if (x_in.requires_grad() || slab_in.requires_grad()) {
    flags |= AFM_METAL_W8_FLAG_REQUIRES_GRAD;
  }

  TORCH_CHECK(x_in.is_mps(), "w8_fwd: x must reside on MPS device");
  TORCH_CHECK(x_in.dim() >= 2, "w8_fwd: x must have rank >= 2");
  TORCH_CHECK(x_in.size(-1) == in_features,
              "w8_fwd: x last dim ", x_in.size(-1), " != in_features ", in_features);

  const uint32_t x_dt_flag = w8_in_dtype_flag(x_in.scalar_type(), "w8_fwd");
  // Normalize X_IN dtype flags from the actual activation tensor so metadata flags
  // recorded during w8_pack (e.g., packing FP32 weights) stay compatible with BF16/FP16 x.
  flags = (flags & ~in_dt_mask) | x_dt_flag;

  const int64_t m_tokens_i64 = (in_features > 0) ? (x_in.numel() / in_features) : 0;
  const uint32_t m_tokens = checked_u32(m_tokens_i64, "w8_fwd", "m_tokens");

  check_w8_env_firewall(role, "w8_fwd");
  AfmMetalW8RowV1 row{};
  AfmMetalW8PlanV1 plan = make_w8_plan(
      format, scale_dtype, flags, role, out_features, in_features, m_tokens, row, "w8_fwd");
  const int32_t qrc = afm_metal_w8_query_v1(&plan);
  TORCH_CHECK(qrc == AFM_METAL_W8_OK,
              "w8_fwd precision/layout validation failed (status=", qrc, "): ",
              afm_metal_w8_last_error_v1());

  at::Tensor slab = ensure_mps_slab_aligned256(slab_in, "w8_fwd");
  TORCH_CHECK(static_cast<uint64_t>(slab.numel()) >= plan.slab_bytes,
              "w8_fwd: slab has ", slab.numel(), " bytes, need >= ", plan.slab_bytes);

  const bool is_swiglu = (flags & AFM_METAL_W8_FLAG_SWIGLU) != 0u;
  const int64_t out_eff = is_swiglu ? (out_features / 2) : out_features;
  std::vector<int64_t> out_sizes(x_in.sizes().begin(), x_in.sizes().end());
  out_sizes.back() = out_eff;
  const c10::ScalarType out_st = w8_out_scalar_type(flags);
  auto out_opts = x_in.options().dtype(out_st).requires_grad(false);
  if (m_tokens == 0u) {
    return at::empty(out_sizes, out_opts);
  }

  at::Tensor x = ensure_mps_contig(x_in);
  at::Tensor out = at::empty(out_sizes, out_opts);
  const uint64_t x_eb = static_cast<uint64_t>(x.element_size());
  const uint64_t o_eb = static_cast<uint64_t>(out.element_size());

  plan.x_or_src_w = span_from_tensor(x, x_eb);
  plan.out_or_bias = span_from_tensor(out, o_eb);
  plan.slab = span_from_tensor(slab, 1u);

  run_batch_on_current_mps_encoder_with_err(
      [&](void* dev, void* enc) {
        return static_cast<AfmMetalStatusV1>(afm_metal_w8_fwd_v1(&plan, dev, enc));
      },
      &afm_metal_w8_last_error_v1);
  return out;
}

int64_t op_api_version() {
  return static_cast<int64_t>(afm_metal_api_version());
}

std::string op_shader_mode() {
  ensure_core_initialized();
  return std::string(afm_metal_shader_mode_v1());
}

int64_t op_modular_status() {
  ensure_core_initialized();
  return static_cast<int64_t>(afm_metal_query_modular_status_v1());
}

std::tuple<int64_t, int64_t, int64_t, int64_t> op_query_memory() {
  ensure_core_initialized();
  AfmMetalMemoryInfoV1 info{};
  info.struct_bytes = sizeof(info);
  AfmMetalStatusV1 st = afm_metal_query_memory_v1(&info);
  TORCH_CHECK(st == AFM_METAL_OK, "afm_metal_query_memory_v1 failed: ", afm_metal_last_error_v1());
  return std::make_tuple(
      static_cast<int64_t>(info.has_unified_memory),
      static_cast<int64_t>(info.recommended_max_working_set_bytes),
      static_cast<int64_t>(info.current_allocated_bytes),
      static_cast<int64_t>(info.max_buffer_length_bytes));
}

std::tuple<bool, bool, int64_t> op_check_memory_fit(int64_t requested_bytes, int64_t headroom_bytes) {
  ensure_core_initialized();
  uint32_t fits = 0u;
  uint32_t chunked = 0u;
  AfmMetalStatusV1 st = afm_metal_check_memory_fit_v1(
      static_cast<uint64_t>(requested_bytes < 0 ? 0 : requested_bytes),
      static_cast<uint64_t>(headroom_bytes < 0 ? 0 : headroom_bytes),
      &fits,
      &chunked);
  return std::make_tuple(fits != 0u, chunked != 0u, static_cast<int64_t>(st));
}

} // namespace

TORCH_LIBRARY(ariax_formers_mps, m) {
  m.def("api_version() -> int");
  m.def("shader_mode() -> str");
  m.def("modular_status() -> int");
  m.def("query_memory() -> (int, int, int, int)");
  m.def("check_memory_fit(int requested_bytes, int headroom_bytes) -> (bool, bool, int)");
  m.def("pair_swiglu(Tensor x, Tensor? ln_gamma, Tensor? ln_beta, Tensor w_gate, Tensor w_value, Tensor w_down, Tensor? b_down, Tensor? residual, float eps) -> Tensor");
  m.def("triattn_fwd(Tensor q, Tensor k, Tensor v, Tensor? pair_bias, Tensor? mask, Tensor? gate, bool is_ending, bool bias_bhlh, bool bias_transpose, bool write_lse, float scale) -> (Tensor, Tensor)");
  m.def("trimul_in_pre(Tensor a_proj, Tensor ga_proj, Tensor b_proj, Tensor gb_proj, Tensor? mask) -> (Tensor, Tensor, Tensor)");
  m.def("trimul_in_fused(Tensor z, Tensor? mask, Tensor ln_gamma, Tensor ln_beta, Tensor w_a, Tensor? b_a, Tensor w_ga, Tensor? b_ga, Tensor w_b, Tensor? b_b, Tensor w_gb, Tensor? b_gb, bool write_xnorm, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("trimul_out_gate(Tensor c_in, Tensor ln_gamma, Tensor ln_beta, Tensor? w_out, Tensor? b_out, Tensor g_out, Tensor? residual, float eps) -> Tensor");
  m.def("esmc_attn(Tensor q, Tensor k, Tensor v, Tensor? q_norm_gamma, Tensor? k_norm_gamma, Tensor? q_norm_beta, Tensor? k_norm_beta, Tensor? key_mask_u8, Tensor? seq_id_i32, int norm_kind, bool use_rope, bool rope_interleaved, bool causal, bool write_lse, float scale, float rope_base, float eps) -> (Tensor, Tensor)");
  m.def("mpnn_decode(Tensor(a!) h_V, Tensor h_E, Tensor E_idx, Tensor(a!) h_S, Tensor(a!) decided, Tensor order, Tensor w1, Tensor b1, Tensor w2, Tensor b2, Tensor w3, Tensor b3, Tensor ln1_g, Tensor ln1_b, Tensor w_ff1, Tensor b_ff1, Tensor w_ff2, Tensor b_ff2, Tensor ln2_g, Tensor ln2_b, Tensor w_out, Tensor b_out, Tensor? w_s, Tensor? bias, Tensor? gumbel, Tensor? omit_mask, int sample_vocab, int step_start, int num_steps, int act_kind, bool write_logits, float msg_scale, float temp, float eps) -> (Tensor, Tensor)");
  m.def("flash_ipa_fwd(Tensor q_scalar, Tensor k_scalar, Tensor v_scalar, Tensor? q_pts, Tensor? k_pts, Tensor v_pts, Tensor rot, Tensor trans, Tensor head_weights, Tensor? pair_bias, Tensor? z, Tensor? mask, bool raw_head_weights, bool no_pair_term_scale, bool write_pts_norm, bool write_lse, float logit_scale_scalar, float logit_scale_point, float logit_scale_pair, float norm_eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("gemm(Tensor x, Tensor w, Tensor? bias, Tensor? residual, Tensor? gate, Tensor? ln_gamma, Tensor? ln_beta, bool gate_silu, bool act_relu, bool act_silu, float eps, float alpha) -> Tensor");
  m.def("pair_relu(Tensor x, Tensor? ln_gamma, Tensor? ln_beta, Tensor w1, Tensor? b1, Tensor w2, Tensor? b2, Tensor? residual, float eps) -> Tensor");
  m.def("single_apb_fwd(Tensor q, Tensor k, Tensor v, Tensor? pair_bias, Tensor? seq_mask, Tensor? gate, bool bias_bhlh, bool write_lse, float scale) -> (Tensor, Tensor)");
  m.def("trimul_full(Tensor z, Tensor? mask, Tensor? ln_in_g, Tensor? ln_in_b, Tensor w_a, Tensor w_ga, Tensor w_b, Tensor w_gb, Tensor? ln_out_g, Tensor? ln_out_b, Tensor w_out, Tensor w_g, Tensor? residual, bool is_incoming, int c_chunk, float eps_in, float eps_out) -> Tensor");
  m.def("pairformer_stack_fwd(Tensor z, Tensor? s, Tensor? pair_mask, Tensor? seq_mask, Tensor?[] block_weights, int n_blocks, int n_passes, int c_m, int h_ta, int d_ta, int h_z_ff, int h_s, int d_s, int h_s_ff, int flags, float eps) -> (Tensor, Tensor?)");
  m.def("esmc_stack_fwd(Tensor x, Tensor cos_buf, Tensor sin_buf, Tensor? mask_or_seqid, Tensor? final_ln_g, Tensor? final_ln_b, Tensor?[] block_weights, float[] attn_res_scales, float[] ffn_res_scales, float[] s_combine_weights, int n_blocks, int h, int d, int h_ff, int norm_kind, int flags, float eps, float scale, float s_combine_w0, Tensor? combine_ln_g=None, Tensor? combine_ln_b=None, float combine_ln_eps=0.0, bool combine_post_final_ln=False) -> (Tensor, Tensor?)");
  m.def("opm_fwd(Tensor m, Tensor? ln_g, Tensor? ln_b, Tensor w_a, Tensor? b_a, Tensor w_b, Tensor? b_b, Tensor w_out, Tensor? b_out, Tensor? msa_mask, Tensor? z_in, float eps, float opm_eps, int flags, int chunk_s) -> Tensor");
  m.def("msa_pwa_fwd(Tensor m, Tensor z, Tensor? m_ln_g, Tensor? m_ln_b, Tensor? z_ln_g, Tensor? z_ln_b, Tensor w_v, Tensor w_g, Tensor w_b, Tensor w_o, Tensor? b_o, Tensor? pair_mask, Tensor? seq_mask, float eps, int flags, int chunk_s, int n_heads, int head_dim) -> Tensor");
  m.def("msa_attn_fwd(Tensor q, Tensor k, Tensor v, Tensor? pair_bias, Tensor? mask, Tensor? gate, bool is_col, float scale, bool write_lse) -> (Tensor, Tensor)");
  m.def("msa_stack_fwd(Tensor m, Tensor z, Tensor? msa_mask, Tensor? pair_mask, Tensor? seq_mask, Tensor?[] flat_weights, int n_blocks, int c_o, int h_pwa, int d_pwa, int h_m_ff, int c_m_tm, int h_ta, int d_ta, int h_z_ff, int flags, float eps, float opm_eps, int chunk_s) -> (Tensor, Tensor)");
  m.def("template_stack_fwd(Tensor tmpl, Tensor? pair_mask, Tensor? tmpl_mask, Tensor?[] flat_weights, Tensor? out_ln_g, Tensor? out_ln_b, Tensor? tail_w, Tensor? tail_b, int n_blocks, int c_m_tm, int h_ta, int d_ta, int h_pt_ff, int c_z_out, int flags, float eps) -> Tensor");
  m.def("adaln_fwd(Tensor x, Tensor? s_cond, Tensor? s_ln_g, Tensor? s_ln_b, Tensor? w_s, Tensor? b_s, Tensor? w_b, Tensor? b_b, Tensor? scale_in, Tensor? shift_in, float eps, int flags) -> Tensor");
  m.def("cond_trans_fwd(Tensor a, Tensor s_cond, Tensor? s_ln_g, Tensor? s_ln_b, Tensor w_s, Tensor? b_s, Tensor w_b, Tensor? b_b, Tensor w_gate, Tensor w_val, Tensor w_down, Tensor w_out_gate, Tensor? b_out_gate, float eps, int flags) -> Tensor");
  m.def("atom_window_attn_fwd(Tensor q, Tensor k, Tensor v, Tensor? pair_bias, Tensor? mask, Tensor? gate, int window_radius, int flags, float scale, bool write_lse) -> (Tensor, Tensor)");
  m.def("diff_transformer_fwd(Tensor a, Tensor s_cond, Tensor? z, Tensor? hoisted_bias, Tensor? seq_mask, Tensor?[] flat_weights, int n_blocks, int n_heads, int head_dim, int h_ff, int flags, float eps, float scale) -> Tensor");
  m.def("horn_align_fwd(Tensor x_src, Tensor x_dst, Tensor? weights, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("edm_step_fwd(Tensor x, Tensor x_denoised, Tensor sigma_sched, int step_idx, int key0, int key1, int key2, int key3, float gamma, float noise_scale, float step_scale, float sigma_data, int flags) -> (Tensor, Tensor, Tensor)");
  m.def("triattn_bwd(Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, Tensor d_out, Tensor? pair_bias, Tensor? mask, Tensor? gate, bool is_ending, bool bias_bhlh, bool bias_transpose, float scale, bool need_dq, bool need_dk, bool need_dv, bool need_dbias, bool need_dgate) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("single_apb_bwd(Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, Tensor d_out, Tensor? pair_bias, Tensor? seq_mask, Tensor? gate, bool bias_bhlh, float scale, bool need_dq, bool need_dk, bool need_dv, bool need_dbias, bool need_dgate) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("pair_swiglu_bwd(Tensor x, Tensor w_gate, Tensor w_val, Tensor w_down, Tensor? ln_g, Tensor? ln_b, Tensor d_out, float eps, bool has_ln, bool has_ln_bias, bool need_dx, bool need_dwg, bool need_dwv, bool need_dwd, bool need_dbd, bool need_dlng, bool need_dlnb) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("trimul_bwd(Tensor z_in, Tensor? ln_in_g, Tensor? ln_in_b, Tensor w_a, Tensor w_ga, Tensor w_b, Tensor w_gb, Tensor? ln_out_g, Tensor? ln_out_b, Tensor w_out, Tensor w_g, Tensor? mask, Tensor d_out, bool is_incoming, bool add_residual, float eps_in, float eps_out, bool need_dz, bool need_dweights) -> Tensor[]");
  m.def("ipa_fwd_v2(Tensor q_s, Tensor k_s, Tensor v_s, Tensor? q_pts, Tensor? k_pts, Tensor? v_pts, Tensor? rot, Tensor? trans, Tensor? head_w, Tensor? pair_bias, Tensor? z, Tensor? mask, int flags, float s_sc, float s_pt, float s_pr, float eps, bool write_lse) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("ipa_bwd_v2(Tensor q_s, Tensor k_s, Tensor v_s, Tensor? q_pts, Tensor? k_pts, Tensor? v_pts, Tensor? rot, Tensor? trans, Tensor? head_w, Tensor? pair_bias, Tensor? z, Tensor? mask, Tensor? out_s, Tensor? out_pts_l, Tensor? out_pts_n, Tensor lse, Tensor? d_out_s, Tensor? d_out_pts_l, Tensor? d_out_pts_n, Tensor? d_out_z, int flags, float s_sc, float s_pt, float s_pr, float eps, int need_mask_i64) -> Tensor[]");
  m.def("structure_module_fwd(Tensor s, Tensor z, Tensor? rot, Tensor? trans, Tensor? mask, Tensor?[] flat_weights, int n_iters, int n_weight_layers, int h_ipa, int c_h, int n_qp, int n_vp, int flags, float eps, float ipa_eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("mpnn_encode_fwd(Tensor slab, Tensor? X_backbone, Tensor mask, Tensor? residue_idx, Tensor? chain_labels, Tensor? h_V_in, Tensor? h_E_in, Tensor? E_idx_in, int B, int L, int K, int flags, float scale, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("mpnn_decode_sample_fwd(Tensor slab, Tensor h_V_enc, Tensor h_E_enc, Tensor E_idx, Tensor mask, Tensor chain_mask, Tensor S_in, Tensor? decoding_order, Tensor? bias, Tensor? temperature, Tensor? omit_aa_mask, Tensor? group_offsets, Tensor? group_nodes, Tensor? group_weights, Tensor? u_or_gumbel, int seed, int rng_offset, int sample_mode, int flags, float scale, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("mpnn_full_fwd(Tensor slab, Tensor? X_backbone, Tensor mask, Tensor? residue_idx, Tensor? chain_labels, Tensor? h_V_in, Tensor? h_E_in, Tensor? E_idx_in, Tensor chain_mask, Tensor S_in, Tensor? decoding_order, Tensor? bias, Tensor? temperature, Tensor? omit_aa_mask, Tensor? group_offsets, Tensor? group_nodes, Tensor? group_weights, Tensor? u_or_gumbel, int K, int seed, int rng_offset, int sample_mode, int flags, float scale, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("edge_knn_build(Tensor coords_q, Tensor coords_k, Tensor? mask_q, Tensor? mask_k, int K, int num_rbf, float rbf_min, float rbf_max, float rbf_sigma, float eps, int flags) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("edge_attn_fwd(Tensor q, Tensor k, Tensor v, Tensor nbr_idx, Tensor? edge_bias, Tensor? nbr_mask, float scale, int flags) -> (Tensor, Tensor)");
  m.def("edge_attn_bwd(Tensor q, Tensor k, Tensor v, Tensor nbr_idx, Tensor? edge_bias, Tensor? nbr_mask, Tensor? out, Tensor? lse, Tensor d_out, float scale, int flags, bool need_dbias) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("edge_reduce_fwd(Tensor src, Tensor nbr_idx, Tensor? edge_feat, Tensor? gate, Tensor? nbr_mask, int reduce_op, int flags) -> (Tensor, Tensor)");
  m.def("edge_reduce_bwd(Tensor? src, Tensor nbr_idx, Tensor? edge_feat, Tensor? gate, Tensor? nbr_mask, Tensor? argmax_idx, Tensor d_out, int reduce_op, int flags, bool need_dedge, bool need_dgate) -> (Tensor, Tensor, Tensor)");
  m.def("w8_capabilities() -> int");
  m.def("w8_query(int out_features, int in_features, int format, int scale_dtype, int flags, int role) -> Tensor");
  m.def("w8_pack(Tensor src_w, Tensor? src_bias, int format, int scale_dtype, int flags, int role) -> Tensor");
  m.def("w8_fwd(Tensor x, Tensor slab, int out_features, int in_features, int format, int scale_dtype, int flags, int role) -> Tensor");
}

TORCH_LIBRARY_IMPL(ariax_formers_mps, CompositeExplicitAutograd, m) {
  m.impl("api_version", &op_api_version);
  m.impl("shader_mode", &op_shader_mode);
  m.impl("modular_status", &op_modular_status);
  m.impl("query_memory", &op_query_memory);
  m.impl("check_memory_fit", &op_check_memory_fit);
  m.impl("w8_capabilities", &op_w8_capabilities);
  m.impl("w8_query", &op_w8_query);
}

TORCH_LIBRARY_IMPL(ariax_formers_mps, MPS, m) {
  m.impl("pair_swiglu", &op_pair_swiglu);
  m.impl("triattn_fwd", &op_triattn_fwd);
  m.impl("trimul_in_pre", &op_trimul_in_pre);
  m.impl("trimul_in_fused", &op_trimul_in_fused);
  m.impl("trimul_out_gate", &op_trimul_out_gate);
  m.impl("esmc_attn", &op_esmc_attn);
  m.impl("mpnn_decode", &op_mpnn_decode);
  m.impl("flash_ipa_fwd", &op_flash_ipa_fwd);
  m.impl("gemm", &op_gemm);
  m.impl("pair_relu", &op_pair_relu);
  m.impl("single_apb_fwd", &op_single_apb_fwd);
  m.impl("trimul_full", &op_trimul_full);
  m.impl("pairformer_stack_fwd", &op_pairformer_stack_fwd);
  m.impl("esmc_stack_fwd", &op_esmc_stack_fwd);
  m.impl("opm_fwd", &op_opm_fwd);
  m.impl("msa_pwa_fwd", &op_msa_pwa_fwd);
  m.impl("msa_attn_fwd", &op_msa_attn_fwd);
  m.impl("msa_stack_fwd", &op_msa_stack_fwd);
  m.impl("template_stack_fwd", &op_template_stack_fwd);
  m.impl("adaln_fwd", &op_adaln_fwd);
  m.impl("cond_trans_fwd", &op_cond_trans_fwd);
  m.impl("atom_window_attn_fwd", &op_atom_window_attn_fwd);
  m.impl("diff_transformer_fwd", &op_diff_transformer_fwd);
  m.impl("horn_align_fwd", &op_horn_align_fwd);
  m.impl("edm_step_fwd", &op_edm_step_fwd);
  m.impl("triattn_bwd", &op_triattn_bwd);
  m.impl("single_apb_bwd", &op_single_apb_bwd);
  m.impl("pair_swiglu_bwd", &op_pair_swiglu_bwd);
  m.impl("trimul_bwd", &op_trimul_bwd);
  m.impl("ipa_fwd_v2", &op_ipa_fwd_v2);
  m.impl("ipa_bwd_v2", &op_ipa_bwd_v2);
  m.impl("structure_module_fwd", &op_structure_module_fwd);
  m.impl("mpnn_encode_fwd", &op_mpnn_encode_fwd);
  m.impl("mpnn_decode_sample_fwd", &op_mpnn_decode_sample_fwd);
  m.impl("mpnn_full_fwd", &op_mpnn_full_fwd);
  m.impl("edge_knn_build", &op_edge_knn_build);
  m.impl("edge_attn_fwd", &op_edge_attn_fwd);
  m.impl("edge_attn_bwd", &op_edge_attn_bwd);
  m.impl("edge_reduce_fwd", &op_edge_reduce_fwd);
  m.impl("edge_reduce_bwd", &op_edge_reduce_bwd);
  m.impl("w8_pack", &op_w8_pack);
  m.impl("w8_fwd", &op_w8_fwd);
}
