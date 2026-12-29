/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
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

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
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

template <typename Fn>
void run_on_current_mps_encoder(Fn&& fn) {
  ensure_core_initialized();
  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  TORCH_CHECK(stream != nullptr, "No active MPSStream");
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^{
    // End any prior coalesced encoder cleanly before dispatching our compute pass.
    // Never call [encoder endEncoding], [cmdBuf commit], or waitUntilCompleted!
    stream->endKernelCoalescing();
    id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
    TORCH_CHECK(encoder != nil, "Failed to obtain MPSStream compute command encoder");
    AfmMetalStatusV1 st = fn((__bridge void*)encoder);
    TORCH_CHECK(st == AFM_METAL_OK, "Metal core op failed: ", afm_metal_last_error_v1());
    maybe_mark_work_encoded(stream);
  });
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
  const uint32_t dt = scalar_type_to_afm_dtype(x.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(x.element_size());
  TORCH_CHECK(wg.scalar_type() == x.scalar_type() &&
                  wv.scalar_type() == x.scalar_type() &&
                  wd.scalar_type() == x.scalar_type(),
              "x and weights must share dtype");

  at::Tensor out = at::empty(x.sizes(), x.options());

  uint32_t flags = 0u;
  if (lg.has_value() && lb.has_value()) flags |= AFM_METAL_PSWIGLU_FLAG_HAS_LN;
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
  const int64_t B = q.size(0);
  const int64_t L = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  const uint32_t dt = scalar_type_to_afm_dtype(q.scalar_type());
  const uint64_t eb = static_cast<uint64_t>(q.element_size());
  const bool full_ln = (norm_kind == AFM_METAL_ESMC_NORM_FULL_DIM_LN);

  at::Tensor out = at::empty(q.sizes(), q.options());
  at::Tensor lse = write_lse
      ? at::empty({B, L, H}, q.options().dtype(c10::kFloat))
      : at::empty({0}, q.options().dtype(c10::kFloat));
  at::Tensor q_stats = full_ln
      ? at::empty({B, L, 2}, q.options().dtype(c10::kFloat))
      : at::empty({0}, q.options().dtype(c10::kFloat));
  at::Tensor k_stats = full_ln
      ? at::empty({B, L, 2}, q.options().dtype(c10::kFloat))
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
  if (full_ln) {
    desc.q_stats = span_from_tensor(q_stats, 4u);
    desc.k_stats = span_from_tensor(k_stats, 4u);
  }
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
      ? at::empty({B, L, vocab}, h_V.options().dtype(c10::kFloat))
      : at::empty({0}, h_V.options().dtype(c10::kFloat));
  at::Tensor tokens_out = at::empty({B, L}, h_V.options().dtype(c10::kInt));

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

int64_t op_api_version() {
  return static_cast<int64_t>(afm_metal_api_version());
}

std::string op_shader_mode() {
  ensure_core_initialized();
  return std::string(afm_metal_shader_mode_v1());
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
}

TORCH_LIBRARY_IMPL(ariax_formers_mps, CompositeExplicitAutograd, m) {
  m.impl("api_version", &op_api_version);
  m.impl("shader_mode", &op_shader_mode);
  m.impl("query_memory", &op_query_memory);
  m.impl("check_memory_fit", &op_check_memory_fit);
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
}
