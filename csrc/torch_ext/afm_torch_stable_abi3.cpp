/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
/*
 * True PyTorch Stable ABI (torch/csrc/stable) + Python Limited API (ABI3) bridge.
 *
 * Architectural invariants:
 *   1. ZERO pybind11 headers or symbols.
 *   2. ZERO libtorch_python.so coupling (uses only torch/csrc/stable C shim +
 *      CPython Limited API Py_LIMITED_API=0x030a0000).
 *   3. Targets TORCH_VERSION_2_10_0 by default so a single compiled DSO works
 *      across PyTorch 2.10+ releases without recompiling per Torch minor.
 *   4. Delegates compute to libariax_formers_core pure C-ABI entrypoints when
 *      compiled with -DAFM_TORCH_HAS_CUDA=1; compiles cleanly in CPU-stub mode
 *      with zero CUDA headers otherwise.
 *   5. Exposes:
 *        - Pure C Limited-API module init: PyInit_afm_torch_stable_abi3
 *        - STABLE_TORCH_LIBRARY(ariax_formers_stable, ...) op registrations
 *        - Direct C-ABI raw-pointer dispatch: afm_torch_stable_*
 */
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030a0000
#endif

#ifndef TORCH_TARGET_VERSION
#define TORCH_TARGET_VERSION 0x020A000000000000ULL
#endif

#include <Python.h>

#include <torch/csrc/stable/version.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor_struct.h>
#include <torch/csrc/stable/tensor_inl.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/stableivalue_conversions.h>

#include "abi/afm_core_api.h"
#include "abi/afm_ipa_api.h"
#include "abi/afm_sparse_edge_api.h"
#include "abi/afm_mpnn_api.h"

#include <cstdint>
#include <cstring>

#ifndef AFM_STABLE_EXPORT
#if defined(_WIN32)
#define AFM_STABLE_EXPORT __declspec(dllexport)
#else
#define AFM_STABLE_EXPORT __attribute__((visibility("default")))
#endif
#endif

#ifdef AFM_TORCH_HAS_CUDA
#define AFM_STABLE_HAS_CUDA_INT 1
#else
#define AFM_STABLE_HAS_CUDA_INT 0
#endif

#define AFM_STABLE_BRIDGE_API_VERSION 1u

extern "C" {

/* Packed raw-pointer argument block for afm_mpnn_sample_fwd dispatch. */
typedef struct AfmStableMpnnSampleArgsV1 {
  uint32_t struct_bytes;
  uint32_t num_groups;
  const AfmMpnnConfig* cfg;
  const void* slab;
  const float* X_backbone;
  const float* mask;
  const int32_t* residue_idx;
  const int32_t* chain_labels;
  const float* chain_mask;
  const int32_t* S_true;
  const int32_t* decoding_order;
  const float* bias_per_res;
  const float* temperature_per_res;
  const uint8_t* omit_mask;
  const int32_t* group_offsets;
  const int32_t* group_nodes;
  const float* group_weights;
  const float* external_u_or_gumbel;
  uint64_t seed;
  uint64_t rng_offset;
  int32_t* S_out;
  float* probs_out;
  float* log_probs_out;
  void* ws;
} AfmStableMpnnSampleArgsV1;

static_assert(
    sizeof(AfmStableMpnnSampleArgsV1) == 184,
    "AfmStableMpnnSampleArgsV1 LP64 size mismatch");
static_assert(
    offsetof(AfmStableMpnnSampleArgsV1, cfg) == 8,
    "AfmStableMpnnSampleArgsV1.cfg LP64 offset mismatch");

AFM_STABLE_EXPORT uint32_t afm_torch_stable_abi_version(void) {
  return AFM_STABLE_BRIDGE_API_VERSION;
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_has_cuda(void) {
  return AFM_STABLE_HAS_CUDA_INT;
}

AFM_STABLE_EXPORT uint32_t afm_torch_stable_core_api_version(void) {
#ifdef AFM_TORCH_HAS_CUDA
  return afm_core_api_version();
#else
  return 0u;
#endif
}

AFM_STABLE_EXPORT uint32_t afm_torch_stable_core_compiled_arch_id(void) {
#ifdef AFM_TORCH_HAS_CUDA
  return afm_core_compiled_arch_id();
#else
  return 0u;
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_ipa_fwd(
    const AfmIpaFwdArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmIpaFwdArgsV1)) {
    return static_cast<int32_t>(AFM_IPA_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_ipa_fwd(args, stream);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_IPA_ERR_UNSUPPORTED);
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_ipa_bwd(
    const AfmIpaBwdArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmIpaBwdArgsV1)) {
    return static_cast<int32_t>(AFM_IPA_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_ipa_bwd(args, stream);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_IPA_ERR_UNSUPPORTED);
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_edge_knn_build(
    const AfmEdgeKnnArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmEdgeKnnArgsV1)) {
    return static_cast<int32_t>(AFM_EDGE_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_edge_knn_build(args, stream);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_EDGE_ERR_UNSUPPORTED);
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_edge_attn_fwd(
    const AfmEdgeAttnFwdArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmEdgeAttnFwdArgsV1)) {
    return static_cast<int32_t>(AFM_EDGE_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_edge_attn_fwd(args, stream);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_EDGE_ERR_UNSUPPORTED);
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_edge_attn_bwd(
    const AfmEdgeAttnBwdArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmEdgeAttnBwdArgsV1)) {
    return static_cast<int32_t>(AFM_EDGE_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_edge_attn_bwd(args, stream);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_EDGE_ERR_UNSUPPORTED);
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_edge_reduce_fwd(
    const AfmEdgeReduceFwdArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmEdgeReduceFwdArgsV1)) {
    return static_cast<int32_t>(AFM_EDGE_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_edge_message_reduce_fwd(args, stream);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_EDGE_ERR_UNSUPPORTED);
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_edge_reduce_bwd(
    const AfmEdgeReduceBwdArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmEdgeReduceBwdArgsV1)) {
    return static_cast<int32_t>(AFM_EDGE_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_edge_message_reduce_bwd(args, stream);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_EDGE_ERR_UNSUPPORTED);
#endif
}

AFM_STABLE_EXPORT int32_t afm_torch_stable_mpnn_sample_fwd(
    const AfmStableMpnnSampleArgsV1* args,
    void* stream) {
  if (args == nullptr || args->struct_bytes != sizeof(AfmStableMpnnSampleArgsV1)) {
    return static_cast<int32_t>(AFM_MPNN_ERR_INVALID_ARG);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return afm_mpnn_sample_fwd(
      stream,
      args->cfg,
      args->slab,
      args->X_backbone,
      args->mask,
      args->residue_idx,
      args->chain_labels,
      args->chain_mask,
      args->S_true,
      args->decoding_order,
      args->bias_per_res,
      args->temperature_per_res,
      args->omit_mask,
      args->num_groups,
      args->group_offsets,
      args->group_nodes,
      args->group_weights,
      args->external_u_or_gumbel,
      args->seed,
      args->rng_offset,
      args->S_out,
      args->probs_out,
      args->log_probs_out,
      args->ws);
#else
  (void)stream;
  return static_cast<int32_t>(AFM_MPNN_ERR_UNSUPPORTED);
#endif
}

}  /* extern "C" */

namespace {

inline int64_t stable_core_version() {
  return static_cast<int64_t>(afm_torch_stable_core_api_version());
}

inline int64_t stable_core_arch_id() {
  return static_cast<int64_t>(afm_torch_stable_core_compiled_arch_id());
}

inline int64_t stable_has_cuda() {
  return static_cast<int64_t>(afm_torch_stable_has_cuda());
}

inline int64_t stable_tensor_data_ptr(torch::stable::Tensor t) {
  if (!t.defined()) {
    return 0;
  }
  const torch::stable::Device dev = t.device();
  (void)dev;
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(t.const_data_ptr()));
}

inline int64_t stable_current_device_index() {
  return static_cast<int64_t>(torch::stable::accelerator::getCurrentDeviceIndex());
}

inline int64_t stable_ipa_fwd_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_ipa_fwd(
      reinterpret_cast<const AfmIpaFwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int64_t stable_ipa_bwd_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_ipa_bwd(
      reinterpret_cast<const AfmIpaBwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int64_t stable_edge_knn_build_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_edge_knn_build(
      reinterpret_cast<const AfmEdgeKnnArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int64_t stable_edge_attn_fwd_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_edge_attn_fwd(
      reinterpret_cast<const AfmEdgeAttnFwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int64_t stable_edge_attn_bwd_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_edge_attn_bwd(
      reinterpret_cast<const AfmEdgeAttnBwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int64_t stable_edge_reduce_fwd_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_edge_reduce_fwd(
      reinterpret_cast<const AfmEdgeReduceFwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int64_t stable_edge_reduce_bwd_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_edge_reduce_bwd(
      reinterpret_cast<const AfmEdgeReduceBwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int64_t stable_mpnn_sample_fwd_raw(int64_t args_ptr, int64_t stream_ptr) {
  return static_cast<int64_t>(afm_torch_stable_mpnn_sample_fwd(
      reinterpret_cast<const AfmStableMpnnSampleArgsV1*>(static_cast<uintptr_t>(args_ptr)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))));
}

inline int set_dict_u64(PyObject* dict, const char* key, uint64_t value) {
  PyObject* obj = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(value));
  if (obj == nullptr) {
    return -1;
  }
  const int rc = PyDict_SetItemString(dict, key, obj);
  Py_DECREF(obj);
  return rc;
}

inline int set_dict_str(PyObject* dict, const char* key, const char* value) {
  PyObject* obj = PyUnicode_FromString(value);
  if (obj == nullptr) {
    return -1;
  }
  const int rc = PyDict_SetItemString(dict, key, obj);
  Py_DECREF(obj);
  return rc;
}

inline int set_dict_bool(PyObject* dict, const char* key, int value) {
  PyObject* obj = PyBool_FromLong(value ? 1L : 0L);
  if (obj == nullptr) {
    return -1;
  }
  const int rc = PyDict_SetItemString(dict, key, obj);
  Py_DECREF(obj);
  return rc;
}

PyObject* py_abi_info(PyObject* /*self*/, PyObject* /*args*/) {
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  if (set_dict_str(d, "bridge", "torch_stable_abi3") < 0 ||
      set_dict_u64(d, "bridge_api_version", AFM_STABLE_BRIDGE_API_VERSION) < 0 ||
      set_dict_u64(d, "py_limited_api", Py_LIMITED_API) < 0 ||
      set_dict_u64(d, "torch_target_version", TORCH_TARGET_VERSION) < 0 ||
      set_dict_u64(d, "torch_abi_version", TORCH_ABI_VERSION) < 0 ||
      set_dict_bool(d, "has_cuda", AFM_STABLE_HAS_CUDA_INT) < 0 ||
      set_dict_u64(d, "core_api_version", afm_torch_stable_core_api_version()) < 0 ||
      set_dict_u64(d, "core_compiled_arch_id", afm_torch_stable_core_compiled_arch_id()) < 0 ||
      set_dict_u64(d, "ipa_api_version", AFM_IPA_API_VERSION) < 0 ||
      set_dict_u64(d, "edge_api_version", AFM_EDGE_API_VERSION) < 0 ||
      set_dict_u64(d, "mpnn_api_version", AFM_MPNN_API_VERSION) < 0 ||
      set_dict_u64(d, "mpnn_sample_args_bytes", sizeof(AfmStableMpnnSampleArgsV1)) < 0) {
    Py_DECREF(d);
    return nullptr;
  }
  return d;
}

PyObject* py_core_api_version(PyObject* /*self*/, PyObject* /*args*/) {
  return PyLong_FromUnsignedLong(afm_torch_stable_core_api_version());
}

PyObject* py_core_compiled_arch_id(PyObject* /*self*/, PyObject* /*args*/) {
  return PyLong_FromUnsignedLong(afm_torch_stable_core_compiled_arch_id());
}

PyObject* py_has_cuda(PyObject* /*self*/, PyObject* /*args*/) {
  return PyBool_FromLong(AFM_STABLE_HAS_CUDA_INT ? 1L : 0L);
}

PyObject* py_dispatch_raw_ptr(PyObject* /*self*/, PyObject* args) {
  const char* op_name = nullptr;
  unsigned long long args_ptr = 0ULL;
  unsigned long long stream_ptr = 0ULL;
  if (!PyArg_ParseTuple(args, "sK|K", &op_name, &args_ptr, &stream_ptr)) {
    return nullptr;
  }
  if (args_ptr == 0ULL) {
    PyErr_SetString(PyExc_ValueError, "args_ptr must be non-zero");
    return nullptr;
  }
  void* stream = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr));
  int32_t rc = -1;
  if (std::strcmp(op_name, "afm_ipa_fwd") == 0) {
    rc = afm_torch_stable_ipa_fwd(
        reinterpret_cast<const AfmIpaFwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else if (std::strcmp(op_name, "afm_ipa_bwd") == 0) {
    rc = afm_torch_stable_ipa_bwd(
        reinterpret_cast<const AfmIpaBwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else if (std::strcmp(op_name, "afm_edge_knn_build") == 0) {
    rc = afm_torch_stable_edge_knn_build(
        reinterpret_cast<const AfmEdgeKnnArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else if (std::strcmp(op_name, "afm_edge_attn_fwd") == 0) {
    rc = afm_torch_stable_edge_attn_fwd(
        reinterpret_cast<const AfmEdgeAttnFwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else if (std::strcmp(op_name, "afm_edge_attn_bwd") == 0) {
    rc = afm_torch_stable_edge_attn_bwd(
        reinterpret_cast<const AfmEdgeAttnBwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else if (std::strcmp(op_name, "afm_edge_reduce_fwd") == 0 ||
             std::strcmp(op_name, "afm_edge_message_reduce_fwd") == 0) {
    rc = afm_torch_stable_edge_reduce_fwd(
        reinterpret_cast<const AfmEdgeReduceFwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else if (std::strcmp(op_name, "afm_edge_reduce_bwd") == 0 ||
             std::strcmp(op_name, "afm_edge_message_reduce_bwd") == 0) {
    rc = afm_torch_stable_edge_reduce_bwd(
        reinterpret_cast<const AfmEdgeReduceBwdArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else if (std::strcmp(op_name, "afm_mpnn_sample_fwd") == 0) {
    rc = afm_torch_stable_mpnn_sample_fwd(
        reinterpret_cast<const AfmStableMpnnSampleArgsV1*>(static_cast<uintptr_t>(args_ptr)),
        stream);
  } else {
    PyErr_Format(PyExc_ValueError, "unknown stable raw dispatch op: %s", op_name);
    return nullptr;
  }
  return PyLong_FromLong(static_cast<long>(rc));
}

PyMethodDef kModuleMethods[] = {
    {"abi_info", py_abi_info, METH_NOARGS, "Return stable ABI3 bridge metadata."},
    {"core_api_version", py_core_api_version, METH_NOARGS, "Return afm_core_api_version()."},
    {"core_compiled_arch_id", py_core_compiled_arch_id, METH_NOARGS, "Return afm_core_compiled_arch_id()."},
    {"has_cuda", py_has_cuda, METH_NOARGS, "Return True if linked against CUDA libariax_formers_core."},
    {"dispatch_raw_ptr", py_dispatch_raw_ptr, METH_VARARGS, "Dispatch a pure C-ABI op by raw struct pointer."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "afm_torch_stable_abi3",
    "True torch/csrc/stable + Python Limited API (ABI3) bridge for ariax-formers.",
    -1,
    kModuleMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  /* namespace */

#ifndef AFM_STABLE_NO_TORCH_LIBRARY
STABLE_TORCH_LIBRARY(ariax_formers_stable, m) {
  m.def("core_version() -> int");
  m.def("core_arch_id() -> int");
  m.def("has_cuda() -> int");
  m.def("current_device_index() -> int");
  m.def("tensor_data_ptr(Tensor t) -> int");
  m.def("afm_ipa_fwd_raw(int args_ptr, int stream_ptr) -> int");
  m.def("afm_ipa_bwd_raw(int args_ptr, int stream_ptr) -> int");
  m.def("afm_edge_knn_build_raw(int args_ptr, int stream_ptr) -> int");
  m.def("afm_edge_attn_fwd_raw(int args_ptr, int stream_ptr) -> int");
  m.def("afm_edge_attn_bwd_raw(int args_ptr, int stream_ptr) -> int");
  m.def("afm_edge_reduce_fwd_raw(int args_ptr, int stream_ptr) -> int");
  m.def("afm_edge_reduce_bwd_raw(int args_ptr, int stream_ptr) -> int");
  m.def("afm_mpnn_sample_fwd_raw(int args_ptr, int stream_ptr) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(ariax_formers_stable, CompositeExplicitAutograd, m) {
  m.impl("core_version", TORCH_BOX(&stable_core_version));
  m.impl("core_arch_id", TORCH_BOX(&stable_core_arch_id));
  m.impl("has_cuda", TORCH_BOX(&stable_has_cuda));
  m.impl("current_device_index", TORCH_BOX(&stable_current_device_index));
  m.impl("tensor_data_ptr", TORCH_BOX(&stable_tensor_data_ptr));
  m.impl("afm_ipa_fwd_raw", TORCH_BOX(&stable_ipa_fwd_raw));
  m.impl("afm_ipa_bwd_raw", TORCH_BOX(&stable_ipa_bwd_raw));
  m.impl("afm_edge_knn_build_raw", TORCH_BOX(&stable_edge_knn_build_raw));
  m.impl("afm_edge_attn_fwd_raw", TORCH_BOX(&stable_edge_attn_fwd_raw));
  m.impl("afm_edge_attn_bwd_raw", TORCH_BOX(&stable_edge_attn_bwd_raw));
  m.impl("afm_edge_reduce_fwd_raw", TORCH_BOX(&stable_edge_reduce_fwd_raw));
  m.impl("afm_edge_reduce_bwd_raw", TORCH_BOX(&stable_edge_reduce_bwd_raw));
  m.impl("afm_mpnn_sample_fwd_raw", TORCH_BOX(&stable_mpnn_sample_fwd_raw));
}
#endif

PyMODINIT_FUNC PyInit_afm_torch_stable_abi3(void) {
  return PyModule_Create(&kModuleDef);
}
