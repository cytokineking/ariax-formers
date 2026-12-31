# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CUDA Graph warmup and capture helpers for Ariax Formers PyTorch ops.

Pre-packs weight slabs, pre-allocates a persistent 32 MiB ``cublas_ws`` tensor,
runs side-stream warmup iterations, and enforces a capture guard preventing lazy
weight packing or unintended host syncs during capture.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import torch

from ariax_formers.torch.weight_cache import (
    GLOBAL_TORCH_SLAB_CACHE,
    TorchWeightSlabCache,
    is_in_graph_capture,
    pop_capture_guard,
    push_capture_guard,
)

DEFAULT_CUBLAS_WS_BYTES = 32 << 20
SLAB_ALIGNMENT_BYTES = 256


def allocate_cublas_workspace(
    device: torch.device | str = "cpu",
    nbytes: int = DEFAULT_CUBLAS_WS_BYTES,
) -> torch.Tensor:
    """Allocate a persistent contiguous ``uint8`` cuBLAS workspace tensor."""
    dev = torch.device(device)
    ws = torch.empty((int(nbytes),), dtype=torch.uint8, device=dev)
    if dev.type == "cuda" and int(nbytes) > 0:
        ptr = int(ws.data_ptr())
        if ptr % SLAB_ALIGNMENT_BYTES != 0:
            raise RuntimeError(
                f"CUDA workspace pointer 0x{ptr:x} is not {SLAB_ALIGNMENT_BYTES}-byte aligned"
            )
    return ws


@contextmanager
def capture_guard() -> Iterator[None]:
    """Disallow lazy weight-slab packing while capturing a CUDA Graph."""
    push_capture_guard()
    try:
        yield
    finally:
        pop_capture_guard()


@dataclass
class CapturedGraph:
    """Replay handle returned by :func:`capture_pairformer_graph`."""

    static_inputs: tuple[torch.Tensor, ...]
    static_outputs: Any
    cublas_ws: torch.Tensor
    weight_slab: torch.Tensor
    is_cuda_graph: bool
    warmup_runs: int
    _graph: Any = None
    _fallback_fn: Callable[..., Any] | None = None

    def replay(self, *new_inputs: torch.Tensor) -> Any:
        """Copy any provided *new_inputs* into static buffers and replay."""
        if new_inputs:
            if len(new_inputs) != len(self.static_inputs):
                raise ValueError(
                    f"Expected {len(self.static_inputs)} inputs for graph replay, got {len(new_inputs)}"
                )
            for dst, src in zip(self.static_inputs, new_inputs):
                if tuple(src.shape) != tuple(dst.shape):
                    raise ValueError(
                        f"Graph replay input shape mismatch: expected {tuple(dst.shape)}, got {tuple(src.shape)}"
                    )
                if src.dtype != dst.dtype:
                    raise ValueError(
                        f"Graph replay input dtype mismatch: expected {dst.dtype}, got {src.dtype}"
                    )
                if src.device != dst.device:
                    raise ValueError(
                        f"Graph replay input device mismatch: expected {dst.device}, got {src.device}"
                    )
                dst.copy_(src)
        if self.is_cuda_graph and self._graph is not None:
            self._graph.replay()
            return self.static_outputs
        assert self._fallback_fn is not None
        self.static_outputs = self._fallback_fn(*self.static_inputs, self.weight_slab, self.cublas_ws)
        return self.static_outputs


def capture_pairformer_graph(
    run_fn: Callable[..., Any],
    sample_inputs: tuple[torch.Tensor, ...],
    *,
    prepack_fn: Callable[[], torch.Tensor],
    cublas_ws: torch.Tensor | None = None,
    cublas_ws_bytes: int = DEFAULT_CUBLAS_WS_BYTES,
    warmup_iters: int = 2,
    cache: TorchWeightSlabCache = GLOBAL_TORCH_SLAB_CACHE,
    allow_cpu_fallback: bool = True,
) -> CapturedGraph:
    """Pre-pack slab, warm up on a side stream, and capture a replayable CUDA Graph.

    *run_fn* is invoked as ``run_fn(*static_inputs, weight_slab, cublas_ws)``.
    Any attempt to trigger lazy slab packing during capture raises ``RuntimeError``.
    """
    _ = cache  # Retained for API symmetry with caller cache diagnostics.
    if not sample_inputs:
        raise ValueError("sample_inputs must be non-empty")
    if is_in_graph_capture():
        raise RuntimeError("Nested CUDA Graph capture is not allowed")

    dev = sample_inputs[0].device
    ws = cublas_ws if cublas_ws is not None else allocate_cublas_workspace(dev, cublas_ws_bytes)
    if ws.dtype != torch.uint8 or ws.device != dev or not ws.is_contiguous():
        raise ValueError("cublas_ws must be a contiguous uint8 tensor on the same device as sample_inputs")

    # Step 1: Pre-pack weight slab strictly OUTSIDE capture.
    weight_slab = prepack_fn()
    static_inputs = tuple(t.clone().contiguous() for t in sample_inputs)
    iters = max(1, int(warmup_iters))

    if dev.type == "cuda" and torch.cuda.is_available():
        side_stream = torch.cuda.Stream(device=dev)
        side_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side_stream):
            for _ in range(iters):
                run_fn(*static_inputs, weight_slab, ws)
        torch.cuda.current_stream(dev).wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with capture_guard(), torch.cuda.graph(graph, stream=side_stream):
            static_outputs = run_fn(*static_inputs, weight_slab, ws)
        return CapturedGraph(
            static_inputs=static_inputs,
            static_outputs=static_outputs,
            cublas_ws=ws,
            weight_slab=weight_slab,
            is_cuda_graph=True,
            warmup_runs=iters,
            _graph=graph,
        )

    if not allow_cpu_fallback:
        raise RuntimeError("CUDA is unavailable and allow_cpu_fallback=False")

    # CPU/test mode: run warmup and capture under capture_guard to enforce zero lazy packing.
    for _ in range(iters):
        run_fn(*static_inputs, weight_slab, ws)
    with capture_guard():
        static_outputs = run_fn(*static_inputs, weight_slab, ws)
    return CapturedGraph(
        static_inputs=static_inputs,
        static_outputs=static_outputs,
        cublas_ws=ws,
        weight_slab=weight_slab,
        is_cuda_graph=False,
        warmup_runs=iters,
        _fallback_fn=run_fn,
    )
