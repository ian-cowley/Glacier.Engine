#!/usr/bin/env python3
"""Stage 2 REAP Expert Pruning & Activation-Weighted HTQ2 Calibration Pipeline for DeepSeek-V4.1-Flash-1214.

All outputs remain 100% byte-compatible with Glacier.Strix STRIXE2 SoA binary layout
(include/strix/htq2_format.h) and layer_XX_dense_fp8.safetensors.

Modes:
  - build-calib   : Build deterministic Dev/C++20/Python/C#/Math calibration token matrix (calib_tokens.npy).
  - calibrate     : Stream layers on Colab GPU to collect REAP saliency, routing frequency,
                    input/intermediate activation RMS, and topk=6->5/4 ablation metrics.
  - pack-pruned   : Prune routed experts (384 -> N_keep), reorder hot-first, slice ffn.gate.*,
                    and pack surviving experts with activation-weighted WHT-64 HTQ2 refinement.
  - dry-run-local : End-to-end CPU verification (0 Colab CU) validating tokenizer fallback,
                    REAP/pack-pruned checkpointing, STRIXE2 header/dense shapes, and strict
                    activation-weighted MSE reduction over naive RTN HTQ2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Must stay bit-exact with Glacier.Strix/include/strix/htq2_format.h
HTQ2_CODEBOOK = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
HTQ2_THRESHOLD = np.float32(0.9815988)
STRIXE_MAGIC = b"STRIXE2\x00"
STRIXE_VERSION = 2
STRIXE_HEADER_FMT = "<8sIIIIIIIIQQQ"
assert struct.calcsize(STRIXE_HEADER_FMT) == 64

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def make_wht64_matrix() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(0.125)


WHT64_MAT = make_wht64_matrix()
_TORCH_CACHE: Dict[str, tuple] = {}


def htq2_soa_mat_bytes(rows: int, k_dim: int) -> int:
    return rows * (k_dim // 4) + rows * (k_dim // 64) * 2


def htq2_soa_expert_stride_bytes(dim: int = 5120, inter_dim: int = 2304) -> int:
    return 2 * htq2_soa_mat_bytes(inter_dim, dim) + htq2_soa_mat_bytes(dim, inter_dim)


# ----------------------------------------------------------------------------
# Pure-Python Raw Safetensors & Light GGUF Readers/Writers
# ----------------------------------------------------------------------------
class SafetensorsReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len).decode("utf-8"))
            self.data_start = 8 + hdr_len
        self.tensors = {k: v for k, v in self.header.items() if k != "__metadata__"}
        self.metadata = self.header.get("__metadata__")

    def keys(self) -> List[str]:
        return list(self.tensors.keys())

    def read_tensor_bytes(self, name: str) -> Tuple[str, List[int], bytes]:
        spec = self.tensors[name]
        a, b = spec["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + a)
            buf = f.read(b - a)
        return spec["dtype"], spec["shape"], buf


def write_raw_safetensors(
    out_path: Path,
    items: List[Tuple[str, str, List[int], bytes]],
    metadata: Optional[dict] = None,
) -> None:
    hdr: Dict[str, dict] = {}
    if metadata is not None:
        hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    cur = 0
    for name, dtype, shape, raw in items:
        nxt = cur + len(raw)
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cur, nxt]}
        cur = nxt
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".safetensors.part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in items:
            f.write(raw)
    tmp.replace(out_path)


def raw_bytes_to_f32(dtype: str, raw: bytes) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").copy()
    if dtype == "BF16":
        u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u32.view(np.float32).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    raise ValueError(f"Unsupported dense dtype: {dtype}")


def f32_to_raw_bytes(arr: np.ndarray, dtype: str) -> bytes:
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    if dtype == "F32":
        return arr32.astype("<f4").tobytes()
    if dtype == "BF16":
        u32 = arr32.view(np.uint32)
        lsb = (u32 >> 16) & np.uint32(1)
        rounded = (u32 + np.uint32(0x7FFF) + lsb) >> 16
        return rounded.astype("<u2").tobytes()
    if dtype == "F16":
        return arr32.astype("<f2").tobytes()
    raise ValueError(f"Unsupported target dtype: {dtype}")


def unpack_hf_mxfp4_interleaved(raw_weight: bytes, raw_scale: bytes, rows: int, cols: int) -> np.ndarray:
    w_u8 = np.frombuffer(raw_weight, dtype=np.uint8).reshape(rows, cols // 2)
    s_u8 = np.frombuffer(raw_scale, dtype=np.uint8).reshape(rows, cols // 32)
    sc_u32 = np.where(s_u8 == 0, np.uint32(0), s_u8.astype(np.uint32) << 23)
    scales = sc_u32.view(np.float32)
    vals = np.empty((rows, cols // 2, 2), dtype=np.float32)
    vals[:, :, 0] = E2M1_LUT[w_u8 & 0x0F]
    vals[:, :, 1] = E2M1_LUT[w_u8 >> 4]
    vals = vals.reshape(rows, cols // 32, 32) * scales[:, :, None]
    return vals.reshape(rows, cols)


def unpack_fp8_ue8m0(raw_weight: bytes, raw_scale: bytes, rows: int, cols: int, block: int = 32) -> np.ndarray:
    # Build tiny F8 E4M3FN LUT lazily on CPU if needed
    u8 = np.frombuffer(raw_weight, dtype=np.uint8).reshape(rows, cols)
    lut = _fp8_e4m3fn_lut()
    vals = lut[u8]
    s_u8 = np.frombuffer(raw_scale, dtype=np.uint8).reshape(rows // block, cols // block)
    sc = np.where(s_u8 == 0, np.uint32(0), s_u8.astype(np.uint32) << 23).view(np.float32)
    sc_exp = np.repeat(np.repeat(sc, block, axis=0), block, axis=1)
    return (vals * sc_exp).astype(np.float32)


_FP8_LUT: Optional[np.ndarray] = None


def _fp8_e4m3fn_lut() -> np.ndarray:
    global _FP8_LUT
    if _FP8_LUT is not None:
        return _FP8_LUT
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    _FP8_LUT = lut
    return lut


# ----------------------------------------------------------------------------
# Lightweight GGUF v3 MXFP4 Reader (for local .200 dry-run using DSpark.gguf)
# ----------------------------------------------------------------------------
GGUF_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _gguf_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _gguf_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _gguf_str(f) -> str:
    return f.read(_gguf_u64(f)).decode("utf-8", errors="replace")


def _gguf_skip(f, vtype: int) -> None:
    if vtype == 8:
        _gguf_str(f)
    elif vtype == 9:
        et = _gguf_u32(f)
        cnt = _gguf_u64(f)
        for _ in range(cnt):
            _gguf_skip(f, et)
    else:
        f.seek(GGUF_VALUE_SIZES[vtype], os.SEEK_CUR)


def read_gguf_tensors(gguf_path: Path) -> Tuple[int, Dict[str, dict]]:
    with open(gguf_path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        _gguf_u32(f)
        n_tensors = _gguf_u64(f)
        n_kv = _gguf_u64(f)
        alignment = 32
        for _ in range(n_kv):
            k = _gguf_str(f)
            vt = _gguf_u32(f)
            if k == "general.alignment" and vt == 4:
                alignment = _gguf_u32(f)
            else:
                _gguf_skip(f, vt)
        tensors = {}
        for _ in range(n_tensors):
            name = _gguf_str(f)
            nd = _gguf_u32(f)
            ne = [_gguf_u64(f) for _ in range(nd)]
            tt = _gguf_u32(f)
            off = _gguf_u64(f)
            tensors[name] = {"ne": ne, "type": tt, "offset": off}
        pos = f.tell()
        data_off = ((pos + alignment - 1) // alignment) * alignment
    return data_off, tensors


def unpack_mxfp4_expert(raw_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    nb = cols // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(rows, nb, 17)
    exp_u8 = arr[:, :, 0].astype(np.uint32)
    scales = np.where(exp_u8 == 0, np.uint32(0), exp_u8 << 23).view(np.float32)
    qs = arr[:, :, 1:]
    lo = E2M1_LUT[qs & 0x0F]
    hi = E2M1_LUT[qs >> 4]
    w = np.concatenate([lo, hi], axis=-1) * scales[..., None]
    return w.reshape(rows, cols).astype(np.float32)


# ----------------------------------------------------------------------------
# STRIXE2 SoA HTQ2 + Activation-Weighted Hadamard Quantizer (NumPy & Torch GPU)
# ----------------------------------------------------------------------------
def _pack_q2_codes_np(codes: np.ndarray) -> bytes:
    rows, nb, _ = codes.shape
    c4 = codes.reshape(rows, nb, 16, 4)
    packed = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).astype(np.uint8)
    return packed.tobytes(order="C")


def decode_htq2_soa_np(blob: bytes, rows: int, k_dim: int) -> np.ndarray:
    nb = k_dim // 64
    q2_len = rows * (k_dim // 4)
    sc_len = rows * nb * 2
    q2 = np.frombuffer(blob[:q2_len], dtype=np.uint8).reshape(rows, nb, 16)
    sc = np.frombuffer(blob[q2_len : q2_len + sc_len], dtype="<u2").view(np.float16).astype(np.float32).reshape(rows, nb, 1)
    codes = np.empty((rows, nb, 16, 4), dtype=np.uint8)
    codes[..., 0] = q2 & 0x03
    codes[..., 1] = (q2 >> 2) & 0x03
    codes[..., 2] = (q2 >> 4) & 0x03
    codes[..., 3] = (q2 >> 6) & 0x03
    q = HTQ2_CODEBOOK[codes.reshape(rows, nb, 64)] * sc
    return (q @ WHT64_MAT).reshape(rows, k_dim).astype(np.float32)


def encode_htq2_soa_act_weighted_np(
    weights: np.ndarray,
    col_importance: Optional[np.ndarray] = None,
    iters: int = 5,
) -> bytes:
    """Activation-weighted WHT-64 Lloyd-Max HTQ2 encoder producing 100% STRIXE2-compatible bytes.

    Minimizes E[||(W - W_hat) x||_2^2] ~= sum_{r, j} col_importance[j]^2 (W_{r,j} - W_hat_{r,j})^2
    using damped proximal gradient steps in WHT space + weighted closed-form scale + monotonic
    per-block acceptance + post-FP16-scale code refinement.
    """
    rows, k_dim = weights.shape
    assert k_dim % 64 == 0
    nb = k_dim // 64

    blocks = np.ascontiguousarray(weights, dtype=np.float32).reshape(rows, nb, 64)
    wrot = blocks @ WHT64_MAT

    if col_importance is None:
        imp_norm2 = None
    else:
        imp = np.maximum(np.ascontiguousarray(col_importance, dtype=np.float32).reshape(nb, 64), 1e-6)
        imp2 = imp * imp
        # Normalize per block so step sizes match identity when columns are uniform
        blk_mean = np.maximum(np.mean(imp2, axis=-1, keepdims=True), 1e-12)
        imp_norm2 = (imp2 / blk_mean)[None, :, :]  # [1, nb, 64]
        if float(np.max(np.abs(imp_norm2 - 1.0))) < 1e-4:
            imp_norm2 = None

    # Initial unweighted RTN in WHT space
    sigma = np.sqrt(np.mean(wrot * wrot, axis=-1))
    safe_sigma = np.where(sigma > 1e-12, sigma, 1.0).astype(np.float32)
    u = wrot / safe_sigma[..., None]
    best_codes = np.where(u < -HTQ2_THRESHOLD, 0, np.where(u < 0.0, 1, np.where(u < HTQ2_THRESHOLD, 2, 3))).astype(np.uint8)
    best_q = HTQ2_CODEBOOK[best_codes]

    def fit_scale_and_err(q_blk: np.ndarray, codes_blk: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if imp_norm2 is None:
            num = np.sum(wrot * q_blk, axis=-1)
            den = np.sum(q_blk * q_blk, axis=-1)
            sc = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0).astype(np.float32)
            fp16_s = sc.astype(np.float16)
            sc_q = fp16_s.astype(np.float32)
            diff = wrot - sc_q[..., None] * q_blk
            err = np.sum(diff * diff, axis=-1)
            return fp16_s, sc_q, err
        w_unit = q_blk @ WHT64_MAT  # [rows, nb, 64]
        ww = imp_norm2 * w_unit
        num = np.sum(blocks * ww, axis=-1)
        den = np.sum(w_unit * ww, axis=-1)
        sc = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0).astype(np.float32)
        fp16_s = sc.astype(np.float16)
        sc_q = fp16_s.astype(np.float32)
        res = blocks - sc_q[..., None] * w_unit
        err = np.sum(imp_norm2 * res * res, axis=-1)
        return fp16_s, sc_q, err

    best_fp16, best_sc, best_err = fit_scale_and_err(best_q, best_codes)

    if imp_norm2 is not None and iters > 0:
        # Refine with fixed RTN codes after weighted scale solve first (free monotonic gain)
        alphas = [0.85, 0.65, 0.45, 0.30, 0.18][:iters]
        for alpha in alphas:
            w_unit = best_q @ WHT64_MAT
            res_w = (blocks - best_sc[..., None] * w_unit) * imp_norm2
            grad_wht = res_w @ WHT64_MAT
            inv_s = np.where(np.abs(best_sc) > 1e-12, 1.0 / np.where(np.abs(best_sc) > 1e-12, best_sc, 1.0), 0.0).astype(np.float32)
            cand_u = best_q + np.float32(alpha) * grad_wht * inv_s[..., None]
            cand_codes = np.where(
                cand_u < -HTQ2_THRESHOLD, 0, np.where(cand_u < 0.0, 1, np.where(cand_u < HTQ2_THRESHOLD, 2, 3))
            ).astype(np.uint8)
            cand_q = HTQ2_CODEBOOK[cand_codes]
            cand_fp16, cand_sc, cand_err = fit_scale_and_err(cand_q, cand_codes)
            improve = cand_err < best_err
            if np.any(improve):
                best_codes = np.where(improve[..., None], cand_codes, best_codes)
                best_q = np.where(improve[..., None], cand_q, best_q)
                best_fp16 = np.where(improve, cand_fp16, best_fp16)
                best_sc = np.where(improve, cand_sc, best_sc)
                best_err = np.where(improve, cand_err, best_err)
    elif imp_norm2 is None:
        # Match exact RTN behavior: refine codes once with FP16-quantized scale
        inv_s = np.where(np.abs(best_sc) > 1e-12, 1.0 / np.where(np.abs(best_sc) > 1e-12, best_sc, 1.0), 0.0).astype(np.float32)
        u2 = wrot * inv_s[..., None]
        best_codes = np.where(u2 < -HTQ2_THRESHOLD, 0, np.where(u2 < 0.0, 1, np.where(u2 < HTQ2_THRESHOLD, 2, 3))).astype(np.uint8)

    return _pack_q2_codes_np(best_codes) + best_fp16.view(np.uint16).tobytes(order="C")


def encode_htq2_soa_act_weighted_torch(
    weights_t,
    col_importance_t=None,
    iters: int = 5,
) -> bytes:
    """PyTorch CUDA/CPU tensor version of activation-weighted STRIXE2 encoder."""
    import torch

    with torch.no_grad():
        dev = str(weights_t.device)
        rows, k_dim = weights_t.shape
        nb = k_dim // 64
        cached = _TORCH_CACHE.get(dev)
        if cached is None:
            wht = torch.from_numpy(WHT64_MAT).to(weights_t.device)
            cb = torch.from_numpy(HTQ2_CODEBOOK).to(weights_t.device)
            _TORCH_CACHE[dev] = (wht, cb)
        else:
            wht, cb = cached

        blocks = weights_t.float().reshape(rows, nb, 64)
        wrot = blocks @ wht
        thr = float(HTQ2_THRESHOLD)

        imp_norm2 = None
        if col_importance_t is not None:
            imp = torch.clamp(col_importance_t.float().to(weights_t.device).reshape(nb, 64), min=1e-6)
            imp2 = imp * imp
            imp_norm2 = (imp2 / torch.clamp(imp2.mean(dim=-1, keepdim=True), min=1e-12)).unsqueeze(0)
            if float((imp_norm2 - 1.0).abs().max().item()) < 1e-4:
                imp_norm2 = None

        sigma = torch.sqrt(torch.mean(wrot * wrot, dim=-1))
        safe_s = torch.where(sigma > 1e-12, sigma, torch.ones_like(sigma))
        u = wrot / safe_s.unsqueeze(-1)
        best_codes = torch.where(u < -thr, 0, torch.where(u < 0.0, 1, torch.where(u < thr, 2, 3))).to(torch.uint8)
        best_q = cb[best_codes.long()]

        def fit_scale_and_err(q_blk):
            if imp_norm2 is None:
                num = torch.sum(wrot * q_blk, dim=-1)
                den = torch.sum(q_blk * q_blk, dim=-1)
                sc = torch.where(den > 1e-12, num / torch.where(den > 1e-12, den, torch.ones_like(den)), torch.zeros_like(den))
                fp16_s = sc.to(torch.float16)
                sc_q = fp16_s.float()
                diff = wrot - sc_q.unsqueeze(-1) * q_blk
                return fp16_s, sc_q, torch.sum(diff * diff, dim=-1)
            w_unit = q_blk @ wht
            ww = imp_norm2 * w_unit
            num = torch.sum(blocks * ww, dim=-1)
            den = torch.sum(w_unit * ww, dim=-1)
            sc = torch.where(den > 1e-12, num / torch.where(den > 1e-12, den, torch.ones_like(den)), torch.zeros_like(den))
            fp16_s = sc.to(torch.float16)
            sc_q = fp16_s.float()
            res = blocks - sc_q.unsqueeze(-1) * w_unit
            return fp16_s, sc_q, torch.sum(imp_norm2 * res * res, dim=-1)

        best_fp16, best_sc, best_err = fit_scale_and_err(best_q)
        if imp_norm2 is not None and iters > 0:
            for alpha in [0.85, 0.65, 0.45, 0.30, 0.18][:iters]:
                w_unit = best_q @ wht
                res_w = (blocks - best_sc.unsqueeze(-1) * w_unit) * imp_norm2
                grad_wht = res_w @ wht
                inv_s = torch.where(best_sc.abs() > 1e-12, 1.0 / torch.where(best_sc.abs() > 1e-12, best_sc, torch.ones_like(best_sc)), torch.zeros_like(best_sc))
                cand_u = best_q + alpha * grad_wht * inv_s.unsqueeze(-1)
                cand_codes = torch.where(cand_u < -thr, 0, torch.where(cand_u < 0.0, 1, torch.where(cand_u < thr, 2, 3))).to(torch.uint8)
                cand_q = cb[cand_codes.long()]
                cand_fp16, cand_sc, cand_err = fit_scale_and_err(cand_q)
                imp_mask = cand_err < best_err
                if imp_mask.any():
                    best_codes = torch.where(imp_mask.unsqueeze(-1), cand_codes, best_codes)
                    best_q = torch.where(imp_mask.unsqueeze(-1), cand_q, best_q)
                    best_fp16 = torch.where(imp_mask, cand_fp16, best_fp16)
                    best_sc = torch.where(imp_mask, cand_sc, best_sc)
                    best_err = torch.where(imp_mask, cand_err, best_err)
        elif imp_norm2 is None:
            inv_s = torch.where(best_sc.abs() > 1e-12, 1.0 / torch.where(best_sc.abs() > 1e-12, best_sc, torch.ones_like(best_sc)), torch.zeros_like(best_sc))
            u2 = wrot * inv_s.unsqueeze(-1)
            best_codes = torch.where(u2 < -thr, 0, torch.where(u2 < 0.0, 1, torch.where(u2 < thr, 2, 3))).to(torch.uint8)

        c4 = best_codes.view(rows, nb, 16, 4)
        packed = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).contiguous()
        return packed.cpu().numpy().tobytes(order="C") + best_fp16.view(torch.uint16).contiguous().cpu().numpy().tobytes(order="C")


def build_strixe_header_block(
    layer_id: int,
    n_hot: int,
    n_cold: int,
    n_total_experts: int,
    dim: int,
    inter_dim: int,
    stride: int,
    gate_bias: Optional[np.ndarray],
    hot_ids: Optional[List[int]],
) -> bytearray:
    hot_off = 4096
    cold_off = hot_off + n_hot * stride if n_cold else 0
    hdr = struct.pack(
        STRIXE_HEADER_FMT,
        STRIXE_MAGIC,
        STRIXE_VERSION,
        layer_id,
        dim,
        inter_dim,
        n_total_experts,
        n_hot,
        n_cold,
        stride,
        hot_off,
        cold_off,
        0,
    )
    meta_block = bytearray(4096)
    meta_block[:64] = hdr
    if gate_bias is not None and len(gate_bias) == n_total_experts:
        meta_block[64 : 64 + 4 * n_total_experts] = gate_bias.astype("<f4").tobytes()
    if hot_ids is not None:
        arr = np.zeros(len(hot_ids), dtype="<u2")
        for idx, eid in enumerate(hot_ids):
            arr[idx] = eid
        off_ids = 64 + 4 * n_total_experts
        if off_ids + 2 * len(hot_ids) <= 4096:
            meta_block[off_ids : off_ids + 2 * len(hot_ids)] = arr.tobytes()
    return meta_block


def stream_write_strixe_file(
    out_path: Path,
    layer_id: int,
    n_hot_hdr: int,
    id_subset: List[int],
    pack_expert_fn: Callable[[int], bytes],
    n_total_experts: int,
    dim: int,
    inter_dim: int,
    gate_bias: Optional[np.ndarray],
    label: str = "hot",
) -> None:
    stride = htq2_soa_expert_stride_bytes(dim, inter_dim)
    meta_block = build_strixe_header_block(
        layer_id,
        n_hot_hdr,
        0,
        n_total_experts,
        dim,
        inter_dim,
        stride,
        gate_bias,
        id_subset,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".strixe.part")
    with open(tmp_path, "wb") as f:
        f.write(meta_block)
        total = len(id_subset)
        for idx, eid in enumerate(id_subset, start=1):
            blob = pack_expert_fn(eid)
            assert len(blob) == stride, f"Expected {stride}, got {len(blob)}"
            f.write(blob)
            if idx % 32 == 0 or idx == total:
                f.flush()
                print(f"[reap-pack] Layer {layer_id:02d} {label}: {idx}/{total} experts packed", flush=True)
    tmp_path.replace(out_path)


# ----------------------------------------------------------------------------
# Tokenizer (HF tokenizers fast path + Pure-Python ByteLevel BPE Fallback)
# ----------------------------------------------------------------------------
def _bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class PortableTokenizer:
    def __init__(self, tokenizer_json_path: Path) -> None:
        self._fast = None
        try:
            from tokenizers import Tokenizer  # type: ignore
            self._fast = Tokenizer.from_file(str(tokenizer_json_path))
            self.vocab_size = self._fast.get_vocab_size()
            self.mode = "tokenizers"
            return
        except ImportError:
            pass

        obj = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        self.vocab: Dict[str, int] = obj["model"]["vocab"]
        self.vocab_size = len(self.vocab)
        self.added: Dict[str, int] = {t["content"]: int(t["id"]) for t in obj.get("added_tokens", [])}
        self.vocab_size = max(self.vocab_size, max(self.added.values(), default=-1) + 1)
        merges_raw = obj["model"]["merges"]
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for i, m in enumerate(merges_raw):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            if len(pair) == 2:
                self.bpe_ranks[pair] = i
        self.byte_enc = _bytes_to_unicode()
        self.cache: Dict[str, Tuple[str, ...]] = {}
        self.pat = re.compile(r"\r\n|\n+|\s+|[A-Za-z]+|[0-9]{1,3}|[^A-Za-z0-9\s]")
        self.mode = "pure-python-bpe"

    def _bpe(self, token: str) -> Tuple[str, ...]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            if not pairs:
                break
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10 ** 9))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        if self._fast is not None:
            return self._fast.encode(text, add_special_tokens=False).ids
        ids: List[int] = [0]  # BOS
        for tok in self.pat.findall(text):
            if tok in self.added:
                ids.append(self.added[tok])
                continue
            enc = "".join(self.byte_enc[b] for b in tok.encode("utf-8"))
            for bpe_tok in self._bpe(enc):
                tid = self.vocab.get(bpe_tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in bpe_tok:
                        if ch in self.vocab:
                            ids.append(self.vocab[ch])
        return ids


# ----------------------------------------------------------------------------
# Curated Software Engineering + Math + Reasoning Calibration Corpus
# ----------------------------------------------------------------------------
CALIB_SAMPLES: List[str] = [
    # 1. C++20 lock-free SPSC / atomics / cache alignment / concepts
    """```cpp
#include <array>
#include <atomic>
#include <cstddef>
#include <new>
#include <optional>
#include <type_traits>

template <typename T, std::size_t Capacity>
class SpscRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2, "Power-of-two capacity required");
    static_assert(std::is_nothrow_move_assignable_v<T>, "T must be nothrow move-assignable");
    static constexpr std::size_t kLine = 64;
    static constexpr std::size_t kMask = Capacity - 1;

    struct alignas(kLine) PaddedIndex {
        std::atomic<std::size_t> value{0};
    };

    alignas(kLine) std::array<T, Capacity> buffer_{};
    PaddedIndex head_{};
    PaddedIndex tail_{};

public:
    bool try_push(T item) noexcept {
        const std::size_t tail = tail_.value.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) & kMask;
        if (next == head_.value.load(std::memory_order_acquire)) return false;
        buffer_[tail] = std::move(item);
        tail_.value.store(next, std::memory_order_release);
        return true;
    }

    std::optional<T> try_pop() noexcept {
        const std::size_t head = head_.value.load(std::memory_order_relaxed);
        if (head == tail_.value.load(std::memory_order_acquire)) return std::nullopt;
        T item = std::move(buffer_[head]);
        head_.value.store((head + 1) & kMask, std::memory_order_release);
        return item;
    }
};
```""",
    # 2. C++20 AVX-512 / spans / ranges / coroutines / RAII mmap
    """Implement an AVX-512 dot product using `<immintrin.h>` (`_mm512_fmadd_ps`) and `std::span<const float>`, ensuring 64-byte alignment checks, tail handling with `_mm512_mask_loadu_ps`, and horizontal reduction via `_mm512_reduce_add_ps`. Always explain false sharing (`std::hardware_destructive_interference_size` vs `alignas(64)`) and acquire-release memory ordering semantics without sequential consistency overhead.""",
    # 3. C# 12 / .NET Native AOT HTTP & concurrent pipeline
    """```csharp
using System;
using System.Collections.Generic;
using System.Net.Http;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

[JsonSerializable(typeof(InferenceRequest))]
[JsonSerializable(typeof(InferenceChunk))]
internal sealed partial class AppJsonContext : JsonSerializerContext {}

public sealed record InferenceRequest(string Model, string Prompt, int MaxTokens, double Temperature);
public sealed record InferenceChunk(string Token, bool Done, long ElapsedMs);

public static class StreamPipeline
{
    public static async IAsyncEnumerable<InferenceChunk> RunAsync(
        HttpClient client, ChannelReader<InferenceRequest> inbox,
        [EnumeratorCancellation] CancellationToken ct)
    {
        await foreach (var req in inbox.ReadAllAsync(ct).ConfigureAwait(false))
        {
            using var content = new StringContent(JsonSerializer.Serialize(req, AppJsonContext.Default.InferenceRequest));
            using var resp = await client.PostAsync("/v1/chat/completions", content, ct).ConfigureAwait(false);
            resp.EnsureSuccessStatusCode();
            yield return new InferenceChunk(await resp.Content.ReadAsStringAsync(ct), true, 12);
        }
    }
}
```""",
    # 4. Python async, typing, numpy/PyTorch numerical verification
    """```python
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class QuantMetrics:
    cosine_sim: float
    rel_l2_err: float
    max_abs_err: float

def evaluate_quantization(ref: np.ndarray, test: np.ndarray) -> QuantMetrics:
    r = ref.astype(np.float64).ravel()
    t = test.astype(np.float64).ravel()
    denom = np.linalg.norm(r) * np.linalg.norm(t)
    cos = float(np.dot(r, t) / denom) if denom > 0 else 1.0
    rel = float(np.linalg.norm(r - t) / max(np.linalg.norm(r), 1e-12))
    return QuantMetrics(cos, rel, float(np.max(np.abs(r - t))))
```""",
    # 5. Rust zero-copy unsafe slice parser & Systems Engineering
    """```rust
use std::collections::HashMap;
use std::io::{self, Read};

#[derive(Debug)]
pub struct RingStats {
    pub hits: u64,
    pub misses: u64,
}

impl RingStats {
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 { 0.0 } else { self.hits as f64 / total as f64 }
    }
}

pub fn parse_kv_headers<R: Read>(reader: &mut R) -> io::Result<HashMap<String, String>> {
    let mut buf = String::new();
    reader.read_to_string(&mut buf)?;
    Ok(buf.lines()
        .filter_map(|ln| ln.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect())
}
```""",
    # 6. SQL / PostgreSQL query optimization & indexing
    """```sql
WITH recent_orders AS (
    SELECT customer_id, SUM(amount_cents) AS spend_30d, COUNT(*) AS order_cnt
    FROM public.orders
    WHERE created_at >= NOW() - INTERVAL '30 days' AND status = 'settled'
    GROUP BY customer_id
)
SELECT c.id, c.email, r.spend_30d / 100.0 AS usd_30d,
       RANK() OVER (ORDER BY r.spend_30d DESC) AS spend_rank
FROM public.customers c
JOIN recent_orders r ON r.customer_id = c.id
ORDER BY r.spend_30d DESC
LIMIT 50;
```""",
    # 7. Math, Systems Reasoning, Linux Bash & Debugging
    """Let's solve step by step carefully:
1) A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Let b be the ball cost: b + (b + 1.00) = 1.10 => 2b = 0.10 => b = $0.05.
2) If 5 machines take 5 minutes to make 5 widgets, each machine makes 1 widget in 5 minutes, so 100 machines working in parallel take 5 minutes to make 100 widgets.
3) On Linux troubleshooting high latency on socket connections: inspect `ss -tin`, `ethtool -S eth0` for `rx_crc_errors`, `mpstat -P ALL 1`, `numactl --hardware`, and verify `pread64` / `O_DIRECT` IOPS using `iostat -xz 1`.""",
    # 8. Algorithms, Graph Shortest Path, Technical Architecture
    """Explain the architectural trade-offs between Mixture-of-Experts (MoE) top-k routing, Sinkhorn doubly-stochastic Hyper-Connections (HC) over parallel residual streams, Multi-head Latent Attention (MLA) with compressed KV sources, and speculative MTP decoding. Give exact big-O complexity for sparse attention indexing with block candidate pre-filtering (`cand_topk_blocks * block_size` -> `index_topk = 512` + `sliding_window = 128`).""",
]


def run_build_calib(args: argparse.Namespace) -> Path:
    tok_path = Path(args.tokenizer)
    out_path = Path(args.calib_out)
    tok = PortableTokenizer(tok_path)

    stream: List[int] = []
    # Deterministically encode and tile across variations until we reach num_seqs * seq_len tokens
    target_total = args.num_seqs * args.seq_len
    pass_idx = 0
    while len(stream) < target_total:
        for i, sample in enumerate(CALIB_SAMPLES):
            prompt = sample if pass_idx == 0 else f"Task #{pass_idx}.{i}: Review and analyze carefully.\n{sample}\n"
            ids = tok.encode(prompt)
            if ids:
                stream.extend(ids)
                if stream[-1] != 1:
                    stream.append(1)  # EOS separator
            if len(stream) >= target_total:
                break
        pass_idx += 1

    arr = np.array(stream[:target_total], dtype=np.int32).reshape(args.num_seqs, args.seq_len)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part.npy")
    np.save(tmp, arr)
    tmp.replace(out_path)
    meta = {
        "num_seqs": int(args.num_seqs),
        "seq_len": int(args.seq_len),
        "vocab_size": int(tok.vocab_size),
        "tokenizer_mode": tok.mode,
        "min_token": int(arr.min()),
        "max_token": int(arr.max()),
        "sha256_prefix": hashlib.sha256(arr.tobytes()).hexdigest()[:16],
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[build-calib] Saved {out_path} shape={arr.shape} mode={tok.mode} token_range=[{arr.min()}, {arr.max()}]", flush=True)
    return out_path


# ----------------------------------------------------------------------------
# Colab Calibration Mode (Layer-Streaming Exact PyTorch Forward)
# ----------------------------------------------------------------------------
def _fetch_http(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "glacier-strix-reap/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_file_atomic(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "glacier-strix-reap/1.0"})
    with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(16 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def _hc_split_sinkhorn_torch(mixes, hc_scale, hc_base, hc_mult: int, iters: int, eps: float):
    import torch

    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult])
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb_logits = (
        mixes[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)) * hc_scale[2]
        + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)
    )
    h = torch.exp(torch.clamp(comb_logits, max=20.0))
    for _ in range(iters):
        h = h / (h.sum(dim=-1, keepdim=True) + eps)
        h = h / (h.sum(dim=-2, keepdim=True) + eps)
    return pre, post, h


def _rmsnorm_torch(x, weight, eps: float = 1e-20):
    import torch

    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _apply_rope_torch(x, freqs_cis, inverse: bool = False):
    import torch

    xf = x.float().view(*x.shape[:-1], -1, 2)
    c = freqs_cis[..., 0].unsqueeze(-2) if x.ndim == 4 else freqs_cis[..., 0]
    s = freqs_cis[..., 1].unsqueeze(-2) if x.ndim == 4 else freqs_cis[..., 1]
    if inverse:
        s = -s
    x0 = xf[..., 0]
    x1 = xf[..., 1]
    out = torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
    return out.flatten(-2).to(x.dtype)


def _dequant_fp8_torch(w_u8, s_u8, block: int = 32):
    import torch

    wf = w_u8.view(torch.float8_e4m3fn).float()
    sc_u32 = torch.where(s_u8 == 0, torch.zeros_like(s_u8, dtype=torch.int32), s_u8.to(torch.int32) << 23)
    sc = sc_u32.view(torch.float32)
    r, c = wf.shape
    sc_exp = sc.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:r, :c]
    return wf * sc_exp


def _unpack_mxfp4_torch(w_u8, s_u8, rows: int, cols: int, lut_t):
    import torch

    wu = w_u8.reshape(rows, cols // 2)
    su = s_u8.reshape(rows, cols // 32)
    sc = torch.where(su == 0, torch.zeros_like(su, dtype=torch.int32), su.to(torch.int32) << 23).view(torch.float32)
    lo = lut_t[(wu & 0x0F).long()]
    hi = lut_t[(wu >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(rows, cols // 32, 32) * sc.unsqueeze(-1)
    return vals.reshape(rows, cols)


def run_calibrate(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("--mode calibrate/calibrate-and-pack requires a CUDA GPU.")

    pack_inline = (args.mode == "calibrate-and-pack")
    device = "cuda"
    calib_tokens = np.load(args.calib_tokens)
    B, S = calib_tokens.shape
    mb_size = max(1, min(B, int(getattr(args, "micro_batch", 8))))

    core_dir = Path(args.core_dir)
    out_dir = Path(args.out_dir)
    scratch_dir = Path(args.scratch_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((core_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    dim = int(tcfg["hidden_size"])
    inter_dim = int(tcfg["moe_intermediate_size"])
    n_experts = int(tcfg["n_routed_experts"])
    topk = int(tcfg["num_experts_per_tok"])
    routed_scale = float(tcfg.get("routed_scaling_factor", 1.5))
    swiglu_lim = float(tcfg.get("swiglu_limit", 10.0))
    hc_mult = int(tcfg.get("hc_mult", 4))
    hc_iters = int(tcfg.get("hc_sinkhorn_iters", 20))
    hc_eps = float(tcfg.get("hc_eps", 1e-6))
    norm_eps = float(tcfg.get("rms_norm_eps", 1e-20))
    n_heads = int(tcfg["num_attention_heads"])
    head_dim = int(tcfg["head_dim"])
    rope_dim = int(tcfg["qk_rope_head_dim"])
    o_groups = int(tcfg["o_groups"])
    o_lora = int(tcfg["o_lora_rank"])
    window_size = int(tcfg["sliding_window"])
    compress_ratios = list(tcfg["compress_ratios"])
    kv_sources = set(tcfg["kv_source_layer_ids"])
    idx_sources = set(tcfg["index_source_layer_ids"])
    idx_n_heads = int(tcfg["index_n_heads"])
    idx_head_dim = int(tcfg["index_head_dim"])
    idx_topk = int(tcfg["index_topk"])

    idx_json = json.loads((core_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: Dict[str, str] = idx_json["weight_map"]
    base_url = f"https://huggingface.co/{args.repo}/resolve/main"
    lut_t = torch.from_numpy(E2M1_LUT).to(device)

    # Precompute RoPE tables (base and compress) on GPU
    def build_rope(max_len: int, theta: float) -> torch.Tensor:
        freqs = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
        pos = torch.arange(max_len, dtype=torch.float32, device=device)
        ang = torch.outer(pos, freqs)
        return torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)

    rope_base = build_rope(S + 16, float(tcfg.get("rope_theta", 10000.0)))
    rope_comp = build_rope(S + 16, float(tcfg.get("compress_rope_theta", 160000.0)))

    # Save/restore CPU activation checkpoint FIRST so chunk resumes skip embed.weight download
    act_ckpt = out_dir / "calib_stream_state.pt"
    start_l = args.start_layer
    loaded_ckpt = False
    x_stream_cpu: Optional[torch.Tensor] = None
    pre_mix_cpu: Optional[torch.Tensor] = None
    shared_compress_kv_cpu: Optional[torch.Tensor] = None
    shared_index_k_cpu: Optional[torch.Tensor] = None
    shared_topk_idxs_cpu: Optional[torch.Tensor] = None

    if act_ckpt.exists() and not args.force:
        st = torch.load(act_ckpt, map_location="cpu", weights_only=True)
        ckpt_next = int(st["next_layer"])
        if ckpt_next >= start_l and ckpt_next <= args.end_layer + 1:
            start_l = ckpt_next
            x_stream_cpu = st["x_stream"].to(torch.bfloat16).cpu()
            pre_mix_cpu = st["pre_mix"].float().cpu()
            shared_compress_kv_cpu = st["compress_kv"].cpu() if st.get("compress_kv") is not None else None
            shared_index_k_cpu = st["index_k"].cpu() if st.get("index_k") is not None else None
            shared_topk_idxs_cpu = st["topk_idxs"].cpu() if st.get("topk_idxs") is not None else None
            loaded_ckpt = True
            print(f"[reap-calib] Resumed stream state cleanly at layer {start_l}", flush=True)
    if start_l > 0 and not loaded_ckpt and not args.force:
        raise RuntimeError(f"Cannot start at layer {start_l} without valid checkpoint {act_ckpt}")

    if start_l > args.end_layer:
        print(f"[reap-calib] All requested layers ..{args.end_layer} already complete.", flush=True)
        return

    if not loaded_ckpt:
        emb_key = "embed.weight" if "embed.weight" in wm else "model.embed_tokens.weight"
        embed_shard = core_dir / wm[emb_key]
        if not embed_shard.exists():
            _download_file_atomic(f"{base_url}/{wm[emb_key]}", embed_shard)
        er = SafetensorsReader(embed_shard)
        edtype, eshape, eraw = er.read_tensor_bytes(emb_key)
        if edtype == "BF16":
            emb_u16 = np.frombuffer(eraw, dtype="<u2").reshape(eshape)
            tok_u32 = emb_u16[calib_tokens].astype(np.uint32) << 16
            x_vec_cpu = torch.from_numpy(tok_u32.view(np.float32).copy())
        else:
            emb_f32 = raw_bytes_to_f32(edtype, eraw).reshape(eshape)
            x_vec_cpu = torch.from_numpy(emb_f32[calib_tokens].copy())
        x_stream_cpu = x_vec_cpu.to(torch.bfloat16).unsqueeze(2).expand(B, S, hc_mult, dim).contiguous().clone()
        del x_vec_cpu, eraw, er
        pre_mix_cpu = torch.zeros((B, S, hc_mult), dtype=torch.float32)
        pre_mix_cpu[:, :, 0] = 1.0

    # Layer shard plan (exclude huge 101.5 GB engram.embed shards)
    layer_shards: Dict[int, List[str]] = {}
    for lid in range(start_l, args.end_layer + 1):
        pref = f"layers.{lid}."
        layer_shards[lid] = sorted({fn for tn, fn in wm.items() if tn.startswith(pref) and ".engram." not in tn})

    for lid in range(start_l, args.end_layer + 1):
        reap_npz = out_dir / f"layer_{lid:02d}_reap.npz"
        done_marker = out_dir / f"layer_{lid:02d}.done"
        if reap_npz.exists() and (not pack_inline or done_marker.exists()) and not args.force:
            print(f"[reap-calib] Layer {lid:02d} already complete; skipping.", flush=True)
            continue

        needed = layer_shards[lid]
        future = {s for fl in range(lid + 1, args.end_layer + 1) for s in layer_shards[fl]}
        tensors_cpu: Dict[str, Tuple[str, List[int], bytes]] = {}
        dense_items: List[Tuple[str, str, List[int], bytes]] = []
        pref = f"layers.{lid}."
        for sh in needed:
            sp = _download_file_atomic(f"{base_url}/{sh}", scratch_dir / sh)
            rdr = SafetensorsReader(sp)
            for k in rdr.keys():
                if not k.startswith(pref):
                    continue
                short = k[len(pref) :]
                rec = rdr.read_tensor_bytes(k)
                tensors_cpu[short] = rec
                if pack_inline and ".experts." not in short:
                    dense_items.append((short, rec[0], rec[1], rec[2]))

        gpu_cache: Dict[str, torch.Tensor] = {}

        def td(name: str, is_fp8: bool = True) -> torch.Tensor:
            ck = f"{name}:{1 if is_fp8 else 0}"
            if ck in gpu_cache:
                return gpu_cache[ck]
            dt, sh, raw = tensors_cpu[name]
            if dt == "F8_E4M3":
                w_u8 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(device).reshape(sh)
                if not is_fp8:
                    t = w_u8.view(torch.float8_e4m3fn).float()
                else:
                    sdt, ssh, sraw = tensors_cpu[name.replace(".weight", ".scale")]
                    s_u8 = torch.from_numpy(np.frombuffer(sraw, dtype=np.uint8).copy()).to(device).reshape(ssh)
                    t = _dequant_fp8_torch(w_u8, s_u8)
            else:
                t = torch.from_numpy(raw_bytes_to_f32(dt, raw).reshape(sh)).to(device)
            gpu_cache[ck] = t
            return t

        with torch.no_grad():
            ratio = compress_ratios[lid]
            pos_q = torch.arange(S, device=device).unsqueeze(1)
            pos_k = torch.arange(S, device=device).unsqueeze(0)
            win_mask_base = (pos_k <= pos_q) & ((pos_q - pos_k) < window_size)

            h_norm_all_cpu = torch.empty((B, S, dim), dtype=torch.float32)
            ffn_res_all_cpu = torch.empty((B, S, hc_mult, dim), dtype=torch.bfloat16)
            ffn_pre_all_cpu = torch.empty((B, S, hc_mult), dtype=torch.float32)
            ffn_post_all_cpu = torch.empty((B, S, hc_mult), dtype=torch.float32)
            ffn_comb_all_cpu = torch.empty((B, S, hc_mult, hc_mult), dtype=torch.float32)

            if ratio > 0 and lid in kv_sources and (S // ratio) > 0:
                new_c_len = S // ratio
                shared_compress_kv_cpu = torch.empty((B, new_c_len, head_dim), dtype=torch.bfloat16)
                shared_index_k_cpu = torch.empty((B, new_c_len, idx_head_dim), dtype=torch.bfloat16)
            if ratio > 0 and lid in idx_sources and shared_compress_kv_cpu is not None and shared_compress_kv_cpu.size(1) > 0:
                shared_topk_idxs_cpu = torch.empty((B, S, shared_compress_kv_cpu.size(1)), dtype=torch.bool)

            # 1. Micro-batched Attention + HC + Norm (peak VRAM < 2 GB)
            for mb0 in range(0, B, mb_size):
                mb1 = min(B, mb0 + mb_size)
                bsz = mb1 - mb0
                x_mb = x_stream_cpu[mb0:mb1].float().to(device)
                pm_mb = pre_mix_cpu[mb0:mb1].to(device)
                residual = x_mb

                xf_mix = x_mb.flatten(2)
                rsqrt = torch.rsqrt(xf_mix.square().mean(-1, keepdim=True) + norm_eps)
                attn_mixes = F.linear(xf_mix, td("hc_attn_fn", False)) * rsqrt
                attn_pre, attn_post, attn_comb = _hc_split_sinkhorn_torch(
                    attn_mixes, td("hc_attn_scale", False), td("hc_attn_base", False), hc_mult, hc_iters, hc_eps
                )
                h_attn_in = torch.sum(pm_mb.unsqueeze(-1) * x_mb, dim=2)
                h_attn_norm = _rmsnorm_torch(h_attn_in, td("attn_norm.weight", False), norm_eps)

                qr = _rmsnorm_torch(F.linear(h_attn_norm, td("attn.wq_a.weight")), td("attn.q_norm.weight", False), norm_eps)
                q = F.linear(qr, td("attn.wq_b.weight")).view(bsz, S, n_heads, head_dim)
                freqs = rope_base[:S] if ratio == 0 else rope_comp[:S]
                q[..., -rope_dim:] = _apply_rope_torch(q[..., -rope_dim:], freqs)

                kv_win = _rmsnorm_torch(F.linear(h_attn_norm, td("attn.wkv.weight")), td("attn.kv_norm.weight", False), norm_eps)
                kv_win[..., -rope_dim:] = _apply_rope_torch(kv_win[..., -rope_dim:], freqs)

                kv_all = kv_win
                attn_mask = win_mask_base.unsqueeze(0).unsqueeze(0).expand(bsz, n_heads, S, S)

                if ratio > 0:
                    comp_kv_mb = None
                    idx_k_mb = None
                    n_grp = S // ratio
                    if lid in kv_sources and n_grp > 0:
                        comp_kv_raw = F.linear(h_attn_norm, td("attn.compressor.wkv.weight"))
                        if ratio == 1:
                            latent_pre = _rmsnorm_torch(comp_kv_raw, td("attn.compressor.norm.weight", False), norm_eps)
                        else:
                            comp_grp = comp_kv_raw[:, : n_grp * ratio].view(bsz, n_grp, ratio, head_dim)
                            if "attn.compressor.wgate.weight" in tensors_cpu:
                                wg = F.linear(h_attn_norm, td("attn.compressor.wgate.weight"))[:, : n_grp * ratio].view(
                                    bsz, n_grp, ratio, head_dim
                                )
                                pooled = (comp_grp * torch.softmax(wg, dim=2)).sum(dim=2)
                            else:
                                pooled = comp_grp.mean(dim=2)
                            latent_pre = _rmsnorm_torch(pooled, td("attn.compressor.norm.weight", False), norm_eps)

                        # Indexer K computed from pre-RoPE latent, then norm + RoPE (matches ds41_runner.cpp)
                        if "attn.indexer.wk.weight" in tensors_cpu:
                            ki = F.linear(latent_pre, td("attn.indexer.wk.weight", False))
                            if "attn.indexer.k_norm.weight" in tensors_cpu:
                                ki = _rmsnorm_torch(ki, td("attn.indexer.k_norm.weight", False), norm_eps)
                        else:
                            ki = latent_pre[..., :idx_head_dim].clone()
                        ki[..., -rope_dim:] = _apply_rope_torch(ki[..., -rope_dim:], rope_comp[: n_grp * ratio : ratio])
                        idx_k_mb = ki
                        shared_index_k_cpu[mb0:mb1] = idx_k_mb.to(torch.bfloat16).cpu()

                        comp_kv_mb = latent_pre.clone()
                        comp_kv_mb[..., -rope_dim:] = _apply_rope_torch(
                            comp_kv_mb[..., -rope_dim:], rope_comp[: n_grp * ratio : ratio]
                        )
                        shared_compress_kv_cpu[mb0:mb1] = comp_kv_mb.to(torch.bfloat16).cpu()
                    elif shared_compress_kv_cpu is not None:
                        comp_kv_mb = shared_compress_kv_cpu[mb0:mb1].float().to(device)
                        idx_k_mb = shared_index_k_cpu[mb0:mb1].float().to(device) if shared_index_k_cpu is not None else None

                    if comp_kv_mb is not None and comp_kv_mb.size(1) > 0:
                        c_len = comp_kv_mb.size(1)
                        if lid in idx_sources:
                            qi = F.linear(qr, td("attn.indexer.wq_b.weight")).view(bsz, S, idx_n_heads, idx_head_dim)
                            qi[..., -rope_dim:] = _apply_rope_torch(qi[..., -rope_dim:], freqs)
                            # weights_proj is [32, 5120], takes h_attn_norm [bsz, S, dim]
                            iw = F.linear(h_attn_norm, td("attn.indexer.weights_proj.weight", False))
                            ki_use = idx_k_mb if idx_k_mb is not None else comp_kv_mb[..., :idx_head_dim]
                            isc = (
                                torch.relu(torch.einsum("bshd,btd->bhst", qi, ki_use))
                                * iw.permute(0, 2, 1).unsqueeze(-1)
                            ).sum(dim=1)
                            k_grp_pos = torch.arange(c_len, device=device) * ratio + (ratio - 1)
                            reach = k_grp_pos.unsqueeze(0) <= (pos_q - window_size)
                            isc = isc.masked_fill(~reach.unsqueeze(0), -1e9)
                            tk = min(idx_topk, c_len)
                            top_i = isc.topk(tk, dim=-1).indices
                            comp_mask = torch.zeros((bsz, S, c_len), dtype=torch.bool, device=device).scatter_(-1, top_i, True)
                            comp_mask = comp_mask & reach.unsqueeze(0)
                            shared_topk_idxs_cpu[mb0:mb1] = comp_mask.cpu()
                        else:
                            comp_mask = shared_topk_idxs_cpu[mb0:mb1, :, :c_len].to(device)
                        kv_all = torch.cat([kv_win, comp_kv_mb], dim=1)
                        attn_mask = torch.cat([attn_mask, comp_mask.unsqueeze(1).expand(bsz, n_heads, S, c_len)], dim=-1)

                logits_attn = torch.einsum("bshd,btd->bhst", q, kv_all) * (head_dim ** -0.5)
                logits_attn = logits_attn.masked_fill(~attn_mask, -1e9)
                sink = td("attn.attn_sink", False).view(1, n_heads, 1, 1).expand(bsz, n_heads, S, 1)
                probs = torch.softmax(torch.cat([logits_attn, sink], dim=-1), dim=-1)[..., :-1]
                o_latent = torch.einsum("bhst,btd->bshd", probs, kv_all).clone()
                o_latent[..., -rope_dim:] = _apply_rope_torch(o_latent[..., -rope_dim:], freqs, inverse=True)
                o_grp = o_latent.view(bsz, S, o_groups, -1)
                wo_a = td("attn.wo_a.weight").view(o_groups, o_lora, -1)
                o_mid = torch.einsum("bsgd,grd->bsgr", o_grp, wo_a).flatten(2)
                attn_out = F.linear(o_mid, td("attn.wo_b.weight"))
                x_mid = attn_post.unsqueeze(-1) * attn_out.unsqueeze(-2) + torch.sum(attn_comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)

                # FFN HC + Norm
                xf_mix2 = x_mid.flatten(2)
                rsqrt2 = torch.rsqrt(xf_mix2.square().mean(-1, keepdim=True) + norm_eps)
                ffn_mixes = F.linear(xf_mix2, td("hc_ffn_fn", False)) * rsqrt2
                ffn_pre, ffn_post, ffn_comb = _hc_split_sinkhorn_torch(
                    ffn_mixes, td("hc_ffn_scale", False), td("hc_ffn_base", False), hc_mult, hc_iters, hc_eps
                )
                h_ffn_in = torch.sum(attn_pre.unsqueeze(-1) * x_mid, dim=2)
                h_norm_mb = _rmsnorm_torch(h_ffn_in, td("ffn_norm.weight", False), norm_eps)

                h_norm_all_cpu[mb0:mb1] = h_norm_mb.cpu()
                ffn_res_all_cpu[mb0:mb1] = x_mid.to(torch.bfloat16).cpu()
                ffn_pre_all_cpu[mb0:mb1] = ffn_pre.cpu()
                ffn_post_all_cpu[mb0:mb1] = ffn_post.cpu()
                ffn_comb_all_cpu[mb0:mb1] = ffn_comb.cpu()

            # Free attention dense GPU cache before MoE routing
            gpu_cache.clear()

            # 2. Router + Routed Experts across all B*S tokens (each MXFP4 expert unpacked ONCE!)
            x_flat = h_norm_all_cpu.reshape(-1, dim).to(device)
            n_tok = x_flat.size(0)
            act_rms_in = torch.sqrt(x_flat.square().mean(dim=0) + 1e-12).cpu().numpy().astype(np.float32)

            g_w = td("ffn.gate.weight", False)
            g_b = td("ffn.gate.bias", False)
            scores = torch.sqrt(F.softplus(F.linear(x_flat, g_w)))
            idx_top = (scores + g_b).topk(topk, dim=-1).indices
            wts_top = scores.gather(1, idx_top)
            wts_top = (wts_top / (wts_top.sum(dim=-1, keepdim=True) + 1e-20)) * routed_scale

            reap_score = np.zeros(n_experts, dtype=np.float64)
            freq = np.zeros(n_experts, dtype=np.int64)
            mean_gate = np.zeros(n_experts, dtype=np.float64)
            act_rms_mid = np.zeros((n_experts, inter_dim), dtype=np.float32)

            y_moe = torch.zeros((n_tok, dim), dtype=torch.float32, device=device)
            y_top5 = torch.zeros_like(y_moe)
            y_top4 = torch.zeros_like(y_moe)
            w_scale_top5 = wts_top[:, :5] / (wts_top[:, :5].sum(dim=-1, keepdim=True) + 1e-20) * routed_scale
            w_scale_top4 = wts_top[:, :4] / (wts_top[:, :4].sum(dim=-1, keepdim=True) + 1e-20) * routed_scale

            def eu_gpu(ep: str, suffix: str, r: int, c: int) -> torch.Tensor:
                _, _, r_w = tensors_cpu[ep + suffix + ".weight"]
                _, _, r_s = tensors_cpu[ep + suffix + ".scale"]
                wt = torch.from_numpy(np.frombuffer(r_w, dtype=np.uint8).copy()).to(device)
                st = torch.from_numpy(np.frombuffer(r_s, dtype=np.uint8).copy()).to(device)
                return _unpack_mxfp4_torch(wt, st, r, c, lut_t)

            for eid in range(n_experts):
                ep = f"ffn.experts.{eid}."
                tok_idx, k_pos = torch.where(idx_top == eid)
                cnt = int(tok_idx.numel())
                if cnt == 0:
                    continue
                freq[eid] = cnt
                mean_gate[eid] = float(wts_top[tok_idx, k_pos].sum().item())

                w1 = eu_gpu(ep, "w1", inter_dim, dim)
                w3 = eu_gpu(ep, "w3", inter_dim, dim)
                w2 = eu_gpu(ep, "w2", dim, inter_dim)
                xe = x_flat[tok_idx]
                g1 = torch.clamp(F.linear(xe, w1), max=swiglu_lim)
                u3 = torch.clamp(F.linear(xe, w3), min=-swiglu_lim, max=swiglu_lim)
                mid = F.silu(g1) * u3
                act_rms_mid[eid] = torch.sqrt(mid.square().mean(dim=0) + 1e-12).cpu().numpy().astype(np.float32)
                out_e = F.linear(mid, w2)
                out_norm = torch.linalg.norm(out_e, dim=-1)
                wt_e = wts_top[tok_idx, k_pos]
                reap_score[eid] = float((wt_e * out_norm).sum().item())
                y_moe.index_add_(0, tok_idx, out_e * wt_e.unsqueeze(-1))

                m5 = k_pos < 5
                if m5.any():
                    ti5, kp5 = tok_idx[m5], k_pos[m5]
                    y_top5.index_add_(0, ti5, out_e[m5] * w_scale_top5[ti5, kp5].unsqueeze(-1))
                m4 = k_pos < 4
                if m4.any():
                    ti4, kp4 = tok_idx[m4], k_pos[m4]
                    y_top4.index_add_(0, ti4, out_e[m4] * w_scale_top4[ti4, kp4].unsqueeze(-1))

            def cmp_out(cand: torch.Tensor) -> dict:
                cos = float(F.cosine_similarity(y_moe.flatten(), cand.flatten(), dim=0).item())
                den = float(torch.dot(cand.flatten(), cand.flatten()).item())
                alpha = float(torch.dot(y_moe.flatten(), cand.flatten()).item() / max(den, 1e-12))
                rel_raw = float((torch.linalg.norm(y_moe - cand) / max(torch.linalg.norm(y_moe), 1e-12)).item())
                rel_scaled = float((torch.linalg.norm(y_moe - alpha * cand) / max(torch.linalg.norm(y_moe), 1e-12)).item())
                return {"cosine": cos, "opt_alpha": alpha, "rel_l2": rel_raw, "rel_l2_scaled": rel_scaled}

            ablation = {"topk5": cmp_out(y_top5), "topk4": cmp_out(y_top4)}

            # Shared expert + HC post -> update CPU residual stream for next layer
            sg = torch.clamp(F.linear(x_flat, td("ffn.shared_experts.w1.weight")), max=swiglu_lim)
            su = torch.clamp(F.linear(x_flat, td("ffn.shared_experts.w3.weight")), min=-swiglu_lim, max=swiglu_lim)
            y_shared = F.linear(F.silu(sg) * su, td("ffn.shared_experts.w2.weight"))
            ffn_out_cpu = (y_moe + y_shared).view(B, S, dim).cpu()
            gpu_cache.clear()
            del x_flat, y_moe, y_top5, y_top4, y_shared, scores, idx_top, wts_top

            x_next = (
                ffn_post_all_cpu.unsqueeze(-1) * ffn_out_cpu.unsqueeze(-2)
                + torch.sum(ffn_comb_all_cpu.unsqueeze(-1) * ffn_res_all_cpu.float().unsqueeze(-2), dim=2)
            )
            if not torch.isfinite(x_next).all():
                raise FloatingPointError(f"Non-finite residual detected at layer {lid:02d}")
            x_stream_cpu = x_next.to(torch.bfloat16).contiguous()
            pre_mix_cpu = ffn_pre_all_cpu.contiguous()

            tmp_npz = reap_npz.with_suffix(".reap.part.npz")
            np.savez_compressed(
                tmp_npz,
                reap_score=reap_score.astype(np.float32),
                freq=freq.astype(np.int32),
                mean_gate=mean_gate.astype(np.float32),
                act_rms_in=act_rms_in.astype(np.float32),
                act_rms_mid=act_rms_mid.astype(np.float32),
            )
            tmp_npz.replace(reap_npz)
            summary = {
                "layer": lid,
                "tokens": int(n_tok),
                "active_experts": int(np.sum(freq > 0)),
                "top5_experts_by_reap": np.argsort(-reap_score)[:5].tolist(),
                "ablation": ablation,
            }
            (out_dir / f"layer_{lid:02d}_reap.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

            tmp_ckpt = act_ckpt.with_suffix(".pt.part")
            torch.save(
                {
                    "next_layer": lid + 1,
                    "x_stream": x_stream_cpu,
                    "pre_mix": pre_mix_cpu,
                    "compress_kv": shared_compress_kv_cpu,
                    "index_k": shared_index_k_cpu,
                    "topk_idxs": shared_topk_idxs_cpu,
                },
                tmp_ckpt,
            )
            tmp_ckpt.replace(act_ckpt)
            print(
                f"[reap-calib] L{lid:02d} done | active={summary['active_experts']}/{n_experts} | "
                f"top4_cos={ablation['topk4']['cosine']:.4f} | top5_cos={ablation['topk5']['cosine']:.4f}",
                flush=True,
            )

            # Inline pack-pruned directly from already-loaded tensors_cpu (GPU-accelerated!)
            if pack_inline and not done_marker.exists():
                max_bytes = int(float(getattr(args, "max_out_gb", 45.0)) * (1024 ** 3))
                while max_bytes > 0:
                    cur_bytes = sum(
                        p.stat().st_size
                        for pat in ("layer_*_hot.strixe", "layer_*_cold.strixe", "layer_*_dense_fp8.safetensors", "*.part")
                        for p in out_dir.glob(pat)
                        if p.is_file()
                    )
                    if cur_bytes < max_bytes:
                        break
                    print(
                        f"[reap-pack] Waiting for .200 to drain disk ({cur_bytes / (1024**3):.1f} / {max_bytes / (1024**3):.1f} GiB)...",
                        flush=True,
                    )
                    time.sleep(15)

                is_sens = (lid <= 3) or (lid >= 36)
                n_keep = args.keep_sensitive if is_sens else args.keep_middle
                n_hot = args.hot_experts if args.hot_experts > 0 else n_keep
                tmp_dense = scratch_dir / f"layer_{lid:02d}_orig_dense.safetensors"
                write_raw_safetensors(tmp_dense, dense_items, metadata={"layer_id": lid})

                def get_exp_inline(orig_eid: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                    ep = f"ffn.experts.{orig_eid}."
                    gw = unpack_hf_mxfp4_interleaved(tensors_cpu[ep + "w1.weight"][2], tensors_cpu[ep + "w1.scale"][2], inter_dim, dim)
                    uw = unpack_hf_mxfp4_interleaved(tensors_cpu[ep + "w3.weight"][2], tensors_cpu[ep + "w3.scale"][2], inter_dim, dim)
                    dw = unpack_hf_mxfp4_interleaved(tensors_cpu[ep + "w2.weight"][2], tensors_cpu[ep + "w2.scale"][2], dim, inter_dim)
                    return gw, uw, dw

                pack_meta = pack_pruned_layer(
                    layer_id=lid,
                    dim=dim,
                    inter_dim=inter_dim,
                    n_keep=n_keep,
                    n_hot=n_hot,
                    reap_npz_path=reap_npz,
                    dense_in_path=tmp_dense,
                    out_dir=out_dir,
                    get_expert_weights_fn=get_exp_inline,
                    use_cuda=True,
                )
                tmp_dense.unlink(missing_ok=True)
                print(f"[reap-pack] L{lid:02d} inline packed: n_kept={pack_meta['n_kept']} hot={pack_meta['hot']}", flush=True)

        del tensors_cpu, dense_items
        for sh in needed:
            if sh not in future:
                (scratch_dir / sh).unlink(missing_ok=True)


# ----------------------------------------------------------------------------
# Stage 2 Packing: REAP Prune + Reorder Hot-First + Activation-Weighted HTQ2
# ----------------------------------------------------------------------------
def select_kept_experts(
    reap_score: np.ndarray,
    freq: np.ndarray,
    n_keep: int,
) -> List[int]:
    """Select n_keep experts by REAP saliency, then sort kept experts hottest-first by freq."""
    n_total = len(reap_score)
    n_keep = max(1, min(n_keep, n_total))
    # Sort descending by (reap_score, freq) to select kept experts
    order_reap = sorted(range(n_total), key=lambda e: (-float(reap_score[e]), -int(freq[e]), e))
    kept = order_reap[:n_keep]
    # Reorder kept experts descending by true routing frequency (then REAP) so 0..n_hot-1 are hottest
    kept_sorted = sorted(kept, key=lambda e: (-int(freq[e]), -float(reap_score[e]), e))
    return kept_sorted


def slice_dense_gate_safetensors(
    dense_in: Path,
    dense_out: Path,
    kept_ids: List[int],
    gate_bias_override: Optional[np.ndarray] = None,
) -> None:
    rdr = SafetensorsReader(dense_in)
    idx_arr = np.array(kept_ids, dtype=np.int64)
    items: List[Tuple[str, str, List[int], bytes]] = []
    for k in rdr.keys():
        dt, sh, raw = rdr.read_tensor_bytes(k)
        if k.endswith("ffn.gate.weight"):
            arr = raw_bytes_to_f32(dt, raw).reshape(sh)[idx_arr]
            items.append((k, dt, [len(kept_ids), int(sh[1])], f32_to_raw_bytes(arr, dt)))
        elif k.endswith("ffn.gate.bias"):
            if gate_bias_override is not None:
                arr = gate_bias_override[idx_arr]
            else:
                arr = raw_bytes_to_f32(dt, raw).reshape(sh)[idx_arr]
            items.append((k, dt, [len(kept_ids)], f32_to_raw_bytes(arr, dt)))
        elif k.endswith("ffn.gate.bias_vl"):
            arr = raw_bytes_to_f32(dt, raw).reshape(sh)[idx_arr]
            items.append((k, dt, [len(kept_ids)], f32_to_raw_bytes(arr, dt)))
        else:
            items.append((k, dt, sh, raw))
    write_raw_safetensors(dense_out, items, metadata=rdr.metadata)


def pack_pruned_layer(
    layer_id: int,
    dim: int,
    inter_dim: int,
    n_keep: int,
    n_hot: int,
    reap_npz_path: Path,
    dense_in_path: Path,
    out_dir: Path,
    get_expert_weights_fn: Callable[[int], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    use_cuda: bool = False,
) -> dict:
    done_marker = out_dir / f"layer_{layer_id:02d}.done"
    if done_marker.exists():
        return {"layer": layer_id, "skipped": True}

    reap_data = np.load(reap_npz_path)
    reap_score = reap_data["reap_score"]
    freq = reap_data["freq"]
    act_rms_in = reap_data["act_rms_in"]
    act_rms_mid = reap_data["act_rms_mid"]

    kept_ids = select_kept_experts(reap_score, freq, n_keep)
    n_kept = len(kept_ids)
    n_hot_actual = max(1, min(n_hot, n_kept))
    n_cold_actual = n_kept - n_hot_actual

    # Slice ffn.gate.* so logical expert 0..n_kept-1 matches pruned ordering directly
    dense_out_path = out_dir / f"layer_{layer_id:02d}_dense_fp8.safetensors"
    slice_dense_gate_safetensors(dense_in_path, dense_out_path, kept_ids)

    # Read back sliced gate bias for STRIXE2 header parity
    dense_rdr = SafetensorsReader(dense_out_path)
    gb_key = next(k for k in dense_rdr.keys() if k.endswith("ffn.gate.bias"))
    gb_dt, _, gb_raw = dense_rdr.read_tensor_bytes(gb_key)
    new_gate_bias = raw_bytes_to_f32(gb_dt, gb_raw)

    # Pre-normalize act_rms_mid global fallback for any cold kept expert with zero hits
    global_mid_rms = np.maximum(np.mean(act_rms_mid[kept_ids], axis=0), 1e-4).astype(np.float32)

    if use_cuda:
        import torch
        imp_in_t = torch.from_numpy(act_rms_in).to("cuda")

    def pack_kept_slot(new_eid: int) -> bytes:
        orig_eid = kept_ids[new_eid]
        gw, uw, dw = get_expert_weights_fn(orig_eid)
        mid_imp = act_rms_mid[orig_eid]
        if float(np.max(mid_imp)) <= 1e-8:
            mid_imp = global_mid_rms
        if use_cuda:
            import torch
            gw_b = encode_htq2_soa_act_weighted_torch(torch.from_numpy(gw).to("cuda"), imp_in_t)
            uw_b = encode_htq2_soa_act_weighted_torch(torch.from_numpy(uw).to("cuda"), imp_in_t)
            dw_b = encode_htq2_soa_act_weighted_torch(torch.from_numpy(dw).to("cuda"), torch.from_numpy(mid_imp).to("cuda"))
            return gw_b + uw_b + dw_b
        return (
            encode_htq2_soa_act_weighted_np(gw, act_rms_in)
            + encode_htq2_soa_act_weighted_np(uw, act_rms_in)
            + encode_htq2_soa_act_weighted_np(dw, mid_imp)
        )

    hot_ids = list(range(n_hot_actual))
    cold_ids = list(range(n_hot_actual, n_kept))

    stream_write_strixe_file(
        out_dir / f"layer_{layer_id:02d}_hot.strixe",
        layer_id=layer_id,
        n_hot_hdr=n_hot_actual,
        id_subset=hot_ids,
        pack_expert_fn=pack_kept_slot,
        n_total_experts=n_kept,
        dim=dim,
        inter_dim=inter_dim,
        gate_bias=new_gate_bias,
        label="hot",
    )
    if n_cold_actual > 0:
        stream_write_strixe_file(
            out_dir / f"layer_{layer_id:02d}_cold.strixe",
            layer_id=layer_id,
            n_hot_hdr=n_cold_actual,
            id_subset=cold_ids,
            pack_expert_fn=pack_kept_slot,
            n_total_experts=n_kept,
            dim=dim,
            inter_dim=inter_dim,
            gate_bias=new_gate_bias,
            label="cold",
        )

    meta = {
        "layer": layer_id,
        "n_orig": int(len(reap_score)),
        "n_kept": n_kept,
        "hot": n_hot_actual,
        "cold": n_cold_actual,
        "kept_orig_ids": kept_ids,
        "format": "STRIXE2_ACT_HTQ2",
    }
    done_marker.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return meta


def run_pack_pruned(args: argparse.Namespace) -> None:
    use_cuda = False
    try:
        import torch
        use_cuda = torch.cuda.is_available()
    except ImportError:
        pass

    core_dir = Path(args.core_dir)
    reap_dir = Path(args.reap_dir)
    out_dir = Path(args.out_dir)
    scratch_dir = Path(args.scratch_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((core_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    dim = int(tcfg["hidden_size"])
    inter_dim = int(tcfg["moe_intermediate_size"])
    idx_json = json.loads((core_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: Dict[str, str] = idx_json["weight_map"]
    base_url = f"https://huggingface.co/{args.repo}/resolve/main"

    layer_shards: Dict[int, List[str]] = {}
    for lid in range(args.start_layer, args.end_layer + 1):
        pref = f"layers.{lid}."
        layer_shards[lid] = sorted({fn for tn, fn in wm.items() if tn.startswith(pref) and ".engram." not in tn})

    for lid in range(args.start_layer, args.end_layer + 1):
        done_marker = out_dir / f"layer_{lid:02d}.done"
        if done_marker.exists() and not args.force:
            print(f"[reap-pack] Layer {lid:02d} already complete; skipping.", flush=True)
            continue

        reap_npz = reap_dir / f"layer_{lid:02d}_reap.npz"
        if not reap_npz.exists():
            raise FileNotFoundError(f"Missing calibration stats: {reap_npz}")

        is_sens = (lid <= 3) or (lid >= 36)
        n_keep = args.keep_sensitive if is_sens else args.keep_middle
        n_hot = args.hot_experts if args.hot_experts > 0 else n_keep

        needed = layer_shards[lid]
        future = {s for fl in range(lid + 1, args.end_layer + 1) for s in layer_shards[fl]}
        layer_raw: Dict[str, Tuple[str, List[int], bytes]] = {}
        dense_items: List[Tuple[str, str, List[int], bytes]] = []
        pref = f"layers.{lid}."
        for sh in needed:
            sp = _download_file_atomic(f"{base_url}/{sh}", scratch_dir / sh)
            rdr = SafetensorsReader(sp)
            for k in rdr.keys():
                if not k.startswith(pref):
                    continue
                short = k[len(pref) :]
                if ".experts." in short:
                    layer_raw[short] = rdr.read_tensor_bytes(k)
                else:
                    dt, shape, buf = rdr.read_tensor_bytes(k)
                    dense_items.append((short, dt, shape, buf))

        tmp_dense = scratch_dir / f"layer_{lid:02d}_orig_dense.safetensors"
        write_raw_safetensors(tmp_dense, dense_items, metadata={"layer_id": lid})

        def get_exp(orig_eid: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            ep = f"ffn.experts.{orig_eid}."
            gw = unpack_hf_mxfp4_interleaved(layer_raw[ep + "w1.weight"][2], layer_raw[ep + "w1.scale"][2], inter_dim, dim)
            uw = unpack_hf_mxfp4_interleaved(layer_raw[ep + "w3.weight"][2], layer_raw[ep + "w3.scale"][2], inter_dim, dim)
            dw = unpack_hf_mxfp4_interleaved(layer_raw[ep + "w2.weight"][2], layer_raw[ep + "w2.scale"][2], dim, inter_dim)
            return gw, uw, dw

        meta = pack_pruned_layer(
            layer_id=lid,
            dim=dim,
            inter_dim=inter_dim,
            n_keep=n_keep,
            n_hot=n_hot,
            reap_npz_path=reap_npz,
            dense_in_path=tmp_dense,
            out_dir=out_dir,
            get_expert_weights_fn=get_exp,
            use_cuda=use_cuda,
        )
        print(f"[reap-pack] L{lid:02d} packed: {meta}", flush=True)
        tmp_dense.unlink(missing_ok=True)
        del layer_raw, dense_items
        for sh in needed:
            if sh not in future:
                (scratch_dir / sh).unlink(missing_ok=True)


# ----------------------------------------------------------------------------
# Local End-to-End Dry Run (0 Colab CU)
# ----------------------------------------------------------------------------
def run_dry_run_local(args: argparse.Namespace) -> None:
    import shutil

    work = Path(args.work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[dry-run] Workspace: {work}", flush=True)
        # 1. Test build-calib with real DeepSeek tokenizer.json
        calib_args = argparse.Namespace(
            tokenizer=args.tokenizer,
            calib_out=str(work / "calib_tokens.npy"),
            num_seqs=16,
            seq_len=128,
        )
        calib_path = run_build_calib(calib_args)
        toks = np.load(calib_path)
        assert toks.shape == (16, 128) and toks.min() >= 0 and toks.max() < 129280

        # 2. Load 24 real MXFP4 experts from DSpark.gguf if present, else realistic random weights
        dim, inter_dim, n_orig, n_keep, n_hot = 5120, 2304, 24, 12, 8
        gguf_path = Path(args.gguf)
        experts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if gguf_path.exists():
            data_off, g_tensors = read_gguf_tensors(gguf_path)
            t_g = g_tensors["blk.0.ffn_gate_exps.weight"]
            t_u = g_tensors["blk.0.ffn_up_exps.weight"]
            t_d = g_tensors["blk.0.ffn_down_exps.weight"]
            mx_g = inter_dim * (dim // 32) * 17
            mx_d = dim * (inter_dim // 32) * 17
            with open(gguf_path, "rb") as f:
                for e in range(n_orig):
                    f.seek(data_off + t_g["offset"] + e * mx_g)
                    gw = unpack_mxfp4_expert(f.read(mx_g), inter_dim, dim)
                    f.seek(data_off + t_u["offset"] + e * mx_g)
                    uw = unpack_mxfp4_expert(f.read(mx_g), inter_dim, dim)
                    f.seek(data_off + t_d["offset"] + e * mx_d)
                    dw = unpack_mxfp4_expert(f.read(mx_d), dim, inter_dim)
                    experts.append((gw, uw, dw))
            print(f"[dry-run] Loaded {n_orig} real MXFP4 experts from {gguf_path.name} blk.0", flush=True)
        else:
            rng = np.random.default_rng(42)
            for _ in range(n_orig):
                experts.append((
                    (rng.standard_normal((inter_dim, dim)) * 0.02).astype(np.float32),
                    (rng.standard_normal((inter_dim, dim)) * 0.02).astype(np.float32),
                    (rng.standard_normal((dim, inter_dim)) * 0.02).astype(np.float32),
                ))
            print("[dry-run] Generated synthetic experts (GGUF not found)", flush=True)

        # 3. Evaluate weighted matvec MSE: RTN HTQ2 vs Activation-Weighted HTQ2 on real heavy-tailed activations
        rng = np.random.default_rng(2026)
        act_rms_in = np.ones(dim, dtype=np.float32)
        outlier_cols = rng.choice(dim, size=256, replace=False)
        act_rms_in[outlier_cols] = rng.uniform(6.0, 18.0, size=256).astype(np.float32)
        x_eval = (rng.standard_normal((64, dim)) * act_rms_in[None, :]).astype(np.float32)

        w_probe = experts[0][0][:512, :]  # slice rows for fast CPU parity timing check
        blob_rtn = encode_htq2_soa_act_weighted_np(w_probe, None)
        blob_act = encode_htq2_soa_act_weighted_np(w_probe, act_rms_in)
        w_rtn = decode_htq2_soa_np(blob_rtn, 512, dim)
        w_act = decode_htq2_soa_np(blob_act, 512, dim)

        y_ref = x_eval @ w_probe.T
        mse_rtn = float(np.mean((y_ref - (x_eval @ w_rtn.T)) ** 2))
        mse_act = float(np.mean((y_ref - (x_eval @ w_act.T)) ** 2))
        pct_drop = 100.0 * (mse_rtn - mse_act) / max(mse_rtn, 1e-18)
        print(f"[dry-run] Matvec MSE: RTN={mse_rtn:.6e} | ActWeighted={mse_act:.6e} | improvement={pct_drop:.2f}%", flush=True)
        assert mse_act < mse_rtn, f"Expected activation-weighted HTQ2 to beat RTN: {mse_act} >= {mse_rtn}"

        # 4. Prepare mock REAP scores and dense safetensors slice (use real layer_00_dense_fp8 if available)
        reap_score = np.linspace(1.0, 24.0, n_orig, dtype=np.float32)
        freq = np.arange(1, n_orig + 1, dtype=np.int32) * 7
        act_rms_mid = np.ones((n_orig, inter_dim), dtype=np.float32)
        reap_npz = work / "layer_00_reap.npz"
        np.savez_compressed(reap_npz, reap_score=reap_score, freq=freq, mean_gate=reap_score * 0.1, act_rms_in=act_rms_in, act_rms_mid=act_rms_mid)

        dense_src = Path(args.dense_sample)
        if not dense_src.exists():
            dense_src = work / "mock_dense.safetensors"
            gw_b = f32_to_raw_bytes(rng.standard_normal((n_orig, dim)).astype(np.float32), "BF16")
            gb_b = f32_to_raw_bytes(np.arange(n_orig, dtype=np.float32) * 0.01, "F32")
            write_raw_safetensors(dense_src, [("ffn.gate.weight", "BF16", [n_orig, dim], gw_b), ("ffn.gate.bias", "F32", [n_orig], gb_b)])
        else:
            # Trim 384-row real dense gate down to n_orig=24 rows for dry-run match
            rdr = SafetensorsReader(dense_src)
            items = []
            for k in rdr.keys():
                dt, sh, raw = rdr.read_tensor_bytes(k)
                if k in ("ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl"):
                    arr = raw_bytes_to_f32(dt, raw).reshape(sh)[:n_orig]
                    items.append((k, dt, [n_orig] + sh[1:], f32_to_raw_bytes(arr, dt)))
                else:
                    items.append((k, dt, sh, raw))
            dense_src = work / "trimmed_dense_24.safetensors"
            write_raw_safetensors(dense_src, items, metadata=rdr.metadata)

        # 5. Full pack-pruned -> hot/cold STRIXE2 + dense safetensors
        out_dir = work / "out"
        meta = pack_pruned_layer(
            layer_id=0,
            dim=dim,
            inter_dim=inter_dim,
            n_keep=n_keep,
            n_hot=n_hot,
            reap_npz_path=reap_npz,
            dense_in_path=dense_src,
            out_dir=out_dir,
            get_expert_weights_fn=lambda eid: experts[eid],
            use_cuda=False,
        )
        assert not meta.get("skipped") and meta["n_kept"] == n_keep

        # Verify STRIXE2 header and sliced dense shapes
        stride = htq2_soa_expert_stride_bytes(dim, inter_dim)
        hot_p = out_dir / "layer_00_hot.strixe"
        cold_p = out_dir / "layer_00_cold.strixe"
        with open(hot_p, "rb") as f:
            hdr = struct.unpack(STRIXE_HEADER_FMT, f.read(64))
        assert hdr[0] == STRIXE_MAGIC and hdr[1] == STRIXE_VERSION
        assert hdr[5] == n_keep and hdr[6] == n_hot and hdr[8] == stride
        assert hot_p.stat().st_size == 4096 + n_hot * stride
        assert cold_p.stat().st_size == 4096 + (n_keep - n_hot) * stride

        out_dense = SafetensorsReader(out_dir / "layer_00_dense_fp8.safetensors")
        assert out_dense.tensors["ffn.gate.weight"]["shape"] == [n_keep, dim]
        assert out_dense.tensors["ffn.gate.bias"]["shape"] == [n_keep]

        # 6. Verify checkpoint resume skips completed layer cleanly
        meta2 = pack_pruned_layer(
            layer_id=0, dim=dim, inter_dim=inter_dim, n_keep=n_keep, n_hot=n_hot,
            reap_npz_path=reap_npz, dense_in_path=dense_src, out_dir=out_dir,
            get_expert_weights_fn=lambda eid: experts[eid], use_cuda=False,
        )
        assert meta2.get("skipped") is True
        print("[dry-run] ALL ASSERTIONS PASSED (STRIXE2 headers, dense shapes, act-HTQ2 MSE gain, idempotent resume).", flush=True)
    finally:
        if not args.keep_work and work.exists():
            shutil.rmtree(work)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2 REAP pruning & activation-weighted HTQ2 calibration")
    ap.add_argument("--mode", choices=["build-calib", "calibrate", "pack-pruned", "calibrate-and-pack", "dry-run-local"], required=True)
    ap.add_argument("--repo", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--tokenizer", default="<models>/ds41_glacier_code/core/tokenizer.json")
    ap.add_argument("--core-dir", default="<models>/ds41_glacier_code/core")
    ap.add_argument("--calib-out", default="/tmp/reap_calib/calib_tokens.npy")
    ap.add_argument("--calib-tokens", default="/tmp/reap_calib/calib_tokens.npy")
    ap.add_argument("--num-seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--out-dir", default="/tmp/reap_out")
    ap.add_argument("--reap-dir", default="/tmp/reap_out")
    ap.add_argument("--scratch-dir", default="/tmp/reap_shards")
    ap.add_argument("--engram-dir", default="")
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=39)
    ap.add_argument("--keep-sensitive", type=int, default=192)
    ap.add_argument("--keep-middle", type=int, default=160)
    ap.add_argument("--hot-experts", type=int, default=0, help="0 => pack all kept experts as hot")
    ap.add_argument("--max-out-gb", type=float, default=45.0, help="Pause packing when out-dir heavy blobs exceed this GiB limit")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gguf", default="<models>/ds41_rd/DeepSeek-V4.1-Flash-1214-DSpark.gguf")
    ap.add_argument("--dense-sample", default="<models>/ds41_glacier_code/layer_00_dense_fp8.safetensors")
    ap.add_argument("--work-dir", default="/tmp/reap_dryrun")
    ap.add_argument("--keep-work", action="store_true")
    args = ap.parse_args()

    try:
        if args.mode == "build-calib":
            run_build_calib(args)
        elif args.mode in ("calibrate", "calibrate-and-pack"):
            run_calibrate(args)
        elif args.mode == "pack-pruned":
            run_pack_pruned(args)
        else:
            run_dry_run_local(args)
        return 0
    except Exception as exc:
        err_dir = Path(args.out_dir if args.mode != "dry-run-local" else args.work_dir)
        try:
            err_dir.mkdir(parents=True, exist_ok=True)
            (err_dir / "reap_error.json").write_text(
                json.dumps({"mode": args.mode, "error": str(exc), "traceback": traceback.format_exc()}, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
        traceback.print_exc()
        # Keep any persistent GPU runtime alive on error for resume
        return 1


if __name__ == "__main__":
    sys.exit(main())
