"""
TensorZip v3.0 — Zero-Loss BF16/FP16/FP8 LLM Checkpoint Compression Engine.

Drop-in replacement for safetensors.torch.save_file / load_file with automatic
per-block AVX-512 / AVX2 / ARM64-NEON / CUDA warp-parallel 32-way rANS.
"""
from __future__ import annotations

import ctypes
import json
import os
import struct
from pathlib import Path
from typing import Any

from ._native import get_lib

__version__ = "3.0.0"
__all__ = [
    "__version__",
    "simd_backend",
    "compress_bytes",
    "decompress_bytes",
    "compress_file",
    "decompress_file",
    "save_file",
    "load_file",
    "inspect",
]

MODE_NAMES = {
    0: "RAW",
    1: "ZERO",
    2: "ROL1_HI_RANS (BF16/FP16)",
    3: "ROL1_DUAL_RANS (Structured 16b)",
    4: "BYTE_RANS (FP8/INT8)",
}


def _default_threads(threads: int | None) -> int:
    if threads is not None and threads > 0:
        return int(threads)
    return max(1, min(os.cpu_count() or 1, 8))


def simd_backend() -> str:
    """Return the compiled CPU SIMD tier (AVX-512BW/VBMI2, AVX2, ARM64-NEON, or Scalar)."""
    return get_lib().tz_simd_name().decode("utf-8")


def compress_bytes(data: bytes | bytearray | memoryview, threads: int | None = None) -> bytes:
    """Losslessly compress raw bytes (including .safetensors files) into TensorZip format."""
    lib = get_lib()
    mv = memoryview(data)
    if not mv.c_contiguous:
        data = bytes(mv)
        mv = memoryview(data)
    n_bytes = mv.nbytes
    t = _default_threads(threads)
    out_ptr = ctypes.c_void_p()
    raw_bytes = bytes(mv) if not isinstance(data, bytes) else data
    comp_n = lib.tz_compress_alloc(raw_bytes, n_bytes, t, ctypes.byref(out_ptr))
    if comp_n == 0 or not out_ptr.value:
        raise RuntimeError("TensorZip compression failed")
    try:
        return ctypes.string_at(out_ptr.value, comp_n)
    finally:
        lib.tz_free(out_ptr)


def decompress_bytes(comp: bytes | bytearray | memoryview, threads: int | None = None) -> bytearray:
    """Decompress a TensorZip archive into a writable bytearray (zero-copy friendly for torch.frombuffer)."""
    lib = get_lib()
    raw = bytes(comp) if not isinstance(comp, bytes) else comp
    orig_sz = lib.tz_decompressed_size(raw, len(raw))
    if orig_sz == 0 and len(raw) > 32:
        raise ValueError("Invalid TensorZip archive")
    buf = bytearray(orig_sz)
    if orig_sz == 0:
        return buf
    dst = (ctypes.c_ubyte * orig_sz).from_buffer(buf)
    ok = lib.tz_decompress_into(raw, len(raw), dst, orig_sz, _default_threads(threads))
    if not ok:
        raise RuntimeError("TensorZip decompression failed (corrupt or truncated stream)")
    return buf


def compress_file(in_path: str | os.PathLike, out_path: str | os.PathLike, threads: int | None = None) -> dict[str, Any]:
    """Compress a file on disk (e.g., model.safetensors -> model.safetensors.tz)."""
    raw = Path(in_path).read_bytes()
    comp = compress_bytes(raw, threads=threads)
    Path(out_path).write_bytes(comp)
    ratio = len(raw) / max(1, len(comp))
    return {
        "input_bytes": len(raw),
        "output_bytes": len(comp),
        "ratio": ratio,
        "saved_pct": (1.0 - 1.0 / ratio) * 100.0,
    }


def decompress_file(in_path: str | os.PathLike, out_path: str | os.PathLike, threads: int | None = None) -> int:
    """Decompress a .tz file on disk back to its exact original bytes."""
    comp = Path(in_path).read_bytes()
    raw = decompress_bytes(comp, threads=threads)
    Path(out_path).write_bytes(raw)
    return len(raw)


def _torch_dtype_maps():
    import torch

    to_st = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.float64: "F64",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }
    if hasattr(torch, "float8_e4m3fn"):
        to_st[torch.float8_e4m3fn] = "F8_E4M3"
    if hasattr(torch, "float8_e5m2"):
        to_st[torch.float8_e5m2] = "F8_E5M2"
    from_st = {v: k for k, v in to_st.items()}
    return to_st, from_st


def _serialize_safetensors(tensors: dict[str, Any], metadata: dict[str, str] | None = None) -> bytes:
    """Zero-dependency safetensors binary serializer supporting BF16, FP16, FP8, FP32, INT*."""
    import torch

    to_st, _ = _torch_dtype_maps()
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for '{name}', got {type(t)}")
        t_cpu = t.detach().contiguous().cpu()
        if t_cpu.dtype not in to_st:
            raise ValueError(f"Unsupported dtype {t_cpu.dtype} for tensor '{name}'")
        raw = t_cpu.view(torch.uint8).numpy().tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": to_st[t_cpu.dtype],
            "shape": list(t_cpu.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


def save_file(
    tensors: dict[str, Any],
    filename: str | os.PathLike,
    metadata: dict[str, str] | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Drop-in replacement for safetensors.torch.save_file that writes compressed .safetensors.tz."""
    raw = _serialize_safetensors(tensors, metadata=metadata)
    comp = compress_bytes(raw, threads=threads)
    Path(filename).write_bytes(comp)
    ratio = len(raw) / max(1, len(comp))
    return {
        "raw_bytes": len(raw),
        "compressed_bytes": len(comp),
        "ratio": ratio,
        "saved_pct": (1.0 - 1.0 / ratio) * 100.0,
    }


def load_file(
    filename: str | os.PathLike,
    device: str = "cpu",
    threads: int | None = None,
    use_gpu_kernel: bool = True,
) -> dict[str, Any]:
    """
    Drop-in replacement for safetensors.torch.load_file for .tz archives.

    - On device='cpu': zero-copy torch.frombuffer directly over the decompressed buffer.
    - On device='cuda' (when CUDA + nvcc are available and use_gpu_kernel=True):
      streams compressed bytes to GPU and runs the warp-parallel 32-way rANS CUDA kernel
      directly in VRAM, slicing tensors zero-copy from the VRAM buffer!
    """
    import torch

    _, from_st = _torch_dtype_maps()
    comp = Path(filename).read_bytes()

    if str(device).startswith("cuda") and use_gpu_kernel:
        try:
            from .cuda_backend import cuda_available, decompress_to_cuda_u8

            if cuda_available():
                out_gpu = decompress_to_cuda_u8(comp, device=str(device))
                hdr_len = struct.unpack_from("<Q", comp, 32)[0]
                meta = json.loads(comp[40 : 40 + hdr_len].decode("utf-8"))
                base = 8 + hdr_len
                tensors = {}
                for name, info in meta.items():
                    if name == "__metadata__":
                        continue
                    start, end = info["data_offsets"]
                    dt = from_st[info["dtype"]]
                    shape = tuple(info["shape"])
                    tensors[name] = out_gpu[base + start : base + end].view(dt).reshape(shape)
                return tensors
        except Exception:
            # Graceful fallback to fast multi-threaded CPU SIMD + H2D transfer
            pass

    buf = decompress_bytes(comp, threads=threads)
    hdr_len = struct.unpack_from("<Q", buf, 0)[0]
    meta = json.loads(bytes(buf[8 : 8 + hdr_len]).decode("utf-8"))
    base = 8 + hdr_len
    mv = memoryview(buf)
    tensors = {}
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dt = from_st[info["dtype"]]
        shape = tuple(info["shape"])
        t = torch.frombuffer(mv[base + start : base + end], dtype=dt).reshape(shape)
        if str(device) != "cpu":
            t = t.to(device=device)
        tensors[name] = t
    return tensors


def inspect(filename: str | os.PathLike) -> dict[str, Any]:
    """Inspect a .tz archive header and per-block mode distribution without decompressing."""
    data = Path(filename).read_bytes()
    if len(data) < 32 or data[:4] != b"TZIP":
        raise ValueError("Not a valid TensorZip archive")
    version, orig_size, hdr_pass, blk_sz, num_blocks = struct.unpack_from("<IQQII", data, 4)
    idx_off = 32 + hdr_pass
    mode_counts: dict[str, int] = {}
    for b in range(num_blocks):
        _, _, meta = struct.unpack_from("<QII", data, idx_off + b * 16)
        mode = meta >> 28
        label = MODE_NAMES.get(mode, f"UNKNOWN({mode})")
        mode_counts[label] = mode_counts.get(label, 0) + 1
    ratio = orig_size / max(1, len(data))
    return {
        "format_version": version,
        "original_bytes": orig_size,
        "compressed_bytes": len(data),
        "ratio": ratio,
        "saved_pct": (1.0 - 1.0 / ratio) * 100.0,
        "safetensors_header_bytes": hdr_pass,
        "block_size": blk_sz,
        "num_blocks": num_blocks,
        "block_modes": mode_counts,
    }
