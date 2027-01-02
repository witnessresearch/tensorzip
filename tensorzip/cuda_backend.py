"""Optional CUDA warp-parallel 32-way rANS GPU decompression backend."""
from __future__ import annotations

import struct
from pathlib import Path

_CUDA_MOD = None


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _load_cuda_ext():
    global _CUDA_MOD
    if _CUDA_MOD is not None:
        return _CUDA_MOD
    from torch.utils.cpp_extension import load

    cu_path = Path(__file__).resolve().parent.parent / "cuda" / "tensorzip_gpu.cu"
    if not cu_path.exists():
        raise FileNotFoundError(f"Missing CUDA kernel source: {cu_path}")

    _CUDA_MOD = load(
        name="tensorzip_cuda_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    return _CUDA_MOD


def decompress_to_cuda_u8(comp: bytes, device: str = "cuda"):
    """Decompress a .tz archive directly into a contiguous CUDA uint8 tensor in VRAM."""
    import torch

    if len(comp) < 32 or comp[:4] != b"TZIP":
        raise ValueError("Invalid TensorZip archive header")
    version, orig_size, hdr_pass, blk_sz, num_blocks = struct.unpack_from("<IQQII", comp, 4)
    if version != 2:
        raise ValueError(f"Unsupported TensorZip format version: {version}")

    ext = _load_cuda_ext()
    comp_cpu = torch.frombuffer(memoryview(comp), dtype=torch.uint8)
    comp_gpu = comp_cpu.to(device=device, non_blocking=True)
    out_gpu = torch.empty((orig_size,), dtype=torch.uint8, device=device)
    ext.decompress_cuda(comp_gpu, out_gpu, int(hdr_pass), int(blk_sz), int(num_blocks))
    return out_gpu
