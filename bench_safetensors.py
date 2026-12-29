#!/usr/bin/env python3
"""
TensorZip v2.0 — Python ctypes Wrapper & Drop-In PyTorch .safetensors Loader
Verifies:
  1. Bit-exact SHA-256 round-trip via libtensorzip.so
  2. Direct zero-copy PyTorch tensor loading via torch.frombuffer on decompressed buffer
"""
import ctypes
import hashlib
import json
import os
import struct
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(SCRIPT_DIR, "libtensorzip.so")

_lib = ctypes.CDLL(LIB_PATH)
_lib.tz_simd_name.restype = ctypes.c_char_p
_lib.tz_decompressed_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_lib.tz_decompressed_size.restype = ctypes.c_uint64
_lib.tz_compress_alloc.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
]
_lib.tz_compress_alloc.restype = ctypes.c_size_t
_lib.tz_free.argtypes = [ctypes.c_void_p]
_lib.tz_decompress_into.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
]
_lib.tz_decompress_into.restype = ctypes.c_int


def simd_backend() -> str:
    return _lib.tz_simd_name().decode("utf-8")


def compress_bytes(raw: bytes, threads: int = 1) -> bytes:
    out_ptr = ctypes.c_void_p()
    n = _lib.tz_compress_alloc(raw, len(raw), threads, ctypes.byref(out_ptr))
    if n == 0 or not out_ptr.value:
        raise RuntimeError("TensorZip compression failed")
    try:
        return ctypes.string_at(out_ptr.value, n)
    finally:
        _lib.tz_free(out_ptr)


def decompress_into_bytearray(comp: bytes, threads: int = 1) -> bytearray:
    orig_sz = _lib.tz_decompressed_size(comp, len(comp))
    if orig_sz == 0 and len(comp) > 32:
        raise RuntimeError("Invalid TensorZip archive")
    buf = bytearray(orig_sz)
    dst = (ctypes.c_ubyte * orig_sz).from_buffer(buf)
    ok = _lib.tz_decompress_into(comp, len(comp), dst, orig_sz, threads)
    if not ok:
        raise RuntimeError("TensorZip decompression failed")
    return buf


def load_safetensors_torch(buf: bytearray) -> dict:
    """Zero-copy drop-in loader directly into PyTorch tensors via torch.frombuffer."""
    import torch

    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
    }
    hdr_len = struct.unpack_from("<Q", buf, 0)[0]
    meta = json.loads(bytes(buf[8 : 8 + hdr_len]).decode("utf-8"))
    base = 8 + hdr_len
    tensors = {}
    mv = memoryview(buf)
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dt = dtype_map[info["dtype"]]
        shape = tuple(info["shape"])
        t = torch.frombuffer(mv[base + start : base + end], dtype=dt).reshape(shape)
        tensors[name] = t
    return tensors


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <model.safetensors> [threads=2]")
        sys.exit(1)
    path = sys.argv[1]
    threads = int(sys.argv[2]) if len(sys.argv) >= 3 else 2

    with open(path, "rb") as f:
        raw = f.read()
    orig_sha = hashlib.sha256(raw).hexdigest()

    t0 = time.perf_counter()
    comp = compress_bytes(raw, threads=threads)
    t_comp = time.perf_counter() - t0
    del raw

    t0 = time.perf_counter()
    restored = decompress_into_bytearray(comp, threads=threads)
    t_dec = time.perf_counter() - t0
    dec_sha = hashlib.sha256(restored).hexdigest()
    assert orig_sha == dec_sha, f"SHA-256 MISMATCH: {orig_sha} != {dec_sha}"

    ratio = len(restored) / len(comp)
    print(f"[TensorZip v2.0 | SIMD={simd_backend()}] {os.path.basename(path)}")
    print(f"  Size: {len(restored):,} B -> {len(comp):,} B | Ratio: {ratio:.4f}x ({(1 - 1/ratio)*100:.2f}% saved)")
    print(f"  Compress ({threads}T): {(len(restored)/1e6)/t_comp:.1f} MB/s | Decompress ({threads}T): {(len(restored)/1e9)/t_dec:.3f} GB/s")
    print(f"  SHA-256: {dec_sha} (EXACT MATCH)")

    try:
        tensors = load_safetensors_torch(restored)
        sample_name = next(iter(tensors))
        sample_t = tensors[sample_name]
        print(f"  PyTorch torch.frombuffer: loaded {len(tensors)} tensors cleanly (e.g. {sample_name}: {tuple(sample_t.shape)} {sample_t.dtype})")
    except ImportError:
        print("  PyTorch not installed; skipping torch.frombuffer verification.")


if __name__ == "__main__":
    main()
