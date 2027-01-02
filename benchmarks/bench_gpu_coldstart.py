#!/usr/bin/env python3
"""
TensorZip v3.0 — End-to-End Cold-Start & Multi-Dtype Benchmark (BF16, FP16, FP8 E4M3/E5M2)
Run on any CPU or NVIDIA GPU (Colab T4/L4, Kaggle, RunPod H100/B200):

    python3 benchmarks/bench_gpu_coldstart.py --model path/to/model.safetensors
    python3 benchmarks/bench_gpu_coldstart.py --synthetic-mb 128
"""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import time
from pathlib import Path

import tensorzip as tz


def _make_synthetic_safetensors(size_mb: int, dtype_name: str, out_path: Path) -> bytes:
    import torch

    torch.manual_seed(42)
    if dtype_name == "bf16":
        n = (size_mb * 1024 * 1024) // 2
        w = (torch.randn(n, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    elif dtype_name == "fp16":
        n = (size_mb * 1024 * 1024) // 2
        w = (torch.randn(n, dtype=torch.float32) * 0.02).to(torch.float16)
    elif dtype_name == "fp8_e4m3":
        n = size_mb * 1024 * 1024
        w = (torch.randn(n, dtype=torch.float32) * 0.02).to(torch.float8_e4m3fn)
    elif dtype_name == "fp8_e5m2":
        n = size_mb * 1024 * 1024
        w = (torch.randn(n, dtype=torch.float32) * 0.02).to(torch.float8_e5m2)
    else:
        raise ValueError(dtype_name)

    raw = tz._serialize_safetensors({"model.layers.0.mlp.weight": w})
    out_path.write_bytes(raw)
    return raw


def bench_one(label: str, raw_path: Path, threads: int):
    raw = raw_path.read_bytes()
    orig_sha = hashlib.sha256(raw).hexdigest()
    tz_path = raw_path.with_suffix(".safetensors.tz")

    t0 = time.perf_counter()
    comp = tz.compress_bytes(raw, threads=threads)
    t_comp = time.perf_counter() - t0
    tz_path.write_bytes(comp)

    info = tz.inspect(tz_path)

    # CPU warm decode
    t0 = time.perf_counter()
    dec_cpu = tz.decompress_bytes(comp, threads=threads)
    t_cpu = time.perf_counter() - t0
    assert hashlib.sha256(dec_cpu).hexdigest() == orig_sha, "CPU SHA-256 MISMATCH!"

    print(f"\n=== {label} ({len(raw)/1e6:.2f} MB) ===")
    print(f"  TensorZip v3 [{tz.simd_backend()}]:")
    print(f"    Ratio:         {info['ratio']:.4f}x ({info['saved_pct']:.2f}% saved)")
    print(f"    Modes:         {info['block_modes']}")
    print(f"    CPU Compress:  {len(raw)/1e6/t_comp:.1f} MB/s ({threads}T)")
    print(f"    CPU Decode:    {len(raw)/1e9/t_cpu:.3f} GB/s ({threads}T) | SHA-256 EXACT")

    # Optional CUDA direct-to-VRAM benchmark
    try:
        import torch
        if torch.cuda.is_available():
            from tensorzip.cuda_backend import decompress_to_cuda_u8

            # Warmup JIT + GPU clocks
            _ = decompress_to_cuda_u8(comp, device="cuda")
            torch.cuda.synchronize()

            # Measure raw H2D baseline
            raw_cpu = torch.frombuffer(memoryview(raw), dtype=torch.uint8).pin_memory()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw_gpu = raw_cpu.to("cuda", non_blocking=False)
            torch.cuda.synchronize()
            t_raw_h2d = time.perf_counter() - t0

            # Measure TensorZip compressed H2D + Warp-rANS GPU decode
            t0 = time.perf_counter()
            out_gpu = decompress_to_cuda_u8(comp, device="cuda")
            torch.cuda.synchronize()
            t_tz_gpu = time.perf_counter() - t0

            # Bit-exact GPU check
            assert torch.equal(raw_gpu, out_gpu), "GPU CUDA BIT-EXACT MISMATCH!"
            print(f"  CUDA GPU ({torch.cuda.get_device_name(0)}):")
            print(f"    Raw H2D -> VRAM:         {t_raw_h2d*1e3:.2f} ms ({len(raw)/1e9/t_raw_h2d:.2f} GB/s)")
            print(f"    TensorZip H2D+Warp-rANS: {t_tz_gpu*1e3:.2f} ms ({len(raw)/1e9/t_tz_gpu:.2f} GB/s effective) | BIT-EXACT")
            print(f"    Speedup vs Raw H2D:      {t_raw_h2d/t_tz_gpu:.2f}x")
    except Exception as e:
        print(f"  [CUDA skipped: {e}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None, help="Path to a real .safetensors file")
    ap.add_argument("--synthetic-mb", type=int, default=32, help="Size in MB per synthetic dtype test")
    ap.add_argument("-t", "--threads", type=int, default=min(os.cpu_count() or 2, 4))
    args = ap.parse_args()

    if args.model:
        bench_one(os.path.basename(args.model), Path(args.model), args.threads)
        return

    with tempfile.TemporaryDirectory() as td:
        for dt in ["bf16", "fp16", "fp8_e4m3", "fp8_e5m2"]:
            try:
                p = Path(td) / f"synth_{dt}.safetensors"
                _make_synthetic_safetensors(args.synthetic_mb, dt, p)
                bench_one(f"Synthetic LLM Weights ({dt.upper()})", p, args.threads)
            except Exception as e:
                print(f"Skipping {dt}: {e}")


if __name__ == "__main__":
    main()
