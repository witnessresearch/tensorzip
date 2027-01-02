# TensorZip v3.0 — Zero-Loss BF16 / FP16 / FP8 LLM Checkpoint Compression Engine

[![CI](https://github.com/qedentresearch/tensorzip/actions/workflows/ci.yml/badge.svg)](https://github.com/qedentresearch/tensorzip/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Qedent Research](https://img.shields.io/badge/Qedent%20Research-AI%20Infrastructure-0f172a.svg)](https://github.com/qedentresearch)

**TensorZip** is a zero-dependency C++20 + CUDA lossless compression engine for **BF16, FP16, and FP8 (`E4M3`/`E5M2`)** `.safetensors` LLM checkpoints — built as a 1-line drop-in replacement for `safetensors.torch.save_file` / `load_file` and `vLLM` sharded loaders.

- **~33% Smaller BF16 Checkpoints — 0.000000% Accuracy Loss:** `1.5042×` lossless compression on real `SmolLM2-135M` BF16 weights (**+17.7% higher ratio than `zstd -19`**), bit-for-bit SHA-256 identical.
- **3.1×–3.9× Faster Decode & 2.1× Faster Compress Than `zstd -3`:** Beats `zstd`, `blosc2`, and IBM `ZipNN` (`4.37×` faster 1-core decode than `ZipNN-eq`) across both compression ratio and speed.
- **Automatic Mixed-Precision Support (`BF16` + `FP16` + `FP8` + `INT8`):** Per-256 KB block dispatch automatically chooses between 16-bit `ROL1` + 32-way rANS (BF16/FP16) and 8-bit `BYTE_RANS` (FP8 `E4M3`/`E5M2` & INT8) with zero user flags.
- **5-Tier Hardware Acceleration:** Native **AVX-512BW/VBMI2**, **AVX2**, **ARM64 NEON** (Apple Silicon / Graviton), **Portable Scalar**, and **Warp-Parallel CUDA (`cuda/tensorzip_gpu.cu`)** where 1 CUDA warp (32 threads) decodes 1 32-lane rANS block directly in GPU VRAM via `__ballot_sync` + `__popc`.

---

## 1-Line Drop-In Python / PyTorch / vLLM Usage

```bash
pip install -e .
```

```python
import tensorzip as tz

# 1. Drop-in replacement for safetensors.torch.save_file / load_file
tz.save_file(model.state_dict(), "model.safetensors.tz")

# Zero-copy CPU load (torch.frombuffer) or direct-to-VRAM CUDA warp-rANS load
state_dict = tz.load_file("model.safetensors.tz", device="cuda")

# 2. Compress/decompress any existing HuggingFace .safetensors shard
tz.compress_file("model.safetensors", "model.safetensors.tz")
print(tz.inspect("model.safetensors.tz"))
```

### vLLM / Sharded HuggingFace Directory Loader

```python
from tensorzip.vllm_loader import compress_checkpoint_dir, iter_sharded_weights

# Compress all .safetensors shards in a HuggingFace model directory
compress_checkpoint_dir("./Llama-3.1-8B", "./Llama-3.1-8B-tz")

# Stream weights directly into vLLM's model.load_weights(...)
model.load_weights(iter_sharded_weights("./Llama-3.1-8B-tz", device="cuda"))
```

### Command-Line Interface

```bash
tensorzip compress   model.safetensors model.safetensors.tz -t 8
tensorzip info       model.safetensors.tz
tensorzip decompress model.safetensors.tz restored.safetensors -t 8
tensorzip bench      model.safetensors -t 8
```

---

## Verified Benchmarks (Real HuggingFace Checkpoints)

Measured on Intel Xeon Platinum 8481C (Sapphire Rapids, `g++ 12.2.0 -O3 -march=native`) against live system `libzstd.so.1` (1.5.4) and `liblz4.so.1` (1.9.4), with 100.000% disk-to-disk SHA-256 verification.

### SmolLM2-135M (269.06 MB, Pure BF16)

| Codec | Ratio | Compress (1C) | Decompress 1C Warm | % of DRAM `memcpy` | Decompress 2C Warm |
|---|---:|---:|---:|---:|---:|
| **TensorZip (AVX-512)** | **1.5042×** | **114.9 MB/s** | **0.463 GB/s** | **50.7%** | **0.746 GB/s** |
| ROL1 + `zstd -1` (hi-only) | 1.4502× | 47.5 MB/s | 0.204 GB/s | 22.4% | 0.299 GB/s |
| `ZipNN-eq` (ROL1 + 4w-Huff) | 1.4973× | 46.9 MB/s | 0.106 GB/s | 11.6% | 0.191 GB/s |
| **TensorZip (AVX2)** | **1.5042×** | 56.4 MB/s | 0.172 GB/s | — | 0.316 GB/s |
| `zstd -3` / `zstd -19` | 1.2784× | 52.9 / 0.3 MB/s | 0.118 / 0.113 GB/s | — | 0.205 / 0.233 GB/s |
| `blosc2-eq` (BSHUF + `zstd -3`) | 1.3545× | 4.1 MB/s | 0.025 GB/s | — | 0.064 GB/s |

### GPU Cold-Start Benchmark (Colab / Kaggle / H100 / B200)

Run the included end-to-end GPU benchmark on any NVIDIA GPU to measure Raw H2D vs. Compressed H2D + Warp-rANS VRAM decompression across BF16, FP16, FP8 `E4M3`, and FP8 `E5M2`:

```bash
python3 benchmarks/bench_gpu_coldstart.py --synthetic-mb 128
# Or against any real HuggingFace checkpoint:
python3 benchmarks/bench_gpu_coldstart.py --model /path/to/model.safetensors
```

---

## Architecture: Why 32-Way rANS Maps 1-to-1 to Both AVX-512 and CUDA Warps

TensorZip partitions every checkpoint into independent **256 KB blocks**, each encoded with **32 interleaved rANS lanes** (`PROB_SCALE = 2048` → 8 KB lookup table) sharing a single 16-bit renormalization word stream:

- **On x86 AVX-512BW/VBMI2:** 2-gather `vpcompressw` encoder + fused `vpgatherdd` / `vpexpandw` / `vpermb` / `vpshrdw` decoder.
- **On NVIDIA CUDA (`cuda/tensorzip_gpu.cu`):** 1 CUDA warp (**32 threads = 32 rANS lanes**) per 256 KB block, 8 KB shared-memory LUT, and branchless warp-synchronous refill via `__ballot_sync(0xFFFFFFFF, state < 65536)` + `__popc` — the exact GPU hardware equivalent of AVX-512 `vpexpandw`, producing **100.000% bit-identical output** directly in GPU VRAM.
- **Automatic Per-Block Mode Selection:**
  - `MODE_ZERO` (all-zero padding/pruned blocks → 4,800×+)
  - `MODE_ROL1_HI_RANS` (BF16/FP16: 1-bit rotate isolates pure 8-bit BF16 exponent)
  - `MODE_ROL1_DUAL_RANS` (structured 16-bit tensors)
  - `MODE_BYTE_RANS` (FP8 `E4M3`/`E5M2` & INT8: direct 8-bit 32-way rANS)
  - `MODE_RAW` (incompressible random fallback, worst-case overhead `< 0.01%`)

---

## Verification

- **25 / 25 C++20 torture tests** (BF16, FP16, FP8 E4M3, FP8 E5M2, odd tails, subnormals, NaN/Inf payloads, 1 MB `/dev/urandom`, safetensors headers) passing with 0 warnings and 0 sanitizer errors under `-Wall -Wextra -Werror -fsanitize=address,undefined`.
- **Full Python package test suite** (`python3 -m unittest discover -s tests -v`).
- See [`PAPER_AND_BENCHMARKS.md`](PAPER_AND_BENCHMARKS.md) for the full technical paper and roofline proofs.

---

## Author & Attribution

**Aarav Shah** — [Qedent Research](https://github.com/qedentresearch)  
Personal profile: [@aarav-shah2010](https://github.com/aarav-shah2010) · [aarav-shah2010.github.io](https://aarav-shah2010.github.io/)
