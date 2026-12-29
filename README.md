# TensorZip

Zero-dependency C++20 single-header lossless compression engine (`tensorzip.hpp`) engineered for IEEE-754 **BF16** and **FP16** `.safetensors` neural-network checkpoints, with 4-tier compile-time SIMD dispatch (**AVX-512BW/VBMI2**, **AVX2**, **ARM64 NEON**, and **Scalar**) producing bit-identical `.tz` archives across tiers and a zero-copy PyTorch `torch.frombuffer` loader.

## Headline Benchmarks (Real HuggingFace `.safetensors`, 256 KB Blocks)
Measured directly on Intel Xeon Platinum 8481C (`CLOCK_MONOTONIC`, live `libzstd.so.1` 1.5.4 & `liblz4.so.1` 1.9.4; live single-core `std::memcpy` DRAM roof in VM container = `0.913 GB/s`):

### SmolLM2-135M (269.06 MB, BF16)
| Codec | Ratio | Compress (1C) | Decompress (1C Warm) | % of `memcpy` Roof | Decompress (2C Warm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TensorZip v2 (AVX-512)** | **1.5042×** | **114.9 MB/s** | **0.463 GB/s** | **50.7%** | **0.746 GB/s** |
| `ROL1 + zstd -1` (hi-only) | 1.4502× | 47.5 MB/s | 0.204 GB/s | 22.4% | 0.299 GB/s |
| `ZipNN-eq` (ROL1 + 4w-Huff) | 1.4973× | 46.9 MB/s | 0.106 GB/s | 11.6% | 0.191 GB/s |
| **TensorZip v2 (AVX2)** | **1.5042×** | 56.4 MB/s | 0.159–0.172 GB/s | — | 0.296–0.316 GB/s |
| `zstd -3` / `zstd -19` | 1.2784× | 52.9 / 0.3 MB/s | 0.118 / 0.113 GB/s | — | 0.205 / 0.233 GB/s |

### Microsoft Phi-2 Shard 2 (563.83 MB, FP16)
| Codec | Ratio | Compress (1C) | Decompress (1C Warm) | Decompress (2C Warm) |
| :--- | :---: | :---: | :---: | :---: |
| **TensorZip v2 (AVX-512)** | **1.1811×** | **80.2–115.4 MB/s** | **0.308–0.372 GB/s** | **0.726–0.736 GB/s** |
| `ROL1 + zstd -3` (hi-only) | 1.1834× | 93.4 MB/s | 0.209 GB/s | 0.386 GB/s |
| `ZipNN-eq` (ROL1 + 4w-Huff) | 1.1782× | 39.1 MB/s | 0.066 GB/s | 0.125 GB/s |
| `zstd -3` / `zstd -19` | 1.0906× / 1.0870× | 53.6 / 0.7 MB/s | 0.108 / 0.092 GB/s | 0.299 / 0.165 GB/s |

*(Note: `ZipNN-eq` is a faithful 256 KB block reimplementation of byte-grouping + 4-way canonical Huffman on exponents with raw mantissas, labeled explicitly as `ZipNN-eq` rather than the external `zipnn` Python package.)*

## Architecture & Verification
- **Unified `ROL1` + 32-way AVX-512VBMI2 rANS:** Rotating every 16-bit lane left by 1 bit isolates the pure 8-bit BF16 exponent (`H = 2.66` bits) and `[exp5 | mant_top3]` on FP16 (`H = 5.585 < H(exp5) + 3`), fused with branchless `vpexpandw` refill and raw mantissa streaming.
- **100% Bit-Exact SHA-256:** Verified exact disk-to-disk SHA-256 round-trip across 832.89 MB of real HuggingFace `.safetensors`, cross-tier (`AVX-512 → AVX2`) bitstream identity, zero-copy `torch.frombuffer` loading of all 272 BF16 tensors, and 23/23 adversarial torture tests (`0` warnings/UB under `-Wall -Wextra -Werror -fsanitize=address,undefined` on AVX-512, AVX2, ARM64 NEON, and Scalar).

## Quick Start
```bash
g++ -O3 -std=c++20 -Wall -Wextra -Werror test_torture.cpp -o test_torture && ./test_torture
g++ -O3 -std=c++20 -Wall -Wextra -Werror tz_cli.cpp -o tz_cli
```

---
**Witness Research** · https://witnessresearch.vercel.app · Founded by Aarav Shah
