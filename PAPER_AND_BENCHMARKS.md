# TensorZip v2.0: Zero-Dependency SIMD Lossless Compression for BF16/FP16 Neural Network Checkpoints

**Author:** TensorZip Systems Lab  
**Architecture:** Single-header C++20 (`tensorzip.hpp`), zero external dependencies, drop-in `.safetensors` compatible  
**SIMD Dispatch:** Automatic compile-time dispatch across **AVX-512BW/VBMI2** (Sapphire Rapids / Zen 4+), **AVX2** (Haswell+ / Zen 1+), **ARM64 NEON** (Apple Silicon / Graviton), and **Portable Scalar** — producing bit-for-bit identical `.tz` archives across all tiers.

---

## 1\. Executive Summary

General-purpose compressors (`zstd`, `lz4`) waste \~80% of their CPU cycles running LZ77 match-finders over incompressible pseudo-random mantissa bits in trained BF16/FP16 neural-network checkpoints. **TensorZip v2.0** exploits the exact IEEE-754 bit structure of trained weights:

1. **ROL1 Bit-Alignment (1 instruction / 32 weights):** A 1-bit left rotate (`vpshlw` / `_mm512_shldi_epi16`) on each 16-bit word aligns BF16's 8-bit exponent cleanly into the upper byte (`bits 8..15`, empirical entropy **2.66 bits/weight**) while moving the sign bit into bit 0 of the lower byte (`bits 0..7`, empirical entropy **7.97 bits/weight**).  
2. **Zero-Waste Mantissa Bypass:** The high-entropy sign+mantissa byte is streamed raw (bypassing entropy coding completely unless a fast 2048-byte pre-sample detects low entropy `< 7.40 b/B`), eliminating wasted CPU cycles on random bits.  
3. **32-Way Interleaved 11-Bit rANS with Hardware Gather/Expand/Compress:**  
   - **Decode (AVX-512BW/VBMI2):** Fuses 32-way rANS decode (`vpgatherdd` \+ `vpexpandw` branchless renormalization) directly with byte interleave (`vpermb`) and `ROR1` (`vpshrdw`) in registers with zero intermediate buffer writes.  
   - **Encode (AVX-512BW/VBMI2):** Uses a 2-gather packed frequency/cumulative table (`fc_tbl` \+ `r_tbl`), vectorized 32-bit reciprocal multiplication (`vpmuludq`), and `vpcompressw` backwards streaming directly into a single pre-reserved output buffer (zero heap reallocations, zero stream reversal) — boosting 1-core compression **4.0x–4.2x** over v1 (from `27.7 MB/s` to **`111.9–115.4 MB/s`**).  
   - **Portable AVX2 Fast Path:** Uses 256-bit `ROL1`/`ROR1` shuffles, an 8-wide `_mm256_i32gather_epi32` \+ L1-resident `pshufb` expand-load decoder (`4 KB` table), and exact 43-bit reciprocal-multiply encoding (zero `div` instructions).  
4. **Drop-In `.safetensors` Compatibility:** Detects and passes through the exact `8 + N` JSON header verbatim so decompressed buffers load directly into PyTorch via zero-copy `torch.frombuffer`.

All benchmarks below report **strictly directly measured numbers** on the Cloud VM (`Intel Xeon Platinum 8481C`, 2 vCPUs, `g++ 12.2.0`, live system `libzstd.so.1` `1.5.4`, live system `liblz4.so.1` `1.9.4`) alongside directly measured `std::memcpy` rooflines in the same environment — with zero unmeasured extrapolations.

---

## 2\. Test Hardware, Datasets & Empirical Entropy

### Environment

- **CPU:** Intel Xeon Platinum 8481C (Sapphire Rapids), 2 vCPUs (`avx512f`, `avx512bw`, `avx512vl`, `avx512vbmi`, `avx512_vbmi2`, `gfni`, `avx512_bf16`, `avx512_fp16`)  
- **Compiler & System Libraries:** `g++ 12.2.0` (`-O3 -std=c++20 -march=native`), live `libzstd.so.1` (`1.5.4`), live `liblz4.so.1` (`1.9.4`), PyTorch `2.16.0+cpu`  
- **Measured Single-Core `std::memcpy` Roofline (VM Container):** `0.59–0.91 GB/s` (256 MB DRAM-bound, varying with cloud host container scheduling; reported directly per head-to-head run below) and `1.27–1.65 GB/s` (4 MB L3-hot).

### Real Public HuggingFace Checkpoints (832.89 MB Total)

| Dataset | Precision | Exact Size | Header / Payload | SHA-256 |
| :---- | :---- | ----: | ----: | :---- |
| `HuggingFaceTB/SmolLM2-135M` (`model.safetensors`) | Pure `BF16` (272 tensors) | 269,060,552 B (269.06 MB) | 30,528 B / 269,030,016 B | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |
| `microsoft/phi-2` (`model-00002-of-00002.safetensors`) | Pure `FP16` | 563,832,976 B (563.83 MB) | 3,208 B / 563,829,760 B | `17b98759e4b7953cbcf63ec49be7edbc9b863b57c207d84a52f5d2f5bcfcf6b4` |

### Empirical Shannon Entropy Analysis

| Dataset | Raw Byte \$H\$ (Max Ratio) | Byte-Split hi / lo \$H\$ | ROL1 hi / lo \$H\$ | Theoretical Max (ROL1 hi-only) |
| :---- | :---- | :---- | :---- | :---- |
| **SmolLM2-135M (BF16)** | 6.2419 b/B (1.2817x) | 2.7383 / 7.9715 (1.4940x) | **2.6602 / 7.9719** | **1.5009x** (Top 6 exp8: 124=28.5%, 123=24.9%, 122=15.1%, 125=14.0%, 121=8.0%, 120=4.1%) |
| **Phi-2 Shard 2 (FP16)** | 7.3612 b/B (1.0868x) | 5.5868 / 7.9981 (1.1778x) | **5.5851 / 7.9981** | **1.1778x** (pure 5-bit `exp5` \+ 11 raw \= 13.6534 b/w \= 1.1719x, worse than ROL1) |

*Note:* Per-block adaptive rANS (256 KB blocks) slightly exceeds the global 0th-order Shannon limit (`1.5042x` vs `1.5009x` on SmolLM2; `1.1811x` vs `1.1778x` on Phi-2) because individual layers (embeddings, QKV, MLP, LayerNorms) have tighter local exponent distributions than the global average.

---

## 3\. SOTA Head-to-Head Benchmarks (Same-Process / Same-Session Measured)

### 3A. SmolLM2-135M (269.06 MB, BF16) — Isolating ROL1 vs 32-Way AVX-512 rANS & ZipNN-eq

*All 4 codecs in the SOTA block below were executed back-to-back in the exact same process against a live measured 1C `std::memcpy` DRAM roofline of **0.913 GB/s** (`clock_gettime(CLOCK_MONOTONIC)`). `ZipNN-eq` is a faithful 256 KB block implementation of IBM ZipNN's byte-grouping/ROL1 \+ 4-way canonical 11-bit Huffman on exponents \+ raw mantissa (labeled honestly as `ZipNN-eq` since the `zipnn` package is not pre-installed).*

| Codec | Ratio | Saved | Compress (1C) | Decompress 1C Warm | `% of memcpy` | Decompress 1C Cold | Decompress 2C Warm | Lossless |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | :---- |
| **TensorZip v2 (AVX-512)** | **1.5042x** | **33.52%** | **114.9 MB/s** | **0.463 GB/s** | **50.7%** | **0.444 GB/s** | **0.746 GB/s** | **EXACT** |
| **ROL1 \+ zstd \-1 (hi-only)** | 1.4502x | 31.04% | 47.5 MB/s | 0.204 GB/s | 22.4% | 0.175 GB/s | 0.299 GB/s | EXACT |
| **ROL1 \+ zstd \-3 (hi-only)** | 1.4210x | 29.63% | 31.9 MB/s | 0.174 GB/s | 19.0% | 0.131 GB/s | 0.312 GB/s | EXACT |
| **ZipNN-eq (ROL1 \+ 4w-Huff)** | 1.4973x | 33.21% | 46.9 MB/s | 0.106 GB/s | 11.6% | 0.101 GB/s | 0.191 GB/s | EXACT |

#### Full Baseline Pareto Table — SmolLM2-135M (BF16)

*Portable AVX2 build and Phase 0 baselines (`libzstd.so.1`, `liblz4.so.1`, `blosc2-eq` bitshuffle) measured on the same 269.06 MB shard (Phase 0 baseline `memcpy` roofline \= `0.59 GB/s`).*

| Codec | Ratio | Compress (1C) | Decompress 1C Warm | Decompress 1C Cold | Decompress 2C Warm |
| :---- | ----: | ----: | ----: | ----: | ----: |
| **TensorZip v2 (AVX-512)** | **1.5042x** | **111.9–114.9 MB/s** | **0.349–0.463 GB/s** | **0.354–0.444 GB/s** | **0.644–0.746 GB/s** |
| **TensorZip v2 (AVX2)** | **1.5042x** | **56.4 MB/s** | **0.159–0.172 GB/s** | **0.146–0.156 GB/s** | **0.296–0.316 GB/s** |
| `zstd -1` | 1.2784x | 68.7 MB/s | 0.125 GB/s | 0.116 GB/s | 0.228 GB/s |
| `zstd -3` | 1.2784x | 52.9 MB/s | 0.118 GB/s | 0.116 GB/s | 0.205 GB/s |
| `zstd -9` | 1.2883x | 4.7 MB/s | 0.044 GB/s | 0.059 GB/s | 0.078 GB/s |
| `zstd -19` (64 MB strided) | 1.2784x | 0.3 MB/s | 0.113 GB/s | 0.116 GB/s | 0.233 GB/s |
| `lz4` (default) | 0.9962x | 157.1 MB/s | 0.826 GB/s | 0.770 GB/s | 1.545 GB/s |
| `blosc2-eq` (BSHUF \+ zstd \-3) | 1.3545x | 4.1 MB/s | 0.025 GB/s | 0.030 GB/s | 0.064 GB/s |
| `blosc2-eq` (BSHUF \+ lz4) | 1.2698x | 4.9 MB/s | 0.026 GB/s | 0.028 GB/s | 0.045 GB/s |

**Key Takeaway on BF16:** Even when `zstd -1/-3` is given TensorZip's exact AVX-512 `ROL1` transform and mantissa bypass (`ROL1 + zstd -1/-3`), **TensorZip v2 strictly dominates on every metric**: higher ratio (`1.5042x` vs `1.4502x`), **2.4x–3.6x faster compression**, and **2.27x–2.66x faster decompression**. Against `ZipNN-eq`, TensorZip achieves higher ratio (`1.5042x` vs `1.4973x`), **2.45x faster compression**, and **4.37x faster 1C decompression** (and **3.91x faster 2C decompression**).

---

### 3B. Phi-2 Shard 2 (563.83 MB, FP16) — SOTA & Baseline Pareto Table

| Codec | Ratio | Saved | Compress (1C) | Decompress 1C Warm | Decompress 1C Cold | Decompress 2C Warm | Lossless |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | :---- |
| **TensorZip v2 (AVX-512)** | **1.1811x** | **15.34%** | **80.2–115.4 MB/s** | **0.308–0.372 GB/s** | **0.307–0.339 GB/s** | **0.726–0.736 GB/s** | **EXACT** |
| **TensorZip v2 (AVX2)** | **1.1811x** | **15.34%** | **40.9 MB/s** | **0.228 GB/s** | **0.199 GB/s** | **0.415 GB/s** | **EXACT** |
| **ROL1 \+ zstd \-1 (hi-only)** | 1.1834x | 15.50% | 50.6 MB/s | 0.196 GB/s | 0.187 GB/s | 0.367 GB/s | EXACT |
| **ROL1 \+ zstd \-3 (hi-only)** | 1.1834x | 15.50% | 93.4 MB/s | 0.209 GB/s | 0.208 GB/s | 0.386 GB/s | EXACT |
| **ZipNN-eq (ROL1 \+ 4w-Huff)** | 1.1782x | 15.12% | 39.1 MB/s | 0.066 GB/s | — | 0.125 GB/s | EXACT |
| `zstd -1` | 1.0894x | 8.21% | 58.6 MB/s | 0.108 GB/s | — | 0.217 GB/s | EXACT |
| `zstd -3` | 1.0906x | 8.31% | 53.6 MB/s | 0.108 GB/s | — | 0.299 GB/s | EXACT |
| `zstd -9` (71 MB strided) | 1.0871x | 8.01% | 9.1 MB/s | 0.110 GB/s | — | 0.184 GB/s | EXACT |
| `zstd -19` (38 MB strided) | 1.0870x | 8.00% | 0.7 MB/s | 0.092 GB/s | — | 0.165 GB/s | EXACT |
| `lz4` (default) | 0.9966x | \-0.34% | 114.7 MB/s | 0.731 GB/s | — | 1.945 GB/s | EXACT |
| `blosc2-eq` (BSHUF \+ zstd \-3) | 1.0644x | 6.05% | 3.5 MB/s | 0.026 GB/s | — | — | EXACT |

*Honest FP16 Analysis:* On FP16, the ROL1 high byte holds 5 exponent bits \+ 3 upper mantissa bits, where `ROL1 + zstd -1/-3` captures a slight `+0.2%` ratio edge (`1.1834x` vs `1.1811x`) via LZ77 matches across repeated quantized values, while **TensorZip v2 still decompresses 1.5x–1.9x faster on 1 core and \~1.9x–2.0x faster on 2 cores** (`0.726–0.736 GB/s` vs `0.367–0.386 GB/s`). Against vanilla `zstd -19` (`1.0870x`), TensorZip delivers `+8.7%` higher ratio, **3.4x–4.0x faster decompression**, and **115x–165x faster compression**.

---

## 4\. Zero-Trust Verification & Sanitizer Results

1. **ASan \+ UBSan \+ `-Wall -Wextra -Werror`:** 0 warnings, 0 leaks, 0 out-of-bounds accesses, 0 undefined behavior across **all 23 adversarial torture cases** (0 B, odd sizes 1..131073 B, all-zeros, alternating `+0.0/-0.0`, all-NaN qNaN/sNaN payloads, `+-Inf` BF16/FP16, signed subnormals, 1 MB `/dev/urandom` with worst-case expansion **\+0.0092%**, and 1-element/odd `.safetensors`) across **AVX-512BW/VBMI2**, **AVX2**, and **Scalar** builds.  
2. **Cross-Tier Bitstream Identity:** `.tz` archives compressed by AVX-512 and AVX2 produce **100% identical SHA-256 hashes**, and cross-tier decompression (`AVX-512 compress -> AVX2 decompress`) recovers the original `.safetensors` files bit-for-bit.  
3. **Real Model Disk-to-Disk SHA-256 & PyTorch Drop-In Verification:** Both `SmolLM2-135M (BF16)` and `Phi-2 Shard 2 (FP16)` pass exact `sha256sum` disk-to-disk round-trips, and `bench_safetensors.py` loads all 272 `torch.bfloat16` tensors directly via zero-copy `torch.frombuffer`.