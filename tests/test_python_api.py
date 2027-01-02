"""End-to-end Python package tests for TensorZip v3.0 (BF16, FP16, FP8 E4M3/E5M2, safetensors, CLI)."""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import unittest
from pathlib import Path

import tensorzip as tz


class TestTensorZipV3(unittest.TestCase):
    def test_raw_bytes_roundtrip(self):
        # Structured BF16-like stream
        buf = bytearray()
        for i in range(100_000):
            # High byte mostly 0x3C/0xBC (exponent ~121), low byte pseudorandom
            hi = 0x3C if (i % 3) else 0xBC
            lo = (i * 73 + 19) & 0xFF
            buf.append(lo)
            buf.append(hi)
        raw = bytes(buf)
        comp = tz.compress_bytes(raw, threads=2)
        self.assertLess(len(comp), len(raw))
        dec = tz.decompress_bytes(comp, threads=2)
        self.assertEqual(bytes(dec), raw)

    def test_fp8_byte_rans_mode(self):
        # Realistic independent FP8 E4M3 weight distribution (concentrated in ~22 exponent/mantissa bins)
        import random
        rng = random.Random(42)
        rng_vals = [0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37,
                    0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
                    0x28, 0x29, 0xA8, 0xA9, 0x00, 0x80]
        raw = bytes(rng.choices(rng_vals, k=300_000))
        with tempfile.TemporaryDirectory() as td:
            p_in = Path(td) / "fp8.bin"
            p_tz = Path(td) / "fp8.bin.tz"
            p_in.write_bytes(raw)
            stats = tz.compress_file(p_in, p_tz, threads=2)
            info = tz.inspect(p_tz)
            self.assertGreater(stats["ratio"], 1.5)
            self.assertIn("BYTE_RANS (FP8/INT8)", info["block_modes"])
            dec = tz.decompress_bytes(p_tz.read_bytes(), threads=2)
            self.assertEqual(bytes(dec), raw)

    def test_pytorch_save_and_load_file_multidtype(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")

        torch.manual_seed(123)
        tensors = {
            "layer0.bf16": (torch.randn(512, 512) * 0.02).to(torch.bfloat16),
            "layer0.fp16": (torch.randn(512, 512) * 0.02).to(torch.float16),
            "layer0.fp32": torch.randn(64, 64, dtype=torch.float32),
        }
        if hasattr(torch, "float8_e4m3fn"):
            tensors["layer0.fp8_e4m3"] = (torch.randn(512, 512) * 0.02).to(torch.float8_e4m3fn)
        if hasattr(torch, "float8_e5m2"):
            tensors["layer0.fp8_e5m2"] = (torch.randn(512, 512) * 0.02).to(torch.float8_e5m2)

        with tempfile.TemporaryDirectory() as td:
            out_tz = Path(td) / "model.safetensors.tz"
            stats = tz.save_file(tensors, out_tz, metadata={"format": "pt"}, threads=2)
            self.assertGreater(stats["ratio"], 1.25)

            loaded = tz.load_file(out_tz, device="cpu", threads=2)
            self.assertEqual(set(loaded.keys()), set(tensors.keys()))
            for k, orig_t in tensors.items():
                got_t = loaded[k]
                self.assertEqual(got_t.dtype, orig_t.dtype)
                self.assertEqual(got_t.shape, orig_t.shape)
                self.assertTrue(
                    torch.equal(got_t.view(torch.uint8), orig_t.view(torch.uint8)),
                    f"Bit-exact mismatch on {k}",
                )


if __name__ == "__main__":
    unittest.main()
