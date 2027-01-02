"""Command-line interface for TensorZip v3.0."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from . import __version__, compress_file, decompress_bytes, decompress_file, inspect, simd_backend


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tensorzip",
        description=f"TensorZip v{__version__} — Zero-loss BF16/FP16/FP8 checkpoint codec [{simd_backend()}]",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("compress", help="Compress a file (e.g. model.safetensors -> model.safetensors.tz)")
    p_c.add_argument("input")
    p_c.add_argument("output")
    p_c.add_argument("-t", "--threads", type=int, default=None)

    p_d = sub.add_parser("decompress", help="Decompress a .tz file back to bit-exact original bytes")
    p_d.add_argument("input")
    p_d.add_argument("output")
    p_d.add_argument("-t", "--threads", type=int, default=None)

    p_i = sub.add_parser("info", help="Inspect a .tz archive header and per-block mode distribution")
    p_i.add_argument("input")

    p_b = sub.add_parser("bench", help="Benchmark lossless round-trip + SHA-256 verification on a file")
    p_b.add_argument("input")
    p_b.add_argument("-t", "--threads", type=int, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "compress":
        t0 = time.perf_counter()
        st = compress_file(args.input, args.output, threads=args.threads)
        dt = time.perf_counter() - t0
        print(
            f"[TensorZip v{__version__} | {simd_backend()}] "
            f"{st['input_bytes']:,} B -> {st['output_bytes']:,} B "
            f"({st['ratio']:.4f}x, {st['saved_pct']:.2f}% saved) "
            f"in {dt:.3f}s ({st['input_bytes']/1e6/dt:.1f} MB/s)"
        )
        return 0

    if args.cmd == "decompress":
        t0 = time.perf_counter()
        n = decompress_file(args.input, args.output, threads=args.threads)
        dt = time.perf_counter() - t0
        print(
            f"[TensorZip v{__version__} | {simd_backend()}] "
            f"Decompressed {n:,} B in {dt:.3f}s ({n/1e9/dt:.3f} GB/s)"
        )
        return 0

    if args.cmd == "info":
        print(json.dumps(inspect(args.input), indent=2))
        return 0

    if args.cmd == "bench":
        raw = Path(args.input).read_bytes()
        sha_in = hashlib.sha256(raw).hexdigest()
        t0 = time.perf_counter()
        from . import compress_bytes

        comp = compress_bytes(raw, threads=args.threads)
        t_c = time.perf_counter() - t0
        t0 = time.perf_counter()
        restored = decompress_bytes(comp, threads=args.threads)
        t_d = time.perf_counter() - t0
        sha_out = hashlib.sha256(restored).hexdigest()
        assert sha_in == sha_out, f"SHA-256 mismatch: {sha_in} != {sha_out}"
        ratio = len(raw) / max(1, len(comp))
        print(f"TensorZip v{__version__} [{simd_backend()}] — {args.input}")
        print(f"  Ratio:      {ratio:.4f}x ({(1 - 1/ratio)*100:.2f}% saved)")
        print(f"  Compress:   {len(raw)/1e6/t_c:.1f} MB/s")
        print(f"  Decompress: {len(raw)/1e9/t_d:.3f} GB/s")
        print(f"  SHA-256:    {sha_out} (EXACT MATCH)")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
