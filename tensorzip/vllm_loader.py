"""Drop-in HuggingFace / vLLM sharded .safetensors.tz checkpoint loader & compressor."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterator

from . import compress_file, load_file


def compress_checkpoint_dir(
    src_dir: str | os.PathLike,
    dst_dir: str | os.PathLike,
    threads: int | None = None,
) -> dict:
    """Compress all .safetensors shards in a HuggingFace checkpoint folder into .safetensors.tz."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    total_in = 0
    total_out = 0
    shards = 0

    for item in sorted(src.iterdir()):
        if item.is_dir():
            continue
        if item.name.endswith(".safetensors"):
            stats = compress_file(item, dst / (item.name + ".tz"), threads=threads)
            total_in += stats["input_bytes"]
            total_out += stats["output_bytes"]
            shards += 1
        else:
            shutil.copy2(item, dst / item.name)

    ratio = total_in / max(1, total_out)
    return {
        "shards": shards,
        "input_bytes": total_in,
        "output_bytes": total_out,
        "ratio": ratio,
        "saved_pct": (1.0 - 1.0 / ratio) * 100.0,
    }


def iter_sharded_weights(
    model_dir: str | os.PathLike,
    device: str = "cpu",
    threads: int | None = None,
    use_gpu_kernel: bool = True,
) -> Iterator[tuple[str, object]]:
    """
    Yield (tensor_name, tensor) across all .safetensors.tz shards in a model directory.
    Compatible with vLLM's `model.load_weights(weights)` iterator contract.
    """
    root = Path(model_dir)
    tz_shards = sorted(root.glob("*.safetensors.tz"))
    if not tz_shards:
        raise FileNotFoundError(f"No .safetensors.tz shards found in {root}")
    for shard in tz_shards:
        tensors = load_file(shard, device=device, threads=threads, use_gpu_kernel=use_gpu_kernel)
        for name, tensor in tensors.items():
            yield name, tensor
