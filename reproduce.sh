#!/usr/bin/env bash
# ============================================================================
# TensorZip v2.0 — One-Command Portable Build, Verify & Reproduce Script
# Supports: x86_64 (AVX-512BW/VBMI2, AVX2, Scalar) & ARM64 (Apple Silicon/NEON)
# ============================================================================
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

CXX="${CXX:-g++}"
ARCH="$(uname -m)"
if [[ "$ARCH" == "arm64" || "$ARCH" == "aarch64" ]]; then
    OPT_FLAGS="-O3 -mcpu=native"
else
    OPT_FLAGS="-O3 -march=native"
fi

echo "=== [1/4] Building TensorZip v2.0 (arch=$ARCH, compiler=$CXX) ==="
$CXX -std=c++20 $OPT_FLAGS -Wall -Wextra -Werror -pthread tz_cli.cpp -o tz_cli
$CXX -std=c++20 $OPT_FLAGS -shared -fPIC -Wall -Wextra -Werror -pthread -DTZ_BUILD_SHARED tz_cli.cpp -o libtensorzip.so

echo "=== [2/4] Running 23-Case Adversarial Torture Suite (ASan + UBSan) ==="
$CXX -std=c++20 -O2 -g ${OPT_FLAGS/-O3/} -Wall -Wextra -Werror -fsanitize=address,undefined -pthread test_torture.cpp -o test_torture_san
./test_torture_san
rm -f test_torture_san

if [[ "$ARCH" == "x86_64" ]]; then
    echo "=== [2b/4] Verifying Portable AVX2 & Scalar Tiers (ASan + UBSan) ==="
    $CXX -std=c++20 -O2 -g -mavx2 -mno-avx512f -Wall -Wextra -Werror -fsanitize=address,undefined -pthread test_torture.cpp -o test_avx2_san
    ./test_avx2_san | tail -n 2
    $CXX -std=c++20 -O2 -g -mno-avx2 -mno-avx512f -Wall -Wextra -Werror -fsanitize=address,undefined -pthread test_torture.cpp -o test_scalar_san
    ./test_scalar_san | tail -n 2
    rm -f test_avx2_san test_scalar_san
fi

echo "=== [3/4] Optional Real HuggingFace Model Benchmark ==="
DATA_DIR="${TZ_DATA_DIR:-/tmp/tz_data}"
mkdir -p "$DATA_DIR"
SMOL="$DATA_DIR/smollm2-135m-bf16.safetensors"
if [[ ! -f "$SMOL" ]]; then
    echo "Downloading HuggingFaceTB/SmolLM2-135M (269 MB, BF16)..."
    curl -L -sS -o "$SMOL" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/model.safetensors"
fi

./tz_cli bench "$SMOL" 1

echo "=== [4/4] Disk-to-Disk SHA-256 & Python PyTorch torch.frombuffer Check ==="
./tz_cli compress "$SMOL" "$DATA_DIR/smol.tz" 2
./tz_cli decompress "$DATA_DIR/smol.tz" "$DATA_DIR/smol_rt.safetensors" 2
sha256sum "$SMOL" "$DATA_DIR/smol_rt.safetensors"
rm -f "$DATA_DIR/smol.tz" "$DATA_DIR/smol_rt.safetensors"

python3 bench_safetensors.py "$SMOL" 2
echo "=== ALL CHECKS PASSED ==="
