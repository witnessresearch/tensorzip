"""Native C++20/SIMD backend loader for TensorZip v3.0."""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

_LIB: ctypes.CDLL | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _shared_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform == "win32":
        return ".dll"
    return ".so"


def _find_or_build_lib() -> Path:
    root = _repo_root()
    ext = _shared_ext()
    candidates = [
        root / f"libtensorzip{ext}",
        Path.home() / ".cache" / "tensorzip" / f"libtensorzip_v3{ext}",
    ]
    src_hpp = root / "tensorzip.hpp"
    src_cpp = root / "tz_cli.cpp"
    src_mtime = max(
        src_hpp.stat().st_mtime if src_hpp.exists() else 0.0,
        src_cpp.stat().st_mtime if src_cpp.exists() else 0.0,
    )

    for c in candidates:
        if c.exists() and c.stat().st_mtime >= src_mtime:
            return c

    if not (src_hpp.exists() and src_cpp.exists()):
        raise RuntimeError(
            "TensorZip C++ sources (tensorzip.hpp, tz_cli.cpp) not found alongside package."
        )

    out_path = candidates[0] if os.access(root, os.W_OK) else candidates[1]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "c++"
    arch = platform.machine().lower()
    arch_flag = "-mcpu=native" if (sys.platform == "darwin" and "arm" in arch) else "-march=native"

    cmd = [
        cxx,
        "-O3",
        arch_flag,
        "-std=c++20",
        "-shared",
        "-fPIC",
        "-DTZ_BUILD_SHARED",
        "-pthread",
        str(src_cpp),
        "-o",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Retry without arch_flag in case of exotic cross-compile toolchain
        cmd.remove(arch_flag)
        proc2 = subprocess.run(cmd, capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(
                f"Failed to compile TensorZip native library:\n{proc.stderr}\n{proc2.stderr}"
            )
    return out_path


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = _find_or_build_lib()
    lib = ctypes.CDLL(str(lib_path))
    lib.tz_version.restype = ctypes.c_char_p
    lib.tz_simd_name.restype = ctypes.c_char_p
    lib.tz_decompressed_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.tz_decompressed_size.restype = ctypes.c_uint64
    lib.tz_compress_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.tz_compress_alloc.restype = ctypes.c_size_t
    lib.tz_free.argtypes = [ctypes.c_void_p]
    lib.tz_decompress_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.tz_decompress_into.restype = ctypes.c_int
    _LIB = lib
    return lib
