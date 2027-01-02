// ============================================================================
// TensorZip v3.0 — Warp-Parallel CUDA 32-Way rANS GPU Decompressor
// ============================================================================
// Architecture:
//   - 1 CUDA warp (32 threads) = 1 TensorZip 256 KB block (32 rANS lanes!)
//   - 8 KB shared-memory LUT per block (PROB_SCALE = 2048 x uint32_t)
//   - Branchless warp-synchronous refill via __ballot_sync + __popc
//     (exact GPU hardware counterpart to AVX-512VBMI2 vpexpandw!)
//   - Supports ALL 5 TensorZip block modes:
//       0: MODE_RAW
//       1: MODE_ZERO
//       2: MODE_ROL1_HI_RANS   (BF16 / FP16 fast path — fused ROR1 + coalesced store)
//       3: MODE_ROL1_DUAL_RANS (structured BF16 / FP16)
//       4: MODE_BYTE_RANS      (FP8 E4M3/E5M2 & INT8)
//   - 100.000% bit-exact with tensorzip.hpp CPU AVX-512 / AVX2 / NEON / Scalar.
// ============================================================================

#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

namespace {

static constexpr uint32_t TZ_PROB_BITS  = 11;
static constexpr uint32_t TZ_PROB_SCALE = 1u << TZ_PROB_BITS; // 2048
static constexpr uint32_t TZ_PROB_MASK  = TZ_PROB_SCALE - 1u; // 2047
static constexpr uint32_t TZ_RANS_L     = 1u << 16;           // 65536

static constexpr uint8_t TZ_MODE_RAW            = 0;
static constexpr uint8_t TZ_MODE_ZERO           = 1;
static constexpr uint8_t TZ_MODE_ROL1_HI_RANS   = 2;
static constexpr uint8_t TZ_MODE_ROL1_DUAL_RANS = 3;
static constexpr uint8_t TZ_MODE_BYTE_RANS      = 4;

__device__ __forceinline__ uint16_t dev_load_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t dev_load_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint64_t dev_load_u64(const uint8_t* p) {
    return static_cast<uint64_t>(dev_load_u32(p)) |
           (static_cast<uint64_t>(dev_load_u32(p + 4)) << 32);
}

// Parse compact frequency table and populate 8 KB shared-memory LUT[2048]
// Returns pointer immediately after freq table (start of 32 initial states), or nullptr on error.
__device__ const uint8_t* warp_build_lut(const uint8_t* p, const uint8_t* end,
                                         uint32_t* s_lut, uint32_t lane) {
    __shared__ uint32_t s_ok;
    __shared__ const uint8_t* s_next;
    if (lane == 0) {
        s_ok = 0;
        s_next = nullptr;
        if (end - p >= 2) {
            uint16_t nz = dev_load_u16(p);
            p += 2;
            if (nz > 0 && nz <= 256 && (end - p) >= static_cast<ptrdiff_t>(nz) * 3) {
                uint32_t slot = 0;
                bool good = true;
                for (uint16_t k = 0; k < nz; ++k) {
                    uint32_t sym  = p[0];
                    uint32_t freq = dev_load_u16(p + 1);
                    p += 3;
                    if (freq == 0 || slot + freq > TZ_PROB_SCALE) {
                        good = false;
                        break;
                    }
                    uint32_t base = sym | (freq << 8);
                    for (uint32_t j = 0; j < freq; ++j) {
                        s_lut[slot + j] = base | (j << 20);
                    }
                    slot += freq;
                }
                if (good && slot == TZ_PROB_SCALE) {
                    s_ok = 1;
                    s_next = p;
                }
            }
        }
    }
    __syncwarp();
    return s_ok ? s_next : nullptr;
}

__global__ void tz_decompress_blocks_kernel(
    const uint8_t* __restrict__ comp,
    size_t comp_size,
    uint8_t* __restrict__ dst,
    size_t dst_size,
    uint64_t hdr_pass,
    uint32_t blk_sz,
    uint32_t num_blocks,
    int* __restrict__ d_err
) {
    const uint32_t b = blockIdx.x;
    if (b >= num_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_mask_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);

    __shared__ uint32_t s_lut[TZ_PROB_SCALE];

    const size_t idx_off = 32 + static_cast<size_t>(hdr_pass) + static_cast<size_t>(b) * 16;
    const uint8_t* entry = comp + idx_off;
    const uint64_t boff  = dev_load_u64(entry);
    const uint32_t csz   = dev_load_u32(entry + 8);
    const uint32_t meta  = dev_load_u32(entry + 12);
    const uint32_t bsz   = meta & 0x0FFFFFFFu;
    const uint8_t  mode  = static_cast<uint8_t>(meta >> 28);

    const size_t dst_off = static_cast<size_t>(hdr_pass) + static_cast<size_t>(b) * static_cast<size_t>(blk_sz);
    if (boff + csz > comp_size || dst_off + bsz > dst_size) {
        if (lane == 0) atomicExch(d_err, 1);
        return;
    }

    const uint8_t* src = comp + boff;
    uint8_t* out = dst + dst_off;

    if (mode == TZ_MODE_RAW) {
        for (uint32_t i = lane; i < bsz; i += 32u) out[i] = src[i];
        return;
    }
    if (mode == TZ_MODE_ZERO) {
        for (uint32_t i = lane; i < bsz; i += 32u) out[i] = 0;
        return;
    }

    if (mode == TZ_MODE_BYTE_RANS) {
        const uint32_t n_b32 = (bsz / 32u) * 32u;
        const uint32_t b_tail = bsz - n_b32;
        if (csz < 4) { if (lane == 0) atomicExch(d_err, 2); return; }
        const uint32_t b_len = dev_load_u32(src);
        if (4u + b_len + b_tail != csz) { if (lane == 0) atomicExch(d_err, 3); return; }

        const uint8_t* p = src + 4;
        const uint8_t* end = p + b_len;
        p = warp_build_lut(p, end, s_lut, lane);
        if (!p || (end - p) < 132) { if (lane == 0) atomicExch(d_err, 4); return; }

        uint32_t st = dev_load_u32(p + lane * 4);
        uint32_t n_words = dev_load_u32(p + 128);
        const uint8_t* words_ptr = p + 132;
        if (static_cast<size_t>(end - words_ptr) < static_cast<size_t>(n_words) * 2u) {
            if (lane == 0) atomicExch(d_err, 5);
            return;
        }

        uint32_t w_idx = 0;
        for (uint32_t i = 0; i < n_b32; i += 32u) {
            uint32_t e = s_lut[st & TZ_PROB_MASK];
            uint8_t sym = static_cast<uint8_t>(e & 0xFFu);
            uint32_t freq = (e >> 8) & 0xFFFu;
            uint32_t rem  = e >> 20;
            st = freq * (st >> TZ_PROB_BITS) + rem;

            bool need = (st < TZ_RANS_L);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
            if (mask) {
                uint32_t rank = __popc(mask & lane_mask_lt);
                if (need) {
                    uint32_t idx = w_idx + rank;
                    uint16_t w = dev_load_u16(words_ptr + static_cast<size_t>(idx) * 2u);
                    st = (st << 16) | static_cast<uint32_t>(w);
                }
                w_idx += __popc(mask);
            }
            out[i + lane] = sym;
        }
        if (b_tail > 0 && lane < b_tail) {
            out[n_b32 + lane] = src[4u + b_len + lane];
        }
        return;
    }

    const uint32_t n_elems = (bsz / 64u) * 32u;
    const uint32_t tail_bytes = bsz - n_elems * 2u;

    if (mode == TZ_MODE_ROL1_HI_RANS) {
        if (csz < 4) { if (lane == 0) atomicExch(d_err, 6); return; }
        const uint32_t hi_len = dev_load_u32(src);
        if (4u + hi_len + n_elems + tail_bytes != csz) {
            if (lane == 0) atomicExch(d_err, 7);
            return;
        }
        const uint8_t* p = src + 4;
        const uint8_t* end = p + hi_len;
        const uint8_t* lo_raw = end;

        p = warp_build_lut(p, end, s_lut, lane);
        if (!p || (end - p) < 132) { if (lane == 0) atomicExch(d_err, 8); return; }

        uint32_t st = dev_load_u32(p + lane * 4);
        uint32_t n_words = dev_load_u32(p + 128);
        const uint8_t* words_ptr = p + 132;
        if (static_cast<size_t>(end - words_ptr) < static_cast<size_t>(n_words) * 2u) {
            if (lane == 0) atomicExch(d_err, 9);
            return;
        }

        uint32_t w_idx = 0;
        for (uint32_t i = 0; i < n_elems; i += 32u) {
            uint32_t e = s_lut[st & TZ_PROB_MASK];
            uint32_t hi = e & 0xFFu;
            uint32_t freq = (e >> 8) & 0xFFFu;
            uint32_t rem  = e >> 20;
            st = freq * (st >> TZ_PROB_BITS) + rem;

            bool need = (st < TZ_RANS_L);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
            if (mask) {
                uint32_t rank = __popc(mask & lane_mask_lt);
                if (need) {
                    uint32_t idx = w_idx + rank;
                    uint16_t w = dev_load_u16(words_ptr + static_cast<size_t>(idx) * 2u);
                    st = (st << 16) | static_cast<uint32_t>(w);
                }
                w_idx += __popc(mask);
            }

            uint32_t lo = static_cast<uint32_t>(lo_raw[i + lane]);
            uint16_t r = static_cast<uint16_t>(lo | (hi << 8));
            uint16_t orig_u16 = static_cast<uint16_t>((r >> 1) | (r << 15));
            size_t pos = static_cast<size_t>(i + lane) * 2u;
            out[pos]     = static_cast<uint8_t>(orig_u16 & 0xFFu);
            out[pos + 1] = static_cast<uint8_t>(orig_u16 >> 8);
        }
        if (tail_bytes > 0) {
            const uint8_t* tail_src = lo_raw + n_elems;
            for (uint32_t t = lane; t < tail_bytes; t += 32u) {
                out[n_elems * 2u + t] = tail_src[t];
            }
        }
        return;
    }

    if (mode == TZ_MODE_ROL1_DUAL_RANS) {
        if (csz < 8) { if (lane == 0) atomicExch(d_err, 10); return; }
        const uint32_t hi_len = dev_load_u32(src);
        const uint32_t lo_len = dev_load_u32(src + 4);
        if (8u + hi_len + lo_len + tail_bytes != csz) {
            if (lane == 0) atomicExch(d_err, 11);
            return;
        }
        // Pass 1: decode hi bytes directly into odd slots out[2*k + 1]
        {
            const uint8_t* p = src + 8;
            const uint8_t* end = p + hi_len;
            p = warp_build_lut(p, end, s_lut, lane);
            if (!p || (end - p) < 132) { if (lane == 0) atomicExch(d_err, 12); return; }
            uint32_t st = dev_load_u32(p + lane * 4);
            const uint8_t* words_ptr = p + 132;
            uint32_t w_idx = 0;
            for (uint32_t i = 0; i < n_elems; i += 32u) {
                uint32_t e = s_lut[st & TZ_PROB_MASK];
                uint8_t hi = static_cast<uint8_t>(e & 0xFFu);
                st = ((e >> 8) & 0xFFFu) * (st >> TZ_PROB_BITS) + (e >> 20);
                bool need = (st < TZ_RANS_L);
                uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
                if (mask) {
                    uint32_t rank = __popc(mask & lane_mask_lt);
                    if (need) {
                        uint16_t w = dev_load_u16(words_ptr + static_cast<size_t>(w_idx + rank) * 2u);
                        st = (st << 16) | static_cast<uint32_t>(w);
                    }
                    w_idx += __popc(mask);
                }
                out[static_cast<size_t>(i + lane) * 2u + 1u] = hi;
            }
        }
        // Pass 2: decode lo bytes, fuse with stored hi byte, ROR1, store final u16
        {
            const uint8_t* p = src + 8u + hi_len;
            const uint8_t* end = p + lo_len;
            p = warp_build_lut(p, end, s_lut, lane);
            if (!p || (end - p) < 132) { if (lane == 0) atomicExch(d_err, 13); return; }
            uint32_t st = dev_load_u32(p + lane * 4);
            const uint8_t* words_ptr = p + 132;
            uint32_t w_idx = 0;
            for (uint32_t i = 0; i < n_elems; i += 32u) {
                uint32_t e = s_lut[st & TZ_PROB_MASK];
                uint32_t lo = e & 0xFFu;
                st = ((e >> 8) & 0xFFFu) * (st >> TZ_PROB_BITS) + (e >> 20);
                bool need = (st < TZ_RANS_L);
                uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
                if (mask) {
                    uint32_t rank = __popc(mask & lane_mask_lt);
                    if (need) {
                        uint16_t w = dev_load_u16(words_ptr + static_cast<size_t>(w_idx + rank) * 2u);
                        st = (st << 16) | static_cast<uint32_t>(w);
                    }
                    w_idx += __popc(mask);
                }
                size_t pos = static_cast<size_t>(i + lane) * 2u;
                uint32_t hi = static_cast<uint32_t>(out[pos + 1u]);
                uint16_t r = static_cast<uint16_t>(lo | (hi << 8));
                uint16_t orig_u16 = static_cast<uint16_t>((r >> 1) | (r << 15));
                out[pos]     = static_cast<uint8_t>(orig_u16 & 0xFFu);
                out[pos + 1] = static_cast<uint8_t>(orig_u16 >> 8);
            }
        }
        if (tail_bytes > 0) {
            const uint8_t* tail_src = src + 8u + hi_len + lo_len;
            for (uint32_t t = lane; t < tail_bytes; t += 32u) {
                out[n_elems * 2u + t] = tail_src[t];
            }
        }
        return;
    }

    if (lane == 0) atomicExch(d_err, 99);
}

} // namespace

void tz_decompress_cuda(
    torch::Tensor comp_gpu,
    torch::Tensor out_gpu,
    int64_t hdr_pass,
    int64_t blk_sz,
    int64_t num_blocks
) {
    TORCH_CHECK(comp_gpu.is_cuda() && comp_gpu.dtype() == torch::kUInt8 && comp_gpu.is_contiguous(),
                "comp_gpu must be a contiguous CUDA uint8 tensor");
    TORCH_CHECK(out_gpu.is_cuda() && out_gpu.dtype() == torch::kUInt8 && out_gpu.is_contiguous(),
                "out_gpu must be a contiguous CUDA uint8 tensor");

    auto err = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(comp_gpu.device()));
    const uint8_t* comp_ptr = comp_gpu.data_ptr<uint8_t>();
    uint8_t* out_ptr = out_gpu.data_ptr<uint8_t>();

    if (hdr_pass > 0) {
        cudaMemcpyAsync(out_ptr, comp_ptr + 32, static_cast<size_t>(hdr_pass), cudaMemcpyDeviceToDevice);
    }

    if (num_blocks > 0) {
        tz_decompress_blocks_kernel<<<static_cast<uint32_t>(num_blocks), 32>>>(
            comp_ptr,
            static_cast<size_t>(comp_gpu.numel()),
            out_ptr,
            static_cast<size_t>(out_gpu.numel()),
            static_cast<uint64_t>(hdr_pass),
            static_cast<uint32_t>(blk_sz),
            static_cast<uint32_t>(num_blocks),
            err.data_ptr<int>()
        );
    }
    cudaError_t cerr = cudaGetLastError();
    TORCH_CHECK(cerr == cudaSuccess, "TensorZip CUDA kernel launch failed: ", cudaGetErrorString(cerr));
    int host_err = err.item<int>();
    TORCH_CHECK(host_err == 0, "TensorZip CUDA decompression error code: ", host_err);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decompress_cuda", &tz_decompress_cuda, "TensorZip v3.0 warp-parallel CUDA 32-way rANS decompressor");
}
