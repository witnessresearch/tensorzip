// ============================================================================
// TensorZip v3.0 — Zero-Dependency C++20 Lossless BF16/FP16/FP8 Checkpoint Codec
// ============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && \
    defined(__AVX512VBMI__) && defined(__AVX512VBMI2__)
  #include <immintrin.h>
  #define TENSORZIP_AVX512 1
  #define TENSORZIP_AVX2   0
  #define TENSORZIP_NEON   0
  #define TENSORZIP_SIMD_NAME "AVX-512BW/VBMI2"
#elif defined(__AVX2__)
  #include <immintrin.h>
  #define TENSORZIP_AVX512 0
  #define TENSORZIP_AVX2   1
  #define TENSORZIP_NEON   0
  #define TENSORZIP_SIMD_NAME "AVX2"
#elif defined(__ARM_NEON) || defined(__aarch64__)
  #include <arm_neon.h>
  #define TENSORZIP_AVX512 0
  #define TENSORZIP_AVX2   0
  #define TENSORZIP_NEON   1
  #define TENSORZIP_SIMD_NAME "ARM64-NEON"
#else
  #define TENSORZIP_AVX512 0
  #define TENSORZIP_AVX2   0
  #define TENSORZIP_NEON   0
  #define TENSORZIP_SIMD_NAME "Scalar"
#endif

namespace tensorzip {

static constexpr uint8_t  MAGIC[4]        = {'T', 'Z', 'I', 'P'};
static constexpr uint32_t FORMAT_VERSION  = 2;
static constexpr uint32_t BLOCK_SIZE      = 262144; // 256 KB
static constexpr uint32_t PROB_BITS       = 11;
static constexpr uint32_t PROB_SCALE      = 1u << PROB_BITS;      // 2048
static constexpr uint32_t PROB_MASK       = PROB_SCALE - 1u;      // 2047
static constexpr uint32_t RANS_L          = 1u << 16;             // 65536
static constexpr uint32_t NUM_LANES       = 32;

enum BlockMode : uint8_t {
    MODE_RAW            = 0,
    MODE_ZERO           = 1,
    MODE_ROL1_HI_RANS   = 2,
    MODE_ROL1_DUAL_RANS = 3,
    MODE_BYTE_RANS      = 4, // 8-bit 32-way rANS (optimal for FP8 E4M3/E5M2 & INT8 tensors)
};

struct CompressOptions {
    int  threads         = 1;
    bool enable_dual_ans = true;
};

inline uint16_t load_u16(const uint8_t* p) noexcept {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t load_u32(const uint8_t* p) noexcept {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}
inline uint64_t load_u64(const uint8_t* p) noexcept {
    uint64_t v; std::memcpy(&v, p, 8); return v;
}
inline void store_u16(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, 2);
}
inline void store_u32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, 4);
}
inline void store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, 8);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

// ----------------------------------------------------------------------------
// SIMD ROL1 + Deinterleave (u16 -> hi_byte[], lo_byte[])
// ----------------------------------------------------------------------------
inline void rol1_deinterleave_u16(const uint8_t* src, uint8_t* hi, uint8_t* lo, size_t n_elems) noexcept {
    size_t i = 0;
#if TENSORZIP_AVX512
    alignas(64) static constexpr uint8_t kLoIdx[64] = {
         0, 2, 4, 6, 8,10,12,14,16,18,20,22,24,26,28,30,
        32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,
         1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31,
        33,35,37,39,41,43,45,47,49,51,53,55,57,59,61,63
    };
    const __m512i v_idx = _mm512_load_si512(kLoIdx);
    for (; i + 32 <= n_elems; i += 32) {
        __m512i v = _mm512_loadu_si512(src + i * 2);
        __m512i r = _mm512_shldi_epi16(v, v, 1);
        __m512i p = _mm512_permutexvar_epi8(v_idx, r);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), _mm512_castsi512_si256(p));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), _mm512_extracti64x4_epi64(p, 1));
    }
#elif TENSORZIP_AVX2
    const __m256i v_shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8,10,12,14, 1, 3, 5, 7, 9,11,13,15,
        0, 2, 4, 6, 8,10,12,14, 1, 3, 5, 7, 9,11,13,15);
    for (; i + 16 <= n_elems; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2));
        __m256i r = _mm256_or_si256(_mm256_slli_epi16(v, 1), _mm256_srli_epi16(v, 15));
        __m256i p = _mm256_shuffle_epi8(r, v_shuf);
        __m256i perm = _mm256_permute4x64_epi64(p, 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(lo + i), _mm256_castsi256_si128(perm));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(hi + i), _mm256_extracti128_si256(perm, 1));
    }
#elif TENSORZIP_NEON
    for (; i + 16 <= n_elems; i += 16) {
        uint16x8_t v0 = vld1q_u16(reinterpret_cast<const uint16_t*>(src + i * 2));
        uint16x8_t v1 = vld1q_u16(reinterpret_cast<const uint16_t*>(src + i * 2 + 16));
        uint16x8_t r0 = vsliq_n_u16(vshrq_n_u16(v0, 15), v0, 1);
        uint16x8_t r1 = vsliq_n_u16(vshrq_n_u16(v1, 15), v1, 1);
        uint8x16x2_t u = vuzpq_u8(vreinterpretq_u8_u16(r0), vreinterpretq_u8_u16(r1));
        vst1q_u8(lo + i, u.val[0]);
        vst1q_u8(hi + i, u.val[1]);
    }
#endif
    for (; i < n_elems; ++i) {
        uint16_t w = load_u16(src + i * 2);
        uint16_t r = static_cast<uint16_t>((w << 1) | (w >> 15));
        lo[i] = static_cast<uint8_t>(r & 0xFFu);
        hi[i] = static_cast<uint8_t>(r >> 8);
    }
}

// ----------------------------------------------------------------------------
// SIMD Interleave + ROR1 (hi_byte[], lo_byte[] -> u16)
// ----------------------------------------------------------------------------
inline void ror1_interleave_u16(const uint8_t* hi, const uint8_t* lo, uint8_t* dst, size_t n_elems) noexcept {
    size_t i = 0;
#if TENSORZIP_AVX512
    alignas(64) static constexpr uint8_t kIntIdx[64] = {
         0, 64,  1, 65,  2, 66,  3, 67,  4, 68,  5, 69,  6, 70,  7, 71,
         8, 72,  9, 73, 10, 74, 11, 75, 12, 76, 13, 77, 14, 78, 15, 79,
        16, 80, 17, 81, 18, 82, 19, 83, 20, 84, 21, 85, 22, 86, 23, 87,
        24, 88, 25, 89, 26, 90, 27, 91, 28, 92, 29, 93, 30, 94, 31, 95
    };
    const __m512i v_idx = _mm512_load_si512(kIntIdx);
    for (; i + 32 <= n_elems; i += 32) {
        __m256i vlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
        __m256i vhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
        __m512i m = _mm512_permutex2var_epi8(_mm512_castsi256_si512(vlo), v_idx,
                                             _mm512_castsi256_si512(vhi));
        __m512i o = _mm512_shrdi_epi16(m, m, 1);
        _mm512_storeu_si512(dst + i * 2, o);
    }
#elif TENSORZIP_AVX2
    for (; i + 16 <= n_elems; i += 16) {
        __m128i vlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i));
        __m128i vhi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i));
        __m128i m0  = _mm_unpacklo_epi8(vlo, vhi);
        __m128i m1  = _mm_unpackhi_epi8(vlo, vhi);
        __m256i m   = _mm256_set_m128i(m1, m0);
        __m256i o   = _mm256_or_si256(_mm256_srli_epi16(m, 1), _mm256_slli_epi16(m, 15));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 2), o);
    }
#elif TENSORZIP_NEON
    for (; i + 16 <= n_elems; i += 16) {
        uint8x16_t vlo = vld1q_u8(lo + i);
        uint8x16_t vhi = vld1q_u8(hi + i);
        uint8x16x2_t z = vzipq_u8(vlo, vhi);
        uint16x8_t m0 = vreinterpretq_u16_u8(z.val[0]);
        uint16x8_t m1 = vreinterpretq_u16_u8(z.val[1]);
        uint16x8_t o0 = vsliq_n_u16(vshrq_n_u16(m0, 1), m0, 15);
        uint16x8_t o1 = vsliq_n_u16(vshrq_n_u16(m1, 1), m1, 15);
        vst1q_u16(reinterpret_cast<uint16_t*>(dst + i * 2), o0);
        vst1q_u16(reinterpret_cast<uint16_t*>(dst + i * 2 + 16), o1);
    }
#endif
    for (; i < n_elems; ++i) {
        uint16_t r = static_cast<uint16_t>(lo[i] | (static_cast<uint16_t>(hi[i]) << 8));
        uint16_t w = static_cast<uint16_t>((r >> 1) | (r << 15));
        store_u16(dst + i * 2, w);
    }
}

// ----------------------------------------------------------------------------
// Fast 4-Way Unrolled Histogram
// ----------------------------------------------------------------------------
inline void histogram_u8_fast(const uint8_t* data, size_t n, uint32_t hist[256]) noexcept {
    uint32_t h0[256] = {};
    uint32_t h1[256] = {};
    uint32_t h2[256] = {};
    uint32_t h3[256] = {};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        h0[data[i + 0]]++;
        h1[data[i + 1]]++;
        h2[data[i + 2]]++;
        h3[data[i + 3]]++;
    }
    for (; i < n; ++i) h0[data[i]]++;
    for (int s = 0; s < 256; ++s) hist[s] = h0[s] + h1[s] + h2[s] + h3[s];
}

// ----------------------------------------------------------------------------
// Probability Normalization to PROB_SCALE = 2048
// ----------------------------------------------------------------------------
inline void normalize_freqs(const uint32_t hist[256], size_t n,
                            uint16_t norm_freq[256], uint16_t cum_freq[256]) noexcept {
    std::memset(norm_freq, 0, 256 * sizeof(uint16_t));
    if (n == 0) return;

    uint32_t sum = 0;
    int max_sym = 0;
    uint32_t max_cnt = 0;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] == 0) continue;
        if (hist[s] > max_cnt) { max_cnt = hist[s]; max_sym = s; }
        uint32_t scaled = static_cast<uint32_t>((static_cast<uint64_t>(hist[s]) * PROB_SCALE + (n >> 1)) / n);
        if (scaled == 0) scaled = 1;
        norm_freq[s] = static_cast<uint16_t>(scaled);
        sum += scaled;
    }

    if (sum < PROB_SCALE) {
        norm_freq[max_sym] = static_cast<uint16_t>(norm_freq[max_sym] + (PROB_SCALE - sum));
    } else if (sum > PROB_SCALE) {
        uint32_t excess = sum - PROB_SCALE;
        if (norm_freq[max_sym] > excess) {
            norm_freq[max_sym] = static_cast<uint16_t>(norm_freq[max_sym] - excess);
        } else {
            while (excess > 0) {
                int best = -1;
                uint16_t best_f = 1;
                for (int s = 0; s < 256; ++s) {
                    if (norm_freq[s] > best_f) { best_f = norm_freq[s]; best = s; }
                }
                if (best < 0) break;
                uint32_t take = std::min<uint32_t>(excess, static_cast<uint32_t>(norm_freq[best] - 1));
                norm_freq[best] = static_cast<uint16_t>(norm_freq[best] - take);
                excess -= take;
            }
        }
    }

    uint16_t c = 0;
    for (int s = 0; s < 256; ++s) {
        cum_freq[s] = c;
        c = static_cast<uint16_t>(c + norm_freq[s]);
    }
}

inline void write_freq_table(const uint16_t norm_freq[256], std::vector<uint8_t>& out) {
    uint16_t nz = 0;
    for (int s = 0; s < 256; ++s) if (norm_freq[s] > 0) ++nz;
    size_t pos = out.size();
    out.resize(pos + 2 + static_cast<size_t>(nz) * 3);
    store_u16(out.data() + pos, nz);
    pos += 2;
    for (int s = 0; s < 256; ++s) {
        if (norm_freq[s] > 0) {
            out[pos++] = static_cast<uint8_t>(s);
            store_u16(out.data() + pos, norm_freq[s]);
            pos += 2;
        }
    }
}

inline bool read_freq_table_and_build_lut(const uint8_t*& p, const uint8_t* end, uint32_t lut[PROB_SCALE]) noexcept {
    if (static_cast<size_t>(end - p) < 2) return false;
    uint16_t nz = load_u16(p);
    p += 2;
    if (nz == 0 || nz > 256 || static_cast<size_t>(end - p) < static_cast<size_t>(nz) * 3) return false;

    uint32_t slot = 0;
    for (uint16_t k = 0; k < nz; ++k) {
        uint32_t sym  = p[0];
        uint32_t freq = load_u16(p + 1);
        p += 3;
        if (freq == 0 || slot + freq > PROB_SCALE) return false;
        uint32_t base = sym | (freq << 8);
        for (uint32_t j = 0; j < freq; ++j) {
            lut[slot + j] = base | (j << 20);
        }
        slot += freq;
    }
    return slot == PROB_SCALE;
}

struct EncodeScratch {
    std::vector<uint8_t>  hi_buf;
    std::vector<uint8_t>  lo_buf;
    std::vector<uint16_t> rev_buf;
    std::vector<uint8_t>  hi_rans;
    std::vector<uint8_t>  lo_rans;
    std::vector<uint8_t>  byte_rans;

    void ensure(size_t max_elems) {
        if (hi_buf.size() < max_elems)  hi_buf.resize(max_elems);
        if (lo_buf.size() < max_elems)  lo_buf.resize(max_elems);
        if (rev_buf.size() < max_elems * 2 + 64) rev_buf.resize(max_elems * 2 + 64);
    }
};

// ----------------------------------------------------------------------------
// High-Speed 32-Way Interleaved rANS Encoder (Zero Reversal, Zero Allocation!)
// ----------------------------------------------------------------------------
inline void rans32_encode(const uint8_t* syms, size_t n,
                          const uint16_t norm_freq[256], const uint16_t cum_freq[256],
                          uint16_t* rev_buf_end, std::vector<uint8_t>& out) {
    alignas(64) uint32_t state[NUM_LANES];
    for (uint32_t l = 0; l < NUM_LANES; ++l) state[l] = RANS_L;

    uint16_t* wp = rev_buf_end;

#if TENSORZIP_AVX512
    alignas(64) uint32_t fc_tbl[256] = {};
    alignas(64) uint32_t r_tbl[256] = {};
    for (int s = 0; s < 256; ++s) {
        uint32_t f = norm_freq[s];
        if (f > 0) {
            fc_tbl[s] = (static_cast<uint32_t>(cum_freq[s]) << 12) | f;
            r_tbl[s]  = (f == 1) ? 0u : static_cast<uint32_t>(((1ULL << 32) + f - 1) / f);
        }
    }

    __m512i st0 = _mm512_set1_epi32(static_cast<int>(RANS_L));
    __m512i st1 = _mm512_set1_epi32(static_cast<int>(RANS_L));
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_fff  = _mm512_set1_epi32(0xFFF);

    auto encode_half = [&](__m512i& st, const uint8_t* sym16) {
        __m512i sv  = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sym16)));
        __m512i fcv = _mm512_i32gather_epi32(sv, fc_tbl, 4);
        __m512i rv  = _mm512_i32gather_epi32(sv, r_tbl, 4);
        __m512i fv  = _mm512_and_si512(fcv, v_fff);
        __m512i cv  = _mm512_srli_epi32(fcv, 12);
        __m512i mv  = _mm512_slli_epi32(fv, 21);

        __mmask16 renorm = _mm512_cmpge_epu32_mask(st, mv);
        if (renorm) {
            uint32_t cnt = static_cast<uint32_t>(__builtin_popcount(renorm));
            wp -= cnt;
            __m256i low16 = _mm512_cvtepi32_epi16(st);
            _mm256_mask_compressstoreu_epi16(wp, renorm, low16);
            st = _mm512_mask_srli_epi32(st, renorm, st, 16);
        }

        __m512i prod_even = _mm512_mul_epu32(st, rv);
        __m512i prod_odd  = _mm512_mul_epu32(_mm512_srli_epi64(st, 32), _mm512_srli_epi64(rv, 32));
        __m512i q = _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(prod_even, 32), prod_odd);
        __mmask16 is_f1 = _mm512_cmpeq_epi32_mask(rv, v_zero);
        q = _mm512_mask_mov_epi32(q, is_f1, st);
        __m512i qf = _mm512_mullo_epi32(q, fv);
        __mmask16 over = _mm512_cmpgt_epu32_mask(qf, st);
        q  = _mm512_mask_sub_epi32(q, over, q, v_one);
        qf = _mm512_mask_sub_epi32(qf, over, qf, fv);
        __m512i rem = _mm512_sub_epi32(st, qf);
        st = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(q, PROB_BITS), rem), cv);
    };

    for (size_t base = n; base > 0; base -= NUM_LANES) {
        const uint8_t* blk = syms + (base - NUM_LANES);
        encode_half(st1, blk + 16);
        encode_half(st0, blk);
    }
    _mm512_store_si512(state, st0);
    _mm512_store_si512(state + 16, st1);
#else
    uint64_t rcp43[256] = {};
    uint32_t max_st[256] = {};
    for (int s = 0; s < 256; ++s) {
        uint32_t f = norm_freq[s];
        if (f > 0) {
            max_st[s] = f << 21;
            rcp43[s]  = ((1ULL << 43) + f - 1) / f;
        }
    }

    for (size_t base = n; base > 0; base -= NUM_LANES) {
        const uint8_t* blk = syms + (base - NUM_LANES);
        for (int l = 31; l >= 0; --l) {
            uint8_t s = blk[l];
            uint32_t f = norm_freq[s];
            uint32_t x = state[l];
            if (x >= max_st[s]) {
                *--wp = static_cast<uint16_t>(x & 0xFFFFu);
                x >>= 16;
            }
            uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * rcp43[s]) >> 43);
            uint32_t r = x - q * f;
            state[l] = (q << PROB_BITS) + r + cum_freq[s];
        }
    }
#endif

    size_t n_words = static_cast<size_t>(rev_buf_end - wp);
    out.clear();
    write_freq_table(norm_freq, out);

    size_t st_pos = out.size();
    out.resize(st_pos + NUM_LANES * 4 + 4 + n_words * 2);
    for (uint32_t l = 0; l < NUM_LANES; ++l) {
        store_u32(out.data() + st_pos + l * 4, state[l]);
    }
    store_u32(out.data() + st_pos + NUM_LANES * 4, static_cast<uint32_t>(n_words));
    if (n_words > 0) {
        std::memcpy(out.data() + st_pos + NUM_LANES * 4 + 4, wp, n_words * 2);
    }
}

// ----------------------------------------------------------------------------
// FUSED 32-Way rANS Decode + Interleave + ROR1 directly to output!
// ----------------------------------------------------------------------------
inline bool rans32_decode_fused_rol1(const uint8_t* rans_data, size_t rans_len,
                                     const uint8_t* lo_raw, uint8_t* dst, size_t n_elems) noexcept {
    const uint8_t* p = rans_data;
    const uint8_t* end = rans_data + rans_len;

    alignas(64) uint32_t lut[PROB_SCALE];
    if (!read_freq_table_and_build_lut(p, end, lut)) return false;
    if (static_cast<size_t>(end - p) < NUM_LANES * 4 + 4) return false;

    alignas(64) uint32_t init_states[NUM_LANES];
    for (uint32_t l = 0; l < NUM_LANES; ++l) init_states[l] = load_u32(p + l * 4);
    p += NUM_LANES * 4;
    uint32_t n_words = load_u32(p);
    p += 4;
    if (static_cast<size_t>(end - p) < static_cast<size_t>(n_words) * 2) return false;

    const uint8_t* bptr = p;
    const uint8_t* bend = p + static_cast<size_t>(n_words) * 2;
    size_t i = 0;

#if TENSORZIP_AVX512
    const __m512i v_mask = _mm512_set1_epi32(PROB_MASK);
    const __m512i v_ff   = _mm512_set1_epi32(0xFF);
    const __m512i v_fff  = _mm512_set1_epi32(0xFFF);
    const __m512i v_L    = _mm512_set1_epi32(RANS_L);

    alignas(64) static constexpr uint8_t kIntIdx[64] = {
         0, 64,  1, 65,  2, 66,  3, 67,  4, 68,  5, 69,  6, 70,  7, 71,
         8, 72,  9, 73, 10, 74, 11, 75, 12, 76, 13, 77, 14, 78, 15, 79,
        16, 80, 17, 81, 18, 82, 19, 83, 20, 84, 21, 85, 22, 86, 23, 87,
        24, 88, 25, 89, 26, 90, 27, 91, 28, 92, 29, 93, 30, 94, 31, 95
    };
    const __m512i v_int_idx = _mm512_load_si512(kIntIdx);

    __m512i st0 = _mm512_load_si512(init_states);
    __m512i st1 = _mm512_load_si512(init_states + 16);

    for (; i + 32 <= n_elems && (bend - bptr) >= 64; i += 32) {
        __m512i slot0  = _mm512_and_si512(st0, v_mask);
        __m512i slot1  = _mm512_and_si512(st1, v_mask);
        __m512i ent0   = _mm512_i32gather_epi32(slot0, lut, 4);
        __m512i ent1   = _mm512_i32gather_epi32(slot1, lut, 4);

        __m512i sym0   = _mm512_and_si512(ent0, v_ff);
        __m512i sym1   = _mm512_and_si512(ent1, v_ff);
        __m512i freq0  = _mm512_and_si512(_mm512_srli_epi32(ent0, 8), v_fff);
        __m512i freq1  = _mm512_and_si512(_mm512_srli_epi32(ent1, 8), v_fff);
        __m512i bias0  = _mm512_srli_epi32(ent0, 20);
        __m512i bias1  = _mm512_srli_epi32(ent1, 20);

        st0 = _mm512_add_epi32(_mm512_mullo_epi32(freq0, _mm512_srli_epi32(st0, PROB_BITS)), bias0);
        st1 = _mm512_add_epi32(_mm512_mullo_epi32(freq1, _mm512_srli_epi32(st1, PROB_BITS)), bias1);

        __mmask16 m0   = _mm512_cmplt_epu32_mask(st0, v_L);
        __mmask16 m1   = _mm512_cmplt_epu32_mask(st1, v_L);
        size_t cnt0    = static_cast<size_t>(__builtin_popcount(m0));
        size_t cnt1    = static_cast<size_t>(__builtin_popcount(m1));
        __m256i w0_16  = _mm256_maskz_expandloadu_epi16(m0, bptr);
        __m256i w1_16  = _mm256_maskz_expandloadu_epi16(m1, bptr + cnt0 * 2);
        bptr += (cnt0 + cnt1) * 2;

        st0 = _mm512_mask_mov_epi32(st0, m0, _mm512_or_si512(_mm512_slli_epi32(st0, 16), _mm512_cvtepu16_epi32(w0_16)));
        st1 = _mm512_mask_mov_epi32(st1, m1, _mm512_or_si512(_mm512_slli_epi32(st1, 16), _mm512_cvtepu16_epi32(w1_16)));

        __m128i hi_lo16 = _mm512_cvtepi32_epi8(sym0);
        __m128i hi_hi16 = _mm512_cvtepi32_epi8(sym1);
        __m256i vhi = _mm256_set_m128i(hi_hi16, hi_lo16);
        __m256i vlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo_raw + i));

        __m512i merged = _mm512_permutex2var_epi8(_mm512_castsi256_si512(vlo), v_int_idx,
                                                  _mm512_castsi256_si512(vhi));
        __m512i orig = _mm512_shrdi_epi16(merged, merged, 1);
        _mm512_storeu_si512(dst + i * 2, orig);
    }
    _mm512_store_si512(init_states, st0);
    _mm512_store_si512(init_states + 16, st1);
#elif TENSORZIP_AVX2
    struct Expand16Table {
        alignas(32) uint8_t shuf[256][16];
        uint8_t cnt[256];
        Expand16Table() {
            for (int m = 0; m < 256; ++m) {
                uint8_t pos = 0;
                for (int lane = 0; lane < 8; ++lane) {
                    if (m & (1 << lane)) {
                        shuf[m][lane * 2 + 0] = pos++;
                        shuf[m][lane * 2 + 1] = pos++;
                    } else {
                        shuf[m][lane * 2 + 0] = 0x80;
                        shuf[m][lane * 2 + 1] = 0x80;
                    }
                }
                cnt[m] = pos;
            }
        }
    };
    static const Expand16Table kExp16;

    const __m256i v_mask = _mm256_set1_epi32(PROB_MASK);
    const __m256i v_ff   = _mm256_set1_epi32(0xFF);
    const __m256i v_fff  = _mm256_set1_epi32(0xFFF);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_pack8 = _mm256_setr_epi8(
        0, 4, 8, 12, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        0, 4, 8, 12, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);

    __m256i st0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_states + 0));
    __m256i st1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_states + 8));
    __m256i st2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_states + 16));
    __m256i st3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_states + 24));

    auto step8 = [&](__m256i& st) -> uint64_t {
        __m256i slot = _mm256_and_si256(st, v_mask);
        __m256i ent  = _mm256_i32gather_epi32(reinterpret_cast<const int*>(lut), slot, 4);
        __m256i sym  = _mm256_and_si256(ent, v_ff);
        __m256i freq = _mm256_and_si256(_mm256_srli_epi32(ent, 8), v_fff);
        __m256i bias = _mm256_srli_epi32(ent, 20);
        st = _mm256_add_epi32(_mm256_mullo_epi32(freq, _mm256_srli_epi32(st, PROB_BITS)), bias);

        __m256i cmp = _mm256_cmpeq_epi32(_mm256_srli_epi32(st, 16), v_zero);
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(cmp)));
        if (m) {
            __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bptr));
            __m128i exp16 = _mm_shuffle_epi8(raw16, _mm_load_si128(reinterpret_cast<const __m128i*>(kExp16.shuf[m])));
            bptr += kExp16.cnt[m];
            __m256i w32 = _mm256_cvtepu16_epi32(exp16);
            __m256i ren = _mm256_or_si256(_mm256_slli_epi32(st, 16), w32);
            st = _mm256_blendv_epi8(st, ren, cmp);
        }
        __m256i p = _mm256_shuffle_epi8(sym, v_pack8);
        uint32_t lo4 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(p)));
        uint32_t hi4 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(p, 1)));
        return static_cast<uint64_t>(lo4) | (static_cast<uint64_t>(hi4) << 32);
    };

    alignas(32) uint64_t hi_tmp64[4];
    for (; i + 32 <= n_elems && (bend - bptr) >= 64; i += 32) {
        hi_tmp64[0] = step8(st0);
        hi_tmp64[1] = step8(st1);
        hi_tmp64[2] = step8(st2);
        hi_tmp64[3] = step8(st3);
        ror1_interleave_u16(reinterpret_cast<const uint8_t*>(hi_tmp64), lo_raw + i, dst + i * 2, 32);
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(init_states + 0),  st0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(init_states + 8),  st1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(init_states + 16), st2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(init_states + 24), st3);
#elif TENSORZIP_NEON
    alignas(32) uint8_t hi_tmp[32];
    for (; i + 32 <= n_elems && (bend - bptr) >= 64; i += 32) {
        for (uint32_t l = 0; l < 32; l += 4) {
            uint32_t x0 = init_states[l + 0], x1 = init_states[l + 1];
            uint32_t x2 = init_states[l + 2], x3 = init_states[l + 3];
            uint32_t e0 = lut[x0 & PROB_MASK], e1 = lut[x1 & PROB_MASK];
            uint32_t e2 = lut[x2 & PROB_MASK], e3 = lut[x3 & PROB_MASK];
            hi_tmp[l + 0] = static_cast<uint8_t>(e0);
            hi_tmp[l + 1] = static_cast<uint8_t>(e1);
            hi_tmp[l + 2] = static_cast<uint8_t>(e2);
            hi_tmp[l + 3] = static_cast<uint8_t>(e3);
            x0 = ((e0 >> 8) & 0xFFFu) * (x0 >> PROB_BITS) + (e0 >> 20);
            x1 = ((e1 >> 8) & 0xFFFu) * (x1 >> PROB_BITS) + (e1 >> 20);
            x2 = ((e2 >> 8) & 0xFFFu) * (x2 >> PROB_BITS) + (e2 >> 20);
            x3 = ((e3 >> 8) & 0xFFFu) * (x3 >> PROB_BITS) + (e3 >> 20);
            uint32_t r0 = (x0 < RANS_L); x0 = r0 ? ((x0 << 16) | load_u16(bptr)) : x0; bptr += r0 * 2;
            uint32_t r1 = (x1 < RANS_L); x1 = r1 ? ((x1 << 16) | load_u16(bptr)) : x1; bptr += r1 * 2;
            uint32_t r2 = (x2 < RANS_L); x2 = r2 ? ((x2 << 16) | load_u16(bptr)) : x2; bptr += r2 * 2;
            uint32_t r3 = (x3 < RANS_L); x3 = r3 ? ((x3 << 16) | load_u16(bptr)) : x3; bptr += r3 * 2;
            init_states[l + 0] = x0; init_states[l + 1] = x1;
            init_states[l + 2] = x2; init_states[l + 3] = x3;
        }
        ror1_interleave_u16(hi_tmp, lo_raw + i, dst + i * 2, 32);
    }
#endif
    for (; i + 32 <= n_elems; i += 32) {
        for (uint32_t l = 0; l < 32; ++l) {
            uint32_t x = init_states[l];
            uint32_t ent = lut[x & PROB_MASK];
            uint8_t hi = static_cast<uint8_t>(ent & 0xFFu);
            uint32_t freq = (ent >> 8) & 0xFFFu;
            uint32_t bias = ent >> 20;
            x = freq * (x >> PROB_BITS) + bias;
            if (x < RANS_L) {
                if (bptr + 2 > bend) return false;
                x = (x << 16) | load_u16(bptr);
                bptr += 2;
            }
            init_states[l] = x;
            uint16_t r = static_cast<uint16_t>(lo_raw[i + l] | (static_cast<uint16_t>(hi) << 8));
            uint16_t w = static_cast<uint16_t>((r >> 1) | (r << 15));
            store_u16(dst + (i + l) * 2, w);
        }
    }
    return true;
}

inline bool rans32_decode_bytes(const uint8_t* rans_data, size_t rans_len,
                                uint8_t* out_bytes, size_t n_elems) noexcept {
    const uint8_t* p = rans_data;
    const uint8_t* end = rans_data + rans_len;

    alignas(64) uint32_t lut[PROB_SCALE];
    if (!read_freq_table_and_build_lut(p, end, lut)) return false;
    if (static_cast<size_t>(end - p) < NUM_LANES * 4 + 4) return false;

    alignas(64) uint32_t init_states[NUM_LANES];
    for (uint32_t l = 0; l < NUM_LANES; ++l) init_states[l] = load_u32(p + l * 4);
    p += NUM_LANES * 4;
    uint32_t n_words = load_u32(p);
    p += 4;
    if (static_cast<size_t>(end - p) < static_cast<size_t>(n_words) * 2) return false;

    const uint8_t* bptr = p;
    const uint8_t* bend = p + static_cast<size_t>(n_words) * 2;
    size_t i = 0;

#if TENSORZIP_AVX512
    const __m512i v_mask = _mm512_set1_epi32(PROB_MASK);
    const __m512i v_ff   = _mm512_set1_epi32(0xFF);
    const __m512i v_fff  = _mm512_set1_epi32(0xFFF);
    const __m512i v_L    = _mm512_set1_epi32(RANS_L);
    __m512i st0 = _mm512_load_si512(init_states);
    __m512i st1 = _mm512_load_si512(init_states + 16);

    for (; i + 32 <= n_elems && (bend - bptr) >= 64; i += 32) {
        __m512i slot0 = _mm512_and_si512(st0, v_mask);
        __m512i slot1 = _mm512_and_si512(st1, v_mask);
        __m512i ent0  = _mm512_i32gather_epi32(slot0, lut, 4);
        __m512i ent1  = _mm512_i32gather_epi32(slot1, lut, 4);
        __m512i sym0  = _mm512_and_si512(ent0, v_ff);
        __m512i sym1  = _mm512_and_si512(ent1, v_ff);
        __m512i freq0 = _mm512_and_si512(_mm512_srli_epi32(ent0, 8), v_fff);
        __m512i freq1 = _mm512_and_si512(_mm512_srli_epi32(ent1, 8), v_fff);
        __m512i bias0 = _mm512_srli_epi32(ent0, 20);
        __m512i bias1 = _mm512_srli_epi32(ent1, 20);
        st0 = _mm512_add_epi32(_mm512_mullo_epi32(freq0, _mm512_srli_epi32(st0, PROB_BITS)), bias0);
        st1 = _mm512_add_epi32(_mm512_mullo_epi32(freq1, _mm512_srli_epi32(st1, PROB_BITS)), bias1);
        __mmask16 m0  = _mm512_cmplt_epu32_mask(st0, v_L);
        __mmask16 m1  = _mm512_cmplt_epu32_mask(st1, v_L);
        size_t cnt0   = static_cast<size_t>(__builtin_popcount(m0));
        size_t cnt1   = static_cast<size_t>(__builtin_popcount(m1));
        __m256i w0_16 = _mm256_maskz_expandloadu_epi16(m0, bptr);
        __m256i w1_16 = _mm256_maskz_expandloadu_epi16(m1, bptr + cnt0 * 2);
        bptr += (cnt0 + cnt1) * 2;
        st0 = _mm512_mask_mov_epi32(st0, m0, _mm512_or_si512(_mm512_slli_epi32(st0, 16), _mm512_cvtepu16_epi32(w0_16)));
        st1 = _mm512_mask_mov_epi32(st1, m1, _mm512_or_si512(_mm512_slli_epi32(st1, 16), _mm512_cvtepu16_epi32(w1_16)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_bytes + i), _mm512_cvtepi32_epi8(sym0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_bytes + i + 16), _mm512_cvtepi32_epi8(sym1));
    }
    _mm512_store_si512(init_states, st0);
    _mm512_store_si512(init_states + 16, st1);
#endif
    for (; i + 32 <= n_elems; i += 32) {
        for (uint32_t l = 0; l < 32; ++l) {
            uint32_t x = init_states[l];
            uint32_t ent = lut[x & PROB_MASK];
            out_bytes[i + l] = static_cast<uint8_t>(ent & 0xFFu);
            uint32_t freq = (ent >> 8) & 0xFFFu;
            uint32_t bias = ent >> 20;
            x = freq * (x >> PROB_BITS) + bias;
            if (x < RANS_L) {
                if (bptr + 2 > bend) return false;
                x = (x << 16) | load_u16(bptr);
                bptr += 2;
            }
            init_states[l] = x;
        }
    }
    return true;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

// ----------------------------------------------------------------------------
// Per-Block Compress & Decompress
// ----------------------------------------------------------------------------
inline void compress_block(const uint8_t* src, uint32_t orig_size,
                           bool enable_dual_ans, EncodeScratch& scratch,
                           std::vector<uint8_t>& out, uint8_t& out_mode) {
    out.clear();
    if (orig_size < 128) {
        out_mode = MODE_RAW;
        out.assign(src, src + orig_size);
        return;
    }

    bool all_zero = true;
    size_t z = 0;
    for (; z + 8 <= orig_size; z += 8) {
        if (load_u64(src + z) != 0) { all_zero = false; break; }
    }
    if (all_zero) {
        for (; z < orig_size; ++z) {
            if (src[z] != 0) { all_zero = false; break; }
        }
    }
    if (all_zero) {
        out_mode = MODE_ZERO;
        return;
    }

    uint32_t n_elems = (orig_size / 64u) * 32u;
    uint32_t tail_bytes = orig_size - n_elems * 2u;

    scratch.ensure(n_elems);
    uint8_t* hi_buf = scratch.hi_buf.data();
    uint8_t* lo_buf = scratch.lo_buf.data();
    uint16_t* rev_end = scratch.rev_buf.data() + scratch.rev_buf.size();

    rol1_deinterleave_u16(src, hi_buf, lo_buf, n_elems);

    uint32_t hi_hist[256];
    histogram_u8_fast(hi_buf, n_elems, hi_hist);

    double hi_ent = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n_elems);
    for (int s = 0; s < 256; ++s) {
        if (hi_hist[s] > 0) {
            double p = static_cast<double>(hi_hist[s]) * inv_n;
            hi_ent -= p * std::log2(p);
        }
    }

    // Track best encoded mode across 16-bit ROL1 (BF16/FP16) and 8-bit Byte rANS (FP8/INT8)
    uint8_t best_mode = MODE_RAW;
    size_t  best_sz   = orig_size;

    if (hi_ent <= 7.75) {
        uint16_t hi_norm[256], hi_cum[256];
        normalize_freqs(hi_hist, n_elems, hi_norm, hi_cum);
        rans32_encode(hi_buf, n_elems, hi_norm, hi_cum, rev_end, scratch.hi_rans);

        size_t hi_only_sz = 4 + scratch.hi_rans.size() + n_elems + tail_bytes;
        if (hi_only_sz < best_sz) {
            best_sz = hi_only_sz;
            best_mode = MODE_ROL1_HI_RANS;
        }

        bool try_dual = false;
        if (enable_dual_ans && n_elems >= 2048) {
            uint32_t s_hist[256] = {};
            for (size_t k = 0; k < 2048; ++k) s_hist[lo_buf[k]]++;
            double s_ent = 0.0;
            for (int s = 0; s < 256; ++s) {
                if (s_hist[s] > 0) {
                    double p = static_cast<double>(s_hist[s]) / 2048.0;
                    s_ent -= p * std::log2(p);
                }
            }
            if (s_ent < 7.40) try_dual = true;
        }

        if (try_dual) {
            uint32_t lo_hist[256];
            histogram_u8_fast(lo_buf, n_elems, lo_hist);
            uint16_t lo_norm[256], lo_cum[256];
            normalize_freqs(lo_hist, n_elems, lo_norm, lo_cum);
            rans32_encode(lo_buf, n_elems, lo_norm, lo_cum, rev_end, scratch.lo_rans);
            size_t dual_sz = 8 + scratch.hi_rans.size() + scratch.lo_rans.size() + tail_bytes;
            if (dual_sz + 64 < best_sz) {
                best_sz = dual_sz;
                best_mode = MODE_ROL1_DUAL_RANS;
            }
        }
    }

    // Automatic 8-bit Byte rANS check (ideal for FP8 E4M3/E5M2 & INT8 weights)
    uint32_t n_b32 = (orig_size / 32u) * 32u;
    uint32_t b_tail = orig_size - n_b32;
    if (n_b32 >= 256 && (hi_ent > 6.50 || best_mode == MODE_RAW || best_mode == MODE_ROL1_DUAL_RANS)) {
        uint32_t b_sample = std::min<uint32_t>(n_b32, 4096u);
        uint32_t bs_hist[256] = {};
        histogram_u8_fast(src, b_sample, bs_hist);
        double b_ent = 0.0;
        const double inv_bs = 1.0 / static_cast<double>(b_sample);
        for (int s = 0; s < 256; ++s) {
            if (bs_hist[s] > 0) {
                double p = static_cast<double>(bs_hist[s]) * inv_bs;
                b_ent -= p * std::log2(p);
            }
        }
        if (b_ent < 7.65) {
            uint32_t b_hist[256];
            histogram_u8_fast(src, n_b32, b_hist);
            uint16_t b_norm[256], b_cum[256];
            normalize_freqs(b_hist, n_b32, b_norm, b_cum);
            rans32_encode(src, n_b32, b_norm, b_cum, rev_end, scratch.byte_rans);
            size_t byte_sz = 4 + scratch.byte_rans.size() + b_tail;
            if (byte_sz < best_sz || (best_mode == MODE_ROL1_DUAL_RANS && byte_sz <= best_sz + 128)) {
                best_sz = byte_sz;
                best_mode = MODE_BYTE_RANS;
            }
        }
    }

    if (best_mode == MODE_RAW || best_sz >= orig_size) {
        out_mode = MODE_RAW;
        out.assign(src, src + orig_size);
        return;
    }

    if (best_mode == MODE_BYTE_RANS) {
        out_mode = MODE_BYTE_RANS;
        out.resize(best_sz);
        uint8_t* dst = out.data();
        store_u32(dst, static_cast<uint32_t>(scratch.byte_rans.size()));
        size_t off = 4;
        std::memcpy(dst + off, scratch.byte_rans.data(), scratch.byte_rans.size());
        off += scratch.byte_rans.size();
        if (b_tail > 0) std::memcpy(dst + off, src + n_b32, b_tail);
    } else if (best_mode == MODE_ROL1_DUAL_RANS) {
        out_mode = MODE_ROL1_DUAL_RANS;
        out.resize(best_sz);
        uint8_t* dst = out.data();
        store_u32(dst, static_cast<uint32_t>(scratch.hi_rans.size()));
        store_u32(dst + 4, static_cast<uint32_t>(scratch.lo_rans.size()));
        size_t off = 8;
        std::memcpy(dst + off, scratch.hi_rans.data(), scratch.hi_rans.size());
        off += scratch.hi_rans.size();
        std::memcpy(dst + off, scratch.lo_rans.data(), scratch.lo_rans.size());
        off += scratch.lo_rans.size();
        if (tail_bytes > 0) std::memcpy(dst + off, src + n_elems * 2u, tail_bytes);
    } else {
        out_mode = MODE_ROL1_HI_RANS;
        out.resize(best_sz);
        uint8_t* dst = out.data();
        store_u32(dst, static_cast<uint32_t>(scratch.hi_rans.size()));
        size_t off = 4;
        std::memcpy(dst + off, scratch.hi_rans.data(), scratch.hi_rans.size());
        off += scratch.hi_rans.size();
        std::memcpy(dst + off, lo_buf, n_elems);
        off += n_elems;
        if (tail_bytes > 0) std::memcpy(dst + off, src + n_elems * 2u, tail_bytes);
    }
}

inline bool decompress_block(const uint8_t* src, uint32_t comp_size,
                             uint8_t mode, uint8_t* dst, uint32_t orig_size,
                             std::vector<uint8_t>& hi_tmp, std::vector<uint8_t>& lo_tmp) noexcept {
    if (mode == MODE_RAW) {
        if (comp_size != orig_size) return false;
        if (orig_size > 0) std::memcpy(dst, src, orig_size);
        return true;
    }
    if (mode == MODE_ZERO) {
        if (orig_size > 0) std::memset(dst, 0, orig_size);
        return true;
    }

    uint32_t n_elems = (orig_size / 64u) * 32u;
    uint32_t tail_bytes = orig_size - n_elems * 2u;

    if (mode == MODE_ROL1_HI_RANS) {
        if (comp_size < 4) return false;
        uint32_t hi_len = load_u32(src);
        if (4u + hi_len + n_elems + tail_bytes != comp_size) return false;
        const uint8_t* hi_rans = src + 4;
        const uint8_t* lo_raw  = hi_rans + hi_len;
        if (!rans32_decode_fused_rol1(hi_rans, hi_len, lo_raw, dst, n_elems)) return false;
        if (tail_bytes > 0) std::memcpy(dst + n_elems * 2u, lo_raw + n_elems, tail_bytes);
        return true;
    }

    if (mode == MODE_BYTE_RANS) {
        uint32_t n_b32 = (orig_size / 32u) * 32u;
        uint32_t b_tail = orig_size - n_b32;
        if (comp_size < 4) return false;
        uint32_t b_len = load_u32(src);
        if (4u + b_len + b_tail != comp_size) return false;
        const uint8_t* b_rans = src + 4;
        if (!rans32_decode_bytes(b_rans, b_len, dst, n_b32)) return false;
        if (b_tail > 0) std::memcpy(dst + n_b32, b_rans + b_len, b_tail);
        return true;
    }

    if (mode == MODE_ROL1_DUAL_RANS) {
        if (comp_size < 8) return false;
        uint32_t hi_len = load_u32(src);
        uint32_t lo_len = load_u32(src + 4);
        if (8u + hi_len + lo_len + tail_bytes != comp_size) return false;
        if (hi_tmp.size() < n_elems) hi_tmp.resize(n_elems);
        if (lo_tmp.size() < n_elems) lo_tmp.resize(n_elems);
        const uint8_t* hi_rans = src + 8;
        const uint8_t* lo_rans = hi_rans + hi_len;
        if (!rans32_decode_bytes(hi_rans, hi_len, hi_tmp.data(), n_elems)) return false;
        if (!rans32_decode_bytes(lo_rans, lo_len, lo_tmp.data(), n_elems)) return false;
        ror1_interleave_u16(hi_tmp.data(), lo_tmp.data(), dst, n_elems);
        if (tail_bytes > 0) std::memcpy(dst + n_elems * 2u, lo_rans + lo_len, tail_bytes);
        return true;
    }
    return false;
}

inline uint64_t detect_safetensors_header(const uint8_t* data, size_t size) noexcept {
    if (size < 16) return 0;
    uint64_t hdr_len = load_u64(data);
    if (hdr_len >= 2 && hdr_len <= (16ULL << 20) && 8ULL + hdr_len <= size && data[8] == '{') {
        return 8ULL + hdr_len;
    }
    return 0;
}

inline std::vector<uint8_t> compress(const uint8_t* data, size_t size,
                                     CompressOptions opts = {}) {
    uint64_t hdr_pass = detect_safetensors_header(data, size);
    const uint8_t* payload = data + hdr_pass;
    size_t payload_sz = size - static_cast<size_t>(hdr_pass);
    uint32_t num_blocks = static_cast<uint32_t>((payload_sz + BLOCK_SIZE - 1) / BLOCK_SIZE);

    size_t idx_off  = 32 + static_cast<size_t>(hdr_pass);
    size_t data_off = idx_off + static_cast<size_t>(num_blocks) * 16;

    int n_threads = std::max(1, opts.threads);
    if (num_blocks <= 1 || n_threads == 1) {
        // Zero-copy single-buffer streaming path (avoids 2x allocation & copy!)
        std::vector<uint8_t> out;
        out.reserve(data_off + payload_sz);
        out.resize(data_off);
        std::memcpy(out.data(), MAGIC, 4);
        store_u32(out.data() + 4, FORMAT_VERSION);
        store_u64(out.data() + 8, static_cast<uint64_t>(size));
        store_u64(out.data() + 16, hdr_pass);
        store_u32(out.data() + 24, BLOCK_SIZE);
        store_u32(out.data() + 28, num_blocks);
        if (hdr_pass > 0) std::memcpy(out.data() + 32, data, static_cast<size_t>(hdr_pass));

        EncodeScratch scratch;
        std::vector<uint8_t> blk_tmp;
        blk_tmp.reserve(BLOCK_SIZE);
        for (uint32_t b = 0; b < num_blocks; ++b) {
            size_t off = static_cast<size_t>(b) * BLOCK_SIZE;
            uint32_t bsz = static_cast<uint32_t>(std::min<size_t>(BLOCK_SIZE, payload_sz - off));
            uint8_t mode = MODE_RAW;
            compress_block(payload + off, bsz, opts.enable_dual_ans, scratch, blk_tmp, mode);
            uint64_t cur = out.size();
            uint32_t csz = static_cast<uint32_t>(blk_tmp.size());
            if (csz > 0) out.insert(out.end(), blk_tmp.begin(), blk_tmp.end());
            uint8_t* entry = out.data() + idx_off + static_cast<size_t>(b) * 16;
            store_u64(entry, cur);
            store_u32(entry + 8, csz);
            store_u32(entry + 12, (bsz & 0x0FFFFFFFu) | (static_cast<uint32_t>(mode) << 28));
        }
        return out;
    }

    std::vector<std::vector<uint8_t>> blk_data(num_blocks);
    std::vector<uint8_t> blk_mode(num_blocks, MODE_RAW);
    int actual_t = std::min<int>(n_threads, static_cast<int>(num_blocks));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(actual_t));
    for (int t = 0; t < actual_t; ++t) {
        workers.emplace_back([&, t, actual_t]() {
            EncodeScratch scratch;
            for (uint32_t b = static_cast<uint32_t>(t); b < num_blocks; b += static_cast<uint32_t>(actual_t)) {
                size_t off = static_cast<size_t>(b) * BLOCK_SIZE;
                uint32_t bsz = static_cast<uint32_t>(std::min<size_t>(BLOCK_SIZE, payload_sz - off));
                compress_block(payload + off, bsz, opts.enable_dual_ans, scratch, blk_data[b], blk_mode[b]);
            }
        });
    }
    for (auto& w : workers) w.join();

    size_t total_comp = 0;
    for (uint32_t b = 0; b < num_blocks; ++b) total_comp += blk_data[b].size();

    std::vector<uint8_t> out(data_off + total_comp);
    std::memcpy(out.data(), MAGIC, 4);
    store_u32(out.data() + 4, FORMAT_VERSION);
    store_u64(out.data() + 8, static_cast<uint64_t>(size));
    store_u64(out.data() + 16, hdr_pass);
    store_u32(out.data() + 24, BLOCK_SIZE);
    store_u32(out.data() + 28, num_blocks);
    if (hdr_pass > 0) std::memcpy(out.data() + 32, data, static_cast<size_t>(hdr_pass));

    uint64_t cur = data_off;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        size_t off = static_cast<size_t>(b) * BLOCK_SIZE;
        uint32_t bsz = static_cast<uint32_t>(std::min<size_t>(BLOCK_SIZE, payload_sz - off));
        uint32_t csz = static_cast<uint32_t>(blk_data[b].size());
        uint8_t* entry = out.data() + idx_off + static_cast<size_t>(b) * 16;
        store_u64(entry, cur);
        store_u32(entry + 8, csz);
        store_u32(entry + 12, (bsz & 0x0FFFFFFFu) | (static_cast<uint32_t>(blk_mode[b]) << 28));
        if (csz > 0) std::memcpy(out.data() + cur, blk_data[b].data(), csz);
        cur += csz;
    }
    return out;
}

inline uint64_t decompressed_size(const uint8_t* comp, size_t comp_size) noexcept {
    if (comp_size < 32 || std::memcmp(comp, MAGIC, 4) != 0) return 0;
    return load_u64(comp + 8);
}

inline bool decompress_into(const uint8_t* comp, size_t comp_size,
                            uint8_t* dst, size_t dst_size, int threads = 1) noexcept {
    if (comp_size < 32 || std::memcmp(comp, MAGIC, 4) != 0) return false;
    if (load_u32(comp + 4) != FORMAT_VERSION) return false;

    uint64_t orig_size  = load_u64(comp + 8);
    uint64_t hdr_pass   = load_u64(comp + 16);
    uint32_t blk_sz     = load_u32(comp + 24);
    uint32_t num_blocks = load_u32(comp + 28);
    if (orig_size != dst_size || hdr_pass > orig_size) return false;

    size_t idx_off = 32 + static_cast<size_t>(hdr_pass);
    size_t idx_end = idx_off + static_cast<size_t>(num_blocks) * 16;
    if (idx_end > comp_size) return false;

    if (hdr_pass > 0) std::memcpy(dst, comp + 32, static_cast<size_t>(hdr_pass));
    uint8_t* payload_dst = dst + hdr_pass;

    auto decode_one = [&](uint32_t b, std::vector<uint8_t>& hi_tmp, std::vector<uint8_t>& lo_tmp) -> bool {
        const uint8_t* entry = comp + idx_off + static_cast<size_t>(b) * 16;
        uint64_t boff = load_u64(entry);
        uint32_t csz  = load_u32(entry + 8);
        uint32_t meta = load_u32(entry + 12);
        uint32_t bsz  = meta & 0x0FFFFFFFu;
        uint8_t  mode = static_cast<uint8_t>(meta >> 28);
        size_t dst_off = static_cast<size_t>(b) * blk_sz;
        if (boff + csz > comp_size || hdr_pass + dst_off + bsz > dst_size) return false;
        return decompress_block(comp + boff, csz, mode, payload_dst + dst_off, bsz, hi_tmp, lo_tmp);
    };

    int n_threads = std::max(1, threads);
    if (num_blocks <= 1 || n_threads == 1) {
        std::vector<uint8_t> hi_tmp, lo_tmp;
        for (uint32_t b = 0; b < num_blocks; ++b) {
            if (!decode_one(b, hi_tmp, lo_tmp)) return false;
        }
        return true;
    }

    int actual_t = std::min<int>(n_threads, static_cast<int>(num_blocks));
    std::vector<uint8_t> ok_flags(static_cast<size_t>(actual_t), 1);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(actual_t));
    for (int t = 0; t < actual_t; ++t) {
        workers.emplace_back([&, t, actual_t]() {
            std::vector<uint8_t> hi_tmp, lo_tmp;
            for (uint32_t b = static_cast<uint32_t>(t); b < num_blocks; b += static_cast<uint32_t>(actual_t)) {
                if (!decode_one(b, hi_tmp, lo_tmp)) {
                    ok_flags[static_cast<size_t>(t)] = 0;
                    return;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    for (uint8_t f : ok_flags) if (!f) return false;
    return true;
}

} // namespace tensorzip
