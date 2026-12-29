// ============================================================================
// TensorZip v2.0 — SOTA Head-to-Head Benchmark
// Compares on identical 256 KB blocks & live system libzstd.so.1:
//   1. std::memcpy roofline (DRAM + 4 MB L3-hot)
//   2. ROL1 + zstd -1 (hi-byte zstd -1, lo-byte raw — isolates ROL1 vs rANS!)
//   3. ROL1 + zstd -3 (hi-byte zstd -3, lo-byte raw — isolates ROL1 vs rANS!)
//   4. ZipNN-eq (ROL1 + 4-way interleaved canonical Huffman on hi-byte, lo raw)
// ============================================================================
#include "tensorzip.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <queue>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static uint64_t fnv64(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

static void trash_cache() {
    std::vector<uint8_t> t(24 << 20, 0xA5);
    volatile uint64_t s = 0;
    for (size_t i = 0; i < t.size(); i += 64) { t[i] ^= 1; s = s + t[i]; }
    (void)s;
}

// ----------------------------------------------------------------------------
// Dynamic libzstd.so.1 loader
// ----------------------------------------------------------------------------
struct ZstdAPI {
    void* handle = nullptr;
    void* (*createCCtx)() = nullptr;
    size_t (*freeCCtx)(void*) = nullptr;
    size_t (*compressCCtx)(void*, void*, size_t, const void*, size_t, int) = nullptr;
    void* (*createDCtx)() = nullptr;
    size_t (*freeDCtx)(void*) = nullptr;
    size_t (*decompressDCtx)(void*, void*, size_t, const void*, size_t) = nullptr;
    size_t (*compressBound)(size_t) = nullptr;
    unsigned (*isError)(size_t) = nullptr;

    bool load() {
        handle = dlopen("libzstd.so.1", RTLD_NOW);
        if (!handle) return false;
        createCCtx     = reinterpret_cast<decltype(createCCtx)>(dlsym(handle, "ZSTD_createCCtx"));
        freeCCtx       = reinterpret_cast<decltype(freeCCtx)>(dlsym(handle, "ZSTD_freeCCtx"));
        compressCCtx   = reinterpret_cast<decltype(compressCCtx)>(dlsym(handle, "ZSTD_compressCCtx"));
        createDCtx     = reinterpret_cast<decltype(createDCtx)>(dlsym(handle, "ZSTD_createDCtx"));
        freeDCtx       = reinterpret_cast<decltype(freeDCtx)>(dlsym(handle, "ZSTD_freeDCtx"));
        decompressDCtx = reinterpret_cast<decltype(decompressDCtx)>(dlsym(handle, "ZSTD_decompressDCtx"));
        compressBound  = reinterpret_cast<decltype(compressBound)>(dlsym(handle, "ZSTD_compressBound"));
        isError        = reinterpret_cast<decltype(isError)>(dlsym(handle, "ZSTD_isError"));
        return createCCtx && compressCCtx && createDCtx && decompressDCtx && compressBound && isError;
    }
};

// ----------------------------------------------------------------------------
// Faithful ZipNN-eq: ROL1 + 11-bit-capped Canonical Huffman (4-way interleaved)
// on hi-byte + raw lo-byte (256 KB blocks)
// ----------------------------------------------------------------------------
static constexpr int HUFF_MAX_BITS = 11;
static constexpr int HUFF_LUT_SIZE = 1 << HUFF_MAX_BITS;

struct HuffCode { uint16_t code; uint8_t len; };

static void build_canonical_huff(const uint32_t hist[256], uint8_t lens[256], HuffCode enc[256]) {
    std::memset(lens, 0, 256);
    std::memset(enc, 0, 256 * sizeof(HuffCode));

    struct Node { uint64_t freq; int sym; int l, r; };
    std::vector<Node> nodes;
    nodes.reserve(512);
    struct Cmp { bool operator()(const std::pair<uint64_t,int>& a, const std::pair<uint64_t,int>& b) const { return a.first > b.first; } };
    std::priority_queue<std::pair<uint64_t,int>, std::vector<std::pair<uint64_t,int>>, Cmp> pq;

    int nz = 0, last_s = 0;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] > 0) {
            int idx = static_cast<int>(nodes.size());
            nodes.push_back({hist[s], s, -1, -1});
            pq.push({hist[s], idx});
            ++nz; last_s = s;
        }
    }
    if (nz == 0) return;
    if (nz == 1) {
        lens[last_s] = 1;
        enc[last_s] = {0, 1};
        return;
    }
    while (pq.size() > 1) {
        auto a = pq.top(); pq.pop();
        auto b = pq.top(); pq.pop();
        int idx = static_cast<int>(nodes.size());
        nodes.push_back({a.first + b.first, -1, a.second, b.second});
        pq.push({a.first + b.first, idx});
    }
    // BFS depths
    std::vector<std::pair<int,int>> stk = {{pq.top().second, 0}};
    while (!stk.empty()) {
        auto [u, d] = stk.back(); stk.pop_back();
        if (nodes[u].sym >= 0) {
            lens[nodes[u].sym] = static_cast<uint8_t>(std::min(d, HUFF_MAX_BITS));
        } else {
            stk.push_back({nodes[u].l, d + 1});
            stk.push_back({nodes[u].r, d + 1});
        }
    }
    // Kraft inequality fix if capped at HUFF_MAX_BITS
    int kraft = 0;
    for (int s = 0; s < 256; ++s) if (lens[s] > 0) kraft += 1 << (HUFF_MAX_BITS - lens[s]);
    while (kraft > HUFF_LUT_SIZE) {
        int best = -1;
        for (int s = 0; s < 256; ++s) {
            if (lens[s] > 0 && lens[s] < HUFF_MAX_BITS) {
                if (best < 0 || lens[s] > lens[best]) best = s;
            }
        }
        if (best < 0) break;
        kraft -= 1 << (HUFF_MAX_BITS - lens[best]);
        lens[best]++;
        kraft += 1 << (HUFF_MAX_BITS - lens[best]);
    }
    while (kraft < HUFF_LUT_SIZE) {
        int best = -1;
        for (int s = 0; s < 256; ++s) {
            if (lens[s] > 1) {
                int add = 1 << (HUFF_MAX_BITS - lens[s]);
                if (kraft + add <= HUFF_LUT_SIZE) {
                    if (best < 0 || hist[s] > hist[best]) best = s;
                }
            }
        }
        if (best < 0) break;
        kraft += 1 << (HUFF_MAX_BITS - lens[best]);
        lens[best]--;
    }

    // Assign canonical codes
    uint32_t bl_count[HUFF_MAX_BITS + 1] = {};
    for (int s = 0; s < 256; ++s) if (lens[s] > 0) bl_count[lens[s]]++;
    uint32_t next_code[HUFF_MAX_BITS + 1] = {};
    uint32_t code = 0;
    for (int b = 1; b <= HUFF_MAX_BITS; ++b) {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    for (int s = 0; s < 256; ++s) {
        if (lens[s] > 0) {
            enc[s] = {static_cast<uint16_t>(next_code[lens[s]]++), lens[s]};
        }
    }
}

static void build_huff_lut(const uint8_t lens[256], uint16_t lut[HUFF_LUT_SIZE]) {
    uint32_t bl_count[HUFF_MAX_BITS + 1] = {};
    for (int s = 0; s < 256; ++s) if (lens[s] > 0) bl_count[lens[s]]++;
    uint32_t next_code[HUFF_MAX_BITS + 1] = {};
    uint32_t code = 0;
    for (int b = 1; b <= HUFF_MAX_BITS; ++b) {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    for (int s = 0; s < 256; ++s) {
        int l = lens[s];
        if (l == 0) continue;
        uint32_t c = next_code[l]++;
        uint32_t shift = HUFF_MAX_BITS - l;
        uint32_t base = c << shift;
        uint32_t rep  = 1u << shift;
        uint16_t entry = static_cast<uint16_t>((static_cast<uint32_t>(s) << 8) | static_cast<uint32_t>(l));
        for (uint32_t j = 0; j < rep; ++j) lut[base + j] = entry;
    }
}

struct HuffBlock {
    uint32_t orig_size;
    uint32_t n_elems;
    uint8_t  raw_mode;
    uint8_t  lens[256];
    uint32_t stream_len[4];
    std::vector<uint8_t> payload; // 4 huff streams + lo_raw + tail (or raw if raw_mode)
};

static void zipnn_compress_block(const uint8_t* src, uint32_t orig_size,
                                 std::vector<uint8_t>& hi_buf, std::vector<uint8_t>& lo_buf,
                                 HuffBlock& out) {
    out.orig_size = orig_size;
    out.n_elems = (orig_size / 64u) * 32u;
    uint32_t tail = orig_size - out.n_elems * 2u;
    if (out.n_elems < 64) {
        out.raw_mode = 1;
        out.payload.assign(src, src + orig_size);
        return;
    }
    tensorzip::rol1_deinterleave_u16(src, hi_buf.data(), lo_buf.data(), out.n_elems);
    uint32_t hist[256];
    tensorzip::histogram_u8_fast(hi_buf.data(), out.n_elems, hist);
    HuffCode enc[256];
    build_canonical_huff(hist, out.lens, enc);

    std::vector<uint8_t> st[4];
    uint32_t q = out.n_elems / 4;
    for (int k = 0; k < 4; ++k) {
        st[k].reserve(q + 16);
        uint64_t bitbuf = 0;
        int nbits = 0;
        const uint8_t* p = hi_buf.data() + k * q;
        for (uint32_t i = 0; i < q; ++i) {
            HuffCode hc = enc[p[i]];
            bitbuf = (bitbuf << hc.len) | hc.code;
            nbits += hc.len;
            while (nbits >= 8) {
                nbits -= 8;
                st[k].push_back(static_cast<uint8_t>(bitbuf >> nbits));
            }
        }
        if (nbits > 0) st[k].push_back(static_cast<uint8_t>(bitbuf << (8 - nbits)));
        // 8-byte safety pad for fast 64-bit refills
        for (int z = 0; z < 8; ++z) st[k].push_back(0);
        out.stream_len[k] = static_cast<uint32_t>(st[k].size());
    }
    size_t huff_bytes = 256 + 16 + st[0].size() + st[1].size() + st[2].size() + st[3].size();
    if (huff_bytes + out.n_elems + tail >= orig_size) {
        out.raw_mode = 1;
        out.payload.assign(src, src + orig_size);
        return;
    }
    out.raw_mode = 0;
    out.payload.resize(st[0].size() + st[1].size() + st[2].size() + st[3].size() + out.n_elems + tail);
    size_t off = 0;
    for (int k = 0; k < 4; ++k) {
        std::memcpy(out.payload.data() + off, st[k].data(), st[k].size());
        off += st[k].size();
    }
    std::memcpy(out.payload.data() + off, lo_buf.data(), out.n_elems);
    off += out.n_elems;
    if (tail > 0) std::memcpy(out.payload.data() + off, src + out.n_elems * 2u, tail);
}

static void zipnn_decompress_block(const HuffBlock& blk, uint8_t* dst, std::vector<uint8_t>& hi_tmp) {
    if (blk.raw_mode) {
        std::memcpy(dst, blk.payload.data(), blk.orig_size);
        return;
    }
    uint16_t lut[HUFF_LUT_SIZE];
    build_huff_lut(blk.lens, lut);

    uint32_t q = blk.n_elems / 4;
    const uint8_t* p0 = blk.payload.data();
    const uint8_t* p1 = p0 + blk.stream_len[0];
    const uint8_t* p2 = p1 + blk.stream_len[1];
    const uint8_t* p3 = p2 + blk.stream_len[2];
    const uint8_t* lo_raw = p3 + blk.stream_len[3];

    uint64_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    auto refill = [](uint64_t& b, int& nb, const uint8_t*& p) {
        while (nb <= 56) { b = (b << 8) | *p++; nb += 8; }
    };
    refill(b0, n0, p0); refill(b1, n1, p1); refill(b2, n2, p2); refill(b3, n3, p3);

    uint8_t* o0 = hi_tmp.data();
    uint8_t* o1 = o0 + q;
    uint8_t* o2 = o1 + q;
    uint8_t* o3 = o2 + q;
    for (uint32_t i = 0; i < q; ++i) {
        if (n0 < HUFF_MAX_BITS) refill(b0, n0, p0);
        if (n1 < HUFF_MAX_BITS) refill(b1, n1, p1);
        if (n2 < HUFF_MAX_BITS) refill(b2, n2, p2);
        if (n3 < HUFF_MAX_BITS) refill(b3, n3, p3);
        uint16_t e0 = lut[(b0 >> (n0 - HUFF_MAX_BITS)) & (HUFF_LUT_SIZE - 1)];
        uint16_t e1 = lut[(b1 >> (n1 - HUFF_MAX_BITS)) & (HUFF_LUT_SIZE - 1)];
        uint16_t e2 = lut[(b2 >> (n2 - HUFF_MAX_BITS)) & (HUFF_LUT_SIZE - 1)];
        uint16_t e3 = lut[(b3 >> (n3 - HUFF_MAX_BITS)) & (HUFF_LUT_SIZE - 1)];
        o0[i] = static_cast<uint8_t>(e0 >> 8); n0 -= (e0 & 0xFF);
        o1[i] = static_cast<uint8_t>(e1 >> 8); n1 -= (e1 & 0xFF);
        o2[i] = static_cast<uint8_t>(e2 >> 8); n2 -= (e2 & 0xFF);
        o3[i] = static_cast<uint8_t>(e3 >> 8); n3 -= (e3 & 0xFF);
    }
    tensorzip::ror1_interleave_u16(hi_tmp.data(), lo_raw, dst, blk.n_elems);
    uint32_t tail = blk.orig_size - blk.n_elems * 2u;
    if (tail > 0) std::memcpy(dst + blk.n_elems * 2u, lo_raw + blk.n_elems, tail);
}

// ----------------------------------------------------------------------------
// ROL1 + zstd -L (hi-byte zstd -L, lo-byte raw, 256 KB blocks)
// ----------------------------------------------------------------------------
struct RolZstdBlock {
    uint32_t orig_size;
    uint32_t n_elems;
    uint8_t  raw_mode;
    uint32_t hi_comp_sz;
    std::vector<uint8_t> payload; // zstd(hi) + raw(lo) + tail
};

static void run_rol1_zstd(const ZstdAPI& zapi, int level,
                          std::vector<uint8_t>& raw_v, size_t fsize, uint64_t raw_h,
                          double mc_dram, bool free_raw) {
    const uint8_t* raw = raw_v.data();
    uint64_t hdr = tensorzip::detect_safetensors_header(raw, fsize);
    const uint8_t* payload = raw + hdr;
    size_t psz = fsize - hdr;
    size_t nb = (psz + tensorzip::BLOCK_SIZE - 1) / tensorzip::BLOCK_SIZE;

    std::vector<RolZstdBlock> blks(nb);
    std::vector<uint8_t> hi_buf(tensorzip::BLOCK_SIZE / 2), lo_buf(tensorzip::BLOCK_SIZE / 2);
    size_t zbound = zapi.compressBound(tensorzip::BLOCK_SIZE / 2);
    std::vector<uint8_t> ztmp(zbound);
    void* cctx = zapi.createCCtx();

    double t0 = now_s();
    size_t total_comp = hdr + nb * 12;
    for (size_t b = 0; b < nb; ++b) {
        size_t off = b * tensorzip::BLOCK_SIZE;
        uint32_t bsz = static_cast<uint32_t>(std::min<size_t>(tensorzip::BLOCK_SIZE, psz - off));
        uint32_t ne = (bsz / 64u) * 32u;
        uint32_t tail = bsz - ne * 2u;
        blks[b].orig_size = bsz;
        blks[b].n_elems = ne;
        if (ne < 64) {
            blks[b].raw_mode = 1;
            blks[b].payload.assign(payload + off, payload + off + bsz);
            total_comp += bsz;
            continue;
        }
        tensorzip::rol1_deinterleave_u16(payload + off, hi_buf.data(), lo_buf.data(), ne);
        size_t zsz = zapi.compressCCtx(cctx, ztmp.data(), zbound, hi_buf.data(), ne, level);
        if (zapi.isError(zsz) || zsz + ne + tail >= bsz) {
            blks[b].raw_mode = 1;
            blks[b].payload.assign(payload + off, payload + off + bsz);
            total_comp += bsz;
        } else {
            blks[b].raw_mode = 0;
            blks[b].hi_comp_sz = static_cast<uint32_t>(zsz);
            blks[b].payload.resize(zsz + ne + tail);
            std::memcpy(blks[b].payload.data(), ztmp.data(), zsz);
            std::memcpy(blks[b].payload.data() + zsz, lo_buf.data(), ne);
            if (tail > 0) std::memcpy(blks[b].payload.data() + zsz + ne, payload + off + ne * 2u, tail);
            total_comp += blks[b].payload.size();
        }
    }
    double comp_t = now_s() - t0;
    zapi.freeCCtx(cctx);
    std::vector<uint8_t> hdr_copy(raw, raw + hdr);
    if (free_raw) { raw_v.clear(); raw_v.shrink_to_fit(); }

    std::vector<uint8_t> out(fsize);
    auto decode_all = [&](int threads) {
        if (hdr > 0) std::memcpy(out.data(), hdr_copy.data(), hdr);
        auto worker = [&](int tid, int nt) {
            void* dctx = zapi.createDCtx();
            std::vector<uint8_t> htmp(tensorzip::BLOCK_SIZE / 2);
            for (size_t b = tid; b < nb; b += nt) {
                uint8_t* dst = out.data() + hdr + b * tensorzip::BLOCK_SIZE;
                if (blks[b].raw_mode) {
                    std::memcpy(dst, blks[b].payload.data(), blks[b].orig_size);
                } else {
                    zapi.decompressDCtx(dctx, htmp.data(), blks[b].n_elems,
                                        blks[b].payload.data(), blks[b].hi_comp_sz);
                    const uint8_t* lo = blks[b].payload.data() + blks[b].hi_comp_sz;
                    tensorzip::ror1_interleave_u16(htmp.data(), lo, dst, blks[b].n_elems);
                    uint32_t tail = blks[b].orig_size - blks[b].n_elems * 2u;
                    if (tail > 0) std::memcpy(dst + blks[b].n_elems * 2u, lo + blks[b].n_elems, tail);
                }
            }
            zapi.freeDCtx(dctx);
        };
        if (threads == 1) worker(0, 1);
        else {
            std::thread t1(worker, 0, 2), t2(worker, 1, 2);
            t1.join(); t2.join();
        }
    };

    trash_cache();
    t0 = now_s(); decode_all(1); double cold_1c = (fsize / 1e9) / (now_s() - t0);
    uint64_t out_h = fnv64(out.data(), fsize);
    double best_1c = 1e9;
    for (int r = 0; r < 3; ++r) { t0 = now_s(); decode_all(1); best_1c = std::min(best_1c, now_s() - t0); }
    double best_2c = 1e9;
    for (int r = 0; r < 3; ++r) { t0 = now_s(); decode_all(2); best_2c = std::min(best_2c, now_s() - t0); }

    double ratio = static_cast<double>(fsize) / static_cast<double>(total_comp);
    double w1c = (fsize / 1e9) / best_1c;
    double w2c = (fsize / 1e9) / best_2c;
    std::printf("  %-26s | ratio=%.4fx | comp1T=%6.1f MB/s | 1C Warm=%.3f GB/s (%.1f%% mc) | 1C Cold=%.3f | 2C=%.3f | %s\n",
                (std::string("ROL1 + zstd -") + std::to_string(level) + " (hi-only)").c_str(),
                ratio, (fsize / 1e6) / comp_t, w1c, 100.0 * w1c / mc_dram, cold_1c, w2c,
                (out_h == raw_h) ? "PASS" : "FAIL");
}

static void run_zipnn_eq(std::vector<uint8_t>& raw_v, size_t fsize, uint64_t raw_h, double mc_dram, bool free_raw) {
    const uint8_t* raw = raw_v.data();
    uint64_t hdr = tensorzip::detect_safetensors_header(raw, fsize);
    const uint8_t* payload = raw + hdr;
    size_t psz = fsize - hdr;
    size_t nb = (psz + tensorzip::BLOCK_SIZE - 1) / tensorzip::BLOCK_SIZE;

    std::vector<HuffBlock> blks(nb);
    std::vector<uint8_t> hi_buf(tensorzip::BLOCK_SIZE / 2), lo_buf(tensorzip::BLOCK_SIZE / 2);

    double t0 = now_s();
    size_t total_comp = hdr + nb * 12;
    for (size_t b = 0; b < nb; ++b) {
        size_t off = b * tensorzip::BLOCK_SIZE;
        uint32_t bsz = static_cast<uint32_t>(std::min<size_t>(tensorzip::BLOCK_SIZE, psz - off));
        zipnn_compress_block(payload + off, bsz, hi_buf, lo_buf, blks[b]);
        total_comp += blks[b].payload.size() + (blks[b].raw_mode ? 0 : (256 + 16));
    }
    double comp_t = now_s() - t0;
    std::vector<uint8_t> hdr_copy(raw, raw + hdr);
    if (free_raw) { raw_v.clear(); raw_v.shrink_to_fit(); }

    std::vector<uint8_t> out(fsize);
    auto decode_all = [&](int threads) {
        if (hdr > 0) std::memcpy(out.data(), hdr_copy.data(), hdr);
        auto worker = [&](int tid, int nt) {
            std::vector<uint8_t> htmp(tensorzip::BLOCK_SIZE / 2);
            for (size_t b = tid; b < nb; b += nt) {
                zipnn_decompress_block(blks[b], out.data() + hdr + b * tensorzip::BLOCK_SIZE, htmp);
            }
        };
        if (threads == 1) worker(0, 1);
        else {
            std::thread t1(worker, 0, 2), t2(worker, 1, 2);
            t1.join(); t2.join();
        }
    };

    trash_cache();
    t0 = now_s(); decode_all(1); double cold_1c = (fsize / 1e9) / (now_s() - t0);
    uint64_t out_h = fnv64(out.data(), fsize);
    double best_1c = 1e9;
    for (int r = 0; r < 3; ++r) { t0 = now_s(); decode_all(1); best_1c = std::min(best_1c, now_s() - t0); }
    double best_2c = 1e9;
    for (int r = 0; r < 3; ++r) { t0 = now_s(); decode_all(2); best_2c = std::min(best_2c, now_s() - t0); }

    double ratio = static_cast<double>(fsize) / static_cast<double>(total_comp);
    double w1c = (fsize / 1e9) / best_1c;
    double w2c = (fsize / 1e9) / best_2c;
    std::printf("  %-26s | ratio=%.4fx | comp1T=%6.1f MB/s | 1C Warm=%.3f GB/s (%.1f%% mc) | 1C Cold=%.3f | 2C=%.3f | %s\n",
                "ZipNN-eq (ROL1+4w-Huff)", ratio, (fsize / 1e6) / comp_t, w1c, 100.0 * w1c / mc_dram, cold_1c, w2c,
                (out_h == raw_h) ? "PASS" : "FAIL");
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <file.safetensors>\n", argv[0]); return 1; }
    ZstdAPI zapi;
    if (!zapi.load()) { std::fprintf(stderr, "Failed to load libzstd.so.1\n"); return 2; }

    std::ifstream ifs(argv[1], std::ios::binary | std::ios::ate);
    size_t fsize = ifs.tellg(); ifs.seekg(0);
    std::vector<uint8_t> raw(fsize);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsize));
    uint64_t raw_h = fnv64(raw.data(), fsize);

    // Measure memcpy DRAM roofline (256 MB) right before benchmarks
    double mc_dram = 0.0;
    {
        size_t msz = std::min<size_t>(fsize, 128ULL << 20);
        std::vector<uint8_t> dst(msz);
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            double t0 = now_s();
            std::memcpy(dst.data(), raw.data(), msz);
            best = std::min(best, now_s() - t0);
        }
        mc_dram = (msz / 1e9) / best;
    }

    std::printf("============================================================================================================\n");
    std::printf("SOTA HEAD-TO-HEAD: %s (%.2f MB) | Measured 1C memcpy DRAM=%.3f GB/s\n", argv[1], fsize / 1e6, mc_dram);
    std::printf("============================================================================================================\n");

    std::string mode = (argc >= 3) ? argv[2] : "all";
    bool free_raw = (mode != "all");

    if (mode == "all" || mode == "tz") {
        double t0 = now_s();
        auto comp = tensorzip::compress(raw.data(), fsize, {1, true});
        double comp_t = now_s() - t0;
        if (free_raw) { raw.clear(); raw.shrink_to_fit(); }
        std::vector<uint8_t> out(fsize);
        trash_cache();
        t0 = now_s(); tensorzip::decompress_into(comp.data(), comp.size(), out.data(), fsize, 1);
        double cold_1c = (fsize / 1e9) / (now_s() - t0);
        uint64_t out_h = fnv64(out.data(), fsize);
        double best_1c = 1e9;
        for (int r = 0; r < 3; ++r) { t0 = now_s(); tensorzip::decompress_into(comp.data(), comp.size(), out.data(), fsize, 1); best_1c = std::min(best_1c, now_s() - t0); }
        double best_2c = 1e9;
        for (int r = 0; r < 3; ++r) { t0 = now_s(); tensorzip::decompress_into(comp.data(), comp.size(), out.data(), fsize, 2); best_2c = std::min(best_2c, now_s() - t0); }
        double w1c = (fsize / 1e9) / best_1c;
        double w2c = (fsize / 1e9) / best_2c;
        std::printf("  %-26s | ratio=%.4fx | comp1T=%6.1f MB/s | 1C Warm=%.3f GB/s (%.1f%% mc) | 1C Cold=%.3f | 2C=%.3f | %s\n",
                    "TensorZip v2 (AVX-512)", static_cast<double>(fsize) / comp.size(),
                    (fsize / 1e6) / comp_t, w1c, 100.0 * w1c / mc_dram, cold_1c, w2c,
                    (out_h == raw_h) ? "PASS" : "FAIL");
    }
    if (mode == "all" || mode == "z1")    run_rol1_zstd(zapi, 1, raw, fsize, raw_h, mc_dram, free_raw);
    if (mode == "all" || mode == "z3")    run_rol1_zstd(zapi, 3, raw, fsize, raw_h, mc_dram, free_raw);
    if (mode == "all" || mode == "zipnn") run_zipnn_eq(raw, fsize, raw_h, mc_dram, free_raw);

    return 0;
}
