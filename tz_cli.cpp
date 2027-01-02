// ============================================================================
// TensorZip v3.0 — Standalone CLI & C ABI Shared Library (for Python / PyTorch)
// ============================================================================
#include "tensorzip.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <time.h>

[[maybe_unused]] static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

extern "C" {

const char* tz_version() {
    return "3.0.0";
}

const char* tz_simd_name() {
    return TENSORZIP_SIMD_NAME;
}

uint64_t tz_decompressed_size(const uint8_t* comp, size_t comp_size) {
    return tensorzip::decompressed_size(comp, comp_size);
}

size_t tz_compress_alloc(const uint8_t* src, size_t src_size, int threads, uint8_t** out_ptr) {
    auto v = tensorzip::compress(src, src_size, {threads, true});
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(v.size()));
    if (!buf) return 0;
    std::memcpy(buf, v.data(), v.size());
    *out_ptr = buf;
    return v.size();
}

void tz_free(void* p) {
    std::free(p);
}

int tz_decompress_into(const uint8_t* comp, size_t comp_size, uint8_t* dst, size_t dst_size, int threads) {
    return tensorzip::decompress_into(comp, comp_size, dst, dst_size, threads) ? 1 : 0;
}

} // extern "C"

#ifndef TZ_BUILD_SHARED
static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open input: " + path);
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Read failed: " + path);
    }
    return buf;
}

static void write_file(const std::string& path, const uint8_t* data, size_t sz) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open output: " + path);
    if (sz > 0) ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(sz));
}

static uint64_t fnv64(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
            "TensorZip v2.0 [%s]\n"
            "Usage:\n"
            "  %s compress   <in.safetensors> <out.tz> [threads=1]\n"
            "  %s decompress <in.tz> <out.safetensors> [threads=1]\n"
            "  %s bench      <in.safetensors> [threads=1]\n",
            TENSORZIP_SIMD_NAME, argv[0], argv[0], argv[0]);
        return 1;
    }

    std::string cmd = argv[1];
    try {
        if (cmd == "compress" && argc >= 4) {
            int threads = (argc >= 5) ? std::atoi(argv[4]) : 1;
            auto raw = read_file(argv[2]);
            double t0 = now_sec();
            auto comp = tensorzip::compress(raw.data(), raw.size(), {threads, true});
            double dt = now_sec() - t0;
            write_file(argv[3], comp.data(), comp.size());
            double ratio = static_cast<double>(raw.size()) / static_cast<double>(comp.size());
            std::printf("[%s] Compressed %zu B -> %zu B (%.4fx, %.2f%% saved) in %.3fs (%.1f MB/s, %dT)\n",
                        TENSORZIP_SIMD_NAME, raw.size(), comp.size(), ratio,
                        (1.0 - 1.0 / ratio) * 100.0, dt, (raw.size() / 1e6) / dt, threads);
            return 0;
        }
        if (cmd == "decompress" && argc >= 4) {
            int threads = (argc >= 5) ? std::atoi(argv[4]) : 1;
            auto comp = read_file(argv[2]);
            uint64_t orig_sz = tensorzip::decompressed_size(comp.data(), comp.size());
            std::vector<uint8_t> out(static_cast<size_t>(orig_sz));
            double t0 = now_sec();
            if (!tensorzip::decompress_into(comp.data(), comp.size(), out.data(), out.size(), threads)) {
                std::fprintf(stderr, "Decompression failed!\n");
                return 2;
            }
            double dt = now_sec() - t0;
            write_file(argv[3], out.data(), out.size());
            std::printf("[%s] Decompressed %zu B -> %zu B in %.3fs (%.3f GB/s, %dT)\n",
                        TENSORZIP_SIMD_NAME, comp.size(), out.size(), dt, (out.size() / 1e9) / dt, threads);
            return 0;
        }
        if (cmd == "bench" && argc >= 3) {
            int threads = (argc >= 4) ? std::atoi(argv[3]) : 1;
            auto raw = read_file(argv[2]);
            size_t fsize = raw.size();
            double t0 = now_sec();
            auto comp = tensorzip::compress(raw.data(), fsize, {threads, true});
            double comp_t = now_sec() - t0;
            double ratio = static_cast<double>(fsize) / static_cast<double>(comp.size());

            uint64_t raw_h = fnv64(raw.data(), fsize);
            raw.clear(); raw.shrink_to_fit();

            std::vector<uint8_t> out(fsize);
            {
                std::vector<uint8_t> trash(64 << 20, 0x5A);
                volatile uint64_t sink = 0;
                for (size_t i = 0; i < trash.size(); i += 64) { trash[i] ^= 1; sink = sink + trash[i]; }
                (void)sink;
            }
            t0 = now_sec();
            bool ok = tensorzip::decompress_into(comp.data(), comp.size(), out.data(), fsize, 1);
            double cold_1c = (fsize / 1e9) / (now_sec() - t0);

            uint64_t out_h = fnv64(out.data(), fsize);
            if (!ok || out_h != raw_h) {
                std::fprintf(stderr, "ROUND-TRIP MISMATCH!\n");
                return 3;
            }

            double best_1c = 1e9;
            for (int r = 0; r < 3; ++r) {
                t0 = now_sec();
                tensorzip::decompress_into(comp.data(), comp.size(), out.data(), fsize, 1);
                best_1c = std::min(best_1c, now_sec() - t0);
            }
            double best_2c = 1e9;
            for (int r = 0; r < 3; ++r) {
                t0 = now_sec();
                tensorzip::decompress_into(comp.data(), comp.size(), out.data(), fsize, 2);
                best_2c = std::min(best_2c, now_sec() - t0);
            }
            std::printf("FILE: %s (%zu B = %.2f MB) [SIMD=%s]\n", argv[2], fsize, fsize / 1e6, TENSORZIP_SIMD_NAME);
            std::printf("  Compressed: %zu B (%.2f MB) | Ratio: %.4fx (%.2f%% saved)\n",
                        comp.size(), comp.size() / 1e6, ratio, (1.0 - 1.0 / ratio) * 100.0);
            std::printf("  Compress (%dT): %.1f MB/s\n", threads, (fsize / 1e6) / comp_t);
            std::printf("  Decompress: 1C Warm=%.3f GB/s | 1C Cold=%.3f GB/s | 2C Warm=%.3f GB/s\n",
                        (fsize / 1e9) / best_1c, cold_1c, (fsize / 1e9) / best_2c);
            std::printf("  Bit-exact FNV-64: 0x%016llx == 0x%016llx (PASS)\n",
                        (unsigned long long)raw_h, (unsigned long long)out_h);
            return 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 4;
    }
    return 1;
}
#endif
