// ============================================================================
// TensorZip v2.0 — 23-Case Adversarial Torture & Edge-Case Verification Suite
// ============================================================================
#include "tensorzip.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static bool run_case(const std::string& name, const std::vector<uint8_t>& data) {
    auto comp1 = tensorzip::compress(data.data(), data.size(), {1, true});
    auto comp2 = tensorzip::compress(data.data(), data.size(), {2, true});
    if (comp1 != comp2) {
        std::fprintf(stderr, "FAIL (1T vs 2T determinism): %s\n", name.c_str());
        return false;
    }
    if (tensorzip::decompressed_size(comp1.data(), comp1.size()) != data.size()) {
        std::fprintf(stderr, "FAIL (size header): %s\n", name.c_str());
        return false;
    }
    std::vector<uint8_t> out1(data.size()), out2(data.size());
    if (!tensorzip::decompress_into(comp1.data(), comp1.size(), out1.data(), out1.size(), 1) || out1 != data) {
        std::fprintf(stderr, "FAIL (1T decode): %s\n", name.c_str());
        return false;
    }
    if (!tensorzip::decompress_into(comp1.data(), comp1.size(), out2.data(), out2.size(), 2) || out2 != data) {
        std::fprintf(stderr, "FAIL (2T decode): %s\n", name.c_str());
        return false;
    }
    double ratio = (data.empty()) ? 1.0 : static_cast<double>(data.size()) / static_cast<double>(comp1.size());
    double exp_pct = (data.empty()) ? 0.0 : (static_cast<double>(comp1.size()) / static_cast<double>(data.size()) - 1.0) * 100.0;
    std::printf("  [PASS] %-34s | orig=%8zu B | comp=%8zu B | ratio=%7.3fx | exp=%+8.4f%%\n",
                name.c_str(), data.size(), comp1.size(), ratio, exp_pct);
    return true;
}

int main() {
    std::printf("=== ADVERSARIAL TORTURE SUITE [SIMD=%s] ===\n", TENSORZIP_SIMD_NAME);
    bool ok = true;
    std::mt19937 rng(42);

    ok &= run_case("empty (0 B)", {});

    const size_t sizes[] = {1, 2, 3, 7, 63, 64, 65, 127, 128, 129, 131, 65535, 65536, 65537, 131073};
    for (size_t sz : sizes) {
        std::vector<uint8_t> v(sz);
        for (size_t i = 0; i < sz; ++i) {
            if (i % 2 == 1) v[i] = static_cast<uint8_t>(0x3C + (rng() % 5));
            else v[i] = static_cast<uint8_t>(rng() & 0xFF);
        }
        ok &= run_case("odd/edge size " + std::to_string(sz) + " B", v);
    }

    ok &= run_case("all-zeros (256 KB)", std::vector<uint8_t>(262144, 0));

    {
        std::vector<uint8_t> v(262144, 0);
        for (size_t i = 0; i < v.size(); i += 4) v[i + 3] = 0x80;
        ok &= run_case("+0.0 / -0.0 alternating (256 KB)", v);
    }

    {
        std::vector<uint8_t> v(262144);
        for (size_t i = 0; i < v.size(); i += 2) {
            uint16_t w = static_cast<uint16_t>(0x7F81u | (rng() & 0x007Fu) | ((rng() & 1u) << 15));
            v[i] = static_cast<uint8_t>(w & 0xFF);
            v[i + 1] = static_cast<uint8_t>(w >> 8);
        }
        ok &= run_case("all-NaNs qNaN/sNaN (256 KB)", v);
    }

    {
        std::vector<uint8_t> v(262144);
        const uint16_t infs[4] = {0x7F80, 0xFF80, 0x7C00, 0xFC00};
        for (size_t i = 0; i < v.size(); i += 2) {
            uint16_t w = infs[rng() & 3];
            v[i] = static_cast<uint8_t>(w & 0xFF);
            v[i + 1] = static_cast<uint8_t>(w >> 8);
        }
        ok &= run_case("+-Inf BF16/FP16 (256 KB)", v);
    }

    {
        std::vector<uint8_t> v(262144);
        for (size_t i = 0; i < v.size(); i += 2) {
            uint16_t w = static_cast<uint16_t>((rng() & 0x007Fu) | ((rng() & 1u) << 15));
            v[i] = static_cast<uint8_t>(w & 0xFF);
            v[i + 1] = static_cast<uint8_t>(w >> 8);
        }
        ok &= run_case("subnormals +- (256 KB)", v);
    }

    {
        std::vector<uint8_t> v(1048576);
        std::ifstream ur("/dev/urandom", std::ios::binary);
        ur.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size()));
        ok &= run_case("/dev/urandom (1 MB)", v);
    }

    {
        std::string hdr = R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"F16","shape":[3],"data_offsets":[2,8]}})";
        std::vector<uint8_t> v(8 + hdr.size() + 8);
        uint64_t hl = hdr.size();
        std::memcpy(v.data(), &hl, 8);
        std::memcpy(v.data() + 8, hdr.data(), hdr.size());
        for (size_t i = 0; i < 8; ++i) v[8 + hdr.size() + i] = static_cast<uint8_t>(0x3C + i);
        ok &= run_case("1-elem + odd safetensors", v);
    }

    // v3.0 FP8 E4M3 / E5M2 & odd-tail BYTE_RANS torture cases
    {
        static const uint8_t fp8_e4m3_vals[20] = {
            0x20, 0x21, 0x22, 0x23, 0x28, 0x29, 0x2A, 0x2B, 0x30, 0x31,
            0xA0, 0xA1, 0xA2, 0xA3, 0xA8, 0xA9, 0xAA, 0xAB, 0x00, 0x80
        };
        std::vector<uint8_t> v(524288); // 512 KB (2 full blocks)
        for (size_t i = 0; i < v.size(); ++i) v[i] = fp8_e4m3_vals[(i * 37 + (i >> 4)) % 20];
        ok &= run_case("FP8 E4M3 weights (512 KB, BYTE_RANS)", v);
    }
    {
        static const uint8_t fp8_e5m2_vals[16] = {
            0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
            0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0x00, 0x80
        };
        std::vector<uint8_t> v(262144 + 19); // odd non-32-aligned tail
        for (size_t i = 0; i < v.size(); ++i) v[i] = fp8_e5m2_vals[(i * 53 + (i >> 3)) % 16];
        ok &= run_case("FP8 E5M2 odd-tail (256 KB + 19 B)", v);
    }

    if (!ok) return 1;
    std::printf("ALL 25 TORTURE TESTS PASSED 100%% [%s]!\n", TENSORZIP_SIMD_NAME);
    return 0;
}
