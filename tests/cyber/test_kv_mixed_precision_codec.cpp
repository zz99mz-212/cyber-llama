// Standalone C++17 test for the classical mixed-precision KV codec prototype.
// Zero external test framework dependencies.
//
// Every synthetic fixture is deterministic (own LCG). The captured KV section
// is read-only and labelled CAPTURED/OBSERVED only when the R214 KVEX0001
// bundle parses; otherwise it prints NODATA. All algorithms are classical CPU
// code; nothing here claims quantum advantage.

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_entropy_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvmp;

// ---------------------------------------------------------------------------
// Deterministic fixtures
// ---------------------------------------------------------------------------

uint64_t g_lcg = 0x255C0DEC0FFEE123ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

// Approximate standard normal (sum of 12 uniforms), deterministic.
float next_gauss() {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += next_unit();
    return static_cast<float>(s - 6.0);
}

std::vector<float> make_structured(size_t rows, size_t width) {
    std::vector<float> v(rows * width);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t d = 0; d < width; ++d) {
            const double t = static_cast<double>(r * width + d);
            v[r * width + d] = static_cast<float>(
                2.0 * std::sin(0.07 * t) + 0.6 * std::cos(0.31 * t) +
                0.3 * std::sin(0.013 * static_cast<double>(r)) * std::exp(-0.02 * static_cast<double>(d)));
        }
    }
    return v;
}

std::vector<float> make_heavy_tail(size_t rows, size_t width) {
    std::vector<float> v(rows * width);
    for (size_t r = 0; r < rows; ++r) {
        const float row_scale = 0.25f + 3.0f * static_cast<float>(next_unit());
        for (size_t d = 0; d < width; ++d) {
            float x = next_gauss() * 0.4f * row_scale;
            if ((r * width + d) % 97 == 0) x *= 20.0f; // sparse heavy tail
            v[r * width + d] = x;
        }
    }
    return v;
}

std::vector<float> make_random(size_t rows, size_t width) {
    std::vector<float> v(rows * width);
    for (float & x : v) x = next_gauss() * 0.5f;
    return v;
}

std::vector<float> make_row_scaled(size_t rows, size_t width) {
    std::vector<float> v(rows * width);
    for (size_t r = 0; r < rows; ++r) {
        const float s = std::pow(10.0f, -3.0f + 0.6f * static_cast<float>(r % 10));
        for (size_t d = 0; d < width; ++d) v[r * width + d] = next_gauss() * s;
    }
    return v;
}

std::vector<float> make_sparse(size_t n) {
    std::vector<float> v(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        if (i % 33 == 7) v[i] = next_val(-0.5f, 0.5f);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Metrics / helpers
// ---------------------------------------------------------------------------

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

double max_abs_diff(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i])));
    }
    return m;
}

// --- wire helpers used by the v2 structural guard tests ----------------------

uint16_t rd16(const uint8_t * p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

uint64_t rd64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

void wr64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

std::vector<uint8_t> from_hex(const std::string & s) {
    auto nib = [](char c) -> uint8_t {
        return c <= '9' ? static_cast<uint8_t>(c - '0')
                        : static_cast<uint8_t>((c | 0x20) - 'a' + 10);
    };
    std::vector<uint8_t> out(s.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>((nib(s[2 * i]) << 4) | nib(s[2 * i + 1]));
    }
    return out;
}

// Recompute the FNV-1a 64 header checksum and the trailing SHA-256 so that a
// deliberately malformed-but-internally-consistent wire reaches the structural
// validation layers instead of dying at the integrity check.
void reseal(std::vector<uint8_t> & w) {
    const uint64_t meta = rd64(w.data() + 40);
    const uint64_t payload = rd64(w.data() + 32);
    uint64_t h = 0xcbf29ce484222325ULL;
    auto eat = [&](const uint8_t * p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 0x00000100000001B3ULL;
        }
    };
    eat(w.data(), 48);
    eat(w.data() + 56, 8);
    eat(w.data() + kKvMpHeaderBytes, static_cast<size_t>(meta + payload));
    wr64(w.data() + 48, h);
    const std::vector<uint8_t> digest = from_hex(kv_mp_sha256_hex(w.data(), w.size() - 32));
    std::copy(digest.begin(), digest.end(), w.end() - 32);
}

struct SweepPoint {
    uint64_t bytes = 0;
    double err = 0.0;
};

std::vector<SweepPoint> sweep_ours(const std::vector<float> & data, uint32_t row_width,
                                   const double * targets, size_t ntargets) {
    std::vector<SweepPoint> pts;
    for (size_t i = 0; i < ntargets; ++i) {
        KvMpConfig cfg;
        cfg.row_width = row_width;
        cfg.max_rel_error = targets[i];
        std::vector<uint8_t> wire;
        KvMpStats st;
        if (kv_mp_encode(data.data(), data.size(), cfg, wire, &st) != KvMpStatus::Ok) continue;
        pts.push_back(SweepPoint{st.wire_bytes, st.rel_frobenius_error});
    }
    return pts;
}

struct Baseline {
    const char * name = "";
    uint64_t bytes = 0;
    double err = std::numeric_limits<double>::infinity();
    bool valid = false;
};

struct ParetoResult {
    bool beats_error = false;
    bool beats_bytes = false;
    uint64_t bytes_at_err = std::numeric_limits<uint64_t>::max();
    double err_at_bytes = std::numeric_limits<double>::infinity();
};

SweepPoint encode_at_target(const std::vector<float> & data, uint32_t row_width, double target) {
    KvMpConfig cfg;
    cfg.row_width = row_width;
    cfg.max_rel_error = target;
    std::vector<uint8_t> wire;
    KvMpStats st;
    if (kv_mp_encode(data.data(), data.size(), cfg, wire, &st) != KvMpStatus::Ok) {
        return SweepPoint{std::numeric_limits<uint64_t>::max(),
                          std::numeric_limits<double>::infinity()};
    }
    return SweepPoint{st.wire_bytes, st.rel_frobenius_error};
}

ParetoResult pareto(const Baseline & b, const std::vector<SweepPoint> & ours) {
    ParetoResult r;
    for (const SweepPoint & p : ours) {
        if (p.err <= b.err * (1.0 + 1e-9) + 1e-12 && p.bytes < r.bytes_at_err) {
            r.bytes_at_err = p.bytes;
        }
        if (p.bytes <= b.bytes && p.err < r.err_at_bytes) {
            r.err_at_bytes = p.err;
        }
    }
    r.beats_error = b.valid && r.bytes_at_err != std::numeric_limits<uint64_t>::max() &&
                   r.bytes_at_err < b.bytes;
    r.beats_bytes = b.valid && r.err_at_bytes < b.err;
    return r;
}

int report_baseline(const Baseline & b, const std::vector<SweepPoint> & ours,
                    const std::vector<float> & data, uint32_t row_width) {
    ParetoResult r = pareto(b, ours);
    if (b.valid) {
        // Exact matched-error point: binary-search the largest target whose
        // achieved error still satisfies the baseline error.
        double lo = 0.0;
        double hi = std::min(1.0, b.err);
        SweepPoint p = encode_at_target(data, row_width, hi);
        uint64_t best = p.err <= b.err * (1.0 + 1e-12) ? p.bytes
                                                       : std::numeric_limits<uint64_t>::max();
        for (int it = 0; it < 10; ++it) {
            const double mid = 0.5 * (lo + hi);
            p = encode_at_target(data, row_width, mid);
            if (p.err <= b.err * (1.0 + 1e-12)) {
                best = std::min(best, p.bytes);
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (best < r.bytes_at_err) r.bytes_at_err = best;
        r.beats_error = r.bytes_at_err != std::numeric_limits<uint64_t>::max() &&
                        r.bytes_at_err < b.bytes;
    }
    std::printf("    %-16s bytes=%8llu err=%.6g | ours@err:", b.name,
                static_cast<unsigned long long>(b.bytes), b.err);
    if (r.bytes_at_err == std::numeric_limits<uint64_t>::max()) {
        std::printf("        n/a");
    } else {
        const double delta = 100.0 * (static_cast<double>(r.bytes_at_err) -
                                     static_cast<double>(b.bytes)) /
                             static_cast<double>(b.bytes);
        std::printf(" bytes=%8llu (%+.1f%%)",
                    static_cast<unsigned long long>(r.bytes_at_err), delta);
    }
    std::printf(" | ours@bytes: err=%.6g", r.err_at_bytes);
    if (r.beats_error || r.beats_bytes) std::printf("  PARETO-WIN");
    std::printf("\n");
    return (r.beats_error || r.beats_bytes) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Baselines (all classical CPU, deterministic)
// ---------------------------------------------------------------------------

Baseline baseline_kvql(const std::vector<float> & data, uint8_t bits, uint32_t block = 64) {
    Baseline b;
    b.name = bits == 8 ? "kvql-u8/rot" : (bits == 4 ? "kvql-u4/rot" : "kvql-uN/rot");
    cyber_llama::kvquant::KvQuantConfig cfg;
    cfg.block_size = block;
    cfg.bits = bits;
    cfg.mode = cyber_llama::kvquant::KvQuantMode::Symmetric;
    cfg.rotate = true;
    std::vector<uint8_t> wire;
    if (cyber_llama::kvquant::kv_quant_encode(data.data(), data.size(), cfg, wire) !=
        cyber_llama::kvquant::KvQuantStatus::Ok) {
        return b;
    }
    std::vector<float> back;
    if (cyber_llama::kvquant::kv_quant_decode(wire.data(), wire.size(), back) !=
        cyber_llama::kvquant::KvQuantStatus::Ok) {
        return b;
    }
    b.bytes = wire.size();
    b.err = rel_frobenius(data, back);
    b.valid = true;
    return b;
}

// Rotation + entropy baseline matching the R286 registry defaults for KVRE8/4.
Baseline baseline_kvre(const std::vector<float> & data, uint8_t bits, uint32_t row_width) {
    Baseline b;
    b.name = bits == 8 ? "kvre-u8/rot" : (bits == 4 ? "kvre-u4/rot" : "kvre-uN/rot");
    cyber_llama::kvrotent::KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.quant_mode = cyber_llama::kvrotent::KvRotQuantMode::Symmetric;
    cfg.bit_mode = cyber_llama::kvrotent::KvRotBitMode::Fixed;
    cfg.bits = bits;
    cfg.rotate = true;
    cfg.scale_format = cyber_llama::kvrotent::KvRotScaleFormat::Auto;
    cfg.allow_entropy = true;
    cfg.allow_outlier_split = true;
    cfg.allow_raw_fallback = true;
    const uint32_t rows = row_width == 0 ? 1u : static_cast<uint32_t>(data.size() / row_width);
    const uint32_t width = row_width == 0 ? static_cast<uint32_t>(data.size()) : row_width;
    std::vector<uint8_t> wire;
    cyber_llama::kvrotent::KvRotStats st;
    if (cyber_llama::kvrotent::kv_rot_encode(data.data(), rows, width, cfg, wire, &st) !=
        cyber_llama::kvrotent::KvRotStatus::Ok) {
        return b;
    }
    std::vector<float> back;
    uint32_t orows = 0;
    uint32_t owidth = 0;
    if (cyber_llama::kvrotent::kv_rot_decode(wire.data(), wire.size(), back, &orows, &owidth, &st) !=
        cyber_llama::kvrotent::KvRotStatus::Ok) {
        return b;
    }
    b.bytes = wire.size();
    b.err = rel_frobenius(data, back);
    b.valid = true;
    return b;
}

int32_t quant_sym(float v, float scale, int32_t qmax) {
    if (!(scale > 0.0f)) return 0;
    const float q = v / scale;
    float r = q >= 0.0f ? std::floor(q + 0.5f) : std::ceil(q - 0.5f);
    r = std::min(std::max(r, -static_cast<float>(qmax)), static_cast<float>(qmax));
    return static_cast<int32_t>(r);
}

// Naive per-tile symmetric quantization, f32 scale, fixed packing. A 20-byte
// header is charged to the baseline.
Baseline baseline_naive(const std::vector<float> & data, uint8_t bits, uint32_t tile = 64) {
    Baseline b;
    b.name = bits == 8 ? "naive-i8" : (bits == 4 ? "naive-i4" : "naive-iN");
    const int32_t qmax = (static_cast<int32_t>(1) << (bits - 1)) - 1;
    const size_t tiles = (data.size() + tile - 1) / tile;
    uint64_t bytes = 20;
    std::vector<float> back(data.size(), 0.0f);
    for (size_t t = 0; t < tiles; ++t) {
        const size_t begin = t * tile;
        const size_t count = std::min<size_t>(tile, data.size() - begin);
        float max_abs = 0.0f;
        for (size_t i = 0; i < count; ++i) max_abs = std::max(max_abs, std::fabs(data[begin + i]));
        const float scale = max_abs / static_cast<float>(qmax);
        for (size_t i = 0; i < count; ++i) {
            back[begin + i] = static_cast<float>(quant_sym(data[begin + i], scale, qmax)) * scale;
        }
        bytes += 4 + (static_cast<uint64_t>(count) * bits + 7) / 8;
    }
    b.bytes = bytes;
    b.err = rel_frobenius(data, back);
    b.valid = true;
    return b;
}

// Outlier-aware int4: per tile, 2 largest-|x| values are stored as f32 and the
// rest are 4-bit with an f32 scale. Header 20 bytes.
Baseline baseline_outlier4(const std::vector<float> & data, uint32_t tile = 64) {
    Baseline b;
    b.name = "outlier-i4+2";
    constexpr uint32_t kOutliers = 2;
    const size_t tiles = (data.size() + tile - 1) / tile;
    uint64_t bytes = 20;
    std::vector<float> back(data.size(), 0.0f);
    for (size_t t = 0; t < tiles; ++t) {
        const size_t begin = t * tile;
        const size_t count = std::min<size_t>(tile, data.size() - begin);
        std::vector<uint8_t> idx(count);
        for (size_t i = 0; i < count; ++i) idx[i] = static_cast<uint8_t>(i);
        std::sort(idx.begin(), idx.end(), [&](uint8_t a, uint8_t c) {
            return std::fabs(data[begin + a]) > std::fabs(data[begin + c]);
        });
        std::vector<bool> is_out(count, false);
        for (size_t k = 0; k < std::min<size_t>(kOutliers, count); ++k) is_out[idx[k]] = true;
        float max_abs = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            if (!is_out[i]) max_abs = std::max(max_abs, std::fabs(data[begin + i]));
        }
        const float scale = max_abs / 7.0f;
        for (size_t i = 0; i < count; ++i) {
            if (is_out[i]) {
                back[begin + i] = data[begin + i];
            } else {
                back[begin + i] = static_cast<float>(quant_sym(data[begin + i], scale, 7)) * scale;
            }
        }
        bytes += 4 + static_cast<uint64_t>(kOutliers) * (1 + 4) +
                 (static_cast<uint64_t>(count) * 4 + 7) / 8;
    }
    b.bytes = bytes;
    b.err = rel_frobenius(data, back);
    b.valid = true;
    return b;
}

// Entropy baseline: per-tile int8 (f32 scale) then the KVEN codec in Auto mode.
Baseline baseline_entropy8(const std::vector<float> & data, uint32_t tile = 64) {
    Baseline b;
    b.name = "entropy-i8";
    const size_t tiles = (data.size() + tile - 1) / tile;
    std::vector<int8_t> codes(data.size());
    std::vector<float> scales(tiles, 0.0f);
    for (size_t t = 0; t < tiles; ++t) {
        const size_t begin = t * tile;
        const size_t count = std::min<size_t>(tile, data.size() - begin);
        float max_abs = 0.0f;
        for (size_t i = 0; i < count; ++i) max_abs = std::max(max_abs, std::fabs(data[begin + i]));
        const float scale = max_abs / 127.0f;
        scales[t] = scale;
        for (size_t i = 0; i < count; ++i) {
            codes[begin + i] = static_cast<int8_t>(quant_sym(data[begin + i], scale, 127));
        }
    }
    cyber_llama::kventropy::KvEntropyConfig cfg;
    cfg.block_size = 256;
    cfg.mode = cyber_llama::kventropy::KvEntropyMode::Auto;
    std::vector<uint8_t> wire;
    if (cyber_llama::kventropy::kv_entropy_encode_int8(codes.data(), codes.size(), cfg, wire) !=
        cyber_llama::kventropy::KvEntropyStatus::Ok) {
        return b;
    }
    std::vector<int8_t> back_codes;
    if (cyber_llama::kventropy::kv_entropy_decode_int8(wire.data(), wire.size(), back_codes) !=
        cyber_llama::kventropy::KvEntropyStatus::Ok) {
        return b;
    }
    std::vector<float> back(data.size());
    for (size_t i = 0; i < data.size(); ++i) back[i] = static_cast<float>(back_codes[i]) * scales[i / tile];
    b.bytes = 20 + tiles * 4 + wire.size();
    b.err = rel_frobenius(data, back);
    b.valid = true;
    return b;
}

// ---------------------------------------------------------------------------
// Core codec invariants
// ---------------------------------------------------------------------------

void test_status_and_config() {
    std::printf("[SYNTHETIC] status strings / config validation\n");
    CHECK(std::string(kv_mp_status_reason(KvMpStatus::Ok)) == "OK");
    CHECK(std::string(kv_mp_status_reason(KvMpStatus::EmptyInput)).rfind("NODATA:", 0) == 0);
    CHECK(std::string(kv_mp_status_reason(KvMpStatus::BadMagic)).rfind("RED:", 0) == 0);
    CHECK(std::string(kv_mp_status_reason(KvMpStatus::ChecksumMismatch)).rfind("RED:", 0) == 0);
    CHECK(std::string(kv_mp_execution_class()) == "CLASSICAL_CPU_NO_QUANTUM");

    KvMpConfig cfg;
    std::string reason;
    CHECK(kv_mp_config_valid(cfg, &reason));
    cfg.tile_size = 7;
    CHECK(!kv_mp_config_valid(cfg, &reason));
    CHECK(reason.rfind("NODATA:", 0) == 0);
    cfg = KvMpConfig{};
    cfg.max_rel_error = 1.5;
    CHECK(!kv_mp_config_valid(cfg));
    cfg = KvMpConfig{};
    for (bool & b : cfg.allow_bits) b = false;
    CHECK(!kv_mp_config_valid(cfg));
    // Additive v2 options: extended features require the v2 wire.
    cfg = KvMpConfig{};
    cfg.allow_w10 = true;
    CHECK(!kv_mp_config_valid(cfg));
    cfg.wire_version = kKvMpWireVersionExtended;
    CHECK(kv_mp_config_valid(cfg));
    cfg.allocator = 2;
    CHECK(!kv_mp_config_valid(cfg));
    CHECK(kv_mp_width_bits(KvMpWidth::W10) == 10);
    CHECK(kv_mp_width_bits(KvMpWidth::W12) == 12);
    CHECK(kv_mp_width_bits(KvMpWidth::W16) == 16);
    CHECK(std::string(kv_mp_width_name(KvMpWidth::W10)) == "w10");

    size_t tpr = 0;
    CHECK(kv_mp_tile_count(640, 64, 64, &tpr) == 10);
    CHECK(tpr == 1);
    CHECK(kv_mp_tile_count(1000, 0, 64) == 16); // ceil(1000/64)
    CHECK(kv_mp_tile_count(0, 64, 64) == 0);
}

void test_roundtrip_and_budget() {
    std::printf("[SYNTHETIC] roundtrip / error budget / determinism\n");
    struct Case {
        const char * name;
        std::vector<float> data;
        uint32_t row_width;
        double budget;
    };
    std::vector<Case> cases;
    cases.push_back({"structured-32x64", make_structured(32, 64), 64, 0.01});
    cases.push_back({"heavy-tail-16x64", make_heavy_tail(16, 64), 64, 0.05});
    cases.push_back({"random-32x64", make_random(32, 64), 64, 0.05});
    cases.push_back({"row-scaled-20x64", make_row_scaled(20, 64), 64, 0.02});
    cases.push_back({"flat-1000", make_structured(1, 1000), 0, 0.02});
    cases.push_back({"partial-8x100", make_random(8, 100), 100, 0.03});

    for (const Case & c : cases) {
        KvMpConfig cfg;
        cfg.row_width = c.row_width;
        cfg.max_rel_error = c.budget;
        std::vector<uint8_t> wire;
        KvMpStats st;
        const KvMpStatus s = kv_mp_encode(c.data.data(), c.data.size(), cfg, wire, &st);
        CHECK_MSG(s == KvMpStatus::Ok, c.name);
        if (s != KvMpStatus::Ok) continue;

        std::vector<float> back;
        KvMpStats dst;
        CHECK_MSG(kv_mp_decode(wire.data(), wire.size(), back, &dst) == KvMpStatus::Ok, c.name);
        CHECK_MSG(back.size() == c.data.size(), c.name);
        const double err = rel_frobenius(c.data, back);
        CHECK_MSG(err <= c.budget * (1.0 + 1e-6) + 1e-12, c.name);
        CHECK_MSG(std::fabs(err - st.rel_frobenius_error) <= 1e-6 * std::max(1.0, err), c.name);
        CHECK_MSG(st.wire_bytes == wire.size(), c.name);
        CHECK_MSG(dst.wire_bytes == wire.size(), c.name);
        CHECK_MSG(st.error_metrics_valid, c.name);
        CHECK_MSG(!dst.error_metrics_valid, c.name);

        // Determinism: same input and config -> bit-identical wire.
        std::vector<uint8_t> wire2;
        KvMpStats st2;
        CHECK_MSG(kv_mp_encode(c.data.data(), c.data.size(), cfg, wire2, &st2) == KvMpStatus::Ok, c.name);
        CHECK_MSG(wire == wire2, c.name);
        CHECK_MSG(std::string(kv_mp_sha256_hex(wire.data(), wire.size())) ==
                  std::string(kv_mp_sha256_hex(wire2.data(), wire2.size())), c.name);

        std::printf("    %-18s elements=%6zu wire=%6zu raw=%6zu ratio=%.3f err=%.6g tiles=%llu "
                    "w=[%u,%u,%u,%u,%u,%u,%u] rice=%u rawt=%u\n",
                    c.name, c.data.size(), wire.size(), c.data.size() * 4,
                    st.memory_ratio, err, static_cast<unsigned long long>(st.tiles),
                    st.width_counts[0], st.width_counts[1], st.width_counts[2],
                    st.width_counts[3], st.width_counts[4], st.width_counts[5],
                    st.width_counts[6], st.rice_tiles, st.raw_tiles);
    }

    // Exact raw lane on request (budget 0, no mixed levels besides raw).
    {
        std::vector<float> data = make_random(8, 64);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.max_rel_error = 0.0;
        for (bool & b : cfg.allow_bits) b = false;
        cfg.allow_bits[6] = true; // raw tile only
        cfg.allow_raw_fallback = true;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire, &st) == KvMpStatus::Ok);
        CHECK(st.raw_fallback);
        CHECK(wire.size() == kKvMpHeaderBytes + data.size() * 4 + kKvMpShaBytes);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        CHECK(back == data);
    }

    // Per-tile raw records (whole raw lane disabled).
    {
        std::vector<float> data = make_heavy_tail(4, 64);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.max_rel_error = 0.0;
        for (bool & b : cfg.allow_bits) b = false;
        cfg.allow_bits[6] = true;
        cfg.allow_raw_tiles = true;
        cfg.allow_raw_fallback = false;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire, &st) == KvMpStatus::Ok);
        CHECK(!st.raw_fallback);
        CHECK(st.raw_tiles == st.tiles);
        CHECK(st.width_counts[6] == st.tiles);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        CHECK(back == data);
    }

    // Impossible budget without a raw fallback is a typed failure.
    {
        std::vector<float> data = make_random(8, 64);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.max_rel_error = 0.0;
        for (bool & b : cfg.allow_bits) b = false;
        cfg.allow_bits[0] = true; // 2-bit only
        cfg.allow_raw_fallback = false;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire, &st) ==
              KvMpStatus::ErrorBudgetUnsatisfiable);
        CHECK(st.status == KvMpStatus::ErrorBudgetUnsatisfiable);
        CHECK(wire.empty());
    }

    // Per-tile relative bound is honoured on every row.
    {
        std::vector<float> data = make_heavy_tail(16, 64);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.tile_size = 64;
        cfg.max_rel_error = 1.0;
        cfg.max_tile_rel_error = 0.02;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire, &st) == KvMpStatus::Ok);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        double worst = 0.0;
        for (size_t r = 0; r < 16; ++r) {
            std::vector<float> a(data.begin() + r * 64, data.begin() + (r + 1) * 64);
            std::vector<float> b(back.begin() + r * 64, back.begin() + (r + 1) * 64);
            worst = std::max(worst, rel_frobenius(a, b));
        }
        CHECK(worst <= 0.02 * (1.0 + 1e-3));
    }

    // max |error| bound is enforced (exact raw lane is the escape hatch).
    {
        std::vector<float> data = make_random(8, 64);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.max_rel_error = 1.0;
        cfg.max_abs_error = 0.01;
        for (bool & b : cfg.allow_bits) b = false;
        cfg.allow_bits[0] = true; // 2-bit only
        cfg.allow_raw_tiles = false;
        cfg.allow_raw_fallback = true;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire, &st) == KvMpStatus::Ok);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        CHECK(max_abs_diff(data, back) <= 0.01 * (1.0 + 1e-6) + 1e-12);
    }

    // Rice packing is chosen on sparse codes and is bit-lossless vs fixed.
    {
        std::vector<float> data = make_sparse(4096);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.rotate = false;
        cfg.max_rel_error = 1.0;
        for (bool & b : cfg.allow_bits) b = false;
        cfg.allow_bits[5] = true; // 8-bit only
        cfg.allow_raw_tiles = false;
        cfg.allow_raw_fallback = false;
        cfg.allow_entropy = true;
        std::vector<uint8_t> wire_rice;
        KvMpStats st_rice;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire_rice, &st_rice) == KvMpStatus::Ok);
        CHECK(st_rice.rice_tiles > 0);
        cfg.allow_entropy = false;
        std::vector<uint8_t> wire_fixed;
        KvMpStats st_fixed;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire_fixed, &st_fixed) == KvMpStatus::Ok);
        CHECK(st_fixed.rice_tiles == 0);
        CHECK(wire_rice.size() < wire_fixed.size());
        std::vector<float> back_rice;
        std::vector<float> back_fixed;
        CHECK(kv_mp_decode(wire_rice.data(), wire_rice.size(), back_rice) == KvMpStatus::Ok);
        CHECK(kv_mp_decode(wire_fixed.data(), wire_fixed.size(), back_fixed) == KvMpStatus::Ok);
        CHECK(back_rice == back_fixed);
    }

    // Width RLE runs longer than 255 tiles are split into repeated codes and
    // must still decode (canonical run splitting).
    {
        std::vector<float> data(300 * 64, 0.0f);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.max_rel_error = 0.01;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire, &st) == KvMpStatus::Ok);
        CHECK(st.tiles == 300);
        CHECK(st.width_counts[0] == 300);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        CHECK(back == data);
    }

    // Zero / constant data.
    {
        std::vector<float> zeros(256, 0.0f);
        KvMpConfig cfg;
        cfg.row_width = 64;
        cfg.max_rel_error = 0.01;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(kv_mp_encode(zeros.data(), zeros.size(), cfg, wire, &st) == KvMpStatus::Ok);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        CHECK(back == zeros);
        CHECK(wire.size() < zeros.size() * 4);
    }
}

void test_v2_extended_and_metadata() {
    std::printf("[SYNTHETIC] v2 extended rungs / compact metadata / allocator refinement\n");

    auto encode = [](const std::vector<float> & data, const KvMpConfig & cfg,
                     std::vector<uint8_t> & wire, KvMpStats & st) {
        return kv_mp_encode(data.data(), data.size(), cfg, wire, &st);
    };

    // Tight budget: v1 leans on raw32 tiles (or the whole raw lane); the v2
    // extended rungs must be strictly smaller at the same error budget.
    {
        const std::vector<float> data = make_heavy_tail(16, 64);
        KvMpConfig c1;
        c1.row_width = 64;
        c1.tile_size = 64;
        // Above the fp16-scale error floor (~2.4e-4 relative) so the high
        // rungs can actually satisfy the budget.
        c1.max_rel_error = 1e-3;
        std::vector<uint8_t> w1;
        KvMpStats s1;
        CHECK(encode(data, c1, w1, s1) == KvMpStatus::Ok);

        KvMpConfig c2 = c1;
        c2.wire_version = kKvMpWireVersionExtended;
        c2.compact_metadata = true;
        c2.allow_w10 = c2.allow_w12 = c2.allow_w16 = true;
        std::vector<uint8_t> w2;
        KvMpStats s2;
        CHECK(encode(data, c2, w2, s2) == KvMpStatus::Ok);
        CHECK(w2.size() < w1.size());
        CHECK(rd16(w2.data() + 4) == kKvMpWireVersionExtended);
        CHECK(s2.wire_version == kKvMpWireVersionExtended);
        CHECK(s2.w10_tiles + s2.w12_tiles + s2.w16_tiles > 0);
        std::vector<float> back;
        KvMpStats ds;
        CHECK(kv_mp_decode(w2.data(), w2.size(), back, &ds) == KvMpStatus::Ok);
        CHECK(back.size() == data.size());
        CHECK(ds.wire_version == kKvMpWireVersionExtended);
        CHECK(ds.w10_tiles + ds.w12_tiles + ds.w16_tiles ==
              s2.w10_tiles + s2.w12_tiles + s2.w16_tiles);
        CHECK(rel_frobenius(data, back) <= c2.max_rel_error * (1.0 + 1e-6) + 1e-12);
        std::vector<uint8_t> w2b;
        CHECK(encode(data, c2, w2b, s2) == KvMpStatus::Ok);
        CHECK(w2 == w2b);
    }

    // compact_metadata never enlarges the wire and keeps the reconstruction.
    {
        const std::vector<float> data = make_heavy_tail(32, 64);
        KvMpConfig c;
        c.row_width = 64;
        c.max_rel_error = 0.01;
        c.wire_version = kKvMpWireVersionExtended;
        c.allow_w10 = c.allow_w12 = c.allow_w16 = true;
        std::vector<uint8_t> w_plain;
        KvMpStats s_plain;
        CHECK(encode(data, c, w_plain, s_plain) == KvMpStatus::Ok);
        c.compact_metadata = true;
        std::vector<uint8_t> w_compact;
        KvMpStats s_compact;
        CHECK(encode(data, c, w_compact, s_compact) == KvMpStatus::Ok);
        CHECK(w_compact.size() <= w_plain.size());
        CHECK(s_compact.meta_bytes <= s_plain.meta_bytes);
        if (s_compact.packed_widths) {
            CHECK(s_compact.width_meta_bytes ==
                  static_cast<uint32_t>((s_compact.tiles * 5u + 7u) / 8u));
        }
        std::vector<float> b_plain;
        std::vector<float> b_compact;
        CHECK(kv_mp_decode(w_plain.data(), w_plain.size(), b_plain) == KvMpStatus::Ok);
        CHECK(kv_mp_decode(w_compact.data(), w_compact.size(), b_compact) == KvMpStatus::Ok);
        CHECK(b_plain == b_compact);
    }

    // Scale elision: an all-raw-tile wire stores no fp16 scale entries at all.
    {
        const std::vector<float> data = make_heavy_tail(4, 64);
        KvMpConfig c;
        c.row_width = 64;
        c.max_rel_error = 1.0;
        for (bool & b : c.allow_bits) b = false;
        c.allow_bits[6] = true; // raw tiles only
        c.allow_raw_tiles = true;
        c.allow_raw_fallback = false;
        c.wire_version = kKvMpWireVersionExtended;
        c.compact_metadata = true;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(encode(data, c, wire, st) == KvMpStatus::Ok);
        CHECK(st.raw_tiles == st.tiles);
        CHECK(st.scale_elision);
        CHECK(st.scale_bytes == 0);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        CHECK(back == data);
    }

    // Allocator refinement (opt-in) never grows the wire at the same budget.
    {
        const std::vector<float> data = make_heavy_tail(32, 64);
        KvMpConfig c;
        c.row_width = 64;
        c.max_rel_error = 0.02;
        c.wire_version = kKvMpWireVersionExtended;
        c.compact_metadata = true;
        c.allow_w10 = c.allow_w12 = c.allow_w16 = true;
        std::vector<uint8_t> w0;
        KvMpStats s0;
        CHECK(encode(data, c, w0, s0) == KvMpStatus::Ok);
        c.allocator = 1;
        std::vector<uint8_t> w1;
        KvMpStats s1;
        CHECK(encode(data, c, w1, s1) == KvMpStatus::Ok);
        CHECK(w1.size() <= w0.size());
        CHECK(s1.rel_frobenius_error <= c.max_rel_error * (1.0 + 1e-6) + 1e-12);
        std::vector<float> back;
        CHECK(kv_mp_decode(w1.data(), w1.size(), back) == KvMpStatus::Ok);
        CHECK(rel_frobenius(data, back) <= c.max_rel_error * (1.0 + 1e-6) + 1e-12);
    }

    // A v2 request whose mixed wire loses to the exact lane still emits the
    // canonical v1 raw lane (maximum compatibility, exact semantics).
    {
        const std::vector<float> data = make_random(8, 64);
        KvMpConfig c;
        c.row_width = 64;
        c.max_rel_error = 0.0;
        for (bool & b : c.allow_bits) b = false;
        c.allow_bits[6] = true;
        c.allow_raw_fallback = true;
        c.wire_version = kKvMpWireVersionExtended;
        c.compact_metadata = true;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(encode(data, c, wire, st) == KvMpStatus::Ok);
        CHECK(st.raw_fallback);
        CHECK(st.wire_version == kKvMpWireVersion);
        CHECK(rd16(wire.data() + 4) == kKvMpWireVersion);
        CHECK(wire.size() == kKvMpHeaderBytes + data.size() * 4 + kKvMpShaBytes);
        std::vector<float> back;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back) == KvMpStatus::Ok);
        CHECK(back == data);
    }

    // v2 wire guards: version / flags / reserved / truncation / tamper.
    {
        const std::vector<float> data = make_row_scaled(10, 64); // short width runs
        KvMpConfig c;
        c.row_width = 64;
        c.max_rel_error = 0.01;
        c.wire_version = kKvMpWireVersionExtended;
        c.compact_metadata = true;
        c.allow_w10 = c.allow_w12 = c.allow_w16 = true;
        std::vector<uint8_t> wire;
        KvMpStats st;
        CHECK(encode(data, c, wire, st) == KvMpStatus::Ok);
        CHECK(st.packed_widths); // 10 varied tiles: packed beats 2-byte runs
        CHECK((st.tiles * 5u) % 8u != 0u); // padding bits exist

        std::vector<float> out;
        std::vector<uint8_t> t = wire;
        t[4] = 3;
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::UnsupportedVersion);
        t = wire;
        t[6] |= 0x40u; // unknown flag, checked before the checksum
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::MalformedHeader);
        t = wire;
        t[7] = 1;
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::MalformedHeader);
        for (size_t len : {size_t(0), size_t(70), wire.size() / 2, wire.size() - 1}) {
            out.assign(5, 1.0f);
            CHECK(kv_mp_decode(wire.data(), len, out) != KvMpStatus::Ok);
            CHECK(out.empty());
        }
        t = wire;
        t[wire.size() - 40] ^= 0x01u;
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::ChecksumMismatch);

        // Structurally malformed but correctly sealed wires.
        t = wire;
        t[kKvMpHeaderBytes] ^= 0x01u; // widths_bytes low byte
        reseal(t);
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::MalformedHeader);

        t = wire;
        t[6] &= static_cast<uint8_t>(~0x20u); // claim scales are not elided
        reseal(t);
        if (st.raw_tiles > 0) {
            CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::MalformedHeader);
        } else {
            // No raw tile was elided, so clearing the flag is still canonical.
            CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::Ok);
        }

        // A wire that really elided scales: all raw tiles.
        {
            const std::vector<float> raw_data = make_heavy_tail(4, 64);
            KvMpConfig rc;
            rc.row_width = 64;
            rc.max_rel_error = 1.0;
            for (bool & b : rc.allow_bits) b = false;
            rc.allow_bits[6] = true;
            rc.allow_raw_fallback = false;
            rc.wire_version = kKvMpWireVersionExtended;
            rc.compact_metadata = true;
            std::vector<uint8_t> raw_wire;
            KvMpStats raw_st;
            CHECK(encode(raw_data, rc, raw_wire, raw_st) == KvMpStatus::Ok);
            CHECK(raw_st.scale_bytes == 0);
            raw_wire[6] &= static_cast<uint8_t>(~0x20u);
            reseal(raw_wire);
            CHECK(kv_mp_decode(raw_wire.data(), raw_wire.size(), out) ==
                  KvMpStatus::MalformedHeader);
        }

        const size_t width_bits = static_cast<size_t>(st.tiles) * 5u;
        t = wire;
        t[kKvMpHeaderBytes + 4 + width_bits / 8] |=
            static_cast<uint8_t>(1u << (width_bits % 8u)); // nonzero padding bit
        reseal(t);
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::NonCanonical);
    }
}

void test_typed_failures() {
    std::printf("[SYNTHETIC] guards / tamper / truncation\n");
    std::vector<float> data = make_structured(16, 64);
    KvMpConfig cfg;
    cfg.row_width = 64;
    cfg.max_rel_error = 0.01;
    std::vector<uint8_t> wire;
    KvMpStats st;
    CHECK(kv_mp_encode(data.data(), data.size(), cfg, wire, &st) == KvMpStatus::Ok);

    // Argument / input validation.
    std::vector<uint8_t> w;
    KvMpStats s;
    CHECK(kv_mp_encode(data.data(), 0, cfg, w, &s) == KvMpStatus::EmptyInput);
    CHECK(kv_mp_encode(nullptr, 8, cfg, w, &s) == KvMpStatus::InvalidArgument);
    std::vector<float> bad = data;
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_mp_encode(bad.data(), bad.size(), cfg, w, &s) == KvMpStatus::NonFiniteInput);
    bad[3] = std::numeric_limits<float>::infinity();
    CHECK(kv_mp_encode(bad.data(), bad.size(), cfg, w, &s) == KvMpStatus::NonFiniteInput);
    KvMpConfig bad_cfg = cfg;
    bad_cfg.row_width = 63; // does not divide 1024
    CHECK(kv_mp_encode(data.data(), data.size(), bad_cfg, w, &s) == KvMpStatus::ShapeMismatch);

    std::vector<float> out;
    CHECK(kv_mp_decode(nullptr, 100, out, &s) == KvMpStatus::InvalidArgument);

    // Every truncation fails closed and never leaves output behind.
    const size_t lens[] = {0, 1, 2, 63, 64, 65, wire.size() / 2, wire.size() - 33,
                           wire.size() - 32, wire.size() - 1};
    for (size_t len : lens) {
        out.assign(7, 1.0f);
        const KvMpStatus ts = kv_mp_decode(wire.data(), len, out, &s);
        CHECK(ts != KvMpStatus::Ok);
        CHECK(out.empty());
    }

    // Single-bit tamper: never decodes, and the expected layer catches it.
    struct Tamper {
        size_t off;
        KvMpStatus expect;
    };
    const Tamper tampers[] = {
        {0, KvMpStatus::BadMagic},
        {4, KvMpStatus::UnsupportedVersion},
        {7, KvMpStatus::MalformedHeader},
        {10, KvMpStatus::MalformedHeader},
        {48, KvMpStatus::ChecksumMismatch},
        {kKvMpHeaderBytes, KvMpStatus::ChecksumMismatch},
        {wire.size() - 40, KvMpStatus::ChecksumMismatch},
        {wire.size() - 1, KvMpStatus::ShaMismatch},
    };
    for (const Tamper & tp : tampers) {
        std::vector<uint8_t> t = wire;
        t[tp.off] ^= 0x01u;
        out.assign(7, 1.0f);
        const KvMpStatus ts = kv_mp_decode(t.data(), t.size(), out, &s);
        CHECK_MSG(ts == tp.expect, "tamper offset " + std::to_string(tp.off));
        CHECK(out.empty());
    }

    // Unknown flag bit and nonzero reserved byte.
    {
        std::vector<uint8_t> t = wire;
        t[6] |= 0x80u;
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::MalformedHeader);
        t = wire;
        t[7] = 1;
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::MalformedHeader);
    }

    // Trailing byte.
    {
        std::vector<uint8_t> t = wire;
        t.push_back(0);
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::TrailingBytes);
    }

    // Header bombs are stopped before allocation.
    {
        std::vector<uint8_t> t = wire;
        t[24] = 0x00; t[25] = 0x00; t[26] = 0x00; t[27] = 0x40; // elements = 1<<30
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::ExpandedBomb);
        t = wire;
        t[40] = 0xFF; t[41] = 0xFF; t[42] = 0xFF; t[43] = 0xFF; // meta_bytes huge
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::ExpandedBomb);
        t = wire;
        t[32] ^= 0x01u; // payload_bytes + 1
        CHECK(kv_mp_decode(t.data(), t.size(), out) == KvMpStatus::TruncatedWire);
    }

    // Receipts bind the exact wire bytes and are deterministic.
    {
        const KvMpReceipt r1 = kv_mp_receipt(wire, st);
        const KvMpReceipt r2 = kv_mp_receipt(wire, st);
        CHECK(r1.sha256 == kv_mp_sha256_hex(wire.data(), wire.size()));
        CHECK(r1.canonical == r2.canonical);
        CHECK(r1.receipt_sha256 == r2.receipt_sha256);
        CHECK(r1.receipt_sha256 == kv_mp_sha256_hex(r1.canonical.data(), r1.canonical.size()));
        CHECK(r1.canonical.find("kvmp v1") == 0);
        // A receipt built from decode stats honestly reports NODATA for error.
        std::vector<float> back;
        KvMpStats dst;
        CHECK(kv_mp_decode(wire.data(), wire.size(), back, &dst) == KvMpStatus::Ok);
        const KvMpReceipt rd = kv_mp_receipt(wire, dst);
        CHECK(rd.canonical.find("err=NODATA:") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------
// Pareto comparison against uniform / naive / outlier / entropy baselines
// ---------------------------------------------------------------------------

int compare_dataset(const char * label, const std::vector<float> & data, uint32_t row_width,
                    bool assert_structured) {
    std::printf("%s %s elements=%zu row_width=%u\n", label, "Pareto vs baselines", data.size(),
                row_width);
    static const double kTargets[] = {0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004,
                                      0.005, 0.0065, 0.008, 0.01, 0.013, 0.016,
                                      0.02, 0.025, 0.03, 0.04, 0.05, 0.065,
                                      0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4};
    const std::vector<SweepPoint> ours =
        sweep_ours(data, row_width, kTargets, sizeof(kTargets) / sizeof(kTargets[0]));
    std::printf("    ours sweep:");
    for (const SweepPoint & p : ours) {
        std::printf(" (%llu,%.4g)", static_cast<unsigned long long>(p.bytes), p.err);
    }
    std::printf("\n");

    std::vector<Baseline> bases;
    bases.push_back(baseline_kvql(data, 8));
    bases.push_back(baseline_kvql(data, 4));
    bases.push_back(baseline_kvre(data, 8, row_width));
    bases.push_back(baseline_kvre(data, 4, row_width));
    bases.push_back(baseline_naive(data, 8));
    bases.push_back(baseline_naive(data, 4));
    bases.push_back(baseline_outlier4(data));
    bases.push_back(baseline_entropy8(data));

    int wins = 0;
    for (const Baseline & b : bases) {
        if (!b.valid) {
            std::printf("    %-16s NODATA:baseline-failed\n", b.name);
            continue;
        }
        wins += report_baseline(b, ours, data, row_width);
    }
    if (wins == 0) std::printf("    Pareto: no improvement claimed (honest negative)\n");
    if (assert_structured) CHECK(wins >= 1);
    return wins;
}

void test_pareto_synthetic() {
    std::printf("[SYNTHETIC] Pareto sweep (structured / heavy-tail / random / row-scaled)\n");
    const std::vector<float> structured = make_structured(64, 64);
    const std::vector<float> heavy = make_heavy_tail(64, 64);
    const std::vector<float> random = make_random(64, 64);
    const std::vector<float> rowscaled = make_row_scaled(64, 64);
    compare_dataset("[SYNTHETIC]", structured, 64, true);
    compare_dataset("[SYNTHETIC]", heavy, 64, true);
    compare_dataset("[SYNTHETIC]", rowscaled, 64, true);
    const int random_wins = compare_dataset("[SYNTHETIC]", random, 64, false);
    std::printf("    [SYNTHETIC] random-data Pareto wins=%d (negative is acceptable)\n", random_wins);
}

// ---------------------------------------------------------------------------
// Captured KV (read-only)
// ---------------------------------------------------------------------------

uint32_t rd32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

bool load_capture(const std::string & path, std::vector<float> & out,
                  uint32_t & rows_out, uint32_t & width_out, std::string & why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        why = "NODATA:capture-missing";
        return false;
    }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
    if (buf.size() < 36) { why = "RED:truncated-data"; return false; }
    static const char kMagic[8] = { 'K', 'V', 'E', 'X', '0', '0', '0', '1' };
    if (std::memcmp(buf.data(), kMagic, 8) != 0) { why = "RED:bad-magic"; return false; }
    const uint32_t version = rd32(buf.data() + 8);
    const uint32_t slots = rd32(buf.data() + 12);
    const uint32_t tokens = rd32(buf.data() + 16);
    const uint32_t heads = rd32(buf.data() + 20);
    const uint32_t head_dim = rd32(buf.data() + 24);
    const uint32_t v_trans = rd32(buf.data() + 28);
    const uint32_t reserved = rd32(buf.data() + 32);
    if (version != 1 || v_trans > 1 || reserved != 0 || slots == 0 || tokens == 0 ||
        heads == 0 || head_dim == 0) {
        why = "RED:malformed-extract";
        return false;
    }
    const uint64_t mat_elems = static_cast<uint64_t>(tokens) * heads * head_dim;
    const uint64_t need = 36ull + static_cast<uint64_t>(slots) * 12ull +
                          static_cast<uint64_t>(slots) * 2ull * mat_elems * 4ull;
    if (need != buf.size()) { why = "RED:truncated-or-trailing"; return false; }

    out.clear();
    out.reserve(static_cast<size_t>(slots) * 2ull * tokens * heads * head_dim);
    size_t off = 36;
    for (uint32_t s = 0; s < slots; ++s) {
        const uint32_t attn = rd32(buf.data() + off);
        const uint32_t r = rd32(buf.data() + off + 4);
        const uint32_t c = rd32(buf.data() + off + 8);
        off += 12;
        if (attn != s || r != tokens || c != heads * head_dim) {
            why = "RED:malformed-extract";
            return false;
        }
        for (int role = 0; role < 2; ++role) {
            for (uint32_t t = 0; t < tokens; ++t) {
                for (uint32_t h = 0; h < heads; ++h) {
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        const size_t at = off + (static_cast<size_t>(t) * heads + h) * head_dim * 4 +
                                          static_cast<size_t>(d) * 4;
                        float v = 0.0f;
                        std::memcpy(&v, buf.data() + at, sizeof(v));
                        if (!std::isfinite(v)) { why = "NODATA:non-finite-capture"; return false; }
                        out.push_back(v);
                    }
                }
            }
            off += static_cast<size_t>(mat_elems) * 4;
        }
    }
    rows_out = slots * 2 * tokens * heads;
    width_out = head_dim;
    why = "OBSERVED";
    return true;
}

void test_captured() {
    const char * env = std::getenv("CYBER_KV_CAPTURE");
    const std::string path = env != nullptr ? std::string(env)
                                           : std::string("/tmp/opencode/r214/capture/kv_extract.bin");
    std::vector<float> data;
    uint32_t rows = 0;
    uint32_t width = 0;
    std::string why;
    if (!load_capture(path, data, rows, width, why)) {
        std::printf("[CAPTURED] %s (%s)\n", why.c_str(), path.c_str());
        return;
    }
    std::printf("[CAPTURED] OBSERVED rows=%u width=%u elements=%zu sha256=%s\n",
                rows, width, data.size(),
                kv_mp_sha256_hex(data.data(), data.size() * sizeof(float)).c_str());
    compare_dataset("[CAPTURED]", data, width, true);

    // Additive v2 (extended rungs + compact metadata) against v1 at the same
    // budgets used by the R291 registry entries.
    for (double budget : {0.005, 0.05}) {
        KvMpConfig c;
        c.row_width = width;
        c.tile_size = 64;
        c.max_rel_error = budget;
        std::vector<uint8_t> w1;
        KvMpStats s1;
        CHECK(kv_mp_encode(data.data(), data.size(), c, w1, &s1) == KvMpStatus::Ok);
        c.wire_version = kKvMpWireVersionExtended;
        c.compact_metadata = true;
        c.allow_w10 = c.allow_w12 = c.allow_w16 = true;
        std::vector<uint8_t> w2;
        KvMpStats s2;
        CHECK(kv_mp_encode(data.data(), data.size(), c, w2, &s2) == KvMpStatus::Ok);
        const double delta = 100.0 * (static_cast<double>(w2.size()) -
                                     static_cast<double>(w1.size())) /
                            static_cast<double>(w1.size());
        std::printf("    [CAPTURED] budget=%.3g v1 wire=%llu err=%.6g | v2 wire=%llu err=%.6g (%+.1f%%)\n",
                    budget, static_cast<unsigned long long>(w1.size()), s1.rel_frobenius_error,
                    static_cast<unsigned long long>(w2.size()), s2.rel_frobenius_error, delta);
        CHECK(w2.size() <= w1.size());
        CHECK(s2.rel_frobenius_error <= budget * (1.0 + 1e-6) + 1e-12);
        std::vector<float> back;
        CHECK(kv_mp_decode(w2.data(), w2.size(), back) == KvMpStatus::Ok);
        CHECK(rel_frobenius(data, back) <= budget * (1.0 + 1e-6) + 1e-12);
    }
}

} // namespace

int main() {
    std::printf("kv_mixed_precision_codec: classical CPU, no quantum claim\n");
    test_status_and_config();
    test_roundtrip_and_budget();
    test_v2_extended_and_metadata();
    test_typed_failures();
    test_pareto_synthetic();
    test_captured();
    std::printf("%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
