// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_compressed_dot; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (direct compressed-KV dot kernel from standard Hadamard/quantization algebra).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the direct compressed-KV dot kernel.
// Zero external test framework dependencies.
//
// ALL fixtures are SYNTHETIC: deterministic LCG data and hand-crafted KVQL
// wires built in this file. The kernel is classical CPU code; nothing here
// claims quantum advantage.

#include "cyber_llama/kv_compressed_dot.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvdot;

// --- deterministic synthetic data -------------------------------------------

uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

std::vector<float> make_random(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) x = next_val(-1.0f, 1.0f);
    return v;
}

std::vector<float> make_outlier(size_t n) {
    std::vector<float> v = make_random(n);
    v[n / 3] = 40.0f;
    return v;
}

bool close(double a, double b, double tol) {
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= tol * scale;
}

double dot_f64(const std::vector<float> & a, const std::vector<float> & b) {
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return acc;
}

bool same_bits(double a, double b) {
    uint64_t x = 0, y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

// --- local normalized Hadamard (test oracle, same definition as KVQL) -------

void fwht_norm(std::vector<float> & v, uint32_t n) {
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += len << 1) {
            for (uint32_t j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
    }
}

// --- KVQL wire builder (mirrors the documented layout, test-local) ----------

void push_u16(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void push_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void push_f32(std::vector<uint8_t> & out, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(out, bits);
}

void write_u32(std::vector<uint8_t> & w, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) w[off + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

void write_u64(std::vector<uint8_t> & w, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) w[off + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

uint64_t fnv_seed() { return 14695981039346656037ULL; }

uint64_t fnv_bytes(uint64_t h, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t wire_checksum(const std::vector<uint8_t> & wire) {
    uint64_t h = fnv_bytes(fnv_seed(), wire.data(), 32);
    return fnv_bytes(h, wire.data() + 40, wire.size() - 40);
}

// Recompute payload_bytes and checksum after a mutation.
void reseal(std::vector<uint8_t> & wire) {
    write_u64(wire, 24, wire.size() - 40);
    write_u64(wire, 32, wire_checksum(wire));
}

struct WireSpec {
    uint32_t bs = 32;
    uint32_t elements = 0;
    uint8_t bits = 8;
    bool asym = false;
    bool rotate = true;
    bool codebook = false;
    bool raw = false;
    std::vector<uint32_t> codes; // blocks * bs
    std::vector<float> scales;   // per block
    std::vector<float> offsets;  // per block (asymmetric)
    std::vector<float> levels;   // codebook
    std::vector<float> raw_values;
};

std::vector<uint8_t> build_wire(const WireSpec & spec) {
    const uint32_t blocks =
        (spec.elements + spec.bs - 1u) / spec.bs;
    std::vector<uint8_t> payload;
    if (spec.raw) {
        for (float v : spec.raw_values) push_f32(payload, v);
    } else {
        if (spec.codebook) {
            push_u16(payload, static_cast<uint16_t>(spec.levels.size()));
            for (float level : spec.levels) push_f32(payload, level);
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            push_f32(payload, spec.scales[b]);
            if (spec.asym) push_f32(payload, spec.offsets[b]);
            uint32_t acc = 0;
            int nbits = 0;
            for (uint32_t i = 0; i < spec.bs; ++i) {
                acc |= spec.codes[static_cast<size_t>(b) * spec.bs + i] << nbits;
                nbits += spec.bits;
                while (nbits >= 8) {
                    payload.push_back(static_cast<uint8_t>(acc & 0xFFu));
                    acc >>= 8;
                    nbits -= 8;
                }
            }
            if (nbits > 0) payload.push_back(static_cast<uint8_t>(acc & 0xFFu));
        }
    }

    std::vector<uint8_t> wire(40, 0);
    wire[0] = 'K'; wire[1] = 'V'; wire[2] = 'Q'; wire[3] = 'L';
    wire[4] = 1; wire[5] = 0;
    uint8_t flags = 0;
    if (!spec.raw && spec.rotate) flags |= 0x01u;
    if (spec.asym) flags |= 0x02u;
    if (spec.raw) flags |= 0x04u;
    if (spec.codebook) flags |= 0x08u;
    wire[6] = flags;
    wire[7] = spec.raw ? 0u : spec.bits;
    write_u32(wire, 8, spec.bs);
    write_u32(wire, 12, spec.elements);
    write_u32(wire, 16, blocks);
    write_u32(wire, 20, 0);
    write_u64(wire, 24, payload.size());
    wire.insert(wire.end(), payload.begin(), payload.end());
    write_u64(wire, 32, wire_checksum(wire));
    return wire;
}

// Quantize synthetic data exactly like the KVQL encoder (test oracle), then
// emit the wire plus the reconstruction the decoder would produce.
struct Quantized {
    std::vector<uint8_t> wire;
    std::vector<float> recon;
    std::vector<float> scales;
};

Quantized quantize_data(const std::vector<float> & data, uint32_t bs, uint8_t bits,
                        bool asym, bool rotate, const std::vector<float> & levels = {}) {
    WireSpec spec;
    spec.bs = bs;
    spec.elements = static_cast<uint32_t>(data.size());
    spec.bits = bits;
    spec.asym = asym;
    spec.rotate = rotate;
    spec.codebook = !levels.empty();
    spec.levels = levels;

    const uint32_t blocks = (spec.elements + bs - 1u) / bs;
    spec.codes.assign(static_cast<size_t>(blocks) * bs, 0);
    spec.scales.assign(blocks, 0.0f);
    spec.offsets.assign(blocks, 0.0f);

    Quantized q;
    q.recon.assign(data.size(), 0.0f);
    const double qmax_sym = static_cast<double>((1u << (bits - 1)) - 1u);
    const double qmax_asym = static_cast<double>((1u << bits) - 1u);

    for (uint32_t b = 0; b < blocks; ++b) {
        const size_t base = static_cast<size_t>(b) * bs;
        const uint32_t count =
            static_cast<uint32_t>(std::min<size_t>(bs, data.size() - base));
        std::vector<float> block(bs, 0.0f);
        for (uint32_t i = 0; i < count; ++i) block[i] = data[base + i];
        if (rotate) fwht_norm(block, bs);

        const uint32_t range_n = rotate ? bs : count;
        double mn = block[0], mx = block[0], maxabs = std::fabs(block[0]);
        for (uint32_t i = 1; i < range_n; ++i) {
            mn = std::min<double>(mn, block[i]);
            mx = std::max<double>(mx, block[i]);
            maxabs = std::max(maxabs, static_cast<double>(std::fabs(block[i])));
        }

        std::vector<float> rec(bs, 0.0f);
        if (!levels.empty()) {
            const double scale = maxabs;
            spec.scales[b] = static_cast<float>(scale);
            for (uint32_t i = 0; i < bs; ++i) {
                const double x = scale > 0.0 ? block[i] / scale : 0.0;
                size_t best = 0;
                double best_d = std::numeric_limits<double>::infinity();
                for (size_t k = 0; k < levels.size(); ++k) {
                    const double d = std::fabs(x - levels[k]);
                    if (d < best_d) { best_d = d; best = k; }
                }
                spec.codes[static_cast<size_t>(b) * bs + i] =
                    static_cast<uint32_t>(best);
                rec[i] = static_cast<float>(levels[best] * scale);
            }
        } else if (asym) {
            const double offset = mn;
            const double scale = (mx - mn) / qmax_asym;
            spec.scales[b] = static_cast<float>(scale);
            spec.offsets[b] = static_cast<float>(offset);
            for (uint32_t i = 0; i < bs; ++i) {
                long code = 0;
                if (scale > 0.0) {
                    code = static_cast<long>(std::nearbyint((block[i] - offset) / scale));
                    code = std::max(0L, std::min(static_cast<long>(qmax_asym), code));
                }
                spec.codes[static_cast<size_t>(b) * bs + i] =
                    static_cast<uint32_t>(code);
                rec[i] = static_cast<float>(code * scale + offset);
            }
        } else {
            const double scale = maxabs / qmax_sym;
            spec.scales[b] = static_cast<float>(scale);
            for (uint32_t i = 0; i < bs; ++i) {
                long code = static_cast<long>(qmax_sym);
                if (scale > 0.0) {
                    code = static_cast<long>(std::nearbyint(block[i] / scale)) +
                           static_cast<long>(qmax_sym);
                    code = std::max(0L, std::min(static_cast<long>(2 * qmax_sym), code));
                }
                spec.codes[static_cast<size_t>(b) * bs + i] =
                    static_cast<uint32_t>(code);
                rec[i] = static_cast<float>((code - qmax_sym) * scale);
            }
        }
        if (rotate) fwht_norm(rec, bs);
        for (uint32_t i = 0; i < count; ++i) q.recon[base + i] = rec[i];
    }
    q.wire = build_wire(spec);
    q.scales = spec.scales;
    return q;
}

// --- tests ------------------------------------------------------------------

void test_hand_case_symmetric_rotated() {
    std::printf("[synthetic] hand case: symmetric int8, rotated, 2 blocks\n");
    const std::vector<float> k = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f,
                                 0.5f, -0.5f, 2.0f, -2.0f};
    const std::vector<float> q = {1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4};
    const Quantized z = quantize_data(k, 8, 8, false, true);

    double direct = 0.0, control = 0.0, exact = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), 12, z.wire.data(), z.wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    CHECK(kv_dequant_dot_control(q.data(), 12, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);
    exact = dot_f64(q, k);

    CHECK(close(direct, control, 1e-6));
    CHECK(std::fabs(direct - exact) <= bound.abs_bound + 1e-9);
    CHECK(bound.abs_bound > 0.0);
    CHECK(bound.l1_term <= bound.l2_term + 1e-9);
    CHECK(stats.blocks == 2 && stats.blocks_direct == 2);
    CHECK(stats.dequant_values == 0 && !stats.fallback && stats.rotated);
    CHECK(stats.int_macs == 16);
    CHECK(kv_dot_status_reason(KvDotStatus::Ok) == std::string("OK"));
}

void test_hand_case_no_rotation() {
    std::printf("[synthetic] hand case: symmetric int8, unrotated, ragged tail\n");
    const std::vector<float> k = {1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11};
    const std::vector<float> q = {0.5f, -1, 2, -3, 4, -5, 6, -7, 8, -9, 10};
    const Quantized z = quantize_data(k, 8, 8, false, false);
    double direct = 0.0, control = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), 11, z.wire.data(), z.wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    CHECK(kv_dequant_dot_control(q.data(), 11, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);
    CHECK(close(direct, control, 1e-6));
    CHECK(std::fabs(direct - dot_f64(q, k)) <= bound.abs_bound + 1e-9);
    CHECK(!stats.rotated);
    // Ragged tail: only the logical 11 codes are touched, not the 16 packed.
    CHECK(stats.int_macs == 11);
}

void test_int4_asymmetric_rotated() {
    std::printf("[synthetic] int4 asymmetric, rotated, ragged tail\n");
    const std::vector<float> k = make_outlier(20);
    const std::vector<float> q = make_random(20);
    const Quantized z = quantize_data(k, 8, 4, true, true);
    double direct = 0.0, control = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), 20, z.wire.data(), z.wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    CHECK(kv_dequant_dot_control(q.data(), 20, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);
    CHECK(close(direct, control, 1e-5));
    CHECK(std::fabs(direct - dot_f64(q, k)) <= bound.abs_bound + 1e-9);
    CHECK(stats.blocks == 3 && stats.blocks_direct == 3);
    CHECK(bound.eps_max <= 0.5 * *std::max_element(z.scales.begin(), z.scales.end()) + 1e-12);
}

void test_int8_asymmetric_unrotated_ragged() {
    std::printf("[synthetic] int8 asymmetric, unrotated, ragged tail\n");
    const std::vector<float> k = make_random(13);
    const std::vector<float> q = make_random(13);
    const Quantized z = quantize_data(k, 8, 8, true, false);
    double direct = 0.0, control = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), 13, z.wire.data(), z.wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    CHECK(kv_dequant_dot_control(q.data(), 13, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);
    CHECK(close(direct, control, 1e-6));
    CHECK(std::fabs(direct - dot_f64(q, k)) <= bound.abs_bound + 1e-9);
    CHECK(stats.int_macs == 13);
}

void test_zero_scale_is_exact() {
    std::printf("[synthetic] zero-scale block is exact and bound-free\n");
    const std::vector<float> k(12, 0.0f);
    const std::vector<float> q = make_random(12);
    const Quantized z = quantize_data(k, 8, 8, false, true);
    double direct = 0.0, control = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), 12, z.wire.data(), z.wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    CHECK(kv_dequant_dot_control(q.data(), 12, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);
    CHECK(direct == 0.0);
    CHECK(control == 0.0);
    CHECK(bound.quant_term == 0.0);
}

void test_codebook_direct() {
    std::printf("[synthetic] codebook (non-uniform levels), rotated\n");
    const std::vector<float> levels = {-1.0f, -0.25f, 0.1f, 0.6f, 1.0f};
    const std::vector<float> k = make_outlier(20);
    const std::vector<float> q = make_random(20);
    const Quantized z = quantize_data(k, 8, 3, false, true, levels);
    double direct = 0.0, control = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), 20, z.wire.data(), z.wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    CHECK(kv_dequant_dot_control(q.data(), 20, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);
    CHECK(close(direct, control, 1e-5));
    CHECK(std::fabs(direct - dot_f64(q, k)) <= bound.abs_bound + 1e-9);
    CHECK(stats.blocks_direct == 3 && !stats.fallback);
}

void test_query_rotation_equivalence() {
    std::printf("[synthetic] query rotation: H(H(q)) = q and plan reuse\n");
    const uint32_t dim = 12;
    const uint32_t bs = 8;
    const std::vector<float> q = make_random(dim);
    KvQueryPlan plan;
    CHECK(kv_plan_query(q.data(), dim, bs, true, plan) == KvDotStatus::Ok);
    CHECK(plan.is_rotated);
    CHECK(plan.rotated.size() == 16); // padded to whole blocks
    CHECK(plan.query.size() == dim);
    // Rotate the padded plan again, block by block: must recover the padded q.
    std::vector<float> roundtrip = plan.rotated;
    for (uint32_t off = 0; off < 16; off += bs) {
        std::vector<float> block(roundtrip.begin() + off, roundtrip.begin() + off + bs);
        fwht_norm(block, bs);
        for (uint32_t i = 0; i < bs; ++i) roundtrip[off + i] = block[i];
    }
    for (uint32_t i = 0; i < dim; ++i) {
        CHECK_MSG(close(roundtrip[i], q[i], 1e-5), "H(H(q)) != q at " + std::to_string(i));
    }
    for (uint32_t i = dim; i < 16; ++i) {
        CHECK(close(roundtrip[i], 0.0, 1e-5));
    }

    const std::vector<float> k = make_random(dim);
    const Quantized z = quantize_data(k, bs, 8, true, true);
    double via_plan = 0.0, via_entry = 0.0;
    CHECK(kv_compressed_dot_with_plan(plan, z.wire.data(), z.wire.size(),
                                     kv_dot_adapter_uniform(), via_plan) ==
          KvDotStatus::Ok);
    CHECK(kv_compressed_dot_auto(q.data(), dim, z.wire.data(), z.wire.size(),
                                 via_entry) == KvDotStatus::Ok);
    CHECK(same_bits(via_plan, via_entry));
}

void test_error_bound_holds() {
    std::printf("[synthetic] error bound holds across widths/modes/seeds\n");
    int checked = 0;
    for (int seed = 0; seed < 6; ++seed) {
        for (uint8_t bits : {4, 8}) {
            for (bool asym : {false, true}) {
                for (bool rotate : {true, false}) {
                    const std::vector<float> k = seed % 2 ? make_outlier(96) : make_random(96);
                    const std::vector<float> q = make_random(96);
                    const Quantized z = quantize_data(k, 32, bits, asym, rotate);
                    double direct = 0.0;
                    KvDotErrorBound bound;
                    CHECK(kv_compressed_dot_auto(q.data(), 96, z.wire.data(),
                                                 z.wire.size(), direct, &bound) ==
                          KvDotStatus::Ok);
                    const double exact = dot_f64(q, k);
                    CHECK(std::fabs(direct - exact) <= bound.abs_bound + 1e-9);
                    CHECK(bound.l1_term <= bound.l2_term + 1e-9);
                    CHECK(bound.blocks == 3);
                    ++checked;
                }
            }
        }
    }
    CHECK(checked == 48);
}

void test_ops_and_bytes_and_speed() {
    std::printf("[synthetic] operation/byte accounting and plan-reuse speed\n");
    const uint32_t dim = 1024;
    const std::vector<float> k = make_random(dim);
    const std::vector<float> q = make_random(dim);
    const Quantized z = quantize_data(k, 128, 4, false, true);
    double direct = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), dim, z.wire.data(), z.wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    uint64_t decoded = 0;
    double control = 0.0;
    CHECK(kv_dequant_dot_control(q.data(), dim, z.wire.data(), z.wire.size(),
                                 control, &decoded) == KvDotStatus::Ok);
    CHECK(close(direct, control, 1e-5));
    CHECK(stats.int_macs == dim);
    CHECK(stats.dequant_values == 0);
    CHECK(stats.code_bytes == uint64_t(dim) * 4u / 8u); // 4-bit packed
    CHECK(stats.code_bytes + stats.meta_bytes < uint64_t(dim) * 4u);
    CHECK(decoded == dim);
    CHECK(stats.blocks_direct == 8 && stats.blocks_fallback == 0);

    // Reuse one rotated query across many KV rows (the attention pattern).
    const int rows = 128;
    std::vector<std::vector<uint8_t>> wires;
    std::vector<std::vector<float>> ks;
    for (int r = 0; r < rows; ++r) {
        ks.push_back(make_random(dim));
        wires.push_back(quantize_data(ks.back(), 128, 4, false, true).wire);
    }
    KvQueryPlan plan;
    CHECK(kv_plan_query(q.data(), dim, 128, true, plan) == KvDotStatus::Ok);

    const auto t0 = std::chrono::steady_clock::now();
    double acc_direct = 0.0;
    for (int r = 0; r < rows; ++r) {
        double d = 0.0;
        CHECK(kv_compressed_dot_with_plan(plan, wires[r].data(), wires[r].size(),
                                         kv_dot_adapter_uniform(), d) == KvDotStatus::Ok);
        acc_direct += d;
    }
    const auto t1 = std::chrono::steady_clock::now();
    double acc_control = 0.0;
    for (int r = 0; r < rows; ++r) {
        double d = 0.0;
        CHECK(kv_dequant_dot_control(q.data(), dim, wires[r].data(), wires[r].size(), d) ==
              KvDotStatus::Ok);
        acc_control += d;
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double t_direct = std::chrono::duration<double>(t1 - t0).count();
    const double t_control = std::chrono::duration<double>(t2 - t1).count();
    std::printf("  perf %d rows x %u dim b4: direct %.3f ms, dequant-dot %.3f ms\n",
                rows, dim, t_direct * 1e3, t_control * 1e3);
    CHECK(close(acc_direct, acc_control, 1e-4));
    CHECK(t_direct < t_control * 1.5 + 1e-4); // direct is not slower
}

void test_fallback_paths() {
    std::printf("[synthetic] fallback on unsupported adapter, fail-closed otherwise\n");
    const std::vector<float> levels = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
    const std::vector<float> k = make_random(20);
    const std::vector<float> q = make_random(20);
    const Quantized z = quantize_data(k, 8, 3, false, true, levels);
    double control = 0.0;
    CHECK(kv_dequant_dot_control(q.data(), 20, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);

    // Uniform adapter cannot read codebook blocks: falls back by default.
    double dot = 0.0;
    KvDotStats stats;
    CHECK(kv_compressed_dot(q.data(), 20, z.wire.data(), z.wire.size(),
                            kv_dot_adapter_uniform(), dot, nullptr, &stats) ==
          KvDotStatus::Ok);
    CHECK(stats.fallback && stats.blocks_fallback == 3);
    CHECK(stats.dequant_values == 20);
    CHECK(close(dot, control, 1e-6));

    // Same with the fallback disabled: typed NODATA, never a silent zero.
    KvDotOptions no_fallback;
    no_fallback.fallback_to_dequant = false;
    dot = 123.0;
    CHECK(kv_compressed_dot(q.data(), 20, z.wire.data(), z.wire.size(),
                            kv_dot_adapter_uniform(), dot, nullptr, &stats,
                            no_fallback) == KvDotStatus::UnsupportedFormat);
    CHECK(dot == 123.0); // untouched on failure
    CHECK(stats.status == KvDotStatus::UnsupportedFormat);
    CHECK(kv_dot_status_reason(KvDotStatus::UnsupportedFormat) ==
          std::string("NODATA:unsupported-format"));

    // A codebook with more levels than the direct adapter allows falls back.
    std::vector<float> many_levels(300);
    for (size_t i = 0; i < many_levels.size(); ++i) {
        many_levels[i] = -1.0f + 2.0f * static_cast<float>(i) / 299.0f;
    }
    const Quantized big = quantize_data(k, 8, 9, false, true, many_levels);
    CHECK(kv_compressed_dot_auto(q.data(), 20, big.wire.data(), big.wire.size(),
                                 dot, nullptr, &stats) == KvDotStatus::Ok);
    CHECK(stats.fallback);

    // Raw adapter on a quantized wire is refused even with the fallback on.
    CHECK(kv_compressed_dot(q.data(), 20, z.wire.data(), z.wire.size(),
                            kv_dot_adapter_raw_f32(), dot, nullptr, &stats) ==
          KvDotStatus::UnsupportedFormat);
}

void test_raw_f32() {
    std::printf("[synthetic] raw f32 baseline (no rotation, ragged)\n");
    const std::vector<float> k = make_random(10);
    const std::vector<float> q = make_random(10);
    WireSpec spec;
    spec.raw = true;
    spec.bs = 32;
    spec.elements = 10;
    spec.raw_values = k;
    const std::vector<uint8_t> wire = build_wire(spec);
    double direct = 0.0;
    KvDotErrorBound bound;
    KvDotStats stats;
    CHECK(kv_compressed_dot_auto(q.data(), 10, wire.data(), wire.size(),
                                 direct, &bound, &stats) == KvDotStatus::Ok);
    CHECK(close(direct, dot_f64(q, k), 1e-12));
    CHECK(!stats.rotated);
    CHECK(bound.quant_term == 0.0);
    CHECK(bound.abs_bound < 1e-9);
    CHECK(stats.dequant_values == 0);
}

void test_custom_adapter_pluggable() {
    std::printf("[synthetic] external adapter seam is used\n");
    class CountingAdapter final : public KvDotAdapter {
    public:
        explicit CountingAdapter(const KvDotAdapter & inner) : inner_(inner) {}
        const char * name() const override { return "test-counting"; }
        KvDotFormat format() const override { return inner_.format(); }
        bool supports(const KvCodeBlock & b) const override { return inner_.supports(b); }
        KvDotStatus block_dot(const float * q, const KvCodeBlock & b, double & dot,
                              KvDotErrorBound & bound) const override {
            ++calls;
            return inner_.block_dot(q, b, dot, bound);
        }
        KvDotStatus block_dequant(const KvCodeBlock & b, float * out,
                                  uint32_t cap) const override {
            return inner_.block_dequant(b, out, cap);
        }
        mutable int calls = 0;
    private:
        const KvDotAdapter & inner_;
    };

    const std::vector<float> k = make_random(20);
    const std::vector<float> q = make_random(20);
    const Quantized z = quantize_data(k, 8, 8, false, true);
    CountingAdapter counter(kv_dot_adapter_uniform());
    double dot = 0.0;
    CHECK(kv_compressed_dot(q.data(), 20, z.wire.data(), z.wire.size(),
                            counter, dot) == KvDotStatus::Ok);
    CHECK(counter.calls == 3);
    double control = 0.0;
    CHECK(kv_dequant_dot_control(q.data(), 20, z.wire.data(), z.wire.size(),
                                 control) == KvDotStatus::Ok);
    CHECK(close(dot, control, 1e-6));
}

void test_guards() {
    std::printf("[synthetic] guards: null/shape/rotate/scale/tamper/truncation\n");
    const std::vector<float> k = make_random(12);
    const std::vector<float> q = make_random(12);
    const Quantized z = quantize_data(k, 8, 8, false, true);
    const KvDotAdapter & ad = kv_dot_adapter_uniform();
    double dot = 0.0;
    KvDotStats stats;

    CHECK(kv_compressed_dot(nullptr, 12, z.wire.data(), z.wire.size(), ad, dot) ==
          KvDotStatus::InvalidArgument);
    CHECK(kv_compressed_dot(q.data(), 0, z.wire.data(), z.wire.size(), ad, dot) ==
          KvDotStatus::InvalidArgument);
    CHECK(kv_compressed_dot(q.data(), 12, nullptr, 0, ad, dot) ==
          KvDotStatus::InvalidArgument);
    CHECK(kv_compressed_dot(q.data(), 12, z.wire.data(), 20, ad, dot) ==
          KvDotStatus::TruncatedWire);

    // Bad magic.
    std::vector<uint8_t> w = z.wire;
    w[0] = 'X';
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::BadMagic);

    // Bad version.
    w = z.wire;
    w[4] = 2;
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::UnsupportedVersion);

    // Unknown flag bits.
    w = z.wire;
    w[6] |= 0x10u;
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::MalformedPayload);

    // Block size zero / non power of two while rotated.
    w = z.wire;
    write_u32(w, 8, 0);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::InvalidArgument);
    w = z.wire;
    write_u32(w, 8, 12);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::MalformedPayload);

    // Block count inconsistent with elements.
    w = z.wire;
    write_u32(w, 16, 3);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::ShapeMismatch);

    // Payload length lies beyond the buffer / differs from the buffer.
    w = z.wire;
    write_u64(w, 24, w.size() - 40 + 1);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::TruncatedWire);
    w = z.wire;
    write_u64(w, 24, w.size() - 40 - 1);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::MalformedPayload);

    // Checksum tamper: flip one payload byte.
    w = z.wire;
    w[45] ^= 0xFFu;
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot, nullptr,
                            &stats) == KvDotStatus::ChecksumMismatch);
    CHECK(stats.status == KvDotStatus::ChecksumMismatch);
    CHECK(kv_dot_status_reason(KvDotStatus::ChecksumMismatch) ==
          std::string("RED:checksum-mismatch"));
    // Checksum verification can be opted out (payload then parses).
    KvDotOptions no_checksum;
    no_checksum.verify_checksum = false;
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot, nullptr,
                            nullptr, no_checksum) == KvDotStatus::Ok);

    // Non-finite / negative scale.
    w = z.wire;
    const uint32_t nan_bits = 0x7FC00000u;
    write_u32(w, 40, nan_bits);
    reseal(w);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::InvalidScale);
    w = z.wire;
    const uint32_t neg_bits = 0xBF800000u; // -1.0
    write_u32(w, 40, neg_bits);
    reseal(w);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::InvalidScale);

    // Truncated block payload with a self-consistent header/checksum.
    w = z.wire;
    w.resize(w.size() - 2);
    reseal(w);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::TruncatedWire);

    // Non-finite query.
    std::vector<float> bad_q = q;
    bad_q[3] = std::numeric_limits<float>::infinity();
    CHECK(kv_compressed_dot(bad_q.data(), 12, z.wire.data(), z.wire.size(), ad, dot) ==
          KvDotStatus::NonFiniteInput);

    // Dimension mismatch against the wire element count.
    CHECK(kv_compressed_dot(q.data(), 11, z.wire.data(), z.wire.size(), ad, dot) ==
          KvDotStatus::ShapeMismatch);

    // Plan built for another block size / rotation state is rejected.
    KvQueryPlan plan;
    CHECK(kv_plan_query(q.data(), 12, 16, true, plan) == KvDotStatus::Ok);
    CHECK(kv_compressed_dot_with_plan(plan, z.wire.data(), z.wire.size(), ad, dot) ==
          KvDotStatus::ShapeMismatch);
    CHECK(kv_plan_query(q.data(), 12, 8, false, plan) == KvDotStatus::Ok);
    CHECK(kv_compressed_dot_with_plan(plan, z.wire.data(), z.wire.size(), ad, dot) ==
          KvDotStatus::ShapeMismatch);

    // Codebook wire with the asymmetric flag set: malformed.
    const Quantized cb = quantize_data(k, 8, 3, false, true,
                                      {-1.0f, 0.0f, 1.0f});
    w = cb.wire;
    w[6] |= 0x02u;
    reseal(w);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::MalformedPayload);

    // Non-finite codebook level.
    w = cb.wire;
    write_u32(w, 42, nan_bits); // first level after the u16 count
    reseal(w);
    CHECK(kv_compressed_dot(q.data(), 12, w.data(), w.size(), ad, dot) ==
          KvDotStatus::MalformedPayload);

    // Code index outside the codebook: adapter fails closed.
    WireSpec bad_cb;
    bad_cb.bs = 8;
    bad_cb.elements = 8;
    bad_cb.bits = 3;
    bad_cb.rotate = false;
    bad_cb.codebook = true;
    bad_cb.levels = {-1.0f, 0.0f, 1.0f};
    bad_cb.codes = {0, 1, 2, 5, 0, 1, 2, 0};
    bad_cb.scales = {1.0f};
    const std::vector<uint8_t> bad_wire = build_wire(bad_cb);
    CHECK(kv_compressed_dot(q.data(), 8, bad_wire.data(), bad_wire.size(),
                            kv_dot_adapter_codebook(), dot) ==
          KvDotStatus::MalformedPayload);
}

void test_determinism_and_receipt() {
    std::printf("[synthetic] determinism and canonical receipt digest\n");
    const std::vector<float> k = make_random(40);
    const std::vector<float> q = make_random(40);
    const Quantized z = quantize_data(k, 16, 4, true, true);

    double d1 = 0.0, d2 = 0.0;
    KvDotErrorBound b1, b2;
    KvDotStats s1, s2;
    CHECK(kv_compressed_dot_auto(q.data(), 40, z.wire.data(), z.wire.size(),
                                 d1, &b1, &s1) == KvDotStatus::Ok);
    CHECK(kv_compressed_dot_auto(q.data(), 40, z.wire.data(), z.wire.size(),
                                 d2, &b2, &s2) == KvDotStatus::Ok);
    CHECK(same_bits(d1, d2));
    CHECK(same_bits(b1.abs_bound, b2.abs_bound));

    const KvDotReceipt r1 = kv_dot_receipt(s1, d1, b1.abs_bound, z.wire.size());
    const KvDotReceipt r2 = kv_dot_receipt(s2, d2, b2.abs_bound, z.wire.size());
    const std::string c1 = kv_dot_receipt_canonical(r1);
    const std::string c2 = kv_dot_receipt_canonical(r2);
    CHECK(c1 == c2);
    CHECK(c1.rfind("kvdot1 ", 0) == 0);
    CHECK(kv_dot_digest_hex(r1.digest) == kv_dot_digest_hex(r2.digest));
    CHECK(kv_dot_digest_hex(r1.digest).size() == 64);
    for (char ch : kv_dot_digest_hex(r1.digest)) {
        CHECK((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
    }

    // A different wire yields a different digest.
    const Quantized z2 = quantize_data(k, 16, 8, true, true);
    double d3 = 0.0;
    KvDotErrorBound b3;
    KvDotStats s3;
    CHECK(kv_compressed_dot_auto(q.data(), 40, z2.wire.data(), z2.wire.size(),
                                 d3, &b3, &s3) == KvDotStatus::Ok);
    const KvDotReceipt r3 = kv_dot_receipt(s3, d3, b3.abs_bound, z2.wire.size());
    CHECK(kv_dot_digest_hex(r1.digest) != kv_dot_digest_hex(r3.digest));
}

void test_multi_row_plan_reuse_identical() {
    std::printf("[synthetic] one plan, several KV rows, bit-identical results\n");
    const uint32_t dim = 36;
    const std::vector<float> q = make_random(dim);
    KvQueryPlan plan;
    CHECK(kv_plan_query(q.data(), dim, 16, true, plan) == KvDotStatus::Ok);
    for (int row = 0; row < 3; ++row) {
        const Quantized z = quantize_data(make_random(dim), 16, 8, row == 1, true);
        double reuse = 0.0, fresh = 0.0;
        CHECK(kv_compressed_dot_with_plan(plan, z.wire.data(), z.wire.size(),
                                         kv_dot_adapter_uniform(), reuse) ==
              KvDotStatus::Ok);
        CHECK(kv_compressed_dot_auto(q.data(), dim, z.wire.data(), z.wire.size(),
                                     fresh) == KvDotStatus::Ok);
        CHECK(same_bits(reuse, fresh));
    }
}

void test_status_reasons() {
    std::printf("[synthetic] typed absence strings\n");
    CHECK(kv_dot_status_reason(KvDotStatus::Ok) == std::string("OK"));
    CHECK(kv_dot_status_reason(KvDotStatus::UnsupportedFormat) ==
          std::string("NODATA:unsupported-format"));
    CHECK(kv_dot_status_reason(KvDotStatus::TruncatedWire) ==
          std::string("NODATA:truncated-wire"));
    CHECK(kv_dot_status_reason(KvDotStatus::ChecksumMismatch) ==
          std::string("RED:checksum-mismatch"));
    CHECK(kv_dot_status_reason(KvDotStatus::InvalidScale) ==
          std::string("RED:invalid-scale"));
    CHECK(kv_dot_status_reason(KvDotStatus::NonFiniteInput) ==
          std::string("RED:non-finite-input"));
    CHECK(kv_dot_ok(KvDotStatus::Ok));
    CHECK(!kv_dot_ok(KvDotStatus::UnsupportedFormat));
}

} // namespace

int main() {
    std::printf("kv_compressed_dot: SYNTHETIC fixtures only; classical CPU, no quantum claim\n");
    test_hand_case_symmetric_rotated();
    test_hand_case_no_rotation();
    test_int4_asymmetric_rotated();
    test_int8_asymmetric_unrotated_ragged();
    test_zero_scale_is_exact();
    test_codebook_direct();
    test_query_rotation_equivalence();
    test_error_bound_holds();
    test_ops_and_bytes_and_speed();
    test_fallback_paths();
    test_raw_f32();
    test_custom_adapter_pluggable();
    test_guards();
    test_determinism_and_receipt();
    test_multi_row_plan_reuse_identical();
    test_status_reasons();

    std::printf("kv_compressed_dot: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
