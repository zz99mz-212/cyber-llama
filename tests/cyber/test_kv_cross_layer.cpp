// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_cross_layer; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the classical cross-layer / cross-head
// predictive KV codec (wire format KVXL v1). Synthetic deterministic fixtures
// only; classical CPU code, no quantum or hardware speedup is claimed.
#include "cyber_llama/kv_cross_layer.hpp"

#include <algorithm>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvx;

uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

void rng_seed(uint64_t seed) { g_lcg = seed; }

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

struct LayerData {
    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    std::vector<float> values;
};

size_t index_of(const LayerData & d, uint32_t l, uint32_t h, uint32_t t, uint32_t c) {
    return ((static_cast<size_t>(l) * d.heads + h) * d.tokens + t) * d.dim + c;
}

// Shared latent factor across layers/heads so layer l is a low-rank affine
// image of layer l-1. An optional abrupt_layer breaks that structure.
LayerData make_shared_latent(uint32_t layers, uint32_t heads, uint32_t tokens, uint32_t dim,
                             uint32_t latent, float noise, int abrupt_layer) {
    LayerData d{layers, heads, tokens, dim,
                std::vector<float>(static_cast<size_t>(layers) * heads * tokens * dim, 0.0f)};
    std::vector<float> z(static_cast<size_t>(tokens) * latent);
    for (float & x : z) x = next_val(-1.0f, 1.0f);
    std::vector<float> w0(static_cast<size_t>(heads) * latent * dim);
    for (float & x : w0) x = next_val(-1.0f, 1.0f);

    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t h = 0; h < heads; ++h) {
            if (abrupt_layer >= 0 && static_cast<uint32_t>(abrupt_layer) == l) {
                for (uint32_t t = 0; t < tokens; ++t) {
                    for (uint32_t c = 0; c < dim; ++c) {
                        d.values[index_of(d, l, h, t, c)] = next_val(-1.0f, 1.0f);
                    }
                }
                continue;
            }
            for (uint32_t t = 0; t < tokens; ++t) {
                for (uint32_t c = 0; c < dim; ++c) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < latent; ++k) {
                        const double w = w0[(static_cast<size_t>(h) * latent + k) * dim + c] +
                                         0.02 * static_cast<double>(int(l) - 1) *
                                                 static_cast<double>(k + 1);
                        s += static_cast<double>(z[static_cast<size_t>(t) * latent + k]) * w;
                    }
                    s += noise * next_val(-1.0f, 1.0f);
                    d.values[index_of(d, l, h, t, c)] = static_cast<float>(s);
                }
            }
        }
    }
    return d;
}

LayerData make_random_layers(uint32_t layers, uint32_t heads, uint32_t tokens, uint32_t dim) {
    LayerData d{layers, heads, tokens, dim,
                std::vector<float>(static_cast<size_t>(layers) * heads * tokens * dim, 0.0f)};
    for (float & x : d.values) x = next_val(-1.0f, 1.0f);
    return d;
}

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double sse = 0.0;
    double energy = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        sse += e * e;
        energy += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    if (energy > 0.0) {
        return std::sqrt(sse / energy);
    }
    return sse > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
}

int32_t encode(const LayerData & d, const KvCrossLayerConfig & cfg,
               std::vector<uint8_t> & wire, KvCrossLayerStats * stats = nullptr) {
    return kv_cross_layer_compress(d.values.data(), d.layers, d.heads, d.tokens, d.dim,
                                   cfg, wire, stats);
}

KvCrossLayerConfig base_config() {
    KvCrossLayerConfig cfg;
    cfg.max_rank = 4;
    cfg.bits = 4;
    cfg.block_size = 16;
    cfg.ridge_lambda = 1e-3;
    cfg.max_rel_error = 0.25;
    cfg.min_improvement = 0.02;
    cfg.rotate_residual = true;
    cfg.allow_shared_predictor = true;
    cfg.allow_per_head_predictor = true;
    cfg.lossless_fallback = true;
    return cfg;
}

void test_shared_latent_predictor_wins() {
    rng_seed(0x51A7EDULL);
    const LayerData d = make_shared_latent(5, 4, 32, 16, 3, 0.05f, -1);
    const KvCrossLayerConfig cfg = base_config();

    std::vector<uint8_t> wire;
    KvCrossLayerStats st;
    CHECK(encode(d, cfg, wire, &st) == 0);
    CHECK(st.predictor_heads > 0u);
    CHECK(st.layers_with_predictor > 0u);
    CHECK(st.predictor_param_bytes > 0u);
    CHECK(st.memory_ratio < 1.0);
    CHECK(st.compression_ratio > 1.0);
    CHECK(st.has_error_metrics);
    CHECK(st.budget_ok);
    CHECK(st.num_layers == d.layers && st.num_heads == d.heads);
    CHECK(st.heads.size() == static_cast<size_t>(d.layers) * d.heads);
    CHECK(st.layers.size() == d.layers);

    std::vector<float> decoded;
    uint32_t ol = 0, oh = 0, ot = 0, od = 0;
    CHECK(kv_cross_layer_decompress(wire.data(), wire.size(), decoded,
                                    &ol, &oh, &ot, &od) == 0);
    CHECK(ol == d.layers && oh == d.heads && ot == d.tokens && od == d.dim);
    CHECK(decoded.size() == d.values.size());
    const double err = rel_frobenius(d.values, decoded);
    CHECK(std::isfinite(err) && err < 0.15);

    KvCrossLayerComparison cmp;
    CHECK(kv_cross_layer_compare_independent(d.values.data(), d.layers, d.heads,
                                             d.tokens, d.dim, cfg, &cmp) == 0);
    CHECK(cmp.valid);
    CHECK(cmp.equal_bits);
    CHECK(cmp.predictor_heads > 0u);
    CHECK(cmp.predictor_layers > 0u);
    CHECK(cmp.predictor_wins);
    CHECK(cmp.error_reduction > 0.0);
    CHECK(cmp.predictor_rel_error < 0.7 * cmp.independent_rel_error);
    CHECK(cmp.byte_overhead_ratio > 0.0);
    CHECK(cmp.independent_bits == cfg.bits);
    CHECK(cmp.independent_block_size == cfg.block_size);
}

void test_independent_random_honest_negative() {
    rng_seed(0xBADCAFEULL);
    const LayerData d = make_random_layers(5, 4, 32, 16);
    KvCrossLayerConfig cfg = base_config();
    cfg.min_improvement = 0.05;

    std::vector<uint8_t> wire;
    KvCrossLayerStats st;
    CHECK(encode(d, cfg, wire, &st) == 0);
    CHECK(st.predictor_heads == 0u);
    CHECK(st.layers_with_predictor == 0u);
    CHECK(st.ood_fallback_heads == 0u);
    CHECK(st.predictor_param_bytes == 0u);

    KvCrossLayerComparison cmp;
    CHECK(kv_cross_layer_compare_independent(d.values.data(), d.layers, d.heads,
                                             d.tokens, d.dim, cfg, &cmp) == 0);
    CHECK(cmp.valid);
    CHECK(!cmp.predictor_wins);
    CHECK(cmp.predictor_wire_bytes == cmp.independent_wire_bytes);
    CHECK(cmp.error_reduction == 0.0);
    CHECK(!cmp.equal_bits || cmp.predictor_rel_error >= cmp.independent_rel_error - 1e-12);
}

void test_abrupt_layer_rejected() {
    rng_seed(0xAB20B7ULL);
    const LayerData d = make_shared_latent(5, 4, 32, 16, 3, 0.05f, 2);
    const KvCrossLayerConfig cfg = base_config();

    std::vector<uint8_t> wire;
    KvCrossLayerStats st;
    CHECK(encode(d, cfg, wire, &st) == 0);
    CHECK(st.layers.size() == 5u);
    CHECK(st.layers[0].predictor_heads == 0u);
    CHECK(st.layers[2].predictor_heads == 0u);
    CHECK(st.layers[1].predictor_heads > 0u);
    CHECK(st.predictor_heads < 4u * 4u);

    std::vector<float> decoded;
    CHECK(kv_cross_layer_decompress(wire.data(), wire.size(), decoded) == 0);
    CHECK(decoded.size() == d.values.size());
    CHECK(std::isfinite(rel_frobenius(d.values, decoded)));
}

void test_shared_scope_when_per_head_disabled() {
    rng_seed(0x5A4EDULL);
    const LayerData d = make_shared_latent(5, 4, 32, 16, 3, 0.05f, -1);
    KvCrossLayerConfig cfg = base_config();
    cfg.allow_per_head_predictor = false;

    std::vector<uint8_t> wire;
    KvCrossLayerStats st;
    CHECK(encode(d, cfg, wire, &st) == 0);
    CHECK(st.shared_predictor_layers > 0u);
    CHECK(st.per_head_predictor_layers == 0u);
    CHECK(st.layers[1].scope == KvxPredictorScope::SharedAcrossHeads);
    CHECK(st.layers[1].shared_rank > 0u);

    KvCrossLayerComparison cmp;
    CHECK(kv_cross_layer_compare_independent(d.values.data(), d.layers, d.heads,
                                             d.tokens, d.dim, cfg, &cmp) == 0);
    CHECK(cmp.predictor_wins);
    CHECK(cmp.predictor_rel_error < 0.8 * cmp.independent_rel_error);
}

void test_ood_lossless_fallback_and_unsatisfiable_budget() {
    rng_seed(0xF1A5A4ULL);
    const LayerData d = make_shared_latent(4, 3, 24, 12, 3, 0.05f, -1);
    KvCrossLayerConfig cfg = base_config();
    cfg.max_rel_error = 1e-12; // impossible for lossy quantization

    std::vector<uint8_t> wire;
    KvCrossLayerStats st;
    CHECK(encode(d, cfg, wire, &st) == 0);
    CHECK(st.ood_fallback_heads > 0u);
    CHECK(st.raw_heads == d.layers * d.heads);
    CHECK(st.all_lossless_raw);
    CHECK(st.has_raw_fallback);
    CHECK(st.layers_with_predictor == 0u);
    CHECK(st.budget_ok);

    std::vector<float> decoded;
    CHECK(kv_cross_layer_decompress(wire.data(), wire.size(), decoded) == 0);
    CHECK(decoded.size() == d.values.size());
    CHECK(std::memcmp(decoded.data(), d.values.data(), sizeof(float) * d.values.size()) == 0);

    // Same tight budget with lossless fallback disabled fails closed.
    rng_seed(0xE44B0ULL);
    const LayerData d2 = make_shared_latent(3, 2, 16, 8, 2, 0.05f, -1);
    KvCrossLayerConfig cfg2 = base_config();
    cfg2.max_rel_error = 0.0;
    cfg2.lossless_fallback = false;
    std::vector<uint8_t> bad_wire(7, 0xAA);
    const int32_t rc = kv_cross_layer_compress(d2.values.data(), d2.layers, d2.heads,
                                               d2.tokens, d2.dim, cfg2, bad_wire);
    CHECK(rc == static_cast<int32_t>(KvxStatus::ErrorBudgetUnsatisfiable));
    CHECK(bad_wire.empty());
    CHECK(std::string(kvx_status_reason(KvxStatus::ErrorBudgetUnsatisfiable)) ==
          "RED:error-budget-unsatisfiable");
}

void test_predictor_geometry_bound() {
    rng_seed(0x600D1ULL);
    const LayerData d = make_random_layers(2, 1, 2, kKvxMaxPredictorDim + 1);
    KvCrossLayerConfig cfg = base_config();
    cfg.bits = 8;
    cfg.block_size = 16;

    std::vector<uint8_t> wire;
    KvCrossLayerStats st;
    CHECK(encode(d, cfg, wire, &st) == 0);
    CHECK(st.layers_with_predictor == 0u);
    CHECK(st.predictor_heads == 0u);

    std::vector<float> decoded;
    CHECK(kv_cross_layer_decompress(wire.data(), wire.size(), decoded) == 0);
    CHECK(decoded.size() == d.values.size());
    CHECK(rel_frobenius(d.values, decoded) < 0.2);
}

void test_determinism_receipt_and_digest() {
    rng_seed(0xD37E4ULL);
    const LayerData d = make_shared_latent(4, 3, 24, 12, 3, 0.05f, -1);
    const KvCrossLayerConfig cfg = base_config();

    std::vector<uint8_t> w1, w2;
    CHECK(encode(d, cfg, w1) == 0);
    CHECK(encode(d, cfg, w2) == 0);
    CHECK(!w1.empty());
    CHECK(w1 == w2);

    const KvCrossLayerReceipt r1 = kv_cross_layer_receipt(w1.data(), w1.size());
    const KvCrossLayerReceipt r2 = kv_cross_layer_receipt(w2.data(), w2.size());
    CHECK(r1.valid && r2.valid);
    CHECK(r1.sha256_hex == r2.sha256_hex);
    CHECK(r1.sha256_hex.size() == 64u);
    CHECK(std::memcmp(r1.digest, r2.digest, 32) == 0);
    CHECK(kv_cross_layer_digest_hex(r1.digest) == r1.sha256_hex);
    CHECK(r1.num_layers == d.layers && r1.num_heads == d.heads);
    CHECK(r1.tokens == d.tokens && r1.dim == d.dim);
    CHECK(r1.wire_bytes == w1.size());
    CHECK(r1.raw_bytes == d.values.size() * sizeof(float));

    const std::string canonical = kv_cross_layer_receipt_canonical(r1);
    CHECK(canonical.find("kvx-receipt/v1") == 0u);
    CHECK(canonical.find(r1.sha256_hex) != std::string::npos);
    CHECK(std::string(kv_cross_layer_execution_class()) == "CLASSICAL_CPU");

    rng_seed(0xD37E5ULL);
    const LayerData other = make_shared_latent(4, 3, 24, 12, 3, 0.05f, -1);
    std::vector<uint8_t> w3;
    CHECK(encode(other, cfg, w3) == 0);
    const KvCrossLayerReceipt r3 = kv_cross_layer_receipt(w3.data(), w3.size());
    CHECK(r3.valid);
    CHECK(r3.sha256_hex != r1.sha256_hex);

    std::vector<uint8_t> bad = w1;
    bad[0] ^= 0xFF;
    const KvCrossLayerReceipt rb = kv_cross_layer_receipt(bad.data(), bad.size());
    CHECK(!rb.valid);
    for (int i = 0; i < 32; ++i) {
        CHECK(rb.digest[i] == 0u);
    }
    CHECK(!kv_cross_layer_receipt(nullptr, 0).valid);
}

void test_tamper_truncation_and_header_guards() {
    rng_seed(0x7A34ULL);
    const LayerData d = make_shared_latent(3, 2, 16, 8, 2, 0.05f, -1);
    const KvCrossLayerConfig cfg = base_config();
    std::vector<uint8_t> wire;
    CHECK(encode(d, cfg, wire) == 0);
    CHECK(wire.size() > kKvxHeaderBytes);

    std::vector<float> out;
    std::vector<uint8_t> bad_payload = wire;
    bad_payload[kKvxHeaderBytes + 3] ^= 0xFF;
    CHECK(kv_cross_layer_decompress(bad_payload.data(), bad_payload.size(), out) ==
          static_cast<int32_t>(KvxStatus::ChecksumMismatch));
    CHECK(out.empty());

    std::vector<uint8_t> bad_digest = wire;
    bad_digest[48] ^= 0x01;
    CHECK(kv_cross_layer_decompress(bad_digest.data(), bad_digest.size(), out) ==
          static_cast<int32_t>(KvxStatus::DigestMismatch));

    std::vector<uint8_t> truncated = wire;
    truncated.pop_back();
    CHECK(kv_cross_layer_decompress(truncated.data(), truncated.size(), out) ==
          static_cast<int32_t>(KvxStatus::TruncatedWire));

    std::vector<uint8_t> trailing = wire;
    trailing.push_back(0);
    CHECK(kv_cross_layer_decompress(trailing.data(), trailing.size(), out) ==
          static_cast<int32_t>(KvxStatus::MalformedPayload));

    std::vector<uint8_t> bad_magic = wire;
    bad_magic[0] ^= 0xFF;
    CHECK(kv_cross_layer_decompress(bad_magic.data(), bad_magic.size(), out) ==
          static_cast<int32_t>(KvxStatus::BadMagic));

    std::vector<uint8_t> bad_version = wire;
    bad_version[4] = 2;
    CHECK(kv_cross_layer_decompress(bad_version.data(), bad_version.size(), out) ==
          static_cast<int32_t>(KvxStatus::UnsupportedVersion));

    std::vector<uint8_t> bad_reserved = wire;
    bad_reserved[80] = 1;
    CHECK(kv_cross_layer_decompress(bad_reserved.data(), bad_reserved.size(), out) ==
          static_cast<int32_t>(KvxStatus::MalformedPayload));

    CHECK(kv_cross_layer_decompress(wire.data(), 0, out) ==
          static_cast<int32_t>(KvxStatus::TruncatedWire));
    CHECK(kv_cross_layer_decompress(nullptr, 0, out) ==
          static_cast<int32_t>(KvxStatus::InvalidArgument));
    CHECK(kv_cross_layer_decompress(nullptr, 64, out) ==
          static_cast<int32_t>(KvxStatus::InvalidArgument));
    CHECK(kv_cross_layer_decompress(wire.data(), wire.size(), out, nullptr, nullptr,
                                    nullptr, nullptr, nullptr) == 0);
}

void test_input_and_config_guards() {
    rng_seed(0x1234ULL);
    const LayerData d = make_shared_latent(2, 2, 8, 4, 2, 0.05f, -1);
    const KvCrossLayerConfig cfg = base_config();
    std::vector<uint8_t> wire;
    std::vector<float> out;

    CHECK(kv_cross_layer_compress(nullptr, 2, 2, 8, 4, cfg, wire) ==
          static_cast<int32_t>(KvxStatus::InvalidArgument));
    CHECK(kv_cross_layer_compress(d.values.data(), 0, 2, 8, 4, cfg, wire) ==
          static_cast<int32_t>(KvxStatus::ShapeMismatch));
    CHECK(kv_cross_layer_compress(d.values.data(), 2, 2, 0, 4, cfg, wire) ==
          static_cast<int32_t>(KvxStatus::ShapeMismatch));

    KvCrossLayerConfig bad = cfg;
    bad.bits = 1;
    CHECK(!kv_cross_layer_config_valid(bad));
    CHECK(kv_cross_layer_compress(d.values.data(), 2, 2, 8, 4, bad, wire) ==
          static_cast<int32_t>(KvxStatus::ConfigInvalid));
    bad = cfg;
    bad.block_size = 24; // not a power of two while rotating
    CHECK(!kv_cross_layer_config_valid(bad));
    bad = cfg;
    bad.max_rank = 0;
    CHECK(!kv_cross_layer_config_valid(bad));
    bad = cfg;
    bad.ridge_lambda = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_cross_layer_config_valid(bad));
    bad = cfg;
    bad.max_rel_error = 1.5;
    CHECK(!kv_cross_layer_config_valid(bad));
    CHECK(kv_cross_layer_config_valid(cfg));

    LayerData nf = d;
    nf.values[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_cross_layer_compress(nf.values.data(), nf.layers, nf.heads, nf.tokens, nf.dim,
                                  cfg, wire) == static_cast<int32_t>(KvxStatus::NonFiniteInput));
    nf.values[5] = std::numeric_limits<float>::infinity();
    CHECK(kv_cross_layer_compress(nf.values.data(), nf.layers, nf.heads, nf.tokens, nf.dim,
                                  cfg, wire) == static_cast<int32_t>(KvxStatus::NonFiniteInput));

    const float dummy = 0.0f;
    CHECK(kv_cross_layer_compress(&dummy, kKvxMaxLayers + 1, 1, 1, 1, cfg, wire) ==
          static_cast<int32_t>(KvxStatus::SizeOverflow));
    CHECK(kv_cross_layer_compare_independent(d.values.data(), d.layers, d.heads,
                                             d.tokens, d.dim, cfg, nullptr) ==
          static_cast<int32_t>(KvxStatus::InvalidArgument));
}

void test_roundtrip_bits_single_layer_and_zero() {
    rng_seed(0xB175ULL);
    const LayerData d = make_shared_latent(4, 3, 32, 16, 3, 0.05f, -1);
    KvCrossLayerConfig cfg4 = base_config();
    cfg4.bits = 4;
    KvCrossLayerConfig cfg8 = base_config();
    cfg8.bits = 8;

    std::vector<uint8_t> w4, w8;
    KvCrossLayerStats s4, s8;
    CHECK(encode(d, cfg4, w4, &s4) == 0);
    CHECK(encode(d, cfg8, w8, &s8) == 0);
    CHECK(s8.rel_frobenius_error < s4.rel_frobenius_error);
    CHECK(s8.wire_bytes > s4.wire_bytes);
    CHECK(s4.memory_ratio > 0.0 && s4.memory_ratio < 1.0);

    std::vector<float> decoded;
    uint32_t layers = 0, heads = 0, tokens = 0, dim = 0;
    KvCrossLayerStats ds;
    CHECK(kv_cross_layer_decompress(w8.data(), w8.size(), decoded,
                                    &layers, &heads, &tokens, &dim, &ds) == 0);
    CHECK(layers == d.layers && heads == d.heads && tokens == d.tokens && dim == d.dim);
    CHECK(decoded.size() == d.values.size());
    CHECK(!ds.has_error_metrics);
    CHECK(std::isnan(ds.rel_frobenius_error));
    CHECK(std::isnan(ds.max_abs_error));
    CHECK(ds.heads.size() == s8.heads.size());
    for (size_t i = 0; i < ds.heads.size() && i < s8.heads.size(); ++i) {
        CHECK(ds.heads[i].mode == s8.heads[i].mode);
        CHECK(ds.heads[i].rank == s8.heads[i].rank);
    }

    // Single layer: no cross-layer predictor possible.
    rng_seed(0x5101ULL);
    const LayerData one = make_shared_latent(1, 2, 8, 8, 2, 0.05f, -1);
    std::vector<uint8_t> wire;
    KvCrossLayerStats st;
    CHECK(encode(one, base_config(), wire, &st) == 0);
    CHECK(st.layers_with_predictor == 0u);
    CHECK(st.predictor_heads == 0u);
    CHECK(kv_cross_layer_decompress(wire.data(), wire.size(), decoded) == 0);
    CHECK(rel_frobenius(one.values, decoded) < 0.2);

    // All-zero KV: zero error, no NaN.
    LayerData z = one;
    std::fill(z.values.begin(), z.values.end(), 0.0f);
    CHECK(encode(z, base_config(), wire, &st) == 0);
    CHECK(st.rel_frobenius_error == 0.0);
    CHECK(st.budget_ok);
    CHECK(kv_cross_layer_decompress(wire.data(), wire.size(), decoded) == 0);
    CHECK(decoded.size() == z.values.size());
    for (float v : decoded) {
        CHECK(v == 0.0f);
    }
}

void test_typed_status_tokens() {
    CHECK(std::string(kvx_status_reason(KvxStatus::Ok)) == "OK");
    CHECK(std::string(kvx_status_reason(KvxStatus::InvalidArgument)) == "NODATA:invalid-argument");
    CHECK(std::string(kvx_status_reason(KvxStatus::ConfigInvalid)) == "NODATA:invalid-config");
    CHECK(std::string(kvx_status_reason(KvxStatus::SizeOverflow)) == "RED:size-overflow");
    CHECK(std::string(kvx_status_reason(KvxStatus::DigestMismatch)) == "RED:digest-mismatch");
    CHECK(std::string(kvx_status_reason(KvxStatus::ErrorBudgetUnsatisfiable)) ==
          "RED:error-budget-unsatisfiable");
    CHECK(kvx_ok(KvxStatus::Ok));
    CHECK(!kvx_ok(KvxStatus::BadMagic));
}

} // namespace

int main() {
    test_shared_latent_predictor_wins();
    test_independent_random_honest_negative();
    test_abrupt_layer_rejected();
    test_shared_scope_when_per_head_disabled();
    test_ood_lossless_fallback_and_unsatisfiable_budget();
    test_predictor_geometry_bound();
    test_determinism_receipt_and_digest();
    test_tamper_truncation_and_header_guards();
    test_input_and_config_guards();
    test_roundtrip_bits_single_layer_and_zero();
    test_typed_status_tokens();
    std::printf("kv_cross_layer: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
