// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_feature_policy_bridge; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the clean-room KV feature->policy/geometry
// bridge (R285). Zero external test framework dependencies.
//
// SYNTHETIC fixtures only: every matrix, capture, attention vector, codec
// trial response, telemetry and planner response below is generated in-process
// from deterministic synthetic formulas. No real captured KV or real model is
// used, and no model-quality claim is made. The bridge is classical CPU code;
// nothing here claims a quantum algorithm, speedup or hardware effect.

#include "cyber_llama/kv_feature_policy_bridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

using namespace cyber_llama;
using namespace cyber_llama::kvbridge;

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    double uni() {
        return static_cast<double>(next() >> 11u) *
               (1.0 / 9007199254740992.0);
    }
    double gauss() {
        double s = 0.0;
        for (int i = 0; i < 12; ++i) s += uni();
        return s - 6.0;
    }
};

bool reason_prefix(const std::string & reason, const char * prefix) {
    return reason.rfind(prefix, 0) == 0;
}

kvfeat::KvFeatMatrix make_matrix(uint32_t rows, uint32_t cols, uint32_t heads,
                                 const std::vector<double> & data) {
    kvfeat::KvFeatMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.heads = heads;
    m.head_dim = (heads > 0) ? cols / heads : cols;
    m.data = data;
    return m;
}

kvfeat::KvFeatMatrix make_dense(uint32_t rows, uint32_t cols, uint32_t heads,
                                uint64_t seed, double scale = 1.0) {
    Rng rng(seed);
    std::vector<double> data(static_cast<size_t>(rows) * cols);
    for (double & v : data) v = rng.gauss() * scale;
    return make_matrix(rows, cols, heads, data);
}

kvfeat::KvFeatMatrix make_low_rank(uint32_t rows, uint32_t cols, uint32_t heads,
                                   uint32_t rank, uint64_t seed) {
    Rng rng(seed);
    std::vector<double> a(static_cast<size_t>(rows) * rank);
    std::vector<double> b(static_cast<size_t>(rank) * cols);
    for (double & v : a) v = rng.gauss();
    for (double & v : b) v = rng.gauss();
    std::vector<double> data(static_cast<size_t>(rows) * cols, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            double sum = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                sum += a[static_cast<size_t>(i) * rank + k] *
                       b[static_cast<size_t>(k) * cols + j];
            }
            data[static_cast<size_t>(i) * cols + j] = sum;
        }
    }
    return make_matrix(rows, cols, heads, data);
}

kvfeat::KvFeatMatrix make_shared_head(uint32_t rows, uint32_t cols,
                                      uint32_t heads, uint64_t seed) {
    kvfeat::KvFeatMatrix m = make_dense(rows, cols, heads, seed);
    const uint32_t hd = cols / heads;
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < hd; ++j) {
            m.data[static_cast<size_t>(i) * cols + hd + j] =
                    1.7 * m.data[static_cast<size_t>(i) * cols + j];
        }
    }
    return m;
}

kvfeat::KvFeatMatrix make_outlier(uint32_t rows, uint32_t cols, uint32_t heads,
                                  uint64_t seed) {
    kvfeat::KvFeatMatrix m = make_dense(rows, cols, heads, seed);
    for (uint32_t i = 0; i < rows; ++i) {
        m.data[static_cast<size_t>(i) * cols + 5] *= 100.0;
    }
    return m;
}

kvfeat::KvFeatMatrix make_attention_varying(uint32_t rows, uint32_t cols,
                                            uint32_t heads, uint64_t seed) {
    kvfeat::KvFeatMatrix m = make_dense(rows, cols, heads, seed);
    for (uint32_t i = 0; i < rows; ++i) {
        const double s = 1.0 + 0.7 * static_cast<double>(i);
        for (uint32_t j = 0; j < cols; ++j) {
            m.data[static_cast<size_t>(i) * cols + j] *= s;
        }
    }
    return m;
}

std::vector<double> uniform_attention(uint32_t rows) {
    return std::vector<double>(rows, 1.0);
}

std::vector<double> peak_attention(uint32_t rows) {
    std::vector<double> a(rows, 0.0);
    if (rows > 0) a[0] = 1.0;
    return a;
}

kvfeat::KvFeatResult extract_matrix(const kvfeat::KvFeatMatrix & m,
                                    const std::vector<double> & attn,
                                    const kvfeat::KvFeatConfig & cfg = {}) {
    kvfeat::KvFeatResult r;
    std::string why;
    const kvfeat::KvFeatStatus st = kvfeat::kv_feat_extract_matrix(
            m, cfg, attn, r, &why);
    CHECK_MSG(st == kvfeat::KvFeatStatus::Ok, why);
    return r;
}

kvfeat::KvFeatCapture make_capture_named(
        uint32_t layers, uint32_t tokens, uint32_t heads, uint32_t head_dim,
        const std::vector<kvfeat::KvFeatMatrix> & key,
        const std::vector<kvfeat::KvFeatMatrix> & value,
        const std::vector<std::vector<double>> & attention) {
    kvfeat::KvFeatCapture cap;
    cap.layers = layers;
    cap.tokens = tokens;
    cap.heads = heads;
    cap.head_dim = head_dim;
    cap.key = key;
    cap.value = value;
    cap.attention = attention;
    cap.source_label = "SYNTHETIC";
    return cap;
}

kvfeat::KvFeatResult extract_capture(const kvfeat::KvFeatCapture & cap,
                                     const kvfeat::KvFeatConfig & cfg = {}) {
    kvfeat::KvFeatResult r;
    std::string why;
    const kvfeat::KvFeatStatus st = kvfeat::kv_feat_extract_capture(
            cap, cfg, r, &why);
    CHECK_MSG(st == kvfeat::KvFeatStatus::Ok, why);
    return r;
}

kvfeat::KvFeatResult policy_capture_fixture(uint64_t seed) {
    const uint32_t layers = 2, tokens = 24, heads = 2, hd = 8;
    const uint32_t cols = heads * hd;
    Rng rng(seed);
    std::vector<kvfeat::KvFeatMatrix> key, value;
    for (uint32_t l = 0; l < layers; ++l) {
        key.push_back(make_dense(tokens, cols, heads, seed + 11u * l + 1u));
        std::vector<double> data(static_cast<size_t>(tokens) * cols);
        for (double & v : data) v = rng.gauss();
        value.push_back(make_matrix(tokens, cols, heads, data));
    }
    std::vector<std::vector<double>> attention(layers);
    for (uint32_t l = 0; l < layers; ++l) {
        attention[l] = uniform_attention(tokens);
        if (l % 2 == 1) attention[l] = peak_attention(tokens);
    }
    return extract_capture(make_capture_named(
            layers, tokens, heads, hd, key, value, attention));
}

// Structured geometry capture: four blocks with distinct spectral structure.
kvfeat::KvFeatResult structured_capture_fixture() {
    const uint32_t layers = 2, tokens = 32, heads = 2, hd = 8;
    const uint32_t cols = heads * hd;
    std::vector<kvfeat::KvFeatMatrix> key, value;
    key.push_back(make_low_rank(tokens, cols, heads, 2, 0x1001ULL));
    value.push_back(make_dense(tokens, cols, heads, 0x1002ULL));
    key.push_back(make_outlier(tokens, cols, heads, 0x1003ULL));
    // Slow spectral decay: scale columns geometrically.
    kvfeat::KvFeatMatrix slow = make_dense(tokens, cols, heads, 0x1004ULL);
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            slow.data[static_cast<size_t>(i) * cols + j] *=
                    std::pow(0.80, static_cast<double>(j));
        }
    }
    value.push_back(slow);
    std::vector<std::vector<double>> attention(layers);
    attention[0] = uniform_attention(tokens);
    attention[1] = peak_attention(tokens);
    return extract_capture(make_capture_named(
            layers, tokens, heads, hd, key, value, attention));
}

// Unstructured/isotropic capture: every block is the same dense matrix.
kvfeat::KvFeatResult isotropic_capture_fixture() {
    const uint32_t layers = 2, tokens = 24, heads = 2, hd = 8;
    const uint32_t cols = heads * hd;
    kvfeat::KvFeatMatrix m = make_dense(tokens, cols, heads, 0x2001ULL);
    std::vector<kvfeat::KvFeatMatrix> key(layers, m), value(layers, m);
    std::vector<std::vector<double>> attention(layers);
    for (uint32_t l = 0; l < layers; ++l) {
        attention[l] = uniform_attention(tokens);
    }
    return extract_capture(make_capture_named(
            layers, tokens, heads, hd, key, value, attention));
}

KvBridgeConfig default_config() {
    KvBridgeConfig cfg;
    cfg.raw_element_bytes = 2;
    cfg.allow_absent_geometry_attention = false;
    cfg.allow_absent_geometry_overlap = false;
    return cfg;
}

KvBridgeGeometryConstraints default_constraints() {
    KvBridgeGeometryConstraints c;
    c.min_bits = 2;
    c.max_bits = 8;
    c.allow_rank = true;
    c.rank_min = 4;
    c.rank_max = 32;
    c.rank_step = 4;
    c.allow_tensor = false;
    c.allow_lossless = true;
    c.attention_critical = false;
    c.overhead_bytes = 0;
    return c;
}

kvgeom::KvGeomPlannerConfig default_planner_config() {
    kvgeom::KvGeomPlannerConfig pc;
    pc.total_byte_budget = 2200;
    pc.raw_bits_per_element = 16;
    pc.method = kvgeom::KvGeomPlanMethod::Greedy;
    pc.sensitive_threshold = 1.0;
    pc.static_bits = 4;
    return pc;
}

// -----------------------------------------------------------------------------
// 1. Metadata, statuses, config validation
// -----------------------------------------------------------------------------

void test_metadata_and_validation() {
    CHECK(kv_bridge_sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(kv_bridge_sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(std::string(kv_bridge_execution_class()) ==
          "classical-cpu-deterministic");
    const std::string note = kv_bridge_scope_note();
    CHECK(note.find("quantum") != std::string::npos);
    CHECK(note.find("SYNTHETIC") != std::string::npos);
    CHECK(kv_bridge_status_ok(KvBridgeStatus::Ok));
    CHECK(!kv_bridge_status_ok(KvBridgeStatus::NoDataMissing));
    CHECK(kv_bridge_status_is_nodata(KvBridgeStatus::NoDataShape));
    CHECK(kv_bridge_status_is_nodata(KvBridgeStatus::NoDataMissingAttention));
    CHECK(kv_bridge_status_is_red(KvBridgeStatus::RedTamperedFeature));
    CHECK(kv_bridge_status_is_red(KvBridgeStatus::RedTamperedReceipt));
    CHECK(!kv_bridge_status_is_red(KvBridgeStatus::NoDataInvalidTrial));
    CHECK(!kv_bridge_status_is_nodata(KvBridgeStatus::RedShaMismatch));
    CHECK(std::string(kv_bridge_status_reason(KvBridgeStatus::Ok)) == "OK");
    CHECK(std::string(kv_bridge_status_reason(KvBridgeStatus::NoDataShape)) ==
          "NODATA:incompatible-shape");
    CHECK(std::string(kv_bridge_status_reason(KvBridgeStatus::NoDataMissingAttention)) ==
          "NODATA:missing-attention");
    CHECK(std::string(kv_bridge_status_reason(KvBridgeStatus::RedTamperedReceipt)) ==
          "RED:tampered-receipt");
    CHECK(std::string(kv_bridge_status_reason(KvBridgeStatus::RedShaMismatch)) ==
          "RED:sha-mismatch");
    CHECK(std::string(kv_bridge_status_reason(KvBridgeStatus::RedInvalidProvenance)) ==
          "RED:invalid-provenance");

    KvBridgeConfig cfg = default_config();
    std::string why;
    CHECK(kv_bridge_config_valid(cfg, &why));
    CHECK(why == "OK");
    cfg.raw_element_bytes = 0;
    CHECK(!kv_bridge_config_valid(cfg, &why));
    CHECK(reason_prefix(why, "NODATA:"));
    cfg.raw_element_bytes = 9;
    CHECK(!kv_bridge_config_valid(cfg, &why));

    KvBridgeGeometryConstraints c = default_constraints();
    CHECK(kv_bridge_geometry_constraints_valid(c, &why));
    c.min_bits = 9;
    c.max_bits = 8;
    CHECK(!kv_bridge_geometry_constraints_valid(c, &why));
    c = default_constraints();
    c.allow_rank = true;
    c.rank_step = 0;
    CHECK(!kv_bridge_geometry_constraints_valid(c, &why));

    kvpolicy::KvPolicyFeatures bad;
    bad.block_bytes = 0;
    CHECK(kv_bridge_policy_features_canonical_json(bad).empty());
    CHECK(kv_bridge_policy_features_sha256(bad).empty());
    CHECK(kv_bridge_control_route(bad) == KvBridgeControlRoute::Unknown);
    CHECK(std::string(kv_bridge_control_route_name(
                  KvBridgeControlRoute::SpectralLowRank)) == "spectral-low-rank");
}

// -----------------------------------------------------------------------------
// 2. Feature -> policy feature equivalence, range, digest, roundtrip
// -----------------------------------------------------------------------------

void test_policy_mapping_equivalence() {
    const KvBridgeConfig cfg = default_config();
    kvfeat::KvFeatResult r = policy_capture_fixture(0x3011ULL);
    CHECK(kvfeat::kv_feat_verify_result_receipt(r, nullptr) ==
          kvfeat::KvFeatStatus::Ok);
    KvPolicyFeatureMapping m;
    std::string why;
    CHECK(kv_bridge_policy_features_from_result(r, cfg, m, &why) ==
          KvBridgeStatus::Ok);
    CHECK(why == "OK");
    CHECK(m.status == KvBridgeStatus::Ok);
    CHECK(m.source_label == "SYNTHETIC");
    CHECK(m.feature_sha256 == r.sha256);
    CHECK(m.blocks_used == 4u);
    CHECK(m.canonical_json.find("\"schema\":\"kvbridge-policy-features-v1\"") !=
          std::string::npos);
    CHECK(m.policy_features_sha256.size() == 64);
    CHECK(m.policy_features_sha256 ==
          kv_bridge_sha256_hex(m.canonical_json));
    CHECK(m.policy_features_sha256 ==
          kv_bridge_policy_features_sha256(m.features));

    const auto at = [&](kvfeat::KvFeatDim d) {
        return r.feature_vector[kvfeat::kv_feat_dim_index(d)];
    };
    const kvpolicy::KvPolicyFeatures & f = m.features;
    CHECK(f.effective_rank == at(kvfeat::KvFeatDim::EffectiveRank));
    CHECK(f.energy_concentration == at(kvfeat::KvFeatDim::TopKEnergy));
    CHECK(f.outlier_ratio == at(kvfeat::KvFeatDim::OutlierChannelRatio));
    CHECK(f.entropy == at(kvfeat::KvFeatDim::SpectralEntropy));
    CHECK(f.head_sharing == at(kvfeat::KvFeatDim::HeadSharing));
    CHECK(f.attention_sensitivity ==
          at(kvfeat::KvFeatDim::AttentionSensitivity));
    const double vals[6] = {
        f.effective_rank, f.energy_concentration, f.outlier_ratio,
        f.entropy, f.head_sharing, f.attention_sensitivity,
    };
    for (double v : vals) {
        CHECK(std::isfinite(v) && v >= 0.0 && v <= 1.0);
    }
    const uint64_t expected_bytes =
            static_cast<uint64_t>(cfg.raw_element_bytes) * r.blocks.size() *
            r.tokens * r.heads * r.head_dim;
    CHECK(f.block_bytes == expected_bytes);
    CHECK(f.block_bytes == 2u * 4u * 24u * 16u);
    CHECK(kvpolicy::kv_policy_features_valid(f, nullptr));

    // Roundtrip/determinism: same input -> identical receipt/digest.
    KvPolicyFeatureMapping m2;
    CHECK(kv_bridge_policy_features_from_result(r, cfg, m2, nullptr) ==
          KvBridgeStatus::Ok);
    CHECK(m2.canonical_json == m.canonical_json);
    CHECK(m2.policy_features_sha256 == m.policy_features_sha256);
    CHECK(m2.feature_sha256 == m.feature_sha256);
    CHECK(m2.features.block_bytes == m.features.block_bytes);
    CHECK(kv_bridge_policy_features_sha256(m2.features) ==
          m.policy_features_sha256);
    // Extractor receipt is unchanged/verifiable after mapping.
    CHECK(kvfeat::kv_feat_verify_result_receipt(r, nullptr) ==
          kvfeat::KvFeatStatus::Ok);
    CHECK(kvfeat::kv_feat_canonical_json(r) == r.canonical_json);

    // Digest changes when any feature changes.
    KvBridgeConfig cfg4 = cfg;
    cfg4.raw_element_bytes = 4;
    KvPolicyFeatureMapping m4;
    CHECK(kv_bridge_policy_features_from_result(r, cfg4, m4, &why) ==
          KvBridgeStatus::Ok);
    CHECK(m4.features.block_bytes == 2u * expected_bytes);
    CHECK(m4.policy_features_sha256 != m.policy_features_sha256);
    CHECK(m4.feature_sha256 == m.feature_sha256);

    // Matrix path: block_bytes from tokens * (heads * head_dim) * bytes.
    kvfeat::KvFeatMatrix dense = make_dense(32, 16, 2, 0x3012ULL);
    kvfeat::KvFeatResult rm = extract_matrix(
            dense, uniform_attention(32));
    KvPolicyFeatureMapping mm;
    CHECK(kv_bridge_policy_features_from_result(rm, cfg, mm, &why) ==
          KvBridgeStatus::Ok);
    CHECK(mm.blocks_used == 1u);
    CHECK(mm.features.block_bytes == 2u * 32u * 16u);
    CHECK(mm.features.effective_rank ==
          rm.feature_vector[kvfeat::kv_feat_dim_index(
                  kvfeat::KvFeatDim::EffectiveRank)]);
    CHECK(mm.feature_sha256 == rm.sha256);
}

// -----------------------------------------------------------------------------
// 3. Typed guards: missing, malformed, nonfinite, tamper, shape, trials
// -----------------------------------------------------------------------------

void test_policy_guards() {
    const KvBridgeConfig cfg = default_config();
    KvPolicyFeatureMapping m;
    std::string why;

    kvfeat::KvFeatResult empty;
    CHECK(kv_bridge_policy_features_from_result(empty, cfg, m, &why) ==
          KvBridgeStatus::NoDataMissing);
    CHECK(reason_prefix(why, "NODATA:"));

    KvBridgeConfig bad_cfg = cfg;
    bad_cfg.raw_element_bytes = 0;
    CHECK(kv_bridge_policy_features_from_result(empty, bad_cfg, m, &why) ==
          KvBridgeStatus::NoDataInvalidConfig);

    kvfeat::KvFeatResult base = policy_capture_fixture(0x3021ULL);

    // Missing attention (multi-head dense matrix without attention weights).
    kvfeat::KvFeatMatrix dense = make_dense(32, 16, 2, 0x3022ULL);
    kvfeat::KvFeatResult no_attn = extract_matrix(dense, {});
    CHECK(!no_attn.attention_available);
    CHECK(kv_bridge_policy_features_from_result(no_attn, cfg, m, &why) ==
          KvBridgeStatus::NoDataMissingAttention);
    CHECK(why == "NODATA:missing-attention");

    // Missing head sharing (single head), even with attention present.
    kvfeat::KvFeatMatrix single = make_dense(32, 16, 1, 0x3023ULL);
    kvfeat::KvFeatResult single_r = extract_matrix(
            single, uniform_attention(32));
    CHECK(!single_r.head_sharing_available);
    CHECK(single_r.attention_available);
    CHECK(kv_bridge_policy_features_from_result(single_r, cfg, m, &why) ==
          KvBridgeStatus::NoDataMissingHeadSharing);
    CHECK(why == "NODATA:missing-head-sharing");

    // Tampered feature vector (valid range but receipt mismatch).
    kvfeat::KvFeatResult t = base;
    t.feature_vector[0] =
            std::fmod(t.feature_vector[0] + 0.1, 1.0);
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::RedTamperedFeature);
    CHECK(reason_prefix(why, "RED:"));

    // Tampered SHA -> sha mismatch.
    t = base;
    t.sha256[0] = (t.sha256[0] == '0') ? '1' : '0';
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::RedShaMismatch);
    CHECK(why == "RED:sha-mismatch");

    // Tampered canonical JSON body -> tampered-feature.
    t = base;
    t.canonical_json[10] = (t.canonical_json[10] == 'a') ? 'b' : 'a';
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::RedTamperedFeature);

    // Malformed (missing) receipt strings.
    t = base;
    t.canonical_json.clear();
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::RedMalformedEnvelope);
    t = base;
    t.sha256.clear();
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::RedMalformedEnvelope);

    // Non-finite top-level feature vector -> typed NODATA:non-finite.
    t = base;
    t.feature_vector[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::NoDataNonFinite);
    CHECK(why == "NODATA:non-finite");

    // Non-finite block spectrum is not covered by extractor canonical JSON;
    // the bridge's block consistency check must still fail closed.
    t = base;
    t.blocks[0].normalized_eigenvalues[0] =
            std::numeric_limits<double>::quiet_NaN();
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::NoDataNonFinite);
    CHECK(reason_prefix(why, "NODATA:"));

    // Tampered block spectral summary inconsistent with eigenvalues.
    t = base;
    t.blocks[0].spectral_entropy =
            (t.blocks[0].spectral_entropy > 0.5) ? 0.1 : 0.9;
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::NoDataInvalidFeature);

    // Incompatible block shape.
    t = base;
    t.blocks[0].rows += 1;
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::NoDataShape);
    CHECK(why == "NODATA:incompatible-shape");

    // Malformed block ordering (capture expects K/V per layer).
    t = base;
    std::swap(t.blocks[0], t.blocks[1]);
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::NoDataShape);

    // Non-OK extractor result status.
    t = base;
    t.status = kvfeat::KvFeatStatus::NoDataEmpty;
    CHECK(kv_bridge_policy_features_from_result(t, cfg, m, &why) ==
          KvBridgeStatus::NoDataEmpty);

    // Trial validation and records guards.
    std::vector<KvBridgeCodecTrial> trials;
    std::vector<KvBridgeBoundRecord> bound;
    CHECK(kv_bridge_bound_records_from_trials(
                  base, trials, cfg, bound, &why) ==
          KvBridgeStatus::NoDataInsufficient);
    KvBridgeCodecTrial good;
    good.action = kvpolicy::KvPolicyActionId::Quant4;
    good.measured_error = 0.02;
    good.encoded_bytes = 100;
    good.weight = 1.0;
    CHECK(kv_bridge_codec_trial_valid(good, 0, &why));
    KvBridgeCodecTrial bad = good;
    bad.action = static_cast<kvpolicy::KvPolicyActionId>(99);
    CHECK(!kv_bridge_codec_trial_valid(bad, 0, &why));
    bad = good;
    bad.measured_error = std::numeric_limits<double>::infinity();
    CHECK(!kv_bridge_codec_trial_valid(bad, 0, &why));
    CHECK(why == "NODATA:non-finite");
    bad = good;
    bad.weight = 0.0;
    CHECK(!kv_bridge_codec_trial_valid(bad, 0, &why));
    bad = good;
    bad.action = kvpolicy::KvPolicyActionId::Lossless;
    bad.measured_error = 0.0;
    bad.encoded_bytes = 1;
    CHECK(!kv_bridge_codec_trial_valid(bad, 1234, &why));
    CHECK(kv_bridge_codec_trial_valid(bad, 1, &why));

    trials = {good};
    CHECK(kv_bridge_bound_records_from_trials(
                  base, trials, cfg, bound, &why) == KvBridgeStatus::Ok);
    CHECK(bound.size() == 1u);
    CHECK(bound[0].feature_sha256 == base.sha256);
    CHECK(bound[0].source_label == "SYNTHETIC");
    CHECK(bound[0].record.measured_error == good.measured_error);
    CHECK(bound[0].record.features.block_bytes == 2u * 4u * 24u * 16u);

    // Duplicate actions rejected.
    trials = {good, good};
    CHECK(kv_bridge_bound_records_from_trials(
                  base, trials, cfg, bound, &why) ==
          KvBridgeStatus::NoDataInvalidTrial);
    // Non-finite trial error -> typed non-finite.
    bad = good;
    bad.measured_error = std::numeric_limits<double>::quiet_NaN();
    trials = {bad};
    CHECK(kv_bridge_bound_records_from_trials(
                  base, trials, cfg, bound, &why) ==
          KvBridgeStatus::NoDataNonFinite);

    // Bound record provenance tamper on plain extraction.
    trials = {good};
    CHECK(kv_bridge_bound_records_from_trials(
                  base, trials, cfg, bound, &why) == KvBridgeStatus::Ok);
    std::vector<KvBridgeBoundRecord> tampered = bound;
    tampered[0].feature_sha256[0] = 'z';
    std::vector<kvpolicy::KvPolicyRecord> plain;
    CHECK(kv_bridge_plain_records(tampered, plain, &why) ==
          KvBridgeStatus::RedInvalidProvenance);
    // A syntactically valid but altered feature SHA is still bound by the
    // records digest (tamper-evident, not an authenticity oracle).
    tampered = bound;
    tampered[0].feature_sha256[0] =
            (tampered[0].feature_sha256[0] == '0') ? '1' : '0';
    std::string orig_digest, tampered_digest;
    CHECK(kv_bridge_bound_records_digest(bound, orig_digest, &why) ==
          KvBridgeStatus::Ok);
    CHECK(kv_bridge_bound_records_digest(tampered, tampered_digest, &why) ==
          KvBridgeStatus::Ok);
    CHECK(orig_digest != tampered_digest);
    tampered = bound;
    tampered[0].source_label = "UNKNOWN";
    CHECK(kv_bridge_plain_records(tampered, plain, &why) ==
          KvBridgeStatus::RedInvalidProvenance);
    CHECK(kv_bridge_plain_records({}, plain, &why) ==
          KvBridgeStatus::NoDataInsufficient);
}

// -----------------------------------------------------------------------------
// 4. Geometry mapping and planner adapter
// -----------------------------------------------------------------------------

void test_geometry_mapping_and_planner() {
    const KvBridgeConfig cfg = default_config();
    const KvBridgeGeometryConstraints gc = default_constraints();
    KvBridgeGeometryMapping gm;
    std::string why;

    kvfeat::KvFeatResult r = structured_capture_fixture();
    CHECK(kv_bridge_geometry_from_result(r, cfg, gc, gm, &why) ==
          KvBridgeStatus::Ok);
    CHECK(why == "OK");
    CHECK(gm.status == KvBridgeStatus::Ok);
    CHECK(gm.feature_sha256 == r.sha256);
    CHECK(gm.blocks.size() == 4u);
    CHECK(gm.units.size() == 4u);
    CHECK(gm.signature_sha256.size() == 64);
    CHECK(gm.signature_sha256 == kv_bridge_sha256_hex(gm.canonical_json));
    for (size_t i = 0; i < 4u; ++i) {
        const KvBridgeGeometryBlock & b = gm.blocks[i];
        const kvfeat::KvFeatBlockFeatures & src = r.blocks[i];
        const kvgeom::KvGeomUnit & u = gm.units[i];
        CHECK(b.id.layer == src.layer);
        CHECK(b.id.head == 0u);
        CHECK(b.id.stream == (src.stream == kvfeat::KvFeatStream::Key
                                      ? kvgeom::KvGeomStream::Key
                                      : kvgeom::KvGeomStream::Value));
        CHECK(b.signature.covariance_eigenvalues ==
              src.normalized_eigenvalues);
        CHECK(b.spectral_dim == src.normalized_eigenvalues.size());
        CHECK(b.signature.principal_angles.size() == 1u);
        CHECK(b.principal_overlap_source == "kv-principal-overlap");
        CHECK(b.attention_available);
        CHECK(std::fabs(b.signature.attention_sensitivity -
                        src.attention_sensitivity) < 1e-15);
        CHECK(b.signature.holonomy == 0.0);
        const char * gr = nullptr;
        CHECK(kvgeom::kv_geom_signature_valid(b.signature, &gr));
        kvgeom::KvGeomDerivedMetrics m2;
        CHECK(kvgeom::kv_geom_derive_metrics(b.signature, m2, nullptr));
        CHECK(std::fabs(m2.effective_rank - b.metrics.effective_rank) < 1e-12);
        CHECK(std::fabs(m2.principal_overlap - b.metrics.principal_overlap) < 1e-12);
        const double kv_overlap = r.feature_vector[kvfeat::kv_feat_dim_index(
                kvfeat::KvFeatDim::KvPrincipalOverlap)];
        CHECK(std::fabs(b.metrics.principal_overlap - kv_overlap) < 1e-9);
        CHECK(b.importance >= 0.0 && b.importance <= 1.0);
        CHECK(b.elements == static_cast<uint64_t>(r.tokens) *
               r.heads * r.head_dim);
        CHECK(u.id == b.id);
        CHECK(u.present);
        CHECK(u.elements == b.elements);
        CHECK(u.constraints.allow_rank);
        CHECK(u.constraints.rank_unit_bytes ==
              static_cast<uint64_t>(r.tokens + r.heads * r.head_dim) *
                      cfg.raw_element_bytes);
        CHECK(kvgeom::kv_geom_signature_valid(u.geometry, nullptr));
    }

    // Determinism.
    KvBridgeGeometryMapping gm2;
    CHECK(kv_bridge_geometry_from_result(r, cfg, gc, gm2, nullptr) ==
          KvBridgeStatus::Ok);
    CHECK(gm2.canonical_json == gm.canonical_json);
    CHECK(gm2.signature_sha256 == gm.signature_sha256);

    // Matrix geometry: single block, head-sharing overlap proxy.
    kvfeat::KvFeatMatrix dense = make_dense(32, 16, 2, 0x4011ULL);
    kvfeat::KvFeatResult rm = extract_matrix(dense, uniform_attention(32));
    KvBridgeGeometryMapping gmm;
    CHECK(kv_bridge_geometry_from_result(rm, cfg, gc, gmm, &why) ==
          KvBridgeStatus::Ok);
    CHECK(gmm.blocks.size() == 1u);
    CHECK(gmm.blocks[0].id.layer == 0u);
    CHECK(gmm.blocks[0].principal_overlap_source == "head-sharing-proxy");
    const double hs = rm.feature_vector[kvfeat::kv_feat_dim_index(
            kvfeat::KvFeatDim::HeadSharing)];
    CHECK(std::fabs(gmm.blocks[0].metrics.principal_overlap - hs) < 1e-9);

    // Planner integration and receipt verification.
    const kvgeom::KvGeomPlannerConfig pc = default_planner_config();
    KvBridgeGeometryPlanResult plan;
    CHECK(kv_bridge_plan_geometry_from_result(r, cfg, gc, pc, plan, &why) ==
          KvBridgeStatus::Ok);
    CHECK(plan.status == KvBridgeStatus::Ok);
    CHECK(plan.geometry_integrity_ok);
    CHECK(plan.uniform_integrity_ok);
    CHECK(plan.static_integrity_ok);
    CHECK(plan.blind_integrity_ok);
    CHECK(plan.geometry.status == kvgeom::KvGeomStatus::Ok);
    CHECK(plan.geometry.geometry_informative);
    CHECK(plan.comparison.comparable);
    CHECK(kvgeom::kv_geom_verify_receipt(plan.geometry));
    CHECK(kvgeom::kv_geom_verify_receipt(plan.uniform));
    CHECK(kvgeom::kv_geom_verify_receipt(plan.static_control));
    CHECK(kvgeom::kv_geom_verify_receipt(plan.blind));
    CHECK(plan.geometry_signature_sha256 == gm.signature_sha256);
    CHECK(plan.feature_sha256 == r.sha256);

    // Structured geometry should beat uniform on this fixture.
    CHECK_MSG(plan.comparison.geometry_beats_uniform,
              "structured feature geometry expected to beat uniform control");

    // Guard: absent attention.
    kvfeat::KvFeatResult no_attn = extract_matrix(dense, {});
    CHECK(kv_bridge_geometry_from_result(no_attn, cfg, gc, gm, &why) ==
          KvBridgeStatus::NoDataMissingAttention);
    KvBridgeConfig relaxed = cfg;
    relaxed.allow_absent_geometry_attention = true;
    CHECK(kv_bridge_geometry_from_result(no_attn, relaxed, gc, gm, &why) ==
          KvBridgeStatus::Ok);
    CHECK(!gm.blocks[0].attention_available);
    CHECK(gm.blocks[0].signature.attention_sensitivity == 0.0);

    // Guard: absent sharing/overlap (single head matrix).
    kvfeat::KvFeatMatrix single = make_dense(32, 16, 1, 0x4012ULL);
    kvfeat::KvFeatResult rs = extract_matrix(single, uniform_attention(32));
    CHECK(kv_bridge_geometry_from_result(rs, cfg, gc, gm, &why) ==
          KvBridgeStatus::NoDataMissingOverlap);
    relaxed = cfg;
    relaxed.allow_absent_geometry_overlap = true;
    CHECK(kv_bridge_geometry_from_result(rs, relaxed, gc, gm, &why) ==
          KvBridgeStatus::Ok);
    CHECK(gm.blocks[0].principal_overlap_source == "none");
    CHECK(gm.blocks[0].signature.principal_angles.empty());
    CHECK(gm.blocks[0].metrics.principal_overlap == 1.0);

    // Tampered result rejected on geometry path too.
    kvfeat::KvFeatResult t = r;
    t.feature_vector[0] = std::fmod(t.feature_vector[0] + 0.2, 1.0);
    CHECK(kv_bridge_geometry_from_result(t, cfg, gc, gm, &why) ==
          KvBridgeStatus::RedTamperedFeature);

    // Planner config raw bits mismatch is typed incompatible-shape.
    kvgeom::KvGeomPlannerConfig bad_pc = pc;
    bad_pc.raw_bits_per_element = 8;
    CHECK(kv_bridge_plan_geometry_from_result(r, cfg, gc, bad_pc, plan, &why) ==
          KvBridgeStatus::NoDataShape);
    bad_pc = pc;
    bad_pc.total_byte_budget = 0;
    bad_pc.target_compression_ratio = 0.0;
    CHECK(kv_bridge_plan_geometry_from_result(r, cfg, gc, bad_pc, plan, &why) ==
          KvBridgeStatus::NoDataInvalidConfig);
    kvgeom::KvGeomPlannerConfig tiny = pc;
    tiny.total_byte_budget = 1;
    CHECK(kv_bridge_plan_geometry_from_result(r, cfg, gc, tiny, plan, &why) ==
          KvBridgeStatus::RedImpossibleBudget);
}

// -----------------------------------------------------------------------------
// 5. Measured-trial records, classifier/model provenance, receipt, tuner
// -----------------------------------------------------------------------------

std::array<double, kvpolicy::kKvPolicyActionCount> synthetic_errors(
        const kvpolicy::KvPolicyFeatures & f) {
    constexpr size_t A = kvpolicy::kKvPolicyActionCount;
    std::array<double, A> err{};
    const double rank = f.effective_rank;
    const double inv_e = 1.0 - f.energy_concentration;
    const double inv_s = 1.0 - f.head_sharing;
    const double o = f.outlier_ratio;
    const double h = f.entropy;
    const double a = f.attention_sensitivity;
    const double q2 = 0.050 + 0.16 * h * h + 0.20 * o * o + 0.05 * inv_e * inv_e + 0.03 * a * a;
    const double q3 = 0.030 + 0.095 * h * h + 0.13 * o * o + 0.03 * inv_e * inv_e + 0.02 * a * a;
    const double q4 = 0.017 + 0.060 * h * h + 0.085 * o * o + 0.02 * inv_e * inv_e + 0.012 * a * a;
    const double q6 = 0.010 + 0.032 * h * h + 0.050 * o * o + 0.012 * inv_e * inv_e + 0.007 * a * a;
    const double q8 = 0.006 + 0.016 * h * h + 0.030 * o * o + 0.006 * inv_e * inv_e + 0.004 * a * a;
    const double spectral = 0.0035 + 0.20 * rank * rank + 0.03 * inv_e * inv_e + 0.015 * a * a;
    const double tensor = 0.0045 + 0.12 * rank * rank + 0.06 * inv_s * inv_s + 0.018 * h * h;
    const double headshare = 0.0025 + 0.17 * inv_s * inv_s + 0.028 * o * o + 0.010 * h * h;
    const double dictionary = 0.0055 + 0.11 * h * h + 0.055 * o * o + 0.02 * inv_e * inv_e;
    const double feedback = 0.002 + 0.42 * q4;
    const double composed = 0.0018 + 0.11 * rank * rank + 0.06 * inv_s * inv_s +
                            0.035 * h * h + 0.045 * o * o + 0.01 * a * a;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Lossless)] = 0.0;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Quant2)] = q2;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Quant3)] = q3;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Quant4)] = q4;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Quant6)] = q6;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Quant8)] = q8;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::SpectralLowRank)] = spectral;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::TensorTrain)] = tensor;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::HeadSharing)] = headshare;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Dictionary)] = dictionary;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::ErrorFeedback)] = feedback;
    err[static_cast<size_t>(kvpolicy::KvPolicyActionId::Composed)] = composed;
    return err;
}

std::vector<KvBridgeCodecTrial> synthetic_trials(
        const kvpolicy::KvPolicyFeatures & f, uint64_t seed) {
    constexpr size_t A = kvpolicy::kKvPolicyActionCount;
    const std::array<double, A> err = synthetic_errors(f);
    const double ratio[A] = {
        1.00, 0.15, 0.20, 0.28, 0.40, 0.52,
        0.40, 0.34, 0.28, 0.26, 0.34, 0.44,
    };
    Rng rng(seed);
    std::vector<KvBridgeCodecTrial> trials;
    trials.reserve(A);
    for (size_t c = 0; c < A; ++c) {
        KvBridgeCodecTrial t;
        t.action = static_cast<kvpolicy::KvPolicyActionId>(c);
        if (c == 0) {
            t.measured_error = 0.0;
            t.encoded_bytes = f.block_bytes;
        } else {
            const double noise = 0.01 * (rng.uni() * 2.0 - 1.0);
            const double bnoise = 0.005 * (rng.uni() * 2.0 - 1.0);
            t.measured_error = std::min(
                    1.0, std::max(0.0, err[c] * (1.0 + noise)));
            double bd = static_cast<double>(f.block_bytes) * ratio[c] *
                        (1.0 + bnoise);
            uint64_t eb = static_cast<uint64_t>(bd + 0.5);
            if (eb < 8) eb = 8;
            if (eb > f.block_bytes) eb = f.block_bytes;
            t.encoded_bytes = eb;
        }
        t.weight = 1.0;
        trials.push_back(t);
    }
    return trials;
}

std::vector<kvfeat::KvFeatResult> structured_policy_fixtures() {
    const uint32_t rows = 32, cols = 16;
    std::vector<kvfeat::KvFeatResult> out;
    out.push_back(extract_matrix(
            make_low_rank(rows, cols, 2, 2, 0x5011ULL),
            peak_attention(rows)));
    out.push_back(extract_matrix(
            make_shared_head(rows, cols, 2, 0x5012ULL),
            uniform_attention(rows)));
    out.push_back(extract_matrix(
            make_outlier(rows, cols, 2, 0x5013ULL),
            peak_attention(rows)));
    out.push_back(extract_matrix(
            make_dense(rows, cols, 2, 0x5014ULL),
            uniform_attention(rows)));
    out.push_back(extract_matrix(
            make_attention_varying(rows, cols, 2, 0x5015ULL),
            peak_attention(rows)));
    out.push_back(policy_capture_fixture(0x5016ULL));
    return out;
}

void test_records_classifier_provenance_receipt_tuner() {
    const KvBridgeConfig cfg = default_config();
    const std::vector<kvfeat::KvFeatResult> fixtures =
            structured_policy_fixtures();
    CHECK(fixtures.size() == 6u);

    std::vector<KvBridgeBoundRecord> all_bound;
    for (size_t i = 0; i < fixtures.size(); ++i) {
        KvPolicyFeatureMapping fm;
        std::string why;
        CHECK(kv_bridge_policy_features_from_result(
                      fixtures[i], cfg, fm, &why) == KvBridgeStatus::Ok);
        std::vector<KvBridgeCodecTrial> trials = synthetic_trials(
                fm.features, 0x6000ULL + i);
        std::vector<KvBridgeBoundRecord> bound;
        CHECK(kv_bridge_bound_records_from_trials(
                      fixtures[i], trials, cfg, bound, &why) ==
              KvBridgeStatus::Ok);
        CHECK(bound.size() == kvpolicy::kKvPolicyActionCount);
        for (const KvBridgeBoundRecord & br : bound) {
            CHECK(br.feature_sha256 == fixtures[i].sha256);
            CHECK(br.source_label == "SYNTHETIC");
            CHECK(kvpolicy::kv_policy_record_valid(br.record, nullptr));
            CHECK(br.record.features.block_bytes == fm.features.block_bytes);
            all_bound.push_back(br);
        }
    }
    CHECK(all_bound.size() ==
          fixtures.size() * kvpolicy::kKvPolicyActionCount);

    // Bound-record digest determinism/tamper.
    std::string d1, d2, why;
    CHECK(kv_bridge_bound_records_digest(all_bound, d1, &why) ==
          KvBridgeStatus::Ok);
    CHECK(d1.size() == 64);
    CHECK(kv_bridge_bound_records_digest(all_bound, d2, &why) ==
          KvBridgeStatus::Ok);
    CHECK(d1 == d2);
    std::vector<KvBridgeBoundRecord> mutated = all_bound;
    mutated[1].record.measured_error =
            std::fmod(mutated[1].record.measured_error + 0.05, 1.0);
    std::string d3;
    CHECK(kv_bridge_bound_records_digest(mutated, d3, &why) ==
          KvBridgeStatus::Ok);
    CHECK(d3 != d1);

    // Plain records for classifier training.
    std::vector<kvpolicy::KvPolicyRecord> plain;
    CHECK(kv_bridge_plain_records(all_bound, plain, &why) ==
          KvBridgeStatus::Ok);
    CHECK(plain.size() == all_bound.size());
    for (const kvpolicy::KvPolicyRecord & rec : plain) {
        CHECK(kvpolicy::kv_policy_record_valid(rec, nullptr));
    }

    kvpolicy::KvPolicyTrainConfig tcfg;
    tcfg.min_records = 24;
    tcfg.min_records_per_action = 4;
    tcfg.holdout_fraction = 0.25;
    tcfg.classifier_iterations = 120;
    tcfg.classifier_learning_rate = 0.25;
    tcfg.ood_z_threshold = 6.0;
    kvpolicy::KvPolicyClassifier clf;
    CHECK(clf.train(plain, tcfg) == kvpolicy::KvPolicyStatus::Ok);
    CHECK(clf.valid());
    CHECK(clf.model_sha256().size() == 64);

    // Model provenance binds feature SHA set + records + model SHA.
    KvBridgeModelProvenance prov;
    CHECK(kv_bridge_model_provenance(all_bound, clf, prov, &why) ==
          KvBridgeStatus::Ok);
    CHECK(prov.status == KvBridgeStatus::Ok);
    CHECK(prov.source_label == "SYNTHETIC");
    CHECK(prov.features_sha256.size() == 64);
    CHECK(prov.records_sha256 == d1);
    CHECK(prov.model_sha256 == clf.model_sha256());
    CHECK(prov.sha256.size() == 64);
    CHECK(prov.sha256 == kv_bridge_sha256_hex(prov.canonical_json));
    CHECK(kv_bridge_verify_model_provenance(prov, &why) ==
          KvBridgeStatus::Ok);
    KvBridgeModelProvenance prov2;
    CHECK(kv_bridge_model_provenance(all_bound, clf, prov2, nullptr) ==
          KvBridgeStatus::Ok);
    CHECK(prov2.canonical_json == prov.canonical_json);
    CHECK(prov2.sha256 == prov.sha256);
    KvBridgeModelProvenance tprov = prov;
    tprov.canonical_json[5] = (tprov.canonical_json[5] == 'a') ? 'b' : 'a';
    CHECK(kv_bridge_verify_model_provenance(tprov, &why) ==
          KvBridgeStatus::RedTamperedReceipt);
    tprov = prov;
    tprov.sha256[0] = (tprov.sha256[0] == '0') ? '1' : '0';
    CHECK(kv_bridge_verify_model_provenance(tprov, &why) ==
          KvBridgeStatus::RedShaMismatch);
    tprov = prov;
    tprov.records_sha256[0] = (tprov.records_sha256[0] == '0') ? '1' : '0';
    CHECK(kv_bridge_verify_model_provenance(tprov, &why) ==
          KvBridgeStatus::RedTamperedReceipt);
    tprov = prov;
    tprov.features_sha256[0] = (tprov.features_sha256[0] == '0') ? '1' : '0';
    CHECK(kv_bridge_verify_model_provenance(tprov, &why) ==
          KvBridgeStatus::RedTamperedReceipt);

    // Untrained classifier -> typed invalid model.
    kvpolicy::KvPolicyClassifier untrained;
    KvBridgeModelProvenance bad_prov;
    CHECK(kv_bridge_model_provenance(all_bound, untrained, bad_prov, &why) ==
          KvBridgeStatus::RedInvalidModel);

    // Classifier integration: map fixture -> classify/decide.
    KvPolicyFeatureMapping lowrank_map;
    CHECK(kv_bridge_policy_features_from_result(
                  fixtures[0], cfg, lowrank_map, &why) ==
          KvBridgeStatus::Ok);
    kvpolicy::KvPolicyClassification cls = clf.classify(lowrank_map.features);
    CHECK(cls.status == kvpolicy::KvPolicyStatus::Ok ||
          cls.status == kvpolicy::KvPolicyStatus::FallbackOod);
    kvpolicy::KvPolicyDecisionConfig dcfg;
    dcfg.error_budget = 0.25;
    dcfg.error_weight = 4.0;
    kvpolicy::KvPolicyDecision decision =
            clf.decide(lowrank_map.features, dcfg);
    CHECK(kvpolicy::kv_policy_status_usable(decision.status));
    CHECK(decision.action_name ==
          kvpolicy::kv_policy_action_name(decision.action));
    CHECK(decision.model_sha256 == clf.model_sha256());
    CHECK(decision.canonical_json ==
          kvpolicy::kv_policy_decision_receipt_json(decision));
    CHECK(decision.receipt_sha256 ==
          kv_bridge_sha256_hex(decision.canonical_json));
    CHECK(decision.canonical_json.find("\"scope\":\"SYNTHETIC-MODEL\"") !=
          std::string::npos);

    // Geometry plan for structured capture used in combined receipt.
    kvfeat::KvFeatResult geo_result = structured_capture_fixture();
    KvBridgeGeometryMapping gm;
    CHECK(kv_bridge_geometry_from_result(
                  geo_result, cfg, default_constraints(), gm, &why) ==
          KvBridgeStatus::Ok);
    KvBridgeGeometryPlanResult plan;
    CHECK(kv_bridge_plan_geometry_from_result(
                  geo_result, cfg, default_constraints(),
                  default_planner_config(), plan, &why) ==
          KvBridgeStatus::Ok);
    CHECK(plan.status == KvBridgeStatus::Ok);

    // Combined feature + policy + geometry receipt.
    KvBridgeReceiptInputs rin;
    rin.source_label = "SYNTHETIC";
    rin.feature_sha256 = fixtures[0].sha256;
    rin.policy_features_sha256 = lowrank_map.policy_features_sha256;
    rin.policy_records_sha256 = d1;
    rin.policy_model_sha256 = clf.model_sha256();
    rin.policy_decision_sha256 = decision.receipt_sha256;
    rin.geometry_signature_sha256 = gm.signature_sha256;
    rin.geometry_plan_digest = plan.geometry.plan_digest;
    rin.geometry_receipt_digest = plan.geometry.receipt_digest;
    KvBridgeReceipt receipt;
    CHECK(kv_bridge_make_receipt(rin, receipt, &why) == KvBridgeStatus::Ok);
    CHECK(receipt.status == KvBridgeStatus::Ok);
    CHECK(receipt.canonical_json.find("\"schema\":\"kvbridge.v1\"") !=
          std::string::npos);
    CHECK(receipt.canonical_json.find("\"scope\":\"SYNTHETIC-BRIDGE\"") !=
          std::string::npos);
    CHECK(receipt.canonical_json.find(rin.feature_sha256) != std::string::npos);
    CHECK(receipt.canonical_json.find(rin.policy_model_sha256) !=
          std::string::npos);
    CHECK(receipt.canonical_json.find(rin.geometry_plan_digest) !=
          std::string::npos);
    CHECK(receipt.sha256.size() == 64);
    CHECK(receipt.sha256 == kv_bridge_sha256_hex(receipt.canonical_json));
    CHECK(kv_bridge_verify_receipt(receipt, &why) == KvBridgeStatus::Ok);
    KvBridgeReceipt receipt2;
    CHECK(kv_bridge_make_receipt(rin, receipt2, nullptr) == KvBridgeStatus::Ok);
    CHECK(receipt2.canonical_json == receipt.canonical_json);
    CHECK(receipt2.sha256 == receipt.sha256);

    // Receipt tamper / malformed / missing.
    KvBridgeReceipt tr = receipt;
    tr.inputs.feature_sha256[0] =
            (tr.inputs.feature_sha256[0] == '0') ? '1' : '0';
    CHECK(kv_bridge_verify_receipt(tr, &why) ==
          KvBridgeStatus::RedTamperedReceipt);
    tr = receipt;
    tr.canonical_json[8] = (tr.canonical_json[8] == 'a') ? 'b' : 'a';
    CHECK(kv_bridge_verify_receipt(tr, &why) ==
          KvBridgeStatus::RedTamperedReceipt);
    tr = receipt;
    tr.sha256[0] = (tr.sha256[0] == '0') ? '1' : '0';
    CHECK(kv_bridge_verify_receipt(tr, &why) ==
          KvBridgeStatus::RedShaMismatch);
    tr = receipt;
    tr.canonical_json.clear();
    CHECK(kv_bridge_verify_receipt(tr, &why) ==
          KvBridgeStatus::RedMalformedEnvelope);
    KvBridgeReceiptInputs bad_in = rin;
    bad_in.feature_sha256 = "not-a-hex-digest";
    CHECK(kv_bridge_make_receipt(bad_in, receipt, &why) ==
          KvBridgeStatus::RedMalformedEnvelope);
    bad_in = rin;
    bad_in.feature_sha256.clear();
    CHECK(kv_bridge_make_receipt(bad_in, receipt, &why) ==
          KvBridgeStatus::NoDataMissing);
    bad_in = rin;
    bad_in.policy_features_sha256.clear();
    bad_in.geometry_signature_sha256.clear();
    CHECK(kv_bridge_make_receipt(bad_in, receipt, &why) ==
          KvBridgeStatus::NoDataMissing);
    bad_in = rin;
    bad_in.geometry_receipt_digest.clear();
    CHECK(kv_bridge_make_receipt(bad_in, receipt, &why) ==
          KvBridgeStatus::RedMalformedEnvelope);

    // Tuner adapter: exact mappings only; unsupported fail closed.
    const auto map_action = [&](kvpolicy::KvPolicyActionId a,
                                kvtune::KvCompressionConfig & out) {
        return kv_bridge_action_to_tuner_config(a, 0, 0, out, &why);
    };
    kvtune::KvCompressionConfig tcfg_c;
    CHECK(map_action(kvpolicy::KvPolicyActionId::Lossless, tcfg_c) ==
          KvBridgeStatus::Ok);
    CHECK(tcfg_c.kind == kvtune::KvCompressionKind::Lossless);
    CHECK(map_action(kvpolicy::KvPolicyActionId::Quant4, tcfg_c) ==
          KvBridgeStatus::Ok);
    CHECK(tcfg_c.kind == kvtune::KvCompressionKind::NaiveQuant);
    CHECK(tcfg_c.quant_bits == 4);
    CHECK(kvtune::kv_compression_config_valid(tcfg_c));
    CHECK(map_action(kvpolicy::KvPolicyActionId::SpectralLowRank, tcfg_c) ==
          KvBridgeStatus::Ok);
    CHECK(tcfg_c.kind == kvtune::KvCompressionKind::Spectral);
    CHECK(tcfg_c.spectral_components == 8);
    CHECK(map_action(kvpolicy::KvPolicyActionId::TensorTrain, tcfg_c) ==
          KvBridgeStatus::Ok);
    CHECK(tcfg_c.kind == kvtune::KvCompressionKind::Tensor);
    CHECK(tcfg_c.rank == 4);
    CHECK(kv_bridge_action_to_tuner_config(
                  kvpolicy::KvPolicyActionId::SpectralLowRank, 12, 0,
                  tcfg_c, &why) == KvBridgeStatus::Ok);
    CHECK(tcfg_c.spectral_components == 12);
    CHECK(map_action(kvpolicy::KvPolicyActionId::HeadSharing, tcfg_c) ==
          KvBridgeStatus::NoDataUnsupportedAction);
    CHECK(map_action(kvpolicy::KvPolicyActionId::Dictionary, tcfg_c) ==
          KvBridgeStatus::NoDataUnsupportedAction);
    CHECK(map_action(kvpolicy::KvPolicyActionId::ErrorFeedback, tcfg_c) ==
          KvBridgeStatus::NoDataUnsupportedAction);
    CHECK(map_action(kvpolicy::KvPolicyActionId::Composed, tcfg_c) ==
          KvBridgeStatus::NoDataUnsupportedAction);
    CHECK(map_action(static_cast<kvpolicy::KvPolicyActionId>(99), tcfg_c) ==
          KvBridgeStatus::NoDataUnsupportedAction);

    // Tuner integration callable.
    kvtune::KvTunerConfig tuner_cfg;
    tuner_cfg.shape.layers = 2;
    tuner_cfg.shape.heads = 2;
    tuner_cfg.shape.head_dim = 8;
    tuner_cfg.shape.context_tokens = 32;
    kvtune::OnlineKvCompressionTuner tuner(tuner_cfg);
    CHECK(tuner.config_valid());
    kvtune::KvCostEstimate est = kvtune::kv_estimate_cost(tcfg_c, tuner_cfg.shape);
    CHECK(est.bytes_per_token > 0);
    CHECK(est.compression_ratio >= 1.0);
    kvtune::KvTelemetry telem;
    telem.present = true;
    telem.sample_count = 8;
    telem.reconstruction_error = 0.01;
    telem.attention_kl = 0.01;
    telem.drift = 0.0;
    telem.acceptance = 1.0;
    telem.quality_violations = 0;
    telem.current_vram_bytes = 0;
    telem.current_latency_us = 0.0;
    const kvtune::KvTunerDecision td = tuner.decide(telem, 0);
    CHECK(kvtune::kv_tuner_status_ok(td.status));
    CHECK(!td.config_digest.empty());
    CHECK(kvtune::kv_compression_config_valid(td.config));
}

// -----------------------------------------------------------------------------
// 6. Matched mapping controls (structured vs isotropic)
// -----------------------------------------------------------------------------

void test_matched_controls() {
    const KvBridgeConfig cfg = default_config();
    const KvBridgeGeometryConstraints gc = default_constraints();
    const kvgeom::KvGeomPlannerConfig pc = default_planner_config();

    const uint32_t rows = 32, cols = 16;
    std::vector<KvBridgeControlFixture> routing;
    {
        KvBridgeControlFixture fx;
        fx.name = "lowrank";
        fx.result = extract_matrix(
                make_low_rank(rows, cols, 2, 2, 0x7011ULL),
                peak_attention(rows));
        fx.expected_route = KvBridgeControlRoute::SpectralLowRank;
        routing.push_back(fx);
    }
    {
        KvBridgeControlFixture fx;
        fx.name = "shared-head";
        fx.result = extract_matrix(
                make_shared_head(rows, cols, 2, 0x7012ULL),
                uniform_attention(rows));
        fx.expected_route = KvBridgeControlRoute::HeadSharing;
        routing.push_back(fx);
    }
    {
        KvBridgeControlFixture fx;
        fx.name = "outlier";
        fx.result = extract_matrix(
                make_outlier(rows, cols, 2, 0x7013ULL),
                peak_attention(rows));
        fx.expected_route = KvBridgeControlRoute::OutlierFeedback;
        routing.push_back(fx);
    }
    {
        KvBridgeControlFixture fx;
        fx.name = "dense";
        fx.result = extract_matrix(
                make_dense(rows, cols, 2, 0x7014ULL),
                uniform_attention(rows));
        fx.expected_route = KvBridgeControlRoute::QuantHigh;
        routing.push_back(fx);
    }
    {
        KvBridgeControlFixture fx;
        fx.name = "attention";
        fx.result = extract_matrix(
                make_attention_varying(rows, cols, 2, 0x7015ULL),
                peak_attention(rows));
        fx.expected_route = KvBridgeControlRoute::AttentionSensitive;
        routing.push_back(fx);
    }

    kvfeat::KvFeatResult structured = structured_capture_fixture();
    kvfeat::KvFeatResult isotropic = isotropic_capture_fixture();
    KvBridgeControlReport report;
    std::string why;
    CHECK(kv_bridge_evaluate_controls(
                  routing, structured, isotropic, cfg, gc, pc,
                  report, &why) == KvBridgeStatus::Ok);
    CHECK(report.status == KvBridgeStatus::Ok);
    CHECK(report.structured_cases == routing.size());
    CHECK_MSG(report.feature_routed_correct == routing.size(),
              "feature-based mapping should route all structured regimes");
    CHECK_MSG(report.naive_routed_correct < report.feature_routed_correct,
              "naive raw/normalized mapping should route fewer regimes");
    CHECK(report.feature_beats_naive_routing);
    CHECK_MSG(report.feature_geometry_informative,
              "feature geometry should be informative on structured capture");
    CHECK_MSG(!report.naive_geometry_informative,
              "naive uniform geometry must be non-informative");
    CHECK_MSG(report.feature_beats_naive_geometry,
              "feature mapping should beat naive mapping on structured geometry");
    CHECK_MSG(report.isotropic_no_win,
              "isotropic/unstructured control must claim no win");
    CHECK(!report.isotropic_feature_informative);
    CHECK(!report.isotropic_naive_informative);
    CHECK(!report.isotropic_feature_beats_uniform);
    CHECK(!report.isotropic_naive_beats_uniform);

    // Guard branches for the control harness.
    CHECK(kv_bridge_evaluate_controls(
                  {}, structured, isotropic, cfg, gc, pc,
                  report, &why) == KvBridgeStatus::NoDataInsufficient);
    std::vector<KvBridgeControlFixture> bad_route = routing;
    bad_route[0].expected_route = KvBridgeControlRoute::Unknown;
    CHECK(kv_bridge_evaluate_controls(
                  bad_route, structured, isotropic, cfg, gc, pc,
                  report, &why) == KvBridgeStatus::NoDataInvalidConfig);
    kvgeom::KvGeomPlannerConfig bad_pc = pc;
    bad_pc.raw_bits_per_element = 8;
    CHECK(kv_bridge_evaluate_controls(
                  routing, structured, isotropic, cfg, gc, bad_pc,
                  report, &why) == KvBridgeStatus::NoDataShape);

    // Direct route names for every enum value are stable/non-empty.
    for (int i = 0; i <= 6; ++i) {
        const auto r = static_cast<KvBridgeControlRoute>(i);
        CHECK(std::string(kv_bridge_control_route_name(r)) != "?");
    }
}

} // namespace

int main() {
    std::printf("[SYNTHETIC] R285 KV feature->policy/geometry bridge tests\n");
    test_metadata_and_validation();
    test_policy_mapping_equivalence();
    test_policy_guards();
    test_geometry_mapping_and_planner();
    test_records_classifier_provenance_receipt_tuner();
    test_matched_controls();
    std::printf("passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
