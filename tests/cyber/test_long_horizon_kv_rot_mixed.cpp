// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv_rot_mixed; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Integration tests: R235 rotational-entropy (KVRE) and R255 mixed-precision
// (KVMP) KV codecs wired as production policy arms in long_horizon_kv and
// MultiTurnKvRing alongside the default CKV2 and prior codec arms.
// Standalone C++17, no external test framework.

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/long_horizon_kv.hpp"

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

using cyber_llama::horizon::KvCodecBlockStats;
using cyber_llama::horizon::KvCodecPolicy;
using cyber_llama::horizon::KvCodecPolicyConfig;
using cyber_llama::horizon::KvCodecStatus;
using cyber_llama::horizon::MultiTurnKvRing;
using cyber_llama::horizon::MultiTurnKvStats;
using cyber_llama::horizon::TurnEntry;

void store_le_f32(uint8_t * p, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    p[0] = static_cast<uint8_t>(bits & 0xFFu);
    p[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
}

float load_le_f32(const uint8_t * p) {
    const uint32_t bits = static_cast<uint32_t>(p[0])
                        | (static_cast<uint32_t>(p[1]) << 8)
                        | (static_cast<uint32_t>(p[2]) << 16)
                        | (static_cast<uint32_t>(p[3]) << 24);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<uint8_t> floats_to_le_bytes(const std::vector<float> & block) {
    std::vector<uint8_t> out(block.size() * sizeof(float));
    for (size_t i = 0; i < block.size(); ++i) {
        store_le_f32(out.data() + i * 4u, block[i]);
    }
    return out;
}

std::vector<float> make_kv(uint32_t tokens, uint32_t dim, uint32_t tag) {
    std::vector<float> v(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            const double x = static_cast<double>(t) * 0.17 +
                             static_cast<double>(d) * 0.09 +
                             static_cast<double>(tag) * 0.13;
            double val = 0.9 * std::sin(x) + 0.35 * std::cos(1.7 * x + 0.3) +
                         0.12 * std::sin(0.37 * x + static_cast<double>(t));
            if ((t * 31u + d * 7u + tag) % 89u == 0u) {
                val *= 3.5;
            }
            v[static_cast<size_t>(t) * dim + d] = static_cast<float>(val);
        }
    }
    return v;
}

double rel_frob_err(const std::vector<uint8_t> & a,
                    const std::vector<uint8_t> & b) {
    if (a.size() != b.size() || (a.size() % 4u) != 0u) {
        return std::numeric_limits<double>::infinity();
    }
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size() / 4u; ++i) {
        const double av = static_cast<double>(load_le_f32(a.data() + i * 4u));
        const double bv = static_cast<double>(load_le_f32(b.data() + i * 4u));
        if (!std::isfinite(av) || !std::isfinite(bv)) {
            return std::numeric_limits<double>::infinity();
        }
        const double d = av - bv;
        num += d * d;
        den += av * av;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

double max_abs_err(const std::vector<uint8_t> & a,
                   const std::vector<uint8_t> & b) {
    if (a.size() != b.size() || (a.size() % 4u) != 0u) {
        return std::numeric_limits<double>::infinity();
    }
    double mx = 0.0;
    for (size_t i = 0; i < a.size() / 4u; ++i) {
        const double av = static_cast<double>(load_le_f32(a.data() + i * 4u));
        const double bv = static_cast<double>(load_le_f32(b.data() + i * 4u));
        if (!std::isfinite(av) || !std::isfinite(bv)) {
            return std::numeric_limits<double>::infinity();
        }
        mx = std::max(mx, std::fabs(av - bv));
    }
    return mx;
}

bool starts_with(const std::vector<uint8_t> & wire, const char magic[4]) {
    return wire.size() >= 4u && std::memcmp(wire.data(), magic, 4u) == 0;
}

bool nodata_reason(KvCodecStatus st) {
    return std::strncmp(cyber_llama::horizon::kv_codec_status_reason(st),
                        "NODATA:", 7u) == 0;
}

KvCodecPolicyConfig make_rot_policy(uint8_t bits = 8u,
                                    double budget = 0.05) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::KvRotEntropy;
    cfg.kvrot.block_size = 32u;
    cfg.kvrot.bits = bits;
    cfg.kvrot.quant_mode = cyber_llama::kvrotent::KvRotQuantMode::Symmetric;
    cfg.kvrot.bit_mode = cyber_llama::kvrotent::KvRotBitMode::Fixed;
    cfg.kvrot.rotate = true;
    cfg.kvrot.scale_format = cyber_llama::kvrotent::KvRotScaleFormat::Auto;
    cfg.kvrot.allow_entropy = true;
    cfg.kvrot.allow_outlier_split = true;
    cfg.kvrot.allow_raw_fallback = true;
    cfg.kvrot.lossless_raw = false;
    cfg.max_relative_error = budget;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1u;
    cfg.min_dim = 1u;
    return cfg;
}

KvCodecPolicyConfig make_mp_policy(double budget = 0.05) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::KvMixedPrecision;
    cfg.kvmp.tile_size = 64u;
    cfg.kvmp.row_width = 0u;
    cfg.kvmp.rotate = true;
    cfg.kvmp.allow_entropy = true;
    cfg.kvmp.allow_raw_tiles = true;
    cfg.kvmp.allow_raw_fallback = true;
    cfg.kvmp.max_rel_error = budget;
    cfg.kvmp.max_tile_rel_error = 0.0;
    cfg.kvmp.max_abs_error = 0.0;
    cfg.max_relative_error = budget;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1u;
    cfg.min_dim = 1u;
    return cfg;
}

bool stats_match_restore(const KvCodecBlockStats & e,
                         const KvCodecBlockStats & r) {
    if (e.codec != r.codec || e.tokens != r.tokens || e.dim != r.dim ||
        e.blocks != r.blocks || e.block_size_used != r.block_size_used ||
        e.bits_used != r.bits_used || e.bits_used_min != r.bits_used_min ||
        e.rotated != r.rotated || e.lossless != r.lossless ||
        e.entropy_used != r.entropy_used ||
        e.outlier_used != r.outlier_used ||
        e.outlier_blocks != r.outlier_blocks ||
        e.entropy_rows != r.entropy_rows || e.rle_rows != r.rle_rows ||
        e.huffman_rows != r.huffman_rows || e.raw_rows != r.raw_rows ||
        e.rice_tiles != r.rice_tiles || e.raw_tiles != r.raw_tiles ||
        e.meta_bytes != r.meta_bytes || e.payload_bytes != r.payload_bytes ||
        e.codec_fallback_used != r.codec_fallback_used) {
        return false;
    }
    for (uint32_t i = 0; i < cyber_llama::kvmp::kKvMpWidthLevels; ++i) {
        if (e.width_counts[i] != r.width_counts[i]) return false;
    }
    return true;
}

void test_policy_names_and_validation() {
    std::printf("[SECTION] policy_names_and_validation\n");
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::KvRotEntropy),
                      "kv-rot-entropy") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::KvMixedPrecision),
                      "kv-mixed-precision") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::ComposedStack),
                      "composed-stack") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::Ckv2Lossless),
                      "ckv2-lossless") == 0);
    CHECK(static_cast<uint8_t>(KvCodecPolicy::KvRotEntropy) == 7u);
    CHECK(static_cast<uint8_t>(KvCodecPolicy::KvMixedPrecision) == 8u);

    const KvCodecPolicyConfig rot_good = make_rot_policy();
    const KvCodecPolicyConfig mp_good = make_mp_policy();
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(rot_good) ==
          KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(mp_good) ==
          KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(
                  KvCodecPolicyConfig{}) == KvCodecStatus::Ok);

    // KVRE config validation.
    {
        KvCodecPolicyConfig bad = rot_good;
        bad.kvrot.bits = 1u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.bits = 9u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.rotate = true;
        bad.kvrot.block_size = 24u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.scale_format =
                cyber_llama::kvrotent::KvRotScaleFormat::RowLog8;
        bad.kvrot.quant_mode =
                cyber_llama::kvrotent::KvRotQuantMode::Asymmetric;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.min_bits = 6u;
        bad.kvrot.max_bits = 4u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.target_rel_error = -0.01;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.target_rel_error = 1.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.target_rel_error =
                std::numeric_limits<double>::quiet_NaN();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.outlier_energy_threshold = 2.0;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.max_elements = 0u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.kvrot.max_wire_bytes = 16u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.max_relative_error = -0.1;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.max_relative_error = 1.2;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.max_relative_error = std::numeric_limits<double>::quiet_NaN();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = rot_good;
        bad.min_compression_ratio = 0.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // KVMP config validation.
    {
        KvCodecPolicyConfig bad = mp_good;
        bad.kvmp.tile_size = 7u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.tile_size = 4u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.max_rel_error = -0.01;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.max_rel_error = 1.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.max_tile_rel_error = -1.0;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.max_abs_error = -1.0;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.max_abs_error = std::numeric_limits<double>::quiet_NaN();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        for (bool & b : bad.kvmp.allow_bits) b = false;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.max_elements = 0u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.kvmp.max_wire_bytes = 0u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.max_relative_error = -0.1;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.max_relative_error = 1.1;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = mp_good;
        bad.max_relative_error =
                std::numeric_limits<double>::infinity();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Unsupported enum still rejected.
    {
        KvCodecPolicyConfig bad = mp_good;
        bad.codec = static_cast<KvCodecPolicy>(99);
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Ring configure rejects invalid config without clobbering prior policy.
    {
        MultiTurnKvRing ring;
        CHECK(ring.configure_codec_policy(rot_good) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::InvalidArgument);
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(rot_good) == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::KvRotEntropy);
        KvCodecPolicyConfig bad = rot_good;
        bad.kvrot.bits = 9u;
        CHECK(ring.configure_codec_policy(bad) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::UnsupportedConfig);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::KvRotEntropy);
        CHECK(ring.configure_codec_policy(mp_good) == 0);
        bad = mp_good;
        bad.kvmp.tile_size = 7u;
        CHECK(ring.configure_codec_policy(bad) < 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::KvMixedPrecision);
        CHECK(std::strcmp(ring.last_codec_reason(),
                          "NODATA:unsupported-config") == 0);
    }
}

void test_default_arms_preserved() {
    std::printf("[SECTION] default_arms_preserved\n");
    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_kv(kTokens, kDim, 0u));
    KvCodecPolicyConfig def;
    CHECK(def.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(def) ==
          KvCodecStatus::Ok);

    std::vector<uint8_t> ref_wire;
    CHECK(cyber_llama::kv::ckv2_compress_bytes(
                  raw.data(), raw.size(), ref_wire) == 0);
    std::vector<uint8_t> wire;
    KvCodecBlockStats st;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  def, raw.data(), raw.size(), kTokens, wire, &st) ==
          KvCodecStatus::Ok);
    CHECK(wire == ref_wire);
    CHECK(starts_with(wire, "CKV2"));
    CHECK(st.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(st.lossless);
    CHECK(st.width_counts[0] == 0u && st.rice_tiles == 0u);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 16u) == 0);
    CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 1u && spilled[0] == 0u);
    const TurnEntry * e = ring.find_turn(0u);
    CHECK(e && e->is_cold && e->cold_codec == KvCodecPolicy::Ckv2Lossless);
    if (e) CHECK(e->cold_ckv2 == ref_wire);
    std::vector<uint8_t> restored;
    CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
    CHECK(restored == raw);
    const MultiTurnKvStats stats = ring.stats();
    CHECK(stats.kvrot_turns == 0u && stats.kvmp_turns == 0u);
    CHECK(stats.astr_turns == 0u && stats.composed_turns == 0u);
    CHECK(stats.kvquant_turns == 0u && stats.mps_turns == 0u);

    // Existing KVQL arm is not hijacked by the new branches.
    KvCodecPolicyConfig kvql;
    kvql.codec = KvCodecPolicy::KvQuantLadder;
    kvql.kvquant.block_size = 32u;
    kvql.kvquant.bits = 4u;
    kvql.kvquant.mode = cyber_llama::kvquant::KvQuantMode::Symmetric;
    kvql.kvquant.rotate = true;
    kvql.max_relative_error = 0.25;
    kvql.fallback_to_ckv2 = false;
    std::vector<uint8_t> qwire;
    KvCodecBlockStats qst;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  kvql, raw.data(), raw.size(), kTokens, qwire, &qst) ==
          KvCodecStatus::Ok);
    CHECK(starts_with(qwire, "KVQL"));
    CHECK(qst.codec == KvCodecPolicy::KvQuantLadder);
    CHECK(qst.bits_used_min == 0u && qst.rice_tiles == 0u);
}

void test_rot_arm_roundtrip_stats_determinism() {
    std::printf("[SECTION] rot_arm_roundtrip_stats_determinism\n");
    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<float> block = make_kv(kTokens, kDim, 1u);
    const std::vector<uint8_t> raw = floats_to_le_bytes(block);
    const KvCodecPolicyConfig policy = make_rot_policy(8u, 0.05);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) ==
          KvCodecStatus::Ok);

    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w1, &b1) ==
          KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w2, &b2) ==
          KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(starts_with(w1, "KVRE"));
    CHECK(b1.requested_codec == KvCodecPolicy::KvRotEntropy);
    CHECK(b1.codec == KvCodecPolicy::KvRotEntropy);
    CHECK(b1.status == KvCodecStatus::Ok);
    CHECK(b1.tokens == kTokens && b1.dim == kDim);
    CHECK(b1.blocks == kTokens * ((kDim + 31u) / 32u));
    CHECK(b1.block_size_used == 32u);
    CHECK(b1.bits_used == 8u && b1.bits_used_min == 8u);
    CHECK(b1.rotated);
    CHECK(!b1.lossless);
    CHECK(b1.residual_bound_satisfied);
    CHECK(b1.max_rel_error == 0.05);
    CHECK(std::isfinite(b1.rel_frobenius_error));
    CHECK(b1.rel_frobenius_error >= 0.0);
    CHECK(b1.rel_frobenius_error <= 0.05 + 1e-12);
    CHECK(std::isfinite(b1.max_abs_error) && b1.max_abs_error >= 0.0);
    CHECK(b1.raw_bytes == raw.size());
    CHECK(b1.wire_bytes == w1.size());
    CHECK(b1.compression_ratio >= policy.min_compression_ratio);
    CHECK(b1.payload_bytes > 0u && b1.meta_bytes > 0u);
    CHECK(b1.entropy_used == (b1.entropy_rows > 0u));
    CHECK(b1.outlier_used == (b1.outlier_blocks > 0u));
    CHECK(b1.rle_rows + b1.huffman_rows <= b1.entropy_rows);
    CHECK(!b1.codec_fallback_used);

    // Direct codec wire identity: seam forwards to kv_rot_encode unchanged.
    {
        cyber_llama::kvrotent::KvRotConfig rcfg = policy.kvrot;
        rcfg.target_rel_error = std::min(rcfg.target_rel_error,
                                         policy.max_relative_error);
        std::vector<uint8_t> direct;
        cyber_llama::kvrotent::KvRotStats dst{};
        CHECK(cyber_llama::kvrotent::kv_rot_encode(
                      block.data(), kTokens, kDim, rcfg, direct, &dst) ==
              cyber_llama::kvrotent::KvRotStatus::Ok);
        CHECK(direct == w1);
    }

    std::vector<uint8_t> out;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  w1.data(), w1.size(), out, &rst) == KvCodecStatus::Ok);
    CHECK(out.size() == raw.size());
    CHECK(rst.codec == KvCodecPolicy::KvRotEntropy);
    CHECK(rst.status == KvCodecStatus::Ok);
    CHECK(rst.tokens == kTokens && rst.dim == kDim);
    CHECK(stats_match_restore(b1, rst));
    CHECK(rst.rel_frobenius_error == 0.0 && rst.max_abs_error == 0.0);
    CHECK(rel_frob_err(raw, out) <= 0.05 + 1e-9);
    CHECK(std::fabs(rel_frob_err(raw, out) - b1.rel_frobenius_error) <= 1e-9);
    CHECK(rst.compression_ratio == b1.compression_ratio);

    // Adaptive mode records the min(target, seam budget) and honors it.
    {
        KvCodecPolicyConfig ad = make_rot_policy(4u, 0.10);
        ad.kvrot.bit_mode = cyber_llama::kvrotent::KvRotBitMode::Adaptive;
        ad.kvrot.target_rel_error = 0.05;
        ad.kvrot.min_bits = 2u;
        ad.kvrot.max_bits = 8u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(ad) ==
              KvCodecStatus::Ok);
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      ad, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(w, "KVRE"));
        CHECK(st.max_rel_error == 0.05);
        CHECK(!st.lossless);
        CHECK(st.bits_used >= 2u && st.bits_used <= 8u);
        CHECK(st.bits_used_min >= 2u && st.bits_used_min <= st.bits_used);
        CHECK(std::isfinite(st.rel_frobenius_error));
        CHECK(st.rel_frobenius_error <= 0.05 + 1e-12);
        std::vector<uint8_t> back;
        KvCodecBlockStats rs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w.data(), w.size(), back, &rs) == KvCodecStatus::Ok);
        CHECK(stats_match_restore(st, rs));
        CHECK(rel_frob_err(raw, back) <= 0.05 + 1e-9);
    }
    // Seam budget clamps a looser adaptive target.
    {
        KvCodecPolicyConfig ad = make_rot_policy(4u, 0.03);
        ad.kvrot.bit_mode = cyber_llama::kvrotent::KvRotBitMode::Adaptive;
        ad.kvrot.target_rel_error = 0.20;
        ad.kvrot.min_bits = 2u;
        ad.kvrot.max_bits = 8u;
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      ad, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::Ok);
        CHECK(st.max_rel_error == 0.03);
        CHECK(st.rel_frobenius_error <= 0.03 + 1e-12);
    }

    // Entropy metadata surfaces when a constant row selects RLE.
    {
        KvCodecPolicyConfig ec = make_rot_policy(8u, 0.01);
        ec.kvrot.allow_entropy = true;
        ec.kvrot.allow_outlier_split = false;
        std::vector<float> constant(2u * 128u, 3.25f);
        const std::vector<uint8_t> craw = floats_to_le_bytes(constant);
        std::vector<uint8_t> ew;
        KvCodecBlockStats est;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      ec, craw.data(), craw.size(), 2u, ew, &est) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(ew, "KVRE"));
        CHECK(est.entropy_used);
        CHECK(est.entropy_rows > 0u);
        CHECK(est.rle_rows > 0u);
        CHECK(std::fabs(est.rel_frobenius_error) <= 0.01 + 1e-12);
        std::vector<uint8_t> eback;
        KvCodecBlockStats ers;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      ew.data(), ew.size(), eback, &ers) == KvCodecStatus::Ok);
        CHECK(stats_match_restore(est, ers));
        CHECK(rel_frob_err(craw, eback) <= 0.01 + 1e-9);
    }

    // Forced lossless raw lane is exact and deterministic.
    {
        KvCodecPolicyConfig lc = make_rot_policy(4u, 0.001);
        lc.kvrot.lossless_raw = true;
        lc.min_compression_ratio = 1.05; // lossless lanes skip ratio gate
        std::vector<uint8_t> lw, lw2;
        KvCodecBlockStats lst, lst2;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      lc, raw.data(), raw.size(), kTokens, lw, &lst) ==
              KvCodecStatus::Ok);
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      lc, raw.data(), raw.size(), kTokens, lw2, &lst2) ==
              KvCodecStatus::Ok);
        CHECK(lw == lw2);
        CHECK(starts_with(lw, "KVRE"));
        CHECK(lst.lossless && lst.codec_fallback_used);
        CHECK(lst.rel_frobenius_error == 0.0 && lst.max_abs_error == 0.0);
        std::vector<uint8_t> lback;
        KvCodecBlockStats lrs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      lw.data(), lw.size(), lback, &lrs) == KvCodecStatus::Ok);
        CHECK(lback == raw);
        CHECK(stats_match_restore(lst, lrs));
        CHECK(lrs.lossless && lrs.codec_fallback_used);
    }

    // Adaptive zero target selects exact raw fallback.
    {
        KvCodecPolicyConfig fb = make_rot_policy(8u, 0.0);
        fb.kvrot.bit_mode = cyber_llama::kvrotent::KvRotBitMode::Adaptive;
        fb.kvrot.target_rel_error = 0.0;
        fb.kvrot.allow_raw_fallback = true;
        std::vector<uint8_t> fw;
        KvCodecBlockStats fst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      fb, raw.data(), raw.size(), kTokens, fw, &fst) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(fw, "KVRE"));
        CHECK(fst.lossless && fst.codec_fallback_used);
        CHECK(fst.rel_frobenius_error == 0.0);
        std::vector<uint8_t> fback;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      fw.data(), fw.size(), fback) == KvCodecStatus::Ok);
        CHECK(fback == raw);
    }

    // Error-budget and ratio failures are typed; explicit CKV2 fallback works.
    {
        KvCodecPolicyConfig tight = make_rot_policy(4u, 0.001);
        tight.min_compression_ratio = 1.0;
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        const KvCodecStatus rc = cyber_llama::horizon::compress_kv_block_policy(
                tight, raw.data(), raw.size(), kTokens, w, &st);
        CHECK(rc == KvCodecStatus::ErrorBoundNotMet);
        CHECK(w.empty());
        CHECK(st.status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(nodata_reason(rc));

        KvCodecPolicyConfig fbc = tight;
        fbc.fallback_to_ckv2 = true;
        std::vector<uint8_t> fw;
        KvCodecBlockStats fst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      fbc, raw.data(), raw.size(), kTokens, fw, &fst) ==
              KvCodecStatus::Ok);
        CHECK(fst.fallback_used);
        CHECK(fst.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(fst.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(starts_with(fw, "CKV2"));
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      fw.data(), fw.size(), back) == KvCodecStatus::Ok);
        CHECK(back == raw);

        KvCodecPolicyConfig ratio = make_rot_policy(8u, 0.05);
        ratio.min_compression_ratio = 1.0e6;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      ratio, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(w.empty() && st.status == KvCodecStatus::RatioNotImproved);
        KvCodecPolicyConfig rfbc = ratio;
        rfbc.fallback_to_ckv2 = true;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      rfbc, raw.data(), raw.size(), kTokens, fw, &fst) ==
              KvCodecStatus::Ok);
        CHECK(fst.fallback_used && fst.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(fst.fallback_status == KvCodecStatus::RatioNotImproved);
        CHECK(starts_with(fw, "CKV2"));
    }

    // Malformed / non-finite inputs reject typed.
    {
        std::vector<uint8_t> bad = raw;
        store_le_f32(bad.data() + 8u,
                     std::numeric_limits<float>::infinity());
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      policy, bad.data(), bad.size(), kTokens, w, &st) ==
              KvCodecStatus::NonFiniteInput);
        CHECK(w.empty() && st.status == KvCodecStatus::NonFiniteInput);
        std::vector<uint8_t> weird(13u, 0xAAu);
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      policy, weird.data(), weird.size(), kTokens, w, &st) ==
              KvCodecStatus::UnsupportedConfig);
        CHECK(w.empty() && st.status == KvCodecStatus::UnsupportedConfig);
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      policy, raw.data(), raw.size(), 0u, w, &st) ==
              KvCodecStatus::InsufficientSamples);
        CHECK(w.empty());
    }
}

void test_mixed_arm_roundtrip_stats_determinism() {
    std::printf("[SECTION] mixed_arm_roundtrip_stats_determinism\n");
    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<float> fblock = make_kv(kTokens, kDim, 2u);
    const std::vector<uint8_t> raw = floats_to_le_bytes(fblock);
    const KvCodecPolicyConfig policy = make_mp_policy(0.05);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) ==
          KvCodecStatus::Ok);

    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w1, &b1) ==
          KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w2, &b2) ==
          KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(starts_with(w1, "KVMP"));
    CHECK(b1.requested_codec == KvCodecPolicy::KvMixedPrecision);
    CHECK(b1.codec == KvCodecPolicy::KvMixedPrecision);
    CHECK(b1.status == KvCodecStatus::Ok);
    CHECK(b1.tokens == kTokens && b1.dim == kDim);
    CHECK(b1.blocks == kTokens); // row_width=dim=64, tile_size=64 -> 1 tile/row
    CHECK(b1.block_size_used == 64u);
    CHECK(b1.rotated);
    CHECK(!b1.lossless);
    CHECK(!b1.codec_fallback_used);
    CHECK(b1.residual_bound_satisfied);
    CHECK(b1.max_rel_error == 0.05);
    CHECK(std::isfinite(b1.rel_frobenius_error));
    CHECK(b1.rel_frobenius_error >= 0.0);
    CHECK(b1.rel_frobenius_error <= 0.05 + 1e-12);
    CHECK(std::isfinite(b1.max_abs_error) && b1.max_abs_error >= 0.0);
    CHECK(b1.raw_bytes == raw.size());
    CHECK(b1.wire_bytes == w1.size());
    CHECK(b1.compression_ratio >= policy.min_compression_ratio);
    CHECK(b1.meta_bytes > 0u && b1.payload_bytes > 0u);
    CHECK(b1.entropy_used == (b1.rice_tiles > 0u));
    CHECK(b1.bits_used >= 2u && b1.bits_used <= 32u);
    CHECK(b1.bits_used_min >= 2u && b1.bits_used_min <= b1.bits_used);
    uint32_t tile_sum = 0u;
    for (uint32_t i = 0; i < cyber_llama::kvmp::kKvMpWidthLevels; ++i) {
        tile_sum += b1.width_counts[i];
    }
    CHECK(tile_sum == b1.blocks);
    CHECK(b1.raw_tiles <= b1.blocks);

    // Direct codec wire identity: seam forwards to kv_mp_encode with row_width=dim.
    {
        cyber_llama::kvmp::KvMpConfig mcfg = policy.kvmp;
        mcfg.row_width = kDim;
        mcfg.max_rel_error = std::min(mcfg.max_rel_error,
                                      policy.max_relative_error);
        std::vector<uint8_t> direct;
        cyber_llama::kvmp::KvMpStats mst{};
        CHECK(cyber_llama::kvmp::kv_mp_encode(
                      fblock.data(), fblock.size(), mcfg, direct, &mst) ==
              cyber_llama::kvmp::KvMpStatus::Ok);
        CHECK(direct == w1);
    }

    std::vector<uint8_t> out;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  w1.data(), w1.size(), out, &rst) == KvCodecStatus::Ok);
    CHECK(out.size() == raw.size());
    CHECK(rst.codec == KvCodecPolicy::KvMixedPrecision);
    CHECK(rst.status == KvCodecStatus::Ok);
    CHECK(rst.tokens == kTokens && rst.dim == kDim);
    CHECK(stats_match_restore(b1, rst));
    CHECK(rst.rel_frobenius_error == 0.0 && rst.max_abs_error == 0.0);
    CHECK(rel_frob_err(raw, out) <= 0.05 + 1e-9);
    CHECK(std::fabs(rel_frob_err(raw, out) - b1.rel_frobenius_error) <= 1e-9);
    CHECK(rst.compression_ratio == b1.compression_ratio);

    // Per-tile relative and max-abs bounds are forwarded and enforced.
    {
        KvCodecPolicyConfig pt = make_mp_policy(0.08);
        pt.kvmp.max_tile_rel_error = 0.04;
        pt.kvmp.max_abs_error = 1.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(pt) ==
              KvCodecStatus::Ok);
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      pt, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::Ok);
        CHECK(st.max_rel_error == 0.08);
        std::vector<uint8_t> back;
        KvCodecBlockStats rs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w.data(), w.size(), back, &rs) == KvCodecStatus::Ok);
        CHECK(stats_match_restore(st, rs));
        if (st.lossless) {
            CHECK(back == raw);
        } else {
            CHECK(rel_frob_err(raw, back) <= 0.08 + 1e-9);
            CHECK(std::fabs(rel_frob_err(raw, back) -
                            st.rel_frobenius_error) <= 1e-9);
        }
        CHECK(max_abs_err(raw, back) <= 1.5 + 1e-9);
    }

    // Seam budget clamps a looser codec budget.
    {
        KvCodecPolicyConfig clamp = make_mp_policy(0.05);
        clamp.max_relative_error = 0.02;
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      clamp, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::Ok);
        CHECK(st.max_rel_error == 0.02);
        CHECK(st.rel_frobenius_error <= 0.02 + 1e-12);
    }

    // Rice entropy metadata surfaces on sparse codes.
    {
        KvCodecPolicyConfig sp = make_mp_policy(1.0);
        sp.kvmp.rotate = false;
        sp.kvmp.allow_entropy = true;
        sp.kvmp.allow_raw_tiles = false;
        sp.kvmp.allow_raw_fallback = false;
        sp.max_relative_error = 1.0;
        sp.min_compression_ratio = 1.0;
        for (bool & b : sp.kvmp.allow_bits) b = false;
        sp.kvmp.allow_bits[5] = true; // W8 only
        std::vector<float> sparse(1024u, 0.0f);
        for (size_t i = 0; i < sparse.size(); ++i) {
            if (i % 33u == 7u) sparse[i] = 0.25f;
        }
        const std::vector<uint8_t> sraw = floats_to_le_bytes(sparse);
        std::vector<uint8_t> sw;
        KvCodecBlockStats sst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      sp, sraw.data(), sraw.size(), 16u, sw, &sst) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(sw, "KVMP"));
        CHECK(sst.rice_tiles > 0u && sst.entropy_used);
        std::vector<uint8_t> sback;
        KvCodecBlockStats srs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      sw.data(), sw.size(), sback, &srs) == KvCodecStatus::Ok);
        CHECK(stats_match_restore(sst, srs));
        CHECK(sst.rice_tiles == srs.rice_tiles);
    }

    // Raw lane fallback (global raw lane) is lossless and exact.
    {
        KvCodecPolicyConfig rl = make_mp_policy(0.05);
        rl.kvmp.row_width = 0u;
        for (bool & b : rl.kvmp.allow_bits) b = false;
        rl.kvmp.allow_bits[6] = true;
        rl.kvmp.allow_raw_tiles = true;
        rl.kvmp.allow_raw_fallback = true;
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      rl, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(w, "KVMP"));
        CHECK(st.lossless && st.codec_fallback_used);
        CHECK(st.rel_frobenius_error == 0.0 && st.max_abs_error == 0.0);
        CHECK(st.blocks == 0u);
        CHECK(st.width_counts[6] == 0u);
        std::vector<uint8_t> back;
        KvCodecBlockStats rs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w.data(), w.size(), back, &rs) == KvCodecStatus::Ok);
        CHECK(back == raw);
        CHECK(stats_match_restore(st, rs));
        CHECK(rs.lossless && rs.codec_fallback_used);
    }

    // All-raw tile records without global fallback are lossless, not fallback.
    {
        KvCodecPolicyConfig rt = make_mp_policy(0.05);
        for (bool & b : rt.kvmp.allow_bits) b = false;
        rt.kvmp.allow_bits[6] = true;
        rt.kvmp.allow_raw_tiles = true;
        rt.kvmp.allow_raw_fallback = false;
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      rt, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(w, "KVMP"));
        CHECK(st.lossless && !st.codec_fallback_used);
        CHECK(st.raw_tiles == st.blocks);
        CHECK(st.width_counts[6] == st.blocks);
        std::vector<uint8_t> back;
        KvCodecBlockStats rs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w.data(), w.size(), back, &rs) == KvCodecStatus::Ok);
        CHECK(back == raw);
        CHECK(stats_match_restore(st, rs));
    }

    // Tight budget without fallback fails typed; explicit CKV2 fallback works.
    {
        KvCodecPolicyConfig tight = make_mp_policy(0.001);
        for (bool & b : tight.kvmp.allow_bits) b = false;
        tight.kvmp.allow_bits[0] = true; // W2 only
        tight.kvmp.allow_raw_tiles = false;
        tight.kvmp.allow_raw_fallback = false;
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        const KvCodecStatus rc = cyber_llama::horizon::compress_kv_block_policy(
                tight, raw.data(), raw.size(), kTokens, w, &st);
        CHECK(rc == KvCodecStatus::ErrorBoundNotMet);
        CHECK(w.empty() && st.status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(nodata_reason(rc));

        KvCodecPolicyConfig fbc = tight;
        fbc.fallback_to_ckv2 = true;
        std::vector<uint8_t> fw;
        KvCodecBlockStats fst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      fbc, raw.data(), raw.size(), kTokens, fw, &fst) ==
              KvCodecStatus::Ok);
        CHECK(fst.fallback_used);
        CHECK(fst.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(fst.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(starts_with(fw, "CKV2"));
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      fw.data(), fw.size(), back) == KvCodecStatus::Ok);
        CHECK(back == raw);

        KvCodecPolicyConfig ratio = make_mp_policy(0.05);
        ratio.min_compression_ratio = 1.0e6;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      ratio, raw.data(), raw.size(), kTokens, w, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(w.empty() && st.status == KvCodecStatus::RatioNotImproved);
        KvCodecPolicyConfig rfbc = ratio;
        rfbc.fallback_to_ckv2 = true;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      rfbc, raw.data(), raw.size(), kTokens, fw, &fst) ==
              KvCodecStatus::Ok);
        CHECK(fst.fallback_used && fst.fallback_status ==
              KvCodecStatus::RatioNotImproved);
        CHECK(starts_with(fw, "CKV2"));
    }

    // Explicit CKV2 preference over raw fallback when budget is impossible.
    {
        KvCodecPolicyConfig rf = make_mp_policy(0.001);
        for (bool & b : rf.kvmp.allow_bits) b = false;
        rf.kvmp.allow_bits[0] = true;
        rf.kvmp.allow_raw_tiles = false;
        rf.kvmp.allow_raw_fallback = true;
        rf.fallback_to_ckv2 = true;
        std::vector<uint8_t> fw;
        KvCodecBlockStats fst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      rf, raw.data(), raw.size(), kTokens, fw, &fst) ==
              KvCodecStatus::Ok);
        CHECK(fst.fallback_used && fst.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(fst.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(starts_with(fw, "CKV2"));
    }

    // Malformed / non-finite inputs reject typed.
    {
        std::vector<uint8_t> bad = raw;
        store_le_f32(bad.data() + 12u,
                     std::numeric_limits<float>::quiet_NaN());
        std::vector<uint8_t> w;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      policy, bad.data(), bad.size(), kTokens, w, &st) ==
              KvCodecStatus::NonFiniteInput);
        CHECK(w.empty() && st.status == KvCodecStatus::NonFiniteInput);
        std::vector<uint8_t> weird(13u, 0x55u);
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      policy, weird.data(), weird.size(), kTokens, w, &st) ==
              KvCodecStatus::UnsupportedConfig);
        CHECK(w.empty());
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      policy, raw.data(), raw.size(), 0u, w, &st) ==
              KvCodecStatus::InsufficientSamples);
        CHECK(w.empty());
    }
}

void test_ring_spill_restore_new_arms() {
    std::printf("[SECTION] ring_spill_restore_new_arms\n");
    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    std::vector<std::vector<uint8_t>> raw(4u);
    for (uint32_t t = 0; t < 4u; ++t) {
        raw[t] = floats_to_le_bytes(make_kv(kTokens, kDim, 10u + t));
    }

    // KVRE ring spill/restore + determinism + stats.
    {
        const KvCodecPolicyConfig policy = make_rot_policy(8u, 0.05);
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 48u) == 0);
        CHECK(ring.configure_codec_policy(policy) == 0);
        for (uint32_t t = 0; t < 4u; ++t) {
            CHECK(ring.push_turn_kv(t, kTokens, false, raw[t]) ==
                  KvCodecStatus::Ok);
        }
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 1u);
        for (uint32_t id : spilled) {
            const TurnEntry * e = ring.find_turn(id);
            CHECK(e && e->is_cold);
            if (!e) continue;
            CHECK(e->cold_codec == KvCodecPolicy::KvRotEntropy);
            CHECK(starts_with(e->cold_ckv2, "KVRE"));
            CHECK(e->cold_tokens == kTokens && e->cold_dim == kDim);
            CHECK(e->cold_blocks == kTokens * ((kDim + 31u) / 32u));
            CHECK(e->cold_block_size == 32u);
            CHECK(e->cold_bits == 8u && e->cold_bits_min == 8u);
            CHECK(e->cold_rotated);
            CHECK(!e->cold_lossless);
            CHECK(e->cold_residual_bound_satisfied);
            CHECK(e->cold_error_budget == 0.05);
            CHECK(std::isfinite(e->cold_rel_frobenius_error));
            CHECK(e->cold_rel_frobenius_error <= 0.05 + 1e-12);
            CHECK(std::isfinite(e->cold_max_abs_error));
            CHECK(e->cold_raw_bytes == raw[id].size());
            CHECK(e->cold_meta_bytes > 0u && e->cold_payload_bytes > 0u);
            CHECK(e->cold_entropy_used == (e->cold_entropy_rows > 0u));
            CHECK(e->cold_outlier_used == (e->cold_outlier_blocks > 0u));
            CHECK(e->cold_rle_rows + e->cold_huffman_rows <=
                  e->cold_entropy_rows);
            CHECK(!e->cold_codec_fallback_used);
        }
        for (uint32_t t = 0; t < 4u; ++t) {
            std::vector<uint8_t> restored;
            CHECK(ring.restore_turn_status(t, restored) == KvCodecStatus::Ok);
            CHECK(restored.size() == raw[t].size());
            if (t >= 2u) {
                CHECK(restored == raw[t]);
            } else {
                const TurnEntry * e = ring.find_turn(t);
                CHECK(e != nullptr);
                const double err = rel_frob_err(raw[t], restored);
                CHECK(std::isfinite(err) && err <= 0.05 + 1e-9);
                if (e) {
                    CHECK(std::fabs(err - e->cold_rel_frobenius_error) <= 1e-9);
                }
            }
        }
        const MultiTurnKvStats st = ring.stats();
        CHECK(st.codec_policy == KvCodecPolicy::KvRotEntropy);
        CHECK(st.last_codec_status == KvCodecStatus::Ok);
        CHECK(st.kvrot_turns == 2u);
        CHECK(st.kvrot_lossless_turns == 0u);
        CHECK(st.kvrot_fallback_turns == 0u);
        CHECK(st.kvmp_turns == 0u && st.composed_turns == 0u);
        CHECK(st.cold_turns == 2u);
        CHECK(st.cold_bytes > 0u);
        CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
        CHECK(st.cold_ratio > 0.0);
        CHECK(st.max_rel_frobenius_error <= 0.05 + 1e-12);
        CHECK(st.max_abs_error >= 0.0);

        // Determinism across independent rings.
        MultiTurnKvRing ring2;
        CHECK(ring2.init(16u, 48u) == 0);
        CHECK(ring2.configure_codec_policy(policy) == 0);
        for (uint32_t t = 0; t < 4u; ++t) {
            CHECK(ring2.push_turn_kv(t, kTokens, false, raw[t]) ==
                  KvCodecStatus::Ok);
        }
        std::vector<uint32_t> spilled2;
        CHECK(ring2.spill_cold_with_status(spilled2) == KvCodecStatus::Ok);
        CHECK(spilled2 == spilled);
        for (uint32_t id : spilled) {
            const TurnEntry * e1 = ring.find_turn(id);
            const TurnEntry * e2 = ring2.find_turn(id);
            CHECK(e1 && e2);
            if (e1 && e2) {
                CHECK(e1->cold_ckv2 == e2->cold_ckv2);
                CHECK(e1->cold_blocks == e2->cold_blocks);
                CHECK(e1->cold_bits == e2->cold_bits);
                CHECK(e1->cold_bits_min == e2->cold_bits_min);
                CHECK(e1->cold_rel_frobenius_error ==
                      e2->cold_rel_frobenius_error);
                CHECK(e1->cold_entropy_used == e2->cold_entropy_used);
                CHECK(e1->cold_outlier_used == e2->cold_outlier_used);
                CHECK(e1->cold_meta_bytes == e2->cold_meta_bytes);
            }
            std::vector<uint8_t> r1, r2;
            CHECK(ring.restore_turn(id, r1) == 0);
            CHECK(ring2.restore_turn(id, r2) == 0);
            CHECK(r1 == r2);
        }
        const MultiTurnKvStats st2 = ring2.stats();
        CHECK(st2.cold_bytes == st.cold_bytes);
        CHECK(st2.cold_ratio == st.cold_ratio);
        CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);
        CHECK(st2.kvrot_turns == st.kvrot_turns);
    }

    // KVMP ring spill/restore + determinism + stats.
    {
        const KvCodecPolicyConfig policy = make_mp_policy(0.05);
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 48u) == 0);
        CHECK(ring.configure_codec_policy(policy) == 0);
        for (uint32_t t = 0; t < 4u; ++t) {
            CHECK(ring.push_turn_kv(t, kTokens, false, raw[t]) ==
                  KvCodecStatus::Ok);
        }
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 1u);
        for (uint32_t id : spilled) {
            const TurnEntry * e = ring.find_turn(id);
            CHECK(e && e->is_cold);
            if (!e) continue;
            CHECK(e->cold_codec == KvCodecPolicy::KvMixedPrecision);
            CHECK(starts_with(e->cold_ckv2, "KVMP"));
            CHECK(e->cold_tokens == kTokens && e->cold_dim == kDim);
            CHECK(e->cold_blocks == kTokens);
            CHECK(e->cold_block_size == 64u);
            CHECK(e->cold_rotated);
            CHECK(!e->cold_lossless);
            CHECK(e->cold_residual_bound_satisfied);
            CHECK(e->cold_error_budget == 0.05);
            CHECK(std::isfinite(e->cold_rel_frobenius_error));
            CHECK(e->cold_rel_frobenius_error <= 0.05 + 1e-12);
            CHECK(std::isfinite(e->cold_max_abs_error));
            CHECK(e->cold_raw_bytes == raw[id].size());
            CHECK(e->cold_meta_bytes > 0u && e->cold_payload_bytes > 0u);
            CHECK(e->cold_entropy_used == (e->cold_rice_tiles > 0u));
            CHECK(e->cold_raw_tiles <= e->cold_blocks);
            uint32_t sum = 0u;
            for (uint32_t i = 0;
                 i < cyber_llama::kvmp::kKvMpWidthLevels; ++i) {
                sum += e->cold_width_counts[i];
            }
            CHECK(sum == e->cold_blocks);
            CHECK(!e->cold_codec_fallback_used);
        }
        for (uint32_t t = 0; t < 4u; ++t) {
            std::vector<uint8_t> restored;
            CHECK(ring.restore_turn_status(t, restored) == KvCodecStatus::Ok);
            CHECK(restored.size() == raw[t].size());
            if (t >= 2u) {
                CHECK(restored == raw[t]);
            } else {
                const TurnEntry * e = ring.find_turn(t);
                CHECK(e != nullptr);
                const double err = rel_frob_err(raw[t], restored);
                CHECK(std::isfinite(err) && err <= 0.05 + 1e-9);
                if (e) {
                    CHECK(std::fabs(err - e->cold_rel_frobenius_error) <= 1e-9);
                }
            }
        }
        const MultiTurnKvStats st = ring.stats();
        CHECK(st.codec_policy == KvCodecPolicy::KvMixedPrecision);
        CHECK(st.last_codec_status == KvCodecStatus::Ok);
        CHECK(st.kvmp_turns == 2u);
        CHECK(st.kvmp_lossless_turns == 0u);
        CHECK(st.kvmp_fallback_turns == 0u);
        CHECK(st.kvrot_turns == 0u && st.composed_turns == 0u);
        CHECK(st.cold_turns == 2u);
        CHECK(st.cold_bytes > 0u);
        CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
        CHECK(st.cold_ratio > 0.0);
        CHECK(st.max_rel_frobenius_error <= 0.05 + 1e-12);

        MultiTurnKvRing ring2;
        CHECK(ring2.init(16u, 48u) == 0);
        CHECK(ring2.configure_codec_policy(policy) == 0);
        for (uint32_t t = 0; t < 4u; ++t) {
            CHECK(ring2.push_turn_kv(t, kTokens, false, raw[t]) ==
                  KvCodecStatus::Ok);
        }
        std::vector<uint32_t> spilled2;
        CHECK(ring2.spill_cold_with_status(spilled2) == KvCodecStatus::Ok);
        CHECK(spilled2 == spilled);
        for (uint32_t id : spilled) {
            const TurnEntry * e1 = ring.find_turn(id);
            const TurnEntry * e2 = ring2.find_turn(id);
            CHECK(e1 && e2);
            if (e1 && e2) {
                CHECK(e1->cold_ckv2 == e2->cold_ckv2);
                CHECK(e1->cold_blocks == e2->cold_blocks);
                CHECK(e1->cold_bits == e2->cold_bits);
                CHECK(e1->cold_bits_min == e2->cold_bits_min);
                CHECK(e1->cold_rice_tiles == e2->cold_rice_tiles);
                CHECK(e1->cold_raw_tiles == e2->cold_raw_tiles);
                CHECK(e1->cold_meta_bytes == e2->cold_meta_bytes);
                CHECK(e1->cold_payload_bytes == e2->cold_payload_bytes);
                for (uint32_t i = 0;
                     i < cyber_llama::kvmp::kKvMpWidthLevels; ++i) {
                    CHECK(e1->cold_width_counts[i] ==
                          e2->cold_width_counts[i]);
                }
            }
            std::vector<uint8_t> r1, r2;
            CHECK(ring.restore_turn(id, r1) == 0);
            CHECK(ring2.restore_turn(id, r2) == 0);
            CHECK(r1 == r2);
        }
        const MultiTurnKvStats st2 = ring2.stats();
        CHECK(st2.cold_bytes == st.cold_bytes);
        CHECK(st2.cold_ratio == st.cold_ratio);
        CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);
        CHECK(st2.kvmp_turns == st.kvmp_turns);
    }

    // Lossless lanes preserve exact bytes and SHA identity through the ring.
    {
        KvCodecPolicyConfig rot_l = make_rot_policy(4u, 0.001);
        rot_l.kvrot.lossless_raw = true;
        MultiTurnKvRing rring;
        CHECK(rring.init(16u, 16u) == 0);
        CHECK(rring.configure_codec_policy(rot_l) == 0);
        CHECK(rring.push_turn_kv(0u, kTokens, false, raw[0]) ==
              KvCodecStatus::Ok);
        std::vector<uint32_t> sp;
        CHECK(rring.spill_cold_with_status(sp) == KvCodecStatus::Ok);
        CHECK(sp.size() == 1u && sp[0] == 0u);
        const TurnEntry * re = rring.find_turn(0u);
        CHECK(re && re->cold_lossless && re->cold_codec_fallback_used);
        if (re) {
            CHECK(re->raw_sha256 ==
                  cyber_llama::kv::sha256_hex(raw[0].data(), raw[0].size()));
        }
        std::vector<uint8_t> back;
        CHECK(rring.restore_turn_status(0u, back) == KvCodecStatus::Ok);
        CHECK(back == raw[0]);
        const MultiTurnKvStats rst = rring.stats();
        CHECK(rst.kvrot_turns == 1u && rst.kvrot_lossless_turns == 1u &&
              rst.kvrot_fallback_turns == 1u);
        CHECK(rst.max_rel_frobenius_error == 0.0);

        KvCodecPolicyConfig mp_l = make_mp_policy(0.05);
        for (bool & b : mp_l.kvmp.allow_bits) b = false;
        mp_l.kvmp.allow_bits[6] = true;
        mp_l.kvmp.allow_raw_tiles = true;
        mp_l.kvmp.allow_raw_fallback = true;
        MultiTurnKvRing mring;
        CHECK(mring.init(16u, 16u) == 0);
        CHECK(mring.configure_codec_policy(mp_l) == 0);
        CHECK(mring.push_turn_kv(0u, kTokens, false, raw[1]) ==
              KvCodecStatus::Ok);
        sp.clear();
        CHECK(mring.spill_cold_with_status(sp) == KvCodecStatus::Ok);
        CHECK(sp.size() == 1u && sp[0] == 0u);
        const TurnEntry * me = mring.find_turn(0u);
        CHECK(me && me->cold_lossless && me->cold_codec_fallback_used);
        if (me) {
            CHECK(me->raw_sha256 ==
                  cyber_llama::kv::sha256_hex(raw[1].data(), raw[1].size()));
        }
        back.clear();
        CHECK(mring.restore_turn_status(0u, back) == KvCodecStatus::Ok);
        CHECK(back == raw[1]);
        const MultiTurnKvStats mst = mring.stats();
        CHECK(mst.kvmp_turns == 1u && mst.kvmp_lossless_turns == 1u &&
              mst.kvmp_fallback_turns == 1u);
        CHECK(mst.max_rel_frobenius_error == 0.0);

        // Tampered stored raw hash on a lossless turn fails closed typed.
        if (re) {
            TurnEntry * victim = rring.find_turn_mut(0u);
            CHECK(victim != nullptr);
            if (victim) {
                const std::string saved = victim->raw_sha256;
                victim->raw_sha256[0] =
                        (victim->raw_sha256[0] == '0') ? '1' : '0';
                std::vector<uint8_t> bad;
                CHECK(rring.restore_turn_status(0u, bad) ==
                      KvCodecStatus::TamperDetected);
                CHECK(bad.empty());
                victim->raw_sha256 = saved;
            }
        }
    }
}

void test_tamper_and_metadata_identity() {
    std::printf("[SECTION] tamper_and_metadata_identity\n");
    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_kv(kTokens, kDim, 21u));
    const KvCodecPolicyConfig rot_policy = make_rot_policy(8u, 0.05);
    const KvCodecPolicyConfig mp_policy = make_mp_policy(0.05);

    std::vector<uint8_t> rw, mw;
    KvCodecBlockStats rbst, mbst;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  rot_policy, raw.data(), raw.size(), kTokens, rw, &rbst) ==
          KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  mp_policy, raw.data(), raw.size(), kTokens, mw, &mbst) ==
          KvCodecStatus::Ok);

    // Direct block restore tamper/truncation/append/bad magic.
    for (const std::vector<uint8_t> * wp : {&rw, &mw}) {
        const std::vector<uint8_t> & w = *wp;
        std::vector<uint8_t> out;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      nullptr, 0u, out) == KvCodecStatus::MissingPayload);
        CHECK(out.empty());
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w.data(), 3u, out) == KvCodecStatus::MalformedWire);
        CHECK(out.empty());
        {
            std::vector<uint8_t> t = w;
            t.resize(t.size() - 1u);
            CHECK(cyber_llama::horizon::restore_kv_block_policy(
                          t.data(), t.size(), out) != KvCodecStatus::Ok);
            CHECK(out.empty());
        }
        {
            std::vector<uint8_t> t = w;
            t.push_back(0u);
            CHECK(cyber_llama::horizon::restore_kv_block_policy(
                          t.data(), t.size(), out) != KvCodecStatus::Ok);
            CHECK(out.empty());
        }
        {
            std::vector<uint8_t> t = w;
            t[0] = 'X';
            const KvCodecStatus s = cyber_llama::horizon::restore_kv_block_policy(
                    t.data(), t.size(), out);
            CHECK(s == KvCodecStatus::MalformedWire);
            CHECK(out.empty());
            CHECK(nodata_reason(s));
        }
        const size_t offsets[] = {
            0u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u, 20u, 23u, 24u,
            28u, 32u, 40u, 48u, 56u, 63u, w.size() / 2u,
            w.size() > 72u ? w.size() - 40u : w.size() - 1u,
            w.size() - 1u
        };
        for (size_t off : offsets) {
            if (off >= w.size()) continue;
            std::vector<uint8_t> t = w;
            t[off] ^= 0x01u;
            out.assign(4u, 0xABu);
            const KvCodecStatus s = cyber_llama::horizon::restore_kv_block_policy(
                    t.data(), t.size(), out);
            CHECK(s != KvCodecStatus::Ok);
            CHECK(out.empty());
            CHECK(nodata_reason(s));
        }
    }

    // Ring metadata identity/tamper for KVRE.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(rot_policy) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) ==
              KvCodecStatus::Ok);
        std::vector<uint32_t> sp;
        CHECK(ring.spill_cold_with_status(sp) == KvCodecStatus::Ok);
        TurnEntry * v = ring.find_turn_mut(0u);
        CHECK(v != nullptr);
        if (v) {
            const std::vector<uint8_t> saved_wire = v->cold_ckv2;
            std::vector<uint8_t> bad;
            auto expect_meta = [&](const char * msg) {
                CHECK_MSG(ring.restore_turn_status(0u, bad) ==
                                  KvCodecStatus::MetadataMismatch,
                          msg);
                CHECK(bad.empty());
            };

            v->cold_bits ^= 0x01u;
            expect_meta("rot cold_bits");
            v->cold_bits ^= 0x01u;

            v->cold_bits_min ^= 0x01u;
            expect_meta("rot cold_bits_min");
            v->cold_bits_min ^= 0x01u;

            v->cold_blocks += 1u;
            expect_meta("rot cold_blocks");
            v->cold_blocks -= 1u;

            v->cold_block_size = 64u;
            expect_meta("rot cold_block_size");
            v->cold_block_size = 32u;

            v->cold_tokens += 1u;
            expect_meta("rot cold_tokens");
            v->cold_tokens -= 1u;

            v->cold_dim += 1u;
            expect_meta("rot cold_dim");
            v->cold_dim -= 1u;

            v->cold_rotated = !v->cold_rotated;
            expect_meta("rot cold_rotated");
            v->cold_rotated = !v->cold_rotated;

            v->cold_entropy_used = !v->cold_entropy_used;
            expect_meta("rot cold_entropy_used");
            v->cold_entropy_used = !v->cold_entropy_used;

            v->cold_outlier_used = !v->cold_outlier_used;
            expect_meta("rot cold_outlier_used");
            v->cold_outlier_used = !v->cold_outlier_used;

            v->cold_outlier_blocks += 1u;
            expect_meta("rot cold_outlier_blocks");
            v->cold_outlier_blocks -= 1u;

            v->cold_entropy_rows += 1u;
            expect_meta("rot cold_entropy_rows");
            v->cold_entropy_rows -= 1u;

            v->cold_rle_rows += 1u;
            expect_meta("rot cold_rle_rows");
            v->cold_rle_rows -= 1u;

            v->cold_huffman_rows += 1u;
            expect_meta("rot cold_huffman_rows");
            v->cold_huffman_rows -= 1u;

            v->cold_raw_rows += 1u;
            expect_meta("rot cold_raw_rows");
            v->cold_raw_rows -= 1u;

            v->cold_meta_bytes += 1u;
            expect_meta("rot cold_meta_bytes");
            v->cold_meta_bytes -= 1u;

            v->cold_payload_bytes += 1u;
            expect_meta("rot cold_payload_bytes");
            v->cold_payload_bytes -= 1u;

            v->cold_codec_fallback_used = !v->cold_codec_fallback_used;
            expect_meta("rot cold_codec_fallback_used");
            v->cold_codec_fallback_used = !v->cold_codec_fallback_used;

            v->cold_lossless = !v->cold_lossless;
            expect_meta("rot cold_lossless");
            v->cold_lossless = !v->cold_lossless;

            const KvCodecPolicy saved_codec = v->cold_codec;
            v->cold_codec = KvCodecPolicy::KvMixedPrecision;
            expect_meta("rot cold_codec");
            v->cold_codec = saved_codec;

            const double saved_err = v->cold_rel_frobenius_error;
            v->cold_rel_frobenius_error = v->cold_error_budget + 1.0;
            expect_meta("rot cold_rel_error");
            v->cold_rel_frobenius_error = saved_err;

            const double saved_budget = v->cold_error_budget;
            v->cold_error_budget = 0.0;
            expect_meta("rot cold_error_budget");
            v->cold_error_budget = saved_budget;

            v->cold_residual_bound_satisfied = false;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::ResidualBoundViolated);
            CHECK(bad.empty());
            v->cold_residual_bound_satisfied = true;

            const size_t saved_raw_bytes = v->cold_raw_bytes;
            v->cold_raw_bytes += 4u;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::MalformedWire);
            CHECK(bad.empty());
            v->cold_raw_bytes = saved_raw_bytes;

            // Cold wire tamper fails typed and cleared.
            v->cold_ckv2[0] ^= 0x01u;
            bad.clear();
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
            v->cold_ckv2 = saved_wire;
            v->cold_ckv2[v->cold_ckv2.size() - 1u] ^= 0x02u;
            bad.clear();
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
            v->cold_ckv2 = saved_wire;
            v->cold_ckv2[v->cold_ckv2.size() / 2u] ^= 0x04u;
            bad.clear();
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
            v->cold_ckv2 = saved_wire;

            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(rel_frob_err(raw, good) <= 0.05 + 1e-9);
        }
    }

    // Ring metadata identity/tamper for KVMP.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(mp_policy) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) ==
              KvCodecStatus::Ok);
        std::vector<uint32_t> sp;
        CHECK(ring.spill_cold_with_status(sp) == KvCodecStatus::Ok);
        TurnEntry * v = ring.find_turn_mut(0u);
        CHECK(v != nullptr);
        if (v) {
            const std::vector<uint8_t> saved_wire = v->cold_ckv2;
            std::vector<uint8_t> bad;
            auto expect_meta = [&](const char * msg) {
                CHECK_MSG(ring.restore_turn_status(0u, bad) ==
                                  KvCodecStatus::MetadataMismatch,
                          msg);
                CHECK(bad.empty());
            };

            v->cold_bits ^= 0x01u;
            expect_meta("mp cold_bits");
            v->cold_bits ^= 0x01u;

            v->cold_bits_min ^= 0x01u;
            expect_meta("mp cold_bits_min");
            v->cold_bits_min ^= 0x01u;

            v->cold_blocks += 1u;
            expect_meta("mp cold_blocks");
            v->cold_blocks -= 1u;

            v->cold_block_size = 32u;
            expect_meta("mp cold_block_size");
            v->cold_block_size = 64u;

            v->cold_tokens += 1u;
            expect_meta("mp cold_tokens");
            v->cold_tokens -= 1u;

            v->cold_dim += 1u;
            expect_meta("mp cold_dim");
            v->cold_dim -= 1u;

            v->cold_rotated = !v->cold_rotated;
            expect_meta("mp cold_rotated");
            v->cold_rotated = !v->cold_rotated;

            v->cold_rice_tiles += 1u;
            expect_meta("mp cold_rice_tiles");
            v->cold_rice_tiles -= 1u;

            v->cold_raw_tiles += 1u;
            expect_meta("mp cold_raw_tiles");
            v->cold_raw_tiles -= 1u;

            v->cold_meta_bytes += 1u;
            expect_meta("mp cold_meta_bytes");
            v->cold_meta_bytes -= 1u;

            v->cold_payload_bytes += 1u;
            expect_meta("mp cold_payload_bytes");
            v->cold_payload_bytes -= 1u;

            v->cold_width_counts[0] += 1u;
            expect_meta("mp cold_width_counts");
            v->cold_width_counts[0] -= 1u;

            v->cold_codec_fallback_used = !v->cold_codec_fallback_used;
            expect_meta("mp cold_codec_fallback_used");
            v->cold_codec_fallback_used = !v->cold_codec_fallback_used;

            v->cold_lossless = !v->cold_lossless;
            expect_meta("mp cold_lossless");
            v->cold_lossless = !v->cold_lossless;

            const KvCodecPolicy saved_codec = v->cold_codec;
            v->cold_codec = KvCodecPolicy::KvRotEntropy;
            expect_meta("mp cold_codec");
            v->cold_codec = saved_codec;

            const double saved_err = v->cold_rel_frobenius_error;
            v->cold_rel_frobenius_error = v->cold_error_budget + 1.0;
            expect_meta("mp cold_rel_error");
            v->cold_rel_frobenius_error = saved_err;

            const double saved_budget = v->cold_error_budget;
            v->cold_error_budget = 0.0;
            expect_meta("mp cold_error_budget");
            v->cold_error_budget = saved_budget;

            v->cold_residual_bound_satisfied = false;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::ResidualBoundViolated);
            CHECK(bad.empty());
            v->cold_residual_bound_satisfied = true;

            const size_t saved_raw_bytes = v->cold_raw_bytes;
            v->cold_raw_bytes += 4u;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::MalformedWire);
            CHECK(bad.empty());
            v->cold_raw_bytes = saved_raw_bytes;

            v->cold_ckv2[0] ^= 0x01u;
            bad.clear();
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
            v->cold_ckv2 = saved_wire;
            v->cold_ckv2[v->cold_ckv2.size() - 1u] ^= 0x02u;
            bad.clear();
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
            v->cold_ckv2 = saved_wire;
            v->cold_ckv2[v->cold_ckv2.size() / 2u] ^= 0x04u;
            bad.clear();
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
            v->cold_ckv2 = saved_wire;

            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(rel_frob_err(raw, good) <= 0.05 + 1e-9);
        }
    }
}

} // namespace

int main() {
    std::printf("== horizon R284 rot/mixed KV policy arm tests ==\n");
    test_policy_names_and_validation();
    test_default_arms_preserved();
    test_rot_arm_roundtrip_stats_determinism();
    test_mixed_arm_roundtrip_stats_determinism();
    test_ring_spill_restore_new_arms();
    test_tamper_and_metadata_identity();
    std::printf("== SUMMARY: passed=%d failed=%d ==\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
