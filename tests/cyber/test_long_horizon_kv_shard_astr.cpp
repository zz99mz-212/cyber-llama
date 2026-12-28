// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv_shard_astr; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Integration tests: ASTR-KV (adaptive spectral-tensor residual) and SHARD-KV
// (spectral-Hadamard adaptive residual) policy arms wired through the horizon
// KV codec seam and MultiTurnKvRing alongside the default CKV2/MPS/KVEC/KVQL
// arms. Standalone C++17, zero external test framework dependencies.

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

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

std::vector<float> make_low_rank_kv_block(uint32_t tokens, uint32_t dim, uint32_t tag) {
    const double weights[4] = { 1.0, 0.5, 0.25, 0.125 };
    const double phase_t = 0.31 + 0.07 * static_cast<double>(tag % 7u);
    const double phase_d = 0.17 + 0.05 * static_cast<double>(tag % 5u);
    std::vector<float> block(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t r = 0; r < 4u; ++r) {
                v += weights[r]
                     * std::cos(static_cast<double>(t + 1u)
                                * static_cast<double>(r + 1u) * phase_t)
                     * std::sin(static_cast<double>(d + 1u)
                                * static_cast<double>(r + 1u) * phase_d + 0.2 * r);
            }
            block[static_cast<size_t>(t) * dim + d] = static_cast<float>(v);
        }
    }
    return block;
}

double rel_frob_error_bytes(const std::vector<uint8_t> & a,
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

std::vector<uint8_t> make_structured_kv_blob(uint32_t turn_id, size_t n_blocks) {
    constexpr size_t kBlockBytes = 34;
    std::vector<uint8_t> buf(n_blocks * kBlockBytes, 0u);
    uint64_t h = 0x51A7C0DEULL ^ (static_cast<uint64_t>(turn_id) * 0x9E3779B97F4A7C15ULL);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t * p = buf.data() + b * kBlockBytes;
        const uint16_t scale = static_cast<uint16_t>(
                0x3800u + ((turn_id + static_cast<uint32_t>(b)) % 8u) * 0x0010u);
        p[0] = static_cast<uint8_t>(scale & 0xFFu);
        p[1] = static_cast<uint8_t>((scale >> 8) & 0xFFu);
        const int base = static_cast<int>((turn_id * 5u + b * 3u) % 21u) - 10;
        for (size_t i = 0; i < 32u; ++i) {
            if (((b + i) % 6u) == 0u) {
                p[2u + i] = 0u;
            } else {
                h ^= h << 13;
                h ^= h >> 7;
                h ^= h << 17;
                const int jitter = static_cast<int>(h % 3u) - 1;
                p[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(base + jitter));
            }
        }
    }
    return buf;
}

KvCodecPolicyConfig make_astr_policy(double budget, bool lossless_fallback = true) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::AstrSpectralTensor;
    cfg.astr.max_rank = 2u;
    cfg.astr.min_rank = 0u;
    cfg.astr.enforce_error_budget = true;
    cfg.astr.max_rel_error = budget;
    cfg.astr.target_ratio = 0.0;
    cfg.astr.lossless_fallback = lossless_fallback;
    cfg.astr.force_lossless = false;
    cfg.astr.lossless_on_outlier_or_high_entropy = true;
    cfg.astr.block_sizes = { 16u, 32u };
    cfg.astr.bit_ladder = { 0u, 4u };
    cfg.astr.svd_oversample = 4u;
    cfg.astr.svd_power_iters = 2u;
    cfg.max_relative_error = budget;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1u;
    cfg.min_dim = 1u;
    return cfg;
}

KvCodecPolicyConfig make_shard_policy(double budget, bool allow_fallback = false) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::ShardKv;
    cfg.shardkv.max_rank = 3u;
    cfg.shardkv.rank_energy_tail = 0.05;
    cfg.shardkv.group_size = 32u;
    cfg.shardkv.target_residual_bits = 4.0;
    cfg.shardkv.min_group_bits = 1u;
    cfg.shardkv.max_group_bits = 8u;
    cfg.shardkv.rotate = true;
    cfg.shardkv.residual_fwht = false;
    cfg.shardkv.channel_norm = false;
    cfg.shardkv.use_qjl = false;
    cfg.shardkv.qjl_projections = 0u;
    cfg.shardkv.force_lossless = false;
    cfg.shardkv.allow_lossless_fallback = allow_fallback;
    cfg.shardkv.max_rel_error = budget;
    cfg.shardkv.seed = 0x53484152444B5631ULL;
    cfg.max_relative_error = budget;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1u;
    cfg.min_dim = 1u;
    return cfg;
}

bool starts_with(const std::vector<uint8_t> & wire, const char magic[4]) {
    return wire.size() >= 4u && std::memcmp(wire.data(), magic, 4u) == 0;
}

bool nodata_reason(KvCodecStatus st) {
    return std::strncmp(cyber_llama::horizon::kv_codec_status_reason(st),
                        "NODATA:", 7u) == 0;
}

void test_policy_names_and_validation() {
    std::printf("[SECTION] policy_names_and_validation\n");

    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::AstrSpectralTensor),
                      "astr-spectral-tensor") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::ShardKv),
                      "shard-kv") == 0);
    // Existing arm names remain stable.
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::Ckv2Lossless),
                      "ckv2-lossless") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::MpsLowRank),
                      "mps-lowrank") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::KvErrorCompensated),
                      "kvec-error-compensated") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::KvQuantLadder),
                      "kvql-quant-ladder") == 0);

    const KvCodecPolicyConfig astr = make_astr_policy(0.25);
    const KvCodecPolicyConfig shard = make_shard_policy(0.25);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(astr) == KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(shard) == KvCodecStatus::Ok);

    // ASTR config validation.
    {
        KvCodecPolicyConfig bad = astr;
        bad.astr.max_rank = 65u; // > kAstrMaxRank
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = astr;
        bad.astr.bit_ladder = { 1u }; // invalid bit width
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = astr;
        bad.astr.block_sizes = { 24u }; // not power-of-two allowed block
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = astr;
        bad.astr.max_rel_error = 1.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = astr;
        bad.max_relative_error = -0.1;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = astr;
        bad.max_relative_error = std::numeric_limits<double>::quiet_NaN();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        // Optional salience must be finite and strictly positive.
        bad = astr;
        bad.salience = { 1.0f, 0.0f };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad.salience = { 1.0f, -2.0f };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad.salience = { 1.0f, std::numeric_limits<float>::quiet_NaN() };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad.salience = { 1.0f, 2.0f };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::Ok);
    }

    // SHARD config validation (rank/block/qjl/error budget).
    {
        KvCodecPolicyConfig bad = shard;
        bad.shardkv.max_rank = 65u; // > kMaxRankHard
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = shard;
        bad.shardkv.group_size = 0u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = shard;
        bad.shardkv.use_qjl = true;
        bad.shardkv.qjl_projections = 0u; // qjl requires m > 0
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = shard;
        bad.shardkv.qjl_projections = 257u; // > kMaxQjlProjections
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = shard;
        bad.shardkv.min_group_bits = 6u;
        bad.shardkv.max_group_bits = 4u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = shard;
        bad.shardkv.max_rel_error = 2.0;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = shard;
        bad.max_relative_error = 1.25;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = shard;
        bad.salience = { 1.0f, 0.0f };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad.salience = { 1.0f, 2.0f };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::Ok);
    }

    // Unsupported enum rejected.
    {
        KvCodecPolicyConfig bad = astr;
        bad.codec = static_cast<KvCodecPolicy>(99);
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Ring rejects bad config and preserves the prior policy.
    {
        MultiTurnKvRing ring;
        CHECK(ring.configure_codec_policy(astr) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::InvalidArgument);
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(astr) == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::AstrSpectralTensor);
        KvCodecPolicyConfig bad = shard;
        bad.shardkv.group_size = 0u;
        CHECK(ring.configure_codec_policy(bad) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::UnsupportedConfig);
        CHECK(std::strcmp(ring.last_codec_reason(),
                          "NODATA:unsupported-config") == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::AstrSpectralTensor);
        CHECK(ring.configure_codec_policy(shard) == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::ShardKv);
        KvCodecPolicyConfig bad2 = astr;
        bad2.salience = { -1.0f };
        CHECK(ring.configure_codec_policy(bad2) < 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::ShardKv);
    }
}

void test_default_arms_preserved() {
    std::printf("[SECTION] default_arms_preserved\n");

    KvCodecPolicyConfig def;
    CHECK(def.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(def.fallback_to_ckv2 == false);
    CHECK(def.salience.empty());
    CHECK(def.astr.max_rank == 16u);
    CHECK(def.shardkv.group_size == 32u);

    const std::vector<uint8_t> blob = make_structured_kv_blob(3u, 8u);
    std::vector<uint8_t> ref_wire;
    CHECK(cyber_llama::kv::ckv2_compress_bytes(
                  blob.data(), blob.size(), ref_wire) == 0);
    std::vector<uint8_t> wire;
    KvCodecBlockStats enc;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  def, blob.data(), blob.size(), 8u, wire, &enc) == KvCodecStatus::Ok);
    CHECK(wire == ref_wire);
    CHECK(starts_with(wire, "CKV2"));
    CHECK(enc.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(enc.lossless);

    // Ring default CKV2 still byte-identical through spill/restore.
    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 16u) == 0);
    CHECK(ring.push_turn_kv(0u, 8u, false, blob) == KvCodecStatus::Ok);
    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 1u && spilled[0] == 0u);
    const TurnEntry * e = ring.find_turn(0u);
    CHECK(e && e->is_cold);
    if (e) {
        CHECK(e->cold_codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(e->cold_ckv2 == ref_wire);
        CHECK(e->cold_lossless);
        CHECK(e->cold_block_size == 0u);
        CHECK(e->cold_qjl_projections == 0u);
        CHECK(!e->cold_codec_fallback_used);
    }
    std::vector<uint8_t> restored;
    CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
    CHECK(restored == blob);
    const MultiTurnKvStats st = ring.stats();
    CHECK(st.astr_turns == 0u);
    CHECK(st.shard_turns == 0u);
    CHECK(st.kvec_turns == 0u);
    CHECK(st.kvquant_turns == 0u);
    CHECK(st.mps_turns == 0u);

    // Existing codec wire magics remain reachable (sanity that new arms did
    // not hijack the pre-existing policy branches).
    {
        const std::vector<uint8_t> raw = floats_to_le_bytes(
                make_low_rank_kv_block(16u, 64u, 0u));
        KvCodecPolicyConfig kvql;
        kvql.codec = KvCodecPolicy::KvQuantLadder;
        kvql.kvquant.block_size = 32u;
        kvql.kvquant.bits = 4u;
        kvql.kvquant.mode = cyber_llama::kvquant::KvQuantMode::Symmetric;
        kvql.kvquant.rotate = true;
        kvql.kvquant.lossless_raw = false;
        kvql.max_relative_error = 0.25;
        kvql.fallback_to_ckv2 = false;
        std::vector<uint8_t> qwire;
        KvCodecBlockStats qst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      kvql, raw.data(), raw.size(), 16u, qwire, &qst) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(qwire, "KVQL"));
        CHECK(qst.codec == KvCodecPolicy::KvQuantLadder);
    }
}

void test_astr_ring_roundtrip_determinism_stats() {
    std::printf("[SECTION] astr_ring_roundtrip_determinism_stats\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.10;

    std::vector<std::vector<uint8_t>> raw(4u);
    for (uint32_t t = 0; t < 4u; ++t) {
        raw[t] = floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, t));
    }

    const KvCodecPolicyConfig policy = make_astr_policy(kBudget);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) == KvCodecStatus::Ok);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::AstrSpectralTensor);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
    }

    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 2u);
    CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 1u);

    for (uint32_t id : spilled) {
        const TurnEntry * e = ring.find_turn(id);
        CHECK(e != nullptr);
        if (!e) continue;
        CHECK(e->is_cold);
        CHECK(e->cold_codec == KvCodecPolicy::AstrSpectralTensor);
        CHECK(!e->cold_lossless);
        CHECK(starts_with(e->cold_ckv2, "ASTR"));
        CHECK(e->cold_tokens == kTokens);
        CHECK(e->cold_dim == kDim);
        CHECK(e->cold_rank > 0u);
        CHECK(e->cold_block_size == 16u || e->cold_block_size == 32u);
        CHECK(e->cold_blocks > 0u);
        CHECK(e->cold_bits <= 4u);
        CHECK(e->cold_rotated);
        CHECK(e->cold_qjl_projections == 0u);
        CHECK(e->cold_residual_bound_satisfied);
        CHECK(e->cold_error_budget == kBudget);
        CHECK(std::isfinite(e->cold_rel_frobenius_error));
        CHECK(e->cold_rel_frobenius_error >= 0.0);
        CHECK(e->cold_rel_frobenius_error <= kBudget + 1e-12);
        CHECK(std::isfinite(e->cold_max_abs_error));
        CHECK(e->cold_max_abs_error >= 0.0);
        CHECK(e->cold_raw_bytes == raw[id].size());
        CHECK(static_cast<double>(raw[id].size()) /
              static_cast<double>(e->cold_ckv2.size()) >= policy.min_compression_ratio);
    }

    for (uint32_t t = 0; t < 4u; ++t) {
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(t, restored) == KvCodecStatus::Ok);
        CHECK(restored.size() == raw[t].size());
        if (t >= 2u) {
            CHECK(restored == raw[t]); // hot turns remain bit-exact
        } else {
            const double err = rel_frob_error_bytes(raw[t], restored);
            CHECK(std::isfinite(err));
            CHECK(err <= kBudget + 1e-9);
            const TurnEntry * e = ring.find_turn(t);
            CHECK(e != nullptr);
            if (e && std::isfinite(err)) {
                CHECK(std::fabs(err - e->cold_rel_frobenius_error) <= 1e-5);
            }
        }
    }

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.codec_policy == KvCodecPolicy::AstrSpectralTensor);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.astr_turns == 2u);
    CHECK(st.astr_lossless_turns == 0u);
    CHECK(st.shard_turns == 0u);
    CHECK(st.kvec_turns == 0u);
    CHECK(st.kvquant_turns == 0u);
    CHECK(st.mps_turns == 0u);
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
    CHECK(st.cold_ratio >= policy.min_compression_ratio);
    CHECK(st.max_rel_frobenius_error <= kBudget + 1e-12);
    CHECK(st.max_rel_frobenius_error > 0.0);
    CHECK(st.max_abs_error >= 0.0);
    CHECK(st.max_rank_used > 0u);

    // Determinism across independent rings.
    MultiTurnKvRing ring2;
    CHECK(ring2.init(16u, 48u) == 0);
    CHECK(ring2.configure_codec_policy(policy) == 0);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring2.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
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
            CHECK(e1->cold_rel_frobenius_error == e2->cold_rel_frobenius_error);
            CHECK(e1->cold_rank == e2->cold_rank);
            CHECK(e1->cold_bits == e2->cold_bits);
            CHECK(e1->cold_blocks == e2->cold_blocks);
            CHECK(e1->cold_block_size == e2->cold_block_size);
        }
        std::vector<uint8_t> r1, r2;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring2.restore_turn(id, r2) == 0);
        CHECK(r1 == r2);
    }
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(st2.cold_bytes == st.cold_bytes);
    CHECK(st2.cold_ratio == st.cold_ratio);
    CHECK(st2.astr_turns == st.astr_turns);
    CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);
    CHECK(st2.max_abs_error == st.max_abs_error);

    // Optional salience weights: shape-checked and honored through ring.
    {
        KvCodecPolicyConfig sal = make_astr_policy(0.25);
        sal.salience.assign(kTokens, 1.0f);
        for (uint32_t t = 0; t < 8u; ++t) sal.salience[t] = 1000.0f;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(sal) ==
              KvCodecStatus::Ok);
        MultiTurnKvRing sring;
        CHECK(sring.init(16u, 16u) == 0);
        CHECK(sring.configure_codec_policy(sal) == 0);
        CHECK(sring.push_turn_kv(0u, kTokens, false, raw[0]) == KvCodecStatus::Ok);
        std::vector<uint32_t> sspilled;
        CHECK(sring.spill_cold_with_status(sspilled) == KvCodecStatus::Ok);
        CHECK(sspilled.size() == 1u && sspilled[0] == 0u);
        const TurnEntry * se = sring.find_turn(0u);
        CHECK(se && se->is_cold && !se->cold_lossless);
        if (se) {
            CHECK(se->cold_codec == KvCodecPolicy::AstrSpectralTensor);
            CHECK(starts_with(se->cold_ckv2, "ASTR"));
        }
        std::vector<uint8_t> srest;
        CHECK(sring.restore_turn_status(0u, srest) == KvCodecStatus::Ok);
        CHECK(rel_frob_error_bytes(raw[0], srest) <= 0.25 + 1e-9);

        // Salience length mismatch is typed InvalidArgument at block encode.
        KvCodecPolicyConfig short_sal = sal;
        short_sal.salience.resize(kTokens - 1u, 1.0f);
        std::vector<uint8_t> wire;
        KvCodecBlockStats bst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      short_sal, raw[0].data(), raw[0].size(), kTokens,
                      wire, &bst) == KvCodecStatus::InvalidArgument);
        CHECK(wire.empty());
        CHECK(bst.status == KvCodecStatus::InvalidArgument);
    }

    // Forced lossless raw arm: exact hash identity through spill/restore.
    {
        KvCodecPolicyConfig lossless = make_astr_policy(kBudget);
        lossless.astr.force_lossless = true;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(lossless) ==
              KvCodecStatus::Ok);
        MultiTurnKvRing lring;
        CHECK(lring.init(16u, 16u) == 0);
        CHECK(lring.configure_codec_policy(lossless) == 0);
        for (uint32_t t = 0; t < 2u; ++t) {
            CHECK(lring.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
        }
        std::vector<uint32_t> lspilled;
        CHECK(lring.spill_cold_with_status(lspilled) == KvCodecStatus::Ok);
        CHECK(lspilled.size() == 2u);
        for (uint32_t id : lspilled) {
            const TurnEntry * e = lring.find_turn(id);
            CHECK(e != nullptr);
            if (!e) continue;
            CHECK(e->cold_codec == KvCodecPolicy::AstrSpectralTensor);
            CHECK(e->cold_lossless);
            CHECK(e->cold_rank == 0u);
            CHECK(e->cold_bits == 0u);
            CHECK(e->cold_block_size == 0u);
            CHECK(e->cold_codec_fallback_used);
            CHECK(starts_with(e->cold_ckv2, "ASTR"));
            std::vector<uint8_t> restored;
            CHECK(lring.restore_turn_status(id, restored) == KvCodecStatus::Ok);
            CHECK(restored == raw[id]);
            CHECK(e->raw_sha256 ==
                  cyber_llama::kv::sha256_hex(raw[id].data(), raw[id].size()));
        }
        const MultiTurnKvStats lst = lring.stats();
        CHECK(lst.astr_turns == 2u);
        CHECK(lst.astr_lossless_turns == 2u);
        CHECK(lst.max_rel_frobenius_error == 0.0);
        CHECK(lst.max_abs_error == 0.0);
    }

    // Codec-internal lossless fallback when no lossy candidate meets budget.
    {
        KvCodecPolicyConfig fb = make_astr_policy(0.0, true);
        fb.astr.max_rel_error = 0.0;
        fb.max_relative_error = 0.0;
        fb.astr.bit_ladder = { 0u };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(fb) ==
              KvCodecStatus::Ok);
        MultiTurnKvRing fring;
        CHECK(fring.init(16u, 16u) == 0);
        CHECK(fring.configure_codec_policy(fb) == 0);
        CHECK(fring.push_turn_kv(0u, kTokens, false, raw[0]) == KvCodecStatus::Ok);
        std::vector<uint32_t> fspilled;
        CHECK(fring.spill_cold_with_status(fspilled) == KvCodecStatus::Ok);
        CHECK(fspilled.size() == 1u && fspilled[0] == 0u);
        const TurnEntry * fe = fring.find_turn(0u);
        CHECK(fe && fe->is_cold);
        if (fe) {
            CHECK(fe->cold_codec == KvCodecPolicy::AstrSpectralTensor);
            CHECK(fe->cold_lossless);
            CHECK(fe->cold_codec_fallback_used);
        }
        std::vector<uint8_t> frest;
        CHECK(fring.restore_turn_status(0u, frest) == KvCodecStatus::Ok);
        CHECK(frest == raw[0]);
        CHECK(fring.stats().astr_lossless_turns == 1u);
    }
}

void test_astr_block_tamper_bounds_and_fallback() {
    std::printf("[SECTION] astr_block_tamper_bounds_and_fallback\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.10;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, 0u));
    const KvCodecPolicyConfig policy = make_astr_policy(kBudget);

    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w1, &b1) == KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w2, &b2) == KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(starts_with(w1, "ASTR"));
    CHECK(b1.codec == KvCodecPolicy::AstrSpectralTensor);
    CHECK(b1.requested_codec == KvCodecPolicy::AstrSpectralTensor);
    CHECK(b1.status == KvCodecStatus::Ok);
    CHECK(b1.tokens == kTokens);
    CHECK(b1.dim == kDim);
    CHECK(b1.rank_used > 0u);
    CHECK(b1.block_size_used == 16u || b1.block_size_used == 32u);
    CHECK(b1.blocks > 0u);
    CHECK(b1.bits_used <= 4u);
    CHECK(b1.rotated);
    CHECK(!b1.lossless);
    CHECK(b1.residual_bound_satisfied);
    CHECK(b1.rel_frobenius_error <= kBudget + 1e-12);
    CHECK(b1.max_rel_error == kBudget);
    CHECK(b1.max_abs_error >= 0.0);
    CHECK(b1.raw_bytes == raw.size());
    CHECK(b1.wire_bytes == w1.size());
    CHECK(b1.compression_ratio >= policy.min_compression_ratio);

    std::vector<uint8_t> out;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  w1.data(), w1.size(), out, &rst) == KvCodecStatus::Ok);
    CHECK(rst.codec == KvCodecPolicy::AstrSpectralTensor);
    CHECK(rst.tokens == kTokens);
    CHECK(rst.dim == kDim);
    CHECK(rst.rank_used == b1.rank_used);
    CHECK(rst.bits_used == b1.bits_used);
    CHECK(rst.block_size_used == b1.block_size_used);
    CHECK(rst.blocks == b1.blocks);
    CHECK(rst.rotated);
    CHECK(!rst.lossless);
    CHECK(rel_frob_error_bytes(raw, out) <= kBudget + 1e-9);

    // Single-bit tamper across header/checksum/SHA/payload fails closed.
    const size_t offsets[] = { 0u, 1u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 20u,
                               22u, 24u, 25u, 28u, 32u, 40u, 48u, 64u,
                               w1.size() - 1u };
    for (size_t off : offsets) {
        std::vector<uint8_t> bad = w1;
        bad[off] ^= 0x01u;
        std::vector<uint8_t> bad_out;
        KvCodecBlockStats bst;
        const KvCodecStatus rc = cyber_llama::horizon::restore_kv_block_policy(
                bad.data(), bad.size(), bad_out, &bst);
        CHECK_MSG(rc != KvCodecStatus::Ok, "tampered ASTR wire must fail closed");
        CHECK(bad_out.empty());
        CHECK(nodata_reason(rc));
    }
    {
        std::vector<uint8_t> bad_out;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w1.data(), w1.size() - 1u, bad_out) != KvCodecStatus::Ok);
        CHECK(bad_out.empty());
        std::vector<uint8_t> longer = w1;
        longer.push_back(0u);
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      longer.data(), longer.size(), bad_out) != KvCodecStatus::Ok);
        CHECK(bad_out.empty());
        std::vector<uint8_t> bad_magic = w1;
        bad_magic[0] = 'X';
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      bad_magic.data(), bad_magic.size(), bad_out) ==
              KvCodecStatus::MalformedWire);
        CHECK(bad_out.empty());
    }

    // Tight error budget with codec fallback disabled fails closed typed.
    {
        KvCodecPolicyConfig tight = make_astr_policy(0.0, false);
        tight.astr.max_rel_error = 0.0;
        tight.max_relative_error = 0.0;
        tight.astr.bit_ladder = { 0u };
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      tight, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::ErrorBoundNotMet);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(nodata_reason(st.status));

        KvCodecPolicyConfig fb = tight;
        fb.fallback_to_ckv2 = true;
        std::vector<uint8_t> fb_wire;
        KvCodecBlockStats fb_st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      fb, raw.data(), raw.size(), kTokens, fb_wire, &fb_st) ==
              KvCodecStatus::Ok);
        CHECK(fb_st.fallback_used);
        CHECK(fb_st.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(fb_st.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(starts_with(fb_wire, "CKV2"));
        std::vector<uint8_t> fb_back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      fb_wire.data(), fb_wire.size(), fb_back) == KvCodecStatus::Ok);
        CHECK(fb_back == raw);

        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(fb) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 1u && spilled[0] == 0u);
        const TurnEntry * e = ring.find_turn(0u);
        CHECK(e && e->is_cold);
        if (e) {
            CHECK(e->cold_codec == KvCodecPolicy::Ckv2Lossless);
            CHECK(e->cold_fallback_status == KvCodecStatus::ErrorBoundNotMet);
            CHECK(e->cold_lossless);
        }
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
        CHECK(restored == raw);
        CHECK(ring.stats().astr_turns == 0u);
    }

    // Impossible compression ratio fails closed typed.
    {
        KvCodecPolicyConfig no_ratio = make_astr_policy(kBudget, false);
        no_ratio.min_compression_ratio = 1.0e6;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      no_ratio, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::RatioNotImproved);
    }

    // Ring cold wire/metadata tamper and lossless hash identity.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(policy) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        TurnEntry * victim = ring.find_turn_mut(0u);
        CHECK(victim != nullptr);
        if (victim) {
            const std::vector<uint8_t> saved_wire = victim->cold_ckv2;
            const size_t wire_offsets[] = { 0u, 7u, 24u, 48u, 64u, saved_wire.size() - 1u };
            for (size_t off : wire_offsets) {
                victim->cold_ckv2[off] ^= 0x02u;
                std::vector<uint8_t> bad;
                const KvCodecStatus rc = ring.restore_turn_status(0u, bad);
                CHECK_MSG(rc != KvCodecStatus::Ok, "tampered ASTR cold blob rejected");
                CHECK(bad.empty());
                CHECK(nodata_reason(rc));
                victim->cold_ckv2[off] ^= 0x02u;
            }
            victim->cold_ckv2.resize(saved_wire.size() - 1u);
            {
                std::vector<uint8_t> bad;
                CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
                CHECK(bad.empty());
            }
            victim->cold_ckv2 = saved_wire;
            victim->cold_ckv2.push_back(0u);
            {
                std::vector<uint8_t> bad;
                CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
                CHECK(bad.empty());
            }
            victim->cold_ckv2 = saved_wire;

            const uint8_t saved_bits = victim->cold_bits;
            victim->cold_bits = static_cast<uint8_t>(saved_bits ^ 0x01u);
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_bits = saved_bits;

            const uint32_t saved_rank = victim->cold_rank;
            victim->cold_rank = saved_rank + 1u;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_rank = saved_rank;

            const uint32_t saved_bsz = victim->cold_block_size;
            victim->cold_block_size = (saved_bsz == 16u) ? 32u : 16u;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_block_size = saved_bsz;

            const KvCodecPolicy saved_codec = victim->cold_codec;
            victim->cold_codec = KvCodecPolicy::ShardKv;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_codec = saved_codec;

            const double saved_err = victim->cold_rel_frobenius_error;
            victim->cold_rel_frobenius_error = victim->cold_error_budget + 1.0;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_rel_frobenius_error = saved_err;

            const bool saved_resid = victim->cold_residual_bound_satisfied;
            victim->cold_residual_bound_satisfied = false;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::ResidualBoundViolated);
            victim->cold_residual_bound_satisfied = saved_resid;

            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(rel_frob_error_bytes(raw, good) <= kBudget + 1e-9);
        }
    }
    {
        KvCodecPolicyConfig lossless = make_astr_policy(kBudget);
        lossless.astr.force_lossless = true;
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(lossless) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        TurnEntry * victim = ring.find_turn_mut(0u);
        CHECK(victim != nullptr);
        if (victim) {
            const std::string saved = victim->raw_sha256;
            victim->raw_sha256[0] = (victim->raw_sha256[0] == '0') ? '1' : '0';
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::TamperDetected);
            CHECK(bad.empty());
            victim->raw_sha256 = saved;
            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(good == raw);
        }
    }
}

void test_shard_ring_roundtrip_determinism_stats() {
    std::printf("[SECTION] shard_ring_roundtrip_determinism_stats\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.25;

    std::vector<std::vector<uint8_t>> raw(4u);
    for (uint32_t t = 0; t < 4u; ++t) {
        raw[t] = floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, t));
    }

    const KvCodecPolicyConfig policy = make_shard_policy(kBudget);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) == KvCodecStatus::Ok);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::ShardKv);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
    }

    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 2u);
    CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 1u);

    for (uint32_t id : spilled) {
        const TurnEntry * e = ring.find_turn(id);
        CHECK(e != nullptr);
        if (!e) continue;
        CHECK(e->is_cold);
        CHECK(e->cold_codec == KvCodecPolicy::ShardKv);
        CHECK(!e->cold_lossless);
        CHECK(starts_with(e->cold_ckv2, "SHKV"));
        CHECK(e->cold_tokens == kTokens);
        CHECK(e->cold_dim == kDim);
        CHECK(e->cold_rank > 0u);
        CHECK(e->cold_blocks == 32u);
        CHECK(e->cold_block_size == 32u);
        CHECK(e->cold_bits >= 1u);
        CHECK(e->cold_bits <= 8u);
        CHECK(e->cold_rotated);
        CHECK(e->cold_qjl_projections == 0u);
        CHECK(e->cold_residual_bound_satisfied);
        CHECK(e->cold_error_budget == kBudget);
        CHECK(std::isfinite(e->cold_rel_frobenius_error));
        CHECK(e->cold_rel_frobenius_error >= 0.0);
        CHECK(e->cold_rel_frobenius_error <= kBudget + 1e-12);
        CHECK(std::isfinite(e->cold_max_abs_error));
        CHECK(e->cold_max_abs_error >= 0.0);
        CHECK(e->cold_raw_bytes == raw[id].size());
        CHECK(static_cast<double>(raw[id].size()) /
              static_cast<double>(e->cold_ckv2.size()) >= policy.min_compression_ratio);
    }

    for (uint32_t t = 0; t < 4u; ++t) {
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(t, restored) == KvCodecStatus::Ok);
        CHECK(restored.size() == raw[t].size());
        if (t >= 2u) {
            CHECK(restored == raw[t]); // hot turns bit-exact
        } else {
            const double err = rel_frob_error_bytes(raw[t], restored);
            CHECK(std::isfinite(err));
            CHECK(err <= kBudget + 1e-9);
            const TurnEntry * e = ring.find_turn(t);
            CHECK(e != nullptr);
            if (e && std::isfinite(err)) {
                CHECK(std::fabs(err - e->cold_rel_frobenius_error) <= 1e-5);
            }
        }
    }

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.codec_policy == KvCodecPolicy::ShardKv);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.shard_turns == 2u);
    CHECK(st.shard_lossless_turns == 0u);
    CHECK(st.astr_turns == 0u);
    CHECK(st.kvec_turns == 0u);
    CHECK(st.kvquant_turns == 0u);
    CHECK(st.mps_turns == 0u);
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
    CHECK(st.cold_ratio >= policy.min_compression_ratio);
    CHECK(st.max_rel_frobenius_error <= kBudget + 1e-12);
    CHECK(st.max_rel_frobenius_error > 0.0);
    CHECK(st.max_abs_error >= 0.0);
    CHECK(st.max_rank_used > 0u);

    // Determinism across independent rings.
    MultiTurnKvRing ring2;
    CHECK(ring2.init(16u, 48u) == 0);
    CHECK(ring2.configure_codec_policy(policy) == 0);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring2.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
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
            CHECK(e1->cold_rel_frobenius_error == e2->cold_rel_frobenius_error);
            CHECK(e1->cold_rank == e2->cold_rank);
            CHECK(e1->cold_bits == e2->cold_bits);
            CHECK(e1->cold_blocks == e2->cold_blocks);
            CHECK(e1->cold_block_size == e2->cold_block_size);
            CHECK(e1->cold_qjl_projections == e2->cold_qjl_projections);
        }
        std::vector<uint8_t> r1, r2;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring2.restore_turn(id, r2) == 0);
        CHECK(r1 == r2);
    }
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(st2.cold_bytes == st.cold_bytes);
    CHECK(st2.cold_ratio == st.cold_ratio);
    CHECK(st2.shard_turns == st.shard_turns);
    CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);
    CHECK(st2.max_abs_error == st.max_abs_error);

    // QJL sketch arm: metadata recorded and recovered from header.
    {
        KvCodecPolicyConfig qjl = make_shard_policy(0.50);
        qjl.shardkv.use_qjl = true;
        qjl.shardkv.qjl_projections = 16u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(qjl) ==
              KvCodecStatus::Ok);
        MultiTurnKvRing qring;
        CHECK(qring.init(16u, 16u) == 0);
        CHECK(qring.configure_codec_policy(qjl) == 0);
        CHECK(qring.push_turn_kv(0u, kTokens, false, raw[0]) == KvCodecStatus::Ok);
        std::vector<uint32_t> qspilled;
        CHECK(qring.spill_cold_with_status(qspilled) == KvCodecStatus::Ok);
        CHECK(qspilled.size() == 1u && qspilled[0] == 0u);
        const TurnEntry * qe = qring.find_turn(0u);
        CHECK(qe && qe->is_cold);
        if (qe) {
            CHECK(qe->cold_codec == KvCodecPolicy::ShardKv);
            CHECK(!qe->cold_lossless);
            CHECK(qe->cold_qjl_projections == 16u);
            CHECK(starts_with(qe->cold_ckv2, "SHKV"));
        }
        std::vector<uint8_t> qrest;
        CHECK(qring.restore_turn_status(0u, qrest) == KvCodecStatus::Ok);
        CHECK(rel_frob_error_bytes(raw[0], qrest) <= 0.50 + 1e-9);

        // Tampered qjl metadata is rejected.
        if (qe) {
            TurnEntry * mut = qring.find_turn_mut(0u);
            CHECK(mut != nullptr);
            if (mut) {
                const uint32_t saved = mut->cold_qjl_projections;
                mut->cold_qjl_projections = 8u;
                std::vector<uint8_t> bad;
                CHECK(qring.restore_turn_status(0u, bad) ==
                      KvCodecStatus::MetadataMismatch);
                CHECK(bad.empty());
                mut->cold_qjl_projections = saved;
            }
        }
    }

    // Optional salience weights honored and shape-checked.
    {
        KvCodecPolicyConfig sal = make_shard_policy(1.0);
        sal.salience.assign(kTokens, 1.0f);
        for (uint32_t t = 0; t < 8u; ++t) sal.salience[t] = 1000.0f;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(sal) ==
              KvCodecStatus::Ok);
        MultiTurnKvRing sring;
        CHECK(sring.init(16u, 16u) == 0);
        CHECK(sring.configure_codec_policy(sal) == 0);
        CHECK(sring.push_turn_kv(0u, kTokens, false, raw[0]) == KvCodecStatus::Ok);
        std::vector<uint32_t> sspilled;
        CHECK(sring.spill_cold_with_status(sspilled) == KvCodecStatus::Ok);
        CHECK(sspilled.size() == 1u && sspilled[0] == 0u);
        std::vector<uint8_t> srest;
        CHECK(sring.restore_turn_status(0u, srest) == KvCodecStatus::Ok);
        CHECK(rel_frob_error_bytes(raw[0], srest) <= 1.0 + 1e-9);

        KvCodecPolicyConfig short_sal = sal;
        short_sal.salience.resize(kTokens - 1u, 1.0f);
        std::vector<uint8_t> wire;
        KvCodecBlockStats bst;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      short_sal, raw[0].data(), raw[0].size(), kTokens,
                      wire, &bst) == KvCodecStatus::InvalidArgument);
        CHECK(wire.empty());
    }

    // Forced lossless raw arm: exact hash identity through spill/restore.
    {
        KvCodecPolicyConfig lossless = make_shard_policy(kBudget);
        lossless.shardkv.force_lossless = true;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(lossless) ==
              KvCodecStatus::Ok);
        MultiTurnKvRing lring;
        CHECK(lring.init(16u, 16u) == 0);
        CHECK(lring.configure_codec_policy(lossless) == 0);
        for (uint32_t t = 0; t < 2u; ++t) {
            CHECK(lring.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
        }
        std::vector<uint32_t> lspilled;
        CHECK(lring.spill_cold_with_status(lspilled) == KvCodecStatus::Ok);
        CHECK(lspilled.size() == 2u);
        for (uint32_t id : lspilled) {
            const TurnEntry * e = lring.find_turn(id);
            CHECK(e != nullptr);
            if (!e) continue;
            CHECK(e->cold_codec == KvCodecPolicy::ShardKv);
            CHECK(e->cold_lossless);
            CHECK(e->cold_rank == 0u);
            CHECK(e->cold_bits == 0u);
            CHECK(e->cold_blocks == 0u);
            CHECK(e->cold_block_size == 0u);
            CHECK(!e->cold_rotated);
            CHECK(e->cold_qjl_projections == 0u);
            CHECK(!e->cold_codec_fallback_used);
            CHECK(starts_with(e->cold_ckv2, "SHKV"));
            std::vector<uint8_t> restored;
            CHECK(lring.restore_turn_status(id, restored) == KvCodecStatus::Ok);
            CHECK(restored == raw[id]);
            CHECK(e->raw_sha256 ==
                  cyber_llama::kv::sha256_hex(raw[id].data(), raw[id].size()));
        }
        const MultiTurnKvStats lst = lring.stats();
        CHECK(lst.shard_turns == 2u);
        CHECK(lst.shard_lossless_turns == 2u);
        CHECK(lst.max_rel_frobenius_error == 0.0);
        CHECK(lst.max_abs_error == 0.0);
    }

    // Codec-internal lossless fallback when hybrid exceeds budget.
    {
        KvCodecPolicyConfig fb = make_shard_policy(0.0, true);
        fb.shardkv.max_rel_error = 0.0;
        fb.max_relative_error = 0.0;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(fb) ==
              KvCodecStatus::Ok);
        MultiTurnKvRing fring;
        CHECK(fring.init(16u, 16u) == 0);
        CHECK(fring.configure_codec_policy(fb) == 0);
        CHECK(fring.push_turn_kv(0u, kTokens, false, raw[0]) == KvCodecStatus::Ok);
        std::vector<uint32_t> fspilled;
        CHECK(fring.spill_cold_with_status(fspilled) == KvCodecStatus::Ok);
        CHECK(fspilled.size() == 1u && fspilled[0] == 0u);
        const TurnEntry * fe = fring.find_turn(0u);
        CHECK(fe && fe->is_cold);
        if (fe) {
            CHECK(fe->cold_codec == KvCodecPolicy::ShardKv);
            CHECK(fe->cold_lossless);
            CHECK(fe->cold_codec_fallback_used);
        }
        std::vector<uint8_t> frest;
        CHECK(fring.restore_turn_status(0u, frest) == KvCodecStatus::Ok);
        CHECK(frest == raw[0]);
        CHECK(fring.stats().shard_lossless_turns == 1u);
    }
}

void test_shard_block_tamper_bounds_and_fallback() {
    std::printf("[SECTION] shard_block_tamper_bounds_and_fallback\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.25;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, 0u));
    const KvCodecPolicyConfig policy = make_shard_policy(kBudget);

    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w1, &b1) == KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w2, &b2) == KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(starts_with(w1, "SHKV"));
    CHECK(b1.codec == KvCodecPolicy::ShardKv);
    CHECK(b1.requested_codec == KvCodecPolicy::ShardKv);
    CHECK(b1.status == KvCodecStatus::Ok);
    CHECK(b1.tokens == kTokens);
    CHECK(b1.dim == kDim);
    CHECK(b1.rank_used > 0u);
    CHECK(b1.blocks == 32u);
    CHECK(b1.block_size_used == 32u);
    CHECK(b1.bits_used >= 1u);
    CHECK(b1.bits_used <= 8u);
    CHECK(b1.rotated);
    CHECK(b1.qjl_projections == 0u);
    CHECK(!b1.lossless);
    CHECK(b1.residual_bound_satisfied);
    CHECK(b1.rel_frobenius_error <= kBudget + 1e-12);
    CHECK(b1.max_rel_error == kBudget);
    CHECK(b1.max_abs_error >= 0.0);
    CHECK(b1.raw_bytes == raw.size());
    CHECK(b1.wire_bytes == w1.size());
    CHECK(b1.compression_ratio >= policy.min_compression_ratio);

    std::vector<uint8_t> out;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  w1.data(), w1.size(), out, &rst) == KvCodecStatus::Ok);
    CHECK(rst.codec == KvCodecPolicy::ShardKv);
    CHECK(rst.tokens == kTokens);
    CHECK(rst.dim == kDim);
    CHECK(rst.rank_used == b1.rank_used);
    CHECK(rst.bits_used == b1.bits_used);
    CHECK(rst.block_size_used == b1.block_size_used);
    CHECK(rst.blocks == b1.blocks);
    CHECK(rst.rotated);
    CHECK(rst.qjl_projections == 0u);
    CHECK(!rst.lossless);
    CHECK(rel_frob_error_bytes(raw, out) <= kBudget + 1e-9);

    // Single-bit tamper across header/checksum/wire SHA/payload fails closed.
    const size_t offsets[] = { 0u, 1u, 4u, 6u, 7u, 8u, 12u, 16u, 20u, 24u,
                               28u, 32u, 40u, 48u, 56u, 64u, 72u, 104u,
                               w1.size() - 1u };
    for (size_t off : offsets) {
        std::vector<uint8_t> bad = w1;
        bad[off] ^= 0x01u;
        std::vector<uint8_t> bad_out;
        KvCodecBlockStats bst;
        const KvCodecStatus rc = cyber_llama::horizon::restore_kv_block_policy(
                bad.data(), bad.size(), bad_out, &bst);
        CHECK_MSG(rc != KvCodecStatus::Ok, "tampered SHARD wire must fail closed");
        CHECK(bad_out.empty());
        CHECK(nodata_reason(rc));
    }
    {
        std::vector<uint8_t> bad_out;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w1.data(), w1.size() - 1u, bad_out) != KvCodecStatus::Ok);
        CHECK(bad_out.empty());
        std::vector<uint8_t> longer = w1;
        longer.push_back(0u);
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      longer.data(), longer.size(), bad_out) != KvCodecStatus::Ok);
        CHECK(bad_out.empty());
        std::vector<uint8_t> bad_magic = w1;
        bad_magic[0] = 'X';
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      bad_magic.data(), bad_magic.size(), bad_out) ==
              KvCodecStatus::MalformedWire);
        CHECK(bad_out.empty());
    }

    // Tight budget with lossless fallback disabled fails closed typed; explicit
    // CKV2 fallback is bit-exact.
    {
        KvCodecPolicyConfig tight = make_shard_policy(0.0, false);
        tight.shardkv.max_rel_error = 0.0;
        tight.max_relative_error = 0.0;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      tight, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::ErrorBoundNotMet);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::ErrorBoundNotMet);

        KvCodecPolicyConfig fb = tight;
        fb.fallback_to_ckv2 = true;
        std::vector<uint8_t> fb_wire;
        KvCodecBlockStats fb_st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      fb, raw.data(), raw.size(), kTokens, fb_wire, &fb_st) ==
              KvCodecStatus::Ok);
        CHECK(fb_st.fallback_used);
        CHECK(fb_st.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(fb_st.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(starts_with(fb_wire, "CKV2"));
        std::vector<uint8_t> fb_back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      fb_wire.data(), fb_wire.size(), fb_back) == KvCodecStatus::Ok);
        CHECK(fb_back == raw);

        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(fb) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 1u && spilled[0] == 0u);
        const TurnEntry * e = ring.find_turn(0u);
        CHECK(e && e->is_cold);
        if (e) {
            CHECK(e->cold_codec == KvCodecPolicy::Ckv2Lossless);
            CHECK(e->cold_fallback_status == KvCodecStatus::ErrorBoundNotMet);
            CHECK(e->cold_lossless);
        }
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
        CHECK(restored == raw);
        CHECK(ring.stats().shard_turns == 0u);
    }

    // Impossible compression ratio fails closed typed.
    {
        KvCodecPolicyConfig no_ratio = make_shard_policy(kBudget, false);
        no_ratio.min_compression_ratio = 1.0e6;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      no_ratio, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::RatioNotImproved);
    }

    // Ring cold wire/metadata tamper and lossless hash identity.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(policy) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        TurnEntry * victim = ring.find_turn_mut(0u);
        CHECK(victim != nullptr);
        if (victim) {
            const std::vector<uint8_t> saved_wire = victim->cold_ckv2;
            const size_t wire_offsets[] = { 0u, 6u, 7u, 64u, 104u, 135u,
                                            saved_wire.size() - 1u };
            for (size_t off : wire_offsets) {
                victim->cold_ckv2[off] ^= 0x02u;
                std::vector<uint8_t> bad;
                const KvCodecStatus rc = ring.restore_turn_status(0u, bad);
                CHECK_MSG(rc != KvCodecStatus::Ok, "tampered SHARD cold blob rejected");
                CHECK(bad.empty());
                CHECK(nodata_reason(rc));
                victim->cold_ckv2[off] ^= 0x02u;
            }
            victim->cold_ckv2.resize(saved_wire.size() - 1u);
            {
                std::vector<uint8_t> bad;
                CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
                CHECK(bad.empty());
            }
            victim->cold_ckv2 = saved_wire;
            victim->cold_ckv2.push_back(0u);
            {
                std::vector<uint8_t> bad;
                CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
                CHECK(bad.empty());
            }
            victim->cold_ckv2 = saved_wire;

            const uint8_t saved_bits = victim->cold_bits;
            victim->cold_bits = static_cast<uint8_t>(saved_bits ^ 0x01u);
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_bits = saved_bits;

            const uint32_t saved_rank = victim->cold_rank;
            victim->cold_rank = saved_rank + 1u;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_rank = saved_rank;

            const uint32_t saved_blocks = victim->cold_blocks;
            victim->cold_blocks = saved_blocks + 1u;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_blocks = saved_blocks;

            const uint32_t saved_bsz = victim->cold_block_size;
            victim->cold_block_size = 16u;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_block_size = saved_bsz;

            const bool saved_rot = victim->cold_rotated;
            victim->cold_rotated = !saved_rot;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_rotated = saved_rot;

            const KvCodecPolicy saved_codec = victim->cold_codec;
            victim->cold_codec = KvCodecPolicy::AstrSpectralTensor;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_codec = saved_codec;

            const bool saved_lossless = victim->cold_lossless;
            victim->cold_lossless = true;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_lossless = saved_lossless;

            const double saved_err = victim->cold_rel_frobenius_error;
            victim->cold_rel_frobenius_error = victim->cold_error_budget + 1.0;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_rel_frobenius_error = saved_err;

            const bool saved_resid = victim->cold_residual_bound_satisfied;
            victim->cold_residual_bound_satisfied = false;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::ResidualBoundViolated);
            victim->cold_residual_bound_satisfied = saved_resid;

            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(rel_frob_error_bytes(raw, good) <= kBudget + 1e-9);
        }
    }
    {
        KvCodecPolicyConfig lossless = make_shard_policy(kBudget);
        lossless.shardkv.force_lossless = true;
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(lossless) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        TurnEntry * victim = ring.find_turn_mut(0u);
        CHECK(victim != nullptr);
        if (victim) {
            const std::string saved = victim->raw_sha256;
            victim->raw_sha256[0] = (victim->raw_sha256[0] == '0') ? '1' : '0';
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::TamperDetected);
            CHECK(bad.empty());
            victim->raw_sha256 = saved;
            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(good == raw);
        }
    }
}

} // namespace

int main() {
    std::printf("== horizon ASTR-KV/SHARD-KV codec integration tests ==\n");
    test_policy_names_and_validation();
    test_default_arms_preserved();
    test_astr_ring_roundtrip_determinism_stats();
    test_astr_block_tamper_bounds_and_fallback();
    test_shard_ring_roundtrip_determinism_stats();
    test_shard_block_tamper_bounds_and_fallback();
    std::printf("== SUMMARY: passed=%d failed=%d ==\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
