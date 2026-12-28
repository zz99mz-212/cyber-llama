// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv_composed_stack; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Integration tests: R221 composed KV compression stack (KVST envelope) wired
// through the horizon KV codec seam and MultiTurnKvRing alongside the default
// CKV2/MPS/KVEC/KVQL/ASTR/SHARD arms. Standalone C++17, no external framework.

#include "cyber_llama/kv_compression_stack.hpp"
#include "cyber_llama/kv_engine.hpp"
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

// Synthetic rank-2 low-rank matrix with sparse per-row residual bursts. This is
// the exact regime the composed Split front (SVD/KVSH) + KvenQuant residual
// search is designed for; deterministic per tag.
std::vector<float> make_composed_kv_block(uint32_t tokens, uint32_t dim, uint32_t tag) {
    const double weights[2] = { 1.0, 0.55 };
    const double phase_t = 0.31 + 0.07 * static_cast<double>(tag % 7u);
    const double phase_d = 0.17 + 0.05 * static_cast<double>(tag % 5u);
    std::vector<float> block(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t r = 0; r < 2u; ++r) {
                v += weights[r]
                     * std::cos(static_cast<double>(t + 1u)
                                * static_cast<double>(r + 1u) * phase_t)
                     * std::sin(static_cast<double>(d + 1u)
                                * static_cast<double>(r + 1u) * phase_d + 0.2 * r);
            }
            block[static_cast<size_t>(t) * dim + d] = static_cast<float>(v);
        }
    }
    // Sparse residual bursts (~6% of entries).
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t d = (t * 13u + 7u + k * 17u + tag * 3u) % dim;
            const double jitter =
                    0.35 * std::sin(static_cast<double>(t * 5u + k * 11u + tag));
            block[static_cast<size_t>(t) * dim + d] += static_cast<float>(jitter);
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

bool starts_with(const std::vector<uint8_t> & wire, const char magic[4]) {
    return wire.size() >= 4u && std::memcmp(wire.data(), magic, 4u) == 0;
}

bool nodata_reason(KvCodecStatus st) {
    return std::strncmp(cyber_llama::horizon::kv_codec_status_reason(st),
                        "NODATA:", 7u) == 0;
}

uint32_t load_le_header_u32(const std::vector<uint8_t> & wire, size_t off) {
    return static_cast<uint32_t>(wire[off])
         | (static_cast<uint32_t>(wire[off + 1u]) << 8)
         | (static_cast<uint32_t>(wire[off + 2u]) << 16)
         | (static_cast<uint32_t>(wire[off + 3u]) << 24);
}

KvCodecPolicyConfig make_composed_policy(double budget, bool lossless_fallback = true) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::ComposedStack;
    cfg.stack.max_rel_error = budget;
    cfg.stack.min_compression_ratio = 0.0;
    cfg.stack.max_wire_bytes = 0u;
    cfg.stack.lossless_fallback = lossless_fallback;
    cfg.stack.force_lossless = false;
    cfg.stack.enable_astr = true;
    cfg.stack.enable_kvql = true;
    cfg.stack.enable_kvec = true;
    cfg.stack.enable_outlier = false;
    cfg.stack.enable_head_share = false;
    cfg.stack.enable_kven_quant = true;
    cfg.stack.enable_split = true;
    cfg.stack.enable_wire_entropy = true;
    cfg.stack.bits_ladder = { 4u, 8u };
    cfg.stack.rank_ladder = { 1u, 2u, 3u };
    cfg.stack.block_sizes = { 16u, 32u };
    cfg.stack.entropy_block_sizes = { 256u };
    cfg.stack.outlier_k_ladder = { 2u };
    cfg.stack.max_rank = 3u;
    cfg.stack.max_candidates = 192u;
    cfg.stack.seed = 0x9E3779B97F4A7C15ULL;
    cfg.max_relative_error = budget;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1u;
    cfg.min_dim = 1u;
    return cfg;
}

void test_policy_names_and_validation() {
    std::printf("[SECTION] policy_names_and_validation\n");

    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::ComposedStack),
                      "composed-stack") == 0);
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
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::AstrSpectralTensor),
                      "astr-spectral-tensor") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::ShardKv),
                      "shard-kv") == 0);

    const KvCodecPolicyConfig good = make_composed_policy(0.05);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(good) == KvCodecStatus::Ok);

    // Stack config validation surfaces as typed UnsupportedConfig.
    {
        KvCodecPolicyConfig bad = good;
        bad.stack.max_rel_error = -0.1;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.max_rel_error = 1.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.max_rel_error = std::numeric_limits<double>::quiet_NaN();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.max_rank = 0u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.max_candidates = 0u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.max_candidates = 10001u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.bits_ladder.clear();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.bits_ladder = { 1u };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.block_sizes = { 0u };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.entropy_block_sizes.clear();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.outlier_k_ladder = { 0u };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.rank_ladder = { 0u };
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.stack.min_compression_ratio = -1.0;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Seam error budget validation.
    {
        KvCodecPolicyConfig bad = good;
        bad.max_relative_error = -0.1;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.max_relative_error = 1.25;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.max_relative_error = std::numeric_limits<double>::quiet_NaN();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = good;
        bad.min_compression_ratio = 0.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Unsupported enum rejected.
    {
        KvCodecPolicyConfig bad = good;
        bad.codec = static_cast<KvCodecPolicy>(99);
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Ring rejects bad config and preserves the prior policy.
    {
        MultiTurnKvRing ring;
        CHECK(ring.configure_codec_policy(good) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::InvalidArgument);
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(good) == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::ComposedStack);
        KvCodecPolicyConfig bad = good;
        bad.stack.max_candidates = 0u;
        CHECK(ring.configure_codec_policy(bad) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::UnsupportedConfig);
        CHECK(std::strcmp(ring.last_codec_reason(),
                          "NODATA:unsupported-config") == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::ComposedStack);
        bad = good;
        bad.stack.bits_ladder = { 0u };
        CHECK(ring.configure_codec_policy(bad) < 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::ComposedStack);
    }
}

void test_default_arms_preserved() {
    std::printf("[SECTION] default_arms_preserved\n");

    KvCodecPolicyConfig def;
    CHECK(def.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(def.fallback_to_ckv2 == false);
    CHECK(def.stack.max_rel_error == 0.05);
    CHECK(def.stack.max_candidates == 512u);
    CHECK(def.stack.lossless_fallback);
    CHECK(def.stack.force_lossless == false);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(def) == KvCodecStatus::Ok);

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> blob =
            floats_to_le_bytes(make_composed_kv_block(kTokens, kDim, 0u));
    std::vector<uint8_t> ref_wire;
    CHECK(cyber_llama::kv::ckv2_compress_bytes(
                  blob.data(), blob.size(), ref_wire) == 0);
    std::vector<uint8_t> wire;
    KvCodecBlockStats enc;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  def, blob.data(), blob.size(), kTokens, wire, &enc) ==
          KvCodecStatus::Ok);
    CHECK(wire == ref_wire);
    CHECK(starts_with(wire, "CKV2"));
    CHECK(enc.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(enc.lossless);
    CHECK(enc.stack_top_codec == 0u);
    CHECK(enc.stack_plan_digest == 0u);

    // Default CKV2 ring spill/restore remains byte-identical.
    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 16u) == 0);
    CHECK(ring.push_turn_kv(0u, kTokens, false, blob) == KvCodecStatus::Ok);
    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 1u && spilled[0] == 0u);
    const TurnEntry * e = ring.find_turn(0u);
    CHECK(e && e->is_cold);
    if (e) {
        CHECK(e->cold_codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(e->cold_ckv2 == ref_wire);
        CHECK(e->cold_lossless);
        CHECK(e->cold_stack_top_codec == 0u);
        CHECK(e->cold_stack_plan_digest == 0u);
    }
    std::vector<uint8_t> restored;
    CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
    CHECK(restored == blob);
    const MultiTurnKvStats st = ring.stats();
    CHECK(st.composed_turns == 0u);
    CHECK(st.astr_turns == 0u);
    CHECK(st.shard_turns == 0u);
    CHECK(st.kvec_turns == 0u);
    CHECK(st.kvquant_turns == 0u);
    CHECK(st.mps_turns == 0u);

    // Existing KVQL arm still emits KVQL wire (new branch did not hijack).
    {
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
                      kvql, blob.data(), blob.size(), kTokens, qwire, &qst) ==
              KvCodecStatus::Ok);
        CHECK(starts_with(qwire, "KVQL"));
        CHECK(qst.codec == KvCodecPolicy::KvQuantLadder);
        CHECK(qst.stack_top_codec == 0u);
    }
}

void test_composed_ring_roundtrip_determinism_stats() {
    std::printf("[SECTION] composed_ring_roundtrip_determinism_stats\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.10;

    std::vector<std::vector<uint8_t>> raw(4u);
    for (uint32_t t = 0; t < 4u; ++t) {
        raw[t] = floats_to_le_bytes(make_composed_kv_block(kTokens, kDim, t));
    }

    const KvCodecPolicyConfig policy = make_composed_policy(kBudget);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) == KvCodecStatus::Ok);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::ComposedStack);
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
        CHECK(e->cold_codec == KvCodecPolicy::ComposedStack);
        CHECK(starts_with(e->cold_ckv2, "KVST"));
        CHECK(e->cold_ckv2.size() >= cyber_llama::kvstack::kStackHeaderBytes);
        CHECK(e->cold_tokens == kTokens);
        CHECK(e->cold_dim == kDim);
        CHECK(e->cold_error_budget == kBudget);
        CHECK(e->cold_stack_top_codec == e->cold_ckv2[6]);
        CHECK(e->cold_stack_front_stage == e->cold_ckv2[96]);
        CHECK(e->cold_stack_mid_stage == e->cold_ckv2[97]);
        CHECK(e->cold_stack_back_stage == e->cold_ckv2[98]);
        CHECK(e->cold_stack_residual_tag ==
              load_le_header_u32(e->cold_ckv2, 104u));
        CHECK(e->cold_stack_plan_digest != 0u);
        CHECK(e->cold_rank <= 3u || e->cold_lossless);
        CHECK(e->cold_bits <= 16u);
        CHECK(e->cold_block_size <= cyber_llama::kvstack::kStackMaxBlockSize);
        CHECK(!e->cold_rotated);
        CHECK(e->cold_qjl_projections == 0u);
        CHECK(e->cold_residual_bound_satisfied);
        CHECK(std::isfinite(e->cold_rel_frobenius_error));
        CHECK(e->cold_rel_frobenius_error >= 0.0);
        CHECK(e->cold_rel_frobenius_error <= kBudget + 1e-12);
        CHECK(std::isfinite(e->cold_max_abs_error));
        CHECK(e->cold_max_abs_error >= 0.0);
        CHECK(e->cold_raw_bytes == raw[id].size());
        if (e->cold_lossless) {
            CHECK(e->cold_stack_top_codec == 0u);
        } else {
            CHECK(e->cold_stack_top_codec != 0u);
            CHECK(static_cast<double>(raw[id].size()) /
                  static_cast<double>(e->cold_ckv2.size()) >=
                  policy.min_compression_ratio);
        }
    }

    for (uint32_t t = 0; t < 4u; ++t) {
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(t, restored) == KvCodecStatus::Ok);
        CHECK(restored.size() == raw[t].size());
        if (t >= 2u) {
            CHECK(restored == raw[t]); // hot turns remain bit-exact
        } else {
            const TurnEntry * e = ring.find_turn(t);
            if (e && e->cold_lossless) {
                CHECK(restored == raw[t]);
            } else {
                const double err = rel_frob_error_bytes(raw[t], restored);
                CHECK(std::isfinite(err));
                CHECK(err <= kBudget + 1e-9);
                CHECK(e != nullptr);
                if (e && std::isfinite(err)) {
                    CHECK(std::fabs(err - e->cold_rel_frobenius_error) <= 1e-5);
                }
            }
        }
    }

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.codec_policy == KvCodecPolicy::ComposedStack);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.composed_turns == 2u);
    CHECK(st.composed_lossless_turns <= st.composed_turns);
    CHECK(st.astr_turns == 0u);
    CHECK(st.shard_turns == 0u);
    CHECK(st.kvec_turns == 0u);
    CHECK(st.kvquant_turns == 0u);
    CHECK(st.mps_turns == 0u);
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
    CHECK(st.cold_ratio > 0.0);
    CHECK(st.max_rel_frobenius_error <= kBudget + 1e-12);
    CHECK(st.max_abs_error >= 0.0);
    CHECK(st.max_rank_used <= 3u);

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
            CHECK(e1->cold_block_size == e2->cold_block_size);
            CHECK(e1->cold_stack_top_codec == e2->cold_stack_top_codec);
            CHECK(e1->cold_stack_front_stage == e2->cold_stack_front_stage);
            CHECK(e1->cold_stack_mid_stage == e2->cold_stack_mid_stage);
            CHECK(e1->cold_stack_back_stage == e2->cold_stack_back_stage);
            CHECK(e1->cold_stack_residual_tag == e2->cold_stack_residual_tag);
            CHECK(e1->cold_stack_plan_digest == e2->cold_stack_plan_digest);
        }
        std::vector<uint8_t> r1, r2;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring2.restore_turn(id, r2) == 0);
        CHECK(r1 == r2);
    }
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(st2.cold_bytes == st.cold_bytes);
    CHECK(st2.cold_ratio == st.cold_ratio);
    CHECK(st2.composed_turns == st.composed_turns);
    CHECK(st2.composed_lossless_turns == st.composed_lossless_turns);
    CHECK(st2.composed_fallback_turns == st.composed_fallback_turns);
    CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);
    CHECK(st2.max_abs_error == st.max_abs_error);

    // Forced lossless raw arm: exact hash identity through spill/restore.
    {
        KvCodecPolicyConfig lossless = make_composed_policy(kBudget);
        lossless.stack.force_lossless = true;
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
            CHECK(e->cold_codec == KvCodecPolicy::ComposedStack);
            CHECK(e->cold_lossless);
            CHECK(e->cold_stack_top_codec == 0u); // Raw fallback
            CHECK(e->cold_codec_fallback_used);
            CHECK(e->cold_rel_frobenius_error == 0.0);
            CHECK(e->cold_max_abs_error == 0.0);
            CHECK(starts_with(e->cold_ckv2, "KVST"));
            std::vector<uint8_t> restored;
            CHECK(lring.restore_turn_status(id, restored) == KvCodecStatus::Ok);
            CHECK(restored == raw[id]);
            CHECK(e->raw_sha256 ==
                  cyber_llama::kv::sha256_hex(raw[id].data(), raw[id].size()));
        }
        const MultiTurnKvStats lst = lring.stats();
        CHECK(lst.composed_turns == 2u);
        CHECK(lst.composed_lossless_turns == 2u);
        CHECK(lst.composed_fallback_turns == 2u);
        CHECK(lst.max_rel_frobenius_error == 0.0);
        CHECK(lst.max_abs_error == 0.0);
    }

    // Stack-internal lossless Raw fallback when no lossy candidate meets an
    // exact (0.0) target.
    {
        KvCodecPolicyConfig fb = make_composed_policy(0.0, true);
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(fb) == KvCodecStatus::Ok);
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
            CHECK(fe->cold_codec == KvCodecPolicy::ComposedStack);
            CHECK(fe->cold_lossless);
            CHECK(fe->cold_stack_top_codec == 0u);
            CHECK(fe->cold_codec_fallback_used);
        }
        std::vector<uint8_t> frest;
        CHECK(fring.restore_turn_status(0u, frest) == KvCodecStatus::Ok);
        CHECK(frest == raw[0]);
        CHECK(fring.stats().composed_lossless_turns == 1u);
        CHECK(fring.stats().composed_fallback_turns == 1u);
    }
}

void test_composed_block_tamper_bounds_and_fallback() {
    std::printf("[SECTION] composed_block_tamper_bounds_and_fallback\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.10;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_composed_kv_block(kTokens, kDim, 0u));
    const KvCodecPolicyConfig policy = make_composed_policy(kBudget);

    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w1, &b1) ==
          KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w2, &b2) ==
          KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(starts_with(w1, "KVST"));
    CHECK(b1.codec == KvCodecPolicy::ComposedStack);
    CHECK(b1.requested_codec == KvCodecPolicy::ComposedStack);
    CHECK(b1.status == KvCodecStatus::Ok);
    CHECK(b1.tokens == kTokens);
    CHECK(b1.dim == kDim);
    CHECK(b1.stack_top_codec == w1[6]);
    CHECK(b1.stack_front_stage == w1[96]);
    CHECK(b1.stack_mid_stage == w1[97]);
    CHECK(b1.stack_back_stage == w1[98]);
    CHECK(b1.stack_residual_tag == load_le_header_u32(w1, 104u));
    CHECK(b1.stack_plan_digest != 0u);
    CHECK(b1.stack_candidates_evaluated > 0u);
    CHECK(b1.stack_candidates_feasible > 0u);
    CHECK(b1.stack_wire_entropy_wrapped == ((w1[7] & 0x04u) != 0u));
    CHECK(b1.stack_head_shared == ((w1[7] & 0x08u) != 0u));
    CHECK(b1.stack_outlier_split == ((w1[7] & 0x10u) != 0u));
    CHECK(b1.stack_entropy_stage_used == ((w1[7] & 0x20u) != 0u));
    CHECK(b1.max_rel_error == kBudget);
    CHECK(b1.residual_bound_satisfied);
    CHECK(b1.raw_bytes == raw.size());
    CHECK(b1.wire_bytes == w1.size());
    CHECK(b1.compression_ratio >= policy.min_compression_ratio);
    if (!b1.lossless) {
        CHECK(std::isfinite(b1.rel_frobenius_error));
        CHECK(b1.rel_frobenius_error >= 0.0);
        CHECK(b1.rel_frobenius_error <= kBudget + 1e-12);
        CHECK(std::isfinite(b1.max_abs_error));
        CHECK(b1.max_abs_error >= 0.0);
        CHECK(static_cast<double>(raw.size()) /
              static_cast<double>(w1.size()) >= policy.min_compression_ratio);
    }

    std::vector<uint8_t> out;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  w1.data(), w1.size(), out, &rst) == KvCodecStatus::Ok);
    CHECK(rst.codec == KvCodecPolicy::ComposedStack);
    CHECK(rst.tokens == kTokens);
    CHECK(rst.dim == kDim);
    CHECK(rst.rank_used == b1.rank_used);
    CHECK(rst.bits_used == b1.bits_used);
    CHECK(rst.block_size_used == b1.block_size_used);
    CHECK(rst.blocks == 0u);
    CHECK(rst.rotated == false);
    CHECK(rst.stack_top_codec == b1.stack_top_codec);
    CHECK(rst.stack_front_stage == b1.stack_front_stage);
    CHECK(rst.stack_mid_stage == b1.stack_mid_stage);
    CHECK(rst.stack_back_stage == b1.stack_back_stage);
    CHECK(rst.stack_residual_tag == b1.stack_residual_tag);
    CHECK(rst.stack_plan_digest == b1.stack_plan_digest);
    CHECK(rst.stack_wire_entropy_wrapped == b1.stack_wire_entropy_wrapped);
    CHECK(rst.stack_head_shared == b1.stack_head_shared);
    CHECK(rst.stack_outlier_split == b1.stack_outlier_split);
    CHECK(rst.stack_entropy_stage_used == b1.stack_entropy_stage_used);
    CHECK(rst.lossless == b1.lossless);
    CHECK(rst.compression_ratio == b1.compression_ratio);
    if (b1.lossless) {
        CHECK(out == raw);
    } else {
        CHECK(rel_frob_error_bytes(raw, out) <= kBudget + 1e-9);
    }

    // Single-bit tamper across header/metadata/checksum/SHA/payload fails
    // closed with typed NODATA.
    const size_t offsets[] = {
        0u, 1u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 20u, 24u, 32u, 40u, 48u,
        56u, 64u, 96u, 99u, 100u, 104u, 112u,
        cyber_llama::kvstack::kStackHeaderBytes,
        cyber_llama::kvstack::kStackHeaderBytes + 1u, w1.size() - 1u
    };
    for (size_t off : offsets) {
        if (off >= w1.size()) continue;
        std::vector<uint8_t> bad = w1;
        bad[off] ^= 0x01u;
        std::vector<uint8_t> bad_out;
        KvCodecBlockStats bst;
        const KvCodecStatus rc = cyber_llama::horizon::restore_kv_block_policy(
                bad.data(), bad.size(), bad_out, &bst);
        CHECK_MSG(rc != KvCodecStatus::Ok, "tampered KVST wire must fail closed");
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
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      nullptr, 0u, bad_out) == KvCodecStatus::MissingPayload);
        CHECK(bad_out.empty());
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      w1.data(), 3u, bad_out) == KvCodecStatus::MalformedWire);
        CHECK(bad_out.empty());
    }

    // Tight error budget with raw lossless fallback disabled fails closed typed.
    KvCodecPolicyConfig tight = make_composed_policy(0.0, false);
    tight.stack.max_rel_error = 0.0;
    tight.stack.bits_ladder = { 8u };
    tight.stack.rank_ladder = { 1u };
    tight.stack.max_rank = 1u;
    tight.stack.enable_split = false;
    tight.stack.enable_kven_quant = false;
    {
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        const KvCodecStatus rc = cyber_llama::horizon::compress_kv_block_policy(
                tight, raw.data(), raw.size(), kTokens, wire, &st);
        CHECK(rc == KvCodecStatus::ErrorBoundNotMet);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(nodata_reason(rc));
    }

    // Explicit CKV2 fallback after tight budget is bit-exact.
    {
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
        CHECK(ring.stats().composed_turns == 0u);
    }

    // Impossible seam compression ratio fails closed typed.
    {
        KvCodecPolicyConfig no_ratio = make_composed_policy(kBudget, false);
        no_ratio.min_compression_ratio = 1.0e6;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      no_ratio, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::RatioNotImproved);

        KvCodecPolicyConfig ratio_fb = no_ratio;
        ratio_fb.fallback_to_ckv2 = true;
        std::vector<uint8_t> fb_wire;
        KvCodecBlockStats fb_st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      ratio_fb, raw.data(), raw.size(), kTokens, fb_wire, &fb_st) ==
              KvCodecStatus::Ok);
        CHECK(fb_st.fallback_used);
        CHECK(fb_st.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(fb_st.fallback_status == KvCodecStatus::RatioNotImproved);
        CHECK(starts_with(fb_wire, "CKV2"));
    }

    // Stack search byte budget surfaces as typed RatioNotImproved.
    {
        KvCodecPolicyConfig no_bytes = make_composed_policy(kBudget, false);
        no_bytes.stack.max_wire_bytes = 64u;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      no_bytes, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::RatioNotImproved);
    }

    // Non-float / malformed input shape is typed UnsupportedConfig and leaves
    // the wire empty.
    {
        std::vector<uint8_t> weird(13u, 0xAAu);
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      policy, weird.data(), weird.size(), kTokens, wire, &st) ==
              KvCodecStatus::UnsupportedConfig);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::UnsupportedConfig);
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
            const size_t wire_offsets[] = {
                0u, 1u, 6u, 7u, 8u, 12u, 20u, 24u, 32u, 40u, 48u, 64u, 96u,
                100u, 104u, 112u, cyber_llama::kvstack::kStackHeaderBytes,
                saved_wire.size() - 1u
            };
            for (size_t off : wire_offsets) {
                if (off >= saved_wire.size()) continue;
                victim->cold_ckv2[off] ^= 0x02u;
                std::vector<uint8_t> bad;
                const KvCodecStatus rc = ring.restore_turn_status(0u, bad);
                CHECK_MSG(rc != KvCodecStatus::Ok,
                          "tampered composed cold blob rejected");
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

            std::vector<uint8_t> bad;
            const uint8_t saved_bits = victim->cold_bits;
            victim->cold_bits = static_cast<uint8_t>(saved_bits ^ 0x01u);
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

            const uint8_t saved_top = victim->cold_stack_top_codec;
            victim->cold_stack_top_codec =
                    static_cast<uint8_t>(saved_top ^ 0x01u);
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_top_codec = saved_top;

            const uint8_t saved_front = victim->cold_stack_front_stage;
            victim->cold_stack_front_stage =
                    static_cast<uint8_t>(saved_front ^ 0x01u);
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_front_stage = saved_front;

            const uint8_t saved_mid = victim->cold_stack_mid_stage;
            victim->cold_stack_mid_stage =
                    static_cast<uint8_t>(saved_mid ^ 0x01u);
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_mid_stage = saved_mid;

            const uint8_t saved_back = victim->cold_stack_back_stage;
            victim->cold_stack_back_stage =
                    static_cast<uint8_t>(saved_back ^ 0x01u);
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_back_stage = saved_back;

            const uint32_t saved_tag = victim->cold_stack_residual_tag;
            victim->cold_stack_residual_tag = saved_tag + 1u;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_residual_tag = saved_tag;

            const uint64_t saved_digest = victim->cold_stack_plan_digest;
            victim->cold_stack_plan_digest = saved_digest ^ 0x01ULL;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_plan_digest = saved_digest;

            const bool saved_head = victim->cold_stack_head_shared;
            victim->cold_stack_head_shared = !saved_head;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_head_shared = saved_head;

            const bool saved_outlier = victim->cold_stack_outlier_split;
            victim->cold_stack_outlier_split = !saved_outlier;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_outlier_split = saved_outlier;

            const bool saved_entropy = victim->cold_stack_entropy_stage_used;
            victim->cold_stack_entropy_stage_used = !saved_entropy;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_stack_entropy_stage_used = saved_entropy;

            const KvCodecPolicy saved_codec = victim->cold_codec;
            victim->cold_codec = KvCodecPolicy::AstrSpectralTensor;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_codec = saved_codec;

            const bool saved_lossless = victim->cold_lossless;
            victim->cold_lossless = !saved_lossless;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_lossless = saved_lossless;

            const double saved_err = victim->cold_rel_frobenius_error;
            victim->cold_rel_frobenius_error = victim->cold_error_budget + 1.0;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_rel_frobenius_error = saved_err;

            const double saved_budget = victim->cold_error_budget;
            victim->cold_error_budget = 0.0;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            victim->cold_error_budget = saved_budget;

            const bool saved_resid = victim->cold_residual_bound_satisfied;
            victim->cold_residual_bound_satisfied = false;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::ResidualBoundViolated);
            victim->cold_residual_bound_satisfied = saved_resid;

            const size_t saved_raw_bytes = victim->cold_raw_bytes;
            victim->cold_raw_bytes = saved_raw_bytes + 4u;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MalformedWire);
            victim->cold_raw_bytes = saved_raw_bytes;

            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            if (victim->cold_lossless) {
                CHECK(good == raw);
            } else {
                CHECK(rel_frob_error_bytes(raw, good) <= kBudget + 1e-9);
            }
        }
    }

    // Lossless composed turn rejects a tampered stored raw hash.
    {
        KvCodecPolicyConfig lossless = make_composed_policy(kBudget);
        lossless.stack.force_lossless = true;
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
    std::printf("== horizon composed KV compression stack integration tests ==\n");
    test_policy_names_and_validation();
    test_default_arms_preserved();
    test_composed_ring_roundtrip_determinism_stats();
    test_composed_block_tamper_bounds_and_fallback();
    std::printf("== SUMMARY: passed=%d failed=%d ==\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
