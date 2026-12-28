// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv_codecs; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Integration tests: KVEC (error-feedback) and KVQL (quant ladder) codec
// policy arms wired through the horizon KV codec seam and MultiTurnKvRing.
// Standalone C++17, zero external test framework dependencies.

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/kv_error_compensation.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/mps_kv.hpp"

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

KvCodecPolicyConfig make_kvec_policy(uint8_t bits, double budget, bool streaming,
                                     bool lossless_raw) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::KvErrorCompensated;
    cfg.kvec.block_size = 32u;
    cfg.kvec.bits = bits;
    cfg.kvec.gain = 1.0f;
    cfg.kvec.decay = 1.0f;
    cfg.kvec.dither = false;
    cfg.kvec.lossless_raw = lossless_raw;
    cfg.kvec.auto_fallback = true;
    cfg.kvec.integer_fast_path = true;
    cfg.max_relative_error = budget;
    cfg.kvec_streaming = streaming;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1u;
    cfg.min_dim = 1u;
    return cfg;
}

KvCodecPolicyConfig make_kvql_policy(uint8_t bits, bool rotate, double budget,
                                     bool lossless_raw) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::KvQuantLadder;
    cfg.kvquant.block_size = 32u;
    cfg.kvquant.bits = bits;
    cfg.kvquant.mode = cyber_llama::kvquant::KvQuantMode::Symmetric;
    cfg.kvquant.rotate = rotate;
    cfg.kvquant.lossless_raw = lossless_raw;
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

void test_policy_names_statuses_and_validation() {
    std::printf("[SECTION] policy_names_statuses_and_validation\n");

    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::KvErrorCompensated),
                      "kvec-error-compensated") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::KvQuantLadder),
                      "kvql-quant-ladder") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(
                              KvCodecStatus::ResidualBoundViolated),
                      "NODATA:residual-bound-violated") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(
                              KvCodecStatus::MetadataMismatch),
                      "NODATA:metadata-mismatch") == 0);

    const KvCodecPolicyConfig kvec = make_kvec_policy(4u, 0.25, false, false);
    const KvCodecPolicyConfig kvql = make_kvql_policy(4u, true, 0.25, false);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(kvec) == KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(kvql) == KvCodecStatus::Ok);

    // Invalid KVEC configs.
    {
        KvCodecPolicyConfig bad = kvec;
        bad.kvec.bits = 1u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = kvec;
        bad.kvec.decay = 1.5f;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = kvec;
        bad.kvec.gain = 1.5f;
        bad.kvec.decay = 0.9f; // gain*decay > 1 not contractive
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = kvec;
        bad.max_relative_error = 2.0;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = kvec;
        bad.max_relative_error = std::numeric_limits<double>::quiet_NaN();
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Invalid KVQL configs.
    {
        KvCodecPolicyConfig bad = kvql;
        bad.kvquant.bits = 1u;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = kvql;
        bad.kvquant.rotate = true;
        bad.kvquant.block_size = 24u; // rotation requires power-of-two block
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = kvql;
        bad.max_relative_error = -0.1;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
        bad = kvql;
        bad.max_relative_error = 1.5;
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Unsupported enum rejected.
    {
        KvCodecPolicyConfig bad = kvec;
        bad.codec = static_cast<KvCodecPolicy>(99);
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad) ==
              KvCodecStatus::UnsupportedConfig);
    }

    // Ring rejects unsupported config and preserves the prior policy.
    {
        MultiTurnKvRing ring;
        CHECK(ring.configure_codec_policy(kvec) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::InvalidArgument);
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(kvec) == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::KvErrorCompensated);

        KvCodecPolicyConfig bad = kvql;
        bad.kvquant.bits = 0u;
        CHECK(ring.configure_codec_policy(bad) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::UnsupportedConfig);
        CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:unsupported-config") == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::KvErrorCompensated);

        KvCodecPolicyConfig bad_enum = kvec;
        bad_enum.codec = static_cast<KvCodecPolicy>(77);
        CHECK(ring.configure_codec_policy(bad_enum) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::UnsupportedConfig);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::KvErrorCompensated);
    }

    // Unsupported policy fails closed in direct block API.
    {
        KvCodecPolicyConfig bad = kvec;
        bad.codec = static_cast<KvCodecPolicy>(42);
        const std::vector<uint8_t> raw = floats_to_le_bytes(
                make_low_rank_kv_block(16u, 64u, 0u));
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      bad, raw.data(), raw.size(), 16u, wire, &st) ==
              KvCodecStatus::UnsupportedConfig);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::UnsupportedConfig);
        CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(st.status),
                          "NODATA:unsupported-config") == 0);
    }
}

void test_default_ckv2_unchanged() {
    std::printf("[SECTION] default_ckv2_unchanged\n");

    const std::vector<uint8_t> blob = make_structured_kv_blob(3u, 8u);
    std::vector<uint8_t> ref_wire;
    CHECK(cyber_llama::kv::ckv2_compress_bytes(
                  blob.data(), blob.size(), ref_wire) == 0);
    CHECK(starts_with(ref_wire, "CKV2"));

    KvCodecPolicyConfig def;
    std::vector<uint8_t> wire;
    KvCodecBlockStats enc;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  def, blob.data(), blob.size(), 8u, wire, &enc) == KvCodecStatus::Ok);
    CHECK(wire == ref_wire);
    CHECK(enc.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(enc.lossless);

    std::vector<uint8_t> out;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  wire.data(), wire.size(), out) == KvCodecStatus::Ok);
    CHECK(out == blob);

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
        CHECK(e->cold_lossless);
        CHECK(e->cold_ckv2 == ref_wire);
    }
    std::vector<uint8_t> restored;
    CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
    CHECK(restored == blob);
}

void test_kvec_ring_roundtrip_determinism_and_stats() {
    std::printf("[SECTION] kvec_ring_roundtrip_determinism_and_stats\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.25;

    std::vector<std::vector<uint8_t>> raw(4u);
    for (uint32_t t = 0; t < 4u; ++t) {
        raw[t] = floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, t));
    }

    const KvCodecPolicyConfig policy = make_kvec_policy(4u, kBudget, false, false);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) == KvCodecStatus::Ok);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::KvErrorCompensated);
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
        CHECK(e->cold_codec == KvCodecPolicy::KvErrorCompensated);
        CHECK(!e->cold_lossless);
        CHECK(starts_with(e->cold_ckv2, "KVEC"));
        CHECK(e->cold_tokens == kTokens);
        CHECK(e->cold_dim == kDim);
        CHECK(e->cold_bits == 4u);
        CHECK(!e->cold_rotated);
        CHECK(e->cold_blocks == 32u);
        CHECK(e->cold_residual_bound_satisfied);
        CHECK(e->cold_error_budget == kBudget);
        CHECK(std::isfinite(e->cold_rel_frobenius_error));
        CHECK(e->cold_rel_frobenius_error >= 0.0);
        CHECK(e->cold_rel_frobenius_error <= kBudget + 1e-12);
        CHECK(e->cold_max_abs_residual >= 0.0);
        CHECK(e->cold_cumulative_error_bound >= 0.0);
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
    CHECK(st.codec_policy == KvCodecPolicy::KvErrorCompensated);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.kvec_turns == 2u);
    CHECK(st.kvec_lossless_turns == 0u);
    CHECK(st.kvquant_turns == 0u);
    CHECK(st.mps_turns == 0u);
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
    CHECK(st.cold_ratio >= policy.min_compression_ratio);
    CHECK(st.max_rel_frobenius_error <= kBudget + 1e-12);
    CHECK(st.max_rel_frobenius_error > 0.0);
    CHECK(st.max_abs_residual >= 0.0);

    // Determinism across independent rings: identical wire bytes and restored data.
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
            CHECK(e1->cold_bits == e2->cold_bits);
            CHECK(e1->cold_blocks == e2->cold_blocks);
        }
        std::vector<uint8_t> r1, r2;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring2.restore_turn(id, r2) == 0);
        CHECK(r1 == r2);
    }
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(st2.cold_bytes == st.cold_bytes);
    CHECK(st2.cold_ratio == st.cold_ratio);
    CHECK(st2.kvec_turns == st.kvec_turns);
    CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);
    CHECK(st2.max_abs_residual == st.max_abs_residual);

    // Streaming KVEC arm must produce the same wire and stats as one-shot.
    KvCodecPolicyConfig streaming = policy;
    streaming.kvec_streaming = true;
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(streaming) ==
          KvCodecStatus::Ok);
    MultiTurnKvRing ring3;
    CHECK(ring3.init(16u, 48u) == 0);
    CHECK(ring3.configure_codec_policy(streaming) == 0);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring3.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
    }
    std::vector<uint32_t> spilled3;
    CHECK(ring3.spill_cold_with_status(spilled3) == KvCodecStatus::Ok);
    CHECK(spilled3 == spilled);
    for (uint32_t id : spilled) {
        const TurnEntry * e1 = ring.find_turn(id);
        const TurnEntry * e3 = ring3.find_turn(id);
        CHECK(e1 && e3);
        if (e1 && e3) {
            CHECK(e1->cold_ckv2 == e3->cold_ckv2);
            CHECK(std::fabs(e1->cold_rel_frobenius_error -
                            e3->cold_rel_frobenius_error) <= 1e-6);
        }
        std::vector<uint8_t> r1, r3;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring3.restore_turn(id, r3) == 0);
        CHECK(r1 == r3);
    }
    CHECK(ring3.stats().kvec_turns == st.kvec_turns);
    CHECK(ring3.stats().max_rel_frobenius_error == st.max_rel_frobenius_error);

    // KVEC lossless raw arm: exact hash identity through spill/restore.
    {
        const KvCodecPolicyConfig lossless = make_kvec_policy(4u, kBudget, false, true);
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
            CHECK(e->cold_codec == KvCodecPolicy::KvErrorCompensated);
            CHECK(e->cold_lossless);
            CHECK(e->cold_bits == 4u);
            CHECK(starts_with(e->cold_ckv2, "KVEC"));
            std::vector<uint8_t> restored;
            CHECK(lring.restore_turn_status(id, restored) == KvCodecStatus::Ok);
            CHECK(restored == raw[id]);
            CHECK(e->raw_sha256 ==
                  cyber_llama::kv::sha256_hex(raw[id].data(), raw[id].size()));
        }
        const MultiTurnKvStats lst = lring.stats();
        CHECK(lst.kvec_turns == 2u);
        CHECK(lst.kvec_lossless_turns == 2u);
        CHECK(lst.max_rel_frobenius_error == 0.0);
    }
}

void test_kvec_block_tamper_bounds_and_fallback() {
    std::printf("[SECTION] kvec_block_tamper_bounds_and_fallback\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.25;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, 0u));
    const KvCodecPolicyConfig policy = make_kvec_policy(4u, kBudget, false, false);

    // Direct block encode deterministic + metadata.
    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w1, &b1) == KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w2, &b2) == KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(starts_with(w1, "KVEC"));
    CHECK(b1.codec == KvCodecPolicy::KvErrorCompensated);
    CHECK(b1.bits_used == 4u);
    CHECK(b1.blocks == 32u);
    CHECK(b1.tokens == kTokens);
    CHECK(b1.dim == kDim);
    CHECK(!b1.lossless);
    CHECK(b1.residual_bound_satisfied);
    CHECK(b1.rel_frobenius_error <= kBudget + 1e-12);
    CHECK(b1.max_rel_error == kBudget);
    CHECK(b1.raw_bytes == raw.size());
    CHECK(b1.wire_bytes == w1.size());
    CHECK(b1.compression_ratio >= policy.min_compression_ratio);
    CHECK(std::isfinite(b1.max_abs_residual));
    CHECK(b1.max_abs_residual >= 0.0);
    CHECK(b1.cumulative_error_bound >= 0.0);

    std::vector<uint8_t> out;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  w1.data(), w1.size(), out, &rst) == KvCodecStatus::Ok);
    CHECK(rst.codec == KvCodecPolicy::KvErrorCompensated);
    CHECK(rst.bits_used == 4u);
    CHECK(rst.blocks == 32u);
    CHECK(!rst.lossless);
    CHECK(rel_frob_error_bytes(raw, out) <= kBudget + 1e-9);

    // Single-bit tamper across header/checksum/SHA256/payload must fail closed.
    const size_t offsets[] = { 0u, 1u, 4u, 6u, 7u, 8u, 16u, 20u, 24u, 28u,
                               32u, 40u, 72u, w1.size() - 1u };
    for (size_t off : offsets) {
        std::vector<uint8_t> bad = w1;
        bad[off] ^= 0x01u;
        std::vector<uint8_t> bad_out;
        KvCodecBlockStats bst;
        const KvCodecStatus rc = cyber_llama::horizon::restore_kv_block_policy(
                bad.data(), bad.size(), bad_out, &bst);
        CHECK_MSG(rc != KvCodecStatus::Ok, "tampered KVEC wire must fail closed");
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

    // Tight error budget fails closed; explicit CKV2 fallback is bit-exact.
    {
        KvCodecPolicyConfig tight = policy;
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
        CHECK(ring.stats().kvec_turns == 0u); // fell back to CKV2
    }

    // Impossible compression ratio fails closed typed.
    {
        KvCodecPolicyConfig no_ratio = policy;
        no_ratio.min_compression_ratio = 1.0e6;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      no_ratio, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::RatioNotImproved);
    }

    // Metadata tamper on a cold ring entry must fail closed typed.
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
            const uint8_t saved_bits = victim->cold_bits;
            victim->cold_bits = static_cast<uint8_t>(saved_bits ^ 0x01u);
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_bits = saved_bits;

            const KvCodecPolicy saved_codec = victim->cold_codec;
            victim->cold_codec = KvCodecPolicy::KvQuantLadder;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_codec = saved_codec;

            const double saved_err = victim->cold_rel_frobenius_error;
            victim->cold_rel_frobenius_error = victim->cold_error_budget + 1.0;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_rel_frobenius_error = saved_err;

            const bool saved_resid = victim->cold_residual_bound_satisfied;
            victim->cold_residual_bound_satisfied = false;
            CHECK(ring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::ResidualBoundViolated);
            CHECK(bad.empty());
            victim->cold_residual_bound_satisfied = saved_resid;

            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(rel_frob_error_bytes(raw, good) <= kBudget + 1e-9);
        }
    }
}

void test_kvql_ring_roundtrip_determinism_and_stats() {
    std::printf("[SECTION] kvql_ring_roundtrip_determinism_and_stats\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.25;

    std::vector<std::vector<uint8_t>> raw(4u);
    for (uint32_t t = 0; t < 4u; ++t) {
        raw[t] = floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, t));
    }

    const KvCodecPolicyConfig policy = make_kvql_policy(4u, true, kBudget, false);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) == KvCodecStatus::Ok);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::KvQuantLadder);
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
        CHECK(e->cold_codec == KvCodecPolicy::KvQuantLadder);
        CHECK(!e->cold_lossless);
        CHECK(starts_with(e->cold_ckv2, "KVQL"));
        CHECK(e->cold_tokens == kTokens);
        CHECK(e->cold_dim == kDim);
        CHECK(e->cold_bits == 4u);
        CHECK(e->cold_rotated);
        CHECK(e->cold_blocks == 32u);
        CHECK(e->cold_residual_bound_satisfied);
        CHECK(e->cold_error_budget == kBudget);
        CHECK(std::isfinite(e->cold_rel_frobenius_error));
        CHECK(e->cold_rel_frobenius_error >= 0.0);
        CHECK(e->cold_rel_frobenius_error <= kBudget + 1e-12);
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
    CHECK(st.codec_policy == KvCodecPolicy::KvQuantLadder);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.kvquant_turns == 2u);
    CHECK(st.kvquant_lossless_turns == 0u);
    CHECK(st.kvec_turns == 0u);
    CHECK(st.mps_turns == 0u);
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
    CHECK(st.cold_ratio >= policy.min_compression_ratio);
    CHECK(st.max_rel_frobenius_error <= kBudget + 1e-12);
    CHECK(st.max_rel_frobenius_error > 0.0);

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
            CHECK(e1->cold_bits == e2->cold_bits);
            CHECK(e1->cold_rotated == e2->cold_rotated);
            CHECK(e1->cold_blocks == e2->cold_blocks);
        }
        std::vector<uint8_t> r1, r2;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring2.restore_turn(id, r2) == 0);
        CHECK(r1 == r2);
    }
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(st2.cold_bytes == st.cold_bytes);
    CHECK(st2.cold_ratio == st.cold_ratio);
    CHECK(st2.kvquant_turns == st.kvquant_turns);
    CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);

    // KVQL lossless raw arm: exact hash identity through spill/restore.
    {
        const KvCodecPolicyConfig lossless = make_kvql_policy(4u, true, kBudget, true);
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
            CHECK(e->cold_codec == KvCodecPolicy::KvQuantLadder);
            CHECK(e->cold_lossless);
            CHECK(e->cold_bits == 0u);
            CHECK(!e->cold_rotated);
            CHECK(starts_with(e->cold_ckv2, "KVQL"));
            std::vector<uint8_t> restored;
            CHECK(lring.restore_turn_status(id, restored) == KvCodecStatus::Ok);
            CHECK(restored == raw[id]);
            CHECK(e->raw_sha256 ==
                  cyber_llama::kv::sha256_hex(raw[id].data(), raw[id].size()));
        }
        const MultiTurnKvStats lst = lring.stats();
        CHECK(lst.kvquant_turns == 2u);
        CHECK(lst.kvquant_lossless_turns == 2u);
        CHECK(lst.max_rel_frobenius_error == 0.0);
    }

    // Rotation disabled arm: metadata records rotated=false and restore bounded.
    {
        const KvCodecPolicyConfig no_rot = make_kvql_policy(4u, false, 1.0, false);
        CHECK(cyber_llama::horizon::validate_kv_codec_policy(no_rot) == KvCodecStatus::Ok);
        MultiTurnKvRing nring;
        CHECK(nring.init(16u, 16u) == 0);
        CHECK(nring.configure_codec_policy(no_rot) == 0);
        CHECK(nring.push_turn_kv(0u, kTokens, false, raw[0]) == KvCodecStatus::Ok);
        std::vector<uint32_t> nspilled;
        CHECK(nring.spill_cold_with_status(nspilled) == KvCodecStatus::Ok);
        CHECK(nspilled.size() == 1u && nspilled[0] == 0u);
        const TurnEntry * e = nring.find_turn(0u);
        CHECK(e && e->is_cold);
        if (e) {
            CHECK(e->cold_codec == KvCodecPolicy::KvQuantLadder);
            CHECK(!e->cold_rotated);
            CHECK(e->cold_bits == 4u);
        }
        std::vector<uint8_t> restored;
        CHECK(nring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
        CHECK(rel_frob_error_bytes(raw[0], restored) <= 1.0 + 1e-9);
    }
}

void test_kvql_block_tamper_bounds_and_fallback() {
    std::printf("[SECTION] kvql_block_tamper_bounds_and_fallback\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.25;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, 0u));
    const KvCodecPolicyConfig policy = make_kvql_policy(4u, true, kBudget, false);

    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w1, &b1) == KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw.data(), raw.size(), kTokens, w2, &b2) == KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(starts_with(w1, "KVQL"));
    CHECK(b1.codec == KvCodecPolicy::KvQuantLadder);
    CHECK(b1.bits_used == 4u);
    CHECK(b1.blocks == 32u);
    CHECK(b1.tokens == kTokens);
    CHECK(b1.dim == kDim);
    CHECK(b1.rotated);
    CHECK(!b1.lossless);
    CHECK(b1.rel_frobenius_error <= kBudget + 1e-12);
    CHECK(b1.max_rel_error == kBudget);
    CHECK(b1.raw_bytes == raw.size());
    CHECK(b1.wire_bytes == w1.size());
    CHECK(b1.compression_ratio >= policy.min_compression_ratio);
    CHECK(std::isfinite(b1.max_abs_error));
    CHECK(b1.max_abs_error >= 0.0);

    std::vector<uint8_t> out;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  w1.data(), w1.size(), out, &rst) == KvCodecStatus::Ok);
    CHECK(rst.codec == KvCodecPolicy::KvQuantLadder);
    CHECK(rst.bits_used == 4u);
    CHECK(rst.blocks == 32u);
    CHECK(rst.rotated);
    CHECK(!rst.lossless);
    CHECK(rel_frob_error_bytes(raw, out) <= kBudget + 1e-9);

    // Single-bit tamper across header/checksum/payload must fail closed.
    const size_t offsets[] = { 0u, 1u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 20u,
                               24u, 28u, 32u, 40u, w1.size() - 1u };
    for (size_t off : offsets) {
        std::vector<uint8_t> bad = w1;
        bad[off] ^= 0x01u;
        std::vector<uint8_t> bad_out;
        KvCodecBlockStats bst;
        const KvCodecStatus rc = cyber_llama::horizon::restore_kv_block_policy(
                bad.data(), bad.size(), bad_out, &bst);
        CHECK_MSG(rc != KvCodecStatus::Ok, "tampered KVQL wire must fail closed");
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

    // Tight error budget and explicit CKV2 fallback.
    {
        KvCodecPolicyConfig tight = policy;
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
        CHECK(ring.stats().kvquant_turns == 0u);
    }

    // Impossible compression ratio fails closed typed.
    {
        KvCodecPolicyConfig no_ratio = policy;
        no_ratio.min_compression_ratio = 1.0e6;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      no_ratio, raw.data(), raw.size(), kTokens, wire, &st) ==
              KvCodecStatus::RatioNotImproved);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::RatioNotImproved);
    }

    // Ring-level wire tamper + metadata tamper on cold entries.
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
            const size_t wire_offsets[] = { 0u, 6u, 32u, 40u, saved_wire.size() - 1u };
            for (size_t off : wire_offsets) {
                victim->cold_ckv2[off] ^= 0x02u;
                std::vector<uint8_t> bad;
                const KvCodecStatus rc = ring.restore_turn_status(0u, bad);
                CHECK_MSG(rc != KvCodecStatus::Ok, "tampered KVQL cold blob rejected");
                CHECK(bad.empty());
                CHECK(nodata_reason(rc));
                CHECK(ring.last_codec_status() == KvCodecStatus::TamperDetected ||
                      ring.last_codec_status() == KvCodecStatus::MalformedWire);
                victim->cold_ckv2[off] ^= 0x02u;
            }
            // Truncated / appended cold blob rejected.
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

            const bool saved_rot = victim->cold_rotated;
            victim->cold_rotated = !saved_rot;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_rotated = saved_rot;

            const KvCodecPolicy saved_codec = victim->cold_codec;
            victim->cold_codec = KvCodecPolicy::KvErrorCompensated;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_codec = saved_codec;

            const double saved_err = victim->cold_rel_frobenius_error;
            victim->cold_rel_frobenius_error = 1.0e6;
            CHECK(ring.restore_turn_status(0u, bad) == KvCodecStatus::MetadataMismatch);
            CHECK(bad.empty());
            victim->cold_rel_frobenius_error = saved_err;

            std::vector<uint8_t> good;
            CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(rel_frob_error_bytes(raw, good) <= kBudget + 1e-9);
        }
    }

    // Lossless KVQL ring entry rejects raw_sha256 tamper typed.
    {
        const KvCodecPolicyConfig lossless = make_kvql_policy(4u, true, kBudget, true);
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
    std::printf("== horizon KVEC/KVQL codec integration tests ==\n");
    test_policy_names_statuses_and_validation();
    test_default_ckv2_unchanged();
    test_kvec_ring_roundtrip_determinism_and_stats();
    test_kvec_block_tamper_bounds_and_fallback();
    test_kvql_ring_roundtrip_determinism_and_stats();
    test_kvql_block_tamper_bounds_and_fallback();
    std::printf("== SUMMARY: passed=%d failed=%d ==\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
