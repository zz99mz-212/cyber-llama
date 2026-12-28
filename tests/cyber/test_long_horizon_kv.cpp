// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test suite for cyber_llama::horizon (long-horizon KV).
// Zero external test framework dependencies.

#include "cyber_llama/hpc_vulkan.hpp"
#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/mps_kv.hpp"
#include "cyber_llama_ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line, const std::string & msg = "") {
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

// Deterministic xorshift64 PRNG for structured KV-like payloads.
struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return x;
    }
};

// Generates a deterministic Q8_0-like KV blob unique per turn_id.
std::vector<uint8_t> make_turn_kv_blob(uint32_t turn_id, size_t n_blocks) {
    constexpr size_t kBlockBytes = 34; // 2-byte scale + 32 int8 values
    std::vector<uint8_t> buf(n_blocks * kBlockBytes, 0);
    XorShift64 rng(0x51A7C0DEULL ^ (static_cast<uint64_t>(turn_id) * 0x9e3779b97f4a7c15ULL));
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t * p = buf.data() + b * kBlockBytes;
        const uint16_t scale = static_cast<uint16_t>(0x3800u + ((turn_id + b) % 8u) * 0x0010u);
        p[0] = static_cast<uint8_t>(scale & 0xFFu);
        p[1] = static_cast<uint8_t>((scale >> 8) & 0xFFu);
        const int8_t base = static_cast<int8_t>((turn_id * 5u + b * 3u) % 21u - 10);
        for (size_t i = 0; i < 32; ++i) {
            if ((b + i) % 6u == 0u) {
                p[2 + i] = 0u;
            } else {
                const int jitter = static_cast<int>(rng.next_u64() % 3u) - 1;
                p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(base + jitter));
            }
        }
    }
    return buf;
}

void test_multi_turn_kv_ring_120_turns() {
    std::printf("[SECTION] MultiTurnKvRing (120-turn + 8 Wilson anchors + tamper)\n");

    using cyber_llama::horizon::MultiTurnKvRing;
    using cyber_llama::horizon::MultiTurnKvStats;
    using cyber_llama::horizon::TurnEntry;

    constexpr uint32_t kZoneA          = 256u;
    constexpr uint32_t kTurns          = 120u;
    constexpr uint32_t kTurnTokens     = 64u;
    // Budget holds Zone-A (256) + 8 pinned anchors (512) + 6 rolling unpinned turns (384) = 1152.
    constexpr uint32_t kHotBudget      = 1152u;

    const std::set<uint32_t> kWilsonAnchors = { 0u, 7u, 19u, 33u, 48u, 71u, 92u, 113u };

    MultiTurnKvRing ring;

    // Uninitialized rejection.
    CHECK(ring.append_turn(1u, 16u, false) < 0);
    std::vector<uint8_t> tmp;
    CHECK(ring.restore_turn(1u, tmp) < 0);
    CHECK(!ring.stats().zone_a_intact);

    CHECK(ring.init(kZoneA, kHotBudget) == 0);
    CHECK(ring.append_turn(999u, 0u, false) < 0); // zero length rejected

    std::vector<std::vector<uint8_t>> expected_blobs(kTurns);
    std::vector<uint32_t> all_spilled;

    for (uint32_t t = 0; t < kTurns; ++t) {
        const bool is_anchor = (kWilsonAnchors.count(t) != 0u);
        expected_blobs[t] = make_turn_kv_blob(t, 64); // 2176 bytes each
        CHECK(ring.append_turn(t, kTurnTokens, is_anchor, expected_blobs[t]) == 0);

        const std::vector<uint32_t> spilled = ring.spill_cold_if_needed();
        all_spilled.insert(all_spilled.end(), spilled.begin(), spilled.end());
    }

    // Duplicate turn_id rejected.
    CHECK(ring.append_turn(0u, 16u, false) < 0);

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.zone_a_tokens == kZoneA);
    CHECK(st.total_turns_seen == kTurns);
    CHECK(st.pinned_turns == kWilsonAnchors.size());
    CHECK_MSG(st.zone_a_intact, "Zone-A must remain intact");
    CHECK_MSG(st.all_pinned_intact, "All 8 Wilson anchor turns must remain hot and intact");
    CHECK_MSG(st.hot_tokens <= kHotBudget, "Hot tokens must respect budget");
    CHECK_MSG(st.hot_tokens == kHotBudget, "Ring should stay tightly packed to budget");
    CHECK(st.cold_turns == kTurns - (kWilsonAnchors.size() + 6u));
    CHECK(st.cold_turns == all_spilled.size());
    CHECK(st.cold_bytes > 0u);

    // Total raw size of cold turns should exceed compressed cold_bytes.
    const size_t total_cold_raw = st.cold_turns * expected_blobs[0].size();
    CHECK_MSG(st.cold_bytes < total_cold_raw, "CKV2 cold storage should compress structured KV blobs");

    // Verify ALL 8 Wilson anchors remain hot and match byte-for-byte.
    for (uint32_t anchor_id : kWilsonAnchors) {
        const TurnEntry * e = ring.find_turn(anchor_id);
        CHECK(e != nullptr);
        if (e) {
            CHECK(e->pinned);
            CHECK(!e->is_cold);
            CHECK(e->token_start >= kZoneA);
        }
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn(anchor_id, restored) == 0);
        CHECK(restored == expected_blobs[anchor_id]);
    }

    // Verify oldest unpinned turns were spilled first (FIFO eviction order).
    CHECK(!all_spilled.empty());
    CHECK(all_spilled.front() == 1u); // turn 0 is pinned, so turn 1 must spill first
    for (size_t i = 1; i < all_spilled.size(); ++i) {
        CHECK(all_spilled[i] > all_spilled[i - 1]);
    }

    // Verify every single spilled cold turn round-trips byte-for-byte.
    for (uint32_t cold_id : all_spilled) {
        CHECK(kWilsonAnchors.count(cold_id) == 0u);
        const TurnEntry * e = ring.find_turn(cold_id);
        CHECK(e != nullptr && e->is_cold && !e->cold_ckv2.empty());
        std::vector<uint8_t> restored;
        CHECK_MSG(ring.restore_turn(cold_id, restored) == 0, "cold restore_turn failed");
        CHECK_MSG(restored == expected_blobs[cold_id], "cold restore_turn byte mismatch");
    }

    // Verify the 6 newest unpinned turns remain hot.
    size_t hot_unpinned = 0;
    for (uint32_t t = 0; t < kTurns; ++t) {
        const TurnEntry * e = ring.find_turn(t);
        CHECK(e != nullptr);
        if (e && !e->pinned && !e->is_cold) {
            ++hot_unpinned;
            CHECK(t >= 113u);
        }
    }
    CHECK(hot_unpinned == 6u);

    // Single-bit tamper across CKV2 header, raw_sha256 field, wire_sha256 field,
    // and compressed payload must all fail closed.
    const uint32_t victim_id = all_spilled.front();
    TurnEntry * victim = ring.find_turn_mut(victim_id);
    CHECK(victim != nullptr && victim->cold_ckv2.size() > cyber_llama::kv::kCkv2HeaderBytes + 4u);
    if (victim) {
        const std::vector<size_t> flip_offsets = {
            0u,                                              // magic
            cyber_llama::kv::kCkv2RawShaOffset + 3u,         // raw_sha256 in CKV2 header
            cyber_llama::kv::kCkv2WireShaOffset + 5u,        // wire_sha256 in CKV2 header
            cyber_llama::kv::kCkv2HeaderBytes + 2u,          // payload block byte
            victim->cold_ckv2.size() - 1u                    // final payload byte
        };
        for (size_t off : flip_offsets) {
            victim->cold_ckv2[off] ^= 0x01u;
            std::vector<uint8_t> bad;
            CHECK_MSG(ring.restore_turn(victim_id, bad) < 0, "tampered CKV2 must fail closed");
            CHECK(bad.empty());
            victim->cold_ckv2[off] ^= 0x01u; // restore original bit
        }

        // Tamper expected raw_sha256 string directly to verify ring-level check.
        const std::string saved_sha = victim->raw_sha256;
        victim->raw_sha256[0] = (victim->raw_sha256[0] == '0') ? '1' : '0';
        std::vector<uint8_t> bad;
        CHECK_MSG(ring.restore_turn(victim_id, bad) < 0, "tampered raw_sha256 must fail closed");
        CHECK(bad.empty());
        victim->raw_sha256 = saved_sha;

        // Restoring original untampered state succeeds again.
        std::vector<uint8_t> good;
        CHECK(ring.restore_turn(victim_id, good) == 0);
        CHECK(good == expected_blobs[victim_id]);
    }

    // Missing turn_id fails closed.
    std::vector<uint8_t> missing;
    CHECK(ring.restore_turn(9999u, missing) < 0);
}

void test_shadow_speculative_state() {
    std::printf("[SECTION] ShadowSpeculativeState (AIMD + rollback accounting)\n");

    using cyber_llama::horizon::ShadowSpeculativeState;

    ShadowSpeculativeState s;

    // Calls before init fail closed.
    CHECK(s.fork_work_from_shadow(nullptr) < 0);
    llama_token dummy_tok = 0;
    int32_t dummy_emitted = -1;
    CHECK(s.step(nullptr, nullptr, 0, &dummy_tok, &dummy_emitted) < 0);

    // Invalid arg rejections.
    CHECK(s.init(0, 0, 16, 6) < 0);     // shadow_seq == work_seq
    CHECK(s.init(-1, 1, 16, 6) < 0);    // negative shadow_seq
    CHECK(s.init(0, -1, 16, 6) < 0);    // negative work_seq
    CHECK(s.init(0, 1, -5, 6) < 0);     // negative prefix_len
    CHECK(s.init(0, 1, 16, 0) < 0);     // max_draft_k < 1
    CHECK(s.init(0, 1, 16, 17) < 0);    // max_draft_k > 16
    CHECK(!s.initialized);

    // Valid init.
    CHECK(s.init(0, 1, 128, 6) == 0);
    CHECK(s.initialized);
    CHECK(s.shadow_seq == 0);
    CHECK(s.work_seq == 1);
    CHECK(s.committed_pos == 128);
    CHECK(s.max_draft_k == 6);
    CHECK(s.adaptive_k == 2);
    CHECK(s.fork_work_from_shadow(nullptr) < 0);
    CHECK(s.step(nullptr, nullptr, 0, &dummy_tok, &dummy_emitted) < 0);

    // AIMD additive growth on >= 50% acceptance (no rollback on full match).
    s.record_step_outcome(2, 2, 3);
    CHECK(s.adaptive_k == 3);
    CHECK(s.committed_pos == 131);
    CHECK(s.rollbacks == 0u);
    CHECK(s.prefix_reprefills_avoided == 0u);

    // Exact 50% threshold grows k and records partial mismatch rollback.
    s.record_step_outcome(4, 2, 3);
    CHECK(s.adaptive_k == 4);
    CHECK(s.committed_pos == 134);
    CHECK(s.rollbacks == 1u);
    CHECK(s.prefix_reprefills_avoided == 1u);

    // Grow up to max_draft_k cap (6).
    s.record_step_outcome(4, 4, 5);
    CHECK(s.adaptive_k == 5);
    s.record_step_outcome(5, 5, 6);
    CHECK(s.adaptive_k == 6);
    s.record_step_outcome(6, 6, 7);
    CHECK(s.adaptive_k == 6); // capped at max_draft_k

    // Multiplicative backoff on < 50% acceptance.
    s.record_step_outcome(6, 1, 2);
    CHECK(s.adaptive_k == 3);
    CHECK(s.rollbacks == 2u);
    CHECK(s.prefix_reprefills_avoided == 2u);

    s.record_step_outcome(3, 0, 1);
    CHECK(s.adaptive_k == 1); // max(1, 3/2) == 1
    CHECK(s.rollbacks == 3u);
    CHECK(s.prefix_reprefills_avoided == 3u);

    // Floor stays at 1.
    s.record_step_outcome(2, 0, 1);
    CHECK(s.adaptive_k == 1);
    CHECK(s.rollbacks == 4u);
    CHECK(s.prefix_reprefills_avoided == 4u);

    // Pure AR step (drafted == 0) advances committed_pos without rollback or k change.
    const int32_t k_before = s.adaptive_k;
    s.record_step_outcome(0, 0, 1);
    CHECK(s.adaptive_k == k_before);
    CHECK(s.rollbacks == 4u);
    CHECK(s.prefix_reprefills_avoided == 4u);

    CHECK(s.total_drafted == 32u);
    CHECK(s.total_accepted == 20u);
    CHECK(s.total_emitted == 29u);
    CHECK(s.committed_pos == 157);
}

void test_contrastive_dual_slot() {
    std::printf("[SECTION] ContrastiveDualSlot (validation + stats)\n");

    using cyber_llama::horizon::ContrastiveDualSlot;
    using cyber_llama::horizon::DualSlotStats;

    ContrastiveDualSlot slot;

    // Uninitialized calls fail closed.
    CHECK(slot.fork_basin_from_grounded(nullptr) < 0);
    CHECK(slot.step_pair(nullptr, 1, 0, 2, 0) < 0);
    CHECK(!slot.stats().initialized);

    // Invalid init combinations.
    CHECK(slot.init(2, 2, 64) < 0);    // seq_grounded == seq_basin
    CHECK(slot.init(-1, 2, 64) < 0);   // negative grounded
    CHECK(slot.init(1, -1, 64) < 0);   // negative basin
    CHECK(slot.init(1, 2, -1) < 0);    // negative shared_prefix_len
    CHECK(!slot.stats().initialized);

    // Valid init.
    CHECK(slot.init(0, 3, 256) == 0);
    const DualSlotStats st = slot.stats();
    CHECK(st.initialized);
    CHECK(st.seq_grounded == 0);
    CHECK(st.seq_basin == 3);
    CHECK(st.shared_prefix_len == 256);
    CHECK(st.forks_completed == 0u);
    CHECK(st.pair_steps == 0u);

    // Null ctx and negative token/pos rejected without advancing counters.
    CHECK(slot.fork_basin_from_grounded(nullptr) < 0);
    CHECK(slot.step_pair(nullptr, 1, 256, 2, 256) < 0);
    CHECK(slot.stats().forks_completed == 0u);
    CHECK(slot.stats().pair_steps == 0u);
}

void test_multi_turn_kv_ring_salience_policy() {
    std::printf("[SECTION] MultiTurnKvRing + KvSaliencePolicy retention priority\n");

    using cyber_llama::horizon::MultiTurnKvRing;
    using cyber_llama::horizon::MultiTurnKvStats;
    using cyber_llama::horizon::TurnEntry;
    using cyber_llama::kv::SalienceSpan;

    MultiTurnKvRing ring;
    const std::vector<SalienceSpan> bad_anchors = { { 48u, 32u, "bad" } };
    CHECK_MSG(ring.configure_salience(0u, 0u, bad_anchors) < 0,
              "configure_salience must fail on uninitialized ring");

    CHECK(ring.init(16u, 48u) == 0);
    CHECK(!ring.salience_enabled());
    CHECK(ring.configure_salience(0u, 0u, bad_anchors) < 0);
    CHECK_MSG(!ring.salience_enabled(), "invalid anchors must not enable salience");

    // Zone-A=[0,16); turns: t0=[16,32), t1=[32,48), t2=[48,64), t3=[64,80).
    const std::vector<SalienceSpan> anchors = { { 32u, 48u, "turn-1-anchor" } };
    CHECK(ring.configure_salience(0u, 0u, anchors) == 0);
    CHECK(ring.salience_enabled());

    std::vector<std::vector<uint8_t>> blobs(4);
    for (uint32_t t = 0u; t < 4u; ++t) {
        blobs[t] = make_turn_kv_blob(t, 8u);
        CHECK(ring.append_turn(t, 16u, false, blobs[t]) == 0);
    }

    const cyber_llama::kv::SaliencePlan plan = ring.build_salience_plan_for_ring();
    CHECK(plan.seq_len == 80u);
    CHECK(plan.retained_count == 16u);
    CHECK(plan.all_sinks_retained);
    CHECK(plan.all_anchors_retained);
    CHECK(plan.all_recent_retained);

    // Budget 48 = Zone-A 16 + two 16-token turns. Turn 1 is anchor-protected,
    // so FIFO spills turn 0 and turn 2, leaving turn 1 and turn 3 hot.
    const std::vector<uint32_t> spilled = ring.spill_cold_if_needed();
    CHECK(spilled.size() == 2u);
    CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 2u);

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.zone_a_tokens == 16u);
    CHECK(st.hot_tokens == 48u);
    CHECK(st.zone_a_intact);
    CHECK(st.all_pinned_intact);
    CHECK(st.salience_enabled);
    CHECK(st.salient_protected_turns == 1u);
    CHECK(std::fabs(st.salience_retention_ratio - 0.2) <= 1e-12);

    const TurnEntry * e0 = ring.find_turn(0u);
    const TurnEntry * e1 = ring.find_turn(1u);
    const TurnEntry * e2 = ring.find_turn(2u);
    const TurnEntry * e3 = ring.find_turn(3u);
    CHECK(e0 && e0->is_cold && !e0->salience_protected);
    CHECK(e1 && !e1->is_cold && e1->salience_protected);
    CHECK(e2 && e2->is_cold && !e2->salience_protected);
    CHECK(e3 && !e3->is_cold && !e3->salience_protected);

    std::vector<uint8_t> restored;
    for (uint32_t id : { 0u, 2u, 1u, 3u }) {
        CHECK_MSG(ring.restore_turn(id, restored) == 0, "restore after salience spill failed");
        CHECK(restored == blobs[id]);
    }

    // Determinism: identical inputs produce identical spill order and stats.
    MultiTurnKvRing ring2;
    CHECK(ring2.init(16u, 48u) == 0);
    CHECK(ring2.configure_salience(0u, 0u, anchors) == 0);
    for (uint32_t t = 0u; t < 4u; ++t) {
        CHECK(ring2.append_turn(t, 16u, false, blobs[t]) == 0);
    }
    const std::vector<uint32_t> spilled2 = ring2.spill_cold_if_needed();
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(spilled2 == spilled);
    CHECK(st2.hot_tokens == st.hot_tokens);
    CHECK(st2.salient_protected_turns == st.salient_protected_turns);
    CHECK(st2.salience_retention_ratio == st.salience_retention_ratio);
    CHECK(ring2.find_turn(2u) && e2 &&
          ring2.find_turn(2u)->cold_ckv2 == e2->cold_ckv2);

    // Clearing salience restores plain FIFO spill order for unpinned turns.
    ring.clear_salience();
    CHECK(!ring.salience_enabled());
    const MultiTurnKvStats cleared = ring.stats();
    CHECK(!cleared.salience_enabled);
    CHECK(cleared.salient_protected_turns == 0u);
    blobs.push_back(make_turn_kv_blob(4u, 8u));
    CHECK(ring.append_turn(4u, 16u, false, blobs[4]) == 0);
    const std::vector<uint32_t> spilled_after_clear = ring.spill_cold_if_needed();
    CHECK(spilled_after_clear.size() == 1u && spilled_after_clear[0] == 1u);
    CHECK(ring.restore_turn(1u, restored) == 0);
    CHECK(restored == blobs[1]);
}

void test_shadow_prefix_tree_integration() {
    std::printf("[SECTION] ShadowSpeculativeState + KvPrefixTree lookup/stats\n");

    using cyber_llama::horizon::ShadowSpeculativeState;
    using cyber_llama::kv::KvPrefixTree;
    using cyber_llama::kv::PrefixNode;
    using cyber_llama::kv::PrefixTreeStats;

    const llama_token tokens[5] = { 101, 202, 303, 404, 505 };
    const std::string expected_hash = KvPrefixTree::hash_tokens(tokens, 5);
    CHECK(!expected_hash.empty());

    ShadowSpeculativeState s;
    CHECK(s.register_committed_prefix(tokens, 5) < 0); // uninitialized

    CHECK(s.init(0, 1, 128, 6) == 0);
    CHECK(s.committed_prefix_hash.empty());
    CHECK(s.committed_prefix_len == 0u);
    CHECK(s.register_committed_prefix(nullptr, 5) < 0);
    CHECK(s.register_committed_prefix(tokens, 0) < 0);
    CHECK(s.register_committed_prefix(tokens, 5) == 0);
    CHECK(s.committed_prefix_hash == expected_hash);
    CHECK(s.committed_prefix_len == 5u);

    PrefixTreeStats st = s.prefix_stats();
    CHECK(st.total_nodes == 1u);
    CHECK(st.hot_nodes == 1u);
    CHECK(st.total_hits == 0u);
    CHECK(st.total_misses == 0u);

    const PrefixNode * node = s.lookup_prefix(expected_hash);
    CHECK(node != nullptr);
    if (node) {
        CHECK(node->seq_id == 0);
        CHECK(node->token_len == 5u);
        CHECK(node->hits == 1u);
    }
    st = s.prefix_stats();
    CHECK(st.total_hits == 1u);

    const PrefixNode * node_by_tokens = s.lookup_committed_prefix(tokens, 5);
    CHECK(node_by_tokens != nullptr);
    st = s.prefix_stats();
    CHECK(st.total_hits == 2u);

    CHECK(s.lookup_prefix(std::string(64u, '0')) == nullptr);
    st = s.prefix_stats();
    CHECK(st.total_misses == 1u);

    CHECK(s.lookup_committed_prefix(tokens, 4) == nullptr); // different length hash
    st = s.prefix_stats();
    CHECK(st.total_misses == 2u);
    CHECK(s.lookup_committed_prefix(nullptr, 5) == nullptr);

    // Deterministic across independent instances.
    ShadowSpeculativeState s2;
    CHECK(s2.init(0, 1, 128, 6) == 0);
    CHECK(s2.register_committed_prefix(tokens, 5) == 0);
    CHECK(s2.committed_prefix_hash == expected_hash);
    CHECK(s2.prefix_stats().total_nodes == 1u);

    // Re-init clears prefix registration/tree deterministically.
    CHECK(s.init(0, 1, 128, 6) == 0);
    CHECK(s.committed_prefix_hash.empty());
    CHECK(s.committed_prefix_len == 0u);
    CHECK(s.prefix_stats().total_nodes == 0u);
    CHECK(s.fork_work_from_shadow(nullptr) < 0);
}

std::vector<float> make_low_rank_kv_block(uint32_t tokens, uint32_t dim) {
    const double weights[4] = { 1.0, 0.5, 0.25, 0.125 };
    std::vector<float> block(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t t = 0u; t < tokens; ++t) {
        for (uint32_t d = 0u; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t r = 0u; r < 4u; ++r) {
                v += weights[r]
                     * std::cos(static_cast<double>(t + 1u) * static_cast<double>(r + 1u) * 0.31)
                     * std::sin(static_cast<double>(d + 1u) * static_cast<double>(r + 1u) * 0.17 + 0.2 * r);
            }
            block[static_cast<size_t>(t) * dim + d] = static_cast<float>(v);
        }
    }
    return block;
}

void test_mps_kv_bridge() {
    std::printf("[SECTION] Opt-in MPS/TT-SVD KV block bridge\n");

    using cyber_llama::horizon::MpsKvBridge;
    using cyber_llama::horizon::compress_block_mps;
    using cyber_llama::horizon::mps_kv_env_enabled;
    using cyber_llama::horizon::restore_block_mps;
    using cyber_llama::mps::MpsKvConfig;
    using cyber_llama::mps::MpsKvStats;

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<float> block = make_low_rank_kv_block(kTokens, kDim);

    MpsKvConfig cfg;
    cfg.max_rank = 4u;
    cfg.max_rel_error = 0.05;
    cfg.power_iters = 64u;
    cfg.lossless_fallback = false;

    std::vector<uint8_t> wire1;
    MpsKvStats stats1;
    CHECK(compress_block_mps(block.data(), kTokens, kDim, cfg, wire1, &stats1) == 0);
    CHECK(!wire1.empty());
    CHECK(stats1.bound_ok);
    CHECK(!stats1.lossless);
    CHECK(stats1.rank_used >= 1u && stats1.rank_used <= cfg.max_rank);
    CHECK(stats1.rel_frobenius_error <= cfg.max_rel_error + 1e-12);
    CHECK(stats1.compression_ratio > 1.2);

    // Deterministic wire bytes for fixed input/config.
    std::vector<uint8_t> wire2;
    MpsKvStats stats2;
    CHECK(compress_block_mps(block.data(), kTokens, kDim, cfg, wire2, &stats2) == 0);
    CHECK(wire2 == wire1);
    CHECK(stats2.rank_used == stats1.rank_used);
    CHECK(stats2.rel_frobenius_error == stats1.rel_frobenius_error);

    // Restore + explicit reconstruction error verification.
    std::vector<float> restored;
    uint32_t out_tokens = 0u;
    uint32_t out_dim = 0u;
    MpsKvStats rstats;
    CHECK(restore_block_mps(wire1.data(), wire1.size(), restored,
                            &out_tokens, &out_dim, &rstats) == 0);
    CHECK(out_tokens == kTokens);
    CHECK(out_dim == kDim);
    CHECK(restored.size() == block.size());
    CHECK(rstats.tokens == kTokens && rstats.dim == kDim);
    if (restored.size() == block.size()) {
        double resid2 = 0.0;
        double norm2 = 0.0;
        for (size_t i = 0u; i < block.size(); ++i) {
            const double diff = static_cast<double>(block[i]) - static_cast<double>(restored[i]);
            resid2 += diff * diff;
            norm2 += static_cast<double>(block[i]) * static_cast<double>(block[i]);
        }
        const double rel = std::sqrt(resid2) / std::max(std::sqrt(norm2), 1e-30);
        CHECK(rel <= cfg.max_rel_error + 1e-12);
        CHECK(std::fabs(rel - stats1.rel_frobenius_error) <= 1e-9);
    }

    // Single-bit tamper/truncation/append must fail closed with empty output.
    const size_t tamper_offsets[] = {
        0u, 4u, 6u, 8u, 16u, 20u, 24u, 32u, wire1.size() - 1u
    };
    for (size_t off : tamper_offsets) {
        std::vector<uint8_t> bad = wire1;
        bad[off] ^= 0x01u;
        std::vector<float> out_bad;
        CHECK_MSG(restore_block_mps(bad.data(), bad.size(), out_bad, nullptr, nullptr, nullptr) < 0,
                  "tampered MPS wire must fail closed");
        CHECK(out_bad.empty());
    }
    {
        std::vector<float> out_bad;
        CHECK(restore_block_mps(wire1.data(), wire1.size() - 1u, out_bad, nullptr, nullptr, nullptr) < 0);
        CHECK(out_bad.empty());
        std::vector<uint8_t> longer = wire1;
        longer.push_back(0u);
        CHECK(restore_block_mps(longer.data(), longer.size(), out_bad, nullptr, nullptr, nullptr) < 0);
        CHECK(out_bad.empty());
        CHECK(restore_block_mps(nullptr, 0u, out_bad, nullptr, nullptr, nullptr) < 0);
    }

    // High-entropy block: fail closed when bound unmet; raw lossless fallback
    // must round-trip bit-exact.
    std::vector<float> entropy(static_cast<size_t>(kTokens) * kDim);
    XorShift64 rng(0xC0FFEEULL);
    for (float & v : entropy) {
        v = static_cast<float>(rng.next_u64() % 2001u) / 1000.0f - 1.0f;
    }
    MpsKvConfig tight = cfg;
    tight.max_rank = 2u;
    tight.max_rel_error = 0.0001;
    tight.power_iters = 8u;
    tight.lossless_fallback = false;
    std::vector<uint8_t> bad_wire;
    MpsKvStats bad_stats;
    CHECK(compress_block_mps(entropy.data(), kTokens, kDim, tight, bad_wire, &bad_stats) < 0);
    CHECK(bad_wire.empty());

    tight.lossless_fallback = true;
    std::vector<uint8_t> raw_wire;
    MpsKvStats raw_stats;
    CHECK(compress_block_mps(entropy.data(), kTokens, kDim, tight, raw_wire, &raw_stats) == 0);
    CHECK(raw_stats.lossless);
    CHECK(raw_stats.bound_ok);
    CHECK(raw_stats.rank_used == 0u);
    std::vector<float> raw_out;
    CHECK(restore_block_mps(raw_wire.data(), raw_wire.size(), raw_out,
                            nullptr, nullptr, nullptr) == 0);
    CHECK(raw_out.size() == entropy.size());
    if (raw_out.size() == entropy.size()) {
        CHECK(std::memcmp(raw_out.data(), entropy.data(), entropy.size() * sizeof(float)) == 0);
    }

    // Invalid config/arguments rejected.
    MpsKvConfig invalid = cfg;
    invalid.max_rel_error = 2.0;
    std::vector<uint8_t> invalid_wire;
    CHECK(compress_block_mps(block.data(), kTokens, kDim, invalid, invalid_wire, nullptr) < 0);
    invalid = cfg;
    invalid.max_rank = 0u;
    CHECK(compress_block_mps(block.data(), kTokens, kDim, invalid, invalid_wire, nullptr) < 0);
    CHECK(compress_block_mps(nullptr, kTokens, kDim, cfg, invalid_wire, nullptr) < 0);
    CHECK(compress_block_mps(block.data(), 0u, kDim, cfg, invalid_wire, nullptr) < 0);

    // Env opt-in gate + bearer wrapper.
    unsetenv("CYBER_LLAMA_MPS_KV");
    CHECK(!mps_kv_env_enabled());
    MpsKvBridge bridge(cfg);
    CHECK(!bridge.env_enabled());
    std::vector<uint8_t> gated_wire;
    MpsKvStats gated_stats;
    CHECK(bridge.compress_if_enabled(block.data(), kTokens, kDim, gated_wire, &gated_stats) == 1);
    CHECK(gated_wire.empty());

    setenv("CYBER_LLAMA_MPS_KV", "1", 1);
    CHECK(mps_kv_env_enabled());
    CHECK(bridge.env_enabled());
    CHECK(bridge.compress_if_enabled(block.data(), kTokens, kDim, gated_wire, &gated_stats) == 0);
    CHECK(gated_wire == wire1);
    std::vector<float> bridge_out;
    CHECK(bridge.restore(gated_wire.data(), gated_wire.size(), bridge_out,
                         nullptr, nullptr, nullptr) == 0);
    CHECK(bridge_out.size() == block.size());

    setenv("CYBER_LLAMA_MPS_KV", "true", 1);
    CHECK(mps_kv_env_enabled());
    setenv("CYBER_LLAMA_MPS_KV", "On", 1);
    CHECK(mps_kv_env_enabled());
    setenv("CYBER_LLAMA_MPS_KV", "0", 1);
    CHECK(!mps_kv_env_enabled());
    unsetenv("CYBER_LLAMA_MPS_KV");
    CHECK(!mps_kv_env_enabled());
}

void test_hpc_profile_wiring_contract() {
    std::printf("[SECTION] solve_vulkan_hpc_profile + HPC config ABI contract\n");

    using cyber_llama::hpc::VulkanHpcProfile;

    const uint64_t MiB = 1024ULL * 1024ULL;
    const VulkanHpcProfile p1 = cyber_llama::hpc::solve_vulkan_hpc_profile(
            1280ULL * MiB, 8192u, 4u, 8192ULL * MiB, 7168ULL * MiB, 8u, 2u);
    const VulkanHpcProfile p2 = cyber_llama::hpc::solve_vulkan_hpc_profile(
            1280ULL * MiB, 8192u, 4u, 8192ULL * MiB, 7168ULL * MiB, 8u, 2u);
    CHECK(p1.n_threads_decode == 4u);
    CHECK(p1.n_threads_prefill == 8u);
    CHECK(p1.kv_unified);
    CHECK(p1.use_q8_kv);
    CHECK(p1.use_flash_attn);
    CHECK(p1.cli_args == p2.cli_args);
    CHECK(p1.rationale == p2.rationale);
    CHECK(p1.usable_vram_bytes == p2.usable_vram_bytes);
    CHECK(p1.fits_full_gpu_offload == p2.fits_full_gpu_offload);

    // ABI v4 parallel config must agree with the solver-derived profile fields
    // it is wired to (single-CCX profile keeps v4 contract: decode==prefill).
    llama_context_params cp = llama_context_default_params();
    CHECK(cyber_llama_configure_parallel_hpc(
              &cp, 8192u, 512u, 512u, 4u, 1, 1, 1, 1, 8u) == 0);
    const VulkanHpcProfile abi_prof = cyber_llama::hpc::solve_vulkan_hpc_profile(
            0u, 8192u, 4u, 0u, 0u, 8u, 1u);
    CHECK(abi_prof.n_threads_decode == 8u);
    CHECK(abi_prof.n_threads_prefill == 8u);
    CHECK(cp.n_ctx == abi_prof.n_ctx);
    CHECK(cp.n_seq_max == abi_prof.n_seq_max);
    CHECK(cp.n_threads == static_cast<int32_t>(abi_prof.n_threads_decode));
    CHECK(cp.n_threads_batch == static_cast<int32_t>(abi_prof.n_threads_prefill));
    CHECK(cp.kv_unified == true);
    CHECK(cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED);
    CHECK(cp.type_k == GGML_TYPE_Q8_0);
    CHECK(cp.type_v == GGML_TYPE_Q8_0);

    // ABI v3 single-context HPC config agrees with solver-derived fields.
    llama_context_params cp_hpc = llama_context_default_params();
    CHECK(cyber_llama_configure_hpc_context(
              &cp_hpc, 16384u, 512u, 256u, 1, 1, 4u) == 0);
    const VulkanHpcProfile hpc_prof = cyber_llama::hpc::solve_vulkan_hpc_profile(
            0u, 16384u, 1u, 0u, 0u, 4u, 1u);
    CHECK(cp_hpc.n_ctx == hpc_prof.n_ctx);
    CHECK(cp_hpc.n_threads == static_cast<int32_t>(hpc_prof.n_threads_decode));
    CHECK(cp_hpc.n_threads_batch == static_cast<int32_t>(hpc_prof.n_threads_prefill));
    CHECK(cp_hpc.kv_unified == true);

    // ABI v2 fast Vulkan params agrees on n_ctx/kv_unified and preserves
    // explicit batch/type/ubatch contract.
    llama_context_params cp_fast = llama_context_default_params();
    CHECK(cyber_llama_configure_fast_vulkan_params(&cp_fast, 4096u, 256u, 1) == 0);
    const VulkanHpcProfile fast_prof = cyber_llama::hpc::solve_vulkan_hpc_profile(
            0u, 4096u, 1u, 0u, 0u, 1u, 1u);
    CHECK(cp_fast.n_ctx == fast_prof.n_ctx);
    CHECK(cp_fast.kv_unified == fast_prof.kv_unified);
    CHECK(cp_fast.n_batch == 256u);
    CHECK(cp_fast.n_ubatch == 256u);
    CHECK(cp_fast.type_k == GGML_TYPE_Q8_0);
    CHECK(cp_fast.type_v == GGML_TYPE_Q8_0);

    // Fail-closed validation retained.
    CHECK(cyber_llama_configure_parallel_hpc(
              nullptr, 8192u, 512u, 512u, 4u, 1, 1, 1, 1, 8u) < 0);
    CHECK(cyber_llama_configure_hpc_context(
              &cp_hpc, 0u, 512u, 256u, 1, 1, 4u) < 0);
    CHECK(cyber_llama_configure_fast_vulkan_params(
              &cp_fast, 0u, 256u, 1) < 0);
}

} // namespace

int main() {
    std::printf("== cyber_llama::horizon unit tests ==\n");
    test_multi_turn_kv_ring_120_turns();
    test_multi_turn_kv_ring_salience_policy();
    test_shadow_speculative_state();
    test_shadow_prefix_tree_integration();
    test_contrastive_dual_slot();
    test_mps_kv_bridge();
    test_hpc_profile_wiring_contract();
    std::printf("== SUMMARY: passed=%d failed=%d ==\n", g_tr.passed, g_tr.failed);
    return (g_tr.failed == 0) ? 0 : 1;
}
