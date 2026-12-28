// Standalone C++17 unit test suite for cyber_llama::cache_policy
// (deterministic KV salience / eviction policy over synthetic token traces).
// Zero external test framework dependencies.
//
// All traces here are synthetic. This is a classical policy prototype; no
// quantum/physical interpretation and no model-quality claim is made.

#include "cyber_llama/cache_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::cache_policy;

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

TokenMeta mk(uint64_t id, uint32_t block, double attn, double imp, uint64_t bytes = 4096) {
    TokenMeta m;
    m.token_id   = id;
    m.block_id   = block;
    m.attention  = attn;
    m.importance = imp;
    m.bytes      = bytes;
    return m;
}

PolicyConfig base_cfg() {
    PolicyConfig c;
    c.entry_budget      = 8;
    c.byte_budget       = 1ull << 20;
    c.sink_tokens       = 0;
    c.recent_window     = 0;
    c.important_k       = 0;
    c.aging_interval    = 1000000; // never ages in these short traces
    c.hysteresis_margin = 0.0;
    c.diversity_quota   = 1000;
    c.starvation_rounds = 1000;
    return c;
}

// -----------------------------------------------------------------------------
// 0. SHA-256 known-answer vectors (validates the clean-room implementation).
// -----------------------------------------------------------------------------
void test_sha256_vectors() {
    std::printf("[SECTION] sha256 known-answer vectors\n");
    const std::string abc = "abc";
    CHECK(sha256_hex(reinterpret_cast<const uint8_t *>(abc.data()), abc.size()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(nullptr, 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    // 56-byte message forces the two-block padding path.
    const std::string m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(sha256_hex(reinterpret_cast<const uint8_t *>(m.data()), m.size()) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

// -----------------------------------------------------------------------------
// 1. Pinned / zone-A entries are never evicted, even with the lowest score.
// -----------------------------------------------------------------------------
void test_pinned_retention() {
    std::printf("[SECTION] pinned / zone-A retention\n");
    PolicyConfig c = base_cfg();
    c.kind = PolicyKind::HybridSalience;
    c.entry_budget = 4;

    CachePolicy p(c);
    TokenMeta pin = mk(100, 0, 0.0, 0.0, 1000);
    pin.pinned = true;
    CHECK(p.insert(pin).ok());
    for (uint64_t i = 0; i < 5; ++i) {
        CHECK(p.insert(mk(i, 0, static_cast<double>(i + 1), 0.0, 1000)).ok());
    }

    const auto r = p.evict(0);
    CHECK(r.outcome.ok());
    CHECK(p.contains(100));
    CHECK(p.entry_count() == 4);
    CHECK(!p.contains(0));
    CHECK(!p.contains(1));

    SpillRecord rec;
    CHECK(p.spill_lookup(100, rec).code == PolicyCode::NotFound);
}

// -----------------------------------------------------------------------------
// 2. Attention sink tokens (positional and flagged) are retained.
// -----------------------------------------------------------------------------
void test_sink_retention() {
    std::printf("[SECTION] sink token retention\n");
    PolicyConfig c = base_cfg();
    c.kind = PolicyKind::Lru;
    c.entry_budget = 4;
    c.sink_tokens = 3;

    CachePolicy p(c);
    for (uint64_t i = 0; i < 3; ++i) {
        TokenMeta m = mk(i, 0, 0.0, 0.0, 100);
        m.last_access = 0;
        CHECK(p.insert(m).ok());
    }
    for (uint64_t i = 3; i < 9; ++i) {
        TokenMeta m = mk(i, 0, 0.0, 0.0, 100);
        m.last_access = i * 10;
        CHECK(p.insert(m).ok());
    }

    const auto r = p.evict(0);
    CHECK(r.outcome.ok());
    CHECK(p.entry_count() == 4);
    for (uint64_t i = 0; i < 3; ++i) CHECK(p.contains(i));
    CHECK(p.contains(8));
    CHECK(!p.contains(3));

    // Explicit sink flag outside the positional range.
    PolicyConfig c2 = base_cfg();
    c2.kind = PolicyKind::Lru;
    c2.entry_budget = 2;
    c2.sink_tokens = 0;
    CachePolicy q(c2);
    TokenMeta s = mk(50, 0, 0.0, 0.0, 100);
    s.sink = true;
    s.last_access = 0;
    CHECK(q.insert(s).ok());
    for (uint64_t i = 60; i < 63; ++i) {
        TokenMeta m = mk(i, 0, 0.0, 0.0, 100);
        m.last_access = i;
        CHECK(q.insert(m).ok());
    }
    CHECK(q.evict(0).outcome.ok());
    CHECK(q.contains(50));
}

// -----------------------------------------------------------------------------
// 3. Attention-based eviction keeps heavy hitters that LRU would have dropped.
// -----------------------------------------------------------------------------
uint32_t hot_hits(PolicyKind kind) {
    PolicyConfig c = base_cfg();
    c.kind = kind;
    c.entry_budget = 8;
    c.recent_window = 2;
    c.important_k = 2;

    CachePolicy p(c);
    for (uint64_t i = 0; i < 4; ++i) {
        TokenMeta m = mk(i, 0, 10.0, 0.5, 1024);
        m.last_access = i + 1;
        CHECK(p.insert(m).ok());
    }
    for (uint64_t i = 4; i < 20; ++i) {
        TokenMeta m = mk(i, 0, 0.1, 0.01, 1024);
        m.last_access = i + 1;
        CHECK(p.insert(m).ok());
    }

    CHECK(p.evict(0).outcome.ok());

    uint32_t hits = 0;
    for (uint64_t i = 0; i < 4; ++i) {
        if (p.contains(i)) ++hits;
    }
    return hits;
}

void test_attention_beats_lru() {
    std::printf("[SECTION] attention salience recall vs LRU control\n");
    const uint32_t lru = hot_hits(PolicyKind::Lru);
    const uint32_t h2o = hot_hits(PolicyKind::H2o);
    const uint32_t hyb = hot_hits(PolicyKind::HybridSalience);
    const uint32_t snap = hot_hits(PolicyKind::SnapKv);

    CHECK(lru == 0);
    CHECK(h2o > lru);
    CHECK(hyb > lru);
    CHECK(snap > lru);
    CHECK(h2o == 4);
}

// -----------------------------------------------------------------------------
// 4. Frequency and recency are monotone in their policy scores.
// -----------------------------------------------------------------------------
void test_monotonicity() {
    std::printf("[SECTION] frequency / recency monotonicity\n");
    {
        PolicyConfig c = base_cfg();
        c.kind = PolicyKind::Lfu;
        CachePolicy p(c);
        TokenMeta a = mk(1, 0, 0.0, 0.0, 100);
        a.frequency = 5;
        TokenMeta b = mk(2, 0, 0.0, 0.0, 100);
        b.frequency = 1;
        CHECK(p.insert(a).ok());
        CHECK(p.insert(b).ok());
        double sa = 0.0, sb = 0.0;
        CHECK(p.score_of(1, sa).ok());
        CHECK(p.score_of(2, sb).ok());
        CHECK(sa > sb);
        for (int i = 0; i < 6; ++i) CHECK(p.touch(2, 0, 0.0).ok());
        CHECK(p.score_of(2, sb).ok());
        CHECK(sb > sa);
    }
    {
        PolicyConfig c = base_cfg();
        c.kind = PolicyKind::Lru;
        CachePolicy p(c);
        TokenMeta a = mk(1, 0, 0.0, 0.0, 100);
        a.last_access = 10;
        TokenMeta b = mk(2, 0, 0.0, 0.0, 100);
        b.last_access = 2;
        CHECK(p.insert(a).ok());
        CHECK(p.insert(b).ok());
        double sa = 0.0, sb = 0.0;
        CHECK(p.score_of(1, sa).ok());
        CHECK(p.score_of(2, sb).ok());
        CHECK(sa > sb);
        CHECK(p.touch(2, 20, 0.0).ok());
        CHECK(p.score_of(2, sb).ok());
        CHECK(sb > sa);
    }
    {
        PolicyConfig c = base_cfg();
        c.kind = PolicyKind::HybridSalience;
        c.w_attention = 1.0;
        c.w_recency = 1.0;
        c.w_frequency = 1.0;
        c.w_importance = 1.0;
        CachePolicy p(c);
        TokenMeta a = mk(1, 0, 1.0, 0.5, 100);
        a.last_access = 5;
        a.frequency = 3;
        TokenMeta b = mk(2, 0, 1.0, 0.5, 100);
        b.last_access = 5;
        b.frequency = 1;
        CHECK(p.insert(a).ok());
        CHECK(p.insert(b).ok());
        double sa = 0.0, sb = 0.0;
        CHECK(p.score_of(1, sa).ok());
        CHECK(p.score_of(2, sb).ok());
        CHECK(sa > sb); // higher frequency, all else equal
        TokenMeta d = mk(3, 0, 1.0, 0.5, 100);
        d.last_access = 9;
        d.frequency = 1;
        CHECK(p.insert(d).ok());
        double sd = 0.0;
        CHECK(p.score_of(2, sb).ok()); // recompute under the shared normalization
        CHECK(p.score_of(3, sd).ok());
        CHECK(sd > sb); // higher recency, all else equal
    }
}

// -----------------------------------------------------------------------------
// 5. Spill records round-trip metadata and keep a stable hash identity.
// -----------------------------------------------------------------------------
void test_spill_restore() {
    std::printf("[SECTION] spill / restore metadata identity\n");
    PolicyConfig c = base_cfg();
    c.entry_budget = 2;

    CachePolicy p(c);
    std::vector<TokenMeta> originals;
    for (uint64_t i = 0; i < 4; ++i) {
        TokenMeta m = mk(i, static_cast<uint32_t>(i),
                         1.0 + static_cast<double>(i), 0.1 * static_cast<double>(i), 1000);
        m.last_access = i;
        originals.push_back(m);
        CHECK(p.insert(m).ok());
    }

    const auto r = p.evict(0);
    CHECK(r.outcome.ok());
    CHECK(r.evicted == 2);
    CHECK(p.spill_count() == 2);
    const std::string idx = p.spill_index_sha256();
    CHECK(idx.size() == 64);

    PolicyConfig big = base_cfg();
    big.entry_budget = 100;
    CachePolicy q(big);
    for (uint64_t id : r.evicted_ids) {
        SpillRecord rec;
        CHECK(p.spill_lookup(id, rec).ok());
        CHECK(rec.sha256.size() == 64);
        CHECK(q.restore(rec, 100).ok());
        TokenMeta got;
        CHECK(q.get(id, got));
        const TokenMeta & orig = originals[static_cast<size_t>(id)];
        CHECK(got.attention == orig.attention);
        CHECK(got.importance == orig.importance);
        CHECK(got.frequency == orig.frequency);
        CHECK(got.block_id == orig.block_id);
        CHECK(got.bytes == orig.bytes);
        CHECK(got.last_access == 100);
    }

    // Identical operation sequences yield an identical spill identity.
    CachePolicy p2(c);
    for (const TokenMeta & m : originals) CHECK(p2.insert(m).ok());
    CHECK(p2.evict(0).outcome.ok());
    CHECK(p2.spill_index_sha256() == idx);

    // restore(token_id) consumes the cold record on success.
    PolicyConfig one = base_cfg();
    one.entry_budget = 1;
    CachePolicy z(one);
    CHECK(z.insert(mk(7, 0, 1.0, 0.0, 10)).ok());
    CHECK(z.insert(mk(8, 0, 2.0, 0.0, 10)).ok());
    const auto rz = z.evict(0);
    CHECK(rz.evicted == 1);
    const uint64_t sid = rz.evicted_ids.front();
    const size_t before = z.spill_count();
    CHECK(z.restore(sid, 50).ok());
    CHECK(z.spill_count() == before - 1);
    CHECK(z.restore(sid, 50).code == PolicyCode::NotFound);
}

// -----------------------------------------------------------------------------
// 6. Determinism plus tamper and sensitivity checks.
// -----------------------------------------------------------------------------
void test_determinism_tamper() {
    std::printf("[SECTION] determinism / tamper\n");
    auto build = []() {
        PolicyConfig c = base_cfg();
        c.entry_budget = 3;
        CachePolicy p(c);
        for (uint64_t i = 0; i < 6; ++i) {
            TokenMeta m = mk(i, static_cast<uint32_t>(i % 2),
                             static_cast<double>(i) * 0.5, 0.1 * static_cast<double>(i), 512);
            m.last_access = i;
            CHECK(p.insert(m).ok());
        }
        CHECK(p.evict(7).outcome.ok());
        return p;
    };

    CachePolicy a = build();
    CachePolicy b = build();
    CHECK(a.trace_json() == b.trace_json());
    CHECK(a.trace_sha256() == b.trace_sha256());
    CHECK(a.receipt_json() == b.receipt_json());

    uint64_t spilled = std::numeric_limits<uint64_t>::max();
    SpillRecord rec;
    for (uint64_t i = 0; i < 6; ++i) {
        SpillRecord tmp;
        if (a.spill_lookup(i, tmp).ok()) {
            spilled = i;
            rec = tmp;
            break;
        }
    }
    CHECK(spilled != std::numeric_limits<uint64_t>::max());

    SpillRecord tampered = rec;
    tampered.attention += 1.0;
    CHECK(a.restore(tampered, 0).code == PolicyCode::Tamper);

    SpillRecord bad_sha = rec;
    bad_sha.sha256[0] = (bad_sha.sha256[0] == '0') ? '1' : '0';
    CHECK(a.restore(bad_sha, 0).code == PolicyCode::Tamper);

    uint64_t resident = std::numeric_limits<uint64_t>::max();
    for (uint64_t i = 0; i < 6; ++i) {
        if (a.contains(i)) {
            resident = i;
            break;
        }
    }
    CHECK(resident != std::numeric_limits<uint64_t>::max());
    const std::string before = a.trace_sha256();
    CHECK(a.touch(resident, 100, 1.0).ok());
    CHECK(a.trace_sha256() != before);
}

// -----------------------------------------------------------------------------
// 7. Typed guards: invalid / non-finite / over-budget / duplicate / tamper.
// -----------------------------------------------------------------------------
void test_typed_guards() {
    std::printf("[SECTION] typed guards (NODATA / RED)\n");
    PolicyConfig c = base_cfg();
    CachePolicy p(c);

    CHECK(p.insert(mk(1, 0, 0.0, 0.0, 0)).code == PolicyCode::InvalidArgument);
    const Outcome nan_attn = p.insert(mk(2, 0, std::nan(""), 0.0, 100));
    CHECK(nan_attn.code == PolicyCode::NonFinite);
    CHECK(nan_attn.reason == "NODATA:non-finite");
    CHECK(p.insert(mk(3, 0, 0.0, std::numeric_limits<double>::infinity(), 100)).code ==
          PolicyCode::NonFinite);
    CHECK(p.insert(mk(4, 0, 0.0, 2.0, 100)).code == PolicyCode::InvalidArgument);
    CHECK(p.insert(mk(5, 0, 0.0, 0.0, 100)).ok());
    CHECK(p.insert(mk(5, 0, 0.0, 0.0, 100)).code == PolicyCode::Duplicate);
    CHECK(p.touch(999, 0, 0.0).code == PolicyCode::NotFound);
    CHECK(p.touch(5, 0, -1.0).code == PolicyCode::InvalidArgument);
    CHECK(p.touch(5, 0, std::nan("")).code == PolicyCode::NonFinite);

    SpillRecord empty;
    CHECK(p.restore(empty, 0).code == PolicyCode::Tamper);
    CHECK(p.restore(uint64_t(999), 0).code == PolicyCode::NotFound);

    PolicyConfig bad = base_cfg();
    bad.entry_budget = 0;
    CachePolicy q(bad);
    CHECK(!q.config_status().ok());
    CHECK(q.config_status().code == PolicyCode::InvalidArgument);
    CHECK(q.insert(mk(1, 0, 0.0, 0.0)).code == q.config_status().code);
    CHECK(q.evict(0).outcome.code == q.config_status().code);

    PolicyConfig nonfinite = base_cfg();
    nonfinite.w_attention = std::numeric_limits<double>::quiet_NaN();
    CachePolicy q2(nonfinite);
    CHECK(q2.config_status().code == PolicyCode::NonFinite);

    PolicyConfig ob = base_cfg();
    ob.entry_budget = 1;
    CachePolicy q3(ob);
    TokenMeta pa = mk(1, 0, 0.0, 0.0, 100);
    pa.pinned = true;
    TokenMeta pb = mk(2, 0, 0.0, 0.0, 100);
    pb.anchor = true;
    CHECK(q3.insert(pa).ok());
    CHECK(q3.insert(pb).ok());
    const auto r = q3.evict(0);
    CHECK(r.outcome.code == PolicyCode::OverBudget);
    CHECK(r.outcome.reason == "RED:overbudget");
    CHECK(q3.contains(1));
    CHECK(q3.contains(2));
    CHECK(q3.evicted_total() == 0);
}

// -----------------------------------------------------------------------------
// 8. Diversity quota defers a block, and starvation later bypasses it.
// -----------------------------------------------------------------------------
void test_diversity_starvation() {
    std::printf("[SECTION] diversity / starvation guard\n");
    PolicyConfig c = base_cfg();
    c.kind = PolicyKind::Lru;
    c.entry_budget = 4;
    c.diversity_quota = 1;
    c.starvation_rounds = 1;

    CachePolicy p(c);
    for (uint64_t i = 0; i < 6; ++i) {
        TokenMeta m = mk(10 + i, 0, 0.0, 0.0, 100);
        m.last_access = i + 1;
        CHECK(p.insert(m).ok());
    }
    TokenMeta m20 = mk(20, 1, 0.0, 0.0, 100);
    m20.last_access = 100;
    TokenMeta m21 = mk(21, 1, 0.0, 0.0, 100);
    m21.last_access = 101;
    CHECK(p.insert(m20).ok());
    CHECK(p.insert(m21).ok());

    const auto r1 = p.evict(0);
    CHECK(r1.outcome.ok());
    CHECK(r1.evicted == 4);
    CHECK(r1.diversity_deferred > 0);

    TokenMeta m16 = mk(16, 0, 0.0, 0.0, 100);
    m16.last_access = 7;
    TokenMeta m22 = mk(22, 1, 0.0, 0.0, 100);
    m22.last_access = 200;
    CHECK(p.insert(m16).ok());
    CHECK(p.insert(m22).ok());

    const auto r2 = p.evict(0);
    CHECK(r2.outcome.ok());
    CHECK(r2.starvation_forced >= 1);
}

} // namespace

int main() {
    std::printf("R145 cache_policy synthetic test suite\n");
    test_sha256_vectors();
    test_pinned_retention();
    test_sink_retention();
    test_attention_beats_lru();
    test_monotonicity();
    test_spill_restore();
    test_determinism_tamper();
    test_typed_guards();
    test_diversity_starvation();
    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
