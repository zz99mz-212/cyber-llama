// Standalone C++17 unit test suite for cyber_llama::kv_session
// (KV session isolation / shared-prefix fork / append-only rollback metadata).
// Zero external test framework dependencies.

#include "cyber_llama/kv_session_isolator.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using cyber_llama::kv_session::AppendReceipt;
using cyber_llama::kv_session::EvictReceipt;
using cyber_llama::kv_session::ForkReceipt;
using cyber_llama::kv_session::IsolatorCode;
using cyber_llama::kv_session::IsolatorConfig;
using cyber_llama::kv_session::IsolatorOutcome;
using cyber_llama::kv_session::KvBlockRecord;
using cyber_llama::kv_session::KvSessionIsolator;
using cyber_llama::kv_session::OwnerKey;
using cyber_llama::kv_session::QuotaReport;
using cyber_llama::kv_session::ReadReceipt;
using cyber_llama::kv_session::RollbackReceipt;
using cyber_llama::kv_session::RollbackRecordView;
using cyber_llama::kv_session::SessionView;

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

OwnerKey K(const char * tenant, const char * session) {
    OwnerKey k;
    k.tenant  = tenant;
    k.session = session;
    return k;
}

bool data_is(const std::vector<uint8_t> & data, const char * expected) {
    const size_t n = std::strlen(expected);
    return data.size() == n && (n == 0 || std::memcmp(data.data(), expected, n) == 0);
}

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

// -----------------------------------------------------------------------------
// 1. Two sessions share an identical prefix, then diverge without leaks.
// -----------------------------------------------------------------------------
void test_shared_prefix_then_diverge() {
    std::printf("[SECTION] shared prefix -> divergence -> cross-session leak denial\n");

    IsolatorConfig cfg;
    KvSessionIsolator iso(cfg);
    const OwnerKey a = K("tenant-a", "sess-a");
    const OwnerKey b = K("tenant-a", "sess-b");

    CHECK(iso.open_session(a).ok());

    const char * parts[4] = {"alpha", "beta", "gamma", "delta"};
    uint64_t ids[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        const AppendReceipt r = iso.append(a, parts[i], std::strlen(parts[i]));
        CHECK(r.outcome.ok());
        ids[i] = r.block_id;
    }
    CHECK(iso.unique_block_bytes() == 19u);

    const std::string p4 = iso.prefix_hash(a, 4);
    CHECK(!p4.empty());

    const ForkReceipt fork = iso.fork_shared_prefix(a, b, 4);
    CHECK(fork.outcome.ok());
    CHECK(fork.shared_blocks == 4u);
    CHECK(fork.shared_bytes == 19u);
    CHECK(fork.prefix_hash == p4);
    CHECK(fork.parent_token != fork.child_token);
    CHECK(fork.prefix_hash == iso.prefix_hash(b, 4));

    SessionView vb;
    CHECK(iso.session_view(b, vb));
    CHECK(vb.ownership_token == fork.child_token);
    CHECK(vb.inherited_blocks == 4u);
    CHECK(vb.charged_bytes == 0u); // inherited prefix is free for the child
    CHECK(vb.visible_bytes == 19u);

    const cyber_llama::kv_session::PrefixReadReceipt pre = iso.read_prefix(b, 4);
    CHECK(pre.outcome.ok());
    CHECK(pre.blocks == 4u);
    CHECK(pre.bytes == 19u);
    CHECK(pre.prefix_hash == p4);
    CHECK(data_is(pre.data, "alphabetagammadelta"));

    const AppendReceipt b_tail = iso.append(b, "echo", 4);
    CHECK(b_tail.outcome.ok());
    const AppendReceipt a_tail = iso.append(a, "zeta", 4);
    CHECK(a_tail.outcome.ok());
    CHECK(b_tail.block_id != a_tail.block_id);

    // Cross-session reads are denied and counted; no data is returned.
    const ReadReceipt leak_a = iso.read_block(a, b_tail.block_id);
    CHECK(leak_a.outcome.code == IsolatorCode::Unauthorized);
    CHECK(leak_a.outcome.reason == "RED:cross-session-read");
    CHECK(leak_a.data.empty());
    CHECK(iso.stats().leak_attempts == 1u);

    const ReadReceipt leak_b = iso.read_block(b, a_tail.block_id);
    CHECK(leak_b.outcome.code == IsolatorCode::Unauthorized);
    CHECK(iso.stats().leak_attempts == 2u);

    // Shared blocks remain readable by both.
    const ReadReceipt shared_b = iso.read_block(b, ids[1]);
    CHECK(shared_b.outcome.ok());
    CHECK(data_is(shared_b.data, "beta"));

    SessionView va;
    CHECK(iso.session_view(a, va));
    CHECK(va.block_ids.size() == 5u);
    CHECK(vb.block_ids.size() == 4u); // view captured before B's tail append
    CHECK(iso.session_view(b, vb));
    CHECK(vb.block_ids.size() == 5u);
    CHECK(va.charged_bytes == 23u);
    CHECK(vb.charged_bytes == 4u);
    CHECK(iso.unique_block_bytes() == 27u);
    CHECK(iso.verify_store().ok());
}

// -----------------------------------------------------------------------------
// 2. An unauthorized session cannot read or restore another session's block.
// -----------------------------------------------------------------------------
void test_unauthorized_read_and_restore() {
    std::printf("[SECTION] unauthorized read/restore of foreign blocks\n");

    KvSessionIsolator iso;
    const OwnerKey a = K("tenant-a", "sess-a");
    const OwnerKey b = K("tenant-a", "sess-b");
    CHECK(iso.open_session(a).ok());
    CHECK(iso.open_session(b).ok());

    const AppendReceipt secret = iso.append(a, "secret", 6);
    CHECK(secret.outcome.ok());

    const ReadReceipt foreign_read = iso.read_block(b, secret.block_id);
    CHECK(foreign_read.outcome.reason == "RED:cross-session-read");
    CHECK(iso.stats().leak_attempts == 1u);

    const std::string p1 = iso.prefix_hash(a, 1);
    const RollbackReceipt drop_a = iso.rollback(a, 0, "drop-secret");
    CHECK(drop_a.outcome.ok());

    RollbackRecordView desc;
    CHECK(iso.rollback_descriptor(drop_a.descriptor_seq, desc));
    CHECK(desc.owner == "tenant-a/sess-a");
    CHECK(desc.from_blocks == 1u);
    CHECK(desc.to_blocks == 0u);
    CHECK(desc.from_prefix_hash == p1);
    CHECK(desc.to_prefix_hash == iso.prefix_hash(a, 0));

    // B cannot restore A's descriptor (metadata is cross-session protected).
    const RollbackReceipt foreign_restore = iso.restore_rollback_descriptor(b, drop_a.descriptor_seq);
    CHECK(foreign_restore.outcome.code == IsolatorCode::Unauthorized);
    CHECK(foreign_restore.outcome.reason == "RED:cross-session-restore");
    CHECK(iso.stats().leak_attempts == 2u);
    SessionView vb;
    CHECK(iso.session_view(b, vb));
    CHECK(vb.block_ids.empty()); // failed restore left B untouched

    // B can restore its own descriptor: rollback never deleted the block.
    const AppendReceipt own = iso.append(b, "own", 3);
    CHECK(own.outcome.ok());
    const RollbackReceipt drop_b = iso.rollback(b, 0, "drop-own");
    CHECK(drop_b.outcome.ok());

    KvBlockRecord rec;
    CHECK(iso.block_view(own.block_id, rec));
    CHECK(rec.visible_refs == 0u); // released by rollback, bytes retained
    CHECK(!rec.retired);

    const RollbackReceipt restore_b = iso.restore_rollback_descriptor(b, drop_b.descriptor_seq);
    CHECK(restore_b.outcome.ok());
    CHECK(restore_b.descriptor_seq != drop_b.descriptor_seq);
    CHECK(iso.stats().restores == 1u);

    const ReadReceipt back = iso.read_block(b, own.block_id);
    CHECK(back.outcome.ok());
    CHECK(data_is(back.data, "own"));
    CHECK(iso.verify_rollback_chain().ok());
}

// -----------------------------------------------------------------------------
// 3. Fork/rollback hash identity and append-only retention.
// -----------------------------------------------------------------------------
void test_fork_rollback_hash_identity() {
    std::printf("[SECTION] fork/rollback hash identity + append-only retention\n");

    KvSessionIsolator iso;
    const OwnerKey a = K("t", "a");
    const OwnerKey b = K("t", "b");
    CHECK(iso.open_session(a).ok());

    const char * parts[3] = {"one", "two", "three"};
    uint64_t first_id = 0;
    for (int i = 0; i < 3; ++i) {
        const AppendReceipt r = iso.append(a, parts[i], std::strlen(parts[i]));
        CHECK(r.outcome.ok());
        if (i == 0) {
            first_id = r.block_id;
        }
    }
    const uint64_t unique_before = iso.unique_block_bytes();
    CHECK(unique_before == 11u);

    const std::string p3 = iso.prefix_hash(a, 3);
    const std::string p1 = iso.prefix_hash(a, 1);

    const ForkReceipt fork = iso.fork_shared_prefix(a, b, 3);
    CHECK(fork.outcome.ok());
    CHECK(fork.prefix_hash == p3);

    const RollbackReceipt rb = iso.rollback(a, 1, "trim-to-one");
    CHECK(rb.outcome.ok());
    CHECK(rb.prefix_hash == p1);

    // The child's shared prefix is untouched by the parent's rollback.
    CHECK(iso.prefix_hash(b, 3) == p3);
    CHECK(iso.prefix_hash(a, 1) == p1);
    CHECK(iso.prefix_hash(b, 1) == p1);

    RollbackRecordView desc;
    CHECK(iso.rollback_descriptor(rb.descriptor_seq, desc));
    CHECK(desc.from_prefix_hash == p3);
    CHECK(desc.to_prefix_hash == p1);

    // Rollback retains bytes and blocks (never deletes).
    CHECK(iso.unique_block_bytes() == unique_before);
    KvBlockRecord rec;
    CHECK(iso.block_view(first_id, rec));
    CHECK(!rec.retired);
    CHECK(iso.verify_rollback_chain().ok());
    CHECK(iso.verify_journal_chain().ok());

    // Re-appending identical content dedups back onto the retained block, so
    // the prefix hash identity is reproduced exactly.
    CHECK(iso.rollback(a, 0, "trim-to-zero").outcome.ok());
    const AppendReceipt again = iso.append(a, "one", 3);
    CHECK(again.outcome.ok());
    CHECK(again.dedup_reused);
    CHECK(again.block_id == first_id);
    CHECK(iso.prefix_hash(a, 1) == p1);
}

// -----------------------------------------------------------------------------
// 4. Quota, byte budget and deterministic eviction bounds.
// -----------------------------------------------------------------------------
void test_quota_and_eviction_bounds() {
    std::printf("[SECTION] quota rejection + deterministic unreferenced eviction\n");

    IsolatorConfig cfg;
    cfg.global_budget_bytes         = 64;
    cfg.default_session_quota_bytes = 16;
    KvSessionIsolator iso(cfg);

    const OwnerKey a = K("t", "a");
    const OwnerKey b = K("t", "b");
    CHECK(iso.open_session(a).ok());

    const AppendReceipt a1 = iso.append(a, "AAAAAAAA", 8);
    CHECK(a1.outcome.ok());
    const AppendReceipt a2 = iso.append(a, "BBBBBBBB", 8);
    CHECK(a2.outcome.ok());

    const AppendReceipt over = iso.append(a, "C", 1);
    CHECK(over.outcome.code == IsolatorCode::QuotaExceeded);
    CHECK(over.outcome.reason == "RED:session-quota");
    CHECK(iso.stats().quota_rejections == 1u);

    SessionView va;
    CHECK(iso.session_view(a, va));
    CHECK(va.block_ids.size() == 2u); // rejected append left no partial state

    CHECK(iso.rollback(a, 0, "release").outcome.ok());
    CHECK(iso.unique_block_bytes() == 16u); // retained, not deleted

    const QuotaReport qr = iso.session_quota_report(a);
    CHECK(qr.outcome.ok());
    CHECK(qr.charged_bytes == 0u);
    CHECK(qr.quota_bytes == 16u);
    CHECK(qr.headroom_bytes == 16u);

    CHECK(iso.open_session(b).ok());
    const AppendReceipt b1 = iso.append(b, "DDDDDDDD", 8);
    CHECK(b1.outcome.ok());
    CHECK(iso.unique_block_bytes() == 24u);

    // Target 0 evicts every unreferenced block, oldest touch first; B's visible
    // block is pinned and must survive.
    const EvictReceipt ev1 = iso.evict_unreferenced(0);
    // Target 0 is unreachable while B's block is pinned: bounded eviction is
    // typed RED rather than pretending the target was met.
    CHECK(ev1.outcome.code == IsolatorCode::BudgetExceeded);
    CHECK(ev1.outcome.reason == "RED:global-budget");
    CHECK(ev1.evicted_blocks == 2u);
    CHECK(ev1.reclaimed_bytes == 16u);
    CHECK(ev1.evicted_ids.size() == 2u);
    CHECK(ev1.evicted_ids[0] == a1.block_id);
    CHECK(ev1.evicted_ids[1] == a2.block_id);
    CHECK(iso.unique_block_bytes() == 8u);

    KvBlockRecord rec;
    CHECK(iso.block_view(a1.block_id, rec));
    CHECK(rec.retired);
    CHECK(iso.block_view(b1.block_id, rec));
    CHECK(!rec.retired && rec.visible_refs == 1u);

    const AppendReceipt b2 = iso.append(b, "EEEEEEEE", 8);
    CHECK(b2.outcome.ok());
    const AppendReceipt b3 = iso.append(b, "F", 1);
    CHECK(b3.outcome.code == IsolatorCode::QuotaExceeded);

    CHECK(iso.close_session(b).ok());
    const EvictReceipt under = iso.evict_unreferenced_to_budget();
    CHECK(under.outcome.ok());
    CHECK(under.evicted_blocks == 0u); // already within the global budget

    const EvictReceipt ev2 = iso.evict_unreferenced(0);
    CHECK(ev2.outcome.ok());
    CHECK(ev2.evicted_blocks == 2u);
    CHECK(ev2.evicted_ids.size() == 2u);
    CHECK(ev2.evicted_ids[0] == b1.block_id);
    CHECK(ev2.evicted_ids[1] == b2.block_id);
    CHECK(iso.unique_block_bytes() == 0u);

    // Global budget rejection: rebuild to the budget, then fail closed.
    const OwnerKey c = K("t", "c");
    CHECK(iso.open_session(c, 1024).ok()); // quota high enough to expose budget
    for (int i = 0; i < 8; ++i) {
        char payload[16];
        std::snprintf(payload, sizeof(payload), "blk%05u", static_cast<unsigned>(i));
        CHECK(iso.append(c, payload, 8).outcome.ok());
    }
    const AppendReceipt budget = iso.append(c, "X", 1);
    CHECK(budget.outcome.code == IsolatorCode::BudgetExceeded);
    CHECK(budget.outcome.reason == "RED:global-budget");
    CHECK(iso.stats().budget_rejections == 1u);
}

// -----------------------------------------------------------------------------
// 5. Duplicate sessions, capacity, content collision, tamper detection.
// -----------------------------------------------------------------------------
void test_duplicate_collision_tamper() {
    std::printf("[SECTION] duplicate/capacity/collision/tamper\n");

    IsolatorConfig cfg;
    cfg.max_sessions = 2;
    KvSessionIsolator iso(cfg);
    const OwnerKey a = K("t", "a");
    const OwnerKey b = K("t", "b");
    const OwnerKey c = K("t", "c");

    CHECK(iso.open_session(a).ok());
    CHECK(iso.open_session(b).ok());

    const IsolatorOutcome cap = iso.open_session(c);
    CHECK(cap.code == IsolatorCode::Capacity);
    CHECK(cap.reason == "RED:session-capacity");

    const IsolatorOutcome dup = iso.open_session(a);
    CHECK(dup.code == IsolatorCode::Conflict);
    CHECK(dup.reason == "RED:duplicate-session");

    const AppendReceipt same_a = iso.append(a, "same", 4);
    CHECK(same_a.outcome.ok());
    const AppendReceipt same_b = iso.append(b, "same", 4);
    CHECK(same_b.outcome.ok());
    CHECK(same_b.dedup_reused);
    CHECK(same_b.block_id == same_a.block_id);
    CHECK(iso.unique_block_bytes() == 4u);
    CHECK(iso.stats().dedup_hits == 1u);

    KvBlockRecord rec;
    CHECK(iso.block_view(same_a.block_id, rec));
    CHECK(rec.visible_refs == 2u);
    CHECK(rec.shared);

    const AppendReceipt other = iso.append(a, "other", 5);
    CHECK(other.outcome.ok());
    CHECK(iso.force_hash_collision_for_test(other.content_hash, same_a.block_id));

    const AppendReceipt collide = iso.append(b, "other", 5);
    CHECK(collide.outcome.code == IsolatorCode::Collision);
    CHECK(collide.outcome.reason == "RED:content-hash-collision");
    CHECK(iso.stats().collisions == 1u);

    CHECK(iso.mutate_block_payload_for_test(same_a.block_id, 0, 0xFFu));
    const ReadReceipt tampered = iso.read_block(a, same_a.block_id);
    CHECK(tampered.outcome.code == IsolatorCode::Tamper);
    CHECK(tampered.outcome.reason == "RED:content-hash-mismatch");
    CHECK(iso.stats().tamper_events >= 1u);
    CHECK(iso.verify_store().code == IsolatorCode::Tamper);
    CHECK(iso.verify_session(a).code == IsolatorCode::Tamper);
}

// -----------------------------------------------------------------------------
// 6. Determinism: identical scripts produce identical canonical receipts.
// -----------------------------------------------------------------------------
void test_determinism_and_receipt() {
    std::printf("[SECTION] deterministic canonical JSON receipt + SHA-256\n");

    const auto script = [](KvSessionIsolator & iso) {
        const OwnerKey a = K("t", "a");
        const OwnerKey b = K("t", "b");
        iso.open_session(a);
        iso.append(a, "x", 1);
        iso.append(a, "y", 1);
        iso.fork_shared_prefix(a, b, 1);
        iso.append(b, "z", 1);
        iso.rollback(a, 1, "trim");
    };

    KvSessionIsolator iso1;
    KvSessionIsolator iso2;
    script(iso1);
    script(iso2);

    const std::string json1 = iso1.canonical_receipt_json();
    const std::string json2 = iso2.canonical_receipt_json();
    CHECK(json1 == json2);
    CHECK(!json1.empty());
    CHECK(json1.front() == '{');
    CHECK(json1.back() == '}');
    CHECK(json1.find(' ') == std::string::npos);
    CHECK(json1.rfind("{\"blocks\":[", 0) == 0u);
    CHECK(contains(json1, "\"schema\":\"cyber-llama.kv-session-isolator.receipt.v1\""));

    const std::string sha1 = iso1.receipt_sha256();
    const std::string sha2 = iso2.receipt_sha256();
    CHECK(sha1 == sha2);
    CHECK(sha1.size() == 64u);
    CHECK(sha1 == KvSessionIsolator::sha256_hex(json1.data(), json1.size()));

    // Canonical order of the top-level object keys.
    const size_t pb  = json1.find("\"blocks\"");
    const size_t pc  = json1.find("\"config\"");
    const size_t pj  = json1.find("\"journal\"");
    const size_t pr  = json1.find("\"rollbacks\"");
    const size_t ps  = json1.find("\"schema\"");
    const size_t pss = json1.find("\"sessions\"");
    const size_t pst = json1.find("\"stats\"");
    const size_t pt  = json1.find("\"totals\"");
    CHECK(pb < pc && pc < pj && pj < pr && pr < ps && ps < pss && pss < pst && pst < pt);

    CHECK(iso1.verify_journal_chain().ok());
    CHECK(iso1.verify_rollback_chain().ok());

    // A different operation order must change the receipt.
    KvSessionIsolator iso3;
    const OwnerKey a = K("t", "a");
    iso3.open_session(a);
    iso3.append(a, "y", 1);
    iso3.append(a, "x", 1);
    CHECK(iso3.receipt_sha256() != sha1);
}

// -----------------------------------------------------------------------------
// 7. Matched control: no-sharing baseline copies the prefix.
// -----------------------------------------------------------------------------
void test_matched_no_sharing_control() {
    std::printf("[SECTION] matched control: shared fork vs no-sharing baseline\n");

    const OwnerKey a = K("t", "a");
    const OwnerKey b = K("t", "b");
    const char * parts[4] = {"p0p0p0p0", "p1p1p1p1", "p2p2p2p2", "p3p3p3p3"};

    const auto fill = [&](KvSessionIsolator & iso, bool share) {
        iso.open_session(a);
        for (const char * p : parts) {
            iso.append(a, p, 8);
        }
        if (share) {
            iso.fork_shared_prefix(a, b, 4);
        } else {
            iso.open_session(b);
            for (const char * p : parts) {
                iso.append(b, p, 8);
            }
        }
        iso.append(b, "t0t0t0t0", 8);
        iso.append(b, "t1t1t1t1", 8);
    };

    IsolatorConfig shared_cfg; // dedup on
    IsolatorConfig base_cfg;
    base_cfg.dedup_identical_blocks = false; // no implicit sharing either

    KvSessionIsolator shared(shared_cfg);
    KvSessionIsolator baseline(base_cfg);
    fill(shared, true);
    fill(baseline, false);

    CHECK(shared.unique_block_bytes() == 48u);   // 4 prefix + 2 tails
    CHECK(baseline.unique_block_bytes() == 80u); // 4 + 4 copies + 2 tails
    CHECK(shared.unique_block_bytes() < baseline.unique_block_bytes());

    const auto rs = shared.read_prefix(b, 6);
    const auto rb = baseline.read_prefix(b, 6);
    CHECK(rs.outcome.ok());
    CHECK(rb.outcome.ok());
    CHECK(rs.data == rb.data);
    CHECK(data_is(rs.data, "p0p0p0p0p1p1p1p1p2p2p2p2p3p3p3p3t0t0t0t0t1t1t1t1"));

    SessionView vs;
    SessionView vb;
    CHECK(shared.session_view(b, vs));
    CHECK(baseline.session_view(b, vb));
    CHECK(vs.charged_bytes == 16u);   // only the diverging tail is charged
    CHECK(vb.charged_bytes == 48u);   // prefix copies are charged
    CHECK(vs.visible_bytes == vb.visible_bytes);
}

// -----------------------------------------------------------------------------
// 8. Cancellation and close semantics.
// -----------------------------------------------------------------------------
void test_cancel_and_close() {
    std::printf("[SECTION] cancellation + session close\n");

    KvSessionIsolator iso;
    const OwnerKey a = K("t", "a");
    CHECK(iso.open_session(a).ok());
    const AppendReceipt r = iso.append(a, "abc", 3);
    CHECK(r.outcome.ok());

    CHECK(iso.cancel_session(a).ok());
    CHECK(iso.cancel_session(a).ok()); // idempotent, no duplicate journal entry
    CHECK(iso.stats().session_cancels == 1u);

    AppendReceipt after_cancel = iso.append(a, "x", 1);
    CHECK(after_cancel.outcome.code == IsolatorCode::Cancelled);
    CHECK(after_cancel.outcome.reason == "NODATA:session-cancelled");
    const ReadReceipt read_cancelled = iso.read_block(a, r.block_id);
    CHECK(read_cancelled.outcome.code == IsolatorCode::Cancelled);

    CHECK(iso.close_session(a).ok());
    CHECK(iso.stats().sessions_closed == 1u);

    after_cancel = iso.append(a, "x", 1);
    CHECK(after_cancel.outcome.code == IsolatorCode::Closed);
    CHECK(after_cancel.outcome.reason == "NODATA:session-closed");
    const ReadReceipt read_closed = iso.read_block(a, r.block_id);
    CHECK(read_closed.outcome.code == IsolatorCode::Closed);
    CHECK(iso.close_session(a).code == IsolatorCode::Closed);

    // Blocks are retained after close; refs are released for eviction.
    CHECK(iso.unique_block_bytes() == 3u);
    KvBlockRecord rec;
    CHECK(iso.block_view(r.block_id, rec));
    CHECK(rec.visible_refs == 0u);
    CHECK(!rec.retired);
    CHECK(iso.evict_unreferenced(0).reclaimed_bytes == 3u);
}

// -----------------------------------------------------------------------------
// 9. Ownership tokens, empty payload, typed edge cases, SHA vector.
// -----------------------------------------------------------------------------
void test_tokens_and_edges() {
    std::printf("[SECTION] ownership tokens + empty payload + typed edges\n");

    // FIPS 180-4 known-answer vector.
    CHECK(KvSessionIsolator::sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(KvSessionIsolator::sha256_hex(nullptr, 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    IsolatorConfig cfg;
    KvSessionIsolator iso_a(cfg);
    KvSessionIsolator iso_b(cfg);
    const OwnerKey a = K("tenant", "one");
    const OwnerKey b = K("tenant", "two");
    CHECK(iso_a.open_session(a).ok());
    CHECK(iso_a.open_session(b).ok());
    CHECK(iso_b.open_session(a).ok());

    SessionView va, vb, va2;
    CHECK(iso_a.session_view(a, va));
    CHECK(iso_a.session_view(b, vb));
    CHECK(iso_b.session_view(a, va2));
    CHECK(va.ownership_token == va2.ownership_token); // deterministic per key+salt
    CHECK(va.ownership_token != vb.ownership_token);

    IsolatorConfig other_salt;
    other_salt.ownership_salt = cfg.ownership_salt ^ 0x1u;
    KvSessionIsolator iso_c(other_salt);
    CHECK(iso_c.open_session(a).ok());
    SessionView vc;
    CHECK(iso_c.session_view(a, vc));
    CHECK(vc.ownership_token != va.ownership_token);

    // Empty payload is a valid zero-byte block.
    const AppendReceipt empty = iso_a.append(a, nullptr, 0);
    CHECK(empty.outcome.ok());
    CHECK(empty.content_hash ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    KvBlockRecord rec;
    CHECK(iso_a.block_view(empty.block_id, rec));
    CHECK(rec.bytes == 0u);
    const ReadReceipt empty_read = iso_a.read_block(a, empty.block_id);
    CHECK(empty_read.outcome.ok());
    CHECK(empty_read.data.empty());

    const AppendReceipt null_payload = iso_a.append(a, nullptr, 1);
    CHECK(null_payload.outcome.code == IsolatorCode::InvalidArgument);

    // Typed absence cases.
    CHECK(iso_a.read_block(K("t", "missing"), empty.block_id).outcome.code ==
          IsolatorCode::NotFound);
    CHECK(iso_a.prefix_hash(K("t", "missing"), 0).empty());
    CHECK(iso_a.prefix_hash(a, 2).empty());
    CHECK(iso_a.read_prefix(a, 2).outcome.code == IsolatorCode::InvalidArgument);
    CHECK(iso_a.rollback(a, 2, "ahead").outcome.code == IsolatorCode::InvalidArgument);
    CHECK(iso_a.rollback(a, 0, "").outcome.code == IsolatorCode::InvalidArgument);
    CHECK(iso_a.restore_rollback_descriptor(a, 999).outcome.code == IsolatorCode::NotFound);

    const OwnerKey bad = K("", "x");
    CHECK(iso_a.open_session(bad).code == IsolatorCode::InvalidArgument);
    const OwnerKey slash = K("t/x", "y");
    CHECK(iso_a.open_session(slash).code == IsolatorCode::InvalidArgument);

    // Zero-block fork is legal and shares nothing.
    const ForkReceipt empty_fork = iso_a.fork_shared_prefix(a, K("tenant", "three"), 0);
    CHECK(empty_fork.outcome.ok());
    CHECK(empty_fork.shared_blocks == 0u);
    CHECK(empty_fork.shared_bytes == 0u);
}

} // namespace

int main() {
    std::printf("== kv_session_isolator test suite ==\n");
    test_shared_prefix_then_diverge();
    test_unauthorized_read_and_restore();
    test_fork_rollback_hash_identity();
    test_quota_and_eviction_bounds();
    test_duplicate_collision_tamper();
    test_determinism_and_receipt();
    test_matched_no_sharing_control();
    test_cancel_and_close();
    test_tokens_and_edges();
    std::printf("== %d passed, %d failed ==\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
