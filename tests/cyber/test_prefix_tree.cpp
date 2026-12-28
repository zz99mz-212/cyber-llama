// Standalone C++17 unit test for the deterministic prompt / KV prefix tree.
// Zero external test framework dependencies.
//
// Everything is synthetic and deterministic. The structure is a classical CPU
// radix tree: no quantum claim of any kind.

#include "cyber_llama/prefix_tree.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)

using namespace cyber_llama::prefix;

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

bool is_lower_hex(const std::string & s) {
    if (s.empty()) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

template <typename T> bool vec_eq(const std::vector<T> & a, const std::vector<T> & b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

OwnerKey owner(const char * tenant, const char * session) {
    OwnerKey o;
    o.tenant  = tenant;
    o.session = session;
    return o;
}

std::vector<int32_t> range(int32_t start, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = start + static_cast<int32_t>(i);
    }
    return v;
}

std::vector<int32_t> concat(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> v;
    for (const auto & p : parts) {
        v.insert(v.end(), p.begin(), p.end());
    }
    return v;
}

MatchResult lookup_vec(PromptPrefixTree & tree, uint64_t session, const std::vector<int32_t> & tokens) {
    return tree.lookup(session, tokens.data(), tokens.size());
}

PrefixOutcome insert_vec(PromptPrefixTree &           tree,
                         uint64_t                     session,
                         const std::vector<int32_t> & tokens,
                         InsertResult *               out = nullptr) {
    return tree.insert(session, tokens.data(), tokens.size(), out);
}

// -----------------------------------------------------------------------------
// 1. Typed outcomes
// -----------------------------------------------------------------------------

void test_status_reasons() {
    struct Case {
        PrefixCode   code;
        const char * want;
    };

    const Case cases[] = {
        { PrefixCode::Ok,                     "OK"                           },
        { PrefixCode::NotFound,               "NODATA:not-found"             },
        { PrefixCode::EmptyPrefix,            "NODATA:empty-prefix"          },
        { PrefixCode::SessionClosed,          "NODATA:session-closed"        },
        { PrefixCode::SessionCancelled,       "NODATA:session-cancelled"     },
        { PrefixCode::InvalidArgument,        "RED:invalid-argument"         },
        { PrefixCode::InvalidOwner,           "RED:invalid-owner"            },
        { PrefixCode::DuplicateSession,       "RED:duplicate-session"        },
        { PrefixCode::SessionCapacity,        "RED:session-capacity"         },
        { PrefixCode::QuotaExceeded,          "RED:quota-exceeded"           },
        { PrefixCode::NodeBudget,             "RED:node-budget"              },
        { PrefixCode::ByteBudget,             "RED:byte-budget"              },
        { PrefixCode::MaxDepth,               "RED:max-depth"                },
        { PrefixCode::Oversize,               "RED:oversize"                 },
        { PrefixCode::HashCollision,          "RED:hash-collision"           },
        { PrefixCode::Tamper,                 "RED:tamper"                   },
        { PrefixCode::CrossSessionLeak,       "RED:cross-session-leak"       },
        { PrefixCode::NotEvictable,           "RED:not-evictable"            },
        { PrefixCode::FaultInjectionDisabled, "RED:fault-injection-disabled" },
    };
    for (const Case & c : cases) {
        CHECK(std::string(prefix_code_reason(c.code)) == std::string(c.want));
    }
    CHECK(prefix_code_ok(PrefixCode::Ok));
    CHECK(!prefix_code_ok(PrefixCode::NotFound));
    CHECK(!prefix_code_ok(PrefixCode::CrossSessionLeak));
    CHECK(prefix_outcome(PrefixCode::ByteBudget).reason == "RED:byte-budget");
    CHECK(prefix_outcome(PrefixCode::EmptyPrefix).reason == "NODATA:empty-prefix");
    CHECK(prefix_verify_reason(PrefixVerify::Match) == std::string("match"));
    CHECK(prefix_verify_reason(PrefixVerify::Collision) == std::string("hash-collision"));
}

// -----------------------------------------------------------------------------
// 2. Owner keys
// -----------------------------------------------------------------------------

void test_owner_keys() {
    const OwnerKey a = owner("tenant-a", "session-1");
    CHECK(a.valid());
    CHECK(a.canonical() == "tenant-a/session-1");

    CHECK(!owner("", "s").valid());
    CHECK(!owner("t", "").valid());
    CHECK(!owner("t/x", "s").valid());
    CHECK(!owner("t", "s/x").valid());
    CHECK(owner(std::string(128, 'a').c_str(), "s").valid());
    CHECK(!owner(std::string(129, 'a').c_str(), "s").valid());

    const OwnerKey b = owner("tenant-a", "session-2");
    CHECK(a == owner("tenant-a", "session-1"));
    CHECK(!(a == b));
    CHECK(a < b);
    CHECK(!(b < a));
}

// -----------------------------------------------------------------------------
// 3. SHA-256 known answers
// -----------------------------------------------------------------------------

void test_sha256_vectors() {
    auto hex_of = [](const char * s) {
        return prefix_sha256_hex(reinterpret_cast<const uint8_t *>(s), std::strlen(s));
    };
    CHECK(hex_of("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(hex_of("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(hex_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // Null with zero length must behave like the empty message.
    CHECK(prefix_sha256_hex(nullptr, 0) == hex_of(""));

    // Every padding boundary must be self-consistent and 32 bytes wide.
    for (size_t n : { size_t(0), size_t(1), size_t(55), size_t(56), size_t(57), size_t(63), size_t(64), size_t(65),
                      size_t(127), size_t(128) }) {
        const std::vector<uint8_t> data(n, static_cast<uint8_t>(n));
        const ChunkDigest          d = prefix_sha256(data.data(), data.size());
        CHECK(is_lower_hex(prefix_digest_hex(d)));
        CHECK(prefix_digest_hex(d).size() == 64);
    }
}

// -----------------------------------------------------------------------------
// 4. Chunk digests
// -----------------------------------------------------------------------------

void test_chunk_digests() {
    const std::vector<int32_t> a = range(1, 8);
    const std::vector<int32_t> b = range(1, 9);
    const std::vector<int32_t> c = { 8, 7, 6, 5, 4, 3, 2, 1 };

    const ChunkDigest da1 = prefix_chunk_digest(a.data(), a.size());
    const ChunkDigest da2 = prefix_chunk_digest(a.data(), a.size());
    CHECK(da1 == da2);
    CHECK(prefix_digest_hex(da1) == prefix_chunk_hash_hex(a.data(), a.size()));

    // Length prefix: [1..8] vs [1..9] differ even though one extends the other.
    CHECK(da1 != prefix_chunk_digest(b.data(), b.size()));
    // Order matters.
    CHECK(da1 != prefix_chunk_digest(c.data(), c.size()));
    // Zero token vs empty chunk.
    const int32_t zero = 0;
    CHECK(prefix_chunk_digest(&zero, 1) != prefix_chunk_digest(nullptr, 0));
    // Invalid null pointer with a non-zero length is the zero digest, never a read.
    CHECK(prefix_chunk_digest(nullptr, 5) == ChunkDigest{});

    // A chunk boundary changes identity: [0..7] and [8..15] are different blocks.
    const std::vector<int32_t> p  = range(0, 16);
    const ChunkDigest          c0 = prefix_chunk_digest(p.data(), 8);
    const ChunkDigest          c1 = prefix_chunk_digest(p.data() + 8, 8);
    CHECK(c0 != c1);
}

// -----------------------------------------------------------------------------
// 5. Verification classifier truth table
// -----------------------------------------------------------------------------

void test_classifier() {
    const std::vector<int32_t> a  = range(0, 4);
    const std::vector<int32_t> b  = range(100, 4);
    const ChunkDigest          da = prefix_chunk_digest(a.data(), a.size());
    const ChunkDigest          db = prefix_chunk_digest(b.data(), b.size());

    CHECK(prefix_classify_chunk(da, da, da, true) == PrefixVerify::Match);
    // Stored bytes no longer match their own recorded key.
    CHECK(prefix_classify_chunk(da, db, da, true) == PrefixVerify::DigestMismatch);
    // The index key does not identify the requested content.
    CHECK(prefix_classify_chunk(da, da, db, true) == PrefixVerify::DigestMismatch);
    CHECK(prefix_classify_chunk(da, db, db, false) == PrefixVerify::DigestMismatch);
    // Same key, different bytes, stored bytes are not the requested ones.
    CHECK(prefix_classify_chunk(da, db, da, false) == PrefixVerify::TokenMismatch);
    // Same key and same computed digest but different bytes: the collision row.
    CHECK(prefix_classify_chunk(da, da, da, false) == PrefixVerify::Collision);
}

// -----------------------------------------------------------------------------
// 6. Invalid inputs and session lifecycle errors
// -----------------------------------------------------------------------------

void test_invalid_inputs() {
    TreeConfig cfg;
    cfg.chunk_tokens = 4;
    PromptPrefixTree tree(cfg);

    uint64_t a = 0;
    CHECK(tree.open_session(owner("t", "a"), 0, a).ok());

    const std::vector<int32_t> v = range(0, 4);
    InsertResult               out;
    CHECK(tree.insert(a, nullptr, 0, &out).code == PrefixCode::EmptyPrefix);
    CHECK(out.outcome.code == PrefixCode::EmptyPrefix);
    CHECK(tree.insert(a, nullptr, 5, &out).code == PrefixCode::InvalidArgument);
    CHECK(tree.insert(a, v.data(), kPrefixMaxTokens + 1, &out).code == PrefixCode::Oversize);
    CHECK(tree.lookup(a, nullptr, 0).outcome.code == PrefixCode::EmptyPrefix);
    CHECK(tree.lookup(a, nullptr, 3).outcome.code == PrefixCode::InvalidArgument);
    CHECK(tree.lookup(a, v.data(), kPrefixMaxTokens + 1).outcome.code == PrefixCode::Oversize);
    CHECK(tree.lookup(9999, v.data(), v.size()).outcome.code == PrefixCode::NotFound);
    CHECK(tree.clear(9999).code == PrefixCode::NotFound);
    CHECK(tree.close_session(9999).code == PrefixCode::NotFound);

    // Owner validation and duplicate open owners.
    uint64_t dup = 0;
    CHECK(tree.open_session(owner("t", "a"), 0, dup).code == PrefixCode::DuplicateSession);
    CHECK(tree.open_session(owner("", "x"), 0, dup).code == PrefixCode::InvalidOwner);

    // Invalid configuration fails closed at every entry point.
    TreeConfig bad;
    bad.chunk_tokens = 0;
    CHECK(!prefix_tree_config_valid(bad).ok());
    PromptPrefixTree bad_tree(bad);
    CHECK(!bad_tree.config_status().ok());
    CHECK(bad_tree.open_session(owner("t", "z"), 0, dup).code == PrefixCode::InvalidArgument);
    CHECK(bad_tree.insert(a, v.data(), v.size()).code == PrefixCode::InvalidArgument);
    CHECK(bad_tree.lookup(a, v.data(), v.size()).outcome.code == PrefixCode::InvalidArgument);

    // Closed / cancelled sessions are typed absence, not silent success.
    CHECK(tree.close_session(a).ok());
    CHECK(tree.insert(a, v.data(), v.size()).code == PrefixCode::SessionClosed);
    CHECK(tree.lookup(a, v.data(), v.size()).outcome.code == PrefixCode::SessionClosed);
    CHECK(tree.close_session(a).code == PrefixCode::SessionClosed);

    uint64_t b = 0;
    CHECK(tree.open_session(owner("t", "b"), 0, b).ok());
    CHECK(tree.cancel_session(b).ok());
    CHECK(tree.insert(b, v.data(), v.size()).code == PrefixCode::SessionCancelled);
    CHECK(tree.cancel_session(b).code == PrefixCode::SessionCancelled);

    // A closed owner may be reopened.
    CHECK(tree.open_session(owner("t", "a"), 0, dup).ok());
}

// -----------------------------------------------------------------------------
// 7. Common-prefix sharing and divergent suffixes
// -----------------------------------------------------------------------------

void test_common_prefix_sharing() {
    TreeConfig cfg;
    cfg.chunk_tokens = 4;
    cfg.max_nodes    = 64;
    PromptPrefixTree tree(cfg);

    uint64_t a = 0;
    uint64_t b = 0;
    CHECK(tree.open_session(owner("tenant", "a"), 0, a).ok());
    CHECK(tree.open_session(owner("tenant", "b"), 0, b).ok());

    const std::vector<int32_t> common = range(0, 12);  // 3 chunks
    const std::vector<int32_t> s1     = range(100, 4);
    const std::vector<int32_t> s2     = range(200, 4);
    const std::vector<int32_t> p1     = concat({ common, s1 });
    const std::vector<int32_t> p2     = concat({ common, s2 });

    InsertResult ra;
    CHECK(insert_vec(tree, a, p1, &ra).ok());
    CHECK(ra.chunks == 4);
    CHECK(ra.created_nodes == 4);
    CHECK(ra.shared_nodes == 0);
    CHECK(ra.node_ids.size() == 4);

    InsertResult rb;
    CHECK(insert_vec(tree, b, p2, &rb).ok());
    CHECK(rb.chunks == 4);
    CHECK(rb.created_nodes == 1);
    CHECK(rb.shared_nodes == 3);
    CHECK(rb.node_ids.size() == 4);

    // One copy of each shared chunk, not one per session.
    TreeStats st = tree.stats();
    CHECK(st.live_nodes == 5);
    CHECK(st.nodes_created == 5);
    CHECK(st.chunks_shared == 3);
    CHECK(st.live_bytes == 5ull * (128ull + 16ull));

    // The shared nodes carry both references.
    NodeView nv;
    CHECK(tree.node_view(a, ra.node_ids[0], nv).ok());
    CHECK(nv.refcount == 2);
    CHECK(tree.node_view(b, ra.node_ids[0], nv).ok());
    CHECK(nv.refcount == 2);
    // The suffix nodes are distinct objects.
    CHECK(ra.node_ids[3] != rb.node_ids[3]);
    CHECK(tree.node_view(a, ra.node_ids[3], nv).ok());
    CHECK(nv.refcount == 1);

    std::vector<int32_t> got;
    CHECK(tree.chunk_tokens(b, rb.node_ids[3], got).ok());
    CHECK(vec_eq(got, s2));
    CHECK(tree.chunk_tokens(b, ra.node_ids[3], got).code == PrefixCode::CrossSessionLeak);
    CHECK(tree.stats().leak_denials == 1);

    // Longest shared prefix: full prompt for b, common part when truncated.
    MatchResult m = lookup_vec(tree, b, p2);
    CHECK(m.outcome.ok());
    CHECK(m.complete);
    CHECK(m.matched_chunks == 4);
    CHECK(m.matched_tokens == 16);
    CHECK(!m.blocked_by_isolation);

    m = lookup_vec(tree, b, common);
    CHECK(m.outcome.ok());
    CHECK(m.complete);
    CHECK(m.matched_chunks == 3);
    CHECK(m.matched_tokens == 12);

    // Block granularity: 6 shared tokens with chunk=4 reuse exactly 4.
    const std::vector<int32_t> six = range(0, 6);
    m                              = lookup_vec(tree, b, six);
    CHECK(m.matched_tokens == 4);
    CHECK(!m.complete);

    // Hit / miss and reuse counters.
    CHECK(tree.stats().hits == 3);
    CHECK(tree.stats().misses == 0);
    CHECK(tree.stats().tokens_reused == 16 + 12 + 4);
}

void test_divergent_suffix_isolation() {
    TreeConfig cfg;
    cfg.chunk_tokens = 4;
    PromptPrefixTree tree(cfg);

    uint64_t a = 0;
    uint64_t b = 0;
    CHECK(tree.open_session(owner("tenant", "a"), 0, a).ok());
    CHECK(tree.open_session(owner("tenant", "b"), 0, b).ok());

    const std::vector<int32_t> common = range(0, 8);  // 2 chunks
    const std::vector<int32_t> sa     = range(50, 8);
    const std::vector<int32_t> sb     = range(90, 8);
    const std::vector<int32_t> pa     = concat({ common, sa });
    const std::vector<int32_t> pb     = concat({ common, sb });

    InsertResult ra;
    InsertResult rb;
    CHECK(insert_vec(tree, a, pa, &ra).ok());
    CHECK(insert_vec(tree, b, pb, &rb).ok());

    // a looking up b's prompt stops at the shared prefix, never enters b's tail.
    const MatchResult m = lookup_vec(tree, a, pb);
    CHECK(m.outcome.ok());
    CHECK(!m.complete);
    CHECK(m.matched_chunks == 2);
    CHECK(m.matched_tokens == 8);
    CHECK(m.blocked_by_isolation);
    CHECK(m.node_ids.size() == 2);
    CHECK(m.node_ids[0] == ra.node_ids[0]);
    CHECK(m.node_ids[1] == ra.node_ids[1]);

    std::vector<int32_t> got;
    CHECK(tree.chunk_tokens(a, ra.node_ids[2], got).ok());
    CHECK(vec_eq(got, range(50, 4)));
    CHECK(tree.chunk_tokens(a, rb.node_ids[2], got).code == PrefixCode::CrossSessionLeak);
}

// -----------------------------------------------------------------------------
// 8. Cross-session isolation and explicit forks
// -----------------------------------------------------------------------------

void test_cross_session_and_fork() {
    TreeConfig cfg;
    cfg.chunk_tokens = 4;
    PromptPrefixTree tree(cfg);

    uint64_t a = 0;
    CHECK(tree.open_session(owner("tenant", "a"), 0, a).ok());
    const std::vector<int32_t> secret = range(1000, 8);
    InsertResult               ra;
    CHECK(insert_vec(tree, a, secret, &ra).ok());

    uint64_t b = 0;
    CHECK(tree.open_session(owner("tenant", "b"), 0, b).ok());
    MatchResult m = lookup_vec(tree, b, secret);
    CHECK(m.outcome.ok());
    CHECK(m.matched_chunks == 0);
    CHECK(m.matched_tokens == 0);
    CHECK(m.blocked_by_isolation);
    CHECK(m.node_ids.empty());
    CHECK(tree.stats().isolation_blocks == 1);

    std::vector<int32_t> got;
    CHECK(tree.chunk_tokens(b, ra.node_ids[0], got).code == PrefixCode::CrossSessionLeak);
    CHECK(tree.stats().leak_denials == 1);

    // Explicit fork grants the prefix by reference.
    const ForkReceipt fr = tree.fork_session(a, owner("tenant", "c"), 0);
    CHECK(fr.outcome.ok());
    CHECK(fr.parent_session == a);
    CHECK(fr.child_session != 0);
    CHECK(fr.shared_chunks == 2);
    CHECK(fr.parent_tokens == 8);
    CHECK(fr.shared_bytes == 2ull * (128ull + 16ull));
    CHECK(fr.generation == 1);
    CHECK(fr.parent_token != fr.child_token);
    CHECK(is_lower_hex(fr.prefix_hash));

    SnapshotView snap;
    CHECK(tree.snapshot(fr.child_session, snap).ok());
    CHECK(snap.open);
    CHECK(snap.forked_from == a);
    CHECK(snap.generation == 1);
    CHECK(snap.chunks == 2);
    CHECK(snap.tokens == 8);
    CHECK(snap.prefix_hash == fr.prefix_hash);
    CHECK(snap.node_ids == ra.node_ids);

    m = lookup_vec(tree, fr.child_session, secret);
    CHECK(m.complete);
    CHECK(m.matched_tokens == 8);

    NodeView nv;
    CHECK(tree.node_view(fr.child_session, ra.node_ids[0], nv).ok());
    CHECK(nv.refcount == 2);  // a + fork child, still not b
    CHECK(tree.node_view(b, ra.node_ids[0], nv).code == PrefixCode::CrossSessionLeak);

    // Charging follows ownership: the child inherits without being charged.
    SessionView sv;
    CHECK(tree.session_view(fr.child_session, sv).ok());
    CHECK(sv.charged_bytes == 0);
    CHECK(tree.session_view(a, sv).ok());
    CHECK(sv.charged_bytes == 2ull * (128ull + 16ull));

    // Fork of a fork grows the generation chain.
    const ForkReceipt fr2 = tree.fork_session(fr.child_session, owner("tenant", "d"), 0);
    CHECK(fr2.outcome.ok());
    CHECK(fr2.generation == 2);
    CHECK(tree.snapshot(fr2.child_session, snap).ok());
    CHECK(snap.forked_from == fr.child_session);
}

void test_sharing_disabled() {
    TreeConfig cfg;
    cfg.chunk_tokens                    = 4;
    cfg.allow_content_addressed_sharing = false;
    PromptPrefixTree tree(cfg);

    uint64_t a = 0;
    uint64_t b = 0;
    CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
    CHECK(tree.open_session(owner("t", "b"), 0, b).ok());

    const std::vector<int32_t> p = range(0, 8);
    CHECK(insert_vec(tree, a, p).ok());
    CHECK(insert_vec(tree, b, p).code == PrefixCode::CrossSessionLeak);
    CHECK(tree.stats().leak_denials == 1);

    // A fork is the sanctioned sharing path.
    const ForkReceipt fr = tree.fork_session(a, owner("t", "c"), 0);
    CHECK(fr.outcome.ok());
    CHECK(insert_vec(tree, fr.child_session, p).ok());
}

// -----------------------------------------------------------------------------
// 9. Bounds, budgets and quotas
// -----------------------------------------------------------------------------

void test_bounds_and_quota() {
    const std::vector<int32_t> p3 = range(0, 12);  // 3 chunks at chunk=4

    {
        TreeConfig cfg;
        cfg.chunk_tokens = 4;
        cfg.max_depth    = 2;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        CHECK(insert_vec(tree, a, p3).code == PrefixCode::MaxDepth);
        CHECK(tree.stats().live_nodes == 0);
    }
    {
        TreeConfig cfg;
        cfg.chunk_tokens = 4;
        cfg.max_nodes    = 2;
        cfg.auto_evict   = false;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        CHECK(insert_vec(tree, a, p3).code == PrefixCode::NodeBudget);
        CHECK(tree.stats().live_nodes == 0);  // atomic: no partial insert
    }
    {
        TreeConfig cfg;
        cfg.chunk_tokens = 4;
        cfg.max_nodes    = 64;
        cfg.max_bytes    = 2ull * (128ull + 16ull) - 1ull;
        cfg.auto_evict   = false;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        CHECK(insert_vec(tree, a, p3).code == PrefixCode::ByteBudget);
        CHECK(tree.stats().live_bytes == 0);
    }
    {
        // Auto-eviction reclaims unreferenced leaves before failing.
        TreeConfig cfg;
        cfg.chunk_tokens = 4;
        cfg.max_nodes    = 2;
        cfg.auto_evict   = true;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        CHECK(insert_vec(tree, a, range(0, 8)).ok());
        CHECK(tree.close_session(a).ok());
        uint64_t b = 0;
        CHECK(tree.open_session(owner("t", "b"), 0, b).ok());
        CHECK(insert_vec(tree, b, range(100, 8)).ok());
        const TreeStats st = tree.stats();
        CHECK(st.live_nodes == 2);
        CHECK(st.nodes_evicted == 2);
    }
    {
        TreeConfig cfg;
        cfg.chunk_tokens = 4;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        CHECK(tree.open_session(owner("t", "a"), 100, a).ok());
        CHECK(insert_vec(tree, a, range(0, 4)).code == PrefixCode::QuotaExceeded);
        CHECK(tree.stats().live_nodes == 0);
    }
    {
        TreeConfig cfg;
        cfg.max_sessions = 1;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        uint64_t         b = 0;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        CHECK(tree.open_session(owner("t", "b"), 0, b).code == PrefixCode::SessionCapacity);
    }
}

// -----------------------------------------------------------------------------
// 10. Eviction: pinned, referenced, LRU and priority
// -----------------------------------------------------------------------------

void test_eviction_pinned_and_referenced() {
    TreeConfig cfg;
    cfg.chunk_tokens = 2;
    cfg.max_nodes    = 64;
    cfg.auto_evict   = false;
    PromptPrefixTree tree(cfg);

    uint64_t a = 0;
    CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
    InsertResult ra;
    CHECK(insert_vec(tree, a, range(0, 8), &ra).ok());  // 4 chunks
    CHECK(tree.stats().live_nodes == 4);

    // Referenced nodes are never evicted.
    EvictResult er = tree.evict_all_unpinned();
    CHECK(er.evicted_nodes == 0);
    CHECK(er.outcome.code == PrefixCode::NotEvictable);
    CHECK(tree.stats().live_nodes == 4);

    // Pin a middle node, then release the session.
    CHECK(tree.pin(a, ra.node_ids[1], true).ok());
    CHECK(tree.stats().pinned_nodes == 1);
    CHECK(tree.close_session(a).ok());

    er = tree.evict_all_unpinned();
    CHECK(er.evicted_nodes == 2);         // the two leaves below the pin
    CHECK(er.outcome.code == PrefixCode::NotEvictable);
    CHECK(tree.stats().live_nodes == 2);  // pinned node + its ancestor
    CHECK(tree.stats().pinned_nodes == 1);
    CHECK(std::find(er.evicted_ids.begin(), er.evicted_ids.end(), ra.node_ids[1]) == er.evicted_ids.end());
    CHECK(tree.canonical_state().find("node id=" + std::to_string(ra.node_ids[1]) + " ") != std::string::npos);

    // Unpin while still referenced, then release and evict everything.
    TreeConfig       cfg2 = cfg;
    PromptPrefixTree tree2(cfg2);
    uint64_t         b = 0;
    CHECK(tree2.open_session(owner("t", "b"), 0, b).ok());
    InsertResult rb;
    CHECK(insert_vec(tree2, b, range(0, 8), &rb).ok());
    CHECK(tree2.pin(b, rb.node_ids[0], true).ok());
    CHECK(tree2.evict_all_unpinned().evicted_nodes == 0);
    CHECK(tree2.pin(b, rb.node_ids[0], false).ok());
    CHECK(tree2.clear(b).ok());
    er = tree2.evict_all_unpinned();
    CHECK(er.outcome.ok());
    CHECK(er.evicted_nodes == 4);
    CHECK(tree2.stats().live_nodes == 0);
    CHECK(tree2.stats().live_bytes == 0);
}

void test_lru_and_priority_order() {
    // LRU: node 2 is touched last and survives; 1, 3, 4 leave oldest first.
    {
        TreeConfig cfg;
        cfg.chunk_tokens = 2;
        cfg.auto_evict   = false;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        for (int i = 0; i < 4; ++i) {
            CHECK(insert_vec(tree, a, range(10 * i, 2)).ok());
        }
        CHECK(tree.stats().live_nodes == 4);
        CHECK(insert_vec(tree, a, range(10, 2)).ok());  // touch node 2
        CHECK(tree.clear(a).ok());
        const EvictResult er = tree.evict(0, 0, EvictionPolicy::Lru);
        CHECK(er.evicted_nodes == 4);
        CHECK(er.outcome.ok());
        CHECK(er.evicted_ids.size() == 4);
        CHECK(er.evicted_ids[0] == 1);
        CHECK(er.evicted_ids[1] == 3);
        CHECK(er.evicted_ids[2] == 4);
        CHECK(er.evicted_ids[3] == 2);
        CHECK(tree.stats().live_nodes == 0);
    }
    // Priority: lowest priority leaves first, LRU breaks ties.
    {
        TreeConfig cfg;
        cfg.chunk_tokens = 2;
        cfg.auto_evict   = false;
        cfg.eviction     = EvictionPolicy::Priority;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        const uint32_t prio[4] = { 5, 1, 3, 2 };
        for (int i = 0; i < 4; ++i) {
            InsertResult r;
            CHECK(insert_vec(tree, a, range(10 * i, 2), &r).ok());
            CHECK(tree.set_priority(a, r.node_ids[0], prio[i]).ok());
        }
        CHECK(tree.clear(a).ok());
        const EvictResult er = tree.evict(0, 0, EvictionPolicy::Priority);
        CHECK(er.evicted_nodes == 4);
        CHECK(er.evicted_ids.size() == 4);
        CHECK(er.evicted_ids[0] == 2);  // priority 1
        CHECK(er.evicted_ids[1] == 4);  // priority 2
        CHECK(er.evicted_ids[2] == 3);  // priority 3
        CHECK(er.evicted_ids[3] == 1);  // priority 5
    }
}

// -----------------------------------------------------------------------------
// 11. Determinism, canonical digest and receipt
// -----------------------------------------------------------------------------

std::string scripted_digest(uint32_t chunk_tokens) {
    TreeConfig cfg;
    cfg.chunk_tokens = chunk_tokens;
    PromptPrefixTree tree(cfg);

    uint64_t a = 0;
    uint64_t b = 0;
    CHECK(tree.open_session(owner("tenant", "a"), 0, a).ok());
    CHECK(tree.open_session(owner("tenant", "b"), 0, b).ok());

    const std::vector<int32_t> common = range(0, 24);
    InsertResult               ra;
    CHECK(insert_vec(tree, a, concat({ common, range(100, 8) }), &ra).ok());
    CHECK(insert_vec(tree, b, concat({ common, range(200, 8) })).ok());
    CHECK(lookup_vec(tree, b, common).complete);
    const ForkReceipt fr = tree.fork_session(a, owner("tenant", "c"), 0);
    CHECK(fr.outcome.ok());
    CHECK(lookup_vec(tree, fr.child_session, common).complete);
    CHECK(tree.pin(a, ra.node_ids[0], true).ok());
    return tree.canonical_digest();
}

void test_determinism_and_receipt() {
    const std::string d1 = scripted_digest(8);
    const std::string d2 = scripted_digest(8);
    CHECK(d1 == d2);
    CHECK(is_lower_hex(d1));
    CHECK(d1.size() == 64);
    CHECK(scripted_digest(4) != d1);  // chunking is part of the identity

    TreeConfig cfg;
    cfg.chunk_tokens = 4;
    PromptPrefixTree tree(cfg);
    uint64_t         a = 0;
    CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
    CHECK(insert_vec(tree, a, range(0, 8)).ok());
    CHECK(lookup_vec(tree, a, range(0, 8)).complete);

    const std::string state = tree.canonical_state();
    CHECK(state.find("prefix-tree v1\n") == 0);
    CHECK(tree.canonical_digest() == prefix_sha256_hex(reinterpret_cast<const uint8_t *>(state.data()), state.size()));

    const TreeReceipt r1 = tree.receipt();
    const TreeReceipt r2 = tree.receipt();
    CHECK(r1.nodes == tree.stats().live_nodes);
    CHECK(r1.bytes == tree.stats().live_bytes);
    CHECK(r1.sessions == 1);
    CHECK(r1.hits == 1);
    CHECK(r1.misses == 0);
    const std::string c1 = prefix_receipt_canonical(r1);
    const std::string c2 = prefix_receipt_canonical(r2);
    CHECK(c1 == c2);
    CHECK(starts_with(c1, "bytes="));
    CHECK(c1.find(" digest=") != std::string::npos);
    CHECK(c1.find(' ') != std::string::npos);
    CHECK(c1.find('\n') == std::string::npos);
    CHECK(c1.find(" sessions=") != std::string::npos);
}

// -----------------------------------------------------------------------------
// 12. Matched no-cache control on synthetic prefill reuse
// -----------------------------------------------------------------------------

void test_prefill_reuse_control() {
    TreeConfig cfg;
    cfg.chunk_tokens = 4;
    PromptPrefixTree tree(cfg);

    uint64_t a       = 0;
    uint64_t control = 0;
    CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
    CHECK(tree.open_session(owner("t", "control"), 0, control).ok());

    const std::vector<int32_t> prompt  = range(0, 40);
    const std::vector<int32_t> variant = concat({ prompt, range(500, 9) });

    InsertResult ra;
    CHECK(insert_vec(tree, a, prompt, &ra).ok());

    const MatchResult hot = lookup_vec(tree, a, prompt);
    CHECK(hot.complete);
    CHECK(hot.matched_tokens == 40);

    // Matched no-cache control: a session that neither inserted nor forked.
    const MatchResult cold = lookup_vec(tree, control, prompt);
    CHECK(cold.outcome.ok());
    CHECK(cold.matched_tokens == 0);
    CHECK(cold.blocked_by_isolation);

    const uint32_t prefill_with_cache = static_cast<uint32_t>(prompt.size()) - hot.matched_tokens;
    const uint32_t prefill_no_cache   = static_cast<uint32_t>(prompt.size()) - cold.matched_tokens;
    CHECK(prefill_with_cache == 0);
    CHECK(prefill_no_cache == 40);
    CHECK(prefill_with_cache < prefill_no_cache);

    // Before extending, the variant reuses the 40-token prompt and must
    // compute only the 9-token suffix.
    const MatchResult pre = lookup_vec(tree, a, variant);
    CHECK(pre.outcome.ok());
    CHECK(!pre.complete);
    CHECK(pre.matched_tokens == 40);
    CHECK(static_cast<uint32_t>(variant.size()) - pre.matched_tokens == 9);

    // After extending, the whole 49-token prompt is cached.
    CHECK(insert_vec(tree, a, variant).ok());
    const MatchResult post = lookup_vec(tree, a, variant);
    CHECK(post.complete);
    CHECK(post.matched_tokens == 49);
    CHECK(static_cast<uint32_t>(variant.size()) - post.matched_tokens == 0);

    // Whole-workload accounting: with cache 0 + 9, without 40 + 49.
    uint32_t                                with_cache    = 0;
    uint32_t                                without_cache = 0;
    const std::vector<std::vector<int32_t>> requests      = { prompt, variant };
    const uint32_t                          reuse[]       = { hot.matched_tokens, pre.matched_tokens };
    for (size_t i = 0; i < requests.size(); ++i) {
        with_cache += static_cast<uint32_t>(requests[i].size()) - reuse[i];
        without_cache += static_cast<uint32_t>(requests[i].size());
    }
    CHECK(with_cache == 9);
    CHECK(without_cache == 89);
    CHECK(without_cache - with_cache == 80);
    CHECK(tree.stats().tokens_reused >= 40 + 40 + 49);
}

// -----------------------------------------------------------------------------
// 13. Byte accounting and charge policy
// -----------------------------------------------------------------------------

void test_bytes_and_charge() {
    const std::vector<int32_t> p = range(0, 8);  // 2 chunks at chunk=4
    {
        TreeConfig cfg;
        cfg.chunk_tokens = 4;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        uint64_t         b = 0;
        CHECK(tree.open_session(owner("t", "a"), 1000, a).ok());
        CHECK(tree.open_session(owner("t", "b"), 1000, b).ok());
        InsertResult ra;
        CHECK(insert_vec(tree, a, p, &ra).ok());
        CHECK(ra.charged_bytes == 2ull * (128ull + 16ull));
        CHECK(insert_vec(tree, b, p).ok());

        NodeView nv;
        CHECK(tree.node_view(a, ra.node_ids[0], nv).ok());
        CHECK(nv.bytes == 128ull + 16ull);
        CHECK(nv.tokens == 4);
        CHECK(nv.depth == 1);
        CHECK(nv.parent == 0);
        CHECK(tree.node_view(a, ra.node_ids[1], nv).ok());
        CHECK(nv.depth == 2);
        CHECK(nv.parent == ra.node_ids[0]);

        SessionView sv;
        CHECK(tree.session_view(a, sv).ok());
        CHECK(sv.charged_bytes == 2ull * (128ull + 16ull));
        CHECK(tree.session_view(b, sv).ok());
        CHECK(sv.charged_bytes == 0);  // inherited prefix not charged by default
        CHECK(tree.stats().live_bytes == 2ull * (128ull + 16ull));
    }
    {
        TreeConfig cfg;
        cfg.chunk_tokens            = 4;
        cfg.charge_inherited_prefix = true;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        uint64_t         b = 0;
        CHECK(tree.open_session(owner("t", "a"), 1000, a).ok());
        CHECK(tree.open_session(owner("t", "b"), 1000, b).ok());
        CHECK(insert_vec(tree, a, p).ok());
        CHECK(insert_vec(tree, b, p).ok());
        SessionView sv;
        CHECK(tree.session_view(b, sv).ok());
        CHECK(sv.charged_bytes == 2ull * (128ull + 16ull));
    }
}

// -----------------------------------------------------------------------------
// 14. Fault injection: tamper detection
// -----------------------------------------------------------------------------

void test_fault_injection() {
    const std::vector<int32_t> p = range(0, 8);
    {
        TreeConfig cfg;
        cfg.chunk_tokens = 4;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        InsertResult     ra;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        CHECK(insert_vec(tree, a, p, &ra).ok());
        CHECK(tree.inject_node_mutation(ra.node_ids[0], NodeMutation::FlipStoredToken).code ==
              PrefixCode::FaultInjectionDisabled);
    }
    {
        TreeConfig cfg;
        cfg.chunk_tokens                    = 4;
        cfg.allow_integrity_fault_injection = true;
        PromptPrefixTree tree(cfg);
        uint64_t         a = 0;
        InsertResult     ra;
        CHECK(tree.open_session(owner("t", "a"), 0, a).ok());
        CHECK(insert_vec(tree, a, p, &ra).ok());
        CHECK(tree.verify_integrity(a).ok());

        CHECK(tree.inject_node_mutation(ra.node_ids[0], NodeMutation::FlipStoredToken).ok());
        CHECK(tree.verify_integrity(a).code == PrefixCode::Tamper);
        CHECK(lookup_vec(tree, a, p).outcome.code == PrefixCode::Tamper);
        std::vector<int32_t> got;
        CHECK(tree.chunk_tokens(a, ra.node_ids[0], got).code == PrefixCode::Tamper);
        CHECK(tree.stats().tamper_events >= 3);

        // Foreign digest: the index key no longer identifies the content.
        CHECK(tree.inject_node_mutation(ra.node_ids[0], NodeMutation::ForceForeignDigest).ok());
        CHECK(tree.verify_integrity(a).code == PrefixCode::Tamper);
        CHECK(tree.inject_node_mutation(9999, NodeMutation::FlipStoredToken).code == PrefixCode::NotFound);
    }
}

}  // namespace

int main() {
    test_status_reasons();
    test_owner_keys();
    test_sha256_vectors();
    test_chunk_digests();
    test_classifier();
    test_invalid_inputs();
    test_common_prefix_sharing();
    test_divergent_suffix_isolation();
    test_cross_session_and_fork();
    test_sharing_disabled();
    test_bounds_and_quota();
    test_eviction_pinned_and_referenced();
    test_lru_and_priority_order();
    test_determinism_and_receipt();
    test_prefill_reuse_control();
    test_bytes_and_charge();
    test_fault_injection();

    std::printf("prefix_tree: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
