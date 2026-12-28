// Standalone C++17 unit test suite for cyber_llama::fuzzy_prefix
// (deterministic fuzzy / content-defined KV prefix reuse).
// Zero external test framework dependencies.
//
// All prompts and traces below are synthetic. This is a classical CPU policy
// prototype: no quantum/physical interpretation and no model-quality claim.

#include "cyber_llama/fuzzy_prefix_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::fuzzy_prefix;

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

// Deterministic synthetic token stream (xorshift-mixed, fixed seeds).
std::vector<int32_t> synthetic(uint32_t n, uint32_t seed) {
    std::vector<int32_t> v(n);
    uint64_t x = 0x9E3779B97F4A7C15ull * (uint64_t(seed) + 1);
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBull;
        x ^= x >> 31;
        v[i] = static_cast<int32_t>(1 + (x % 512));
    }
    return v;
}

std::vector<int32_t> with_edits(std::vector<int32_t> v, const std::vector<size_t> & pos,
                               int32_t delta) {
    for (const size_t p : pos) v[p] += delta;
    return v;
}

Owner own(const char * tenant = "tenant-a", const char * rights = "internal",
          uint64_t session = 1) {
    Owner o;
    o.tenant = tenant;
    o.rights = rights;
    o.session = session;
    return o;
}

CacheConfig small_cfg() {
    CacheConfig c;
    c.entry_capacity = 8;
    c.byte_budget = 1ull << 20;
    c.bytes_per_token = 64;
    c.similarity_threshold = 0.5;
    c.similarity_margin = 0.0;
    c.chunking = ChunkingConfig{4, 8, 16};
    return c;
}

std::array<uint8_t, kDigestBytes> digest_of(uint8_t fill) {
    std::array<uint8_t, kDigestBytes> d{};
    d.fill(fill);
    return d;
}

// -----------------------------------------------------------------------------
// 0. SHA-256 known-answer vectors
// -----------------------------------------------------------------------------
void test_sha256_vectors() {
    std::printf("[SECTION] sha256 known-answer vectors\n");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(sha256_hex(m) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    uint8_t d[kDigestBytes];
    sha256_bytes(nullptr, 0, d);
    CHECK(hex_digest(d) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(hex_encode(std::string("A\0z", 3)) == "41007a");
}

// -----------------------------------------------------------------------------
// 1. Content-defined chunking: determinism, local edit, resynchronisation
// -----------------------------------------------------------------------------
void test_content_defined_chunking() {
    std::printf("[SECTION] content-defined chunking\n");
    const ChunkingConfig cfg{8, 16, 32};
    const std::vector<int32_t> base = synthetic(300, 5);

    const ChunkingResult a = content_defined_chunks(base, cfg);
    const ChunkingResult b = content_defined_chunks(base, cfg);
    CHECK(a.ok());
    CHECK(!a.chunks.empty());
    CHECK(a.chunks.size() == b.chunks.size());
    bool det = true;
    for (size_t i = 0; i < a.chunks.size() && i < b.chunks.size(); ++i) {
        det = det && a.chunks[i].digest == b.chunks[i].digest;
        det = det && a.chunks[i].offset == b.chunks[i].offset;
    }
    CHECK(det);
    // Chunks cover the prompt exactly, in order.
    uint32_t sum = 0;
    for (const auto & c : a.chunks) sum += static_cast<uint32_t>(c.tokens.size());
    CHECK(sum == base.size());

    // A local insertion only disturbs the chunk containing it: earlier chunk
    // digests are identical and boundaries resynchronise afterwards.
    std::vector<int32_t> edited = base;
    const std::vector<int32_t> ins{7, 7, 7};
    edited.insert(edited.begin() + 150, ins.begin(), ins.end());
    const ChunkingResult e = content_defined_chunks(edited, cfg);
    CHECK(e.ok());
    CHECK(!e.chunks.empty());
    CHECK(a.chunks.front().digest == e.chunks.front().digest);

    size_t shared_after = 0;
    for (const auto & ec : e.chunks) {
        if (ec.offset < 170) continue;
        for (const auto & ac : a.chunks) {
            if (ac.digest == ec.digest) {
                ++shared_after;
                break;
            }
        }
    }
    CHECK_MSG(shared_after >= 2, "content-defined boundaries must resynchronise");

    // Typed failures.
    CHECK(content_defined_chunks({}, cfg).status == Status::NoData);
    CHECK(content_defined_chunks({}, cfg).reason == "NODATA:empty-prompt");
    ChunkingConfig bad{8, 4, 16};
    CHECK(content_defined_chunks(base, bad).status == Status::Red);
    CHECK(content_defined_chunks(base, bad).reason == "RED:invalid-chunking");
    const std::vector<int32_t> huge(kMaxPromptTokens + 1, 1);
    CHECK(content_defined_chunks(huge, cfg).reason == "RED:oversize");
}

// -----------------------------------------------------------------------------
// 2. Sketches: identical, near-duplicate, unrelated
// -----------------------------------------------------------------------------
void test_sketches() {
    std::printf("[SECTION] minhash / simhash sketches\n");
    const std::vector<int32_t> base = synthetic(96, 7);
    const std::vector<int32_t> near = with_edits(base, {40, 41}, 3);
    const std::vector<int32_t> far = synthetic(96, 99);

    const auto sb = minhash_signature(base);
    const auto sn = minhash_signature(near);
    const auto sf = minhash_signature(far);
    CHECK(minhash_jaccard(sb, sb) == 1.0);
    CHECK(minhash_jaccard(sb, sn) >= 0.5);
    CHECK(minhash_jaccard(sb, sf) <= 0.25);
    CHECK_MSG(minhash_jaccard(sb, sn) > minhash_jaccard(sb, sf),
              "near duplicate must score above unrelated");

    CHECK(hamming64(simhash64(base), simhash64(base)) == 0);
    CHECK(hamming64(simhash64(base), simhash64(near)) <
          hamming64(simhash64(base), simhash64(far)));

    CHECK(verified_common_prefix(base, near) == 40);
    CHECK(verified_common_prefix(base, base) == base.size());
    CHECK(verified_common_prefix({1, 2, 3}, {1, 2, 4}) == 2);

    // Empty stream: no shingles, all-max signature (typed absence, not zero).
    const auto se = minhash_signature({});
    CHECK(se[0] == std::numeric_limits<uint64_t>::max());
    CHECK(simhash64({}) == 0);
}

// -----------------------------------------------------------------------------
// 3. Verification classifier truth table (Collision row included)
// -----------------------------------------------------------------------------
void test_verify_classifier() {
    std::printf("[SECTION] chunk verification classifier truth table\n");
    const auto r = digest_of(0x11);
    const auto s = digest_of(0x22);

    CHECK(classify_chunk_verify(r, r, r, true) == VerifyClass::Match);
    CHECK(classify_chunk_verify(r, r, s, false) == VerifyClass::ContentMismatch);
    // Same key for both sides but the stored content differs: collision.
    CHECK(classify_chunk_verify(r, r, r, false) == VerifyClass::Collision);
    // Stored bytes do not match their own recorded key: tamper.
    CHECK(classify_chunk_verify(r, s, r, true) == VerifyClass::Tamper);
    CHECK(classify_chunk_verify(r, s, s, false) == VerifyClass::Tamper);
    CHECK(std::string(verify_class_name(VerifyClass::Collision)) == "Collision");
}

// -----------------------------------------------------------------------------
// 4. Exact hit, dedupe, bounded state and canonical receipt determinism
// -----------------------------------------------------------------------------
void test_exact_hit_and_determinism() {
    std::printf("[SECTION] exact hit / dedupe / canonical receipt\n");
    const CacheConfig cfg = small_cfg();
    const std::vector<int32_t> block = synthetic(64, 11);

    FuzzyPrefixCache c1(cfg);
    FuzzyPrefixCache c2(cfg);
    const InsertResult i1 = c1.insert(own(), block);
    const InsertResult i2 = c2.insert(own(), block);
    CHECK(i1.ok());
    CHECK(i1.reason == "OK:stored");
    CHECK(i1.entry_id != 0);
    CHECK(i1.entry_id == i2.entry_id);
    CHECK(c1.contains(i1.entry_id));

    const InsertResult dup = c1.insert(own(), block);
    CHECK(dup.reason == "OK:deduped");
    CHECK(dup.entry_id == i1.entry_id);
    CHECK(c1.stats().entries == 1);
    CHECK(c1.stats().dedup_inserts == 1);

    const LookupResult lr = c1.lookup(own(), block);
    CHECK(lr.ok());
    CHECK(lr.reason == "OK:exact-hit");
    CHECK(lr.exact);
    CHECK(lr.verified);
    CHECK(lr.matched_tokens == block.size());
    CHECK(lr.reusable_bytes == block.size() * cfg.bytes_per_token);
    CHECK(c1.stats().exact_hits == 1);

    // Replay the identical operation sequence: identical receipt.
    CHECK(c2.insert(own(), block).reason == "OK:deduped");
    CHECK(c2.lookup(own(), block).reason == "OK:exact-hit");
    CHECK(c1.canonical_digest() == c2.canonical_digest());
    FuzzyPrefixCache c3(cfg);
    c3.insert(own(), synthetic(32, 12));
    CHECK(c3.canonical_digest() != c1.canonical_digest());
    CHECK(c1.canonical_state().rfind("FP-CACHE-1", 0) == 0);

    const EntryView v = c1.entry_view(i1.entry_id);
    CHECK(v.found);
    CHECK(v.tokens == block.size());
    CHECK(v.tenant == "tenant-a");
    CHECK(!v.pinned);
    CHECK(!c1.entry_view(9999).found);
}

// -----------------------------------------------------------------------------
// 5. Fuzzy nomination is verified before reuse (prefix only)
// -----------------------------------------------------------------------------
void test_fuzzy_verified_prefix() {
    std::printf("[SECTION] fuzzy candidate -> verified prefix reuse\n");
    const CacheConfig cfg = small_cfg();
    const std::vector<int32_t> base = synthetic(96, 7);
    const std::vector<int32_t> variant = with_edits(base, {40, 41}, 3);

    FuzzyPrefixCache c(cfg);
    const InsertResult ins = c.insert(own(), base);
    CHECK(ins.ok());

    const LookupResult lr = c.lookup(own(), variant);
    CHECK_MSG(lr.ok(), lr.reason);
    CHECK(lr.reason == "OK:fuzzy-prefix-hit");
    CHECK(lr.verified);
    CHECK(!lr.exact);
    CHECK(lr.nominated);
    CHECK(lr.would_misreuse_unverified);
    CHECK(lr.matched_tokens == 40);
    CHECK(lr.matched_tokens == verified_common_prefix(base, variant));
    CHECK(variant[lr.matched_tokens] != base[lr.matched_tokens]);
    CHECK(lr.reusable_bytes == uint64_t(40) * cfg.bytes_per_token);
    CHECK(lr.entry_id == ins.entry_id);
    CHECK(c.stats().fuzzy_hits == 1);
    CHECK(c.stats().prefix_hits == 1);

    // Exact-match chunk bypasses the sketch path entirely.
    const LookupResult exact = c.lookup(own(), base);
    CHECK(exact.reason == "OK:exact-hit");
    CHECK(exact.similarity == 1.0);

    // Partial-prefix reuse can be disabled: same nomination, no reuse.
    CacheConfig strict = cfg;
    strict.allow_partial_prefix_reuse = false;
    FuzzyPrefixCache cs(strict);
    CHECK(cs.insert(own(), base).ok());
    const LookupResult sr = cs.lookup(own(), variant);
    CHECK(sr.status == Status::Miss);
    CHECK(sr.reason == "MISS:unverified-mismatch");
    CHECK(sr.would_misreuse_unverified);
    CHECK(sr.matched_tokens == 0);
}

// -----------------------------------------------------------------------------
// 6. Low similarity and ambiguous margin are refused
// -----------------------------------------------------------------------------
void test_low_similarity_and_margin() {
    std::printf("[SECTION] low similarity / ambiguous margin\n");
    CacheConfig cfg = small_cfg();
    FuzzyPrefixCache c(cfg);
    CHECK(c.insert(own(), synthetic(96, 7)).ok());

    const LookupResult low = c.lookup(own(), synthetic(96, 99));
    CHECK(low.status == Status::Miss);
    CHECK(low.reason == "MISS:below-threshold");
    CHECK(low.similarity < cfg.similarity_threshold);
    CHECK(low.matched_tokens == 0);

    // Two near-duplicate entries -> top-1/top-2 margin refuses the guess.
    cfg.similarity_margin = 0.5;
    FuzzyPrefixCache cm(cfg);
    const std::vector<int32_t> base = synthetic(96, 7);
    CHECK(cm.insert(own(), base).ok());
    CHECK(cm.insert(own(), with_edits(base, {80}, 3)).ok());
    const LookupResult amb = cm.lookup(own(), with_edits(base, {40, 41}, 3));
    CHECK(amb.status == Status::Miss);
    CHECK(amb.reason == "MISS:ambiguous-margin");
    CHECK(amb.similarity >= cfg.similarity_threshold);
}

// -----------------------------------------------------------------------------
// 7. Tenant / session / rights isolation
// -----------------------------------------------------------------------------
void test_isolation() {
    std::printf("[SECTION] tenant / session / rights isolation\n");
    const CacheConfig cfg = small_cfg();
    const std::vector<int32_t> block = synthetic(48, 21);

    FuzzyPrefixCache c(cfg);
    CHECK(c.insert(own("tenant-a", "internal", 1), block).ok());

    // Same content, other tenant: typed refusal, never a read.
    const LookupResult xt = c.lookup(own("tenant-b", "internal", 1), block);
    CHECK(xt.status == Status::Red);
    CHECK(xt.reason == "RED:cross-tenant");
    CHECK(xt.entry_id == 0);
    CHECK(xt.matched_tokens == 0);
    CHECK(c.stats().cross_tenant == 1);

    // Same tenant, unreadable rights.
    const LookupResult xr = c.lookup(own("tenant-a", "external", 1), block);
    CHECK(xr.status == Status::Red);
    CHECK(xr.reason == "RED:rights-denied");
    CHECK(c.stats().rights_denied == 1);

    // Quarantined material is never reused, even by its own label.
    FuzzyPrefixCache cq(cfg);
    CHECK(cq.insert(own("tenant-a", "UnknownQuarantine", 1), block).ok());
    const LookupResult q = cq.lookup(own("tenant-a", "UnknownQuarantine", 1), block);
    CHECK(q.status == Status::Red);
    CHECK(q.reason == "RED:rights-denied");

    // A public block is readable by other rights labels of the same tenant.
    FuzzyPrefixCache cp(cfg);
    CHECK(cp.insert(own("tenant-a", "public", 1), block).ok());
    CHECK(cp.lookup(own("tenant-a", "internal", 1), block).reason == "OK:exact-hit");

    // Session scoping: tenant-wide shares, same-session does not.
    CHECK(c.lookup(own("tenant-a", "internal", 2), block).reason == "OK:exact-hit");
    CacheConfig scoped = cfg;
    scoped.session_scope = SessionScope::SameSession;
    FuzzyPrefixCache cs(scoped);
    CHECK(cs.insert(own("tenant-a", "internal", 1), block).ok());
    const LookupResult xs = cs.lookup(own("tenant-a", "internal", 2), block);
    CHECK(xs.status == Status::Red);
    CHECK(xs.reason == "RED:cross-session");
    CHECK(cs.lookup(own("tenant-a", "internal", 1), block).reason == "OK:exact-hit");

    // Owner validation.
    FuzzyPrefixCache cv(cfg);
    CHECK(cv.insert(own("", "internal"), block).reason == "RED:invalid-tenant");
    CHECK(cv.insert(own("tenant-a", ""), block).reason == "RED:invalid-rights");
}

// -----------------------------------------------------------------------------
// 8. Pinned / evidence blocks are never approximated and never evicted
// -----------------------------------------------------------------------------
void test_pinned_evidence() {
    std::printf("[SECTION] pinned / evidence protection\n");
    CacheConfig cfg = small_cfg();
    cfg.entry_capacity = 4;
    const std::vector<int32_t> base = synthetic(96, 7);
    const std::vector<int32_t> variant = with_edits(base, {40, 41}, 3);

    FuzzyPrefixCache c(cfg);
    InsertFlags pin;
    pin.pinned = true;
    const InsertResult p = c.insert(own(), base, pin);
    CHECK(p.ok());

    const LookupResult lr = c.lookup(own(), variant);
    CHECK(lr.status == Status::Miss);
    CHECK(lr.reason == "MISS:protected-chunk");
    CHECK(lr.matched_tokens == 0);
    CHECK(lr.would_misreuse_unverified);
    CHECK(c.stats().protected_rejects == 1);

    // Exact full content is still allowed for a pinned block.
    CHECK(c.lookup(own(), base).reason == "OK:exact-hit");

    // Evidence blocks behave the same.
    FuzzyPrefixCache ce(cfg);
    InsertFlags ev;
    ev.evidence = true;
    CHECK(ce.insert(own(), base, ev).ok());
    CHECK(ce.lookup(own(), variant).reason == "MISS:protected-chunk");

    // Pinned blocks survive eviction; if they alone exceed the target the
    // eviction fails closed instead of dropping protected state.
    const EvictResult red = c.evict_to(0, 0);
    CHECK(red.status == Status::Red);
    CHECK(red.reason == "RED:overbudget");
    CHECK(c.contains(p.entry_id));
    CHECK(c.stats().entries == 1);
}

// -----------------------------------------------------------------------------
// 9. Collision / tamper rejection
// -----------------------------------------------------------------------------
void test_tamper_and_collision() {
    std::printf("[SECTION] tamper / collision rejection\n");
    CacheConfig cfg = small_cfg();
    cfg.allow_fault_injection = true;
    const std::vector<int32_t> base = synthetic(64, 31);
    const std::vector<int32_t> other = synthetic(64, 32);

    {
        FuzzyPrefixCache c(cfg);
        const InsertResult ins = c.insert(own(), base);
        CHECK(ins.ok());
        CHECK(c.inject_entry_mutation(ins.entry_id, EntryMutation::FlipFirstToken).ok());
        const LookupResult lr = c.lookup(own(), base);
        CHECK(lr.status == Status::Red);
        CHECK(lr.reason == "RED:tamper");
        CHECK(c.stats().tamper == 1);
    }
    {
        FuzzyPrefixCache c(cfg);
        const InsertResult ins = c.insert(own(), base);
        CHECK(c.inject_entry_mutation(ins.entry_id, EntryMutation::RewriteRights).ok());
        CHECK(c.lookup(own(), base).reason == "RED:tamper");
    }
    {
        // A forged key: recorded digest points at another block. The stored
        // bytes no longer match their key -> tamper, never a served hit.
        FuzzyPrefixCache c(cfg);
        const InsertResult ins = c.insert(own(), base);
        CHECK(c.inject_digest_rewrite(ins.entry_id, other).ok());
        const LookupResult lr = c.lookup(own(), other);
        CHECK(lr.status == Status::Red);
        CHECK(lr.reason == "RED:tamper");
    }
    {
        FuzzyPrefixCache c(small_cfg());
        const InsertResult ins = c.insert(own(), base);
        const OpResult r =
            c.inject_entry_mutation(ins.entry_id, EntryMutation::FlipFirstToken);
        CHECK(r.status == Status::Red);
        CHECK(r.reason == "RED:fault-injection-disabled");
    }
}

// -----------------------------------------------------------------------------
// 10. Bounded cache, eviction, stats
// -----------------------------------------------------------------------------
void test_bounded_eviction() {
    std::printf("[SECTION] bounded cache / eviction / stats\n");
    CacheConfig cfg = small_cfg();
    cfg.entry_capacity = 3;
    FuzzyPrefixCache c(cfg);
    for (uint32_t i = 0; i < 5; ++i) {
        CHECK(c.insert(own(), synthetic(24, 100 + i)).ok());
    }
    CHECK(c.stats().entries == 3);
    CHECK(c.stats().evictions == 2);
    CHECK(c.stats().inserts == 5);

    const EvictResult all = c.evict_all_unpinned();
    CHECK(all.ok());
    CHECK(all.evicted == 3);
    CHECK(c.stats().entries == 0);
    CHECK(c.stats().live_bytes == 0);

    // Single entry larger than the byte budget is refused, not truncated.
    CacheConfig tight = small_cfg();
    tight.byte_budget = 1024;
    FuzzyPrefixCache ct(tight);
    const InsertResult big = ct.insert(own(), synthetic(96, 1));
    CHECK(big.status == Status::Red);
    CHECK(big.reason == "RED:byte-budget");

    // Zero entry capacity is typed, not a silent drop.
    CacheConfig zero = small_cfg();
    zero.entry_capacity = 0;
    FuzzyPrefixCache cz(zero);
    CHECK(cz.insert(own(), synthetic(8, 1)).reason == "RED:entry-capacity");
}

// -----------------------------------------------------------------------------
// 11. Prompt-level reuse
// -----------------------------------------------------------------------------
void test_prompt_reuse() {
    std::printf("[SECTION] prompt-level reuse\n");
    CacheConfig cfg = small_cfg();
    cfg.entry_capacity = 64;
    cfg.chunking = ChunkingConfig{8, 16, 32};
    const std::vector<int32_t> base = synthetic(200, 41);
    const std::vector<int32_t> variant = with_edits(base, {100, 101}, 5);

    FuzzyPrefixCache c(cfg);
    const PromptReuse first = c.reuse_prompt(own(), base, true);
    CHECK(first.chunks > 0);
    CHECK(first.reused_tokens == 0);
    CHECK(first.status == Status::Miss);

    const PromptReuse second = c.reuse_prompt(own(), variant, true);
    CHECK(second.status == Status::Hit);
    CHECK(second.reason == "OK:prompt-reuse");
    CHECK(second.reused_tokens > 0);
    CHECK(second.reused_chunks > 0);
    CHECK(second.reused_tokens <= 100);
    CHECK(second.reusable_bytes == uint64_t(second.reused_tokens) * cfg.bytes_per_token);

    const PromptReuse third = c.reuse_prompt(own(), base, false);
    CHECK(third.status == Status::Hit);
    CHECK(third.reused_tokens == base.size());
    CHECK(third.reused_chunks == third.chunks);

    CHECK(c.reuse_prompt(own(), {}, false).reason == "NODATA:empty-prompt");
}

// -----------------------------------------------------------------------------
// 12. Matched controls on a synthetic prompt trace
// -----------------------------------------------------------------------------
void test_trace_controls() {
    std::printf("[SECTION] exact / fuzzy / LRU / no-reuse controls\n");
    CacheConfig cfg = small_cfg();
    cfg.entry_capacity = 256;
    cfg.byte_budget = 64ull << 20;
    cfg.bytes_per_token = 64;
    cfg.similarity_threshold = 0.5;
    cfg.similarity_margin = 0.0;
    cfg.chunking = ChunkingConfig{8, 16, 32};

    const std::vector<int32_t> base = synthetic(160, 51);
    std::vector<TracePrompt> trace;
    trace.push_back({"p0", own("bench", "internal", 0), base});
    trace.push_back({"p0-repeat", own("bench", "internal", 0), base});
    for (uint32_t i = 0; i < 6; ++i) {
        const size_t pos = 40 + 17 * i;
        trace.push_back({"p" + std::to_string(i + 1), own("bench", "internal", 0),
                         with_edits(base, {pos, pos + 1}, 2)});
    }

    const BenchResult none = run_synthetic_trace(trace, ReuseMode::NoReuse, cfg);
    const BenchResult lru = run_synthetic_trace(trace, ReuseMode::LruPrompt, cfg);
    const BenchResult exact = run_synthetic_trace(trace, ReuseMode::ExactChunk, cfg);
    const BenchResult fuzzy = run_synthetic_trace(trace, ReuseMode::FuzzyChunk, cfg);

    std::printf("  controls: no-reuse=%llu lru=%llu exact=%llu fuzzy=%llu tokens"
                " (total %llu)\n",
                static_cast<unsigned long long>(none.reused_tokens),
                static_cast<unsigned long long>(lru.reused_tokens),
                static_cast<unsigned long long>(exact.reused_tokens),
                static_cast<unsigned long long>(fuzzy.reused_tokens),
                static_cast<unsigned long long>(fuzzy.total_tokens));

    CHECK(none.reused_tokens == 0);
    CHECK(none.savings_ratio == 0.0);
    CHECK(none.prefill_tokens == none.total_tokens);
    CHECK(lru.reused_tokens > 0);
    CHECK(lru.prompt_cache_hits == 1);
    CHECK(exact.reused_tokens > 0);
    CHECK_MSG(fuzzy.reused_tokens >= exact.reused_tokens,
              "fuzzy must not lose reuse against exact");
    CHECK_MSG(fuzzy.reused_tokens > lru.reused_tokens,
              "chunk reuse must beat whole-prompt LRU on paraphrases");
    CHECK(fuzzy.fuzzy_candidates > 0);
    CHECK_MSG(fuzzy.fuzzy_would_misreuse > 0,
              "unverified whole-block reuse would have been wrong at least once");
    CHECK(fuzzy.false_reuse_rate > 0.0 && fuzzy.false_reuse_rate <= 1.0);
    for (const BenchResult * b : {&none, &lru, &exact, &fuzzy}) {
        CHECK(b->prefill_tokens + b->reused_tokens == b->total_tokens);
        CHECK(b->reusable_bytes == b->reused_tokens * cfg.bytes_per_token);
    }
    CHECK(fuzzy.cache_stats.fuzzy_hits > 0);
    CHECK(fuzzy.cache_stats.prefix_hits > 0);
    CHECK(fuzzy.cache_stats.entries > 0);
}

// -----------------------------------------------------------------------------
// 13. Typed guards
// -----------------------------------------------------------------------------
void test_typed_guards() {
    std::printf("[SECTION] typed guards\n");
    FuzzyPrefixCache c(small_cfg());
    CHECK(c.lookup(own(), {}).status == Status::NoData);
    CHECK(c.lookup(own(), {}).reason == "NODATA:empty-prompt");
    CHECK(c.insert(own(), {}).status == Status::NoData);
    const std::vector<int32_t> huge(kMaxPromptTokens + 1, 1);
    CHECK(c.lookup(own(), huge).reason == "RED:oversize");
    CHECK(c.insert(own(), huge).reason == "RED:oversize");
    const OpResult sp = c.set_pinned(12345, true);
    CHECK(sp.status == Status::NoData);
    CHECK(sp.reason == "NODATA:not-found");
    CHECK(std::string(status_name(Status::Red)) == "Red");
}

} // namespace

int main() {
    std::printf("R192 fuzzy_prefix_cache synthetic test suite\n");
    test_sha256_vectors();
    test_content_defined_chunking();
    test_sketches();
    test_verify_classifier();
    test_exact_hit_and_determinism();
    test_fuzzy_verified_prefix();
    test_low_similarity_and_margin();
    test_isolation();
    test_pinned_evidence();
    test_tamper_and_collision();
    test_bounded_eviction();
    test_prompt_reuse();
    test_trace_controls();
    test_typed_guards();
    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
