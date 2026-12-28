// Standalone C++17 unit test for cyber_llama::episodic.
//
// Synthetic fixtures only. No physical or quantum claim is made. The test
// covers shape/finite guards, canonical receipts and tamper detection, recall
// scoring vs a similarity-only control at equal bytes, importance/pinned
// retention, decay/consolidation/summarization invariants, eviction bounds under
// sustained load, stale/conflicting/quarantined/tampered rejection, insertion
// order determinism, and empty/degenerate typed NODATA.

#include "cyber_llama/episodic_memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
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

using namespace cyber_llama::episodic;

FeatureVector sparse_vec(uint32_t dim, std::vector<std::pair<uint32_t, float>> terms) {
    FeatureVector v;
    v.dim = dim;
    v.encoding = VectorEncoding::Sparse;
    for (const auto & term : terms) {
        v.sparse.push_back(SparseTerm{term.first, term.second});
    }
    std::sort(v.sparse.begin(), v.sparse.end(),
              [](const SparseTerm & a, const SparseTerm & b) { return a.index < b.index; });
    return v;
}

FeatureVector quantized_vec(uint32_t dim, std::vector<int8_t> codes, float scale) {
    FeatureVector v;
    v.dim = dim;
    v.encoding = VectorEncoding::QuantizedInt8;
    v.codes = std::move(codes);
    v.scale = scale;
    return v;
}

MemoryEntry make_entry(uint64_t id, std::string key, FeatureVector features,
                       double importance = 0.5, uint64_t timestamp = 0,
                       std::string claim_key = {}, std::string claim_value = {}) {
    MemoryEntry entry;
    entry.id = id;
    entry.key = std::move(key);
    entry.provenance = "synthetic://r120";
    entry.payload = "synthetic fixture";
    entry.features = std::move(features);
    entry.claim_key = std::move(claim_key);
    entry.claim_value = std::move(claim_value);
    entry.importance = importance;
    entry.timestamp = timestamp;
    entry.last_access = timestamp;
    entry.last_decay = timestamp;
    seal_entry(entry);
    return entry;
}

bool has_prefix(const std::vector<std::string> & lines, const std::string & prefix) {
    for (const std::string & line : lines) {
        if (line.compare(0, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

const RecallHit * find_hit(const std::vector<RecallHit> & hits, uint64_t id) {
    for (const RecallHit & hit : hits) {
        if (hit.entry_id == id) {
            return &hit;
        }
    }
    return nullptr;
}

const RecallHit * find_rejected(const RecallResult & result, uint64_t id) {
    return find_hit(result.rejected, id);
}

bool is_hex64(const std::string & value) {
    if (value.size() != 64) {
        return false;
    }
    for (char c : value) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) {
            return false;
        }
    }
    return true;
}

RecallQuery base_query(const FeatureVector & features) {
    RecallQuery query;
    query.features = features;
    query.top_k = 8;
    return query;
}

// -----------------------------------------------------------------------------
// 1. SHA-256 and canonical receipt primitives
// -----------------------------------------------------------------------------

void test_sha256() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_hex64(sha256_hex("synthetic")));
    CHECK(sha256_hex("a") != sha256_hex("b"));
    // Multi-block input exercises the padding/compression path.
    const std::string long_input(200, 'x');
    CHECK(is_hex64(sha256_hex(long_input)));
    CHECK(sha256_hex(long_input) == sha256_hex(long_input));
}

// -----------------------------------------------------------------------------
// 2. Feature shape / finite guards
// -----------------------------------------------------------------------------

void test_feature_guards() {
    MemoryConfig config;
    config.max_nnz = 4;

    const FeatureVector good = sparse_vec(8, {{1, 0.5f}, {3, 1.0f}});
    CHECK(validate_features(good, config).ok);
    CHECK(feature_is_finite(good));
    CHECK(feature_value(good, 1) == 0.5f);
    CHECK(feature_value(good, 2) == 0.0f);
    CHECK(feature_norm_sq(good) == 1.25);

    const FeatureVector duplicate = sparse_vec(8, {{1, 0.5f}, {1, 1.0f}});
    CHECK(!validate_features(duplicate, config).ok);
    CHECK(validate_features(duplicate, config).reason == "terms-not-strictly-increasing");

    // sparse_vec sorts, so build an explicitly unsorted vector.
    FeatureVector unsorted = sparse_vec(8, {{3, 1.0f}, {1, 0.5f}});
    unsorted.sparse[0].index = 3;
    unsorted.sparse[1].index = 1;
    CHECK(!validate_features(unsorted, config).ok);
    CHECK(validate_features(unsorted, config).problem == EntryProblem::Shape);

    const FeatureVector out_of_range = sparse_vec(4, {{4, 1.0f}});
    CHECK(!validate_features(out_of_range, config).ok);

    const FeatureVector nan_term =
        sparse_vec(8, {{1, std::numeric_limits<float>::quiet_NaN()}});
    CHECK(!validate_features(nan_term, config).ok);
    CHECK(validate_features(nan_term, config).problem == EntryProblem::NonFinite);
    CHECK(!feature_is_finite(nan_term));

    const FeatureVector inf_term =
        sparse_vec(8, {{1, std::numeric_limits<float>::infinity()}});
    CHECK(!validate_features(inf_term, config).ok);

    const FeatureVector too_many = sparse_vec(16, {{0, 1.0f}, {1, 1.0f}, {2, 1.0f},
                                                   {3, 1.0f}, {4, 1.0f}});
    CHECK(!validate_features(too_many, config).ok);
    CHECK(validate_features(too_many, config).problem == EntryProblem::Bounds);

    FeatureVector sparse_with_codes = sparse_vec(8, {{1, 1.0f}});
    sparse_with_codes.codes.push_back(1);
    CHECK(!validate_features(sparse_with_codes, config).ok);

    FeatureVector quantized = quantized_vec(4, {64, 127, 0, -32}, 0.5f);
    CHECK(validate_features(quantized, config).ok);
    CHECK(feature_value(quantized, 0) == 32.0f);
    CHECK(feature_value(quantized, 1) == 63.5f);
    CHECK(feature_value(quantized, 9) == 0.0f);
    CHECK(feature_norm_sq(quantized) == 0.25 * (64.0 * 64 + 127.0 * 127 + 32.0 * 32));

    CHECK(!validate_features(quantized_vec(4, {1, 2}, 1.0f), config).ok);
    CHECK(!validate_features(quantized_vec(4, {1, 2, 3, 4}, 0.0f), config).ok);
    FeatureVector quantized_with_sparse = quantized_vec(4, {1, 2, 3, 4}, 1.0f);
    quantized_with_sparse.sparse.push_back(SparseTerm{0, 1.0f});
    CHECK(!validate_features(quantized_with_sparse, config).ok);

    // Cosine similarity contracts.
    const FeatureVector a = sparse_vec(4, {{0, 3.0f}, {1, 4.0f}});
    const FeatureVector b = sparse_vec(4, {{0, 3.0f}, {1, 4.0f}});
    const FeatureVector c = sparse_vec(4, {{2, 1.0f}});
    const FeatureVector d = sparse_vec(4, {{0, -3.0f}, {1, -4.0f}});
    CHECK(feature_cosine(a, b) > 0.9999);
    CHECK(feature_cosine(a, c) == 0.0);
    CHECK(feature_cosine(a, d) < -0.9999);
    CHECK(feature_cosine(a, sparse_vec(2, {{0, 1.0f}})) == 0.0);
    CHECK(feature_cosine(a, quantized_vec(4, {0, 0, 0, 0}, 1.0f)) == 0.0);

    CHECK(feature_bytes(good) > sizeof(FeatureVector));
    CHECK(feature_bytes(quantized_vec(64, std::vector<int8_t>(64, 1), 1.0f)) >
          feature_bytes(quantized_vec(8, std::vector<int8_t>(8, 1), 1.0f)));
}

// -----------------------------------------------------------------------------
// 3. Entry validation and canonical receipts
// -----------------------------------------------------------------------------

void test_entry_validation_and_receipt() {
    MemoryConfig config;
    MemoryEntry entry = make_entry(7, "alpha", sparse_vec(8, {{0, 1.0f}, {2, 0.5f}}),
                                   0.5, 10, "color", "red");
    CHECK(validate_entry(entry, config).ok);
    CHECK(entry_hash_matches(entry));
    CHECK(is_hex64(entry.content_hash));
    CHECK(entry_receipt(entry) == entry.content_hash);
    CHECK(canonical_entry_bytes(entry) == canonical_entry_bytes(entry));

    MemoryEntry unsealed = entry;
    unsealed.content_hash.clear();
    CHECK(validate_entry(unsealed, config).ok);
    CHECK(!entry_hash_matches(unsealed));

    MemoryEntry tampered = entry;
    tampered.payload += "!";
    const EntryValidation tampered_validation = validate_entry(tampered, config);
    CHECK(!tampered_validation.ok);
    CHECK(tampered_validation.problem == EntryProblem::ContentHash);
    CHECK(!entry_hash_matches(tampered));
    seal_entry(tampered);
    CHECK(entry_hash_matches(tampered));

    MemoryEntry bad_importance = entry;
    bad_importance.importance = std::numeric_limits<double>::quiet_NaN();
    CHECK(!validate_entry(bad_importance, config).ok);
    CHECK(validate_entry(bad_importance, config).problem == EntryProblem::NonFinite);

    MemoryEntry out_of_range = entry;
    out_of_range.importance = 1.5;
    seal_entry(out_of_range);
    CHECK(!validate_entry(out_of_range, config).ok);
    CHECK(validate_entry(out_of_range, config).problem == EntryProblem::Importance);

    MemoryEntry bad_time = entry;
    bad_time.valid_from = 100;
    bad_time.valid_to = 50;
    seal_entry(bad_time);
    CHECK(!validate_entry(bad_time, config).ok);
    CHECK(validate_entry(bad_time, config).problem == EntryProblem::Time);

    MemoryEntry big_payload = entry;
    big_payload.payload.assign(config.max_payload_bytes + 1, 'p');
    seal_entry(big_payload);
    CHECK(!validate_entry(big_payload, config).ok);
    CHECK(validate_entry(big_payload, config).problem == EntryProblem::Bounds);

    MemoryEntry empty_key = entry;
    empty_key.key.clear();
    seal_entry(empty_key);
    CHECK(!validate_entry(empty_key, config).ok);

    MemoryEntry too_many_parents = entry;
    too_many_parents.parents.assign(config.max_parents + 1, 1);
    seal_entry(too_many_parents);
    CHECK(!validate_entry(too_many_parents, config).ok);

    MemoryEntry high_generation = entry;
    high_generation.generation = config.max_generation + 1;
    seal_entry(high_generation);
    CHECK(!validate_entry(high_generation, config).ok);

    MemoryEntry quarantine_without_reason = entry;
    quarantine_without_reason.quarantined = true;
    seal_entry(quarantine_without_reason);
    CHECK(!validate_entry(quarantine_without_reason, config).ok);

    CHECK(entry_bytes(entry) > sizeof(MemoryEntry));
    MemoryEntry larger = entry;
    larger.payload.assign(100, 'x');
    CHECK(entry_bytes(larger) > entry_bytes(entry));
}

// -----------------------------------------------------------------------------
// 4. Insert / lookup / recall basics
// -----------------------------------------------------------------------------

void test_insert_recall() {
    MemoryConfig config;
    config.max_entries = 16;
    MemoryIndex index(config);

    InsertResult a = index.insert(make_entry(10, "alpha", sparse_vec(8, {{0, 1.0f}, {1, 0.5f}}),
                                             0.8, 10, "color", "red"));
    InsertResult b = index.insert(make_entry(20, "beta", sparse_vec(8, {{2, 1.0f}}),
                                             0.5, 20, "color", "blue"));
    InsertResult c = index.insert(make_entry(30, "gamma", sparse_vec(8, {{4, 1.0f}}),
                                             0.6, 30, "size", "large"));
    CHECK(a.status == Status::Ok && a.entry_id == 10);
    CHECK(b.status == Status::Ok && b.entry_id == 20);
    CHECK(c.status == Status::Ok && c.entry_id == 30);
    CHECK(index.size() == 3);
    CHECK(index.bytes() <= config.max_bytes);
    CHECK(index.audit());
    CHECK(index.find(20) != nullptr);

    RecallQuery query = base_query(sparse_vec(8, {{0, 1.0f}, {1, 0.5f}}));
    RecallResult result = index.recall(query);
    CHECK(result.status == Status::Ok);
    CHECK(!result.hits.empty());
    CHECK(result.hits.front().entry_id == 10);
    CHECK(is_hex64(result.receipt));

    query = base_query(sparse_vec(8, {{2, 1.0f}}));
    query.claim_key = "size";
    result = index.recall(query);
    CHECK(result.hits.size() == 1);
    CHECK(result.hits.front().entry_id == 30);

    query = base_query(sparse_vec(8, {{2, 1.0f}}));
    query.key_hint = "beta";
    result = index.recall(query);
    CHECK(result.hits.size() == 1);
    CHECK(result.hits.front().entry_id == 20);

    query = base_query(sparse_vec(8, {{2, 1.0f}}));
    query.min_score = 2.0;
    result = index.recall(query);
    CHECK(result.status == Status::NoData);
    CHECK(has_prefix(result.nodata, "NODATA:no-match"));

    CHECK(index.touch(20, 500) == Status::Ok);
    CHECK(index.find(20)->last_access == 500);
    CHECK(index.find(20)->access_count == 1);
    CHECK(index.pin(20, true) == Status::Ok);
    CHECK(index.find(20)->pinned);
    CHECK(index.quarantine(20, "synthetic quarantine") == Status::Ok);
    CHECK(index.find(20)->quarantined);
    CHECK(index.quarantine(20, "") == Status::Invalid);

    // Replacement keeps cardinality and reseals.
    InsertResult replaced = index.insert(make_entry(20, "beta-v2", sparse_vec(8, {{2, 2.0f}}),
                                                    0.5, 21, "color", "green"));
    CHECK(replaced.status == Status::Ok);
    CHECK(index.size() == 3);
    CHECK(index.find(20)->key == "beta-v2");
    CHECK(index.audit());

    // Auto-assigned id.
    InsertResult auto_id = index.insert(make_entry(0, "auto", sparse_vec(8, {{5, 1.0f}})));
    CHECK(auto_id.status == Status::Ok);
    CHECK(auto_id.entry_id != 0);
    CHECK(index.find(auto_id.entry_id) != nullptr);

    CHECK(index.erase(10) == Status::Ok);
    CHECK(index.erase(10) == Status::NoData);
    CHECK(index.size() == 3);
}

// -----------------------------------------------------------------------------
// 5. Recall quality and retention vs matched controls (synthetic)
// -----------------------------------------------------------------------------

void test_recall_quality_vs_control() {
    MemoryConfig config;
    config.max_entries = 64;
    config.max_bytes = 1u << 20;
    config.max_nnz = 8;
    config.max_dim = 16;

    MemoryIndex index(config);
    const uint32_t dim = 12;
    for (uint32_t cluster = 0; cluster < 4; ++cluster) {
        const uint32_t base = cluster * 3;
        for (uint32_t member = 0; member < 4; ++member) {
            // Relevant entry: noisy but important and recent.
            FeatureVector features = sparse_vec(dim, {{base, 1.0f},
                                                       {base + 1, 1.0f},
                                                       {base + 2, 0.8f},
                                                       {((base + 6) % dim), 0.5f}});
            MemoryEntry entry = make_entry(0, "target-" + std::to_string(cluster),
                                           std::move(features), 0.9, 1900 + member);
            CHECK(index.insert(entry).status == Status::Ok);
        }
        for (uint32_t member = 0; member < 4; ++member) {
            // Distractor: almost parallel to the query but unimportant and old.
            FeatureVector features = sparse_vec(dim, {{base, 1.02f},
                                                       {base + 1, 1.02f},
                                                       {base + 2, 1.02f},
                                                       {((base + 9) % dim), 0.02f}});
            MemoryEntry entry = make_entry(0, "distractor-" + std::to_string(cluster),
                                           std::move(features), 0.05, member);
            CHECK(index.insert(entry).status == Status::Ok);
        }
    }
    CHECK(index.audit());
    const uint64_t bytes_before = index.bytes();
    CHECK(bytes_before <= config.max_bytes);

    uint32_t ours_correct = 0;
    uint32_t control_correct = 0;
    for (uint32_t cluster = 0; cluster < 4; ++cluster) {
        const uint32_t base = cluster * 3;
        RecallQuery query = base_query(sparse_vec(dim, {{base, 1.0f},
                                                         {base + 1, 1.0f},
                                                         {base + 2, 1.0f}}));
        query.now = 2000;
        query.top_k = 1;

        RecallQuery control = query;
        control.importance_weight = 0.0;
        control.recency_weight = 0.0;

        const RecallResult ours = index.recall(query);
        const RecallResult baseline = index.recall(control);
        CHECK(!ours.hits.empty());
        CHECK(!baseline.hits.empty());
        const std::string expected = "target-" + std::to_string(cluster);
        if (!ours.hits.empty() && ours.hits.front().entry_id != 0) {
            const MemoryEntry * hit = index.find(ours.hits.front().entry_id);
            if (hit != nullptr && hit->key == expected) {
                ++ours_correct;
            }
        }
        if (!baseline.hits.empty()) {
            const MemoryEntry * hit = index.find(baseline.hits.front().entry_id);
            if (hit != nullptr && hit->key == expected) {
                ++control_correct;
            }
        }
    }
    CHECK_MSG(ours_correct == 4, "importance/recency policy should rank relevant entries");
    CHECK_MSG(ours_correct > control_correct, "policy should beat similarity-only control");
    CHECK(index.bytes() == bytes_before); // recall never mutates the index

    // Matched eviction comparison at equal entry/byte budgets: identical insert
    // sequences under each policy, only the victim rule differs.
    auto build = [](EvictionPolicy policy) {
        MemoryConfig cfg;
        cfg.max_entries = 8;
        cfg.max_bytes = 1u << 20;
        cfg.max_nnz = 8;
        cfg.max_dim = 16;
        cfg.eviction = policy;
        MemoryIndex idx(cfg);
        for (uint32_t member = 0; member < 4; ++member) {
            MemoryEntry entry = make_entry(0, "keep-" + std::to_string(member),
                                           sparse_vec(16, {{0, 1.0f}, {1, 0.5f}}),
                                           0.95, 10 + member, "keep", "yes");
            CHECK(idx.insert(entry).status == Status::Ok);
        }
        for (uint32_t member = 0; member < 12; ++member) {
            MemoryEntry entry = make_entry(0, "filler-" + std::to_string(member),
                                           sparse_vec(16, {{4 + (member % 4), 1.0f}}),
                                           0.02, 1000 + member, "filler", "no");
            CHECK(idx.insert(entry).status == Status::Ok);
        }
        CHECK(idx.bytes() <= cfg.max_bytes);
        CHECK(idx.size() <= cfg.max_entries);
        CHECK(idx.audit());
        uint32_t kept = 0;
        for (const MemoryEntry & entry : idx.entries()) {
            if (entry.key.compare(0, 5, "keep-") == 0) {
                ++kept;
            }
        }
        return kept;
    };
    const uint32_t kept_importance = build(EvictionPolicy::ImportanceAwareLru);
    const uint32_t kept_lru = build(EvictionPolicy::Lru);
    const uint32_t kept_fifo = build(EvictionPolicy::Fifo);
    const uint32_t kept_hnsw = build(EvictionPolicy::HnswLike);
    CHECK_MSG(kept_importance == 4, "importance-aware retention keeps every important entry");
    CHECK_MSG(kept_importance > kept_lru, "importance-aware beats matched LRU control");
    CHECK_MSG(kept_importance > kept_fifo, "importance-aware beats matched FIFO control");
    CHECK(kept_hnsw <= 4); // the graph control is bounded too
}

// -----------------------------------------------------------------------------
// 6. Pinned / important retention
// -----------------------------------------------------------------------------

void test_pinned_and_important_retention() {
    MemoryConfig config;
    config.max_entries = 6;
    config.max_bytes = 1u << 20;
    MemoryIndex index(config);

    CHECK(index.insert(make_entry(1, "pinned", sparse_vec(8, {{0, 1.0f}}), 0.1, 1))
              .status == Status::Ok);
    CHECK(index.insert(make_entry(2, "important", sparse_vec(8, {{1, 1.0f}}), 1.0, 1))
              .status == Status::Ok);
    CHECK(index.pin(1, true) == Status::Ok);
    for (uint64_t i = 3; i <= 6; ++i) {
        CHECK(index.insert(make_entry(i, "filler", sparse_vec(8, {{2, 1.0f}}), 0.1, i))
                  .status == Status::Ok);
    }
    for (uint64_t i = 7; i <= 12; ++i) {
        CHECK(index.insert(make_entry(i, "filler", sparse_vec(8, {{2, 1.0f}}), 0.1, i))
                  .status == Status::Ok);
    }
    CHECK(index.size() == 6);
    CHECK(index.find(1) != nullptr); // pinned survives
    CHECK(index.find(2) != nullptr); // important survives
    CHECK(index.audit());

    // Pinned entries survive FIFO too, even when they are the oldest.
    MemoryConfig fifo_config;
    fifo_config.max_entries = 4;
    fifo_config.max_bytes = 1u << 20;
    fifo_config.eviction = EvictionPolicy::Fifo;
    MemoryIndex fifo(fifo_config);
    CHECK(fifo.insert(make_entry(1, "pinned", sparse_vec(8, {{0, 1.0f}}), 0.1, 1))
              .status == Status::Ok);
    CHECK(fifo.pin(1, true) == Status::Ok);
    for (uint64_t i = 2; i <= 8; ++i) {
        CHECK(fifo.insert(make_entry(i, "filler", sparse_vec(8, {{1, 1.0f}}), 0.1, i))
                  .status == Status::Ok);
    }
    CHECK(fifo.find(1) != nullptr);
    CHECK(fifo.size() == 4);

    // Every resident pinned: a new insert must fail closed, not grow.
    MemoryConfig tiny;
    tiny.max_entries = 2;
    tiny.max_bytes = 1u << 20;
    MemoryIndex blocked(tiny);
    CHECK(blocked.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}}), 0.5, 1))
              .status == Status::Ok);
    CHECK(blocked.insert(make_entry(2, "b", sparse_vec(8, {{1, 1.0f}}), 0.5, 2))
              .status == Status::Ok);
    CHECK(blocked.pin(1, true) == Status::Ok);
    CHECK(blocked.pin(2, true) == Status::Ok);
    const uint64_t bytes_before = blocked.bytes();
    InsertResult rejected = blocked.insert(make_entry(3, "c", sparse_vec(8, {{2, 1.0f}}), 0.5, 3));
    CHECK(rejected.status == Status::BudgetExceeded);
    CHECK(rejected.reason.find("budget-exhausted-pinned") != std::string::npos);
    CHECK(blocked.size() == 2);
    CHECK(blocked.bytes() == bytes_before);
    CHECK(blocked.pin(2, false) == Status::Ok);
    CHECK(blocked.insert(make_entry(3, "c", sparse_vec(8, {{2, 1.0f}}), 0.5, 3))
              .status == Status::Ok);
    CHECK(blocked.size() == 2);

    // A rejected insert must not consume an id.
    MemoryConfig id_config;
    id_config.max_entries = 2;
    MemoryIndex rejected_id(id_config);
    CHECK(rejected_id.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}}), 0.5, 1))
              .status == Status::Ok);
    CHECK(rejected_id.insert(make_entry(2, "b", sparse_vec(8, {{1, 1.0f}}), 0.5, 2))
              .status == Status::Ok);
    CHECK(rejected_id.pin(1, true) == Status::Ok);
    CHECK(rejected_id.pin(2, true) == Status::Ok);
    CHECK(rejected_id.insert(make_entry(0, "blocked", sparse_vec(8, {{2, 1.0f}}), 0.5, 3))
              .status == Status::BudgetExceeded);
    CHECK(rejected_id.pin(2, false) == Status::Ok);
    const InsertResult after_reject =
        rejected_id.insert(make_entry(0, "accepted", sparse_vec(8, {{2, 1.0f}}), 0.5, 3));
    CHECK(after_reject.status == Status::Ok);
    CHECK(after_reject.entry_id == 3);

    // A quarantine annotation that cannot fit is rolled back atomically.
    MemoryEntry sealed = make_entry(1, "sealed", sparse_vec(8, {{0, 1.0f}}), 0.5, 1);
    MemoryConfig exact;
    exact.max_entries = 4;
    exact.max_bytes = entry_bytes(sealed);
    MemoryIndex exact_index(exact);
    CHECK(exact_index.insert(sealed).status == Status::Ok);
    const std::string receipt_before = exact_index.receipt();
    CHECK(exact_index.quarantine(1, std::string(exact.max_payload_bytes, 'q')) ==
          Status::BudgetExceeded);
    CHECK(exact_index.find(1) != nullptr);
    CHECK(!exact_index.find(1)->quarantined);
    CHECK(exact_index.receipt() == receipt_before);
}

// -----------------------------------------------------------------------------
// 7. Decay invariants
// -----------------------------------------------------------------------------

void test_decay_invariants() {
    MemoryConfig config;
    MemoryIndex index(config);
    CHECK(index.insert(make_entry(1, "unpinned", sparse_vec(8, {{0, 1.0f}}), 1.0, 0))
              .status == Status::Ok);
    CHECK(index.insert(make_entry(2, "pinned", sparse_vec(8, {{1, 1.0f}}), 1.0, 0))
              .status == Status::Ok);
    CHECK(index.insert(make_entry(3, "tiny", sparse_vec(8, {{2, 1.0f}}), 0.01, 0))
              .status == Status::Ok);
    CHECK(index.pin(2, true) == Status::Ok);

    PolicyConfig policy;
    policy.decay_half_life = 1000.0;
    policy.decay_floor = 0.05;

    const std::string before = index.receipt();
    PolicyReport report = index.decay(1000, policy);
    CHECK(report.decayed >= 1);
    CHECK(report.changed());
    CHECK(report.before_receipt == before);
    CHECK(report.after_receipt == index.receipt());
    CHECK(index.find(1)->importance > 0.05 && index.find(1)->importance < 1.0);
    CHECK(index.find(2)->importance == 1.0); // pinned exempt
    CHECK(index.find(3)->importance <= 0.01); // never increased
    CHECK(index.audit());

    double previous = index.find(1)->importance;
    report = index.decay(500, policy); // older than last_decay: no-op
    CHECK(!report.changed());
    CHECK(index.find(1)->importance == previous);

    for (uint64_t now : {1500u, 2000u, 5000u}) {
        report = index.decay(now, policy);
        const double current = index.find(1)->importance;
        CHECK(current <= previous);
        CHECK(current >= policy.decay_floor);
        previous = current;
    }
    CHECK(index.audit());
    const double settled = index.find(1)->importance;
    report = index.decay(5000, policy); // idempotent at the same logical time
    CHECK(index.find(1)->importance == settled);

    policy.decay_half_life = 0.0;
    report = index.decay(9000, policy);
    CHECK(!report.changed());
    CHECK(has_prefix(report.nodata, "NODATA:decay-disabled"));

    PolicyConfig invalid = policy;
    invalid.decay_floor = 2.0;
    report = index.decay(9000, invalid);
    CHECK(!report.changed());
    CHECK(has_prefix(report.nodata, "NODATA:invalid-policy"));

    MemoryIndex empty;
    report = empty.decay(1, PolicyConfig{});
    CHECK(has_prefix(report.nodata, "NODATA:empty-index"));
}

// -----------------------------------------------------------------------------
// 8. Consolidation / merge invariants
// -----------------------------------------------------------------------------

void test_consolidation_invariants() {
    MemoryConfig config;
    config.max_nnz = 16;
    config.max_generation = 4;
    MemoryIndex index(config);
    CHECK(index.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}, {1, 0.5f}}),
                                  0.4, 10, "topic", "x")).status == Status::Ok);
    CHECK(index.insert(make_entry(2, "b", sparse_vec(8, {{0, 1.0f}, {1, 0.49f}}),
                                  0.6, 20, "topic", "x")).status == Status::Ok);
    CHECK(index.insert(make_entry(3, "c", sparse_vec(8, {{6, 1.0f}}),
                                  0.5, 30, "other", "y")).status == Status::Ok);

    PolicyConfig policy;
    policy.consolidate_similarity = 0.90;
    PolicyReport report = index.consolidate(100, policy);
    CHECK(report.consolidated == 1);
    CHECK(index.size() == 2);
    CHECK(index.audit());
    const MemoryEntry * survivor = index.find(2);
    CHECK(survivor != nullptr);
    CHECK(survivor->generation == 1);
    CHECK(survivor->parents.size() == 2);
    CHECK(std::find(survivor->parents.begin(), survivor->parents.end(), 1) != survivor->parents.end());
    CHECK(std::find(survivor->parents.begin(), survivor->parents.end(), 2) != survivor->parents.end());
    CHECK(survivor->importance >= 0.6);
    CHECK(survivor->features.sparse.size() <= config.max_nnz);
    CHECK(entry_hash_matches(*survivor));
    CHECK(index.find(3)->generation == 0);

    report = index.consolidate(200, policy);
    CHECK(report.consolidated == 0);
    CHECK(has_prefix(report.nodata, "NODATA:no-consolidation"));

    // Generation cap blocks further merges.
    MemoryConfig capped_config = config;
    MemoryIndex capped(capped_config);
    MemoryEntry high_a = make_entry(1, "a", sparse_vec(8, {{0, 1.0f}}), 0.4, 10, "k", "v");
    MemoryEntry high_b = make_entry(2, "b", sparse_vec(8, {{0, 1.0f}}), 0.6, 20, "k", "v");
    high_a.generation = capped_config.max_generation;
    high_b.generation = capped_config.max_generation;
    seal_entry(high_a);
    seal_entry(high_b);
    CHECK(capped.insert(high_a).status == Status::Ok);
    CHECK(capped.insert(high_b).status == Status::Ok);
    report = capped.consolidate(100, policy);
    CHECK(report.consolidated == 0);
    CHECK(capped.size() == 2);

    // Conflicting claim values are never merged by default.
    MemoryIndex conflicting(config);
    CHECK(conflicting.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}}), 0.4, 10, "k", "v1"))
              .status == Status::Ok);
    CHECK(conflicting.insert(make_entry(2, "b", sparse_vec(8, {{0, 1.0f}}), 0.6, 20, "k", "v2"))
              .status == Status::Ok);
    report = conflicting.consolidate(100, policy);
    CHECK(report.consolidated == 0);
    CHECK(conflicting.size() == 2);
    PolicyConfig permissive;
    permissive.consolidate_similarity = 0.90;
    permissive.allow_cross_claim_merge = true;
    report = conflicting.consolidate(100, permissive);
    CHECK(report.consolidated == 1);
    CHECK(conflicting.size() == 1);

    // Quantized + quantized keeps the quantized encoding; sparse + quantized -> sparse.
    MemoryIndex quantized_index(config);
    CHECK(quantized_index.insert(make_entry(1, "q1", quantized_vec(4, {64, 32, 0, 0}, 0.5f),
                                            0.4, 10)).status == Status::Ok);
    CHECK(quantized_index.insert(make_entry(2, "q2", quantized_vec(4, {60, 30, 0, 0}, 0.5f),
                                            0.6, 20)).status == Status::Ok);
    report = quantized_index.consolidate(100, policy);
    CHECK(report.consolidated == 1);
    CHECK(quantized_index.entries().front().features.encoding == VectorEncoding::QuantizedInt8);
    CHECK(quantized_index.entries().front().features.codes.size() == 4);

    MemoryIndex mixed_index(config);
    CHECK(mixed_index.insert(make_entry(1, "s", sparse_vec(4, {{0, 1.0f}}), 0.4, 10))
              .status == Status::Ok);
    CHECK(mixed_index.insert(make_entry(2, "q", quantized_vec(4, {127, 0, 0, 0}, 1.0f), 0.6, 20))
              .status == Status::Ok);
    report = mixed_index.consolidate(100, policy);
    CHECK(report.consolidated == 1);
    CHECK(mixed_index.entries().front().features.encoding == VectorEncoding::Sparse);
}

// -----------------------------------------------------------------------------
// 9. Summarization invariants
// -----------------------------------------------------------------------------

void test_summary_invariants() {
    MemoryConfig config;
    config.max_nnz = 16;
    config.max_generation = 4;
    config.max_parents = 8;
    MemoryIndex index(config);
    for (uint64_t i = 1; i <= 4; ++i) {
        MemoryEntry entry = make_entry(i, "episode-" + std::to_string(i),
                                       sparse_vec(8, {{0, 1.0f}, {i, 0.5f}}),
                                       0.2 * static_cast<double>(i), i * 10,
                                       "topic", "x");
        if (i == 2) {
            entry.pinned = true;
            seal_entry(entry);
        }
        CHECK(index.insert(entry).status == Status::Ok);
    }
    CHECK(index.size() == 4);

    PolicyConfig policy;
    policy.summary_group_min = 3;
    policy.summary_max_terms = 5;
    PolicyReport report = index.summarize(500, policy);
    CHECK(report.summarized == 1);
    CHECK(index.size() == 1);
    CHECK(index.audit());
    const MemoryEntry & summary = index.entries().front();
    CHECK(summary.key.find("#summary") != std::string::npos);
    CHECK(summary.generation == 1);
    CHECK(summary.parents.size() == 4);
    CHECK(summary.features.sparse.size() <= 5);
    CHECK(summary.importance >= 0.8);
    CHECK(summary.pinned); // a pinned member makes the summary pinned
    CHECK(entry_hash_matches(summary));
    CHECK(report.changed());

    // Group below the minimum is left alone.
    MemoryIndex small(config);
    CHECK(small.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}}), 0.5, 1, "k", "v"))
              .status == Status::Ok);
    CHECK(small.insert(make_entry(2, "b", sparse_vec(8, {{1, 1.0f}}), 0.5, 2, "k", "v"))
              .status == Status::Ok);
    report = small.summarize(10, policy);
    CHECK(report.summarized == 0);
    CHECK(small.size() == 2);
    CHECK(has_prefix(report.nodata, "NODATA:no-summary"));

    // Conflicting claim values stay in separate groups.
    MemoryIndex conflicting(config);
    for (uint64_t i = 1; i <= 3; ++i) {
        CHECK(conflicting.insert(make_entry(i, "c" + std::to_string(i),
                                           sparse_vec(8, {{0, 1.0f}}), 0.5, i,
                                           "k", "value-" + std::to_string(i)))
                  .status == Status::Ok);
    }
    report = conflicting.summarize(10, policy);
    CHECK(report.summarized == 0);
    CHECK(conflicting.size() == 3);

    // Generation cap.
    MemoryIndex capped(config);
    for (uint64_t i = 1; i <= 3; ++i) {
        MemoryEntry entry = make_entry(i, "g" + std::to_string(i), sparse_vec(8, {{0, 1.0f}}),
                                       0.5, i, "k", "v");
        entry.generation = config.max_generation;
        seal_entry(entry);
        CHECK(capped.insert(entry).status == Status::Ok);
    }
    report = capped.summarize(10, policy);
    CHECK(report.summarized == 0);
    CHECK(capped.size() == 3);
}

// -----------------------------------------------------------------------------
// 10. Eviction bounds under sustained load (no unbounded growth)
// -----------------------------------------------------------------------------

void test_eviction_bounds() {
    MemoryConfig config;
    config.max_entries = 16;
    config.max_bytes = 4096;
    config.max_nnz = 8;
    config.max_dim = 32;
    MemoryIndex index(config);

    uint64_t state = 0x123456789abcdefULL;
    auto next = [&state]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state;
    };

    uint32_t accepted = 0;
    for (uint32_t i = 0; i < 3000; ++i) {
        const uint32_t nnz = 1 + static_cast<uint32_t>(next() % config.max_nnz);
        std::vector<std::pair<uint32_t, float>> terms;
        for (uint32_t t = 0; t < nnz; ++t) {
            terms.emplace_back(static_cast<uint32_t>(next() % config.max_dim),
                               static_cast<float>(static_cast<int>(next() % 200) - 100) / 100.0f);
        }
        // Ensure strictly increasing indices for the fixture.
        std::sort(terms.begin(), terms.end(),
                  [](const auto & a, const auto & b) { return a.first < b.first; });
        terms.erase(std::unique(terms.begin(), terms.end(),
                                [](const auto & a, const auto & b) { return a.first == b.first; }),
                    terms.end());
        MemoryEntry entry = make_entry(0, "k" + std::to_string(i), sparse_vec(config.max_dim, terms),
                                       static_cast<double>(next() % 100) / 100.0,
                                       static_cast<uint64_t>(i));
        const InsertResult result = index.insert(entry);
        if (result.status == Status::Ok) {
            ++accepted;
        }
        CHECK(index.size() <= config.max_entries);
        CHECK(index.bytes() <= config.max_bytes);
        CHECK(index.audit());
    }
    CHECK(accepted > 0);
    CHECK(index.stats().evictions > 0);
    CHECK(index.size() > 0);
    CHECK(index.size() <= config.max_entries);

    // A single entry larger than the byte budget is rejected without mutation.
    MemoryConfig tiny;
    tiny.max_entries = 4;
    tiny.max_bytes = 100;
    MemoryIndex tiny_index(tiny);
    InsertResult oversized = tiny_index.insert(make_entry(1, "big", sparse_vec(8, {{0, 1.0f}})));
    CHECK(oversized.status == Status::BudgetExceeded);
    CHECK(oversized.reason.find("entry-exceeds-budget") != std::string::npos);
    CHECK(tiny_index.size() == 0);

    // Repeated replacement of one id stays bounded.
    MemoryConfig replace_config;
    replace_config.max_entries = 4;
    replace_config.max_bytes = 1u << 20;
    MemoryIndex replace_index(replace_config);
    for (uint32_t i = 0; i < 100; ++i) {
        MemoryEntry entry = make_entry(1, "same", sparse_vec(8, {{i % 8, 1.0f}}), 0.5, i);
        entry.payload.assign(i % 32, 'p');
        seal_entry(entry);
        CHECK(replace_index.insert(entry).status == Status::Ok);
        CHECK(replace_index.size() == 1);
        CHECK(replace_index.bytes() <= replace_config.max_bytes);
    }
    CHECK(replace_index.audit());
}

// -----------------------------------------------------------------------------
// 11. Stale / conflicting / quarantined / tampered rejection
// -----------------------------------------------------------------------------

void test_recall_rejections() {
    MemoryConfig config;
    config.max_entries = 32;
    std::vector<MemoryEntry> entries;

    MemoryEntry fresh = make_entry(1, "fresh", sparse_vec(8, {{0, 1.0f}}), 0.9, 10, "state", "on");
    entries.push_back(fresh);

    MemoryEntry stale = make_entry(2, "stale", sparse_vec(8, {{0, 1.0f}}), 0.9, 10, "other", "x");
    stale.valid_from = 5;
    stale.valid_to = 50;
    seal_entry(stale);
    entries.push_back(stale);

    MemoryEntry quarantined = make_entry(3, "quarantined", sparse_vec(8, {{0, 1.0f}}),
                                         0.9, 10, "q", "x");
    quarantined.quarantined = true;
    quarantined.quarantine_reason = "synthetic";
    seal_entry(quarantined);
    entries.push_back(quarantined);

    MemoryEntry tampered = make_entry(4, "tampered", sparse_vec(8, {{0, 1.0f}}),
                                      0.9, 10, "t", "x");
    tampered.payload += " tampered";
    entries.push_back(tampered);

    entries.push_back(make_entry(5, "conflict-low", sparse_vec(8, {{0, 0.9f}}),
                                 0.4, 10, "flag", "a"));
    entries.push_back(make_entry(6, "conflict-high", sparse_vec(8, {{0, 0.8f}}),
                                 0.8, 20, "flag", "b"));
    MemoryEntry unsealed = make_entry(7, "unsealed", sparse_vec(8, {{0, 1.0f}}), 0.9, 10);
    unsealed.content_hash.clear();
    entries.push_back(unsealed);

    RecallQuery query = base_query(sparse_vec(8, {{0, 1.0f}}));
    query.now = 100;
    query.top_k = 16;
    RecallResult result = recall_entries(entries, query, config);
    CHECK(result.status == Status::Ok);
    CHECK(find_hit(result.hits, 1) != nullptr);
    CHECK(find_hit(result.hits, 2) == nullptr);
    CHECK(find_hit(result.hits, 3) == nullptr);
    CHECK(find_hit(result.hits, 4) == nullptr);
    CHECK(find_hit(result.hits, 5) == nullptr);
    CHECK(find_hit(result.hits, 6) != nullptr);
    CHECK(find_hit(result.hits, 7) == nullptr);

    CHECK(find_rejected(result, 2) != nullptr);
    CHECK(find_rejected(result, 2)->disposition == HitDisposition::RejectedStale);
    CHECK(find_rejected(result, 3) != nullptr);
    CHECK(find_rejected(result, 3)->disposition == HitDisposition::RejectedQuarantined);
    CHECK(find_rejected(result, 4) != nullptr);
    CHECK(find_rejected(result, 4)->disposition == HitDisposition::RejectedTampered);
    CHECK(find_rejected(result, 5) != nullptr);
    CHECK(find_rejected(result, 5)->disposition == HitDisposition::RejectedConflict);
    CHECK(find_rejected(result, 7) != nullptr);
    CHECK(find_rejected(result, 7)->disposition == HitDisposition::RejectedTampered);

    CHECK(has_prefix(result.nodata, "NODATA:tampered-entry"));
    CHECK(has_prefix(result.nodata, "NODATA:stale-entry"));
    CHECK(has_prefix(result.nodata, "NODATA:quarantined-entry"));
    CHECK(has_prefix(result.nodata, "NODATA:conflict-entry"));
    CHECK(has_prefix(result.nodata, "NODATA:unsealed-entry"));

    // Explicit opt-in admits stale/quarantined material but never tampered.
    RecallQuery permissive = query;
    permissive.allow_stale = true;
    permissive.allow_quarantined = true;
    permissive.min_score = -10.0;
    permissive.staleness_penalty = 0.0;
    result = recall_entries(entries, permissive, config);
    CHECK(find_hit(result.hits, 2) != nullptr);
    CHECK(find_hit(result.hits, 3) != nullptr);
    CHECK(find_hit(result.hits, 4) == nullptr);
    CHECK(find_hit(result.hits, 7) == nullptr);
    CHECK(find_rejected(result, 4) != nullptr);

    // The index refuses to store tampered or unsealed-invalid entries.
    MemoryIndex index(config);
    InsertResult rejected = index.insert(tampered);
    CHECK(rejected.status == Status::Tampered);
    CHECK(index.size() == 0);
    InsertResult stale_ok = index.insert(stale);
    CHECK(stale_ok.status == Status::Ok); // stored; rejection is a recall-time policy
}

// -----------------------------------------------------------------------------
// 12. Determinism (insertion order, receipts, policy)
// -----------------------------------------------------------------------------

void test_determinism() {
    std::vector<MemoryEntry> entries;
    for (uint64_t i = 1; i <= 12; ++i) {
        entries.push_back(make_entry(i, "entry-" + std::to_string(i),
                                     sparse_vec(8, {{static_cast<uint32_t>(i % 8), 1.0f},
                                                    {static_cast<uint32_t>((i + 3) % 8), 0.5f}}),
                                     static_cast<double>(i % 7) / 7.0,
                                     i * 10, "slot", "v" + std::to_string(i % 3)));
    }

    MemoryConfig config;
    config.max_entries = 64;
    config.max_bytes = 1u << 20;
    MemoryIndex forward(config);
    for (const MemoryEntry & entry : entries) {
        CHECK(forward.insert(entry).status == Status::Ok);
    }
    MemoryIndex reverse(config);
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        CHECK(reverse.insert(*it).status == Status::Ok);
    }
    MemoryIndex repeat(config);
    for (const MemoryEntry & entry : entries) {
        CHECK(repeat.insert(entry).status == Status::Ok);
    }

    CHECK(forward.receipt() == reverse.receipt());
    CHECK(forward.receipt() == repeat.receipt());
    CHECK(is_hex64(forward.receipt()));

    RecallQuery query = base_query(sparse_vec(8, {{1, 1.0f}, {4, 0.5f}}));
    query.now = 500;
    const RecallResult a = forward.recall(query);
    const RecallResult b = reverse.recall(query);
    CHECK(a.receipt == b.receipt);
    CHECK(a.hits.size() == b.hits.size());
    for (size_t i = 0; i < std::min(a.hits.size(), b.hits.size()); ++i) {
        CHECK(a.hits[i].entry_id == b.hits[i].entry_id);
        CHECK(a.hits[i].score == b.hits[i].score);
    }

    PolicyConfig policy;
    policy.consolidate_similarity = 0.80;
    const PolicyReport decay_a = forward.decay(900, policy);
    const PolicyReport decay_b = reverse.decay(900, policy);
    CHECK(decay_a.after_receipt == decay_b.after_receipt);
    CHECK(forward.receipt() == reverse.receipt());

    const PolicyReport consolidate_a = forward.consolidate(900, policy);
    const PolicyReport consolidate_b = reverse.consolidate(900, policy);
    CHECK(consolidate_a.consolidated == consolidate_b.consolidated);
    CHECK(consolidate_a.after_receipt == consolidate_b.after_receipt);
    CHECK(forward.receipt() == reverse.receipt());

    const PolicyReport summary_a = forward.summarize(900, policy);
    const PolicyReport summary_b = reverse.summarize(900, policy);
    CHECK(summary_a.summarized == summary_b.summarized);
    CHECK(summary_a.after_receipt == summary_b.after_receipt);
    CHECK(forward.receipt() == reverse.receipt());
    CHECK(forward.audit());
    CHECK(reverse.audit());

    const RecallResult after_a = forward.recall(query);
    const RecallResult after_b = reverse.recall(query);
    CHECK(after_a.receipt == after_b.receipt);
}

// -----------------------------------------------------------------------------
// 13. Empty / degenerate typed NODATA
// -----------------------------------------------------------------------------

void test_degenerate() {
    MemoryIndex empty;
    CHECK(empty.size() == 0);
    CHECK(empty.bytes() == 0);
    CHECK(is_hex64(empty.receipt()));
    CHECK(empty.audit());
    MemoryIndex empty2;
    CHECK(empty.receipt() == empty2.receipt());

    RecallQuery query = base_query(sparse_vec(8, {{0, 1.0f}}));
    RecallResult result = empty.recall(query);
    CHECK(result.status == Status::NoData);
    CHECK(has_prefix(result.nodata, "NODATA:empty-index"));
    CHECK(is_hex64(result.receipt));

    FeatureVector empty_features;
    query = base_query(empty_features);
    result = empty.recall(query);
    CHECK(result.status == Status::NoData);
    CHECK(has_prefix(result.nodata, "NODATA:invalid-query:empty-dim"));

    FeatureVector zero_norm;
    zero_norm.dim = 8;
    zero_norm.encoding = VectorEncoding::Sparse;
    query = base_query(zero_norm);
    result = empty.recall(query);
    CHECK(has_prefix(result.nodata, "NODATA:zero-norm-query"));

    query = base_query(sparse_vec(8, {{0, 1.0f}}));
    query.top_k = 0;
    result = empty.recall(query);
    CHECK(has_prefix(result.nodata, "NODATA:invalid-query:top-k-zero"));

    query = base_query(sparse_vec(8, {{0, 1.0f}}));
    query.importance_weight = -1.0;
    result = empty.recall(query);
    CHECK(has_prefix(result.nodata, "NODATA:invalid-query:weight-out-of-range"));

    // Dimension mismatch is reported per entry and ends in no-match.
    MemoryConfig config;
    MemoryIndex index(config);
    CHECK(index.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}}))).status == Status::Ok);
    query = base_query(sparse_vec(4, {{0, 1.0f}}));
    result = index.recall(query);
    CHECK(result.status == Status::NoData);
    CHECK(has_prefix(result.nodata, "NODATA:no-match"));
    CHECK(has_prefix(result.nodata, "NODATA:shape-mismatch"));

    // Invalid config fails closed at insert.
    MemoryConfig bad;
    bad.max_entries = 0;
    CHECK(!config_valid(bad));
    MemoryIndex bad_index(bad);
    InsertResult rejected = bad_index.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}})));
    CHECK(rejected.status == Status::NoData);
    CHECK(rejected.reason.find("invalid-config") != std::string::npos);
    CHECK(bad_index.size() == 0);

    // Invalid entries fail closed with typed reasons.
    MemoryEntry degenerate;
    degenerate.key = "degenerate";
    degenerate.importance = 0.5;
    InsertResult shape = index.insert(degenerate);
    CHECK(shape.status == Status::ShapeMismatch);
    CHECK(shape.reason.find("NODATA:invalid-shape:empty-dim") != std::string::npos);

    MemoryEntry no_key = make_entry(2, "", sparse_vec(8, {{0, 1.0f}}));
    InsertResult invalid = index.insert(no_key);
    CHECK(invalid.status == Status::Invalid);
    CHECK(invalid.reason.find("NODATA:invalid-entry:empty-key") != std::string::npos);

    // Policy operations on an empty index are typed no-ops.
    PolicyReport report = empty.consolidate(1, PolicyConfig{});
    CHECK(has_prefix(report.nodata, "NODATA:empty-index"));
    report = empty.summarize(1, PolicyConfig{});
    CHECK(has_prefix(report.nodata, "NODATA:empty-index"));
}

// -----------------------------------------------------------------------------
// 14. Combined policy pass
// -----------------------------------------------------------------------------

void test_apply_policy() {
    MemoryConfig config;
    config.max_nnz = 16;
    config.max_generation = 4;
    MemoryIndex index(config);
    CHECK(index.insert(make_entry(1, "a", sparse_vec(8, {{0, 1.0f}, {1, 0.2f}}),
                                  0.9, 10, "topic", "v")).status == Status::Ok);
    CHECK(index.insert(make_entry(2, "b", sparse_vec(8, {{0, 1.0f}, {1, 0.4f}}),
                                  0.6, 20, "topic", "v")).status == Status::Ok);
    CHECK(index.insert(make_entry(3, "c", sparse_vec(8, {{0, 1.0f}, {1, 0.6f}}),
                                  0.3, 30, "topic", "v")).status == Status::Ok);

    PolicyConfig policy;
    policy.decay_half_life = 1000.0;
    policy.consolidate_similarity = 0.99; // similar but below the merge line
    policy.summary_group_min = 3;
    policy.summary_max_terms = 4;

    const std::string before = index.receipt();
    const PolicyReport report = index.apply_policy(2000, policy);
    CHECK(report.changed());
    CHECK(report.before_receipt == before);
    CHECK(report.after_receipt == index.receipt());
    CHECK(report.decayed == 3);
    CHECK(report.consolidated == 0);
    CHECK(report.summarized == 1);
    CHECK(index.size() == 1);
    CHECK(index.audit());
    CHECK(index.entries().front().generation == 1);
    CHECK(index.entries().front().features.sparse.size() <= 4);
    CHECK(index.entries().front().importance >= policy.decay_floor);
}

// -----------------------------------------------------------------------------
// 15. Quantized recall
// -----------------------------------------------------------------------------
void test_quantized_recall() {
    MemoryConfig config;
    config.max_dim = 8;
    MemoryIndex index(config);
    const FeatureVector quantized = quantized_vec(4, {64, 127, 0, 0}, 2.0f / 127.0f);
    CHECK(index.insert(make_entry(1, "quantized", quantized, 0.8, 10)).status == Status::Ok);

    RecallQuery query = base_query(sparse_vec(4, {{0, 1.0f}, {1, 2.0f}}));
    RecallResult result = index.recall(query);
    CHECK(result.status == Status::Ok);
    CHECK(!result.hits.empty());
    CHECK(result.hits.front().entry_id == 1);
    CHECK(result.hits.front().similarity > 0.999);

    // Mixed-encoding cosine never returns NaN and stays bounded.
    const double mixed = feature_cosine(quantized, sparse_vec(4, {{1, 1.0f}}));
    CHECK(mixed >= -1.0 && mixed <= 1.0);
    CHECK(mixed == mixed);
}

} // namespace

int main() {
    test_sha256();
    test_feature_guards();
    test_entry_validation_and_receipt();
    test_insert_recall();
    test_recall_quality_vs_control();
    test_pinned_and_important_retention();
    test_decay_invariants();
    test_consolidation_invariants();
    test_summary_invariants();
    test_eviction_bounds();
    test_recall_rejections();
    test_determinism();
    test_degenerate();
    test_apply_policy();
    test_quantized_recall();

    std::printf("episodic_memory: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
