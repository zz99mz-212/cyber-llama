// Standalone C++17 unit test for cyber_llama::working_memory.
//
// SYNTHETIC fixtures only. The latent stream, controls, targets, anchors,
// OOD queries and tamper strings are all constructed in this test; no physical
// or quantum claim is made. The test covers SHA/receipt determinism, guards on
// invalid/missing/non-finite/over-budget/tamper state, bounded capacity and
// byte eviction, pinned/evidence preservation, reconstruction error accounting
// and exact spill pointers, low-rank/keyframe/anchor encodings, attention-
// weighted consolidation, serialization round-trip and matched naive
// truncation / LRU / full-memory controls at an equal byte budget.

#include "cyber_llama/working_memory.hpp"

#include <algorithm>
#include <cmath>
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

using namespace cyber_llama::working_memory;

uint64_t det64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::vector<float> unit_random(uint32_t dim, uint64_t seed) {
    std::vector<float> v(dim, 0.0f);
    uint64_t s = seed;
    for (uint32_t i = 0; i < dim; ++i) {
        const uint64_t h = det64(s + i * 0x100000001b3ULL);
        const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>(u * 2.0 - 1.0);
    }
    const double n = std::sqrt(vec_norm_sq(v));
    if (n > 0.0) {
        for (float & x : v) {
            x = static_cast<float>(static_cast<double>(x) / n);
        }
    }
    return v;
}

std::vector<float> noisy(const std::vector<float> & base, uint64_t seed,
                         double noise_scale) {
    const std::vector<float> n = unit_random(static_cast<uint32_t>(base.size()), seed);
    std::vector<float> out(base.size(), 0.0f);
    for (std::size_t i = 0; i < base.size(); ++i) {
        out[i] = static_cast<float>(static_cast<double>(base[i]) +
                                    noise_scale * static_cast<double>(n[i]));
    }
    const double norm = std::sqrt(vec_norm_sq(out));
    if (norm > 0.0) {
        for (float & x : out) {
            x = static_cast<float>(static_cast<double>(x) / norm);
        }
    }
    return out;
}

bool has_prefix(const std::string & value, const std::string & prefix) {
    return value.compare(0, prefix.size(), prefix) == 0;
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

StateInput make_input(std::vector<float> latent, std::string key,
                      std::string summary, double salience, uint64_t tick) {
    StateInput in;
    in.latent = std::move(latent);
    in.key = std::move(key);
    in.summary = std::move(summary);
    in.provenance = "synthetic-stream";
    in.salience = salience;
    in.stream_tick = tick;
    return in;
}

Config base_config() {
    Config c;
    c.dim = 128;
    c.max_slots = 16;
    c.max_bytes = 5120;
    c.sketch_rank = 16;
    c.max_summary_bytes = 64;
    c.max_key_bytes = 32;
    c.max_provenance_bytes = 32;
    c.max_parents = 8;
    c.max_pinned = 4;
    c.max_spill_pointers = 6;
    c.keyframe_salience = 0.75;
    c.merge_similarity = 0.82;
    c.age_decay = 0.002;
    return c;
}

// -----------------------------------------------------------------------------
// 1. SHA-256, status typing and config guards
// -----------------------------------------------------------------------------

void test_primitives_and_config_guards() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_hex64(sha256_hex("synthetic-working-memory")));
    CHECK(sha256_hex("a") != sha256_hex("b"));

    CHECK(typed_status(Status::Ok, "x") == "OK");
    CHECK(typed_status(Status::NoData, "empty-memory") == "NODATA:empty-memory");
    CHECK(typed_status(Status::Missing, "missing-id") == "NODATA:missing-id");
    CHECK(typed_status(Status::Invalid, "key-bounds") == "RED:key-bounds");
    CHECK(typed_status(Status::NonFinite, "nonfinite-latent") ==
          "RED:nonfinite-latent");
    CHECK(typed_status(Status::BudgetExceeded, "byte-budget") ==
          "RED:byte-budget");
    CHECK(typed_status(Status::Tampered, "slot-hash") == "RED:tamper:slot-hash");

    CHECK(validate_config(Config{}).ok());
    Config bad = base_config();
    bad.dim = 0;
    const StatusInfo dim_bad = validate_config(bad);
    CHECK(!dim_bad.ok());
    CHECK(dim_bad.status == Status::Invalid);
    CHECK(has_prefix(dim_bad.typed(), "RED:"));
    bad = base_config();
    bad.sketch_rank = bad.dim + 1;
    CHECK(!validate_config(bad).ok());
    bad = base_config();
    bad.max_bytes = 0;
    CHECK(!validate_config(bad).ok());
    bad = base_config();
    bad.merge_similarity = std::nan("");
    CHECK(!validate_config(bad).ok());

    WorkingMemory invalid_wm(bad);
    CHECK(!invalid_wm.config_status().ok());
    CHECK(has_prefix(invalid_wm.config_status().typed(), "RED:"));
    AdmitResult ar;
    const StatusInfo as = invalid_wm.admit(
        make_input(unit_random(128, 1), "k", "s", 0.5, 1), &ar);
    CHECK(!as.ok());
    CHECK(has_prefix(ar.status.typed(), "RED:"));
}

// -----------------------------------------------------------------------------
// 2. Input/query guards, budget errors and missing ids
// -----------------------------------------------------------------------------

void test_input_budget_and_missing_guards() {
    Config cfg = base_config();
    cfg.max_bytes = 100; // smaller than any slot's fixed metadata
    WorkingMemory wm(cfg);
    CHECK(wm.init(cfg).ok());
    const std::string initial_receipt = wm.receipt_sha256();
    const std::vector<float> v = unit_random(cfg.dim, 11);

    AdmitResult ar;
    StateInput in = make_input(v, "guarded", "synthetic guard", 0.5, 1);
    StatusInfo st = wm.admit(in, &ar);
    CHECK(!st.ok());
    CHECK(st.status == Status::BudgetExceeded);
    CHECK(has_prefix(ar.status.typed(), "RED:"));
    CHECK(wm.slot_count() == 0u);
    CHECK(wm.bytes_used() == 0u);
    CHECK(wm.receipt_sha256() == initial_receipt);

    // Invalid config shapes and non-finite guards on a normally-sized manager.
    WorkingMemory good(base_config());
    ar = AdmitResult{};
    StateInput wrong_dim = make_input(std::vector<float>(7, 0.1f), "k", "s", 0.5, 1);
    st = good.admit(wrong_dim, &ar);
    CHECK(st.status == Status::ShapeMismatch);
    CHECK(has_prefix(ar.status.typed(), "RED:shape-mismatch"));

    std::vector<float> nan_vec = v;
    nan_vec[3] = std::nanf("");
    st = good.admit(make_input(nan_vec, "k", "s", 0.5, 1), &ar);
    CHECK(st.status == Status::NonFinite);
    CHECK(has_prefix(ar.status.typed(), "RED:nonfinite"));

    std::vector<float> inf_vec = v;
    inf_vec[5] = std::numeric_limits<float>::infinity();
    st = good.admit(make_input(inf_vec, "k", "s", 0.5, 1), &ar);
    CHECK(st.status == Status::NonFinite);

    st = good.admit(make_input(v, "k", "s", 1.5, 1), &ar);
    CHECK(st.status == Status::Invalid);
    CHECK(has_prefix(ar.status.typed(), "RED:"));

    st = good.admit(make_input(v, "k", "s", std::nan(""), 1), &ar);
    CHECK(st.status == Status::NonFinite);

    st = good.admit(make_input(v, "", "s", 0.5, 1), &ar);
    CHECK(st.status == Status::Invalid);
    st = good.admit(make_input(v, std::string(40, 'k'), "s", 0.5, 1), &ar);
    CHECK(st.status == Status::Invalid);
    st = good.admit(make_input(v, "k", std::string(80, 's'), 0.5, 1), &ar);
    CHECK(st.status == Status::Invalid);
    CHECK(good.slot_count() == 0u);

    // Empty memory query is typed NODATA, not an empty success.
    Query q;
    q.latent = v;
    q.top_k = 3;
    QueryResult qr = good.query(q);
    CHECK(!qr.status.ok());
    CHECK(qr.status.status == Status::NoData);
    CHECK(has_prefix(qr.status.typed(), "NODATA:"));
    CHECK(qr.hits.empty());

    // Admit one low-rank record and check query/reconstruct guards.
    in = make_input(v, "one", "synthetic one", 0.25, 1);
    st = good.admit(in, &ar);
    CHECK(st.ok());
    CHECK(ar.id == 1u);
    CHECK(ar.encoding == Encoding::LowRank);

    q.latent = std::vector<float>(7, 0.0f);
    qr = good.query(q);
    CHECK(qr.status.status == Status::ShapeMismatch);
    CHECK(has_prefix(qr.status.typed(), "RED:"));
    q.latent = nan_vec;
    qr = good.query(q);
    CHECK(qr.status.status == Status::NonFinite);
    q.latent = std::vector<float>(cfg.dim, 0.0f);
    qr = good.query(q);
    CHECK(qr.status.status == Status::Invalid);
    CHECK(has_prefix(qr.status.typed(), "RED:zero-query"));
    q.latent = v;
    q.top_k = 0;
    qr = good.query(q);
    CHECK(qr.status.status == Status::Invalid);
    q.top_k = 3;

    ReconstructResult rr = good.reconstruct(9999);
    CHECK(!rr.status.ok());
    CHECK(rr.status.status == Status::Missing);
    CHECK(has_prefix(rr.status.typed(), "NODATA:missing-id"));

    SpillPointer sp;
    st = good.evict(9999, &sp);
    CHECK(!st.ok());
    CHECK(has_prefix(st.typed(), "NODATA:missing-id"));

    // Pinned quota refusal leaves state untouched.
    Config pin_cfg = base_config();
    pin_cfg.max_pinned = 1;
    WorkingMemory pinned_wm(pin_cfg);
    StateInput p1 = make_input(unit_random(cfg.dim, 21), "pin:1", "pinned one", 0.4, 1);
    p1.pinned = true;
    AdmitResult par;
    CHECK(pinned_wm.admit(p1, &par).ok());
    const uint64_t pin_id = par.id;
    const std::string receipt_before = pinned_wm.receipt_sha256();
    StateInput p2 = make_input(unit_random(cfg.dim, 22), "pin:2", "pinned two", 0.4, 2);
    p2.evidence = true;
    st = pinned_wm.admit(p2, &par);
    CHECK(!st.ok());
    CHECK(st.status == Status::BudgetExceeded);
    CHECK(has_prefix(st.typed(), "RED:pin-quota"));
    CHECK(pinned_wm.receipt_sha256() == receipt_before);
    CHECK(pinned_wm.slot_count() == 1u);

    // Protected slots refuse explicit eviction.
    st = pinned_wm.evict(pin_id, &sp);
    CHECK(!st.ok());
    CHECK(has_prefix(st.typed(), "RED:protected-slot"));
    CHECK(pinned_wm.slot_count() == 1u);
}

// -----------------------------------------------------------------------------
// 3. Encoding, reconstruction error accounting, spill pointers, tamper
// -----------------------------------------------------------------------------

void test_encodings_error_and_tamper() {
    Config cfg = base_config();
    cfg.merge_similarity = 0.999; // avoid merge for targeted encoding checks
    WorkingMemory wm(cfg);
    CHECK(wm.init(cfg).ok());

    const std::vector<float> base = unit_random(cfg.dim, 31);
    const std::vector<float> other = unit_random(cfg.dim, 32);

    // Anchor (exact)
    StateInput anchor = make_input(base, "anchor:1", "synthetic anchor", 0.3, 10);
    anchor.pinned = true;
    AdmitResult anchor_ar;
    CHECK(wm.admit(anchor, &anchor_ar).ok());
    CHECK(anchor_ar.encoding == Encoding::AnchorFloat);
    ReconstructResult anchor_rr = wm.reconstruct(anchor_ar.id);
    CHECK(anchor_rr.status.ok());
    CHECK(anchor_rr.latent == base);
    CHECK(anchor_rr.recon_sq_error == 0.0);
    CHECK(anchor_rr.relative_recon_error == 0.0);
    CHECK(anchor_rr.spill.source_id == anchor_ar.id);
    CHECK(anchor_rr.spill.stream_tick == 10u);
    CHECK(anchor_rr.spill.byte_offset == (anchor_ar.id - 1u) * cfg.dim * 4u);
    CHECK(anchor_rr.spill.exact_bytes == static_cast<uint64_t>(cfg.dim) * 4u);
    CHECK(anchor_rr.spill.content_fingerprint == vector_fingerprint(base));

    // Keyframe int8 (salient, lossy but high fidelity)
    StateInput key_in = make_input(noisy(base, 77, 0.02), "key:1",
                                  "synthetic keyframe", 0.9, 11);
    AdmitResult key_ar;
    CHECK(wm.admit(key_in, &key_ar).ok());
    CHECK(key_ar.encoding == Encoding::KeyframeInt8);
    ReconstructResult key_rr = wm.reconstruct(key_ar.id);
    CHECK(key_rr.status.ok());
    CHECK(key_rr.latent != key_in.latent);
    const double key_actual = vec_sq_error(key_in.latent, key_rr.latent);
    CHECK(std::fabs(key_actual - key_rr.recon_sq_error) <=
          1e-9 + 1e-5 * std::max(1.0, key_actual));
    CHECK(key_rr.recon_sq_error > 0.0);
    CHECK(key_rr.relative_recon_error > 0.0);
    CHECK(key_rr.relative_recon_error < 0.05);
    CHECK(key_rr.cumulative_loss_sq_error >= key_rr.recon_sq_error);
    CHECK(vec_cosine(key_in.latent, key_rr.latent) > 0.99);
    CHECK(key_rr.spill.content_fingerprint == vector_fingerprint(key_in.latent));
    CHECK(key_rr.spill.stream_tick == 11u);

    // Low-rank sketch (lossy, more compressed than keyframe)
    StateInput lr_in = make_input(other, "low:1", "synthetic lowrank", 0.2, 12);
    AdmitResult lr_ar;
    CHECK(wm.admit(lr_in, &lr_ar).ok());
    CHECK(lr_ar.encoding == Encoding::LowRank);
    CHECK(lr_ar.slot_bytes < key_ar.slot_bytes);
    CHECK(key_ar.slot_bytes < anchor_ar.slot_bytes);
    ReconstructResult lr_rr = wm.reconstruct(lr_ar.id);
    CHECK(lr_rr.status.ok());
    CHECK(lr_rr.latent.size() == cfg.dim);
    const double lr_actual = vec_sq_error(lr_in.latent, lr_rr.latent);
    CHECK(std::fabs(lr_actual - lr_rr.recon_sq_error) <=
          1e-9 + 1e-5 * std::max(1.0, lr_actual));
    CHECK(lr_rr.recon_sq_error > 1e-6);
    CHECK(lr_rr.relative_recon_error > 0.1);
    CHECK(lr_rr.cumulative_loss_sq_error >= lr_rr.recon_sq_error);

    const Stats st = wm.stats();
    CHECK(st.slot_count == 3u);
    CHECK(st.anchor_slots == 1u);
    CHECK(st.keyframe_slots == 1u);
    CHECK(st.low_rank_slots == 1u);
    CHECK(st.protected_slots == 1u);
    CHECK(st.total_cumulative_loss_sq_error >= st.total_recon_sq_error);
    CHECK(st.bytes_used == wm.bytes_used());
    CHECK(st.bytes_used <= cfg.max_bytes);

    // OOD finite input is accepted (with accounted error); nonfinite rejected.
    std::vector<float> ood(cfg.dim, 0.0f);
    for (std::size_t i = 0; i < ood.size(); ++i) {
        ood[i] = static_cast<float>((i % 2 == 0 ? 1.0 : -1.0) * 1e10);
    }
    StateInput ood_in = make_input(ood, "ood:1", "synthetic ood finite", 0.2, 13);
    AdmitResult ood_ar;
    StatusInfo ood_st = wm.admit(ood_in, &ood_ar);
    CHECK(ood_st.ok());
    ReconstructResult ood_rr = wm.reconstruct(ood_ar.id);
    CHECK(ood_rr.status.ok());
    CHECK(std::isfinite(ood_rr.recon_sq_error));
    CHECK(ood_rr.cumulative_loss_sq_error >= ood_rr.recon_sq_error);

    // OOD query away from all stored concepts -> typed NODATA no-match.
    const std::vector<float> ood_query = unit_random(cfg.dim, 9999);
    Query oq;
    oq.latent = ood_query;
    oq.top_k = 3;
    oq.now_tick = 100;
    oq.min_similarity = 0.55;
    QueryResult oqr = wm.query(oq);
    CHECK(!oqr.status.ok());
    CHECK(oqr.status.status == Status::NoData);
    CHECK(has_prefix(oqr.status.typed(), "NODATA:"));
    CHECK(oqr.hits.empty());
    CHECK(is_hex64(oqr.receipt_sha256));

    // Tamper detection on a copied slot (mutating content invalidates hash).
    std::vector<Slot> slot_copy = wm.slots();
    CHECK(!slot_copy.empty());
    CHECK(verify_slot(slot_copy[0], cfg).ok());
    slot_copy[0].summary.push_back('!');
    StatusInfo tamper = verify_slot(slot_copy[0], cfg);
    CHECK(!tamper.ok());
    CHECK(tamper.status == Status::Tampered);
    CHECK(has_prefix(tamper.typed(), "RED:tamper"));
    CHECK(tamper.typed() == "RED:tamper:slot-hash");
    slot_copy = wm.slots();
    slot_copy[0].codes.push_back(1);
    tamper = verify_slot(slot_copy[0], cfg);
    CHECK(!tamper.ok());

    // Snapshot round-trip and snapshot tamper detection.
    const std::string snap = wm.serialize_state();
    const std::string receipt = wm.receipt_sha256();
    WorkingMemory restored;
    CHECK(restored.deserialize_state(snap).ok());
    CHECK(restored.receipt_sha256() == receipt);
    CHECK(restored.bytes_used() == wm.bytes_used());
    CHECK(restored.slot_count() == wm.slot_count());

    std::string tampered_snap = snap;
    tampered_snap[tampered_snap.size() / 2] ^= 0x01;
    const Stats before = wm.stats();
    const std::string before_receipt = wm.receipt_sha256();
    StatusInfo dst = wm.deserialize_state(tampered_snap);
    CHECK(!dst.ok());
    CHECK(dst.status == Status::Tampered);
    CHECK(has_prefix(dst.typed(), "RED:tamper"));
    CHECK(wm.receipt_sha256() == before_receipt);
    CHECK(wm.stats().slot_count == before.slot_count);
    CHECK(wm.stats().bytes_used == before.bytes_used);
}

// -----------------------------------------------------------------------------
// 4. Attention-weighted consolidation and exact eviction spills
// -----------------------------------------------------------------------------

void test_consolidation_and_spill() {
    Config cfg = base_config();
    cfg.dim = 64;
    cfg.sketch_rank = 16;
    cfg.max_slots = 8;
    cfg.max_bytes = 8192;
    cfg.max_spill_pointers = 8;
    cfg.enable_keyframes = false;
    cfg.keyframe_salience = 1.0;
    cfg.merge_similarity = 0.82;

    const std::vector<float> dir = unit_random(cfg.dim, 51);
    std::vector<float> perp = unit_random(cfg.dim, 52);
    const double proj = vec_dot(perp, dir);
    for (std::size_t i = 0; i < perp.size(); ++i) {
        perp[i] = static_cast<float>(static_cast<double>(perp[i]) - proj * static_cast<double>(dir[i]));
    }
    const double pnorm = std::sqrt(vec_norm_sq(perp));
    for (float & x : perp) {
        x = static_cast<float>(static_cast<double>(x) / pnorm);
    }
    std::vector<float> a(dir.size(), 0.0f);
    std::vector<float> b(dir.size(), 0.0f);
    for (std::size_t i = 0; i < dir.size(); ++i) {
        a[i] = static_cast<float>(static_cast<double>(dir[i]) + 0.08 * static_cast<double>(perp[i]));
        b[i] = static_cast<float>(static_cast<double>(dir[i]) - 0.08 * static_cast<double>(perp[i]));
    }
    a = noisy(a, 101, 0.0);
    b = noisy(b, 102, 0.0);

    WorkingMemory wm(cfg);
    CHECK(wm.init(cfg).ok());
    AdmitResult r1;
    CHECK(wm.admit(make_input(a, "a", "synthetic a", 0.9, 1), &r1).ok());
    CHECK(!r1.merged);
    AdmitResult r2;
    CHECK(wm.admit(make_input(b, "b", "synthetic b", 0.2, 2), &r2).ok());
    CHECK(r2.merged);
    CHECK(r2.merged_into == r1.id);
    CHECK(r2.id == r1.id);
    CHECK(wm.slot_count() == 1u);
    CHECK(r2.overflow_spills.size() == 1u);
    CHECK(r2.overflow_spills[0].source_id == r1.id);
    CHECK(r2.overflow_spills[0].content_fingerprint == vector_fingerprint(a));
    CHECK(wm.spill_log().size() == 1u);
    CHECK(wm.spill_log()[0].content_fingerprint == vector_fingerprint(a));
    CHECK(wm.stats().total_merged == 1u);

    Slot merged;
    CHECK(wm.find_slot(r1.id, &merged));
    CHECK(merged.parents.size() == 1u);
    CHECK(merged.parents[0] == 2u); // candidate source id retained in lineage
    CHECK(merged.spill.source_id == 2u);
    CHECK(merged.spill.content_fingerprint == vector_fingerprint(b));
    CHECK(std::fabs(merged.source_weight - 1.1) < 1e-9);
    CHECK(merged.merge_count == 2u);
    CHECK(merged.cumulative_loss_sq_error > merged.recon_sq_error);
    CHECK(merged.summary.find("synthetic a") != std::string::npos);
    CHECK(merged.summary.find("synthetic b") != std::string::npos);

    ReconstructResult merged_rr = wm.reconstruct(r1.id);
    CHECK(merged_rr.status.ok());
    CHECK(vec_cosine(merged_rr.latent, a) > vec_cosine(merged_rr.latent, b));
    CHECK(vec_cosine(merged_rr.latent, dir) > 0.45);

    // Explicit consolidation API also merges similar unprotected slots.
    Config cfg2 = cfg;
    cfg2.enable_consolidation = false; // suppress auto-merge on admission
    WorkingMemory wm2(cfg2);
    CHECK(wm2.init(cfg2).ok());
    AdmitResult s1;
    AdmitResult s2;
    CHECK(wm2.admit(make_input(a, "a", "synthetic a", 0.8, 1), &s1).ok());
    CHECK(wm2.admit(make_input(b, "b", "synthetic b", 0.3, 2), &s2).ok());
    CHECK(!s1.merged && !s2.merged);
    CHECK(wm2.slot_count() == 2u);
    ConsolidateResult cr = wm2.consolidate_once();
    CHECK(cr.status.ok());
    CHECK(cr.merged_count == 1u);
    CHECK(wm2.slot_count() == 1u);
    CHECK(cr.kept_id == s1.id);
    CHECK(cr.absorbed_id == s2.id);
    CHECK(cr.absorbed_spill.content_fingerprint == vector_fingerprint(b));
    CHECK(cr.similarity >= cfg2.merge_similarity);
    ConsolidateResult no_more = wm2.consolidate_once();
    CHECK(!no_more.status.ok());
    CHECK(no_more.status.status == Status::NoData);
    CHECK(has_prefix(no_more.status.typed(), "NODATA:"));

    // Capacity/byte eviction with unique low-rank records, exact spill pointers.
    Config cap = base_config();
    cap.max_slots = 5;
    cap.max_bytes = 2400;
    cap.max_spill_pointers = 4;
    cap.merge_similarity = 0.99;
    WorkingMemory bounded(cap);
    CHECK(bounded.init(cap).ok());
    std::vector<StateInput> stream;
    uint64_t max_spills = 0;
    uint32_t saw_eviction = 0;
    for (uint64_t i = 0; i < 40; ++i) {
        StateInput in = make_input(unit_random(cap.dim, 700 + i), "u:" + std::to_string(i),
                                   "synthetic unique " + std::to_string(i),
                                   0.1 + 0.01 * static_cast<double>(i % 5), i);
        stream.push_back(in);
        AdmitResult ar;
        StatusInfo st = bounded.admit(in, &ar);
        CHECK(st.ok());
        CHECK(bounded.slot_count() <= cap.max_slots);
        CHECK(bounded.bytes_used() <= cap.max_bytes);
        CHECK(bounded.spill_log().size() <= cap.max_spill_pointers);
        max_spills = std::max<uint64_t>(max_spills, bounded.spill_log().size());
        if (ar.evicted_count > 0 || !ar.overflow_spills.empty()) {
            saw_eviction += ar.evicted_count;
        }
        for (const SpillPointer & sp : ar.overflow_spills) {
            CHECK(sp.valid());
            CHECK(sp.source_id >= 1u && sp.source_id <= stream.size());
            const StateInput & src = stream[static_cast<std::size_t>(sp.source_id - 1u)];
            CHECK(sp.stream_tick == src.stream_tick);
            CHECK(sp.byte_offset == (sp.source_id - 1u) * cap.dim * 4u);
            CHECK(sp.exact_bytes == static_cast<uint64_t>(cap.dim) * 4u);
            CHECK(sp.content_fingerprint == vector_fingerprint(src.latent));
        }
    }
    CHECK(saw_eviction > 0u);
    CHECK(bounded.stats().total_evicted > 0u);
    CHECK(max_spills <= cap.max_spill_pointers);
    CHECK(bounded.stats().bytes_used <= cap.max_bytes);
    CHECK(bounded.verify_integrity().ok());

    // Deterministic state/reset behavior: replay yields the same receipt.
    const std::string receipt = bounded.receipt_sha256();
    const std::string serialized = bounded.serialize_state();
    CHECK(bounded.reset().ok());
    CHECK(bounded.slot_count() == 0u);
    CHECK(bounded.bytes_used() == 0u);
    for (const StateInput & in : stream) {
        AdmitResult ar;
        CHECK(bounded.admit(in, &ar).ok());
    }
    CHECK(bounded.receipt_sha256() == receipt);
    CHECK(bounded.serialize_state() == serialized);
}

// -----------------------------------------------------------------------------
// 5. Synthetic long-horizon stream: compressed vs naive controls
// -----------------------------------------------------------------------------

struct SyntheticEvent {
    StateInput input;
    int concept_id = -1;
    bool target = false;
    bool anchor = false;
};

struct StreamWorld {
    Config cfg;
    std::vector<SyntheticEvent> events;
    std::vector<std::size_t> targets;
    std::vector<std::size_t> anchors;
};

StreamWorld build_synthetic_world() {
    StreamWorld w;
    w.cfg = base_config();
    const uint32_t dim = w.cfg.dim;

    std::vector<std::vector<float>> bg;
    for (uint64_t k = 0; k < 4; ++k) {
        bg.push_back(unit_random(dim, 1000 + k * 37));
    }
    std::vector<std::vector<float>> targets;
    for (uint64_t k = 0; k < 6; ++k) {
        targets.push_back(unit_random(dim, 5000 + k * 53));
    }
    const std::vector<float> anchor0 = unit_random(dim, 9001);
    const std::vector<float> anchor1 = unit_random(dim, 9002);

    const std::vector<uint64_t> target_ticks = {10, 25, 40, 55, 70, 85};

    for (uint64_t tick = 0; tick < 180; ++tick) {
        SyntheticEvent ev;
        if (tick == 5) {
            ev.input = make_input(noisy(anchor0, tick + 31, 0.005),
                                  "anchor:pin5",
                                  "synthetic pinned anchor tick=5", 0.35, tick);
            ev.input.pinned = true;
            ev.anchor = true;
            w.anchors.push_back(w.events.size());
        } else if (tick == 15) {
            ev.input = make_input(noisy(anchor1, tick + 41, 0.005),
                                  "anchor:ev15",
                                  "synthetic evidence tick=15", 0.30, tick);
            ev.input.evidence = true;
            ev.anchor = true;
            w.anchors.push_back(w.events.size());
        } else if (std::find(target_ticks.begin(), target_ticks.end(), tick) !=
                   target_ticks.end()) {
            const std::size_t idx = static_cast<std::size_t>(
                std::find(target_ticks.begin(), target_ticks.end(), tick) -
                target_ticks.begin());
            ev.input = make_input(noisy(targets[idx], tick + 101, 0.02),
                                  "salient:" + std::to_string(tick),
                                  "synthetic target tick=" + std::to_string(tick),
                                  0.92, tick);
            ev.target = true;
            w.targets.push_back(w.events.size());
        } else {
            const std::size_t ci = static_cast<std::size_t>(tick % 4u);
            ev.concept_id = static_cast<int>(ci);
            ev.input = make_input(noisy(bg[ci], tick + 501, 0.03),
                                  "bg:" + std::to_string(tick),
                                  "synthetic bg tick=" + std::to_string(tick),
                                  0.18, tick);
        }
        w.events.push_back(std::move(ev));
    }
    return w;
}

struct ControlItem {
    StateInput input;
    uint64_t bytes = 0;
    uint64_t last_use = 0;
    int concept_id = -1;
};

struct ControlStore {
    std::vector<ControlItem> items;
    uint64_t bytes = 0;
    uint64_t clock = 0;

    // mode 0: full memory (unbounded); 1: truncation; 2: LRU with concept touches.
    void insert(const SyntheticEvent & ev, int mode, uint64_t budget) {
        ++clock;
        if (mode == 2 && ev.concept_id >= 0) {
            for (ControlItem & it : items) {
                if (it.concept_id == ev.concept_id) {
                    it.last_use = clock;
                }
            }
        }
        ControlItem item;
        item.input = ev.input;
        item.bytes = exact_record_bytes(ev.input.latent, ev.input.key,
                                        ev.input.summary, ev.input.provenance);
        item.last_use = clock;
        item.concept_id = ev.concept_id;
        items.push_back(std::move(item));
        bytes += items.back().bytes;
        if (mode == 0) {
            return;
        }
        while (bytes > budget && !items.empty()) {
            std::size_t victim = 0;
            if (mode == 2) {
                for (std::size_t i = 1; i < items.size(); ++i) {
                    if (items[i].last_use < items[victim].last_use) {
                        victim = i;
                    }
                }
            }
            bytes -= items[victim].bytes;
            items.erase(items.begin() + static_cast<std::ptrdiff_t>(victim));
        }
    }

    std::vector<std::pair<std::string, double>> top_k(
        const std::vector<float> & q, uint32_t k) const {
        std::vector<std::pair<double, std::size_t>> scored;
        scored.reserve(items.size());
        for (std::size_t i = 0; i < items.size(); ++i) {
            scored.emplace_back(vec_cosine(q, items[i].input.latent), i);
        }
        std::sort(scored.begin(), scored.end(),
                  [](const std::pair<double, std::size_t> & a,
                     const std::pair<double, std::size_t> & b) {
                      if (a.first != b.first) {
                          return a.first > b.first;
                      }
                      return a.second < b.second;
                  });
        if (scored.size() > k) {
            scored.resize(k);
        }
        std::vector<std::pair<std::string, double>> out;
        for (const auto & s : scored) {
            out.emplace_back(items[s.second].input.key, s.first);
        }
        return out;
    }
};

struct RecallMetrics {
    double recall = 0.0;
    double mean_target_error = 0.0;
    uint64_t bytes = 0;
    std::size_t stored = 0;
};

double compressed_recall(WorkingMemory & wm, const StreamWorld & w,
                         double * mean_error) {
    std::size_t hits = 0;
    double err_sum = 0.0;
    for (std::size_t idx : w.targets) {
        const SyntheticEvent & ev = w.events[idx];
        Query q;
        q.latent = ev.input.latent;
        q.top_k = 3;
        q.now_tick = 179;
        q.min_similarity = 0.5;
        QueryResult qr = wm.query(q);
        if (!qr.status.ok()) {
            continue;
        }
        for (const Retrieved & h : qr.hits) {
            if (h.key == ev.input.key && h.similarity >= 0.90) {
                ++hits;
                err_sum += vec_sq_error(ev.input.latent, h.reconstruction);
                break;
            }
        }
    }
    if (mean_error != nullptr) {
        *mean_error = hits > 0 ? err_sum / static_cast<double>(hits) : 0.0;
    }
    return static_cast<double>(hits) / static_cast<double>(w.targets.size());
}

double control_recall(const ControlStore & store, const StreamWorld & w) {
    std::size_t hits = 0;
    for (std::size_t idx : w.targets) {
        const SyntheticEvent & ev = w.events[idx];
        const auto top = store.top_k(ev.input.latent, 3);
        for (const auto & h : top) {
            if (h.first == ev.input.key && h.second >= 0.90) {
                ++hits;
                break;
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(w.targets.size());
}

void test_synthetic_stream_controls() {
    StreamWorld w = build_synthetic_world();
    const uint64_t budget = w.cfg.max_bytes;

    WorkingMemory wm(w.cfg);
    CHECK(wm.init(w.cfg).ok());
    std::vector<std::vector<float>> admitted_exact;
    bool all_admit_ok = true;
    bool bounds_ok = true;
    bool spill_fp_ok = true;
    for (const SyntheticEvent & ev : w.events) {
        AdmitResult ar;
        StatusInfo st = wm.admit(ev.input, &ar);
        if (!st.ok()) {
            all_admit_ok = false;
            std::fprintf(stderr, "  admit failed: %s\n", ar.status.typed().c_str());
            break;
        }
        admitted_exact.push_back(ev.input.latent);
        if (wm.slot_count() > w.cfg.max_slots || wm.bytes_used() > budget ||
            wm.spill_log().size() > w.cfg.max_spill_pointers) {
            bounds_ok = false;
        }
        for (const SpillPointer & sp : ar.overflow_spills) {
            if (sp.source_id < 1u || sp.source_id > admitted_exact.size() ||
                sp.content_fingerprint !=
                    vector_fingerprint(admitted_exact[static_cast<std::size_t>(sp.source_id - 1u)])) {
                spill_fp_ok = false;
            }
        }
    }
    CHECK(all_admit_ok);
    CHECK(bounds_ok);
    CHECK(spill_fp_ok);
    CHECK(wm.verify_integrity().ok());

    ControlStore full;
    ControlStore trunc;
    ControlStore lru;
    for (const SyntheticEvent & ev : w.events) {
        full.insert(ev, 0, budget);
        trunc.insert(ev, 1, budget);
        lru.insert(ev, 2, budget);
    }

    double comp_err = 0.0;
    RecallMetrics comp;
    comp.recall = compressed_recall(wm, w, &comp_err);
    comp.mean_target_error = comp_err;
    comp.bytes = wm.bytes_used();
    comp.stored = wm.slot_count();

    RecallMetrics fm;
    fm.recall = control_recall(full, w);
    fm.bytes = full.bytes;
    fm.stored = full.items.size();
    RecallMetrics tm;
    tm.recall = control_recall(trunc, w);
    tm.bytes = trunc.bytes;
    tm.stored = trunc.items.size();
    RecallMetrics lm;
    lm.recall = control_recall(lru, w);
    lm.bytes = lru.bytes;
    lm.stored = lru.items.size();

    std::printf("[synthetic stream] compressed recall=%.2f err=%.3g bytes=%llu slots=%zu "
                "| truncation recall=%.2f bytes=%llu slots=%zu "
                "| lru recall=%.2f bytes=%llu slots=%zu "
                "| full recall=%.2f bytes=%llu slots=%zu\n",
                comp.recall, comp.mean_target_error,
                static_cast<unsigned long long>(comp.bytes), comp.stored,
                tm.recall, static_cast<unsigned long long>(tm.bytes), tm.stored,
                lm.recall, static_cast<unsigned long long>(lm.bytes), lm.stored,
                fm.recall, static_cast<unsigned long long>(fm.bytes), fm.stored);

    CHECK(comp.recall >= 0.99);
    CHECK(comp.recall > tm.recall);
    CHECK(comp.recall > lm.recall);
    CHECK(fm.recall >= comp.recall);
    CHECK(comp.bytes <= budget);
    CHECK(tm.bytes <= budget);
    CHECK(lm.bytes <= budget);
    CHECK(fm.bytes > budget);
    CHECK(tm.bytes == trunc.bytes && tm.stored == trunc.items.size());
    CHECK(comp.mean_target_error >= 0.0);
    CHECK(std::isfinite(comp.mean_target_error));

    const Stats st = wm.stats();
    CHECK(st.protected_slots >= 2u);
    CHECK(st.keyframe_slots >= 6u);
    CHECK(st.total_cumulative_loss_sq_error >= st.total_recon_sq_error);
    CHECK(st.bytes_used <= budget);
    CHECK(st.slot_count <= w.cfg.max_slots);
    CHECK(st.spill_log_count <= w.cfg.max_spill_pointers);

    // Pinned/evidence retained exactly, queryable even at the end of stream.
    for (std::size_t idx : w.anchors) {
        const SyntheticEvent & ev = w.events[idx];
        Query q;
        q.latent = ev.input.latent;
        q.top_k = 2;
        q.now_tick = 500;
        q.min_similarity = 0.9;
        q.pinned_only = true;
        QueryResult qr = wm.query(q);
        CHECK(qr.status.ok());
        bool found = false;
        for (const Retrieved & h : qr.hits) {
            if (h.key == ev.input.key) {
                found = true;
                CHECK(h.pinned || h.evidence);
                CHECK(h.encoding == Encoding::AnchorFloat);
                CHECK(h.similarity >= 0.999999);
                CHECK(vec_sq_error(ev.input.latent, h.reconstruction) == 0.0);
            }
        }
        CHECK(found);
        ReconstructResult rr = wm.reconstruct(qr.hits.empty() ? 0 : qr.hits[0].id);
        if (!qr.hits.empty() && qr.hits[0].key == ev.input.key) {
            CHECK(rr.status.ok());
            CHECK(rr.latent == ev.input.latent);
            CHECK(rr.recon_sq_error == 0.0);
        }
        // Protected anchor cannot be evicted by the operator either.
        SpillPointer sp;
        StatusInfo evict_st = wm.evict(qr.hits.empty() ? 0 : qr.hits[0].id, &sp);
        CHECK(!evict_st.ok());
        CHECK(has_prefix(evict_st.typed(), "RED:"));
    }

    // OOD query with a high threshold -> typed NODATA no-match.
    Query ood;
    ood.latent = unit_random(w.cfg.dim, 424242);
    ood.top_k = 3;
    ood.now_tick = 179;
    ood.min_similarity = 0.65;
    QueryResult ood_qr = wm.query(ood);
    CHECK(!ood_qr.status.ok());
    CHECK(ood_qr.status.status == Status::NoData);
    CHECK(has_prefix(ood_qr.status.typed(), "NODATA:"));
    CHECK(ood_qr.hits.empty());

    // Determinism: an independent replay produces identical receipts and state.
    WorkingMemory wm2(w.cfg);
    CHECK(wm2.init(w.cfg).ok());
    for (const SyntheticEvent & ev : w.events) {
        AdmitResult ar;
        CHECK(wm2.admit(ev.input, &ar).ok());
    }
    CHECK(wm2.receipt_sha256() == wm.receipt_sha256());
    CHECK(wm2.bytes_used() == wm.bytes_used());
    CHECK(wm2.slot_count() == wm.slot_count());
    CHECK(wm2.serialize_state() == wm.serialize_state());
    CHECK(is_hex64(wm.receipt_sha256()));

    const SyntheticEvent & first_target = w.events[w.targets.front()];
    Query tq;
    tq.latent = first_target.input.latent;
    tq.top_k = 3;
    tq.now_tick = 179;
    tq.min_similarity = 0.5;
    QueryResult q1 = wm.query(tq);
    QueryResult q2 = wm2.query(tq);
    CHECK(q1.status.ok() && q2.status.ok());
    CHECK(q1.receipt_sha256 == q2.receipt_sha256);
    CHECK(q1.hits.size() == q2.hits.size());
    for (std::size_t i = 0; i < q1.hits.size(); ++i) {
        CHECK(q1.hits[i].id == q2.hits[i].id);
        CHECK(q1.hits[i].score == q2.hits[i].score);
        CHECK(q1.hits[i].reconstruction == q2.hits[i].reconstruction);
    }

    // Serialize/deserialize replay equality and tamper rejection.
    WorkingMemory restored(w.cfg);
    CHECK(restored.deserialize_state(wm.serialize_state()).ok());
    CHECK(restored.receipt_sha256() == wm.receipt_sha256());
    QueryResult q3 = restored.query(tq);
    CHECK(q3.status.ok());
    CHECK(q3.receipt_sha256 == q1.receipt_sha256);
}

} // namespace

int main() {
    test_primitives_and_config_guards();
    test_input_budget_and_missing_guards();
    test_encodings_error_and_tamper();
    test_consolidation_and_spill();
    test_synthetic_stream_controls();

    std::printf("test_working_memory: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
