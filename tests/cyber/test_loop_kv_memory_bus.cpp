// Standalone C++17 test for the loop-indexed compressed KV memory bus prototype.
// Zero external test framework dependencies.
//
// Every fixture is SYNTHETIC: deterministic trigonometric/hash data, no model
// capture and no real attention checkpoint. The measured attention-output error
// is a numerical retention check on synthetic K/V, not a model-quality claim.
// All algorithms are classical CPU code; nothing here claims quantum advantage.

#include "cyber_llama/loop_kv_memory_bus.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace cyber_llama;
using namespace cyber_llama::loopkv;

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr);
        }
    }
};

TestRunner g_tr;
#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)

// -----------------------------------------------------------------------------
// Synthetic fixtures (SYNTHETIC label, deterministic)
// -----------------------------------------------------------------------------

struct Geometry {
    uint32_t head_dim = 512;
    uint32_t layers = 1;
    uint32_t heads = 2;
    uint32_t seq = 4;
};

uint32_t rows_per_pass(const Geometry & g) { return g.layers * g.heads * 2u * g.seq; }

struct RowSlot {
    uint32_t layer = 0;
    uint32_t head = 0;
    LoopKvRowKind kind = LoopKvRowKind::Key;
    uint32_t token = 0;
};

// Canonical index order: token fastest, then kind, then head, then layer.
RowSlot slot_of(const Geometry & g, uint32_t idx) {
    RowSlot s;
    s.token = idx % g.seq;
    idx /= g.seq;
    s.kind = (idx % 2u) != 0 ? LoopKvRowKind::Value : LoopKvRowKind::Key;
    idx /= 2u;
    s.head = idx % g.heads;
    idx /= g.heads;
    s.layer = idx;
    return s;
}

uint32_t index_of(const Geometry & g, uint32_t layer, uint32_t head, LoopKvRowKind kind,
                  uint32_t token) {
    return token + g.seq * (static_cast<uint32_t>(kind) +
                            2u * (head + g.heads * layer));
}

LoopKvRowMeta meta_of(const Geometry & g, uint32_t idx, uint32_t loop, uint32_t n_loops) {
    const RowSlot s = slot_of(g, idx);
    LoopKvRowMeta m;
    m.loop_index = loop;
    m.hop_index = 0;
    m.layer = s.layer;
    m.head = s.head;
    m.kind = s.kind;
    m.token_start = s.token;
    m.token_len = 1;
    m.final_pass = loop != 0 && loop == n_loops - 1;
    return m;
}

float hash_unit(uint32_t a, uint32_t b) {
    uint32_t h = a * 374761393u + b * 668265263u + 0x9e3779b9u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

float base_component(uint32_t idx, uint32_t i) {
    return 0.6f * std::sin(0.05f * static_cast<float>(i + 1) + 0.1f * static_cast<float>(idx)) +
           0.3f * std::cos(0.013f * static_cast<float>(i * 7u + idx + 1)) +
           0.05f * (hash_unit(idx, i) - 0.5f);
}

float delta_component(uint32_t loop, uint32_t idx, uint32_t i) {
    const float shrink = std::pow(0.6f, static_cast<float>(loop));
    return shrink * (0.01f * base_component(idx, i) +
                     0.003f * (hash_unit(idx * 131u + i, loop) - 0.5f));
}

std::vector<float> row_data(const Geometry & g, uint32_t idx, uint32_t loop) {
    std::vector<float> v(g.head_dim);
    for (uint32_t i = 0; i < g.head_dim; ++i) {
        v[i] = base_component(idx, i) + (loop == 0 ? 0.0f : delta_component(loop, idx, i));
    }
    return v;
}

std::vector<LoopKvRowInput> make_pass(const Geometry & g, uint32_t loop, uint32_t n_loops,
                                      const std::vector<uint32_t> & pinned = {},
                                      const std::vector<uint32_t> & anchors = {}) {
    std::vector<LoopKvRowInput> rows(rows_per_pass(g));
    for (uint32_t idx = 0; idx < rows.size(); ++idx) {
        rows[idx].meta = meta_of(g, idx, loop, n_loops);
        rows[idx].meta.pinned =
                std::find(pinned.begin(), pinned.end(), idx) != pinned.end();
        rows[idx].meta.anchor =
                std::find(anchors.begin(), anchors.end(), idx) != anchors.end();
        rows[idx].data = row_data(g, idx, loop);
    }
    return rows;
}

LoopKvBusConfig make_cfg(const Geometry & g, uint32_t n_loops, LoopKvCodec codec) {
    LoopKvBusConfig cfg;
    cfg.head_dim = g.head_dim;
    cfg.n_loops = n_loops;
    cfg.rows_per_pass = rows_per_pass(g);
    cfg.codec = codec;
    cfg.max_ratio = kLoopKvMaxRatio;
    cfg.row_error_budget = 0.05;
    cfg.kvmp.tile_size = 64;
    cfg.kvmp.max_rel_error = 0.5;
    cfg.kvmp.allow_raw_tiles = false;
    cfg.kvmp.allow_raw_fallback = false;
    cfg.kvrot.block_size = 32;
    cfg.kvrot.bits = 4;
    cfg.kvrot.bit_mode = kvrotent::KvRotBitMode::Fixed;
    cfg.kvquant.block_size = 32;
    cfg.kvquant.bits = 4;
    return cfg;
}

LoopKvStatus ingest_pass(LoopKvMemoryBus & bus, const std::vector<LoopKvRowInput> & rows,
                         uint32_t loop) {
    return bus.ingest_loop_pass(rows.data(), rows.size(), loop);
}

LoopKvRowMeta base_meta_of(const LoopKvRowMeta & m) {
    LoopKvRowMeta b = m;
    b.loop_index = 0;
    b.final_pass = false;
    b.pinned = false;
    b.anchor = false;
    return b;
}

// -----------------------------------------------------------------------------
// Attention retention on synthetic K/V
// -----------------------------------------------------------------------------

std::vector<std::vector<float>> gather(const Geometry & g,
                                      const std::vector<LoopKvRowInput> & rows,
                                      uint32_t layer, uint32_t head, LoopKvRowKind kind) {
    std::vector<std::vector<float>> out(g.seq);
    for (uint32_t t = 0; t < g.seq; ++t) {
        out[t] = rows[index_of(g, layer, head, kind, t)].data;
    }
    return out;
}

std::vector<float> attention_out(const std::vector<std::vector<float>> & K,
                                 const std::vector<std::vector<float>> & V,
                                 const std::vector<float> & q) {
    const size_t d = q.size();
    std::vector<double> scores(K.size(), 0.0);
    for (size_t j = 0; j < K.size(); ++j) {
        double dot = 0.0;
        for (size_t i = 0; i < d; ++i) dot += static_cast<double>(q[i]) * K[j][i];
        scores[j] = dot / std::sqrt(static_cast<double>(d));
    }
    const double mx = *std::max_element(scores.begin(), scores.end());
    double sum = 0.0;
    for (double & s : scores) {
        s = std::exp(s - mx);
        sum += s;
    }
    std::vector<float> out(d, 0.0f);
    for (size_t j = 0; j < K.size(); ++j) {
        const double p = scores[j] / sum;
        for (size_t i = 0; i < d; ++i) out[i] += static_cast<float>(p * V[j][i]);
    }
    return out;
}

std::vector<float> make_query(uint32_t head, uint32_t d) {
    std::vector<float> q(d);
    for (uint32_t i = 0; i < d; ++i) {
        q[i] = std::sin(0.01f * static_cast<float>(i + 1) + 0.7f * static_cast<float>(head)) +
               0.5f * std::cos(0.007f * static_cast<float>(i * 3u + head + 1));
    }
    return q;
}

double rel_vec_error(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num / static_cast<double>(a.size()));
}

double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// -----------------------------------------------------------------------------
// Wire helpers
// -----------------------------------------------------------------------------

void write_u32(std::vector<uint8_t> & w, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) w[off + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFF);
}

void write_f64(std::vector<uint8_t> & w, size_t off, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    for (int i = 0; i < 8; ++i) w[off + i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xFF);
}

void reseal(std::vector<uint8_t> & wire) {
    uint8_t trailer[32];
    kvrotent::kv_rot_sha256(wire.data(), wire.size() - kLoopKvTrailerBytes, trailer);
    std::memcpy(wire.data() + wire.size() - kLoopKvTrailerBytes, trailer, 32);
}

std::string receipt_hex(const std::string & canonical) {
    return kvrotent::kv_rot_sha256_hex(canonical.data(), canonical.size());
}

// -----------------------------------------------------------------------------
// 1. Config / typed reasons / identity
// -----------------------------------------------------------------------------

void test_config_and_identity() {
    std::printf("[SECTION] config validation and typed reasons\n");

    std::string reason;
    LoopKvBusConfig cfg;
    CHECK(!loop_kv_config_valid(cfg, &reason));
    CHECK(reason.rfind("NODATA:", 0) == 0);

    const Geometry g{128, 1, 1, 2};
    LoopKvBusConfig ok = make_cfg(g, 3, LoopKvCodec::KvMp);
    CHECK(loop_kv_config_valid(ok, &reason));
    CHECK(reason == "OK");

    ok.max_ratio = 1.2500001; // above the Plan 42 hard limit
    CHECK(!loop_kv_config_valid(ok, &reason));
    ok.max_ratio = 0.5;
    CHECK(loop_kv_config_valid(ok, &reason));
    ok.max_ratio = std::numeric_limits<double>::quiet_NaN();
    CHECK(!loop_kv_config_valid(ok, &reason));

    LoopKvBusConfig bad_codec = make_cfg(g, 3, LoopKvCodec::KvMp);
    bad_codec.codec = static_cast<LoopKvCodec>(9);
    CHECK(!loop_kv_config_valid(bad_codec, &reason));

    // Typed reasons never render as a bare assertion.
    CHECK(std::string(loop_kv_status_reason(LoopKvStatus::Ok)) == "OK");
    CHECK(std::string(loop_kv_status_reason(LoopKvStatus::MissingLoop)) ==
          "NODATA:kv-missing-loop");
    CHECK(std::string(loop_kv_status_reason(LoopKvStatus::OverBudget)) ==
          "RED:kv-budget-exceeded");
    CHECK(std::string(loop_kv_status_reason(LoopKvStatus::NotFinalPass)) ==
          "RED:kv-not-final-pass");
    CHECK(std::string(loop_kv_status_reason(LoopKvStatus::TamperDetected)) ==
          "RED:kv-tamper-detected");
    CHECK(std::string(loop_kv_execution_class()) == "CLASSICAL_CPU_NO_QUANTUM");

    // Identity strings are canonical and loop-sensitive.
    LoopKvRowMeta m = meta_of(g, 0, 0, 4);
    LoopKvRowMeta m1 = m;
    m1.loop_index = 1;
    CHECK(loop_kv_base_identity(m) == loop_kv_base_identity(m1));
    CHECK(loop_kv_row_identity(m) != loop_kv_row_identity(m1));
    CHECK(m == m);
    CHECK(m != m1);
}

// -----------------------------------------------------------------------------
// 2. Hard 1.25x budget and matched controls
// -----------------------------------------------------------------------------

void test_budget_and_controls() {
    std::printf("[SECTION] hard 1.25x budget vs matched controls\n");

    const Geometry g{1024, 2, 2, 2}; // 16 rows/pass
    const uint32_t n_loops = 4;

    // Production: shared base + compressed shadow passes + lossless final.
    LoopKvMemoryBus bus(make_cfg(g, n_loops, LoopKvCodec::KvMp));
    CHECK(bus.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 2, n_loops), 2) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 3, n_loops), 3) == LoopKvStatus::Ok);

    const LoopKvStats ps = bus.stats();
    CHECK(ps.status == LoopKvStatus::Ok);
    CHECK(ps.within_budget);
    CHECK(ps.ratio <= kLoopKvMaxRatio);
    // Exact integer form of the hard invariant: 4*looped <= 5*base.
    CHECK(ps.kv_bytes_looped * 4ull <= ps.kv_bytes_base * 5ull);
    CHECK(ps.kv_bytes_base > 0);
    CHECK(ps.shadow_rows == 2 * rows_per_pass(g));
    CHECK(ps.staged_rows == rows_per_pass(g));
    CHECK(ps.unshared_control_bytes == static_cast<uint64_t>(n_loops) * ps.kv_bytes_base);
    CHECK(ps.kv_bytes_looped < ps.unshared_control_bytes / 3ull);
    std::printf("  [MEASURE] production base=%llu looped=%llu ratio=%.6f peak=%llu "
                "unshared=%llu\n",
                static_cast<unsigned long long>(ps.kv_bytes_base),
                static_cast<unsigned long long>(ps.kv_bytes_looped), ps.ratio,
                static_cast<unsigned long long>(ps.kv_bytes_peak),
                static_cast<unsigned long long>(ps.unshared_control_bytes));

    // Matched unshared / exact control: one full lossless pass per loop.
    LoopKvMemoryBus unshared(make_cfg(g, n_loops, LoopKvCodec::Lossless));
    unshared.configure([&] {
        LoopKvBusConfig c = make_cfg(g, n_loops, LoopKvCodec::Lossless);
        c.share_base = false;
        return c;
    }());
    CHECK(unshared.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
          LoopKvStatus::Ok);
    for (uint32_t p = 1; p < n_loops; ++p) {
        CHECK(ingest_pass(unshared, make_pass(g, p, n_loops), p) == LoopKvStatus::Ok);
    }
    const LoopKvStats us = unshared.stats();
    CHECK(!us.within_budget); // the control truthfully reports its footprint
    CHECK(us.ratio > kLoopKvMaxRatio);
    CHECK(us.ratio > 2.9 && us.ratio < 3.1);       // steady-state shadow ratio
    CHECK(us.kv_bytes_peak == 4ull * us.kv_bytes_base); // full 4-pass peak
    CHECK(us.kv_bytes_looped > ps.kv_bytes_looped * 2ull);

    // Matched shared-lossless control: sharing alone cannot satisfy the hard
    // budget for multi-loop expansion; the boundary is exact (ratio == 1.25).
    LoopKvMemoryBus shared_lossless(make_cfg(g, n_loops, LoopKvCodec::Lossless));
    CHECK(shared_lossless.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
          LoopKvStatus::Ok);
    const std::vector<LoopKvRowInput> shadow = make_pass(g, 1, n_loops);
    LoopKvStatus sl = LoopKvStatus::Ok;
    uint32_t accepted = 0;
    for (uint32_t i = 0; i < shadow.size(); ++i) {
        sl = shared_lossless.ingest_loop_row(shadow[i]);
        if (sl != LoopKvStatus::Ok) break;
        ++accepted;
    }
    CHECK(sl == LoopKvStatus::OverBudget);
    CHECK(accepted == 4); // floor(0.25 * base / exact-delta record)
    const LoopKvStats sls = shared_lossless.stats();
    CHECK(sls.within_budget);
    CHECK(sls.kv_bytes_looped * 4ull == sls.kv_bytes_base * 5ull); // exactly 1.25

    // Over-budget refusal on a deeper loop stack leaves the bus inside budget.
    const uint32_t deep_loops = 5;
    LoopKvMemoryBus deep(make_cfg(g, deep_loops, LoopKvCodec::KvMp));
    CHECK(deep.ingest_base(make_pass(g, 0, deep_loops).data(), rows_per_pass(g)) ==
          LoopKvStatus::Ok);
    LoopKvStatus ds = LoopKvStatus::Ok;
    for (uint32_t p = 1; p < deep_loops && ds == LoopKvStatus::Ok; ++p) {
        ds = ingest_pass(deep, make_pass(g, p, deep_loops), p);
    }
    CHECK(ds == LoopKvStatus::OverBudget);
    const LoopKvStats dstat = deep.stats();
    CHECK(dstat.within_budget);
    CHECK(dstat.kv_bytes_looped * 4ull <= dstat.kv_bytes_base * 5ull);
    CHECK(dstat.shadow_rows < (deep_loops - 2u) * rows_per_pass(g));
}

// -----------------------------------------------------------------------------
// 3. Attention-output retention
// -----------------------------------------------------------------------------

void test_attention_quality() {
    std::printf("[SECTION] attention-output retention (SYNTHETIC)\n");

    const Geometry g{512, 1, 2, 4}; // 16 rows/pass
    const uint32_t n_loops = 3;

    LoopKvMemoryBus bus(make_cfg(g, n_loops, LoopKvCodec::KvMp));
    const std::vector<LoopKvRowInput> base = make_pass(g, 0, n_loops);
    const std::vector<LoopKvRowInput> shadow = make_pass(g, 1, n_loops);
    CHECK(bus.ingest_base(base.data(), base.size()) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, shadow, 1) == LoopKvStatus::Ok);

    // Unshared exact control: full lossless rows, no budget enforcement.
    LoopKvBusConfig lossless_cfg = make_cfg(g, n_loops, LoopKvCodec::Lossless);
    lossless_cfg.share_base = false;
    LoopKvMemoryBus lossless(lossless_cfg);
    CHECK(lossless.ingest_base(base.data(), base.size()) == LoopKvStatus::Ok);
    CHECK(ingest_pass(lossless, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);

    double worst_compressed = 0.0;
    double worst_cosine = 1.0;
    for (uint32_t head = 0; head < g.heads; ++head) {
        const std::vector<std::vector<float>> K = gather(g, shadow, 0, head, LoopKvRowKind::Key);
        const std::vector<std::vector<float>> V = gather(g, shadow, 0, head, LoopKvRowKind::Value);
        const std::vector<float> q = make_query(head, g.head_dim);
        const std::vector<float> exact = attention_out(K, V, q);

        std::vector<std::vector<float>> Kr(g.seq), Vr(g.seq);
        for (uint32_t t = 0; t < g.seq; ++t) {
            CHECK(bus.restore_row(shadow[index_of(g, 0, head, LoopKvRowKind::Key, t)].meta,
                                  Kr[t]) == LoopKvStatus::Ok);
            CHECK(bus.restore_row(shadow[index_of(g, 0, head, LoopKvRowKind::Value, t)].meta,
                                  Vr[t]) == LoopKvStatus::Ok);
        }
        const std::vector<float> approx = attention_out(Kr, Vr, q);
        worst_compressed = std::max(worst_compressed, rel_vec_error(exact, approx));
        worst_cosine = std::min(worst_cosine, cosine(exact, approx));

        // Matched shared-lossless control is bit exact.
        std::vector<std::vector<float>> Kl(g.seq), Vl(g.seq);
        for (uint32_t t = 0; t < g.seq; ++t) {
            CHECK(lossless.restore_row(shadow[index_of(g, 0, head, LoopKvRowKind::Key, t)].meta,
                                       Kl[t]) == LoopKvStatus::Ok);
            CHECK(lossless.restore_row(shadow[index_of(g, 0, head, LoopKvRowKind::Value, t)].meta,
                                       Vl[t]) == LoopKvStatus::Ok);
        }
        CHECK(bit_equal(Kl[0], K[0]));
        CHECK(bit_equal(Vl[0], V[0]));
        const std::vector<float> exact2 = attention_out(Kl, Vl, q);
        CHECK(bit_equal(exact, exact2));
    }
    // Retained quality: the compressed bus stays well inside the row budget
    // and the attention output keeps its direction.
    CHECK(worst_compressed <= 0.02);
    CHECK(worst_cosine >= 0.999);
    CHECK(bus.stats().max_row_rel_error <= bus.config().row_error_budget);
    std::printf("  [MEASURE] attention rel_error=%.6e cosine=%.9f row_max_err=%.6e\n",
                worst_compressed, worst_cosine, bus.stats().max_row_rel_error);
}

// -----------------------------------------------------------------------------
// 4. Final-pass-only commit
// -----------------------------------------------------------------------------

void test_final_pass_commit() {
    std::printf("[SECTION] final-pass-only state commit\n");

    const Geometry g{1024, 1, 1, 2}; // 4 rows/pass
    const uint32_t n_loops = 4;
    LoopKvMemoryBus bus(make_cfg(g, n_loops, LoopKvCodec::KvMp));
    const std::vector<LoopKvRowInput> base = make_pass(g, 0, n_loops);
    CHECK(bus.ingest_base(base.data(), base.size()) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 2, n_loops), 2) == LoopKvStatus::Ok);
    const std::vector<LoopKvRowInput> final_pass = make_pass(g, 3, n_loops);
    CHECK(ingest_pass(bus, final_pass, 3) == LoopKvStatus::Ok);
    CHECK(!bus.is_committed());

    // Intermediate passes are guarded, never committed.
    CHECK(bus.commit_final_pass(1) == LoopKvStatus::NotFinalPass);
    CHECK(bus.commit_final_pass(2) == LoopKvStatus::NotFinalPass);
    CHECK(std::string(bus.last_status_reason()) == "RED:kv-not-final-pass");
    CHECK(!bus.is_committed());

    CHECK(bus.commit_final_pass(3) == LoopKvStatus::Ok);
    CHECK(bus.is_committed());
    CHECK(bus.committed_loop() == 3);
    CHECK(bus.commit_final_pass(3) == LoopKvStatus::AlreadyCommitted);

    // The committed base is bit-exact to the final pass.
    bool any_changed = false;
    for (uint32_t idx = 0; idx < final_pass.size(); ++idx) {
        std::vector<float> got;
        const LoopKvRowMeta bm = base_meta_of(final_pass[idx].meta);
        CHECK(bus.restore_row(bm, got) == LoopKvStatus::Ok);
        CHECK(bit_equal(got, final_pass[idx].data));
        if (!bit_equal(base[idx].data, final_pass[idx].data)) any_changed = true;
    }
    CHECK(any_changed);

    // Shadow/staging rows are released after commit.
    std::vector<std::vector<float>> released;
    CHECK(bus.restore_pass(1, released) == LoopKvStatus::MissingLoop);
    const LoopKvStats st = bus.stats();
    CHECK(st.ratio == 1.0);
    CHECK(st.shadow_rows == 0 && st.staged_rows == 0);
    CHECK(st.committed);
}

// -----------------------------------------------------------------------------
// 5. Lossless protection of pinned / anchor / final rows
// -----------------------------------------------------------------------------

void test_lossless_protection() {
    std::printf("[SECTION] pinned/anchor/final rows are lossless\n");

    const Geometry g{1024, 2, 2, 2}; // 16 rows/pass
    const uint32_t n_loops = 3;
    LoopKvMemoryBus bus(make_cfg(g, n_loops, LoopKvCodec::KvMp));
    const std::vector<LoopKvRowInput> base = make_pass(g, 0, n_loops);
    CHECK(bus.ingest_base(base.data(), base.size()) == LoopKvStatus::Ok);
    const std::vector<LoopKvRowInput> shadow =
            make_pass(g, 1, n_loops, /*pinned=*/{0}, /*anchors=*/{1});
    CHECK(ingest_pass(bus, shadow, 1) == LoopKvStatus::Ok);

    std::vector<float> v;
    CHECK(bus.restore_row(shadow[0].meta, v) == LoopKvStatus::Ok);
    CHECK(bit_equal(v, shadow[0].data)); // pinned
    CHECK(bus.restore_row(shadow[1].meta, v) == LoopKvStatus::Ok);
    CHECK(bit_equal(v, shadow[1].data)); // anchor

    const std::vector<LoopKvRowInput> final_pass = make_pass(g, 2, n_loops);
    CHECK(ingest_pass(bus, final_pass, 2) == LoopKvStatus::Ok);
    for (const LoopKvRowInput & r : final_pass) {
        CHECK(bus.restore_row(r.meta, v) == LoopKvStatus::Ok);
        CHECK(bit_equal(v, r.data)); // final pass
    }
    const LoopKvStats st = bus.stats();
    // Final-pass rows are lossless. An f32 residual against the base row cannot
    // reproduce every row exactly (fl(base + fl(x - base)) may lose an ulp when
    // the values cancel), so a non-representable row is stored as an exact full
    // row instead. Shared-base, exact-delta and exact-row are all lossless.
    CHECK(st.exact_delta_rows + st.shared_rows + st.exact_row_rows >=
          2 + final_pass.size());
    CHECK(st.max_row_rel_error <= bus.config().row_error_budget);
}

// -----------------------------------------------------------------------------
// 6. Wire round-trip, determinism, receipt
// -----------------------------------------------------------------------------

void test_wire_and_determinism() {
    std::printf("[SECTION] wire round-trip, determinism, receipt\n");

    const Geometry g{512, 1, 1, 4};
    const uint32_t n_loops = 3;
    LoopKvBusConfig cfg = make_cfg(g, n_loops, LoopKvCodec::KvMp);

    auto build = [&](std::vector<uint8_t> & wire) {
        LoopKvMemoryBus bus(cfg);
        CHECK(bus.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
              LoopKvStatus::Ok);
        CHECK(ingest_pass(bus, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);
        CHECK(ingest_pass(bus, make_pass(g, 2, n_loops), 2) == LoopKvStatus::Ok);
        return bus.serialize(wire);
    };

    std::vector<uint8_t> w1, w2;
    CHECK(build(w1) == LoopKvStatus::Ok);
    CHECK(build(w2) == LoopKvStatus::Ok);
    CHECK(!w1.empty());
    CHECK(w1 == w2); // bit-identical determinism

    LoopKvMemoryBus restored(cfg);
    CHECK(LoopKvMemoryBus::deserialize(w1.data(), w1.size(), restored) == LoopKvStatus::Ok);
    std::vector<uint8_t> w3;
    CHECK(restored.serialize(w3) == LoopKvStatus::Ok);
    CHECK(w3 == w1); // canonical round-trip

    std::vector<float> a, b;
    const LoopKvRowMeta meta = meta_of(g, 2, 1, n_loops);
    CHECK(restored.restore_row(meta, b) == LoopKvStatus::Ok);
    {
        LoopKvMemoryBus direct(cfg);
        CHECK(direct.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
              LoopKvStatus::Ok);
        CHECK(ingest_pass(direct, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);
        CHECK(direct.restore_row(meta, a) == LoopKvStatus::Ok);
    }
    CHECK(bit_equal(a, b));

    const LoopKvStats st1 = restored.stats();
    const LoopKvReceipt r1 = loop_kv_receipt(w1, st1);
    const LoopKvReceipt r2 = loop_kv_receipt(w1, st1);
    CHECK(!r1.canonical.empty());
    CHECK(r1.canonical == r2.canonical);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.receipt_sha256 == receipt_hex(r1.canonical));
    CHECK(r1.within_budget);
    CHECK(r1.ratio <= kLoopKvMaxRatio);
    CHECK(!r1.wire_sha256.empty());
}

// -----------------------------------------------------------------------------
// 7. Tamper / truncation / metadata / loop-index mismatch
// -----------------------------------------------------------------------------

void test_tamper_rejection() {
    std::printf("[SECTION] tamper/truncation/metadata/loop-index rejection\n");

    const Geometry g{1024, 1, 1, 4};
    const uint32_t n_loops = 4;
    LoopKvMemoryBus bus(make_cfg(g, n_loops, LoopKvCodec::KvMp));
    CHECK(bus.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
          LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 2, n_loops), 2) == LoopKvStatus::Ok);
    CHECK(ingest_pass(bus, make_pass(g, 3, n_loops), 3) == LoopKvStatus::Ok);

    std::vector<uint8_t> wire;
    CHECK(bus.serialize(wire) == LoopKvStatus::Ok);

    LoopKvMemoryBus out(bus.config());
    // Byte flip in the payload region -> trailer SHA mismatch.
    {
        std::vector<uint8_t> bad = wire;
        bad[kLoopKvHeaderBytes + 5] ^= 0xFF;
        CHECK(LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out) ==
              LoopKvStatus::ShaMismatch);
        CHECK(std::string(out.last_status_reason()).rfind("RED:", 0) == 0);
    }
    // Truncation below the minimum container size.
    {
        std::vector<uint8_t> bad(wire.begin(), wire.begin() + 50);
        CHECK(LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out) ==
              LoopKvStatus::TruncatedWire);
    }
    // One trailing byte removed -> trailer mismatch, never a silent partial read.
    {
        std::vector<uint8_t> bad(wire.begin(), wire.end() - 1);
        CHECK(LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out) != LoopKvStatus::Ok);
    }
    // Bad magic.
    {
        std::vector<uint8_t> bad = wire;
        bad[0] = 'X';
        CHECK(LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out) ==
              LoopKvStatus::BadMagic);
    }
    // Header loop-count tamper with a recomputed trailer -> typed loop metadata RED.
    {
        std::vector<uint8_t> bad = wire;
        write_u32(bad, 12, 3); // n_loops 4 -> 3
        reseal(bad);
        const LoopKvStatus s = LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out);
        CHECK(s == LoopKvStatus::LoopIndexMismatch || s == LoopKvStatus::MetadataMismatch);
    }
    // Header budget tamper with a recomputed trailer -> over-budget refusal.
    {
        std::vector<uint8_t> bad = wire;
        write_f64(bad, 64, 1.0); // max_ratio -> 1.0
        reseal(bad);
        CHECK(LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out) ==
              LoopKvStatus::OverBudget);
    }
    // Row metadata tamper (layer of the first base row) with a recomputed
    // trailer -> canonical order / identity mismatch.
    {
        std::vector<uint8_t> bad = wire;
        bad[kLoopKvHeaderBytes + 4] ^= 0x01; // layer low byte of first row
        reseal(bad);
        const LoopKvStatus s = LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out);
        CHECK(s != LoopKvStatus::Ok);
        CHECK(std::string(out.last_status_reason()).rfind("RED:", 0) == 0);
    }
    // Payload-length tamper with a recomputed trailer -> truncation/malformed.
    {
        std::vector<uint8_t> bad = wire;
        write_u32(bad, kLoopKvHeaderBytes + 19, 0xFFFFFFu);
        reseal(bad);
        const LoopKvStatus s = LoopKvMemoryBus::deserialize(bad.data(), bad.size(), out);
        CHECK(s == LoopKvStatus::TruncatedWire || s == LoopKvStatus::MalformedPayload);
    }

    // ---- in-memory seams: payload / loop-index / metadata -------------------
    {
        const LoopKvRowMeta shadow_meta = meta_of(g, 3, 1, n_loops);
        CHECK(bus.mutate_row_payload_for_test(shadow_meta, 1, 0xFF));
        std::vector<float> v;
        CHECK(bus.restore_row(shadow_meta, v) == LoopKvStatus::TamperDetected);
        CHECK(v.empty());
        std::vector<uint8_t> bad_wire;
        CHECK(bus.serialize(bad_wire) == LoopKvStatus::TamperDetected);
    }
    {
        LoopKvMemoryBus b2(bus.config());
        CHECK(b2.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
              LoopKvStatus::Ok);
        CHECK(ingest_pass(b2, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);
        const LoopKvRowMeta m = meta_of(g, 4, 1, n_loops);
        CHECK(b2.mutate_row_loop_index_for_test(m, 2));
        std::vector<float> v;
        CHECK(b2.restore_row(m, v) == LoopKvStatus::LoopIndexMismatch);
    }
    {
        LoopKvMemoryBus b3(bus.config());
        CHECK(b3.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
              LoopKvStatus::Ok);
        CHECK(ingest_pass(b3, make_pass(g, 1, n_loops), 1) == LoopKvStatus::Ok);
        const LoopKvRowMeta m = meta_of(g, 5, 1, n_loops);
        CHECK(b3.mutate_row_layer_for_test(m, 7));
        std::vector<float> v;
        CHECK(b3.restore_row(m, v) == LoopKvStatus::MetadataMismatch);
    }
}

// -----------------------------------------------------------------------------
// 8. Typed NODATA/RED on malformed ingest
// -----------------------------------------------------------------------------

void test_ingest_rejections() {
    std::printf("[SECTION] typed ingest rejections\n");

    const Geometry g{128, 1, 1, 2}; // 4 rows/pass
    const uint32_t n_loops = 3;
    LoopKvMemoryBus bus(make_cfg(g, n_loops, LoopKvCodec::KvMp));

    // Loop row before base -> NODATA:missing-row.
    CHECK(ingest_pass(bus, make_pass(g, 1, n_loops), 1) == LoopKvStatus::MissingRow);

    CHECK(bus.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
          LoopKvStatus::Ok);
    // Duplicate base row -> RED:duplicate.
    CHECK(bus.ingest_base_row(make_pass(g, 0, n_loops)[0]) == LoopKvStatus::DuplicateRow);

    // Non-finite row -> NODATA:non-finite.
    {
        LoopKvRowInput bad = make_pass(g, 1, n_loops)[0];
        bad.data[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(bus.ingest_loop_row(bad) == LoopKvStatus::NonFiniteInput);
    }
    // Shape mismatch.
    {
        LoopKvRowInput bad = make_pass(g, 1, n_loops)[0];
        bad.data.pop_back();
        CHECK(bus.ingest_loop_row(bad) == LoopKvStatus::ShapeMismatch);
    }
    // Loop index out of range and final-pass flag disagreement.
    {
        LoopKvRowInput bad = make_pass(g, 1, n_loops)[0];
        bad.meta.loop_index = n_loops;
        CHECK(bus.ingest_loop_row(bad) == LoopKvStatus::MissingLoop);
        LoopKvRowInput bad2 = make_pass(g, 1, n_loops)[0];
        bad2.meta.final_pass = true;
        CHECK(bus.ingest_loop_row(bad2) == LoopKvStatus::MetadataMismatch);
    }
    // Base row with a non-zero loop index.
    {
        LoopKvRowInput bad = make_pass(g, 0, n_loops)[0];
        bad.meta.loop_index = 1;
        CHECK(bus.ingest_base_row(bad) == LoopKvStatus::MetadataMismatch);
    }
    // Metadata that the u16 wire cannot represent is rejected, never truncated.
    {
        LoopKvRowInput bad = make_pass(g, 0, n_loops)[0];
        bad.meta.layer = 70000;
        CHECK(bus.ingest_base_row(bad) == LoopKvStatus::MetadataMismatch);
        LoopKvRowInput bad_loop = make_pass(g, 1, n_loops)[0];
        bad_loop.meta.head = 70000;
        CHECK(bus.ingest_loop_row(bad_loop) == LoopKvStatus::MetadataMismatch);
    }
    // Missing loop on restore.
    {
        std::vector<float> v;
        LoopKvRowMeta m = meta_of(g, 0, 2, n_loops);
        CHECK(bus.restore_row(m, v) == LoopKvStatus::MissingLoop);
        LoopKvRowMeta m0 = meta_of(g, 0, 0, n_loops);
        m0.head = g.heads + 3;
        CHECK(bus.restore_row(m0, v) == LoopKvStatus::MissingRow);
    }
    // Capacity: the base pass is exactly rows_per_pass rows.
    {
        LoopKvRowInput extra = make_pass(g, 0, n_loops)[0];
        extra.meta.head = g.heads + 1; // new identity, no room left
        CHECK(bus.ingest_base_row(extra) == LoopKvStatus::CapacityExceeded);
    }
}

// -----------------------------------------------------------------------------
// 9. Deterministic hot/cold tiering and eviction
// -----------------------------------------------------------------------------

void test_tiering() {
    std::printf("[SECTION] deterministic hot/cold spill, restore, evict\n");

    const Geometry g{512, 1, 1, 4}; // 8 rows/pass
    const uint32_t n_loops = 3;
    LoopKvBusConfig cfg = make_cfg(g, n_loops, LoopKvCodec::KvMp);
    cfg.hot_budget_bytes = 2500;

    auto run = [&](LoopKvStats & out) {
        LoopKvMemoryBus bus(cfg);
        CHECK(bus.ingest_base(make_pass(g, 0, n_loops).data(), rows_per_pass(g)) ==
              LoopKvStatus::Ok);
        const std::vector<LoopKvRowInput> shadow = make_pass(g, 1, n_loops, /*pinned=*/{0});
        CHECK(ingest_pass(bus, shadow, 1) == LoopKvStatus::Ok);

        uint32_t spilled = 0;
        CHECK(bus.spill_cold_if_needed(&spilled) == LoopKvStatus::Ok);
        CHECK(spilled > 0);
        const LoopKvStats mid = bus.stats();
        CHECK(mid.hot_rows + mid.cold_rows == shadow.size());
        CHECK(mid.cold_rows > 0);

        // A cold row restores correctly without promotion.
        const LoopKvRowMeta cold_meta = shadow[3].meta;
        std::vector<float> v;
        CHECK(bus.restore_row(cold_meta, v) == LoopKvStatus::Ok);
        CHECK(v.size() == g.head_dim);

        // The pinned row stays hot and is never evicted.
        CHECK(bus.touch_row(shadow[0].meta) == LoopKvStatus::Ok);

        uint32_t evicted = 0;
        CHECK(bus.evict_cold(0, &evicted) == LoopKvStatus::Ok);
        CHECK(evicted > 0);
        CHECK(bus.restore_row(cold_meta, v) == LoopKvStatus::MissingRow);
        CHECK(bus.restore_row(shadow[0].meta, v) == LoopKvStatus::Ok);
        out = bus.stats();
    };

    LoopKvStats s1, s2;
    run(s1);
    run(s2);
    CHECK(s1.cold_rows == s2.cold_rows);
    CHECK(s1.evicted_rows == s2.evicted_rows);
    CHECK(s1.spill_events == s2.spill_events);
    CHECK(s1.hot_bytes == s2.hot_bytes);
    CHECK(s1.evicted_rows > 0);
}

// -----------------------------------------------------------------------------
// 10. Codec coverage: KVMP / KVRE / KVQL
// -----------------------------------------------------------------------------

void test_codec_coverage() {
    std::printf("[SECTION] KVMP/KVRE/KVQL payload coverage\n");

    const Geometry g{512, 1, 1, 4}; // 8 rows/pass
    const uint32_t n_loops = 3;
    const LoopKvCodec codecs[3] = {LoopKvCodec::KvMp, LoopKvCodec::KvRotEntropy,
                                   LoopKvCodec::KvQuantLadder};

    for (LoopKvCodec codec : codecs) {
        LoopKvMemoryBus bus(make_cfg(g, n_loops, codec));
        const std::vector<LoopKvRowInput> base = make_pass(g, 0, n_loops);
        const std::vector<LoopKvRowInput> shadow = make_pass(g, 1, n_loops);
        CHECK(bus.ingest_base(base.data(), base.size()) == LoopKvStatus::Ok);
        const LoopKvStatus st = ingest_pass(bus, shadow, 1);
        CHECK(st == LoopKvStatus::Ok);
        const LoopKvStats s = bus.stats();
        CHECK(s.compressed_rows > 0);
        CHECK(s.within_budget);
        double worst = 0.0;
        for (const LoopKvRowInput & r : shadow) {
            std::vector<float> v;
            CHECK(bus.restore_row(r.meta, v) == LoopKvStatus::Ok);
            worst = std::max(worst, rel_vec_error(r.data, v));
        }
        CHECK(worst <= bus.config().row_error_budget);
        std::printf("  [MEASURE] codec=%s ratio=%.6f compressed_rows=%u worst_row_err=%.6e\n",
                    loop_kv_codec_name(codec), s.ratio, s.compressed_rows, worst);

        std::vector<uint8_t> wire;
        CHECK(bus.serialize(wire) == LoopKvStatus::Ok);
        LoopKvMemoryBus back(bus.config());
        CHECK(LoopKvMemoryBus::deserialize(wire.data(), wire.size(), back) == LoopKvStatus::Ok);
        std::vector<float> v;
        CHECK(back.restore_row(shadow[0].meta, v) == LoopKvStatus::Ok);
    }
}

} // namespace

int main() {
    std::printf("test_loop_kv_memory_bus: SYNTHETIC classical-CPU prototype\n");
    test_config_and_identity();
    test_budget_and_controls();
    test_attention_quality();
    test_final_pass_commit();
    test_lossless_protection();
    test_wire_and_determinism();
    test_tamper_rejection();
    test_ingest_rejections();
    test_tiering();
    test_codec_coverage();
    std::printf("[SUMMARY] passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
