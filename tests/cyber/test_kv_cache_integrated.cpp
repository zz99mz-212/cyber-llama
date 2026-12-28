// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_cache_integrated; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (integration/composition of existing KV modules).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test suite for cyber_llama::kvint (R241).
// ALL prompts, tokens, KV tensors and traces in this file are SYNTHETIC.
// Classical CPU only; no quantum claim. Fixtures live under
// /tmp/opencode/r241.

#include "cyber_llama/kv_cache_integrated.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace cyber_llama::kvint;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = std::string()) {
        if (cond) {
            ++passed;
            return;
        }
        ++failed;
        std::fprintf(stderr, "FAIL %s:%d: %s%s%s\n", file, line, expr,
                     msg.empty() ? "" : " -- ", msg.c_str());
    }
};

TestRunner r;
#define CHECK(cond) r.check((cond), #cond, __FILE__, __LINE__)
#define CHECKM(cond, msg) r.check((cond), #cond, __FILE__, __LINE__, (msg))

// -----------------------------------------------------------------------------
// Synthetic helpers
// -----------------------------------------------------------------------------

std::vector<int32_t> make_tokens(int32_t base, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = base + static_cast<int32_t>(i);
    }
    return v;
}

// Deterministic synthetic KV: a smooth structured signal plus a seeded hash
// component. It is a function of (token, dim) so a shared token prefix has
// identical KV at both prompt positions.
float synth_value(int32_t token, uint32_t dim, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(token) * 2654435761u;
    h ^= (dim + 1u) * 2246822519u;
    h ^= seed * 3266489917u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    const float noise = (static_cast<float>(h & 0xffffu) / 65535.0f) * 2.0f - 1.0f;
    const float smooth =
        0.6f * std::sin(0.17f * static_cast<float>(token) + 0.31f * static_cast<float>(dim));
    return smooth + 0.35f * noise;
}

std::vector<float> make_kv(const std::vector<int32_t> & tokens, uint32_t dim, uint32_t seed) {
    std::vector<float> kv(tokens.size() * dim);
    for (size_t t = 0; t < tokens.size(); ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            kv[t * dim + d] = synth_value(tokens[t], d, seed);
        }
    }
    return kv;
}

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return 1.0e9;
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

Identity ident(const char * tenant, const char * session, const char * rights = "internal") {
    Identity id;
    id.tenant = tenant;
    id.session = session;
    id.rights = rights;
    return id;
}

ManagerConfig base_cfg() {
    ManagerConfig c;
    c.chunk_tokens = 8;
    c.quant_block_size = 32;
    c.rotate = true;
    c.max_rel_error = 0.05;
    c.bit_ladder = {{2, 4, 8, 16}};
    c.bit_ladder_len = 4;
    c.lossless_fallback = true;
    c.enable_guard = true;
    c.max_blocks = 256;
    c.max_live_bytes = 8ull << 20;
    c.tree_max_bytes = 4ull << 20;
    c.tree_max_nodes = 4096;
    c.store_fsync_on_append = false;
    return c;
}

void clean_dir(const std::string & dir) {
    DIR * d = opendir(dir.c_str());
    if (d != nullptr) {
        dirent * ent = nullptr;
        while ((ent = readdir(d)) != nullptr) {
            const std::string name = ent->d_name;
            if (name == "." || name == "..") continue;
            const std::string path = dir + "/" + name;
            (void)unlink(path.c_str());
        }
        closedir(d);
    }
    (void)rmdir(dir.c_str());
}

std::string temp_dir(const char * tag) {
    return std::string("/tmp/opencode/r241/") + tag + "_" + std::to_string(getpid());
}

// -----------------------------------------------------------------------------
// 1. Typed outcomes, config validation, identity/rights default-deny
// -----------------------------------------------------------------------------

void test_typed_status_and_sessions() {
    CHECK(std::string(kvint_code_reason(KvIntCode::Ok)) == "OK");
    CHECK(std::string(kvint_code_reason(KvIntCode::NotFound)) == "NODATA:not-found");
    CHECK(std::string(kvint_code_reason(KvIntCode::Expired)) == "NODATA:expired");
    CHECK(std::string(kvint_code_reason(KvIntCode::Tamper)) == "RED:tamper");
    CHECK(kvint_is_red("RED:tamper"));
    CHECK(!kvint_is_red("NODATA:not-found"));
    CHECK(kvint_is_nodata("NODATA:not-found"));
    CHECK(!kvint_is_nodata("RED:tamper"));
    CHECK(std::string(kvint_status(KvIntCode::NotFound).reason) == "NODATA:not-found");

    // Config validation failures are typed RED.
    {
        ManagerConfig c = base_cfg();
        c.bit_ladder_len = 5;
        IntegratedKvCache m(c);
        CHECK(!m.open_status().ok());
        CHECK(kvint_is_red(m.open_status().reason));
        CHECK(m.open_status().reason == "RED:invalid-config");
    }
    {
        ManagerConfig c = base_cfg();
        c.max_rel_error = -1.0;
        IntegratedKvCache m(c);
        CHECK(!m.open_status().ok());
        CHECK(m.open_status().reason == "RED:invalid-config");
    }
    {
        ManagerConfig c = base_cfg();
        c.quant_block_size = 24;
        c.rotate = true;
        IntegratedKvCache m(c);
        CHECK(!m.open_status().ok());
        CHECK(m.open_status().reason == "RED:invalid-config");
    }
    {
        ManagerConfig c = base_cfg();
        c.bit_ladder_len = 0;
        c.lossless_fallback = false;
        IntegratedKvCache m(c);
        CHECK(!m.open_status().ok());
        CHECK(m.open_status().reason == "RED:invalid-config");
    }

    IntegratedKvCache m(base_cfg());
    CHECK(m.open_status().ok());
    CHECK(m.is_open());
    CHECK(is_hex64(m.canonical_digest()));
    CHECK(is_hex64(m.receipt().receipt_sha256));

    uint64_t sid = 0;
    IStatus s = m.open_session(ident("", "s"), 0, sid);
    CHECK(!s.ok());
    CHECK(s.reason == "RED:invalid-owner");

    s = m.open_session(ident("tenant-a", "s", "UnknownQuarantine"), 0, sid);
    CHECK(!s.ok());
    CHECK(s.reason == "RED:rights-denied");

    s = m.open_session(ident("tenant-a", "s", "internal"), 0, sid);
    CHECK(s.ok());
    CHECK(sid != 0);
    uint64_t sid2 = 0;
    s = m.open_session(ident("tenant-a", "s", "internal"), 0, sid2);
    CHECK(!s.ok());
    CHECK(s.reason == "RED:duplicate-session");

    s = m.close_session(sid);
    CHECK(s.ok());
    s = m.close_session(sid);
    CHECK(!s.ok());
    CHECK(s.reason == "NODATA:session-closed");

    PromptResult out;
    s = m.process_prompt(sid, make_tokens(1, 8), make_kv(make_tokens(1, 8), 8, 1), 8, out);
    CHECK(!s.ok());
    CHECK(s.reason == "NODATA:session-closed");
}

// -----------------------------------------------------------------------------
// 2. Compressed shared-prefix cache vs exact lossless control at equal budget
// -----------------------------------------------------------------------------

void test_compressed_prefix_vs_exact_control() {
    const uint32_t dim = 16;
    const std::vector<int32_t> prompt_a = make_tokens(100, 32);  // 4 chunks
    std::vector<int32_t> prompt_b(32);
    for (size_t i = 0; i < 24; ++i) prompt_b[i] = prompt_a[i];   // shared 3 chunks
    for (size_t i = 24; i < 32; ++i) prompt_b[i] = 5000 + static_cast<int32_t>(i);
    const std::vector<float> kv_a = make_kv(prompt_a, dim, 7);
    const std::vector<float> kv_b = make_kv(prompt_b, dim, 7);

    ManagerConfig comp_cfg = base_cfg();
    comp_cfg.max_rel_error = 0.05;
    ManagerConfig exact_cfg = base_cfg();
    exact_cfg.max_rel_error = 0.05;  // equal error budget; lossless has error 0
    exact_cfg.force_lossless = true;

    IntegratedKvCache comp(comp_cfg);
    IntegratedKvCache exact(exact_cfg);
    CHECK(comp.open_status().ok());
    CHECK(exact.open_status().ok());

    uint64_t c_sid = 0, e_sid = 0;
    CHECK(comp.open_session(ident("tenant-a", "shared"), 0, c_sid).ok());
    CHECK(exact.open_session(ident("tenant-a", "shared"), 0, e_sid).ok());

    PromptResult ca, cb, ea, eb;
    CHECK(comp.process_prompt(c_sid, prompt_a, kv_a, dim, ca).ok());
    CHECK(comp.process_prompt(c_sid, prompt_b, kv_b, dim, cb).ok());
    CHECK(exact.process_prompt(e_sid, prompt_a, kv_a, dim, ea).ok());
    CHECK(exact.process_prompt(e_sid, prompt_b, kv_b, dim, eb).ok());

    // Shared prefix reuse: prompt B reuses 3 of 4 chunks in both managers.
    CHECK(cb.chunks_reused == 3);
    CHECK(cb.tokens_reused == 24);
    CHECK(cb.prefill_bytes_saved == 24ull * dim * sizeof(float));
    CHECK(eb.chunks_reused == cb.chunks_reused);
    CHECK(eb.tokens_reused == cb.tokens_reused);
    CHECK(eb.prefill_bytes_saved == cb.prefill_bytes_saved);
    CHECK(cb.tree_matched_chunks == 3);
    CHECK(eb.tree_matched_chunks == 3);

    // Compressed storage is smaller than the exact lossless cache at the same
    // error budget, both live and for the newly written suffix prefill bytes.
    const Stats cs = comp.stats();
    const Stats es = exact.stats();
    CHECK(cs.live_stored_bytes > 0);
    CHECK(cs.live_stored_bytes < es.live_stored_bytes);
    CHECK(cs.live_quant_wire_bytes < es.live_quant_wire_bytes);
    CHECK(cs.live_compression_ratio < 1.0);
    CHECK(cs.live_storage_ratio < es.live_storage_ratio);
    CHECK(cs.bytes_stored_written < es.bytes_stored_written);
    CHECK(cs.wire_bytes_written < es.wire_bytes_written);
    CHECK(cb.prefill_wire_bytes_written > 0);
    CHECK(cb.prefill_wire_bytes_written < eb.prefill_wire_bytes_written);
    CHECK(cb.prefill_stored_bytes_written < eb.prefill_stored_bytes_written);
    CHECK(cs.prefill_bytes_saved == es.prefill_bytes_saved);
    CHECK(cs.blocks_hits >= 3);
    CHECK(cs.blocks_misses > 0);
    CHECK(es.blocks_hits == cs.blocks_hits);
    CHECK(es.blocks_misses == cs.blocks_misses);

    // Error budget respected; reused decoded KV stays within the same budget.
    CHECK(cb.max_rel_error <= comp_cfg.max_rel_error + 1e-12);
    CHECK(eb.max_rel_error <= exact_cfg.max_rel_error + 1e-12);
    // Compare only the reused shared-prefix tokens for compressed error.
    std::vector<float> ref_shared(24 * dim);
    std::vector<float> got_shared(24 * dim);
    std::copy(kv_b.begin(), kv_b.begin() + static_cast<std::ptrdiff_t>(24 * dim),
              ref_shared.begin());
    std::copy(cb.kv_out.begin(), cb.kv_out.begin() + static_cast<std::ptrdiff_t>(24 * dim),
              got_shared.begin());
    const double shared_err = rel_frobenius(ref_shared, got_shared);
    CHECK(shared_err <= comp_cfg.max_rel_error + 1e-5);
    // Lossless control decodes the reused prefix bit-exactly.
    std::vector<float> exact_shared(24 * dim);
    std::copy(eb.kv_out.begin(), eb.kv_out.begin() + static_cast<std::ptrdiff_t>(24 * dim),
              exact_shared.begin());
    CHECK(exact_shared == ref_shared);

    // Block metadata: compressed uses lossy quantized blocks, exact uses lossless.
    std::vector<BlockInfo> cb_blocks, eb_blocks;
    CHECK(comp.list_blocks(c_sid, cb_blocks).ok());
    CHECK(exact.list_blocks(e_sid, eb_blocks).ok());
    CHECK(cb_blocks.size() == 5);
    CHECK(eb_blocks.size() == 5);
    bool saw_lossy = false, saw_lossless_exact = true;
    for (const BlockInfo & b : cb_blocks) {
        if (!b.lossless) saw_lossy = true;
        CHECK(b.rel_error <= comp_cfg.max_rel_error + 1e-12);
        CHECK(b.stored_sha256.size() == 64);
        CHECK(b.quant_wire_bytes < b.raw_bytes);
    }
    for (const BlockInfo & b : eb_blocks) {
        if (!b.lossless || b.bits != 0 || b.rel_error != 0.0) saw_lossless_exact = false;
        CHECK(b.quant_wire_bytes > b.raw_bytes);
    }
    CHECK(saw_lossy);
    CHECK(saw_lossless_exact);

    CHECK(is_hex64(cb.receipt_sha256));
    CHECK(is_hex64(eb.receipt_sha256));
    CHECK(cb.receipt_sha256 == kvint_sha256_hex(cb.receipt_canonical.data(),
                                               cb.receipt_canonical.size()));
    CHECK(cb.receipt_sha256 != eb.receipt_sha256);
}

// -----------------------------------------------------------------------------
// 3. Tampered / missing / expired blocks are rejected and recomputed
// -----------------------------------------------------------------------------

void test_tamper_missing_expired_recompute() {
    const uint32_t dim = 16;
    const std::vector<int32_t> tokens = make_tokens(400, 16);  // 2 chunks
    const std::vector<float> kv = make_kv(tokens, dim, 11);
    const auto expect = make_kv(tokens, dim, 11);

    // --- tamper mode 0 (payload SHA/tamper layer) and mode 1 (guard layer) ---
    {
        ManagerConfig cfg = base_cfg();
        cfg.allow_fault_injection = true;
        IntegratedKvCache m(cfg);
        CHECK(m.open_status().ok());
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "tamper"), 0, sid).ok());
        PromptResult first;
        CHECK(m.process_prompt(sid, tokens, kv, dim, first).ok());
        CHECK(first.chunks_computed == 2);
        CHECK(first.chunk_digests.size() == 2);
        const std::string key0 = first.block_keys[0];
        const std::string key1 = first.block_keys[1];

        // Mode 0: stored bytes mutated while metadata SHA is stale.
        CHECK(m.inject_block_mutation(sid, key0, 0).ok());
        PromptResult after0;
        CHECK(m.process_prompt(sid, tokens, kv, dim, after0).ok());
        CHECK(after0.rejections.size() == 1);
        CHECK(after0.rejections[0] == "RED:tamper");
        CHECK(after0.reused_chunk_flags[0] == 0);
        CHECK(after0.reused_chunk_flags[1] == 1);
        CHECK(after0.chunks_computed == 1);
        CHECK(after0.chunks_reused == 1);
        const Stats s0 = m.stats();
        CHECK(s0.reject_tamper >= 1);
        CHECK(s0.recomputes >= 1);
        CHECK(rel_frobenius(expect, after0.kv_out) <= cfg.max_rel_error + 1e-5);
        // Direct load after tamper returns typed failure.
        CHECK(m.inject_block_mutation(sid, key1, 0).ok());
        std::vector<float> vals;
        LoadResult lr;
        const IStatus ls = m.load_block(sid, key1, vals, &lr);
        CHECK(!ls.ok());
        CHECK(ls.reason == "RED:tamper");
        CHECK(lr.rejected);
        CHECK(vals.empty());
        // Recompute after the direct load rejection.
        PromptResult after_direct;
        CHECK(m.process_prompt(sid, tokens, kv, dim, after_direct).ok());
        CHECK(after_direct.chunks_reused == 1);
        CHECK(after_direct.chunks_computed == 1);

        // Mode 1: metadata SHA updated, so the guard envelope SHA is the
        // rejecting layer.
        PromptResult fresh;
        CHECK(m.process_prompt(sid, tokens, kv, dim, fresh).ok());
        CHECK(m.inject_block_mutation(sid, fresh.block_keys[0], 1).ok());
        PromptResult after1;
        CHECK(m.process_prompt(sid, tokens, kv, dim, after1).ok());
        CHECK(after1.rejections.size() == 1);
        CHECK(kvint_is_red(after1.rejections[0]));
        CHECK(after1.reused_chunk_flags[0] == 0);
        CHECK(after1.chunks_computed == 1);
        const Stats s1 = m.stats();
        CHECK(s1.reject_guard >= 1);
        CHECK(s1.recomputes >= 1);
        CHECK(rel_frobenius(expect, after1.kv_out) <= cfg.max_rel_error + 1e-5);

        // Audit seam is off by default and returns typed RED.
        ManagerConfig no_fi = base_cfg();
        IntegratedKvCache m2(no_fi);
        uint64_t sid2 = 0;
        CHECK(m2.open_session(ident("tenant-a", "nofi"), 0, sid2).ok());
        PromptResult p2;
        CHECK(m2.process_prompt(sid2, tokens, kv, dim, p2).ok());
        const IStatus fi = m2.inject_block_mutation(sid2, p2.block_keys[0], 0);
        CHECK(!fi.ok());
        CHECK(fi.reason == "RED:fault-injection-disabled");
    }

    // --- missing block (removed under a live prefix path) --------------------
    {
        IntegratedKvCache m(base_cfg());
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "missing"), 0, sid).ok());
        PromptResult first;
        CHECK(m.process_prompt(sid, tokens, kv, dim, first).ok());
        CHECK(first.chunks_computed == 2);
        const std::string key0 = first.block_keys[0];
        CHECK(m.remove_block(sid, key0).ok());
        const Stats before = m.stats();
        PromptResult second;
        CHECK(m.process_prompt(sid, tokens, kv, dim, second).ok());
        CHECK(second.rejections.size() == 1);
        CHECK(second.rejections[0] == "NODATA:not-found");
        CHECK(second.tree_matched_chunks == 2);
        CHECK(second.chunks_reused == 1);
        CHECK(second.chunks_computed == 1);
        CHECK(second.reused_chunk_flags[0] == 0);
        CHECK(second.reused_chunk_flags[1] == 1);
        const Stats after = m.stats();
        CHECK(after.reject_missing == before.reject_missing + 1);
        CHECK(after.recomputes >= 1);
        CHECK(rel_frobenius(expect, second.kv_out) <= base_cfg().max_rel_error + 1e-5);
    }

    // --- expired block (deterministic logical ticks) -------------------------
    {
        ManagerConfig cfg = base_cfg();
        cfg.block_ttl_ticks = 3;
        IntegratedKvCache m(cfg);
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "expiry"), 0, sid).ok());
        PromptResult first;
        CHECK(m.process_prompt(sid, tokens, kv, dim, first).ok());  // tick 1
        CHECK(first.chunks_computed == 2);
        // Tick 2: still live.
        PromptResult live;
        CHECK(m.process_prompt(sid, tokens, kv, dim, live).ok());
        CHECK(live.chunks_reused == 2);
        CHECK(live.chunks_computed == 0);
        // Advance past expiry: tick 2 + 3 = 5, next prompt tick 6.
        m.advance_ticks(3);
        PromptResult expired;
        CHECK(m.process_prompt(sid, tokens, kv, dim, expired).ok());
        CHECK(expired.chunks_computed == 2);
        CHECK(expired.chunks_reused == 0);
        CHECK(expired.rejections.size() == 2);
        for (const std::string & why : expired.rejections) {
            CHECK(why == "NODATA:expired");
        }
        const Stats es = m.stats();
        CHECK(es.blocks_expired >= 2);
        CHECK(es.reject_expired >= 2);
        CHECK(rel_frobenius(expect, expired.kv_out) <= cfg.max_rel_error + 1e-5);
        // Fresh blocks are live again after recomputation.
        PromptResult after;
        CHECK(m.process_prompt(sid, tokens, kv, dim, after).ok());
        CHECK(after.chunks_reused == 2);
        CHECK(after.chunks_computed == 0);
    }
}

// -----------------------------------------------------------------------------
// 4. Persistent store reopen reuse, tenant/session/rights isolation
// -----------------------------------------------------------------------------

void test_persistent_reopen_and_isolation() {
    const uint32_t dim = 16;
    const std::vector<int32_t> tokens = make_tokens(700, 24);  // 3 chunks
    const std::vector<float> kv = make_kv(tokens, dim, 23);
    const std::string dir = temp_dir("persist");
    clean_dir(dir);

    ManagerConfig cfg = base_cfg();
    cfg.root_dir = dir;
    cfg.store_max_blocks = 64;
    cfg.store_quota_bytes = 4ull << 20;
    cfg.store_max_payload_bytes = 1ull << 20;
    cfg.store_max_file_bytes = 4ull << 20;
    cfg.store_fsync_on_append = false;

    std::string first_receipt;
    {
        IntegratedKvCache m1(cfg);
        CHECK(m1.open_status().ok());
        uint64_t sid = 0;
        IStatus s = m1.open_session(ident("tenant-a", "persist-s1"), 0, sid);
        CHECKM(s.ok(), s.reason);
        PromptResult p1;
        s = m1.process_prompt(sid, tokens, kv, dim, p1);
        CHECKM(s.ok(), s.reason);
        CHECK(p1.chunks_computed == 3);
        CHECK(p1.chunks_reused == 0);
        CHECK(m1.stats().live_blocks == 3);
        first_receipt = p1.receipt_sha256;
        CHECK(m1.close().ok());
        CHECK(!m1.is_open());
    }

    // Reopen the same directory. Prefix tree state is fresh, but persistent
    // guard/quant blocks rehydrate under the same ownership identity.
    {
        IntegratedKvCache m2(cfg);
        CHECKM(m2.open_status().ok(), m2.open_status().detail);
        uint64_t sid = 0;
        IStatus s = m2.open_session(ident("tenant-a", "persist-s1"), 0, sid);
        CHECK(s.ok());
        PromptResult p2;
        s = m2.process_prompt(sid, tokens, kv, dim, p2);
        CHECK(s.ok());
        CHECK(p2.chunks_reused == 3);
        CHECK(p2.chunks_computed == 0);
        CHECK(p2.prefill_bytes_saved == 24ull * dim * sizeof(float));
        CHECK(p2.chunk_digests.size() == 3);
        CHECK(m2.stats().blocks_hits >= 3);
        CHECK(m2.stats().live_blocks == 3);
        CHECK(rel_frobenius(kv, p2.kv_out) <= cfg.max_rel_error + 1e-5);
        // Reusing an existing persisted block does not rewrite it.
        CHECK(m2.stats().blocks_stored == 0);
        CHECK(m2.stats().bytes_stored_written == 0);

        // Tenant isolation: identical tokens, different tenant -> distinct key
        // and distinct store ownership, so no reuse is possible.
        uint64_t tb = 0;
        CHECK(m2.open_session(ident("tenant-b", "persist-s1"), 0, tb).ok());
        PromptResult pb;
        CHECK(m2.process_prompt(tb, tokens, kv, dim, pb).ok());
        CHECK(pb.chunks_reused == 0);
        CHECK(pb.chunks_computed == 3);
        CHECK(pb.prefill_bytes_saved == 0);
        CHECK(m2.stats().live_blocks == 6);
        std::vector<BlockInfo> b1, b2;
        CHECK(m2.list_blocks(sid, b1).ok());
        CHECK(m2.list_blocks(tb, b2).ok());
        CHECK(b1.size() == 3);
        CHECK(b2.size() == 3);
        bool disjoint = true;
        for (const BlockInfo & x : b1) {
            for (const BlockInfo & y : b2) {
                if (x.key == y.key) disjoint = false;
            }
            CHECK(x.owner.tenant == "tenant-a");
        }
        for (const BlockInfo & y : b2) CHECK(y.owner.tenant == "tenant-b");
        CHECK(disjoint);

        // Session isolation within the same tenant.
        uint64_t ta2 = 0;
        CHECK(m2.open_session(ident("tenant-a", "persist-s2"), 0, ta2).ok());
        PromptResult pa2;
        CHECK(m2.process_prompt(ta2, tokens, kv, dim, pa2).ok());
        CHECK(pa2.chunks_reused == 0);
        CHECK(pa2.chunks_computed == 3);

        // Rights isolation: close/rebind the original owner with different
        // rights; block keys and store tags are exact-match including rights.
        CHECK(m2.close_session(sid).ok());
        uint64_t restricted = 0;
        CHECK(m2.open_session(ident("tenant-a", "persist-s1", "restricted"), 0,
                              restricted).ok());
        PromptResult pr;
        CHECK(m2.process_prompt(restricted, tokens, kv, dim, pr).ok());
        CHECK(pr.chunks_reused == 0);
        CHECK(pr.chunks_computed == 3);
        std::vector<float> vals;
        CHECK(!m2.load_block(restricted, b1[0].key, vals).ok());
        CHECK(m2.stats().live_blocks == 12);
    }
    clean_dir(dir);

    // Two fresh persistent runs with the same synthetic trace produce the same
    // canonical state digest and receipt (paths are not part of receipts).
    const std::string dir_a = temp_dir("det_a");
    const std::string dir_b = temp_dir("det_b");
    clean_dir(dir_a);
    clean_dir(dir_b);
    ManagerConfig ca = cfg;
    ca.root_dir = dir_a;
    ManagerConfig cb = cfg;
    cb.root_dir = dir_b;
    Receipt ra, rb;
    Stats sa, sb;
    {
        IntegratedKvCache ma(ca);
        IntegratedKvCache mb(cb);
        CHECK(ma.open_status().ok());
        CHECK(mb.open_status().ok());
        uint64_t xa = 0, xb = 0;
        CHECK(ma.open_session(ident("tenant-a", "det"), 0, xa).ok());
        CHECK(mb.open_session(ident("tenant-a", "det"), 0, xb).ok());
        PromptResult pa, pb;
        CHECK(ma.process_prompt(xa, tokens, kv, dim, pa).ok());
        CHECK(mb.process_prompt(xb, tokens, kv, dim, pb).ok());
        CHECK(pa.receipt_sha256 == pb.receipt_sha256);
        ra = ma.receipt();
        rb = mb.receipt();
        sa = ma.stats();
        sb = mb.stats();
    }
    CHECK(ra.receipt_sha256 == rb.receipt_sha256);
    CHECK(ra.state_digest == rb.state_digest);
    CHECK(sa.canonical() == sb.canonical());
    CHECK(is_hex64(first_receipt));
    clean_dir(dir_a);
    clean_dir(dir_b);
}

// -----------------------------------------------------------------------------
// 5. Eviction (LRU), pinning, bounds and all-pinned refusal
// -----------------------------------------------------------------------------

void test_eviction_pin_and_bounds() {
    const uint32_t dim = 16;
    const std::vector<int32_t> ta = make_tokens(10, 16);   // 2 chunks
    const std::vector<int32_t> tb = make_tokens(200, 16);  // 2 chunks
    const std::vector<int32_t> tc = make_tokens(900, 16);  // 2 chunks
    const std::vector<float> kva = make_kv(ta, dim, 3);
    const std::vector<float> kvb = make_kv(tb, dim, 3);
    const std::vector<float> kvc = make_kv(tc, dim, 3);

    ManagerConfig cfg = base_cfg();
    cfg.max_blocks = 4;
    cfg.max_live_bytes = 8ull << 20;
    IntegratedKvCache m(cfg);
    uint64_t sid = 0;
    CHECK(m.open_session(ident("tenant-a", "evict"), 0, sid).ok());

    PromptResult pa, pb;
    CHECK(m.process_prompt(sid, ta, kva, dim, pa).ok());
    CHECK(m.process_prompt(sid, tb, kvb, dim, pb).ok());
    CHECK(m.stats().live_blocks == 4);
    const std::string a0 = pa.block_keys[0];
    const std::string a1 = pa.block_keys[1];
    const std::string b0 = pb.block_keys[0];
    const std::string b1 = pb.block_keys[1];

    // Pin one cold block; LRU eviction must skip it and pick oldest unpinned.
    CHECK(m.pin_block(sid, a0, true).ok());
    CHECK(m.stats().blocks_pinned == 1);
    PromptResult pc;
    CHECK(m.process_prompt(sid, tc, kvc, dim, pc).ok());
    CHECK(pc.chunks_computed == 2);
    CHECK(pc.blocks_evicted == 2);
    CHECK(m.stats().live_blocks == 4);
    CHECK(m.stats().blocks_evicted == 2);
    CHECK(m.stats().evictions >= 2);
    BlockInfo info;
    CHECK(m.block_info(sid, a0, info).ok());
    CHECK(info.pinned);
    CHECK(!m.block_info(sid, a1, info).ok());
    CHECK(!m.block_info(sid, b0, info).ok());
    CHECK(m.block_info(sid, b1, info).ok());
    CHECK(m.block_info(sid, pc.block_keys[0], info).ok());
    CHECK(m.block_info(sid, pc.block_keys[1], info).ok());
    CHECK(rel_frobenius(kvc, pc.kv_out) <= cfg.max_rel_error + 1e-5);

    // Fill the remaining 3 slots and pin them all, then verify that an
    // over-budget insert is refused typed and recomputed without evicting.
    CHECK(m.pin_block(sid, b1, true).ok());
    CHECK(m.pin_block(sid, pc.block_keys[0], true).ok());
    CHECK(m.pin_block(sid, pc.block_keys[1], true).ok());
    CHECK(m.stats().blocks_pinned == 4);
    const std::vector<int32_t> td = make_tokens(1300, 16);
    const std::vector<float> kvd = make_kv(td, dim, 3);
    PromptResult pd;
    CHECK(m.process_prompt(sid, td, kvd, dim, pd).ok());
    CHECK(pd.chunks_computed == 2);
    CHECK(pd.chunks_failed_store == 2);
    CHECK(pd.rejections.size() == 2);
    CHECK(pd.rejections[0] == "RED:not-evictable");
    CHECK(m.stats().live_blocks == 4);
    CHECK(m.stats().blocks_pinned == 4);
    CHECK(m.stats().recompute_without_store >= 2);
    CHECK(m.stats().reject_budget >= 2);
    CHECK(rel_frobenius(kvd, pd.kv_out) <= 1e-6);

    EvictResult er = m.evict(0, 0);
    CHECK(!er.status.ok());
    CHECK(er.status.reason == "RED:not-evictable");
    CHECK(er.evicted_blocks == 0);
    CHECK(m.stats().live_blocks == 4);

    // Unpin then evict to bounds via the public API.
    CHECK(m.pin_block(sid, a0, false).ok());
    CHECK(m.pin_block(sid, b1, false).ok());
    CHECK(m.pin_block(sid, pc.block_keys[0], false).ok());
    CHECK(m.pin_block(sid, pc.block_keys[1], false).ok());
    er = m.evict(1, 8ull << 20);
    CHECK(er.status.ok());
    CHECK(er.evicted_blocks == 3);
    CHECK(m.stats().live_blocks == 1);

    // Byte budget smaller than one stored block: refuse to store, recompute.
    ManagerConfig tiny = base_cfg();
    tiny.max_blocks = 16;
    tiny.max_live_bytes = 1;
    IntegratedKvCache mt(tiny);
    uint64_t tsid = 0;
    CHECK(mt.open_session(ident("tenant-a", "tiny"), 0, tsid).ok());
    PromptResult pt;
    CHECK(mt.process_prompt(tsid, ta, kva, dim, pt).ok());
    CHECK(pt.chunks_computed == 2);
    CHECK(pt.chunks_failed_store == 2);
    CHECK(pt.rejections.size() == 2);
    CHECK(pt.rejections[0] == "RED:byte-budget");
    CHECK(mt.stats().live_blocks == 0);
    CHECK(rel_frobenius(kva, pt.kv_out) <= 1e-6);
}

// -----------------------------------------------------------------------------
// 6. Codec budgets, lossless fallback and codec-failure recomputation
// -----------------------------------------------------------------------------

void test_codec_budgets_and_fallbacks() {
    const uint32_t dim = 16;
    const std::vector<int32_t> tokens = make_tokens(2100, 8);  // 1 chunk, 128 floats
    const std::vector<float> kv = make_kv(tokens, dim, 31);

    // Error budget 0 forces lossless fallback; cached decode is bit-exact.
    {
        ManagerConfig cfg = base_cfg();
        cfg.max_rel_error = 0.0;
        cfg.lossless_fallback = true;
        IntegratedKvCache m(cfg);
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "fallback"), 0, sid).ok());
        PromptResult p1;
        CHECK(m.process_prompt(sid, tokens, kv, dim, p1).ok());
        CHECK(p1.chunks_computed == 1);
        CHECK(p1.chunks_failed_store == 0);
        CHECK(m.stats().lossless_fallbacks == 1);
        std::vector<BlockInfo> blocks;
        CHECK(m.list_blocks(sid, blocks).ok());
        CHECK(blocks.size() == 1);
        CHECK(blocks[0].lossless);
        CHECK(blocks[0].bits == 0);
        CHECK(blocks[0].rel_error == 0.0);
        PromptResult p2;
        CHECK(m.process_prompt(sid, tokens, kv, dim, p2).ok());
        CHECK(p2.chunks_reused == 1);
        CHECK(p2.kv_out == kv);
        CHECK(rel_frobenius(kv, p2.kv_out) == 0.0);
    }

    // Byte budget selects a lower-bit codec that satisfies both budgets.
    {
        ManagerConfig cfg = base_cfg();
        cfg.max_rel_error = 0.20;
        cfg.block_wire_budget = 130;  // 8-bit wire is ~184 for 128 elems
        IntegratedKvCache m(cfg);
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "budget"), 0, sid).ok());
        PromptResult p;
        CHECK(m.process_prompt(sid, tokens, kv, dim, p).ok());
        CHECK(p.chunks_computed == 1);
        CHECK(p.chunks_failed_store == 0);
        std::vector<BlockInfo> blocks;
        CHECK(m.list_blocks(sid, blocks).ok());
        CHECK(blocks.size() == 1);
        CHECK(blocks[0].quant_wire_bytes <= cfg.block_wire_budget);
        CHECK(blocks[0].rel_error <= cfg.max_rel_error + 1e-12);
        CHECK(!blocks[0].lossless);
        CHECK(blocks[0].bits <= 8);
    }

    // Impossible byte budget (below every codec, including lossless) refuses
    // storage typed and recomputes without evicting/corrupting the result.
    {
        ManagerConfig cfg = base_cfg();
        cfg.max_rel_error = 0.20;
        cfg.block_wire_budget = 40;  // smaller than any wire (header is 40)
        IntegratedKvCache m(cfg);
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "tight"), 0, sid).ok());
        PromptResult p;
        CHECK(m.process_prompt(sid, tokens, kv, dim, p).ok());
        CHECK(p.chunks_computed == 1);
        CHECK(p.chunks_failed_store == 1);
        CHECK(p.rejections.size() == 1);
        CHECK(p.rejections[0] == "RED:byte-budget");
        CHECK(m.stats().live_blocks == 0);
        CHECK(m.stats().recompute_without_store == 1);
        CHECK(rel_frobenius(kv, p.kv_out) <= 1e-6);
    }

    // Non-finite KV makes quantization and lossless raw encoding fail; the
    // manager recomputes and reports typed RED:codec-error without caching.
    {
        ManagerConfig cfg = base_cfg();
        cfg.max_rel_error = 0.10;
        IntegratedKvCache m(cfg);
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "nan"), 0, sid).ok());
        std::vector<float> bad = kv;
        bad[3] = std::nanf("");
        PromptResult p;
        CHECK(m.process_prompt(sid, tokens, bad, dim, p).ok());
        CHECK(p.chunks_computed == 1);
        CHECK(p.chunks_failed_store == 1);
        CHECK(p.rejections.size() == 1);
        CHECK(p.rejections[0] == "RED:codec-error");
        CHECK(m.stats().reject_codec >= 1);
        CHECK(m.stats().live_blocks == 0);
        CHECK(m.stats().recompute_without_store == 1);
        CHECK(std::isnan(p.kv_out[3]));
    }

    // Per-block raw cap refuses storage typed and recomputes.
    {
        ManagerConfig cfg = base_cfg();
        cfg.max_block_raw_bytes = 64;  // block raw is 512 bytes
        IntegratedKvCache m(cfg);
        uint64_t sid = 0;
        CHECK(m.open_session(ident("tenant-a", "rawcap"), 0, sid).ok());
        PromptResult p;
        CHECK(m.process_prompt(sid, tokens, kv, dim, p).ok());
        CHECK(p.chunks_failed_store == 1);
        CHECK(p.rejections.size() == 1);
        CHECK(p.rejections[0] == "RED:byte-budget");
        CHECK(m.stats().live_blocks == 0);
        CHECK(rel_frobenius(kv, p.kv_out) <= 1e-6);
    }
}

// -----------------------------------------------------------------------------
// 7. Determinism, receipts, stats/ratios, and no-sharing control
// -----------------------------------------------------------------------------

void test_determinism_receipts_and_control() {
    const uint32_t dim = 16;
    const std::vector<int32_t> ta = make_tokens(300, 24);  // 3 chunks
    std::vector<int32_t> tb = make_tokens(300, 32);        // shares 3 chunks
    for (size_t i = 24; i < 32; ++i) tb[i] = 8000 + static_cast<int32_t>(i);
    const std::vector<float> kva = make_kv(ta, dim, 41);
    const std::vector<float> kvb = make_kv(tb, dim, 41);

    auto run = [&](IntegratedKvCache & m, uint64_t & sid, PromptResult & pa,
                   PromptResult & pb) {
        CHECK(m.open_status().ok());
        CHECK(m.open_session(ident("tenant-a", "determinism"), 0, sid).ok());
        CHECK(m.process_prompt(sid, ta, kva, dim, pa).ok());
        CHECK(m.process_prompt(sid, tb, kvb, dim, pb).ok());
    };

    ManagerConfig cfg = base_cfg();
    cfg.max_rel_error = 0.05;
    IntegratedKvCache m1(cfg);
    IntegratedKvCache m2(cfg);
    uint64_t s1 = 0, s2 = 0;
    PromptResult a1, b1, a2, b2;
    run(m1, s1, a1, b1);
    run(m2, s2, a2, b2);

    CHECK(s1 == s2);
    CHECK(a1.receipt_canonical == a2.receipt_canonical);
    CHECK(a1.receipt_sha256 == a2.receipt_sha256);
    CHECK(b1.receipt_canonical == b2.receipt_canonical);
    CHECK(b1.receipt_sha256 == b2.receipt_sha256);
    CHECK(b1.kv_out == b2.kv_out);
    CHECK(is_hex64(b1.receipt_sha256));
    CHECK(b1.receipt_sha256 ==
          kvint_sha256_hex(b1.receipt_canonical.data(), b1.receipt_canonical.size()));

    const Stats st1 = m1.stats();
    const Stats st2 = m2.stats();
    CHECK(st1.canonical() == st2.canonical());
    CHECK(st1.sha256() == st2.sha256());
    CHECK(m1.canonical_state() == m2.canonical_state());
    CHECK(m1.canonical_digest() == m2.canonical_digest());

    const Receipt r1 = m1.receipt();
    const Receipt r2 = m2.receipt();
    CHECK(r1.receipt_canonical == r2.receipt_canonical);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.state_digest == r2.state_digest);
    CHECK(r1.receipt_sha256 ==
          kvint_sha256_hex(r1.receipt_canonical.data(), r1.receipt_canonical.size()));
    CHECK(r1.state_digest ==
          kvint_sha256_hex(r1.state_canonical.data(), r1.state_canonical.size()));
    CHECK(r1.prompts == 2);
    CHECK(r1.live_blocks == 4);
    CHECK(r1.hits >= 3);
    CHECK(r1.misses > 0);

    // Required stats sanity: hits/misses, bytes saved, ratios.
    CHECK(st1.prompts == 2);
    CHECK(st1.tokens_seen == ta.size() + tb.size());
    CHECK(st1.tokens_reused == 24);
    CHECK(st1.tokens_computed == 32);
    CHECK(st1.prefill_bytes_saved == 24ull * dim * sizeof(float));
    CHECK(st1.raw_bytes_written > 0);
    CHECK(st1.bytes_stored_written > 0);
    CHECK(st1.live_storage_ratio <= 1.0);
    CHECK(st1.live_compression_ratio < 1.0);
    CHECK(st1.live_stored_bytes <= st1.live_raw_bytes);

    // No-sharing control: a fresh tenant session in the same manager must
    // recompute every chunk, not reuse any block from tenant-a.
    uint64_t tsid = 0;
    CHECK(m1.open_session(ident("tenant-b", "control"), 0, tsid).ok());
    PromptResult control;
    CHECK(m1.process_prompt(tsid, tb, kvb, dim, control).ok());
    CHECK(control.chunks_reused == 0);
    CHECK(control.chunks_computed == control.chunks_total);
    CHECK(control.prefill_bytes_saved == 0);
    CHECK(control.tree_matched_chunks == 0);
    CHECK(std::find(control.block_keys.begin(), control.block_keys.end(),
                    b1.block_keys[0]) == control.block_keys.end());

    // Empty prompt, wrong kv shape and bad dim are typed refusals.
    PromptResult bad;
    IStatus s = m1.process_prompt(s1, std::vector<int32_t>(), std::vector<float>(), dim, bad);
    CHECK(!s.ok());
    CHECK(s.reason == "NODATA:empty-prompt");
    s = m1.process_prompt(s1, ta, std::vector<float>(3, 0.0f), dim, bad);
    CHECK(!s.ok());
    CHECK(s.reason == "RED:invalid-argument");
    s = m1.process_prompt(s1, ta, kva, 0, bad);
    CHECK(!s.ok());
    CHECK(s.reason == "RED:invalid-argument");

    // Public deterministic helpers agree with prompt metadata.
    CHECK(IntegratedKvCache::chunk_digest_hex(ta.data(), 8) ==
          a1.chunk_digests[0]);
    CHECK(IntegratedKvCache::block_key_for_chunk(ident("tenant-a", "determinism"),
                                                 tb.data(), 8, dim) == b1.block_keys[0]);
}

}  // namespace

int main() {
    test_typed_status_and_sessions();
    test_compressed_prefix_vs_exact_control();
    test_tamper_missing_expired_recompute();
    test_persistent_reopen_and_isolation();
    test_eviction_pin_and_bounds();
    test_codec_budgets_and_fallbacks();
    test_determinism_receipts_and_control();

    std::printf("R241 kv_cache_integrated SYNTHETIC tests: passed=%d failed=%d\n",
                r.passed, r.failed);
    return r.failed == 0 ? 0 : 1;
}
