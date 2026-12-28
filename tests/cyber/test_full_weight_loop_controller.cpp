// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_weight_loop_controller; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (R408 full-weight multi-hop/loop orchestrator design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 deterministic unit suite for:
//   cyber_llama::fwlc::full_weight_loop_controller (R408, Plan 48).
// SYNTHETIC fixtures only: no real weights, no model, no I/O/GPU/wall clock and
// no quantum/plasma/physical-spacetime claim. Zero external test framework.

#include "cyber_llama/full_weight_loop_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::fwlc;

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
                         file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool is_sha256_hex(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

LayerSpec make_layer(uint32_t layer, uint64_t bytes, bool available = true,
                     bool resident = false) {
    LayerSpec l;
    l.layer = layer;
    l.shard_id = "shard-" + std::to_string(layer);
    l.shard_bytes = bytes;
    l.shard_available = available;
    l.initially_resident = resident;
    l.self_weight = 0.72;
    l.neighbor_weight = 0.22;
    l.bias = 0.35;
    return l;
}

HopSpec make_hop(uint32_t index, std::vector<uint32_t> layers,
                 uint64_t base = 1000, uint64_t extra = 100,
                 uint64_t shadow = 200, LoopMode mode = LoopMode::Banach) {
    HopSpec h;
    h.hop_index = index;
    h.layers = std::move(layers);
    h.mode = mode;
    h.kv_base_bytes = base;
    h.kv_extra_bytes = extra;
    h.kv_shadow_raw_bytes_per_pass = shadow;
    return h;
}

const LayerSpec * find_layer(const ModelPlan & m, uint32_t layer) {
    for (const LayerSpec & l : m.layers) {
        if (l.layer == layer) return &l;
    }
    return nullptr;
}

std::vector<double> reference_banach(const Request & req, uint32_t passes) {
    std::vector<double> state = req.initial_state;
    for (uint32_t p = 0; p < passes; ++p) {
        for (const HopSpec & hop : req.hops) {
            for (uint32_t li : hop.layers) {
                const LayerSpec * spec = find_layer(req.model, li);
                if (spec == nullptr) return {};
                std::vector<double> out;
                apply_synthetic_layer(*spec, state, out);
                state.swap(out);
            }
        }
    }
    return state;
}

Request make_large_request() {
    Request req;
    req.task_id = "synthetic-large-multihop";
    req.model.name = "synthetic-12x8";
    req.model.n_layers = 12;
    req.model.dim = 8;
    for (uint32_t l = 0; l < 12; ++l) {
        req.model.layers.push_back(make_layer(l, 4096, true, false));
    }
    req.hops.push_back(make_hop(0, {0, 1, 2, 3}));
    req.hops.push_back(make_hop(1, {4, 5, 6, 7}));
    req.hops.push_back(make_hop(2, {8, 9, 10, 11}));
    req.initial_state = {0.25, -0.40, 0.30, 0.10, -0.20, 0.45, -0.35, 0.15};
    req.target_state = reference_banach(req, 3);
    return req;
}

Config make_large_config() {
    Config c = default_config();
    c.policy = MobilizationPolicy::OnDemand;
    c.enable_prefetch = true;
    c.prefetch_lookahead = 4;
    c.vram_budget_bytes = 16384; // four 4096-byte shards; model needs 49152
    c.max_layer_evals = 256;
    c.compute_us_per_eval = 1.0;
    c.transfer_bytes_per_us = 1024.0;
    c.transfer_fixed_us = 2.0;
    c.prefetch_overlap_fraction = 0.75;
    c.kv.enabled = true;
    c.kv.compression_ratio = 0.25;
    c.kv.max_ratio = 1.25;
    c.halt.min_loop_passes = 3;
    c.halt.max_loop_passes = 3;
    c.halt.residual_threshold = 1.0e-4;
    c.halt.allow_early_halt = false;
    c.halt.require_verifier = false;
    return c;
}

Request make_small_request() {
    Request req;
    req.task_id = "synthetic-small-fitting";
    req.model.name = "synthetic-4x4";
    req.model.n_layers = 4;
    req.model.dim = 4;
    for (uint32_t l = 0; l < 4; ++l) {
        req.model.layers.push_back(make_layer(l, 1024, true, true));
    }
    req.hops.push_back(make_hop(0, {0, 1}, 800, 50, 80));
    req.hops.push_back(make_hop(1, {2, 3}, 800, 50, 80));
    req.initial_state = {0.3, -0.5, 0.2, 0.4};
    req.target_state = reference_banach(req, 2);
    return req;
}

Config make_small_config() {
    Config c = default_config();
    c.policy = MobilizationPolicy::OnDemand;
    c.enable_prefetch = true;
    c.prefetch_lookahead = 2;
    c.vram_budget_bytes = 8192; // all 4096 bytes fit (preloaded)
    c.max_layer_evals = 64;
    c.kv.enabled = true;
    c.kv.compression_ratio = 0.25;
    c.kv.max_ratio = 1.25;
    c.halt.min_loop_passes = 2;
    c.halt.max_loop_passes = 2;
    c.halt.allow_early_halt = false;
    return c;
}

struct VerifierCtx {
    double score = 0.9;
    int32_t rc = 0;
    bool nan_score = false;
    double seen_residual = -1.0;
    int calls = 0;
};

int32_t test_verifier(const double * state, int32_t dim, double residual,
                      double * score, void * ctx) {
    VerifierCtx * v = static_cast<VerifierCtx *>(ctx);
    if (v == nullptr || score == nullptr) return 1;
    ++v->calls;
    v->seen_residual = residual;
    for (int32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(state[i])) return 2;
    }
    if (v->rc != 0) return v->rc;
    if (v->nan_score) {
        *score = std::numeric_limits<double>::quiet_NaN();
        return 0;
    }
    *score = v->score;
    return 0;
}

// ---------------------------------------------------------------------------
// 1. Metadata / config validation
// ---------------------------------------------------------------------------

void test_metadata_and_config() {
    std::printf("[1] metadata / config validation\n");
    const std::string cls = execution_class();
    CHECK(cls == "classical-cpu-deterministic-synthetic");
    CHECK(cls.find("quantum") == std::string::npos);
    CHECK(cls.find("classical") != std::string::npos);
    const std::string scope = scope_note();
    CHECK(scope.find("SYNTHETIC") != std::string::npos);
    CHECK(scope.find("no quantum") != std::string::npos);
    CHECK(std::string(boundary_notice()).find("SYNTHETIC") != std::string::npos);

    CHECK(std::string(status_reason(Status::Ok)) == "OK");
    CHECK(std::string(status_reason(Status::NoDataMissingWeights)) ==
          "NODATA:missing-weights");
    CHECK(std::string(status_reason(Status::NoDataMissingShard)) ==
          "NODATA:missing-shard");
    CHECK(std::string(status_reason(Status::RedTamper)) == "RED:tamper");
    CHECK(std::string(status_reason(Status::RedNonFinite)) == "RED:non-finite");
    CHECK(status_ok(Status::Ok));
    CHECK(status_nodata(Status::NoDataMissingShard));
    CHECK(status_red(Status::RedKvBudgetExceeded));
    CHECK(!status_ok(Status::RedKvBudgetExceeded));

    CHECK(loop_mode_evals_per_layer(LoopMode::Banach) == 1u);
    CHECK(loop_mode_evals_per_layer(LoopMode::Anchored) == 1u);
    CHECK(loop_mode_evals_per_layer(LoopMode::Heun) == 2u);
    CHECK(loop_mode_evals_per_layer(LoopMode::Accelerated) == 1u);
    CHECK(std::string(loop_mode_name(LoopMode::Heun)) == "Heun");

    Config c = default_config();
    std::string reason;
    CHECK(validate_config(c, &reason));
    CHECK(reason == "OK");
    Config bad_vram = c;
    bad_vram.vram_budget_bytes = 0;
    CHECK(!validate_config(bad_vram, &reason));
    CHECK(reason.find("NODATA:invalid-config") == 0u);
    Config bad_ratio = c;
    bad_ratio.kv.max_ratio = 1.5;
    CHECK(!validate_config(bad_ratio, &reason));
    Config unsafe = c;
    unsafe.allow_intermediate_commit = true;
    CHECK(!validate_config(unsafe, &reason));
    CHECK(reason == "RED:unsafe-commit");
    Config bad_modes = c;
    bad_modes.pass_modes = {LoopMode::Banach, LoopMode::Heun};
    bad_modes.halt.max_loop_passes = 1;
    CHECK(!validate_config(bad_modes, &reason));

    CHECK(compressed_shadow_bytes(600, c.kv) == 150u);
    CompressedKvConfig raw = c.kv;
    raw.enabled = false;
    CHECK(compressed_shadow_bytes(600, raw) == 600u);
}

// ---------------------------------------------------------------------------
// 2. Synthetic large multi-hop task: measured controller advantage + controls
// ---------------------------------------------------------------------------

void test_large_multi_hop_vs_controls() {
    std::printf("[2] large synthetic multi-hop controller vs matched controls\n");
    const Request req = make_large_request();
    const Config cfg = make_large_config();

    const RunReceipt full = run(req, cfg);
    CHECK(full.synthetic);
    CHECK(full.status == Status::Ok);
    CHECK(full.reason == "OK");
    CHECK(full.committed);
    CHECK(full.commit_pass == 2u);
    CHECK(full.passes_executed == 3u);
    CHECK(full.commit_pass + 1u == full.passes_executed);
    CHECK(full.post_commit_mutations == 0u);
    CHECK(full.hops_executed == 9u);
    CHECK(full.layer_evals == 36u);
    CHECK(full.eval_budget == 256u);
    CHECK(full.has_working_state);
    CHECK(full.has_final_state);
    CHECK(full.final_state == req.target_state);

    CHECK(full.mobilization_used);
    CHECK(full.prefetch_used);
    CHECK(full.transfers > 0u);
    CHECK(full.bytes_loaded > 0u);
    CHECK(full.evictions > 0u);
    CHECK(full.prefetch_loads > 0u);
    CHECK(full.prefetch_hits > 0u);
    CHECK(full.vram_peak_bytes <= cfg.vram_budget_bytes);
    CHECK(full.vram_peak_bytes == cfg.vram_budget_bytes);
    CHECK(full.vram_budget_bytes == cfg.vram_budget_bytes);

    CHECK(full.kv_checked);
    CHECK(full.kv_within_budget);
    CHECK(full.kv_base_bytes == 3000u);
    CHECK(full.kv_extra_bytes == 300u);
    CHECK(full.kv_shadow_bytes == 300u);
    CHECK(full.kv_looped_bytes == 3600u);
    CHECK(full.kv_staged_bytes == 3000u);
    CHECK(std::fabs(full.kv_ratio - 1.2) < 1.0e-12);
    CHECK(full.kv_ratio <= 1.25);

    CHECK(full.has_quality);
    CHECK(full.quality > 0.999999);
    CHECK(full.passes.size() == 3u);
    CHECK(!full.passes.empty() && full.passes.back().halted_after);
    CHECK(!full.passes.empty() && full.passes.back().halt_reason == "max-passes");
    CHECK(full.latency_proxy_us > 0.0);
    CHECK(std::fabs(full.latency_proxy_us -
                    (full.compute_proxy_us + full.transfer_proxy_us)) < 1.0e-9);
    CHECK(full.compute_proxy_us == 36.0);
    CHECK(full.transfer_overlap_saved_us > 0.0);

    std::string err;
    CHECK(verify_receipt(full, &err));
    CHECK(err == "OK");
    CHECK(verify_receipt(full, req, cfg, &err));
    CHECK(err == "OK");
    CHECK(is_sha256_hex(full.receipt_sha256));
    CHECK(is_sha256_hex(full.result_sha256));

    const Comparison cmp = run_comparison(req, cfg);
    std::printf("    full q=%.6f evals=%u lat=%.3f transfers=%u evict=%u hit=%u\n",
                cmp.full_quality, cmp.full_evals, cmp.full_latency_proxy_us,
                cmp.full.transfers, cmp.full.evictions, cmp.full.prefetch_hits);
    std::printf("    naive status=%s q=%.6f evals=%u lat=%.3f\n",
                status_reason(cmp.naive_no_mobilization.status), cmp.naive_quality,
                cmp.naive_evals, cmp.naive_latency_proxy_us);
    std::printf("    noloop q=%.6f evals=%u lat=%.3f  singlehop q=%.6f evals=%u\n",
                cmp.no_loop_quality, cmp.no_loop_evals, cmp.no_loop_latency_proxy_us,
                cmp.single_hop_quality, cmp.single_hop_evals);
    std::printf("    noprefetch lat=%.3f  verdict=%s\n",
                cmp.no_prefetch.latency_proxy_us, cmp.verdict.c_str());

    CHECK(cmp.full_ok);
    CHECK(cmp.full.status == Status::Ok);
    CHECK(!cmp.naive_ok);
    CHECK(cmp.naive_no_mobilization.status == Status::RedVramBudgetExceeded);
    CHECK(cmp.naive_no_mobilization.reason == "RED:vram-budget-exceeded");
    CHECK(!cmp.naive_fit);
    CHECK(cmp.no_loop_ok);
    CHECK(cmp.single_hop_ok);
    CHECK(cmp.full_quality > cmp.no_loop_quality + 0.02);
    CHECK(cmp.full_quality > cmp.single_hop_quality + 0.05);
    CHECK(cmp.quality_delta_vs_no_loop > 0.02);
    CHECK(cmp.quality_delta_vs_single_hop > 0.05);
    CHECK(cmp.full_quality_retained_vs_no_loop);
    CHECK(cmp.full_quality_retained_vs_single_hop);
    CHECK(cmp.vram_peak_saved_vs_naive);
    CHECK(!cmp.latency_saved_vs_naive); // naive baseline is infeasible
    CHECK(cmp.full_evals == 36u);
    CHECK(cmp.no_loop_evals == 12u);
    CHECK(cmp.single_hop_evals == 4u);
    CHECK(cmp.eval_budget == cfg.max_layer_evals);
    CHECK(cmp.vram_budget == cfg.vram_budget_bytes);
    CHECK(cmp.full.passes_executed == 3u);
    CHECK(cmp.no_loop.passes_executed == 1u);
    CHECK(cmp.single_hop.passes_executed == 1u);
    CHECK(cmp.no_prefetch.status == Status::Ok);
    CHECK(cmp.no_prefetch.prefetch_loads == 0u);
    CHECK(cmp.no_prefetch.prefetch_hits == 0u);
    CHECK(cmp.full.transfer_overlap_saved_us > 0.0);
    CHECK(cmp.full.transfer_proxy_us < cmp.no_prefetch.transfer_proxy_us);
    CHECK(cmp.full.latency_proxy_us < cmp.no_prefetch.latency_proxy_us);
    CHECK(cmp.verdict == "MOBILIZATION-ENABLES-FIT");
    CHECK(cmp.deterministic_controls);
    CHECK(is_sha256_hex(cmp.digest));
}

// ---------------------------------------------------------------------------
// 3. Small fitting model: honest parity, no fabricated savings
// ---------------------------------------------------------------------------

void test_small_fitting_parity() {
    std::printf("[3] small fitting model: honest parity\n");
    const Request req = make_small_request();
    const Config cfg = make_small_config();
    const RunReceipt full = run(req, cfg);
    CHECK(full.status == Status::Ok);
    CHECK(full.committed);
    CHECK(full.passes_executed == 2u);
    CHECK(full.layer_evals == 8u);
    CHECK(full.has_quality);
    CHECK(full.quality > 0.999999);
    CHECK(!full.mobilization_used);
    CHECK(full.transfers == 0u);
    CHECK(full.bytes_loaded == 0u);
    CHECK(full.evictions == 0u);
    CHECK(full.prefetch_loads == 0u);
    CHECK(full.prefetch_hits == 0u);
    CHECK(full.vram_peak_bytes == 4096u);
    CHECK(full.kv_ratio <= 1.25);
    std::string err;
    CHECK(verify_receipt(full, req, cfg, &err));

    const Comparison cmp = run_comparison(req, cfg);
    std::printf("    full q=%.6f lat=%.3f  naive q=%.6f lat=%.3f verdict=%s\n",
                cmp.full_quality, cmp.full_latency_proxy_us, cmp.naive_quality,
                cmp.naive_latency_proxy_us, cmp.verdict.c_str());
    CHECK(cmp.full_ok);
    CHECK(cmp.naive_ok);
    CHECK(cmp.naive_fit);
    CHECK(cmp.naive_same_quality);
    CHECK(std::fabs(cmp.full_quality - cmp.naive_quality) <= 1.0e-12);
    CHECK(cmp.full.final_state == cmp.naive_no_mobilization.final_state);
    CHECK(!cmp.vram_peak_saved_vs_naive);
    CHECK(!cmp.latency_saved_vs_naive);
    CHECK(cmp.latency_saved_fraction_vs_naive == 0.0);
    CHECK(cmp.full.vram_peak_bytes == cmp.naive_no_mobilization.vram_peak_bytes);
    CHECK(cmp.full.latency_proxy_us == cmp.naive_no_mobilization.latency_proxy_us);
    CHECK(cmp.verdict == "PARITY");
    CHECK(cmp.deterministic_controls);
    CHECK(cmp.full_quality_retained_vs_no_loop);
    CHECK(cmp.full_quality_retained_vs_single_hop);
}

// ---------------------------------------------------------------------------
// 4. Loop modes, early halt, non-convergence
// ---------------------------------------------------------------------------

void test_modes_halt_and_convergence() {
    std::printf("[4] loop modes / early halt / non-convergence\n");
    Request req = make_small_request();
    Config cfg = make_small_config();
    cfg.halt.min_loop_passes = 2;
    cfg.halt.max_loop_passes = 2;
    cfg.pass_modes = {LoopMode::Banach, LoopMode::Heun};
    cfg.halt.allow_early_halt = false;
    const RunReceipt mixed = run(req, cfg);
    CHECK(mixed.status == Status::Ok);
    CHECK(mixed.passes_executed == 2u);
    // 2 hops * 2 layers = 4 layer demands per pass; Banach 1x + Heun 2x.
    CHECK(mixed.layer_evals == 12u);
    CHECK(mixed.passes.size() == 2u);
    CHECK(!mixed.passes.empty() && mixed.passes[0].layer_evals == 4u);
    CHECK(mixed.passes.size() == 2u && mixed.passes[1].layer_evals == 8u);
    std::string err;
    CHECK(verify_receipt(mixed, req, cfg, &err));

    // Remaining modes are executable, deterministic and one eval per layer.
    for (LoopMode m : {LoopMode::Anchored, LoopMode::Accelerated}) {
        Request mreq = make_small_request();
        mreq.target_state.clear();
        for (HopSpec & h : mreq.hops) h.mode = m;
        Config mcfg = make_small_config();
        mcfg.halt.min_loop_passes = 1;
        mcfg.halt.max_loop_passes = 1;
        mcfg.halt.allow_early_halt = false;
        const RunReceipt m1 = run(mreq, mcfg);
        const RunReceipt m2 = run(mreq, mcfg);
        CHECK(m1.status == Status::Ok);
        CHECK(m1.committed);
        CHECK(m1.layer_evals == 4u);
        CHECK(m1.receipt_sha256 == m2.receipt_sha256);
        CHECK(verify_receipt(m1, mreq, mcfg, &err));
    }

    // High residual threshold => early halt after min passes.
    Request early_req = make_small_request();
    early_req.target_state.clear();
    Config early_cfg = make_small_config();
    early_cfg.halt.min_loop_passes = 1;
    early_cfg.halt.max_loop_passes = 4;
    early_cfg.halt.allow_early_halt = true;
    early_cfg.halt.residual_threshold = 1.0e6;
    const RunReceipt early = run(early_req, early_cfg);
    CHECK(early.status == Status::Ok);
    CHECK(early.passes_executed == 1u);
    CHECK(early.halt_used);
    CHECK(early.halt_converged);
    CHECK(early.halt_reason == "converged");
    CHECK(early.committed);
    CHECK(early.commit_pass == 0u);
    CHECK(early.passes.size() == 1u && early.passes[0].halted_after);
    CHECK(early.kv_shadow_bytes == 0u);
    CHECK(verify_receipt(early, early_req, early_cfg, &err));

    // require_convergence with impossible threshold => typed NODATA.
    Request nc_req = make_small_request();
    nc_req.target_state.clear();
    nc_req.initial_state = {0.8, -0.6, 0.5, -0.7};
    Config nc_cfg = make_small_config();
    nc_cfg.halt.min_loop_passes = 1;
    nc_cfg.halt.max_loop_passes = 1;
    nc_cfg.halt.allow_early_halt = false;
    nc_cfg.halt.require_convergence = true;
    nc_cfg.halt.residual_threshold = 0.0;
    const RunReceipt nc = run(nc_req, nc_cfg);
    CHECK(nc.status == Status::NoDataNotConverged);
    CHECK(nc.reason == "NODATA:not-converged");
    CHECK(!nc.committed);
    CHECK(!nc.has_final_state);
    CHECK(nc.passes_executed == 1u);
    CHECK(nc.halt_reason == "max-passes");
    CHECK(verify_receipt(nc, nc_req, nc_cfg, &err));
}

// ---------------------------------------------------------------------------
// 5. Guards: missing weights/shard, overbudget, nonfinite, tamper pin, budget
// ---------------------------------------------------------------------------

void test_guards() {
    std::printf("[5] guards: missing/budget/nonfinite/tamper\n");
    std::string err;

    {
        Request req = make_small_request();
        req.model.layers[1].shard_available = false;
        Config cfg = make_small_config();
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::NoDataMissingWeights);
        CHECK(r.reason == "NODATA:missing-weights");
        CHECK(!r.committed);
        CHECK(!r.has_final_state);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_small_request();
        // Remove layer 2 descriptor while hop 1 still references it.
        req.model.layers.erase(req.model.layers.begin() + 2);
        Config cfg = make_small_config();
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::NoDataMissingShard);
        CHECK(r.reason == "NODATA:missing-shard");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_small_request();
        req.model.layers[0].shard_bytes = 65536;
        req.model.layers[0].initially_resident = false;
        Config cfg = make_small_config();
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedVramBudgetExceeded);
        CHECK(r.reason == "RED:vram-budget-exceeded");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_small_request();
        req.hops[0].kv_extra_bytes = 3000; // (1000+3000)/1000 = 4 > 1.25
        Config cfg = make_small_config();
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedKvBudgetExceeded);
        CHECK(r.reason == "RED:kv-budget-exceeded");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_large_request();
        Config cfg = make_large_config();
        cfg.kv.enabled = false; // shadow raw 600 * 2 extra passes => 4500/3000=1.5
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedKvBudgetExceeded);
        CHECK(r.reason == "RED:kv-budget-exceeded");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_large_request();
        Config cfg = make_large_config();
        cfg.max_layer_evals = 5; // fails during pass 1 after 5 evaluations
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::NoDataBudgetExhausted);
        CHECK(r.reason == "NODATA:budget-exhausted");
        CHECK(!r.committed);
        CHECK(r.layer_evals == 5u);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_small_request();
        req.initial_state[0] = std::numeric_limits<double>::quiet_NaN();
        Config cfg = make_small_config();
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedNonFinite);
        CHECK(r.reason == "RED:non-finite");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_small_request();
        req.model.layers[0].bias =
            std::numeric_limits<double>::infinity();
        Config cfg = make_small_config();
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedNonFinite);
        CHECK(r.reason == "RED:non-finite");
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = make_small_request();
        Config cfg = make_small_config();
        const std::string good = compute_input_sha256(req, cfg);
        req.expected_input_sha256 = good;
        const RunReceipt ok = run(req, cfg);
        CHECK(ok.status == Status::Ok);
        CHECK(verify_receipt(ok, req, cfg, &err));
        req.expected_input_sha256 = "0000" + good.substr(4);
        const RunReceipt tampered = run(req, cfg);
        CHECK(tampered.status == Status::RedTamper);
        CHECK(tampered.reason == "RED:tamper");
        CHECK(!tampered.committed);
        CHECK(verify_receipt(tampered, &err));
    }
}

// ---------------------------------------------------------------------------
// 6. Halt/verifier gates and final-pass-only commit
// ---------------------------------------------------------------------------

void test_verifier_and_commit_gates() {
    std::printf("[6] verifier / halt / final-pass-only commit gates\n");
    std::string err;
    const Request base = make_small_request();
    const Config base_cfg = make_small_config();

    {
        Config cfg = base_cfg;
        cfg.allow_intermediate_commit = true;
        const RunReceipt r = run(base, cfg);
        CHECK(r.status == Status::RedUnsafeCommit);
        CHECK(r.reason == "RED:unsafe-commit");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Config cfg = base_cfg;
        cfg.commit_final_only = false;
        const RunReceipt r = run(base, cfg);
        CHECK(r.status == Status::RedUnsafeCommit);
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = base;
        Config cfg = base_cfg;
        cfg.halt.require_verifier = true;
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::NoDataVerifierMissing);
        CHECK(r.reason == "NODATA:verifier-missing");
        CHECK(r.verifier_required);
        CHECK(!r.verifier_used);
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = base;
        Config cfg = base_cfg;
        cfg.halt.require_verifier = true;
        VerifierCtx vctx;
        vctx.score = 0.2;
        req.verifier = test_verifier;
        req.verifier_ctx = &vctx;
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedVerifierRejected);
        CHECK(r.reason == "RED:verifier-rejected");
        CHECK(r.verifier_used);
        CHECK(!r.verifier_passed);
        CHECK(std::fabs(r.verifier_score - 0.2) < 1.0e-12);
        CHECK(!r.committed);
        CHECK(!r.has_final_state);
        CHECK(vctx.calls == 1);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = base;
        Config cfg = base_cfg;
        cfg.halt.require_verifier = true;
        VerifierCtx vctx;
        vctx.score = 0.95;
        req.verifier = test_verifier;
        req.verifier_ctx = &vctx;
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::Ok);
        CHECK(r.verifier_required);
        CHECK(r.verifier_used);
        CHECK(r.verifier_passed);
        CHECK(r.verifier_independent);
        CHECK(std::fabs(r.verifier_score - 0.95) < 1.0e-12);
        CHECK(r.committed);
        CHECK(r.commit_pass + 1u == r.passes_executed);
        CHECK(r.post_commit_mutations == 0u);
        CHECK(r.has_final_state);
        CHECK(vctx.calls == 1);
        CHECK(vctx.seen_residual >= 0.0);
        CHECK(verify_receipt(r, req, cfg, &err));
    }
    {
        Request req = base;
        Config cfg = base_cfg;
        cfg.halt.require_verifier = true;
        VerifierCtx vctx;
        vctx.nan_score = true;
        req.verifier = test_verifier;
        req.verifier_ctx = &vctx;
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedNonFinite);
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = base;
        Config cfg = base_cfg;
        cfg.halt.require_verifier = true;
        VerifierCtx vctx;
        vctx.score = 1.5;
        req.verifier = test_verifier;
        req.verifier_ctx = &vctx;
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedVerifierInvalidScore);
        CHECK(r.reason == "RED:verifier-invalid-score");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = base;
        Config cfg = base_cfg;
        cfg.halt.require_verifier = true;
        VerifierCtx vctx;
        vctx.rc = 7;
        req.verifier = test_verifier;
        req.verifier_ctx = &vctx;
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::NoDataVerifierUnavailable);
        CHECK(r.reason == "NODATA:verifier-unavailable");
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
    {
        Request req = base;
        Config cfg = base_cfg;
        cfg.halt.require_verifier = true;
        cfg.verifier_id = cfg.producer_id; // same producer/judge identity
        VerifierCtx vctx;
        vctx.score = 0.95;
        req.verifier = test_verifier;
        req.verifier_ctx = &vctx;
        const RunReceipt r = run(req, cfg);
        CHECK(r.status == Status::RedVerifierNotIndependent);
        CHECK(r.reason == "RED:verifier-not-independent");
        CHECK(!r.verifier_independent);
        CHECK(!r.committed);
        CHECK(verify_receipt(r, &err));
    }
}

// ---------------------------------------------------------------------------
// 7. Receipt determinism and tamper detection
// ---------------------------------------------------------------------------

void test_receipt_determinism_and_tamper() {
    std::printf("[7] receipt determinism and tamper detection\n");
    const Request req = make_large_request();
    const Config cfg = make_large_config();
    const RunReceipt a = run(req, cfg);
    const RunReceipt b = run(req, cfg);
    CHECK(a.status == Status::Ok);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.canonical_text == b.canonical_text);
    CHECK(a.result_sha256 == b.result_sha256);
    CHECK(a.input_sha256 == b.input_sha256);
    CHECK(a.final_state == b.final_state);
    CHECK(std::memcmp(a.final_state.data(), b.final_state.data(),
                      a.final_state.size() * sizeof(double)) == 0);
    std::string err;
    CHECK(verify_receipt(a, &err));
    CHECK(verify_receipt(b, &err));

    {
        RunReceipt t = a;
        t.status = Status::NoDataInvalidPlan;
        t.reason = status_reason(Status::NoDataInvalidPlan);
        CHECK(!verify_receipt(t, &err));
        CHECK(!err.empty());
    }
    {
        RunReceipt t = a;
        t.receipt_sha256[0] = (t.receipt_sha256[0] == '0') ? '1' : '0';
        CHECK(!verify_receipt(t, &err));
    }
    {
        RunReceipt t = a;
        t.canonical_text.push_back(' ');
        CHECK(!verify_receipt(t, &err));
    }
    {
        RunReceipt t = a;
        t.final_state[0] += 0.125;
        CHECK(!verify_receipt(t, &err));
    }
    {
        RunReceipt t = a;
        t.post_commit_mutations = 1u;
        CHECK(!verify_receipt(t, &err));
    }
    {
        RunReceipt t = a;
        t.commit_pass = 0u; // not the final pass
        CHECK(!verify_receipt(t, &err));
    }
    {
        Config other = cfg;
        other.max_layer_evals += 1u;
        CHECK(!verify_receipt(a, req, other, &err));
        CHECK(err == "RED:input-sha-mismatch");
    }
    {
        Request failed_req = make_small_request();
        failed_req.model.layers[1].shard_available = false;
        Config failed_cfg = make_small_config();
        const RunReceipt f1 = run(failed_req, failed_cfg);
        const RunReceipt f2 = run(failed_req, failed_cfg);
        CHECK(f1.status == Status::NoDataMissingWeights);
        CHECK(f1.receipt_sha256 == f2.receipt_sha256);
        CHECK(f1.canonical_text == f2.canonical_text);
        CHECK(verify_receipt(f1, failed_req, failed_cfg, &err));
    }
}

} // namespace

int main() {
    std::printf("SYNTHETIC classical-CPU full-weight multi-hop/loop controller tests "
                "(no quantum/live-model claim)\n");
    test_metadata_and_config();
    test_large_multi_hop_vs_controls();
    test_small_fitting_parity();
    test_modes_halt_and_convergence();
    test_guards();
    test_verifier_and_commit_gates();
    test_receipt_determinism_and_tamper();
    std::printf("\nRESULT: passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
