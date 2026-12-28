// Clean-room C++17 unit test for cyber_llama::hop_compiler (synthetic metadata
// descriptors only; no live weights, no external framework).

#include "cyber_llama/hop_compiler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::hop_compiler;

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
    if (s.size() != 64u) {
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

bool contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

ModelDescriptor make_desc(const std::string & name, ArchFamily family,
                          const std::string & tag, uint32_t n_layer,
                          uint32_t n_embd, uint32_t ctx) {
    ModelDescriptor d;
    d.name = name;
    d.family = family;
    d.family_tag = tag;
    d.n_layer = n_layer;
    d.n_embd = n_embd;
    d.context_budget = ctx;
    d.shared_kv_capable = true;
    d.gated_kv_capable = true;
    return d;
}

CompileRequest make_req(uint32_t hops = 4u) {
    CompileRequest r;
    r.target_hops = hops;
    r.min_hops = 1u;
    r.max_hops = hops;
    r.kv_mode = KvPolicyMode::Auto;
    r.kv_max_ratio = kMaxKvRatio;
    r.base_kv_bytes = 1000u;
    r.gated_kv_bytes_per_hop = 125u;
    r.shared_kv_bytes = 0u;
    r.fallback_to_single_hop = false;
    return r;
}

void test_sha256_vectors() {
    std::printf("[SECTION] sha256_known_vectors\n");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string long_msg(1000u, 'a');
    CHECK(sha256_hex(long_msg) ==
          "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    CHECK(sha256_hex("abc") == sha256_hex(std::string("abc")));
}

void test_representative_families() {
    std::printf("[SECTION] representative_family_plans\n");

    // Dense/llama: 32 layers -> default core 25%..75% = [8,24).
    {
        ModelDescriptor d = make_desc("llama-synthetic", ArchFamily::Llama,
                                      "llama", 32u, 4096u, 4096u);
        const HopPlanReceipt r = compile_hop_plan(d, make_req(4u));
        CHECK(r.status == Status::Ok);
        CHECK(r.reason == "OK");
        CHECK(r.ok());
        CHECK(r.family == ArchFamily::Llama);
        CHECK(r.family_name == "llama");
        CHECK(r.architecture_profile == "llama-dense-contiguous");
        CHECK(!r.generic_fallback);
        CHECK(r.hop_count == 4u);
        CHECK(r.core_begin == 8u);
        CHECK(r.core_end == 24u);
        CHECK(r.core_windows.size() == 1u);
        CHECK(r.core_windows[0].begin == 8u && r.core_windows[0].end == 24u);
        CHECK(r.hops.size() == 4u);
        for (size_t h = 0; h < r.hops.size(); ++h) {
            const HopPlan & hp = r.hops[h];
            CHECK(hp.hop_index == static_cast<uint32_t>(h));
            CHECK(hp.windows.size() == 1u);
            CHECK(hp.layer_evaluations == 16u);
            CHECK(hp.windows[0].first_layer == 8u);
            CHECK(hp.windows[0].last_layer_exclusive == 24u);
            CHECK(hp.windows[0].length() == 16u);
            CHECK(!hp.windows[0].contains_ssm_state);
            CHECK(!hp.windows[0].reads_shadow_state);
            CHECK(hp.windows[0].commits_state == hp.is_final);
            if (h == 0u) {
                CHECK(hp.windows[0].gated_kv);
                CHECK(!hp.windows[0].shared_kv);
                CHECK(hp.early_halt_allowed);
            } else if (h < 3u) {
                CHECK(hp.windows[0].shared_kv);
                CHECK(!hp.windows[0].gated_kv);
                CHECK(hp.early_halt_allowed);
            } else {
                CHECK(hp.windows[0].shared_kv);
                CHECK(hp.is_final && hp.terminal);
                CHECK(!hp.early_halt_allowed);
            }
            CHECK(validate_hop_windows(hp.windows, d.n_layer) == Status::Ok);
        }
        CHECK(r.kv.kind == KvPolicyKind::Shared);
        CHECK(r.kv.shared_kv && !r.kv.gated_kv);
        CHECK(!r.kv.commit_hook_required);
        CHECK(!r.kv.commit_hook_present);
        CHECK(r.kv.final_pass_commit_only);
        CHECK(r.kv.base_kv_bytes == 1000u);
        CHECK(r.kv.shared_kv_bytes == 0u);
        CHECK(r.kv.gated_kv_bytes == 0u);
        CHECK(r.kv.total_kv_bytes == 1000u);
        CHECK(std::fabs(r.kv.ratio - 1.0) < 1e-12);
        CHECK(r.kv.within_budget);
        CHECK(!r.state_commit_gated);
        CHECK(verify_receipt(r));
        CHECK(is_sha256_hex(r.digest));
        CHECK(r.digest == sha256_hex(r.canonical_json));
        CHECK(contains(r.canonical_json,
                       "\"schema\":\"cyber_llama.hop_compiler.v1\""));
        CHECK(contains(r.canonical_json, "\"policy\":\"shared\""));
    }

    // Qwen MoE dense schedule.
    {
        ModelDescriptor d = make_desc("qwen3-moe-synthetic", ArchFamily::Qwen,
                                      "qwen3moe", 24u, 2048u, 8192u);
        d.is_moe = true;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(4u));
        CHECK(r.status == Status::Ok);
        CHECK(r.family == ArchFamily::Qwen);
        CHECK(r.architecture_profile == "qwen-dense-moe");
        CHECK(r.is_moe);
        CHECK(r.core_begin == 6u && r.core_end == 18u);
        CHECK(r.hops.size() == 4u);
        CHECK(r.kv.kind == KvPolicyKind::Shared);
        CHECK(verify_receipt(r));
    }

    // Gemma3 / Gemma4 default windows and profiles.
    {
        ModelDescriptor d3 = make_desc("gemma3-synthetic", ArchFamily::Gemma3,
                                       "gemma3", 16u, 2048u, 4096u);
        const HopPlanReceipt r3 = compile_hop_plan(d3, make_req(4u));
        CHECK(r3.status == Status::Ok);
        CHECK(r3.family == ArchFamily::Gemma3);
        CHECK(r3.architecture_profile == "gemma3-local-global");
        CHECK(r3.core_begin == 4u && r3.core_end == 12u);
        CHECK(verify_receipt(r3));

        ModelDescriptor d4 = make_desc("gemma4-synthetic", ArchFamily::Gemma4,
                                       "gemma4", 20u, 2048u, 4096u);
        const HopPlanReceipt r4 = compile_hop_plan(d4, make_req(3u));
        CHECK(r4.status == Status::Ok);
        CHECK(r4.family == ArchFamily::Gemma4);
        CHECK(r4.architecture_profile == "gemma4-local-global");
        CHECK(r4.core_begin == 5u && r4.core_end == 15u);
        CHECK(r4.hops.size() == 3u);
        CHECK(verify_receipt(r4));
    }

    // Explicit contiguous loopable windows are preserved per hop.
    {
        ModelDescriptor d = make_desc("llama-windows", ArchFamily::Llama,
                                      "llama", 12u, 1024u, 2048u);
        d.loopable_windows = {{0u, 4u}, {4u, 8u}};
        const HopPlanReceipt r = compile_hop_plan(d, make_req(3u));
        CHECK(r.status == Status::Ok);
        CHECK(r.core_begin == 0u && r.core_end == 8u);
        CHECK(r.core_windows.size() == 2u);
        for (const HopPlan & hp : r.hops) {
            CHECK(hp.windows.size() == 2u);
            CHECK(hp.windows[0].first_layer == 0u);
            CHECK(hp.windows[0].last_layer_exclusive == 4u);
            CHECK(hp.windows[1].first_layer == 4u);
            CHECK(hp.windows[1].last_layer_exclusive == 8u);
            CHECK(hp.layer_evaluations == 8u);
            CHECK(validate_hop_windows(hp.windows, d.n_layer) == Status::Ok);
        }
        CHECK(verify_receipt(r));
    }

    // Unsorted but contiguous descriptor windows are canonicalized.
    {
        ModelDescriptor d = make_desc("llama-unsorted", ArchFamily::Llama,
                                      "llama", 12u, 1024u, 2048u);
        d.loopable_windows = {{4u, 8u}, {0u, 4u}};
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::Ok);
        CHECK(r.core_begin == 0u && r.core_end == 8u);
        CHECK(r.core_windows.size() == 2u);
        CHECK(r.core_windows[0].begin == 0u);
        CHECK(verify_receipt(r));
    }

    // Tiny model default core covers all layers.
    {
        ModelDescriptor d = make_desc("tiny-dense", ArchFamily::Dense,
                                      "dense", 2u, 64u, 256u);
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::Ok);
        CHECK(r.core_begin == 0u && r.core_end == 2u);
        CHECK(r.hops[0].layer_evaluations == 2u);
        CHECK(verify_receipt(r));
    }
}

void test_generic_unseen_fallback() {
    std::printf("[SECTION] generic_unseen_fallback\n");
    {
        ModelDescriptor d = make_desc("acme-transformer-x", ArchFamily::Generic,
                                      "acme-x", 20u, 1024u, 2048u);
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::Ok);
        CHECK(r.family == ArchFamily::Generic);
        CHECK(r.generic_fallback);
        CHECK(r.architecture_profile == "generic-fallback");
        CHECK(r.family_tag == "acme-x");
        CHECK(r.core_begin == 5u && r.core_end == 15u);
        CHECK(r.hop_count == 2u);
        CHECK(r.kv.kind == KvPolicyKind::Shared);
        CHECK(verify_receipt(r));
    }
    // Textual family tag resolves when typed family is Generic.
    {
        ModelDescriptor d = make_desc("unnamed", ArchFamily::Generic,
                                      "lfm2", 16u, 512u, 1024u);
        d.is_hybrid = true;
        d.state_commit_hook = StateCommitHook::FinalPassOnly;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::Ok);
        CHECK(r.family == ArchFamily::Lfm2Hybrid);
        CHECK(!r.generic_fallback);
        CHECK(r.architecture_profile == "lfm2-hybrid-stateful");
        CHECK(r.state_commit_gated);
        CHECK(verify_receipt(r));
    }
}

void test_invalid_descriptors_and_context() {
    std::printf("[SECTION] invalid_descriptors_and_context\n");
    {
        ModelDescriptor d = make_desc("bad-zero-layers", ArchFamily::Llama,
                                      "llama", 0u, 1024u, 2048u);
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::InvalidDescriptor);
        CHECK(r.reason == "RED:invalid-descriptor");
        CHECK(reason_is_red(r.status));
        CHECK(!reason_is_nodata(r.status));
        CHECK(r.hops.empty());
        CHECK(verify_receipt(r));
    }
    {
        ModelDescriptor d = make_desc("bad-zero-embd", ArchFamily::Llama,
                                      "llama", 8u, 0u, 2048u);
        CHECK(compile_hop_plan(d, make_req(2u)).status ==
              Status::InvalidDescriptor);
    }
    {
        ModelDescriptor d = make_desc("bad-zero-ctx", ArchFamily::Llama,
                                      "llama", 8u, 1024u, 0u);
        CHECK(compile_hop_plan(d, make_req(2u)).status ==
              Status::InvalidDescriptor);
    }
    {
        ModelDescriptor d = make_desc("too-many-layers", ArchFamily::Llama,
                                      "llama", kMaxLayers + 1u, 1024u, 2048u);
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::UnsupportedDescriptor);
        CHECK(r.reason == "NODATA:unsupported-descriptor");
        CHECK(reason_is_nodata(r.status));
        CHECK(verify_receipt(r));
    }
    {
        ModelDescriptor d = make_desc("too-wide", ArchFamily::Llama,
                                      "llama", 8u, kMaxEmbd + 1u, 2048u);
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::UnsupportedDescriptor);
        CHECK(r.reason == "NODATA:unsupported-descriptor");
    }
    {
        ModelDescriptor d = make_desc("bad-hook-enum", ArchFamily::Llama,
                                      "llama", 8u, 1024u, 2048u);
        d.state_commit_hook = static_cast<StateCommitHook>(99u);
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::UnsupportedDescriptor);
        CHECK(verify_receipt(r));
    }
    {
        ModelDescriptor d = make_desc("no-kv", ArchFamily::Llama,
                                      "llama", 8u, 1024u, 2048u);
        d.shared_kv_capable = false;
        d.gated_kv_capable = false;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::MissingKvCapability);
        CHECK(r.reason == "NODATA:missing-kv-capability");
        CHECK(reason_is_nodata(r.status));
        CHECK(verify_receipt(r));
    }
    {
        ModelDescriptor d = make_desc("ctx-exceeded", ArchFamily::Llama,
                                      "llama", 8u, 1024u, 2048u);
        CompileRequest req = make_req(2u);
        req.required_context_tokens = 4096u;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::ContextBudgetExceeded);
        CHECK(r.reason == "RED:context-budget-exceeded");
        CHECK(reason_is_red(r.status));
        CHECK(verify_receipt(r));
    }
}

void test_window_rejections() {
    std::printf("[SECTION] window_overlap_gap_rejections\n");
    {
        ModelDescriptor d = make_desc("overlap", ArchFamily::Llama,
                                      "llama", 12u, 1024u, 2048u);
        d.loopable_windows = {{0u, 4u}, {2u, 6u}};
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::WindowOverlap);
        CHECK(r.reason == "RED:window-overlap");
        CHECK(reason_is_red(r.status));
        CHECK(r.hops.empty());
        CHECK(verify_receipt(r));
    }
    {
        ModelDescriptor d = make_desc("gap", ArchFamily::Llama,
                                      "llama", 12u, 1024u, 2048u);
        d.loopable_windows = {{0u, 3u}, {4u, 8u}};
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::WindowGap);
        CHECK(r.reason == "RED:window-gap");
        CHECK(verify_receipt(r));
    }
    {
        ModelDescriptor d = make_desc("out-of-range", ArchFamily::Llama,
                                      "llama", 12u, 1024u, 2048u);
        d.loopable_windows = {{0u, 20u}};
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::InvalidWindow);
        CHECK(r.reason == "RED:invalid-window");
    }
    {
        ModelDescriptor d = make_desc("zero-window", ArchFamily::Llama,
                                      "llama", 12u, 1024u, 2048u);
        d.loopable_windows = {{3u, 3u}};
        CHECK(compile_hop_plan(d, make_req(2u)).status ==
              Status::InvalidWindow);
    }
    // Direct validators.
    CHECK(validate_layer_windows({}, 12u) == Status::InvalidWindow);
    CHECK(validate_layer_windows({{0u, 4u}, {4u, 8u}}, 12u) == Status::Ok);
    CHECK(validate_layer_windows({{0u, 4u}, {3u, 8u}}, 12u) ==
          Status::WindowOverlap);
    CHECK(validate_layer_windows({{0u, 4u}, {5u, 8u}}, 12u) ==
          Status::WindowGap);
    CHECK(validate_layer_windows({{0u, 4u}}, 0u) == Status::InvalidWindow);
    CHECK(validate_hop_windows({}, 12u) == Status::InvalidWindow);
    {
        LayerWindow a;
        a.first_layer = 0u;
        a.last_layer_exclusive = 4u;
        a.gated_kv = true;
        LayerWindow b = a;
        b.first_layer = 4u;
        b.last_layer_exclusive = 8u;
        b.shared_kv = true;
        b.gated_kv = false;
        CHECK(validate_hop_windows({a, b}, 12u) == Status::Ok);
        LayerWindow overlap = b;
        overlap.first_layer = 3u;
        CHECK(validate_hop_windows({a, overlap}, 12u) ==
              Status::WindowOverlap);
        LayerWindow gap = b;
        gap.first_layer = 5u;
        CHECK(validate_hop_windows({a, gap}, 12u) == Status::WindowGap);
        LayerWindow both = a;
        both.shared_kv = true;
        both.gated_kv = true;
        CHECK(validate_hop_windows({both}, 12u) == Status::InvalidWindow);
        LayerWindow neither = a;
        neither.shared_kv = false;
        neither.gated_kv = false;
        CHECK(validate_hop_windows({neither}, 12u) == Status::InvalidWindow);
    }
}

void test_invalid_budget_and_policy() {
    std::printf("[SECTION] invalid_budget_and_policy\n");
    ModelDescriptor d = make_desc("dense", ArchFamily::Dense, "dense",
                                  16u, 1024u, 2048u);
    {
        CompileRequest req = make_req(4u);
        req.target_hops = 5u;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::InvalidHopBudget);
        CHECK(r.reason == "RED:invalid-hop-budget");
        CHECK(verify_receipt(r));
    }
    {
        CompileRequest req = make_req(1u);
        req.max_hops = 0u;
        req.min_hops = 1u;
        req.target_hops = 1u;
        CHECK(compile_hop_plan(d, req).status == Status::InvalidHopBudget);
    }
    {
        CompileRequest req = make_req(2u);
        req.min_hops = 3u;
        req.max_hops = 2u;
        req.target_hops = 2u;
        CHECK(compile_hop_plan(d, req).status == Status::InvalidHopBudget);
    }
    {
        CompileRequest req = make_req(1u);
        req.max_hops = kMaxHops + 1u;
        req.target_hops = 1u;
        CHECK(compile_hop_plan(d, req).status == Status::InvalidHopBudget);
    }
    {
        CompileRequest req = make_req(2u);
        req.kv_max_ratio = 1.30;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::InvalidPolicy);
        CHECK(r.reason == "RED:invalid-kv-policy");
        CHECK(verify_receipt(r));
    }
    {
        CompileRequest req = make_req(2u);
        req.kv_max_ratio = 0.9;
        CHECK(compile_hop_plan(d, req).status == Status::InvalidPolicy);
    }
    {
        CompileRequest req = make_req(2u);
        req.kv_max_ratio = std::numeric_limits<double>::quiet_NaN();
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::InvalidPolicy);
        CHECK(verify_receipt(r));
        // Non-finite echo is serialized as JSON null, keeping JSON valid.
        CHECK(contains(r.canonical_json, "\"kv_max_ratio\":null"));
    }
    {
        CompileRequest req = make_req(2u);
        req.kv_mode = static_cast<KvPolicyMode>(99u);
        CHECK(compile_hop_plan(d, req).status == Status::InvalidPolicy);
    }
    {
        CompileRequest req = make_req(2u);
        req.halt.residual_threshold = -1.0;
        CHECK(compile_hop_plan(d, req).status == Status::InvalidPolicy);
    }
    {
        CompileRequest req = make_req(2u);
        req.halt.verifier_threshold =
            std::numeric_limits<double>::infinity();
        CHECK(compile_hop_plan(d, req).status == Status::InvalidPolicy);
    }
}

void test_hybrid_ssm_state_gating() {
    std::printf("[SECTION] hybrid_ssm_state_gating\n");
    {
        ModelDescriptor d = make_desc("lfm2-synthetic", ArchFamily::Lfm2Hybrid,
                                      "lfm2", 32u, 2048u, 4096u);
        d.is_hybrid = true;
        d.state_commit_hook = StateCommitHook::FinalPassOnly;
        d.gated_kv_capable = false; // shared-only hybrid
        const HopPlanReceipt r = compile_hop_plan(d, make_req(4u));
        CHECK(r.status == Status::Ok);
        CHECK(r.family == ArchFamily::Lfm2Hybrid);
        CHECK(r.architecture_profile == "lfm2-hybrid-stateful");
        CHECK(r.state_commit_gated);
        CHECK(r.kv.kind == KvPolicyKind::Shared);
        CHECK(r.kv.commit_hook_required);
        CHECK(r.kv.commit_hook_present);
        CHECK(r.kv.final_pass_commit_only);
        CHECK(r.hops.size() == 4u);
        for (size_t h = 0; h < r.hops.size(); ++h) {
            const HopPlan & hp = r.hops[h];
            const bool final_hop = (h + 1u == r.hops.size());
            CHECK(hp.is_final == final_hop);
            CHECK(hp.reads_shadow_state == !final_hop);
            CHECK(hp.commits_state == final_hop);
            for (const LayerWindow & lw : hp.windows) {
                CHECK(lw.contains_ssm_state);
                CHECK(lw.reads_shadow_state == !final_hop);
                CHECK(lw.commits_state == final_hop);
            }
        }
        CHECK(verify_receipt(r));
    }
    // Missing hook: multi-hop fails closed.
    {
        ModelDescriptor d = make_desc("lfm2-no-hook", ArchFamily::Lfm2Hybrid,
                                      "lfm2", 16u, 1024u, 2048u);
        d.is_hybrid = true;
        d.state_commit_hook = StateCommitHook::Unspecified;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(3u));
        CHECK(r.status == Status::HybridStateMismatch);
        CHECK(r.reason == "RED:hybrid-state-mismatch");
        CHECK(reason_is_red(r.status));
        CHECK(r.hops.empty());
        CHECK(verify_receipt(r));
    }
    // Per-pass commit is incompatible with multi-hop.
    {
        ModelDescriptor d = make_desc("lfm2-per-pass", ArchFamily::Lfm2Hybrid,
                                      "lfm2", 16u, 1024u, 2048u);
        d.is_hybrid = true;
        d.state_commit_hook = StateCommitHook::PerPass;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(3u));
        CHECK(r.status == Status::HybridStateMismatch);
        CHECK(verify_receipt(r));
    }
    // Same mismatch with fallback allowed -> single hop, one final commit.
    {
        ModelDescriptor d = make_desc("lfm2-fallback", ArchFamily::Lfm2Hybrid,
                                      "lfm2", 16u, 1024u, 2048u);
        d.is_hybrid = true;
        d.state_commit_hook = StateCommitHook::PerPass;
        CompileRequest req = make_req(4u);
        req.fallback_to_single_hop = true;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.single_hop_fallback_used);
        CHECK(r.fallback_reason == "RED:hybrid-state-mismatch");
        CHECK(r.hop_count == 1u);
        CHECK(r.hops.size() == 1u);
        CHECK(r.hops[0].is_final);
        CHECK(r.hops[0].commits_state);
        CHECK(!r.hops[0].reads_shadow_state);
        CHECK(r.hops[0].windows[0].contains_ssm_state);
        CHECK(r.hops[0].windows[0].commits_state);
        CHECK(r.kv.kind == KvPolicyKind::Base);
        CHECK(!r.kv.commit_hook_required);
        CHECK(!r.kv.commit_hook_present);
        CHECK(!r.state_commit_gated);
        CHECK(r.halt.max_hops == 1u);
        CHECK(verify_receipt(r));
    }
    // Hybrid family without either state flag is structurally mismatched and
    // cannot be rescued by single-hop fallback.
    {
        ModelDescriptor d = make_desc("lfm2-flag-mismatch",
                                      ArchFamily::Lfm2Hybrid, "lfm2",
                                      16u, 1024u, 2048u);
        CompileRequest req = make_req(2u);
        req.fallback_to_single_hop = true;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::HybridStateMismatch);
        CHECK(r.reason == "RED:hybrid-state-mismatch");
        CHECK(!r.single_hop_fallback_used);
        CHECK(verify_receipt(r));
    }
    // Nemotron hybrid with SSM, gated-only capability, 2 hops within ratio.
    {
        ModelDescriptor d = make_desc("nemotron-h-synthetic",
                                      ArchFamily::NemotronHybrid,
                                      "nemotron-h", 24u, 2048u, 4096u);
        d.is_hybrid = true;
        d.is_ssm = true;
        d.state_commit_hook = StateCommitHook::FinalPassOnly;
        d.shared_kv_capable = false;
        d.gated_kv_capable = true;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::Ok);
        CHECK(r.family == ArchFamily::NemotronHybrid);
        CHECK(r.is_hybrid && r.is_ssm);
        CHECK(r.architecture_profile == "nemotron-hybrid-stateful");
        CHECK(r.kv.kind == KvPolicyKind::Gated);
        CHECK(r.kv.gated_kv_bytes == 125u);
        CHECK(r.kv.total_kv_bytes == 1125u);
        CHECK(std::fabs(r.kv.ratio - 1.125) < 1e-12);
        CHECK(r.kv.commit_hook_required && r.kv.commit_hook_present);
        CHECK(r.hops[0].reads_shadow_state && !r.hops[0].commits_state);
        CHECK(!r.hops[1].reads_shadow_state && r.hops[1].commits_state);
        CHECK(verify_receipt(r));
    }
    // Pure SSM descriptor also requires final-pass gating.
    {
        ModelDescriptor d = make_desc("mamba-synthetic", ArchFamily::SsmHybrid,
                                      "mamba", 12u, 1024u, 2048u);
        d.is_ssm = true;
        d.state_commit_hook = StateCommitHook::FinalPassOnly;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::Ok);
        CHECK(r.family == ArchFamily::SsmHybrid);
        CHECK(r.state_commit_gated);
        CHECK(r.hops[0].windows[0].contains_ssm_state);
        CHECK(verify_receipt(r));
    }
    // Dense model without a state hook is valid multi-hop; no state gating.
    {
        ModelDescriptor d = make_desc("dense-no-hook", ArchFamily::Dense,
                                      "dense", 16u, 1024u, 2048u);
        d.state_commit_hook = StateCommitHook::Absent;
        const HopPlanReceipt r = compile_hop_plan(d, make_req(2u));
        CHECK(r.status == Status::Ok);
        CHECK(!r.state_commit_gated);
        CHECK(!r.kv.commit_hook_required);
        CHECK(!r.kv.commit_hook_present);
        CHECK(!r.hops[0].reads_shadow_state);
        CHECK(!r.hops[0].windows[0].contains_ssm_state);
        CHECK(r.hops[1].commits_state);
        CHECK(verify_receipt(r));
    }
}

void test_kv_ratio_enforcement() {
    std::printf("[SECTION] shared_vs_gated_kv_ratio\n");
    ModelDescriptor d = make_desc("kv-dense", ArchFamily::Dense, "dense",
                                  16u, 1024u, 2048u);

    // Shared KV keeps ratio 1.0 at any hop count.
    {
        CompileRequest req = make_req(4u);
        req.kv_mode = KvPolicyMode::RequireShared;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.kv.kind == KvPolicyKind::Shared);
        CHECK(r.kv.shared_kv && !r.kv.gated_kv);
        CHECK(r.kv.shared_kv_bytes == 0u);
        CHECK(r.kv.gated_kv_bytes == 0u);
        CHECK(r.kv.total_kv_bytes == 1000u);
        CHECK(std::fabs(r.kv.ratio - 1.0) < 1e-12);
        CHECK(r.kv.within_budget);
        CHECK(verify_receipt(r));
    }
    // Gated KV at the exact 1.25 boundary (3 hops = 1000 + 2*125 = 1250).
    {
        CompileRequest req = make_req(3u);
        req.kv_mode = KvPolicyMode::RequireGated;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.kv.kind == KvPolicyKind::Gated);
        CHECK(r.kv.gated_kv && !r.kv.shared_kv);
        CHECK(r.kv.gated_kv_bytes == 250u);
        CHECK(r.kv.total_kv_bytes == 1250u);
        CHECK(std::fabs(r.kv.ratio - 1.25) < 1e-12);
        CHECK(r.kv.within_budget);
        for (const HopPlan & hp : r.hops) {
            CHECK(hp.windows[0].gated_kv);
            CHECK(!hp.windows[0].shared_kv);
        }
        CHECK(verify_receipt(r));
    }
    // 4 gated hops -> 1375/1000 = 1.375 > 1.25: rejected.
    {
        CompileRequest req = make_req(4u);
        req.kv_mode = KvPolicyMode::RequireGated;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::KvBudgetExceeded);
        CHECK(r.reason == "RED:kv-budget-exceeded");
        CHECK(reason_is_red(r.status));
        CHECK(r.hops.empty());
        CHECK(verify_receipt(r));
    }
    // Same failure with fallback -> single-hop Base plan, ratio 1.0.
    {
        CompileRequest req = make_req(4u);
        req.kv_mode = KvPolicyMode::RequireGated;
        req.fallback_to_single_hop = true;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.single_hop_fallback_used);
        CHECK(r.fallback_reason == "RED:kv-budget-exceeded");
        CHECK(r.hop_count == 1u);
        CHECK(r.kv.kind == KvPolicyKind::Base);
        CHECK(r.kv.total_kv_bytes == 1000u);
        CHECK(std::fabs(r.kv.ratio - 1.0) < 1e-12);
        CHECK(r.hops[0].is_final && r.hops[0].commits_state);
        CHECK(r.hops[0].windows[0].gated_kv);
        CHECK(verify_receipt(r));
    }
    // min_hops > 1 prevents single-hop fallback.
    {
        CompileRequest req = make_req(4u);
        req.kv_mode = KvPolicyMode::RequireGated;
        req.min_hops = 2u;
        req.fallback_to_single_hop = true;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::KvBudgetExceeded);
        CHECK(!r.single_hop_fallback_used);
        CHECK(verify_receipt(r));
    }
    // PreferGated falls back to shared when gated is over budget.
    {
        CompileRequest req = make_req(4u);
        req.kv_mode = KvPolicyMode::PreferGated;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.kv.kind == KvPolicyKind::Shared);
        CHECK(std::fabs(r.kv.ratio - 1.0) < 1e-12);
    }
    // Shared-pool overhead counts toward ratio (1250 boundary, 1251 fails).
    {
        CompileRequest req = make_req(4u);
        req.kv_mode = KvPolicyMode::RequireShared;
        req.shared_kv_bytes = 250u;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.kv.shared_kv_bytes == 250u);
        CHECK(r.kv.total_kv_bytes == 1250u);
        CHECK(std::fabs(r.kv.ratio - 1.25) < 1e-12);
        req.shared_kv_bytes = 251u;
        const HopPlanReceipt r2 = compile_hop_plan(d, req);
        CHECK(r2.status == Status::KvBudgetExceeded);
        CHECK(verify_receipt(r2));
    }
    // Gated-only capability: auto at 2 hops succeeds, 4 hops over budget.
    {
        ModelDescriptor g = d;
        g.shared_kv_capable = false;
        g.gated_kv_capable = true;
        CompileRequest req = make_req(2u);
        const HopPlanReceipt r = compile_hop_plan(g, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.kv.kind == KvPolicyKind::Gated);
        CHECK(std::fabs(r.kv.ratio - 1.125) < 1e-12);

        CompileRequest req4 = make_req(4u);
        const HopPlanReceipt r4 = compile_hop_plan(g, req4);
        CHECK(r4.status == Status::KvBudgetExceeded);
        req4.fallback_to_single_hop = true;
        const HopPlanReceipt rf = compile_hop_plan(g, req4);
        CHECK(rf.status == Status::Ok);
        CHECK(rf.single_hop_fallback_used);
        CHECK(rf.kv.kind == KvPolicyKind::Base);
        CHECK(verify_receipt(rf));
    }
    // Missing required KV capability.
    {
        ModelDescriptor shared_only = d;
        shared_only.gated_kv_capable = false;
        CompileRequest req = make_req(2u);
        req.kv_mode = KvPolicyMode::RequireGated;
        const HopPlanReceipt r = compile_hop_plan(shared_only, req);
        CHECK(r.status == Status::MissingKvCapability);
        CHECK(r.reason == "NODATA:missing-kv-capability");
        CHECK(reason_is_nodata(r.status));
        CHECK(verify_receipt(r));

        ModelDescriptor gated_only = d;
        gated_only.shared_kv_capable = false;
        CompileRequest req2 = make_req(2u);
        req2.kv_mode = KvPolicyMode::RequireShared;
        const HopPlanReceipt r2 = compile_hop_plan(gated_only, req2);
        CHECK(r2.status == Status::MissingKvCapability);
        CHECK(verify_receipt(r2));
    }
    // Default per-hop gated model = base/8 (1000/8 = 125).
    {
        CompileRequest req = make_req(3u);
        req.gated_kv_bytes_per_hop = 0u;
        req.kv_mode = KvPolicyMode::RequireGated;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.kv.gated_kv_bytes == 250u);
        CHECK(r.kv.total_kv_bytes == 1250u);
        CHECK(std::fabs(r.kv.ratio - 1.25) < 1e-12);
    }
    // Descriptor-derived synthetic base bytes when request leaves base at 0.
    {
        CompileRequest req = make_req(2u);
        req.base_kv_bytes = 0u;
        req.gated_kv_bytes_per_hop = 0u;
        req.kv_mode = KvPolicyMode::RequireShared;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.kv.base_kv_bytes ==
              static_cast<uint64_t>(16u) * 1024u * 2048u);
        CHECK(std::fabs(r.kv.ratio - 1.0) < 1e-12);
        CHECK(verify_receipt(r));
    }
}

void test_halt_hints() {
    std::printf("[SECTION] halt_hints_and_budget\n");
    ModelDescriptor d = make_desc("halt-dense", ArchFamily::Dense, "dense",
                                  16u, 1024u, 2048u);
    {
        CompileRequest req = make_req(4u);
        req.min_hops = 2u;
        req.halt.residual_threshold = 0.002;
        req.halt.entropy_threshold = 0.4;
        req.halt.margin_threshold = 0.6;
        req.halt.verifier_threshold = 0.7;
        req.halt.require_external_verifier = true;
        req.halt.allow_early_halt = true;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(r.halt.min_hops == 2u);
        CHECK(r.halt.max_hops == 4u);
        CHECK(r.halt.hop_budget == 4u);
        CHECK(r.halt.allow_early_halt);
        CHECK(r.halt.first_early_halt_after_hop == 2u);
        CHECK(r.halt.require_external_verifier);
        CHECK(r.halt.default_halt_reason == "max-hops");
        CHECK(r.halt.early_halt_reason == "confidence");
        CHECK(r.halt.verifier_absent_reason == "NODATA:verifier-absent");
        CHECK(std::fabs(r.halt.residual_threshold - 0.002) < 1e-12);
        CHECK(std::fabs(r.halt.entropy_threshold - 0.4) < 1e-12);
        CHECK(std::fabs(r.halt.margin_threshold - 0.6) < 1e-12);
        CHECK(std::fabs(r.halt.verifier_threshold - 0.7) < 1e-12);
        CHECK(!r.hops[0].early_halt_allowed);
        CHECK(r.hops[1].early_halt_allowed);
        CHECK(r.hops[2].early_halt_allowed);
        CHECK(!r.hops[3].early_halt_allowed);
        CHECK(r.hops[3].terminal);
        CHECK(verify_receipt(r));
    }
    {
        CompileRequest req = make_req(4u);
        req.min_hops = 2u;
        req.halt.allow_early_halt = false;
        req.halt.require_external_verifier = false;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(!r.halt.allow_early_halt);
        CHECK(r.halt.first_early_halt_after_hop == 0u);
        CHECK(!r.halt.require_external_verifier);
        for (const HopPlan & hp : r.hops) {
            CHECK(!hp.early_halt_allowed);
        }
        CHECK(verify_receipt(r));
    }
    {
        CompileRequest req = make_req(4u);
        req.min_hops = 4u;
        const HopPlanReceipt r = compile_hop_plan(d, req);
        CHECK(r.status == Status::Ok);
        CHECK(!r.halt.allow_early_halt);
        CHECK(r.halt.first_early_halt_after_hop == 0u);
        CHECK(r.halt.min_hops == 4u);
        CHECK(verify_receipt(r));
    }
}

void test_determinism_and_tamper() {
    std::printf("[SECTION] determinism_and_tamper\n");
    ModelDescriptor d = make_desc("determinism", ArchFamily::Gemma4, "gemma4",
                                  20u, 2048u, 4096u);
    d.is_moe = false;
    CompileRequest req = make_req(3u);
    req.min_hops = 1u;
    req.halt.residual_threshold = 0.0015;

    const HopPlanReceipt a = compile_hop_plan(d, req);
    const HopPlanReceipt b = compile_hop_plan(d, req);
    CHECK(a.status == Status::Ok);
    CHECK(a.canonical_json == b.canonical_json);
    CHECK(a.digest == b.digest);
    CHECK(a.digest == sha256_hex(a.canonical_json));
    CHECK(canonical_json_for(a) == a.canonical_json);
    CHECK(verify_receipt(a));
    CHECK(a.hops.size() == b.hops.size());
    for (size_t i = 0; i < a.hops.size(); ++i) {
        CHECK(a.hops[i].windows.size() == b.hops[i].windows.size());
        CHECK(a.hops[i].commits_state == b.hops[i].commits_state);
    }

    ModelDescriptor d2 = d;
    d2.n_layer = 24u;
    const HopPlanReceipt c = compile_hop_plan(d2, req);
    CHECK(c.status == Status::Ok);
    CHECK(c.digest != a.digest);
    CHECK(c.canonical_json != a.canonical_json);

    CompileRequest req2 = req;
    req2.base_kv_bytes = 2000u;
    const HopPlanReceipt e = compile_hop_plan(d, req2);
    CHECK(e.status == Status::Ok);
    CHECK(e.digest != a.digest);
    CHECK(e.kv.base_kv_bytes == 2000u);

    CompileRequest req3 = req;
    req3.halt.residual_threshold = 0.0025;
    const HopPlanReceipt f = compile_hop_plan(d, req3);
    CHECK(f.status == Status::Ok);
    CHECK(f.digest != a.digest);

    // Error receipts are deterministic and verifiable too.
    ModelDescriptor bad = make_desc("bad", ArchFamily::Llama, "llama",
                                    12u, 1024u, 2048u);
    bad.loopable_windows = {{0u, 4u}, {2u, 8u}};
    const HopPlanReceipt ea = compile_hop_plan(bad, req);
    const HopPlanReceipt eb = compile_hop_plan(bad, req);
    CHECK(ea.status == Status::WindowOverlap);
    CHECK(ea.canonical_json == eb.canonical_json);
    CHECK(ea.digest == eb.digest);
    CHECK(verify_receipt(ea));

    // Tamper checks: field mutation, JSON mutation, digest mutation.
    {
        HopPlanReceipt t = a;
        t.digest = std::string(64u, '0');
        CHECK(!verify_receipt(t));
    }
    {
        HopPlanReceipt t = a;
        t.canonical_json.push_back(' ');
        CHECK(!verify_receipt(t));
    }
    {
        HopPlanReceipt t = a;
        t.hops[0].windows[0].last_layer_exclusive += 1u;
        CHECK(!verify_receipt(t));
    }
    {
        HopPlanReceipt t = a;
        t.kv.ratio = 1.2;
        CHECK(!verify_receipt(t));
    }
    {
        HopPlanReceipt t = a;
        t.reason = "OK:tampered";
        CHECK(!verify_receipt(t));
    }
    {
        HopPlanReceipt t = a;
        t.hops[0].windows[0].shared_kv = !t.hops[0].windows[0].shared_kv;
        CHECK(!verify_receipt(t));
    }
    {
        HopPlanReceipt t = a;
        t.canonical_json[0] = '[';
        CHECK(!verify_receipt(t));
    }
}

} // namespace

int main() {
    test_sha256_vectors();
    test_representative_families();
    test_generic_unseen_fallback();
    test_invalid_descriptors_and_context();
    test_window_rejections();
    test_invalid_budget_and_policy();
    test_hybrid_ssm_state_gating();
    test_kv_ratio_enforcement();
    test_halt_hints();
    test_determinism_and_tamper();

    std::printf("hop_compiler tests: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
