// Clean-room C++17 unit test for cyber_llama::fleet::fleet_conformance.
//
// Metadata-only: no model file is opened, no weights are loaded, no network or
// GPU is touched, and no throughput/quality number is claimed. All expected
// values are the documented R63 local-GGUF inventory values composed through
// model_catalog / dynamic_arch / hop_compiler / resource_planner /
// rope_context / model_provenance / model_registry_runtime.
//
// Compile (from the cyber-llama root):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_fleet_conformance.cpp
//       src/cyber/fleet_conformance.cpp src/cyber/model_catalog.cpp
//       src/cyber/dynamic_arch.cpp src/cyber/hop_compiler.cpp
//       src/cyber/resource_planner.cpp src/cyber/rope_context.cpp
//       src/cyber/gguf_probe.cpp src/cyber/model_registry_runtime.cpp
//       src/cyber/model_provenance.cpp
//       -o /tmp/opencode/r262/test_fleet_conformance

#include "cyber_llama/fleet_conformance.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama;
using fleet::ConformanceStatus;
using fleet::FleetReport;
using fleet::ModelConformance;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * expr, const char * file, int line,
           const std::string & msg = "") {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                     msg.empty() ? "" : " -- ", msg.c_str());
    }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) check((expr), #expr, __FILE__, __LINE__, (msg))
#define CHECK_EQ_U32(actual, expected)                                        \
    check((actual) == (expected), #actual " == " #expected, __FILE__, __LINE__, \
          std::to_string(static_cast<unsigned long long>(actual)) + " != " +   \
          std::to_string(static_cast<unsigned long long>(expected)))
#define CHECK_EQ_U64(actual, expected)                                        \
    check((actual) == (expected), #actual " == " #expected, __FILE__, __LINE__, \
          std::to_string(static_cast<unsigned long long>(actual)) + " != " +   \
          std::to_string(static_cast<unsigned long long>(expected)))

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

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

const ModelConformance * find_model(const FleetReport & r, const char * arch) {
    for (const ModelConformance & m : r.models) {
        if (m.arch == arch) {
            return &m;
        }
    }
    return nullptr;
}

fleet::ConformanceRequest memory_request(uint64_t free_bytes) {
    fleet::ConformanceRequest req;
    req.memory.known = true;
    req.memory.vram_free_bytes = free_bytes;
    req.memory.vram_total_bytes = free_bytes;
    return req;
}

// Documented R63 inventory expectations composed through the modules.
struct ExpectedModel {
    const char * arch;
    uint32_t n_layer;
    uint32_t d_model;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_ctx;
    uint32_t n_vocab;
    uint32_t n_kv_layers;
    uint32_t n_attention_layers;
    uint32_t n_recurrent_layers;
    uint32_t swa_window;
    uint32_t shared_kv_layers;
    uint32_t full_attention_interval;
    uint32_t head_dim_k;
    bool layer_kv_reuse;
    bool is_ssm;
    bool is_hybrid;
    bool has_recurrent_state;
    const char * recurrent_kind;
    const char * kv_sharing;
    uint32_t core_begin;
    uint32_t core_end;
    const char * rope_status;      // typed reason
    uint32_t context_native;
    uint64_t kv_bytes_per_token;   // uniform metadata proxy
    uint64_t planner_base_bytes;   // resource_planner proxy (must agree)
    const char * arch_probe_status;
    const char * arch_family;
    const char * descriptor_sha256;
    bool calibration_readonly;
};

const ExpectedModel kExpected[] = {
    // gemma3 / rnj-1: dense 32-layer full attention, YaRN 4x, 128 KiB/token.
    {"gemma3", 32, 4096, 32, 8, 32768, 128256, 32, 32, 0, 0, 0, 0, 128,
     false, false, false, false, "none", "shared", 8, 24,
     "OK", 32768, 131072, 131072,
     "OK", "gemma",
     "167dc3674a677e5ac7a6a9f2d9376c0077b56de20e3e40559311de90c7f879e7",
     true},
    // gemma4 E4B: SWA 512, 18 shared/reused KV layers, per-layer SWA RoPE is
    // not modelled by rope_context -> typed NODATA. 96 KiB/token is the
    // uniform proxy, NOT the true mixed SWA/full allocation.
    {"gemma4", 42, 2560, 8, 2, 131072, 262144, 24, 42, 0, 512, 18, 0, 512,
     true, false, false, false, "none", "shared", 10, 31,
     "NODATA:unsupported-scaling", 131072, 98304, 98304,
     "OK", "gemma",
     "cc99b21823b7de62632c44081264a5ee3d0dfb78d6bcef9a545462cf982fa3f8",
     false},
    // lfm2: 6 attention + 10 ShortConv recurrent layers, 12 KiB/token.
    {"lfm2", 16, 2048, 32, 8, 128000, 65536, 6, 6, 10, 0, 0, 0, 64,
     false, false, true, true, "shortconv", "shared", 4, 12,
     "OK", 128000, 12288, 12288,
     "OK", "lfm2",
     "0b4b1e1f9ed879cdc1d1acae692aff1f5c2f8c3568d1f611127c81bdd13c5bec",
     true},
    // nemotron_h: 4 attention + 21 Mamba2 layers, 16 KiB/token. RoPE metadata
    // is unobserved (freq base absent, rope type none) -> NODATA. dynamic_arch
    // rejects the geometry because 3136 % 40 != 0 (its head_dim assumption).
    {"nemotron_h", 42, 3136, 40, 8, 1048576, 131072, 4, 4, 21, 0, 0, 0, 128,
     false, true, true, true, "mamba2", "shared", 10, 31,
     "NODATA:missing-field", 1048576, 16384, 16384,
     "NODATA:invalid-descriptor", "",
     "d60895bd18a7c870274bffff4b562b509e0185b127890105c3774d78dcb419fb",
     false},
    // qwen35: 8 full-attention + 24 GatedDeltaNet layers, M-RoPE sections are
    // not modelled by rope_context -> typed NODATA. 32 KiB/token.
    {"qwen35", 32, 4096, 16, 4, 262144, 248320, 8, 8, 24, 0, 0, 4, 256,
     false, true, true, true, "gated-delta-net", "shared", 8, 24,
     "NODATA:unsupported-scaling", 262144, 32768, 32768,
     "OK", "qwen3",
     "6687b00f4d54091d0db42510299846a2deadfaa9c168d5e000906e84edca57e8",
     false},
};

constexpr size_t kExpectedCount = sizeof(kExpected) / sizeof(kExpected[0]);

// ---------------------------------------------------------------------------

void test_builtin_inventory_digest() {
    // Documented in R63 section 5; pins the five observed descriptors.
    CHECK(catalog::builtin_catalog().sha256_digest() ==
          "da04b4bcec503a8933d867846664a732b3293608664ca9eb54d293d29d9a80e7");
    CHECK(catalog::builtin_catalog().canonical_archs().size() == 5u);
}

void test_default_fleet() {
    const fleet::ConformanceRequest req;
    const FleetReport r = fleet::evaluate_fleet(req);

    CHECK(r.schema == "cyber-llama.fleet-conformance.v1");
    CHECK(r.evidence == "synthetic/metadata-only");
    CHECK_EQ_U32(r.models.size(), 5u);
    CHECK_EQ_U32(r.ok_count, 5u);
    CHECK_EQ_U32(r.nodata_count, 0u);
    CHECK_EQ_U32(r.red_count, 0u);
    CHECK(fleet::verify_fleet_report(r));
    CHECK(is_sha256_hex(r.sha256));
    CHECK(!r.canonical_json.empty());
    CHECK(starts_with(r.canonical_json, "{\"schema\":\"cyber-llama.fleet-conformance.v1\""));

    // Lexicographic canonical order is part of the digest contract.
    const char * order[] = {"gemma3", "gemma4", "lfm2", "nemotron_h", "qwen35"};
    for (size_t i = 0; i < r.models.size(); ++i) {
        CHECK_MSG(r.models[i].arch == order[i], r.models[i].arch);
    }

    std::set<std::string> hop_digests;
    for (const ExpectedModel & e : kExpected) {
        const ModelConformance * mp = find_model(r, e.arch);
        CHECK_MSG(mp != nullptr, e.arch);
        if (mp == nullptr) {
            continue;
        }
        const ModelConformance & m = *mp;
        CHECK_MSG(m.status == ConformanceStatus::Ok, e.arch);
        CHECK_MSG(m.reason == "OK", e.arch);
        CHECK_MSG(m.source_kind == "builtin-descriptor", e.arch);
        CHECK_MSG(!m.generic_fallback, e.arch);
        CHECK_MSG(m.descriptor_status == "OK", e.arch);
        CHECK_MSG(m.descriptor_sha256 == e.descriptor_sha256, e.arch);

        CHECK_EQ_U32(m.n_layer, e.n_layer);
        CHECK_EQ_U32(m.d_model, e.d_model);
        CHECK_EQ_U32(m.n_head, e.n_head);
        CHECK_EQ_U32(m.n_head_kv, e.n_head_kv);
        CHECK_EQ_U32(m.n_ctx, e.n_ctx);
        CHECK_EQ_U32(m.n_vocab, e.n_vocab);
        CHECK_EQ_U32(m.n_kv_layers, e.n_kv_layers);
        CHECK_EQ_U32(m.n_attention_layers, e.n_attention_layers);
        CHECK_EQ_U32(m.n_recurrent_layers, e.n_recurrent_layers);
        CHECK_EQ_U32(m.swa_window, e.swa_window);
        CHECK_EQ_U32(m.shared_kv_layers, e.shared_kv_layers);
        CHECK_EQ_U32(m.full_attention_interval, e.full_attention_interval);
        CHECK_EQ_U32(m.head_dim_k, e.head_dim_k);
        CHECK_EQ_U32(m.n_expert, 0u);
        CHECK_EQ_U32(m.n_expert_used, 0u);
        CHECK_MSG(m.layer_kv_reuse == e.layer_kv_reuse, e.arch);
        CHECK_MSG(!m.is_moe, e.arch);
        CHECK_MSG(m.is_ssm == e.is_ssm, e.arch);
        CHECK_MSG(m.is_hybrid == e.is_hybrid, e.arch);
        CHECK_MSG(m.has_recurrent_state == e.has_recurrent_state, e.arch);
        CHECK_MSG(m.recurrent_kind == e.recurrent_kind, e.arch);
        CHECK_MSG(m.kv_sharing == e.kv_sharing, e.arch);

        // Loop eligibility: default 25%-75% core window, max 8 loops.
        CHECK_MSG(m.loop_eligible, e.arch);
        CHECK_MSG(m.loop_reason == "OK", e.arch);
        CHECK_EQ_U32(m.loop_core_begin, e.core_begin);
        CHECK_EQ_U32(m.loop_core_end, e.core_end);
        CHECK_EQ_U32(m.max_loops, 8u);

        // Hop eligibility and the compiled 4-hop shared-KV receipt.
        CHECK_MSG(m.hop_eligible, e.arch);
        CHECK_MSG(m.hop_reason == "OK", e.arch);
        CHECK_EQ_U32(m.hop_min_window, 1u);
        CHECK_EQ_U32(m.hop_max_window, e.n_layer);
        CHECK_MSG(m.hop_shared_kv_allowed, e.arch);
        CHECK_MSG(m.hop_gated_kv_allowed, e.arch);
        CHECK_MSG(m.hop_max_kv_ratio == 1.25, e.arch);
        CHECK_MSG(m.hop_plan_status == "OK", e.arch);
        CHECK_MSG(m.hop_plan_reason == "OK", e.arch);
        CHECK_EQ_U32(m.hop_plan_hops, 4u);
        CHECK_MSG(m.hop_plan_kv_ratio == 1.0, e.arch);
        CHECK_MSG(is_sha256_hex(m.hop_plan_digest), e.arch);
        hop_digests.insert(m.hop_plan_digest);

        // RoPE / context budget: unsupported descriptors are typed NODATA.
        CHECK_MSG(m.rope_status == e.rope_status,
                  std::string(e.arch) + ": " + m.rope_status);
        CHECK_EQ_U32(m.context_native, e.context_native);
        if (e.rope_status == std::string("OK")) {
            CHECK_MSG(m.rope_reason == "OK", e.arch);
            CHECK_MSG(m.context_status == "OK", e.arch);
            CHECK_MSG(m.context_reason == "OK", e.arch);
            CHECK_EQ_U32(m.context_requested, 4096u);
            CHECK_EQ_U32(m.context_admissible, 4096u);
            CHECK_EQ_U64(m.context_kv_bytes_per_token, e.kv_bytes_per_token);
            CHECK_EQ_U64(m.context_kv_bytes_used,
                         e.kv_bytes_per_token * 4096u);
        } else {
            CHECK_MSG(m.context_status == e.rope_status, e.arch);
            CHECK_MSG(starts_with(m.context_status, "NODATA:"), e.arch);
            CHECK_EQ_U32(m.context_admissible, 0u);
        }

        // Resource estimate: deterministic metadata proxy, shared loop KV.
        CHECK_MSG(m.resource_status == "OK", e.arch);
        CHECK_MSG(m.resource_reason == "OK", e.arch);
        CHECK_EQ_U64(m.kv_base_bytes_per_token, e.planner_base_bytes);
        CHECK_EQ_U64(m.kv_looped_bytes_per_token, e.planner_base_bytes);
        CHECK_MSG(m.kv_loop_ratio == 1.0, e.arch);
        CHECK_MSG(m.kv_loop_guard_ok, e.arch);
        CHECK_MSG(m.parallel_cap_status == "NODATA:memory-unknown", e.arch);
        CHECK_EQ_U32(m.parallel_cap, 0u);

        // dynamic_arch cross-check.
        CHECK_MSG(m.arch_probe_status == e.arch_probe_status, e.arch);
        CHECK_MSG(m.arch_family == e.arch_family, e.arch);

        // Registry seam: memory is deliberately unknown by default.
        if (std::string(e.arch) == "nemotron_h") {
            CHECK_MSG(m.registry_status == "arch-rejected", e.arch);
            CHECK_MSG(m.registry_reason == "NODATA:d-model-not-divisible-by-heads",
                      e.arch);
            CHECK_MSG(!m.registry_arch_resolved, e.arch);
        } else {
            CHECK_MSG(m.registry_status == "resource-rejected", e.arch);
            CHECK_MSG(m.registry_reason == "NODATA:memory-unknown", e.arch);
            CHECK_MSG(m.registry_arch_resolved, e.arch);
        }
        CHECK_MSG(m.registry_catalog_resolved, e.arch);
        CHECK_MSG(m.registry_catalog_matched, e.arch);
        CHECK_MSG(!m.registry_admitted, e.arch);
        CHECK_MSG(is_sha256_hex(m.registry_digest), e.arch);

        // Read-only compatibility: provenance present for all five; only the
        // models with a fully modelled RoPE/context budget calibrate.
        CHECK_MSG(m.readonly.training, e.arch);
        CHECK_MSG(m.readonly.training_reason == "OK:read-only-metadata", e.arch);
        CHECK_MSG(m.readonly.calibration == e.calibration_readonly, e.arch);
        if (!e.calibration_readonly) {
            CHECK_MSG(starts_with(m.readonly.calibration_reason, "NODATA:"), e.arch);
        }
    }
    CHECK_EQ_U32(hop_digests.size(), 5u);
}

void test_memory_fleet() {
    // Synthetic snapshot: the caller's 8 GiB is an assumption, not a
    // measurement. Weights are not subtracted in this case.
    const FleetReport r8 = fleet::evaluate_fleet(memory_request(8ULL << 30));
    CHECK(fleet::verify_fleet_report(r8));
    for (const ModelConformance & m : r8.models) {
        CHECK_MSG(m.parallel_cap_status == "OK", m.arch);
        CHECK_EQ_U32(m.parallel_cap, 8u);
        if (m.arch == "nemotron_h") {
            CHECK_MSG(m.registry_status == "arch-rejected", m.arch);
            CHECK_MSG(m.registry_reason == "NODATA:d-model-not-divisible-by-heads",
                      m.arch);
        } else {
            CHECK_MSG(m.registry_status == "ok", m.arch);
            CHECK_MSG(m.registry_reason == "OK", m.arch);
            CHECK_MSG(m.registry_admitted, m.arch);
        }
    }

    // 1 GiB: deterministic cap transitions; exact values are metadata
    // estimates, not measurements.
    const FleetReport r1 = fleet::evaluate_fleet(memory_request(1ULL << 30));
    const struct { const char * arch; uint32_t cap; const char * cap_status; } kCaps[] = {
        {"gemma3",     0u, "NODATA:vram-budget-exceeded"},
        {"gemma4",     1u, "OK"},
        {"lfm2",       4u, "OK"},
        {"nemotron_h", 4u, "OK"},
        {"qwen35",     2u, "OK"},
    };
    for (const auto & e : kCaps) {
        const ModelConformance * m = find_model(r1, e.arch);
        CHECK(m != nullptr);
        if (m == nullptr) {
            continue;
        }
        CHECK_MSG(m->parallel_cap_status == e.cap_status, e.arch);
        CHECK_EQ_U32(m->parallel_cap, e.cap);
    }
}

void test_context_budget_cap() {
    fleet::ConformanceRequest req;
    req.context_tokens = 8192;
    req.kv_budget_bytes = 64ULL * 1024ULL * 1024ULL;

    const ModelConformance gemma3 = fleet::evaluate_builtin("gemma3", req);
    CHECK(gemma3.context_status == "OK");
    CHECK_EQ_U32(gemma3.context_admissible, 512u);
    CHECK_EQ_U64(gemma3.context_kv_bytes_used, 131072ULL * 512ULL);

    const ModelConformance lfm2 = fleet::evaluate_builtin("lfm2", req);
    CHECK(lfm2.context_status == "OK");
    CHECK_EQ_U32(lfm2.context_admissible, 5461u);
    CHECK_EQ_U64(lfm2.context_kv_bytes_used, 12288ULL * 5461ULL);

    // Unsupported RoPE never produces a context number.
    const ModelConformance qwen35 = fleet::evaluate_builtin("qwen35", req);
    CHECK(starts_with(qwen35.context_status, "NODATA:"));
    CHECK_EQ_U32(qwen35.context_admissible, 0u);
}

void test_metadata_fallback() {
    catalog::RawMetadata unseen;
    unseen.architecture = "acme_x";
    unseen.name = "Acme X Synthetic";
    unseen.file_type = 7;
    unseen.n_layer = 12;
    unseen.n_embd = 768;
    unseen.n_head = 12;
    unseen.n_head_kv = 4;
    unseen.n_ctx = 8192;
    unseen.n_vocab = 32000;
    unseen.rope_type = "neox";
    unseen.rope_freq_base = 10000.0;
    unseen.rope_dim = 64;
    unseen.rope_scaling = "none";

    const ModelConformance m = fleet::evaluate_metadata(unseen);
    CHECK(m.status == ConformanceStatus::NoData);
    CHECK(m.reason == "NODATA:generic-fallback-metadata-only");
    CHECK(m.source_kind == "generic-fallback");
    CHECK(m.generic_fallback);
    CHECK(m.descriptor_status == "OK");
    CHECK_EQ_U32(m.n_layer, 12u);
    CHECK_EQ_U32(m.d_model, 768u);
    CHECK_EQ_U32(m.n_head_kv, 4u);
    CHECK(!m.loop_eligible);
    CHECK(m.loop_reason == "NODATA:loop-unsupported-generic-fallback");
    CHECK(!m.hop_eligible);
    CHECK(m.hop_reason == "NODATA:hop-unsupported-generic-fallback");
    CHECK(m.hop_plan_status == "NODATA:hop-not-compiled");
    CHECK(m.kv_sharing == "unknown");
    CHECK(m.resource_status == "NODATA:invalid-kv-shape");
    CHECK(m.resource_reason == "NODATA:invalid-kv-shared-policy");
    CHECK(m.rope_status == "OK");
    CHECK(m.context_status == "OK");
    CHECK(m.arch_probe_status == "OK");
    CHECK(m.arch_family == "acme_x");
    CHECK(!m.arch_known_family);
    CHECK(!m.readonly.training);
    CHECK(m.readonly.training_reason == "NODATA:generic-fallback");
    CHECK(fleet::verify_model_conformance(m));

    // Missing required geometry: typed NODATA, no partial descriptor claims.
    catalog::RawMetadata missing = unseen;
    missing.n_embd.reset();
    const ModelConformance mm = fleet::evaluate_metadata(missing);
    CHECK(mm.status == ConformanceStatus::NoData);
    CHECK(mm.reason == "NODATA:missing-n-embd");
    CHECK(mm.descriptor_status == "NODATA:missing-n-embd");
    CHECK_EQ_U32(mm.n_layer, 0u);
}

void test_metadata_failures() {
    // Conflict against the pinned gemma3 entry.
    catalog::RawMetadata conflict;
    conflict.architecture = "gemma3";
    conflict.n_layer = 48;
    conflict.n_embd = 4096;
    conflict.n_head = 32;
    conflict.n_ctx = 32768;
    conflict.n_vocab = 128256;
    conflict.file_type = 15;
    const ModelConformance c = fleet::evaluate_metadata(conflict);
    CHECK(c.status == ConformanceStatus::NoData);
    CHECK(c.reason == "NODATA:metadata-mismatch:n-layer");
    CHECK(c.source_kind == "metadata-rejected");

    // Missing architecture tag is a hard RED.
    catalog::RawMetadata no_arch;
    no_arch.n_layer = 32;
    const ModelConformance na = fleet::evaluate_metadata(no_arch);
    CHECK(na.status == ConformanceStatus::Red);
    CHECK(na.reason == "RED:missing-architecture");
    CHECK(na.descriptor_status == "NODATA:missing-architecture");

    // Malformed geometry (KV heads exceed heads) is a hard RED.
    catalog::RawMetadata malformed;
    malformed.architecture = "acme_y";
    malformed.n_layer = 8;
    malformed.n_embd = 512;
    malformed.n_head = 8;
    malformed.n_head_kv = 16;
    malformed.n_ctx = 4096;
    malformed.n_vocab = 32000;
    malformed.file_type = 7;
    const ModelConformance mal = fleet::evaluate_metadata(malformed);
    CHECK(mal.status == ConformanceStatus::Red);
    CHECK(mal.reason == "RED:n-head-kv-exceeds-heads");

    // Unsupported file type: typed NODATA (not a generic descriptor).
    catalog::RawMetadata bad_quant;
    bad_quant.architecture = "acme_z";
    bad_quant.n_layer = 8;
    bad_quant.n_embd = 512;
    bad_quant.n_head = 8;
    bad_quant.n_ctx = 4096;
    bad_quant.n_vocab = 32000;
    bad_quant.file_type = 99;
    const ModelConformance bq = fleet::evaluate_metadata(bad_quant);
    CHECK(bq.status == ConformanceStatus::NoData);
    CHECK(bq.reason == "NODATA:unsupported-file-type:99");
}

void test_builtin_lookup() {
    const ModelConformance alias = fleet::evaluate_builtin("rnj-1");
    CHECK(alias.status == ConformanceStatus::Ok);
    CHECK(alias.arch == "gemma3");
    CHECK(alias.descriptor_sha256 ==
          "167dc3674a677e5ac7a6a9f2d9376c0077b56de20e3e40559311de90c7f879e7");

    const ModelConformance spaced = fleet::evaluate_builtin("  LFM2.5  ");
    CHECK(spaced.status == ConformanceStatus::Ok);
    CHECK(spaced.arch == "lfm2");

    const ModelConformance qwen = fleet::evaluate_builtin("Qwen3.5");
    CHECK(qwen.status == ConformanceStatus::Ok);
    CHECK(qwen.arch == "qwen35");

    const ModelConformance unknown = fleet::evaluate_builtin("does-not-exist");
    CHECK(unknown.status == ConformanceStatus::NoData);
    CHECK(unknown.reason == "NODATA:unknown-architecture");
    CHECK(unknown.source_kind == "lookup-rejected");
    CHECK(fleet::verify_model_conformance(unknown));
}

void test_request_guards() {
    struct BadCase {
        const char * label;
        fleet::ConformanceRequest req;
        const char * reason;
    };
    std::vector<BadCase> cases;
    {
        fleet::ConformanceRequest r;
        r.loops = 0;
        cases.push_back({"loops-0", r, "RED:invalid-loop-count"});
    }
    {
        fleet::ConformanceRequest r;
        r.loops = 9;
        cases.push_back({"loops-9", r, "RED:invalid-loop-count"});
    }
    {
        fleet::ConformanceRequest r;
        r.hops = 0;
        cases.push_back({"hops-0", r, "RED:invalid-hop-count"});
    }
    {
        fleet::ConformanceRequest r;
        r.hops = 9;
        cases.push_back({"hops-9", r, "RED:invalid-hop-count"});
    }
    {
        fleet::ConformanceRequest r;
        r.context_tokens = 0;
        cases.push_back({"ctx-0", r, "RED:invalid-context-tokens"});
    }
    {
        fleet::ConformanceRequest r;
        r.context_tokens = fleet::kMaxContextTokens + 1u;
        cases.push_back({"ctx-over", r, "RED:invalid-context-tokens"});
    }
    {
        fleet::ConformanceRequest r;
        r.kv_element_bits = 12;
        cases.push_back({"kv-bits", r, "RED:invalid-kv-element-bits"});
    }
    {
        fleet::ConformanceRequest r;
        r.local_hour = 24;
        cases.push_back({"hour", r, "RED:invalid-local-hour"});
    }
    for (const BadCase & c : cases) {
        std::string reason;
        CHECK_MSG(!fleet::validate_request(c.req, &reason), c.label);
        CHECK_MSG(reason == c.reason, c.label);
        const ModelConformance m = fleet::evaluate_builtin("lfm2", c.req);
        CHECK_MSG(m.status == ConformanceStatus::Red, c.label);
        CHECK_MSG(m.reason == c.reason, c.label);
    }

    std::string ok_reason;
    CHECK(fleet::validate_request(fleet::ConformanceRequest(), &ok_reason));
    CHECK(ok_reason == "OK");
}

void test_loop_hop_guards() {
    // Loop count above the descriptor maximum fails closed.
    const catalog::ModelDescriptor * gemma3 = catalog::lookup_builtin("gemma3");
    CHECK(gemma3 != nullptr);
    if (gemma3 != nullptr) {
        catalog::ModelDescriptor capped = *gemma3;
        capped.max_loops = 2u;
        fleet::ConformanceRequest req;
        req.loops = 4u;
        const ModelConformance m = fleet::evaluate_descriptor(capped, req);
        CHECK(m.status == ConformanceStatus::NoData);
        CHECK(!m.loop_eligible);
        CHECK(m.loop_reason == "NODATA:loop-count-exceeds-max");
    }

    // Gated KV within the 1.25x guard.
    fleet::ConformanceRequest gated;
    gated.hop_kv_mode = hop_compiler::KvPolicyMode::PreferGated;
    gated.hop_gated_extra_percent = 6u;
    const ModelConformance gm = fleet::evaluate_builtin("gemma3", gated);
    CHECK(gm.status == ConformanceStatus::Ok);
    CHECK(gm.hop_plan_status == "OK");
    CHECK(gm.hop_plan_kv_ratio > 1.0);
    CHECK(gm.hop_plan_kv_ratio <= 1.25);

    // Required gated KV beyond the guard: RED, never silently shared.
    fleet::ConformanceRequest over = gated;
    over.hop_kv_mode = hop_compiler::KvPolicyMode::RequireGated;
    over.hop_gated_extra_percent = 50u;
    const ModelConformance om = fleet::evaluate_builtin("gemma3", over);
    CHECK(om.status == ConformanceStatus::Red);
    CHECK(om.hop_plan_status == "RED:kv-budget-exceeded");
    CHECK(om.reason == "RED:kv-budget-exceeded");

    // Required shared KV stays at ratio 1.0.
    fleet::ConformanceRequest shared;
    shared.hop_kv_mode = hop_compiler::KvPolicyMode::RequireShared;
    const ModelConformance sm = fleet::evaluate_builtin("qwen35", shared);
    CHECK(sm.hop_plan_status == "OK");
    CHECK(sm.hop_plan_kv_ratio == 1.0);
}

void test_determinism_and_tamper() {
    const fleet::ConformanceRequest req;
    const FleetReport a = fleet::evaluate_fleet(req);
    const FleetReport b = fleet::evaluate_fleet(req);
    CHECK(a.canonical_json == b.canonical_json);
    CHECK(a.sha256 == b.sha256);
    CHECK(fleet::verify_fleet_report(a));

    // Changed entry field: entry digest and report digest both fail.
    FleetReport field = a;
    field.models[0].n_layer += 1u;
    CHECK(!fleet::verify_model_conformance(field.models[0]));
    CHECK(!fleet::verify_fleet_report(field));

    // Changed entry digest only.
    FleetReport entry_digest = a;
    entry_digest.models[0].sha256[0] =
            entry_digest.models[0].sha256[0] == '0' ? '1' : '0';
    CHECK(!fleet::verify_fleet_report(entry_digest));

    // Changed report digest only.
    FleetReport report_digest = a;
    report_digest.sha256[0] = report_digest.sha256[0] == '0' ? '1' : '0';
    CHECK(!fleet::verify_fleet_report(report_digest));

    // Reordered entries are not the same report.
    FleetReport reordered = a;
    std::swap(reordered.models[0], reordered.models[1]);
    CHECK(!fleet::verify_fleet_report(reordered));

    // A different request changes the digest.
    fleet::ConformanceRequest req2 = req;
    req2.context_tokens = 8192;
    CHECK(fleet::evaluate_fleet(req2).sha256 != a.sha256);
    fleet::ConformanceRequest req3 = req;
    req3.include_registry = false;
    const FleetReport disabled = fleet::evaluate_fleet(req3);
    CHECK(disabled.sha256 != a.sha256);
    for (const ModelConformance & m : disabled.models) {
        CHECK(m.registry_status == "NODATA:registry-disabled");
    }
}

void test_mixed_report() {
    std::vector<ModelConformance> models;
    models.push_back(fleet::evaluate_builtin("lfm2"));
    catalog::RawMetadata unseen;
    unseen.architecture = "acme_x";
    unseen.file_type = 7;
    unseen.n_layer = 12;
    unseen.n_embd = 768;
    unseen.n_head = 12;
    unseen.n_ctx = 8192;
    unseen.n_vocab = 32000;
    models.push_back(fleet::evaluate_metadata(unseen));
    catalog::RawMetadata conflict;
    conflict.architecture = "gemma3";
    conflict.n_layer = 48;
    models.push_back(fleet::evaluate_metadata(conflict));

    const FleetReport r = fleet::make_fleet_report(models, fleet::ConformanceRequest());
    CHECK_EQ_U32(r.models.size(), 3u);
    CHECK_EQ_U32(r.ok_count, 1u);
    CHECK_EQ_U32(r.nodata_count, 2u);
    CHECK_EQ_U32(r.red_count, 0u);
    CHECK(fleet::verify_fleet_report(r));
    CHECK(r.models[0].arch == "lfm2");
    CHECK(r.models[1].arch == "acme_x");
    CHECK(r.models[2].arch == "gemma3");

    // Order is bound by the digest even after re-sealing.
    std::vector<ModelConformance> reversed(r.models.rbegin(), r.models.rend());
    const FleetReport rr = fleet::make_fleet_report(reversed, fleet::ConformanceRequest());
    CHECK(rr.sha256 != r.sha256);
    CHECK(fleet::verify_fleet_report(rr));
}

void test_secret_guard() {
    const catalog::ModelDescriptor * lfm2 = catalog::lookup_builtin("lfm2");
    CHECK(lfm2 != nullptr);
    if (lfm2 == nullptr) {
        return;
    }
    catalog::ModelDescriptor leaked = *lfm2;
    leaked.model_name = "leaked sk-abcdefghijklmnop";
    const ModelConformance m = fleet::evaluate_descriptor(leaked);
    CHECK(m.status == ConformanceStatus::Red);
    CHECK(m.reason == "RED:secret-material");
    CHECK(m.arch == "NODATA:redacted");
    CHECK(m.model_id == "NODATA:redacted");
    CHECK(m.canonical_json.find("sk-abcdefghijklmnop") == std::string::npos);
    CHECK(fleet::verify_model_conformance(m));
}

void test_descriptor_failure() {
    const catalog::ModelDescriptor * gemma3 = catalog::lookup_builtin("gemma3");
    CHECK(gemma3 != nullptr);
    if (gemma3 == nullptr) {
        return;
    }
    catalog::ModelDescriptor broken = *gemma3;
    broken.n_layer = 0u;
    const ModelConformance m = fleet::evaluate_descriptor(broken);
    CHECK(m.status == ConformanceStatus::Red);
    CHECK(m.reason == "RED:missing-n-layer");
    CHECK(m.descriptor_status == "NODATA:missing-n-layer");
    CHECK(!m.loop_eligible);
    CHECK(fleet::verify_model_conformance(m));
}

} // namespace

int main() {
    test_builtin_inventory_digest();
    test_default_fleet();
    test_memory_fleet();
    test_context_budget_cap();
    test_metadata_fallback();
    test_metadata_failures();
    test_builtin_lookup();
    test_request_guards();
    test_loop_hop_guards();
    test_determinism_and_tamper();
    test_mixed_report();
    test_secret_guard();
    test_descriptor_failure();

    std::printf("test_fleet_conformance: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
