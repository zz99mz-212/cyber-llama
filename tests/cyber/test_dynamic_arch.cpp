// Standalone C++17 deterministic unit suite for:
//   - cyber_llama::dynarch  (dynamic architecture registry / prober)
//   - cyber_llama::plan     (next-gen resource planner / scheduler)
// Zero external test framework dependencies.

#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/resource_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

using cyber_llama::dynarch::ArchCapabilities;
using cyber_llama::dynarch::ArchDescriptor;
using cyber_llama::dynarch::ArchFamilyTemplate;
using cyber_llama::dynarch::ArchProbeResult;
using cyber_llama::dynarch::ArchStatus;
using cyber_llama::dynarch::ArchType;
using cyber_llama::dynarch::CapabilityNegotiation;
using cyber_llama::dynarch::CapabilityRequest;
using cyber_llama::dynarch::DynamicArchRegistry;
using cyber_llama::dynarch::KvSharedPolicy;
using cyber_llama::dynarch::LayerRange;

using cyber_llama::plan::AdaptiveTuningState;
using cyber_llama::plan::MemoryBreakdown;
using cyber_llama::plan::MemorySnapshot;
using cyber_llama::plan::KvEstimate;
using cyber_llama::plan::KvShape;
using cyber_llama::plan::ParallelCapEstimate;
using cyber_llama::plan::PlannerConfig;
using cyber_llama::plan::PlannerDecision;
using cyber_llama::plan::PlannerStatus;
using cyber_llama::plan::PlannerTelemetry;
using cyber_llama::plan::ResourcePlanner;
using cyber_llama::plan::RuntimeSample;
using cyber_llama::plan::SlotRequest;
using cyber_llama::plan::compute_kv_estimate;
using cyber_llama::plan::compute_usable_memory;
using cyber_llama::plan::estimate_parallel_cap;
using cyber_llama::plan::kv_shape_from_descriptor;

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char* expr, const char* file, int line,
               const std::string& msg = "") {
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

bool has_id(const std::vector<uint64_t>& v, uint64_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

bool nearly(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

ArchDescriptor synthetic_llama() {
    ArchDescriptor d;
    d.name = "llama-3-8b-synth";
    d.type = ArchType::Llama;
    d.type_name = "llama";
    d.n_layers = 32;
    d.d_model = 4096;
    d.n_heads = 32;
    d.n_kv_heads = 8;
    d.context_length = 8192;
    d.quantization = "q4_k_m";
    d.kv_shared_policy = KvSharedPolicy::Separate;
    return d;
}

ArchDescriptor synthetic_lfm2() {
    ArchDescriptor d;
    d.name = "lfm2-1.2b-synth";
    d.type = ArchType::Lfm2;
    d.type_name = "lfm2";
    d.n_layers = 16;
    d.d_model = 2048;
    d.n_heads = 16;
    d.n_kv_heads = 4;
    d.context_length = 32768;
    d.quantization = "q8_0";
    d.kv_shared_policy = KvSharedPolicy::Unknown; // resolved from family default
    return d;
}

// ---------------------------------------------------------------------------
// Dynamic architecture tests
// ---------------------------------------------------------------------------

void test_builtin_family_probe_and_negotiation() {
    std::printf("[TEST] builtin_family_probe_and_negotiation\n");
    const DynamicArchRegistry& reg = DynamicArchRegistry::builtin();
    const std::vector<std::string> fams = reg.registered_families();
    for (const char* want : {"llama", "qwen2", "qwen3", "mistral", "gemma",
                             "phi", "deepseek", "granite", "lfm2", "mamba"}) {
        CHECK(std::find(fams.begin(), fams.end(), want) != fams.end());
    }

    ArchDescriptor d = synthetic_llama();
    const ArchProbeResult p = reg.probe(d);
    CHECK(p.status == ArchStatus::Ok);
    CHECK(p.reason == "OK");
    CHECK(p.known_family);
    CHECK(!p.generic_fallback);
    CHECK(p.capabilities.n_layers == 32u);
    CHECK(p.capabilities.head_dim == 128u);
    CHECK(p.capabilities.type == ArchType::Llama);
    CHECK(p.capabilities.resolved_family == "llama");
    CHECK(p.capabilities.tool_calling);
    CHECK(!p.capabilities.multimodal);
    CHECK(!p.capabilities.loop_supported);
    CHECK(p.capabilities.max_loop_hops == 1u);
    CHECK(p.capabilities.kv_shared_policy == KvSharedPolicy::Separate);
    CHECK(!p.capabilities.kv_sharing_supported);

    CapabilityRequest req;
    req.required_context = 4096u;
    req.required_loops = 1u;
    CapabilityNegotiation n = reg.negotiate(d, req);
    CHECK(n.status == ArchStatus::Ok);
    CHECK(n.effective_context == 4096u);
    CHECK(n.effective_quantization == "q4_k_m");
    CHECK(n.effective_loops == 1u);

    req.required_loops = 2u;
    n = reg.negotiate(d, req);
    CHECK(n.status == ArchStatus::UnsupportedLoop);
    CHECK(n.reason == "NODATA:unsupported-loop");

    req.required_loops = 1u;
    req.require_multimodal = true;
    n = reg.negotiate(d, req);
    CHECK(n.status == ArchStatus::UnsupportedCapability);
    CHECK(n.reason == "NODATA:unsupported-multimodal");

    req.require_multimodal = false;
    req.required_quantization = "q3_k";
    n = reg.negotiate(d, req);
    CHECK(n.status == ArchStatus::UnsupportedQuantization);
    CHECK(n.reason == "NODATA:unsupported-quantization");

    req.required_quantization.clear();
    req.required_context = 16384u;
    n = reg.negotiate(d, req);
    CHECK(n.status == ArchStatus::UnsupportedContext);
    CHECK(n.reason == "NODATA:unsupported-context");

    // LFM2 native looping capability derived from the family template.
    ArchDescriptor lfm = synthetic_lfm2();
    const ArchProbeResult lp = reg.probe(lfm);
    CHECK(lp.status == ArchStatus::Ok);
    CHECK(lp.known_family);
    CHECK(lp.capabilities.type == ArchType::Lfm2);
    CHECK(lp.capabilities.loop_supported);
    CHECK(lp.capabilities.native_loop_arch);
    CHECK(lp.capabilities.hop_support);
    CHECK(lp.capabilities.max_loop_hops == 8u);
    CHECK(lp.capabilities.loopable_layer_count == 8u); // default [4,12)
    CHECK(lp.capabilities.loopable_ranges.size() == 1u);
    CHECK(lp.capabilities.loopable_ranges[0].begin == 4u);
    CHECK(lp.capabilities.loopable_ranges[0].end == 12u);
    CHECK(lp.capabilities.kv_shared_policy == KvSharedPolicy::Shared);
    CHECK(lp.capabilities.kv_sharing_supported);

    CapabilityRequest lreq;
    lreq.required_context = 8192u;
    lreq.required_loops = 4u;
    lreq.require_hop_support = true;
    lreq.require_kv_sharing = true;
    lreq.require_tool_calling = true;
    lreq.required_loop_ranges = {LayerRange{5u, 10u}};
    n = reg.negotiate(lfm, lreq);
    CHECK(n.status == ArchStatus::Ok);
    CHECK(n.effective_loops == 4u);
    CHECK(n.effective_context == 8192u);
    CHECK(n.effective_quantization == "q8_0");

    lreq.required_loops = 9u;
    lreq.required_loop_ranges.clear();
    n = reg.negotiate(lfm, lreq);
    CHECK(n.status == ArchStatus::InvalidRequest);
    CHECK(n.reason == "NODATA:invalid-loop-count");

    lreq.required_loops = 2u;
    lreq.required_loop_ranges = {LayerRange{2u, 5u}};
    n = reg.negotiate(lfm, lreq);
    CHECK(n.status == ArchStatus::UnsupportedLoop);
    CHECK(n.reason == "NODATA:unsupported-loop-range");
}

void test_descriptor_validation_fail_closed() {
    std::printf("[TEST] descriptor_validation_fail_closed\n");
    const DynamicArchRegistry& reg = DynamicArchRegistry::builtin();

    ArchDescriptor d = synthetic_llama();
    d.n_layers = 0u;
    ArchProbeResult p = reg.probe(d);
    CHECK(p.status == ArchStatus::InvalidDescriptor);
    CHECK(p.reason == "NODATA:invalid-layer-count");
    CHECK(p.reason.rfind("NODATA:", 0) == 0);

    d = synthetic_llama();
    d.n_kv_heads = 64u;
    p = reg.probe(d);
    CHECK(p.status == ArchStatus::InvalidDescriptor);
    CHECK(p.reason == "NODATA:invalid-kv-head-count");

    d = synthetic_llama();
    d.d_model = 4095u;
    p = reg.probe(d);
    CHECK(p.status == ArchStatus::InvalidDescriptor);
    CHECK(p.reason == "NODATA:d-model-not-divisible-by-heads");

    d = synthetic_llama();
    d.context_length = 0u;
    p = reg.probe(d);
    CHECK(p.status == ArchStatus::InvalidDescriptor);
    CHECK(p.reason == "NODATA:invalid-context-length");

    d = synthetic_llama();
    d.quantization = "bogus_q";
    p = reg.probe(d);
    CHECK(p.status == ArchStatus::UnsupportedQuantization);
    CHECK(p.reason == "NODATA:unsupported-quantization");

    // Non-loopable family rejects explicit loop requests.
    d = synthetic_llama();
    d.max_loop_hops = 2u;
    d.hop_support = true;
    d.loopable_ranges = {LayerRange{8u, 16u}};
    p = reg.probe(d);
    CHECK(p.status == ArchStatus::UnsupportedLoop);
    CHECK(p.reason == "NODATA:unsupported-loop");

    // Generic descriptor with overlapping ranges fails closed.
    ArchDescriptor g;
    g.name = "acme-generic";
    g.type_name = "acme";
    g.n_layers = 12u;
    g.d_model = 512u;
    g.n_heads = 8u;
    g.n_kv_heads = 4u;
    g.context_length = 4096u;
    g.quantization = "f16";
    g.kv_shared_policy = KvSharedPolicy::Separate;
    g.loopable_ranges = {LayerRange{2u, 6u}, LayerRange{4u, 8u}};
    g.hop_support = true;
    g.max_loop_hops = 2u;
    p = reg.probe(g);
    CHECK(p.status == ArchStatus::InvalidDescriptor);
    CHECK(p.reason == "NODATA:overlapping-loop-ranges");

    // Hop support without multi-hop loop count fails closed.
    g.loopable_ranges.clear();
    g.max_loop_hops = 1u;
    p = reg.probe(g);
    CHECK(p.status == ArchStatus::InvalidDescriptor);
    CHECK(p.reason == "NODATA:hop-support-requires-loops");

    // Unseen but complete generic descriptor is accepted conservatively.
    g.hop_support = false;
    g.max_loop_hops = 1u;
    p = reg.probe(g);
    CHECK(p.status == ArchStatus::Ok);
    CHECK(!p.known_family);
    CHECK(p.generic_fallback);
    CHECK(!p.capabilities.loop_supported);
    CHECK(!p.capabilities.tool_calling);
    CHECK(!p.capabilities.multimodal);
    CHECK(p.capabilities.kv_shared_policy == KvSharedPolicy::Separate);
}

void test_unseen_model_metadata_fallback() {
    std::printf("[TEST] unseen_model_metadata_fallback\n");
    const DynamicArchRegistry& reg = DynamicArchRegistry::builtin();

    // Missing metadata -> typed NODATA.
    ArchProbeResult p = reg.probe_metadata({});
    CHECK(p.status == ArchStatus::UnknownArchitecture);
    CHECK(p.reason == "NODATA:unknown-architecture");

    std::map<std::string, std::string> incomplete;
    incomplete["general.architecture"] = "acme_moe";
    p = reg.probe_metadata(incomplete);
    CHECK(p.status == ArchStatus::InsufficientMetadata);
    CHECK(p.reason == "NODATA:insufficient-metadata");

    // Unseen architecture with complete metadata-driven geometry/capabilities.
    std::map<std::string, std::string> meta;
    meta["general.architecture"] = "acme_moe";
    meta["general.name"] = "Acme MoE 7B";
    meta["acme_moe.block_count"] = "24";
    meta["acme_moe.embedding_length"] = "2048";
    meta["acme_moe.attention.head_count"] = "16";
    meta["acme_moe.attention.head_count_kv"] = "4";
    meta["acme_moe.context_length"] = "16384";
    meta["cyber.quantization"] = "q8_0";
    meta["cyber.tool_calling"] = "true";
    meta["cyber.multimodal"] = "false";
    meta["cyber.kv_shared_policy"] = "separate";
    meta["cyber.loopable_ranges"] = "4-10";
    meta["cyber.hop_support"] = "true";
    meta["cyber.max_loop_hops"] = "3";

    p = reg.probe_metadata(meta, "fallback-hint");
    CHECK(p.status == ArchStatus::Ok);
    CHECK(p.known_family == false);
    CHECK(p.generic_fallback == true);
    CHECK(p.capabilities.arch_name == "Acme MoE 7B");
    CHECK(p.capabilities.type == ArchType::Unknown);
    CHECK(p.capabilities.type_name == "acme_moe");
    CHECK(p.capabilities.n_layers == 24u);
    CHECK(p.capabilities.d_model == 2048u);
    CHECK(p.capabilities.n_heads == 16u);
    CHECK(p.capabilities.n_kv_heads == 4u);
    CHECK(p.capabilities.head_dim == 128u);
    CHECK(p.capabilities.context_length == 16384u);
    CHECK(p.capabilities.tool_calling);
    CHECK(!p.capabilities.multimodal);
    CHECK(p.capabilities.loop_supported);
    CHECK(p.capabilities.hop_support);
    CHECK(p.capabilities.max_loop_hops == 3u);
    CHECK(p.capabilities.loopable_layer_count == 6u);
    CHECK(p.capabilities.loopable_ranges.size() == 1u);
    CHECK(p.capabilities.loopable_ranges[0].begin == 4u);
    CHECK(p.capabilities.loopable_ranges[0].end == 10u);

    CapabilityRequest req;
    req.required_context = 8192u;
    req.required_loops = 3u;
    req.require_hop_support = true;
    req.require_tool_calling = true;
    req.required_loop_ranges = {LayerRange{5u, 8u}};
    CapabilityNegotiation n = reg.negotiate_metadata(meta, req, "fallback-hint");
    CHECK(n.status == ArchStatus::Ok);
    CHECK(n.generic_fallback);
    CHECK(n.effective_loops == 3u);
    CHECK(n.effective_context == 8192u);

    req.require_multimodal = true;
    n = reg.negotiate_metadata(meta, req, "fallback-hint");
    CHECK(n.status == ArchStatus::UnsupportedCapability);
    CHECK(n.reason == "NODATA:unsupported-multimodal");

    // A known family supplied purely through GGUF-style metadata resolves.
    std::map<std::string, std::string> qmeta;
    qmeta["general.architecture"] = "qwen2";
    qmeta["general.name"] = "Qwen2 Metadata Synthetic";
    qmeta["qwen2.block_count"] = "28";
    qmeta["qwen2.embedding_length"] = "3584";
    qmeta["qwen2.attention.head_count"] = "28";
    qmeta["qwen2.attention.head_count_kv"] = "4";
    qmeta["qwen2.context_length"] = "32768";
    p = reg.probe_metadata(qmeta);
    CHECK(p.status == ArchStatus::Ok);
    CHECK(p.known_family);
    CHECK(!p.generic_fallback);
    CHECK(p.capabilities.type == ArchType::Qwen2);
    CHECK(p.capabilities.resolved_family == "qwen2");
    CHECK(p.capabilities.head_dim == 128u);
    CHECK(p.capabilities.tool_calling);

    // Metadata missing n_kv_heads defaults to MHA (conservative separate KV).
    std::map<std::string, std::string> mha;
    mha["general.architecture"] = "unseen_mha";
    mha["unseen_mha.block_count"] = "4";
    mha["unseen_mha.embedding_length"] = "256";
    mha["unseen_mha.attention.head_count"] = "4";
    mha["unseen_mha.context_length"] = "2048";
    p = reg.probe_metadata(mha);
    CHECK(p.status == ArchStatus::Ok);
    CHECK(p.capabilities.n_kv_heads == 4u);
    CHECK(p.generic_fallback);
}

void test_extension_api_easy_add() {
    std::printf("[TEST] extension_api_easy_add\n");
    DynamicArchRegistry reg;

    ArchFamilyTemplate t;
    t.family_name = "acme";
    t.aliases = {"acme-"};
    t.type = ArchType::Unknown;
    t.default_kv_shared_policy = KvSharedPolicy::Shared;
    t.supports_looping = true;
    t.native_loop_arch = true;
    t.hop_support = true;
    t.max_loop_hops = 4u;
    t.tool_calling = true;
    t.multimodal = false;
    t.default_loop_begin_fraction = 0.25;
    t.default_loop_end_fraction = 0.75;
    std::string err;
    CHECK(reg.add_family(t, &err));
    CHECK(!reg.add_family(t, &err));
    CHECK(err == "NODATA:duplicate-family");

    ArchDescriptor d;
    d.name = "acme-7b-instruct";
    d.type = ArchType::Unknown;
    d.type_name = "acme";
    d.n_layers = 12u;
    d.d_model = 1024u;
    d.n_heads = 8u;
    d.n_kv_heads = 2u;
    d.context_length = 4096u;
    d.quantization = "f16";
    d.kv_shared_policy = KvSharedPolicy::Unknown;

    const ArchProbeResult p = reg.probe(d);
    CHECK(p.status == ArchStatus::Ok);
    CHECK(p.known_family);
    CHECK(!p.generic_fallback);
    CHECK(p.capabilities.resolved_family == "acme");
    CHECK(p.capabilities.loop_supported);
    CHECK(p.capabilities.native_loop_arch);
    CHECK(p.capabilities.hop_support);
    CHECK(p.capabilities.max_loop_hops == 4u);
    CHECK(p.capabilities.loopable_layer_count == 6u); // floor(12*.25)=3 .. floor(12*.75)=9
    CHECK(p.capabilities.kv_shared_policy == KvSharedPolicy::Shared);
    CHECK(p.capabilities.tool_calling);

    // Same descriptor on builtin registry is a generic fallback, not looping.
    const ArchProbeResult bp = DynamicArchRegistry::builtin().probe(d);
    CHECK(bp.status == ArchStatus::Ok);
    CHECK(!bp.known_family);
    CHECK(bp.generic_fallback);
    CHECK(!bp.capabilities.loop_supported);

    // Exact custom architecture registration.
    ArchDescriptor custom = synthetic_llama();
    custom.name = "house-model-v1";
    custom.type = ArchType::Unknown;
    custom.type_name = "house";
    custom.tool_calling = true;
    CHECK(reg.add_architecture(custom, &err));
    CHECK(!reg.add_architecture(custom, &err));
    CHECK(err == "NODATA:duplicate-architecture");
    ArchDescriptor lookup = custom;
    lookup.name = "house-model-v1";
    lookup.n_layers = 1u; // registration is authoritative for exact name
    const ArchProbeResult cp = reg.probe(lookup);
    CHECK(cp.status == ArchStatus::Ok);
    CHECK(cp.capabilities.registered_custom);
    CHECK(cp.known_family);
    CHECK(!cp.generic_fallback);
    CHECK(cp.capabilities.n_layers == 32u);
    CHECK(cp.capabilities.arch_name == "house-model-v1");
}

void test_descriptor_kv_shape_helper() {
    std::printf("[TEST] descriptor_kv_shape_helper\n");
    ArchDescriptor d = synthetic_llama();
    d.loopable_ranges = {LayerRange{8u, 16u}};
    d.hop_support = true;
    const auto s = cyber_llama::dynarch::descriptor_kv_shape(d);
    CHECK(s.n_layers == 32u);
    CHECK(s.n_kv_heads == 8u);
    CHECK(s.head_dim == 128u);
    CHECK(s.max_context == 8192u);
    CHECK(s.loopable_layers == 8u);
    CHECK(s.hop_support);
    CHECK(s.kv_shared_policy == KvSharedPolicy::Separate);
}

// ---------------------------------------------------------------------------
// Resource planner tests
// ---------------------------------------------------------------------------

KvShape tiny_shape() {
    // 256 bytes per token: 2 * 1 kv_head * 64 head_dim * 2 bytes = 256 B/layer.
    KvShape s;
    s.n_layers = 1u;
    s.n_kv_heads = 1u;
    s.head_dim = 64u;
    s.kv_element_bits = 16u;
    s.max_context_tokens = 8192u;
    s.loopable_layers = 0u;
    s.kv_shared_policy = KvSharedPolicy::Separate;
    s.hop_supported = false;
    return s;
}

PlannerConfig tiny_config() {
    PlannerConfig c;
    c.max_parallel_slots = 8u;
    c.vram_usable_fraction = 0.88;
    c.vram_headroom_bytes = 512ULL * kMiB;
    c.compute_scratch_bytes_per_slot = 0u;
    c.reference_context_tokens = 4096u;
    c.reference_loops = 1u;
    c.max_loop_kv_ratio = 1.25;
    return c;
}

void test_memory_budget_and_cap_transitions() {
    std::printf("[TEST] memory_budget_and_cap_transitions\n");
    PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();
    // 256 B/token * 4096 ctx = 1 MiB per slot, scratch = 0.

    MemorySnapshot snap;
    snap.known = true;
    snap.vram_free_bytes = 8ULL * kGiB;
    snap.vram_total_bytes = 8ULL * kGiB;
    snap.model_weights_bytes = 2ULL * kGiB;
    const MemoryBreakdown mb = compute_usable_memory(snap, cfg);
    CHECK(mb.status == PlannerStatus::Ok);
    const uint64_t expected_by_frac =
            static_cast<uint64_t>(static_cast<long double>(8ULL * kGiB) * 0.88L);
    const uint64_t expected_by_headroom = 8ULL * kGiB - 512ULL * kMiB;
    const uint64_t expected_usable = std::min(expected_by_frac, expected_by_headroom);
    CHECK(mb.usable_by_fraction_bytes == expected_by_frac);
    CHECK(mb.usable_by_headroom_bytes == expected_by_headroom);
    CHECK(mb.usable_vram_bytes == expected_usable);
    CHECK(mb.weights_bytes == 2ULL * kGiB);
    CHECK(mb.weights_fit);
    CHECK(mb.available_for_kv_bytes == expected_usable - 2ULL * kGiB);

    // Pure cap table: free VRAM above 512 MiB headroom gives 8/4/2/1/0.
    const uint64_t frees[] = {1ULL * kGiB, 518ULL * kMiB, 514ULL * kMiB,
                              513ULL * kMiB, 512ULL * kMiB};
    const uint32_t want_caps[] = {8u, 4u, 2u, 1u, 0u};
    MemorySnapshot m;
    m.known = true;
    m.vram_total_bytes = 1ULL * kGiB;
    m.model_weights_bytes = 0u;
    for (size_t i = 0; i < 5; ++i) {
        m.vram_free_bytes = frees[i];
        const ParallelCapEstimate e = estimate_parallel_cap(cfg, m, shape);
        CHECK(e.status == (want_caps[i] == 0u ? PlannerStatus::InsufficientMemory
                                               : PlannerStatus::Ok));
        CHECK_MSG(e.cap == want_caps[i],
                  "free=" + std::to_string(frees[i]) + " got cap=" + std::to_string(e.cap));
        if (want_caps[i] == 0u) {
            CHECK(e.reason == "NODATA:vram-budget-exceeded");
        }
    }

    // Scratch bytes participate in the slot cost.
    PlannerConfig scratch_cfg = cfg;
    scratch_cfg.compute_scratch_bytes_per_slot = 4ULL * kMiB;
    m.vram_free_bytes = 520ULL * kMiB; // usable = 8 MiB, slot = 1 + 4 = 5 MiB -> 1 slot
    ParallelCapEstimate se = estimate_parallel_cap(scratch_cfg, m, shape);
    CHECK(se.status == PlannerStatus::Ok);
    CHECK(se.slot_cost_bytes == 5ULL * kMiB);
    CHECK(se.cap == 1u);
}

void test_cap_transitions_reclaim_stateful() {
    std::printf("[TEST] cap_transitions_reclaim_stateful\n");
    PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();
    ResourcePlanner planner(cfg);
    for (uint64_t id = 1; id <= 8; ++id) {
        SlotRequest req;
        req.req_id = id;
        req.prefix_hash = "A";
        req.context_tokens = 4096u;
        req.priority = static_cast<uint32_t>(9u - id); // req 1 highest
        CHECK(planner.submit(req) == PlannerStatus::Ok);
    }

    MemorySnapshot m;
    m.known = true;
    m.vram_total_bytes = 1ULL * kGiB;
    m.model_weights_bytes = 0u;
    m.vram_free_bytes = 1ULL * kGiB;
    PlannerDecision d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.effective_parallel_cap == 8u);
    CHECK(d.slots_reserved == 8u);
    CHECK(d.admitted_ids.size() == 8u);
    CHECK(d.admitted_ids[0] == 1u);
    CHECK(d.admitted_ids[7] == 8u);
    CHECK(d.reclaimed_ids.empty());
    CHECK(d.reserved_kv_bytes == 8ULL * kMiB);
    CHECK(d.remaining_kv_budget_bytes == 504ULL * kMiB);

    // Free VRAM falls -> cap 8 -> 4 and four lowest-priority slots reclaimed.
    m.vram_free_bytes = 518ULL * kMiB; // usable = 6 MiB -> 4 slots
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.effective_parallel_cap == 4u);
    CHECK(d.slots_reserved == 4u);
    CHECK(d.admitted_ids.size() == 4u);
    CHECK(d.admitted_ids[0] == 1u);
    CHECK(d.admitted_ids[3] == 4u);
    CHECK(d.reclaimed_ids.size() == 4u);
    CHECK(has_id(d.reclaimed_ids, 5u));
    CHECK(has_id(d.reclaimed_ids, 8u));
    CHECK(d.reclaimed_bytes == 4ULL * kMiB);
    CHECK(d.queued_ids.size() == 4u);
    CHECK(d.newly_admitted_ids.empty());
    CHECK(d.reserved_kv_bytes == 4ULL * kMiB);

    // Cap 4 -> 2.
    m.vram_free_bytes = 514ULL * kMiB; // usable = 2 MiB -> 2 slots
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.effective_parallel_cap == 2u);
    CHECK(d.admitted);
    CHECK(d.admitted_ids.size() == 2u);
    CHECK(d.admitted_ids[0] == 1u);
    CHECK(d.admitted_ids[1] == 2u);
    CHECK(d.reclaimed_ids.size() == 2u);
    CHECK(has_id(d.reclaimed_ids, 3u));
    CHECK(has_id(d.reclaimed_ids, 4u));
    CHECK(d.reclaimed_bytes == 2ULL * kMiB);
    CHECK(d.queued_ids.size() == 6u);

    // Cap 2 -> 0: fail closed, all active reclaimed, typed NODATA.
    m.vram_free_bytes = 512ULL * kMiB; // usable = 0
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::InsufficientMemory);
    CHECK(d.reason == "NODATA:vram-budget-exceeded");
    CHECK(!d.admitted);
    CHECK(d.effective_parallel_cap == 0u);
    CHECK(d.admitted_ids.empty());
    CHECK(d.reclaimed_ids.size() == 2u);
    CHECK(d.reclaimed_bytes == 2ULL * kMiB);
    CHECK(d.slots_reserved == 0u);
    CHECK(d.queued_ids.size() == 8u);

    // Cap rises again -> previously reclaimed requests can be admitted.
    m.vram_free_bytes = 1ULL * kGiB;
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.effective_parallel_cap == 8u);
    CHECK(d.admitted_ids.size() == 8u);
    CHECK(d.newly_admitted_ids.size() == 8u);

    const PlannerTelemetry t = planner.telemetry();
    CHECK(t.ticks_planned == 5u);
    CHECK(t.ticks_admitted == 4u);
    CHECK(t.ticks_refused_over_budget == 1u);
    CHECK(t.ticks_cap_8 == 2u);
    CHECK(t.ticks_cap_4 == 1u);
    CHECK(t.ticks_cap_2 == 1u);
    CHECK(t.ticks_cap_1 == 0u);
    CHECK(t.ticks_cap_0 == 1u);
    CHECK(t.cap_transitions == 5u); // 8,4,2,0,8
    CHECK(t.peak_reserved_bytes == 8ULL * kMiB);
}

void test_over_budget_and_typed_memory_nodata() {
    std::printf("[TEST] over_budget_and_typed_memory_nodata\n");
    PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();

    // Unknown memory -> NODATA:memory-unknown, fail closed.
    {
        ResourcePlanner planner(cfg);
        SlotRequest req;
        req.req_id = 1u;
        req.context_tokens = 4096u;
        CHECK(planner.submit(req) == PlannerStatus::Ok);
        MemorySnapshot m;
        m.known = false;
        PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::MemoryUnknown);
        CHECK(d.reason == "NODATA:memory-unknown");
        CHECK(!d.admitted);
        CHECK(d.admitted_ids.empty());
        CHECK(d.effective_parallel_cap == 0u);
        CHECK(d.queued_ids.size() == 1u);
        CHECK(planner.telemetry().ticks_refused_unknown_memory == 1u);
    }

    // Invalid snapshot (free > total).
    {
        ResourcePlanner planner(cfg);
        SlotRequest req;
        req.req_id = 1u;
        req.context_tokens = 4096u;
        CHECK(planner.submit(req) == PlannerStatus::Ok);
        MemorySnapshot m;
        m.known = true;
        m.vram_total_bytes = 1ULL * kGiB;
        m.vram_free_bytes = 2ULL * kGiB;
        PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::InvalidMemorySnapshot);
        CHECK(d.reason == "NODATA:invalid-memory-snapshot");
        CHECK(!d.admitted);
    }

    // Weights exceed usable VRAM -> cap 0 fail closed.
    {
        ResourcePlanner planner(cfg);
        SlotRequest req;
        req.req_id = 1u;
        req.context_tokens = 4096u;
        CHECK(planner.submit(req) == PlannerStatus::Ok);
        MemorySnapshot m;
        m.known = true;
        m.vram_total_bytes = 1ULL * kGiB;
        m.vram_free_bytes = 1ULL * kGiB; // usable 512 MiB
        m.model_weights_bytes = 1ULL * kGiB;
        PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::InsufficientMemory);
        CHECK(d.reason == "NODATA:vram-budget-exceeded");
        CHECK(!d.admitted);
        CHECK(d.admitted_ids.empty());
        CHECK(d.effective_parallel_cap == 0u);
        CHECK(d.usable_vram_bytes == 512ULL * kMiB);
    }

    // cap > 0 from reference context, but a large request alone exceeds budget.
    {
        ResourcePlanner planner(cfg);
        SlotRequest req;
        req.req_id = 42u;
        req.prefix_hash = "big";
        req.context_tokens = 8192u; // 2 MiB
        CHECK(planner.submit(req) == PlannerStatus::Ok);
        MemorySnapshot m;
        m.known = true;
        m.vram_total_bytes = 1ULL * kGiB;
        m.vram_free_bytes = 513ULL * kMiB; // usable = 1 MiB, cap = 1
        m.model_weights_bytes = 0u;
        PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::InsufficientMemory);
        CHECK(d.reason == "NODATA:vram-budget-exceeded");
        CHECK(!d.admitted);
        CHECK(d.admitted_ids.empty());
        CHECK(d.effective_parallel_cap == 1u);
        CHECK(d.queued_ids.size() == 1u);
        CHECK(d.queued_ids[0] == 42u);
    }

    // Invalid request submissions fail closed.
    {
        ResourcePlanner planner(cfg);
        SlotRequest bad;
        bad.req_id = 0u;
        CHECK(planner.submit(bad) == PlannerStatus::InvalidRequest);
        bad.req_id = 5u;
        bad.context_tokens = 0u;
        CHECK(planner.submit(bad) == PlannerStatus::InvalidRequest);
        bad.context_tokens = 128u;
        bad.n_loops = 9u;
        CHECK(planner.submit(bad) == PlannerStatus::InvalidRequest);
        bad.n_loops = 1u;
        CHECK(planner.submit(bad) == PlannerStatus::Ok);
        CHECK(planner.submit(bad) == PlannerStatus::DuplicateRequest);
    }
}

void test_deterministic_scheduling_prefix_priority() {
    std::printf("[TEST] deterministic_scheduling_prefix_priority\n");
    PlannerConfig cfg = tiny_config();
    cfg.max_parallel_slots = 4u;
    const KvShape shape = tiny_shape();
    MemorySnapshot m;
    m.known = true;
    m.vram_total_bytes = 1ULL * kGiB;
    m.vram_free_bytes = 1ULL * kGiB;
    m.model_weights_bytes = 0u;

    auto build = [&](bool reverse_order) {
        ResourcePlanner planner(cfg);
        std::vector<SlotRequest> reqs;
        auto add = [&](uint64_t id, const char* prefix, uint32_t prio, bool inter) {
            SlotRequest r;
            r.req_id = id;
            r.prefix_hash = prefix;
            r.context_tokens = 4096u;
            r.priority = prio;
            r.interactive = inter;
            reqs.push_back(r);
        };
        add(10u, "A", 1u, false);
        add(11u, "A", 2u, false);
        add(12u, "A", 3u, false);
        add(1u, "B", 6u, false);
        add(2u, "B", 5u, true);
        if (reverse_order) {
            std::reverse(reqs.begin(), reqs.end());
        }
        for (const auto& r : reqs) {
            CHECK(planner.submit(r) == PlannerStatus::Ok);
        }
        return planner.plan_tick(m, shape, 14u);
    };

    const PlannerDecision d1 = build(false);
    const PlannerDecision d2 = build(true);
    CHECK(d1.status == PlannerStatus::Ok);
    CHECK(d1.admitted);
    CHECK(d1.effective_parallel_cap == 4u);
    // Prefix A has count 3 > B count 2 -> A selected first; priorities desc.
    CHECK(d1.chosen_prefix_hash == "A");
    CHECK(d1.admitted_ids.size() == 4u);
    CHECK(d1.admitted_ids[0] == 12u);
    CHECK(d1.admitted_ids[1] == 11u);
    CHECK(d1.admitted_ids[2] == 10u);
    // 4th slot spills to next prefix group, highest priority first (req 1).
    CHECK(d1.admitted_ids[3] == 1u);
    CHECK(d1.queued_ids.size() == 1u);
    CHECK(d1.queued_ids[0] == 2u);
    // Insertion order must not affect decisions.
    CHECK(d1.admitted_ids == d2.admitted_ids);
    CHECK(d1.queued_ids == d2.queued_ids);
    CHECK(d1.chosen_prefix_hash == d2.chosen_prefix_hash);
    CHECK(d1.reserved_kv_bytes == d2.reserved_kv_bytes);

    // Repeat tick is identical for a fresh planner.
    ResourcePlanner p(cfg);
    SlotRequest r1;
    r1.req_id = 12u;
    r1.prefix_hash = "A";
    r1.context_tokens = 4096u;
    r1.priority = 3u;
    SlotRequest r2 = r1;
    r2.req_id = 10u;
    r2.priority = 1u;
    SlotRequest r3 = r1;
    r3.req_id = 11u;
    r3.priority = 2u;
    CHECK(p.submit(r1) == PlannerStatus::Ok);
    CHECK(p.submit(r2) == PlannerStatus::Ok);
    CHECK(p.submit(r3) == PlannerStatus::Ok);
    const PlannerDecision d3 = p.plan_tick(m, shape, 14u);
    CHECK(d3.chosen_prefix_hash == "A");
    CHECK(d3.admitted_ids.size() == 3u);
    CHECK(d3.admitted_ids[0] == 12u);
    CHECK(d3.admitted_ids[1] == 11u);
    CHECK(d3.admitted_ids[2] == 10u);

    // Equal group counts: higher max priority wins group selection.
    ResourcePlanner equal_p(cfg);
    auto push = [&](uint64_t id, const char* prefix, uint32_t prio, bool inter) {
        SlotRequest r;
        r.req_id = id;
        r.prefix_hash = prefix;
        r.context_tokens = 4096u;
        r.priority = prio;
        r.interactive = inter;
        CHECK(equal_p.submit(r) == PlannerStatus::Ok);
    };
    push(1u, "P", 2u, false);
    push(2u, "P", 2u, false);
    push(3u, "Q", 5u, false);
    push(4u, "Q", 1u, false);
    PlannerConfig cap2 = cfg;
    cap2.max_parallel_slots = 2u;
    ResourcePlanner equal2(cap2);
    auto push2 = [&](uint64_t id, const char* prefix, uint32_t prio, bool inter) {
        SlotRequest r;
        r.req_id = id;
        r.prefix_hash = prefix;
        r.context_tokens = 4096u;
        r.priority = prio;
        r.interactive = inter;
        CHECK(equal2.submit(r) == PlannerStatus::Ok);
    };
    push2(1u, "P", 2u, false);
    push2(2u, "P", 2u, false);
    push2(3u, "Q", 5u, false);
    push2(4u, "Q", 1u, false);
    const PlannerDecision de = equal2.plan_tick(m, shape, 14u);
    CHECK(de.chosen_prefix_hash == "Q");

    // Interactive tie-break when count and max priority are equal.
    ResourcePlanner inter2(cap2);
    auto push3 = [&](uint64_t id, const char* prefix, uint32_t prio, bool inter) {
        SlotRequest r;
        r.req_id = id;
        r.prefix_hash = prefix;
        r.context_tokens = 4096u;
        r.priority = prio;
        r.interactive = inter;
        CHECK(inter2.submit(r) == PlannerStatus::Ok);
    };
    push3(1u, "P", 4u, false);
    push3(2u, "P", 4u, false);
    push3(3u, "Q", 4u, true);
    push3(4u, "Q", 4u, false);
    const PlannerDecision di = inter2.plan_tick(m, shape, 14u);
    CHECK(di.chosen_prefix_hash == "Q");
}

void test_quiet_hours_gate() {
    std::printf("[TEST] quiet_hours_gate\n");
    PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();
    ResourcePlanner planner(cfg);
    SlotRequest req;
    req.req_id = 7u;
    req.prefix_hash = "Q";
    req.context_tokens = 4096u;
    CHECK(planner.submit(req) == PlannerStatus::Ok);

    MemorySnapshot m;
    m.known = true;
    m.vram_total_bytes = 1ULL * kGiB;
    m.vram_free_bytes = 1ULL * kGiB;
    m.model_weights_bytes = 0u;

    // Daytime: admitted.
    PlannerDecision d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(!d.quiet_hours);
    CHECK(d.admitted_ids.size() == 1u);

    // Quiet boundaries: [21:00, 09:00) local -> 21,23,0,8 quiet; 9,20_day open.
    const uint32_t quiet_hours[] = {21u, 23u, 0u, 8u};
    for (size_t qi = 0; qi < 4; ++qi) {
        const uint32_t h = quiet_hours[qi];
        d = planner.plan_tick(m, shape, h);
        CHECK_MSG(d.quiet_hours, "hour=" + std::to_string(h));
        CHECK(d.status == PlannerStatus::QuietHours);
        CHECK(d.reason == "NODATA:local-model-forbidden-quiet-hours");
        CHECK(!d.admitted);
        CHECK(d.effective_parallel_cap == 0u);
        CHECK(d.admitted_ids.empty());
        if (qi == 0) {
            CHECK(d.reclaimed_ids.size() == 1u);
            CHECK(!d.reclaimed_ids.empty() && d.reclaimed_ids[0] == 7u);
            CHECK(d.reclaimed_bytes == 1ULL * kMiB);
        } else {
            CHECK(d.reclaimed_ids.empty());
            CHECK(d.reclaimed_bytes == 0u);
        }
        CHECK(d.queued_ids.size() == 1u);
        CHECK(!d.quiet_override_used);
    }
    for (uint32_t h : {9u, 20u}) {
        d = planner.plan_tick(m, shape, h);
        CHECK_MSG(!d.quiet_hours, "hour=" + std::to_string(h));
        CHECK(d.status == PlannerStatus::Ok);
        CHECK(d.admitted);
    }
    const PlannerTelemetry t = planner.telemetry();
    CHECK(t.ticks_refused_quiet_hours == 4u);

    // Explicit overrides are tagged distinctly and admit in quiet hours.
    PlannerConfig force_cfg = cfg;
    force_cfg.force_allow_quiet_hours = true;
    ResourcePlanner forced(force_cfg);
    CHECK(forced.submit(req) == PlannerStatus::Ok);
    d = forced.plan_tick(m, shape, 23u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.quiet_hours);
    CHECK(d.quiet_override_used);
    CHECK(d.override_reason == "OK:sleep-window-override");

    PlannerConfig dev_cfg = cfg;
    dev_cfg.dev_mode = true;
    ResourcePlanner dev(dev_cfg);
    CHECK(dev.submit(req) == PlannerStatus::Ok);
    d = dev.plan_tick(m, shape, 23u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.quiet_hours);
    CHECK(d.quiet_override_used);
    CHECK(d.override_reason == "OK:dev-mode");

    // Invalid quiet-hours config fails closed.
    PlannerConfig bad_cfg = cfg;
    bad_cfg.quiet_start_hour = 24u;
    ResourcePlanner bad(bad_cfg);
    CHECK(!bad.config_valid());
    d = bad.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::InvalidConfig);
    CHECK(d.reason == "NODATA:invalid-config");
    CHECK(!d.admitted);
}

void test_loop_kv_guard_125() {
    std::printf("[TEST] loop_kv_guard_125\n");
    PlannerConfig cfg = tiny_config();
    // 32 layers, 8 kv heads, 128 head_dim, 16-bit -> 4096 B/layer, 128 KiB/token.
    KvShape shape;
    shape.n_layers = 32u;
    shape.n_kv_heads = 8u;
    shape.head_dim = 128u;
    shape.kv_element_bits = 16u;
    shape.max_context_tokens = 8192u;
    shape.loopable_layers = 8u;
    shape.kv_shared_policy = KvSharedPolicy::Separate;

    KvEstimate e = compute_kv_estimate(shape, 1u, cfg);
    CHECK(e.status == PlannerStatus::Ok);
    CHECK(e.base_bytes_per_token == 128ULL * kKiB);
    CHECK(e.looped_bytes_per_token == 128ULL * kKiB);
    CHECK(nearly(e.loop_ratio, 1.0));
    CHECK(e.loop_guard_ok);

    // K=2, 8 of 32 layers looped -> +25% exactly = 1.25 boundary allowed.
    e = compute_kv_estimate(shape, 2u, cfg);
    CHECK(e.status == PlannerStatus::Ok);
    CHECK(e.looped_bytes_per_token == 160ULL * kKiB);
    CHECK(nearly(e.loop_ratio, 1.25));
    CHECK(e.loop_guard_ok);
    CHECK(e.reason == "OK");

    // K=3 -> +50% exceeds 1.25 guard, fail closed.
    e = compute_kv_estimate(shape, 3u, cfg);
    CHECK(e.status == PlannerStatus::LoopKvBudgetExceeded);
    CHECK(e.reason == "NODATA:loop-kv-budget-exceeded");
    CHECK(e.looped_bytes_per_token == 192ULL * kKiB);
    CHECK(nearly(e.loop_ratio, 1.5));
    CHECK(!e.loop_guard_ok);

    // Experimental explicit gate reports distinct OK reason and flag.
    PlannerConfig exp_cfg = cfg;
    exp_cfg.allow_experimental_loop_kv = true;
    KvEstimate ex = compute_kv_estimate(shape, 3u, exp_cfg);
    CHECK(ex.status == PlannerStatus::Ok);
    CHECK(ex.reason == "OK:experimental-loop-kv");
    CHECK(ex.experimental_loop_kv);
    CHECK(!ex.loop_guard_ok);
    CHECK(nearly(ex.loop_ratio, 1.5));

    // Shared KV policy keeps ratio at 1.0 regardless of hops.
    KvShape shared = shape;
    shared.kv_shared_policy = KvSharedPolicy::Shared;
    e = compute_kv_estimate(shared, 4u, cfg);
    CHECK(e.status == PlannerStatus::Ok);
    CHECK(e.looped_bytes_per_token == e.base_bytes_per_token);
    CHECK(nearly(e.loop_ratio, 1.0));
    CHECK(e.loop_guard_ok);
    CHECK(e.experimental_loop_kv == false);

    // Planner fails closed on a loop-guard breach and admits the 1.25x case.
    MemorySnapshot m;
    m.known = true;
    m.vram_total_bytes = 8ULL * kGiB;
    m.vram_free_bytes = 8ULL * kGiB;
    m.model_weights_bytes = 1ULL * kGiB;

    ResourcePlanner bad(cfg);
    SlotRequest bad_req;
    bad_req.req_id = 1u;
    bad_req.prefix_hash = "loop";
    bad_req.context_tokens = 2048u;
    bad_req.n_loops = 3u;
    CHECK(bad.submit(bad_req) == PlannerStatus::Ok);
    PlannerDecision d = bad.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::LoopKvBudgetExceeded);
    CHECK(d.reason == "NODATA:loop-kv-budget-exceeded");
    CHECK(!d.admitted);
    CHECK(d.admitted_ids.empty());
    CHECK(d.effective_parallel_cap == 0u);
    CHECK(!d.loop_kv_guard_ok);
    CHECK(nearly(d.kv_loop_ratio, 1.5));
    CHECK(d.kv_looped_per_token_bytes == 192ULL * kKiB);
    CHECK(bad.telemetry().ticks_refused_loop_kv_guard == 1u);
    CHECK(nearly(bad.telemetry().max_loop_kv_ratio_seen, 1.5));

    ResourcePlanner ok_planner(cfg);
    SlotRequest ok_req = bad_req;
    ok_req.n_loops = 2u;
    CHECK(ok_planner.submit(ok_req) == PlannerStatus::Ok);
    d = ok_planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.admitted_ids.size() == 1u);
    CHECK(d.loop_kv_guard_ok);
    CHECK(nearly(d.kv_loop_ratio, 1.25));
    CHECK(d.reserved_kv_bytes == 160ULL * kKiB * 2048ULL);
    CHECK(d.experimental_loop_kv == false);

    // Shared policy same request with K=3 is admitted.
    ResourcePlanner shared_planner(cfg);
    SlotRequest sh_req = bad_req;
    CHECK(shared_planner.submit(sh_req) == PlannerStatus::Ok);
    d = shared_planner.plan_tick(m, shared, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(nearly(d.kv_loop_ratio, 1.0));

    // Experimental gate admits the breaching request with flag set.
    ResourcePlanner exp_planner(exp_cfg);
    CHECK(exp_planner.submit(bad_req) == PlannerStatus::Ok);
    d = exp_planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.experimental_loop_kv);
    CHECK(!d.loop_kv_guard_ok);
}

void test_telemetry_and_adaptive_tuning_hook() {
    std::printf("[TEST] telemetry_and_adaptive_tuning_hook\n");
    PlannerConfig cfg = tiny_config();
    cfg.adaptive_ema_alpha = 0.5;
    const KvShape shape = tiny_shape();
    ResourcePlanner planner(cfg);

    RuntimeSample s;
    s.known = true;
    s.usable_vram_bytes = 1000u;
    s.vram_free_bytes = 1000u;
    s.reserved_bytes = 500u;
    planner.record_runtime_sample(s);
    AdaptiveTuningState st = planner.adaptive_state();
    CHECK(st.samples == 1u);
    CHECK(nearly(st.ema_used_fraction, 0.5));
    CHECK(nearly(st.ema_pressure, 0.5));
    CHECK(!st.memory_unknown);

    s.reserved_bytes = 1000u;
    planner.record_runtime_sample(s);
    st = planner.adaptive_state();
    CHECK(st.samples == 2u);
    CHECK(nearly(st.ema_used_fraction, 0.75)); // .5*.5 + .5*1.0
    CHECK(nearly(st.ema_pressure, 0.75));
    CHECK(planner.telemetry().telemetry_samples == 2u);

    // Unknown memory sample marks state and does not corrupt EMA.
    RuntimeSample unknown;
    unknown.known = false;
    planner.record_runtime_sample(unknown);
    st = planner.adaptive_state();
    CHECK(st.memory_unknown);
    CHECK(st.samples == 2u);
    CHECK(nearly(st.ema_used_fraction, 0.75));

    // Hook fires incrementally and can suggest a lower parallel cap used by
    // the next deterministic plan tick.
    int hook_calls = 0;
    planner.set_adaptive_tuning_hook(
            [&](const RuntimeSample& sample,
                AdaptiveTuningState& state,
                PlannerConfig& c) {
                (void)sample;
                ++hook_calls;
                state.suggested_parallel_slots = 2u;
                c.quiet_start_hour = 22u; // hook-visible config tuning
            });
    RuntimeSample hsample;
    hsample.known = true;
    hsample.usable_vram_bytes = 1000u;
    hsample.reserved_bytes = 100u;
    planner.record_runtime_sample(hsample);
    CHECK(hook_calls == 1);
    st = planner.adaptive_state();
    CHECK(st.hook_invocations == 1u);
    CHECK(st.suggested_parallel_slots == 2u);
    CHECK(planner.config().quiet_start_hour == 22u);

    for (uint64_t id = 1; id <= 4; ++id) {
        SlotRequest req;
        req.req_id = id;
        req.prefix_hash = "A";
        req.context_tokens = 4096u;
        req.priority = static_cast<uint32_t>(5u - id);
        CHECK(planner.submit(req) == PlannerStatus::Ok);
    }
    MemorySnapshot m;
    m.known = true;
    m.vram_total_bytes = 1ULL * kGiB;
    m.vram_free_bytes = 1ULL * kGiB;
    m.model_weights_bytes = 0u;
    PlannerDecision d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.max_parallel_slots == 2u);
    CHECK(d.effective_parallel_cap == 2u);
    CHECK(d.admitted_ids.size() == 2u);
    CHECK(d.admitted_ids[0] == 1u);
    CHECK(d.admitted_ids[1] == 2u);
}

void test_planner_kv_shape_from_descriptor() {
    std::printf("[TEST] planner_kv_shape_from_descriptor\n");
    ArchDescriptor d = synthetic_llama();
    d.loopable_ranges = {LayerRange{8u, 16u}};
    d.hop_support = true;
    const KvShape s = kv_shape_from_descriptor(d, 8u, 0u);
    CHECK(s.n_layers == 32u);
    CHECK(s.n_kv_heads == 8u);
    CHECK(s.head_dim == 128u);
    CHECK(s.kv_element_bits == 8u);
    CHECK(s.max_context_tokens == 8192u);
    CHECK(s.loopable_layers == 8u);
    CHECK(s.kv_shared_policy == KvSharedPolicy::Separate);
    CHECK(s.hop_supported);
    const KvShape so = kv_shape_from_descriptor(d, 16u, 4096u);
    CHECK(so.max_context_tokens == 4096u);
    CHECK(so.kv_element_bits == 16u);

    PlannerConfig cfg = tiny_config();
    // q8_0 KV halves the per-token footprint (64 KiB/token -> 256 MiB/slot).
    KvEstimate e16 = compute_kv_estimate(kv_shape_from_descriptor(d, 16u), 1u, cfg);
    KvEstimate e8 = compute_kv_estimate(kv_shape_from_descriptor(d, 8u), 1u, cfg);
    CHECK(e16.status == PlannerStatus::Ok);
    CHECK(e8.status == PlannerStatus::Ok);
    CHECK(e8.base_bytes_per_token * 2ULL == e16.base_bytes_per_token);
}

} // namespace

int main() {
    test_builtin_family_probe_and_negotiation();
    test_descriptor_validation_fail_closed();
    test_unseen_model_metadata_fallback();
    test_extension_api_easy_add();
    test_descriptor_kv_shape_helper();
    test_memory_budget_and_cap_transitions();
    test_cap_transitions_reclaim_stateful();
    test_over_budget_and_typed_memory_nodata();
    test_deterministic_scheduling_prefix_priority();
    test_quiet_hours_gate();
    test_loop_kv_guard_125();
    test_telemetry_and_adaptive_tuning_hook();
    test_planner_kv_shape_from_descriptor();

    std::printf("test_dynamic_arch: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
