// Clean-room deterministic five-model fleet conformance planner (R262).
// Metadata-only composition; no model payload is opened and no throughput or
// quality number is produced. See the header for the evidence discipline.

#include "cyber_llama/fleet_conformance.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <string_view>
#include <utility>

namespace cyber_llama {
namespace fleet {
namespace {

// ---------------------------------------------------------------------------
// Small deterministic string helpers
// ---------------------------------------------------------------------------

std::string lower_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(static_cast<char>(
                std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool starts_with(const std::string & s, const char * prefix) {
    const std::string_view p(prefix);
    return s.size() >= p.size() && s.compare(0u, p.size(), p) == 0;
}

// Rewrites only the exact shorthand keys used by the catalog's stored rope
// scaling tags. Unknown tags pass through unchanged and stay typed NODATA in
// rope_context. Values and segment order are preserved.
std::string normalize_catalog_scaling_tag(const std::string & tag) {
    if (tag.empty()) {
        return tag;
    }
    std::string out;
    size_t pos = 0;
    while (pos <= tag.size()) {
        const size_t comma = tag.find(',', pos);
        const size_t end = comma == std::string::npos ? tag.size() : comma;
        std::string seg = tag.substr(pos, end - pos);
        auto rewrite = [&seg](const char * from, const char * to) {
            const std::string f = std::string(from) + "=";
            if (seg.rfind(f, 0) == 0) {
                seg = std::string(to) + "=" + seg.substr(f.size());
            }
        };
        rewrite("orig_ctx", "original_max_position");
        rewrite("ext", "extrapolation_factor");
        if (!out.empty()) {
            out.push_back(',');
        }
        out += seg;
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1u;
    }
    return out;
}

std::string strip_nodata_prefix(const std::string & reason) {
    if (starts_with(reason, "NODATA:")) {
        return reason.substr(7u);
    }
    return reason;
}

// ---------------------------------------------------------------------------
// JSON helpers (fixed output, classic locale, no whitespace)
// ---------------------------------------------------------------------------

std::string json_escape(const std::string & s) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (u < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(u >> 4u) & 0xfu]);
                    out.push_back(kHex[u & 0xfu]);
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

std::string json_str(const std::string & s) {
    return "\"" + json_escape(s) + "\"";
}

std::string json_bool(bool v) {
    return v ? "true" : "false";
}

std::string json_u32(uint32_t v) {
    return std::to_string(static_cast<unsigned long long>(v));
}

std::string json_u64(uint64_t v) {
    return std::to_string(static_cast<unsigned long long>(v));
}

std::string json_double(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o.precision(17);
    o << v;
    return o.str();
}

class JsonObject {
public:
    void add(const char * key, const std::string & raw_value) {
        if (!body_.empty()) {
            body_.push_back(',');
        }
        body_ += json_str(key);
        body_.push_back(':');
        body_ += raw_value;
    }
    void add_str(const char * key, const std::string & v) { add(key, json_str(v)); }
    void add_bool(const char * key, bool v) { add(key, json_bool(v)); }
    void add_u32(const char * key, uint32_t v) { add(key, json_u32(v)); }
    void add_u64(const char * key, uint64_t v) { add(key, json_u64(v)); }
    void add_double(const char * key, double v) { add(key, json_double(v)); }
    std::string str() const { return "{" + body_ + "}"; }

private:
    std::string body_;
};

// ---------------------------------------------------------------------------
// Typed status mapping
// ---------------------------------------------------------------------------

ConformanceStatus status_from_catalog(catalog::CatalogStatus st) {
    switch (st) {
        case catalog::CatalogStatus::Ok:
            return ConformanceStatus::Ok;
        case catalog::CatalogStatus::InvalidArgument:
        case catalog::CatalogStatus::MalformedDescriptor:
        case catalog::CatalogStatus::DuplicateRegistration:
            return ConformanceStatus::Red;
        case catalog::CatalogStatus::InsufficientMetadata:
        case catalog::CatalogStatus::UnsupportedQuantization:
        case catalog::CatalogStatus::UnknownArchitecture:
        case catalog::CatalogStatus::UnsupportedLoop:
        case catalog::CatalogStatus::UnsupportedHop:
        case catalog::CatalogStatus::MetadataConflict:
            return ConformanceStatus::NoData;
    }
    return ConformanceStatus::NoData;
}

const char * status_name(ConformanceStatus st) {
    return conformance_status_name(st);
}

// ---------------------------------------------------------------------------
// Descriptor field adapters
// ---------------------------------------------------------------------------

catalog::LayerRange loop_core_of(const catalog::ModelDescriptor & d) {
    if (!d.loopable_ranges.empty()) {
        return d.loopable_ranges.front();
    }
    return catalog::default_core_window(d.n_layer);
}

dynarch::KvSharedPolicy map_kv_sharing(catalog::KvSharing sharing) {
    switch (sharing) {
        case catalog::KvSharing::Shared: return dynarch::KvSharedPolicy::Shared;
        case catalog::KvSharing::Unshared: return dynarch::KvSharedPolicy::Separate;
        case catalog::KvSharing::LayerReused: return dynarch::KvSharedPolicy::Hybrid;
        case catalog::KvSharing::Unknown: break;
    }
    return dynarch::KvSharedPolicy::Unknown;
}

std::string quantization_token(const catalog::ModelDescriptor & d) {
    if (!d.quantization.empty()) {
        return lower_ascii(d.quantization);
    }
    return std::string();
}

// ---------------------------------------------------------------------------
// Report sealing
// ---------------------------------------------------------------------------

void redact_identity(ModelConformance & m) {
    m.arch = "NODATA:redacted";
    m.model_id = "NODATA:redacted";
    m.model_name = "NODATA:redacted";
    m.source_kind = "redacted";
}

bool identity_has_secret(const catalog::ModelDescriptor & d) {
    return model_provenance::contains_secret_material(d.arch) ||
           model_provenance::contains_secret_material(d.model_id) ||
           model_provenance::contains_secret_material(d.model_name);
}

void seal_model(ModelConformance & m) {
    m.canonical_json = model_conformance_canonical_json(m);
    m.sha256 = model_provenance::sha256_hex(m.canonical_json);
}

void recompute_counts(FleetReport & r) {
    r.ok_count = 0;
    r.nodata_count = 0;
    r.red_count = 0;
    for (const ModelConformance & m : r.models) {
        switch (m.status) {
            case ConformanceStatus::Ok: ++r.ok_count; break;
            case ConformanceStatus::NoData: ++r.nodata_count; break;
            case ConformanceStatus::Red: ++r.red_count; break;
        }
    }
}

void seal_report(FleetReport & r) {
    recompute_counts(r);
    r.canonical_json = fleet_report_canonical_json(r);
    r.sha256 = model_provenance::sha256_hex(r.canonical_json);
}

// ---------------------------------------------------------------------------
// Stages
// ---------------------------------------------------------------------------

void fill_identity(ModelConformance & m, const catalog::ModelDescriptor & d) {
    m.arch = d.arch;
    m.model_id = d.model_id;
    m.model_name = d.model_name;
    m.generic_fallback = d.generic_fallback;
}

void fill_geometry(ModelConformance & m, const catalog::ModelDescriptor & d) {
    m.n_layer = d.n_layer;
    m.d_model = d.n_embd;
    m.n_head = d.n_head;
    m.n_head_kv = d.n_head_kv;
    m.n_ctx = d.n_ctx;
    m.n_vocab = d.n_vocab;
    m.n_kv_layers = d.n_kv_layers;
    m.n_attention_layers = d.n_attention_layers;
    m.n_recurrent_layers = d.n_recurrent_layers;
    m.swa_window = d.swa_window;
    m.shared_kv_layers = d.shared_kv_layers;
    m.full_attention_interval = d.full_attention_interval;
    m.n_expert = d.n_expert;
    m.n_expert_used = d.n_expert_used;
    m.head_dim_k = d.head_dim_k;
    m.head_dim_v = d.head_dim_v;
    m.layer_kv_reuse = d.layer_kv_reuse;
    m.is_moe = catalog::is_moe(d);
    m.is_ssm = catalog::is_ssm(d);
    m.is_hybrid = catalog::is_hybrid(d);
    m.has_recurrent_state = catalog::has_recurrent_state(d);
    m.recurrent_kind = catalog::recurrent_kind_name(d.recurrent_kind);
    m.kv_sharing = catalog::kv_sharing_name(d.loop_kv_sharing);
}

// Returns false when the descriptor is unusable. descriptor_status always
// carries the catalog's own typed reason.
bool stage_descriptor(ModelConformance & m, const catalog::ModelDescriptor & d) {
    std::string reason;
    const catalog::CatalogStatus st = catalog::validate_descriptor(d, &reason);
    m.descriptor_status = st == catalog::CatalogStatus::Ok
            ? "OK"
            : reason; // typed detail, e.g. NODATA:missing-n-layer
    if (st != catalog::CatalogStatus::Ok) {
        const ConformanceStatus mapped = status_from_catalog(st);
        m.status = mapped;
        if (mapped == ConformanceStatus::Red) {
            m.reason = "RED:" + strip_nodata_prefix(reason);
        } else {
            m.reason = reason;
        }
        return false;
    }
    m.descriptor_sha256 = catalog::descriptor_sha256(d);
    m.status = ConformanceStatus::Ok;
    m.reason = "OK";
    return true;
}

void stage_loop(ModelConformance & m,
                const catalog::ModelDescriptor & d,
                const ConformanceRequest & request) {
    const catalog::LayerRange core = loop_core_of(d);
    m.loop_core_begin = core.begin;
    m.loop_core_end = core.end;
    m.max_loops = d.max_loops;

    if (!d.loop_capable) {
        m.loop_eligible = false;
        m.loop_reason = d.generic_fallback
                ? "NODATA:loop-unsupported-generic-fallback"
                : "NODATA:loop-unsupported-architecture";
        return;
    }
    if (core.empty()) {
        m.loop_eligible = false;
        m.loop_reason = "NODATA:loop-window-empty";
        return;
    }
    if (request.loops > d.max_loops) {
        m.loop_eligible = false;
        m.loop_reason = "NODATA:loop-count-exceeds-max";
        return;
    }
    std::string reason;
    const catalog::CatalogStatus st =
            catalog::validate_loop_window(d, core.begin, core.end, &reason);
    m.loop_eligible = st == catalog::CatalogStatus::Ok;
    m.loop_reason = m.loop_eligible ? "OK" : reason;
}

void stage_hop(ModelConformance & m,
               const catalog::ModelDescriptor & d,
               const ConformanceRequest & request,
               uint64_t base_kv_bytes_per_token) {
    m.hop_min_window = d.hop_min_window_layers;
    m.hop_max_window = d.hop_max_window_layers;
    m.hop_shared_kv_allowed = d.hop_shared_kv_allowed;
    m.hop_gated_kv_allowed = d.hop_gated_kv_allowed;
    m.hop_max_kv_ratio = d.hop_max_kv_ratio;

    const catalog::LayerRange core = loop_core_of(d);
    if (!d.hop_supported) {
        m.hop_eligible = false;
        m.hop_reason = d.generic_fallback
                ? "NODATA:hop-unsupported-generic-fallback"
                : "NODATA:hop-unsupported-architecture";
    } else if (core.empty()) {
        m.hop_eligible = false;
        m.hop_reason = "NODATA:hop-window-empty";
    } else {
        std::string shared_reason;
        std::string gated_reason;
        const catalog::CatalogStatus shared_st =
                catalog::validate_hop_window(d, core.begin, core.end, true, false,
                                             &shared_reason);
        const catalog::CatalogStatus gated_st =
                catalog::validate_hop_window(d, core.begin, core.end, false, true,
                                             &gated_reason);
        m.hop_eligible = shared_st == catalog::CatalogStatus::Ok &&
                         gated_st == catalog::CatalogStatus::Ok;
        if (m.hop_eligible) {
            m.hop_reason = "OK";
        } else if (shared_st != catalog::CatalogStatus::Ok) {
            m.hop_reason = shared_reason;
        } else {
            m.hop_reason = gated_reason;
        }
    }

    if (!m.hop_eligible) {
        m.hop_plan_status = "NODATA:hop-not-compiled";
        m.hop_plan_reason = m.hop_reason;
        return;
    }

    hop_compiler::ModelDescriptor hd;
    hd.name = d.model_id.empty() ? d.arch : d.model_id;
    hd.family = hop_compiler::arch_family_from_name(d.arch);
    hd.family_tag = d.arch;
    hd.n_layer = d.n_layer;
    hd.n_embd = d.n_embd;
    hd.is_ssm = m.is_ssm;
    hd.is_hybrid = m.is_hybrid;
    hd.is_moe = m.is_moe;
    hd.context_budget = d.n_ctx;
    hd.shared_kv_capable = d.hop_shared_kv_allowed;
    hd.gated_kv_capable = d.hop_gated_kv_allowed;
    if (d.final_pass_state_commit) {
        hd.state_commit_hook = hop_compiler::StateCommitHook::FinalPassOnly;
    } else if (m.has_recurrent_state) {
        hd.state_commit_hook = hop_compiler::StateCommitHook::PerPass;
    } else {
        hd.state_commit_hook = hop_compiler::StateCommitHook::Absent;
    }
    for (const catalog::LayerRange & r : d.loopable_ranges) {
        hd.loopable_windows.push_back(hop_compiler::LayerRange{r.begin, r.end});
    }

    hop_compiler::CompileRequest hreq;
    hreq.target_hops = request.hops;
    hreq.min_hops = 1u;
    hreq.max_hops = request.hops;
    hreq.required_context_tokens = request.context_tokens;
    hreq.kv_mode = request.hop_kv_mode;
    hreq.kv_max_ratio = hop_compiler::kMaxKvRatio;
    hreq.base_kv_bytes = base_kv_bytes_per_token > 0u
            ? base_kv_bytes_per_token * static_cast<uint64_t>(request.context_tokens)
            : 0u;
    if (request.hop_gated_extra_percent > 0u && hreq.base_kv_bytes > 0u) {
        hreq.gated_kv_bytes_per_hop =
                (hreq.base_kv_bytes / 100u) *
                        static_cast<uint64_t>(request.hop_gated_extra_percent) +
                ((hreq.base_kv_bytes % 100u) *
                        static_cast<uint64_t>(request.hop_gated_extra_percent)) / 100u;
    } else {
        hreq.gated_kv_bytes_per_hop = 0u;
    }
    hreq.shared_kv_bytes = 0u;
    hreq.fallback_to_single_hop = false;

    const hop_compiler::HopPlanReceipt receipt =
            hop_compiler::compile_hop_plan(hd, hreq);
    m.hop_plan_status = hop_compiler::status_reason(receipt.status);
    m.hop_plan_reason = receipt.reason;
    m.hop_plan_hops = receipt.hop_count;
    m.hop_plan_kv_ratio = receipt.kv.ratio;
    m.hop_plan_digest = receipt.digest;
}

void stage_rope(ModelConformance & m,
                const catalog::ModelDescriptor & d,
                const ConformanceRequest & request) {
    rope::CatalogRopeFields fields;
    fields.n_ctx = d.n_ctx;
    fields.rope_type = d.rope_type;
    if (d.rope_freq_base > 0.0) {
        fields.rope_freq_base = d.rope_freq_base;
    }
    if (d.rope_dim > 0u) {
        fields.rope_dim = d.rope_dim;
    }
    fields.rope_scaling = normalize_catalog_scaling_tag(d.rope_scaling);
    if (d.swa_window > 0u) {
        fields.swa_window = d.swa_window;
    }
    if (!d.swa_pattern.empty()) {
        fields.swa_pattern = d.swa_pattern;
    }
    if (d.head_dim_k > 0u) {
        fields.head_dim = d.head_dim_k;
    }

    rope::RopeDescriptor rd;
    std::string reason;
    const rope::RopeStatus st = rope::descriptor_from_catalog(fields, &rd, &reason);
    m.rope_status = std::string(rope::rope_status_reason(st));
    m.rope_reason = st == rope::RopeStatus::Ok ? "OK" : reason;
    if (st != rope::RopeStatus::Ok) {
        // Typed absence propagates; no context budget is computed from an
        // invalid descriptor.
        m.context_status = m.rope_status;
        m.context_reason = m.rope_reason;
        m.context_native = d.n_ctx;
        m.context_requested = request.context_tokens;
        return;
    }

    m.rope_dim = rd.rope_dim;
    m.rope_freq_base = rd.freq_base;
    m.rope_scaling = rope::rope_scaling_kind_name(rd.scaling.kind);

    rope::ContextBudgetRequest cbr;
    cbr.descriptor = rd;
    cbr.n_ctx_requested = request.context_tokens;
    cbr.policy = rope::ContextPolicy::ClampToNative;
    cbr.kv.n_layers = d.n_kv_layers;
    cbr.kv.n_kv_heads = d.n_head_kv;
    cbr.kv.head_dim = d.head_dim_k;
    // rope_context KvGeometry is byte-based: 4-bit KV cannot be represented
    // exactly, so it stays typed-absent instead of being rounded up.
    cbr.kv.element_bytes = request.kv_element_bits == 4u
            ? 0u
            : request.kv_element_bits / 8u;
    cbr.kv_budget_bytes = request.kv_budget_bytes;

    const rope::ContextBudget budget = rope::compute_context_budget(cbr);
    m.context_status = std::string(rope::rope_status_reason(budget.status));
    m.context_reason = budget.reason;
    m.context_native = budget.n_ctx_native;
    m.context_requested = budget.n_ctx_requested;
    m.context_admissible = budget.n_ctx_admissible;
    m.context_kv_bytes_per_token = budget.kv_bytes_per_token;
    m.context_kv_bytes_used = budget.kv_bytes_used;
}

void stage_resource(ModelConformance & m,
                    const catalog::ModelDescriptor & d,
                    const ConformanceRequest & request) {
    plan::PlannerConfig cfg;
    plan::KvShape shape;
    shape.n_layers = d.n_kv_layers;
    shape.n_kv_heads = d.n_head_kv;
    shape.head_dim = d.head_dim_k;
    shape.kv_element_bits = request.kv_element_bits;
    shape.max_context_tokens = d.n_ctx;
    const catalog::LayerRange core = loop_core_of(d);
    shape.loopable_layers = std::min<uint32_t>(core.length(), shape.n_layers);
    shape.kv_shared_policy = map_kv_sharing(d.loop_kv_sharing);
    shape.hop_supported = d.hop_supported;

    const plan::KvEstimate kv = plan::compute_kv_estimate(shape, request.loops, cfg);
    m.resource_status = std::string(plan::planner_status_reason(kv.status));
    m.resource_reason = kv.reason;
    m.kv_base_bytes_per_token = kv.base_bytes_per_token;
    m.kv_looped_bytes_per_token = kv.looped_bytes_per_token;
    m.kv_loop_ratio = kv.loop_ratio;
    m.kv_loop_guard_ok = kv.loop_guard_ok;

    if (!request.memory.known) {
        m.parallel_cap_status = "NODATA:memory-unknown";
        m.parallel_cap_reason = "NODATA:memory-unknown";
        return;
    }
    const plan::ParallelCapEstimate cap = plan::estimate_parallel_cap(
            cfg, request.memory, shape, request.context_tokens, request.loops);
    m.parallel_cap_status = std::string(plan::planner_status_reason(cap.status));
    m.parallel_cap_reason = cap.reason;
    m.parallel_cap = cap.cap;
}

void stage_arch(ModelConformance & m, const catalog::ModelDescriptor & d) {
    dynarch::ArchDescriptor ad;
    ad.name = d.model_id.empty() ? d.arch : d.model_id;
    ad.type_name = d.arch;
    ad.n_layers = d.n_layer;
    ad.d_model = d.n_embd;
    ad.n_heads = d.n_head;
    ad.n_kv_heads = d.n_head_kv;
    ad.context_length = d.n_ctx;
    ad.quantization = quantization_token(d);
    // Loop/hop claims are deliberately not forced here: this stage is the
    // architecture-family cross-check, and the fleet's loop/hop decision is
    // the catalog + hop_compiler path. max_loop_hops=1 keeps the probe from
    // rejecting a family that does not advertise loops.
    ad.max_loop_hops = 1u;
    ad.hop_support = false;

    const dynarch::ArchProbeResult probe =
            dynarch::DynamicArchRegistry::builtin().probe(ad);
    m.arch_probe_status = std::string(dynarch::arch_status_reason(probe.status));
    m.arch_family = probe.capabilities.resolved_family;
    m.arch_known_family = probe.known_family;
    m.arch_loop_supported = probe.capabilities.loop_supported;
    m.arch_hop_support = probe.capabilities.hop_support;
    m.arch_kv_shared_policy =
            dynarch::kv_shared_policy_name(probe.capabilities.kv_shared_policy);
}

void stage_registry(ModelConformance & m,
                    const catalog::ModelDescriptor & d,
                    const ConformanceRequest & request) {
    if (!request.include_registry) {
        m.registry_status = "NODATA:registry-disabled";
        m.registry_reason = "NODATA:registry-disabled";
        return;
    }
    const registry::RuntimeRequest rr = make_registry_request(d, request);
    registry::ModelRegistryRuntime runtime;
    const registry::RuntimeResult result = runtime.resolve(rr);
    const registry::ResolutionReceipt & receipt = result.receipt;
    m.registry_status = std::string(registry::runtime_status_name(receipt.status));
    m.registry_reason = receipt.reason;
    m.registry_catalog_resolved = receipt.catalog_resolved;
    m.registry_catalog_matched = receipt.catalog_matched_builtin;
    m.registry_arch_resolved = receipt.arch_resolved;
    m.registry_admitted = receipt.admitted;
    m.registry_digest = receipt.digest;
}

void stage_readonly(ModelConformance & m,
                    const catalog::ModelDescriptor & d,
                    const ConformanceRequest & request) {
    if (d.generic_fallback) {
        m.readonly.training = false;
        m.readonly.training_reason = "NODATA:generic-fallback";
        m.readonly.calibration = false;
        m.readonly.calibration_reason = "NODATA:generic-fallback";
        return;
    }
    const bool provenance_observed =
            !d.sha256.empty() && !d.source_path.empty();
    m.readonly.training = provenance_observed;
    m.readonly.training_reason = provenance_observed
            ? "OK:read-only-metadata"
            : "NODATA:provenance-unobserved";

    const bool context_ok = m.context_status == "OK";
    const uint32_t wanted =
            std::min<uint32_t>(request.context_tokens, d.n_ctx);
    const bool admissible =
            context_ok && m.context_admissible >= wanted && wanted > 0u;
    m.readonly.calibration = admissible;
    if (admissible) {
        m.readonly.calibration_reason = "OK:read-only-context-budget";
    } else if (!context_ok) {
        m.readonly.calibration_reason = m.context_status;
    } else {
        m.readonly.calibration_reason = "NODATA:requested-context-not-admissible";
    }
}

// Aggregate the core-plan status. Advisory stage NODATA stays visible in its
// own field but does not silently turn into OK.
void aggregate_status(ModelConformance & m) {
    if (m.status == ConformanceStatus::Red ||
        m.status == ConformanceStatus::NoData) {
        // Descriptor-level failure already carries a typed reason.
        return;
    }
    if (m.generic_fallback) {
        m.status = ConformanceStatus::NoData;
        m.reason = "NODATA:generic-fallback-metadata-only";
        return;
    }
    if (!m.loop_eligible) {
        m.status = ConformanceStatus::NoData;
        m.reason = m.loop_reason;
        return;
    }
    if (!m.hop_eligible || m.hop_plan_status != "OK") {
        const std::string & hop_reason =
                m.hop_reason != "OK" ? m.hop_reason : m.hop_plan_reason;
        m.status = starts_with(hop_reason, "RED:")
                ? ConformanceStatus::Red
                : ConformanceStatus::NoData;
        m.reason = hop_reason;
        return;
    }
    if (m.kv_sharing == "unknown") {
        m.status = ConformanceStatus::NoData;
        m.reason = "NODATA:kv-sharing-unknown";
        return;
    }
    if (m.resource_status != "OK") {
        m.status = starts_with(m.resource_reason, "RED:")
                ? ConformanceStatus::Red
                : ConformanceStatus::NoData;
        m.reason = m.resource_reason;
        return;
    }
    if (!m.kv_loop_guard_ok) {
        m.status = ConformanceStatus::Red;
        m.reason = "RED:loop-kv-budget-exceeded";
        return;
    }
    m.status = ConformanceStatus::Ok;
    m.reason = "OK";
}

ModelConformance evaluate_descriptor_impl(const catalog::ModelDescriptor & d,
                                          const ConformanceRequest & request) {
    ModelConformance m;
    m.source_kind = "descriptor";

    std::string request_reason;
    if (!validate_request(request, &request_reason)) {
        m.status = ConformanceStatus::Red;
        m.reason = request_reason;
        m.descriptor_status = "NODATA:not-evaluated";
        if (identity_has_secret(d)) {
            redact_identity(m);
            m.reason = "RED:secret-material";
        }
        seal_model(m);
        return m;
    }
    if (identity_has_secret(d)) {
        redact_identity(m);
        m.status = ConformanceStatus::Red;
        m.reason = "RED:secret-material";
        m.descriptor_status = "NODATA:redacted";
        seal_model(m);
        return m;
    }

    fill_identity(m, d);
    fill_geometry(m, d);

    if (!stage_descriptor(m, d)) {
        seal_model(m);
        return m;
    }

    stage_loop(m, d, request);
    stage_resource(m, d, request);
    stage_hop(m, d, request, m.kv_base_bytes_per_token);
    stage_rope(m, d, request);
    stage_arch(m, d);
    stage_registry(m, d, request);
    stage_readonly(m, d, request);
    aggregate_status(m);
    seal_model(m);
    return m;
}

ModelConformance rejected_metadata(const catalog::RawMetadata & meta,
                                   const catalog::Resolution & res) {
    ModelConformance m;
    m.source_kind = "metadata-rejected";
    m.arch = catalog::normalize_arch_token(meta.architecture);
    if (m.arch.empty()) {
        m.arch = "NODATA:missing-architecture";
    }
    m.model_id = "";
    m.model_name = "";
    m.descriptor_status = res.reason;
    const ConformanceStatus mapped = status_from_catalog(res.status);
    m.status = mapped;
    m.reason = mapped == ConformanceStatus::Red
            ? "RED:" + strip_nodata_prefix(res.reason)
            : res.reason;
    m.loop_reason = res.reason;
    m.hop_reason = res.reason;
    m.hop_plan_reason = res.reason;
    m.rope_reason = res.reason;
    m.context_reason = res.reason;
    m.resource_reason = res.reason;
    m.arch_probe_status = res.reason;
    m.registry_reason = res.reason;
    m.readonly.training_reason = res.reason;
    m.readonly.calibration_reason = res.reason;
    seal_model(m);
    return m;
}

} // namespace

// ---------------------------------------------------------------------------
// Public status helpers
// ---------------------------------------------------------------------------

const char * conformance_status_name(ConformanceStatus status) noexcept {
    switch (status) {
        case ConformanceStatus::Ok: return "ok";
        case ConformanceStatus::NoData: return "nodata";
        case ConformanceStatus::Red: return "red";
    }
    return "nodata";
}

bool conformance_status_ok(ConformanceStatus status) noexcept {
    return status == ConformanceStatus::Ok;
}

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

bool validate_request(const ConformanceRequest & request,
                      std::string * reason) {
    auto fail = [reason](const char * r) {
        if (reason != nullptr) {
            *reason = r;
        }
        return false;
    };
    if (request.context_tokens == 0u || request.context_tokens > kMaxContextTokens) {
        return fail("RED:invalid-context-tokens");
    }
    if (request.loops == 0u || request.loops > kMaxPlanHops) {
        return fail("RED:invalid-loop-count");
    }
    if (request.hops == 0u || request.hops > kMaxPlanHops) {
        return fail("RED:invalid-hop-count");
    }
    if (request.kv_element_bits != 4u && request.kv_element_bits != 8u &&
        request.kv_element_bits != 16u && request.kv_element_bits != 32u) {
        return fail("RED:invalid-kv-element-bits");
    }
    if (request.local_hour > 23u) {
        return fail("RED:invalid-local-hour");
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

std::string request_canonical_json(const ConformanceRequest & request) {
    JsonObject o;
    o.add_u32("context_tokens", request.context_tokens);
    o.add_u32("loops", request.loops);
    o.add_u32("hops", request.hops);
    o.add_u32("kv_element_bits", request.kv_element_bits);
    o.add_u64("kv_budget_bytes", request.kv_budget_bytes);
    o.add_str("hop_kv_mode", hop_compiler::kv_policy_mode_name(request.hop_kv_mode));
    o.add_u32("hop_gated_extra_percent", request.hop_gated_extra_percent);
    o.add_bool("memory_known", request.memory.known);
    o.add_u64("memory_vram_free_bytes", request.memory.vram_free_bytes);
    o.add_u64("memory_vram_total_bytes", request.memory.vram_total_bytes);
    o.add_u64("memory_model_weights_bytes", request.memory.model_weights_bytes);
    o.add_u32("local_hour", request.local_hour);
    o.add_bool("include_registry", request.include_registry);
    return o.str();
}

// ---------------------------------------------------------------------------
// Evaluation entry points
// ---------------------------------------------------------------------------

ModelConformance evaluate_descriptor(const catalog::ModelDescriptor & descriptor,
                                     const ConformanceRequest & request) {
    return evaluate_descriptor_impl(descriptor, request);
}

ModelConformance evaluate_metadata(const catalog::RawMetadata & metadata,
                                   const ConformanceRequest & request) {
    const catalog::Resolution res = catalog::resolve_metadata(metadata);
    if (res.status != catalog::CatalogStatus::Ok) {
        return rejected_metadata(metadata, res);
    }
    ModelConformance m = evaluate_descriptor_impl(res.descriptor, request);
    if (res.generic_fallback) {
        m.source_kind = "generic-fallback";
    } else if (res.matched_builtin) {
        m.source_kind = "resolved-metadata";
    } else {
        m.source_kind = "resolved-descriptor";
    }
    seal_model(m);
    return m;
}

ModelConformance evaluate_builtin(const std::string & arch_or_alias,
                                  const ConformanceRequest & request) {
    const catalog::ModelDescriptor * d = catalog::lookup_builtin(arch_or_alias);
    if (d == nullptr) {
        ModelConformance m;
        m.status = ConformanceStatus::NoData;
        m.reason = "NODATA:unknown-architecture";
        m.arch = catalog::normalize_arch_token(arch_or_alias);
        if (m.arch.empty()) {
            m.arch = "NODATA:missing-architecture";
        }
        m.source_kind = "lookup-rejected";
        m.descriptor_status = "NODATA:unknown-architecture";
        m.loop_reason = "NODATA:unknown-architecture";
        m.hop_reason = "NODATA:unknown-architecture";
        m.hop_plan_reason = "NODATA:unknown-architecture";
        m.rope_reason = "NODATA:unknown-architecture";
        m.context_reason = "NODATA:unknown-architecture";
        m.resource_reason = "NODATA:unknown-architecture";
        m.arch_probe_status = "NODATA:unknown-architecture";
        m.registry_reason = "NODATA:unknown-architecture";
        m.readonly.training_reason = "NODATA:unknown-architecture";
        m.readonly.calibration_reason = "NODATA:unknown-architecture";
        seal_model(m);
        return m;
    }
    ModelConformance m = evaluate_descriptor_impl(*d, request);
    m.source_kind = "builtin-descriptor";
    seal_model(m);
    return m;
}

FleetReport make_fleet_report(std::vector<ModelConformance> models,
                              const ConformanceRequest & request) {
    FleetReport r;
    r.context_tokens = request.context_tokens;
    r.loops = request.loops;
    r.hops = request.hops;
    r.kv_element_bits = request.kv_element_bits;
    r.kv_budget_bytes = request.kv_budget_bytes;
    r.memory_known = request.memory.known;
    r.memory_vram_free_bytes = request.memory.vram_free_bytes;
    r.memory_model_weights_bytes = request.memory.model_weights_bytes;
    r.local_hour = request.local_hour;
    r.models = std::move(models);
    for (ModelConformance & m : r.models) {
        if (!verify_model_conformance(m)) {
            seal_model(m);
        }
    }
    seal_report(r);
    return r;
}

FleetReport evaluate_fleet(const ConformanceRequest & request,
                           const catalog::ModelCatalog & catalog) {
    std::vector<ModelConformance> models;
    const std::vector<std::string> archs = catalog.canonical_archs();
    for (const std::string & arch : archs) {
        const catalog::ModelDescriptor * d = catalog.find(arch);
        if (d == nullptr) {
            continue;
        }
        ModelConformance m = evaluate_descriptor_impl(*d, request);
        m.source_kind = "builtin-descriptor";
        seal_model(m);
        models.push_back(std::move(m));
        if (models.size() >= kMaxFleetEntries) {
            break;
        }
    }
    return make_fleet_report(std::move(models), request);
}

// ---------------------------------------------------------------------------
// Canonical JSON
// ---------------------------------------------------------------------------

std::string model_conformance_canonical_json(const ModelConformance & m) {
    JsonObject o;
    o.add_str("arch", m.arch);
    o.add_str("model_id", m.model_id);
    o.add_str("model_name", m.model_name);
    o.add_str("source_kind", m.source_kind);
    o.add_str("status", status_name(m.status));
    o.add_str("reason", m.reason);
    o.add_bool("generic_fallback", m.generic_fallback);
    o.add_str("descriptor_status", m.descriptor_status);
    o.add_str("descriptor_sha256", m.descriptor_sha256);

    o.add_u32("n_layer", m.n_layer);
    o.add_u32("d_model", m.d_model);
    o.add_u32("n_head", m.n_head);
    o.add_u32("n_head_kv", m.n_head_kv);
    o.add_u32("n_ctx", m.n_ctx);
    o.add_u32("n_vocab", m.n_vocab);
    o.add_u32("n_kv_layers", m.n_kv_layers);
    o.add_u32("n_attention_layers", m.n_attention_layers);
    o.add_u32("n_recurrent_layers", m.n_recurrent_layers);
    o.add_u32("swa_window", m.swa_window);
    o.add_u32("shared_kv_layers", m.shared_kv_layers);
    o.add_u32("full_attention_interval", m.full_attention_interval);
    o.add_u32("n_expert", m.n_expert);
    o.add_u32("n_expert_used", m.n_expert_used);
    o.add_u32("head_dim_k", m.head_dim_k);
    o.add_u32("head_dim_v", m.head_dim_v);
    o.add_bool("layer_kv_reuse", m.layer_kv_reuse);
    o.add_bool("is_moe", m.is_moe);
    o.add_bool("is_ssm", m.is_ssm);
    o.add_bool("is_hybrid", m.is_hybrid);
    o.add_bool("has_recurrent_state", m.has_recurrent_state);
    o.add_str("recurrent_kind", m.recurrent_kind);
    o.add_str("kv_sharing", m.kv_sharing);

    o.add_bool("loop_eligible", m.loop_eligible);
    o.add_str("loop_reason", m.loop_reason);
    o.add_u32("loop_core_begin", m.loop_core_begin);
    o.add_u32("loop_core_end", m.loop_core_end);
    o.add_u32("max_loops", m.max_loops);

    o.add_bool("hop_eligible", m.hop_eligible);
    o.add_str("hop_reason", m.hop_reason);
    o.add_u32("hop_min_window", m.hop_min_window);
    o.add_u32("hop_max_window", m.hop_max_window);
    o.add_bool("hop_shared_kv_allowed", m.hop_shared_kv_allowed);
    o.add_bool("hop_gated_kv_allowed", m.hop_gated_kv_allowed);
    o.add_double("hop_max_kv_ratio", m.hop_max_kv_ratio);
    o.add_str("hop_plan_status", m.hop_plan_status);
    o.add_str("hop_plan_reason", m.hop_plan_reason);
    o.add_u32("hop_plan_hops", m.hop_plan_hops);
    o.add_double("hop_plan_kv_ratio", m.hop_plan_kv_ratio);
    o.add_str("hop_plan_digest", m.hop_plan_digest);

    o.add_str("rope_status", m.rope_status);
    o.add_str("rope_reason", m.rope_reason);
    o.add_u32("rope_dim", m.rope_dim);
    o.add_double("rope_freq_base", m.rope_freq_base);
    o.add_str("rope_scaling", m.rope_scaling);
    o.add_str("context_status", m.context_status);
    o.add_str("context_reason", m.context_reason);
    o.add_u32("context_native", m.context_native);
    o.add_u32("context_requested", m.context_requested);
    o.add_u32("context_admissible", m.context_admissible);
    o.add_u64("context_kv_bytes_per_token", m.context_kv_bytes_per_token);
    o.add_u64("context_kv_bytes_used", m.context_kv_bytes_used);

    o.add_str("resource_status", m.resource_status);
    o.add_str("resource_reason", m.resource_reason);
    o.add_u64("kv_base_bytes_per_token", m.kv_base_bytes_per_token);
    o.add_u64("kv_looped_bytes_per_token", m.kv_looped_bytes_per_token);
    o.add_double("kv_loop_ratio", m.kv_loop_ratio);
    o.add_bool("kv_loop_guard_ok", m.kv_loop_guard_ok);
    o.add_str("parallel_cap_status", m.parallel_cap_status);
    o.add_str("parallel_cap_reason", m.parallel_cap_reason);
    o.add_u32("parallel_cap", m.parallel_cap);

    o.add_str("arch_probe_status", m.arch_probe_status);
    o.add_str("arch_family", m.arch_family);
    o.add_bool("arch_known_family", m.arch_known_family);
    o.add_bool("arch_loop_supported", m.arch_loop_supported);
    o.add_bool("arch_hop_support", m.arch_hop_support);
    o.add_str("arch_kv_shared_policy", m.arch_kv_shared_policy);

    o.add_str("registry_status", m.registry_status);
    o.add_str("registry_reason", m.registry_reason);
    o.add_bool("registry_catalog_resolved", m.registry_catalog_resolved);
    o.add_bool("registry_catalog_matched", m.registry_catalog_matched);
    o.add_bool("registry_arch_resolved", m.registry_arch_resolved);
    o.add_bool("registry_admitted", m.registry_admitted);
    o.add_str("registry_digest", m.registry_digest);

    o.add_bool("readonly_training", m.readonly.training);
    o.add_str("readonly_training_reason", m.readonly.training_reason);
    o.add_bool("readonly_calibration", m.readonly.calibration);
    o.add_str("readonly_calibration_reason", m.readonly.calibration_reason);
    return o.str();
}

std::string model_conformance_sha256(const ModelConformance & m) {
    return model_provenance::sha256_hex(model_conformance_canonical_json(m));
}

std::string fleet_report_canonical_json(const FleetReport & r) {
    JsonObject req;
    req.add_u32("context_tokens", r.context_tokens);
    req.add_u32("loops", r.loops);
    req.add_u32("hops", r.hops);
    req.add_u32("kv_element_bits", r.kv_element_bits);
    req.add_u64("kv_budget_bytes", r.kv_budget_bytes);
    req.add_bool("memory_known", r.memory_known);
    req.add_u64("memory_vram_free_bytes", r.memory_vram_free_bytes);
    req.add_u64("memory_model_weights_bytes", r.memory_model_weights_bytes);
    req.add_u32("local_hour", r.local_hour);

    std::string models = "[";
    for (size_t i = 0; i < r.models.size(); ++i) {
        if (i > 0u) {
            models.push_back(',');
        }
        // Recompute the entry body from fields and append the sealed digest.
        std::string body = model_conformance_canonical_json(r.models[i]);
        if (!body.empty() && body.back() == '}') {
            body.pop_back();
            body += ",\"sha256\":" + json_str(r.models[i].sha256) + "}";
        }
        models += body;
    }
    models += "]";

    JsonObject counts;
    counts.add_u32("ok", r.ok_count);
    counts.add_u32("nodata", r.nodata_count);
    counts.add_u32("red", r.red_count);

    JsonObject o;
    o.add_str("schema", r.schema);
    o.add_str("evidence", r.evidence);
    o.add("request", req.str());
    o.add("models", models);
    o.add("counts", counts.str());
    return o.str();
}

std::string fleet_report_sha256(const FleetReport & r) {
    return model_provenance::sha256_hex(fleet_report_canonical_json(r));
}

bool verify_model_conformance(const ModelConformance & m) {
    if (m.sha256.empty() || m.canonical_json.empty()) {
        return false;
    }
    const std::string body = model_conformance_canonical_json(m);
    return body == m.canonical_json &&
           model_provenance::sha256_hex(body) == m.sha256;
}

bool verify_fleet_report(const FleetReport & r) {
    if (r.sha256.empty() || r.canonical_json.empty()) {
        return false;
    }
    for (const ModelConformance & m : r.models) {
        if (!verify_model_conformance(m)) {
            return false;
        }
    }
    FleetReport copy = r;
    recompute_counts(copy);
    if (copy.ok_count != r.ok_count || copy.nodata_count != r.nodata_count ||
        copy.red_count != r.red_count) {
        return false;
    }
    const std::string body = fleet_report_canonical_json(r);
    return body == r.canonical_json &&
           model_provenance::sha256_hex(body) == r.sha256;
}

// ---------------------------------------------------------------------------
// Registry seam
// ---------------------------------------------------------------------------

registry::RuntimeRequest make_registry_request(
        const catalog::ModelDescriptor & descriptor,
        const ConformanceRequest & request) {
    registry::RuntimeRequest rr;
    catalog::RawMetadata & meta = rr.metadata;
    meta.architecture = descriptor.arch;
    if (!descriptor.model_name.empty()) {
        meta.name = descriptor.model_name;
    } else if (!descriptor.model_id.empty()) {
        meta.name = descriptor.model_id;
    }
    if (!descriptor.size_label.empty()) {
        meta.size_label = descriptor.size_label;
    }
    if (descriptor.file_type >= 0) {
        meta.file_type = descriptor.file_type;
    }
    if (!descriptor.quantization.empty()) {
        meta.quantization = descriptor.quantization;
    }
    if (descriptor.n_layer > 0u) meta.n_layer = descriptor.n_layer;
    if (descriptor.n_embd > 0u) meta.n_embd = descriptor.n_embd;
    if (descriptor.n_head > 0u) meta.n_head = descriptor.n_head;
    if (descriptor.n_head_kv > 0u) meta.n_head_kv = descriptor.n_head_kv;
    if (descriptor.n_ctx > 0u) meta.n_ctx = descriptor.n_ctx;
    if (descriptor.n_vocab > 0u) meta.n_vocab = descriptor.n_vocab;
    if (!descriptor.source_path.empty()) meta.source_path = descriptor.source_path;
    if (descriptor.file_size_bytes > 0u) meta.file_size_bytes = descriptor.file_size_bytes;
    if (!descriptor.sha256.empty()) meta.sha256 = descriptor.sha256;

    rr.planner_config.max_parallel_slots = 1u;
    rr.memory = request.memory;
    rr.slot.req_id = 1u;
    rr.slot.context_tokens = request.context_tokens;
    rr.slot.priority = 1u;
    rr.policy.max_context_tokens = request.context_tokens;
    rr.policy.max_slots = 1u;
    rr.policy.loop_allowed = false;
    rr.policy.hop_allowed = false;
    rr.policy.requested_loops = 1u;
    rr.policy.requested_hops = 1u;
    rr.policy.include_hop_plan = false;
    rr.policy.allow_hop_fallback = false;
    rr.policy.local_hour = request.local_hour;
    rr.policy.kv_element_bits = request.kv_element_bits;
    return rr;
}

} // namespace fleet
} // namespace cyber_llama
