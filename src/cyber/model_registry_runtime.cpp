// Clean-room runtime model-resolution pipeline prototype (R142).
// See include/cyber_llama/model_registry_runtime.hpp for the contract.

#include "cyber_llama/model_registry_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace registry {

namespace {

std::string to_lower_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4u) & 0x0fu]);
                    out.push_back(hex[c & 0x0fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string json_bool(bool v) {
    return v ? "true" : "false";
}

std::string json_u64(uint64_t v) {
    return std::to_string(v);
}

std::string json_u32(uint32_t v) {
    return std::to_string(v);
}

std::string json_i32(int32_t v) {
    return std::to_string(v);
}

std::string json_double(double v) {
    if (!std::isfinite(v)) {
        return json_escape("NODATA:non-finite");
    }
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o.precision(17);
    o << v;
    return o.str();
}

std::string j_opt_u32(const std::optional<uint32_t> & v) {
    return v.has_value() ? json_u32(*v) : json_escape("NODATA:missing");
}

std::string j_opt_double(const std::optional<double> & v) {
    return v.has_value() ? json_double(*v) : json_escape("NODATA:missing");
}

std::string j_opt_str(const std::optional<std::string> & v) {
    return v.has_value() ? json_escape(*v) : json_escape("NODATA:missing");
}

std::string j_opt_i32(const std::optional<int32_t> & v) {
    return v.has_value() ? json_i32(*v) : json_escape("NODATA:missing");
}

uint64_t sat_mul(uint64_t a, uint64_t b) {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

bool metadata_is_empty(const catalog::RawMetadata & m) {
    if (!m.architecture.empty()) return false;
    if (!m.n_head_kv_per_layer.empty()) return false;
    return !(m.name.has_value() || m.size_label.has_value() || m.file_type.has_value() ||
             m.quantization.has_value() || m.n_layer.has_value() || m.n_embd.has_value() ||
             m.n_head.has_value() || m.n_head_kv.has_value() || m.head_dim_k.has_value() ||
             m.head_dim_v.has_value() || m.head_dim_k_swa.has_value() ||
             m.head_dim_v_swa.has_value() || m.n_ctx.has_value() || m.n_vocab.has_value() ||
             m.rope_freq_base.has_value() || m.rope_type.has_value() ||
             m.rope_dim.has_value() || m.rope_scaling.has_value() ||
             m.final_logit_softcap.has_value() || m.n_embd_per_layer.has_value() ||
             m.swa_window.has_value() || m.swa_pattern.has_value() ||
             m.shared_kv_layers.has_value() || m.full_attention_interval.has_value() ||
             m.shortconv_l_cache.has_value() || m.ssm_conv_kernel.has_value() ||
             m.ssm_group_count.has_value() || m.ssm_inner_size.has_value() ||
             m.ssm_state_size.has_value() || m.ssm_dt_rank.has_value() ||
             m.expert_count.has_value() || m.expert_used_count.has_value() ||
             m.source_path.has_value() || m.file_size_bytes.has_value() ||
             m.sha256.has_value());
}

const gguf_probe::GgufValue * find_probe_value(
        const std::vector<gguf_probe::MetadataEntry> & entries,
        const std::string & key) {
    for (const auto & e : entries) {
        if (e.key == key) return &e.value;
    }
    return nullptr;
}

std::optional<std::string> lookup_probe_string(
        const std::vector<gguf_probe::MetadataEntry> & entries,
        const std::string & key) {
    const gguf_probe::GgufValue * v = find_probe_value(entries, key);
    if (v == nullptr) return std::nullopt;
    const std::string * s = v->as_string();
    if (s == nullptr) return std::nullopt;
    return *s;
}

std::optional<uint64_t> lookup_probe_u64(
        const std::vector<gguf_probe::MetadataEntry> & entries,
        const std::string & key) {
    const gguf_probe::GgufValue * v = find_probe_value(entries, key);
    if (v == nullptr) return std::nullopt;
    uint64_t out = 0;
    if (!v->as_u64(&out)) return std::nullopt;
    return out;
}

std::optional<double> lookup_probe_f64(
        const std::vector<gguf_probe::MetadataEntry> & entries,
        const std::string & key) {
    const gguf_probe::GgufValue * v = find_probe_value(entries, key);
    if (v == nullptr) return std::nullopt;
    double out = 0.0;
    if (!v->as_f64(&out) || !std::isfinite(out)) return std::nullopt;
    return out;
}

bool checked_u32(const std::optional<uint64_t> & in, const char * field,
                 std::optional<uint32_t> & out, std::string & err) {
    out.reset();
    if (!in.has_value()) return true;
    if (*in > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        err = std::string("RED:metadata-overflow:") + field;
        return false;
    }
    out = static_cast<uint32_t>(*in);
    return true;
}

bool map_probe_to_raw(const gguf_probe::ProbeResult & probe,
                      catalog::RawMetadata & meta,
                      std::string & err) {
    const gguf_probe::CapabilityDescriptor & d = probe.descriptor;
    const auto & entries = probe.metadata;
    meta = catalog::RawMetadata{};

    if (d.architecture.has_value()) meta.architecture = *d.architecture;
    if (d.name.has_value()) meta.name = *d.name;
    if (d.file_type.has_value()) {
        if (*d.file_type > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            err = "RED:metadata-overflow:file-type";
            return false;
        }
        meta.file_type = static_cast<int32_t>(*d.file_type);
    }
    if (d.quantization.has_value()) meta.quantization = *d.quantization;

    std::optional<uint32_t> u32;
    if (!checked_u32(d.block_count, "block-count", u32, err)) return false;
    if (u32.has_value()) meta.n_layer = *u32;
    if (!checked_u32(d.embedding_length, "embedding-length", u32, err)) return false;
    if (u32.has_value()) meta.n_embd = *u32;
    if (!checked_u32(d.head_count, "head-count", u32, err)) return false;
    if (u32.has_value()) meta.n_head = *u32;
    if (!checked_u32(d.head_count_kv, "head-count-kv", u32, err)) return false;
    if (u32.has_value()) meta.n_head_kv = *u32;
    if (d.head_count_kv_per_layer.has_value()) {
        std::vector<uint32_t> per_layer;
        per_layer.reserve(d.head_count_kv_per_layer->size());
        for (uint64_t v : *d.head_count_kv_per_layer) {
            if (v > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                err = "RED:metadata-overflow:head-count-kv-per-layer";
                return false;
            }
            per_layer.push_back(static_cast<uint32_t>(v));
        }
        meta.n_head_kv_per_layer = std::move(per_layer);
    }
    if (!checked_u32(d.head_dim_k, "head-dim-k", u32, err)) return false;
    if (u32.has_value()) meta.head_dim_k = *u32;
    if (!checked_u32(d.head_dim_v, "head-dim-v", u32, err)) return false;
    if (u32.has_value()) meta.head_dim_v = *u32;
    if (!checked_u32(d.context_length, "context-length", u32, err)) return false;
    if (u32.has_value()) meta.n_ctx = *u32;
    if (!checked_u32(d.vocab_size, "vocab-size", u32, err)) return false;
    if (u32.has_value()) meta.n_vocab = *u32;
    if (!checked_u32(d.sliding_window, "sliding-window", u32, err)) return false;
    if (u32.has_value()) meta.swa_window = *u32;
    if (!checked_u32(d.rope_dimension_count, "rope-dim", u32, err)) return false;
    if (u32.has_value()) meta.rope_dim = *u32;
    if (d.rope_freq_base.has_value()) meta.rope_freq_base = *d.rope_freq_base;
    if (!checked_u32(d.expert_count, "expert-count", u32, err)) return false;
    if (u32.has_value()) meta.expert_count = *u32;
    if (!checked_u32(d.expert_used_count, "expert-used-count", u32, err)) return false;
    if (u32.has_value()) meta.expert_used_count = *u32;
    if (!checked_u32(d.ssm_conv_kernel, "ssm-conv-kernel", u32, err)) return false;
    if (u32.has_value()) meta.ssm_conv_kernel = *u32;
    if (!checked_u32(d.ssm_group_count, "ssm-group-count", u32, err)) return false;
    if (u32.has_value()) meta.ssm_group_count = *u32;
    if (!checked_u32(d.ssm_inner_size, "ssm-inner-size", u32, err)) return false;
    if (u32.has_value()) meta.ssm_inner_size = *u32;
    if (!checked_u32(d.ssm_state_size, "ssm-state-size", u32, err)) return false;
    if (u32.has_value()) meta.ssm_state_size = *u32;
    if (!checked_u32(d.ssm_dt_rank, "ssm-dt-rank", u32, err)) return false;
    if (u32.has_value()) meta.ssm_dt_rank = *u32;

    const std::string prefix = meta.architecture.empty() ? std::string() : meta.architecture + ".";

    if (auto s = lookup_probe_string(entries, "general.size_label")) meta.size_label = *s;
    if (!prefix.empty()) {
        if (auto s = lookup_probe_string(entries, prefix + "attention.sliding_window_pattern"))
            meta.swa_pattern = *s;
        if (auto s = lookup_probe_string(entries, prefix + "rope.scaling.type"))
            meta.rope_scaling = *s;
        if (auto u = lookup_probe_u64(entries, prefix + "attention.key_length_swa")) {
            if (!checked_u32(*u, "head-dim-k-swa", u32, err)) return false;
            if (u32.has_value()) meta.head_dim_k_swa = *u32;
        }
        if (auto u = lookup_probe_u64(entries, prefix + "attention.value_length_swa")) {
            if (!checked_u32(*u, "head-dim-v-swa", u32, err)) return false;
            if (u32.has_value()) meta.head_dim_v_swa = *u32;
        }
        std::optional<uint64_t> shared;
        if (auto u = lookup_probe_u64(entries, prefix + "attention.shared_kv_layers")) shared = *u;
        if (!shared.has_value()) {
            if (auto u = lookup_probe_u64(entries, "attention.shared_kv_layers")) shared = *u;
        }
        if (!shared.has_value()) {
            if (auto u = lookup_probe_u64(entries, prefix + "shared_kv_layers")) shared = *u;
        }
        if (shared.has_value()) {
            if (!checked_u32(*shared, "shared-kv-layers", u32, err)) return false;
            if (u32.has_value()) meta.shared_kv_layers = *u32;
        }
        std::optional<uint64_t> fai;
        if (auto u = lookup_probe_u64(entries, prefix + "full_attention_interval")) fai = *u;
        if (!fai.has_value()) {
            if (auto u = lookup_probe_u64(entries, "qwen35.full_attention_interval")) fai = *u;
        }
        if (fai.has_value()) {
            if (!checked_u32(*fai, "full-attention-interval", u32, err)) return false;
            if (u32.has_value()) meta.full_attention_interval = *u32;
        }
        if (auto u = lookup_probe_u64(entries, prefix + "shortconv.l_cache")) {
            if (!checked_u32(*u, "shortconv-l-cache", u32, err)) return false;
            if (u32.has_value()) meta.shortconv_l_cache = *u32;
        }
        if (auto u = lookup_probe_u64(entries, prefix + "embedding_length_per_layer_input")) {
            if (!checked_u32(*u, "n-embd-per-layer", u32, err)) return false;
            if (u32.has_value()) meta.n_embd_per_layer = *u32;
        }
        if (auto f = lookup_probe_f64(entries, prefix + "final_logit_softcapping")) {
            meta.final_logit_softcap = *f;
        }
    }

    meta.source_path = probe.source_path;
    meta.file_size_bytes = probe.file_size_bytes;
    err.clear();
    return true;
}

std::string raw_metadata_canonical_json(const catalog::RawMetadata & m) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{";
    o << "\"architecture\":" << json_escape(m.architecture);
    o << ",\"name\":" << j_opt_str(m.name);
    o << ",\"size_label\":" << j_opt_str(m.size_label);
    o << ",\"file_type\":" << j_opt_i32(m.file_type);
    o << ",\"quantization\":" << j_opt_str(m.quantization);
    o << ",\"n_layer\":" << j_opt_u32(m.n_layer);
    o << ",\"n_embd\":" << j_opt_u32(m.n_embd);
    o << ",\"n_head\":" << j_opt_u32(m.n_head);
    o << ",\"n_head_kv\":" << j_opt_u32(m.n_head_kv);
    o << ",\"n_head_kv_per_layer\":[";
    for (size_t i = 0; i < m.n_head_kv_per_layer.size(); ++i) {
        if (i > 0u) o << ",";
        o << m.n_head_kv_per_layer[i];
    }
    o << "]";
    o << ",\"head_dim_k\":" << j_opt_u32(m.head_dim_k);
    o << ",\"head_dim_v\":" << j_opt_u32(m.head_dim_v);
    o << ",\"head_dim_k_swa\":" << j_opt_u32(m.head_dim_k_swa);
    o << ",\"head_dim_v_swa\":" << j_opt_u32(m.head_dim_v_swa);
    o << ",\"n_ctx\":" << j_opt_u32(m.n_ctx);
    o << ",\"n_vocab\":" << j_opt_u32(m.n_vocab);
    o << ",\"rope_freq_base\":" << j_opt_double(m.rope_freq_base);
    o << ",\"rope_type\":" << j_opt_str(m.rope_type);
    o << ",\"rope_dim\":" << j_opt_u32(m.rope_dim);
    o << ",\"rope_scaling\":" << j_opt_str(m.rope_scaling);
    o << ",\"final_logit_softcap\":" << j_opt_double(m.final_logit_softcap);
    o << ",\"n_embd_per_layer\":" << j_opt_u32(m.n_embd_per_layer);
    o << ",\"swa_window\":" << j_opt_u32(m.swa_window);
    o << ",\"swa_pattern\":" << j_opt_str(m.swa_pattern);
    o << ",\"shared_kv_layers\":" << j_opt_u32(m.shared_kv_layers);
    o << ",\"full_attention_interval\":" << j_opt_u32(m.full_attention_interval);
    o << ",\"shortconv_l_cache\":" << j_opt_u32(m.shortconv_l_cache);
    o << ",\"ssm_conv_kernel\":" << j_opt_u32(m.ssm_conv_kernel);
    o << ",\"ssm_group_count\":" << j_opt_u32(m.ssm_group_count);
    o << ",\"ssm_inner_size\":" << j_opt_u32(m.ssm_inner_size);
    o << ",\"ssm_state_size\":" << j_opt_u32(m.ssm_state_size);
    o << ",\"ssm_dt_rank\":" << j_opt_u32(m.ssm_dt_rank);
    o << ",\"expert_count\":" << j_opt_u32(m.expert_count);
    o << ",\"expert_used_count\":" << j_opt_u32(m.expert_used_count);
    o << ",\"source_path\":" << j_opt_str(m.source_path);
    if (m.file_size_bytes.has_value()) {
        o << ",\"file_size_bytes\":" << json_u64(*m.file_size_bytes);
    } else {
        o << ",\"file_size_bytes\":" << json_escape("NODATA:missing");
    }
    o << ",\"sha256\":" << j_opt_str(m.sha256);
    o << "}";
    return o.str();
}

std::string raw_metadata_sha256(const catalog::RawMetadata & m) {
    return catalog::sha256_hex(raw_metadata_canonical_json(m));
}

bool is_sha256_hex(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

std::string typed_or(const std::string & value, const char * missing) {
    return value.empty() ? std::string(missing) : value;
}

void finalize_receipt(ResolutionReceipt & r) {
    r.canonical_json = canonical_json_for(r);
    r.digest = sha256_hex(r.canonical_json);
}

} // namespace

const char * runtime_status_name(RuntimeStatus status) noexcept {
    switch (status) {
        case RuntimeStatus::Ok: return "ok";
        case RuntimeStatus::InvalidRequest: return "invalid-request";
        case RuntimeStatus::ProbeRejected: return "probe-rejected";
        case RuntimeStatus::CatalogRejected: return "catalog-rejected";
        case RuntimeStatus::PolicyRejected: return "policy-rejected";
        case RuntimeStatus::ArchRejected: return "arch-rejected";
        case RuntimeStatus::ResourceRejected: return "resource-rejected";
        case RuntimeStatus::HopRejected: return "hop-rejected";
    }
    return "unknown";
}

const char * cache_disposition_name(CacheDisposition disposition) noexcept {
    switch (disposition) {
        case CacheDisposition::Miss: return "miss";
        case CacheDisposition::Hit: return "hit";
        case CacheDisposition::StaleInvalidated: return "stale-invalidated";
    }
    return "unknown";
}

std::string sha256_hex(const std::string & data) {
    return catalog::sha256_hex(data);
}

std::string canonical_json_for(const ResolutionReceipt & r) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{";
    o << "\"schema\":\"cyber_llama.model_registry_runtime.v1\"";
    o << ",\"status\":" << json_escape(runtime_status_name(r.status));
    o << ",\"reason\":" << json_escape(r.reason);

    o << ",\"source\":{";
    o << "\"kind\":" << json_escape(r.source_kind);
    o << ",\"path\":" << json_escape(typed_or(r.source_path, "NODATA:absent"));
    o << ",\"probe_performed\":" << json_bool(r.probe_performed);
    o << ",\"probe_bytes_consumed\":" << json_u64(r.probe_bytes_consumed);
    o << ",\"file_size_bytes\":" << json_u64(r.file_size_bytes);
    o << ",\"probe_descriptor_sha256\":"
      << json_escape(typed_or(r.probe_descriptor_sha256, "NODATA:not-probed"));
    o << ",\"metadata_sha256\":"
      << json_escape(typed_or(r.metadata_sha256, "NODATA:missing"));
    o << "}";

    o << ",\"catalog\":{";
    o << "\"resolved\":" << json_bool(r.catalog_resolved);
    o << ",\"matched_builtin\":" << json_bool(r.catalog_matched_builtin);
    o << ",\"generic_fallback\":" << json_bool(r.catalog_generic_fallback);
    o << ",\"descriptor_sha256\":"
      << json_escape(typed_or(r.descriptor_sha256, "NODATA:not-resolved"));
    o << ",\"descriptor\":";
    if (r.catalog_resolved) {
        o << catalog::descriptor_canonical_json(r.catalog_descriptor);
    } else {
        o << json_escape("NODATA:not-resolved");
    }
    o << "}";

    o << ",\"arch\":{";
    o << "\"resolved\":" << json_bool(r.arch_resolved);
    o << ",\"name\":" << json_escape(typed_or(r.arch_name, "NODATA:not-resolved"));
    o << ",\"type_name\":" << json_escape(typed_or(r.arch_type_name, "NODATA:not-resolved"));
    o << ",\"family\":" << json_escape(typed_or(r.arch_family, "NODATA:not-resolved"));
    o << ",\"known_family\":" << json_bool(r.arch_known_family);
    o << ",\"generic_fallback\":" << json_bool(r.arch_generic_fallback);
    o << ",\"loopable_layers\":" << json_u32(r.arch_loopable_layers);
    o << ",\"loop_supported\":" << json_bool(r.arch_loop_supported);
    o << ",\"hop_support\":" << json_bool(r.arch_hop_support);
    o << ",\"kv_shared_policy\":" << json_escape(r.arch_kv_shared_policy);
    o << ",\"effective_context\":" << json_u32(r.effective_context);
    o << ",\"effective_loops\":" << json_u32(r.effective_loops);
    o << "}";

    o << ",\"policy\":{";
    o << "\"max_context_tokens\":" << json_u32(r.max_context_tokens);
    o << ",\"max_slots\":" << json_u32(r.max_slots);
    o << ",\"loop_allowed\":" << json_bool(r.loop_allowed);
    o << ",\"hop_allowed\":" << json_bool(r.hop_allowed);
    o << ",\"local_hour\":" << json_u32(r.local_hour);
    o << ",\"quiet_hours\":" << json_bool(r.quiet_hours);
    o << ",\"quiet_override_used\":" << json_bool(r.quiet_override_used);
    o << ",\"quiet_override_reason\":"
      << json_escape(typed_or(r.quiet_override_reason, "NODATA:not-overridden"));
    o << "}";

    o << ",\"resource\":{";
    o << "\"planned\":" << json_bool(r.resource_planned);
    o << ",\"admitted\":" << json_bool(r.admitted);
    o << ",\"admission_reason\":"
      << json_escape(typed_or(r.admission_reason, "NODATA:not-planned"));
    o << ",\"parallel_cap\":" << json_u32(r.parallel_cap);
    o << ",\"vram_free_bytes\":" << json_u64(r.vram_free_bytes);
    o << ",\"model_weights_bytes\":" << json_u64(r.model_weights_bytes);
    o << ",\"usable_vram_bytes\":" << json_u64(r.usable_vram_bytes);
    o << ",\"available_for_kv_bytes\":" << json_u64(r.available_for_kv_bytes);
    o << ",\"kv_base_per_token_bytes\":" << json_u64(r.kv_base_per_token_bytes);
    o << ",\"kv_looped_per_token_bytes\":" << json_u64(r.kv_looped_per_token_bytes);
    o << ",\"kv_loop_ratio\":" << json_double(r.kv_loop_ratio);
    o << ",\"loop_kv_guard_ok\":" << json_bool(r.loop_kv_guard_ok);
    o << "}";

    o << ",\"hop\":{";
    o << "\"requested\":" << json_bool(r.hop_requested);
    o << ",\"has_plan\":" << json_bool(r.has_hop_plan);
    o << ",\"plan\":";
    if (r.has_hop_plan) {
        if (!r.hop_plan.canonical_json.empty()) {
            o << r.hop_plan.canonical_json;
        } else {
            o << json_escape(r.hop_plan.reason);
        }
    } else {
        o << json_escape("NODATA:not-requested");
    }
    o << "}";
    o << "}";
    return o.str();
}

bool verify_receipt(const ResolutionReceipt & receipt) {
    if (!is_sha256_hex(receipt.digest)) return false;
    if (canonical_json_for(receipt) != receipt.canonical_json) return false;
    if (sha256_hex(receipt.canonical_json) != receipt.digest) return false;
    if (receipt.has_hop_plan && !hop_compiler::verify_receipt(receipt.hop_plan)) {
        return false;
    }
    return true;
}

ModelRegistryRuntime::ModelRegistryRuntime(
        const catalog::ModelCatalog & catalog,
        const dynarch::DynamicArchRegistry & arch_registry,
        RuntimeResolverOptions options)
    : catalog_(catalog), arch_registry_(arch_registry), options_(options) {}

std::string ModelRegistryRuntime::effective_request_fingerprint(
        const RuntimeRequest & request,
        const plan::PlannerConfig & cfg,
        uint32_t effective_context,
        uint32_t effective_loops) const {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o.precision(17);
    o << "cyber_llama.model_registry_runtime.request.v1\n";
    o << "policy.max_context_tokens=" << request.policy.max_context_tokens << "\n";
    o << "policy.max_slots=" << request.policy.max_slots << "\n";
    o << "policy.loop_allowed=" << (request.policy.loop_allowed ? 1 : 0) << "\n";
    o << "policy.hop_allowed=" << (request.policy.hop_allowed ? 1 : 0) << "\n";
    o << "policy.requested_loops=" << request.policy.requested_loops << "\n";
    o << "policy.requested_hops=" << request.policy.requested_hops << "\n";
    o << "policy.include_hop_plan=" << (request.policy.include_hop_plan ? 1 : 0) << "\n";
    o << "policy.allow_hop_fallback=" << (request.policy.allow_hop_fallback ? 1 : 0) << "\n";
    o << "policy.allow_quiet_hours=" << (request.policy.allow_quiet_hours ? 1 : 0) << "\n";
    o << "policy.dev_mode=" << (request.policy.dev_mode ? 1 : 0) << "\n";
    o << "policy.local_hour=" << request.policy.local_hour << "\n";
    o << "policy.kv_element_bits=" << request.policy.kv_element_bits << "\n";
    o << "cfg.max_parallel_slots=" << cfg.max_parallel_slots << "\n";
    o << "cfg.vram_usable_fraction=" << cfg.vram_usable_fraction << "\n";
    o << "cfg.vram_headroom_bytes=" << cfg.vram_headroom_bytes << "\n";
    o << "cfg.compute_scratch_bytes_per_slot=" << cfg.compute_scratch_bytes_per_slot << "\n";
    o << "cfg.reference_context_tokens=" << cfg.reference_context_tokens << "\n";
    o << "cfg.reference_loops=" << cfg.reference_loops << "\n";
    o << "cfg.quiet_start_hour=" << cfg.quiet_start_hour << "\n";
    o << "cfg.quiet_end_hour=" << cfg.quiet_end_hour << "\n";
    o << "cfg.force_allow_quiet_hours=" << (cfg.force_allow_quiet_hours ? 1 : 0) << "\n";
    o << "cfg.dev_mode=" << (cfg.dev_mode ? 1 : 0) << "\n";
    o << "cfg.max_loop_kv_ratio=" << cfg.max_loop_kv_ratio << "\n";
    o << "cfg.allow_experimental_loop_kv=" << (cfg.allow_experimental_loop_kv ? 1 : 0) << "\n";
    o << "cfg.adaptive_ema_alpha=" << cfg.adaptive_ema_alpha << "\n";
    o << "memory.known=" << (request.memory.known ? 1 : 0) << "\n";
    o << "memory.vram_free_bytes=" << request.memory.vram_free_bytes << "\n";
    o << "memory.vram_total_bytes=" << request.memory.vram_total_bytes << "\n";
    o << "memory.model_weights_bytes=" << request.memory.model_weights_bytes << "\n";
    o << "slot.req_id=" << request.slot.req_id << "\n";
    o << "slot.prefix_hash=" << request.slot.prefix_hash << "\n";
    o << "slot.priority=" << request.slot.priority << "\n";
    o << "slot.interactive=" << (request.slot.interactive ? 1 : 0) << "\n";
    o << "effective_context=" << effective_context << "\n";
    o << "effective_loops=" << effective_loops << "\n";
    return sha256_hex(o.str());
}

RuntimeResult ModelRegistryRuntime::resolve(const RuntimeRequest & request) {
    ResolutionReceipt rec;
    rec.max_context_tokens = request.policy.max_context_tokens;
    rec.max_slots = request.policy.max_slots;
    rec.loop_allowed = request.policy.loop_allowed;
    rec.hop_allowed = request.policy.hop_allowed;
    rec.local_hour = request.policy.local_hour;
    rec.vram_free_bytes = request.memory.vram_free_bytes;
    rec.model_weights_bytes = request.memory.model_weights_bytes;

    CacheDisposition disp = CacheDisposition::Miss;
    auto reject = [&](RuntimeStatus st, const std::string & reason) -> RuntimeResult {
        rec.status = st;
        rec.reason = reason;
        if (rec.reason.rfind("NODATA:", 0) != 0 && rec.reason.rfind("RED:", 0) != 0) {
            rec.reason = std::string("NODATA:") +
                         (rec.reason.empty() ? runtime_status_name(st) : rec.reason);
        }
        finalize_receipt(rec);
        RuntimeResult out;
        out.receipt = rec;
        out.cache = disp;
        return out;
    };

    // 1. Basic source/policy validation.
    const bool has_path = !request.gguf_path.empty();
    const bool has_explicit = !metadata_is_empty(request.metadata);
    if (has_path && has_explicit) {
        rec.source_kind = "conflicting";
        return reject(RuntimeStatus::InvalidRequest, "RED:conflicting-input");
    }
    if (!has_path && !has_explicit) {
        return reject(RuntimeStatus::InvalidRequest, "NODATA:no-model-input");
    }
    if (has_path) {
        rec.source_kind = "gguf-path";
        rec.source_path = request.gguf_path;
    } else {
        rec.source_kind = "explicit-metadata";
        rec.source_path = request.metadata.source_path.value_or("");
    }

    if (request.policy.local_hour >= 24u) {
        return reject(RuntimeStatus::InvalidRequest, "RED:invalid-policy:local-hour");
    }
    if (request.policy.max_slots == 0u || request.policy.max_slots > 8u) {
        return reject(RuntimeStatus::InvalidRequest, "RED:invalid-policy:max-slots");
    }
    if (request.policy.requested_loops == 0u || request.policy.requested_loops > 8u) {
        return reject(RuntimeStatus::InvalidRequest, "RED:invalid-policy:requested-loops");
    }
    if (request.policy.requested_hops == 0u || request.policy.requested_hops > 8u) {
        return reject(RuntimeStatus::InvalidRequest, "RED:invalid-policy:requested-hops");
    }
    if (request.policy.kv_element_bits != 4u && request.policy.kv_element_bits != 8u &&
        request.policy.kv_element_bits != 16u && request.policy.kv_element_bits != 32u) {
        return reject(RuntimeStatus::InvalidRequest, "RED:invalid-policy:kv-element-bits");
    }
    if (request.policy.requested_loops > 1u && !request.policy.loop_allowed) {
        return reject(RuntimeStatus::PolicyRejected, "NODATA:loop-not-allowed-by-policy");
    }
    if (request.policy.requested_hops > 1u && !request.policy.hop_allowed) {
        return reject(RuntimeStatus::PolicyRejected, "NODATA:hop-not-allowed-by-policy");
    }

    // 2. Metadata acquisition: bounded file probe or explicit metadata.
    catalog::RawMetadata meta;
    if (has_path) {
        gguf_probe::ProbeResult pr =
                gguf_probe::probe_file(request.gguf_path, request.probe_limits);
        rec.probe_bytes_consumed = pr.bytes_consumed;
        rec.file_size_bytes = pr.file_size_bytes;
        if (pr.status != gguf_probe::ProbeStatus::Ok) {
            return reject(RuntimeStatus::ProbeRejected, pr.reason);
        }
        rec.probe_performed = true;
        rec.probe_descriptor_sha256 =
                gguf_probe::descriptor_sha256(pr.descriptor);
        std::string map_err;
        if (!map_probe_to_raw(pr, meta, map_err)) {
            return reject(RuntimeStatus::ProbeRejected, map_err);
        }
    } else {
        meta = request.metadata;
    }
    rec.metadata_sha256 = raw_metadata_sha256(meta);

    // 3. Catalog resolve + validate (+ conservative generic fallback).
    catalog::Resolution cres = catalog_.resolve_metadata(meta);
    if (cres.status != catalog::CatalogStatus::Ok) {
        return reject(RuntimeStatus::CatalogRejected, cres.reason);
    }
    std::string vreason;
    if (catalog::validate_descriptor(cres.descriptor, &vreason) !=
        catalog::CatalogStatus::Ok) {
        return reject(RuntimeStatus::CatalogRejected, vreason);
    }
    rec.catalog_resolved = true;
    rec.catalog_matched_builtin = cres.matched_builtin;
    rec.catalog_generic_fallback = cres.generic_fallback;
    rec.catalog_descriptor = cres.descriptor;
    rec.descriptor_sha256 = catalog::descriptor_sha256(cres.descriptor);

    const catalog::ModelDescriptor & cd = rec.catalog_descriptor;

    // 4. Policy checks against the resolved descriptor.
    const uint32_t effective_context =
            request.policy.max_context_tokens == 0u
                    ? cd.n_ctx
                    : request.policy.max_context_tokens;
    if (effective_context == 0u) {
        return reject(RuntimeStatus::PolicyRejected, "NODATA:missing-context");
    }
    if (effective_context > cd.n_ctx) {
        return reject(RuntimeStatus::PolicyRejected, "NODATA:unsupported-context");
    }
    if (request.policy.requested_loops > 1u) {
        if (!cd.loop_capable) {
            return reject(RuntimeStatus::PolicyRejected, "NODATA:loop-unsupported-arch");
        }
        if (request.policy.requested_loops > cd.max_loops) {
            return reject(RuntimeStatus::PolicyRejected, "NODATA:unsupported-loop");
        }
    }
    if (request.policy.requested_hops > 1u && !cd.hop_supported) {
        return reject(RuntimeStatus::PolicyRejected, "NODATA:hop-unsupported-arch");
    }
    const uint32_t effective_loops =
            std::max(request.policy.requested_loops, request.policy.requested_hops);
    rec.effective_context = effective_context;
    rec.effective_loops = effective_loops;
    const bool hop_requested =
            request.policy.requested_hops > 1u || request.policy.include_hop_plan;
    rec.hop_requested = hop_requested;

    // 5. Effective planner config + cache lookup by descriptor hash.
    plan::PlannerConfig cfg = request.planner_config;
    cfg.max_parallel_slots =
            std::min(cfg.max_parallel_slots, request.policy.max_slots);
    cfg.force_allow_quiet_hours =
            cfg.force_allow_quiet_hours || request.policy.allow_quiet_hours;
    cfg.dev_mode = cfg.dev_mode || request.policy.dev_mode;
    cfg.reference_context_tokens = effective_context;
    cfg.reference_loops = effective_loops;

    const std::string request_fp =
            effective_request_fingerprint(request, cfg, effective_context, effective_loops);

    if (options_.enable_cache) {
        auto it = cache_.find(rec.descriptor_sha256);
        if (it != cache_.end()) {
            CacheEntry & e = it->second;
            const bool stale =
                    (e.request_fingerprint != request_fp) ||
                    (e.source_path != rec.source_path) ||
                    (e.file_size_bytes != rec.file_size_bytes) ||
                    (e.descriptor_hash != rec.descriptor_sha256);
            if (!stale) {
                ++stats_.hits;
                RuntimeResult out;
                out.receipt = e.receipt;
                out.cache = CacheDisposition::Hit;
                return out;
            }
            cache_.erase(it);
            ++stats_.stale_invalidations;
            disp = CacheDisposition::StaleInvalidated;
        } else {
            ++stats_.misses;
        }
    }

    // 6. Dynamic architecture descriptor + negotiation.
    std::map<std::string, std::string> amap;
    const std::string arch_name =
            !cd.model_name.empty() ? cd.model_name
                                   : (!cd.model_id.empty() ? cd.model_id : cd.arch);
    amap["general.architecture"] = cd.arch;
    amap["general.name"] = arch_name;
    const std::string ap = cd.arch + ".";
    amap[ap + "block_count"] = std::to_string(cd.n_layer);
    amap[ap + "embedding_length"] = std::to_string(cd.n_embd);
    amap[ap + "attention.head_count"] = std::to_string(cd.n_head);
    amap[ap + "attention.head_count_kv"] = std::to_string(cd.n_head_kv);
    amap[ap + "context_length"] = std::to_string(cd.n_ctx);
    amap["cyber.quantization"] = to_lower_ascii(cd.quantization);
    amap["cyber.supported_quantizations"] =
            "f16,q8_0,q4_0,q4_k_m,q5_k_m,iq4_xs," + to_lower_ascii(cd.quantization);
    if (request.policy.requested_loops > 1u || request.policy.requested_hops > 1u) {
        if (!cd.loopable_ranges.empty()) {
            std::string ranges;
            for (size_t i = 0; i < cd.loopable_ranges.size(); ++i) {
                if (i > 0u) ranges += ",";
                ranges += std::to_string(cd.loopable_ranges[i].begin) + "-" +
                          std::to_string(cd.loopable_ranges[i].end);
            }
            amap["cyber.loopable_ranges"] = ranges;
        }
        if (cd.hop_supported) amap["cyber.hop_support"] = "true";
        const uint32_t max_hops =
                std::min<uint32_t>(cd.max_loops, dynarch::kMaxLoopHops);
        amap["cyber.max_loop_hops"] = std::to_string(max_hops);
        if (cd.loop_kv_sharing == catalog::KvSharing::Shared) {
            amap["cyber.kv_shared_policy"] = "shared";
        } else if (cd.loop_kv_sharing == catalog::KvSharing::Unshared) {
            amap["cyber.kv_shared_policy"] = "separate";
        } else if (cd.loop_kv_sharing == catalog::KvSharing::LayerReused) {
            amap["cyber.kv_shared_policy"] = "hybrid";
        }
    }

    dynarch::ArchStatus ast = dynarch::ArchStatus::Ok;
    std::string areason;
    dynarch::ArchDescriptor adesc =
            dynarch::descriptor_from_metadata(amap, arch_name, &ast, &areason);
    if (ast != dynarch::ArchStatus::Ok) {
        return reject(RuntimeStatus::ArchRejected, areason);
    }
    dynarch::CapabilityRequest creq;
    creq.required_context = effective_context;
    creq.required_loops = effective_loops;
    creq.require_hop_support = request.policy.requested_hops > 1u;
    dynarch::CapabilityNegotiation neg = arch_registry_.negotiate(adesc, creq);
    if (neg.status != dynarch::ArchStatus::Ok) {
        return reject(RuntimeStatus::ArchRejected, neg.reason);
    }
    const dynarch::ArchCapabilities & caps = neg.capabilities;
    rec.arch_resolved = true;
    rec.arch_name = caps.arch_name;
    rec.arch_type_name = caps.type_name;
    rec.arch_family = caps.resolved_family;
    rec.arch_known_family = caps.known_family;
    rec.arch_generic_fallback = caps.generic_fallback;
    rec.arch_loopable_layers = caps.loopable_layer_count;
    rec.arch_loop_supported = caps.loop_supported;
    rec.arch_hop_support = caps.hop_support;
    rec.arch_kv_shared_policy = dynarch::kv_shared_policy_name(caps.kv_shared_policy);
    rec.effective_context = neg.effective_context;
    rec.effective_loops = neg.effective_loops;

    // 7. Resource admission (quiet-hours / slots / context / KV budget).
    adesc.kv_shared_policy = caps.kv_shared_policy;
    plan::KvShape shape = plan::kv_shape_from_descriptor(
            adesc, request.policy.kv_element_bits, rec.effective_context);
    shape.kv_shared_policy = caps.kv_shared_policy;
    shape.hop_supported = caps.hop_support;
    if (caps.loopable_layer_count > 0u) {
        shape.loopable_layers =
                std::min(caps.loopable_layer_count, caps.n_layers);
    }

    plan::ResourcePlanner planner(cfg);
    plan::SlotRequest slot = request.slot;
    slot.context_tokens = rec.effective_context;
    slot.n_loops = rec.effective_loops;
    std::string submit_err;
    const plan::PlannerStatus sst = planner.submit(slot, &submit_err);
    if (sst != plan::PlannerStatus::Ok) {
        return reject(RuntimeStatus::ResourceRejected,
                      submit_err.empty() ? plan::planner_status_reason(sst) : submit_err);
    }
    const plan::PlannerDecision dec =
            planner.plan_tick(request.memory, shape, request.policy.local_hour);
    rec.resource_planned = true;
    rec.local_hour = dec.local_hour;
    rec.quiet_hours = dec.quiet_hours;
    rec.quiet_override_used = dec.quiet_override_used;
    rec.quiet_override_reason = dec.override_reason;
    rec.admission_reason = dec.reason;
    rec.admitted = dec.admitted;
    rec.parallel_cap = dec.effective_parallel_cap;
    rec.usable_vram_bytes = dec.usable_vram_bytes;
    rec.available_for_kv_bytes = dec.available_for_kv_bytes;
    rec.kv_base_per_token_bytes = dec.kv_base_per_token_bytes;
    rec.kv_looped_per_token_bytes = dec.kv_looped_per_token_bytes;
    rec.kv_loop_ratio = dec.kv_loop_ratio;
    rec.loop_kv_guard_ok = dec.loop_kv_guard_ok;
    if (dec.status != plan::PlannerStatus::Ok || !dec.admitted) {
        return reject(RuntimeStatus::ResourceRejected, dec.reason);
    }

    // 8. Optional hop plan receipt (deterministic metadata compiler).
    if (hop_requested) {
        hop_compiler::ModelDescriptor hd;
        hd.name = !cd.model_id.empty() ? cd.model_id
                                       : (!cd.model_name.empty() ? cd.model_name : cd.arch);
        hd.family = hop_compiler::arch_family_from_name(cd.arch);
        hd.family_tag = cd.arch;
        hd.n_layer = cd.n_layer;
        hd.n_embd = cd.n_embd;
        hd.is_ssm = catalog::is_ssm(cd);
        hd.is_hybrid = catalog::is_hybrid(cd);
        hd.is_moe = cd.is_moe;
        for (const auto & r : cd.loopable_ranges) {
            hd.loopable_windows.push_back(
                    hop_compiler::LayerRange{r.begin, r.end});
        }
        hd.context_budget = cd.n_ctx;
        hd.shared_kv_capable =
                cd.hop_shared_kv_allowed || catalog::kv_shared(cd);
        hd.gated_kv_capable = cd.hop_gated_kv_allowed;
        if (hd.is_ssm || hd.is_hybrid) {
            hd.state_commit_hook = cd.final_pass_state_commit
                    ? hop_compiler::StateCommitHook::FinalPassOnly
                    : hop_compiler::StateCommitHook::PerPass;
        } else {
            hd.state_commit_hook = hop_compiler::StateCommitHook::Unspecified;
        }

        hop_compiler::CompileRequest hreq;
        const uint32_t target_hops =
                std::max<uint32_t>(1u, request.policy.requested_hops);
        hreq.target_hops = target_hops;
        hreq.min_hops = 1u;
        hreq.max_hops = target_hops;
        hreq.required_context_tokens = rec.effective_context;
        hreq.kv_mode = hop_compiler::KvPolicyMode::Auto;
        hreq.kv_max_ratio = hop_compiler::kMaxKvRatio;
        if (std::isfinite(cd.hop_max_kv_ratio) &&
            cd.hop_max_kv_ratio >= 1.0 &&
            cd.hop_max_kv_ratio <= hop_compiler::kMaxKvRatio) {
            hreq.kv_max_ratio = cd.hop_max_kv_ratio;
        }
        const uint64_t base_bytes = sat_mul(
                rec.kv_base_per_token_bytes, rec.effective_context);
        if (base_bytes > 0u) {
            hreq.base_kv_bytes = base_bytes;
        }
        hreq.fallback_to_single_hop = request.policy.allow_hop_fallback;
        rec.hop_plan = hop_compiler::compile_hop_plan(hd, hreq);
        rec.has_hop_plan = true;
        if (rec.hop_plan.status != hop_compiler::Status::Ok) {
            return reject(RuntimeStatus::HopRejected, rec.hop_plan.reason);
        }
    }

    // 9. Finalize success receipt, populate cache, evict FIFO overflow.
    rec.status = RuntimeStatus::Ok;
    rec.reason = "OK";
    finalize_receipt(rec);

    if (options_.enable_cache) {
        if (!rec.source_path.empty()) {
            for (auto it = cache_.begin(); it != cache_.end();) {
                if (it->second.source_path == rec.source_path &&
                    it->first != rec.descriptor_sha256) {
                    it = cache_.erase(it);
                    ++stats_.stale_invalidations;
                } else {
                    ++it;
                }
            }
        }
        CacheEntry e;
        e.descriptor_hash = rec.descriptor_sha256;
        e.request_fingerprint = request_fp;
        e.source_path = rec.source_path;
        e.file_size_bytes = rec.file_size_bytes;
        e.insertion_seq = ++next_seq_;
        e.receipt = rec;
        cache_[rec.descriptor_sha256] = std::move(e);

        while (cache_.size() > options_.max_cache_entries && !cache_.empty()) {
            auto oldest = cache_.begin();
            for (auto it = cache_.begin(); it != cache_.end(); ++it) {
                if (it->second.insertion_seq < oldest->second.insertion_seq) {
                    oldest = it;
                }
            }
            cache_.erase(oldest);
            ++stats_.evictions;
        }
    }

    RuntimeResult out;
    out.receipt = std::move(rec);
    out.cache = disp;
    return out;
}

void ModelRegistryRuntime::invalidate_cache() {
    cache_.clear();
    ++stats_.invalidations;
    next_seq_ = 0;
}

CacheStats ModelRegistryRuntime::cache_stats() const {
    CacheStats out = stats_;
    out.entries = cache_.size();
    return out;
}

size_t ModelRegistryRuntime::cache_size() const noexcept {
    return cache_.size();
}

} // namespace registry
} // namespace cyber_llama
