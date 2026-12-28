#include "cyber_llama/dynamic_arch.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>

namespace cyber_llama {
namespace dynarch {

namespace {

const std::vector<std::string> & standard_quantizations() {
    static const std::vector<std::string> kQ = {
        "f16", "q8_0", "q4_0", "q4_k_m", "q5_k_m", "iq4_xs",
    };
    return kQ;
}

std::string trim_lower(const std::string & s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    std::string out;
    out.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return prefix.size() <= s.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool parse_u32_strict(const std::string & raw, uint32_t & out) {
    const std::string s = trim_lower(raw);
    if (s.empty()) {
        return false;
    }
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        v = v * 10u + static_cast<uint64_t>(c - '0');
        if (v > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_bool_str(const std::string & raw, bool & out) {
    const std::string s = trim_lower(raw);
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        out = false;
        return true;
    }
    return false;
}

bool parse_ranges(const std::string & raw, std::vector<LayerRange> & out) {
    out.clear();
    const std::string s = trim_lower(raw);
    if (s.empty()) {
        return false;
    }
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        // trim item
        size_t a = 0;
        size_t b = item.size();
        while (a < b && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        item = item.substr(a, b - a);
        if (item.empty()) {
            return false;
        }
        size_t sep = item.find_first_of("-:");
        if (sep == std::string::npos) {
            return false;
        }
        uint32_t begin = 0;
        uint32_t end = 0;
        if (!parse_u32_strict(item.substr(0, sep), begin) ||
            !parse_u32_strict(item.substr(sep + 1), end)) {
            return false;
        }
        out.push_back(LayerRange{begin, end});
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return !out.empty();
}

std::vector<std::string> parse_quant_list(const std::string & raw) {
    std::vector<std::string> out;
    const std::string s = trim_lower(raw);
    if (s.empty()) {
        return out;
    }
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        item = trim_lower(item);
        if (!item.empty()) {
            out.push_back(item);
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

bool contains_quant(const std::vector<std::string> & list, const std::string & q) {
    for (const auto & item : list) {
        if (trim_lower(item) == q) {
            return true;
        }
    }
    return false;
}

std::string lower_key(const std::string & s) {
    return trim_lower(s);
}

bool lookup_meta(
        const std::map<std::string, std::string> & meta,
        std::initializer_list<const std::string> keys,
        std::string & out) {
    for (const auto & k : keys) {
        if (k.empty()) continue;
        auto it = meta.find(k);
        if (it != meta.end()) {
            out = it->second;
            return true;
        }
    }
    return false;
}

bool validate_ranges(
        const std::vector<LayerRange> & ranges,
        uint32_t n_layers,
        std::string & err) {
    std::vector<LayerRange> sorted = ranges;
    std::sort(sorted.begin(), sorted.end(), [](const LayerRange & a, const LayerRange & b) {
        if (a.begin != b.begin) return a.begin < b.begin;
        return a.end < b.end;
    });
    uint32_t prev_end = 0;
    for (size_t i = 0; i < sorted.size(); ++i) {
        const auto & r = sorted[i];
        if (r.begin >= r.end) {
            err = "NODATA:invalid-loop-range";
            return false;
        }
        if (r.end > n_layers) {
            err = "NODATA:loop-range-out-of-bounds";
            return false;
        }
        if (i > 0 && r.begin < prev_end) {
            err = "NODATA:overlapping-loop-ranges";
            return false;
        }
        prev_end = r.end;
    }
    return true;
}

bool range_contained(const LayerRange & inner, const std::vector<LayerRange> & outer) {
    if (inner.begin >= inner.end) {
        return false;
    }
    for (const auto & r : outer) {
        if (inner.begin >= r.begin && inner.end <= r.end) {
            return true;
        }
    }
    return false;
}

std::vector<LayerRange> default_loop_ranges(const ArchFamilyTemplate & tpl, uint32_t n_layers) {
    std::vector<LayerRange> out;
    if (n_layers < 4u) {
        return out;
    }
    double bf = tpl.default_loop_begin_fraction;
    double ef = tpl.default_loop_end_fraction;
    if (!std::isfinite(bf) || bf < 0.0) bf = 0.25;
    if (!std::isfinite(ef) || ef > 1.0) ef = 0.75;
    uint32_t begin = static_cast<uint32_t>(std::floor(static_cast<double>(n_layers) * bf));
    uint32_t end = static_cast<uint32_t>(std::floor(static_cast<double>(n_layers) * ef));
    if (begin >= end) {
        return out;
    }
    out.push_back(LayerRange{begin, end});
    return out;
}

ArchFamilyTemplate make_tpl(
        const char * name,
        ArchType type,
        std::vector<std::string> aliases,
        KvSharedPolicy kv,
        bool tool,
        bool multimodal,
        bool loop,
        bool native_loop,
        bool hop,
        uint32_t hops) {
    ArchFamilyTemplate t;
    t.family_name = name;
    t.type = type;
    t.aliases = std::move(aliases);
    t.supported_quantizations = standard_quantizations();
    t.default_kv_shared_policy = kv;
    t.tool_calling = tool;
    t.multimodal = multimodal;
    t.supports_looping = loop;
    t.native_loop_arch = native_loop;
    t.hop_support = hop;
    t.max_loop_hops = hops;
    return t;
}

void fill_builtin_families(DynamicArchRegistry & reg) {
    // Local model family table. Geometry always comes from the descriptor.
    reg.add_family(make_tpl("llama", ArchType::Llama, {"llama3", "llama-3", "llama4"},
                            KvSharedPolicy::Separate, true, false, false, false, false, 1));
    reg.add_family(make_tpl("qwen2", ArchType::Qwen2, {"qwen2.5", "qwen"},
                            KvSharedPolicy::Separate, true, false, false, false, false, 1));
    reg.add_family(make_tpl("qwen3", ArchType::Qwen3, {"qwen3moe"},
                            KvSharedPolicy::Separate, true, false, false, false, false, 1));
    reg.add_family(make_tpl("mistral", ArchType::Mistral, {"mixtral"},
                            KvSharedPolicy::Separate, true, false, false, false, false, 1));
    reg.add_family(make_tpl("gemma", ArchType::Gemma, {"gemma2", "gemma3"},
                            KvSharedPolicy::Separate, false, true, false, false, false, 1));
    reg.add_family(make_tpl("phi", ArchType::Phi, {"phi3", "phi4"},
                            KvSharedPolicy::Separate, false, false, false, false, false, 1));
    reg.add_family(make_tpl("deepseek", ArchType::DeepSeek, {"deepseek2"},
                            KvSharedPolicy::Separate, true, false, false, false, false, 1));
    reg.add_family(make_tpl("granite", ArchType::Granite, {"granite3", "granite4"},
                            KvSharedPolicy::Separate, true, false, false, false, false, 1));
    reg.add_family(make_tpl("lfm2", ArchType::Lfm2, {"lfm2.5", "lfm2-"},
                            KvSharedPolicy::Shared, true, false, true, true, true, kMaxLoopHops));
    reg.add_family(make_tpl("mamba", ArchType::Mamba, {"mamba2"},
                            KvSharedPolicy::Shared, false, false, false, false, false, 1));
}

ArchProbeResult make_error(ArchStatus status, const std::string & reason) {
    ArchProbeResult r;
    r.status = status;
    r.reason = reason.empty() ? arch_status_reason(status) : reason;
    return r;
}

bool match_name_or_alias(const std::string & candidate, const ArchFamilyTemplate & tpl) {
    if (candidate.empty()) {
        return false;
    }
    if (candidate == tpl.family_name) {
        return true;
    }
    for (const auto & a : tpl.aliases) {
        if (candidate == a) {
            return true;
        }
    }
    if (starts_with(candidate, tpl.family_name)) {
        return true;
    }
    for (const auto & a : tpl.aliases) {
        if (!a.empty() && starts_with(candidate, a)) {
            return true;
        }
    }
    return false;
}

CapabilityNegotiation negotiate_probe(
        const ArchProbeResult & probe,
        const ArchDescriptor & desc,
        const CapabilityRequest & req) {
    CapabilityNegotiation out;
    out.capabilities = probe.capabilities;
    out.known_family = probe.known_family;
    out.generic_fallback = probe.generic_fallback;
    if (probe.status != ArchStatus::Ok) {
        out.status = probe.status;
        out.reason = probe.reason;
        return out;
    }
    const ArchCapabilities & caps = probe.capabilities;

    if (req.required_loops == 0u || req.required_loops > kMaxLoopHops) {
        out.status = ArchStatus::InvalidRequest;
        out.reason = "NODATA:invalid-loop-count";
        return out;
    }
    if (req.required_layers > caps.n_layers) {
        out.status = ArchStatus::UnsupportedCapability;
        out.reason = "NODATA:unsupported-layers";
        return out;
    }
    if (req.required_context > caps.context_length) {
        out.status = ArchStatus::UnsupportedContext;
        out.reason = "NODATA:unsupported-context";
        return out;
    }
    if (req.require_hop_support && !caps.hop_support) {
        out.status = ArchStatus::UnsupportedCapability;
        out.reason = "NODATA:unsupported-hop";
        return out;
    }
    if (req.require_tool_calling && !caps.tool_calling) {
        out.status = ArchStatus::UnsupportedCapability;
        out.reason = "NODATA:unsupported-tool-calling";
        return out;
    }
    if (req.require_multimodal && !caps.multimodal) {
        out.status = ArchStatus::UnsupportedCapability;
        out.reason = "NODATA:unsupported-multimodal";
        return out;
    }
    if (req.require_kv_sharing && !caps.kv_sharing_supported) {
        out.status = ArchStatus::UnsupportedCapability;
        out.reason = "NODATA:unsupported-kv-sharing";
        return out;
    }
    if (req.required_loops > 1u) {
        if (!caps.loop_supported || req.required_loops > caps.max_loop_hops) {
            out.status = ArchStatus::UnsupportedLoop;
            out.reason = "NODATA:unsupported-loop";
            return out;
        }
    }
    for (const auto & r : req.required_loop_ranges) {
        if (!range_contained(r, caps.loopable_ranges)) {
            out.status = ArchStatus::UnsupportedLoop;
            out.reason = "NODATA:unsupported-loop-range";
            return out;
        }
    }

    std::string desired_quant = trim_lower(req.required_quantization);
    if (desired_quant.empty()) {
        desired_quant = trim_lower(desc.quantization);
        if (desired_quant.empty()) {
            desired_quant = "f16";
        }
    }
    if (!contains_quant(caps.supported_quantizations, desired_quant)) {
        out.status = ArchStatus::UnsupportedQuantization;
        out.reason = "NODATA:unsupported-quantization";
        return out;
    }

    out.status = ArchStatus::Ok;
    out.reason = "OK";
    out.effective_context = (req.required_context > 0u) ? req.required_context : caps.context_length;
    out.effective_quantization = desired_quant;
    out.effective_loops = req.required_loops;
    return out;
}

} // namespace

const char * arch_status_reason(ArchStatus status) noexcept {
    switch (status) {
        case ArchStatus::Ok: return "OK";
        case ArchStatus::InvalidDescriptor: return "NODATA:invalid-descriptor";
        case ArchStatus::UnknownArchitecture: return "NODATA:unknown-architecture";
        case ArchStatus::UnsupportedCapability: return "NODATA:unsupported-capability";
        case ArchStatus::UnsupportedQuantization: return "NODATA:unsupported-quantization";
        case ArchStatus::UnsupportedLoop: return "NODATA:unsupported-loop";
        case ArchStatus::UnsupportedContext: return "NODATA:unsupported-context";
        case ArchStatus::InvalidRequest: return "NODATA:invalid-request";
        case ArchStatus::InsufficientMetadata: return "NODATA:insufficient-metadata";
        case ArchStatus::DuplicateRegistration: return "NODATA:duplicate-registration";
    }
    return "NODATA:unknown-status";
}

const char * arch_type_name(ArchType type) noexcept {
    switch (type) {
        case ArchType::Unknown: return "unknown";
        case ArchType::Llama: return "llama";
        case ArchType::Qwen2: return "qwen2";
        case ArchType::Qwen3: return "qwen3";
        case ArchType::Mistral: return "mistral";
        case ArchType::Gemma: return "gemma";
        case ArchType::Phi: return "phi";
        case ArchType::DeepSeek: return "deepseek";
        case ArchType::Granite: return "granite";
        case ArchType::Lfm2: return "lfm2";
        case ArchType::Mamba: return "mamba";
    }
    return "unknown";
}

ArchType arch_type_from_name(const std::string & name) noexcept {
    const std::string s = trim_lower(name);
    if (s.empty()) return ArchType::Unknown;
    if (starts_with(s, "llama")) return ArchType::Llama;
    if (starts_with(s, "qwen3")) return ArchType::Qwen3;
    if (starts_with(s, "qwen")) return ArchType::Qwen2;
    if (starts_with(s, "mixtral") || starts_with(s, "mistral")) return ArchType::Mistral;
    if (starts_with(s, "gemma")) return ArchType::Gemma;
    if (starts_with(s, "phi")) return ArchType::Phi;
    if (starts_with(s, "deepseek")) return ArchType::DeepSeek;
    if (starts_with(s, "granite")) return ArchType::Granite;
    if (starts_with(s, "lfm")) return ArchType::Lfm2;
    if (starts_with(s, "mamba")) return ArchType::Mamba;
    return ArchType::Unknown;
}

const char * kv_shared_policy_name(KvSharedPolicy policy) noexcept {
    switch (policy) {
        case KvSharedPolicy::Unknown: return "unknown";
        case KvSharedPolicy::Shared: return "shared";
        case KvSharedPolicy::Separate: return "separate";
        case KvSharedPolicy::Hybrid: return "hybrid";
    }
    return "unknown";
}

KvSharedPolicy kv_shared_policy_from_name(const std::string & name) noexcept {
    const std::string s = trim_lower(name);
    if (s == "shared" || s == "share" || s == "reuse") return KvSharedPolicy::Shared;
    if (s == "separate" || s == "unshared" || s == "none") return KvSharedPolicy::Separate;
    if (s == "hybrid" || s == "mixed") return KvSharedPolicy::Hybrid;
    return KvSharedPolicy::Unknown;
}

DynamicArchRegistry::DynamicArchRegistry() {
    fill_builtin_families(*this);
}

bool DynamicArchRegistry::add_family(const ArchFamilyTemplate & tpl, std::string * err) {
    const std::string key = trim_lower(tpl.family_name);
    if (key.empty()) {
        if (err) *err = "NODATA:invalid-family-name";
        return false;
    }
    for (const auto & f : families_) {
        if (trim_lower(f.family_name) == key) {
            if (err) *err = "NODATA:duplicate-family";
            return false;
        }
    }
    ArchFamilyTemplate clean = tpl;
    clean.family_name = key;
    if (clean.max_loop_hops < 1u || clean.max_loop_hops > kMaxLoopHops) {
        clean.max_loop_hops = std::min(std::max(clean.max_loop_hops, 1u), kMaxLoopHops);
    }
    if (clean.supported_quantizations.empty()) {
        clean.supported_quantizations = standard_quantizations();
    }
    if (!clean.supports_looping) {
        clean.hop_support = false;
        clean.max_loop_hops = 1u;
        clean.native_loop_arch = false;
    }
    families_.push_back(std::move(clean));
    return true;
}

bool DynamicArchRegistry::add_architecture(const ArchDescriptor & desc, std::string * err) {
    const std::string key = trim_lower(desc.name);
    if (key.empty()) {
        if (err) *err = "NODATA:invalid-architecture-name";
        return false;
    }
    for (const auto & c : custom_) {
        if (trim_lower(c.name) == key) {
            if (err) *err = "NODATA:duplicate-architecture";
            return false;
        }
    }
    custom_.push_back(desc);
    return true;
}

std::vector<std::string> DynamicArchRegistry::registered_families() const {
    std::vector<std::string> out;
    out.reserve(families_.size());
    for (const auto & f : families_) {
        out.push_back(f.family_name);
    }
    return out;
}

const ArchFamilyTemplate * DynamicArchRegistry::find_family(const ArchDescriptor & desc) const {
    const std::string tname = trim_lower(desc.type_name);
    const std::string name = trim_lower(desc.name);
    if (desc.type != ArchType::Unknown) {
        for (const auto & f : families_) {
            if (f.type == desc.type) {
                return &f;
            }
        }
    }
    const ArchType from_type_name = arch_type_from_name(tname);
    if (from_type_name != ArchType::Unknown) {
        for (const auto & f : families_) {
            if (f.type == from_type_name) {
                return &f;
            }
        }
    }
    for (const auto & f : families_) {
        if (match_name_or_alias(tname, f) || match_name_or_alias(name, f)) {
            return &f;
        }
    }
    return nullptr;
}

ArchProbeResult DynamicArchRegistry::probe(const ArchDescriptor & input) const {
    const std::string in_lower = trim_lower(input.name);

    // Exact custom registration wins if its name matches.
    const ArchDescriptor * chosen = &input;
    bool registered_custom = false;
    for (const auto & c : custom_) {
        if (!in_lower.empty() && trim_lower(c.name) == in_lower) {
            chosen = &c;
            registered_custom = true;
            break;
        }
    }

    ArchDescriptor d = *chosen;
    const ArchFamilyTemplate * family = find_family(d);

    // Resolve KV policy default before validation.
    if (d.kv_shared_policy == KvSharedPolicy::Unknown) {
        d.kv_shared_policy = (family != nullptr)
            ? family->default_kv_shared_policy
            : KvSharedPolicy::Separate;
    }

    // Basic geometry validation.
    if (trim_lower(d.name).empty() && trim_lower(d.type_name).empty()) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:missing-architecture-name");
    }
    if (d.n_layers == 0u || d.n_layers > kMaxLayers) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:invalid-layer-count");
    }
    if (d.d_model == 0u) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:invalid-d-model");
    }
    if (d.n_heads == 0u || d.n_heads > kMaxHeads) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:invalid-head-count");
    }
    if (d.n_kv_heads == 0u || d.n_kv_heads > d.n_heads) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:invalid-kv-head-count");
    }
    if (d.d_model % d.n_heads != 0u) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:d-model-not-divisible-by-heads");
    }
    if (d.context_length == 0u) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:invalid-context-length");
    }
    if (d.max_loop_hops < 1u || d.max_loop_hops > kMaxLoopHops) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:invalid-max-loop-hops");
    }
    if (d.kv_shared_policy == KvSharedPolicy::Unknown) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:invalid-kv-sharing-policy");
    }

    // Normalize quantization list and validate the storage quantization.
    const std::string quant = trim_lower(d.quantization);
    if (quant.empty()) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:missing-quantization");
    }
    std::vector<std::string> supported_quants;
    if (!d.supported_quantizations.empty()) {
        supported_quants = d.supported_quantizations;
    } else if (family != nullptr && !family->supported_quantizations.empty()) {
        supported_quants = family->supported_quantizations;
    } else {
        supported_quants = standard_quantizations();
    }
    for (auto & q : supported_quants) {
        q = trim_lower(q);
    }

    // Loop capability resolution.
    std::vector<LayerRange> ranges = d.loopable_ranges;
    bool hop_support = d.hop_support;
    uint32_t max_hops = d.max_loop_hops;
    bool native_loop = d.native_loop_arch;
    const bool any_loop_request = !ranges.empty() || hop_support || max_hops > 1u;

    if (family != nullptr) {
        if (!family->supports_looping) {
            if (any_loop_request) {
                return make_error(ArchStatus::UnsupportedLoop, "NODATA:unsupported-loop");
            }
            ranges.clear();
            hop_support = false;
            max_hops = 1u;
            native_loop = false;
        } else {
            if (ranges.empty() && max_hops <= 1u && !hop_support) {
                ranges = default_loop_ranges(*family, d.n_layers);
            }
            if (hop_support && !family->hop_support) {
                return make_error(ArchStatus::UnsupportedCapability, "NODATA:unsupported-hop");
            }
            hop_support = hop_support || family->hop_support;
            if (max_hops > 1u && max_hops > family->max_loop_hops) {
                return make_error(ArchStatus::UnsupportedLoop, "NODATA:unsupported-loop");
            }
            if (max_hops <= 1u) {
                max_hops = family->max_loop_hops;
            }
            native_loop = native_loop || family->native_loop_arch;
        }
    }

    std::string range_err;
    if (!validate_ranges(ranges, d.n_layers, range_err)) {
        return make_error(ArchStatus::InvalidDescriptor, range_err);
    }
    if (hop_support && max_hops < 2u) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:hop-support-requires-loops");
    }
    if (!ranges.empty() && max_hops < 2u) {
        return make_error(ArchStatus::InvalidDescriptor, "NODATA:loop-range-without-hops");
    }

    if (!contains_quant(supported_quants, quant)) {
        return make_error(ArchStatus::UnsupportedQuantization, "NODATA:unsupported-quantization");
    }

    ArchCapabilities caps;
    caps.arch_name = trim_lower(d.name).empty() ? trim_lower(d.type_name) : d.name;
    caps.type = (d.type != ArchType::Unknown) ? d.type : (family ? family->type : ArchType::Unknown);
    if (caps.type == ArchType::Unknown) {
        const ArchType derived = arch_type_from_name(trim_lower(d.type_name));
        caps.type = derived;
    }
    caps.type_name = trim_lower(d.type_name).empty()
        ? (family ? family->family_name : arch_type_name(caps.type))
        : trim_lower(d.type_name);
    caps.resolved_family = family ? family->family_name
        : (registered_custom ? trim_lower(d.name) : caps.type_name);
    caps.n_layers = d.n_layers;
    caps.d_model = d.d_model;
    caps.n_heads = d.n_heads;
    caps.n_kv_heads = d.n_kv_heads;
    caps.head_dim = d.d_model / d.n_heads;
    caps.context_length = d.context_length;
    caps.quantization = quant;
    caps.supported_quantizations = supported_quants;
    caps.loopable_ranges = ranges;
    caps.loopable_layer_count = 0u;
    for (const auto & r : ranges) {
        caps.loopable_layer_count += r.length();
    }
    caps.max_loop_hops = max_hops;
    caps.hop_support = hop_support;
    caps.native_loop_arch = native_loop;
    if (family != nullptr) {
        caps.loop_supported = family->supports_looping && !ranges.empty() && max_hops > 1u;
    } else {
        // Generic fallback: explicit metadata ranges + multi-hop count suffice.
        caps.loop_supported = !ranges.empty() && max_hops > 1u;
    }
    caps.kv_shared_policy = d.kv_shared_policy;
    caps.kv_sharing_supported = (d.kv_shared_policy == KvSharedPolicy::Shared);
    caps.tool_calling = d.tool_calling || (family != nullptr && family->tool_calling);
    caps.multimodal = d.multimodal || (family != nullptr && family->multimodal);
    caps.known_family = (family != nullptr) || registered_custom;
    caps.generic_fallback = (family == nullptr) && !registered_custom;
    caps.registered_custom = registered_custom;

    ArchProbeResult res;
    res.status = ArchStatus::Ok;
    res.reason = "OK";
    res.capabilities = std::move(caps);
    res.known_family = res.capabilities.known_family;
    res.generic_fallback = res.capabilities.generic_fallback;
    return res;
}

ArchProbeResult DynamicArchRegistry::probe_metadata(
        const std::map<std::string, std::string> & metadata,
        const std::string & name_hint) const {
    ArchStatus st = ArchStatus::Ok;
    std::string reason;
    ArchDescriptor desc = descriptor_from_metadata(metadata, name_hint, &st, &reason);
    if (st != ArchStatus::Ok) {
        return make_error(st, reason);
    }
    return probe(desc);
}

CapabilityNegotiation DynamicArchRegistry::negotiate(
        const ArchDescriptor & desc,
        const CapabilityRequest & request) const {
    const ArchProbeResult p = probe(desc);
    return negotiate_probe(p, desc, request);
}

CapabilityNegotiation DynamicArchRegistry::negotiate_metadata(
        const std::map<std::string, std::string> & metadata,
        const CapabilityRequest & request,
        const std::string & name_hint) const {
    ArchStatus st = ArchStatus::Ok;
    std::string reason;
    ArchDescriptor desc = descriptor_from_metadata(metadata, name_hint, &st, &reason);
    if (st != ArchStatus::Ok) {
        CapabilityNegotiation out;
        out.status = st;
        out.reason = reason.empty() ? arch_status_reason(st) : reason;
        return out;
    }
    const ArchProbeResult p = probe(desc);
    return negotiate_probe(p, desc, request);
}

const DynamicArchRegistry & DynamicArchRegistry::builtin() {
    static const DynamicArchRegistry reg;
    return reg;
}

DescriptorKvShape descriptor_kv_shape(const ArchDescriptor & desc) noexcept {
    DescriptorKvShape s;
    s.n_layers = desc.n_layers;
    s.n_kv_heads = desc.n_kv_heads;
    s.head_dim = (desc.n_heads > 0u) ? (desc.d_model / desc.n_heads) : 0u;
    s.max_context = desc.context_length;
    s.hop_support = desc.hop_support;
    s.kv_shared_policy = desc.kv_shared_policy;
    uint32_t count = 0u;
    for (const auto & r : desc.loopable_ranges) {
        if (r.end > r.begin) {
            count += r.end - r.begin;
        }
    }
    s.loopable_layers = std::min(count, desc.n_layers);
    return s;
}

ArchDescriptor descriptor_from_metadata(
        const std::map<std::string, std::string> & metadata,
        const std::string & name_hint,
        ArchStatus * status,
        std::string * reason) {
    auto fail = [&](ArchStatus st, const std::string & r) {
        if (status) *status = st;
        if (reason) *reason = r;
        return ArchDescriptor{};
    };
    auto succeed = [&]() {
        if (status) *status = ArchStatus::Ok;
        if (reason) *reason = "OK";
    };

    // Normalize keys into a lowercased map for deterministic lookups.
    std::map<std::string, std::string> meta;
    for (const auto & kv : metadata) {
        meta[lower_key(kv.first)] = kv.second;
    }

    std::string arch_tag;
    lookup_meta(meta, {"general.architecture", "cyber.architecture"}, arch_tag);
    arch_tag = trim_lower(arch_tag);
    if (arch_tag.empty()) {
        const std::string hint = trim_lower(name_hint);
        if (hint.empty()) {
            return fail(ArchStatus::UnknownArchitecture, "NODATA:unknown-architecture");
        }
        // A hint without an explicit arch tag is still usable as a generic tag.
        arch_tag = hint;
    }

    ArchDescriptor d;
    d.metadata = metadata;
    d.type_name = arch_tag;
    d.type = arch_type_from_name(arch_tag);
    std::string model_name;
    if (lookup_meta(meta, {"general.name"}, model_name) && !trim_lower(model_name).empty()) {
        d.name = model_name;
    } else if (!trim_lower(name_hint).empty()) {
        d.name = name_hint;
    } else {
        d.name = arch_tag;
    }

    auto req_u32 = [&](std::initializer_list<const std::string> keys, uint32_t & out) -> bool {
        std::string raw;
        if (!lookup_meta(meta, keys, raw)) return false;
        return parse_u32_strict(raw, out);
    };

    std::string p = arch_tag + ".";
    bool ok = true;
    ok = ok && req_u32({p + "block_count", p + "n_layers", "cyber.n_layers", "general.block_count"}, d.n_layers);
    ok = ok && req_u32({p + "embedding_length", p + "d_model", "cyber.d_model", "general.embedding_length"}, d.d_model);
    ok = ok && req_u32({p + "attention.head_count", p + "n_heads", "cyber.n_heads", "general.attention.head_count"}, d.n_heads);
    ok = ok && req_u32({p + "context_length", "cyber.context_length", "general.context_length"}, d.context_length);
    if (!ok) {
        return fail(ArchStatus::InsufficientMetadata, "NODATA:insufficient-metadata");
    }

    uint32_t kv_heads = 0u;
    if (req_u32({p + "attention.head_count_kv", p + "n_kv_heads", "cyber.n_kv_heads"}, kv_heads)) {
        d.n_kv_heads = kv_heads;
    } else {
        // Standard MHA fallback when the metadata omits a GQA ratio.
        d.n_kv_heads = d.n_heads;
    }

    std::string raw;
    if (lookup_meta(meta, {p + "quantization", "cyber.quantization", "general.quantization"}, raw)) {
        d.quantization = trim_lower(raw);
    } else {
        d.quantization = "f16";
    }
    if (lookup_meta(meta, {"cyber.supported_quantizations", p + "supported_quantizations"}, raw)) {
        d.supported_quantizations = parse_quant_list(raw);
    }

    if (lookup_meta(meta, {"cyber.loopable_ranges", p + "loopable_ranges", "cyber.loopable_range"}, raw)) {
        std::vector<LayerRange> ranges;
        if (!parse_ranges(raw, ranges)) {
            return fail(ArchStatus::InvalidDescriptor, "NODATA:invalid-loop-range");
        }
        d.loopable_ranges = ranges;
    }
    if (lookup_meta(meta, {"cyber.hop_support", p + "hop_support"}, raw)) {
        bool b = false;
        if (!parse_bool_str(raw, b)) {
            return fail(ArchStatus::InvalidDescriptor, "NODATA:invalid-hop-support");
        }
        d.hop_support = b;
    }
    if (lookup_meta(meta, {"cyber.max_loop_hops", p + "max_loop_hops"}, raw)) {
        uint32_t hops = 0u;
        if (!parse_u32_strict(raw, hops)) {
            return fail(ArchStatus::InvalidDescriptor, "NODATA:invalid-max-loop-hops");
        }
        d.max_loop_hops = hops;
    } else if (d.hop_support) {
        d.max_loop_hops = kMaxLoopHops;
    }
    if (lookup_meta(meta, {"cyber.tool_calling", p + "tool_calling"}, raw)) {
        bool b = false;
        if (!parse_bool_str(raw, b)) {
            return fail(ArchStatus::InvalidDescriptor, "NODATA:invalid-tool-calling");
        }
        d.tool_calling = b;
    }
    if (lookup_meta(meta, {"cyber.multimodal", p + "multimodal"}, raw)) {
        bool b = false;
        if (!parse_bool_str(raw, b)) {
            return fail(ArchStatus::InvalidDescriptor, "NODATA:invalid-multimodal");
        }
        d.multimodal = b;
    }
    if (lookup_meta(meta, {"cyber.kv_shared_policy", p + "kv_shared_policy"}, raw)) {
        d.kv_shared_policy = kv_shared_policy_from_name(raw);
    } else {
        d.kv_shared_policy = KvSharedPolicy::Unknown;
    }

    succeed();
    return d;
}

} // namespace dynarch
} // namespace cyber_llama
