// -----------------------------------------------------------------------------
// cyber-llama deterministic runtime-profile configuration store / validator
// prototype (clean-room, R161).
//
// Standalone C++17 implementation. Classical scalar CPU only. No randomness,
// wall clock, network, GPU, llama/ggml or third-party dependencies.
// -----------------------------------------------------------------------------

#include "cyber_llama/runtime_profiles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cyber_llama {
namespace runtime_profiles {

namespace {

// ---------------------------------------------------------------------------
// Small string / status helpers
// ---------------------------------------------------------------------------

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string upper_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'a' && c <= 'z') {
            out.push_back(static_cast<char>(c - 'a' + 'A'));
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

std::string trim_ascii(std::string_view s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                     s[e - 1] == '\n')) {
        --e;
    }
    return std::string(s.substr(b, e - b));
}

bool valid_identifier(std::string_view s) {
    if (s.empty() || s.size() > 128u) {
        return false;
    }
    auto alnum = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               (c >= '0' && c <= '9');
    };
    if (!alnum(s[0])) {
        return false;
    }
    for (char c : s) {
        if (alnum(c) || c == '_' || c == '.' || c == '-' || c == ':' || c == '/') {
            continue;
        }
        return false;
    }
    return true;
}

Error make_error(Status status, std::string key = std::string(),
                 std::string detail = std::string()) {
    Error err;
    err.status = status;
    err.token = status_base_token(status);
    if (!key.empty()) {
        err.token.push_back(':');
        err.token += key;
    }
    err.key = std::move(key);
    err.detail = std::move(detail);
    return err;
}

template <typename T>
Outcome<T> fail_outcome(const Error & error) {
    Outcome<T> out;
    out.ok = false;
    out.error = error;
    return out;
}

// ---------------------------------------------------------------------------
// Secret rejection (fail closed, never echo a secret value)
// ---------------------------------------------------------------------------

bool key_looks_secret(std::string_view key) {
    const std::string lower = lower_ascii(key);
    static const char * const kPatterns[] = {
            "api_key", "apikey", "api-key", "secret", "password", "passwd",
            "credential", "private_key", "private-key", "access_token",
            "auth_token", "authorization", "bearer",
    };
    for (const char * p : kPatterns) {
        if (lower.find(p) != std::string::npos) {
            return true;
        }
    }
    // Segment-level "token" / "key" checks (do not reject budget_tokens).
    size_t start = 0;
    while (start <= lower.size()) {
        size_t dot = lower.find('.', start);
        std::string seg = (dot == std::string::npos)
                                  ? lower.substr(start)
                                  : lower.substr(start, dot - start);
        if (seg == "token" || seg == "key" ||
            (seg.size() > 6u && seg.compare(seg.size() - 6u, 6u, "_token") == 0)) {
            return true;
        }
        if (dot == std::string::npos) {
            break;
        }
        start = dot + 1;
    }
    return false;
}

bool value_looks_secret(std::string_view raw) {
    const std::string v = lower_ascii(trim_ascii(raw));
    if (v.empty()) {
        return false;
    }
    static const char * const kPrefixes[] = {
            "sk-", "pk-", "ghp_", "gho_", "github_pat_", "akia", "aiza",
            "xoxb-", "xoxp-", "-----begin", "bearer ",
    };
    for (const char * p : kPrefixes) {
        if (starts_with(v, p)) {
            return true;
        }
    }
    static const char * const kInline[] = {
            "api_key=", "apikey=", "password=", "passwd=", "secret=", "token=",
            "authorization:",
    };
    for (const char * p : kInline) {
        if (v.find(p) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool raw_contains_secret(std::string_view raw) {
    const std::string l = lower_ascii(raw);
    static const char * const kPatterns[] = {
            "\"api_key\"", "\"apikey\"", "\"api-key\"", "\"secret", "\"password\"",
            "\"passwd\"", "\"credential", "\"private_key\"", "\"private-key\"",
            "\"authorization\"", "\"access_token\"", "\"auth_token\"",
            "\"client_secret\"", "\"token\"", "\"sk-", "\"pk-", "\"ghp_",
            "\"gho_", "\"github_pat_", "\"akia", "\"aiza", "\"xoxb-", "\"xoxp-",
            "\"bearer ", "-----begin",
    };
    for (const char * p : kPatterns) {
        if (l.find(p) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Value helpers
// ---------------------------------------------------------------------------

double quantize_double(double v) {
    if (!std::isfinite(v)) {
        return v;
    }
    double q = std::round(v * 1.0e6) / 1.0e6;
    if (q == 0.0) {
        q = 0.0; // normalize -0.0 to +0.0
    }
    return q;
}

bool value_equal(const Value & a, const Value & b) {
    if (a.index() != b.index()) {
        return false;
    }
    if (const bool * pa = std::get_if<bool>(&a)) {
        return *pa == std::get<bool>(b);
    }
    if (const int64_t * pa = std::get_if<int64_t>(&a)) {
        return *pa == std::get<int64_t>(b);
    }
    if (const double * pa = std::get_if<double>(&a)) {
        return *pa == std::get<double>(b);
    }
    if (const std::string * pa = std::get_if<std::string>(&a)) {
        return *pa == std::get<std::string>(b);
    }
    return true; // both monostate
}

std::string format_double6(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss.setf(std::ios::fixed, std::ios::floatfield);
    oss << std::setprecision(6) << v;
    std::string s = oss.str();
    if (s == "-0.000000") {
        s = "0.000000";
    }
    return s;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

std::string encode_value_json(const Value & value) {
    if (const bool * p = std::get_if<bool>(&value)) {
        return *p ? "true" : "false";
    }
    if (const int64_t * p = std::get_if<int64_t>(&value)) {
        return std::to_string(*p);
    }
    if (const double * p = std::get_if<double>(&value)) {
        return format_double6(*p);
    }
    if (const std::string * p = std::get_if<std::string>(&value)) {
        return json_escape(*p);
    }
    return "null";
}

bool parse_int64_strict(std::string_view s, int64_t * out) {
    if (!out || s.empty()) {
        return false;
    }
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') {
        neg = true;
        i = 1;
    }
    if (i >= s.size()) {
        return false;
    }
    const uint64_t limit = neg ? 9223372036854775808ULL : 9223372036854775807ULL;
    uint64_t acc = 0;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') {
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (limit - d) / 10ULL) {
            return false;
        }
        acc = acc * 10ULL + d;
    }
    if (neg) {
        if (acc == 9223372036854775808ULL) {
            *out = std::numeric_limits<int64_t>::min();
        } else {
            *out = -static_cast<int64_t>(acc);
        }
    } else {
        *out = static_cast<int64_t>(acc);
    }
    return true;
}

bool parse_double_strict(const std::string & s, double * out) {
    if (!out || s.empty()) {
        return false;
    }
    std::istringstream iss(s);
    iss.imbue(std::locale::classic());
    double d = 0.0;
    iss >> d;
    if (iss.fail()) {
        return false;
    }
    std::string extra;
    if (iss >> extra) {
        return false;
    }
    *out = d;
    return true;
}

// ---------------------------------------------------------------------------
// Typed schema registry (single source of truth for keys, bounds and defaults)
// ---------------------------------------------------------------------------

struct FieldDef {
    std::string key;
    ValueKind kind;
    double min_value;
    double max_value;
    std::vector<std::string> enum_values;
    std::function<Value(const Settings &)> get;
    std::function<void(Settings &, const Value &)> set;
    // Additive default-inert field: canonical settings omit it while it holds
    // its default value, so pre-existing profile digests stay stable.
    bool canonical_only_non_default = false;
};

FieldDef make_field_bool(const char * key, bool Settings::* member) {
    return FieldDef{
            key, ValueKind::Bool, 0.0, 0.0, {},
            [member](const Settings & s) -> Value { return Value(s.*member); },
            [member](Settings & s, const Value & v) { s.*member = std::get<bool>(v); },
    };
}

FieldDef make_field_int32(const char * key, int32_t Settings::* member,
                          double min_value, double max_value) {
    return FieldDef{
            key, ValueKind::Int, min_value, max_value, {},
            [member](const Settings & s) -> Value {
                return Value(static_cast<int64_t>(s.*member));
            },
            [member](Settings & s, const Value & v) {
                s.*member = static_cast<int32_t>(std::get<int64_t>(v));
            },
    };
}

FieldDef make_field_int64(const char * key, int64_t Settings::* member,
                          double min_value, double max_value) {
    return FieldDef{
            key, ValueKind::Int, min_value, max_value, {},
            [member](const Settings & s) -> Value { return Value(s.*member); },
            [member](Settings & s, const Value & v) { s.*member = std::get<int64_t>(v); },
    };
}

FieldDef make_field_double(const char * key, double Settings::* member,
                           double min_value, double max_value) {
    return FieldDef{
            key, ValueKind::Double, min_value, max_value, {},
            [member](const Settings & s) -> Value { return Value(s.*member); },
            [member](Settings & s, const Value & v) { s.*member = std::get<double>(v); },
    };
}

FieldDef make_field_enum(const char * key, std::string Settings::* member,
                         std::vector<std::string> allowed) {
    return FieldDef{
            key, ValueKind::Enum, 0.0, 0.0, std::move(allowed),
            [member](const Settings & s) -> Value { return Value(s.*member); },
            [member](Settings & s, const Value & v) { s.*member = std::get<std::string>(v); },
    };
}

// Mark an additive field whose default is inert: it stays out of canonical
// settings JSON until it differs from its default (digest compatibility).
FieldDef canonical_when_non_default(FieldDef def) {
    def.canonical_only_non_default = true;
    return def;
}

// Canonical loop-mode token for loop.mode. Matches
// cyber_llama::loop::LoopMode (0 off, 1 anchored Banach core, 2 Heun/RK2
// midpoint, 3 accelerated fixed point, 4 RK4 residual, 5 adaptive trust
// region) and normalizes the documented short names, numeric aliases and
// case/'-'/' ' spellings to one canonical string so the profile digest is
// alias-independent.
std::string canonical_loop_mode(std::string_view raw) {
    std::string v = lower_ascii(trim_ascii(raw));
    for (char & c : v) {
        if (c == '-' || c == ' ') {
            c = '_';
        }
    }
    if (v == "0" || v == "off") {
        return "off";
    }
    if (v == "1" || v == "banach" || v == "anchored" || v == "anchored_banach" ||
        v == "anchored_banach_core") {
        return "anchored_banach_core";
    }
    if (v == "2" || v == "rk2" || v == "heun" || v == "midpoint" ||
        v == "heun_rk2" || v == "heun_rk2_midpoint" || v == "rk2_heun_midpoint") {
        return "heun_rk2_midpoint";
    }
    if (v == "3" || v == "accelerated" || v == "nesterov" || v == "heavyball" ||
        v == "heavy_ball" || v == "accelerated_fixed_point") {
        return "accelerated_fixed_point";
    }
    if (v == "4" || v == "rk4" || v == "rk4_residual") {
        return "rk4_residual";
    }
    if (v == "5" || v == "adaptive" || v == "trust" || v == "trust_region" ||
        v == "adaptive_trust" || v == "adaptive_trust_region") {
        return "adaptive_trust_region";
    }
    return v;
}

bool is_loop_mode_key(const FieldDef & def) {
    return std::string_view(def.key) == "loop.mode";
}

std::vector<FieldDef> make_schema() {
    std::vector<FieldDef> f;
    // inference
    f.push_back(make_field_int32("inference.threads_decode", &Settings::threads_decode, 1.0, 256.0));
    f.push_back(make_field_int32("inference.threads_prefill", &Settings::threads_prefill, 1.0, 256.0));
    f.push_back(make_field_int32("inference.n_ctx", &Settings::n_ctx, 256.0, 131072.0));
    f.push_back(make_field_int32("inference.n_batch", &Settings::n_batch, 1.0, 8192.0));
    f.push_back(make_field_int32("inference.n_ubatch", &Settings::n_ubatch, 1.0, 2048.0));
    f.push_back(make_field_int32("inference.n_gpu_layers", &Settings::n_gpu_layers, 0.0, 512.0));
    f.push_back(make_field_bool("inference.flash_attn", &Settings::flash_attn));
    f.push_back(make_field_enum("inference.kv_cache_type", &Settings::kv_cache_type,
                                {"f16", "q8_0", "q4_0", "ckv2"}));
    f.push_back(make_field_int64("inference.seed", &Settings::seed, 0.0, 4294967295.0));
    f.push_back(make_field_double("inference.temperature", &Settings::temperature, 0.0, 2.0));
    f.push_back(make_field_double("inference.top_p", &Settings::top_p, 0.0, 1.0));
    f.push_back(make_field_int32("inference.top_k", &Settings::top_k, 0.0, 1000.0));
    f.push_back(make_field_double("inference.repeat_penalty", &Settings::repeat_penalty, 1.0, 2.0));

    // scheduler
    f.push_back(make_field_int32("scheduler.max_parallel_sessions",
                                 &Settings::max_parallel_sessions, 1.0, 8.0));
    f.push_back(make_field_int32("scheduler.chunk_prefill_tokens",
                                 &Settings::chunk_prefill_tokens, 16.0, 8192.0));
    f.push_back(make_field_int64("scheduler.vram_headroom_bytes",
                                 &Settings::vram_headroom_bytes,
                                 536870912.0, 68719476736.0));
    f.push_back(make_field_double("scheduler.vram_usable_fraction",
                                  &Settings::vram_usable_fraction, 0.5, 0.88));
    f.push_back(make_field_int64("scheduler.max_total_vram_bytes",
                                 &Settings::max_total_vram_bytes,
                                 1073741824.0, 8589934592.0));
    f.push_back(make_field_int32("scheduler.quiet_start_hour",
                                 &Settings::quiet_start_hour, 0.0, 23.0));
    f.push_back(make_field_int32("scheduler.quiet_end_hour",
                                 &Settings::quiet_end_hour, 0.0, 23.0));
    f.push_back(make_field_enum("scheduler.quiet_hours_policy",
                                &Settings::quiet_hours_policy,
                                {"fail_closed", "override", "dev_mode"}));
    f.push_back(make_field_enum("scheduler.adaptive_tuner",
                                &Settings::adaptive_tuner,
                                {"off", "shadow", "bounded"}));

    // loop
    f.push_back(make_field_bool("loop.enabled", &Settings::loop_enabled));
    f.push_back(make_field_enum("loop.mode", &Settings::loop_mode,
                                {"off", "anchored_banach_core", "heun_rk2_midpoint",
                                 "accelerated_fixed_point", "rk4_residual",
                                 "adaptive_trust_region"}));
    f.push_back(make_field_int32("loop.n_loops", &Settings::loop_n_loops, 1.0, 8.0));
    f.push_back(make_field_int32("loop.core_start", &Settings::loop_core_start, -1.0, 1024.0));
    f.push_back(make_field_int32("loop.core_end", &Settings::loop_core_end, -1.0, 1024.0));
    f.push_back(make_field_double("loop.alpha_0", &Settings::loop_alpha_0, 0.01, 1.0));
    f.push_back(make_field_double("loop.decay_gamma", &Settings::loop_decay_gamma, 0.01, 1.0));
    f.push_back(make_field_bool("loop.norm_match", &Settings::loop_norm_match));
    f.push_back(make_field_bool("loop.adaptive_depth", &Settings::loop_adaptive_depth));
    f.push_back(make_field_double("loop.max_kv_ratio", &Settings::loop_max_kv_ratio, 1.0,
                                  kHardMaxKvRatio));

    // hop
    f.push_back(make_field_bool("hop.enabled", &Settings::hop_enabled));
    f.push_back(make_field_int32("hop.max_hops", &Settings::hop_max_hops, 1.0, 16.0));
    f.push_back(make_field_double("hop.min_delta_cos", &Settings::hop_min_delta_cos, 0.0, 1.0));
    f.push_back(make_field_double("hop.rms_ratio_min", &Settings::hop_rms_ratio_min, 0.5, 1.0));
    f.push_back(make_field_double("hop.rms_ratio_max", &Settings::hop_rms_ratio_max, 1.0, 2.0));
    f.push_back(make_field_bool("hop.rollback_on_reject", &Settings::hop_rollback_on_reject));
    f.push_back(make_field_bool("hop.require_hidden_taps", &Settings::hop_require_hidden_taps));
    f.push_back(make_field_int32("hop.budget_tokens", &Settings::hop_budget_tokens, 1.0, 65536.0));

    // steering
    f.push_back(make_field_enum("steering.mode", &Settings::steering_mode,
                                {"off", "soft_prefix", "residual_add"}));
    f.push_back(make_field_double("steering.strength", &Settings::steering_strength, 0.0, 2.0));
    f.push_back(make_field_int32("steering.layer_start", &Settings::steering_layer_start, -1.0, 1024.0));
    f.push_back(make_field_int32("steering.layer_end", &Settings::steering_layer_end, -1.0, 1024.0));
    f.push_back(make_field_int32("steering.max_prefix_tokens",
                                 &Settings::steering_max_prefix_tokens, 1.0, 4096.0));

    // dola
    f.push_back(make_field_bool("dola.enabled", &Settings::dola_enabled));
    f.push_back(make_field_int32("dola.early_exit_layer", &Settings::dola_early_exit_layer,
                                 0.0, 1024.0));
    f.push_back(make_field_double("dola.alpha", &Settings::dola_alpha, 0.0, 1.0));
    f.push_back(make_field_double("dola.temperature", &Settings::dola_temperature, 0.0, 2.0));
    f.push_back(make_field_int32("dola.candidate_top_k", &Settings::dola_candidate_top_k,
                                 1.0, 100.0));

    // context
    f.push_back(make_field_int32("context.reserve_tokens", &Settings::context_reserve_tokens,
                                 0.0, 65536.0));
    f.push_back(make_field_double("context.zone_a_ratio", &Settings::context_zone_a_ratio, 0.0, 1.0));
    f.push_back(make_field_double("context.zone_b_ratio", &Settings::context_zone_b_ratio, 0.0, 1.0));
    f.push_back(make_field_double("context.zone_c_ratio", &Settings::context_zone_c_ratio, 0.0, 1.0));
    f.push_back(make_field_double("context.zone_d_ratio", &Settings::context_zone_d_ratio, 0.0, 1.0));
    f.push_back(make_field_int32("context.prefix_cache_entries",
                                 &Settings::context_prefix_cache_entries, 0.0, 256.0));

    // kv compression policy (codec bounds/conflicts are enforced in
    // validate_conflicts because they depend on kv.codec).
    f.push_back(make_field_enum("kv.codec", &Settings::kv_codec,
                                {"lossless", "ckv2", "mps", "kvec", "kvql",
                                 "astr", "shard", "composed",
                                 "kv-rot-entropy", "kv-mixed-precision"}));
    f.push_back(make_field_int32("kv.bits", &Settings::kv_bits, 0.0, 16.0));
    f.push_back(make_field_int32("kv.rank", &Settings::kv_rank, 0.0, 1024.0));
    f.push_back(make_field_int32("kv.block", &Settings::kv_block, 0.0, 4096.0));
    f.push_back(make_field_bool("kv.qjl", &Settings::kv_qjl));
    f.push_back(make_field_int32("kv.qjl_projections",
                                 &Settings::kv_qjl_projections, 0.0, 256.0));
    f.push_back(make_field_double("kv.error_budget", &Settings::kv_error_budget,
                                  0.0, 0.25));
    f.push_back(make_field_bool("kv.fallback", &Settings::kv_fallback));
    f.push_back(make_field_enum("kv.salience", &Settings::kv_salience,
                                {"off", "uniform"}));
    f.push_back(make_field_bool("kv.pinned", &Settings::kv_pinned));
    // KVMP v2 wire options: default-inert (v1 wire, v1 digest) and only
    // meaningful for kv.codec=kv-mixed-precision (enforced in validate_conflicts).
    f.push_back(canonical_when_non_default(
            make_field_int32("kv.wire_version", &Settings::kv_wire_version, 1.0, 2.0)));
    f.push_back(canonical_when_non_default(
            make_field_bool("kv.compact_metadata", &Settings::kv_compact_metadata)));
    f.push_back(canonical_when_non_default(
            make_field_bool("kv.allow_w10", &Settings::kv_allow_w10)));
    f.push_back(canonical_when_non_default(
            make_field_bool("kv.allow_w12", &Settings::kv_allow_w12)));
    f.push_back(canonical_when_non_default(
            make_field_bool("kv.allow_w16", &Settings::kv_allow_w16)));
    f.push_back(canonical_when_non_default(
            make_field_int32("kv.allocator", &Settings::kv_allocator, 0.0, 1.0)));

    std::sort(f.begin(), f.end(),
              [](const FieldDef & a, const FieldDef & b) { return a.key < b.key; });
    return f;
}

const std::vector<FieldDef> & schema_fields() {
    static const std::vector<FieldDef> fields = make_schema();
    return fields;
}

const FieldDef * find_field(std::string_view key) {
    const auto & fields = schema_fields();
    auto it = std::lower_bound(
            fields.begin(), fields.end(), key,
            [](const FieldDef & f, std::string_view k) {
                return std::string_view(f.key) < k;
            });
    if (it != fields.end() && std::string_view(it->key) == key) {
        return &*it;
    }
    return nullptr;
}

const FieldDef * resolve_setting_key(const std::string & key, Error * err) {
    if (key_looks_secret(key)) {
        *err = make_error(Status::RedSecretRejected, key, "secret-like-key");
        return nullptr;
    }
    const FieldDef * def = find_field(key);
    if (def) {
        return def;
    }
    if (starts_with(key, "unsafe.") || starts_with(key, "bypass.") ||
        starts_with(key, "experimental.") || starts_with(key, "quantum.")) {
        *err = make_error(Status::RedUnsafeOption, key, "unsafe-unknown-key");
    } else {
        *err = make_error(Status::NoDataUnknownKey, key, "unknown-key");
    }
    return nullptr;
}

Error validate_value(const FieldDef & def, const Value & raw, Value * normalized) {
    if (const std::string * sp = std::get_if<std::string>(&raw)) {
        if (value_looks_secret(*sp)) {
            return make_error(Status::RedSecretRejected, def.key, "secret-like-value");
        }
    }
    switch (def.kind) {
    case ValueKind::Bool: {
        const bool * bp = std::get_if<bool>(&raw);
        if (!bp) {
            return make_error(Status::NoDataTypeMismatch, def.key, "expected-bool");
        }
        *normalized = Value(*bp);
        return Error{};
    }
    case ValueKind::Int: {
        const int64_t * ip = std::get_if<int64_t>(&raw);
        if (!ip) {
            return make_error(Status::NoDataTypeMismatch, def.key, "expected-integer");
        }
        const double dv = static_cast<double>(*ip);
        if (dv < def.min_value || dv > def.max_value) {
            return make_error(Status::NoDataOutOfRange, def.key, "integer-out-of-bounds");
        }
        *normalized = Value(*ip);
        return Error{};
    }
    case ValueKind::Double: {
        double v = 0.0;
        if (const double * dp = std::get_if<double>(&raw)) {
            v = *dp;
        } else if (const int64_t * ip = std::get_if<int64_t>(&raw)) {
            v = static_cast<double>(*ip);
        } else {
            return make_error(Status::NoDataTypeMismatch, def.key, "expected-number");
        }
        if (!std::isfinite(v)) {
            return make_error(Status::NoDataNonFinite, def.key, "non-finite-number");
        }
        if (v < def.min_value || v > def.max_value) {
            return make_error(Status::NoDataOutOfRange, def.key, "number-out-of-bounds");
        }
        *normalized = Value(quantize_double(v));
        return Error{};
    }
    case ValueKind::Enum: {
        std::string candidate;
        if (const std::string * sp = std::get_if<std::string>(&raw)) {
            candidate = *sp;
        } else if (const int64_t * ip = std::get_if<int64_t>(&raw); ip && is_loop_mode_key(def)) {
            // loop.mode also accepts the numeric LoopMode value 0..5.
            candidate = std::to_string(*ip);
        } else {
            return make_error(Status::NoDataTypeMismatch, def.key, "expected-enum-string");
        }
        if (is_loop_mode_key(def)) {
            candidate = canonical_loop_mode(candidate);
        }
        for (const auto & allowed : def.enum_values) {
            if (candidate == allowed) {
                *normalized = Value(candidate);
                return Error{};
            }
        }
        return make_error(Status::NoDataInvalidEnum, def.key, "invalid-enum-value");
    }
    case ValueKind::Invalid:
    default:
        return make_error(Status::NoDataInvalidArgument, def.key, "invalid-schema-kind");
    }
}

Error validate_and_normalize_patch(Patch * patch) {
    if (patch->size() > kHardMaxPatchEntries) {
        return make_error(Status::NoDataLimitExceeded, "patch", "too-many-entries");
    }
    for (auto & kv : *patch) {
        Error key_err;
        const FieldDef * def = resolve_setting_key(kv.first, &key_err);
        if (!def) {
            return key_err;
        }
        Value norm;
        Error val_err = validate_value(*def, kv.second, &norm);
        if (!val_err.ok()) {
            return val_err;
        }
        kv.second = std::move(norm);
    }
    return Error{};
}

Value default_value_for(const FieldDef & def) {
    const Settings defaults{};
    Value v = def.get(defaults);
    if (def.kind == ValueKind::Double) {
        v = Value(quantize_double(std::get<double>(v)));
    }
    return v;
}

Patch values_from_settings(const Settings & settings) {
    Patch patch;
    for (const auto & def : schema_fields()) {
        Value v = def.get(settings);
        if (def.kind == ValueKind::Double) {
            v = Value(quantize_double(std::get<double>(v)));
        }
        patch[def.key] = std::move(v);
    }
    return patch;
}

Settings settings_from_values(const Patch & values) {
    Settings settings;
    for (const auto & def : schema_fields()) {
        auto it = values.find(def.key);
        if (it != values.end()) {
            def.set(settings, it->second);
        }
    }
    return settings;
}

Error validate_conflicts(const Settings & s,
                         const std::map<std::string, Provenance> * provenance) {
    if (s.loop_enabled && s.loop_n_loops < 2) {
        return make_error(Status::NoDataConflict, "loop-enabled-needs-n-loops",
                          "loop.enabled requires loop.n_loops >= 2");
    }
    const bool cs_default = s.loop_core_start == -1;
    const bool ce_default = s.loop_core_end == -1;
    if (cs_default != ce_default) {
        return make_error(Status::NoDataConflict, "loop-core-bounds",
                          "loop core_start/core_end must both be -1 or explicit");
    }
    if (!cs_default && s.loop_core_start >= s.loop_core_end) {
        return make_error(Status::NoDataConflict, "loop-core-bounds",
                          "loop core_start must be < core_end");
    }
    if (s.hop_rms_ratio_min >= s.hop_rms_ratio_max) {
        return make_error(Status::NoDataConflict, "hop-rms-bounds",
                          "hop rms_ratio_min must be < rms_ratio_max");
    }
    if (s.hop_enabled && s.hop_min_delta_cos <= 0.0) {
        return make_error(Status::NoDataConflict, "hop-min-delta-cos",
                          "hop.enabled requires hop.min_delta_cos > 0");
    }
    if (s.steering_mode == "off") {
        if (s.steering_strength != 0.0 || s.steering_layer_start != -1 ||
            s.steering_layer_end != -1) {
            return make_error(Status::NoDataConflict, "steering-off-bounds",
                              "steering.mode=off requires zero strength and unset layers");
        }
    } else {
        if (s.steering_strength <= 0.0) {
            return make_error(Status::NoDataConflict, "steering-active-strength",
                              "active steering requires strength > 0");
        }
        if (s.steering_layer_start < 0 || s.steering_layer_end <= s.steering_layer_start) {
            return make_error(Status::NoDataConflict, "steering-active-layers",
                              "active steering requires 0 <= layer_start < layer_end");
        }
    }
    if (s.dola_enabled) {
        if (s.dola_alpha <= 0.0) {
            return make_error(Status::NoDataConflict, "dola-enabled-alpha",
                              "dola.enabled requires alpha > 0");
        }
        if (s.dola_early_exit_layer < 1) {
            return make_error(Status::NoDataConflict, "dola-enabled-layer",
                              "dola.enabled requires early_exit_layer >= 1");
        }
    }
    const double zone_sum = s.context_zone_a_ratio + s.context_zone_b_ratio +
                            s.context_zone_c_ratio + s.context_zone_d_ratio;
    if (std::fabs(zone_sum - 1.0) > 1.0e-5) {
        return make_error(Status::NoDataConflict, "context-zone-ratios-sum",
                          "context zone ratios must sum to 1.0");
    }
    if (s.context_reserve_tokens >= s.n_ctx) {
        return make_error(Status::NoDataConflict, "context-reserve-vs-ctx",
                          "context.reserve_tokens must be < inference.n_ctx");
    }
    if (s.n_ubatch > s.n_batch) {
        return make_error(Status::NoDataConflict, "ubatch-exceeds-batch",
                          "inference.n_ubatch must be <= inference.n_batch");
    }
    // KV compression policy (codec-specific bounds and conflicts).
    {
        // KVMP v2 wire options: default-inert, mixed-precision only, and the
        // v2-only features require wire_version=2 (mirrors kv_mp_config_valid).
        const bool kvmp = s.kv_codec == "kv-mixed-precision";
        const bool kvmp_v2_any =
                s.kv_wire_version != 1 || s.kv_compact_metadata || s.kv_allow_w10 ||
                s.kv_allow_w12 || s.kv_allow_w16 || s.kv_allocator != 0;
        if (!kvmp && kvmp_v2_any) {
            return make_error(Status::NoDataConflict, "kv-kvmp-v2-codec",
                              "KVMP v2 options require kv.codec=kv-mixed-precision");
        }
        if (s.kv_wire_version == 1 &&
            (s.kv_compact_metadata || s.kv_allow_w10 || s.kv_allow_w12 ||
             s.kv_allow_w16)) {
            return make_error(Status::NoDataConflict, "kv-kvmp-v2-needs-wire-v2",
                              "KVMP v2 features require kv.wire_version=2");
        }
        const bool kv_lossless =
                s.kv_codec == "lossless" || s.kv_codec == "ckv2";
        const bool kv_qjl_wrong = !(s.kv_codec == "shard" ||
                                    s.kv_codec == "composed");
        const bool kv_salience_wrong = !(s.kv_codec == "astr" ||
                                         s.kv_codec == "shard" ||
                                         s.kv_codec == "composed");
        if (kv_salience_wrong && s.kv_salience != "off") {
            return make_error(Status::NoDataConflict, "kv-salience-codec",
                              "kv.salience is only valid for astr/shard/composed");
        }
        if (kv_qjl_wrong && (s.kv_qjl || s.kv_qjl_projections != 0)) {
            return make_error(Status::NoDataConflict, "kv-qjl-codec",
                              "kv.qjl is only valid for shard/composed");
        }
        if (!kv_qjl_wrong) {
            if (s.kv_qjl && s.kv_qjl_projections <= 0) {
                return make_error(Status::NoDataConflict, "kv-qjl-projections",
                                  "kv.qjl=true requires kv.qjl_projections > 0");
            }
            if (!s.kv_qjl && s.kv_qjl_projections != 0) {
                return make_error(Status::NoDataConflict, "kv-qjl-projections",
                                  "kv.qjl=false requires kv.qjl_projections == 0");
            }
        }
        if (kv_lossless) {
            if (s.kv_bits != 0 || s.kv_rank != 0 || s.kv_block != 0 ||
                s.kv_qjl || s.kv_qjl_projections != 0 ||
                s.kv_error_budget != 0.0 || s.kv_fallback ||
                s.kv_salience != "off") {
                return make_error(Status::NoDataConflict, "kv-lossless-fields",
                                  "lossless/ckv2 forbids lossy codec fields");
            }
        } else {
            if (!s.kv_pinned) {
                return make_error(Status::RedUnsafeOption, "kv-pinned-lossy",
                                  "lossy kv codec requires kv.pinned=true");
            }
            if (s.kv_error_budget <= 0.0 && !s.kv_fallback) {
                return make_error(Status::NoDataConflict, "kv-error-budget",
                                  "lossy kv codec requires error_budget > 0 or fallback");
            }
            if (s.quiet_hours_policy != "fail_closed") {
                return make_error(Status::NoDataConflict, "lossy-kv-quiet-policy",
                                  "lossy kv codec requires fail_closed quiet policy");
            }
            if (s.kv_codec == "mps") {
                if (s.kv_bits != 0 || s.kv_block != 0) {
                    return make_error(Status::NoDataConflict, "kv-mps-fields",
                                      "mps forbids kv.bits and kv.block");
                }
                if (s.kv_rank < 1 || s.kv_rank > 1024) {
                    return make_error(Status::NoDataOutOfRange, "kv.rank",
                                      "mps requires rank in 1..1024");
                }
            } else if (s.kv_codec == "kvec") {
                if (s.kv_rank != 0) {
                    return make_error(Status::NoDataConflict, "kv-kvec-fields",
                                      "kvec forbids kv.rank");
                }
                if (s.kv_bits < 2 || s.kv_bits > 16) {
                    return make_error(Status::NoDataOutOfRange, "kv.bits",
                                      "kvec requires bits in 2..16");
                }
                if (s.kv_block < 1 || s.kv_block > 4096) {
                    return make_error(Status::NoDataOutOfRange, "kv.block",
                                      "kvec requires block in 1..4096");
                }
            } else if (s.kv_codec == "kvql") {
                if (s.kv_rank != 0) {
                    return make_error(Status::NoDataConflict, "kv-kvql-fields",
                                      "kvql forbids kv.rank");
                }
                if (s.kv_bits < 2 || s.kv_bits > 16) {
                    return make_error(Status::NoDataOutOfRange, "kv.bits",
                                      "kvql requires bits in 2..16");
                }
                if (s.kv_block < 1 || s.kv_block > 4096) {
                    return make_error(Status::NoDataOutOfRange, "kv.block",
                                      "kvql requires block in 1..4096");
                }
                if ((s.kv_block & (s.kv_block - 1)) != 0) {
                    return make_error(Status::NoDataConflict, "kv-kvql-block-pow2",
                                      "kvql rotation requires power-of-two block");
                }
            } else if (s.kv_codec == "astr") {
                if (s.kv_bits < 2 || s.kv_bits > 8) {
                    return make_error(Status::NoDataOutOfRange, "kv.bits",
                                      "astr requires bits in 2..8");
                }
                if (s.kv_rank < 1 || s.kv_rank > 64) {
                    return make_error(Status::NoDataOutOfRange, "kv.rank",
                                      "astr requires rank in 1..64");
                }
                if (s.kv_block != 0 && s.kv_block != 8 && s.kv_block != 16 &&
                    s.kv_block != 32 && s.kv_block != 64) {
                    return make_error(Status::NoDataOutOfRange, "kv.block",
                                      "astr block must be 0 or 8/16/32/64");
                }
            } else if (s.kv_codec == "shard") {
                if (s.kv_bits < 2 || s.kv_bits > 12) {
                    return make_error(Status::NoDataOutOfRange, "kv.bits",
                                      "shard requires bits in 2..12");
                }
                if (s.kv_rank < 1 || s.kv_rank > 64) {
                    return make_error(Status::NoDataOutOfRange, "kv.rank",
                                      "shard requires rank in 1..64");
                }
                if (s.kv_block < 1 || s.kv_block > 4096) {
                    return make_error(Status::NoDataOutOfRange, "kv.block",
                                      "shard requires block in 1..4096");
                }
            } else if (s.kv_codec == "composed") {
                if (s.kv_bits < 2 || s.kv_bits > 16) {
                    return make_error(Status::NoDataOutOfRange, "kv.bits",
                                      "composed requires bits in 2..16");
                }
                if (s.kv_rank < 1 || s.kv_rank > 1024) {
                    return make_error(Status::NoDataOutOfRange, "kv.rank",
                                      "composed requires rank in 1..1024");
                }
                if (s.kv_block < 1 || s.kv_block > 4096) {
                    return make_error(Status::NoDataOutOfRange, "kv.block",
                                      "composed requires block in 1..4096");
                }
            } else if (s.kv_codec == "kv-rot-entropy") {
                if (s.kv_rank != 0) {
                    return make_error(Status::NoDataConflict, "kv-kvrot-fields",
                                      "kv-rot-entropy forbids kv.rank");
                }
                if (s.kv_bits < 2 || s.kv_bits > 8) {
                    return make_error(Status::NoDataOutOfRange, "kv.bits",
                                      "kv-rot-entropy requires bits in 2..8");
                }
                if (s.kv_block != 0) {
                    if (s.kv_block < 2 || s.kv_block > 4096) {
                        return make_error(Status::NoDataOutOfRange, "kv.block",
                                          "kv-rot-entropy block must be 0 or 2..4096");
                    }
                    if ((s.kv_block & (s.kv_block - 1)) != 0) {
                        return make_error(Status::NoDataConflict, "kv-kvrot-block-pow2",
                                          "kv-rot-entropy rotation requires power-of-two block");
                    }
                }
            } else if (s.kv_codec == "kv-mixed-precision") {
                if (s.kv_bits != 0 || s.kv_rank != 0) {
                    return make_error(Status::NoDataConflict, "kv-kvmp-fields",
                                      "kv-mixed-precision forbids kv.bits and kv.rank");
                }
                if (s.kv_block != 0) {
                    if (s.kv_block < 8 || s.kv_block > 4096) {
                        return make_error(Status::NoDataOutOfRange, "kv.block",
                                          "kv-mixed-precision block must be 0 or 8..4096");
                    }
                    if ((s.kv_block & (s.kv_block - 1)) != 0) {
                        return make_error(Status::NoDataConflict, "kv-kvmp-block-pow2",
                                          "kv-mixed-precision tile requires power-of-two block");
                    }
                }
            }
        }
    }
    if (s.adaptive_tuner == "bounded" && s.quiet_hours_policy != "fail_closed") {
        return make_error(Status::NoDataConflict, "adaptive-tuner-quiet-policy",
                          "bounded adaptive tuner requires fail_closed quiet policy");
    }
    if (s.quiet_hours_policy != "fail_closed") {
        if (!provenance) {
            return make_error(Status::RedQuietPolicyLayer, "scheduler.quiet_hours_policy",
                              "quiet policy has no provenance");
        }
        auto it = provenance->find("scheduler.quiet_hours_policy");
        if (it == provenance->end()) {
            return make_error(Status::RedQuietPolicyLayer, "scheduler.quiet_hours_policy",
                              "quiet policy provenance missing");
        }
        const Layer layer = it->second.layer;
        if (layer != Layer::Env && layer != Layer::Request) {
            return make_error(Status::RedQuietPolicyLayer, "scheduler.quiet_hours_policy",
                              "persisted profile cannot enable quiet override/dev mode");
        }
    }
    return Error{};
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, self-contained)
// ---------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

std::string sha256_impl(std::string_view data) {
    static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto process_block = [&](const unsigned char * block) {
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4u]) << 24) |
                   (static_cast<uint32_t>(block[i * 4u + 1u]) << 16) |
                   (static_cast<uint32_t>(block[i * 4u + 2u]) << 8) |
                   static_cast<uint32_t>(block[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^
                                (w[i - 15u] >> 3);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^
                                (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::string padded(data);
    padded.push_back(static_cast<char>(0x80));
    while ((padded.size() % 64u) != 56u) {
        padded.push_back('\0');
    }
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    for (int shift = 56; shift >= 0; shift -= 8) {
        padded.push_back(static_cast<char>((bit_len >> shift) & 0xffULL));
    }
    for (size_t off = 0; off < padded.size(); off += 64u) {
        process_block(reinterpret_cast<const unsigned char *>(padded.data() + off));
    }
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(word >> shift) & 0xfu]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Built-in named profiles
// ---------------------------------------------------------------------------

const std::map<std::string, Patch> & builtin_profiles() {
    static const std::map<std::string, Patch> profiles = {
            {"default", Patch{}},
            {"balanced", Patch{
                    {"inference.threads_decode", make_int(8)},
                    {"inference.threads_prefill", make_int(8)},
                    {"inference.n_ctx", make_int(8192)},
                    {"inference.n_batch", make_int(2048)},
                    {"inference.n_ubatch", make_int(512)},
                    {"inference.n_gpu_layers", make_int(99)},
                    {"inference.flash_attn", make_bool(true)},
                    {"inference.kv_cache_type", make_string("q8_0")},
                    {"scheduler.max_parallel_sessions", make_int(4)},
                    {"scheduler.chunk_prefill_tokens", make_int(512)},
                    {"scheduler.vram_usable_fraction", make_double(0.88)},
                    {"scheduler.adaptive_tuner", make_string("shadow")},
            }},
            {"low-memory", Patch{
                    {"inference.threads_decode", make_int(4)},
                    {"inference.threads_prefill", make_int(4)},
                    {"inference.n_ctx", make_int(4096)},
                    {"inference.n_batch", make_int(512)},
                    {"inference.n_ubatch", make_int(256)},
                    {"inference.n_gpu_layers", make_int(0)},
                    {"inference.flash_attn", make_bool(false)},
                    {"inference.kv_cache_type", make_string("q4_0")},
                    {"scheduler.max_parallel_sessions", make_int(1)},
                    {"scheduler.chunk_prefill_tokens", make_int(128)},
                    {"scheduler.vram_usable_fraction", make_double(0.75)},
                    {"context.reserve_tokens", make_int(256)},
                    {"context.prefix_cache_entries", make_int(4)},
                    {"context.zone_a_ratio", make_double(0.10)},
                    {"context.zone_b_ratio", make_double(0.20)},
                    {"context.zone_c_ratio", make_double(0.40)},
                    {"context.zone_d_ratio", make_double(0.30)},
            }},
            {"latency", Patch{
                    {"inference.threads_decode", make_int(8)},
                    {"inference.threads_prefill", make_int(8)},
                    {"inference.n_ctx", make_int(4096)},
                    {"inference.n_batch", make_int(1024)},
                    {"inference.n_ubatch", make_int(512)},
                    {"inference.n_gpu_layers", make_int(99)},
                    {"inference.flash_attn", make_bool(true)},
                    {"inference.kv_cache_type", make_string("q8_0")},
                    {"scheduler.max_parallel_sessions", make_int(2)},
                    {"scheduler.chunk_prefill_tokens", make_int(256)},
                    {"context.reserve_tokens", make_int(256)},
                    {"context.prefix_cache_entries", make_int(8)},
            }},
            {"quality", Patch{
                    {"inference.threads_decode", make_int(8)},
                    {"inference.threads_prefill", make_int(8)},
                    {"inference.n_ctx", make_int(16384)},
                    {"inference.n_batch", make_int(2048)},
                    {"inference.n_ubatch", make_int(512)},
                    {"inference.n_gpu_layers", make_int(99)},
                    {"inference.flash_attn", make_bool(true)},
                    {"inference.kv_cache_type", make_string("f16")},
                    {"scheduler.max_parallel_sessions", make_int(2)},
                    {"scheduler.chunk_prefill_tokens", make_int(512)},
                    {"loop.enabled", make_bool(true)},
                    // Opt-in safe dial, not a quality-gain claim: mode 2 at
                    // alpha 0.01 was matched-baseline parity (2.9137 vs
                    // 2.9313 mean NLL) while the shipped alpha 0.35 was worse
                    // than baseline for modes 2/3/4 (R413, descriptive only).
                    {"loop.mode", make_string("heun_rk2_midpoint")},
                    {"loop.n_loops", make_int(2)},
                    {"loop.alpha_0", make_double(0.01)},
                    {"loop.decay_gamma", make_double(0.9)},
                    {"loop.norm_match", make_bool(false)},
                    {"loop.adaptive_depth", make_bool(true)},
                    {"loop.max_kv_ratio", make_double(1.25)},
                    {"hop.enabled", make_bool(true)},
                    {"hop.max_hops", make_int(2)},
                    {"hop.min_delta_cos", make_double(0.05)},
                    {"hop.rms_ratio_min", make_double(0.5)},
                    {"hop.rms_ratio_max", make_double(2.0)},
                    {"hop.rollback_on_reject", make_bool(true)},
                    {"hop.require_hidden_taps", make_bool(true)},
                    {"dola.enabled", make_bool(true)},
                    {"dola.early_exit_layer", make_int(16)},
                    {"dola.alpha", make_double(0.4)},
                    {"dola.temperature", make_double(0.7)},
                    {"dola.candidate_top_k", make_int(8)},
                    {"context.reserve_tokens", make_int(1024)},
                    {"context.prefix_cache_entries", make_int(16)},
            }},
            {"cpu-safe", Patch{
                    {"inference.threads_decode", make_int(4)},
                    {"inference.threads_prefill", make_int(4)},
                    {"inference.n_ctx", make_int(4096)},
                    {"inference.n_batch", make_int(512)},
                    {"inference.n_ubatch", make_int(256)},
                    {"inference.n_gpu_layers", make_int(0)},
                    {"inference.flash_attn", make_bool(false)},
                    {"inference.kv_cache_type", make_string("f16")},
                    {"scheduler.max_parallel_sessions", make_int(1)},
                    {"scheduler.chunk_prefill_tokens", make_int(128)},
                    {"context.reserve_tokens", make_int(256)},
                    {"context.prefix_cache_entries", make_int(4)},
            }},
    };
    return profiles;
}

// ---------------------------------------------------------------------------
// JSON subset parser (objects, strings, numbers, bool, null, arrays)
// ---------------------------------------------------------------------------

enum class JsonKind { Null, Bool, Int, Double, String, Object, Array };

struct JsonValue {
    JsonKind kind = JsonKind::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<std::pair<std::string, JsonValue>> obj;
    std::vector<JsonValue> arr;
};

const JsonValue * json_object_get(const JsonValue & obj, const std::string & key) {
    if (obj.kind != JsonKind::Object) {
        return nullptr;
    }
    for (const auto & kv : obj.obj) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void append_utf8(std::string * out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class JsonParser {
public:
    JsonParser(std::string_view src, uint32_t max_depth)
        : src_(src), max_depth_(max_depth) {}

    bool parse(JsonValue * out) {
        skip_ws();
        if (eof()) {
            return fail(Status::NoDataTruncated, std::string(), "empty-input");
        }
        if (!parse_value(out, 0u)) {
            return false;
        }
        skip_ws();
        if (!eof()) {
            return fail(Status::NoDataParseError, std::string(), "trailing-bytes");
        }
        return true;
    }

    const Error & error() const { return error_; }

private:
    bool eof() const { return pos_ >= src_.size(); }

    bool fail(Status status, std::string key, std::string detail) {
        if (error_.ok()) {
            error_ = make_error(status, std::move(key), std::move(detail));
        }
        return false;
    }

    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue * out, uint32_t depth) {
        skip_ws();
        if (eof()) {
            return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
        }
        const char c = src_[pos_];
        if (c == '{') {
            if (depth + 1u > max_depth_) {
                return fail(Status::NoDataDepthExceeded, std::string(), "json-depth");
            }
            return parse_object(out, depth + 1u);
        }
        if (c == '[') {
            if (depth + 1u > max_depth_) {
                return fail(Status::NoDataDepthExceeded, std::string(), "json-depth");
            }
            return parse_array(out, depth + 1u);
        }
        if (c == '"') {
            out->kind = JsonKind::String;
            return parse_string(&out->s);
        }
        if (c == 't') {
            return parse_literal("true", out, JsonKind::Bool, true);
        }
        if (c == 'f') {
            return parse_literal("false", out, JsonKind::Bool, false);
        }
        if (c == 'n') {
            return parse_literal("null", out, JsonKind::Null, false);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return fail(Status::NoDataParseError, std::string(), "unexpected-character");
    }

    bool parse_literal(std::string_view lit, JsonValue * out, JsonKind kind, bool b) {
        if (pos_ + lit.size() > src_.size()) {
            return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
        }
        if (src_.substr(pos_, lit.size()) != lit) {
            return fail(Status::NoDataParseError, std::string(), "invalid-literal");
        }
        pos_ += lit.size();
        out->kind = kind;
        out->b = b;
        return true;
    }

    bool parse_hex4(uint32_t * out) {
        if (pos_ + 4u > src_.size()) {
            for (size_t i = pos_; i < src_.size(); ++i) {
                if (hex_val(src_[i]) < 0) {
                    return fail(Status::NoDataParseError, std::string(), "invalid-hex-escape");
                }
            }
            return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
        }
        uint32_t v = 0;
        for (size_t i = 0; i < 4u; ++i) {
            const int h = hex_val(src_[pos_ + i]);
            if (h < 0) {
                return fail(Status::NoDataParseError, std::string(), "invalid-hex-escape");
            }
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        pos_ += 4u;
        *out = v;
        return true;
    }

    bool parse_string(std::string * out) {
        if (eof() || src_[pos_] != '"') {
            return fail(Status::NoDataParseError, std::string(), "expected-quote");
        }
        ++pos_;
        out->clear();
        while (true) {
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unterminated-string");
            }
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return fail(Status::NoDataParseError, std::string(), "control-char-in-string");
            }
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                continue;
            }
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
            const char esc = src_[pos_++];
            switch (esc) {
            case '"': out->push_back('"'); break;
            case '\\': out->push_back('\\'); break;
            case '/': out->push_back('/'); break;
            case 'b': out->push_back('\b'); break;
            case 'f': out->push_back('\f'); break;
            case 'n': out->push_back('\n'); break;
            case 'r': out->push_back('\r'); break;
            case 't': out->push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parse_hex4(&cp)) {
                    return false;
                }
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (pos_ + 2u > src_.size()) {
                        return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
                    }
                    if (src_[pos_] != '\\' || src_[pos_ + 1u] != 'u') {
                        return fail(Status::NoDataParseError, std::string(), "lone-surrogate");
                    }
                    pos_ += 2u;
                    uint32_t lo = 0;
                    if (!parse_hex4(&lo)) {
                        return false;
                    }
                    if (lo < 0xDC00u || lo > 0xDFFFu) {
                        return fail(Status::NoDataParseError, std::string(), "invalid-low-surrogate");
                    }
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return fail(Status::NoDataParseError, std::string(), "lone-low-surrogate");
                }
                append_utf8(out, cp);
                break;
            }
            default:
                return fail(Status::NoDataParseError, std::string(), "invalid-escape");
            }
        }
    }

    bool parse_number(JsonValue * out) {
        const size_t start = pos_;
        if (src_[pos_] == '-') {
            ++pos_;
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
        }
        if (src_[pos_] < '0' || src_[pos_] > '9') {
            return fail(Status::NoDataParseError, std::string(), "invalid-number");
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                return fail(Status::NoDataParseError, std::string(), "leading-zero");
            }
        } else {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }
        bool is_int = true;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_int = false;
            ++pos_;
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
            if (src_[pos_] < '0' || src_[pos_] > '9') {
                return fail(Status::NoDataParseError, std::string(), "invalid-fraction");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_int = false;
            ++pos_;
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
            if (src_[pos_] == '+' || src_[pos_] == '-') {
                ++pos_;
                if (eof()) {
                    return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
                }
            }
            if (src_[pos_] < '0' || src_[pos_] > '9') {
                return fail(Status::NoDataParseError, std::string(), "invalid-exponent");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }
        const std::string token(src_.substr(start, pos_ - start));
        if (is_int) {
            int64_t value = 0;
            if (!parse_int64_strict(token, &value)) {
                return fail(Status::NoDataParseError, std::string(), "number-overflow");
            }
            out->kind = JsonKind::Int;
            out->i = value;
            return true;
        }
        double d = 0.0;
        if (!parse_double_strict(token, &d)) {
            return fail(Status::NoDataParseError, std::string(), "invalid-number");
        }
        if (!std::isfinite(d)) {
            return fail(Status::NoDataParseError, std::string(), "number-range");
        }
        out->kind = JsonKind::Double;
        out->d = d;
        return true;
    }

    bool parse_object(JsonValue * out, uint32_t depth) {
        ++pos_; // '{'
        out->kind = JsonKind::Object;
        skip_ws();
        if (eof()) {
            return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
        }
        if (src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
            if (src_[pos_] != '"') {
                return fail(Status::NoDataParseError, std::string(), "expected-object-key");
            }
            std::string key;
            if (!parse_string(&key)) {
                return false;
            }
            skip_ws();
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
            if (src_[pos_] != ':') {
                return fail(Status::NoDataParseError, std::string(), "expected-colon");
            }
            ++pos_;
            JsonValue child;
            if (!parse_value(&child, depth)) {
                return false;
            }
            for (const auto & kv : out->obj) {
                if (kv.first == key) {
                    return fail(Status::NoDataDuplicateKey, key, "duplicate-key");
                }
            }
            out->obj.emplace_back(std::move(key), std::move(child));
            skip_ws();
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
            const char sep = src_[pos_++];
            if (sep == ',') {
                continue;
            }
            if (sep == '}') {
                return true;
            }
            return fail(Status::NoDataParseError, std::string(), "expected-comma-or-brace");
        }
    }

    bool parse_array(JsonValue * out, uint32_t depth) {
        ++pos_; // '['
        out->kind = JsonKind::Array;
        skip_ws();
        if (eof()) {
            return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
        }
        if (src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue child;
            if (!parse_value(&child, depth)) {
                return false;
            }
            out->arr.push_back(std::move(child));
            skip_ws();
            if (eof()) {
                return fail(Status::NoDataTruncated, std::string(), "unexpected-eof");
            }
            const char sep = src_[pos_++];
            if (sep == ',') {
                continue;
            }
            if (sep == ']') {
                return true;
            }
            return fail(Status::NoDataParseError, std::string(), "expected-comma-or-bracket");
        }
    }

    std::string_view src_;
    size_t pos_ = 0;
    uint32_t max_depth_ = kDefaultMaxJsonDepth;
    Error error_;
};

// ---------------------------------------------------------------------------
// Document conversion / env parsing
// ---------------------------------------------------------------------------

bool json_to_scalar(const JsonValue & j, Value * out) {
    switch (j.kind) {
    case JsonKind::Bool: *out = Value(j.b); return true;
    case JsonKind::Int: *out = Value(j.i); return true;
    case JsonKind::Double: *out = Value(j.d); return true;
    case JsonKind::String: *out = Value(j.s); return true;
    case JsonKind::Null:
    case JsonKind::Object:
    case JsonKind::Array:
    default:
        return false;
    }
}

bool json_object_to_patch(const JsonValue & obj, const std::string & context_key,
                          Patch * patch, Error * err) {
    if (obj.kind != JsonKind::Object) {
        *err = make_error(Status::NoDataTypeMismatch, context_key, "expected-object");
        return false;
    }
    if (obj.obj.size() > kHardMaxPatchEntries) {
        *err = make_error(Status::NoDataLimitExceeded, context_key, "too-many-entries");
        return false;
    }
    for (const auto & kv : obj.obj) {
        Error key_err;
        const FieldDef * def = resolve_setting_key(kv.first, &key_err);
        if (!def) {
            *err = key_err;
            return false;
        }
        Value v;
        if (!json_to_scalar(kv.second, &v)) {
            *err = make_error(Status::NoDataTypeMismatch, kv.first, "expected-scalar-value");
            return false;
        }
        patch->emplace(kv.first, std::move(v));
    }
    Error e = validate_and_normalize_patch(patch);
    if (!e.ok()) {
        *err = e;
        return false;
    }
    return true;
}

bool validate_document_name(const std::string & name, const std::string & field_key,
                            Error * err) {
    if (value_looks_secret(name)) {
        *err = make_error(Status::RedSecretRejected, field_key, "secret-like-name");
        return false;
    }
    if (!valid_identifier(name)) {
        *err = make_error(Status::NoDataInvalidArgument, field_key, "invalid-name");
        return false;
    }
    return true;
}

bool convert_document(const JsonValue & root, Document * doc, Error * err) {
    if (root.kind != JsonKind::Object) {
        *err = make_error(Status::NoDataParseError, std::string(), "root-not-object");
        return false;
    }
    static const char * const kTopKeys[] = {
            "schema_version", "profile", "model", "settings", "profiles", "model_overrides",
    };
    for (const auto & kv : root.obj) {
        bool allowed = false;
        for (const char * k : kTopKeys) {
            if (kv.first == k) {
                allowed = true;
                break;
            }
        }
        if (!allowed) {
            if (key_looks_secret(kv.first)) {
                *err = make_error(Status::RedSecretRejected, kv.first, "secret-like-top-key");
            } else if (starts_with(kv.first, "unsafe.") || starts_with(kv.first, "bypass.") ||
                       starts_with(kv.first, "experimental.") ||
                       starts_with(kv.first, "quantum.")) {
                *err = make_error(Status::RedUnsafeOption, kv.first, "unsafe-top-level-key");
            } else {
                *err = make_error(Status::NoDataUnknownKey, kv.first, "unknown-top-level-key");
            }
            return false;
        }
    }
    Document d;
    const JsonValue * sv = json_object_get(root, "schema_version");
    if (!sv) {
        *err = make_error(Status::NoDataMissingKey, "schema_version", "missing-schema-version");
        return false;
    }
    if (sv->kind != JsonKind::Int) {
        *err = make_error(Status::NoDataTypeMismatch, "schema_version", "expected-integer");
        return false;
    }
    if (sv->i != static_cast<int64_t>(kSchemaVersion)) {
        *err = make_error(Status::NoDataUnsupportedVersion, "schema_version",
                          "unsupported-schema-version");
        return false;
    }
    d.schema_version = kSchemaVersion;

    if (const JsonValue * pv = json_object_get(root, "profile")) {
        if (pv->kind != JsonKind::String) {
            *err = make_error(Status::NoDataTypeMismatch, "profile", "expected-string");
            return false;
        }
        if (!validate_document_name(pv->s, "profile", err)) {
            return false;
        }
        d.profile = pv->s;
    }
    if (const JsonValue * mv = json_object_get(root, "model")) {
        if (mv->kind != JsonKind::String) {
            *err = make_error(Status::NoDataTypeMismatch, "model", "expected-string");
            return false;
        }
        if (!validate_document_name(mv->s, "model", err)) {
            return false;
        }
        d.model = mv->s;
    }
    if (const JsonValue * sv2 = json_object_get(root, "settings")) {
        if (!json_object_to_patch(*sv2, "settings", &d.settings, err)) {
            return false;
        }
    }
    if (const JsonValue * pv = json_object_get(root, "profiles")) {
        if (pv->kind != JsonKind::Object) {
            *err = make_error(Status::NoDataTypeMismatch, "profiles", "expected-object");
            return false;
        }
        if (pv->obj.size() > kHardMaxProfiles) {
            *err = make_error(Status::NoDataLimitExceeded, "profiles", "too-many-profiles");
            return false;
        }
        for (const auto & kv : pv->obj) {
            if (!validate_document_name(kv.first, "profiles", err)) {
                return false;
            }
            if (kv.second.kind != JsonKind::Object) {
                *err = make_error(Status::NoDataTypeMismatch, "profiles." + kv.first,
                                  "expected-object");
                return false;
            }
            Patch p;
            if (!json_object_to_patch(kv.second, "profiles." + kv.first, &p, err)) {
                return false;
            }
            d.profiles.emplace(kv.first, std::move(p));
        }
    }
    if (const JsonValue * mv = json_object_get(root, "model_overrides")) {
        if (mv->kind != JsonKind::Object) {
            *err = make_error(Status::NoDataTypeMismatch, "model_overrides", "expected-object");
            return false;
        }
        if (mv->obj.size() > kHardMaxModelOverrides) {
            *err = make_error(Status::NoDataLimitExceeded, "model_overrides",
                              "too-many-model-overrides");
            return false;
        }
        for (const auto & kv : mv->obj) {
            if (!validate_document_name(kv.first, "model_overrides", err)) {
                return false;
            }
            if (kv.second.kind != JsonKind::Object) {
                *err = make_error(Status::NoDataTypeMismatch,
                                  "model_overrides." + kv.first, "expected-object");
                return false;
            }
            Patch p;
            if (!json_object_to_patch(kv.second, "model_overrides." + kv.first, &p, err)) {
                return false;
            }
            d.model_overrides.emplace(kv.first, std::move(p));
        }
    }
    *doc = std::move(d);
    return true;
}

bool map_get(const EnvMap & env, const std::string & key, std::string * out) {
    auto it = env.find(key);
    if (it == env.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

const std::map<std::string, std::string> & env_key_map() {
    static const std::map<std::string, std::string> reverse = [] {
        std::map<std::string, std::string> m;
        for (const auto & def : schema_fields()) {
            m.emplace(env_var_for_key(def.key), def.key);
        }
        return m;
    }();
    return reverse;
}

bool parse_env_bool(const std::string & raw, bool * out) {
    const std::string v = lower_ascii(trim_ascii(raw));
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        *out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        *out = false;
        return true;
    }
    return false;
}

Error parse_env_value(const FieldDef & def, const std::string & raw, const std::string & var_name,
                      Value * out) {
    const std::string trimmed = trim_ascii(raw);
    if (trimmed.empty()) {
        return make_error(Status::NoDataTypeMismatch, def.key, "empty-env-value:" + var_name);
    }
    Value parsed;
    switch (def.kind) {
    case ValueKind::Bool: {
        bool b = false;
        if (!parse_env_bool(trimmed, &b)) {
            return make_error(Status::NoDataTypeMismatch, def.key, "invalid-bool:" + var_name);
        }
        parsed = Value(b);
        break;
    }
    case ValueKind::Int: {
        int64_t i = 0;
        if (!parse_int64_strict(trimmed, &i)) {
            return make_error(Status::NoDataTypeMismatch, def.key, "invalid-int:" + var_name);
        }
        parsed = Value(i);
        break;
    }
    case ValueKind::Double: {
        double d = 0.0;
        if (!parse_double_strict(trimmed, &d)) {
            return make_error(Status::NoDataTypeMismatch, def.key, "invalid-number:" + var_name);
        }
        parsed = Value(d);
        break;
    }
    case ValueKind::Enum:
        parsed = Value(trimmed);
        break;
    case ValueKind::Invalid:
    default:
        return make_error(Status::NoDataInvalidArgument, def.key, "invalid-schema-kind");
    }
    Value norm;
    Error e = validate_value(def, parsed, &norm);
    if (!e.ok()) {
        e.detail = var_name;
        return e;
    }
    *out = std::move(norm);
    return Error{};
}

bool put_env_value(Patch * values, std::map<std::string, std::string> * sources,
                   const std::string & key, const Value & value,
                   const std::string & source, Error * err) {
    auto it = values->find(key);
    if (it != values->end()) {
        if (!value_equal(it->second, value)) {
            *err = make_error(Status::NoDataConflict, key, "conflicting-env-values");
            return false;
        }
        return true;
    }
    values->emplace(key, value);
    sources->emplace(key, source);
    return true;
}

bool collect_env_patch(const EnvMap & env, Patch * out_values,
                       std::map<std::string, std::string> * out_sources, Error * err) {
    Patch values;
    std::map<std::string, std::string> sources;
    const auto & reverse = env_key_map();

    for (const auto & kv : env) {
        if (!starts_with(kv.first, "CYBER_LLAMA_PROFILE_")) {
            continue;
        }
        if (key_looks_secret(kv.first)) {
            *err = make_error(Status::RedSecretRejected, kv.first, "secret-like-env-key");
            return false;
        }
        auto rit = reverse.find(kv.first);
        if (rit == reverse.end()) {
            const std::string lower = lower_ascii(kv.first);
            if (lower.find("unsafe") != std::string::npos ||
                lower.find("bypass") != std::string::npos ||
                lower.find("experimental") != std::string::npos ||
                lower.find("quantum") != std::string::npos) {
                *err = make_error(Status::RedUnsafeOption, kv.first, "unsafe-env-key");
            } else {
                *err = make_error(Status::NoDataUnknownKey, kv.first, "unknown-env-key");
            }
            return false;
        }
        const std::string & field_key = rit->second;
        const FieldDef * def = find_field(field_key);
        if (!def) {
            *err = make_error(Status::NoDataUnknownKey, kv.first, "unknown-field");
            return false;
        }
        Value norm;
        Error e = parse_env_value(*def, kv.second, kv.first, &norm);
        if (!e.ok()) {
            *err = e;
            return false;
        }
        if (!put_env_value(&values, &sources, field_key, norm, "env:" + kv.first, err)) {
            return false;
        }
    }

    auto apply_legacy_int = [&](const char * var_name, const char * field_key) -> Error {
        std::string raw;
        if (!map_get(env, var_name, &raw)) {
            return Error{};
        }
        const FieldDef * def = find_field(field_key);
        if (!def) {
            return make_error(Status::NoDataUnknownKey, field_key, "unknown-field");
        }
        Value norm;
        Error e = parse_env_value(*def, raw, var_name, &norm);
        if (!e.ok()) {
            return e;
        }
        Error put_err;
        if (!put_env_value(&values, &sources, field_key, norm,
                           std::string("legacy-env:") + var_name, &put_err)) {
            return put_err;
        }
        return Error{};
    };

    Error e = apply_legacy_int("CYBER_LLAMA_SLEEP_START", "scheduler.quiet_start_hour");
    if (!e.ok()) {
        *err = e;
        return false;
    }
    e = apply_legacy_int("CYBER_LLAMA_SLEEP_END", "scheduler.quiet_end_hour");
    if (!e.ok()) {
        *err = e;
        return false;
    }

    std::string raw_dev;
    std::string raw_allow;
    const bool has_dev = map_get(env, "CYBER_LLAMA_DEV_MODE", &raw_dev);
    const bool has_allow = map_get(env, "CYBER_LLAMA_ALLOW_SLEEP_WINDOW", &raw_allow);
    if (has_dev || has_allow) {
        bool dev_on = false;
        bool allow_on = false;
        if (has_dev && !parse_env_bool(raw_dev, &dev_on)) {
            *err = make_error(Status::NoDataTypeMismatch, "CYBER_LLAMA_DEV_MODE",
                              "invalid-bool-env");
            return false;
        }
        if (has_allow && !parse_env_bool(raw_allow, &allow_on)) {
            *err = make_error(Status::NoDataTypeMismatch, "CYBER_LLAMA_ALLOW_SLEEP_WINDOW",
                              "invalid-bool-env");
            return false;
        }
        if (has_dev && has_allow && dev_on && allow_on) {
            *err = make_error(Status::NoDataConflict, "env-quiet-policy",
                              "CYBER_LLAMA_DEV_MODE and CYBER_LLAMA_ALLOW_SLEEP_WINDOW both on");
            return false;
        }
        std::string policy = "fail_closed";
        std::string source;
        if (dev_on) {
            policy = "dev_mode";
            source = "legacy-env:CYBER_LLAMA_DEV_MODE";
        } else if (allow_on) {
            policy = "override";
            source = "legacy-env:CYBER_LLAMA_ALLOW_SLEEP_WINDOW";
        } else {
            policy = "fail_closed";
            source = has_dev ? "legacy-env:CYBER_LLAMA_DEV_MODE"
                             : "legacy-env:CYBER_LLAMA_ALLOW_SLEEP_WINDOW";
        }
        if (!put_env_value(&values, &sources, "scheduler.quiet_hours_policy",
                           Value(policy), source, err)) {
            return false;
        }
    }

    *out_values = std::move(values);
    *out_sources = std::move(sources);
    return true;
}

// ---------------------------------------------------------------------------
// Profile finalization / layering
// ---------------------------------------------------------------------------

bool finalize_profile(const Settings & settings,
                      std::map<std::string, Provenance> provenance,
                      const std::string & selected_profile,
                      const std::string & selected_model,
                      ResolvedProfile * out, Error * err) {
    Error ce = validate_conflicts(settings, &provenance);
    if (!ce.ok()) {
        *err = ce;
        return false;
    }
    ResolvedProfile r;
    r.schema_version = kSchemaVersion;
    r.settings = settings;
    r.provenance = std::move(provenance);
    r.selected_profile = selected_profile;
    r.selected_model = selected_model;
    r.canonical_json = canonical_settings_json(r.settings);
    r.profile_sha256 = sha256_hex(r.canonical_json);
    r.receipt_sha256 = compute_receipt_sha256(r);
    *out = std::move(r);
    return true;
}

bool overlay_layer(Patch * values, std::map<std::string, Provenance> * provenance,
                   const Patch & raw_patch, Layer layer,
                   const std::string & default_source,
                   const std::map<std::string, std::string> * per_key_source,
                   Error * err) {
    Patch normalized = raw_patch;
    Error e = validate_and_normalize_patch(&normalized);
    if (!e.ok()) {
        *err = e;
        return false;
    }
    for (const auto & kv : normalized) {
        auto pit = provenance->find(kv.first);
        if (pit != provenance->end() && layer < pit->second.layer) {
            continue; // higher-precedence layer keeps its value
        }
        (*values)[kv.first] = kv.second;
        std::string source = default_source;
        if (per_key_source) {
            auto sit = per_key_source->find(kv.first);
            if (sit != per_key_source->end()) {
                source = sit->second;
            }
        }
        (*provenance)[kv.first] = Provenance{layer, source};
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public: status, execution class, schema helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "clean-room synthetic runtime-profile configuration prototype; "
           "classical scalar CPU only, no quantum/accelerator/live-model claim";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::NoDataUnknownKey: return "NoDataUnknownKey";
    case Status::NoDataTypeMismatch: return "NoDataTypeMismatch";
    case Status::NoDataOutOfRange: return "NoDataOutOfRange";
    case Status::NoDataNonFinite: return "NoDataNonFinite";
    case Status::NoDataInvalidEnum: return "NoDataInvalidEnum";
    case Status::NoDataConflict: return "NoDataConflict";
    case Status::NoDataParseError: return "NoDataParseError";
    case Status::NoDataTruncated: return "NoDataTruncated";
    case Status::NoDataFileTooLarge: return "NoDataFileTooLarge";
    case Status::NoDataDepthExceeded: return "NoDataDepthExceeded";
    case Status::NoDataDuplicateKey: return "NoDataDuplicateKey";
    case Status::NoDataFileUnreadable: return "NoDataFileUnreadable";
    case Status::NoDataUnknownProfile: return "NoDataUnknownProfile";
    case Status::NoDataMissingKey: return "NoDataMissingKey";
    case Status::NoDataUnsupportedVersion: return "NoDataUnsupportedVersion";
    case Status::NoDataInvalidArgument: return "NoDataInvalidArgument";
    case Status::NoDataRollbackUnavailable: return "NoDataRollbackUnavailable";
    case Status::NoDataNoProfile: return "NoDataNoProfile";
    case Status::NoDataLimitExceeded: return "NoDataLimitExceeded";
    case Status::RedUnsafeOption: return "RedUnsafeOption";
    case Status::RedSecretRejected: return "RedSecretRejected";
    case Status::RedDigestMismatch: return "RedDigestMismatch";
    case Status::RedQuietPolicyLayer: return "RedQuietPolicyLayer";
    default: return "Unknown";
    }
}

const char * status_base_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::NoDataUnknownKey: return "NODATA:unknown-key";
    case Status::NoDataTypeMismatch: return "NODATA:type-mismatch";
    case Status::NoDataOutOfRange: return "NODATA:out-of-range";
    case Status::NoDataNonFinite: return "NODATA:non-finite";
    case Status::NoDataInvalidEnum: return "NODATA:invalid-enum";
    case Status::NoDataConflict: return "NODATA:conflict";
    case Status::NoDataParseError: return "NODATA:parse-error";
    case Status::NoDataTruncated: return "NODATA:truncated";
    case Status::NoDataFileTooLarge: return "NODATA:file-too-large";
    case Status::NoDataDepthExceeded: return "NODATA:depth-exceeded";
    case Status::NoDataDuplicateKey: return "NODATA:duplicate-key";
    case Status::NoDataFileUnreadable: return "NODATA:file-unreadable";
    case Status::NoDataUnknownProfile: return "NODATA:unknown-profile";
    case Status::NoDataMissingKey: return "NODATA:missing-key";
    case Status::NoDataUnsupportedVersion: return "NODATA:unsupported-version";
    case Status::NoDataInvalidArgument: return "NODATA:invalid-argument";
    case Status::NoDataRollbackUnavailable: return "NODATA:rollback-unavailable";
    case Status::NoDataNoProfile: return "NODATA:no-profile";
    case Status::NoDataLimitExceeded: return "NODATA:limit-exceeded";
    case Status::RedUnsafeOption: return "RED:unsafe-option";
    case Status::RedSecretRejected: return "RED:secret-rejected";
    case Status::RedDigestMismatch: return "RED:digest-mismatch";
    case Status::RedQuietPolicyLayer: return "RED:quiet-policy-requires-explicit-layer";
    default: return "NODATA:unknown-status";
    }
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_nodata(Status status) noexcept {
    const int32_t v = static_cast<int32_t>(status);
    return v < 0 && v > static_cast<int32_t>(Status::RedUnsafeOption);
}
bool status_is_red(Status status) noexcept {
    const int32_t v = static_cast<int32_t>(status);
    return v <= static_cast<int32_t>(Status::RedUnsafeOption) &&
           v >= static_cast<int32_t>(Status::RedQuietPolicyLayer);
}

ValueKind value_kind(const Value & value) noexcept {
    if (std::holds_alternative<bool>(value)) return ValueKind::Bool;
    if (std::holds_alternative<int64_t>(value)) return ValueKind::Int;
    if (std::holds_alternative<double>(value)) return ValueKind::Double;
    if (std::holds_alternative<std::string>(value)) return ValueKind::Enum;
    return ValueKind::Invalid;
}

const char * value_kind_name(ValueKind kind) noexcept {
    switch (kind) {
    case ValueKind::Bool: return "bool";
    case ValueKind::Int: return "int";
    case ValueKind::Double: return "double";
    case ValueKind::Enum: return "enum";
    case ValueKind::Invalid:
    default: return "invalid";
    }
}

bool is_known_setting_key(std::string_view key) noexcept {
    return find_field(key) != nullptr;
}

bool kv_codec_is_lossless(std::string_view codec) noexcept {
    return codec == "lossless" || codec == "ckv2";
}

bool kv_codec_is_lossy(std::string_view codec) noexcept {
    return codec == "mps" || codec == "kvec" || codec == "kvql" ||
           codec == "astr" || codec == "shard" || codec == "composed" ||
           codec == "kv-rot-entropy" || codec == "kv-mixed-precision";
}

std::string env_var_for_key(std::string_view key) {
    if (!find_field(key)) {
        return std::string();
    }
    std::string out = "CYBER_LLAMA_PROFILE_";
    for (char c : key) {
        if (c == '.') {
            out.push_back('_');
        } else {
            out.push_back(upper_ascii(std::string(1u, c))[0]);
        }
    }
    return out;
}

const char * layer_name(Layer layer) noexcept {
    switch (layer) {
    case Layer::Default: return "default";
    case Layer::NamedProfile: return "named-profile";
    case Layer::File: return "file";
    case Layer::ModelOverride: return "model-override";
    case Layer::Env: return "env";
    case Layer::Request: return "request";
    default: return "unknown";
    }
}

std::string schema_manifest_json() {
    const Settings defaults{};
    std::string out = "{\"schema_version\":1,\"fields\":[";
    bool first = true;
    for (const auto & def : schema_fields()) {
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += "{\"default\":";
        out += encode_value_json(def.get(defaults));
        out += ",\"key\":";
        out += json_escape(def.key);
        if (def.kind == ValueKind::Int) {
            out += ",\"max\":";
            out += std::to_string(static_cast<int64_t>(def.max_value));
            out += ",\"min\":";
            out += std::to_string(static_cast<int64_t>(def.min_value));
        } else if (def.kind == ValueKind::Double) {
            out += ",\"max\":";
            out += format_double6(def.max_value);
            out += ",\"min\":";
            out += format_double6(def.min_value);
        } else if (def.kind == ValueKind::Enum) {
            out += ",\"enum\":[";
            bool ef = true;
            for (const auto & ev : def.enum_values) {
                if (!ef) {
                    out.push_back(',');
                }
                ef = false;
                out += json_escape(ev);
            }
            out.push_back(']');
        }
        out += ",\"type\":";
        out += json_escape(value_kind_name(def.kind));
        out.push_back('}');
    }
    out += "]}";
    return out;
}

// ---------------------------------------------------------------------------
// Public: hashing and canonical serialization
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) { return sha256_impl(data); }

std::string canonical_settings_json(const Settings & settings) {
    std::string out = "{\"schema_version\":1,\"settings\":{";
    bool first = true;
    for (const auto & def : schema_fields()) {
        const Value value = def.get(settings);
        if (def.canonical_only_non_default && value_equal(value, default_value_for(def))) {
            continue; // default-inert additive field: keep legacy digest
        }
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += json_escape(def.key);
        out.push_back(':');
        out += encode_value_json(value);
    }
    out += "}}";
    return out;
}

std::string canonical_profile_json(const ResolvedProfile & profile) {
    return canonical_settings_json(profile.settings);
}

std::string canonical_receipt_json(const ResolvedProfile & profile) {
    std::string out = "{";
    out += "\"execution_class\":\"classical-cpu-deterministic\",";
    out += "\"judge_plane\":\"unassigned\",";
    out += "\"producer_plane\":\"runtime_profiles\",";
    out += "\"profile_sha256\":";
    out += json_escape(profile.profile_sha256);
    out += ",\"provenance\":[";
    bool first = true;
    for (const auto & kv : profile.provenance) {
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += "{\"key\":";
        out += json_escape(kv.first);
        out += ",\"layer\":";
        out += json_escape(layer_name(kv.second.layer));
        out += ",\"source\":";
        out += json_escape(kv.second.source);
        out.push_back('}');
    }
    out += "],\"quiet_policy\":";
    out += json_escape(profile.settings.quiet_hours_policy);
    out += ",\"schema_version\":";
    out += std::to_string(profile.schema_version);
    out += ",\"selected_model\":";
    out += json_escape(profile.selected_model);
    out += ",\"selected_profile\":";
    out += json_escape(profile.selected_profile);
    out += ",\"status\":\"OK\"}";
    return out;
}

std::string compute_profile_sha256(const Settings & settings) {
    return sha256_hex(canonical_settings_json(settings));
}

std::string compute_receipt_sha256(const ResolvedProfile & profile) {
    return sha256_hex(canonical_receipt_json(profile));
}

bool verify_profile(const ResolvedProfile & profile, std::string * error) {
    auto fail = [&](const std::string & token) {
        if (error) {
            *error = token;
        }
        return false;
    };
    if (profile.schema_version != kSchemaVersion) {
        return fail("NODATA:unsupported-version:schema_version");
    }
    const std::string canonical = canonical_settings_json(profile.settings);
    if (canonical != profile.canonical_json) {
        return fail("RED:digest-mismatch:canonical-json");
    }
    if (sha256_hex(canonical) != profile.profile_sha256) {
        return fail("RED:digest-mismatch:profile-sha256");
    }
    // Validate every setting value/range/enum against the schema.
    for (const auto & def : schema_fields()) {
        const Value raw = def.get(profile.settings);
        Value norm;
        Error ve = validate_value(def, raw, &norm);
        if (!ve.ok() || !value_equal(norm, raw)) {
            return fail("RED:digest-mismatch:settings");
        }
    }
    // Provenance must cover exactly the schema keys with valid layer/source.
    if (profile.provenance.size() != schema_fields().size()) {
        return fail("RED:digest-mismatch:provenance");
    }
    for (const auto & def : schema_fields()) {
        auto it = profile.provenance.find(def.key);
        if (it == profile.provenance.end()) {
            return fail("RED:digest-mismatch:provenance");
        }
        const int32_t lv = static_cast<int32_t>(it->second.layer);
        if (lv < static_cast<int32_t>(Layer::Default) ||
            lv > static_cast<int32_t>(Layer::Request) || it->second.source.empty()) {
            return fail("RED:digest-mismatch:provenance");
        }
    }
    for (const auto & kv : profile.provenance) {
        if (!find_field(kv.first)) {
            return fail("RED:digest-mismatch:provenance");
        }
    }
    Error ce = validate_conflicts(profile.settings, &profile.provenance);
    if (!ce.ok()) {
        return fail(ce.token);
    }
    if (sha256_hex(canonical_receipt_json(profile)) != profile.receipt_sha256) {
        return fail("RED:digest-mismatch:receipt-sha256");
    }
    if (error) {
        error->clear();
    }
    return true;
}

// ---------------------------------------------------------------------------
// Public: JSON document loading
// ---------------------------------------------------------------------------

Outcome<Document> parse_document_json(std::string_view json, size_t max_bytes,
                                      uint32_t max_depth) {
    Outcome<Document> out;
    if (max_bytes == 0u) {
        out.error = make_error(Status::NoDataInvalidArgument, "max_bytes", "must-be-positive");
        return out;
    }
    if (max_depth == 0u) {
        out.error = make_error(Status::NoDataInvalidArgument, "max_depth", "must-be-positive");
        return out;
    }
    const size_t effective_max_bytes = std::min(max_bytes, kHardMaxFileBytes);
    const uint32_t effective_max_depth = std::min(max_depth, kHardMaxJsonDepth);
    if (json.size() > effective_max_bytes) {
        out.error = make_error(Status::NoDataFileTooLarge, std::string(), "json-exceeds-byte-cap");
        return out;
    }
    if (raw_contains_secret(json)) {
        out.error = make_error(Status::RedSecretRejected, std::string(), "secret-pattern-in-json");
        return out;
    }
    JsonParser parser(json, effective_max_depth);
    JsonValue root;
    if (!parser.parse(&root)) {
        out.error = parser.error();
        return out;
    }
    Document doc;
    Error err;
    if (!convert_document(root, &doc, &err)) {
        out.error = err;
        return out;
    }
    doc.origin = "memory";
    out.ok = true;
    out.value = std::move(doc);
    return out;
}

Outcome<Document> load_document_file(const std::string & path, size_t max_bytes,
                                     uint32_t max_depth) {
    Outcome<Document> out;
    if (path.empty()) {
        out.error = make_error(Status::NoDataFileUnreadable, "path", "empty-path");
        return out;
    }
    if (max_bytes == 0u) {
        out.error = make_error(Status::NoDataInvalidArgument, "max_bytes", "must-be-positive");
        return out;
    }
    if (max_depth == 0u) {
        out.error = make_error(Status::NoDataInvalidArgument, "max_depth", "must-be-positive");
        return out;
    }
    const size_t cap = std::min(max_bytes, kHardMaxFileBytes);
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        out.error = make_error(Status::NoDataFileUnreadable, path, "open-failed");
        return out;
    }
    std::string data;
    data.reserve(std::min<size_t>(cap, 4096u));
    char buf[4096];
    while (data.size() <= cap) {
        size_t remaining = cap + 1u - data.size();
        const size_t want = std::min<size_t>(sizeof(buf), remaining);
        if (want == 0u) {
            break;
        }
        in.read(buf, static_cast<std::streamsize>(want));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            data.append(buf, static_cast<size_t>(got));
        } else {
            break;
        }
    }
    if (in.bad()) {
        out.error = make_error(Status::NoDataFileUnreadable, path, "read-failed");
        return out;
    }
    if (data.size() > cap) {
        out.error = make_error(Status::NoDataFileTooLarge, std::string(),
                               "file-exceeds-byte-cap:" + path);
        return out;
    }
    auto parsed = parse_document_json(data, cap, max_depth);
    if (!parsed.ok) {
        out.error = parsed.error;
        return out;
    }
    parsed.value.origin = path;
    out.ok = true;
    out.value = std::move(parsed.value);
    return out;
}

// ---------------------------------------------------------------------------
// Public: resolution / merge / diff / rollback
// ---------------------------------------------------------------------------

Outcome<ResolvedProfile> resolve_profile(const Document & document,
                                        const ResolveInputs & inputs) {
    Outcome<ResolvedProfile> out;
    if (document.schema_version != kSchemaVersion) {
        out.error = make_error(Status::NoDataUnsupportedVersion, "schema_version",
                               "unsupported-document-version");
        return out;
    }
    const std::string selected_profile =
            !inputs.profile.empty() ? inputs.profile
                                    : (!document.profile.empty() ? document.profile : "default");
    if (value_looks_secret(selected_profile)) {
        out.error = make_error(Status::RedSecretRejected, "profile", "secret-like-profile");
        return out;
    }
    if (!valid_identifier(selected_profile)) {
        out.error = make_error(Status::NoDataInvalidArgument, "profile", "invalid-profile-name");
        return out;
    }
    const std::string selected_model =
            !inputs.model.empty() ? inputs.model : document.model;
    if (!selected_model.empty()) {
        if (value_looks_secret(selected_model)) {
            out.error = make_error(Status::RedSecretRejected, "model", "secret-like-model");
            return out;
        }
        if (!valid_identifier(selected_model)) {
            out.error = make_error(Status::NoDataInvalidArgument, "model", "invalid-model-name");
            return out;
        }
    }

    Patch values;
    std::map<std::string, Provenance> provenance;
    for (const auto & def : schema_fields()) {
        values.emplace(def.key, default_value_for(def));
        provenance.emplace(def.key, Provenance{Layer::Default, "code-default"});
    }

    Error err;
    const auto & builtins = builtin_profiles();
    auto bit = builtins.find(selected_profile);
    auto fit = document.profiles.find(selected_profile);
    if (bit == builtins.end() && fit == document.profiles.end()) {
        out.error = make_error(Status::NoDataUnknownProfile, selected_profile,
                               "profile-not-found");
        return out;
    }
    if (bit != builtins.end()) {
        if (!overlay_layer(&values, &provenance, bit->second, Layer::NamedProfile,
                           "builtin-profile:" + selected_profile, nullptr, &err)) {
            out.error = err;
            return out;
        }
    }
    if (fit != document.profiles.end()) {
        if (!overlay_layer(&values, &provenance, fit->second, Layer::NamedProfile,
                           "file-profile:" + selected_profile, nullptr, &err)) {
            out.error = err;
            return out;
        }
    }
    if (!overlay_layer(&values, &provenance, document.settings, Layer::File,
                       "file-settings", nullptr, &err)) {
        out.error = err;
        return out;
    }
    if (!selected_model.empty()) {
        auto mit = document.model_overrides.find(selected_model);
        if (mit != document.model_overrides.end()) {
            if (!overlay_layer(&values, &provenance, mit->second, Layer::ModelOverride,
                               "model-override:" + selected_model, nullptr, &err)) {
                out.error = err;
                return out;
            }
        }
    }
    Patch env_values;
    std::map<std::string, std::string> env_sources;
    if (!collect_env_patch(inputs.env, &env_values, &env_sources, &err)) {
        out.error = err;
        return out;
    }
    if (!overlay_layer(&values, &provenance, env_values, Layer::Env, "env", &env_sources,
                       &err)) {
        out.error = err;
        return out;
    }
    if (!overlay_layer(&values, &provenance, inputs.request_patch, Layer::Request,
                       "request", nullptr, &err)) {
        out.error = err;
        return out;
    }

    const Settings settings = settings_from_values(values);
    ResolvedProfile profile;
    if (!finalize_profile(settings, std::move(provenance), selected_profile, selected_model,
                          &profile, &err)) {
        out.error = err;
        return out;
    }
    out.ok = true;
    out.value = std::move(profile);
    return out;
}

Outcome<ResolvedProfile> apply_patch(const ResolvedProfile & base, Layer layer,
                                     const std::string & source, const Patch & patch) {
    Outcome<ResolvedProfile> out;
    Patch normalized = patch;
    Error err = validate_and_normalize_patch(&normalized);
    if (!err.ok()) {
        out.error = err;
        return out;
    }
    Patch values = values_from_settings(base.settings);
    std::map<std::string, Provenance> provenance = base.provenance;
    for (const auto & def : schema_fields()) {
        if (provenance.find(def.key) == provenance.end()) {
            provenance.emplace(def.key, Provenance{Layer::Default, "code-default"});
        }
    }
    const std::string src = source.empty() ? "unspecified" : source;
    for (const auto & kv : normalized) {
        auto pit = provenance.find(kv.first);
        if (pit != provenance.end() && layer < pit->second.layer) {
            continue; // higher-precedence layer wins
        }
        values[kv.first] = kv.second;
        provenance[kv.first] = Provenance{layer, src};
    }
    const Settings settings = settings_from_values(values);
    ResolvedProfile profile;
    if (!finalize_profile(settings, std::move(provenance), base.selected_profile,
                          base.selected_model, &profile, &err)) {
        out.error = err;
        return out;
    }
    out.ok = true;
    out.value = std::move(profile);
    return out;
}

Outcome<ResolvedProfile> rollback_keys(const ResolvedProfile & current,
                                       const ResolvedProfile & snapshot,
                                       const std::vector<std::string> & keys) {
    Outcome<ResolvedProfile> out;
    if (keys.empty()) {
        out.ok = true;
        out.value = current;
        return out;
    }
    Patch current_values = values_from_settings(current.settings);
    Patch snapshot_values = values_from_settings(snapshot.settings);
    std::map<std::string, Provenance> provenance = current.provenance;
    for (const std::string & key : keys) {
        Error key_err;
        const FieldDef * def = resolve_setting_key(key, &key_err);
        if (!def) {
            out.error = key_err;
            return out;
        }
        auto sit = snapshot.provenance.find(key);
        if (sit == snapshot.provenance.end()) {
            out.error = make_error(Status::NoDataMissingKey, key, "snapshot-provenance-missing");
            return out;
        }
        auto cit = current_values.find(key);
        auto svit = snapshot_values.find(key);
        if (cit == current_values.end() || svit == snapshot_values.end()) {
            out.error = make_error(Status::NoDataMissingKey, key, "snapshot-value-missing");
            return out;
        }
        cit->second = svit->second;
        provenance[key] = sit->second;
    }
    const Settings settings = settings_from_values(current_values);
    ResolvedProfile profile;
    Error err;
    if (!finalize_profile(settings, std::move(provenance), current.selected_profile,
                          current.selected_model, &profile, &err)) {
        out.error = err;
        return out;
    }
    out.ok = true;
    out.value = std::move(profile);
    return out;
}

std::vector<ProfileChange> diff_profiles(const ResolvedProfile & before,
                                        const ResolvedProfile & after) {
    const Patch bv = values_from_settings(before.settings);
    const Patch av = values_from_settings(after.settings);
    std::vector<ProfileChange> changes;
    for (const auto & def : schema_fields()) {
        auto bit = bv.find(def.key);
        auto ait = av.find(def.key);
        if (bit == bv.end() || ait == av.end()) {
            continue;
        }
        if (value_equal(bit->second, ait->second)) {
            continue;
        }
        ProfileChange ch;
        ch.key = def.key;
        ch.before = bit->second;
        ch.after = ait->second;
        auto bp = before.provenance.find(def.key);
        if (bp != before.provenance.end()) {
            ch.before_layer = layer_name(bp->second.layer);
            ch.before_source = bp->second.source;
        }
        auto ap = after.provenance.find(def.key);
        if (ap != after.provenance.end()) {
            ch.after_layer = layer_name(ap->second.layer);
            ch.after_source = ap->second.source;
        }
        changes.push_back(std::move(ch));
    }
    return changes;
}

// ---------------------------------------------------------------------------
// Public: quiet-hours gate
// ---------------------------------------------------------------------------

QuietDecision evaluate_quiet_hours(const ResolvedProfile & profile,
                                   int local_hour) noexcept {
    QuietDecision d;
    if (local_hour < 0 || local_hour > 23) {
        d.ok = false;
        d.allowed = false;
        d.token = "NODATA:invalid-local-hour";
        return d;
    }
    d.ok = true;
    const int start = profile.settings.quiet_start_hour;
    const int end = profile.settings.quiet_end_hour;
    bool quiet = false;
    if (start != end) {
        if (start < end) {
            quiet = (local_hour >= start && local_hour < end);
        } else {
            quiet = (local_hour >= start || local_hour < end);
        }
    }
    d.in_quiet_window = quiet;
    if (!quiet) {
        d.allowed = true;
        d.token = "OK";
        return d;
    }
    const std::string & policy = profile.settings.quiet_hours_policy;
    if (policy == "override") {
        d.allowed = true;
        d.token = "OK:sleep-window-override";
    } else if (policy == "dev_mode") {
        d.allowed = true;
        d.token = "OK:dev-mode";
    } else {
        d.allowed = false;
        d.token = "NODATA:local-model-forbidden-quiet-hours";
    }
    return d;
}

// ---------------------------------------------------------------------------
// Public: ProfileStore
// ---------------------------------------------------------------------------

Error ProfileStore::load_json(std::string_view json, size_t max_bytes, uint32_t max_depth) {
    auto parsed = parse_document_json(json, max_bytes, max_depth);
    if (!parsed.ok) {
        return parsed.error;
    }
    document_ = std::move(parsed.value);
    has_current_ = false;
    current_ = ResolvedProfile{};
    history_.clear();
    return Error{};
}

Error ProfileStore::load_file(const std::string & path, size_t max_bytes, uint32_t max_depth) {
    auto parsed = load_document_file(path, max_bytes, max_depth);
    if (!parsed.ok) {
        return parsed.error;
    }
    document_ = std::move(parsed.value);
    has_current_ = false;
    current_ = ResolvedProfile{};
    history_.clear();
    return Error{};
}

void ProfileStore::set_document(const Document & document) {
    document_ = document;
    has_current_ = false;
    current_ = ResolvedProfile{};
    history_.clear();
}

void ProfileStore::set_env(EnvMap env) { env_ = std::move(env); }

Error ProfileStore::resolve(const ResolveInputs & inputs) {
    EnvMap effective = env_;
    for (const auto & kv : inputs.env) {
        effective[kv.first] = kv.second;
    }
    ResolveInputs merged = inputs;
    merged.env = std::move(effective);
    auto resolved = resolve_profile(document_, merged);
    if (!resolved.ok) {
        return resolved.error;
    }
    current_ = std::move(resolved.value);
    has_current_ = true;
    history_.clear();
    return Error{};
}

Error ProfileStore::apply(Layer layer, const std::string & source, const Patch & patch) {
    if (!has_current_) {
        return make_error(Status::NoDataNoProfile, "store", "resolve-before-apply");
    }
    auto updated = apply_patch(current_, layer, source, patch);
    if (!updated.ok) {
        return updated.error;
    }
    if (history_.size() >= kDefaultMaxHistory) {
        history_.erase(history_.begin());
    }
    history_.push_back(current_);
    current_ = std::move(updated.value);
    return Error{};
}

Error ProfileStore::rollback(size_t steps) {
    if (steps == 0u) {
        return Error{};
    }
    if (!has_current_ || steps > history_.size()) {
        return make_error(Status::NoDataRollbackUnavailable, "history", "not-enough-snapshots");
    }
    const size_t keep = history_.size() - steps;
    current_ = history_[keep];
    history_.resize(keep);
    return Error{};
}

void ProfileStore::clear_history() noexcept { history_.clear(); }

std::vector<ProfileChange> ProfileStore::diff_from_previous() const {
    if (history_.empty()) {
        return {};
    }
    return diff_profiles(history_.back(), current_);
}

} // namespace runtime_profiles
} // namespace cyber_llama
