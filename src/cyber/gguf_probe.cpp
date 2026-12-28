#include "cyber_llama/gguf_probe.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace gguf_probe {

namespace {

// ---------------------------------------------------------------------------
// Small checked / endian helpers
// ---------------------------------------------------------------------------

constexpr uint8_t kGgufMagic[4] = {'G', 'G', 'U', 'F'};
constexpr uint8_t kGgufMagicBe[4] = {'F', 'U', 'G', 'G'};
constexpr uint64_t kDefaultAlignment = 32ULL;
constexpr uint64_t kMaxAlignment = (1ULL << 24);
constexpr uint64_t kMaxStoredArrayElementsHard = 4096ULL;
constexpr uint64_t kMaxLoopHintsHard = 4096ULL;
constexpr uint64_t kMaxKeyBytesHard = 1024ULL * 1024ULL;
constexpr uint64_t kMaxTensorTypeCodeHard = 65536ULL;

uint32_t bswap32(uint32_t v) noexcept {
    return ((v & 0x000000ffu) << 24u) | ((v & 0x0000ff00u) << 8u) |
           ((v & 0x00ff0000u) >> 8u) | ((v & 0xff000000u) >> 24u);
}

int32_t u32_to_i32(uint32_t u) noexcept {
    if (u <= 0x7fffffffu) {
        return static_cast<int32_t>(u);
    }
    return -1 - static_cast<int32_t>(~u);
}

int64_t u64_to_i64(uint64_t u) noexcept {
    if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return static_cast<int64_t>(u);
    }
    return -1 - static_cast<int64_t>(~u);
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

std::string lower_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Bounded little-endian reader
// ---------------------------------------------------------------------------

struct Reader {
    const uint8_t * data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    size_t limit_end = 0;
    ProbeStatus status = ProbeStatus::Ok;
    std::string detail;

    bool ok() const noexcept { return status == ProbeStatus::Ok; }

    bool fail(ProbeStatus st, std::string d) {
        if (status == ProbeStatus::Ok) {
            status = st;
            detail = std::move(d);
        }
        return false;
    }

    bool ensure(size_t n, const char * what) {
        if (!ok()) {
            return false;
        }
        if (pos > size || pos > limit_end) {
            return fail(ProbeStatus::MalformedMetadata, "cursor-out-of-range");
        }
        if (n > size - pos) {
            return fail(ProbeStatus::Truncated, std::string(what) + "-past-end");
        }
        if (n > limit_end - pos) {
            return fail(ProbeStatus::LimitExceeded, std::string(what) + "-past-metadata-limit");
        }
        return true;
    }

    bool read_u8(uint8_t & out, const char * what) {
        if (!ensure(1, what)) {
            return false;
        }
        out = data[pos++];
        return true;
    }

    bool read_u16(uint16_t & out, const char * what) {
        if (!ensure(2, what)) {
            return false;
        }
        const size_t p = pos;
        pos += 2;
        out = static_cast<uint16_t>(static_cast<uint16_t>(data[p]) |
                                    (static_cast<uint16_t>(data[p + 1]) << 8u));
        return true;
    }

    bool read_u32(uint32_t & out, const char * what) {
        if (!ensure(4, what)) {
            return false;
        }
        const size_t p = pos;
        pos += 4;
        out = static_cast<uint32_t>(data[p]) |
              (static_cast<uint32_t>(data[p + 1]) << 8u) |
              (static_cast<uint32_t>(data[p + 2]) << 16u) |
              (static_cast<uint32_t>(data[p + 3]) << 24u);
        return true;
    }

    bool read_u64(uint64_t & out, const char * what) {
        if (!ensure(8, what)) {
            return false;
        }
        const size_t p = pos;
        pos += 8;
        uint64_t v = 0;
        for (uint32_t i = 0; i < 8u; ++i) {
            v |= static_cast<uint64_t>(data[p + i]) << (8u * i);
        }
        out = v;
        return true;
    }

    bool read_i8(int8_t & out, const char * what) {
        uint8_t b = 0;
        if (!read_u8(b, what)) {
            return false;
        }
        out = (b <= 0x7fu) ? static_cast<int8_t>(b)
                           : static_cast<int8_t>(-1 - static_cast<int32_t>(~b));
        return true;
    }

    bool read_i16(int16_t & out, const char * what) {
        uint16_t b = 0;
        if (!read_u16(b, what)) {
            return false;
        }
        out = (b <= 0x7fffu) ? static_cast<int16_t>(b)
                             : static_cast<int16_t>(-1 - static_cast<int32_t>(~static_cast<uint32_t>(b)));
        return true;
    }

    bool read_i32(int32_t & out, const char * what) {
        uint32_t b = 0;
        if (!read_u32(b, what)) {
            return false;
        }
        out = u32_to_i32(b);
        return true;
    }

    bool read_i64(int64_t & out, const char * what) {
        uint64_t b = 0;
        if (!read_u64(b, what)) {
            return false;
        }
        out = u64_to_i64(b);
        return true;
    }

    bool read_f32(float & out, const char * what) {
        uint32_t bits = 0;
        if (!read_u32(bits, what)) {
            return false;
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        out = f;
        return true;
    }

    bool read_f64(double & out, const char * what) {
        uint64_t bits = 0;
        if (!read_u64(bits, what)) {
            return false;
        }
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(d));
        out = d;
        return true;
    }

    // Reads a length-prefixed string. Length is validated against max_len
    // before any cast to size_t or allocation.
    bool read_string(uint64_t max_len, std::string * out, const char * what, bool allocate) {
        uint64_t len = 0;
        if (!read_u64(len, what)) {
            return false;
        }
        if (len > max_len) {
            return fail(ProbeStatus::LimitExceeded,
                        std::string(what) + "-too-long:" + std::to_string(len));
        }
        if (pos > size || pos > limit_end) {
            return fail(ProbeStatus::MalformedMetadata, "cursor-out-of-range");
        }
        if (len > static_cast<uint64_t>(size - pos)) {
            return fail(ProbeStatus::Truncated, std::string(what) + "-past-end");
        }
        if (len > static_cast<uint64_t>(limit_end - pos)) {
            return fail(ProbeStatus::LimitExceeded, std::string(what) + "-past-metadata-limit");
        }
        const size_t n = static_cast<size_t>(len);
        if (allocate && out != nullptr) {
            out->assign(reinterpret_cast<const char *>(data + pos), n);
        }
        pos += n;
        return true;
    }
};

bool check_count_min_bytes(Reader & r, uint64_t count, uint64_t min_bytes, const char * what) {
    if (count == 0) {
        return true;
    }
    if (count > static_cast<uint64_t>(r.size - r.pos) / min_bytes) {
        return r.fail(ProbeStatus::Truncated, std::string(what) + "-past-end");
    }
    if (count > static_cast<uint64_t>(r.limit_end - r.pos) / min_bytes) {
        return r.fail(ProbeStatus::LimitExceeded, std::string(what) + "-past-metadata-limit");
    }
    return true;
}

// ---------------------------------------------------------------------------
// Typed metadata value parsing (validates all elements, stores bounded prefix)
// ---------------------------------------------------------------------------

bool parse_typed_value(Reader & r, uint32_t type_code, GgufValue & out, uint32_t depth,
                       bool store, uint64_t & nodes_used, const ProbeLimits & limits) {
    if (!r.ok()) {
        return false;
    }
    if (!gguf_type_valid(type_code)) {
        return r.fail(ProbeStatus::UnsupportedType,
                      "metadata-type:" + std::to_string(type_code));
    }
    out.type = static_cast<GgufType>(type_code);

    if (store) {
        if (nodes_used >= limits.max_stored_value_nodes) {
            store = false;
        } else {
            ++nodes_used;
        }
    }

    switch (type_code) {
        case static_cast<uint32_t>(GgufType::UInt8): {
            uint8_t v = 0;
            if (!r.read_u8(v, "value-u8")) return false;
            out.uint_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::Int8): {
            int8_t v = 0;
            if (!r.read_i8(v, "value-i8")) return false;
            out.int_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::UInt16): {
            uint16_t v = 0;
            if (!r.read_u16(v, "value-u16")) return false;
            out.uint_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::Int16): {
            int16_t v = 0;
            if (!r.read_i16(v, "value-i16")) return false;
            out.int_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::UInt32): {
            uint32_t v = 0;
            if (!r.read_u32(v, "value-u32")) return false;
            out.uint_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::Int32): {
            int32_t v = 0;
            if (!r.read_i32(v, "value-i32")) return false;
            out.int_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::Float32): {
            float v = 0.0f;
            if (!r.read_f32(v, "value-f32")) return false;
            out.float_value = static_cast<double>(v);
            break;
        }
        case static_cast<uint32_t>(GgufType::Bool): {
            uint8_t v = 0;
            if (!r.read_u8(v, "value-bool")) return false;
            if (v > 1u) {
                return r.fail(ProbeStatus::MalformedMetadata, "bool-value-not-0-or-1");
            }
            out.bool_value = (v != 0);
            break;
        }
        case static_cast<uint32_t>(GgufType::String): {
            if (!r.read_string(limits.max_string_bytes, store ? &out.string_value : nullptr,
                               "string", store)) {
                return false;
            }
            break;
        }
        case static_cast<uint32_t>(GgufType::Array): {
            if (static_cast<uint64_t>(depth) >= limits.max_array_depth) {
                return r.fail(ProbeStatus::LimitExceeded, "array-depth-exceeded");
            }
            uint32_t elem_type = 0;
            if (!r.read_u32(elem_type, "array-element-type")) return false;
            if (!gguf_type_valid(elem_type)) {
                return r.fail(ProbeStatus::UnsupportedType,
                              "array-element-type:" + std::to_string(elem_type));
            }
            uint64_t count = 0;
            if (!r.read_u64(count, "array-count")) return false;
            if (count > limits.max_array_elements) {
                return r.fail(ProbeStatus::LimitExceeded,
                              "array-count:" + std::to_string(count));
            }
            out.array_element_type = elem_type;
            out.array_count = count;

            // Every GGUF element occupies at least one byte; use as a cheap
            // guard before the element loop.
            if (r.pos > r.size || r.pos > r.limit_end) {
                return r.fail(ProbeStatus::MalformedMetadata, "cursor-out-of-range");
            }
            if (count > static_cast<uint64_t>(r.size - r.pos)) {
                return r.fail(ProbeStatus::Truncated, "array-elements-past-end");
            }
            if (count > static_cast<uint64_t>(r.limit_end - r.pos)) {
                return r.fail(ProbeStatus::LimitExceeded, "array-elements-past-metadata-limit");
            }

            const size_t store_cap = store
                    ? static_cast<size_t>(limits.max_stored_array_elements)
                    : 0u;
            for (uint64_t i = 0; i < count; ++i) {
                const bool store_elem = store && i < store_cap &&
                                        nodes_used < limits.max_stored_value_nodes;
                GgufValue elem;
                if (!parse_typed_value(r, elem_type, elem, depth + 1u, store_elem,
                                       nodes_used, limits)) {
                    return false;
                }
                if (store_elem) {
                    out.array_values.push_back(std::move(elem));
                }
            }
            break;
        }
        case static_cast<uint32_t>(GgufType::UInt64): {
            uint64_t v = 0;
            if (!r.read_u64(v, "value-u64")) return false;
            out.uint_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::Int64): {
            int64_t v = 0;
            if (!r.read_i64(v, "value-i64")) return false;
            out.int_value = v;
            break;
        }
        case static_cast<uint32_t>(GgufType::Float64): {
            double v = 0.0;
            if (!r.read_f64(v, "value-f64")) return false;
            out.float_value = v;
            break;
        }
        default:
            return r.fail(ProbeStatus::UnsupportedType,
                          "metadata-type:" + std::to_string(type_code));
    }
    return true;
}

// ---------------------------------------------------------------------------
// Hints / lookup helpers
// ---------------------------------------------------------------------------

const GgufValue * find_value(const std::vector<MetadataEntry> & entries, const std::string & key) {
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        if (it->key == key) {
            return &it->value;
        }
    }
    return nullptr;
}

std::optional<std::string> lookup_string(const std::vector<MetadataEntry> & entries,
                                         const std::string & key) {
    const GgufValue * v = find_value(entries, key);
    if (v == nullptr || v->type != GgufType::String) {
        return std::nullopt;
    }
    return v->string_value;
}

std::optional<uint64_t> lookup_u64(const std::vector<MetadataEntry> & entries,
                                   const std::string & key) {
    const GgufValue * v = find_value(entries, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    uint64_t out = 0;
    if (!v->as_u64(&out)) {
        return std::nullopt;
    }
    return out;
}

std::optional<uint64_t> lookup_u64_alias(const std::vector<MetadataEntry> & entries,
                                         const std::string & prefix,
                                         const std::vector<std::string> & suffixes) {
    for (const auto & suffix : suffixes) {
        auto v = lookup_u64(entries, prefix + suffix);
        if (v.has_value()) {
            return v;
        }
    }
    return std::nullopt;
}

std::optional<double> lookup_finite_f64(const std::vector<MetadataEntry> & entries,
                                        const std::string & key) {
    const GgufValue * v = find_value(entries, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    double out = 0.0;
    if (!v->as_f64(&out) || !std::isfinite(out)) {
        return std::nullopt;
    }
    return out;
}

std::optional<bool> lookup_bool(const std::vector<MetadataEntry> & entries,
                                const std::string & key) {
    const GgufValue * v = find_value(entries, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    bool out = false;
    if (!v->as_bool(&out)) {
        return std::nullopt;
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

std::string json_nodata(const char * token) {
    return std::string("\"NODATA:") + token + "\"";
}

std::string canonical_double(double v) {
    if (!std::isfinite(v)) {
        return std::string("\"NODATA:non-finite\"");
    }
    if (v == 0.0) {
        return "0";
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(17) << v;
    return oss.str();
}

std::string json_optional_u64(const std::optional<uint64_t> & v) {
    if (!v.has_value()) {
        return json_nodata("missing");
    }
    return std::to_string(*v);
}

std::string json_optional_u32(const std::optional<uint32_t> & v) {
    if (!v.has_value()) {
        return json_nodata("missing");
    }
    return std::to_string(*v);
}

std::string json_optional_string(const std::optional<std::string> & v) {
    if (!v.has_value()) {
        return json_nodata("missing");
    }
    return json_escape(*v);
}

std::string json_optional_double(const std::optional<double> & v) {
    if (!v.has_value()) {
        return json_nodata("missing");
    }
    return canonical_double(*v);
}

std::string json_optional_bool(const std::optional<bool> & v) {
    if (!v.has_value()) {
        return json_nodata("missing");
    }
    return *v ? "true" : "false";
}

std::string format_hint_value(const GgufValue & v) {
    switch (v.type) {
        case GgufType::UInt8:
        case GgufType::UInt16:
        case GgufType::UInt32:
        case GgufType::UInt64:
            return std::to_string(v.uint_value);
        case GgufType::Int8:
        case GgufType::Int16:
        case GgufType::Int32:
        case GgufType::Int64:
            return std::to_string(v.int_value);
        case GgufType::Float32:
        case GgufType::Float64:
            return canonical_double(v.float_value);
        case GgufType::Bool:
            return v.bool_value ? "true" : "false";
        case GgufType::String:
            return v.string_value;
        case GgufType::Array:
            return "array:" + std::to_string(v.array_count);
        default:
            return std::string("NODATA:unknown");
    }
}

CapabilityDescriptor extract_descriptor(const std::vector<MetadataEntry> & entries,
                                        uint64_t tensor_count, uint64_t kv_count,
                                        const std::map<uint32_t, uint64_t> & type_hist,
                                        uint64_t max_loop_hints, bool & loop_truncated) {
    CapabilityDescriptor d;
    loop_truncated = false;

    d.architecture = lookup_string(entries, "general.architecture");
    d.name = lookup_string(entries, "general.name");
    d.metadata_kv_count = kv_count;
    d.tensor_count = tensor_count;

    if (d.architecture.has_value()) {
        const std::string p = *d.architecture + ".";
        d.block_count = lookup_u64_alias(entries, p, {"block_count", "layer_count"});
        d.embedding_length = lookup_u64(entries, p + "embedding_length");
        d.head_count = lookup_u64(entries, p + "attention.head_count");

        const GgufValue * hkv = find_value(entries, p + "attention.head_count_kv");
        if (hkv != nullptr) {
            uint64_t scalar = 0;
            if (hkv->as_u64(&scalar)) {
                d.head_count_kv = scalar;
            } else if (hkv->type == GgufType::Array &&
                       hkv->array_values.size() == hkv->array_count) {
                std::vector<uint64_t> per_layer;
                per_layer.reserve(hkv->array_values.size());
                bool all_u64 = true;
                for (const auto & elem : hkv->array_values) {
                    uint64_t n = 0;
                    if (!elem.as_u64(&n)) {
                        all_u64 = false;
                        break;
                    }
                    per_layer.push_back(n);
                }
                if (all_u64) {
                    d.head_count_kv_per_layer = std::move(per_layer);
                }
            }
        }

        d.head_dim_k = lookup_u64(entries, p + "attention.key_length");
        d.head_dim_v = lookup_u64(entries, p + "attention.value_length");
        d.context_length = lookup_u64(entries, p + "context_length");
        d.vocab_size = lookup_u64(entries, p + "vocab_size");
        if (!d.vocab_size.has_value()) {
            const GgufValue * toks = find_value(entries, "tokenizer.ggml.tokens");
            if (toks != nullptr && toks->type == GgufType::Array) {
                d.vocab_size = toks->array_count;
            }
        }
        d.sliding_window = lookup_u64(entries, p + "attention.sliding_window");

        d.rope_dimension_count = lookup_u64(entries, p + "rope.dimension_count");
        d.rope_freq_base = lookup_finite_f64(entries, p + "rope.freq_base");
        d.rope_freq_scale = lookup_finite_f64(entries, p + "rope.freq_scale");
        d.rope_scaling_type = lookup_string(entries, p + "rope.scaling.type");

        d.expert_count = lookup_u64_alias(
                entries, p, {"expert_count", "moe.expert_count", "n_expert"});
        d.expert_used_count = lookup_u64_alias(
                entries, p, {"expert_used_count", "moe.expert_used_count", "n_expert_used"});
        if (d.expert_count.has_value() || d.expert_used_count.has_value()) {
            const uint64_t ec = d.expert_count.value_or(0);
            const uint64_t eu = d.expert_used_count.value_or(0);
            d.moe = (ec > 0 || eu > 0);
        }

        d.ssm_conv_kernel = lookup_u64(entries, p + "ssm.conv_kernel");
        d.ssm_group_count = lookup_u64(entries, p + "ssm.group_count");
        d.ssm_inner_size = lookup_u64(entries, p + "ssm.inner_size");
        d.ssm_state_size = lookup_u64(entries, p + "ssm.state_size");
        d.ssm_dt_rank = lookup_u64(entries, p + "ssm.time_step_rank");

        const auto explicit_recurrent = lookup_bool(entries, p + "recurrent");
        bool has_ssm_key = d.ssm_conv_kernel.has_value() || d.ssm_group_count.has_value() ||
                           d.ssm_inner_size.has_value() || d.ssm_state_size.has_value() ||
                           d.ssm_dt_rank.has_value();
        if (!has_ssm_key) {
            const std::string ssm_prefix = p + "ssm.";
            for (const auto & e : entries) {
                if (e.key.compare(0, ssm_prefix.size(), ssm_prefix) == 0) {
                    has_ssm_key = true;
                    break;
                }
            }
        }
        if (has_ssm_key) {
            d.recurrent = true;
        } else if (explicit_recurrent.has_value()) {
            d.recurrent = *explicit_recurrent;
        }
    }

    // Quantization hint from general.file_type.
    const auto ft = lookup_u64(entries, "general.file_type");
    if (ft.has_value() && *ft <= std::numeric_limits<uint32_t>::max()) {
        const uint32_t code = static_cast<uint32_t>(*ft);
        d.file_type = code;
        const char * qname = quantization_hint_from_file_type(code);
        if (qname != nullptr) {
            d.quantization = std::string(qname);
        }
    }

    // Tensor type histogram / dominant hint.
    uint64_t total_tensors = 0;
    uint32_t dominant_code = 0;
    uint64_t dominant_count = 0;
    bool have_dominant = false;
    for (const auto & kv : type_hist) {
        d.tensor_type_histogram.emplace_back(kv.first, kv.second);
        total_tensors += kv.second;
        if (!have_dominant || kv.second > dominant_count) {
            have_dominant = true;
            dominant_code = kv.first;
            dominant_count = kv.second;
        }
    }
    (void)total_tensors;
    if (have_dominant) {
        d.dominant_tensor_type_code = dominant_code;
        const char * tname = tensor_type_hint_name(dominant_code);
        if (tname != nullptr) {
            d.dominant_tensor_type = std::string(tname);
        }
    }

    // Loop-related keys: sorted by key for deterministic output.
    std::vector<LoopHint> hints;
    for (const auto & e : entries) {
        const std::string lowered = lower_ascii(e.key);
        if (lowered.find("loop") != std::string::npos) {
            LoopHint h;
            h.key = e.key;
            h.value = format_hint_value(e.value);
            hints.push_back(std::move(h));
        }
    }
    std::sort(hints.begin(), hints.end(), [](const LoopHint & a, const LoopHint & b) {
        if (a.key != b.key) return a.key < b.key;
        return a.value < b.value;
    });
    if (hints.size() > max_loop_hints) {
        hints.resize(static_cast<size_t>(max_loop_hints));
        loop_truncated = true;
    }
    d.loop_hints = std::move(hints);
    d.loop_hints_truncated = loop_truncated;
    return d;
}

// ---------------------------------------------------------------------------
// Result factory
// ---------------------------------------------------------------------------

ProbeResult make_error(ProbeStatus status, std::string detail) {
    ProbeResult r;
    r.status = status;
    r.reason = probe_status_reason(status);
    r.detail = std::move(detail);
    return r;
}

ProbeResult make_reader_error(const Reader & r) {
    const ProbeStatus st = (r.status == ProbeStatus::Ok)
            ? ProbeStatus::MalformedMetadata
            : r.status;
    const std::string detail = r.detail.empty() ? std::string("reader-error") : r.detail;
    return make_error(st, detail);
}

// ---------------------------------------------------------------------------
// Self-contained SHA-256
// ---------------------------------------------------------------------------

struct Sha256Ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t block[64] = {};
    size_t block_len = 0;
    uint64_t total_len = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
            0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
            0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
            0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
            0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
            0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
            0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
            0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
            0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24u) |
                   (static_cast<uint32_t>(p[4 * i + 1]) << 16u) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8u) |
                   static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0];
        uint32_t b = h[1];
        uint32_t c = h[2];
        uint32_t d = h[3];
        uint32_t e = h[4];
        uint32_t f = h[5];
        uint32_t g = h[6];
        uint32_t hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - block_len, len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == 64u) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total_len * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0u;
        while (block_len != 56u) {
            update(&zero, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8u);
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>((h[i] >> 24u) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16u) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8u) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Public status / limits / value helpers
// ---------------------------------------------------------------------------

const char * probe_status_name(ProbeStatus status) noexcept {
    switch (status) {
        case ProbeStatus::Ok: return "Ok";
        case ProbeStatus::InvalidArgument: return "InvalidArgument";
        case ProbeStatus::BadMagic: return "BadMagic";
        case ProbeStatus::ByteOrderNotLittleEndian: return "ByteOrderNotLittleEndian";
        case ProbeStatus::UnsupportedVersion: return "UnsupportedVersion";
        case ProbeStatus::Truncated: return "Truncated";
        case ProbeStatus::MalformedMetadata: return "MalformedMetadata";
        case ProbeStatus::UnsupportedType: return "UnsupportedType";
        case ProbeStatus::LimitExceeded: return "LimitExceeded";
        case ProbeStatus::FileNotFound: return "FileNotFound";
        case ProbeStatus::IoError: return "IoError";
    }
    return "InvalidArgument";
}

const char * probe_status_reason(ProbeStatus status) noexcept {
    switch (status) {
        case ProbeStatus::Ok: return "OK";
        case ProbeStatus::InvalidArgument: return "RED:invalid-argument";
        case ProbeStatus::BadMagic: return "RED:bad-magic";
        case ProbeStatus::ByteOrderNotLittleEndian: return "RED:not-little-endian";
        case ProbeStatus::UnsupportedVersion: return "RED:unsupported-version";
        case ProbeStatus::Truncated: return "RED:truncated";
        case ProbeStatus::MalformedMetadata: return "RED:malformed-metadata";
        case ProbeStatus::UnsupportedType: return "RED:unsupported-type";
        case ProbeStatus::LimitExceeded: return "RED:limit-exceeded";
        case ProbeStatus::FileNotFound: return "NODATA:file-absent";
        case ProbeStatus::IoError: return "NODATA:io-error";
    }
    return "RED:invalid-argument";
}

bool validate_probe_limits(const ProbeLimits & limits, std::string * reason) noexcept {
    auto fail = [&](const char * token) -> bool {
        if (reason != nullptr) {
            *reason = std::string("RED:") + token;
        }
        return false;
    };
    if (limits.max_metadata_bytes == 0 ||
        limits.max_metadata_bytes > kHardMaxMetadataBytes) {
        return fail("limit-metadata-bytes");
    }
    if (limits.max_string_bytes == 0 ||
        limits.max_string_bytes > limits.max_metadata_bytes) {
        return fail("limit-string-bytes");
    }
    if (limits.max_key_bytes == 0 || limits.max_key_bytes > kMaxKeyBytesHard ||
        limits.max_key_bytes > limits.max_metadata_bytes) {
        return fail("limit-key-bytes");
    }
    if (limits.max_tensor_name_bytes == 0 ||
        limits.max_tensor_name_bytes > limits.max_metadata_bytes) {
        return fail("limit-tensor-name-bytes");
    }
    if (limits.max_array_elements == 0 ||
        limits.max_array_elements > kHardMaxArrayElements) {
        return fail("limit-array-elements");
    }
    if (limits.max_array_depth == 0 || limits.max_array_depth > kHardMaxArrayDepth) {
        return fail("limit-array-depth");
    }
    if (limits.max_kv_count == 0 || limits.max_kv_count > (1ULL << 20)) {
        return fail("limit-kv-count");
    }
    if (limits.max_tensor_count == 0 || limits.max_tensor_count > (1ULL << 20)) {
        return fail("limit-tensor-count");
    }
    if (limits.max_tensor_dims == 0 || limits.max_tensor_dims > 16ULL) {
        return fail("limit-tensor-dims");
    }
    if (limits.max_tensor_type_code == 0 ||
        limits.max_tensor_type_code > kMaxTensorTypeCodeHard) {
        return fail("limit-tensor-type-code");
    }
    if (limits.max_tensor_offset == 0 || limits.max_tensor_offset > (1ULL << 60)) {
        return fail("limit-tensor-offset");
    }
    if (limits.max_dim_value == 0 || limits.max_dim_value > (1ULL << 60)) {
        return fail("limit-dim-value");
    }
    if (limits.max_stored_array_elements == 0 ||
        limits.max_stored_array_elements > kMaxStoredArrayElementsHard) {
        return fail("limit-stored-array-elements");
    }
    if (limits.max_stored_value_nodes == 0 ||
        limits.max_stored_value_nodes > kHardMaxStoredNodes) {
        return fail("limit-stored-value-nodes");
    }
    if (limits.max_loop_hints == 0 || limits.max_loop_hints > kMaxLoopHintsHard) {
        return fail("limit-loop-hints");
    }
    if (limits.max_probe_bytes == 0 || limits.max_probe_bytes > kHardMaxProbeBytes) {
        return fail("limit-probe-bytes");
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

const char * gguf_type_name(uint32_t type_code) noexcept {
    switch (type_code) {
        case 0: return "UINT8";
        case 1: return "INT8";
        case 2: return "UINT16";
        case 3: return "INT16";
        case 4: return "UINT32";
        case 5: return "INT32";
        case 6: return "FLOAT32";
        case 7: return "BOOL";
        case 8: return "STRING";
        case 9: return "ARRAY";
        case 10: return "UINT64";
        case 11: return "INT64";
        case 12: return "FLOAT64";
        default: return nullptr;
    }
}

bool gguf_type_valid(uint32_t type_code) noexcept {
    return type_code <= 12u;
}

bool GgufValue::is_integer() const noexcept {
    switch (type) {
        case GgufType::UInt8:
        case GgufType::Int8:
        case GgufType::UInt16:
        case GgufType::Int16:
        case GgufType::UInt32:
        case GgufType::Int32:
        case GgufType::UInt64:
        case GgufType::Int64:
            return true;
        default:
            return false;
    }
}

bool GgufValue::as_u64(uint64_t * out) const noexcept {
    if (out == nullptr) {
        return false;
    }
    switch (type) {
        case GgufType::UInt8:
        case GgufType::UInt16:
        case GgufType::UInt32:
        case GgufType::UInt64:
            *out = uint_value;
            return true;
        case GgufType::Int8:
        case GgufType::Int16:
        case GgufType::Int32:
        case GgufType::Int64:
            if (int_value < 0) {
                return false;
            }
            *out = static_cast<uint64_t>(int_value);
            return true;
        default:
            return false;
    }
}

bool GgufValue::as_i64(int64_t * out) const noexcept {
    if (out == nullptr) {
        return false;
    }
    switch (type) {
        case GgufType::UInt8:
        case GgufType::UInt16:
        case GgufType::UInt32:
        case GgufType::UInt64:
            if (uint_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            *out = static_cast<int64_t>(uint_value);
            return true;
        case GgufType::Int8:
        case GgufType::Int16:
        case GgufType::Int32:
        case GgufType::Int64:
            *out = int_value;
            return true;
        default:
            return false;
    }
}

bool GgufValue::as_f64(double * out) const noexcept {
    if (out == nullptr) {
        return false;
    }
    switch (type) {
        case GgufType::Float32:
        case GgufType::Float64:
            *out = float_value;
            return true;
        case GgufType::UInt8:
        case GgufType::UInt16:
        case GgufType::UInt32:
        case GgufType::UInt64:
            *out = static_cast<double>(uint_value);
            return true;
        case GgufType::Int8:
        case GgufType::Int16:
        case GgufType::Int32:
        case GgufType::Int64:
            *out = static_cast<double>(int_value);
            return true;
        default:
            return false;
    }
}

bool GgufValue::as_bool(bool * out) const noexcept {
    if (out == nullptr || type != GgufType::Bool) {
        return false;
    }
    *out = bool_value;
    return true;
}

const std::string * GgufValue::as_string() const noexcept {
    return type == GgufType::String ? &string_value : nullptr;
}

// ---------------------------------------------------------------------------
// Probe entry points
// ---------------------------------------------------------------------------

ProbeResult probe_buffer(const uint8_t * data, size_t size, const ProbeLimits & limits) {
    std::string limit_reason;
    if (!validate_probe_limits(limits, &limit_reason)) {
        return make_error(ProbeStatus::InvalidArgument, limit_reason);
    }
    if (data == nullptr && size != 0) {
        return make_error(ProbeStatus::InvalidArgument, "null-buffer");
    }
    if (size < 4) {
        return make_error(ProbeStatus::Truncated, "magic-past-end");
    }
    if (std::memcmp(data, kGgufMagic, 4) != 0) {
        if (std::memcmp(data, kGgufMagicBe, 4) == 0) {
            return make_error(ProbeStatus::ByteOrderNotLittleEndian, "magic-big-endian");
        }
        return make_error(ProbeStatus::BadMagic, "magic");
    }

    Reader r;
    r.data = data;
    r.size = size;
    r.pos = 4;
    r.limit_end = size;

    uint32_t version = 0;
    if (!r.read_u32(version, "version")) {
        return make_reader_error(r);
    }
    if (version != 2u && version != 3u) {
        const uint32_t swapped = bswap32(version);
        if (swapped == 2u || swapped == 3u) {
            return make_error(ProbeStatus::ByteOrderNotLittleEndian, "version-big-endian");
        }
        return make_error(ProbeStatus::UnsupportedVersion,
                          "version:" + std::to_string(version));
    }

    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!r.read_u64(tensor_count, "tensor-count")) {
        return make_reader_error(r);
    }
    if (!r.read_u64(kv_count, "kv-count")) {
        return make_reader_error(r);
    }
    if (kv_count > limits.max_kv_count) {
        return make_error(ProbeStatus::LimitExceeded,
                          "kv-count:" + std::to_string(kv_count));
    }
    if (tensor_count > limits.max_tensor_count) {
        return make_error(ProbeStatus::LimitExceeded,
                          "tensor-count:" + std::to_string(tensor_count));
    }

    const size_t metadata_start = r.pos;
    if (limits.max_metadata_bytes > static_cast<uint64_t>(size - metadata_start)) {
        r.limit_end = size;
    } else {
        r.limit_end = metadata_start + static_cast<size_t>(limits.max_metadata_bytes);
    }

    if (!check_count_min_bytes(r, kv_count, 13u, "kv-count")) {
        return make_reader_error(r);
    }
    if (!check_count_min_bytes(r, tensor_count, 24u, "tensor-count")) {
        return make_reader_error(r);
    }

    std::vector<MetadataEntry> entries;
    entries.reserve(static_cast<size_t>(std::min<uint64_t>(kv_count, 4096u)));
    uint64_t nodes_used = 0;

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!r.read_string(limits.max_key_bytes, &key, "metadata-key", true)) {
            return make_reader_error(r);
        }
        if (key.empty()) {
            return make_error(ProbeStatus::MalformedMetadata, "empty-metadata-key");
        }
        uint32_t type_code = 0;
        if (!r.read_u32(type_code, "metadata-type")) {
            return make_reader_error(r);
        }
        GgufValue value;
        if (!parse_typed_value(r, type_code, value, 0u, true, nodes_used, limits)) {
            return make_reader_error(r);
        }
        MetadataEntry entry;
        entry.key = std::move(key);
        entry.value = std::move(value);
        entries.push_back(std::move(entry));
    }

    // general.alignment (default 32) is used only for checked data-start math.
    uint64_t alignment = kDefaultAlignment;
    for (const auto & e : entries) {
        if (e.key == "general.alignment") {
            uint64_t a = 0;
            if (!e.value.as_u64(&a) || a == 0 || a > kMaxAlignment ||
                (a & (a - 1u)) != 0) {
                return make_error(ProbeStatus::MalformedMetadata, "general-alignment");
            }
            alignment = a;
        }
    }

    std::map<uint32_t, uint64_t> type_hist;
    uint64_t max_tensor_offset_seen = 0;

    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name;
        if (!r.read_string(limits.max_tensor_name_bytes, &name, "tensor-name", true)) {
            return make_reader_error(r);
        }
        if (name.empty()) {
            return make_error(ProbeStatus::MalformedMetadata, "empty-tensor-name");
        }
        uint32_t n_dims = 0;
        if (!r.read_u32(n_dims, "tensor-dims")) {
            return make_reader_error(r);
        }
        if (n_dims == 0) {
            return make_error(ProbeStatus::MalformedMetadata, "tensor-dims-zero");
        }
        if (static_cast<uint64_t>(n_dims) > limits.max_tensor_dims) {
            return make_error(ProbeStatus::LimitExceeded,
                              "tensor-dims:" + std::to_string(n_dims));
        }
        uint64_t product = 1;
        for (uint32_t j = 0; j < n_dims; ++j) {
            int64_t dim = 0;
            if (!r.read_i64(dim, "tensor-dim")) {
                return make_reader_error(r);
            }
            if (dim <= 0) {
                return make_error(ProbeStatus::MalformedMetadata, "tensor-dim-nonpositive");
            }
            const uint64_t udim = static_cast<uint64_t>(dim);
            if (udim > limits.max_dim_value) {
                return make_error(ProbeStatus::LimitExceeded, "tensor-dim-too-large");
            }
            if (!checked_mul_u64(product, udim, &product)) {
                return make_error(ProbeStatus::MalformedMetadata, "tensor-dim-overflow");
            }
        }
        uint32_t tensor_type = 0;
        if (!r.read_u32(tensor_type, "tensor-type")) {
            return make_reader_error(r);
        }
        if (static_cast<uint64_t>(tensor_type) > limits.max_tensor_type_code) {
            return make_error(ProbeStatus::UnsupportedType,
                              "tensor-type:" + std::to_string(tensor_type));
        }
        ++type_hist[tensor_type];
        uint64_t offset = 0;
        if (!r.read_u64(offset, "tensor-offset")) {
            return make_reader_error(r);
        }
        if (offset > limits.max_tensor_offset) {
            return make_error(ProbeStatus::LimitExceeded,
                              "tensor-offset:" + std::to_string(offset));
        }
        if (offset > max_tensor_offset_seen) {
            max_tensor_offset_seen = offset;
        }
    }

    // Checked data-section start and offset overflow (data is not read).
    const uint64_t pos64 = static_cast<uint64_t>(r.pos);
    if (pos64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - (alignment - 1u)) {
        return make_error(ProbeStatus::LimitExceeded, "data-start-overflow");
    }
    const uint64_t data_start = ((pos64 + alignment - 1u) / alignment) * alignment;
    if (max_tensor_offset_seen >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - data_start) {
        return make_error(ProbeStatus::LimitExceeded, "tensor-offset-overflow");
    }

    ProbeResult result;
    result.status = ProbeStatus::Ok;
    result.reason = probe_status_reason(ProbeStatus::Ok);
    result.bytes_consumed = static_cast<uint64_t>(r.pos);
    result.metadata = std::move(entries);

    bool loop_truncated = false;
    result.descriptor = extract_descriptor(result.metadata, tensor_count, kv_count,
                                           type_hist, limits.max_loop_hints,
                                           loop_truncated);
    result.descriptor.loop_hints_truncated = loop_truncated;
    return result;
}

ProbeResult probe_buffer(const std::vector<uint8_t> & data, const ProbeLimits & limits) {
    return probe_buffer(data.empty() ? nullptr : data.data(), data.size(), limits);
}

ProbeResult probe_file(const std::string & path, const ProbeLimits & limits) {
    if (path.empty()) {
        return make_error(ProbeStatus::InvalidArgument, "empty-path");
    }
    std::string limit_reason;
    if (!validate_probe_limits(limits, &limit_reason)) {
        return make_error(ProbeStatus::InvalidArgument, limit_reason);
    }
    errno = 0;
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        const int e = errno;
        const ProbeStatus st = (e == ENOENT || e == ENOTDIR)
                ? ProbeStatus::FileNotFound
                : ProbeStatus::IoError;
        return make_error(st, std::string("fopen:") + std::to_string(e));
    }
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return make_error(ProbeStatus::IoError, "fseek-end");
    }
    const long end = std::ftell(f);
    if (end < 0) {
        std::fclose(f);
        return make_error(ProbeStatus::IoError, "ftell");
    }
    if (std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        return make_error(ProbeStatus::IoError, "fseek-set");
    }
    const uint64_t file_size = static_cast<uint64_t>(end);
    const uint64_t want = std::min<uint64_t>(file_size, limits.max_probe_bytes);
    if (want > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        std::fclose(f);
        return make_error(ProbeStatus::LimitExceeded, "probe-bytes");
    }
    std::vector<uint8_t> buf(static_cast<size_t>(want));
    size_t got = 0;
    bool io_error = false;
    if (!buf.empty()) {
        got = std::fread(buf.data(), 1, buf.size(), f);
        io_error = (std::ferror(f) != 0);
    }
    std::fclose(f);
    if (io_error || got != buf.size()) {
        return make_error(ProbeStatus::IoError, "fread");
    }

    ProbeResult result = probe_buffer(buf.empty() ? nullptr : buf.data(), buf.size(), limits);
    result.file_size_bytes = file_size;
    result.source_path = path;
    if (result.status == ProbeStatus::Truncated && want < file_size) {
        result.detail += ";file-probe-capped";
    }
    return result;
}

// ---------------------------------------------------------------------------
// Quantization / tensor type hints
// ---------------------------------------------------------------------------

const char * quantization_hint_from_file_type(uint32_t file_type) noexcept {
    struct Entry { uint32_t code; const char * name; };
    static const Entry kTable[] = {
        {0, "F32"}, {1, "F16"}, {2, "Q4_0"}, {3, "Q4_1"}, {7, "Q8_0"},
        {8, "Q5_0"}, {9, "Q5_1"}, {10, "Q2_K"}, {11, "Q3_K_S"},
        {12, "Q3_K_M"}, {13, "Q3_K_L"}, {14, "Q4_K_S"}, {15, "Q4_K_M"},
        {16, "Q5_K_S"}, {17, "Q5_K_M"}, {18, "Q6_K"}, {19, "IQ2_XXS"},
        {20, "IQ2_XS"}, {21, "Q2_K_S"}, {22, "IQ3_XS"}, {23, "IQ3_XXS"},
        {24, "IQ1_S"}, {25, "IQ4_NL"}, {26, "IQ3_S"}, {27, "IQ3_M"},
        {28, "IQ2_S"}, {29, "IQ2_M"}, {30, "IQ4_XS"}, {31, "IQ1_M"},
        {32, "BF16"}, {36, "TQ1_0"}, {37, "TQ2_0"}, {38, "MXFP4_MOE"},
        {39, "NVFP4"}, {40, "Q1_0"},
    };
    for (const auto & e : kTable) {
        if (e.code == file_type) {
            return e.name;
        }
    }
    return nullptr;
}

const char * tensor_type_hint_name(uint32_t type_code) noexcept {
    switch (type_code) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 34: return "TQ1_0";
        case 35: return "TQ2_0";
        case 39: return "MXFP4";
        case 40: return "NVFP4";
        case 41: return "Q1_0";
        default: return nullptr;
    }
}

// ---------------------------------------------------------------------------
// Canonical JSON / missing fields / digest
// ---------------------------------------------------------------------------

std::vector<std::string> missing_capability_fields(const CapabilityDescriptor & desc) {
    std::vector<std::string> missing;
    auto chk = [&](bool present, const char * name) {
        if (!present) {
            missing.emplace_back(name);
        }
    };
    chk(desc.architecture.has_value(), "architecture");
    chk(desc.name.has_value(), "name");
    chk(desc.block_count.has_value(), "block_count");
    chk(desc.embedding_length.has_value(), "embedding_length");
    chk(desc.head_count.has_value(), "head_count");
    chk(desc.head_count_kv.has_value(), "head_count_kv");
    chk(desc.head_count_kv_per_layer.has_value(), "head_count_kv_per_layer");
    chk(desc.head_dim_k.has_value(), "head_dim_k");
    chk(desc.head_dim_v.has_value(), "head_dim_v");
    chk(desc.context_length.has_value(), "context_length");
    chk(desc.vocab_size.has_value(), "vocab_size");
    chk(desc.sliding_window.has_value(), "sliding_window");
    chk(desc.rope_dimension_count.has_value(), "rope_dimension_count");
    chk(desc.rope_freq_base.has_value(), "rope_freq_base");
    chk(desc.rope_freq_scale.has_value(), "rope_freq_scale");
    chk(desc.rope_scaling_type.has_value(), "rope_scaling_type");
    chk(desc.file_type.has_value(), "file_type");
    chk(desc.quantization.has_value(), "quantization");
    chk(desc.dominant_tensor_type_code.has_value(), "dominant_tensor_type_code");
    chk(desc.dominant_tensor_type.has_value(), "dominant_tensor_type");
    chk(desc.expert_count.has_value(), "expert_count");
    chk(desc.expert_used_count.has_value(), "expert_used_count");
    chk(desc.moe.has_value(), "moe");
    chk(desc.ssm_conv_kernel.has_value(), "ssm_conv_kernel");
    chk(desc.ssm_group_count.has_value(), "ssm_group_count");
    chk(desc.ssm_inner_size.has_value(), "ssm_inner_size");
    chk(desc.ssm_state_size.has_value(), "ssm_state_size");
    chk(desc.ssm_dt_rank.has_value(), "ssm_dt_rank");
    chk(desc.recurrent.has_value(), "recurrent");
    chk(!desc.loop_hints.empty(), "loop_hints");
    std::sort(missing.begin(), missing.end());
    return missing;
}

std::string descriptor_canonical_json(const CapabilityDescriptor & d) {
    std::vector<std::pair<std::string, std::string>> fields;

    auto add = [&](const char * name, std::string json_value) {
        fields.emplace_back(name, std::move(json_value));
    };

    add("schema", json_escape("gguf-probe-v1"));
    add("architecture", json_optional_string(d.architecture));
    add("name", json_optional_string(d.name));
    add("block_count", json_optional_u64(d.block_count));
    add("embedding_length", json_optional_u64(d.embedding_length));
    add("head_count", json_optional_u64(d.head_count));
    add("head_count_kv", json_optional_u64(d.head_count_kv));
    if (!d.head_count_kv_per_layer.has_value()) {
        add("head_count_kv_per_layer", json_nodata("missing"));
    } else {
        std::string arr = "[";
        for (size_t i = 0; i < d.head_count_kv_per_layer->size(); ++i) {
            if (i != 0) arr += ",";
            arr += std::to_string((*d.head_count_kv_per_layer)[i]);
        }
        arr += "]";
        add("head_count_kv_per_layer", std::move(arr));
    }
    add("head_dim_k", json_optional_u64(d.head_dim_k));
    add("head_dim_v", json_optional_u64(d.head_dim_v));
    add("context_length", json_optional_u64(d.context_length));
    add("vocab_size", json_optional_u64(d.vocab_size));
    add("sliding_window", json_optional_u64(d.sliding_window));
    add("rope_dimension_count", json_optional_u64(d.rope_dimension_count));
    add("rope_freq_base", json_optional_double(d.rope_freq_base));
    add("rope_freq_scale", json_optional_double(d.rope_freq_scale));
    add("rope_scaling_type", json_optional_string(d.rope_scaling_type));
    add("file_type", json_optional_u32(d.file_type));
    add("quantization", json_optional_string(d.quantization));
    add("dominant_tensor_type_code", json_optional_u32(d.dominant_tensor_type_code));
    add("dominant_tensor_type", json_optional_string(d.dominant_tensor_type));
    add("tensor_count", json_optional_u64(d.tensor_count));
    add("metadata_kv_count", json_optional_u64(d.metadata_kv_count));

    if (d.tensor_type_histogram.empty()) {
        add("tensor_type_histogram", json_nodata("missing"));
    } else {
        std::string arr = "[";
        for (size_t i = 0; i < d.tensor_type_histogram.size(); ++i) {
            if (i != 0) arr += ",";
            const auto & kv = d.tensor_type_histogram[i];
            const char * tname = tensor_type_hint_name(kv.first);
            arr += "{\"code\":" + std::to_string(kv.first);
            arr += ",\"count\":" + std::to_string(kv.second);
            arr += ",\"name\":";
            arr += (tname != nullptr) ? json_escape(tname) : json_nodata("missing");
            arr += "}";
        }
        arr += "]";
        add("tensor_type_histogram", std::move(arr));
    }

    add("expert_count", json_optional_u64(d.expert_count));
    add("expert_used_count", json_optional_u64(d.expert_used_count));
    add("moe", json_optional_bool(d.moe));
    add("ssm_conv_kernel", json_optional_u64(d.ssm_conv_kernel));
    add("ssm_group_count", json_optional_u64(d.ssm_group_count));
    add("ssm_inner_size", json_optional_u64(d.ssm_inner_size));
    add("ssm_state_size", json_optional_u64(d.ssm_state_size));
    add("ssm_dt_rank", json_optional_u64(d.ssm_dt_rank));
    add("recurrent", json_optional_bool(d.recurrent));

    if (d.loop_hints.empty()) {
        add("loop_hints", json_nodata("missing"));
    } else {
        std::string arr = "[";
        for (size_t i = 0; i < d.loop_hints.size(); ++i) {
            if (i != 0) arr += ",";
            arr += "{\"key\":" + json_escape(d.loop_hints[i].key) +
                   ",\"value\":" + json_escape(d.loop_hints[i].value) + "}";
        }
        arr += "]";
        add("loop_hints", std::move(arr));
    }
    add("loop_hints_truncated", d.loop_hints_truncated ? "true" : "false");

    std::sort(fields.begin(), fields.end(),
              [](const std::pair<std::string, std::string> & a,
                 const std::pair<std::string, std::string> & b) {
                  return a.first < b.first;
              });

    std::string out = "{";
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) out += ",";
        out += json_escape(fields[i].first);
        out += ":";
        out += fields[i].second;
    }
    out += "}";
    return out;
}

std::string result_canonical_json(const ProbeResult & result) {
    std::vector<std::pair<std::string, std::string>> fields;
    fields.emplace_back("bytes_consumed", std::to_string(result.bytes_consumed));
    fields.emplace_back("descriptor", descriptor_canonical_json(result.descriptor));
    fields.emplace_back("file_size_bytes", std::to_string(result.file_size_bytes));
    fields.emplace_back("reason", json_escape(result.reason));
    fields.emplace_back("status", json_escape(probe_status_name(result.status)));
    std::sort(fields.begin(), fields.end(),
              [](const std::pair<std::string, std::string> & a,
                 const std::pair<std::string, std::string> & b) {
                  return a.first < b.first;
              });
    std::string out = "{";
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) out += ",";
        out += json_escape(fields[i].first);
        out += ":";
        out += fields[i].second;
    }
    out += "}";
    return out;
}

std::string digest_sha256_hex(const void * data, size_t len) {
    Sha256Ctx ctx;
    if (len > 0 && data != nullptr) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    ctx.finish(digest);
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2 * i]     = hex[(digest[i] >> 4u) & 0x0fu];
        out[2 * i + 1] = hex[digest[i] & 0x0fu];
    }
    return out;
}

std::string digest_sha256_hex(const std::string & data) {
    return digest_sha256_hex(data.data(), data.size());
}

std::string descriptor_sha256(const CapabilityDescriptor & desc) {
    return digest_sha256_hex(descriptor_canonical_json(desc));
}

} // namespace gguf_probe
} // namespace cyber_llama
