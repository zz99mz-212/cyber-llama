#include "cyber_llama/gguf_vocab.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace gguf_vocab {

namespace {

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

constexpr uint8_t kGgufMagic[4] = {'G', 'G', 'U', 'F'};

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

std::string hex_byte(uint8_t b) {
    static const char * hex = "0123456789ABCDEF";
    std::string out;
    out.push_back(hex[(b >> 4u) & 0x0fu]);
    out.push_back(hex[b & 0x0fu]);
    return out;
}

int hex_nibble_upper(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string json_optional_id(const std::optional<uint32_t> & v) {
    if (!v.has_value()) {
        return "\"NODATA:unset\"";
    }
    return std::to_string(*v);
}

const char * default_reason_token(AdapterStatus status) noexcept {
    switch (status) {
        case AdapterStatus::Ok:                 return "OK";
        case AdapterStatus::NoData:             return "missing";
        case AdapterStatus::InvalidArgument:    return "invalid-argument";
        case AdapterStatus::BadMagic:           return "bad-magic";
        case AdapterStatus::UnsupportedVersion: return "unsupported-version";
        case AdapterStatus::Truncated:          return "truncated";
        case AdapterStatus::MalformedMetadata:  return "malformed-metadata";
        case AdapterStatus::UnsupportedType:    return "unsupported-type";
        case AdapterStatus::LimitExceeded:      return "limit-exceeded";
        case AdapterStatus::DuplicateId:        return "duplicate-id";
        case AdapterStatus::BadTokenType:       return "bad-token-type";
        case AdapterStatus::LengthMismatch:     return "length-mismatch";
        case AdapterStatus::MalformedMerge:     return "malformed-merge";
        case AdapterStatus::ByteCoverage:       return "byte-coverage";
        case AdapterStatus::VocabRejected:      return "vocab-rejected";
        case AdapterStatus::InvalidTokenId:     return "invalid-token-id";
        case AdapterStatus::Tamper:             return "tamper";
    }
    return "invalid-argument";
}

AdapterResult make_fail(AdapterStatus status, const std::string & token,
                        std::string detail) {
    AdapterResult r;
    r.status = status;
    r.reason = (status == AdapterStatus::NoData ? "NODATA:" : "RED:") + token;
    r.detail = std::move(detail);
    return r;
}

ExtractResult extract_fail(AdapterStatus status, const std::string & token,
                           std::string detail) {
    ExtractResult r;
    r.status = status;
    r.reason = (status == AdapterStatus::NoData ? "NODATA:" : "RED:") + token;
    r.detail = std::move(detail);
    return r;
}

// ---------------------------------------------------------------------------
// Canonical adapter receipt
// ---------------------------------------------------------------------------

std::string build_receipt_json(const AdapterResult & r) {
    std::string out;
    out.reserve(256u + r.merges.size() * 48u);
    out += "{\"format\":\"cyber_llama.gguf_vocab.v1\",\"kind\":\"";
    out += vocab_kind_name(r.kind);
    out += "\",\"model_type\":";
    if (r.model_type.empty()) {
        out += "\"NODATA:model-type\"";
    } else {
        out += json_escape(r.model_type);
    }
    out += ",\"token_count\":";
    out += std::to_string(r.vocab.size());
    out += ",\"vocab_sha256\":";
    out += json_escape(r.vocab.sha256());
    out += ",\"bos\":";
    out += json_optional_id(r.special.bos);
    out += ",\"eos\":";
    out += json_optional_id(r.special.eos);
    out += ",\"pad\":";
    out += json_optional_id(r.special.pad);
    out += ",\"unk\":";
    out += json_optional_id(r.special.unk);
    out += ",\"merges\":[";
    for (size_t i = 0; i < r.merges.size(); ++i) {
        const token_codec::BpeMerge & m = r.merges[i];
        if (i > 0) {
            out.push_back(',');
        }
        out += "{\"rank\":";
        out += std::to_string(m.rank);
        out += ",\"left\":";
        out += std::to_string(m.left);
        out += ",\"right\":";
        out += std::to_string(m.right);
        out += ",\"merged\":";
        out += std::to_string(m.merged);
        out.push_back('}');
    }
    out += "],\"merge_count\":";
    out += std::to_string(r.merges.size());
    out += ",\"byte_tokens_present\":";
    out += std::to_string(r.receipt.byte_tokens_present);
    out += ",\"bpe_base_bytes_present\":";
    out += std::to_string(r.receipt.bpe_base_bytes_present);
    out += ",\"has_complete_byte_fallback\":";
    out += r.receipt.has_complete_byte_fallback ? "true" : "false";
    out.push_back('}');
    return out;
}

// ---------------------------------------------------------------------------
// Bounded little-endian reader for the metadata extractor
// ---------------------------------------------------------------------------

struct Reader {
    const uint8_t * data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    size_t limit_end = 0;
    AdapterStatus status = AdapterStatus::Ok;
    std::string detail;

    bool ok() const noexcept { return status == AdapterStatus::Ok; }

    bool fail(AdapterStatus st, std::string d) {
        if (status == AdapterStatus::Ok) {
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
            return fail(AdapterStatus::MalformedMetadata, "cursor-out-of-range");
        }
        if (n > size - pos) {
            return fail(AdapterStatus::Truncated, std::string(what) + "-past-end");
        }
        if (n > limit_end - pos) {
            return fail(AdapterStatus::LimitExceeded,
                        std::string(what) + "-past-metadata-limit");
        }
        return true;
    }

    bool read_u8(uint8_t & out, const char * what) {
        if (!ensure(1, what)) return false;
        out = data[pos++];
        return true;
    }

    bool read_u16(uint16_t & out, const char * what) {
        if (!ensure(2, what)) return false;
        out = static_cast<uint16_t>(
                static_cast<uint16_t>(data[pos]) |
                (static_cast<uint16_t>(data[pos + 1]) << 8u));
        pos += 2;
        return true;
    }

    bool read_u32(uint32_t & out, const char * what) {
        if (!ensure(4, what)) return false;
        out = static_cast<uint32_t>(data[pos]) |
              (static_cast<uint32_t>(data[pos + 1]) << 8u) |
              (static_cast<uint32_t>(data[pos + 2]) << 16u) |
              (static_cast<uint32_t>(data[pos + 3]) << 24u);
        pos += 4;
        return true;
    }

    bool read_u64(uint64_t & out, const char * what) {
        if (!ensure(8, what)) return false;
        uint64_t v = 0;
        for (uint32_t i = 0; i < 8u; ++i) {
            v |= static_cast<uint64_t>(data[pos + i]) << (8u * i);
        }
        pos += 8;
        out = v;
        return true;
    }

    bool read_f32(float & out, const char * what) {
        uint32_t bits = 0;
        if (!read_u32(bits, what)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }

    bool read_f64(double & out, const char * what) {
        uint64_t bits = 0;
        if (!read_u64(bits, what)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }

    // Reads a string of at most max_len bytes into *out (when non-null).
    bool read_string(uint64_t max_len, std::string * out, const char * what) {
        uint64_t len = 0;
        if (!read_u64(len, what)) return false;
        if (len > max_len) {
            return fail(AdapterStatus::LimitExceeded,
                        std::string(what) + "-too-long:" + std::to_string(len));
        }
        if (pos > size || pos > limit_end) {
            return fail(AdapterStatus::MalformedMetadata, "cursor-out-of-range");
        }
        if (len > static_cast<uint64_t>(size - pos)) {
            return fail(AdapterStatus::Truncated, std::string(what) + "-past-end");
        }
        if (len > static_cast<uint64_t>(limit_end - pos)) {
            return fail(AdapterStatus::LimitExceeded,
                        std::string(what) + "-past-metadata-limit");
        }
        const size_t n = static_cast<size_t>(len);
        if (out != nullptr) {
            out->assign(reinterpret_cast<const char *>(data + pos), n);
        }
        pos += n;
        return true;
    }

    // Skips a string without allocating its payload.
    bool skip_string(const char * what) {
        uint64_t len = 0;
        if (!read_u64(len, what)) return false;
        if (pos > size || pos > limit_end) {
            return fail(AdapterStatus::MalformedMetadata, "cursor-out-of-range");
        }
        if (len > static_cast<uint64_t>(size - pos)) {
            return fail(AdapterStatus::Truncated, std::string(what) + "-past-end");
        }
        if (len > static_cast<uint64_t>(limit_end - pos)) {
            return fail(AdapterStatus::LimitExceeded,
                        std::string(what) + "-past-metadata-limit");
        }
        pos += static_cast<size_t>(len);
        return true;
    }
};

bool is_integer_type(uint32_t type) noexcept {
    switch (type) {
        case 0: case 1: case 2: case 3: case 4: case 5: case 10: case 11:
            return true;
        default:
            return false;
    }
}

bool is_float_type(uint32_t type) noexcept {
    return type == 6u || type == 12u;
}

// Reads one integer value of the given GGUF type as int64 (range-checked).
bool read_int_as_i64(Reader & r, uint32_t type, int64_t & out, const char * what) {
    switch (type) {
        case 0: { // UINT8
            uint8_t v = 0;
            if (!r.read_u8(v, what)) return false;
            out = v;
            return true;
        }
        case 1: { // INT8
            uint8_t b = 0;
            if (!r.read_u8(b, what)) return false;
            out = (b & 0x80u) ? static_cast<int64_t>(b) - 256
                             : static_cast<int64_t>(b);
            return true;
        }
        case 2: { // UINT16
            uint16_t v = 0;
            if (!r.read_u16(v, what)) return false;
            out = v;
            return true;
        }
        case 3: { // INT16
            uint16_t v = 0;
            if (!r.read_u16(v, what)) return false;
            out = (v & 0x8000u) ? static_cast<int64_t>(v) - 65536
                               : static_cast<int64_t>(v);
            return true;
        }
        case 4: { // UINT32
            uint32_t v = 0;
            if (!r.read_u32(v, what)) return false;
            out = v;
            return true;
        }
        case 5: { // INT32
            uint32_t v = 0;
            if (!r.read_u32(v, what)) return false;
            out = (v & 0x80000000u) ? static_cast<int64_t>(v) - 4294967296LL
                                   : static_cast<int64_t>(v);
            return true;
        }
        case 10: { // UINT64
            uint64_t v = 0;
            if (!r.read_u64(v, what)) return false;
            if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return r.fail(AdapterStatus::MalformedMetadata,
                              std::string(what) + "-out-of-range");
            }
            out = static_cast<int64_t>(v);
            return true;
        }
        case 11: { // INT64
            uint64_t v = 0;
            if (!r.read_u64(v, what)) return false;
            out = (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                    ? -1 - static_cast<int64_t>(~v)
                    : static_cast<int64_t>(v);
            return true;
        }
        default:
            return r.fail(AdapterStatus::UnsupportedType,
                          std::string(what) + "-integer-type:" + std::to_string(type));
    }
}

constexpr uint32_t kMaxSkipArrayElements = 1u << 24;
constexpr uint32_t kMaxArrayDepth = 32;

bool skip_value(Reader & r, uint32_t type, uint32_t depth) {
    if (!gguf_probe::gguf_type_valid(type)) {
        return r.fail(AdapterStatus::UnsupportedType,
                      "metadata-type:" + std::to_string(type));
    }
    switch (type) {
        case 0: case 1: case 7: { // U8, I8, Bool
            uint8_t v = 0;
            return r.read_u8(v, "skip");
        }
        case 2: case 3: { // U16, I16
            uint16_t v = 0;
            return r.read_u16(v, "skip");
        }
        case 4: case 5: case 6: { // U32, I32, F32
            uint32_t v = 0;
            return r.read_u32(v, "skip");
        }
        case 10: case 11: case 12: { // U64, I64, F64
            uint64_t v = 0;
            return r.read_u64(v, "skip");
        }
        case 8: { // String
            return r.skip_string("skip-string");
        }
        case 9: { // Array
            if (depth >= kMaxArrayDepth) {
                return r.fail(AdapterStatus::LimitExceeded, "array-depth");
            }
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!r.read_u32(elem_type, "skip-array-type")) return false;
            if (!gguf_probe::gguf_type_valid(elem_type)) {
                return r.fail(AdapterStatus::UnsupportedType,
                              "skip-array-element-type:" + std::to_string(elem_type));
            }
            if (!r.read_u64(count, "skip-array-count")) return false;
            if (count > kMaxSkipArrayElements) {
                return r.fail(AdapterStatus::LimitExceeded,
                              "skip-array-count:" + std::to_string(count));
            }
            if (r.pos > r.size || r.pos > r.limit_end) {
                return r.fail(AdapterStatus::MalformedMetadata, "cursor-out-of-range");
            }
            if (count > static_cast<uint64_t>(r.size - r.pos)) {
                return r.fail(AdapterStatus::Truncated, "skip-array-past-end");
            }
            if (count > static_cast<uint64_t>(r.limit_end - r.pos)) {
                return r.fail(AdapterStatus::LimitExceeded,
                              "skip-array-past-metadata-limit");
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_value(r, elem_type, depth + 1u)) return false;
            }
            return true;
        }
        default:
            return r.fail(AdapterStatus::UnsupportedType,
                          "metadata-type:" + std::to_string(type));
    }
}

// Cheap guard: every array element occupies at least min_bytes.
bool check_array_min_bytes(Reader & r, uint64_t count, uint64_t min_bytes,
                           const char * what) {
    if (count == 0) {
        return true;
    }
    if (r.pos > r.size || r.pos > r.limit_end) {
        return r.fail(AdapterStatus::MalformedMetadata, "cursor-out-of-range");
    }
    if (count > static_cast<uint64_t>(r.size - r.pos) / min_bytes) {
        return r.fail(AdapterStatus::Truncated, std::string(what) + "-past-end");
    }
    if (count > static_cast<uint64_t>(r.limit_end - r.pos) / min_bytes) {
        return r.fail(AdapterStatus::LimitExceeded,
                      std::string(what) + "-past-metadata-limit");
    }
    return true;
}

bool read_array_header(Reader & r, uint32_t & elem_type, uint64_t & count,
                       const char * what) {
    if (!r.read_u32(elem_type, what)) return false;
    if (!gguf_probe::gguf_type_valid(elem_type)) {
        return r.fail(AdapterStatus::UnsupportedType,
                      std::string(what) + "-element-type:" + std::to_string(elem_type));
    }
    if (!r.read_u64(count, what)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Tokenizer key capture
// ---------------------------------------------------------------------------

bool capture_string_array(Reader & r, std::vector<std::string> & out,
                          uint32_t cap, uint64_t max_string,
                          uint64_t max_total, const char * what) {
    uint32_t elem_type = 0;
    uint64_t count = 0;
    if (!read_array_header(r, elem_type, count, what)) return false;
    if (elem_type != 8u) { // STRING
        return r.fail(AdapterStatus::MalformedMetadata,
                      std::string(what) + "-not-string-array");
    }
    if (count > cap) {
        return r.fail(AdapterStatus::LimitExceeded,
                      std::string(what) + "-count:" + std::to_string(count));
    }
    // Each string has an 8-byte length prefix at minimum.
    if (!check_array_min_bytes(r, count, 8u, what)) return false;

    out.clear();
    out.reserve(static_cast<size_t>(count));
    uint64_t total = 0;
    for (uint64_t i = 0; i < count; ++i) {
        std::string s;
        if (!r.read_string(max_string, &s, what)) return false;
        if (s.size() > std::numeric_limits<uint64_t>::max() - total) {
            return r.fail(AdapterStatus::LimitExceeded,
                          std::string(what) + "-total-overflow");
        }
        total += static_cast<uint64_t>(s.size());
        if (total > max_total) {
            return r.fail(AdapterStatus::LimitExceeded,
                          std::string(what) + "-total-bytes:" + std::to_string(total));
        }
        out.push_back(std::move(s));
    }
    return true;
}

bool capture_score_array(Reader & r, std::vector<float> & out,
                         uint32_t cap, const char * what) {
    uint32_t elem_type = 0;
    uint64_t count = 0;
    if (!read_array_header(r, elem_type, count, what)) return false;
    if (!is_float_type(elem_type)) {
        return r.fail(AdapterStatus::UnsupportedType,
                      std::string(what) + "-element-type:" + std::to_string(elem_type));
    }
    if (count > cap) {
        return r.fail(AdapterStatus::LimitExceeded,
                      std::string(what) + "-count:" + std::to_string(count));
    }
    const uint64_t min_bytes = (elem_type == 6u) ? 4u : 8u;
    if (!check_array_min_bytes(r, count, min_bytes, what)) return false;

    out.clear();
    out.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        float v = 0.0f;
        if (elem_type == 6u) {
            if (!r.read_f32(v, what)) return false;
        } else {
            double d = 0.0;
            if (!r.read_f64(d, what)) return false;
            v = static_cast<float>(d);
        }
        out.push_back(v);
    }
    return true;
}

bool capture_token_type_array(Reader & r, std::vector<int32_t> & out,
                              uint32_t cap, const char * what) {
    uint32_t elem_type = 0;
    uint64_t count = 0;
    if (!read_array_header(r, elem_type, count, what)) return false;
    if (!is_integer_type(elem_type)) {
        return r.fail(AdapterStatus::UnsupportedType,
                      std::string(what) + "-element-type:" + std::to_string(elem_type));
    }
    if (count > cap) {
        return r.fail(AdapterStatus::LimitExceeded,
                      std::string(what) + "-count:" + std::to_string(count));
    }
    if (!check_array_min_bytes(r, count, 1u, what)) return false;

    out.clear();
    out.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        int64_t v = 0;
        if (!read_int_as_i64(r, elem_type, v, what)) return false;
        if (v < std::numeric_limits<int32_t>::min() ||
            v > std::numeric_limits<int32_t>::max()) {
            return r.fail(AdapterStatus::MalformedMetadata,
                          std::string(what) + "-out-of-range");
        }
        out.push_back(static_cast<int32_t>(v));
    }
    return true;
}

bool capture_special_id(Reader & r, uint32_t type, std::optional<uint32_t> & out,
                        const char * what) {
    int64_t v = 0;
    if (!read_int_as_i64(r, type, v, what)) return false;
    if (v == -1 || v == static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        out.reset();
        return true;
    }
    if (v < 0 || v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return r.fail(AdapterStatus::MalformedMetadata,
                      std::string(what) + "-out-of-range");
    }
    out = static_cast<uint32_t>(v);
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public status / limit helpers
// ---------------------------------------------------------------------------

const char * adapter_status_name(AdapterStatus status) noexcept {
    switch (status) {
        case AdapterStatus::Ok:                 return "Ok";
        case AdapterStatus::InvalidArgument:    return "InvalidArgument";
        case AdapterStatus::NoData:             return "NoData";
        case AdapterStatus::BadMagic:           return "BadMagic";
        case AdapterStatus::UnsupportedVersion: return "UnsupportedVersion";
        case AdapterStatus::Truncated:          return "Truncated";
        case AdapterStatus::MalformedMetadata:  return "MalformedMetadata";
        case AdapterStatus::UnsupportedType:    return "UnsupportedType";
        case AdapterStatus::LimitExceeded:      return "LimitExceeded";
        case AdapterStatus::DuplicateId:        return "DuplicateId";
        case AdapterStatus::BadTokenType:       return "BadTokenType";
        case AdapterStatus::LengthMismatch:     return "LengthMismatch";
        case AdapterStatus::MalformedMerge:     return "MalformedMerge";
        case AdapterStatus::ByteCoverage:       return "ByteCoverage";
        case AdapterStatus::VocabRejected:      return "VocabRejected";
        case AdapterStatus::InvalidTokenId:     return "InvalidTokenId";
        case AdapterStatus::Tamper:             return "Tamper";
    }
    return "InvalidArgument";
}

const char * adapter_status_reason(AdapterStatus status) noexcept {
    switch (status) {
        case AdapterStatus::Ok:                 return "OK";
        case AdapterStatus::NoData:             return "NODATA:missing";
        case AdapterStatus::InvalidArgument:    return "RED:invalid-argument";
        case AdapterStatus::BadMagic:           return "RED:bad-magic";
        case AdapterStatus::UnsupportedVersion: return "RED:unsupported-version";
        case AdapterStatus::Truncated:          return "RED:truncated";
        case AdapterStatus::MalformedMetadata:  return "RED:malformed-metadata";
        case AdapterStatus::UnsupportedType:    return "RED:unsupported-type";
        case AdapterStatus::LimitExceeded:      return "RED:limit-exceeded";
        case AdapterStatus::DuplicateId:        return "RED:duplicate-id";
        case AdapterStatus::BadTokenType:       return "RED:bad-token-type";
        case AdapterStatus::LengthMismatch:     return "RED:length-mismatch";
        case AdapterStatus::MalformedMerge:     return "RED:malformed-merge";
        case AdapterStatus::ByteCoverage:       return "RED:byte-coverage";
        case AdapterStatus::VocabRejected:      return "RED:vocab-rejected";
        case AdapterStatus::InvalidTokenId:     return "RED:invalid-token-id";
        case AdapterStatus::Tamper:             return "RED:tamper";
    }
    return "RED:invalid-argument";
}

bool validate_adapter_limits(const AdapterLimits & limits, std::string * reason) noexcept {
    auto fail = [reason](const char * what) -> bool {
        if (reason != nullptr) {
            *reason = std::string("RED:") + what;
        }
        return false;
    };
    if (limits.max_metadata_bytes == 0 ||
        limits.max_metadata_bytes > kHardMaxMetadataBytes) {
        return fail("limit-metadata-bytes");
    }
    if (limits.max_tokens == 0 || limits.max_tokens > kHardMaxTokens) {
        return fail("limit-tokens");
    }
    if (limits.max_merges == 0 || limits.max_merges > kHardMaxMerges) {
        return fail("limit-merges");
    }
    if (limits.max_token_bytes == 0 || limits.max_token_bytes > kHardMaxTokenBytes) {
        return fail("limit-token-bytes");
    }
    if (limits.max_total_token_bytes == 0 ||
        limits.max_total_token_bytes > kHardMaxTotalBytes) {
        return fail("limit-total-token-bytes");
    }
    if (limits.max_kv_count == 0 || limits.max_kv_count > kHardMaxKvCount) {
        return fail("limit-kv-count");
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

// ---------------------------------------------------------------------------
// Vocabulary shape / token type mapping
// ---------------------------------------------------------------------------

const char * vocab_kind_name(VocabKind kind) noexcept {
    switch (kind) {
        case VocabKind::Greedy:        return "greedy";
        case VocabKind::Bpe:           return "bpe";
        case VocabKind::SentencePiece: return "sentencepiece";
        case VocabKind::Word:          return "word";
        case VocabKind::Unknown:       return "unknown";
    }
    return "unknown";
}

const char * gguf_token_type_name(int64_t raw) noexcept {
    switch (raw) {
        case 1: return "NORMAL";
        case 2: return "UNKNOWN";
        case 3: return "CONTROL";
        case 4: return "USER_DEFINED";
        case 5: return "UNUSED";
        case 6: return "BYTE";
        default: return nullptr;
    }
}

bool map_gguf_token_type(int64_t raw, token_codec::TokenType * out) noexcept {
    token_codec::TokenType mapped = token_codec::TokenType::Normal;
    switch (raw) {
        case 1: mapped = token_codec::TokenType::Normal; break;
        case 2: mapped = token_codec::TokenType::Control; break;
        case 3: mapped = token_codec::TokenType::Control; break;
        case 4: mapped = token_codec::TokenType::Control; break;
        case 5: mapped = token_codec::TokenType::Unused; break;
        case 6: mapped = token_codec::TokenType::Byte; break;
        default: return false;
    }
    if (out != nullptr) {
        *out = mapped;
    }
    return true;
}

std::string byte_token_text(uint8_t byte) {
    return "<0x" + hex_byte(byte) + ">";
}

bool parse_byte_token_text(const std::string & text, uint8_t * out) noexcept {
    if (text.size() != 6u) return false;
    if (text[0] != '<' || text[1] != '0' || text[2] != 'x' || text[5] != '>') {
        return false;
    }
    const int hi = hex_nibble_upper(text[3]);
    const int lo = hex_nibble_upper(text[4]);
    if (hi < 0 || lo < 0) return false;
    if (out != nullptr) {
        *out = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Bounded GGUF metadata extraction
// ---------------------------------------------------------------------------

ExtractResult extract_tokenizer_metadata(const uint8_t * data, size_t size,
                                         const AdapterLimits & limits) {
    std::string limit_reason;
    if (!validate_adapter_limits(limits, &limit_reason)) {
        return extract_fail(AdapterStatus::InvalidArgument, "invalid-argument",
                            limit_reason);
    }
    if (data == nullptr && size != 0) {
        return extract_fail(AdapterStatus::InvalidArgument, "invalid-argument",
                            "null-buffer");
    }
    if (size < 4u) {
        return extract_fail(AdapterStatus::Truncated, "truncated", "magic-past-end");
    }
    if (std::memcmp(data, kGgufMagic, 4u) != 0) {
        return extract_fail(AdapterStatus::BadMagic, "bad-magic", "magic");
    }

    Reader r;
    r.data = data;
    r.size = size;
    r.pos = 4u;
    r.limit_end = size;

    uint32_t version = 0;
    if (!r.read_u32(version, "version")) {
        return extract_fail(r.status, default_reason_token(r.status), r.detail);
    }
    if (version != 2u && version != 3u) {
        return extract_fail(AdapterStatus::UnsupportedVersion, "unsupported-version",
                            "version:" + std::to_string(version));
    }
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!r.read_u64(tensor_count, "tensor-count") ||
        !r.read_u64(kv_count, "kv-count")) {
        return extract_fail(r.status, default_reason_token(r.status), r.detail);
    }
    if (kv_count > limits.max_kv_count) {
        return extract_fail(AdapterStatus::LimitExceeded, "limit-exceeded",
                            "kv-count:" + std::to_string(kv_count));
    }

    // Bound the metadata table itself; tensor info/payload is never read.
    const size_t metadata_start = r.pos;
    if (limits.max_metadata_bytes >= static_cast<uint64_t>(size - metadata_start)) {
        r.limit_end = size;
    } else {
        r.limit_end = metadata_start + static_cast<size_t>(limits.max_metadata_bytes);
    }

    TokenizerMetadata md;
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!r.read_string(4096u, &key, "metadata-key")) {
            return extract_fail(r.status, default_reason_token(r.status), r.detail);
        }
        if (key.empty()) {
            return extract_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                                "empty-metadata-key");
        }
        uint32_t type = 0;
        if (!r.read_u32(type, "metadata-type")) {
            return extract_fail(r.status, default_reason_token(r.status), r.detail);
        }
        if (!gguf_probe::gguf_type_valid(type)) {
            return extract_fail(AdapterStatus::UnsupportedType, "unsupported-type",
                                "metadata-type:" + std::to_string(type));
        }

        bool handled = true;
        if (key == "tokenizer.ggml.tokens") {
            if (type != 9u) {
                r.fail(AdapterStatus::MalformedMetadata, "tokens-not-array");
                handled = false;
            } else if (!capture_string_array(r, md.tokens, limits.max_tokens,
                                             limits.max_token_bytes,
                                             limits.max_total_token_bytes, "tokens")) {
                handled = false;
            } else {
                md.tokens_present = true;
            }
        } else if (key == "tokenizer.ggml.scores") {
            if (type != 9u) {
                r.fail(AdapterStatus::MalformedMetadata, "scores-not-array");
                handled = false;
            } else if (!capture_score_array(r, md.scores, limits.max_tokens, "scores")) {
                handled = false;
            }
        } else if (key == "tokenizer.ggml.token_type") {
            if (type != 9u) {
                r.fail(AdapterStatus::MalformedMetadata, "token-type-not-array");
                handled = false;
            } else if (!capture_token_type_array(r, md.token_types, limits.max_tokens,
                                                 "token-type")) {
                handled = false;
            }
        } else if (key == "tokenizer.ggml.merges") {
            if (type != 9u) {
                r.fail(AdapterStatus::MalformedMetadata, "merges-not-array");
                handled = false;
            } else if (!capture_string_array(r, md.merges, limits.max_merges,
                                             limits.max_token_bytes,
                                             limits.max_total_token_bytes, "merges")) {
                handled = false;
            }
        } else if (key == "tokenizer.ggml.model") {
            if (type != 8u) {
                r.fail(AdapterStatus::MalformedMetadata, "model-not-string");
                handled = false;
            } else {
                std::string s;
                if (!r.read_string(limits.max_token_bytes, &s, "model")) {
                    handled = false;
                } else {
                    md.model_type = std::move(s);
                }
            }
        } else if (key == "tokenizer.ggml.bos_token_id" ||
                   key == "tokenizer.ggml.eos_token_id" ||
                   key == "tokenizer.ggml.pad_token_id" ||
                   key == "tokenizer.ggml.padding_token_id" ||
                   key == "tokenizer.ggml.unk_token_id" ||
                   key == "tokenizer.ggml.unknown_token_id") {
            std::optional<uint32_t> * slot = nullptr;
            if (key == "tokenizer.ggml.bos_token_id") {
                slot = &md.bos_token_id;
            } else if (key == "tokenizer.ggml.eos_token_id") {
                slot = &md.eos_token_id;
            } else if (key == "tokenizer.ggml.pad_token_id" ||
                       key == "tokenizer.ggml.padding_token_id") {
                slot = &md.pad_token_id;
            } else {
                slot = &md.unk_token_id;
            }
            if (!is_integer_type(type)) {
                r.fail(AdapterStatus::MalformedMetadata, key + "-not-integer");
                handled = false;
            } else if (!capture_special_id(r, type, *slot, key.c_str())) {
                handled = false;
            }
        } else {
            if (!skip_value(r, type, 0u)) {
                handled = false;
            }
        }
        if (!handled) {
            const AdapterStatus st = r.status == AdapterStatus::Ok
                    ? AdapterStatus::MalformedMetadata
                    : r.status;
            return extract_fail(st, default_reason_token(st), r.detail);
        }
    }

    ExtractResult res;
    res.status = AdapterStatus::Ok;
    res.reason = "OK";
    res.detail = "OK";
    res.metadata = std::move(md);
    res.bytes_consumed = static_cast<uint64_t>(r.pos);
    res.metadata_kv_count = kv_count;
    res.tensor_count = tensor_count;
    return res;
}

ExtractResult extract_tokenizer_metadata(const std::vector<uint8_t> & data,
                                         const AdapterLimits & limits) {
    return extract_tokenizer_metadata(data.empty() ? nullptr : data.data(),
                                      data.size(), limits);
}

// ---------------------------------------------------------------------------
// Adaptation
// ---------------------------------------------------------------------------

namespace {

VocabKind derive_kind(const std::string & model_type, bool has_merges) {
    const std::string mt = lower_ascii(model_type);
    if (mt == "gpt2" || mt == "bpe") {
        return VocabKind::Bpe;
    }
    if (mt == "llama" || mt == "spm" || mt == "sentencepiece") {
        return VocabKind::SentencePiece;
    }
    if (mt == "word" || mt == "bert" || mt == "rwkv") {
        return VocabKind::Word;
    }
    if (has_merges) {
        return VocabKind::Bpe;
    }
    if (mt.empty()) {
        return VocabKind::Greedy;
    }
    return VocabKind::Unknown;
}

// Resolves a "left right" merge string to a unique (left, right, merged) id
// triple. Every candidate split must have left, right and concatenated texts
// present in the vocabulary; more than one such split is ambiguous.
bool resolve_merge(const token_codec::Vocabulary & vocab, const std::string & raw,
                   uint32_t * left, uint32_t * right, uint32_t * merged) {
    struct Candidate { uint32_t left; uint32_t right; uint32_t merged; };
    std::vector<Candidate> candidates;

    for (size_t pos = raw.find(' '); pos != std::string::npos;
         pos = raw.find(' ', pos + 1u)) {
        const std::string l = raw.substr(0, pos);
        const std::string rr = raw.substr(pos + 1u);
        const token_codec::VocabEntry * le = vocab.find_text(l);
        const token_codec::VocabEntry * re = vocab.find_text(rr);
        if (le == nullptr || re == nullptr) {
            continue;
        }
        const token_codec::VocabEntry * me = vocab.find_text(l + rr);
        if (me == nullptr) {
            continue;
        }
        candidates.push_back(Candidate{le->id, re->id, me->id});
    }

    if (candidates.size() != 1u) {
        return false;
    }
    if (left != nullptr) *left = candidates[0].left;
    if (right != nullptr) *right = candidates[0].right;
    if (merged != nullptr) *merged = candidates[0].merged;
    return true;
}

} // namespace

AdapterResult adapt_tokenizer_metadata(const TokenizerMetadata & metadata,
                                       const AdapterLimits & limits) {
    std::string limit_reason;
    if (!validate_adapter_limits(limits, &limit_reason)) {
        return make_fail(AdapterStatus::InvalidArgument, "invalid-argument",
                         limit_reason);
    }
    if (metadata.tokens.empty()) {
        return make_fail(AdapterStatus::NoData,
                         metadata.tokens_present ? "empty-vocab" : "tokens-absent",
                         metadata.tokens_present ? "tokens array is empty"
                                                 : "no tokens array");
    }
    if (metadata.tokens.size() > static_cast<size_t>(limits.max_tokens)) {
        return make_fail(AdapterStatus::LimitExceeded, "limit-exceeded",
                         "tokens:" + std::to_string(metadata.tokens.size()));
    }
    if (!metadata.scores.empty() &&
        metadata.scores.size() != metadata.tokens.size()) {
        return make_fail(AdapterStatus::LengthMismatch, "length-mismatch",
                         "scores:" + std::to_string(metadata.scores.size()) +
                         "!=" + std::to_string(metadata.tokens.size()));
    }
    if (!metadata.token_types.empty() &&
        metadata.token_types.size() != metadata.tokens.size()) {
        return make_fail(AdapterStatus::LengthMismatch, "length-mismatch",
                         "token-types:" + std::to_string(metadata.token_types.size()) +
                         "!=" + std::to_string(metadata.tokens.size()));
    }
    if (!metadata.ids.empty() && metadata.ids.size() != metadata.tokens.size()) {
        return make_fail(AdapterStatus::LengthMismatch, "length-mismatch",
                         "ids:" + std::to_string(metadata.ids.size()) +
                         "!=" + std::to_string(metadata.tokens.size()));
    }
    if (!metadata.model_type.has_value()) {
        // Absence is typed in the receipt, not a failure.
    } else if (metadata.model_type->empty()) {
        return make_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                         "model-type-empty");
    } else if (metadata.model_type->size() > limits.max_token_bytes) {
        return make_fail(AdapterStatus::LimitExceeded, "limit-exceeded",
                         "model-type-bytes");
    } else if (token_codec::validate_utf8(*metadata.model_type, nullptr) !=
               token_codec::TokenStatus::Ok) {
        return make_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                         "model-type-utf8");
    }

    std::vector<token_codec::VocabEntry> entries;
    entries.reserve(metadata.tokens.size());
    std::unordered_set<uint32_t> seen_ids;
    seen_ids.reserve(metadata.tokens.size() * 2u + 1u);
    std::array<int64_t, 256> byte_ids;
    byte_ids.fill(-1);
    std::array<bool, 256> bpe_base_bytes{};
    bpe_base_bytes.fill(false);
    uint64_t total_text_bytes = 0;

    for (size_t i = 0; i < metadata.tokens.size(); ++i) {
        const std::string & text = metadata.tokens[i];
        if (text.size() > static_cast<size_t>(limits.max_token_bytes)) {
            return make_fail(AdapterStatus::LimitExceeded, "limit-exceeded",
                             "token-bytes:" + std::to_string(i));
        }
        total_text_bytes += static_cast<uint64_t>(text.size());
        if (total_text_bytes > limits.max_total_token_bytes) {
            return make_fail(AdapterStatus::LimitExceeded, "limit-exceeded",
                             "total-token-bytes");
        }

        token_codec::TokenType type = token_codec::TokenType::Normal;
        if (!metadata.token_types.empty()) {
            const int32_t raw = metadata.token_types[i];
            if (!map_gguf_token_type(raw, &type)) {
                return make_fail(AdapterStatus::BadTokenType, "bad-token-type",
                                 "token-type:" + std::to_string(raw) +
                                 ":id:" + std::to_string(i));
            }
        }

        const uint32_t id = metadata.ids.empty() ? static_cast<uint32_t>(i)
                                                : metadata.ids[i];
        if (!seen_ids.insert(id).second) {
            return make_fail(AdapterStatus::DuplicateId, "duplicate-id",
                             "id:" + std::to_string(id));
        }

        token_codec::VocabEntry e;
        e.id = id;
        e.text = text;
        e.score = metadata.scores.empty() ? 0.0f : metadata.scores[i];
        e.type = type;
        if (!std::isfinite(e.score)) {
            return make_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                             "score-not-finite:id:" + std::to_string(id));
        }
        if (type == token_codec::TokenType::Byte) {
            uint8_t b = 0;
            if (!parse_byte_token_text(e.text, &b)) {
                return make_fail(AdapterStatus::BadTokenType, "bad-token-type",
                                 "byte-token-text:id:" + std::to_string(id));
            }
            if (byte_ids[b] >= 0) {
                return make_fail(AdapterStatus::ByteCoverage, "byte-coverage",
                                 "duplicate-byte:0x" + hex_byte(b));
            }
            byte_ids[b] = static_cast<int64_t>(id);
            bpe_base_bytes[b] = true;
        } else if (type == token_codec::TokenType::Normal && e.text.size() == 1u) {
            bpe_base_bytes[static_cast<uint8_t>(
                    static_cast<unsigned char>(e.text[0]))] = true;
        }
        entries.push_back(std::move(e));
    }

    uint32_t byte_present = 0;
    for (int b = 0; b < 256; ++b) {
        if (byte_ids[static_cast<size_t>(b)] >= 0) {
            ++byte_present;
        }
    }
    uint32_t bpe_base_present = 0;
    for (int b = 0; b < 256; ++b) {
        if (bpe_base_bytes[static_cast<size_t>(b)]) {
            ++bpe_base_present;
        }
    }
    if (limits.require_complete_byte_fallback && byte_present != 256u) {
        return make_fail(AdapterStatus::ByteCoverage, "byte-coverage",
                         "incomplete-byte-fallback:" + std::to_string(byte_present));
    }

    token_codec::VocabLimits vocab_limits;
    vocab_limits.max_entries = limits.max_tokens;
    vocab_limits.max_token_bytes = limits.max_token_bytes;
    vocab_limits.max_total_bytes = static_cast<uint32_t>(
            std::min<uint64_t>(limits.max_total_token_bytes,
                               token_codec::kHardMaxTotalBytes));

    token_codec::VocabBuildResult built =
            token_codec::build_vocabulary(std::move(entries), vocab_limits);
    if (!built.ok()) {
        if (built.status == token_codec::TokenStatus::EmptyVocab) {
            return make_fail(AdapterStatus::NoData, "empty-vocab", built.detail);
        }
        AdapterResult r;
        r.status = AdapterStatus::VocabRejected;
        r.reason = built.reason;
        r.detail = "vocab:" + built.detail;
        return r;
    }

    const token_codec::Vocabulary & vocab = built.vocab;

    std::vector<token_codec::BpeMerge> merges;
    if (!metadata.merges.empty()) {
        if (metadata.merges.size() > static_cast<size_t>(limits.max_merges)) {
            return make_fail(AdapterStatus::LimitExceeded, "limit-exceeded",
                             "merges:" + std::to_string(metadata.merges.size()));
        }
        merges.reserve(metadata.merges.size());
        std::unordered_set<uint64_t> seen_pairs;
        seen_pairs.reserve(metadata.merges.size() * 2u + 1u);
        for (size_t i = 0; i < metadata.merges.size(); ++i) {
            const std::string & raw = metadata.merges[i];
            if (raw.empty()) {
                return make_fail(AdapterStatus::MalformedMerge, "malformed-merge",
                                 "empty:" + std::to_string(i));
            }
            if (raw.size() > static_cast<size_t>(limits.max_token_bytes)) {
                return make_fail(AdapterStatus::LimitExceeded, "limit-exceeded",
                                 "merge-bytes:" + std::to_string(i));
            }
            token_codec::BpeMerge m;
            if (!resolve_merge(vocab, raw, &m.left, &m.right, &m.merged)) {
                return make_fail(AdapterStatus::MalformedMerge, "malformed-merge",
                                 "unresolved-or-ambiguous:" + std::to_string(i));
            }
            m.rank = static_cast<uint32_t>(i);
            const uint64_t key = (static_cast<uint64_t>(m.left) << 32u) |
                                 static_cast<uint64_t>(m.right);
            if (!seen_pairs.insert(key).second) {
                return make_fail(AdapterStatus::MalformedMerge, "malformed-merge",
                                 "duplicate-pair:" + std::to_string(i));
            }
            merges.push_back(m);
        }
        std::string merge_reason;
        std::string merge_detail;
        const token_codec::TokenStatus merge_status =
                token_codec::validate_bpe_merges(vocab, merges, limits.max_merges,
                                                 &merge_reason, &merge_detail);
        if (merge_status != token_codec::TokenStatus::Ok) {
            AdapterResult r;
            r.status = AdapterStatus::MalformedMerge;
            r.reason = merge_reason;
            r.detail = "merges:" + merge_detail;
            return r;
        }
    }

    SpecialIds special;
    special.bos = metadata.bos_token_id;
    special.eos = metadata.eos_token_id;
    special.pad = metadata.pad_token_id;
    special.unk = metadata.unk_token_id;
    struct SpecialCheck { const char * name; const std::optional<uint32_t> * id; };
    const SpecialCheck checks[] = {
        {"bos", &special.bos},
        {"eos", &special.eos},
        {"pad", &special.pad},
        {"unk", &special.unk},
    };
    for (const SpecialCheck & c : checks) {
        if (c.id->has_value() && vocab.find_id(**c.id) == nullptr) {
            return make_fail(AdapterStatus::InvalidTokenId, "invalid-token-id",
                             std::string(c.name) + ":" + std::to_string(**c.id));
        }
    }

    AdapterResult res;
    res.status = AdapterStatus::Ok;
    res.reason = "OK";
    res.detail = "OK";
    res.vocab = vocab;
    res.merges = std::move(merges);
    res.special = special;
    res.model_type = metadata.model_type.value_or(std::string{});
    res.kind = derive_kind(res.model_type, !res.merges.empty());
    res.has_byte_fallback = byte_present > 0u;
    res.has_complete_byte_fallback = (byte_present == 256u);
    res.bpe_base_bytes_present = bpe_base_present;

    res.receipt.token_count = static_cast<uint32_t>(res.vocab.size());
    res.receipt.merge_count = static_cast<uint32_t>(res.merges.size());
    res.receipt.byte_tokens_present = byte_present;
    res.receipt.bpe_base_bytes_present = bpe_base_present;
    res.receipt.has_complete_byte_fallback = res.has_complete_byte_fallback;
    res.receipt.canonical_json = build_receipt_json(res);
    res.receipt.sha256 = gguf_probe::digest_sha256_hex(res.receipt.canonical_json);
    return res;
}

// ---------------------------------------------------------------------------
// gguf_probe bridge
// ---------------------------------------------------------------------------

AdapterResult adapt_probe(const gguf_probe::ProbeResult & probe,
                          const AdapterLimits & limits) {
    if (probe.status != gguf_probe::ProbeStatus::Ok) {
        AdapterResult r;
        const bool nodata = probe.reason.rfind("NODATA:", 0) == 0;
        r.status = nodata ? AdapterStatus::NoData
                          : AdapterStatus::MalformedMetadata;
        r.reason = probe.reason;
        r.detail = "probe:" + probe.detail;
        return r;
    }

    auto find = [&probe](const std::string & key) -> const gguf_probe::MetadataEntry * {
        const gguf_probe::MetadataEntry * found = nullptr;
        for (const auto & e : probe.metadata) {
            if (e.key == key) {
                found = &e;
            }
        }
        return found;
    };

    TokenizerMetadata md;

    auto capture = [&find](const std::string & key,
                           std::vector<std::string> * strings,
                           std::vector<float> * scores,
                           std::vector<int32_t> * types)
            -> std::optional<AdapterResult> {
        const gguf_probe::MetadataEntry * e = find(key);
        if (e == nullptr) {
            return std::nullopt;
        }
        const gguf_probe::GgufValue & v = e->value;
        if (v.type != gguf_probe::GgufType::Array) {
            return make_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                             key + "-not-array");
        }
        if (v.array_values.size() != v.array_count) {
            return make_fail(AdapterStatus::NoData, "bounded-prefix",
                             key + ":stored=" + std::to_string(v.array_values.size()) +
                             ":count=" + std::to_string(v.array_count));
        }
        for (const auto & elem : v.array_values) {
            if (strings != nullptr) {
                if (elem.type != gguf_probe::GgufType::String) {
                    return make_fail(AdapterStatus::MalformedMetadata,
                                     "malformed-metadata", key + "-element-type");
                }
                strings->push_back(elem.string_value);
            } else if (scores != nullptr) {
                double d = 0.0;
                if (!elem.as_f64(&d)) {
                    return make_fail(AdapterStatus::MalformedMetadata,
                                     "malformed-metadata", key + "-element-type");
                }
                scores->push_back(static_cast<float>(d));
            } else if (types != nullptr) {
                int64_t n = 0;
                if (!elem.as_i64(&n) || n < std::numeric_limits<int32_t>::min() ||
                    n > std::numeric_limits<int32_t>::max()) {
                    return make_fail(AdapterStatus::MalformedMetadata,
                                     "malformed-metadata", key + "-element-type");
                }
                types->push_back(static_cast<int32_t>(n));
            }
        }
        return std::nullopt;
    };

    if (auto step = capture("tokenizer.ggml.tokens", &md.tokens, nullptr, nullptr)) {
        return *step;
    }
    md.tokens_present = find("tokenizer.ggml.tokens") != nullptr;
    if (auto step = capture("tokenizer.ggml.scores", nullptr, &md.scores, nullptr)) {
        return *step;
    }
    if (auto step = capture("tokenizer.ggml.token_type", nullptr, nullptr, &md.token_types)) {
        return *step;
    }
    if (auto step = capture("tokenizer.ggml.merges", &md.merges, nullptr, nullptr)) {
        return *step;
    }

    if (const gguf_probe::MetadataEntry * e = find("tokenizer.ggml.model")) {
        if (e->value.type != gguf_probe::GgufType::String) {
            return make_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                             "model-not-string");
        }
        md.model_type = e->value.string_value;
    }

    struct IdKey { const char * key; std::optional<uint32_t> * out; };
    const IdKey id_keys[] = {
        {"tokenizer.ggml.bos_token_id", &md.bos_token_id},
        {"tokenizer.ggml.eos_token_id", &md.eos_token_id},
        {"tokenizer.ggml.pad_token_id", &md.pad_token_id},
        {"tokenizer.ggml.padding_token_id", &md.pad_token_id},
        {"tokenizer.ggml.unk_token_id", &md.unk_token_id},
        {"tokenizer.ggml.unknown_token_id", &md.unk_token_id},
    };
    for (const IdKey & k : id_keys) {
        const gguf_probe::MetadataEntry * e = find(k.key);
        if (e == nullptr) {
            continue;
        }
        int64_t v = 0;
        if (!e->value.as_i64(&v)) {
            return make_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                             std::string(k.key) + "-not-integer");
        }
        if (v == -1 ||
            v == static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            k.out->reset();
        } else if (v < 0 ||
                   v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            return make_fail(AdapterStatus::MalformedMetadata, "malformed-metadata",
                             std::string(k.key) + "-out-of-range");
        } else {
            *k.out = static_cast<uint32_t>(v);
        }
    }

    return adapt_tokenizer_metadata(md, limits);
}

// ---------------------------------------------------------------------------
// Roundtrip
// ---------------------------------------------------------------------------

RoundtripResult encode_decode_roundtrip(const AdapterResult & adapter,
                                        const std::string & text,
                                        token_codec::TokenizerConfig config) {
    RoundtripResult res;
    if (!adapter.ok()) {
        res.status = adapter.status == AdapterStatus::NoData
                ? AdapterStatus::NoData
                : AdapterStatus::InvalidArgument;
        res.reason = adapter.reason;
        res.detail = "adapter-not-built";
        return res;
    }
    if (config.mode == token_codec::CodecMode::BpeMergeRank && config.merges.empty()) {
        config.merges = adapter.merges;
    }

    const token_codec::EncodeResult enc =
            token_codec::encode(adapter.vocab, text, config);
    if (!enc.ok()) {
        res.status = AdapterStatus::VocabRejected;
        res.reason = enc.reason;
        res.detail = "encode:" + enc.detail;
        return res;
    }
    const token_codec::DecodeResult dec =
            token_codec::decode(adapter.vocab, enc.tokens, config);
    if (!dec.ok()) {
        res.status = AdapterStatus::VocabRejected;
        res.reason = dec.reason;
        res.detail = "decode:" + dec.detail;
        return res;
    }

    res.tokens = enc.tokens;
    res.decoded = dec.text;
    res.consumed_bytes = enc.consumed_bytes;
    if (dec.text != text) {
        res.status = AdapterStatus::LengthMismatch;
        res.reason = "RED:roundtrip-mismatch";
        res.detail = "input-bytes:" + std::to_string(text.size()) +
                     ":decoded-bytes:" + std::to_string(dec.text.size());
        return res;
    }
    res.status = AdapterStatus::Ok;
    res.reason = "OK";
    res.detail = "OK";
    return res;
}

// ---------------------------------------------------------------------------
// Receipt verification
// ---------------------------------------------------------------------------

bool verify_adapter_receipt(const AdapterResult & adapter,
                            const AdapterReceipt & expected,
                            std::string * reason,
                            std::string * detail) {
    auto bad = [reason, detail](const std::string & d) -> bool {
        if (reason != nullptr) *reason = "RED:tamper";
        if (detail != nullptr) *detail = d;
        return false;
    };
    if (!adapter.ok()) {
        return bad("invalid-adapter");
    }
    const std::string actual_json = build_receipt_json(adapter);
    const std::string actual_sha = gguf_probe::digest_sha256_hex(actual_json);

    if (expected.sha256 != actual_sha) return bad("sha256");
    if (expected.canonical_json != actual_json) return bad("canonical_json");
    if (expected.token_count != adapter.receipt.token_count) return bad("token_count");
    if (expected.merge_count != adapter.receipt.merge_count) return bad("merge_count");
    if (expected.byte_tokens_present != adapter.receipt.byte_tokens_present) {
        return bad("byte_tokens_present");
    }
    if (expected.bpe_base_bytes_present != adapter.receipt.bpe_base_bytes_present) {
        return bad("bpe_base_bytes_present");
    }
    if (expected.has_complete_byte_fallback !=
        adapter.receipt.has_complete_byte_fallback) {
        return bad("has_complete_byte_fallback");
    }
    if (reason != nullptr) *reason = "OK";
    if (detail != nullptr) *detail = "OK";
    return true;
}

} // namespace gguf_vocab
} // namespace cyber_llama
