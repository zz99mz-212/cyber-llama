// Clean-room deterministic structured grammar / schema constrained-decoding
// guard prototype (R134). Classical CPU state machine only; no model, no
// sampler, no vocabulary assumption and no llama/ggml dependency.
// See include/cyber_llama/grammar_guard.hpp for the contract.

#include "cyber_llama/grammar_guard.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace cyber_llama {
namespace grammar_guard {

namespace {

bool is_json_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

int hex_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

const char * literal_text(uint8_t kind) noexcept {
    switch (kind) {
        case 0: return "true";
        case 1: return "false";
        case 2: return "null";
        default: return "";
    }
}

char hex_digit(unsigned v) noexcept {
    return static_cast<char>(v < 10 ? ('0' + v) : ('a' + (v - 10)));
}

std::string hex_encode(std::string_view data) {
    std::string out;
    out.reserve(data.size() * 2u);
    for (unsigned char c : data) {
        out.push_back(hex_digit(static_cast<unsigned>(c >> 4)));
        out.push_back(hex_digit(static_cast<unsigned>(c & 0x0fu)));
    }
    return out;
}

void append_u64(std::string & out, const char * tag, uint64_t value) {
    out += tag;
    out += '=';
    out += std::to_string(value);
    out += ';';
}

void append_hex(std::string & out, const char * tag, std::string_view value) {
    out += tag;
    out += '=';
    out += std::to_string(value.size());
    out += ':';
    out += hex_encode(value);
    out += ';';
}

void append_path(std::string & out, const char * tag,
                 const std::vector<size_t> & path) {
    out += tag;
    out += '=';
    out += std::to_string(path.size());
    out += ':';
    for (size_t i : path) {
        out += std::to_string(i);
        out += ',';
    }
    out += ';';
}

void append_bits(std::string & out, const char * tag,
                 const std::vector<uint8_t> & bits) {
    out += tag;
    out += '=';
    out += std::to_string(bits.size());
    out += ':';
    for (uint8_t b : bits) out += (b != 0 ? '1' : '0');
    out += ';';
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

uint32_t rotr32(uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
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

    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4u]) << 24u) |
               (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
               (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u) |
               static_cast<uint32_t>(block[i * 4u + 3u]);
    }
    for (size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                            (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                            (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (size_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

} // namespace

std::string sha256_hex(std::string_view data) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    const uint8_t * bytes = reinterpret_cast<const uint8_t *>(data.data());
    size_t offset = 0;
    while (data.size() - offset >= 64u) {
        sha256_transform(state, bytes + offset);
        offset += 64u;
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = data.size() - offset;
    if (rem != 0) std::memcpy(tail, bytes + offset, rem);
    tail[rem] = 0x80u;
    const size_t pad = (rem + 1u + 8u <= 64u) ? 64u : 128u;
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8u;
    for (size_t i = 0; i < 8; ++i) {
        tail[pad - 1u - i] = static_cast<uint8_t>(bits >> (8u * i));
    }
    sha256_transform(state, tail);
    if (pad == 128u) sha256_transform(state, tail + 64u);

    std::string out;
    out.reserve(64);
    for (uint32_t word : state) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(hex_digit((word >> static_cast<unsigned>(shift)) & 0x0fu));
        }
    }
    return out;
}

// ---- typed status ----------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::Invalid: return "invalid";
        case Status::Truncated: return "truncated";
        case Status::Unsupported: return "unsupported";
        case Status::SchemaMismatch: return "schema-mismatch";
        case Status::LimitExceeded: return "limit-exceeded";
    }
    return "unknown";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::Invalid: return "RED:invalid-transition";
        case Status::Truncated: return "NODATA:truncated-input";
        case Status::Unsupported: return "NODATA:unsupported-schema";
        case Status::SchemaMismatch: return "RED:schema-mismatch";
        case Status::LimitExceeded: return "RED:limit-exceeded";
    }
    return "RED:unknown-status";
}

bool status_is_nodata(Status status) noexcept {
    return status == Status::Truncated || status == Status::Unsupported;
}

bool status_is_red(Status status) noexcept {
    return status == Status::Invalid || status == Status::SchemaMismatch ||
           status == Status::LimitExceeded;
}

const char * schema_type_name(SchemaType type) noexcept {
    switch (type) {
        case SchemaType::Any: return "any";
        case SchemaType::Object: return "object";
        case SchemaType::Array: return "array";
        case SchemaType::String: return "string";
        case SchemaType::Number: return "number";
        case SchemaType::Integer: return "integer";
        case SchemaType::Boolean: return "boolean";
        case SchemaType::Null: return "null";
        case SchemaType::Enum: return "enum";
    }
    return "unknown";
}

// ---- schema construction ---------------------------------------------------

Schema Schema::any() { return Schema{}; }

Schema Schema::object() {
    Schema s;
    s.type = SchemaType::Object;
    return s;
}

Schema Schema::array() {
    Schema s;
    s.type = SchemaType::Array;
    return s;
}

Schema Schema::array_of(Schema item) {
    Schema s = array();
    s.children.push_back(std::move(item));
    return s;
}

Schema Schema::string() {
    Schema s;
    s.type = SchemaType::String;
    return s;
}

Schema Schema::number() {
    Schema s;
    s.type = SchemaType::Number;
    return s;
}

Schema Schema::integer() {
    Schema s;
    s.type = SchemaType::Integer;
    return s;
}

Schema Schema::boolean() {
    Schema s;
    s.type = SchemaType::Boolean;
    return s;
}

Schema Schema::null() {
    Schema s;
    s.type = SchemaType::Null;
    return s;
}

Schema Schema::enumeration(std::vector<std::string> allowed) {
    Schema s;
    s.type = SchemaType::Enum;
    s.enum_values = std::move(allowed);
    return s;
}

Schema & Schema::add_field(std::string name, Schema child, bool required) {
    field_names.push_back(std::move(name));
    children.push_back(std::move(child));
    field_required.push_back(required ? 1u : 0u);
    return *this;
}

Schema & Schema::set_items(Schema item) {
    children.clear();
    children.push_back(std::move(item));
    return *this;
}

Schema & Schema::set_allow_unknown_fields(bool allowed) {
    allow_unknown_fields = allowed;
    return *this;
}

Schema & Schema::set_items_bounds(size_t min_count, size_t max_count) {
    min_items = min_count;
    max_items = max_count;
    return *this;
}

// ---- guard construction / reset -------------------------------------------

GrammarGuard::GrammarGuard() : GrammarGuard(Schema::any(), Limits()) {}

GrammarGuard::GrammarGuard(Schema schema, Limits limits)
    : schema_(std::move(schema)), limits_(limits) {
    std::string error;
    schema_ok_ = validate_schema(schema_, 0, error);
    if (!schema_ok_) {
        schema_error_ = error.empty() ? "schema rejected" : std::move(error);
        schema_sha_.clear();
    } else {
        schema_sha_ = sha256_hex(serialize_schema(schema_, 0));
    }
    reset();
}

void GrammarGuard::reset() {
    stack_.clear();
    root_done_ = false;
    position_ = 0;
    transcript_chain_.clear();
    lex_ = Lex::None;

    pending_has_schema_ = true;
    pending_schema_path_.clear();

    string_is_key_ = false;
    string_buf_.clear();
    string_high_pending_ = false;
    string_high_value_ = 0;
    unicode_digits_ = 0;
    unicode_value_ = 0;

    num_state_ = NumState::Start;
    number_buf_.clear();

    literal_kind_ = 0;
    literal_index_ = 0;

    failed_ = false;
    failure_status_ = Status::Invalid;
    failure_detail_.clear();
    failure_position_ = 0;
}

// ---- schema validation / canonical serialization --------------------------

bool GrammarGuard::validate_schema(const Schema & schema, size_t depth,
                                   std::string & error) const {
    if (depth > limits_.max_schema_depth) {
        error = "schema nesting exceeds max_schema_depth";
        return false;
    }

    const size_t max_sz = std::numeric_limits<size_t>::max();
    switch (schema.type) {
        case SchemaType::Any:
        case SchemaType::String:
        case SchemaType::Number:
        case SchemaType::Integer:
        case SchemaType::Boolean:
        case SchemaType::Null: {
            if (!schema.children.empty() || !schema.field_names.empty() ||
                !schema.field_required.empty() || !schema.enum_values.empty() ||
                schema.allow_unknown_fields || schema.min_items != 0 ||
                schema.max_items != max_sz) {
                error = "primitive schema carries irrelevant members";
                return false;
            }
            return true;
        }
        case SchemaType::Object: {
            if (schema.children.size() != schema.field_names.size() ||
                schema.field_required.size() != schema.field_names.size()) {
                error = "object field arrays are not aligned";
                return false;
            }
            if (!schema.enum_values.empty() || schema.min_items != 0 ||
                schema.max_items != max_sz) {
                error = "object schema carries irrelevant members";
                return false;
            }
            for (size_t i = 0; i < schema.field_names.size(); ++i) {
                if (schema.field_names[i].empty()) {
                    error = "object field name is empty";
                    return false;
                }
                if (schema.field_required[i] > 1u) {
                    error = "object required flag is not 0/1";
                    return false;
                }
                for (size_t j = 0; j < i; ++j) {
                    if (schema.field_names[j] == schema.field_names[i]) {
                        error = "duplicate object field name";
                        return false;
                    }
                }
            }
            for (const Schema & child : schema.children) {
                if (!validate_schema(child, depth + 1, error)) return false;
            }
            return true;
        }
        case SchemaType::Array: {
            if (schema.children.size() > 1u || !schema.field_names.empty() ||
                !schema.field_required.empty() || !schema.enum_values.empty() ||
                schema.allow_unknown_fields) {
                error = "array schema carries irrelevant members";
                return false;
            }
            if (schema.min_items > schema.max_items) {
                error = "array min_items exceeds max_items";
                return false;
            }
            for (const Schema & child : schema.children) {
                if (!validate_schema(child, depth + 1, error)) return false;
            }
            return true;
        }
        case SchemaType::Enum: {
            if (schema.enum_values.empty()) {
                error = "enum schema has no allowed values";
                return false;
            }
            if (!schema.children.empty() || !schema.field_names.empty() ||
                !schema.field_required.empty() || schema.allow_unknown_fields ||
                schema.min_items != 0 || schema.max_items != max_sz) {
                error = "enum schema carries irrelevant members";
                return false;
            }
            for (size_t i = 0; i < schema.enum_values.size(); ++i) {
                for (size_t j = 0; j < i; ++j) {
                    if (schema.enum_values[j] == schema.enum_values[i]) {
                        error = "duplicate enum value";
                        return false;
                    }
                }
            }
            return true;
        }
    }
    error = "unknown schema type";
    return false;
}

std::string GrammarGuard::serialize_schema(const Schema & schema,
                                           size_t depth) {
    std::string out = "schema{type=";
    out += schema_type_name(schema.type);
    out += ';';
    switch (schema.type) {
        case SchemaType::Object:
            out += "allow_unknown=";
            out += (schema.allow_unknown_fields ? '1' : '0');
            out += ';';
            out += "fields=";
            out += std::to_string(schema.field_names.size());
            out += ';';
            for (size_t i = 0; i < schema.field_names.size(); ++i) {
                append_hex(out, "name", schema.field_names[i]);
                out += "required=";
                out += (schema.field_required[i] != 0 ? '1' : '0');
                out += ';';
                out += serialize_schema(schema.children[i], depth + 1);
            }
            break;
        case SchemaType::Array:
            append_u64(out, "min", schema.min_items);
            append_u64(out, "max", schema.max_items);
            append_u64(out, "items", schema.children.size());
            if (!schema.children.empty()) {
                out += serialize_schema(schema.children[0], depth + 1);
            }
            break;
        case SchemaType::Enum:
            append_u64(out, "values", schema.enum_values.size());
            for (const std::string & value : schema.enum_values) {
                append_hex(out, "value", value);
            }
            break;
        default:
            break;
    }
    out += '}';
    return out;
}

// ---- small state helpers ---------------------------------------------------

const Schema * GrammarGuard::schema_at(
    const std::vector<size_t> & path) const {
    const Schema * current = &schema_;
    for (size_t index : path) {
        if (current == nullptr || index >= current->children.size()) {
            return nullptr;
        }
        current = &current->children[index];
    }
    return current;
}

const Schema * GrammarGuard::pending_schema() const {
    if (!pending_has_schema_) return nullptr;
    return schema_at(pending_schema_path_);
}

bool GrammarGuard::current_value_schema(bool & has,
                                        std::vector<size_t> & path) const {
    path.clear();
    if (stack_.empty()) {
        has = true; // root schema (possibly Any) at the empty path
        return true;
    }
    const Frame & frame = stack_.back();
    if (!frame.has_schema) {
        has = false;
        return true;
    }
    const Schema * schema = schema_at(frame.schema_path);
    if (frame.is_object) {
        if (schema == nullptr || schema->type != SchemaType::Object) {
            has = false;
            return true;
        }
        if (frame.key_field != kNoField) {
            has = true;
            path = frame.schema_path;
            path.push_back(frame.key_field);
        } else {
            has = false; // unknown field accepted as unconstrained
        }
        return true;
    }
    if (schema != nullptr && schema->type == SchemaType::Array &&
        !schema->children.empty()) {
        has = true;
        path = frame.schema_path;
        path.push_back(0);
    } else {
        has = false;
    }
    return true;
}

// ---- failure / results -----------------------------------------------------

void GrammarGuard::fail(Status status, std::string detail) {
    if (failed_) return;
    failed_ = true;
    failure_status_ = status;
    failure_detail_ = std::move(detail);
    failure_position_ = position_;
}

Result GrammarGuard::ok_result() const {
    Result r;
    r.status = Status::Ok;
    r.complete = complete();
    r.position = position_;
    r.reason = status_reason(Status::Ok);
    return r;
}

Result GrammarGuard::truncated_result() const {
    Result r;
    r.status = Status::Truncated;
    r.complete = false;
    r.position = position_;
    r.reason = status_reason(Status::Truncated);
    r.detail = "input ended before the grammar accepted a complete value";
    return r;
}

Result GrammarGuard::failure_result() const {
    Result r;
    r.status = failure_status_;
    r.complete = false;
    r.position = failure_position_;
    r.reason = status_reason(failure_status_);
    r.detail = failure_detail_;
    return r;
}

Result GrammarGuard::init_failure_result() const {
    Result r;
    r.status = Status::Unsupported;
    r.complete = false;
    r.position = 0;
    r.reason = status_reason(Status::Unsupported);
    r.detail = schema_error_;
    return r;
}

Result GrammarGuard::result() const {
    if (!schema_ok_) return init_failure_result();
    if (failed_) return failure_result();
    return ok_result();
}

// ---- public streaming API --------------------------------------------------

Result GrammarGuard::feed(std::string_view chunk) {
    if (!schema_ok_) return init_failure_result();
    if (failed_) return failure_result();

    for (char c : chunk) {
        if (position_ >= limits_.max_input_bytes) {
            fail(Status::LimitExceeded, "input byte cap reached");
            return failure_result();
        }
        if (!consume_char(c)) return failure_result();
        transcript_chain_ = sha256_hex(transcript_chain_ + c);
        ++position_;
    }
    return ok_result();
}

Result GrammarGuard::finish() {
    if (!schema_ok_) return init_failure_result();
    if (failed_) return failure_result();

    if (lex_ == Lex::Number) {
        const bool terminal = num_state_ == NumState::Zero ||
                              num_state_ == NumState::Int ||
                              num_state_ == NumState::Frac ||
                              num_state_ == NumState::Exp;
        if (!terminal) return truncated_result();
        if (!finalize_number()) return failure_result();
    }
    if (lex_ == Lex::String || lex_ == Lex::Escape ||
        lex_ == Lex::Unicode || lex_ == Lex::Literal) {
        return truncated_result();
    }
    if (!root_done_) return truncated_result();
    return ok_result();
}

bool GrammarGuard::allows(std::string_view candidate) const {
    if (!schema_ok_ || failed_) return false;
    if (candidate.size() > limits_.max_token_bytes) return false;
    if (candidate.empty()) return true;

    GrammarGuard sim = *this;
    for (char c : candidate) {
        if (sim.position_ >= sim.limits_.max_input_bytes) {
            sim.fail(Status::LimitExceeded, "input byte cap reached");
            break;
        }
        if (!sim.consume_char(c)) break;
        sim.transcript_chain_ = sha256_hex(sim.transcript_chain_ + c);
        ++sim.position_;
    }
    return !sim.failed_;
}

std::vector<bool> GrammarGuard::mask(
    const std::vector<std::string> & candidates) const {
    std::vector<bool> out;
    out.reserve(candidates.size());
    for (const std::string & candidate : candidates) {
        out.push_back(allows(candidate));
    }
    return out;
}

// ---- character dispatch ----------------------------------------------------

bool GrammarGuard::consume_char(char c) {
    switch (lex_) {
        case Lex::None:
            return consume_structural(c);
        case Lex::String:
        case Lex::Escape:
        case Lex::Unicode:
            return consume_string(c);
        case Lex::Number:
            return consume_number(c);
        case Lex::Literal:
            return consume_literal(c);
    }
    fail(Status::Invalid, "unknown lexer state");
    return false;
}

bool GrammarGuard::consume_structural(char c) {
    if (is_json_ws(c)) return true;

    if (stack_.empty()) {
        if (root_done_) {
            fail(Status::Invalid, "trailing content after the root value");
            return false;
        }
        return start_value(c);
    }

    Frame & frame = stack_.back();
    switch (frame.phase) {
        case Phase::ArrayFirstValue:
            if (c == ']') return close_container(false);
            return start_value(c);
        case Phase::ArrayValue:
            if (c == ']') {
                fail(Status::Invalid, "trailing comma or missing array value");
                return false;
            }
            return start_value(c);
        case Phase::ArrayAfterValue:
            if (c == ',') {
                if (frame.count >= limits_.max_array_items) {
                    fail(Status::LimitExceeded, "array item cap reached");
                    return false;
                }
                if (frame.has_schema) {
                    const Schema * schema = schema_at(frame.schema_path);
                    if (schema != nullptr &&
                        schema->type == SchemaType::Array &&
                        frame.count >= schema->max_items) {
                        fail(Status::SchemaMismatch,
                             "array already has max_items");
                        return false;
                    }
                }
                frame.phase = Phase::ArrayValue;
                return true;
            }
            if (c == ']') return close_container(false);
            fail(Status::Invalid, "expected ',' or ']' in array");
            return false;
        case Phase::ObjectFirstKey:
            if (c == '}') return close_container(true);
            if (c == '"') {
                if (frame.count >= limits_.max_object_fields) {
                    fail(Status::LimitExceeded, "object field cap reached");
                    return false;
                }
                return start_string(true);
            }
            fail(Status::Invalid, "expected object key or '}'");
            return false;
        case Phase::ObjectKey:
            if (c == '"') {
                if (frame.count >= limits_.max_object_fields) {
                    fail(Status::LimitExceeded, "object field cap reached");
                    return false;
                }
                return start_string(true);
            }
            fail(Status::Invalid, "expected object key after ','");
            return false;
        case Phase::ObjectColon:
            if (c == ':') {
                frame.phase = Phase::ObjectValue;
                return true;
            }
            fail(Status::Invalid, "expected ':' after object key");
            return false;
        case Phase::ObjectValue:
            return start_value(c);
        case Phase::ObjectAfterValue:
            if (c == ',') {
                if (frame.count >= limits_.max_object_fields) {
                    fail(Status::LimitExceeded, "object field cap reached");
                    return false;
                }
                frame.phase = Phase::ObjectKey;
                return true;
            }
            if (c == '}') return close_container(true);
            fail(Status::Invalid, "expected ',' or '}' in object");
            return false;
    }
    fail(Status::Invalid, "unknown structural phase");
    return false;
}

bool GrammarGuard::start_value(char c) {
    if (!stack_.empty() && !stack_.back().is_object) {
        const Frame & parent = stack_.back();
        if (parent.count >= limits_.max_array_items) {
            fail(Status::LimitExceeded, "array item cap reached");
            return false;
        }
        if (parent.has_schema) {
            const Schema * array = schema_at(parent.schema_path);
            if (array != nullptr && array->type == SchemaType::Array &&
                parent.count >= array->max_items) {
                fail(Status::SchemaMismatch, "array already has max_items");
                return false;
            }
        }
    }

    bool has_schema = false;
    std::vector<size_t> path;
    current_value_schema(has_schema, path);
    const Schema * schema = has_schema ? schema_at(path) : nullptr;
    const SchemaType type = schema != nullptr ? schema->type : SchemaType::Any;

    pending_has_schema_ = has_schema;
    pending_schema_path_ = path;

    auto mismatch = [this](const char * expected) -> bool {
        fail(Status::SchemaMismatch,
             std::string("schema does not allow this value; expected ") +
                 expected);
        return false;
    };

    if (c == '{') {
        if (type != SchemaType::Any && type != SchemaType::Object) {
            return mismatch("object");
        }
        return push_container(true, has_schema, path);
    }
    if (c == '[') {
        if (type != SchemaType::Any && type != SchemaType::Array) {
            return mismatch("array");
        }
        return push_container(false, has_schema, path);
    }
    if (c == '"') {
        if (type != SchemaType::Any && type != SchemaType::String &&
            type != SchemaType::Enum) {
            return mismatch("string");
        }
        return start_string(false);
    }
    if (c == '-' || is_digit(c)) {
        if (type != SchemaType::Any && type != SchemaType::Number &&
            type != SchemaType::Integer) {
            return mismatch("number");
        }
        lex_ = Lex::Number;
        num_state_ = NumState::Start;
        number_buf_.clear();
        return consume_number(c);
    }
    if (c == 't' || c == 'f') {
        if (type != SchemaType::Any && type != SchemaType::Boolean) {
            return mismatch("boolean");
        }
        literal_kind_ = (c == 't') ? 0u : 1u;
        literal_index_ = 1;
        lex_ = Lex::Literal;
        return true;
    }
    if (c == 'n') {
        if (type != SchemaType::Any && type != SchemaType::Null) {
            return mismatch("null");
        }
        literal_kind_ = 2u;
        literal_index_ = 1;
        lex_ = Lex::Literal;
        return true;
    }

    fail(Status::Invalid, "unexpected character at a value position");
    return false;
}

bool GrammarGuard::start_string(bool key) {
    lex_ = Lex::String;
    string_is_key_ = key;
    string_buf_.clear();
    string_high_pending_ = false;
    string_high_value_ = 0;
    unicode_digits_ = 0;
    unicode_value_ = 0;
    return true;
}

bool GrammarGuard::push_container(bool object, bool has_schema,
                                  const std::vector<size_t> & path) {
    if (stack_.size() + 1u > limits_.max_depth) {
        fail(Status::LimitExceeded, "container depth cap reached");
        return false;
    }

    Frame frame;
    frame.is_object = object;
    frame.has_schema = has_schema;
    frame.schema_path = path;
    frame.phase = object ? Phase::ObjectFirstKey : Phase::ArrayFirstValue;
    if (object && has_schema) {
        const Schema * schema = schema_at(path);
        if (schema != nullptr && schema->type == SchemaType::Object) {
            frame.seen.assign(schema->field_names.size(), 0u);
        }
    }
    stack_.push_back(std::move(frame));
    return true;
}

// ---- string / unicode ------------------------------------------------------

bool GrammarGuard::append_string_byte(char c) {
    const size_t cap = string_is_key_
                           ? std::min(limits_.max_string_bytes,
                                      limits_.max_key_bytes)
                           : limits_.max_string_bytes;
    if (string_buf_.size() >= cap) {
        fail(Status::LimitExceeded, "string byte cap reached");
        return false;
    }
    string_buf_.push_back(c);
    return true;
}

bool GrammarGuard::append_codepoint(uint32_t cp) {
    char bytes[4];
    size_t n = 0;
    if (cp <= 0x7fu) {
        bytes[n++] = static_cast<char>(cp);
    } else if (cp <= 0x7ffu) {
        bytes[n++] = static_cast<char>(0xc0u | (cp >> 6u));
        bytes[n++] = static_cast<char>(0x80u | (cp & 0x3fu));
    } else if (cp <= 0xffffu) {
        bytes[n++] = static_cast<char>(0xe0u | (cp >> 12u));
        bytes[n++] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu));
        bytes[n++] = static_cast<char>(0x80u | (cp & 0x3fu));
    } else if (cp <= 0x10ffffu) {
        bytes[n++] = static_cast<char>(0xf0u | (cp >> 18u));
        bytes[n++] = static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu));
        bytes[n++] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu));
        bytes[n++] = static_cast<char>(0x80u | (cp & 0x3fu));
    } else {
        fail(Status::Invalid, "unicode codepoint out of range");
        return false;
    }

    const size_t cap = string_is_key_
                           ? std::min(limits_.max_string_bytes,
                                      limits_.max_key_bytes)
                           : limits_.max_string_bytes;
    if (string_buf_.size() + n > cap) {
        fail(Status::LimitExceeded, "string byte cap reached");
        return false;
    }
    string_buf_.append(bytes, n);
    return true;
}

bool GrammarGuard::finish_unicode_escape() {
    const uint32_t cp = unicode_value_;
    unicode_digits_ = 0;
    unicode_value_ = 0;

    if (string_high_pending_) {
        if (cp < 0xdc00u || cp > 0xdfffu) {
            fail(Status::Invalid,
                 "high surrogate not followed by a low surrogate");
            return false;
        }
        const uint32_t combined =
            0x10000u + ((string_high_value_ - 0xd800u) << 10u) +
            (cp - 0xdc00u);
        string_high_pending_ = false;
        string_high_value_ = 0;
        lex_ = Lex::String;
        return append_codepoint(combined);
    }

    if (cp >= 0xd800u && cp <= 0xdbffu) {
        string_high_pending_ = true;
        string_high_value_ = cp;
        lex_ = Lex::String;
        return true;
    }
    if (cp >= 0xdc00u && cp <= 0xdfffu) {
        fail(Status::Invalid, "lone low surrogate");
        return false;
    }

    lex_ = Lex::String;
    return append_codepoint(cp);
}

bool GrammarGuard::consume_string(char c) {
    switch (lex_) {
        case Lex::String:
            if (string_high_pending_) {
                if (c == '\\') {
                    lex_ = Lex::Escape;
                    return true;
                }
                fail(Status::Invalid,
                     "high surrogate not followed by a \\u escape");
                return false;
            }
            if (c == '"') return complete_string();
            if (c == '\\') {
                lex_ = Lex::Escape;
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                fail(Status::Invalid,
                     "unescaped control byte in string");
                return false;
            }
            return append_string_byte(c);

        case Lex::Escape:
            if (string_high_pending_ && c != 'u') {
                fail(Status::Invalid,
                     "high surrogate must be followed by a \\u low surrogate");
                return false;
            }
            switch (c) {
                case '"': lex_ = Lex::String; return append_string_byte('"');
                case '\\': lex_ = Lex::String; return append_string_byte('\\');
                case '/': lex_ = Lex::String; return append_string_byte('/');
                case 'b': lex_ = Lex::String; return append_string_byte('\b');
                case 'f': lex_ = Lex::String; return append_string_byte('\f');
                case 'n': lex_ = Lex::String; return append_string_byte('\n');
                case 'r': lex_ = Lex::String; return append_string_byte('\r');
                case 't': lex_ = Lex::String; return append_string_byte('\t');
                case 'u':
                    lex_ = Lex::Unicode;
                    unicode_digits_ = 0;
                    unicode_value_ = 0;
                    return true;
                default:
                    fail(Status::Invalid, "unsupported string escape");
                    return false;
            }

        case Lex::Unicode: {
            const int v = hex_value(c);
            if (v < 0) {
                fail(Status::Invalid, "non-hex digit in \\u escape");
                return false;
            }
            unicode_value_ = (unicode_value_ << 4u) |
                             static_cast<uint32_t>(v);
            ++unicode_digits_;
            if (unicode_digits_ < 4) return true;
            return finish_unicode_escape();
        }

        default:
            fail(Status::Invalid, "unknown string state");
            return false;
    }
}

bool GrammarGuard::complete_string() {
    lex_ = Lex::None;

    if (string_is_key_) {
        if (stack_.empty() || !stack_.back().is_object) {
            fail(Status::Invalid, "object key outside an object");
            return false;
        }
        Frame & frame = stack_.back();
        const Schema * object =
            frame.has_schema ? schema_at(frame.schema_path) : nullptr;
        size_t field = kNoField;

        if (object != nullptr && object->type == SchemaType::Object) {
            for (size_t i = 0; i < object->field_names.size(); ++i) {
                if (object->field_names[i] == string_buf_) {
                    field = i;
                    break;
                }
            }
            if (field != kNoField && frame.seen[field] != 0u) {
                fail(Status::SchemaMismatch, "duplicate object field");
                return false;
            }
            if (field == kNoField && !object->allow_unknown_fields) {
                fail(Status::SchemaMismatch, "unknown object field");
                return false;
            }
            if (field != kNoField) frame.seen[field] = 1u;
        }

        if (frame.count >= limits_.max_object_fields) {
            fail(Status::LimitExceeded, "object field cap reached");
            return false;
        }
        ++frame.count;
        frame.key = string_buf_;
        frame.key_field = field;
        frame.phase = Phase::ObjectColon;
        string_buf_.clear();
        return true;
    }

    const Schema * schema = pending_schema();
    if (schema != nullptr && schema->type == SchemaType::Enum) {
        bool found = false;
        for (const std::string & allowed : schema->enum_values) {
            if (allowed == string_buf_) {
                found = true;
                break;
            }
        }
        if (!found) {
            fail(Status::SchemaMismatch, "string is not an allowed enum value");
            return false;
        }
    } else if (schema != nullptr && schema->type != SchemaType::String &&
               schema->type != SchemaType::Any) {
        fail(Status::SchemaMismatch, "string is not allowed by the schema");
        return false;
    }

    string_buf_.clear();
    return complete_value();
}

// ---- number / literal ------------------------------------------------------

bool GrammarGuard::consume_number(char c) {
    NumState next = num_state_;
    int step = 0; // 0 consumed, 1 terminal, 2 invalid
    switch (num_state_) {
        case NumState::Start:
            if (c == '-') next = NumState::Minus;
            else if (c == '0') next = NumState::Zero;
            else if (c >= '1' && c <= '9') next = NumState::Int;
            else step = 2;
            break;
        case NumState::Minus:
            if (c == '0') next = NumState::Zero;
            else if (c >= '1' && c <= '9') next = NumState::Int;
            else step = 2;
            break;
        case NumState::Zero:
            if (c == '.') next = NumState::FracStart;
            else if (c == 'e' || c == 'E') next = NumState::ExpStart;
            else step = 1;
            break;
        case NumState::Int:
            if (c >= '0' && c <= '9') next = NumState::Int;
            else if (c == '.') next = NumState::FracStart;
            else if (c == 'e' || c == 'E') next = NumState::ExpStart;
            else step = 1;
            break;
        case NumState::FracStart:
            if (c >= '0' && c <= '9') next = NumState::Frac;
            else step = 2;
            break;
        case NumState::Frac:
            if (c >= '0' && c <= '9') next = NumState::Frac;
            else if (c == 'e' || c == 'E') next = NumState::ExpStart;
            else step = 1;
            break;
        case NumState::ExpStart:
            if (c == '+' || c == '-') next = NumState::ExpSign;
            else if (c >= '0' && c <= '9') next = NumState::Exp;
            else step = 2;
            break;
        case NumState::ExpSign:
            if (c >= '0' && c <= '9') next = NumState::Exp;
            else step = 2;
            break;
        case NumState::Exp:
            if (c >= '0' && c <= '9') next = NumState::Exp;
            else step = 1;
            break;
    }

    if (step == 0) {
        if (pending_schema() != nullptr &&
            pending_schema()->type == SchemaType::Integer &&
            (c == '.' || c == 'e' || c == 'E')) {
            fail(Status::SchemaMismatch,
                 "integer schema rejects fraction or exponent");
            return false;
        }
        if (number_buf_.size() >= limits_.max_number_bytes) {
            fail(Status::LimitExceeded, "number byte cap reached");
            return false;
        }
        number_buf_.push_back(c);
        num_state_ = next;
        return true;
    }
    if (step == 1) {
        if (!finalize_number()) return false;
        return consume_structural(c);
    }
    fail(Status::Invalid, "invalid number transition");
    return false;
}

bool GrammarGuard::finalize_number() {
    const bool terminal = num_state_ == NumState::Zero ||
                          num_state_ == NumState::Int ||
                          num_state_ == NumState::Frac ||
                          num_state_ == NumState::Exp;
    if (!terminal) {
        fail(Status::Invalid, "incomplete number before delimiter");
        return false;
    }

    const Schema * schema = pending_schema();
    if (schema != nullptr && schema->type == SchemaType::Integer) {
        if (number_buf_.find_first_of(".eE") != std::string::npos) {
            fail(Status::SchemaMismatch,
                 "integer schema rejects fraction or exponent");
            return false;
        }
    } else if (schema != nullptr && schema->type != SchemaType::Number &&
               schema->type != SchemaType::Any) {
        fail(Status::SchemaMismatch, "number is not allowed by the schema");
        return false;
    }

    number_buf_.clear();
    num_state_ = NumState::Start;
    lex_ = Lex::None;
    return complete_value();
}

bool GrammarGuard::consume_literal(char c) {
    const char * text = literal_text(literal_kind_);
    const size_t length = std::strlen(text);
    if (literal_index_ >= length) {
        fail(Status::Invalid, "literal already complete");
        return false;
    }
    if (c != text[literal_index_]) {
        fail(Status::Invalid, "invalid literal transition");
        return false;
    }
    ++literal_index_;
    if (literal_index_ == length) {
        literal_index_ = 0;
        lex_ = Lex::None;
        return complete_value();
    }
    return true;
}

// ---- value/container completion -------------------------------------------

bool GrammarGuard::complete_value() {
    if (stack_.empty()) {
        root_done_ = true;
        return true;
    }
    Frame & parent = stack_.back();
    if (parent.is_object) {
        parent.phase = Phase::ObjectAfterValue;
        return true;
    }
    parent.phase = Phase::ArrayAfterValue;
    ++parent.count;
    if (parent.count > limits_.max_array_items) {
        fail(Status::LimitExceeded, "array item cap reached");
        return false;
    }
    return true;
}

bool GrammarGuard::close_container(bool object) {
    if (stack_.empty()) {
        fail(Status::Invalid, "container close without an open container");
        return false;
    }
    Frame frame = std::move(stack_.back());
    stack_.pop_back();

    if (frame.is_object != object) {
        fail(Status::Invalid, "mismatched container close");
        return false;
    }

    if (frame.has_schema) {
        const Schema * schema = schema_at(frame.schema_path);
        if (object && schema != nullptr &&
            schema->type == SchemaType::Object) {
            for (size_t i = 0; i < schema->field_names.size(); ++i) {
                if (schema->field_required[i] != 0u &&
                    (i >= frame.seen.size() || frame.seen[i] == 0u)) {
                    fail(Status::SchemaMismatch,
                         "required object field is missing");
                    return false;
                }
            }
        }
        if (!object && schema != nullptr &&
            schema->type == SchemaType::Array) {
            if (frame.count < schema->min_items) {
                fail(Status::SchemaMismatch,
                     "array has fewer than min_items");
                return false;
            }
            if (frame.count > schema->max_items) {
                fail(Status::SchemaMismatch,
                     "array has more than max_items");
                return false;
            }
        }
    }

    return complete_value();
}

// ---- deterministic state serialization ------------------------------------

std::string GrammarGuard::state_serialization() const {
    std::string out = "grammar_guard/v1;";
    append_u64(out, "schema_ok", schema_ok_ ? 1u : 0u);
    append_hex(out, "schema_sha", schema_sha_);
    if (!schema_ok_) append_hex(out, "schema_error", schema_error_);

    std::string limits;
    append_u64(limits, "max_depth", limits_.max_depth);
    append_u64(limits, "max_input_bytes", limits_.max_input_bytes);
    append_u64(limits, "max_string_bytes", limits_.max_string_bytes);
    append_u64(limits, "max_key_bytes", limits_.max_key_bytes);
    append_u64(limits, "max_number_bytes", limits_.max_number_bytes);
    append_u64(limits, "max_array_items", limits_.max_array_items);
    append_u64(limits, "max_object_fields", limits_.max_object_fields);
    append_u64(limits, "max_schema_depth", limits_.max_schema_depth);
    append_u64(limits, "max_token_bytes", limits_.max_token_bytes);
    append_hex(out, "limits", limits);

    append_u64(out, "position", position_);
    append_hex(out, "transcript_chain", transcript_chain_);
    append_u64(out, "root_done", root_done_ ? 1u : 0u);
    append_u64(out, "lex", static_cast<uint64_t>(lex_));

    append_u64(out, "pending_has", pending_has_schema_ ? 1u : 0u);
    append_path(out, "pending_path", pending_schema_path_);

    append_u64(out, "string_is_key", string_is_key_ ? 1u : 0u);
    append_hex(out, "string_buf", string_buf_);
    append_u64(out, "string_high_pending", string_high_pending_ ? 1u : 0u);
    append_u64(out, "string_high_value", string_high_value_);
    append_u64(out, "unicode_digits", static_cast<uint64_t>(unicode_digits_));
    append_u64(out, "unicode_value", unicode_value_);

    append_u64(out, "num_state", static_cast<uint64_t>(num_state_));
    append_hex(out, "number_buf", number_buf_);

    append_u64(out, "literal_kind", literal_kind_);
    append_u64(out, "literal_index", literal_index_);

    append_u64(out, "stack_size", stack_.size());
    for (const Frame & frame : stack_) {
        append_u64(out, "frame_object", frame.is_object ? 1u : 0u);
        append_u64(out, "frame_has_schema", frame.has_schema ? 1u : 0u);
        append_path(out, "frame_path", frame.schema_path);
        append_u64(out, "frame_phase", static_cast<uint64_t>(frame.phase));
        append_u64(out, "frame_count", frame.count);
        append_hex(out, "frame_key", frame.key);
        append_u64(out, "frame_key_field",
                   frame.key_field == kNoField
                       ? std::numeric_limits<uint64_t>::max()
                       : static_cast<uint64_t>(frame.key_field));
        append_bits(out, "frame_seen", frame.seen);
    }

    append_u64(out, "failed", failed_ ? 1u : 0u);
    if (failed_) {
        append_u64(out, "failure_status",
                   static_cast<uint64_t>(failure_status_));
        append_u64(out, "failure_position", failure_position_);
        append_hex(out, "failure_detail", failure_detail_);
    }
    return out;
}

std::string GrammarGuard::state_sha256() const {
    return sha256_hex(state_serialization());
}

} // namespace grammar_guard
} // namespace cyber_llama
