#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic structured grammar / schema constrained-decoding
// guard prototype (R134).
//
// This is a classical CPU, deterministic, dependency-free C++17 state machine.
// It has no llama/ggml dependency, no model, no sampler and no vocabulary
// assumption: callers pass next-token candidate STRINGS and receive a boolean
// allow mask. A real server sampler would map its vocabulary to candidate
// strings and apply this mask before sampling.
//
// Supported language (strict JSON subset):
//   object, array, string, number, true, false, null, JSON whitespace.
// Rejected: comments, trailing commas, single quotes, NaN/Infinity, leading
// plus, leading zeroes, unescaped control bytes, multiple root values.
//
// Optional schema subset:
//   Any, Object (named fields, required/optional, allow/deny unknown),
//   Array (item schema, min/max items), String, Number, Integer, Boolean,
//   Null, Enum (allowed string values).
//
// Fail-closed policy:
//   * every rejection is typed: RED:<reason> for invalid input / schema
//     mismatch / limits, NODATA:<reason> for truncation or an unsupported
//     schema;
//   * an unsupported or malformed schema disables the guard (all candidates
//     masked) instead of silently weakening to unconstrained decoding;
//   * depth, input, string, key, number, array-item, object-field and token
//     lengths are bounded;
//   * state is serialized canonically and bound to a SHA-256 digest, so equal
//     streams split across different chunk boundaries produce equal state.
//
// Limitations (honest scope):
//   * prototype grammar guard, not wired into a production sampler;
//   * raw UTF-8 bytes are not Unicode-validated (only JSON control bytes are
//     rejected); \uXXXX escapes are decoded and surrogate pairs are checked;
//   * numbers are grammar-validated but not range/overflow checked;
//   * schema is programmatic C++ (no JSON-schema parser);
//   * a green unit test is not a live model accuracy or server integration
//     claim.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace grammar_guard {

inline constexpr uint32_t kGuardVersion = 1u;
inline constexpr size_t kNoField = static_cast<size_t>(-1);

enum class Status : int32_t {
    Ok = 0,
    Invalid = -1,       // RED:invalid-transition
    Truncated = -2,     // NODATA:truncated-input
    Unsupported = -3,   // NODATA:unsupported-schema
    SchemaMismatch = -4,// RED:schema-mismatch
    LimitExceeded = -5, // RED:limit-exceeded
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_reason(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class SchemaType : uint8_t {
    Any = 0,
    Object = 1,
    Array = 2,
    String = 3,
    Number = 4,
    Integer = 5,
    Boolean = 6,
    Null = 7,
    Enum = 8,
};

const char * schema_type_name(SchemaType type) noexcept;

// A small immutable-by-convention schema tree. `children` is aligned with
// `field_names`/`field_required` for Object, and holds at most one item schema
// at index 0 for Array. Schema construction is validated when a guard is made.
struct Schema {
    SchemaType type = SchemaType::Any;

    std::vector<Schema> children;
    std::vector<std::string> field_names;
    std::vector<uint8_t> field_required; // 1 = required, 0 = optional
    bool allow_unknown_fields = false;
    std::vector<std::string> enum_values; // Enum only
    size_t min_items = 0;
    size_t max_items = std::numeric_limits<size_t>::max();

    static Schema any();
    static Schema object();
    static Schema array();
    static Schema array_of(Schema item);
    static Schema string();
    static Schema number();
    static Schema integer();
    static Schema boolean();
    static Schema null();
    static Schema enumeration(std::vector<std::string> allowed);

    Schema & add_field(std::string name, Schema child, bool required = true);
    Schema & set_items(Schema item);
    Schema & set_allow_unknown_fields(bool allowed);
    Schema & set_items_bounds(size_t min_count, size_t max_count);
};

struct Limits {
    size_t max_depth = 32;          // nested containers
    size_t max_input_bytes = 8192;  // total consumed bytes
    size_t max_string_bytes = 2048; // decoded string value bytes
    size_t max_key_bytes = 256;     // decoded object key bytes
    size_t max_number_bytes = 64;
    size_t max_array_items = 1024;
    size_t max_object_fields = 256;
    size_t max_schema_depth = 16;
    size_t max_token_bytes = 512;   // per candidate string in mask()/allows()
};

struct Result {
    Status status = Status::Ok;
    bool complete = false;
    size_t position = 0; // byte offset before the offending byte, or stream end
    std::string reason;  // stable typed token
    std::string detail;  // human-readable, not part of the contract

    bool ok() const noexcept { return status == Status::Ok; }
};

class GrammarGuard {
public:
    GrammarGuard();
    explicit GrammarGuard(Schema schema, Limits limits = Limits());

    // Feed a chunk. Returns Ok while the prefix is valid (complete may be
    // true), otherwise a sticky typed failure. After failure every call
    // returns the same failure.
    Result feed(std::string_view chunk);

    // End-of-stream check. Finalizes a pending number. Returns Ok only when a
    // complete root value was accepted, NODATA:truncated-input when the prefix
    // is valid but incomplete, or the sticky failure. Open containers and
    // strings remain feedable after a truncated result.
    Result finish();

    // Current snapshot (Ok/incomplete when no failure is latched).
    Result result() const;

    bool schema_supported() const noexcept { return schema_ok_; }
    bool failed() const noexcept { return failed_; }
    bool complete() const noexcept { return root_done_ && !failed_; }

    // True when the candidate token string keeps the state viable. Empty
    // candidates are no-ops and are allowed while viable. Oversized
    // candidates are rejected. Never mutates this guard.
    bool allows(std::string_view candidate) const;
    std::vector<bool> mask(const std::vector<std::string> & candidates) const;

    // Canonical, unambiguous state text and its SHA-256 (lowercase hex).
    std::string state_serialization() const;
    std::string state_sha256() const;

    const Schema & schema() const noexcept { return schema_; }
    const Limits & limits() const noexcept { return limits_; }

    void reset();

private:
    enum class Phase : uint8_t {
        ArrayFirstValue = 0,
        ArrayValue = 1,
        ArrayAfterValue = 2,
        ObjectFirstKey = 3,
        ObjectKey = 4,
        ObjectColon = 5,
        ObjectValue = 6,
        ObjectAfterValue = 7,
    };

    enum class Lex : uint8_t {
        None = 0,
        String = 1,
        Escape = 2,
        Unicode = 3,
        Number = 4,
        Literal = 5,
    };

    enum class NumState : uint8_t {
        Start = 0,
        Minus = 1,
        Zero = 2,
        Int = 3,
        FracStart = 4,
        Frac = 5,
        ExpStart = 6,
        ExpSign = 7,
        Exp = 8,
    };

    struct Frame {
        bool is_object = false;
        bool has_schema = false;
        std::vector<size_t> schema_path;
        Phase phase = Phase::ArrayFirstValue;
        size_t count = 0; // array items or object members
        std::string key;
        size_t key_field = kNoField;
        std::vector<uint8_t> seen; // object schema fields already seen
    };

    const Schema * schema_at(const std::vector<size_t> & path) const;
    const Schema * pending_schema() const;

    bool current_value_schema(bool & has, std::vector<size_t> & path) const;

    bool consume_char(char c);
    bool consume_structural(char c);
    bool consume_string(char c);
    bool consume_number(char c);
    bool consume_literal(char c);

    bool start_value(char c);
    bool start_string(bool key);
    bool push_container(bool object, bool has_schema,
                        const std::vector<size_t> & path);
    bool complete_string();
    bool finish_unicode_escape();
    bool append_string_byte(char c);
    bool append_codepoint(uint32_t cp);
    bool finalize_number();
    bool complete_value();
    bool close_container(bool object);

    bool validate_schema(const Schema & schema, size_t depth,
                         std::string & error) const;
    static std::string serialize_schema(const Schema & schema, size_t depth);

    void fail(Status status, std::string detail);
    Result ok_result() const;
    Result truncated_result() const;
    Result failure_result() const;
    Result init_failure_result() const;

    Schema schema_;
    Limits limits_;
    bool schema_ok_ = true;
    std::string schema_error_;
    std::string schema_sha_;

    std::vector<Frame> stack_;
    bool root_done_ = false;
    size_t position_ = 0;
    // Rolling SHA-256 chain over consumed bytes: binds the state digest to the
    // exact prefix (tamper-evident) while staying chunk-boundary independent.
    std::string transcript_chain_;

    Lex lex_ = Lex::None;

    bool pending_has_schema_ = true;
    std::vector<size_t> pending_schema_path_;

    bool string_is_key_ = false;
    std::string string_buf_;
    bool string_high_pending_ = false;
    uint32_t string_high_value_ = 0;
    int unicode_digits_ = 0;
    uint32_t unicode_value_ = 0;

    NumState num_state_ = NumState::Start;
    std::string number_buf_;

    uint8_t literal_kind_ = 0; // 0 true, 1 false, 2 null
    size_t literal_index_ = 0;

    bool failed_ = false;
    Status failure_status_ = Status::Invalid;
    std::string failure_detail_;
    size_t failure_position_ = 0;
};

// Self-contained FIPS 180-4 SHA-256, lowercase hex. Exposed so the deterministic
// state digest can be checked against published vectors.
std::string sha256_hex(std::string_view data);

} // namespace grammar_guard
} // namespace cyber_llama
