// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module tool_call_parser; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (parser for standard JSON/XML/markdown tool-call formats).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// Deterministic model-emitted tool/function call parser + validator (R246).
//
// Clean-room, dependency-free C++17 prototype. Pure classical CPU: no I/O, no
// subprocess, no filesystem, no network, no wall clock, no randomness, no
// model/tokenizer/ggml dependency and no code execution. Every input byte is
// treated as DATA. Argument values are parsed, schema-checked and canonicalized
// but are never evaluated, interpolated into a shell, or otherwise acted on.
//
// Supported model-emission formats (non-overlapping, left-to-right):
//   1. strict JSON call object(s):
//        {"name":"t","arguments":{...}}       {"tool":"t","arguments":{...}}
//        {"function":{"name":"t","arguments":...}}   (optional id/type)
//        {"tool_calls":[ ... ]}               root JSON array of call objects
//        `arguments` may be an object or a strict JSON object string.
//   2. XML-like tags:
//        <tool_call>{call JSON}</tool_call>   <function_call>...</function_call>
//        <tool_call name="t">{args JSON}</tool_call>
//   3. Markdown fenced JSON (json / tool_call / tool / function_call fences).
//   4. Function-style:  t({json args})   t(key=1, name="x", flag=true)
//   5. [TOOL_CALLS] followed by a JSON call array/object.
//   6. Multiple calls and surrounding plain text mixed in one emission.
//
// Fail-closed typing:
//   * OK                           parsed and validated; calls + canonical
//                                  output + SHA receipt populated.
//   * NODATA:<reason>              no call candidate present (empty input or
//                                  plain text); never a pass.
//   * RED:<reason>                 malformed, truncated, ambiguous, duplicate,
//                                  schema violation, cap exceeded, security
//                                  rejection (injection/secret/quarantine).
// Structural errors, duplicates and schema errors are rejected. Opt-in
// config.allow_partial retains structurally valid schema-valid calls alongside
// rejected entries, but the overall result stays RED:partial-failure so a
// caller must make an explicit policy decision before using them.
//
// Security / quarantine integration:
//   * injection / override / role-spoof / delimiter / forged-call / zero-width
//     obfuscation / shell active-content markers;
//   * secret patterns (key prefixes, bearer tokens, private-key blocks,
//     password/api-key assignments) rejected without echoing the secret;
//   * quarantine markers (UnknownQuarantine, <|quarantine|>, [QUARANTINE],
//     QUARANTINE:) rejected and flagged quarantined;
//   * deterministic quarantine ids q-<12 hex> matching the shared marker shape.
//   Findings are recorded by offset + span SHA + signature, never by raw secret.
//
// Determinism: identical input + specs + config always yields byte-identical
// calls, canonical output, diagnostics, findings and receipt. The receipt is
// SHA-256 sealed and re-verifiable; verify_receipt() also rebuilds it so field
// or call tampering is detected.
//
// Limitations: prototype, not wired into a production server loop; JSON schema
// is programmatic C++ (no JSON-Schema document parser); a green unit test is a
// prototype check, not a live model-accuracy claim.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tool_call_parser {

inline constexpr uint32_t kParserVersion = 1u;

// Hard caps: caller configuration cannot raise these.
inline constexpr size_t kHardMaxInputBytes = 1u << 20;
inline constexpr size_t kHardMaxCalls = 256u;
inline constexpr size_t kHardMaxDepth = 64u;
inline constexpr size_t kHardMaxStringBytes = 1u << 16;
inline constexpr size_t kHardMaxObjectFields = 256u;
inline constexpr size_t kHardMaxArrayItems = 512u;
inline constexpr size_t kHardMaxArguments = 128u;
inline constexpr size_t kHardMaxNumberBytes = 128u;
inline constexpr size_t kHardMaxDiagnostics = 64u;
inline constexpr size_t kMaxToolNameBytes = 64u;
inline constexpr size_t kMaxCallIdBytes = 64u;

// FIPS 180-4 SHA-256, lowercase hex. Self-contained.
std::string sha256_hex(std::string_view data);

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

enum class Kind : int32_t {
    Ok     = 0,
    NoData = 1,
    Red    = 2,
};

const char * kind_name(Kind kind) noexcept;

enum class Code : int32_t {
    Ok = 0,

    // Typed absence (valid absence of a call, never a pass).
    NoDataNoToolCall = 1,      // "NODATA:no-tool-call"
    NoDataEmptyInput = 2,      // "NODATA:empty-input"
    NoDataNoSchema   = 3,      // "NODATA:no-schema"

    // Red: structural / schema / security refusal.
    RedInvalidConfig       = 100, // "RED:invalid-config"
    RedInvalidSchema       = 101, // "RED:invalid-schema"
    RedMalformedJson       = 102, // "RED:malformed-json"
    RedTruncatedInput      = 103, // "RED:truncated-input"
    RedMalformedTag        = 104, // "RED:malformed-tag"
    RedMalformedFence      = 105, // "RED:malformed-fence"
    RedMalformedFunction   = 106, // "RED:malformed-function"
    RedInvalidCallShape    = 107, // "RED:invalid-call-shape"
    RedAmbiguousCall       = 108, // "RED:ambiguous-call"
    RedDuplicateKey        = 109, // "RED:duplicate-key"
    RedDuplicateCall       = 110, // "RED:duplicate-call"
    RedDuplicateCallId     = 111, // "RED:duplicate-call-id"
    RedUnknownField        = 112, // "RED:unknown-field"
    RedInvalidCallId       = 113, // "RED:invalid-call-id"
    RedInvalidArguments    = 114, // "RED:invalid-arguments"
    RedUnknownTool         = 115, // "RED:unknown-tool"
    RedUnknownArgument     = 116, // "RED:unknown-argument"
    RedMissingArgument     = 117, // "RED:missing-argument"
    RedTypeMismatch        = 118, // "RED:type-mismatch"
    RedEnumMismatch        = 119, // "RED:enum-mismatch"
    RedValueOutOfRange     = 120, // "RED:value-out-of-range"
    RedTooManyArguments    = 121, // "RED:too-many-arguments"
    RedTooManyCalls        = 122, // "RED:too-many-calls"
    RedInputTooLarge       = 123, // "RED:input-too-large"
    RedDepthExceeded       = 124, // "RED:depth-exceeded"
    RedLimitExceeded       = 125, // "RED:limit-exceeded"
    RedInvalidUtf8         = 126, // "RED:invalid-utf8"
    RedNumberInvalid       = 127, // "RED:number-invalid"
    RedInjectionSuspected  = 128, // "RED:injection-suspected"
    RedSecretMaterial      = 129, // "RED:secret-material"
    RedQuarantineMarker    = 130, // "RED:quarantine-marker"
    RedPartialFailure      = 131, // "RED:partial-failure"
};

Kind code_kind(Code code) noexcept;
const char * code_name(Code code) noexcept;

// ---------------------------------------------------------------------------
// Typed argument values
// ---------------------------------------------------------------------------

enum class ArgType : uint8_t {
    String  = 0,
    Integer = 1,
    Number  = 2,
    Boolean = 3,
    Null    = 4,
    Enum    = 5,
    Array   = 6,
    Object  = 7,
    Any     = 8,
};

const char * arg_type_name(ArgType type) noexcept;

struct ArgValue {
    ArgType type = ArgType::String;
    std::string text;       // String / Enum
    int64_t integer = 0;    // Integer
    double number = 0.0;    // Number (finite)
    bool boolean = false;   // Boolean
    std::vector<ArgValue> array; // Array
    std::vector<std::pair<std::string, ArgValue>> object; // Object, sorted by key

    static ArgValue make_string(std::string v);
    static ArgValue make_integer(int64_t v);
    static ArgValue make_number(double v);
    static ArgValue make_boolean(bool v);
    static ArgValue make_null();
    static ArgValue make_enum(std::string v);

    // Type-tagged, length-prefixed canonical encoding (unambiguous).
    std::string canonical() const;
    // Deterministic canonical JSON representation.
    std::string to_json() const;

    bool operator==(const ArgValue & other) const;
    bool operator!=(const ArgValue & other) const { return !(*this == other); }
};

// ---------------------------------------------------------------------------
// Tool schema / specs
// ---------------------------------------------------------------------------

struct ArgumentSpec {
    std::string name;
    ArgType type = ArgType::String;
    bool required = true;
    bool nullable = false;             // null accepted for this argument
    size_t max_bytes = 4096u;          // string bytes / encoded array|object bytes
    size_t min_bytes = 0u;             // string bytes only
    int64_t min_integer = std::numeric_limits<int64_t>::min();
    int64_t max_integer = std::numeric_limits<int64_t>::max();
    double min_number = -1.7976931348623157e308;
    double max_number = 1.7976931348623157e308;
    std::vector<std::string> enum_values; // Enum / String-with-enum constraint
    ArgType item_type = ArgType::Any;  // Array element type
    size_t min_items = 0u;             // Array / Object
    size_t max_items = 64u;            // Array / Object
};

struct ToolSpec {
    std::string name;
    std::string description;
    std::vector<ArgumentSpec> arguments;
    bool allow_unknown_arguments = false;
    size_t max_arguments = 32u;
};

// Validates names (unique), argument names (unique), bounds and enums.
bool validate_specs(const std::vector<ToolSpec> & specs, std::string * why = nullptr);
// Order-independent SHA-256 of the semantic schema (names/types/limits).
std::string schema_digest(const std::vector<ToolSpec> & specs);

// ---------------------------------------------------------------------------
// Parser configuration / results
// ---------------------------------------------------------------------------

inline constexpr size_t kDefaultMaxInputBytes = 65536u;
inline constexpr size_t kDefaultMaxCalls = 16u;
inline constexpr size_t kDefaultMaxDepth = 16u;
inline constexpr size_t kDefaultMaxStringBytes = 8192u;
inline constexpr size_t kDefaultMaxObjectFields = 64u;
inline constexpr size_t kDefaultMaxArrayItems = 64u;
inline constexpr size_t kDefaultMaxArguments = 32u;
inline constexpr size_t kDefaultMaxNumberBytes = 64u;

struct ParseConfig {
    size_t max_input_bytes = kDefaultMaxInputBytes;
    size_t max_calls = kDefaultMaxCalls;
    size_t max_depth = kDefaultMaxDepth;
    size_t max_string_bytes = kDefaultMaxStringBytes;
    size_t max_key_bytes = 256u;
    size_t max_object_fields = kDefaultMaxObjectFields;
    size_t max_array_items = kDefaultMaxArrayItems;
    size_t max_arguments = kDefaultMaxArguments;
    size_t max_number_bytes = kDefaultMaxNumberBytes;

    bool require_known_tool = true;       // unknown tool name -> RED:unknown-tool
    bool allow_plain_text = true;         // surrounding text allowed
    bool reject_duplicate_calls = true;   // identical tool+args duplicates -> RED
    bool safe_coerce_scalars = false;     // explicit, non-eval scalar coercion
    bool allow_partial = false;           // opt-in partial retention (still RED)
    bool allow_omitted_arguments = true;  // missing arguments means {}

    bool detect_injection = true;
    bool detect_secrets = true;
    bool detect_quarantine_markers = true;
    bool detect_active_content = true;
};

enum class Format : uint8_t {
    Json = 0,
    XmlTag = 1,
    FencedJson = 2,
    FunctionStyle = 3,
    ToolCallsMarker = 4,
};

const char * format_name(Format format) noexcept;

struct ToolCall {
    std::string call_id;
    std::string tool;
    std::vector<std::pair<std::string, ArgValue>> arguments; // sorted by name
    Format format = Format::Json;
    size_t source_start = 0;
    size_t source_end = 0;
    std::string canonical_arguments;
    std::string call_digest;
};

struct TextSegment {
    size_t start = 0;
    size_t end = 0;
    std::string text;
    std::string sha256;
};

struct Diagnostic {
    Code code = Code::Ok;
    std::string reason;
    std::string detail;
    size_t position = 0;
};

struct RejectedCall {
    std::string tool;
    Code code = Code::Ok;
    std::string reason;
    std::string detail;
    Format format = Format::Json;
    size_t position = 0;
};

struct SecurityFinding {
    std::string kind;          // injection / secret / quarantine / active / obfuscation
    std::string signature;     // stable rule id
    size_t start = 0;
    size_t end = 0;
    std::string span_sha256;
    std::string quarantine_id; // "q-" + 12 hex
};

struct ParseResult {
    Kind kind = Kind::NoData;
    Code code = Code::NoDataEmptyInput;
    std::string reason;        // code_name(code)
    bool partial = false;
    bool quarantined = false;

    std::vector<ToolCall> calls;          // populated only when kind == Ok, or
                                           // opt-in partial retention (partial == true)
    std::vector<RejectedCall> rejected;
    std::vector<TextSegment> text;
    std::vector<Diagnostic> diagnostics;
    std::vector<SecurityFinding> findings;
    std::vector<std::string> quarantine_ids; // sorted unique

    size_t input_bytes = 0;
    std::string input_sha256;
    std::string schema_sha256;
    std::string canonical;        // canonical calls JSON (empty unless calls exist)
    std::string receipt_json;
    std::string receipt_sha256;
};

ParseResult parse_calls(std::string_view input,
                        const std::vector<ToolSpec> & specs,
                        const ParseConfig & config = ParseConfig());

// ---------------------------------------------------------------------------
// Canonical output + receipt
// ---------------------------------------------------------------------------

std::string canonical_arguments(const std::vector<std::pair<std::string, ArgValue>> & args);
std::string canonical_arguments_json(const std::vector<std::pair<std::string, ArgValue>> & args);
std::string canonical_call_json(const ToolCall & call);
std::string canonical_calls_json(const std::vector<ToolCall> & calls);

std::string build_receipt_json(const ParseResult & result);
bool verify_receipt(const ParseResult & result);
// "OK" | "NODATA:receipt-missing" | "RED:tamper-receipt"
std::string verify_receipt_status(const ParseResult & result);

// Deterministic quarantine id with the shared marker shape: "q-" + 12 hex.
std::string make_quarantine_id(std::string_view kind,
                               std::string_view signature,
                               std::string_view span_bytes);

// ---------------------------------------------------------------------------
// Matched naive baseline control (intentionally weak; for comparative tests)
// ---------------------------------------------------------------------------
//
// Scans for the first `"name"` / `"tool"` key and returns the following quoted
// string without strict JSON parsing, duplicate-key checks, schema checks,
// injection/secret scanning, format handling or multi-call tracking. It is a
// deliberately naive regex/substring baseline, not a parser.
struct NaiveControlResult {
    bool accepted = false;
    std::string tool;
    size_t position = 0;
    std::string detail;
};

NaiveControlResult naive_extract_first_call(std::string_view input);

} // namespace tool_call_parser
} // namespace cyber_llama
