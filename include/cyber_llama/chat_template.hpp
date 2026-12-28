#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic model-agnostic chat / tool / reasoning template
// compiler (clean-room prototype, R143).
//
// This module turns a normalized conversation (system / user / assistant /
// tool / reasoning / evidence turns with tool-call metadata) into canonical
// prompt text using a small, strict template grammar. It is a pure CPU,
// dependency-free layer: no tokenizer, no model, no llama/ggml types, no
// network, no filesystem, no randomness, no wall clock.
//
// Grammar subset (a deliberately small Jinja-like surface):
//   {{ path.to.value }}          variable interpolation
//   {% for item in list %}       loop over a list value
//   {% endfor %}
//   {% if path %} ... {% else %} ... {% endif %}
//   {% if not path %} ... {% endif %}
//   {# comment #}
// Paths are dotted identifiers. Unknown tags, unterminated blocks, composite
// interpolation and invalid identifiers are typed RED malformed-template
// errors -- never silently ignored.
//
// Guarantees:
//   * normalized Message schema with role / name / tool_call_id / tool calls;
//   * descriptor digest (SHA-256) seals the template, special tokens, stop
//     sequences, supported roles and tool flags; a mismatch is RED tamper;
//   * strict escaping of untrusted content: C0 control characters, registered
//     special tokens and generic <|...|> markers are neutralized, stop
//     sequences are redacted to a safe sentinel, and Latin/Cyrillic/Greek
//     homoglyph mixing is detected (optionally rejected);
//   * truncation-free budget checking: lexical token estimate only, an
//     over-budget render fails typed RED budget-exceeded and produces no text;
//   * model-family presets (ChatML, Llama 2/3, Mistral, Qwen, Gemma, Phi,
//     DeepSeek) plus an honest generic fallback flagged NODATA;
//   * typed NODATA / RED for missing variables, missing or unsupported roles,
//     unsupported tools, malformed templates/messages, tamper, injection,
//     invalid UTF-8 and oversize input;
//   * deterministic canonical output and SHA-256 receipt.
//
// C++17. Classical CPU only -- no quantum mechanism is claimed.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace chat_template {

// Hard structural limits (fail closed, never truncate).
inline constexpr uint32_t kTemplateVersion = 1u;
inline constexpr size_t kMaxTemplateBytes = 65536u;
inline constexpr size_t kMaxMessages = 4096u;
inline constexpr size_t kMaxContentBytes = 1u << 20;
inline constexpr size_t kMaxNameBytes = 256u;
inline constexpr size_t kMaxToolCallsPerMessage = 64u;
inline constexpr size_t kMaxToolDefs = 256u;
inline constexpr size_t kMaxSpecialTokens = 64u;
inline constexpr size_t kMaxStopSequences = 64u;
inline constexpr size_t kMaxTokenBytes = 256u;
inline constexpr size_t kMaxOutputBytes = 8u << 20;
inline constexpr size_t kMaxGrammarDepth = 32u;
inline constexpr size_t kDefaultMaxTokens = 4096u;

// ---------------------------------------------------------------------------
// Typed status: OK / NODATA:<reason> / RED:<reason>
// ---------------------------------------------------------------------------

enum class Kind : int32_t {
    Ok = 0,
    NoData = 1,
    Red = 2,
};

enum class Code : int32_t {
    Ok = 0,

    // Typed absence: the input is valid but the needed data is not there, or
    // the requested capability is not supported. Never treated as a pass.
    NoDataMissingVariable = 1,
    NoDataMissingRole = 2,
    NoDataUnsupportedRole = 3,
    NoDataUnsupportedTool = 4,
    NoDataNoTemplate = 5,
    NoDataGenericFallback = 6,
    NoDataEmptyMessage = 7,

    // Red: the input is malformed, unsafe or has been tampered with. Rendering
    // stops and no prompt text is produced.
    RedMalformedTemplate = 100,
    RedMalformedMessage = 101,
    RedBudgetExceeded = 102,
    RedInjectionSuspected = 103,
    RedTamper = 104,
    RedInvalidUtf8 = 105,
    RedControlChar = 106,
    RedTooLarge = 107,
};

Kind code_kind(Code code);
const char * code_name(Code code);

// ---------------------------------------------------------------------------
// Normalized turn schema
// ---------------------------------------------------------------------------

enum class Role : int32_t {
    System = 0,
    User = 1,
    Assistant = 2,
    Tool = 3,
    Reasoning = 4,
    Evidence = 5,
};

const char * role_name(Role role);
bool parse_role(const std::string & name, Role & out);

struct ToolCall {
    std::string id;             // provider/tool-call id, required and unique
    std::string name;           // tool/function name
    std::string arguments;      // raw JSON arguments (opaque, bounded, escaped)
};

struct Message {
    Role role = Role::User;
    std::string content;
    std::string name;           // optional participant / tool name
    std::string tool_call_id;    // required for Role::Tool results
    std::vector<ToolCall> tool_calls;  // usually on Role::Assistant
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters;     // raw JSON schema (opaque, bounded, escaped)
};

// ---------------------------------------------------------------------------
// Template grammar / AST
// ---------------------------------------------------------------------------

enum class NodeKind : int32_t {
    Text = 0,
    Variable = 1,
    For = 2,
    If = 3,
};

struct Node {
    NodeKind kind = NodeKind::Text;
    std::string text;           // Text literal (trusted template text)
    std::string path;           // Variable / For iterable / If condition path
    std::string binding;        // For loop variable name
    bool negate = false;        // If with `not`
    std::vector<Node> body;     // For / If body
    std::vector<Node> else_body;  // If else branch
};

struct TemplateAst {
    std::vector<Node> nodes;
    std::vector<std::string> required_variables;  // sorted, unique root names
    bool uses_tools = false;      // references tools / has_tools / tool fields
    bool uses_reasoning = false;  // references a reasoning/evidence role field
};

// Parse the grammar subset above. On failure returns a RED code and, when
// `detail` is non-null, a short bounded diagnostic (no untrusted payload echo).
Code parse_template(const std::string & source, TemplateAst & out,
                    std::string * detail = nullptr);

// ---------------------------------------------------------------------------
// Descriptors and model-family presets
// ---------------------------------------------------------------------------

enum class Family : int32_t {
    Generic = 0,
    ChatMl = 1,
    Llama2 = 2,
    Llama3 = 3,
    Mistral = 4,
    Qwen = 5,
    Gemma = 6,
    Phi = 7,
    DeepSeek = 8,
};

const char * family_name(Family family);
bool parse_family(const std::string & name, Family & out);

struct TemplateDescriptor {
    std::string name;                      // stable preset name
    Family family = Family::Generic;
    std::string source;                    // grammar text (trusted)
    std::vector<std::string> special_tokens;
    std::vector<std::string> stop_sequences;
    std::vector<Role> supported_roles;      // empty means all roles
    std::vector<Role> required_roles;       // roles that must appear
    bool supports_tools = false;
    bool supports_reasoning = false;
    bool fallback = false;                 // honest generic fallback marker
    std::string digest;                    // sealed canonical SHA-256
};

// Canonical descriptor digest: fills / verifies TemplateDescriptor::digest.
Code seal_descriptor(TemplateDescriptor & descriptor);
Code verify_descriptor(const TemplateDescriptor & descriptor);

// Built-in preset for a family (always sealed). Family::Generic is the
// explicit generic fallback template.
TemplateDescriptor preset_template(Family family);

// Map a model id / path to a family by deterministic lowercase substring
// matching. Unknown ids return Family::Generic.
Family detect_family(const std::string & model_id);

struct ResolveResult {
    Code code = Code::Ok;
    Family family = Family::Generic;
    TemplateDescriptor descriptor;
    bool fallback = false;
    std::string detail;
};

// Resolve a model id to a sealed descriptor. An unknown id falls back to the
// generic template: code is NODATA:generic-fallback and fallback is true when
// `allow_generic_fallback` is set, otherwise NODATA:no-template and the
// descriptor is empty. Never pretends a fallback is a specific family.
ResolveResult resolve_template(const std::string & model_id,
                               bool allow_generic_fallback = true);

// ---------------------------------------------------------------------------
// Policy / budget / reports
// ---------------------------------------------------------------------------

struct Budget {
    size_t max_tokens = kDefaultMaxTokens;
    size_t max_bytes = kMaxOutputBytes;
};

struct BudgetReport {
    size_t bytes = 0;
    size_t estimated_tokens = 0;
    bool within_bytes = true;
    bool within_tokens = true;
    bool ok() const { return within_bytes && within_tokens; }
};

// Deterministic lexical token estimate (NOT a tokenizer): alphanumeric runs
// cost ceil(len/4), each non-space punctuation byte costs one, whitespace is
// free. Used only for budget admission, never for truncation.
size_t estimate_tokens(const std::string & text);
BudgetReport check_budget(const std::string & text, const Budget & budget);

struct SecurityPolicy {
    bool escape_control_chars = true;       // neutralize C0 controls
    bool reject_control_chars = false;      // RED instead of escape
    bool neutralize_special_tokens = true;  // break <|...|> markers
    bool reject_special_tokens = false;     // RED instead of neutralize
    bool neutralize_stop_sequences = true;
    bool detect_mixed_script = true;
    bool reject_mixed_script = true;        // Latin/Cyrillic/Greek mixing
};

struct RenderOptions {
    Budget budget;
    SecurityPolicy security;
    bool require_sealed_descriptor = true;
};

struct EscapeReport {
    bool special_token_neutralized = false;
    bool stop_sequence_neutralized = false;
    bool mixed_script = false;
    size_t special_tokens_neutralized = 0;
    size_t stop_sequences_neutralized = 0;
    size_t control_escaped = 0;
};

// Escape one untrusted string. `out` is only meaningful when the returned code
// is Ok. Injection/tamper/UTF-8/control failures are typed RED.
Code escape_untrusted(const std::string & input,
                      const std::vector<std::string> & special_tokens,
                      const std::vector<std::string> & stop_sequences,
                      const SecurityPolicy & policy, std::string & out,
                      EscapeReport & report);

struct ValidationReport {
    Code code = Code::Ok;
    std::string detail;
    size_t messages = 0;
    size_t tool_calls = 0;
    size_t tool_defs = 0;
    std::vector<std::string> required_variables;
};

Code validate(const TemplateDescriptor & descriptor,
              const TemplateAst & ast,
              const std::vector<Message> & messages,
              const std::vector<ToolDef> & tools,
              const RenderOptions & options, ValidationReport & report);

struct RenderResult {
    Code code = Code::Ok;
    std::string detail;
    std::string text;          // canonical prompt text (empty unless rendered)
    std::string receipt;       // SHA-256 of the canonical render record
    std::string template_digest;
    Family family = Family::Generic;
    bool fallback = false;
    size_t bytes = 0;
    size_t estimated_tokens = 0;
    std::vector<Role> roles;    // rendered role sequence
    EscapeReport escape;
};

// Validate, escape, render and budget-check a conversation. On any non-Ok code
// `text` is empty: this layer never emits a partial/truncated prompt. The
// receipt is deterministic over family, template digest, role sequence,
// fallback flag, token estimate and output digest.
Code render(const TemplateDescriptor & descriptor, const TemplateAst & ast,
            const std::vector<Message> & messages,
            const std::vector<ToolDef> & tools,
            const RenderOptions & options, RenderResult & result);

// Convenience: resolve -> parse -> render in one deterministic call. The
// result records the resolved family and fallback flag. A fallback render is
// still labelled NoDataGenericFallback in `detail`-style reporting via
// `fallback`, but produces honest generic text with code Ok.
Code render_model(const std::string & model_id,
                  const std::vector<Message> & messages,
                  const std::vector<ToolDef> & tools,
                  const RenderOptions & options, RenderResult & result);

// ---------------------------------------------------------------------------
// Special-token / stop-sequence helpers
// ---------------------------------------------------------------------------

struct StopMatch {
    bool found = false;
    size_t index = 0;      // index into the stop list
    size_t position = 0;   // byte offset in the text
};

// Earliest stop occurrence; ties resolved by the lowest stop index.
StopMatch find_stop_sequence(const std::string & text,
                             const std::vector<std::string> & stops);

// Self-contained SHA-256 (hex, lowercase). Used for descriptor sealing and
// render receipts.
std::string sha256_hex(const std::string & data);

} // namespace chat_template
} // namespace cyber_llama
