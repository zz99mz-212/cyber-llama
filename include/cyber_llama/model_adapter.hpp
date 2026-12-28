#pragma once

// -----------------------------------------------------------------------------
// Deterministic model-interface adapter prototype (clean-room C++17, R231).
//
// Purpose: one model-agnostic adapter layer that composes the independent
// cyber-llama prototypes into a single validated interface:
//   * token_codec   -- vocabulary + encode/decode (tokenizer)
//   * chat_template -- template grammar, render, escaping, stop sequences
//   * model_catalog -- model metadata descriptor (architecture geometry)
//   * dynamic_arch  -- architecture capability probe / family resolution
//   * gguf_probe    -- GGUF capability descriptor and typed missing fields
//   * grammar_guard -- strict JSON validation for tool-call arguments
//
// The adapter is constructed from a ModelSpec (or a catalog/dynamic-arch/GGUF
// metadata view), a compiled vocabulary (or raw vocab entries), and a template
// binding (family preset, explicit template source, or a sealed descriptor).
// Construction validates the tokenizer, template, capabilities, tool /
// reasoning support and the context budget. Every rejection is typed:
//   NODATA:<reason> -- valid input, required data/capability absent
//   RED:<reason>    -- malformed, unsafe, over budget or tampered input
//
// APIs: render a conversation (with tool definitions/messages), encode and
// decode tokens/messages, stop-sequence detection, token-budget checking,
// family-preset / honest generic-fallback format resolution, and a
// deterministic canonical adapter descriptor with a SHA-256 receipt that can
// be verified (tamper -> RED:tamper).
//
// A matched template baseline control renders the same conversation through
// the family preset (generic preset for a fallback adapter), so a caller can
// compare a customised template against the canonical control.
//
// Honest scope: this is a prototype. It is not a model loader, sampler or
// server; the token counts are real tokenizer counts but no model accuracy,
// throughput or production wiring is claimed. Classical CPU only -- no
// quantum mechanism is claimed or used.
// -----------------------------------------------------------------------------

#include "cyber_llama/chat_template.hpp"
#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/gguf_probe.hpp"
#include "cyber_llama/grammar_guard.hpp"
#include "cyber_llama/model_catalog.hpp"
#include "cyber_llama/token_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace model_adapter {

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

enum class AdapterKind : int32_t {
    Ok     = 0,
    NoData = 1,
    Red    = 2,
};

enum class AdapterCode : int32_t {
    Ok = 0,

    // Typed absence: valid input, required data or capability not present.
    NoDataMissingModel       = 1,
    NoDataMissingVocab       = 2,
    NoDataMissingTemplate    = 3,
    NoDataMissingCapability  = 4,
    NoDataGenericFallback    = 5,
    NoDataUnsupportedRole    = 6,
    NoDataUnsupportedTool    = 7,
    NoDataUnsupportedReasoning = 8,
    NoDataContextUnknown     = 9,
    NoDataEmptyConversation  = 10,

    // Rejection: malformed, unsafe, over budget or tampered input.
    RedMalformedSpec       = 100,
    RedMalformedTemplate   = 101,
    RedMalformedVocab      = 102,
    RedMalformedMessage    = 103,
    RedDuplicate           = 104,
    RedOverBudget          = 105,
    RedInjectionSuspected  = 106,
    RedTamper              = 107,
    RedEncodeFailed        = 108,
    RedDecodeFailed        = 109,
    RedArchitectureMismatch = 110,
};

AdapterKind adapter_code_kind(AdapterCode code) noexcept;
const char * adapter_code_name(AdapterCode code) noexcept;
// Stable typed token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * adapter_code_reason(AdapterCode code) noexcept;

// Direction-neutral mappings from the composed prototypes.
AdapterCode adapter_code_from_template(chat_template::Code code) noexcept;
AdapterCode adapter_code_from_token(token_codec::TokenStatus status) noexcept;

// ---------------------------------------------------------------------------
// Model descriptor view
// ---------------------------------------------------------------------------

// Minimal model identity + geometry shared by every metadata source. Zero /
// empty fields mean "not supplied" (typed absence), never a fabricated value.
struct ModelSpec {
    std::string model_id;
    std::string architecture;
    std::string name;
    std::string quantization;

    uint32_t context_length = 0;
    uint32_t n_vocab        = 0;
    uint32_t n_layer        = 0;
    uint32_t n_embd         = 0;
    uint32_t n_head         = 0;
    uint32_t n_head_kv      = 0;

    bool tool_calling = false;
    bool reasoning    = false;
    bool multimodal   = false;

    // Optional capability fields reported absent by the source metadata.
    std::vector<std::string> absent_fields;
};

ModelSpec model_spec_from_catalog(const catalog::ModelDescriptor & desc);
ModelSpec model_spec_from_metadata(const catalog::RawMetadata & meta);
ModelSpec model_spec_from_arch(const dynarch::ArchCapabilities & caps);
ModelSpec model_spec_from_gguf(const gguf_probe::CapabilityDescriptor & desc);

// ---------------------------------------------------------------------------
// Template resolution (family preset / honest generic fallback)
// ---------------------------------------------------------------------------

struct TemplateResolution {
    AdapterCode code = AdapterCode::NoDataMissingTemplate;
    std::string reason = "NODATA:missing-template";
    std::string detail;

    chat_template::Family family = chat_template::Family::Generic;
    chat_template::TemplateDescriptor descriptor;
    bool fallback = false;
};

// `hint` wins when it is not Generic; otherwise (when auto_detect is set) the
// family is detected from model_id. An unknown family resolves to the generic
// preset with code NoDataGenericFallback when fallback is allowed, or to
// NoDataMissingTemplate with an empty descriptor when it is not.
TemplateResolution resolve_template(
        const std::string & model_id,
        chat_template::Family hint = chat_template::Family::Generic,
        bool auto_detect = true,
        bool allow_generic_fallback = true);

// ---------------------------------------------------------------------------
// Adapter construction spec
// ---------------------------------------------------------------------------

struct AdapterSpec {
    ModelSpec model;

    // Tokenizer: a compiled vocabulary wins; otherwise vocab_entries are
    // compiled with vocab_limits. Neither => NODATA:missing-vocab.
    token_codec::Vocabulary vocabulary;
    std::vector<token_codec::VocabEntry> vocab_entries;
    token_codec::VocabLimits vocab_limits{};
    token_codec::TokenizerConfig tokenizer{};

    // Template binding, in precedence order:
    //   1. use_template_descriptor (sealed or sealable descriptor)
    //   2. explicit_template (template_source + policy fields below)
    //   3. family preset resolved from family / model_id
    bool use_template_descriptor = false;
    chat_template::TemplateDescriptor template_descriptor;

    bool explicit_template = false;
    std::string template_source;
    std::vector<std::string> special_tokens;
    std::vector<std::string> stop_sequences;
    std::vector<chat_template::Role> supported_roles;
    bool template_supports_tools = false;
    bool template_supports_reasoning = false;

    chat_template::Family family = chat_template::Family::Generic;
    bool auto_detect_family = true;
    bool allow_generic_fallback = true;

    // Optional dynamic-architecture probe input.
    bool has_arch = false;
    dynarch::ArchDescriptor arch;
    bool require_arch = false;

    // Capability requirements checked at build time.
    bool require_tools = false;
    bool require_reasoning = false;
    bool require_context = false;

    // Validate tool-call arguments / tool parameter JSON with grammar_guard.
    bool validate_tool_json = false;

    // Context budget in tokens (prompt + reserved output). 0 derives it from
    // the model / architecture metadata; if none is known it stays 0 =
    // unknown and budget checks are skipped unless require_context is set.
    uint32_t context_budget_tokens = 0;
    uint32_t output_reserve_tokens = 0;

    chat_template::RenderOptions render{};
};

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

struct AdapterReceipt {
    std::string canonical_json;
    std::string sha256; // lowercase hex, 64 chars
};

struct AdapterRenderResult {
    AdapterCode code = AdapterCode::RedMalformedSpec;
    std::string reason = "RED:malformed-spec";
    std::string detail;

    std::string text;          // empty unless the render succeeded
    std::string receipt;       // chat-template render receipt
    std::string template_digest;
    chat_template::Family family = chat_template::Family::Generic;
    bool fallback = false;

    size_t bytes = 0;
    size_t estimated_tokens = 0; // lexical estimate from chat_template
    uint32_t token_count = 0;    // real tokenizer count when tokenized
    bool tokenized = false;

    std::vector<chat_template::Role> roles;
    chat_template::EscapeReport escape;

    bool ok() const noexcept { return code == AdapterCode::Ok; }
};

struct TokenizeResult {
    AdapterCode code = AdapterCode::RedEncodeFailed;
    std::string reason = "RED:encode-failed";
    std::string detail;
    std::vector<uint32_t> tokens;

    bool ok() const noexcept { return code == AdapterCode::Ok; }
};

struct DetokenizeResult {
    AdapterCode code = AdapterCode::RedDecodeFailed;
    std::string reason = "RED:decode-failed";
    std::string detail;
    std::string text;

    bool ok() const noexcept { return code == AdapterCode::Ok; }
};

struct StopHit {
    bool found = false;
    size_t index = 0;    // index into the adapter stop list
    size_t position = 0; // byte offset in the text
};

struct BudgetCheck {
    AdapterCode code = AdapterCode::Ok;
    std::string reason = "OK";
    std::string detail;

    uint32_t prompt_tokens = 0;
    uint32_t output_tokens = 0;
    uint32_t context_budget = 0;
    uint32_t prompt_budget = 0;
    bool exact = true; // false when prompt_tokens is a lower bound

    bool ok() const noexcept { return code == AdapterCode::Ok; }
};

struct BaselineResult {
    AdapterCode code = AdapterCode::NoDataMissingTemplate;
    std::string reason = "NODATA:missing-template";
    std::string detail;

    bool available = false;
    bool same_as_adapter = false; // baseline template == adapter template
    chat_template::Family family = chat_template::Family::Generic;
    std::string text;
    std::string receipt;
    std::string template_digest;
    size_t bytes = 0;

    // Comparison against a fresh adapter render of the same conversation.
    bool comparable = false;
    bool same_text = false;
    size_t adapter_bytes = 0;
    int64_t byte_delta = 0; // adapter_bytes - baseline bytes

    bool ok() const noexcept { return code == AdapterCode::Ok; }
};

struct AdapterBuildResult;

// ---------------------------------------------------------------------------
// ModelAdapter
// ---------------------------------------------------------------------------

class ModelAdapter {
public:
    ModelAdapter() = default;

    bool valid() const noexcept { return built_; }

    const ModelSpec & model() const noexcept { return model_; }
    chat_template::Family family() const noexcept { return templ_.family; }
    bool fallback() const noexcept { return fallback_; }
    bool arch_known() const noexcept { return arch_known_; }
    bool arch_generic_fallback() const noexcept { return arch_generic_fallback_; }
    const dynarch::ArchCapabilities & arch() const noexcept { return arch_; }

    uint32_t context_budget_tokens() const noexcept { return context_budget_; }
    uint32_t output_reserve_tokens() const noexcept { return output_reserve_; }
    // context_budget - output_reserve; 0 means unknown / unenforced.
    uint32_t prompt_budget_tokens() const noexcept;

    const token_codec::Vocabulary & vocabulary() const noexcept { return vocab_; }
    const chat_template::TemplateDescriptor & template_descriptor() const noexcept {
        return templ_;
    }
    const chat_template::TemplateAst & template_ast() const noexcept { return ast_; }
    const std::vector<std::string> & stop_sequences() const noexcept {
        return templ_.stop_sequences;
    }

    const AdapterReceipt & receipt() const noexcept { return receipt_; }
    const std::string & descriptor_json() const noexcept {
        return receipt_.canonical_json;
    }
    const std::string & descriptor_sha256() const noexcept { return receipt_.sha256; }

    // Render a conversation and enforce the real tokenizer context budget.
    // On any non-Ok code `text` is empty (never partially rendered).
    AdapterCode render(const std::vector<chat_template::Message> & messages,
                       const std::vector<chat_template::ToolDef> & tools,
                       AdapterRenderResult & out) const;

    AdapterCode render_text(const std::vector<chat_template::Message> & messages,
                            const std::vector<chat_template::ToolDef> & tools,
                            std::string & text,
                            std::string * reason = nullptr) const;

    // Render then encode. `tokens` is empty on failure.
    AdapterCode encode_conversation(
            const std::vector<chat_template::Message> & messages,
            const std::vector<chat_template::ToolDef> & tools,
            std::vector<uint32_t> & tokens, AdapterRenderResult & out) const;

    TokenizeResult encode_text(const std::string & text) const;
    DetokenizeResult decode_tokens(const std::vector<uint32_t> & tokens) const;
    // Decodes generated tokens into an assistant message (roles are not
    // encoded in the token stream, so the role is fixed to Assistant).
    DetokenizeResult decode_message(const std::vector<uint32_t> & tokens,
                                    chat_template::Message & out) const;

    StopHit detect_stop(const std::string & text) const;

    BudgetCheck check_budget(const std::string & text) const;
    BudgetCheck check_token_budget(uint32_t prompt_tokens,
                                   uint32_t output_tokens) const;

    // Matched control: renders the same conversation through the canonical
    // family preset (generic preset for a fallback adapter) and compares it
    // with a fresh adapter render.
    AdapterCode render_baseline(
            const std::vector<chat_template::Message> & messages,
            const std::vector<chat_template::ToolDef> & tools,
            BaselineResult & out) const;

    // Recompute the canonical descriptor and compare every receipt field.
    bool verify_receipt(const AdapterReceipt & expected,
                        std::string * reason = nullptr,
                        std::string * detail = nullptr) const;

private:
    friend AdapterBuildResult build_adapter(const AdapterSpec & spec);

    AdapterReceipt compute_receipt() const;

    bool built_ = false;
    ModelSpec model_;
    token_codec::Vocabulary vocab_;
    token_codec::TokenizerConfig tokenizer_;
    chat_template::TemplateDescriptor templ_;
    chat_template::TemplateAst ast_;
    bool fallback_ = false;
    bool arch_known_ = false;
    bool arch_generic_fallback_ = false;
    dynarch::ArchCapabilities arch_;
    uint32_t context_budget_ = 0;
    uint32_t output_reserve_ = 0;
    bool validate_tool_json_ = false;
    chat_template::RenderOptions render_options_;
    AdapterReceipt receipt_;
};

struct AdapterBuildResult {
    AdapterCode code = AdapterCode::RedMalformedSpec;
    std::string reason = "RED:malformed-spec";
    std::string detail;
    bool fallback = false;
    ModelAdapter adapter;

    bool ok() const noexcept { return code == AdapterCode::Ok; }
    // A generic fallback adapter is usable but its code is NODATA.
    bool usable() const noexcept { return adapter.valid(); }
};

AdapterBuildResult build_adapter(const AdapterSpec & spec);

} // namespace model_adapter
} // namespace cyber_llama
