// Clean-room deterministic model-interface adapter prototype (R231).
// Composes token_codec / chat_template / model_catalog / dynamic_arch /
// gguf_probe / grammar_guard. Classical CPU only; no external libraries.

#include "cyber_llama/model_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace model_adapter {

// ---------------------------------------------------------------------------
// Status helpers
// ---------------------------------------------------------------------------

AdapterKind adapter_code_kind(AdapterCode code) noexcept {
    switch (code) {
        case AdapterCode::Ok:
            return AdapterKind::Ok;
        case AdapterCode::NoDataMissingModel:
        case AdapterCode::NoDataMissingVocab:
        case AdapterCode::NoDataMissingTemplate:
        case AdapterCode::NoDataMissingCapability:
        case AdapterCode::NoDataGenericFallback:
        case AdapterCode::NoDataUnsupportedRole:
        case AdapterCode::NoDataUnsupportedTool:
        case AdapterCode::NoDataUnsupportedReasoning:
        case AdapterCode::NoDataContextUnknown:
        case AdapterCode::NoDataEmptyConversation:
            return AdapterKind::NoData;
        default:
            return AdapterKind::Red;
    }
}

const char * adapter_code_name(AdapterCode code) noexcept {
    switch (code) {
        case AdapterCode::Ok:                       return "OK";
        case AdapterCode::NoDataMissingModel:       return "MISSING_MODEL";
        case AdapterCode::NoDataMissingVocab:       return "MISSING_VOCAB";
        case AdapterCode::NoDataMissingTemplate:    return "MISSING_TEMPLATE";
        case AdapterCode::NoDataMissingCapability:  return "MISSING_CAPABILITY";
        case AdapterCode::NoDataGenericFallback:    return "GENERIC_FALLBACK";
        case AdapterCode::NoDataUnsupportedRole:    return "UNSUPPORTED_ROLE";
        case AdapterCode::NoDataUnsupportedTool:    return "UNSUPPORTED_TOOL";
        case AdapterCode::NoDataUnsupportedReasoning: return "UNSUPPORTED_REASONING";
        case AdapterCode::NoDataContextUnknown:     return "CONTEXT_UNKNOWN";
        case AdapterCode::NoDataEmptyConversation:  return "EMPTY_CONVERSATION";
        case AdapterCode::RedMalformedSpec:         return "MALFORMED_SPEC";
        case AdapterCode::RedMalformedTemplate:     return "MALFORMED_TEMPLATE";
        case AdapterCode::RedMalformedVocab:        return "MALFORMED_VOCAB";
        case AdapterCode::RedMalformedMessage:      return "MALFORMED_MESSAGE";
        case AdapterCode::RedDuplicate:             return "DUPLICATE";
        case AdapterCode::RedOverBudget:            return "OVER_BUDGET";
        case AdapterCode::RedInjectionSuspected:    return "INJECTION_SUSPECTED";
        case AdapterCode::RedTamper:                return "TAMPER";
        case AdapterCode::RedEncodeFailed:          return "ENCODE_FAILED";
        case AdapterCode::RedDecodeFailed:          return "DECODE_FAILED";
        case AdapterCode::RedArchitectureMismatch:  return "ARCHITECTURE_MISMATCH";
    }
    return "MALFORMED_SPEC";
}

const char * adapter_code_reason(AdapterCode code) noexcept {
    switch (code) {
        case AdapterCode::Ok:                       return "OK";
        case AdapterCode::NoDataMissingModel:       return "NODATA:missing-model";
        case AdapterCode::NoDataMissingVocab:       return "NODATA:missing-vocab";
        case AdapterCode::NoDataMissingTemplate:    return "NODATA:missing-template";
        case AdapterCode::NoDataMissingCapability:  return "NODATA:missing-capability";
        case AdapterCode::NoDataGenericFallback:    return "NODATA:generic-fallback";
        case AdapterCode::NoDataUnsupportedRole:    return "NODATA:unsupported-role";
        case AdapterCode::NoDataUnsupportedTool:    return "NODATA:unsupported-tool";
        case AdapterCode::NoDataUnsupportedReasoning: return "NODATA:unsupported-reasoning";
        case AdapterCode::NoDataContextUnknown:     return "NODATA:context-unknown";
        case AdapterCode::NoDataEmptyConversation:  return "NODATA:empty-conversation";
        case AdapterCode::RedMalformedSpec:         return "RED:malformed-spec";
        case AdapterCode::RedMalformedTemplate:     return "RED:malformed-template";
        case AdapterCode::RedMalformedVocab:        return "RED:malformed-vocab";
        case AdapterCode::RedMalformedMessage:      return "RED:malformed-message";
        case AdapterCode::RedDuplicate:             return "RED:duplicate";
        case AdapterCode::RedOverBudget:            return "RED:over-budget";
        case AdapterCode::RedInjectionSuspected:    return "RED:injection-suspected";
        case AdapterCode::RedTamper:                return "RED:tamper";
        case AdapterCode::RedEncodeFailed:          return "RED:encode-failed";
        case AdapterCode::RedDecodeFailed:          return "RED:decode-failed";
        case AdapterCode::RedArchitectureMismatch:  return "RED:architecture-mismatch";
    }
    return "RED:malformed-spec";
}

AdapterCode adapter_code_from_template(chat_template::Code code) noexcept {
    switch (code) {
        case chat_template::Code::Ok:                    return AdapterCode::Ok;
        case chat_template::Code::NoDataMissingVariable:  return AdapterCode::NoDataMissingCapability;
        case chat_template::Code::NoDataMissingRole:      return AdapterCode::NoDataUnsupportedRole;
        case chat_template::Code::NoDataUnsupportedRole:  return AdapterCode::NoDataUnsupportedRole;
        case chat_template::Code::NoDataUnsupportedTool:  return AdapterCode::NoDataUnsupportedTool;
        case chat_template::Code::NoDataNoTemplate:       return AdapterCode::NoDataMissingTemplate;
        case chat_template::Code::NoDataGenericFallback:  return AdapterCode::NoDataGenericFallback;
        case chat_template::Code::NoDataEmptyMessage:     return AdapterCode::NoDataEmptyConversation;
        case chat_template::Code::RedMalformedTemplate:   return AdapterCode::RedMalformedTemplate;
        case chat_template::Code::RedMalformedMessage:    return AdapterCode::RedMalformedMessage;
        case chat_template::Code::RedBudgetExceeded:      return AdapterCode::RedOverBudget;
        case chat_template::Code::RedInjectionSuspected:  return AdapterCode::RedInjectionSuspected;
        case chat_template::Code::RedTamper:              return AdapterCode::RedTamper;
        case chat_template::Code::RedInvalidUtf8:         return AdapterCode::RedMalformedMessage;
        case chat_template::Code::RedControlChar:         return AdapterCode::RedMalformedMessage;
        case chat_template::Code::RedTooLarge:            return AdapterCode::RedOverBudget;
    }
    return AdapterCode::RedMalformedTemplate;
}

AdapterCode adapter_code_from_token(token_codec::TokenStatus status) noexcept {
    switch (status) {
        case token_codec::TokenStatus::Ok:                  return AdapterCode::Ok;
        case token_codec::TokenStatus::InvalidArgument:     return AdapterCode::RedMalformedSpec;
        case token_codec::TokenStatus::EmptyVocab:          return AdapterCode::NoDataMissingVocab;
        case token_codec::TokenStatus::DuplicateId:         return AdapterCode::RedDuplicate;
        case token_codec::TokenStatus::MalformedToken:      return AdapterCode::RedMalformedVocab;
        case token_codec::TokenStatus::UnknownUtf8:         return AdapterCode::RedMalformedMessage;
        case token_codec::TokenStatus::Truncated:           return AdapterCode::RedMalformedMessage;
        case token_codec::TokenStatus::Oversize:            return AdapterCode::RedOverBudget;
        case token_codec::TokenStatus::BudgetExceeded:      return AdapterCode::RedOverBudget;
        case token_codec::TokenStatus::InvalidTokenId:      return AdapterCode::RedDecodeFailed;
        case token_codec::TokenStatus::UnknownToken:        return AdapterCode::RedDecodeFailed;
        case token_codec::TokenStatus::MissingByteFallback: return AdapterCode::RedEncodeFailed;
        case token_codec::TokenStatus::MalformedMerge:      return AdapterCode::RedMalformedVocab;
        case token_codec::TokenStatus::Tamper:              return AdapterCode::RedTamper;
    }
    return AdapterCode::RedMalformedSpec;
}

namespace {

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

std::string json_quote(const std::string & value) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    for (char ch : value) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(hex[c >> 4]);
                    out.push_back(hex[c & 0x0F]);
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

bool has_duplicates(const std::vector<std::string> & values) {
    std::vector<std::string> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    return std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
}

uint32_t clamp_u32(uint64_t value) noexcept {
    return static_cast<uint32_t>(
            std::min<uint64_t>(value, std::numeric_limits<uint32_t>::max()));
}

AdapterCode map_encode_status(token_codec::TokenStatus status) noexcept {
    switch (status) {
        case token_codec::TokenStatus::Ok:                  return AdapterCode::Ok;
        case token_codec::TokenStatus::InvalidArgument:     return AdapterCode::RedMalformedSpec;
        case token_codec::TokenStatus::EmptyVocab:          return AdapterCode::NoDataMissingVocab;
        case token_codec::TokenStatus::DuplicateId:         return AdapterCode::RedDuplicate;
        case token_codec::TokenStatus::MalformedToken:      return AdapterCode::RedMalformedVocab;
        case token_codec::TokenStatus::MalformedMerge:      return AdapterCode::RedMalformedVocab;
        case token_codec::TokenStatus::UnknownUtf8:         return AdapterCode::RedMalformedMessage;
        case token_codec::TokenStatus::Truncated:           return AdapterCode::RedMalformedMessage;
        case token_codec::TokenStatus::Oversize:            return AdapterCode::RedOverBudget;
        case token_codec::TokenStatus::BudgetExceeded:      return AdapterCode::RedOverBudget;
        case token_codec::TokenStatus::InvalidTokenId:      return AdapterCode::RedEncodeFailed;
        case token_codec::TokenStatus::UnknownToken:        return AdapterCode::RedEncodeFailed;
        case token_codec::TokenStatus::MissingByteFallback: return AdapterCode::RedEncodeFailed;
        case token_codec::TokenStatus::Tamper:              return AdapterCode::RedTamper;
    }
    return AdapterCode::RedEncodeFailed;
}

AdapterCode map_decode_status(token_codec::TokenStatus status) noexcept {
    switch (status) {
        case token_codec::TokenStatus::Ok:                  return AdapterCode::Ok;
        case token_codec::TokenStatus::InvalidArgument:     return AdapterCode::RedMalformedSpec;
        case token_codec::TokenStatus::EmptyVocab:          return AdapterCode::NoDataMissingVocab;
        case token_codec::TokenStatus::DuplicateId:         return AdapterCode::RedDuplicate;
        case token_codec::TokenStatus::MalformedToken:      return AdapterCode::RedDecodeFailed;
        case token_codec::TokenStatus::MalformedMerge:      return AdapterCode::RedMalformedVocab;
        case token_codec::TokenStatus::UnknownUtf8:         return AdapterCode::RedMalformedMessage;
        case token_codec::TokenStatus::Truncated:           return AdapterCode::RedMalformedMessage;
        case token_codec::TokenStatus::Oversize:            return AdapterCode::RedOverBudget;
        case token_codec::TokenStatus::BudgetExceeded:      return AdapterCode::RedOverBudget;
        case token_codec::TokenStatus::InvalidTokenId:      return AdapterCode::RedDecodeFailed;
        case token_codec::TokenStatus::UnknownToken:        return AdapterCode::RedDecodeFailed;
        case token_codec::TokenStatus::MissingByteFallback: return AdapterCode::NoDataMissingVocab;
        case token_codec::TokenStatus::Tamper:              return AdapterCode::RedTamper;
    }
    return AdapterCode::RedDecodeFailed;
}

// Strict JSON validation for tool payloads. Empty strings are treated as
// "not supplied" by the caller, so this always sees a non-empty document.
bool validate_json_any(const std::string & json, std::string & detail) {
    grammar_guard::Limits limits;
    limits.max_depth = 64;
    limits.max_input_bytes = 1u << 20;
    limits.max_string_bytes = 1u << 20;
    limits.max_key_bytes = 4096;
    limits.max_number_bytes = 128;
    limits.max_array_items = 65536;
    limits.max_object_fields = 65536;

    grammar_guard::GrammarGuard guard(grammar_guard::Schema::any(), limits);
    grammar_guard::Result fed = guard.feed(json);
    if (fed.status != grammar_guard::Status::Ok) {
        detail = grammar_guard::status_reason(fed.status);
        return false;
    }
    grammar_guard::Result finished = guard.finish();
    if (finished.status != grammar_guard::Status::Ok) {
        detail = grammar_guard::status_reason(finished.status);
        return false;
    }
    detail = "OK";
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// ModelSpec conversions
// ---------------------------------------------------------------------------

ModelSpec model_spec_from_catalog(const catalog::ModelDescriptor & desc) {
    ModelSpec spec;
    spec.model_id = desc.model_id;
    spec.architecture = desc.arch;
    spec.name = desc.model_name;
    spec.quantization = desc.quantization;
    spec.context_length = desc.n_ctx;
    spec.n_vocab = desc.n_vocab;
    spec.n_layer = desc.n_layer;
    spec.n_embd = desc.n_embd;
    spec.n_head = desc.n_head;
    spec.n_head_kv = desc.n_head_kv;
    return spec;
}

ModelSpec model_spec_from_metadata(const catalog::RawMetadata & meta) {
    ModelSpec spec;
    spec.architecture = meta.architecture;
    spec.model_id = meta.architecture; // identity hint; caller may override
    if (meta.name) {
        spec.name = *meta.name;
    }
    if (meta.quantization) {
        spec.quantization = *meta.quantization;
    } else if (meta.file_type) {
        const char * quant = catalog::quantization_name_from_file_type(*meta.file_type);
        if (quant != nullptr) {
            spec.quantization = quant;
        }
    }
    if (meta.n_layer) {
        spec.n_layer = *meta.n_layer;
    }
    if (meta.n_embd) {
        spec.n_embd = *meta.n_embd;
    }
    if (meta.n_head) {
        spec.n_head = *meta.n_head;
    }
    if (meta.n_head_kv) {
        spec.n_head_kv = *meta.n_head_kv;
    } else if (!meta.n_head_kv_per_layer.empty()) {
        spec.n_head_kv = *std::max_element(meta.n_head_kv_per_layer.begin(),
                                          meta.n_head_kv_per_layer.end());
    }
    if (meta.n_ctx) {
        spec.context_length = *meta.n_ctx;
    }
    if (meta.n_vocab) {
        spec.n_vocab = *meta.n_vocab;
    }
    return spec;
}

ModelSpec model_spec_from_arch(const dynarch::ArchCapabilities & caps) {
    ModelSpec spec;
    spec.model_id = caps.arch_name;
    spec.architecture = caps.type_name;
    spec.quantization = caps.quantization;
    spec.context_length = caps.context_length;
    spec.n_layer = caps.n_layers;
    spec.n_embd = caps.d_model;
    spec.n_head = caps.n_heads;
    spec.n_head_kv = caps.n_kv_heads;
    spec.tool_calling = caps.tool_calling;
    spec.multimodal = caps.multimodal;
    return spec;
}

ModelSpec model_spec_from_gguf(const gguf_probe::CapabilityDescriptor & desc) {
    ModelSpec spec;
    if (desc.architecture) {
        spec.architecture = *desc.architecture;
    }
    if (desc.name) {
        spec.name = *desc.name;
        spec.model_id = *desc.name;
    }
    if (spec.model_id.empty() && !spec.architecture.empty()) {
        spec.model_id = spec.architecture;
    }
    if (desc.context_length) {
        spec.context_length = clamp_u32(*desc.context_length);
    }
    if (desc.vocab_size) {
        spec.n_vocab = clamp_u32(*desc.vocab_size);
    }
    if (desc.block_count) {
        spec.n_layer = clamp_u32(*desc.block_count);
    }
    if (desc.embedding_length) {
        spec.n_embd = clamp_u32(*desc.embedding_length);
    }
    if (desc.head_count) {
        spec.n_head = clamp_u32(*desc.head_count);
    }
    if (desc.head_count_kv) {
        spec.n_head_kv = clamp_u32(*desc.head_count_kv);
    } else if (desc.head_count_kv_per_layer &&
               !desc.head_count_kv_per_layer->empty()) {
        spec.n_head_kv = clamp_u32(*std::max_element(
                desc.head_count_kv_per_layer->begin(),
                desc.head_count_kv_per_layer->end()));
    }
    if (desc.quantization) {
        spec.quantization = *desc.quantization;
    }
    spec.absent_fields = gguf_probe::missing_capability_fields(desc);
    return spec;
}

// ---------------------------------------------------------------------------
// Template resolution
// ---------------------------------------------------------------------------

TemplateResolution resolve_template(const std::string & model_id,
                                    chat_template::Family hint,
                                    bool auto_detect,
                                    bool allow_generic_fallback) {
    TemplateResolution out;
    chat_template::Family family = hint;
    if (family == chat_template::Family::Generic && auto_detect) {
        family = chat_template::detect_family(model_id);
    }
    out.family = family;

    if (family == chat_template::Family::Generic) {
        out.fallback = true;
        out.descriptor = chat_template::preset_template(chat_template::Family::Generic);
        if (allow_generic_fallback) {
            out.code = AdapterCode::NoDataGenericFallback;
            out.reason = adapter_code_reason(out.code);
            out.detail = "generic-fallback";
        } else {
            out.code = AdapterCode::NoDataMissingTemplate;
            out.reason = adapter_code_reason(out.code);
            out.detail = "unknown-model-family";
            out.descriptor = chat_template::TemplateDescriptor{};
            out.fallback = false;
        }
        return out;
    }

    out.descriptor = chat_template::preset_template(family);
    out.code = AdapterCode::Ok;
    out.reason = "OK";
    out.fallback = false;
    return out;
}

// ---------------------------------------------------------------------------
// ModelAdapter -- budget accessors
// ---------------------------------------------------------------------------

uint32_t ModelAdapter::prompt_budget_tokens() const noexcept {
    if (context_budget_ == 0) {
        return 0;
    }
    return output_reserve_ < context_budget_ ? context_budget_ - output_reserve_ : 0;
}

// ---------------------------------------------------------------------------
// Canonical adapter descriptor / receipt
// ---------------------------------------------------------------------------

AdapterReceipt ModelAdapter::compute_receipt() const {
    std::vector<std::pair<std::string, std::string>> fields;
    fields.emplace_back("arch_family",
                        json_quote(arch_known_
                                ? (arch_.resolved_family.empty()
                                        ? std::string("unknown")
                                        : arch_.resolved_family)
                                : std::string("NODATA:missing")));
    fields.emplace_back("arch_generic_fallback", arch_generic_fallback_ ? "true" : "false");
    fields.emplace_back("arch_known", arch_known_ ? "true" : "false");
    fields.emplace_back("architecture", json_quote(model_.architecture.empty()
                                                          ? std::string("NODATA:missing")
                                                          : model_.architecture));
    fields.emplace_back("context_budget_tokens", std::to_string(context_budget_));
    fields.emplace_back("family", json_quote(chat_template::family_name(templ_.family)));
    fields.emplace_back("fallback", fallback_ ? "true" : "false");
    fields.emplace_back("model_id", json_quote(model_.model_id));
    fields.emplace_back("n_vocab", std::to_string(model_.n_vocab));
    fields.emplace_back("output_reserve_tokens", std::to_string(output_reserve_));
    fields.emplace_back("quantization", json_quote(model_.quantization.empty()
                                                          ? std::string("NODATA:missing")
                                                          : model_.quantization));
    fields.emplace_back("reasoning", templ_.supports_reasoning ? "true" : "false");
    fields.emplace_back("template_digest", json_quote(templ_.digest));
    fields.emplace_back("tokenizer_mode",
                        json_quote(token_codec::codec_mode_name(tokenizer_.mode)));
    fields.emplace_back("tools", templ_.supports_tools ? "true" : "false");
    fields.emplace_back("vocab_entries", std::to_string(vocab_.size()));
    fields.emplace_back("vocab_sha256", json_quote(vocab_.sha256()));

    std::sort(fields.begin(), fields.end(),
              [](const std::pair<std::string, std::string> & a,
                 const std::pair<std::string, std::string> & b) {
                  return a.first < b.first;
              });

    std::string json = "{";
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) {
            json += ",";
        }
        json += json_quote(fields[i].first);
        json += ":";
        json += fields[i].second;
    }
    json += "}";

    AdapterReceipt receipt;
    receipt.canonical_json = json;
    receipt.sha256 = catalog::sha256_hex(json);
    return receipt;
}

bool ModelAdapter::verify_receipt(const AdapterReceipt & expected,
                                  std::string * reason,
                                  std::string * detail) const {
    if (!built_) {
        if (reason) *reason = "RED:malformed-spec";
        if (detail) *detail = "adapter-not-built";
        return false;
    }
    const AdapterReceipt actual = compute_receipt();
    if (expected.canonical_json != actual.canonical_json) {
        if (reason) *reason = "RED:tamper";
        if (detail) *detail = "canonical-json";
        return false;
    }
    if (expected.sha256 != actual.sha256) {
        if (reason) *reason = "RED:tamper";
        if (detail) *detail = "sha256";
        return false;
    }
    if (reason) *reason = "OK";
    if (detail) *detail = "OK";
    return true;
}

// ---------------------------------------------------------------------------
// ModelAdapter -- render
// ---------------------------------------------------------------------------

AdapterCode ModelAdapter::render(
        const std::vector<chat_template::Message> & messages,
        const std::vector<chat_template::ToolDef> & tools,
        AdapterRenderResult & out) const {
    out = AdapterRenderResult{};
    out.family = templ_.family;
    out.fallback = fallback_;
    out.template_digest = templ_.digest;

    if (!built_) {
        out.code = AdapterCode::RedMalformedSpec;
        out.reason = adapter_code_reason(out.code);
        out.detail = "adapter-not-built";
        return out.code;
    }

    if (validate_tool_json_) {
        for (size_t i = 0; i < tools.size(); ++i) {
            if (tools[i].parameters.empty()) {
                continue;
            }
            std::string detail;
            if (!validate_json_any(tools[i].parameters, detail)) {
                out.code = AdapterCode::RedMalformedMessage;
                out.reason = adapter_code_reason(out.code);
                out.detail = "tool-parameters-json:" + std::to_string(i) + ":" + detail;
                return out.code;
            }
        }
        for (size_t i = 0; i < messages.size(); ++i) {
            for (size_t j = 0; j < messages[i].tool_calls.size(); ++j) {
                const std::string & args = messages[i].tool_calls[j].arguments;
                if (args.empty()) {
                    continue;
                }
                std::string detail;
                if (!validate_json_any(args, detail)) {
                    out.code = AdapterCode::RedMalformedMessage;
                    out.reason = adapter_code_reason(out.code);
                    out.detail = "tool-arguments-json:" + std::to_string(i) + ":" +
                                 std::to_string(j) + ":" + detail;
                    return out.code;
                }
            }
        }
    }

    chat_template::RenderResult rendered;
    const chat_template::Code rendered_code =
            chat_template::render(templ_, ast_, messages, tools, render_options_,
                                  rendered);
    if (rendered_code != chat_template::Code::Ok) {
        out.code = adapter_code_from_template(rendered_code);
        if (out.code == AdapterCode::NoDataUnsupportedRole &&
            rendered.detail.rfind("reasoning:", 0) == 0) {
            out.code = AdapterCode::NoDataUnsupportedReasoning;
        }
        out.reason = adapter_code_reason(out.code);
        out.detail = rendered.detail;
        return out.code;
    }

    out.text = rendered.text;
    out.receipt = rendered.receipt;
    out.template_digest = rendered.template_digest;
    out.family = rendered.family;
    out.fallback = rendered.fallback || fallback_;
    out.bytes = rendered.bytes;
    out.estimated_tokens = rendered.estimated_tokens;
    out.roles = rendered.roles;
    out.escape = rendered.escape;

    const uint32_t prompt_budget = prompt_budget_tokens();
    token_codec::TokenizerConfig config = tokenizer_;
    if (prompt_budget > 0) {
        const uint64_t cap = static_cast<uint64_t>(prompt_budget) + 1u;
        if (cap < config.max_tokens) {
            config.max_tokens = static_cast<uint32_t>(cap);
        }
    }
    token_codec::EncodeResult encoded = token_codec::encode(vocab_, out.text, config);
    if (!encoded.ok()) {
        out.code = map_encode_status(encoded.status);
        out.reason = adapter_code_reason(out.code);
        out.detail = encoded.detail.empty() ? encoded.reason : encoded.detail;
        out.text.clear();
        return out.code;
    }
    out.token_count = static_cast<uint32_t>(encoded.tokens.size());
    out.tokenized = true;
    if (prompt_budget > 0 && encoded.tokens.size() > prompt_budget) {
        out.code = AdapterCode::RedOverBudget;
        out.reason = adapter_code_reason(out.code);
        out.detail = "context-prompt-budget";
        out.text.clear();
        return out.code;
    }

    out.code = AdapterCode::Ok;
    out.reason = "OK";
    return out.code;
}

AdapterCode ModelAdapter::render_text(
        const std::vector<chat_template::Message> & messages,
        const std::vector<chat_template::ToolDef> & tools,
        std::string & text,
        std::string * reason) const {
    AdapterRenderResult result;
    const AdapterCode code = render(messages, tools, result);
    text = result.text;
    if (reason != nullptr) {
        *reason = result.reason;
        if (!result.detail.empty()) {
            *reason += ":";
            *reason += result.detail;
        }
    }
    return code;
}

AdapterCode ModelAdapter::encode_conversation(
        const std::vector<chat_template::Message> & messages,
        const std::vector<chat_template::ToolDef> & tools,
        std::vector<uint32_t> & tokens,
        AdapterRenderResult & out) const {
    tokens.clear();
    const AdapterCode code = render(messages, tools, out);
    if (code != AdapterCode::Ok) {
        return code;
    }
    TokenizeResult encoded = encode_text(out.text);
    if (!encoded.ok()) {
        out.code = encoded.code;
        out.reason = encoded.reason;
        out.detail = encoded.detail;
        return encoded.code;
    }
    tokens = std::move(encoded.tokens);
    return AdapterCode::Ok;
}

// ---------------------------------------------------------------------------
// ModelAdapter -- tokenize / detokenize
// ---------------------------------------------------------------------------

TokenizeResult ModelAdapter::encode_text(const std::string & text) const {
    TokenizeResult out;
    if (!built_) {
        out.code = AdapterCode::RedMalformedSpec;
        out.reason = adapter_code_reason(out.code);
        out.detail = "adapter-not-built";
        return out;
    }

    const uint32_t prompt_budget = prompt_budget_tokens();
    token_codec::TokenizerConfig config = tokenizer_;
    if (prompt_budget > 0) {
        const uint64_t cap = static_cast<uint64_t>(prompt_budget) + 1u;
        if (cap < config.max_tokens) {
            config.max_tokens = static_cast<uint32_t>(cap);
        }
    }

    token_codec::EncodeResult encoded = token_codec::encode(vocab_, text, config);
    if (!encoded.ok()) {
        out.code = map_encode_status(encoded.status);
        out.reason = adapter_code_reason(out.code);
        out.detail = encoded.detail.empty() ? encoded.reason : encoded.detail;
        return out;
    }
    if (prompt_budget > 0 && encoded.tokens.size() > prompt_budget) {
        out.code = AdapterCode::RedOverBudget;
        out.reason = adapter_code_reason(out.code);
        out.detail = "context-prompt-budget";
        return out;
    }

    out.tokens = std::move(encoded.tokens);
    out.code = AdapterCode::Ok;
    out.reason = "OK";
    return out;
}

DetokenizeResult ModelAdapter::decode_tokens(
        const std::vector<uint32_t> & tokens) const {
    DetokenizeResult out;
    if (!built_) {
        out.code = AdapterCode::RedMalformedSpec;
        out.reason = adapter_code_reason(out.code);
        out.detail = "adapter-not-built";
        return out;
    }

    token_codec::DecodeResult decoded = token_codec::decode(vocab_, tokens, tokenizer_);
    if (!decoded.ok()) {
        out.code = map_decode_status(decoded.status);
        out.reason = adapter_code_reason(out.code);
        out.detail = decoded.detail.empty() ? decoded.reason : decoded.detail;
        return out;
    }

    out.text = std::move(decoded.text);
    out.code = AdapterCode::Ok;
    out.reason = "OK";
    return out;
}

DetokenizeResult ModelAdapter::decode_message(
        const std::vector<uint32_t> & tokens,
        chat_template::Message & out) const {
    DetokenizeResult decoded = decode_tokens(tokens);
    if (!decoded.ok()) {
        return decoded;
    }
    out = chat_template::Message{};
    out.role = chat_template::Role::Assistant;
    out.content = decoded.text;
    return decoded;
}

// ---------------------------------------------------------------------------
// ModelAdapter -- stop / budget
// ---------------------------------------------------------------------------

StopHit ModelAdapter::detect_stop(const std::string & text) const {
    StopHit hit;
    if (!built_) {
        return hit;
    }
    const chat_template::StopMatch match =
            chat_template::find_stop_sequence(text, templ_.stop_sequences);
    hit.found = match.found;
    hit.index = match.index;
    hit.position = match.position;
    return hit;
}

BudgetCheck ModelAdapter::check_budget(const std::string & text) const {
    BudgetCheck out;
    out.context_budget = context_budget_;
    out.prompt_budget = prompt_budget_tokens();

    if (!built_) {
        out.code = AdapterCode::RedMalformedSpec;
        out.reason = adapter_code_reason(out.code);
        out.detail = "adapter-not-built";
        return out;
    }

    token_codec::EncodeResult encoded = token_codec::encode(vocab_, text, tokenizer_);
    if (!encoded.ok()) {
        out.code = map_encode_status(encoded.status);
        out.reason = adapter_code_reason(out.code);
        out.detail = encoded.detail.empty() ? encoded.reason : encoded.detail;
        if (encoded.status == token_codec::TokenStatus::BudgetExceeded) {
            out.prompt_tokens = out.prompt_budget;
            out.exact = false;
        }
        return out;
    }

    out.prompt_tokens = static_cast<uint32_t>(encoded.tokens.size());
    if (out.prompt_budget > 0 && out.prompt_tokens > out.prompt_budget) {
        out.code = AdapterCode::RedOverBudget;
        out.reason = adapter_code_reason(out.code);
        out.detail = "prompt-budget";
        return out;
    }
    out.code = AdapterCode::Ok;
    out.reason = "OK";
    return out;
}

BudgetCheck ModelAdapter::check_token_budget(uint32_t prompt_tokens,
                                             uint32_t output_tokens) const {
    BudgetCheck out;
    out.prompt_tokens = prompt_tokens;
    out.output_tokens = output_tokens;
    out.context_budget = context_budget_;
    out.prompt_budget = prompt_budget_tokens();

    if (!built_) {
        out.code = AdapterCode::RedMalformedSpec;
        out.reason = adapter_code_reason(out.code);
        out.detail = "adapter-not-built";
        return out;
    }
    if (out.prompt_budget > 0 && prompt_tokens > out.prompt_budget) {
        out.code = AdapterCode::RedOverBudget;
        out.reason = adapter_code_reason(out.code);
        out.detail = "prompt-budget";
        return out;
    }
    if (context_budget_ > 0) {
        const uint64_t total = static_cast<uint64_t>(prompt_tokens) + output_tokens;
        if (total > context_budget_) {
            out.code = AdapterCode::RedOverBudget;
            out.reason = adapter_code_reason(out.code);
            out.detail = "context-budget";
            return out;
        }
    }
    out.code = AdapterCode::Ok;
    out.reason = "OK";
    return out;
}

// ---------------------------------------------------------------------------
// ModelAdapter -- matched baseline control
// ---------------------------------------------------------------------------

AdapterCode ModelAdapter::render_baseline(
        const std::vector<chat_template::Message> & messages,
        const std::vector<chat_template::ToolDef> & tools,
        BaselineResult & out) const {
    out = BaselineResult{};
    if (!built_) {
        out.code = AdapterCode::RedMalformedSpec;
        out.reason = adapter_code_reason(out.code);
        out.detail = "adapter-not-built";
        return out.code;
    }

    const chat_template::Family baseline_family =
            templ_.family == chat_template::Family::Generic
                    ? chat_template::Family::Generic
                    : templ_.family;
    const chat_template::TemplateDescriptor baseline =
            chat_template::preset_template(baseline_family);
    out.family = baseline_family;
    out.template_digest = baseline.digest;
    out.same_as_adapter = baseline.digest == templ_.digest;

    chat_template::TemplateAst baseline_ast;
    std::string parse_detail;
    const chat_template::Code parsed =
            chat_template::parse_template(baseline.source, baseline_ast, &parse_detail);
    if (parsed != chat_template::Code::Ok) {
        out.code = adapter_code_from_template(parsed);
        out.reason = adapter_code_reason(out.code);
        out.detail = parse_detail;
        return out.code;
    }

    chat_template::RenderResult rendered;
    const chat_template::Code rendered_code =
            chat_template::render(baseline, baseline_ast, messages, tools,
                                  render_options_, rendered);
    if (rendered_code != chat_template::Code::Ok) {
        out.code = adapter_code_from_template(rendered_code);
        out.reason = adapter_code_reason(out.code);
        out.detail = rendered.detail;
        return out.code;
    }

    out.available = true;
    out.text = rendered.text;
    out.receipt = rendered.receipt;
    out.bytes = rendered.bytes;

    AdapterRenderResult adapter_render;
    if (render(messages, tools, adapter_render) == AdapterCode::Ok) {
        out.comparable = true;
        out.same_text = adapter_render.text == out.text;
        out.adapter_bytes = adapter_render.bytes;
        out.byte_delta = static_cast<int64_t>(adapter_render.bytes) -
                         static_cast<int64_t>(out.bytes);
    }

    out.code = AdapterCode::Ok;
    out.reason = "OK";
    return out.code;
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

AdapterBuildResult build_adapter(const AdapterSpec & spec) {
    auto fail = [](AdapterCode code, std::string detail) {
        AdapterBuildResult result;
        result.code = code;
        result.reason = adapter_code_reason(code);
        result.detail = std::move(detail);
        return result;
    };

    if (spec.model.model_id.empty()) {
        return fail(AdapterCode::NoDataMissingModel, "model-id-empty");
    }

    // --- tokenizer ---------------------------------------------------------
    token_codec::Vocabulary vocab = spec.vocabulary;
    if (!vocab.valid()) {
        if (spec.vocab_entries.empty()) {
            return fail(AdapterCode::NoDataMissingVocab, "no-vocabulary");
        }
        token_codec::VocabBuildResult built =
                token_codec::build_vocabulary(spec.vocab_entries, spec.vocab_limits);
        if (!built.ok()) {
            AdapterCode code = adapter_code_from_token(built.status);
            if (built.status == token_codec::TokenStatus::EmptyVocab) {
                code = AdapterCode::NoDataMissingVocab;
            }
            return fail(code, built.detail.empty() ? built.reason : built.detail);
        }
        vocab = std::move(built.vocab);
    }
    if (spec.model.n_vocab > 0) {
        const std::vector<token_codec::VocabEntry> & entries = vocab.entries();
        if (!entries.empty() && entries.back().id >= spec.model.n_vocab) {
            return fail(AdapterCode::RedMalformedVocab,
                        "token-id-exceeds-model-n-vocab");
        }
        if (entries.size() > spec.model.n_vocab) {
            return fail(AdapterCode::RedMalformedVocab,
                        "vocab-larger-than-model-n-vocab");
        }
    }
    if (spec.tokenizer.max_input_bytes == 0u || spec.tokenizer.max_tokens == 0u ||
        spec.tokenizer.max_decode_tokens == 0u ||
        spec.tokenizer.max_decode_bytes == 0u || spec.tokenizer.max_merges == 0u) {
        return fail(AdapterCode::RedMalformedSpec, "invalid-tokenizer-config");
    }
    if (spec.tokenizer.mode == token_codec::CodecMode::BpeMergeRank) {
        std::string reason;
        std::string detail;
        const token_codec::TokenStatus merges = token_codec::validate_bpe_merges(
                vocab, spec.tokenizer.merges, spec.tokenizer.max_merges, &reason,
                &detail);
        if (merges != token_codec::TokenStatus::Ok) {
            return fail(adapter_code_from_token(merges),
                        detail.empty() ? reason : detail);
        }
    }

    // --- template ----------------------------------------------------------
    chat_template::TemplateDescriptor templ;
    bool fallback = false;

    if (spec.use_template_descriptor) {
        templ = spec.template_descriptor;
        if (templ.source.empty()) {
            return fail(AdapterCode::NoDataMissingTemplate, "template-source-empty");
        }
        if (has_duplicates(templ.special_tokens)) {
            return fail(AdapterCode::RedDuplicate, "duplicate-special-token");
        }
        if (has_duplicates(templ.stop_sequences)) {
            return fail(AdapterCode::RedDuplicate, "duplicate-stop-sequence");
        }
        if (templ.digest.empty()) {
            const chat_template::Code sealed = chat_template::seal_descriptor(templ);
            if (sealed != chat_template::Code::Ok) {
                return fail(adapter_code_from_template(sealed), "seal-descriptor");
            }
        } else {
            const chat_template::Code verified =
                    chat_template::verify_descriptor(templ);
            if (verified == chat_template::Code::RedTamper) {
                return fail(AdapterCode::RedTamper, "template-descriptor-digest");
            }
            if (verified != chat_template::Code::Ok) {
                return fail(adapter_code_from_template(verified),
                            "verify-descriptor");
            }
        }
        fallback = templ.fallback;
    } else if (spec.explicit_template) {
        templ.name = std::string("explicit-") +
                     chat_template::family_name(spec.family);
        templ.family = spec.family;
        templ.source = spec.template_source;
        templ.special_tokens = spec.special_tokens;
        templ.stop_sequences = spec.stop_sequences;
        templ.supported_roles = spec.supported_roles;
        templ.supports_tools = spec.template_supports_tools;
        templ.supports_reasoning = spec.template_supports_reasoning;
        templ.fallback = false;
        if (has_duplicates(templ.special_tokens)) {
            return fail(AdapterCode::RedDuplicate, "duplicate-special-token");
        }
        if (has_duplicates(templ.stop_sequences)) {
            return fail(AdapterCode::RedDuplicate, "duplicate-stop-sequence");
        }
        const chat_template::Code sealed = chat_template::seal_descriptor(templ);
        if (sealed != chat_template::Code::Ok) {
            return fail(adapter_code_from_template(sealed), "seal-descriptor");
        }
    } else {
        const TemplateResolution resolved = resolve_template(
                spec.model.model_id, spec.family, spec.auto_detect_family,
                spec.allow_generic_fallback);
        if (resolved.code == AdapterCode::NoDataMissingTemplate) {
            return fail(AdapterCode::NoDataMissingTemplate, resolved.detail);
        }
        templ = resolved.descriptor;
        fallback = resolved.fallback;
        if (has_duplicates(templ.special_tokens)) {
            return fail(AdapterCode::RedDuplicate, "duplicate-special-token");
        }
        if (has_duplicates(templ.stop_sequences)) {
            return fail(AdapterCode::RedDuplicate, "duplicate-stop-sequence");
        }
        const chat_template::Code verified = chat_template::verify_descriptor(templ);
        if (verified == chat_template::Code::RedTamper) {
            return fail(AdapterCode::RedTamper, "template-preset-digest");
        }
        if (verified != chat_template::Code::Ok) {
            return fail(adapter_code_from_template(verified), "verify-preset");
        }
    }
    if (templ.fallback) {
        fallback = true;
    }

    chat_template::TemplateAst ast;
    std::string template_detail;
    const chat_template::Code parsed =
            chat_template::parse_template(templ.source, ast, &template_detail);
    if (parsed != chat_template::Code::Ok) {
        return fail(adapter_code_from_template(parsed),
                    template_detail.empty() ? "template-parse" : template_detail);
    }
    if (spec.require_tools) {
        if (!templ.supports_tools) {
            return fail(AdapterCode::NoDataMissingCapability, "tools-not-supported");
        }
        if (!ast.uses_tools) {
            return fail(AdapterCode::NoDataMissingCapability,
                        "template-does-not-render-tools");
        }
    }
    if (spec.require_reasoning && !templ.supports_reasoning) {
        return fail(AdapterCode::NoDataMissingCapability,
                    "reasoning-not-supported");
    }

    // --- dynamic architecture ---------------------------------------------
    dynarch::ArchCapabilities arch;
    bool arch_known = false;
    bool arch_generic_fallback = false;
    if (spec.has_arch) {
        const dynarch::ArchProbeResult probed =
                dynarch::DynamicArchRegistry::builtin().probe(spec.arch);
        if (probed.status != dynarch::ArchStatus::Ok) {
            if (probed.status == dynarch::ArchStatus::InvalidDescriptor) {
                return fail(AdapterCode::RedMalformedSpec, probed.reason);
            }
            return fail(AdapterCode::NoDataMissingCapability, probed.reason);
        }
        arch = probed.capabilities;
        arch_known = true;
        arch_generic_fallback = probed.generic_fallback;
    } else if (spec.require_arch) {
        return fail(AdapterCode::NoDataMissingCapability, "architecture-absent");
    }

    // Geometry cross-check for fields both sources provide.
    if (arch_known) {
        if (spec.model.n_layer != 0 && arch.n_layers != 0 &&
            spec.model.n_layer != arch.n_layers) {
            return fail(AdapterCode::RedArchitectureMismatch, "n_layer");
        }
        if (spec.model.n_embd != 0 && arch.d_model != 0 &&
            spec.model.n_embd != arch.d_model) {
            return fail(AdapterCode::RedArchitectureMismatch, "n_embd");
        }
        if (spec.model.n_head != 0 && arch.n_heads != 0 &&
            spec.model.n_head != arch.n_heads) {
            return fail(AdapterCode::RedArchitectureMismatch, "n_head");
        }
    }

    // --- context budget ----------------------------------------------------
    uint32_t effective_context = spec.model.context_length;
    if (arch_known && arch.context_length > 0) {
        effective_context = effective_context > 0
                ? std::min(effective_context, arch.context_length)
                : arch.context_length;
    }
    uint32_t context_budget = spec.context_budget_tokens;
    if (context_budget == 0) {
        context_budget = effective_context;
    } else if (effective_context > 0 && context_budget > effective_context) {
        return fail(AdapterCode::RedOverBudget,
                    "context-budget-exceeds-model-context");
    }
    if (spec.require_context && context_budget == 0) {
        return fail(AdapterCode::NoDataContextUnknown, "context-unknown");
    }
    if (context_budget > 0 && spec.output_reserve_tokens >= context_budget) {
        return fail(AdapterCode::RedOverBudget, "output-reserve-exhausts-context");
    }

    // --- assemble ----------------------------------------------------------
    ModelAdapter adapter;
    adapter.built_ = true;
    adapter.model_ = spec.model;
    adapter.vocab_ = std::move(vocab);
    adapter.tokenizer_ = spec.tokenizer;
    adapter.templ_ = std::move(templ);
    adapter.ast_ = std::move(ast);
    adapter.fallback_ = fallback;
    adapter.arch_known_ = arch_known;
    adapter.arch_generic_fallback_ = arch_generic_fallback;
    adapter.arch_ = std::move(arch);
    adapter.context_budget_ = context_budget;
    adapter.output_reserve_ = spec.output_reserve_tokens;
    adapter.validate_tool_json_ = spec.validate_tool_json;
    adapter.render_options_ = spec.render;
    adapter.receipt_ = adapter.compute_receipt();

    AdapterBuildResult result;
    result.code = fallback ? AdapterCode::NoDataGenericFallback : AdapterCode::Ok;
    result.reason = adapter_code_reason(result.code);
    result.fallback = fallback;
    result.adapter = std::move(adapter);
    return result;
}

} // namespace model_adapter
} // namespace cyber_llama
