#pragma once

// -----------------------------------------------------------------------------
// Bounded GGUF tokenizer-metadata -> token_codec adapter (clean-room C++17).
//
// Purpose: map the tokenizer metadata carried by a GGUF file (vocabulary
// strings, scores, token types, BPE merges, special token ids and tokenizer
// model type) into a `cyber_llama::token_codec::Vocabulary` plus an ordered
// `BpeMerge` rank list. This is a metadata adapter, not a model loader: it
// never reads tensor payload bytes.
//
// Two ingestion paths are provided:
//   - explicit metadata structs (`TokenizerMetadata`), useful for synthetic
//     fixtures and callers that already parsed a container;
//   - a minimal bounded GGUF metadata extractor (`extract_tokenizer_metadata`)
//     that validates the GGUF v2/v3 header and metadata table, captures only
//     the tokenizer keys (all other values are skipped), and applies explicit
//     limits before allocating. It is intentionally separate from, and does
//     not modify, `gguf_probe`; both namespaces coexist.
//   - `adapt_probe` bridges a `gguf_probe::ProbeResult` when its bounded array
//     prefix holds the complete array (otherwise typed NODATA).
//
// Mapping rules:
//   - GGUF token_type 1 NORMAL -> Normal, 2 UNKNOWN -> Control,
//     3 CONTROL -> Control, 4 USER_DEFINED -> Control, 5 UNUSED -> Unused,
//     6 BYTE -> Byte. An absent token_type array means all Normal.
//   - BYTE tokens must spell "<0xNN>" (uppercase hex); decoding emits the raw
//     byte. Byte values must be unique and may be sparse; completeness is
//     reported and can be required (`AdapterLimits`).
//   - scores are copied to VocabEntry::score (absent -> 0.0f, non-finite is
//     rejected).
//   - merges are GGUF "left right" strings resolved against the vocabulary by
//     exact token text; the array order is the BPE rank (lower applies first).
//   - bos/eos/pad/unk ids are validated against the vocabulary (the GGUF
//     UINT32_MAX sentinel, or a signed -1, means "unset").
//
// Properties: deterministic fixed-order validation, duplicate-id detection,
// bad token-type rejection, UTF-8 validation through token_codec, explicit
// caps, typed "NODATA:<reason>" absence and "RED:<reason>" rejection, and a
// canonical JSON receipt with a SHA-256 digest ("cyber_llama.gguf_vocab.v1").
//
// Classical CPU only; no quantum/accelerator claims. Synthetic unit tests live
// in tests/cyber/test_gguf_vocab.cpp.
// -----------------------------------------------------------------------------

#include "cyber_llama/gguf_probe.hpp"
#include "cyber_llama/token_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace gguf_vocab {

// ---------------------------------------------------------------------------
// Status / typed reasons
// ---------------------------------------------------------------------------

enum class AdapterStatus : int32_t {
    Ok                = 0,
    InvalidArgument   = -1,
    NoData            = -2,
    BadMagic          = -3,
    UnsupportedVersion = -4,
    Truncated         = -5,
    MalformedMetadata = -6,
    UnsupportedType   = -7,
    LimitExceeded     = -8,
    DuplicateId       = -9,
    BadTokenType      = -10,
    LengthMismatch    = -11,
    MalformedMerge    = -12,
    ByteCoverage      = -13,
    VocabRejected     = -14,
    InvalidTokenId    = -15,
    Tamper            = -16,
};

// Stable short status name and default canonical reason. Results carry a more
// specific reason: "OK", "NODATA:<token>" or "RED:<token>".
const char * adapter_status_name(AdapterStatus status) noexcept;
const char * adapter_status_reason(AdapterStatus status) noexcept;

// ---------------------------------------------------------------------------
// Limits (defaults conservative; hard ceilings always enforced)
// ---------------------------------------------------------------------------

struct AdapterLimits {
    uint64_t max_metadata_bytes = 64ULL * 1024ULL * 1024ULL;
    uint32_t max_tokens         = 262144u;
    uint32_t max_merges         = 1048576u;
    uint32_t max_token_bytes    = 4096u;
    uint64_t max_total_token_bytes = 64ULL * 1024ULL * 1024ULL;
    uint64_t max_kv_count       = 65536ULL;
    bool require_complete_byte_fallback = false;
};

constexpr uint64_t kHardMaxMetadataBytes = 256ULL * 1024ULL * 1024ULL;
constexpr uint32_t kHardMaxTokens        = token_codec::kHardMaxEntries;
constexpr uint32_t kHardMaxMerges        = 4u * 1024u * 1024u;
constexpr uint32_t kHardMaxTokenBytes    = token_codec::kHardMaxTokenBytes;
constexpr uint64_t kHardMaxTotalBytes    = token_codec::kHardMaxTotalBytes;
constexpr uint64_t kHardMaxKvCount       = 1ULL << 20;

// Returns false and writes "RED:<detail>" when a limit is zero, above its hard
// ceiling, or inconsistent.
bool validate_adapter_limits(const AdapterLimits & limits, std::string * reason = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Tokenizer metadata (container-independent)
// ---------------------------------------------------------------------------

struct TokenizerMetadata {
    // tokenizer.ggml.tokens (required, index == token id unless ids is set).
    std::vector<std::string> tokens;
    // True when a tokens key was present even if its array was empty.
    bool tokens_present = false;
    // tokenizer.ggml.scores (optional; empty -> 0.0f).
    std::vector<float> scores;
    // tokenizer.ggml.token_type (optional; empty -> all Normal).
    std::vector<int32_t> token_types;
    // tokenizer.ggml.merges (optional; "left right" rank order).
    std::vector<std::string> merges;
    // Optional explicit ids (not a GGUF key; empty -> index). Enables
    // duplicate-id validation for callers that remap ids.
    std::vector<uint32_t> ids;

    std::optional<uint32_t> bos_token_id;
    std::optional<uint32_t> eos_token_id;
    std::optional<uint32_t> pad_token_id;
    std::optional<uint32_t> unk_token_id;
    std::optional<std::string> model_type; // tokenizer.ggml.model
};

// ---------------------------------------------------------------------------
// Vocabulary shape
// ---------------------------------------------------------------------------

enum class VocabKind : uint8_t {
    Greedy        = 0, // no merges, no sentencepiece marker
    Bpe           = 1, // merges present or model type "gpt2"
    SentencePiece = 2, // model type "llama"/"spm"/"sentencepiece"
    Word          = 3, // model type "word"/"bert"/"rwkv"
    Unknown       = 4,
};

const char * vocab_kind_name(VocabKind kind) noexcept;

// GGUF token type mapping. Returns false for values outside 1..6.
const char * gguf_token_type_name(int64_t raw) noexcept;
bool map_gguf_token_type(int64_t raw, token_codec::TokenType * out) noexcept;

// Canonical byte-token spelling "<0xNN>" (uppercase hex) and parser.
std::string byte_token_text(uint8_t byte);
bool parse_byte_token_text(const std::string & text, uint8_t * out) noexcept;

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

struct SpecialIds {
    std::optional<uint32_t> bos;
    std::optional<uint32_t> eos;
    std::optional<uint32_t> pad;
    std::optional<uint32_t> unk;
};

struct AdapterReceipt {
    std::string canonical_json;
    std::string sha256; // lowercase hex, 64 chars
    uint32_t token_count = 0;
    uint32_t merge_count = 0;
    uint32_t byte_tokens_present = 0;
    uint32_t bpe_base_bytes_present = 0;
    bool has_complete_byte_fallback = false;
};

struct AdapterResult {
    AdapterStatus status = AdapterStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    std::string detail;

    token_codec::Vocabulary vocab;
    std::vector<token_codec::BpeMerge> merges;
    SpecialIds special;
    std::string model_type; // empty when absent
    VocabKind kind = VocabKind::Unknown;

    bool has_byte_fallback = false;
    bool has_complete_byte_fallback = false;
    // Bytes that have a BPE seed symbol: a Byte token or a one-byte Normal
    // token (the union token_codec can use, depending on byte_fallback).
    uint32_t bpe_base_bytes_present = 0;

    AdapterReceipt receipt;

    bool ok() const noexcept { return status == AdapterStatus::Ok; }
};

struct ExtractResult {
    AdapterStatus status = AdapterStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    std::string detail;

    TokenizerMetadata metadata;
    uint64_t bytes_consumed = 0;
    uint64_t metadata_kv_count = 0;
    uint64_t tensor_count = 0;

    bool ok() const noexcept { return status == AdapterStatus::Ok; }
};

struct RoundtripResult {
    AdapterStatus status = AdapterStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    std::string detail;
    std::vector<uint32_t> tokens;
    std::string decoded;
    uint64_t consumed_bytes = 0;

    bool ok() const noexcept { return status == AdapterStatus::Ok; }
};

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

// Bounded read-only GGUF metadata extraction. Reads the header and metadata
// table only (never tensor info or payload), captures tokenizer keys fully
// (unlike a bounded probe prefix), skips every other value, and stops after
// the declared key/value count or on the first error.
ExtractResult extract_tokenizer_metadata(const uint8_t * data, size_t size,
                                         const AdapterLimits & limits = AdapterLimits{});
ExtractResult extract_tokenizer_metadata(const std::vector<uint8_t> & data,
                                         const AdapterLimits & limits = AdapterLimits{});

// Validates and maps explicit metadata into Vocabulary + BPE merges.
AdapterResult adapt_tokenizer_metadata(const TokenizerMetadata & metadata,
                                       const AdapterLimits & limits = AdapterLimits{});

// Bridges a gguf_probe result. Arrays whose stored prefix is shorter than the
// validated array count are typed NODATA:bounded-prefix (never silently
// truncated). Probe NODATA/RED reasons are propagated.
AdapterResult adapt_probe(const gguf_probe::ProbeResult & probe,
                          const AdapterLimits & limits = AdapterLimits{});

// Encodes then decodes `text` with the adapted vocabulary. For BPE mode an
// empty config.merges is filled from the adapter result. Ok only when the
// decoded bytes equal the input exactly.
RoundtripResult encode_decode_roundtrip(
        const AdapterResult & adapter,
        const std::string & text,
        token_codec::TokenizerConfig config = token_codec::TokenizerConfig{});

// Recomputes the canonical receipt and compares every field.
// On mismatch returns false with reason "RED:tamper" (detail names the field).
bool verify_adapter_receipt(
        const AdapterResult & adapter,
        const AdapterReceipt & expected,
        std::string * reason = nullptr,
        std::string * detail = nullptr);

} // namespace gguf_vocab
} // namespace cyber_llama
