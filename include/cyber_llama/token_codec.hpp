#pragma once

// -----------------------------------------------------------------------------
// Deterministic bounded tokenizer / vocabulary codec prototype (clean-room C++17).
//
// Purpose: a dependency-free vocabulary/tokenization abstraction for dynamic
// local model support. This is NOT a model loader and has no llama/ggml/GPU/
// network dependency; no external tokenizer library is used.
//
// Properties:
//   - Vocabulary entries carry stable uint32 ids, token text, float score and
//     a token type: normal / control / unused / byte.
//   - Canonical byte-token spelling is "<0xNN>" (uppercase hex), token type
//     Byte. Decoding a byte token emits the raw byte, not its spelling.
//   - Greedy longest-match over normal tokens; unknown bytes fall back to byte
//     tokens when enabled. Optional pure byte-seeded BPE merge-rank mode uses
//     explicit left/right/merged ids with deterministic min-rank selection.
//   - Control tokens are parsed atomically as special tokens when enabled and
//     are isolated from greedy/BPE matching (merges never cross specials).
//   - Encode/decode are byte-preserving for UTF-8 and arbitrary/incomplete
//     bytes (byte fallback), with optional strict UTF-8 input/output checks.
//   - Explicit caps: vocab entries / token bytes / total text bytes, input
//     bytes, output token budget, decode tokens / decode bytes, merge count.
//   - Deterministic tie-breaks: duplicate ids are rejected; duplicate token
//     texts resolve to the lowest id; BPE equal-rank pairs resolve by leftmost
//     position in the symbol sequence.
//   - Self-contained canonical vocab JSON receipt and SHA-256 digest
//     ("cyber_llama.token_codec.v1"), sorted by token id.
//   - Typed absence/rejection: "NODATA:<reason>" for empty vocab; "RED:<reason>"
//     for duplicate ids, malformed tokens/merges, invalid/truncated UTF-8,
//     oversize/truncated input, budget limits, invalid ids, missing byte
//     fallback and tampered receipts.
//
// Classical CPU only; no quantum/accelerator claims. Synthetic unit tests live
// in tests/cyber/test_token_codec.cpp. Vocabulary semantics are independent of
// loader/catalog/server lanes so callers can adapt GGUF tokenizer metadata
// without a build-time dependency.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace token_codec {

// Forward declaration for the immutable compiled vocabulary implementation.
struct VocabularyImpl;

// ---------------------------------------------------------------------------
// Status / typed reasons
// ---------------------------------------------------------------------------

enum class TokenStatus : int32_t {
    Ok                    = 0,
    InvalidArgument       = -1,
    EmptyVocab            = -2,
    DuplicateId           = -3,
    MalformedToken        = -4,
    UnknownUtf8           = -5,
    Truncated             = -6,
    Oversize              = -7,
    BudgetExceeded        = -8,
    InvalidTokenId        = -9,
    UnknownToken          = -10,
    MissingByteFallback   = -11,
    MalformedMerge        = -12,
    Tamper                = -13,
};

// Stable short status name and canonical reason string:
//   Ok                       -> "OK"
//   EmptyVocab               -> "NODATA:empty-vocab"
//   every rejection          -> "RED:<reason-token>"
const char * token_status_name(TokenStatus status) noexcept;
const char * token_status_reason(TokenStatus status) noexcept;

// ---------------------------------------------------------------------------
// Vocabulary model
// ---------------------------------------------------------------------------

enum class TokenType : uint8_t {
    Normal  = 0,
    Control = 1,
    Unused  = 2,
    Byte    = 3,
};

const char * token_type_name(TokenType type) noexcept;
bool token_type_valid(uint8_t raw) noexcept;

struct VocabEntry {
    uint32_t   id    = 0;
    std::string text;
    float      score = 0.0f;
    TokenType  type  = TokenType::Normal;
};

struct VocabLimits {
    uint32_t max_entries     = 262144u;
    uint32_t max_token_bytes = 4096u;
    uint32_t max_total_bytes = 16u * 1024u * 1024u;
};

// Hard ceilings enforced even if a caller passes larger limits.
constexpr uint32_t kHardMaxEntries    = 1048576u;
constexpr uint32_t kHardMaxTokenBytes = 1048576u;
constexpr uint32_t kHardMaxTotalBytes = 256u * 1024u * 1024u;

// Returns false and writes "RED:<detail>" when any limit is zero, above its
// hard ceiling, or inconsistent.
bool validate_vocab_limits(const VocabLimits & limits, std::string * reason = nullptr) noexcept;

struct VocabReceipt {
    std::string canonical_json;
    std::string sha256; // lowercase hex, 64 chars
    uint32_t entry_count = 0;
    uint32_t max_id = 0;
    uint32_t normal_count = 0;
    uint32_t control_count = 0;
    uint32_t unused_count = 0;
    uint32_t byte_count = 0;
    uint32_t byte_tokens_present = 0;
    bool has_complete_byte_fallback = false;
};

// ---------------------------------------------------------------------------
// Tokenizer configuration
// ---------------------------------------------------------------------------

enum class CodecMode : uint8_t {
    GreedyLongest = 0,
    BpeMergeRank  = 1,
};

const char * codec_mode_name(CodecMode mode) noexcept;

struct BpeMerge {
    uint32_t left   = 0;
    uint32_t right  = 0;
    uint32_t merged = 0;
    uint32_t rank   = 0; // lower rank is applied first
};

struct TokenizerConfig {
    CodecMode mode = CodecMode::GreedyLongest;

    bool byte_fallback = true;          // use Byte tokens for unmatched bytes
    bool parse_special_tokens = true;   // atomically match Control tokens
    bool strict_utf8_input = false;     // reject invalid/truncated input UTF-8
    bool strict_utf8_output = false;    // reject invalid/truncated decode UTF-8

    uint32_t max_input_bytes   = 4u * 1024u * 1024u;
    uint32_t max_tokens        = 1048576u; // encode output token budget
    uint32_t max_decode_tokens = 1048576u;
    uint32_t max_decode_bytes  = 16u * 1024u * 1024u;
    uint32_t max_merges        = 1048576u;

    // Used only when mode == CodecMode::BpeMergeRank.
    std::vector<BpeMerge> merges;
};

// ---------------------------------------------------------------------------
// Immutable compiled vocabulary
// ---------------------------------------------------------------------------

class Vocabulary {
public:
    Vocabulary() noexcept = default;
    Vocabulary(const Vocabulary &) noexcept = default;
    Vocabulary & operator=(const Vocabulary &) noexcept = default;
    Vocabulary(Vocabulary &&) noexcept = default;
    Vocabulary & operator=(Vocabulary &&) noexcept = default;
    ~Vocabulary() = default;

    bool valid() const noexcept { return static_cast<bool>(impl_); }
    bool empty() const noexcept;
    size_t size() const noexcept;

    // Entries sorted by ascending id. Empty vector for an invalid vocabulary.
    const std::vector<VocabEntry> & entries() const noexcept;

    // Exact id lookup; nullptr when absent/invalid.
    const VocabEntry * find_id(uint32_t id) const noexcept;

    // Exact text lookup; duplicate texts resolve to the lowest id.
    const VocabEntry * find_text(const std::string & text) const noexcept;

    // Byte fallback token id for a raw byte, or -1 if absent/invalid.
    int64_t byte_token_id(uint8_t byte) const noexcept;

    bool has_complete_byte_fallback() const noexcept;

    const VocabReceipt & receipt() const noexcept;
    const std::string & canonical_json() const noexcept;
    const std::string & sha256() const noexcept;

private:
    explicit Vocabulary(std::shared_ptr<const VocabularyImpl> impl) noexcept
        : impl_(std::move(impl)) {}

    std::shared_ptr<const VocabularyImpl> impl_;

    friend struct VocabularyAccess;
};

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

struct VocabBuildResult {
    TokenStatus status = TokenStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    std::string detail;
    Vocabulary vocab;

    bool ok() const noexcept { return status == TokenStatus::Ok; }
};

struct EncodeResult {
    TokenStatus status = TokenStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    std::string detail;
    std::vector<uint32_t> tokens;
    uint64_t consumed_bytes = 0;

    bool ok() const noexcept { return status == TokenStatus::Ok; }
};

struct DecodeResult {
    TokenStatus status = TokenStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    std::string detail;
    std::string text;
    uint64_t bytes_written = 0;

    bool ok() const noexcept { return status == TokenStatus::Ok; }
};

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

// Validates entries and compiles a deterministic vocabulary/receipt.
// Rejections return an invalid (empty) Vocabulary and no partial state.
VocabBuildResult build_vocabulary(
        std::vector<VocabEntry> entries,
        const VocabLimits & limits = VocabLimits{});

// Validates UTF-8. Returns Ok, UnknownUtf8 (bad lead/continuation/range) or
// Truncated (valid prefix missing trailing continuation bytes).
TokenStatus validate_utf8(const std::string & bytes, std::string * detail = nullptr);

// Validates BPE merge rules against the vocabulary: ids exist, left/right are
// Normal/Byte and merged is Normal, semantic byte text concatenation matches,
// no duplicate (left,right) pair, and count <= max_merges.
TokenStatus validate_bpe_merges(
        const Vocabulary & vocab,
        const std::vector<BpeMerge> & merges,
        uint32_t max_merges = 1048576u,
        std::string * reason = nullptr,
        std::string * detail = nullptr);

// Encodes text into token ids. Fails closed (empty tokens) on any error.
EncodeResult encode(
        const Vocabulary & vocab,
        const std::string & text,
        const TokenizerConfig & config = TokenizerConfig{});

// Decodes token ids into raw UTF-8/bytes. Byte tokens emit raw bytes.
// Fails closed (empty text) on any error.
DecodeResult decode(
        const Vocabulary & vocab,
        const std::vector<uint32_t> & ids,
        const TokenizerConfig & config = TokenizerConfig{});

// Recomputes the receipt from the vocabulary and compares every field.
// On mismatch returns false with reason "RED:tamper" (detail names the field).
bool verify_vocab_receipt(
        const Vocabulary & vocab,
        const VocabReceipt & expected,
        std::string * reason = nullptr,
        std::string * detail = nullptr);

} // namespace token_codec
} // namespace cyber_llama
