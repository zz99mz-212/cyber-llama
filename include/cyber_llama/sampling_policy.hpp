#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic CPU sampling policy pipeline prototype (R149).
//
// Dependency-free C++17 numerical pipeline over a dense logit vector:
//
//   grammar mask (optional bitset)
//     -> repetition / frequency / presence penalties over history
//     -> DRY-like ngram penalty over history
//     -> greedy (T == 0 or greedy == true)
//        OR temperature -> top-k -> top-p -> min-p -> typical
//           -> softmax -> seeded Gumbel-max or inverse-CDF draw
//
// Contract:
//   * Input logits may be finite or exactly -INFINITY (a mask). NaN and
//     +INFINITY are rejected fail-closed with typed RED statuses.
//   * A -INFINITY entry is never unmasked by any stage. Every filter only
//     turns finite logits into -INFINITY (or leaves them unchanged).
//   * Greedy (temperature == 0 or greedy == true) is an exact, RNG-free
//     argmax over finite post-penalty logits; ties choose the lowest token id.
//     Probabilistic filters are skipped in greedy mode.
//   * Empty support (all -INFINITY input/mask, or an all-disallow grammar
//     mask) is NODATA:empty-support. Numeric overflow, invalid config/
//     logits/history/mask size are typed RED failures.
//   * Every call, success or typed failure, produces a canonical SampleTrace
//     and a SHA-256 SampleReceipt. verify_receipt() authenticates the trace;
//     mutating either the trace or receipt is RED:tamper-detected.
//   * Work is bounded by kMaxVocab, kMaxHistory, kMaxDryOrder and kMaxDryScan.
//
// Stage semantics:
//   repetition penalty : unique history tokens; logit > 0 -> logit / penalty,
//                        otherwise logit * penalty (penalty == 1 identity).
//   frequency penalty  : logit -= frequency_penalty * history_count.
//   presence penalty   : logit -= presence_penalty if history_count > 0.
//   DRY-like penalty   : find the longest suffix ngram of the recent history
//                        (length L in [dry_allowed_length, kMaxDryOrder],
//                        L < history length) that occurs earlier with a
//                        following token; subtract
//                        dry_multiplier * dry_base^(L - dry_allowed_length)
//                        once per distinct continuation token. dry_window ==
//                        0 scans the last kMaxDryScan history tokens.
//   top-k              : keep k highest logits (top_k == 0 disables).
//   top-p              : nucleus cumulative probability >= top_p, inclusive
//                        of the crossing token; at least one token retained;
//                        top_p == 1 disables.
//   min-p              : keep p >= min_p * max_p; at least the max token
//                        retained; min_p == 0 disables.
//   typical            : retain tokens sorted by | -log p - entropy | ascending
//                        until cumulative probability >= typical_p, inclusive
//                        of the crossing token; at least one token retained;
//                        typical_p == 1 disables. May retain a non-argmax
//                        token (classical typical sampling).
//   Gumbel-max draw    : draws one uniform per finite support token in
//                        ascending token-id order, picks max(logit + gumbel),
//                        ties by lowest token id.
//   inverse-CDF draw   : one uniform, walks finite support tokens in ascending
//                        token-id order by cumulative probability.
//
// This is a classical CPU numerical prototype. It makes no quantum claim and
// has no llama/ggml/server dependency. A green unit test is not evidence of
// production LLM quality.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace sampling_policy {

inline constexpr uint32_t kPolicyVersion = 1u;
inline constexpr int32_t  kMaxVocab       = 1048576; // 2^20
inline constexpr int32_t  kMaxHistory     = 1048576; // 2^20
inline constexpr int32_t  kMaxDryOrder    = 64;
inline constexpr int32_t  kMaxDryScan     = 4096;

enum class PolicyStatus : int32_t {
    Ok = 0,
    InvalidConfig = -1,     // RED:invalid-config
    InvalidLogits = -2,     // RED:invalid-logits
    LogitNaN = -3,          // RED:logit-nan
    LogitPosInf = -4,       // RED:logit-posinf
    EmptySupport = -5,      // NODATA:empty-support
    MaskSizeMismatch = -6,  // RED:mask-size-mismatch
    HistoryInvalid = -7,    // RED:invalid-history
    NumericOverflow = -8,   // RED:numeric-overflow
    LimitExceeded = -9,     // RED:limit-exceeded
    TamperDetected = -10,   // RED:tamper-detected
};

// Stable typed token: "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_text(PolicyStatus status) noexcept;
bool status_is_nodata(PolicyStatus status) noexcept;
bool status_is_red(PolicyStatus status) noexcept;

enum class DrawMode : uint8_t {
    GumbelMax = 0,
    InverseCdf = 1,
};

// Optional grammar mask bitset. Bit i == 1 means token i is allowed.
// Bits past size() are always kept zero so the canonical mask digest is
// unambiguous. Out-of-range get() returns false and set() is a no-op.
class TokenMask {
public:
    TokenMask() = default;
    explicit TokenMask(size_t n, bool allow_all = true);

    void reset(size_t n, bool allow_all = true);
    void set_all(bool allow_all) noexcept;
    void set(size_t index, bool allowed = true) noexcept;
    bool get(size_t index) const noexcept;
    bool any() const noexcept;

    size_t size() const noexcept { return size_; }
    const std::vector<uint64_t> & words() const noexcept { return words_; }

private:
    void clear_extra_bits() noexcept;

    size_t                 size_ = 0;
    std::vector<uint64_t> words_;
};

struct PolicyConfig {
    // temperature == 0 selects exact greedy; greedy == true also forces greedy.
    double temperature = 1.0;

    int32_t top_k = 0;        // 0 == disabled
    double  top_p = 1.0;      // 1.0 == disabled
    double  min_p = 0.0;      // 0.0 == disabled
    double  typical_p = 1.0;  // 1.0 == disabled

    double repetition_penalty = 1.0; // 1.0 == disabled
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    int32_t history_window = 0;      // 0 == full history (for penalties)

    double  dry_multiplier = 0.0;    // 0 == disabled
    double  dry_base = 1.75;
    int32_t dry_allowed_length = 2;
    int32_t dry_window = 0;          // 0 == last kMaxDryScan tokens

    uint64_t seed = 0;
    DrawMode draw_mode = DrawMode::GumbelMax;
    bool greedy = false;
};

struct HistoryView {
    const int32_t * tokens = nullptr;
    int32_t         n_tokens = 0;
};

struct StageTrace {
    std::string name;
    bool        enabled = false;
    int32_t     support_before = 0;
    int32_t     support_after = 0;
    int32_t     aux = 0; // e.g. DRY match length or greedy selected token
};

struct SampleTrace {
    uint32_t version = kPolicyVersion;
    PolicyStatus status = PolicyStatus::Ok;
    std::string reason = "OK";
    uint64_t config_digest = 0;
    uint64_t seed = 0;
    int32_t  draw_mode = 0;
    int32_t  n_vocab = 0;
    int32_t  token = -1;
    double   probability = 0.0; // chosen token probability under final support
    double   entropy = 0.0;     // entropy (nats) of final softmax support
    double   uniform = 0.0;     // Gumbel uniform for chosen token, or CDF draw
    int32_t  rng_draws = 0;
    int32_t  support_initial = 0;
    int32_t  support_final = 0;
    std::string input_sha256 = "unavailable";
    std::string history_sha256 = "unavailable";
    std::string grammar_mask_sha256 = "unavailable";
    std::vector<StageTrace> stages;

    // Canonical unambiguous serialization (length-prefixed strings, doubles
    // encoded as IEEE-754 bit patterns in lowercase hex). Deterministic.
    std::string serialize() const;
    std::string sha256() const;
};

struct SampleReceipt {
    uint32_t version = kPolicyVersion;
    std::string trace_sha256;
    std::string receipt_sha256;
};

struct SampleResult {
    PolicyStatus status = PolicyStatus::Ok;
    std::string reason = "OK";
    int32_t token = -1;
    double probability = 0.0;
    double entropy = 0.0;
    SampleTrace trace;
    SampleReceipt receipt;
};

// Validates every config field. Returns Ok or InvalidConfig.
PolicyStatus validate_config(const PolicyConfig & config) noexcept;

// Order-sensitive FNV-1a 64 digest of the complete canonical config
// (doubles encoded as bit patterns).
uint64_t config_digest(const PolicyConfig & config) noexcept;

// Runs the full pipeline. `out_result` is optional; when null the result is
// discarded. Returns the typed status (same value stored in out_result).
// On any failure token == -1, probability == 0, entropy == 0, and the trace/
// receipt still carry the typed failure deterministically.
PolicyStatus sample_logits(const PolicyConfig & config,
                           const float * logits,
                           int32_t n_vocab,
                           const HistoryView & history = HistoryView(),
                           const TokenMask * grammar_mask = nullptr,
                           SampleResult * out_result = nullptr);

// Issues a receipt binding a trace's SHA-256. Uses the trace version.
SampleReceipt issue_receipt(const SampleTrace & trace);

// Recomputes the trace SHA and receipt SHA. Returns Ok only if both match
// and versions agree; otherwise TamperDetected (RED:tamper-detected).
PolicyStatus verify_receipt(const SampleTrace & trace,
                            const SampleReceipt & receipt);

// Convenience owner for a validated PolicyConfig.
class SamplingPolicy {
public:
    SamplingPolicy();
    explicit SamplingPolicy(const PolicyConfig & config);

    // Always stores config for deterministic failure traces; valid() is true
    // only when validate_config returned Ok.
    PolicyStatus configure(const PolicyConfig & config) noexcept;

    PolicyStatus sample(const float * logits,
                        int32_t n_vocab,
                        const HistoryView & history = HistoryView(),
                        const TokenMask * grammar_mask = nullptr,
                        SampleResult * out_result = nullptr) const;

    const PolicyConfig & config() const noexcept { return config_; }
    uint64_t digest() const noexcept { return digest_; }
    bool valid() const noexcept { return valid_; }

private:
    PolicyConfig config_;
    uint64_t     digest_ = 0;
    bool         valid_ = false;
};

// Self-contained SHA-256 (FIPS 180-4), lowercase hex.
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

} // namespace sampling_policy
} // namespace cyber_llama
