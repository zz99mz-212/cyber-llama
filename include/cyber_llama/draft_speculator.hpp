// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module draft_speculator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic draft-model speculation scheduler prototype
// (clean-room, R182).
//
// Standalone, model-agnostic C++17 prototype of a speculative-decoding
// coordinator: a small draft model proposes tokens, the target model verifies
// them in one pass, and the coordinator commits the accepted prefix plus one
// target token. Everything here is ordinary scalar CPU logic; there is no
// quantum, plasma or physical-spacetime claim.
//
// Properties enforced by this module:
//   * three explicit seams: DraftModel (proposal), TargetModel (verification)
//     and TokenSampler (deterministic randomness for categorical acceptance);
//   * adaptive draft length with an AIMD controller driven by a bounded
//     acceptance-rate window (additive increase, multiplicative decrease);
//   * an explicit draft/verify cost model and a fixed-point cost counter, so
//     the modeled trade-off is visible instead of assumed;
//   * append-only token storage: rollback is expressed as a zero-copy
//     descriptor (indices only) that moves a commit pointer; token bytes are
//     never copied or erased, and the uncommitted scratch window is bounded by
//     the maximum draft length;
//   * exact greedy autoregressive equivalence as a control: with the draft
//     disabled (or a zero draft length) one target call emits exactly one
//     token, identical to a plain AR loop;
//   * acceptance / rollback / rejected counters, plus target-evaluation and
//     target-position counters (speculation reduces sequential target calls,
//     never the total number of target positions - that is reported honestly);
//   * budgets (steps, target calls, target positions, draft tokens, modeled
//     cost), a virtual-tick deadline and cooperative cancellation, all typed;
//   * typed NODATA for absent/empty/invalid/missing/budget/timeout/cancelled/
//     non-finite inputs and RED for mismatch/invariant/tamper/receipt failures;
//   * deterministic SHA-256 receipt chain (self-contained FIPS 180-4), with
//     canonical preimages, JSON rendering and independent chain verification
//     that also detects tail truncation when the head is pinned.
//
// There is NO wall clock, randomness (except the caller-seeded deterministic
// sampler), filesystem, network, llama/ggml header, GPU or external library
// dependency. Dependencies are the C++17 standard library only. Test fixtures
// in the accompanying unit test are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace draft_speculator {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::string_view kSchemaId = "cyber-llama-draft-speculator/1";
inline constexpr std::string_view kReceiptGenesisLabel =
    "cyber-llama-draft-speculator:v1:genesis";
inline constexpr std::size_t kSha256HexBytes = 64u;
inline constexpr std::size_t kMaxDraftLen = 64u;
inline constexpr std::size_t kDefaultMaxLogTokens = 1u << 20;

using Token = int32_t;
inline constexpr Token kNoToken = -1;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // Completed, but the draft was disabled or had zero length: pure AR.
    OkDraftDisabled = 1,
    // Completed, but target-evaluation speedup over the AR control was <= 1.
    OkNoSpeedup = 2,
    NoDataAbsent = -1,
    NoDataEmpty = -2,
    NoDataInvalidConfig = -3,
    NoDataInvalidModel = -4,
    NoDataBudget = -5,
    NoDataTimeout = -6,
    NoDataCancelled = -7,
    NoDataNonFinite = -8,
    NoDataLimit = -9,
    RedMismatch = -10,
    RedInvariant = -11,
    RedTamper = -12,
    RedReceipt = -13,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK...", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Model seams
// ---------------------------------------------------------------------------

// Non-owning view valid only for the duration of the call it was passed to.
struct TokenSpan {
    const Token * data = nullptr;
    std::size_t size = 0u;
    bool empty() const noexcept { return size == 0u; }
};

// Cooperative cancellation flag. The coordinator checks it at round
// boundaries and after each external model call.
struct Cancellation {
    bool cancelled = false;
};

struct DraftRequest {
    TokenSpan prefix;         // committed context
    std::size_t max_tokens = 0u;
    uint64_t step = 0u;
};

struct DraftResult {
    Status status = Status::NoDataAbsent;
    std::string reason;
    std::vector<Token> tokens; // must be <= max_tokens
};

class DraftModel {
  public:
    virtual ~DraftModel() = default;
    virtual DraftResult propose(const DraftRequest & request) = 0;
};

struct VerifyRequest {
    TokenSpan prefix;         // committed context
    TokenSpan draft;          // proposed tokens to verify
    uint64_t step = 0u;
};

struct VerifyResult {
    Status status = Status::NoDataAbsent;
    std::string reason;
    // Greedy mode: exactly draft.size() + 1 target tokens (the target's chosen
    // token after every prefix, including the final bonus position).
    std::vector<Token> target_tokens;
    // Categorical mode: one full target distribution per position
    // (draft.size() + 1 entries) and one full draft distribution per proposed
    // token (draft.size() entries). Required only in Categorical mode.
    std::vector<std::vector<double>> target_probs;
    std::vector<std::vector<double>> draft_probs;
};

class TargetModel {
  public:
    virtual ~TargetModel() = default;
    virtual VerifyResult verify(const VerifyRequest & request) = 0;
};

// Deterministic source of uniforms in [0, 1) for categorical acceptance.
// Greedy mode does not need a sampler.
class TokenSampler {
  public:
    virtual ~TokenSampler() = default;
    virtual bool next_uniform(double * out) = 0;
};

// splitmix64-based deterministic sampler: same seed -> same stream.
class SplitMix64Sampler final : public TokenSampler {
  public:
    explicit SplitMix64Sampler(uint64_t seed = 0x9e3779b97f4a7c15ull) noexcept;
    bool next_uniform(double * out) override;
    uint64_t next_u64() noexcept;
    uint64_t state() const noexcept { return state_; }

  private:
    uint64_t state_;
};

// Normalizes non-negative finite weights in place. Returns false on empty or
// non-finite/all-zero weights.
bool normalize_weights(std::vector<double> * weights);
// Draws one index from normalized weights using the sampler.
bool choose_weighted(TokenSampler & sampler, const std::vector<double> & weights,
                     std::size_t * out);

// ---------------------------------------------------------------------------
// Cost model, budget and configuration
// ---------------------------------------------------------------------------

struct CostModel {
    double draft_cost_per_token = 0.25;
    double verify_base_cost = 1.0;
    double verify_cost_per_position = 1.0;

    // draft_cost_per_token * draft_len
    //   + verify_base_cost + verify_cost_per_position * (draft_len + 1)
    double for_draft(std::size_t draft_len) const noexcept;
    // Cost of one plain autoregressive call (no draft, one position).
    double for_ar() const noexcept;
    bool is_finite() const noexcept;
};

struct Budget {
    uint64_t max_steps = 0u;            // 0 = unbounded
    uint64_t max_target_evals = 0u;
    uint64_t max_target_positions = 0u;
    uint64_t max_draft_tokens = 0u;
    uint64_t max_cost_milli_units = 0u;
    uint64_t deadline_ticks = 0u;       // 0 = no deadline (virtual ticks)
};

enum class AcceptMode : int32_t {
    Greedy = 0,    // exact AR equivalence; acceptance is token equality
    Categorical = 1, // rejection sampling over supplied distributions
};

struct SpeculatorConfig {
    std::size_t max_draft_len = 4u;
    std::size_t min_draft_len = 1u;
    std::size_t initial_draft_len = 2u;
    std::size_t draft_window = 8u;       // acceptance window for AIMD
    double aimd_increase_threshold = 0.85;
    double aimd_decrease_threshold = 0.35;
    double aimd_decrease_factor = 0.5;
    AcceptMode mode = AcceptMode::Greedy;
    bool draft_enabled = true;
    CostModel cost;
    Budget budget;
};

// Validates bounds, ordering and finiteness. On failure returns a NODATA/RED
// status and, when non-null, sets *reason to a short detail such as
// "invalid-config:min-gt-max" or "nonfinite:cost".
Status validate_config(const SpeculatorConfig & config,
                       std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Counters
// ---------------------------------------------------------------------------

struct Counters {
    uint64_t steps = 0u;
    uint64_t draft_rounds = 0u;
    uint64_t draft_empty_rounds = 0u;
    uint64_t draft_disabled_rounds = 0u;
    uint64_t draft_tokens_proposed = 0u;
    uint64_t draft_tokens_accepted = 0u;
    uint64_t draft_tokens_rejected = 0u;
    uint64_t rollbacks = 0u;
    uint64_t target_evals = 0u;
    uint64_t target_positions = 0u;
    uint64_t tokens_emitted = 0u;
    uint64_t cost_milli_units = 0u;

    // accepted / (accepted + rejected), or 0 when no draft token was seen.
    double acceptance_rate() const noexcept;
};

// ---------------------------------------------------------------------------
// Append-only token log and zero-copy rollback
// ---------------------------------------------------------------------------

// A rollback descriptor carries indices only: no token bytes are owned or
// copied. mark is the committed length at the start of the round, proposed is
// the number of draft tokens appended after it, and accepted + rejected must
// equal proposed.
struct RollbackDescriptor {
    uint64_t step = 0u;
    std::size_t mark = 0u;
    std::size_t proposed = 0u;
    std::size_t accepted = 0u;
    std::size_t rejected = 0u;

    bool valid() const noexcept { return accepted + rejected == proposed; }
    std::size_t reclaimed() const noexcept { return rejected; }
    std::size_t verified() const noexcept { return mark + proposed; }
};

// Append-only storage: committed tokens are never moved or erased. Draft
// tokens are appended to a scratch window; commit advances the committed
// pointer and rollback moves it back to mark + accepted, discarding the
// uncommitted suffix logically (bytes stay in the buffer and are reused).
class TokenLog {
  public:
    explicit TokenLog(std::size_t max_tokens = kDefaultMaxLogTokens) noexcept;

    std::size_t committed() const noexcept { return committed_; }
    std::size_t scratch() const noexcept { return scratch_used_; }
    std::size_t storage() const noexcept { return tokens_.size(); }
    std::size_t max_tokens() const noexcept { return max_tokens_; }
    TokenSpan span() const noexcept;
    Token at(std::size_t index) const noexcept; // kNoToken when not committed

    // Appends one token to the scratch window. False when the hard token limit
    // would be exceeded.
    bool append(Token token);
    // Commits the first count scratch tokens.
    bool commit(std::size_t count) noexcept;
    // Drops the uncommitted scratch suffix logically.
    void discard_scratch() noexcept;
    // Requires descriptor.valid(), descriptor.mark <= committed() and
    // descriptor.mark + descriptor.proposed == committed() + scratch().
    // Sets the committed length to mark + accepted and discards scratch. No
    // token is copied.
    bool rollback(const RollbackDescriptor & descriptor) noexcept;

    // SHA-256 over the committed token stream (little-endian words + count).
    std::string sha256() const;

  private:
    std::vector<Token> tokens_;
    std::size_t committed_ = 0u;
    std::size_t scratch_used_ = 0u;
    std::size_t max_tokens_ = kDefaultMaxLogTokens;
};

// ---------------------------------------------------------------------------
// Receipts / SHA
// ---------------------------------------------------------------------------

struct Receipt {
    uint64_t seq = 0u;
    uint64_t step = 0u;
    uint32_t draft_len = 0u;
    uint32_t proposed = 0u;
    uint32_t accepted = 0u;
    uint32_t rejected = 0u;
    uint64_t target_evals = 0u;
    uint64_t target_positions = 0u;
    std::vector<Token> emitted;
    std::string prev_receipt_sha256;
    std::string receipt_sha256;
};

bool is_hex_sha256(std::string_view value) noexcept;
// Self-contained FIPS 180-4 SHA-256, lowercase hex.
std::string sha256_hex(std::string_view data);
std::string receipt_genesis_sha256();
std::string canonical_receipt_preimage(const Receipt & receipt);
std::string receipt_json(const Receipt & receipt);
std::string compute_receipt_sha256(const Receipt & receipt);

struct ReceiptVerifyReport {
    Status status = Status::NoDataEmpty;
    std::string reason = "NODATA:empty";
    std::string detail;
    std::size_t rows = 0u;
    std::string head_sha256;

    bool ok() const noexcept;
    bool red() const noexcept;
    bool nodata() const noexcept;
};

// Verifies the prev-link and every receipt digest. When expected_head is
// non-empty it is also pinned, so tail truncation is RED.
ReceiptVerifyReport verify_receipt_chain(
    const std::vector<Receipt> & receipts,
    std::string_view expected_head = {});

// ---------------------------------------------------------------------------
// Speculator / step
// ---------------------------------------------------------------------------

struct StepInput {
    DraftModel * draft = nullptr;
    TargetModel * target = nullptr;
    TokenSampler * sampler = nullptr; // required only in Categorical mode
    Cancellation * cancellation = nullptr;
    uint64_t now_ticks = 0u;
};

struct StepOutput {
    Status status = Status::Ok;
    std::string reason;
    bool draft_used = false;
    std::size_t draft_len = 0u;
    std::size_t proposed = 0u;
    std::size_t accepted = 0u;
    std::size_t rejected = 0u;
    std::vector<Token> emitted; // tokens committed this round (caller copy)
    RollbackDescriptor rollback;
    Receipt receipt;           // valid only when has_receipt
    bool has_receipt = false;
    bool budget_exhausted = false;
    bool timed_out = false;
    bool cancelled = false;
};

class Speculator {
  public:
    explicit Speculator(SpeculatorConfig config = {});

    const SpeculatorConfig & config() const noexcept { return config_; }
    // Only allowed before the first step; later calls return
    // NODATA:invalid-config ("already-used").
    Status configure(const SpeculatorConfig & config,
                     std::string * reason = nullptr);

    std::size_t draft_len() const noexcept { return draft_len_; }
    const Counters & counters() const noexcept { return counters_; }
    const TokenLog & log() const noexcept { return log_; }
    const std::vector<Receipt> & receipts() const noexcept { return receipts_; }
    std::string head_receipt_sha256() const;

    // Runs one speculative round: draft -> verify -> accept/rollback ->
    // commit one target token. On a typed NODATA/RED nothing is committed and
    // no receipt is appended.
    StepOutput step(const StepInput & input);

    ReceiptVerifyReport verify_receipts(
        std::string_view expected_head = {}) const;

  private:
    Status precheck(const StepInput & input, std::string * reason) const;
    void observe_acceptance(std::size_t accepted, std::size_t proposed) noexcept;
    void append_receipt(StepOutput & output, uint64_t target_evals,
                        uint64_t target_positions);

    SpeculatorConfig config_;
    Counters counters_;
    TokenLog log_;
    std::vector<Receipt> receipts_;
    std::size_t draft_len_ = 0u;
    std::vector<uint32_t> window_; // per-round acceptance in permille
    uint64_t window_sum_ = 0u;     // sum of window_ entries
};

// ---------------------------------------------------------------------------
// Bounded generation runner (AR control vs speculative)
// ---------------------------------------------------------------------------

struct RunInput {
    DraftModel * draft = nullptr;
    TargetModel * target = nullptr;
    TokenSampler * sampler = nullptr;
    Cancellation * cancellation = nullptr;
    std::size_t max_tokens = 0u; // required > 0
    uint64_t start_ticks = 0u;
};

struct RunResult {
    Status status = Status::Ok;
    std::string reason;
    std::vector<Token> tokens;
    Counters counters;
    std::size_t steps = 0u;
    // AR control (one target call per token) divided by observed target calls.
    double target_eval_speedup = 0.0;
    // Emitted tokens divided by target positions (<= 1 by construction).
    double target_position_ratio = 0.0;
    // AR modeled cost divided by modeled speculative cost.
    double modeled_cost_speedup = 0.0;
    bool speedup_claimed = false;
    bool receipt_chain_ok = false;
    std::string head_receipt_sha256;
    std::vector<Receipt> receipts;

    bool completed() const noexcept { return status_is_ok(status); }
};

// Runs until max_tokens are emitted, a budget/deadline/cancellation stops the
// run, or a typed failure occurs. A run that completes without beating the AR
// control is reported as OkNoSpeedup (never as a speedup).
RunResult generate(const RunInput & input,
                   const SpeculatorConfig & config = {});

} // namespace draft_speculator
} // namespace cyber_llama
