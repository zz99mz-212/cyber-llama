#pragma once

// Composable logit-intervention pipeline (R141 prototype).
//
// Deterministic, ordered, numerical-only processor chain over a dense logit
// vector. Designed as a clean-room prototype that can be wired into the
// beyond-AR sampler and the server sampling seam without touching the frozen
// C ABI:
//
//   PlausibilityMask -> Contrastive -> BasinEscape -> Guidance
//                     -> TokenBan     -> TemperatureShift
//
// Invariants:
//   - Input logits may be finite or exactly -INFINITY (a mask). NaN and
//     +INFINITY are rejected fail-closed.
//   - A -INFINITY entry is never unmasked by any stage.
//   - Empty pipeline, beta == 0, KL budget == 0, guidance weight == 0,
//     temperature == 1 (no entropy target), plausibility alpha == 0 and an
//     empty ban list are exact bitwise identity controls.
//   - Failures never partially mutate the caller's output buffer.
//   - Work is bounded by kMaxVocab, kMaxStages and kMaxOps.
//
// This is a classical CPU numerical prototype. It makes no quantum claims.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace logit_pipeline {

// Hard resource bounds (validated before allocation).
constexpr int32_t  kMaxStages        = 16;
constexpr int32_t  kMaxVocab         = 1048576; // 2^20 logits per vector
constexpr int32_t  kMaxAuxTokens     = 1048576; // prompt/bridge/ban lists
constexpr int32_t  kMaxBisectionIters = 48;
constexpr uint64_t kMaxOps           = 1ull << 31; // ~2.1e9 element-updates
constexpr uint64_t kMaxBytes         = 64ull << 20; // 64 MiB working estimate

enum class StageKind : uint8_t {
    PlausibilityMask = 0, // alpha * max-probability mask -> -INFINITY
    Contrastive      = 1, // dual-logit delta, KL trust-region bisection
    BasinEscape      = 2, // prompt-echo penalty + bridge pull, KL bounded
    Guidance         = 3, // CAD/CFG-like guidance, KL trust-region bisection
    TokenBan         = 4, // explicit token bans -> -INFINITY
    TemperatureShift = 5, // temperature scaling or entropy-target bisection
};

struct StageConfig {
    StageKind kind = StageKind::TokenBan;

    // Per-kind meaning:
    //   PlausibilityMask : plausibility alpha in [0, 1]
    //   Contrastive      : contrast beta >= 0
    //   BasinEscape      : prompt-echo penalty >= 0
    //   Guidance         : guidance weight in [0, 3]
    //   TokenBan         : unused
    //   TemperatureShift : temperature > 0
    double strength = 0.0;

    // KL trust-region budget (nats). Used by Contrastive, BasinEscape and
    // Guidance. 0 makes those stages exact identity controls.
    double kl_budget_nats = 0.0;

    // Adaptive plausibility threshold (fraction of max probability).
    // 0 disables the mask (all tokens eligible).
    double plausibility_alpha = 0.0;

    // Bridge-token pull for BasinEscape.
    double bridge_gain = 0.0;

    // TemperatureShift: target entropy in nats, or < 0 to disable and use
    // the fixed temperature in `strength`.
    double entropy_target = -1.0;

    // Bisection iterations for the trust-region / entropy search.
    int32_t bisection_iters = 24;
};

// Per-stage side inputs. Only the fields used by a configured stage are read
// (and validated), so unused pointers may be null.
struct StageContext {
    const float   * contrast_logits = nullptr; // Contrastive
    const float   * guidance_logits = nullptr; // Guidance
    const int32_t * banned_tokens   = nullptr; // TokenBan
    int32_t         n_banned       = 0;
    const int32_t * prompt_tokens   = nullptr; // BasinEscape
    int32_t         n_prompt       = 0;
    const int32_t * bridge_tokens   = nullptr; // BasinEscape
    const float   * bridge_weights = nullptr;
    int32_t         n_bridge       = 0;
};

struct Telemetry {
    double  entropy_before      = 0.0;
    double  entropy_after       = 0.0;
    double  kl_divergence       = 0.0; // output || input, total
    int32_t masked_inf_preserved = 1;   // 1 == every input -INF stayed -INF
    int32_t top_changed         = 0;
    int32_t n_stages_requested  = 0;
    int32_t n_stages_applied    = 0;
    int32_t n_stages_skipped    = 0;
    int32_t n_masked            = 0; // newly -INFINITY from masks/bans
    int32_t n_banned            = 0; // banned tokens that were finite
    int32_t basin_trap_detected = 0;
    int32_t support_size        = 0; // finite entries after the pipeline
};

struct ProcessResult {
    int32_t      status        = 0;
    std::string  typed_status  = "OK";
    Telemetry    telemetry;
    uint64_t     pipeline_digest = 0;
    std::string  receipt_sha256; // 64 lowercase hex chars
};

// Human-readable typed status for a return code.
const char * status_text(int32_t status);

// Validates stage count, kinds, duplicates and per-kind parameters.
// Returns 0, -2 (invalid/duplicate/unsupported stage) or -6 (bounds).
int32_t validate_stages(const std::vector<StageConfig> & stages);

// Order-dependent canonical digest of the stage list (FNV-1a 64 over the
// canonical little-endian encoding). Reordering stages changes the digest.
uint64_t pipeline_digest(const std::vector<StageConfig> & stages);

// Applies `stages` in declaration order to `logits` and writes to `out_logits`.
// `out_logits` may alias `logits`. On any failure the output buffer is left
// untouched. `out_result` is optional and receives telemetry plus the
// deterministic SHA-256 receipt on success and on validation failures.
//
// Returns 0 on success, or -1/-2/-3/-4/-5/-6/-7/-99 (see status_text).
int32_t process_logits(const std::vector<StageConfig> & stages,
                       const float                  * logits,
                       int32_t                        n_vocab,
                       const StageContext           & context,
                       float                        * out_logits,
                       ProcessResult                * out_result);

// Convenience owner for a validated stage list.
class LogitPipeline {
public:
    LogitPipeline() = default;
    explicit LogitPipeline(std::vector<StageConfig> stages);

    // Validates and replaces the stage list. Returns 0, -2 or -6.
    int32_t configure(std::vector<StageConfig> stages);

    int32_t process(const float * logits,
                    int32_t         n_vocab,
                    const StageContext & context,
                    float              * out_logits,
                    ProcessResult      * out_result) const;

    const std::vector<StageConfig> & stages() const noexcept { return stages_; }
    uint64_t digest() const noexcept { return digest_; }

private:
    std::vector<StageConfig> stages_;
    uint64_t                 digest_ = 0;
};

// Self-contained SHA-256 (deterministic receipts). Returns lowercase hex.
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

} // namespace logit_pipeline
} // namespace cyber_llama
