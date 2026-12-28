#pragma once

// -----------------------------------------------------------------------------
// Classical interference attention (cyber-llama, clean-room prototype, R117).
//
// Deterministic CPU attention/gating kernel inspired by wave-amplitude
// interference. For one query row and n keys each key contributes a complex
// amplitude
//     a_j = exp((s_j - s_max) / (2T)) * exp(i * theta_j),
// where s_j = q . k_j / sqrt(d) is the ordinary scaled dot-product score and
// theta_j is either phase_scale * s_j or a caller-supplied phase (radians).
// The coherent field A = sum_j a_j and the incoherent intensity I = sum_j
// |a_j|^2 define a visibility V = |A|^2 / I, clamped to [0, 1]. The Born
// weights |a_j|^2 / I are exactly the softmax control at temperature T, so the
// interference path is the control modulated by
//     factor_j = 1 + lambda * cos(theta_j - arg A),  lambda = gain * V.
// Keys aligned with the coherent phase are enhanced, anti-aligned keys are
// suppressed, and lambda = 0 (or V = 0) reproduces the control exactly.
//
// This is classical arithmetic on complex numbers: there is no quantum state,
// no quantum algorithm and no quantum speedup claim. "Superposition" here means
// a complex-valued weighted sum of classical scores; "interference" means the
// cosine cross term of that sum. The phase is an index/rotation, not a physical
// degree of freedom.
//
// Optional regularizers apply one explicit mirror step on the pre-regularizer
// normalized weights p_j:
//     q_j = p_j * exp(-energy_weight * (s_j - <s>))
//     w_j = q_j^(1 / (1 + entropy_weight))   (only when entropy_weight > 0)
// energy_weight shifts mass toward low scores; entropy_weight tempers the
// distribution toward uniform. This is a first-order regularized update, not
// an exact prox. top_k > 0 keeps the k largest final weights (ties by index)
// and renormalizes.
//
// Numeric policy: non-finite inputs fail closed with a typed status. Internal
// degeneracy (negative or non-finite modulation, non-positive partition) falls
// back to the matched softmax control when configured, otherwise reports
// Degenerate. Weights always sum to 1 within float rounding; no silent zeros.
//
// C++17 standard library only. No llama/ggml dependency.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace cyber_llama {
namespace interference {

// -----------------------------------------------------------------------------
// Status / limits
// -----------------------------------------------------------------------------

// Fail-closed status. Negative values are errors; Ok is 0.
enum class InterferenceStatus : int32_t {
    Ok                = 0,
    InvalidArgument   = -1, // null pointer, bad config, top_k > n
    NonFiniteInput    = -2, // NaN/Inf in query/key/value/phase
    EmptyInput        = -3, // zero keys or zero head dim
    Degenerate        = -4, // partition <= 0 / non-finite and no fallback
    DimensionTooLarge = -5, // exceeds a documented hard cap
};

// Stable reason string, e.g. "OK" or "NODATA:non-finite-input".
const char * interference_status_reason(InterferenceStatus status);

// Execution-class tag. Always the classical CPU tag for this module.
const char * interference_execution_class();

// Which weight path produced the returned distribution.
enum class InterferenceMode : uint8_t {
    Interference    = 0, // phase-modulated weights
    SoftmaxControl  = 1, // ordinary softmax dot-product control
    FallbackSoftmax = 2, // interference was degenerate, control used instead
};
const char * interference_mode_name(InterferenceMode mode);

// Hard caps bound memory and worst-case work. They are not model values.
constexpr uint32_t kMaxKeys             = 4096;
constexpr uint32_t kMaxHeadDim          = 256;
constexpr uint32_t kMaxTopK             = 64;
// Element cap for n*d rows handed to one call (16M floats = 64 MiB).
constexpr uint32_t kMaxAttentionElements = 16u * 1024u * 1024u;

// -----------------------------------------------------------------------------
// Configuration and inputs
// -----------------------------------------------------------------------------

struct InterferenceConfig {
    float temperature    = 1.0f;  // T > 0, finite
    float phase_scale    = 1.0f;  // radians per score unit (finite)
    float coherence_gain = 0.5f;  // lambda scale, >= 0 (values > 1 may fall back)
    float energy_weight  = 0.0f;  // >= 0, shifts mass toward low scores
    float entropy_weight = 0.0f;  // >= 0, flattens the distribution
    uint32_t top_k       = 0;     // 0 = dense, else 1..min(n, kMaxTopK)
    bool fallback_to_softmax = true; // on internal degeneracy use the control
};

// One attention row. `keys` and `values` are n*d row-major. `phases`, when
// non-null, supplies n absolute phases in radians (phase_scale is then unused);
// when null the phase is phase_scale * score.
struct AttentionRow {
    const float * query  = nullptr; // d
    const float * keys   = nullptr; // n*d
    const float * values = nullptr; // n*d (may be null for weight-only calls)
    const float * phases = nullptr; // optional n
    uint32_t n_keys      = 0;
    uint32_t dim         = 0;
};

// Deterministic telemetry for one call. Doubles are computed in double
// precision internally and reported unrounded; the receipt binds the exact
// values that the kernel produced.
struct AttentionTelemetry {
    InterferenceStatus status = InterferenceStatus::Ok;
    InterferenceMode   mode   = InterferenceMode::Interference;
    uint32_t keys         = 0;
    uint32_t dim          = 0;
    uint32_t top_k_kept   = 0;
    bool     fallback_triggered = false;
    // Coherence diagnostics of the amplitude field (control reports zeros).
    double coherent_energy   = 0.0; // |A|^2
    double incoherent_energy = 0.0; // sum |a_j|^2
    double visibility        = 0.0; // |A|^2 / I in [0, 1], 0 if undefined
    double mean_phase_cos    = 0.0; // Re(A) / |A|, 0 if undefined
    // Distribution diagnostics of the final weights.
    double entropy             = 0.0; // Shannon entropy, nats
    double normalized_entropy  = 0.0; // entropy / log(n), 0 for n = 1
    double expected_energy     = 0.0; // sum_j w_j * s_j
    double max_weight          = 0.0;
    double weight_sum          = 0.0;
    uint64_t receipt_fnv1a64   = 0;   // non-cryptographic receipt digest
};

// Canonical receipt line for the telemetry fields (fixed "%.17g" formatting;
// assumes the C locale).
std::string telemetry_receipt_line(const AttentionTelemetry & telemetry);

// SHA-256 of the canonical receipt line, lowercase hex.
std::string telemetry_receipt_sha256(const AttentionTelemetry & telemetry);

// Self-contained SHA-256 helper (lowercase hex) used by the receipt and
// exposed for independent verification against standard test vectors.
std::string receipt_sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// Kernels
// -----------------------------------------------------------------------------

// Ordinary softmax dot-product attention weights (the matched control).
// temperature must be > 0; top_k follows the same policy as the interference
// path. `out_weights` has n entries summing to 1.
InterferenceStatus softmax_weights(
        const AttentionRow & row, float temperature, uint32_t top_k,
        float * out_weights, AttentionTelemetry * telemetry);

// Ordinary softmax attention output: out[i] = sum_j w_j * values[j*d + i].
InterferenceStatus softmax_attention(
        const AttentionRow & row, float temperature, uint32_t top_k,
        float * out_values, AttentionTelemetry * telemetry);

// Phase-modulated interference weights. With coherence_gain = 0 and both
// regularizers at 0 this equals softmax_weights up to float rounding.
InterferenceStatus interference_weights(
        const AttentionRow & row, const InterferenceConfig & config,
        float * out_weights, AttentionTelemetry * telemetry);

// Phase-modulated interference attention output (weights applied to values).
InterferenceStatus interference_attention(
        const AttentionRow & row, const InterferenceConfig & config,
        float * out_values, AttentionTelemetry * telemetry);

} // namespace interference
} // namespace cyber_llama
