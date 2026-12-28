// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module looped_transformer; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

#include <cstdint>

namespace cyber_llama {
namespace loop {

enum class LoopMode : int32_t {
    OFF = 0,
    ANCHORED_BANACH_CORE = 1,
    // Mode 2 is a genuine two-evaluation-per-step explicit midpoint RK2
    // (Heun/RK2 midpoint family) integrator of the anchored residual ODE
    //     dh/ds = F(h) - h,      fixed point h* = F(h*),
    // with h_0 = h_anchor and per-pass bounded step
    //     s_p = pass_alpha(alpha_0, decay_gamma, p + 1) in [0.01, 1]:
    //   eval 1: F(h_p)            -> h_mid  = (1 - 0.5*s_p) h_p + 0.5*s_p F(h_p)
    //   eval 2: F(h_mid)          -> h_{p+1} = h_p + s_p (F(h_mid) - h_mid)
    // Optional norm_match applies the per-row clamped anchor RMS projection to
    // each core evaluation before the stage blend (pass >= 1 only; see
    // loop_norm_match_applies); with norm_match disabled the fixed point is
    // exactly h* = F(h*). Both evaluations execute the full core layer range per
    // pass (2 * n_loops core evaluations total).
    // Bounded anchor semantics: h_anchor is the initial condition h_0 only and
    // the optional clamped RMS reference; no per-pass convex reset toward the
    // anchor is applied (that would move the fixed point away from F(h*)).
    // Loop output contract: the hidden state returned by the loop is the
    // committing evaluation (loop_output_stage), i.e. F(h_mid) of the final
    // pass - never the post-update iterate. As alpha_p -> 0 the stage input
    // converges to h_anchor, so the returned output converges to F(h_anchor),
    // the baseline single-traversal core output.
    // Stage-1 input h_mid is a bounded convex blend with weight 0.5*s_p in
    // [0.005, 0.5], and the norm-match scale is clamped per row to [0.5, 2.0].
    HEUN_RK2_MIDPOINT = 2,
    // Source/numeric compatibility alias for the v7 mode value 2. It is now the
    // same true two-evaluation RK2 mode as HEUN_RK2_MIDPOINT.
    RK2_HEUN_MIDPOINT = HEUN_RK2_MIDPOINT,
    // Mode 3 (opt-in): accelerated fixed-point / heavy-ball (Nesterov-style
    // velocity) integrator of the same anchored residual fixed point
    //     r_k = F(h_k) - h_k,      fixed point h* = F(h*),
    // with h_0 = h_anchor, v_0 = 0 and one core evaluation per pass:
    //     s_k = pass_alpha(alpha_0, decay_gamma, k + 1) in [0.01, 1]
    //     mu  = clamp(decay_gamma, 0, 0.9)                (safe momentum bound)
    //     v_{k+1} = mu * v_k + s_k * r_k
    //     h_{k+1} = h_k + v_{k+1}
    // Optional norm_match applies the per-row clamped anchor RMS projection to
    // each core evaluation before the residual (pass >= 1 only; same policy as
    // modes 1/2). The velocity is projected onto the per-row trust region
    //     ||v_{k+1}|| <= 2 * (||h_k|| + ||F(h_k)||)
    // so a bounded F yields a bounded iterate. Classical CPU/GGML numeric
    // integration only: no quantum, physical or speedup claim.
    // Loop output contract: the returned hidden state is the committing
    // evaluation F(h_k) of the final pass (stage 0), not h_k + v_{k+1}; as
    // alpha_p -> 0 it converges to F(h_anchor), the baseline core output.
    // Persistent recurrent/conv/SSM state commits ONLY on the final pass, as
    // for ANCHORED_BANACH_CORE (stage is always 0; core_evaluations_per_step = 1
    // and total_core_evaluations = n_loops).
    ACCELERATED_FIXED_POINT = 3,
    // Mode 4 (opt-in): explicit classical Runge-Kutta 4 (RK4) integration of
    // the same anchored residual ODE
    //     dh/ds = F(h) - h,      fixed point h* = F(h*),
    // with h_0 = h_anchor and per-pass bounded step
    //     s_p = pass_alpha(alpha_0, decay_gamma, p + 1) in [0.01, 1]:
    //   k1 = F(h_p)             - h_p
    //   k2 = F(h_p + 0.5*s*k1)  - (h_p + 0.5*s*k1)
    //   k3 = F(h_p + 0.5*s*k2)  - (h_p + 0.5*s*k2)
    //   k4 = F(h_p + s*k3)      - (h_p + s*k3)
    //   h_{p+1} = h_p + (s/6) * (k1 + 2*k2 + 2*k3 + k4)
    // Optional norm_match applies the per-row clamped anchor RMS projection
    // to EVERY core evaluation before forming its residual (pass >= 1 only;
    // the same policy as modes 1/2/3); with norm_match disabled the fixed
    // point is exactly h* = F(h*). All four stages execute the full core layer
    // range per pass (core_evaluations_per_step = 4, total_core_evaluations =
    // 4 * n_loops for n_loops > 1). Each stage input is a bounded affine
    // combination of h_p and norm-matched evaluations with finite coefficients
    // for s in [0.01, 1], and the final linear weights are all non-negative
    // and sum to 1. Canonical CPU/GGML numeric integration only: no quantum,
    // physical or speedup claim.
    // Loop output contract: the returned hidden state is the committing
    // evaluation F(h4) of the final pass (stage 3), not the RK4 iterate
    // h + (s/6)(k1+2k2+2k3+k4); as alpha_p -> 0 it converges to F(h_anchor),
    // the baseline core output.
    // Persistent recurrent/conv/SSM state commits ONLY on the final pass's
    // final stage (pass == n_loops - 1 && stage == 3); intermediate stages are
    // read-only evaluations gated through commit_state/snapshot-restore.
    RK4_RESIDUAL = 4,
    // Mode 5 (opt-in, v2): ADAPTIVE_TRUST_REGION. One core evaluation per pass
    // with a derivative-free trust-region controller on the fixed-point
    // residual energy and an optional safeguarded Aitken delta^2 acceleration:
    //
    //   h_0 = h_anchor,  w_0 = s_1,  e_{-1} = +inf (no information)
    //   f_p = F_p(h_p),   r_p = f_p - h_p,   e_p = mean(r_p^2)   (per row)
    //   s_p = pass_alpha(alpha_0, decay_gamma, p + 1) in [0.01, 1]
    //   predicted reduction (linear model of F along r):
    //       pred_p = (2 w_p - w_p^2) * e_{p-1}
    //   observed/predicted ratio:
    //       rho_p  = (e_{p-1} - e_p) / (pred_p + eps)      (pass p >= 1)
    //   smooth trust update:
    //       w_{p+1} = clamp(w_p * clamp(0.5 + rho_p, 0.5, 1.5), w_min, s_{p+1})
    //   damped step:
    //       h_{p+1} = h_p + w_{p+1} r_p
    //   Aitken delta^2 (pass p >= 2, gated by g_p = clamp(rho_p, 0, 1)):
    //       d1 = h_{p-1} - h_{p-2},  d2 = h_p - h_{p-1}
    //       h* ~= h_{p-2} - d1^2 / (d2 - d1)  (componentwise, denominator
    //              lifted to |d2 - d1| >= min_denom with its own sign)
    //       c_p = min(1, kappa * s_p * rms(r_p) / rms(h* - h_p)) * (h* - h_p)
    //       h_{p+1} += g_p * max(0, cos(c_p, r_p)) * c_p
    //   (the cosine factor is the descent-alignment rollback: a backwards
    //   extrapolation is rejected, never trusted)
    // - Best-iterate rollback (pass >= 2, final pass only): the committing
    //   evaluation runs at h_best, the iterate with the lowest measured
    //   energy e = mean(r^2) seen so far, so the final pass is never evaluated
    //   at an iterate whose measured energy is worse than an earlier one.
    //
    // Invariants:
    // - F(h*) = h* is preserved: r_p = 0 and d1 = d2 = 0 give w r = 0 and a
    //   zero Aitken correction (the denominator is lifted, the numerator is
    //   exactly zero), so h_{p+1} = h_p bit-exactly.
    // - alpha -> 0 limit: w_{p+1} <= s_{p+1} <= alpha_0 * gamma^p -> 0 and the
    //   Aitken correction is capped by kappa * s_p * rms(r_p), so the iterate
    //   converges to h_anchor and the returned output to F(h_anchor).
    // - Bounded: w in [w_min, 1] and the correction is capped, so a bounded F
    //   yields a bounded iterate; a bad pass (rho < 0.5) only shrinks w.
    // - Loop output contract: the returned hidden state is the committing
    //   evaluation F(h_{n_loops-1}) of the final pass (stage 0), never the
    //   post-update iterate; persistent state commits only on the final pass.
    // Classical CPU/GGML numeric algorithm only: no quantum, physical or
    // speedup claim.
    ADAPTIVE_TRUST_REGION = 5,
};

enum class LoopConfigError : int32_t {
    OK = 0,
    INVALID_MODE = -2,
    MIXED_CORE_BOUNDS = -3,
    INVALID_CORE_BOUNDS = -4,
    UNSUPPORTED_ARCH = -5,
    INVALID_PARAMS = -6,
};

struct CoreBounds {
    int32_t start = 0;
    int32_t end = 0;
    bool valid = false;
};

struct LoopConfigValidation {
    LoopConfigError error = LoopConfigError::OK;
    CoreBounds bounds;
    bool ok() const noexcept { return error == LoopConfigError::OK; }
};

struct LoopConfig {
    LoopMode mode = LoopMode::OFF;
    int32_t n_loops = 1;       // clamped to [1, 8]
    int32_t core_start = -1;   // only core_start == core_end == -1 selects default 25%-75%
    int32_t core_end = -1;     // mixed explicit/default bounds or other negatives fail closed
    // Quality-safe dial: matched LFM2.5-1.2B NLL rows measured alpha 0.01 at
    // baseline parity and the previously shipped 0.35 worse than the unlooped
    // baseline for modes 2/3/4 (R413; descriptive only). The loop itself is
    // still OFF unless mode and n_loops are explicitly requested.
    float alpha_0 = 0.01f;     // clamped to [0.01f, 1.0f]
    float decay_gamma = 0.9f;  // clamped to [0.01f, 1.0f]
    // Per-row clamped RMS-match of core evaluations to the anchor, applied from
    // pass 1 onward (loop_norm_match_applies). Default OFF: matched LFM2 NLL
    // rows measured norm_match=1 worse than norm_match=0 for every integrator
    // mode (R401/R413); it rescales the baseline evaluation away from the
    // model's natural activation scale. Opt in explicitly when a calibration
    // says otherwise.
    bool norm_match = false;
    // Retained for configuration/ABI compatibility. It no longer removes
    // layers from a loop pass: every core layer evaluates on every pass and
    // only persistent state writes are commit-gated (hybrid_loop_eval_plan).
    // Both values produce identical graphs on hybrid models; the field is
    // reported but inert.
    bool hybrid_attn_only = true;
};

// Default Inkling-2-Mini 25%-75% split: [n_layer/4, 3*n_layer/4), selected ONLY
// when both core_start == -1 and core_end == -1. Any mixed explicit/default pair
// or negative sentinel other than -1 fails closed (valid == false).
// Validates 0 <= start < end <= n_layer and fails closed when n_layer < 4.
CoreBounds compute_core_bounds(int32_t n_layer, int32_t core_start, int32_t core_end) noexcept;

// Validates loop config fail-closed. Mode OFF skips the native-architecture check;
// any non-OFF mode on an unsupported architecture returns UNSUPPORTED_ARCH.
// Bounds are validated for all modes; both -1 selects the default split.
LoopConfigValidation validate_loop_config(
        int32_t mode,
        int32_t n_loops,
        int32_t core_start,
        int32_t core_end,
        float   alpha_0,
        float   decay_gamma,
        int32_t n_layer,
        bool    native_supported) noexcept;

const char * loop_config_error_reason(LoopConfigError err) noexcept;
const char * loop_mode_name(LoopMode mode) noexcept;

// Scalar reference for the graph RMS norm match:
//   scale = clamp(sqrt(mean(reference^2)+eps) / sqrt(mean(source^2)+eps), min_scale, max_scale)
// The llama graph applies the same formula per hidden row with ggml_sqr/mean/
// scale_bias/sqrt/div/clamp/repeat/mul, all Vulkan-native ggml ops.
// Returns 1.0f on null/short/non-finite inputs (identity, fail-closed).
float compute_rms_match_scale(
        const float * reference,
        const float * source,
        int64_t       n,
        float         eps,
        float         min_scale,
        float         max_scale) noexcept;

// Deterministic ACT-style per-token depth router in [clamped min_loops, clamped max_loops].
// Returns min_loops on confident/low-entropy tokens (H < 0.8 && margin > 0.45 && flatness < 0.25)
// and escalates smoothly toward max_loops on high-entropy, low-margin, or high-flatness tokens.
// Fails closed to clamped min_loops on NaN/Inf inputs.
int32_t decide_adaptive_depth(
        double prev_entropy,
        double prev_flatness,
        double prev_margin,
        int32_t min_loops,
        int32_t max_loops) noexcept;

// Returns alpha_0 * pow(decay_gamma, max(0, pass_idx - 1)) clamped to [0.01f, 1.0f].
float pass_alpha(float alpha_0, float decay_gamma, int32_t pass_idx) noexcept;

// Number of core evaluations performed per loop step:
//   OFF -> 0, ANCHORED_BANACH_CORE -> 1, HEUN_RK2_MIDPOINT -> 2,
//   ACCELERATED_FIXED_POINT -> 1, RK4_RESIDUAL -> 4,
//   ADAPTIVE_TRUST_REGION -> 1, unknown -> 0.
int32_t core_evaluations_per_step(int32_t mode) noexcept;

// Total core evaluations performed by a single graph pass for the configured
// loop mode/loops. OFF or n_loops <= 1 is the ordinary single core traversal
// (1); ANCHORED_BANACH_CORE, ACCELERATED_FIXED_POINT and ADAPTIVE_TRUST_REGION
// are n_loops; HEUN_RK2_MIDPOINT is 2 * n_loops; RK4_RESIDUAL is 4 * n_loops.
uint64_t total_core_evaluations(int32_t mode, int32_t n_loops) noexcept;

// Index of the core evaluation whose hidden state is returned by the loop as
// its output. It is exactly the committing evaluation, so the returned hidden
// state and the persisted recurrent/conv/SSM state always come from the same
// evaluation:
//   OFF -> 0, ANCHORED_BANACH_CORE -> 0, HEUN_RK2_MIDPOINT -> 1,
//   ACCELERATED_FIXED_POINT -> 0, RK4_RESIDUAL -> 3,
//   ADAPTIVE_TRUST_REGION -> 0, unknown -> 0.
// The output is an evaluation of F, never the post-update iterate, so as
// alpha_p -> 0 it converges to F(h_anchor) (the baseline core output) and a
// fixed point h* = F(h*) is preserved exactly.
int32_t loop_output_stage(int32_t mode) noexcept;

// Whether the optional anchor RMS norm-match correction applies on a pass.
// It applies only from pass 1 onward: pass 0 is the baseline evaluation of the
// anchor and is never rescaled. Equivalent to pass > 0.
bool loop_norm_match_applies(int32_t pass) noexcept;

// Linear weights for one mode-2 explicit midpoint RK2 step with clamped
// step size s = clamp(alpha_p, 0.01, 1.0):
//   h_mid  = (1 - 0.5*s) * h_n + (0.5*s) * eval1
//   h_next = h_n + s * (eval2 - h_mid)
//          = (1 - s + 0.5*s^2) * h_n + (-0.5*s^2) * eval1 + s * eval2
// The stage-1 blend weights are bounded convex weights in [0, 1]; the final
// update coefficients are bounded in [-0.5, 1] for s in [0.01, 1].
struct HeunRk2StepWeights {
    float s = 0.01f;
    float mid_weight_h = 1.0f;
    float mid_weight_eval1 = 0.0f;
    float out_weight_h = 1.0f;
    float out_weight_eval1 = 0.0f;
    float out_weight_eval2 = 0.0f;
};

HeunRk2StepWeights heun_rk2_midpoint_weights(float alpha_p) noexcept;

// Scalar reference for one mode-2 step (eval1 = F(h_n), eval2 = F(h_mid),
// already RMS-matched when norm_match is enabled). Fails closed to h_n on
// non-finite inputs. A fixed point eval1 == eval2 == h_n is preserved exactly.
float heun_rk2_midpoint_update(
        float h_n,
        float eval1,
        float eval2,
        float alpha_p) noexcept;

// ---------------------------------------------------------------------------
// Mode 4 explicit RK4 residual step (RK4_RESIDUAL)
// ---------------------------------------------------------------------------

// Number of RK4 stages / core evaluations per pass and index of the final
// (committing) stage.
constexpr int32_t kRk4Stages = 4;
constexpr int32_t kRk4FinalStage = kRk4Stages - 1;

// Linear weights for one mode-4 explicit RK4 step with clamped step size
// s = clamp(alpha_p, 0.01, 1.0):
//   stage inputs: h2 = h + 0.5*s*k1, h3 = h + 0.5*s*k2, h4 = h + s*k3
//   quadrature:   k_weight1 = s/6, k_weight2 = s/3, k_weight3 = s/3,
//                 k_weight4 = s/6
//   final linear form:
//     h_next = out_weight_h * h
//            + out_weight_eval1 * eval1 + out_weight_eval2 * eval2
//            + out_weight_eval3 * eval3 + out_weight_eval4 * eval4
// For s in [0.01, 1] all out_weight_* are finite, non-negative, sum to 1;
// out_weight_h in [0.375, 1] and out_weight_eval1..4 in [0, 0.25].
// stage3/stage4 weights express the affine stage inputs in terms of h and the
// already-evaluated (and norm-matched) F evaluations; their coefficients are
// bounded in [-0.5, 1] for s in [0.01, 1].
struct Rk4ResidualStepWeights {
    float s = 0.01f;
    float k_weight1 = 0.0f; // s / 6
    float k_weight2 = 0.0f; // s / 3
    float k_weight3 = 0.0f; // s / 3
    float k_weight4 = 0.0f; // s / 6
    float out_weight_h = 1.0f;
    float out_weight_eval1 = 0.0f;
    float out_weight_eval2 = 0.0f;
    float out_weight_eval3 = 0.0f;
    float out_weight_eval4 = 0.0f;
    float stage3_weight_h = 1.0f;
    float stage3_weight_eval1 = 0.0f;
    float stage3_weight_eval2 = 0.0f;
    float stage4_weight_h = 1.0f;
    float stage4_weight_eval1 = 0.0f;
    float stage4_weight_eval2 = 0.0f;
    float stage4_weight_eval3 = 0.0f;
};

Rk4ResidualStepWeights rk4_residual_weights(float alpha_p) noexcept;

// Scalar reference for one mode-4 RK4 residual step. eval1..eval4 are the
// (already RMS-matched when norm_match is enabled) evaluations of F at
// h, h2, h3, h4 respectively. Stage states and residuals are formed exactly as
// above in double precision and the result is checked to be a finite float.
// Fails closed to h_n on any non-finite input, intermediate, or result
// (including float overflow). A fixed point eval1 == eval2 == eval3 == eval4
// == h_n is preserved bit-exactly (subject to finite h_n).
float rk4_residual_update(
        float h_n,
        float eval1,
        float eval2,
        float eval3,
        float eval4,
        float alpha_p) noexcept;

// ---------------------------------------------------------------------------
// Final-pass-only recurrent/conv/SSM state commit (INV-42-3, REQ-42-03)
// ---------------------------------------------------------------------------

enum class LoopStateStatus : int32_t {
    OK = 0,
    INVALID_ARGS = -1,
    NON_FINITE_STATE = -2,
    KV_BUDGET_EXCEEDED = -3,
};

// Typed status reason. Never returns a bare assertion: NODATA/RED prefixes are
// explicit so callers cannot mistake absence of evidence for a pass.
const char * loop_state_status_reason(LoopStateStatus status) noexcept;

// One core evaluation of the looped transformer. `stage` is 0 for the first
// evaluation of a pass, 1 for the Heun/RK2 midpoint evaluation, and 0..3 for
// the four RK4 stages.
struct LoopCommitStep {
    int32_t pass = 0;
    int32_t stage = 0;
    bool    final_pass = true;
    bool    commit_state = true;
};

// Commit decision for one core evaluation. Persistent recurrent/conv/SSM state
// is written ONLY on the final pass:
//   mode 1 (ANCHORED_BANACH_CORE): pass == n_loops-1
//   mode 2 (HEUN_RK2_MIDPOINT):    pass == n_loops-1 && stage == 1
//   mode 3 (ACCELERATED_FIXED_POINT): pass == n_loops-1 (stage is always 0)
//   mode 4 (RK4_RESIDUAL):         pass == n_loops-1 && stage == 3
//   mode 5 (ADAPTIVE_TRUST_REGION): pass == n_loops-1 (stage is always 0)
//   OFF / n_loops <= 1:           single ordinary traversal -> true
// Invalid mode fails closed (false). n_loops is clamped to [1, 8].
bool loop_should_commit_state(int32_t mode, int32_t n_loops, int32_t pass, int32_t stage) noexcept;

// Deterministic commit plan with total_core_evaluations(mode, n_loops) steps.
// Returns the number of steps written, or 0 on invalid arguments / short buffer.
int32_t loop_commit_plan(int32_t mode, int32_t n_loops, LoopCommitStep * out, int32_t max_out) noexcept;

// Per core-layer participation plan for one loop evaluation of a hybrid model
// (LFM2 ShortConv + attention, Nemotron-H Mamba2 + attention, ...).
//
// Computation is NEVER suppressed: `evaluate` is true for every core layer on
// every evaluation, so every pass iterates the same map F and the fixed point
// remains h* = F(h*). Only persistent recurrent/conv/SSM state writes are
// gated to the committing evaluation:
//     write_state == loop_should_commit_state(mode, n_loops, pass, stage)
// `hybrid_attn_only` and `is_recurrent_layer` are accepted for configuration
// compatibility and reporting; they do not remove a layer from a pass.
//
// Regression note: skipping recurrent layers after pass 0 under
// hybrid_attn_only made the iterated map pass-dependent (attention-only after
// pass 0), which moved the hidden state off the model manifold and collapsed
// next-token likelihood even in the alpha -> 0 limit (measured: mean NLL 7.66
// vs 1.09 baseline on the R401 window-0 probe). State safety is provided by
// the commit gate, not by skipping computation.
struct HybridLoopEvalPlan {
    bool evaluate = true;
    bool write_state = true;
};

HybridLoopEvalPlan hybrid_loop_eval_plan(
        bool    hybrid_attn_only,
        bool    is_recurrent_layer,
        int32_t mode,
        int32_t n_loops,
        int32_t pass,
        int32_t stage) noexcept;

// Shadow-state commit simulation for a rolling ShortConv-style recurrent buffer.
// `initial_state` and every evaluation token vector have `state_len` floats.
// Intermediate evaluations read the SAME initial state (read-only shadow); only
// the final evaluation is committed. A rolling shift is defined as
//   shift(state, tok)[0] = tok[0], shift(state, tok)[i] = state[i-1] (i > 0)
// On success: committed_out == shift(initial_state, eval_tokens[n_evals-1]) and
// shadow_out[e] == shift(initial_state, eval_tokens[e]) for every e (optional).
// Fails closed without writing outputs on null/short arguments or NaN/Inf.
LoopStateStatus simulate_shadow_state_commit(
        const float * initial_state,
        const float * eval_tokens,   // [n_evals][state_len]
        int32_t       n_evals,
        int32_t       state_len,
        float       * committed_out, // [state_len]
        float       * shadow_out) noexcept; // [n_evals][state_len], may be null

// ---------------------------------------------------------------------------
// Mode 3 accelerated fixed-point scalar reference (ACCELERATED_FIXED_POINT)
// ---------------------------------------------------------------------------

// Hard momentum bound. momentum is derived from the existing decay_gamma
// config field (no ABI change) and clamped to [0, kMaxAcceleratedMomentum].
constexpr float kMaxAcceleratedMomentum = 0.9f;

// Per-row velocity trust region as a multiple of (rms(h_k) + rms(F(h_k))).
constexpr float kAcceleratedMaxVelocityRatio = 2.0f;

// clamp(decay_gamma, 0, 0.9); non-finite -> 0.
float accelerated_momentum(float decay_gamma) noexcept;

// One element of the mode-3 update without row projection:
//     v_next = mu * v + alpha_p * (eval - h)
//     h_next = h + v_next
// alpha_p is clamped to [0.01, 1] (non-finite/<=0 -> 0.01) and mu to
// [0, kMaxAcceleratedMomentum] via accelerated_momentum().
// max_velocity > 0 clamps v_next to [-max_velocity, max_velocity].
// Fails closed on non-finite state input or result: resets to (anchor, 0) when
// the anchor is finite, else to (h, 0) when h is finite, else to (0, 0), and
// sets reset = true. A fixed point (eval == h, v == 0) is preserved exactly.
struct AcceleratedFixedPointStep {
    float h_next = 0.0f;
    float v_next = 0.0f;
    bool  reset  = false;
};

AcceleratedFixedPointStep accelerated_fixed_point_update(
        float h,
        float v,
        float eval,
        float alpha_p,
        float momentum,
        float anchor,
        float max_velocity) noexcept;

// Typed scalar mode-4 guard mirroring the row reference fail-closed contract:
// on non-finite h/eval or a non-finite/overflowing stage result it resets to
// (anchor if finite, else h if finite, else 0), sets reset=true and returns
// status NON_FINITE_STATE. alpha_p is clamped via rk4_residual_weights()
// (non-finite/<=0 -> 0.01) and never poisons a finite step. anchor is only a
// reset fallback and is never arithmetic input. A fixed point is preserved
// bit-exactly with status OK and reset=false.
struct Rk4ResidualScalarStep {
    float h_next = 0.0f;
    bool  reset  = false;
    LoopStateStatus status = LoopStateStatus::OK;
};

Rk4ResidualScalarStep rk4_residual_scalar_update(
        float h,
        float anchor,
        float eval1,
        float eval2,
        float eval3,
        float eval4,
        float alpha_p) noexcept;

// Row-wise scalar reference for one mode-3 pass over n elements, mirroring the
// graph implementation:
//   1. optional norm match: eval' = eval * clamp(rms(anchor)/rms(eval), min, max)
//   2. residual r = eval' - h
//   3. velocity v' = mu * v + alpha_p * r          (mu in [0, 0.9])
//   4. trust region: v' *= clamp(max_velocity_ratio *
//          (rms(h) + rms(eval')) / rms(v'), 0, 1)
//   5. h' = h + v'
// Every RMS is sqrt(mean(x^2) + eps) with eps > 0 (invalid eps -> 1e-6).
// Config values fail closed locally: alpha_p -> [0.01, 1], momentum ->
// accelerated_momentum(), max_velocity_ratio -> kAcceleratedMaxVelocityRatio.
// Returns INVALID_ARGS on null/short input, NON_FINITE_STATE on non-finite
// state input or result (h_out is reset to the anchor when finite, v_out = 0),
// and OK otherwise. Never writes a NaN/Inf to h_out/v_out on a reset.
LoopStateStatus accelerated_fixed_point_step(
        const float * anchor,
        const float * h,
        const float * v,
        const float * eval,
        int64_t       n,
        float         alpha_p,
        float         momentum,
        bool          norm_match,
        float         eps,
        float         min_scale,
        float         max_scale,
        float         max_velocity_ratio,
        float       * h_out,
        float       * v_out) noexcept;

// ---------------------------------------------------------------------------
// Mode 5 adaptive trust region (v2)
// ---------------------------------------------------------------------------

// Hard bounds for the v2 controller. The trust weight is always in
// [kV2MinWeight, base step] with base step = pass_alpha(...) in [0.01, 1], so
// the alpha -> 0 limit of the pass schedule is preserved.
constexpr float kV2MinWeight      = 0.001f;
constexpr float kV2DefaultWeightMin = 0.01f;
constexpr float kV2DefaultKappa    = 1.0f;  // Aitken cap in units of s_p * rms(r)
constexpr float kV2MaxKappa        = 4.0f;
constexpr float kV2DefaultEps      = 1e-12f;
constexpr float kV2MinDenom        = 1e-6f;

// One trust-region decision for a per-row residual energy sequence.
//   pred = (2 w - w^2) * e_prev      (>= 0 for w in [0, 1])
//   rho  = (e_prev - e_cur) / (pred + eps)
//   w'   = clamp(w * clamp(0.5 + rho, 0.5, 1.5), w_min, base_step)
// No information (e_prev non-finite or <= 0) accepts the step with rho = 1.
// Every non-finite input or result fails closed to w' = w_min and reset=true.
struct TrustRegionStep {
    float weight = 0.0f;    // next weight w' in [w_min, base_step]
    float rho = 0.0f;       // observed / predicted reduction ratio
    float predicted = 0.0f; // predicted energy reduction
    float gate = 0.0f;      // clamp(rho, 0, 1): Aitken rollback gate
    bool  reset = false;
};

TrustRegionStep trust_region_step(
        float e_prev,
        float e_cur,
        float weight,
        float base_step,
        float w_min,
        float eps = kV2DefaultEps) noexcept;

// Safeguarded Aitken delta^2 extrapolation for one scalar coordinate.
//   d1 = h_prev1 - h_prev2, d2 = h_cur - h_prev1
//   denom = d2 - d1, lifted to |denom| >= min_denom keeping its sign
//   h* = h_prev2 - d1^2 / denom_lifted
//   correction = clamp(h* - h_cur, -max_correction, +max_correction)
// A fixed point (all three equal) yields exactly zero correction. Non-finite
// inputs or a non-finite result fail closed to correction = 0, reset = true.
struct AitkenDelta2Step {
    float extrapolated = 0.0f;
    float correction = 0.0f;
    float denominator = 0.0f; // lifted denominator actually used
    bool  clamped = false;
    bool  reset = false;
};

AitkenDelta2Step aitken_delta2_step(
        float h_prev2,
        float h_prev1,
        float h_cur,
        float max_correction,
        float min_denom = kV2MinDenom) noexcept;

// Best-so-far divergence rollback blend for the final committing pass.
// Returns 1.0 when the current per-row residual energy is strictly lower than
// the best energy seen so far (e_best - e_cur > 0), else 0.0. A non-finite
// e_cur never selects, and e_best = +inf (first observation) selects any
// finite e_cur. The graph uses this as a per-row mask to choose the input of
// the final pass:
//   h_final_in = h_best + blend * (h_cur - h_best)
//   e_best'    = e_best + blend * (e_cur - e_best)
// so the committing evaluation runs at an iterate whose measured energy is no
// worse than any earlier one, while the output stays exactly F(h_final_in).
float best_iterate_blend(float e_best, float e_cur) noexcept;

// Row-wise scalar reference for one mode-5 pass over n elements, mirroring the
// llama-graph implementation:
//   1. optional norm match: eval' = eval * clamp(rms(anchor)/rms(eval), min, max)
//   2. r = eval' - h; e_cur = mean(r^2) (sqrt(mean(r^2)+eps) for RMS terms)
//   3. trust_region_step(e_prev, e_cur, *weight_io, base_step, w_min)
//   4. h_trust = h + w' r
//   5. if use_aitken: Aitken correction from (h_prev2, h_prev1, h) capped by
//      kappa * base_step * rms(r), gated by clamp(rho, 0, 1) and by the
//      descent-alignment cosine max(0, cos(correction, r))
//   6. h_out = h_trust + gated correction
// *e_prev_io is updated to e_cur and *weight_io to w'. base_step is clamped to
// [0.01, 1]; w_min to [kV2MinWeight, 0.5]; kappa to [0, kV2MaxKappa].
// Returns INVALID_ARGS on null/short input, NON_FINITE_STATE on non-finite
// state input or result (h_out is then reset to the anchor when finite, else
// to h when finite, else 0; *weight_io = w_min), and OK otherwise. A vec of
// the outputs (e_cur * rho * gate) is written when the optional pointers are
// non-null. A fixed point h = F(h) is preserved exactly.
LoopStateStatus trust_region_pass_row(
        const float * anchor,
        const float * h_prev2,
        const float * h_prev1,
        const float * h,
        const float * eval,
        int64_t       n,
        float *       e_prev_io,
        float *       weight_io,
        float         base_step,
        float         w_min,
        float         kappa,
        bool          use_trust,
        bool          use_aitken,
        bool          norm_match,
        float         eps,
        float         min_scale,
        float         max_scale,
        float *       h_out,
        float *       e_cur_out = nullptr,
        float *       rho_out = nullptr,
        float *       gate_out = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Bounded loop KV memory telemetry (INV-42-4, REQ-42-04)
// ---------------------------------------------------------------------------

// Default hard ratio: kv_bytes_looped / kv_bytes_base <= 1.25 (KG-42-3).
constexpr double kLoopKvMaxRatio = 1.25;

struct LoopKvBudget {
    uint64_t        kv_bytes_base = 0;
    uint64_t        kv_bytes_looped = 0;
    double          ratio = 1.0;
    double          max_ratio = kLoopKvMaxRatio;
    bool            within_budget = true;
    LoopStateStatus status = LoopStateStatus::OK;
    const char *    reason = "OK";
};

// ratio = looped / base (base == looped == 0 -> 1.0; base == 0 && looped > 0
// -> exceeded). within_budget iff ratio <= max_ratio (inclusive boundary).
LoopKvBudget evaluate_loop_kv_budget(
        uint64_t kv_bytes_base,
        uint64_t kv_bytes_looped,
        double   max_ratio = kLoopKvMaxRatio) noexcept;

// Modelled looped KV bytes for a sharing policy:
//   shared   (MELT/Loop-Behind style): looped == base  (O(1) depth overhead)
//   unshared (fake K x looping):       looped == base * clamped(n_loops)
uint64_t modelled_looped_kv_bytes(uint64_t kv_bytes_base, int32_t n_loops, bool kv_shared) noexcept;

// ---------------------------------------------------------------------------
// Norm-matched anchored blend (REQ-42-02)
// ---------------------------------------------------------------------------

// Optional anchor RMS/L2 norm-match correction applied before the anchored
// Banach/Heun convex blend:
//   src' = src * clamp(rms(anchor) / rms(src), min_scale, max_scale)  (norm_match)
//   out  = (1 - alpha) * anchor + alpha * src'
// alpha is clamped to [0, 1]. Fails closed on non-finite input: returns
// NON_FINITE_STATE and copies src to out (no correction, no NaN propagation).
LoopStateStatus norm_matched_blend(
        const float * anchor,
        const float * src,
        int64_t       n,
        float         alpha,
        bool          norm_match,
        float         eps,
        float         min_scale,
        float         max_scale,
        float       * out) noexcept;

// ---------------------------------------------------------------------------
// v3 output selection (ensemble / energy fallback)
// ---------------------------------------------------------------------------

// Row energy e = mean(x_i^2) over n elements, computed in double precision.
// Returns 0 on null/short input (fail closed, never NaN).
float loop_row_energy(const float * x, int64_t n) noexcept;

// Energy-fallback gate used to select between the first committing
// evaluation and a later candidate: returns 1 iff e_candidate is strictly
// lower than e_reference, else 0. Non-finite inputs return 0 (keep the
// reference), so the selector can never be steered by a NaN/Inf energy.
float loop_energy_fallback_gate(float e_reference, float e_candidate) noexcept;

// DoLa-on-Loops cross-pass contrastive mobilization:
// - Adaptive plausibility mask: p_deep >= plausibility_alpha * max(p_deep)
// - Bounded contrast: z_deep + s * (z_deep - z_shallow) on plausible finite entries
// - 24-iteration KL bisection enforcing KL(p_after || p_deep) <= kl_max
// - Preserves -inf masks untouched and never introduces NaN/Inf
// Returns 0 on success, negative on invalid/non-finite inputs or allocation failure.
int32_t sample_loop_contrast(
        const float * logits_deep,
        const float * logits_shallow,
        int32_t n_vocab,
        double contrast_beta,
        double plausibility_alpha,
        double kl_max,
        float * out_logits,
        double * out_kl,
        double * out_entropy_after,
        int32_t * out_top_changed) noexcept;

} // namespace loop
} // namespace cyber_llama
