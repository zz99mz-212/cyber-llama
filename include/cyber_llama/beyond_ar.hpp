// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module beyond_ar; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyber_llama {
namespace beyond_ar {

// O(n) n-gram suffix matcher over prompt + generated token history.
// Proposes up to K in [2..8] continuation tokens by matching the longest suffix
// length n in [min_ngram..max_ngram], breaking ties deterministically toward
// the most recent prior occurrence.
class PromptLookupDrafter {
public:
    struct Config {
        int32_t min_ngram = 2;
        int32_t max_ngram = 5;
        int32_t max_draft = 8; // clamped to [2, 8]
    };

    PromptLookupDrafter();
    explicit PromptLookupDrafter(const Config & cfg);

    const Config & config() const noexcept { return cfg_; }

    // Writes up to min(config().max_draft, out_cap, available_continuation)
    // proposed next tokens into out_draft. Returns the number of drafted tokens,
    // or 0 if no suffix match exists or arguments are invalid.
    int32_t propose(
            const llama_token * history,
            int32_t             n_history,
            llama_token       * out_draft,
            int32_t             out_cap) const;

private:
    Config cfg_;
};

// Exact greedy autoregressive speculative verification in a single llama_decode
// dispatch.
//
// Contract:
//   - draft_tokens[0] is the committed seed/anchor token decoded at pos_start.
//   - draft_tokens[1..n_draft-1] are verified against argmax(logits_after(i))
//     for i = 0..n_draft-2 in order.
//   - On the first mismatch at transition i, verification stops immediately and
//     *out_bonus_token receives argmax(logits_after(i)).
//   - If all n_draft-1 transitions match (or n_draft == 1), *out_bonus_token
//     receives argmax(logits_after(n_draft-1)).
//   - out_accepted_tokens must have capacity for at least n_draft - 1 tokens.
//   - Scans evaluated logits for NaN/Inf and fails closed with -6.
//
// Append-only KV invariant:
//   - Never removes or truncates sequence KV entries. Callers requiring
//     rollback after a mismatch should pass a scratch seq_id forked from a
//     clean shadow sequence via llama_memory_seq_cp().
//
// Returns 0 on success, negative on invalid arguments, non-finite logits, or
// decode failure.
int32_t speculative_verify_step(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        llama_pos              pos_start,
        const llama_token    * draft_tokens,
        int32_t                n_draft,
        llama_token          * out_accepted_tokens,
        int32_t              * out_n_accepted,
        llama_token          * out_bonus_token);

// Lockstep parallel tree search over shared-prefix KV forks.
//
// Parameters:
//   - n_branches in [1..8], depth in [0..16], prefix_len >= 0.
//   - depth == 0 or n_branches == 1 serves as the matched flat baseline
//     (n_branches == 1 evaluates directly on root_seq without forking).
//   - For n_branches > 1, child sequences are root_seq + 1 .. root_seq + n_branches.
//     If any child collides or exceeds llama_n_seq_max(ctx), fails closed with -3.
//   - When prefix_len > 0 and n_branches > 1, forks [0, prefix_len) via
//     cyber_llama_fork_shared_prefix() (fail-closed if kv_unified is false).
//   - Each branch b is scored deterministically as:
//       mean_logprob + 0.15 * mean_wiener_flatness - 0.25 * repetition_ratio
//     with ties broken toward the lowest branch index.
//
// Optional outputs (may be nullptr):
//   - out_branch_scores: length >= n_branches
//   - out_best_tokens:   length >= depth
//   - out_n_best_tokens: receives depth (0 when depth == 0)
//
// Append-only KV invariant: never removes or truncates sequence KV entries.
// Returns 0 on success, negative on error.
int32_t parallel_tree_search(
        struct llama_context * ctx,
        llama_seq_id           root_seq,
        llama_pos              prefix_len,
        const llama_token    * branch_roots,
        int32_t                n_branches,
        int32_t                depth,
        int32_t              * out_best_branch,
        double               * out_branch_scores,
        llama_token          * out_best_tokens,
        int32_t              * out_n_best_tokens);

// Damped Banach fixed-point latent steering loop via llama_set_adapter_cvec().
//
// Contract:
//   - max_steps == 0 is the exact no-op matched control (writes rho = 0.0,
//     steps_taken = 0, does not touch the active control vector, returns 0).
//   - Validates len > 0, n_embd > 0, len % n_embd == 0, n_embd == model n_embd,
//     0 <= il_start <= il_end < n_layer, max_steps in [0..4], finite target_rms > 0,
//     and finite init_delta elements.
//   - Calibrates the working delta RMS into [0.85, 1.15] * target_rms and runs
//     up to max_steps damped fixed-point updates tracking contraction ratio rho.
//   - An RAII guard unconditionally clears the active control vector on exit
//     whenever max_steps > 0.
//
// Returns 0 on success, negative on invalid arguments or backend failure.
int32_t latent_think_loop(
        struct llama_context * ctx,
        const float          * init_delta,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end,
        int32_t                max_steps,
        double                 target_rms,
        double               * out_contraction_rho,
        int32_t              * out_steps_taken);

// Pure numerical KL-budgeted basin escape (no context required).
//
// Validates logits (allowing -INFINITY masked logits, which are left untouched)
// and non-negative finite echo_penalty, bridge_gain, and kl_budget_nats.
// Computes max-shifted stable softmax p_before, Shannon entropy H_before,
// radix-2 FFT Wiener spectral flatness F over sorted top-K (capped 256,
// zero-padded to power of 2) finite logits, and prompt-echo mass M_echo.
//
// Detects a basin trap if: H_before < 1.2 || M_echo > 0.72 || F < 0.08.
// Forms candidate perturbation delta[v]:
//   - -clamp(echo_penalty, 0.0, 4.0) on prompt_tokens (when trap detected)
//   - +min(2.5, clamp(bridge_gain, 0.0, 2.5) * clamp(weight, 0.0, 1.0)) on bridge_tokens
// Binary-searches damping alpha in [0.0, 1.0] (24 iterations) so that
//   KL(p(logits + alpha * delta) || p_before) <= kl_budget_nats.
// If kl_budget_nats == 0.0, alpha = 0.0 and logits are left bit-identical.
//
// Returns 0 on success, negative on invalid or non-finite inputs.
int32_t sample_basin_escape_v2(
        float             * logits,
        int32_t             n_vocab,
        const llama_token * prompt_tokens,
        int32_t             n_prompt,
        const llama_token * bridge_tokens,
        const float       * bridge_weights,
        int32_t             n_bridge,
        double              echo_penalty,
        double              bridge_gain,
        double              kl_budget_nats,
        double            * out_entropy_before,
        double            * out_entropy_after,
        double            * out_wiener_flatness,
        double            * out_kl_divergence,
        int32_t           * out_basin_trap_detected);

// v6: Pure numerical contrastive decoding & full-weight mobilization with
// adaptive plausibility masking, optional token bans, and exact KL trust-region
// damping over surviving finite unbanned support.
//
// Contract:
//   - Validates logits_main != nullptr, logits_basin != nullptr, n_vocab > 0,
//     n_banned >= 0 (banned_tokens != nullptr when n_banned > 0), finite
//     contrast_lambda >= 0, 0 <= plausibility_alpha <= 1, finite
//     kl_budget_nats >= 0, and non-NaN/+inf logits (-INFINITY allowed).
//   - Fails closed with -4 if banning leaves zero finite unbanned support.
//   - Forms delta[v] = clamp(contrast_lambda, 0.0, 3.0) * (logits_main[v] - logits_basin[v])
//     for surviving finite tokens with finite basin logit and
//     p_main[v] >= plausibility_alpha * max(p_main).
//   - Binary-searches damping gamma in [0.0, 1.0] (24 iterations) so exact
//     KL(p_after || p_main_surviving) <= kl_budget_nats.
//
// Returns 0 on success, negative on invalid/non-finite inputs or empty support.
int32_t sample_contrastive_mobilize(
        float             * logits_main,
        const float       * logits_basin,
        int32_t             n_vocab,
        const llama_token * banned_tokens,
        int32_t             n_banned,
        double              contrast_lambda,
        double              plausibility_alpha,
        double              kl_budget_nats,
        double            * out_kl_divergence,
        double            * out_entropy_after,
        int32_t           * out_masked_count);

// v6: AIMD-adaptive speculative decoding step built over PromptLookupDrafter
// and speculative_verify_step.
//
// Contract:
//   - Validates ctx, history (when n_history > 0), io_adaptive_k, out_tokens,
//     out_n_emitted, 1 <= max_draft_k <= 16, 0 <= seq_id < n_seq_max,
//     pos_start >= 0, n_history >= 0.
//   - Clamps k = clamp(*io_adaptive_k, 1, max_draft_k).
//   - If k <= 1 or drafter returns 0 matches, executes a clean 1-token AR decode
//     (when n_history > 0), emitting 1 argmax bonus token with drafted=0, accepted=0.
//   - Otherwise verifies [history[n_history-1], drafted_0..] via
//     speculative_verify_step, emits accepted + bonus tokens, and updates
//     *io_adaptive_k via AIMD (>= 50% acceptance -> min(max_draft_k, k + 1),
//     else max(1, k / 2)).
//
// Append-only KV invariant: never removes or truncates sequence KV entries.
// Returns 0 on success, negative on invalid arguments or decode failure.
int32_t adaptive_speculative_step(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        llama_pos              pos_start,
        const llama_token    * history,
        int32_t                n_history,
        int32_t                max_draft_k,
        int32_t              * io_adaptive_k,
        llama_token          * out_tokens,
        int32_t              * out_n_emitted,
        int32_t              * out_n_drafted,
        int32_t              * out_n_accepted);

// v6: Gram-Schmidt orthogonalized control-vector steering via
// llama_set_adapter_cvec().
//
// Contract:
//   - Passing specialist_vec == nullptr clears the active control vector and returns 0.
//   - Otherwise validates base_hidden != nullptr, len > 0, n_embd > 0,
//     len % n_embd == 0, n_embd == model n_embd, 0 <= il_start <= il_end < n_layer,
//     finite max_norm_ratio >= 0, and finite inputs.
//   - For each n_embd slice, projects v_perp orthogonal to h via double-precision
//     Gram-Schmidt with one re-orthogonalization pass (|cos(v_perp, h)| < 1e-6),
//     and caps ||v_perp|| <= clamp(max_norm_ratio, 0.0, 0.15) * ||h||.
//   - Fails closed with -4 if any base_hidden slice has ||h|| <= 1e-12.
//
// Returns 0 on success, negative on invalid arguments or backend failure.
int32_t apply_orthogonal_cvec(
        struct llama_context * ctx,
        const float          * specialist_vec,
        const float          * base_hidden,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end,
        double                 max_norm_ratio,
        double               * out_ortho_cosine,
        double               * out_applied_norm);

// Plan 47 L4: principal-subspace steering via llama_set_adapter_cvec().
//
// The steering direction is projected onto the orthonormal basis
// (basis_count x n_embd, row-major) with reorthogonalization, the
// base-hidden component is removed, and the result is capped to
// ||delta|| <= max_norm_ratio * ||base_hidden|| per slice. This is the
// subspace generalization of apply_orthogonal_cvec() and shares its dense
// absolute-layer cvec layout.
//
// Contract:
//   - basis_count in [1, 64], len > 0, len % n_embd == 0, 0 <= il_start <=
//     il_end < n_layer, n_embd == model n_embd.
//   - A single slice (len == n_embd) is broadcast to every layer in range; or
//     one slice per layer in [il_start, il_end].
//   - Fails closed (-4) when every slice projects to zero (never installs a
//     silent zero cvec); -2 on invalid arguments/config; -5 on backend failure.
struct SubspaceCvecResult {
    uint32_t effective_rank     = 0; // max over slices
    double   applied_norm       = 0.0; // max over slices
    double   max_hidden_cosine  = 0.0; // max |cos(delta, hidden)| over slices
    bool     clamped            = false;
};

// Pure dense-layout builder (no llama context required); exposed for tests.
int32_t subspace_cvec_build_dense(
        const float          * basis,
        uint32_t               basis_count,
        const float          * direction,
        const float          * base_hidden,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end,
        double                 max_norm_ratio,
        std::vector<float>   & dense,
        SubspaceCvecResult   * out);

int32_t apply_subspace_cvec(
        struct llama_context * ctx,
        const float          * basis,
        uint32_t               basis_count,
        const float          * direction,
        const float          * base_hidden,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end,
        double                 max_norm_ratio,
        SubspaceCvecResult   * out);

} // namespace beyond_ar
} // namespace cyber_llama
