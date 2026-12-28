#pragma once

#include "llama.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#    if defined(LLAMA_BUILD)
#        define CYBER_LLAMA_EXT_API __declspec(dllexport)
#    else
#        define CYBER_LLAMA_EXT_API __declspec(dllimport)
#    endif
#else
#    define CYBER_LLAMA_EXT_API __attribute__((visibility("default")))
#endif

/* Returns the ABI version of the cyber-llama extension surface (8).
 *
 * Additive history: v8 adds the MPS-KV production seam and the long-horizon
 * CKV2 ring / shadow speculative seam without changing any v1..v7 symbol,
 * signature or contract. Consumers must gate each version's hooks on this
 * value (>=) and on all of that version's symbols resolving non-null. */
CYBER_LLAMA_EXT_API int32_t cyber_llama_ext_abi_version(void);

/*
 * Probes GPU VRAM via ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)
 * and ggml_backend_dev_memory().
 * Returns 0 on success, negative on invalid arguments or if no GPU is found.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_probe_vulkan_vram(
        uint64_t * total_bytes,
        uint64_t * free_bytes);

/*
 * Segmented soft-prefix decode on the active context (GPU/Vulkan when offloaded):
 *   1. Decodes BOS token at pos = 0 for seq_id.
 *   2. Decodes k float embeddings of width n_embd starting at pos = 1 with
 *      M-RoPE-safe planar position stride n_pos_per_embd, chunked to llama_n_batch(ctx).
 *      Requests logits for the final embedding token so llama_get_logits_ith(ctx, -1)
 *      is valid on return.
 * Returns 0 on success, negative on invalid arguments or decode failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_eval_soft_prefix_gpu(
        struct llama_context * ctx,
        llama_token            bos,
        const float          * embd,
        int32_t                k,
        int32_t                n_embd,
        int32_t                n_pos_per_embd,
        int32_t                seq_id);

/*
 * Thin wrapper around llama_set_adapter_cvec() for counterfactual latent
 * consensus and recursive hidden-state steering.
 * Passing delta == NULL clears the active control vector.
 * Returns 0 on success, negative on invalid arguments or backend failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_apply_latent_perturbation(
        struct llama_context * ctx,
        const float          * delta,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end);

/*
 * Computes numerically stable max-shifted softmax Shannon entropy (in nats)
 * and radix-2 power-spectrum flatness (Wiener entropy in [0, 1]) over sorted
 * top-K zero-padded logits. Guarantees zero NaN/Inf outputs.
 * Returns 0 on success, negative on invalid or non-finite inputs.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_spectral_entropy_logits(
        const float * logits,
        int32_t       n_vocab,
        double      * shannon_entropy,
        double      * spectral_flatness);

/*
 * v2: Captures and losslessly compresses the KV/recurrent state of seq_id using
 * the deterministic "CKV1" block codec (zero-run + RLE + LZ77 + stored-block
 * fallback) with dual 64-bit FNV-1a integrity checksums (raw + wire).
 *
 * Size-probe contract:
 *   - If dst == NULL && dst_cap == 0: returns 0 and writes *out_compressed_bytes,
 *     *out_raw_bytes, and *out_ratio without copying.
 *   - If dst == NULL && dst_cap > 0: returns -1 (invalid arguments).
 *   - If dst != NULL && dst_cap < total_compressed_bytes: returns -2 (fail-closed;
 *     never truncates).
 *
 * Returns 0 on success, negative on error.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_compress_snapshot(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        uint8_t              * dst,
        size_t                 dst_cap,
        size_t               * out_compressed_bytes,
        size_t               * out_raw_bytes,
        double               * out_ratio);

/*
 * v2: Validates "CKV1" magic, version, bounds, wire FNV-1a checksum, decompresses,
 * verifies exact raw_size and raw FNV-1a checksum (fail-closed on any single-bit
 * tamper), and restores into dst_seq_id via llama_state_seq_set_data().
 * Append-only: never calls llama_memory_seq_rm().
 *
 * Returns 0 on success, negative on invalid input, tamper, or restore failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_restore_snapshot(
        struct llama_context * ctx,
        llama_seq_id           dst_seq_id,
        const uint8_t        * src,
        size_t                 src_bytes);

/*
 * v2: Returns live context & VRAM health telemetry:
 *   - *n_ctx_total       = llama_n_ctx(ctx)
 *   - *state_bytes       = llama_state_seq_get_size(ctx, 0)
 *   - *vram_total        = GPU total VRAM bytes (0 if no GPU probed)
 *   - *vram_free         = GPU free VRAM bytes (0 if no GPU probed)
 *   - *flash_attn_active = 1 if Flash Attention is active on ctx, 0 if disabled
 *
 * Any output pointer may be NULL. Returns 0 on success, negative if ctx == NULL.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_health_telemetry(
        struct llama_context * ctx,
        uint32_t             * n_ctx_total,
        uint64_t             * state_bytes,
        uint64_t             * vram_total,
        uint64_t             * vram_free,
        int32_t              * flash_attn_active);

/*
 * v2: Detects prompt-basin collapse (H_before < 1.2 nats or prompt-echo mass > 0.72)
 * and applies bounded anti-echo penalty (clamped [0.0, 4.0]) plus bounded positive
 * bridge bias (bridge_gain * clamp(weight, 0.0, 1.0), capped <= 2.5) to finite
 * logits in place. Never introduces NaN/Inf and leaves -inf masked logits untouched.
 *
 * Returns 0 on success, negative on invalid or non-finite inputs.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_basin_escape(
        float             * logits,
        int32_t             n_vocab,
        const llama_token * prompt_tokens,
        int32_t             n_prompt,
        const llama_token * bridge_tokens,
        const float       * bridge_weights,
        int32_t             n_bridge,
        double              echo_penalty,
        double              bridge_gain,
        double            * out_entropy_before,
        double            * out_entropy_after,
        int32_t           * out_basin_trap_detected);

/*
 * v2: Configures llama_context_params for fast Vulkan inference:
 *   - n_ctx, n_batch, n_ubatch = min(n_batch, 512)
 *   - flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
 *   - offload_kqv = true, op_offload = true, kv_unified = true
 *   - type_k = type_v = GGML_TYPE_Q8_0 when use_q8_kv != 0, else GGML_TYPE_F16
 *
 * Returns 0 on success, negative on invalid arguments.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_configure_fast_vulkan_params(
        struct llama_context_params * cparams,
        uint32_t                      n_ctx,
        uint32_t                      n_batch,
        int32_t                       use_q8_kv);

/*
 * v3: Probes host CPU physical/logical/CCX topology from Linux sysfs:
 *   - /sys/devices/system/cpu/cpu* /topology/core_id
 *   - /sys/devices/system/cpu/cpu* /cache/index3/shared_cpu_list
 *   - /sys/devices/system/cpu/cpu* /cache/index3/size
 *
 * Returns 0 on success, negative on invalid arguments, missing/unparseable
 * sysfs entries, or unsupported platform. Any subset of output pointers may
 * be NULL (but not all four).
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_probe_cpu_ccx_topology(
        uint32_t * phys_cores,
        uint32_t * logical_threads,
        uint32_t * ccx_count,
        uint32_t * l3_kib_per_ccx);

/*
 * v3: Pins the calling thread via pthread_setaffinity_np() according to mode:
 *   - mode == 0: single-CCX physical cores (one logical CPU per core in first CCX)
 *   - mode == 1: all physical cores across CCXs (skipping SMT siblings)
 *   - mode == 2: all logical threads
 *
 * Writes the chosen thread count to *out_n_threads if non-NULL.
 * Returns 0 on success, negative on invalid mode, topology probe failure, or
 * pthread_setaffinity_np() failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_apply_ccx_thread_pinning(
        int32_t    mode,
        uint32_t * out_n_threads);

/*
 * v3: Configures llama_context_params for HPC tuning:
 *   - n_ctx, n_batch, n_ubatch
 *   - n_threads = n_threads_batch = n_threads_phys
 *   - flash_attn_type = ENABLED if use_flash_attn != 0 else DISABLED
 *   - offload_kqv = true, op_offload = true, kv_unified = true
 *   - type_k = type_v = GGML_TYPE_Q8_0 if use_q8_kv != 0 else GGML_TYPE_F16
 *
 * Returns 0 on success, negative on invalid arguments.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_configure_hpc_context(
        struct llama_context_params * cparams,
        uint32_t                      n_ctx,
        uint32_t                      n_batch,
        uint32_t                      n_ubatch,
        int32_t                       use_q8_kv,
        int32_t                       use_flash_attn,
        uint32_t                      n_threads_phys);

/*
 * v4: Configures llama_context_params for parallel-session Vulkan HPC:
 *   - n_ctx, n_batch, n_ubatch (requires n_ubatch <= n_batch)
 *   - n_seq_max (requires n_seq_max >= 1)
 *   - n_threads = n_threads_batch = n_threads_phys (requires n_threads_phys >= 1)
 *   - kv_unified = (kv_unified != 0), swa_full = (swa_full != 0)
 *   - flash_attn_type = ENABLED if use_flash_attn != 0 else DISABLED
 *   - offload_kqv = true, op_offload = true
 *   - type_k = type_v = GGML_TYPE_Q8_0 if use_q8_kv != 0 else GGML_TYPE_F16
 *
 * Returns 0 on success, negative on invalid arguments.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_configure_parallel_hpc(
        struct llama_context_params * cparams,
        uint32_t                      n_ctx,
        uint32_t                      n_batch,
        uint32_t                      n_ubatch,
        uint32_t                      n_seq_max,
        int32_t                       use_q8_kv,
        int32_t                       use_flash_attn,
        int32_t                       kv_unified,
        int32_t                       swa_full,
        uint32_t                      n_threads_phys);

/*
 * v4: Zero-copy Zone-A KV prefix fork via llama_memory_seq_cp().
 * Copies [p0, p1) from src_seq to dst_seq (or [0, p1) if p0 < 0, [p0, inf) if p1 < 0).
 * Append-only: NEVER calls llama_memory_seq_rm().
 * Rejects NULL ctx, negative/out-of-range seq ids, src_seq == dst_seq, or empty/invalid pos range.
 *
 * Returns 0 on success, negative on invalid arguments or missing memory handle.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_fork_shared_prefix(
        struct llama_context * ctx,
        llama_seq_id           src_seq,
        llama_seq_id           dst_seq,
        llama_pos              p0,
        llama_pos              p1);

/*
 * v4: Single-batch continuous parallel decode advancing n_seqs concurrent sessions
 * in ONE Vulkan graph dispatch using llama_batch_init(n_seqs, 0, 1).
 * Requests logits[i] = 1 for every session entry and frees the batch before returning.
 *
 * Returns 0 on success, negative on invalid arguments or decode failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_batched_parallel_decode(
        struct llama_context * ctx,
        const llama_seq_id   * seq_ids,
        const llama_token    * tokens,
        const llama_pos      * positions,
        int32_t                n_seqs);

/*
 * v5: Captures seq_id via llama_state_seq_get_data() and compresses with the
 * CKV2 adaptive lossless block codec (4 KiB blocks, modes 0..3, dual FIPS 180-4
 * SHA-256 integrity digests: raw_sha256 + wire_sha256).
 *
 * Size-probe contract:
 *   - dst == NULL && dst_cap == 0: returns 0 and writes out_* without copying.
 *   - dst == NULL && dst_cap > 0 : returns -1 (invalid arguments).
 *   - dst != NULL && dst_cap < total_bytes: returns -2 (fail-closed; never truncates).
 *
 * Returns 0 on success, negative on error.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_compress_ckv2(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        uint8_t              * dst,
        size_t                 dst_cap,
        size_t               * out_compressed_bytes,
        size_t               * out_raw_bytes,
        double               * out_ratio,
        uint32_t             * out_codec_flags);

/*
 * v5: Validates a CKV2 wire buffer (magic, version, bounds, wire_sha256,
 * block encodings, raw_size, raw_sha256) and restores into dst_seq_id via
 * llama_state_seq_set_data(). Append-only: never removes sequence entries.
 *
 * Returns 0 on success, negative on any tamper or restore failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_restore_ckv2(
        struct llama_context * ctx,
        llama_seq_id           dst_seq_id,
        const uint8_t        * src,
        size_t                 src_bytes);

/*
 * v5: Exact greedy autoregressive speculative verification in a single
 * llama_decode dispatch. Fails closed on non-finite logits.
 * Append-only: never removes or truncates sequence KV entries.
 *
 * Returns 0 on success, negative on invalid arguments, non-finite logits, or
 * decode failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_speculative_verify_step(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        llama_pos              pos_start,
        const llama_token    * draft_tokens,
        int32_t                n_draft,
        llama_token          * out_accepted_tokens,
        int32_t              * out_n_accepted,
        llama_token          * out_bonus_token);

/*
 * v5: Lockstep parallel tree search over shared-prefix KV forks.
 * Append-only: never removes or truncates sequence KV entries.
 *
 * Returns 0 on success, negative on error.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_parallel_tree_search(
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

/*
 * v5: Damped Banach fixed-point latent steering loop via llama_set_adapter_cvec().
 * max_steps == 0 is the exact no-op matched control.
 *
 * Returns 0 on success, negative on invalid arguments or backend failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_latent_think_loop(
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

/*
 * v5: Wilson plaquette holonomy contradiction detector over packed 4x4 complex
 * unitary (n_edges % 32 == 0) or SU(2) unit-quaternion (n_edges % 4 == 0) edges.
 *
 * Returns 0 on success, negative on invalid arguments or non-finite inputs.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_wilson_plaquette_score(
        const float * u1,
        const float * u2,
        const float * u3,
        const float * u4,
        int32_t       n_edges,
        double      * out_holonomy_trace,
        double      * out_contradiction_defect);

/*
 * v5: Pure numerical KL-budgeted basin escape with Wiener spectral flatness
 * detection and binary-searched damping guaranteeing KL(p_after || p_before) <= kl_budget_nats.
 *
 * Returns 0 on success, negative on invalid or non-finite inputs.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_basin_escape_v2(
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

/*
 * v6: Pure numerical contrastive decoding & full-weight mobilization with
 * adaptive plausibility masking, optional token bans, and exact KL trust-region
 * damping guaranteeing KL(p_after || p_main_surviving) <= kl_budget_nats.
 * Fails closed with -4 if banning eliminates all finite support.
 *
 * Returns 0 on success, negative on invalid/non-finite inputs or empty support.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_contrastive_mobilize(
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

/*
 * v6: AIMD-adaptive speculative decoding step built over PromptLookupDrafter
 * and speculative_verify_step. Falls back to 1-token AR decode when k <= 1 or
 * no n-gram draft match exists.
 * Append-only: never removes or truncates sequence KV entries.
 *
 * Returns 0 on success, negative on invalid arguments or decode failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_adaptive_speculative_step(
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

/*
 * v6: Gram-Schmidt orthogonalized control-vector steering via
 * llama_set_adapter_cvec(). Passing specialist_vec == NULL clears the active
 * control vector and returns 0.
 * Enforces ||v_perp|| <= clamp(max_norm_ratio, 0.0, 0.15) * ||base_hidden||
 * per n_embd slice and fails closed with -4 if any base_hidden slice is zero.
 *
 * Returns 0 on success, negative on invalid arguments or backend failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_apply_orthogonal_cvec(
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

/*
 * v7: Configures dynamic looped transformer execution on ctx.
 *   - mode: 0 = OFF, 1 = ANCHORED_BANACH_CORE, 2 = HEUN_RK2_MIDPOINT
 *     (genuine two-evaluation-per-step explicit midpoint RK2 integrator of
 *      dh/ds = F(h) - h, fixed point h* = F(h*), 2*n_loops core evaluations),
 *     3 = ACCELERATED_FIXED_POINT (Nesterov/heavy-ball accelerated fixed-point
 *     integrator with one core evaluation per pass, n_loops total),
 *     4 = RK4_RESIDUAL (explicit classical RK4 integrator of the same
 *     dh/ds = F(h) - h, four stages per pass, 4*n_loops core evaluations;
 *     persistent recurrent/conv/SSM state commits only on the final stage of
 *     the final pass)
 *   - n_loops: clamped to [1, 8]
 *   - core_start / core_end: only core_start == core_end == -1 selects the
 *     default 25%-75% layer split; mixed explicit/default bounds or any other
 *     negative/out-of-range value fails closed with -3 or -4
 *   - alpha_0 / decay_gamma: finite floats clamped to [0.01f, 1.0f]
 *
 * Returns:
 *    0 success
 *   -1 ctx == NULL
 *   -2 NODATA:loop-invalid-mode        (LoopConfigError::INVALID_MODE)
 *   -3 NODATA:loop-mixed-core-bounds   (LoopConfigError::MIXED_CORE_BOUNDS)
 *   -4 NODATA:loop-core-bounds-invalid (LoopConfigError::INVALID_CORE_BOUNDS)
 *   -5 NODATA:loop-unsupported-arch    (LoopConfigError::UNSUPPORTED_ARCH)
 *   -6 NODATA:loop-invalid-params      (LoopConfigError::INVALID_PARAMS)
 *  -99 internal exception
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_set_loop_config(
        struct llama_context * ctx,
        int32_t mode,
        int32_t n_loops,
        int32_t core_start,
        int32_t core_end,
        float   alpha_0,
        float   decay_gamma,
        int32_t norm_match,
        int32_t hybrid_attn_only);

/*
 * v7: Reads active looped transformer configuration and cumulative core-pass
 * telemetry from ctx. out_n_loops is the true configured (clamped) loop count;
 * out_total_core_passes counts actual core evaluations accumulated over graph
 * computations (mode 1 adds n_loops per graph, mode 2 adds 2*n_loops per graph,
 * mode 3 adds n_loops per graph, mode 4 adds 4*n_loops per graph).
 * Any subset of output pointers may be NULL.
 *
 * Returns 0 on success, -1 if ctx == NULL.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_get_loop_telemetry(
        struct llama_context * ctx,
        int32_t  * out_mode,
        int32_t  * out_n_loops,
        int32_t  * out_core_start,
        int32_t  * out_core_end,
        int32_t  * out_native_supported,
        uint64_t * out_total_core_passes);

/*
 * v7: Deterministic ACT-style per-token depth router in [clamped min_loops,
 * clamped max_loops] (bounded to [1, 8]). Fails closed to clamped min_loops
 * on NaN/Inf inputs.
 *
 * Returns 0 on success, -1 if out_n_loops == NULL.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_decide_adaptive_depth(
        double  prev_entropy,
        double  prev_flatness,
        double  prev_margin,
        int32_t min_loops,
        int32_t max_loops,
        int32_t * out_n_loops);

/*
 * v7: DoLa-on-Loops cross-pass contrastive mobilization with adaptive
 * plausibility masking and 24-iteration KL bisection guaranteeing
 * KL(p_after || p_deep) <= kl_max. Preserves -inf masks untouched.
 *
 * Returns 0 on success, negative on invalid/non-finite inputs.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_loop_contrast(
        const float * logits_deep,
        const float * logits_shallow,
        int32_t       n_vocab,
        double        contrast_beta,
        double        plausibility_alpha,
        double        kl_max,
        float       * out_logits,
        double      * out_kl,
        double      * out_entropy_after,
        int32_t     * out_top_changed);

/*
 * v7: Computes dynamic parallel session cap in {0, 1, 2, 4, 8} from live free
 * VRAM, model weights footprint, active context length, and per-token KV cost.
 *
 * Returns 0 on success, negative on invalid arguments.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_compute_vram_parallel_cap(
        uint64_t model_weights_bytes,
        uint64_t vram_free_bytes,
        uint32_t active_ctx_len,
        uint64_t kv_bytes_per_token,
        uint32_t max_parallel_sessions,
        uint32_t * out_parallel_cap);

/*
 * v7: Native fail-closed quiet-hours / sleep-window admission gate.
 *   - quiet_start_hour < 0 reads CYBER_LLAMA_SLEEP_START (0..23), default 21.
 *   - quiet_end_hour < 0 reads CYBER_LLAMA_SLEEP_END (0..23), default 9.
 *   - Local hour honors CYBER_LLAMA_TEST_HOUR (0..23) when set, else localtime_r.
 *   - Midnight-wrap-safe interval [start, end); start == end disables window.
 *   - Override allowed only when force_override != 0 or
 *     CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1.
 *   - Development toggle (on/off): CYBER_LLAMA_DEV_MODE=1|on|true|yes, or a
 *     state file at CYBER_LLAMA_DEV_MODE_FILE (default
 *     $HOME/.config/cyber-llama/dev_mode) whose first token is ON/1/true/yes,
 *     set by scripts/cyber_llama_dev_mode.sh on|off. Explicit env 0/off
 *     forcibly disables dev mode even if the file is ON.
 *
 * Returns -7 with "NODATA:local-model-forbidden-quiet-hours" when blocked;
 * 0 with "OK", "OK:dev-mode", or "OK:sleep-window-override" when permitted;
 * negative on error.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_check_sleep_window(
        int32_t  quiet_start_hour,
        int32_t  quiet_end_hour,
        int32_t  force_override,
        int32_t * out_local_hour,
        int32_t * out_in_sleep_window,
        char    * out_reason,
        size_t    out_reason_cap);

/* ===========================================================================
 * ABI v8: MPS-KV production seam (additive; all v7 symbols above unchanged)
 * ===========================================================================
 *
 * The seam composes the shipped classical MPS/TT-SVD low-rank float codec with
 * the CKV2 adaptive lossless block codec. It is purely classical CPU numerical
 * linear algebra: no quantum algorithm and no quantum speedup is claimed.
 *
 * Params and stats structs are frozen for ABI v8. Any future layout change
 * requires new functions in a later ABI version; never reinterpret an old
 * struct. Callers should zero-initialize both structs.
 *
 * cyber_llama_mps_kv_params fields:
 *   - max_rank              MPS rank cap. 0 => 8.
 *   - power_iters           power iterations. 0 => 24.
 *   - max_rel_error         Frobenius error budget in (0, 1]. Out of range =>
 *                           0.05.
 *   - seed                  deterministic RNG seed. 0 => codec default.
 *   - dim                   MPS row width in float32 elements. 0 => shape
 *                           unavailable: the MPS lane is skipped (typed) and
 *                           CKV2 may still carry the bytes losslessly.
 *   - lossless_fallback     != 0 => allow the MPS raw (bit-exact) lane.
 *   - fallback_to_ckv2      != 0 => fall back to CKV2 when the MPS bound, ratio
 *                           or finiteness check fails. A NULL params pointer
 *                           uses safe defaults: fallback_to_ckv2 = 1.
 *   - min_tokens/min_dim    0 => 1.
 *   - min_compression_ratio Lossy MPS must reach raw/wire >= this. <= 0 => 1.05.
 *
 * cyber_llama_mps_kv_stats fields (written on every call; zeroed first):
 *   - status         0 on success, else the negative return code.
 *   - codec          0 = CKV2 lossless, 1 = MPS low-rank, 2 = MPS raw.
 *   - fallback_used  nonzero iff the CKV2 fallback lane carried the payload.
 *   - fallback_status the typed MPS failure that triggered the fallback.
 *   - tokens/dim     shape of the encoded float block. The CKV2 wire carries no
 *                    matrix shape, so its dim is 0 and tokens is the float
 *                    element count.
 *   - rank_used      MPS rank (0 for CKV2 / raw).
 *   - codec_flags    CKV2 block-mode flags (0 for MPS).
 *   - lossless       nonzero iff the payload restores bit-exactly.
 *   - rel_frobenius_error  MPS measured reconstruction error (0 for CKV2).
 *   - max_rel_error  MPS budget the error was checked against.
 *   - compression_ratio    raw bytes / wire bytes.
 *   - raw_bytes/wire_bytes payload sizes.
 *
 * Return codes (stable):
 *    0 success
 *   -1 invalid arguments (NULL required pointer, (dst == NULL && dst_cap > 0),
 *      bad token/dim)
 *   -2 dst buffer smaller than the required wire bytes (fail-closed; the
 *      codec never truncates)
 *   -3 sequence/sample unavailable or empty
 *   -4 KV state capture failed
 *   -5 MPS error bound not met and no fallback configured
 *   -6 MPS ratio not improved and no fallback configured
 *   -7 malformed wire (magic/version/bounds/digest structure)
 *   -8 tamper detected (wire or raw SHA-256 mismatch)
 *   -9 unsupported configuration (invalid MPS params, or no declared shape)
 *  -10 non-finite float input and no fallback configured
 *  -11 restore into the context failed
 *  -99 internal exception
 *
 * Size-probe contract for the compress hooks:
 *   - dst == NULL && dst_cap == 0: returns 0 and writes *out_wire_bytes without
 *     copying.
 *   - dst == NULL && dst_cap > 0 : returns -1.
 *   - dst != NULL && dst_cap < required: returns -2.
 */

typedef struct cyber_llama_mps_kv_params {
    uint32_t max_rank;
    uint32_t power_iters;
    double   max_rel_error;
    uint64_t seed;
    uint32_t dim;
    uint32_t lossless_fallback;
    uint32_t fallback_to_ckv2;
    uint32_t min_tokens;
    uint32_t min_dim;
    uint32_t reserved0;
    double   min_compression_ratio;
    uint64_t reserved1;
} cyber_llama_mps_kv_params;

typedef struct cyber_llama_mps_kv_stats {
    int32_t  status;
    uint32_t codec;
    uint32_t fallback_used;
    int32_t  fallback_status;
    uint32_t tokens;
    uint32_t dim;
    uint32_t rank_used;
    uint32_t codec_flags;
    uint32_t lossless;
    uint32_t reserved0;
    double   rel_frobenius_error;
    double   max_rel_error;
    double   compression_ratio;
    uint64_t raw_bytes;
    uint64_t wire_bytes;
} cyber_llama_mps_kv_stats;

CYBER_LLAMA_EXT_API int32_t cyber_llama_mps_kv_compress_block(
        const float                         * block,
        uint32_t                              tokens,
        uint32_t                              dim,
        const cyber_llama_mps_kv_params     * params,
        uint8_t                             * dst,
        size_t                                dst_cap,
        size_t                              * out_wire_bytes,
        cyber_llama_mps_kv_stats            * out_stats);

CYBER_LLAMA_EXT_API int32_t cyber_llama_mps_kv_restore_block(
        const uint8_t                       * src,
        size_t                                src_bytes,
        float                               * dst,
        size_t                                dst_cap_floats,
        uint32_t                            * out_tokens,
        uint32_t                            * out_dim,
        cyber_llama_mps_kv_stats            * out_stats);

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_compress_mps_snapshot(
        struct llama_context                * ctx,
        llama_seq_id                          seq_id,
        const cyber_llama_mps_kv_params     * params,
        uint8_t                             * dst,
        size_t                                dst_cap,
        size_t                              * out_wire_bytes,
        cyber_llama_mps_kv_stats            * out_stats);

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_restore_mps_snapshot(
        struct llama_context                * ctx,
        llama_seq_id                          dst_seq_id,
        const uint8_t                       * src,
        size_t                                src_bytes,
        cyber_llama_mps_kv_stats            * out_stats);

/* ===========================================================================
 * ABI v8: long-horizon CKV2 ring and shadow speculative seam (additive)
 * ===========================================================================
 *
 * These hooks are the production C entry points for the long-horizon KV
 * machinery in include/cyber_llama/long_horizon_kv.hpp. They are purely
 * classical CPU code: no quantum algorithm and no quantum speedup is claimed.
 *
 * Handle lifetimes: handles are heap objects owned by the caller and are NOT
 * thread-safe. Create returns a handle through *out_ring / *out_spec; destroy
 * releases it (destroy(NULL) is a no-op). Every other hook rejects a NULL or
 * already-destroyed handle with a negative typed code; using a destroyed
 * handle is undefined behavior.
 *
 * Stats structs are frozen for ABI v8. Any future layout change requires new
 * functions in a later ABI version; never reinterpret an old struct. Callers
 * should zero-initialize both structs. Every stats-writing hook zeroes the
 * struct first, then fills the fields it could observe.
 *
 * Scheduler submit is deliberately NOT exported in v8:
 *   NODATA:server-scheduler-submit-not-exported
 * The live submit seam is cyber_llama::server_sched::ServerSchedulerAdapter::
 * submit() in server_scheduler_adapter.{hpp,cpp}, owned by the active server
 * completion lane. No frozen C symbol is declared until that seam is stable.
 */

typedef struct cyber_llama_ckv2_ring cyber_llama_ckv2_ring;
typedef struct cyber_llama_shadow_spec cyber_llama_shadow_spec;

/* Frozen ABI v8 telemetry for one CKV2 ring handle.
 *
 *   status            0 when the stats call succeeded, else its negative code.
 *   zone_a_tokens     immovable Zone-A prefix length the ring was created with.
 *   hot_tokens        Zone-A + all turns still resident hot.
 *   total_turns       turns recorded (hot + cold).
 *   cold_turns        turns evicted to CKV2 cold storage.
 *   pinned_turns      turns pushed with pinned != 0.
 *   zone_a_intact     1 iff no turn starts inside [0, zone_a_tokens).
 *   all_pinned_intact 1 iff every pinned turn is still hot.
 *   last_codec_status cyber_llama::horizon::KvCodecStatus of the last
 *                     push/spill/restore (0 = Ok; negative = typed reason).
 *   cold_bytes        compressed wire bytes held cold.
 *   cold_raw_bytes    uncompressed bytes those cold turns represent.
 */
typedef struct cyber_llama_ckv2_ring_stats {
    int32_t  status;
    uint32_t zone_a_tokens;
    uint32_t hot_tokens;
    uint32_t total_turns;
    uint32_t cold_turns;
    uint32_t pinned_turns;
    uint32_t zone_a_intact;
    uint32_t all_pinned_intact;
    int32_t  last_codec_status;
    int32_t  reserved0;
    uint64_t cold_bytes;
    uint64_t cold_raw_bytes;
    uint64_t reserved1;
} cyber_llama_ckv2_ring_stats;

/* Frozen ABI v8 telemetry for one shadow speculative handle.
 *
 *   status                   0 when the stats call succeeded, else its code.
 *   shadow_seq/work_seq      the clean committed and scratch sequence IDs.
 *   adaptive_k               AIMD draft width for the next step.
 *   max_draft_k              configured draft cap [1, 16].
 *   prefix_nodes             content-addressed committed-prefix nodes held.
 *   committed_pos            committed prefix length (tokens).
 *   total_drafted            speculative draft tokens proposed.
 *   total_accepted           draft tokens accepted by exact verification.
 *   total_emitted            tokens committed to the shadow sequence.
 *   rollbacks                partial-mismatch rollbacks recorded.
 *   prefix_reprefills_avoided zero-copy re-forks that avoided a prefill.
 */
typedef struct cyber_llama_shadow_spec_stats {
    int32_t  status;
    int32_t  shadow_seq;
    int32_t  work_seq;
    int32_t  adaptive_k;
    int32_t  max_draft_k;
    int32_t  reserved0;
    int64_t  committed_pos;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t total_emitted;
    uint64_t rollbacks;
    uint64_t prefix_reprefills_avoided;
    uint32_t prefix_nodes;
    uint32_t reserved1;
} cyber_llama_shadow_spec_stats;

/*
 * Creates a multi-turn KV ring with an immovable Zone-A prefix [0, k_zone_a)
 * and a hot-token budget. Turns pushed at or after zone_a spill oldest-first
 * to CKV2 cold storage when the budget is exceeded; pinned turns and Zone-A
 * are never evicted.
 *
 * Returns 0 on success, -1 on NULL out_ring or allocation/init failure,
 * -99 on an internal exception. On failure *out_ring is NULL.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_create(
        uint32_t                 k_zone_a,
        uint32_t                 hot_token_budget,
        cyber_llama_ckv2_ring ** out_ring);

/* Releases a ring handle. NULL is a no-op. */
CYBER_LLAMA_EXT_API void cyber_llama_ckv2_ring_destroy(
        cyber_llama_ckv2_ring * ring);

/*
 * Appends a chronological turn. raw_kv may be NULL only when raw_kv_bytes==0;
 * the bytes are copied into hot storage and hashed (SHA-256) for restore-time
 * integrity. Duplicate turn ids and zero token_len are rejected.
 *
 * Returns 0 on success, -1 on NULL ring / NULL raw_kv with bytes, -2 on
 * token_len == 0, -3 on duplicate turn_id, -4 on token-position overflow.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_push(
        cyber_llama_ckv2_ring       * ring,
        uint32_t                     turn_id,
        uint32_t                     token_len,
        int32_t                      pinned,
        const uint8_t              * raw_kv,
        size_t                       raw_kv_bytes,
        cyber_llama_ckv2_ring_stats * out_stats);

/*
 * Spills oldest unpinned hot turns to CKV2 until hot tokens fit the budget.
 * When out_turn_ids is non-NULL it receives at most turn_id_cap spilled ids in
 * spill order; *out_spilled_count always receives the total spilled count.
 *
 * Returns 0 on success (including no spill needed), -1 on NULL ring or
 * (out_turn_ids == NULL && turn_id_cap > 0), -6 when the active codec refused
 * to spill (affected turns stay hot; no KV data is lost; typed detail in the
 * handle's last_codec_status).
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_spill(
        cyber_llama_ckv2_ring * ring,
        uint32_t              * out_turn_ids,
        size_t                  turn_id_cap,
        size_t                * out_spilled_count);

/*
 * Restores a turn's raw KV bytes. Hot turns are verified against their stored
 * SHA-256; cold turns are verified against CKV2 wire/raw digests before
 * decompression. Never truncates and never mutates stored state.
 *
 * Size-probe contract:
 *   - dst == NULL && dst_cap == 0: returns 0 and writes *out_raw_bytes.
 *   - dst == NULL && dst_cap > 0 : returns -1.
 *   - dst != NULL && dst_cap < *out_raw_bytes: returns -2 (fail-closed).
 *
 * Returns 0 on success, -1 invalid arguments, -3 missing turn/payload,
 * -4 malformed wire or metadata mismatch, -5 integrity/tamper failure.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_restore(
        cyber_llama_ckv2_ring       * ring,
        uint32_t                     turn_id,
        uint8_t                    * dst,
        size_t                       dst_cap,
        size_t                     * out_raw_bytes,
        cyber_llama_ckv2_ring_stats * out_stats);

/* Fills *out_stats (zeroed first). Returns 0 on success, -1 on NULL args. */
CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_get_stats(
        cyber_llama_ckv2_ring       * ring,
        cyber_llama_ckv2_ring_stats * out_stats);

/*
 * Creates a shadow speculative handle coordinating a clean committed sequence
 * (shadow_seq) with a scratch working sequence (work_seq) forked zero-copy
 * from [0, prefix_len). prefix_len must be >= 0 and 1 <= max_draft_k <= 16.
 *
 * Returns 0 on success, -1 on NULL out_spec / invalid seq ids or prefix_len,
 * -2 on max_draft_k out of range, -99 on an internal exception.
 * On failure *out_spec is NULL.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_create(
        int32_t                    shadow_seq,
        int32_t                    work_seq,
        int32_t                    prefix_len,
        int32_t                    max_draft_k,
        cyber_llama_shadow_spec ** out_spec);

/* Releases a shadow speculative handle. NULL is a no-op. */
CYBER_LLAMA_EXT_API void cyber_llama_shadow_spec_destroy(
        cyber_llama_shadow_spec * spec);

/*
 * Commits one speculative step: records drafted/accepted/emitted, advances
 * committed_pos by emitted, updates AIMD adaptive_k, and counts a rollback
 * when accepted < drafted. drafted, accepted and emitted must be >= 0,
 * accepted <= drafted, and emitted must not overflow committed_pos.
 *
 * Returns 0 on success, -1 on NULL handle/invalid counts, -2 if the handle is
 * not initialized.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_commit(
        cyber_llama_shadow_spec       * spec,
        int32_t                         drafted,
        int32_t                         accepted,
        int32_t                         emitted,
        cyber_llama_shadow_spec_stats * out_stats);

/*
 * Rolls the working sequence back to the committed shadow prefix.
 *   - ctx != NULL: zero-copy re-fork of [0, committed_pos) from shadow_seq to
 *     work_seq, then records one rollback.
 *   - ctx == NULL: accounting-only rollback (records the rollback and the
 *     avoided re-prefill without moving KV entries; the caller must re-fork
 *     separately). This keeps headless verification exercisable.
 * No KV entry is ever removed; the fork is append-only/overwrite-in-place.
 *
 * Returns 0 on success, -1 on NULL handle, -2 if not initialized, or the
 * negative fork error from the underlying context path.
 */
CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_rollback(
        cyber_llama_shadow_spec       * spec,
        struct llama_context          * ctx,
        cyber_llama_shadow_spec_stats * out_stats);

/* Fills *out_stats (zeroed first). Returns 0 on success, -1 on NULL args. */
CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_get_stats(
        cyber_llama_shadow_spec       * spec,
        cyber_llama_shadow_spec_stats * out_stats);

#ifdef __cplusplus
}
#endif
