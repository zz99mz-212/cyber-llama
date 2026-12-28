#pragma once

#include "llama.h"

#include <cstdint>

#define LLAMA_MAX_SEQ 256

struct cyber_llama_loop_cparams {
    int32_t mode;             // 0 OFF, 1 ANCHORED_BANACH_CORE (1 eval/pass), 2 HEUN_RK2_MIDPOINT (2 evals/pass), 3 ACCELERATED_FIXED_POINT (1 eval/pass), 4 RK4_RESIDUAL (4 stages/pass, commit only on the final stage of the final pass), 5 ADAPTIVE_TRUST_REGION (1 eval/pass, v2 energy trust region + Aitken)
    int32_t n_loops;
    int32_t core_start;
    int32_t core_end;
    float   alpha_0;
    float   decay_gamma;
    bool    norm_match;
    bool    hybrid_attn_only;
};

// Mode-5 (ADAPTIVE_TRUST_REGION) controller knobs. Env-only: they are not part
// of the C ABI, so the v7/v8 export set is unchanged. Defaults are the
// measured/safe configuration and are inert unless mode 5 is selected.
struct cyber_loop_v2_params {
    bool  trust;    // energy trust-region controller (false = plain damped step)
    bool  aitken;   // safeguarded Aitken delta^2 acceleration
    bool  rollback; // final pass runs at the best-energy iterate seen so far
    float kappa;    // Aitken cap in units of s_p * rms(r), clamped [0, 4]
    float w_min;    // trust weight floor, clamped [0.001, 0.5]
};

// v3 loop output-selection knobs (env-only, inert unless a loop mode is active).
// Both are no-harm-by-construction selectors applied to the already computed
// per-pass committing evaluations; neither changes the iterates themselves.
struct cyber_loop_v3_params {
    // CYBER_LLAMA_LOOP_ENSEMBLE=1: return the mean of the per-pass committing
    // evaluations instead of only the final one (Polyak-style iterate average).
    // The final evaluation still commits persistent state.
    bool ensemble_mean;
    // CYBER_LLAMA_LOOP_FALLBACK=1: per-row energy gate. Keep the candidate
    // output only when its residual energy is strictly lower than the first
    // pass's; otherwise return the first pass's evaluation (the unlooped
    // baseline output for modes 1/3/5, where pass 0 evaluates F(h_anchor)).
    bool energy_fallback;
};

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool no_perf;
    bool warmup;
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;

    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    // mode OFF, one pass, default core bounds, quality-safe alpha/gamma dial
    // (R413 parity at alpha 0.01), norm_match off, hybrid flag inert.
    cyber_llama_loop_cparams cyber_loop = { 0, 1, -1, -1, 0.01f, 0.9f, false, true };
    // Mode-5 v2 controller knobs (env: CYBER_LLAMA_LOOP_V2_TRUST/_AITKEN/
    // _ROLLBACK/_KAPPA/_WMIN). Inert unless cyber_loop.mode == 5.
    cyber_loop_v2_params cyber_loop_v2 = { true, true, true, 1.0f, 0.01f };
    // v3 output-selection knobs (env: CYBER_LLAMA_LOOP_ENSEMBLE/_FALLBACK).
    // Inert unless cyber_loop.mode != 0 and n_loops > 1.
    cyber_loop_v3_params cyber_loop_v3 = { false, false };

    // Additive DoLa-on-Loops shallow-pass logits tap (default off). When
    // enabled, the looped graph captures the hidden state after
    // cyber_dola_shallow_pass complete loop passes and materializes a read-only
    // shallow logits branch through the final norm/lm-head. No extra KV or
    // recurrent state writes are introduced.
    bool    cyber_dola_capture_shallow = false;
    int32_t cyber_dola_shallow_pass    = 1;
};
