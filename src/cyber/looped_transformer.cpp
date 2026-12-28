// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module looped_transformer; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/looped_transformer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <vector>

namespace cyber_llama {
namespace loop {

namespace {

constexpr int32_t kMinLoops = 1;
constexpr int32_t kMaxLoops = 8;
constexpr float   kMinAlpha = 0.01f;
constexpr float   kMaxAlpha = 1.0f;

template <typename T>
inline T clamp_val(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct SoftmaxStats {
    double kl = 0.0;
    double entropy = 0.0;
    int32_t top_idx = -1;
    bool valid = false;
};

SoftmaxStats compute_softmax_stats(
        const std::vector<double> & z,
        const std::vector<bool> & finite_mask,
        const std::vector<double> & log_p_deep) noexcept {
    SoftmaxStats out;
    double max_z = -std::numeric_limits<double>::infinity();
    int32_t top = -1;
    const size_t n = z.size();
    for (size_t i = 0; i < n; ++i) {
        if (!finite_mask[i]) {
            continue;
        }
        if (!std::isfinite(z[i])) {
            return out;
        }
        if (top < 0 || z[i] > max_z) {
            max_z = z[i];
            top = static_cast<int32_t>(i);
        }
    }
    if (top < 0) {
        return out;
    }

    double sum_exp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (finite_mask[i]) {
            sum_exp += std::exp(z[i] - max_z);
        }
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        return out;
    }
    const double log_sum = std::log(sum_exp);

    double kl = 0.0;
    double ent = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!finite_mask[i]) {
            continue;
        }
        const double lp = (z[i] - max_z) - log_sum;
        const double p = std::exp(lp);
        if (p > 0.0) {
            ent -= p * lp;
            kl += p * (lp - log_p_deep[i]);
        }
    }
    if (!std::isfinite(kl) || !std::isfinite(ent)) {
        return out;
    }
    if (kl < 0.0 && kl > -1e-12) {
        kl = 0.0;
    }
    if (ent < 0.0 && ent > -1e-12) {
        ent = 0.0;
    }
    out.kl = std::max(0.0, kl);
    out.entropy = std::max(0.0, ent);
    out.top_idx = top;
    out.valid = true;
    return out;
}

} // namespace

CoreBounds compute_core_bounds(int32_t n_layer, int32_t core_start, int32_t core_end) noexcept {
    CoreBounds bounds;
    if (n_layer < 4) {
        return bounds;
    }
    if (core_start == -1 && core_end == -1) {
        const int32_t start = n_layer / 4;
        const int32_t end = (3 * n_layer) / 4;
        if (start < 0 || end > n_layer || start >= end) {
            return bounds;
        }
        bounds.start = start;
        bounds.end = end;
        bounds.valid = true;
        return bounds;
    }
    // Any mixed explicit/default pair or negative sentinel other than -1 is
    // invalid. Do not silently reset to the default split.
    if (core_start < 0 || core_end < 0) {
        return bounds;
    }
    if (core_start >= core_end || core_end > n_layer) {
        return bounds;
    }
    bounds.start = core_start;
    bounds.end = core_end;
    bounds.valid = true;
    return bounds;
}

LoopConfigValidation validate_loop_config(
        int32_t mode,
        int32_t n_loops,
        int32_t core_start,
        int32_t core_end,
        float   alpha_0,
        float   decay_gamma,
        int32_t n_layer,
        bool    native_supported) noexcept {
    (void) n_loops; // clamped by the caller to [1, 8]

    LoopConfigValidation out;
    if (mode < static_cast<int32_t>(LoopMode::OFF) ||
        mode > static_cast<int32_t>(LoopMode::ADAPTIVE_TRUST_REGION)) {
        out.error = LoopConfigError::INVALID_MODE;
        return out;
    }
    if (!std::isfinite(alpha_0) || !std::isfinite(decay_gamma)) {
        out.error = LoopConfigError::INVALID_PARAMS;
        return out;
    }

    const bool start_default = (core_start == -1);
    const bool end_default   = (core_end == -1);
    if (start_default != end_default) {
        out.error = LoopConfigError::MIXED_CORE_BOUNDS;
        return out;
    }
    if (core_start < -1 || core_end < -1) {
        out.error = LoopConfigError::INVALID_CORE_BOUNDS;
        return out;
    }

    const bool has_explicit_bounds = !(start_default && end_default);
    const CoreBounds bounds = compute_core_bounds(n_layer, core_start, core_end);
    if ((has_explicit_bounds || mode != static_cast<int32_t>(LoopMode::OFF)) && !bounds.valid) {
        out.error = LoopConfigError::INVALID_CORE_BOUNDS;
        return out;
    }

    if (mode != static_cast<int32_t>(LoopMode::OFF) && !native_supported) {
        out.error = LoopConfigError::UNSUPPORTED_ARCH;
        return out;
    }

    out.bounds = bounds;
    out.error = LoopConfigError::OK;
    return out;
}

const char * loop_config_error_reason(LoopConfigError err) noexcept {
    if (err == LoopConfigError::OK) {
        return "OK";
    }
    if (err == LoopConfigError::INVALID_MODE) {
        return "NODATA:loop-invalid-mode";
    }
    if (err == LoopConfigError::MIXED_CORE_BOUNDS) {
        return "NODATA:loop-mixed-core-bounds";
    }
    if (err == LoopConfigError::INVALID_CORE_BOUNDS) {
        return "NODATA:loop-core-bounds-invalid";
    }
    if (err == LoopConfigError::UNSUPPORTED_ARCH) {
        return "NODATA:loop-unsupported-arch";
    }
    if (err == LoopConfigError::INVALID_PARAMS) {
        return "NODATA:loop-invalid-params";
    }
    return "NODATA:loop-invalid-config";
}

const char * loop_mode_name(LoopMode mode) noexcept {
    if (mode == LoopMode::OFF) {
        return "OFF";
    }
    if (mode == LoopMode::ANCHORED_BANACH_CORE) {
        return "ANCHORED_BANACH_CORE";
    }
    if (mode == LoopMode::HEUN_RK2_MIDPOINT) {
        return "HEUN_RK2_MIDPOINT";
    }
    if (mode == LoopMode::ACCELERATED_FIXED_POINT) {
        return "ACCELERATED_FIXED_POINT";
    }
    if (mode == LoopMode::RK4_RESIDUAL) {
        return "RK4_RESIDUAL";
    }
    if (mode == LoopMode::ADAPTIVE_TRUST_REGION) {
        return "ADAPTIVE_TRUST_REGION";
    }
    return "UNKNOWN";
}

float compute_rms_match_scale(
        const float * reference,
        const float * source,
        int64_t       n,
        float         eps,
        float         min_scale,
        float         max_scale) noexcept {
    if (!reference || !source || n <= 0) {
        return 1.0f;
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        eps = 1e-6f;
    }
    if (!std::isfinite(min_scale) || !std::isfinite(max_scale) ||
        min_scale <= 0.0f || max_scale < min_scale) {
        return 1.0f;
    }
    double sum_ref = 0.0;
    double sum_src = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(reference[i]);
        const double s = static_cast<double>(source[i]);
        if (!std::isfinite(r) || !std::isfinite(s)) {
            return 1.0f;
        }
        sum_ref += r * r;
        sum_src += s * s;
    }
    const double dn = static_cast<double>(n);
    const double rms_ref = std::sqrt(sum_ref / dn + static_cast<double>(eps));
    const double rms_src = std::sqrt(sum_src / dn + static_cast<double>(eps));
    if (!(rms_src > 0.0) || !std::isfinite(rms_ref) || !std::isfinite(rms_src)) {
        return 1.0f;
    }
    double ratio = rms_ref / rms_src;
    if (!std::isfinite(ratio)) {
        return 1.0f;
    }
    ratio = clamp_val(ratio, static_cast<double>(min_scale), static_cast<double>(max_scale));
    return static_cast<float>(ratio);
}

int32_t decide_adaptive_depth(
        double prev_entropy,
        double prev_flatness,
        double prev_margin,
        int32_t min_loops,
        int32_t max_loops) noexcept {
    const int32_t lo = clamp_val(min_loops, kMinLoops, kMaxLoops);
    const int32_t hi = clamp_val(max_loops, lo, kMaxLoops);

    if (!std::isfinite(prev_entropy) ||
        !std::isfinite(prev_flatness) ||
        !std::isfinite(prev_margin)) {
        return lo;
    }
    if (lo == hi) {
        return lo;
    }

    if (prev_entropy < 0.8 && prev_margin > 0.45 && prev_flatness < 0.25) {
        return lo;
    }

    const double e_term = clamp_val((prev_entropy - 0.8) / 2.2, 0.0, 1.0);
    const double m_term = clamp_val((0.45 - prev_margin) / 0.45, 0.0, 1.0);
    const double f_term = clamp_val((prev_flatness - 0.25) / 0.50, 0.0, 1.0);

    const double max_term = std::max(e_term, std::max(m_term, f_term));
    const double weighted = 0.45 * e_term + 0.35 * m_term + 0.20 * f_term;
    const double score = clamp_val(0.55 * max_term + 0.45 * weighted, 0.0, 1.0);

    const int32_t span = hi - lo;
    const int32_t extra = static_cast<int32_t>(std::lround(score * static_cast<double>(span)));
    return clamp_val(lo + extra, lo, hi);
}

float pass_alpha(float alpha_0, float decay_gamma, int32_t pass_idx) noexcept {
    if (!std::isfinite(alpha_0) || alpha_0 <= 0.0f) {
        return kMinAlpha;
    }
    const float a0 = clamp_val(alpha_0, kMinAlpha, kMaxAlpha);
    const int32_t exp = (pass_idx > 1) ? (pass_idx - 1) : 0;
    if (exp == 0) {
        return a0;
    }
    if (!std::isfinite(decay_gamma) || decay_gamma <= 0.0f) {
        return kMinAlpha;
    }
    const float gamma = clamp_val(decay_gamma, kMinAlpha, kMaxAlpha);
    const double raw = static_cast<double>(a0) * std::pow(static_cast<double>(gamma), static_cast<double>(exp));
    if (!std::isfinite(raw)) {
        return kMinAlpha;
    }
    return clamp_val(static_cast<float>(raw), kMinAlpha, kMaxAlpha);
}

int32_t core_evaluations_per_step(int32_t mode) noexcept {
    if (mode == static_cast<int32_t>(LoopMode::OFF)) {
        return 0;
    }
    if (mode == static_cast<int32_t>(LoopMode::ANCHORED_BANACH_CORE)) {
        return 1;
    }
    if (mode == static_cast<int32_t>(LoopMode::HEUN_RK2_MIDPOINT)) {
        return 2;
    }
    if (mode == static_cast<int32_t>(LoopMode::ACCELERATED_FIXED_POINT)) {
        return 1;
    }
    if (mode == static_cast<int32_t>(LoopMode::RK4_RESIDUAL)) {
        return kRk4Stages;
    }
    if (mode == static_cast<int32_t>(LoopMode::ADAPTIVE_TRUST_REGION)) {
        return 1;
    }
    return 0;
}

uint64_t total_core_evaluations(int32_t mode, int32_t n_loops) noexcept {
    const int32_t clamped_loops = clamp_val(n_loops, kMinLoops, kMaxLoops);
    if (mode == static_cast<int32_t>(LoopMode::OFF) || clamped_loops <= 1) {
        return 1;
    }
    const int32_t per_step = core_evaluations_per_step(mode);
    if (per_step <= 0) {
        return 1;
    }
    return static_cast<uint64_t>(per_step) * static_cast<uint64_t>(clamped_loops);
}

int32_t loop_output_stage(int32_t mode) noexcept {
    if (mode == static_cast<int32_t>(LoopMode::HEUN_RK2_MIDPOINT)) {
        return 1;
    }
    if (mode == static_cast<int32_t>(LoopMode::RK4_RESIDUAL)) {
        return kRk4FinalStage;
    }
    // OFF / mode 1 / mode 3 have a single evaluation per pass (stage 0).
    return 0;
}

bool loop_norm_match_applies(int32_t pass) noexcept {
    return pass > 0;
}

HeunRk2StepWeights heun_rk2_midpoint_weights(float alpha_p) noexcept {
    HeunRk2StepWeights w;
    float s = alpha_p;
    if (!std::isfinite(s) || s <= 0.0f) {
        s = kMinAlpha;
    }
    s = clamp_val(s, kMinAlpha, kMaxAlpha);

    const float half_s = 0.5f * s;
    w.s = s;
    w.mid_weight_h = 1.0f - half_s;
    w.mid_weight_eval1 = half_s;
    w.out_weight_h = 1.0f - s + half_s * s;
    w.out_weight_eval1 = -half_s * s;
    w.out_weight_eval2 = s;
    return w;
}

float heun_rk2_midpoint_update(
        float h_n,
        float eval1,
        float eval2,
        float alpha_p) noexcept {
    if (!std::isfinite(h_n) || !std::isfinite(eval1) ||
        !std::isfinite(eval2) || !std::isfinite(alpha_p)) {
        return h_n;
    }
    const HeunRk2StepWeights w = heun_rk2_midpoint_weights(alpha_p);
    const float h_mid = w.mid_weight_h * h_n + w.mid_weight_eval1 * eval1;
    const float h_next = h_n + w.s * (eval2 - h_mid);
    if (!std::isfinite(h_next)) {
        return h_n;
    }
    return h_next;
}

Rk4ResidualStepWeights rk4_residual_weights(float alpha_p) noexcept {
    Rk4ResidualStepWeights w;
    float s = alpha_p;
    if (!std::isfinite(s) || s <= 0.0f) {
        s = kMinAlpha;
    }
    s = clamp_val(s, kMinAlpha, kMaxAlpha);
    w.s = s;

    const double sd = static_cast<double>(s);
    const double s2 = sd * sd;
    const double s3 = s2 * sd;
    const double s4 = s3 * sd;

    w.k_weight1 = static_cast<float>(sd / 6.0);
    w.k_weight2 = static_cast<float>(sd / 3.0);
    w.k_weight3 = static_cast<float>(sd / 3.0);
    w.k_weight4 = static_cast<float>(sd / 6.0);

    // Final linear combination weights on h, F(h), F(h2), F(h3), F(h4).
    w.out_weight_h     = static_cast<float>(1.0 - sd + 0.5 * s2 - s3 / 6.0 + s4 / 24.0);
    w.out_weight_eval1 = static_cast<float>((sd / 6.0) * (1.0 - sd + 0.5 * s2 - 0.25 * s3));
    w.out_weight_eval2 = static_cast<float>((sd / 6.0) * (2.0 - sd + 0.5 * s2));
    w.out_weight_eval3 = static_cast<float>((sd / 6.0) * (2.0 - sd));
    w.out_weight_eval4 = static_cast<float>(sd / 6.0);

    // Intermediate stage affine weights:
    //   h3 = stage3_h * h + stage3_eval1 * F(h) + stage3_eval2 * F(h2)
    //   h4 = stage4_h * h + stage4_eval1 * F(h) + stage4_eval2 * F(h2)
    //                    + stage4_eval3 * F(h3)
    w.stage3_weight_h     = static_cast<float>(1.0 - 0.5 * sd + 0.25 * s2);
    w.stage3_weight_eval1 = static_cast<float>(-0.25 * s2);
    w.stage3_weight_eval2 = static_cast<float>(0.5 * sd);
    w.stage4_weight_h     = static_cast<float>(1.0 - sd + 0.5 * s2 - 0.25 * s3);
    w.stage4_weight_eval1 = static_cast<float>(0.25 * s3);
    w.stage4_weight_eval2 = static_cast<float>(-0.5 * s2);
    w.stage4_weight_eval3 = static_cast<float>(sd);
    return w;
}

float rk4_residual_update(
        float h_n,
        float eval1,
        float eval2,
        float eval3,
        float eval4,
        float alpha_p) noexcept {
    if (!std::isfinite(h_n) || !std::isfinite(eval1) ||
        !std::isfinite(eval2) || !std::isfinite(eval3) ||
        !std::isfinite(eval4) || !std::isfinite(alpha_p)) {
        return h_n;
    }
    const Rk4ResidualStepWeights w = rk4_residual_weights(alpha_p);
    const double s = static_cast<double>(w.s);
    const double h = static_cast<double>(h_n);
    const double f1 = static_cast<double>(eval1);
    const double f2 = static_cast<double>(eval2);
    const double f3 = static_cast<double>(eval3);
    const double f4 = static_cast<double>(eval4);

    const double k1 = f1 - h;
    const double h2 = h + 0.5 * s * k1;
    if (!std::isfinite(h2)) {
        return h_n;
    }
    const double k2 = f2 - h2;
    const double h3 = h + 0.5 * s * k2;
    if (!std::isfinite(h3)) {
        return h_n;
    }
    const double k3 = f3 - h3;
    const double h4 = h + s * k3;
    if (!std::isfinite(h4)) {
        return h_n;
    }
    const double k4 = f4 - h4;
    const double h_next = h + (s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    if (!std::isfinite(h_next)) {
        return h_n;
    }
    const float out = static_cast<float>(h_next);
    if (!std::isfinite(out)) {
        return h_n;
    }
    return out;
}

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
        int32_t * out_top_changed) noexcept {
    if (!logits_deep || !logits_shallow || !out_logits || n_vocab <= 0) {
        return -1;
    }
    if (!std::isfinite(contrast_beta) || contrast_beta < 0.0 ||
        !std::isfinite(plausibility_alpha) || plausibility_alpha < 0.0 || plausibility_alpha > 1.0 ||
        !std::isfinite(kl_max) || kl_max < 0.0) {
        return -2;
    }

    try {
        const size_t n = static_cast<size_t>(n_vocab);
        std::vector<bool> finite_mask(n, false);
        double max_deep = -std::numeric_limits<double>::infinity();
        int32_t top_deep = -1;

        for (size_t i = 0; i < n; ++i) {
            const float zd = logits_deep[i];
            const float zs = logits_shallow[i];
            if (std::isnan(zd) || (std::isinf(zd) && zd > 0.0f)) {
                return -3;
            }
            if (std::isnan(zs) || (std::isinf(zs) && zs > 0.0f)) {
                return -4;
            }
            if (std::isfinite(zd)) {
                finite_mask[i] = true;
                const double d = static_cast<double>(zd);
                if (top_deep < 0 || d > max_deep) {
                    max_deep = d;
                    top_deep = static_cast<int32_t>(i);
                }
            }
        }
        if (top_deep < 0) {
            return -5;
        }

        double sum_exp_deep = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (finite_mask[i]) {
                sum_exp_deep += std::exp(static_cast<double>(logits_deep[i]) - max_deep);
            }
        }
        if (!(sum_exp_deep > 0.0) || !std::isfinite(sum_exp_deep)) {
            return -5;
        }
        const double log_sum_deep = std::log(sum_exp_deep);

        std::vector<double> log_p_deep(n, -std::numeric_limits<double>::infinity());
        std::vector<double> delta(n, 0.0);
        std::vector<double> trial(n, -std::numeric_limits<double>::infinity());

        double p_max = 0.0;
        double entropy_deep = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!finite_mask[i]) {
                continue;
            }
            const double lp = (static_cast<double>(logits_deep[i]) - max_deep) - log_sum_deep;
            log_p_deep[i] = lp;
            const double p = std::exp(lp);
            if (p > p_max) {
                p_max = p;
            }
            if (p > 0.0) {
                entropy_deep -= p * lp;
            }
        }

        if (contrast_beta == 0.0) {
            for (size_t i = 0; i < n; ++i) {
                out_logits[i] = logits_deep[i];
            }
            if (out_kl) {
                *out_kl = 0.0;
            }
            if (out_entropy_after) {
                *out_entropy_after = std::max(0.0, entropy_deep);
            }
            if (out_top_changed) {
                *out_top_changed = 0;
            }
            return 0;
        }

        const double threshold = plausibility_alpha * p_max;
        bool has_nonzero_delta = false;
        for (size_t i = 0; i < n; ++i) {
            if (!finite_mask[i]) {
                continue;
            }
            const double p = std::exp(log_p_deep[i]);
            if (p >= threshold && std::isfinite(logits_shallow[i])) {
                const double d = static_cast<double>(logits_deep[i]) - static_cast<double>(logits_shallow[i]);
                if (std::isfinite(d) && d != 0.0) {
                    delta[i] = d;
                    has_nonzero_delta = true;
                }
            }
        }

        auto eval_scale = [&](double s) -> SoftmaxStats {
            for (size_t i = 0; i < n; ++i) {
                if (finite_mask[i]) {
                    trial[i] = static_cast<double>(logits_deep[i]) + s * delta[i];
                } else {
                    trial[i] = -std::numeric_limits<double>::infinity();
                }
            }
            return compute_softmax_stats(trial, finite_mask, log_p_deep);
        };

        double chosen_s = 0.0;
        if (has_nonzero_delta) {
            const SoftmaxStats full_stats = eval_scale(contrast_beta);
            if (full_stats.valid && full_stats.kl <= kl_max) {
                chosen_s = contrast_beta;
            } else {
                double lo = 0.0;
                double hi = contrast_beta;
                for (int iter = 0; iter < 24; ++iter) {
                    const double mid = 0.5 * (lo + hi);
                    const SoftmaxStats mid_stats = eval_scale(mid);
                    if (mid_stats.valid && mid_stats.kl <= kl_max) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                chosen_s = lo;
            }
        }

        for (size_t i = 0; i < n; ++i) {
            if (!finite_mask[i] || chosen_s == 0.0 || delta[i] == 0.0) {
                out_logits[i] = logits_deep[i];
                trial[i] = finite_mask[i] ? static_cast<double>(logits_deep[i])
                                          : -std::numeric_limits<double>::infinity();
            } else {
                const double z = static_cast<double>(logits_deep[i]) + chosen_s * delta[i];
                const float zf = static_cast<float>(z);
                if (std::isfinite(zf)) {
                    out_logits[i] = zf;
                    trial[i] = static_cast<double>(zf);
                } else {
                    out_logits[i] = logits_deep[i];
                    trial[i] = static_cast<double>(logits_deep[i]);
                }
            }
        }

        const SoftmaxStats final_stats = compute_softmax_stats(trial, finite_mask, log_p_deep);
        if (!final_stats.valid) {
            for (size_t i = 0; i < n; ++i) {
                out_logits[i] = logits_deep[i];
            }
            if (out_kl) {
                *out_kl = 0.0;
            }
            if (out_entropy_after) {
                *out_entropy_after = std::max(0.0, entropy_deep);
            }
            if (out_top_changed) {
                *out_top_changed = 0;
            }
            return 0;
        }

        if (out_kl) {
            *out_kl = final_stats.kl;
        }
        if (out_entropy_after) {
            *out_entropy_after = final_stats.entropy;
        }
        if (out_top_changed) {
            *out_top_changed = (final_stats.top_idx != top_deep) ? 1 : 0;
        }
        return 0;
    } catch (const std::bad_alloc &) {
        return -6;
    }
}

const char * loop_state_status_reason(LoopStateStatus status) noexcept {
    if (status == LoopStateStatus::OK) {
        return "OK";
    }
    if (status == LoopStateStatus::INVALID_ARGS) {
        return "NODATA:invalid-args";
    }
    if (status == LoopStateStatus::NON_FINITE_STATE) {
        return "NODATA:loop-state-non-finite";
    }
    if (status == LoopStateStatus::KV_BUDGET_EXCEEDED) {
        return "RED:kv-budget-exceeded";
    }
    return "NODATA:unknown-status";
}

bool loop_should_commit_state(int32_t mode, int32_t n_loops, int32_t pass, int32_t stage) noexcept {
    const int32_t loops = clamp_val(n_loops, kMinLoops, kMaxLoops);
    if (mode == static_cast<int32_t>(LoopMode::OFF)) {
        return true;
    }
    if (mode == static_cast<int32_t>(LoopMode::ANCHORED_BANACH_CORE)) {
        return pass == loops - 1;
    }
    if (mode == static_cast<int32_t>(LoopMode::HEUN_RK2_MIDPOINT)) {
        // Stage 0 is always a read-only midpoint evaluation; only stage 1 of
        // the final pass writes persistent recurrent/conv/SSM state.
        return pass == loops - 1 && stage == 1;
    }
    if (mode == static_cast<int32_t>(LoopMode::ACCELERATED_FIXED_POINT)) {
        // One core evaluation per pass: only the final pass commits.
        return pass == loops - 1;
    }
    if (mode == static_cast<int32_t>(LoopMode::RK4_RESIDUAL)) {
        // Stages 0..2 are read-only RK4 evaluations; only the final stage (3)
        // of the final pass writes persistent recurrent/conv/SSM state.
        return pass == loops - 1 && stage == kRk4FinalStage;
    }
    if (mode == static_cast<int32_t>(LoopMode::ADAPTIVE_TRUST_REGION)) {
        // One core evaluation per pass: only the final pass commits.
        return pass == loops - 1;
    }
    return false; // invalid mode fails closed
}

HybridLoopEvalPlan hybrid_loop_eval_plan(
        bool    hybrid_attn_only,
        bool    is_recurrent_layer,
        int32_t mode,
        int32_t n_loops,
        int32_t pass,
        int32_t stage) noexcept {
    // The layer is always evaluated: the loop must iterate one fixed map F.
    // hybrid_attn_only/is_recurrent_layer are retained for config compatibility
    // and reporting; state safety comes from the commit gate below.
    (void) hybrid_attn_only;
    (void) is_recurrent_layer;
    HybridLoopEvalPlan plan;
    plan.evaluate = true;
    plan.write_state = loop_should_commit_state(mode, n_loops, pass, stage);
    return plan;
}

int32_t loop_commit_plan(int32_t mode, int32_t n_loops, LoopCommitStep * out, int32_t max_out) noexcept {
    if (!out || max_out <= 0) {
        return 0;
    }
    const int32_t loops = clamp_val(n_loops, kMinLoops, kMaxLoops);
    int32_t needed = 0;
    if (mode == static_cast<int32_t>(LoopMode::OFF)) {
        needed = 1;
    } else if (mode == static_cast<int32_t>(LoopMode::ANCHORED_BANACH_CORE) ||
               mode == static_cast<int32_t>(LoopMode::ACCELERATED_FIXED_POINT) ||
               mode == static_cast<int32_t>(LoopMode::ADAPTIVE_TRUST_REGION)) {
        needed = loops;
    } else if (mode == static_cast<int32_t>(LoopMode::HEUN_RK2_MIDPOINT)) {
        needed = 2 * loops;
    } else if (mode == static_cast<int32_t>(LoopMode::RK4_RESIDUAL)) {
        needed = kRk4Stages * loops;
    } else {
        return 0;
    }
    if (max_out < needed) {
        return 0;
    }
    int32_t idx = 0;
    if (mode == static_cast<int32_t>(LoopMode::OFF)) {
        LoopCommitStep step;
        step.pass = 0;
        step.stage = 0;
        step.final_pass = true;
        step.commit_state = true;
        out[idx++] = step;
        return idx;
    }
    const int32_t n_stages =
            (mode == static_cast<int32_t>(LoopMode::HEUN_RK2_MIDPOINT)) ? 2 :
            (mode == static_cast<int32_t>(LoopMode::RK4_RESIDUAL)) ? kRk4Stages : 1;
    for (int32_t pass = 0; pass < loops; ++pass) {
        for (int32_t stage = 0; stage < n_stages; ++stage) {
            LoopCommitStep step;
            step.pass = pass;
            step.stage = stage;
            step.final_pass = (pass == loops - 1);
            step.commit_state = loop_should_commit_state(mode, loops, pass, stage);
            out[idx++] = step;
        }
    }
    return idx;
}

LoopStateStatus simulate_shadow_state_commit(
        const float * initial_state,
        const float * eval_tokens,
        int32_t       n_evals,
        int32_t       state_len,
        float       * committed_out,
        float       * shadow_out) noexcept {
    if (!initial_state || !eval_tokens || !committed_out || n_evals <= 0 || state_len <= 0) {
        return LoopStateStatus::INVALID_ARGS;
    }
    // Validate everything before the first write: a non-finite state must not
    // be committed, not even partially.
    for (int32_t i = 0; i < state_len; ++i) {
        if (!std::isfinite(initial_state[i])) {
            return LoopStateStatus::NON_FINITE_STATE;
        }
    }
    for (int64_t e = 0; e < static_cast<int64_t>(n_evals) * state_len; ++e) {
        if (!std::isfinite(eval_tokens[e])) {
            return LoopStateStatus::NON_FINITE_STATE;
        }
    }
    // Every evaluation reads the SAME initial state. Intermediate shadow rows
    // never feed the next evaluation, so there is no in-place drift.
    if (shadow_out) {
        for (int32_t e = 0; e < n_evals; ++e) {
            float * dst = shadow_out + static_cast<int64_t>(e) * state_len;
            const float * tok = eval_tokens + static_cast<int64_t>(e) * state_len;
            dst[0] = tok[0];
            for (int32_t i = 1; i < state_len; ++i) {
                dst[i] = initial_state[i - 1];
            }
        }
    }
    // Only the final evaluation is committed.
    const float * tok_last = eval_tokens + static_cast<int64_t>(n_evals - 1) * state_len;
    committed_out[0] = tok_last[0];
    for (int32_t i = 1; i < state_len; ++i) {
        committed_out[i] = initial_state[i - 1];
    }
    for (int32_t i = 0; i < state_len; ++i) {
        if (!std::isfinite(committed_out[i])) {
            return LoopStateStatus::NON_FINITE_STATE;
        }
    }
    return LoopStateStatus::OK;
}

float accelerated_momentum(float decay_gamma) noexcept {
    if (!std::isfinite(decay_gamma) || decay_gamma <= 0.0f) {
        return 0.0f;
    }
    return clamp_val(decay_gamma, 0.0f, kMaxAcceleratedMomentum);
}

Rk4ResidualScalarStep rk4_residual_scalar_update(
        float h,
        float anchor,
        float eval1,
        float eval2,
        float eval3,
        float eval4,
        float alpha_p) noexcept {
    Rk4ResidualScalarStep out;
    auto reset_state = [&]() {
        out.h_next = std::isfinite(anchor) ? anchor
                     : (std::isfinite(h) ? h : 0.0f);
        out.reset = true;
        out.status = LoopStateStatus::NON_FINITE_STATE;
        return out;
    };
    if (!std::isfinite(h) || !std::isfinite(eval1) ||
        !std::isfinite(eval2) || !std::isfinite(eval3) ||
        !std::isfinite(eval4)) {
        return reset_state();
    }
    const Rk4ResidualStepWeights w = rk4_residual_weights(alpha_p);
    const double s = static_cast<double>(w.s);
    const double hd = static_cast<double>(h);
    const double f1 = static_cast<double>(eval1);
    const double f2 = static_cast<double>(eval2);
    const double f3 = static_cast<double>(eval3);
    const double f4 = static_cast<double>(eval4);

    const double k1 = f1 - hd;
    const double h2 = hd + 0.5 * s * k1;
    if (!std::isfinite(h2)) {
        return reset_state();
    }
    const double k2 = f2 - h2;
    const double h3 = hd + 0.5 * s * k2;
    if (!std::isfinite(h3)) {
        return reset_state();
    }
    const double k3 = f3 - h3;
    const double h4 = hd + s * k3;
    if (!std::isfinite(h4)) {
        return reset_state();
    }
    const double k4 = f4 - h4;
    const double h_next = hd + (s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    if (!std::isfinite(h_next)) {
        return reset_state();
    }
    const float out_f = static_cast<float>(h_next);
    if (!std::isfinite(out_f)) {
        return reset_state();
    }
    out.h_next = out_f;
    out.reset = false;
    out.status = LoopStateStatus::OK;
    return out;
}

AcceleratedFixedPointStep accelerated_fixed_point_update(
        float h,
        float v,
        float eval,
        float alpha_p,
        float momentum,
        float anchor,
        float max_velocity) noexcept {
    AcceleratedFixedPointStep out;
    auto reset_state = [&]() {
        out.h_next = std::isfinite(anchor) ? anchor
                     : (std::isfinite(h) ? h : 0.0f);
        out.v_next = 0.0f;
        out.reset = true;
    };
    if (!std::isfinite(h) || !std::isfinite(v) || !std::isfinite(eval)) {
        reset_state();
        return out;
    }
    const float mu = accelerated_momentum(momentum);
    const float s = (std::isfinite(alpha_p) && alpha_p > 0.0f)
            ? clamp_val(alpha_p, kMinAlpha, kMaxAlpha)
            : kMinAlpha;

    float v_next = mu * v + s * (eval - h);
    if (std::isfinite(max_velocity) && max_velocity > 0.0f) {
        v_next = clamp_val(v_next, -max_velocity, max_velocity);
    }
    const float h_next = h + v_next;
    if (!std::isfinite(v_next) || !std::isfinite(h_next)) {
        reset_state();
        return out;
    }
    out.h_next = h_next;
    out.v_next = v_next;
    out.reset = false;
    return out;
}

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
        float       * v_out) noexcept {
    if (!anchor || !h || !v || !eval || !h_out || !v_out || n <= 0) {
        return LoopStateStatus::INVALID_ARGS;
    }
    const float e = (std::isfinite(eps) && eps > 0.0f) ? eps : 1e-6f;
    const float mu = accelerated_momentum(momentum);
    const float s = (std::isfinite(alpha_p) && alpha_p > 0.0f)
            ? clamp_val(alpha_p, kMinAlpha, kMaxAlpha)
            : kMinAlpha;
    const float max_ratio = (std::isfinite(max_velocity_ratio) && max_velocity_ratio > 0.0f)
            ? max_velocity_ratio
            : kAcceleratedMaxVelocityRatio;

    auto reset_state = [&]() {
        for (int64_t i = 0; i < n; ++i) {
            const float a = anchor[i];
            const float hv = h[i];
            h_out[i] = std::isfinite(a) ? a : (std::isfinite(hv) ? hv : 0.0f);
            v_out[i] = 0.0f;
        }
        return LoopStateStatus::NON_FINITE_STATE;
    };

    // Every state input must be finite before any arithmetic: a NaN would
    // otherwise poison the sums and could be written back.
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(anchor[i]) || !std::isfinite(h[i]) ||
            !std::isfinite(v[i]) || !std::isfinite(eval[i])) {
            return reset_state();
        }
    }

    float eval_scale = 1.0f;
    if (norm_match) {
        eval_scale = compute_rms_match_scale(anchor, eval, n, e, min_scale, max_scale);
        if (!std::isfinite(eval_scale) || eval_scale <= 0.0f) {
            eval_scale = 1.0f;
        }
    }

    // Row statistics for the trust region:
    //   ref = rms(h) + rms(eval'),  v_rms = rms(v')
    double sum_h = 0.0;
    double sum_e = 0.0;
    double sum_v = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double ev = static_cast<double>(eval[i]) * static_cast<double>(eval_scale);
        const double hv = static_cast<double>(h[i]);
        const double vv = static_cast<double>(mu) * static_cast<double>(v[i]) +
                          static_cast<double>(s) * (ev - hv);
        if (!std::isfinite(vv)) {
            return reset_state();
        }
        sum_h += hv * hv;
        sum_e += ev * ev;
        sum_v += vv * vv;
    }
    const double dn = static_cast<double>(n);
    const double ref = std::sqrt(sum_h / dn + static_cast<double>(e)) +
                       std::sqrt(sum_e / dn + static_cast<double>(e));
    const double v_rms = std::sqrt(sum_v / dn + static_cast<double>(e));
    if (!(v_rms > 0.0) || !std::isfinite(ref) || !std::isfinite(v_rms)) {
        return reset_state();
    }
    const double raw_scale = static_cast<double>(max_ratio) * ref / v_rms;
    if (!std::isfinite(raw_scale)) {
        return reset_state();
    }
    const double vel_scale = clamp_val(raw_scale, 0.0, 1.0);

    // Recompute the (deterministic) velocity and write the bounded update.
    for (int64_t i = 0; i < n; ++i) {
        const double ev = static_cast<double>(eval[i]) * static_cast<double>(eval_scale);
        const double hv = static_cast<double>(h[i]);
        const double vn = (static_cast<double>(mu) * static_cast<double>(v[i]) +
                           static_cast<double>(s) * (ev - hv)) * vel_scale;
        const double hn = hv + vn;
        if (!std::isfinite(vn) || !std::isfinite(hn)) {
            return reset_state();
        }
        v_out[i] = static_cast<float>(vn);
        h_out[i] = static_cast<float>(hn);
        if (!std::isfinite(v_out[i]) || !std::isfinite(h_out[i])) {
            return reset_state();
        }
    }
    return LoopStateStatus::OK;
}

// ---------------------------------------------------------------------------
// Mode 5 adaptive trust region (v2)
// ---------------------------------------------------------------------------

TrustRegionStep trust_region_step(
        float e_prev,
        float e_cur,
        float weight,
        float base_step,
        float w_min,
        float eps) noexcept {
    TrustRegionStep out;
    const float s = (std::isfinite(base_step) && base_step > 0.0f)
            ? clamp_val(base_step, kMinAlpha, kMaxAlpha) : kMinAlpha;
    float wmin = std::isfinite(w_min)
            ? clamp_val(w_min, kV2MinWeight, 0.5f) : kV2DefaultWeightMin;
    if (wmin > s) {
        wmin = s;
    }
    float w = std::isfinite(weight) ? clamp_val(weight, wmin, s) : s;
    const float e = (std::isfinite(eps) && eps > 0.0f) ? eps : kV2DefaultEps;

    out.weight = w;
    out.rho = 1.0f;
    out.predicted = 0.0f;
    out.gate = 1.0f;

    // No information about the previous energy: accept the step unchanged.
    if (!std::isfinite(e_prev) || e_prev <= 0.0f) {
        return out;
    }
    if (!std::isfinite(e_cur) || e_cur < 0.0f) {
        out.weight = wmin;
        out.rho = 0.0f;
        out.gate = 0.0f;
        out.reset = true;
        return out;
    }

    const double wd = static_cast<double>(w);
    const double pred = (2.0 * wd - wd * wd) * static_cast<double>(e_prev);
    out.predicted = static_cast<float>(pred);
    const double denom = pred + static_cast<double>(e);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        out.weight = wmin;
        out.reset = true;
        return out;
    }
    double rho = (static_cast<double>(e_prev) - static_cast<double>(e_cur)) / denom;
    if (!std::isfinite(rho)) {
        out.weight = wmin;
        out.rho = 0.0f;
        out.gate = 0.0f;
        out.reset = true;
        return out;
    }
    // Report a bounded ratio; the controller itself only needs the clamped
    // acceptance band and the [0, 1] rollback gate.
    rho = clamp_val(rho, -1.0e4, 1.0e4);
    out.rho = static_cast<float>(rho);
    out.gate = static_cast<float>(clamp_val(rho, 0.0, 1.0));

    const double factor = clamp_val(0.5 + rho, 0.5, 1.5);
    const double w_next = wd * factor;
    out.weight = static_cast<float>(clamp_val(w_next, static_cast<double>(wmin), static_cast<double>(s)));
    if (!std::isfinite(out.weight)) {
        out.weight = wmin;
        out.reset = true;
    }
    return out;
}

AitkenDelta2Step aitken_delta2_step(
        float h_prev2,
        float h_prev1,
        float h_cur,
        float max_correction,
        float min_denom) noexcept {
    AitkenDelta2Step out;
    if (!std::isfinite(h_prev2) || !std::isfinite(h_prev1) || !std::isfinite(h_cur)) {
        out.reset = true;
        return out;
    }
    const double p2 = static_cast<double>(h_prev2);
    const double p1 = static_cast<double>(h_prev1);
    const double pc = static_cast<double>(h_cur);
    const double d1 = p1 - p2;
    const double d2 = pc - p1;
    const double denom = d2 - d1;
    const double md = (std::isfinite(min_denom) && min_denom > 0.0f)
            ? static_cast<double>(min_denom) : static_cast<double>(kV2MinDenom);
    const double lifted = (std::fabs(denom) >= md)
            ? denom : (denom < 0.0 ? -md : md);
    out.denominator = static_cast<float>(lifted);
    const double hstar = p2 - (d1 * d1) / lifted;
    if (!std::isfinite(hstar)) {
        out.reset = true;
        return out;
    }
    out.extrapolated = static_cast<float>(hstar);
    double corr = hstar - pc;
    const double cap = (std::isfinite(max_correction) && max_correction > 0.0f)
            ? static_cast<double>(max_correction) : 0.0;
    const double cc = clamp_val(corr, -cap, cap);
    out.clamped = (cc != corr);
    if (!std::isfinite(cc)) {
        out.correction = 0.0f;
        out.reset = true;
        return out;
    }
    out.correction = static_cast<float>(cc);
    return out;
}

float best_iterate_blend(float e_best, float e_cur) noexcept {
    if (!std::isfinite(e_cur) || e_cur < 0.0f) {
        return 0.0f;
    }
    // e_best = +inf means no observation yet (inf - x > 0 selects); NaN and
    // -inf never select because the comparison is false.
    return (e_best - e_cur > 0.0f) ? 1.0f : 0.0f;
}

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
        float *       e_cur_out,
        float *       rho_out,
        float *       gate_out) noexcept {
    if (!anchor || !h_prev2 || !h_prev1 || !h || !eval || !h_out ||
        !e_prev_io || !weight_io || n <= 0) {
        return LoopStateStatus::INVALID_ARGS;
    }
    const float e = (std::isfinite(eps) && eps > 0.0f) ? eps : kV2DefaultEps;
    const float s = (std::isfinite(base_step) && base_step > 0.0f)
            ? clamp_val(base_step, kMinAlpha, kMaxAlpha) : kMinAlpha;
    float wmin = std::isfinite(w_min)
            ? clamp_val(w_min, kV2MinWeight, 0.5f) : kV2DefaultWeightMin;
    if (wmin > s) {
        wmin = s;
    }
    const float kap = std::isfinite(kappa)
            ? clamp_val(kappa, 0.0f, kV2MaxKappa) : kV2DefaultKappa;

    auto reset_row = [&]() {
        for (int64_t i = 0; i < n; ++i) {
            const float a = anchor[i];
            const float hv = h[i];
            h_out[i] = std::isfinite(a) ? a : (std::isfinite(hv) ? hv : 0.0f);
        }
        *weight_io = wmin;
        if (e_cur_out) *e_cur_out = 0.0f;
        if (rho_out) *rho_out = 0.0f;
        if (gate_out) *gate_out = 0.0f;
        return LoopStateStatus::NON_FINITE_STATE;
    };

    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(anchor[i]) || !std::isfinite(h_prev2[i]) ||
            !std::isfinite(h_prev1[i]) || !std::isfinite(h[i]) ||
            !std::isfinite(eval[i])) {
            return reset_row();
        }
    }

    float eval_scale = 1.0f;
    if (norm_match) {
        eval_scale = compute_rms_match_scale(anchor, eval, n, e, min_scale, max_scale);
        if (!std::isfinite(eval_scale) || eval_scale <= 0.0f) {
            eval_scale = 1.0f;
        }
    }

    double sum_r2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double ev = static_cast<double>(eval[i]) * static_cast<double>(eval_scale);
        const double r = ev - static_cast<double>(h[i]);
        sum_r2 += r * r;
    }
    const double e_cur_d = sum_r2 / static_cast<double>(n);
    if (!std::isfinite(e_cur_d) || e_cur_d < 0.0) {
        return reset_row();
    }
    const float e_cur = static_cast<float>(e_cur_d);

    TrustRegionStep tr = trust_region_step(*e_prev_io, e_cur, *weight_io, s, wmin, e);
    if (!use_trust) {
        tr.weight = s;
        tr.rho = 1.0f;
        tr.gate = 1.0f;
    }
    if (tr.reset) {
        // A non-finite energy measurement: fail closed to the anchor.
        return reset_row();
    }
    *weight_io = tr.weight;
    *e_prev_io = e_cur;
    if (e_cur_out) *e_cur_out = e_cur;
    if (rho_out) *rho_out = tr.rho;
    if (gate_out) *gate_out = tr.gate;

    const double r_rms = std::sqrt(e_cur_d + static_cast<double>(e));
    const double max_corr = static_cast<double>(kap) * static_cast<double>(s) * r_rms;

    // Aitken correction per coordinate (capped), then a descent-alignment
    // rollback: keep only the component that points along the residual
    // direction (cosine >= 0). A non-geometric iterate sequence can make the
    // raw extrapolation point backwards; that correction is rejected instead
    // of trusted.
    std::vector<double> corr(static_cast<size_t>(n), 0.0);
    double dot_cr = 0.0;
    double sum_c2 = 0.0;
    double sum_r2_align = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double ev = static_cast<double>(eval[i]) * static_cast<double>(eval_scale);
        const double r = ev - static_cast<double>(h[i]);
        sum_r2_align += r * r;
        if (use_aitken && tr.gate > 0.0f) {
            const AitkenDelta2Step ak = aitken_delta2_step(
                    h_prev2[i], h_prev1[i], h[i], static_cast<float>(max_corr));
            corr[static_cast<size_t>(i)] = static_cast<double>(ak.correction);
            dot_cr += corr[static_cast<size_t>(i)] * r;
            sum_c2 += corr[static_cast<size_t>(i)] * corr[static_cast<size_t>(i)];
        }
    }
    double align = 0.0;
    if (dot_cr > 0.0 && sum_c2 > 0.0 && sum_r2_align > 0.0) {
        align = dot_cr / (std::sqrt(sum_c2) * std::sqrt(sum_r2_align));
        align = clamp_val(align, 0.0, 1.0);
    }
    for (int64_t i = 0; i < n; ++i) {
        const double ev = static_cast<double>(eval[i]) * static_cast<double>(eval_scale);
        const double hv = static_cast<double>(h[i]);
        const double r = ev - hv;
        double h_next = hv + static_cast<double>(tr.weight) * r;
        h_next += static_cast<double>(tr.gate) * align * corr[static_cast<size_t>(i)];
        if (!std::isfinite(h_next)) {
            return reset_row();
        }
        h_out[i] = static_cast<float>(h_next);
        if (!std::isfinite(h_out[i])) {
            return reset_row();
        }
    }
    return LoopStateStatus::OK;
}

LoopKvBudget evaluate_loop_kv_budget(
        uint64_t kv_bytes_base,
        uint64_t kv_bytes_looped,
        double   max_ratio) noexcept {
    LoopKvBudget b;
    b.kv_bytes_base = kv_bytes_base;
    b.kv_bytes_looped = kv_bytes_looped;
    b.max_ratio = max_ratio;

    if (kv_bytes_base == 0) {
        b.ratio = (kv_bytes_looped == 0) ? 1.0
                                        : std::numeric_limits<double>::infinity();
    } else {
        b.ratio = static_cast<double>(kv_bytes_looped) / static_cast<double>(kv_bytes_base);
    }

    if (!std::isfinite(max_ratio) || max_ratio <= 0.0) {
        b.within_budget = false;
        b.status = LoopStateStatus::INVALID_ARGS;
        b.reason = "NODATA:kv-max-ratio-invalid";
        return b;
    }

    const bool both_zero = (kv_bytes_base == 0 && kv_bytes_looped == 0);
    const bool within = both_zero || (std::isfinite(b.ratio) && b.ratio <= max_ratio);
    b.within_budget = within;
    b.status = within ? LoopStateStatus::OK : LoopStateStatus::KV_BUDGET_EXCEEDED;
    b.reason = within ? "OK" : loop_state_status_reason(LoopStateStatus::KV_BUDGET_EXCEEDED);
    return b;
}

uint64_t modelled_looped_kv_bytes(uint64_t kv_bytes_base, int32_t n_loops, bool kv_shared) noexcept {
    if (kv_shared) {
        return kv_bytes_base; // O(1) depth overhead
    }
    const int32_t loops = clamp_val(n_loops, kMinLoops, kMaxLoops);
    if (kv_bytes_base == 0) {
        return 0;
    }
    if (kv_bytes_base > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(loops)) {
        return std::numeric_limits<uint64_t>::max(); // saturate, never wrap
    }
    return kv_bytes_base * static_cast<uint64_t>(loops);
}

LoopStateStatus norm_matched_blend(
        const float * anchor,
        const float * src,
        int64_t       n,
        float         alpha,
        bool          norm_match,
        float         eps,
        float         min_scale,
        float         max_scale,
        float       * out) noexcept {
    if (!anchor || !src || !out || n <= 0) {
        return LoopStateStatus::INVALID_ARGS;
    }
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(anchor[i]) || !std::isfinite(src[i])) {
            // Fail closed: no correction, no NaN propagation.
            for (int64_t j = 0; j < n; ++j) {
                out[j] = src[j];
            }
            return LoopStateStatus::NON_FINITE_STATE;
        }
    }
    if (!std::isfinite(alpha)) {
        for (int64_t j = 0; j < n; ++j) {
            out[j] = src[j];
        }
        return LoopStateStatus::NON_FINITE_STATE;
    }
    const float a = clamp_val(alpha, 0.0f, 1.0f);
    float scale = 1.0f;
    if (norm_match) {
        scale = compute_rms_match_scale(anchor, src, n, eps, min_scale, max_scale);
        if (!std::isfinite(scale) || scale <= 0.0f) {
            scale = 1.0f;
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        out[i] = (1.0f - a) * anchor[i] + a * (src[i] * scale);
        if (!std::isfinite(out[i])) {
            for (int64_t j = 0; j < n; ++j) {
                out[j] = src[j];
            }
            return LoopStateStatus::NON_FINITE_STATE;
        }
    }
    return LoopStateStatus::OK;
}

// v3 output selection scalar references.
float loop_row_energy(const float * x, int64_t n) noexcept {
    if (!x || n <= 0) {
        return 0.0f;
    }
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        acc += v * v;
    }
    const double e = acc / static_cast<double>(n);
    return std::isfinite(e) ? static_cast<float>(e) : 0.0f;
}

float loop_energy_fallback_gate(float e_reference, float e_candidate) noexcept {
    if (!std::isfinite(e_candidate) || e_candidate < 0.0f) {
        return 0.0f; // fail closed: keep the reference
    }
    if (!std::isfinite(e_reference)) {
        // +inf is "no information yet" (first observation): any finite
        // non-negative candidate is an improvement. NaN/-inf keep the reference.
        return (std::isinf(e_reference) && e_reference > 0.0f) ? 1.0f : 0.0f;
    }
    if (e_reference < 0.0f) {
        return 0.0f; // invalid reference energy
    }
    return e_candidate < e_reference ? 1.0f : 0.0f;
}

} // namespace loop
} // namespace cyber_llama
