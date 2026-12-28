// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module beyond_ar; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/beyond_ar.hpp"

#include "cyber_llama/latent_geometry.hpp"
#include "cyber_llama/looped_transformer.hpp"
#include "cyber_llama_ext.h"
#include "llama-context.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace beyond_ar {

// Internal (non-ABI) helpers shared with tests and the server sampling seam.
int32_t orthogonal_cvec_build_dense(
        const float        * specialist_vec,
        const float        * base_hidden,
        size_t               len,
        int32_t              n_embd,
        int32_t              il_start,
        int32_t              il_end,
        double               max_norm_ratio,
        std::vector<float> & dense,
        double             * out_ortho_cosine,
        double             * out_applied_norm);

int32_t apply_loop_contrast_guarded(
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

namespace {

constexpr double  kPi                   = 3.14159265358979323846;
constexpr int32_t kMaxSpectralK         = 256;
constexpr int32_t kMinDraftCap          = 2;
constexpr int32_t kMaxDraftCap          = 8;
constexpr int32_t kMaxVerifyDraft       = 16;
constexpr int32_t kMaxTreeBranches      = 8;
constexpr int32_t kMaxTreeDepth         = 16;
constexpr int32_t kMaxLatentSteps       = 4;
constexpr double  kLatentBandLo         = 0.85;
constexpr double  kLatentBandHi         = 1.15;
constexpr double  kLatentBeta           = 0.5;
constexpr double  kTreeWeightWiener     = 0.15;
constexpr double  kTreeWeightRepetition = 0.25;
constexpr double  kBasinTrapEntropyNats = 1.2;
constexpr double  kBasinTrapEchoMass    = 0.72;
constexpr double  kBasinTrapFlatness    = 0.08;
constexpr double  kMaxEchoPenalty       = 4.0;
constexpr double  kMaxBridgeGain        = 2.5;
constexpr double  kMaxContrastLambda    = 3.0;
constexpr double  kMaxOrthoNormRatio    = 0.15;
constexpr int32_t kKlBinarySearchIters  = 24;

struct BatchGuard {
    llama_batch batch = {};

    explicit BatchGuard(llama_batch b) : batch(b) {}
    BatchGuard(const BatchGuard &) = delete;
    BatchGuard & operator=(const BatchGuard &) = delete;

    ~BatchGuard() {
        llama_batch_free(batch);
    }
};

struct CvecGuard {
    struct llama_context * ctx      = nullptr;
    int32_t                n_embd   = 0;
    int32_t                il_start = 0;
    int32_t                il_end   = 0;

    CvecGuard(struct llama_context * c, int32_t e, int32_t s, int32_t en)
        : ctx(c), n_embd(e), il_start(s), il_end(en) {}

    CvecGuard(const CvecGuard &) = delete;
    CvecGuard & operator=(const CvecGuard &) = delete;

    ~CvecGuard() {
        if (ctx != nullptr) {
            llama_set_adapter_cvec(ctx, nullptr, 0, n_embd, il_start, il_end);
        }
    }
};

PromptLookupDrafter::Config sanitize_drafter_config(PromptLookupDrafter::Config cfg) {
    if (cfg.min_ngram < 1) {
        cfg.min_ngram = 1;
    }
    if (cfg.max_ngram < cfg.min_ngram) {
        cfg.max_ngram = cfg.min_ngram;
    }
    cfg.max_draft = std::clamp(cfg.max_draft, kMinDraftCap, kMaxDraftCap);
    return cfg;
}

// Iterative in-place radix-2 Cooley-Tukey FFT on power-of-2 complex buffers.
void radix2_fft(std::vector<double> & re, std::vector<double> & im) {
    const size_t n = re.size();
    if (n <= 1) {
        return;
    }

    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const double wlen_re = std::cos(ang);
        const double wlen_im = std::sin(ang);
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (size_t j = 0; j < half; ++j) {
                const size_t u = i + j;
                const size_t v = u + half;
                const double t_re = re[v] * w_re - im[v] * w_im;
                const double t_im = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - t_re;
                im[v] = im[u] - t_im;
                re[u] += t_re;
                im[u] += t_im;
                const double next_w_re = w_re * wlen_re - w_im * wlen_im;
                const double next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
        }
    }
}

// Computes Wiener spectral flatness in [0, 1] via radix-2 FFT over sorted
// top-K (capped 256, zero-padded to power of 2) finite logits.
// Caller must already have validated that logits contain no NaN or +inf.
double compute_wiener_flatness_sorted_logits(
        const float * logits,
        int32_t       n_vocab,
        int32_t       n_finite,
        double        max_logit) {
    if (n_finite <= 1) {
        return 1.0;
    }

    const int32_t top_k = std::min(n_finite, kMaxSpectralK);
    std::vector<double> finite_vals;
    finite_vals.reserve(static_cast<size_t>(n_finite));
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isfinite(v)) {
            finite_vals.push_back(v);
        }
    }

    if (static_cast<size_t>(top_k) < finite_vals.size()) {
        std::partial_sort(
                finite_vals.begin(),
                finite_vals.begin() + top_k,
                finite_vals.end(),
                std::greater<double>());
        finite_vals.resize(static_cast<size_t>(top_k));
    } else {
        std::sort(finite_vals.begin(), finite_vals.end(), std::greater<double>());
    }

    double mean_top = 0.0;
    for (double v : finite_vals) {
        mean_top += v - max_logit;
    }
    mean_top /= static_cast<double>(top_k);

    size_t fft_n = 2;
    while (fft_n < static_cast<size_t>(top_k)) {
        fft_n <<= 1;
    }

    std::vector<double> re(fft_n, 0.0);
    std::vector<double> im(fft_n, 0.0);
    double energy = 0.0;
    for (int32_t i = 0; i < top_k; ++i) {
        const double centered = (finite_vals[static_cast<size_t>(i)] - max_logit) - mean_top;
        re[static_cast<size_t>(i)] = centered;
        energy += centered * centered;
    }

    if (energy <= 1e-24) {
        return 1.0;
    }

    const double inv_rms = 1.0 / std::sqrt(energy / static_cast<double>(top_k));
    for (int32_t i = 0; i < top_k; ++i) {
        re[static_cast<size_t>(i)] *= inv_rms;
    }

    radix2_fft(re, im);

    constexpr double kEps = 1e-18;
    const size_t b_start = 1;
    const size_t b_end = fft_n / 2 + 1;
    const size_t n_bins = b_end - b_start;
    double log_sum = 0.0;
    double arith_sum = 0.0;
    for (size_t b = b_start; b < b_end; ++b) {
        const double power = re[b] * re[b] + im[b] * im[b];
        const double p_safe = (std::isfinite(power) && power > 0.0) ? power : 0.0;
        log_sum += std::log(p_safe + kEps);
        arith_sum += p_safe + kEps;
    }

    const double geo_mean = std::exp(log_sum / static_cast<double>(n_bins));
    const double arith_mean = arith_sum / static_cast<double>(n_bins);
    double flatness = (arith_mean > 0.0) ? (geo_mean / arith_mean) : 0.0;
    if (!std::isfinite(flatness) || flatness < 0.0) {
        flatness = 0.0;
    } else if (flatness > 1.0) {
        flatness = 1.0;
    }
    return flatness;
}

// Validates finiteness (allowing -inf masked logits) and computes max-shifted
// softmax entropy, max_logit, sum_exp, n_finite, and optional prompt-echo mass.
int32_t compute_softmax_stats(
        const float                    * logits,
        int32_t                          n_vocab,
        const std::vector<llama_token> * prompt_unique,
        double                         * out_entropy,
        double                         * out_echo_mass,
        double                         * out_max_logit,
        double                         * out_sum_exp,
        int32_t                        * out_n_finite) {
    double max_logit = 0.0;
    int32_t n_finite = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
            return -2;
        }
        if (std::isfinite(v)) {
            if (n_finite == 0 || v > max_logit) {
                max_logit = v;
            }
            ++n_finite;
        }
    }
    if (n_finite == 0) {
        return -3;
    }

    double sum_exp = 0.0;
    double weighted_shift = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (!std::isfinite(v)) {
            continue;
        }
        const double s = v - max_logit;
        const double e = std::exp(s);
        sum_exp += e;
        weighted_shift += e * s;
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp) || !std::isfinite(weighted_shift)) {
        return -4;
    }

    if (out_entropy) {
        double h = std::log(sum_exp) - (weighted_shift / sum_exp);
        if (!std::isfinite(h) || h < 0.0) {
            h = 0.0;
        }
        const double max_h = std::log(static_cast<double>(n_finite));
        if (h > max_h) {
            h = max_h;
        }
        *out_entropy = h;
    }

    if (out_echo_mass) {
        double echo_exp = 0.0;
        if (prompt_unique) {
            for (llama_token tok : *prompt_unique) {
                const double v = static_cast<double>(logits[tok]);
                if (std::isfinite(v)) {
                    echo_exp += std::exp(v - max_logit);
                }
            }
        }
        double mass = echo_exp / sum_exp;
        if (!std::isfinite(mass) || mass < 0.0) {
            mass = 0.0;
        } else if (mass > 1.0) {
            mass = 1.0;
        }
        *out_echo_mass = mass;
    }

    if (out_max_logit) {
        *out_max_logit = max_logit;
    }
    if (out_sum_exp) {
        *out_sum_exp = sum_exp;
    }
    if (out_n_finite) {
        *out_n_finite = n_finite;
    }
    return 0;
}

double compute_vector_norm(const std::vector<float> & v) {
    double sum_sq = 0.0;
    for (float x : v) {
        const double d = static_cast<double>(x);
        sum_sq += d * d;
    }
    return std::sqrt(sum_sq);
}

double compute_vector_rms(const std::vector<float> & v) {
    if (v.empty()) {
        return 0.0;
    }
    return compute_vector_norm(v) / std::sqrt(static_cast<double>(v.size()));
}

double compute_diff_norm(const std::vector<float> & a, const std::vector<float> & b) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq);
}

} // namespace

PromptLookupDrafter::PromptLookupDrafter()
    : cfg_(sanitize_drafter_config(Config{})) {}

PromptLookupDrafter::PromptLookupDrafter(const Config & cfg)
    : cfg_(sanitize_drafter_config(cfg)) {}

int32_t PromptLookupDrafter::propose(
        const llama_token * history,
        int32_t             n_history,
        llama_token       * out_draft,
        int32_t             out_cap) const {
    if (!history || !out_draft || n_history <= cfg_.min_ngram || out_cap <= 0) {
        return 0;
    }

    try {
        // Z-algorithm over the reversed history sequence R[k] = history[n - 1 - k].
        // z[i] equals the length of the longest common suffix of history[0..n-1-i]
        // and history[0..n-1]. Iterating i ascending visits occurrences from most
        // recent to oldest, so strict '>' deterministically favors most recent ties.
        std::vector<int32_t> z(static_cast<size_t>(n_history), 0);
        int32_t l = 0;
        int32_t r = 0;
        int32_t best_match_len = 0;
        int32_t best_end_idx = -1;

        for (int32_t i = 1; i < n_history; ++i) {
            int32_t zi = 0;
            if (i <= r) {
                zi = std::min(r - i + 1, z[static_cast<size_t>(i - l)]);
            }
            while (i + zi < n_history &&
                   history[n_history - 1 - zi] == history[n_history - 1 - (i + zi)]) {
                ++zi;
            }
            z[static_cast<size_t>(i)] = zi;
            if (i + zi - 1 > r) {
                l = i;
                r = i + zi - 1;
            }

            if (zi >= cfg_.min_ngram) {
                const int32_t capped = std::min(zi, cfg_.max_ngram);
                if (capped > best_match_len) {
                    best_match_len = capped;
                    best_end_idx = n_history - 1 - i;
                    if (best_match_len == cfg_.max_ngram) {
                        break;
                    }
                }
            }
        }

        if (best_end_idx < 0 || best_end_idx + 1 >= n_history) {
            return 0;
        }

        const int32_t start = best_end_idx + 1;
        const int32_t avail = n_history - start;
        const int32_t n_emit = std::min(avail, std::min(cfg_.max_draft, out_cap));
        for (int32_t k = 0; k < n_emit; ++k) {
            out_draft[k] = history[start + k];
        }
        return n_emit;
    } catch (...) {
        return 0;
    }
}

int32_t speculative_verify_step(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        llama_pos              pos_start,
        const llama_token    * draft_tokens,
        int32_t                n_draft,
        llama_token          * out_accepted_tokens,
        int32_t              * out_n_accepted,
        llama_token          * out_bonus_token) {
    if (out_n_accepted) {
        *out_n_accepted = 0;
    }
    if (out_bonus_token) {
        *out_bonus_token = -1;
    }

    if (!ctx || !draft_tokens || !out_accepted_tokens || !out_n_accepted || !out_bonus_token) {
        return -1;
    }
    if (n_draft < 1 || n_draft > kMaxVerifyDraft || pos_start < 0) {
        return -2;
    }

    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (seq_id < 0 || static_cast<uint32_t>(seq_id) >= n_seq_max) {
        return -3;
    }

    const uint32_t n_batch = llama_n_batch(ctx);
    if (static_cast<uint32_t>(n_draft) + 1u > n_batch) {
        return -4;
    }

    const struct llama_model * model = llama_get_model(ctx);
    const struct llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;
    const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    if (n_vocab <= 0) {
        return -5;
    }

    for (int32_t i = 0; i < n_draft; ++i) {
        if (draft_tokens[i] < 0 || draft_tokens[i] >= n_vocab) {
            return -2;
        }
    }

    try {
        BatchGuard guard(llama_batch_init(n_draft, 0, 1));
        llama_batch & batch = guard.batch;
        batch.n_tokens = n_draft;
        for (int32_t i = 0; i < n_draft; ++i) {
            batch.token[i]     = draft_tokens[i];
            batch.pos[i]       = pos_start + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq_id;
            batch.logits[i]    = 1;
        }

        // Append-only decode: never removes or truncates sequence KV entries.
        const int32_t rc = llama_decode(ctx, batch);
        if (rc != 0) {
            return rc < 0 ? rc : (-10 - rc);
        }

        auto argmax_checked = [ctx, n_vocab](int32_t row, llama_token & out_tok) -> bool {
            const float * logits = llama_get_logits_ith(ctx, row);
            if (!logits) {
                return false;
            }
            float best_val = logits[0];
            if (!std::isfinite(best_val)) {
                return false;
            }
            llama_token best_tok = 0;
            for (int32_t v = 1; v < n_vocab; ++v) {
                const float val = logits[v];
                if (!std::isfinite(val)) {
                    return false;
                }
                if (val > best_val) {
                    best_val = val;
                    best_tok = static_cast<llama_token>(v);
                }
            }
            out_tok = best_tok;
            return true;
        };

        // draft_tokens[0] is the committed seed token at pos_start.
        // Verify transitions draft_tokens[i] -> draft_tokens[i+1] against greedy argmax(L_i).
        int32_t accepted = 0;
        for (int32_t i = 0; i < n_draft - 1; ++i) {
            llama_token greedy = -1;
            if (!argmax_checked(i, greedy)) {
                return -6;
            }
            if (greedy == draft_tokens[i + 1]) {
                out_accepted_tokens[accepted++] = draft_tokens[i + 1];
            } else {
                *out_n_accepted = accepted;
                *out_bonus_token = greedy;
                return 0;
            }
        }

        llama_token bonus = -1;
        if (!argmax_checked(n_draft - 1, bonus)) {
            return -6;
        }
        *out_n_accepted = accepted;
        *out_bonus_token = bonus;
        return 0;
    } catch (...) {
        return -99;
    }
}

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
        int32_t              * out_n_best_tokens) {
    if (out_best_branch) {
        *out_best_branch = 0;
    }
    if (out_n_best_tokens) {
        *out_n_best_tokens = 0;
    }
    if (out_branch_scores && n_branches > 0) {
        for (int32_t b = 0; b < n_branches; ++b) {
            out_branch_scores[b] = 0.0;
        }
    }

    if (!ctx || !branch_roots || !out_best_branch) {
        return -1;
    }
    if (n_branches < 1 || n_branches > kMaxTreeBranches ||
        depth < 0 || depth > kMaxTreeDepth || prefix_len < 0) {
        return -2;
    }

    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (root_seq < 0 || static_cast<uint32_t>(root_seq) >= n_seq_max) {
        return -3;
    }
    if (n_branches > 1) {
        if (static_cast<uint64_t>(root_seq) + static_cast<uint64_t>(n_branches) >=
            static_cast<uint64_t>(n_seq_max)) {
            return -3;
        }
    }

    const uint32_t n_batch = llama_n_batch(ctx);
    if (static_cast<uint32_t>(n_branches) > n_batch) {
        return -4;
    }

    const struct llama_model * model = llama_get_model(ctx);
    const struct llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;
    const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    if (n_vocab <= 0) {
        return -5;
    }

    for (int32_t b = 0; b < n_branches; ++b) {
        if (branch_roots[b] < 0 || branch_roots[b] >= n_vocab) {
            return -2;
        }
    }

    // Matched flat baseline for depth == 0.
    if (depth == 0) {
        *out_best_branch = 0;
        if (out_n_best_tokens) {
            *out_n_best_tokens = 0;
        }
        return 0;
    }

    if (n_branches > 1 && prefix_len > 0 && !ctx->get_cparams().kv_unified) {
        return -5;
    }

    try {
        std::vector<llama_seq_id> active_seqs(static_cast<size_t>(n_branches), root_seq);
        if (n_branches > 1) {
            for (int32_t b = 0; b < n_branches; ++b) {
                const llama_seq_id child = static_cast<llama_seq_id>(root_seq + 1 + b);
                active_seqs[static_cast<size_t>(b)] = child;
                if (prefix_len > 0) {
                    const int32_t frc = cyber_llama_fork_shared_prefix(
                            ctx, root_seq, child, 0, prefix_len);
                    if (frc != 0) {
                        return frc;
                    }
                }
            }
        }

        std::vector<llama_token> cur_tokens(branch_roots, branch_roots + n_branches);
        std::vector<std::vector<llama_token>> branch_tokens(static_cast<size_t>(n_branches));
        for (int32_t b = 0; b < n_branches; ++b) {
            branch_tokens[static_cast<size_t>(b)].reserve(static_cast<size_t>(depth));
        }

        std::vector<double> sum_logprob(static_cast<size_t>(n_branches), 0.0);
        std::vector<double> sum_wiener(static_cast<size_t>(n_branches), 0.0);

        BatchGuard guard(llama_batch_init(n_branches, 0, 1));
        llama_batch & batch = guard.batch;

        for (int32_t d = 0; d < depth; ++d) {
            batch.n_tokens = n_branches;
            for (int32_t b = 0; b < n_branches; ++b) {
                const llama_token tok = cur_tokens[static_cast<size_t>(b)];
                batch.token[b]     = tok;
                batch.pos[b]       = prefix_len + d;
                batch.n_seq_id[b]  = 1;
                batch.seq_id[b][0] = active_seqs[static_cast<size_t>(b)];
                batch.logits[b]    = 1;
                branch_tokens[static_cast<size_t>(b)].push_back(tok);
            }

            // Single batched dispatch advances all branches in lockstep.
            const int32_t rc = llama_decode(ctx, batch);
            if (rc != 0) {
                return rc < 0 ? rc : (-10 - rc);
            }

            for (int32_t b = 0; b < n_branches; ++b) {
                const float * logits = llama_get_logits_ith(ctx, b);
                if (!logits) {
                    return -6;
                }

                double max_logit = 0.0;
                llama_token next_tok = 0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    const double val = static_cast<double>(logits[v]);
                    if (!std::isfinite(val)) {
                        return -6;
                    }
                    if (v == 0 || val > max_logit) {
                        max_logit = val;
                        next_tok = static_cast<llama_token>(v);
                    }
                }

                double sum_exp = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    sum_exp += std::exp(static_cast<double>(logits[v]) - max_logit);
                }
                if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
                    return -6;
                }

                const double greedy_logprob = -std::log(sum_exp);
                const double wiener = compute_wiener_flatness_sorted_logits(
                        logits, n_vocab, n_vocab, max_logit);

                sum_logprob[static_cast<size_t>(b)] += greedy_logprob;
                sum_wiener[static_cast<size_t>(b)]  += wiener;
                cur_tokens[static_cast<size_t>(b)]   = next_tok;
            }
        }

        int32_t best_branch = 0;
        double best_score = 0.0;
        std::vector<llama_token> uniq_buf;
        uniq_buf.reserve(static_cast<size_t>(depth));

        for (int32_t b = 0; b < n_branches; ++b) {
            const double mean_logprob = sum_logprob[static_cast<size_t>(b)] / static_cast<double>(depth);
            const double mean_wiener  = sum_wiener[static_cast<size_t>(b)] / static_cast<double>(depth);

            uniq_buf = branch_tokens[static_cast<size_t>(b)];
            std::sort(uniq_buf.begin(), uniq_buf.end());
            uniq_buf.erase(std::unique(uniq_buf.begin(), uniq_buf.end()), uniq_buf.end());
            const double rep_ratio =
                    1.0 - (static_cast<double>(uniq_buf.size()) / static_cast<double>(depth));

            double score = mean_logprob +
                           kTreeWeightWiener * mean_wiener -
                           kTreeWeightRepetition * rep_ratio;
            if (!std::isfinite(score)) {
                return -6;
            }

            if (out_branch_scores) {
                out_branch_scores[b] = score;
            }
            if (b == 0 || score > best_score) {
                best_score = score;
                best_branch = b;
            }
        }

        *out_best_branch = best_branch;
        if (out_best_tokens) {
            const auto & winning = branch_tokens[static_cast<size_t>(best_branch)];
            for (int32_t d = 0; d < depth; ++d) {
                out_best_tokens[d] = winning[static_cast<size_t>(d)];
            }
        }
        if (out_n_best_tokens) {
            *out_n_best_tokens = depth;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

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
        int32_t              * out_steps_taken) {
    if (out_contraction_rho) {
        *out_contraction_rho = 0.0;
    }
    if (out_steps_taken) {
        *out_steps_taken = 0;
    }

    if (!ctx || !init_delta) {
        return -1;
    }
    if (len == 0 || n_embd <= 0 || (len % static_cast<size_t>(n_embd)) != 0) {
        return -2;
    }
    if (max_steps < 0 || max_steps > kMaxLatentSteps) {
        return -2;
    }
    if (!std::isfinite(target_rms) || target_rms <= 0.0) {
        return -2;
    }
    if (il_start < 0 || il_end < il_start) {
        return -2;
    }

    const struct llama_model * model = llama_get_model(ctx);
    if (!model) {
        return -3;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t model_n_embd = llama_model_n_embd(model);
    if (il_end >= n_layer) {
        return -2;
    }
    if (n_embd != model_n_embd) {
        return -3;
    }

    for (size_t i = 0; i < len; ++i) {
        if (!std::isfinite(init_delta[i])) {
            return -2;
        }
    }

    // Exact no-op matched control.
    if (max_steps == 0) {
        return 0;
    }

    try {
        // RAII guard unconditionally clears the active control vector on exit.
        CvecGuard cvec_guard(ctx, n_embd, il_start, il_end);

        std::vector<float> cur(init_delta, init_delta + len);
        const double init_rms = compute_vector_rms(cur);
        if (!(init_rms > 1e-12) || !std::isfinite(init_rms)) {
            return -4;
        }

        // Calibrate initial delta RMS into the stability band [0.85, 1.15] * target_rms.
        const double band_lo = kLatentBandLo * target_rms;
        const double band_hi = kLatentBandHi * target_rms;
        double init_scale = 1.0;
        if (init_rms < band_lo) {
            init_scale = band_lo / init_rms;
        } else if (init_rms > band_hi) {
            init_scale = band_hi / init_rms;
        }
        if (init_scale != 1.0) {
            for (float & x : cur) {
                x = static_cast<float>(static_cast<double>(x) * init_scale);
            }
        }

        std::vector<float> next(len, 0.0f);
        double prev_step_norm = compute_vector_norm(cur);
        double last_rho = 0.0;
        int32_t steps_taken = 0;
        const double conv_tol = 1e-7 * target_rms * std::sqrt(static_cast<double>(len));

        for (int32_t t = 1; t <= max_steps; ++t) {
            const double cur_rms = compute_vector_rms(cur);
            if (!(cur_rms > 1e-12) || !std::isfinite(cur_rms)) {
                return -4;
            }
            const double target_scale = target_rms / cur_rms;

            // Damped Banach fixed-point update:
            //   d_t = (1 - beta) * d_{t-1} + beta * target_rms_scaled(d_{t-1})
            for (size_t i = 0; i < len; ++i) {
                const double d_prev = static_cast<double>(cur[i]);
                const double d_scaled = d_prev * target_scale;
                next[i] = static_cast<float>((1.0 - kLatentBeta) * d_prev + kLatentBeta * d_scaled);
            }

            const double step_norm = compute_diff_norm(next, cur);
            const double rho_t = step_norm / std::max(prev_step_norm, 1e-12);
            if (!std::isfinite(step_norm) || !std::isfinite(rho_t)) {
                return -4;
            }

            const int32_t cvec_rc = llama_set_adapter_cvec(
                    ctx, next.data(), len, n_embd, il_start, il_end);
            if (cvec_rc != 0) {
                return -5;
            }

            cur.swap(next);
            prev_step_norm = step_norm;
            last_rho = rho_t;
            steps_taken = t;

            if (step_norm <= conv_tol) {
                break;
            }
            if (t >= 2 && rho_t >= 1.0) {
                break;
            }
        }

        if (out_contraction_rho) {
            *out_contraction_rho = last_rho;
        }
        if (out_steps_taken) {
            *out_steps_taken = steps_taken;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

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
        int32_t           * out_basin_trap_detected) {
    if (out_entropy_before) {
        *out_entropy_before = 0.0;
    }
    if (out_entropy_after) {
        *out_entropy_after = 0.0;
    }
    if (out_wiener_flatness) {
        *out_wiener_flatness = 0.0;
    }
    if (out_kl_divergence) {
        *out_kl_divergence = 0.0;
    }
    if (out_basin_trap_detected) {
        *out_basin_trap_detected = 0;
    }

    if (!logits || n_vocab <= 0) {
        return -1;
    }
    if (n_prompt < 0 || (n_prompt > 0 && !prompt_tokens)) {
        return -1;
    }
    if (n_bridge < 0 || (n_bridge > 0 && (!bridge_tokens || !bridge_weights))) {
        return -1;
    }
    if (!std::isfinite(echo_penalty) || !std::isfinite(bridge_gain) || !std::isfinite(kl_budget_nats)) {
        return -2;
    }
    if (echo_penalty < 0.0 || bridge_gain < 0.0 || kl_budget_nats < 0.0) {
        return -2;
    }

    try {
        std::vector<llama_token> prompt_unique;
        if (n_prompt > 0) {
            prompt_unique.reserve(static_cast<size_t>(n_prompt));
            for (int32_t i = 0; i < n_prompt; ++i) {
                const llama_token t = prompt_tokens[i];
                if (t >= 0 && t < n_vocab) {
                    prompt_unique.push_back(t);
                }
            }
            std::sort(prompt_unique.begin(), prompt_unique.end());
            prompt_unique.erase(std::unique(prompt_unique.begin(), prompt_unique.end()), prompt_unique.end());
        }

        double h_before = 0.0;
        double echo_mass = 0.0;
        double max_logit_0 = 0.0;
        double sum_exp_0 = 0.0;
        int32_t n_finite = 0;
        const int32_t rc_before = compute_softmax_stats(
                logits, n_vocab, &prompt_unique,
                &h_before, &echo_mass, &max_logit_0, &sum_exp_0, &n_finite);
        if (rc_before != 0) {
            return rc_before;
        }

        const double wiener = compute_wiener_flatness_sorted_logits(
                logits, n_vocab, n_finite, max_logit_0);

        const int32_t trap_detected =
                (h_before < kBasinTrapEntropyNats ||
                 echo_mass > kBasinTrapEchoMass ||
                 wiener < kBasinTrapFlatness) ? 1 : 0;

        if (out_entropy_before) {
            *out_entropy_before = h_before;
        }
        if (out_wiener_flatness) {
            *out_wiener_flatness = wiener;
        }
        if (out_basin_trap_detected) {
            *out_basin_trap_detected = trap_detected;
        }

        // Exact zero change when KL budget is zero.
        if (kl_budget_nats == 0.0) {
            if (out_entropy_after) {
                *out_entropy_after = h_before;
            }
            if (out_kl_divergence) {
                *out_kl_divergence = 0.0;
            }
            return 0;
        }

        const double eff_echo = std::clamp(echo_penalty, 0.0, kMaxEchoPenalty);
        const double eff_gain = std::clamp(bridge_gain, 0.0, kMaxBridgeGain);

        struct SparseDelta {
            llama_token tok;
            double      base_logit;
            double      delta;
        };

        std::vector<std::pair<llama_token, double>> raw_deltas;
        if (trap_detected != 0 && eff_echo > 0.0) {
            raw_deltas.reserve(prompt_unique.size());
            for (llama_token tok : prompt_unique) {
                if (std::isfinite(static_cast<double>(logits[tok]))) {
                    raw_deltas.emplace_back(tok, -eff_echo);
                }
            }
        }

        if (n_bridge > 0 && eff_gain > 0.0) {
            std::vector<std::pair<llama_token, double>> bridge_dedup;
            bridge_dedup.reserve(static_cast<size_t>(n_bridge));
            for (int32_t i = 0; i < n_bridge; ++i) {
                const llama_token t = bridge_tokens[i];
                const double w = static_cast<double>(bridge_weights[i]);
                if (t < 0 || t >= n_vocab || !std::isfinite(w) || w <= 0.0) {
                    continue;
                }
                if (!std::isfinite(static_cast<double>(logits[t]))) {
                    continue;
                }
                bridge_dedup.emplace_back(t, std::clamp(w, 0.0, 1.0));
            }
            std::sort(bridge_dedup.begin(), bridge_dedup.end(),
                    [](const std::pair<llama_token, double> & a,
                       const std::pair<llama_token, double> & b) {
                        if (a.first != b.first) {
                            return a.first < b.first;
                        }
                        return a.second > b.second;
                    });
            llama_token last_tok = -1;
            for (const auto & kv : bridge_dedup) {
                if (kv.first == last_tok) {
                    continue;
                }
                last_tok = kv.first;
                const double bias = std::min(kMaxBridgeGain, eff_gain * kv.second);
                raw_deltas.emplace_back(kv.first, bias);
            }
        }

        // Merge duplicate token entries (e.g., token present in both prompt and bridge).
        std::sort(raw_deltas.begin(), raw_deltas.end(),
                [](const std::pair<llama_token, double> & a,
                   const std::pair<llama_token, double> & b) {
                    return a.first < b.first;
                });

        std::vector<SparseDelta> sparse;
        sparse.reserve(raw_deltas.size());
        for (const auto & kv : raw_deltas) {
            if (!sparse.empty() && sparse.back().tok == kv.first) {
                sparse.back().delta += kv.second;
            } else {
                sparse.push_back(SparseDelta{kv.first, static_cast<double>(logits[kv.first]), kv.second});
            }
        }
        sparse.erase(
                std::remove_if(sparse.begin(), sparse.end(),
                        [](const SparseDelta & sd) { return sd.delta == 0.0; }),
                sparse.end());

        if (sparse.empty()) {
            if (out_entropy_after) {
                *out_entropy_after = h_before;
            }
            if (out_kl_divergence) {
                *out_kl_divergence = 0.0;
            }
            return 0;
        }

        // Build touched-token mask once to compute exact untouched Z_rest and max_rest
        // without subtraction cancellation.
        std::vector<uint8_t> touched(static_cast<size_t>(n_vocab), 0u);
        for (const auto & sd : sparse) {
            touched[static_cast<size_t>(sd.tok)] = 1u;
        }

        double max_rest = -std::numeric_limits<double>::infinity();
        bool has_rest = false;
        double sum_exp_rest = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (touched[static_cast<size_t>(i)] != 0u) {
                continue;
            }
            const double v = static_cast<double>(logits[i]);
            if (!std::isfinite(v)) {
                continue;
            }
            if (!has_rest || v > max_rest) {
                max_rest = v;
                has_rest = true;
            }
            sum_exp_rest += std::exp(v - max_logit_0);
        }

        const double log_z0 = std::log(sum_exp_0);

        auto eval_kl_alpha = [&](double alpha) -> double {
            double max_a = has_rest ? max_rest : -std::numeric_limits<double>::infinity();
            for (const auto & sd : sparse) {
                const double va = sd.base_logit + alpha * sd.delta;
                if (va > max_a) {
                    max_a = va;
                }
            }
            double z_a = has_rest ? (sum_exp_rest * std::exp(max_logit_0 - max_a)) : 0.0;
            double weighted_delta = 0.0;
            for (const auto & sd : sparse) {
                const double va = sd.base_logit + alpha * sd.delta;
                const double e = std::exp(va - max_a);
                z_a += e;
                weighted_delta += e * (alpha * sd.delta);
            }
            if (!(z_a > 0.0) || !std::isfinite(z_a) || !std::isfinite(weighted_delta)) {
                return std::numeric_limits<double>::infinity();
            }
            // KL(q_alpha || p_0) = E_{q_alpha}[alpha * delta] - (max_a - max_0) - log(Z_a) + log(Z_0)
            double kl = (weighted_delta / z_a) - ((max_a - max_logit_0) + std::log(z_a) - log_z0);
            if (kl < 0.0 && kl > -1e-12) {
                kl = 0.0;
            }
            return kl;
        };

        // Exact binary search for largest alpha in [0.0, 1.0] within kl_budget_nats.
        double alpha = 1.0;
        if (eval_kl_alpha(1.0) > kl_budget_nats) {
            double lo = 0.0;
            double hi = 1.0;
            for (int32_t iter = 0; iter < kKlBinarySearchIters; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (eval_kl_alpha(mid) <= kl_budget_nats) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            alpha = lo;
        }

        auto compute_quantized_kl = [&](double a) -> double {
            double max_a = has_rest ? max_rest : -std::numeric_limits<double>::infinity();
            for (const auto & sd : sparse) {
                const double adj = std::clamp(
                        sd.base_logit + a * sd.delta,
                        -static_cast<double>(FLT_MAX),
                        static_cast<double>(FLT_MAX));
                const double va = static_cast<double>(static_cast<float>(adj));
                if (va > max_a) {
                    max_a = va;
                }
            }
            double z_a = has_rest ? (sum_exp_rest * std::exp(max_logit_0 - max_a)) : 0.0;
            double weighted_diff = 0.0;
            for (const auto & sd : sparse) {
                const double adj = std::clamp(
                        sd.base_logit + a * sd.delta,
                        -static_cast<double>(FLT_MAX),
                        static_cast<double>(FLT_MAX));
                const double va = static_cast<double>(static_cast<float>(adj));
                const double e = std::exp(va - max_a);
                z_a += e;
                weighted_diff += e * (va - sd.base_logit);
            }
            if (!(z_a > 0.0) || !std::isfinite(z_a) || !std::isfinite(weighted_diff)) {
                return std::numeric_limits<double>::infinity();
            }
            double kl = (weighted_diff / z_a) - ((max_a - max_logit_0) + std::log(z_a) - log_z0);
            if (!std::isfinite(kl) || kl < 0.0) {
                kl = 0.0;
            }
            return kl;
        };

        // Guard against tiny float32 rounding pushing KL slightly over budget.
        double actual_kl = compute_quantized_kl(alpha);
        for (int32_t shrink = 0; shrink < 8 && actual_kl > kl_budget_nats && alpha > 0.0; ++shrink) {
            alpha *= 0.99;
            actual_kl = compute_quantized_kl(alpha);
        }
        if (actual_kl > kl_budget_nats) {
            alpha = 0.0;
            actual_kl = 0.0;
        }

        if (alpha > 0.0) {
            for (const auto & sd : sparse) {
                const double adj = std::clamp(
                        sd.base_logit + alpha * sd.delta,
                        -static_cast<double>(FLT_MAX),
                        static_cast<double>(FLT_MAX));
                logits[sd.tok] = static_cast<float>(adj);
            }
        }

        double h_after = h_before;
        if (alpha > 0.0) {
            const int32_t rc_after = compute_softmax_stats(
                    logits, n_vocab, nullptr, &h_after, nullptr, nullptr, nullptr, nullptr);
            if (rc_after != 0) {
                return rc_after;
            }
        }

        if (out_entropy_after) {
            *out_entropy_after = h_after;
        }
        if (out_kl_divergence) {
            *out_kl_divergence = actual_kl;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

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
        int32_t           * out_masked_count) {
    if (out_kl_divergence) {
        *out_kl_divergence = 0.0;
    }
    if (out_entropy_after) {
        *out_entropy_after = 0.0;
    }
    if (out_masked_count) {
        *out_masked_count = 0;
    }

    if (!logits_main || !logits_basin || n_vocab <= 0) {
        return -1;
    }
    if (n_banned < 0 || (n_banned > 0 && !banned_tokens)) {
        return -1;
    }
    if (!std::isfinite(contrast_lambda) || contrast_lambda < 0.0) {
        return -2;
    }
    if (!std::isfinite(plausibility_alpha) || plausibility_alpha < 0.0 || plausibility_alpha > 1.0) {
        return -2;
    }
    if (!std::isfinite(kl_budget_nats) || kl_budget_nats < 0.0) {
        return -2;
    }

    int32_t n_finite_main = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double vm = static_cast<double>(logits_main[i]);
        const double vb = static_cast<double>(logits_basin[i]);
        if (std::isnan(vm) || (std::isinf(vm) && vm > 0.0)) {
            return -2;
        }
        if (std::isnan(vb) || (std::isinf(vb) && vb > 0.0)) {
            return -2;
        }
        if (std::isfinite(vm)) {
            ++n_finite_main;
        }
    }
    if (n_finite_main == 0) {
        return -3;
    }

    try {
        std::vector<uint8_t> is_banned(static_cast<size_t>(n_vocab), 0u);
        int32_t newly_banned = 0;
        for (int32_t i = 0; i < n_banned; ++i) {
            const llama_token t = banned_tokens[i];
            if (t < 0 || t >= n_vocab) {
                continue;
            }
            if (is_banned[static_cast<size_t>(t)] == 0u) {
                is_banned[static_cast<size_t>(t)] = 1u;
                if (std::isfinite(static_cast<double>(logits_main[t]))) {
                    ++newly_banned;
                }
            }
        }

        // Fail closed before mutating logits_main if banning eliminates all support.
        const int32_t n_surviving = n_finite_main - newly_banned;
        if (n_surviving <= 0) {
            return -4;
        }

        // Compute max-shifted softmax over the surviving finite unbanned support.
        double max_logit_0 = 0.0;
        bool has_max = false;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (is_banned[static_cast<size_t>(i)] != 0u) {
                continue;
            }
            const double v = static_cast<double>(logits_main[i]);
            if (!std::isfinite(v)) {
                continue;
            }
            if (!has_max || v > max_logit_0) {
                max_logit_0 = v;
                has_max = true;
            }
        }
        if (!has_max) {
            return -4;
        }

        double sum_exp_0 = 0.0;
        double weighted_shift_0 = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (is_banned[static_cast<size_t>(i)] != 0u) {
                continue;
            }
            const double v = static_cast<double>(logits_main[i]);
            if (!std::isfinite(v)) {
                continue;
            }
            const double s = v - max_logit_0;
            const double e = std::exp(s);
            sum_exp_0 += e;
            weighted_shift_0 += e * s;
        }
        if (!(sum_exp_0 > 0.0) || !std::isfinite(sum_exp_0) || !std::isfinite(weighted_shift_0)) {
            return -4;
        }

        double h_surv = std::log(sum_exp_0) - (weighted_shift_0 / sum_exp_0);
        if (!std::isfinite(h_surv) || h_surv < 0.0) {
            h_surv = 0.0;
        }
        const double max_h_surv = std::log(static_cast<double>(n_surviving));
        if (h_surv > max_h_surv) {
            h_surv = max_h_surv;
        }

        // Apply -INFINITY bans cleanly to newly banned finite tokens.
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (is_banned[static_cast<size_t>(i)] != 0u &&
                std::isfinite(static_cast<double>(logits_main[i]))) {
                logits_main[i] = -std::numeric_limits<float>::infinity();
            }
        }

        if (out_masked_count) {
            *out_masked_count = newly_banned;
        }

        const double eff_lambda = std::clamp(contrast_lambda, 0.0, kMaxContrastLambda);
        if (kl_budget_nats == 0.0 || eff_lambda == 0.0) {
            if (out_kl_divergence) {
                *out_kl_divergence = 0.0;
            }
            if (out_entropy_after) {
                *out_entropy_after = h_surv;
            }
            return 0;
        }

        // Adaptive plausibility threshold: p_main[v] >= alpha * max(p_main)
        // is equivalent to exp(logits_main[v] - max_logit_0) >= plausibility_alpha.
        struct SparseDelta {
            llama_token tok;
            double      base_logit;
            double      delta;
        };

        std::vector<SparseDelta> sparse;
        std::vector<uint8_t> touched(static_cast<size_t>(n_vocab), 0u);
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (is_banned[static_cast<size_t>(i)] != 0u) {
                continue;
            }
            const double vm = static_cast<double>(logits_main[i]);
            const double vb = static_cast<double>(logits_basin[i]);
            if (!std::isfinite(vm) || !std::isfinite(vb)) {
                continue;
            }
            const double rel_prob = std::exp(vm - max_logit_0);
            if (rel_prob < plausibility_alpha) {
                continue;
            }
            const double delta = eff_lambda * (vm - vb);
            if (delta != 0.0 && std::isfinite(delta)) {
                sparse.push_back(SparseDelta{static_cast<llama_token>(i), vm, delta});
                touched[static_cast<size_t>(i)] = 1u;
            }
        }

        if (sparse.empty()) {
            if (out_kl_divergence) {
                *out_kl_divergence = 0.0;
            }
            if (out_entropy_after) {
                *out_entropy_after = h_surv;
            }
            return 0;
        }

        double max_rest = -std::numeric_limits<double>::infinity();
        bool has_rest = false;
        double sum_exp_rest = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (is_banned[static_cast<size_t>(i)] != 0u || touched[static_cast<size_t>(i)] != 0u) {
                continue;
            }
            const double v = static_cast<double>(logits_main[i]);
            if (!std::isfinite(v)) {
                continue;
            }
            if (!has_rest || v > max_rest) {
                max_rest = v;
                has_rest = true;
            }
            sum_exp_rest += std::exp(v - max_logit_0);
        }

        const double log_z0 = std::log(sum_exp_0);

        auto eval_kl_gamma = [&](double gamma) -> double {
            double max_g = has_rest ? max_rest : -std::numeric_limits<double>::infinity();
            for (const auto & sd : sparse) {
                const double vg = sd.base_logit + gamma * sd.delta;
                if (vg > max_g) {
                    max_g = vg;
                }
            }
            double z_g = has_rest ? (sum_exp_rest * std::exp(max_logit_0 - max_g)) : 0.0;
            double weighted_delta = 0.0;
            for (const auto & sd : sparse) {
                const double vg = sd.base_logit + gamma * sd.delta;
                const double e = std::exp(vg - max_g);
                z_g += e;
                weighted_delta += e * (gamma * sd.delta);
            }
            if (!(z_g > 0.0) || !std::isfinite(z_g) || !std::isfinite(weighted_delta)) {
                return std::numeric_limits<double>::infinity();
            }
            double kl = (weighted_delta / z_g) - ((max_g - max_logit_0) + std::log(z_g) - log_z0);
            if (kl < 0.0 && kl > -1e-12) {
                kl = 0.0;
            }
            return kl;
        };

        double gamma = 1.0;
        if (eval_kl_gamma(1.0) > kl_budget_nats) {
            double lo = 0.0;
            double hi = 1.0;
            for (int32_t iter = 0; iter < kKlBinarySearchIters; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (eval_kl_gamma(mid) <= kl_budget_nats) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            gamma = lo;
        }

        auto compute_quantized_kl = [&](double g) -> double {
            double max_g = has_rest ? max_rest : -std::numeric_limits<double>::infinity();
            for (const auto & sd : sparse) {
                const double adj = std::clamp(
                        sd.base_logit + g * sd.delta,
                        -static_cast<double>(FLT_MAX),
                        static_cast<double>(FLT_MAX));
                const double vg = static_cast<double>(static_cast<float>(adj));
                if (vg > max_g) {
                    max_g = vg;
                }
            }
            double z_g = has_rest ? (sum_exp_rest * std::exp(max_logit_0 - max_g)) : 0.0;
            double weighted_diff = 0.0;
            for (const auto & sd : sparse) {
                const double adj = std::clamp(
                        sd.base_logit + g * sd.delta,
                        -static_cast<double>(FLT_MAX),
                        static_cast<double>(FLT_MAX));
                const double vg = static_cast<double>(static_cast<float>(adj));
                const double e = std::exp(vg - max_g);
                z_g += e;
                weighted_diff += e * (vg - sd.base_logit);
            }
            if (!(z_g > 0.0) || !std::isfinite(z_g) || !std::isfinite(weighted_diff)) {
                return std::numeric_limits<double>::infinity();
            }
            double kl = (weighted_diff / z_g) - ((max_g - max_logit_0) + std::log(z_g) - log_z0);
            if (!std::isfinite(kl) || kl < 0.0) {
                kl = 0.0;
            }
            return kl;
        };

        double actual_kl = compute_quantized_kl(gamma);
        for (int32_t shrink = 0; shrink < 8 && actual_kl > kl_budget_nats && gamma > 0.0; ++shrink) {
            gamma *= 0.99;
            actual_kl = compute_quantized_kl(gamma);
        }
        if (actual_kl > kl_budget_nats) {
            gamma = 0.0;
            actual_kl = 0.0;
        }

        if (gamma > 0.0) {
            for (const auto & sd : sparse) {
                const double adj = std::clamp(
                        sd.base_logit + gamma * sd.delta,
                        -static_cast<double>(FLT_MAX),
                        static_cast<double>(FLT_MAX));
                logits_main[sd.tok] = static_cast<float>(adj);
            }
        }

        double h_after = h_surv;
        if (gamma > 0.0) {
            const int32_t rc_after = compute_softmax_stats(
                    logits_main, n_vocab, nullptr, &h_after, nullptr, nullptr, nullptr, nullptr);
            if (rc_after != 0) {
                return rc_after;
            }
        }

        if (out_kl_divergence) {
            *out_kl_divergence = actual_kl;
        }
        if (out_entropy_after) {
            *out_entropy_after = h_after;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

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
        int32_t              * out_n_accepted) {
    if (out_n_emitted) {
        *out_n_emitted = 0;
    }
    if (out_n_drafted) {
        *out_n_drafted = 0;
    }
    if (out_n_accepted) {
        *out_n_accepted = 0;
    }

    if (!ctx || !io_adaptive_k || !out_tokens || !out_n_emitted) {
        return -1;
    }
    if (n_history < 0 || (n_history > 0 && !history)) {
        return -1;
    }
    if (max_draft_k < 1 || max_draft_k > kMaxVerifyDraft || pos_start < 0) {
        return -2;
    }

    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (seq_id < 0 || static_cast<uint32_t>(seq_id) >= n_seq_max) {
        return -3;
    }

    const int32_t k = std::clamp(*io_adaptive_k, 1, max_draft_k);
    *io_adaptive_k = k;

    if (n_history == 0) {
        return 0;
    }

    try {
        const llama_token seed = history[n_history - 1];
        const uint32_t n_batch = llama_n_batch(ctx);

        int32_t draft_cap = 0;
        if (k > 1 && n_batch >= 3u) {
            draft_cap = std::min(k, kMaxVerifyDraft - 1);
            draft_cap = std::min(draft_cap, static_cast<int32_t>(n_batch) - 2);
        }

        std::vector<llama_token> drafted;
        int32_t n_drafted = 0;
        if (draft_cap > 0) {
            drafted.resize(static_cast<size_t>(draft_cap), -1);
            PromptLookupDrafter::Config cfg;
            cfg.max_draft = draft_cap;
            PromptLookupDrafter drafter(cfg);
            n_drafted = drafter.propose(history, n_history, drafted.data(), draft_cap);
            if (n_drafted < 0) {
                n_drafted = 0;
            }
            if (n_drafted > draft_cap) {
                n_drafted = draft_cap;
            }
        }

        // Zero speculative waste: fall back to a clean 1-token AR decode.
        if (k <= 1 || n_drafted == 0) {
            llama_token dummy_accepted = -1;
            int32_t n_acc = 0;
            llama_token bonus = -1;
            const int32_t rc = speculative_verify_step(
                    ctx, seq_id, pos_start, &seed, 1,
                    &dummy_accepted, &n_acc, &bonus);
            if (rc != 0) {
                return rc;
            }
            out_tokens[0] = bonus;
            *out_n_emitted = 1;
            if (out_n_drafted) {
                *out_n_drafted = 0;
            }
            if (out_n_accepted) {
                *out_n_accepted = 0;
            }
            return 0;
        }

        std::vector<llama_token> verify_buf(static_cast<size_t>(1 + n_drafted), -1);
        verify_buf[0] = seed;
        for (int32_t i = 0; i < n_drafted; ++i) {
            verify_buf[static_cast<size_t>(1 + i)] = drafted[static_cast<size_t>(i)];
        }

        std::vector<llama_token> accepted_buf(static_cast<size_t>(n_drafted), -1);
        int32_t n_acc = 0;
        llama_token bonus = -1;
        const int32_t rc = speculative_verify_step(
                ctx, seq_id, pos_start,
                verify_buf.data(), 1 + n_drafted,
                accepted_buf.data(), &n_acc, &bonus);
        if (rc != 0) {
            return rc;
        }

        for (int32_t i = 0; i < n_acc; ++i) {
            out_tokens[i] = accepted_buf[static_cast<size_t>(i)];
        }
        out_tokens[n_acc] = bonus;

        *out_n_emitted = n_acc + 1;
        if (out_n_drafted) {
            *out_n_drafted = n_drafted;
        }
        if (out_n_accepted) {
            *out_n_accepted = n_acc;
        }

        // AIMD update based on speculative acceptance rate.
        if (n_acc * 2 >= n_drafted) {
            *io_adaptive_k = std::min(max_draft_k, k + 1);
        } else {
            *io_adaptive_k = std::max(1, k / 2);
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

// Pure orthogonal-cvec projection + dense layer-layout builder. Split out of
// apply_orthogonal_cvec so unit tests can verify the nonzero dense layer
// mapping and Kahan-Parlett orthogonalization without a live model.
//
// Input slice layout:
//   - one slice (len == n_embd): the single orthogonal direction is broadcast
//     across every layer in [il_start, il_end]
//   - one slice per layer in range
//     (len == (il_end - il_start + 1) * n_embd): slice s is applied to layer
//     il_start + s
//   - anything else fails closed with -2
// Output dense buffer uses llama_adapter_cvec::apply() absolute layer layout:
// layer il occupies [ (il - 1) * n_embd, il * n_embd ) and is sized il_end *
// n_embd so llama_set_adapter_cvec() actually writes layers [il_start, il_end].
// Fails closed with -4 when the specialist direction is fully orthogonalized
// away / zero-projected (never install a silent zero cvec).
int32_t orthogonal_cvec_build_dense(
        const float          * specialist_vec,
        const float          * base_hidden,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end,
        double                 max_norm_ratio,
        std::vector<float>   & dense,
        double               * out_ortho_cosine,
        double               * out_applied_norm) {
    if (out_ortho_cosine) {
        *out_ortho_cosine = 0.0;
    }
    if (out_applied_norm) {
        *out_applied_norm = 0.0;
    }
    if (!specialist_vec || !base_hidden) {
        return -1;
    }
    if (len == 0 || n_embd <= 0 || (len % static_cast<size_t>(n_embd)) != 0) {
        return -2;
    }
    if (il_start < 0 || il_end < il_start) {
        return -2;
    }
    if (!std::isfinite(max_norm_ratio) || max_norm_ratio < 0.0) {
        return -2;
    }
    for (size_t i = 0; i < len; ++i) {
        if (!std::isfinite(specialist_vec[i]) || !std::isfinite(base_hidden[i])) {
            return -2;
        }
    }

    try {
        const double eff_ratio = std::clamp(max_norm_ratio, 0.0, kMaxOrthoNormRatio);
        const size_t n_slices = len / static_cast<size_t>(n_embd);
        const size_t width = static_cast<size_t>(n_embd);
        const size_t layer_range = static_cast<size_t>(il_end - il_start + 1);

        const bool broadcast_single = (n_slices == 1);
        if (!broadcast_single && n_slices != layer_range) {
            return -2;
        }
        if (il_end < 1) {
            // layer 0 has no control-vector tensor in llama_adapter_cvec
            return -2;
        }

        std::vector<float> v_perp(n_slices * width, 0.0f);
        std::vector<double> w(width, 0.0);

        double max_ortho_cosine = 0.0;
        double max_applied_norm = 0.0;
        bool any_nonzero_slice = false;

        for (size_t s = 0; s < n_slices; ++s) {
            const size_t off = s * width;
            double h_sq = 0.0;
            double v_sq = 0.0;
            double vh = 0.0;
            for (size_t i = 0; i < width; ++i) {
                const double h_i = static_cast<double>(base_hidden[off + i]);
                const double v_i = static_cast<double>(specialist_vec[off + i]);
                h_sq += h_i * h_i;
                v_sq += v_i * v_i;
                vh += v_i * h_i;
            }

            const double h_norm = std::sqrt(h_sq);
            if (!(h_norm > 1e-12) || !std::isfinite(h_norm) || !std::isfinite(vh)) {
                return -4;
            }
            const double v_norm = std::sqrt(v_sq);

            // Gram-Schmidt projection in double precision.
            const double proj1 = vh / h_sq;
            for (size_t i = 0; i < width; ++i) {
                const double h_i = static_cast<double>(base_hidden[off + i]);
                const double v_i = static_cast<double>(specialist_vec[off + i]);
                w[i] = v_i - proj1 * h_i;
            }

            // One re-orthogonalization pass (Kahan-Parlett) to keep |cos| < 1e-6.
            double wh = 0.0;
            for (size_t i = 0; i < width; ++i) {
                wh += w[i] * static_cast<double>(base_hidden[off + i]);
            }
            const double proj2 = wh / h_sq;
            double perp_sq_d = 0.0;
            for (size_t i = 0; i < width; ++i) {
                const double h_i = static_cast<double>(base_hidden[off + i]);
                w[i] -= proj2 * h_i;
                perp_sq_d += w[i] * w[i];
            }

            const double perp_norm_d = std::sqrt(perp_sq_d);
            const double cap = eff_ratio * h_norm;
            if (!std::isfinite(perp_norm_d) ||
                perp_norm_d <= 1e-12 * std::max(v_norm, 1e-12) ||
                cap <= 0.0) {
                continue;
            }

            if (perp_norm_d > cap) {
                const double sc = cap / perp_norm_d;
                for (size_t i = 0; i < width; ++i) {
                    w[i] *= sc;
                }
            }

            for (size_t i = 0; i < width; ++i) {
                v_perp[off + i] = static_cast<float>(w[i]);
            }

            auto measure_slice = [&]() -> std::pair<double, double> {
                double n_sq = 0.0;
                double dot = 0.0;
                for (size_t i = 0; i < width; ++i) {
                    const double pf = static_cast<double>(v_perp[off + i]);
                    const double hf = static_cast<double>(base_hidden[off + i]);
                    n_sq += pf * pf;
                    dot += pf * hf;
                }
                const double norm_f = std::sqrt(n_sq);
                double cos_f = 0.0;
                if (norm_f > 1e-12) {
                    cos_f = std::fabs(dot / (norm_f * h_norm));
                }
                return {norm_f, cos_f};
            };

            std::pair<double, double> m = measure_slice();
            // Guard against float32 rounding pushing norm 1 ULP past cap.
            if (m.first > cap && m.first > 0.0) {
                const double shrink = (cap * 0.999999) / m.first;
                for (size_t i = 0; i < width; ++i) {
                    v_perp[off + i] = static_cast<float>(static_cast<double>(v_perp[off + i]) * shrink);
                }
                m = measure_slice();
            }

            if (m.first > 0.0) {
                any_nonzero_slice = true;
            }
            if (m.first > max_applied_norm) {
                max_applied_norm = m.first;
            }
            if (m.second > max_ortho_cosine) {
                max_ortho_cosine = m.second;
            }
        }

        if (!any_nonzero_slice || !(max_applied_norm > 0.0)) {
            // The specialist direction was fully orthogonalized away (or the
            // cap was zero), which would silently install a zero cvec while
            // reporting success. Fail closed and leave any active cvec intact.
            return -4;
        }

        // llama_adapter_cvec::apply() expects data laid out by absolute layer
        // index: slice for layer il lives at float offset (il - 1) * n_embd.
        dense.assign(static_cast<size_t>(il_end) * width, 0.0f);
        const int32_t first_layer = std::max<int32_t>(1, il_start);
        for (int32_t il = first_layer; il <= il_end; ++il) {
            const size_t s = broadcast_single
                    ? 0
                    : static_cast<size_t>(il - il_start);
            const size_t src = s * width;
            const size_t dst = static_cast<size_t>(il - 1) * width;
            std::copy(v_perp.begin() + static_cast<ptrdiff_t>(src),
                      v_perp.begin() + static_cast<ptrdiff_t>(src + width),
                      dense.begin() + static_cast<ptrdiff_t>(dst));
        }

        if (out_ortho_cosine) {
            *out_ortho_cosine = max_ortho_cosine;
        }
        if (out_applied_norm) {
            *out_applied_norm = max_applied_norm;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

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
        double               * out_applied_norm) {
    if (out_ortho_cosine) {
        *out_ortho_cosine = 0.0;
    }
    if (out_applied_norm) {
        *out_applied_norm = 0.0;
    }

    if (!ctx) {
        return -1;
    }
    if (!specialist_vec) {
        return llama_set_adapter_cvec(ctx, nullptr, 0, n_embd, il_start, il_end);
    }
    if (!base_hidden) {
        return -1;
    }
    if (len == 0 || n_embd <= 0 || (len % static_cast<size_t>(n_embd)) != 0) {
        return -2;
    }
    if (il_start < 0 || il_end < il_start) {
        return -2;
    }
    if (!std::isfinite(max_norm_ratio) || max_norm_ratio < 0.0) {
        return -2;
    }

    const struct llama_model * model = llama_get_model(ctx);
    if (!model) {
        return -3;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t model_n_embd = llama_model_n_embd(model);
    if (il_end >= n_layer) {
        return -2;
    }
    if (n_embd != model_n_embd) {
        return -3;
    }

    std::vector<float> dense;
    double ortho_cos = 0.0;
    double applied_norm = 0.0;
    const int32_t build_rc = orthogonal_cvec_build_dense(
            specialist_vec, base_hidden, len, n_embd, il_start, il_end,
            max_norm_ratio, dense, &ortho_cos, &applied_norm);
    if (build_rc != 0) {
        return build_rc;
    }

    const int32_t cvec_rc = llama_set_adapter_cvec(
            ctx, dense.data(), dense.size(), n_embd, il_start, il_end);
    if (cvec_rc != 0) {
        return -5;
    }

    if (out_ortho_cosine) {
        *out_ortho_cosine = ortho_cos;
    }
    if (out_applied_norm) {
        *out_applied_norm = applied_norm;
    }
    return 0;
}

// Plan 47 L4: principal-subspace steering. Per-slice projection lives in
// cyber_llama::geometry::subspace_steer_direction (deterministic, norm-capped,
// reorthogonalized); this function only maps slices into the dense absolute
// layer layout expected by llama_adapter_cvec::apply().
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
        SubspaceCvecResult   * out) {
    dense.clear();
    if (out) {
        *out = SubspaceCvecResult{};
    }
    if (!basis || !direction || !base_hidden) {
        return -1;
    }
    if (len == 0 || n_embd <= 0 || (len % static_cast<size_t>(n_embd)) != 0) {
        return -2;
    }
    if (basis_count == 0u || basis_count > 64u) {
        return -2;
    }
    if (il_start < 0 || il_end < il_start || il_end < 1) {
        return -2;
    }
    if (!std::isfinite(max_norm_ratio) || max_norm_ratio < 0.0) {
        return -2;
    }

    try {
        const size_t width = static_cast<size_t>(n_embd);
        const size_t n_slices = len / width;
        const size_t layer_range = static_cast<size_t>(il_end - il_start + 1);
        const bool broadcast_single = (n_slices == 1);
        if (!broadcast_single && n_slices != layer_range) {
            return -2;
        }

        geometry::SubspaceSteerConfig scfg;
        scfg.enabled = true;
        scfg.reorthogonalize = true;
        scfg.project_out_hidden = true;
        scfg.max_norm_ratio = std::clamp(max_norm_ratio, 0.0, kMaxOrthoNormRatio);

        std::vector<float> applied(n_slices * width, 0.0f);
        std::vector<float> delta;
        geometry::SubspaceSteerResult res;

        uint32_t max_rank = 0u;
        double max_norm = 0.0;
        double max_cos = 0.0;
        bool any_nonzero = false;

        for (size_t s = 0; s < n_slices; ++s) {
            const size_t off = s * width;
            const geometry::GeometryStatus gs = geometry::subspace_steer_direction(
                    direction + off, static_cast<uint32_t>(width),
                    basis, basis_count,
                    base_hidden + off, static_cast<uint32_t>(width),
                    scfg, delta, res);
            if (gs == geometry::GeometryStatus::NonFiniteInput) {
                return -2;
            }
            if (gs != geometry::GeometryStatus::Ok) {
                return -4;
            }
            if (res.zero_projection || res.disabled) {
                continue;
            }
            for (size_t i = 0; i < width; ++i) {
                applied[off + i] = delta[i];
            }
            any_nonzero = true;
            max_rank = std::max(max_rank, res.effective_rank);
            max_norm = std::max(max_norm, res.applied_norm);
            max_cos = std::max(max_cos, res.max_hidden_cosine);
            if (res.clamped) {
                if (out) {
                    out->clamped = true;
                }
            }
        }

        if (!any_nonzero) {
            return -4;
        }

        dense.assign(static_cast<size_t>(il_end) * width, 0.0f);
        const int32_t first_layer = std::max<int32_t>(1, il_start);
        for (int32_t il = first_layer; il <= il_end; ++il) {
            const size_t s = broadcast_single
                    ? 0
                    : static_cast<size_t>(il - il_start);
            const size_t src = s * width;
            const size_t dst = static_cast<size_t>(il - 1) * width;
            std::copy(applied.begin() + static_cast<ptrdiff_t>(src),
                      applied.begin() + static_cast<ptrdiff_t>(src + width),
                      dense.begin() + static_cast<ptrdiff_t>(dst));
        }

        if (out) {
            out->effective_rank = max_rank;
            out->applied_norm = max_norm;
            out->max_hidden_cosine = max_cos;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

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
        SubspaceCvecResult   * out) {
    if (out) {
        *out = SubspaceCvecResult{};
    }
    if (!ctx) {
        return -1;
    }
    if (!basis || !direction || !base_hidden) {
        return -1;
    }
    if (len == 0 || n_embd <= 0 || (len % static_cast<size_t>(n_embd)) != 0) {
        return -2;
    }
    if (il_start < 0 || il_end < il_start) {
        return -2;
    }
    if (!std::isfinite(max_norm_ratio) || max_norm_ratio < 0.0) {
        return -2;
    }

    const struct llama_model * model = llama_get_model(ctx);
    if (!model) {
        return -3;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t model_n_embd = llama_model_n_embd(model);
    if (il_end >= n_layer) {
        return -2;
    }
    if (n_embd != model_n_embd) {
        return -3;
    }

    std::vector<float> dense;
    SubspaceCvecResult local;
    const int32_t build_rc = subspace_cvec_build_dense(
            basis, basis_count, direction, base_hidden, len, n_embd,
            il_start, il_end, max_norm_ratio, dense, &local);
    if (build_rc != 0) {
        return build_rc;
    }

    const int32_t cvec_rc = llama_set_adapter_cvec(
            ctx, dense.data(), dense.size(), n_embd, il_start, il_end);
    if (cvec_rc != 0) {
        return -5;
    }

    if (out) {
        *out = local;
    }
    return 0;
}

// Pure guarded DoLa-on-Loops contrast helper shared by the server sampling seam
// and unit tests. Keeps the contrast decision fail-closed: no fabrication when
// shallow logits are absent, and no partial mutation of out_logits when a
// guard fails.
int32_t apply_loop_contrast_guarded(
        const float * logits_deep,
        const float * logits_shallow,
        int32_t       n_vocab,
        double        contrast_beta,
        double        plausibility_alpha,
        double        kl_max,
        float       * out_logits,
        double      * out_kl,
        double      * out_entropy_after,
        int32_t     * out_top_changed) {
    if (out_kl) {
        *out_kl = 0.0;
    }
    if (out_entropy_after) {
        *out_entropy_after = 0.0;
    }
    if (out_top_changed) {
        *out_top_changed = 0;
    }

    if (!logits_deep || !out_logits || n_vocab <= 0) {
        return -1;
    }
    if (!std::isfinite(contrast_beta) || contrast_beta < 0.0 ||
        !std::isfinite(plausibility_alpha) || plausibility_alpha < 0.0 ||
        plausibility_alpha > 1.0 ||
        !std::isfinite(kl_max) || kl_max < 0.0) {
        return -1;
    }
    if (!logits_shallow) {
        return -2; // NODATA:dola-cross-pass-unavailable
    }

    try {
        const size_t n = static_cast<size_t>(n_vocab);
        std::vector<float> tmp(n, 0.0f);
        double kl = 0.0;
        double entropy_after = 0.0;
        int32_t top_changed = 0;

        const int32_t rc = cyber_llama::loop::sample_loop_contrast(
                logits_deep, logits_shallow, n_vocab,
                contrast_beta, plausibility_alpha, kl_max,
                tmp.data(), &kl, &entropy_after, &top_changed);
        if (rc != 0) {
            return -3;
        }

        // Guard: finite outputs, untouched -inf masks, finite KL within cap,
        // entropy finite, and beta=0 exact identity.
        if (!std::isfinite(kl) || kl < -1e-9 || kl > kl_max + 1e-5 ||
            !std::isfinite(entropy_after) || entropy_after < -1e-9 ||
            (top_changed != 0 && top_changed != 1)) {
            return -4;
        }
        for (size_t i = 0; i < n; ++i) {
            const float zd = logits_deep[i];
            const float zo = tmp[i];
            if (std::isnan(zd) || (std::isinf(zd) && zd > 0.0f)) {
                return -4;
            }
            if (std::isinf(zd)) {
                // -inf mask must remain exactly -inf.
                if (!(std::isinf(zo) && zo < 0.0f)) {
                    return -4;
                }
            } else if (!std::isfinite(zo)) {
                return -4;
            }
            if (contrast_beta == 0.0) {
                if (std::memcmp(&zd, &zo, sizeof(float)) != 0) {
                    return -4;
                }
            }
        }
        if (contrast_beta == 0.0 && (kl != 0.0 || top_changed != 0)) {
            return -4;
        }

        std::copy(tmp.begin(), tmp.end(), out_logits);
        if (out_kl) {
            *out_kl = kl;
        }
        if (out_entropy_after) {
            *out_entropy_after = std::max(0.0, entropy_after);
        }
        if (out_top_changed) {
            *out_top_changed = top_changed;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

} // namespace beyond_ar
} // namespace cyber_llama
