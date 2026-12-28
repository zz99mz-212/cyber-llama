// Clean-room deterministic classical-CPU latent tree search / speculative
// planning prototype (R116). C++17 standard library only. No quantum claim.

#include "cyber_llama/latent_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace latent_search {
namespace {

// -----------------------------------------------------------------------------
// Minimal SHA-256 (FIPS 180-4) for canonical result receipts
// -----------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_ += static_cast<uint64_t>(len);
        if (buf_len_ != 0) {
            const size_t need = 64 - buf_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            transform(p);
            p += 64;
            len -= 64;
        }
        if (len != 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    std::string final_hex() {
        const uint64_t total_bits = total_ * 8u;
        uint8_t tail[128];
        size_t tail_len = 0;
        tail[tail_len++] = 0x80u;
        while (((buf_len_ + tail_len) % 64u) != 56u) {
            tail[tail_len++] = 0u;
        }
        for (int i = 7; i >= 0; --i) {
            tail[tail_len++] = static_cast<uint8_t>((total_bits >> (8 * i)) & 0xFFu);
        }
        update(tail, tail_len);

        static const char * hex = "0123456789abcdef";
        std::string out;
        out.resize(64);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte = static_cast<uint8_t>((h_[i] >> (24 - 8 * j)) & 0xFFu);
                out[static_cast<size_t>(i * 8 + j * 2 + 0)] = hex[byte >> 4];
                out[static_cast<size_t>(i * 8 + j * 2 + 1)] = hex[byte & 0x0Fu];
            }
        }
        return out;
    }

private:
    uint32_t h_[8];
    uint64_t total_;
    uint8_t  buf_[64];
    size_t   buf_len_;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_ = 0;
        buf_len_ = 0;
    }

    void transform(const uint8_t block[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
};

void hash_u32(Sha256 & h, uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu)
    };
    h.update(b, 4);
}

void hash_u64(Sha256 & h, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) {
        b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
    h.update(b, 8);
}

void hash_i32(Sha256 & h, int32_t v) {
    hash_u32(h, static_cast<uint32_t>(v));
}

void hash_bool(Sha256 & h, bool v) {
    hash_u32(h, v ? 1u : 0u);
}

void hash_double(Sha256 & h, double v) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v), "IEEE-754 double expected");
    std::memcpy(&bits, &v, sizeof(bits));
    hash_u64(h, bits);
}

void hash_string(Sha256 & h, const std::string & s) {
    hash_u64(h, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
        h.update(s.data(), s.size());
    }
}

std::string compute_receipt_sha256(const SearchResult & r) {
    Sha256 h;
    hash_string(h, "cyber-llama-latent-search-v1");

    hash_u32(h, static_cast<uint32_t>(r.status));
    hash_string(h, r.reason);
    hash_string(h, r.halt_reason);
    hash_u32(h, static_cast<uint32_t>(r.policy));
    hash_bool(h, r.matched_control);
    hash_bool(h, r.cancelled);
    hash_bool(h, r.budget_exhausted);
    hash_bool(h, r.verifier_used);

    hash_u64(h, static_cast<uint64_t>(r.tokens.size()));
    for (int32_t t : r.tokens) {
        hash_i32(h, t);
    }

    hash_double(h, r.score);
    hash_double(h, r.terms.mean_logprob);
    hash_double(h, r.terms.model_uncertainty);
    hash_double(h, r.terms.verifier_utility);
    hash_double(h, r.terms.verifier_uncertainty);
    hash_double(h, r.terms.contradiction);
    hash_double(h, r.terms.repetition_ratio);
    hash_double(h, r.terms.repetition_penalty);
    hash_double(h, r.terms.contradiction_penalty);
    hash_double(h, r.terms.total);

    hash_u64(h, r.stats.nodes_allocated);
    hash_u64(h, r.stats.logits_calls);
    hash_u64(h, r.stats.expansions);
    hash_u64(h, r.stats.verifier_calls);
    hash_u64(h, r.stats.branch_budget_sum);
    hash_u64(h, r.stats.draft_budget_sum);
    hash_u64(h, r.stats.drafted_tokens);
    hash_u64(h, r.stats.accepted_draft_tokens);
    hash_u64(h, r.stats.rejected_drafts);
    hash_u64(h, r.stats.kv_copy_bytes);
    hash_u32(h, r.stats.max_branch_budget_used);
    hash_u32(h, r.stats.max_draft_budget_used);
    hash_u32(h, r.stats.peak_frontier);
    hash_u32(h, r.stats.peak_depth);

    hash_u64(h, static_cast<uint64_t>(r.forks.size()));
    for (const ForkDescriptor & f : r.forks) {
        hash_u32(h, f.parent_node);
        hash_u32(h, f.child_node);
        hash_u32(h, f.shared_prefix_len);
        hash_u32(h, f.branch_index);
        hash_u32(h, f.search_step);
        hash_bool(h, f.kv_copied);
    }

    hash_u64(h, static_cast<uint64_t>(r.rollbacks.size()));
    for (const RollbackDescriptor & rb : r.rollbacks) {
        hash_u32(h, rb.from_node);
        hash_u32(h, rb.to_node);
        hash_u32(h, rb.depth_before);
        hash_u32(h, rb.depth_after);
        hash_u32(h, rb.dropped_frontier_nodes);
        hash_u32(h, rb.arena_nodes_before);
        hash_u32(h, rb.arena_nodes_after);
        hash_u32(h, rb.search_step);
        hash_bool(h, rb.arena_truncated);
        hash_bool(h, rb.kv_copied);
    }
    return h.final_hex();
}

// -----------------------------------------------------------------------------
// Search internals
// -----------------------------------------------------------------------------

constexpr uint32_t kNoParent = 0xFFFFFFFFu;

struct Node {
    uint32_t parent = kNoParent;
    int32_t  token = -1;
    uint32_t depth = 0;
    double   logprob_sum = 0.0;
    double   uncertainty_sum = 0.0;
    double   score = 0.0;
    ScoreBreakdown terms;
    bool     complete = false;
};

struct RankedToken {
    int32_t id;
    double  logit;
};

struct LogitsInfo {
    double   log_z = 0.0;
    double   entropy_norm = 0.0;
    uint32_t finite_count = 0;
};

enum class LogitsResult {
    Ok,
    ModelFailed,
    NonFinite,
    NoSupport,
};

enum class AppendResult {
    Ok,
    BudgetFull,
    ScoreNonFinite,
};

enum class VerifyOutcome {
    Ok,
    Failed,
    NonFinite,
    InvalidRange,
    Uncalibrated,
};

bool finite_nonneg(double x) {
    return std::isfinite(x) && x >= 0.0;
}

bool validate_config(const SearchConfig & cfg) {
    if (cfg.policy != SearchPolicy::GreedyMatchedAR &&
        cfg.policy != SearchPolicy::TreeBeam) {
        return false;
    }
    if (cfg.beam_width == 0 || cfg.beam_width > kMaxBeamWidth) {
        return false;
    }
    if (cfg.max_branch == 0 || cfg.max_branch > kMaxBranch) {
        return false;
    }
    if (cfg.max_tokens > kMaxTokens) {
        return false;
    }
    if (cfg.max_nodes > kMaxNodes) {
        return false;
    }
    if (cfg.max_verifier_calls > kMaxVerifierCalls) {
        return false;
    }
    if (cfg.max_draft_tokens > kMaxDraftTokens) {
        return false;
    }
    if (cfg.repetition_window > kMaxRepetitionWindow) {
        return false;
    }
    if (!finite_nonneg(cfg.logprob_weight) ||
        !finite_nonneg(cfg.verifier_weight) ||
        !finite_nonneg(cfg.uncertainty_weight) ||
        !finite_nonneg(cfg.repetition_weight) ||
        !finite_nonneg(cfg.contradiction_weight)) {
        return false;
    }
    if (cfg.has_early_stop_score && !std::isfinite(cfg.early_stop_score)) {
        return false;
    }
    if (cfg.policy == SearchPolicy::GreedyMatchedAR && cfg.require_verifier) {
        return false;
    }
    return true;
}

LogitsResult evaluate_logits(const TransitionModel & model,
                             const std::vector<int32_t> & prefix,
                             uint32_t vocab,
                             std::vector<double> & logits,
                             LogitsInfo & info,
                             std::string & detail) {
    logits.clear();
    const bool ok = model.next_logits(
            prefix.empty() ? nullptr : prefix.data(),
            static_cast<uint32_t>(prefix.size()),
            logits);
    if (!ok) {
        detail = "model-returned-false";
        return LogitsResult::ModelFailed;
    }
    if (logits.size() != static_cast<size_t>(vocab)) {
        detail = "model-logits-size-mismatch";
        return LogitsResult::ModelFailed;
    }

    double max_logit = -std::numeric_limits<double>::infinity();
    uint32_t finite_count = 0;
    for (double v : logits) {
        if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
            detail = "model-logit-nonfinite";
            return LogitsResult::NonFinite;
        }
        if (!std::isinf(v)) {
            if (finite_count == 0 || v > max_logit) {
                max_logit = v;
            }
            ++finite_count;
        }
    }
    if (finite_count == 0) {
        detail = "model-no-finite-support";
        return LogitsResult::NoSupport;
    }

    double sum = 0.0;
    for (double v : logits) {
        if (!std::isinf(v)) {
            sum += std::exp(v - max_logit);
        }
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        detail = "softmax-nonfinite";
        return LogitsResult::NonFinite;
    }
    const double log_z = max_logit + std::log(sum);
    if (!std::isfinite(log_z)) {
        detail = "log-z-nonfinite";
        return LogitsResult::NonFinite;
    }

    double entropy = 0.0;
    for (double v : logits) {
        if (!std::isinf(v)) {
            const double p = std::exp(v - max_logit) / sum;
            if (p > 0.0) {
                const double lp = v - log_z;
                if (!std::isfinite(lp)) {
                    detail = "logprob-nonfinite";
                    return LogitsResult::NonFinite;
                }
                entropy -= p * lp;
            }
        }
    }
    if (!std::isfinite(entropy)) {
        detail = "entropy-nonfinite";
        return LogitsResult::NonFinite;
    }
    if (entropy < 0.0) {
        entropy = 0.0;
    }
    double entropy_norm = 0.0;
    if (finite_count > 1) {
        entropy_norm = entropy / std::log(static_cast<double>(finite_count));
        if (!std::isfinite(entropy_norm)) {
            entropy_norm = 0.0;
        }
        if (entropy_norm < 0.0) entropy_norm = 0.0;
        if (entropy_norm > 1.0) entropy_norm = 1.0;
    }

    info.log_z = log_z;
    info.entropy_norm = entropy_norm;
    info.finite_count = finite_count;
    detail.clear();
    return LogitsResult::Ok;
}

struct Engine {
    const TransitionModel & model;
    const SearchConfig & cfg;
    const CandidateVerifier * verifier;
    const CancelSignal * cancel;
    SearchResult & out;
    uint32_t vocab;
    bool verifier_needed;
    std::vector<Node> nodes;
    SearchStatus status = SearchStatus::Ok;

    Engine(const TransitionModel & model_,
           const SearchConfig & cfg_,
           const CandidateVerifier * verifier_,
           const CancelSignal * cancel_,
           SearchResult & out_,
           uint32_t vocab_,
           bool verifier_needed_)
        : model(model_), cfg(cfg_), verifier(verifier_), cancel(cancel_),
          out(out_), vocab(vocab_), verifier_needed(verifier_needed_) {
        const uint32_t reserve_n = std::min<uint32_t>(cfg.max_nodes, 256u);
        nodes.reserve(reserve_n);
    }

    bool is_cancelled() const {
        return cancel != nullptr && cancel->cancelled();
    }

    void set_error(SearchStatus st, const char * halt_detail) {
        status = st;
        out.halt_reason = halt_detail != nullptr ? halt_detail : "";
    }

    void build_path(uint32_t id, std::vector<int32_t> & path) const {
        path.clear();
        uint32_t guard = 0;
        while (id != kNoParent && id < nodes.size()) {
            const Node & n = nodes[id];
            if (n.token >= 0) {
                path.push_back(n.token);
            }
            id = n.parent;
            if (++guard > nodes.size()) {
                break;
            }
        }
        std::reverse(path.begin(), path.end());
    }

    double repetition_ratio(const std::vector<int32_t> & path) const {
        if (path.size() <= 1 || cfg.repetition_window == 0) {
            return 0.0;
        }
        uint64_t repeats = 0;
        for (size_t i = 1; i < path.size(); ++i) {
            const size_t lo = (i > cfg.repetition_window)
                    ? (i - cfg.repetition_window) : 0u;
            bool repeated = false;
            for (size_t j = lo; j < i; ++j) {
                if (path[j] == path[i]) {
                    repeated = true;
                    break;
                }
            }
            if (repeated) {
                ++repeats;
            }
        }
        return static_cast<double>(repeats) / static_cast<double>(path.size());
    }

    bool make_terms(uint32_t depth,
                    double logprob_sum,
                    double uncertainty_sum,
                    double repetition_ratio_value,
                    const VerifierOutput * vo,
                    ScoreBreakdown & t) const {
        t = ScoreBreakdown{};
        const double inv_depth = depth > 0 ? (1.0 / static_cast<double>(depth)) : 0.0;
        t.mean_logprob = logprob_sum * inv_depth;
        t.model_uncertainty = uncertainty_sum * inv_depth;
        if (vo != nullptr) {
            t.verifier_utility = vo->utility;
            t.verifier_uncertainty = vo->uncertainty;
            t.contradiction = vo->contradiction;
        }
        t.repetition_ratio = repetition_ratio_value;
        t.repetition_penalty = cfg.repetition_weight * t.repetition_ratio;
        t.contradiction_penalty = cfg.contradiction_weight * t.contradiction;
        t.total = cfg.logprob_weight * t.mean_logprob
                + cfg.verifier_weight * t.verifier_utility
                - cfg.uncertainty_weight * (t.model_uncertainty + t.verifier_uncertainty)
                - t.repetition_penalty
                - t.contradiction_penalty;
        const double vals[] = {
            t.mean_logprob, t.model_uncertainty, t.verifier_utility,
            t.verifier_uncertainty, t.contradiction, t.repetition_ratio,
            t.repetition_penalty, t.contradiction_penalty, t.total
        };
        for (double v : vals) {
            if (!std::isfinite(v)) {
                return false;
            }
        }
        return true;
    }

    AppendResult append_node(uint32_t parent,
                             int32_t token,
                             uint32_t depth,
                             double logprob_sum,
                             double uncertainty_sum,
                             double repetition_ratio_value,
                             const VerifierOutput * vo,
                             bool complete,
                             uint32_t branch_index,
                             uint32_t search_step,
                             bool record_fork,
                             uint32_t & out_id) {
        if (nodes.size() >= static_cast<size_t>(cfg.max_nodes)) {
            return AppendResult::BudgetFull;
        }
        ScoreBreakdown terms;
        if (!make_terms(depth, logprob_sum, uncertainty_sum,
                        repetition_ratio_value, vo, terms)) {
            return AppendResult::ScoreNonFinite;
        }
        const uint32_t parent_depth = parent < nodes.size() ? nodes[parent].depth : 0u;
        Node n;
        n.parent = parent;
        n.token = token;
        n.depth = depth;
        n.logprob_sum = logprob_sum;
        n.uncertainty_sum = uncertainty_sum;
        n.score = terms.total;
        n.terms = terms;
        n.complete = complete;
        const uint32_t id = static_cast<uint32_t>(nodes.size());
        nodes.push_back(n);
        out.stats.nodes_allocated = static_cast<uint64_t>(nodes.size());
        if (depth > out.stats.peak_depth) {
            out.stats.peak_depth = depth;
        }
        if (record_fork) {
            ForkDescriptor f;
            f.parent_node = parent;
            f.child_node = id;
            f.shared_prefix_len = parent_depth;
            f.branch_index = branch_index;
            f.search_step = search_step;
            f.kv_copied = false;
            out.forks.push_back(f);
        }
        out_id = id;
        return AppendResult::Ok;
    }

    bool node_better(uint32_t a, uint32_t b) const {
        const Node & na = nodes[a];
        const Node & nb = nodes[b];
        if (na.score != nb.score) {
            return na.score > nb.score;
        }
        std::vector<int32_t> pa;
        std::vector<int32_t> pb;
        build_path(a, pa);
        build_path(b, pb);
        if (pa != pb) {
            return pa < pb; // lexicographic ascending
        }
        return a < b;
    }

    LogitsResult call_model(const std::vector<int32_t> & prefix,
                            std::vector<double> & logits,
                            LogitsInfo & info,
                            std::string & detail) {
        ++out.stats.logits_calls;
        return evaluate_logits(model, prefix, vocab, logits, info, detail);
    }

    bool handle_logits_failure(LogitsResult lr, const std::string & detail) {
        if (lr == LogitsResult::Ok) {
            return true;
        }
        if (lr == LogitsResult::ModelFailed) {
            set_error(SearchStatus::ModelError, detail.empty() ? "model-failed" : detail.c_str());
        } else if (lr == LogitsResult::NonFinite) {
            set_error(SearchStatus::NonFiniteInput,
                      detail.empty() ? "non-finite-input" : detail.c_str());
        } else {
            set_error(SearchStatus::NoSupport,
                      detail.empty() ? "no-support" : detail.c_str());
        }
        return false;
    }

    void top_candidates(const std::vector<double> & logits,
                        uint32_t k,
                        std::vector<RankedToken> & ranked) const {
        ranked.clear();
        ranked.reserve(vocab);
        for (uint32_t i = 0; i < vocab; ++i) {
            const double v = logits[i];
            if (!std::isinf(v)) {
                ranked.push_back(RankedToken{static_cast<int32_t>(i), v});
            }
        }
        const auto cmp = [](const RankedToken & a, const RankedToken & b) {
            if (a.logit != b.logit) {
                return a.logit > b.logit;
            }
            return a.id < b.id;
        };
        if (k < ranked.size()) {
            std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(), cmp);
            ranked.resize(k);
        } else {
            std::sort(ranked.begin(), ranked.end(), cmp);
            if (k < ranked.size()) {
                ranked.resize(k);
            }
        }
    }

    VerifyOutcome run_verifier(const std::vector<int32_t> & path,
                               VerifierOutput & vo) {
        vo = VerifierOutput{};
        if (!verifier_needed) {
            return VerifyOutcome::Ok;
        }
        ++out.stats.verifier_calls;
        const bool ok = verifier->verify(
                path.empty() ? nullptr : path.data(),
                static_cast<uint32_t>(path.size()),
                vo);
        if (!ok) {
            return VerifyOutcome::Failed;
        }
        if (!std::isfinite(vo.utility) ||
            !std::isfinite(vo.uncertainty) ||
            !std::isfinite(vo.contradiction)) {
            return VerifyOutcome::NonFinite;
        }
        if (vo.utility < -1.0 || vo.utility > 1.0 ||
            vo.uncertainty < 0.0 || vo.uncertainty > 1.0 ||
            vo.contradiction < 0.0 || vo.contradiction > 1.0) {
            return VerifyOutcome::InvalidRange;
        }
        if (!vo.calibrated) {
            return VerifyOutcome::Uncalibrated;
        }
        return VerifyOutcome::Ok;
    }

    bool verify_or_fail(const std::vector<int32_t> & path,
                        VerifierOutput & vo) {
        const VerifyOutcome o = run_verifier(path, vo);
        switch (o) {
            case VerifyOutcome::Ok:
                return true;
            case VerifyOutcome::Failed:
                set_error(SearchStatus::VerifierError, "verifier-failed");
                return false;
            case VerifyOutcome::NonFinite:
                set_error(SearchStatus::NonFiniteInput, "verifier-nonfinite");
                return false;
            case VerifyOutcome::InvalidRange:
                set_error(SearchStatus::VerifierError, "verifier-out-of-range");
                return false;
            case VerifyOutcome::Uncalibrated:
                set_error(SearchStatus::UncalibratedVerifier, "verifier-uncalibrated");
                return false;
        }
        set_error(SearchStatus::VerifierError, "verifier-unknown");
        return false;
    }

    uint32_t branch_budget(uint32_t max_branch, double entropy_norm) const {
        if (!cfg.adaptive_budget || max_branch <= 1) {
            return max_branch;
        }
        double u = entropy_norm;
        if (!(u > 0.0)) u = 0.0;
        if (u > 1.0) u = 1.0;
        // Deterministic round-to-nearest of (1 + u*(max_branch-1)); tiny
        // nonzero entropy stays at 1 branch, uniform entropy reaches max.
        const uint32_t step = static_cast<uint32_t>(
                std::floor(u * static_cast<double>(max_branch - 1) + 0.5));
        uint32_t k = 1u + step;
        if (k < 1u) k = 1u;
        if (k > max_branch) k = max_branch;
        return k;
    }

    uint32_t draft_budget(uint32_t remaining_tokens, double entropy_norm) const {
        if (cfg.max_draft_tokens == 0 || remaining_tokens == 0) {
            return 0;
        }
        uint32_t b = cfg.max_draft_tokens;
        if (cfg.adaptive_budget && b > 1) {
            double u = entropy_norm;
            if (!(u > 0.0)) u = 0.0;
            if (u > 1.0) u = 1.0;
            const uint32_t step = static_cast<uint32_t>(
                    std::floor(u * static_cast<double>(b - 1) + 0.5));
            uint32_t adapt = 1u + step;
            if (adapt < 1u) adapt = 1u;
            if (adapt > b) adapt = b;
            b = adapt;
        }
        if (b > remaining_tokens) {
            b = remaining_tokens;
        }
        return b;
    }

    void record_rollback(uint32_t from_node,
                         uint32_t to_node,
                         uint32_t dropped,
                         uint32_t step) {
        RollbackDescriptor rb;
        rb.from_node = from_node;
        rb.to_node = to_node;
        rb.depth_before = nodes[from_node].depth;
        rb.depth_after = nodes[to_node].depth;
        rb.dropped_frontier_nodes = dropped;
        rb.arena_nodes_before = static_cast<uint32_t>(nodes.size());
        rb.arena_nodes_after = static_cast<uint32_t>(nodes.size());
        rb.search_step = step;
        rb.arena_truncated = false;
        rb.kv_copied = false;
        out.rollbacks.push_back(rb);
    }

    SearchStatus finish_node(uint32_t id) {
        build_path(id, out.tokens);
        out.score = nodes[id].score;
        out.terms = nodes[id].terms;
        return SearchStatus::Ok;
    }

    SearchStatus run_greedy() {
        Node root;
        nodes.push_back(root);
        out.stats.nodes_allocated = 1;
        out.stats.peak_frontier = 1;

        std::vector<int32_t> prefix;
        prefix.reserve(cfg.max_tokens);
        std::vector<double> logits;
        std::vector<RankedToken> top;
        LogitsInfo info;
        std::string detail;
        uint32_t last_id = 0;
        double lp_sum = 0.0;
        double unc_sum = 0.0;
        bool ended_eos = false;

        for (uint32_t step = 0; step < cfg.max_tokens; ++step) {
            if (is_cancelled()) {
                out.cancelled = true;
                set_error(SearchStatus::Cancelled, "cancelled");
                return SearchStatus::Cancelled;
            }
            const LogitsResult lr = call_model(prefix, logits, info, detail);
            if (!handle_logits_failure(lr, detail)) {
                return status;
            }
            top_candidates(logits, 1, top);
            if (top.empty()) {
                set_error(SearchStatus::NoSupport, "no-support");
                return SearchStatus::NoSupport;
            }
            const RankedToken chosen = top[0];
            const double lp = chosen.logit - info.log_z;
            if (!std::isfinite(lp)) {
                set_error(SearchStatus::NonFiniteInput, "logprob-nonfinite");
                return SearchStatus::NonFiniteInput;
            }
            prefix.push_back(chosen.id);
            const double child_lp_sum = lp_sum + lp;
            const double child_unc_sum = unc_sum + info.entropy_norm;
            const double rep = repetition_ratio(prefix);
            uint32_t id = 0;
            const uint32_t parent_depth = nodes[last_id].depth;
            const bool complete = (chosen.id == cfg.eos_token);
            const AppendResult ar = append_node(
                    last_id, chosen.id, parent_depth + 1u,
                    child_lp_sum, child_unc_sum, rep, nullptr,
                    complete, 0, step, false, id);
            if (ar == AppendResult::BudgetFull) {
                set_error(SearchStatus::BudgetExhausted, "node-budget-exhausted");
                return SearchStatus::BudgetExhausted;
            }
            if (ar == AppendResult::ScoreNonFinite) {
                set_error(SearchStatus::NonFiniteInput, "score-nonfinite");
                return SearchStatus::NonFiniteInput;
            }
            last_id = id;
            lp_sum = child_lp_sum;
            unc_sum = child_unc_sum;
            if (complete) {
                ended_eos = true;
                break;
            }
        }

        out.halt_reason = ended_eos ? "eos" : "max-tokens";
        return finish_node(last_id);
    }

    SearchStatus run_tree() {
        Node root;
        nodes.push_back(root);
        out.stats.nodes_allocated = 1;
        out.stats.peak_frontier = 1;

        std::vector<uint32_t> frontier;
        frontier.push_back(0);
        bool best_complete_valid = false;
        uint32_t best_complete = 0;
        bool best_limit_valid = false;
        uint32_t best_limit = 0;

        auto consider_complete = [&](uint32_t id) {
            if (!best_complete_valid || node_better(id, best_complete)) {
                best_complete = id;
                best_complete_valid = true;
            }
        };
        auto consider_limit = [&](uint32_t id) {
            if (!best_limit_valid || node_better(id, best_limit)) {
                best_limit = id;
                best_limit_valid = true;
            }
        };

        for (uint32_t iter = 0; iter < cfg.max_tokens && !frontier.empty(); ++iter) {
            if (is_cancelled()) {
                out.cancelled = true;
                set_error(SearchStatus::Cancelled, "cancelled");
                return SearchStatus::Cancelled;
            }

            std::vector<uint32_t> candidates;
            std::vector<int32_t> parent_path;
            std::vector<int32_t> child_path;
            std::vector<double> logits;
            std::vector<RankedToken> ranked;
            LogitsInfo info;
            std::string detail;

            for (uint32_t node_id : frontier) {
                if (nodes[node_id].complete) {
                    continue;
                }
                if (nodes[node_id].depth >= cfg.max_tokens) {
                    consider_limit(node_id);
                    continue;
                }
                if (is_cancelled()) {
                    out.cancelled = true;
                    set_error(SearchStatus::Cancelled, "cancelled");
                    return SearchStatus::Cancelled;
                }

                const uint32_t parent_depth = nodes[node_id].depth;
                const double parent_lp = nodes[node_id].logprob_sum;
                const double parent_unc = nodes[node_id].uncertainty_sum;
                build_path(node_id, parent_path);

                const LogitsResult lr = call_model(parent_path, logits, info, detail);
                if (!handle_logits_failure(lr, detail)) {
                    return status;
                }
                ++out.stats.expansions;

                uint32_t k = branch_budget(cfg.max_branch, info.entropy_norm);
                if (k > cfg.max_branch) k = cfg.max_branch;
                if (k > info.finite_count) k = info.finite_count;
                if (k < 1u) k = 1u;

                const uint32_t node_count = static_cast<uint32_t>(nodes.size());
                if (node_count >= cfg.max_nodes) {
                    set_error(SearchStatus::BudgetExhausted, "node-budget-exhausted");
                    return SearchStatus::BudgetExhausted;
                }
                const uint32_t remaining_nodes = cfg.max_nodes - node_count;
                if (k > remaining_nodes) {
                    k = remaining_nodes;
                }
                out.stats.branch_budget_sum += k;
                if (k > out.stats.max_branch_budget_used) {
                    out.stats.max_branch_budget_used = k;
                }

                top_candidates(logits, k, ranked);
                for (uint32_t j = 0; j < ranked.size(); ++j) {
                    const RankedToken rt = ranked[j];
                    const double lp = rt.logit - info.log_z;
                    if (!std::isfinite(lp)) {
                        set_error(SearchStatus::NonFiniteInput, "logprob-nonfinite");
                        return SearchStatus::NonFiniteInput;
                    }
                    child_path = parent_path;
                    child_path.push_back(rt.id);

                    VerifierOutput vo;
                    const VerifierOutput * vo_ptr = nullptr;
                    if (verifier_needed) {
                        if (out.stats.verifier_calls >= cfg.max_verifier_calls) {
                            set_error(SearchStatus::BudgetExhausted, "verifier-budget-exhausted");
                            return SearchStatus::BudgetExhausted;
                        }
                        if (!verify_or_fail(child_path, vo)) {
                            return status;
                        }
                        vo_ptr = &vo;
                    }

                    const double rep = repetition_ratio(child_path);
                    uint32_t child_id = 0;
                    const bool complete = (rt.id == cfg.eos_token);
                    const AppendResult ar = append_node(
                            node_id, rt.id, parent_depth + 1u,
                            parent_lp + lp, parent_unc + info.entropy_norm,
                            rep, vo_ptr, complete, j, iter, true, child_id);
                    if (ar == AppendResult::BudgetFull) {
                        set_error(SearchStatus::BudgetExhausted, "node-budget-exhausted");
                        return SearchStatus::BudgetExhausted;
                    }
                    if (ar == AppendResult::ScoreNonFinite) {
                        set_error(SearchStatus::NonFiniteInput, "score-nonfinite");
                        return SearchStatus::NonFiniteInput;
                    }

                    if (complete) {
                        consider_complete(child_id);
                    } else if (parent_depth + 1u >= cfg.max_tokens) {
                        consider_limit(child_id);
                    } else {
                        candidates.push_back(child_id);
                    }
                }
            }

            if (best_complete_valid && cfg.stop_on_complete) {
                out.halt_reason = "early-stop:complete";
                return finish_node(best_complete);
            }

            if (candidates.empty()) {
                frontier.clear();
                break;
            }

            std::sort(candidates.begin(), candidates.end(),
                      [&](uint32_t a, uint32_t b) { return node_better(a, b); });
            if (candidates.size() > cfg.beam_width) {
                for (size_t i = cfg.beam_width; i < candidates.size(); ++i) {
                    const uint32_t cid = candidates[i];
                    const uint32_t pid = nodes[cid].parent;
                    record_rollback(cid, pid, 1u, iter);
                }
                candidates.resize(cfg.beam_width);
            }
            std::vector<uint32_t> next_frontier = std::move(candidates);
            if (next_frontier.size() > out.stats.peak_frontier) {
                out.stats.peak_frontier =
                        static_cast<uint32_t>(next_frontier.size());
            }

            // Optional speculative draft lookahead from the best active candidate.
            if (!next_frontier.empty() && cfg.max_draft_tokens > 0) {
                const uint32_t base = next_frontier[0];
                if (!nodes[base].complete && nodes[base].depth < cfg.max_tokens) {
                    const uint32_t node_count = static_cast<uint32_t>(nodes.size());
                    const uint32_t remaining_nodes =
                            cfg.max_nodes > node_count ? cfg.max_nodes - node_count : 0u;
                    if (remaining_nodes > 0) {
                        const double u = nodes[base].terms.model_uncertainty;
                        uint32_t db = draft_budget(cfg.max_tokens - nodes[base].depth, u);
                        if (db > remaining_nodes) db = remaining_nodes;
                        const bool can_verify = !verifier_needed ||
                                out.stats.verifier_calls < cfg.max_verifier_calls;
                        if (db > 0 && can_verify) {
                            out.stats.draft_budget_sum += db;
                            if (db > out.stats.max_draft_budget_used) {
                                out.stats.max_draft_budget_used = db;
                            }

                            std::vector<int32_t> draft_path;
                            build_path(base, draft_path);
                            uint32_t cur = base;
                            uint32_t leaf_id = 0;
                            uint32_t chain_len = 0;

                            for (uint32_t d = 0; d < db; ++d) {
                                if (is_cancelled()) {
                                    out.cancelled = true;
                                    set_error(SearchStatus::Cancelled, "cancelled");
                                    return SearchStatus::Cancelled;
                                }
                                std::vector<double> dlogits;
                                LogitsInfo dinfo;
                                std::string ddetail;
                                const LogitsResult dlr =
                                        call_model(draft_path, dlogits, dinfo, ddetail);
                                if (!handle_logits_failure(dlr, ddetail)) {
                                    return status;
                                }
                                std::vector<RankedToken> dtop;
                                top_candidates(dlogits, 1, dtop);
                                if (dtop.empty()) {
                                    set_error(SearchStatus::NoSupport, "no-support");
                                    return SearchStatus::NoSupport;
                                }
                                const RankedToken dr = dtop[0];
                                const double dlp = dr.logit - dinfo.log_z;
                                if (!std::isfinite(dlp)) {
                                    set_error(SearchStatus::NonFiniteInput,
                                              "logprob-nonfinite");
                                    return SearchStatus::NonFiniteInput;
                                }
                                draft_path.push_back(dr.id);
                                const uint32_t cur_depth = nodes[cur].depth;
                                const uint32_t child_depth = cur_depth + 1u;
                                const bool is_eos = (dr.id == cfg.eos_token);
                                const bool last = (d + 1u >= db) ||
                                        (child_depth >= cfg.max_tokens) || is_eos;

                                VerifierOutput dvo;
                                const VerifierOutput * dvo_ptr = nullptr;
                                if (last && verifier_needed) {
                                    if (out.stats.verifier_calls >=
                                        cfg.max_verifier_calls) {
                                        set_error(SearchStatus::BudgetExhausted,
                                                  "verifier-budget-exhausted");
                                        return SearchStatus::BudgetExhausted;
                                    }
                                    if (!verify_or_fail(draft_path, dvo)) {
                                        return status;
                                    }
                                    dvo_ptr = &dvo;
                                }

                                const double drep = repetition_ratio(draft_path);
                                const double cur_lp = nodes[cur].logprob_sum;
                                const double cur_unc = nodes[cur].uncertainty_sum;
                                uint32_t nid = 0;
                                const AppendResult dar = append_node(
                                        cur, dr.id, child_depth,
                                        cur_lp + dlp, cur_unc + dinfo.entropy_norm,
                                        drep, dvo_ptr, is_eos, 0u, iter, true, nid);
                                if (dar == AppendResult::BudgetFull) {
                                    set_error(SearchStatus::BudgetExhausted,
                                              "node-budget-exhausted");
                                    return SearchStatus::BudgetExhausted;
                                }
                                if (dar == AppendResult::ScoreNonFinite) {
                                    set_error(SearchStatus::NonFiniteInput,
                                              "score-nonfinite");
                                    return SearchStatus::NonFiniteInput;
                                }
                                cur = nid;
                                leaf_id = nid;
                                ++chain_len;
                                if (is_eos) {
                                    break;
                                }
                                if (last) {
                                    break;
                                }
                            }

                            if (chain_len > 0) {
                                out.stats.drafted_tokens += chain_len;
                                const double base_score = nodes[base].score;
                                const double leaf_score = nodes[leaf_id].score;
                                if (leaf_score > base_score) {
                                    out.stats.accepted_draft_tokens += chain_len;
                                    next_frontier.erase(next_frontier.begin());
                                    if (nodes[leaf_id].complete) {
                                        consider_complete(leaf_id);
                                    } else if (nodes[leaf_id].depth >= cfg.max_tokens) {
                                        consider_limit(leaf_id);
                                    } else {
                                        next_frontier.insert(next_frontier.begin(), leaf_id);
                                    }
                                } else {
                                    record_rollback(leaf_id, base, chain_len, iter);
                                    ++out.stats.rejected_drafts;
                                }
                            }
                        }
                    }
                }
            }

            if (best_complete_valid && cfg.stop_on_complete) {
                out.halt_reason = "early-stop:complete";
                return finish_node(best_complete);
            }

            if (cfg.has_early_stop_score) {
                bool have = false;
                uint32_t best_id = 0;
                for (uint32_t id : next_frontier) {
                    if (!have || node_better(id, best_id)) {
                        best_id = id;
                        have = true;
                    }
                }
                if (best_complete_valid && (!have || node_better(best_complete, best_id))) {
                    best_id = best_complete;
                    have = true;
                }
                if (best_limit_valid && (!have || node_better(best_limit, best_id))) {
                    best_id = best_limit;
                    have = true;
                }
                if (have && nodes[best_id].score >= cfg.early_stop_score) {
                    out.halt_reason = "early-stop:score";
                    return finish_node(best_id);
                }
            }

            if (next_frontier.size() > out.stats.peak_frontier) {
                out.stats.peak_frontier =
                        static_cast<uint32_t>(next_frontier.size());
            }
            frontier.swap(next_frontier);
            if (frontier.empty()) {
                break;
            }
        }

        if (best_complete_valid) {
            out.halt_reason = "complete";
            return finish_node(best_complete);
        }
        if (best_limit_valid) {
            out.halt_reason = "max-tokens";
            return finish_node(best_limit);
        }
        if (!frontier.empty()) {
            uint32_t selected = frontier[0];
            for (uint32_t id : frontier) {
                if (node_better(id, selected)) {
                    selected = id;
                }
            }
            out.halt_reason = nodes[selected].depth >= cfg.max_tokens
                    ? "max-tokens" : "frontier-exhausted";
            return finish_node(selected);
        }
        set_error(SearchStatus::NoSupport, "no-candidate");
        return SearchStatus::NoSupport;
    }
};

void finalize_result(SearchResult & out,
                     SearchStatus status,
                     const char * default_halt) {
    out.status = status;
    out.reason = search_status_reason(status);
    if (status != SearchStatus::Ok) {
        out.tokens.clear();
        out.score = 0.0;
        out.terms = ScoreBreakdown{};
    }
    if (out.halt_reason.empty() && default_halt != nullptr) {
        out.halt_reason = default_halt;
    }
    out.receipt_sha256 = compute_receipt_sha256(out);
}

} // namespace

const char * search_status_reason(SearchStatus status) {
    switch (status) {
        case SearchStatus::Ok: return "OK";
        case SearchStatus::InvalidArgument: return "ERROR:invalid-argument";
        case SearchStatus::NonFiniteInput: return "ERROR:non-finite-input";
        case SearchStatus::ModelError: return "ERROR:model-failed";
        case SearchStatus::VerifierError: return "ERROR:verifier-failed";
        case SearchStatus::Cancelled: return "CANCELLED";
        case SearchStatus::VerifierAbsent: return "NODATA:verifier-absent";
        case SearchStatus::UncalibratedVerifier: return "NODATA:verifier-uncalibrated";
        case SearchStatus::BudgetAbsent: return "NODATA:budget-absent";
        case SearchStatus::BudgetExhausted: return "NODATA:budget-exhausted";
        case SearchStatus::NoSupport: return "NODATA:no-support";
    }
    return "ERROR:unknown-status";
}

const char * execution_class() {
    return "classical-cpu-deterministic";
}

SearchStatus latent_tree_search(const TransitionModel & model,
                                const SearchConfig & cfg,
                                const CandidateVerifier * verifier,
                                const CancelSignal * cancel,
                                SearchResult & out) {
    out = SearchResult{};
    out.policy = cfg.policy;
    out.matched_control = (cfg.policy == SearchPolicy::GreedyMatchedAR);

    if (!validate_config(cfg)) {
        out.halt_reason = "invalid-config";
        finalize_result(out, SearchStatus::InvalidArgument, "invalid-config");
        return out.status;
    }
    if (cfg.max_tokens == 0 || cfg.max_nodes == 0) {
        out.halt_reason = "budget-absent";
        finalize_result(out, SearchStatus::BudgetAbsent, "budget-absent");
        return out.status;
    }

    const uint32_t vocab = model.vocab_size();
    if (vocab == 0) {
        out.halt_reason = "vocab-zero";
        finalize_result(out, SearchStatus::ModelError, "vocab-zero");
        return out.status;
    }
    if (vocab > kMaxVocab) {
        out.halt_reason = "vocab-too-large";
        finalize_result(out, SearchStatus::InvalidArgument, "vocab-too-large");
        return out.status;
    }
    if (cfg.eos_token != -1 &&
        (cfg.eos_token < 0 ||
         static_cast<uint32_t>(cfg.eos_token) >= vocab)) {
        out.halt_reason = "eos-out-of-range";
        finalize_result(out, SearchStatus::InvalidArgument, "eos-out-of-range");
        return out.status;
    }

    const bool tree = (cfg.policy == SearchPolicy::TreeBeam);
    const bool verifier_needed = tree &&
            (cfg.require_verifier || cfg.verifier_weight > 0.0);
    if (verifier_needed && verifier == nullptr) {
        out.halt_reason = "verifier-absent";
        finalize_result(out, SearchStatus::VerifierAbsent, "verifier-absent");
        return out.status;
    }
    if (verifier_needed && cfg.max_verifier_calls == 0) {
        out.halt_reason = "verifier-budget-absent";
        finalize_result(out, SearchStatus::BudgetAbsent, "verifier-budget-absent");
        return out.status;
    }

    Engine engine(model, cfg, verifier, cancel, out, vocab, verifier_needed);
    const SearchStatus st = tree ? engine.run_tree() : engine.run_greedy();
    out.verifier_used = tree && verifier_needed && out.stats.verifier_calls > 0;
    finalize_result(out, st, nullptr);
    return out.status;
}

bool verify_search_receipt(const SearchResult & result,
                           std::string * out_reason) {
    auto fail = [&](const char * why) {
        if (out_reason != nullptr) {
            *out_reason = why;
        }
        return false;
    };
    if (result.receipt_sha256.size() != 64) {
        return fail("receipt-missing-or-malformed");
    }
    for (char c : result.receipt_sha256) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return fail("receipt-missing-or-malformed");
        }
    }
    if (result.reason != search_status_reason(result.status)) {
        return fail("reason-status-mismatch");
    }
    if (result.status != SearchStatus::Ok && !result.tokens.empty()) {
        return fail("error-has-tokens");
    }
    const std::string recomputed = compute_receipt_sha256(result);
    if (recomputed != result.receipt_sha256) {
        return fail("receipt-mismatch");
    }
    if (out_reason != nullptr) {
        *out_reason = "receipt-ok";
    }
    return true;
}

} // namespace latent_search
} // namespace cyber_llama
