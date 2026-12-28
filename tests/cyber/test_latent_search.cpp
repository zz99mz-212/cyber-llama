// Standalone C++17 unit test for cyber_llama::latent_search (R116).
// Zero external dependencies. All fixture tasks below are explicitly SYNTHETIC
// toy transition/verifier models; they are not real model measurements and do
// not claim production quality or quantum behaviour.

#include "cyber_llama/latent_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::latent_search;

constexpr int32_t A_GOOD = 0;
constexpr int32_t A_TRAP = 1;
constexpr int32_t B_GOOD = 2;
constexpr int32_t B_TRAP = 3;
constexpr int32_t EOS = 4;

bool near(double a, double b, double eps = 1e-9) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= eps * (1.0 + std::fabs(a) + std::fabs(b));
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// SYNTHETIC toy task: two-stage compositional plan.
//   Token 0 = A_GOOD, token 1 = A_TRAP, token 2 = B_GOOD,
//   token 3 = B_TRAP, token 4 = EOS.
//   Greedy picks locally higher-logit A_TRAP then EOS (failed plan).
//   The verifier rewards only the compositional A_GOOD->B_GOOD->EOS plan.
// -----------------------------------------------------------------------------

class ToyPlanningModel : public TransitionModel {
public:
    uint32_t vocab_size() const override { return 5; }

    bool next_logits(const int32_t * prefix, uint32_t prefix_len,
                     std::vector<double> & out) const override {
        out.assign(5, -1.0);
        if (prefix_len == 0) {
            out.assign({2.0, 3.0, 0.5, 0.4, -2.0});
            return true;
        }
        const int32_t first = prefix[0];
        if (prefix_len >= 2 && first == A_GOOD && prefix[1] == B_GOOD) {
            out.assign({-1.0, -1.0, -1.0, -1.0, 4.0});
            return true;
        }
        if (prefix_len == 1 && first == A_GOOD) {
            out.assign({-1.0, -1.0, 2.0, 3.0, -1.0});
            return true;
        }
        // A_TRAP (or an off-plan start): model eagerly terminates.
        out.assign({-1.0, -1.0, -1.0, -1.0, 3.0});
        return true;
    }
};

class ToyPlanningVerifier : public CandidateVerifier {
public:
    bool verify(const int32_t * tokens, uint32_t n,
                VerifierOutput & out) const override {
        out = VerifierOutput{};
        out.calibrated = true;
        out.uncertainty = 0.1;
        if (n == 0) return true;
        if (tokens[0] == A_TRAP) {
            out.utility = -0.9;
            out.uncertainty = 0.2;
            out.contradiction = 0.8;
            return true;
        }
        if (tokens[0] == B_GOOD || tokens[0] == B_TRAP) {
            out.utility = -0.5;
            out.uncertainty = 0.3;
            out.contradiction = 0.4;
            return true;
        }
        if (tokens[0] == A_GOOD) {
            if (n >= 2 && tokens[1] == B_TRAP) {
                out.utility = -0.9;
                out.uncertainty = 0.2;
                out.contradiction = 0.8;
                return true;
            }
            if (n >= 3 && tokens[1] == B_GOOD && tokens[2] == EOS) {
                out.utility = 1.0;
                out.uncertainty = 0.05;
                out.contradiction = 0.0;
                return true;
            }
            if (n >= 2 && tokens[1] == B_GOOD) {
                out.utility = 0.8;
                out.uncertainty = 0.1;
                out.contradiction = 0.0;
                return true;
            }
            out.utility = 0.3;
            out.uncertainty = 0.2;
            out.contradiction = 0.0;
            return true;
        }
        out.utility = 0.0;
        return true;
    }
};

std::vector<int32_t> reference_greedy(const TransitionModel & model,
                                      uint32_t max_tokens,
                                      int32_t eos) {
    std::vector<int32_t> prefix;
    for (uint32_t step = 0; step < max_tokens; ++step) {
        std::vector<double> logits;
        if (!model.next_logits(prefix.empty() ? nullptr : prefix.data(),
                               static_cast<uint32_t>(prefix.size()), logits)) {
            break;
        }
        int32_t best = -1;
        double best_logit = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < logits.size(); ++i) {
            const double v = logits[i];
            if (std::isnan(v) || std::isinf(v)) continue;
            if (best < 0 || v > best_logit) {
                best = static_cast<int32_t>(i);
                best_logit = v;
            }
        }
        if (best < 0) break;
        prefix.push_back(best);
        if (best == eos) break;
    }
    return prefix;
}

void check_tree_invariants(const SearchResult & r, const SearchConfig & cfg) {
    CHECK(r.stats.nodes_allocated <= cfg.max_nodes);
    CHECK(r.stats.verifier_calls <= cfg.max_verifier_calls);
    CHECK(r.stats.kv_copy_bytes == 0);
    CHECK(r.stats.peak_frontier <= cfg.beam_width);
    CHECK(r.stats.peak_depth <= cfg.max_tokens);
    CHECK(r.stats.accepted_draft_tokens <= r.stats.drafted_tokens);
    CHECK(r.stats.max_branch_budget_used <= cfg.max_branch);
    CHECK(r.stats.max_draft_budget_used <= cfg.max_draft_tokens);
    if (r.stats.nodes_allocated == 0) return;
    CHECK(r.forks.size() + 1 == r.stats.nodes_allocated);
    CHECK(r.rollbacks.size() <= r.forks.size());
    for (const ForkDescriptor & f : r.forks) {
        CHECK(f.child_node > f.parent_node);
        CHECK(!f.kv_copied);
    }
    for (const RollbackDescriptor & rb : r.rollbacks) {
        CHECK(rb.from_node > rb.to_node);
        CHECK(rb.depth_before > rb.depth_after);
        CHECK(rb.dropped_frontier_nodes >= 1);
        CHECK(rb.arena_nodes_before == rb.arena_nodes_after);
        CHECK(!rb.arena_truncated);
        CHECK(!rb.kv_copied);
    }
}

// -----------------------------------------------------------------------------
// Synthetic model/verifier fixtures for scoring, ties, drafts, budgets, faults.
// -----------------------------------------------------------------------------

class UniformModel : public TransitionModel {
public:
    uint32_t vocab_size() const override { return 2; }
    bool next_logits(const int32_t *, uint32_t, std::vector<double> & out) const override {
        out.assign(2, 0.0);
        return true;
    }
};

class FixedVerifier : public CandidateVerifier {
public:
    bool verify(const int32_t *, uint32_t, VerifierOutput & out) const override {
        out = VerifierOutput{};
        out.utility = 0.4;
        out.uncertainty = 0.3;
        out.contradiction = 0.6;
        out.calibrated = true;
        return true;
    }
};

class EqualLogitsModel : public TransitionModel {
public:
    uint32_t vocab_size() const override { return 4; }
    bool next_logits(const int32_t *, uint32_t, std::vector<double> & out) const override {
        out.assign(4, 0.0);
        return true;
    }
};

class CycleModel : public TransitionModel {
public:
    uint32_t vocab_size() const override { return 3; }
    bool next_logits(const int32_t *, uint32_t prefix_len,
                     std::vector<double> & out) const override {
        out.assign(3, -1.0);
        out[prefix_len % 3u] = 5.0;
        return true;
    }
};

class DepthUtilityVerifier : public CandidateVerifier {
public:
    explicit DepthUtilityVerifier(bool increasing) : increasing_(increasing) {}
    bool verify(const int32_t *, uint32_t n, VerifierOutput & out) const override {
        out = VerifierOutput{};
        out.calibrated = true;
        out.uncertainty = 0.0;
        out.contradiction = 0.0;
        if (increasing_) {
            out.utility = std::min(1.0, 0.1 * static_cast<double>(n));
        } else {
            out.utility = std::max(0.0, 0.5 - 0.1 * static_cast<double>(n));
        }
        return true;
    }
private:
    bool increasing_;
};

class PeakedModel : public TransitionModel {
public:
    uint32_t vocab_size() const override { return 4; }
    bool next_logits(const int32_t *, uint32_t, std::vector<double> & out) const override {
        out.assign({5.0, -50.0, -50.0, -50.0});
        return true;
    }
};

class Flat4Model : public TransitionModel {
public:
    uint32_t vocab_size() const override { return 4; }
    bool next_logits(const int32_t *, uint32_t, std::vector<double> & out) const override {
        out.assign(4, 0.0);
        return true;
    }
};

enum class FaultKind {
    MaskedOk,
    NaNLogit,
    PosInfLogit,
    AllMasked,
    WrongSize,
    ReturnFalse,
};

class FaultModel : public TransitionModel {
public:
    explicit FaultModel(FaultKind kind) : kind_(kind) {}
    uint32_t vocab_size() const override { return 3; }
    bool next_logits(const int32_t *, uint32_t,
                     std::vector<double> & out) const override {
        const double inf = std::numeric_limits<double>::infinity();
        switch (kind_) {
            case FaultKind::MaskedOk:
                out.assign({-inf, 1.0, 0.0});
                return true;
            case FaultKind::NaNLogit:
                out.assign({0.0, std::numeric_limits<double>::quiet_NaN(), 0.0});
                return true;
            case FaultKind::PosInfLogit:
                out.assign({0.0, inf, 0.0});
                return true;
            case FaultKind::AllMasked:
                out.assign({-inf, -inf, -inf});
                return true;
            case FaultKind::WrongSize:
                out.assign(2, 0.0);
                return true;
            case FaultKind::ReturnFalse:
                out.assign(3, 0.0);
                return false;
        }
        return false;
    }
private:
    FaultKind kind_;
};

enum class VerifierFault {
    Uncalibrated,
    NaNUtility,
    OutOfRange,
    ReturnFalse,
};

class FaultVerifier : public CandidateVerifier {
public:
    explicit FaultVerifier(VerifierFault fault) : fault_(fault) {}
    bool verify(const int32_t *, uint32_t, VerifierOutput & out) const override {
        out = VerifierOutput{};
        out.calibrated = true;
        out.utility = 0.0;
        out.uncertainty = 0.0;
        out.contradiction = 0.0;
        switch (fault_) {
            case VerifierFault::Uncalibrated:
                out.calibrated = false;
                return true;
            case VerifierFault::NaNUtility:
                out.utility = std::numeric_limits<double>::quiet_NaN();
                return true;
            case VerifierFault::OutOfRange:
                out.utility = 2.0;
                return true;
            case VerifierFault::ReturnFalse:
                return false;
        }
        return false;
    }
private:
    VerifierFault fault_;
};

class CancelAfter : public CancelSignal {
public:
    explicit CancelAfter(int threshold) : threshold_(threshold) {}
    bool cancelled() const override {
        const bool hit = polls_ >= threshold_;
        ++polls_;
        return hit;
    }
private:
    mutable int polls_ = 0;
    int threshold_;
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_status_and_class() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(search_status_reason(SearchStatus::Ok)) == "OK");
    CHECK(std::string(search_status_reason(SearchStatus::InvalidArgument)) ==
          "ERROR:invalid-argument");
    CHECK(std::string(search_status_reason(SearchStatus::NonFiniteInput)) ==
          "ERROR:non-finite-input");
    CHECK(std::string(search_status_reason(SearchStatus::ModelError)) ==
          "ERROR:model-failed");
    CHECK(std::string(search_status_reason(SearchStatus::VerifierError)) ==
          "ERROR:verifier-failed");
    CHECK(std::string(search_status_reason(SearchStatus::Cancelled)) == "CANCELLED");
    CHECK(std::string(search_status_reason(SearchStatus::VerifierAbsent)) ==
          "NODATA:verifier-absent");
    CHECK(std::string(search_status_reason(SearchStatus::UncalibratedVerifier)) ==
          "NODATA:verifier-uncalibrated");
    CHECK(std::string(search_status_reason(SearchStatus::BudgetAbsent)) ==
          "NODATA:budget-absent");
    CHECK(std::string(search_status_reason(SearchStatus::BudgetExhausted)) ==
          "NODATA:budget-exhausted");
    CHECK(std::string(search_status_reason(SearchStatus::NoSupport)) ==
          "NODATA:no-support");
}

void test_exact_ar_equivalence() {
    ToyPlanningModel model;
    const std::vector<int32_t> ref = reference_greedy(model, 8, EOS);
    CHECK(ref == std::vector<int32_t>({A_TRAP, EOS}));

    SearchConfig gcfg;
    gcfg.policy = SearchPolicy::GreedyMatchedAR;
    gcfg.max_tokens = 8;
    gcfg.eos_token = EOS;
    SearchResult gr;
    CHECK(latent_tree_search(model, gcfg, nullptr, nullptr, gr) == SearchStatus::Ok);
    CHECK(gr.tokens == ref);
    CHECK(gr.matched_control);
    CHECK(gr.halt_reason == "eos");
    CHECK(gr.stats.verifier_calls == 0);
    CHECK(gr.stats.nodes_allocated == gr.tokens.size() + 1);
    CHECK(gr.forks.empty());
    CHECK(gr.rollbacks.empty());
    CHECK(gr.stats.kv_copy_bytes == 0);
    CHECK(gr.stats.peak_frontier == 1);
    CHECK(is_hex64(gr.receipt_sha256));
    CHECK(verify_search_receipt(gr));

    // Greedy/AR/no-spec control: width=1, branch=1, no drafts, no verifier.
    SearchConfig ncfg;
    ncfg.policy = SearchPolicy::TreeBeam;
    ncfg.beam_width = 1;
    ncfg.max_branch = 1;
    ncfg.max_tokens = 8;
    ncfg.eos_token = EOS;
    ncfg.max_draft_tokens = 0;
    ncfg.adaptive_budget = false;
    ncfg.verifier_weight = 0.0;
    ncfg.require_verifier = false;
    SearchResult nr;
    CHECK(latent_tree_search(model, ncfg, nullptr, nullptr, nr) == SearchStatus::Ok);
    CHECK(nr.tokens == ref);
    CHECK(nr.tokens == gr.tokens);
    CHECK(!nr.matched_control);
    CHECK(nr.stats.verifier_calls == 0);
    CHECK(nr.stats.drafted_tokens == 0);
    CHECK(nr.stats.kv_copy_bytes == 0);
    CHECK(verify_search_receipt(nr));
    check_tree_invariants(nr, ncfg);
}

void test_synthetic_planning_improves_over_greedy() {
    // SYNTHETIC fixture only: greedy traps on locally high logit; bounded beam
    // with the toy verifier finds the two-stage goal.
    ToyPlanningModel model;
    ToyPlanningVerifier verifier;
    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 2;
    cfg.max_branch = 3;
    cfg.max_tokens = 6;
    cfg.max_nodes = 256;
    cfg.max_verifier_calls = 256;
    cfg.max_draft_tokens = 0;
    cfg.adaptive_budget = false;
    cfg.stop_on_complete = false;
    cfg.eos_token = EOS;
    cfg.logprob_weight = 0.8;
    cfg.verifier_weight = 1.5;

    SearchResult sr;
    CHECK(latent_tree_search(model, cfg, &verifier, nullptr, sr) == SearchStatus::Ok);
    CHECK(sr.matched_control == false);
    CHECK(sr.tokens == std::vector<int32_t>({A_GOOD, B_GOOD, EOS}));
    CHECK(sr.halt_reason == "complete");
    CHECK(sr.stats.verifier_calls > 0);
    CHECK(sr.verifier_used);
    CHECK(sr.terms.verifier_utility >= 0.99);
    CHECK(sr.score > 0.0);
    CHECK(sr.stats.drafted_tokens == 0);
    CHECK(!sr.rollbacks.empty());
    CHECK(!sr.forks.empty());
    CHECK(sr.stats.kv_copy_bytes == 0);
    CHECK(is_hex64(sr.receipt_sha256));
    CHECK(verify_search_receipt(sr));
    check_tree_invariants(sr, cfg);

    // Ground-truth predicate on the synthetic fixture.
    auto synthetic_goal = [](const std::vector<int32_t> & toks) {
        return toks.size() == 3 && toks[0] == A_GOOD &&
               toks[1] == B_GOOD && toks[2] == EOS;
    };
    const std::vector<int32_t> greedy_tokens = reference_greedy(model, 8, EOS);
    CHECK(synthetic_goal(sr.tokens));
    CHECK(!synthetic_goal(greedy_tokens));

    SearchConfig gcfg;
    gcfg.policy = SearchPolicy::GreedyMatchedAR;
    gcfg.max_tokens = 8;
    gcfg.eos_token = EOS;
    SearchResult gr;
    CHECK(latent_tree_search(model, gcfg, nullptr, nullptr, gr) == SearchStatus::Ok);
    CHECK(gr.tokens == greedy_tokens);
    CHECK(!synthetic_goal(gr.tokens));
}

void test_scoring_terms_and_penalties() {
    UniformModel model;
    FixedVerifier verifier;
    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 1;
    cfg.max_branch = 1;
    cfg.max_tokens = 2;
    cfg.max_nodes = 32;
    cfg.max_verifier_calls = 16;
    cfg.max_draft_tokens = 0;
    cfg.adaptive_budget = false;
    cfg.eos_token = -1;
    cfg.repetition_window = 8;
    cfg.logprob_weight = 1.0;
    cfg.verifier_weight = 1.0;
    cfg.uncertainty_weight = 0.2;
    cfg.repetition_weight = 0.4;
    cfg.contradiction_weight = 0.5;

    SearchResult sr;
    CHECK(latent_tree_search(model, cfg, &verifier, nullptr, sr) == SearchStatus::Ok);
    CHECK(sr.tokens == std::vector<int32_t>({0, 0}));
    CHECK(sr.stats.verifier_calls == 2);
    CHECK(sr.verifier_used);
    CHECK(near(sr.terms.mean_logprob, -std::log(2.0)));
    CHECK(near(sr.terms.model_uncertainty, 1.0));
    CHECK(near(sr.terms.verifier_utility, 0.4));
    CHECK(near(sr.terms.verifier_uncertainty, 0.3));
    CHECK(near(sr.terms.contradiction, 0.6));
    CHECK(near(sr.terms.repetition_ratio, 0.5));
    CHECK(near(sr.terms.repetition_penalty, 0.2));
    CHECK(near(sr.terms.contradiction_penalty, 0.3));
    const double expected_total =
            std::log(2.0) * -1.0 + 1.0 * 0.4
            - 0.2 * (1.0 + 0.3) - 0.2 - 0.3;
    CHECK(near(sr.terms.total, expected_total));
    CHECK(near(sr.score, expected_total));
    CHECK(verify_search_receipt(sr));
    check_tree_invariants(sr, cfg);
}

void test_draft_accept_reject_and_rollback() {
    CycleModel model;
    DepthUtilityVerifier increasing(true);
    DepthUtilityVerifier decreasing(false);

    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 1;
    cfg.max_branch = 1;
    cfg.max_tokens = 5;
    cfg.max_nodes = 128;
    cfg.max_verifier_calls = 64;
    cfg.max_draft_tokens = 2;
    cfg.adaptive_budget = false;
    cfg.eos_token = -1;
    cfg.logprob_weight = 0.0;
    cfg.verifier_weight = 1.0;
    cfg.uncertainty_weight = 0.0;
    cfg.repetition_weight = 0.0;
    cfg.contradiction_weight = 0.0;

    SearchResult accept;
    CHECK(latent_tree_search(model, cfg, &increasing, nullptr, accept) == SearchStatus::Ok);
    CHECK(accept.tokens.size() == 5);
    CHECK(accept.stats.drafted_tokens == 3);
    CHECK(accept.stats.accepted_draft_tokens == 3);
    CHECK(accept.stats.rejected_drafts == 0);
    CHECK(accept.rollbacks.empty());
    CHECK(accept.stats.nodes_allocated == accept.tokens.size() + 1);
    CHECK(accept.forks.size() + 1 == accept.stats.nodes_allocated);
    CHECK(accept.stats.kv_copy_bytes == 0);
    CHECK(verify_search_receipt(accept));
    check_tree_invariants(accept, cfg);

    SearchConfig rcfg = cfg;
    rcfg.max_tokens = 4;
    SearchResult reject;
    CHECK(latent_tree_search(model, rcfg, &decreasing, nullptr, reject) == SearchStatus::Ok);
    CHECK(reject.tokens.size() == 4);
    CHECK(reject.stats.drafted_tokens == 5);
    CHECK(reject.stats.accepted_draft_tokens == 0);
    CHECK(reject.stats.rejected_drafts == 3);
    CHECK(!reject.rollbacks.empty());
    uint64_t dropped = 0;
    for (const RollbackDescriptor & rb : reject.rollbacks) {
        dropped += rb.dropped_frontier_nodes;
        CHECK(rb.arena_nodes_before == rb.arena_nodes_after);
        CHECK(!rb.arena_truncated);
        CHECK(!rb.kv_copied);
        CHECK(rb.depth_before > rb.depth_after);
    }
    CHECK(dropped == reject.stats.drafted_tokens);
    // Rejected draft nodes stay appended in the metadata arena (no truncation).
    CHECK(reject.stats.nodes_allocated > reject.tokens.size() + 1);
    CHECK(reject.forks.size() + 1 == reject.stats.nodes_allocated);
    CHECK(reject.stats.kv_copy_bytes == 0);
    CHECK(verify_search_receipt(reject));
    check_tree_invariants(reject, rcfg);
}

void test_adaptive_budget() {
    PeakedModel peaked;
    Flat4Model flat;
    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 1;
    cfg.max_branch = 4;
    cfg.max_tokens = 5;
    cfg.max_nodes = 256;
    cfg.max_verifier_calls = 64;
    cfg.max_draft_tokens = 3;
    cfg.adaptive_budget = true;
    cfg.eos_token = -1;
    cfg.logprob_weight = 1.0;
    cfg.verifier_weight = 0.0;
    cfg.require_verifier = false;
    cfg.uncertainty_weight = 0.0;
    cfg.repetition_weight = 0.0;
    cfg.contradiction_weight = 0.0;

    SearchResult pa;
    CHECK(latent_tree_search(peaked, cfg, nullptr, nullptr, pa) == SearchStatus::Ok);
    CHECK(pa.stats.max_branch_budget_used == 1);
    CHECK(pa.stats.max_draft_budget_used == 1);
    CHECK(pa.stats.verifier_calls == 0);
    CHECK(verify_search_receipt(pa));
    check_tree_invariants(pa, cfg);

    SearchResult fa;
    CHECK(latent_tree_search(flat, cfg, nullptr, nullptr, fa) == SearchStatus::Ok);
    CHECK(fa.stats.max_branch_budget_used == 4);
    CHECK(fa.stats.max_draft_budget_used == 3);
    CHECK(fa.stats.branch_budget_sum > pa.stats.branch_budget_sum);
    CHECK(fa.stats.draft_budget_sum > pa.stats.draft_budget_sum);
    CHECK(verify_search_receipt(fa));
    check_tree_invariants(fa, cfg);

    SearchConfig fixed = cfg;
    fixed.adaptive_budget = false;
    SearchResult pf;
    CHECK(latent_tree_search(peaked, fixed, nullptr, nullptr, pf) == SearchStatus::Ok);
    CHECK(pf.stats.max_branch_budget_used == 4);
    CHECK(pf.stats.max_draft_budget_used == 3);
    CHECK(pf.stats.branch_budget_sum > pa.stats.branch_budget_sum);
}

void test_budget_absent_and_verifier_absent_nodata() {
    ToyPlanningModel model;
    ToyPlanningVerifier verifier;

    SearchConfig budget_cfg;
    budget_cfg.policy = SearchPolicy::TreeBeam;
    budget_cfg.max_tokens = 0;
    SearchResult r;
    CHECK(latent_tree_search(model, budget_cfg, &verifier, nullptr, r) ==
          SearchStatus::BudgetAbsent);
    CHECK(r.reason == "NODATA:budget-absent");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    budget_cfg.max_tokens = 4;
    budget_cfg.max_nodes = 0;
    CHECK(latent_tree_search(model, budget_cfg, &verifier, nullptr, r) ==
          SearchStatus::BudgetAbsent);
    CHECK(r.reason == "NODATA:budget-absent");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    SearchConfig vcfg;
    vcfg.policy = SearchPolicy::TreeBeam;
    vcfg.max_tokens = 4;
    vcfg.eos_token = EOS;
    vcfg.verifier_weight = 1.0;
    CHECK(latent_tree_search(model, vcfg, nullptr, nullptr, r) ==
          SearchStatus::VerifierAbsent);
    CHECK(r.reason == "NODATA:verifier-absent");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    vcfg.verifier_weight = 0.0;
    vcfg.require_verifier = true;
    CHECK(latent_tree_search(model, vcfg, nullptr, nullptr, r) ==
          SearchStatus::VerifierAbsent);
    CHECK(r.reason == "NODATA:verifier-absent");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    vcfg.verifier_weight = 1.0;
    vcfg.require_verifier = false;
    vcfg.max_verifier_calls = 0;
    CHECK(latent_tree_search(model, vcfg, &verifier, nullptr, r) ==
          SearchStatus::BudgetAbsent);
    CHECK(r.reason == "NODATA:budget-absent");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    // Node budget exhausted mid-search fails closed with typed NODATA.
    SearchConfig ncfg;
    ncfg.policy = SearchPolicy::TreeBeam;
    ncfg.beam_width = 2;
    ncfg.max_branch = 3;
    ncfg.max_tokens = 4;
    ncfg.max_nodes = 2;
    ncfg.max_verifier_calls = 64;
    ncfg.adaptive_budget = false;
    ncfg.eos_token = EOS;
    CHECK(latent_tree_search(model, ncfg, &verifier, nullptr, r) ==
          SearchStatus::BudgetExhausted);
    CHECK(r.reason == "NODATA:budget-exhausted");
    CHECK(r.halt_reason == "node-budget-exhausted");
    CHECK(r.tokens.empty());
    CHECK(r.stats.nodes_allocated <= ncfg.max_nodes);
    CHECK(r.stats.nodes_allocated == 2);
    CHECK(r.forks.size() + 1 == r.stats.nodes_allocated);
    CHECK(r.stats.kv_copy_bytes == 0);
    CHECK(verify_search_receipt(r));

    // Verifier call budget exhausted mid-expansion fails closed typed NODATA.
    SearchConfig vbc;
    vbc.policy = SearchPolicy::TreeBeam;
    vbc.beam_width = 1;
    vbc.max_branch = 2;
    vbc.max_tokens = 3;
    vbc.max_nodes = 100;
    vbc.max_verifier_calls = 1;
    vbc.adaptive_budget = false;
    vbc.eos_token = EOS;
    CHECK(latent_tree_search(model, vbc, &verifier, nullptr, r) ==
          SearchStatus::BudgetExhausted);
    CHECK(r.reason == "NODATA:budget-exhausted");
    CHECK(r.halt_reason == "verifier-budget-exhausted");
    CHECK(r.tokens.empty());
    CHECK(r.stats.verifier_calls == 1);
    CHECK(r.stats.nodes_allocated <= vbc.max_nodes);
    CHECK(r.stats.kv_copy_bytes == 0);
    CHECK(verify_search_receipt(r));
}

void test_nonfinite_and_error_guards() {
    ToyPlanningModel model;
    ToyPlanningVerifier verifier;
    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 1;
    cfg.max_branch = 2;
    cfg.max_tokens = 3;
    cfg.max_nodes = 64;
    cfg.max_verifier_calls = 32;
    cfg.max_draft_tokens = 0;
    cfg.adaptive_budget = false;
    cfg.eos_token = -1;
    cfg.verifier_weight = 0.0;
    cfg.require_verifier = false;

    SearchResult r;
    FaultModel masked(FaultKind::MaskedOk);
    CHECK(latent_tree_search(masked, cfg, nullptr, nullptr, r) == SearchStatus::Ok);
    CHECK(!r.tokens.empty());
    for (int32_t t : r.tokens) {
        CHECK(t != 0); // -INFINITY logit is masked, never selected
    }
    CHECK(verify_search_receipt(r));
    check_tree_invariants(r, cfg);

    FaultModel nan_model(FaultKind::NaNLogit);
    CHECK(latent_tree_search(nan_model, cfg, nullptr, nullptr, r) ==
          SearchStatus::NonFiniteInput);
    CHECK(r.reason == "ERROR:non-finite-input");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    SearchConfig g = cfg;
    g.policy = SearchPolicy::GreedyMatchedAR;
    CHECK(latent_tree_search(nan_model, g, nullptr, nullptr, r) ==
          SearchStatus::NonFiniteInput);
    CHECK(r.reason == "ERROR:non-finite-input");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    FaultModel posinf(FaultKind::PosInfLogit);
    CHECK(latent_tree_search(posinf, cfg, nullptr, nullptr, r) ==
          SearchStatus::NonFiniteInput);
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    FaultModel masked_all(FaultKind::AllMasked);
    CHECK(latent_tree_search(masked_all, cfg, nullptr, nullptr, r) ==
          SearchStatus::NoSupport);
    CHECK(r.reason == "NODATA:no-support");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    FaultModel wrong_size(FaultKind::WrongSize);
    CHECK(latent_tree_search(wrong_size, cfg, nullptr, nullptr, r) ==
          SearchStatus::ModelError);
    CHECK(r.reason == "ERROR:model-failed");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    FaultModel ret_false(FaultKind::ReturnFalse);
    CHECK(latent_tree_search(ret_false, cfg, nullptr, nullptr, r) ==
          SearchStatus::ModelError);
    CHECK(r.reason == "ERROR:model-failed");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    // Verifier fault guards.
    SearchConfig vcfg = cfg;
    vcfg.max_branch = 1;
    vcfg.verifier_weight = 1.0;
    FaultVerifier uncal(VerifierFault::Uncalibrated);
    CHECK(latent_tree_search(model, vcfg, &uncal, nullptr, r) ==
          SearchStatus::UncalibratedVerifier);
    CHECK(r.reason == "NODATA:verifier-uncalibrated");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    FaultVerifier vnan(VerifierFault::NaNUtility);
    CHECK(latent_tree_search(model, vcfg, &vnan, nullptr, r) ==
          SearchStatus::NonFiniteInput);
    CHECK(r.reason == "ERROR:non-finite-input");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    FaultVerifier vrange(VerifierFault::OutOfRange);
    CHECK(latent_tree_search(model, vcfg, &vrange, nullptr, r) ==
          SearchStatus::VerifierError);
    CHECK(r.reason == "ERROR:verifier-failed");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    FaultVerifier vfalse(VerifierFault::ReturnFalse);
    CHECK(latent_tree_search(model, vcfg, &vfalse, nullptr, r) ==
          SearchStatus::VerifierError);
    CHECK(r.reason == "ERROR:verifier-failed");
    CHECK(r.tokens.empty());
    CHECK(verify_search_receipt(r));

    // Config validation guards.
    auto expect_invalid = [&](const SearchConfig & bad, const char * msg) {
        SearchResult br;
        CHECK_MSG(latent_tree_search(model, bad, &verifier, nullptr, br) ==
                  SearchStatus::InvalidArgument, msg);
        CHECK(br.reason == "ERROR:invalid-argument");
        CHECK(br.tokens.empty());
        CHECK(verify_search_receipt(br));
    };

    SearchConfig bad = cfg;
    bad.policy = SearchPolicy::TreeBeam;
    bad.verifier_weight = -1.0;
    expect_invalid(bad, "negative weight");
    bad = cfg;
    bad.logprob_weight = std::numeric_limits<double>::quiet_NaN();
    expect_invalid(bad, "nonfinite weight");
    bad = cfg;
    bad.beam_width = 0;
    expect_invalid(bad, "zero beam");
    bad = cfg;
    bad.max_branch = kMaxBranch + 1;
    expect_invalid(bad, "branch cap");
    bad = cfg;
    bad.max_tokens = kMaxTokens + 1;
    expect_invalid(bad, "token cap");
    bad = cfg;
    bad.max_nodes = kMaxNodes + 1;
    expect_invalid(bad, "node cap");
    bad = cfg;
    bad.max_draft_tokens = kMaxDraftTokens + 1;
    expect_invalid(bad, "draft cap");
    bad = cfg;
    bad.repetition_window = kMaxRepetitionWindow + 1;
    expect_invalid(bad, "window cap");
    bad = cfg;
    bad.has_early_stop_score = true;
    bad.early_stop_score = std::numeric_limits<double>::infinity();
    expect_invalid(bad, "nonfinite early stop");
    bad = cfg;
    bad.policy = SearchPolicy::GreedyMatchedAR;
    bad.require_verifier = true;
    expect_invalid(bad, "greedy verifier");
    bad = cfg;
    bad.eos_token = 99;
    expect_invalid(bad, "eos out of range");
}

void test_cancellation_and_early_stop() {
    ToyPlanningModel model;
    ToyPlanningVerifier verifier;
    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 2;
    cfg.max_branch = 3;
    cfg.max_tokens = 6;
    cfg.max_nodes = 256;
    cfg.max_verifier_calls = 256;
    cfg.adaptive_budget = false;
    cfg.eos_token = EOS;

    {
        CancelAfter cancel(0);
        SearchResult r;
        CHECK(latent_tree_search(model, cfg, &verifier, &cancel, r) ==
              SearchStatus::Cancelled);
        CHECK(r.cancelled);
        CHECK(r.reason == "CANCELLED");
        CHECK(r.tokens.empty());
        CHECK(r.stats.nodes_allocated <= cfg.max_nodes);
        CHECK(verify_search_receipt(r));
    }
    {
        CancelAfter cancel(3);
        SearchResult r;
        CHECK(latent_tree_search(model, cfg, &verifier, &cancel, r) ==
              SearchStatus::Cancelled);
        CHECK(r.cancelled);
        CHECK(r.tokens.empty());
        CHECK(r.stats.nodes_allocated <= cfg.max_nodes);
        CHECK(r.stats.kv_copy_bytes == 0);
        CHECK(verify_search_receipt(r));
    }
    {
        // Cancellation also applies to the greedy matched control.
        SearchConfig g = cfg;
        g.policy = SearchPolicy::GreedyMatchedAR;
        CancelAfter cancel(1);
        SearchResult r;
        CHECK(latent_tree_search(model, g, nullptr, &cancel, r) ==
              SearchStatus::Cancelled);
        CHECK(r.cancelled);
        CHECK(r.tokens.empty());
        CHECK(verify_search_receipt(r));
    }

    // Early stop on first complete (EOS) candidate.
    PeakedModel eos_model;
    SearchConfig ecfg;
    ecfg.policy = SearchPolicy::TreeBeam;
    ecfg.beam_width = 2;
    ecfg.max_branch = 2;
    ecfg.max_tokens = 4;
    ecfg.max_nodes = 64;
    ecfg.adaptive_budget = false;
    ecfg.verifier_weight = 0.0;
    ecfg.require_verifier = false;
    ecfg.eos_token = 0; // top token is 0 == EOS
    ecfg.stop_on_complete = true;
    SearchResult er;
    CHECK(latent_tree_search(eos_model, ecfg, nullptr, nullptr, er) == SearchStatus::Ok);
    CHECK(er.tokens == std::vector<int32_t>({0}));
    CHECK(er.halt_reason == "early-stop:complete");
    CHECK(verify_search_receipt(er));
    check_tree_invariants(er, ecfg);

    // Early stop on score threshold with a partial candidate.
    UniformModel umodel;
    SearchConfig scfg;
    scfg.policy = SearchPolicy::TreeBeam;
    scfg.beam_width = 1;
    scfg.max_branch = 1;
    scfg.max_tokens = 5;
    scfg.max_nodes = 64;
    scfg.max_verifier_calls = 16;
    scfg.max_draft_tokens = 0;
    scfg.adaptive_budget = false;
    scfg.eos_token = -1;
    scfg.verifier_weight = 0.0;
    scfg.require_verifier = false;
    scfg.uncertainty_weight = 0.0;
    scfg.has_early_stop_score = true;
    scfg.early_stop_score = -0.8; // -log(2) = -0.693 >= -0.8, reached at depth 1
    SearchResult sr;
    CHECK(latent_tree_search(umodel, scfg, nullptr, nullptr, sr) == SearchStatus::Ok);
    CHECK(sr.tokens.size() == 1);
    CHECK(sr.halt_reason == "early-stop:score");
    CHECK(verify_search_receipt(sr));
}

void test_tie_determinism() {
    EqualLogitsModel model;

    SearchConfig gcfg;
    gcfg.policy = SearchPolicy::GreedyMatchedAR;
    gcfg.max_tokens = 3;
    gcfg.eos_token = -1;
    SearchResult g1;
    SearchResult g2;
    CHECK(latent_tree_search(model, gcfg, nullptr, nullptr, g1) == SearchStatus::Ok);
    CHECK(latent_tree_search(model, gcfg, nullptr, nullptr, g2) == SearchStatus::Ok);
    CHECK(g1.tokens == std::vector<int32_t>({0, 0, 0}));
    CHECK(g1.tokens == g2.tokens);
    CHECK(g1.receipt_sha256 == g2.receipt_sha256);
    CHECK(verify_search_receipt(g1));

    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 4;
    cfg.max_branch = 4;
    cfg.max_tokens = 2;
    cfg.max_nodes = 128;
    cfg.max_verifier_calls = 16;
    cfg.max_draft_tokens = 0;
    cfg.adaptive_budget = false;
    cfg.eos_token = -1;
    cfg.verifier_weight = 0.0;
    cfg.require_verifier = false;
    cfg.uncertainty_weight = 0.0;
    cfg.repetition_weight = 0.0;
    SearchResult a;
    SearchResult b;
    CHECK(latent_tree_search(model, cfg, nullptr, nullptr, a) == SearchStatus::Ok);
    CHECK(latent_tree_search(model, cfg, nullptr, nullptr, b) == SearchStatus::Ok);
    // Equal scores -> lexicographically smallest token sequence, then node id.
    CHECK(a.tokens == std::vector<int32_t>({0, 0}));
    CHECK(a.tokens == b.tokens);
    CHECK(a.score == b.score);
    CHECK(a.stats.nodes_allocated == b.stats.nodes_allocated);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(is_hex64(a.receipt_sha256));
    CHECK(verify_search_receipt(a));
    check_tree_invariants(a, cfg);
}

void test_receipt_tamper() {
    ToyPlanningModel model;
    ToyPlanningVerifier verifier;
    SearchConfig cfg;
    cfg.policy = SearchPolicy::TreeBeam;
    cfg.beam_width = 2;
    cfg.max_branch = 3;
    cfg.max_tokens = 6;
    cfg.max_nodes = 256;
    cfg.max_verifier_calls = 256;
    cfg.adaptive_budget = false;
    cfg.eos_token = EOS;
    cfg.logprob_weight = 0.8;
    cfg.verifier_weight = 1.5;

    SearchResult good;
    CHECK(latent_tree_search(model, cfg, &verifier, nullptr, good) == SearchStatus::Ok);
    CHECK(is_hex64(good.receipt_sha256));
    std::string why;
    CHECK(verify_search_receipt(good, &why));
    CHECK(why == "receipt-ok");

    {
        SearchResult t = good;
        CHECK(!t.tokens.empty());
        t.tokens[0] = 999;
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        t.score += 1e-9;
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        t.terms.total += 1e-9;
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        t.stats.nodes_allocated += 1;
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        t.halt_reason = "tampered";
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        t.status = SearchStatus::Cancelled;
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        CHECK(!t.forks.empty());
        t.forks[0].kv_copied = true;
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        CHECK(!t.rollbacks.empty());
        t.rollbacks[0].arena_truncated = true;
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        t.receipt_sha256[0] =
                (t.receipt_sha256[0] == '0') ? '1' : '0';
        CHECK(!verify_search_receipt(t));
    }
    {
        SearchResult t = good;
        t.receipt_sha256.clear();
        CHECK(!verify_search_receipt(t));
    }
    {
        // Error receipts are also sealed and tamper-detecting.
        SearchConfig ecfg = cfg;
        ecfg.verifier_weight = 1.0;
        SearchResult err;
        CHECK(latent_tree_search(model, ecfg, nullptr, nullptr, err) ==
              SearchStatus::VerifierAbsent);
        CHECK(verify_search_receipt(err));
        SearchResult t = err;
        t.tokens.push_back(0);
        CHECK(!verify_search_receipt(t));
    }
}

} // namespace

int main() {
    test_status_and_class();
    test_exact_ar_equivalence();
    test_synthetic_planning_improves_over_greedy();
    test_scoring_terms_and_penalties();
    test_draft_accept_reject_and_rollback();
    test_adaptive_budget();
    test_budget_absent_and_verifier_absent_nodata();
    test_nonfinite_and_error_guards();
    test_cancellation_and_early_stop();
    test_tie_determinism();
    test_receipt_tamper();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
