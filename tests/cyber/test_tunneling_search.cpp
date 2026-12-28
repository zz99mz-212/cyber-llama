// Standalone C++17 unit test for cyber_llama::tunneling (clean-room classical
// PIMC/Feynman-Kac/tunneling-inspired discrete sequence search).
// Zero external test framework dependencies.
//
// ALL energy landscapes and figures here are SYNTHETIC. This is classical CPU
// code on discrete token sequences; no quantum computation, no physical model
// and no quantum-speedup claim is made or tested.

#include "cyber_llama/tunneling_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::tunneling;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool near(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

bool is_hex_digest(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) {
            return false;
        }
    }
    return true;
}

bool starts_with(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0u) == 0u;
}

bool same_result(const SearchResult & a, const SearchResult & b, bool with_receipt) {
    if (a.status != b.status || a.reason != b.reason ||
        a.policy != b.policy || a.matched_control != b.matched_control ||
        a.cancelled != b.cancelled ||
        a.budget_exhausted != b.budget_exhausted ||
        a.best_state != b.best_state ||
        a.best_energy != b.best_energy ||
        a.initial_energy != b.initial_energy ||
        a.beta_min_used != b.beta_min_used ||
        a.beta_max_used != b.beta_max_used ||
        a.bead_count_used != b.bead_count_used ||
        a.replica_count_used != b.replica_count_used) {
        return false;
    }
    if (a.stats.energy_evaluations != b.stats.energy_evaluations ||
        a.stats.proposals_generated != b.stats.proposals_generated ||
        a.stats.proposals_accepted != b.stats.proposals_accepted ||
        a.stats.proposals_rejected != b.stats.proposals_rejected ||
        a.stats.replica_exchange_attempts != b.stats.replica_exchange_attempts ||
        a.stats.replica_exchange_accepts != b.stats.replica_exchange_accepts ||
        a.stats.sweeps_completed != b.stats.sweeps_completed ||
        a.stats.bead_count_used != b.stats.bead_count_used ||
        a.stats.replica_count_used != b.stats.replica_count_used ||
        a.stats.peak_beam_size != b.stats.peak_beam_size) {
        return false;
    }
    return !with_receipt || a.receipt_sha256 == b.receipt_sha256;
}

bool verify_ok(const SearchResult & r, const char * file, int line) {
    std::string why;
    const bool ok = verify_receipt_sha256(r, &why);
    if (!ok) {
        std::fprintf(stderr, "  [RECEIPT] %s:%d: %s\n", file, line, why.c_str());
    }
    return ok;
}

// -----------------------------------------------------------------------------
// SYNTHETIC objectives and fault-injection kernels
// -----------------------------------------------------------------------------

// Synthetic block double-well objective. Within each block of length L, with
// binary tokens, let m = (2*k - L)/L where k is the number of ones:
//   E_block = potential * (m^2 - 1)^2 - tilt * m
// One block of length 4 has a local minimum at all-zero (E = +1), a barrier at
// k = 2 (E = +4), and a deeper planted global minimum at all-one (E = -1).
// Every single-token flip from all-zero raises E to +2.75, so greedy and
// single-flip hill climbing are trapped. Two blocks of length 3 form a
// compositional pair of coupled traps (local E = +2, global E = -2).
class SyntheticBlockDoubleWell final : public EnergyObjective {
public:
    explicit SyntheticBlockDoubleWell(std::vector<uint32_t> block_lengths,
                                      double potential = 4.0,
                                      double tilt = 1.0)
        : blocks_(std::move(block_lengths)), potential_(potential), tilt_(tilt) {}

    bool evaluate(const std::vector<int32_t> & state,
                  double & out_energy) const override {
        size_t offset = 0u;
        double total = 0.0;
        for (uint32_t block_len : blocks_) {
            uint32_t ones = 0u;
            for (uint32_t i = 0u; i < block_len; ++i) {
                const int32_t token = state[offset + i];
                if (token == 1) {
                    ++ones;
                } else if (token != 0) {
                    return false;
                }
            }
            const double L = static_cast<double>(block_len);
            const double m = (2.0 * static_cast<double>(ones) - L) / L;
            const double x = m * m - 1.0;
            total += potential_ * x * x - tilt_ * m;
            offset += block_len;
        }
        out_energy = total;
        return true;
    }

private:
    std::vector<uint32_t> blocks_;
    double potential_ = 4.0;
    double tilt_ = 1.0;
};

class ConstantObjective final : public EnergyObjective {
public:
    explicit ConstantObjective(double value) : value_(value) {}
    bool evaluate(const std::vector<int32_t> &, double & out_energy) const override {
        out_energy = value_;
        return true;
    }

private:
    double value_ = 0.0;
};

class FailingObjective final : public EnergyObjective {
public:
    bool evaluate(const std::vector<int32_t> &, double &) const override {
        return false;
    }
};

class OverflowDifferenceObjective final : public EnergyObjective {
public:
    bool evaluate(const std::vector<int32_t> & state,
                  double & out_energy) const override {
        if (state.empty()) {
            return false;
        }
        out_energy = state[0] == 0 ? 1.0e308 : -1.0e308;
        return true;
    }
};

class BadStateProposal final : public ProposalKernel {
public:
    bool propose(const std::vector<int32_t> &,
                 const TokenSpace &,
                 DeterministicRng &,
                 std::vector<int32_t> & out_proposal) const override {
        out_proposal = { 99, 99 };
        return true;
    }
};

class FalseProposal final : public ProposalKernel {
public:
    bool propose(const std::vector<int32_t> &,
                 const TokenSpace &,
                 DeterministicRng &,
                 std::vector<int32_t> &) const override {
        return false;
    }
};

class FlipFirstProposal final : public ProposalKernel {
public:
    bool propose(const std::vector<int32_t> & current,
                 const TokenSpace &,
                 DeterministicRng &,
                 std::vector<int32_t> & out_proposal) const override {
        if (current.empty()) {
            return false;
        }
        out_proposal = current;
        out_proposal[0] = current[0] == 0 ? 1 : 0;
        return true;
    }
};

class PollCancel final : public CancelSignal {
public:
    explicit PollCancel(uint64_t limit) : limit_(limit) {}
    bool cancelled() const override {
        ++polls_;
        return polls_ > limit_;
    }
    uint64_t polls() const { return polls_; }

private:
    uint64_t limit_ = 0u;
    mutable uint64_t polls_ = 0u;
};

// -----------------------------------------------------------------------------
// Fixtures / config builders
// -----------------------------------------------------------------------------

SearchInput binary_input(std::vector<std::vector<int32_t>> starts) {
    SearchInput in;
    in.space.length = 4u;
    in.space.alphabet = { 0, 1 };
    in.initial_states = std::move(starts);
    return in;
}

SearchConfig base_config(SearchPolicy policy, uint64_t seed = 0x5EED1234ULL) {
    SearchConfig cfg;
    cfg.policy = policy;
    cfg.beta_min = 0.25;
    cfg.beta_max = 8.0;
    cfg.beta_schedule = BetaSchedule::Geometric;
    cfg.bead_count = 4u;
    cfg.replica_count = 4u;
    cfg.replica_exchange = true;
    cfg.exchange_interval = 1u;
    cfg.spring_coupling = 0.25;
    cfg.sweeps = 128u;
    cfg.proposals_per_step = 1u;
    cfg.max_energy_evaluations = 5000u;
    cfg.rng_seed = seed;
    cfg.beam_width = 4u;
    cfg.beam_branch = 4u;
    return cfg;
}

// Equal total proposal-attempt budget (~2048) across PIMC, SA, greedy and beam.
SearchConfig matched_pimc_config(uint64_t seed) {
    SearchConfig cfg = base_config(SearchPolicy::RingPolymerPimc, seed);
    cfg.sweeps = 128u; // 128 * 4 beads * 4 replicas = 2048 proposals
    return cfg;
}
SearchConfig matched_sa_config(uint64_t seed) {
    SearchConfig cfg = base_config(SearchPolicy::SimulatedAnnealing, seed);
    cfg.sweeps = 2048u; // 2048 proposals
    return cfg;
}
SearchConfig matched_greedy_config(uint64_t seed) {
    SearchConfig cfg = base_config(SearchPolicy::GreedyHillClimb, seed);
    cfg.sweeps = 2048u;
    return cfg;
}
SearchConfig matched_beam_config(uint64_t seed) {
    SearchConfig cfg = base_config(SearchPolicy::BeamSearch, seed);
    cfg.sweeps = 128u; // ~128 * 4 * 4 = 2048 proposals
    return cfg;
}

// -----------------------------------------------------------------------------
// 1. Surface names, status reasons, claim boundary
// -----------------------------------------------------------------------------

void test_surface_and_claim_boundary() {
    std::printf("[surface/claim-boundary]\n");
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::Ok), "OK") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::InvalidBeta),
                      "NODATA:invalid-beta") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::InvalidBeads),
                      "NODATA:invalid-beads") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::EmptySpace),
                      "NODATA:empty-space") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::NonFiniteEnergy),
                      "NODATA:nonfinite-energy") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::InvalidProposal),
                      "NODATA:invalid-proposal") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::ObjectiveError),
                      "NODATA:objective-error") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::BudgetExhausted),
                      "NODATA:budget-exhausted") == 0);
    CHECK(std::strcmp(tunneling_status_reason(TunnelingStatus::Cancelled),
                      "CANCELLED") == 0);

    CHECK(std::strcmp(policy_name(SearchPolicy::RingPolymerPimc),
                      "ring-polymer-pimc") == 0);
    CHECK(std::strcmp(policy_name(SearchPolicy::SimulatedAnnealing),
                      "simulated-annealing") == 0);
    CHECK(std::strcmp(policy_name(SearchPolicy::GreedyHillClimb),
                      "greedy-hill-climb") == 0);
    CHECK(std::strcmp(policy_name(SearchPolicy::BeamSearch), "beam-search") == 0);

    const std::string exec = execution_class();
    CHECK(exec == "classical-cpu-deterministic");
    CHECK(exec.find("quantum") == std::string::npos);

    const std::string notice = claim_boundary_notice();
    CHECK(notice.find("CLASSICAL-CPU-ONLY") != std::string::npos);
    CHECK(notice.find("no quantum") != std::string::npos);
    CHECK(notice.find("no physical") != std::string::npos);
}

// -----------------------------------------------------------------------------
// 2. Deterministic RNG seed behavior
// -----------------------------------------------------------------------------

void test_rng_determinism() {
    std::printf("[rng-determinism]\n");
    DeterministicRng a(0x12345678ULL);
    DeterministicRng b(0x12345678ULL);
    DeterministicRng c(0x87654321ULL);

    bool same = true;
    bool any_different = false;
    for (int i = 0; i < 16; ++i) {
        const uint64_t x = a.next_u64();
        const uint64_t y = b.next_u64();
        const uint64_t z = c.next_u64();
        same = same && (x == y);
        any_different = any_different || (x != z);
    }
    CHECK(same);
    CHECK(any_different);

    DeterministicRng idx(7ULL);
    for (int i = 0; i < 100; ++i) {
        CHECK(idx.uniform_index(1u) == 0u);
        const uint32_t v = idx.uniform_index(7u);
        CHECK(v < 7u);
    }
    CHECK(!idx.accept_probability(0.0));
    CHECK(idx.accept_probability(1.0));
    const uint64_t before = idx.next_u64();
    DeterministicRng idx2(7ULL);
    for (int i = 0; i < 100; ++i) {
        (void)idx2.uniform_index(1u);
        (void)idx2.uniform_index(7u);
    }
    (void)idx2.accept_probability(0.0);
    (void)idx2.accept_probability(1.0);
    CHECK(idx2.next_u64() == before);

    // Default local proposal stays inside the space and is deterministic.
    TokenSpace space;
    space.length = 4u;
    space.alphabet = { 5, 7, 9 };
    LocalProposalKernel kernel(2u);
    DeterministicRng p1(99ULL);
    DeterministicRng p2(99ULL);
    std::vector<int32_t> cur = { 5, 7, 9, 5 };
    std::vector<int32_t> o1;
    std::vector<int32_t> o2;
    for (int i = 0; i < 32; ++i) {
        CHECK(kernel.propose(cur, space, p1, o1));
        CHECK(kernel.propose(cur, space, p2, o2));
        CHECK(o1 == o2);
        CHECK(o1.size() == space.length);
        for (int32_t t : o1) {
            CHECK(t == 5 || t == 7 || t == 9);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Typed NODATA validation guards
// -----------------------------------------------------------------------------

void test_validation_guards() {
    std::printf("[validation-guards]\n");
    const SyntheticBlockDoubleWell objective({ 4u });
    const SearchInput good_input = binary_input({ { 0, 0, 0, 0 } });
    SearchResult r;

    auto expect_fail = [&](const SearchConfig & cfg, const SearchInput & input,
                           TunnelingStatus expected, const char * reason) {
        const TunnelingStatus st =
            run_tunneling_search(objective, nullptr, input, cfg, nullptr, r);
        CHECK(st == expected);
        CHECK_MSG(r.status == expected, "result status mirrors return");
        CHECK_MSG(r.reason == reason, r.reason);
        CHECK_MSG(starts_with(r.reason, "NODATA:"), r.reason);
        CHECK_MSG(r.best_state.empty(), "fail-closed empty best state");
        CHECK_MSG(r.best_energy == 0.0, "fail-closed zero best energy");
        CHECK_MSG(is_hex_digest(r.receipt_sha256), "failure receipt hex");
        CHECK_MSG(verify_ok(r, __FILE__, __LINE__), "failure receipt verifies");
        CHECK_MSG(compute_receipt_sha256(r) == r.receipt_sha256,
                  "failure receipt canonical");
    };

    SearchConfig cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.beta_min = -0.1;
    cfg.beta_max = 1.0;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidBeta,
                "NODATA:invalid-beta");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.beta_min = 0.5;
    cfg.beta_max = 0.25;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidBeta,
                "NODATA:invalid-beta");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.beta_max = std::numeric_limits<double>::infinity();
    expect_fail(cfg, good_input, TunnelingStatus::InvalidBeta,
                "NODATA:invalid-beta");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.beta_min = std::numeric_limits<double>::quiet_NaN();
    expect_fail(cfg, good_input, TunnelingStatus::InvalidBeta,
                "NODATA:invalid-beta");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.beta_max = kMaxBeta * 2.0;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidBeta,
                "NODATA:invalid-beta");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.bead_count = 0u;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidBeads,
                "NODATA:invalid-beads");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.bead_count = kMaxBeads + 1u;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidBeads,
                "NODATA:invalid-beads");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    SearchInput empty;
    expect_fail(cfg, empty, TunnelingStatus::EmptySpace, "NODATA:empty-space");

    empty = binary_input({});
    expect_fail(cfg, empty, TunnelingStatus::EmptySpace, "NODATA:empty-space");

    empty.space.length = 0u;
    empty.initial_states = { { } };
    expect_fail(cfg, empty, TunnelingStatus::EmptySpace, "NODATA:empty-space");

    empty = binary_input({ { 0, 0, 0, 0 } });
    empty.space.alphabet.clear();
    expect_fail(cfg, empty, TunnelingStatus::EmptySpace, "NODATA:empty-space");

    // Malformed inputs and invalid config values are typed NODATA:invalid-argument.
    cfg = base_config(SearchPolicy::RingPolymerPimc);
    SearchInput bad = binary_input({ { 0, 0, 0 } });
    expect_fail(cfg, bad, TunnelingStatus::InvalidArgument,
                "NODATA:invalid-argument");

    bad = binary_input({ { 0, 0, 0, 2 } });
    expect_fail(cfg, bad, TunnelingStatus::InvalidArgument,
                "NODATA:invalid-argument");

    bad = binary_input({ { 0, 0, 0, 0 } });
    bad.space.alphabet = { 0, 1, 1 };
    expect_fail(cfg, bad, TunnelingStatus::InvalidArgument,
                "NODATA:invalid-argument");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.spring_coupling = std::numeric_limits<double>::quiet_NaN();
    expect_fail(cfg, good_input, TunnelingStatus::InvalidArgument,
                "NODATA:invalid-argument");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.replica_count = 0u;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidArgument,
                "NODATA:invalid-argument");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.exchange_interval = 0u;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidArgument,
                "NODATA:invalid-argument");

    cfg = base_config(SearchPolicy::RingPolymerPimc);
    cfg.sweeps = 0u;
    expect_fail(cfg, good_input, TunnelingStatus::InvalidArgument,
                "NODATA:invalid-argument");
}

// -----------------------------------------------------------------------------
// 4. Non-finite energy, objective/proposal failure, budget and cancel guards
// -----------------------------------------------------------------------------

void test_finite_budget_cancel_guards() {
    std::printf("[finite-budget-cancel-guards]\n");
    SearchResult r;
    const SearchInput in = binary_input({ { 0, 0, 0, 0 } });
    SearchConfig cfg = base_config(SearchPolicy::RingPolymerPimc);

    auto check_nodata = [&](TunnelingStatus expected, const char * reason) {
        CHECK(r.status == expected);
        CHECK_MSG(r.reason == reason, r.reason);
        CHECK_MSG(r.best_state.empty(), "error has no committed state");
        CHECK_MSG(is_hex_digest(r.receipt_sha256), "error receipt hex");
        CHECK_MSG(verify_ok(r, __FILE__, __LINE__), "error receipt verifies");
    };

    // NaN, +Inf and -Inf objective energies.
    const double bad_values[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()
    };
    for (double v : bad_values) {
        const ConstantObjective obj(v);
        CHECK(run_tunneling_search(obj, nullptr, in, cfg, nullptr, r) ==
              TunnelingStatus::NonFiniteEnergy);
        check_nodata(TunnelingStatus::NonFiniteEnergy,
                     "NODATA:nonfinite-energy");
        CHECK(r.stats.energy_evaluations == 1u);
    }

    // Objective interface failure.
    {
        const FailingObjective obj;
        CHECK(run_tunneling_search(obj, nullptr, in, cfg, nullptr, r) ==
              TunnelingStatus::ObjectiveError);
        check_nodata(TunnelingStatus::ObjectiveError,
                     "NODATA:objective-error");
        CHECK(r.stats.energy_evaluations == 1u);
    }

    // Finite energies whose difference overflows must fail closed.
    {
        const OverflowDifferenceObjective obj;
        SearchConfig overflow_cfg = cfg;
        overflow_cfg.bead_count = 1u;
        overflow_cfg.replica_count = 1u;
        overflow_cfg.beta_min = 1.0;
        overflow_cfg.beta_max = 1.0;
        overflow_cfg.proposals_per_step = 1u;
        overflow_cfg.sweeps = 2u;
        const FlipFirstProposal flip_kernel;
        CHECK(run_tunneling_search(obj, &flip_kernel, in, overflow_cfg, nullptr,
                                   r) == TunnelingStatus::NonFiniteEnergy);
        check_nodata(TunnelingStatus::NonFiniteEnergy,
                     "NODATA:nonfinite-energy");
        CHECK(r.stats.energy_evaluations == 2u);
    }

    // Invalid proposal kernel output / failure.
    {
        const SyntheticBlockDoubleWell obj({ 4u });
        const BadStateProposal bad_kernel;
        CHECK(run_tunneling_search(obj, &bad_kernel, in, cfg, nullptr, r) ==
              TunnelingStatus::InvalidProposal);
        check_nodata(TunnelingStatus::InvalidProposal,
                     "NODATA:invalid-proposal");
        CHECK(r.stats.energy_evaluations == 1u);
        CHECK(r.stats.proposals_generated == 0u);

        const FalseProposal false_kernel;
        CHECK(run_tunneling_search(obj, &false_kernel, in, cfg, nullptr, r) ==
              TunnelingStatus::InvalidProposal);
        check_nodata(TunnelingStatus::InvalidProposal,
                     "NODATA:invalid-proposal");
    }

    // Zero evaluation budget and mid-run budget exhaustion.
    {
        const SyntheticBlockDoubleWell obj({ 4u });
        SearchConfig zero_budget = cfg;
        zero_budget.max_energy_evaluations = 0u;
        CHECK(run_tunneling_search(obj, nullptr, in, zero_budget, nullptr, r) ==
              TunnelingStatus::BudgetExhausted);
        check_nodata(TunnelingStatus::BudgetExhausted,
                     "NODATA:budget-exhausted");
        CHECK(r.budget_exhausted);
        CHECK(r.stats.energy_evaluations == 0u);

        SearchConfig tiny_budget = cfg;
        tiny_budget.max_energy_evaluations = 2u;
        tiny_budget.bead_count = 2u;
        tiny_budget.replica_count = 1u;
        tiny_budget.sweeps = 10u;
        CHECK(run_tunneling_search(obj, nullptr, in, tiny_budget, nullptr, r) ==
              TunnelingStatus::BudgetExhausted);
        check_nodata(TunnelingStatus::BudgetExhausted,
                     "NODATA:budget-exhausted");
        CHECK(r.budget_exhausted);
        CHECK(r.stats.energy_evaluations == 2u);
        CHECK(r.stats.energy_evaluations <= tiny_budget.max_energy_evaluations);
    }

    // Cooperative cancellation before the first energy evaluation.
    {
        const SyntheticBlockDoubleWell obj({ 4u });
        PollCancel cancel(1u);
        CHECK(run_tunneling_search(obj, nullptr, in, cfg, &cancel, r) ==
              TunnelingStatus::Cancelled);
        CHECK(r.status == TunnelingStatus::Cancelled);
        CHECK(r.reason == "CANCELLED");
        CHECK(r.cancelled);
        CHECK(!r.budget_exhausted);
        CHECK(r.best_state.empty());
        CHECK(r.stats.energy_evaluations == 0u);
        CHECK(cancel.polls() == 2u);
        CHECK(verify_ok(r, __FILE__, __LINE__));
    }

    // Cooperative cancellation mid-run clears any partial best state.
    {
        const SyntheticBlockDoubleWell obj({ 4u });
        PollCancel cancel(25u);
        CHECK(run_tunneling_search(obj, nullptr, in, cfg, &cancel, r) ==
              TunnelingStatus::Cancelled);
        CHECK(r.cancelled);
        CHECK(r.best_state.empty());
        CHECK(r.best_energy == 0.0);
        CHECK(r.stats.energy_evaluations > 0u);
        CHECK(r.stats.energy_evaluations < cfg.max_energy_evaluations);
        CHECK(r.stats.sweeps_completed < cfg.sweeps);
        CHECK(verify_ok(r, __FILE__, __LINE__));
    }
}

// -----------------------------------------------------------------------------
// 5. Synthetic planted double-well escape + matched controls
// -----------------------------------------------------------------------------

void test_planted_double_well_and_controls() {
    std::printf("[SYNTHETIC planted-double-well + matched controls]\n");
    const SyntheticBlockDoubleWell objective({ 4u });
    const SearchInput in = binary_input({ { 0, 0, 0, 0 } });
    const uint64_t seed = 0x5EED1234ULL;

    auto eval_state = [&](const std::vector<int32_t> & s) {
        double e = 0.0;
        CHECK(objective.evaluate(s, e));
        return e;
    };

    // Starting state is the local well E = +1.
    CHECK(near(eval_state({ 0, 0, 0, 0 }), 1.0, 1e-12));
    CHECK(near(eval_state({ 1, 1, 1, 1 }), -1.0, 1e-12));

    SearchResult greedy;
    const SearchConfig greedy_cfg = matched_greedy_config(seed);
    CHECK(run_tunneling_search(objective, nullptr, in, greedy_cfg, nullptr,
                               greedy) == TunnelingStatus::Ok);
    CHECK(greedy.matched_control);
    CHECK(greedy.status == TunnelingStatus::Ok);
    CHECK_MSG(near(greedy.best_energy, 1.0, 1e-12), "greedy stays in local well");
    CHECK_MSG(greedy.best_state == std::vector<int32_t>({ 0, 0, 0, 0 }),
              "greedy does not leave all-zero local optimum");
    CHECK_MSG(near(eval_state(greedy.best_state), greedy.best_energy, 1e-12),
              "greedy best energy matches objective");
    CHECK(greedy.receipt_sha256 == compute_receipt_sha256(greedy));
    CHECK(verify_ok(greedy, __FILE__, __LINE__));

    // Classical ring-polymer PIMC + parallel tempering escapes the trap.
    SearchResult pimc;
    const SearchConfig pimc_cfg = matched_pimc_config(seed);
    CHECK(run_tunneling_search(objective, nullptr, in, pimc_cfg, nullptr,
                               pimc) == TunnelingStatus::Ok);
    CHECK(!pimc.matched_control);
    CHECK(pimc.status == TunnelingStatus::Ok);
    CHECK_MSG(near(pimc.best_energy, -1.0, 1e-12),
              "ring-polymer search reaches planted global well");
    CHECK_MSG(pimc.best_state == std::vector<int32_t>({ 1, 1, 1, 1 }),
              "global state is all-one");
    CHECK_MSG(near(eval_state(pimc.best_state), pimc.best_energy, 1e-12),
              "pimc best energy matches objective");
    CHECK(pimc.stats.replica_exchange_attempts > 0u);
    CHECK(pimc.stats.replica_exchange_accepts > 0u);
    CHECK(pimc.stats.sweeps_completed == pimc_cfg.sweeps);
    CHECK(pimc.stats.bead_count_used == pimc_cfg.bead_count);
    CHECK(pimc.stats.replica_count_used == pimc_cfg.replica_count);
    CHECK(pimc.stats.proposals_accepted + pimc.stats.proposals_rejected ==
          pimc.stats.proposals_generated);
    CHECK(pimc.stats.energy_evaluations ==
          1u + pimc.stats.proposals_generated);
    CHECK(verify_ok(pimc, __FILE__, __LINE__));

    // Matched simulated-annealing control (same seed, proposal kernel, input
    // and ~equal proposal budget; honest SYNTHETIC result printed/checked).
    SearchResult sa;
    const SearchConfig sa_cfg = matched_sa_config(seed);
    CHECK(run_tunneling_search(objective, nullptr, in, sa_cfg, nullptr, sa) ==
          TunnelingStatus::Ok);
    CHECK(sa.matched_control);
    CHECK(sa.status == TunnelingStatus::Ok);
    CHECK(near(eval_state(sa.best_state), sa.best_energy, 1e-12));
    CHECK(sa.best_energy <= 1.0 + 1e-12);
    CHECK(sa.stats.proposals_accepted + sa.stats.proposals_rejected ==
          sa.stats.proposals_generated);
    CHECK(verify_ok(sa, __FILE__, __LINE__));

    // Matched bounded beam control.
    SearchResult beam;
    const SearchConfig beam_cfg = matched_beam_config(seed);
    CHECK(run_tunneling_search(objective, nullptr, in, beam_cfg, nullptr,
                               beam) == TunnelingStatus::Ok);
    CHECK(beam.matched_control);
    CHECK(beam.status == TunnelingStatus::Ok);
    CHECK(near(eval_state(beam.best_state), beam.best_energy, 1e-12));
    CHECK(beam.stats.peak_beam_size <= beam_cfg.beam_width);
    CHECK(beam.stats.proposals_accepted + beam.stats.proposals_rejected ==
          beam.stats.proposals_generated);
    CHECK(verify_ok(beam, __FILE__, __LINE__));

    std::printf("  SYNTHETIC control best_energy: pimc=%.3f greedy=%.3f "
                "sa=%.3f beam=%.3f (global=-1.000)\n",
                pimc.best_energy, greedy.best_energy, sa.best_energy,
                beam.best_energy);
}

// -----------------------------------------------------------------------------
// 6. Synthetic compositional two-trap objective
// -----------------------------------------------------------------------------

void test_compositional_toy() {
    std::printf("[SYNTHETIC compositional two-trap]\n");
    const SyntheticBlockDoubleWell objective({ 3u, 3u });
    SearchInput in;
    in.space.length = 6u;
    in.space.alphabet = { 0, 1 };
    in.initial_states = { { 0, 0, 0, 0, 0, 0 } };

    double local = 0.0;
    double global = 0.0;
    CHECK(objective.evaluate({ 0, 0, 0, 0, 0, 0 }, local));
    CHECK(objective.evaluate({ 1, 1, 1, 1, 1, 1 }, global));
    CHECK(near(local, 2.0, 1e-12));
    CHECK(near(global, -2.0, 1e-12));

    SearchConfig greedy_cfg = base_config(SearchPolicy::GreedyHillClimb);
    greedy_cfg.sweeps = 1024u;
    greedy_cfg.max_energy_evaluations = 5000u;
    SearchResult greedy;
    CHECK(run_tunneling_search(objective, nullptr, in, greedy_cfg, nullptr,
                               greedy) == TunnelingStatus::Ok);
    CHECK_MSG(near(greedy.best_energy, 2.0, 1e-12),
              "greedy trapped in compositional local minimum");

    SearchConfig pimc_cfg = base_config(SearchPolicy::RingPolymerPimc);
    pimc_cfg.sweeps = 256u;
    pimc_cfg.max_energy_evaluations = 20000u;
    SearchResult pimc;
    CHECK(run_tunneling_search(objective, nullptr, in, pimc_cfg, nullptr,
                               pimc) == TunnelingStatus::Ok);
    CHECK_MSG(near(pimc.best_energy, -2.0, 1e-12),
              "ring-polymer search solves both synthetic compositional traps");
    CHECK(pimc.best_state ==
          std::vector<int32_t>({ 1, 1, 1, 1, 1, 1 }));
    CHECK(verify_ok(pimc, __FILE__, __LINE__));

    std::printf("  SYNTHETIC compositional best_energy: pimc=%.3f greedy=%.3f "
                "(global=-2.000)\n",
                pimc.best_energy, greedy.best_energy);
}

// -----------------------------------------------------------------------------
// 7. beta=0 / bead_count=1 parity and single-bead honest behavior
// -----------------------------------------------------------------------------

void test_beta_zero_and_bead_one_parity() {
    std::printf("[beta=0 / beads=1 control parity]\n");
    const SyntheticBlockDoubleWell objective({ 4u });
    const SearchInput in = binary_input({ { 0, 0, 0, 0 } });
    const uint64_t seed = 0xABCDEF01ULL;

    // Exact parity: SA and PIMC with beads=1/replicas=1 take the same path,
    // including at beta=0 (infinite-temperature boundary).
    SearchConfig cfg = base_config(SearchPolicy::SimulatedAnnealing, seed);
    cfg.beta_min = 0.25;
    cfg.beta_max = 8.0;
    cfg.bead_count = 1u;
    cfg.replica_count = 1u;
    cfg.sweeps = 128u;
    cfg.proposals_per_step = 2u;
    cfg.max_energy_evaluations = 1000u;

    SearchResult sa;
    SearchResult pimc;
    CHECK(run_tunneling_search(objective, nullptr, in, cfg, nullptr, sa) ==
          TunnelingStatus::Ok);
    SearchConfig pimc_cfg = cfg;
    pimc_cfg.policy = SearchPolicy::RingPolymerPimc;
    CHECK(run_tunneling_search(objective, nullptr, in, pimc_cfg, nullptr,
                               pimc) == TunnelingStatus::Ok);
    CHECK_MSG(sa.stats.energy_evaluations == pimc.stats.energy_evaluations,
              "SA/PIMC-bead1 evaluation count parity");
    CHECK_MSG(sa.stats.proposals_generated == pimc.stats.proposals_generated,
              "SA/PIMC-bead1 proposal count parity");
    CHECK_MSG(sa.best_state == pimc.best_state, "SA/PIMC-bead1 state parity");
    CHECK_MSG(sa.best_energy == pimc.best_energy, "SA/PIMC-bead1 energy parity");
    CHECK_MSG(sa.initial_energy == pimc.initial_energy,
              "SA/PIMC-bead1 initial energy parity");
    CHECK_MSG(sa.stats.proposals_accepted == pimc.stats.proposals_accepted &&
                  sa.stats.proposals_rejected == pimc.stats.proposals_rejected,
              "SA/PIMC-bead1 accept/reject parity");
    CHECK(sa.matched_control);
    CHECK(!pimc.matched_control);
    CHECK(verify_ok(sa, __FILE__, __LINE__));
    CHECK(verify_ok(pimc, __FILE__, __LINE__));

    // beta = 0: every finite-energy proposal has delta_action == 0, so it is
    // accepted deterministically regardless of energy.
    SearchConfig zero_cfg = cfg;
    zero_cfg.beta_min = 0.0;
    zero_cfg.beta_max = 0.0;
    zero_cfg.sweeps = 32u;
    zero_cfg.proposals_per_step = 2u;
    zero_cfg.max_energy_evaluations = 1000u;
    SearchResult zero_sa;
    CHECK(run_tunneling_search(objective, nullptr, in, zero_cfg, nullptr,
                               zero_sa) == TunnelingStatus::Ok);
    SearchConfig zero_pimc_cfg = zero_cfg;
    zero_pimc_cfg.policy = SearchPolicy::RingPolymerPimc;
    zero_pimc_cfg.bead_count = 1u;
    zero_pimc_cfg.replica_count = 1u;
    SearchResult zero_pimc;
    CHECK(run_tunneling_search(objective, nullptr, in, zero_pimc_cfg, nullptr,
                               zero_pimc) == TunnelingStatus::Ok);
    CHECK(zero_sa.best_state == zero_pimc.best_state);
    CHECK(zero_sa.best_energy == zero_pimc.best_energy);
    CHECK(zero_sa.stats.proposals_generated ==
          zero_cfg.sweeps * zero_cfg.proposals_per_step);
    CHECK(zero_sa.stats.proposals_accepted ==
          zero_sa.stats.proposals_generated);
    CHECK(zero_sa.stats.proposals_rejected == 0u);
    CHECK(zero_pimc.stats.proposals_accepted ==
          zero_pimc.stats.proposals_generated);
    CHECK(zero_sa.best_energy <= zero_sa.initial_energy + 1e-12);
    CHECK(verify_ok(zero_sa, __FILE__, __LINE__));
    CHECK(verify_ok(zero_pimc, __FILE__, __LINE__));

    // beads=1 with multiple replicas enables a beta ladder without a spring
    // term; this is still honest classical replica exchange (no crash, valid
    // receipt, beads/replicas reported).
    SearchConfig ladder_cfg = base_config(SearchPolicy::RingPolymerPimc, seed);
    ladder_cfg.bead_count = 1u;
    ladder_cfg.replica_count = 4u;
    ladder_cfg.sweeps = 64u;
    ladder_cfg.max_energy_evaluations = 2000u;
    SearchResult ladder;
    CHECK(run_tunneling_search(objective, nullptr, in, ladder_cfg, nullptr,
                               ladder) == TunnelingStatus::Ok);
    CHECK(ladder.stats.bead_count_used == 1u);
    CHECK(ladder.stats.replica_count_used == 4u);
    CHECK(ladder.stats.replica_exchange_attempts > 0u);
    CHECK(ladder.stats.energy_evaluations ==
          1u + ladder.stats.proposals_generated);
    CHECK(verify_ok(ladder, __FILE__, __LINE__));
}

// -----------------------------------------------------------------------------
// 8. Determinism and seed sensitivity
// -----------------------------------------------------------------------------

void test_search_determinism_and_seed() {
    std::printf("[determinism/seed]\n");
    const SyntheticBlockDoubleWell objective({ 4u });
    const SearchInput in = binary_input({ { 0, 0, 0, 0 } });
    const SearchConfig cfg = matched_pimc_config(0x13579BDFULL);

    SearchResult a;
    SearchResult b;
    SearchResult c;
    CHECK(run_tunneling_search(objective, nullptr, in, cfg, nullptr, a) ==
          TunnelingStatus::Ok);
    CHECK(run_tunneling_search(objective, nullptr, in, cfg, nullptr, b) ==
          TunnelingStatus::Ok);
    CHECK_MSG(same_result(a, b, true),
              "identical seed/config/input yields byte-identical result");
    CHECK(a.receipt_sha256 == b.receipt_sha256);

    SearchConfig other_cfg = cfg;
    other_cfg.rng_seed ^= 0x9E3779B97F4A7C15ULL;
    CHECK(run_tunneling_search(objective, nullptr, in, other_cfg, nullptr,
                               c) == TunnelingStatus::Ok);
    CHECK_MSG(c.receipt_sha256 != a.receipt_sha256,
              "different seed changes deterministic stream/receipt");
    CHECK(verify_ok(a, __FILE__, __LINE__));
    CHECK(verify_ok(c, __FILE__, __LINE__));
}

// -----------------------------------------------------------------------------
// 9. Canonical SHA-256 receipt and tamper detection
// -----------------------------------------------------------------------------

void test_receipt_and_tamper() {
    std::printf("[receipt/tamper]\n");
    const SyntheticBlockDoubleWell objective({ 4u });
    const SearchInput in = binary_input({ { 0, 0, 0, 0 } });
    const SearchConfig cfg = matched_pimc_config(0x5EED1234ULL);

    SearchResult base;
    CHECK(run_tunneling_search(objective, nullptr, in, cfg, nullptr, base) ==
          TunnelingStatus::Ok);
    CHECK(is_hex_digest(base.receipt_sha256));
    CHECK(compute_receipt_sha256(base) == base.receipt_sha256);
    std::string why;
    CHECK(verify_receipt_sha256(base, &why));
    CHECK(why == "receipt-ok");

    SearchResult t = base;
    t.best_state[0] = 0;
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-mismatch");

    t = base;
    t.best_energy += 0.125;
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-mismatch");

    t = base;
    t.stats.energy_evaluations += 1u;
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-mismatch");

    t = base;
    t.initial_energy += 0.125;
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-mismatch");

    t = base;
    t.bead_count_used += 1u;
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-mismatch");

    t = base;
    t.receipt_sha256[0] = (t.receipt_sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-mismatch");

    t = base;
    t.receipt_sha256[0] = 'A';
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-missing-or-malformed");

    t = base;
    t.receipt_sha256.clear();
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "receipt-missing-or-malformed");

    t = base;
    t.reason = "NODATA:invalid-beta";
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "reason-status-mismatch");

    t = base;
    t.status = TunnelingStatus::InvalidBeta;
    t.reason = "NODATA:invalid-beta";
    t.receipt_sha256 = compute_receipt_sha256(t);
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "error-has-best-state");

    t = base;
    t.cancelled = true;
    t.receipt_sha256 = compute_receipt_sha256(t);
    CHECK(!verify_receipt_sha256(t, &why));
    CHECK(why == "cancelled-flag-mismatch");
}

} // namespace

int main() {
    std::printf("cyber_llama::tunneling synthetic test suite "
                "(CLASSICAL CPU ONLY; NO QUANTUM SPEEDUP CLAIM)\n");
    test_surface_and_claim_boundary();
    test_rng_determinism();
    test_validation_guards();
    test_finite_budget_cancel_guards();
    test_planted_double_well_and_controls();
    test_compositional_toy();
    test_beta_zero_and_bead_one_parity();
    test_search_determinism_and_seed();
    test_receipt_and_tamper();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
