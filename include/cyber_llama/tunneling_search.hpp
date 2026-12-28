#pragma once

// -----------------------------------------------------------------------------
// tunneling_search.hpp - clean-room classical-CPU PIMC/Feynman-Kac/tunneling-
// inspired discrete sequence search prototype (R124).
//
// CLAIM BOUNDARY (read first):
//   This module is a purely classical CPU optimization/search algorithm. It
//   uses an imaginary-time path-integral *analogy* represented by a discrete
//   ring polymer of beads, a normalized classical path action, Metropolis bead
//   updates, deterministic annealing, and optional parallel-tempering replica
//   exchange. It performs NO quantum computation, NO quantum simulation of a
//   physical system, and claims NO quantum speedup or physical-spacetime
//   interpretation. The bead spring is a mathematical coupling in Hamming
//   distance between token sequences. Everything is deterministic C++17
//   standard-library code for a fixed seed.
//
// Search problem:
//   States are fixed-length discrete token sequences drawn from a per-position
//   alphabet. An EnergyObjective supplies finite potential energy E(x); a
//   ProposalKernel supplies candidate moves (the default kernel mutates one
//   token). For a ring polymer with P beads x_0..x_{P-1} at inverse
//   temperature beta (beta = 1/T), the normalized dimensionless path action is
//
//     H(path) = (1/P) * sum_b E(x_b)
//               + 0.5 * spring_coupling
//                 * (1/P) * sum_b hamming(x_b, x_{b+1 mod P})^2
//     A(path) = beta * H(path)
//
//   A Metropolis update changes one bead; P == 1 removes the spring term and
//   gives the classical single-chain action beta * E(x). beta == 0 is accepted
//   as the infinite-temperature boundary: every finite-energy proposal has
//   A == 0 and is therefore accepted.
//
// Replica semantics:
//   - RingPolymerPimc with replica_count > 1 builds a fixed inverse-temperature
//     ladder from beta_min to beta_max (Linear or Geometric schedule) and may
//     attempt deterministic even/odd replica exchanges every exchange_interval
//     sweeps. Each replica is a P-bead ring polymer.
//   - RingPolymerPimc with replica_count == 1 (and SimulatedAnnealing) anneals
//     one chain/polymer from beta_min to beta_max over the sweep budget. With
//     bead_count == 1 and replica_count == 1, RingPolymerPimc takes the exact
//     same single-chain path as SimulatedAnnealing (matched parity).
//   - GreedyHillClimb and BeamSearch are matched deterministic controls driven
//     by the same proposal kernel, objective, RNG seed and evaluation budget.
//
// Result semantics:
//   best_state/best_energy are the lowest potential-energy state observed
//   among initial states and successfully evaluated proposals (ties: token
//   sequence lexicographically ascending). Proposals rejected by Metropolis
//   acceptance are still valid observed objective evaluations; reporting the
//   best potential energy seen is an optimization convention, not a claim that
//   the rejected state was accepted by the sampler. Full path weights,
//   Feynman-Kac estimators and partition functions are deliberately out of
//   scope for this bounded prototype.
//
// Fail-closed statuses map to stable reason tokens; invalid beta, invalid bead
// count, empty state space and non-finite energy return typed NODATA.
// A cancellation or budget refusal returns no best_state. Every result carries
// a canonical SHA-256 digest over the fixed-order result fields.
//
// No dependency on llama.h/ggml.h, no ABI export, no build-system edits.
// Intended production seams: bounded decode candidate reranking (llama-context
// / server loop), tool/search hypothesis selection, and self-check receipts.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace tunneling {

// Hard bounds. Values outside these bounds fail closed.
constexpr uint32_t kMaxBeads              = 64;
constexpr uint32_t kMaxReplicas           = 64;
constexpr uint32_t kMaxSequenceLength     = 4096;
constexpr uint32_t kMaxAlphabet           = 65536;
constexpr uint32_t kMaxSweeps             = 1000000;
constexpr uint32_t kMaxProposalsPerStep   = 256;
constexpr uint32_t kMaxBeamWidth          = 64;
constexpr uint32_t kMaxBeamBranch         = 64;
constexpr double   kMaxBeta               = 1.0e6;
constexpr double   kMaxSpringCoupling     = 1.0e6;

// Fail-closed status. Ok == 0; negative values are refusals/errors.
enum class TunnelingStatus : int32_t {
    Ok               = 0,
    InvalidArgument  = -1, // bad config / malformed initial state
    InvalidBeta      = -2, // NaN/Inf/negative beta, beta_min > beta_max, too large
    InvalidBeads     = -3, // bead_count == 0 or > kMaxBeads
    EmptySpace       = -4, // zero-length space, empty alphabet or no initial state
    NonFiniteEnergy  = -5, // objective returned NaN/Inf or action overflowed
    InvalidProposal  = -6, // proposal kernel failed or returned an invalid state
    ObjectiveError   = -7, // objective interface returned false
    Cancelled        = -8, // cooperative cancel signal
    BudgetExhausted  = -9, // max_energy_evaluations reached or configured as 0
};

// Stable reason token: "OK", "CANCELLED", or "NODATA:<reason>".
const char * tunneling_status_reason(TunnelingStatus status) noexcept;

enum class SearchPolicy : uint8_t {
    RingPolymerPimc    = 0,
    SimulatedAnnealing = 1,
    GreedyHillClimb    = 2,
    BeamSearch         = 3,
};

// Policy label ("ring-polymer-pimc", "simulated-annealing", "greedy-hill-climb",
// "beam-search").
const char * policy_name(SearchPolicy policy) noexcept;

// Always "classical-cpu-deterministic".
const char * execution_class() noexcept;

// Explicit claim boundary (classical CPU only; no quantum/physical claim).
const char * claim_boundary_notice() noexcept;

// -----------------------------------------------------------------------------
// Deterministic RNG (SplitMix64) and pluggable search interfaces
// -----------------------------------------------------------------------------

class DeterministicRng {
public:
    explicit DeterministicRng(uint64_t seed = 0ULL) noexcept;

    uint64_t next_u64() noexcept;
    double   next_uniform01() noexcept;            // [0, 1)
    uint32_t uniform_index(uint32_t bound) noexcept; // [0, bound), unbiased

    // Returns true with probability p. p <= 0 never accepts (and consumes no
    // random word); p >= 1 always accepts (and consumes no random word).
    bool accept_probability(double p) noexcept;

private:
    uint64_t state_ = 0ULL;
};

// Fixed-length discrete token space. alphabet must contain unique values; order
// is irrelevant (membership is checked against a sorted copy).
struct TokenSpace {
    uint32_t             length = 0;
    std::vector<int32_t> alphabet;
};

// Objective/energy interface. evaluate must fill out_energy with a finite
// double and return true. A false return maps to NODATA:objective-error; a
// non-finite energy maps to NODATA:nonfinite-energy. Calls must be deterministic
// for identical sequences.
class EnergyObjective {
public:
    virtual ~EnergyObjective() = default;
    virtual bool evaluate(const std::vector<int32_t> & state,
                          double & out_energy) const = 0;
};

// Deterministic proposal kernel. propose receives the current state, the token
// space and the search RNG, and fills out_proposal with a valid state in the
// space. Returning false or returning an invalid state maps to
// NODATA:invalid-proposal. A self-proposal is allowed.
class ProposalKernel {
public:
    virtual ~ProposalKernel() = default;
    virtual bool propose(const std::vector<int32_t> & current,
                         const TokenSpace & space,
                         DeterministicRng & rng,
                         std::vector<int32_t> & out_proposal) const = 0;
};

// Built-in local kernel: changes 1..max_changes randomly selected positions to
// a different alphabet token. max_changes == 0 is treated as 1. If the alphabet
// has only one token it returns the current state unchanged.
class LocalProposalKernel final : public ProposalKernel {
public:
    explicit LocalProposalKernel(uint32_t max_changes = 1) noexcept;
    bool propose(const std::vector<int32_t> & current,
                 const TokenSpace & space,
                 DeterministicRng & rng,
                 std::vector<int32_t> & out_proposal) const override;

private:
    uint32_t max_changes_ = 1;
};

// Cooperative cancellation. Polled deterministically before initial
// evaluation, before every sweep, proposal and replica exchange.
class CancelSignal {
public:
    virtual ~CancelSignal() = default;
    virtual bool cancelled() const = 0;
};

// -----------------------------------------------------------------------------
// Configuration / result / receipt
// -----------------------------------------------------------------------------

enum class BetaSchedule : uint8_t {
    Linear    = 0, // beta(t) = (1-t)*beta_min + t*beta_max
    Geometric = 1, // log-space when beta_min > 0; linear fallback if beta_min == 0
};

struct SearchConfig {
    SearchPolicy policy = SearchPolicy::RingPolymerPimc;

    // Inverse temperature beta = 1/T. beta=0 is valid (infinite-temperature
    // boundary). Negative, non-finite or > kMaxBeta values are InvalidBeta.
    double       beta_min      = 0.5;
    double       beta_max      = 8.0;
    BetaSchedule beta_schedule = BetaSchedule::Geometric;

    // Ring polymer / parallel tempering controls.
    uint32_t bead_count         = 4;    // [1, kMaxBeads]; 0/oversize -> InvalidBeads
    uint32_t replica_count      = 4;    // [1, kMaxReplicas]
    bool     replica_exchange   = true; // adjacent ladder swaps when replicas > 1
    uint32_t exchange_interval  = 1;    // sweeps between exchange rounds, >= 1
    double   spring_coupling    = 1.0;  // [0, kMaxSpringCoupling], dimensionless

    // Work budget.
    uint32_t sweeps                = 128;    // [1, kMaxSweeps]
    uint32_t proposals_per_step    = 1;      // [1, kMaxProposalsPerStep]
    uint64_t max_energy_evaluations = 200000; // 0 -> NODATA:budget-exhausted

    // Deterministic RNG seed.
    uint64_t rng_seed = 0xC0FFEE1234ULL;

    // Matched controls.
    uint32_t beam_width  = 4; // [1, kMaxBeamWidth]
    uint32_t beam_branch = 4; // [1, kMaxBeamBranch] proposals per beam state/round
};

struct SearchInput {
    TokenSpace space;
    // Non-empty list of starting sequences; all must match space length and
    // use alphabet tokens. All are evaluated; the lowest-energy one (ties:
    // lexicographic) is the common starting state for all policies.
    std::vector<std::vector<int32_t>> initial_states;
};

struct SearchStats {
    uint64_t energy_evaluations        = 0;
    uint64_t proposals_generated       = 0; // valid proposals produced
    uint64_t proposals_accepted        = 0; // Metropolis accepts / greedy moves / beam keeps
    uint64_t proposals_rejected        = 0; // Metropolis rejects / candidates not kept
    uint64_t replica_exchange_attempts = 0;
    uint64_t replica_exchange_accepts  = 0;
    uint32_t sweeps_completed          = 0;
    uint32_t bead_count_used           = 0;
    uint32_t replica_count_used        = 0;
    uint32_t peak_beam_size            = 0;
};

struct SearchResult {
    TunnelingStatus status          = TunnelingStatus::InvalidArgument;
    std::string     reason;           // stable status reason
    SearchPolicy    policy          = SearchPolicy::RingPolymerPimc;
    bool            matched_control = false; // true for SA/Greedy/Beam controls
    bool            cancelled       = false;
    bool            budget_exhausted = false;

    // Populated only on Ok; empty/zero on refusal/cancel/budget failure.
    std::vector<int32_t> best_state;
    double               best_energy    = 0.0;
    double               initial_energy = 0.0; // selected initial state's energy

    // Effective metadata (sanitized finite copies for receipt stability).
    double       beta_min_used     = 0.0;
    double       beta_max_used     = 0.0;
    uint32_t     bead_count_used   = 0;
    uint32_t     replica_count_used = 0;

    SearchStats  stats;
    std::string  receipt_sha256; // lowercase 64-hex canonical SHA-256
};

// Run a bounded deterministic search. proposal == nullptr selects the built-in
// LocalProposalKernel(1). cancel may be nullptr. out is fully overwritten.
TunnelingStatus run_tunneling_search(const EnergyObjective & objective,
                                      const ProposalKernel * proposal,
                                      const SearchInput & input,
                                      const SearchConfig & config,
                                      const CancelSignal * cancel,
                                      SearchResult & out);

// Canonical SHA-256 receipt over fixed-order result fields (schema tag
// "cyber-llama-tunneling-search-v1"). Does not include receipt_sha256 itself.
std::string compute_receipt_sha256(const SearchResult & result);

// Verify canonical digest + structural invariants (status/reason consistency,
// no best_state on non-Ok, lowercase 64-hex digest). Not a signature scheme.
bool verify_receipt_sha256(const SearchResult & result,
                           std::string * out_reason = nullptr);

} // namespace tunneling
} // namespace cyber_llama
