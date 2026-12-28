// Clean-room deterministic classical-CPU PIMC/Feynman-Kac/tunneling-inspired
// discrete sequence search prototype (R124). C++17 standard library only.
// No quantum computation, no physical simulation and no quantum speedup claim.

#include "cyber_llama/tunneling_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tunneling {
namespace {

// -----------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4) for canonical result receipts
// -----------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_ += static_cast<uint64_t>(len);
        if (buf_len_ != 0u) {
            const size_t need = 64u - buf_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                transform(buf_);
                buf_len_ = 0u;
            }
        }
        while (len >= 64u) {
            transform(p);
            p += 64u;
            len -= 64u;
        }
        if (len != 0u) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    std::string final_hex() {
        const uint64_t total_bits = total_ * 8u;
        uint8_t tail[128];
        size_t tail_len = 0u;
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
        out.resize(64u);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte =
                    static_cast<uint8_t>((h_[static_cast<size_t>(i)] >> (24 - 8 * j)) & 0xFFu);
                out[static_cast<size_t>(i * 8 + j * 2 + 0)] = hex[byte >> 4];
                out[static_cast<size_t>(i * 8 + j * 2 + 1)] = hex[byte & 0x0Fu];
            }
        }
        return out;
    }

private:
    uint32_t h_[8]{};
    uint64_t total_ = 0u;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0u;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_ = 0u;
        buf_len_ = 0u;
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
            w[static_cast<size_t>(i)] =
                (static_cast<uint32_t>(block[4 * i + 0]) << 24) |
                (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t w15 = w[static_cast<size_t>(i - 15)];
            const uint32_t w2 = w[static_cast<size_t>(i - 2)];
            const uint32_t s0 = rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3);
            const uint32_t s1 = rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10);
            w[static_cast<size_t>(i)] =
                w[static_cast<size_t>(i - 16)] + s0 +
                w[static_cast<size_t>(i - 7)] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[static_cast<size_t>(i)] +
                                w[static_cast<size_t>(i)];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }
};

void hash_u32(Sha256 & h, uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu)
    };
    h.update(b, 4u);
}

void hash_u64(Sha256 & h, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) {
        b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
    h.update(b, 8u);
}

void hash_i32(Sha256 & h, int32_t v) {
    hash_u32(h, static_cast<uint32_t>(v));
}

void hash_bool(Sha256 & h, bool v) {
    hash_u32(h, v ? 1u : 0u);
}

void hash_double(Sha256 & h, double v) {
    uint64_t bits = 0u;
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

// -----------------------------------------------------------------------------
// Validation, RNG helpers, evaluation context, path-polymer helpers
// -----------------------------------------------------------------------------

bool policy_valid(SearchPolicy p) {
    switch (p) {
        case SearchPolicy::RingPolymerPimc:
        case SearchPolicy::SimulatedAnnealing:
        case SearchPolicy::GreedyHillClimb:
        case SearchPolicy::BeamSearch:
            return true;
    }
    return false;
}

bool beta_schedule_valid(BetaSchedule s) {
    return s == BetaSchedule::Linear || s == BetaSchedule::Geometric;
}

TunnelingStatus validate_config(const SearchConfig & cfg) {
    if (!std::isfinite(cfg.beta_min) || !std::isfinite(cfg.beta_max)) {
        return TunnelingStatus::InvalidBeta;
    }
    if (cfg.beta_min < 0.0 || cfg.beta_max < 0.0 ||
        cfg.beta_min > cfg.beta_max ||
        cfg.beta_min > kMaxBeta || cfg.beta_max > kMaxBeta) {
        return TunnelingStatus::InvalidBeta;
    }
    if (!beta_schedule_valid(cfg.beta_schedule) || !policy_valid(cfg.policy)) {
        return TunnelingStatus::InvalidArgument;
    }
    if (cfg.bead_count == 0u || cfg.bead_count > kMaxBeads) {
        return TunnelingStatus::InvalidBeads;
    }
    if (cfg.replica_count == 0u || cfg.replica_count > kMaxReplicas) {
        return TunnelingStatus::InvalidArgument;
    }
    if (cfg.exchange_interval == 0u) {
        return TunnelingStatus::InvalidArgument;
    }
    if (!std::isfinite(cfg.spring_coupling) || cfg.spring_coupling < 0.0 ||
        cfg.spring_coupling > kMaxSpringCoupling) {
        return TunnelingStatus::InvalidArgument;
    }
    if (cfg.sweeps == 0u || cfg.sweeps > kMaxSweeps) {
        return TunnelingStatus::InvalidArgument;
    }
    if (cfg.proposals_per_step == 0u ||
        cfg.proposals_per_step > kMaxProposalsPerStep) {
        return TunnelingStatus::InvalidArgument;
    }
    if (cfg.beam_width == 0u || cfg.beam_width > kMaxBeamWidth ||
        cfg.beam_branch == 0u || cfg.beam_branch > kMaxBeamBranch) {
        return TunnelingStatus::InvalidArgument;
    }
    if (cfg.max_energy_evaluations == 0u) {
        return TunnelingStatus::BudgetExhausted;
    }
    return TunnelingStatus::Ok;
}

TunnelingStatus validate_input(const SearchInput & input,
                               std::vector<int32_t> & sorted_alphabet) {
    if (input.space.length == 0u || input.space.alphabet.empty() ||
        input.initial_states.empty()) {
        return TunnelingStatus::EmptySpace;
    }
    if (input.space.length > kMaxSequenceLength ||
        input.space.alphabet.size() > kMaxAlphabet) {
        return TunnelingStatus::InvalidArgument;
    }
    sorted_alphabet = input.space.alphabet;
    std::sort(sorted_alphabet.begin(), sorted_alphabet.end());
    if (std::adjacent_find(sorted_alphabet.begin(), sorted_alphabet.end()) !=
        sorted_alphabet.end()) {
        return TunnelingStatus::InvalidArgument;
    }
    for (const std::vector<int32_t> & state : input.initial_states) {
        if (state.size() != static_cast<size_t>(input.space.length)) {
            return TunnelingStatus::InvalidArgument;
        }
        for (int32_t token : state) {
            if (!std::binary_search(sorted_alphabet.begin(), sorted_alphabet.end(), token)) {
                return TunnelingStatus::InvalidArgument;
            }
        }
    }
    return TunnelingStatus::Ok;
}

double schedule_beta(const SearchConfig & cfg, double t) {
    if (t <= 0.0) {
        return cfg.beta_min;
    }
    if (t >= 1.0) {
        return cfg.beta_max;
    }
    if (cfg.beta_min == cfg.beta_max) {
        return cfg.beta_min;
    }
    if (cfg.beta_schedule == BetaSchedule::Geometric &&
        cfg.beta_min > 0.0 && cfg.beta_max > 0.0) {
        const double logb = (1.0 - t) * std::log(cfg.beta_min) +
                            t * std::log(cfg.beta_max);
        const double b = std::exp(logb);
        if (std::isfinite(b)) {
            return b;
        }
    }
    return (1.0 - t) * cfg.beta_min + t * cfg.beta_max;
}

struct EvalContext {
    const EnergyObjective & objective;
    const CancelSignal * cancel;
    SearchStats & stats;
    uint64_t max_evals = 0u;
    TunnelingStatus status = TunnelingStatus::Ok;

    bool check_cancel() {
        if (status != TunnelingStatus::Ok) {
            return false;
        }
        if (cancel != nullptr && cancel->cancelled()) {
            status = TunnelingStatus::Cancelled;
            return false;
        }
        return true;
    }

    bool evaluate(const std::vector<int32_t> & state, double & energy) {
        if (!check_cancel()) {
            return false;
        }
        if (stats.energy_evaluations >= max_evals) {
            status = TunnelingStatus::BudgetExhausted;
            return false;
        }
        double value = 0.0;
        const bool ok = objective.evaluate(state, value);
        ++stats.energy_evaluations;
        if (!ok) {
            status = TunnelingStatus::ObjectiveError;
            return false;
        }
        if (!std::isfinite(value)) {
            status = TunnelingStatus::NonFiniteEnergy;
            return false;
        }
        energy = value;
        return true;
    }
};

struct BestTracker {
    bool have = false;
    std::vector<int32_t> state;
    double energy = 0.0;

    void observe(const std::vector<int32_t> & candidate, double candidate_energy) {
        if (!have || candidate_energy < energy ||
            (candidate_energy == energy && candidate < state)) {
            have = true;
            state = candidate;
            energy = candidate_energy;
        }
    }
};

struct Polymer {
    std::vector<std::vector<int32_t>> beads;
    std::vector<double> energies;
};

bool generate_proposal(const ProposalKernel & kernel,
                       const std::vector<int32_t> & current,
                       const TokenSpace & space,
                       const std::vector<int32_t> & sorted_alphabet,
                       DeterministicRng & rng,
                       SearchStats & stats,
                       std::vector<int32_t> & out,
                       TunnelingStatus & status) {
    if (status != TunnelingStatus::Ok) {
        return false;
    }
    out.clear();
    if (!kernel.propose(current, space, rng, out)) {
        status = TunnelingStatus::InvalidProposal;
        return false;
    }
    if (out.size() != static_cast<size_t>(space.length)) {
        status = TunnelingStatus::InvalidProposal;
        return false;
    }
    for (int32_t token : out) {
        if (!std::binary_search(sorted_alphabet.begin(), sorted_alphabet.end(), token)) {
            status = TunnelingStatus::InvalidProposal;
            return false;
        }
    }
    ++stats.proposals_generated;
    return true;
}

double hamming_sq(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    size_t differing = 0u;
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++differing;
        }
    }
    const double d = static_cast<double>(differing);
    return d * d;
}

bool path_hamiltonian(const Polymer & polymer, double spring_coupling, double & out_h) {
    const size_t beads = polymer.beads.size();
    if (beads == 0u || polymer.energies.size() != beads) {
        return false;
    }
    double sum_energy = 0.0;
    for (double e : polymer.energies) {
        if (!std::isfinite(e)) {
            return false;
        }
        sum_energy += e;
        if (!std::isfinite(sum_energy)) {
            return false;
        }
    }
    double h = sum_energy / static_cast<double>(beads);
    if (beads > 1u && spring_coupling > 0.0) {
        double sum_sq = 0.0;
        for (size_t b = 0; b < beads; ++b) {
            const size_t next = (b + 1u) % beads;
            const double d2 = hamming_sq(polymer.beads[b], polymer.beads[next]);
            if (!std::isfinite(d2)) {
                return false;
            }
            sum_sq += d2;
            if (!std::isfinite(sum_sq)) {
                return false;
            }
        }
        const double spring_term =
            0.5 * spring_coupling * (sum_sq / static_cast<double>(beads));
        if (!std::isfinite(spring_term)) {
            return false;
        }
        h += spring_term;
    }
    if (!std::isfinite(h)) {
        return false;
    }
    out_h = h;
    return true;
}

bool local_delta_hamiltonian(const Polymer & polymer,
                             size_t bead_index,
                             const std::vector<int32_t> & new_state,
                             double new_energy,
                             double spring_coupling,
                             double & out_delta_h) {
    const size_t beads = polymer.beads.size();
    if (beads == 0u || bead_index >= beads ||
        polymer.energies.size() != beads || !std::isfinite(new_energy)) {
        return false;
    }
    const double old_energy = polymer.energies[bead_index];
    const double delta_e = new_energy - old_energy;
    if (!std::isfinite(delta_e)) {
        return false;
    }
    double delta_h = delta_e / static_cast<double>(beads);
    if (beads > 1u && spring_coupling > 0.0) {
        const size_t prev = (bead_index + beads - 1u) % beads;
        const size_t next = (bead_index + 1u) % beads;
        const double old_sq =
            hamming_sq(polymer.beads[prev], polymer.beads[bead_index]) +
            hamming_sq(polymer.beads[bead_index], polymer.beads[next]);
        const double new_sq =
            hamming_sq(polymer.beads[prev], new_state) +
            hamming_sq(new_state, polymer.beads[next]);
        if (!std::isfinite(old_sq) || !std::isfinite(new_sq)) {
            return false;
        }
        const double delta_sq = new_sq - old_sq;
        if (!std::isfinite(delta_sq)) {
            return false;
        }
        const double spring_delta =
            0.5 * spring_coupling * (delta_sq / static_cast<double>(beads));
        if (!std::isfinite(spring_delta)) {
            return false;
        }
        delta_h += spring_delta;
    }
    if (!std::isfinite(delta_h)) {
        return false;
    }
    out_delta_h = delta_h;
    return true;
}

bool metropolis_decision(double delta_action,
                         DeterministicRng & rng,
                         bool & accepted,
                         TunnelingStatus & status) {
    accepted = false;
    if (!std::isfinite(delta_action)) {
        status = TunnelingStatus::NonFiniteEnergy;
        return false;
    }
    if (delta_action <= 0.0) {
        accepted = true;
        return true;
    }
    const double p = std::exp(-delta_action);
    if (!std::isfinite(p)) {
        status = TunnelingStatus::NonFiniteEnergy;
        return false;
    }
    accepted = rng.accept_probability(p);
    return true;
}

// -----------------------------------------------------------------------------
// Policy implementations
// -----------------------------------------------------------------------------

bool run_single_chain_anneal(const ProposalKernel & kernel,
                             const TokenSpace & space,
                             const std::vector<int32_t> & sorted_alphabet,
                             const SearchConfig & cfg,
                             const std::vector<int32_t> & start_state,
                             double start_energy,
                             EvalContext & ctx,
                             BestTracker & tracker,
                             DeterministicRng & rng,
                             SearchStats & stats) {
    std::vector<int32_t> current = start_state;
    double current_energy = start_energy;
    std::vector<int32_t> proposal;

    for (uint32_t sweep = 0u; sweep < cfg.sweeps; ++sweep) {
        if (!ctx.check_cancel()) {
            return false;
        }
        const double t = cfg.sweeps <= 1u
                             ? 1.0
                             : static_cast<double>(sweep) /
                                   static_cast<double>(cfg.sweeps - 1u);
        const double beta = schedule_beta(cfg, t);
        for (uint32_t attempt = 0u; attempt < cfg.proposals_per_step; ++attempt) {
            if (!ctx.check_cancel()) {
                return false;
            }
            if (!generate_proposal(kernel, current, space, sorted_alphabet, rng,
                                   stats, proposal, ctx.status)) {
                return false;
            }
            double new_energy = 0.0;
            if (!ctx.evaluate(proposal, new_energy)) {
                return false;
            }
            tracker.observe(proposal, new_energy);

            const double delta_h = new_energy - current_energy;
            if (!std::isfinite(delta_h)) {
                ctx.status = TunnelingStatus::NonFiniteEnergy;
                return false;
            }
            const double delta_action = beta * delta_h;
            bool accepted = false;
            if (!metropolis_decision(delta_action, rng, accepted, ctx.status)) {
                return false;
            }
            if (accepted) {
                current = proposal;
                current_energy = new_energy;
                ++stats.proposals_accepted;
            } else {
                ++stats.proposals_rejected;
            }
        }
        stats.sweeps_completed = sweep + 1u;
    }
    return true;
}

double ladder_fraction(size_t index, size_t count) {
    if (count <= 1u) {
        return 1.0;
    }
    return static_cast<double>(index) / static_cast<double>(count - 1u);
}

bool run_polymer_pimc(const ProposalKernel & kernel,
                      const TokenSpace & space,
                      const std::vector<int32_t> & sorted_alphabet,
                      const SearchConfig & cfg,
                      const std::vector<int32_t> & start_state,
                      double start_energy,
                      EvalContext & ctx,
                      BestTracker & tracker,
                      DeterministicRng & rng,
                      SearchStats & stats) {
    const size_t bead_count = cfg.bead_count;
    const size_t replica_count = cfg.replica_count;

    std::vector<Polymer> replicas(replica_count);
    for (Polymer & polymer : replicas) {
        polymer.beads.assign(bead_count, start_state);
        polymer.energies.assign(bead_count, start_energy);
    }

    std::vector<double> ladder_beta(replica_count, cfg.beta_max);
    if (replica_count > 1u) {
        for (size_t r = 0; r < replica_count; ++r) {
            const double t = ladder_fraction(r, replica_count);
            ladder_beta[r] = schedule_beta(cfg, t);
        }
    }

    std::vector<int32_t> proposal;
    uint32_t exchange_round = 0u;

    for (uint32_t sweep = 0u; sweep < cfg.sweeps; ++sweep) {
        if (!ctx.check_cancel()) {
            return false;
        }
        double sweep_beta = cfg.beta_min;
        if (replica_count == 1u) {
            const double t = cfg.sweeps <= 1u
                                 ? 1.0
                                 : static_cast<double>(sweep) /
                                       static_cast<double>(cfg.sweeps - 1u);
            sweep_beta = schedule_beta(cfg, t);
        }

        for (size_t r = 0; r < replica_count; ++r) {
            const double beta = replica_count == 1u ? sweep_beta : ladder_beta[r];
            Polymer & polymer = replicas[r];
            for (size_t b = 0; b < bead_count; ++b) {
                for (uint32_t attempt = 0u; attempt < cfg.proposals_per_step; ++attempt) {
                    if (!ctx.check_cancel()) {
                        return false;
                    }
                    if (!generate_proposal(kernel, polymer.beads[b], space,
                                           sorted_alphabet, rng, stats, proposal,
                                           ctx.status)) {
                        return false;
                    }
                    double new_energy = 0.0;
                    if (!ctx.evaluate(proposal, new_energy)) {
                        return false;
                    }
                    tracker.observe(proposal, new_energy);

                    double delta_h = 0.0;
                    if (!local_delta_hamiltonian(polymer, b, proposal, new_energy,
                                                 cfg.spring_coupling, delta_h)) {
                        ctx.status = TunnelingStatus::NonFiniteEnergy;
                        return false;
                    }
                    const double delta_action = beta * delta_h;
                    bool accepted = false;
                    if (!metropolis_decision(delta_action, rng, accepted, ctx.status)) {
                        return false;
                    }
                    if (accepted) {
                        polymer.beads[b] = proposal;
                        polymer.energies[b] = new_energy;
                        ++stats.proposals_accepted;
                    } else {
                        ++stats.proposals_rejected;
                    }
                }
            }
            if (ctx.status != TunnelingStatus::Ok) {
                return false;
            }
        }

        const bool exchange_sweep =
            replica_count > 1u && cfg.replica_exchange &&
            ((sweep + 1u) % cfg.exchange_interval == 0u);
        if (exchange_sweep) {
            const size_t start = static_cast<size_t>(exchange_round % 2u);
            // For two replicas only the (0,1) pair exists; alternate rounds
            // would have no pair, so keep start=0.
            const size_t pair_start = replica_count == 2u ? 0u : start;
            for (size_t i = pair_start; i + 1u < replica_count; i += 2u) {
                if (!ctx.check_cancel()) {
                    return false;
                }
                ++stats.replica_exchange_attempts;
                double h_i = 0.0;
                double h_j = 0.0;
                if (!path_hamiltonian(replicas[i], cfg.spring_coupling, h_i) ||
                    !path_hamiltonian(replicas[i + 1u], cfg.spring_coupling, h_j)) {
                    ctx.status = TunnelingStatus::NonFiniteEnergy;
                    return false;
                }
                const double beta_i = ladder_beta[i];
                const double beta_j = ladder_beta[i + 1u];
                const double delta_action =
                    (beta_i - beta_j) * (h_j - h_i);
                bool accepted = false;
                if (!metropolis_decision(delta_action, rng, accepted, ctx.status)) {
                    return false;
                }
                if (accepted) {
                    std::swap(replicas[i], replicas[i + 1u]);
                    ++stats.replica_exchange_accepts;
                }
            }
            ++exchange_round;
        }
        stats.sweeps_completed = sweep + 1u;
    }
    return true;
}

bool run_greedy(const ProposalKernel & kernel,
                const TokenSpace & space,
                const std::vector<int32_t> & sorted_alphabet,
                const SearchConfig & cfg,
                const std::vector<int32_t> & start_state,
                double start_energy,
                EvalContext & ctx,
                BestTracker & tracker,
                DeterministicRng & rng,
                SearchStats & stats) {
    std::vector<int32_t> current = start_state;
    double current_energy = start_energy;
    std::vector<int32_t> proposal;

    for (uint32_t sweep = 0u; sweep < cfg.sweeps; ++sweep) {
        if (!ctx.check_cancel()) {
            return false;
        }
        const uint64_t generated_before = stats.proposals_generated;
        bool have_best = false;
        std::vector<int32_t> best_candidate;
        double best_candidate_energy = 0.0;

        for (uint32_t attempt = 0u; attempt < cfg.proposals_per_step; ++attempt) {
            if (!ctx.check_cancel()) {
                return false;
            }
            if (!generate_proposal(kernel, current, space, sorted_alphabet, rng,
                                   stats, proposal, ctx.status)) {
                return false;
            }
            double candidate_energy = 0.0;
            if (!ctx.evaluate(proposal, candidate_energy)) {
                return false;
            }
            tracker.observe(proposal, candidate_energy);
            if (!have_best || candidate_energy < best_candidate_energy ||
                (candidate_energy == best_candidate_energy &&
                 proposal < best_candidate)) {
                have_best = true;
                best_candidate = proposal;
                best_candidate_energy = candidate_energy;
            }
        }

        const uint64_t generated =
            stats.proposals_generated - generated_before;
        if (have_best && best_candidate_energy < current_energy) {
            current = best_candidate;
            current_energy = best_candidate_energy;
            ++stats.proposals_accepted;
            if (generated > 0u) {
                stats.proposals_rejected += generated - 1u;
            }
        } else if (generated > 0u) {
            stats.proposals_rejected += generated;
        }
        stats.sweeps_completed = sweep + 1u;
    }
    return true;
}

bool run_beam(const ProposalKernel & kernel,
              const TokenSpace & space,
              const std::vector<int32_t> & sorted_alphabet,
              const SearchConfig & cfg,
              const std::vector<int32_t> & start_state,
              double start_energy,
              EvalContext & ctx,
              BestTracker & tracker,
              DeterministicRng & rng,
              SearchStats & stats) {
    struct Item {
        std::vector<int32_t> state;
        double energy = 0.0;
    };

    std::vector<Item> beam;
    beam.push_back(Item{ start_state, start_energy });
    stats.peak_beam_size = 1u;
    std::vector<int32_t> proposal;

    for (uint32_t sweep = 0u; sweep < cfg.sweeps; ++sweep) {
        if (!ctx.check_cancel()) {
            return false;
        }
        const uint64_t generated_before = stats.proposals_generated;
        std::vector<Item> candidates;
        candidates.reserve(beam.size() * static_cast<size_t>(cfg.beam_branch));
        for (const Item & item : beam) {
            for (uint32_t branch = 0u; branch < cfg.beam_branch; ++branch) {
                if (!ctx.check_cancel()) {
                    return false;
                }
                if (!generate_proposal(kernel, item.state, space, sorted_alphabet,
                                       rng, stats, proposal, ctx.status)) {
                    return false;
                }
                double candidate_energy = 0.0;
                if (!ctx.evaluate(proposal, candidate_energy)) {
                    return false;
                }
                tracker.observe(proposal, candidate_energy);
                candidates.push_back(Item{ proposal, candidate_energy });
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const Item & a, const Item & b) {
                      if (a.energy != b.energy) {
                          return a.energy < b.energy;
                      }
                      return a.state < b.state;
                  });

        std::vector<Item> next;
        next.reserve(std::min(static_cast<size_t>(cfg.beam_width), candidates.size()));
        for (const Item & candidate : candidates) {
            if (next.size() >= static_cast<size_t>(cfg.beam_width)) {
                break;
            }
            bool duplicate = false;
            for (const Item & kept : next) {
                if (kept.state == candidate.state) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                next.push_back(candidate);
            }
        }

        const uint64_t generated =
            stats.proposals_generated - generated_before;
        stats.proposals_accepted += static_cast<uint64_t>(next.size());
        if (generated >= static_cast<uint64_t>(next.size())) {
            stats.proposals_rejected +=
                generated - static_cast<uint64_t>(next.size());
        }
        beam.swap(next);
        if (beam.size() > static_cast<size_t>(stats.peak_beam_size)) {
            stats.peak_beam_size = static_cast<uint32_t>(beam.size());
        }
        stats.sweeps_completed = sweep + 1u;
    }
    return true;
}

double finite_or_zero(double v) {
    return std::isfinite(v) ? v : 0.0;
}

} // namespace

// -----------------------------------------------------------------------------
// Public surface: RNG, default proposal, status/policy labels
// -----------------------------------------------------------------------------

DeterministicRng::DeterministicRng(uint64_t seed) noexcept : state_(seed) {}

uint64_t DeterministicRng::next_u64() noexcept {
    state_ += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double DeterministicRng::next_uniform01() noexcept {
    return static_cast<double>(next_u64() >> 11) *
           (1.0 / 9007199254740992.0);
}

uint32_t DeterministicRng::uniform_index(uint32_t bound) noexcept {
    if (bound <= 1u) {
        return 0u;
    }
    const uint64_t b = static_cast<uint64_t>(bound);
    const uint64_t threshold = (0ULL - b) % b; // 2^64 mod b
    for (;;) {
        const uint64_t r = next_u64();
        if (r >= threshold) {
            return static_cast<uint32_t>(r % b);
        }
    }
}

bool DeterministicRng::accept_probability(double p) noexcept {
    if (!(p > 0.0)) {
        return false;
    }
    if (p >= 1.0) {
        return true;
    }
    return next_uniform01() < p;
}

LocalProposalKernel::LocalProposalKernel(uint32_t max_changes) noexcept
    : max_changes_(max_changes == 0u ? 1u : max_changes) {}

bool LocalProposalKernel::propose(const std::vector<int32_t> & current,
                                  const TokenSpace & space,
                                  DeterministicRng & rng,
                                  std::vector<int32_t> & out_proposal) const {
    if (space.length == 0u || current.size() != static_cast<size_t>(space.length)) {
        return false;
    }
    out_proposal = current;
    if (space.alphabet.size() <= 1u) {
        return true;
    }

    const uint32_t alphabet_size = static_cast<uint32_t>(space.alphabet.size());
    const uint32_t max_changes =
        std::min(max_changes_, space.length);
    uint32_t changes = 1u;
    if (max_changes > 1u) {
        changes = 1u + rng.uniform_index(max_changes);
    }

    std::vector<uint32_t> positions;
    positions.reserve(changes);
    while (positions.size() < static_cast<size_t>(changes)) {
        const uint32_t pos = rng.uniform_index(space.length);
        bool already = false;
        for (uint32_t p : positions) {
            if (p == pos) {
                already = true;
                break;
            }
        }
        if (!already) {
            positions.push_back(pos);
        }
    }

    for (uint32_t pos : positions) {
        const int32_t old_token = out_proposal[pos];
        size_t old_index = alphabet_size;
        for (size_t i = 0; i < space.alphabet.size(); ++i) {
            if (space.alphabet[i] == old_token) {
                old_index = i;
                break;
            }
        }
        if (old_index == alphabet_size) {
            return false;
        }
        const uint32_t offset = 1u + rng.uniform_index(alphabet_size - 1u);
        const size_t new_index =
            (old_index + static_cast<size_t>(offset)) % space.alphabet.size();
        out_proposal[pos] = space.alphabet[new_index];
    }
    return true;
}

const char * tunneling_status_reason(TunnelingStatus status) noexcept {
    switch (status) {
        case TunnelingStatus::Ok:              return "OK";
        case TunnelingStatus::InvalidArgument: return "NODATA:invalid-argument";
        case TunnelingStatus::InvalidBeta:     return "NODATA:invalid-beta";
        case TunnelingStatus::InvalidBeads:    return "NODATA:invalid-beads";
        case TunnelingStatus::EmptySpace:      return "NODATA:empty-space";
        case TunnelingStatus::NonFiniteEnergy: return "NODATA:nonfinite-energy";
        case TunnelingStatus::InvalidProposal: return "NODATA:invalid-proposal";
        case TunnelingStatus::ObjectiveError:  return "NODATA:objective-error";
        case TunnelingStatus::Cancelled:       return "CANCELLED";
        case TunnelingStatus::BudgetExhausted: return "NODATA:budget-exhausted";
    }
    return "NODATA:unknown-status";
}

const char * policy_name(SearchPolicy policy) noexcept {
    switch (policy) {
        case SearchPolicy::RingPolymerPimc:    return "ring-polymer-pimc";
        case SearchPolicy::SimulatedAnnealing: return "simulated-annealing";
        case SearchPolicy::GreedyHillClimb:    return "greedy-hill-climb";
        case SearchPolicy::BeamSearch:         return "beam-search";
    }
    return "unknown-policy";
}

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim_boundary_notice() noexcept {
    return "CLASSICAL-CPU-ONLY: discrete ring-polymer/annealing analogy; "
           "no quantum computation, no physical simulation, and no quantum "
           "speedup or physical-spacetime claim.";
}

// -----------------------------------------------------------------------------
// Canonical receipt
// -----------------------------------------------------------------------------

std::string compute_receipt_sha256(const SearchResult & result) {
    Sha256 h;
    hash_string(h, "cyber-llama-tunneling-search-v1");
    hash_i32(h, static_cast<int32_t>(result.status));
    hash_string(h, result.reason);
    hash_i32(h, static_cast<int32_t>(result.policy));
    hash_bool(h, result.matched_control);
    hash_bool(h, result.cancelled);
    hash_bool(h, result.budget_exhausted);

    hash_u64(h, static_cast<uint64_t>(result.best_state.size()));
    for (int32_t token : result.best_state) {
        hash_i32(h, token);
    }
    hash_double(h, result.best_energy);
    hash_double(h, result.initial_energy);
    hash_double(h, result.beta_min_used);
    hash_double(h, result.beta_max_used);
    hash_u32(h, result.bead_count_used);
    hash_u32(h, result.replica_count_used);

    hash_u64(h, result.stats.energy_evaluations);
    hash_u64(h, result.stats.proposals_generated);
    hash_u64(h, result.stats.proposals_accepted);
    hash_u64(h, result.stats.proposals_rejected);
    hash_u64(h, result.stats.replica_exchange_attempts);
    hash_u64(h, result.stats.replica_exchange_accepts);
    hash_u32(h, result.stats.sweeps_completed);
    hash_u32(h, result.stats.bead_count_used);
    hash_u32(h, result.stats.replica_count_used);
    hash_u32(h, result.stats.peak_beam_size);
    return h.final_hex();
}

bool verify_receipt_sha256(const SearchResult & result,
                           std::string * out_reason) {
    auto fail = [&](const char * why) {
        if (out_reason != nullptr) {
            *out_reason = why;
        }
        return false;
    };
    if (result.receipt_sha256.size() != 64u) {
        return fail("receipt-missing-or-malformed");
    }
    for (char c : result.receipt_sha256) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) {
            return fail("receipt-missing-or-malformed");
        }
    }
    if (result.reason != tunneling_status_reason(result.status)) {
        return fail("reason-status-mismatch");
    }
    if (result.status != TunnelingStatus::Ok && !result.best_state.empty()) {
        return fail("error-has-best-state");
    }
    if (result.cancelled != (result.status == TunnelingStatus::Cancelled)) {
        return fail("cancelled-flag-mismatch");
    }
    if (result.budget_exhausted !=
        (result.status == TunnelingStatus::BudgetExhausted)) {
        return fail("budget-flag-mismatch");
    }
    if (compute_receipt_sha256(result) != result.receipt_sha256) {
        return fail("receipt-mismatch");
    }
    if (out_reason != nullptr) {
        *out_reason = "receipt-ok";
    }
    return true;
}

// -----------------------------------------------------------------------------
// Main entry point
// -----------------------------------------------------------------------------

TunnelingStatus run_tunneling_search(const EnergyObjective & objective,
                                      const ProposalKernel * proposal,
                                      const SearchInput & input,
                                      const SearchConfig & config,
                                      const CancelSignal * cancel,
                                      SearchResult & out) {
    out = SearchResult{};
    out.policy = config.policy;
    out.matched_control = config.policy != SearchPolicy::RingPolymerPimc;
    out.beta_min_used = finite_or_zero(config.beta_min);
    out.beta_max_used = finite_or_zero(config.beta_max);
    out.bead_count_used = config.bead_count;
    out.replica_count_used = config.replica_count;
    out.stats.bead_count_used = config.bead_count;
    out.stats.replica_count_used = config.replica_count;

    auto finalize_failure = [&](TunnelingStatus status) -> TunnelingStatus {
        out.status = status;
        out.reason = tunneling_status_reason(status);
        out.best_state.clear();
        out.best_energy = 0.0;
        out.initial_energy = 0.0;
        out.cancelled = (status == TunnelingStatus::Cancelled);
        out.budget_exhausted = (status == TunnelingStatus::BudgetExhausted);
        out.receipt_sha256 = compute_receipt_sha256(out);
        return status;
    };

    TunnelingStatus status = validate_config(config);
    if (status != TunnelingStatus::Ok) {
        return finalize_failure(status);
    }

    std::vector<int32_t> sorted_alphabet;
    status = validate_input(input, sorted_alphabet);
    if (status != TunnelingStatus::Ok) {
        return finalize_failure(status);
    }

    EvalContext ctx{ objective, cancel, out.stats, config.max_energy_evaluations,
                     TunnelingStatus::Ok };
    BestTracker tracker;

    // Evaluate every supplied initial state deterministically; the lowest
    // energy (tie: lexicographic) is the common start for all policies.
    for (const std::vector<int32_t> & initial : input.initial_states) {
        if (!ctx.check_cancel()) {
            return finalize_failure(ctx.status);
        }
        double energy = 0.0;
        if (!ctx.evaluate(initial, energy)) {
            return finalize_failure(ctx.status);
        }
        tracker.observe(initial, energy);
    }

    const std::vector<int32_t> start_state = tracker.state;
    const double initial_energy = tracker.energy;

    DeterministicRng rng(config.rng_seed);
    LocalProposalKernel default_kernel(1u);
    const ProposalKernel & kernel = proposal != nullptr ? *proposal : default_kernel;

    bool ok = false;
    if (config.policy == SearchPolicy::SimulatedAnnealing ||
        (config.policy == SearchPolicy::RingPolymerPimc &&
         config.bead_count == 1u && config.replica_count == 1u)) {
        ok = run_single_chain_anneal(kernel, input.space, sorted_alphabet, config,
                                     start_state, initial_energy, ctx, tracker,
                                     rng, out.stats);
    } else if (config.policy == SearchPolicy::RingPolymerPimc) {
        ok = run_polymer_pimc(kernel, input.space, sorted_alphabet, config,
                              start_state, initial_energy, ctx, tracker, rng,
                              out.stats);
    } else if (config.policy == SearchPolicy::GreedyHillClimb) {
        ok = run_greedy(kernel, input.space, sorted_alphabet, config,
                        start_state, initial_energy, ctx, tracker, rng,
                        out.stats);
    } else if (config.policy == SearchPolicy::BeamSearch) {
        ok = run_beam(kernel, input.space, sorted_alphabet, config,
                      start_state, initial_energy, ctx, tracker, rng,
                      out.stats);
    } else {
        return finalize_failure(TunnelingStatus::InvalidArgument);
    }

    if (!ok) {
        return finalize_failure(ctx.status);
    }

    out.status = TunnelingStatus::Ok;
    out.reason = tunneling_status_reason(TunnelingStatus::Ok);
    out.cancelled = false;
    out.budget_exhausted = false;
    out.best_state = tracker.state;
    out.best_energy = tracker.energy;
    out.initial_energy = initial_energy;
    out.receipt_sha256 = compute_receipt_sha256(out);
    return TunnelingStatus::Ok;
}

} // namespace tunneling
} // namespace cyber_llama
