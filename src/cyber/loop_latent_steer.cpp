// Goal/evidence-steered per-loop latent modulation prototype (cyber-llama).
// Classical CPU arithmetic only; see the header for the full scope statement.

#include "cyber_llama/loop_latent_steer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

namespace cyber_llama {
namespace loop_steer {

namespace {

// ---------------------------------------------------------------------------
// Small deterministic numeric helpers
// ---------------------------------------------------------------------------

constexpr double kTiny = 1e-12;

bool finite(double x) noexcept { return std::isfinite(x); }

double clampd(double x, double lo, double hi) noexcept {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

int32_t clampi(int32_t x, int32_t lo, int32_t hi) noexcept {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

double dot(const std::vector<double> & a, const std::vector<double> & b) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

double norm2(const std::vector<double> & v) noexcept { return std::sqrt(dot(v, v)); }

bool all_finite(const std::vector<double> & v) noexcept {
    for (double x : v) {
        if (!finite(x)) return false;
    }
    return true;
}

// Deterministic splitmix64 stream (used for the synthetic core and the
// RandomSteer matched control; no randomness, no wall clock).
uint64_t splitmix64(uint64_t & state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

double uniform_signed(uint64_t & state) noexcept {
    const uint64_t bits = splitmix64(state) >> 11; // 53 bits
    return 2.0 * (static_cast<double>(bits) / 9007199254740992.0) - 1.0;
}

// ---------------------------------------------------------------------------
// Deterministic SHA-256 (standalone; no external dependency)
// ---------------------------------------------------------------------------

constexpr uint32_t kShaK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

uint32_t rotr32(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kShaK[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

std::string sha256_bytes(const void * data, size_t len) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t off = 0;
    while (len - off >= 64) {
        sha256_compress(state, p + off);
        off += 64;
    }
    const size_t rem = len - off;
    uint8_t block[64];
    std::memset(block, 0, sizeof(block));
    if (rem > 0) std::memcpy(block, p + off, rem);
    block[rem] = 0x80u;
    if (rem >= 56) {
        sha256_compress(state, block);
        std::memset(block, 0, sizeof(block));
    }
    const uint64_t bits = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xffu);
    }
    sha256_compress(state, block);

    static const char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            const uint8_t byte = static_cast<uint8_t>((state[i] >> (24 - 8 * j)) & 0xffu);
            out[static_cast<size_t>(i * 8 + j * 2)] = hex[byte >> 4];
            out[static_cast<size_t>(i * 8 + j * 2 + 1)] = hex[byte & 0x0fu];
        }
    }
    return out;
}

std::string canonical_double(double v) {
    if (!finite(v)) {
        if (std::isnan(v)) return "nan";
        return v < 0.0 ? "-inf" : "inf";
    }
    std::ostringstream os;
    os << std::setprecision(17) << v;
    return os.str();
}

std::string digest_vector(const std::vector<double> & v) {
    return sha256_bytes(v.empty() ? nullptr : v.data(), v.size() * sizeof(double));
}

// ---------------------------------------------------------------------------
// Synthetic looped core: h_{p+1} = (1-alpha) h_p + alpha tanh(A h_p + b)
// ---------------------------------------------------------------------------

struct Core {
    int32_t dim = 0;
    std::vector<double> a; // dim x dim, row-major, contractive
    std::vector<double> b; // dim
};

Core make_core(const TaskConfig & cfg, const std::vector<double> & center) {
    Core core;
    core.dim = cfg.dim;
    const size_t d = static_cast<size_t>(cfg.dim);
    core.a.assign(d * d, 0.0);
    core.b.assign(d, 0.0);

    uint64_t state = cfg.seed;
    // A = rho I - eta S with S skew-symmetric => ||A|| <= rho + eta < 1.
    const double rho = 0.78;
    const double eta = 0.10;
    for (size_t i = 0; i < d; ++i) {
        core.a[i * d + i] = rho;
        for (size_t j = i + 1; j < d; ++j) {
            const double v = uniform_signed(state);
            core.a[i * d + j] = -eta * v;
            core.a[j * d + i] = eta * v;
        }
    }
    // Bias chosen so the unsteered fixed point is offset from `center`: the
    // plain loop converges to a biased point, which is exactly what steering
    // has to correct.
    std::vector<double> bias(d, 0.0);
    for (size_t i = 0; i < d; ++i) bias[i] = 0.35 * uniform_signed(state);
    for (size_t i = 0; i < d; ++i) {
        double ah = 0.0;
        for (size_t j = 0; j < d; ++j) ah += core.a[i * d + j] * center[j];
        core.b[i] = center[i] - ah + bias[i];
    }
    return core;
}

void core_eval(const Core & core, const std::vector<double> & h,
               std::vector<double> & out) {
    const size_t d = static_cast<size_t>(core.dim);
    out.assign(d, 0.0);
    for (size_t i = 0; i < d; ++i) {
        double acc = core.b[i];
        for (size_t j = 0; j < d; ++j) acc += core.a[i * d + j] * h[j];
        out[i] = std::tanh(acc);
    }
}

// ---------------------------------------------------------------------------
// Residual / objective / constraint scoring
// ---------------------------------------------------------------------------

const std::vector<double> * effective_target(const TaskConfig & cfg) {
    if (!cfg.eval_target.empty()) return &cfg.eval_target;
    if (!cfg.goal.target.empty()) return &cfg.goal.target;
    return nullptr;
}

double rms_distance(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(a.size()));
}

double constraint_violation(const TaskConfig & cfg, const std::vector<double> & h) {
    if (cfg.goal.constraint_rows <= 0) return 0.0;
    const size_t d = static_cast<size_t>(cfg.dim);
    double worst = 0.0;
    for (int32_t r = 0; r < cfg.goal.constraint_rows; ++r) {
        const size_t base = static_cast<size_t>(r) * d;
        double acc = -cfg.goal.constraint_rhs[static_cast<size_t>(r)];
        for (size_t i = 0; i < d; ++i) acc += cfg.goal.constraint_matrix[base + i] * h[i];
        worst = std::max(worst, std::fabs(acc));
    }
    return worst;
}

double objective(const TaskConfig & cfg, const std::vector<double> & h) {
    const std::vector<double> * t = effective_target(cfg);
    if (t == nullptr) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < h.size(); ++i) {
        const double q = cfg.goal.curvature.empty() ? 1.0 : cfg.goal.curvature[i];
        const double d = h[i] - (*t)[i];
        s += q * d * d;
    }
    return 0.5 * s;
}

double fixed_point_residual(const Core & core, const std::vector<double> & h) {
    std::vector<double> f;
    core_eval(core, h, f);
    return rms_distance(f, h);
}

double residual_of(const TaskConfig & cfg, const Core & core,
                   const std::vector<double> & h) {
    const std::vector<double> * t = effective_target(cfg);
    if (t != nullptr) return rms_distance(h, *t);
    return fixed_point_residual(core, h);
}

// ---------------------------------------------------------------------------
// Canonical config / receipt
// ---------------------------------------------------------------------------

std::string canonical_claims(const std::vector<EvidenceClaim> & evidence) {
    std::ostringstream os;
    for (const EvidenceClaim & c : evidence) {
        os << c.key << ',' << canonical_double(c.value) << ','
           << canonical_double(c.confidence) << ',' << c.content_sha256 << ','
           << c.claimed_sha256 << ',' << (c.present ? 1 : 0) << ','
           << (c.quarantined ? 1 : 0) << ';';
    }
    return os.str();
}

std::string canonical_config(const TaskConfig & c) {
    const std::string claims = canonical_claims(c.evidence);
    std::ostringstream os;
    os << "dim=" << c.dim << ";loops=" << c.loops << ";seed=" << c.seed
       << ";alpha=" << canonical_double(c.alpha)
       << ";tol=" << canonical_double(c.tol)
       << ";ctol=" << canonical_double(c.constraint_tol)
       << ";mode=" << static_cast<int32_t>(c.mode)
       << ";req_ev=" << (c.require_evidence ? 1 : 0)
       << ";w=" << canonical_double(c.goal_weight) << ','
       << canonical_double(c.evidence_weight) << ','
       << canonical_double(c.constraint_weight) << ','
       << canonical_double(c.verifier_weight)
       << ";ver=" << (c.verifier_present ? 1 : 0) << ','
       << canonical_double(c.verifier_score)
       << ";trust=" << canonical_double(c.trust_radius) << ','
       << canonical_double(c.min_trust_radius) << ','
       << canonical_double(c.trust_decay) << ','
       << canonical_double(c.max_steer_norm)
       << ";gates=" << (c.enable_phase ? 1 : 0) << (c.enable_momentum ? 1 : 0)
       << (c.enable_residual ? 1 : 0)
       << ";mom=" << canonical_double(c.momentum)
       << ";warm=" << c.warmup << ";period=" << c.phase_period
       << ";rgate=" << canonical_double(c.residual_gate)
       << ";rref=" << canonical_double(c.residual_reference)
       << ";commit=" << (c.commit_at_final_only ? 1 : 0)
       << ";div=" << canonical_double(c.divergence_limit)
       << ";rseed=" << c.random_seed
       << ";init=" << digest_vector(c.initial)
       << ";eval=" << digest_vector(c.eval_target)
       << ";goal=" << digest_vector(c.goal.target)
       << ";curv=" << digest_vector(c.goal.curvature)
       << ";cm=" << digest_vector(c.goal.constraint_matrix)
       << ";cr=" << digest_vector(c.goal.constraint_rhs)
       << ";rows=" << c.goal.constraint_rows
       << ";evidence=" << sha256_bytes(claims.data(), claims.size());
    return os.str();
}

std::string canonical_receipt(const Result & r) {
    std::ostringstream os;
    os << "LLS" << kReceiptVersion;
    os << "|mode=" << static_cast<int32_t>(r.mode);
    os << "|status=" << static_cast<int32_t>(r.status);
    os << "|steer=" << (r.steering_applied ? 1 : 0);
    os << "|loops=" << r.stats.loops << "|evals=" << r.stats.core_evals
       << "|steered=" << r.stats.steered_loops << "|gated=" << r.stats.gated_off
       << "|commits=" << r.stats.commits
       << "|post=" << r.stats.post_commit_mutations;
    os << "|commit_idx=";
    for (int32_t c : r.commit_loops) os << c << ',';
    os << "|norms=";
    for (double n : r.steer_norm_per_loop) os << canonical_double(n) << ',';
    os << "|res=" << canonical_double(r.stats.initial_residual) << ','
       << canonical_double(r.stats.final_residual) << ','
       << canonical_double(r.stats.best_residual)
       << "|viol=" << canonical_double(r.stats.constraint_violation)
       << "|obj=" << canonical_double(r.stats.objective)
       << "|conv=" << (r.stats.converged ? 1 : 0)
       << "|succ=" << (r.stats.success ? 1 : 0);
    os << "|h=" << digest_vector(r.h);
    os << "|persist=" << digest_vector(r.persistent);
    os << "|notes=";
    for (const std::string & n : r.nodata) os << n << ';';
    os << "|cfg=" << canonical_config(r.config);
    return os.str();
}

// ---------------------------------------------------------------------------
// Steering derivation and bounded application
// ---------------------------------------------------------------------------

void add_goal_term(const TaskConfig & cfg, const std::vector<double> & h,
                   std::vector<double> & s) {
    if (cfg.goal.target.empty()) return;
    for (size_t i = 0; i < s.size(); ++i) {
        const double q = cfg.goal.curvature.empty() ? 1.0 : cfg.goal.curvature[i];
        s[i] += cfg.goal_weight * q * (cfg.goal.target[i] - h[i]);
    }
}

void add_evidence_term(const TaskConfig & cfg, const std::vector<double> & h,
                       std::vector<double> & s) {
    const size_t d = s.size();
    for (const EvidenceClaim & c : cfg.evidence) {
        if (!c.present || c.quarantined) continue;
        if (c.content_sha256 != c.claimed_sha256) continue;
        if (!finite(c.value) || !finite(c.confidence)) continue;
        const size_t coord = static_cast<size_t>(c.key % static_cast<uint64_t>(d));
        s[coord] += cfg.evidence_weight * clampd(c.confidence, 0.0, 1.0) *
                    (c.value - h[coord]);
    }
}

void add_constraint_term(const TaskConfig & cfg, const std::vector<double> & h,
                         std::vector<double> & s) {
    if (cfg.goal.constraint_rows <= 0) return;
    const size_t d = s.size();
    for (int32_t r = 0; r < cfg.goal.constraint_rows; ++r) {
        const size_t base = static_cast<size_t>(r) * d;
        double v = -cfg.goal.constraint_rhs[static_cast<size_t>(r)];
        for (size_t i = 0; i < d; ++i) v += cfg.goal.constraint_matrix[base + i] * h[i];
        for (size_t i = 0; i < d; ++i) {
            s[i] -= cfg.constraint_weight * cfg.goal.constraint_matrix[base + i] * v;
        }
    }
}

double trust_radius_at(const TaskConfig & cfg, int32_t loop_index) {
    const double decayed = cfg.trust_radius * std::pow(cfg.trust_decay,
                                                      static_cast<double>(loop_index));
    return clampd(decayed, cfg.min_trust_radius, cfg.max_steer_norm);
}

void project_trust(std::vector<double> & u, double radius) {
    const double n = norm2(u);
    if (n > radius && n > 0.0) {
        const double scale = radius / n;
        for (double & x : u) x *= scale;
    }
}

std::vector<double> unit_random(uint64_t seed, size_t d) {
    uint64_t state = seed;
    std::vector<double> v(d, 0.0);
    double n = 0.0;
    for (size_t i = 0; i < d; ++i) {
        v[i] = uniform_signed(state);
        n += v[i] * v[i];
    }
    n = std::sqrt(n);
    if (n <= kTiny) {
        v.assign(d, 0.0);
        v[0] = 1.0;
        return v;
    }
    for (double & x : v) x /= n;
    return v;
}

} // namespace

// ---------------------------------------------------------------------------
// Public metadata
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "synthetic classical CPU loop-steering prototype; no quantum speedup "
           "claim, no consciousness claim, no production call path";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok:                       return "OK";
        case Status::NoDataInvalidConfig:       return "NODATA:invalid-config";
        case Status::NoDataShapeMismatch:       return "NODATA:shape-mismatch";
        case Status::NoDataNonFinite:           return "NODATA:non-finite";
        case Status::NoDataEvidenceMissing:     return "NODATA:evidence-missing";
        case Status::NoDataEvidenceQuarantined: return "NODATA:evidence-quarantined";
        case Status::RedEvidenceConflict:       return "RED:evidence-conflict";
        case Status::RedEvidencePoisoned:       return "RED:evidence-poisoned";
        case Status::RedDiverged:               return "RED:diverged";
        case Status::RedUnsafeCommit:           return "RED:unsafe-intermediate-commit";
        case Status::NoDataNotConverged:        return "NODATA:not-converged";
        case Status::Tampered:                 return "RED:tampered";
    }
    return "NODATA:unknown-status";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }

bool status_red(Status status) noexcept {
    return status == Status::RedEvidenceConflict ||
           status == Status::RedEvidencePoisoned ||
           status == Status::RedDiverged ||
           status == Status::RedUnsafeCommit ||
           status == Status::Tampered;
}

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Steered:     return "steered";
        case Mode::ZeroSteer:   return "zero-steer";
        case Mode::RandomSteer: return "random-steer";
        case Mode::SteerOnly:   return "steer-only";
        case Mode::PhaseOnly:   return "phase-only";
        case Mode::PlainLoop:   return "plain-loop";
        case Mode::HeunPlain:   return "heun-plain";
    }
    return "unknown";
}

const char * verdict_name(Verdict verdict) noexcept {
    switch (verdict) {
        case Verdict::Improved:  return "improved";
        case Verdict::Parity:    return "parity";
        case Verdict::Regressed: return "regressed";
        case Verdict::Mixed:     return "mixed";
        case Verdict::Invalid:   return "invalid";
    }
    return "invalid";
}

// ---------------------------------------------------------------------------
// Evidence validation
// ---------------------------------------------------------------------------

EvidenceSummary summarize_evidence(const std::vector<EvidenceClaim> & evidence) {
    EvidenceSummary summary;
    const std::string canon = canonical_claims(evidence);
    summary.digest = sha256_bytes(canon.data(), canon.size());

    std::vector<std::pair<uint64_t, double>> accepted;
    std::vector<uint64_t> conflict_keys;
    for (const EvidenceClaim & c : evidence) {
        if (!c.present) continue;
        if (!finite(c.value) || !finite(c.confidence) ||
            c.confidence < 0.0 || c.confidence > 1.0) {
            ++summary.poisoned;
            continue;
        }
        if (c.quarantined) {
            ++summary.quarantined;
            continue;
        }
        if (c.content_sha256 != c.claimed_sha256) {
            ++summary.poisoned;
            continue;
        }
        ++summary.accepted;
        bool conflicted = false;
        for (const auto & prev : accepted) {
            if (prev.first == c.key && std::fabs(prev.second - c.value) > 1e-9) {
                conflicted = true;
                break;
            }
        }
        if (conflicted) {
            if (std::find(conflict_keys.begin(), conflict_keys.end(), c.key) ==
                conflict_keys.end()) {
                conflict_keys.push_back(c.key);
                ++summary.conflicts;
            }
        }
        accepted.emplace_back(c.key, c.value);
    }

    if (summary.poisoned > 0) {
        summary.status = Status::RedEvidencePoisoned;
        summary.notes.push_back("RED:evidence-poisoned");
    } else if (summary.conflicts > 0) {
        summary.status = Status::RedEvidenceConflict;
        summary.notes.push_back("RED:evidence-conflict");
    } else if (summary.accepted == 0) {
        if (summary.quarantined > 0) {
            summary.status = Status::NoDataEvidenceQuarantined;
            summary.notes.push_back("NODATA:evidence-quarantined");
        } else {
            summary.status = Status::NoDataEvidenceMissing;
            summary.notes.push_back("NODATA:evidence-missing");
        }
    }
    return summary;
}

// ---------------------------------------------------------------------------
// Config handling
// ---------------------------------------------------------------------------

TaskConfig sanitize_config(const TaskConfig & cfg) {
    TaskConfig out = cfg;
    out.dim = clampi(out.dim, 1, kHardMaxDim);
    out.loops = clampi(out.loops, 1, kHardMaxLoops);
    out.alpha = finite(out.alpha) ? clampd(out.alpha, 1e-3, 1.0) : 0.5;
    out.tol = finite(out.tol) ? std::max(out.tol, 1e-12) : 1e-4;
    out.constraint_tol = finite(out.constraint_tol)
                             ? std::max(out.constraint_tol, 1e-12) : 1e-4;
    out.goal_weight = finite(out.goal_weight) ? clampd(out.goal_weight, 0.0, 1e6) : 1.0;
    out.evidence_weight =
        finite(out.evidence_weight) ? clampd(out.evidence_weight, 0.0, 1e6) : 0.8;
    out.constraint_weight =
        finite(out.constraint_weight) ? clampd(out.constraint_weight, 0.0, 1e6) : 1.0;
    out.verifier_weight =
        finite(out.verifier_weight) ? clampd(out.verifier_weight, 0.0, 1e6) : 0.3;
    out.verifier_score =
        finite(out.verifier_score) ? clampd(out.verifier_score, 0.0, 1.0) : 0.0;
    out.trust_radius =
        finite(out.trust_radius) ? clampd(out.trust_radius, 1e-6, 1e3) : 0.5;
    out.max_steer_norm =
        finite(out.max_steer_norm) ? clampd(out.max_steer_norm, 1e-6, 1e3) : 2.0;
    out.min_trust_radius = finite(out.min_trust_radius)
                               ? clampd(out.min_trust_radius, 1e-9, out.trust_radius)
                               : std::min(1e-3, out.trust_radius);
    out.trust_decay =
        finite(out.trust_decay) ? clampd(out.trust_decay, 1e-3, 1.0) : 0.97;
    out.momentum = finite(out.momentum) ? clampd(out.momentum, 0.0, 0.999) : 0.5;
    out.warmup = clampi(out.warmup, 0, out.loops);
    out.phase_period = clampi(out.phase_period, 1, out.loops);
    out.residual_gate =
        finite(out.residual_gate) ? std::max(out.residual_gate, 0.0) : 1e-6;
    out.residual_reference =
        finite(out.residual_reference) ? std::max(out.residual_reference, 0.0) : 0.0;
    out.divergence_limit =
        finite(out.divergence_limit) ? clampd(out.divergence_limit, 1.0, 1e12) : 1e6;
    out.commit_at_final_only = true;
    for (EvidenceClaim & c : out.evidence) {
        if (finite(c.confidence)) c.confidence = clampd(c.confidence, 0.0, 1.0);
    }
    for (double & q : out.goal.curvature) {
        if (finite(q)) q = std::max(q, 1e-6);
    }
    return out;
}

Status validate_config(const TaskConfig & cfg) noexcept {
    if (cfg.dim < 1 || cfg.dim > kHardMaxDim || cfg.loops < 1 ||
        cfg.loops > kHardMaxLoops) {
        return Status::NoDataInvalidConfig;
    }
    const size_t d = static_cast<size_t>(cfg.dim);

    // Numeric parameter finiteness first, then ranges.
    const double params[] = {
        cfg.alpha, cfg.tol, cfg.constraint_tol, cfg.goal_weight,
        cfg.evidence_weight, cfg.constraint_weight, cfg.verifier_weight,
        cfg.verifier_score, cfg.trust_radius, cfg.min_trust_radius,
        cfg.trust_decay, cfg.max_steer_norm, cfg.momentum, cfg.residual_gate,
        cfg.residual_reference, cfg.divergence_limit,
    };
    for (double p : params) {
        if (!finite(p)) return Status::NoDataNonFinite;
    }
    for (const EvidenceClaim & c : cfg.evidence) {
        if (!finite(c.value) || !finite(c.confidence)) return Status::NoDataNonFinite;
    }
    if (!all_finite(cfg.initial) || !all_finite(cfg.goal.target) ||
        !all_finite(cfg.goal.curvature) || !all_finite(cfg.eval_target) ||
        !all_finite(cfg.goal.constraint_matrix) ||
        !all_finite(cfg.goal.constraint_rhs)) {
        return Status::NoDataNonFinite;
    }

    if (!(cfg.alpha > 0.0 && cfg.alpha <= 1.0) || !(cfg.tol > 0.0) ||
        !(cfg.constraint_tol > 0.0) || cfg.goal_weight < 0.0 ||
        cfg.evidence_weight < 0.0 || cfg.constraint_weight < 0.0 ||
        cfg.verifier_weight < 0.0 || cfg.verifier_score < 0.0 ||
        cfg.verifier_score > 1.0 || !(cfg.trust_radius > 0.0) ||
        !(cfg.min_trust_radius > 0.0) || cfg.min_trust_radius > cfg.trust_radius ||
        !(cfg.trust_decay > 0.0) || cfg.trust_decay > 1.0 ||
        !(cfg.max_steer_norm > 0.0) || cfg.momentum < 0.0 || cfg.momentum >= 1.0 ||
        cfg.warmup < 0 || cfg.warmup > cfg.loops || cfg.phase_period < 1 ||
        cfg.residual_gate < 0.0 || cfg.residual_reference < 0.0 ||
        !(cfg.divergence_limit > 0.0) ||
        static_cast<int32_t>(cfg.evidence.size()) > kMaxEvidence ||
        cfg.goal.constraint_rows < 0) {
        return Status::NoDataInvalidConfig;
    }

    if ((!cfg.initial.empty() && cfg.initial.size() != d) ||
        (!cfg.goal.target.empty() && cfg.goal.target.size() != d) ||
        (!cfg.goal.curvature.empty() && cfg.goal.curvature.size() != d) ||
        (!cfg.eval_target.empty() && cfg.eval_target.size() != d)) {
        return Status::NoDataShapeMismatch;
    }
    const size_t rows = static_cast<size_t>(cfg.goal.constraint_rows);
    if (cfg.goal.constraint_matrix.size() != rows * d ||
        cfg.goal.constraint_rhs.size() != rows) {
        return Status::NoDataShapeMismatch;
    }
    for (double q : cfg.goal.curvature) {
        if (!(q > 0.0)) return Status::NoDataInvalidConfig;
    }
    for (const EvidenceClaim & c : cfg.evidence) {
        if (c.present && (c.confidence < 0.0 || c.confidence > 1.0)) {
            return Status::NoDataInvalidConfig;
        }
    }
    if (!cfg.commit_at_final_only) return Status::RedUnsafeCommit;
    return Status::Ok;
}

const char * config_reason(const TaskConfig & cfg) noexcept {
    return status_reason(validate_config(cfg));
}

// ---------------------------------------------------------------------------
// Loop safety rules
// ---------------------------------------------------------------------------

bool loop_commits_state(int32_t loop_index, int32_t loops) noexcept {
    return loops > 0 && loop_index == loops - 1;
}

bool loop_safe_for_steering(int32_t loop_index, int32_t loops) noexcept {
    return loops > 0 && loop_index >= 0 && loop_index < loops;
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

Result run_loop(const TaskConfig & cfg) {
    Result r;
    r.config = cfg;
    r.mode = cfg.mode;

    const Status cfg_status = validate_config(cfg);
    if (!status_ok(cfg_status)) {
        r.status = cfg_status;
        const int32_t d = clampi(cfg.dim, 1, kHardMaxDim);
        r.h.assign(static_cast<size_t>(d), 0.0);
        if (static_cast<int32_t>(cfg.initial.size()) == d) r.h = cfg.initial;
        r.persistent = r.h;
        r.nodata.push_back(status_reason(cfg_status));
        r.receipt_sha256 = receipt_sha256(r);
        return r;
    }

    const int32_t dim = cfg.dim;
    const int32_t loops = cfg.loops;
    const size_t d = static_cast<size_t>(dim);
    const std::vector<double> h0 =
        cfg.initial.empty() ? std::vector<double>(d, 0.0) : cfg.initial;

    r.h = h0;
    r.persistent = h0;
    r.status = Status::Ok;

    // Evidence gate. RED disables steering; required NODATA disables it too,
    // optional NODATA is recorded and goal/constraint steering may continue.
    const EvidenceSummary ev = summarize_evidence(cfg.evidence);
    bool steering_enabled = cfg.mode == Mode::Steered || cfg.mode == Mode::ZeroSteer ||
                            cfg.mode == Mode::RandomSteer || cfg.mode == Mode::SteerOnly ||
                            cfg.mode == Mode::PhaseOnly;
    if (!status_ok(ev.status)) {
        for (const std::string & n : ev.notes) r.nodata.push_back(n);
        const bool has_other_signal = !cfg.goal.target.empty() ||
                                      cfg.goal.constraint_rows > 0;
        if (status_red(ev.status) || cfg.require_evidence || !has_other_signal) {
            r.status = ev.status;
            steering_enabled = false;
        }
    }
    if (steering_enabled && !cfg.verifier_present) {
        r.nodata.push_back("NODATA:verifier-missing");
    }

    // Synthetic core, centred on the scoring target when one exists so the
    // unsteered fixed point is a biased point near (not at) it.
    const std::vector<double> * center = effective_target(cfg);
    const std::vector<double> origin(d, 0.0);
    const Core core = make_core(cfg, center != nullptr ? *center : origin);

    double residual = residual_of(cfg, core, r.h);
    r.stats.initial_residual = residual;
    r.stats.best_residual = residual;
    const double residual_ref =
        cfg.residual_reference > 0.0 ? cfg.residual_reference
                                    : std::max(residual, kTiny);
    const double divergence_scale =
        cfg.divergence_limit * std::max(1.0, norm2(h0));

    std::vector<double> momentum(d, 0.0);
    std::vector<double> f;
    std::vector<double> u;
    bool diverged = false;

    for (int32_t p = 0; p < loops; ++p) {
        r.stats.loops = p + 1;

        // 1. Derive the raw content steering vector.
        u.assign(d, 0.0);
        add_goal_term(cfg, r.h, u);
        add_evidence_term(cfg, r.h, u);
        add_constraint_term(cfg, r.h, u);
        if (cfg.verifier_present) {
            const double factor = 1.0 + cfg.verifier_weight * (cfg.verifier_score - 0.5);
            for (double & x : u) x *= factor;
        }

        // 2. Gates (mode ablations switch them off explicitly).
        const bool gate_phase = cfg.enable_phase && cfg.mode != Mode::SteerOnly;
        const bool gate_momentum = cfg.enable_momentum && cfg.mode != Mode::SteerOnly &&
                                   cfg.mode != Mode::PhaseOnly;
        const bool gate_residual = cfg.enable_residual && cfg.mode != Mode::SteerOnly &&
                                   cfg.mode != Mode::PhaseOnly;

        if (!steering_enabled) u.assign(d, 0.0);

        bool phase_active = true;
        if (gate_phase) {
            phase_active = p >= cfg.warmup &&
                           (cfg.phase_period <= 1 ||
                            ((p - cfg.warmup) % cfg.phase_period) == 0);
        }

        if (gate_momentum) {
            for (size_t i = 0; i < d; ++i) {
                momentum[i] = cfg.momentum * momentum[i] + (1.0 - cfg.momentum) * u[i];
                u[i] = momentum[i];
            }
        }

        if (gate_residual) {
            double gate = 0.0;
            if (residual > cfg.residual_gate) {
                gate = clampd(residual / residual_ref, 0.0, 1.0);
            }
            for (double & x : u) x *= gate;
        }

        // Phase is a strict application gate: momentum may carry over between
        // active loops, but an inactive loop applies exactly zero.
        if (!phase_active) {
            u.assign(d, 0.0);
            ++r.stats.gated_off;
        }

        // 3. Matched-control transforms.
        if (cfg.mode == Mode::ZeroSteer) {
            u.assign(d, 0.0);
        } else if (cfg.mode == Mode::RandomSteer) {
            const double n = norm2(u);
            const std::vector<double> dir = unit_random(cfg.random_seed +
                                                       static_cast<uint64_t>(p), d);
            for (size_t i = 0; i < d; ++i) u[i] = dir[i] * n;
        } else if (cfg.mode == Mode::PhaseOnly) {
            u.assign(d, 0.0);
            if (steering_enabled && phase_active) {
                const size_t axis = static_cast<size_t>(p) % d;
                u[axis] = trust_radius_at(cfg, p);
            }
        }

        // 4. Bounded norm projection (trust region + absolute cap).
        const double radius = trust_radius_at(cfg, p);
        project_trust(u, radius);
        const double applied = norm2(u);
        r.steer_norm_per_loop.push_back(applied);
        if (applied > 0.0) r.steering_applied = true;
        if (applied > 0.0) ++r.stats.steered_loops;
        r.stats.max_steer_norm = std::max(r.stats.max_steer_norm, applied);
        r.stats.final_steer_norm = applied;

        // 5. Core evaluation and update.
        std::vector<double> h_new(d, 0.0);
        if (cfg.mode == Mode::HeunPlain) {
            std::vector<double> g1(d, 0.0);
            core_eval(core, r.h, f);
            for (size_t i = 0; i < d; ++i) g1[i] = f[i] - r.h[i];
            std::vector<double> mid(d, 0.0);
            for (size_t i = 0; i < d; ++i) mid[i] = r.h[i] + 0.5 * cfg.alpha * g1[i];
            std::vector<double> g2(d, 0.0);
            core_eval(core, mid, f);
            for (size_t i = 0; i < d; ++i) g2[i] = f[i] - mid[i];
            for (size_t i = 0; i < d; ++i) h_new[i] = r.h[i] + cfg.alpha * g2[i];
            r.stats.core_evals += 2;
        } else {
            std::vector<double> h_steered(d, 0.0);
            for (size_t i = 0; i < d; ++i) h_steered[i] = r.h[i] + u[i];
            core_eval(core, h_steered, f);
            for (size_t i = 0; i < d; ++i) {
                h_new[i] = (1.0 - cfg.alpha) * r.h[i] + cfg.alpha * f[i];
            }
            r.stats.core_evals += 1;
        }

        // 6. Divergence guard: never commit or accept a non-finite blow-up.
        if (!all_finite(h_new) || norm2(h_new) > divergence_scale) {
            diverged = true;
            break;
        }

        // 7. Final-pass-only commit of the persistent recurrent state.
        if (loop_commits_state(p, loops)) {
            r.persistent = h_new;
            r.commit_loops.push_back(p);
            ++r.stats.commits;
        } else if (!r.commit_loops.empty()) {
            ++r.stats.post_commit_mutations;
        }

        r.h = h_new;
        residual = residual_of(cfg, core, r.h);
        r.stats.best_residual = std::min(r.stats.best_residual, residual);
    }

    r.stats.final_residual = residual;
    r.stats.constraint_violation = constraint_violation(cfg, r.h);
    r.stats.objective = objective(cfg, r.h);
    {
        const std::vector<double> * t = effective_target(cfg);
        bool primary_ok = false;
        if (t != nullptr) {
            primary_ok = residual <= cfg.tol &&
                         r.stats.constraint_violation <= cfg.constraint_tol;
        } else if (cfg.goal.constraint_rows > 0) {
            primary_ok = r.stats.constraint_violation <= cfg.constraint_tol;
        } else {
            primary_ok = residual <= cfg.tol;
        }
        r.stats.converged = primary_ok;
    }

    if (diverged) {
        r.status = Status::RedDiverged;
        r.nodata.push_back("RED:diverged");
    } else if (status_red(r.status)) {
        // Evidence RED already recorded; the loop ran unsteered as fallback.
    } else if (!status_ok(r.status)) {
        // Required evidence NODATA stays NODATA even if the plain loop converged.
    } else if (!r.stats.converged) {
        r.status = Status::NoDataNotConverged;
        r.nodata.push_back("NODATA:not-converged");
    } else {
        r.status = Status::Ok;
    }
    r.stats.success = r.stats.converged && status_ok(r.status);

    r.receipt_sha256 = receipt_sha256(r);
    return r;
}

// ---------------------------------------------------------------------------
// Matched comparison
// ---------------------------------------------------------------------------

ModeComparison compare_modes(const TaskConfig & cfg, Mode reference, Mode candidate) {
    ModeComparison cmp;
    cmp.reference = reference;
    cmp.candidate = candidate;
    TaskConfig ref_cfg = cfg;
    ref_cfg.mode = reference;
    TaskConfig cand_cfg = cfg;
    cand_cfg.mode = candidate;
    cmp.reference_result = run_loop(ref_cfg);
    cmp.candidate_result = run_loop(cand_cfg);

    const Result & ref = cmp.reference_result;
    const Result & cand = cmp.candidate_result;
    cmp.residual_delta = ref.stats.final_residual - cand.stats.final_residual;
    cmp.constraint_delta = ref.stats.constraint_violation - cand.stats.constraint_violation;
    cmp.objective_delta = ref.stats.objective - cand.stats.objective;
    cmp.success_improved = cand.stats.success && !ref.stats.success;
    cmp.success_regressed = ref.stats.success && !cand.stats.success;
    const double slack = 1e-9;
    cmp.candidate_not_worse =
        cand.stats.final_residual <= ref.stats.final_residual + slack &&
        cand.stats.constraint_violation <= ref.stats.constraint_violation + slack;

    const std::vector<double> * t = effective_target(cfg);
    double primary_ref = ref.stats.final_residual;
    double primary_cand = cand.stats.final_residual;
    if (t == nullptr && cfg.goal.constraint_rows > 0) {
        primary_ref = ref.stats.constraint_violation;
        primary_cand = cand.stats.constraint_violation;
    }
    const double delta = primary_ref - primary_cand;
    const double scale = std::max(1e-9, std::fabs(primary_ref));
    if (cmp.success_improved) {
        cmp.verdict = Verdict::Improved;
    } else if (cmp.success_regressed) {
        cmp.verdict = Verdict::Regressed;
    } else if (delta > std::max(1e-6, 0.01 * scale)) {
        cmp.verdict = Verdict::Improved;
    } else if (delta < -std::max(1e-6, 0.01 * scale)) {
        cmp.verdict = Verdict::Regressed;
    } else if (std::fabs(cmp.objective_delta) >
               std::max(1e-6, 0.01 * std::fabs(ref.stats.objective))) {
        cmp.verdict = Verdict::Mixed;
    } else {
        cmp.verdict = Verdict::Parity;
    }

    std::ostringstream os;
    os << std::setprecision(6)
       << "reference=" << mode_name(reference) << " candidate=" << mode_name(candidate)
       << " residual(ref=" << ref.stats.final_residual
       << ",cand=" << cand.stats.final_residual
       << ",delta=" << cmp.residual_delta << ")"
       << " violation(ref=" << ref.stats.constraint_violation
       << ",cand=" << cand.stats.constraint_violation
       << ",delta=" << cmp.constraint_delta << ")"
       << " objective(ref=" << ref.stats.objective
       << ",cand=" << cand.stats.objective
       << ",delta=" << cmp.objective_delta << ")"
       << " success(ref=" << (ref.stats.success ? 1 : 0)
       << ",cand=" << (cand.stats.success ? 1 : 0) << ")"
       << " verdict=" << verdict_name(cmp.verdict);
    cmp.summary = os.str();
    return cmp;
}

// ---------------------------------------------------------------------------
// Public SHA / receipt API
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    return sha256_bytes(data.data(), data.size());
}

std::string sha256_hex(const void * data, size_t len) {
    return sha256_bytes(data, len);
}

std::string receipt_sha256(const Result & result) {
    const std::string canon = canonical_receipt(result);
    return sha256_bytes(canon.data(), canon.size());
}

bool verify_receipt(const Result & result) noexcept {
    try {
        return receipt_sha256(result) == result.receipt_sha256;
    } catch (...) {
        return false;
    }
}

} // namespace loop_steer
} // namespace cyber_llama
