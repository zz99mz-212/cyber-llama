// Clean-room deterministic latent loop trajectory search / beam-recombination
// reasoning prototype (R312). Classic CPU, synthetic fixtures, no llama/ggml
// dependency, no quantum/consciousness claim. See header for scope.

#include "cyber_llama/latent_loop_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <utility>

namespace cyber_llama {
namespace latent_loop_search {

namespace {

constexpr double kImprovementEps = 1.0e-9;
constexpr double kDuplicateEps = 1.0e-12;
constexpr double kZeroNormEps = 1.0e-15;
constexpr char kEnvironmentDomain[] =
        "cyber-llama.latent-loop-search.environment/v1";
constexpr char kInputDomain[] =
        "cyber-llama.latent-loop-search.input/v1";
constexpr char kReceiptDomain[] =
        "cyber-llama.latent-loop-search.receipt/v1";
constexpr char kResultDomain[] =
        "cyber-llama.latent-loop-search.result/v1";
constexpr char kSignatureDomain[] =
        "cyber-llama.latent-loop-search.signature/v1";
constexpr char kSignatureScheme[] =
        "deterministic-sha256-domain-separated-integrity-v1";

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (self-contained, no external dependency)
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        total_bits_ += static_cast<uint64_t>(len) * 8u;
        while (len > 0u) {
            const size_t take = std::min(len, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == sizeof(buf_)) {
                transform(buf_);
                buf_len_ = 0u;
            }
        }
    }

    void update(std::string_view sv) {
        if (!sv.empty()) {
            update(reinterpret_cast<const uint8_t *>(sv.data()), sv.size());
        }
    }

    std::string final_hex() {
        const uint64_t bits = total_bits_;
        const uint8_t pad = 0x80u;
        // Manual update so the length counter is not modified by padding.
        append_raw(&pad, 1u);
        uint8_t zero = 0u;
        while (buf_len_ != 56u) {
            append_raw(&zero, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
        }
        append_raw(len_be, 8u);
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64u);
        for (uint32_t word : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(hex[(word >> shift) & 0xFu]);
            }
        }
        return out;
    }

private:
    void reset() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        buf_len_ = 0u;
        total_bits_ = 0u;
    }

    void append_raw(const uint8_t * data, size_t len) {
        while (len > 0u) {
            const size_t take = std::min(len, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == sizeof(buf_)) {
                transform(buf_);
                buf_len_ = 0u;
            }
        }
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8];
    uint8_t buf_[64];
    size_t buf_len_ = 0u;
    uint64_t total_bits_ = 0u;
};

// ---------------------------------------------------------------------------
// Deterministic math / hashing helpers
// ---------------------------------------------------------------------------

bool finite_d(double v) { return std::isfinite(v); }

bool finite_vec(const std::vector<double> & v) {
    for (double x : v) {
        if (!finite_d(x)) return false;
    }
    return true;
}

double vec_norm(const std::vector<double> & v) {
    double sum = 0.0;
    for (double x : v) sum += x * x;
    return std::sqrt(sum);
}

double vec_dist(const std::vector<double> & a, const std::vector<double> & b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

double vec_cosine(const std::vector<double> & a, const std::vector<double> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na <= kZeroNormEps || nb <= kZeroNormEps) return 0.0;
    double c = dot / std::sqrt(na * nb);
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    return c;
}

bool vec_duplicate(const std::vector<double> & a,
                   const std::vector<double> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > kDuplicateEps) return false;
    }
    return true;
}

uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t mix_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    uint64_t s = a ^ 0x9e3779b97f4a7c15ULL;
    s ^= b + 0x9e3779b97f4a7c15ULL + (s << 6) + (s >> 2);
    s ^= c + 0x517cc1b727220a95ULL + (s << 6) + (s >> 2);
    s ^= d + 0x94d049bb133111ebULL + (s << 6) + (s >> 2);
    return splitmix64(s);
}

// ---------------------------------------------------------------------------
// JSON / formatting helpers
// ---------------------------------------------------------------------------

std::string format_double(double v) {
    if (!std::isfinite(v)) return "null";
    if (v == 0.0) v = 0.0;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(12) << v;
    return oss.str();
}

void append_json_string(std::string & out, std::string_view sv) {
    out.push_back('"');
    for (unsigned char c : sv) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x",
                              static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

void append_json_vector(std::string & out, const std::vector<double> & v) {
    out.push_back('[');
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0u) out.push_back(',');
        out += format_double(v[i]);
    }
    out.push_back(']');
}

std::string state_sha256(const std::vector<double> & state) {
    std::string material = "cyber-llama.latent-loop-search.state/v1\n";
    material.push_back('[');
    for (size_t i = 0; i < state.size(); ++i) {
        if (i != 0u) material.push_back(',');
        material += format_double(state[i]);
    }
    material.push_back(']');
    return sha256_hex(material);
}

void append_candidate_json(std::string & out, const CandidateRecord & c) {
    out.push_back('{');
    out += "\"id\":" + std::to_string(c.id);
    out += ",\"parent_id\":" + std::to_string(c.parent_id);
    out += ",\"depth\":" + std::to_string(c.depth);
    out += ",\"origin\":";
    append_json_string(out, c.origin);
    out += ",\"residual\":" + format_double(c.residual);
    out += ",\"energy\":" + format_double(c.energy);
    out += ",\"latent_error\":" + format_double(c.latent_error);
    out += ",\"rank_score\":" + format_double(c.rank_score);
    out += ",\"verifier_score\":" + format_double(c.verifier_score);
    out += ",\"verifier_used\":";
    out += c.verifier_used ? "true" : "false";
    out += ",\"verifier_passed\":";
    out += c.verifier_passed ? "true" : "false";
    out += ",\"recombined\":";
    out += c.recombined ? "true" : "false";
    out += ",\"rolled_back\":";
    out += c.rolled_back ? "true" : "false";
    out += ",\"state_sha256\":";
    append_json_string(out, c.state_sha256);
    out += ",\"state\":";
    append_json_vector(out, c.state);
    out.push_back('}');
}

// ---------------------------------------------------------------------------
// Synthetic task operators (planted deterministic structure)
// ---------------------------------------------------------------------------

std::vector<double> unimodal_target(uint32_t dim, uint64_t seed) {
    const double sgn = (seed & 1u) != 0u ? -1.0 : 1.0;
    std::vector<double> t(dim, 0.0);
    for (uint32_t i = 0; i < dim; ++i) {
        const double mag = 0.5 - 0.05 * static_cast<double>(i % 10u);
        t[i] = sgn * ((i % 2u) == 0u ? mag : -mag);
    }
    return t;
}

struct Well {
    std::vector<double> center;
    double depth = 0.0;
};

std::vector<Well> multi_branch_wells(uint32_t dim) {
    std::vector<Well> wells(4);
    for (auto & w : wells) w.center.assign(dim, 0.0);
    wells[0].center[0] = 0.0;
    wells[0].center[1] = 0.0;
    wells[0].depth = 0.0;
    wells[1].center[0] = 1.5;
    wells[1].center[1] = 0.0;
    wells[1].depth = 0.25;
    wells[2].center[0] = 0.0;
    wells[2].center[1] = 1.5;
    wells[2].depth = 0.35;
    wells[3].center[0] = 1.5;
    wells[3].center[1] = 1.5;
    wells[3].depth = 0.60;
    return wells;
}

std::vector<Well> random_trap_wells(uint32_t dim, uint64_t seed) {
    std::vector<Well> wells(5);
    uint64_t state = seed ^ 0x6a09e667f3bcc909ULL;
    for (size_t w = 0; w < wells.size(); ++w) {
        wells[w].center.resize(dim);
        for (uint32_t i = 0; i < dim; ++i) {
            const uint64_t bits = splitmix64(state);
            const double u = static_cast<double>(bits >> 11) /
                             static_cast<double>(1ULL << 53);
            wells[w].center[i] = (u * 2.0 - 1.0) * 1.5;
        }
        const uint64_t dbits = splitmix64(state);
        const double du = static_cast<double>(dbits >> 11) /
                          static_cast<double>(1ULL << 53);
        wells[w].depth = 0.15 + 0.20 * du; // minima in [-0.35, -0.15]
    }
    return wells;
}

size_t pick_winner_well(const std::vector<double> & x,
                        const std::vector<Well> & wells) {
    size_t winner = 0u;
    double best = std::numeric_limits<double>::infinity();
    for (size_t w = 0; w < wells.size(); ++w) {
        double d2 = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double d = x[i] - wells[w].center[i];
            d2 += d * d;
        }
        const double s = 0.5 * d2 - wells[w].depth;
        if (s < best) {
            best = s;
            winner = w;
        }
    }
    return winner;
}

void well_transition(const std::vector<double> & x,
                     const std::vector<Well> & wells, double alpha,
                     std::vector<double> & y) {
    const size_t winner = pick_winner_well(x, wells);
    y.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] + alpha * (wells[winner].center[i] - x[i]);
    }
}

void associative_centers(const std::vector<double> & x, uint32_t dim,
                         std::vector<double> & a, std::vector<double> & b) {
    a.assign(dim, 0.0);
    b.assign(dim, 0.0);
    const bool branch_a = x[0] >= x[1];
    if (branch_a) {
        a[0] = 1.0;
        b[0] = 1.0;
    } else {
        a[1] = 1.0;
        b[1] = 1.0;
    }
}

std::vector<double> associative_target(uint32_t dim) {
    std::vector<double> t(dim, 0.0);
    if (dim >= 2u) {
        t[0] = 0.5;
        t[1] = 0.5;
    }
    return t;
}

std::vector<double> retrieval_target(uint32_t dim) {
    std::vector<double> t(dim, 0.0);
    if (dim >= 4u) {
        t[0] = 0.8;
        t[1] = 0.6;
        t[2] = -0.4;
        t[3] = 0.2;
    }
    return t;
}

std::vector<double> optimization_target(uint32_t dim) {
    std::vector<double> t(dim, 0.0);
    if (dim >= 1u) t[0] = -1.08;
    if (dim >= 2u) t[1] = -1.08;
    return t;
}

void builtin_transition(const Environment & env, const std::vector<double> & x,
                        std::vector<double> & y) {
    const uint32_t dim = env.dim;
    y.assign(dim, 0.0);
    switch (env.synthetic_task) {
    case SyntheticTask::MultiBranch: {
        const std::vector<Well> wells = multi_branch_wells(dim);
        well_transition(x, wells, 0.5, y);
        break;
    }
    case SyntheticTask::Associative: {
        std::vector<double> ca, cb;
        associative_centers(x, dim, ca, cb);
        for (uint32_t i = 0; i < dim; ++i) {
            y[i] = 0.6 * x[i] + 0.4 * ca[i];
        }
        (void) cb;
        break;
    }
    case SyntheticTask::Retrieval: {
        const std::vector<double> target = retrieval_target(dim);
        if (x[0] >= 0.4) {
            for (uint32_t i = 0; i < dim; ++i) {
                y[i] = 0.5 * x[i] + 0.5 * target[i];
            }
        } else {
            for (uint32_t i = 0; i < dim; ++i) y[i] = 0.5 * x[i];
        }
        break;
    }
    case SyntheticTask::Optimization: {
        const double eta = 0.15;
        for (uint32_t i = 0; i < dim; ++i) {
            double grad = x[i];
            if (i < 2u) grad = x[i] * x[i] * x[i] - x[i] + 0.2;
            y[i] = x[i] - eta * grad;
        }
        break;
    }
    case SyntheticTask::Unimodal: {
        const std::vector<double> target = unimodal_target(dim, env.task_seed);
        const double alpha = 0.45;
        for (uint32_t i = 0; i < dim; ++i) {
            y[i] = (1.0 - alpha) * x[i] + alpha * target[i];
        }
        break;
    }
    case SyntheticTask::RandomTrap: {
        const std::vector<Well> wells =
                random_trap_wells(dim, env.task_seed);
        well_transition(x, wells, 0.5, y);
        break;
    }
    case SyntheticTask::Custom:
    default:
        y.assign(dim, 0.0);
        break;
    }
}

void builtin_score(const Environment & env, const std::vector<double> & x,
                   double & energy, double & error) {
    const uint32_t dim = env.dim;
    energy = 0.0;
    error = 0.0;
    switch (env.synthetic_task) {
    case SyntheticTask::MultiBranch: {
        const std::vector<Well> wells = multi_branch_wells(dim);
        double d2 = 0.0;
        const size_t winner = pick_winner_well(x, wells);
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - wells[winner].center[i];
            d2 += d * d;
        }
        double extra = 0.0;
        for (uint32_t i = 2u; i < dim; ++i) extra += x[i] * x[i];
        energy = 0.5 * d2 - wells[winner].depth + 0.05 * extra;
        double e2 = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - wells[3].center[i];
            e2 += d * d;
        }
        error = std::sqrt(e2);
        break;
    }
    case SyntheticTask::Associative: {
        const std::vector<double> target = associative_target(dim);
        double d2 = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - target[i];
            d2 += d * d;
        }
        energy = 0.5 * d2;
        error = std::sqrt(d2);
        break;
    }
    case SyntheticTask::Retrieval: {
        const std::vector<double> target = retrieval_target(dim);
        double d2 = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - target[i];
            d2 += d * d;
        }
        energy = 0.5 * d2;
        error = std::sqrt(d2);
        break;
    }
    case SyntheticTask::Optimization: {
        double v = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            if (i < 2u) {
                const double xi2 = x[i] * x[i];
                v += 0.25 * (xi2 - 1.0) * (xi2 - 1.0) + 0.2 * x[i];
            } else {
                v += 0.5 * x[i] * x[i];
            }
        }
        energy = v;
        const std::vector<double> target = optimization_target(dim);
        double d2 = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - target[i];
            d2 += d * d;
        }
        error = std::sqrt(d2);
        break;
    }
    case SyntheticTask::Unimodal: {
        const std::vector<double> target = unimodal_target(dim, env.task_seed);
        double d2 = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - target[i];
            d2 += d * d;
        }
        energy = 0.5 * d2;
        error = std::sqrt(d2);
        break;
    }
    case SyntheticTask::RandomTrap: {
        const std::vector<Well> wells =
                random_trap_wells(dim, env.task_seed);
        const size_t winner = pick_winner_well(x, wells);
        double d2 = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - wells[winner].center[i];
            d2 += d * d;
        }
        energy = 0.5 * d2 - wells[winner].depth;
        double e2 = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = x[i] - wells[0].center[i];
            e2 += d * d;
        }
        error = std::sqrt(e2);
        break;
    }
    case SyntheticTask::Custom:
    default:
        break;
    }
}

double pow_decay(double decay, uint32_t depth_minus_one) {
    double v = 1.0;
    for (uint32_t i = 0; i < depth_minus_one; ++i) v *= decay;
    return v;
}

std::vector<double> perturbation_direction(const Config & cfg, uint32_t dim,
                                           uint32_t depth, uint32_t parent_idx,
                                           uint32_t j) {
    const uint32_t idx = parent_idx * cfg.perturb_per_parent + j;
    const uint32_t axis_slots = 2u * dim;
    std::vector<double> dir(dim, 0.0);
    if (idx < axis_slots) {
        // Rotate the per-parent axis pair with loop depth so delayed-payoff
        // branches can perturb complementary coordinates over time.
        const uint32_t axis =
                (parent_idx + depth - 1u + (j / 2u)) % dim;
        const double sign = (j % 2u == 0u) ? 1.0 : -1.0;
        dir[axis] = sign;
        return dir;
    }
    uint64_t st = mix_u64(cfg.seed, depth, parent_idx, j);
    double n2 = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const uint64_t bits = splitmix64(st);
        const double u = static_cast<double>(bits >> 11) /
                         static_cast<double>(1ULL << 53);
        dir[i] = u * 2.0 - 1.0;
        n2 += dir[i] * dir[i];
    }
    if (n2 <= kZeroNormEps) {
        dir[idx % dim] = 1.0;
        return dir;
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (double & v : dir) v *= inv;
    return dir;
}

std::vector<double> phase_shift_state(const std::vector<double> & state,
                                      uint32_t restart_idx) {
    std::vector<double> out(state.size(), 0.0);
    for (size_t i = 0; i + 1u < state.size(); i += 2u) {
        if ((restart_idx % 2u) == 0u) {
            out[i] = -state[i + 1u];
            out[i + 1u] = state[i];
        } else {
            out[i] = state[i + 1u];
            out[i + 1u] = -state[i];
        }
    }
    if ((state.size() % 2u) != 0u) out.back() = -state.back();
    return out;
}

std::vector<double> hash_direction(uint32_t dim, uint64_t seed,
                                   uint32_t restart_idx) {
    uint64_t st = mix_u64(seed, 0x72657374617274ULL, restart_idx, dim);
    std::vector<double> dir(dim, 0.0);
    double n2 = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const uint64_t bits = splitmix64(st);
        const double u = static_cast<double>(bits >> 11) /
                         static_cast<double>(1ULL << 53);
        dir[i] = u * 2.0 - 1.0;
        n2 += dir[i] * dir[i];
    }
    if (n2 <= kZeroNormEps) {
        dir[0] = 1.0;
        return dir;
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (double & v : dir) v *= inv;
    return dir;
}

// ---------------------------------------------------------------------------
// Canonical config / environment serialization
// ---------------------------------------------------------------------------

std::string canonical_config_json(const Config & c) {
    std::string s;
    s.push_back('{');
    s += "\"adaptive_halt\":" + std::string(c.adaptive_halt ? "true" : "false");
    s += ",\"beam_width\":" + std::to_string(c.beam_width);
    s += ",\"convergence_delta\":" + format_double(c.convergence_delta);
    s += ",\"diversity_weight\":" + format_double(c.diversity_weight);
    s += ",\"divergence_norm\":" + format_double(c.divergence_norm);
    s += ",\"enable_recombination\":" +
         std::string(c.enable_recombination ? "true" : "false");
    s += ",\"enable_restart\":" +
         std::string(c.enable_restart ? "true" : "false");
    s += ",\"fixed_depth\":" + std::to_string(c.fixed_depth);
    s += ",\"halt_residual_tol\":" + format_double(c.halt_residual_tol);
    s += ",\"heun_step\":" + format_double(c.heun_step);
    s += ",\"judge_present\":" +
         std::string(c.judge != nullptr ? "true" : "false");
    s += ",\"max_bytes\":" + std::to_string(c.max_bytes);
    s += ",\"max_evaluations\":" + std::to_string(c.max_evaluations);
    s += ",\"max_loops\":" + std::to_string(c.max_loops);
    s += ",\"max_norm_ratio\":" + format_double(c.max_norm_ratio);
    s += ",\"max_restarts\":" + std::to_string(c.max_restarts);
    s += ",\"method\":" + std::to_string(static_cast<int32_t>(c.method));
    s += ",\"method_name\":";
    append_json_string(s, method_name(c.method));
    s += ",\"perturb_per_parent\":" +
         std::to_string(c.perturb_per_parent);
    s += ",\"perturbation_decay\":" + format_double(c.perturbation_decay);
    s += ",\"perturbation_scale\":" + format_double(c.perturbation_scale);
    s += ",\"producer_id\":";
    append_json_string(s, c.producer_id);
    s += ",\"recombination_top_k\":" +
         std::to_string(c.recombination_top_k);
    s += ",\"require_verifier\":" +
         std::string(c.require_verifier ? "true" : "false");
    s += ",\"residual_weight\":" + format_double(c.residual_weight);
    s += ",\"restart_patience\":" + std::to_string(c.restart_patience);
    s += ",\"seed\":" + std::to_string(c.seed);
    s += ",\"stagnation_patience\":" +
         std::to_string(c.stagnation_patience);
    s += ",\"verifier_id\":";
    append_json_string(s, c.verifier_id);
    s += ",\"verifier_pass_threshold\":" +
         format_double(c.verifier_pass_threshold);
    s += ",\"verifier_weight\":" + format_double(c.verifier_weight);
    s.push_back('}');
    return s;
}

std::string canonical_environment_json(const Environment & e) {
    std::string s;
    s.push_back('{');
    s += "\"custom_score\":" +
         std::string(e.score != nullptr ? "true" : "false");
    s += ",\"custom_transition\":" +
         std::string(e.transition != nullptr ? "true" : "false");
    s += ",\"dim\":" + std::to_string(e.dim);
    s += ",\"initial_state\":";
    append_json_vector(s, e.initial_state);
    s += ",\"success_energy\":" + format_double(e.success_energy);
    s += ",\"success_residual\":" + format_double(e.success_residual);
    s += ",\"synthetic_task\":" +
         std::to_string(static_cast<int32_t>(e.synthetic_task));
    s += ",\"task_id\":";
    append_json_string(s, e.task_id);
    s += ",\"task_kind\":";
    append_json_string(s, synthetic_task_name(e.synthetic_task));
    s += ",\"task_seed\":" + std::to_string(e.task_seed);
    s.push_back('}');
    return s;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

bool config_has_nonfinite(const Config & c) {
    const double vals[] = {
        c.perturbation_scale, c.perturbation_decay, c.diversity_weight,
        c.residual_weight, c.verifier_weight, c.verifier_pass_threshold,
        c.halt_residual_tol, c.convergence_delta, c.divergence_norm,
        c.max_norm_ratio, c.heun_step,
    };
    for (double v : vals) {
        if (!finite_d(v)) return true;
    }
    return false;
}

bool environment_has_nonfinite(const Environment & e) {
    if (!finite_d(e.success_energy) || !finite_d(e.success_residual)) {
        return true;
    }
    if (!finite_vec(e.initial_state)) return true;
    return false;
}

bool env_task_valid(SyntheticTask task) {
    switch (task) {
    case SyntheticTask::Custom:
    case SyntheticTask::MultiBranch:
    case SyntheticTask::Associative:
    case SyntheticTask::Retrieval:
    case SyntheticTask::Optimization:
    case SyntheticTask::Unimodal:
    case SyntheticTask::RandomTrap:
        return true;
    default:
        return false;
    }
}

bool method_valid(Method m) {
    switch (m) {
    case Method::BeamRecombine:
    case Method::BanachSingle:
    case Method::HeunSingle:
    case Method::GreedyBeam:
    case Method::FixedDepth:
        return true;
    default:
        return false;
    }
}

bool set_reason(std::string * reason, const char * text) {
    if (reason != nullptr) *reason = text;
    return false;
}

// ---------------------------------------------------------------------------
// Evaluation engine
// ---------------------------------------------------------------------------

struct Node {
    CandidateRecord rec;
    std::vector<double> next_state;
};

struct Failure {
    bool failed = false;
    Status status = Status::Ok;
    StopReason stop = StopReason::None;
};

struct Engine {
    const Environment & env;
    const Config & cfg;
    Receipt & r;
    bool judge_active = false;
    double anchor_norm = 1.0;
    double norm_limit = 1.0e3;
    uint32_t next_candidate_id = 0u;
    Failure failure;

    Engine(const Environment & e, const Config & c, Receipt & rec)
        : env(e), cfg(c), r(rec) {
        judge_active = (cfg.judge != nullptr);
        anchor_norm = vec_norm(env.initial_state);
        if (!finite_d(anchor_norm)) anchor_norm = 0.0;
        norm_limit = cfg.divergence_norm;
        const double ratio_limit =
                cfg.max_norm_ratio * std::max(1.0, anchor_norm);
        if (ratio_limit < norm_limit) norm_limit = ratio_limit;
        if (!finite_d(norm_limit) || norm_limit <= 0.0) {
            norm_limit = cfg.divergence_norm;
        }
    }

    Failure & fail(Status status, StopReason stop = StopReason::Error) {
        failure.failed = true;
        failure.status = status;
        failure.stop = stop;
        return failure;
    }

    bool check_state_bounds(const std::vector<double> & v) {
        if (v.size() != env.dim) {
            fail(Status::RedCallbackShape);
            return false;
        }
        if (!finite_vec(v)) {
            fail(Status::RedNonFinite);
            return false;
        }
        const double n = vec_norm(v);
        if (!finite_d(n) || n > norm_limit || n > cfg.divergence_norm) {
            fail(Status::RedDiverged);
            return false;
        }
        return true;
    }

    bool charge_eval() {
        if (r.evaluations >= cfg.max_evaluations) {
            fail(Status::NoDataBudgetExhausted, StopReason::BudgetEvaluations);
            return false;
        }
        const uint64_t cost = logical_evaluation_bytes(env.dim);
        if (cfg.max_bytes != 0u) {
            if (r.bytes_used > cfg.max_bytes ||
                cost > cfg.max_bytes - r.bytes_used) {
                fail(Status::NoDataBudgetExhausted, StopReason::BudgetBytes);
                return false;
            }
        }
        ++r.evaluations;
        r.bytes_used += cost;
        return true;
    }

    bool charge_judge() {
        const uint64_t cost = logical_verifier_bytes(env.dim);
        if (cfg.max_bytes != 0u) {
            if (r.bytes_used > cfg.max_bytes ||
                cost > cfg.max_bytes - r.bytes_used) {
                fail(Status::NoDataBudgetExhausted, StopReason::BudgetBytes);
                return false;
            }
        }
        ++r.verifier_calls;
        r.bytes_used += cost;
        return true;
    }

    bool map_callback_status(CallbackStatus st, bool judge) {
        switch (st) {
        case CallbackStatus::Ok:
            return true;
        case CallbackStatus::Missing:
            if (judge) {
                fail(Status::NoDataMissingVerifier);
            } else {
                fail(Status::NoDataCallbackFailed);
            }
            return false;
        case CallbackStatus::NonFinite:
            fail(Status::RedNonFinite);
            return false;
        case CallbackStatus::Diverged:
            fail(Status::RedDiverged);
            return false;
        case CallbackStatus::Tamper:
            fail(Status::RedTamper);
            return false;
        case CallbackStatus::Error:
        default:
            if (judge) {
                fail(Status::NoDataVerifierUnavailable);
            } else {
                fail(Status::NoDataCallbackFailed);
            }
            return false;
        }
    }

    // Calls the transition operator F(x) only; does not score a candidate.
    // Used for the intermediate stages of Heun/RK2.
    bool call_transition_only(const std::vector<double> & x, uint32_t depth,
                              uint32_t candidate_id,
                              std::vector<double> & y) {
        if (!charge_eval()) return false;
        if (env.synthetic_task == SyntheticTask::Custom) {
            if (env.transition == nullptr) {
                fail(Status::NoDataInvalidEnvironment);
                return false;
            }
            TransitionRequest req;
            req.state = x.data();
            req.dim = env.dim;
            req.depth = depth;
            req.candidate_id = candidate_id;
            req.seed = cfg.seed;
            req.task_seed = env.task_seed;
            TransitionOutput out;
            const CallbackStatus st =
                    env.transition(req, out, env.ctx);
            if (!map_callback_status(st, false)) return false;
            y = std::move(out.next_state);
        } else {
            builtin_transition(env, x, y);
        }
        if (y.size() != env.dim) {
            fail(Status::RedCallbackShape);
            return false;
        }
        if (!finite_vec(y)) {
            fail(Status::RedNonFinite);
            return false;
        }
        const double ny = vec_norm(y);
        if (!finite_d(ny) || ny > norm_limit || ny > cfg.divergence_norm) {
            fail(Status::RedDiverged);
            return false;
        }
        return true;
    }

    // Scores a state (energy/error), optionally invokes independent judge, and
    // computes the deterministic rank score. Does not charge a transition
    // evaluation; caller supplies the trajectory residual.
    bool score_and_fill(const std::vector<double> & x, uint32_t depth,
                        uint32_t parent_id, uint32_t candidate_id,
                        const std::string & origin, double residual,
                        bool recombined, bool rolled_back, bool compute_next,
                        const std::vector<double> & next_state,
                        Node & out) {
        if (!check_state_bounds(x)) return false;
        if (!finite_d(residual) || residual < 0.0) {
            fail(Status::RedNonFinite);
            return false;
        }
        if (residual > cfg.divergence_norm) {
            fail(Status::RedDiverged);
            return false;
        }
        double energy = 0.0;
        double error = 0.0;
        if (env.synthetic_task == SyntheticTask::Custom) {
            if (env.score == nullptr) {
                fail(Status::NoDataInvalidEnvironment);
                return false;
            }
            ScoreRequest req;
            req.state = x.data();
            req.dim = env.dim;
            req.depth = depth;
            req.task_seed = env.task_seed;
            ScoreOutput so;
            const CallbackStatus st = env.score(req, so, env.ctx);
            if (!map_callback_status(st, false)) return false;
            energy = so.energy;
            error = so.error;
        } else {
            builtin_score(env, x, energy, error);
        }
        if (!finite_d(energy) || !finite_d(error)) {
            fail(Status::RedNonFinite);
            return false;
        }

        CandidateRecord rec;
        rec.id = candidate_id;
        rec.parent_id = parent_id;
        rec.depth = depth;
        rec.origin = origin;
        rec.residual = residual;
        rec.energy = energy;
        rec.latent_error = error;
        rec.recombined = recombined;
        rec.rolled_back = rolled_back;
        rec.state_sha256 = state_sha256(x);
        rec.state = x;

        if (judge_active) {
            if (!charge_judge()) return false;
            JudgeRequest jr;
            jr.candidate_id = candidate_id;
            jr.parent_id = parent_id;
            jr.depth = depth;
            jr.seed = cfg.seed;
            jr.state = x.data();
            jr.dim = env.dim;
            jr.residual = residual;
            jr.energy = energy;
            jr.error = error;
            jr.state_sha256 = rec.state_sha256;
            JudgeOutput jo;
            const CallbackStatus st = cfg.judge(jr, jo, cfg.judge_ctx);
            if (!map_callback_status(st, true)) return false;
            if (jo.judge_id.empty() || jo.judge_id != cfg.verifier_id ||
                jo.judge_id == cfg.producer_id) {
                fail(Status::RedVerifierNotIndependent);
                return false;
            }
            if (!finite_d(jo.score)) {
                fail(Status::RedNonFinite);
                return false;
            }
            if (jo.score < 0.0 || jo.score > 1.0) {
                fail(Status::RedVerifierInvalidScore);
                return false;
            }
            rec.verifier_used = true;
            rec.verifier_score = jo.score;
            rec.verifier_passed = jo.score >= cfg.verifier_pass_threshold;
            r.used_verifier = true;
        }

        rec.rank_score =
                rec.energy + cfg.residual_weight * rec.residual -
                (rec.verifier_used ? cfg.verifier_weight * rec.verifier_score
                                   : 0.0);
        if (!finite_d(rec.rank_score)) {
            fail(Status::RedNonFinite);
            return false;
        }
        out.rec = std::move(rec);
        if (compute_next) {
            out.next_state = next_state;
        } else {
            out.next_state.clear();
        }
        return true;
    }

    // Full candidate evaluation: charges one transition, computes residual,
    // scores state + optional judge and caches next_state = F(state).
    bool evaluate_candidate(const std::vector<double> & x, uint32_t depth,
                            uint32_t parent_id, const std::string & origin,
                            bool recombined, Node & out) {
        if (!check_state_bounds(x)) return false;
        const uint32_t id = next_candidate_id;
        std::vector<double> y;
        if (!call_transition_only(x, depth, id, y)) return false;
        const double residual = vec_dist(x, y);
        if (!finite_d(residual)) {
            fail(Status::RedNonFinite);
            return false;
        }
        if (residual > cfg.divergence_norm) {
            fail(Status::RedDiverged);
            return false;
        }
        if (!score_and_fill(x, depth, parent_id, id, origin, residual,
                            recombined, false, true, y, out)) {
            return false;
        }
        ++next_candidate_id;
        ++r.candidates_evaluated;
        return true;
    }
};

bool candidate_better(const CandidateRecord & a, const CandidateRecord & b) {
    if (a.rank_score != b.rank_score) return a.rank_score < b.rank_score;
    if (a.energy != b.energy) return a.energy < b.energy;
    if (a.residual != b.residual) return a.residual < b.residual;
    return a.id < b.id;
}

bool candidate_success(const Environment & env, const Config & cfg,
                       const CandidateRecord & c) {
    if (!finite_d(c.energy) || !finite_d(c.residual)) return false;
    if (!(c.energy <= env.success_energy)) return false;
    if (env.success_residual > 0.0 && !(c.residual <= env.success_residual)) {
        return false;
    }
    const bool verifier_required =
            c.verifier_used || (cfg.judge != nullptr) || cfg.require_verifier;
    if (verifier_required) {
        if (!c.verifier_used) return false;
        if (!c.verifier_passed) return false;
    }
    return true;
}

std::vector<Node> select_diverse_beam(std::vector<Node> pool, uint32_t width,
                                       double diversity_weight) {
    std::vector<Node> selected;
    if (pool.empty() || width == 0u) return selected;
    std::sort(pool.begin(), pool.end(), [](const Node & a, const Node & b) {
        return candidate_better(a.rec, b.rec);
    });
    selected.push_back(std::move(pool[0]));
    std::vector<Node> remaining;
    remaining.reserve(pool.size() > 0u ? pool.size() - 1u : 0u);
    for (size_t i = 1u; i < pool.size(); ++i) {
        remaining.push_back(std::move(pool[i]));
    }
    while (selected.size() < width && !remaining.empty()) {
        size_t best_idx = 0u;
        double best_eff = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < remaining.size(); ++i) {
            double max_cos = 0.0;
            for (const Node & s : selected) {
                const double c =
                        vec_cosine(remaining[i].rec.state, s.rec.state);
                if (c > max_cos) max_cos = c;
            }
            const double eff = remaining[i].rec.rank_score +
                               diversity_weight * max_cos;
            if (eff < best_eff - 1.0e-12 ||
                (std::fabs(eff - best_eff) <= 1.0e-12 &&
                 candidate_better(remaining[i].rec, remaining[best_idx].rec))) {
                best_eff = eff;
                best_idx = i;
            }
        }
        selected.push_back(std::move(remaining[best_idx]));
        remaining.erase(remaining.begin() +
                        static_cast<std::ptrdiff_t>(best_idx));
    }
    std::sort(selected.begin(), selected.end(),
              [](const Node & a, const Node & b) {
                  return candidate_better(a.rec, b.rec);
              });
    return selected;
}

double beam_diversity(const std::vector<CandidateRecord> & beam) {
    if (beam.size() < 2u) return 0.0;
    double sum = 0.0;
    uint64_t pairs = 0u;
    for (size_t i = 0; i < beam.size(); ++i) {
        for (size_t j = i + 1u; j < beam.size(); ++j) {
            sum += vec_dist(beam[i].state, beam[j].state);
            ++pairs;
        }
    }
    return pairs == 0u ? 0.0 : sum / static_cast<double>(pairs);
}

struct Proposal {
    std::vector<double> state;
    uint32_t parent_id = kInvalidCandidateId;
    std::string origin;
};

void add_proposal(Engine & eng, std::vector<Proposal> & proposals,
                  const std::vector<double> & state, uint32_t parent_id,
                  const std::string & origin) {
    for (const Proposal & p : proposals) {
        if (vec_duplicate(p.state, state)) {
            ++eng.r.duplicate_proposals;
            return;
        }
    }
    Proposal p;
    p.state = state;
    p.parent_id = parent_id;
    p.origin = origin;
    proposals.push_back(std::move(p));
}

void update_best(const CandidateRecord & cand, bool & has_best,
                 CandidateRecord & best) {
    if (!has_best || candidate_better(cand, best)) {
        best = cand;
        has_best = true;
    }
}

void fill_failure_receipt(const Environment & env, const Config & cfg,
                          Receipt & r, Status status, StopReason stop,
                          bool task_valid) {
    r.status = status;
    r.reason = status_token(status);
    r.stop_reason = stop;
    r.stop_reason_token = stop_reason_token(stop);
    r.method = cfg.method;
    r.method_name = method_name(cfg.method);
    r.seed = cfg.seed;
    r.dim = env.dim;
    r.task_id = env.task_id;
    r.task_kind = task_valid ? synthetic_task_name(env.synthetic_task)
                             : "invalid";
    r.task_seed = env.task_seed;
    r.verifier_pass_threshold = cfg.verifier_pass_threshold;
    r.environment_sha256 = compute_environment_sha256(env);
    r.input_sha256 = compute_input_sha256(env, cfg);
    seal_receipt(r);
}

void fill_ok_receipt(const Environment & env, const Config & cfg, Receipt & r,
                     const Node * initial, bool has_best,
                     const CandidateRecord & best,
                     const std::vector<Node> & final_beam,
                     StopReason stop, bool solved) {
    r.environment_sha256 = compute_environment_sha256(env);
    r.input_sha256 = compute_input_sha256(env, cfg);
    r.status = Status::Ok;
    r.reason = status_token(Status::Ok);
    r.stop_reason = stop;
    r.stop_reason_token = stop_reason_token(stop);
    r.solved = solved;
    r.converged = solved || stop == StopReason::ResidualConverged;
    r.has_final_state = has_best;
    if (initial != nullptr) {
        r.initial_energy = initial->rec.energy;
        r.initial_residual = initial->rec.residual;
    }
    if (has_best) {
        r.final_energy = best.energy;
        r.final_residual = best.residual;
        r.final_latent_error = best.latent_error;
        r.best_rank_score = best.rank_score;
        r.energy_improvement = r.initial_energy - best.energy;
        r.verifier_passed = best.verifier_used && best.verifier_passed;
        r.final_state = best.state;
        r.final_beam.clear();
        bool best_present = false;
        for (const Node & n : final_beam) {
            r.final_beam.push_back(n.rec);
            if (n.rec.id == best.id) best_present = true;
        }
        if (final_beam.empty()) {
            r.final_beam.push_back(best);
        } else if (!best_present) {
            // Keep the winning candidate visible for audit/diversity metrics.
            r.final_beam.push_back(best);
        }
        r.final_diversity = beam_diversity(r.final_beam);
    }
    seal_receipt(r);
}

// ---------------------------------------------------------------------------
// Single-trajectory / greedy / heuristic control engines
// ---------------------------------------------------------------------------

Receipt run_single_trajectory(const Environment & env, const Config & cfg,
                              Method method) {
    Receipt r;
    r.method = method;
    r.method_name = method_name(method);
    r.seed = cfg.seed;
    r.dim = env.dim;
    r.task_id = env.task_id;
    r.task_kind = synthetic_task_name(env.synthetic_task);
    r.task_seed = env.task_seed;
    r.verifier_pass_threshold = cfg.verifier_pass_threshold;

    Engine eng(env, cfg, r);
    Node initial;
    if (!eng.evaluate_candidate(env.initial_state, 0u, kInvalidCandidateId,
                                "initial", false, initial)) {
        fill_failure_receipt(env, cfg, r, eng.failure.status,
                             eng.failure.stop, true);
        return r;
    }
    CandidateRecord best = initial.rec;
    bool has_best = true;
    std::vector<Node> beam;
    beam.push_back(initial);
    r.initial_energy = initial.rec.energy;
    r.initial_residual = initial.rec.residual;

    const bool fixed = (method == Method::FixedDepth);
    const uint32_t loop_limit =
            fixed ? cfg.fixed_depth : cfg.max_loops;

    if (!fixed && candidate_success(env, cfg, initial.rec)) {
        fill_ok_receipt(env, cfg, r, &initial, true, best, beam,
                        StopReason::Solved, true);
        return r;
    }

    uint32_t stagnation = 0u;
    StopReason stop = fixed ? StopReason::FixedDepth : StopReason::MaxLoops;
    bool solved = false;
    Node cur = initial;

    for (uint32_t depth = 1u; depth <= loop_limit; ++depth) {
        Node next;
        if (method == Method::HeunSingle) {
            const std::vector<double> x = cur.rec.state;
            std::vector<double> e1;
            if (depth == 1u && cur.next_state.size() == env.dim) {
                e1 = cur.next_state;
            } else {
                if (!eng.call_transition_only(x, depth,
                                              eng.next_candidate_id, e1)) {
                    fill_failure_receipt(env, cfg, r, eng.failure.status,
                                         eng.failure.stop, true);
                    return r;
                }
            }
            const double s = cfg.heun_step;
            std::vector<double> mid(env.dim, 0.0);
            for (uint32_t i = 0; i < env.dim; ++i) {
                mid[i] = (1.0 - 0.5 * s) * x[i] + 0.5 * s * e1[i];
            }
            if (!eng.check_state_bounds(mid)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
            std::vector<double> e2;
            if (!eng.call_transition_only(mid, depth,
                                          eng.next_candidate_id, e2)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
            std::vector<double> nx(env.dim, 0.0);
            for (uint32_t i = 0; i < env.dim; ++i) {
                nx[i] = x[i] + s * (e2[i] - mid[i]);
            }
            if (!finite_vec(nx)) {
                fill_failure_receipt(env, cfg, r, Status::RedNonFinite,
                                     StopReason::Error, true);
                return r;
            }
            if (!eng.check_state_bounds(nx)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
            const double residual = vec_dist(nx, x);
            const uint32_t id = eng.next_candidate_id;
            if (!eng.score_and_fill(nx, depth, cur.rec.id, id, "heun",
                                    residual, false, false, false, nx,
                                    next)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
            ++eng.next_candidate_id;
            ++r.candidates_evaluated;
        } else {
            // Banach single / FixedDepth: direct F iteration on cached next.
            const std::vector<double> & child_state = cur.next_state;
            if (child_state.size() != env.dim) {
                fill_failure_receipt(env, cfg, r, Status::RedCallbackShape,
                                     StopReason::Error, true);
                return r;
            }
            if (!eng.evaluate_candidate(child_state, depth, cur.rec.id,
                                        "transition", false, next)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
        }

        Node prev = cur;
        cur = next;
        update_best(cur.rec, has_best, best);
        r.loops_completed = depth;
        beam.clear();
        beam.push_back(cur);

        const double improvement =
                prev.rec.rank_score - cur.rec.rank_score;
        if (improvement > cfg.convergence_delta) {
            stagnation = 0u;
        } else {
            ++stagnation;
        }

        if (fixed) {
            if (depth == loop_limit) {
                stop = StopReason::FixedDepth;
                break;
            }
            continue;
        }

        if (candidate_success(env, cfg, cur.rec)) {
            solved = true;
            stop = StopReason::Solved;
            break;
        }
        if (cfg.adaptive_halt) {
            if (cfg.halt_residual_tol > 0.0 &&
                cur.rec.residual <= cfg.halt_residual_tol) {
                stop = StopReason::ResidualConverged;
                break;
            }
            if (stagnation >= cfg.stagnation_patience) {
                stop = StopReason::Stagnant;
                break;
            }
        }
        if (depth == loop_limit) {
            stop = StopReason::MaxLoops;
        }
    }

    if (fixed) {
        solved = candidate_success(env, cfg, best);
        stop = StopReason::FixedDepth;
    }
    if (solved) stop = StopReason::Solved;
    beam.clear();
    Node best_node;
    best_node.rec = best;
    beam.push_back(best_node);
    fill_ok_receipt(env, cfg, r, &initial, has_best, best, beam, stop,
                    solved);
    return r;
}

Receipt run_greedy(const Environment & env, const Config & cfg) {
    Receipt r;
    r.method = Method::GreedyBeam;
    r.method_name = method_name(Method::GreedyBeam);
    r.seed = cfg.seed;
    r.dim = env.dim;
    r.task_id = env.task_id;
    r.task_kind = synthetic_task_name(env.synthetic_task);
    r.task_seed = env.task_seed;
    r.verifier_pass_threshold = cfg.verifier_pass_threshold;

    Engine eng(env, cfg, r);
    Node initial;
    if (!eng.evaluate_candidate(env.initial_state, 0u, kInvalidCandidateId,
                                "initial", false, initial)) {
        fill_failure_receipt(env, cfg, r, eng.failure.status,
                             eng.failure.stop, true);
        return r;
    }
    CandidateRecord best = initial.rec;
    bool has_best = true;
    r.initial_energy = initial.rec.energy;
    r.initial_residual = initial.rec.residual;
    if (candidate_success(env, cfg, initial.rec)) {
        std::vector<Node> beam;
        beam.push_back(initial);
        fill_ok_receipt(env, cfg, r, &initial, true, best, beam,
                        StopReason::Solved, true);
        return r;
    }

    Node cur = initial;
    uint32_t stagnation = 0u;
    StopReason stop = StopReason::MaxLoops;
    bool solved = false;

    for (uint32_t depth = 1u; depth <= cfg.max_loops; ++depth) {
        std::vector<Proposal> proposals;
        add_proposal(eng, proposals, cur.next_state, cur.rec.id, "transition");
        const uint32_t pert_count =
                cfg.beam_width > 1u ? cfg.beam_width - 1u : 0u;
        if (pert_count > 0u && cfg.perturb_per_parent > 0u) {
            const double scale =
                    cfg.perturbation_scale *
                    pow_decay(cfg.perturbation_decay, depth - 1u);
            for (uint32_t j = 0; j < pert_count; ++j) {
                const std::vector<double> dir =
                        perturbation_direction(cfg, env.dim, depth, 0u, j);
                std::vector<double> z(env.dim, 0.0);
                for (uint32_t i = 0; i < env.dim; ++i) {
                    z[i] = cur.next_state[i] + scale * dir[i];
                }
                add_proposal(eng, proposals, z, cur.rec.id, "perturbation");
            }
        }
        std::vector<Node> evaluated;
        evaluated.reserve(proposals.size());
        for (const Proposal & p : proposals) {
            Node cand;
            if (!eng.evaluate_candidate(p.state, depth, p.parent_id,
                                        p.origin, false, cand)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
            evaluated.push_back(std::move(cand));
        }
        if (evaluated.empty()) {
            fill_failure_receipt(env, cfg, r, Status::NoDataCallbackFailed,
                                 StopReason::Error, true);
            return r;
        }
        Node chosen = evaluated[0];
        for (size_t i = 1u; i < evaluated.size(); ++i) {
            if (candidate_better(evaluated[i].rec, chosen.rec)) {
                chosen = std::move(evaluated[i]);
            }
        }
        r.candidates_rejected +=
                static_cast<uint32_t>(evaluated.size() - 1u);
        if (r.candidates_rejected > r.candidates_evaluated) {
            r.candidates_rejected = r.candidates_evaluated;
        }
        const double improvement = cur.rec.rank_score - chosen.rec.rank_score;
        if (improvement > cfg.convergence_delta) {
            stagnation = 0u;
        } else {
            ++stagnation;
        }
        cur = chosen;
        if (candidate_better(cur.rec, best)) best = cur.rec;
        r.loops_completed = depth;
        if (candidate_success(env, cfg, cur.rec)) {
            solved = true;
            stop = StopReason::Solved;
            break;
        }
        if (cfg.adaptive_halt) {
            if (cfg.halt_residual_tol > 0.0 &&
                cur.rec.residual <= cfg.halt_residual_tol) {
                stop = StopReason::ResidualConverged;
                break;
            }
            if (stagnation >= cfg.stagnation_patience) {
                stop = StopReason::Stagnant;
                break;
            }
        }
        if (depth == cfg.max_loops) stop = StopReason::MaxLoops;
    }
    if (solved) stop = StopReason::Solved;
    std::vector<Node> beam;
    Node best_node;
    best_node.rec = best;
    beam.push_back(best_node);
    fill_ok_receipt(env, cfg, r, &initial, has_best, best, beam, stop,
                    solved);
    return r;
}

// ---------------------------------------------------------------------------
// Beam search + deterministic recombination + restart engine
// ---------------------------------------------------------------------------

Receipt run_search(const Environment & env, const Config & cfg) {
    Receipt r;
    r.method = Method::BeamRecombine;
    r.method_name = method_name(Method::BeamRecombine);
    r.seed = cfg.seed;
    r.dim = env.dim;
    r.task_id = env.task_id;
    r.task_kind = synthetic_task_name(env.synthetic_task);
    r.task_seed = env.task_seed;
    r.verifier_pass_threshold = cfg.verifier_pass_threshold;

    Engine eng(env, cfg, r);
    Node initial;
    if (!eng.evaluate_candidate(env.initial_state, 0u, kInvalidCandidateId,
                                "initial", false, initial)) {
        fill_failure_receipt(env, cfg, r, eng.failure.status,
                             eng.failure.stop, true);
        return r;
    }
    r.initial_energy = initial.rec.energy;
    r.initial_residual = initial.rec.residual;
    CandidateRecord best = initial.rec;
    bool has_best = true;

    std::vector<Node> beam;
    beam.push_back(initial);

    if (candidate_success(env, cfg, initial.rec)) {
        fill_ok_receipt(env, cfg, r, &initial, true, best, beam,
                        StopReason::Solved, true);
        return r;
    }

    uint32_t stagnation = 0u;
    uint32_t restarts = 0u;
    double prev_best_rank = initial.rec.rank_score;
    StopReason stop = StopReason::MaxLoops;
    bool solved = false;
    bool found_success = false;

    for (uint32_t depth = 1u; depth <= cfg.max_loops; ++depth) {
        std::vector<Proposal> proposals;
        const double scale =
                cfg.perturbation_scale *
                pow_decay(cfg.perturbation_decay, depth - 1u);

        // Expand each active beam member from its cached next_state.
        for (size_t pidx = 0; pidx < beam.size(); ++pidx) {
            const Node & parent = beam[pidx];
            if (parent.next_state.size() != env.dim) {
                fill_failure_receipt(env, cfg, r, Status::RedCallbackShape,
                                     StopReason::Error, true);
                return r;
            }
            add_proposal(eng, proposals, parent.next_state, parent.rec.id,
                         "transition");
            if (cfg.perturb_per_parent > 0u) {
                for (uint32_t j = 0; j < cfg.perturb_per_parent; ++j) {
                    const std::vector<double> dir =
                            perturbation_direction(cfg, env.dim, depth,
                                                   static_cast<uint32_t>(pidx),
                                                   j);
                    std::vector<double> z(env.dim, 0.0);
                    for (uint32_t i = 0; i < env.dim; ++i) {
                        z[i] = parent.next_state[i] + scale * dir[i];
                    }
                    add_proposal(eng, proposals, z, parent.rec.id,
                                 "perturbation");
                }
            }
        }

        std::vector<Node> expanded;
        expanded.reserve(proposals.size());
        for (const Proposal & p : proposals) {
            Node cand;
            if (!eng.evaluate_candidate(p.state, depth, p.parent_id,
                                        p.origin, false, cand)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
            update_best(cand.rec, has_best, best);
            if (candidate_success(env, cfg, cand.rec)) found_success = true;
            expanded.push_back(std::move(cand));
        }

        const size_t expanded_count = expanded.size();
        std::vector<Node> new_beam = select_diverse_beam(
                std::move(expanded), cfg.beam_width, cfg.diversity_weight);
        if (new_beam.size() < expanded_count) {
            r.candidates_rejected +=
                    static_cast<uint32_t>(expanded_count - new_beam.size());
        }

        // Bounded consensus recombination of the top-k current beam states.
        if (cfg.enable_recombination && new_beam.size() >= 2u) {
            const size_t k = std::min<size_t>(
                    std::max<uint32_t>(1u, cfg.recombination_top_k),
                    new_beam.size());
            std::vector<std::vector<double>> recomb_states;
            // Uniform consensus of the rank-top two states (always generated).
            {
                std::vector<double> z(env.dim, 0.0);
                for (uint32_t i = 0; i < env.dim; ++i) {
                    z[i] = 0.5 * (new_beam[0].rec.state[i] +
                                  new_beam[1].rec.state[i]);
                }
                recomb_states.push_back(std::move(z));
            }
            if (k > 2u) {
                std::vector<double> z(env.dim, 0.0);
                for (uint32_t i = 0; i < env.dim; ++i) {
                    double sum = 0.0;
                    for (size_t q = 0; q < k; ++q) {
                        sum += new_beam[q].rec.state[i];
                    }
                    z[i] = sum / static_cast<double>(k);
                }
                bool dup = false;
                for (const auto & prev : recomb_states) {
                    if (vec_duplicate(prev, z)) dup = true;
                }
                if (dup) {
                    ++r.duplicate_proposals;
                } else {
                    recomb_states.push_back(std::move(z));
                }
            }
            // Coordinate-wise extremal crossover between the rank-top two.
            {
                std::vector<double> zmin(env.dim, 0.0);
                std::vector<double> zmax(env.dim, 0.0);
                for (uint32_t i = 0; i < env.dim; ++i) {
                    const double a = new_beam[0].rec.state[i];
                    const double b = new_beam[1].rec.state[i];
                    zmin[i] = std::min(a, b);
                    zmax[i] = std::max(a, b);
                }
                for (std::vector<double> z : {zmin, zmax}) {
                    bool dup = false;
                    for (const auto & prev : recomb_states) {
                        if (vec_duplicate(prev, z)) dup = true;
                    }
                    if (dup) {
                        ++r.duplicate_proposals;
                    } else {
                        recomb_states.push_back(std::move(z));
                    }
                }
            }
            for (const std::vector<double> & z : recomb_states) {
                if (found_success) break;
                ++r.recombinations_attempted;
                Node cand;
                const uint32_t parent_id = new_beam[0].rec.id;
                if (!eng.evaluate_candidate(z, depth, parent_id,
                                            "recombination", true, cand)) {
                    fill_failure_receipt(env, cfg, r, eng.failure.status,
                                         eng.failure.stop, true);
                    return r;
                }
                const bool improves_best =
                        candidate_better(cand.rec, best) &&
                        (best.rank_score - cand.rec.rank_score >
                                 kImprovementEps ||
                         best.energy - cand.rec.energy > kImprovementEps);
                const bool success =
                        candidate_success(env, cfg, cand.rec);
                if (success) {
                    ++r.recombinations_accepted;
                    cand.rec.rolled_back = false;
                    new_beam.push_back(std::move(cand));
                    update_best(new_beam.back().rec, has_best, best);
                    new_beam = select_diverse_beam(
                            std::move(new_beam), cfg.beam_width,
                            cfg.diversity_weight);
                    found_success = true;
                    solved = true;
                    stop = StopReason::Solved;
                    break;
                } else if (improves_best) {
                    ++r.recombinations_accepted;
                    new_beam.push_back(std::move(cand));
                    update_best(new_beam.back().rec, has_best, best);
                    new_beam = select_diverse_beam(
                            std::move(new_beam), cfg.beam_width,
                            cfg.diversity_weight);
                } else {
                    ++r.recombinations_rolled_back;
                    ++r.candidates_rejected;
                    // Anchored rollback: discard harmful finite consensus and
                    // keep the anchored best/beam unchanged.
                }
            }
        }

        beam = std::move(new_beam);
        r.loops_completed = depth;

        if (found_success) {
            solved = true;
            stop = StopReason::Solved;
            break;
        }

        // Stagnation / phase-shifted restart bookkeeping.
        const double improvement = prev_best_rank - best.rank_score;
        prev_best_rank = best.rank_score;
        if (improvement > cfg.convergence_delta) {
            stagnation = 0u;
        } else {
            ++stagnation;
        }

        if (cfg.adaptive_halt &&
            cfg.halt_residual_tol > 0.0 &&
            has_best && best.residual <= cfg.halt_residual_tol) {
            stop = StopReason::ResidualConverged;
            break;
        }

        if (cfg.adaptive_halt && cfg.enable_restart &&
            stagnation >= cfg.restart_patience &&
            restarts < cfg.max_restarts) {
            const uint32_t ridx = restarts;
            ++restarts;
            ++r.restarts;
            std::vector<double> z = phase_shift_state(env.initial_state, ridx);
            const std::vector<double> dir =
                    hash_direction(env.dim, cfg.seed, ridx);
            const double rscale =
                    cfg.perturbation_scale *
                    pow_decay(cfg.perturbation_decay, depth - 1u) *
                    (1.0 + 0.25 * static_cast<double>(ridx));
            for (uint32_t i = 0; i < env.dim; ++i) {
                z[i] += rscale * dir[i];
            }
            Node rcand;
            if (!eng.evaluate_candidate(z, depth, kInvalidCandidateId,
                                        "restart", false, rcand)) {
                fill_failure_receipt(env, cfg, r, eng.failure.status,
                                     eng.failure.stop, true);
                return r;
            }
            update_best(rcand.rec, has_best, best);
            if (candidate_success(env, cfg, rcand.rec)) {
                beam.push_back(std::move(rcand));
                solved = true;
                found_success = true;
                stop = StopReason::Solved;
                break;
            }
            beam.push_back(std::move(rcand));
            const size_t before = beam.size();
            beam = select_diverse_beam(std::move(beam), cfg.beam_width,
                                       cfg.diversity_weight);
            if (beam.size() < before) {
                r.candidates_rejected +=
                        static_cast<uint32_t>(before - beam.size());
            }
            stagnation = 0u;
            if (depth == cfg.max_loops) {
                stop = StopReason::MaxLoops;
                break;
            }
        }

        if (cfg.adaptive_halt &&
            stagnation >= cfg.stagnation_patience) {
            stop = StopReason::Stagnant;
            break;
        }
        if (depth == cfg.max_loops) {
            stop = StopReason::MaxLoops;
        }
    }

    if (solved) stop = StopReason::Solved;
    fill_ok_receipt(env, cfg, r, &initial, has_best, best, beam, stop,
                    solved);
    return r;
}

// ---------------------------------------------------------------------------
// Validation reasons
// ---------------------------------------------------------------------------

bool config_valid_impl(const Config & c, std::string * reason) {
    if (!method_valid(c.method)) return set_reason(reason, "invalid-method");
    if (c.beam_width == 0u || c.beam_width > kHardMaxBeam)
        return set_reason(reason, "beam-width");
    if (c.max_loops == 0u || c.max_loops > kHardMaxLoops)
        return set_reason(reason, "max-loops");
    if (c.max_evaluations == 0u ||
        c.max_evaluations > kHardMaxEvaluations)
        return set_reason(reason, "max-evaluations");
    if (c.perturb_per_parent > kHardMaxPerturbPerParent)
        return set_reason(reason, "perturb-per-parent");
    if (!finite_d(c.perturbation_scale) || c.perturbation_scale < 0.0 ||
        c.perturbation_scale > 100.0)
        return set_reason(reason, "perturbation-scale");
    if (!finite_d(c.perturbation_decay) || c.perturbation_decay <= 0.0 ||
        c.perturbation_decay > 1.0)
        return set_reason(reason, "perturbation-decay");
    if (c.max_restarts > kHardMaxRestarts)
        return set_reason(reason, "max-restarts");
    if (c.restart_patience == 0u || c.restart_patience > kHardMaxLoops)
        return set_reason(reason, "restart-patience");
    if (c.stagnation_patience == 0u ||
        c.stagnation_patience > kHardMaxLoops)
        return set_reason(reason, "stagnation-patience");
    if (c.recombination_top_k == 0u ||
        c.recombination_top_k > kHardMaxRecombinationTopK)
        return set_reason(reason, "recombination-top-k");
    if (!finite_d(c.diversity_weight) || c.diversity_weight < 0.0 ||
        c.diversity_weight > 8.0)
        return set_reason(reason, "diversity-weight");
    if (!finite_d(c.residual_weight) || c.residual_weight < 0.0 ||
        c.residual_weight > 8.0)
        return set_reason(reason, "residual-weight");
    if (!finite_d(c.verifier_weight) || c.verifier_weight < 0.0 ||
        c.verifier_weight > 8.0)
        return set_reason(reason, "verifier-weight");
    if (!finite_d(c.verifier_pass_threshold) ||
        c.verifier_pass_threshold < 0.0 ||
        c.verifier_pass_threshold > 1.0)
        return set_reason(reason, "verifier-pass-threshold");
    if (!finite_d(c.halt_residual_tol) || c.halt_residual_tol < 0.0)
        return set_reason(reason, "halt-residual-tol");
    if (!finite_d(c.convergence_delta) || c.convergence_delta < 0.0)
        return set_reason(reason, "convergence-delta");
    if (!finite_d(c.divergence_norm) || c.divergence_norm <= 0.0)
        return set_reason(reason, "divergence-norm");
    if (!finite_d(c.max_norm_ratio) || c.max_norm_ratio <= 0.0 ||
        c.max_norm_ratio > 1000.0)
        return set_reason(reason, "max-norm-ratio");
    if (!finite_d(c.heun_step) || c.heun_step <= 0.0 || c.heun_step > 1.0)
        return set_reason(reason, "heun-step");
    if (c.fixed_depth == 0u || c.fixed_depth > kHardMaxLoops)
        return set_reason(reason, "fixed-depth");
    if (c.producer_id.empty() || c.producer_id.size() > kMaxPlaneIdBytes)
        return set_reason(reason, "producer-id");
    if (c.verifier_id.empty() || c.verifier_id.size() > kMaxPlaneIdBytes)
        return set_reason(reason, "verifier-id");
    if (c.producer_id == c.verifier_id)
        return set_reason(reason, "verifier-not-independent");
    return true;
}

bool environment_valid_impl(const Environment & e, std::string * reason) {
    if (e.task_id.empty() || e.task_id.size() > kMaxTaskIdBytes)
        return set_reason(reason, "task-id");
    if (e.dim == 0u || e.dim > kHardMaxDim)
        return set_reason(reason, "dim");
    if (e.initial_state.size() != e.dim)
        return set_reason(reason, "initial-state-size");
    if (!finite_vec(e.initial_state))
        return set_reason(reason, "non-finite-initial-state");
    if (!finite_d(e.success_energy) || !finite_d(e.success_residual))
        return set_reason(reason, "non-finite-success-gate");
    if (e.success_residual < 0.0)
        return set_reason(reason, "success-residual");
    if (!env_task_valid(e.synthetic_task))
        return set_reason(reason, "synthetic-task");
    if (e.synthetic_task == SyntheticTask::Custom) {
        if (e.transition == nullptr || e.score == nullptr)
            return set_reason(reason, "missing-custom-callback");
    } else {
        if (e.transition != nullptr || e.score != nullptr)
            return set_reason(reason, "mixed-synthetic-custom");
        if (e.synthetic_task != SyntheticTask::Retrieval && e.dim < 2u)
            return set_reason(reason, "dim-too-small");
        if (e.synthetic_task == SyntheticTask::Retrieval && e.dim < 4u)
            return set_reason(reason, "dim-too-small");
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public string/helper API
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "SYNTHETIC clean-room prototype; classical CPU only; no quantum "
           "algorithm, no quantum speedup, no consciousness claim; not live "
           "LLM accuracy and not a production call path.";
}

std::string sha256_hex(std::string_view data) {
    Sha256 sha;
    sha.update(data);
    return sha.final_hex();
}

bool is_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64u) return false;
    for (char c : hex) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

uint64_t logical_evaluation_bytes(uint32_t dim) noexcept {
    // Fixed metadata + input/output latent state + candidate record snapshot.
    return 192u + 3u * static_cast<uint64_t>(dim) * sizeof(double);
}

uint64_t logical_verifier_bytes(uint32_t dim) noexcept {
    return 96u + static_cast<uint64_t>(dim) * sizeof(double);
}

const char * callback_status_name(CallbackStatus status) noexcept {
    switch (status) {
    case CallbackStatus::Ok: return "ok";
    case CallbackStatus::Missing: return "missing";
    case CallbackStatus::NonFinite: return "non-finite";
    case CallbackStatus::Diverged: return "diverged";
    case CallbackStatus::Tamper: return "tamper";
    case CallbackStatus::Error: return "error";
    default: return "invalid";
    }
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::NoDataInvalidConfig: return "nodata-invalid-config";
    case Status::NoDataInvalidEnvironment: return "nodata-invalid-environment";
    case Status::NoDataMissingVerifier: return "nodata-missing-verifier";
    case Status::NoDataVerifierUnavailable:
        return "nodata-verifier-unavailable";
    case Status::NoDataBudgetExhausted: return "nodata-budget-exhausted";
    case Status::NoDataCallbackFailed: return "nodata-callback-failed";
    case Status::RedNonFinite: return "red-non-finite";
    case Status::RedDiverged: return "red-diverged";
    case Status::RedVerifierNotIndependent:
        return "red-verifier-not-independent";
    case Status::RedVerifierInvalidScore: return "red-verifier-invalid-score";
    case Status::RedTamper: return "red-tampered";
    case Status::RedCallbackShape: return "red-callback-shape";
    default: return "invalid";
    }
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
    case Status::NoDataInvalidEnvironment:
        return "NODATA:invalid-environment";
    case Status::NoDataMissingVerifier: return "NODATA:missing-verifier";
    case Status::NoDataVerifierUnavailable:
        return "NODATA:verifier-unavailable";
    case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
    case Status::NoDataCallbackFailed: return "NODATA:callback-failed";
    case Status::RedNonFinite: return "RED:non-finite";
    case Status::RedDiverged: return "RED:diverged";
    case Status::RedVerifierNotIndependent:
        return "RED:verifier-not-independent";
    case Status::RedVerifierInvalidScore: return "RED:verifier-invalid-score";
    case Status::RedTamper: return "RED:tampered";
    case Status::RedCallbackShape: return "RED:callback-shape";
    default: return "RED:invalid-status";
    }
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) >= 10;
}

const char * stop_reason_name(StopReason reason) noexcept {
    switch (reason) {
    case StopReason::None: return "none";
    case StopReason::Solved: return "solved";
    case StopReason::ResidualConverged: return "residual-converged";
    case StopReason::Stagnant: return "stagnant";
    case StopReason::MaxLoops: return "max-loops";
    case StopReason::BudgetEvaluations: return "budget-evaluations";
    case StopReason::BudgetBytes: return "budget-bytes";
    case StopReason::FixedDepth: return "fixed-depth";
    case StopReason::Error: return "error";
    default: return "invalid";
    }
}

const char * stop_reason_token(StopReason reason) noexcept {
    return stop_reason_name(reason);
}

const char * method_name(Method method) noexcept {
    switch (method) {
    case Method::BeamRecombine: return "beam_recombine";
    case Method::BanachSingle: return "banach_single";
    case Method::HeunSingle: return "heun_single";
    case Method::GreedyBeam: return "greedy_beam";
    case Method::FixedDepth: return "fixed_depth";
    default: return "invalid";
    }
}

const char * synthetic_task_name(SyntheticTask task) noexcept {
    switch (task) {
    case SyntheticTask::Custom: return "custom";
    case SyntheticTask::MultiBranch: return "multi_branch";
    case SyntheticTask::Associative: return "associative";
    case SyntheticTask::Retrieval: return "retrieval";
    case SyntheticTask::Optimization: return "optimization";
    case SyntheticTask::Unimodal: return "unimodal";
    case SyntheticTask::RandomTrap: return "random_trap";
    default: return "invalid";
    }
}

Environment make_synthetic_environment(SyntheticTask task, uint64_t seed,
                                       uint32_t dim) {
    Environment env;
    env.synthetic_task = task;
    env.task_seed = seed;
    env.dim = dim;
    env.task_id = std::string("synthetic:") + synthetic_task_name(task) +
                  ":seed=" + std::to_string(seed) +
                  ":dim=" + std::to_string(dim);
    env.initial_state.assign(dim, 0.0);
    switch (task) {
    case SyntheticTask::Custom:
        break;
    case SyntheticTask::MultiBranch:
        if (dim >= 2u) {
            env.initial_state[0] = 0.05;
            env.initial_state[1] = 0.02;
        }
        env.success_energy = -0.45;
        env.success_residual = 0.05;
        break;
    case SyntheticTask::Associative:
        if (dim >= 2u) {
            env.initial_state[0] = 0.04;
            env.initial_state[1] = 0.01;
        }
        env.success_energy = 0.02;
        env.success_residual = 0.5;
        break;
    case SyntheticTask::Retrieval:
        if (dim >= 4u) {
            env.initial_state[0] = 0.05;
            env.initial_state[1] = 0.0;
            env.initial_state[2] = 0.0;
            env.initial_state[3] = 0.0;
        }
        env.success_energy = 0.01;
        env.success_residual = 0.05;
        break;
    case SyntheticTask::Optimization:
        if (dim >= 2u) {
            env.initial_state[0] = 0.95;
            env.initial_state[1] = 0.95;
        }
        env.success_energy = -0.35;
        env.success_residual = 0.05;
        break;
    case SyntheticTask::Unimodal: {
        const std::vector<double> target = unimodal_target(dim, seed);
        for (uint32_t i = 0; i < dim; ++i) {
            env.initial_state[i] = -1.2 * target[i];
        }
        env.success_energy = 1.0e-3;
        env.success_residual = 0.02;
        break;
    }
    case SyntheticTask::RandomTrap: {
        const std::vector<Well> wells = random_trap_wells(dim, seed);
        if (!wells.empty() && wells[0].center.size() == dim) {
            env.initial_state = wells[0].center;
            if (dim > 0u) env.initial_state[0] += 0.1;
        }
        env.success_energy = -0.8; // unreachable: minima are >= -0.35
        env.success_residual = 0.05;
        break;
    }
    default:
        break;
    }
    return env;
}

bool validate_config(const Config & config, std::string * reason) noexcept {
    if (reason != nullptr) reason->clear();
    if (config_has_nonfinite(config)) {
        if (reason != nullptr) *reason = "non-finite-config";
        return false;
    }
    return config_valid_impl(config, reason);
}

bool validate_environment(const Environment & env,
                          std::string * reason) noexcept {
    if (reason != nullptr) reason->clear();
    if (environment_has_nonfinite(env)) {
        if (reason != nullptr) *reason = "non-finite-environment";
        return false;
    }
    return environment_valid_impl(env, reason);
}

// ---------------------------------------------------------------------------
// Hashing / receipts / verification
// ---------------------------------------------------------------------------

std::string compute_environment_sha256(const Environment & env) {
    const std::string material =
            std::string(kEnvironmentDomain) + "\n" +
            canonical_environment_json(env);
    return sha256_hex(material);
}

std::string compute_input_sha256(const Environment & env,
                                 const Config & config) {
    const std::string material =
            std::string(kInputDomain) + "\n" +
            compute_environment_sha256(env) + "\n" +
            canonical_config_json(config);
    return sha256_hex(material);
}

std::string canonical_receipt_json(const Receipt & r) {
    std::string s;
    s.reserve(2048u);
    s.push_back('{');
    bool first = true;
    auto key = [&](const char * k) {
        if (!first) s.push_back(',');
        first = false;
        s.push_back('"');
        s += k;
        s += "\":";
    };
    key("schema_version"); s += std::to_string(r.schema_version);
    key("synthetic"); s += r.synthetic ? "true" : "false";
    key("execution_class"); append_json_string(s, r.execution_class);
    key("task_id"); append_json_string(s, r.task_id);
    key("task_kind"); append_json_string(s, r.task_kind);
    key("task_seed"); s += std::to_string(r.task_seed);
    key("method"); s += std::to_string(static_cast<int32_t>(r.method));
    key("method_name"); append_json_string(s, r.method_name);
    key("seed"); s += std::to_string(r.seed);
    key("dim"); s += std::to_string(r.dim);
    key("status"); s += std::to_string(static_cast<int32_t>(r.status));
    key("reason"); append_json_string(s, r.reason);
    key("stop_reason");
    s += std::to_string(static_cast<int32_t>(r.stop_reason));
    key("stop_reason_token"); append_json_string(s, r.stop_reason_token);
    key("solved"); s += r.solved ? "true" : "false";
    key("has_final_state"); s += r.has_final_state ? "true" : "false";
    key("converged"); s += r.converged ? "true" : "false";
    key("used_verifier"); s += r.used_verifier ? "true" : "false";
    key("verifier_passed"); s += r.verifier_passed ? "true" : "false";
    key("evaluations"); s += std::to_string(r.evaluations);
    key("verifier_calls"); s += std::to_string(r.verifier_calls);
    key("bytes_used"); s += std::to_string(r.bytes_used);
    key("loops_completed"); s += std::to_string(r.loops_completed);
    key("candidates_evaluated");
    s += std::to_string(r.candidates_evaluated);
    key("candidates_rejected"); s += std::to_string(r.candidates_rejected);
    key("duplicate_proposals"); s += std::to_string(r.duplicate_proposals);
    key("recombinations_attempted");
    s += std::to_string(r.recombinations_attempted);
    key("recombinations_accepted");
    s += std::to_string(r.recombinations_accepted);
    key("recombinations_rolled_back");
    s += std::to_string(r.recombinations_rolled_back);
    key("restarts"); s += std::to_string(r.restarts);
    key("initial_energy"); s += format_double(r.initial_energy);
    key("initial_residual"); s += format_double(r.initial_residual);
    key("final_energy"); s += format_double(r.final_energy);
    key("final_residual"); s += format_double(r.final_residual);
    key("final_latent_error"); s += format_double(r.final_latent_error);
    key("best_rank_score"); s += format_double(r.best_rank_score);
    key("energy_improvement"); s += format_double(r.energy_improvement);
    key("final_diversity"); s += format_double(r.final_diversity);
    key("verifier_pass_threshold");
    s += format_double(r.verifier_pass_threshold);
    key("final_state"); append_json_vector(s, r.final_state);
    key("final_beam");
    s.push_back('[');
    for (size_t i = 0; i < r.final_beam.size(); ++i) {
        if (i != 0u) s.push_back(',');
        append_candidate_json(s, r.final_beam[i]);
    }
    s.push_back(']');
    key("environment_sha256"); append_json_string(s, r.environment_sha256);
    key("input_sha256"); append_json_string(s, r.input_sha256);
    key("result_sha256"); append_json_string(s, r.result_sha256);
    key("signature_scheme"); append_json_string(s, r.signature_scheme);
    s.push_back('}');
    return s;
}

std::string compute_result_sha256(const Receipt & r) {
    std::string s;
    s.reserve(1024u);
    s.push_back('{');
    bool first = true;
    auto key = [&](const char * k) {
        if (!first) s.push_back(',');
        first = false;
        s.push_back('"');
        s += k;
        s += "\":";
    };
    key("status"); s += std::to_string(static_cast<int32_t>(r.status));
    key("reason"); append_json_string(s, r.reason);
    key("stop_reason_token"); append_json_string(s, r.stop_reason_token);
    key("solved"); s += r.solved ? "true" : "false";
    key("has_final_state"); s += r.has_final_state ? "true" : "false";
    key("converged"); s += r.converged ? "true" : "false";
    key("used_verifier"); s += r.used_verifier ? "true" : "false";
    key("verifier_passed"); s += r.verifier_passed ? "true" : "false";
    key("evaluations"); s += std::to_string(r.evaluations);
    key("verifier_calls"); s += std::to_string(r.verifier_calls);
    key("bytes_used"); s += std::to_string(r.bytes_used);
    key("loops_completed"); s += std::to_string(r.loops_completed);
    key("final_energy"); s += format_double(r.final_energy);
    key("final_residual"); s += format_double(r.final_residual);
    key("final_latent_error"); s += format_double(r.final_latent_error);
    key("best_rank_score"); s += format_double(r.best_rank_score);
    key("final_diversity"); s += format_double(r.final_diversity);
    key("final_state"); append_json_vector(s, r.final_state);
    key("final_beam");
    s.push_back('[');
    for (size_t i = 0; i < r.final_beam.size(); ++i) {
        if (i != 0u) s.push_back(',');
        const CandidateRecord & c = r.final_beam[i];
        s.push_back('{');
        s += "\"id\":" + std::to_string(c.id);
        s += ",\"state_sha256\":";
        append_json_string(s, c.state_sha256);
        s += ",\"energy\":" + format_double(c.energy);
        s += ",\"residual\":" + format_double(c.residual);
        s.push_back('}');
    }
    s.push_back(']');
    s.push_back('}');
    const std::string material =
            std::string(kResultDomain) + "\n" + s;
    return sha256_hex(material);
}

std::string compute_receipt_sha256(const Receipt & receipt) {
    const std::string material =
            std::string(kReceiptDomain) + "\n" +
            canonical_receipt_json(receipt);
    return sha256_hex(material);
}

std::string compute_receipt_signature(const Receipt & receipt) {
    const std::string material =
            std::string(kSignatureDomain) + "\n" +
            receipt.receipt_sha256 + "\n" +
            receipt.input_sha256 + "\n" +
            receipt.result_sha256;
    return sha256_hex(material);
}

void seal_receipt(Receipt & receipt) {
    receipt.signature_scheme = kSignatureScheme;
    receipt.result_sha256 = compute_result_sha256(receipt);
    receipt.receipt_sha256 = compute_receipt_sha256(receipt);
    receipt.signature = compute_receipt_signature(receipt);
}

bool receipt_finite_impl(const Receipt & r) {
    const double vals[] = {
        r.initial_energy, r.initial_residual, r.final_energy,
        r.final_residual, r.final_latent_error, r.best_rank_score,
        r.energy_improvement, r.final_diversity, r.verifier_pass_threshold,
    };
    for (double v : vals) {
        if (!finite_d(v)) return false;
    }
    if (!finite_vec(r.final_state)) return false;
    for (const CandidateRecord & c : r.final_beam) {
        if (!finite_d(c.residual) || !finite_d(c.energy) ||
            !finite_d(c.latent_error) || !finite_d(c.rank_score) ||
            !finite_d(c.verifier_score) || !finite_vec(c.state)) {
            return false;
        }
    }
    return true;
}

bool verify_receipt(const Receipt & receipt, std::string * error) {
    auto reject = [&](const char * detail) {
        if (error != nullptr) {
            *error = std::string("RED:tampered:") + detail;
        }
        return false;
    };
    if (error != nullptr) error->clear();
    if (receipt.schema_version != kSchemaVersion) return reject("schema");
    if (!receipt.synthetic) return reject("synthetic-label");
    if (receipt.execution_class != "classical-cpu-deterministic") {
        return reject("execution-class");
    }
    if (receipt.reason != status_token(receipt.status)) {
        return reject("status-reason");
    }
    if (receipt.stop_reason_token != stop_reason_token(receipt.stop_reason)) {
        return reject("stop-reason");
    }
    if (receipt.method_name != method_name(receipt.method)) {
        return reject("method-name");
    }
    if (!is_sha256_hex(receipt.receipt_sha256) ||
        !is_sha256_hex(receipt.signature) ||
        !is_sha256_hex(receipt.input_sha256) ||
        !is_sha256_hex(receipt.result_sha256) ||
        !is_sha256_hex(receipt.environment_sha256)) {
        return reject("digest-shape");
    }
    if (receipt.signature_scheme != kSignatureScheme) {
        return reject("signature-scheme");
    }
    if (!receipt_finite_impl(receipt)) return reject("non-finite-field");
    if (receipt.solved && !receipt.has_final_state) {
        return reject("solved-without-state");
    }
    if (!receipt.has_final_state && !receipt.final_state.empty()) {
        return reject("state-without-flag");
    }
    if (receipt.has_final_state &&
        receipt.final_state.size() != receipt.dim) {
        return reject("state-dimension");
    }
    if (compute_result_sha256(receipt) != receipt.result_sha256) {
        return reject("result-digest");
    }
    if (compute_receipt_sha256(receipt) != receipt.receipt_sha256) {
        return reject("receipt-digest");
    }
    if (compute_receipt_signature(receipt) != receipt.signature) {
        return reject("signature");
    }
    return true;
}

bool verify_receipt(const Receipt & receipt, const Environment & env,
                    const Config & config, std::string * error) {
    if (!verify_receipt(receipt, error)) return false;
    auto reject = [&](const char * detail) {
        if (error != nullptr) {
            *error = std::string("RED:tampered:") + detail;
        }
        return false;
    };
    if (compute_environment_sha256(env) != receipt.environment_sha256) {
        return reject("environment-binding");
    }
    if (compute_input_sha256(env, config) != receipt.input_sha256) {
        return reject("input-binding");
    }
    if (receipt.task_id != env.task_id ||
        receipt.task_kind != synthetic_task_name(env.synthetic_task) ||
        receipt.task_seed != env.task_seed ||
        receipt.dim != env.dim ||
        receipt.method != config.method ||
        receipt.seed != config.seed ||
        receipt.verifier_pass_threshold != config.verifier_pass_threshold) {
        return reject("metadata-binding");
    }
    return true;
}

// ---------------------------------------------------------------------------
// Public run dispatch
// ---------------------------------------------------------------------------

Receipt run(const Environment & env, const Config & config) {
    Receipt base;
    base.method = config.method;
    base.method_name = method_name(config.method);
    base.seed = config.seed;
    base.dim = env.dim;
    base.task_id = env.task_id;
    base.task_kind = env_task_valid(env.synthetic_task)
                             ? synthetic_task_name(env.synthetic_task)
                             : "invalid";
    base.task_seed = env.task_seed;
    base.verifier_pass_threshold = config.verifier_pass_threshold;
    base.environment_sha256 = compute_environment_sha256(env);
    base.input_sha256 = compute_input_sha256(env, config);

    // Distribution/type validation checks. Non-finite values are typed RED;
    // structural/bound violations are typed NODATA.
    if (config_has_nonfinite(config)) {
        fill_failure_receipt(env, config, base, Status::RedNonFinite,
                             StopReason::Error, env_task_valid(env.synthetic_task));
        return base;
    }
    if (environment_has_nonfinite(env)) {
        fill_failure_receipt(env, config, base, Status::RedNonFinite,
                             StopReason::Error, env_task_valid(env.synthetic_task));
        return base;
    }
    std::string reason;
    if (!environment_valid_impl(env, &reason)) {
        fill_failure_receipt(env, config, base,
                             Status::NoDataInvalidEnvironment,
                             StopReason::Error, env_task_valid(env.synthetic_task));
        return base;
    }
    if (!config_valid_impl(config, &reason)) {
        fill_failure_receipt(env, config, base, Status::NoDataInvalidConfig,
                             StopReason::Error, env_task_valid(env.synthetic_task));
        return base;
    }
    if (config.require_verifier && config.judge == nullptr) {
        fill_failure_receipt(env, config, base, Status::NoDataMissingVerifier,
                             StopReason::Error, true);
        return base;
    }

    switch (config.method) {
    case Method::BeamRecombine:
        return run_search(env, config);
    case Method::BanachSingle:
        return run_single_trajectory(env, config, Method::BanachSingle);
    case Method::HeunSingle:
        return run_single_trajectory(env, config, Method::HeunSingle);
    case Method::GreedyBeam:
        return run_greedy(env, config);
    case Method::FixedDepth:
        return run_single_trajectory(env, config, Method::FixedDepth);
    default:
        fill_failure_receipt(env, config, base, Status::NoDataInvalidConfig,
                             StopReason::Error, true);
        return base;
    }
}

Receipt run_beam_recombine(const Environment & env, const Config & config) {
    Config c = config;
    c.method = Method::BeamRecombine;
    return run(env, c);
}

Receipt run_banach_single(const Environment & env, const Config & config) {
    Config c = config;
    c.method = Method::BanachSingle;
    return run(env, c);
}

Receipt run_heun_single(const Environment & env, const Config & config) {
    Config c = config;
    c.method = Method::HeunSingle;
    return run(env, c);
}

Receipt run_greedy_beam(const Environment & env, const Config & config) {
    Config c = config;
    c.method = Method::GreedyBeam;
    return run(env, c);
}

Receipt run_fixed_depth(const Environment & env, const Config & config) {
    Config c = config;
    c.method = Method::FixedDepth;
    return run(env, c);
}

} // namespace latent_loop_search
} // namespace cyber_llama
