// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module mps_kv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Classical tensor-train / low-rank MPS KV-block compression.
// Deterministic seeded deflationary power iteration on the smaller Gram matrix
// followed by an exact reconstruction-based Frobenius error check.
// Purely classical CPU algorithm; no quantum claim.

#include "cyber_llama/mps_kv.hpp"

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/mps_kv_seam.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>

namespace cyber_llama {
namespace mps {

namespace {

constexpr uint8_t  kMagic[4]        = { 'M', 'P', 'S', 'K' };
constexpr uint16_t kWireVersion     = 1;
constexpr uint8_t  kCodecLowRank    = 0;
constexpr uint8_t  kCodecRaw        = 1;
constexpr size_t   kHeaderBytes     = 32;
constexpr uint32_t kMaxRankLimit    = 1024;
constexpr uint32_t kMaxPowerIters   = 1024;
constexpr uint64_t kMaxElements     = 64ULL * 1024ULL * 1024ULL; // 64M floats = 256 MiB
constexpr double   kNormEps         = 1e-30;
constexpr uint64_t kFnvOffsetBasis  = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime        = 1099511628211ULL;

// --- little-endian helpers ---------------------------------------------------

void push_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void push_u32(std::vector<uint8_t> & b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void push_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32-bit");
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(b, bits);
}

bool read_u16(const uint8_t * p, uint16_t & v) {
    v = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return true;
}

uint32_t load_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t load_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

float load_f32(const uint8_t * p) {
    const uint32_t bits = load_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint64_t fnv1a64(const uint8_t * data, size_t len) {
    uint64_t h = kFnvOffsetBasis;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// --- deterministic RNG (splitmix64) -----------------------------------------

uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double next_unit_signed(uint64_t & state) {
    const uint64_t r = splitmix64(state);
    // 53 random bits mapped to [-1, 1).
    const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

// --- small dense helpers -----------------------------------------------------

double dot(const double * a, const double * b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

void orthogonalize(double * x, const std::vector<std::vector<double>> & basis, size_t n) {
    // Two passes (modified Gram-Schmidt) for numerical stability.
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto & v : basis) {
            const double p = dot(v.data(), x, n);
            for (size_t i = 0; i < n; ++i) {
                x[i] -= p * v[i];
            }
        }
    }
}

void reset_stats(MpsKvStats * stats) {
    if (stats) {
        *stats = MpsKvStats{};
    }
}

void fill_failure_stats(MpsKvStats * stats, uint32_t tokens, uint32_t dim) {
    if (stats) {
        *stats = MpsKvStats{};
        stats->tokens = tokens;
        stats->dim    = dim;
        stats->bound_ok = false;
    }
}

double raw_ratio(size_t raw_bytes, size_t wire_bytes) {
    if (wire_bytes == 0) {
        return 1.0;
    }
    return static_cast<double>(raw_bytes) / static_cast<double>(wire_bytes);
}

} // namespace

bool mps_kv_config_valid(const MpsKvConfig & cfg) {
    if (cfg.max_rank == 0 || cfg.max_rank > kMaxRankLimit) {
        return false;
    }
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0) {
        return false;
    }
    if (cfg.power_iters == 0 || cfg.power_iters > kMaxPowerIters) {
        return false;
    }
    return true;
}

const char * mps_kv_execution_class() {
    return "CLASSICAL-ANALOG:tt-svd-kv";
}

// -----------------------------------------------------------------------------
// Rank-adaptive policy (Plan 47 L6)
// -----------------------------------------------------------------------------

const char * mps_rank_policy_reason(MpsRankPolicyStatus status) {
    switch (status) {
        case MpsRankPolicyStatus::Ok:                 return "OK";
        case MpsRankPolicyStatus::InvalidArgument:    return "NODATA:rank-policy-invalid";
        case MpsRankPolicyStatus::NoSpectrum:         return "NODATA:rank-policy-no-spectrum";
        case MpsRankPolicyStatus::Degenerate:         return "NODATA:rank-policy-degenerate";
        case MpsRankPolicyStatus::InsufficientTokens: return "NODATA:rank-policy-insufficient-tokens";
        case MpsRankPolicyStatus::RankUnachievable:   return "NODATA:rank-policy-unachievable";
    }
    return "NODATA:rank-policy-unknown";
}

bool mps_rank_policy_config_valid(const MpsRankPolicyConfig & cfg) {
    if (cfg.min_rank == 0u || cfg.max_rank == 0u || cfg.max_rank > kMaxRankLimit) {
        return false;
    }
    if (cfg.min_rank > cfg.max_rank) {
        return false;
    }
    if (!std::isfinite(cfg.max_rel_error) ||
        cfg.max_rel_error <= 0.0 || cfg.max_rel_error > 1.0) {
        return false;
    }
    if (!std::isfinite(cfg.max_rank_ratio) ||
        cfg.max_rank_ratio <= 0.0 || cfg.max_rank_ratio > 1.0) {
        return false;
    }
    if ((cfg.tokens == 0u) != (cfg.dim == 0u)) {
        return false;
    }
    if (!std::isfinite(cfg.effective_dim) || cfg.effective_dim < 0.0) {
        return false;
    }
    return true;
}

namespace {

// Bounded rank cap: min(max_rank, floor(max_rank_ratio * min(tokens,dim)))
// when a block shape is supplied, otherwise max_rank.
uint32_t rank_policy_cap(const MpsRankPolicyConfig & cfg, uint32_t shape_rank) {
    uint32_t cap = cfg.max_rank;
    if (cfg.tokens > 0u && cfg.dim > 0u) {
        const uint32_t md = std::min(cfg.tokens, cfg.dim);
        const double ratio_cap = cfg.max_rank_ratio * static_cast<double>(md);
        cap = std::min(cap, static_cast<uint32_t>(std::floor(ratio_cap)));
    } else if (shape_rank > 0u) {
        cap = std::min(cap, shape_rank);
    }
    return cap;
}

MpsRankDecision policy_failure(
        MpsRankPolicyStatus status,
        const MpsRankPolicyConfig & cfg,
        uint32_t cap) {
    MpsRankDecision d;
    d.status = status;
    d.rank_cap = cap;
    d.max_rel_error = cfg.max_rel_error;
    d.predicted_rel_error = 1.0;
    return d;
}

} // namespace

MpsRankDecision mps_choose_rank_from_spectrum(
        const double * singular_values, uint32_t count,
        const MpsRankPolicyConfig & cfg) {
    if (!mps_rank_policy_config_valid(cfg)) {
        return policy_failure(MpsRankPolicyStatus::InvalidArgument, cfg, 0u);
    }
    if (singular_values == nullptr || count == 0u) {
        return policy_failure(MpsRankPolicyStatus::NoSpectrum, cfg, 0u);
    }

    std::vector<double> sorted(count);
    double total = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double v = singular_values[i];
        if (!std::isfinite(v) || v < 0.0) {
            return policy_failure(MpsRankPolicyStatus::Degenerate, cfg, 0u);
        }
        sorted[i] = v;
        total += v * v;
    }
    if (!(total > 0.0)) {
        return policy_failure(MpsRankPolicyStatus::Degenerate, cfg, 0u);
    }
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());

    const uint32_t cap = rank_policy_cap(cfg, count);
    MpsRankDecision d;
    d.adaptive = true;
    d.rank_cap = cap;
    d.spectrum_size = count;
    d.max_rel_error = cfg.max_rel_error;

    if (cap < cfg.min_rank) {
        d.status = MpsRankPolicyStatus::RankUnachievable;
        return d;
    }

    const double bound = cfg.max_rel_error * cfg.max_rel_error;
    double retained = 0.0;
    for (uint32_t r = 1; r <= cap; ++r) {
        const double v = sorted[r - 1u];
        retained += v * v;
        if (r < cfg.min_rank) {
            continue;
        }
        const double discarded = std::max(0.0, 1.0 - retained / total);
        if (discarded <= bound + 1e-12) {
            d.status = MpsRankPolicyStatus::Ok;
            d.error_certified = true;
            d.rank = r;
            d.predicted_rel_error = std::sqrt(discarded);
            d.retained_energy_ratio = retained / total;
            return d;
        }
    }

    d.status = MpsRankPolicyStatus::RankUnachievable;
    d.predicted_rel_error = std::sqrt(std::max(0.0, 1.0 - retained / total));
    d.retained_energy_ratio = retained / total;
    return d;
}

MpsRankDecision mps_choose_rank_from_effective_dim(
        double effective_dim, const MpsRankPolicyConfig & cfg) {
    if (!mps_rank_policy_config_valid(cfg)) {
        return policy_failure(MpsRankPolicyStatus::InvalidArgument, cfg, 0u);
    }
    if (!std::isfinite(effective_dim) || effective_dim <= 0.0) {
        return policy_failure(MpsRankPolicyStatus::NoSpectrum, cfg, 0u);
    }
    const uint32_t cap = rank_policy_cap(cfg, 0u);
    MpsRankDecision d;
    d.adaptive = true;
    d.rank_cap = cap;
    d.max_rel_error = cfg.max_rel_error;
    d.predicted_rel_error = 1.0;
    if (cap < cfg.min_rank) {
        d.status = MpsRankPolicyStatus::RankUnachievable;
        return d;
    }
    uint32_t rank = static_cast<uint32_t>(std::ceil(effective_dim - 1e-12));
    rank = std::max(rank, cfg.min_rank);
    rank = std::min(rank, cap);
    d.status = MpsRankPolicyStatus::Ok;
    d.rank = rank;
    return d;
}

MpsRankDecision mps_choose_rank_from_tokens(
        uint32_t tokens, uint32_t dim, const MpsRankPolicyConfig & cfg) {
    if (!mps_rank_policy_config_valid(cfg)) {
        return policy_failure(MpsRankPolicyStatus::InvalidArgument, cfg, 0u);
    }
    if (tokens == 0u || dim == 0u) {
        return policy_failure(MpsRankPolicyStatus::InsufficientTokens, cfg, 0u);
    }
    const uint32_t md = std::min(tokens, dim);
    if (md < cfg.min_rank) {
        return policy_failure(MpsRankPolicyStatus::InsufficientTokens, cfg, md);
    }
    MpsRankPolicyConfig shaped = cfg;
    shaped.tokens = tokens;
    shaped.dim = dim;
    const uint32_t cap = rank_policy_cap(shaped, md);
    MpsRankDecision d;
    d.adaptive = true;
    d.rank_cap = cap;
    d.max_rel_error = cfg.max_rel_error;
    d.spectrum_size = md;
    if (cap < cfg.min_rank) {
        d.status = MpsRankPolicyStatus::InsufficientTokens;
        return d;
    }
    uint32_t rank = static_cast<uint32_t>(
            std::ceil(cfg.max_rank_ratio * static_cast<double>(md)));
    rank = std::max(rank, cfg.min_rank);
    rank = std::min(rank, cap);
    d.status = MpsRankPolicyStatus::Ok;
    d.rank = rank;
    d.predicted_rel_error = 1.0;
    return d;
}

int32_t mps_kv_compress(
        const float         * block,
        uint32_t              tokens,
        uint32_t              dim,
        const MpsKvConfig   & cfg,
        std::vector<uint8_t> & out,
        MpsKvStats          * stats) {
    reset_stats(stats);
    out.clear();

    if (block == nullptr || tokens == 0 || dim == 0 || !mps_kv_config_valid(cfg)) {
        fill_failure_stats(stats, tokens, dim);
        return -1;
    }

    const uint64_t elems64 = static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dim);
    if (elems64 == 0 || elems64 > kMaxElements) {
        fill_failure_stats(stats, tokens, dim);
        return -4;
    }
    const size_t m = tokens;
    const size_t n = dim;
    const size_t elems = static_cast<size_t>(elems64);

    // Reject non-finite input and compute ||A||_F^2 in double.
    double norm2 = 0.0;
    for (size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(block[i])) {
            fill_failure_stats(stats, tokens, dim);
            return -2;
        }
        const double v = static_cast<double>(block[i]);
        norm2 += v * v;
    }
    const double norm = std::sqrt(norm2);

    // Build the smaller Gram matrix C = A^T A (if n <= m) or A A^T (if m < n).
    const bool use_right = (n <= m); // eigenvectors live in R^n; else in R^m
    const size_t d = use_right ? n : m;
    std::vector<double> gram(d * d, 0.0);
    if (use_right) {
        // C = A^T A (n x n)
        for (size_t r = 0; r < m; ++r) {
            const float * row = block + r * n;
            for (size_t i = 0; i < n; ++i) {
                const double ai = static_cast<double>(row[i]);
                if (ai == 0.0) {
                    continue;
                }
                double * crow = gram.data() + i * n;
                for (size_t j = 0; j < n; ++j) {
                    crow[j] += ai * static_cast<double>(row[j]);
                }
            }
        }
    } else {
        // C = A A^T (m x m)
        for (size_t i = 0; i < m; ++i) {
            const float * ri = block + i * n;
            for (size_t j = i; j < m; ++j) {
                const float * rj = block + j * n;
                double s = 0.0;
                for (size_t k = 0; k < n; ++k) {
                    s += static_cast<double>(ri[k]) * static_cast<double>(rj[k]);
                }
                gram[i * m + j] = s;
                gram[j * m + i] = s;
            }
        }
    }

    const uint32_t rank_cap = std::min<uint32_t>(
        cfg.max_rank,
        static_cast<uint32_t>(std::min<size_t>(m, n)));

    // Factor components (float quantized), so error accounting matches decode.
    std::vector<std::vector<float>> u_comp; // each length m
    std::vector<std::vector<float>> v_comp; // each length n
    std::vector<std::vector<double>> basis; // orthonormal eigenvectors in R^d

    std::vector<double> recon(elems, 0.0); // double accumulator, cast to float per entry
    std::vector<double> x(d), y(d);

    uint64_t rng = cfg.seed;

    uint32_t chosen_rank = 0;
    double chosen_rel_err = 1.0;
    bool bound_met = false;

    for (uint32_t rank = 1; rank <= rank_cap; ++rank) {
        // Seeded deterministic init, orthogonalized against prior basis.
        for (size_t i = 0; i < d; ++i) {
            x[i] = next_unit_signed(rng);
        }
        orthogonalize(x.data(), basis, d);
        double xnorm = std::sqrt(dot(x.data(), x.data(), d));
        if (xnorm < 1e-12) {
            // Ran out of non-trivial spectral directions (rank-deficient C).
            break;
        }
        for (size_t i = 0; i < d; ++i) {
            x[i] /= xnorm;
        }

        // Deflationary power iteration: y = (I - V V^T) C (I - V V^T) x.
        for (uint32_t it = 0; it < cfg.power_iters; ++it) {
            for (size_t i = 0; i < d; ++i) {
                const double * crow = gram.data() + i * d;
                double s = 0.0;
                for (size_t j = 0; j < d; ++j) {
                    s += crow[j] * x[j];
                }
                y[i] = s;
            }
            orthogonalize(y.data(), basis, d);
            const double yn = std::sqrt(dot(y.data(), y.data(), d));
            if (yn < 1e-14) {
                break;
            }
            for (size_t i = 0; i < d; ++i) {
                x[i] = y[i] / yn;
            }
        }

        // Re-orthogonalize and verify the direction has not collapsed.
        orthogonalize(x.data(), basis, d);
        xnorm = std::sqrt(dot(x.data(), x.data(), d));
        if (xnorm < 1e-10) {
            break;
        }
        for (size_t i = 0; i < d; ++i) {
            x[i] /= xnorm;
        }

        // Form factor pair (u: m, v: n) in double, then quantize to float.
        std::vector<float> uf(m), vf(n);
        if (use_right) {
            // x is right singular vector v (length n); u = A v, v stored as x.
            std::vector<double> ud(m, 0.0);
            for (size_t row = 0; row < m; ++row) {
                const float * arow = block + row * n;
                double s = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    s += static_cast<double>(arow[j]) * x[j];
                }
                ud[row] = s;
                uf[row] = static_cast<float>(s);
            }
            for (size_t j = 0; j < n; ++j) {
                vf[j] = static_cast<float>(x[j]);
            }
        } else {
            // x is left singular vector u (length m); v = A^T u.
            std::vector<double> vd(n, 0.0);
            for (size_t row = 0; row < m; ++row) {
                const double uu = x[row];
                uf[row] = static_cast<float>(uu);
                const float * arow = block + row * n;
                for (size_t j = 0; j < n; ++j) {
                    vd[j] += uu * static_cast<double>(arow[j]);
                }
            }
            for (size_t j = 0; j < n; ++j) {
                vf[j] = static_cast<float>(vd[j]);
            }
        }

        basis.push_back(x);
        u_comp.push_back(uf);
        v_comp.push_back(vf);

        // Accumulate quantized outer product into double reconstruction.
        for (size_t row = 0; row < m; ++row) {
            const double uv = static_cast<double>(uf[row]);
            double * rrow = recon.data() + row * n;
            for (size_t j = 0; j < n; ++j) {
                rrow[j] += uv * static_cast<double>(vf[j]);
            }
        }

        // Exact reconstruction residual on the float output decode will produce.
        double resid2 = 0.0;
        for (size_t row = 0; row < m; ++row) {
            const float * arow = block + row * n;
            const double * rrow = recon.data() + row * n;
            for (size_t j = 0; j < n; ++j) {
                const float rf = static_cast<float>(rrow[j]);
                const double diff = static_cast<double>(arow[j]) - static_cast<double>(rf);
                resid2 += diff * diff;
            }
        }
        const double rel_err = std::sqrt(resid2) / std::max(norm, kNormEps);
        chosen_rank = rank;
        chosen_rel_err = rel_err;
        if (rel_err <= cfg.max_rel_error) {
            bound_met = true;
            break;
        }
    }

    // If we never got a direction (e.g., zero matrix handled via first dir
    // anyway), treat as error-bound failure.
    if (!bound_met) {
        if (stats) {
            *stats = MpsKvStats{};
            stats->tokens = tokens;
            stats->dim    = dim;
            stats->rank_used = chosen_rank;
            stats->rel_frobenius_error = chosen_rel_err;
            stats->bound_ok = false;
        }
        if (!cfg.lossless_fallback) {
            return -3;
        }

        // Raw lossless fallback: bit-exact copy of the input floats.
        const size_t raw_bytes = elems * sizeof(float);
        if (raw_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            fill_failure_stats(stats, tokens, dim);
            return -4;
        }
        std::vector<uint8_t> wire;
        wire.reserve(kHeaderBytes + raw_bytes);
        wire.insert(wire.end(), kMagic, kMagic + 4);
        push_u16(wire, kWireVersion);
        wire.push_back(kCodecRaw);
        wire.push_back(0); // reserved
        push_u32(wire, tokens);
        push_u32(wire, dim);
        push_u32(wire, 0); // rank
        push_u32(wire, static_cast<uint32_t>(raw_bytes));
        const size_t checksum_pos = wire.size();
        push_u64(wire, 0); // placeholder
        const size_t payload_start = wire.size();
        for (size_t i = 0; i < elems; ++i) {
            push_f32(wire, block[i]);
        }
        const uint64_t checksum = fnv1a64(wire.data() + payload_start, raw_bytes);
        // Patch checksum little-endian.
        for (int i = 0; i < 8; ++i) {
            wire[checksum_pos + static_cast<size_t>(i)] =
                static_cast<uint8_t>((checksum >> (8 * i)) & 0xFFu);
        }
        out.swap(wire);
        if (stats) {
            *stats = MpsKvStats{};
            stats->rank_used = 0;
            stats->rel_frobenius_error = 0.0;
            stats->compression_ratio = raw_ratio(raw_bytes, out.size());
            stats->tokens = tokens;
            stats->dim = dim;
            stats->bound_ok = true;
            stats->lossless = true;
        }
        return 0;
    }

    // Low-rank wire encoding of the first chosen_rank factor pairs.
    const uint32_t rank = chosen_rank;
    const uint64_t payload_floats =
        static_cast<uint64_t>(rank) * (static_cast<uint64_t>(m) + static_cast<uint64_t>(n));
    const uint64_t payload_bytes64 = payload_floats * sizeof(float);
    if (payload_bytes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        fill_failure_stats(stats, tokens, dim);
        return -4;
    }
    const uint32_t payload_bytes = static_cast<uint32_t>(payload_bytes64);

    std::vector<uint8_t> wire;
    wire.reserve(kHeaderBytes + payload_bytes);
    wire.insert(wire.end(), kMagic, kMagic + 4);
    push_u16(wire, kWireVersion);
    wire.push_back(kCodecLowRank);
    wire.push_back(0);
    push_u32(wire, tokens);
    push_u32(wire, dim);
    push_u32(wire, rank);
    push_u32(wire, payload_bytes);
    const size_t checksum_pos = wire.size();
    push_u64(wire, 0);
    const size_t payload_start = wire.size();

    // U (tokens x rank, row-major)
    for (size_t row = 0; row < m; ++row) {
        for (uint32_t k = 0; k < rank; ++k) {
            push_f32(wire, u_comp[k][row]);
        }
    }
    // V (rank x dim, row-major)
    for (uint32_t k = 0; k < rank; ++k) {
        for (size_t j = 0; j < n; ++j) {
            push_f32(wire, v_comp[k][j]);
        }
    }
    const uint64_t checksum = fnv1a64(wire.data() + payload_start, payload_bytes);
    for (int i = 0; i < 8; ++i) {
        wire[checksum_pos + static_cast<size_t>(i)] =
            static_cast<uint8_t>((checksum >> (8 * i)) & 0xFFu);
    }
    out.swap(wire);

    if (stats) {
        *stats = MpsKvStats{};
        stats->rank_used = rank;
        stats->rel_frobenius_error = chosen_rel_err;
        stats->compression_ratio = raw_ratio(elems * sizeof(float), out.size());
        stats->tokens = tokens;
        stats->dim = dim;
        stats->bound_ok = true;
        stats->lossless = false;
    }
    return 0;
}

int32_t mps_kv_decompress(
        const uint8_t      * wire,
        size_t               wire_len,
        std::vector<float> & out,
        uint32_t           * out_tokens,
        uint32_t           * out_dim,
        MpsKvStats         * stats) {
    out.clear();
    reset_stats(stats);

    if (wire == nullptr || wire_len < kHeaderBytes) {
        return (wire == nullptr && wire_len == 0) ? -1 : -5;
    }
    if (std::memcmp(wire, kMagic, 4) != 0) {
        return -5;
    }
    uint16_t version = 0;
    read_u16(wire + 4, version);
    const uint8_t codec     = wire[6];
    const uint8_t reserved  = wire[7];
    const uint32_t tokens   = load_u32(wire + 8);
    const uint32_t dim      = load_u32(wire + 12);
    const uint32_t rank     = load_u32(wire + 16);
    const uint32_t payload_bytes = load_u32(wire + 20);
    const uint64_t checksum = load_u64(wire + 24);

    if (version != kWireVersion || reserved != 0) {
        return -5;
    }
    if (tokens == 0 || dim == 0) {
        return -5;
    }
    if (codec != kCodecLowRank && codec != kCodecRaw) {
        return -5;
    }
    const uint64_t elems64 = static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dim);
    if (elems64 == 0 || elems64 > kMaxElements) {
        return -5;
    }
    if (static_cast<uint64_t>(wire_len) != static_cast<uint64_t>(kHeaderBytes) + payload_bytes) {
        return -5;
    }
    const uint8_t * payload = wire + kHeaderBytes;
    if (fnv1a64(payload, payload_bytes) != checksum) {
        return -5;
    }

    const size_t m = tokens;
    const size_t n = dim;
    const size_t elems = static_cast<size_t>(elems64);

    if (codec == kCodecRaw) {
        if (rank != 0 || static_cast<uint64_t>(payload_bytes) != elems64 * sizeof(float)) {
            return -5;
        }
        std::vector<float> tmp(elems);
        for (size_t i = 0; i < elems; ++i) {
            const float f = load_f32(payload + i * 4);
            if (!std::isfinite(f)) {
                return -5;
            }
            tmp[i] = f;
        }
        out.swap(tmp);
        if (out_tokens) *out_tokens = tokens;
        if (out_dim) *out_dim = dim;
        if (stats) {
            *stats = MpsKvStats{};
            stats->rank_used = 0;
            stats->rel_frobenius_error = 0.0;
            stats->compression_ratio = raw_ratio(elems * sizeof(float), wire_len);
            stats->tokens = tokens;
            stats->dim = dim;
            stats->bound_ok = true;
            stats->lossless = true;
        }
        return 0;
    }

    // Low-rank codec.
    if (rank == 0 || rank > std::min(tokens, dim)) {
        return -5;
    }
    const uint64_t expected_floats =
        static_cast<uint64_t>(rank) * (static_cast<uint64_t>(m) + static_cast<uint64_t>(n));
    if (static_cast<uint64_t>(payload_bytes) != expected_floats * sizeof(float)) {
        return -5;
    }

    std::vector<float> u(static_cast<size_t>(m) * rank);
    std::vector<float> v(static_cast<size_t>(rank) * n);
    size_t off = 0;
    for (size_t i = 0; i < u.size(); ++i, ++off) {
        const float f = load_f32(payload + off * 4);
        if (!std::isfinite(f)) {
            return -5;
        }
        u[i] = f;
    }
    for (size_t i = 0; i < v.size(); ++i, ++off) {
        const float f = load_f32(payload + off * 4);
        if (!std::isfinite(f)) {
            return -5;
        }
        v[i] = f;
    }

    std::vector<float> tmp(elems, 0.0f);
    for (size_t row = 0; row < m; ++row) {
        const float * urow = u.data() + row * rank;
        float * orow = tmp.data() + row * n;
        for (size_t j = 0; j < n; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                s += static_cast<double>(urow[k]) * static_cast<double>(v[static_cast<size_t>(k) * n + j]);
            }
            const float rf = static_cast<float>(s);
            if (!std::isfinite(rf)) {
                return -5;
            }
            orow[j] = rf;
        }
    }
    out.swap(tmp);

    if (out_tokens) *out_tokens = tokens;
    if (out_dim) *out_dim = dim;
    if (stats) {
        *stats = MpsKvStats{};
        stats->rank_used = rank;
        stats->rel_frobenius_error = 0.0; // not measurable without original
        stats->compression_ratio = raw_ratio(elems * sizeof(float), wire_len);
        stats->tokens = tokens;
        stats->dim = dim;
        stats->bound_ok = true;
        stats->lossless = false;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// ABI v8 MPS-KV production seam
// -----------------------------------------------------------------------------
//
// The envelope below is byte-compatible with the "CMPS" v1 envelope of the KV
// codec policy seam (long_horizon_kv.cpp), so a wire produced here is accepted
// by restore_kv_block_policy() and vice versa. The CKV2 lane is the shipped
// adaptive lossless block codec. Both are classical CPU algorithms.

namespace {

constexpr uint8_t  kSeamEnvMagic[4]       = { 'C', 'M', 'P', 'S' };
constexpr uint32_t kSeamEnvVersion        = 1u;
constexpr uint32_t kSeamEnvFlagLossless   = 1u << 0;
constexpr size_t   kSeamEnvHeaderBytes    = 120u;
constexpr size_t   kSeamEnvRawShaOffset   = 56u;
constexpr size_t   kSeamEnvWireShaOffset  = 88u;
constexpr size_t   kSeamEnvWireShaCovered = 88u;
constexpr uint64_t kSeamMaxBytes          = 1024ull * 1024ull * 1024ull;

void seam_store_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint32_t seam_load_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

void seam_store_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint64_t seam_load_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void seam_store_f32(uint8_t * p, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32-bit");
    std::memcpy(&bits, &f, sizeof(bits));
    seam_store_u32(p, bits);
}

float seam_load_f32(const uint8_t * p) {
    const uint32_t bits = seam_load_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void seam_store_f64_bits(uint8_t * p, double v) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v), "double must be 64-bit");
    std::memcpy(&bits, &v, sizeof(bits));
    seam_store_u64(p, bits);
}

double seam_load_f64_bits(const uint8_t * p) {
    const uint64_t bits = seam_load_u64(p);
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

double seam_ratio(size_t raw_bytes, size_t wire_bytes) {
    if (wire_bytes == 0) {
        return 0.0;
    }
    return static_cast<double>(raw_bytes) / static_cast<double>(wire_bytes);
}

void seam_reset_stats(MpsKvSeamStats * stats) {
    if (stats) {
        *stats = MpsKvSeamStats{};
    }
}

MpsKvSeamStatus seam_compose_envelope(
        const uint8_t            * raw,
        size_t                     raw_len,
        uint32_t                   tokens,
        uint32_t                   dim,
        const MpsKvSeamConfig    & cfg,
        const MpsKvStats         & mps_stats,
        const std::vector<uint8_t>& mps_wire,
        std::vector<uint8_t>     & out_wire) {
    out_wire.clear();
    if (!raw || raw_len == 0 || mps_wire.empty() || tokens == 0 || dim == 0 ||
        !mps_kv_config_valid(MpsKvConfig{ cfg.max_rank, cfg.max_rel_error,
                                          cfg.power_iters, cfg.seed,
                                          cfg.lossless_fallback })) {
        return MpsKvSeamStatus::UnsupportedConfig;
    }
    const uint64_t raw64     = static_cast<uint64_t>(raw_len);
    const uint64_t payload64 = static_cast<uint64_t>(mps_wire.size());
    if (raw64 > kSeamMaxBytes || payload64 > kSeamMaxBytes ||
        raw64 != static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dim) * 4ull) {
        return MpsKvSeamStatus::UnsupportedConfig;
    }

    uint8_t raw_sha[32];
    cyber_llama::kv::sha256_bytes(raw, raw_len, raw_sha);

    std::vector<uint8_t> header(kSeamEnvHeaderBytes, 0u);
    std::memcpy(header.data(), kSeamEnvMagic, 4u);
    seam_store_u32(header.data() + 4u, kSeamEnvVersion);
    seam_store_u32(header.data() + 8u,
                   mps_stats.lossless ? kSeamEnvFlagLossless : 0u);
    seam_store_u32(header.data() + 12u, tokens);
    seam_store_u32(header.data() + 16u, dim);
    seam_store_u32(header.data() + 20u, mps_stats.rank_used);
    seam_store_u64(header.data() + 24u, raw64);
    seam_store_u64(header.data() + 32u, payload64);
    seam_store_f64_bits(header.data() + 40u, cfg.max_rel_error);
    seam_store_f64_bits(header.data() + 48u, mps_stats.rel_frobenius_error);
    std::memcpy(header.data() + kSeamEnvRawShaOffset, raw_sha, 32u);

    // Wire digest covers header[0..88) || payload (raw SHA included at [56..88)).
    std::vector<uint8_t> hash_input;
    hash_input.reserve(kSeamEnvWireShaCovered + mps_wire.size());
    hash_input.insert(hash_input.end(), header.begin(),
                      header.begin() + static_cast<std::ptrdiff_t>(kSeamEnvWireShaCovered));
    hash_input.insert(hash_input.end(), mps_wire.begin(), mps_wire.end());
    uint8_t wire_sha[32];
    cyber_llama::kv::sha256_bytes(hash_input.data(), hash_input.size(), wire_sha);
    std::memcpy(header.data() + kSeamEnvWireShaOffset, wire_sha, 32u);

    out_wire.reserve(kSeamEnvHeaderBytes + mps_wire.size());
    out_wire.insert(out_wire.end(), header.begin(), header.end());
    out_wire.insert(out_wire.end(), mps_wire.begin(), mps_wire.end());
    return MpsKvSeamStatus::Ok;
}

MpsKvSeamStatus seam_parse_envelope(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<uint8_t> & out_raw,
        MpsKvSeamStats       * stats) {
    if (wire_len < kSeamEnvHeaderBytes) {
        return MpsKvSeamStatus::MalformedWire;
    }
    const uint32_t version     = seam_load_u32(wire + 4u);
    const uint32_t flags       = seam_load_u32(wire + 8u);
    const uint32_t tokens      = seam_load_u32(wire + 12u);
    const uint32_t dim         = seam_load_u32(wire + 16u);
    const uint32_t rank        = seam_load_u32(wire + 20u);
    const uint64_t raw_len     = seam_load_u64(wire + 24u);
    const uint64_t payload_len = seam_load_u64(wire + 32u);
    const double   max_rel_error = seam_load_f64_bits(wire + 40u);
    const double   rel_error     = seam_load_f64_bits(wire + 48u);
    const bool     lossless      = (flags & kSeamEnvFlagLossless) != 0u;

    if (version != kSeamEnvVersion ||
        (flags & ~kSeamEnvFlagLossless) != 0u ||
        tokens == 0u || dim == 0u ||
        raw_len != static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dim) * 4ull ||
        raw_len > kSeamMaxBytes ||
        payload_len == 0u || payload_len > kSeamMaxBytes ||
        payload_len != static_cast<uint64_t>(wire_len - kSeamEnvHeaderBytes) ||
        !std::isfinite(max_rel_error) || max_rel_error < 0.0 || max_rel_error > 1.0 ||
        !std::isfinite(rel_error) || rel_error < 0.0 ||
        (lossless && rank != 0u) ||
        (!lossless && (rank == 0u || rank > std::min(tokens, dim))) ||
        (!lossless && rel_error > max_rel_error)) {
        return MpsKvSeamStatus::MalformedWire;
    }

    const uint8_t * payload = wire + kSeamEnvHeaderBytes;
    {
        std::vector<uint8_t> hash_input;
        hash_input.reserve(kSeamEnvWireShaCovered + static_cast<size_t>(payload_len));
        hash_input.insert(hash_input.end(), wire, wire + kSeamEnvWireShaCovered);
        hash_input.insert(hash_input.end(), payload,
                          payload + static_cast<std::ptrdiff_t>(payload_len));
        uint8_t calc[32];
        cyber_llama::kv::sha256_bytes(hash_input.data(), hash_input.size(), calc);
        if (std::memcmp(calc, wire + kSeamEnvWireShaOffset, 32u) != 0) {
            return MpsKvSeamStatus::TamperDetected;
        }
    }

    std::vector<float> block;
    uint32_t ot = 0u;
    uint32_t od = 0u;
    MpsKvStats mps_stats;
    const int32_t mrc = mps_kv_decompress(
            payload, static_cast<size_t>(payload_len), block, &ot, &od, &mps_stats);
    if (mrc != 0 || ot != tokens || od != dim ||
        block.size() != static_cast<size_t>(raw_len / 4ull)) {
        return MpsKvSeamStatus::MalformedWire;
    }
    if (mps_stats.lossless != lossless ||
        (!lossless && mps_stats.rank_used != rank)) {
        return MpsKvSeamStatus::MalformedWire;
    }

    std::vector<uint8_t> decoded(static_cast<size_t>(raw_len));
    for (size_t i = 0; i < block.size(); ++i) {
        if (!std::isfinite(block[i])) {
            return MpsKvSeamStatus::MalformedWire;
        }
        seam_store_f32(decoded.data() + i * 4u, block[i]);
    }
    if (lossless) {
        uint8_t calc_raw[32];
        cyber_llama::kv::sha256_bytes(decoded.data(), decoded.size(), calc_raw);
        if (std::memcmp(calc_raw, wire + kSeamEnvRawShaOffset, 32u) != 0) {
            return MpsKvSeamStatus::TamperDetected;
        }
    }
    out_raw.swap(decoded);
    if (stats) {
        stats->codec = lossless ? MpsKvSeamCodec::MpsRaw
                                : MpsKvSeamCodec::MpsLowRank;
        stats->tokens = tokens;
        stats->dim = dim;
        stats->rank_used = rank;
        stats->lossless = lossless;
        stats->rel_frobenius_error = rel_error;
        stats->max_rel_error = max_rel_error;
    }
    return MpsKvSeamStatus::Ok;
}

MpsKvConfig seam_mps_config(const MpsKvSeamConfig & cfg) {
    MpsKvConfig mcfg;
    mcfg.max_rank = cfg.max_rank;
    mcfg.max_rel_error = cfg.max_rel_error;
    mcfg.power_iters = cfg.power_iters;
    mcfg.seed = cfg.seed;
    mcfg.lossless_fallback = cfg.lossless_fallback;
    return mcfg;
}

} // namespace

const char * mps_kv_seam_status_reason(MpsKvSeamStatus status) {
    switch (status) {
        case MpsKvSeamStatus::Ok:               return "OK";
        case MpsKvSeamStatus::InvalidArgument:  return "NODATA:invalid-argument";
        case MpsKvSeamStatus::BufferTooSmall:   return "NODATA:buffer-too-small";
        case MpsKvSeamStatus::Unavailable:      return "NODATA:unavailable";
        case MpsKvSeamStatus::CaptureFailed:    return "NODATA:capture-failed";
        case MpsKvSeamStatus::ErrorBoundNotMet: return "NODATA:mps-error-bound-not-met";
        case MpsKvSeamStatus::RatioNotImproved: return "NODATA:mps-ratio-not-improved";
        case MpsKvSeamStatus::MalformedWire:    return "NODATA:malformed-wire";
        case MpsKvSeamStatus::TamperDetected:   return "NODATA:tamper-detected";
        case MpsKvSeamStatus::UnsupportedConfig:
            return "NODATA:unsupported-config";
        case MpsKvSeamStatus::NonFiniteInput:   return "NODATA:non-finite-input";
        case MpsKvSeamStatus::RestoreFailed:    return "NODATA:restore-failed";
        case MpsKvSeamStatus::Internal:         return "NODATA:internal";
    }
    return "NODATA:unknown";
}

int32_t mps_kv_seam_compress_raw(
        const uint8_t         * raw,
        size_t                  raw_len,
        const MpsKvSeamConfig & cfg_in,
        std::vector<uint8_t>  & out,
        MpsKvSeamStats        * stats) {
    seam_reset_stats(stats);
    out.clear();
    if (!raw || raw_len == 0) {
        if (stats) {
            stats->status = MpsKvSeamStatus::InvalidArgument;
        }
        return static_cast<int32_t>(MpsKvSeamStatus::InvalidArgument);
    }

    MpsKvSeamConfig cfg = cfg_in;
    cfg.max_rank    = (cfg.max_rank == 0u) ? 8u : cfg.max_rank;
    cfg.power_iters = (cfg.power_iters == 0u) ? 24u : cfg.power_iters;
    if (!std::isfinite(cfg.max_rel_error) ||
        cfg.max_rel_error <= 0.0 || cfg.max_rel_error > 1.0) {
        cfg.max_rel_error = 0.05;
    }
    if (!std::isfinite(cfg.min_compression_ratio) ||
        cfg.min_compression_ratio <= 0.0) {
        cfg.min_compression_ratio = 1.05;
    }
    cfg.min_tokens = (cfg.min_tokens == 0u) ? 1u : cfg.min_tokens;
    cfg.min_dim    = (cfg.min_dim == 0u) ? 1u : cfg.min_dim;

    MpsKvSeamStatus fail = MpsKvSeamStatus::Ok;

    const bool float_aligned = (raw_len % sizeof(float)) == 0u;
    const size_t elems = float_aligned ? raw_len / sizeof(float) : 0u;
    bool shape_ok = cfg.dim > 0u && elems > 0u &&
                    (elems % static_cast<size_t>(cfg.dim)) == 0u;
    uint32_t tokens = 0u;
    if (shape_ok) {
        const size_t tok64 = elems / static_cast<size_t>(cfg.dim);
        shape_ok = tok64 > 0u &&
                   tok64 <= static_cast<size_t>(std::numeric_limits<uint32_t>::max());
        if (shape_ok) {
            tokens = static_cast<uint32_t>(tok64);
            shape_ok = tokens >= cfg.min_tokens && cfg.dim >= cfg.min_dim;
        }
    }

    if (!shape_ok) {
        // Shape is never guessed: MPS is unavailable without a declared,
        // exact row width, but CKV2 can still carry the bytes losslessly.
        fail = MpsKvSeamStatus::UnsupportedConfig;
    } else {
        std::vector<float> block(elems);
        bool finite = true;
        for (size_t i = 0; i < elems; ++i) {
            block[i] = seam_load_f32(raw + i * 4u);
            if (!std::isfinite(block[i])) {
                finite = false;
                break;
            }
        }
        if (!finite) {
            fail = MpsKvSeamStatus::NonFiniteInput;
        } else {
            const MpsKvConfig mcfg = seam_mps_config(cfg);
            std::vector<uint8_t> mps_wire;
            MpsKvStats mps_stats;
            const int32_t mrc = mps_kv_compress(
                    block.data(), tokens, cfg.dim, mcfg, mps_wire, &mps_stats);
            if (mrc == 0 && !mps_wire.empty() && mps_stats.bound_ok) {
                const size_t env_bytes = kSeamEnvHeaderBytes + mps_wire.size();
                const double ratio = seam_ratio(raw_len, env_bytes);
                if (mps_stats.lossless && cfg.fallback_to_ckv2) {
                    // The explicit CKV2 preference wins over the MPS raw lane.
                    fail = MpsKvSeamStatus::ErrorBoundNotMet;
                } else if (!mps_stats.lossless &&
                           ratio < cfg.min_compression_ratio) {
                    fail = MpsKvSeamStatus::RatioNotImproved;
                } else {
                    const MpsKvSeamStatus env = seam_compose_envelope(
                            raw, raw_len, tokens, cfg.dim, cfg, mps_stats,
                            mps_wire, out);
                    if (env == MpsKvSeamStatus::Ok) {
                        if (stats) {
                            stats->status  = MpsKvSeamStatus::Ok;
                            stats->codec   = mps_stats.lossless
                                    ? MpsKvSeamCodec::MpsRaw
                                    : MpsKvSeamCodec::MpsLowRank;
                            stats->tokens  = tokens;
                            stats->dim     = cfg.dim;
                            stats->rank_used = mps_stats.rank_used;
                            stats->lossless = mps_stats.lossless;
                            stats->rel_frobenius_error =
                                    mps_stats.rel_frobenius_error;
                            stats->max_rel_error = cfg.max_rel_error;
                            stats->raw_bytes  = raw_len;
                            stats->wire_bytes = out.size();
                            stats->compression_ratio = ratio;
                        }
                        return 0;
                    }
                    fail = env;
                }
            } else if (mrc == -2) {
                fail = MpsKvSeamStatus::NonFiniteInput;
            } else if (mrc == -3) {
                fail = MpsKvSeamStatus::ErrorBoundNotMet;
            } else {
                fail = MpsKvSeamStatus::UnsupportedConfig;
            }
        }
    }

    out.clear();
    if (cfg.fallback_to_ckv2) {
        std::vector<uint8_t> ckv;
        uint32_t flags = 0u;
        double ratio = 0.0;
        if (cyber_llama::kv::ckv2_compress_bytes(
                    raw, raw_len, ckv, &flags, &ratio) == 0 && !ckv.empty()) {
            out.swap(ckv);
            if (stats) {
                stats->status = MpsKvSeamStatus::Ok;
                stats->codec = MpsKvSeamCodec::Ckv2Lossless;
                stats->fallback_used = true;
                stats->fallback_status = fail;
                stats->tokens = static_cast<uint32_t>(elems);
                stats->dim = 0u;
                stats->codec_flags = flags;
                stats->lossless = true;
                stats->raw_bytes = raw_len;
                stats->wire_bytes = out.size();
                stats->compression_ratio = seam_ratio(raw_len, out.size());
            }
            return 0;
        }
        fail = MpsKvSeamStatus::Unavailable;
    }

    if (stats) {
        stats->status = fail;
    }
    return static_cast<int32_t>(fail);
}

int32_t mps_kv_seam_restore_raw(
        const uint8_t       * wire,
        size_t                wire_len,
        std::vector<uint8_t> & out,
        MpsKvSeamStats       * stats) {
    seam_reset_stats(stats);
    out.clear();
    if (!wire || wire_len == 0) {
        if (stats) {
            stats->status = MpsKvSeamStatus::InvalidArgument;
        }
        return static_cast<int32_t>(MpsKvSeamStatus::InvalidArgument);
    }

    MpsKvSeamStatus status = MpsKvSeamStatus::MalformedWire;
    if (wire_len >= 4u && std::memcmp(wire, kSeamEnvMagic, 4u) == 0) {
        status = seam_parse_envelope(wire, wire_len, out, stats);
    } else if (wire_len >= 4u && std::memcmp(
                       wire, cyber_llama::kv::kCkv2Magic, 4u) == 0) {
        std::vector<uint8_t> decoded;
        uint32_t flags = 0u;
        if (cyber_llama::kv::ckv2_decompress_bytes(
                    wire, wire_len, decoded, &flags) == 0 && !decoded.empty()) {
            out.swap(decoded);
            status = MpsKvSeamStatus::Ok;
            if (stats) {
                stats->codec = MpsKvSeamCodec::Ckv2Lossless;
                stats->tokens = static_cast<uint32_t>(out.size() / sizeof(float));
                stats->dim = 0u;
                stats->codec_flags = flags;
                stats->lossless = true;
                stats->raw_bytes = out.size();
                stats->wire_bytes = wire_len;
                stats->compression_ratio = seam_ratio(out.size(), wire_len);
            }
        }
    }

    if (status != MpsKvSeamStatus::Ok) {
        out.clear();
    }
    if (stats) {
        stats->status = status;
        if (status == MpsKvSeamStatus::Ok) {
            stats->raw_bytes = out.size();
            stats->wire_bytes = wire_len;
            if (!(stats->compression_ratio > 0.0)) {
                stats->compression_ratio = seam_ratio(out.size(), wire_len);
            }
        }
    }
    return static_cast<int32_t>(status);
}

int32_t mps_kv_seam_compress_block(
        const float           * block,
        uint32_t                tokens,
        uint32_t                dim,
        const MpsKvSeamConfig & cfg,
        std::vector<uint8_t>  & out,
        MpsKvSeamStats        * stats) {
    out.clear();
    if (!block || tokens == 0u || dim == 0u) {
        seam_reset_stats(stats);
        if (stats) {
            stats->status = MpsKvSeamStatus::InvalidArgument;
        }
        return static_cast<int32_t>(MpsKvSeamStatus::InvalidArgument);
    }
    const size_t elems = static_cast<size_t>(tokens) * static_cast<size_t>(dim);
    std::vector<uint8_t> raw(elems * sizeof(float));
    for (size_t i = 0; i < elems; ++i) {
        seam_store_f32(raw.data() + i * 4u, block[i]);
    }
    MpsKvSeamConfig shaped = cfg;
    shaped.dim = dim;
    return mps_kv_seam_compress_raw(raw.data(), raw.size(), shaped, out, stats);
}

int32_t mps_kv_seam_restore_block(
        const uint8_t      * wire,
        size_t               wire_len,
        std::vector<float> & out,
        uint32_t           * out_tokens,
        uint32_t           * out_dim,
        MpsKvSeamStats     * stats) {
    out.clear();
    if (out_tokens) *out_tokens = 0u;
    if (out_dim)    *out_dim = 0u;

    std::vector<uint8_t> raw;
    MpsKvSeamStats local_stats;
    MpsKvSeamStats* st = stats ? stats : &local_stats;
    const int32_t rc = mps_kv_seam_restore_raw(wire, wire_len, raw, st);
    if (rc != 0) {
        return rc;
    }
    if ((raw.size() % sizeof(float)) != 0u) {
        st->status = MpsKvSeamStatus::MalformedWire;
        return static_cast<int32_t>(MpsKvSeamStatus::MalformedWire);
    }
    const size_t elems = raw.size() / sizeof(float);
    std::vector<float> block(elems);
    for (size_t i = 0; i < elems; ++i) {
        block[i] = seam_load_f32(raw.data() + i * 4u);
        if (!std::isfinite(block[i])) {
            st->status = MpsKvSeamStatus::NonFiniteInput;
            return static_cast<int32_t>(MpsKvSeamStatus::NonFiniteInput);
        }
    }
    out.swap(block);
    if (out_tokens) *out_tokens = (st->dim > 0u)
            ? st->tokens : static_cast<uint32_t>(elems);
    if (out_dim)    *out_dim = (st->dim > 0u) ? st->dim : 0u;
    return 0;
}

} // namespace mps
} // namespace cyber_llama
