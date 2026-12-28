// Deterministic per-layer KV rotation / scale calibration and transform search.
// Classical CPU numerical linear algebra and scalar quantization only; no
// quantum algorithm, no quantum speedup claim, no hardware claim.

#include "cyber_llama/kv_rotation_calibrator.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace cyber_llama {
namespace kvrot {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kScaleEps = 1e-12;
constexpr double kScaleClamp = 64.0;
constexpr double kInf = std::numeric_limits<double>::infinity();

bool finite_d(double v) { return std::isfinite(v); }

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

uint32_t ilog2(uint32_t v) {
    uint32_t r = 0;
    while (v > 1) { v >>= 1; ++r; }
    return r;
}

// -----------------------------------------------------------------------------
// Deterministic RNG (splitmix64) -- independent of any module RNG.
// -----------------------------------------------------------------------------

uint64_t splitmix64(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Uniform in [-1, 1).
double uniform_signed(uint64_t & state) {
    return static_cast<double>(splitmix64(state) >> 11) *
               (2.0 / 9007199254740992.0) - 1.0;
}

// -----------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (clean-room, standard library only).
// -----------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

const uint32_t kShaK[64] = {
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

void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (uint32_t j = 0; j < 16; ++j) {
        w[j] = (static_cast<uint32_t>(block[j * 4]) << 24) |
               (static_cast<uint32_t>(block[j * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[j * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[j * 4 + 3]);
    }
    for (uint32_t j = 16; j < 64; ++j) {
        const uint32_t s0 = rotr32(w[j - 15], 7) ^ rotr32(w[j - 15], 18) ^ (w[j - 15] >> 3);
        const uint32_t s1 = rotr32(w[j - 2], 17) ^ rotr32(w[j - 2], 19) ^ (w[j - 2] >> 10);
        w[j] = w[j - 16] + s0 + w[j - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (uint32_t j = 0; j < 64; ++j) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kShaK[j] + w[j];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha256_impl(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_compress(state, data + offset);
        offset += 64;
    }
    uint8_t tail[64];
    std::memset(tail, 0, sizeof tail);
    const size_t rem = len - offset;
    if (rem > 0) std::memcpy(tail, data + offset, rem);
    tail[rem] = 0x80;
    if (rem >= 56) {
        sha256_compress(state, tail);
        std::memset(tail, 0, sizeof tail);
    }
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (uint32_t b = 0; b < 8; ++b) {
        tail[63 - b] = static_cast<uint8_t>(bit_len >> (8u * b));
    }
    sha256_compress(state, tail);
    for (uint32_t j = 0; j < 8; ++j) {
        out[j * 4] = static_cast<uint8_t>(state[j] >> 24);
        out[j * 4 + 1] = static_cast<uint8_t>(state[j] >> 16);
        out[j * 4 + 2] = static_cast<uint8_t>(state[j] >> 8);
        out[j * 4 + 3] = static_cast<uint8_t>(state[j]);
    }
}

// -----------------------------------------------------------------------------
// Matrix construction helpers
// -----------------------------------------------------------------------------

std::vector<double> identity_matrix(uint32_t dim) {
    std::vector<double> m(static_cast<size_t>(dim) * dim, 0.0);
    for (uint32_t i = 0; i < dim; ++i) m[static_cast<size_t>(i) * dim + i] = 1.0;
    return m;
}

// Normalized Walsh-Hadamard matrix (H H^T = I), dim a power of two.
std::vector<double> hadamard_matrix(uint32_t dim) {
    std::vector<double> h(static_cast<size_t>(dim) * dim, 0.0);
    h[0] = 1.0;
    for (uint32_t s = 1; s < dim; s <<= 1) {
        for (uint32_t i = 0; i < s; ++i) {
            for (uint32_t j = 0; j < s; ++j) {
                const double v = h[static_cast<size_t>(i) * dim + j];
                h[static_cast<size_t>(i) * dim + (j + s)] = v;
                h[static_cast<size_t>(i + s) * dim + j] = v;
                h[static_cast<size_t>(i + s) * dim + (j + s)] = -v;
            }
        }
    }
    const double norm = 1.0 / std::sqrt(static_cast<double>(dim));
    for (double & v : h) v *= norm;
    return h;
}

std::vector<double> block_hadamard_matrix(uint32_t dim, uint32_t block) {
    std::vector<double> m(static_cast<size_t>(dim) * dim, 0.0);
    const std::vector<double> hb = hadamard_matrix(block);
    for (uint32_t base = 0; base < dim; base += block) {
        for (uint32_t i = 0; i < block; ++i) {
            for (uint32_t j = 0; j < block; ++j) {
                m[static_cast<size_t>(base + i) * dim + (base + j)] =
                    hb[static_cast<size_t>(i) * block + j];
            }
        }
    }
    return m;
}

// Seeded uniform matrix orthogonalized by modified Gram-Schmidt with one
// reorthogonalization pass and a canonical sign convention. Returns empty on a
// degenerate column (never silently non-orthogonal).
std::vector<double> random_orthogonal_matrix(uint32_t dim, uint64_t seed) {
    uint64_t state = seed;
    std::vector<double> q(static_cast<size_t>(dim) * dim);
    for (double & v : q) v = uniform_signed(state);
    for (uint32_t j = 0; j < dim; ++j) {
        for (uint32_t pass = 0; pass < 2; ++pass) {
            for (uint32_t k = 0; k < j; ++k) {
                double dot = 0.0;
                for (uint32_t i = 0; i < dim; ++i) {
                    dot += q[static_cast<size_t>(i) * dim + j] *
                           q[static_cast<size_t>(i) * dim + k];
                }
                for (uint32_t i = 0; i < dim; ++i) {
                    q[static_cast<size_t>(i) * dim + j] -=
                        dot * q[static_cast<size_t>(i) * dim + k];
                }
            }
        }
        double norm = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double v = q[static_cast<size_t>(i) * dim + j];
            norm += v * v;
        }
        norm = std::sqrt(norm);
        if (norm < 1e-9) {
            // Deterministic repair: start from the canonical basis vector.
            for (uint32_t i = 0; i < dim; ++i) {
                q[static_cast<size_t>(i) * dim + j] = (i == j) ? 1.0 : 0.0;
            }
            for (uint32_t k = 0; k < j; ++k) {
                double dot = 0.0;
                for (uint32_t i = 0; i < dim; ++i) {
                    dot += q[static_cast<size_t>(i) * dim + j] *
                           q[static_cast<size_t>(i) * dim + k];
                }
                for (uint32_t i = 0; i < dim; ++i) {
                    q[static_cast<size_t>(i) * dim + j] -=
                        dot * q[static_cast<size_t>(i) * dim + k];
                }
            }
            norm = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                const double v = q[static_cast<size_t>(i) * dim + j];
                norm += v * v;
            }
            norm = std::sqrt(norm);
            if (norm < 1e-9) return {};
        }
        for (uint32_t i = 0; i < dim; ++i) {
            q[static_cast<size_t>(i) * dim + j] /= norm;
        }
        for (uint32_t i = 0; i < dim; ++i) {
            const double v = q[static_cast<size_t>(i) * dim + j];
            if (std::fabs(v) > 1e-12) {
                if (v < 0.0) {
                    for (uint32_t r = 0; r < dim; ++r) {
                        q[static_cast<size_t>(r) * dim + j] =
                            -q[static_cast<size_t>(r) * dim + j];
                    }
                }
                break;
            }
        }
    }
    return q;
}

// Disjoint 2x2 rotations; sign of each pair is drawn from the seed.
std::vector<double> givens_matrix(uint32_t dim, double angle, uint64_t seed) {
    std::vector<double> m = identity_matrix(dim);
    uint64_t state = seed;
    for (uint32_t k = 0; k + 1 < dim; k += 2) {
        const double theta = angle * ((splitmix64(state) & 1u) ? -1.0 : 1.0);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        m[static_cast<size_t>(k) * dim + k] = c;
        m[static_cast<size_t>(k) * dim + (k + 1)] = -s;
        m[static_cast<size_t>(k + 1) * dim + k] = s;
        m[static_cast<size_t>(k + 1) * dim + (k + 1)] = c;
    }
    return m;
}

void matvec(const std::vector<double> & m, uint32_t dim,
            const double * x, double * y) {
    for (uint32_t i = 0; i < dim; ++i) {
        double acc = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            acc += m[static_cast<size_t>(i) * dim + j] * x[j];
        }
        y[i] = acc;
    }
}

// y = M^T x (inverse for orthogonal M).
void matvec_transpose(const std::vector<double> & m, uint32_t dim,
                      const double * x, double * y) {
    for (uint32_t i = 0; i < dim; ++i) y[i] = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double v = x[i];
        for (uint32_t j = 0; j < dim; ++j) {
            y[j] += m[static_cast<size_t>(i) * dim + j] * v;
        }
    }
}

// -----------------------------------------------------------------------------
// Quantization helpers
// -----------------------------------------------------------------------------

int qmax_for_bits(uint8_t bits) {
    return (1 << (static_cast<int>(bits) - 1)) - 1;
}

double chunk_sse_for_clip(const double * y, uint32_t n, double clip, uint8_t bits) {
    const int qmax = qmax_for_bits(bits);
    if (qmax <= 0) return kInf;
    double sse = 0.0;
    if (clip <= 0.0) {
        for (uint32_t i = 0; i < n; ++i) sse += y[i] * y[i];
        return sse;
    }
    const double scale = clip / static_cast<double>(qmax);
    for (uint32_t i = 0; i < n; ++i) {
        double q = std::floor(y[i] / scale + 0.5);
        if (q > qmax) q = qmax;
        if (q < -qmax) q = -qmax;
        const double d = y[i] - q * scale;
        sse += d * d;
    }
    return sse;
}

double choose_clip(const double * y, uint32_t n, const ClipPolicy & clip, uint8_t bits) {
    if (clip.mode == ClipMode::MaxAbs) {
        double c = 0.0;
        for (uint32_t i = 0; i < n; ++i) c = std::max(c, std::fabs(y[i]));
        return c;
    }
    if (clip.mode == ClipMode::Percentile) {
        std::vector<double> mags(n);
        for (uint32_t i = 0; i < n; ++i) mags[i] = std::fabs(y[i]);
        std::sort(mags.begin(), mags.end());
        const double p = std::min(1.0, std::max(0.0, clip.percentile));
        size_t idx = static_cast<size_t>(p * static_cast<double>(n - 1) + 0.5);
        if (idx >= n) idx = n - 1;
        return mags[idx];
    }
    // MSE-optimal: deterministic clip-ratio grid, ties prefer the larger ratio.
    double max_abs = 0.0;
    for (uint32_t i = 0; i < n; ++i) max_abs = std::max(max_abs, std::fabs(y[i]));
    if (max_abs <= 0.0) return 0.0;
    double best_clip = max_abs;
    double best_sse = kInf;
    for (int step = 0; step <= 10; ++step) {
        const double ratio = 1.0 - 0.05 * static_cast<double>(step);
        const double c = max_abs * ratio;
        const double sse = chunk_sse_for_clip(y, n, c, bits);
        if (sse < best_sse) {
            best_sse = sse;
            best_clip = c;
        }
    }
    return best_clip;
}

// Dequantized chunk into yhat; updates saturation/outlier counters.
void quantize_chunk(const double * y, uint32_t n, const ClipPolicy & clip,
                    uint8_t bits, double outlier_sigma, double * yhat,
                    uint64_t & saturated, uint64_t & outliers) {
    const int qmax = qmax_for_bits(bits);
    const double c = choose_clip(y, n, clip, bits);
    double scale = 0.0;
    if (qmax > 0 && c > 0.0) scale = c / static_cast<double>(qmax);
    double rms = 0.0;
    for (uint32_t i = 0; i < n; ++i) rms += y[i] * y[i];
    rms = std::sqrt(rms / static_cast<double>(n));
    const double threshold = outlier_sigma * rms;
    for (uint32_t i = 0; i < n; ++i) {
        if (scale > 0.0) {
            double q = std::floor(y[i] / scale + 0.5);
            if (q > qmax) q = qmax;
            if (q < -qmax) q = -qmax;
            yhat[i] = q * scale;
            if (std::fabs(q) >= static_cast<double>(qmax)) ++saturated;
        } else {
            yhat[i] = 0.0;
        }
        if (rms > 0.0 && std::fabs(y[i]) > threshold) ++outliers;
    }
}

// -----------------------------------------------------------------------------
// Canonical text helpers
// -----------------------------------------------------------------------------

std::string fmt_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%llu", static_cast<unsigned long long>(v));
    return buf;
}

std::string fmt_i32(int32_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%d", static_cast<int>(v));
    return buf;
}

std::string fmt_double(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

std::string fmt_hex16(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

std::string bool_str(bool v) { return v ? "1" : "0"; }

bool parse_u64(const std::string & s, uint64_t & out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_u32(const std::string & s, uint32_t & out) {
    uint64_t v = 0;
    if (!parse_u64(s, v) || v > 0xFFFFFFFFULL) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_i32(const std::string & s, int32_t & out) {
    if (s.empty()) return false;
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    if (v < std::numeric_limits<int32_t>::min() ||
        v > std::numeric_limits<int32_t>::max()) return false;
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_double(const std::string & s, double & out) {
    if (s.empty()) return false;
    errno = 0;
    char * end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0' || !finite_d(v)) return false;
    out = v;
    return true;
}

std::vector<std::string> split_char(const std::string & s, char sep) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : s) {
        if (c == sep) { parts.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    parts.push_back(cur);
    return parts;
}

bool parse_hex_u64(const std::string & s, uint64_t & out) {
    if (s.size() != 16) return false;
    uint64_t v = 0;
    for (char c : s) {
        uint32_t d;
        if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

bool status_known(int32_t raw) {
    switch (raw) {
        case 0: case 1: case 2:
        case -1: case -2: case -3: case -4: case -5: case -6: case -7:
        case -8: case -9: case -10: case -11: case -12:
            return true;
        default:
            return false;
    }
}

bool status_is_nodata(KvRotStatus status) {
    switch (status) {
        case KvRotStatus::NoCalibration:
        case KvRotStatus::NoCandidate:
        case KvRotStatus::Malformed:
        case KvRotStatus::UnsupportedVersion:
            return true;
        default:
            return false;
    }
}

// -----------------------------------------------------------------------------
// Candidate canonical rendering / parsing
// -----------------------------------------------------------------------------

void append_candidate(std::string & body, const char * role, const Candidate & c) {
    body += "candidate=";
    body += role;
    body += "|kind=";
    body += transform_kind_name(c.spec.kind);
    body += "|dim=" + fmt_u64(c.spec.dim);
    body += "|block=" + fmt_u64(c.spec.block_size);
    body += "|seed=" + fmt_u64(c.spec.seed);
    body += "|angle=" + fmt_double(c.spec.angle);
    body += "|alpha=" + fmt_double(c.spec.alpha);
    body += "|scales=" + fmt_u64(c.scales.size());
    for (size_t i = 0; i < c.scales.size(); ++i) {
        body += (i == 0 ? ":" : ",");
        body += fmt_double(c.scales[i]);
    }
    body += "|clip=";
    body += clip_mode_name(c.clip.mode);
    body += "|pct=" + fmt_double(c.clip.percentile);
    body += "|bits=" + fmt_u64(c.bits);
    body += "|cost=" + fmt_double(c.cost);
    body += "|score=" + fmt_double(c.score);
    body += "|measured=" + bool_str(c.metrics.measured);
    body += "|elements=" + fmt_u64(c.metrics.elements);
    body += "|saturated=" + fmt_u64(c.metrics.saturated);
    body += "|outliers=" + fmt_u64(c.metrics.outliers);
    body += "|err=" + fmt_double(c.metrics.rel_frobenius);
    body += "|mae=" + fmt_double(c.metrics.mae);
    body += "|maxerr=" + fmt_double(c.metrics.max_abs_error);
    body += "|outlier=" + fmt_double(c.metrics.outlier_ratio);
    body += "|sat=" + fmt_double(c.metrics.saturation_ratio);
    body += "\n";
}

bool parse_candidate_line(const std::string & line, Candidate & out) {
    static const char kPrefix[] = "candidate=";
    if (line.compare(0, sizeof(kPrefix) - 1, kPrefix) != 0) return false;
    const std::string rest = line.substr(sizeof(kPrefix) - 1);
    const size_t bar = rest.find('|');
    if (bar == std::string::npos) return false;

    std::map<std::string, std::string> kv;
    for (const std::string & seg : split_char(rest.substr(bar + 1), '|')) {
        const size_t eq = seg.find('=');
        if (eq == std::string::npos || eq == 0) return false;
        const std::string key = seg.substr(0, eq);
        if (kv.count(key) != 0) return false;
        kv[key] = seg.substr(eq + 1);
    }
    static const char * kKeys[] = {
        "kind", "dim", "block", "seed", "angle", "alpha", "scales", "clip",
        "pct", "bits", "cost", "score", "measured", "elements", "saturated",
        "outliers", "err", "mae", "maxerr", "outlier", "sat",
    };
    if (kv.size() != sizeof(kKeys) / sizeof(kKeys[0])) return false;
    for (const char * key : kKeys) {
        if (kv.count(key) == 0) return false;
    }

    Candidate c;
    if (!transform_kind_from_name(kv["kind"], c.spec.kind)) return false;
    if (!parse_u32(kv["dim"], c.spec.dim)) return false;
    if (!parse_u32(kv["block"], c.spec.block_size)) return false;
    if (!parse_u64(kv["seed"], c.spec.seed)) return false;
    if (!parse_double(kv["angle"], c.spec.angle)) return false;
    if (!parse_double(kv["alpha"], c.spec.alpha)) return false;
    if (!clip_mode_from_name(kv["clip"], c.clip.mode)) return false;
    if (!parse_double(kv["pct"], c.clip.percentile)) return false;
    if (!clip_policy_valid(c.clip)) return false;
    uint32_t bits = 0;
    if (!parse_u32(kv["bits"], bits) || bits > 255) return false;
    c.bits = static_cast<uint8_t>(bits);
    if (!parse_double(kv["cost"], c.cost) || c.cost < 0.0) return false;
    if (!parse_double(kv["score"], c.score)) return false;

    uint32_t measured = 0;
    if (!parse_u32(kv["measured"], measured) || measured > 1) return false;
    c.metrics.measured = measured == 1;
    if (!parse_u64(kv["elements"], c.metrics.elements)) return false;
    if (!parse_u64(kv["saturated"], c.metrics.saturated)) return false;
    if (!parse_u64(kv["outliers"], c.metrics.outliers)) return false;
    if (!parse_double(kv["err"], c.metrics.rel_frobenius) || c.metrics.rel_frobenius < 0.0) return false;
    if (!parse_double(kv["mae"], c.metrics.mae) || c.metrics.mae < 0.0) return false;
    if (!parse_double(kv["maxerr"], c.metrics.max_abs_error) || c.metrics.max_abs_error < 0.0) return false;
    if (!parse_double(kv["outlier"], c.metrics.outlier_ratio) ||
        c.metrics.outlier_ratio < 0.0 || c.metrics.outlier_ratio > 1.0) return false;
    if (!parse_double(kv["sat"], c.metrics.saturation_ratio) ||
        c.metrics.saturation_ratio < 0.0 || c.metrics.saturation_ratio > 1.0) return false;

    // Scales field: "<count>[:v,v,...]".
    const std::string & sc = kv["scales"];
    const size_t colon = sc.find(':');
    const std::string count_str = colon == std::string::npos ? sc : sc.substr(0, colon);
    uint64_t count = 0;
    if (!parse_u64(count_str, count) || count > kMaxDim) return false;
    if (colon == std::string::npos) {
        if (count != 0) return false;
    } else {
        const std::vector<std::string> vals = split_char(sc.substr(colon + 1), ',');
        if (vals.size() != count) return false;
        c.scales.resize(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            if (!parse_double(vals[i], c.scales[i])) return false;
        }
    }

    if (c.spec.dim > kMaxDim) return false;
    if (c.spec.kind == TransformKind::ChannelScale) {
        if (c.scales.size() != c.spec.dim) return false;
        for (double s : c.scales) {
            if (!finite_d(s) || std::fabs(s) < kScaleEps) return false;
        }
    } else if (!c.scales.empty()) {
        return false;
    }
    if (c.spec.kind == TransformKind::BlockHadamard) {
        if (c.spec.block_size < 2 || !is_pow2(c.spec.block_size) ||
            c.spec.dim % c.spec.block_size != 0) return false;
    } else if (c.spec.block_size != 0) {
        return false;
    }
    if (c.spec.dim > 0 && (c.bits < kMinBits || c.bits > kMaxBits)) return false;
    if (c.metrics.elements > (1ULL << 40)) return false;
    if (c.metrics.saturated > c.metrics.elements) return false;
    if (c.metrics.outliers > c.metrics.elements) return false;
    c.metrics.status = c.spec.dim > 0 ? KvRotStatus::Ok : KvRotStatus::NoCalibration;
    out = c;
    return true;
}

// -----------------------------------------------------------------------------
// Canonical body / sealing
// -----------------------------------------------------------------------------

void build_body(const CalibrationResult & r, std::string & body) {
    body.clear();
    body += "fmt=kv_rotation_calibrator\n";
    body += "version=1\n";
    body += "status=" + fmt_i32(static_cast<int32_t>(r.status)) + "\n";
    body += "reason=" + r.reason + "\n";
    body += "token=" + r.token + "\n";
    body += "target_bits=" + fmt_u64(r.target_bits) + "\n";
    body += "dim=" + fmt_u64(r.dim) + "\n";
    body += "layers=" + fmt_u64(r.layers) + "\n";
    body += "heads=" + fmt_u64(r.heads) + "\n";
    body += "blocks=" + fmt_u64(r.blocks) + "\n";
    body += "elements=" + fmt_u64(r.elements) + "\n";
    body += "candidates=" + fmt_u64(r.candidates_evaluated) + "\n";
    append_candidate(body, "best", r.best);
    append_candidate(body, "min_error", r.min_error);
    append_candidate(body, "identity", r.identity_control);
    append_candidate(body, "random", r.random_control);
}

void seal_result(CalibrationResult & r) {
    std::string body;
    build_body(r, body);
    r.checksum = fnv1a64(reinterpret_cast<const uint8_t *>(body.data()), body.size());
    const std::string sealed = body + "checksum=" + fmt_hex16(r.checksum) + "\n";
    r.digest = sha256_hex(sealed);
}

// -----------------------------------------------------------------------------
// Evaluation helpers
// -----------------------------------------------------------------------------

bool candidate_total_less(const Candidate & a, const Candidate & b) {
    if (a.score != b.score) return a.score < b.score;
    if (a.metrics.rel_frobenius != b.metrics.rel_frobenius) {
        return a.metrics.rel_frobenius < b.metrics.rel_frobenius;
    }
    if (a.metrics.outlier_ratio != b.metrics.outlier_ratio) {
        return a.metrics.outlier_ratio < b.metrics.outlier_ratio;
    }
    if (a.metrics.saturation_ratio != b.metrics.saturation_ratio) {
        return a.metrics.saturation_ratio < b.metrics.saturation_ratio;
    }
    if (a.spec.kind != b.spec.kind) {
        return static_cast<int>(a.spec.kind) < static_cast<int>(b.spec.kind);
    }
    if (a.spec.block_size != b.spec.block_size) return a.spec.block_size < b.spec.block_size;
    if (a.spec.seed != b.spec.seed) return a.spec.seed < b.spec.seed;
    if (a.spec.angle != b.spec.angle) return a.spec.angle < b.spec.angle;
    if (a.spec.alpha != b.spec.alpha) return a.spec.alpha < b.spec.alpha;
    if (a.clip.mode != b.clip.mode) {
        return static_cast<int>(a.clip.mode) < static_cast<int>(b.clip.mode);
    }
    if (a.clip.percentile != b.clip.percentile) return a.clip.percentile < b.clip.percentile;
    return false;
}

bool candidate_error_less(const Candidate & a, const Candidate & b) {
    if (a.metrics.rel_frobenius != b.metrics.rel_frobenius) {
        return a.metrics.rel_frobenius < b.metrics.rel_frobenius;
    }
    if (a.metrics.outlier_ratio != b.metrics.outlier_ratio) {
        return a.metrics.outlier_ratio < b.metrics.outlier_ratio;
    }
    return candidate_total_less(a, b);
}

double candidate_score(const Candidate & c, const CalibrationConfig & cfg) {
    const double cost_norm =
        c.spec.dim > 0 ? c.cost / static_cast<double>(c.spec.dim) : 0.0;
    return cfg.error_weight * c.metrics.rel_frobenius +
           cfg.outlier_weight * c.metrics.outlier_ratio +
           cfg.cost_weight * cost_norm;
}

std::vector<ClipPolicy> build_clip_policies(const CalibrationConfig & cfg) {
    std::vector<ClipPolicy> clips;
    clips.push_back({ClipMode::MaxAbs, 1.0});
    for (double p : cfg.clip_percentiles) clips.push_back({ClipMode::Percentile, p});
    if (cfg.include_mse_clip) clips.push_back({ClipMode::MseOptimal, 1.0});
    return clips;
}

// Best-scoring candidate for one fixed transform over every clip policy.
bool evaluate_fixed(const TransformSpec & spec,
                    const std::vector<double> & column_rms,
                    const std::vector<CalibrationBlock> & blocks,
                    const std::vector<ClipPolicy> & clips,
                    const CalibrationConfig & cfg, uint32_t quant_block,
                    Candidate & out) {
    Transform t;
    if (build_transform(spec, column_rms, t, nullptr) != KvRotStatus::Ok) return false;
    double dev = 0.0;
    const bool ok = transform_is_orthogonal(spec.kind)
                        ? verify_orthogonality(t, cfg.orthogonality_tol, &dev)
                        : verify_invertibility(t, cfg.orthogonality_tol, &dev);
    if (!ok) return false;
    bool have = false;
    for (const ClipPolicy & clip : clips) {
        const QuantMetrics m = measure_quantization(blocks, t, clip, cfg.target_bits,
                                                    quant_block, cfg.outlier_sigma);
        if (m.status != KvRotStatus::Ok) continue;
        Candidate c;
        c.spec = spec;
        c.scales = t.scales;
        c.clip = clip;
        c.bits = cfg.target_bits;
        c.cost = transform_cost(spec.kind, spec.dim, spec.block_size);
        c.metrics = m;
        c.score = candidate_score(c, cfg);
        if (!have || candidate_total_less(c, out)) {
            out = c;
            have = true;
        }
    }
    return have;
}

} // namespace

// -----------------------------------------------------------------------------
// Public: identity / scope / hashing
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "Classical CPU rotation/scale calibration for KV quantization (no "
           "quantum algorithm or speedup claim); test fixtures are synthetic and "
           "a green unit test is not a live-model quality claim.";
}

uint64_t fnv1a64(const uint8_t * data, size_t len) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

uint64_t fnv1a64(const std::string & bytes) noexcept {
    return fnv1a64(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
}

void sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_impl(data, len, out);
}

std::string digest_hex(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[i * 2] = kHex[digest[i] >> 4];
        s[i * 2 + 1] = kHex[digest[i] & 0xF];
    }
    return s;
}

std::string sha256_hex(const std::string & bytes) {
    uint8_t digest[32];
    sha256_impl(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return digest_hex(digest);
}

// -----------------------------------------------------------------------------
// Public: status
// -----------------------------------------------------------------------------

const char * kv_rot_status_reason(KvRotStatus status) noexcept {
    switch (status) {
        case KvRotStatus::Ok: return "OK";
        case KvRotStatus::NoCalibration: return "NODATA:no-calibration";
        case KvRotStatus::NoCandidate: return "NODATA:no-candidate";
        case KvRotStatus::InvalidArgument: return "RED:invalid-argument";
        case KvRotStatus::ShapeMismatch: return "RED:shape-mismatch";
        case KvRotStatus::NonFiniteInput: return "RED:non-finite-input";
        case KvRotStatus::InvalidConfig: return "RED:invalid-config";
        case KvRotStatus::OverflowLimit: return "RED:overflow-limit";
        case KvRotStatus::NotInvertible: return "RED:not-invertible";
        case KvRotStatus::NonOrthogonal: return "RED:non-orthogonal";
        case KvRotStatus::Malformed: return "NODATA:malformed-serialization";
        case KvRotStatus::UnsupportedVersion: return "NODATA:unsupported-version";
        case KvRotStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case KvRotStatus::DigestMismatch: return "RED:tamper-detected";
        case KvRotStatus::UnsupportedDimension: return "RED:unsupported-dimension";
    }
    return "RED:unknown-status";
}

std::string kv_rot_status_token(KvRotStatus status, const std::string & reason) {
    if (status == KvRotStatus::Ok) return "OK";
    if (reason.empty()) return kv_rot_status_reason(status);
    return std::string(status_is_nodata(status) ? "NODATA:" : "RED:") + reason;
}

// -------------------------------------------------------------------------
// Public: transform kind helpers
// -------------------------------------------------------------------------

const char * transform_kind_name(TransformKind kind) noexcept {
    switch (kind) {
        case TransformKind::Identity: return "identity";
        case TransformKind::Hadamard: return "hadamard";
        case TransformKind::BlockHadamard: return "block-hadamard";
        case TransformKind::RandomOrthogonal: return "random-orthogonal";
        case TransformKind::GivensBlocks: return "givens-blocks";
        case TransformKind::ChannelScale: return "channel-scale";
    }
    return "unknown";
}

bool transform_kind_from_name(const std::string & name, TransformKind & out) noexcept {
    static const TransformKind kKinds[] = {
        TransformKind::Identity, TransformKind::Hadamard,
        TransformKind::BlockHadamard, TransformKind::RandomOrthogonal,
        TransformKind::GivensBlocks, TransformKind::ChannelScale,
    };
    for (TransformKind k : kKinds) {
        if (name == transform_kind_name(k)) { out = k; return true; }
    }
    return false;
}

bool transform_is_orthogonal(TransformKind kind) noexcept {
    return kind != TransformKind::ChannelScale;
}

double transform_cost(TransformKind kind, uint32_t dim, uint32_t block_size) noexcept {
    switch (kind) {
        case TransformKind::Identity: return 0.0;
        case TransformKind::ChannelScale: return 1.0;
        case TransformKind::Hadamard:
            return dim > 0 ? static_cast<double>(ilog2(dim)) : 0.0;
        case TransformKind::BlockHadamard:
            return block_size > 0 ? static_cast<double>(ilog2(block_size)) : 0.0;
        case TransformKind::RandomOrthogonal: return static_cast<double>(dim);
        case TransformKind::GivensBlocks: return 2.0;
    }
    return 0.0;
}

// -----------------------------------------------------------------------------
// Public: build / restore
// -----------------------------------------------------------------------------

KvRotStatus build_transform(const TransformSpec & spec,
                            const std::vector<double> & column_rms,
                            Transform & out, std::string * reason) {
    auto fail = [&](KvRotStatus s, const char * why) {
        if (reason) *reason = why;
        out = Transform{};
        return s;
    };
    if (spec.dim == 0) return fail(KvRotStatus::InvalidConfig, "dim-not-positive");
    if (spec.dim > kMaxDim) return fail(KvRotStatus::OverflowLimit, "dim-over-limit");

    out = Transform{};
    out.spec = spec;
    const uint32_t dim = spec.dim;

    switch (spec.kind) {
        case TransformKind::Identity:
            out.matrix = identity_matrix(dim);
            break;
        case TransformKind::Hadamard:
            if (!is_pow2(dim)) {
                return fail(KvRotStatus::UnsupportedDimension, "hadamard-dim-not-power-of-two");
            }
            out.matrix = hadamard_matrix(dim);
            break;
        case TransformKind::BlockHadamard:
            if (spec.block_size < 2 || !is_pow2(spec.block_size) ||
                dim % spec.block_size != 0) {
                return fail(KvRotStatus::InvalidConfig, "invalid-block-size");
            }
            out.matrix = block_hadamard_matrix(dim, spec.block_size);
            break;
        case TransformKind::RandomOrthogonal:
            out.matrix = random_orthogonal_matrix(dim, spec.seed);
            if (out.matrix.empty()) return fail(KvRotStatus::InvalidConfig, "degenerate-seed");
            break;
        case TransformKind::GivensBlocks:
            if (dim < 2) return fail(KvRotStatus::InvalidConfig, "givens-dim-too-small");
            if (!finite_d(spec.angle)) return fail(KvRotStatus::InvalidConfig, "givens-angle");
            out.matrix = givens_matrix(dim, spec.angle, spec.seed);
            break;
        case TransformKind::ChannelScale: {
            if (column_rms.size() != dim) {
                return fail(KvRotStatus::ShapeMismatch, "column-rms-shape");
            }
            for (double r : column_rms) {
                if (!finite_d(r) || r < 0.0) {
                    return fail(KvRotStatus::InvalidConfig, "column-rms-value");
                }
            }
            std::vector<double> s(dim);
            for (uint32_t j = 0; j < dim; ++j) {
                s[j] = std::pow(std::max(column_rms[j], kScaleEps), -spec.alpha);
            }
            double log_sum = 0.0;
            for (double v : s) log_sum += std::log(v);
            const double gm = std::exp(log_sum / static_cast<double>(dim));
            if (!finite_d(gm) || gm <= 0.0) {
                return fail(KvRotStatus::InvalidConfig, "scale-degenerate");
            }
            out.matrix.assign(static_cast<size_t>(dim) * dim, 0.0);
            out.scales.resize(dim);
            for (uint32_t j = 0; j < dim; ++j) {
                double v = s[j] / gm;
                v = std::min(kScaleClamp, std::max(1.0 / kScaleClamp, v));
                if (!finite_d(v) || std::fabs(v) < kScaleEps) {
                    return fail(KvRotStatus::InvalidConfig, "scale-degenerate");
                }
                out.scales[j] = v;
                out.matrix[static_cast<size_t>(j) * dim + j] = v;
            }
            break;
        }
    }
    if (reason) *reason = "OK";
    return KvRotStatus::Ok;
}

KvRotStatus restore_transform(const TransformSpec & spec,
                              const std::vector<double> & scales,
                              Transform & out, std::string * reason) {
    if (spec.kind != TransformKind::ChannelScale) {
        if (!scales.empty()) {
            if (reason) *reason = "unexpected-scales";
            out = Transform{};
            return KvRotStatus::InvalidConfig;
        }
        return build_transform(spec, {}, out, reason);
    }
    if (spec.dim == 0 || spec.dim > kMaxDim) {
        if (reason) *reason = "dim-out-of-range";
        out = Transform{};
        return KvRotStatus::InvalidConfig;
    }
    if (scales.size() != spec.dim) {
        if (reason) *reason = "scales-shape";
        out = Transform{};
        return KvRotStatus::ShapeMismatch;
    }
    out = Transform{};
    out.spec = spec;
    out.scales = scales;
    out.matrix.assign(static_cast<size_t>(spec.dim) * spec.dim, 0.0);
    for (uint32_t j = 0; j < spec.dim; ++j) {
        if (!finite_d(scales[j]) || std::fabs(scales[j]) < kScaleEps) {
            if (reason) *reason = "scale-degenerate";
            out = Transform{};
            return KvRotStatus::NotInvertible;
        }
        out.matrix[static_cast<size_t>(j) * spec.dim + j] = scales[j];
    }
    if (reason) *reason = "OK";
    return KvRotStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: verification
// -----------------------------------------------------------------------------

bool verify_orthogonality(const Transform & transform, double tol,
                          double * max_deviation) {
    const uint32_t dim = transform.spec.dim;
    if (dim == 0 || transform.matrix.size() != static_cast<size_t>(dim) * dim) {
        if (max_deviation) *max_deviation = kInf;
        return false;
    }
    if (!(tol > 0.0) || !finite_d(tol)) {
        if (max_deviation) *max_deviation = kInf;
        return false;
    }
    double dev = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            double dot = 0.0;
            for (uint32_t k = 0; k < dim; ++k) {
                dot += transform.matrix[static_cast<size_t>(k) * dim + i] *
                       transform.matrix[static_cast<size_t>(k) * dim + j];
            }
            const double target = (i == j) ? 1.0 : 0.0;
            dev = std::max(dev, std::fabs(dot - target));
        }
    }
    if (max_deviation) *max_deviation = dev;
    return dev <= tol;
}

bool verify_invertibility(const Transform & transform, double tol,
                          double * max_deviation) {
    const uint32_t dim = transform.spec.dim;
    if (dim == 0 || transform.matrix.size() != static_cast<size_t>(dim) * dim) {
        if (max_deviation) *max_deviation = kInf;
        return false;
    }
    if (!(tol > 0.0) || !finite_d(tol)) {
        if (max_deviation) *max_deviation = kInf;
        return false;
    }
    if (transform_is_orthogonal(transform.spec.kind)) {
        return verify_orthogonality(transform, tol, max_deviation);
    }
    // Diagonal M: (M^-1 M)_ij = M_ij / M_ii.
    double dev = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double d = transform.matrix[static_cast<size_t>(i) * dim + i];
        if (!finite_d(d) || std::fabs(d) < kScaleEps) {
            if (max_deviation) *max_deviation = kInf;
            return false;
        }
        for (uint32_t j = 0; j < dim; ++j) {
            const double got = transform.matrix[static_cast<size_t>(i) * dim + j] / d;
            const double target = (i == j) ? 1.0 : 0.0;
            dev = std::max(dev, std::fabs(got - target));
        }
    }
    if (max_deviation) *max_deviation = dev;
    return dev <= tol;
}

// -----------------------------------------------------------------------------
// Public: apply / inverse
// -----------------------------------------------------------------------------

KvRotStatus apply_forward(const Transform & transform, const float * in, size_t n,
                          std::vector<float> & out, std::string * reason) {
    const uint32_t dim = transform.spec.dim;
    if (dim == 0 || transform.matrix.size() != static_cast<size_t>(dim) * dim) {
        if (reason) *reason = "dim-not-positive";
        out.clear();
        return KvRotStatus::InvalidConfig;
    }
    if (n == 0) {
        out.clear();
        if (reason) *reason = "OK";
        return KvRotStatus::Ok;
    }
    if (in == nullptr) {
        if (reason) *reason = "null-input";
        out.clear();
        return KvRotStatus::InvalidArgument;
    }
    if (n % dim != 0) {
        if (reason) *reason = "not-multiple-of-dim";
        out.clear();
        return KvRotStatus::ShapeMismatch;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(in[i])) {
            if (reason) *reason = "non-finite-input";
            out.clear();
            return KvRotStatus::NonFiniteInput;
        }
    }
    out.assign(n, 0.0f);
    std::vector<double> x(dim), y(dim);
    for (size_t row = 0; row < n; row += dim) {
        for (uint32_t j = 0; j < dim; ++j) x[j] = static_cast<double>(in[row + j]);
        matvec(transform.matrix, dim, x.data(), y.data());
        for (uint32_t i = 0; i < dim; ++i) {
            if (!finite_d(y[i])) {
                if (reason) *reason = "non-finite-output";
                out.clear();
                return KvRotStatus::NonFiniteInput;
            }
            out[row + i] = static_cast<float>(y[i]);
        }
    }
    if (reason) *reason = "OK";
    return KvRotStatus::Ok;
}

KvRotStatus apply_inverse(const Transform & transform, const float * in, size_t n,
                          std::vector<float> & out, std::string * reason) {
    const uint32_t dim = transform.spec.dim;
    if (dim == 0 || transform.matrix.size() != static_cast<size_t>(dim) * dim) {
        if (reason) *reason = "dim-not-positive";
        out.clear();
        return KvRotStatus::InvalidConfig;
    }
    if (n == 0) {
        out.clear();
        if (reason) *reason = "OK";
        return KvRotStatus::Ok;
    }
    if (in == nullptr) {
        if (reason) *reason = "null-input";
        out.clear();
        return KvRotStatus::InvalidArgument;
    }
    if (n % dim != 0) {
        if (reason) *reason = "not-multiple-of-dim";
        out.clear();
        return KvRotStatus::ShapeMismatch;
    }
    const bool orthogonal = transform_is_orthogonal(transform.spec.kind);
    if (!orthogonal && transform.scales.size() != dim) {
        if (reason) *reason = "missing-scales";
        out.clear();
        return KvRotStatus::NotInvertible;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(in[i])) {
            if (reason) *reason = "non-finite-input";
            out.clear();
            return KvRotStatus::NonFiniteInput;
        }
    }
    out.assign(n, 0.0f);
    std::vector<double> x(dim), y(dim);
    for (size_t row = 0; row < n; row += dim) {
        for (uint32_t j = 0; j < dim; ++j) x[j] = static_cast<double>(in[row + j]);
        if (orthogonal) {
            matvec_transpose(transform.matrix, dim, x.data(), y.data());
        } else {
            for (uint32_t i = 0; i < dim; ++i) {
                const double s = transform.scales[i];
                if (std::fabs(s) < kScaleEps) {
                    if (reason) *reason = "scale-degenerate";
                    out.clear();
                    return KvRotStatus::NotInvertible;
                }
                y[i] = x[i] / s;
            }
        }
        for (uint32_t i = 0; i < dim; ++i) {
            if (!finite_d(y[i])) {
                if (reason) *reason = "non-finite-output";
                out.clear();
                return KvRotStatus::NonFiniteInput;
            }
            out[row + i] = static_cast<float>(y[i]);
        }
    }
    if (reason) *reason = "OK";
    return KvRotStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: calibration data grouping
// -----------------------------------------------------------------------------

std::vector<LayerGroup> group_by_layer(const std::vector<CalibrationBlock> & blocks) {
    std::vector<LayerGroup> groups;
    for (const CalibrationBlock & b : blocks) {
        bool found = false;
        for (LayerGroup & g : groups) {
            if (g.layer == b.layer) { g.blocks.push_back(b); found = true; break; }
        }
        if (!found) {
            LayerGroup g;
            g.layer = b.layer;
            g.blocks.push_back(b);
            groups.push_back(std::move(g));
        }
    }
    return groups;
}

// -----------------------------------------------------------------------------
// Public: clip policy
// -----------------------------------------------------------------------------

const char * clip_mode_name(ClipMode mode) noexcept {
    switch (mode) {
        case ClipMode::MaxAbs: return "max-abs";
        case ClipMode::Percentile: return "percentile";
        case ClipMode::MseOptimal: return "mse-optimal";
    }
    return "unknown";
}

bool clip_mode_from_name(const std::string & name, ClipMode & out) noexcept {
    static const ClipMode kModes[] = {
        ClipMode::MaxAbs, ClipMode::Percentile, ClipMode::MseOptimal,
    };
    for (ClipMode m : kModes) {
        if (name == clip_mode_name(m)) { out = m; return true; }
    }
    return false;
}

bool clip_policy_valid(const ClipPolicy & policy) noexcept {
    if (policy.mode == ClipMode::Percentile) {
        return finite_d(policy.percentile) && policy.percentile > 0.0 &&
               policy.percentile <= 1.0;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Public: config validation
// -----------------------------------------------------------------------------

bool calibration_config_valid(const CalibrationConfig & cfg) noexcept {
    if (cfg.target_bits < kMinBits || cfg.target_bits > kMaxBits) return false;
    if (cfg.quant_block != 0 && cfg.quant_block < 2) return false;
    if (cfg.random_seeds > 16) return false;
    if (cfg.block_hadamard_sizes.size() > 16) return false;
    for (uint32_t b : cfg.block_hadamard_sizes) {
        if (b < 2 || !is_pow2(b)) return false;
    }
    if (cfg.clip_percentiles.size() > 16) return false;
    for (double p : cfg.clip_percentiles) {
        if (!finite_d(p) || p <= 0.0 || p > 1.0) return false;
    }
    if (!cfg.include_mse_clip && cfg.clip_percentiles.empty()) return false;
    if (!finite_d(cfg.scale_alpha) || cfg.scale_alpha < 0.0 || cfg.scale_alpha > 4.0) {
        return false;
    }
    if (!finite_d(cfg.givens_angle) || cfg.givens_angle < 0.0 || cfg.givens_angle > kPi) {
        return false;
    }
    if (!finite_d(cfg.outlier_sigma) || cfg.outlier_sigma <= 0.0) return false;
    const double weights[3] = {cfg.error_weight, cfg.outlier_weight, cfg.cost_weight};
    for (double w : weights) {
        if (!finite_d(w) || w < 0.0) return false;
    }
    if (cfg.error_weight + cfg.outlier_weight + cfg.cost_weight <= 0.0) return false;
    if (!finite_d(cfg.orthogonality_tol) || cfg.orthogonality_tol <= 0.0 ||
        cfg.orthogonality_tol > 1.0) {
        return false;
    }
    if (cfg.max_elements < 1 || cfg.max_elements > (1u << 26)) return false;
    return true;
}

// -----------------------------------------------------------------------------
// Public: measure
// -----------------------------------------------------------------------------

QuantMetrics measure_quantization(const std::vector<CalibrationBlock> & blocks,
                                  const Transform & transform,
                                  const ClipPolicy & clip, uint8_t bits,
                                  uint32_t quant_block, double outlier_sigma) {
    QuantMetrics m;
    auto fail = [&](KvRotStatus s) {
        m.status = s;
        m.measured = false;
        return m;
    };
    if (bits < kMinBits || bits > kMaxBits) return fail(KvRotStatus::InvalidConfig);
    if (!clip_policy_valid(clip)) return fail(KvRotStatus::InvalidConfig);
    if (!finite_d(outlier_sigma) || outlier_sigma <= 0.0) {
        return fail(KvRotStatus::InvalidConfig);
    }
    if (blocks.empty()) return fail(KvRotStatus::NoCalibration);
    const uint32_t dim = transform.spec.dim;
    if (dim == 0 || transform.matrix.size() != static_cast<size_t>(dim) * dim) {
        return fail(KvRotStatus::InvalidConfig);
    }
    const uint32_t qb = quant_block == 0 ? dim : quant_block;
    if (qb == 0 || dim % qb != 0) return fail(KvRotStatus::InvalidConfig);

    double sse = 0.0;
    double sxx = 0.0;
    double sae = 0.0;
    double maxae = 0.0;
    uint64_t elements = 0;
    uint64_t saturated = 0;
    uint64_t outliers = 0;

    std::vector<double> x(dim), y(dim), yhat(dim), z(dim);
    for (const CalibrationBlock & b : blocks) {
        if (b.dim != dim || (dim > 0 && b.values.size() % dim != 0)) {
            return fail(KvRotStatus::ShapeMismatch);
        }
        for (size_t row = 0; row < b.values.size(); row += dim) {
            for (uint32_t j = 0; j < dim; ++j) {
                const float v = b.values[row + j];
                if (!std::isfinite(v)) return fail(KvRotStatus::NonFiniteInput);
                x[j] = static_cast<double>(v);
                sxx += x[j] * x[j];
            }
            matvec(transform.matrix, dim, x.data(), y.data());
            for (uint32_t off = 0; off < dim; off += qb) {
                quantize_chunk(y.data() + off, qb, clip, bits, outlier_sigma,
                               yhat.data() + off, saturated, outliers);
            }
            if (transform_is_orthogonal(transform.spec.kind)) {
                matvec_transpose(transform.matrix, dim, yhat.data(), z.data());
            } else {
                for (uint32_t i = 0; i < dim; ++i) {
                    const double s = transform.scales.empty() ? 1.0 : transform.scales[i];
                    if (std::fabs(s) < kScaleEps) return fail(KvRotStatus::NotInvertible);
                    z[i] = yhat[i] / s;
                }
            }
            for (uint32_t i = 0; i < dim; ++i) {
                const double e = x[i] - z[i];
                sse += e * e;
                sae += std::fabs(e);
                maxae = std::max(maxae, std::fabs(e));
                ++elements;
            }
        }
    }
    if (elements == 0) return fail(KvRotStatus::NoCalibration);
    m.elements = elements;
    m.saturated = saturated;
    m.outliers = outliers;
    m.rel_frobenius = sxx > 0.0 ? std::sqrt(sse / sxx) : (sse > 0.0 ? kInf : 0.0);
    m.mae = sae / static_cast<double>(elements);
    m.max_abs_error = maxae;
    m.outlier_ratio = static_cast<double>(outliers) / static_cast<double>(elements);
    m.saturation_ratio = static_cast<double>(saturated) / static_cast<double>(elements);
    if (!finite_d(m.rel_frobenius) || !finite_d(m.mae) ||
        !finite_d(m.max_abs_error)) {
        return fail(KvRotStatus::InvalidConfig);
    }
    m.status = KvRotStatus::Ok;
    m.measured = true;
    return m;
}

// -----------------------------------------------------------------------------
// Public: calibrate
// -----------------------------------------------------------------------------

KvRotStatus calibrate(const std::vector<CalibrationBlock> & calibration,
                      const CalibrationConfig & cfg,
                      CalibrationResult & out) {
    out = CalibrationResult{};
    auto fail = [&](KvRotStatus s, const std::string & why) {
        out.status = s;
        out.reason = why;
        out.token = kv_rot_status_token(s, why);
        seal_result(out);
        return s;
    };

    if (!calibration_config_valid(cfg)) return fail(KvRotStatus::InvalidConfig, "invalid-config");
    if (calibration.empty()) return fail(KvRotStatus::NoCalibration, "no-calibration");

    const uint32_t dim = calibration.front().dim;
    if (dim == 0) return fail(KvRotStatus::InvalidConfig, "dim-not-positive");
    if (dim > kMaxDim) return fail(KvRotStatus::OverflowLimit, "dim-over-limit");

    uint64_t elements = 0;
    for (const CalibrationBlock & b : calibration) {
        if (b.dim != dim) return fail(KvRotStatus::ShapeMismatch, "dim-mismatch");
        if (b.values.size() % dim != 0) return fail(KvRotStatus::ShapeMismatch, "ragged-block");
        for (float v : b.values) {
            if (!std::isfinite(v)) return fail(KvRotStatus::NonFiniteInput, "non-finite-input");
        }
        elements += b.values.size();
    }
    if (elements == 0) return fail(KvRotStatus::NoCalibration, "no-calibration");
    if (elements > cfg.max_elements) return fail(KvRotStatus::OverflowLimit, "element-limit");

    const uint32_t qb = cfg.quant_block == 0 ? dim : cfg.quant_block;
    if (qb > dim || dim % qb != 0) return fail(KvRotStatus::InvalidConfig, "quant-block");

    // Per-column RMS over the whole calibration set (ChannelScale input).
    std::vector<double> col_sq(dim, 0.0);
    uint64_t rows = 0;
    for (const CalibrationBlock & b : calibration) {
        for (size_t row = 0; row < b.values.size(); row += dim) {
            for (uint32_t j = 0; j < dim; ++j) {
                const double v = static_cast<double>(b.values[row + j]);
                col_sq[j] += v * v;
            }
            ++rows;
        }
    }
    std::vector<double> column_rms(dim);
    for (uint32_t j = 0; j < dim; ++j) {
        column_rms[j] = std::sqrt(col_sq[j] / static_cast<double>(std::max<uint64_t>(rows, 1)));
    }

    // Transform candidates, in a fixed deterministic order.
    std::vector<TransformSpec> specs;
    {
        TransformSpec s;
        s.kind = TransformKind::Identity;
        s.dim = dim;
        specs.push_back(s);
    }
    if (is_pow2(dim)) {
        TransformSpec s;
        s.kind = TransformKind::Hadamard;
        s.dim = dim;
        specs.push_back(s);
    }
    {
        std::vector<uint32_t> sizes = cfg.block_hadamard_sizes;
        if (sizes.empty()) {
            for (uint32_t b = dim / 2; b >= 2; b >>= 1) {
                if (dim % b == 0) sizes.push_back(b);
                if (b == 2) break;
            }
        }
        for (uint32_t b : sizes) {
            if (b >= dim || !is_pow2(b) || dim % b != 0) continue;
            TransformSpec s;
            s.kind = TransformKind::BlockHadamard;
            s.dim = dim;
            s.block_size = b;
            specs.push_back(s);
        }
    }
    for (uint32_t i = 0; i < cfg.random_seeds; ++i) {
        TransformSpec s;
        s.kind = TransformKind::RandomOrthogonal;
        s.dim = dim;
        s.seed = cfg.seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        specs.push_back(s);
    }
    {
        TransformSpec s;
        s.kind = TransformKind::GivensBlocks;
        s.dim = dim;
        s.seed = cfg.seed;
        s.angle = cfg.givens_angle;
        specs.push_back(s);
        s.angle = cfg.givens_angle * 0.5;
        specs.push_back(s);
    }
    {
        TransformSpec s;
        s.kind = TransformKind::ChannelScale;
        s.dim = dim;
        s.alpha = cfg.scale_alpha;
        specs.push_back(s);
        s.alpha = cfg.scale_alpha * 0.5;
        specs.push_back(s);
    }

    const std::vector<ClipPolicy> clips = build_clip_policies(cfg);

    std::vector<Candidate> evaluated;
    for (const TransformSpec & spec : specs) {
        Transform t;
        if (build_transform(spec, column_rms, t, nullptr) != KvRotStatus::Ok) continue;
        double dev = 0.0;
        const bool ok = transform_is_orthogonal(spec.kind)
                            ? verify_orthogonality(t, cfg.orthogonality_tol, &dev)
                            : verify_invertibility(t, cfg.orthogonality_tol, &dev);
        if (!ok) continue;
        for (const ClipPolicy & clip : clips) {
            const QuantMetrics m = measure_quantization(calibration, t, clip,
                                                        cfg.target_bits, qb,
                                                        cfg.outlier_sigma);
            if (m.status != KvRotStatus::Ok) continue;
            Candidate c;
            c.spec = spec;
            c.scales = t.scales;
            c.clip = clip;
            c.bits = cfg.target_bits;
            c.cost = transform_cost(spec.kind, dim, spec.block_size);
            c.metrics = m;
            c.score = candidate_score(c, cfg);
            evaluated.push_back(std::move(c));
        }
    }
    out.candidates_evaluated = static_cast<uint32_t>(evaluated.size());
    if (evaluated.empty()) return fail(KvRotStatus::NoCandidate, "no-candidate");

    // Controls: identity and a fixed-seed random rotation with the same clip
    // search, evaluated independently of the search set.
    {
        TransformSpec s;
        s.kind = TransformKind::Identity;
        s.dim = dim;
        evaluate_fixed(s, column_rms, calibration, clips, cfg, qb, out.identity_control);
        s.kind = TransformKind::RandomOrthogonal;
        s.seed = cfg.control_seed;
        evaluate_fixed(s, column_rms, calibration, clips, cfg, qb, out.random_control);
    }

    out.best = evaluated.front();
    out.min_error = evaluated.front();
    for (const Candidate & c : evaluated) {
        if (candidate_total_less(c, out.best)) out.best = c;
        if (candidate_error_less(c, out.min_error)) out.min_error = c;
    }

    // Pareto front over (rel_frobenius asc, outlier_ratio asc).
    std::vector<Candidate> sorted = evaluated;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const Candidate & a, const Candidate & b) {
                         if (a.metrics.rel_frobenius != b.metrics.rel_frobenius) {
                             return a.metrics.rel_frobenius < b.metrics.rel_frobenius;
                         }
                         if (a.metrics.outlier_ratio != b.metrics.outlier_ratio) {
                             return a.metrics.outlier_ratio < b.metrics.outlier_ratio;
                         }
                         return candidate_total_less(a, b);
                     });
    double best_outlier = kInf;
    for (const Candidate & c : sorted) {
        if (c.metrics.outlier_ratio < best_outlier) {
            out.pareto.push_back(c);
            best_outlier = c.metrics.outlier_ratio;
        }
    }

    // Metadata.
    out.target_bits = cfg.target_bits;
    out.dim = dim;
    out.blocks = calibration.size();
    out.elements = elements;
    {
        std::vector<uint32_t> layer_ids, head_ids;
        for (const CalibrationBlock & b : calibration) {
            layer_ids.push_back(b.layer);
            head_ids.push_back(b.head);
        }
        std::sort(layer_ids.begin(), layer_ids.end());
        layer_ids.erase(std::unique(layer_ids.begin(), layer_ids.end()), layer_ids.end());
        std::sort(head_ids.begin(), head_ids.end());
        head_ids.erase(std::unique(head_ids.begin(), head_ids.end()), head_ids.end());
        out.layers = static_cast<uint32_t>(layer_ids.size());
        out.heads = static_cast<uint32_t>(head_ids.size());
    }

    out.status = KvRotStatus::Ok;
    out.reason = "OK";
    out.token = "OK";
    seal_result(out);
    return KvRotStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: serialization
// -----------------------------------------------------------------------------

KvRotStatus serialize_result(const CalibrationResult & result, std::string & text,
                             std::string & reason) {
    std::string body;
    build_body(result, body);
    const uint64_t checksum = fnv1a64(
        reinterpret_cast<const uint8_t *>(body.data()), body.size());
    const std::string sealed = body + "checksum=" + fmt_hex16(checksum) + "\n";
    text = sealed + "sha256=" + sha256_hex(sealed) + "\n";
    reason = "OK";
    return KvRotStatus::Ok;
}

KvRotStatus deserialize_result(const std::string & text, CalibrationResult & out,
                               std::string & reason) {
    out = CalibrationResult{};
    auto fail = [&](KvRotStatus s, const char * why) {
        reason = why;
        out.status = s;
        out.reason = why;
        out.token = kv_rot_status_token(s, why);
        return s;
    };

    std::vector<std::string> lines;
    {
        std::string cur;
        for (char c : text) {
            if (c == '\n') { lines.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
        if (!cur.empty()) lines.push_back(cur);
    }
    if (lines.size() < 4) return fail(KvRotStatus::Malformed, "malformed-serialization");
    if (lines.front() != "fmt=kv_rotation_calibrator") {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (lines[1] != "version=1") {
        return fail(KvRotStatus::UnsupportedVersion, "unsupported-version");
    }
    const std::string sha_line = lines.back();
    const std::string checksum_line = lines[lines.size() - 2];
    if (sha_line.compare(0, 7, "sha256=") != 0 ||
        checksum_line.compare(0, 9, "checksum=") != 0) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }

    std::string body;
    for (size_t i = 0; i + 2 < lines.size(); ++i) {
        body += lines[i];
        body += "\n";
    }
    uint64_t want_checksum = 0;
    if (!parse_hex_u64(checksum_line.substr(9), want_checksum)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (fnv1a64(reinterpret_cast<const uint8_t *>(body.data()), body.size()) !=
        want_checksum) {
        return fail(KvRotStatus::ChecksumMismatch, "checksum-mismatch");
    }
    const std::string sealed = body + checksum_line + "\n";
    const std::string want_digest = sha_line.substr(7);
    if (want_digest.size() != 64) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (sha256_hex(sealed) != want_digest) {
        return fail(KvRotStatus::DigestMismatch, "tamper-detected");
    }

    // Parse the verified body.
    std::map<std::string, std::string> scalars;
    std::map<std::string, Candidate> candidates;
    for (size_t i = 2; i + 2 < lines.size(); ++i) {
        const std::string & line = lines[i];
        if (line.compare(0, 10, "candidate=") == 0) {
            Candidate c;
            if (!parse_candidate_line(line, c)) {
                return fail(KvRotStatus::Malformed, "malformed-serialization");
            }
            const std::string role = line.substr(10, line.find('|') - 10);
            if (role != "best" && role != "min_error" && role != "identity" &&
                role != "random") {
                return fail(KvRotStatus::Malformed, "malformed-serialization");
            }
            if (candidates.count(role) != 0) {
                return fail(KvRotStatus::Malformed, "malformed-serialization");
            }
            candidates[role] = c;
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) {
            return fail(KvRotStatus::Malformed, "malformed-serialization");
        }
        scalars[line.substr(0, eq)] = line.substr(eq + 1);
    }
    static const char * kScalars[] = {
        "status", "reason", "token", "target_bits", "dim", "layers", "heads",
        "blocks", "elements", "candidates",
    };
    for (const char * key : kScalars) {
        if (scalars.count(key) == 0) {
            return fail(KvRotStatus::Malformed, "malformed-serialization");
        }
    }
    if (scalars.size() != sizeof(kScalars) / sizeof(kScalars[0])) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (candidates.size() != 4) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }

    int32_t raw_status = 0;
    if (!parse_i32(scalars["status"], raw_status) || !status_known(raw_status)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    out.status = static_cast<KvRotStatus>(raw_status);
    out.reason = scalars["reason"];
    out.token = scalars["token"];
    if (out.reason.empty() || out.reason.size() > 96) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    for (char c : out.reason) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == ':';
        if (!ok) return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (out.token != kv_rot_status_token(out.status, out.reason)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }

    uint32_t target_bits = 0;
    if (!parse_u32(scalars["target_bits"], target_bits) || target_bits > kMaxBits) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    out.target_bits = static_cast<uint8_t>(target_bits);
    if (!parse_u32(scalars["dim"], out.dim) || out.dim > kMaxDim) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (!parse_u32(scalars["layers"], out.layers)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (!parse_u32(scalars["heads"], out.heads)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (!parse_u64(scalars["blocks"], out.blocks)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    if (!parse_u64(scalars["elements"], out.elements)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    uint32_t candidate_count = 0;
    if (!parse_u32(scalars["candidates"], candidate_count)) {
        return fail(KvRotStatus::Malformed, "malformed-serialization");
    }
    out.candidates_evaluated = candidate_count;

    out.best = candidates["best"];
    out.min_error = candidates["min_error"];
    out.identity_control = candidates["identity"];
    out.random_control = candidates["random"];

    for (const auto & entry : candidates) {
        const Candidate & c = entry.second;
        if (c.spec.dim != 0 && c.spec.dim != out.dim) {
            return fail(KvRotStatus::Malformed, "malformed-serialization");
        }
        if (out.dim == 0 && c.spec.dim != 0) {
            return fail(KvRotStatus::Malformed, "malformed-serialization");
        }
    }
    if (out.dim > 0) {
        if (out.identity_control.spec.kind != TransformKind::Identity ||
            out.random_control.spec.kind != TransformKind::RandomOrthogonal) {
            return fail(KvRotStatus::Malformed, "malformed-serialization");
        }
        if (out.status == KvRotStatus::Ok && !out.best.metrics.measured) {
            return fail(KvRotStatus::Malformed, "malformed-serialization");
        }
    }
    out.checksum = want_checksum;
    out.digest = want_digest;
    reason = out.reason;
    return KvRotStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: receipt line
// -----------------------------------------------------------------------------

std::string receipt_line(const CalibrationResult & result) {
    char buf[512];
    const char * kind = result.best.spec.dim > 0
                            ? transform_kind_name(result.best.spec.kind)
                            : "none";
    const char * clip = result.best.spec.dim > 0
                            ? clip_mode_name(result.best.clip.mode)
                            : "none";
    std::snprintf(buf, sizeof buf,
                  "kvrot|%s|bits=%u|dim=%u|best=%s|clip=%s|err=%.6g|outlier=%.6g|"
                  "sat=%.6g|sha256=%.16s",
                  result.token.c_str(), static_cast<unsigned>(result.target_bits),
                  static_cast<unsigned>(result.dim), kind, clip,
                  result.best.metrics.rel_frobenius,
                  result.best.metrics.outlier_ratio,
                  result.best.metrics.saturation_ratio,
                  result.digest.empty() ? "-" : result.digest.c_str());
    return buf;
}

} // namespace kvrot
} // namespace cyber_llama
