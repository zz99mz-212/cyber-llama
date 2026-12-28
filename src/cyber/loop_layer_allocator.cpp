// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_layer_allocator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic per-layer adaptive loop allocation prototype (R362).
// See loop_layer_allocator.hpp for scope, guards and typed statuses.
// Classical CPU arithmetic only: no quantum algorithm or speedup claim.

#include "cyber_llama/loop_layer_allocator.hpp"
#include "cyber_llama/loop_allocator_runtime_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace loop_alloc {
namespace {

bool finite(double v) noexcept { return std::isfinite(v); }

double clampd(double v, double lo, double hi) noexcept {
    if (!(v > lo)) return lo; // also maps NaN to lo
    if (v > hi) return hi;
    return v;
}

int32_t clampi(int32_t v, int32_t lo, int32_t hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double norm_of(const double * v, int32_t n) noexcept {
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) sum += v[i] * v[i];
    return std::sqrt(sum);
}

double dot_of(const double * a, const double * b, int32_t n) noexcept {
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

double rms_of(const std::vector<double> & values) {
    double sum = 0.0;
    int32_t count = 0;
    for (double v : values) {
        if (!finite(v)) continue;
        sum += v * v;
        ++count;
    }
    if (count == 0) return kNotAvailable;
    return std::sqrt(sum / static_cast<double>(count));
}

double max_of(const std::vector<double> & values) {
    double best = 0.0;
    bool any = false;
    for (double v : values) {
        if (!finite(v)) continue;
        if (!any || v > best) best = v;
        any = true;
    }
    return any ? best : kNotAvailable;
}

double median_of(std::vector<double> values) {
    if (values.empty()) return kNotAvailable;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if ((n % 2u) == 1u) return values[n / 2u];
    return 0.5 * (values[n / 2u - 1u] + values[n / 2u]);
}

// Dense Gaussian elimination with partial pivoting: solve A X = B in place
// (row-major A n x n, B n x nrhs becomes X n x nrhs). Deterministic; returns
// false on singular/ill-conditioned pivot (never fabricates a solution).
bool solve_dense(int n, int nrhs, std::vector<double> & A, std::vector<double> & B) {
    if (n <= 0 || nrhs <= 0) return false;
    double scale = 0.0;
    for (double x : A) {
        if (!finite(x)) return false;
        scale = std::max(scale, std::fabs(x));
    }
    if (!(scale > 0.0)) return false;
    const double eps = 1e-11 * scale;
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double best = std::fabs(A[static_cast<size_t>(col * n + col)]);
        for (int r = col + 1; r < n; ++r) {
            const double v = std::fabs(A[static_cast<size_t>(r * n + col)]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (!(best > eps) || !finite(best)) return false;
        if (pivot != col) {
            for (int c = 0; c < n; ++c)
                std::swap(A[static_cast<size_t>(col * n + c)],
                          A[static_cast<size_t>(pivot * n + c)]);
            for (int c = 0; c < nrhs; ++c)
                std::swap(B[static_cast<size_t>(col * nrhs + c)],
                          B[static_cast<size_t>(pivot * nrhs + c)]);
        }
        const double piv = A[static_cast<size_t>(col * n + col)];
        for (int r = col + 1; r < n; ++r) {
            const double f = A[static_cast<size_t>(r * n + col)] / piv;
            if (f == 0.0) continue;
            for (int c = col; c < n; ++c)
                A[static_cast<size_t>(r * n + c)] -= f * A[static_cast<size_t>(col * n + c)];
            for (int c = 0; c < nrhs; ++c)
                B[static_cast<size_t>(r * nrhs + c)] -= f * B[static_cast<size_t>(col * nrhs + c)];
        }
    }
    for (int col = n - 1; col >= 0; --col) {
        const double piv = A[static_cast<size_t>(col * n + col)];
        for (int c = 0; c < nrhs; ++c) {
            double v = B[static_cast<size_t>(col * nrhs + c)];
            for (int k = col + 1; k < n; ++k)
                v -= A[static_cast<size_t>(col * n + k)] * B[static_cast<size_t>(k * nrhs + c)];
            v /= piv;
            if (!finite(v)) return false;
            B[static_cast<size_t>(col * nrhs + c)] = v;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Deterministic SHA-256 (FIPS 180-4, standalone).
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

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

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
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

std::string sha256_bytes(const void * data, size_t len) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t off = 0;
    while (off + 64u <= len) {
        sha256_compress(state, p + off);
        off += 64u;
    }
    uint8_t block[64];
    std::memset(block, 0, sizeof(block));
    const size_t rem = len - off;
    if (rem > 0u) std::memcpy(block, p + off, rem);
    block[rem] = 0x80u;
    if (rem >= 56u) {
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

// ---------------------------------------------------------------------------
// Canonical JSON helpers (deterministic key order and number formatting).
// ---------------------------------------------------------------------------

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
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
                    static const char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out += hex[(c >> 4) & 0x0fu];
                    out += hex[c & 0x0fu];
                } else {
                    out += ch;
                }
                break;
        }
    }
    return out;
}

std::string j_str(const std::string & s) { return "\"" + json_escape(s) + "\""; }

std::string j_num(double v) {
    if (!finite(v)) return "null";
    if (v == 0.0) return "0";
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(17) << v;
    std::string s = os.str();
    if (s == "-0") s = "0";
    return s;
}

std::string j_bool(bool b) { return b ? "true" : "false"; }

void append_kv(std::string & out, bool & first, const char * key, const std::string & val) {
    if (!first) out += ',';
    first = false;
    out += '"';
    out += key;
    out += "\":";
    out += val;
}

} // namespace

// ---------------------------------------------------------------------------
// Public constants and status/mode helpers.
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "classical CPU per-layer loop allocation; deterministic integer search; "
           "no quantum algorithm or speedup claim";
}

const char * scope_note() noexcept {
    return "prototype with synthetic fixtures; not a live-model accuracy claim; "
           "no production call path";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK:ok";
        case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataNonFinite: return "NODATA:non-finite";
        case Status::NoDataMissingLayer: return "NODATA:missing-layer";
        case Status::NoDataDegenerate: return "NODATA:degenerate-trace";
        case Status::NoDataUnconverged: return "NODATA:unconverged";
        case Status::NoDataOperatorError: return "NODATA:operator-error";
        case Status::RedDivergence: return "RED:divergence-detected";
        case Status::RedStalled: return "RED:non-contractive";
    }
    return "NODATA:invalid-config";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    const int32_t code = static_cast<int32_t>(status);
    return code <= -1 && code >= -7;
}

bool status_is_red(Status status) noexcept {
    return status == Status::RedDivergence || status == Status::RedStalled;
}

const char * mode_name(LayerMode mode) noexcept {
    switch (mode) {
        case LayerMode::Banach: return "banach";
        case LayerMode::Anchored: return "anchored";
        case LayerMode::Heun: return "heun-rk2";
        case LayerMode::Accelerated: return "accelerated";
        case LayerMode::Rk4Lite: return "rk4-lite";
    }
    return "banach";
}

int32_t mode_evaluations_per_pass(LayerMode mode) noexcept {
    switch (mode) {
        case LayerMode::Banach: return 1;
        case LayerMode::Anchored: return 1;
        case LayerMode::Heun: return 2;
        case LayerMode::Accelerated: return 1;
        case LayerMode::Rk4Lite: return 4;
    }
    return 1;
}

double mode_effective_contraction(LayerMode mode, double q) noexcept {
    if (!finite(q)) return kNotAvailable;
    switch (mode) {
        case LayerMode::Banach:
        case LayerMode::Anchored:
            return q;
        case LayerMode::Heun: {
            const double d = 1.0 - q;
            return q + 0.5 * d * d;
        }
        case LayerMode::Accelerated:
            return std::sqrt(std::max(q, 0.0));
        case LayerMode::Rk4Lite: {
            const double z = q - 1.0;
            const double z2 = z * z;
            const double z3 = z2 * z;
            const double z4 = z3 * z;
            return std::fabs(1.0 + z + 0.5 * z2 + z3 / 6.0 + z4 / 24.0);
        }
    }
    return q;
}

const char * mode_prediction_basis(LayerMode mode) noexcept {
    switch (mode) {
        case LayerMode::Banach: return "MODEL:residual-geometric-decay";
        case LayerMode::Anchored: return "MODEL:anchor-keeps-asymptotic-factor";
        case LayerMode::Heun: return "MODEL:heun-rk2-stability-polynomial";
        case LayerMode::Accelerated: return "MODEL:sqrt-contraction-momentum";
        case LayerMode::Rk4Lite: return "MODEL:rk4-stability-polynomial";
    }
    return "MODEL:none";
}

// ---------------------------------------------------------------------------
// Config validation.
// ---------------------------------------------------------------------------

AllocatorConfig default_config() { return AllocatorConfig{}; }

const char * config_reason(const AllocatorConfig & cfg) noexcept {
    if (cfg.total_budget < 0 || cfg.total_budget > kHardMaxBudget) return "NODATA:budget-range";
    if (cfg.min_depth < kMinDepth || cfg.max_depth > kMaxDepth) return "NODATA:depth-range";
    if (cfg.min_depth > cfg.max_depth) return "NODATA:depth-order";
    if (cfg.probe_samples < 2 || cfg.probe_samples > kHardMaxSamples) {
        return "NODATA:probe-samples-range";
    }
    if (cfg.reference_depth < 0 || cfg.reference_depth > kHardMaxSamples) {
        return "NODATA:reference-depth-range";
    }
    if (!finite(cfg.target_tol) || cfg.target_tol <= 0.0) return "NODATA:target-tol";
    if (!finite(cfg.divergence_limit) || cfg.divergence_limit <= 1.0) {
        return "NODATA:divergence-limit";
    }
    if (!finite(cfg.contraction_floor) || cfg.contraction_floor <= 0.0 ||
        cfg.contraction_floor >= 1.0) {
        return "NODATA:contraction-floor";
    }
    if (!finite(cfg.oscillatory_cosine) || cfg.oscillatory_cosine < -1.0 ||
        cfg.oscillatory_cosine > 1.0) {
        return "NODATA:oscillatory-cosine";
    }
    if (!finite(cfg.hysteresis_margin) || cfg.hysteresis_margin < 0.0 ||
        cfg.hysteresis_margin >= 1.0) {
        return "NODATA:hysteresis-margin";
    }
    for (int32_t d : cfg.previous_depths) {
        if (d < -1 || d > kMaxDepth) return "NODATA:previous-depth";
    }
    const int32_t obj = static_cast<int32_t>(cfg.proxy_objective);
    if (obj < 0 || obj > 3) return "NODATA:proxy-objective";
    if (!finite(cfg.residual_tie_weight) || cfg.residual_tie_weight < 0.0 ||
        cfg.residual_tie_weight > 1e3) {
        return "NODATA:residual-tie-weight";
    }
    if (!finite(cfg.convergence_tol_scale) || cfg.convergence_tol_scale <= 0.0 ||
        cfg.convergence_tol_scale > 1e6) {
        return "NODATA:convergence-tol-scale";
    }
    if (!finite(cfg.two_round_fraction) || cfg.two_round_fraction <= 0.0 ||
        cfg.two_round_fraction >= 1.0) {
        return "NODATA:two-round-fraction";
    }
    const int32_t fm = static_cast<int32_t>(cfg.forward_model);
    if (fm < 0 || fm > 11) return "NODATA:forward-model";
    return "OK";
}

bool config_valid(const AllocatorConfig & cfg) noexcept {
    return std::strcmp(config_reason(cfg), "OK") == 0;
}

// ---------------------------------------------------------------------------
// Per-layer estimation.
// ---------------------------------------------------------------------------

namespace {

// P2-A3 trajectory / oscillation-aware residual MODEL fits. All are deterministic
// classical CPU arithmetic over the bounded calibration residual trajectory.
// They predict the iterate h_d = h_0 + sum_{k<d} r_k relative to the finite
// reference depth by propagating the fitted residual recurrence and forming the
// exact suffix-sum distance (not a claim about a live model).
struct ARTrajectoryCurves {
    bool ok = false;
    int32_t order = 0;
    double score = 1e30;
    double aic_score = 1e30;
    double fit_err = 1e9;
    double fixed[kMaxDepth + 1] = {};
    double ref[kMaxDepth + 1] = {};
    double resid[kMaxDepth + 1] = {};
};

bool finish_ar_curves(const std::vector<std::vector<double>> & seq, int32_t dim,
                      int32_t ref_depth, double growth_limit,
                      ARTrajectoryCurves & out) {
    const int32_t H = static_cast<int32_t>(seq.size());
    if (dim <= 0 || H < kMaxDepth + 1 || H < ref_depth) return false;
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<std::vector<double>> prefix(static_cast<size_t>(kMaxDepth + 1),
                                            std::vector<double>(static_cast<size_t>(dim), 0.0));
    std::vector<double> s_ref(static_cast<size_t>(dim), 0.0);
    std::vector<double> s_inf(static_cast<size_t>(dim), 0.0);
    for (int32_t k = 0; k < H; ++k) {
        const auto & r = seq[static_cast<size_t>(k)];
        if (r.size() != static_cast<size_t>(dim)) return false;
        for (int32_t i = 0; i < dim; ++i) {
            if (!finite(r[static_cast<size_t>(i)])) return false;
        }
        const double rn = norm_of(r.data(), dim);
        if (!finite(rn)) return false;
        if (k >= out.order && rn > growth_limit) return false;
        if (k <= kMaxDepth) out.resid[k] = rn * inv_sqrt_dim;
        if (k < kMaxDepth) {
            for (int32_t i = 0; i < dim; ++i) {
                prefix[static_cast<size_t>(k + 1)][static_cast<size_t>(i)] =
                    prefix[static_cast<size_t>(k)][static_cast<size_t>(i)] + r[static_cast<size_t>(i)];
            }
        }
        if (k < ref_depth) {
            for (int32_t i = 0; i < dim; ++i)
                s_ref[static_cast<size_t>(i)] += r[static_cast<size_t>(i)];
        }
        for (int32_t i = 0; i < dim; ++i)
            s_inf[static_cast<size_t>(i)] += r[static_cast<size_t>(i)];
    }
    std::vector<double> diff(static_cast<size_t>(dim));
    for (int32_t d = 0; d <= kMaxDepth; ++d) {
        for (int32_t i = 0; i < dim; ++i) {
            const double p = prefix[static_cast<size_t>(d)][static_cast<size_t>(i)];
            diff[static_cast<size_t>(i)] =
                (d <= ref_depth) ? (s_ref[static_cast<size_t>(i)] - p)
                                 : (p - s_ref[static_cast<size_t>(i)]);
        }
        out.ref[d] = norm_of(diff.data(), dim) * inv_sqrt_dim;
        for (int32_t i = 0; i < dim; ++i) {
            diff[static_cast<size_t>(i)] =
                s_inf[static_cast<size_t>(i)] - prefix[static_cast<size_t>(d)][static_cast<size_t>(i)];
        }
        out.fixed[d] = norm_of(diff.data(), dim) * inv_sqrt_dim;
        if (!finite(out.ref[d]) || !finite(out.fixed[d]) ||
            !finite(out.resid[d]) || out.ref[d] < 0.0 || out.fixed[d] < 0.0 ||
            out.resid[d] < 0.0) {
            return false;
        }
    }
    out.ok = true;
    return true;
}

bool fit_vector_ar(const std::vector<std::vector<double>> & residuals, int32_t dim,
                   int32_t ref_depth, int32_t order, ARTrajectoryCurves & out,
                   double ridge_scale = 1.0) {
    out = ARTrajectoryCurves{};
    out.order = order;
    const int32_t nres = static_cast<int32_t>(residuals.size());
    if (order < 1 || order > 4 || dim <= 0 || nres < order + 2) return false;
    std::vector<double> G(static_cast<size_t>(order * order), 0.0);
    std::vector<double> rhs(static_cast<size_t>(order), 0.0);
    for (int32_t k = order; k < nres; ++k) {
        const auto & target = residuals[static_cast<size_t>(k)];
        for (int32_t i = 0; i < order; ++i) {
            const auto & vi = residuals[static_cast<size_t>(k - 1 - i)];
            rhs[static_cast<size_t>(i)] += dot_of(vi.data(), target.data(), dim);
            for (int32_t j = 0; j < order; ++j) {
                const auto & vj = residuals[static_cast<size_t>(k - 1 - j)];
                G[static_cast<size_t>(i * order + j)] += dot_of(vi.data(), vj.data(), dim);
            }
        }
    }
    double trace = 0.0;
    for (int32_t i = 0; i < order; ++i) trace += G[static_cast<size_t>(i * order + i)];
    const double ridge = ridge_scale * 1e-8 * (trace / static_cast<double>(order)) + 1e-12;
    for (int32_t i = 0; i < order; ++i) G[static_cast<size_t>(i * order + i)] += ridge;
    std::vector<double> B = rhs;
    if (!solve_dense(order, 1, G, B)) return false;
    std::vector<double> coeff(static_cast<size_t>(order));
    for (int32_t i = 0; i < order; ++i) {
        coeff[static_cast<size_t>(i)] = B[static_cast<size_t>(i)];
        if (!finite(coeff[static_cast<size_t>(i)])) return false;
    }
    // Pure multi-step propagation fit from the initial observed residuals:
    // used for order selection and for comparing against classical models.
    // Training fit only; never reported as a measurement.
    double mse_sum = 0.0;
    int32_t steps = 0;
    std::vector<std::vector<double>> fitseq(static_cast<size_t>(nres),
                                            std::vector<double>(static_cast<size_t>(dim), 0.0));
    for (int32_t k = 0; k < std::min(order, nres); ++k)
        fitseq[static_cast<size_t>(k)] = residuals[static_cast<size_t>(k)];
    for (int32_t k = order; k < nres; ++k) {
        auto & cur = fitseq[static_cast<size_t>(k)];
        for (int32_t j = 0; j < order; ++j) {
            const auto & vj = fitseq[static_cast<size_t>(k - 1 - j)];
            const double cj = coeff[static_cast<size_t>(j)];
            for (int32_t i = 0; i < dim; ++i) cur[static_cast<size_t>(i)] += cj * vj[static_cast<size_t>(i)];
        }
        double num = 0.0, den = 0.0;
        const auto & target = residuals[static_cast<size_t>(k)];
        for (int32_t i = 0; i < dim; ++i) {
            const double e = cur[static_cast<size_t>(i)] - target[static_cast<size_t>(i)];
            num += e * e;
            den += target[static_cast<size_t>(i)] * target[static_cast<size_t>(i)];
        }
        mse_sum += num / std::max(den, 1e-18 * static_cast<double>(dim));
        ++steps;
    }
    const double mse = steps > 0 ? mse_sum / static_cast<double>(steps) : 1e9;
    const int32_t maxk = std::min<int32_t>(kMaxDepth, nres - 1);
    double fit_rel_sum = 0.0;
    int32_t fit_cnt = 0;
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    for (int32_t d = 1; d <= maxk; ++d) {
        const double obs = norm_of(residuals[static_cast<size_t>(d)].data(), dim) * inv_sqrt_dim;
        const double pred_n = norm_of(fitseq[static_cast<size_t>(d)].data(), dim) * inv_sqrt_dim;
        const double rel = (pred_n - obs) / std::max(obs, 1e-12);
        fit_rel_sum += rel * rel;
        ++fit_cnt;
    }
    out.fit_err = fit_cnt > 0 ? std::sqrt(fit_rel_sum / static_cast<double>(fit_cnt)) : 1e9;

    // Error-curve sequence: exact observed residual prefix plus the fitted
    // recurrence forecast from the last observed residual vectors.
    const int32_t H = std::min<int32_t>(4096, std::max<int32_t>(ref_depth + 256, kMaxDepth + 1));
    std::vector<std::vector<double>> seq(static_cast<size_t>(H),
                                         std::vector<double>(static_cast<size_t>(dim), 0.0));
    double obs_peak = 0.0;
    for (int32_t k = 0; k < H; ++k) {
        if (k < nres) {
            seq[static_cast<size_t>(k)] = residuals[static_cast<size_t>(k)];
            obs_peak = std::max(obs_peak, norm_of(seq[static_cast<size_t>(k)].data(), dim));
        } else {
            for (int32_t j = 0; j < order; ++j) {
                const auto & vj = seq[static_cast<size_t>(k - 1 - j)];
                const double cj = coeff[static_cast<size_t>(j)];
                for (int32_t i = 0; i < dim; ++i)
                    seq[static_cast<size_t>(k)][static_cast<size_t>(i)] += cj * vj[static_cast<size_t>(i)];
            }
        }
    }
    const double growth_limit = std::max(obs_peak, 1e-12) * 1e4;
    if (!finish_ar_curves(seq, dim, ref_depth, growth_limit, out)) return false;
    const double nobs = static_cast<double>(steps * dim + 1);
    out.score = std::log(mse + 1e-18) + static_cast<double>(order) * std::log(nobs) / nobs;
    out.aic_score = std::log(mse + 1e-18) + 2.0 * static_cast<double>(order) / nobs;
    return true;
}

bool fit_element_ar2(const std::vector<std::vector<double>> & residuals, int32_t dim,
                     int32_t ref_depth, ARTrajectoryCurves & out) {
    out = ARTrajectoryCurves{};
    out.order = 2;
    const int32_t nres = static_cast<int32_t>(residuals.size());
    if (dim <= 0 || nres < 4) return false;
    std::vector<double> c1(static_cast<size_t>(dim), 0.0), c2(static_cast<size_t>(dim), 0.0);
    for (int32_t i = 0; i < dim; ++i) {
        double g00 = 0.0, g01 = 0.0, g11 = 0.0, r0 = 0.0, r1 = 0.0;
        for (int32_t k = 2; k < nres; ++k) {
            const double a = residuals[static_cast<size_t>(k - 1)][static_cast<size_t>(i)];
            const double b = residuals[static_cast<size_t>(k - 2)][static_cast<size_t>(i)];
            const double y = residuals[static_cast<size_t>(k)][static_cast<size_t>(i)];
            g00 += a * a; g01 += a * b; g11 += b * b;
            r0 += a * y; r1 += b * y;
        }
        const double ridge = 1e-8 * 0.5 * (g00 + g11) + 1e-12;
        g00 += ridge; g11 += ridge;
        const double det = g00 * g11 - g01 * g01;
        if (!finite(det) || !(std::fabs(det) > 1e-30)) return false;
        c1[static_cast<size_t>(i)] = (r0 * g11 - g01 * r1) / det;
        c2[static_cast<size_t>(i)] = (g00 * r1 - g01 * r0) / det;
        if (!finite(c1[static_cast<size_t>(i)]) || !finite(c2[static_cast<size_t>(i)])) return false;
    }
    // Pure multi-step fit error for model diagnostics / hybrid selection.
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<std::vector<double>> fitseq(static_cast<size_t>(nres),
                                            std::vector<double>(static_cast<size_t>(dim), 0.0));
    fitseq[0] = residuals[0];
    fitseq[1] = residuals[1];
    for (int32_t k = 2; k < nres; ++k) {
        for (int32_t i = 0; i < dim; ++i) {
            fitseq[static_cast<size_t>(k)][static_cast<size_t>(i)] =
                c1[static_cast<size_t>(i)] * fitseq[static_cast<size_t>(k - 1)][static_cast<size_t>(i)] +
                c2[static_cast<size_t>(i)] * fitseq[static_cast<size_t>(k - 2)][static_cast<size_t>(i)];
        }
    }
    const int32_t maxk = std::min<int32_t>(kMaxDepth, nres - 1);
    double fit_rel_sum = 0.0;
    int32_t fit_cnt = 0;
    for (int32_t d = 1; d <= maxk; ++d) {
        const double obs = norm_of(residuals[static_cast<size_t>(d)].data(), dim) * inv_sqrt_dim;
        const double pred_n = norm_of(fitseq[static_cast<size_t>(d)].data(), dim) * inv_sqrt_dim;
        const double rel = (pred_n - obs) / std::max(obs, 1e-12);
        fit_rel_sum += rel * rel;
        ++fit_cnt;
    }
    out.fit_err = fit_cnt > 0 ? std::sqrt(fit_rel_sum / static_cast<double>(fit_cnt)) : 1e9;

    const int32_t H = std::min<int32_t>(4096, std::max<int32_t>(ref_depth + 256, kMaxDepth + 1));
    std::vector<std::vector<double>> seq(static_cast<size_t>(H),
                                         std::vector<double>(static_cast<size_t>(dim), 0.0));
    double obs_peak = 0.0;
    for (int32_t k = 0; k < H; ++k) {
        if (k < nres) {
            seq[static_cast<size_t>(k)] = residuals[static_cast<size_t>(k)];
            obs_peak = std::max(obs_peak, norm_of(seq[static_cast<size_t>(k)].data(), dim));
        } else {
            const auto & a = seq[static_cast<size_t>(k - 1)];
            const auto & b = seq[static_cast<size_t>(k - 2)];
            for (int32_t i = 0; i < dim; ++i) {
                seq[static_cast<size_t>(k)][static_cast<size_t>(i)] =
                    c1[static_cast<size_t>(i)] * a[static_cast<size_t>(i)] +
                    c2[static_cast<size_t>(i)] * b[static_cast<size_t>(i)];
            }
        }
    }
    const double growth_limit = std::max(obs_peak, 1e-12) * 1e4;
    if (!finish_ar_curves(seq, dim, ref_depth, growth_limit, out)) return false;
    out.score = 0.0;
    return true;
}

} // namespace

LayerEstimate estimate_layer(const LayerProbe & probe, const AllocatorConfig & cfg) {
    LayerEstimate e;
    e.layer = probe.layer;
    e.mode = probe.mode;
    e.dim = probe.dim;
    int32_t ar_selected_order = 0;
    for (int32_t d = 0; d <= kMaxDepth; ++d) {
        e.forward_error_fixed[d] = kNotAvailable;
        e.forward_error_ref[d] = kNotAvailable;
        e.forward_residual[d] = kNotAvailable;
    }

    if (!config_valid(cfg)) {
        e.status = Status::NoDataInvalidConfig;
        e.basis = "invalid-config";
        return e;
    }
    if (probe.dim <= 0 || probe.dim > kHardMaxDim) {
        e.status = Status::NoDataInvalidConfig;
        e.basis = "invalid-dim";
        return e;
    }
    if (probe.h0 != nullptr && probe.h0_len != probe.dim) {
        e.status = Status::NoDataInvalidConfig;
        e.basis = "invalid-h0";
        return e;
    }

    const bool trace_ok = probe.trace_h != nullptr && probe.trace_f != nullptr &&
                          probe.trace_samples >= 2;
    const bool eval_ok = probe.eval != nullptr && probe.h0 != nullptr;
    if (!trace_ok && !eval_ok) {
        e.status = Status::NoDataMissingLayer;
        e.basis = "missing-trace-and-operator";
        return e;
    }

    const int32_t dim = probe.dim;
    std::vector<std::vector<double>> residuals;
    const int32_t sample_cap = std::min(cfg.probe_samples + 1, kHardMaxSamples);

    if (trace_ok) {
        const int32_t n = std::min(probe.trace_samples, sample_cap);
        residuals.reserve(static_cast<size_t>(n));
        for (int32_t k = 0; k < n; ++k) {
            std::vector<double> r(static_cast<size_t>(dim));
            const double * h = probe.trace_h + static_cast<size_t>(k) * dim;
            const double * f = probe.trace_f + static_cast<size_t>(k) * dim;
            for (int32_t i = 0; i < dim; ++i) {
                r[static_cast<size_t>(i)] = f[i] - h[i];
                if (!finite(r[static_cast<size_t>(i)])) {
                    e.status = Status::NoDataNonFinite;
                    e.basis = "trace-non-finite";
                    return e;
                }
            }
            residuals.push_back(std::move(r));
        }
        e.basis = "trace-residual-ratio";
    } else {
        std::vector<double> h(probe.h0, probe.h0 + dim);
        std::vector<double> out(static_cast<size_t>(dim));
        const int32_t n = std::min(cfg.probe_samples, kHardMaxSamples);
        residuals.reserve(static_cast<size_t>(n));
        for (int32_t k = 0; k < n; ++k) {
            const int32_t rc = probe.eval(h.data(), out.data(), dim, probe.ctx);
            ++e.probe_evaluations;
            if (rc != 0) {
                e.status = Status::NoDataOperatorError;
                e.basis = "operator-error";
                return e;
            }
            std::vector<double> r(static_cast<size_t>(dim));
            for (int32_t i = 0; i < dim; ++i) {
                if (!finite(out[static_cast<size_t>(i)])) {
                    e.status = Status::NoDataNonFinite;
                    e.basis = "operator-non-finite";
                    return e;
                }
                r[static_cast<size_t>(i)] = out[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
            }
            residuals.push_back(std::move(r));
            h = out;
        }
        e.basis = "operator-probe-residual-ratio";
    }

    e.samples_used = static_cast<int32_t>(residuals.size());
    if (residuals.size() < 2) {
        e.status = Status::NoDataDegenerate;
        e.basis += "-too-few-samples";
        return e;
    }

    std::vector<double> r_norms;
    r_norms.reserve(residuals.size());
    for (const auto & r : residuals) r_norms.push_back(norm_of(r.data(), dim));
    e.residual0 = r_norms.front();
    e.final_residual = r_norms.back();

    if (!(e.residual0 > 0.0)) {
        e.contraction = 0.0;
        e.spectral_radius = 0.0;
        e.conditioning = 1.0;
        e.oscillation = 0.0;
        e.sensitivity = 0.0;
        e.need = 0.0;
        e.nodata = false;
        e.status = Status::Ok;
        e.basis += "-zero-residual";
        return e;
    }

    std::vector<double> ratios;
    ratios.reserve(r_norms.size());
    for (size_t k = 0; k + 1u < r_norms.size(); ++k) {
        if (r_norms[k] > cfg.contraction_floor) {
            const double ratio = r_norms[k + 1u] / r_norms[k];
            if (finite(ratio)) ratios.push_back(clampd(ratio, 0.0, 2.0));
        }
    }
    if (ratios.empty()) {
        e.status = Status::NoDataDegenerate;
        e.basis += "-no-positive-residual-ratio";
        return e;
    }

    const double q = median_of(ratios);
    e.contraction = q;
    e.spectral_radius = q;
    e.diverging = (e.final_residual > cfg.divergence_limit * std::max(e.residual0, 1.0)) ||
                  (q > 1.05 && e.final_residual > e.residual0);
    e.red = e.diverging || q >= 1.0;

    // Conditioning proxy: dispersion of per-element residual decay rates.
    // Each element keeps its initial residual magnitude so bounded decay modes
    // can be summarised afterwards.
    struct ElementRate {
        double rate;
        double residual0;
    };
    std::vector<ElementRate> element_rates;
    for (int32_t i = 0; i < dim; ++i) {
        std::vector<double> ratios_i;
        for (size_t k = 0; k + 1u < residuals.size(); ++k) {
            const double a = std::fabs(residuals[k][static_cast<size_t>(i)]);
            const double b = std::fabs(residuals[k + 1u][static_cast<size_t>(i)]);
            if (a > cfg.contraction_floor) {
                const double ratio = b / a;
                if (finite(ratio)) ratios_i.push_back(clampd(ratio, 0.0, 2.0));
            }
        }
        if (!ratios_i.empty()) {
            element_rates.push_back(
                {clampd(median_of(ratios_i), cfg.contraction_floor, 2.0),
                 std::fabs(residuals[0][static_cast<size_t>(i)])});
        }
    }
    std::stable_sort(element_rates.begin(), element_rates.end(),
                     [](const ElementRate & a, const ElementRate & b) { return a.rate < b.rate; });
    double conditioning = 1.0;
    double slow_rate = q;
    if (element_rates.size() >= 2u) {
        const double lo = element_rates.front().rate;
        const double hi = element_rates.back().rate;
        conditioning = clampd(hi / std::max(lo, cfg.contraction_floor), 1.0, 1e6);
        slow_rate = hi;
    }
    e.conditioning = conditioning;
    // Slow-mode proxy: the slowest element decay rate dominates the long-run
    // residual of an ill-conditioned layer, while the median rate understates
    // it. Kept as a separate proxy from the median contraction estimate.
    e.spectral_radius = std::max(q, slow_rate);

    // Bounded decay modes: contiguous rate-sorted groups, each summarised by
    // its slowest rate and initial residual norm. This lets the allocation
    // error model separate a fast high-residual component from a slow
    // low-residual one instead of multiplying the total residual by the
    // slowest horizon.
    const int32_t n_rates = static_cast<int32_t>(element_rates.size());
    e.n_modes = std::min(kMaxDecayModes, n_rates);
    double mode_error_sq = 0.0;
    for (int32_t b = 0; b < e.n_modes; ++b) {
        const int32_t first = (b * n_rates) / e.n_modes;
        const int32_t last = ((b + 1) * n_rates) / e.n_modes;
        double rate = 0.0;
        double res_sq = 0.0;
        for (int32_t i = first; i < last; ++i) {
            rate = std::max(rate, element_rates[static_cast<size_t>(i)].rate);
            const double r = element_rates[static_cast<size_t>(i)].residual0;
            res_sq += r * r;
        }
        e.modes[b].rate = rate;
        e.modes[b].residual = std::sqrt(res_sq);
        const double horizon = 1.0 / std::max(1.0 - std::min(rate, 0.999999),
                                             cfg.contraction_floor);
        const double term = e.modes[b].residual * horizon;
        mode_error_sq += term * term;
    }
    if (e.n_modes > 0) {
        const double err_rms = std::sqrt(mode_error_sq / static_cast<double>(dim));
        const double r0_rms = e.residual0 / std::sqrt(static_cast<double>(dim));
        e.effective_horizon = err_rms / std::max(r0_rms, cfg.contraction_floor);
    }

    // ------------------------------------------------------------------
    // Phase-2 per-element forward-error MODEL curves (never measurements).
    // For each element rate r and initial residual r0_i the geometric model
    // gives residual r0_i * r^d, fixed-point distance r0_i/(1-r) * r^d and
    // finite-reference distance r0_i/(1-r) * |r^d - r^ref|. The reference
    // curve matches the task-error endpoint (which compares to the
    // reference_depth iterate), while the fixed-point curve is the
    // reference-free proxy. Computed only for non-RED layers.
    // ------------------------------------------------------------------
    e.forward_available = false;
    if (!e.red && !element_rates.empty()) {
        const int32_t ref_depth = std::max(0, cfg.reference_depth);
        const double inv_dim = 1.0 / static_cast<double>(dim);
        bool any_finite = true;
        for (int32_t d = 0; d <= kMaxDepth; ++d) {
            double fixed_sq = 0.0, ref_sq = 0.0, resid_sq = 0.0;
            for (const auto & er : element_rates) {
                const double r = clampd(er.rate, 0.0, 0.999999);
                const double floor = cfg.contraction_floor;
                const double amp = er.residual0 / std::max(1.0 - r, floor);
                const double rd = (d == 0) ? 1.0 : std::pow(r, static_cast<double>(d));
                const double rref =
                    (ref_depth == 0) ? 1.0 : std::pow(r, static_cast<double>(ref_depth));
                const double fixed_v = amp * rd;
                const double ref_v = amp * std::fabs(rd - rref);
                const double resid_v = er.residual0 * rd;
                if (!finite(fixed_v) || !finite(ref_v) || !finite(resid_v)) {
                    any_finite = false;
                    break;
                }
                fixed_sq += fixed_v * fixed_v;
                ref_sq += ref_v * ref_v;
                resid_sq += resid_v * resid_v;
            }
            if (!any_finite) break;
            e.forward_error_fixed[d] = std::sqrt(fixed_sq * inv_dim);
            e.forward_error_ref[d] = std::sqrt(ref_sq * inv_dim);
            e.forward_residual[d] = std::sqrt(resid_sq * inv_dim);
        }
        if (any_finite) {
            e.forward_available = true;

            // Phase-2b forward MODEL alternatives (override the Phase-2a
            // ElementAbs curves when selected). Model `ElementAbs` is default
            // and preserves the Phase-2a receipts/decisions exactly.
            const int32_t fmodel = static_cast<int32_t>(cfg.forward_model);
            if (fmodel != static_cast<int32_t>(ForwardModel::ElementAbs)) {
                const int32_t nres = static_cast<int32_t>(residuals.size());
                const bool hybrid_like =
                    fmodel == static_cast<int32_t>(ForwardModel::HybridFit) ||
                    fmodel == static_cast<int32_t>(ForwardModel::HybridDynamics);
                const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
                auto fit_err = [&](const double arr[9]) {
                    double acc = 0.0;
                    int32_t cnt = 0;
                    const int32_t maxk = std::min<int32_t>(kMaxDepth, nres - 1);
                    for (int32_t k = 1; k <= maxk; ++k) {
                        const double obs = r_norms[static_cast<size_t>(k)] * inv_sqrt_dim;
                        const double den = std::max(obs, cfg.contraction_floor);
                        const double d = (arr[k] - obs) / den;
                        acc += d * d;
                        ++cnt;
                    }
                    return cnt > 0 ? std::sqrt(acc / cnt) : 1e9;
                };
                auto copy_curves = [&](const double f[9], const double r[9],
                                       const double ra[9]) {
                    for (int32_t d = 0; d <= kMaxDepth; ++d) {
                        e.forward_error_fixed[d] = f[d];
                        e.forward_error_ref[d] = r[d];
                        e.forward_residual[d] = ra[d];
                    }
                };
                auto curves_finite = [&](const double f[9], const double r[9],
                                         const double ra[9]) {
                    for (int32_t d = 0; d <= kMaxDepth; ++d) {
                        if (!finite(f[d]) || !finite(r[d]) || !finite(ra[d])) return false;
                    }
                    return true;
                };

                // --- ElementSigned: signed per-element rates ---------------
                double fs[9], rs[9], ras[9];
                bool signed_ok = true;
                if (fmodel == static_cast<int32_t>(ForwardModel::ElementSigned) ||
                    hybrid_like) {
                    for (int32_t d = 0; d <= kMaxDepth; ++d) fs[d] = rs[d] = ras[d] = 0.0;
                    for (int32_t i = 0; i < dim; ++i) {
                        std::vector<double> ratios_i;
                        for (int32_t k = 0; k + 1 < nres; ++k) {
                            const double a = residuals[static_cast<size_t>(k)][static_cast<size_t>(i)];
                            const double b = residuals[static_cast<size_t>(k + 1)][static_cast<size_t>(i)];
                            if (std::fabs(a) > cfg.contraction_floor && finite(b)) {
                                const double ratio = b / a;
                                if (finite(ratio)) ratios_i.push_back(clampd(ratio, -2.0, 2.0));
                            }
                        }
                        double sr = 0.0;
                        if (!ratios_i.empty()) sr = median_of(ratios_i);
                        sr = clampd(sr, -0.999999, 0.999999);
                        const double r0 = std::fabs(residuals[0][static_cast<size_t>(i)]);
                        const double amp = r0 / std::max(std::fabs(1.0 - sr), cfg.contraction_floor);
                        const double rref =
                            (ref_depth == 0) ? 1.0 : std::pow(sr, static_cast<double>(ref_depth));
                        for (int32_t d = 0; d <= kMaxDepth; ++d) {
                            const double rd =
                                (d == 0) ? 1.0 : std::pow(sr, static_cast<double>(d));
                            const double fv = amp * std::fabs(rd);
                            const double rv = amp * std::fabs(rd - rref);
                            const double rav = r0 * std::fabs(rd);
                            if (!finite(fv) || !finite(rv) || !finite(rav)) signed_ok = false;
                            fs[d] += fv * fv;
                            rs[d] += rv * rv;
                            ras[d] += rav * rav;
                        }
                    }
                    if (signed_ok) {
                        for (int32_t d = 0; d <= kMaxDepth; ++d) {
                            fs[d] = std::sqrt(fs[d] * inv_dim);
                            rs[d] = std::sqrt(rs[d] * inv_dim);
                            ras[d] = std::sqrt(ras[d] * inv_dim);
                        }
                        signed_ok = curves_finite(fs, rs, ras);
                    }
                }
                double fit_signed = 1e9;
                if (signed_ok &&
                    (fmodel == static_cast<int32_t>(ForwardModel::ElementSigned) ||
                     hybrid_like)) {
                    fit_signed = fit_err(ras);
                }

                // --- VectorSpectral: residual norm ratio + mean cosine ------
                double fv[9], rv[9], rav[9];
                bool vector_ok = true;
                if (fmodel == static_cast<int32_t>(ForwardModel::VectorSpectral) ||
                    hybrid_like) {
                    std::vector<double> nratios;
                    for (int32_t k = 0; k + 1 < nres; ++k) {
                        if (r_norms[static_cast<size_t>(k)] > cfg.contraction_floor) {
                            const double ratio = r_norms[static_cast<size_t>(k + 1)] /
                                                 r_norms[static_cast<size_t>(k)];
                            if (finite(ratio)) nratios.push_back(clampd(ratio, 0.0, 2.0));
                        }
                    }
                    const double qn = nratios.empty()
                                          ? clampd(q, 0.0, 0.999999)
                                          : clampd(median_of(nratios), 0.0, 0.999999);
                    double cos_sum = 0.0;
                    int32_t cos_cnt = 0;
                    for (int32_t k = 0; k + 1 < nres; ++k) {
                        const double na = r_norms[static_cast<size_t>(k)];
                        const double nb = r_norms[static_cast<size_t>(k + 1)];
                        if (na > cfg.contraction_floor && nb > cfg.contraction_floor) {
                            const double c = dot_of(residuals[static_cast<size_t>(k)].data(),
                                                    residuals[static_cast<size_t>(k + 1)].data(),
                                                    dim) / (na * nb);
                            if (finite(c)) {
                                cos_sum += clampd(c, -1.0, 1.0);
                                ++cos_cnt;
                            }
                        }
                    }
                    const double mean_cos = cos_cnt > 0 ? cos_sum / cos_cnt : 1.0;
                    const double denom = std::sqrt(std::max(
                        1.0 + qn * qn - 2.0 * qn * mean_cos, cfg.contraction_floor));
                    const double theta = std::acos(clampd(mean_cos, -1.0, 1.0));
                    for (int32_t d = 0; d <= kMaxDepth; ++d) {
                        const double rd =
                            r_norms.front() * ((d == 0) ? 1.0 : std::pow(qn, static_cast<double>(d)));
                        const double base = (rd / denom) * inv_sqrt_dim;
                        fv[d] = base;
                        rav[d] = rd * inv_sqrt_dim;
                        const int32_t delta = ref_depth - d;
                        if (delta <= 0) {
                            rv[d] = 0.0;
                        } else {
                            const double qd = std::pow(qn, static_cast<double>(delta));
                            const double ang = static_cast<double>(delta) * theta;
                            const double fac = std::sqrt(std::max(
                                1.0 + qd * qd - 2.0 * qd * std::cos(ang), 0.0));
                            rv[d] = base * fac;
                        }
                    }
                    vector_ok = curves_finite(fv, rv, rav);
                }
                double fit_vector = 1e9;
                if (vector_ok &&
                    (fmodel == static_cast<int32_t>(ForwardModel::VectorSpectral) ||
                     hybrid_like)) {
                    fit_vector = fit_err(rav);
                }

                // --- KrylovOperator: fit local A from residual trajectory ----
                double fk[9], rk[9], rak[9];
                bool krylov_ok = false;
                if ((fmodel == static_cast<int32_t>(ForwardModel::KrylovOperator) ||
                     hybrid_like) &&
                    nres >= dim + 1 && dim <= 16) {
                    const int d = dim;
                    std::vector<double> M(static_cast<size_t>(d * d));
                    std::vector<double> B(static_cast<size_t>(d * d));
                    for (int j = 0; j < d; ++j) {
                        for (int l = 0; l < d; ++l)
                            M[static_cast<size_t>(j * d + l)] =
                                residuals[static_cast<size_t>(j)][static_cast<size_t>(l)];
                        for (int i = 0; i < d; ++i)
                            B[static_cast<size_t>(j * d + i)] =
                                residuals[static_cast<size_t>(j + 1)][static_cast<size_t>(i)];
                    }
                    if (solve_dense(d, d, M, B)) {
                        std::vector<double> Am(static_cast<size_t>(d * d));
                        std::vector<double> Inv(static_cast<size_t>(d * d), 0.0);
                        for (int i = 0; i < d; ++i) {
                            for (int l = 0; l < d; ++l) {
                                const double a_val = B[static_cast<size_t>(l * d + i)];
                                Am[static_cast<size_t>(i * d + l)] =
                                    a_val - (i == l ? 1.0 : 0.0);
                            }
                            Inv[static_cast<size_t>(i * d + i)] = 1.0;
                        }
                        if (solve_dense(d, d, Am, Inv)) {
                            // A[i][l] = B[l*d+i]; propagate r_ref = A^ref r0.
                            std::vector<double> base(static_cast<size_t>(d * d));
                            for (int i = 0; i < d; ++i)
                                for (int l = 0; l < d; ++l)
                                    base[static_cast<size_t>(i * d + l)] =
                                        B[static_cast<size_t>(l * d + i)];
                            std::vector<double> r0 = residuals[0];
                            std::vector<double> rref = r0;
                            int e_pow = ref_depth;
                            bool pow_ok = true;
                            double r0_norm = norm_of(r0.data(), d);
                            while (e_pow > 0 && pow_ok) {
                                std::vector<double> nb(static_cast<size_t>(d * d));
                                if (e_pow & 1) {
                                    std::vector<double> nv(static_cast<size_t>(d), 0.0);
                                    for (int i = 0; i < d; ++i) {
                                        double acc = 0.0;
                                        for (int l = 0; l < d; ++l)
                                            acc += base[static_cast<size_t>(i * d + l)] *
                                                   rref[static_cast<size_t>(l)];
                                        nv[static_cast<size_t>(i)] = acc;
                                    }
                                    bool nv_finite = true;
                                    for (int ii = 0; ii < d; ++ii)
                                        if (!finite(nv[static_cast<size_t>(ii)])) nv_finite = false;
                                    if (!nv_finite ||
                                        norm_of(nv.data(), d) > 1e6 * std::max(r0_norm, 1.0)) {
                                        pow_ok = false;
                                    } else {
                                        rref = nv;
                                    }
                                }
                                e_pow >>= 1;
                                if (e_pow > 0 && pow_ok) {
                                    for (int i = 0; i < d; ++i) {
                                        for (int l = 0; l < d; ++l) {
                                            double acc = 0.0;
                                            for (int m = 0; m < d; ++m)
                                                acc += base[static_cast<size_t>(i * d + m)] *
                                                       base[static_cast<size_t>(m * d + l)];
                                            nb[static_cast<size_t>(i * d + l)] = acc;
                                        }
                                    }
                                    bool ok_nb = true;
                                    for (double x : nb) {
                                        if (!finite(x) || std::fabs(x) > 1e6) {
                                            ok_nb = false;
                                            break;
                                        }
                                    }
                                    if (!ok_nb) pow_ok = false;
                                    else base.swap(nb);
                                }
                            }
                            if (pow_ok) {
                                krylov_ok = true;
                                for (int32_t depth = 0; depth <= kMaxDepth; ++depth) {
                                    std::vector<double> rd;
                                    if (depth < nres) {
                                        rd = residuals[static_cast<size_t>(depth)];
                                    } else {
                                        rd = residuals.back();
                                        for (int32_t s = nres - 1; s < depth; ++s) {
                                            std::vector<double> nv(static_cast<size_t>(d), 0.0);
                                            for (int i = 0; i < d; ++i) {
                                                double acc = 0.0;
                                                for (int l = 0; l < d; ++l)
                                                    acc += B[static_cast<size_t>(l * d + i)] *
                                                           rd[static_cast<size_t>(l)];
                                                nv[static_cast<size_t>(i)] = acc;
                                            }
                                            rd.swap(nv);
                                        }
                                    }
                                    std::vector<double> ird(static_cast<size_t>(d), 0.0);
                                    std::vector<double> iref(static_cast<size_t>(d), 0.0);
                                    for (int i = 0; i < d; ++i) {
                                        double a1 = 0.0, a2 = 0.0;
                                        for (int l = 0; l < d; ++l) {
                                            const double invl =
                                                Inv[static_cast<size_t>(i * d + l)];
                                            a1 += invl * rd[static_cast<size_t>(l)];
                                            a2 += invl * (rd[static_cast<size_t>(l)] -
                                                          rref[static_cast<size_t>(l)]);
                                        }
                                        ird[static_cast<size_t>(i)] = a1;
                                        iref[static_cast<size_t>(i)] = a2;
                                    }
                                    fk[depth] = norm_of(ird.data(), d) * inv_sqrt_dim;
                                    rk[depth] = norm_of(iref.data(), d) * inv_sqrt_dim;
                                    rak[depth] = norm_of(rd.data(), d) * inv_sqrt_dim;
                                }
                                krylov_ok = curves_finite(fk, rk, rak);
                            }
                        }
                    }
                }
                double fit_krylov = 1e9;
                if (krylov_ok) fit_krylov = fit_err(rak);

                // --- P2-A3/P2-A4 trajectory / oscillation-aware models -----
                ARTrajectoryCurves ar2, ar4, ar_adapt, ar_adapt_aic, ar_adapt_ridge, ar_elem;
                bool ar2_ok = false, ar4_ok = false, ar_adapt_ok = false;
                bool ar_adapt_aic_ok = false, ar_adapt_ridge_ok = false, ar_elem_ok = false;
                if (fmodel == static_cast<int32_t>(ForwardModel::DampedRotational) ||
                    fmodel == static_cast<int32_t>(ForwardModel::HybridDynamics)) {
                    ar2_ok = fit_vector_ar(residuals, dim, ref_depth, 2, ar2);
                }
                if (fmodel == static_cast<int32_t>(ForwardModel::MultiModeAR) ||
                    fmodel == static_cast<int32_t>(ForwardModel::HybridDynamics)) {
                    ar4_ok = fit_vector_ar(residuals, dim, ref_depth, 4, ar4);
                }
                if (fmodel == static_cast<int32_t>(ForwardModel::AdaptiveAR)) {
                    for (int32_t order = 1; order <= 4; ++order) {
                        ARTrajectoryCurves cand;
                        if (!fit_vector_ar(residuals, dim, ref_depth, order, cand)) continue;
                        if (!ar_adapt_ok || cand.score < ar_adapt.score - 1e-12) {
                            ar_adapt = cand;
                            ar_adapt_ok = true;
                        }
                    }
                }
                if (fmodel == static_cast<int32_t>(ForwardModel::AdaptiveARAIC)) {
                    for (int32_t order = 1; order <= 4; ++order) {
                        ARTrajectoryCurves cand;
                        if (!fit_vector_ar(residuals, dim, ref_depth, order, cand)) continue;
                        if (!ar_adapt_aic_ok || cand.aic_score < ar_adapt_aic.aic_score - 1e-12) {
                            ar_adapt_aic = cand;
                            ar_adapt_aic_ok = true;
                        }
                    }
                }
                if (fmodel == static_cast<int32_t>(ForwardModel::AdaptiveARRidge)) {
                    for (int32_t order = 1; order <= 4; ++order) {
                        ARTrajectoryCurves cand;
                        if (!fit_vector_ar(residuals, dim, ref_depth, order, cand, 1e3)) continue;
                        if (!ar_adapt_ridge_ok || cand.score < ar_adapt_ridge.score - 1e-12) {
                            ar_adapt_ridge = cand;
                            ar_adapt_ridge_ok = true;
                        }
                    }
                }
                if (fmodel == static_cast<int32_t>(ForwardModel::ElementAR2)) {
                    ar_elem_ok = fit_element_ar2(residuals, dim, ref_depth, ar_elem);
                }
                auto copy_ar = [&](const ARTrajectoryCurves & c) {
                    copy_curves(c.fixed, c.ref, c.resid);
                };
                const double fit_ar2 = ar2_ok ? ar2.fit_err : 1e9;
                const double fit_ar4 = ar4_ok ? ar4.fit_err : 1e9;

                // --- select model -------------------------------------------
                bool selected = false;
                if (fmodel == static_cast<int32_t>(ForwardModel::ElementSigned)) {
                    if (signed_ok) {
                        copy_curves(fs, rs, ras);
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::VectorSpectral)) {
                    if (vector_ok) {
                        copy_curves(fv, rv, rav);
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::KrylovOperator)) {
                    if (krylov_ok) {
                        copy_curves(fk, rk, rak);
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::DampedRotational)) {
                    if (ar2_ok) {
                        copy_ar(ar2);
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::MultiModeAR)) {
                    if (ar4_ok) {
                        copy_ar(ar4);
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::AdaptiveAR)) {
                    if (ar_adapt_ok) {
                        copy_ar(ar_adapt);
                        ar_selected_order = ar_adapt.order;
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::AdaptiveARAIC)) {
                    if (ar_adapt_aic_ok) {
                        copy_ar(ar_adapt_aic);
                        ar_selected_order = ar_adapt_aic.order;
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::AdaptiveARRidge)) {
                    if (ar_adapt_ridge_ok) {
                        copy_ar(ar_adapt_ridge);
                        ar_selected_order = ar_adapt_ridge.order;
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::ElementAR2)) {
                    if (ar_elem_ok) {
                        copy_ar(ar_elem);
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::HybridFit)) {
                    double best_fit = 1e9;
                    int best_model = -1;
                    if (signed_ok && fit_signed < best_fit) {
                        best_fit = fit_signed;
                        best_model = 1;
                    }
                    if (vector_ok && fit_vector < best_fit) {
                        best_fit = fit_vector;
                        best_model = 2;
                    }
                    if (krylov_ok && fit_krylov < best_fit) {
                        best_fit = fit_krylov;
                        best_model = 3;
                    }
                    if (best_model == 1) {
                        copy_curves(fs, rs, ras);
                        selected = true;
                    } else if (best_model == 2) {
                        copy_curves(fv, rv, rav);
                        selected = true;
                    } else if (best_model == 3) {
                        copy_curves(fk, rk, rak);
                        selected = true;
                    }
                } else if (fmodel == static_cast<int32_t>(ForwardModel::HybridDynamics)) {
                    double best_fit = 1e9;
                    int best_model = -1;
                    if (signed_ok && fit_signed < best_fit) {
                        best_fit = fit_signed;
                        best_model = 1;
                    }
                    if (vector_ok && fit_vector < best_fit) {
                        best_fit = fit_vector;
                        best_model = 2;
                    }
                    if (krylov_ok && fit_krylov < best_fit) {
                        best_fit = fit_krylov;
                        best_model = 3;
                    }
                    if (ar2_ok && fit_ar2 < best_fit) {
                        best_fit = fit_ar2;
                        best_model = 4;
                    }
                    if (ar4_ok && fit_ar4 < best_fit) {
                        best_fit = fit_ar4;
                        best_model = 5;
                    }
                    if (best_model == 1) {
                        copy_curves(fs, rs, ras);
                        selected = true;
                    } else if (best_model == 2) {
                        copy_curves(fv, rv, rav);
                        selected = true;
                    } else if (best_model == 3) {
                        copy_curves(fk, rk, rak);
                        selected = true;
                    } else if (best_model == 4) {
                        copy_ar(ar2);
                        ar_selected_order = 2;
                        selected = true;
                    } else if (best_model == 5) {
                        copy_ar(ar4);
                        ar_selected_order = 4;
                        selected = true;
                    }
                }
                if (!selected) e.forward_available = false;
            }

            // Within-layer holdout calibration: fit element rates on the
            // first half of consecutive residual ratios, predict the last
            // observed residual, and compare with the held-out observation.
            // Clipped multiplicative correction [0.25, 4.0]; affine probes
            // yield ~1.0 (parity), misspecified nonlinear probes can move it.
            e.forward_calibration = 1.0;
            const int32_t n = static_cast<int32_t>(residuals.size());
            const int32_t n_ratios = n - 1;
            if (n >= 4 && n_ratios >= 2) {
                const int32_t half = std::max(1, n_ratios / 2);
                double pred_sq = 0.0;
                bool cal_ok = true;
                for (int32_t i = 0; i < dim; ++i) {
                    std::vector<double> ratios_i;
                    ratios_i.reserve(static_cast<size_t>(half));
                    for (int32_t k = 0; k < half; ++k) {
                        const double a = std::fabs(residuals[static_cast<size_t>(k)][static_cast<size_t>(i)]);
                        const double b = std::fabs(residuals[static_cast<size_t>(k + 1)][static_cast<size_t>(i)]);
                        if (a > cfg.contraction_floor) {
                            const double ratio = b / a;
                            if (finite(ratio)) ratios_i.push_back(clampd(ratio, 0.0, 2.0));
                        }
                    }
                    double r = 0.0;
                    if (!ratios_i.empty()) {
                        r = clampd(median_of(ratios_i), 0.0, 0.999999);
                    }
                    const double rpow = (n - 1 == 0)
                                            ? 1.0
                                            : std::pow(r, static_cast<double>(n - 1));
                    const double v = std::fabs(residuals[0][static_cast<size_t>(i)]) * rpow;
                    if (!finite(v)) {
                        cal_ok = false;
                        break;
                    }
                    pred_sq += v * v;
                }
                const double obs = r_norms.back();
                const double pred = cal_ok ? std::sqrt(pred_sq) : kNotAvailable;
                if (cal_ok && finite(pred) && pred > cfg.contraction_floor && finite(obs)) {
                    e.forward_calibration = clampd(obs / pred, 0.25, 4.0);
                }
            }
            if (cfg.use_calibrated_forward) {
                const double c = e.forward_calibration;
                for (int32_t d = 0; d <= kMaxDepth; ++d) {
                    if (finite(e.forward_error_fixed[d])) e.forward_error_fixed[d] *= c;
                    if (finite(e.forward_error_ref[d])) e.forward_error_ref[d] *= c;
                    if (finite(e.forward_residual[d])) e.forward_residual[d] *= c;
                }
            }
        }
    }

    // Oscillation: mean cosine alignment of consecutive residual vectors.
    double cos_sum = 0.0;
    int32_t cos_count = 0;
    for (size_t k = 0; k + 1u < residuals.size(); ++k) {
        const double na = r_norms[k];
        const double nb = r_norms[k + 1u];
        if (na > cfg.contraction_floor && nb > cfg.contraction_floor) {
            const double c = dot_of(residuals[k].data(), residuals[k + 1u].data(), dim) / (na * nb);
            if (finite(c)) {
                cos_sum += clampd(c, -1.0, 1.0);
                ++cos_count;
            }
        }
    }
    const double mean_cos = cos_count > 0 ? cos_sum / static_cast<double>(cos_count) : 1.0;
    e.oscillation = clampd(0.5 * (1.0 - mean_cos), 0.0, 1.0);
    e.oscillatory = mean_cos < cfg.oscillatory_cosine;
    if (e.oscillatory) e.basis += "-oscillatory";
    if (e.forward_available) {
        const int32_t fm_basis = static_cast<int32_t>(cfg.forward_model);
        if (fm_basis == static_cast<int32_t>(ForwardModel::DampedRotational)) e.basis += "-damped-ar2";
        else if (fm_basis == static_cast<int32_t>(ForwardModel::MultiModeAR)) e.basis += "-ar4";
        else if (fm_basis == static_cast<int32_t>(ForwardModel::AdaptiveAR)) {
            e.basis += "-ar-adaptive-p";
            e.basis += std::to_string(ar_selected_order);
        } else if (fm_basis == static_cast<int32_t>(ForwardModel::AdaptiveARAIC)) {
            e.basis += "-ar-adaptive-aic-p";
            e.basis += std::to_string(ar_selected_order);
        } else if (fm_basis == static_cast<int32_t>(ForwardModel::AdaptiveARRidge)) {
            e.basis += "-ar-adaptive-ridge-p";
            e.basis += std::to_string(ar_selected_order);
        } else if (fm_basis == static_cast<int32_t>(ForwardModel::ElementAR2)) e.basis += "-element-ar2";
        else if (fm_basis == static_cast<int32_t>(ForwardModel::HybridDynamics)) {
            if (ar_selected_order > 0) {
                e.basis += (ar_selected_order == 2) ? "-hybrid-dynamics-ar2"
                                                    : "-hybrid-dynamics-ar4";
            } else {
                e.basis += "-hybrid-dynamics-classical";
            }
        }
    }

    const double q_safe = clampd(q, cfg.contraction_floor, 0.999999);
    e.sensitivity = e.red ? 0.0 : e.residual0 * (-std::log(q_safe)) * q_safe;
    const double horizon = e.red ? 1e6 : 1.0 / std::max(1.0 - q, cfg.contraction_floor);
    e.need = std::min(1e12, e.residual0 * horizon * (1.0 + e.oscillation) *
                                 (1.0 + 0.5 * std::log1p(conditioning - 1.0)));

    e.nodata = false;
    if (e.diverging) {
        e.status = Status::RedDivergence;
    } else if (q >= 1.0) {
        e.status = Status::RedStalled;
    } else {
        e.status = Status::Ok;
    }
    return e;
}

// ---------------------------------------------------------------------------
// Allocation internals.
// ---------------------------------------------------------------------------

namespace {

// MODEL prediction only. The allocation contraction uses the slow-mode proxy
// when it is contractive: an ill-conditioned layer's long-run residual follows
// its slowest mode, not the median decay.
double allocation_q(const LayerEstimate & e) {
    double q = e.contraction;
    if (finite(e.spectral_radius) && e.spectral_radius > q && e.spectral_radius < 1.0) {
        q = e.spectral_radius;
    }
    if (e.red) q = std::max(q, 0.999999);
    return clampd(q, 0.0, 0.999999);
}

// Residual after `depth` passes of the layer's mode (MODEL, not measurement).
double predicted_residual(const LayerEstimate & e, int32_t depth) {
    if (e.nodata || !finite(e.residual0)) return kNotAvailable;
    if (depth <= 0) return e.residual0;
    if (e.residual0 == 0.0) return 0.0;
    if (!finite(e.contraction)) return kNotAvailable;
    const double q = allocation_q(e);
    const double qe = mode_effective_contraction(e.mode, q);
    if (!finite(qe)) return kNotAvailable;
    return e.residual0 * std::pow(clampd(qe, 0.0, 0.999999), static_cast<double>(depth));
}

// Steady-state error proxy (RMS over elements): per-mode residual / (1 - mode
// factor), summed in quadrature. This is the quantity the task error measures,
// so the adaptive objective minimises its square rather than the raw residual
// (which under-weights slow layers). Oscillatory layers use the residual norm
// directly because a rotating error is not amplified by 1/(1-q).
double predicted_error(const LayerEstimate & e, int32_t depth) {
    const double r = predicted_residual(e, depth);
    if (!finite(r)) return kNotAvailable;
    const double dim = static_cast<double>(std::max(1, e.dim));
    if (e.red || e.oscillatory || e.n_modes <= 0) {
        return r / std::sqrt(dim);
    }
    double sum_sq = 0.0;
    for (int32_t b = 0; b < e.n_modes; ++b) {
        const double qb = clampd(e.modes[b].rate, 0.0, 0.999999);
        const double qe = clampd(mode_effective_contraction(e.mode, qb), 0.0, 0.999999);
        const double horizon = std::min(1.0 / std::max(1.0 - qe, 1e-6), 1e6);
        const double term = e.modes[b].residual * std::pow(qe, static_cast<double>(depth)) *
                            horizon;
        sum_sq += term * term;
    }
    return std::sqrt(sum_sq / dim);
}

double forward_at(const double * arr, int32_t depth) {
    if (depth < 0 || depth > kMaxDepth) return kNotAvailable;
    return arr[depth];
}

// Squared-objective conversion helper: legacy objective is the coarse
// aggregate predicted_error; Phase-2 objectives use the per-element forward
// error curves (fixed-point or finite-reference) with an optional residual
// tie-break term. Returns an RMS-like error whose square is the DP objective.
double allocation_error(const LayerEstimate & e, int32_t depth, const AllocatorConfig & cfg) {
    if (cfg.proxy_objective == ProxyObjective::LegacyAggregate || !e.forward_available) {
        return predicted_error(e, depth);
    }
    const double fixed = forward_at(e.forward_error_fixed, depth);
    const double ref = forward_at(e.forward_error_ref, depth);
    if (!finite(fixed) || !finite(ref)) return predicted_error(e, depth);
    if (cfg.proxy_objective == ProxyObjective::ForwardFixedPoint) return fixed;
    if (cfg.proxy_objective == ProxyObjective::ForwardReference) return ref;
    const double resid = forward_at(e.forward_residual, depth);
    if (!finite(resid)) return ref;
    const double w = cfg.residual_tie_weight;
    return std::sqrt(ref * ref + w * resid * resid);
}

// Per-layer convergence cap: the first depth in [current, max_depth] where the
// model residual <= target_tol or the model finite-reference error <=
// target_tol * convergence_tol_scale. No further passes are allocated above
// that depth unless budget must be spent elsewhere (which is not a reason to
// overshoot this layer).
int32_t convergence_cap(const LayerEstimate & e, int32_t current_depth,
                        const AllocatorConfig & cfg) {
    int32_t cap = cfg.max_depth;
    if (current_depth >= cap) return cap;
    const double tol_r = cfg.target_tol;
    const double tol_e = cfg.target_tol * cfg.convergence_tol_scale;
    for (int32_t d = std::max(0, current_depth); d <= cfg.max_depth; ++d) {
        double r = kNotAvailable;
        double er = kNotAvailable;
        if (e.forward_available) {
            r = forward_at(e.forward_residual, d);
            er = forward_at(e.forward_error_ref, d);
        } else {
            const double pr = predicted_residual(e, d);
            const double dim = static_cast<double>(std::max(1, e.dim));
            r = finite(pr) ? pr / std::sqrt(dim) : kNotAvailable;
            er = predicted_error(e, d);
        }
        const bool hit_r = finite(r) && r <= tol_r;
        const bool hit_e = finite(er) && er <= tol_e;
        if (hit_r || hit_e) {
            cap = d;
            break;
        }
    }
    return cap;
}

std::string adaptive_strategy_name(const AllocatorConfig & cfg) {
    std::string name;
    switch (cfg.proxy_objective) {
        case ProxyObjective::LegacyAggregate:
            name = "adaptive-dp-aggregate-error";
            break;
        case ProxyObjective::ForwardFixedPoint:
            if (cfg.convergence_gate) name = "adaptive-dp-forward-fixedpoint-gate";
            else if (cfg.use_calibrated_forward) name = "adaptive-dp-forward-fixedpoint-calibrated";
            else name = "adaptive-dp-forward-fixedpoint";
            break;
        case ProxyObjective::ForwardReference:
            if (cfg.convergence_gate) name = "adaptive-dp-forward-reference-gate";
            else if (cfg.use_calibrated_forward) name = "adaptive-dp-forward-reference-calibrated";
            else name = "adaptive-dp-forward-reference";
            break;
        case ProxyObjective::ForwardReferenceResidualTie:
            if (cfg.convergence_gate) name = "adaptive-dp-forward-reference-residual-tie-gate";
            else if (cfg.use_calibrated_forward) name = "adaptive-dp-forward-reference-residual-tie-calibrated";
            else name = "adaptive-dp-forward-reference-residual-tie";
            break;
    }
    switch (cfg.forward_model) {
        case ForwardModel::ElementAbs: break;
        case ForwardModel::ElementSigned: name += "-signed"; break;
        case ForwardModel::VectorSpectral: name += "-vector"; break;
        case ForwardModel::KrylovOperator: name += "-krylov"; break;
        case ForwardModel::HybridFit: name += "-hybrid"; break;
        case ForwardModel::DampedRotational: name += "-damped-ar2"; break;
        case ForwardModel::MultiModeAR: name += "-ar4"; break;
        case ForwardModel::AdaptiveAR: name += "-ar-adaptive"; break;
        case ForwardModel::AdaptiveARAIC: name += "-ar-adaptive-aic"; break;
        case ForwardModel::AdaptiveARRidge: name += "-ar-adaptive-ridge"; break;
        case ForwardModel::ElementAR2: name += "-element-ar2"; break;
        case ForwardModel::HybridDynamics: name += "-hybrid-dynamics"; break;
    }
    return name;
}

Plan base_plan(const std::vector<LayerEstimate> & estimates,
               const AllocatorConfig & cfg,
               const char * strategy) {
    Plan p;
    p.strategy = strategy;
    p.total_budget = cfg.total_budget;
    p.evidence_label = cfg.evidence_label;
    p.n_layers = static_cast<int32_t>(estimates.size());
    p.estimates = estimates;
    p.layers.reserve(estimates.size());
    for (const auto & e : estimates) {
        LayerAllocation a;
        a.layer = e.layer;
        a.mode = e.mode;
        a.predicted_residual = e.residual0;
        if (e.nodata) {
            a.status = e.status;
            ++p.nodata_layers;
        } else if (e.red) {
            a.status = e.status;
            ++p.red_layers;
        } else {
            a.status = Status::Ok;
        }
        p.layers.push_back(a);
    }
    return p;
}

void refresh_prediction(Plan & p) {
    for (size_t i = 0; i < p.layers.size(); ++i) {
        p.layers[i].predicted_residual = predicted_residual(p.estimates[i], p.layers[i].depth);
    }
}

// Reserve min_depth for every layer in order while the budget allows.
// Returns false when at least one layer could not be served.
bool assign_min_depths(Plan & p, const AllocatorConfig & cfg) {
    int64_t remaining = cfg.total_budget;
    bool shortfall = false;
    int64_t total_min = 0;
    for (const auto & a : p.layers) {
        total_min += static_cast<int64_t>(cfg.min_depth) * mode_evaluations_per_pass(a.mode);
    }
    if (total_min > cfg.total_budget && !cfg.enable_fallback) {
        for (auto & a : p.layers) {
            a.depth = 0;
            a.evals = 0;
            a.status = Status::NoDataBudgetExhausted;
        }
        p.used_budget = 0;
        p.status = Status::NoDataBudgetExhausted;
        return false;
    }
    for (auto & a : p.layers) {
        const int32_t cost = mode_evaluations_per_pass(a.mode);
        const int64_t min_cost = static_cast<int64_t>(cfg.min_depth) * cost;
        if (remaining >= min_cost) {
            a.depth = cfg.min_depth;
            a.evals = static_cast<int32_t>(min_cost);
            remaining -= min_cost;
        } else {
            a.depth = 0;
            a.evals = 0;
            a.status = Status::NoDataBudgetExhausted;
            shortfall = true;
        }
    }
    p.used_budget = cfg.total_budget - static_cast<int32_t>(remaining);
    for (size_t i = 0; i < p.layers.size(); ++i) {
        LayerAllocation & a = p.layers[i];
        if (a.depth > 0 && a.status == Status::Ok &&
            (p.estimates[i].nodata || (p.estimates[i].red && !cfg.allow_red_layers))) {
            a.status = p.estimates[i].status;
        }
    }
    if (shortfall) p.status = Status::NoDataBudgetExhausted;
    return !shortfall;
}

// Deterministic exact DP over integer per-layer depths: minimise the sum of
// squared predicted task errors subject to the remaining evaluation budget.
// NODATA layers stay at their fallback depth; RED layers are fixed at min
// depth unless allow_red_layers (their flat prediction then rarely wins).
// Hysteresis adds a one-shot penalty when a layer's depth differs from
// previous_depths, so small gains do not churn the allocation between rounds.
void dp_upgrade(Plan & p, const AllocatorConfig & cfg,
                const std::vector<int32_t> * depth_caps = nullptr) {
    const size_t n = p.layers.size();
    std::vector<int32_t> cost(n, 1);
    std::vector<int32_t> max_extra(n, 0);
    std::vector<double> base_err2(n, 0.0);
    std::vector<double> hyst(n, 0.0);
    int64_t max_extra_cost = 0;
    const bool have_prev = cfg.previous_depths.size() == n;

    for (size_t i = 0; i < n; ++i) {
        cost[i] = mode_evaluations_per_pass(p.layers[i].mode);
        const LayerEstimate & e = p.estimates[i];
        if (p.layers[i].depth <= 0 || e.nodata) continue;
        if (e.red && !cfg.allow_red_layers) continue;
        int32_t cap_depth = cfg.max_depth;
        if (depth_caps != nullptr && i < depth_caps->size()) {
            cap_depth = clampi((*depth_caps)[i], p.layers[i].depth, cfg.max_depth);
        } else if (cfg.convergence_gate) {
            cap_depth = convergence_cap(e, p.layers[i].depth, cfg);
        }
        max_extra[i] = std::max(0, cap_depth - p.layers[i].depth);
        const double err = allocation_error(e, p.layers[i].depth, cfg);
        base_err2[i] = finite(err) ? err * err : 0.0;
        if (have_prev && cfg.previous_depths[i] >= 0) {
            hyst[i] = cfg.hysteresis_margin * base_err2[i];
        }
        max_extra_cost += static_cast<int64_t>(max_extra[i]) * cost[i];
    }

    const int64_t remaining = static_cast<int64_t>(cfg.total_budget) - p.used_budget;
    if (remaining <= 0 || max_extra_cost <= 0) return;
    const int32_t cap = static_cast<int32_t>(std::min<int64_t>(remaining, max_extra_cost));
    const size_t width = static_cast<size_t>(cap) + 1u;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dp(width, inf);
    std::vector<double> next(width, inf);
    std::vector<uint8_t> choice(n * width, 0);
    dp[0] = 0.0;

    for (size_t i = 0; i < n; ++i) {
        if (max_extra[i] <= 0) continue;
        std::fill(next.begin(), next.end(), inf);
        const double base = base_err2[i];
        for (int32_t b = 0; b <= cap; ++b) {
            const double cur = dp[static_cast<size_t>(b)];
            if (!(cur < inf)) continue;
            for (int32_t k = 0; k <= max_extra[i]; ++k) {
                const int64_t nc = static_cast<int64_t>(b) + static_cast<int64_t>(k) * cost[i];
                if (nc > cap) break;
                const double err =
                    allocation_error(p.estimates[i], p.layers[i].depth + k, cfg);
                const double err2 = finite(err) ? err * err : base;
                double val = cur + (err2 - base);
                if (have_prev && cfg.previous_depths[i] >= 0 &&
                    p.layers[i].depth + k != cfg.previous_depths[i]) {
                    val += hyst[i];
                }
                const size_t idx = static_cast<size_t>(nc);
                if (val < next[idx] - 1e-15) {
                    next[idx] = val;
                    choice[i * width + idx] = static_cast<uint8_t>(k);
                }
            }
        }
        dp.swap(next);
    }

    int32_t best_b = 0;
    for (int32_t b = 1; b <= cap; ++b) {
        if (dp[static_cast<size_t>(b)] < dp[static_cast<size_t>(best_b)] - 1e-15) {
            best_b = b;
        }
    }
    for (size_t ii = n; ii-- > 0;) {
        if (max_extra[ii] <= 0) continue;
        const uint8_t k = choice[ii * width + static_cast<size_t>(best_b)];
        p.layers[ii].depth += static_cast<int32_t>(k);
        best_b -= static_cast<int32_t>(k) * cost[ii];
    }
    p.used_budget = 0;
    for (auto & a : p.layers) {
        a.evals = a.depth * mode_evaluations_per_pass(a.mode);
        p.used_budget += a.evals;
    }
}

void finalize_plan_status(Plan & p, const AllocatorConfig & cfg) {
    bool red_div = false;
    bool red_stall = false;
    bool budget = false;
    bool nonfinite = false;
    bool missing = false;
    bool degenerate = false;
    bool operator_error = false;
    bool unconverged = false;
    for (const auto & a : p.layers) {
        switch (a.status) {
            case Status::RedDivergence: red_div = true; break;
            case Status::RedStalled: red_stall = true; break;
            case Status::NoDataBudgetExhausted: budget = true; break;
            case Status::NoDataNonFinite: nonfinite = true; break;
            case Status::NoDataMissingLayer: missing = true; break;
            case Status::NoDataDegenerate: degenerate = true; break;
            case Status::NoDataOperatorError: operator_error = true; break;
            case Status::NoDataUnconverged: unconverged = true; break;
            case Status::Ok: break;
            case Status::NoDataInvalidConfig: break;
        }
    }
    (void)cfg;
    p.fallback_layers = 0;
    for (size_t i = 0; i < p.layers.size(); ++i) {
        if (p.layers[i].depth > 0 && p.estimates[i].nodata) ++p.fallback_layers;
    }
    if (red_div) p.status = Status::RedDivergence;
    else if (red_stall) p.status = Status::RedStalled;
    else if (budget) p.status = Status::NoDataBudgetExhausted;
    else if (nonfinite) p.status = Status::NoDataNonFinite;
    else if (operator_error) p.status = Status::NoDataOperatorError;
    else if (missing) p.status = Status::NoDataMissingLayer;
    else if (degenerate) p.status = Status::NoDataDegenerate;
    else if (unconverged) p.status = Status::NoDataUnconverged;
    else p.status = Status::Ok;
    p.reason = status_reason(p.status);
}

} // namespace

Plan allocate_plan(const std::vector<LayerEstimate> & estimates, const AllocatorConfig & cfg) {
    const std::string strategy_name = adaptive_strategy_name(cfg);
    Plan p = base_plan(estimates, cfg, strategy_name.c_str());
    if (!config_valid(cfg)) {
        p.status = Status::NoDataInvalidConfig;
        p.reason = status_reason(p.status);
        return p;
    }
    if (estimates.empty()) {
        p.status = Status::NoDataMissingLayer;
        p.reason = status_reason(p.status);
        return p;
    }
    if (static_cast<int32_t>(estimates.size()) > kHardMaxLayers) {
        p.status = Status::NoDataInvalidConfig;
        p.reason = status_reason(p.status);
        return p;
    }

    assign_min_depths(p, cfg);
    dp_upgrade(p, cfg);

    refresh_prediction(p);
    finalize_plan_status(p, cfg);
    return p;
}

Plan make_uniform_plan(const std::vector<LayerEstimate> & estimates, const AllocatorConfig & cfg) {
    Plan p = base_plan(estimates, cfg, "uniform-depth");
    if (!config_valid(cfg)) {
        p.status = Status::NoDataInvalidConfig;
        p.reason = status_reason(p.status);
        return p;
    }
    if (estimates.empty()) {
        p.status = Status::NoDataMissingLayer;
        p.reason = status_reason(p.status);
        return p;
    }

    int64_t cost_sum = 0;
    for (const auto & a : p.layers) cost_sum += mode_evaluations_per_pass(a.mode);

    int32_t depth = cfg.min_depth;
    if (cost_sum > 0) {
        depth = static_cast<int32_t>(cfg.total_budget / cost_sum);
        depth = clampi(depth, 0, cfg.max_depth);
    }
    if (depth < cfg.min_depth) {
        assign_min_depths(p, cfg);
    } else {
        for (size_t i = 0; i < p.layers.size(); ++i) {
            LayerAllocation & a = p.layers[i];
            a.depth = depth;
            a.evals = depth * mode_evaluations_per_pass(a.mode);
            if (a.status == Status::Ok && p.estimates[i].red && !cfg.allow_red_layers) {
                a.status = p.estimates[i].status;
            }
        }
        p.used_budget = static_cast<int32_t>(cost_sum * depth);
    }
    refresh_prediction(p);
    finalize_plan_status(p, cfg);
    return p;
}

Plan make_static_plan(const std::vector<LayerEstimate> & estimates,
                      const AllocatorConfig & cfg,
                      const std::vector<int32_t> & depths) {
    Plan p = base_plan(estimates, cfg, "static-fixed-depth");
    if (!config_valid(cfg) || depths.size() != estimates.size()) {
        p.status = Status::NoDataInvalidConfig;
        p.reason = status_reason(p.status);
        return p;
    }
    if (estimates.empty()) {
        p.status = Status::NoDataMissingLayer;
        p.reason = status_reason(p.status);
        return p;
    }

    for (size_t i = 0; i < p.layers.size(); ++i) {
        p.layers[i].depth = clampi(depths[i], 0, cfg.max_depth);
        p.layers[i].evals = p.layers[i].depth * mode_evaluations_per_pass(p.layers[i].mode);
    }
    int32_t used = 0;
    for (const auto & a : p.layers) used += a.evals;

    // Deterministic water-filling reduction when the static profile is over
    // budget: shrink the deepest layer (highest index on ties), never below 0.
    while (used > cfg.total_budget) {
        int32_t pick = -1;
        int32_t pick_depth = -1;
        for (size_t i = 0; i < p.layers.size(); ++i) {
            if (p.layers[i].depth > 0 &&
                (p.layers[i].depth > pick_depth ||
                 (p.layers[i].depth == pick_depth && static_cast<int32_t>(i) > pick))) {
                pick = static_cast<int32_t>(i);
                pick_depth = p.layers[i].depth;
            }
        }
        if (pick < 0) break;
        LayerAllocation & a = p.layers[static_cast<size_t>(pick)];
        a.depth -= 1;
        a.evals -= mode_evaluations_per_pass(a.mode);
        used -= mode_evaluations_per_pass(a.mode);
    }
    p.used_budget = used;
    for (size_t i = 0; i < p.layers.size(); ++i) {
        LayerAllocation & a = p.layers[i];
        if (a.depth == 0) a.status = Status::NoDataBudgetExhausted;
        else if (p.estimates[i].nodata || (p.estimates[i].red && !cfg.allow_red_layers)) {
            a.status = p.estimates[i].status;
        }
    }
    refresh_prediction(p);
    finalize_plan_status(p, cfg);
    return p;
}

Plan make_residual_greedy_plan(const std::vector<LayerEstimate> & estimates,
                               const AllocatorConfig & cfg) {
    Plan p = base_plan(estimates, cfg, "residual-greedy-heuristic");
    if (!config_valid(cfg)) {
        p.status = Status::NoDataInvalidConfig;
        p.reason = status_reason(p.status);
        return p;
    }
    if (estimates.empty()) {
        p.status = Status::NoDataMissingLayer;
        p.reason = status_reason(p.status);
        return p;
    }

    assign_min_depths(p, cfg);

    for (;;) {
        int32_t best = -1;
        double best_residual = -1.0;
        for (size_t i = 0; i < p.layers.size(); ++i) {
            LayerAllocation & a = p.layers[i];
            const LayerEstimate & e = p.estimates[i];
            if (a.depth <= 0 || a.depth >= cfg.max_depth) continue;
            if (e.nodata || (e.red && !cfg.allow_red_layers)) continue;
            const int32_t cost = mode_evaluations_per_pass(a.mode);
            if (static_cast<int64_t>(p.used_budget) + cost > cfg.total_budget) continue;
            const double now = predicted_residual(e, a.depth);
            if (!finite(now)) continue;
            if (now > best_residual + 1e-15) {
                best_residual = now;
                best = static_cast<int32_t>(i);
            }
        }
        if (best < 0) break;
        LayerAllocation & a = p.layers[static_cast<size_t>(best)];
        a.depth += 1;
        const int32_t cost = mode_evaluations_per_pass(a.mode);
        a.evals += cost;
        p.used_budget += cost;
    }

    refresh_prediction(p);
    finalize_plan_status(p, cfg);
    return p;
}

RuntimeDepthPlan build_runtime_depth_plan(const Plan & plan, const AllocatorConfig & cfg) {
    RuntimeDepthPlan out;
    out.strategy = plan.strategy;
    out.total_budget = plan.total_budget;
    out.n_layers = static_cast<int32_t>(plan.layers.size());
    out.live_runtime_supported = false;
    out.live_runtime_reason = "NODATA:live-depth-plan-consumption";
    auto fail = [&](Status st, const char * reason) {
        out.status = st;
        out.reason = reason;
        out.schedule.clear();
        out.used_budget = 0;
        return out;
    };
    if (!config_valid(cfg)) return fail(Status::NoDataInvalidConfig, "NODATA:invalid-config");
    if (plan.status == Status::NoDataInvalidConfig) {
        return fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan");
    }
    if (plan.layers.empty() || plan.layers.size() > static_cast<size_t>(kHardMaxLayers)) {
        return fail(Status::NoDataMissingLayer, "NODATA:invalid-plan-layer-count");
    }
    out.schedule.reserve(plan.layers.size());
    int64_t used = 0;
    std::vector<int32_t> seen;
    seen.reserve(plan.layers.size());
    for (const auto & a : plan.layers) {
        const int32_t m = static_cast<int32_t>(a.mode);
        if (m < 0 || m > 4) return fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan-mode");
        if (a.depth < cfg.min_depth || a.depth > cfg.max_depth) {
            return fail(Status::NoDataBudgetExhausted, "NODATA:invalid-plan-depth");
        }
        for (int32_t prior : seen) {
            if (prior == a.layer) return fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan-duplicate-layer");
        }
        seen.push_back(a.layer);
        if (a.status == Status::NoDataMissingLayer || a.status == Status::NoDataDegenerate ||
            a.status == Status::NoDataNonFinite || a.status == Status::NoDataOperatorError ||
            a.status == Status::NoDataBudgetExhausted) {
            return fail(a.status, "NODATA:plan-node-data");
        }
        if (status_is_red(a.status)) {
            return fail(a.status, "NODATA:plan-red-layer");
        }
        const int32_t epp = mode_evaluations_per_pass(a.mode);
        const int64_t ev = static_cast<int64_t>(a.depth) * epp;
        if (a.evals != ev) return fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan-evals");
        used += ev;
        if (used > cfg.total_budget || used > plan.total_budget) {
            return fail(Status::NoDataBudgetExhausted, "NODATA:plan-budget-exceeded");
        }
        RuntimeLayerSchedule rs;
        rs.layer = a.layer;
        rs.mode = a.mode;
        rs.depth = a.depth;
        rs.evals_per_pass = epp;
        rs.evals = static_cast<int32_t>(ev);
        out.schedule.push_back(rs);
    }
    out.used_budget = static_cast<int32_t>(used);
    out.status = Status::Ok;
    out.reason = "OK:ok";
    return out;
}

// ---------------------------------------------------------------------------
// Execution of an allocation with the real deterministic iteration.
// ---------------------------------------------------------------------------

namespace {

struct RunOutcome {
    // A layer run starts in the success state so the terminal status
    // classification below is reachable; failure/divergence paths overwrite it.
    Status status = Status::Ok;
    int32_t evals = 0;
    int32_t steps_to_target = -1;
    bool converged = false;
    bool diverging = false;
    double initial_residual = kNotAvailable;
    double final_residual = kNotAvailable;
    double best_residual = kNotAvailable;
    std::vector<double> h;
};

bool all_finite(const double * v, int32_t n) noexcept {
    for (int32_t i = 0; i < n; ++i) {
        if (!finite(v[i])) return false;
    }
    return true;
}

// Evaluate F at h into out. Returns a typed status (Ok on success).
Status eval_at(const LayerProbe & probe, const double * h, double * out, int32_t dim) {
    const int32_t rc = probe.eval(h, out, dim, probe.ctx);
    if (rc != 0) return Status::NoDataOperatorError;
    if (!all_finite(out, dim)) return Status::NoDataNonFinite;
    return Status::Ok;
}

RunOutcome run_layer(const LayerProbe & probe,
                     LayerMode mode,
                     int32_t depth,
                     const AllocatorConfig & cfg) {
    RunOutcome o;
    if (depth <= 0) {
        o.status = Status::NoDataBudgetExhausted;
        return o;
    }
    const int32_t dim = probe.dim;
    std::vector<double> h(probe.h0, probe.h0 + dim);
    std::vector<double> h_prev = h;
    std::vector<double> out(static_cast<size_t>(dim));
    std::vector<double> aux(static_cast<size_t>(dim));
    std::vector<double> aux2(static_cast<size_t>(dim));
    std::vector<double> g1(static_cast<size_t>(dim));
    std::vector<double> g2(static_cast<size_t>(dim));
    std::vector<double> best_h = h;
    double prev_residual = std::numeric_limits<double>::infinity();
    double prev_prev_residual = std::numeric_limits<double>::infinity();
    const double anchor = 0.25;

    for (int32_t pass = 0; pass < depth; ++pass) {
        double residual = kNotAvailable;
        Status st = Status::Ok;

        switch (mode) {
            case LayerMode::Banach: {
                st = eval_at(probe, h.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                {
                    double acc = 0.0;
                    for (int32_t i = 0; i < dim; ++i) {
                        const double d = out[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
                        acc += d * d;
                    }
                    residual = std::sqrt(acc);
                }
                h = out;
                break;
            }
            case LayerMode::Anchored: {
                st = eval_at(probe, h.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                double acc = 0.0;
                for (int32_t i = 0; i < dim; ++i) {
                    const double d = out[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
                    acc += d * d;
                }
                residual = std::sqrt(acc);
                for (int32_t i = 0; i < dim; ++i) {
                    h[static_cast<size_t>(i)] = (1.0 - anchor) * out[static_cast<size_t>(i)] +
                                                anchor * probe.h0[i];
                }
                break;
            }
            case LayerMode::Accelerated: {
                const double momentum =
                    (pass > 0 && prev_residual <= prev_prev_residual) ? 0.5 : 0.0;
                for (int32_t i = 0; i < dim; ++i) {
                    aux[static_cast<size_t>(i)] =
                        h[static_cast<size_t>(i)] +
                        momentum * (h[static_cast<size_t>(i)] - h_prev[static_cast<size_t>(i)]);
                }
                st = eval_at(probe, aux.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                double acc = 0.0;
                for (int32_t i = 0; i < dim; ++i) {
                    const double d = out[static_cast<size_t>(i)] - aux[static_cast<size_t>(i)];
                    acc += d * d;
                }
                residual = std::sqrt(acc);
                h_prev = h;
                for (int32_t i = 0; i < dim; ++i) {
                    h[static_cast<size_t>(i)] = aux[static_cast<size_t>(i)] +
                                                (out[static_cast<size_t>(i)] -
                                                 aux[static_cast<size_t>(i)]);
                }
                break;
            }
            case LayerMode::Heun: {
                st = eval_at(probe, h.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                double acc = 0.0;
                for (int32_t i = 0; i < dim; ++i) {
                    g1[static_cast<size_t>(i)] = out[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
                    aux[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + g1[static_cast<size_t>(i)];
                    acc += g1[static_cast<size_t>(i)] * g1[static_cast<size_t>(i)];
                }
                residual = std::sqrt(acc);
                st = eval_at(probe, aux.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                for (int32_t i = 0; i < dim; ++i) {
                    g2[static_cast<size_t>(i)] =
                        out[static_cast<size_t>(i)] - aux[static_cast<size_t>(i)];
                    h[static_cast<size_t>(i)] +=
                        0.5 * (g1[static_cast<size_t>(i)] + g2[static_cast<size_t>(i)]);
                }
                break;
            }
            case LayerMode::Rk4Lite: {
                st = eval_at(probe, h.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                double acc = 0.0;
                for (int32_t i = 0; i < dim; ++i) {
                    g1[static_cast<size_t>(i)] = out[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
                    aux[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + 0.5 * g1[static_cast<size_t>(i)];
                    acc += g1[static_cast<size_t>(i)] * g1[static_cast<size_t>(i)];
                }
                residual = std::sqrt(acc);
                st = eval_at(probe, aux.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                for (int32_t i = 0; i < dim; ++i) {
                    g2[static_cast<size_t>(i)] = out[static_cast<size_t>(i)] - aux[static_cast<size_t>(i)];
                    aux2[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + 0.5 * g2[static_cast<size_t>(i)];
                }
                st = eval_at(probe, aux2.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                for (int32_t i = 0; i < dim; ++i) {
                    aux[static_cast<size_t>(i)] = out[static_cast<size_t>(i)] - aux2[static_cast<size_t>(i)];
                }
                for (int32_t i = 0; i < dim; ++i) {
                    aux2[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + aux[static_cast<size_t>(i)];
                }
                st = eval_at(probe, aux2.data(), out.data(), dim);
                ++o.evals;
                if (st != Status::Ok) break;
                for (int32_t i = 0; i < dim; ++i) {
                    const double k4 = out[static_cast<size_t>(i)] - aux2[static_cast<size_t>(i)];
                    h[static_cast<size_t>(i)] +=
                        (g1[static_cast<size_t>(i)] + 2.0 * g2[static_cast<size_t>(i)] +
                         2.0 * aux[static_cast<size_t>(i)] + k4) / 6.0;
                }
                break;
            }
        }

        if (st != Status::Ok) {
            o.status = st;
            break;
        }
        if (!finite(residual) || !all_finite(h.data(), dim)) {
            o.status = Status::NoDataNonFinite;
            o.diverging = true;
            o.final_residual = residual;
            break;
        }
        if (!finite(o.initial_residual)) o.initial_residual = residual;
        if (!finite(o.best_residual) || residual < o.best_residual) {
            o.best_residual = residual;
            best_h = h;
        }
        if (o.steps_to_target < 0 && residual <= cfg.target_tol) {
            o.steps_to_target = pass + 1;
        }
        if (residual > cfg.divergence_limit * std::max(o.initial_residual, 1.0)) {
            o.diverging = true;
            o.status = Status::RedDivergence;
            o.final_residual = residual;
            break;
        }
        prev_prev_residual = prev_residual;
        prev_residual = residual;
    }

    if (!o.diverging && finite(prev_residual)) {
        o.final_residual = prev_residual;
        o.converged = prev_residual <= cfg.target_tol;
        if (o.status == Status::Ok) {
            o.status = o.converged ? Status::Ok : Status::NoDataUnconverged;
        }
        o.h = h;
    } else {
        // Roll back to the best iterate seen; report its residual.
        o.h = best_h;
        o.final_residual = o.best_residual;
        o.converged = false;
        if (o.status == Status::Ok) o.status = Status::NoDataUnconverged;
    }
    return o;
}

// Separate reference run (never charged to the allocation budget): Banach from
// h0 for reference_depth passes, used only to measure task error.
bool reference_run(const LayerProbe & probe, const AllocatorConfig & cfg, std::vector<double> & h_ref,
                   double & residual_ref) {
    if (!cfg.measure_reference || cfg.reference_depth <= 0) return false;
    const int32_t dim = probe.dim;
    std::vector<double> h(probe.h0, probe.h0 + dim);
    std::vector<double> out(static_cast<size_t>(dim));
    double last = kNotAvailable;
    for (int32_t pass = 0; pass < cfg.reference_depth; ++pass) {
        if (eval_at(probe, h.data(), out.data(), dim) != Status::Ok) return false;
        double acc = 0.0;
        for (int32_t i = 0; i < dim; ++i) {
            const double d = out[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
            acc += d * d;
        }
        last = std::sqrt(acc);
        if (!finite(last) || !all_finite(out.data(), dim)) return false;
        if (last > cfg.divergence_limit) return false;
        h = out;
    }
    h_ref = h;
    residual_ref = last;
    return true;
}

double task_error_of(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size() || a.empty()) return kNotAvailable;
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(a.size()));
}

} // namespace

ExecutionReport execute_plan(const std::vector<LayerProbe> & probes,
                             const Plan & plan,
                             const AllocatorConfig & cfg) {
    ExecutionReport rep;
    rep.total_budget = plan.total_budget;
    rep.n_layers = plan.n_layers;

    if (!config_valid(cfg)) {
        rep.status = Status::NoDataInvalidConfig;
        rep.reason = status_reason(rep.status);
        return rep;
    }

    std::vector<double> residual_values;
    std::vector<double> task_values;
    bool any_reference = false;

    for (const auto & alloc : plan.layers) {
        LayerResult r;
        r.layer = alloc.layer;
        r.mode = alloc.mode;
        r.depth = alloc.depth;

        const LayerProbe * probe = nullptr;
        for (const auto & candidate : probes) {
            if (candidate.layer == alloc.layer) {
                probe = &candidate;
                break;
            }
        }
        if (probe == nullptr || probe->eval == nullptr || probe->h0 == nullptr ||
            probe->dim <= 0 || probe->h0_len != probe->dim) {
            r.status = Status::NoDataMissingLayer;
            rep.layers.push_back(r);
            continue;
        }
        if (alloc.depth <= 0) {
            r.status = alloc.status == Status::Ok ? Status::NoDataBudgetExhausted
                                                  : alloc.status;
            rep.layers.push_back(r);
            continue;
        }

        RunOutcome o = run_layer(*probe, alloc.mode, alloc.depth, cfg);
        r.evals = o.evals;
        r.initial_residual = o.initial_residual;
        r.final_residual = o.final_residual;
        r.best_residual = o.best_residual;
        r.steps_to_target = o.steps_to_target;
        r.converged = o.converged;
        r.diverging = o.diverging;
        r.executed = true;
        r.status = o.status;
        rep.used_budget += o.evals;
        ++rep.layers_executed;
        if (o.converged) ++rep.layers_converged;
        if (status_is_red(o.status)) ++rep.layers_red;
        if (finite(o.final_residual)) residual_values.push_back(o.final_residual);

        std::vector<double> h_ref;
        double ref_residual = kNotAvailable;
        if (!o.diverging && reference_run(*probe, cfg, h_ref, ref_residual)) {
            r.reference_residual = ref_residual;
            r.task_error = task_error_of(o.h, h_ref);
            if (finite(r.task_error)) {
                task_values.push_back(r.task_error);
                any_reference = true;
            }
        }
        rep.layers.push_back(r);
    }

    rep.layers_nodata = rep.n_layers - rep.layers_executed;
    rep.residual_rms = rms_of(residual_values);
    rep.residual_max = max_of(residual_values);
    rep.task_error_rms = rms_of(task_values);
    rep.task_error_max = max_of(task_values);
    rep.reference_available = any_reference;

    bool red_div = false;
    bool red_stall = false;
    bool budget = false;
    bool nonfinite = false;
    bool missing = false;
    bool degenerate = false;
    bool operator_error = false;
    bool unconverged = false;
    for (const auto & r : rep.layers) {
        switch (r.status) {
            case Status::RedDivergence: red_div = true; break;
            case Status::RedStalled: red_stall = true; break;
            case Status::NoDataBudgetExhausted: budget = true; break;
            case Status::NoDataNonFinite: nonfinite = true; break;
            case Status::NoDataMissingLayer: missing = true; break;
            case Status::NoDataDegenerate: degenerate = true; break;
            case Status::NoDataOperatorError: operator_error = true; break;
            case Status::NoDataUnconverged: unconverged = true; break;
            case Status::Ok: break;
            case Status::NoDataInvalidConfig: break;
        }
    }
    if (red_div) rep.status = Status::RedDivergence;
    else if (red_stall) rep.status = Status::RedStalled;
    else if (budget) rep.status = Status::NoDataBudgetExhausted;
    else if (nonfinite) rep.status = Status::NoDataNonFinite;
    else if (operator_error) rep.status = Status::NoDataOperatorError;
    else if (missing) rep.status = Status::NoDataMissingLayer;
    else if (degenerate) rep.status = Status::NoDataDegenerate;
    else if (unconverged) rep.status = Status::NoDataUnconverged;
    else rep.status = Status::Ok;
    rep.reason = status_reason(rep.status);
    return rep;
}

// ---------------------------------------------------------------------------
// Receipts.
// ---------------------------------------------------------------------------

namespace {

std::string estimate_json(const LayerEstimate & e) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "layer", std::to_string(e.layer));
    append_kv(o, f, "mode", std::to_string(static_cast<int32_t>(e.mode)));
    append_kv(o, f, "mode_name", j_str(mode_name(e.mode)));
    append_kv(o, f, "status_code", std::to_string(static_cast<int32_t>(e.status)));
    append_kv(o, f, "status", j_str(status_reason(e.status)));
    append_kv(o, f, "dim", std::to_string(e.dim));
    append_kv(o, f, "samples_used", std::to_string(e.samples_used));
    append_kv(o, f, "probe_evaluations", std::to_string(e.probe_evaluations));
    append_kv(o, f, "residual0", j_num(e.residual0));
    append_kv(o, f, "final_residual", j_num(e.final_residual));
    append_kv(o, f, "contraction", j_num(e.contraction));
    append_kv(o, f, "spectral_radius", j_num(e.spectral_radius));
    append_kv(o, f, "conditioning", j_num(e.conditioning));
    append_kv(o, f, "oscillation", j_num(e.oscillation));
    append_kv(o, f, "sensitivity", j_num(e.sensitivity));
    append_kv(o, f, "need", j_num(e.need));
    append_kv(o, f, "effective_horizon", j_num(e.effective_horizon));
    std::string modes = "[";
    for (int32_t b = 0; b < e.n_modes; ++b) {
        if (b > 0) modes += ',';
        std::string m = "{";
        bool mf = true;
        append_kv(m, mf, "rate", j_num(e.modes[b].rate));
        append_kv(m, mf, "residual", j_num(e.modes[b].residual));
        m += "}";
        modes += m;
    }
    modes += "]";
    append_kv(o, f, "modes", modes);
    append_kv(o, f, "forward_available", j_bool(e.forward_available));
    append_kv(o, f, "forward_calibration", j_num(e.forward_calibration));
    auto arr_json = [](const double * arr) {
        std::string a = "[";
        for (int32_t d = 0; d <= kMaxDepth; ++d) {
            if (d > 0) a += ',';
            a += j_num(arr[d]);
        }
        a += "]";
        return a;
    };
    append_kv(o, f, "forward_error_fixed", arr_json(e.forward_error_fixed));
    append_kv(o, f, "forward_error_ref", arr_json(e.forward_error_ref));
    append_kv(o, f, "forward_residual", arr_json(e.forward_residual));
    append_kv(o, f, "nodata", j_bool(e.nodata));
    append_kv(o, f, "red", j_bool(e.red));
    append_kv(o, f, "oscillatory", j_bool(e.oscillatory));
    append_kv(o, f, "diverging", j_bool(e.diverging));
    append_kv(o, f, "basis", j_str(e.basis));
    o += "}";
    return o;
}

std::string allocation_json(const LayerAllocation & a) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "layer", std::to_string(a.layer));
    append_kv(o, f, "mode", std::to_string(static_cast<int32_t>(a.mode)));
    append_kv(o, f, "mode_name", j_str(mode_name(a.mode)));
    append_kv(o, f, "depth", std::to_string(a.depth));
    append_kv(o, f, "evals", std::to_string(a.evals));
    append_kv(o, f, "predicted_residual", j_num(a.predicted_residual));
    append_kv(o, f, "final_residual", j_num(a.final_residual));
    append_kv(o, f, "task_error", j_num(a.task_error));
    append_kv(o, f, "executed", j_bool(a.executed));
    append_kv(o, f, "status_code", std::to_string(static_cast<int32_t>(a.status)));
    append_kv(o, f, "status", j_str(status_reason(a.status)));
    o += "}";
    return o;
}

std::string plan_json(const Plan & p) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "status_code", std::to_string(static_cast<int32_t>(p.status)));
    append_kv(o, f, "status", j_str(p.reason));
    append_kv(o, f, "strategy", j_str(p.strategy));
    append_kv(o, f, "total_budget", std::to_string(p.total_budget));
    append_kv(o, f, "used_budget", std::to_string(p.used_budget));
    append_kv(o, f, "n_layers", std::to_string(p.n_layers));
    append_kv(o, f, "fallback_layers", std::to_string(p.fallback_layers));
    append_kv(o, f, "red_layers", std::to_string(p.red_layers));
    append_kv(o, f, "nodata_layers", std::to_string(p.nodata_layers));
    std::string est = "[";
    for (size_t i = 0; i < p.estimates.size(); ++i) {
        if (i > 0u) est += ',';
        est += estimate_json(p.estimates[i]);
    }
    est += "]";
    append_kv(o, f, "estimates", est);
    std::string layers = "[";
    for (size_t i = 0; i < p.layers.size(); ++i) {
        if (i > 0u) layers += ',';
        layers += allocation_json(p.layers[i]);
    }
    layers += "]";
    append_kv(o, f, "layers", layers);
    o += "}";
    return o;
}

std::string layer_result_json(const LayerResult & r) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "layer", std::to_string(r.layer));
    append_kv(o, f, "mode", std::to_string(static_cast<int32_t>(r.mode)));
    append_kv(o, f, "mode_name", j_str(mode_name(r.mode)));
    append_kv(o, f, "depth", std::to_string(r.depth));
    append_kv(o, f, "evals", std::to_string(r.evals));
    append_kv(o, f, "initial_residual", j_num(r.initial_residual));
    append_kv(o, f, "final_residual", j_num(r.final_residual));
    append_kv(o, f, "best_residual", j_num(r.best_residual));
    append_kv(o, f, "reference_residual", j_num(r.reference_residual));
    append_kv(o, f, "task_error", j_num(r.task_error));
    append_kv(o, f, "steps_to_target", std::to_string(r.steps_to_target));
    append_kv(o, f, "converged", j_bool(r.converged));
    append_kv(o, f, "diverging", j_bool(r.diverging));
    append_kv(o, f, "executed", j_bool(r.executed));
    append_kv(o, f, "status_code", std::to_string(static_cast<int32_t>(r.status)));
    append_kv(o, f, "status", j_str(status_reason(r.status)));
    o += "}";
    return o;
}

std::string execution_json(const ExecutionReport & e) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "status_code", std::to_string(static_cast<int32_t>(e.status)));
    append_kv(o, f, "status", j_str(e.reason));
    append_kv(o, f, "total_budget", std::to_string(e.total_budget));
    append_kv(o, f, "used_budget", std::to_string(e.used_budget));
    append_kv(o, f, "n_layers", std::to_string(e.n_layers));
    append_kv(o, f, "layers_executed", std::to_string(e.layers_executed));
    append_kv(o, f, "layers_converged", std::to_string(e.layers_converged));
    append_kv(o, f, "layers_red", std::to_string(e.layers_red));
    append_kv(o, f, "layers_nodata", std::to_string(e.layers_nodata));
    append_kv(o, f, "residual_rms", j_num(e.residual_rms));
    append_kv(o, f, "residual_max", j_num(e.residual_max));
    append_kv(o, f, "task_error_rms", j_num(e.task_error_rms));
    append_kv(o, f, "task_error_max", j_num(e.task_error_max));
    append_kv(o, f, "reference_available", j_bool(e.reference_available));
    std::string layers = "[";
    for (size_t i = 0; i < e.layers.size(); ++i) {
        if (i > 0u) layers += ',';
        layers += layer_result_json(e.layers[i]);
    }
    layers += "]";
    append_kv(o, f, "layers", layers);
    o += "}";
    return o;
}

} // namespace

std::string sha256_hex(const std::string & text) {
    return sha256_bytes(text.data(), text.size());
}

std::string canonical_json(const Report & report) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "schema", "\"cyber-llama.loop-layer-allocator.v1\"");
    append_kv(o, f, "receipt_version", std::to_string(kReceiptVersion));
    append_kv(o, f, "execution_class", j_str(execution_class()));
    append_kv(o, f, "claim", j_str(claim()));
    append_kv(o, f, "scope_note", j_str(scope_note()));
    append_kv(o, f, "evidence_label", j_str(report.plan.evidence_label));
    append_kv(o, f, "plan", plan_json(report.plan));
    append_kv(o, f, "execution", execution_json(report.execution));
    o += "}";
    return o;
}

std::string receipt_sha256(const Report & report) {
    const std::string canonical = canonical_json(report);
    return sha256_bytes(canonical.data(), canonical.size());
}

Report seal_report(const Plan & plan, const ExecutionReport & execution) {
    Report r;
    r.plan = plan;
    r.execution = execution;
    r.canonical_json = canonical_json(r);
    r.receipt_sha256 = sha256_bytes(r.canonical_json.data(), r.canonical_json.size());
    return r;
}

Report run_plan(const std::vector<LayerProbe> & probes,
                const Plan & plan,
                const AllocatorConfig & cfg) {
    const ExecutionReport execution = execute_plan(probes, plan, cfg);
    return seal_report(plan, execution);
}

Report run_adaptive(const std::vector<LayerProbe> & probes, const AllocatorConfig & cfg) {
    std::vector<LayerEstimate> estimates;
    estimates.reserve(probes.size());
    for (const auto & probe : probes) estimates.push_back(estimate_layer(probe, cfg));
    const Plan plan = allocate_plan(estimates, cfg);
    return run_plan(probes, plan, cfg);
}

Report run_adaptive_two_round(const std::vector<LayerProbe> & probes,
                              const AllocatorConfig & cfg) {
    std::vector<LayerEstimate> estimates;
    estimates.reserve(probes.size());
    for (const auto & probe : probes) estimates.push_back(estimate_layer(probe, cfg));
    return run_adaptive_two_round(probes, estimates, cfg);
}

Report run_adaptive_two_round(const std::vector<LayerProbe> & probes,
                              const std::vector<LayerEstimate> & estimates,
                              const AllocatorConfig & cfg) {
    const std::string base_name = adaptive_strategy_name(cfg);
    if (!config_valid(cfg) || probes.empty()) {
        Plan p = allocate_plan(estimates, cfg);
        p.strategy = base_name + "-two-round";
        return run_plan(probes, p, cfg);
    }
    if (estimates.size() != probes.size()) {
        Plan p = allocate_plan(estimates, cfg);
        p.strategy = base_name + "-two-round-size-mismatch";
        return run_plan(probes, p, cfg);
    }
    int64_t min_total = 0;
    for (const auto & e : estimates) {
        min_total += static_cast<int64_t>(cfg.min_depth) * mode_evaluations_per_pass(e.mode);
    }
    auto fallback_single = [&]() {
        Plan p = allocate_plan(estimates, cfg);
        p.strategy = base_name + "-two-round-single-fallback";
        return run_plan(probes, p, cfg);
    };
    if (probes.size() > static_cast<size_t>(kHardMaxLayers)) return fallback_single();
    if (static_cast<int64_t>(cfg.total_budget) < 2 * min_total) return fallback_single();

    int32_t b1 = static_cast<int32_t>(
        std::floor(static_cast<double>(cfg.total_budget) * cfg.two_round_fraction));
    b1 = static_cast<int32_t>(std::max<int64_t>(min_total, std::min<int64_t>(b1, cfg.total_budget)));
    if (b1 >= cfg.total_budget) return fallback_single();

    AllocatorConfig cfg1 = cfg;
    cfg1.total_budget = b1;
    cfg1.previous_depths.clear();
    const Plan plan1 = allocate_plan(estimates, cfg1);
    if (plan1.status == Status::NoDataInvalidConfig) {
        return run_plan(probes, plan1, cfg);
    }

    const size_t n = probes.size();
    struct Round1 {
        bool valid = false;
        RunOutcome o;
        std::vector<double> h_ref;
        double ref_residual = kNotAvailable;
        double task_error = kNotAvailable;
    };
    std::vector<Round1> r1(n);
    std::vector<const LayerProbe *> probe_for(n, nullptr);
    int32_t used1 = 0;
    for (size_t i = 0; i < plan1.layers.size() && i < n; ++i) {
        const LayerAllocation & alloc = plan1.layers[i];
        const LayerProbe * probe = nullptr;
        for (const auto & candidate : probes) {
            if (candidate.layer == alloc.layer) {
                probe = &candidate;
                break;
            }
        }
        probe_for[i] = probe;
        if (probe == nullptr || probe->eval == nullptr || probe->h0 == nullptr ||
            probe->dim <= 0 || probe->h0_len != probe->dim) {
            continue;
        }
        if (alloc.depth <= 0) continue;
        RunOutcome o = run_layer(*probe, alloc.mode, alloc.depth, cfg);
        used1 += o.evals;
        r1[i].valid = true;
        r1[i].o = o;
        if (!o.diverging && reference_run(*probe, cfg, r1[i].h_ref, r1[i].ref_residual)) {
            r1[i].task_error = task_error_of(o.h, r1[i].h_ref);
        }
    }

    // Round-2 model update: observed residual ratio calibration and measured
    // convergence stop, plus optional model-based convergence gate.
    std::vector<LayerEstimate> est2 = estimates;
    std::vector<int32_t> caps(n, cfg.max_depth);
    for (size_t i = 0; i < n; ++i) {
        const int32_t d1 = plan1.layers[i].depth;
        if (!r1[i].valid || d1 <= 0) {
            caps[i] = std::max(0, d1);
            continue;
        }
        LayerEstimate & e = est2[i];
        const RunOutcome & o = r1[i].o;
        if (e.forward_available && finite(o.final_residual)) {
            const double dim = static_cast<double>(std::max(1, e.dim));
            const double obs_rms = o.final_residual / std::sqrt(dim);
            // run_layer reports the pre-update residual of the last pass, i.e.
            // the residual at iterate d1-1; compare against that model depth.
            const int32_t lag_depth = std::max(0, d1 - 1);
            const double pred_rms = forward_at(e.forward_residual, lag_depth);
            if (finite(pred_rms) && pred_rms > cfg.contraction_floor && finite(obs_rms)) {
                const double ratio = clampd(obs_rms / pred_rms, 0.25, 4.0);
                for (int32_t d = 0; d <= kMaxDepth; ++d) {
                    if (finite(e.forward_error_fixed[d])) e.forward_error_fixed[d] *= ratio;
                    if (finite(e.forward_error_ref[d])) e.forward_error_ref[d] *= ratio;
                    if (finite(e.forward_residual[d])) e.forward_residual[d] *= ratio;
                }
            }
        }
        const bool measured_stop =
            o.converged || (finite(o.final_residual) && o.final_residual <= cfg.target_tol);
        if (measured_stop) {
            caps[i] = d1;
        } else if (cfg.convergence_gate) {
            caps[i] = std::max(d1, std::min(cfg.max_depth, convergence_cap(e, d1, cfg)));
        }
    }

    Plan plan2 = plan1;
    plan2.estimates = est2;
    plan2.total_budget = cfg.total_budget;
    plan2.used_budget = used1;
    plan2.strategy = base_name + "-two-round";
    AllocatorConfig cfg2 = cfg;
    cfg2.total_budget = cfg.total_budget;
    // Hysteresis compares against an optional caller previous allocation (same
    // budget), not against the smaller round-1 plan; penalising the necessary
    // round-2 additions would bias spending toward already-fast layers.
    if (cfg.previous_depths.size() != n) cfg2.previous_depths.clear();
    dp_upgrade(plan2, cfg2, &caps);
    refresh_prediction(plan2);
    finalize_plan_status(plan2, cfg2);

    // Execute the round-2 continuation from the saved round-1 iterates.
    ExecutionReport rep;
    rep.total_budget = plan2.total_budget;
    rep.n_layers = plan2.n_layers;
    std::vector<double> residual_values;
    std::vector<double> task_values;
    bool any_reference = false;
    for (size_t i = 0; i < plan2.layers.size() && i < n; ++i) {
        const LayerAllocation & alloc = plan2.layers[i];
        LayerResult r;
        r.layer = alloc.layer;
        r.mode = alloc.mode;
        r.depth = alloc.depth;
        const LayerProbe * probe = probe_for[i];
        if (probe == nullptr || probe->eval == nullptr || probe->h0 == nullptr ||
            probe->dim <= 0 || probe->h0_len != probe->dim) {
            r.status = Status::NoDataMissingLayer;
            rep.layers.push_back(r);
            continue;
        }
        if (alloc.depth <= 0 || !r1[i].valid) {
            r.status = alloc.depth <= 0
                           ? (alloc.status == Status::Ok ? Status::NoDataBudgetExhausted
                                                         : alloc.status)
                           : alloc.status;
            rep.layers.push_back(r);
            continue;
        }
        const int32_t d1 = plan1.layers[i].depth;
        const int32_t extra = std::max(0, alloc.depth - d1);
        RunOutcome combined = r1[i].o;
        if (extra > 0) {
            LayerProbe p2 = *probe;
            p2.h0 = r1[i].o.h.data();
            p2.h0_len = probe->dim;
            const RunOutcome o2 = run_layer(p2, alloc.mode, extra, cfg);
            combined.evals = r1[i].o.evals + o2.evals;
            combined.initial_residual = r1[i].o.initial_residual;
            combined.final_residual = o2.final_residual;
            if (finite(o2.best_residual) &&
                (!finite(r1[i].o.best_residual) || o2.best_residual < r1[i].o.best_residual)) {
                combined.best_residual = o2.best_residual;
            } else {
                combined.best_residual = r1[i].o.best_residual;
            }
            if (r1[i].o.steps_to_target >= 0) {
                combined.steps_to_target = r1[i].o.steps_to_target;
            } else if (o2.steps_to_target >= 0) {
                combined.steps_to_target = d1 + o2.steps_to_target;
            } else {
                combined.steps_to_target = -1;
            }
            combined.diverging = r1[i].o.diverging || o2.diverging;
            combined.h = o2.h;
            if (status_is_red(o2.status) || status_is_nodata(o2.status)) {
                combined.status = o2.status;
                combined.converged = false;
            } else if (o2.diverging) {
                combined.status = status_is_red(r1[i].o.status) ? r1[i].o.status
                                                                  : Status::RedDivergence;
                combined.converged = false;
            } else {
                combined.converged = o2.converged;
                combined.status =
                    combined.converged ? Status::Ok : Status::NoDataUnconverged;
            }
            if (r1[i].o.diverging || status_is_red(r1[i].o.status)) {
                combined.diverging = true;
                combined.status = r1[i].o.status;
                combined.converged = false;
            }
        }
        r.evals = combined.evals;
        r.initial_residual = combined.initial_residual;
        r.final_residual = combined.final_residual;
        r.best_residual = combined.best_residual;
        r.reference_residual = r1[i].ref_residual;
        r.steps_to_target = combined.steps_to_target;
        r.converged = combined.converged;
        r.diverging = combined.diverging;
        r.executed = true;
        r.status = combined.status;
        rep.used_budget += combined.evals;
        ++rep.layers_executed;
        if (r.converged) ++rep.layers_converged;
        if (status_is_red(r.status)) ++rep.layers_red;
        if (finite(r.final_residual)) residual_values.push_back(r.final_residual);
        if (!combined.diverging && !r1[i].h_ref.empty()) {
            r.task_error = task_error_of(combined.h, r1[i].h_ref);
            if (finite(r.task_error)) {
                task_values.push_back(r.task_error);
                any_reference = true;
            }
        }
        rep.layers.push_back(r);
    }
    rep.layers_nodata = rep.n_layers - rep.layers_executed;
    rep.residual_rms = rms_of(residual_values);
    rep.residual_max = max_of(residual_values);
    rep.task_error_rms = rms_of(task_values);
    rep.task_error_max = max_of(task_values);
    rep.reference_available = any_reference;

    bool red_div = false, red_stall = false, budget = false, nonfinite = false;
    bool missing = false, degenerate = false, operator_error = false, unconverged = false;
    for (const auto & r : rep.layers) {
        switch (r.status) {
            case Status::RedDivergence: red_div = true; break;
            case Status::RedStalled: red_stall = true; break;
            case Status::NoDataBudgetExhausted: budget = true; break;
            case Status::NoDataNonFinite: nonfinite = true; break;
            case Status::NoDataMissingLayer: missing = true; break;
            case Status::NoDataDegenerate: degenerate = true; break;
            case Status::NoDataOperatorError: operator_error = true; break;
            case Status::NoDataUnconverged: unconverged = true; break;
            case Status::Ok: break;
            case Status::NoDataInvalidConfig: break;
        }
    }
    if (red_div) rep.status = Status::RedDivergence;
    else if (red_stall) rep.status = Status::RedStalled;
    else if (budget) rep.status = Status::NoDataBudgetExhausted;
    else if (nonfinite) rep.status = Status::NoDataNonFinite;
    else if (operator_error) rep.status = Status::NoDataOperatorError;
    else if (missing) rep.status = Status::NoDataMissingLayer;
    else if (degenerate) rep.status = Status::NoDataDegenerate;
    else if (unconverged) rep.status = Status::NoDataUnconverged;
    else rep.status = Status::Ok;
    rep.reason = status_reason(rep.status);
    return seal_report(plan2, rep);
}

bool verify_receipt(const Report & report) noexcept {
    try {
        const std::string & hex = report.receipt_sha256;
        if (hex.size() != 64u) return false;
        for (char ch : hex) {
            const bool digit = ch >= '0' && ch <= '9';
            const bool lower = ch >= 'a' && ch <= 'f';
            if (!digit && !lower) return false;
        }
        if (report.canonical_json.find(
                "\"schema\":\"cyber-llama.loop-layer-allocator.v1\"") == std::string::npos) {
            return false;
        }
        const std::string canonical = canonical_json(report);
        if (canonical != report.canonical_json) return false;
        return sha256_bytes(canonical.data(), canonical.size()) == hex;
    } catch (...) {
        return false;
    }
}


// ---------------------------------------------------------------------------
// Phase-2 P2-A2: production-reachable per-layer probe/measurement seam.
// ---------------------------------------------------------------------------

LayerMeasurementConfig default_measurement_config() {
    return LayerMeasurementConfig{};
}

const char * measurement_config_reason(const LayerMeasurementConfig & cfg) noexcept {
    if (cfg.calibration_samples < 2 || cfg.calibration_samples > kHardMaxSamples)
        return "NODATA:calibration-samples-range";
    if (cfg.holdout_samples < 1 || cfg.holdout_samples > kHardMaxSamples)
        return "NODATA:holdout-samples-range";
    if (cfg.max_probe_evals_per_layer < 1 ||
        cfg.max_probe_evals_per_layer > 2 * kHardMaxSamples + 2)
        return "NODATA:probe-eval-cap-range";
    if (cfg.max_total_probe_evals < 1 || cfg.max_total_probe_evals > 1000000)
        return "NODATA:total-probe-eval-cap-range";
    if (cfg.max_layers < 1 || cfg.max_layers > kHardMaxLayers)
        return "NODATA:max-layers-range";
    if (!finite(cfg.calibration_scale_lo) || !finite(cfg.calibration_scale_hi) ||
        !(cfg.calibration_scale_lo > 0.0) || !(cfg.calibration_scale_hi >= cfg.calibration_scale_lo))
        return "NODATA:calibration-scale-range";
    if (!finite(cfg.holdout_rel_error_ceiling) || cfg.holdout_rel_error_ceiling < 0.0 ||
        cfg.holdout_rel_error_ceiling > 1e6)
        return "NODATA:holdout-gate-range";
    if (!finite(cfg.holdout_calibration_exponent) ||
        cfg.holdout_calibration_exponent < 0.0 || cfg.holdout_calibration_exponent > 1.0)
        return "NODATA:holdout-scale-exponent";
    return "OK";
}

bool measurement_config_valid(const LayerMeasurementConfig & cfg) noexcept {
    return std::strcmp(measurement_config_reason(cfg), "OK") == 0;
}

namespace {

enum class ProbeKind { Missing, Operator, Trace };

ProbeKind probe_kind(const LayerProbe & p, int32_t * samples_out) {
    const bool trace_ok = p.trace_h != nullptr && p.trace_f != nullptr && p.trace_samples >= 2;
    const bool eval_ok = p.eval != nullptr && p.h0 != nullptr;
    if (trace_ok) {
        if (samples_out) *samples_out = p.trace_samples;
        return ProbeKind::Trace;
    }
    if (eval_ok) {
        if (samples_out) *samples_out = 0;
        return ProbeKind::Operator;
    }
    if (samples_out) *samples_out = 0;
    return ProbeKind::Missing;
}

struct HoldoutResiduals {
    Status status = Status::NoDataMissingLayer;
    int32_t evals = 0;
    int32_t samples = 0;
    double residual0 = kNotAvailable;
    double final_residual = kNotAvailable;
    std::vector<double> norms;
    bool ok = false;
};

HoldoutResiduals run_holdout(const LayerProbe & hp, int32_t dim, int32_t sample_cap,
                             double contraction_floor) {
    HoldoutResiduals out;
    if (dim <= 0 || dim > kHardMaxDim) {
        out.status = Status::NoDataInvalidConfig;
        return out;
    }
    if (hp.dim != 0 && hp.dim != dim) {
        out.status = Status::NoDataInvalidConfig;
        return out;
    }
    const bool trace_ok = hp.trace_h != nullptr && hp.trace_f != nullptr && hp.trace_samples >= 2;
    const bool eval_ok = hp.eval != nullptr && hp.h0 != nullptr && hp.h0_len == dim;
    if (!trace_ok && !eval_ok) {
        out.status = Status::NoDataMissingLayer;
        return out;
    }
    std::vector<double> norms;
    const int32_t cap = std::min(sample_cap, kHardMaxSamples);
    if (trace_ok) {
        const int32_t n = std::min(hp.trace_samples, cap);
        if (n < 2) {
            out.status = Status::NoDataDegenerate;
            return out;
        }
        norms.reserve(static_cast<size_t>(n));
        for (int32_t k = 0; k < n; ++k) {
            const double * h = hp.trace_h + static_cast<size_t>(k) * dim;
            const double * f = hp.trace_f + static_cast<size_t>(k) * dim;
            double sq = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                const double r = f[i] - h[i];
                if (!finite(r)) {
                    out.status = Status::NoDataNonFinite;
                    return out;
                }
                sq += r * r;
            }
            norms.push_back(std::sqrt(sq));
        }
        out.evals = n;
        out.samples = n;
        out.norms = norms;
    } else {
        std::vector<double> h(hp.h0, hp.h0 + dim);
        std::vector<double> f(static_cast<size_t>(dim));
        const int32_t n = std::max(1, std::min(sample_cap, kHardMaxSamples));
        norms.reserve(static_cast<size_t>(n));
        for (int32_t k = 0; k < n; ++k) {
            const int32_t rc = hp.eval(h.data(), f.data(), dim, hp.ctx);
            ++out.evals;
            if (rc != 0) {
                out.status = Status::NoDataOperatorError;
                return out;
            }
            double sq = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                if (!finite(f[static_cast<size_t>(i)])) {
                    out.status = Status::NoDataNonFinite;
                    return out;
                }
                const double r = f[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
                sq += r * r;
            }
            norms.push_back(std::sqrt(sq));
            h = f;
        }
        out.samples = n;
        out.norms = norms;
    }
    if (norms.size() < 2) {
        out.status = Status::NoDataDegenerate;
        return out;
    }
    out.residual0 = norms.front();
    out.final_residual = norms.back();
    if (!finite(out.residual0) || !finite(out.final_residual) ||
        !(out.residual0 >= contraction_floor * 0.0)) {
        out.status = Status::NoDataNonFinite;
        return out;
    }
    out.status = Status::Ok;
    out.ok = true;
    return out;
}

} // namespace

static MeasurementSet measure_layer_map_unsealed(const LayerMap & map,
                                 const LayerMeasurementConfig & mcfg,
                                 const AllocatorConfig & cfg) {
    MeasurementSet set;
    set.evidence_label = mcfg.evidence_label;
    set.model_id = map.model_id;
    set.model_sha256 = map.model_sha256;
    set.source = map.source;
    set.provenance = map.provenance;
    const int32_t n = static_cast<int32_t>(map.layers.size());
    set.n_layers = n;
    set.layers.resize(static_cast<size_t>(n));
    set.estimates.resize(static_cast<size_t>(n));

    auto fail_all = [&](Status st, const char * reason) {
        set.status = st;
        set.reason = reason;
        for (int32_t i = 0; i < n; ++i) {
            LayerMeasurement & lm = set.layers[static_cast<size_t>(i)];
            lm.layer = i;
            lm.status = st;
            lm.reason = reason;
            LayerEstimate & e = set.estimates[static_cast<size_t>(i)];
            e.layer = i;
            e.status = st;
            e.nodata = status_is_nodata(st);
            e.red = status_is_red(st);
            e.basis = reason;
            for (int32_t d = 0; d <= kMaxDepth; ++d) {
                e.forward_error_fixed[d] = kNotAvailable;
                e.forward_error_ref[d] = kNotAvailable;
                e.forward_residual[d] = kNotAvailable;
            }
        }
        set.nodata_layers = n;
        return set;
    };

    if (!config_valid(cfg)) {
        MeasurementSet out = fail_all(Status::NoDataInvalidConfig, "NODATA:invalid-config");
        out.evidence_label = mcfg.evidence_label; out.model_id = map.model_id;
        out.model_sha256 = map.model_sha256; out.source = map.source; out.provenance = map.provenance;
        return out;
    }
    if (!measurement_config_valid(mcfg)) {
        MeasurementSet out = fail_all(Status::NoDataInvalidConfig, measurement_config_reason(mcfg));
        out.evidence_label = mcfg.evidence_label; out.model_id = map.model_id;
        out.model_sha256 = map.model_sha256; out.source = map.source; out.provenance = map.provenance;
        return out;
    }
    if (n < 1 || n > mcfg.max_layers || n > kHardMaxLayers) {
        MeasurementSet out = fail_all(Status::NoDataInvalidConfig, "NODATA:layer-map-size");
        out.evidence_label = mcfg.evidence_label; out.model_id = map.model_id;
        out.model_sha256 = map.model_sha256; out.source = map.source; out.provenance = map.provenance;
        return out;
    }

    const int32_t cal_samples = std::min(mcfg.calibration_samples, kHardMaxSamples);
    const int32_t hold_samples = std::min(mcfg.holdout_samples, kHardMaxSamples);
    int64_t total_evals = 0;
    bool any_red_div = false, any_red_stall = false, any_budget = false, any_nonfinite = false;
    bool any_missing = false, any_degenerate = false, any_operator = false;

    for (int32_t i = 0; i < n; ++i) {
        LayerMeasurement & lm = set.layers[static_cast<size_t>(i)];
        LayerEstimate & e = set.estimates[static_cast<size_t>(i)];
        lm.layer = i;
        e.layer = i;
        for (int32_t d = 0; d <= kMaxDepth; ++d) {
            e.forward_error_fixed[d] = kNotAvailable;
            e.forward_error_ref[d] = kNotAvailable;
            e.forward_residual[d] = kNotAvailable;
        }
        auto fail_layer = [&](Status st, const char * reason, const char * basis) {
            lm.status = st;
            lm.reason = reason;
            lm.basis = basis;
            e.status = st;
            e.nodata = status_is_nodata(st);
            e.red = status_is_red(st);
            if (st == Status::RedDivergence) { e.diverging = true; any_red_div = true; }
            if (st == Status::RedStalled) any_red_stall = true;
            if (st == Status::NoDataBudgetExhausted) any_budget = true;
            if (st == Status::NoDataNonFinite) any_nonfinite = true;
            if (st == Status::NoDataMissingLayer) any_missing = true;
            if (st == Status::NoDataDegenerate) any_degenerate = true;
            if (st == Status::NoDataOperatorError) any_operator = true;
            ++set.nodata_layers;
        };

        const LayerProbe & cal = map.layers[static_cast<size_t>(i)];
        if (cal.dim <= 0 || cal.dim > kHardMaxDim) {
            fail_layer(Status::NoDataInvalidConfig, "NODATA:invalid-config", "invalid-dim");
            continue;
        }
        const int32_t dim = cal.dim;
        lm.dim = dim;
        e.dim = dim;
        int32_t cal_trace_samples = 0;
        const ProbeKind cal_kind = probe_kind(cal, &cal_trace_samples);
        if (cal_kind == ProbeKind::Missing) {
            fail_layer(Status::NoDataMissingLayer, "NODATA:missing-layer",
                       "missing-calibration-source");
            continue;
        }
        if (cal.h0 != nullptr && cal.h0_len != dim) {
            fail_layer(Status::NoDataInvalidConfig, "NODATA:invalid-config", "invalid-h0");
            continue;
        }
        lm.source_kind = (cal_kind == ProbeKind::Trace) ? "trace" : "operator";

        const int32_t planned_cal = (cal_kind == ProbeKind::Trace)
            ? std::min(cal_trace_samples, cal_samples + 1) : cal_samples;
        if (planned_cal < 2) {
            fail_layer(Status::NoDataDegenerate, "NODATA:degenerate-trace",
                       "too-few-calibration-samples");
            continue;
        }

        const bool holdout_present = i < static_cast<int32_t>(map.holdout.size());
        ProbeKind hold_kind = ProbeKind::Missing;
        int32_t hold_trace_samples = 0;
        int32_t planned_hold = 0;
        if (holdout_present) {
            const LayerProbe & hp = map.holdout[static_cast<size_t>(i)];
            if (hp.dim != 0 && hp.dim != dim) {
                fail_layer(Status::NoDataInvalidConfig, "NODATA:invalid-config",
                           "holdout-dim-mismatch");
                continue;
            }
            hold_kind = probe_kind(hp, &hold_trace_samples);
            if (hold_kind != ProbeKind::Missing) {
                planned_hold = (hold_kind == ProbeKind::Trace)
                    ? std::min(hold_trace_samples, hold_samples) : hold_samples;
                if (planned_hold < 2 && hold_kind == ProbeKind::Trace) {
                    fail_layer(Status::NoDataDegenerate, "NODATA:degenerate-trace",
                               "too-few-holdout-samples");
                    continue;
                }
            }
        }
        if (hold_kind == ProbeKind::Missing && mcfg.require_holdout) {
            fail_layer(Status::NoDataMissingLayer, "NODATA:holdout-missing", "holdout-missing");
            continue;
        }
        const int32_t planned_total = planned_cal + planned_hold;
        if (planned_total > mcfg.max_probe_evals_per_layer) {
            fail_layer(Status::NoDataBudgetExhausted, "NODATA:probe-budget-exceeded",
                       "per-layer-probe-budget");
            continue;
        }
        if (total_evals + static_cast<int64_t>(planned_total) > mcfg.max_total_probe_evals) {
            fail_layer(Status::NoDataBudgetExhausted, "NODATA:probe-budget-exceeded",
                       "total-probe-budget");
            continue;
        }

        AllocatorConfig cal_cfg = cfg;
        cal_cfg.probe_samples = cal_samples;
        LayerEstimate est = estimate_layer(cal, cal_cfg);
        const int32_t cal_used = (cal_kind == ProbeKind::Trace)
            ? est.samples_used : static_cast<int32_t>(est.probe_evaluations);
        lm.calibration_evals = std::max(0, cal_used);
        lm.calibration_samples_used = est.samples_used;
        lm.calibration_residual0 = est.residual0;
        lm.calibration_final_residual = est.final_residual;
        e = est;
        e.layer = i;
        if (status_is_red(est.status)) {
            lm.status = est.status;
            lm.reason = status_reason(est.status);
            lm.basis = est.basis;
            if (est.status == Status::RedDivergence) { any_red_div = true; e.diverging = true; }
            if (est.status == Status::RedStalled) any_red_stall = true;
            e.nodata = false;
            e.red = true;
            ++set.red_layers;
            total_evals += lm.calibration_evals;
            set.calibration_evals += lm.calibration_evals;
            continue;
        }
        if (!status_ok(est.status)) {
            lm.status = est.status;
            lm.reason = status_reason(est.status);
            lm.basis = est.basis;
            e.nodata = true;
            ++set.nodata_layers;
            if (est.status == Status::NoDataNonFinite) any_nonfinite = true;
            else if (est.status == Status::NoDataMissingLayer) any_missing = true;
            else if (est.status == Status::NoDataDegenerate) any_degenerate = true;
            else if (est.status == Status::NoDataOperatorError) any_operator = true;
            total_evals += lm.calibration_evals;
            set.calibration_evals += lm.calibration_evals;
            continue;
        }

        // Non-zero residual calibration estimate can be validated on holdout.
        HoldoutResiduals hr;
        if (hold_kind != ProbeKind::Missing) {
            const LayerProbe & hp = map.holdout[static_cast<size_t>(i)];
            hr = run_holdout(hp, dim, hold_samples, cfg.contraction_floor);
            lm.holdout_evals = hr.evals;
            lm.holdout_samples_used = hr.samples;
            total_evals += lm.holdout_evals;
            set.holdout_evals += lm.holdout_evals;
            lm.holdout_residual0 = hr.residual0;
            lm.holdout_final_residual = hr.final_residual;
            if (!hr.ok) {
                Status st = hr.status;
                const char * reason = status_reason(st);
                if (st == Status::NoDataMissingLayer) reason = "NODATA:holdout-missing";
                else if (st == Status::NoDataOperatorError) reason = "NODATA:operator-error";
                else if (st == Status::NoDataNonFinite) reason = "NODATA:non-finite";
                fail_layer(st, reason, "holdout-evaluation");
                e.basis = lm.basis;
                continue;
            }
        } else {
            // require_holdout == false: measurement is unvalidated; mark explicitly.
            lm.holdout_ok = false;
            lm.holdout_ratio = kNotAvailable;
            lm.holdout_rel_error = kNotAvailable;
            lm.calibration_scale = 1.0;
            e.forward_calibration = 1.0;
            // e remains usable; status OK but holdout_ok false (honest).
            total_evals += lm.calibration_evals;
            set.calibration_evals += lm.calibration_evals;
            lm.status = Status::Ok;
            lm.reason = "OK:ok";
            lm.basis = est.basis + "-no-holdout-requested";
            e.basis = lm.basis;
            continue;
        }

        // Compare holdout observed residual RMS to the model forward residual
        // prediction, scaled to the disjoint holdout anchor residual magnitude.
        // Optional P2-A3 multi-depth shape validation averages relative error
        // and RMS ratio over every holdout residual depth (phase-robust).
        const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
        const double obs_rms = hr.final_residual * inv_sqrt_dim;
        const double hold_idx = std::max(1, hr.samples - 1);
        const int32_t depth_idx = std::min<int32_t>(kMaxDepth, static_cast<int32_t>(hold_idx));
        double pred_rms = kNotAvailable;
        double anchor_scale = kNotAvailable;
        if (est.residual0 == 0.0) {
            pred_rms = 0.0;
            anchor_scale = 1.0;
        } else if (est.residual0 > 0.0 && est.forward_available) {
            anchor_scale = hr.residual0 / est.residual0;
            const double base = forward_at(est.forward_residual, depth_idx);
            if (finite(anchor_scale) && finite(base)) pred_rms = base * anchor_scale;
        }
        lm.predicted_holdout_residual = pred_rms;
        const double eps = cfg.contraction_floor;
        double ratio = kNotAvailable;
        double rel_err = kNotAvailable;
        if (mcfg.holdout_multi_depth && est.forward_available &&
            est.residual0 > 0.0 && finite(anchor_scale) &&
            static_cast<int32_t>(hr.norms.size()) >= 2) {
            const int32_t dmax = std::min<int32_t>(kMaxDepth, hr.samples - 1);
            double rel_sq = 0.0;
            double obs_sq = 0.0, pred_sq = 0.0;
            int32_t cnt = 0;
            for (int32_t d = 1; d <= dmax; ++d) {
                const double obs_d = hr.norms[static_cast<size_t>(d)] * inv_sqrt_dim;
                const double base_d = forward_at(est.forward_residual, d);
                if (!finite(obs_d) || !finite(base_d)) { cnt = 0; break; }
                const double pred_d = base_d * anchor_scale;
                const double denom = std::max(std::max(obs_d, pred_d), eps);
                rel_sq += std::pow((obs_d - pred_d) / denom, 2.0);
                obs_sq += obs_d * obs_d;
                pred_sq += pred_d * pred_d;
                ++cnt;
            }
            if (cnt > 0) {
                rel_err = std::sqrt(rel_sq / static_cast<double>(cnt));
                if (obs_sq > eps * eps && pred_sq > eps * eps)
                    ratio = std::sqrt(obs_sq / pred_sq);
                else if (obs_sq <= eps * eps && pred_sq <= eps * eps) ratio = 1.0;
            }
        } else if (finite(pred_rms) && finite(obs_rms) && (pred_rms > eps || obs_rms > eps)) {
            if (pred_rms > eps) ratio = obs_rms / pred_rms;
            else ratio = 1e6;
            const double denom = std::max(std::max(obs_rms, pred_rms), eps);
            rel_err = std::fabs(obs_rms - pred_rms) / denom;
        } else if (finite(pred_rms) && finite(obs_rms)) {
            ratio = 1.0;
            rel_err = 0.0;
        }
        lm.holdout_ratio = ratio;
        lm.holdout_rel_error = rel_err;
        if (!finite(rel_err) || !finite(ratio)) {
            fail_layer(Status::NoDataNonFinite, "NODATA:non-finite", "holdout-non-finite");
            e.basis = lm.basis;
            continue;
        }
        if (rel_err > mcfg.holdout_rel_error_ceiling) {
            fail_layer(Status::NoDataDegenerate, "NODATA:holdout-mismatch",
                       "holdout-model-mismatch");
            e.basis = lm.basis;
            continue;
        }
        double scale = 1.0;
        if (mcfg.apply_holdout_calibration) {
            double raw_scale = ratio;
            if (mcfg.holdout_calibration_exponent != 1.0) {
                raw_scale = (ratio > 0.0 && finite(ratio))
                        ? std::pow(ratio, mcfg.holdout_calibration_exponent)
                        : 0.0;
            }
            scale = clampd(raw_scale, mcfg.calibration_scale_lo, mcfg.calibration_scale_hi);
            if (!finite(scale)) scale = 1.0;
            for (int32_t d = 0; d <= kMaxDepth; ++d) {
                if (finite(e.forward_error_fixed[d])) e.forward_error_fixed[d] *= scale;
                if (finite(e.forward_error_ref[d])) e.forward_error_ref[d] *= scale;
                if (finite(e.forward_residual[d])) e.forward_residual[d] *= scale;
            }
        }
        e.forward_calibration = e.forward_calibration * scale;
        lm.calibration_scale = scale;
        lm.holdout_ok = true;
        lm.converged = obs_rms <= cfg.target_tol;
        lm.status = Status::Ok;
        lm.reason = "OK:ok";
        lm.basis = est.basis + "-holdout-validated";
        e.basis = lm.basis;
        e.nodata = false;
        e.status = Status::Ok;
        total_evals += lm.calibration_evals;
        set.calibration_evals += lm.calibration_evals;
    }

    if (any_red_div) { set.status = Status::RedDivergence; set.reason = status_reason(set.status); }
    else if (any_red_stall) { set.status = Status::RedStalled; set.reason = status_reason(set.status); }
    else if (any_budget) { set.status = Status::NoDataBudgetExhausted; set.reason = "NODATA:probe-budget-exceeded"; }
    else if (any_nonfinite) { set.status = Status::NoDataNonFinite; set.reason = status_reason(set.status); }
    else if (any_operator) { set.status = Status::NoDataOperatorError; set.reason = status_reason(set.status); }
    else if (any_missing) { set.status = Status::NoDataMissingLayer; set.reason = "NODATA:holdout-missing"; }
    else if (any_degenerate) { set.status = Status::NoDataDegenerate; set.reason = "NODATA:holdout-mismatch"; }
    else { set.status = Status::Ok; set.reason = "OK:ok"; }
    return set;
}

namespace {

std::string measurement_layer_json(const LayerMeasurement & m) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "layer", std::to_string(m.layer));
    append_kv(o, f, "status", j_str(status_reason(m.status)));
    append_kv(o, f, "reason", j_str(m.reason));
    append_kv(o, f, "basis", j_str(m.basis));
    append_kv(o, f, "source_kind", j_str(m.source_kind));
    append_kv(o, f, "dim", std::to_string(m.dim));
    append_kv(o, f, "calibration_evals", std::to_string(m.calibration_evals));
    append_kv(o, f, "holdout_evals", std::to_string(m.holdout_evals));
    append_kv(o, f, "calibration_samples_used", std::to_string(m.calibration_samples_used));
    append_kv(o, f, "holdout_samples_used", std::to_string(m.holdout_samples_used));
    append_kv(o, f, "calibration_residual0", j_num(m.calibration_residual0));
    append_kv(o, f, "calibration_final_residual", j_num(m.calibration_final_residual));
    append_kv(o, f, "holdout_residual0", j_num(m.holdout_residual0));
    append_kv(o, f, "holdout_final_residual", j_num(m.holdout_final_residual));
    append_kv(o, f, "predicted_holdout_residual", j_num(m.predicted_holdout_residual));
    append_kv(o, f, "holdout_ratio", j_num(m.holdout_ratio));
    append_kv(o, f, "holdout_rel_error", j_num(m.holdout_rel_error));
    append_kv(o, f, "calibration_scale", j_num(m.calibration_scale));
    append_kv(o, f, "holdout_ok", j_bool(m.holdout_ok));
    append_kv(o, f, "converged", j_bool(m.converged));
    o += "}";
    return o;
}

} // namespace


MeasurementSet measure_layer_map(const LayerMap & map,
                                 const LayerMeasurementConfig & mcfg,
                                 const AllocatorConfig & cfg) {
    MeasurementSet set = measure_layer_map_unsealed(map, mcfg, cfg);
    set.canonical_json = canonical_json(set);
    set.receipt_sha256 = sha256_bytes(set.canonical_json.data(), set.canonical_json.size());
    return set;
}

std::string canonical_json(const MeasurementSet & set) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "schema", "\"cyber-llama.loop-layer-measurement.v1\"");
    append_kv(o, f, "execution_class", j_str(execution_class()));
    append_kv(o, f, "evidence_label", j_str(set.evidence_label));
    append_kv(o, f, "status", j_str(status_reason(set.status)));
    append_kv(o, f, "reason", j_str(set.reason));
    append_kv(o, f, "n_layers", std::to_string(set.n_layers));
    append_kv(o, f, "calibration_evals", std::to_string(set.calibration_evals));
    append_kv(o, f, "holdout_evals", std::to_string(set.holdout_evals));
    append_kv(o, f, "nodata_layers", std::to_string(set.nodata_layers));
    append_kv(o, f, "red_layers", std::to_string(set.red_layers));
    append_kv(o, f, "model_id", j_str(set.model_id));
    append_kv(o, f, "model_sha256", j_str(set.model_sha256));
    append_kv(o, f, "source", j_str(set.source));
    append_kv(o, f, "provenance", j_str(set.provenance));
    std::string layers = "[";
    for (size_t i = 0; i < set.layers.size(); ++i) {
        if (i) layers += ",";
        layers += measurement_layer_json(set.layers[i]);
    }
    layers += "]";
    append_kv(o, f, "layers", layers);
    o += "}";
    return o;
}

std::string measurement_receipt_sha256(const MeasurementSet & set) {
    const std::string c = canonical_json(set);
    return sha256_bytes(c.data(), c.size());
}

bool verify_measurement_receipt(const MeasurementSet & set) noexcept {
    try {
        const std::string & hex = set.receipt_sha256;
        if (hex.size() != 64u) return false;
        for (char ch : hex) {
            const bool digit = ch >= '0' && ch <= '9';
            const bool lower = ch >= 'a' && ch <= 'f';
            if (!digit && !lower) return false;
        }
        if (set.canonical_json.find(
                "\"schema\":\"cyber-llama.loop-layer-measurement.v1\"") == std::string::npos) {
            return false;
        }
        const std::string canonical = canonical_json(set);
        if (canonical != set.canonical_json) return false;
        return sha256_bytes(canonical.data(), canonical.size()) == hex;
    } catch (...) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// P2-A4 runtime adapter: consumes RuntimeDepthPlan in the per-layer loop
// runtime path. Opt-in, deterministic, fail-closed.
// ---------------------------------------------------------------------------

namespace {

bool parse_i32_strict(const std::string & s, int32_t & out) noexcept {
    if (s.empty() || s.size() > 12u) return false;
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') {
        neg = true;
        i = 1;
        if (s.size() == 1u) return false;
    } else if (s[0] == '+') {
        i = 1;
        if (s.size() == 1u) return false;
    }
    int64_t v = 0;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
        if (v > 2147483648LL) return false;
    }
    if (neg) v = -v;
    if (v < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool split_fields(const std::string & s, char sep, std::vector<std::string> & out) {
    out.clear();
    size_t pos = 0;
    while (true) {
        const size_t next = s.find(sep, pos);
        if (next == std::string::npos) {
            out.push_back(s.substr(pos));
            break;
        }
        out.push_back(s.substr(pos, next - pos));
        pos = next + 1;
        if (out.size() > 256u) return false;
    }
    return true;
}

RuntimeDepthPlan parse_fail(Status st, const char * reason) {
    RuntimeDepthPlan out;
    out.status = st;
    out.reason = reason;
    out.schedule.clear();
    out.used_budget = 0;
    out.n_layers = 0;
    return out;
}

} // namespace

std::string serialize_runtime_depth_plan(const RuntimeDepthPlan & plan) {
    if (!status_ok(plan.status)) return std::string();
    if (plan.schedule.empty() || plan.schedule.size() > static_cast<size_t>(kHardMaxLayers)) {
        return std::string();
    }
    if (plan.used_budget < 0 || plan.used_budget > kHardMaxBudget ||
        plan.total_budget < 0 || plan.total_budget > kHardMaxBudget) {
        return std::string();
    }
    std::ostringstream o;
    o << "CRP1;n_layers=" << plan.schedule.size()
      << ";total_budget=" << plan.total_budget
      << ";used_budget=" << plan.used_budget
      << ";sched=";
    for (size_t i = 0; i < plan.schedule.size(); ++i) {
        if (i) o << ',';
        const auto & s = plan.schedule[i];
        o << s.layer << ':' << static_cast<int32_t>(s.mode) << ':' << s.depth << ':' << s.evals;
    }
    return o.str();
}

RuntimeDepthPlan parse_runtime_depth_plan_text(const std::string & text) {
    if (text.empty() || text.size() > 65536u) {
        return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-parse");
    }
    std::vector<std::string> parts;
    if (!split_fields(text, ';', parts) || parts.size() != 5u || parts[0] != "CRP1") {
        return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-parse");
    }
    int32_t n_layers = 0, total_budget = 0, used_budget = 0;
    bool seen_n = false, seen_t = false, seen_u = false, seen_s = false;
    std::string sched_text;
    for (size_t i = 1; i < parts.size(); ++i) {
        const size_t eq = parts[i].find('=');
        if (eq == std::string::npos || eq == 0u) {
            return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
        }
        const std::string key = parts[i].substr(0, eq);
        const std::string val = parts[i].substr(eq + 1);
        if (key == "n_layers") {
            if (seen_n || !parse_i32_strict(val, n_layers)) {
                return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
            }
            seen_n = true;
        } else if (key == "total_budget") {
            if (seen_t || !parse_i32_strict(val, total_budget)) {
                return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
            }
            seen_t = true;
        } else if (key == "used_budget") {
            if (seen_u || !parse_i32_strict(val, used_budget)) {
                return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
            }
            seen_u = true;
        } else if (key == "sched") {
            if (seen_s || val.empty()) {
                return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
            }
            sched_text = val;
            seen_s = true;
        } else {
            return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
        }
    }
    if (!seen_n || !seen_t || !seen_u || !seen_s) {
        return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
    }
    if (n_layers < 1 || n_layers > kHardMaxLayers || total_budget < 0 ||
        total_budget > kHardMaxBudget || used_budget < 0 || used_budget > kHardMaxBudget) {
        return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
    }
    std::vector<std::string> entries;
    if (!split_fields(sched_text, ',', entries) ||
        entries.size() != static_cast<size_t>(n_layers)) {
        return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-schema");
    }
    RuntimeDepthPlan out;
    out.status = Status::Ok;
    out.reason = "OK:ok";
    out.strategy = "serialized-runtime-plan";
    out.n_layers = n_layers;
    out.total_budget = total_budget;
    out.live_runtime_supported = true;
    out.live_runtime_reason = "OK:runtime-adapter-ready";
    out.schedule.reserve(entries.size());
    std::vector<int32_t> seen;
    int64_t sum_evals = 0;
    for (const std::string & ent : entries) {
        std::vector<std::string> f;
        if (!split_fields(ent, ':', f) || f.size() != 4u) {
            return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-parse");
        }
        int32_t layer = 0, mode = 0, depth = 0, evals = 0;
        if (!parse_i32_strict(f[0], layer) || !parse_i32_strict(f[1], mode) ||
            !parse_i32_strict(f[2], depth) || !parse_i32_strict(f[3], evals)) {
            return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-parse");
        }
        if (layer < 0 || layer >= kHardMaxLayers) {
            return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-out-of-range");
        }
        if (mode < 0 || mode > 4) {
            return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-mode");
        }
        if (depth < kMinDepth || depth > kMaxDepth) {
            return parse_fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-depth");
        }
        for (int32_t prior : seen) {
            if (prior == layer) {
                return parse_fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan-duplicate-layer");
            }
        }
        seen.push_back(layer);
        const int32_t epp = mode_evaluations_per_pass(static_cast<LayerMode>(mode));
        if (evals <= 0 || static_cast<int64_t>(evals) != static_cast<int64_t>(depth) * epp) {
            return parse_fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan-evals");
        }
        sum_evals += evals;
        if (sum_evals > used_budget || sum_evals > total_budget ||
            sum_evals > kHardMaxBudget) {
            return parse_fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-budget-exceeded");
        }
        RuntimeLayerSchedule rs;
        rs.layer = layer;
        rs.mode = static_cast<LayerMode>(mode);
        rs.depth = depth;
        rs.evals_per_pass = epp;
        rs.evals = evals;
        out.schedule.push_back(rs);
    }
    if (sum_evals != used_budget) {
        return parse_fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-budget-mismatch");
    }
    out.used_budget = used_budget;
    return out;
}

RuntimeLayerPlan validate_runtime_depth_plan_for_graph(
        const RuntimeDepthPlan & plan,
        const RuntimeGraphConfig & cfg) {
    RuntimeLayerPlan out;
    auto fail = [&](Status st, const char * reason) {
        out.status = st;
        out.reason = reason;
        out.depth.clear();
        out.mode.clear();
        out.evals.clear();
        out.scheduled.clear();
        out.n_scheduled = 0;
        out.scheduled_evals = 0;
        out.graph_total_evals = 0;
        return out;
    };
    if (cfg.n_layer < 1 || cfg.n_layer > kHardMaxLayers) {
        return fail(Status::NoDataInvalidConfig, "NODATA:invalid-config");
    }
    if (!finite(cfg.anchor_weight) || cfg.anchor_weight < 0.0 || cfg.anchor_weight > 1.0) {
        return fail(Status::NoDataInvalidConfig, "NODATA:anchor-weight");
    }
    if (cfg.max_total_evals < 0 || cfg.max_total_evals > kHardMaxBudget) {
        return fail(Status::NoDataInvalidConfig, "NODATA:budget-range");
    }
    if (cfg.coverage == RuntimePlanCoverage::ExplicitCoreRange) {
        if (cfg.core_start < 0 || cfg.core_end > cfg.n_layer || cfg.core_start >= cfg.core_end) {
            return fail(Status::NoDataInvalidConfig, "NODATA:core-bounds-invalid");
        }
    }
    if (!status_ok(plan.status)) {
        const std::string r = plan.reason.empty() ? std::string("NODATA:invalid-plan") : plan.reason;
        out.status = plan.status;
        out.reason = r;
        return out;
    }
    if (plan.schedule.empty() ||
        plan.schedule.size() > static_cast<size_t>(kHardMaxLayers)) {
        return fail(Status::NoDataMissingLayer, "NODATA:invalid-plan-layer-count");
    }
    if (plan.used_budget < 0 || plan.total_budget < 0 ||
        plan.used_budget > plan.total_budget || plan.total_budget > kHardMaxBudget) {
        return fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-budget-exceeded");
    }
    const int32_t cap = cfg.max_total_evals > 0 ? cfg.max_total_evals : plan.total_budget;
    if (cap > kHardMaxBudget) return fail(Status::NoDataInvalidConfig, "NODATA:budget-range");

    out.n_layer = cfg.n_layer;
    out.total_budget = plan.total_budget;
    out.depth.assign(static_cast<size_t>(cfg.n_layer), 1);
    out.mode.assign(static_cast<size_t>(cfg.n_layer), static_cast<int32_t>(LayerMode::Banach));
    out.evals.assign(static_cast<size_t>(cfg.n_layer), 1);
    out.scheduled.assign(static_cast<size_t>(cfg.n_layer), 0);
    int64_t sched_sum = 0;
    for (const auto & s : plan.schedule) {
        if (s.layer < 0 || s.layer >= cfg.n_layer) {
            return fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-out-of-range");
        }
        const int32_t m = static_cast<int32_t>(s.mode);
        if (m < 0 || m > 4) {
            return fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-mode");
        }
        if (m != static_cast<int32_t>(LayerMode::Banach) &&
            m != static_cast<int32_t>(LayerMode::Anchored)) {
            return fail(Status::NoDataInvalidConfig, "NODATA:runtime-mode-unsupported");
        }
        if (s.depth < kMinDepth || s.depth > kMaxDepth) {
            return fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-depth");
        }
        if (out.scheduled[static_cast<size_t>(s.layer)] != 0) {
            return fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan-duplicate-layer");
        }
        const int32_t epp = mode_evaluations_per_pass(s.mode);
        if (s.evals_per_pass != epp || s.evals <= 0 ||
            static_cast<int64_t>(s.evals) != static_cast<int64_t>(s.depth) * epp) {
            return fail(Status::NoDataInvalidConfig, "NODATA:invalid-plan-evals");
        }
        sched_sum += s.evals;
        if (sched_sum > plan.used_budget || sched_sum > cap) {
            return fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-budget-exceeded");
        }
        out.scheduled[static_cast<size_t>(s.layer)] = 1;
        out.depth[static_cast<size_t>(s.layer)] = s.depth;
        out.mode[static_cast<size_t>(s.layer)] = m;
        out.evals[static_cast<size_t>(s.layer)] = s.evals;
        out.n_scheduled++;
        if (s.depth > out.max_depth) out.max_depth = s.depth;
    }
    if (sched_sum != plan.used_budget) {
        return fail(Status::NoDataInvalidConfig, "NODATA:runtime-plan-budget-mismatch");
    }
    if (sched_sum > cap) {
        return fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-budget-exceeded");
    }
    if (cfg.coverage == RuntimePlanCoverage::FullModel) {
        for (int32_t l = 0; l < cfg.n_layer; ++l) {
            if (out.scheduled[static_cast<size_t>(l)] == 0) {
                return fail(Status::NoDataMissingLayer, "NODATA:runtime-plan-missing-layer");
            }
        }
    } else if (cfg.coverage == RuntimePlanCoverage::ExplicitCoreRange) {
        for (int32_t l = cfg.core_start; l < cfg.core_end; ++l) {
            if (out.scheduled[static_cast<size_t>(l)] == 0) {
                return fail(Status::NoDataMissingLayer, "NODATA:runtime-plan-missing-layer");
            }
        }
    }
    int64_t total = 0;
    for (int32_t l = 0; l < cfg.n_layer; ++l) {
        total += out.evals[static_cast<size_t>(l)];
        if (total > kHardMaxBudget) {
            return fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-budget-exceeded");
        }
    }
    out.scheduled_evals = static_cast<int32_t>(sched_sum);
    out.graph_total_evals = static_cast<int32_t>(total);
    if (out.max_depth < 1) out.max_depth = 1;
    out.status = Status::Ok;
    out.reason = "OK:ok";
    return out;
}

namespace {

bool read_plan_env_text(std::string & text) {
    const char * env = std::getenv(kRuntimePlanEnvVar);
    if (!env || *env == '\0') return false;
    std::string raw(env);
    if (raw[0] == '@') {
        const std::string path = raw.substr(1);
        if (path.empty()) return false;
        std::ifstream f(path);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        text = ss.str();
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r' ||
                                 text.back() == ' ' || text.back() == '\t')) {
            text.pop_back();
        }
        return !text.empty();
    }
    text = raw;
    return true;
}

bool env_budget_override(int32_t & out) {
    out = 0;
    const char * env = std::getenv(kRuntimeBudgetEnvVar);
    if (!env || *env == '\0') return true;
    int32_t v = 0;
    if (!parse_i32_strict(std::string(env), v) || v < 0 || v > kHardMaxBudget) return false;
    out = v;
    return true;
}

bool env_layer_plan_impl(int32_t n_layer, int32_t global_loop_mode,
                         int32_t global_loop_n_loops, bool & present,
                         RuntimeLayerPlan & out, std::string & reason) {
    present = false;
    out = RuntimeLayerPlan{};
    std::string text;
    if (!read_plan_env_text(text)) {
        const char * env = std::getenv(kRuntimePlanEnvVar);
        if (env && *env != '\0') {
            // Env was set but unreadable/empty file.
            out.status = Status::NoDataInvalidConfig;
            out.reason = "NODATA:runtime-plan-parse";
            reason = out.reason;
            return false;
        }
        out.status = Status::NoDataMissingLayer;
        out.reason = "NODATA:runtime-plan-inactive";
        reason = out.reason;
        return true;
    }
    present = true;
    if (global_loop_mode != 0 && global_loop_n_loops > 1) {
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:runtime-plan-loop-conflict";
        reason = out.reason;
        return false;
    }
    int32_t budget_override = 0;
    if (!env_budget_override(budget_override)) {
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:runtime-plan-budget-env";
        reason = out.reason;
        return false;
    }
    const RuntimeDepthPlan parsed = parse_runtime_depth_plan_text(text);
    RuntimeGraphConfig cfg;
    cfg.n_layer = n_layer;
    cfg.max_total_evals = budget_override;
    cfg.coverage = RuntimePlanCoverage::ScheduledLayersOnly;
    out = validate_runtime_depth_plan_for_graph(parsed, cfg);
    if (!status_ok(out.status)) {
        reason = out.reason;
        return false;
    }
    reason = "OK:ok";
    return true;
}

} // namespace

bool runtime_env_plan_check(int32_t n_layer,
                           int32_t global_loop_mode,
                           int32_t global_loop_n_loops,
                           bool & active,
                           int32_t & graph_total_evals,
                           std::string & reason_out) {
    try {
        RuntimeLayerPlan plan;
        std::string reason;
        bool present = false;
        const bool ok = env_layer_plan_impl(n_layer, global_loop_mode,
                                            global_loop_n_loops, present, plan, reason);
        active = present && ok;
        graph_total_evals = ok && present ? plan.graph_total_evals : 0;
        reason_out = reason;
        return ok;
    } catch (...) {
        active = false;
        graph_total_evals = 0;
        reason_out = "NODATA:runtime-plan-parse-error";
        return false;
    }
}

RuntimeLayerPlan runtime_env_layer_plan(int32_t n_layer,
                                        int32_t global_loop_mode,
                                        int32_t global_loop_n_loops,
                                        int32_t budget_cap_override) {
    RuntimeLayerPlan out;
    std::string text;
    if (!read_plan_env_text(text)) {
        out.status = Status::NoDataMissingLayer;
        out.reason = "NODATA:runtime-plan-inactive";
        return out;
    }
    if (global_loop_mode != 0 && global_loop_n_loops > 1) {
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:runtime-plan-loop-conflict";
        return out;
    }
    int32_t budget_override = 0;
    if (!env_budget_override(budget_override)) {
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:runtime-plan-budget-env";
        return out;
    }
    if (budget_cap_override > 0) budget_override = budget_cap_override;
    const RuntimeDepthPlan parsed = parse_runtime_depth_plan_text(text);
    RuntimeGraphConfig cfg;
    cfg.n_layer = n_layer;
    cfg.max_total_evals = budget_override;
    cfg.coverage = RuntimePlanCoverage::ScheduledLayersOnly;
    return validate_runtime_depth_plan_for_graph(parsed, cfg);
}

RuntimeExecutionResult execute_runtime_layer_plan(
        const RuntimeLayerPlan & plan,
        const RuntimeGraphConfig & cfg,
        int32_t dim,
        const std::vector<double> & h0,
        RuntimeApplyFn apply,
        void * ctx) {
    RuntimeExecutionResult out;
    auto fail = [&](Status st, const char * reason) {
        out.status = st;
        out.reason = reason;
        return out;
    };
    if (!status_ok(plan.status)) {
        out.status = plan.status;
        out.reason = plan.reason.empty() ? "NODATA:invalid-plan" : plan.reason;
        return out;
    }
    if (cfg.n_layer != plan.n_layer || cfg.n_layer < 1 ||
        cfg.n_layer > kHardMaxLayers || !apply) {
        return fail(Status::NoDataInvalidConfig, "NODATA:invalid-config");
    }
    if (!finite(cfg.anchor_weight) || cfg.anchor_weight < 0.0 || cfg.anchor_weight > 1.0) {
        return fail(Status::NoDataInvalidConfig, "NODATA:anchor-weight");
    }
    if (dim < 1 || dim > kHardMaxDim || static_cast<int32_t>(h0.size()) != dim) {
        return fail(Status::NoDataInvalidConfig, "NODATA:invalid-dim");
    }
    out.n_layer = plan.n_layer;
    out.budget_cap = plan.total_budget;
    out.evals_by_layer.assign(static_cast<size_t>(plan.n_layer), 0);
    out.depth_by_layer = plan.depth;
    std::vector<double> h = h0;
    std::vector<double> fin(static_cast<size_t>(dim));
    std::vector<double> next(static_cast<size_t>(dim));
    for (int32_t l = 0; l < plan.n_layer; ++l) {
        const int32_t depth = plan.depth[static_cast<size_t>(l)];
        if (depth < kMinDepth || depth > kMaxDepth) {
            return fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-depth");
        }
        const int32_t mode = plan.mode[static_cast<size_t>(l)];
        if (mode != static_cast<int32_t>(LayerMode::Banach) &&
            mode != static_cast<int32_t>(LayerMode::Anchored)) {
            return fail(Status::NoDataInvalidConfig, "NODATA:runtime-mode-unsupported");
        }
        const std::vector<double> anchor = h;
        for (int32_t it = 0; it < depth; ++it) {
            const int32_t rc = apply(l, it, mode, dim, h.data(), next.data(), ctx);
            if (rc != 0) return fail(Status::NoDataOperatorError, "NODATA:operator-error");
            for (int32_t i = 0; i < dim; ++i) {
                if (!finite(next[static_cast<size_t>(i)])) {
                    return fail(Status::NoDataNonFinite, "NODATA:non-finite");
                }
                fin[static_cast<size_t>(i)] = next[static_cast<size_t>(i)];
            }
            if (mode == static_cast<int32_t>(LayerMode::Anchored)) {
                const double w = cfg.anchor_weight;
                for (int32_t i = 0; i < dim; ++i) {
                    fin[static_cast<size_t>(i)] =
                        (1.0 - w) * fin[static_cast<size_t>(i)] +
                        w * anchor[static_cast<size_t>(i)];
                    if (!finite(fin[static_cast<size_t>(i)])) {
                        return fail(Status::NoDataNonFinite, "NODATA:non-finite");
                    }
                }
            }
            h.swap(fin);
            ++out.evals_by_layer[static_cast<size_t>(l)];
            ++out.total_evals;
            if (out.total_evals > plan.total_budget) {
                return fail(Status::NoDataBudgetExhausted, "NODATA:runtime-plan-budget-exceeded");
            }
        }
    }
    out.final_state = h;
    double sq = 0.0;
    for (double v : h) sq += v * v;
    out.final_norm = std::sqrt(sq / static_cast<double>(dim));
    if (!finite(out.final_norm)) return fail(Status::NoDataNonFinite, "NODATA:non-finite");
    out.status = Status::Ok;
    out.reason = "OK:ok";
    return out;
}

} // namespace loop_alloc
} // namespace cyber_llama
