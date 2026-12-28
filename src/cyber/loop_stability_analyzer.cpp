// Clean-room deterministic loop convergence/stability analyzer and
// mode/parameter recommender prototype (R320).
// Classical CPU arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/loop_stability_analyzer.hpp for the contract.

#include "cyber_llama/loop_stability_analyzer.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace loop_stability {

namespace {

constexpr double kStateMagnitudeCap = 1e12;
constexpr double kMinAlpha = 0.01;
constexpr double kMaxAlpha = 1.0;
constexpr double kMaxMomentum = 0.9;

bool finite(double v) noexcept { return std::isfinite(v); }

double clamp_finite(double v, double lo, double hi, double fallback) noexcept {
    if (!finite(v)) return fallback;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

bool all_finite_vec(const std::vector<double> & v) noexcept {
    for (double x : v) {
        if (!finite(x)) return false;
    }
    return true;
}

double max_abs_of(const double * v, int32_t n) noexcept {
    if (v == nullptr || n <= 0) return 0.0;
    double m = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double a = std::fabs(v[i]);
        if (!finite(a)) return std::numeric_limits<double>::infinity();
        if (a > m) m = a;
    }
    return m;
}

double median_of(std::vector<double> values) {
    if (values.empty()) return kNotAvailable;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if ((n % 2u) == 1u) return values[n / 2u];
    return 0.5 * (values[n / 2u - 1u] + values[n / 2u]);
}

double geomean_of(const std::vector<double> & values) {
    if (values.empty()) return kNotAvailable;
    double sum_log = 0.0;
    for (double v : values) {
        if (!finite(v) || v < 0.0) return kNotAvailable;
        if (v == 0.0) return 0.0;
        sum_log += std::log(v);
    }
    const double g = std::exp(sum_log / static_cast<double>(values.size()));
    return finite(g) ? g : kNotAvailable;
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
// Row layout validation
// ---------------------------------------------------------------------------

struct RowLayout {
    int32_t n_rows = 1;
    std::vector<int32_t> first;
    std::vector<int32_t> count;
    std::vector<int32_t> row_of_element;
};

bool build_row_layout(int32_t dim, const int32_t * map, int32_t declared_rows,
                      RowLayout & out) {
    out = RowLayout();
    if (dim <= 0) return false;
    if (map == nullptr) {
        if (declared_rows > 1) return false;
        out.n_rows = 1;
        out.first = {0};
        out.count = {dim};
        out.row_of_element.assign(static_cast<size_t>(dim), 0);
        return true;
    }
    const int32_t n_rows = declared_rows > 0 ? declared_rows : 1;
    if (n_rows > kHardMaxRows) return false;
    out.n_rows = n_rows;
    out.first.assign(static_cast<size_t>(n_rows), -1);
    out.count.assign(static_cast<size_t>(n_rows), 0);
    out.row_of_element.assign(static_cast<size_t>(dim), 0);
    int32_t current = -1;
    for (int32_t i = 0; i < dim; ++i) {
        const int32_t r = map[i];
        if (r < 0 || r >= n_rows) return false;
        if (current == -1) {
            if (r != 0) return false;
            current = r;
        }
        if (r != current) {
            if (r != current + 1) return false;
            if (out.count[static_cast<size_t>(current)] <= 0) return false;
            current = r;
        }
        out.row_of_element[static_cast<size_t>(i)] = r;
        if (out.count[static_cast<size_t>(r)] == 0) {
            out.first[static_cast<size_t>(r)] = i;
        }
        out.count[static_cast<size_t>(r)] += 1;
    }
    if (current != n_rows - 1) return false;
    for (int32_t r = 0; r < n_rows; ++r) {
        if (out.count[static_cast<size_t>(r)] <= 0) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Streaming trace consumer (bounded O(dim + rows * max_steps) memory)
// ---------------------------------------------------------------------------

struct RowAccum {
    int32_t row = 0;
    int32_t first = 0;
    int32_t count = 0;
    double initial_res = kNotAvailable;
    double last_res = kNotAvailable;
    double best_res = kNotAvailable;
    int32_t steps_to_target = -1;
    std::vector<double> ratios;
    double cos_sum = 0.0;
    int32_t cos_count = 0;
    double lip_max = kNotAvailable;
    int32_t secant_count = 0;
};

struct GrowthStats {
    double geomean = kNotAvailable;
    double median = kNotAvailable;
    bool diverging = false;
};

GrowthStats growth_stats(const std::vector<double> & ratios, double initial_res,
                         double final_res, bool overflow, bool row_overflow,
                         double divergence_limit, double divergence_growth) {
    GrowthStats g;
    g.geomean = geomean_of(ratios);
    g.median = median_of(ratios);
    if (overflow || row_overflow) {
        g.diverging = true;
        return g;
    }
    if (finite(initial_res) && finite(final_res) &&
        final_res > divergence_limit * std::max(initial_res, 1.0)) {
        g.diverging = true;
        return g;
    }
    if (ratios.size() >= 2u) {
        size_t grow = 0;
        for (double r : ratios) {
            if (finite(r) && r > divergence_growth) ++grow;
        }
        const double frac = static_cast<double>(grow) / static_cast<double>(ratios.size());
        if (frac >= 0.5 && finite(initial_res) && finite(final_res) &&
            final_res > 1.05 * initial_res) {
            g.diverging = true;
        }
    }
    return g;
}

enum class PushOutcome : int32_t {
    Ok = 0,
    NonFinite = 1,
    OverflowDiverging = 2,
};

class TraceConsumer {
public:
    TraceConsumer(int32_t dim, const RowLayout & layout, const AnalyzerConfig & cfg)
        : dim_(dim), layout_(layout), cfg_(cfg) {
        for (int32_t r = 0; r < layout_.n_rows; ++r) {
            RowAccum a;
            a.row = r;
            a.first = layout_.first[static_cast<size_t>(r)];
            a.count = layout_.count[static_cast<size_t>(r)];
            rows_.push_back(std::move(a));
        }
        prev_h_.assign(static_cast<size_t>(dim_), 0.0);
        prev_f_.assign(static_cast<size_t>(dim_), 0.0);
        prev_r_.assign(static_cast<size_t>(dim_), 0.0);
        cur_r_.assign(static_cast<size_t>(dim_), 0.0);
        last_h_.assign(static_cast<size_t>(dim_), 0.0);
        last_f_.assign(static_cast<size_t>(dim_), 0.0);
        elem_log_sum_.assign(static_cast<size_t>(dim_), 0.0);
        elem_count_.assign(static_cast<size_t>(dim_), 0);
        elem_zero_.assign(static_cast<size_t>(dim_), 0);
        row_prev_res_.assign(static_cast<size_t>(layout_.n_rows), 0.0);
    }

    PushOutcome push(const double * h, const double * f) {
        if (h == nullptr || f == nullptr) return PushOutcome::NonFinite;
        for (int32_t i = 0; i < dim_; ++i) {
            if (!finite(h[i]) || !finite(f[i])) {
                nonfinite_ = true;
                return PushOutcome::NonFinite;
            }
        }
        if (max_abs_of(h, dim_) > kStateMagnitudeCap || max_abs_of(f, dim_) > kStateMagnitudeCap) {
            overflow_ = true;
            return PushOutcome::OverflowDiverging;
        }

        const int32_t k = sample_count_;
        double global_res_sq = 0.0;
        double global_dot = 0.0;
        double global_prev_r_sq = 0.0;
        double global_dh_sq = 0.0;
        double global_df_sq = 0.0;
        double global_picard_sq = 0.0;
        double global_h_sq = 0.0;
        double global_prev_f_sq = 0.0;
        const double deg2 = cfg_.degenerate_tol * cfg_.degenerate_tol;

        for (int32_t r = 0; r < layout_.n_rows; ++r) {
            RowAccum & ra = rows_[static_cast<size_t>(r)];
            const int32_t first = ra.first;
            const int32_t count = ra.count;
            double row_res_sq = 0.0;
            double row_dot = 0.0;
            double row_prev_r_sq = 0.0;
            double row_dh_sq = 0.0;
            double row_df_sq = 0.0;
            for (int32_t j = 0; j < count; ++j) {
                const int32_t i = first + j;
                const double rv = f[i] - h[i];
                cur_r_[static_cast<size_t>(i)] = rv;
                row_res_sq += rv * rv;
                global_res_sq += rv * rv;
                if (k > 0) {
                    const double pr = prev_r_[static_cast<size_t>(i)];
                    row_dot += pr * rv;
                    row_prev_r_sq += pr * pr;
                    global_dot += pr * rv;
                    global_prev_r_sq += pr * pr;
                    const double dh = h[i] - prev_h_[static_cast<size_t>(i)];
                    const double df = f[i] - prev_f_[static_cast<size_t>(i)];
                    row_dh_sq += dh * dh;
                    row_df_sq += df * df;
                    global_dh_sq += dh * dh;
                    global_df_sq += df * df;
                    const double pd = h[i] - prev_f_[static_cast<size_t>(i)];
                    global_picard_sq += pd * pd;
                    global_h_sq += h[i] * h[i];
                    global_prev_f_sq += prev_f_[static_cast<size_t>(i)] *
                                        prev_f_[static_cast<size_t>(i)];
                    if (std::fabs(pr) > cfg_.degenerate_tol) {
                        const double ratio_i = std::fabs(rv) / std::fabs(pr);
                        if (finite(ratio_i)) {
                            if (ratio_i == 0.0) {
                                elem_zero_[static_cast<size_t>(i)] = 1;
                            } else {
                                elem_log_sum_[static_cast<size_t>(i)] += std::log(ratio_i);
                                elem_count_[static_cast<size_t>(i)] += 1;
                            }
                        }
                    }
                }
            }
            const double row_res = std::sqrt(row_res_sq / static_cast<double>(count));
            if (k == 0) {
                ra.initial_res = row_res;
                ra.best_res = row_res;
                ra.last_res = row_res;
            } else {
                ra.last_res = row_res;
                if (row_res < ra.best_res) ra.best_res = row_res;
                const double prev_norm = row_prev_res_[static_cast<size_t>(r)];
                if (prev_norm > cfg_.degenerate_tol) {
                    const double ratio = row_res / prev_norm;
                    if (finite(ratio)) ra.ratios.push_back(ratio);
                }
                if (row_prev_r_sq > deg2 && row_res_sq > deg2) {
                    double c = row_dot / (std::sqrt(row_prev_r_sq) * std::sqrt(row_res_sq));
                    c = clamp_finite(c, -1.0, 1.0, 0.0);
                    ra.cos_sum += c;
                    ra.cos_count += 1;
                }
                const double dh_norm = std::sqrt(row_dh_sq);
                const double df_norm = std::sqrt(row_df_sq);
                if (dh_norm > cfg_.degenerate_tol) {
                    const double ratio = df_norm / dh_norm;
                    if (finite(ratio)) {
                        if (!finite(ra.lip_max) || ratio > ra.lip_max) ra.lip_max = ratio;
                        ra.secant_count += 1;
                    }
                } else if (df_norm > cfg_.degenerate_tol) {
                    inconsistent_ = true;
                }
            }
            if (ra.steps_to_target < 0 && finite(row_res) &&
                row_res <= cfg_.target_tol) {
                ra.steps_to_target = k;
            }
            row_prev_res_[static_cast<size_t>(r)] = row_res;
        }

        const double global_res = std::sqrt(global_res_sq / static_cast<double>(dim_));
        if (k == 0) {
            initial_res_ = global_res;
            best_res_ = global_res;
            final_res_ = global_res;
        } else {
            final_res_ = global_res;
            if (global_res < best_res_) best_res_ = global_res;
            const double prev_norm = prev_global_res_;
            if (prev_norm > cfg_.degenerate_tol) {
                const double ratio = global_res / prev_norm;
                if (finite(ratio)) global_ratios_.push_back(ratio);
            }
            if (global_prev_r_sq > deg2 && global_res_sq > deg2) {
                double c = global_dot /
                           (std::sqrt(global_prev_r_sq) * std::sqrt(global_res_sq));
                c = clamp_finite(c, -1.0, 1.0, 0.0);
                global_cos_sum_ += c;
                global_cos_count_ += 1;
            }
            const double dh_norm = std::sqrt(global_dh_sq);
            const double df_norm = std::sqrt(global_df_sq);
            if (dh_norm > cfg_.degenerate_tol) {
                saw_state_change_ = true;
                const double ratio = df_norm / dh_norm;
                if (finite(ratio)) {
                    if (!finite(global_lip_max_) || ratio > global_lip_max_) {
                        global_lip_max_ = ratio;
                    }
                }
            } else if (df_norm > cfg_.degenerate_tol) {
                inconsistent_ = true;
            }
            if (df_norm > cfg_.degenerate_tol) saw_output_change_ = true;
            const double denom = std::max(1.0, std::sqrt(
                    (global_h_sq + global_prev_f_sq) / (2.0 * static_cast<double>(dim_))));
            const double picard_rel =
                    std::sqrt(global_picard_sq / static_cast<double>(dim_)) / denom;
            if (finite(picard_rel) && picard_rel > picard_rel_max_) {
                picard_rel_max_ = picard_rel;
            }
        }
        if (global_res <= cfg_.target_tol && steps_to_target_ < 0) {
            steps_to_target_ = k;
        }
        prev_global_res_ = global_res;
        for (int32_t i = 0; i < dim_; ++i) {
            prev_h_[static_cast<size_t>(i)] = h[i];
            prev_f_[static_cast<size_t>(i)] = f[i];
            prev_r_[static_cast<size_t>(i)] = cur_r_[static_cast<size_t>(i)];
            last_h_[static_cast<size_t>(i)] = h[i];
            last_f_[static_cast<size_t>(i)] = f[i];
        }
        ++sample_count_;
        return PushOutcome::Ok;
    }

    int32_t dim() const noexcept { return dim_; }
    int32_t n_rows() const noexcept { return layout_.n_rows; }
    int32_t samples() const noexcept { return sample_count_; }
    bool nonfinite() const noexcept { return nonfinite_; }
    bool overflow() const noexcept { return overflow_; }
    bool inconsistent() const noexcept { return inconsistent_; }
    bool inconsistent_detected() const noexcept { return inconsistent_; }
    double initial_res() const noexcept { return initial_res_; }
    double final_res() const noexcept { return final_res_; }
    double best_res() const noexcept { return best_res_; }
    int32_t steps_to_target() const noexcept { return steps_to_target_; }
    double global_lip_max() const noexcept { return global_lip_max_; }
    double picard_rel_max() const noexcept { return picard_rel_max_; }
    bool picard_pairs() const noexcept { return sample_count_ >= 2 && global_cos_count_ >= 0; }
    bool saw_state_change() const noexcept { return saw_state_change_; }
    bool saw_output_change() const noexcept { return saw_output_change_; }
    const std::vector<double> & global_ratios() const noexcept { return global_ratios_; }
    double oscillation_score() const noexcept {
        if (global_cos_count_ <= 0) return kNotAvailable;
        return global_cos_sum_ / static_cast<double>(global_cos_count_);
    }
    const RowAccum & row(int32_t r) const noexcept { return rows_[static_cast<size_t>(r)]; }
    const std::vector<double> & last_h() const noexcept { return last_h_; }
    const std::vector<double> & last_f() const noexcept { return last_f_; }
    double elem_rate(int32_t i) const noexcept {
        const size_t idx = static_cast<size_t>(i);
        if (elem_zero_[idx] != 0) return 0.0;
        if (elem_count_[idx] <= 0) return kNotAvailable;
        return std::exp(elem_log_sum_[idx] / static_cast<double>(elem_count_[idx]));
    }

private:
    int32_t dim_ = 0;
    RowLayout layout_;
    AnalyzerConfig cfg_;
    std::vector<RowAccum> rows_;
    std::vector<double> prev_h_;
    std::vector<double> prev_f_;
    std::vector<double> prev_r_;
    std::vector<double> cur_r_;
    std::vector<double> last_h_;
    std::vector<double> last_f_;
    std::vector<double> row_prev_res_;
    std::vector<double> elem_log_sum_;
    std::vector<int32_t> elem_count_;
    std::vector<uint8_t> elem_zero_;
    std::vector<double> global_ratios_;
    double global_cos_sum_ = 0.0;
    int32_t global_cos_count_ = 0;
    double global_lip_max_ = kNotAvailable;
    double picard_rel_max_ = 0.0;
    double initial_res_ = kNotAvailable;
    double final_res_ = kNotAvailable;
    double best_res_ = kNotAvailable;
    double prev_global_res_ = kNotAvailable;
    int32_t steps_to_target_ = -1;
    int32_t sample_count_ = 0;
    bool nonfinite_ = false;
    bool overflow_ = false;
    bool inconsistent_ = false;
    bool saw_state_change_ = false;
    bool saw_output_change_ = false;
};

// ---------------------------------------------------------------------------
// Dense small-matrix helpers (dim <= 16)
// ---------------------------------------------------------------------------

bool jacobi_eigenvalues(std::vector<double> a, int32_t n, std::vector<double> & eig) {
    eig.assign(static_cast<size_t>(n), 0.0);
    if (n <= 0) return false;
    const size_t nn = static_cast<size_t>(n);
    for (int32_t sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        for (int32_t p = 0; p < n; ++p) {
            for (int32_t q = p + 1; q < n; ++q) {
                const double v = a[static_cast<size_t>(p) * nn + static_cast<size_t>(q)];
                off += v * v;
            }
        }
        if (off <= 1e-30) break;
        for (int32_t p = 0; p < n; ++p) {
            for (int32_t q = p + 1; q < n; ++q) {
                const size_t ip = static_cast<size_t>(p) * nn + static_cast<size_t>(q);
                const double apq = a[ip];
                if (std::fabs(apq) <= 1e-18) continue;
                const double app = a[static_cast<size_t>(p) * nn + static_cast<size_t>(p)];
                const double aqq = a[static_cast<size_t>(q) * nn + static_cast<size_t>(q)];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) /
                                 (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (int32_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const size_t kp = static_cast<size_t>(k) * nn + static_cast<size_t>(p);
                    const size_t kq = static_cast<size_t>(k) * nn + static_cast<size_t>(q);
                    const double akp = a[kp];
                    const double akq = a[kq];
                    a[kp] = c * akp - s * akq;
                    a[kq] = s * akp + c * akq;
                    a[static_cast<size_t>(p) * nn + static_cast<size_t>(k)] = a[kp];
                    a[static_cast<size_t>(q) * nn + static_cast<size_t>(k)] = a[kq];
                }
                a[static_cast<size_t>(p) * nn + static_cast<size_t>(p)] =
                        c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[static_cast<size_t>(q) * nn + static_cast<size_t>(q)] =
                        s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[ip] = 0.0;
                a[static_cast<size_t>(q) * nn + static_cast<size_t>(p)] = 0.0;
            }
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        eig[static_cast<size_t>(i)] = a[static_cast<size_t>(i) * nn + static_cast<size_t>(i)];
    }
    for (double & v : eig) {
        if (!finite(v)) return false;
    }
    return true;
}

double spectral_norm(const std::vector<double> & j, int32_t n) {
    const size_t nn = static_cast<size_t>(n);
    std::vector<double> b(nn * nn, 0.0);
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t c = 0; c < n; ++c) {
            double s = 0.0;
            for (int32_t k = 0; k < n; ++k) {
                s += j[static_cast<size_t>(k) * nn + static_cast<size_t>(r)] *
                     j[static_cast<size_t>(k) * nn + static_cast<size_t>(c)];
            }
            b[static_cast<size_t>(r) * nn + static_cast<size_t>(c)] = s;
        }
    }
    std::vector<double> eig;
    if (!jacobi_eigenvalues(b, n, eig)) return kNotAvailable;
    double mx = 0.0;
    for (double e : eig) mx = std::max(mx, e);
    if (mx < 0.0) mx = 0.0;
    return std::sqrt(mx);
}

double condition_i_minus_j(const std::vector<double> & j, int32_t n) {
    const size_t nn = static_cast<size_t>(n);
    std::vector<double> a(nn * nn, 0.0);
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t c = 0; c < n; ++c) {
            const double id = (r == c) ? 1.0 : 0.0;
            a[static_cast<size_t>(r) * nn + static_cast<size_t>(c)] =
                    id - j[static_cast<size_t>(r) * nn + static_cast<size_t>(c)];
        }
    }
    std::vector<double> b(nn * nn, 0.0);
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t c = 0; c < n; ++c) {
            double s = 0.0;
            for (int32_t k = 0; k < n; ++k) {
                s += a[static_cast<size_t>(k) * nn + static_cast<size_t>(r)] *
                     a[static_cast<size_t>(k) * nn + static_cast<size_t>(c)];
            }
            b[static_cast<size_t>(r) * nn + static_cast<size_t>(c)] = s;
        }
    }
    std::vector<double> eig;
    if (!jacobi_eigenvalues(b, n, eig)) return kNotAvailable;
    double mn = std::numeric_limits<double>::infinity();
    double mx = 0.0;
    for (double e : eig) {
        mn = std::min(mn, e);
        mx = std::max(mx, e);
    }
    if (mn < 0.0) mn = 0.0;
    if (mx <= 0.0) return kNotAvailable;
    const double smx = std::sqrt(mx);
    const double smn = std::sqrt(mn);
    if (smn <= 1e-14 * smx || smn <= 0.0) return kNotAvailable;
    return smx / smn;
}

double power_iteration_spectral_radius(const std::vector<double> & j, int32_t n) {
    if (n <= 0) return kNotAvailable;
    const size_t nn = static_cast<size_t>(n);
    std::vector<double> x(nn, 0.0);
    double norm = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(((i * 37 + 11) % 17) - 8) + 0.5;
        x[static_cast<size_t>(i)] = v;
        norm += v * v;
    }
    norm = std::sqrt(norm);
    if (!(norm > 0.0)) return kNotAvailable;
    for (double & v : x) v /= norm;
    double estimate = kNotAvailable;
    for (int32_t it = 0; it < 128; ++it) {
        std::vector<double> y(nn, 0.0);
        double ynorm = 0.0;
        for (int32_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (int32_t c = 0; c < n; ++c) {
                s += j[static_cast<size_t>(r) * nn + static_cast<size_t>(c)] *
                     x[static_cast<size_t>(c)];
            }
            y[static_cast<size_t>(r)] = s;
            ynorm += s * s;
        }
        ynorm = std::sqrt(ynorm);
        if (!finite(ynorm)) return kNotAvailable;
        estimate = ynorm;
        if (ynorm <= 1e-300) return 0.0;
        double diff = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const double nv = y[static_cast<size_t>(i)] / ynorm;
            diff += std::fabs(nv - x[static_cast<size_t>(i)]);
            x[static_cast<size_t>(i)] = nv;
        }
        if (it > 8 && diff <= 1e-12) break;
    }
    return estimate;
}

// ---------------------------------------------------------------------------
// Config metadata
// ---------------------------------------------------------------------------

} // namespace

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "Classical CPU fixed-point loop calibration/analyzer; "
           "no quantum algorithm or speedup claim.";
}

const char * scope_note() noexcept {
    return "SYNTHETIC-fixture prototype calibration only; "
           "no live-model accuracy or quality claim.";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK:analyzed";
        case Status::NoDataTooFewIterations: return "NODATA:too-few-iterations";
        case Status::NoDataNonFinite: return "NODATA:non-finite";
        case Status::NoDataDegenerate: return "NODATA:degenerate-trace";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataEmpty: return "NODATA:empty-trace";
        case Status::NoDataOperatorError: return "NODATA:operator-error";
        case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Status::RedDivergence: return "RED:divergence-detected";
    }
    return "NODATA:unknown-status";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_nodata(Status status) noexcept {
    return status != Status::Ok && status != Status::RedDivergence;
}
bool status_is_red(Status status) noexcept { return status == Status::RedDivergence; }

const char * mode_name(RecommendedMode mode) noexcept {
    switch (mode) {
        case RecommendedMode::Off: return "off";
        case RecommendedMode::AnchoredBanachCore: return "anchored-banach-core";
        case RecommendedMode::HeunRk2Midpoint: return "heun-rk2-midpoint";
        case RecommendedMode::AcceleratedFixedPoint: return "accelerated-fixed-point";
        case RecommendedMode::Anderson: return "anderson";
        case RecommendedMode::Rk4Residual: return "rk4-residual";
    }
    return "unknown";
}

const char * schedule_name(Schedule schedule) noexcept {
    switch (schedule) {
        case Schedule::Constant: return "constant";
        case Schedule::GeometricDecay: return "geometric-decay";
    }
    return "unknown";
}

AnalyzerConfig default_analyzer_config() { return AnalyzerConfig(); }

bool analyzer_config_valid(const AnalyzerConfig & cfg) noexcept {
    if (cfg.min_steps < 2 || cfg.min_steps > kHardMaxSteps) return false;
    if (cfg.max_steps < cfg.min_steps || cfg.max_steps > kHardMaxSteps) return false;
    if (cfg.min_rate_steps < 2 || cfg.min_rate_steps > cfg.min_steps) return false;
    if (cfg.eval_budget < 1 || cfg.eval_budget > kHardMaxEvalBudget) return false;
    if (cfg.max_probe_directions < 0 ||
        cfg.max_probe_directions > kHardMaxProbeDirections) {
        return false;
    }
    if (!finite(cfg.probe_epsilon) || cfg.probe_epsilon <= 0.0 || cfg.probe_epsilon > 1.0) {
        return false;
    }
    if (!finite(cfg.divergence_limit) || cfg.divergence_limit < 1.0) return false;
    if (!finite(cfg.divergence_growth) || cfg.divergence_growth <= 1.0) return false;
    if (!finite(cfg.oscillatory_cosine) || cfg.oscillatory_cosine < -1.0 ||
        cfg.oscillatory_cosine > 1.0) {
        return false;
    }
    if (!finite(cfg.target_tol) || cfg.target_tol <= 0.0) return false;
    if (!finite(cfg.degenerate_tol) || cfg.degenerate_tol <= 0.0) return false;
    if (cfg.evidence_label.empty()) return false;
    return true;
}

const char * analyzer_config_reason(const AnalyzerConfig & cfg) noexcept {
    if (analyzer_config_valid(cfg)) return "OK";
    if (cfg.min_steps < 2 || cfg.min_steps > kHardMaxSteps) {
        return "NODATA:min-steps-out-of-range";
    }
    if (cfg.max_steps < cfg.min_steps || cfg.max_steps > kHardMaxSteps) {
        return "NODATA:max-steps-out-of-range";
    }
    if (cfg.min_rate_steps < 2 || cfg.min_rate_steps > cfg.min_steps) {
        return "NODATA:min-rate-steps-out-of-range";
    }
    if (cfg.eval_budget < 1 || cfg.eval_budget > kHardMaxEvalBudget) {
        return "NODATA:eval-budget-out-of-range";
    }
    if (cfg.max_probe_directions < 0 ||
        cfg.max_probe_directions > kHardMaxProbeDirections) {
        return "NODATA:probe-directions-out-of-range";
    }
    if (!finite(cfg.probe_epsilon) || cfg.probe_epsilon <= 0.0 || cfg.probe_epsilon > 1.0) {
        return "NODATA:probe-epsilon-out-of-range";
    }
    if (!finite(cfg.divergence_limit) || cfg.divergence_limit < 1.0) {
        return "NODATA:divergence-limit-out-of-range";
    }
    if (!finite(cfg.divergence_growth) || cfg.divergence_growth <= 1.0) {
        return "NODATA:divergence-growth-out-of-range";
    }
    if (!finite(cfg.oscillatory_cosine) || cfg.oscillatory_cosine < -1.0 ||
        cfg.oscillatory_cosine > 1.0) {
        return "NODATA:oscillatory-cosine-out-of-range";
    }
    if (!finite(cfg.target_tol) || cfg.target_tol <= 0.0) {
        return "NODATA:target-tol-out-of-range";
    }
    if (!finite(cfg.degenerate_tol) || cfg.degenerate_tol <= 0.0) {
        return "NODATA:degenerate-tol-out-of-range";
    }
    if (cfg.evidence_label.empty()) return "NODATA:evidence-label-empty";
    return "NODATA:invalid-config";
}

RecommendConfig default_recommend_config() { return RecommendConfig(); }

bool recommend_config_valid(const RecommendConfig & cfg) noexcept {
    if (cfg.eval_budget < 1 || cfg.eval_budget > kHardMaxEvalBudget) return false;
    if (cfg.min_loops < 1 || cfg.min_loops > kMaxLoopsCap) return false;
    if (cfg.max_loops < cfg.min_loops || cfg.max_loops > kMaxLoopsCap) return false;
    if (!finite(cfg.target_tol) || cfg.target_tol <= 0.0) return false;
    return true;
}

const char * recommend_config_reason(const RecommendConfig & cfg) noexcept {
    if (recommend_config_valid(cfg)) return "OK";
    if (cfg.eval_budget < 1 || cfg.eval_budget > kHardMaxEvalBudget) {
        return "NODATA:eval-budget-out-of-range";
    }
    if (cfg.min_loops < 1 || cfg.min_loops > kMaxLoopsCap) {
        return "NODATA:min-loops-out-of-range";
    }
    if (cfg.max_loops < cfg.min_loops || cfg.max_loops > kMaxLoopsCap) {
        return "NODATA:max-loops-out-of-range";
    }
    if (!finite(cfg.target_tol) || cfg.target_tol <= 0.0) {
        return "NODATA:target-tol-out-of-range";
    }
    return "NODATA:invalid-config";
}

// ---------------------------------------------------------------------------
// Analysis finalization + operator probing
// ---------------------------------------------------------------------------

namespace {

double spectral_gap_dispersion(const TraceConsumer & consumer, int32_t dim) {
    double min_gap = std::numeric_limits<double>::infinity();
    double max_gap = 0.0;
    int32_t count = 0;
    for (int32_t i = 0; i < dim; ++i) {
        const double rate = consumer.elem_rate(i);
        if (!finite(rate) || rate < 0.0 || rate >= 1.0) continue;
        const double gap = 1.0 - rate;
        if (gap <= 1e-15) continue;
        min_gap = std::min(min_gap, gap);
        max_gap = std::max(max_gap, gap);
        ++count;
    }
    if (count <= 0 || !finite(min_gap) || min_gap <= 1e-15) return kNotAvailable;
    return max_gap / min_gap;
}

void finalize_trace_analysis(TraceConsumer & consumer, const AnalyzerConfig & cfg,
                             StabilityAnalysis & out) {
    const int32_t dim = consumer.dim();
    const int32_t n_rows = consumer.n_rows();
    out.dim = dim;
    out.n_rows = n_rows;
    out.samples_used = consumer.samples();
    out.initial_residual = consumer.initial_res();
    out.final_residual = consumer.final_res();
    out.best_residual = consumer.best_res();
    out.steps_to_target = consumer.steps_to_target();
    out.lipschitz_proxy = consumer.global_lip_max();
    const double picard_max = consumer.picard_rel_max();
    out.picard_consistent = consumer.samples() >= 2 && picard_max <= 1e-8;

    const GrowthStats gs = growth_stats(consumer.global_ratios(), out.initial_residual,
                                        out.final_residual, consumer.overflow(), false,
                                        cfg.divergence_limit, cfg.divergence_growth);
    out.residual_decay_rate = gs.geomean;
    out.contraction_estimate = gs.median;
    out.diverging = gs.diverging;
    out.oscillation_score = consumer.oscillation_score();
    out.oscillatory = finite(out.oscillation_score) &&
                      out.oscillation_score <= cfg.oscillatory_cosine;

    if (finite(out.contraction_estimate)) {
        out.spectral_radius_estimate = out.contraction_estimate;
        out.spectral_basis = out.picard_consistent ? "trace-residual-decay-picard"
                                                   : "trace-residual-decay-general";
    } else if (finite(out.residual_decay_rate)) {
        out.spectral_radius_estimate = out.residual_decay_rate;
        out.spectral_basis = "trace-residual-geomean";
    }

    const double cond = spectral_gap_dispersion(consumer, dim);
    if (finite(cond)) {
        out.conditioning_proxy = cond;
        out.conditioning_basis = "trace-spectral-gap-dispersion";
    } else if (dim == 1 && finite(out.contraction_estimate) &&
               out.contraction_estimate >= 0.0 && out.contraction_estimate < 1.0) {
        out.conditioning_proxy = 1.0;
        out.conditioning_basis = "scalar-trace";
    }

    out.rows.clear();
    out.rows.reserve(static_cast<size_t>(n_rows));
    for (int32_t r = 0; r < n_rows; ++r) {
        const RowAccum & ra = consumer.row(r);
        RowAnalysis row;
        row.row = r;
        row.first_element = ra.first;
        row.elements = ra.count;
        row.initial_residual = ra.initial_res;
        row.final_residual = ra.last_res;
        row.best_residual = ra.best_res;
        row.steps_to_target = ra.steps_to_target;
        row.lipschitz_proxy = ra.lip_max;
        row.converged = finite(row.final_residual) &&
                        row.final_residual <= cfg.target_tol;
        if (ra.cos_count > 0) {
            row.oscillation_score = ra.cos_sum / static_cast<double>(ra.cos_count);
        } else {
            row.oscillation_score = kNotAvailable;
        }
        row.oscillatory = finite(row.oscillation_score) &&
                          row.oscillation_score <= cfg.oscillatory_cosine;
        const GrowthStats rs = growth_stats(ra.ratios, row.initial_residual,
                                             row.final_residual, false, false,
                                             cfg.divergence_limit, cfg.divergence_growth);
        row.residual_decay_rate = rs.geomean;
        row.contraction_estimate = rs.median;
        row.diverging = rs.diverging;
        if (row.diverging) {
            row.status = Status::RedDivergence;
        } else if (ra.ratios.empty()) {
            row.status = Status::NoDataDegenerate;
        } else {
            row.status = Status::Ok;
        }
        out.rows.push_back(row);
    }

    const bool no_dynamics = !consumer.saw_state_change() &&
                             !consumer.saw_output_change();
    const bool zero_residual = finite(out.initial_residual) &&
                               out.initial_residual <= cfg.degenerate_tol &&
                               consumer.global_ratios().empty();
    out.degenerate = consumer.inconsistent() || no_dynamics || zero_residual ||
                     consumer.global_ratios().empty();
}

// Probe the operator at base_h with known base_f. Updates evals/probe counts
// and returns a typed status: Ok, NoDataNonFinite, NoDataOperatorError.
Status probe_operator(const Problem & problem, const std::vector<double> & base_h,
                      const std::vector<double> & base_f, const AnalyzerConfig & cfg,
                      StabilityAnalysis & out, int64_t & evals_used,
                      int32_t & probe_evals) {
    if (!cfg.enable_operator_probes || problem.eval == nullptr) return Status::Ok;
    if (base_h.size() != static_cast<size_t>(problem.dim) ||
        base_f.size() != static_cast<size_t>(problem.dim)) {
        return Status::Ok;
    }
    if (!all_finite_vec(base_h) || !all_finite_vec(base_f)) return Status::Ok;
    const int32_t dim = problem.dim;
    const int64_t remaining = static_cast<int64_t>(cfg.eval_budget) - evals_used;
    if (remaining <= 0) return Status::Ok;

    std::vector<double> h_probe = base_h;
    std::vector<double> f_probe(static_cast<size_t>(dim), 0.0);

    if (cfg.build_dense_jacobian && dim <= kMaxJacobianDim && remaining >= dim) {
        const size_t nn = static_cast<size_t>(dim);
        std::vector<double> jac(nn * nn, 0.0);
        for (int32_t col = 0; col < dim; ++col) {
            h_probe = base_h;
            const double delta =
                    cfg.probe_epsilon * std::max(1.0, std::fabs(base_h[static_cast<size_t>(col)]));
            h_probe[static_cast<size_t>(col)] += delta;
            const int32_t rc = problem.eval(h_probe.data(), f_probe.data(), dim, problem.ctx);
            ++evals_used;
            if (rc != 0) return Status::NoDataOperatorError;
            if (!all_finite_vec(f_probe)) return Status::NoDataNonFinite;
            for (int32_t row = 0; row < dim; ++row) {
                const double v =
                        (f_probe[static_cast<size_t>(row)] - base_f[static_cast<size_t>(row)]) /
                        delta;
                if (!finite(v)) return Status::NoDataNonFinite;
                jac[static_cast<size_t>(row) * nn + static_cast<size_t>(col)] = v;
            }
        }
        probe_evals = dim;
        const double lip = spectral_norm(jac, dim);
        if (finite(lip)) {
            if (!finite(out.lipschitz_proxy) || lip > out.lipschitz_proxy) {
                out.lipschitz_proxy = lip;
            }
        }
        const double rho = power_iteration_spectral_radius(jac, dim);
        if (finite(rho)) {
            out.spectral_radius_estimate = rho;
            out.spectral_basis = "dense-jacobian-power";
        }
        const double cond = condition_i_minus_j(jac, dim);
        if (finite(cond)) {
            out.conditioning_proxy = cond;
            out.conditioning_basis = "jacobian-i-minus-j-svd";
        } else {
            out.conditioning_proxy = kNotAvailable;
            out.conditioning_basis = "jacobian-i-minus-j-singular";
        }
        return Status::Ok;
    }

    const int32_t n_dirs = std::min({
            cfg.max_probe_directions, dim, static_cast<int32_t>(std::min<int64_t>(remaining, 4096))});
    if (n_dirs <= 0) return Status::Ok;
    double probe_lip = kNotAvailable;
    for (int32_t j = 0; j < n_dirs; ++j) {
        int32_t idx = static_cast<int32_t>(
                (static_cast<int64_t>(j) * 2 + 1) * dim / (2 * n_dirs));
        idx = clamp_i32(idx, 0, dim - 1);
        h_probe = base_h;
        const double delta =
                cfg.probe_epsilon * std::max(1.0, std::fabs(base_h[static_cast<size_t>(idx)]));
        h_probe[static_cast<size_t>(idx)] += delta;
        const int32_t rc = problem.eval(h_probe.data(), f_probe.data(), dim, problem.ctx);
        ++evals_used;
        ++probe_evals;
        if (rc != 0) return Status::NoDataOperatorError;
        if (!all_finite_vec(f_probe)) return Status::NoDataNonFinite;
        double df_sq = 0.0;
        for (int32_t i = 0; i < dim; ++i) {
            const double d = f_probe[static_cast<size_t>(i)] - base_f[static_cast<size_t>(i)];
            df_sq += d * d;
        }
        const double ratio = std::sqrt(df_sq) / delta;
        if (finite(ratio)) {
            if (!finite(probe_lip) || ratio > probe_lip) probe_lip = ratio;
        }
    }
    if (finite(probe_lip)) {
        if (!finite(out.lipschitz_proxy) || probe_lip > out.lipschitz_proxy) {
            out.lipschitz_proxy = probe_lip;
        }
    }
    return Status::Ok;
}

StabilityAnalysis make_empty_analysis(const AnalyzerConfig & cfg) {
    StabilityAnalysis a;
    a.evidence_label = cfg.evidence_label.empty() ? "SYNTHETIC" : cfg.evidence_label;
    return a;
}

} // namespace

StabilityAnalysis analyze(const CalibrationInput & input, const AnalyzerConfig & cfg) {
    StabilityAnalysis out = make_empty_analysis(cfg);
    if (!analyzer_config_valid(cfg)) {
        out.status = Status::NoDataInvalidConfig;
        out.reason = status_reason(out.status);
        out.method = "none";
        return out;
    }

    const bool has_trace = input.trace.n_samples > 0;
    const bool has_problem = input.problem.eval != nullptr;
    out.method = has_trace ? "trace" : "none";

    if (!has_trace && !has_problem) {
        out.status = Status::NoDataEmpty;
        out.reason = status_reason(out.status);
        return out;
    }

    int32_t dim = 0;
    RowLayout layout;
    if (has_trace) {
        dim = input.trace.dim;
        if (dim < 1 || dim > kHardMaxDim || input.trace.h == nullptr ||
            input.trace.f == nullptr) {
            out.status = Status::NoDataInvalidConfig;
            out.reason = status_reason(out.status);
            return out;
        }
        if (!build_row_layout(dim, input.trace.row_of_element, input.trace.n_rows, layout)) {
            out.status = Status::NoDataInvalidConfig;
            out.reason = status_reason(out.status);
            return out;
        }
    } else {
        dim = input.problem.dim;
        if (dim < 1 || dim > kHardMaxDim || input.problem.eval == nullptr) {
            out.status = Status::NoDataInvalidConfig;
            out.reason = status_reason(out.status);
            return out;
        }
        if (!build_row_layout(dim, input.problem.row_of_element, input.problem.n_rows, layout)) {
            out.status = Status::NoDataInvalidConfig;
            out.reason = status_reason(out.status);
            return out;
        }
        if (input.h0 == nullptr || input.h0_len != dim) {
            out.status = Status::NoDataInvalidConfig;
            out.reason = status_reason(out.status);
            return out;
        }
    }

    TraceConsumer consumer(dim, layout, cfg);
    int64_t evals_used = 0;
    Status probe_status = Status::Ok;

    if (has_trace) {
        const int32_t n_input = input.trace.n_samples;
        const int32_t n_used = std::min(n_input, cfg.max_steps);
        out.samples_input = n_input;
        out.dim = dim;
        out.n_rows = layout.n_rows;
        if (n_used < cfg.min_steps) {
            out.status = Status::NoDataTooFewIterations;
            out.reason = status_reason(out.status);
            return out;
        }
        for (int32_t k = 0; k < n_used; ++k) {
            const double * hk = input.trace.h + static_cast<size_t>(k) * static_cast<size_t>(dim);
            const double * fk = input.trace.f + static_cast<size_t>(k) * static_cast<size_t>(dim);
            const PushOutcome po = consumer.push(hk, fk);
            if (po == PushOutcome::NonFinite) {
                out.status = Status::NoDataNonFinite;
                out.reason = status_reason(out.status);
                out.nonfinite = true;
                out.samples_used = consumer.samples();
                return out;
            }
            if (po == PushOutcome::OverflowDiverging) break;
        }
    } else {
        // Bounded deterministic Picard trajectory generation on the callable
        // operator, reserving evaluations for Jacobian/directional probes when
        // possible.
        int32_t reserve = 0;
        if (cfg.enable_operator_probes) {
            if (cfg.build_dense_jacobian && dim <= kMaxJacobianDim &&
                cfg.eval_budget >= dim) {
                reserve = dim;
            } else if (cfg.max_probe_directions > 0) {
                reserve = std::min(cfg.max_probe_directions, dim);
            }
        }
        int32_t steps = std::min(cfg.max_steps, cfg.eval_budget - reserve);
        if (steps < cfg.min_steps) {
            reserve = 0;
            steps = std::min(cfg.max_steps, cfg.eval_budget);
        }
        if (steps < cfg.min_steps) {
            out.dim = dim;
            out.n_rows = layout.n_rows;
            out.samples_input = std::max(0, cfg.eval_budget);
            out.status = Status::NoDataBudgetExhausted;
            out.reason = status_reason(out.status);
            return out;
        }
        out.samples_input = steps;
        out.dim = dim;
        out.n_rows = layout.n_rows;
        std::vector<double> h_cur(input.h0, input.h0 + dim);
        std::vector<double> f_cur(static_cast<size_t>(dim), 0.0);
        for (int32_t k = 0; k < steps; ++k) {
            const int32_t rc = input.problem.eval(h_cur.data(), f_cur.data(), dim,
                                                  input.problem.ctx);
            ++evals_used;
            if (rc != 0) {
                out.evaluations_used = evals_used;
                out.status = Status::NoDataOperatorError;
                out.reason = status_reason(out.status);
                out.samples_used = consumer.samples();
                return out;
            }
            const PushOutcome po = consumer.push(h_cur.data(), f_cur.data());
            if (po == PushOutcome::NonFinite) {
                out.evaluations_used = evals_used;
                out.status = Status::NoDataNonFinite;
                out.reason = status_reason(out.status);
                out.nonfinite = true;
                out.samples_used = consumer.samples();
                return out;
            }
            if (po == PushOutcome::OverflowDiverging) break;
            h_cur = f_cur;
        }
        out.method = "operator-picard";
    }

    out.evaluations_used = evals_used;
    out.samples_used = consumer.samples();

    if (consumer.samples() < cfg.min_steps && !consumer.overflow()) {
        out.status = Status::NoDataTooFewIterations;
        out.reason = status_reason(out.status);
        return out;
    }

    finalize_trace_analysis(consumer, cfg, out);

    if (consumer.overflow() || out.diverging) {
        out.diverging = true;
        out.status = Status::RedDivergence;
        out.reason = status_reason(out.status);
    } else if (out.degenerate) {
        out.degenerate = true;
        out.status = Status::NoDataDegenerate;
        out.reason = status_reason(out.status);
    } else {
        out.status = Status::Ok;
        out.reason = status_reason(out.status);
    }

    if (out.status == Status::Ok && has_problem) {
        int32_t probe_evals = 0;
        probe_status = probe_operator(input.problem, consumer.last_h(), consumer.last_f(),
                                      cfg, out, evals_used, probe_evals);
        out.probe_evaluations = probe_evals;
        out.evaluations_used = evals_used;
        if (probe_status == Status::NoDataNonFinite) {
            out.status = Status::NoDataNonFinite;
            out.reason = status_reason(out.status);
            out.nonfinite = true;
        } else if (probe_status == Status::NoDataOperatorError) {
            out.status = Status::NoDataOperatorError;
            out.reason = status_reason(out.status);
        } else if (probe_evals > 0) {
            out.method = has_trace ? "trace+probe" : "operator-picard+probe";
        }
    }
    out.probe_evaluations = std::max(out.probe_evaluations, 0);
    if (out.method == "trace" && (has_problem && cfg.enable_operator_probes &&
                                  out.probe_evaluations == 0)) {
        out.method = "trace";
    }

    return out;
}

// ---------------------------------------------------------------------------
// Recommender
// ---------------------------------------------------------------------------

namespace {

struct RowModel {
    int32_t row = -1;
    double initial = kNotAvailable;
    double q = kNotAvailable;
    double cos_theta = 1.0;
    bool valid = false;
};

struct Candidate {
    RecommendedMode mode = RecommendedMode::Off;
    int32_t n_loops = 1;
    double alpha0 = 1.0;
    double gamma = 1.0;
    double damping = 1.0;
    int32_t anderson_memory = 4;
    double predicted_final = kNotAvailable;
    int64_t cost = 1;
    bool reaches = false;
    bool safe = false;
    int32_t tie_order = 0;
    int32_t param_order = 0;
};

double pass_alpha_value(double alpha0, double gamma, int32_t pass_idx) noexcept {
    const double a0 = clamp_finite(alpha0, kMinAlpha, kMaxAlpha, kMinAlpha);
    const int32_t exp = (pass_idx > 1) ? (pass_idx - 1) : 0;
    if (exp == 0) return a0;
    const double g = clamp_finite(gamma, kMinAlpha, kMaxAlpha, kMinAlpha);
    const double raw = a0 * std::pow(g, static_cast<double>(exp));
    if (!finite(raw)) return kMinAlpha;
    return clamp_finite(raw, kMinAlpha, kMaxAlpha, kMinAlpha);
}

double mode1_factor(std::complex<double> lam, int32_t n_loops, double alpha0,
                    double gamma) {
    if (n_loops <= 1) return std::abs(lam);
    // pass 0: h1 = F(anchor), error e = lam * e_anchor (e_anchor = 1).
    std::complex<double> e = lam;
    for (int32_t p = 1; p < n_loops; ++p) {
        const double a = pass_alpha_value(alpha0, gamma, p);
        const std::complex<double> e_in = (1.0 - a) * std::complex<double>(1.0, 0.0) +
                                          a * e;
        e = lam * e_in;
    }
    return std::abs(e);
}

double mode2_factor(std::complex<double> lam, int32_t n_loops, double alpha0,
                    double gamma) {
    if (n_loops <= 1) return std::abs(lam);
    const std::complex<double> A = lam - 1.0;
    std::complex<double> e(1.0, 0.0);
    for (int32_t p = 0; p < n_loops; ++p) {
        const double s = pass_alpha_value(alpha0, gamma, p + 1);
        e *= (std::complex<double>(1.0, 0.0) + s * A +
              0.5 * s * s * A * A);
    }
    return std::abs(e);
}

double mode3_factor(std::complex<double> lam, int32_t n_loops, double alpha0,
                    double gamma) {
    if (n_loops <= 1) return std::abs(lam);
    const double mu = clamp_finite(gamma, 0.0, kMaxMomentum, 0.0);
    const std::complex<double> A = lam - 1.0;
    std::complex<double> e(1.0, 0.0);
    std::complex<double> v(0.0, 0.0);
    for (int32_t p = 0; p < n_loops; ++p) {
        const double a = pass_alpha_value(alpha0, gamma, p + 1);
        const std::complex<double> r = A * e;
        v = mu * v + a * r;
        e = e + v;
    }
    return std::abs(e);
}

// Classical RK4 stability polynomial R(s*A) = 1 + z + z^2/2 + z^3/6 + z^4/24
// applied once per pass to the linearised residual ODE dh/ds = F(h) - h
// (A = lambda - 1), mirroring looped_transformer mode 4 (4 evaluations/pass).
double rk4_factor(std::complex<double> lam, int32_t n_loops, double alpha0,
                  double gamma) {
    if (n_loops <= 1) return std::abs(lam);
    const std::complex<double> A = lam - 1.0;
    std::complex<double> e(1.0, 0.0);
    for (int32_t p = 0; p < n_loops; ++p) {
        const double s = pass_alpha_value(alpha0, gamma, p + 1);
        const std::complex<double> z = s * A;
        const std::complex<double> R =
                std::complex<double>(1.0, 0.0) +
                z * (std::complex<double>(1.0, 0.0) +
                     z * (std::complex<double>(0.5, 0.0) +
                          z * (std::complex<double>(1.0 / 6.0, 0.0) +
                               z * (1.0 / 24.0))));
        e *= R;
    }
    return std::abs(e);
}

bool solve_dense_small(std::vector<double> a, std::vector<double> b, int32_t n,
                       std::vector<double> & x) {
    if (n <= 0) return false;
    const size_t nn = static_cast<size_t>(n);
    double scale = 1.0;
    for (int32_t j = 0; j < n; ++j) {
        const double diag = std::fabs(a[static_cast<size_t>(j) * nn + static_cast<size_t>(j)]);
        if (finite(diag)) scale += diag;
    }
    for (int32_t col = 0; col < n; ++col) {
        int32_t pivot = col;
        double best = std::fabs(a[static_cast<size_t>(col) * nn + static_cast<size_t>(col)]);
        for (int32_t r = col + 1; r < n; ++r) {
            const double v = std::fabs(a[static_cast<size_t>(r) * nn + static_cast<size_t>(col)]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (!finite(best) || best <= 1e-14 * scale) return false;
        if (pivot != col) {
            for (int32_t k = 0; k < n; ++k) {
                std::swap(a[static_cast<size_t>(pivot) * nn + static_cast<size_t>(k)],
                          a[static_cast<size_t>(col) * nn + static_cast<size_t>(k)]);
            }
            std::swap(b[static_cast<size_t>(pivot)], b[static_cast<size_t>(col)]);
        }
        const double inv = 1.0 / a[static_cast<size_t>(col) * nn + static_cast<size_t>(col)];
        for (int32_t r = col + 1; r < n; ++r) {
            const double factor =
                    a[static_cast<size_t>(r) * nn + static_cast<size_t>(col)] * inv;
            if (factor == 0.0) continue;
            for (int32_t k = col; k < n; ++k) {
                a[static_cast<size_t>(r) * nn + static_cast<size_t>(k)] -=
                        factor * a[static_cast<size_t>(col) * nn + static_cast<size_t>(k)];
            }
            b[static_cast<size_t>(r)] -= factor * b[static_cast<size_t>(col)];
        }
    }
    x.assign(nn, 0.0);
    for (int32_t r = n - 1; r >= 0; --r) {
        double s = b[static_cast<size_t>(r)];
        for (int32_t k = r + 1; k < n; ++k) {
            s -= a[static_cast<size_t>(r) * nn + static_cast<size_t>(k)] *
                 x[static_cast<size_t>(k)];
        }
        const double d = a[static_cast<size_t>(r) * nn + static_cast<size_t>(r)];
        if (!finite(d) || std::fabs(d) <= 1e-14 * scale) return false;
        x[static_cast<size_t>(r)] = s / d;
        if (!finite(x[static_cast<size_t>(r)])) return false;
    }
    return true;
}

// Anderson surrogate on 1D/2D real representation of the dominant eigen mode.
// Mirrors the implicit_loop_solver guard: Tikhonov-regularised normal equations
// with a pivot guard and Banach fallback.
double mode4_factor(double q, double cos_theta, int32_t n_loops, int32_t memory,
                    double beta, double regularization) {
    const double ct = clamp_finite(cos_theta, -1.0, 1.0, 1.0);
    const double st2 = std::max(0.0, 1.0 - ct * ct);
    const double st = std::sqrt(st2);
    const int32_t d = (std::fabs(st) < 1e-12) ? 1 : 2;
    const double re = q * ct;
    const double im = q * st;
    std::vector<double> j(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    if (d == 1) {
        j[0] = re;
    } else {
        j[0] = re;
        j[1] = -im;
        j[2] = im;
        j[3] = re;
    }
    auto matvec = [&](const std::vector<double> & x) {
        std::vector<double> y(static_cast<size_t>(d), 0.0);
        for (int32_t r = 0; r < d; ++r) {
            double s = 0.0;
            for (int32_t c = 0; c < d; ++c) {
                s += j[static_cast<size_t>(r) * static_cast<size_t>(d) +
                       static_cast<size_t>(c)] * x[static_cast<size_t>(c)];
            }
            y[static_cast<size_t>(r)] = s;
        }
        return y;
    };
    auto residual = [&](const std::vector<double> & x) {
        std::vector<double> r = matvec(x);
        for (int32_t i = 0; i < d; ++i) r[static_cast<size_t>(i)] -= x[static_cast<size_t>(i)];
        return r;
    };
    auto norm2 = [&](const std::vector<double> & v) {
        double s = 0.0;
        for (double vv : v) s += vv * vv;
        return std::sqrt(s);
    };
    std::vector<double> x(static_cast<size_t>(d), 0.0);
    x[0] = 1.0;
    std::vector<double> r0 = residual(x);
    const double r0_norm = norm2(r0);
    if (!(r0_norm > 1e-15)) return 0.0;
    std::vector<std::vector<double>> hs;
    std::vector<std::vector<double>> rs;
    hs.push_back(x);
    rs.push_back(r0);
    double last_norm = r0_norm;
    for (int32_t it = 1; it <= n_loops; ++it) {
        std::vector<double> current_r = rs.back();
        std::vector<double> step(static_cast<size_t>(d), 0.0);
        for (int32_t i = 0; i < d; ++i) {
            step[static_cast<size_t>(i)] = beta * current_r[static_cast<size_t>(i)];
        }
        bool used_anderson = false;
        if (hs.size() >= 2u && memory >= 2) {
            const int32_t last = static_cast<int32_t>(hs.size()) - 1;
            const int32_t mk = std::min<int32_t>(memory, last);
            if (mk >= 1) {
                std::vector<double> a(static_cast<size_t>(mk) * static_cast<size_t>(mk), 0.0);
                std::vector<double> b(static_cast<size_t>(mk), 0.0);
                double trace = 0.0;
                for (int32_t jj = 0; jj < mk; ++jj) {
                    for (int32_t kk = 0; kk < mk; ++kk) {
                        double s = 0.0;
                        for (int32_t i = 0; i < d; ++i) {
                            const double dfj =
                                    rs[static_cast<size_t>(last - jj)][static_cast<size_t>(i)] -
                                    rs[static_cast<size_t>(last - jj - 1)][static_cast<size_t>(i)];
                            const double dfk =
                                    rs[static_cast<size_t>(last - kk)][static_cast<size_t>(i)] -
                                    rs[static_cast<size_t>(last - kk - 1)][static_cast<size_t>(i)];
                            s += dfj * dfk;
                        }
                        a[static_cast<size_t>(jj) * static_cast<size_t>(mk) +
                          static_cast<size_t>(kk)] = s;
                    }
                    double s = 0.0;
                    for (int32_t i = 0; i < d; ++i) {
                        const double dfj =
                                rs[static_cast<size_t>(last - jj)][static_cast<size_t>(i)] -
                                rs[static_cast<size_t>(last - jj - 1)][static_cast<size_t>(i)];
                        s += dfj * current_r[static_cast<size_t>(i)];
                    }
                    b[static_cast<size_t>(jj)] = s;
                    trace += a[static_cast<size_t>(jj) * static_cast<size_t>(mk) +
                               static_cast<size_t>(jj)];
                }
                const double scale = 1.0 + trace / static_cast<double>(mk);
                const double reg = std::max(0.0, regularization) * scale;
                for (int32_t jj = 0; jj < mk; ++jj) {
                    a[static_cast<size_t>(jj) * static_cast<size_t>(mk) +
                      static_cast<size_t>(jj)] += reg;
                }
                std::vector<double> gamma;
                if (solve_dense_small(a, b, mk, gamma)) {
                    for (int32_t i = 0; i < d; ++i) {
                        double sv = beta * current_r[static_cast<size_t>(i)];
                        for (int32_t jj = 0; jj < mk; ++jj) {
                            const double g = gamma[static_cast<size_t>(jj)];
                            const double dx =
                                    hs[static_cast<size_t>(last - jj)][static_cast<size_t>(i)] -
                                    hs[static_cast<size_t>(last - jj - 1)][static_cast<size_t>(i)];
                            const double df =
                                    rs[static_cast<size_t>(last - jj)][static_cast<size_t>(i)] -
                                    rs[static_cast<size_t>(last - jj - 1)][static_cast<size_t>(i)];
                            sv -= g * (dx + beta * df);
                        }
                        step[static_cast<size_t>(i)] = sv;
                    }
                    used_anderson |= true;
                    for (double sv : step) {
                        if (!finite(sv)) used_anderson = false;
                    }
                }
                if (!used_anderson) {
                    for (int32_t i = 0; i < d; ++i) {
                        step[static_cast<size_t>(i)] = beta * current_r[static_cast<size_t>(i)];
                    }
                }
            }
        }
        std::vector<double> xnew(static_cast<size_t>(d), 0.0);
        for (int32_t i = 0; i < d; ++i) {
            xnew[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + step[static_cast<size_t>(i)];
            if (!finite(xnew[static_cast<size_t>(i)])) return kNotAvailable;
        }
        const std::vector<double> rnew = residual(xnew);
        last_norm = norm2(rnew);
        if (!finite(last_norm)) return kNotAvailable;
        x.swap(xnew);
        hs.push_back(x);
        rs.push_back(rnew);
        while (static_cast<int32_t>(hs.size()) > memory + 1) {
            hs.erase(hs.begin());
            rs.erase(rs.begin());
        }
    }
    return last_norm / r0_norm;
}

double predict_residual(const Candidate & cand, const std::vector<RowModel> & rows) {
    double worst = 0.0;
    bool any = false;
    for (const RowModel & row : rows) {
        if (!row.valid) continue;
        const double ct = clamp_finite(row.cos_theta, -1.0, 1.0, 1.0);
        const double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
        const std::complex<double> lam(row.q * ct, row.q * st);
        double factor = kNotAvailable;
        switch (cand.mode) {
            case RecommendedMode::Off:
                factor = std::abs(lam);
                break;
            case RecommendedMode::AnchoredBanachCore:
                factor = mode1_factor(lam, cand.n_loops, cand.alpha0, cand.gamma);
                break;
            case RecommendedMode::HeunRk2Midpoint:
                factor = mode2_factor(lam, cand.n_loops, cand.alpha0, cand.gamma);
                break;
            case RecommendedMode::AcceleratedFixedPoint:
                factor = mode3_factor(lam, cand.n_loops, cand.alpha0, cand.gamma);
                break;
            case RecommendedMode::Anderson:
                factor = mode4_factor(row.q, row.cos_theta, cand.n_loops,
                                      cand.anderson_memory, cand.damping, 1e-12);
                break;
            case RecommendedMode::Rk4Residual:
                factor = rk4_factor(lam, cand.n_loops, cand.alpha0, cand.gamma);
                break;
        }
        if (!finite(factor)) continue;
        const double pred = std::max(0.0, row.initial) * factor;
        if (!finite(pred)) continue;
        if (!any || pred > worst) worst = pred;
        any = true;
    }
    return any ? worst : kNotAvailable;
}

int64_t plan_cost(RecommendedMode mode, int32_t n_loops) {
    if (mode == RecommendedMode::Off) return 1;
    if (mode == RecommendedMode::HeunRk2Midpoint) {
        if (n_loops <= 1) return 1;
        return static_cast<int64_t>(2) * static_cast<int64_t>(n_loops);
    }
    if (mode == RecommendedMode::Rk4Residual) {
        if (n_loops <= 1) return 1;
        return static_cast<int64_t>(4) * static_cast<int64_t>(n_loops);
    }
    if (mode == RecommendedMode::Anderson) {
        return static_cast<int64_t>(n_loops) + 1;
    }
    return static_cast<int64_t>(std::max(1, n_loops));
}

std::string fmt_compact(double v) {
    if (!finite(v)) return "null";
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(4) << v;
    return os.str();
}

} // namespace

Recommendation recommend(const StabilityAnalysis & analysis, const RecommendConfig & cfg) {
    Recommendation rec;
    rec.params.early_exit_residual_tol = cfg.target_tol;
    rec.eval_budget = cfg.eval_budget;

    if (!recommend_config_valid(cfg)) {
        rec.status = Status::NoDataInvalidConfig;
        rec.reason = status_reason(rec.status);
        rec.mode = RecommendedMode::Off;
        rec.mode_name = mode_name(rec.mode);
        rec.looped_transformer_mode = 0;
        rec.params.n_loops = 1;
        rec.params.core_evaluations_per_step = 0;
        rec.rationale = "invalid recommend config";
        return rec;
    }

    if (analysis.status != Status::Ok) {
        rec.status = analysis.status;
        rec.mode = RecommendedMode::Off;
        rec.mode_name = mode_name(rec.mode);
        rec.looped_transformer_mode = 0;
        rec.params.n_loops = 1;
        rec.params.alpha0 = 1.0;
        rec.params.gamma = 1.0;
        rec.params.schedule = Schedule::Constant;
        rec.params.core_evaluations_per_step = 0;
        rec.params.early_exit_residual_tol = cfg.target_tol;
        rec.estimated_evaluation_cost = 1;
        rec.safe = false;
        rec.reaches_target = false;
        rec.predicted_final_residual = analysis.final_residual;
        rec.prediction_basis = "none";
        rec.reason = (analysis.status == Status::RedDivergence)
                             ? "RED:divergence-not-recommended"
                             : analysis.reason;
        rec.rationale = "analysis not usable for a safe loop recommendation";
        return rec;
    }

    const double q_global = analysis.contraction_estimate;
    const double rho_global = finite(analysis.spectral_radius_estimate)
                                      ? analysis.spectral_radius_estimate
                                      : q_global;
    if (!finite(q_global) || !finite(rho_global) || q_global >= 1.0 - 1e-12 ||
        rho_global >= 1.0 - 1e-12) {
        rec.status = Status::RedDivergence;
        rec.reason = "RED:noncontractive-no-safe-loop";
        rec.mode = RecommendedMode::Off;
        rec.mode_name = mode_name(rec.mode);
        rec.looped_transformer_mode = 0;
        rec.requires_graph_change = false;
        rec.safe = false;
        rec.reaches_target = false;
        rec.params.n_loops = 1;
        rec.params.alpha0 = 1.0;
        rec.params.gamma = 1.0;
        rec.params.schedule = Schedule::Constant;
        rec.params.core_evaluations_per_step = 0;
        rec.estimated_evaluation_cost = 1;
        rec.predicted_final_residual = kNotAvailable;
        rec.prediction_basis = "none";
        rec.rationale = "non-contractive operator; looping is not recommended";
        return rec;
    }

    std::vector<RowModel> rows;
    if (!analysis.rows.empty()) {
        rows.reserve(analysis.rows.size());
        for (const RowAnalysis & ra : analysis.rows) {
            RowModel m;
            m.row = ra.row;
            m.initial = finite(ra.initial_residual) ? ra.initial_residual
                                                    : analysis.initial_residual;
            double q = finite(ra.contraction_estimate) ? ra.contraction_estimate
                                                       : ra.residual_decay_rate;
            if (!finite(q) || q <= 0.0) q = q_global;
            m.q = q;
            m.cos_theta = finite(ra.oscillation_score) ? ra.oscillation_score
                                                       : (finite(analysis.oscillation_score)
                                                                  ? analysis.oscillation_score
                                                                  : 1.0);
            m.valid = finite(m.initial) && finite(m.q);
            rows.push_back(m);
        }
    } else {
        RowModel m;
        m.row = 0;
        m.initial = analysis.initial_residual;
        m.q = q_global;
        m.cos_theta = finite(analysis.oscillation_score) ? analysis.oscillation_score : 1.0;
        m.valid = finite(m.initial) && finite(m.q);
        rows.push_back(m);
    }
    double baseline_initial = 0.0;
    bool have_row = false;
    for (const RowModel & m : rows) {
        if (!m.valid) continue;
        if (!have_row || m.initial > baseline_initial) baseline_initial = m.initial;
        have_row = true;
    }
    if (!have_row) {
        rec.status = Status::NoDataDegenerate;
        rec.reason = status_reason(rec.status);
        rec.mode = RecommendedMode::Off;
        rec.mode_name = mode_name(rec.mode);
        rec.params.n_loops = 1;
        rec.params.core_evaluations_per_step = 0;
        rec.safe = false;
        rec.prediction_basis = "none";
        rec.rationale = "no usable row model";
        return rec;
    }

    // Anderson hint parameters (always filled; selected only when graph change
    // is allowed and Anderson is enabled).
    const double cond = analysis.conditioning_proxy;
    int32_t anderson_mem_hint = 4;
    if (q_global > 0.95 || (finite(cond) && cond > 20.0)) {
        anderson_mem_hint = 8;
    } else if (analysis.oscillatory || (finite(cond) && cond > 5.0)) {
        anderson_mem_hint = 6;
    }

    auto make_candidate = [&](RecommendedMode mode, int32_t n, double a0, double gm,
                              double damp, int32_t mem, int32_t tie, int32_t porder) {
        Candidate c;
        c.mode = mode;
        c.n_loops = n;
        c.alpha0 = a0;
        c.gamma = gm;
        c.damping = damp;
        c.anderson_memory = mem;
        c.cost = plan_cost(mode, n);
        c.tie_order = tie;
        c.param_order = porder;
        c.predicted_final = predict_residual(c, rows);
        c.reaches = finite(c.predicted_final) && c.predicted_final <= cfg.target_tol;
        c.safe = finite(c.predicted_final) && finite(baseline_initial) &&
                 c.predicted_final < baseline_initial * (1.0 - 1e-12) &&
                 q_global < 1.0;
        return c;
    };

    std::vector<Candidate> candidates;
    if (cfg.allow_off) {
        candidates.push_back(make_candidate(RecommendedMode::Off, 1, 1.0, 1.0, 1.0,
                                            anderson_mem_hint, 0, 0));
    }

    const double alpha_grid[5] = {0.25, 0.35, 0.5, 0.75, 1.0};
    const double gamma_grid[5] = {0.5, 0.65, 0.8, 0.9, 1.0};

    auto add_grid_mode = [&](RecommendedMode mode, int32_t evals_per_pass, int32_t tie) {
        const int32_t per_pass = std::max(1, evals_per_pass);
        const int32_t max_feasible =
                std::min(cfg.max_loops,
                         static_cast<int32_t>(std::min<int64_t>(
                                 cfg.eval_budget / per_pass, kMaxLoopsCap)));
        const int32_t n_start = std::max(2, cfg.min_loops);
        if (max_feasible < n_start) return;
        int32_t porder = 0;
        for (int32_t n = n_start; n <= max_feasible; ++n) {
            Candidate best;
            bool have_best = false;
            for (int32_t ai = 0; ai < 5; ++ai) {
                for (int32_t gi = 0; gi < 5; ++gi) {
                    const Candidate c = make_candidate(mode, n, alpha_grid[ai], gamma_grid[gi],
                                                       1.0, anderson_mem_hint, tie, porder++);
                    if (!finite(c.predicted_final)) continue;
                    if (!have_best || c.predicted_final < best.predicted_final - 1e-300) {
                        best = c;
                        have_best = true;
                    }
                }
            }
            if (have_best) candidates.push_back(best);
        }
    };

    add_grid_mode(RecommendedMode::AnchoredBanachCore, 1, 1);
    if (cfg.allow_heun) add_grid_mode(RecommendedMode::HeunRk2Midpoint, 2, 2);
    if (cfg.allow_nesterov) add_grid_mode(RecommendedMode::AcceleratedFixedPoint, 1, 3);
    if (cfg.allow_rk4) add_grid_mode(RecommendedMode::Rk4Residual, 4, 4);
    if (cfg.allow_anderson && cfg.allow_graph_change) {
        const int32_t max_feasible =
                std::min(cfg.max_loops, static_cast<int32_t>(std::min<int64_t>(
                                                cfg.eval_budget - 1, kMaxLoopsCap)));
        const int32_t n_start = std::max(1, cfg.min_loops);
        const int32_t mem_grid[4] = {2, 4, 6, 8};
        const double damp_grid[3] = {0.5, 0.75, 1.0};
        int32_t porder = 0;
        for (int32_t n = n_start; n <= max_feasible; ++n) {
            Candidate best;
            bool have_best = false;
            for (int32_t mi = 0; mi < 4; ++mi) {
                for (int32_t di = 0; di < 3; ++di) {
                    const Candidate c = make_candidate(RecommendedMode::Anderson, n, 1.0, 1.0,
                                                        damp_grid[di], mem_grid[mi], 4, porder++);
                    if (!finite(c.predicted_final)) continue;
                    if (!have_best || c.predicted_final < best.predicted_final - 1e-300) {
                        best = c;
                        have_best = true;
                    }
                }
            }
            if (have_best) candidates.push_back(best);
        }
    }

    if (candidates.empty()) {
        rec.status = Status::NoDataBudgetExhausted;
        rec.reason = status_reason(rec.status);
        rec.mode = RecommendedMode::Off;
        rec.mode_name = mode_name(rec.mode);
        rec.looped_transformer_mode = 0;
        rec.eval_budget = cfg.eval_budget;
        rec.safe = false;
        rec.reaches_target = false;
        rec.prediction_basis = "none";
        rec.params.core_evaluations_per_step = 0;
        rec.rationale = "no candidate plan fits the evaluation budget";
        return rec;
    }

    const Candidate * best = nullptr;
    for (const Candidate & c : candidates) {
        if (!best) {
            best = &c;
            continue;
        }
        const bool c_reach = c.reaches;
        const bool b_reach = best->reaches;
        if (c_reach != b_reach) {
            if (c_reach) best = &c;
            continue;
        }
        if (c_reach && b_reach) {
            if (c.cost != best->cost) {
                if (c.cost < best->cost) best = &c;
                continue;
            }
            if (c.predicted_final < best->predicted_final - 1e-300) {
                best = &c;
                continue;
            }
        } else {
            // Neither reaches target: prefer the lowest predicted residual then
            // the cheapest plan; never prefer an unsafe plan over a safe one.
            if (c.safe != best->safe) {
                if (c.safe) best = &c;
                continue;
            }
            if (c.predicted_final < best->predicted_final - 1e-300) {
                best = &c;
                continue;
            }
            if (c.predicted_final > best->predicted_final + 1e-300) continue;
            if (c.cost < best->cost) {
                best = &c;
                continue;
            }
        }
        if (c.mode < best->mode) {
            best = &c;
            continue;
        }
        if (c.mode == best->mode && c.n_loops < best->n_loops) {
            best = &c;
            continue;
        }
        if (c.mode == best->mode && c.n_loops == best->n_loops &&
            c.tie_order < best->tie_order) {
            best = &c;
            continue;
        }
        if (c.mode == best->mode && c.n_loops == best->n_loops &&
            c.tie_order == best->tie_order && c.param_order < best->param_order) {
            best = &c;
        }
    }

    const Candidate chosen = *best;
    rec.status = Status::Ok;
    rec.reason = chosen.reaches ? "OK:recommended" : "OK:best-effort-under-budget";
    rec.mode = chosen.mode;
    rec.mode_name = mode_name(chosen.mode);
    rec.looped_transformer_mode =
            (chosen.mode == RecommendedMode::Anderson)
                    ? -1
                    : (chosen.mode == RecommendedMode::Rk4Residual
                               ? 4
                               : static_cast<int32_t>(chosen.mode));
    rec.requires_graph_change = (chosen.mode == RecommendedMode::Anderson);
    rec.safe = chosen.safe;
    rec.reaches_target = chosen.reaches;
    rec.eval_budget = cfg.eval_budget;
    rec.estimated_evaluation_cost = chosen.cost;
    rec.estimated_evals_to_target = chosen.reaches ? static_cast<int32_t>(chosen.cost) : -1;
    rec.predicted_final_residual = chosen.predicted_final;
    rec.prediction_basis = (chosen.mode == RecommendedMode::Anderson)
                                   ? "linear-eigen-anderson-surrogate"
                                   : (chosen.mode == RecommendedMode::Rk4Residual
                                              ? "linear-eigen-rk4-surrogate"
                                              : "linear-eigen-model");

    rec.params = LoopParameters();
    rec.params.n_loops = chosen.n_loops;
    rec.params.alpha0 = chosen.alpha0;
    rec.params.gamma = chosen.gamma;
    rec.params.schedule = (chosen.gamma >= 0.999999) ? Schedule::Constant
                                                      : Schedule::GeometricDecay;
    rec.params.momentum =
            (chosen.mode == RecommendedMode::AcceleratedFixedPoint)
                    ? clamp_finite(chosen.gamma, 0.0, kMaxMomentum, 0.0)
                    : 0.0;
    rec.params.damping = (chosen.mode == RecommendedMode::Anderson) ? chosen.damping
                                                                    : chosen.alpha0;
    rec.params.anderson_memory =
            (chosen.mode == RecommendedMode::Anderson) ? chosen.anderson_memory
                                                       : anderson_mem_hint;
    if (chosen.mode == RecommendedMode::Anderson) {
        rec.params.damping = chosen.damping;
    } else if (chosen.mode == RecommendedMode::Off) {
        rec.params.alpha0 = 1.0;
        rec.params.gamma = 1.0;
        rec.params.schedule = Schedule::Constant;
        rec.params.damping = 1.0;
    }
    rec.params.anderson_regularization = 1e-12;
    rec.params.trust_region = 64.0;
    rec.params.early_exit_residual_tol = cfg.target_tol;
    rec.params.core_evaluations_per_step =
            (chosen.mode == RecommendedMode::Off)
                    ? 0
                    : (chosen.mode == RecommendedMode::HeunRk2Midpoint
                               ? 2
                               : (chosen.mode == RecommendedMode::Rk4Residual ? 4 : 1));

    // Per-row loop hints using the selected mode/params.
    bool heterogeneous = false;
    int32_t first_loops = -1;
    rec.row_loops.clear();
    for (const RowModel & rm : rows) {
        RowLoopHint hint;
        hint.row = rm.row;
        if (rm.valid) {
            int32_t found = -1;
            const int32_t max_loops = cfg.max_loops;
            if (chosen.mode == RecommendedMode::Off) {
                const Candidate c = make_candidate(RecommendedMode::Off, 1, 1.0, 1.0, 1.0,
                                                   anderson_mem_hint, 0, 0);
                std::vector<RowModel> single{rm};
                const double p = predict_residual(c, single);
                if (finite(p) && p <= cfg.target_tol) found = 1;
            } else {
                for (int32_t n = 1; n <= max_loops; ++n) {
                    const int64_t cost = plan_cost(chosen.mode, n);
                    if (cost > cfg.eval_budget) break;
                    Candidate c = chosen;
                    c.n_loops = n;
                    std::vector<RowModel> single{rm};
                    const double p = predict_residual(c, single);
                    if (finite(p) && p <= cfg.target_tol) {
                        found = n;
                        break;
                    }
                }
            }
            hint.loops_to_target = found;
            hint.reaches_target = found > 0;
            if (found > 0) {
                if (first_loops < 0) first_loops = found;
                if (found != first_loops) heterogeneous = true;
            }
        }
        rec.row_loops.push_back(hint);
    }
    if (analysis.rows.size() > 1 && (heterogeneous ||
        (finite(cond) && cond > 1.2))) {
        rec.params.per_row_early_exit = true;
    } else {
        rec.params.per_row_early_exit = false;
    }

    std::ostringstream rat;
    rat.imbue(std::locale::classic());
    rat << "cheapest safe plan";
    if (chosen.reaches) rat << " reaching target";
    rat << " under eval_budget=" << cfg.eval_budget
        << "; mode=" << mode_name(chosen.mode)
        << " n_loops=" << chosen.n_loops
        << " predicted_residual=" << fmt_compact(chosen.predicted_final)
        << " cost=" << chosen.cost
        << " basis=" << rec.prediction_basis
        << " rows=" << rows.size()
        << " per_row_early_exit=" << (rec.params.per_row_early_exit ? 1 : 0)
        << " requires_graph_change=" << (rec.requires_graph_change ? 1 : 0);
    rec.rationale = rat.str();
    return rec;
}

// ---------------------------------------------------------------------------
// Canonical JSON + receipt
// ---------------------------------------------------------------------------

namespace {

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (unsigned char c : in) {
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
                    out += static_cast<char>(c);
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

std::string row_json(const RowAnalysis & row) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "row", std::to_string(row.row));
    append_kv(o, f, "first_element", std::to_string(row.first_element));
    append_kv(o, f, "elements", std::to_string(row.elements));
    append_kv(o, f, "initial_residual", j_num(row.initial_residual));
    append_kv(o, f, "final_residual", j_num(row.final_residual));
    append_kv(o, f, "best_residual", j_num(row.best_residual));
    append_kv(o, f, "residual_decay_rate", j_num(row.residual_decay_rate));
    append_kv(o, f, "contraction_estimate", j_num(row.contraction_estimate));
    append_kv(o, f, "lipschitz_proxy", j_num(row.lipschitz_proxy));
    append_kv(o, f, "oscillation_score", j_num(row.oscillation_score));
    append_kv(o, f, "steps_to_target", std::to_string(row.steps_to_target));
    append_kv(o, f, "converged", j_bool(row.converged));
    append_kv(o, f, "oscillatory", j_bool(row.oscillatory));
    append_kv(o, f, "diverging", j_bool(row.diverging));
    append_kv(o, f, "status", j_str(status_reason(row.status)));
    o += "}";
    return o;
}

std::string params_json(const LoopParameters & p) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "n_loops", std::to_string(p.n_loops));
    append_kv(o, f, "alpha0", j_num(p.alpha0));
    append_kv(o, f, "gamma", j_num(p.gamma));
    append_kv(o, f, "schedule", j_str(schedule_name(p.schedule)));
    append_kv(o, f, "momentum", j_num(p.momentum));
    append_kv(o, f, "damping", j_num(p.damping));
    append_kv(o, f, "anderson_memory", std::to_string(p.anderson_memory));
    append_kv(o, f, "anderson_regularization", j_num(p.anderson_regularization));
    append_kv(o, f, "trust_region", j_num(p.trust_region));
    append_kv(o, f, "per_row_early_exit", j_bool(p.per_row_early_exit));
    append_kv(o, f, "early_exit_residual_tol", j_num(p.early_exit_residual_tol));
    append_kv(o, f, "core_evaluations_per_step",
              std::to_string(p.core_evaluations_per_step));
    o += "}";
    return o;
}

std::string recommendation_json(const Recommendation & r) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "status", j_str(status_reason(r.status)));
    append_kv(o, f, "status_code", std::to_string(static_cast<int32_t>(r.status)));
    append_kv(o, f, "reason", j_str(r.reason));
    append_kv(o, f, "mode", std::to_string(static_cast<int32_t>(r.mode)));
    append_kv(o, f, "mode_name", j_str(r.mode_name));
    append_kv(o, f, "looped_transformer_mode", std::to_string(r.looped_transformer_mode));
    append_kv(o, f, "requires_graph_change", j_bool(r.requires_graph_change));
    append_kv(o, f, "safe", j_bool(r.safe));
    append_kv(o, f, "reaches_target", j_bool(r.reaches_target));
    append_kv(o, f, "eval_budget", std::to_string(r.eval_budget));
    append_kv(o, f, "estimated_evaluation_cost",
              std::to_string(r.estimated_evaluation_cost));
    append_kv(o, f, "estimated_evals_to_target",
              std::to_string(r.estimated_evals_to_target));
    append_kv(o, f, "predicted_final_residual", j_num(r.predicted_final_residual));
    append_kv(o, f, "prediction_basis", j_str(r.prediction_basis));
    append_kv(o, f, "params", params_json(r.params));
    std::string arr = "[";
    for (size_t i = 0; i < r.row_loops.size(); ++i) {
        if (i > 0u) arr += ',';
        const RowLoopHint & h = r.row_loops[i];
        arr += "{";
        bool hf = true;
        append_kv(arr, hf, "row", std::to_string(h.row));
        append_kv(arr, hf, "loops_to_target", std::to_string(h.loops_to_target));
        append_kv(arr, hf, "reaches_target", j_bool(h.reaches_target));
        arr += "}";
    }
    arr += "]";
    append_kv(o, f, "row_loops", arr);
    append_kv(o, f, "rationale", j_str(r.rationale));
    o += "}";
    return o;
}

std::string analysis_json(const StabilityAnalysis & a) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "status", j_str(status_reason(a.status)));
    append_kv(o, f, "status_code", std::to_string(static_cast<int32_t>(a.status)));
    append_kv(o, f, "reason", j_str(a.reason));
    append_kv(o, f, "method", j_str(a.method));
    append_kv(o, f, "evidence_label", j_str(a.evidence_label));
    append_kv(o, f, "dim", std::to_string(a.dim));
    append_kv(o, f, "n_rows", std::to_string(a.n_rows));
    append_kv(o, f, "samples_input", std::to_string(a.samples_input));
    append_kv(o, f, "samples_used", std::to_string(a.samples_used));
    append_kv(o, f, "evaluations_used", std::to_string(a.evaluations_used));
    append_kv(o, f, "probe_evaluations", std::to_string(a.probe_evaluations));
    append_kv(o, f, "initial_residual", j_num(a.initial_residual));
    append_kv(o, f, "final_residual", j_num(a.final_residual));
    append_kv(o, f, "best_residual", j_num(a.best_residual));
    append_kv(o, f, "residual_decay_rate", j_num(a.residual_decay_rate));
    append_kv(o, f, "contraction_estimate", j_num(a.contraction_estimate));
    append_kv(o, f, "spectral_radius_estimate", j_num(a.spectral_radius_estimate));
    append_kv(o, f, "lipschitz_proxy", j_num(a.lipschitz_proxy));
    append_kv(o, f, "conditioning_proxy", j_num(a.conditioning_proxy));
    append_kv(o, f, "spectral_basis", j_str(a.spectral_basis));
    append_kv(o, f, "conditioning_basis", j_str(a.conditioning_basis));
    append_kv(o, f, "oscillation_score", j_num(a.oscillation_score));
    append_kv(o, f, "oscillatory", j_bool(a.oscillatory));
    append_kv(o, f, "diverging", j_bool(a.diverging));
    append_kv(o, f, "nonfinite", j_bool(a.nonfinite));
    append_kv(o, f, "degenerate", j_bool(a.degenerate));
    append_kv(o, f, "picard_consistent", j_bool(a.picard_consistent));
    append_kv(o, f, "steps_to_target", std::to_string(a.steps_to_target));
    std::string arr = "[";
    for (size_t i = 0; i < a.rows.size(); ++i) {
        if (i > 0u) arr += ',';
        arr += row_json(a.rows[i]);
    }
    arr += "]";
    append_kv(o, f, "rows", arr);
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
    append_kv(o, f, "schema", "\"cyber-llama.loop-stability-analyzer.v1\"");
    append_kv(o, f, "receipt_version", std::to_string(kReceiptVersion));
    append_kv(o, f, "execution_class", j_str(execution_class()));
    append_kv(o, f, "claim", j_str(claim()));
    append_kv(o, f, "scope_note", j_str(scope_note()));
    append_kv(o, f, "analysis", analysis_json(report.analysis));
    append_kv(o, f, "recommendation", recommendation_json(report.recommendation));
    o += "}";
    return o;
}

std::string receipt_sha256(const Report & report) {
    const std::string canonical = canonical_json(report);
    return sha256_bytes(canonical.data(), canonical.size());
}

Report seal_report(const StabilityAnalysis & analysis, const Recommendation & recommendation) {
    Report r;
    r.analysis = analysis;
    r.recommendation = recommendation;
    r.canonical_json = canonical_json(r);
    r.receipt_sha256 = sha256_bytes(r.canonical_json.data(), r.canonical_json.size());
    return r;
}

Report analyze_and_recommend(const CalibrationInput & input,
                             const AnalyzerConfig & acfg,
                             const RecommendConfig & rcfg) {
    const StabilityAnalysis analysis = analyze(input, acfg);
    const Recommendation rec = recommend(analysis, rcfg);
    return seal_report(analysis, rec);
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
        if (report.canonical_json.find("\"schema\":\"cyber-llama.loop-stability-analyzer.v1\"") ==
            std::string::npos) {
            return false;
        }
        const std::string canonical = canonical_json(report);
        if (canonical != report.canonical_json) return false;
        return sha256_bytes(canonical.data(), canonical.size()) == hex;
    } catch (...) {
        return false;
    }
}

} // namespace loop_stability
} // namespace cyber_llama
