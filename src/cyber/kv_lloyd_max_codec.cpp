// Clean-room deterministic nonuniform scalar (Lloyd-Max) KV codec.
//
// Purely classical CPU code on the C++17 standard library. Deterministic:
// identical inputs produce bit-identical wire bytes. No quantum claim.

#include "cyber_llama/kv_lloyd_max_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace kvlloyd {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t kMagic[4] = { 'K', 'V', 'L', 'M' };

constexpr uint8_t kFlagRotated = 1u << 0;
constexpr uint8_t kFlagShared  = 1u << 1;
constexpr uint8_t kFlagPerRow  = 1u << 2;
constexpr uint8_t kFlagGlobal  = 1u << 3;
constexpr uint8_t kFlagRawRows = 1u << 4;
constexpr uint8_t kKnownFlags  = kFlagRotated | kFlagShared | kFlagPerRow |
                                kFlagGlobal | kFlagRawRows;

constexpr uint8_t kModeQuantized = 0;
constexpr uint8_t kModeRaw       = 1;

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime  = 1099511628211ull;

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

void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32-bit");
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(b, bits);
}

void write_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

float read_f32(const uint8_t * p) {
    const uint32_t bits = read_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// --- FNV-1a 64 ---------------------------------------------------------------

void fnv_update(uint64_t & h, const uint8_t * data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
}

// --- SHA-256 ----------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

class Sha256 {
public:
    Sha256() : h_{ 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u },
               total_(0), buf_len_(0) {}

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_ += len;
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bits = total_ * 8u;
        const uint8_t one = 0x80;
        update(&one, 1);
        const uint8_t zero = 0;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) {
            len[7 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu);
        }
        update(len, 8);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
    }

private:
    void transform(const uint8_t * block) {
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
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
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
    uint64_t total_;
    uint8_t buf_[64];
    size_t buf_len_;
};

std::array<uint8_t, 32> sha256_digest(const void * data, size_t len) {
    Sha256 sha;
    sha.update(data, len);
    std::array<uint8_t, 32> out{};
    sha.finish(out.data());
    return out;
}

// --- basic numeric helpers ---------------------------------------------------

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

bool levels_valid(const std::vector<float> & levels) {
    if (levels.empty()) {
        return false;
    }
    for (size_t i = 0; i < levels.size(); ++i) {
        if (!std::isfinite(levels[i])) {
            return false;
        }
        if (i > 0 && levels[i] < levels[i - 1]) {
            return false;
        }
    }
    return true;
}

// Nearest sorted level; ties go to the lower index (deterministic).
size_t nearest_level(const std::vector<float> & levels, float x) {
    const auto it = std::lower_bound(levels.begin(), levels.end(), x);
    if (it == levels.begin()) {
        return 0;
    }
    if (it == levels.end()) {
        return levels.size() - 1;
    }
    const size_t hi = static_cast<size_t>(it - levels.begin());
    const size_t lo = hi - 1;
    const double dlo = std::fabs(static_cast<double>(x) - static_cast<double>(levels[lo]));
    const double dhi = std::fabs(static_cast<double>(x) - static_cast<double>(levels[hi]));
    return (dhi < dlo) ? hi : lo;
}

double distortion(const float * data, size_t n, const std::vector<float> & levels) {
    if (n == 0) {
        return 0.0;
    }
    double se = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(data[i]) -
                         static_cast<double>(levels[nearest_level(levels, data[i])]);
        se += d * d;
    }
    return se / static_cast<double>(n);
}

double quantile_sorted(const std::vector<float> & s, double p) {
    if (s.empty()) {
        return 0.0;
    }
    if (s.size() == 1) {
        return static_cast<double>(s[0]);
    }
    const double pos = p * static_cast<double>(s.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, s.size() - 1);
    const double t = pos - static_cast<double>(lo);
    return (1.0 - t) * static_cast<double>(s[lo]) +
           t * static_cast<double>(s[hi]);
}

// Acklam's inverse normal CDF approximation (|error| < 1.15e-9).
double inv_norm(double p) {
    static const double a[] = {
        -3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02,
        -3.066479806614716e+01, 2.506628277459239e+00,
    };
    static const double b[] = {
        -5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01,
        -1.328068155288572e+01,
    };
    static const double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
        4.374664141464968e+00,  2.938163982698783e+00,
    };
    static const double d[] = {
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00,
    };
    const double plow = 0.02425;
    const double phigh = 1.0 - plow;
    if (p <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (p >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    if (p < plow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p > phigh) {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
}

double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// --- initialization ---------------------------------------------------------

void init_levels(const float * data, size_t n, uint16_t levels, LloydInit init,
                 std::vector<float> & out) {
    out.assign(levels, 0.0f);
    std::vector<float> sorted(data, data + n);
    std::sort(sorted.begin(), sorted.end());
    const double lo = static_cast<double>(sorted.front());
    const double hi = static_cast<double>(sorted.back());
    if (!(hi > lo)) {
        std::fill(out.begin(), out.end(), sorted.front());
        return;
    }

    switch (init) {
    case LloydInit::Uniform:
        for (uint16_t k = 0; k < levels; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(levels - 1);
            out[k] = static_cast<float>(lo + (hi - lo) * t);
        }
        break;
    case LloydInit::Quantile:
        for (uint16_t k = 0; k < levels; ++k) {
            const double p = (static_cast<double>(k) + 0.5) / static_cast<double>(levels);
            out[k] = static_cast<float>(quantile_sorted(sorted, p));
        }
        break;
    case LloydInit::Laplace: {
        const double med = quantile_sorted(sorted, 0.5);
        double dev = 0.0;
        for (size_t i = 0; i < n; ++i) {
            dev += std::fabs(static_cast<double>(data[i]) - med);
        }
        dev /= static_cast<double>(n);
        if (!(dev > 0.0)) {
            std::fill(out.begin(), out.end(), static_cast<float>(med));
            break;
        }
        for (uint16_t k = 0; k < levels; ++k) {
            const double p = (static_cast<double>(k) + 0.5) / static_cast<double>(levels);
            const double q = (p < 0.5) ? med + dev * std::log(2.0 * p)
                                      : med - dev * std::log(2.0 * (1.0 - p));
            out[k] = static_cast<float>(clampd(q, lo, hi));
        }
        break;
    }
    case LloydInit::Gaussian:
    default: {
        double sum = 0.0;
        double sumsq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double x = static_cast<double>(data[i]);
            sum += x;
            sumsq += x * x;
        }
        const double mean = sum / static_cast<double>(n);
        const double var = std::max(0.0, sumsq / static_cast<double>(n) - mean * mean);
        const double sd = std::sqrt(var);
        if (!(sd > 0.0)) {
            std::fill(out.begin(), out.end(), static_cast<float>(mean));
            break;
        }
        for (uint16_t k = 0; k < levels; ++k) {
            const double p = (static_cast<double>(k) + 0.5) / static_cast<double>(levels);
            out[k] = static_cast<float>(clampd(mean + sd * inv_norm(p), lo, hi));
        }
        break;
    }
    }
    std::sort(out.begin(), out.end());
}

// --- Lloyd-Max training -----------------------------------------------------

LloydStatus train_once(const float * data, size_t n, uint16_t levels,
                       LloydInit init, uint32_t max_iters, double tolerance,
                       std::vector<float> & codebook,
                       uint32_t * iterations, double * mse_out) {
    if (data == nullptr) {
        return LloydStatus::InvalidArgument;
    }
    if (n == 0) {
        return LloydStatus::InsufficientTraining;
    }
    if (levels < kLloydMinLevels || levels > kLloydMaxLevels) {
        return LloydStatus::InvalidConfig;
    }
    if (max_iters < 1 || max_iters > kLloydMaxIterations) {
        return LloydStatus::InvalidConfig;
    }
    if (!(tolerance >= 0.0) || !std::isfinite(tolerance)) {
        return LloydStatus::InvalidConfig;
    }
    if (!all_finite(data, n)) {
        return LloydStatus::NonFiniteInput;
    }

    init_levels(data, n, levels, init, codebook);

    std::vector<uint32_t> assign(n, std::numeric_limits<uint32_t>::max());
    std::vector<double> sums(levels, 0.0);
    std::vector<uint32_t> counts(levels, 0u);
    double prev_mse = std::numeric_limits<double>::infinity();
    double mse = 0.0;
    uint32_t used = 0;

    for (uint32_t it = 0; it < max_iters; ++it) {
        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t a = static_cast<uint32_t>(nearest_level(codebook, data[i]));
            if (a != assign[i]) {
                changed = true;
            }
            assign[i] = a;
        }
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0u);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t a = assign[i];
            sums[a] += static_cast<double>(data[i]);
            ++counts[a];
        }
        for (uint16_t k = 0; k < levels; ++k) {
            if (counts[k] == 0) {
                continue; // empty cell keeps its previous level (deterministic)
            }
            codebook[k] = static_cast<float>(sums[k] / static_cast<double>(counts[k]));
        }
        std::sort(codebook.begin(), codebook.end());
        mse = distortion(data, n, codebook);
        used = it + 1;
        if (!changed) {
            break;
        }
        if (tolerance > 0.0 && it > 0 &&
            prev_mse - mse <= tolerance * std::max(prev_mse, 1e-300)) {
            break;
        }
        prev_mse = mse;
    }

    if (iterations != nullptr) {
        *iterations = used;
    }
    if (mse_out != nullptr) {
        *mse_out = mse;
    }
    return LloydStatus::Ok;
}

// Deterministic multi-start: the requested initialization runs first, then
// every other canonical initialization. The lowest-distortion codebook wins
// (strict `<`, so ties keep the earlier start). This escapes the poor local
// optima a single quantile start can reach while staying bit-reproducible.
LloydStatus train_best(const float * data, size_t n, uint16_t levels,
                       LloydInit init, uint32_t max_iters, double tolerance,
                       std::vector<float> & codebook,
                       uint32_t * iterations, double * mse_out) {
    const LloydInit starts[4] = { init, LloydInit::Uniform,
                                  LloydInit::Gaussian, LloydInit::Laplace };
    bool seen[4] = { false, false, false, false };
    // Always include the empirical-quantile start as the fourth attempt.
    std::vector<float> best_cb;
    double best_mse = std::numeric_limits<double>::infinity();
    uint64_t total_iters = 0;

    auto attempt = [&](LloydInit s) -> LloydStatus {
        const int idx = static_cast<int>(s);
        if (seen[idx]) {
            return LloydStatus::Ok;
        }
        seen[idx] = true;
        std::vector<float> cb;
        uint32_t it = 0;
        double m = 0.0;
        const LloydStatus st =
            train_once(data, n, levels, s, max_iters, tolerance, cb, &it, &m);
        if (!lloyd_ok(st)) {
            return st;
        }
        total_iters += it;
        if (m < best_mse) {
            best_mse = m;
            best_cb = std::move(cb);
        }
        return LloydStatus::Ok;
    };

    for (int i = 0; i < 4; ++i) {
        const LloydStatus st = attempt(starts[i]);
        if (!lloyd_ok(st)) {
            return st;
        }
    }
    {
        const LloydStatus st = attempt(LloydInit::Quantile);
        if (!lloyd_ok(st)) {
            return st;
        }
    }

    codebook = std::move(best_cb);
    if (iterations != nullptr) {
        *iterations = total_iters > std::numeric_limits<uint32_t>::max()
                          ? std::numeric_limits<uint32_t>::max()
                          : static_cast<uint32_t>(total_iters);
    }
    if (mse_out != nullptr) {
        *mse_out = best_mse;
    }
    return LloydStatus::Ok;
}

// --- normalized Hadamard rotation -------------------------------------------

bool is_power_of_two(size_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

// Orthonormal Walsh-Hadamard transform; its own inverse (H is symmetric and
// the 1/sqrt(n) scale makes it orthogonal).
void fwht_normalized(float * v, size_t n) {
    if (n <= 1 || !is_power_of_two(n)) {
        return;
    }
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t base = 0; base < n; base += 2 * len) {
            for (size_t j = 0; j < len; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
    }
    const float scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(n)));
    for (size_t i = 0; i < n; ++i) {
        v[i] *= scale;
    }
}

// --- bit packing -------------------------------------------------------------

class BitWriter {
public:
    void put(uint32_t value, uint8_t bits) {
        if (bits == 0) {
            return;
        }
        const uint64_t mask = (uint64_t(1) << bits) - 1u;
        acc_ |= (static_cast<uint64_t>(value) & mask) << count_;
        count_ += bits;
        while (count_ >= 8) {
            buf_.push_back(static_cast<uint8_t>(acc_ & 0xFFu));
            acc_ >>= 8;
            count_ -= 8;
        }
    }
    std::vector<uint8_t> finish() {
        if (count_ > 0) {
            buf_.push_back(static_cast<uint8_t>(acc_ & 0xFFu));
            acc_ = 0;
            count_ = 0;
        }
        return std::move(buf_);
    }

private:
    std::vector<uint8_t> buf_;
    uint64_t acc_ = 0;
    uint32_t count_ = 0;
};

class BitReader {
public:
    BitReader(const uint8_t * p, size_t len) : p_(p), len_(len) {}

    bool get(uint8_t bits, uint32_t & value) {
        while (count_ < bits) {
            if (pos_ >= len_) {
                return false;
            }
            acc_ |= static_cast<uint64_t>(p_[pos_]) << count_;
            ++pos_;
            count_ += 8;
        }
        const uint64_t mask = (uint64_t(1) << bits) - 1u;
        value = static_cast<uint32_t>(acc_ & mask);
        acc_ >>= bits;
        count_ -= bits;
        return true;
    }

private:
    const uint8_t * p_;
    size_t len_;
    size_t pos_ = 0;
    uint64_t acc_ = 0;
    uint32_t count_ = 0;
};

size_t packed_bytes(size_t count, uint8_t bits) {
    return (count * static_cast<size_t>(bits) + 7u) / 8u;
}

// --- size helpers ------------------------------------------------------------

LloydStatus codebook_count_for(const LloydConfig & cfg, uint32_t rows,
                               uint32_t & count) {
    switch (cfg.scope) {
    case LloydScope::PerRow:
        count = rows;
        return LloydStatus::Ok;
    case LloydScope::Shared:
    case LloydScope::Global:
        count = 1;
        return LloydStatus::Ok;
    default:
        return LloydStatus::InvalidConfig;
    }
}

} // namespace

// =============================================================================
// Public: status / names
// =============================================================================

const char * lloyd_status_reason(LloydStatus status) noexcept {
    switch (status) {
    case LloydStatus::Ok:                   return "OK";
    case LloydStatus::InvalidArgument:      return "NODATA:invalid-argument";
    case LloydStatus::InvalidConfig:        return "NODATA:invalid-config";
    case LloydStatus::EmptyInput:           return "NODATA:empty-input";
    case LloydStatus::ShapeMismatch:        return "NODATA:shape-mismatch";
    case LloydStatus::NonFiniteInput:       return "NODATA:non-finite-input";
    case LloydStatus::InsufficientTraining: return "NODATA:insufficient-training";
    case LloydStatus::Overflow:             return "RED:overflow";
    case LloydStatus::EncodeLimit:          return "RED:encode-limit";
    case LloydStatus::TruncatedWire:        return "RED:truncated-wire";
    case LloydStatus::BadMagic:             return "RED:bad-magic";
    case LloydStatus::UnsupportedVersion:   return "RED:unsupported-version";
    case LloydStatus::ChecksumMismatch:     return "RED:checksum-mismatch";
    case LloydStatus::ShaMismatch:          return "RED:sha-mismatch";
    case LloydStatus::MalformedHeader:      return "RED:malformed-header";
    case LloydStatus::MalformedPayload:     return "RED:malformed-payload";
    case LloydStatus::NonCanonical:         return "RED:non-canonical";
    case LloydStatus::TrailingData:         return "RED:trailing-data";
    }
    return "RED:unknown-status";
}

const char * lloyd_init_name(LloydInit init) noexcept {
    switch (init) {
    case LloydInit::Uniform:  return "uniform";
    case LloydInit::Gaussian: return "gaussian";
    case LloydInit::Laplace:  return "laplace";
    case LloydInit::Quantile: return "quantile";
    }
    return "unknown";
}

const char * lloyd_scope_name(LloydScope scope) noexcept {
    switch (scope) {
    case LloydScope::PerRow: return "per-row";
    case LloydScope::Shared: return "shared";
    case LloydScope::Global: return "global";
    }
    return "unknown";
}

uint8_t lloyd_bits_for_levels(uint16_t levels) noexcept {
    if (levels < 2) {
        return 0;
    }
    uint8_t bits = 0;
    uint32_t span = 1;
    while (span < levels) {
        span <<= 1;
        ++bits;
    }
    return bits;
}

// =============================================================================
// Public: config validation
// =============================================================================

bool lloyd_config_valid(const LloydConfig & cfg, std::string * reason) {
    auto fail = [&](const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };
    if (cfg.row_width == 0 || cfg.row_width > kLloydMaxRowWidth) {
        return fail("NODATA:row-width-out-of-range");
    }
    if (cfg.levels < kLloydMinLevels || cfg.levels > kLloydMaxLevels) {
        return fail("NODATA:levels-out-of-range");
    }
    if (cfg.max_iters < 1 || cfg.max_iters > kLloydMaxIterations) {
        return fail("NODATA:iterations-out-of-range");
    }
    if (!(cfg.tolerance >= 0.0) || !std::isfinite(cfg.tolerance)) {
        return fail("NODATA:tolerance-invalid");
    }
    if (!(cfg.max_rel_error >= 0.0) || !std::isfinite(cfg.max_rel_error)) {
        return fail("NODATA:error-budget-invalid");
    }
    if (cfg.rotate && !is_power_of_two(cfg.row_width)) {
        return fail("NODATA:rotation-requires-power-of-two-row");
    }
    if (cfg.scope == LloydScope::Global) {
        if (cfg.codebook.size() != cfg.levels) {
            return fail("NODATA:global-codebook-size");
        }
        if (!levels_valid(cfg.codebook)) {
            return fail("NODATA:global-codebook-invalid");
        }
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

// =============================================================================
// Public: training / primitives
// =============================================================================

LloydStatus lloyd_train_codebook(const float * data, size_t n, uint16_t levels,
                                 LloydInit init, uint32_t max_iters,
                                 double tolerance,
                                 std::vector<float> & codebook,
                                 uint32_t * iterations,
                                 double * mse) {
    return train_best(data, n, levels, init, max_iters, tolerance, codebook,
                      iterations, mse);
}

LloydStatus lloyd_train_codebook(const float * data, size_t n, uint16_t levels,
                                 const LloydConfig & cfg,
                                 std::vector<float> & codebook,
                                 uint32_t * iterations,
                                 double * mse) {
    return train_best(data, n, levels, cfg.init, cfg.max_iters, cfg.tolerance,
                      codebook, iterations, mse);
}

void lloyd_uniform_levels(float lo, float hi, uint16_t levels,
                          std::vector<float> & out) {
    out.clear();
    if (levels < 2) {
        return;
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        return;
    }
    out.resize(levels);
    if (!(hi > lo)) {
        std::fill(out.begin(), out.end(), lo);
        return;
    }
    const double step = (static_cast<double>(hi) - static_cast<double>(lo)) /
                        static_cast<double>(levels - 1);
    for (uint16_t k = 0; k < levels; ++k) {
        out[k] = static_cast<float>(static_cast<double>(lo) +
                                   step * static_cast<double>(k));
    }
}

double lloyd_mse(const float * data, size_t n,
                 const std::vector<float> & levels) {
    if (data == nullptr || n == 0 || levels.empty() || !levels_valid(levels)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (!all_finite(data, n)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return distortion(data, n, levels);
}

// =============================================================================
// Public: size estimation
// =============================================================================

LloydStatus lloyd_estimate_bytes(const LloydConfig & cfg, uint32_t rows,
                                 uint64_t & codebook_bytes,
                                 uint64_t & code_bytes,
                                 uint64_t & wire_bytes) {
    codebook_bytes = 0;
    code_bytes = 0;
    wire_bytes = 0;
    if (!lloyd_config_valid(cfg)) {
        return LloydStatus::InvalidConfig;
    }
    if (rows == 0 || rows > kLloydMaxRows) {
        return LloydStatus::InvalidArgument;
    }
    uint32_t cbs = 0;
    LloydStatus st = codebook_count_for(cfg, rows, cbs);
    if (!lloyd_ok(st)) {
        return st;
    }
    const uint8_t bits = lloyd_bits_for_levels(cfg.levels);
    const uint64_t per_cb = 2ull + static_cast<uint64_t>(cfg.levels) * 4ull;
    const uint64_t cb_total = per_cb * static_cast<uint64_t>(cbs);
    const uint64_t row_bytes =
        1ull + static_cast<uint64_t>(packed_bytes(cfg.row_width, bits));
    const uint64_t code_total = row_bytes * static_cast<uint64_t>(rows);
    if (cb_total > kLloydMaxWireBytes ||
        code_total > kLloydMaxWireBytes - cb_total) {
        return LloydStatus::EncodeLimit;
    }
    codebook_bytes = cb_total;
    code_bytes = code_total;
    wire_bytes = static_cast<uint64_t>(kLloydHeaderBytes) + cb_total +
                 code_total + static_cast<uint64_t>(kLloydTrailerBytes);
    if (wire_bytes > kLloydMaxWireBytes) {
        return LloydStatus::EncodeLimit;
    }
    return LloydStatus::Ok;
}

// =============================================================================
// Public: encode
// =============================================================================

LloydStatus lloyd_encode(const float * data, size_t n, const LloydConfig & cfg,
                         std::vector<uint8_t> & wire,
                         LloydStats * stats) {
    wire.clear();

    LloydStats st;
    st.row_width = cfg.row_width;
    st.levels = cfg.levels;
    st.bits = lloyd_bits_for_levels(cfg.levels);
    st.scope = static_cast<uint8_t>(cfg.scope);
    st.rotated = cfg.rotate;
    st.exact_fallback = cfg.exact_fallback;
    auto fail = [&](LloydStatus s) {
        st.status = s;
        if (stats != nullptr) {
            *stats = st;
        }
        return s;
    };

    if (data == nullptr) {
        return fail(LloydStatus::InvalidArgument);
    }
    if (n == 0) {
        return fail(LloydStatus::EmptyInput);
    }
    if (n > kLloydMaxElements) {
        return fail(LloydStatus::EncodeLimit);
    }
    if (!lloyd_config_valid(cfg)) {
        return fail(LloydStatus::InvalidConfig);
    }
    const size_t rw = cfg.row_width;
    if (n % rw != 0) {
        return fail(LloydStatus::ShapeMismatch);
    }
    const size_t rows_sz = n / rw;
    if (rows_sz == 0 || rows_sz > kLloydMaxRows) {
        return fail(LloydStatus::EncodeLimit);
    }
    const uint32_t rows = static_cast<uint32_t>(rows_sz);
    if (!all_finite(data, n)) {
        return fail(LloydStatus::NonFiniteInput);
    }

    uint32_t codebook_count = 0;
    if (!lloyd_ok(codebook_count_for(cfg, rows, codebook_count))) {
        return fail(LloydStatus::InvalidConfig);
    }
    // Early bound check before allocating per-row codebooks.
    {
        const uint64_t cb_est = (2ull + static_cast<uint64_t>(cfg.levels) * 4ull) *
                                static_cast<uint64_t>(codebook_count);
        const uint64_t row_worst =
            1ull + (cfg.exact_fallback
                        ? static_cast<uint64_t>(rw) * sizeof(float)
                        : static_cast<uint64_t>(packed_bytes(rw, st.bits)));
        const uint64_t row_est = static_cast<uint64_t>(rows) * row_worst;
        if (cb_est > kLloydMaxWireBytes ||
            row_est > kLloydMaxWireBytes - cb_est) {
            return fail(LloydStatus::EncodeLimit);
        }
    }

    // Work copy, optionally rotated into the training/encoding domain.
    std::vector<float> work(data, data + n);
    if (cfg.rotate) {
        for (uint32_t r = 0; r < rows; ++r) {
            fwht_normalized(&work[static_cast<size_t>(r) * rw], rw);
        }
    }

    // Learn the codebook(s).
    std::vector<std::vector<float>> codebooks(codebook_count);
    uint64_t total_iters = 0;
    if (cfg.scope == LloydScope::Global) {
        codebooks[0] = cfg.codebook;
    } else if (cfg.scope == LloydScope::Shared) {
        uint32_t it = 0;
        LloydStatus s = train_best(work.data(), work.size(), cfg.levels, cfg.init,
                                   cfg.max_iters, cfg.tolerance, codebooks[0],
                                   &it, nullptr);
        if (!lloyd_ok(s)) {
            return fail(s);
        }
        total_iters += it;
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t it = 0;
            LloydStatus s = train_best(&work[static_cast<size_t>(r) * rw], rw,
                                       cfg.levels, cfg.init, cfg.max_iters,
                                       cfg.tolerance, codebooks[r], &it, nullptr);
            if (!lloyd_ok(s)) {
                return fail(s);
            }
            total_iters += it;
        }
    }
    st.training_iterations =
        total_iters > std::numeric_limits<uint32_t>::max()
            ? std::numeric_limits<uint32_t>::max()
            : static_cast<uint32_t>(total_iters);

    // Encode rows and accumulate exact reconstruction error.
    std::vector<uint8_t> payload;
    const size_t code_bytes_row = packed_bytes(rw, st.bits);
    const size_t raw_bytes_row = rw * sizeof(float);
    std::vector<uint8_t> codes(rw, 0);

    double se = 0.0;
    double sref = 0.0;
    double sae = 0.0;
    double max_ae = 0.0;
    uint32_t raw_rows = 0;

    for (uint32_t r = 0; r < rows; ++r) {
        const float * row = &work[static_cast<size_t>(r) * rw];
        const float * orig = &data[static_cast<size_t>(r) * rw];
        const std::vector<float> & cb =
            codebooks[cfg.scope == LloydScope::PerRow ? r : 0];

        double row_se = 0.0;
        double row_ref = 0.0;
        for (size_t i = 0; i < rw; ++i) {
            const uint8_t code = static_cast<uint8_t>(nearest_level(cb, row[i]));
            codes[i] = code;
            const double d = static_cast<double>(row[i]) -
                             static_cast<double>(cb[code]);
            row_se += d * d;
            row_ref += static_cast<double>(row[i]) * static_cast<double>(row[i]);
        }
        const double row_rel =
            row_ref > 0.0 ? std::sqrt(row_se) / std::sqrt(row_ref)
                          : (row_se > 0.0 ? std::numeric_limits<double>::infinity()
                                          : 0.0);

        bool raw = false;
        if (cfg.exact_fallback && code_bytes_row >= raw_bytes_row) {
            raw = true;
        }
        if (cfg.exact_fallback && !raw && cfg.max_rel_error > 0.0 &&
            row_rel > cfg.max_rel_error) {
            raw = true;
        }

        payload.push_back(raw ? kModeRaw : kModeQuantized);
        if (raw) {
            ++raw_rows;
            for (size_t i = 0; i < rw; ++i) {
                push_f32(payload, orig[i]);
            }
        } else {
            BitWriter bw;
            for (size_t i = 0; i < rw; ++i) {
                bw.put(codes[i], st.bits);
            }
            const std::vector<uint8_t> packed = bw.finish();
            payload.insert(payload.end(), packed.begin(), packed.end());
            st.code_bytes += packed.size();
        }

        // Reconstruct for statistics (rotated rows are transformed back).
        std::vector<float> recon(rw, 0.0f);
        if (raw) {
            for (size_t i = 0; i < rw; ++i) {
                recon[i] = orig[i];
            }
        } else {
            for (size_t i = 0; i < rw; ++i) {
                recon[i] = cb[codes[i]];
            }
            if (cfg.rotate) {
                fwht_normalized(recon.data(), rw);
            }
        }
        for (size_t i = 0; i < rw; ++i) {
            const double d = static_cast<double>(orig[i]) -
                             static_cast<double>(recon[i]);
            se += d * d;
            sref += static_cast<double>(orig[i]) * static_cast<double>(orig[i]);
            const double ad = std::fabs(d);
            sae += ad;
            if (ad > max_ae) {
                max_ae = ad;
            }
        }
    }

    // Header.
    std::vector<uint8_t> header(kLloydHeaderBytes, 0);
    std::memcpy(header.data(), kMagic, sizeof(kMagic));
    write_u16(header.data() + 4, kLloydWireVersion);
    uint8_t flags = 0;
    if (cfg.rotate) {
        flags |= kFlagRotated;
    }
    switch (cfg.scope) {
    case LloydScope::PerRow: flags |= kFlagPerRow; break;
    case LloydScope::Shared: flags |= kFlagShared; break;
    case LloydScope::Global: flags |= kFlagGlobal; break;
    }
    if (raw_rows > 0) {
        flags |= kFlagRawRows;
    }
    header[6] = flags;
    header[7] = st.bits;
    write_u32(header.data() + 8, cfg.row_width);
    write_u32(header.data() + 12, rows);
    write_u32(header.data() + 16, static_cast<uint32_t>(n));
    write_u32(header.data() + 20, codebook_count);
    write_u16(header.data() + 24, cfg.levels);
    write_u16(header.data() + 26, 0);
    write_u32(header.data() + 28, st.training_iterations);
    write_u64(header.data() + 32, static_cast<uint64_t>(payload.size()));
    write_u32(header.data() + 48, raw_rows);
    write_u32(header.data() + 52, 0);
    write_u32(header.data() + 56, 0);
    write_u16(header.data() + 60, static_cast<uint16_t>(kLloydHeaderBytes));
    write_u16(header.data() + 62, 0);

    // Codebook section goes first in the payload: rebuild it cleanly.
    std::vector<uint8_t> full;
    full.reserve(payload.size() +
                 static_cast<size_t>(codebook_count) * (2 + cfg.levels * 4));
    for (uint32_t c = 0; c < codebook_count; ++c) {
        push_u16(full, static_cast<uint16_t>(codebooks[c].size()));
        for (float level : codebooks[c]) {
            push_f32(full, level);
        }
    }
    st.codebook_bytes = static_cast<uint64_t>(full.size());
    full.insert(full.end(), payload.begin(), payload.end());
    st.raw_row_bytes = static_cast<uint64_t>(raw_rows) * raw_bytes_row;
    st.payload_bytes = static_cast<uint64_t>(full.size());
    write_u64(header.data() + 32, st.payload_bytes);

    uint64_t checksum = kFnvOffset;
    fnv_update(checksum, header.data(), 40);
    fnv_update(checksum, header.data() + 48, kLloydHeaderBytes - 48);
    fnv_update(checksum, full.data(), full.size());
    write_u64(header.data() + 40, checksum);

    wire.reserve(kLloydHeaderBytes + full.size() + kLloydTrailerBytes);
    wire.insert(wire.end(), header.begin(), header.end());
    wire.insert(wire.end(), full.begin(), full.end());
    const std::array<uint8_t, 32> digest = sha256_digest(wire.data(), wire.size());
    wire.insert(wire.end(), digest.begin(), digest.end());

    if (wire.size() > kLloydMaxWireBytes) {
        wire.clear();
        return fail(LloydStatus::EncodeLimit);
    }

    st.rows = rows;
    st.elements = static_cast<uint32_t>(n);
    st.codebooks = codebook_count;
    st.raw_rows = raw_rows;
    st.raw_bytes = static_cast<uint64_t>(n) * sizeof(float);
    st.wire_bytes = static_cast<uint64_t>(wire.size());
    st.memory_ratio = static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes);
    st.compression_ratio = static_cast<double>(st.raw_bytes) /
                           static_cast<double>(st.wire_bytes);
    st.mse = se / static_cast<double>(n);
    st.rmse = std::sqrt(st.mse);
    st.mae = sae / static_cast<double>(n);
    st.max_abs_error = max_ae;
    st.rel_frobenius_error =
        sref > 0.0 ? std::sqrt(se) / std::sqrt(sref)
                   : (se > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
    st.status = LloydStatus::Ok;
    if (stats != nullptr) {
        *stats = st;
    }
    return LloydStatus::Ok;
}

// =============================================================================
// Public: decode
// =============================================================================

LloydStatus lloyd_decode(const uint8_t * wire, size_t wire_len,
                         std::vector<float> & out,
                         LloydStats * stats) {
    out.clear();
    LloydStats st;
    auto fail = [&](LloydStatus s) {
        st.status = s;
        if (stats != nullptr) {
            *stats = st;
        }
        return s;
    };

    if (wire == nullptr) {
        return fail(LloydStatus::InvalidArgument);
    }
    if (wire_len < kLloydHeaderBytes + kLloydTrailerBytes) {
        return fail(LloydStatus::TruncatedWire);
    }
    if (std::memcmp(wire, kMagic, sizeof(kMagic)) != 0) {
        return fail(LloydStatus::BadMagic);
    }
    const uint16_t version = read_u16(wire + 4);
    if (version != kLloydWireVersion) {
        return fail(LloydStatus::UnsupportedVersion);
    }
    const uint8_t flags = wire[6];
    if ((flags & ~kKnownFlags) != 0) {
        return fail(LloydStatus::MalformedHeader);
    }
    const uint8_t bits = wire[7];
    const uint32_t row_width = read_u32(wire + 8);
    const uint32_t rows = read_u32(wire + 12);
    const uint32_t elements = read_u32(wire + 16);
    const uint32_t codebook_count = read_u32(wire + 20);
    const uint16_t levels = read_u16(wire + 24);
    const uint16_t reserved0 = read_u16(wire + 26);
    const uint32_t iterations = read_u32(wire + 28);
    const uint64_t payload_bytes = read_u64(wire + 32);
    const uint64_t stored_checksum = read_u64(wire + 40);
    const uint32_t raw_rows = read_u32(wire + 48);
    const uint16_t header_bytes = read_u16(wire + 60);

    if (reserved0 != 0 || read_u32(wire + 52) != 0 || read_u32(wire + 56) != 0 ||
        read_u16(wire + 62) != 0 || header_bytes != kLloydHeaderBytes) {
        return fail(LloydStatus::MalformedHeader);
    }
    if (row_width == 0 || row_width > kLloydMaxRowWidth || rows == 0 ||
        rows > kLloydMaxRows || elements == 0 || elements > kLloydMaxElements) {
        return fail(LloydStatus::MalformedHeader);
    }
    if (levels < kLloydMinLevels || levels > kLloydMaxLevels ||
        bits != lloyd_bits_for_levels(levels)) {
        return fail(LloydStatus::MalformedHeader);
    }
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(row_width) !=
        static_cast<uint64_t>(elements)) {
        return fail(LloydStatus::MalformedHeader);
    }
    const int scope_bits = ((flags & kFlagPerRow) ? 1 : 0) +
                           ((flags & kFlagShared) ? 1 : 0) +
                           ((flags & kFlagGlobal) ? 1 : 0);
    if (scope_bits != 1) {
        return fail(LloydStatus::MalformedHeader);
    }
    const bool per_row = (flags & kFlagPerRow) != 0;
    if (codebook_count != (per_row ? rows : 1u)) {
        return fail(LloydStatus::MalformedHeader);
    }
    if ((flags & kFlagRotated) != 0 && !is_power_of_two(row_width)) {
        return fail(LloydStatus::MalformedHeader);
    }
    if (raw_rows > rows) {
        return fail(LloydStatus::MalformedHeader);
    }
    if (((flags & kFlagRawRows) != 0) != (raw_rows > 0)) {
        return fail(LloydStatus::MalformedHeader);
    }
    const uint64_t body_bytes =
        static_cast<uint64_t>(wire_len) -
        static_cast<uint64_t>(kLloydHeaderBytes + kLloydTrailerBytes);
    if (payload_bytes < body_bytes) {
        return fail(LloydStatus::TrailingData);
    }
    if (payload_bytes > body_bytes) {
        return fail(LloydStatus::TruncatedWire);
    }

    const uint8_t * payload = wire + kLloydHeaderBytes;
    uint64_t checksum = kFnvOffset;
    fnv_update(checksum, wire, 40);
    fnv_update(checksum, wire + 48, kLloydHeaderBytes - 48);
    fnv_update(checksum, payload, static_cast<size_t>(payload_bytes));
    if (checksum != stored_checksum) {
        return fail(LloydStatus::ChecksumMismatch);
    }
    const std::array<uint8_t, 32> digest =
        sha256_digest(wire, kLloydHeaderBytes + static_cast<size_t>(payload_bytes));
    if (std::memcmp(digest.data(), wire + kLloydHeaderBytes +
                    static_cast<size_t>(payload_bytes), 32) != 0) {
        return fail(LloydStatus::ShaMismatch);
    }

    // Parse the codebook section.
    const uint8_t * p = payload;
    size_t pos = 0;
    const size_t payload_len = static_cast<size_t>(payload_bytes);
    std::vector<std::vector<float>> codebooks(codebook_count);
    uint64_t codebook_bytes = 0;
    for (uint32_t c = 0; c < codebook_count; ++c) {
        if (pos + 2 > payload_len) {
            return fail(LloydStatus::MalformedPayload);
        }
        const uint16_t count = read_u16(p + pos);
        pos += 2;
        if (count != levels) {
            return fail(LloydStatus::MalformedPayload);
        }
        if (pos + static_cast<size_t>(count) * 4 > payload_len) {
            return fail(LloydStatus::MalformedPayload);
        }
        codebooks[c].resize(count);
        for (uint16_t k = 0; k < count; ++k) {
            codebooks[c][k] = read_f32(p + pos);
            pos += 4;
        }
        if (!levels_valid(codebooks[c])) {
            return fail(LloydStatus::MalformedPayload);
        }
        codebook_bytes += 2ull + static_cast<uint64_t>(count) * 4ull;
    }

    // Decode rows.
    const bool rotated = (flags & kFlagRotated) != 0;
    const size_t code_bytes_row = packed_bytes(row_width, bits);
    out.assign(elements, 0.0f);
    uint32_t raw_seen = 0;
    uint64_t code_bytes = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (pos >= payload_len) {
            return fail(LloydStatus::MalformedPayload);
        }
        const uint8_t mode = p[pos];
        ++pos;
        const size_t base = static_cast<size_t>(r) * row_width;
        if (mode == kModeRaw) {
            ++raw_seen;
            if (pos + row_width * sizeof(float) > payload_len) {
                return fail(LloydStatus::MalformedPayload);
            }
            for (uint32_t i = 0; i < row_width; ++i) {
                const float v = read_f32(p + pos);
                pos += 4;
                if (!std::isfinite(v)) {
                    return fail(LloydStatus::MalformedPayload);
                }
                out[base + i] = v;
            }
        } else if (mode == kModeQuantized) {
            if (pos + code_bytes_row > payload_len) {
                return fail(LloydStatus::MalformedPayload);
            }
            const std::vector<float> & cb = codebooks[per_row ? r : 0];
            BitReader br(p + pos, code_bytes_row);
            for (uint32_t i = 0; i < row_width; ++i) {
                uint32_t code = 0;
                if (!br.get(bits, code) || code >= levels) {
                    return fail(LloydStatus::NonCanonical);
                }
                out[base + i] = cb[code];
            }
            const size_t used = static_cast<size_t>(row_width) * bits;
            const uint8_t rem = static_cast<uint8_t>(used % 8);
            if (rem != 0) {
                const uint8_t last = p[pos + code_bytes_row - 1];
                if ((last >> rem) != 0) {
                    return fail(LloydStatus::NonCanonical);
                }
            }
            if (rotated) {
                fwht_normalized(&out[base], row_width);
            }
            pos += code_bytes_row;
            code_bytes += code_bytes_row;
        } else {
            return fail(LloydStatus::MalformedPayload);
        }
    }
    if (raw_seen != raw_rows) {
        return fail(LloydStatus::MalformedHeader);
    }
    if (pos != payload_len) {
        return fail(LloydStatus::TrailingData);
    }

    st.row_width = row_width;
    st.rows = rows;
    st.elements = elements;
    st.levels = levels;
    st.bits = bits;
    st.scope = per_row ? static_cast<uint8_t>(LloydScope::PerRow)
                       : ((flags & kFlagShared)
                              ? static_cast<uint8_t>(LloydScope::Shared)
                              : static_cast<uint8_t>(LloydScope::Global));
    st.rotated = rotated;
    st.codebooks = codebook_count;
    st.raw_rows = raw_rows;
    st.training_iterations = iterations;
    st.raw_bytes = static_cast<uint64_t>(elements) * sizeof(float);
    st.codebook_bytes = codebook_bytes;
    st.code_bytes = code_bytes;
    st.raw_row_bytes =
        static_cast<uint64_t>(raw_rows) * row_width * sizeof(float);
    st.payload_bytes = payload_bytes;
    st.wire_bytes = static_cast<uint64_t>(wire_len);
    st.memory_ratio = static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes);
    st.compression_ratio = static_cast<double>(st.raw_bytes) /
                           static_cast<double>(st.wire_bytes);
    st.status = LloydStatus::Ok;
    if (stats != nullptr) {
        *stats = st;
    }
    return LloydStatus::Ok;
}

// =============================================================================
// Public: comparison with a uniform quantizer at equal bits
// =============================================================================

LloydStatus lloyd_compare_with_uniform(const float * data, size_t n,
                                       const LloydConfig & cfg,
                                       LloydComparison & out) {
    out = LloydComparison{};
    if (data == nullptr) {
        return LloydStatus::InvalidArgument;
    }
    if (n == 0) {
        return LloydStatus::EmptyInput;
    }
    if (n > kLloydMaxElements || !lloyd_config_valid(cfg)) {
        return LloydStatus::InvalidConfig;
    }
    const size_t rw = cfg.row_width;
    if (n % rw != 0) {
        return LloydStatus::ShapeMismatch;
    }
    const size_t rows_sz = n / rw;
    if (rows_sz == 0 || rows_sz > kLloydMaxRows) {
        return LloydStatus::EncodeLimit;
    }
    const uint32_t rows = static_cast<uint32_t>(rows_sz);
    if (!all_finite(data, n)) {
        return LloydStatus::NonFiniteInput;
    }

    std::vector<float> work(data, data + n);
    if (cfg.rotate) {
        for (uint32_t r = 0; r < rows; ++r) {
            fwht_normalized(&work[static_cast<size_t>(r) * rw], rw);
        }
    }

    uint32_t codebook_count = 0;
    if (!lloyd_ok(codebook_count_for(cfg, rows, codebook_count))) {
        return LloydStatus::InvalidConfig;
    }
    std::vector<std::vector<float>> codebooks(codebook_count);
    if (cfg.scope == LloydScope::Global) {
        codebooks[0] = cfg.codebook;
    } else if (cfg.scope == LloydScope::Shared) {
        LloydStatus s = train_best(work.data(), work.size(), cfg.levels, cfg.init,
                                   cfg.max_iters, cfg.tolerance, codebooks[0],
                                   nullptr, nullptr);
        if (!lloyd_ok(s)) {
            return s;
        }
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            LloydStatus s = train_best(&work[static_cast<size_t>(r) * rw], rw,
                                       cfg.levels, cfg.init, cfg.max_iters,
                                       cfg.tolerance, codebooks[r], nullptr,
                                       nullptr);
            if (!lloyd_ok(s)) {
                return s;
            }
        }
    }

    float global_lo = work[0];
    float global_hi = work[0];
    for (float x : work) {
        global_lo = std::min(global_lo, x);
        global_hi = std::max(global_hi, x);
    }

    double se_lloyd = 0.0;
    double se_uniform = 0.0;
    double sref = 0.0;
    std::vector<float> uniform;
    for (uint32_t r = 0; r < rows; ++r) {
        const float * row = &work[static_cast<size_t>(r) * rw];
        const std::vector<float> & cb =
            codebooks[cfg.scope == LloydScope::PerRow ? r : 0];
        float lo = global_lo;
        float hi = global_hi;
        if (cfg.scope == LloydScope::PerRow) {
            lo = row[0];
            hi = row[0];
            for (size_t i = 0; i < rw; ++i) {
                lo = std::min(lo, row[i]);
                hi = std::max(hi, row[i]);
            }
        }
        lloyd_uniform_levels(lo, hi, cfg.levels, uniform);
        for (size_t i = 0; i < rw; ++i) {
            const double x = static_cast<double>(row[i]);
            const double dl = x - static_cast<double>(cb[nearest_level(cb, row[i])]);
            const double du =
                x - static_cast<double>(uniform[nearest_level(uniform, row[i])]);
            se_lloyd += dl * dl;
            se_uniform += du * du;
            sref += x * x;
        }
    }
    const double norm = std::sqrt(sref);
    out.lloyd_mse = se_lloyd / static_cast<double>(n);
    out.uniform_mse = se_uniform / static_cast<double>(n);
    out.lloyd_rel_frobenius =
        norm > 0.0 ? std::sqrt(se_lloyd) / norm
                   : (se_lloyd > 0.0
                          ? std::numeric_limits<double>::infinity()
                          : 0.0);
    out.uniform_rel_frobenius =
        norm > 0.0 ? std::sqrt(se_uniform) / norm
                   : (se_uniform > 0.0
                          ? std::numeric_limits<double>::infinity()
                          : 0.0);
    out.lloyd_better = out.lloyd_mse < out.uniform_mse;
    return LloydStatus::Ok;
}

// =============================================================================
// Public: integrity / receipt
// =============================================================================

uint64_t lloyd_fnv1a64(const uint8_t * data, size_t len) noexcept {
    uint64_t h = kFnvOffset;
    if (data != nullptr) {
        fnv_update(h, data, len);
    }
    return h;
}

std::string lloyd_sha256_hex(const void * data, size_t len) {
    static const char hex[] = "0123456789abcdef";
    const std::array<uint8_t, 32> digest = sha256_digest(data, len);
    std::string out;
    out.reserve(64);
    for (uint8_t byte : digest) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 0x0F]);
    }
    return out;
}

std::string lloyd_receipt_canonical(const LloydReceipt & receipt) {
    char buf[768];
    std::snprintf(
        buf, sizeof(buf),
        "kv_lloyd_receipt v=1 row_width=%u rows=%u levels=%u bits=%u "
        "scope=%s rotated=%d codebooks=%u raw_rows=%u iterations=%u "
        "wire_bytes=%llu payload_bytes=%llu codebook_bytes=%llu code_bytes=%llu "
        "mse=%.17g rel_frobenius=%.17g sha256=%s",
        receipt.row_width, receipt.rows, static_cast<unsigned>(receipt.levels),
        static_cast<unsigned>(receipt.bits),
        lloyd_scope_name(static_cast<LloydScope>(receipt.scope)),
        receipt.rotated ? 1 : 0, receipt.codebooks, receipt.raw_rows,
        receipt.training_iterations,
        static_cast<unsigned long long>(receipt.wire_bytes),
        static_cast<unsigned long long>(receipt.payload_bytes),
        static_cast<unsigned long long>(receipt.codebook_bytes),
        static_cast<unsigned long long>(receipt.code_bytes), receipt.mse,
        receipt.rel_frobenius_error, receipt.sha256.c_str());
    return std::string(buf);
}

LloydReceipt lloyd_receipt(const std::vector<uint8_t> & wire,
                           const LloydStats & stats) {
    LloydReceipt r;
    r.row_width = stats.row_width;
    r.rows = stats.rows;
    r.levels = stats.levels;
    r.bits = stats.bits;
    r.scope = stats.scope;
    r.rotated = stats.rotated;
    r.codebooks = stats.codebooks;
    r.raw_rows = stats.raw_rows;
    r.training_iterations = stats.training_iterations;
    r.wire_bytes = stats.wire_bytes;
    r.payload_bytes = stats.payload_bytes;
    r.codebook_bytes = stats.codebook_bytes;
    r.code_bytes = stats.code_bytes;
    r.mse = stats.mse;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.sha256 = lloyd_sha256_hex(wire.data(), wire.size());
    r.canonical = lloyd_receipt_canonical(r);
    r.receipt_sha256 =
        lloyd_sha256_hex(r.canonical.data(), r.canonical.size());
    return r;
}

} // namespace kvlloyd
} // namespace cyber_llama
