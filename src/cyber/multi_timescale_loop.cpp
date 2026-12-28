// Clean-room deterministic multi-timescale latent-memory + phase-modulated
// loop prototype. Classical CPU numerics only; every fixture is synthetic.
// See include/cyber_llama/multi_timescale_loop.hpp for the claim boundary and
// the architecture sketch.

#include "cyber_llama/multi_timescale_loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace mtl {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (clean-room, FIPS 180-4)
// -----------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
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

uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

std::string sha256_hex_impl(std::string_view data) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint64_t bitlen = static_cast<uint64_t>(data.size()) * 8u;
    const size_t total = ((data.size() + 9u + 63u) / 64u) * 64u;
    std::vector<uint8_t> msg(total, 0);
    for (size_t i = 0; i < data.size(); ++i) {
        msg[i] = static_cast<uint8_t>(data[i]);
    }
    msg[data.size()] = 0x80u;
    for (size_t i = 0; i < 8; ++i) {
        msg[total - 1u - i] = static_cast<uint8_t>((bitlen >> (8u * i)) & 0xffu);
    }

    for (size_t off = 0; off < total; off += 64) {
        uint32_t w[64] = {0};
        for (uint32_t t = 0; t < 16; ++t) {
            const size_t o = off + 4u * t;
            w[t] = (static_cast<uint32_t>(msg[o]) << 24) |
                   (static_cast<uint32_t>(msg[o + 1]) << 16) |
                   (static_cast<uint32_t>(msg[o + 2]) << 8) |
                   static_cast<uint32_t>(msg[o + 3]);
        }
        for (uint32_t t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr32(w[t - 15], 7) ^ rotr32(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr32(w[t - 2], 17) ^ rotr32(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (uint32_t t = 0; t < 64; ++t) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + kSha256K[t] + w[t];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t byte = (h[i] >> (24u - 8u * j)) & 0xffu;
            out[8u * i + 2u * j] = kHex[byte >> 4];
            out[8u * i + 2u * j + 1] = kHex[byte & 0xfu];
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Deterministic PRNG (splitmix64)
// -----------------------------------------------------------------------------

struct SplitMix64 {
    uint64_t state = 0;

    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double unit() noexcept {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * unit();
    }
};

// -----------------------------------------------------------------------------
// Bounded numerical helpers
// -----------------------------------------------------------------------------

bool all_finite(const std::vector<double> & v) noexcept {
    for (double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// Overflow-safe L2 norm: scale by the max magnitude first.
double l2_norm(const std::vector<double> & v) noexcept {
    double maxabs = 0.0;
    for (double x : v) {
        if (!std::isfinite(x)) {
            return std::numeric_limits<double>::infinity();
        }
        const double a = std::fabs(x);
        if (a > maxabs) {
            maxabs = a;
        }
    }
    if (maxabs == 0.0) {
        return 0.0;
    }
    double sum = 0.0;
    for (double x : v) {
        const double q = x / maxabs;
        sum += q * q;
    }
    return maxabs * std::sqrt(sum);
}

double dot(const std::vector<double> & a, const std::vector<double> & b) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

void matvec(const std::vector<double> & A, const std::vector<double> & x,
            std::vector<double> & y, uint32_t rows, uint32_t cols) {
    for (uint32_t i = 0; i < rows; ++i) {
        const double * row = &A[static_cast<size_t>(i) * cols];
        double s = 0.0;
        for (uint32_t j = 0; j < cols; ++j) {
            s += row[j] * x[j];
        }
        y[i] = s;
    }
}

uint64_t fingerprint(const std::vector<double> & v) noexcept {
    uint64_t fp = 1469598103934665603ULL;
    const uint64_t n = static_cast<uint64_t>(v.size());
    for (uint32_t b = 0; b < 8; ++b) {
        fp ^= (n >> (8u * b)) & 0xffu;
        fp *= 1099511628211ULL;
    }
    for (double x : v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &x, sizeof(bits));
        for (uint32_t b = 0; b < 8; ++b) {
            fp ^= (bits >> (8u * b)) & 0xffu;
            fp *= 1099511628211ULL;
        }
    }
    return fp;
}

void append_u64(std::string & out, const char * key, uint64_t value) {
    out += key;
    out += '=';
    out += std::to_string(value);
    out += '\n';
}

void append_double(std::string & out, const char * key, double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    out += key;
    out += '=';
    out += buf;
    out += '\n';
}

void append_bool(std::string & out, const char * key, bool value) {
    out += key;
    out += '=';
    out += value ? '1' : '0';
    out += '\n';
}

bool state_within_bounds(const std::vector<double> & h,
                         const std::vector<double> & mem,
                         double max_h, double max_mem) noexcept {
    if (!all_finite(h) || !all_finite(mem)) {
        return false;
    }
    if (!(l2_norm(h) <= max_h)) {
        return false;
    }
    if (!(l2_norm(mem) <= max_mem * (1.0 + 1e-9))) {
        return false;
    }
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Public vocabulary
// -----------------------------------------------------------------------------

const char * boundary_notice() noexcept {
    return "CLASSICAL CPU PROTOTYPE: phase/Floquet vocabulary is periodic-oscillator "
           "mathematics only; no time-crystal, quantum, plasma or speedup claim. "
           "All fixtures are SYNTHETIC.";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok:              return "ok";
        case Status::InvalidArgument: return "invalid-argument";
        case Status::NonFinite:       return "non-finite";
        case Status::ShapeMismatch:   return "shape-mismatch";
        case Status::BudgetExceeded:  return "budget-exceeded";
        case Status::GuardTripped:    return "guard-tripped";
        case Status::Tampered:        return "tampered";
        case Status::NoData:          return "nodata";
    }
    return "unknown";
}

const char * status_tag(Status status) noexcept {
    switch (status) {
        case Status::Ok:              return "OK";
        case Status::NoData:          return "NODATA:empty-sequence";
        case Status::InvalidArgument: return "RED:invalid-argument";
        case Status::NonFinite:       return "RED:non-finite";
        case Status::ShapeMismatch:   return "RED:shape-mismatch";
        case Status::BudgetExceeded:  return "RED:budget-exceeded";
        case Status::GuardTripped:    return "RED:guard-tripped";
        case Status::Tampered:        return "RED:tampered";
    }
    return "RED:unknown";
}

const char * phase_mode_name(PhaseMode mode) noexcept {
    switch (mode) {
        case PhaseMode::Off:            return "off";
        case PhaseMode::Static:         return "static";
        case PhaseMode::MultiFrequency: return "multi-frequency";
    }
    return "unknown";
}

std::string sha256_hex(std::string_view data) {
    return sha256_hex_impl(data);
}

std::vector<double> pattern_vector(uint32_t dim, uint64_t seed, uint32_t id) {
    SplitMix64 rng{seed ^ (0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(id) + 1u))};
    std::vector<double> out(dim, 0.0);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = (rng.next() & 1ULL) ? 1.0 : -1.0;
    }
    return out;
}

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

Status validate_config(const Config & config, std::string * reason) {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return Status::InvalidArgument;
    };

    if (config.dim < 8 || config.dim > kMaxDim || (config.dim % 2u) != 0u) {
        return fail("dim-must-be-even-in-range");
    }
    if (config.n_loops == 0 || config.n_loops > kMaxLoops) {
        return fail("n-loops-out-of-range");
    }
    if (config.inner_passes == 0 || config.inner_passes > kMaxInnerPasses) {
        return fail("inner-passes-out-of-range");
    }
    if (config.n_adapters == 0 || config.n_adapters > kMaxAdapters) {
        return fail("n-adapters-out-of-range");
    }
    if (config.phase_harmonics > kMaxHarmonics) {
        return fail("phase-harmonics-out-of-range");
    }
    if (config.token_period == 0) {
        return fail("token-period-zero");
    }
    if (!std::isfinite(config.fast_step) || config.fast_step <= 0.0 || config.fast_step > 1.0) {
        return fail("fast-step-out-of-range");
    }
    if (!std::isfinite(config.mem_decay) || config.mem_decay <= 0.0 || config.mem_decay > 1.0) {
        return fail("mem-decay-out-of-range");
    }
    if (!std::isfinite(config.mem_write_gain) || config.mem_write_gain < 0.0 ||
        config.mem_write_gain > 1e6) {
        return fail("mem-write-gain-out-of-range");
    }
    if (!std::isfinite(config.mem_read_gain) || config.mem_read_gain < 0.0 ||
        config.mem_read_gain > 1e6) {
        return fail("mem-read-gain-out-of-range");
    }
    if (!std::isfinite(config.mem_max_norm) || config.mem_max_norm <= 0.0) {
        return fail("mem-max-norm-out-of-range");
    }
    if (!std::isfinite(config.mem_read_max_norm) || config.mem_read_max_norm <= 0.0) {
        return fail("mem-read-max-norm-out-of-range");
    }
    if (!std::isfinite(config.state_max_norm) || config.state_max_norm <= 0.0) {
        return fail("state-max-norm-out-of-range");
    }
    if (!std::isfinite(config.residual_tol) || config.residual_tol < 0.0) {
        return fail("residual-tol-out-of-range");
    }
    if (config.floquet_subharmonic == 0 || config.floquet_subharmonic > kMaxLoops) {
        return fail("floquet-subharmonic-out-of-range");
    }
    const int32_t pm = static_cast<int32_t>(config.phase_mode);
    if (pm < 0 || pm > 2) {
        return fail("phase-mode-invalid");
    }
    if (config.phase_mode != PhaseMode::Off && config.phase_harmonics == 0) {
        return fail("phase-mode-needs-harmonics");
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return Status::Ok;
}

// -----------------------------------------------------------------------------
// Engine construction
// -----------------------------------------------------------------------------

Engine::Engine(const Config & config) : config_(config) {
    std::string reason;
    const Status st = validate_config(config_, &reason);
    if (st != Status::Ok) {
        config_ok_ = false;
        config_reason_ = reason;
        return;
    }
    init_weights();
}

void Engine::init_weights() {
    d_ = config_.dim;
    half_ = d_ / 2u;
    harm_ = config_.phase_harmonics;
    n_adap_ = config_.n_adapters;

    SplitMix64 rng{config_.seed};
    const double dscale = 1.0 / std::sqrt(static_cast<double>(d_));
    const double hscale = 1.0 / std::sqrt(static_cast<double>(half_));
    const double two_pi = 6.283185307179586476925286766559;

    W_rec_.assign(static_cast<size_t>(d_) * d_, 0.0);
    W_in_.assign(static_cast<size_t>(d_) * d_, 0.0);
    bias_.assign(d_, 0.0);
    for (uint32_t i = 0; i < d_; ++i) {
        for (uint32_t j = 0; j < d_; ++j) {
            W_rec_[static_cast<size_t>(i) * d_ + j] = 0.8 * rng.uniform(-dscale, dscale);
            W_in_[static_cast<size_t>(i) * d_ + j] = rng.uniform(-dscale, dscale);
        }
        bias_[i] = rng.uniform(-0.1, 0.1);
    }

    P_k_.assign(static_cast<size_t>(half_) * half_, 0.0);
    P_q_.assign(static_cast<size_t>(half_) * half_, 0.0);
    for (uint32_t i = 0; i < half_; ++i) {
        for (uint32_t j = 0; j < half_; ++j) {
            P_k_[static_cast<size_t>(i) * half_ + j] = rng.uniform(-hscale, hscale);
        }
    }
    // Keys and queries share one projection: k_i . q_j =
    // key_i^T P_k^T P_k key_j ~ key_i . key_j for random +/-1 patterns, so the
    // memory read recovers the stored value up to cross-talk O(1/sqrt(half)).
    P_q_ = P_k_;

    adapter_.assign(static_cast<size_t>(n_adap_) * d_, 1.0);
    for (uint32_t a = 0; a < n_adap_; ++a) {
        for (uint32_t i = 0; i < d_; ++i) {
            adapter_[static_cast<size_t>(a) * d_ + i] =
                1.0 + 0.25 * std::sin(two_pi * static_cast<double>((a + 1u) * (i + 1u)) /
                                     static_cast<double>(d_));
        }
    }

    phase_phi_.assign(harm_, 0.0);
    for (uint32_t m = 0; m < harm_; ++m) {
        phase_phi_[m] = two_pi * rng.unit();
    }
    const size_t feat = 2u * harm_;
    w_write_.assign(feat, 0.0);
    w_read_.assign(feat, 0.0);
    w_scale_.assign(feat, 0.0);
    w_adapter_.assign(static_cast<size_t>(n_adap_) * feat, 0.0);
    for (size_t j = 0; j < feat; ++j) {
        w_write_[j] = rng.uniform(-0.35, 0.35);
        w_read_[j] = rng.uniform(-0.35, 0.35);
        w_scale_[j] = rng.uniform(-0.25, 0.25);
        for (uint32_t a = 0; a < n_adap_; ++a) {
            w_adapter_[static_cast<size_t>(a) * feat + j] = rng.uniform(-0.5, 0.5);
        }
    }
    b_write_ = 0.25;
    b_read_ = 0.45;

    reset();
}

void Engine::reset() {
    if (d_ == 0) {
        return;
    }
    h_.assign(d_, 0.0);
    memory_.assign(static_cast<size_t>(half_) * half_, 0.0);
    last_read_.assign(half_, 0.0);
    scratch_.assign(d_, 0.0);
    token_tick_ = 0;
    work_units_ = 0;
    run_work_ = 0;
}

// -----------------------------------------------------------------------------
// Phase schedule and gates
// -----------------------------------------------------------------------------

void Engine::phase_features(uint32_t loop, uint32_t token, std::vector<double> & out) const {
    out.assign(2u * harm_, 0.0);
    if (config_.phase_mode == PhaseMode::Off || harm_ == 0) {
        return;
    }
    static const double kFreq[kMaxHarmonics] = {1.0, 2.0, 3.0, 5.0, 8.0};
    uint32_t l = loop;
    uint32_t t = token;
    if (config_.phase_mode == PhaseMode::Static) {
        l = 0;
        t = 0;
    }
    const double two_pi = 6.283185307179586476925286766559;
    for (uint32_t m = 0; m < harm_; ++m) {
        const double arg = two_pi * (kFreq[m] * static_cast<double>(l) /
                                        static_cast<double>(config_.n_loops) +
                                    static_cast<double>(t + 1u) /
                                        static_cast<double>(config_.token_period)) +
                           phase_phi_[m];
        out[2u * m] = std::cos(arg);
        out[2u * m + 1u] = std::sin(arg);
    }
}

double Engine::sigmoid(double x) noexcept {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

bool Engine::charge(uint64_t cost) {
    if (config_.budget_work_units != 0 &&
        run_work_ + cost > config_.budget_work_units) {
        return false;
    }
    run_work_ += cost;
    work_units_ += cost;
    return true;
}

// -----------------------------------------------------------------------------
// Fast recurrence
// -----------------------------------------------------------------------------

void Engine::core_pass(const std::vector<double> & x, uint32_t adapter,
                       double step, double scale) {
    const double a = std::min(1.0, std::max(1e-3, step * scale));
    const double * ad = &adapter_[static_cast<size_t>(adapter) * d_];
    for (uint32_t i = 0; i < d_; ++i) {
        double acc = bias_[i];
        const double * wr = &W_rec_[static_cast<size_t>(i) * d_];
        for (uint32_t j = 0; j < d_; ++j) {
            acc += wr[j] * (h_[j] * ad[j]);
        }
        const double * wi = &W_in_[static_cast<size_t>(i) * d_];
        for (uint32_t j = 0; j < d_; ++j) {
            acc += wi[j] * x[j];
        }
        scratch_[i] = std::isfinite(acc)
                          ? std::tanh(acc)
                          : std::numeric_limits<double>::quiet_NaN();
    }
    for (uint32_t i = 0; i < d_; ++i) {
        h_[i] = (1.0 - a) * h_[i] + a * scratch_[i];
    }
}

// -----------------------------------------------------------------------------
// Slow associative memory
// -----------------------------------------------------------------------------

bool Engine::memory_read(const std::vector<double> & query, double gate) {
    std::vector<double> q(half_, 0.0);
    if (config_.use_query_channel) {
        matvec(P_q_, query, q, half_, half_);
    } else {
        q = query;
    }
    std::vector<double> r(half_, 0.0);
    for (uint32_t i = 0; i < half_; ++i) {
        const double * row = &memory_[static_cast<size_t>(i) * half_];
        double s = 0.0;
        for (uint32_t j = 0; j < half_; ++j) {
            s += row[j] * q[j];
        }
        r[i] = s;
    }
    bool clipped = false;
    const double rn = l2_norm(r);
    if (std::isfinite(rn) && rn > config_.mem_read_max_norm) {
        const double s = config_.mem_read_max_norm / rn;
        for (double & v : r) {
            v *= s;
        }
        clipped = true;
    }
    // Gated convex read into the value half: bounded by construction, unlike
    // an additive injection which would grow with every loop and token.
    const double g = std::min(1.0, std::max(0.0, config_.mem_read_gain * gate));
    for (uint32_t i = 0; i < half_; ++i) {
        h_[half_ + i] = (1.0 - g) * h_[half_ + i] + g * r[i];
    }
    last_read_ = r;
    return clipped;
}

bool Engine::memory_write(const std::vector<double> & key,
                          const std::vector<double> & value, double gate) {
    if (gate <= 1e-6) {
        return false;
    }
    std::vector<double> k = key;
    if (config_.use_query_channel) {
        std::vector<double> projected(half_, 0.0);
        matvec(P_k_, key, projected, half_, half_);
        k = projected;
    }
    if (config_.normalize_keys) {
        const double kn = l2_norm(k);
        if (!(kn > 1e-12)) {
            return false;
        }
        for (double & v : k) {
            v /= kn;
        }
    }
    const double eta = config_.mem_write_gain * gate;
    for (uint32_t i = 0; i < half_; ++i) {
        double * row = &memory_[static_cast<size_t>(i) * half_];
        for (uint32_t j = 0; j < half_; ++j) {
            row[j] = config_.mem_decay * row[j] + eta * value[i] * k[j];
        }
    }
    const double norm = l2_norm(memory_);
    if (!std::isfinite(norm)) {
        return false; // guard sees the non-finite memory and rolls the token back
    }
    if (norm > config_.mem_max_norm) {
        const double s = config_.mem_max_norm / norm;
        for (double & v : memory_) {
            v *= s;
        }
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Run
// -----------------------------------------------------------------------------

RunResult Engine::run(const std::vector<std::vector<double>> & tokens) {
    RunResult result;
    Receipt & rec = result.receipt;
    rec.memory_enabled = config_.enable_memory;
    rec.phase_enabled = config_.phase_mode != PhaseMode::Off;
    rec.floquet_enabled = config_.enable_floquet;

    run_work_ = 0;
    uint64_t token_fp = 1469598103934665603ULL;
    for (const auto & tok : tokens) {
        const uint64_t n = static_cast<uint64_t>(tok.size());
        for (uint32_t b = 0; b < 8; ++b) {
            token_fp ^= (n >> (8u * b)) & 0xffu;
            token_fp *= 1099511628211ULL;
        }
        for (double x : tok) {
            uint64_t bits = 0;
            std::memcpy(&bits, &x, sizeof(bits));
            for (uint32_t b = 0; b < 8; ++b) {
                token_fp ^= (bits >> (8u * b)) & 0xffu;
                token_fp *= 1099511628211ULL;
            }
        }
    }

    auto finish = [&](Status status, const std::string & why) -> RunResult {
        result.status = status;
        result.reason = why;
        rec.status = status;
        rec.reason = why;
        rec.work_units = run_work_;
        rec.memory_norm = l2_norm(memory_);
        rec.state_norm = l2_norm(h_);
        result.output = h_;
        result.read = last_read_;
        seal_receipt(rec, token_fp);
        return result;
    };

    if (!config_ok_) {
        return finish(Status::InvalidArgument, config_reason_);
    }

    if (tokens.empty()) {
        return finish(Status::NoData, "empty-sequence");
    }

    for (const auto & tok : tokens) {
        if (tok.size() != d_) {
            return finish(Status::ShapeMismatch, "token-width");
        }
        if (!all_finite(tok)) {
            return finish(Status::NonFinite, "token-non-finite");
        }
    }

    const uint64_t core_cost = 2ULL * d_ * d_ + d_;
    const uint64_t mem_cost = 1ULL * half_ * half_ + half_;
    const size_t n_tokens = tokens.size();
    bool halted_budget = false;
    bool guarded = false;
    uint32_t residual_streak = 0;
    std::vector<double> phase;
    std::vector<double> h_snap;
    std::vector<double> m_snap;
    std::vector<double> r_snap;
    std::vector<double> h_loop;

    size_t completed = 0;
    for (size_t ti = 0; ti < n_tokens; ++ti) {
        const std::vector<double> & x = tokens[ti];
        h_snap = h_;
        m_snap = memory_;
        r_snap = last_read_;
        bool token_guard = false;

        for (uint32_t l = 0; l < config_.n_loops; ++l) {
            phase_features(l, token_tick_, phase);

            double gate_write = sigmoid(b_write_);
            double gate_read = sigmoid(b_read_);
            double fast_scale = 1.0;
            uint32_t adapter = 0;
            if (!phase.empty()) {
                gate_write = sigmoid(b_write_ + dot(w_write_, phase));
                gate_read = sigmoid(b_read_ + dot(w_read_, phase));
                fast_scale = 1.0 + 0.5 * std::tanh(dot(w_scale_, phase));
                if (n_adap_ > 1) {
                    double best = 0.0;
                    for (size_t j = 0; j < phase.size(); ++j) {
                        best += w_adapter_[j] * phase[j];
                    }
                    for (uint32_t a = 1; a < n_adap_; ++a) {
                        double s = 0.0;
                        for (size_t j = 0; j < phase.size(); ++j) {
                            s += w_adapter_[static_cast<size_t>(a) * phase.size() + j] *
                                 phase[j];
                        }
                        if (s > best) {
                            best = s;
                            adapter = a;
                        }
                    }
                }
            }

            h_loop = h_;
            for (uint32_t p = 0; p < config_.inner_passes; ++p) {
                if (!charge(core_cost)) {
                    halted_budget = true;
                    break;
                }
                core_pass(x, adapter, config_.fast_step, fast_scale);
                ++rec.inner_passes_run;
                if (!state_within_bounds(h_, memory_, config_.state_max_norm,
                                         config_.mem_max_norm)) {
                    token_guard = true;
                    break;
                }
            }
            if (token_guard || halted_budget) {
                break;
            }

            if (config_.enable_memory) {
                std::vector<double> key(x.begin(), x.begin() + half_);
                std::vector<double> value(x.begin() + half_, x.end());

                if (!charge(mem_cost)) {
                    halted_budget = true;
                    break;
                }
                const bool read_clipped = memory_read(key, gate_read);
                ++rec.memory_reads;
                if (read_clipped) {
                    ++rec.read_clips;
                }
                if (!state_within_bounds(h_, memory_, config_.state_max_norm,
                                         config_.mem_max_norm)) {
                    token_guard = true;
                    break;
                }

                const bool macro_tick =
                    !config_.enable_floquet ||
                    (l % config_.floquet_subharmonic == 0u);
                if (macro_tick && l2_norm(value) > 1e-12) {
                    if (!charge(mem_cost)) {
                        halted_budget = true;
                        break;
                    }
                    const bool clipped = memory_write(key, value, gate_write);
                    ++rec.memory_writes;
                    if (clipped) {
                        ++rec.memory_clips;
                    }
                    if (!state_within_bounds(h_, memory_, config_.state_max_norm,
                                             config_.mem_max_norm)) {
                        token_guard = true;
                        break;
                    }
                }
            }

            ++rec.loops_run;

            if (config_.residual_tol > 0.0) {
                std::vector<double> delta(d_, 0.0);
                for (uint32_t i = 0; i < d_; ++i) {
                    delta[i] = h_[i] - h_loop[i];
                }
                const double r = l2_norm(delta);
                rec.final_residual = r;
                if (std::isfinite(r) && r < config_.residual_tol) {
                    ++residual_streak;
                    ++rec.residual_halts;
                    if (residual_streak >= config_.max_residual_halts) {
                        break;
                    }
                } else {
                    residual_streak = 0;
                }
            }
        }

        if (token_guard) {
            h_ = h_snap;
            memory_ = m_snap;
            last_read_ = r_snap;
            guarded = true;
            ++rec.guard_trips;
            rec.rolled_back = true;
            break;
        }
        if (halted_budget) {
            break;
        }
        ++token_tick_;
        completed = ti + 1;
    }

    rec.tokens = static_cast<uint32_t>(completed);
    rec.memory_norm = l2_norm(memory_);
    rec.state_norm = l2_norm(h_);

    if (guarded) {
        return finish(Status::GuardTripped, "token-guard-rollback");
    }
    if (halted_budget) {
        ++rec.budget_halts;
        return finish(Status::BudgetExceeded, "work-budget");
    }
    if (config_.fill_budget && config_.budget_work_units != 0 && !tokens.empty()) {
        rec.inner_passes_run += spend_remaining_budget(tokens.back());
        rec.state_norm = l2_norm(h_);
        rec.memory_norm = l2_norm(memory_);
    }
    return finish(Status::Ok, "ok");
}

uint32_t Engine::spend_remaining_budget(const std::vector<double> & last_token) {
    const uint64_t core_cost = 2ULL * d_ * d_ + d_;
    uint32_t passes = 0;
    while (charge(core_cost)) {
        const std::vector<double> snap = h_;
        core_pass(last_token, 0, config_.fast_step, 1.0);
        ++passes;
        if (!state_within_bounds(h_, memory_, config_.state_max_norm,
                                 config_.mem_max_norm)) {
            h_ = snap;
            break;
        }
    }
    return passes;
}

// -----------------------------------------------------------------------------
// Receipt
// -----------------------------------------------------------------------------

void Engine::seal_receipt(Receipt & receipt, uint64_t token_fingerprint) const {
    std::string c;
    c.reserve(1536);
    c += "mtl-receipt/v1\n";
    append_u64(c, "prototype_version", kPrototypeVersion);
    append_u64(c, "dim", config_.dim);
    append_u64(c, "n_loops", config_.n_loops);
    append_u64(c, "inner_passes", config_.inner_passes);
    append_u64(c, "n_adapters", config_.n_adapters);
    append_u64(c, "phase_harmonics", config_.phase_harmonics);
    append_u64(c, "token_period", config_.token_period);
    append_double(c, "fast_step", config_.fast_step);
    append_double(c, "mem_decay", config_.mem_decay);
    append_double(c, "mem_write_gain", config_.mem_write_gain);
    append_double(c, "mem_read_gain", config_.mem_read_gain);
    append_double(c, "mem_max_norm", config_.mem_max_norm);
    append_double(c, "mem_read_max_norm", config_.mem_read_max_norm);
    append_double(c, "state_max_norm", config_.state_max_norm);
    append_double(c, "residual_tol", config_.residual_tol);
    append_u64(c, "max_residual_halts", config_.max_residual_halts);
    append_u64(c, "budget_work_units", config_.budget_work_units);
    append_bool(c, "fill_budget", config_.fill_budget);
    append_bool(c, "enable_memory", config_.enable_memory);
    append_u64(c, "phase_mode", static_cast<uint64_t>(config_.phase_mode));
    append_bool(c, "enable_floquet", config_.enable_floquet);
    append_u64(c, "floquet_subharmonic", config_.floquet_subharmonic);
    append_bool(c, "use_query_channel", config_.use_query_channel);
    append_bool(c, "normalize_keys", config_.normalize_keys);
    append_u64(c, "seed", config_.seed);

    c += "status=";
    c += status_name(receipt.status);
    c += "\nreason=";
    c += receipt.reason;
    c += '\n';
    append_bool(c, "rolled_back", receipt.rolled_back);
    append_bool(c, "memory_enabled", receipt.memory_enabled);
    append_bool(c, "phase_enabled", receipt.phase_enabled);
    append_bool(c, "floquet_enabled", receipt.floquet_enabled);
    append_u64(c, "tokens", receipt.tokens);
    append_u64(c, "loops_run", receipt.loops_run);
    append_u64(c, "inner_passes_run", receipt.inner_passes_run);
    append_u64(c, "memory_writes", receipt.memory_writes);
    append_u64(c, "memory_reads", receipt.memory_reads);
    append_u64(c, "memory_clips", receipt.memory_clips);
    append_u64(c, "read_clips", receipt.read_clips);
    append_u64(c, "guard_trips", receipt.guard_trips);
    append_u64(c, "budget_halts", receipt.budget_halts);
    append_u64(c, "residual_halts", receipt.residual_halts);
    append_u64(c, "work_units", receipt.work_units);
    append_double(c, "final_residual", receipt.final_residual);
    append_double(c, "memory_norm", receipt.memory_norm);
    append_double(c, "state_norm", receipt.state_norm);
    append_u64(c, "state_fp", fingerprint(h_));
    append_u64(c, "memory_fp", fingerprint(memory_));
    append_u64(c, "read_fp", fingerprint(last_read_));
    append_u64(c, "token_fp", token_fingerprint);

    receipt.canonical_bytes = c;
    receipt.sha256 = sha256_hex(c);
}

bool verify_receipt(const Receipt & receipt) noexcept {
    if (receipt.sha256.size() != 64 || receipt.canonical_bytes.empty()) {
        return false;
    }
    return sha256_hex(receipt.canonical_bytes) == receipt.sha256;
}

RunResult run_sequence(const Config & config,
                       const std::vector<std::vector<double>> & tokens) {
    Engine engine(config);
    return engine.run(tokens);
}

} // namespace mtl
} // namespace cyber_llama
