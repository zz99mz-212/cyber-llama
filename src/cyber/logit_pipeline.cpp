// Composable logit-intervention pipeline (R141 prototype).
// Classical CPU numerical prototype only: no quantum algorithm or claim.

#include "cyber_llama/logit_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace logit_pipeline {

namespace {

constexpr double kInfD = std::numeric_limits<double>::infinity();
constexpr float  kNegInfF = -std::numeric_limits<float>::infinity();
constexpr double kDeltaClamp = 64.0;
constexpr int32_t kMaxKindValue = 5;

bool is_neg_inf_f(float v) {
    return std::isinf(v) && v < 0.0f;
}
bool is_valid_logit_f(float v) {
    return !std::isnan(v) && !(std::isinf(v) && v > 0.0f);
}
double norm_zero(double v) {
    return v == 0.0 ? 0.0 : v;
}

struct SoftmaxSummary {
    double  max_logit = -kInfD;
    double  sum_exp   = 0.0;
    int32_t count     = 0;
};

SoftmaxSummary softmax_summary(const float * z, int32_t n) {
    SoftmaxSummary s;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            ++s.count;
            if (static_cast<double>(z[i]) > s.max_logit) {
                s.max_logit = static_cast<double>(z[i]);
            }
        }
    }
    if (s.count == 0) {
        return s;
    }
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            s.sum_exp += std::exp(static_cast<double>(z[i]) - s.max_logit);
        }
    }
    return s;
}

double prob_of(const SoftmaxSummary & s, float z) {
    if (!std::isfinite(z) || s.sum_exp <= 0.0) {
        return 0.0;
    }
    return std::exp(static_cast<double>(z) - s.max_logit) / s.sum_exp;
}

double entropy_of(const SoftmaxSummary & s, const float * z, int32_t n) {
    if (s.count == 0 || s.sum_exp <= 0.0) {
        return 0.0;
    }
    double acc = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            const double p = std::exp(static_cast<double>(z[i]) - s.max_logit) / s.sum_exp;
            acc += p * (static_cast<double>(z[i]) - s.max_logit);
        }
    }
    const double h = std::log(s.sum_exp) - acc;
    return h > 0.0 ? h : 0.0;
}

// KL(p || q) computed in log space from two logit vectors. Tokens with
// q == -INFINITY while p > 0 contribute an infinite divergence and fail with
// -5 (the pipeline never unmasks, so this cannot happen internally).
int32_t kl_logits(const float * z_p, const float * z_q, int32_t n, double * out) {
    SoftmaxSummary sp = softmax_summary(z_p, n);
    if (sp.count == 0 || sp.sum_exp <= 0.0) {
        return -4;
    }
    SoftmaxSummary sq = softmax_summary(z_q, n);
    if (sq.count == 0 || sq.sum_exp <= 0.0) {
        return -5;
    }
    const double log_sp = std::log(sp.sum_exp);
    const double log_sq = std::log(sq.sum_exp);
    double kl = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(z_p[i])) {
            continue;
        }
        const double log_p = (static_cast<double>(z_p[i]) - sp.max_logit) - log_sp;
        const double p = std::exp(log_p);
        if (p <= 0.0) {
            continue;
        }
        if (!std::isfinite(z_q[i])) {
            return -5;
        }
        const double log_q = (static_cast<double>(z_q[i]) - sq.max_logit) - log_sq;
        kl += p * (log_p - log_q);
    }
    *out = kl > 0.0 ? kl : 0.0;
    return 0;
}

int32_t argmax_finite(const float * z, int32_t n) {
    int32_t best = -1;
    double  best_v = -kInfD;
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(z[i])) {
            continue;
        }
        const double v = static_cast<double>(z[i]);
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    return best;
}

int32_t count_finite(const float * z, int32_t n) {
    int32_t c = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            ++c;
        }
    }
    return c;
}

// ---------------------------------------------------------------------------
// Canonical encoding + SHA-256 receipt
// ---------------------------------------------------------------------------

void append_bytes(std::string & s, const void * p, size_t n) {
    if (n > 0 && p != nullptr) {
        s.append(static_cast<const char *>(p), n);
    }
}
void append_u32(std::string & s, uint32_t v) {
    for (int shift = 0; shift < 32; shift += 8) {
        s.push_back(static_cast<char>((v >> shift) & 0xffu));
    }
}
void append_i32(std::string & s, int32_t v) {
    append_u32(s, static_cast<uint32_t>(v));
}
void append_u64(std::string & s, uint64_t v) {
    for (int shift = 0; shift < 64; shift += 8) {
        s.push_back(static_cast<char>((v >> shift) & 0xffu));
    }
}
void append_f64(std::string & s, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(s, bits);
}
void append_floats(std::string & s, const float * z, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &z[i], sizeof(bits));
        append_u32(s, bits);
    }
}

uint64_t fnv1a64(uint64_t h, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

struct Sha256 {
    uint32_t h[8];
    uint64_t total_len;
    uint8_t  buf[64];
    size_t   buf_len;

    void init() {
        static const uint32_t iv[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        std::memcpy(h, iv, sizeof(h));
        total_len = 0;
        buf_len = 0;
    }

    static uint32_t rotr(uint32_t x, uint32_t r) {
        return (x >> r) | (x << (32u - r));
    }

    void block(const uint8_t * p) {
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
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, sizeof(buf) - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == sizeof(buf)) {
                block(buf);
                buf_len = 0;
            }
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total_len * 8ull;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, sizeof(len_be));
        for (int i = 0; i < 8; ++i) {
            out[i * 4]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
    }
};

std::string hex32(const uint8_t * p, size_t n) {
    static const char * digits = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(digits[p[i] >> 4]);
        s.push_back(digits[p[i] & 0x0fu]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// Stage application
// ---------------------------------------------------------------------------

struct Workspace {
    std::vector<float>  scratch;
    std::vector<double> delta;
};

// Binary-searches gamma in [0, 1] so that KL(softmax(z + gamma*delta) || p_ref)
// stays within budget, then commits the chosen candidate. Feasibility is
// guaranteed by construction (lo only advances on a feasible midpoint), though
// KL is not assumed monotone in gamma.
int32_t damped_apply(std::vector<float> & z,
                     int32_t n,
                     const std::vector<double> & delta,
                     double kl_budget,
                     int32_t iters,
                     Workspace & ws,
                     double * out_kl) {
    const float * z_before = z.data();
    auto eval = [&](double gamma, double * out) -> int32_t {
        for (int32_t i = 0; i < n; ++i) {
            if (delta[static_cast<size_t>(i)] == 0.0) {
                ws.scratch[static_cast<size_t>(i)] = z[static_cast<size_t>(i)];
            } else {
                ws.scratch[static_cast<size_t>(i)] = static_cast<float>(
                        static_cast<double>(z[static_cast<size_t>(i)]) +
                        gamma * delta[static_cast<size_t>(i)]);
            }
        }
        return kl_logits(ws.scratch.data(), z_before, n, out);
    };

    double kl_one = 0.0;
    int32_t rc = eval(1.0, &kl_one);
    if (rc != 0) {
        return rc;
    }
    double gamma = 0.0;
    if (kl_one <= kl_budget) {
        gamma = 1.0;
    } else {
        double lo = 0.0;
        double hi = 1.0;
        for (int32_t it = 0; it < iters; ++it) {
            const double mid = 0.5 * (lo + hi);
            double kl_mid = 0.0;
            rc = eval(mid, &kl_mid);
            if (rc != 0) {
                return rc;
            }
            if (kl_mid <= kl_budget) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        gamma = lo;
    }
    if (gamma > 0.0) {
        double kl_final = 0.0;
        rc = eval(gamma, &kl_final);
        if (rc != 0) {
            return rc;
        }
        z.swap(ws.scratch);
        if (out_kl != nullptr) {
            *out_kl = kl_final;
        }
    } else if (out_kl != nullptr) {
        *out_kl = 0.0;
    }
    return 0;
}

int32_t apply_plausibility(std::vector<float> & z, int32_t n,
                           const StageConfig & cfg, Telemetry & t,
                           bool & applied) {
    const double alpha = cfg.strength;
    if (alpha <= 0.0) {
        applied = false;
        return 0;
    }
    const SoftmaxSummary sm = softmax_summary(z.data(), n);
    if (sm.count == 0) {
        return -4;
    }
    const double threshold = alpha / sm.sum_exp; // alpha * max_prob
    int32_t masked = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(z[static_cast<size_t>(i)])) {
            continue;
        }
        if (prob_of(sm, z[static_cast<size_t>(i)]) < threshold) {
            z[static_cast<size_t>(i)] = kNegInfF;
            ++masked;
        }
    }
    t.n_masked += masked;
    applied = masked > 0;
    if (count_finite(z.data(), n) == 0) {
        return -4;
    }
    return 0;
}

int32_t apply_contrastive(std::vector<float> & z, int32_t n,
                          const StageConfig & cfg, const StageContext & ctx,
                          Telemetry & t, Workspace & ws, bool & applied) {
    const double beta = cfg.strength;
    if (beta == 0.0 || cfg.kl_budget_nats == 0.0) {
        applied = false;
        return 0;
    }
    if (ctx.contrast_logits == nullptr) {
        return -5;
    }
    const float * other = ctx.contrast_logits;

    const SoftmaxSummary sm = softmax_summary(z.data(), n);
    if (sm.count == 0) {
        return -4;
    }
    const double threshold = cfg.plausibility_alpha / sm.sum_exp;
    std::fill(ws.delta.begin(), ws.delta.end(), 0.0);
    int32_t eligible = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(z[static_cast<size_t>(i)]) || !std::isfinite(other[i])) {
            continue;
        }
        if (cfg.plausibility_alpha > 0.0 &&
            prob_of(sm, z[static_cast<size_t>(i)]) < threshold) {
            continue;
        }
        double d = beta * (static_cast<double>(z[static_cast<size_t>(i)]) -
                           static_cast<double>(other[i]));
        d = std::max(-kDeltaClamp, std::min(kDeltaClamp, d));
        ws.delta[static_cast<size_t>(i)] = d;
        if (d != 0.0) {
            ++eligible;
        }
    }
    if (eligible == 0) {
        applied = false;
        return 0;
    }
    double kl = 0.0;
    const int32_t rc = damped_apply(z, n, ws.delta, cfg.kl_budget_nats,
                                   cfg.bisection_iters, ws, &kl);
    if (rc != 0) {
        return rc;
    }
    t.kl_divergence = kl;
    applied = kl > 0.0;
    return 0;
}

int32_t apply_basin_escape(std::vector<float> & z, int32_t n,
                           const StageConfig & cfg, const StageContext & ctx,
                           Telemetry & t, Workspace & ws, bool & applied) {
    if (cfg.kl_budget_nats == 0.0) {
        applied = false;
        return 0;
    }
    const SoftmaxSummary sm = softmax_summary(z.data(), n);
    if (sm.count == 0) {
        return -4;
    }
    const double entropy = entropy_of(sm, z.data(), n);

    // Unique prompt tokens (duplicates must not inflate the echo mass).
    std::vector<int32_t> prompt;
    prompt.reserve(static_cast<size_t>(ctx.n_prompt));
    for (int32_t i = 0; i < ctx.n_prompt; ++i) {
        prompt.push_back(ctx.prompt_tokens[i]);
    }
    std::sort(prompt.begin(), prompt.end());
    prompt.erase(std::unique(prompt.begin(), prompt.end()), prompt.end());
    double echo_mass = 0.0;
    for (int32_t id : prompt) {
        if (id >= 0 && id < n) {
            echo_mass += prob_of(sm, z[static_cast<size_t>(id)]);
        }
    }
    echo_mass = std::min(1.0, std::max(0.0, echo_mass));

    const bool trap = entropy < 1.2 || echo_mass > 0.72;
    t.basin_trap_detected = trap ? 1 : 0;
    if (!trap) {
        applied = false;
        return 0;
    }

    const double echo_penalty = std::min(4.0, std::max(0.0, cfg.strength));
    const double bridge_gain = std::min(2.5, std::max(0.0, cfg.bridge_gain));
    std::fill(ws.delta.begin(), ws.delta.end(), 0.0);
    for (int32_t id : prompt) {
        if (id >= 0 && id < n && std::isfinite(z[static_cast<size_t>(id)])) {
            ws.delta[static_cast<size_t>(id)] -= echo_penalty;
        }
    }
    int32_t non_zero = 0;
    for (int32_t i = 0; i < ctx.n_bridge; ++i) {
        const int32_t id = ctx.bridge_tokens[i];
        if (id < 0 || id >= n || !std::isfinite(z[static_cast<size_t>(id)])) {
            continue;
        }
        const double w = std::min(1.0, std::max(0.0,
                static_cast<double>(ctx.bridge_weights[i])));
        const double d = std::min(2.5, bridge_gain * w);
        ws.delta[static_cast<size_t>(id)] += d;
    }
    for (int32_t i = 0; i < n; ++i) {
        if (ws.delta[static_cast<size_t>(i)] != 0.0) {
            ws.delta[static_cast<size_t>(i)] = std::max(-kDeltaClamp,
                    std::min(kDeltaClamp, ws.delta[static_cast<size_t>(i)]));
            ++non_zero;
        }
    }
    if (non_zero == 0) {
        applied = false;
        return 0;
    }
    double kl = 0.0;
    const int32_t rc = damped_apply(z, n, ws.delta, cfg.kl_budget_nats,
                                   cfg.bisection_iters, ws, &kl);
    if (rc != 0) {
        return rc;
    }
    t.kl_divergence = kl;
    applied = kl > 0.0;
    return 0;
}

int32_t apply_guidance(std::vector<float> & z, int32_t n,
                       const StageConfig & cfg, const StageContext & ctx,
                       Telemetry & t, Workspace & ws, bool & applied) {
    const double weight = cfg.strength;
    if (weight == 0.0 || cfg.kl_budget_nats == 0.0) {
        applied = false;
        return 0;
    }
    if (ctx.guidance_logits == nullptr) {
        return -5;
    }
    const float * other = ctx.guidance_logits;
    const SoftmaxSummary sm = softmax_summary(z.data(), n);
    if (sm.count == 0) {
        return -4;
    }
    const double threshold = cfg.plausibility_alpha / sm.sum_exp;
    std::fill(ws.delta.begin(), ws.delta.end(), 0.0);
    int32_t eligible = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(z[static_cast<size_t>(i)]) || !std::isfinite(other[i])) {
            continue;
        }
        if (cfg.plausibility_alpha > 0.0 &&
            prob_of(sm, z[static_cast<size_t>(i)]) < threshold) {
            continue;
        }
        double d = weight * (static_cast<double>(z[static_cast<size_t>(i)]) -
                             static_cast<double>(other[i]));
        d = std::max(-kDeltaClamp, std::min(kDeltaClamp, d));
        ws.delta[static_cast<size_t>(i)] = d;
        if (d != 0.0) {
            ++eligible;
        }
    }
    if (eligible == 0) {
        applied = false;
        return 0;
    }
    double kl = 0.0;
    const int32_t rc = damped_apply(z, n, ws.delta, cfg.kl_budget_nats,
                                   cfg.bisection_iters, ws, &kl);
    if (rc != 0) {
        return rc;
    }
    t.kl_divergence = kl;
    applied = kl > 0.0;
    return 0;
}

int32_t apply_token_ban(std::vector<float> & z, int32_t n,
                        const StageContext & ctx, Telemetry & t,
                        bool & applied) {
    if (ctx.n_banned <= 0) {
        applied = false;
        return 0;
    }
    int32_t banned = 0;
    for (int32_t i = 0; i < ctx.n_banned; ++i) {
        const int32_t id = ctx.banned_tokens[i];
        if (id < 0 || id >= n) {
            return -1;
        }
        if (std::isfinite(z[static_cast<size_t>(id)])) {
            z[static_cast<size_t>(id)] = kNegInfF;
            ++banned;
        }
    }
    t.n_banned += banned;
    applied = banned > 0;
    if (count_finite(z.data(), n) == 0) {
        return -4;
    }
    return 0;
}

// Entropy of z / temperature without materializing the scaled vector.
double entropy_at_temperature(const float * z, int32_t n, double temperature) {
    double mx = -kInfD;
    int32_t cnt = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            ++cnt;
            const double v = static_cast<double>(z[i]) / temperature;
            if (v > mx) {
                mx = v;
            }
        }
    }
    if (cnt == 0) {
        return 0.0;
    }
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            s += std::exp(static_cast<double>(z[i]) / temperature - mx);
        }
    }
    double acc = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            const double p = std::exp(static_cast<double>(z[i]) / temperature - mx) / s;
            acc += p * (static_cast<double>(z[i]) / temperature - mx);
        }
    }
    const double h = std::log(s) - acc;
    return h > 0.0 ? h : 0.0;
}

int32_t apply_temperature(std::vector<float> & z, int32_t n,
                          const StageConfig & cfg, Telemetry & t,
                          bool & applied) {
    double temperature = cfg.strength;
    if (cfg.entropy_target >= 0.0) {
        const SoftmaxSummary sm = softmax_summary(z.data(), n);
        if (sm.count == 0) {
            return -4;
        }
        const double max_h = std::log(static_cast<double>(sm.count));
        const double target = std::min(max_h, std::max(0.0, cfg.entropy_target));
        const double h_now = entropy_of(sm, z.data(), n);
        if (std::fabs(h_now - target) <= 1e-9) {
            applied = false;
            return 0;
        }
        double lo = 0.05;
        double hi = 20.0;
        for (int32_t it = 0; it < cfg.bisection_iters; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (entropy_at_temperature(z.data(), n, mid) < target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        temperature = 0.5 * (lo + hi);
    }
    if (temperature == 1.0) {
        applied = false;
        return 0;
    }
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(z[static_cast<size_t>(i)])) {
            continue;
        }
        const double v = static_cast<double>(z[static_cast<size_t>(i)]) / temperature;
        if (!std::isfinite(v) || std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) {
            return -3; // numeric overflow from a finite input
        }
        z[static_cast<size_t>(i)] = static_cast<float>(v);
    }
    applied = true;
    (void) t;
    return 0;
}

// ---------------------------------------------------------------------------
// Configuration helpers
// ---------------------------------------------------------------------------

bool kind_valid(StageKind kind) {
    return static_cast<int32_t>(kind) <= kMaxKindValue;
}

bool finite(double v) {
    return std::isfinite(v);
}

int32_t validate_one(const StageConfig & s) {
    if (!kind_valid(s.kind)) {
        return -2;
    }
    if (!finite(s.strength) || !finite(s.kl_budget_nats) ||
        !finite(s.plausibility_alpha) || !finite(s.bridge_gain) ||
        !finite(s.entropy_target)) {
        return -2;
    }
    if (s.bisection_iters < 1 || s.bisection_iters > kMaxBisectionIters) {
        return -2;
    }
    if (s.kl_budget_nats < 0.0 || s.plausibility_alpha < 0.0 ||
        s.plausibility_alpha > 1.0 || s.bridge_gain < 0.0) {
        return -2;
    }
    switch (s.kind) {
        case StageKind::PlausibilityMask:
            return (s.strength >= 0.0 && s.strength <= 1.0) ? 0 : -2;
        case StageKind::Contrastive:
            return s.strength >= 0.0 ? 0 : -2;
        case StageKind::BasinEscape:
            return s.strength >= 0.0 ? 0 : -2;
        case StageKind::Guidance:
            return (s.strength >= 0.0 && s.strength <= 3.0) ? 0 : -2;
        case StageKind::TokenBan:
            return 0;
        case StageKind::TemperatureShift:
            return s.strength > 0.0 ? 0 : -2;
    }
    return -2;
}

void append_stage(std::string & out, const StageConfig & s) {
    out.push_back(static_cast<char>(static_cast<uint8_t>(s.kind)));
    append_f64(out, norm_zero(s.strength));
    append_f64(out, norm_zero(s.kl_budget_nats));
    append_f64(out, norm_zero(s.plausibility_alpha));
    append_f64(out, norm_zero(s.bridge_gain));
    append_f64(out, norm_zero(s.entropy_target));
    append_i32(out, s.bisection_iters);
}

std::string canonical_stage_bytes(const std::vector<StageConfig> & stages) {
    std::string out;
    out.reserve(stages.size() * 41 + 16);
    append_bytes(out, "CYBER-LLAMA-LOGIT-PIPELINE-v1", 29);
    append_u32(out, static_cast<uint32_t>(stages.size()));
    for (const StageConfig & s : stages) {
        append_stage(out, s);
    }
    return out;
}

std::string build_receipt(const std::vector<StageConfig> & stages,
                          uint64_t digest,
                          int32_t status,
                          const float * input,
                          const float * output,
                          int32_t n_vocab,
                          const Telemetry & t) {
    std::string canonical;
    append_bytes(canonical, "CYBER-LLAMA-LOGIT-RECEIPT-v1", 28);
    append_u64(canonical, digest);
    append_i32(canonical, static_cast<int32_t>(stages.size()));
    append_i32(canonical, n_vocab);
    append_i32(canonical, status);
    const bool readable = input != nullptr && n_vocab > 0 && n_vocab <= kMaxVocab;
    if (readable) {
        append_floats(canonical, input, n_vocab);
    }
    if (status == 0 && output != nullptr && readable) {
        append_floats(canonical, output, n_vocab);
    }
    append_f64(canonical, norm_zero(t.entropy_before));
    append_f64(canonical, norm_zero(t.entropy_after));
    append_f64(canonical, norm_zero(t.kl_divergence));
    append_i32(canonical, t.masked_inf_preserved);
    append_i32(canonical, t.top_changed);
    append_i32(canonical, t.n_stages_requested);
    append_i32(canonical, t.n_stages_applied);
    append_i32(canonical, t.n_stages_skipped);
    append_i32(canonical, t.n_masked);
    append_i32(canonical, t.n_banned);
    append_i32(canonical, t.basin_trap_detected);
    append_i32(canonical, t.support_size);
    return sha256_hex(canonical);
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

const char * status_text(int32_t status) {
    switch (status) {
        case 0:   return "OK";
        case -1:  return "NODATA:invalid-argument";
        case -2:  return "NODATA:invalid-config";
        case -3:  return "NODATA:non-finite-logits";
        case -4:  return "NODATA:empty-support";
        case -5:  return "NODATA:missing-context";
        case -6:  return "NODATA:bounds-exceeded";
        case -7:  return "NODATA:mask-violation";
        case -99: return "NODATA:internal-error";
        default:  return "NODATA:unknown";
    }
}

int32_t validate_stages(const std::vector<StageConfig> & stages) {
    if (stages.size() > static_cast<size_t>(kMaxStages)) {
        return -6;
    }
    bool seen[kMaxKindValue + 1] = {false, false, false, false, false, false};
    for (const StageConfig & s : stages) {
        if (!kind_valid(s.kind)) {
            return -2;
        }
        const int32_t k = static_cast<int32_t>(s.kind);
        if (seen[k]) {
            return -2; // duplicate stage kind
        }
        seen[k] = true;
        const int32_t rc = validate_one(s);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

uint64_t pipeline_digest(const std::vector<StageConfig> & stages) {
    const std::string bytes = canonical_stage_bytes(stages);
    uint64_t h = 1469598103934665603ull; // FNV-1a offset basis
    h = fnv1a64(h, bytes.data(), bytes.size());
    return h;
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256 ctx;
    ctx.init();
    ctx.update(data, len);
    uint8_t out[32];
    ctx.final(out);
    return hex32(out, sizeof(out));
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

int32_t process_logits(const std::vector<StageConfig> & stages,
                       const float * logits,
                       int32_t n_vocab,
                       const StageContext & context,
                       float * out_logits,
                       ProcessResult * out_result) {
    ProcessResult local;
    local.pipeline_digest = pipeline_digest(stages);
    local.telemetry.n_stages_requested = static_cast<int32_t>(stages.size());

    // The receipt hashes the *original* input. When out_logits aliases logits,
    // the caller's buffer is mutated at the end, so switch this to a snapshot.
    const float * receipt_input = logits;

    auto finish = [&](int32_t status) -> int32_t {
        local.status = status;
        local.typed_status = status_text(status);
        local.receipt_sha256 = build_receipt(
                stages, local.pipeline_digest, status, receipt_input,
                status == 0 ? out_logits : nullptr, n_vocab, local.telemetry);
        if (out_result != nullptr) {
            *out_result = local;
        }
        return status;
    };

    if (logits == nullptr || out_logits == nullptr || n_vocab <= 0) {
        return finish(-1);
    }
    if (n_vocab > kMaxVocab) {
        return finish(-6);
    }
    const int32_t cfg_rc = validate_stages(stages);
    if (cfg_rc != 0) {
        return finish(cfg_rc);
    }

    // Context arity/range validation before touching any logits.
    for (const StageConfig & s : stages) {
        switch (s.kind) {
            case StageKind::Contrastive:
                if (context.contrast_logits == nullptr) {
                    return finish(-5);
                }
                break;
            case StageKind::Guidance:
                if (context.guidance_logits == nullptr) {
                    return finish(-5);
                }
                break;
            case StageKind::TokenBan:
                if (context.n_banned < 0 || context.n_banned > kMaxAuxTokens ||
                    (context.n_banned > 0 && context.banned_tokens == nullptr)) {
                    return finish(context.n_banned < 0 ? -1 : -6);
                }
                break;
            case StageKind::BasinEscape:
                if (context.n_prompt < 0 || context.n_prompt > kMaxAuxTokens ||
                    context.n_bridge < 0 || context.n_bridge > kMaxAuxTokens) {
                    return finish(-6);
                }
                if ((context.n_prompt > 0 && context.prompt_tokens == nullptr) ||
                    (context.n_bridge > 0 &&
                     (context.bridge_tokens == nullptr || context.bridge_weights == nullptr))) {
                    return finish(-5);
                }
                break;
            default:
                break;
        }
    }

    // Bounded work estimate (ops + bytes) before allocation.
    int32_t iters = 0;
    for (const StageConfig & s : stages) {
        if (s.kind == StageKind::Contrastive || s.kind == StageKind::BasinEscape ||
            s.kind == StageKind::Guidance || s.kind == StageKind::TemperatureShift) {
            iters = std::max(iters, s.bisection_iters);
        }
    }
    const uint64_t n = static_cast<uint64_t>(n_vocab);
    const uint64_t ops = static_cast<uint64_t>(stages.size() + 1) * n *
                         static_cast<uint64_t>(iters + 4);
    if (ops > kMaxOps) {
        return finish(-6);
    }
    const uint64_t bytes = n * (sizeof(float) * 3 + sizeof(double) * 2 + sizeof(uint8_t));
    if (bytes > kMaxBytes) {
        return finish(-6);
    }

    // Fail-closed input scan: NaN/+INF rejected; -INF is a legal mask.
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!is_valid_logit_f(logits[i])) {
            return finish(-3);
        }
    }
    for (const StageConfig & s : stages) {
        const float * aux = nullptr;
        if (s.kind == StageKind::Contrastive) {
            aux = context.contrast_logits;
        } else if (s.kind == StageKind::Guidance) {
            aux = context.guidance_logits;
        }
        if (aux != nullptr) {
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (!is_valid_logit_f(aux[i])) {
                    return finish(-3);
                }
            }
        }
    }
    // Token-id ranges for contextual lists used by configured stages.
    bool needs_ban = false;
    bool needs_basin = false;
    for (const StageConfig & s : stages) {
        needs_ban = needs_ban || s.kind == StageKind::TokenBan;
        needs_basin = needs_basin || s.kind == StageKind::BasinEscape;
    }
    if (needs_ban) {
        for (int32_t i = 0; i < context.n_banned; ++i) {
            if (context.banned_tokens[i] < 0 || context.banned_tokens[i] >= n_vocab) {
                return finish(-1);
            }
        }
    }
    if (needs_basin) {
        for (int32_t i = 0; i < context.n_prompt; ++i) {
            if (context.prompt_tokens[i] < 0 || context.prompt_tokens[i] >= n_vocab) {
                return finish(-1);
            }
        }
        for (int32_t i = 0; i < context.n_bridge; ++i) {
            if (context.bridge_tokens[i] < 0 || context.bridge_tokens[i] >= n_vocab) {
                return finish(-1);
            }
            if (!std::isfinite(context.bridge_weights[i])) {
                return finish(-3);
            }
        }
    }

    const std::vector<float> input_snapshot(logits, logits + n_vocab);
    receipt_input = input_snapshot.data();
    std::vector<float> work = input_snapshot;
    const int32_t initial_support = count_finite(work.data(), n_vocab);
    if (initial_support == 0) {
        return finish(-4);
    }

    const SoftmaxSummary sm_before = softmax_summary(work.data(), n_vocab);
    local.telemetry.entropy_before = norm_zero(entropy_of(sm_before, work.data(), n_vocab));
    const int32_t top_before = argmax_finite(work.data(), n_vocab);

    Workspace ws;
    ws.scratch.resize(static_cast<size_t>(n_vocab));
    ws.delta.resize(static_cast<size_t>(n_vocab));

    for (const StageConfig & s : stages) {
        bool applied = false;
        int32_t rc = 0;
        switch (s.kind) {
            case StageKind::PlausibilityMask:
                rc = apply_plausibility(work, n_vocab, s, local.telemetry, applied);
                break;
            case StageKind::Contrastive:
                rc = apply_contrastive(work, n_vocab, s, context, local.telemetry, ws, applied);
                break;
            case StageKind::BasinEscape:
                rc = apply_basin_escape(work, n_vocab, s, context, local.telemetry, ws, applied);
                break;
            case StageKind::Guidance:
                rc = apply_guidance(work, n_vocab, s, context, local.telemetry, ws, applied);
                break;
            case StageKind::TokenBan:
                rc = apply_token_ban(work, n_vocab, context, local.telemetry, applied);
                break;
            case StageKind::TemperatureShift:
                rc = apply_temperature(work, n_vocab, s, local.telemetry, applied);
                break;
        }
        if (rc != 0) {
            return finish(rc);
        }
        if (applied) {
            ++local.telemetry.n_stages_applied;
        } else {
            ++local.telemetry.n_stages_skipped;
        }
    }

    // Mask-preservation audit: every original -INF must remain -INF bitwise.
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (is_neg_inf_f(logits[i]) && !is_neg_inf_f(work[static_cast<size_t>(i)])) {
            local.telemetry.masked_inf_preserved = 0;
            return finish(-7);
        }
    }

    const int32_t support_after = count_finite(work.data(), n_vocab);
    if (support_after == 0) {
        return finish(-4);
    }
    const SoftmaxSummary sm_after = softmax_summary(work.data(), n_vocab);
    local.telemetry.entropy_after = norm_zero(entropy_of(sm_after, work.data(), n_vocab));
    local.telemetry.support_size = support_after;
    const int32_t top_after = argmax_finite(work.data(), n_vocab);
    local.telemetry.top_changed = (top_before != top_after) ? 1 : 0;

    double total_kl = 0.0;
    const int32_t kl_rc = kl_logits(work.data(), input_snapshot.data(), n_vocab, &total_kl);
    if (kl_rc != 0) {
        return finish(kl_rc);
    }
    local.telemetry.kl_divergence = norm_zero(total_kl);

    std::memcpy(out_logits, work.data(), static_cast<size_t>(n_vocab) * sizeof(float));
    return finish(0);
}

LogitPipeline::LogitPipeline(std::vector<StageConfig> stages) {
    (void) configure(std::move(stages));
}

int32_t LogitPipeline::configure(std::vector<StageConfig> stages) {
    const int32_t rc = validate_stages(stages);
    if (rc != 0) {
        return rc;
    }
    digest_ = pipeline_digest(stages);
    stages_ = std::move(stages);
    return 0;
}

int32_t LogitPipeline::process(const float * logits,
                               int32_t n_vocab,
                               const StageContext & context,
                               float * out_logits,
                               ProcessResult * out_result) const {
    return process_logits(stages_, logits, n_vocab, context, out_logits, out_result);
}

} // namespace logit_pipeline
} // namespace cyber_llama
