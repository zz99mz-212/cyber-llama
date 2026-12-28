// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_speculative_depth; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic speculative loop-depth draft/verify prototype
// (R389). Classical CPU arithmetic only; see the header for the full contract.

#include "cyber_llama/loop_speculative_depth.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace loop_spec_depth {

namespace {

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (self-contained, no external dependency)
// ---------------------------------------------------------------------------

class Sha256 {
  public:
    Sha256() { reset(); }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bitlen_ = 0u;
        buffer_len_ = 0u;
    }

    void update(const void * data, size_t len) noexcept {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        bitlen_ += static_cast<uint64_t>(len) * 8u;
        while (len > 0u) {
            const size_t take = std::min<size_t>(len, 64u - buffer_len_);
            std::memcpy(buffer_ + buffer_len_, p, take);
            buffer_len_ += take;
            p += take;
            len -= take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0u;
            }
        }
    }

    std::string hex_digest() noexcept {
        const uint64_t bits = bitlen_;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            std::memset(buffer_ + buffer_len_, 0, 64u - buffer_len_);
            transform(buffer_);
            buffer_len_ = 0u;
        }
        std::memset(buffer_ + buffer_len_, 0, 56u - buffer_len_);
        for (int i = 0; i < 8; ++i) {
            buffer_[56u + static_cast<size_t>(i)] =
                static_cast<uint8_t>(bits >> (56 - 8 * i));
        }
        transform(buffer_);

        static const char * kHex = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte =
                    static_cast<uint8_t>((state_[i] >> (24 - 8 * j)) & 0xffu);
                out[static_cast<size_t>(i) * 8u + static_cast<size_t>(j) * 2u] =
                    kHex[byte >> 4];
                out[static_cast<size_t>(i) * 8u + static_cast<size_t>(j) * 2u + 1u] =
                    kHex[byte & 0x0fu];
            }
        }
        return out;
    }

  private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * block) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
            0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
            0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
            0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
            0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
            0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
            0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
            0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
            0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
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

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t bitlen_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

// ---------------------------------------------------------------------------
// Deterministic formatting and small numeric helpers
// ---------------------------------------------------------------------------

std::string fmt_double(double v) {
    if (std::isnan(v)) {
        return "nan";
    }
    if (std::isinf(v)) {
        return v < 0.0 ? "-inf" : "inf";
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

const char * fmt_bool(bool v) noexcept { return v ? "1" : "0"; }

template <typename T>
T clamp_value(T v, T lo, T hi) {
    return std::min(hi, std::max(lo, v));
}

int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) { return clamp_value(v, lo, hi); }
int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) { return clamp_value(v, lo, hi); }
double clamp_f64(double v, double lo, double hi) { return clamp_value(v, lo, hi); }

// Formats a vector as comma-separated %.17g doubles for hashing.
std::string vector_text(const std::vector<double> & v) {
    std::string out;
    out.reserve(v.size() * 24u + 1u);
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            out += ',';
        }
        out += fmt_double(v[i]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Operator calls
// ---------------------------------------------------------------------------

Status eval_operator(EvalFn fn, void * ctx, const double * h, double * out,
                     int32_t dim) {
    if (fn == nullptr) {
        return Status::NoDataInvalidModel;
    }
    if (fn(h, out, dim, ctx) != 0) {
        return Status::NoDataOperatorError;
    }
    for (int32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(out[i])) {
            return Status::NoDataNonFinite;
        }
    }
    return Status::Ok;
}

// Evaluates g = F(h) - h and its RMS. Counts the call even when it fails.
Status exact_residual(const Problem & p, const double * h, int32_t dim,
                      std::vector<double> * g, double * residual,
                      int64_t * evaluations) {
    if (p.exact_eval == nullptr) {
        return Status::NoDataInvalidModel;
    }
    std::vector<double> f(static_cast<size_t>(dim));
    ++*evaluations;
    const Status st = eval_operator(p.exact_eval, p.exact_ctx, h, f.data(), dim);
    if (st != Status::Ok) {
        return st;
    }
    g->resize(static_cast<size_t>(dim));
    for (int32_t i = 0; i < dim; ++i) {
        (*g)[static_cast<size_t>(i)] = f[static_cast<size_t>(i)] - h[i];
    }
    *residual = rms_norm(g->data(), dim);
    return Status::Ok;
}

// One exact verifier pass. Ep evaluations (1/2/4/high_loop_evals).
Status apply_exact_pass(const Problem & p, VerifyMode mode, int32_t high_loop_evals,
                        const double * h, int32_t dim, std::vector<double> * out,
                        int64_t * evaluations) {
    const size_t n = static_cast<size_t>(dim);
    switch (mode) {
        case VerifyMode::Banach: {
            out->resize(n);
            ++*evaluations;
            return eval_operator(p.exact_eval, p.exact_ctx, h, out->data(), dim);
        }
        case VerifyMode::Heun: {
            std::vector<double> f(n);
            std::vector<double> g1(n);
            std::vector<double> mid(n);
            std::vector<double> g2(n);
            ++*evaluations;
            Status st = eval_operator(p.exact_eval, p.exact_ctx, h, f.data(), dim);
            if (st != Status::Ok) {
                return st;
            }
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                g1[k] = f[k] - h[k];
                mid[k] = h[k] + g1[k];
            }
            ++*evaluations;
            st = eval_operator(p.exact_eval, p.exact_ctx, mid.data(), f.data(), dim);
            if (st != Status::Ok) {
                return st;
            }
            out->resize(n);
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                g2[k] = f[k] - mid[k];
                (*out)[k] = h[k] + 0.5 * (g1[k] + g2[k]);
            }
            return Status::Ok;
        }
        case VerifyMode::Rk4: {
            std::vector<double> f(n);
            std::vector<double> k1(n);
            std::vector<double> k2(n);
            std::vector<double> k3(n);
            std::vector<double> k4(n);
            std::vector<double> tmp(n);

            ++*evaluations;
            Status st = eval_operator(p.exact_eval, p.exact_ctx, h, f.data(), dim);
            if (st != Status::Ok) {
                return st;
            }
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                k1[k] = f[k] - h[k];
                tmp[k] = h[k] + 0.5 * k1[k];
            }
            ++*evaluations;
            st = eval_operator(p.exact_eval, p.exact_ctx, tmp.data(), f.data(), dim);
            if (st != Status::Ok) {
                return st;
            }
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                k2[k] = f[k] - tmp[k];
                tmp[k] = h[k] + 0.5 * k2[k];
            }
            ++*evaluations;
            st = eval_operator(p.exact_eval, p.exact_ctx, tmp.data(), f.data(), dim);
            if (st != Status::Ok) {
                return st;
            }
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                k3[k] = f[k] - tmp[k];
                tmp[k] = h[k] + k3[k];
            }
            ++*evaluations;
            st = eval_operator(p.exact_eval, p.exact_ctx, tmp.data(), f.data(), dim);
            if (st != Status::Ok) {
                return st;
            }
            out->resize(n);
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                k4[k] = f[k] - tmp[k];
                (*out)[k] = h[k] + (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]) / 6.0;
            }
            return Status::Ok;
        }
        case VerifyMode::HighLoop: {
            std::vector<double> cur(h, h + dim);
            std::vector<double> next(n);
            for (int32_t j = 0; j < high_loop_evals; ++j) {
                ++*evaluations;
                const Status st =
                    eval_operator(p.exact_eval, p.exact_ctx, cur.data(), next.data(), dim);
                if (st != Status::Ok) {
                    return st;
                }
                cur.swap(next);
            }
            *out = std::move(cur);
            return Status::Ok;
        }
    }
    return Status::NoDataInvalidConfig;
}

// ---------------------------------------------------------------------------
// Exact refinement from an arbitrary (scratch) start
// ---------------------------------------------------------------------------

struct ExactOutcome {
    Status status = Status::Ok;
    std::vector<double> h;
    std::vector<double> best_h;
    double residual = std::numeric_limits<double>::infinity();
    double best_residual = std::numeric_limits<double>::infinity();
    int32_t passes = 0;
    int64_t evaluations = 0;
    bool approved = false;
    bool diverged = false;
};

ExactOutcome exact_refine(const Problem & p, VerifyMode mode, int32_t high_loop_evals,
                          const double * start, int32_t dim, int32_t max_passes,
                          double target, double divergence_cap,
                          int64_t budget_cap) {
    ExactOutcome out;
    out.h.assign(start, start + dim);
    out.best_h = out.h;
    if (max_passes <= 0) {
        return out;
    }
    const int32_t ep = exact_evaluations_per_pass(mode, high_loop_evals);
    std::vector<double> next(static_cast<size_t>(dim));
    std::vector<double> g;

    for (int32_t pass = 0; pass < max_passes; ++pass) {
        if (budget_cap >= 0 && out.evaluations + ep + 1 > budget_cap) {
            out.status = Status::NoDataBudget;
            break;
        }
        Status st = apply_exact_pass(p, mode, high_loop_evals, out.h.data(), dim,
                                     &next, &out.evaluations);
        if (st != Status::Ok) {
            out.status = st;
            break;
        }
        double r = std::numeric_limits<double>::infinity();
        st = exact_residual(p, next.data(), dim, &g, &r, &out.evaluations);
        if (st != Status::Ok) {
            out.status = st;
            break;
        }
        out.h.swap(next);
        out.passes = pass + 1;
        out.residual = r;
        if (r < out.best_residual) {
            out.best_residual = r;
            out.best_h = out.h;
        }
        if (r <= target) {
            out.approved = true;
            out.status = Status::Ok;
            break;
        }
        if (!std::isfinite(r) || r > divergence_cap) {
            out.diverged = true;
            out.status = Status::RedDiverged;
            break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Cheap draft
// ---------------------------------------------------------------------------

struct DraftOutcome {
    Status status = Status::Ok;
    std::vector<double> h;
    double residual = std::numeric_limits<double>::infinity();
    double contraction = 0.0;
    double error_bound = std::numeric_limits<double>::infinity();
    int32_t passes = 0;
    int64_t evaluations = 0;
};

DraftOutcome draft_advance(const Problem & p, const Config & cfg, const double * start,
                           int32_t dim, int32_t horizon, int64_t budget_cap) {
    DraftOutcome out;
    out.h.assign(start, start + dim);
    if (horizon <= 0) {
        out.status = Status::NoDataInvalidConfig;
        return out;
    }
    if (p.draft_eval == nullptr) {
        out.status = Status::NoDataInvalidModel;
        return out;
    }

    const size_t n = static_cast<size_t>(dim);
    std::vector<double> g(n, 0.0);
    std::vector<double> f(n);
    std::vector<double> candidate(n);
    std::vector<double> prev_h = out.h;

    bool have_prev = false;
    bool have_ratio = false;
    double prev_residual = std::numeric_limits<double>::infinity();
    double contraction = 0.0;
    double residual = std::numeric_limits<double>::infinity();

    // One cheap evaluation at the start state establishes g = F~(h) - h.
    if (budget_cap >= 0 && out.evaluations + 1 > budget_cap) {
        out.status = Status::NoDataBudget;
        return out;
    }
    ++out.evaluations;
    Status st = eval_operator(p.draft_eval, p.draft_ctx, out.h.data(), f.data(), dim);
    if (st != Status::Ok) {
        out.status = st;
        return out;
    }
    for (int32_t i = 0; i < dim; ++i) {
        const size_t k = static_cast<size_t>(i);
        g[k] = f[k] - out.h[k];
    }
    residual = rms_norm(g.data(), dim);

    const int32_t sub_steps =
        cfg.draft_mode == DraftMode::LowLoop ? cfg.low_loop_depth : 1;

    for (int32_t pass = 0; pass < horizon; ++pass) {
        for (int32_t sub = 0; sub < sub_steps; ++sub) {
            if (budget_cap >= 0 && out.evaluations + 1 > budget_cap) {
                out.status = Status::NoDataBudget;
                break;
            }
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                double step = cfg.draft_damping * g[k];
                if (cfg.draft_mode == DraftMode::LinearExtrapolation && have_prev) {
                    step += cfg.extrapolation * (out.h[k] - prev_h[k]);
                }
                candidate[k] = out.h[k] + step;
            }
            prev_h = out.h;
            have_prev = true;

            ++out.evaluations;
            st = eval_operator(p.draft_eval, p.draft_ctx, candidate.data(), f.data(), dim);
            if (st != Status::Ok) {
                out.status = st;
                break;
            }
            out.h = candidate;
            for (int32_t i = 0; i < dim; ++i) {
                const size_t k = static_cast<size_t>(i);
                g[k] = f[k] - out.h[k];
            }
            const double r = rms_norm(g.data(), dim);
            if (std::isfinite(prev_residual) && prev_residual > 0.0 && std::isfinite(r)) {
                const double ratio = clamp_f64(r / prev_residual, 0.0, 0.999);
                if (!have_ratio) {
                    contraction = ratio;
                    have_ratio = true;
                } else {
                    contraction = 0.5 * contraction + 0.5 * ratio;
                }
            }
            prev_residual = r;
            residual = r;
        }
        if (out.status != Status::Ok) {
            break;
        }
        ++out.passes;
    }

    out.residual = residual;
    out.contraction = clamp_f64(contraction, 0.0, 0.95);
    out.error_bound = out.residual / std::max(1.0 - out.contraction, 0.05);
    return out;
}

// ---------------------------------------------------------------------------
// Fixed-depth baseline: exact passes until the target is reached
// ---------------------------------------------------------------------------

struct BaselineOutcome {
    int64_t evaluations = 0;
    double residual = std::numeric_limits<double>::infinity();
    int32_t passes = 0;
    bool reached = false;
};

BaselineOutcome baseline_to_target(const Problem & p, VerifyMode mode,
                                   int32_t high_loop_evals, const double * h0,
                                   int32_t dim, double target, int32_t max_passes,
                                   double divergence_cap) {
    BaselineOutcome b;
    const ExactOutcome e = exact_refine(p, mode, high_loop_evals, h0, dim, max_passes,
                                        target, divergence_cap, -1);
    // +1 for the initial residual check every run pays.
    b.evaluations = 1 + e.evaluations;
    b.residual = e.approved ? e.residual : e.best_residual;
    b.passes = e.passes;
    b.reached = e.approved;
    return b;
}

} // namespace

// ---------------------------------------------------------------------------
// Meta
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "Classical CPU speculative loop-depth control; no quantum algorithm "
           "or quantum speedup is claimed.";
}

const char * scope_note() noexcept {
    return "SYNTHETIC prototype: unit-test operators are hand-written fixtures; "
           "no live-model accuracy claim and no production call path.";
}

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok:
            return "OK:converged";
        case Status::OkNoSpeedup:
            return "OK:no-speedup";
        case Status::OkDraftDisabled:
            return "OK:draft-disabled";
        case Status::NoDataEmpty:
            return "NODATA:empty";
        case Status::NoDataInvalidConfig:
            return "NODATA:invalid-config";
        case Status::NoDataInvalidModel:
            return "NODATA:invalid-model";
        case Status::NoDataNonFinite:
            return "NODATA:non-finite";
        case Status::NoDataOperatorError:
            return "NODATA:operator-error";
        case Status::NoDataBudget:
            return "NODATA:budget-exhausted";
        case Status::NoDataMaxDepth:
            return "NODATA:max-depth";
        case Status::NoDataStalled:
            return "NODATA:stalled";
        case Status::RedDiverged:
            return "RED:diverged";
        case Status::RedInvariant:
            return "RED:invariant-violation";
        case Status::RedTamper:
            return "RED:tamper-detected";
        case Status::RedReceipt:
            return "RED:receipt-mismatch";
    }
    return "NODATA:invalid-status";
}

bool status_ok(Status status) noexcept {
    return status == Status::Ok || status == Status::OkNoSpeedup ||
           status == Status::OkDraftDisabled;
}

bool status_converged(Status status) noexcept {
    return status == Status::Ok || status == Status::OkNoSpeedup;
}

bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0 && status > Status::RedDiverged;
}

bool status_is_red(Status status) noexcept {
    return status == Status::RedDiverged || status == Status::RedInvariant ||
           status == Status::RedTamper || status == Status::RedReceipt;
}

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------

const char * draft_mode_name(DraftMode mode) noexcept {
    switch (mode) {
        case DraftMode::Banach:
            return "banach";
        case DraftMode::LowLoop:
            return "low-loop";
        case DraftMode::LinearExtrapolation:
            return "linear-extrapolation";
    }
    return "invalid";
}

const char * verify_mode_name(VerifyMode mode) noexcept {
    switch (mode) {
        case VerifyMode::Banach:
            return "banach";
        case VerifyMode::Heun:
            return "heun-rk2";
        case VerifyMode::Rk4:
            return "rk4";
        case VerifyMode::HighLoop:
            return "high-loop";
    }
    return "invalid";
}

int32_t exact_evaluations_per_pass(VerifyMode mode, int32_t high_loop_evals) noexcept {
    switch (mode) {
        case VerifyMode::Banach:
            return 1;
        case VerifyMode::Heun:
            return 2;
        case VerifyMode::Rk4:
            return 4;
        case VerifyMode::HighLoop:
            return std::max(1, high_loop_evals);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------

bool all_finite(const double * v, int32_t dim) noexcept {
    if (v == nullptr) {
        return false;
    }
    for (int32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

double rms_norm(const double * v, int32_t dim) noexcept {
    if (v == nullptr || dim <= 0) {
        return 0.0;
    }
    double sum = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        sum += v[i] * v[i];
    }
    return std::sqrt(sum / static_cast<double>(dim));
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

Config default_config() { return Config{}; }

int32_t effective_control_passes(const Config & cfg) noexcept {
    return cfg.control_passes > 0 ? std::min(cfg.control_passes, kHardMaxPasses)
                                 : std::min(cfg.max_passes, kHardMaxPasses);
}

double effective_verify_residual(const Config & cfg) noexcept {
    return cfg.verify_residual > 0.0 ? cfg.verify_residual : cfg.tol;
}

Config sanitize_config(const Config & in) {
    Config c = in;
    c.max_rounds = clamp_i32(c.max_rounds, 1, kHardMaxRounds);
    c.max_passes = clamp_i32(c.max_passes, 1, kHardMaxPasses);
    c.control_passes = clamp_i32(c.control_passes, 0, kHardMaxPasses);
    c.max_draft_horizon = clamp_i32(
        c.max_draft_horizon, 1, std::min(kHardMaxHorizon, c.max_passes));
    c.min_draft_horizon = clamp_i32(c.min_draft_horizon, 1, c.max_draft_horizon);
    c.initial_draft_horizon =
        clamp_i32(c.initial_draft_horizon, c.min_draft_horizon, c.max_draft_horizon);
    c.max_verify_passes = clamp_i32(c.max_verify_passes, 1, c.max_passes);
    c.low_loop_depth = clamp_i32(c.low_loop_depth, 1, kHardMaxSubSteps);
    c.high_loop_evals = clamp_i32(c.high_loop_evals, 1, kHardMaxSubSteps);
    c.draft_damping = clamp_f64(c.draft_damping, 1e-6, 1.0);
    c.extrapolation = clamp_f64(c.extrapolation, 0.0, 0.9);
    c.tol = std::max(c.tol, 1e-15);
    c.accept_residual = std::max(c.accept_residual, c.tol);
    c.verify_residual = c.verify_residual <= 0.0 ? 0.0 : std::max(c.verify_residual, 1e-15);
    c.gap_abs = std::max(c.gap_abs, 0.0);
    c.gap_rel = std::max(c.gap_rel, 0.0);
    c.max_correlation = clamp_f64(c.max_correlation, 1.0, 1e6);
    c.correlation_smoothing = clamp_f64(c.correlation_smoothing, 1e-6, 1.0);
    c.horizon_increase = clamp_f64(c.horizon_increase, 1.0, 8.0);
    c.horizon_decrease = clamp_f64(c.horizon_decrease, 0.05, 1.0);
    c.tolerance_tighten = clamp_f64(c.tolerance_tighten, 0.05, 1.0);
    c.tolerance_relax = clamp_f64(c.tolerance_relax, 1.0, 8.0);
    c.draft_eval_weight = clamp_f64(c.draft_eval_weight, 1e-6, 1.0);
    c.min_speedup = clamp_f64(c.min_speedup, 1.0, 100.0);
    c.quality_margin = clamp_f64(c.quality_margin, 0.0, 10.0);
    c.divergence_limit = clamp_f64(c.divergence_limit, 1.0, 1e12);
    c.eval_budget = clamp_i64(c.eval_budget, 0, kHardMaxEvalBudget);
    if (c.evidence_label.empty()) {
        c.evidence_label = "UNLABELED";
    }
    return c;
}

const char * config_reason(const Config & c) noexcept {
    if (c.draft_mode != DraftMode::Banach && c.draft_mode != DraftMode::LowLoop &&
        c.draft_mode != DraftMode::LinearExtrapolation) {
        return "NODATA:invalid-config:draft-mode";
    }
    if (c.verify_mode != VerifyMode::Banach && c.verify_mode != VerifyMode::Heun &&
        c.verify_mode != VerifyMode::Rk4 && c.verify_mode != VerifyMode::HighLoop) {
        return "NODATA:invalid-config:verify-mode";
    }
    if (c.max_rounds < 1 || c.max_rounds > kHardMaxRounds) {
        return "NODATA:invalid-config:max-rounds";
    }
    if (c.max_passes < 1 || c.max_passes > kHardMaxPasses) {
        return "NODATA:invalid-config:max-passes";
    }
    if (c.control_passes < 0 || c.control_passes > kHardMaxPasses) {
        return "NODATA:invalid-config:control-passes";
    }
    if (c.min_draft_horizon < 1 || c.initial_draft_horizon < c.min_draft_horizon ||
        c.max_draft_horizon < c.initial_draft_horizon ||
        c.max_draft_horizon > kHardMaxHorizon || c.max_draft_horizon > c.max_passes) {
        return "NODATA:invalid-config:draft-horizon";
    }
    if (c.max_verify_passes < 1 || c.max_verify_passes > c.max_passes) {
        return "NODATA:invalid-config:max-verify-passes";
    }
    if (c.low_loop_depth < 1 || c.low_loop_depth > kHardMaxSubSteps) {
        return "NODATA:invalid-config:low-loop-depth";
    }
    if (c.high_loop_evals < 1 || c.high_loop_evals > kHardMaxSubSteps) {
        return "NODATA:invalid-config:high-loop-evals";
    }
    if (!std::isfinite(c.draft_damping) || c.draft_damping <= 0.0 || c.draft_damping > 1.0) {
        return "NODATA:invalid-config:draft-damping";
    }
    if (!std::isfinite(c.extrapolation) || c.extrapolation < 0.0 || c.extrapolation > 0.9) {
        return "NODATA:invalid-config:extrapolation";
    }
    if (!std::isfinite(c.tol) || c.tol <= 0.0) {
        return "NODATA:invalid-config:tol";
    }
    if (!std::isfinite(c.accept_residual) || c.accept_residual < c.tol) {
        return "NODATA:invalid-config:accept-residual";
    }
    if (!std::isfinite(c.verify_residual) || c.verify_residual < 0.0) {
        return "NODATA:invalid-config:verify-residual";
    }
    if (!std::isfinite(c.gap_abs) || c.gap_abs < 0.0 || !std::isfinite(c.gap_rel) ||
        c.gap_rel < 0.0) {
        return "NODATA:invalid-config:gap";
    }
    if (!std::isfinite(c.max_correlation) || c.max_correlation < 1.0) {
        return "NODATA:invalid-config:max-correlation";
    }
    if (!std::isfinite(c.correlation_smoothing) || c.correlation_smoothing <= 0.0 ||
        c.correlation_smoothing > 1.0) {
        return "NODATA:invalid-config:correlation-smoothing";
    }
    if (!std::isfinite(c.horizon_increase) || c.horizon_increase < 1.0 ||
        !std::isfinite(c.horizon_decrease) || c.horizon_decrease <= 0.0 ||
        c.horizon_decrease > 1.0) {
        return "NODATA:invalid-config:horizon-factors";
    }
    if (!std::isfinite(c.tolerance_tighten) || c.tolerance_tighten <= 0.0 ||
        c.tolerance_tighten > 1.0 || !std::isfinite(c.tolerance_relax) ||
        c.tolerance_relax < 1.0) {
        return "NODATA:invalid-config:tolerance-factors";
    }
    if (!std::isfinite(c.draft_eval_weight) || c.draft_eval_weight <= 0.0 ||
        c.draft_eval_weight > 1.0) {
        return "NODATA:invalid-config:draft-eval-weight";
    }
    if (!std::isfinite(c.min_speedup) || c.min_speedup < 1.0) {
        return "NODATA:invalid-config:min-speedup";
    }
    if (!std::isfinite(c.quality_margin) || c.quality_margin < 0.0) {
        return "NODATA:invalid-config:quality-margin";
    }
    if (!std::isfinite(c.divergence_limit) || c.divergence_limit <= 0.0) {
        return "NODATA:invalid-config:divergence-limit";
    }
    if (c.eval_budget < 0) {
        return "NODATA:invalid-config:eval-budget";
    }
    if (c.evidence_label.empty()) {
        return "NODATA:invalid-config:evidence-label";
    }
    return "OK";
}

bool config_valid(const Config & cfg) noexcept {
    return std::strcmp(config_reason(cfg), "OK") == 0;
}

// ---------------------------------------------------------------------------
// Receipts
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    Sha256 sha;
    sha.update(data, len);
    return sha.hex_digest();
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string canonical_certificate(const Result & result) {
    const Config & c = result.config;
    const Stats & s = result.stats;
    const CommitLedger & l = result.commit;

    std::string out;
    out.reserve(8192u + result.h.size() * 24u);

    auto field = [&out](const char * key, const std::string & value) {
        out += key;
        out += '=';
        out += value;
        out += '\n';
    };
    auto field_i = [&field](const char * key, int64_t value) {
        field(key, std::to_string(value));
    };
    auto field_d = [&field](const char * key, double value) {
        field(key, fmt_double(value));
    };
    auto field_b = [&field](const char * key, bool value) {
        field(key, fmt_bool(value));
    };

    field("schema", "cyber-llama-loop-speculative-depth/1");
    field_i("receipt_version", static_cast<int64_t>(kReceiptVersion));
    field("status", status_reason(result.status));
    field("evidence_label", c.evidence_label);
    field("execution_class", execution_class());

    field("draft_mode", draft_mode_name(c.draft_mode));
    field("verify_mode", verify_mode_name(c.verify_mode));
    field_i("max_rounds", c.max_rounds);
    field_i("max_passes", c.max_passes);
    field_i("control_passes", c.control_passes);
    field_i("min_draft_horizon", c.min_draft_horizon);
    field_i("initial_draft_horizon", c.initial_draft_horizon);
    field_i("max_draft_horizon", c.max_draft_horizon);
    field_i("max_verify_passes", c.max_verify_passes);
    field_i("low_loop_depth", c.low_loop_depth);
    field_i("high_loop_evals", c.high_loop_evals);
    field_d("draft_damping", c.draft_damping);
    field_d("extrapolation", c.extrapolation);
    field_d("tol", c.tol);
    field_d("accept_residual", c.accept_residual);
    field_d("verify_residual", c.verify_residual);
    field_d("gap_abs", c.gap_abs);
    field_d("gap_rel", c.gap_rel);
    field_d("max_correlation", c.max_correlation);
    field_d("correlation_smoothing", c.correlation_smoothing);
    field_d("horizon_increase", c.horizon_increase);
    field_d("horizon_decrease", c.horizon_decrease);
    field_d("tolerance_tighten", c.tolerance_tighten);
    field_d("tolerance_relax", c.tolerance_relax);
    field_d("draft_eval_weight", c.draft_eval_weight);
    field_d("min_speedup", c.min_speedup);
    field_d("quality_margin", c.quality_margin);
    field_d("divergence_limit", c.divergence_limit);
    field_i("eval_budget", c.eval_budget);
    field_b("adapt", c.adapt);
    field_b("draft_enabled", c.draft_enabled);
    field_b("measure_baseline", c.measure_baseline);

    field_i("dim", static_cast<int64_t>(result.h.size()));
    field("h_sha256", sha256_hex(vector_text(result.h)));
    field("h_text", vector_text(result.h));

    field_i("draft_evaluations", s.draft_evaluations);
    field_i("exact_evaluations", s.exact_evaluations);
    field_i("verifier_evaluations", s.verifier_evaluations);
    field_i("baseline_evaluations", s.baseline_evaluations);
    field_i("rounds", s.rounds);
    field_i("accepted_specs", s.accepted_specs);
    field_i("rejected_specs", s.rejected_specs);
    field_i("rollbacks", s.rollbacks);
    field_i("exact_fallbacks", s.exact_fallbacks);
    field_i("draft_passes", s.draft_passes);
    field_i("final_passes", s.final_passes);
    field_i("horizon_increases", s.horizon_increases);
    field_i("horizon_decreases", s.horizon_decreases);
    field_i("mismatch_count", s.mismatch_count);
    field_d("initial_residual", s.initial_residual);
    field_d("final_residual", s.final_residual);
    field_d("best_residual", s.best_residual);
    field_d("baseline_residual", s.baseline_residual);
    field_d("correlation_estimate", s.correlation_estimate);
    field_d("modeled_cost", s.modeled_cost);
    field_d("baseline_cost", s.baseline_cost);
    field_d("speedup", s.speedup);
    field_d("quality_ratio", s.quality_ratio);
    field_b("draft_trusted", s.draft_trusted);
    field_b("converged", s.converged);
    field_b("speedup_claimed", s.speedup_claimed);
    field_b("rolled_back", result.rolled_back);

    field_i("commit_scratch_passes", l.scratch_passes);
    field_i("commit_committed_passes", l.committed_passes);
    field_i("commit_discarded_passes", l.discarded_passes);
    field_i("commit_intermediate_commits", l.intermediate_commits);
    field_i("commit_final_pass_index", l.final_pass_index);
    field_b("commit_final_pass_only", l.final_pass_only());

    for (size_t i = 0; i < result.rounds.size(); ++i) {
        const RoundRecord & r = result.rounds[i];
        std::string row;
        row.reserve(320u);
        row += "round=" + std::to_string(r.round);
        row += ";draft_horizon=" + std::to_string(r.draft_horizon);
        row += ";draft_evals=" + std::to_string(r.draft_evaluations);
        row += ";verifier_passes=" + std::to_string(r.verifier_passes);
        row += ";verifier_evals=" + std::to_string(r.verifier_evaluations);
        row += ";draft_residual=" + fmt_double(r.draft_residual);
        row += ";endpoint_residual=" + fmt_double(r.endpoint_residual);
        row += ";verifier_residual=" + fmt_double(r.verifier_residual);
        row += ";draft_contraction=" + fmt_double(r.draft_contraction);
        row += ";error_bound=" + fmt_double(r.error_bound);
        row += ";uncertainty=" + fmt_double(r.uncertainty);
        row += ";correlation_ratio=" + fmt_double(r.correlation_ratio);
        row += ";gap=" + fmt_double(r.gap);
        row += ";pre_accepted=" + std::string(fmt_bool(r.pre_accepted));
        row += ";accepted=" + std::string(fmt_bool(r.accepted));
        row += ";rolled_back=" + std::string(fmt_bool(r.rolled_back));
        row += ";verifier_approved=" + std::string(fmt_bool(r.verifier_approved));
        row += ";committed=" + std::string(fmt_bool(r.committed));
        row += ";fallback_passes=" + std::to_string(r.fallback_passes);
        row += ";fallback_committed=" + std::string(fmt_bool(r.fallback_committed));
        row += ";horizon_after=" + std::to_string(r.horizon_after);
        row += ";accept_residual_after=" + fmt_double(r.accept_residual_after);
        field("round_row", row);
    }

    return out;
}

std::string certificate_sha256(const Result & result) {
    return sha256_hex(canonical_certificate(result));
}

bool verify_certificate(const Result & result) noexcept {
    try {
        if (result.certificate_sha256.empty()) {
            return false;
        }
        return certificate_sha256(result) == result.certificate_sha256;
    } catch (...) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

namespace {

class Solver {
  public:
    Solver(const Problem & problem, const Config & cfg, const double * h0)
        : p_(problem), cfg_(cfg), dim_(problem.dim), h0_(h0) {
        ep_ = exact_evaluations_per_pass(cfg_.verify_mode, cfg_.high_loop_evals);
        target_ = cfg_.tol;
        verify_target_ = effective_verify_residual(cfg_);
        horizon_ = cfg_.initial_draft_horizon;
        accept_residual_ = cfg_.accept_residual;
    }

    Result run() {
        Result res;
        res.config = cfg_;

        if (!config_valid(cfg_)) {
            res.status = Status::NoDataInvalidConfig;
            seal(res);
            return res;
        }
        if (dim_ <= 0) {
            res.status = Status::NoDataEmpty;
            seal(res);
            return res;
        }
        if (dim_ > kHardMaxDim) {
            res.status = Status::NoDataInvalidConfig;
            seal(res);
            return res;
        }
        if (p_.exact_eval == nullptr) {
            res.status = Status::NoDataInvalidModel;
            seal(res);
            return res;
        }
        if (h0_ == nullptr) {
            res.status = Status::NoDataEmpty;
            seal(res);
            return res;
        }
        if (!all_finite(h0_, dim_)) {
            res.status = Status::NoDataNonFinite;
            seal(res);
            return res;
        }
        if (cfg_.draft_enabled && p_.draft_eval == nullptr) {
            res.status = Status::NoDataInvalidModel;
            seal(res);
            return res;
        }

        committed_.assign(h0_, h0_ + dim_);
        std::vector<double> g;
        const Status st = exact_residual(p_, committed_.data(), dim_, &g,
                                         &committed_residual_, &exact_evals_);
        if (st != Status::Ok) {
            res.status = st;
            res.h = committed_;
            seal(res);
            return res;
        }
        initial_residual_ = committed_residual_;
        best_residual_ = committed_residual_;
        divergence_cap_ = cfg_.divergence_limit * std::max(1.0, initial_residual_);

        if (cfg_.measure_baseline) {
            const BaselineOutcome b = baseline_to_target(
                p_, cfg_.verify_mode, cfg_.high_loop_evals, h0_, dim_, target_,
                effective_control_passes(cfg_), divergence_cap_);
            baseline_evaluations_ = b.evaluations;
            baseline_residual_ = b.residual;
            baseline_reached_ = b.reached;
        }

        if (!cfg_.draft_enabled) {
            run_draft_disabled();
        } else {
            run_rounds();
        }

        fill_result(res);
        seal(res);
        return res;
    }

  private:
    int64_t bounded_remaining() const {
        if (cfg_.eval_budget <= 0) {
            return kHardMaxEvalBudget;
        }
        const int64_t spent = draft_evals_ + exact_evals_;
        return std::max<int64_t>(0, cfg_.eval_budget - spent);
    }

    int64_t remaining() const {
        if (cfg_.eval_budget <= 0) {
            return std::numeric_limits<int64_t>::max();
        }
        const int64_t spent = draft_evals_ + exact_evals_;
        return std::max<int64_t>(0, cfg_.eval_budget - spent);
    }

    int64_t budget_cap() const {
        return cfg_.eval_budget > 0 ? remaining() : -1;
    }

    void update_correlation(double ratio) {
        const double r = clamp_f64(ratio, 0.0, 1e6);
        if (!have_correlation_) {
            correlation_ = r;
            have_correlation_ = true;
        } else {
            const double a = cfg_.correlation_smoothing;
            correlation_ = (1.0 - a) * correlation_ + a * r;
        }
        if (correlation_ > cfg_.max_correlation) {
            ++mismatch_;
            if (mismatch_ >= 2) {
                draft_trusted_ = false;
            }
        } else {
            mismatch_ = 0;
        }
    }

    void adapt_accept() {
        reject_streak_ = 0;
        if (!cfg_.adapt) {
            return;
        }
        const int32_t grown = static_cast<int32_t>(
            std::ceil(static_cast<double>(horizon_) * cfg_.horizon_increase));
        horizon_ = std::min(cfg_.max_draft_horizon, std::max(horizon_ + 1, grown));
        ++horizon_increases_;
        accept_residual_ =
            std::max(cfg_.tol, accept_residual_ * cfg_.tolerance_tighten);
    }

    void reject(RoundRecord & rec, double ratio) {
        rolled_back_ = true;
        ++rejected_;
        ++rollbacks_;
        ++reject_streak_;
        rec.rolled_back = true;
        if (!cfg_.adapt) {
            return;
        }
        const bool accurate = std::isfinite(ratio) && ratio <= cfg_.max_correlation;
        if (accurate) {
            const int32_t grown = static_cast<int32_t>(
                std::ceil(static_cast<double>(horizon_) * cfg_.horizon_increase));
            horizon_ = std::min(cfg_.max_draft_horizon, std::max(horizon_ + 1, grown));
            ++horizon_increases_;
        } else {
            horizon_ = std::max(
                cfg_.min_draft_horizon,
                static_cast<int32_t>(std::floor(
                    static_cast<double>(horizon_) * cfg_.horizon_decrease)));
            ++horizon_decreases_;
        }
        accept_residual_ = std::min(cfg_.accept_residual * 8.0,
                                    accept_residual_ * cfg_.tolerance_relax);
    }

    void commit(const std::vector<double> & h, double residual, RoundRecord & rec,
                int32_t passes) {
        committed_ = h;
        committed_residual_ = residual;
        best_residual_ = std::min(best_residual_, residual);
        final_passes_ = passes;
        ledger_.final_pass_index = rec.round;
        rec.committed = true;
    }

    void run_fallback(RoundRecord & rec) {
        if (remaining() < static_cast<int64_t>(ep_) + 1) {
            budget_hit_ = true;
            return;
        }
        const int32_t passes =
            std::min(cfg_.max_passes, std::max(1, fallback_passes_));
        const ExactOutcome v =
            exact_refine(p_, cfg_.verify_mode, cfg_.high_loop_evals,
                         committed_.data(), dim_, passes, verify_target_,
                         divergence_cap_, budget_cap());
        exact_evals_ += v.evaluations;
        ledger_.scratch_passes += v.passes;
        rec.fallback_passes = v.passes;

        if (v.approved) {
            commit(v.h, v.residual, rec, v.passes);
            ++ledger_.committed_passes;
            ledger_.discarded_passes += v.passes - 1;
            rec.fallback_committed = true;
            ++fallbacks_;
            return;
        }

        ledger_.discarded_passes += v.passes;
        fallback_passes_ = std::min(
            cfg_.max_passes, std::max(fallback_passes_ + 1, fallback_passes_ * 2));
        if (v.diverged) {
            diverged_ = true;
        }
        if (v.status == Status::NoDataBudget) {
            budget_hit_ = true;
        }
        if (passes >= cfg_.max_passes) {
            stalled_ = true;
        }
    }

    void run_draft(RoundRecord & rec) {
        const int32_t per_pass =
            cfg_.draft_mode == DraftMode::LowLoop ? cfg_.low_loop_depth : 1;
        const int64_t reserve = static_cast<int64_t>(ep_) + 1;
        const int64_t capacity = bounded_remaining() - reserve;
        const int64_t affordable64 =
            capacity <= 0 ? 0 : (capacity - 1) / static_cast<int64_t>(per_pass);
        const int32_t affordable = static_cast<int32_t>(
            std::min<int64_t>(affordable64, kHardMaxHorizon));
        const int32_t h = std::min(horizon_, affordable);
        if (h < cfg_.min_draft_horizon) {
            run_fallback(rec);
            return;
        }

        const DraftOutcome d = draft_advance(p_, cfg_, committed_.data(), dim_, h,
                                             capacity);
        draft_evals_ += d.evaluations;
        draft_passes_ += d.passes;
        rec.draft_horizon = d.passes;
        rec.draft_evaluations = static_cast<int32_t>(d.evaluations);
        rec.draft_residual = d.residual;
        rec.draft_contraction = d.contraction;
        rec.error_bound = d.error_bound;

        if (d.status != Status::Ok) {
            if (d.status == Status::NoDataNonFinite) {
                draft_trusted_ = false;
            }
            if (d.status == Status::NoDataBudget) {
                budget_hit_ = true;
            }
            reject(rec, kNotAvailable);
            if (!draft_trusted_) {
                run_fallback(rec);
            }
            return;
        }

        double endpoint_residual = std::numeric_limits<double>::infinity();
        std::vector<double> g_end;
        const Status st = exact_residual(p_, d.h.data(), dim_, &g_end,
                                          &endpoint_residual, &exact_evals_);
        ++verifier_evals_;
        rec.endpoint_residual = endpoint_residual;
        if (st != Status::Ok) {
            draft_trusted_ = false;
            reject(rec, kNotAvailable);
            run_fallback(rec);
            return;
        }

        const double ratio = endpoint_residual / std::max(d.residual, 1e-300);
        rec.correlation_ratio = ratio;
        update_correlation(ratio);
        rec.uncertainty = std::max(1.0, have_correlation_ ? correlation_ : 1.0) *
                          d.error_bound;
        rec.pre_accepted =
            d.residual <= accept_residual_ && rec.uncertainty <= accept_residual_;
        rec.gap = std::fabs(endpoint_residual - d.residual);

        if (endpoint_residual > divergence_cap_) {
            draft_trusted_ = false;
            reject(rec, ratio);
            run_fallback(rec);
            return;
        }

        const int64_t verifier_budget = remaining();
        const int64_t affordable_v64 =
            verifier_budget / (static_cast<int64_t>(ep_) + 1);
        const int32_t affordable_v = static_cast<int32_t>(std::min<int64_t>(
            affordable_v64, static_cast<int64_t>(cfg_.max_verify_passes)));
        if (affordable_v <= 0) {
            budget_hit_ = true;
            return;
        }

        const ExactOutcome v =
            exact_refine(p_, cfg_.verify_mode, cfg_.high_loop_evals, d.h.data(),
                         dim_, affordable_v, verify_target_, divergence_cap_,
                         verifier_budget);
        exact_evals_ += v.evaluations;
        verifier_evals_ += v.evaluations;
        ledger_.scratch_passes += v.passes;
        rec.verifier_passes = v.passes;
        rec.verifier_evaluations = static_cast<int32_t>(v.evaluations);
        rec.verifier_residual = v.residual;

        if (v.approved) {
            commit(v.h, v.residual, rec, v.passes);
            ++ledger_.committed_passes;
            ledger_.discarded_passes += v.passes - 1;
            ++accepted_;
            rec.accepted = true;
            rec.verifier_approved = true;
            adapt_accept();
            return;
        }

        ledger_.discarded_passes += v.passes;
        if (v.diverged) {
            diverged_ = true;
        }
        if (v.status == Status::NoDataBudget) {
            budget_hit_ = true;
        }
        reject(rec, ratio);
        if (!draft_trusted_ || v.diverged || v.status == Status::NoDataBudget ||
            horizon_ >= cfg_.max_draft_horizon || reject_streak_ >= 3) {
            run_fallback(rec);
        }
    }

    void run_rounds() {
        for (int32_t r = 0; r < cfg_.max_rounds; ++r) {
            if (committed_residual_ <= target_) {
                break;
            }
            if (remaining() < static_cast<int64_t>(ep_) + 1) {
                budget_hit_ = true;
                break;
            }
            RoundRecord rec;
            rec.round = r;
            rec.accept_residual_after = accept_residual_;
            if (draft_trusted_) {
                run_draft(rec);
            } else {
                run_fallback(rec);
            }
            rec.horizon_after = horizon_;
            rec.accept_residual_after = accept_residual_;
            rounds_.push_back(rec);
            if (committed_residual_ <= target_ || diverged_ || stalled_) {
                break;
            }
        }
    }

    void run_draft_disabled() {
        const ExactOutcome e =
            exact_refine(p_, cfg_.verify_mode, cfg_.high_loop_evals,
                         committed_.data(), dim_, cfg_.max_passes, target_,
                         divergence_cap_, budget_cap());
        exact_evals_ += e.evaluations;
        ledger_.scratch_passes += e.passes;
        if (e.approved) {
            RoundRecord rec;
            rec.round = 0;
            rec.verifier_passes = e.passes;
            rec.verifier_evaluations = static_cast<int32_t>(e.evaluations);
            rec.verifier_residual = e.residual;
            rec.accepted = true;
            rec.verifier_approved = true;
            commit(e.h, e.residual, rec, e.passes);
            ++ledger_.committed_passes;
            ledger_.discarded_passes += e.passes - 1;
            rounds_.push_back(rec);
            status_override_ = Status::OkDraftDisabled;
        } else {
            ledger_.discarded_passes += e.passes;
            if (e.diverged) {
                diverged_ = true;
            }
            if (e.status == Status::NoDataBudget) {
                budget_hit_ = true;
            }
            status_override_ = e.status == Status::Ok ? Status::NoDataMaxDepth
                                                      : e.status;
        }
    }

    void fill_result(Result & res) {
        res.h = committed_;
        res.rounds = rounds_;
        res.commit = ledger_;
        res.rolled_back = rolled_back_;

        Stats & s = res.stats;
        s.draft_evaluations = draft_evals_;
        s.exact_evaluations = exact_evals_;
        s.verifier_evaluations = verifier_evals_;
        s.baseline_evaluations = baseline_evaluations_;
        s.rounds = static_cast<int32_t>(rounds_.size());
        s.accepted_specs = accepted_;
        s.rejected_specs = rejected_;
        s.rollbacks = rollbacks_;
        s.exact_fallbacks = fallbacks_;
        s.draft_passes = draft_passes_;
        s.final_passes = final_passes_;
        s.horizon_increases = horizon_increases_;
        s.horizon_decreases = horizon_decreases_;
        s.mismatch_count = mismatch_;
        s.initial_residual = initial_residual_;
        s.final_residual = committed_residual_;
        s.best_residual = best_residual_;
        s.baseline_residual = baseline_residual_;
        s.correlation_estimate = have_correlation_ ? correlation_ : kNotAvailable;
        s.draft_trusted = draft_trusted_;
        s.modeled_cost = static_cast<double>(exact_evals_) +
                         cfg_.draft_eval_weight * static_cast<double>(draft_evals_);
        s.baseline_cost = static_cast<double>(baseline_evaluations_);
        s.speedup = baseline_evaluations_ > 0
                        ? s.baseline_cost / std::max(s.modeled_cost, 1e-12)
                        : 0.0;
        s.quality_ratio =
            std::isfinite(baseline_residual_) && baseline_residual_ > 0.0
                ? committed_residual_ / baseline_residual_
                : kNotAvailable;
        s.converged = committed_residual_ <= target_;

        Status status = Status::NoDataStalled;
        if (!cfg_.draft_enabled) {
            status = status_override_;
            s.speedup_claimed = false;
        } else if (s.converged) {
            bool quality_ok = false;
            if (baseline_evaluations_ > 0 && std::isfinite(baseline_residual_)) {
                const bool baseline_reached = baseline_residual_ <= target_;
                quality_ok =
                    committed_residual_ <= target_ * (1.0 + cfg_.quality_margin) &&
                    (baseline_reached ||
                     committed_residual_ <=
                         baseline_residual_ * (1.0 + cfg_.quality_margin));
            }
            s.speedup_claimed = baseline_evaluations_ > 0 &&
                                s.speedup >= cfg_.min_speedup && quality_ok;
            status = s.speedup_claimed ? Status::Ok : Status::OkNoSpeedup;
        } else if (diverged_) {
            status = Status::RedDiverged;
        } else if (budget_hit_) {
            status = Status::NoDataBudget;
        } else if (stalled_ || fallback_passes_ >= cfg_.max_passes) {
            status = Status::NoDataMaxDepth;
        } else {
            status = Status::NoDataStalled;
        }
        res.status = status;
    }

    void seal(Result & res) const { res.certificate_sha256 = certificate_sha256(res); }

    Problem p_;
    Config cfg_;
    int32_t dim_ = 0;
    const double * h0_ = nullptr;
    int32_t ep_ = 1;
    double target_ = 1e-6;
    double verify_target_ = 1e-6;
    double divergence_cap_ = 1e6;

    std::vector<double> committed_;
    double committed_residual_ = std::numeric_limits<double>::infinity();
    double initial_residual_ = std::numeric_limits<double>::infinity();
    double best_residual_ = std::numeric_limits<double>::infinity();

    int64_t draft_evals_ = 0;
    int64_t exact_evals_ = 0;
    int64_t verifier_evals_ = 0;
    int64_t baseline_evaluations_ = 0;
    double baseline_residual_ = kNotAvailable;
    bool baseline_reached_ = false;

    int32_t horizon_ = 1;
    double accept_residual_ = 1e-4;
    double correlation_ = kNotAvailable;
    bool have_correlation_ = false;
    bool draft_trusted_ = true;
    int32_t mismatch_ = 0;
    int32_t fallback_passes_ = 1;

    int32_t accepted_ = 0;
    int32_t rejected_ = 0;
    int32_t rollbacks_ = 0;
    int32_t fallbacks_ = 0;
    int32_t draft_passes_ = 0;
    int32_t final_passes_ = 0;
    int32_t horizon_increases_ = 0;
    int32_t horizon_decreases_ = 0;
    int32_t reject_streak_ = 0;

    bool rolled_back_ = false;
    bool diverged_ = false;
    bool budget_hit_ = false;
    bool stalled_ = false;
    Status status_override_ = Status::NoDataInvalidConfig;

    CommitLedger ledger_;
    std::vector<RoundRecord> rounds_;
};

} // namespace

// ---------------------------------------------------------------------------
// Public solvers
// ---------------------------------------------------------------------------

Result speculative_solve(const Problem & problem, const double * h0,
                         const Config & cfg) {
    Solver solver(problem, cfg, h0);
    return solver.run();
}

Result fixed_control(const Problem & problem, const double * h0,
                     const Config & cfg_in, VerifyMode mode) {
    Result res;
    Config cfg = cfg_in;
    cfg.draft_enabled = false;
    cfg.verify_mode = mode;
    res.config = cfg;

    if (!config_valid(cfg)) {
        res.status = Status::NoDataInvalidConfig;
        res.certificate_sha256 = certificate_sha256(res);
        return res;
    }
    if (problem.dim <= 0) {
        res.status = Status::NoDataEmpty;
        res.certificate_sha256 = certificate_sha256(res);
        return res;
    }
    if (problem.dim > kHardMaxDim) {
        res.status = Status::NoDataInvalidConfig;
        res.certificate_sha256 = certificate_sha256(res);
        return res;
    }
    if (problem.exact_eval == nullptr) {
        res.status = Status::NoDataInvalidModel;
        res.certificate_sha256 = certificate_sha256(res);
        return res;
    }
    if (h0 == nullptr) {
        res.status = Status::NoDataEmpty;
        res.certificate_sha256 = certificate_sha256(res);
        return res;
    }
    if (!all_finite(h0, problem.dim)) {
        res.status = Status::NoDataNonFinite;
        res.certificate_sha256 = certificate_sha256(res);
        return res;
    }

    std::vector<double> h(h0, h0 + problem.dim);
    std::vector<double> g;
    int64_t evaluations = 0;
    double initial = std::numeric_limits<double>::infinity();
    const Status st =
        exact_residual(problem, h.data(), problem.dim, &g, &initial, &evaluations);
    if (st != Status::Ok) {
        res.status = st;
        res.h = h;
        res.certificate_sha256 = certificate_sha256(res);
        return res;
    }
    const double cap = cfg.divergence_limit * std::max(1.0, initial);
    const ExactOutcome e = exact_refine(
        problem, mode, cfg.high_loop_evals, h.data(), problem.dim,
        effective_control_passes(cfg), cfg.tol, cap, -1);
    evaluations += e.evaluations;

    Stats & s = res.stats;
    s.exact_evaluations = evaluations;
    s.baseline_evaluations = evaluations;
    s.initial_residual = initial;
    s.final_residual = e.approved ? e.residual : e.best_residual;
    s.best_residual = e.best_residual;
    s.baseline_residual = s.final_residual;
    s.modeled_cost = static_cast<double>(evaluations);
    s.baseline_cost = static_cast<double>(evaluations);
    s.speedup = 1.0;
    s.converged = e.approved;
    s.rounds = 1;
    s.final_passes = e.passes;
    s.draft_trusted = false;

    res.h = e.approved ? e.h : e.best_h;
    res.commit.scratch_passes = e.passes;
    res.commit.committed_passes = e.approved ? 1 : 0;
    res.commit.discarded_passes = e.approved ? e.passes - 1 : e.passes;
    res.commit.final_pass_index = e.approved ? 0 : -1;

    if (e.approved) {
        res.status = Status::Ok;
    } else if (e.diverged) {
        res.status = Status::RedDiverged;
    } else if (e.status == Status::NoDataNonFinite ||
               e.status == Status::NoDataOperatorError ||
               e.status == Status::NoDataInvalidModel) {
        res.status = e.status;
    } else {
        res.status = Status::NoDataMaxDepth;
    }

    res.certificate_sha256 = certificate_sha256(res);
    return res;
}

} // namespace loop_spec_depth
} // namespace cyber_llama
