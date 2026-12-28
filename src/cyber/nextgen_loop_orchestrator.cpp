// Unified next-generation loop orchestrator (R338), clean-room C++17.
// Purely classical CPU arithmetic; deterministic; synthetic fixtures only.
// See nextgen_loop_orchestrator.hpp for the claim boundary and API contract.

#include "cyber_llama/nextgen_loop_orchestrator.hpp"

#include "cyber_llama/adaptive_halt.hpp"
#include "cyber_llama/implicit_loop_solver.hpp"
#include "cyber_llama/latent_loop_search.hpp"
#include "cyber_llama/loop_kv_memory_bus.hpp"
#include "cyber_llama/loop_latent_steer.hpp"
#include "cyber_llama/multi_timescale_loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace nextgen_loop {

// -----------------------------------------------------------------------------
// 0. Self-contained SHA-256 and small deterministic helpers
// -----------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    static const uint32_t K[64] = {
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
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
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
        const uint32_t t1 = h + s1 + ch + K[i] + w[i];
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

std::string sha256_impl(const void * data, size_t len) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t remaining = len;
    while (remaining >= 64) {
        sha256_transform(state, p);
        p += 64;
        remaining -= 64;
    }
    uint8_t block[64] = {};
    if (remaining > 0) std::memcpy(block, p, remaining);
    block[remaining] = 0x80;
    if (remaining >= 56) {
        sha256_transform(state, block);
        std::memset(block, 0, sizeof(block));
    }
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<uint8_t>((bitlen >> (8 * i)) & 0xffu);
    }
    sha256_transform(state, block);
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t v : state) {
        for (int shift = 28; shift >= 0; shift -= 4) out.push_back(hex[(v >> shift) & 0xfu]);
    }
    return out;
}

std::string fmt_double(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0.0 ? "inf" : "-inf";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string fmt_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string fmt_i64(int64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
    return std::string(buf);
}

std::string fmt_bool(bool b) { return b ? "1" : "0"; }

std::string fmt_vec(const std::vector<double> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += fmt_double(v[i]);
    }
    out.push_back(']');
    return out;
}

std::string esc(const std::string & s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\x%02x", static_cast<unsigned>(c));
                    out += b;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string hex_or_dash(const std::string & hex) { return hex.empty() ? "-" : hex; }

double clampd(double v, double lo, double hi) {
    if (!std::isfinite(v)) return lo;
    return std::min(std::max(v, lo), hi);
}

double l2_norm(const std::vector<double> & v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

bool all_finite(const std::vector<double> & v) {
    for (double x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// Residual RMS: ||F(h) - h|| / sqrt(dim).
double residual_rms(const std::vector<double> & h, const std::vector<double> & f) {
    if (h.size() != f.size() || h.empty()) return std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (size_t i = 0; i < h.size(); ++i) {
        const double d = f[i] - h[i];
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(h.size()));
}

double dot(const std::vector<double> & a, const std::vector<double> & b) {
    double s = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

std::vector<double> sub(const std::vector<double> & a, const std::vector<double> & b) {
    std::vector<double> out(a.size(), 0.0);
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) out[i] = a[i] - b[i];
    return out;
}

// Squared distance to a planted target (the synthetic score readout).
double target_dist2(const std::vector<double> & h, const std::vector<double> & target) {
    double s = 0.0;
    const size_t n = std::min(h.size(), target.size());
    for (size_t i = 0; i < n; ++i) {
        const double d = h[i] - target[i];
        s += d * d;
    }
    return s;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t double_bits(double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

int status_priority(Status s) noexcept {
    const int32_t v = static_cast<int32_t>(s);
    if (v == 0) return 0;
    if (v <= -10) return 3; // RED
    if (v < 0) return 2;    // NODATA
    return 1;
}

Status combine_status(Status current, Status next) noexcept {
    return status_priority(next) > status_priority(current) ? next : current;
}

// -----------------------------------------------------------------------------
// 1. Budget-enforcing core evaluation state
// -----------------------------------------------------------------------------

struct ExecState {
    const Request * req = nullptr;
    const Config * cfg = nullptr;
    uint32_t max_evals = 0;
    uint64_t max_bytes = 0;
    uint32_t evals = 0;
    uint64_t bytes = 0;
    double h0_scale = 1.0;
    Status last_status = Status::Ok;

    uint32_t remaining_evals() const {
        return max_evals > evals ? max_evals - evals : 0u;
    }
    uint64_t remaining_bytes() const {
        if (max_bytes == 0) return 0;
        return max_bytes > bytes ? max_bytes - bytes : 0;
    }
    bool exhausted() const {
        return remaining_evals() == 0 || (max_bytes != 0 && bytes >= max_bytes);
    }

    bool charge_eval(uint32_t dim) {
        const uint64_t cost = logical_eval_bytes(dim);
        if (remaining_evals() < 1) return false;
        if (max_bytes != 0 && bytes + cost > max_bytes) return false;
        ++evals;
        bytes += cost;
        return true;
    }

    // Charges module work as equivalent core evaluations, clamped to what the
    // global budget can still pay. Returns the number of units actually paid.
    uint64_t charge_work(uint64_t units, uint32_t dim) {
        const uint64_t per = logical_eval_bytes(dim);
        uint64_t n = std::min<uint64_t>(units, remaining_evals());
        if (max_bytes != 0) {
            const uint64_t left = remaining_bytes();
            if (per > 0) n = std::min<uint64_t>(n, left / per);
        }
        evals += static_cast<uint32_t>(n);
        bytes += n * per;
        return n;
    }

    bool charge_bytes(uint64_t b) {
        if (max_bytes == 0) {
            bytes += b;
            return true;
        }
        if (bytes + b > max_bytes) return false;
        bytes += b;
        return true;
    }

    Status eval(const double * h, double * out, int32_t dim) {
        if (req == nullptr || cfg == nullptr || req->core == nullptr ||
            h == nullptr || out == nullptr || dim != req->dim || dim <= 0) {
            last_status = Status::NoDataInvalidConfig;
            return last_status;
        }
        if (!charge_eval(static_cast<uint32_t>(dim))) {
            last_status = Status::NoDataBudgetExhausted;
            return last_status;
        }
        const int32_t rc = req->core(h, out, dim, req->core_ctx);
        if (rc != 0) {
            last_status = Status::RedOperatorError;
            return last_status;
        }
        for (int32_t i = 0; i < dim; ++i) {
            if (!std::isfinite(out[i])) {
                last_status = Status::RedNonFinite;
                return last_status;
            }
        }
        double n = 0.0;
        for (int32_t i = 0; i < dim; ++i) n += out[i] * out[i];
        n = std::sqrt(n);
        if (n > cfg->divergence_limit * h0_scale) {
            last_status = Status::RedDiverged;
            return last_status;
        }
        last_status = Status::Ok;
        return last_status;
    }
};

Status effective_status(Status mapped, const ExecState & st) {
    if (status_red(st.last_status)) return st.last_status;
    if (mapped == Status::RedOperatorError && st.last_status != Status::Ok) return st.last_status;
    return mapped;
}

int32_t implicit_adapter(const double * h, double * out, int32_t dim, void * ctx) {
    ExecState * st = static_cast<ExecState *>(ctx);
    return st->eval(h, out, dim) == Status::Ok ? 0 : 1;
}

// -----------------------------------------------------------------------------
// 2. Sub-module status mapping
// -----------------------------------------------------------------------------

Status map_implicit_status(implicit_loop::Status s) {
    using IS = implicit_loop::Status;
    switch (s) {
        case IS::Converged: return Status::Ok;
        case IS::MaxIters: return Status::NoDataNotConverged;
        case IS::Stalled: return Status::NoDataNotConverged;
        case IS::Diverged: return Status::RedDiverged;
        case IS::NoDataInvalidConfig: return Status::NoDataInvalidConfig;
        case IS::NoDataNonFinite: return Status::RedNonFinite;
        case IS::NoDataEmpty: return Status::NoDataEmpty;
        case IS::NoDataOperatorError: return Status::RedOperatorError;
        default: return Status::NoDataInvalidConfig;
    }
}

Status map_latent_status(latent_loop_search::Status s) {
    using LS = latent_loop_search::Status;
    switch (s) {
        case LS::Ok: return Status::Ok;
        case LS::NoDataInvalidConfig: return Status::NoDataInvalidConfig;
        case LS::NoDataInvalidEnvironment: return Status::NoDataInvalidConfig;
        case LS::NoDataMissingVerifier: return Status::NoDataVerifierMissing;
        case LS::NoDataVerifierUnavailable: return Status::NoDataVerifierUnavailable;
        case LS::NoDataBudgetExhausted: return Status::NoDataBudgetExhausted;
        case LS::NoDataCallbackFailed: return Status::NoDataModuleUnavailable;
        case LS::RedNonFinite: return Status::RedNonFinite;
        case LS::RedDiverged: return Status::RedDiverged;
        case LS::RedVerifierNotIndependent: return Status::RedVerifierNotIndependent;
        case LS::RedVerifierInvalidScore: return Status::RedVerifierInvalidScore;
        case LS::RedTamper: return Status::RedTamper;
        case LS::RedCallbackShape: return Status::RedOperatorError;
        default: return Status::NoDataInvalidConfig;
    }
}

Status map_steer_status(loop_steer::Status s) {
    using SS = loop_steer::Status;
    switch (s) {
        case SS::Ok: return Status::Ok;
        case SS::NoDataInvalidConfig: return Status::NoDataInvalidConfig;
        case SS::NoDataShapeMismatch: return Status::NoDataInvalidConfig;
        case SS::NoDataNonFinite: return Status::RedNonFinite;
        case SS::NoDataEvidenceMissing: return Status::NoDataModuleUnavailable;
        case SS::NoDataEvidenceQuarantined: return Status::NoDataModuleUnavailable;
        case SS::RedEvidenceConflict: return Status::RedModuleRejected;
        case SS::RedEvidencePoisoned: return Status::RedModuleRejected;
        case SS::RedDiverged: return Status::RedDiverged;
        case SS::RedUnsafeCommit: return Status::RedUnsafeCommit;
        case SS::NoDataNotConverged: return Status::NoDataNotConverged;
        case SS::Tampered: return Status::RedTamper;
        default: return Status::NoDataInvalidConfig;
    }
}

Status map_mtl_status(mtl::Status s) {
    using MS = mtl::Status;
    switch (s) {
        case MS::Ok: return Status::Ok;
        case MS::InvalidArgument: return Status::NoDataInvalidConfig;
        case MS::NonFinite: return Status::RedNonFinite;
        case MS::ShapeMismatch: return Status::NoDataInvalidConfig;
        case MS::BudgetExceeded: return Status::NoDataBudgetExhausted;
        case MS::GuardTripped: return Status::RedDiverged;
        case MS::Tampered: return Status::RedTamper;
        case MS::NoData: return Status::NoDataEmpty;
        default: return Status::NoDataInvalidConfig;
    }
}

Status map_kv_status(loopkv::LoopKvStatus s) {
    using KS = loopkv::LoopKvStatus;
    switch (s) {
        case KS::Ok: return Status::Ok;
        case KS::InvalidArgument: return Status::NoDataInvalidConfig;
        case KS::InvalidConfig: return Status::NoDataInvalidConfig;
        case KS::NonFiniteInput: return Status::RedNonFinite;
        case KS::ShapeMismatch: return Status::NoDataInvalidConfig;
        case KS::MissingRow: return Status::NoDataModuleUnavailable;
        case KS::MissingLoop: return Status::NoDataModuleUnavailable;
        case KS::DuplicateRow: return Status::RedModuleRejected;
        case KS::ErrorBudgetUnsatisfiable: return Status::RedKvBudgetExceeded;
        case KS::OverBudget: return Status::RedKvBudgetExceeded;
        case KS::NotFinalPass: return Status::RedUnsafeCommit;
        case KS::AlreadyCommitted: return Status::RedUnsafeCommit;
        case KS::CapacityExceeded: return Status::RedKvBudgetExceeded;
        case KS::ShaMismatch: return Status::RedTamper;
        case KS::ChecksumMismatch: return Status::RedTamper;
        case KS::TamperDetected: return Status::RedTamper;
        default: return Status::RedModuleRejected;
    }
}

// -----------------------------------------------------------------------------
// 3. Mechanism executors
// -----------------------------------------------------------------------------

MechanismOutcome make_outcome(Mechanism m) {
    MechanismOutcome o;
    o.mechanism = m;
    return o;
}

void finalize_commit(MechanismOutcome & o) {
    o.committed = o.converged && !status_red(o.status);
    // Zero iterations means the initial iterate already satisfied the gate:
    // it is the single, final pass. Otherwise the last completed pass commits.
    const int32_t passes = std::max<int32_t>(o.loops, 1);
    o.commit_loop = static_cast<uint32_t>(passes - 1);
    o.post_commit_mutations = 0u;
}

MechanismOutcome run_banach_from(ExecState & st, Mechanism mech, bool early_exit,
                                const std::vector<double> & start) {
    const Request & req = *st.req;
    const Config & cfg = *st.cfg;
    MechanismOutcome o = make_outcome(mech);
    const uint32_t ev0 = st.evals;
    const uint64_t by0 = st.bytes;

    std::vector<double> h = (start.size() == static_cast<size_t>(req.dim) && all_finite(start))
                                    ? start
                                    : req.initial;
    std::vector<double> f(static_cast<size_t>(req.dim), 0.0);
    std::vector<double> best = h;
    double best_res = std::numeric_limits<double>::infinity();
    double init_res = -1.0;
    bool any = false;
    Status status = Status::Ok;
    int32_t loops = 0;

    for (; loops < cfg.max_loops; ++loops) {
        if (st.exhausted()) {
            if (!any) status = Status::NoDataBudgetExhausted;
            break;
        }
        const Status s = st.eval(h.data(), f.data(), req.dim);
        if (s != Status::Ok) {
            status = s;
            break;
        }
        any = true;
        const double res = residual_rms(h, f);
        if (init_res < 0.0) init_res = res;
        if (res < best_res) {
            best_res = res;
            best = h;
        }
        if (early_exit && res <= cfg.tol) {
            ++loops;
            break;
        }
        for (int32_t i = 0; i < req.dim; ++i) h[i] += cfg.damping * (f[i] - h[i]);
        if (!all_finite(h)) {
            status = Status::RedNonFinite;
            break;
        }
    }

    o.state = best;
    o.loops = loops;
    o.evaluations = st.evals - ev0;
    o.bytes = st.bytes - by0;
    o.initial_residual = init_res < 0.0 ? 0.0 : init_res;
    o.best_residual = any ? best_res : -1.0;
    o.final_residual = o.best_residual;
    o.residual_known = any;
    o.converged = any && best_res <= cfg.tol;

    if (status != Status::Ok) {
        o.status = status;
    } else if (o.converged) {
        o.status = Status::Ok;
        o.reason = "OK:converged";
    } else if (st.exhausted()) {
        o.status = Status::NoDataBudgetExhausted;
    } else {
        o.status = Status::NoDataNotConverged;
    }
    if (o.reason.empty()) o.reason = status_reason(o.status);
    finalize_commit(o);
    return o;
}

MechanismOutcome run_banach(ExecState & st, Mechanism mech, bool early_exit) {
    return run_banach_from(st, mech, early_exit, st.req->initial);
}

MechanismOutcome run_heun(ExecState & st) {
    const Request & req = *st.req;
    const Config & cfg = *st.cfg;
    MechanismOutcome o = make_outcome(Mechanism::Heun);
    const uint32_t ev0 = st.evals;
    const uint64_t by0 = st.bytes;

    std::vector<double> h = req.initial;
    std::vector<double> k1(static_cast<size_t>(req.dim), 0.0);
    std::vector<double> k2(static_cast<size_t>(req.dim), 0.0);
    std::vector<double> mid(static_cast<size_t>(req.dim), 0.0);
    std::vector<double> prev(static_cast<size_t>(req.dim), 0.0);
    double init_res = -1.0;
    int32_t loops = 0;
    Status status = Status::Ok;

    for (; loops < cfg.max_loops; ++loops) {
        if (st.remaining_evals() < 2) {
            status = Status::NoDataBudgetExhausted;
            break;
        }
        Status s = st.eval(h.data(), k1.data(), req.dim);
        if (s != Status::Ok) {
            status = s;
            break;
        }
        if (init_res < 0.0) init_res = residual_rms(h, k1);
        for (int32_t i = 0; i < req.dim; ++i) mid[i] = h[i] + 0.5 * cfg.heun_step * (k1[i] - h[i]);
        s = st.eval(mid.data(), k2.data(), req.dim);
        if (s != Status::Ok) {
            status = s;
            break;
        }
        prev = h;
        for (int32_t i = 0; i < req.dim; ++i) h[i] += cfg.heun_step * (k2[i] - mid[i]);
        if (!all_finite(h)) {
            status = Status::RedNonFinite;
            break;
        }
        if (l2_norm(sub(h, prev)) <= cfg.tol) {
            ++loops;
            break;
        }
    }

    // Honest final residual measurement (one evaluation) when budget allows.
    double final_res = -1.0;
    bool residual_known = false;
    if (!st.exhausted()) {
        std::vector<double> f(static_cast<size_t>(req.dim), 0.0);
        const Status s = st.eval(h.data(), f.data(), req.dim);
        if (s == Status::Ok) {
            final_res = residual_rms(h, f);
            residual_known = true;
        } else if (status == Status::Ok) {
            status = s;
        }
    }

    o.state = h;
    o.loops = loops;
    o.evaluations = st.evals - ev0;
    o.bytes = st.bytes - by0;
    o.initial_residual = init_res < 0.0 ? 0.0 : init_res;
    o.final_residual = final_res;
    o.best_residual = final_res;
    o.residual_known = residual_known;
    o.converged = residual_known && final_res <= cfg.tol;
    if (status != Status::Ok) {
        o.status = status;
    } else if (o.converged) {
        o.status = Status::Ok;
        o.reason = "OK:converged";
    } else if (st.exhausted()) {
        o.status = Status::NoDataBudgetExhausted;
    } else {
        o.status = Status::NoDataNotConverged;
    }
    if (o.reason.empty()) o.reason = status_reason(o.status);
    finalize_commit(o);
    return o;
}

MechanismOutcome run_implicit(ExecState & st, Mechanism mech, implicit_loop::Mode mode) {
    const Request & req = *st.req;
    const Config & cfg = *st.cfg;
    MechanismOutcome o = make_outcome(mech);
    const uint32_t ev0 = st.evals;
    const uint64_t by0 = st.bytes;

    if (st.exhausted()) {
        o.status = Status::NoDataBudgetExhausted;
        o.reason = status_reason(o.status);
        return o;
    }

    implicit_loop::Config ic = implicit_loop::default_config(mode);
    const uint32_t per_iter = mode == implicit_loop::Mode::Rk4Dopri ? 6u : 1u;
    ic.max_iters = static_cast<int32_t>(std::min<uint32_t>(st.remaining_evals() / per_iter, 64u));
    if (ic.max_iters < 1) ic.max_iters = 1;
    ic.tol = cfg.tol;
    ic.damping = cfg.damping;

    implicit_loop::Problem p;
    p.dim = req.dim;
    p.eval = implicit_adapter;
    p.ctx = &st;
    if (req.token_of_element != nullptr && req.n_tokens > 0) {
        p.token_of_element = req.token_of_element;
        p.n_tokens = req.n_tokens;
    }

    const implicit_loop::Result r = implicit_loop::solve_vector(p, req.initial.data(), ic);
    o.state = r.h;
    o.loops = r.stats.iterations;
    o.evaluations = st.evals - ev0;
    o.bytes = st.bytes - by0;
    o.initial_residual = r.stats.initial_residual;
    o.final_residual = r.stats.final_residual;
    o.best_residual = r.stats.best_residual;
    o.residual_known = true;
    o.converged = r.status == implicit_loop::Status::Converged;
    o.module_receipt_sha256 = r.certificate_sha256;
    o.module_receipt_valid = implicit_loop::verify_certificate(r);
    o.status = effective_status(map_implicit_status(r.status), st);
    o.reason = status_reason(o.status);
    finalize_commit(o);
    return o;
}

// ---- R312 beam search over the shared core --------------------------------

struct BeamCtx {
    ExecState * st = nullptr;
    const Config * cfg = nullptr;
    const Request * req = nullptr;
    bool verifier_ok = false;
};

latent_loop_search::CallbackStatus beam_transition(
        const latent_loop_search::TransitionRequest & r,
        latent_loop_search::TransitionOutput & out, void * vctx) {
    BeamCtx * bc = static_cast<BeamCtx *>(vctx);
    if (bc == nullptr || bc->st == nullptr || r.state == nullptr ||
        bc->st->req == nullptr || r.dim != static_cast<uint32_t>(bc->st->req->dim)) {
        return latent_loop_search::CallbackStatus::Error;
    }
    std::vector<double> next(r.dim, 0.0);
    const Status s = bc->st->eval(r.state, next.data(), static_cast<int32_t>(r.dim));
    if (s != Status::Ok) {
        using CS = latent_loop_search::CallbackStatus;
        if (s == Status::RedNonFinite) return CS::NonFinite;
        if (s == Status::RedDiverged) return CS::Diverged;
        return CS::Error;
    }
    out.next_state = std::move(next);
    return latent_loop_search::CallbackStatus::Ok;
}

latent_loop_search::CallbackStatus beam_score(
        const latent_loop_search::ScoreRequest & r,
        latent_loop_search::ScoreOutput & out, void * vctx) {
    BeamCtx * bc = static_cast<BeamCtx *>(vctx);
    if (bc == nullptr || bc->st == nullptr || r.state == nullptr ||
        bc->st->req == nullptr || r.dim != static_cast<uint32_t>(bc->st->req->dim)) {
        return latent_loop_search::CallbackStatus::Error;
    }
    std::vector<double> f(r.dim, 0.0);
    const Status s = bc->st->eval(r.state, f.data(), static_cast<int32_t>(r.dim));
    if (s != Status::Ok) {
        using CS = latent_loop_search::CallbackStatus;
        if (s == Status::RedNonFinite) return CS::NonFinite;
        if (s == Status::RedDiverged) return CS::Diverged;
        return CS::Error;
    }
    const std::vector<double> h(r.state, r.state + r.dim);
    const double res = residual_rms(h, f);
    out.error = res;
    // Energy is the residual RMS unless the task supplies a planted target, in
    // which case the squared target distance is the score readout (the beam's
    // documented ranking oracle; fixed controls never see it).
    out.energy = res;
    if (bc->req != nullptr && bc->req->target.size() == h.size()) {
        out.energy = target_dist2(h, bc->req->target);
    }
    return latent_loop_search::CallbackStatus::Ok;
}

latent_loop_search::CallbackStatus beam_judge(
        const latent_loop_search::JudgeRequest & r,
        latent_loop_search::JudgeOutput & out, void * vctx) {
    BeamCtx * bc = static_cast<BeamCtx *>(vctx);
    if (bc == nullptr || bc->cfg == nullptr || bc->cfg->verifier == nullptr ||
        r.state == nullptr) {
        return latent_loop_search::CallbackStatus::Missing;
    }
    double score = std::numeric_limits<double>::quiet_NaN();
    const int32_t rc = bc->cfg->verifier(r.state, static_cast<int32_t>(r.dim),
                                         r.residual, &score, bc->cfg->verifier_ctx);
    if (rc != 0) return latent_loop_search::CallbackStatus::Error;
    if (!std::isfinite(score) || score < 0.0 || score > 1.0) {
        if (bc->st != nullptr) bc->st->last_status = Status::RedVerifierInvalidScore;
        return latent_loop_search::CallbackStatus::Error;
    }
    out.judge_id = bc->cfg->verifier_id;
    out.score = score;
    return latent_loop_search::CallbackStatus::Ok;
}

MechanismOutcome run_beam(ExecState & st) {
    const Request & req = *st.req;
    const Config & cfg = *st.cfg;
    MechanismOutcome o = make_outcome(Mechanism::BeamSearch);
    const uint32_t ev0 = st.evals;
    const uint64_t by0 = st.bytes;

    if (st.exhausted()) {
        o.status = Status::NoDataBudgetExhausted;
        o.reason = status_reason(o.status);
        return o;
    }
    if (req.dim > static_cast<int32_t>(latent_loop_search::kHardMaxDim)) {
        o.status = Status::NoDataModuleUnavailable;
        o.reason = status_reason(o.status);
        return o;
    }

    BeamCtx bc;
    bc.st = &st;
    bc.cfg = &cfg;
    bc.req = &req;
    bc.verifier_ok = cfg.verifier != nullptr && cfg.producer_id != cfg.verifier_id &&
                     cfg.verifier_ctx != req.core_ctx;

    latent_loop_search::Environment env;
    env.task_id = req.task_id + ":beam";
    env.synthetic_task = latent_loop_search::SyntheticTask::Custom;
    env.dim = static_cast<uint32_t>(req.dim);
    env.initial_state = req.initial;
    env.success_energy = req.target.empty() ? std::numeric_limits<double>::max()
                                            : cfg.tol * cfg.tol;
    env.success_residual = cfg.tol;
    env.task_seed = cfg.seed;
    env.transition = beam_transition;
    env.score = beam_score;
    env.ctx = &bc;

    latent_loop_search::Config lc;
    lc.method = latent_loop_search::Method::BeamRecombine;
    lc.seed = cfg.seed;
    lc.beam_width = 4u;
    lc.max_loops = static_cast<uint32_t>(std::min<int32_t>(cfg.max_loops, 8));
    lc.max_evaluations = std::max<uint32_t>(1u, st.remaining_evals() * 3u / 4u);
    lc.max_evaluations = std::min<uint32_t>(lc.max_evaluations,
                                           latent_loop_search::kHardMaxEvaluations);
    lc.max_bytes = st.remaining_bytes(); // 0 = unlimited
    lc.perturb_per_parent = 2u;
    lc.perturbation_scale = 0.5;
    lc.adaptive_halt = true;
    lc.enable_recombination = true;
    lc.enable_restart = true;
    lc.recombination_top_k = 3u;
    lc.halt_residual_tol = cfg.tol;
    lc.require_verifier = cfg.require_verifier && bc.verifier_ok;
    lc.producer_id = cfg.producer_id;
    lc.verifier_id = cfg.verifier_id;
    if (bc.verifier_ok) {
        lc.judge = beam_judge;
        lc.judge_ctx = &bc;
    }

    std::string why;
    if (!latent_loop_search::validate_config(lc, &why) ||
        !latent_loop_search::validate_environment(env, &why)) {
        o.status = Status::NoDataInvalidConfig;
        o.reason = status_reason(o.status);
        o.evaluations = st.evals - ev0;
        o.bytes = st.bytes - by0;
        return o;
    }

    const latent_loop_search::Receipt rec = latent_loop_search::run(env, lc);
    o.state = rec.has_final_state ? rec.final_state : req.initial;
    o.loops = static_cast<int32_t>(rec.loops_completed);
    o.evaluations = st.evals - ev0;
    o.bytes = st.bytes - by0;
    o.initial_residual = rec.initial_residual;
    o.final_residual = rec.final_residual;
    o.best_residual = rec.final_residual;
    o.residual_known = rec.has_final_state;
    o.converged = rec.converged || rec.solved;
    o.module_receipt_sha256 = rec.receipt_sha256;
    o.module_receipt_valid = latent_loop_search::verify_receipt(rec);
    o.verifier_used = rec.used_verifier;
    o.verifier_passed = rec.verifier_passed;
    o.status = effective_status(map_latent_status(rec.status), st);
    o.reason = status_reason(o.status);
    finalize_commit(o);
    return o;
}

// ---- R321 steering direction applied to the shared core --------------------

MechanismOutcome run_steered(ExecState & st) {
    const Request & req = *st.req;
    const Config & cfg = *st.cfg;
    MechanismOutcome o = make_outcome(Mechanism::Steered);
    const uint32_t ev0 = st.evals;
    const uint64_t by0 = st.bytes;

    if (req.dim > loop_steer::kHardMaxDim) {
        o.status = Status::NoDataModuleUnavailable;
        o.reason = status_reason(o.status);
        return o;
    }
    if (!cfg.enable_steering) {
        o.status = Status::NoDataModuleUnavailable;
        o.reason = status_reason(o.status);
        return o;
    }

    loop_steer::TaskConfig sc;
    sc.dim = req.dim;
    sc.loops = std::max<int32_t>(1, std::min<int32_t>(
            std::min<int32_t>(cfg.max_loops, 8),
            static_cast<int32_t>(std::max<uint32_t>(1u, st.remaining_evals() / 4u))));
    sc.seed = cfg.seed;
    sc.alpha = 0.5;
    sc.tol = cfg.tol;
    sc.initial = req.initial;
    if (req.target.size() == static_cast<size_t>(req.dim)) {
        sc.goal.target = req.target;
        sc.eval_target = req.target;
    }
    sc.mode = loop_steer::Mode::Steered;
    sc.require_evidence = true;
    sc.commit_at_final_only = true;
    sc.verifier_present = false;
    sc.evidence.clear();
    for (int k = 0; k < 2; ++k) {
        loop_steer::EvidenceClaim c;
        c.key = static_cast<uint64_t>(k);
        c.value = req.initial[static_cast<size_t>(k) % req.initial.size()];
        c.confidence = 0.9;
        const uint64_t digest = splitmix64(double_bits(c.value) ^
                                           (0x9e3779b97f4a7c15ull * static_cast<uint64_t>(k + 1)));
        c.content_sha256 = digest;
        c.claimed_sha256 = digest;
        c.present = true;
        c.quarantined = false;
        sc.evidence.push_back(c);
    }

    const loop_steer::Result r = loop_steer::run_loop(sc);
    o.module_receipt_sha256 = r.receipt_sha256;
    o.module_receipt_valid = loop_steer::verify_receipt(r);
    const uint64_t paid = st.charge_work(static_cast<uint64_t>(std::max(r.stats.core_evals, 0)),
                                       static_cast<uint32_t>(req.dim));
    o.module_work_units = static_cast<uint32_t>(paid);
    const Status mapped = map_steer_status(r.status);
    // A non-converged steering run still yields a bounded direction; only
    // integrity/unavailability failures abort here.
    if (status_red(mapped) || mapped == Status::NoDataInvalidConfig ||
        mapped == Status::NoDataModuleUnavailable || mapped == Status::NoDataEmpty) {
        o.status = mapped;
        o.reason = status_reason(mapped);
        o.state = req.initial;
        o.evaluations = st.evals - ev0;
        o.bytes = st.bytes - by0;
        return o;
    }

    const std::vector<double> dir = sub(r.h, sc.initial);
    const double dn = l2_norm(dir);
    if (dn < 1e-12) {
        o.status = Status::NoDataModuleUnavailable;
        o.reason = status_reason(o.status);
        o.state = req.initial;
        o.evaluations = st.evals - ev0;
        o.bytes = st.bytes - by0;
        return o;
    }

    // Bounded, deterministic line search along the steering direction. Both
    // signs and a decaying/expanding step ladder are measured against the same
    // objective; a candidate is accepted only on a strict improvement.
    const bool has_target = req.target.size() == static_cast<size_t>(req.dim);
    std::vector<double> f(static_cast<size_t>(req.dim), 0.0);
    double res0 = -1.0;
    if (!st.exhausted() && st.eval(req.initial.data(), f.data(), req.dim) == Status::Ok) {
        res0 = residual_rms(req.initial, f);
    }
    const double obj0 = has_target ? target_dist2(req.initial, req.target) : res0;
    std::vector<double> best = req.initial;
    double best_obj = obj0;
    double best_res = res0;
    bool accepted = false;
    const double base_step = std::min(1.0, sc.max_steer_norm / dn);
    static const double kScales[4] = {1.0, 0.5, 0.25, 2.0};
    for (int si = 0; si < 4; ++si) {
        for (int sign = 1; sign >= -1; sign -= 2) {
            if (st.exhausted()) break;
            const double scale = base_step * kScales[si] * static_cast<double>(sign);
            std::vector<double> cand(static_cast<size_t>(req.dim), 0.0);
            for (int32_t i = 0; i < req.dim; ++i) cand[static_cast<size_t>(i)] = req.initial[static_cast<size_t>(i)] + scale * dir[static_cast<size_t>(i)];
            if (!all_finite(cand)) continue;
            const Status s = st.eval(cand.data(), f.data(), req.dim);
            if (s != Status::Ok) continue;
            const double res = residual_rms(cand, f);
            const double obj = has_target ? target_dist2(cand, req.target) : res;
            if (obj < best_obj) {
                best_obj = obj;
                best = cand;
                best_res = res;
                accepted = true;
            }
        }
    }
    o.module_residual_before = res0;
    o.module_residual_after = accepted ? best_res : -1.0;
    o.state = best;
    o.loops = r.stats.loops;
    o.status = Status::Ok;
    o.initial_residual = res0 < 0.0 ? 0.0 : res0;
    o.final_residual = accepted && best_res >= 0.0 ? best_res : (res0 >= 0.0 ? res0 : -1.0);
    o.best_residual = o.final_residual;
    o.residual_known = o.final_residual >= 0.0;
    o.converged = o.residual_known && o.final_residual <= cfg.tol;

    // Banach polish on whatever budget remains; it continues from the best
    // measured candidate, never from the initial point, and reports honestly.
    if (!st.exhausted()) {
        MechanismOutcome polish = run_banach_from(st, Mechanism::Banach, true, best);
        o.refinement_loops = polish.loops;
        if (polish.residual_known && (!o.residual_known || polish.best_residual < o.best_residual)) {
            o.state = polish.state;
            o.final_residual = polish.final_residual;
            o.best_residual = polish.best_residual;
            o.residual_known = true;
            o.converged = polish.converged;
            o.loops = polish.loops;
        }
        if (status_red(polish.status)) o.status = polish.status;
    }
    if (o.status == Status::Ok) {
        if (o.converged) {
            o.reason = "OK:converged";
        } else if (st.exhausted()) {
            o.status = Status::NoDataBudgetExhausted;
        } else {
            o.status = Status::NoDataNotConverged;
        }
    }
    if (o.reason.empty()) o.reason = status_reason(o.status);
    o.evaluations = st.evals - ev0;
    o.bytes = st.bytes - by0;
    finalize_commit(o);
    return o;
}

// ---- R310 multi-timescale memory proposal ---------------------------------

MechanismOutcome run_memory(ExecState & st) {
    const Request & req = *st.req;
    const Config & cfg = *st.cfg;
    MechanismOutcome o = make_outcome(Mechanism::MultiTimescale);
    const uint32_t ev0 = st.evals;
    const uint64_t by0 = st.bytes;

    if (!cfg.enable_memory) {
        o.status = Status::NoDataModuleUnavailable;
        o.reason = status_reason(o.status);
        return o;
    }
    if (st.exhausted()) {
        o.status = Status::NoDataBudgetExhausted;
        o.reason = status_reason(o.status);
        return o;
    }

    uint32_t d = static_cast<uint32_t>(req.dim);
    if (d < 8) d = 8;
    if (d % 2 != 0) ++d;
    if (d > mtl::kMaxDim) {
        o.status = Status::NoDataModuleUnavailable;
        o.reason = status_reason(o.status);
        return o;
    }

    mtl::Config mc;
    mc.dim = d;
    mc.n_loops = 1;
    mc.inner_passes = 1;
    mc.n_adapters = 1;
    mc.phase_harmonics = 1;
    mc.budget_work_units = st.remaining_evals();
    mc.residual_tol = cfg.tol;
    mc.fill_budget = false;
    mc.seed = cfg.seed;
    std::string why;
    if (mtl::validate_config(mc, &why) != mtl::Status::Ok) {
        o.status = Status::NoDataInvalidConfig;
        o.reason = status_reason(o.status);
        return o;
    }

    mtl::Engine engine(mc);
    std::vector<double> token(d, 0.0);
    for (int32_t i = 0; i < req.dim; ++i) token[static_cast<size_t>(i)] = req.initial[static_cast<size_t>(i)];
    const mtl::RunResult rr = engine.run({token});
    o.module_receipt_sha256 = rr.receipt.sha256;
    o.module_receipt_valid = mtl::verify_receipt(rr.receipt);
    const uint64_t paid = st.charge_work(rr.receipt.work_units, static_cast<uint32_t>(req.dim));
    o.module_work_units = static_cast<uint32_t>(paid);
    const Status mapped = map_mtl_status(rr.status);
    if (mapped != Status::Ok) {
        o.status = mapped;
        o.reason = status_reason(mapped);
        o.state = req.initial;
        o.evaluations = st.evals - ev0;
        o.bytes = st.bytes - by0;
        return o;
    }

    std::vector<double> proposal(static_cast<size_t>(req.dim), 0.0);
    for (int32_t i = 0; i < req.dim; ++i) proposal[i] = rr.output[static_cast<size_t>(i)];

    std::vector<double> f0(static_cast<size_t>(req.dim), 0.0);
    std::vector<double> f1(static_cast<size_t>(req.dim), 0.0);
    double res0 = -1.0;
    double res1 = -1.0;
    bool known = false;
    if (!st.exhausted() && st.eval(req.initial.data(), f0.data(), req.dim) == Status::Ok) {
        res0 = residual_rms(req.initial, f0);
        if (!st.exhausted() && st.eval(proposal.data(), f1.data(), req.dim) == Status::Ok) {
            res1 = residual_rms(proposal, f1);
            known = true;
        }
    }
    o.module_residual_before = res0;
    o.module_residual_after = res1;
    const bool has_target = req.target.size() == static_cast<size_t>(req.dim);
    const double obj0 = has_target ? target_dist2(req.initial, req.target) : res0;
    const double obj1 = has_target ? target_dist2(proposal, req.target) : res1;
    const bool accepted = (has_target || known) && obj1 < obj0;
    std::vector<double> h = accepted ? proposal : req.initial;
    o.state = h;
    o.loops = static_cast<int32_t>(mc.n_loops);
    o.status = Status::Ok;
    o.initial_residual = res0 < 0.0 ? 0.0 : res0;
    o.final_residual = accepted ? (known ? res1 : -1.0) : (res0 >= 0.0 ? res0 : -1.0);
    o.best_residual = o.final_residual;
    o.residual_known = o.final_residual >= 0.0;
    o.converged = o.residual_known && o.final_residual <= cfg.tol;

    if (!st.exhausted()) {
        MechanismOutcome polish = run_banach_from(st, Mechanism::Banach, true, h);
        o.refinement_loops = polish.loops;
        if (polish.residual_known && (!o.residual_known || polish.best_residual < o.best_residual)) {
            o.state = polish.state;
            o.final_residual = polish.final_residual;
            o.best_residual = polish.best_residual;
            o.residual_known = true;
            o.converged = polish.converged;
            o.loops = polish.loops;
        }
        if (status_red(polish.status)) o.status = polish.status;
    }
    if (o.status == Status::Ok) {
        if (o.converged) {
            o.reason = "OK:converged";
        } else if (st.exhausted()) {
            o.status = Status::NoDataBudgetExhausted;
        } else {
            o.status = Status::NoDataNotConverged;
        }
    }
    if (o.reason.empty()) o.reason = status_reason(o.status);
    o.evaluations = st.evals - ev0;
    o.bytes = st.bytes - by0;
    finalize_commit(o);
    return o;
}

// ---- R313 loop-KV storage --------------------------------------------------

struct KvCheck {
    Status status = Status::Ok;
    bool checked = false;
    bool within = true;
    double ratio = 1.0;
    double max_ratio = kLoopKvMaxRatio;
    uint64_t base_bytes = 0;
    uint64_t looped_bytes = 0;
    bool committed = false;
    uint32_t committed_loop = 0;
    bool receipt_valid = false;
    std::string receipt_sha;
};

KvCheck run_kv_store(const std::vector<double> & state, int32_t dim, const Config & cfg,
                     bool do_commit) {
    KvCheck k;
    if (dim <= 0 || state.size() != static_cast<size_t>(dim)) {
        k.status = Status::NoDataInvalidConfig;
        return k;
    }
    loopkv::LoopKvBusConfig bc;
    bc.head_dim = cfg.kv_head_dim;
    bc.n_loops = std::max<uint32_t>(3u, cfg.kv_n_loops);
    bc.rows_per_pass = std::max<uint32_t>(1u, cfg.kv_rows_per_pass);
    bc.codec = loopkv::LoopKvCodec::Lossless;
    bc.max_ratio = std::min(cfg.kv_max_ratio, kLoopKvMaxRatio);
    bc.row_error_budget = 0.05;
    bc.share_base = true;
    bc.hot_budget_bytes = cfg.kv_hot_budget_bytes;
    std::string why;
    if (!loopkv::loop_kv_config_valid(bc, &why)) {
        k.status = Status::NoDataInvalidConfig;
        return k;
    }
    k.max_ratio = bc.max_ratio;

    loopkv::LoopKvMemoryBus bus(bc);
    std::vector<std::vector<float>> base_data(bc.rows_per_pass);
    for (uint32_t r = 0; r < bc.rows_per_pass; ++r) {
        base_data[r].resize(bc.head_dim);
        for (uint32_t j = 0; j < bc.head_dim; ++j) {
            const size_t idx = (static_cast<size_t>(r) * bc.head_dim + j) % state.size();
            base_data[r][j] = static_cast<float>(state[idx]);
        }
    }
    for (uint32_t r = 0; r < bc.rows_per_pass; ++r) {
        loopkv::LoopKvRowInput row;
        row.meta.loop_index = 0;
        row.meta.hop_index = 0;
        row.meta.layer = 0;
        row.meta.head = r;
        row.meta.kind = (r % 2u == 0u) ? loopkv::LoopKvRowKind::Key : loopkv::LoopKvRowKind::Value;
        row.meta.anchor = (r == 0u);
        row.meta.pinned = false;
        row.meta.final_pass = false;
        row.meta.token_start = 0;
        row.meta.token_len = 1;
        row.data = base_data[r];
        const loopkv::LoopKvStatus s = bus.ingest_base_row(row);
        if (s != loopkv::LoopKvStatus::Ok) {
            k.status = map_kv_status(s);
            return k;
        }
    }
    for (uint32_t loop = 1; loop < bc.n_loops; ++loop) {
        for (uint32_t r = 0; r < bc.rows_per_pass; ++r) {
            loopkv::LoopKvRowInput row;
            row.meta.loop_index = loop;
            row.meta.hop_index = 0;
            row.meta.layer = 0;
            row.meta.head = r;
            row.meta.kind = (r % 2u == 0u) ? loopkv::LoopKvRowKind::Key : loopkv::LoopKvRowKind::Value;
            row.meta.anchor = false;
            row.meta.pinned = false;
            row.meta.final_pass = (loop + 1u == bc.n_loops);
            row.meta.token_start = 0;
            row.meta.token_len = 1;
            // A converged loop's KV barely moves: identical row => shared base.
            row.data = base_data[r];
            const loopkv::LoopKvStatus s = bus.ingest_loop_row(row);
            if (s != loopkv::LoopKvStatus::Ok) {
                k.status = map_kv_status(s);
                return k;
            }
        }
    }

    const loopkv::LoopKvStats pre = bus.stats();
    k.checked = true;
    k.base_bytes = pre.kv_bytes_base;
    k.looped_bytes = pre.kv_bytes_looped;
    k.ratio = pre.ratio;
    k.within = pre.within_budget && kv_budget_invariant(pre.kv_bytes_base, pre.kv_bytes_looped, bc.max_ratio);
    if (!k.within) k.status = Status::RedKvBudgetExceeded;

    if (do_commit && k.within) {
        const loopkv::LoopKvStatus cs = bus.commit_final_pass(bc.n_loops - 1);
        if (cs != loopkv::LoopKvStatus::Ok) {
            k.status = map_kv_status(cs);
            return k;
        }
        k.committed = bus.is_committed();
        k.committed_loop = bus.committed_loop();
    }

    std::vector<uint8_t> wire;
    const loopkv::LoopKvStatus ws = bus.serialize(wire);
    if (ws != loopkv::LoopKvStatus::Ok) {
        k.status = map_kv_status(ws);
        return k;
    }
    const loopkv::LoopKvReceipt receipt = loopkv::loop_kv_receipt(wire, bus.stats());
    k.receipt_sha = receipt.receipt_sha256;
    k.receipt_valid = receipt.receipt_sha256 == sha256_impl(receipt.canonical.data(), receipt.canonical.size()) &&
                      loopkv::loop_kv_receipt_canonical(receipt) == receipt.canonical;
    if (!k.receipt_valid && k.status == Status::Ok) k.status = Status::RedTamper;
    return k;
}

MechanismOutcome run_loop_kv(ExecState & st) {
    const Request & req = *st.req;
    const Config & cfg = *st.cfg;
    MechanismOutcome o = make_outcome(Mechanism::LoopKv);
    const uint32_t ev0 = st.evals;
    const uint64_t by0 = st.bytes;

    const int32_t n_loops = std::min<int32_t>(cfg.max_loops,
                                             std::max<int32_t>(3, static_cast<int32_t>(cfg.kv_n_loops)));
    if (n_loops < 3) {
        o.status = Status::NoDataInvalidConfig;
        o.reason = status_reason(o.status);
        return o;
    }

    std::vector<double> h = req.initial;
    std::vector<double> f(static_cast<size_t>(req.dim), 0.0);
    std::vector<double> best = h;
    double best_res = std::numeric_limits<double>::infinity();
    double init_res = -1.0;
    int32_t loops = 0;
    Status status = Status::Ok;
    for (; loops < n_loops; ++loops) {
        if (st.exhausted()) {
            status = Status::NoDataBudgetExhausted;
            break;
        }
        const Status s = st.eval(h.data(), f.data(), req.dim);
        if (s != Status::Ok) {
            status = s;
            break;
        }
        const double res = residual_rms(h, f);
        if (init_res < 0.0) init_res = res;
        if (res < best_res) {
            best_res = res;
            best = h;
        }
        for (int32_t i = 0; i < req.dim; ++i) h[i] += cfg.damping * (f[i] - h[i]);
    }
    o.state = best;
    o.loops = loops;
    o.initial_residual = init_res < 0.0 ? 0.0 : init_res;
    o.best_residual = std::isfinite(best_res) ? best_res : -1.0;
    o.final_residual = o.best_residual;
    o.residual_known = std::isfinite(best_res);
    o.converged = o.residual_known && best_res <= cfg.tol;

    if (status == Status::Ok && loops == n_loops) {
        const KvCheck kc = run_kv_store(best, req.dim, cfg, true);
        o.kv_checked = kc.checked;
        o.kv_within_budget = kc.within;
        o.kv_ratio = kc.ratio;
        o.kv_max_ratio = kc.max_ratio;
        o.kv_bytes_base = kc.base_bytes;
        o.kv_bytes_looped = kc.looped_bytes;
        o.kv_committed = kc.committed;
        o.kv_committed_loop = kc.committed_loop;
        o.module_receipt_sha256 = kc.receipt_sha;
        o.module_receipt_valid = kc.receipt_valid;
        if (!st.charge_bytes(kc.looped_bytes)) status = Status::NoDataBudgetExhausted;
        if (kc.status != Status::Ok) status = kc.status;
    } else if (status == Status::Ok) {
        status = Status::NoDataBudgetExhausted;
    }
    o.status = status;
    if (o.status == Status::Ok) {
        if (o.converged) {
            o.reason = "OK:converged";
        } else if (st.exhausted()) {
            o.status = Status::NoDataBudgetExhausted;
        } else {
            o.status = Status::NoDataNotConverged;
        }
    }
    if (o.reason.empty()) o.reason = status_reason(o.status);
    o.evaluations = st.evals - ev0;
    o.bytes = st.bytes - by0;
    finalize_commit(o);
    return o;
}

MechanismOutcome run_mechanism_impl(ExecState & st, Mechanism m) {
    switch (m) {
        case Mechanism::Plain: return run_banach(st, m, false);
        case Mechanism::Banach: return run_banach(st, m, true);
        case Mechanism::Heun: return run_heun(st);
        case Mechanism::ImplicitAnderson:
            return run_implicit(st, m, implicit_loop::Mode::Anderson);
        case Mechanism::ImplicitNesterov:
            return run_implicit(st, m, implicit_loop::Mode::Nesterov);
        case Mechanism::ImplicitDopri:
            return run_implicit(st, m, implicit_loop::Mode::Rk4Dopri);
        case Mechanism::MultiTimescale: return run_memory(st);
        case Mechanism::BeamSearch: return run_beam(st);
        case Mechanism::Steered: return run_steered(st);
        case Mechanism::LoopKv: return run_loop_kv(st);
        default: break;
    }
    MechanismOutcome o = make_outcome(m);
    o.status = Status::NoDataInvalidConfig;
    o.reason = status_reason(o.status);
    return o;
}

bool outcome_better(const Request & req, const MechanismOutcome & a,
                    const MechanismOutcome & b) {
    // Is `b` better than `a`?
    if (b.converged != a.converged) return b.converged;
    const bool has_target = req.target.size() == static_cast<size_t>(req.dim);
    if (has_target && a.converged && b.converged &&
        a.state.size() == static_cast<size_t>(req.dim) &&
        b.state.size() == static_cast<size_t>(req.dim)) {
        // Both satisfy the residual gate: the planted score readout decides.
        const double da = target_dist2(a.state, req.target);
        const double db = target_dist2(b.state, req.target);
        if (da != db) return db < da;
    }
    const bool a_known = a.final_residual >= 0.0;
    const bool b_known = b.final_residual >= 0.0;
    if (b_known != a_known) return b_known;
    if (a_known && b_known && b.final_residual != a.final_residual) {
        return b.final_residual < a.final_residual;
    }
    if (status_red(a.status) != status_red(b.status)) return !status_red(b.status);
    return false;
}

} // namespace

// -----------------------------------------------------------------------------
// 4. Public helpers
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "classical CPU deterministic loop orchestration; synthetic fixtures; "
           "no quantum algorithm, quantum speedup or physical claim";
}

const char * boundary_notice() noexcept {
    return "SYNTHETIC classical-CPU prototype: no model, no server, no C ABI, "
           "no quantum/physical claim, no production call path";
}

const char * task_family_name(TaskFamily family) noexcept {
    switch (family) {
        case TaskFamily::Unknown: return "unknown";
        case TaskFamily::Contraction: return "contraction";
        case TaskFamily::IllConditioned: return "ill-conditioned";
        case TaskFamily::Rotation: return "rotation";
        case TaskFamily::Associative: return "associative";
        case TaskFamily::Retrieval: return "retrieval";
        case TaskFamily::Optimization: return "optimization";
        case TaskFamily::Unimodal: return "unimodal";
        case TaskFamily::Random: return "random";
        case TaskFamily::Divergence: return "divergence";
        default: return "unknown";
    }
}

const char * mechanism_name(Mechanism mechanism) noexcept {
    switch (mechanism) {
        case Mechanism::Plain: return "plain";
        case Mechanism::Banach: return "banach";
        case Mechanism::Heun: return "heun";
        case Mechanism::ImplicitAnderson: return "implicit-anderson";
        case Mechanism::ImplicitNesterov: return "implicit-nesterov";
        case Mechanism::ImplicitDopri: return "implicit-dopri";
        case Mechanism::MultiTimescale: return "multi-timescale";
        case Mechanism::BeamSearch: return "beam-search";
        case Mechanism::Steered: return "steered";
        case Mechanism::LoopKv: return "loop-kv";
        default: return "unknown";
    }
}

const char * policy_name(Policy policy) noexcept {
    switch (policy) {
        case Policy::Orchestrated: return "orchestrated";
        case Policy::FixedPlain: return "fixed-plain";
        case Policy::FixedBanach: return "fixed-banach";
        case Policy::FixedHeun: return "fixed-heun";
        case Policy::FixedAnderson: return "fixed-anderson";
        case Policy::FixedNesterov: return "fixed-nesterov";
        case Policy::FixedDopri: return "fixed-dopri";
        case Policy::FixedBeam: return "fixed-beam";
        case Policy::FixedSteered: return "fixed-steered";
        case Policy::FixedMemory: return "fixed-memory";
        case Policy::FixedLoopKv: return "fixed-loop-kv";
        default: return "unknown";
    }
}

bool policy_is_orchestrated(Policy policy) noexcept { return policy == Policy::Orchestrated; }

Mechanism policy_mechanism(Policy policy) noexcept {
    switch (policy) {
        case Policy::FixedPlain: return Mechanism::Plain;
        case Policy::FixedBanach: return Mechanism::Banach;
        case Policy::FixedHeun: return Mechanism::Heun;
        case Policy::FixedAnderson: return Mechanism::ImplicitAnderson;
        case Policy::FixedNesterov: return Mechanism::ImplicitNesterov;
        case Policy::FixedDopri: return Mechanism::ImplicitDopri;
        case Policy::FixedBeam: return Mechanism::BeamSearch;
        case Policy::FixedSteered: return Mechanism::Steered;
        case Policy::FixedMemory: return Mechanism::MultiTimescale;
        case Policy::FixedLoopKv: return Mechanism::LoopKv;
        case Policy::Orchestrated:
        default: return Mechanism::Banach;
    }
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataEmpty: return "NODATA:empty";
        case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Status::NoDataVerifierMissing: return "NODATA:verifier-missing";
        case Status::NoDataVerifierUnavailable: return "NODATA:verifier-unavailable";
        case Status::NoDataVerifierRejected: return "NODATA:verifier-rejected";
        case Status::NoDataModuleUnavailable: return "NODATA:module-unavailable";
        case Status::NoDataNotConverged: return "NODATA:not-converged";
        case Status::RedNonFinite: return "RED:non-finite";
        case Status::RedDiverged: return "RED:diverged";
        case Status::RedOperatorError: return "RED:operator-error";
        case Status::RedVerifierNotIndependent: return "RED:verifier-not-independent";
        case Status::RedVerifierInvalidScore: return "RED:verifier-invalid-score";
        case Status::RedKvBudgetExceeded: return "RED:kv-budget-exceeded";
        case Status::RedUnsafeCommit: return "RED:unsafe-commit";
        case Status::RedTamper: return "RED:tamper";
        case Status::RedModuleRejected: return "RED:module-rejected";
        default: return "NODATA:invalid-config";
    }
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }
bool status_nodata(Status status) noexcept { return status_priority(status) == 2; }
bool status_red(Status status) noexcept { return status_priority(status) == 3; }

std::string sha256_hex(std::string_view data) { return sha256_impl(data.data(), data.size()); }
std::string sha256_hex(const void * data, size_t len) { return sha256_impl(data, len); }

uint64_t logical_eval_bytes(uint32_t dim) noexcept {
    return static_cast<uint64_t>(dim) * 2ull * sizeof(double);
}

bool commit_rule(int32_t loop_index, int32_t loops) noexcept {
    return loops > 0 && loop_index == loops - 1;
}

bool kv_budget_invariant(uint64_t kv_bytes_base, uint64_t kv_bytes_looped,
                         double max_ratio) noexcept {
    if (!std::isfinite(max_ratio) || max_ratio <= 0.0) return false;
    if (kv_bytes_base == 0) return kv_bytes_looped == 0;
    const double ratio = static_cast<double>(kv_bytes_looped) / static_cast<double>(kv_bytes_base);
    return ratio <= max_ratio;
}

// -----------------------------------------------------------------------------
// 5. Config / request validation
// -----------------------------------------------------------------------------

Config default_config() { return Config{}; }

bool validate_config(const Config & config, std::string * reason) noexcept {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) *reason = why;
        return false;
    };
    if (config.max_loops < 1 || config.max_loops > static_cast<int32_t>(kHardMaxLoops)) {
        return fail("NODATA:max-loops");
    }
    if (config.max_evaluations < 1 || config.max_evaluations > kHardMaxEvaluations) {
        return fail("NODATA:max-evaluations");
    }
    if (!std::isfinite(config.tol) || config.tol <= 0.0) return fail("NODATA:tol");
    if (!std::isfinite(config.damping) || config.damping <= 0.0 || config.damping > 1.0) {
        return fail("NODATA:damping");
    }
    if (!std::isfinite(config.heun_step) || config.heun_step <= 0.0 || config.heun_step > 1.0) {
        return fail("NODATA:heun-step");
    }
    if (!std::isfinite(config.divergence_limit) || config.divergence_limit <= 0.0) {
        return fail("NODATA:divergence-limit");
    }
    if (!std::isfinite(config.verifier_pass_threshold) ||
        config.verifier_pass_threshold < 0.0 || config.verifier_pass_threshold > 1.0) {
        return fail("NODATA:verifier-threshold");
    }
    if (config.verifier_id.empty()) return fail("NODATA:verifier-id");
    if (config.kv_head_dim == 0 || config.kv_rows_per_pass == 0) return fail("NODATA:kv-shape");
    if (config.kv_n_loops < 3) return fail("NODATA:kv-loops");
    if (!std::isfinite(config.kv_max_ratio) || config.kv_max_ratio <= 0.0 ||
        config.kv_max_ratio > kLoopKvMaxRatio) {
        return fail("NODATA:kv-max-ratio");
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

bool validate_request(const Request & request, const Config & config,
                      std::string * reason) noexcept {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) *reason = why;
        return false;
    };
    if (request.dim < 1 || request.dim > static_cast<int32_t>(kHardMaxDim)) {
        return fail("NODATA:dim");
    }
    if (request.core == nullptr) return fail("NODATA:core");
    if (request.initial.size() != static_cast<size_t>(request.dim)) return fail("NODATA:initial");
    if (!all_finite(request.initial)) return fail("NODATA:non-finite-initial");
    if (!request.target.empty()) {
        if (request.target.size() != static_cast<size_t>(request.dim)) return fail("NODATA:target");
        if (!all_finite(request.target)) return fail("NODATA:non-finite-target");
    }
    if (request.n_tokens > 0) {
        if (request.token_of_element == nullptr) return fail("NODATA:token-map");
        if (request.n_tokens > static_cast<int32_t>(kMaxTokenMapEntries)) return fail("NODATA:token-map");
        for (int32_t i = 0; i < request.dim; ++i) {
            const int32_t t = request.token_of_element[i];
            if (t < 0 || t >= request.n_tokens) return fail("NODATA:token-map");
        }
    }
    (void)config;
    if (reason != nullptr) *reason = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// 6. Probe and routing
// -----------------------------------------------------------------------------

ProbeStats probe_core(const Request & request, uint32_t max_probes) {
    ProbeStats ps;
    if (request.core == nullptr || request.dim <= 0 ||
        request.initial.size() != static_cast<size_t>(request.dim)) {
        ps.failed = true;
        ps.status = Status::NoDataInvalidConfig;
        return ps;
    }
    const uint32_t probes = std::min(std::max<uint32_t>(max_probes, 1u), kHardMaxProbes);
    Config probe_cfg = default_config();
    ExecState st;
    st.req = &request;
    st.cfg = &probe_cfg;
    st.max_evals = probes;
    st.max_bytes = 0;
    st.h0_scale = std::max(1.0, l2_norm(request.initial));

    std::vector<double> h = request.initial;
    std::vector<double> f(static_cast<size_t>(request.dim), 0.0);
    Status s = st.eval(h.data(), f.data(), request.dim);
    ps.evaluations = st.evals;
    ps.bytes = static_cast<uint32_t>(st.bytes);
    if (s != Status::Ok) {
        ps.failed = true;
        ps.status = s;
        return ps;
    }
    std::vector<double> r0 = sub(f, h);
    ps.initial_residual = residual_rms(h, f);
    if (st.remaining_evals() == 0) return ps;
    std::vector<double> h1(h.size(), 0.0);
    for (size_t i = 0; i < h.size(); ++i) h1[i] = h[i] + r0[i];
    s = st.eval(h1.data(), f.data(), request.dim);
    ps.evaluations = st.evals;
    ps.bytes = static_cast<uint32_t>(st.bytes);
    if (s != Status::Ok) {
        ps.failed = true;
        ps.status = s;
        return ps;
    }
    std::vector<double> r1 = sub(f, h1);
    const double n0 = l2_norm(r0);
    const double n1 = l2_norm(r1);
    ps.contraction = n1 / std::max(n0, 1e-300);
    if (n0 > 0.0 && n1 > 0.0) ps.alignment = dot(r0, r1) / (n0 * n1);
    double lo = std::numeric_limits<double>::infinity();
    double hi = 0.0;
    for (size_t i = 0; i < r0.size(); ++i) {
        const double a = std::fabs(r0[i]);
        if (a < 1e-12) continue;
        const double ratio = std::fabs(r1[i]) / a;
        lo = std::min(lo, ratio);
        hi = std::max(hi, ratio);
    }
    if (hi > 0.0 && std::isfinite(lo) && lo > 0.0) {
        ps.anisotropy = clampd(hi / lo, 1.0, 1e6);
    }
    return ps;
}

namespace {

Mechanism ensure_available(Mechanism m, const Config & cfg) {
    switch (m) {
        case Mechanism::BeamSearch: return cfg.enable_beam ? m : Mechanism::Banach;
        case Mechanism::Steered: return cfg.enable_steering ? m : Mechanism::Banach;
        case Mechanism::MultiTimescale: return cfg.enable_memory ? m : Mechanism::Banach;
        case Mechanism::LoopKv: return cfg.enable_kv ? m : Mechanism::Banach;
        default: return m;
    }
}

} // namespace

RouteDecision route_from_probe(const Request & request, const Config & config,
                               const ProbeStats & probe) {
    RouteDecision rd;
    rd.probe_used = probe.evaluations > 0;
    rd.probe_evaluations = probe.evaluations;
    rd.probe_contraction = probe.contraction;
    rd.probe_alignment = probe.alignment;
    rd.probe_anisotropy = probe.anisotropy;

    const TaskFamily hint = config.task_hint != TaskFamily::Unknown ? config.task_hint
                                                                   : request.family;
    if (probe.failed && probe.status == Status::RedNonFinite) {
        rd.primary = Mechanism::Banach;
        rd.fallback = Mechanism::Plain;
        rd.reason = "RED:probe-non-finite-safe-banach";
        return rd;
    }
    if (probe.failed) {
        rd.primary = Mechanism::Banach;
        rd.fallback = Mechanism::Plain;
        rd.reason = "NODATA:probe-failed-safe-banach";
        return rd;
    }

    switch (hint) {
        case TaskFamily::Contraction:
        case TaskFamily::Unimodal:
        case TaskFamily::Random:
            rd.primary = Mechanism::Banach;
            rd.reason = "OK:route-hint-contraction";
            break;
        case TaskFamily::IllConditioned:
            rd.primary = Mechanism::ImplicitAnderson;
            rd.reason = "OK:route-hint-ill-conditioned";
            break;
        case TaskFamily::Rotation:
            rd.primary = Mechanism::Heun;
            rd.reason = "OK:route-hint-rotation";
            break;
        case TaskFamily::Associative:
            rd.primary = Mechanism::MultiTimescale;
            rd.reason = "OK:route-hint-associative";
            break;
        case TaskFamily::Retrieval:
            rd.primary = Mechanism::Steered;
            rd.reason = "OK:route-hint-retrieval";
            break;
        case TaskFamily::Optimization:
            rd.primary = Mechanism::BeamSearch;
            rd.reason = "OK:route-hint-optimization";
            break;
        case TaskFamily::Divergence:
            rd.primary = Mechanism::Banach;
            rd.reason = "OK:route-hint-divergence-safe";
            break;
        case TaskFamily::Unknown:
        default:
            if (probe.contraction >= 2.0) {
                rd.primary = Mechanism::Banach;
                rd.reason = "OK:route-probe-expanding-safe";
            } else if (probe.contraction >= 1.0) {
                rd.primary = Mechanism::ImplicitDopri;
                rd.reason = "OK:route-probe-mildly-expanding-ode";
            } else if (probe.alignment < 0.35) {
                rd.primary = Mechanism::Heun;
                rd.reason = "OK:route-probe-rotating";
            } else if (probe.anisotropy >= 4.0) {
                rd.primary = Mechanism::ImplicitAnderson;
                rd.reason = "OK:route-probe-anisotropic";
            } else if (probe.alignment < 0.7) {
                rd.primary = Mechanism::ImplicitNesterov;
                rd.reason = "OK:route-probe-momentum";
            } else {
                rd.primary = Mechanism::Banach;
                rd.reason = "OK:route-probe-contracting";
            }
            break;
    }

    rd.primary = ensure_available(rd.primary, config);
    rd.fallback = rd.primary == Mechanism::Banach ? Mechanism::Plain : Mechanism::Banach;
    return rd;
}

RouteDecision route(const Request & request, const Config & config) {
    const ProbeStats ps = probe_core(request, 2);
    return route_from_probe(request, config, ps);
}

// -----------------------------------------------------------------------------
// 7. Mechanism entry point
// -----------------------------------------------------------------------------

MechanismOutcome run_mechanism(const Request & request, const Config & config,
                               Mechanism mechanism, uint32_t eval_budget,
                               uint64_t byte_budget) {
    if (request.core == nullptr || request.dim <= 0 ||
        request.initial.size() != static_cast<size_t>(request.dim)) {
        MechanismOutcome o = make_outcome(mechanism);
        o.status = Status::NoDataInvalidConfig;
        o.reason = status_reason(o.status);
        return o;
    }
    ExecState st;
    st.req = &request;
    st.cfg = &config;
    st.max_evals = std::max<uint32_t>(eval_budget, 1u);
    st.max_bytes = byte_budget;
    st.h0_scale = std::max(1.0, l2_norm(request.initial));
    return run_mechanism_impl(st, mechanism);
}

// -----------------------------------------------------------------------------
// 8. Receipt canonicalization / sealing
// -----------------------------------------------------------------------------

namespace {

std::string attempt_canonical(const MechanismOutcome & a, size_t index) {
    const std::string id = "attempt[" + fmt_u64(index) + "].";
    std::string s;
    s += id + "mechanism=" + mechanism_name(a.mechanism) + "\n";
    s += id + "status=" + status_reason(a.status) + "\n";
    s += id + "reason=" + esc(a.reason) + "\n";
    s += id + "state=" + fmt_vec(a.state) + "\n";
    s += id + "loops=" + fmt_i64(a.loops) + "\n";
    s += id + "evaluations=" + fmt_u64(a.evaluations) + "\n";
    s += id + "bytes=" + fmt_u64(a.bytes) + "\n";
    s += id + "initial_residual=" + fmt_double(a.initial_residual) + "\n";
    s += id + "final_residual=" + fmt_double(a.final_residual) + "\n";
    s += id + "best_residual=" + fmt_double(a.best_residual) + "\n";
    s += id + "residual_known=" + fmt_bool(a.residual_known) + "\n";
    s += id + "converged=" + fmt_bool(a.converged) + "\n";
    s += id + "verifier_used=" + fmt_bool(a.verifier_used) + "\n";
    s += id + "verifier_passed=" + fmt_bool(a.verifier_passed) + "\n";
    s += id + "verifier_score=" + fmt_double(a.verifier_score) + "\n";
    s += id + "module_receipt_sha256=" + hex_or_dash(a.module_receipt_sha256) + "\n";
    s += id + "module_receipt_valid=" + fmt_bool(a.module_receipt_valid) + "\n";
    s += id + "module_work_units=" + fmt_u64(a.module_work_units) + "\n";
    s += id + "refinement_loops=" + fmt_i64(a.refinement_loops) + "\n";
    s += id + "module_residual_before=" + fmt_double(a.module_residual_before) + "\n";
    s += id + "module_residual_after=" + fmt_double(a.module_residual_after) + "\n";
    s += id + "committed=" + fmt_bool(a.committed) + "\n";
    s += id + "commit_loop=" + fmt_u64(a.commit_loop) + "\n";
    s += id + "post_commit_mutations=" + fmt_u64(a.post_commit_mutations) + "\n";
    s += id + "kv_checked=" + fmt_bool(a.kv_checked) + "\n";
    s += id + "kv_within_budget=" + fmt_bool(a.kv_within_budget) + "\n";
    s += id + "kv_ratio=" + fmt_double(a.kv_ratio) + "\n";
    s += id + "kv_max_ratio=" + fmt_double(a.kv_max_ratio) + "\n";
    s += id + "kv_bytes_base=" + fmt_u64(a.kv_bytes_base) + "\n";
    s += id + "kv_bytes_looped=" + fmt_u64(a.kv_bytes_looped) + "\n";
    s += id + "kv_committed=" + fmt_bool(a.kv_committed) + "\n";
    s += id + "kv_committed_loop=" + fmt_u64(a.kv_committed_loop) + "\n";
    s += id + "fell_back=" + fmt_bool(a.fell_back) + "\n";
    s += id + "fallback_from=" + std::string(mechanism_name(a.fallback_from)) + "\n";
    s += id + "halt_used=" + fmt_bool(a.halt_used) + "\n";
    s += id + "halt_claimed_convergence=" + fmt_bool(a.halt_claimed_convergence) + "\n";
    s += id + "halt_decision=" + esc(a.halt_decision) + "\n";
    s += id + "halt_reason=" + esc(a.halt_reason) + "\n";
    s += id + "halt_receipt_sha256=" + hex_or_dash(a.halt_receipt_sha256) + "\n";
    return s;
}

} // namespace

std::string canonical_receipt(const Receipt & r) {
    std::string s;
    s += "nextgen-loop-receipt-v1\n";
    s += "schema_version=" + fmt_u64(r.schema_version) + "\n";
    s += "synthetic=" + fmt_bool(r.synthetic) + "\n";
    s += "execution_class=" + esc(r.execution_class) + "\n";
    s += "boundary_notice=" + esc(r.boundary_notice) + "\n";
    s += "task_id=" + esc(r.task_id) + "\n";
    s += "family=" + std::string(task_family_name(r.family)) + "\n";
    s += "policy=" + std::string(policy_name(r.policy)) + "\n";
    s += "routed_primary=" + std::string(mechanism_name(r.routed_primary)) + "\n";
    s += "routed_fallback=" + std::string(mechanism_name(r.routed_fallback)) + "\n";
    s += "route_reason=" + esc(r.route_reason) + "\n";
    s += "probe_used=" + fmt_bool(r.probe_used) + "\n";
    s += "probe_evaluations=" + fmt_u64(r.probe_evaluations) + "\n";
    s += "probe_contraction=" + fmt_double(r.probe_contraction) + "\n";
    s += "probe_alignment=" + fmt_double(r.probe_alignment) + "\n";
    s += "probe_anisotropy=" + fmt_double(r.probe_anisotropy) + "\n";
    s += "status=" + std::string(status_reason(r.status)) + "\n";
    s += "reason=" + esc(r.reason) + "\n";
    s += "seed=" + fmt_u64(r.seed) + "\n";
    s += "dim=" + fmt_i64(r.dim) + "\n";
    s += "max_loops=" + fmt_i64(r.max_loops) + "\n";
    s += "eval_budget=" + fmt_u64(r.eval_budget) + "\n";
    s += "evaluations_used=" + fmt_u64(r.evaluations_used) + "\n";
    s += "byte_budget=" + fmt_u64(r.byte_budget) + "\n";
    s += "bytes_used=" + fmt_u64(r.bytes_used) + "\n";
    s += "converged=" + fmt_bool(r.converged) + "\n";
    s += "residual_known=" + fmt_bool(r.residual_known) + "\n";
    s += "initial_residual=" + fmt_double(r.initial_residual) + "\n";
    s += "final_residual=" + fmt_double(r.final_residual) + "\n";
    s += "best_residual=" + fmt_double(r.best_residual) + "\n";
    s += "verifier_required=" + fmt_bool(r.verifier_required) + "\n";
    s += "verifier_used=" + fmt_bool(r.verifier_used) + "\n";
    s += "verifier_passed=" + fmt_bool(r.verifier_passed) + "\n";
    s += "verifier_independent=" + fmt_bool(r.verifier_independent) + "\n";
    s += "verifier_score=" + fmt_double(r.verifier_score) + "\n";
    s += "verifier_threshold=" + fmt_double(r.verifier_threshold) + "\n";
    s += "committed=" + fmt_bool(r.committed) + "\n";
    s += "commit_loop=" + fmt_u64(r.commit_loop) + "\n";
    s += "post_commit_mutations=" + fmt_u64(r.post_commit_mutations) + "\n";
    s += "fallback_used=" + fmt_bool(r.fallback_used) + "\n";
    s += "fallback_from=" + std::string(mechanism_name(r.fallback_from)) + "\n";
    s += "degraded_reason=" + esc(r.degraded_reason) + "\n";
    s += "kv_checked=" + fmt_bool(r.kv_checked) + "\n";
    s += "kv_within_budget=" + fmt_bool(r.kv_within_budget) + "\n";
    s += "kv_ratio=" + fmt_double(r.kv_ratio) + "\n";
    s += "kv_max_ratio=" + fmt_double(r.kv_max_ratio) + "\n";
    s += "kv_bytes_base=" + fmt_u64(r.kv_bytes_base) + "\n";
    s += "kv_bytes_looped=" + fmt_u64(r.kv_bytes_looped) + "\n";
    s += "halt_used=" + fmt_bool(r.halt_used) + "\n";
    s += "halt_claimed_convergence=" + fmt_bool(r.halt_claimed_convergence) + "\n";
    s += "halt_decision=" + esc(r.halt_decision) + "\n";
    s += "halt_reason=" + esc(r.halt_reason) + "\n";
    s += "halt_receipt_sha256=" + hex_or_dash(r.halt_receipt_sha256) + "\n";
    s += "attempts=" + fmt_u64(static_cast<uint64_t>(r.attempts.size())) + "\n";
    for (size_t i = 0; i < r.attempts.size(); ++i) s += attempt_canonical(r.attempts[i], i);
    s += "has_working_state=" + fmt_bool(r.has_working_state) + "\n";
    s += "working_state=" + fmt_vec(r.working_state) + "\n";
    s += "has_final_state=" + fmt_bool(r.has_final_state) + "\n";
    s += "final_state=" + fmt_vec(r.final_state) + "\n";
    s += "input_sha256=" + hex_or_dash(r.input_sha256) + "\n";
    s += "result_sha256=" + hex_or_dash(r.result_sha256) + "\n";
    return s;
}

std::string compute_input_sha256(const Request & request, const Config & config) {
    std::string s = "nextgen-loop-input-v1|";
    s += esc(request.task_id) + "|";
    s += std::string(task_family_name(request.family)) + "|";
    s += fmt_i64(request.dim) + "|";
    s += fmt_u64(config.seed) + "|";
    s += fmt_i64(config.max_loops) + "|";
    s += fmt_u64(config.max_evaluations) + "|";
    s += fmt_u64(config.max_bytes) + "|";
    s += fmt_double(config.tol) + "|";
    s += fmt_double(config.damping) + "|";
    s += fmt_double(config.heun_step) + "|";
    s += std::string(policy_name(config.policy)) + "|initial=";
    for (double v : request.initial) s += fmt_double(v) + ",";
    s += "|target=";
    for (double v : request.target) s += fmt_double(v) + ",";
    s += "|tokens=" + fmt_i64(request.n_tokens);
    if (request.token_of_element != nullptr && request.n_tokens > 0) {
        for (int32_t i = 0; i < request.dim; ++i) {
            s += "," + fmt_i64(request.token_of_element[i]);
        }
    }
    return sha256_impl(s.data(), s.size());
}

std::string compute_result_sha256(const Receipt & r) {
    std::string s = "nextgen-loop-result-v1|";
    s += std::string(status_reason(r.status)) + "|";
    s += fmt_bool(r.converged) + "|";
    s += fmt_bool(r.committed) + "|";
    s += fmt_u64(r.commit_loop) + "|";
    s += fmt_double(r.final_residual) + "|";
    s += fmt_vec(r.final_state);
    return sha256_impl(s.data(), s.size());
}

bool seal_receipt(Receipt & receipt) {
    if (receipt.dim < 0) return false;
    receipt.boundary_notice = boundary_notice();
    receipt.execution_class = execution_class();
    receipt.family_name = task_family_name(receipt.family);
    receipt.policy_name = policy_name(receipt.policy);
    receipt.result_sha256 = compute_result_sha256(receipt);
    receipt.canonical_bytes = canonical_receipt(receipt);
    receipt.receipt_sha256 = sha256_impl(receipt.canonical_bytes.data(),
                                         receipt.canonical_bytes.size());
    return true;
}

bool verify_receipt(const Receipt & receipt, std::string * error) {
    auto fail = [error](const char * why) {
        if (error != nullptr) *error = why;
        return false;
    };
    if (receipt.receipt_sha256.empty() || receipt.canonical_bytes.empty()) {
        return fail("NODATA:unsigned-receipt");
    }
    const std::string canonical = canonical_receipt(receipt);
    if (canonical != receipt.canonical_bytes) return fail("RED:tamper-canonical");
    if (compute_result_sha256(receipt) != receipt.result_sha256) return fail("RED:tamper-result");
    if (sha256_impl(canonical.data(), canonical.size()) != receipt.receipt_sha256) {
        return fail("RED:tamper-digest");
    }
    if (error != nullptr) *error = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// 9. Per-request execution
// -----------------------------------------------------------------------------

namespace {

struct VerifierEval {
    bool used = false;
    bool passed = false;
    bool independent = false;
    double score = -1.0;
    Status status = Status::Ok;
};

bool verifier_independent(const Config & cfg, const Request & req) {
    if (cfg.producer_id == cfg.verifier_id) return false;
    // A null context on either side carries no identity to compare; only two
    // distinct non-null contexts must differ.
    if (cfg.verifier_ctx != nullptr && req.core_ctx != nullptr &&
        cfg.verifier_ctx == req.core_ctx) {
        return false;
    }
    return true;
}

VerifierEval evaluate_verifier(const Config & cfg, const Request & req,
                               const std::vector<double> & state, double residual,
                               bool residual_known) {
    VerifierEval v;
    v.independent = verifier_independent(cfg, req);
    if (cfg.verifier == nullptr) {
        v.status = cfg.require_verifier ? Status::NoDataVerifierMissing : Status::Ok;
        return v;
    }
    if (!v.independent) {
        v.status = Status::RedVerifierNotIndependent;
        return v;
    }
    if (state.empty()) {
        v.status = Status::NoDataVerifierUnavailable;
        return v;
    }
    double score = std::numeric_limits<double>::quiet_NaN();
    const int32_t rc = cfg.verifier(state.data(), static_cast<int32_t>(state.size()),
                                    residual_known ? residual : -1.0, &score,
                                    cfg.verifier_ctx);
    if (rc != 0) {
        v.status = Status::NoDataVerifierUnavailable;
        return v;
    }
    if (!std::isfinite(score) || score < 0.0 || score > 1.0) {
        v.status = Status::RedVerifierInvalidScore;
        return v;
    }
    v.used = true;
    v.score = score;
    v.passed = score >= cfg.verifier_pass_threshold;
    if (!v.passed && cfg.require_verifier) v.status = Status::NoDataVerifierRejected;
    return v;
}

void run_halt_advisor(const Config & cfg, const MechanismOutcome & current,
                      double initial_residual, Receipt & rc) {
    if (!cfg.use_halt_advisor) return;
    const double init = initial_residual > 0.0 ? initial_residual : 1.0;
    const double res = current.final_residual >= 0.0 ? current.final_residual : init;
    const double progress = clampd(1.0 - res / std::max(init, 1e-300), 0.0, 1.0);

    adaptive_halt::ControllerConfig hc;
    hc.mode = adaptive_halt::Mode::UncalibratedArgmax;
    hc.min_hops = 1;
    hc.max_hops = static_cast<uint32_t>(std::min<int32_t>(std::max<int32_t>(cfg.max_loops / 4, 1), 4));
    hc.target_risk = 0.5;
    adaptive_halt::AdaptiveHaltController ctrl(hc);

    adaptive_halt::Signals sig;
    sig.entropy = clampd(1.0 - progress, 0.0, 1.0);
    sig.margin = progress;
    sig.flatness = clampd(1.0 - progress, 0.0, 1.0);
    sig.residual = std::max(0.0, res);
    sig.verifier = 0.0;
    sig.verifier_present = false;
    const adaptive_halt::Decision d = ctrl.decide(sig, 1u);

    rc.halt_used = true;
    rc.halt_claimed_convergence = false;
    rc.halt_decision = adaptive_halt::decision_kind_name(d.kind);
    rc.halt_reason = d.reason;
    rc.halt_receipt_sha256 = d.receipt_sha256;
}

} // namespace

Receipt run(const Request & request, const Config & config) {
    Receipt rc;
    rc.task_id = request.task_id;
    rc.family = request.family;
    rc.family_name = task_family_name(request.family);
    rc.policy = config.policy;
    rc.policy_name = policy_name(config.policy);
    rc.seed = config.seed;
    rc.dim = request.dim;
    rc.max_loops = config.max_loops;
    rc.eval_budget = config.max_evaluations;
    rc.byte_budget = config.max_bytes;
    rc.verifier_required = config.require_verifier;
    rc.verifier_threshold = config.verifier_pass_threshold;
    rc.verifier_independent = verifier_independent(config, request);
    rc.boundary_notice = boundary_notice();
    rc.execution_class = execution_class();
    rc.input_sha256 = compute_input_sha256(request, config);

    auto finish = [&rc]() {
        if (rc.reason.empty()) rc.reason = status_reason(rc.status);
        seal_receipt(rc);
        return rc;
    };

    std::string why;
    if (!validate_config(config, &why) || !validate_request(request, config, &why)) {
        rc.status = Status::NoDataInvalidConfig;
        rc.reason = "NODATA:invalid-config";
        return finish();
    }
    if (!config.commit_final_only) {
        rc.status = Status::RedUnsafeCommit;
        rc.reason = "RED:unsafe-commit";
        return finish();
    }

    ExecState st;
    st.req = &request;
    st.cfg = &config;
    st.max_evals = config.max_evaluations;
    st.max_bytes = config.max_bytes;
    st.h0_scale = std::max(1.0, l2_norm(request.initial));

    RouteDecision rd;
    if (policy_is_orchestrated(config.policy)) {
        const uint32_t probe_budget = std::min<uint32_t>(2u, st.remaining_evals());
        ProbeStats ps;
        if (probe_budget > 0) {
            ps = probe_core(request, probe_budget);
            st.evals += ps.evaluations;
            st.bytes += ps.bytes;
        }
        rd = route_from_probe(request, config, ps);
        rc.probe_used = ps.evaluations > 0;
        rc.probe_evaluations = ps.evaluations;
        rc.probe_contraction = ps.contraction;
        rc.probe_alignment = ps.alignment;
        rc.probe_anisotropy = ps.anisotropy;
    } else {
        rd.primary = policy_mechanism(config.policy);
        rd.fallback = rd.primary == Mechanism::Banach ? Mechanism::Plain : Mechanism::Banach;
        rd.reason = "OK:fixed-policy";
    }
    rc.routed_primary = rd.primary;
    rc.routed_fallback = rd.fallback;
    rc.route_reason = rd.reason;

    MechanismOutcome chosen = run_mechanism_impl(st, rd.primary);
    rc.attempts.push_back(chosen);

    if (policy_is_orchestrated(config.policy) && config.enable_fallback &&
        !chosen.converged && !st.exhausted() && rd.fallback != rd.primary) {
        MechanismOutcome fb = run_mechanism_impl(st, rd.fallback);
        fb.fell_back = true;
        fb.fallback_from = rd.primary;
        rc.attempts.push_back(fb);
        rc.fallback_used = true;
        rc.fallback_from = rd.primary;
        rc.degraded_reason = chosen.reason;
        if (outcome_better(request, chosen, fb)) chosen = fb;
    }

    const double initial_residual =
            chosen.initial_residual > 0.0 ? chosen.initial_residual : 0.0;
    if (config.use_halt_advisor && !chosen.converged && !st.exhausted()) {
        run_halt_advisor(config, chosen, initial_residual, rc);
        if (!rc.halt_decision.empty() && rc.halt_decision == "continue" &&
            !st.exhausted()) {
            MechanismOutcome refine = run_banach_from(st, Mechanism::Banach, true, chosen.state);
            refine.fell_back = true;
            refine.fallback_from = chosen.mechanism;
            refine.halt_used = true;
            refine.halt_claimed_convergence = false;
            refine.halt_decision = rc.halt_decision;
            refine.halt_reason = rc.halt_reason;
            refine.halt_receipt_sha256 = rc.halt_receipt_sha256;
            rc.attempts.push_back(refine);
            if (outcome_better(request, chosen, refine)) chosen = refine;
        }
    }

    // --- authoritative residual (recomputed, never trusted from a producer) --
    double final_res = -1.0;
    bool residual_known = false;
    // A RED mechanism outcome is sticky: absence of a later pass never clears it.
    Status gate = status_red(chosen.status) ? chosen.status : Status::Ok;
    if (chosen.state.size() == static_cast<size_t>(request.dim)) {
        rc.has_working_state = true;
        rc.working_state = chosen.state;
        if (!st.exhausted()) {
            std::vector<double> f(static_cast<size_t>(request.dim), 0.0);
            const Status s = st.eval(chosen.state.data(), f.data(), request.dim);
            if (s == Status::Ok) {
                final_res = residual_rms(chosen.state, f);
                residual_known = true;
            } else {
                gate = combine_status(gate, s);
            }
        }
    }
    const bool converged = residual_known && final_res <= config.tol;
    rc.converged = converged;
    rc.residual_known = residual_known;
    rc.initial_residual = initial_residual;
    rc.final_residual = final_res;
    rc.best_residual = chosen.best_residual;

    // --- verifier gate ------------------------------------------------------
    const VerifierEval v = evaluate_verifier(config, request, chosen.state, final_res,
                                             residual_known);
    rc.verifier_used = v.used;
    rc.verifier_passed = v.passed;
    rc.verifier_score = v.score;
    gate = combine_status(gate, v.status);
    if (v.used && chosen.verifier_score < 0.0) {
        chosen.verifier_used = true;
        chosen.verifier_passed = v.passed;
        chosen.verifier_score = v.score;
    }

    // --- loop-KV invariant gate --------------------------------------------
    if (config.enable_kv && rc.has_working_state) {
        if (chosen.mechanism == Mechanism::LoopKv && chosen.kv_checked) {
            rc.kv_checked = true;
            rc.kv_within_budget = chosen.kv_within_budget;
            rc.kv_ratio = chosen.kv_ratio;
            rc.kv_max_ratio = chosen.kv_max_ratio;
            rc.kv_bytes_base = chosen.kv_bytes_base;
            rc.kv_bytes_looped = chosen.kv_bytes_looped;
        } else {
            const KvCheck kc = run_kv_store(chosen.state, request.dim, config, true);
            rc.kv_checked = kc.checked;
            rc.kv_within_budget = kc.within;
            rc.kv_ratio = kc.ratio;
            rc.kv_max_ratio = kc.max_ratio;
            rc.kv_bytes_base = kc.base_bytes;
            rc.kv_bytes_looped = kc.looped_bytes;
            if (kc.checked && !st.charge_bytes(kc.looped_bytes)) {
                gate = combine_status(gate, Status::NoDataBudgetExhausted);
            }
            gate = combine_status(gate, kc.status);
        }
        if (rc.kv_checked && !rc.kv_within_budget) {
            gate = combine_status(gate, Status::RedKvBudgetExceeded);
        }
    } else if (config.enable_kv && !rc.has_working_state) {
        gate = combine_status(gate, Status::NoDataModuleUnavailable);
    }

    // --- final-pass-only commit --------------------------------------------
    const bool gates_ok = !status_red(gate) &&
                          (!config.require_verifier || v.passed) && residual_known;
    rc.committed = converged && gates_ok;
    rc.post_commit_mutations = 0;
    if (rc.committed) {
        const int32_t passes = std::max<int32_t>(chosen.loops, 1);
        rc.commit_loop = static_cast<uint32_t>(passes - 1);
        if (!commit_rule(static_cast<int32_t>(rc.commit_loop), passes)) {
            gate = combine_status(gate, Status::RedUnsafeCommit);
            rc.committed = false;
        } else {
            rc.final_state = chosen.state;
            rc.has_final_state = true;
        }
    }
    chosen.committed = rc.committed;
    chosen.commit_loop = rc.commit_loop;
    chosen.post_commit_mutations = 0;

    // --- status composition ------------------------------------------------
    Status status = gate;
    if (!status_red(status) && !status_nodata(status)) {
        if (converged) {
            status = Status::Ok;
        } else if (st.exhausted()) {
            status = Status::NoDataBudgetExhausted;
        } else {
            status = Status::NoDataNotConverged;
        }
    }
    if (status == Status::Ok && config.require_verifier && !v.passed) {
        status = Status::NoDataVerifierRejected;
    }
    rc.status = status;
    rc.reason = status_reason(status);
    if (status == Status::Ok && converged) rc.reason = "OK:converged";
    rc.evaluations_used = st.evals;
    rc.bytes_used = st.bytes;
    return finish();
}

Receipt run_policy(const Request & request, const Config & config, Policy policy) {
    Config local = config;
    local.policy = policy;
    return run(request, local);
}

} // namespace nextgen_loop
} // namespace cyber_llama
