// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module adaptive_loop_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic adaptive per-token loop-depth / mode policy
// prototype (R358). See include/cyber_llama/adaptive_loop_policy.hpp.
//
// Classical CPU arithmetic only; no quantum algorithm or speedup claim, no
// randomness in the policy itself, no wall clock, no llama/ggml dependency.
// Test fixtures are SYNTHETIC and this prototype has no production call path.

#include "cyber_llama/adaptive_loop_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

namespace cyber_llama {
namespace adaptive_loop_policy {

namespace {

constexpr double kEps = 1e-12;

double clampd(double v, double lo, double hi) noexcept {
    if (!(v == v)) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

int32_t clampi(int32_t v, int32_t lo, int32_t hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

bool finite(double v) noexcept { return std::isfinite(v); }

bool in_unit(double v) noexcept { return finite(v) && v >= 0.0 && v <= 1.0; }

bool mode_allowed(const PolicyConfig & cfg, Mode mode) noexcept {
    switch (mode) {
        case Mode::Banach: return true;
        case Mode::Heun: return cfg.allow_heun;
        case Mode::Accelerated: return cfg.allow_accelerated;
        case Mode::Rk4Lite: return cfg.allow_rk4_lite;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Plan search over (mode, depth) for a bounded evaluation cost.
// ---------------------------------------------------------------------------

struct Plan {
    Mode mode = Mode::Banach;
    int32_t depth = 1;
    int32_t cost = 0;
    double gain = 0.0;
    double reference_residual = kNotAvailable; // oracle control only
};

// Proxy log-reduction per pass. Deliberately approximate; a proxy, not a
// model-quality measurement.
double mode_gain_proxy(Mode mode, const TokenFeatures & f) noexcept {
    const double osc = clampd(f.oscillation, 0.0, 1.0);
    const double con = clampd(f.contraction, 0.0, 1.0);
    switch (mode) {
        case Mode::Banach:
            return 1.0 - 0.6 * osc;
        case Mode::Heun:
            return (1.2 + 1.8 * osc) / 2.0;
        case Mode::Accelerated:
            return (1.3 - 0.4 * osc) *
                   clampd(1.0 - (con - 0.6) * 1.5, 0.4, 1.0);
        case Mode::Rk4Lite:
            return 3.6 + 0.4 * osc;
    }
    return 0.0;
}

// Best allowed (mode, depth) with cost <= cost_cap. Ties prefer the preferred
// mode (small deterministic bonus), then lower cost, then lower mode.
Plan plan_for_cost(const TokenFeatures & f, const PolicyConfig & cfg,
                   int32_t cost_cap, Mode preferred) noexcept {
    Plan best;
    double best_score = -1e300;
    if (cost_cap < 1) return best;
    const auto consider = [&](Mode mode) {
        const int32_t per = mode_core_evaluations(mode);
        const int32_t max_depth = std::min(cfg.max_depth, cost_cap / per);
        for (int32_t depth = 1; depth <= max_depth; ++depth) {
            const int32_t cost = depth * per;
            const double gain = static_cast<double>(depth) * mode_gain_proxy(mode, f);
            const double score = gain + (mode == preferred ? 0.05 : 0.0) -
                                 1e-6 * static_cast<double>(cost);
            if (score > best_score + kEps) {
                best_score = score;
                best.mode = mode;
                best.depth = depth;
                best.cost = cost;
                best.gain = gain;
            }
        }
    };
    // The selected mode is authoritative once it is affordable; below its
    // minimum cost (Heun 2, RK4 4) the cheapest safe mode is used instead.
    if (mode_allowed(cfg, preferred) && cost_cap >= mode_core_evaluations(preferred)) {
        consider(preferred);
    } else {
        for (int32_t mi = 1; mi <= 4; ++mi) {
            const Mode mode = static_cast<Mode>(mi);
            if (mode_allowed(cfg, mode)) consider(mode);
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Row state
// ---------------------------------------------------------------------------

struct RowState {
    TokenFeatures f{};
    Status status = Status::Ok;
    std::string reason = "OK:policy";
    bool fallback = false;
    bool red = false;
    bool nodata = false;
    bool allocated = false;
    bool hysteresis_adjusted = false;
    double need = 0.0;
    Mode desired_mode = Mode::Banach;
    int32_t desired_depth = 1;
    int32_t cap = 0;
    Plan plan{};
};

int32_t max_row_cap(const TokenFeatures & f, const PolicyConfig & cfg) noexcept {
    int64_t cap = static_cast<int64_t>(cfg.max_depth) * kMaxCoreEvaluationsPerStep;
    if (f.row_budget > 0) cap = std::min(cap, f.row_budget);
    if (f.row_byte_budget > 0 && cfg.bytes_per_eval > 0) {
        cap = std::min(cap, f.row_byte_budget / cfg.bytes_per_eval);
    }
    if (cap < 0) cap = 0;
    if (cap > static_cast<int64_t>(cfg.max_depth) * kMaxCoreEvaluationsPerStep) {
        cap = static_cast<int64_t>(cfg.max_depth) * kMaxCoreEvaluationsPerStep;
    }
    return static_cast<int32_t>(cap);
}

void apply_row_cap(RowState & r, const PolicyConfig & cfg) noexcept {
    int32_t cap = r.desired_depth * mode_core_evaluations(r.desired_mode);
    cap = std::min(cap, max_row_cap(r.f, cfg));
    r.cap = std::max(0, cap);
}

RowState prepare_row(const TokenFeatures & in, const PolicyConfig & cfg,
                     bool adaptive_mode, int32_t forced_mode) {
    RowState r;
    std::string reason;
    if (!features_valid(in, &reason)) {
        r.f = sanitize_features(in);
        r.status = (reason == "NODATA:non-finite") ? Status::NoDataNonFinite
                                                   : Status::NoDataInvalidConfig;
        r.reason = reason;
        r.fallback = true;
        r.nodata = true;
        r.desired_mode = Mode::Banach;
        r.desired_depth = 1;
        apply_row_cap(r, cfg);
        return r;
    }
    r.f = in;
    if (!r.f.verification_present) r.f.verification = 0.0;

    // Fail-closed RED guards. A RED row keeps its status and receives the safe
    // depth 1 / Banach fallback plan.
    if (r.f.residual > kHardMaxResidual || r.f.residual_decay > 1.05) {
        r.status = Status::RedDivergence;
        r.reason = status_reason(r.status);
        r.red = true;
        r.fallback = true;
    } else if (r.f.contraction > 1.0 && r.f.oscillation < 0.5 &&
               r.f.residual_decay >= 1.0) {
        r.status = Status::RedNonContractive;
        r.reason = status_reason(r.status);
        r.red = true;
        r.fallback = true;
    }

    if (r.fallback) {
        r.desired_mode = Mode::Banach;
        r.desired_depth = 1;
        apply_row_cap(r, cfg);
        return r;
    }

    r.need = need_score(r.f, cfg);
    const int64_t cost_cap =
            static_cast<int64_t>(cfg.max_depth) * kMaxCoreEvaluationsPerStep;
    r.desired_mode = adaptive_mode
                             ? choose_mode(r.f, cfg, r.need, cost_cap)
                             : mode_from_looped_transformer(forced_mode);
    r.desired_depth = choose_depth(r.f, cfg, r.need, &r.hysteresis_adjusted);
    apply_row_cap(r, cfg);
    return r;
}

// ---------------------------------------------------------------------------
// Budget allocation
// ---------------------------------------------------------------------------

void allocate_rows(std::vector<RowState> & rows, const PolicyConfig & cfg) {
    int64_t rem_evals = cfg.eval_budget;
    int64_t rem_bytes = cfg.byte_budget;
    const int64_t bpe = cfg.bytes_per_eval;

    // Phase 1: one baseline evaluation per row, in row order, while budgets and
    // per-row caps allow it.
    for (RowState & r : rows) {
        if (r.cap < 1) {
            if (r.status == Status::Ok) {
                r.status = Status::NoDataRowBudgetExhausted;
                r.reason = status_reason(r.status);
            }
            r.nodata = true;
            continue;
        }
        if (rem_evals < 1 || rem_bytes < bpe) {
            if (r.status == Status::Ok) {
                r.status = Status::NoDataBudgetExhausted;
                r.reason = status_reason(r.status);
            }
            r.nodata = true;
            continue;
        }
        r.plan = plan_for_cost(r.f, cfg, 1, r.desired_mode);
        if (r.plan.cost < 1) r.plan.cost = 1;
        rem_evals -= r.plan.cost;
        rem_bytes -= static_cast<int64_t>(r.plan.cost) * bpe;
        r.allocated = true;
    }

    // Phase 2: deterministic greedy allocation by predicted absolute residual
    // improvement per evaluation. Rows with an OK status and an allocation
    // compete; ties break on urgency then row index.
    const auto proxy_residual = [&cfg](const RowState & r, const Plan & p) {
        if (!finite(r.f.residual)) return -p.gain;
        const double q = clampd(r.f.residual_decay, 1e-9, 1e6);
        const double v = r.f.residual * std::pow(q, p.gain);
        return finite(v) ? v : -p.gain;
    };

    int64_t steps = 0;
    const int64_t max_steps = cfg.eval_budget + static_cast<int64_t>(rows.size());
    while (rem_evals >= 1 && rem_bytes >= bpe && steps < max_steps) {
        ++steps;
        int32_t pick = -1;
        Plan pick_plan;
        double pick_marginal = 0.0;
        double pick_need = -1.0;
        for (int32_t i = 0; i < static_cast<int32_t>(rows.size()); ++i) {
            RowState & r = rows[static_cast<size_t>(i)];
            if (!r.allocated || r.nodata || r.red) continue;
            if (r.plan.cost >= r.cap) continue;
            Plan next;
            for (int32_t c = r.plan.cost + 1; c <= r.cap; ++c) {
                const Plan p = plan_for_cost(r.f, cfg, c, r.desired_mode);
                if (p.gain > r.plan.gain + kEps) {
                    next = p;
                    break;
                }
            }
            if (next.cost <= r.plan.cost) continue;
            const double marginal =
                    proxy_residual(r, r.plan) - proxy_residual(r, next);
            if (marginal > pick_marginal + kEps ||
                (std::fabs(marginal - pick_marginal) <= kEps && r.need > pick_need + kEps)) {
                pick_marginal = marginal;
                pick_need = r.need;
                pick = i;
                pick_plan = next;
            }
        }
        if (pick < 0) break;
        RowState & r = rows[static_cast<size_t>(pick)];
        const int32_t delta = pick_plan.cost - r.plan.cost;
        if (delta < 1) break;
        if (rem_evals < delta || rem_bytes < static_cast<int64_t>(delta) * bpe) break;
        rem_evals -= delta;
        rem_bytes -= static_cast<int64_t>(delta) * bpe;
        r.plan = pick_plan;
    }
}

TokenDecision to_decision(const RowState & r, int32_t row, const PolicyConfig & cfg) {
    TokenDecision d;
    d.row = row;
    d.status = r.status;
    d.reason = status_ok(r.status) ? "OK:policy" : r.reason;
    d.mode = r.plan.mode;
    d.looped_transformer_mode = mode_to_looped_transformer(d.mode);
    d.depth = r.plan.depth;
    d.core_evaluations = r.allocated ? r.plan.cost : 0;
    d.bytes = static_cast<int64_t>(d.core_evaluations) * cfg.bytes_per_eval;
    d.prior_depth = r.f.prior_loops;
    d.prior_mode = r.f.prior_mode;
    d.need = r.need;
    d.predicted_gain = r.allocated ? r.plan.gain : 0.0;
    if (r.allocated && finite(r.f.residual)) {
        const double q = clampd(r.f.residual_decay, 1e-9, 1e6);
        const double v = r.f.residual * std::pow(q, r.plan.gain);
        d.predicted_residual = finite(v) ? v : kNotAvailable;
    }
    d.hysteresis_adjusted = r.hysteresis_adjusted;
    d.fallback = r.fallback;
    d.oscillatory = r.f.oscillation >= 0.5;
    d.allocated = r.allocated;
    d.row_budget = r.f.row_budget;
    d.row_byte_budget = r.f.row_byte_budget;
    return d;
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, self-contained)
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

uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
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
        const uint32_t s0 =
                rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 =
                rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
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
            const uint8_t byte =
                    static_cast<uint8_t>((state[i] >> (24 - 8 * j)) & 0xffu);
            out[static_cast<size_t>(i * 8 + j * 2)] = hex[byte >> 4];
            out[static_cast<size_t>(i * 8 + j * 2 + 1)] = hex[byte & 0x0fu];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Canonical JSON
// ---------------------------------------------------------------------------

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

std::string j_int(int64_t v) { return std::to_string(v); }

void append_kv(std::string & out, bool & first, const char * key,
               const std::string & val) {
    if (!first) out += ',';
    first = false;
    out += '"';
    out += key;
    out += "\":";
    out += val;
}

std::string int_array(const std::vector<int32_t> & values, size_t n) {
    std::string out = "[";
    for (size_t i = 0; i < n; ++i) {
        if (i != 0) out += ',';
        out += (i < values.size()) ? std::to_string(values[i]) : std::string("0");
    }
    out += ']';
    return out;
}

std::string config_json(const PolicyConfig & cfg) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "min_depth", j_int(cfg.min_depth));
    append_kv(o, f, "max_depth", j_int(cfg.max_depth));
    append_kv(o, f, "eval_budget", j_int(cfg.eval_budget));
    append_kv(o, f, "byte_budget", j_int(cfg.byte_budget));
    append_kv(o, f, "bytes_per_eval", j_int(cfg.bytes_per_eval));
    append_kv(o, f, "target_residual", j_num(cfg.target_residual));
    append_kv(o, f, "hysteresis_increase", j_num(cfg.hysteresis_increase));
    append_kv(o, f, "hysteresis_decrease", j_num(cfg.hysteresis_decrease));
    append_kv(o, f, "fixed_depth", j_int(cfg.fixed_depth));
    append_kv(o, f, "fixed_mode", j_int(cfg.fixed_mode));
    append_kv(o, f, "random_seed", j_int(static_cast<int64_t>(cfg.random_seed)));
    append_kv(o, f, "allow_heun", j_bool(cfg.allow_heun));
    append_kv(o, f, "allow_accelerated", j_bool(cfg.allow_accelerated));
    append_kv(o, f, "allow_rk4_lite", j_bool(cfg.allow_rk4_lite));
    append_kv(o, f, "prefer_rk4_on_uncertain", j_bool(cfg.prefer_rk4_on_uncertain));
    o += '}';
    return o;
}

std::string row_json(const TokenDecision & d) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "row", j_int(d.row));
    append_kv(o, f, "status", j_str(status_reason(d.status)));
    append_kv(o, f, "status_code", j_int(static_cast<int32_t>(d.status)));
    append_kv(o, f, "reason", j_str(d.reason));
    append_kv(o, f, "mode", j_int(static_cast<int32_t>(d.mode)));
    append_kv(o, f, "mode_name", j_str(mode_name(d.mode)));
    append_kv(o, f, "looped_transformer_mode", j_int(d.looped_transformer_mode));
    append_kv(o, f, "depth", j_int(d.depth));
    append_kv(o, f, "core_evaluations", j_int(d.core_evaluations));
    append_kv(o, f, "bytes", j_int(d.bytes));
    append_kv(o, f, "prior_depth", j_int(d.prior_depth));
    append_kv(o, f, "prior_mode", j_int(d.prior_mode));
    append_kv(o, f, "need", j_num(d.need));
    append_kv(o, f, "predicted_gain", j_num(d.predicted_gain));
    append_kv(o, f, "predicted_residual", j_num(d.predicted_residual));
    append_kv(o, f, "hysteresis_adjusted", j_bool(d.hysteresis_adjusted));
    append_kv(o, f, "fallback", j_bool(d.fallback));
    append_kv(o, f, "oscillatory", j_bool(d.oscillatory));
    append_kv(o, f, "allocated", j_bool(d.allocated));
    append_kv(o, f, "row_budget", j_int(d.row_budget));
    append_kv(o, f, "row_byte_budget", j_int(d.row_byte_budget));
    o += '}';
    return o;
}

BatchDecision make_batch(int32_t n_rows, const PolicyConfig & cfg) {
    BatchDecision out;
    out.config = cfg;
    out.evidence_label = cfg.evidence_label;
    out.eval_budget = cfg.eval_budget;
    out.byte_budget = cfg.byte_budget;
    out.rows_total = n_rows;
    out.depth_histogram.assign(static_cast<size_t>(kMaxDepth) + 1u, 0);
    out.mode_histogram.assign(5u, 0);
    return out;
}

void aggregate(BatchDecision & out) {
    const Status input_status = out.status;
    const std::string input_reason = out.reason;
    out.rows_total = static_cast<int32_t>(out.rows.size());
    out.rows_ok = 0;
    out.rows_fallback = 0;
    out.rows_red = 0;
    out.rows_nodata = 0;
    out.evaluations_used = 0;
    out.bytes_used = 0;
    out.depth_histogram.assign(static_cast<size_t>(kMaxDepth) + 1u, 0);
    out.mode_histogram.assign(5u, 0);
    double depth_sum = 0.0;
    int32_t depth_count = 0;
    double pred_sum = 0.0;
    int32_t pred_count = 0;
    int32_t max_depth = 0;
    bool budgets_ok = true;

    for (const TokenDecision & d : out.rows) {
        if (status_ok(d.status)) ++out.rows_ok;
        if (d.fallback) ++out.rows_fallback;
        if (status_is_red(d.status)) ++out.rows_red;
        if (status_is_nodata(d.status)) ++out.rows_nodata;
        out.evaluations_used += d.core_evaluations;
        out.bytes_used += d.bytes;
        if (d.depth >= 0 && d.depth <= kMaxDepth) {
            out.depth_histogram[static_cast<size_t>(d.depth)] += 1;
        }
        if (d.looped_transformer_mode >= 0 && d.looped_transformer_mode <= 4) {
            out.mode_histogram[static_cast<size_t>(d.looped_transformer_mode)] += 1;
        }
        if (d.allocated) {
            depth_sum += static_cast<double>(d.depth);
            ++depth_count;
            max_depth = std::max(max_depth, d.depth);
        }
        if (finite(d.predicted_residual)) {
            pred_sum += d.predicted_residual;
            ++pred_count;
        }
        if (d.row_budget > 0 && static_cast<int64_t>(d.core_evaluations) > d.row_budget) {
            budgets_ok = false;
        }
        if (d.row_byte_budget > 0 && d.bytes > d.row_byte_budget) budgets_ok = false;
    }

    out.mean_depth = depth_count > 0 ? depth_sum / static_cast<double>(depth_count) : 0.0;
    out.max_depth = max_depth;
    out.mean_predicted_residual =
            pred_count > 0 ? pred_sum / static_cast<double>(pred_count) : kNotAvailable;

    out.evaluations_remaining =
            std::max<int64_t>(0, out.eval_budget - out.evaluations_used);
    out.bytes_remaining = std::max<int64_t>(0, out.byte_budget - out.bytes_used);
    out.budget_respected = budgets_ok && out.evaluations_used <= out.eval_budget &&
                           out.bytes_used <= out.byte_budget &&
                           out.evaluations_used >= 0 && out.bytes_used >= 0;

    // Most severe row status wins; the first offending row is named.
    Status worst = Status::Ok;
    int32_t worst_row = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(out.rows.size()); ++i) {
        const Status s = out.rows[static_cast<size_t>(i)].status;
        if (status_is_red(s)) {
            worst = s;
            worst_row = i;
            break;
        }
    }
    if (!status_is_red(worst)) {
        for (int32_t i = 0; i < static_cast<int32_t>(out.rows.size()); ++i) {
            const Status s = out.rows[static_cast<size_t>(i)].status;
            if (status_is_nodata(s)) {
                worst = s;
                worst_row = i;
                break;
            }
        }
    }
    out.status = worst;
    out.reason = status_reason(worst);
    if (worst_row >= 0) {
        out.reason += ":row=" + std::to_string(worst_row);
    } else if (out.rows.empty()) {
        // No rows to aggregate (empty input, invalid config, row cap): keep the
        // typed status/reason set by the caller instead of fabricating OK.
        out.status = input_status;
        out.reason = input_reason.empty() ? status_reason(input_status) : input_reason;
    }

    out.canonical_json = canonical_json(out);
    out.receipt_sha256 = sha256_bytes(out.canonical_json.data(),
                                      out.canonical_json.size());
}

BatchDecision finish(std::vector<RowState> & rows, const PolicyConfig & cfg) {
    BatchDecision out = make_batch(static_cast<int32_t>(rows.size()), cfg);
    out.rows.reserve(rows.size());
    for (int32_t i = 0; i < static_cast<int32_t>(rows.size()); ++i) {
        out.rows.push_back(to_decision(rows[static_cast<size_t>(i)], i, cfg));
    }
    aggregate(out);
    return out;
}

uint64_t lcg_next(uint64_t state) noexcept {
    return state * 6364136223846793005ull + 1442695040888963407ull;
}

} // namespace

// ---------------------------------------------------------------------------
// Strings / status / mode
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "Classical CPU control logic for per-token loop depth/mode; "
           "no quantum algorithm and no quantum speedup claim.";
}

const char * scope_note() noexcept {
    return "Prototype with SYNTHETIC fixtures only: no live-model accuracy "
           "claim and no production call path.";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK:policy";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataEmpty: return "NODATA:empty";
        case Status::NoDataNonFinite: return "NODATA:non-finite";
        case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Status::NoDataRowBudgetExhausted: return "NODATA:row-budget-exhausted";
        case Status::RedDivergence: return "RED:divergence-detected";
        case Status::RedNonContractive: return "RED:non-contractive";
    }
    return "NODATA:invalid-config";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    switch (status) {
        case Status::NoDataInvalidConfig:
        case Status::NoDataEmpty:
        case Status::NoDataNonFinite:
        case Status::NoDataBudgetExhausted:
        case Status::NoDataRowBudgetExhausted:
            return true;
        default:
            return false;
    }
}

bool status_is_red(Status status) noexcept {
    return status == Status::RedDivergence || status == Status::RedNonContractive;
}

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Banach: return "banach";
        case Mode::Heun: return "heun";
        case Mode::Accelerated: return "accelerated";
        case Mode::Rk4Lite: return "rk4-lite";
    }
    return "banach";
}

bool mode_valid(int32_t mode) noexcept { return mode >= 1 && mode <= 4; }

Mode mode_from_looped_transformer(int32_t mode) noexcept {
    switch (mode) {
        case 2: return Mode::Heun;
        case 3: return Mode::Accelerated;
        case 4: return Mode::Rk4Lite;
        default: return Mode::Banach;
    }
}

int32_t mode_to_looped_transformer(Mode mode) noexcept {
    return static_cast<int32_t>(mode);
}

int32_t mode_core_evaluations(Mode mode) noexcept {
    switch (mode) {
        case Mode::Banach: return 1;
        case Mode::Heun: return 2;
        case Mode::Accelerated: return 1;
        case Mode::Rk4Lite: return 4;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Features
// ---------------------------------------------------------------------------

bool features_valid(const TokenFeatures & f, std::string * reason) {
    auto fail = [reason](const char * token) {
        if (reason != nullptr) *reason = token;
        return false;
    };
    if (!finite(f.residual) || !finite(f.residual_decay) || !finite(f.contraction) ||
        !finite(f.oscillation) || !finite(f.entropy) || !finite(f.margin) ||
        !finite(f.confidence)) {
        return fail("NODATA:non-finite");
    }
    if (f.verification_present && !finite(f.verification)) {
        return fail("NODATA:non-finite");
    }
    if (!in_unit(f.oscillation) || !in_unit(f.entropy) || !in_unit(f.margin) ||
        !in_unit(f.confidence)) {
        return fail("NODATA:invalid-config");
    }
    if (f.verification_present && !in_unit(f.verification)) {
        return fail("NODATA:invalid-config");
    }
    if (f.residual < 0.0 || f.residual_decay < 0.0 || f.contraction < 0.0) {
        return fail("NODATA:invalid-config");
    }
    if (f.prior_loops < 0 || f.prior_loops > kMaxDepth) {
        return fail("NODATA:invalid-config");
    }
    if (f.prior_mode < 0 || f.prior_mode > 4) {
        return fail("NODATA:invalid-config");
    }
    if (f.row_budget < 0 || f.row_byte_budget < 0) {
        return fail("NODATA:invalid-config");
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

TokenFeatures sanitize_features(const TokenFeatures & in) {
    TokenFeatures f = in;
    if (finite(f.residual)) f.residual = std::max(0.0, f.residual);
    if (finite(f.residual_decay)) f.residual_decay = std::max(0.0, f.residual_decay);
    if (finite(f.contraction)) f.contraction = std::max(0.0, f.contraction);
    f.oscillation = clampd(f.oscillation, 0.0, 1.0);
    f.entropy = clampd(f.entropy, 0.0, 1.0);
    f.margin = clampd(f.margin, 0.0, 1.0);
    f.confidence = clampd(f.confidence, 0.0, 1.0);
    if (f.verification_present) {
        f.verification = clampd(f.verification, 0.0, 1.0);
    } else {
        f.verification = 0.0;
    }
    f.prior_loops = clampi(f.prior_loops, 0, kMaxDepth);
    f.prior_mode = clampi(f.prior_mode, 0, 4);
    if (f.row_budget < 0) f.row_budget = 0;
    if (f.row_byte_budget < 0) f.row_byte_budget = 0;
    return f;
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

PolicyConfig default_config() { return PolicyConfig{}; }

PolicyConfig sanitize_config(const PolicyConfig & config) {
    PolicyConfig c = config;
    c.min_depth = clampi(c.min_depth, kMinDepth, kMaxDepth);
    c.max_depth = clampi(c.max_depth, c.min_depth, kMaxDepth);
    if (c.eval_budget < 0) c.eval_budget = 0;
    if (c.eval_budget > kHardMaxEvalBudget) c.eval_budget = kHardMaxEvalBudget;
    if (c.byte_budget < 0) c.byte_budget = 0;
    if (c.byte_budget > kHardMaxByteBudget) c.byte_budget = kHardMaxByteBudget;
    c.bytes_per_eval = std::max<int64_t>(1, c.bytes_per_eval);
    if (c.bytes_per_eval > (1 << 20)) c.bytes_per_eval = (1 << 20);
    if (!finite(c.target_residual) || c.target_residual <= 0.0) c.target_residual = 1e-2;
    c.hysteresis_increase = clampd(c.hysteresis_increase, 0.0, 1.0);
    c.hysteresis_decrease = clampd(c.hysteresis_decrease, 0.0, 1.0);
    if (c.hysteresis_decrease > c.hysteresis_increase) {
        std::swap(c.hysteresis_decrease, c.hysteresis_increase);
    }
    c.fixed_depth = clampi(c.fixed_depth, kMinDepth, kMaxDepth);
    if (!mode_valid(c.fixed_mode)) c.fixed_mode = 1;
    if (c.evidence_label.size() > static_cast<size_t>(kMaxEvidenceLabel)) {
        c.evidence_label.resize(static_cast<size_t>(kMaxEvidenceLabel));
    }
    return c;
}

bool config_valid(const PolicyConfig & c) noexcept {
    if (c.min_depth < kMinDepth || c.min_depth > kMaxDepth) return false;
    if (c.max_depth < c.min_depth || c.max_depth > kMaxDepth) return false;
    if (c.eval_budget < 0 || c.eval_budget > kHardMaxEvalBudget) return false;
    if (c.byte_budget < 0 || c.byte_budget > kHardMaxByteBudget) return false;
    if (c.bytes_per_eval < 1 || c.bytes_per_eval > (1 << 20)) return false;
    if (!finite(c.target_residual) || c.target_residual <= 0.0) return false;
    if (!in_unit(c.hysteresis_increase) || !in_unit(c.hysteresis_decrease)) return false;
    if (c.hysteresis_decrease > c.hysteresis_increase) return false;
    if (c.fixed_depth < kMinDepth || c.fixed_depth > kMaxDepth) return false;
    if (!mode_valid(c.fixed_mode)) return false;
    if (c.evidence_label.size() > static_cast<size_t>(kMaxEvidenceLabel)) return false;
    return true;
}

const char * config_reason(const PolicyConfig & c) noexcept {
    if (c.min_depth < kMinDepth || c.min_depth > kMaxDepth) {
        return "NODATA:invalid-config:min-depth";
    }
    if (c.max_depth < c.min_depth || c.max_depth > kMaxDepth) {
        return "NODATA:invalid-config:max-depth";
    }
    if (c.eval_budget < 0 || c.eval_budget > kHardMaxEvalBudget) {
        return "NODATA:invalid-config:eval-budget";
    }
    if (c.byte_budget < 0 || c.byte_budget > kHardMaxByteBudget) {
        return "NODATA:invalid-config:byte-budget";
    }
    if (c.bytes_per_eval < 1 || c.bytes_per_eval > (1 << 20)) {
        return "NODATA:invalid-config:bytes-per-eval";
    }
    if (!finite(c.target_residual) || c.target_residual <= 0.0) {
        return "NODATA:invalid-config:target-residual";
    }
    if (!in_unit(c.hysteresis_increase) || !in_unit(c.hysteresis_decrease) ||
        c.hysteresis_decrease > c.hysteresis_increase) {
        return "NODATA:invalid-config:hysteresis";
    }
    if (c.fixed_depth < kMinDepth || c.fixed_depth > kMaxDepth) {
        return "NODATA:invalid-config:fixed-depth";
    }
    if (!mode_valid(c.fixed_mode)) return "NODATA:invalid-config:fixed-mode";
    if (c.evidence_label.size() > static_cast<size_t>(kMaxEvidenceLabel)) {
        return "NODATA:invalid-config:evidence-label";
    }
    return "OK";
}

// ---------------------------------------------------------------------------
// Signal composition
// ---------------------------------------------------------------------------

double need_score(const TokenFeatures & f, const PolicyConfig &) noexcept {
    const double decay_p = clampd((f.residual_decay - 0.30) / 0.70, 0.0, 1.0);
    const double res_p = clampd(f.residual / (f.residual + 0.5), 0.0, 1.0);
    const double con_p = clampd(f.contraction, 0.0, 1.0);
    const double osc_p = clampd(f.oscillation, 0.0, 1.0);
    const double ent_p = clampd(f.entropy, 0.0, 1.0);
    const double mar_p = 1.0 - clampd(f.margin, 0.0, 1.0);
    const double conf_p = 1.0 - clampd(f.confidence, 0.0, 1.0);

    double num = 0.30 * decay_p + 0.16 * res_p + 0.12 * con_p + 0.10 * osc_p +
                 0.08 * ent_p + 0.08 * mar_p + 0.06 * conf_p;
    double den = 0.30 + 0.16 + 0.12 + 0.10 + 0.08 + 0.08 + 0.06;
    if (f.verification_present) {
        num += 0.10 * (1.0 - clampd(f.verification, 0.0, 1.0));
        den += 0.10;
    }
    return clampd(num / den, 0.0, 1.0);
}

Mode choose_mode(const TokenFeatures & f, const PolicyConfig & cfg,
                 double need, int64_t cost_cap) noexcept {
    const double osc = clampd(f.oscillation, 0.0, 1.0);
    const double con = clampd(f.contraction, 0.0, 1.0);

    Mode mode = Mode::Banach;
    if (osc >= 0.5 && cfg.allow_heun) {
        mode = Mode::Heun;
    } else if (con <= 0.60 && need >= 0.60 && cfg.allow_accelerated) {
        mode = Mode::Accelerated;
    } else if (cfg.allow_rk4_lite && cfg.prefer_rk4_on_uncertain &&
               f.verification_present && f.verification <= 0.35 && f.entropy >= 0.75 &&
               cost_cap >= 4) {
        mode = Mode::Rk4Lite;
    }

    // Dead-band hysteresis: keep the banked prior mode unless the urgency
    // clearly leaves the band.
    if (f.prior_mode >= 1 && f.prior_mode <= 4) {
        const Mode prior = static_cast<Mode>(f.prior_mode);
        if (mode_allowed(cfg, prior) && need > cfg.hysteresis_decrease &&
            need < cfg.hysteresis_increase) {
            mode = prior;
        }
    }
    return mode;
}

int32_t choose_depth(const TokenFeatures & f, const PolicyConfig & cfg,
                     double need, bool * hysteresis_adjusted) noexcept {
    const int32_t lo = cfg.min_depth;
    const int32_t hi = cfg.max_depth;
    const int32_t prior = clampi(f.prior_loops, lo, hi);
    const bool has_prior = f.prior_loops >= lo && f.prior_loops <= hi;
    const double span = static_cast<double>(hi - lo);
    const int32_t raw =
            clampi(lo + static_cast<int32_t>(std::lround(clampd(need, 0.0, 1.0) * span)),
                   lo, hi);
    int32_t depth = raw;
    if (has_prior) {
        if (raw > prior && need < cfg.hysteresis_increase) {
            depth = prior;
        } else if (raw < prior && need > cfg.hysteresis_decrease) {
            depth = prior;
        }
    }
    if (hysteresis_adjusted != nullptr) *hysteresis_adjusted = depth != raw;
    return depth;
}

// ---------------------------------------------------------------------------
// Oracle / matched reference model
// ---------------------------------------------------------------------------

double reference_model_gain(const TokenFeatures & f, Mode mode,
                            int32_t depth) noexcept {
    if (depth < 1) return 0.0;
    const double osc = clampd(f.oscillation, 0.0, 1.0);
    double mult = 1.0;
    switch (mode) {
        case Mode::Banach: mult = 1.0 - 0.6 * osc; break;
        case Mode::Heun: mult = 1.35; break;
        case Mode::Accelerated: mult = 1.2; break;
        case Mode::Rk4Lite: mult = 3.6; break;
    }
    const double ref = (finite(f.reference_gain) && f.reference_gain > 0.0)
                               ? f.reference_gain
                               : 1.0;
    return static_cast<double>(depth) * mult * ref;
}

double reference_model_residual(const TokenFeatures & f, Mode mode,
                                int32_t depth) noexcept {
    if (!finite(f.residual) || !finite(f.residual_decay) || depth < 1) {
        return kNotAvailable;
    }
    const double q = clampd(f.residual_decay, 1e-9, 10.0);
    const double gain = reference_model_gain(f, mode, depth);
    const double v = f.residual * std::pow(q, gain);
    return finite(v) ? v : kNotAvailable;
}

// ---------------------------------------------------------------------------
// Token decision
// ---------------------------------------------------------------------------

TokenDecision decide_token(const TokenFeatures & features,
                           const PolicyConfig & config,
                           int64_t allowance) {
    const PolicyConfig cfg = sanitize_config(config);
    RowState r = prepare_row(features, cfg, true, 0);
    if (r.status == Status::Ok) {
        const int32_t cap = std::min(r.cap, static_cast<int32_t>(
                std::min<int64_t>(std::max<int64_t>(allowance, 0), 1 << 20)));
        if (cap < 1) {
            r.status = Status::NoDataBudgetExhausted;
            r.reason = status_reason(r.status);
            r.nodata = true;
        } else {
            r.plan = plan_for_cost(r.f, cfg, cap, r.desired_mode);
            r.allocated = r.plan.cost > 0;
        }
    }
    return to_decision(r, 0, cfg);
}

// ---------------------------------------------------------------------------
// Batch policy
// ---------------------------------------------------------------------------

BatchDecision decide_batch(const std::vector<TokenFeatures> & rows,
                           const PolicyConfig & config) {
    if (!config_valid(config)) {
        BatchDecision out = make_batch(0, config);
        out.status = Status::NoDataInvalidConfig;
        out.reason = config_reason(config);
        aggregate(out);
        return out;
    }
    if (rows.empty()) {
        BatchDecision out = make_batch(0, config);
        out.status = Status::NoDataEmpty;
        out.reason = status_reason(out.status);
        aggregate(out);
        return out;
    }
    if (rows.size() > static_cast<size_t>(kMaxRows)) {
        BatchDecision out = make_batch(0, config);
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:invalid-config:rows";
        aggregate(out);
        return out;
    }
    std::vector<RowState> states;
    states.reserve(rows.size());
    for (const TokenFeatures & f : rows) {
        states.push_back(prepare_row(f, config, true, 0));
    }
    allocate_rows(states, config);
    return finish(states, config);
}

// ---------------------------------------------------------------------------
// Banked priors
// ---------------------------------------------------------------------------

std::vector<BankedPrior> bank_priors(const BatchDecision & decision) {
    std::vector<BankedPrior> bank;
    bank.reserve(decision.rows.size());
    for (const TokenDecision & d : decision.rows) {
        BankedPrior p;
        p.prior_loops = d.allocated ? d.depth : 0;
        p.prior_mode = d.allocated ? d.looped_transformer_mode : 0;
        bank.push_back(p);
    }
    return bank;
}

void apply_bank(std::vector<TokenFeatures> & rows,
                const std::vector<BankedPrior> & bank) {
    const size_t n = std::min(rows.size(), bank.size());
    for (size_t i = 0; i < n; ++i) {
        rows[i].prior_loops = bank[i].prior_loops;
        rows[i].prior_mode = bank[i].prior_mode;
    }
}

// ---------------------------------------------------------------------------
// Matched controls
// ---------------------------------------------------------------------------

int32_t legacy_decide_adaptive_depth(double prev_entropy, double prev_flatness,
                                     double prev_margin, int32_t min_loops,
                                     int32_t max_loops) noexcept {
    const int32_t lo = clampi(min_loops, kMinDepth, kMaxDepth);
    const int32_t hi = clampi(max_loops, lo, kMaxDepth);
    if (!finite(prev_entropy) || !finite(prev_flatness) || !finite(prev_margin)) {
        return lo;
    }
    if (lo == hi) return lo;
    if (prev_entropy < 0.8 && prev_margin > 0.45 && prev_flatness < 0.25) {
        return lo;
    }
    const double e_term = clampd((prev_entropy - 0.8) / 2.2, 0.0, 1.0);
    const double m_term = clampd((0.45 - prev_margin) / 0.45, 0.0, 1.0);
    const double f_term = clampd((prev_flatness - 0.25) / 0.50, 0.0, 1.0);
    const double max_term = std::max(e_term, std::max(m_term, f_term));
    const double weighted = 0.45 * e_term + 0.35 * m_term + 0.20 * f_term;
    const double score = clampd(0.55 * max_term + 0.45 * weighted, 0.0, 1.0);
    const int32_t span = hi - lo;
    const int32_t extra =
            static_cast<int32_t>(std::lround(score * static_cast<double>(span)));
    return clampi(lo + extra, lo, hi);
}

namespace {

// Shared assembly for controls that supply a desired depth/mode per row.
BatchDecision control_from_desired(const std::vector<TokenFeatures> & rows,
                                   const PolicyConfig & cfg,
                                   const std::vector<int32_t> & depths,
                                   const std::vector<int32_t> & modes) {
    std::vector<RowState> states;
    states.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        RowState r = prepare_row(rows[i], cfg, false, 1);
        if (!r.fallback && !r.nodata) {
            if (depths[i] <= 0) {
                r.status = Status::NoDataBudgetExhausted;
                r.reason = status_reason(r.status);
                r.nodata = true;
                r.cap = 0;
            } else {
                r.desired_depth = clampi(depths[i], cfg.min_depth, cfg.max_depth);
                r.desired_mode = mode_from_looped_transformer(modes[i]);
                r.hysteresis_adjusted = false;
                apply_row_cap(r, cfg);
            }
        }
        states.push_back(r);
    }
    allocate_rows(states, cfg);
    return finish(states, cfg);
}

} // namespace

BatchDecision decide_uniform(const std::vector<TokenFeatures> & rows,
                             const PolicyConfig & cfg_in, int32_t fixed_depth,
                             int32_t fixed_mode) {
    if (!config_valid(cfg_in)) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataInvalidConfig;
        out.reason = config_reason(cfg_in);
        aggregate(out);
        return out;
    }
    if (rows.empty()) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataEmpty;
        out.reason = status_reason(out.status);
        aggregate(out);
        return out;
    }
    if (rows.size() > static_cast<size_t>(kMaxRows)) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:invalid-config:rows";
        aggregate(out);
        return out;
    }
    const Mode mode = mode_from_looped_transformer(fixed_mode);
    const int32_t per = mode_core_evaluations(mode);
    int32_t depth = clampi(fixed_depth, cfg_in.min_depth, cfg_in.max_depth);
    const int64_t n = static_cast<int64_t>(rows.size());
    if (cfg_in.eval_budget >= n * per) {
        const int32_t fit =
                static_cast<int32_t>(cfg_in.eval_budget / (n * per));
        depth = std::min(depth, fit);
    } else {
        depth = 0;
    }
    if (cfg_in.byte_budget >= n * per * cfg_in.bytes_per_eval) {
        const int32_t fit_b = static_cast<int32_t>(
                cfg_in.byte_budget / (n * per * cfg_in.bytes_per_eval));
        depth = std::min(depth, fit_b);
    } else {
        depth = 0;
    }
    depth = clampi(depth, 0, cfg_in.max_depth);
    std::vector<int32_t> depths(rows.size(), depth);
    std::vector<int32_t> modes(rows.size(), fixed_mode);
    return control_from_desired(rows, cfg_in, depths, modes);
}

BatchDecision decide_entropy_only(const std::vector<TokenFeatures> & rows,
                                  const PolicyConfig & cfg_in) {
    const PolicyConfig cfg = sanitize_config(cfg_in);
    std::vector<int32_t> depths;
    std::vector<int32_t> modes;
    depths.reserve(rows.size());
    modes.reserve(rows.size());
    const int32_t span = cfg.max_depth - cfg.min_depth;
    for (const TokenFeatures & f : rows) {
        const double e = clampd(f.entropy, 0.0, 1.0);
        depths.push_back(clampi(cfg.min_depth +
                                        static_cast<int32_t>(std::lround(e * span)),
                                cfg.min_depth, cfg.max_depth));
        modes.push_back(1);
    }
    return control_from_desired(rows, cfg, depths, modes);
}

BatchDecision decide_random(const std::vector<TokenFeatures> & rows,
                            const PolicyConfig & cfg_in) {
    const PolicyConfig cfg = sanitize_config(cfg_in);
    std::vector<int32_t> depths;
    std::vector<int32_t> modes;
    depths.reserve(rows.size());
    modes.reserve(rows.size());
    const int32_t span = cfg.max_depth - cfg.min_depth + 1;
    for (size_t i = 0; i < rows.size(); ++i) {
        uint64_t state = cfg.random_seed ^
                         (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ull);
        state = lcg_next(state);
        depths.push_back(cfg.min_depth +
                         static_cast<int32_t>(state % static_cast<uint64_t>(span)));
        modes.push_back(1 + static_cast<int32_t>((state >> 32) % 4u));
    }
    return control_from_desired(rows, cfg, depths, modes);
}

BatchDecision decide_legacy_heuristic(const std::vector<TokenFeatures> & rows,
                                     const PolicyConfig & cfg_in) {
    const PolicyConfig cfg = sanitize_config(cfg_in);
    std::vector<int32_t> depths;
    std::vector<int32_t> modes;
    depths.reserve(rows.size());
    modes.reserve(rows.size());
    for (const TokenFeatures & f : rows) {
        const double flatness = clampd(1.0 - f.confidence, 0.0, 1.0);
        depths.push_back(legacy_decide_adaptive_depth(f.entropy, flatness, f.margin,
                                                     cfg.min_depth, cfg.max_depth));
        modes.push_back(1);
    }
    return control_from_desired(rows, cfg, depths, modes);
}

BatchDecision decide_static_mode(const std::vector<TokenFeatures> & rows,
                                 const PolicyConfig & cfg_in) {
    if (!config_valid(cfg_in)) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataInvalidConfig;
        out.reason = config_reason(cfg_in);
        aggregate(out);
        return out;
    }
    if (rows.empty()) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataEmpty;
        out.reason = status_reason(out.status);
        aggregate(out);
        return out;
    }
    if (rows.size() > static_cast<size_t>(kMaxRows)) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:invalid-config:rows";
        aggregate(out);
        return out;
    }
    std::vector<RowState> states;
    states.reserve(rows.size());
    for (const TokenFeatures & f : rows) {
        states.push_back(prepare_row(f, cfg_in, false, cfg_in.fixed_mode));
    }
    allocate_rows(states, cfg_in);
    return finish(states, cfg_in);
}

BatchDecision decide_oracle(const std::vector<TokenFeatures> & rows,
                            const PolicyConfig & cfg_in) {
    if (!config_valid(cfg_in)) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataInvalidConfig;
        out.reason = config_reason(cfg_in);
        aggregate(out);
        return out;
    }
    if (rows.empty()) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataEmpty;
        out.reason = status_reason(out.status);
        aggregate(out);
        return out;
    }
    if (rows.size() > static_cast<size_t>(kMaxRows)) {
        BatchDecision out = make_batch(0, cfg_in);
        out.status = Status::NoDataInvalidConfig;
        out.reason = "NODATA:invalid-config:rows";
        aggregate(out);
        return out;
    }

    const PolicyConfig & cfg = cfg_in;
    std::vector<RowState> states;
    states.reserve(rows.size());
    for (const TokenFeatures & f : rows) {
        RowState r = prepare_row(f, cfg, true, 0);
        if (!r.fallback && !r.nodata) {
            r.cap = max_row_cap(r.f, cfg);
        }
        states.push_back(r);
    }

    // Same baseline discipline as the policy: one evaluation per row in row
    // order while budgets allow. Reference plans may then upgrade greedily by
    // true marginal gain, which the adaptive policy cannot see.
    int64_t rem_evals = cfg.eval_budget;
    int64_t rem_bytes = cfg.byte_budget;
    const int64_t bpe = cfg.bytes_per_eval;
    for (RowState & r : states) {
        if (r.cap < 1) {
            if (r.status == Status::Ok) {
                r.status = Status::NoDataRowBudgetExhausted;
                r.reason = status_reason(r.status);
            }
            r.nodata = true;
            continue;
        }
        if (rem_evals < 1 || rem_bytes < bpe) {
            if (r.status == Status::Ok) {
                r.status = Status::NoDataBudgetExhausted;
                r.reason = status_reason(r.status);
            }
            r.nodata = true;
            continue;
        }
        Plan best;
        double best_res = 1e300;
        if (r.red || r.nodata || r.fallback) {
            best.mode = Mode::Banach;
            best.depth = 1;
            best.cost = 1;
            best.gain = reference_model_gain(r.f, Mode::Banach, 1);
            best.reference_residual = reference_model_residual(r.f, Mode::Banach, 1);
            r.plan = best;
            rem_evals -= 1;
            rem_bytes -= bpe;
            r.allocated = true;
            continue;
        }
        for (int32_t mi = 1; mi <= 4; ++mi) {
            const Mode m = static_cast<Mode>(mi);
            if (mode_core_evaluations(m) > 1) continue;
            const double res = reference_model_residual(r.f, m, 1);
            if (finite(res) && res < best_res - kEps) {
                best_res = res;
                best.mode = m;
                best.depth = 1;
                best.cost = 1;
                best.gain = reference_model_gain(r.f, m, 1);
                best.reference_residual = res;
            }
        }
        if (best.cost < 1) {
            best.mode = Mode::Banach;
            best.depth = 1;
            best.cost = 1;
            best.gain = reference_model_gain(r.f, Mode::Banach, 1);
            best.reference_residual = reference_model_residual(r.f, Mode::Banach, 1);
        }
        r.plan = best;
        rem_evals -= 1;
        rem_bytes -= bpe;
        r.allocated = true;
    }

    while (rem_evals >= 1 && rem_bytes >= bpe) {
        int32_t pick = -1;
        Plan pick_plan;
        double pick_marginal = 0.0;
        for (int32_t i = 0; i < static_cast<int32_t>(states.size()); ++i) {
            RowState & r = states[static_cast<size_t>(i)];
            if (!r.allocated || r.nodata || r.red) continue;
            if (r.plan.cost >= r.cap) continue;
            Plan best;
            double best_res = 1e300;
            for (int32_t mi = 1; mi <= 4; ++mi) {
                const Mode m = static_cast<Mode>(mi);
                const int32_t per = mode_core_evaluations(m);
                const int32_t max_depth =
                        std::min(cfg.max_depth, (r.plan.cost + 1) / per);
                for (int32_t depth = 1; depth <= max_depth; ++depth) {
                    const int32_t cost = depth * per;
                    const double res = reference_model_residual(r.f, m, depth);
                    const double score =
                            (finite(res) ? res : 1e300) + 1e-9 * static_cast<double>(cost);
                    if (score < best_res - kEps) {
                        best_res = score;
                        best.mode = m;
                        best.depth = depth;
                        best.cost = cost;
                        best.gain = reference_model_gain(r.f, m, depth);
                        best.reference_residual = res;
                    }
                }
            }
            if (best.cost < 1) continue;
            const double cur =
                    finite(r.plan.reference_residual) ? r.plan.reference_residual : 1e300;
            const double next = finite(best.reference_residual) ? best.reference_residual : 1e300;
            const double marginal = cur - next;
            if (marginal > pick_marginal + kEps) {
                pick_marginal = marginal;
                pick = i;
                pick_plan = best;
            }
        }
        if (pick < 0) break;
        RowState & r = states[static_cast<size_t>(pick)];
        const int32_t delta = pick_plan.cost - r.plan.cost;
        if (delta < 1) break;
        if (rem_evals < delta || rem_bytes < static_cast<int64_t>(delta) * bpe) {
            // Cannot afford this upgrade; stop rather than skip to a worse one
            // (deterministic and conservative).
            break;
        }
        rem_evals -= delta;
        rem_bytes -= static_cast<int64_t>(delta) * bpe;
        r.plan = pick_plan;
    }

    return finish(states, cfg);
}

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    return sha256_bytes(data, len);
}

std::string sha256_hex(const std::string & text) {
    return sha256_bytes(text.data(), text.size());
}

std::string canonical_json(const BatchDecision & d) {
    std::string o = "{";
    bool f = true;
    append_kv(o, f, "schema", j_str("adaptive-loop-policy"));
    append_kv(o, f, "receipt_version", j_int(static_cast<int64_t>(kReceiptVersion)));
    append_kv(o, f, "execution_class", j_str(execution_class()));
    append_kv(o, f, "claim", j_str(claim()));
    append_kv(o, f, "evidence_label", j_str(d.evidence_label));
    append_kv(o, f, "config", config_json(d.config));

    std::string b = "{";
    bool bf = true;
    append_kv(b, bf, "status", j_str(status_reason(d.status)));
    append_kv(b, bf, "status_code", j_int(static_cast<int32_t>(d.status)));
    append_kv(b, bf, "reason", j_str(d.reason));
    append_kv(b, bf, "rows_total", j_int(d.rows_total));
    append_kv(b, bf, "rows_ok", j_int(d.rows_ok));
    append_kv(b, bf, "rows_fallback", j_int(d.rows_fallback));
    append_kv(b, bf, "rows_red", j_int(d.rows_red));
    append_kv(b, bf, "rows_nodata", j_int(d.rows_nodata));
    append_kv(b, bf, "eval_budget", j_int(d.eval_budget));
    append_kv(b, bf, "byte_budget", j_int(d.byte_budget));
    append_kv(b, bf, "evaluations_used", j_int(d.evaluations_used));
    append_kv(b, bf, "bytes_used", j_int(d.bytes_used));
    append_kv(b, bf, "evaluations_remaining", j_int(d.evaluations_remaining));
    append_kv(b, bf, "bytes_remaining", j_int(d.bytes_remaining));
    append_kv(b, bf, "budget_respected", j_bool(d.budget_respected));
    append_kv(b, bf, "mean_depth", j_num(d.mean_depth));
    append_kv(b, bf, "max_depth", j_int(d.max_depth));
    append_kv(b, bf, "mean_predicted_residual", j_num(d.mean_predicted_residual));
    append_kv(b, bf, "depth_histogram",
              int_array(d.depth_histogram, static_cast<size_t>(kMaxDepth) + 1u));
    append_kv(b, bf, "mode_histogram", int_array(d.mode_histogram, 5u));
    b += '}';
    append_kv(o, f, "batch", b);

    std::string rs = "[";
    for (size_t i = 0; i < d.rows.size(); ++i) {
        if (i != 0) rs += ',';
        rs += row_json(d.rows[i]);
    }
    rs += ']';
    append_kv(o, f, "rows", rs);
    o += '}';
    return o;
}

std::string receipt_sha256(const BatchDecision & decision) {
    const std::string json = canonical_json(decision);
    return sha256_bytes(json.data(), json.size());
}

bool verify_receipt(const BatchDecision & decision) noexcept {
    const std::string json = canonical_json(decision);
    if (json != decision.canonical_json) return false;
    const std::string digest = sha256_bytes(json.data(), json.size());
    return digest == decision.receipt_sha256;
}

} // namespace adaptive_loop_policy
} // namespace cyber_llama
