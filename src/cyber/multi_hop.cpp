#include "cyber_llama/multi_hop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace multi_hop {

namespace {

constexpr double kEps = 1.0e-15;

bool finite_all(const std::vector<double> & v) {
    for (double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

std::string status_token(Status status) {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::InvalidArgument: return "invalid-argument";
        case Status::NonFinite: return "non-finite";
        case Status::BudgetRefused: return "kv-budget-exceeded";
        case Status::NormGuardViolation: return "norm-guard";
        case Status::ContractionGuardViolation: return "contraction-guard";
        case Status::LayerWindowInvalid: return "layer-window-invalid";
        case Status::ExecutorFailure: return "executor-failure";
    }
    return "unknown";
}

// ---- self-contained SHA-256 ------------------------------------------------

struct Sha256 {
    uint32_t h[8];
    uint8_t  block[64];
    size_t   block_len = 0;
    uint64_t total_len = 0;

    Sha256() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
            0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
            0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
            0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
            0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
            0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
            0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
            0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
            0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24)
                 | (static_cast<uint32_t>(p[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(p[4 * i + 2]) << 8)
                 | static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - block_len, len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == 64u) {
                transform(block);
                block_len = 0;
            }
        }
    }

    std::string final_hex() {
        const uint64_t bit_len = total_len * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0u;
        while (block_len != 56u) {
            update(&zero, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[7 - i] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
        }
        // Avoid update() re-adding padding length; hash the final block directly.
        std::memcpy(block + 56, len_be, 8u);
        transform(block);
        static const char * hex = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                const uint32_t nib = (h[i] >> (28 - 4 * j)) & 0xFu;
                out[static_cast<size_t>(i * 8 + j)] = hex[nib];
            }
        }
        return out;
    }
};

void append_u32(std::string & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    }
}

void append_u64(std::string & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    }
}

void append_i32(std::string & out, int32_t v) {
    append_u32(out, static_cast<uint32_t>(v));
}

void append_double(std::string & out, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(out, bits);
}

void append_string(std::string & out, const std::string & s) {
    append_u64(out, static_cast<uint64_t>(s.size()));
    out.append(s);
}

void append_state(std::string & out, const LatentWorkspace & state) {
    append_u64(out, static_cast<uint64_t>(state.data.size()));
    for (double x : state.data) {
        append_double(out, x);
    }
}

void append_config(std::string & out, const MultiHopConfig & cfg) {
    append_u64(out, static_cast<uint64_t>(cfg.schedule.hops.size()));
    for (const auto & hop : cfg.schedule.hops) {
        append_u64(out, static_cast<uint64_t>(hop.size()));
        for (const LayerWindow & w : hop) {
            append_i32(out, w.first_layer);
            append_i32(out, w.last_layer_exclusive);
            append_u32(out, w.shared_kv ? 1u : 0u);
            append_u32(out, w.gated_kv ? 1u : 0u);
        }
    }
    append_u32(out, cfg.guards.enforce_norm ? 1u : 0u);
    append_double(out, cfg.guards.min_norm);
    append_double(out, cfg.guards.max_norm);
    append_u32(out, cfg.guards.enforce_contraction ? 1u : 0u);
    append_double(out, cfg.guards.max_contraction);
    append_double(out, cfg.guards.contraction_slack);
    append_i32(out, cfg.halt.min_hops);
    append_i32(out, cfg.halt.max_hops);
    append_double(out, cfg.halt.residual_threshold);
    append_double(out, cfg.halt.entropy_threshold);
    append_double(out, cfg.halt.margin_threshold);
    append_double(out, cfg.halt.verifier_threshold);
    append_u64(out, cfg.kv_budget.base_kv_bytes);
    append_u64(out, cfg.kv_budget.shared_kv_bytes);
    append_u64(out, cfg.kv_budget.gated_kv_bytes);
    append_double(out, cfg.kv_max_ratio);
}

Status validate_schedule(const HopSchedule & schedule) {
    if (schedule.hops.empty()) {
        return Status::InvalidArgument;
    }
    for (const auto & hop : schedule.hops) {
        if (hop.empty()) {
            return Status::LayerWindowInvalid;
        }
        int32_t prev_last = 0;
        bool have_prev = false;
        for (const LayerWindow & w : hop) {
            if (w.first_layer < 0 || w.last_layer_exclusive <= w.first_layer) {
                return Status::LayerWindowInvalid;
            }
            if (w.shared_kv && w.gated_kv) {
                return Status::LayerWindowInvalid;
            }
            if (have_prev && w.first_layer < prev_last) {
                return Status::LayerWindowInvalid;
            }
            prev_last = w.last_layer_exclusive;
            have_prev = true;
        }
    }
    return Status::Ok;
}

Status validate_config(const MultiHopConfig & cfg) {
    if (cfg.halt.max_hops < 1 || cfg.halt.min_hops < 1 ||
        cfg.halt.min_hops > cfg.halt.max_hops) {
        return Status::InvalidArgument;
    }
    if (static_cast<size_t>(cfg.halt.max_hops) != cfg.schedule.hops.size()) {
        return Status::InvalidArgument;
    }
    const Status sched = validate_schedule(cfg.schedule);
    if (sched != Status::Ok) {
        return sched;
    }
    if (!std::isfinite(cfg.halt.residual_threshold) ||
        !std::isfinite(cfg.halt.entropy_threshold) ||
        !std::isfinite(cfg.halt.margin_threshold) ||
        !std::isfinite(cfg.halt.verifier_threshold)) {
        return Status::InvalidArgument;
    }
    if (!std::isfinite(cfg.guards.min_norm) || !std::isfinite(cfg.guards.max_norm) ||
        !std::isfinite(cfg.guards.max_contraction) || !std::isfinite(cfg.guards.contraction_slack)) {
        return Status::InvalidArgument;
    }
    if (cfg.guards.min_norm < 0.0 || cfg.guards.max_norm < cfg.guards.min_norm ||
        cfg.guards.max_contraction < 0.0 || cfg.guards.contraction_slack < 0.0) {
        return Status::InvalidArgument;
    }
    return check_kv_budget(cfg.kv_budget, cfg.kv_max_ratio);
}

} // namespace

const char * status_name(Status status) {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::InvalidArgument: return "InvalidArgument";
        case Status::NonFinite: return "NonFinite";
        case Status::BudgetRefused: return "BudgetRefused";
        case Status::NormGuardViolation: return "NormGuardViolation";
        case Status::ContractionGuardViolation: return "ContractionGuardViolation";
        case Status::LayerWindowInvalid: return "LayerWindowInvalid";
        case Status::ExecutorFailure: return "ExecutorFailure";
    }
    return "Unknown";
}

const char * status_reason(Status status) {
    static const char * ok = "OK";
    if (status == Status::Ok) {
        return ok;
    }
    switch (status) {
        case Status::InvalidArgument: return "NODATA:invalid-argument";
        case Status::NonFinite: return "NODATA:non-finite";
        case Status::BudgetRefused: return "NODATA:kv-budget-exceeded";
        case Status::NormGuardViolation: return "NODATA:norm-guard";
        case Status::ContractionGuardViolation: return "NODATA:contraction-guard";
        case Status::LayerWindowInvalid: return "NODATA:layer-window-invalid";
        case Status::ExecutorFailure: return "NODATA:executor-failure";
        default: return "NODATA:unknown";
    }
}

// ---- schedule / KV budget ---------------------------------------------------

Status HopSchedule::validate() const {
    return validate_schedule(*this);
}

uint64_t KvBudgetMetadata::total_kv_bytes() const {
    if (base_kv_bytes > std::numeric_limits<uint64_t>::max() - shared_kv_bytes) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t partial = base_kv_bytes + shared_kv_bytes;
    if (partial > std::numeric_limits<uint64_t>::max() - gated_kv_bytes) {
        return std::numeric_limits<uint64_t>::max();
    }
    return partial + gated_kv_bytes;
}

long double KvBudgetMetadata::ratio() const {
    if (base_kv_bytes == 0) {
        return 0.0L;
    }
    return static_cast<long double>(total_kv_bytes()) /
           static_cast<long double>(base_kv_bytes);
}

Status check_kv_budget(const KvBudgetMetadata & budget, double max_ratio) {
    if (budget.base_kv_bytes == 0) {
        return Status::InvalidArgument;
    }
    if (!std::isfinite(max_ratio) || max_ratio < 1.0) {
        return Status::InvalidArgument;
    }
    if (budget.base_kv_bytes >
            std::numeric_limits<uint64_t>::max() - budget.shared_kv_bytes) {
        return Status::InvalidArgument;
    }
    const uint64_t partial = budget.base_kv_bytes + budget.shared_kv_bytes;
    if (partial > std::numeric_limits<uint64_t>::max() - budget.gated_kv_bytes) {
        return Status::InvalidArgument;
    }
    const uint64_t total = partial + budget.gated_kv_bytes;
    const long double r = static_cast<long double>(total) /
                          static_cast<long double>(budget.base_kv_bytes);
    if (r > static_cast<long double>(max_ratio)) {
        return Status::BudgetRefused;
    }
    return Status::Ok;
}

// ---- latent workspace / guards ---------------------------------------------

double LatentWorkspace::l2_norm() const {
    long double acc = 0.0L;
    for (double x : data) {
        acc += static_cast<long double>(x) * static_cast<long double>(x);
    }
    return static_cast<double>(std::sqrt(acc));
}

bool LatentWorkspace::all_finite() const {
    return finite_all(data);
}

Status check_hop_guards(const LatentWorkspace & prev,
                        const LatentWorkspace & next,
                        double reported_contraction,
                        const GuardConfig & guards,
                        double * out_empirical_contraction) {
    if (prev.data.size() != next.data.size() || next.data.empty()) {
        return Status::InvalidArgument;
    }
    if (!finite_all(prev.data) || !finite_all(next.data)) {
        return Status::NonFinite;
    }
    if (!std::isfinite(reported_contraction)) {
        return Status::NonFinite;
    }
    const double pre_norm = prev.l2_norm();
    const double post_norm = next.l2_norm();
    if (!std::isfinite(pre_norm) || !std::isfinite(post_norm)) {
        return Status::NonFinite;
    }
    const double empirical = pre_norm > kEps ? (post_norm / pre_norm) : 0.0;
    if (out_empirical_contraction != nullptr) {
        *out_empirical_contraction = empirical;
    }
    if (guards.enforce_norm) {
        if (post_norm > guards.max_norm || post_norm < guards.min_norm) {
            return Status::NormGuardViolation;
        }
    }
    if (guards.enforce_contraction && pre_norm > kEps) {
        const double limit = guards.max_contraction + guards.contraction_slack;
        if (empirical > limit) {
            return Status::ContractionGuardViolation;
        }
        if (reported_contraction >= 0.0 && reported_contraction > limit) {
            return Status::ContractionGuardViolation;
        }
    }
    return Status::Ok;
}

// ---- adaptive halt ----------------------------------------------------------

bool signals_confident(const HaltSignals & s, const HaltConfig & cfg) {
    if (!std::isfinite(s.residual) || !std::isfinite(s.entropy) ||
        !std::isfinite(s.margin) || !std::isfinite(s.verifier)) {
        return false;
    }
    return s.residual <= cfg.residual_threshold &&
           s.entropy <= cfg.entropy_threshold &&
           s.margin >= cfg.margin_threshold &&
           s.verifier >= cfg.verifier_threshold;
}

bool should_halt(const HaltSignals & signals, const HaltConfig & cfg, int32_t hops_done) {
    if (hops_done >= cfg.max_hops) {
        return true;
    }
    if (hops_done < cfg.min_hops) {
        return false;
    }
    return signals_confident(signals, cfg);
}

HaltSignals default_signals(const LatentWorkspace & before,
                            const LatentWorkspace & after,
                            int32_t /*hop_index*/) {
    HaltSignals s;
    if (before.data.size() != after.data.size() || after.data.empty()) {
        return s;
    }
    const double post_norm = after.l2_norm();
    if (!std::isfinite(post_norm)) {
        return s;
    }
    long double delta2 = 0.0L;
    long double sq_sum = 0.0L;
    for (size_t i = 0; i < after.data.size(); ++i) {
        const long double d = static_cast<long double>(after.data[i]) -
                              static_cast<long double>(before.data[i]);
        delta2 += d * d;
        const long double v = static_cast<long double>(after.data[i]);
        sq_sum += v * v;
    }
    const double delta = static_cast<double>(std::sqrt(delta2));
    s.residual = delta / std::max(1.0, post_norm);
    if (sq_sum > 0.0L) {
        long double h = 0.0L;
        for (double x : after.data) {
            const long double p =
                (static_cast<long double>(x) * static_cast<long double>(x)) / sq_sum;
            if (p > 0.0L) {
                h -= p * std::log(p);
            }
        }
        const long double ln_d = std::log(static_cast<long double>(after.data.size()));
        s.entropy = ln_d > 0.0L ? static_cast<double>(h / ln_d) : 0.0;
    } else {
        s.entropy = 0.0;
    }
    double m1 = 0.0, m2 = 0.0;
    for (double x : after.data) {
        const double a = std::fabs(x);
        if (a > m1) {
            m2 = m1;
            m1 = a;
        } else if (a > m2) {
            m2 = a;
        }
    }
    s.margin = (m1 > 0.0) ? ((m1 - m2) / m1) : 0.0;
    // Typed absence: no external verifier was produced.
    s.verifier = 0.0;
    return s;
}

// ---- controller -------------------------------------------------------------

MultiHopReceipt run_multi_hop(const LatentWorkspace & input,
                              const MultiHopConfig & config,
                              const HopExecutor & executor,
                              const SignalEvaluator & signal_evaluator) {
    MultiHopReceipt receipt;
    receipt.final_state = input;

    Status cfg_status = validate_config(config);
    if (cfg_status == Status::Ok && !executor) {
        cfg_status = Status::InvalidArgument;
    }
    if (cfg_status == Status::Ok && input.data.empty()) {
        cfg_status = Status::InvalidArgument;
    }
    if (cfg_status == Status::Ok && !input.all_finite()) {
        cfg_status = Status::NonFinite;
    }
    if (cfg_status != Status::Ok) {
        receipt.status = cfg_status;
        receipt.halt_reason = std::string("error:") + status_token(cfg_status);
        receipt.final_norm = input.all_finite() ? input.l2_norm() : 0.0;
        receipt.telemetry_sha256 = compute_telemetry_sha256(receipt);
        receipt.receipt_sha256 = compute_receipt_sha256(config, input, receipt);
        return receipt;
    }

    LatentWorkspace current = input;
    receipt.status = Status::Ok;
    receipt.halt_reason = "max_hops";

    for (int32_t hop = 0; hop < config.halt.max_hops; ++hop) {
        const std::vector<LayerWindow> & windows =
            config.schedule.hops[static_cast<size_t>(hop)];
        LatentWorkspace next;
        next.data.assign(current.data.size(), 0.0);
        double reported = -1.0;
        const Status exec_status =
            executor(current, windows, hop, next, &reported);
        if (exec_status != Status::Ok) {
            receipt.status = exec_status;
            receipt.halt_reason = std::string("error:") + status_token(exec_status);
            break;
        }
        double empirical = 0.0;
        const Status guard_status = check_hop_guards(
            current, next, reported, config.guards, &empirical);
        if (guard_status != Status::Ok) {
            receipt.status = guard_status;
            receipt.halt_reason = std::string("error:") + status_token(guard_status);
            break;
        }

        HaltSignals sig = signal_evaluator
            ? signal_evaluator(current, next, hop)
            : default_signals(current, next, hop);
        if (!std::isfinite(sig.residual) || !std::isfinite(sig.entropy) ||
            !std::isfinite(sig.margin) || !std::isfinite(sig.verifier)) {
            receipt.status = Status::NonFinite;
            receipt.halt_reason = std::string("error:") + status_token(Status::NonFinite);
            break;
        }

        HopTelemetry t;
        t.hop = hop;
        t.pre_norm = current.l2_norm();
        t.post_norm = next.l2_norm();
        t.empirical_contraction = empirical;
        t.reported_contraction = reported;
        t.residual = sig.residual;
        t.entropy = sig.entropy;
        t.margin = sig.margin;
        t.verifier = sig.verifier;

        current = next;
        ++receipt.hops_executed;

        const bool confident = signals_confident(sig, config.halt);
        const bool halt = should_halt(sig, config.halt, receipt.hops_executed);
        t.halted_after = halt;
        receipt.telemetry.push_back(t);

        if (halt) {
            if (confident && receipt.hops_executed >= config.halt.min_hops &&
                receipt.hops_executed < config.halt.max_hops) {
                receipt.halt_reason = "confidence";
                receipt.halted_early = true;
            } else {
                receipt.halt_reason = "max_hops";
                receipt.halted_early = false;
            }
            break;
        }
    }

    receipt.final_state = current;
    receipt.final_norm = current.all_finite() ? current.l2_norm() : 0.0;
    receipt.telemetry_sha256 = compute_telemetry_sha256(receipt);
    receipt.receipt_sha256 = compute_receipt_sha256(config, input, receipt);
    return receipt;
}

// ---- SHA-256 helpers + receipts --------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len > 0) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    return ctx.final_hex();
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string compute_telemetry_sha256(const MultiHopReceipt & receipt) {
    std::string buf;
    append_u64(buf, static_cast<uint64_t>(receipt.telemetry.size()));
    for (const HopTelemetry & t : receipt.telemetry) {
        append_i32(buf, t.hop);
        append_double(buf, t.pre_norm);
        append_double(buf, t.post_norm);
        append_double(buf, t.empirical_contraction);
        append_double(buf, t.reported_contraction);
        append_double(buf, t.residual);
        append_double(buf, t.entropy);
        append_double(buf, t.margin);
        append_double(buf, t.verifier);
        append_u32(buf, t.halted_after ? 1u : 0u);
    }
    return sha256_hex(buf);
}

std::string compute_receipt_sha256(const MultiHopConfig & config,
                                   const LatentWorkspace & input,
                                   const MultiHopReceipt & receipt) {
    std::string buf;
    buf.append("cyber_llama.multi_hop.receipt.v1");
    append_config(buf, config);
    append_state(buf, input);
    append_i32(buf, static_cast<int32_t>(receipt.status));
    append_i32(buf, receipt.hops_executed);
    append_u32(buf, receipt.halted_early ? 1u : 0u);
    append_string(buf, receipt.halt_reason);
    append_double(buf, receipt.final_norm);
    append_state(buf, receipt.final_state);
    std::string telemetry_sha = receipt.telemetry_sha256;
    if (telemetry_sha.empty()) {
        telemetry_sha = compute_telemetry_sha256(receipt);
    }
    append_string(buf, telemetry_sha);
    return sha256_hex(buf);
}

} // namespace multi_hop
} // namespace cyber_llama
