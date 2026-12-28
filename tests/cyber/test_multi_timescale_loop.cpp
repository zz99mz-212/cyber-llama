// Standalone C++17 test + measurement suite for
// cyber_llama::mtl (multi-timescale latent-memory phase-modulated loop).
//
// Everything here is CLASSICAL CPU NUMERICS on SYNTHETIC fixtures. The
// "Floquet"/"phase" vocabulary is periodic-oscillator mathematics only: no
// time-crystal, quantum, plasma or speedup claim is tested or made.
// Zero external test framework dependencies.

#include "cyber_llama/multi_timescale_loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using cyber_llama::mtl::boundary_notice;
using cyber_llama::mtl::Config;
using cyber_llama::mtl::Engine;
using cyber_llama::mtl::PhaseMode;
using cyber_llama::mtl::Receipt;
using cyber_llama::mtl::RunResult;
using cyber_llama::mtl::sha256_hex;
using cyber_llama::mtl::Status;
using cyber_llama::mtl::status_tag;
using cyber_llama::mtl::verify_receipt;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)

constexpr uint32_t kDim = 64;
constexpr uint32_t kHalf = kDim / 2;

// -----------------------------------------------------------------------------
// Synthetic fixtures and arms
// -----------------------------------------------------------------------------

std::vector<double> zeros(uint32_t n) { return std::vector<double>(n, 0.0); }

std::vector<double> concat(const std::vector<double> & a, const std::vector<double> & b) {
    std::vector<double> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

std::vector<double> key_vector(uint64_t seed, uint32_t id) {
    return cyber_llama::mtl::pattern_vector(kHalf, seed, id);
}

std::vector<double> value_vector(uint64_t seed, uint32_t id) {
    return cyber_llama::mtl::pattern_vector(kHalf, seed, 0x5000u + id);
}

std::vector<double> pair_token(const std::vector<double> & key,
                               const std::vector<double> & value) {
    return concat(key, value);
}

std::vector<double> query_token(const std::vector<double> & key) {
    return concat(key, zeros(kHalf));
}

double cosine(const std::vector<double> & a, const std::vector<double> & b) {
    double na = 0.0, nb = 0.0, ab = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        na += a[i] * a[i];
        nb += b[i] * b[i];
        ab += a[i] * b[i];
    }
    if (!(na > 1e-24) || !(nb > 1e-24)) {
        return 0.0;
    }
    return ab / (std::sqrt(na) * std::sqrt(nb));
}

double mse(const std::vector<double> & a, const std::vector<double> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return a.empty() ? 0.0 : s / static_cast<double>(a.size());
}

std::vector<double> tail_half(const std::vector<double> & v) {
    if (v.size() < kHalf) {
        return {};
    }
    return std::vector<double>(v.begin() + kHalf, v.begin() + 2 * kHalf);
}

Config base_config() {
    Config c;
    c.dim = kDim;
    c.n_loops = 6;
    c.inner_passes = 3;
    c.n_adapters = 4;
    c.phase_harmonics = 3;
    c.token_period = 4;
    c.fast_step = 0.35;
    c.mem_decay = 0.98;
    c.mem_write_gain = 0.8;
    c.mem_read_gain = 0.6;
    c.mem_max_norm = 64.0;
    c.state_max_norm = 64.0;
    c.floquet_subharmonic = 2;
    c.seed = 0x5eed1234abcdULL;
    return c;
}

struct Arm {
    const char * name;
    Config cfg;
};

Arm arm_full() {
    Arm a{"full", base_config()};
    a.cfg.enable_memory = true;
    a.cfg.phase_mode = PhaseMode::MultiFrequency;
    a.cfg.enable_floquet = true;
    return a;
}

Arm arm_memory_only() {
    Arm a{"memory-only", base_config()};
    a.cfg.enable_memory = true;
    a.cfg.phase_mode = PhaseMode::Off;
    a.cfg.enable_floquet = false;
    return a;
}

Arm arm_phase_only() {
    Arm a{"phase-only", base_config()};
    a.cfg.enable_memory = false;
    a.cfg.phase_mode = PhaseMode::MultiFrequency;
    a.cfg.enable_floquet = true;
    return a;
}

Arm arm_plain() {
    Arm a{"plain-loop", base_config()};
    a.cfg.enable_memory = false;
    a.cfg.phase_mode = PhaseMode::Off;
    a.cfg.enable_floquet = false;
    return a;
}

Arm arm_static() {
    Arm a{"static-phase+mem", base_config()};
    a.cfg.enable_memory = true;
    a.cfg.phase_mode = PhaseMode::Static;
    a.cfg.enable_floquet = true;
    return a;
}

Arm arm_mem_cadence() {
    Arm a{"memory+cadence", base_config()};
    a.cfg.enable_memory = true;
    a.cfg.phase_mode = PhaseMode::Off;
    a.cfg.enable_floquet = true;
    return a;
}

std::vector<Arm> all_arms() {
    return {arm_full(), arm_memory_only(), arm_phase_only(), arm_plain(),
            arm_static(), arm_mem_cadence()};
}

// -----------------------------------------------------------------------------
// Metric accumulation
// -----------------------------------------------------------------------------

struct Metric {
    double cosine = 0.0;
    double mse = 0.0;
    double hit = 0.0;
    double work = 0.0;
    double writes = 0.0;
    double reads = 0.0;
    int scored = 0;
    int failed = 0;

    void add(const RunResult & r, const std::vector<double> & target) {
        if (r.status != Status::Ok) {
            ++failed;
            return;
        }
        const std::vector<double> got = tail_half(r.output);
        const double c = ::cosine(got, target);
        cosine += c;
        mse += ::mse(got, target);
        hit += (c > 0.5) ? 1.0 : 0.0;
        work += static_cast<double>(r.receipt.work_units);
        writes += static_cast<double>(r.receipt.memory_writes);
        reads += static_cast<double>(r.receipt.memory_reads);
        ++scored;
    }

    void normalize() {
        if (scored > 0) {
            const double n = static_cast<double>(scored);
            cosine /= n;
            mse /= n;
            hit /= n;
            work /= n;
            writes /= n;
            reads /= n;
        }
    }
};

// -----------------------------------------------------------------------------
// Tasks
// -----------------------------------------------------------------------------

Metric eval_recall(const Config & cfg, uint32_t n_pairs, uint32_t trials,
                   uint64_t seed0) {
    Metric m;
    for (uint32_t t = 0; t < trials; ++t) {
        const uint64_t seed = seed0 + t;
        Engine engine(cfg);
        std::vector<std::vector<double>> tokens;
        std::vector<std::vector<double>> keys;
        std::vector<std::vector<double>> values;
        for (uint32_t i = 0; i < n_pairs; ++i) {
            keys.push_back(key_vector(seed, i));
            values.push_back(value_vector(seed, i));
            tokens.push_back(pair_token(keys.back(), values.back()));
        }
        const uint32_t q = t % n_pairs;
        tokens.push_back(query_token(keys[q]));
        const RunResult r = engine.run(tokens);
        m.add(r, values[q]);
    }
    m.normalize();
    return m;
}

Metric eval_retention(const Config & cfg, uint32_t horizon, uint32_t trials,
                      uint64_t seed0) {
    Metric m;
    for (uint32_t t = 0; t < trials; ++t) {
        const uint64_t seed = seed0 + 1000u * (t + 1u);
        Engine engine(cfg);
        std::vector<std::vector<double>> tokens;
        const std::vector<double> target_key = key_vector(seed, 0);
        const std::vector<double> target_value = value_vector(seed, 0);
        tokens.push_back(pair_token(target_key, target_value));
        for (uint32_t i = 0; i < horizon; ++i) {
            tokens.push_back(pair_token(key_vector(seed, 10 + i),
                                        value_vector(seed, 10 + i)));
        }
        tokens.push_back(query_token(target_key));
        const RunResult r = engine.run(tokens);
        m.add(r, target_value);
    }
    m.normalize();
    return m;
}

Metric eval_repeated(const Config & cfg, uint32_t period, uint32_t repeats,
                     uint32_t trials, uint64_t seed0) {
    Metric m;
    for (uint32_t t = 0; t < trials; ++t) {
        const uint64_t seed = seed0 + 7000u * (t + 1u);
        Engine engine(cfg);
        std::vector<std::vector<double>> tokens;
        std::vector<std::vector<double>> keys;
        std::vector<std::vector<double>> values;
        for (uint32_t i = 0; i < period; ++i) {
            keys.push_back(key_vector(seed, i));
            values.push_back(value_vector(seed, i));
        }
        for (uint32_t r = 0; r < repeats; ++r) {
            for (uint32_t i = 0; i < period; ++i) {
                tokens.push_back(pair_token(keys[i], values[i]));
            }
        }
        const uint32_t q = t % period;
        tokens.push_back(query_token(keys[q]));
        const RunResult r = engine.run(tokens);
        m.add(r, values[q]);
    }
    m.normalize();
    return m;
}

Metric eval_unseen(const Config & cfg, uint32_t trials, uint64_t seed0) {
    Metric m;
    for (uint32_t t = 0; t < trials; ++t) {
        const uint64_t seed = seed0 + 31u * (t + 1u);
        Engine engine(cfg);
        std::vector<std::vector<double>> tokens;
        for (uint32_t i = 0; i < 4; ++i) {
            tokens.push_back(pair_token(key_vector(seed, i), value_vector(seed, i)));
        }
        tokens.push_back(query_token(key_vector(seed, 99))); // never stored
        const std::vector<double> target = value_vector(seed, 99);
        const RunResult r = engine.run(tokens);
        m.add(r, target);
    }
    m.normalize();
    return m;
}

// Re-runs every arm on the same streams with the same total work budget
// (the max natural work of the arms) and fills leftover budget with extra
// core passes. This is the matched-work-budget comparison.
std::vector<Metric> eval_recall_matched(const std::vector<Arm> & arms,
                                       uint32_t n_pairs, uint32_t trials,
                                       uint64_t seed0) {
    std::vector<Metric> out(arms.size());
    for (uint32_t t = 0; t < trials; ++t) {
        const uint64_t seed = seed0 + t;
        std::vector<std::vector<double>> tokens;
        std::vector<std::vector<double>> keys;
        std::vector<std::vector<double>> values;
        for (uint32_t i = 0; i < n_pairs; ++i) {
            keys.push_back(key_vector(seed, i));
            values.push_back(value_vector(seed, i));
            tokens.push_back(pair_token(keys.back(), values.back()));
        }
        const uint32_t q = t % n_pairs;
        tokens.push_back(query_token(keys[q]));

        uint64_t max_work = 0;
        std::vector<uint64_t> natural(arms.size(), 0);
        for (size_t a = 0; a < arms.size(); ++a) {
            Engine engine(arms[a].cfg);
            const RunResult r = engine.run(tokens);
            natural[a] = r.receipt.work_units;
            max_work = std::max(max_work, natural[a]);
        }
        for (size_t a = 0; a < arms.size(); ++a) {
            Config cfg = arms[a].cfg;
            cfg.budget_work_units = max_work;
            cfg.fill_budget = true;
            Engine engine(cfg);
            const RunResult r = engine.run(tokens);
            out[a].add(r, values[q]);
        }
    }
    for (Metric & m : out) {
        m.normalize();
    }
    return out;
}

// -----------------------------------------------------------------------------
// Printing
// -----------------------------------------------------------------------------

void print_metric(const char * task, const char * arm, const Metric & m) {
    std::printf("  %-14s %-20s cos=% .4f mse=% .4f hit=%.2f work=%8.0f wr=%6.1f rd=%6.1f fail=%d\n",
                task, arm, m.cosine, m.mse, m.hit, m.work, m.writes, m.reads, m.failed);
}

// -----------------------------------------------------------------------------
// Structural, guard, determinism and tamper tests
// -----------------------------------------------------------------------------

void test_boundary_and_vocabulary() {
    const std::string notice = boundary_notice();
    CHECK(notice.find("CLASSICAL") != std::string::npos);
    CHECK(notice.find("no time-crystal") != std::string::npos);
    CHECK(std::string(status_tag(Status::Ok)) == "OK");
    CHECK(std::string(status_tag(Status::NoData)).rfind("NODATA:", 0) == 0);
    CHECK(std::string(status_tag(Status::GuardTripped)).rfind("RED:", 0) == 0);
    CHECK(sha256_hex("").size() == 64);
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_config_validation() {
    std::string reason;
    CHECK(cyber_llama::mtl::validate_config(base_config(), &reason) == Status::Ok);
    Config odd = base_config();
    odd.dim = 33;
    CHECK(cyber_llama::mtl::validate_config(odd, &reason) == Status::InvalidArgument);
    CHECK(reason == "dim-must-be-even-in-range");
    Config bad_step = base_config();
    bad_step.fast_step = 0.0;
    CHECK(cyber_llama::mtl::validate_config(bad_step, &reason) == Status::InvalidArgument);
    Config bad_phase = base_config();
    bad_phase.phase_harmonics = 0;
    CHECK(cyber_llama::mtl::validate_config(bad_phase, &reason) == Status::InvalidArgument);
    Config bad_decay = base_config();
    bad_decay.mem_decay = 1.5;
    CHECK(cyber_llama::mtl::validate_config(bad_decay, &reason) == Status::InvalidArgument);

    Engine invalid(odd);
    CHECK(!invalid.valid());
    const RunResult r = invalid.run({zeros(kDim)});
    CHECK(r.status == Status::InvalidArgument);
}

void test_token_errors() {
    Engine engine(base_config());
    RunResult r = engine.run({});
    CHECK(r.status == Status::NoData);
    CHECK(verify_receipt(r.receipt));

    Engine e2(base_config());
    r = e2.run({zeros(kDim - 2)});
    CHECK(r.status == Status::ShapeMismatch);

    std::vector<double> nan_token = zeros(kDim);
    nan_token[3] = std::nan("");
    Engine e3(base_config());
    r = e3.run({nan_token});
    CHECK(r.status == Status::NonFinite);
    CHECK(verify_receipt(r.receipt));
}

void test_norm_guard_rollback() {
    Config cfg = arm_full().cfg;
    cfg.state_max_norm = 1e-9; // any non-zero hidden state trips the guard
    Engine strict(cfg);
    const std::vector<double> h0 = strict.hidden();
    const std::vector<double> m0 = strict.memory();
    const RunResult bad = strict.run({pair_token(key_vector(2, 0), value_vector(2, 0))});
    CHECK(bad.status == Status::GuardTripped);
    CHECK(bad.receipt.rolled_back);
    CHECK(bad.receipt.guard_trips == 1);
    CHECK(strict.hidden() == h0);
    CHECK(strict.memory() == m0);
    CHECK(verify_receipt(bad.receipt));
}

void test_overflow_guard_rollback() {
    Config cfg = arm_full().cfg;
    cfg.mem_max_norm = 1e308; // no clipping; the second huge write overflows
    Engine engine(cfg);
    const RunResult warm = engine.run(
        {pair_token(key_vector(5, 0), value_vector(5, 0))});
    CHECK(warm.status == Status::Ok);
    const std::vector<double> h0 = engine.hidden();
    const std::vector<double> m0 = engine.memory();
    CHECK(!h0.empty());
    std::vector<double> huge = zeros(kDim);
    for (uint32_t i = 0; i < kHalf; ++i) {
        huge[i] = 1.0;
        huge[kHalf + i] = 1e308;
    }
    const RunResult r = engine.run({huge, huge});
    CHECK(r.status == Status::GuardTripped);
    CHECK(r.receipt.rolled_back);
    CHECK(engine.hidden() == h0);
    CHECK(engine.memory() == m0);
}

void test_memory_clip() {
    Config cfg = arm_full().cfg;
    cfg.mem_max_norm = 8.0;
    cfg.mem_read_max_norm = 1.0;
    Engine engine(cfg);
    std::vector<double> big = zeros(kDim);
    for (uint32_t i = 0; i < kHalf; ++i) {
        big[i] = 1.0;
        big[kHalf + i] = 100.0;
    }
    const RunResult r = engine.run({big});
    CHECK(r.status == Status::Ok);
    CHECK(r.receipt.memory_clips > 0);
    CHECK(r.receipt.read_clips > 0);
    CHECK(r.receipt.memory_norm <= cfg.mem_max_norm * (1.0 + 1e-9));
}

void test_budget_fill() {
    Config cfg = arm_plain().cfg;
    Engine natural(cfg);
    const RunResult r0 = natural.run({pair_token(key_vector(6, 0), value_vector(6, 0))});
    CHECK(r0.status == Status::Ok);
    cfg.budget_work_units = r0.receipt.work_units + 10000;
    cfg.fill_budget = true;
    Engine filled(cfg);
    const RunResult r1 = filled.run({pair_token(key_vector(6, 0), value_vector(6, 0))});
    CHECK(r1.status == Status::Ok);
    CHECK(r1.receipt.work_units > r0.receipt.work_units);
    CHECK(r1.receipt.work_units <= cfg.budget_work_units);
    CHECK(r1.receipt.inner_passes_run > r0.receipt.inner_passes_run);
}

void test_budget_halt() {
    Config cfg = arm_full().cfg;
    cfg.budget_work_units = (2ULL * kDim * kDim + kDim) * 2u; // exactly two core passes
    Engine engine(cfg);
    const RunResult r = engine.run({pair_token(key_vector(3, 0), value_vector(3, 0))});
    CHECK(r.status == Status::BudgetExceeded);
    CHECK(r.receipt.budget_halts == 1);
    CHECK(r.receipt.work_units <= cfg.budget_work_units);
    CHECK(r.receipt.inner_passes_run == 2);
    CHECK(verify_receipt(r.receipt));
}

void test_residual_halt() {
    Config cfg = arm_full().cfg;
    cfg.residual_tol = 1e9; // every residual is below this
    cfg.max_residual_halts = 1;
    Engine engine(cfg);
    const RunResult r = engine.run({pair_token(key_vector(4, 0), value_vector(4, 0))});
    CHECK(r.status == Status::Ok);
    CHECK(r.receipt.residual_halts >= 1);
    CHECK(r.receipt.loops_run < cfg.n_loops);
}

void test_determinism_and_tamper() {
    const Config cfg = arm_full().cfg;
    const std::vector<std::vector<double>> tokens = {
        pair_token(key_vector(9, 0), value_vector(9, 0)),
        pair_token(key_vector(9, 1), value_vector(9, 1)),
        query_token(key_vector(9, 0)),
    };
    Engine a(cfg);
    Engine b(cfg);
    const RunResult ra = a.run(tokens);
    const RunResult rb = b.run(tokens);
    CHECK(ra.status == Status::Ok);
    CHECK(ra.receipt.sha256 == rb.receipt.sha256);
    CHECK(ra.output == rb.output);
    CHECK(ra.receipt.canonical_bytes == rb.receipt.canonical_bytes);
    CHECK(verify_receipt(ra.receipt));

    Config other = cfg;
    other.seed ^= 0xabcdefULL;
    Engine c(other);
    const RunResult rc = c.run(tokens);
    CHECK(rc.receipt.sha256 != ra.receipt.sha256);
    CHECK(rc.output != ra.output);

    Receipt tampered = ra.receipt;
    tampered.canonical_bytes += "x";
    CHECK(!verify_receipt(tampered));

    Receipt tampered2 = ra.receipt;
    tampered2.sha256[0] = (tampered2.sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_receipt(tampered2));

    Receipt empty;
    CHECK(!verify_receipt(empty));

    // reset() must reproduce a fresh engine exactly.
    Engine reused(cfg);
    const RunResult r_first = reused.run(tokens);
    reused.reset();
    const RunResult r_second = reused.run(tokens);
    CHECK(r_first.receipt.sha256 == r_second.receipt.sha256);
    CHECK(r_first.output == r_second.output);
}

void test_phase_controls_differ() {
    // Static phase changes the gates once; multi-frequency changes them per
    // loop. Both must produce valid receipts and differ from the Off arm.
    const std::vector<std::vector<double>> tokens = {
        pair_token(key_vector(11, 0), value_vector(11, 0)),
        query_token(key_vector(11, 0)),
    };
    Engine off(arm_memory_only().cfg);
    Engine stat(arm_static().cfg);
    Engine multi(arm_full().cfg);
    const RunResult ro = off.run(tokens);
    const RunResult rs = stat.run(tokens);
    const RunResult rm = multi.run(tokens);
    CHECK(ro.status == Status::Ok);
    CHECK(rs.status == Status::Ok);
    CHECK(rm.status == Status::Ok);
    CHECK(ro.receipt.sha256 != rs.receipt.sha256);
    CHECK(rs.receipt.sha256 != rm.receipt.sha256);
}

} // namespace

int main() {
    std::printf("multi_timescale_loop: %s\n", boundary_notice());

    test_boundary_and_vocabulary();
    test_config_validation();
    test_token_errors();
    test_norm_guard_rollback();
    test_overflow_guard_rollback();
    test_memory_clip();
    test_budget_halt();
    test_budget_fill();
    test_residual_halt();
    test_determinism_and_tamper();
    test_phase_controls_differ();

    const uint32_t trials = 12;
    const std::vector<Arm> arms = all_arms();
    const size_t n_arms = arms.size();
    // all_arms() order.
    const size_t kFull = 0, kMemOnly = 1, kPhaseOnly = 2, kPlain = 3;
    const size_t kStatic = 4, kMemCadence = 5;

    std::printf("\nSYNTHETIC task measurements (dim=%u, loops=6, inner=3, %u trials):\n",
                kDim, trials);
    std::printf("all arms share one Config footprint (dim/loops/passes/adapter bank),\n");
    std::printf("so parameter and state bytes are matched by construction.\n");
    std::printf("%-14s %-20s %s\n", "task", "arm", "metrics");

    std::vector<Metric> recall(n_arms), retention(n_arms), repeat(n_arms), unseen(n_arms);
    for (size_t i = 0; i < n_arms; ++i) {
        recall[i] = eval_recall(arms[i].cfg, 4, trials, 100);
        print_metric("recall-n4", arms[i].name, recall[i]);
    }
    for (size_t i = 0; i < n_arms; ++i) {
        Config cfg = arms[i].cfg;
        cfg.floquet_subharmonic = cfg.n_loops; // one write per token when cadence is on
        retention[i] = eval_retention(cfg, 16, trials, 200);
        print_metric("retain-h16", arms[i].name, retention[i]);
    }
    for (size_t i = 0; i < n_arms; ++i) {
        repeat[i] = eval_repeated(arms[i].cfg, 4, 4, trials, 300);
        print_metric("repeat-p4-r4", arms[i].name, repeat[i]);
    }
    for (size_t i = 0; i < n_arms; ++i) {
        unseen[i] = eval_unseen(arms[i].cfg, trials, 400);
        print_metric("unseen-query", arms[i].name, unseen[i]);
    }

    // -------------------------------------------------------------------------
    // Calibrated claims. Margins are wide compared with the measured gaps.
    // -------------------------------------------------------------------------
    // Associative recall: memory is the driver. Full and memory-only beat the
    // no-memory controls by a wide margin; full vs memory-only is parity.
    CHECK(recall[kFull].cosine > 0.75);
    CHECK(recall[kMemOnly].cosine > 0.75);
    CHECK(recall[kPlain].cosine < 0.20);
    CHECK(recall[kPhaseOnly].cosine < 0.20);
    CHECK(recall[kFull].cosine > recall[kPlain].cosine + 0.5);
    CHECK(recall[kFull].cosine > recall[kPhaseOnly].cosine + 0.5);
    CHECK(std::fabs(recall[kFull].cosine - recall[kMemOnly].cosine) < 0.10);

    // Long-horizon retention: the subharmonic write cadence (full / static /
    // memory+cadence) preserves the early association; write-every-loop
    // memory-only decays it. This is the measured phase/cadence gain.
    CHECK(retention[kFull].cosine > 0.45);
    CHECK(retention[kFull].cosine > retention[kMemOnly].cosine + 0.15);
    CHECK(retention[kFull].cosine > retention[kPlain].cosine + 0.4);
    CHECK(retention[kMemOnly].cosine > retention[kPlain].cosine + 0.1);
    CHECK(std::fabs(retention[kFull].cosine - retention[kMemCadence].cosine) < 0.10);

    // Repeated pattern: memory again, with parity between full and memory-only.
    CHECK(repeat[kFull].cosine > 0.7);
    CHECK(repeat[kMemOnly].cosine > 0.7);
    CHECK(repeat[kPlain].cosine < 0.2);
    CHECK(std::fabs(repeat[kFull].cosine - repeat[kMemOnly].cosine) < 0.10);

    // Honest negative control: a never-stored query must not retrieve.
    for (size_t i = 0; i < n_arms; ++i) {
        CHECK(unseen[i].cosine < 0.30);
    }

    // Honest parity: multi-frequency phase features vs the static-phase
    // control on these tasks (not a significant gain).
    CHECK(std::fabs(recall[kFull].cosine - recall[kStatic].cosine) < 0.10);
    CHECK(std::fabs(retention[kFull].cosine - retention[kStatic].cosine) < 0.10);

    // -------------------------------------------------------------------------
    // Capacity curve
    // -------------------------------------------------------------------------
    std::printf("\ncapacity curve (recall cosine vs number of stored pairs):\n");
    double cap1 = 0.0, cap16 = 0.0;
    for (uint32_t n : {1u, 2u, 4u, 8u, 16u}) {
        const Metric f = eval_recall(arm_full().cfg, n, trials, 500);
        const Metric mo = eval_recall(arm_memory_only().cfg, n, trials, 500);
        const Metric pl = eval_recall(arm_plain().cfg, n, trials, 500);
        std::printf("  pairs=%2u full=%.4f memory-only=%.4f plain=%.4f\n", n, f.cosine,
                    mo.cosine, pl.cosine);
        if (n == 1u) cap1 = f.cosine;
        if (n == 16u) cap16 = f.cosine;
    }
    CHECK(cap1 > 0.9);
    CHECK(cap1 > cap16 + 0.2); // bounded-capacity degradation is real
    CHECK(cap16 > 0.4);

    // -------------------------------------------------------------------------
    // Matched-work-budget recall
    // -------------------------------------------------------------------------
    std::printf("\nmatched-work-budget recall (all arms at the max natural work):\n");
    const std::vector<Metric> matched = eval_recall_matched(arms, 4, trials, 100);
    for (size_t i = 0; i < n_arms; ++i) {
        print_metric("recall-n4-bud", arms[i].name, matched[i]);
    }
    CHECK(matched[kFull].cosine > 0.70);
    CHECK(matched[kFull].cosine > matched[kPlain].cosine + 0.5);
    CHECK(matched[kFull].cosine > matched[kPhaseOnly].cosine + 0.5);

    // -------------------------------------------------------------------------
    // Subharmonic cadence trade-off (writes per outer loop)
    // -------------------------------------------------------------------------
    std::printf("\ncadence trade-off (full arm, subharmonic K; lower K = more writes):\n");
    double ret_k1 = 0.0, ret_k6 = 0.0;
    for (uint32_t k : {1u, 2u, 3u, 6u}) {
        Config cfg = arm_full().cfg;
        cfg.floquet_subharmonic = k;
        const Metric rec = eval_recall(cfg, 4, trials, 100);
        const Metric ret = eval_retention(cfg, 16, trials, 200);
        std::printf("  K=%u recall=%.4f retention=%.4f writes=%.1f reads=%.1f\n", k,
                    rec.cosine, ret.cosine, ret.writes, ret.reads);
        if (k == 1u) ret_k1 = ret.cosine;
        if (k == 6u) ret_k6 = ret.cosine;
    }
    CHECK(ret_k6 > ret_k1 + 0.15);

    std::printf("\n%d checks passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
