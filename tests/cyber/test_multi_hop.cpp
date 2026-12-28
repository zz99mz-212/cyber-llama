// Clean-room C++17 unit test for cyber_llama::multi_hop (classical CPU only).
// No external framework; links only the C++ standard library.

#include "cyber_llama/multi_hop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::multi_hop;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

double l2_error(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) {
        return 1.0e9;
    }
    long double acc = 0.0L;
    for (size_t i = 0; i < a.size(); ++i) {
        const long double d = static_cast<long double>(a[i]) -
                              static_cast<long double>(b[i]);
        acc += d * d;
    }
    return static_cast<double>(std::sqrt(acc));
}

bool bitwise_equal(const std::vector<double> & a, const std::vector<double> & b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

bool is_sha256_hex(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

// Toy compositional layer operator T: smooth contractive coupling across 4
// channels (row abs-sum 0.9, tanh derivative <= 1 => Lipschitz <= 0.9).
LatentWorkspace toy_T(const LatentWorkspace & in) {
    LatentWorkspace out;
    out.data.resize(in.data.size());
    const size_t d = in.data.size();
    for (size_t i = 0; i < d; ++i) {
        const double v = 0.5 * in.data[i]
                       + 0.3 * in.data[(i + 1) % d]
                       + 0.1 * in.data[(i + 2) % d];
        out.data[i] = std::tanh(v);
    }
    return out;
}

HopExecutor toy_executor(int * calls = nullptr, Status forced = Status::Ok) {
    return [calls, forced](const LatentWorkspace & in,
                           const std::vector<LayerWindow> & windows,
                           int32_t /*hop_index*/,
                           LatentWorkspace & out,
                           double * out_contraction) -> Status {
        if (calls != nullptr) {
            ++(*calls);
        }
        if (forced != Status::Ok) {
            return forced;
        }
        // The toy executor is only defined for a non-empty ordered window set.
        if (windows.empty()) {
            return Status::LayerWindowInvalid;
        }
        out = toy_T(in);
        if (out_contraction != nullptr) {
            *out_contraction = 0.9;
        }
        return Status::Ok;
    };
}

HopSchedule make_schedule(int hops, int layers_per_hop = 2) {
    HopSchedule s;
    s.hops.resize(static_cast<size_t>(hops));
    for (int h = 0; h < hops; ++h) {
        LayerWindow w;
        w.first_layer = h * layers_per_hop;
        w.last_layer_exclusive = (h + 1) * layers_per_hop;
        if (h == 0) {
            w.gated_kv = true; // first hop appends gated KV
        } else {
            w.shared_kv = true; // later hops reuse shared KV
        }
        s.hops[static_cast<size_t>(h)].push_back(w);
    }
    return s;
}

MultiHopConfig make_config(int max_hops, int min_hops = 1) {
    MultiHopConfig cfg;
    cfg.schedule = make_schedule(max_hops);
    cfg.halt.max_hops = max_hops;
    cfg.halt.min_hops = min_hops;
    cfg.guards.enforce_norm = true;
    cfg.guards.min_norm = 0.0;
    cfg.guards.max_norm = 1.0e6;
    cfg.guards.enforce_contraction = true;
    cfg.guards.max_contraction = 1.0;
    cfg.guards.contraction_slack = 1.0e-6;
    cfg.kv_budget.base_kv_bytes = 1000;
    cfg.kv_budget.shared_kv_bytes = 100;
    cfg.kv_budget.gated_kv_bytes = 100; // ratio 1.2
    cfg.kv_max_ratio = kDefaultKvMaxRatio;
    return cfg;
}

LatentWorkspace make_input(std::initializer_list<double> xs) {
    LatentWorkspace w;
    w.data.assign(xs.begin(), xs.end());
    return w;
}

void test_sha256_vectors() {
    std::printf("[SECTION] sha256_known_vectors\n");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    std::string long_msg(1000u, 'a');
    CHECK(sha256_hex(long_msg) ==
          "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    CHECK(sha256_hex("abc") == sha256_hex(std::string("abc")));
}

void test_k1_control_parity() {
    std::printf("[SECTION] k1_control_parity\n");
    const LatentWorkspace input = make_input({0.4, -0.7, 0.2, 0.9});
    const LatentWorkspace direct = toy_T(input);
    MultiHopConfig cfg = make_config(1, 1);
    int calls = 0;
    const MultiHopReceipt r = run_multi_hop(input, cfg, toy_executor(&calls));
    CHECK(r.status == Status::Ok);
    CHECK(r.hops_executed == 1);
    CHECK(calls == 1);
    CHECK(!r.halted_early);
    CHECK(r.telemetry.size() == 1u);
    CHECK(bitwise_equal(r.final_state.data, direct.data));
    CHECK(l2_error(r.final_state.data, direct.data) == 0.0);
    CHECK(is_sha256_hex(r.receipt_sha256));
    CHECK(is_sha256_hex(r.telemetry_sha256));
}

void test_compositional_gain() {
    std::printf("[SECTION] compositional_depth_gain\n");
    const LatentWorkspace input = make_input({0.8, -0.35, 0.55, 0.1});
    // Target is the two-stage composition T(T(x)).
    const LatentWorkspace target = toy_T(toy_T(input));

    MultiHopConfig cfg1 = make_config(1, 1);
    const MultiHopReceipt r1 = run_multi_hop(input, cfg1, toy_executor());
    CHECK(r1.status == Status::Ok);
    const double err1 = l2_error(r1.final_state.data, target.data);

    MultiHopConfig cfg2 = make_config(2, 2);
    const MultiHopReceipt r2 = run_multi_hop(input, cfg2, toy_executor());
    CHECK(r2.status == Status::Ok);
    CHECK(r2.hops_executed == 2);
    const double err2 = l2_error(r2.final_state.data, target.data);

    std::printf("  K=1 err=%.6e  K=2 err=%.6e\n", err1, err2);
    CHECK_MSG(err1 > 1.0e-2, "single-hop should miss two-step composition");
    CHECK_MSG(err2 <= 1.0e-12, "two-hop latent carry should match composition");
    CHECK(err2 < err1 * 1.0e-6);
}

void test_adaptive_halt() {
    std::printf("[SECTION] adaptive_halt\n");
    const LatentWorkspace input = make_input({0.3, 0.6, -0.2, 0.4});

    MultiHopConfig cfg = make_config(4, 1);
    const SignalEvaluator confident = [](const LatentWorkspace &,
                                         const LatentWorkspace &,
                                         int32_t) -> HaltSignals {
        HaltSignals s;
        s.residual = 0.0005;
        s.entropy = 0.1;
        s.margin = 0.9;
        s.verifier = 0.99;
        return s;
    };
    const SignalEvaluator uncertain = [](const LatentWorkspace &,
                                         const LatentWorkspace &,
                                         int32_t) -> HaltSignals {
        HaltSignals s;
        s.residual = 0.2;
        s.entropy = 0.8;
        s.margin = 0.2;
        s.verifier = 0.1;
        return s;
    };
    const MultiHopReceipt rc = run_multi_hop(input, cfg, toy_executor(), confident);
    CHECK(rc.status == Status::Ok);
    CHECK(rc.hops_executed == 1);
    CHECK(rc.halted_early);
    CHECK(rc.halt_reason == "confidence");
    CHECK(rc.telemetry.size() == 1u && rc.telemetry[0].halted_after);

    const MultiHopReceipt ru = run_multi_hop(input, cfg, toy_executor(), uncertain);
    CHECK(ru.status == Status::Ok);
    CHECK(ru.hops_executed == 4);
    CHECK(!ru.halted_early);
    CHECK(ru.halt_reason == "max_hops");
    CHECK(rc.hops_executed < ru.hops_executed);

    // min_hops prevents halting after hop 1 even when signals are confident.
    MultiHopConfig cfg_min2 = make_config(4, 2);
    const MultiHopReceipt rm = run_multi_hop(input, cfg_min2, toy_executor(), confident);
    CHECK(rm.status == Status::Ok);
    CHECK(rm.hops_executed == 2);
    CHECK(rm.halted_early);
    CHECK(rm.halt_reason == "confidence");

    // Default signal evaluator leaves verifier at 0 (typed absence): with the
    // default verifier threshold 0.5 it cannot self-certify confidence.
    const MultiHopReceipt rd = run_multi_hop(input, cfg, toy_executor());
    CHECK(rd.status == Status::Ok);
    CHECK(rd.hops_executed == 4);
    CHECK(!rd.halted_early);
    CHECK(rd.telemetry.size() == 4u);
    for (const HopTelemetry & t : rd.telemetry) {
        CHECK(t.verifier == 0.0);
    }
}

void test_guards() {
    std::printf("[SECTION] norm_and_contraction_guards\n");
    const LatentWorkspace input = make_input({0.5, -0.4, 0.3, 0.2});
    const double in_norm = input.l2_norm();

    // Preservation across 4 contractive hops.
    MultiHopConfig cfg = make_config(4, 4);
    cfg.guards.max_norm = 2.0;
    const MultiHopReceipt r = run_multi_hop(input, cfg, toy_executor());
    CHECK(r.status == Status::Ok);
    CHECK(r.hops_executed == 4);
    CHECK(r.telemetry.size() == 4u);
    for (const HopTelemetry & t : r.telemetry) {
        CHECK(t.post_norm <= t.pre_norm + 1.0e-12);
        CHECK(t.empirical_contraction <= 1.0 + 1.0e-12);
        CHECK(t.post_norm <= cfg.guards.max_norm);
    }
    CHECK(r.final_norm <= in_norm + 1.0e-12);
    CHECK(r.final_norm > 0.0);

    // Norm guard: an expansive executor trips max_norm.
    MultiHopConfig cfg_norm = make_config(2, 1);
    cfg_norm.guards.max_norm = 2.0;
    cfg_norm.guards.enforce_contraction = false;
    auto scale8 = [](const LatentWorkspace & in, const std::vector<LayerWindow> &,
                     int32_t, LatentWorkspace & out, double * rep) -> Status {
        out.data.resize(in.data.size());
        for (size_t i = 0; i < in.data.size(); ++i) {
            out.data[i] = in.data[i] * 8.0;
        }
        if (rep != nullptr) {
            *rep = -1.0;
        }
        return Status::Ok;
    };
    const MultiHopReceipt rn = run_multi_hop(input, cfg_norm, scale8);
    CHECK(rn.status == Status::NormGuardViolation);
    CHECK(rn.hops_executed == 0);
    CHECK(rn.halt_reason == "error:norm-guard");
    CHECK(std::string(status_reason(rn.status)) == "NODATA:norm-guard");

    // Contraction guard via empirical norm ratio (1.2 > 1.0).
    MultiHopConfig cfg_con = make_config(2, 1);
    auto scale12 = [](const LatentWorkspace & in, const std::vector<LayerWindow> &,
                      int32_t, LatentWorkspace & out, double * rep) -> Status {
        out.data.resize(in.data.size());
        for (size_t i = 0; i < in.data.size(); ++i) {
            out.data[i] = in.data[i] * 1.2;
        }
        if (rep != nullptr) {
            *rep = 1.2;
        }
        return Status::Ok;
    };
    const MultiHopReceipt rcon = run_multi_hop(input, cfg_con, scale12);
    CHECK(rcon.status == Status::ContractionGuardViolation);
    CHECK(rcon.hops_executed == 0);
    CHECK(std::string(status_reason(rcon.status)) == "NODATA:contraction-guard");

    // Reported contraction alone can trip the guard even if empirical shrinks.
    auto overreport = [](const LatentWorkspace & in, const std::vector<LayerWindow> &,
                         int32_t, LatentWorkspace & out, double * rep) -> Status {
        out = toy_T(in);
        if (rep != nullptr) {
            *rep = 1.1;
        }
        return Status::Ok;
    };
    const MultiHopReceipt rrep = run_multi_hop(input, cfg_con, overreport);
    CHECK(rrep.status == Status::ContractionGuardViolation);
    CHECK(rrep.hops_executed == 0);
}

void test_nonfinite_and_failures() {
    std::printf("[SECTION] nonfinite_typed_failures\n");
    MultiHopConfig cfg = make_config(2, 1);
    int calls = 0;
    LatentWorkspace bad = make_input({0.5, 0.2, 0.1, 0.3});
    bad.data[1] = std::numeric_limits<double>::quiet_NaN();
    const MultiHopReceipt rn = run_multi_hop(bad, cfg, toy_executor(&calls));
    CHECK(rn.status == Status::NonFinite);
    CHECK(rn.hops_executed == 0);
    CHECK(calls == 0);
    CHECK(std::string(status_reason(rn.status)) == "NODATA:non-finite");
    CHECK(rn.halt_reason == "error:non-finite");

    LatentWorkspace inf_in = make_input({0.1, 0.2, 0.3, 0.4});
    inf_in.data[3] = std::numeric_limits<double>::infinity();
    const MultiHopReceipt ri = run_multi_hop(inf_in, cfg, toy_executor(&calls));
    CHECK(ri.status == Status::NonFinite);
    CHECK(calls == 0);

    // Non-finite output from executor fails closed.
    const LatentWorkspace ok_in = make_input({0.1, 0.2, 0.3, 0.4});
    auto inf_out = [](const LatentWorkspace & in, const std::vector<LayerWindow> &,
                      int32_t, LatentWorkspace & out, double * rep) -> Status {
        out.data.resize(in.data.size(), 0.0);
        out.data[0] = std::numeric_limits<double>::infinity();
        if (rep != nullptr) {
            *rep = 0.5;
        }
        return Status::Ok;
    };
    const MultiHopReceipt ro = run_multi_hop(ok_in, cfg, inf_out);
    CHECK(ro.status == Status::NonFinite);
    CHECK(ro.hops_executed == 0);
    CHECK(ro.telemetry.empty());

    // Executor failure propagates typed status.
    const MultiHopReceipt re =
        run_multi_hop(ok_in, cfg, toy_executor(nullptr, Status::ExecutorFailure));
    CHECK(re.status == Status::ExecutorFailure);
    CHECK(re.hops_executed == 0);
    CHECK(re.halt_reason == "error:executor-failure");

    // Non-finite signal fails closed.
    auto nan_signal = [](const LatentWorkspace &, const LatentWorkspace &,
                         int32_t) -> HaltSignals {
        HaltSignals s;
        s.residual = std::numeric_limits<double>::quiet_NaN();
        return s;
    };
    const MultiHopReceipt rs = run_multi_hop(ok_in, cfg, toy_executor(), nan_signal);
    CHECK(rs.status == Status::NonFinite);
    CHECK(rs.hops_executed == 0);
}

void test_kv_budget_refusal() {
    std::printf("[SECTION] kv_budget_refusal\n");
    KvBudgetMetadata exact;
    exact.base_kv_bytes = 1000;
    exact.shared_kv_bytes = 100;
    exact.gated_kv_bytes = 150;
    CHECK(exact.total_kv_bytes() == 1250u);
    CHECK(exact.ratio() == 1.25L);
    CHECK(check_kv_budget(exact) == Status::Ok);

    KvBudgetMetadata over = exact;
    over.gated_kv_bytes = 151;
    CHECK(check_kv_budget(over) == Status::BudgetRefused);
    CHECK(std::string(status_reason(Status::BudgetRefused)) ==
          "NODATA:kv-budget-exceeded");
    CHECK(check_kv_budget(exact, 1.2) == Status::BudgetRefused);

    KvBudgetMetadata zero;
    CHECK(check_kv_budget(zero) == Status::InvalidArgument);
    KvBudgetMetadata overflow;
    overflow.base_kv_bytes = 100;
    overflow.shared_kv_bytes = UINT64_MAX;
    CHECK(check_kv_budget(overflow) == Status::InvalidArgument);

    // Refused budget must prevent any executor call.
    MultiHopConfig cfg = make_config(2, 1);
    cfg.kv_budget = over;
    int calls = 0;
    const LatentWorkspace input = make_input({0.2, 0.3, 0.4, 0.5});
    const MultiHopReceipt r = run_multi_hop(input, cfg, toy_executor(&calls));
    CHECK(r.status == Status::BudgetRefused);
    CHECK(r.hops_executed == 0);
    CHECK(calls == 0);
    CHECK(r.halt_reason == "error:kv-budget-exceeded");
}

void test_schedule_validation() {
    std::printf("[SECTION] schedule_validation\n");
    const LatentWorkspace input = make_input({0.2, 0.3, 0.4, 0.5});
    MultiHopConfig cfg = make_config(2, 1);

    // overlapping windows within one hop
    MultiHopConfig overlap = make_config(2, 1);
    LayerWindow wa;
    wa.first_layer = 0;
    wa.last_layer_exclusive = 3;
    LayerWindow wb;
    wb.first_layer = 2;
    wb.last_layer_exclusive = 4;
    overlap.schedule.hops[0] = {wa, wb};
    const MultiHopReceipt r1 = run_multi_hop(input, overlap, toy_executor());
    CHECK(r1.status == Status::LayerWindowInvalid);

    // both shared and gated flags
    MultiHopConfig both = make_config(2, 1);
    both.schedule.hops[0][0].gated_kv = true;
    both.schedule.hops[0][0].shared_kv = true;
    const MultiHopReceipt r2 = run_multi_hop(input, both, toy_executor());
    CHECK(r2.status == Status::LayerWindowInvalid);

    // schedule length mismatch with max_hops
    MultiHopConfig mismatch = make_config(2, 1);
    mismatch.halt.max_hops = 1;
    mismatch.halt.min_hops = 1;
    const MultiHopReceipt r3 = run_multi_hop(input, mismatch, toy_executor());
    CHECK(r3.status == Status::InvalidArgument);

    // empty validator directly
    HopSchedule empty;
    CHECK(empty.validate() == Status::InvalidArgument);
    cfg.schedule.validate();
    CHECK(cfg.schedule.validate() == Status::Ok);
}

void test_deterministic_receipts() {
    std::printf("[SECTION] deterministic_receipts\n");
    const LatentWorkspace input = make_input({0.12, -0.34, 0.56, -0.78});
    MultiHopConfig cfg = make_config(3, 1);
    const SignalEvaluator eval = [](const LatentWorkspace &, const LatentWorkspace &,
                                    int32_t hop) -> HaltSignals {
        HaltSignals s;
        s.residual = 0.001 * static_cast<double>(hop + 1);
        s.entropy = 0.25;
        s.margin = 0.7;
        s.verifier = 0.8;
        return s;
    };
    const MultiHopReceipt a = run_multi_hop(input, cfg, toy_executor(), eval);
    const MultiHopReceipt b = run_multi_hop(input, cfg, toy_executor(), eval);
    CHECK(a.status == Status::Ok);
    CHECK(b.status == Status::Ok);
    CHECK(a.hops_executed == b.hops_executed);
    CHECK(a.halted_early == b.halted_early);
    CHECK(a.halt_reason == b.halt_reason);
    CHECK(a.telemetry.size() == b.telemetry.size());
    CHECK(bitwise_equal(a.final_state.data, b.final_state.data));
    CHECK(a.telemetry_sha256 == b.telemetry_sha256);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(is_sha256_hex(a.receipt_sha256));
    CHECK(a.receipt_sha256 == compute_receipt_sha256(cfg, input, a));
    CHECK(a.telemetry_sha256 == compute_telemetry_sha256(a));

    LatentWorkspace input2 = input;
    input2.data[0] += 0.25;
    const MultiHopReceipt c = run_multi_hop(input2, cfg, toy_executor(), eval);
    CHECK(c.status == Status::Ok);
    CHECK(c.receipt_sha256 != a.receipt_sha256);
    CHECK(c.telemetry_sha256 != a.telemetry_sha256);

    // Same seed but changing config also changes receipt SHA.
    MultiHopConfig cfg2 = cfg;
    cfg2.kv_budget.gated_kv_bytes += 1;
    const MultiHopReceipt d = run_multi_hop(input, cfg2, toy_executor(), eval);
    CHECK(d.receipt_sha256 != a.receipt_sha256);
}

} // namespace

int main() {
    test_sha256_vectors();
    test_k1_control_parity();
    test_compositional_gain();
    test_adaptive_halt();
    test_guards();
    test_nonfinite_and_failures();
    test_kv_budget_refusal();
    test_schedule_validation();
    test_deterministic_receipts();

    std::printf("multi_hop tests: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
