// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_speculative_depth; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::loop_spec_depth (R389).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: every operator below is a hand-written deterministic
// layered affine fixture (contraction, ill-conditioned, oscillatory, mixed,
// weak-draft and divergent). Classical CPU arithmetic only: no quantum
// algorithm or speedup claim. A green test is not a live-model accuracy claim
// and this prototype has no production call path.

#include "cyber_llama/loop_speculative_depth.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::loop_spec_depth;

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
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

const double kPi = 3.14159265358979323846;
const double kInf = std::numeric_limits<double>::infinity();

bool near(double a, double b, double eps) { return std::fabs(a - b) <= eps; }
bool finite_num(double v) { return std::isfinite(v); }

bool same_vector(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i])) {
            return false;
        }
    }
    return true;
}

bool all_finite_vector(const std::vector<double> & v) {
    for (double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

std::string flip_char(std::string s, size_t idx) {
    if (idx < s.size()) {
        s[idx] = (s[idx] == 'a') ? 'b' : 'a';
    }
    return s;
}

// ---------------------------------------------------------------------------
// Synthetic layered affine loop operator
//
// One layer is   y_i = anchor_i + rho_i * (cos(theta)*u_i - sin(theta)*w_i)
// with           u_i = x_i + couple*x_{i+1},   w_i = x_{i+1}.
// The exact operator applies `layers` layers. The cheap draft applies
// `draft_layers` layers with a scaled contraction, scaled anchor and an optional
// anchor shift: a genuinely cheaper, deliberately imperfect approximation.
// ---------------------------------------------------------------------------

struct LayeredOp {
    int32_t dim = 8;
    int32_t layers = 2;
    double rho = 0.45;
    double couple = 0.05;
    double theta = 0.0;
    double anchor = 0.3;
    double rho_spread = 0.0;      // heterogeneous per-element stiffness
    double draft_rho_scale = 1.0;
    double draft_anchor_scale = 1.0;
    double draft_shift = 0.0;
    int32_t draft_layers = 1;
    int32_t fail_at_call = -1;    // inject a typed operator failure
    bool nonfinite = false;      // inject a non-finite output
    int32_t calls = 0;
};

double rho_at(const LayeredOp & op, int32_t i, bool draft) {
    double base = op.rho;
    if (op.rho_spread > 0.0) {
        const double t = (static_cast<double>(i % 4) - 1.5) / 1.5; // -1..1
        base = op.rho * (1.0 + op.rho_spread * t);
    }
    base = std::min(0.999, std::max(0.0, base));
    if (draft) {
        base *= op.draft_rho_scale;
    }
    return base;
}

void apply_map(const LayeredOp & op, const double * h, double * out, bool draft) {
    const int32_t n = op.dim;
    std::vector<double> cur(h, h + n);
    std::vector<double> next(static_cast<size_t>(n));
    const int layers = draft ? op.draft_layers : op.layers;
    const double c = std::cos(op.theta);
    const double s = std::sin(op.theta);
    for (int l = 0; l < layers; ++l) {
        for (int32_t i = 0; i < n; ++i) {
            const size_t k = static_cast<size_t>(i);
            const size_t j = static_cast<size_t>((i + 1) % n);
            const double u = cur[k] + op.couple * cur[j];
            const double w = cur[j];
            double a = op.anchor * (1.0 + 0.05 * static_cast<double>(i));
            if (draft) {
                a = a * op.draft_anchor_scale + op.draft_shift;
            }
            next[k] = a + rho_at(op, i, draft) * (c * u - s * w);
        }
        cur.swap(next);
    }
    std::copy(cur.begin(), cur.end(), out);
}

int32_t eval_impl(const double * h, double * out, int32_t dim, void * ctx, bool draft) {
    (void) dim;
    LayeredOp * op = static_cast<LayeredOp *>(ctx);
    if (op->fail_at_call >= 0 && op->calls == op->fail_at_call) {
        ++op->calls;
        return 3;
    }
    ++op->calls;
    apply_map(*op, h, out, draft);
    if (op->nonfinite) {
        out[0] = std::numeric_limits<double>::quiet_NaN();
    }
    return 0;
}

int32_t exact_eval(const double * h, double * out, int32_t dim, void * ctx) {
    return eval_impl(h, out, dim, ctx, false);
}

int32_t draft_eval(const double * h, double * out, int32_t dim, void * ctx) {
    return eval_impl(h, out, dim, ctx, true);
}

Problem make_problem(LayeredOp & op) {
    Problem p;
    p.dim = op.dim;
    p.exact_eval = exact_eval;
    p.draft_eval = draft_eval;
    p.exact_ctx = &op;
    p.draft_ctx = &op;
    return p;
}

std::vector<double> zero_state(int32_t dim) {
    return std::vector<double>(static_cast<size_t>(dim), 0.0);
}

// Analytic fixed point of the affine fixture: solve (I - A) x = b numerically.
// Returns an empty vector when the system is singular.
std::vector<double> reference_fixed_point(const LayeredOp & op) {
    const int32_t n = op.dim;
    const std::vector<double> zero = zero_state(n);
    std::vector<double> b(static_cast<size_t>(n));
    apply_map(op, zero.data(), b.data(), false);

    std::vector<std::vector<double>> m(static_cast<size_t>(n),
                                      std::vector<double>(static_cast<size_t>(n) + 1u, 0.0));
    std::vector<double> e(static_cast<size_t>(n), 0.0);
    std::vector<double> col(static_cast<size_t>(n));
    for (int32_t j = 0; j < n; ++j) {
        std::fill(e.begin(), e.end(), 0.0);
        e[static_cast<size_t>(j)] = 1.0;
        apply_map(op, e.data(), col.data(), false);
        for (int32_t i = 0; i < n; ++i) {
            m[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                (i == j ? 1.0 : 0.0) - (col[static_cast<size_t>(i)] - b[static_cast<size_t>(i)]);
        }
        m[static_cast<size_t>(j)][static_cast<size_t>(n)] = b[static_cast<size_t>(j)];
    }

    // Gauss-Jordan with partial pivoting.
    for (int32_t col_i = 0; col_i < n; ++col_i) {
        int32_t pivot = col_i;
        double best = std::fabs(m[static_cast<size_t>(col_i)][static_cast<size_t>(col_i)]);
        for (int32_t r = col_i + 1; r < n; ++r) {
            const double v = std::fabs(m[static_cast<size_t>(r)][static_cast<size_t>(col_i)]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (best < 1e-14) {
            return {};
        }
        if (pivot != col_i) {
            std::swap(m[static_cast<size_t>(pivot)], m[static_cast<size_t>(col_i)]);
        }
        const double d = m[static_cast<size_t>(col_i)][static_cast<size_t>(col_i)];
        for (int32_t c = col_i; c <= n; ++c) {
            m[static_cast<size_t>(col_i)][static_cast<size_t>(c)] /= d;
        }
        for (int32_t r = 0; r < n; ++r) {
            if (r == col_i) {
                continue;
            }
            const double f = m[static_cast<size_t>(r)][static_cast<size_t>(col_i)];
            if (f == 0.0) {
                continue;
            }
            for (int32_t c = col_i; c <= n; ++c) {
                m[static_cast<size_t>(r)][static_cast<size_t>(c)] -=
                    f * m[static_cast<size_t>(col_i)][static_cast<size_t>(c)];
            }
        }
    }
    std::vector<double> x(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = m[static_cast<size_t>(i)][static_cast<size_t>(n)];
    }
    return x;
}

double task_error(const std::vector<double> & h, const std::vector<double> & ref) {
    if (h.size() != ref.size() || h.empty()) {
        return kInf;
    }
    double sum = 0.0;
    for (size_t i = 0; i < h.size(); ++i) {
        const double d = h[i] - ref[i];
        sum += d * d;
    }
    return std::sqrt(sum / static_cast<double>(h.size()));
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

LayeredOp contraction_op() {
    LayeredOp op;
    op.dim = 8;
    op.layers = 2;
    op.rho = 0.45;
    op.couple = 0.05;
    op.anchor = 0.3;
    op.draft_layers = 2;
    op.draft_rho_scale = 1.0;
    return op;
}

LayeredOp weak_draft_op() {
    LayeredOp op = contraction_op();
    op.draft_layers = 1;
    op.draft_rho_scale = 0.3; // over-contractive draft: optimistic residual
    op.draft_shift = 0.2;
    return op;
}

LayeredOp ill_conditioned_op() {
    LayeredOp op;
    op.dim = 8;
    op.layers = 2;
    op.rho = 0.5;
    op.rho_spread = 0.6; // stiff elements near the contraction boundary
    op.couple = 0.2;
    op.anchor = 0.2;
    op.draft_layers = 1;
    op.draft_rho_scale = 0.8;
    return op;
}

LayeredOp oscillatory_op() {
    LayeredOp op;
    op.dim = 8;
    op.layers = 2;
    op.rho = 0.35;
    op.theta = 2.0;
    op.couple = 0.1;
    op.anchor = 0.2;
    op.draft_layers = 1;
    return op;
}

LayeredOp mixed_op() {
    LayeredOp op;
    op.dim = 8;
    op.layers = 2;
    op.rho = 0.5;
    op.rho_spread = 0.4;
    op.couple = 0.15;
    op.anchor = 0.25;
    op.draft_layers = 1;
    op.draft_rho_scale = 0.9;
    return op;
}

LayeredOp divergent_op() {
    LayeredOp op;
    op.dim = 8;
    op.layers = 2;
    op.rho = 1.6;
    op.couple = 0.1;
    op.anchor = 0.1;
    op.draft_layers = 2;
    return op;
}

// ---------------------------------------------------------------------------
// Config helpers
// ---------------------------------------------------------------------------

Config base_config() {
    Config c;
    c.max_passes = 40;
    c.control_passes = 40;
    c.tol = 1e-6;
    c.accept_residual = 1e-3;
    c.max_verify_passes = 4;
    c.min_draft_horizon = 1;
    c.initial_draft_horizon = 2;
    c.max_draft_horizon = 24;
    c.eval_budget = 4096;
    c.verify_mode = VerifyMode::Rk4;
    c.draft_mode = DraftMode::Banach;
    c.draft_eval_weight = 0.25;
    return c;
}

Result run_spec(const LayeredOp & op, const Config & cfg) {
    LayeredOp local = op;
    Problem p = make_problem(local);
    const std::vector<double> h0 = zero_state(local.dim);
    return speculative_solve(p, h0.data(), cfg);
}

Result run_control(const LayeredOp & op, const Config & cfg, VerifyMode mode) {
    LayeredOp local = op;
    Problem p = make_problem(local);
    const std::vector<double> h0 = zero_state(local.dim);
    return fixed_control(p, h0.data(), cfg, mode);
}

// ---------------------------------------------------------------------------
// Meta, status and SHA
// ---------------------------------------------------------------------------

void test_meta_status_and_sha() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(claim()).find("quantum") != std::string::npos);
    CHECK(std::string(scope_note()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(scope_note()).find("no live-model") != std::string::npos);

    // FIPS 180-4 known vectors.
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const char * raw = "abc";
    CHECK(sha256_hex(raw, 3u) == sha256_hex(std::string("abc")));

    const Status statuses[] = {
        Status::Ok,           Status::OkNoSpeedup,     Status::OkDraftDisabled,
        Status::NoDataEmpty,  Status::NoDataInvalidConfig, Status::NoDataInvalidModel,
        Status::NoDataNonFinite, Status::NoDataOperatorError, Status::NoDataBudget,
        Status::NoDataMaxDepth, Status::NoDataStalled, Status::RedDiverged,
        Status::RedInvariant, Status::RedTamper,       Status::RedReceipt};
    for (Status st : statuses) {
        const std::string token(status_reason(st));
        CHECK(!token.empty());
        CHECK(token.rfind("OK:", 0) == 0 || token.rfind("NODATA:", 0) == 0 ||
              token.rfind("RED:", 0) == 0);
        CHECK(status_is_nodata(st) == (token.rfind("NODATA:", 0) == 0));
        CHECK(status_is_red(st) == (token.rfind("RED:", 0) == 0));
    }
    CHECK(status_ok(Status::Ok));
    CHECK(status_ok(Status::OkNoSpeedup));
    CHECK(status_ok(Status::OkDraftDisabled));
    CHECK(!status_ok(Status::NoDataBudget));
    CHECK(status_converged(Status::Ok));
    CHECK(status_converged(Status::OkNoSpeedup));
    CHECK(!status_converged(Status::OkDraftDisabled));
    CHECK(!status_converged(Status::RedDiverged));
    CHECK(status_is_red(Status::RedDiverged));
    CHECK(status_is_red(Status::RedTamper));
    CHECK(!status_is_red(Status::Ok));
    CHECK(std::string(status_reason(Status::Ok)) == "OK:converged");
    CHECK(std::string(status_reason(Status::NoDataBudget)) == "NODATA:budget-exhausted");
    CHECK(std::string(status_reason(Status::RedDiverged)) == "RED:diverged");

    CHECK(std::string(draft_mode_name(DraftMode::Banach)) == "banach");
    CHECK(std::string(draft_mode_name(DraftMode::LowLoop)) == "low-loop");
    CHECK(std::string(draft_mode_name(DraftMode::LinearExtrapolation)) ==
          "linear-extrapolation");
    CHECK(std::string(verify_mode_name(VerifyMode::Heun)) == "heun-rk2");
    CHECK(std::string(verify_mode_name(VerifyMode::Rk4)) == "rk4");
    CHECK(std::string(verify_mode_name(VerifyMode::HighLoop)) == "high-loop");
    CHECK(exact_evaluations_per_pass(VerifyMode::Banach, 4) == 1);
    CHECK(exact_evaluations_per_pass(VerifyMode::Heun, 4) == 2);
    CHECK(exact_evaluations_per_pass(VerifyMode::Rk4, 4) == 4);
    CHECK(exact_evaluations_per_pass(VerifyMode::HighLoop, 4) == 4);
    CHECK(exact_evaluations_per_pass(VerifyMode::HighLoop, 0) == 1);

    const double v[2] = {3.0, 4.0};
    CHECK(all_finite(v, 2));
    CHECK(near(rms_norm(v, 2), std::sqrt(12.5), 1e-12));
    const double bad[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    CHECK(!all_finite(bad, 2));
    CHECK(!all_finite(nullptr, 2));
    CHECK(rms_norm(nullptr, 2) == 0.0);
    CHECK(rms_norm(v, 0) == 0.0);
}

// ---------------------------------------------------------------------------
// Config guards and sanitizing
// ---------------------------------------------------------------------------

void test_config_guards() {
    const Config ok = default_config();
    CHECK(config_valid(ok));
    CHECK(std::string(config_reason(ok)) == "OK");

    {
        Config c = ok;
        c.max_rounds = 0;
        CHECK(!config_valid(c));
        CHECK(std::string(config_reason(c)).find("NODATA:invalid-config:") == 0);
    }
    {
        Config c = ok;
        c.max_passes = 0;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.initial_draft_horizon = c.max_draft_horizon + 1;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.max_draft_horizon = c.max_passes + 1;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.max_verify_passes = 0;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.tol = 0.0;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.accept_residual = c.tol * 0.5;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.draft_eval_weight = 0.0;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.correlation_smoothing = 0.0;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.extrapolation = 1.0;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.eval_budget = -1;
        CHECK(!config_valid(c));
    }
    {
        Config c = ok;
        c.evidence_label.clear();
        CHECK(!config_valid(c));
    }

    {
        Config c = ok;
        c.min_draft_horizon = 5;
        c.initial_draft_horizon = 1;
        c.max_draft_horizon = 3;
        c.max_passes = 4;
        const Config s = sanitize_config(c);
        CHECK(config_valid(s));
        CHECK(s.max_draft_horizon == 3);
        CHECK(s.min_draft_horizon == 3);
        CHECK(s.initial_draft_horizon == 3);
    }
    {
        Config c = ok;
        c.evidence_label.clear();
        c.draft_damping = 5.0;
        c.eval_budget = -7;
        const Config s = sanitize_config(c);
        CHECK(s.evidence_label == "UNLABELED");
        CHECK(s.draft_damping == 1.0);
        CHECK(s.eval_budget == 0);
        CHECK(config_valid(s));
    }

    {
        Config c = ok;
        c.control_passes = 0;
        CHECK(effective_control_passes(c) == c.max_passes);
        c.control_passes = 7;
        CHECK(effective_control_passes(c) == 7);
        c.verify_residual = 0.0;
        CHECK(effective_verify_residual(c) == c.tol);
        c.verify_residual = 2e-7;
        CHECK(effective_verify_residual(c) == 2e-7);
    }
}

// ---------------------------------------------------------------------------
// Input guards and typed errors
// ---------------------------------------------------------------------------

void test_guards_and_typed_errors() {
    const Config cfg = base_config();
    const std::vector<double> h0 = zero_state(8);
    LayeredOp op = contraction_op();
    Problem p = make_problem(op);

    {
        Problem bad = p;
        bad.dim = 0;
        const Result r = speculative_solve(bad, h0.data(), cfg);
        CHECK(r.status == Status::NoDataEmpty);
        CHECK(verify_certificate(r));
    }
    {
        Problem bad = p;
        bad.dim = 4097;
        const Result r = speculative_solve(bad, h0.data(), cfg);
        CHECK(r.status == Status::NoDataInvalidConfig);
    }
    {
        Problem bad = p;
        bad.exact_eval = nullptr;
        const Result r = speculative_solve(bad, h0.data(), cfg);
        CHECK(r.status == Status::NoDataInvalidModel);
    }
    {
        const Result r = speculative_solve(p, nullptr, cfg);
        CHECK(r.status == Status::NoDataEmpty);
    }
    {
        std::vector<double> bad_h0 = h0;
        bad_h0[0] = std::numeric_limits<double>::quiet_NaN();
        const Result r = speculative_solve(p, bad_h0.data(), cfg);
        CHECK(r.status == Status::NoDataNonFinite);
    }
    {
        Problem bad = p;
        bad.draft_eval = nullptr;
        const Result r = speculative_solve(bad, h0.data(), cfg);
        CHECK(r.status == Status::NoDataInvalidModel);
    }
    {
        Config bad_cfg = cfg;
        bad_cfg.max_passes = 0;
        const Result r = speculative_solve(p, h0.data(), bad_cfg);
        CHECK(r.status == Status::NoDataInvalidConfig);
        CHECK(verify_certificate(r));
    }
    {
        LayeredOp failing = contraction_op();
        failing.fail_at_call = 0;
        Problem q = make_problem(failing);
        const Result r = speculative_solve(q, h0.data(), cfg);
        CHECK(r.status == Status::NoDataOperatorError);
        CHECK(verify_certificate(r));
    }
    {
        LayeredOp nan_op = contraction_op();
        nan_op.nonfinite = true;
        Problem q = make_problem(nan_op);
        const Result r = speculative_solve(q, h0.data(), cfg);
        CHECK(r.status == Status::NoDataNonFinite);
    }
    {
        Config tight = cfg;
        tight.eval_budget = 3;
        const Result r = run_spec(contraction_op(), tight);
        CHECK(r.status == Status::NoDataBudget);
        CHECK(r.stats.total_evaluations() <= 3);
        CHECK(verify_certificate(r));
    }
}

// ---------------------------------------------------------------------------
// Strong draft: real eval savings at matched quality
// ---------------------------------------------------------------------------

void test_contraction_strong_draft() {
    const Config cfg = base_config();
    const LayeredOp op = contraction_op();
    const Result r = run_spec(op, cfg);

    CHECK(status_converged(r.status));
    CHECK(r.stats.converged);
    CHECK(r.stats.speedup_claimed);
    CHECK(r.config.evidence_label == "SYNTHETIC");
    CHECK(r.stats.horizon_increases > 0);
    CHECK(r.status == Status::Ok);
    CHECK(r.stats.speedup > 1.05);
    CHECK(r.stats.accepted_specs >= 1);
    CHECK(r.stats.final_residual <= cfg.tol);
    CHECK(r.stats.final_residual > 0.0);
    CHECK(finite_num(r.stats.baseline_residual));
    CHECK(r.stats.baseline_residual <= cfg.tol);
    CHECK(r.stats.modeled_cost < r.stats.baseline_cost);
    // Matched quality is "both reach the target", not bit-identical iterates:
    // the speculative run stops at tol while the fixed control may overshoot.
    CHECK(r.stats.final_residual <= cfg.tol * (1.0 + cfg.quality_margin));
    CHECK(finite_num(r.stats.quality_ratio));

    // Final-pass-only commit: nothing intermediate was ever committed.
    CHECK(r.commit.intermediate_commits == 0);
    CHECK(r.commit.final_pass_only());
    CHECK(r.commit.committed_passes >= 1);
    CHECK(r.commit.discarded_passes + r.commit.committed_passes ==
          r.commit.scratch_passes);
    CHECK(r.commit.final_pass_index >= 0);

    // The returned state actually solves the fixture.
    const std::vector<double> ref = reference_fixed_point(op);
    CHECK(!ref.empty());
    CHECK(all_finite_vector(r.h));
    CHECK(task_error(r.h, ref) < 1e-4);

    // Estimator bookkeeping is internally consistent and recorded per round.
    CHECK(!r.rounds.empty());
    bool saw_accepted = false;
    bool saw_tolerance_change = false;
    for (const RoundRecord & rec : r.rounds) {
        if (rec.accepted) {
            saw_accepted = true;
            CHECK(rec.error_bound >= rec.draft_residual); // denominator <= 1
            CHECK(rec.uncertainty >= rec.error_bound);     // correlation >= 1
            CHECK(near(rec.correlation_ratio, rec.endpoint_residual / rec.draft_residual,
                       1e-12));
        }
        if (rec.accept_residual_after != cfg.accept_residual) {
            saw_tolerance_change = true;
        }
    }
    CHECK(saw_accepted);
    CHECK(saw_tolerance_change);

    // Determinism: identical run -> bit-identical state and certificate.
    const Result r2 = run_spec(op, cfg);
    CHECK(same_vector(r.h, r2.h));
    CHECK(r.certificate_sha256 == r2.certificate_sha256);
    CHECK(r.stats.accepted_specs == r2.stats.accepted_specs);
    CHECK(r.stats.rejected_specs == r2.stats.rejected_specs);
    CHECK(r.stats.total_evaluations() == r2.stats.total_evaluations());
    CHECK(r.rounds.size() == r2.rounds.size());
    CHECK(verify_certificate(r));
    CHECK(verify_certificate(r2));
    CHECK(r.certificate_sha256.size() == 64u);

    // The fixed-depth control reaches the same target but costs more.
    const Result ctrl = run_control(op, cfg, VerifyMode::Rk4);
    CHECK(status_converged(ctrl.status));
    CHECK(ctrl.stats.final_residual <= cfg.tol);
    CHECK(r.stats.modeled_cost < static_cast<double>(ctrl.stats.exact_evaluations));

    // A no-baseline run still converges but makes no speedup claim.
    Config no_base = cfg;
    no_base.measure_baseline = false;
    const Result rnb = run_spec(op, no_base);
    CHECK(status_converged(rnb.status));
    CHECK(!rnb.stats.speedup_claimed);
    CHECK(rnb.stats.baseline_evaluations == 0);
    CHECK(verify_certificate(rnb));
}

// ---------------------------------------------------------------------------
// Matched fixed-depth controls (Banach / Heun / RK4)
// ---------------------------------------------------------------------------

void test_matched_controls() {
    Config cfg = base_config();
    cfg.tol = 1e-12; // hard target so every control runs its full pass budget
    cfg.control_passes = 6;
    const LayeredOp op = contraction_op();

    const struct {
        VerifyMode mode;
        int32_t ep;
    } cases[] = {{VerifyMode::Banach, 1}, {VerifyMode::Heun, 2}, {VerifyMode::Rk4, 4}};

    for (const auto & c : cases) {
        const Result r = run_control(op, cfg, c.mode);
        CHECK(!status_is_nodata(r.status) || r.status == Status::NoDataMaxDepth);
        CHECK(r.status == Status::NoDataMaxDepth);
        CHECK(r.stats.converged == false);
        CHECK(r.stats.exact_evaluations ==
              1 + static_cast<int64_t>(cfg.control_passes) * (c.ep + 1));
        CHECK(r.stats.baseline_evaluations == r.stats.exact_evaluations);
        CHECK(r.stats.final_passes == cfg.control_passes);
        CHECK(finite_num(r.stats.initial_residual));
        CHECK(finite_num(r.stats.final_residual));
        CHECK(r.stats.final_residual < r.stats.initial_residual);
        CHECK(r.commit.intermediate_commits == 0);
        CHECK(r.commit.committed_passes == 0);
        CHECK(r.commit.discarded_passes == r.commit.scratch_passes);
        CHECK(verify_certificate(r));
    }

    // RK4 uses four exact evaluations per pass, so it is the most expensive.
    const Result b = run_control(op, cfg, VerifyMode::Banach);
    const Result h = run_control(op, cfg, VerifyMode::Heun);
    const Result k = run_control(op, cfg, VerifyMode::Rk4);
    CHECK(b.stats.exact_evaluations < h.stats.exact_evaluations);
    CHECK(h.stats.exact_evaluations < k.stats.exact_evaluations);
    // More evaluations per pass does not imply a smaller residual at a fixed
    // small pass count (ODE integrators are not monotone Picard iterates).
    CHECK(finite_num(k.stats.final_residual));
}

// ---------------------------------------------------------------------------
// Oscillatory operator: honest no-speedup, never a false claim
// ---------------------------------------------------------------------------

void test_oscillatory() {
    const Config cfg = base_config();
    const Result r = run_spec(oscillatory_op(), cfg);
    CHECK(!r.stats.speedup_claimed);
    CHECK(!status_is_red(r.status));
    CHECK(status_converged(r.status) || r.status == Status::NoDataMaxDepth ||
          r.status == Status::NoDataBudget);
    if (r.stats.converged) {
        CHECK(r.stats.final_residual <= cfg.tol);
        CHECK(r.status == Status::OkNoSpeedup);
    }
    CHECK(r.commit.intermediate_commits == 0);
    CHECK(r.commit.final_pass_only());
    CHECK(verify_certificate(r));
    // The draft is conservative here: its residual over-estimates the exact one.
    if (finite_num(r.stats.correlation_estimate)) {
        CHECK(r.stats.correlation_estimate < 1.0);
    }
}

// ---------------------------------------------------------------------------
// Ill-conditioned operator: draft loses trust, no fabricated win
// ---------------------------------------------------------------------------

void test_ill_conditioned() {
    const Config cfg = base_config();
    const LayeredOp op = ill_conditioned_op();
    const Result r = run_spec(op, cfg);

    CHECK(!r.stats.speedup_claimed);
    CHECK(r.status == Status::OkNoSpeedup);
    CHECK(status_converged(r.status));
    CHECK(r.stats.converged);
    CHECK(r.stats.final_residual <= cfg.tol);
    CHECK(r.stats.accepted_specs == 0);
    CHECK(r.stats.rejected_specs > 0);
    CHECK(r.stats.rollbacks > 0);
    CHECK(!r.stats.draft_trusted);
    CHECK(r.stats.exact_fallbacks >= 1);
    CHECK(r.stats.modeled_cost > r.stats.baseline_cost); // honest negative
    CHECK(r.commit.intermediate_commits == 0);
    CHECK(r.commit.final_pass_only());
    CHECK(verify_certificate(r));

    const std::vector<double> ref = reference_fixed_point(op);
    CHECK(!ref.empty());
    CHECK(task_error(r.h, ref) < 1e-2);
}

// ---------------------------------------------------------------------------
// Mixed stiffness and a lying draft
// ---------------------------------------------------------------------------

void test_mixed_and_weak_draft() {
    const Config cfg = base_config();
    {
        const Result r = run_spec(mixed_op(), cfg);
        CHECK(!r.stats.speedup_claimed);
        CHECK(r.status == Status::OkNoSpeedup);
        CHECK(r.stats.converged);
        CHECK(r.stats.final_residual <= cfg.tol);
        CHECK(r.stats.rejected_specs > 0);
        CHECK(r.commit.intermediate_commits == 0);
        CHECK(r.commit.final_pass_only());
        CHECK(verify_certificate(r));
    }
    {
        const LayeredOp op = weak_draft_op();
        const Result r = run_spec(op, cfg);
        CHECK(!r.stats.speedup_claimed);
        CHECK(!r.stats.draft_trusted);
        CHECK(r.status == Status::OkNoSpeedup);
        CHECK(r.stats.converged);
        CHECK(r.stats.final_residual <= cfg.tol);
        CHECK(r.stats.rejected_specs > 0);
        CHECK(r.stats.exact_fallbacks >= 1);
        CHECK(r.stats.modeled_cost > r.stats.baseline_cost);
        CHECK(r.stats.correlation_estimate > cfg.max_correlation);
        CHECK(r.commit.intermediate_commits == 0);
        CHECK(r.commit.final_pass_only());
        CHECK(verify_certificate(r));

        // The weak draft must never produce a claimed speedup, even with a
        // looser claim threshold.
        Config loose = cfg;
        loose.min_speedup = 1.0;
        const Result rl = run_spec(op, loose);
        CHECK(!rl.stats.speedup_claimed);

        // Draft/exact correlation ordering: the honest draft tracks the exact
        // residual far better than the lying one.
        const Result strong = run_spec(contraction_op(), cfg);
        CHECK(finite_num(strong.stats.correlation_estimate));
        CHECK(finite_num(r.stats.correlation_estimate));
        CHECK(strong.stats.correlation_estimate <
              r.stats.correlation_estimate);
    }
}

// ---------------------------------------------------------------------------
// Divergence is RED, not a silent pass
// ---------------------------------------------------------------------------

void test_divergence() {
    Config cfg = base_config();
    cfg.divergence_limit = 4.0;
    const Result r = run_spec(divergent_op(), cfg);
    CHECK(status_is_red(r.status));
    CHECK(r.status == Status::RedDiverged);
    CHECK(r.rolled_back);
    CHECK(!r.stats.converged);
    CHECK(!r.stats.speedup_claimed);
    CHECK(r.commit.intermediate_commits == 0);
    CHECK(verify_certificate(r));

    // The matched fixed-depth control diverges too: no false baseline pass.
    const Result c = run_control(divergent_op(), cfg, VerifyMode::Rk4);
    CHECK(c.status == Status::RedDiverged);
    CHECK(!c.stats.converged);
}

// ---------------------------------------------------------------------------
// Budget-aware adaptation
// ---------------------------------------------------------------------------

void test_budget_adaptation() {
    Config cfg = base_config();
    cfg.eval_budget = 40;
    const Result r = run_spec(contraction_op(), cfg);
    CHECK(r.stats.total_evaluations() <= cfg.eval_budget);
    CHECK(r.stats.baseline_evaluations > 0); // baseline is modeled, not charged
    CHECK(r.status == Status::NoDataBudget || status_converged(r.status));
    CHECK(!r.stats.speedup_claimed || status_converged(r.status));
    CHECK(r.commit.intermediate_commits == 0);
    CHECK(verify_certificate(r));
    if (!r.rounds.empty()) {
        for (const RoundRecord & rec : r.rounds) {
            CHECK(rec.draft_horizon >= 0);
            CHECK(rec.draft_horizon <= cfg.max_draft_horizon);
        }
    }
    // The tight budget must shrink or cap the draft horizon at some point.
    CHECK(r.stats.horizon_decreases > 0 || r.stats.horizon_increases == 0 ||
          r.stats.total_evaluations() == cfg.eval_budget ||
          r.stats.total_evaluations() + 5 > cfg.eval_budget);
}

// ---------------------------------------------------------------------------
// Draft and verifier mode coverage
// ---------------------------------------------------------------------------

void test_modes() {
    const Config cfg = base_config();

    {
        Config c = cfg;
        c.draft_mode = DraftMode::LowLoop;
        c.low_loop_depth = 2;
        const Result r = run_spec(contraction_op(), c);
        CHECK(verify_certificate(r));
        CHECK(r.commit.intermediate_commits == 0);
        CHECK(r.commit.final_pass_only());
        if (r.stats.converged) {
            CHECK(r.stats.final_residual <= c.tol);
        }
    }
    {
        Config c = cfg;
        c.draft_mode = DraftMode::LinearExtrapolation;
        c.extrapolation = 0.5;
        const Result r = run_spec(contraction_op(), c);
        CHECK(verify_certificate(r));
        CHECK(r.commit.intermediate_commits == 0);
        CHECK(r.commit.final_pass_only());
        if (r.stats.converged) {
            CHECK(r.stats.final_residual <= c.tol);
        }
    }
    {
        Config c = cfg;
        c.verify_mode = VerifyMode::HighLoop;
        c.high_loop_evals = 2;
        const Result r = run_spec(contraction_op(), c);
        CHECK(verify_certificate(r));
        CHECK(r.commit.intermediate_commits == 0);
        if (r.stats.converged) {
            CHECK(r.stats.final_residual <= c.tol);
        }
    }
    {
        Config c = cfg;
        c.verify_mode = VerifyMode::Heun;
        const Result r = run_spec(contraction_op(), c);
        CHECK(verify_certificate(r));
        CHECK(r.commit.intermediate_commits == 0);
        if (r.stats.converged) {
            CHECK(r.stats.final_residual <= c.tol);
        }
    }
    {
        // Draft disabled: pure exact control through the same entry point.
        Config c = cfg;
        c.draft_enabled = false;
        const Result r = run_spec(contraction_op(), c);
        CHECK(r.status == Status::OkDraftDisabled);
        CHECK(r.stats.draft_evaluations == 0);
        CHECK(r.stats.converged);
        CHECK(!r.stats.speedup_claimed);
        CHECK(r.commit.intermediate_commits == 0);
        CHECK(r.commit.committed_passes >= 1);
        CHECK(verify_certificate(r));
    }
}

// ---------------------------------------------------------------------------
// Receipt determinism and tamper detection
// ---------------------------------------------------------------------------

void test_receipt_tamper() {
    const Config cfg = base_config();
    const Result good = run_spec(contraction_op(), cfg);
    CHECK(verify_certificate(good));
    CHECK(!canonical_certificate(good).empty());
    CHECK(certificate_sha256(good) == good.certificate_sha256);

    {
        Result t = good;
        t.h[0] += 1e-9;
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        t.stats.accepted_specs += 1;
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        t.stats.speedup += 1.0;
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        t.commit.intermediate_commits = 1;
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        CHECK(!t.rounds.empty());
        t.rounds[0].draft_horizon += 1;
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        t.config.tol *= 2.0;
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        t.config.evidence_label = "SYNTHETIC-TAMPER";
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        t.certificate_sha256 = flip_char(t.certificate_sha256, 3);
        CHECK(!verify_certificate(t));
    }
    {
        Result t = good;
        t.certificate_sha256.clear();
        CHECK(!verify_certificate(t));
    }
    {
        const Result empty;
        CHECK(!verify_certificate(empty));
    }

    // A custom evidence label is preserved and hashed.
    Config labeled = cfg;
    labeled.evidence_label = "SYNTHETIC-R389";
    const Result lr = run_spec(contraction_op(), labeled);
    CHECK(lr.config.evidence_label == "SYNTHETIC-R389");
    CHECK(canonical_certificate(lr).find("evidence_label=SYNTHETIC-R389") !=
          std::string::npos);
    CHECK(verify_certificate(lr));
    CHECK(lr.certificate_sha256 != good.certificate_sha256);
}

// ---------------------------------------------------------------------------
// Commit ledger invariants on accepted and rejected rounds
// ---------------------------------------------------------------------------

void test_commit_ledger() {
    const Config cfg = base_config();
    const Result strong = run_spec(contraction_op(), cfg);
    const Result weak = run_spec(weak_draft_op(), cfg);
    for (const Result * r : {&strong, &weak}) {
        CHECK(r->commit.intermediate_commits == 0);
        CHECK(r->commit.final_pass_only());
        CHECK(r->commit.discarded_passes + r->commit.committed_passes ==
              r->commit.scratch_passes);
        CHECK(r->commit.committed_passes >= 1);
        for (const RoundRecord & rec : r->rounds) {
            CHECK(!(rec.accepted && rec.rolled_back));
            if (rec.committed) {
                CHECK(rec.accepted || rec.fallback_committed);
            }
            if (rec.rolled_back) {
                CHECK(!rec.committed);
            }
        }
    }
    CHECK(strong.stats.accepted_specs >= 1);
    CHECK(weak.stats.accepted_specs == 0);
    CHECK(weak.stats.rejected_specs > 0);
}

} // namespace

int main() {
    std::printf(
        "loop_speculative_depth unit test (SYNTHETIC FIXTURES ONLY, classical CPU)\n");
    test_meta_status_and_sha();
    test_config_guards();
    test_guards_and_typed_errors();
    test_contraction_strong_draft();
    test_matched_controls();
    test_oscillatory();
    test_ill_conditioned();
    test_mixed_and_weak_draft();
    test_divergence();
    test_budget_adaptation();
    test_modes();
    test_receipt_tamper();
    test_commit_ledger();
    std::printf("%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
