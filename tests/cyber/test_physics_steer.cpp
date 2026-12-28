// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module physics_steer; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::steer (physics-steered inference
// prototype). Zero external test framework dependencies.
//
// Classical-CPU-only note: every mechanism under test is a deterministic
// classical algorithm on the CPU (PDE relaxation, finite-group holonomy, FFT
// spectral moments, complex matrix binding). No quantum state is simulated and
// no quantum speedup is claimed anywhere.
//
// Covers: syntergic steering relaxation (energy/norm bounds, no-op control,
// shape/non-finite/invalid errors, determinism), Wilson plaquette claim/
// evidence loops (consistent vs contradictory vs zero-defect control),
// spectral uncertainty guard (peaked/flat/boundary/zero-energy, bad shapes),
// GHRR evidence bind/unbind exactness, non-commutativity and key/payload
// tamper detection, and the composite plan gate (status precedence,
// determinism, typed RED/NODATA).

#include "cyber_llama/physics_steer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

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

using namespace cyber_llama;

// Deterministic LCG, independent of module code.
uint64_t g_lcg = 0x123456789ABCDEF0ULL;
double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}
float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

std::vector<float> make_noise(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) {
        x = next_val(-1.0f, 1.0f);
    }
    return v;
}

std::vector<float> make_tone(size_t n, double cycles) {
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(std::sin(2.0 * kPi * cycles * static_cast<double>(i) /
                                          static_cast<double>(n)));
    }
    return v;
}

bool same_ghrr(const physics::Ghrr4x4 & a, const physics::Ghrr4x4 & b) {
    for (int i = 0; i < 16; ++i) {
        if (a.re[i] != b.re[i] || a.im[i] != b.im[i]) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Status tags
// ---------------------------------------------------------------------------
void test_status_tags() {
    std::printf("[SECTION] steer::Status\n");
    CHECK(std::string(steer::status_tag(steer::Status::Ok)) == "OK");
    CHECK(std::string(steer::status_tag(steer::Status::RedInconsistent)) == "RED:inconsistent");
    CHECK(std::string(steer::status_tag(steer::Status::NoDataUncertain)) == "NODATA:uncertain");
    CHECK(std::string(steer::status_tag(steer::Status::Tampered)) == "RED:tampered");
    CHECK(std::string(steer::status_name(steer::Status::NonFinite)) == "non-finite");
}

// ---------------------------------------------------------------------------
// 1. Syntergic field steering
// ---------------------------------------------------------------------------
void test_relax_steering_vector() {
    std::printf("[SECTION] steer::relax_steering_vector\n");

    constexpr uint32_t kRows = 8;
    constexpr uint32_t kCols = 8;
    constexpr size_t kN = kRows * kCols;

    std::vector<float> steering(kN);
    std::vector<float> evidence(kN);
    for (size_t i = 0; i < kN; ++i) {
        steering[i] = next_val(-2.0f, 2.0f);
        evidence[i] = static_cast<float>(std::sin(0.4 * static_cast<double>(i)));
    }

    steer::RelaxConfig cfg;
    cfg.rows = kRows;
    cfg.cols = kCols;
    cfg.coupling = 0.3f;
    cfg.step = 0.2f;
    cfg.max_iters = 64;

    // Valid relaxation: finite, energy non-increasing, norm bounded, contracting.
    {
        std::vector<float> phi = steering;
        steer::RelaxReport rep;
        const steer::Status s = steer::relax_steering_vector(phi, evidence, cfg, &rep);
        CHECK(s == steer::Status::Ok);
        CHECK(rep.status == steer::Status::Ok);
        CHECK(std::isfinite(rep.energy_before) && std::isfinite(rep.energy_after));
        CHECK(rep.energy_after <= rep.energy_before + 1e-6);
        CHECK(rep.energy_non_increasing);
        CHECK(rep.norm_bounded);
        CHECK(rep.norm_after <= cfg.max_norm_ratio *
                                    std::max(rep.norm_before, 1e-12) + 1e-6);
        CHECK(rep.iters_run > 0);
        CHECK_MSG(rep.contraction_rho >= 0.0 && rep.contraction_rho <= 1.0 + 1e-6,
                  "contraction ratio must not expand");
        CHECK(rep.contracting);
        for (const float x : phi) {
            CHECK(std::isfinite(x));
        }
    }

    // Deterministic: identical inputs -> bit-identical output field.
    {
        std::vector<float> phi_a = steering;
        std::vector<float> phi_b = steering;
        steer::RelaxReport ra;
        steer::RelaxReport rb;
        CHECK(steer::relax_steering_vector(phi_a, evidence, cfg, &ra) == steer::Status::Ok);
        CHECK(steer::relax_steering_vector(phi_b, evidence, cfg, &rb) == steer::Status::Ok);
        CHECK(phi_a == phi_b);
        CHECK(ra.energy_after == rb.energy_after);
        CHECK(ra.iters_run == rb.iters_run);
        CHECK(ra.contraction_rho == rb.contraction_rho);
    }

    // max_iters == 0 is the exact no-op matched control.
    {
        std::vector<float> phi = steering;
        steer::RelaxConfig noop = cfg;
        noop.max_iters = 0;
        steer::RelaxReport rep;
        CHECK(steer::relax_steering_vector(phi, evidence, noop, &rep) == steer::Status::Ok);
        CHECK(rep.iters_run == 0);
        CHECK(rep.energy_after == rep.energy_before);
        CHECK(phi == steering);
    }

    // Shape errors.
    {
        std::vector<float> phi = steering;
        std::vector<float> short_source(evidence.begin(), evidence.end() - 1);
        steer::RelaxReport rep;
        CHECK(steer::relax_steering_vector(phi, short_source, cfg, &rep) ==
              steer::Status::ShapeMismatch);
        std::vector<float> short_phi(steering.begin(), steering.end() - 1);
        CHECK(steer::relax_steering_vector(short_phi, evidence, cfg, &rep) ==
              steer::Status::ShapeMismatch);
        steer::RelaxConfig bad_dims = cfg;
        bad_dims.rows = 0;
        CHECK(steer::relax_steering_vector(phi, evidence, bad_dims, &rep) ==
              steer::Status::InvalidArgument);
    }

    // Non-finite errors (and no partial mutation of the caller's field).
    {
        std::vector<float> phi = steering;
        std::vector<float> bad_source = evidence;
        bad_source[3] = std::numeric_limits<float>::quiet_NaN();
        steer::RelaxReport rep;
        CHECK(steer::relax_steering_vector(phi, bad_source, cfg, &rep) ==
              steer::Status::NonFinite);
        CHECK(phi == steering);

        std::vector<float> bad_phi = steering;
        bad_phi[0] = std::numeric_limits<float>::infinity();
        CHECK(steer::relax_steering_vector(bad_phi, evidence, cfg, &rep) ==
              steer::Status::NonFinite);
    }

    // Invalid config.
    {
        std::vector<float> phi = steering;
        steer::RelaxReport rep;
        steer::RelaxConfig bad_step = cfg;
        bad_step.step = 0.0f;
        CHECK(steer::relax_steering_vector(phi, evidence, bad_step, &rep) ==
              steer::Status::InvalidArgument);
        steer::RelaxConfig bad_coupling = cfg;
        bad_coupling.coupling = -1.0f;
        CHECK(steer::relax_steering_vector(phi, evidence, bad_coupling, &rep) ==
              steer::Status::InvalidArgument);
    }
}

// ---------------------------------------------------------------------------
// 2. Wilson plaquette contradiction gate
// ---------------------------------------------------------------------------
void test_plaquette_gate() {
    std::printf("[SECTION] steer::gate_plaquette_loop\n");

    const float aa[4] = {0.2f, 0.7f, 1.3f, -0.4f};
    const float ab[4] = {1.1f, -0.6f, 0.3f, 0.9f};
    const float ac[4] = {-0.5f, 0.4f, 2.0f, 0.1f};
    const auto A = physics::ghrr_from_angles(aa, 0.85f);
    const auto B = physics::ghrr_from_angles(ab, 0.75f);
    const auto C = physics::ghrr_from_angles(ac, 0.65f);

    // Zero-defect control: identity loop closes exactly.
    {
        const auto id = physics::ghrr_identity();
        steer::PlaquetteVerdict v;
        CHECK(steer::gate_plaquette_loop(id, id, id, id, 0.05, &v) == steer::Status::Ok);
        CHECK(v.consistent);
        CHECK_MSG(v.contradiction_defect < 1e-9, "identity loop must have zero defect");
        CHECK_MSG(v.holonomy_trace > 1.0 - 1e-9, "identity loop trace must be 1");
    }

    // Consistent claim/evidence loop: D = A * B * C^dagger closes the plaquette.
    {
        const auto D = physics::ghrr_bind(physics::ghrr_bind(A, B), physics::ghrr_dagger(C));
        steer::PlaquetteVerdict v;
        CHECK(steer::gate_plaquette_loop(A, B, C, D, 0.05, &v) == steer::Status::Ok);
        CHECK(v.consistent);
        CHECK_MSG(v.contradiction_defect < 0.05, "closed loop defect must be below gate");
    }

    // Inconsistent loop: the fourth link does not close the holonomy -> RED.
    {
        const auto flip = physics::ghrr_from_angles(aa, 0.85f); // same as A, not A*B*C^dagger
        steer::PlaquetteVerdict v;
        const steer::Status s = steer::gate_plaquette_loop(A, B, C, flip, 0.05, &v);
        CHECK(s == steer::Status::RedInconsistent);
        CHECK(!v.consistent);
        CHECK_MSG(v.contradiction_defect > 0.05, "open loop must exceed the defect gate");
        CHECK(std::string(steer::status_tag(s)) == "RED:inconsistent");
    }

    // Non-finite link input.
    {
        auto bad = A;
        bad.re[0] = std::numeric_limits<float>::quiet_NaN();
        steer::PlaquetteVerdict v;
        CHECK(steer::gate_plaquette_loop(bad, B, C, A, 0.05, &v) == steer::Status::NonFinite);
    }

    // Invalid threshold.
    {
        const auto id = physics::ghrr_identity();
        steer::PlaquetteVerdict v;
        CHECK(steer::gate_plaquette_loop(id, id, id, id, -0.1, &v) ==
              steer::Status::InvalidArgument);
        CHECK(steer::gate_plaquette_loop(id, id, id, id,
                                          std::numeric_limits<double>::quiet_NaN(), &v) ==
              steer::Status::InvalidArgument);
    }
}

// ---------------------------------------------------------------------------
// 3. Spectral uncertainty guard
// ---------------------------------------------------------------------------
void test_spectral_guard() {
    std::printf("[SECTION] steer::guard_spectral_basin\n");

    constexpr size_t kN = 256;
    const std::vector<float> tone  = make_tone(kN, 16.0);
    const std::vector<float> noise = make_noise(kN);

    // Peaked / prompt-basin distribution -> typed refusal.
    {
        steer::SpectralGuard g;
        CHECK(steer::guard_spectral_basin(tone, 0.08, 0.98, &g) ==
              steer::Status::NoDataUncertain);
        CHECK(g.collapsed);
        CHECK(!g.noise_like);
        CHECK(!g.accepted);
        CHECK_MSG(g.flatness < 0.15, "pure tone flatness must be low");
        CHECK(std::isfinite(g.entropy_bits) && g.entropy_bits >= 0.0);
        CHECK(g.entropy_bits <= g.max_entropy_bits + 1e-9);
        CHECK(std::string(steer::status_tag(g.status)) == "NODATA:uncertain");
    }

    // Broadband evidence distribution -> accepted.
    {
        steer::SpectralGuard g;
        CHECK(steer::guard_spectral_basin(noise, 0.08, 0.98, &g) == steer::Status::Ok);
        CHECK(g.accepted);
        CHECK(!g.collapsed);
        CHECK(!g.noise_like);
        CHECK_MSG(g.flatness > 0.5, "white noise flatness must be high");
        CHECK_MSG(g.normalized_entropy > 0.5, "white noise entropy proxy must be high");
    }

    // Boundary: flatness exactly at a zero lower bound is not collapsed.
    {
        steer::SpectralGuard g;
        CHECK(steer::guard_spectral_basin(tone, 0.0, 1.0, &g) == steer::Status::Ok);
        CHECK(g.accepted);
        CHECK(!g.collapsed);
    }

    // All-zero field: flatness 0, entropy 0, collapsed.
    {
        const std::vector<float> zero(kN, 0.0f);
        steer::SpectralGuard g;
        CHECK(steer::guard_spectral_basin(zero, 0.08, 0.98, &g) ==
              steer::Status::NoDataUncertain);
        CHECK(g.flatness == 0.0);
        CHECK(g.entropy_bits == 0.0);
        CHECK(g.collapsed);
    }

    // Non-power-of-two shape.
    {
        const std::vector<float> bad(100, 0.5f);
        steer::SpectralGuard g;
        CHECK(steer::guard_spectral_basin(bad, 0.08, 0.98, &g) ==
              steer::Status::InvalidArgument);
    }

    // Non-finite sample.
    {
        std::vector<float> bad = noise;
        bad[7] = std::numeric_limits<float>::infinity();
        steer::SpectralGuard g;
        CHECK(steer::guard_spectral_basin(bad, 0.08, 0.98, &g) == steer::Status::NonFinite);
    }

    // Inverted thresholds.
    {
        steer::SpectralGuard g;
        CHECK(steer::guard_spectral_basin(noise, 0.9, 0.1, &g) ==
              steer::Status::InvalidArgument);
    }
}

// ---------------------------------------------------------------------------
// 4. GHRR evidence binding
// ---------------------------------------------------------------------------
void test_ghrr_evidence() {
    std::printf("[SECTION] steer::evidence\n");

    const float aa[4] = {0.2f, 0.7f, 1.3f, -0.4f};
    const auto value = physics::ghrr_from_angles(aa, 0.6f);

    // Deterministic keys.
    CHECK(same_ghrr(steer::evidence_key(42), steer::evidence_key(42)));
    CHECK(!same_ghrr(steer::evidence_key(42), steer::evidence_key(43)));

    // Non-commutative binding over distinct provenance keys.
    {
        const auto ka = steer::evidence_key(1);
        const auto kb = steer::evidence_key(2);
        const double noncomm = physics::ghrr_frobenius_diff(
                physics::ghrr_bind(ka, kb, false), physics::ghrr_bind(kb, ka, false));
        CHECK_MSG(noncomm > 1e-3, "GHRR evidence binding must be non-commutative");
    }

    // Bind/unbind round-trip exactness.
    {
        steer::EvidenceRecord rec;
        CHECK(steer::bind_evidence(0xCAFEBABEULL, value, &rec) == steer::Status::Ok);
        CHECK(rec.provenance == 0xCAFEBABEULL);
        CHECK(same_ghrr(rec.key, steer::evidence_key(0xCAFEBABEULL)));

        physics::Ghrr4x4 recovered{};
        CHECK(steer::unbind_evidence(rec, &recovered, 1e-4) == steer::Status::Ok);
        CHECK_MSG(physics::ghrr_frobenius_diff(recovered, value) < 1e-4,
                  "unbind(bind(v, k), k) must recover v");

        double residual = std::numeric_limits<double>::infinity();
        CHECK(steer::verify_evidence(rec, value, 1e-4, &residual) == steer::Status::Ok);
        CHECK_MSG(residual < 1e-4, "honest evidence residual must be tiny");
    }

    // Payload tamper -> RED:tampered.
    {
        steer::EvidenceRecord rec;
        CHECK(steer::bind_evidence(7, value, &rec) == steer::Status::Ok);
        rec.bound.re[3] += 0.5f;
        double residual = 0.0;
        const steer::Status s = steer::verify_evidence(rec, value, 1e-4, &residual);
        CHECK(s == steer::Status::Tampered);
        CHECK(residual > 1e-4);
        CHECK(std::string(steer::status_tag(s)) == "RED:tampered");
    }

    // Provenance/key tamper -> detected before unbinding.
    {
        steer::EvidenceRecord rec;
        CHECK(steer::bind_evidence(7, value, &rec) == steer::Status::Ok);
        rec.key = steer::evidence_key(8);
        physics::Ghrr4x4 recovered{};
        CHECK(steer::unbind_evidence(rec, &recovered, 1e-4) == steer::Status::Tampered);
    }

    // Non-finite payload and null output.
    {
        auto bad = value;
        bad.im[5] = std::numeric_limits<float>::quiet_NaN();
        steer::EvidenceRecord rec;
        CHECK(steer::bind_evidence(1, bad, &rec) == steer::Status::NonFinite);
        CHECK(steer::bind_evidence(1, value, nullptr) == steer::Status::InvalidArgument);

        physics::Ghrr4x4 recovered{};
        CHECK(steer::bind_evidence(1, value, &rec) == steer::Status::Ok);
        CHECK(steer::unbind_evidence(rec, nullptr, 1e-4) == steer::Status::InvalidArgument);
        CHECK(steer::unbind_evidence(rec, &recovered, -1.0) ==
              steer::Status::InvalidArgument);
    }
}

// ---------------------------------------------------------------------------
// 5. Composite steering plan
// ---------------------------------------------------------------------------
steer::SteeringPlan make_valid_plan() {
    steer::SteeringPlan plan;
    plan.relax.rows = 4;
    plan.relax.cols = 4;
    plan.relax.coupling = 0.3f;
    plan.relax.step = 0.2f;
    plan.relax.max_iters = 64;

    plan.steering.resize(16);
    plan.evidence.resize(16);
    for (size_t i = 0; i < 16; ++i) {
        plan.steering[i] = next_val(-1.5f, 1.5f);
        plan.evidence[i] = static_cast<float>(std::sin(0.3 * static_cast<double>(i)));
    }
    plan.spectral = make_noise(64);

    const float aa[4] = {0.2f, 0.7f, 1.3f, -0.4f};
    const float ab[4] = {1.1f, -0.6f, 0.3f, 0.9f};
    const float ac[4] = {-0.5f, 0.4f, 2.0f, 0.1f};
    const auto A = physics::ghrr_from_angles(aa, 0.85f);
    const auto B = physics::ghrr_from_angles(ab, 0.75f);
    const auto C = physics::ghrr_from_angles(ac, 0.65f);
    plan.claim_ab = A;
    plan.evidence_bc = B;
    plan.claim_cd = C;
    plan.evidence_da = physics::ghrr_bind(physics::ghrr_bind(A, B), physics::ghrr_dagger(C));

    const auto value = physics::ghrr_from_angles(ac, 0.5f);
    if (steer::bind_evidence(0xCAFEBABEULL, value, &plan.record) == steer::Status::Ok) {
        plan.expected = value;
        plan.check_record = true;
    }
    return plan;
}

bool same_report(const steer::PlanReport & a, const steer::PlanReport & b) {
    return a.status == b.status &&
           a.evidence_status == b.evidence_status &&
           a.bind_residual == b.bind_residual &&
           a.plaquette.holonomy_trace == b.plaquette.holonomy_trace &&
           a.plaquette.contradiction_defect == b.plaquette.contradiction_defect &&
           a.plaquette.consistent == b.plaquette.consistent &&
           a.spectral.flatness == b.spectral.flatness &&
           a.spectral.entropy_bits == b.spectral.entropy_bits &&
           a.spectral.accepted == b.spectral.accepted &&
           a.relax.energy_before == b.relax.energy_before &&
           a.relax.energy_after == b.relax.energy_after &&
           a.relax.iters_run == b.relax.iters_run &&
           a.relax.contraction_rho == b.relax.contraction_rho &&
           a.relax.norm_before == b.relax.norm_before &&
           a.relax.norm_after == b.relax.norm_after;
}

void test_steering_plan() {
    std::printf("[SECTION] steer::evaluate_steering_plan\n");

    const steer::PlanConfig cfg;
    const steer::SteeringPlan base = make_valid_plan();

    // Fully consistent plan passes every gate.
    {
        steer::SteeringPlan plan = base;
        steer::PlanReport rep;
        CHECK(steer::evaluate_steering_plan(plan, cfg, &rep) == steer::Status::Ok);
        CHECK(rep.evidence_status == steer::Status::Ok);
        CHECK(rep.plaquette.status == steer::Status::Ok);
        CHECK(rep.spectral.status == steer::Status::Ok);
        CHECK(rep.relax.status == steer::Status::Ok);
        CHECK(rep.bind_residual < cfg.bind_residual);
        CHECK(rep.relax.energy_non_increasing);
        CHECK(rep.relax.norm_bounded);
    }

    // Deterministic telemetry: same plan in, bit-identical report out.
    {
        steer::SteeringPlan p1 = base;
        steer::SteeringPlan p2 = base;
        steer::PlanReport r1;
        steer::PlanReport r2;
        CHECK(steer::evaluate_steering_plan(p1, cfg, &r1) == steer::Status::Ok);
        CHECK(steer::evaluate_steering_plan(p2, cfg, &r2) == steer::Status::Ok);
        CHECK(same_report(r1, r2));
        CHECK(p1.steering == p2.steering);
    }

    // Contradictory claim/evidence loop -> RED.
    {
        steer::SteeringPlan plan = base;
        plan.evidence_da = physics::ghrr_identity(); // no longer closes A*B*C^dagger
        steer::PlanReport rep;
        CHECK(steer::evaluate_steering_plan(plan, cfg, &rep) ==
              steer::Status::RedInconsistent);
        CHECK(rep.plaquette.status == steer::Status::RedInconsistent);
        CHECK(rep.spectral.status == steer::Status::Ok);
    }

    // Tampered evidence record -> RED:tampered (dominates an OK loop).
    {
        steer::SteeringPlan plan = base;
        plan.record.bound.im[1] += 0.25f;
        steer::PlanReport rep;
        CHECK(steer::evaluate_steering_plan(plan, cfg, &rep) == steer::Status::Tampered);
        CHECK(rep.evidence_status == steer::Status::Tampered);
        CHECK(rep.bind_residual > cfg.bind_residual);
    }

    // Collapsed spectral probe -> NODATA.
    {
        steer::SteeringPlan plan = base;
        plan.spectral = make_tone(64, 8.0);
        steer::PlanReport rep;
        CHECK(steer::evaluate_steering_plan(plan, cfg, &rep) ==
              steer::Status::NoDataUncertain);
        CHECK(rep.spectral.status == steer::Status::NoDataUncertain);
        CHECK(rep.spectral.collapsed);
        CHECK(rep.plaquette.status == steer::Status::Ok);
    }

    // Shape mismatch dominates the aggregate.
    {
        steer::SteeringPlan plan = base;
        plan.steering.resize(15);
        steer::PlanReport rep;
        CHECK(steer::evaluate_steering_plan(plan, cfg, &rep) ==
              steer::Status::ShapeMismatch);
        CHECK(rep.relax.status == steer::Status::ShapeMismatch);
        CHECK(rep.plaquette.status == steer::Status::Ok);
    }

    // Non-finite evidence field dominates the aggregate.
    {
        steer::SteeringPlan plan = base;
        plan.evidence[5] = std::numeric_limits<float>::quiet_NaN();
        steer::PlanReport rep;
        CHECK(steer::evaluate_steering_plan(plan, cfg, &rep) == steer::Status::NonFinite);
        CHECK(rep.relax.status == steer::Status::NonFinite);
    }
}

} // namespace

int main() {
    test_status_tags();
    test_relax_steering_vector();
    test_plaquette_gate();
    test_spectral_guard();
    test_ghrr_evidence();
    test_steering_plan();

    std::printf("\n%d checks passed, %d failed\n", g_tr.passed, g_tr.failed);
    if (g_tr.failed != 0) {
        std::printf("RESULT: FAIL\n");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
