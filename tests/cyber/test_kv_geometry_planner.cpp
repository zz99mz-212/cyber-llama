// Standalone C++17 unit test for the latent-geometry-aware KV compression
// planner (R226). Zero external test framework dependencies.
//
// SYNTHETIC fixtures only: the latent covariance spectra, principal angles,
// holonomy magnitudes and error curves are hand-written synthetic structures,
// not measurements from a real model or a live benchmark. Results here are
// proof obligations on synthetic geometry, not model-quality claims. The
// planner is classical CPU code; nothing here claims quantum advantage or a
// physical spacetime interpretation.

#include "cyber_llama/kv_geometry_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvgeom;

constexpr double kPi = 3.14159265358979323846;

KvGeomUnit make_unit(uint32_t head, const std::vector<double> & eigenvalues,
                     double sensitivity, std::vector<double> angles,
                     double holonomy, uint64_t elements = 1024) {
    KvGeomUnit unit;
    unit.id.layer = 0;
    unit.id.head = head;
    unit.id.stream = (head % 2 == 0) ? KvGeomStream::Key : KvGeomStream::Value;
    unit.elements = elements;
    unit.overhead_bytes = 0;
    unit.geometry.covariance_eigenvalues = eigenvalues;
    unit.geometry.principal_angles = std::move(angles);
    unit.geometry.holonomy = holonomy;
    unit.geometry.attention_sensitivity = sensitivity;
    unit.constraints.min_bits = 2;
    unit.constraints.max_bits = 8;
    unit.constraints.allow_rank = true;
    unit.constraints.rank_min = 4;
    unit.constraints.rank_max = 32;
    unit.constraints.rank_step = 4;
    unit.constraints.rank_unit_bytes = 32;
    unit.constraints.allow_lossless = true;
    return unit;
}

KvGeomPlannerConfig base_config(uint64_t budget) {
    KvGeomPlannerConfig cfg;
    cfg.total_byte_budget = budget;
    cfg.raw_bits_per_element = 16;
    cfg.method = KvGeomPlanMethod::Greedy;
    cfg.sensitive_threshold = 1.0; // no implicit protection in matched tests
    return cfg;
}

std::vector<KvGeomUnit> structured_units() {
    std::vector<KvGeomUnit> units;
    std::vector<double> a;
    std::vector<double> b;
    std::vector<double> c;
    std::vector<double> d;
    for (int i = 0; i < 32; ++i) {
        a.push_back(100.0 * std::pow(0.5, i));
        b.push_back(1.0);
        c.push_back(10.0);
        d.push_back(5.0 * std::pow(0.98, i));
    }
    units.push_back(make_unit(0, a, 0.0, {0.0, 0.0}, 0.0));
    units.push_back(make_unit(1, b, 0.0, {0.2, 0.3}, 0.2));
    units.push_back(make_unit(2, c, 100.0, {0.2, 0.3}, 0.2));
    units.push_back(make_unit(3, d, 0.0, {0.1, 0.1}, 0.1));
    return units;
}

std::vector<KvGeomUnit> isotropic_units() {
    std::vector<KvGeomUnit> units;
    for (uint32_t head = 0; head < 3; ++head) {
        units.push_back(make_unit(head, {1.0, 1.0, 1.0, 1.0}, 1.0, {0.0, 0.0}, 0.0));
    }
    return units;
}

// -----------------------------------------------------------------------------
// 1. SHA-256
// -----------------------------------------------------------------------------

void test_sha256() {
    CHECK(kv_geom_sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(kv_geom_sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(kv_geom_sha256_hex("abc") == kv_geom_sha256_hex(std::string("abc")));
}

// -----------------------------------------------------------------------------
// 2. Metrics and importance
// -----------------------------------------------------------------------------

void test_metrics_and_importance() {
    KvGeomLatentSignature sig;
    sig.covariance_eigenvalues = {4.0, 1.0};
    sig.principal_angles = {0.0, kPi / 2.0};
    sig.holonomy = kPi;
    sig.attention_sensitivity = 3.0;

    const char * reason = nullptr;
    CHECK(kv_geom_signature_valid(sig, &reason));
    CHECK_MSG(std::string(reason) == "OK", "valid signature reason");

    KvGeomDerivedMetrics metrics;
    CHECK(kv_geom_derive_metrics(sig, metrics, &reason));
    CHECK(metrics.ambient_dim == 2);
    CHECK(metrics.has_covariance);
    CHECK(std::fabs(metrics.spectral_energy - 5.0) < 1e-12);
    CHECK(std::fabs(metrics.max_eigenvalue - 4.0) < 1e-12);
    CHECK(std::fabs(metrics.stable_rank - 1.25) < 1e-12);
    CHECK(std::fabs(metrics.participation_ratio - 25.0 / 17.0) < 1e-12);
    CHECK(std::fabs(metrics.anisotropy - (1.0 - (25.0 / 17.0) / 2.0)) < 1e-12);
    CHECK(std::fabs(metrics.principal_overlap - 0.5) < 1e-12);
    CHECK(std::fabs(metrics.mean_principal_angle - kPi / 4.0) < 1e-12);
    CHECK(std::fabs(metrics.grassmann_distance - kPi / 2.0) < 1e-12);
    CHECK(std::fabs(metrics.holonomy_normalized - 1.0) < 1e-12);
    CHECK(std::fabs(metrics.sensitivity_normalized - 0.75) < 1e-12);

    KvGeomImportanceWeights weights;
    const double importance = kv_geom_importance(metrics, weights);
    CHECK(importance > 0.0 && importance <= 1.0);

    KvGeomDerivedMetrics low = metrics;
    low.sensitivity_normalized = 0.0;
    KvGeomDerivedMetrics high = metrics;
    high.sensitivity_normalized = 1.0;
    CHECK(kv_geom_importance(high, weights) >= kv_geom_importance(low, weights));

    KvGeomImportanceWeights zero;
    zero.effective_dimension = 0.0;
    zero.participation = 0.0;
    zero.subspace = 0.0;
    zero.holonomy = 0.0;
    zero.attention = 0.0;
    CHECK(kv_geom_importance(metrics, zero) == 0.0);

    // Declared summaries are the fallback when no covariance is supplied.
    KvGeomLatentSignature declared;
    declared.effective_rank = 8.0;
    declared.participation_ratio = 6.0;
    CHECK(kv_geom_signature_valid(declared, &reason));
    KvGeomDerivedMetrics declared_metrics;
    CHECK(kv_geom_derive_metrics(declared, declared_metrics, &reason));
    CHECK(declared_metrics.ambient_dim == 8);
    CHECK(std::fabs(declared_metrics.effective_rank - 8.0) < 1e-12);
}

// -----------------------------------------------------------------------------
// 3. Typed rejection
// -----------------------------------------------------------------------------

void test_typed_rejection() {
    const char * reason = nullptr;

    KvGeomLatentSignature missing;
    CHECK(!kv_geom_signature_valid(missing, &reason));
    CHECK_MSG(std::string(reason) == "NODATA:missing-geometry", "missing geometry");

    KvGeomLatentSignature nan_sig;
    nan_sig.covariance_eigenvalues = {1.0, std::nan("")};
    CHECK(!kv_geom_signature_valid(nan_sig, &reason));
    CHECK_MSG(std::string(reason) == "NODATA:non-finite", "NaN eigenvalue");

    KvGeomLatentSignature negative;
    negative.covariance_eigenvalues = {1.0, -1.0};
    CHECK(!kv_geom_signature_valid(negative, &reason));
    CHECK_MSG(std::string(reason) == "NODATA:invalid-input", "negative eigenvalue");

    KvGeomLatentSignature angle;
    angle.effective_rank = 4.0;
    angle.principal_angles = {2.0};
    CHECK(!kv_geom_signature_valid(angle, &reason));
    CHECK_MSG(std::string(reason) == "NODATA:invalid-input", "angle out of range");

    KvGeomLatentSignature holonomy;
    holonomy.effective_rank = 4.0;
    holonomy.holonomy = -1.0;
    CHECK(!kv_geom_signature_valid(holonomy, &reason));
    CHECK_MSG(std::string(reason) == "NODATA:invalid-input", "negative holonomy");

    const KvGeomPlannerConfig cfg = base_config(4096);

    std::vector<KvGeomUnit> units;
    KvGeomPlan plan = kv_geom_plan(units, cfg);
    CHECK(plan.status == KvGeomStatus::NoDataEmpty);

    KvGeomUnit unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    unit.present = false;
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::NoDataMissing);

    unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    unit.elements = 0;
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::NoDataInvalid);

    unit = make_unit(0, {1.0, std::nan("")}, 1.0, {0.0}, 0.0);
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::NoDataNonFinite);

    unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    unit.geometry.covariance_eigenvalues.clear();
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::NoDataMissing);
    CHECK_MSG(std::string(plan.reason) == "NODATA:missing-geometry", "plan reason");

    const KvGeomUnit a = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    KvGeomUnit duplicate = a;
    plan = kv_geom_plan({a, duplicate}, cfg);
    CHECK(plan.status == KvGeomStatus::NoDataInvalid);

    unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    KvGeomPlannerConfig bad_ratio = cfg;
    bad_ratio.total_byte_budget = 0;
    bad_ratio.target_compression_ratio = 0.5;
    plan = kv_geom_plan({unit}, bad_ratio);
    CHECK(plan.status == KvGeomStatus::RedConstraintConflict);
    CHECK_MSG(std::string(plan.reason) == "RED:constraint-conflict", "ratio < 1");

    unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    unit.constraints.pinned = true;
    unit.constraints.pinned_kind = KvGeomRateKind::BitRate;
    unit.constraints.pinned_bits = 9;
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::RedConstraintConflict);
}

// -----------------------------------------------------------------------------
// 4. Budgets
// -----------------------------------------------------------------------------

void test_budgets() {
    const KvGeomUnit unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);

    KvGeomPlannerConfig tiny = base_config(1);
    KvGeomPlan plan = kv_geom_plan({unit}, tiny);
    CHECK(plan.status == KvGeomStatus::RedImpossibleBudget);
    CHECK_MSG(std::string(plan.reason) == "RED:impossible-budget", "tiny budget");

    KvGeomPlannerConfig ratio = base_config(0);
    ratio.target_compression_ratio = 2.0;
    plan = kv_geom_plan({unit}, ratio);
    CHECK(plan.status == KvGeomStatus::Ok);
    CHECK_MSG(plan.byte_budget == 1024, "raw 2048 / ratio 2 = 1024");

    KvGeomPlannerConfig both = ratio;
    both.total_byte_budget = 768;
    plan = kv_geom_plan({unit}, both);
    CHECK(plan.status == KvGeomStatus::Ok);
    CHECK_MSG(plan.byte_budget == 768, "smaller of explicit and ratio budget");
}

// -----------------------------------------------------------------------------
// 5. Pinned, protected and lossless guards
// -----------------------------------------------------------------------------

void test_guards() {
    KvGeomUnit unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    unit.constraints.pinned = true;
    unit.constraints.pinned_kind = KvGeomRateKind::BitRate;
    unit.constraints.pinned_bits = 3;

    KvGeomPlannerConfig cfg = base_config(384);
    KvGeomPlan plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::Ok);
    CHECK(plan.allocations.size() == 1);
    CHECK(plan.allocations[0].kind == KvGeomRateKind::BitRate);
    CHECK(plan.allocations[0].bits == 3);
    CHECK(plan.allocations[0].pinned);
    CHECK(plan.allocations[0].bytes == 384);

    // Attention-critical floor.
    unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    unit.constraints.allow_rank = false;
    cfg = base_config(768);
    cfg.sensitive_threshold = 0.5;
    cfg.sensitive_min_bits = 6;
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::Ok);
    CHECK(plan.allocations.size() == 1);
    CHECK(plan.allocations[0].protected_unit);
    CHECK(plan.allocations[0].kind == KvGeomRateKind::BitRate ||
          plan.allocations[0].kind == KvGeomRateKind::Lossless);
    CHECK(plan.allocations[0].kind != KvGeomRateKind::BitRate ||
          plan.allocations[0].bits >= 6);

    // Explicit critical flag with a threshold that no importance can reach.
    unit.attention_critical = true;
    cfg.sensitive_threshold = 1.0;
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::Ok);
    CHECK(plan.allocations[0].protected_unit);

    // Lossless fallback threshold.
    unit = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    unit.attention_critical = true;
    unit.constraints.allow_rank = false;
    unit.constraints.max_bits = 2;
    cfg = base_config(2048);
    cfg.sensitive_threshold = 1.0;
    cfg.sensitive_min_bits = 0;
    cfg.lossless_guard_error = 0.01;
    plan = kv_geom_plan({unit}, cfg);
    CHECK(plan.status == KvGeomStatus::Ok);
    CHECK(plan.allocations.size() == 1);
    CHECK(plan.allocations[0].kind == KvGeomRateKind::Lossless);
    CHECK(plan.allocations[0].lossless_fallback);
    CHECK(plan.allocations[0].error == 0.0);
}

// -----------------------------------------------------------------------------
// 6. Structured geometry: geometry-aware wins at equal bytes
// -----------------------------------------------------------------------------

void test_structured_geometry() {
    const std::vector<KvGeomUnit> units = structured_units();
    // 2048 bytes is exactly the 4-bit-per-element uniform cost, so every plan
    // in the comparison is matched at equal-or-lower bytes.
    KvGeomPlannerConfig cfg = base_config(2048);
    const KvGeomPlan uniform_only = kv_geom_plan_uniform(units, cfg);
    CHECK(uniform_only.status == KvGeomStatus::Ok);
    CHECK(uniform_only.total_bytes == 2048);

    const KvGeomControlSuite suite = kv_geom_plan_with_controls(units, cfg);
    CHECK(suite.geometry.status == KvGeomStatus::Ok);
    CHECK(suite.uniform.status == KvGeomStatus::Ok);
    CHECK(suite.static_control.status == KvGeomStatus::Ok);
    CHECK(suite.blind.status == KvGeomStatus::Ok);
    CHECK(suite.geometry.geometry_informative);
    CHECK(suite.geometry.total_bytes <= suite.uniform.total_bytes);

    CHECK_MSG(suite.comparison.comparable, "controls comparable");
    CHECK_MSG(suite.comparison.geometry_beats_uniform,
              "geometry beats uniform at equal-or-lower bytes");
    CHECK_MSG(suite.comparison.geometry_beats_static, "geometry beats static");
    CHECK_MSG(suite.comparison.geometry_beats_blind, "geometry beats blind");
    CHECK(suite.comparison.score_geometry < suite.comparison.score_uniform);
    CHECK(suite.comparison.score_geometry < suite.comparison.score_blind);
    CHECK(suite.geometry.retention > suite.uniform.retention);
    CHECK(suite.geometry.total_weighted_error < suite.uniform.total_weighted_error);

    // The concentrated unit is cheap to represent: it must never receive more
    // bytes than the flat, high-importance unit.
    uint64_t concentrated_bytes = 0;
    uint64_t important_bytes = 0;
    for (const KvGeomUnitAllocation & alloc : suite.geometry.allocations) {
        if (alloc.id.head == 0) {
            concentrated_bytes = alloc.bytes;
        }
        if (alloc.id.head == 2) {
            important_bytes = alloc.bytes;
        }
    }
    CHECK(concentrated_bytes <= important_bytes);
}

// -----------------------------------------------------------------------------
// 7. Isotropic geometry: honest equality, no claimed win
// -----------------------------------------------------------------------------

void test_isotropic_geometry() {
    const std::vector<KvGeomUnit> units = isotropic_units();
    KvGeomPlannerConfig cfg = base_config(1152); // 3 bits for three 1024-element units
    const KvGeomControlSuite suite = kv_geom_plan_with_controls(units, cfg);

    CHECK(suite.geometry.status == KvGeomStatus::Ok);
    CHECK(suite.uniform.status == KvGeomStatus::Ok);
    CHECK(!suite.geometry.geometry_informative);
    CHECK_MSG(suite.geometry.method == KvGeomPlanMethod::Uniform,
              "isotropic geometry reduces to the uniform control");
    CHECK(suite.geometry.total_weighted_error == suite.uniform.total_weighted_error);
    CHECK(suite.geometry.total_bytes == suite.uniform.total_bytes);
    CHECK(suite.comparison.geometry_equal_uniform);
    CHECK(!suite.comparison.geometry_beats_uniform);
    CHECK(!suite.comparison.geometry_beats_static);
}

// -----------------------------------------------------------------------------
// 8. Determinism, canonical form and tamper detection
// -----------------------------------------------------------------------------

void test_determinism_and_tamper() {
    const std::vector<KvGeomUnit> units = structured_units();
    const KvGeomPlannerConfig cfg = base_config(2048);

    const KvGeomPlan first = kv_geom_plan(units, cfg);
    const KvGeomPlan second = kv_geom_plan(units, cfg);
    CHECK(first.status == KvGeomStatus::Ok);
    CHECK(kv_geom_plan_canonical(first) == kv_geom_plan_canonical(second));
    CHECK(first.plan_digest == second.plan_digest);
    CHECK(first.receipt_digest == second.receipt_digest);
    CHECK(kv_geom_verify_receipt(first));
    CHECK(kv_geom_integrity_status(first) == KvGeomStatus::Ok);

    const std::string canonical = kv_geom_plan_canonical(first);
    CHECK(canonical.find("kvgeom-plan-v1") != std::string::npos);
    CHECK(canonical.find(first.plan_digest) == std::string::npos);
    CHECK(canonical.find(first.receipt_digest) == std::string::npos);

    KvGeomPlan tampered_bytes = first;
    tampered_bytes.total_bytes += 1;
    CHECK(!kv_geom_verify_receipt(tampered_bytes));
    CHECK(kv_geom_integrity_status(tampered_bytes) == KvGeomStatus::NoDataTampered);

    KvGeomPlan tampered_alloc = first;
    CHECK(!tampered_alloc.allocations.empty());
    tampered_alloc.allocations[0].error += 1e-6;
    CHECK(!kv_geom_verify_receipt(tampered_alloc));

    KvGeomPlan tampered_method = first;
    tampered_method.method = KvGeomPlanMethod::WaterFilling;
    CHECK(!kv_geom_verify_receipt(tampered_method));

    // Error plans are sealed too, so their receipt verifies.
    KvGeomPlannerConfig tiny = cfg;
    tiny.total_byte_budget = 1;
    const KvGeomPlan failed = kv_geom_plan(units, tiny);
    CHECK(failed.status == KvGeomStatus::RedImpossibleBudget);
    CHECK(kv_geom_verify_receipt(failed));
}

// -----------------------------------------------------------------------------
// 9. Methods and uniform degeneracy
// -----------------------------------------------------------------------------

void test_methods_and_uniform_degeneracy() {
    const std::vector<KvGeomUnit> units = structured_units();
    const KvGeomPlannerConfig base = base_config(2048);
    for (KvGeomPlanMethod method : {KvGeomPlanMethod::Greedy,
                                    KvGeomPlanMethod::Lagrangian,
                                    KvGeomPlanMethod::WaterFilling}) {
        KvGeomPlannerConfig cfg = base;
        cfg.method = method;
        const KvGeomPlan plan = kv_geom_plan(units, cfg);
        CHECK_MSG(plan.status == KvGeomStatus::Ok,
                  std::string("method ok: ") + kv_geom_plan_method_name(method));
        CHECK(plan.total_bytes <= plan.byte_budget);
        CHECK(kv_geom_verify_receipt(plan));
        const KvGeomPlan again = kv_geom_plan(units, cfg);
        CHECK(kv_geom_plan_canonical(plan) == kv_geom_plan_canonical(again));
    }

    // Disjoint bit ladders: no common uniform rate.
    KvGeomUnit a = make_unit(0, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    KvGeomUnit b = make_unit(1, {1.0, 1.0}, 1.0, {0.0}, 0.0);
    a.constraints.allowed_bits = {2, 3};
    b.constraints.allowed_bits = {4, 5};
    const KvGeomPlan no_common = kv_geom_plan_uniform({a, b}, base_config(4096));
    CHECK(no_common.status == KvGeomStatus::NoDataNoCommonRate);

    // Method dispatch through kv_geom_plan.
    KvGeomPlannerConfig dispatch = base_config(2048);
    dispatch.method = KvGeomPlanMethod::Uniform;
    CHECK(kv_geom_plan(units, dispatch).method == KvGeomPlanMethod::Uniform);
    dispatch.method = KvGeomPlanMethod::Static;
    CHECK(kv_geom_plan(units, dispatch).method == KvGeomPlanMethod::Static);
    dispatch.method = KvGeomPlanMethod::GeometryBlind;
    CHECK(kv_geom_plan(units, dispatch).method == KvGeomPlanMethod::GeometryBlind);
}

// -----------------------------------------------------------------------------
// 10. Execution-class honesty
// -----------------------------------------------------------------------------

void test_execution_class() {
    const std::string tag = kv_geom_execution_class();
    CHECK(tag.find("classical-cpu") != std::string::npos);
    CHECK(tag.find("no-spacetime-claim") != std::string::npos);
    CHECK(tag.find("quantum-speedup") == std::string::npos);

    CHECK(std::string(kv_geom_status_reason(KvGeomStatus::RedImpossibleBudget)) ==
          "RED:impossible-budget");
    CHECK(std::string(kv_geom_status_reason(KvGeomStatus::NoDataNoCommonRate)) ==
          "NODATA:no-common-rate");
    CHECK(std::string(kv_geom_rate_kind_name(KvGeomRateKind::TensorRank)) ==
          "tensor-rank");
}

} // namespace

int main() {
    test_sha256();
    test_metrics_and_importance();
    test_typed_rejection();
    test_budgets();
    test_guards();
    test_structured_geometry();
    test_isotropic_geometry();
    test_determinism_and_tamper();
    test_methods_and_uniform_degeneracy();
    test_execution_class();

    std::printf("kv_geometry_planner: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
