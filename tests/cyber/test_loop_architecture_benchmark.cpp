// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_architecture_benchmark; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 tests for the R328 unified looped-reasoning benchmark
// (cyber_llama::loop_bench). All fixtures are SYNTHETIC and run on classical
// CPU only; nothing here is a live-model accuracy, quantum or physical-time
// claim. Zero external test framework dependencies.

#include "cyber_llama/loop_architecture_benchmark.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::loop_bench;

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

// Small bounded suite used by most tests.
Config small_config() {
    Config c = default_config();
    c.dim = 8u;
    c.eval_budget = 64u;
    c.max_loops = 64u;
    c.determinism_check = true;
    return c;
}

const Report & suite() {
    static const Report report = run_benchmark(small_config());
    return report;
}

const RunRecord * find_run(const Report & report, TaskFamily family, Mechanism arm) {
    for (const RunRecord & r : report.runs) {
        if (r.family == family && r.arm == arm) return &r;
    }
    return nullptr;
}

const FamilySummary * find_family(const Report & report, TaskFamily family) {
    for (const FamilySummary & f : report.families) {
        if (f.family == family) return &f;
    }
    return nullptr;
}

bool contains(const std::vector<Mechanism> & v, Mechanism m) {
    return std::find(v.begin(), v.end(), m) != v.end();
}

// Lexical JSON sanity: balanced braces/brackets, closed strings, only the
// true/false/null alphabetic tokens outside strings (plus numeric exponents).
bool json_lexically_valid(const std::string & s) {
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
            if (depth < 0) return false;
        } else if (std::isalpha(static_cast<unsigned char>(c)) != 0) {
            size_t j = i;
            while (j < s.size() &&
                   std::isalpha(static_cast<unsigned char>(s[j])) != 0) {
                ++j;
            }
            const std::string token = s.substr(i, j - i);
            if (token == "true" || token == "false" || token == "null") {
                i = j - 1;
            } else if ((token == "e" || token == "E") && i > 0 &&
                       std::isdigit(static_cast<unsigned char>(s[i - 1])) != 0) {
                // numeric exponent
            } else {
                return false;
            }
        }
    }
    return !in_string && depth == 0;
}

// ---------------------------------------------------------------------------
// Metadata / names
// ---------------------------------------------------------------------------

void test_metadata_and_names() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(claim()).find("no quantum") != std::string::npos);
    CHECK(std::string(boundary_notice()).find("SYNTHETIC") != std::string::npos);

    for (uint32_t i = 0; i < kTaskFamilyCount; ++i) {
        const TaskFamily f = static_cast<TaskFamily>(i);
        const std::string name = task_family_name(f);
        CHECK(!name.empty());
        CHECK(name != "unknown");
        TaskFamily round = TaskFamily::Contraction;
        CHECK(task_family_from_name(name, round));
        CHECK(round == f);
    }
    for (uint32_t i = 0; i < kMechanismCount; ++i) {
        const Mechanism m = static_cast<Mechanism>(i);
        const std::string name = mechanism_name(m);
        CHECK(!name.empty());
        CHECK(name != "unknown");
        Mechanism round = Mechanism::PlainFixedCount;
        CHECK(mechanism_from_name(name, round));
        CHECK(round == m);
    }
    TaskFamily bad_family = TaskFamily::Contraction;
    Mechanism bad_arm = Mechanism::PlainFixedCount;
    CHECK(!task_family_from_name("not-a-task", bad_family));
    CHECK(!mechanism_from_name("not-an-arm", bad_arm));
    CHECK(mechanism_is_control(Mechanism::PlainFixedCount));
    CHECK(mechanism_is_control(Mechanism::PlainRecursive));
    CHECK(!mechanism_is_control(Mechanism::Anderson));
}

// ---------------------------------------------------------------------------
// SHA-256 known-answer vectors
// ---------------------------------------------------------------------------

void test_sha256_vectors() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(is_sha256_hex(sha256_hex("golden")));
    CHECK(!is_sha256_hex("deadbeef"));
    CHECK(!is_sha256_hex(std::string(64, 'G')));
}

// ---------------------------------------------------------------------------
// Typed status vocabulary
// ---------------------------------------------------------------------------

void test_status_helpers() {
    CHECK(status_ok(RunStatus::Ok));
    CHECK(!status_ok(RunStatus::NoDataBudgetExhausted));
    CHECK(status_nodata(RunStatus::NoDataInvalidConfig));
    CHECK(status_nodata(RunStatus::NoDataUnavailable));
    CHECK(status_nodata(RunStatus::NoDataBudgetExhausted));
    CHECK(status_nodata(RunStatus::NoDataOperatorError));
    CHECK(status_red(RunStatus::RedNonFinite));
    CHECK(status_red(RunStatus::RedDiverged));
    CHECK(status_red(RunStatus::RedTamper));
    CHECK(status_red(RunStatus::RedDeterminism));
    CHECK(!status_nodata(RunStatus::Ok));
    CHECK(!status_red(RunStatus::Ok));
    CHECK(std::string(status_token(RunStatus::Ok)) == "OK");
    CHECK(std::string(status_token(RunStatus::RedDiverged)) == "RED:diverged");
    CHECK(std::string(status_token(RunStatus::NoDataUnavailable)) ==
          "NODATA:module-unavailable");
}

// ---------------------------------------------------------------------------
// Config validation
// ---------------------------------------------------------------------------

void test_config_validation() {
    Config ok = small_config();
    std::string reason;
    CHECK(validate_config(ok, &reason));

    Config bad = ok;
    bad.dim = 0u;
    CHECK(!validate_config(bad, &reason));

    bad = ok;
    bad.dim = 7u; // odd
    CHECK(!validate_config(bad, &reason));

    bad = ok;
    bad.eval_budget = 0u;
    CHECK(!validate_config(bad, &reason));

    bad = ok;
    bad.max_loops = 0u;
    CHECK(!validate_config(bad, &reason));

    bad = ok;
    bad.residual_tol = 0.0;
    CHECK(!validate_config(bad, &reason));

    bad = ok;
    bad.tasks = {static_cast<TaskFamily>(999)};
    CHECK(!validate_config(bad, &reason));

    bad = ok;
    bad.arms = {static_cast<Mechanism>(999)};
    CHECK(!validate_config(bad, &reason));
}

// ---------------------------------------------------------------------------
// Full-suite structure, budgets, typed status and summary invariants
// ---------------------------------------------------------------------------

void test_suite_structure() {
    const Report & report = suite();
    CHECK(report.status == RunStatus::Ok);
    CHECK(report.synthetic);
    CHECK(report.execution_class == execution_class());
    CHECK(report.resolved_tasks.size() == kTaskFamilyCount);
    CHECK(report.resolved_arms.size() == kMechanismCount);
    CHECK(report.families.size() == kTaskFamilyCount);
    CHECK(report.runs.size() == kTaskFamilyCount * kMechanismCount);
    CHECK(report.deterministic);
    CHECK(report.ok_runs + report.nodata_runs + report.red_runs == report.runs.size());

    std::string error;
    CHECK_MSG(verify_report(report, &error), error);

    for (const RunRecord & r : report.runs) {
        CHECK(r.arm_evaluations <= small_config().eval_budget);
        CHECK(r.reason == std::string(status_token(r.status)));
        CHECK(r.dim == small_config().dim);
        CHECK(r.task_name == std::string(task_family_name(r.family)));
        CHECK(r.arm_name == std::string(mechanism_name(r.arm)));
        CHECK(r.deterministic);
        CHECK(r.logical_bytes ==
              r.arm_evaluations * 2u * static_cast<uint64_t>(r.dim) * sizeof(double));
        if (r.self_reported_evaluations > 0u) {
            CHECK(r.arm_evaluations >= r.self_reported_evaluations);
        }
        if (r.solved) {
            CHECK(r.converged);
            CHECK(!status_red(r.status));
            CHECK(std::isfinite(r.task_error));
            CHECK(std::isfinite(r.final_residual));
        }
        if (r.status == RunStatus::Ok) {
            CHECK(r.receipt_verified);
            CHECK(is_sha256_hex(r.arm_receipt_sha256));
        }
        if (r.arm == Mechanism::LatentBeam || r.arm == Mechanism::LatentGreedy ||
            r.arm == Mechanism::Anderson || r.arm == Mechanism::Nesterov ||
            r.arm == Mechanism::HeunRk2 || r.arm == Mechanism::BanachDamped ||
            r.arm == Mechanism::DormandPrince) {
            CHECK(r.state_bytes > 0u);
        }
    }

    for (const FamilySummary & f : report.families) {
        CHECK(f.ranking.size() == kMechanismCount);
        CHECK(!f.best_arm.empty());
        CHECK(f.pareto.size() >= 1u);
        CHECK(f.pareto.size() <= kMechanismCount);
        for (Mechanism m : f.pareto) CHECK(contains(f.ranking, m));
        for (Mechanism m : f.pareto_bytes) CHECK(contains(f.ranking, m));
        for (const MatchedControl & c : f.controls) {
            CHECK(c.arm != c.control);
            CHECK(!std::string(comparison_outcome_name(c.outcome)).empty());
        }
        CHECK(f.any_solved == !f.all_failed);
    }

    // At least one family must report an advanced mechanism at parity/loss:
    // honest negatives are a required output, not an afterthought.
    bool any_negative = false;
    for (const FamilySummary & f : report.families) {
        if (!f.honest_negatives.empty()) any_negative = true;
    }
    CHECK(any_negative);
}

// ---------------------------------------------------------------------------
// Family expectations (deterministic fixtures)
// ---------------------------------------------------------------------------

void test_family_expectations() {
    const Report & report = suite();

    const RunRecord * plain_unimodal =
        find_run(report, TaskFamily::UnimodalParity, Mechanism::PlainFixedCount);
    CHECK(plain_unimodal != nullptr);
    if (plain_unimodal != nullptr) CHECK(plain_unimodal->solved);

    const RunRecord * plain_contraction =
        find_run(report, TaskFamily::Contraction, Mechanism::PlainFixedCount);
    CHECK(plain_contraction != nullptr);
    if (plain_contraction != nullptr) CHECK(plain_contraction->solved);

    const RunRecord * anderson_ill =
        find_run(report, TaskFamily::IllConditioned, Mechanism::Anderson);
    const RunRecord * plain_ill =
        find_run(report, TaskFamily::IllConditioned, Mechanism::PlainFixedCount);
    CHECK(anderson_ill != nullptr);
    CHECK(plain_ill != nullptr);
    if (anderson_ill != nullptr && plain_ill != nullptr &&
        std::isfinite(anderson_ill->task_error) && std::isfinite(plain_ill->task_error)) {
        CHECK(anderson_ill->task_error < plain_ill->task_error);
    }

    const FamilySummary * divergent = find_family(report, TaskFamily::DivergentTrap);
    CHECK(divergent != nullptr);
    if (divergent != nullptr) {
        CHECK(divergent->all_failed);
        CHECK(!divergent->any_solved);
    }
}

// ---------------------------------------------------------------------------
// Determinism and receipt
// ---------------------------------------------------------------------------

void test_determinism_and_receipt() {
    Config c = small_config();
    c.tasks = {TaskFamily::Oscillatory, TaskFamily::AssociativeRecall};
    c.arms = {Mechanism::PlainRecursive, Mechanism::Anderson, Mechanism::LatentGreedy};
    const Report a = run_benchmark(c);
    const Report b = run_benchmark(c);
    CHECK(a.status == RunStatus::Ok);
    CHECK(a.runs.size() == 6u);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(canonical_report_json(a) == canonical_report_json(b));
    CHECK(is_sha256_hex(a.receipt_sha256));
    CHECK(a.receipt_sha256 == compute_receipt_sha256(a));
    std::string error;
    CHECK_MSG(verify_report(a, &error), error);

    const std::string json = canonical_report_json(a);
    CHECK(json_lexically_valid(json));
    CHECK(json.find("\"synthetic\":true") != std::string::npos);
    CHECK(json.find("\"wall_time_informational\":true") != std::string::npos);
    CHECK(json.find("\"wall_ms\"") == std::string::npos);
    CHECK(json.find("\"receipt_sha256\":\"" + a.receipt_sha256 + "\"") !=
          std::string::npos);
    CHECK(json.front() == '{');
    CHECK(json.back() == '}');
}

// ---------------------------------------------------------------------------
// Tamper detection
// ---------------------------------------------------------------------------

void test_tamper_detection() {
    Report copy = suite();
    CHECK(copy.runs.size() > 2u);

    Report metric = copy;
    metric.runs[0].final_residual += 1.0;
    std::string error;
    CHECK(!verify_report(metric, &error));
    CHECK(error.rfind("RED:tampered", 0) == 0);

    Report flag = copy;
    flag.runs[0].solved = !flag.runs[0].solved;
    CHECK(!verify_report(flag, &error));
    CHECK(error.rfind("RED:tampered", 0) == 0);

    Report digest = copy;
    digest.receipt_sha256[0] = (digest.receipt_sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_report(digest, &error));
    CHECK(error.rfind("RED:tampered", 0) == 0);

    Report family = copy;
    family.families[0].best_error += 1.0;
    CHECK(!verify_report(family, &error));
    CHECK(error.rfind("RED:tampered", 0) == 0);

    CHECK(verify_report(copy, &error));
}

// ---------------------------------------------------------------------------
// Fail-closed invalid configuration
// ---------------------------------------------------------------------------

void test_invalid_config_fails_closed() {
    Config c = small_config();
    c.eval_budget = 0u;
    const Report report = run_benchmark(c);
    CHECK(report.status == RunStatus::NoDataInvalidConfig);
    CHECK(report.reason == "NODATA:invalid-config");
    CHECK(report.runs.empty());
    CHECK(report.families.empty());
    CHECK(report.deterministic);
    CHECK(is_sha256_hex(report.receipt_sha256));
    std::string error;
    CHECK_MSG(verify_report(report, &error), error);
    const std::string json = canonical_report_json(report);
    CHECK(json_lexically_valid(json));
    CHECK(json.find("NODATA:invalid-config") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Unavailable modules are typed NODATA, never a silent pass
// ---------------------------------------------------------------------------

void test_unavailable_modules() {
    Config c = small_config();
    c.determinism_check = false;
    c.tasks = {TaskFamily::Contraction};
    c.arms = {Mechanism::Anderson, Mechanism::LatentBeam};
    c.include_r308 = false;
    c.include_r312 = false;
    const Report report = run_benchmark(c);
    CHECK(report.status == RunStatus::Ok);
    CHECK(report.runs.size() == 2u);
    for (const RunRecord & r : report.runs) {
        CHECK(r.status == RunStatus::NoDataUnavailable);
        CHECK(r.reason == "NODATA:module-unavailable");
        CHECK(!r.solved);
        CHECK(!r.converged);
        CHECK(r.arm_evaluations == 0u);
    }
    std::string error;
    CHECK_MSG(verify_report(report, &error), error);
}

// ---------------------------------------------------------------------------
// Single-cell resolution
// ---------------------------------------------------------------------------

void test_single_cell() {
    Config c = small_config();
    c.eval_budget = 32u;
    c.tasks = {TaskFamily::UnimodalParity};
    c.arms = {Mechanism::PlainFixedCount};
    const Report report = run_benchmark(c);
    CHECK(report.resolved_tasks.size() == 1u);
    CHECK(report.resolved_arms.size() == 1u);
    CHECK(report.runs.size() == 1u);
    CHECK(report.families.size() == 1u);
    CHECK(report.runs[0].solved);
    CHECK(report.runs[0].arm_evaluations <= 32u);
    CHECK(report.solved_runs == 1u);
    std::string error;
    CHECK_MSG(verify_report(report, &error), error);
}

} // namespace

int main() {
    test_metadata_and_names();
    test_sha256_vectors();
    test_status_helpers();
    test_config_validation();
    test_suite_structure();
    test_family_expectations();
    test_determinism_and_receipt();
    test_tamper_detection();
    test_invalid_config_fails_closed();
    test_unavailable_modules();
    test_single_cell();

    std::printf("loop_architecture_benchmark: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
