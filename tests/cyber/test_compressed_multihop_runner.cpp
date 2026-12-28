// Standalone C++17 synthetic tests for the R259 compressed multi-hop runner.
// SYNTHETIC FIXTURES ONLY: no live model, no weights, no network/GPU access and
// no quantum/plasma/physical-spacetime claim. Zero external test framework.

#include "cyber_llama/compressed_multihop_runner.hpp"

#include <algorithm>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama;
using namespace cyber_llama::cmh;

bool contains_str(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.compare(0, prefix.size(), prefix) == 0;
}

RunnerRequest base_request() {
    RunnerRequest req;
    req.kv.max_relative_error = 0.20;
    req.router.max_evidence = 16;
    req.router.max_evidence_bytes = 65536;
    req.router.budget.max_candidates = 16;
    req.router.budget.max_bytes = 1u << 20;
    req.answer.max_claims = 8;
    return req;
}

// -----------------------------------------------------------------------------
// 1. Happy synthetic compressed multi-hop run
// -----------------------------------------------------------------------------

void test_happy_path() {
    std::printf("[1] happy synthetic compressed multi-hop\n");
    RunnerRequest req = base_request();
    const RunnerReceipt r = run_compressed_multihop(req);

    CHECK(r.status == Status::Ok);
    CHECK(r.reason == "OK");
    CHECK(r.synthetic);
    CHECK(r.execution_class == "classical-cpu-deterministic-synthetic");
    CHECK(!contains_str(r.execution_class, "quantum"));
    CHECK(contains_str(scope_note(), "SYNTHETIC"));
    CHECK(contains_str(scope_note(), "no quantum"));

    CHECK(r.plan_status == hop_compiler::Status::Ok);
    CHECK(r.planned_hops == 3);
    CHECK(r.hops_executed == 3);
    CHECK(r.multi_hop_status == multi_hop::Status::Ok);

    CHECK(r.resolved_names.size() == 3);
    if (r.resolved_names.size() == 3) {
        CHECK(r.resolved_names[0] == "borealis");
        CHECK(r.resolved_names[1] == "cinder");
        CHECK(r.resolved_names[2] == "delta");
    }
    CHECK(r.resolution_correct);
    CHECK(r.matched_claims == 3);
    CHECK(r.expected_claims == 3);
    CHECK(r.quality_score > 0.999);

    CHECK(r.grounded);
    CHECK(r.answer_overall == "FACT");
    CHECK(contains_str(r.answer_text, "FACT [hop0] borealis"));
    CHECK(contains_str(r.answer_text, "FACT [hop2] delta"));
    CHECK(r.citations.size() == 3);
    CHECK(r.nodata.empty());

    CHECK(r.compression.raw_bytes > 0);
    CHECK(r.compression.wire_bytes < r.compression.raw_bytes);
    CHECK(r.compression.effective_bytes < r.compression.raw_bytes);
    CHECK(r.compression.ratio <= kHardMaxKvRatio);
    CHECK(r.compression.within_ratio);
    CHECK(r.compression.within_budget);
    CHECK(r.compression.within_error_floor);
    CHECK(!r.kv_records.empty());

    CHECK(r.halt_accepted);
    CHECK(r.halt_kind == adaptive_halt::DecisionKind::Halt);
    CHECK(r.halt_status == adaptive_halt::Status::Ok);
    CHECK(!r.halt_decision_sha256.empty());

    CHECK(verify_receipt(r));
}

// -----------------------------------------------------------------------------
// 2. Matched controls: quality vs bytes vs compute
// -----------------------------------------------------------------------------

void test_matched_controls() {
    std::printf("[2] matched single-hop/no-compression/static controls\n");
    const RunnerRequest req = base_request();
    const Comparison c = run_matched_controls(req);

    CHECK(c.full.status == Status::Ok);
    CHECK(c.full_quality > 0.999);
    CHECK(c.single_hop_quality < c.full_quality);
    CHECK(c.single_hop_quality > 0.0);
    CHECK(c.no_compression_quality > 0.999);
    CHECK(c.static_halt_quality > 0.999);

    CHECK(c.full_bytes < c.no_compression_bytes);
    CHECK(c.byte_savings);
    CHECK(c.byte_savings_ratio > 0.25);
    CHECK(c.quality_retained);
    CHECK(c.compute_bounded);
    CHECK(c.full_compute <= c.no_compression_compute);
    CHECK(c.single_hop_compute < c.full_compute);
    CHECK(c.deterministic_controls);
    CHECK(c.digest.size() == 64);

    CHECK(c.full.hops_executed == 3);
    CHECK(c.single_hop.hops_executed == 1);
    CHECK(c.no_compression.hops_executed == 3);
}

// -----------------------------------------------------------------------------
// 3. Missing / unhealthy components: typed fail-closed
// -----------------------------------------------------------------------------

void test_missing_components() {
    std::printf("[3] missing components fail closed\n");

    struct Case {
        Component component;
        bool enable_wm;
        const char * token;
    };
    const Case cases[] = {
        {Component::HopCompiler, false, "missing-component:hop-compiler"},
        {Component::MultiHop, false, "missing-component:multi-hop"},
        {Component::KvCodec, false, "missing-component:kv-codec"},
        {Component::KnowledgeAdapter, false, "missing-component:knowledge-adapter"},
        {Component::AdaptiveHalt, false, "missing-component:adaptive-halt"},
        {Component::WorkingMemory, true, "missing-component:working-memory"},
    };
    for (const Case & c : cases) {
        RunnerRequest req = base_request();
        if (c.enable_wm) {
            req.working_memory.enabled = true;
        }
        req.disabled_components.push_back(c.component);
        const RunnerReceipt r = run_compressed_multihop(req);
        CHECK(r.status == Status::MissingComponent);
        CHECK_MSG(starts_with(r.reason, "NODATA:"), r.reason);
        CHECK_MSG(contains_str(r.reason, c.token), r.reason);
        CHECK(r.answer_text.empty());
        CHECK(!r.grounded);
        CHECK(verify_receipt(r));
    }
}

void test_unhealthy_component() {
    std::printf("[4] unhealthy component fails closed\n");
    RunnerRequest req = base_request();
    req.unhealthy_components.push_back(Component::KnowledgeAdapter);
    const RunnerReceipt r = run_compressed_multihop(req);
    CHECK(r.status == Status::UnhealthyComponent);
    CHECK(starts_with(r.reason, "RED:"));
    CHECK(contains_str(r.reason, "unhealthy-component:knowledge-adapter"));
    CHECK(r.answer_text.empty());
    CHECK(verify_receipt(r));
}

// -----------------------------------------------------------------------------
// 4. Tampered evidence and KV fail-closed policy
// -----------------------------------------------------------------------------

void test_tampered_evidence() {
    std::printf("[5] tampered evidence is rejected, no fabricated citation\n");
    RunnerRequest req = base_request();
    req.tamper_evidence = true;
    const RunnerReceipt r = run_compressed_multihop(req);

    CHECK(r.status == Status::EvidenceRejected);
    CHECK(starts_with(r.reason, "NODATA:"));
    CHECK(!r.grounded);
    CHECK(r.answer_text.empty());
    bool saw_tamper = false;
    for (const std::string & n : r.nodata) {
        if (contains_str(n, "tampered:syn-fact-2")) {
            saw_tamper = true;
        }
    }
    CHECK(saw_tamper);
    for (const std::string & c : r.citations) {
        CHECK(!contains_str(c, "syn-fact-2"));
    }
    CHECK(r.quality_score < 1.0);
}

void test_kv_fail_closed() {
    std::printf("[6] KV ratio/budget/error-floor fail closed\n");

    {
        RunnerRequest req = base_request();
        req.kv.byte_budget = 50;
        const RunnerReceipt r = run_compressed_multihop(req);
        CHECK(r.status == Status::KvBudgetExceeded);
        CHECK(starts_with(r.reason, "RED:kv-budget-exceeded"));
    }
    {
        RunnerRequest req = base_request();
        req.kv.max_ratio = 1.5; // above the hard 1.25 ceiling
        const RunnerReceipt r = run_compressed_multihop(req);
        CHECK(r.status == Status::KvPolicyRejected);
        CHECK(starts_with(r.reason, "RED:kv-policy-invalid"));
    }
    {
        RunnerRequest req = base_request();
        req.kv.bits = 1; // below the codec ladder
        const RunnerReceipt r = run_compressed_multihop(req);
        CHECK(r.status == Status::KvPolicyRejected);
    }
    {
        RunnerRequest req = base_request();
        req.kv.bits = 2;
        req.kv.auto_fallback = false;
        req.kv.max_relative_error = 0.5;
        const RunnerReceipt r = run_compressed_multihop(req);
        CHECK(r.status == Status::KvErrorFloor);
        CHECK(starts_with(r.reason, "RED:kv-error-floor"));
    }
    {
        RunnerRequest req = base_request();
        req.working_memory.enabled = true;
        req.working_memory.config.max_bytes = 4096;
        req.working_memory.config.max_slots = 8;
        req.kv.max_ratio = 1.0; // working-memory carry pushes effective/raw > 1
        const RunnerReceipt r = run_compressed_multihop(req);
        CHECK(r.status == Status::KvBudgetExceeded);
        CHECK(starts_with(r.reason, "RED:kv-budget-exceeded"));
    }
    {
        RunnerRequest req = base_request();
        req.kv_budget.base_kv_bytes = 100;
        req.kv_budget.gated_kv_bytes = 100; // ratio 2.0 > 1.25
        const RunnerReceipt r = run_compressed_multihop(req);
        CHECK(r.status == Status::KvBudgetExceeded);
        CHECK(starts_with(r.reason, "RED:multi-hop"));
    }
}

// -----------------------------------------------------------------------------
// 5. Working-memory path (bounded, ratio honoured)
// -----------------------------------------------------------------------------

void test_working_memory_path() {
    std::printf("[7] working-memory carry path\n");
    RunnerRequest req = base_request();
    req.working_memory.enabled = true;
    req.working_memory.config.max_bytes = 4096;
    req.working_memory.config.max_slots = 8;
    const RunnerReceipt r = run_compressed_multihop(req);

    CHECK(r.status == Status::Ok);
    CHECK(r.working_memory_used);
    CHECK(r.working_memory_bytes > 0);
    CHECK(r.compression.wm_bytes > 0);
    CHECK(r.compression.ratio <= kHardMaxKvRatio);
    CHECK(r.compression.within_ratio);
    CHECK(r.grounded);
    CHECK(verify_receipt(r));
}

// -----------------------------------------------------------------------------
// 6. Determinism and receipt tamper detection
// -----------------------------------------------------------------------------

void test_determinism_and_tamper() {
    std::printf("[8] determinism and receipt tamper detection\n");
    const RunnerRequest req = base_request();
    const RunnerReceipt a = run_compressed_multihop(req);
    const RunnerReceipt b = run_compressed_multihop(req);

    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.canonical_json == b.canonical_json);
    CHECK(verify_receipt(a));

    {
        RunnerReceipt t = a;
        t.quality_score += 1.0;
        CHECK(!verify_receipt(t));
    }
    {
        RunnerReceipt t = a;
        t.citations.push_back("fabricated-citation");
        CHECK(!verify_receipt(t));
    }
    {
        RunnerReceipt t = a;
        t.answer_text += " (tampered)";
        CHECK(!verify_receipt(t));
    }
    {
        RunnerReceipt t = a;
        t.receipt_sha256[0] = t.receipt_sha256[0] == 'a' ? 'b' : 'a';
        CHECK(!verify_receipt(t));
    }
}

// -----------------------------------------------------------------------------
// 7. No fabricated evidence / citations are content-bound
// -----------------------------------------------------------------------------

void test_no_fabricated_evidence() {
    std::printf("[9] citations are content-bound, no fabricated evidence\n");
    const RunnerRequest req = base_request();
    const RunnerReceipt r = run_compressed_multihop(req);
    CHECK(r.status == Status::Ok);
    const SyntheticTask task = make_default_synthetic_task();

    CHECK(r.citations.size() == task.facts.size());
    for (const std::string & citation : r.citations) {
        // Format: [id | uri | sha256:hash]
        CHECK(!citation.empty());
        CHECK(citation.front() == '[');
        CHECK(citation.back() == ']');
        const std::string id_prefix = "syn-fact-";
        CHECK(contains_str(citation, id_prefix));
        bool matched = false;
        for (size_t i = 0; i < task.facts.size(); ++i) {
            const std::string id = "syn-fact-" + std::to_string(i);
            if (!contains_str(citation, id + " | ")) {
                continue;
            }
            matched = true;
            const std::string text = task.facts[i].subject + " " +
                                     task.facts[i].relation + " " + task.facts[i].object;
            CHECK(contains_str(citation, knowledge::sha256_hex(text)));
            CHECK(contains_str(citation,
                               "kg://synthetic/chain/hop" + std::to_string(i)));
        }
        CHECK(matched);
    }
}

} // namespace

int main() {
    std::printf("R259 compressed multi-hop runner tests (SYNTHETIC fixtures only)\n");
    test_happy_path();
    test_matched_controls();
    test_missing_components();
    test_unhealthy_component();
    test_tampered_evidence();
    test_kv_fail_closed();
    test_working_memory_path();
    test_determinism_and_tamper();
    test_no_fabricated_evidence();
    std::printf("\n%d checks passed, %d failed\n", g_tr.passed, g_tr.failed);
    if (g_tr.failed != 0) {
        std::printf("RESULT: FAIL\n");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
