// Standalone C++17 synthetic tests for cyber_llama::nextgen orchestrator.
// SYNTHETIC / TOY FIXTURES ONLY: no real weights, no live model evaluation,
// no network/GPU/filesystem access and no quantum/plasma/physical claims.
// Zero external test framework dependencies.

#include "cyber_llama/nextgen_orchestrator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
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
using namespace cyber_llama::nextgen;

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kNow = 1000000ULL;

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.compare(0, prefix.size(), prefix) == 0;
}

bool contains_str(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

bool is_sha256_hex(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool same_doubles(const std::vector<double> & a, const std::vector<double> & b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(),
                                     a.size() * sizeof(double)) == 0);
}

// -----------------------------------------------------------------------------
// Synthetic calibration fixture (deterministic LCG; no wall clock/randomness)
// -----------------------------------------------------------------------------

struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed)
        : state(seed != 0u ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state;
    }
    double next_u01() {
        next();
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
};

double clamp01_t(double v) {
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

std::vector<CalibrationObservation> make_calibration_samples() {
    Lcg rng(0x1234ULL);
    std::vector<CalibrationObservation> out;
    out.reserve(1200u);
    for (int i = 0; i < 1200; ++i) {
        const double mix = rng.next_u01();
        double q = 0.0;
        if (mix < 0.70) {
            q = 0.90 + 0.10 * rng.next_u01();
        } else if (mix < 0.90) {
            q = 0.55 + 0.30 * rng.next_u01();
        } else {
            q = 0.10 + 0.30 * rng.next_u01();
        }
        const double good = clamp01_t(q);
        adaptive_halt::Signals s;
        s.entropy = clamp01_t(1.0 - good + (rng.next_u01() - 0.5) * 0.05);
        s.margin = clamp01_t(good + (rng.next_u01() - 0.5) * 0.05);
        s.flatness = clamp01_t((1.0 - good) * 0.8 + (rng.next_u01() - 0.5) * 0.05);
        s.residual = std::max(0.0, (1.0 - good) * 0.04 +
                                       (rng.next_u01() - 0.5) * 0.0001);
        s.verifier = clamp01_t(good + (rng.next_u01() - 0.5) * 0.05);
        s.verifier_present = true;
        CalibrationObservation obs;
        obs.signals = s;
        obs.correct = rng.next_u01() < q;
        out.push_back(obs);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Knowledge router fixtures
// -----------------------------------------------------------------------------

knowledge::EvidenceCandidate make_candidate(
    const std::string & id, const std::string & claim_key,
    const std::string & claim_value,
    const std::string & text = "synthetic evidence text for aurora port 8443",
    const std::string & uri = "kg://synthetic/fixture") {
    knowledge::EvidenceCandidate c;
    c.id = id;
    c.claim_key = claim_key;
    c.claim_value = claim_value;
    c.text = text;
    c.title = "synthetic " + claim_key;
    c.source = knowledge::SourceKind::WorkspaceKG;
    c.source_uri = uri;
    c.rights = knowledge::Rights::Permissive;
    c.confidence = 0.9;
    c.score_hint = 1;
    c.content_sha256 = knowledge::sha256_hex(c.text);
    return c;
}

knowledge::AdapterSpec make_adapter(
    const std::string & name,
    std::vector<knowledge::EvidenceCandidate> candidates) {
    knowledge::AdapterSpec spec;
    spec.name = name;
    spec.kind = knowledge::AdapterKind::Local;
    spec.fn = [candidates](const knowledge::AdapterRequest &) {
        knowledge::AdapterResult res;
        res.candidates = candidates;
        return res;
    };
    return spec;
}

knowledge::RouteRequest make_route_request(
    const std::vector<knowledge::EvidenceCandidate> & candidates) {
    knowledge::RouteRequest req;
    req.query_text = "What port does the synthetic Aurora Protocol use?";
    req.adapters.push_back(make_adapter("local-fixture", candidates));
    req.config.now_ns = kNow;
    return req;
}

// -----------------------------------------------------------------------------
// Base request / telemetry / physics fixture
// -----------------------------------------------------------------------------

autotune::Telemetry base_telemetry() {
    autotune::Telemetry t;
    t.present = true;
    t.sample_count = 8;
    t.latency_p50_ms = 60.0;
    t.latency_p95_ms = 100.0;
    t.tokens_per_sec = 120.0;
    t.vram_headroom_bytes = 2ULL * kGiB;
    t.ram_headroom_bytes = 2ULL * kGiB;
    t.kv_ratio = 0.35;
    t.loop_depth = 2;
    t.hop_depth = 2;
    t.queue_depth = 2;
    t.error_count = 0;
    t.nodata_count = 0;
    t.safety_violations = 0;
    return t;
}

OrchestratorRequest base_request() {
    OrchestratorRequest req;

    hop_compiler::ModelDescriptor & d = req.descriptor;
    d.name = "synthetic-llama-16";
    d.family = hop_compiler::ArchFamily::Llama;
    d.family_tag = "llama";
    d.n_layer = 16u;
    d.n_embd = 512u;
    d.context_budget = 2048u;
    d.shared_kv_capable = true;
    d.gated_kv_capable = true;

    hop_compiler::CompileRequest & cr = req.compile_request;
    cr.target_hops = 4u;
    cr.min_hops = 1u;
    cr.max_hops = 4u;
    cr.kv_mode = hop_compiler::KvPolicyMode::PreferShared;
    cr.kv_max_ratio = hop_compiler::kMaxKvRatio;
    cr.base_kv_bytes = 1000u;
    cr.gated_kv_bytes_per_hop = 50u;
    cr.shared_kv_bytes = 0u;
    cr.fallback_to_single_hop = false;
    cr.halt.allow_early_halt = false;
    cr.halt.require_external_verifier = true;

    req.initial_latent = {0.4, -0.7, 0.2, 0.9};
    req.target_latent = synthetic_latent_target(req.initial_latent, 4u);
    req.reported_contraction = 0.9;

    req.halt_config = adaptive_halt::ControllerConfig{};
    req.calibration_samples = make_calibration_samples();
    req.verifier_present = true;
    req.verifier_score = 0.99;
    // Synthetic high-confidence verifier-backed halt signals (producer is a
    // fixture, not a live model; the adaptive_halt module remains the judge).
    req.use_halt_signals_override = true;
    req.halt_signals_override.entropy = 0.05;
    req.halt_signals_override.margin = 0.95;
    req.halt_signals_override.flatness = 0.05;
    req.halt_signals_override.residual = 0.0001;
    req.halt_signals_override.verifier = 0.99;
    req.halt_signals_override.verifier_present = true;

    const knowledge::EvidenceCandidate c =
        make_candidate("ev-1", "aurora_port", "8443");
    req.route_request = make_route_request({c});
    req.answer_request.question = req.route_request.query_text;
    req.answer_request.claims.push_back(
        {"aurora_port", "synthetic Aurora port", "8443"});

    req.enable_reasoner = false;
    req.telemetry = base_telemetry();
    return req;
}

// Valid physics steering plan (synthetic, deterministic).
std::vector<float> make_tone(size_t n, double cycles) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(
            std::sin(2.0 * 3.14159265358979323846 * cycles *
                     static_cast<double>(i) / static_cast<double>(n)));
    }
    return v;
}

steer::SteeringPlan make_valid_steering_plan() {
    steer::SteeringPlan plan;
    plan.relax.rows = 4;
    plan.relax.cols = 4;
    plan.relax.coupling = 0.3f;
    plan.relax.step = 0.2f;
    plan.relax.max_iters = 64;

    plan.steering.resize(16);
    plan.evidence.resize(16);
    for (size_t i = 0; i < 16; ++i) {
        plan.steering[i] = static_cast<float>(std::sin(0.7 * static_cast<double>(i)));
        plan.evidence[i] = static_cast<float>(std::sin(0.3 * static_cast<double>(i)));
    }
    plan.spectral.resize(64);
    uint64_t state = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < plan.spectral.size(); ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(state >> 11) *
                         (1.0 / 9007199254740992.0);
        plan.spectral[i] = static_cast<float>(2.0 * u - 1.0);
    }

    const float aa[4] = {0.2f, 0.7f, 1.3f, -0.4f};
    const float ab[4] = {1.1f, -0.6f, 0.3f, 0.9f};
    const float ac[4] = {-0.5f, 0.4f, 2.0f, 0.1f};
    const auto A = physics::ghrr_from_angles(aa, 0.85f);
    const auto B = physics::ghrr_from_angles(ab, 0.75f);
    const auto C = physics::ghrr_from_angles(ac, 0.65f);
    plan.claim_ab = A;
    plan.evidence_bc = B;
    plan.claim_cd = C;
    plan.evidence_da =
        physics::ghrr_bind(physics::ghrr_bind(A, B), physics::ghrr_dagger(C));

    const auto value = physics::ghrr_from_angles(ac, 0.5f);
    if (steer::bind_evidence(0xCAFEBABEULL, value, &plan.record) ==
        steer::Status::Ok) {
        plan.expected = value;
        plan.check_record = true;
    }
    return plan;
}

// -----------------------------------------------------------------------------
// Reasoner callback fixtures (synthetic, plain C function pointers)
// -----------------------------------------------------------------------------

reasoner::EvidenceSpan make_span(const std::string & text,
                                 const std::string & source,
                                 const std::string & anchor) {
    reasoner::EvidenceSpan s;
    s.text = text;
    s.source = source;
    s.anchor = anchor;
    return s;
}

reasoner::ReasonGraph sealed_graph() {
    reasoner::ReasonGraph g;
    std::string why;
    (void)g.seal(&why);
    return g;
}

struct EvidenceCtx {
    std::vector<std::pair<std::string, reasoner::EvidenceSpan>> entries;
    int calls = 0;
};

reasoner::EvidenceResult evidence_cb(void * raw,
                                     const reasoner::EvidenceRequest & req) {
    EvidenceCtx * ctx = static_cast<EvidenceCtx *>(raw);
    ctx->calls++;
    reasoner::EvidenceResult out;
    out.ok = false;
    out.reason = "NODATA:not-found";
    for (const auto & entry : ctx->entries) {
        if (entry.first == req.claim) {
            out.spans.push_back(entry.second);
            out.ok = true;
            out.reason.clear();
        }
    }
    return out;
}

struct VerifyCtx {
    std::vector<std::pair<std::string, std::string>> supported;
    std::vector<std::pair<std::string, std::string>> contradicted;
    std::string verifier_id = "verifier-1";
    int calls = 0;
};

reasoner::VerifyResponse verify_cb(void * raw,
                                   const reasoner::VerifyRequest & req) {
    VerifyCtx * ctx = static_cast<VerifyCtx *>(raw);
    ctx->calls++;
    reasoner::VerifyResponse out;
    out.verifier_id = ctx->verifier_id;
    for (const auto & p : ctx->supported) {
        if (p.first == req.claim && p.second == req.evidence.anchor) {
            out.verdict = reasoner::TruthVerdict::Supported;
            out.cited_anchor = req.evidence.anchor;
            return out;
        }
    }
    for (const auto & p : ctx->contradicted) {
        if (p.first == req.claim && p.second == req.evidence.anchor) {
            out.verdict = reasoner::TruthVerdict::Contradicted;
            out.cited_anchor = req.evidence.anchor;
            return out;
        }
    }
    out.verdict = reasoner::TruthVerdict::Unknown;
    return out;
}

struct JudgeCtx {
    std::string judge_id = "judge-1";
    reasoner::JudgeVerdict verdict = reasoner::JudgeVerdict::Approved;
    int calls = 0;
};

reasoner::JudgeResponse judge_cb(void * raw,
                                 const reasoner::JudgeRequest & /*req*/) {
    JudgeCtx * ctx = static_cast<JudgeCtx *>(raw);
    ctx->calls++;
    reasoner::JudgeResponse out;
    out.judge_id = ctx->judge_id;
    out.verdict = ctx->verdict;
    out.reason = "synthetic-judge";
    return out;
}

struct HypCtx {
    std::vector<reasoner::HypothesisProposal> proposals;
    int calls = 0;
};

reasoner::HypothesisResult hyp_cb(void * raw,
                                  const reasoner::HypothesisRequest & /*req*/) {
    HypCtx * ctx = static_cast<HypCtx *>(raw);
    ctx->calls++;
    reasoner::HypothesisResult out;
    out.ok = true;
    out.proposals = ctx->proposals;
    return out;
}

// -----------------------------------------------------------------------------
// 1. Happy path: synthetic multi-hop grounded answer
// -----------------------------------------------------------------------------
void test_happy_path() {
    std::printf("[SECTION] happy_path_synthetic_multihop_grounded\n");
    const OrchestratorRequest req = base_request();
    const OrchestratorReceipt r = run_orchestrator(req);

    CHECK(r.synthetic);
    CHECK(r.status == Status::Ok);
    CHECK(r.reason == "OK");
    CHECK(r.failed_stage == PipelineStage::None);
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(execution_class()).find("quantum") == std::string::npos);
    CHECK(contains_str(scope_note(), "synthetic"));
    CHECK(contains_str(scope_note(), "no-physical-claims"));
    CHECK(r.control_mode == "none");

    CHECK(r.plan_status == hop_compiler::Status::Ok);
    CHECK(r.plan_reason == "OK");
    CHECK(is_sha256_hex(r.plan_digest));
    CHECK(r.planned_hops == 4u);

    CHECK(r.multi_hop_status == multi_hop::Status::Ok);
    CHECK(r.hops_executed == 4u);
    CHECK(!r.halted_early);
    CHECK(is_sha256_hex(r.multi_hop_receipt_sha256));
    CHECK(is_sha256_hex(r.multi_hop_telemetry_sha256));
    CHECK(r.has_target_latent);
    CHECK(r.target_latent_l2_error <= 1.0e-12);
    CHECK(same_doubles(r.final_latent, req.target_latent));

    CHECK(r.halt_status == adaptive_halt::Status::Ok);
    CHECK(r.halt_kind == adaptive_halt::DecisionKind::Halt);
    CHECK(starts_with(r.halt_reason, "OK:halt"));
    CHECK(is_sha256_hex(r.halt_decision_sha256));
    CHECK(r.halt_has_confidence);
    CHECK(r.halt_confidence > 0.5);

    CHECK(r.grounded);
    CHECK(r.answer_overall == "FACT");
    CHECK(is_sha256_hex(r.routing_digest));
    CHECK(is_sha256_hex(r.answer_digest));
    CHECK(contains_str(r.final_answer, "FACT [aurora_port] 8443"));
    CHECK(contains_str(r.final_answer, "kg://synthetic/fixture"));
    CHECK(r.final_answer == r.grounded_answer_text);
    CHECK(!r.citations.empty());
    CHECK(r.nodata.empty());

    CHECK(!r.reasoner_enabled);
    CHECK(r.physics_status == static_cast<int32_t>(steer::Status::Ok));
    CHECK(r.physics_tag == "OK");
    CHECK(r.physics_consistent);
    CHECK(r.physics_relaxed);
    CHECK(r.physics_plaquette_defect < 0.05);
    CHECK(r.physics_spectral_flatness >= 0.08);
    CHECK(r.physics_spectral_flatness <= 0.98);

    CHECK(r.autotune_allowed);
    CHECK(r.autotune_status == static_cast<int32_t>(autotune::AutotuneStatus::Ok));
    CHECK(!r.autotune_static_control);
    CHECK(!r.autotune_params_digest.empty());
    CHECK(r.autotune_execution_class == "classical-cpu-deterministic");
    CHECK(contains_str(r.autotune_execution_class, "classical"));
    CHECK(contains_str(r.autotune_execution_class, "quantum") == false);

    CHECK(is_sha256_hex(r.receipt_sha256));
    CHECK(!r.canonical_json.empty());
    CHECK(verify_receipt(r));
}

// -----------------------------------------------------------------------------
// 2. Invalid/missing components typed failures
// -----------------------------------------------------------------------------
void test_typed_failures() {
    std::printf("[SECTION] invalid_and_missing_components\n");
    {
        OrchestratorRequest req = base_request();
        req.descriptor.n_layer = 0u;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::PlanRejected);
        CHECK(r.failed_stage == PipelineStage::HopPlan);
        CHECK(r.plan_status == hop_compiler::Status::InvalidDescriptor);
        CHECK(r.reason == "RED:invalid-descriptor");
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        OrchestratorRequest req = base_request();
        req.compile_request.kv_mode = hop_compiler::KvPolicyMode::RequireGated;
        req.compile_request.base_kv_bytes = 1000u;
        req.compile_request.gated_kv_bytes_per_hop = 500u;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::PlanRejected);
        CHECK(r.plan_status == hop_compiler::Status::KvBudgetExceeded);
        CHECK(r.reason == "RED:kv-budget-exceeded");
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        OrchestratorRequest req = base_request();
        req.initial_latent.clear();
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::InvalidRequest);
        CHECK(r.failed_stage == PipelineStage::MultiHop);
        CHECK(r.reason == "NODATA:missing-latent");
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        OrchestratorRequest req = base_request();
        req.target_latent.push_back(1.0);
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::InvalidRequest);
        CHECK(r.reason == "NODATA:target-dim-mismatch");
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        OrchestratorRequest req = base_request();
        req.verifier_present = false;
        req.halt_signals_override.verifier_present = false;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::HaltRejected);
        CHECK(r.failed_stage == PipelineStage::AdaptiveHalt);
        CHECK(r.reason == "NODATA:verifier-absent");
        CHECK(r.final_answer.empty());
        CHECK(!contains_str(r.grounded_answer_text, "FACT"));
        CHECK(verify_receipt(r));
    }
    {
        OrchestratorRequest req = base_request();
        req.halt_config.target_risk = 0.0;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::HaltRejected);
        CHECK(starts_with(r.reason, "NODATA:invalid-target-risk"));
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        OrchestratorRequest req = base_request();
        req.route_request.adapters.clear();
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::EvidenceRejected);
        CHECK(r.failed_stage == PipelineStage::Knowledge);
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(r.final_answer.empty());
        CHECK(!r.grounded);
        CHECK(verify_receipt(r));
    }
    {
        // Optional reasoner enabled without a verifier callback.
        OrchestratorRequest req = base_request();
        req.enable_reasoner = true;
        req.reasoner_request.question = "synthetic missing verifier";
        req.reasoner_request.goal_claim = "P";
        req.reasoner_request.graph = sealed_graph();
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.reasoner_enabled);
        CHECK(r.status == Status::ReasonerRejected);
        CHECK(r.failed_stage == PipelineStage::Reasoner);
        CHECK(contains_str(r.reason, "verifier-missing"));
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        // Unsafe resource telemetry.
        OrchestratorRequest req = base_request();
        req.telemetry.kv_ratio = -0.1;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::ResourceRejected);
        CHECK(r.failed_stage == PipelineStage::Resource);
        CHECK(r.reason == "NODATA:unsafe-telemetry");
        CHECK(!r.autotune_allowed);
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        // No safe candidate under tiny headroom.
        OrchestratorRequest req = base_request();
        req.telemetry.vram_headroom_bytes = 1024ULL;
        req.telemetry.ram_headroom_bytes = 1024ULL;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::ResourceRejected);
        CHECK(r.reason == "NODATA:no-safe-candidate");
        CHECK(!r.autotune_allowed);
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        // Quiet hours fail closed.
        OrchestratorRequest req = base_request();
        req.quiet_hours_active = true;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::QuietHoursRefused);
        CHECK(r.failed_stage == PipelineStage::Resource);
        CHECK(r.reason == "NODATA:quiet-hours-active");
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        // Uncertainty: low-confidence halt signals must abstain, not answer.
        OrchestratorRequest req = base_request();
        req.use_halt_signals_override = true;
        req.halt_signals_override.entropy = 0.90;
        req.halt_signals_override.margin = 0.10;
        req.halt_signals_override.flatness = 0.90;
        req.halt_signals_override.residual = 1.0;
        req.halt_signals_override.verifier = 0.05;
        req.halt_signals_override.verifier_present = true;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::HaltRejected);
        CHECK(r.failed_stage == PipelineStage::AdaptiveHalt);
        CHECK(starts_with(r.reason, "ABSTAIN:") || starts_with(r.reason, "NODATA:"));
        CHECK(r.final_answer.empty());
        CHECK(!contains_str(r.grounded_answer_text, "FACT"));
        CHECK(verify_receipt(r));
    }
    {
        // Uncertainty: collapsed spectral probe rejected by physics gate.
        OrchestratorRequest req = base_request();
        req.override_steering_plan = true;
        req.steering_plan = make_valid_steering_plan();
        req.steering_plan.spectral = make_tone(64, 8.0);
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::PhysicsRejected);
        CHECK(r.failed_stage == PipelineStage::Physics);
        CHECK(r.reason == "NODATA:uncertain");
        CHECK(r.physics_status ==
              static_cast<int32_t>(steer::Status::NoDataUncertain));
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
}

// -----------------------------------------------------------------------------
// 3. Poison / contradiction rejection
// -----------------------------------------------------------------------------
void test_poison_and_contradiction() {
    std::printf("[SECTION] poison_and_contradiction_rejected\n");
    {
        knowledge::EvidenceCandidate q =
            make_candidate("ev-q", "aurora_port", "8443");
        q.quarantined = true;
        q.quarantine_reason = "unknown-origin";
        OrchestratorRequest req = base_request();
        req.route_request = make_route_request({q});
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::EvidenceRejected);
        CHECK(contains_str(r.reason, "quarantined"));
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(r.final_answer.empty());
        CHECK(!r.grounded);
        CHECK(verify_receipt(r));
    }
    {
        knowledge::EvidenceCandidate t =
            make_candidate("ev-tamper", "aurora_port", "9999");
        t.content_sha256 = knowledge::sha256_hex(t.text + " tamper");
        OrchestratorRequest req = base_request();
        req.route_request = make_route_request({t});
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::EvidenceRejected);
        CHECK(contains_str(r.reason, "tampered"));
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(r.final_answer.empty());
        CHECK(!contains_str(r.final_answer, "FACT"));
        CHECK(verify_receipt(r));
    }
    {
        knowledge::EvidenceCandidate a =
            make_candidate("ev-a", "aurora_port", "8443");
        knowledge::EvidenceCandidate b =
            make_candidate("ev-b", "aurora_port", "9000");
        b.score_hint = 10;
        OrchestratorRequest req = base_request();
        req.route_request = make_route_request({a, b});
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::EvidenceRejected);
        CHECK(r.failed_stage == PipelineStage::Knowledge);
        CHECK(r.reason == "RED:evidence-conflict:aurora_port");
        CHECK(r.conflicts.size() == 1u);
        CHECK(r.conflicts[0] == "aurora_port");
        CHECK(r.final_answer.empty());
        CHECK(!r.grounded);
        CHECK(verify_receipt(r));
    }
    {
        // Explicit claim value mismatch against accepted evidence.
        OrchestratorRequest req = base_request();
        req.answer_request.claims.clear();
        req.answer_request.claims.push_back(
            {"aurora_port", "wrong value", "9999"});
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::EvidenceRejected);
        CHECK(contains_str(r.reason, "evidence-mismatch"));
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        // Unanchored claim not present in accepted evidence.
        OrchestratorRequest req = base_request();
        req.answer_request.claims.clear();
        req.answer_request.claims.push_back({"invented_claim", "x", "42"});
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::EvidenceRejected);
        CHECK(contains_str(r.reason, "unanchored-claim"));
        CHECK(r.final_answer.empty());
        CHECK(!contains_str(r.final_answer, "FACT"));
        CHECK(verify_receipt(r));
    }
    {
        // Physics plaquette contradiction -> RED:inconsistent.
        OrchestratorRequest req = base_request();
        req.override_steering_plan = true;
        req.steering_plan = make_valid_steering_plan();
        req.steering_plan.evidence_da = physics::ghrr_identity();
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::PhysicsRejected);
        CHECK(r.reason == "RED:inconsistent");
        CHECK(r.physics_tag == "RED:inconsistent");
        CHECK(!r.physics_consistent);
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        // Tampered evidence record -> RED:tampered.
        OrchestratorRequest req = base_request();
        req.override_steering_plan = true;
        req.steering_plan = make_valid_steering_plan();
        req.steering_plan.record.bound.im[1] += 0.25f;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::PhysicsRejected);
        CHECK(r.reason == "RED:tampered");
        CHECK(r.physics_tag == "RED:tampered");
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
    {
        // Optional reasoner contradiction veto.
        OrchestratorRequest req = base_request();
        req.enable_reasoner = true;
        reasoner::ReasonerRequest & rreq = req.reasoner_request;
        rreq.question = "synthetic reasoner contradiction";
        rreq.goal_claim = "X";
        rreq.graph = sealed_graph();

        EvidenceCtx ev;
        ev.entries.push_back(
            {"X", make_span("synthetic support for X", "kb", "kb#s1")});
        ev.entries.push_back(
            {"X", make_span("synthetic contradiction of X", "kb", "kb#s2")});
        VerifyCtx vc;
        vc.verifier_id = "verifier-check";
        vc.supported.push_back({"X", "kb#s1"});
        vc.contradicted.push_back({"X", "kb#s2"});
        JudgeCtx jc;
        rreq.callbacks.fetch_evidence = &evidence_cb;
        rreq.callbacks.fetch_ctx = &ev;
        rreq.callbacks.verify = &verify_cb;
        rreq.callbacks.verify_ctx = &vc;
        rreq.callbacks.judge = &judge_cb;
        rreq.callbacks.judge_ctx = &jc;

        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.reasoner_enabled);
        CHECK(r.status == Status::ReasonerRejected);
        CHECK(r.reasoner_status ==
              static_cast<int32_t>(reasoner::RunStatus::Contradiction));
        CHECK(contains_str(r.reason, "contradiction"));
        CHECK(!r.reasoner_verified);
        CHECK(r.final_answer.empty());
        CHECK(verify_receipt(r));
    }
}

// -----------------------------------------------------------------------------
// 4. Optional reasoner + hypothesis verification
// -----------------------------------------------------------------------------
void test_optional_reasoner_hypothesis() {
    std::printf("[SECTION] optional_reasoner_hypothesis_verification\n");
    OrchestratorRequest req = base_request();
    req.enable_reasoner = true;
    reasoner::ReasonerRequest & rreq = req.reasoner_request;
    rreq.question = "synthetic which candidate";
    rreq.goal_claim = "Q?";
    rreq.graph = sealed_graph();
    rreq.allow_hypotheses = true;

    EvidenceCtx ev;
    ev.entries.push_back({"H2", make_span("evidence for H2", "kb", "kb#h2")});
    VerifyCtx vc;
    vc.verifier_id = "verifier-hyp";
    vc.supported.push_back({"H2", "kb#h2"});
    JudgeCtx jc;
    jc.judge_id = "judge-hyp";
    HypCtx hc;
    reasoner::HypothesisProposal p1;
    p1.text = "H1";
    p1.source = "hypothesis-generator";
    p1.anchor = "hyp#1";
    reasoner::HypothesisProposal p2;
    p2.text = "H2";
    p2.source = "hypothesis-generator";
    p2.anchor = "hyp#2";
    hc.proposals.push_back(p1);
    hc.proposals.push_back(p2);

    rreq.callbacks.fetch_evidence = &evidence_cb;
    rreq.callbacks.fetch_ctx = &ev;
    rreq.callbacks.verify = &verify_cb;
    rreq.callbacks.verify_ctx = &vc;
    rreq.callbacks.judge = &judge_cb;
    rreq.callbacks.judge_ctx = &jc;
    rreq.callbacks.hypothesize = &hyp_cb;
    rreq.callbacks.hypothesis_ctx = &hc;

    const OrchestratorReceipt r = run_orchestrator(req);
    CHECK(r.status == Status::Ok);
    CHECK(r.reasoner_enabled);
    CHECK(r.reasoner_verified);
    CHECK(r.reasoner_status == static_cast<int32_t>(reasoner::RunStatus::Ok));
    CHECK(r.reasoner_reason == "OK:hypothesis-verified");
    CHECK(r.reasoner_epistemic == "hypothesis-verified");
    CHECK(contains_str(r.reasoner_answer_text, "H2"));
    CHECK(r.reasoner_trace_digest.size() == 16u);
    CHECK(r.final_answer == r.grounded_answer_text);
    CHECK(contains_str(r.final_answer, "FACT [aurora_port] 8443"));
    CHECK(verify_receipt(r));

    // Unverified hypothesis (no evidence) fails closed.
    OrchestratorRequest bad = req;
    EvidenceCtx empty_ev;
    VerifyCtx empty_vc;
    JudgeCtx empty_jc;
    bad.reasoner_request.callbacks.fetch_ctx = &empty_ev;
    bad.reasoner_request.callbacks.verify_ctx = &empty_vc;
    bad.reasoner_request.callbacks.judge_ctx = &empty_jc;
    const OrchestratorReceipt rb = run_orchestrator(bad);
    CHECK(rb.status == Status::ReasonerRejected);
    CHECK(starts_with(rb.reason, "NODATA:"));
    CHECK(rb.final_answer.empty());
    CHECK(verify_receipt(rb));
}

// -----------------------------------------------------------------------------
// 5. Determinism + receipt tamper detection
// -----------------------------------------------------------------------------
void test_determinism_and_tamper() {
    std::printf("[SECTION] determinism_and_tamper\n");
    const OrchestratorRequest req = base_request();
    const OrchestratorReceipt a = run_orchestrator(req);
    const OrchestratorReceipt b = run_orchestrator(req);
    CHECK(a.status == Status::Ok);
    CHECK(b.status == Status::Ok);
    CHECK(a.canonical_json == b.canonical_json);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.receipt_sha256 == sha256_hex(a.canonical_json));
    CHECK(is_sha256_hex(a.receipt_sha256));
    CHECK(same_doubles(a.final_latent, b.final_latent));
    CHECK(a.plan_digest == b.plan_digest);
    CHECK(a.multi_hop_receipt_sha256 == b.multi_hop_receipt_sha256);
    CHECK(a.halt_decision_sha256 == b.halt_decision_sha256);
    CHECK(a.routing_digest == b.routing_digest);
    CHECK(a.answer_digest == b.answer_digest);
    CHECK(a.autotune_receipt_digest == b.autotune_receipt_digest);

    // Changing an input changes the sealed receipt.
    OrchestratorRequest req2 = base_request();
    req2.route_request.query_text =
        "What port does the synthetic Aurora Protocol listen on?";
    const OrchestratorReceipt c = run_orchestrator(req2);
    CHECK(c.status == Status::Ok);
    CHECK(c.receipt_sha256 != a.receipt_sha256);

    // Field tamper on final answer.
    {
        OrchestratorReceipt t = a;
        t.final_answer = "FACT [aurora_port] 9999";
        CHECK(!verify_receipt(t));
    }
    // Receipt SHA tamper.
    {
        OrchestratorReceipt t = a;
        t.receipt_sha256[0] = t.receipt_sha256[0] == '0' ? '1' : '0';
        CHECK(!verify_receipt(t));
    }
    // Canonical JSON tamper.
    {
        OrchestratorReceipt t = a;
        t.canonical_json.push_back(' ');
        CHECK(!verify_receipt(t));
    }
    // Nested digest tamper changes canonical preimage.
    {
        OrchestratorReceipt t = a;
        t.multi_hop_receipt_sha256[5] =
            t.multi_hop_receipt_sha256[5] == 'a' ? 'b' : 'a';
        CHECK(!verify_receipt(t));
    }
}

// -----------------------------------------------------------------------------
// 6. Matched controls: single-hop, no-router, static autotuner
// -----------------------------------------------------------------------------
void test_matched_controls() {
    std::printf("[SECTION] matched_controls_single_hop_no_router_static\n");
    const OrchestratorRequest base = base_request();
    const OrchestratorReceipt full = run_orchestrator(base);
    CHECK(full.status == Status::Ok);
    CHECK(full.hops_executed == 4u);
    CHECK(full.target_latent_l2_error <= 1.0e-12);

    // Single-hop matched control on the same synthetic task: grounded answer
    // still works, but compositional latent depth (and target error) differs.
    {
        OrchestratorRequest req = base_request();
        req.control = ControlMode::SingleHop;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::Ok);
        CHECK(r.control_mode == "single-hop");
        CHECK(r.planned_hops == 1u);
        CHECK(r.hops_executed == 1u);
        CHECK(r.grounded);
        CHECK(contains_str(r.final_answer, "FACT [aurora_port] 8443"));
        CHECK(r.has_target_latent);
        CHECK(r.target_latent_l2_error > 1.0e-3);
        CHECK(r.target_latent_l2_error > full.target_latent_l2_error + 1.0e-6);
        CHECK(r.plan_digest != full.plan_digest);
        CHECK(r.receipt_sha256 != full.receipt_sha256);
        CHECK(verify_receipt(r));
    }

    // No-router matched control: cannot emit a grounded FACT.
    {
        OrchestratorRequest req = base_request();
        req.control = ControlMode::NoRouter;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::EvidenceRejected);
        CHECK(r.control_mode == "no-router");
        CHECK(r.reason == "NODATA:router-disabled-control");
        CHECK(r.final_answer.empty());
        CHECK(!contains_str(r.final_answer, "FACT"));
        CHECK(verify_receipt(r));
    }

    // Static autotuner matched control: fixed params, no online learning.
    {
        OrchestratorRequest req = base_request();
        req.control = ControlMode::StaticAutotuner;
        const OrchestratorReceipt r = run_orchestrator(req);
        CHECK(r.status == Status::Ok);
        CHECK(r.control_mode == "static-autotuner");
        CHECK(r.autotune_static_control);
        CHECK(r.autotune_allowed);
        CHECK(r.autotune_reason == "OK:static-control");
        CHECK(r.autotune_execution_class == "classical-cpu-deterministic");
        CHECK(r.receipt_sha256 != full.receipt_sha256);
        CHECK(contains_str(r.final_answer, "FACT [aurora_port] 8443"));
        CHECK(verify_receipt(r));
    }
}

} // namespace

int main() {
    std::printf("R131 nextgen orchestrator tests (SYNTHETIC fixtures only)\n");
    test_happy_path();
    test_typed_failures();
    test_poison_and_contradiction();
    test_optional_reasoner_hypothesis();
    test_determinism_and_tamper();
    test_matched_controls();
    std::printf("\n%d checks passed, %d failed\n", g_tr.passed, g_tr.failed);
    if (g_tr.failed != 0) {
        std::printf("RESULT: FAIL\n");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
