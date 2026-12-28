// Standalone C++17 test for the R212 nextgen/KV prototypes exercised by
// cyber-llama-self-check --mode nextgen / --mode modules.
//
// SYNTHETIC FIXTURES ONLY. Clean-room classical CPU prototypes, no model/GPU/
// network. Zero external test framework dependencies. Links only `llama`.

#include "cyber_llama/multi_hop.hpp"
#include "cyber_llama/hop_compiler.hpp"
#include "cyber_llama/native_reasoner.hpp"
#include "cyber_llama/grammar_guard.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/knowledge_router.hpp"
#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/physics_steer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;
    void check(bool cond, const char * expr, int line, const char * msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] line %d: %s%s%s\n", line, expr,
                         msg[0] ? " -- " : "", msg);
        }
    }
};

TestRunner g_tr;
#define CHECK(expr) g_tr.check((expr), #expr, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __LINE__, (msg))

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

void test_multi_hop() {
    using namespace cyber_llama::multi_hop;
    LatentWorkspace input;
    input.data = {0.4, -0.7, 0.2, 0.9};
    MultiHopConfig cfg;
    cfg.schedule.hops.resize(2u);
    for (int h = 0; h < 2; ++h) {
        LayerWindow w;
        w.first_layer = h * 2;
        w.last_layer_exclusive = (h + 1) * 2;
        if (h == 0) w.gated_kv = true;
        else w.shared_kv = true;
        cfg.schedule.hops[static_cast<size_t>(h)].push_back(w);
    }
    cfg.halt.min_hops = 1;
    cfg.halt.max_hops = 2;
    cfg.kv_budget.base_kv_bytes = 1000;
    cfg.kv_budget.shared_kv_bytes = 100;
    cfg.kv_budget.gated_kv_bytes = 100;
    auto exec = [](const LatentWorkspace & in, const std::vector<LayerWindow> & w,
                   int32_t, LatentWorkspace & out_state, double * c) -> Status {
        if (w.empty() || in.data.empty()) return Status::LayerWindowInvalid;
        const size_t d = in.data.size();
        out_state.data.resize(d);
        for (size_t i = 0; i < d; ++i) {
            out_state.data[i] = std::tanh(0.5 * in.data[i] +
                    0.3 * in.data[(i + 1u) % d] + 0.1 * in.data[(i + 2u) % d]);
        }
        if (c) *c = 0.9;
        return Status::Ok;
    };
    const MultiHopReceipt a = run_multi_hop(input, cfg, exec);
    const MultiHopReceipt b = run_multi_hop(input, cfg, exec);
    CHECK(a.status == Status::Ok);
    CHECK(a.hops_executed == 2);
    CHECK(is_hex64(a.receipt_sha256));
    CHECK(is_hex64(a.telemetry_sha256));
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    LatentWorkspace bad = input;
    bad.data[1] = std::numeric_limits<double>::infinity();
    const MultiHopReceipt rb = run_multi_hop(bad, cfg, exec);
    CHECK(rb.status == Status::NonFinite);
    CHECK(std::string(status_reason(rb.status)) == "NODATA:non-finite");
}

void test_hop_compiler() {
    using namespace cyber_llama::hop_compiler;
    ModelDescriptor d;
    d.name = "llama-r212-synth";
    d.family = ArchFamily::Llama;
    d.family_tag = "llama";
    d.n_layer = 32u;
    d.n_embd = 4096u;
    d.context_budget = 4096u;
    d.shared_kv_capable = true;
    d.gated_kv_capable = true;
    CompileRequest req;
    req.target_hops = 4u;
    req.min_hops = 1u;
    req.max_hops = 4u;
    req.base_kv_bytes = 1000u;
    req.gated_kv_bytes_per_hop = 125u;
    const HopPlanReceipt r = compile_hop_plan(d, req);
    const HopPlanReceipt r2 = compile_hop_plan(d, req);
    CHECK(r.status == Status::Ok);
    CHECK(r.hop_count == 4u);
    CHECK(r.core_begin == 8u && r.core_end == 24u);
    CHECK(verify_receipt(r));
    CHECK(is_hex64(r.digest));
    CHECK(r.digest == r2.digest);
    CompileRequest over = req;
    over.kv_mode = KvPolicyMode::RequireGated;
    const HopPlanReceipt ro = compile_hop_plan(d, over);
    CHECK(ro.status == Status::KvBudgetExceeded);
    CHECK(std::string(ro.reason) == "RED:kv-budget-exceeded");
}

struct EvCtx {
    std::vector<std::pair<std::string, cyber_llama::reasoner::EvidenceSpan>> entries;
    int calls = 0;
};
cyber_llama::reasoner::EvidenceResult ev_cb(
        void * raw, const cyber_llama::reasoner::EvidenceRequest & req) {
    using namespace cyber_llama::reasoner;
    auto * ctx = static_cast<EvCtx *>(raw);
    ctx->calls++;
    EvidenceResult out;
    out.reason = "NODATA:not-found";
    for (const auto & e : ctx->entries) {
        if (e.first == req.claim) {
            out.spans.push_back(e.second);
            out.ok = true;
            out.reason.clear();
        }
    }
    return out;
}
struct VerCtx {
    std::vector<std::pair<std::string, std::string>> supported;
    int calls = 0;
};
cyber_llama::reasoner::VerifyResponse ver_cb(
        void * raw, const cyber_llama::reasoner::VerifyRequest & req) {
    using namespace cyber_llama::reasoner;
    auto * ctx = static_cast<VerCtx *>(raw);
    ctx->calls++;
    VerifyResponse out;
    out.verifier_id = "verifier-r212";
    for (const auto & p : ctx->supported) {
        if (p.first == req.claim && p.second == req.evidence.anchor) {
            out.verdict = TruthVerdict::Supported;
            out.cited_anchor = req.evidence.anchor;
            return out;
        }
    }
    return out;
}
struct JdgCtx {
    int calls = 0;
};
cyber_llama::reasoner::JudgeResponse jdg_cb(
        void * raw, const cyber_llama::reasoner::JudgeRequest &) {
    using namespace cyber_llama::reasoner;
    auto * ctx = static_cast<JdgCtx *>(raw);
    ctx->calls++;
    JudgeResponse out;
    out.judge_id = "judge-r212";
    out.verdict = JudgeVerdict::Approved;
    out.reason = "synthetic-judge";
    return out;
}

void test_native_reasoner() {
    using namespace cyber_llama::reasoner;
    ReasonerRequest req;
    req.question = "synthetic multi-hop";
    req.goal_claim = "C";
    std::string why;
    req.graph.seal(&why);
    auto rule = [](const std::string & id, const std::string & p, const std::string & c) {
        InferenceRule r;
        r.id = id;
        r.premises.push_back(p);
        r.conclusion = c;
        r.source = "rules";
        r.anchor = "rules#" + id;
        return r;
    };
    req.rules.push_back(rule("r1", "A", "B"));
    req.rules.push_back(rule("r2", "B", "C"));
    EvCtx ev;
    EvidenceSpan sp;
    sp.text = "synthetic evidence A";
    sp.source = "kb";
    sp.anchor = "kb#1";
    ev.entries.push_back({"A", sp});
    VerCtx vc;
    vc.supported.push_back({"A", "kb#1"});
    JdgCtx jc;
    req.callbacks.fetch_evidence = &ev_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &ver_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &jdg_cb;
    req.callbacks.judge_ctx = &jc;
    const ReasoningResult r = run_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:verified");
    CHECK(r.answer.verified && r.answer.judge_approved);
    CHECK(r.answer.statement == "C");
    CHECK(r.metrics.rules_fired == 2u);
    CHECK(jc.calls == 1);
    CHECK(r.graph.verify_integrity());
    CHECK(r.trace_digest.size() == 16u);

    ReasonerRequest nd;
    nd.question = "synthetic insufficient";
    nd.goal_claim = "P";
    nd.graph.seal(&why);
    EvCtx ev2;
    VerCtx vc2;
    JdgCtx jc2;
    nd.callbacks.fetch_evidence = &ev_cb;
    nd.callbacks.fetch_ctx = &ev2;
    nd.callbacks.verify = &ver_cb;
    nd.callbacks.verify_ctx = &vc2;
    nd.callbacks.judge = &jdg_cb;
    nd.callbacks.judge_ctx = &jc2;
    const ReasoningResult rn = run_reasoner(nd);
    CHECK(rn.status == RunStatus::NoData);
    CHECK(rn.reason == "NODATA:insufficient-evidence");
    CHECK(jc2.calls == 0);
}

void test_grammar_guard() {
    using namespace cyber_llama::grammar_guard;
    Schema obj = Schema::object();
    obj.add_field("name", Schema::string(), true);
    obj.add_field("age", Schema::integer(), false);
    const std::string prefix = "{\"name\":\"ada\",\"age\":";
    GrammarGuard a(obj), b(obj);
    CHECK(a.feed(prefix).ok());
    CHECK(b.feed("{\"name\"").ok());
    CHECK(b.feed(":\"ada\",\"age\":").ok());
    CHECK(a.state_sha256() == b.state_sha256());
    CHECK(is_hex64(a.state_sha256()));
    CHECK(a.feed("36}").ok() && b.feed("36}").ok());
    CHECK(a.finish().ok() && b.finish().ok());
    CHECK(a.complete() && b.complete());
    GrammarGuard c(obj);
    const Result mismatch = c.feed("{\"age\":1}");
    CHECK(mismatch.status == Status::SchemaMismatch);
    CHECK(std::string(mismatch.reason) == "RED:schema-mismatch");
    GrammarGuard d(obj);
    CHECK(d.feed("{\"name\":\"ada\"").ok());
    const Result trunc = d.finish();
    CHECK(trunc.status == Status::Truncated);
    CHECK(std::string(trunc.reason) == "NODATA:truncated-input");
}

void test_kvql() {
    using namespace cyber_llama::kvquant;
    std::vector<float> data(256u);
    uint64_t lcg = 0x0DDC0FFEE1234567ULL;
    for (float & v : data) {
        lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(lcg >> 11) * (1.0 / 9007199254740992.0);
        v = static_cast<float>(-1.0 + 2.0 * u);
    }
    data[data.size() / 3u] = 50.0f;
    KvQuantConfig cfg;
    cfg.block_size = 32u;
    cfg.bits = 4u;
    cfg.rotate = true;
    std::vector<uint8_t> w1, w2;
    KvQuantStats st1, st2;
    CHECK(kv_quant_config_valid(cfg));
    CHECK(kv_quant_encode(data.data(), data.size(), cfg, w1, &st1) == KvQuantStatus::Ok);
    CHECK(kv_quant_encode(data.data(), data.size(), cfg, w2, &st2) == KvQuantStatus::Ok);
    CHECK(w1 == w2);
    CHECK(st1.wire_bytes == w1.size());
    CHECK(st1.bits_used == 4u);
    std::vector<float> out;
    CHECK(kv_quant_decode(w1.data(), w1.size(), out) == KvQuantStatus::Ok);
    CHECK(out.size() == data.size());
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        const double d = static_cast<double>(data[i]) - static_cast<double>(out[i]);
        se += d * d;
        sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
    }
    const double rel = std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
    CHECK(rel <= 0.30);
    CHECK(std::fabs(rel - st1.rel_frobenius_error) < 1e-6);
    const KvQuantReceipt rcpt = kv_quant_receipt(w1, st1);
    CHECK(is_hex64(kv_quant_digest_hex(rcpt.digest)));
    CHECK(kv_quant_receipt_canonical(rcpt).rfind("kvq-receipt/v1", 0) == 0u);
    const uint8_t ladder[3] = {8u, 2u, 4u};
    uint8_t bits = 99u;
    CHECK(kv_quant_select_bits(data.data(), data.size(), cfg, ladder, 3u, 1.0, bits) ==
          KvQuantStatus::Ok);
    CHECK(bits == 2u);
    CHECK(kv_quant_select_bits(data.data(), data.size(), cfg, ladder, 3u, 1e-9, bits) ==
          KvQuantStatus::ErrorBudgetUnsatisfiable);
    CHECK(bits == 0u);
    std::vector<uint8_t> tampered = w1;
    tampered.back() ^= 0x01u;
    std::vector<float> junk;
    CHECK(kv_quant_decode(tampered.data(), tampered.size(), junk) ==
          KvQuantStatus::ChecksumMismatch);
    tampered = w1;
    tampered[0] = 'X';
    CHECK(kv_quant_decode(tampered.data(), tampered.size(), junk) == KvQuantStatus::BadMagic);
    CHECK(kv_quant_decode(w1.data(), w1.size() - 1u, junk) == KvQuantStatus::TruncatedWire);
}

void test_knowledge_router() {
    using namespace cyber_llama::knowledge;
    EvidenceCandidate c;
    c.id = "ev-r212-1";
    c.claim_key = "aurora_port";
    c.claim_value = "8443";
    c.text = "The synthetic Aurora Protocol listens on port 8443.";
    c.title = "synthetic aurora_port";
    c.source = SourceKind::Web;
    c.source_uri = "https://synthetic.example/aurora";
    c.rights = Rights::Permissive;
    c.confidence = 0.9;
    c.score_hint = 1;
    c.content_sha256 = sha256_hex(c.text);
    AdapterSpec spec;
    spec.kind = AdapterKind::Local;
    spec.name = "synthetic-local";
    spec.fn = [c](const AdapterRequest &) {
        AdapterResult ar;
        ar.candidates.push_back(c);
        return ar;
    };
    RouteRequest req;
    req.query_text = "What port does the synthetic Aurora Protocol use?";
    req.adapters.push_back(spec);
    req.config.now_ns = 1000000u;
    const RoutingResult routed = route_knowledge(req);
    CHECK(routed.stats.accepted == 1u);
    CHECK(routed.records.size() == 1u);
    CHECK(routed.records[0].disposition == EvidenceDisposition::Accepted);
    CHECK(validate_citation(routed.records[0].citation, c).valid);
    CHECK(is_hex64(routed.digest));
    AnswerRequest areq;
    areq.question = req.query_text;
    areq.claims.push_back({"aurora_port", "synthetic Aurora port", "8443"});
    const ComposedAnswer ans = compose_grounded_answer(areq, routed);
    CHECK(ans.overall == EpistemicClass::Fact);
    CHECK(ans.grounded);
    CHECK(ans.claims.size() == 1u && ans.claims[0].value == "8443");
    CHECK(ans.text.find("FACT") != std::string::npos);
    CHECK(is_hex64(ans.digest));
    std::string bad_cit = ans.citations.empty() ? std::string() : ans.citations[0];
    const size_t pos = bad_cit.find("synthetic.example");
    if (pos != std::string::npos) bad_cit.replace(pos, 17u, "evil.example");
    CHECK(!validate_citation(bad_cit, c).valid);
    SteeringPlanConfig spcfg;
    spcfg.n_layer = 8u;
    spcfg.il_start = 1u;
    spcfg.il_end = 3u;
    spcfg.basis_count = 4u;
    spcfg.max_norm_ratio = 0.2;
    spcfg.target_claim_key = "aurora_port";
    const SteeringPlan plan = build_steering_plan(routed, spcfg);
    CHECK(plan.valid && plan.plan_only && !plan.mutates_model);
    CHECK(plan.host_seam == "host.apply_subspace_cvec");
    CHECK(plan.max_norm_ratio == 0.15);
    SteeringPlanConfig missing = spcfg;
    missing.target_claim_key = "missing_key";
    const SteeringPlan mp = build_steering_plan(routed, missing);
    CHECK(!mp.valid && mp.nodata == "NODATA:no-grounded-evidence");
}

void test_dynamic_arch() {
    using namespace cyber_llama::dynarch;
    const DynamicArchRegistry & reg = DynamicArchRegistry::builtin();
    ArchDescriptor d;
    d.name = "llama-r212-synth";
    d.type = ArchType::Llama;
    d.type_name = "llama";
    d.n_layers = 32u;
    d.d_model = 4096u;
    d.n_heads = 32u;
    d.n_kv_heads = 8u;
    d.context_length = 8192u;
    d.quantization = "q4_k_m";
    const ArchProbeResult p = reg.probe(d);
    CHECK(p.status == ArchStatus::Ok && p.reason == "OK");
    CHECK(p.known_family && !p.generic_fallback);
    CHECK(p.capabilities.type == ArchType::Llama);
    CHECK(p.capabilities.head_dim == 128u);
    CHECK(p.capabilities.kv_shared_policy == KvSharedPolicy::Separate);
    CapabilityRequest req;
    req.required_context = 4096u;
    req.required_loops = 2u;
    const CapabilityNegotiation n = reg.negotiate(d, req);
    CHECK(n.status == ArchStatus::UnsupportedLoop);
    CHECK(n.reason == "NODATA:unsupported-loop");
    ArchDescriptor bad = d;
    bad.n_layers = 0u;
    CHECK(reg.probe(bad).status == ArchStatus::InvalidDescriptor);
    CHECK(reg.probe(bad).reason == "NODATA:invalid-layer-count");
    ArchDescriptor lfm;
    lfm.name = "lfm2-r212-synth";
    lfm.type = ArchType::Lfm2;
    lfm.type_name = "lfm2";
    lfm.n_layers = 16u;
    lfm.d_model = 2048u;
    lfm.n_heads = 16u;
    lfm.n_kv_heads = 4u;
    lfm.context_length = 32768u;
    lfm.quantization = "q8_0";
    const ArchProbeResult pl = reg.probe(lfm);
    CHECK(pl.status == ArchStatus::Ok);
    CHECK(pl.capabilities.loop_supported && pl.capabilities.hop_support);
    CHECK(pl.capabilities.max_loop_hops == 8u);
    CHECK(pl.capabilities.kv_shared_policy == KvSharedPolicy::Shared);
}

void test_physics_steer() {
    using namespace cyber_llama::steer;
    constexpr uint32_t kRows = 8u, kCols = 8u;
    const size_t kN = static_cast<size_t>(kRows) * kCols;
    std::vector<float> steering(kN), evidence(kN);
    for (size_t i = 0; i < kN; ++i) {
        steering[i] = static_cast<float>(std::sin(0.37 * static_cast<double>(i)) +
                                         0.25 * std::cos(0.11 * static_cast<double>(i)));
        evidence[i] = static_cast<float>(std::sin(0.4 * static_cast<double>(i)));
    }
    RelaxConfig cfg;
    cfg.rows = kRows;
    cfg.cols = kCols;
    cfg.coupling = 0.3f;
    cfg.step = 0.2f;
    cfg.max_iters = 64u;
    std::vector<float> phi1 = steering, phi2 = steering;
    RelaxReport r1, r2;
    CHECK(relax_steering_vector(phi1, evidence, cfg, &r1) == Status::Ok);
    CHECK(relax_steering_vector(phi2, evidence, cfg, &r2) == Status::Ok);
    CHECK(r1.energy_after <= r1.energy_before + 1e-6);
    CHECK(r1.energy_non_increasing && r1.norm_bounded && r1.contracting);
    CHECK(phi1 == phi2);
    CHECK(r1.energy_after == r2.energy_after);
    const float aa[4] = {0.2f, 0.7f, 1.3f, -0.4f};
    const float ab[4] = {1.1f, -0.6f, 0.3f, 0.9f};
    const float ac[4] = {-0.5f, 0.4f, 2.0f, 0.1f};
    const auto A = cyber_llama::physics::ghrr_from_angles(aa, 0.85f);
    const auto B = cyber_llama::physics::ghrr_from_angles(ab, 0.75f);
    const auto C = cyber_llama::physics::ghrr_from_angles(ac, 0.65f);
    const auto D = cyber_llama::physics::ghrr_bind(
            cyber_llama::physics::ghrr_bind(A, B),
            cyber_llama::physics::ghrr_dagger(C));
    PlaquetteVerdict pv_ok, pv_bad;
    CHECK(gate_plaquette_loop(A, B, C, D, 0.05, &pv_ok) == Status::Ok);
    CHECK(pv_ok.consistent && pv_ok.contradiction_defect < 0.05);
    CHECK(gate_plaquette_loop(A, B, C, A, 0.05, &pv_bad) == Status::RedInconsistent);
    CHECK(std::string(status_tag(Status::RedInconsistent)) == "RED:inconsistent");
    std::vector<float> zero(kN, 0.0f);
    SpectralGuard sg;
    CHECK(guard_spectral_basin(zero, 0.08, 0.98, &sg) == Status::NoDataUncertain);
    CHECK(sg.collapsed);
    CHECK(std::string(status_tag(Status::NoDataUncertain)) == "NODATA:uncertain");
    const auto value = cyber_llama::physics::ghrr_from_angles(aa, 0.6f);
    EvidenceRecord rec;
    CHECK(bind_evidence(0xCAFEBABEULL, value, &rec) == Status::Ok);
    double residual = 1.0;
    CHECK(verify_evidence(rec, value, 1e-4, &residual) == Status::Ok);
    CHECK(residual < 1e-4);
    rec.bound.re[3] += 0.5f;
    CHECK(verify_evidence(rec, value, 1e-4, nullptr) == Status::Tampered);
}

} // namespace

int main() {
    test_multi_hop();
    test_hop_compiler();
    test_native_reasoner();
    test_grammar_guard();
    test_kvql();
    test_knowledge_router();
    test_dynamic_arch();
    test_physics_steer();
    std::printf("test_self_check_nextgen: passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
