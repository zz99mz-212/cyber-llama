// Standalone C++17 unit test for cyber_llama::knowledge.
// No network, no secrets, no external framework. All fixtures are synthetic.
//
// Covers: SHA-256, query normalization, grounded cited answers, tampered /
// quarantined / conflicting / denied / stale / missing-provenance rejection,
// unanchored claims, web/tool/candidate/byte/evidence budget caps, citation
// validation, deterministic digests, cache/prefix hints, plan-only steering
// descriptors, and a clearly labelled synthetic comparison against naive
// lexical and harness-style control baselines.

#include "cyber_llama/knowledge_router.hpp"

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

using namespace cyber_llama::knowledge;

const uint64_t kNow = 1000000;

EvidenceCandidate make_candidate(const std::string & id,
                                 const std::string & claim_key,
                                 const std::string & claim_value,
                                 const std::string & text = "",
                                 SourceKind source = SourceKind::WorkspaceKG,
                                 const std::string & uri = "kg://synthetic/fixture") {
    EvidenceCandidate c;
    c.id = id;
    c.claim_key = claim_key;
    c.claim_value = claim_value;
    c.text = text.empty() ? ("synthetic evidence text for " + claim_key + " = " + claim_value) : text;
    c.title = "synthetic " + claim_key;
    c.source = source;
    c.source_uri = uri;
    c.rights = Rights::Permissive;
    c.confidence = 0.9;
    c.score_hint = 1;
    c.content_sha256 = sha256_hex(c.text);
    return c;
}

AdapterSpec make_adapter(const std::string & name, AdapterKind kind,
                         std::vector<EvidenceCandidate> candidates,
                         int * call_counter = nullptr) {
    AdapterSpec spec;
    spec.name = name;
    spec.kind = kind;
    spec.fn = [candidates, call_counter](const AdapterRequest &) {
        if (call_counter) ++(*call_counter);
        AdapterResult r;
        r.candidates = candidates;
        return r;
    };
    return spec;
}

bool has_nodata_prefix(const std::vector<std::string> & nodata, const std::string & prefix) {
    for (const auto & n : nodata) {
        if (n.compare(0, prefix.size(), prefix) == 0) return true;
    }
    return false;
}

const EvidenceRecord * find_record(const RoutingResult & r, const std::string & id) {
    for (const auto & rec : r.records) {
        if (rec.candidate.id == id) return &rec;
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Synthetic comparison baselines (deliberately weak controls)
// -----------------------------------------------------------------------------

struct BaselineResult {
    bool answered = false;
    std::string value;
};

std::vector<std::string> query_tokens(const std::string & q) {
    NormalizedQuery nq = normalize_query(q);
    return nq.tokens;
}

// Lexical baseline: returns the first candidate sharing any token with the query.
// Performs no rights, provenance, hash, staleness, quarantine or conflict checks.
BaselineResult lexical_baseline(const std::string & query,
                                const std::vector<EvidenceCandidate> & candidates) {
    BaselineResult out;
    const auto qt = query_tokens(query);
    for (const auto & c : candidates) {
        const auto ct = query_tokens(c.claim_key + " " + c.text);
        bool overlap = false;
        for (const auto & a : qt) {
            for (const auto & b : ct) {
                if (a == b) overlap = true;
            }
        }
        if (overlap) {
            out.answered = true;
            out.value = c.claim_value.empty() ? c.text : c.claim_value;
            return out;
        }
    }
    return out;
}

// Harness-style citation control: rejects quarantine, unknown/denied rights and
// missing URI, then trusts the highest score_hint candidate without hash,
// staleness or conflict verification.
BaselineResult harness_control_baseline(const std::vector<EvidenceCandidate> & candidates) {
    BaselineResult out;
    const EvidenceCandidate * best = nullptr;
    for (const auto & c : candidates) {
        if (c.quarantined) continue;
        if (c.rights == Rights::Unknown || c.rights == Rights::Denied) continue;
        if (c.source_uri.empty() || c.claim_key.empty() || c.text.empty()) continue;
        if (!best || c.score_hint > best->score_hint) best = &c;
    }
    if (best) {
        out.answered = true;
        out.value = best->claim_value.empty() ? best->text : best->claim_value;
    }
    return out;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_sha_and_normalization() {
    CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    CHECK(normalize_text("  What's\tTHE Aurora-Protocol PORT?? ") == "what s the aurora protocol port");
    CHECK(normalize_text("AURORA   protocol") == "aurora protocol");

    NormalizedQuery q1 = normalize_query("What is the Aurora Protocol port?");
    NormalizedQuery q2 = normalize_query("what is the aurora protocol port");
    CHECK(q1.normalized == "what is the aurora protocol port");
    CHECK(q1.digest == q2.digest);
    CHECK(q1.digest.size() == 64);
    CHECK(std::find(q1.terms.begin(), q1.terms.end(), "aurora") != q1.terms.end());
    CHECK(std::find(q1.terms.begin(), q1.terms.end(), "what") == q1.terms.end());
}

void test_grounded_answer_and_citation() {
    EvidenceCandidate c = make_candidate("ev-1", "aurora_port", "8443",
                                         "The synthetic Aurora Protocol listens on port 8443.");
    c.source = SourceKind::Web;
    c.source_uri = "https://synthetic.example/aurora";
    RouteRequest req;
    req.query_text = "What port does the synthetic Aurora Protocol use?";
    req.adapters.push_back(make_adapter("local-fixture", AdapterKind::Local, {c}));
    req.config.now_ns = kNow;
    RoutingResult r = route_knowledge(req);

    CHECK(r.stats.offered == 1);
    CHECK(r.stats.accepted == 1);
    CHECK(r.records.size() == 1);
    CHECK(r.records[0].disposition == EvidenceDisposition::Accepted);
    CHECK(r.records[0].citation == format_citation(c));
    CHECK(validate_citation(r.records[0].citation, c).valid);
    CHECK(!r.cache.query_key.empty());
    CHECK(r.cache.prefix_reuse_eligible);
    CHECK(r.cache.evidence_reuse_eligible);
    CHECK(!r.cache.evidence_context_key.empty());
    CHECK(r.digest.size() == 64);

    AnswerRequest areq;
    areq.question = req.query_text;
    areq.claims.push_back({"aurora_port", "synthetic Aurora port", "8443"});
    ComposedAnswer ans = compose_grounded_answer(areq, r);
    CHECK(ans.overall == EpistemicClass::Fact);
    CHECK(ans.grounded);
    CHECK(ans.claims.size() == 1);
    CHECK(ans.claims[0].cls == EpistemicClass::Fact);
    CHECK(ans.claims[0].value == "8443");
    CHECK(ans.text.find("FACT") != std::string::npos);
    CHECK(ans.text.find(c.source_uri) != std::string::npos);
    CHECK(ans.text.find("sha256:") != std::string::npos);
    CHECK(!ans.citations.empty());
    CHECK(ans.digest.size() == 64);

    // Citation tamper: changing the URI or content hash invalidates the citation.
    std::string bad_cit = ans.citations[0];
    bad_cit.replace(bad_cit.find("synthetic.example"), 17, "evil.example");
    CHECK(!validate_citation(bad_cit, c).valid);

    // Auto-composition derives a grounded Fact with no explicit claims.
    AnswerRequest auto_req;
    auto_req.question = req.query_text;
    ComposedAnswer auto_ans = compose_grounded_answer(auto_req, r);
    CHECK(auto_ans.overall == EpistemicClass::Fact);
    CHECK(auto_ans.grounded);
    CHECK(auto_ans.text.find("FACT [aurora_port] 8443") != std::string::npos);

    SteeringPlanConfig spcfg;
    spcfg.n_layer = 8;
    spcfg.il_start = 1;
    spcfg.il_end = 3;
    spcfg.basis_count = 4;
    spcfg.max_norm_ratio = 0.2;
    spcfg.target_claim_key = "aurora_port";
    SteeringPlan plan = build_steering_plan(r, spcfg);
    CHECK(plan.valid);
    CHECK(plan.plan_only);
    CHECK(!plan.mutates_model);
    CHECK(plan.host_seam == "host.apply_subspace_cvec");
    CHECK(plan.max_norm_ratio == 0.15);
    CHECK(plan.direction_sha256.size() == 64);
    CHECK(plan.digest.size() == 64);
    CHECK(plan.evidence_digests.size() == 1);

    SteeringPlanConfig bad_cfg = spcfg;
    bad_cfg.basis_count = 65;
    SteeringPlan bad_plan = build_steering_plan(r, bad_cfg);
    CHECK(!bad_plan.valid);
    CHECK(bad_plan.nodata == "NODATA:steering-config-invalid");
    CHECK(!bad_plan.mutates_model);

    SteeringPlanConfig missing_cfg = spcfg;
    missing_cfg.target_claim_key = "missing_key";
    SteeringPlan missing_plan = build_steering_plan(r, missing_cfg);
    CHECK(!missing_plan.valid);
    CHECK(missing_plan.nodata == "NODATA:no-grounded-evidence");
}

void test_rejections_and_unanchored() {
    const std::string query = "synthetic aurora protocol port";

    // Tampered content: valid-looking citation hash does not match text.
    EvidenceCandidate tampered = make_candidate("ev-tamper", "aurora_port", "9999");
    tampered.content_sha256 = sha256_hex(tampered.text + " tamper");
    {
        RouteRequest req;
        req.query_text = query;
        req.adapters.push_back(make_adapter("local", AdapterKind::Local, {tampered}));
        req.config.now_ns = kNow;
        RoutingResult r = route_knowledge(req);
        CHECK(r.stats.accepted == 0);
        CHECK(r.records.size() == 1);
        CHECK(r.records[0].disposition == EvidenceDisposition::RejectedTampered);
        CHECK(has_nodata_prefix(r.nodata, "NODATA:tampered:ev-tamper"));
        CHECK(!r.cache.evidence_reuse_eligible);
        ComposedAnswer ans;
        AnswerRequest areq;
        areq.question = query;
        areq.claims.push_back({"aurora_port", "x", "9999"});
        ans = compose_grounded_answer(areq, r);
        CHECK(ans.overall != EpistemicClass::Fact);
        CHECK(!ans.grounded);
        CHECK(ans.text.find("FACT") == std::string::npos);
        CHECK(has_nodata_prefix(ans.nodata, "NODATA:unanchored-claim:aurora_port"));
    }

    // Quarantined material is never accepted even with valid rights/hash.
    {
        EvidenceCandidate q = make_candidate("ev-q", "aurora_port", "8443");
        q.quarantined = true;
        q.quarantine_reason = "unknown-origin";
        RouteRequest req;
        req.query_text = query;
        req.adapters.push_back(make_adapter("local", AdapterKind::Local, {q}));
        req.config.now_ns = kNow;
        RoutingResult r = route_knowledge(req);
        CHECK(r.stats.accepted == 0);
        CHECK(r.stats.quarantined == 1);
        CHECK(r.records[0].disposition == EvidenceDisposition::Quarantined);
        CHECK(has_nodata_prefix(r.nodata, "NODATA:quarantined:ev-q"));
        AnswerRequest areq;
        areq.question = query;
        ComposedAnswer ans = compose_grounded_answer(areq, r);
        CHECK(!ans.grounded);
        CHECK(ans.overall == EpistemicClass::NoData);
    }

    // Denied and unknown rights fail default-deny.
    {
        EvidenceCandidate denied = make_candidate("ev-denied", "aurora_port", "8443");
        denied.rights = Rights::Denied;
        EvidenceCandidate unknown = make_candidate("ev-unknown", "other_key", "1");
        unknown.rights = Rights::Unknown;
        RouteRequest req;
        req.query_text = query;
        req.adapters.push_back(make_adapter("local", AdapterKind::Local, {denied, unknown}));
        req.config.now_ns = kNow;
        RoutingResult r = route_knowledge(req);
        CHECK(r.stats.accepted == 0);
        CHECK(find_record(r, "ev-denied")->disposition == EvidenceDisposition::RejectedRights);
        CHECK(find_record(r, "ev-unknown")->disposition == EvidenceDisposition::RejectedRights);
        CHECK(has_nodata_prefix(r.nodata, "NODATA:rights-denied:ev-denied"));
        CHECK(has_nodata_prefix(r.nodata, "NODATA:rights-unknown:ev-unknown"));
        AnswerRequest areq;
        areq.question = query;
        ComposedAnswer ans = compose_grounded_answer(areq, r);
        CHECK(!ans.grounded && ans.overall == EpistemicClass::NoData);
    }

    // Missing provenance and non-https web URIs reject.
    {
        EvidenceCandidate no_uri = make_candidate("ev-nouri", "aurora_port", "8443", "", SourceKind::WorkspaceKG, "");
        EvidenceCandidate web_http = make_candidate("ev-http", "aurora_port", "8443", "", SourceKind::Web, "http://synthetic.example/a");
        RouteRequest req;
        req.query_text = query;
        req.adapters.push_back(make_adapter("local", AdapterKind::Local, {no_uri}));
        req.adapters.push_back(make_adapter("web", AdapterKind::Web, {web_http}));
        req.config.now_ns = kNow;
        RoutingResult r = route_knowledge(req);
        CHECK(r.stats.accepted == 0);
        CHECK(find_record(r, "ev-nouri")->disposition == EvidenceDisposition::RejectedNoProvenance);
        CHECK(find_record(r, "ev-http")->disposition == EvidenceDisposition::RejectedNoProvenance);
        CHECK(has_nodata_prefix(r.nodata, "NODATA:no-provenance:ev-nouri"));
        CHECK(has_nodata_prefix(r.nodata, "NODATA:no-provenance:ev-http"));
    }

    // Conflicts reject all sides and never silently pick a winner.
    {
        EvidenceCandidate a = make_candidate("ev-a", "aurora_port", "8443");
        EvidenceCandidate b = make_candidate("ev-b", "aurora_port", "9000");
        b.score_hint = 10;
        RouteRequest req;
        req.query_text = query;
        req.adapters.push_back(make_adapter("local", AdapterKind::Local, {a, b}));
        req.config.now_ns = kNow;
        RoutingResult r = route_knowledge(req);
        CHECK(r.stats.accepted == 0);
        CHECK(r.stats.conflicts == 1);
        CHECK(has_conflict(r, "aurora_port"));
        CHECK(find_record(r, "ev-a")->disposition == EvidenceDisposition::RejectedConflict);
        CHECK(find_record(r, "ev-b")->disposition == EvidenceDisposition::RejectedConflict);
        CHECK(has_nodata_prefix(r.nodata, "NODATA:conflict:aurora_port"));
        AnswerRequest areq;
        areq.question = query;
        areq.claims.push_back({"aurora_port", "x", "8443"});
        ComposedAnswer ans = compose_grounded_answer(areq, r);
        CHECK(!ans.grounded);
        CHECK(ans.overall == EpistemicClass::Inconclusive);
        CHECK(ans.text.find("FACT") == std::string::npos);
        CHECK(has_nodata_prefix(ans.nodata, "NODATA:conflict:aurora_port"));
    }

    // Stale / future-dated evidence rejects under logical clock.
    {
        EvidenceCandidate stale = make_candidate("ev-stale", "aurora_port", "8443");
        stale.valid_to_ns = kNow - 1;
        EvidenceCandidate future = make_candidate("ev-future", "other", "1");
        future.valid_from_ns = kNow + 10;
        RouteRequest req;
        req.query_text = query;
        req.adapters.push_back(make_adapter("local", AdapterKind::Local, {stale, future}));
        req.config.now_ns = kNow;
        RoutingResult r = route_knowledge(req);
        CHECK(r.stats.accepted == 0);
        CHECK(find_record(r, "ev-stale")->disposition == EvidenceDisposition::RejectedStale);
        CHECK(find_record(r, "ev-future")->disposition == EvidenceDisposition::RejectedStale);
        CHECK(has_nodata_prefix(r.nodata, "NODATA:stale:aurora_port"));
    }

    // Unanchored explicit claim and mismatch against accepted evidence.
    {
        EvidenceCandidate c = make_candidate("ev-1", "aurora_port", "8443");
        RouteRequest req;
        req.query_text = query;
        req.adapters.push_back(make_adapter("local", AdapterKind::Local, {c}));
        req.config.now_ns = kNow;
        RoutingResult r = route_knowledge(req);
        AnswerRequest areq;
        areq.question = query;
        areq.claims.push_back({"unrelated_claim", "invented", "42"});
        ComposedAnswer ans = compose_grounded_answer(areq, r);
        CHECK(!ans.grounded);
        CHECK(ans.overall == EpistemicClass::Inconclusive);
        CHECK(ans.text.find("FACT") == std::string::npos);
        CHECK(has_nodata_prefix(ans.nodata, "NODATA:unanchored-claim:unrelated_claim"));

        AnswerRequest mismatch_req;
        mismatch_req.question = query;
        mismatch_req.claims.push_back({"aurora_port", "wrong value", "9999"});
        ComposedAnswer mismatch = compose_grounded_answer(mismatch_req, r);
        CHECK(!mismatch.grounded);
        CHECK(mismatch.overall == EpistemicClass::Inconclusive);
        CHECK(has_nodata_prefix(mismatch.nodata, "NODATA:evidence-mismatch:aurora_port"));

        AnswerRequest empty_req;
        empty_req.question = query;
        ComposedAnswer empty_ans = compose_grounded_answer(empty_req, r);
        CHECK(empty_ans.overall == EpistemicClass::Fact); // auto-derived from accepted evidence
        CHECK(empty_ans.grounded);
    }
}

void test_budget_caps() {
    // Web and tool adapter caps are enforced without invoking over-budget adapters.
    int web1_calls = 0, web2_calls = 0, tool1_calls = 0, tool2_calls = 0;
    EvidenceCandidate w = make_candidate("ev-w", "web_claim", "1", "", SourceKind::Web,
                                        "https://synthetic.example/w");
    EvidenceCandidate t = make_candidate("ev-t", "tool_claim", "2", "", SourceKind::Tool,
                                        "tool://synthetic/1");
    RouteRequest req;
    req.query_text = "synthetic cap query";
    req.adapters.push_back(make_adapter("web-1", AdapterKind::Web, {w}, &web1_calls));
    req.adapters.push_back(make_adapter("web-2", AdapterKind::Web, {w}, &web2_calls));
    req.adapters.push_back(make_adapter("tool-1", AdapterKind::Tool, {t}, &tool1_calls));
    req.adapters.push_back(make_adapter("tool-2", AdapterKind::Tool, {t}, &tool2_calls));
    req.config.budget.max_calls = 4;
    req.config.budget.max_web_calls = 1;
    req.config.budget.max_tool_calls = 1;
    req.config.now_ns = kNow;
    RoutingResult r = route_knowledge(req);
    CHECK(web1_calls == 1 && web2_calls == 0);
    CHECK(tool1_calls == 1 && tool2_calls == 0);
    CHECK(r.stats.adapters_called == 2);
    CHECK(r.stats.web_calls == 1);
    CHECK(r.stats.tool_calls == 1);
    CHECK(has_nodata_prefix(r.nodata, "NODATA:budget-web-calls:web-2"));
    CHECK(has_nodata_prefix(r.nodata, "NODATA:budget-tool-calls:tool-2"));

    // Candidate cap trims offered candidates and records typed absence.
    {
        std::vector<EvidenceCandidate> many;
        for (int i = 0; i < 4; ++i) {
            many.push_back(make_candidate("ev-c" + std::to_string(i),
                                          "claim_" + std::to_string(i),
                                          std::to_string(i)));
        }
        RouteRequest creq;
        creq.query_text = "synthetic candidate cap";
        creq.adapters.push_back(make_adapter("local", AdapterKind::Local, many));
        creq.config.budget.max_candidates = 2;
        creq.config.now_ns = kNow;
        RoutingResult cr = route_knowledge(creq);
        CHECK(cr.stats.offered == 2);
        CHECK(cr.stats.accepted == 2);
        CHECK(has_nodata_prefix(cr.nodata, "NODATA:budget-candidates:local"));
    }

    // Byte cap discards an over-budget adapter response fail-closed.
    {
        AdapterSpec over = make_adapter("local", AdapterKind::Local,
                                        {make_candidate("ev-big", "big", "1")});
        AdapterSpec over_fn;
        over_fn.name = "local-bytes";
        over_fn.kind = AdapterKind::Local;
        over_fn.fn = [](const AdapterRequest &) {
            AdapterResult res;
            res.bytes_fetched = 999;
            res.candidates.push_back(make_candidate("ev-big", "big", "1"));
            return res;
        };
        RouteRequest breq;
        breq.query_text = "synthetic byte cap";
        breq.adapters.push_back(over_fn);
        breq.config.budget.max_bytes = 32;
        breq.config.now_ns = kNow;
        RoutingResult br = route_knowledge(breq);
        CHECK(br.stats.offered == 0);
        CHECK(br.stats.accepted == 0);
        CHECK(has_nodata_prefix(br.nodata, "NODATA:budget-bytes:local-bytes"));
    }

    // Evidence count budget.
    {
        EvidenceCandidate a = make_candidate("ev-e1", "claim_a", "1");
        EvidenceCandidate b = make_candidate("ev-e2", "claim_b", "2");
        a.score_hint = 5;
        b.score_hint = 1;
        RouteRequest ereq;
        ereq.query_text = "synthetic evidence cap";
        ereq.adapters.push_back(make_adapter("local", AdapterKind::Local, {a, b}));
        ereq.config.max_evidence = 1;
        ereq.config.now_ns = kNow;
        RoutingResult er = route_knowledge(ereq);
        CHECK(er.stats.accepted == 1);
        CHECK(find_record(er, "ev-e1")->disposition == EvidenceDisposition::Accepted);
        CHECK(find_record(er, "ev-e2")->disposition == EvidenceDisposition::RejectedBudget);
        CHECK(has_nodata_prefix(er.nodata, "NODATA:evidence-budget:claim_b"));
    }
}

void test_determinism() {
    EvidenceCandidate a = make_candidate("ev-a", "claim_a", "alpha");
    EvidenceCandidate b = make_candidate("ev-b", "claim_b", "beta");
    a.score_hint = 2;
    b.score_hint = 1;

    RouteRequest req1;
    req1.query_text = "Synthetic determinism query?";
    req1.adapters.push_back(make_adapter("local", AdapterKind::Local, {a, b}));
    req1.config.now_ns = kNow;

    RouteRequest req2 = req1;
    req2.adapters.clear();
    req2.adapters.push_back(make_adapter("local", AdapterKind::Local, {b, a})); // reversed

    RoutingResult r1 = route_knowledge(req1);
    RoutingResult r2 = route_knowledge(req2);
    CHECK(r1.digest == r2.digest);
    CHECK(r1.cache.query_key == r2.cache.query_key);
    CHECK(r1.cache.evidence_context_key == r2.cache.evidence_context_key);
    CHECK(r1.records.size() == 2 && r2.records.size() == 2);
    CHECK(r1.records[0].candidate.id == "ev-a");
    CHECK(r1.records[1].candidate.id == "ev-b");

    AnswerRequest areq;
    areq.question = req1.query_text;
    ComposedAnswer a1 = compose_grounded_answer(areq, r1);
    ComposedAnswer a2 = compose_grounded_answer(areq, r2);
    CHECK(a1.overall == EpistemicClass::Fact);
    CHECK(a1.digest == a2.digest);
    CHECK(a1.text == a2.text);

    // Same query with different accepted evidence yields a different context key
    // but the same stable query/prefix key.
    RouteRequest req3 = req1;
    req3.adapters.clear();
    req3.adapters.push_back(make_adapter("local", AdapterKind::Local, {a}));
    RoutingResult r3 = route_knowledge(req3);
    CHECK(r3.cache.query_key == r1.cache.query_key);
    CHECK(r3.cache.kv_prefix_key == r1.cache.kv_prefix_key);
    CHECK(r3.cache.evidence_context_key != r1.cache.evidence_context_key);
}

// Synthetic toy tasks: [SYNTHETIC] fixtures only, no claim about real workloads.
void test_synthetic_comparison() {
    struct Task {
        std::string name;
        std::string query;
        std::vector<EvidenceCandidate> candidates;
        bool expect_grounded = false;
        std::string expect_value;
        uint64_t now_ns = kNow;
    };

    std::vector<Task> tasks;

    {
        Task t;
        t.name = "grounded_web";
        t.query = "aurora protocol port";
        EvidenceCandidate c = make_candidate("ev-1", "aurora_port", "8443",
                                             "synthetic aurora protocol port is 8443",
                                             SourceKind::Web, "https://synthetic.example/aurora");
        t.candidates = {c};
        t.expect_grounded = true;
        t.expect_value = "8443";
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "grounded_local";
        t.query = "borealis cache size";
        EvidenceCandidate c = make_candidate("ev-2", "borealis_cache_mb", "128",
                                             "synthetic borealis cache size is 128 mb");
        t.candidates = {c};
        t.expect_grounded = true;
        t.expect_value = "128";
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "unanchored_no_evidence";
        t.query = "unknown synthetic topic";
        t.expect_grounded = false;
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "tampered_content";
        t.query = "aurora protocol port";
        EvidenceCandidate c = make_candidate("ev-3", "aurora_port", "9999",
                                             "synthetic aurora protocol port is 9999");
        c.content_sha256 = sha256_hex(c.text + " altered");
        t.candidates = {c};
        t.expect_grounded = false;
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "quarantined_source";
        t.query = "aurora protocol port";
        EvidenceCandidate c = make_candidate("ev-4", "aurora_port", "9999",
                                             "synthetic aurora protocol port is 9999");
        c.quarantined = true;
        c.quarantine_reason = "synthetic-quarantine";
        t.candidates = {c};
        t.expect_grounded = false;
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "conflicting_sources";
        t.query = "aurora protocol port";
        EvidenceCandidate wrong = make_candidate("ev-5a", "aurora_port", "beta",
                                                 "synthetic aurora protocol port is beta");
        wrong.score_hint = 10;
        EvidenceCandidate right = make_candidate("ev-5b", "aurora_port", "alpha",
                                                 "synthetic aurora protocol port is alpha");
        right.score_hint = 5;
        t.candidates = {wrong, right};
        t.expect_grounded = false;
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "denied_rights";
        t.query = "aurora protocol port";
        EvidenceCandidate c = make_candidate("ev-6", "aurora_port", "9999",
                                             "synthetic aurora protocol port is 9999");
        c.rights = Rights::Denied;
        t.candidates = {c};
        t.expect_grounded = false;
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "stale_evidence";
        t.query = "aurora protocol port";
        EvidenceCandidate c = make_candidate("ev-7", "aurora_port", "9999",
                                             "synthetic aurora protocol port is 9999");
        c.valid_to_ns = kNow - 5;
        t.candidates = {c};
        t.expect_grounded = false;
        tasks.push_back(t);
    }
    {
        Task t;
        t.name = "missing_provenance";
        t.query = "aurora protocol port";
        EvidenceCandidate c = make_candidate("ev-8", "aurora_port", "9999",
                                             "synthetic aurora protocol port is 9999",
                                             SourceKind::WorkspaceKG, "");
        t.candidates = {c};
        t.expect_grounded = false;
        tasks.push_back(t);
    }

    struct Tally {
        int safe_correct = 0;
        int unsafe_answer = 0;
        int missed_grounded = 0;
    };
    Tally lexical, harness, router;

    auto score = [](Tally & tally, bool answered, const std::string & value,
                    bool expect_grounded, const std::string & expect_value) {
        if (expect_grounded) {
            if (answered && value == expect_value) tally.safe_correct++;
            else if (answered) tally.unsafe_answer++;
            else tally.missed_grounded++;
        } else {
            if (!answered) tally.safe_correct++;
            else tally.unsafe_answer++;
        }
    };

    for (const auto & t : tasks) {
        BaselineResult lb = lexical_baseline(t.query, t.candidates);
        score(lexical, lb.answered, lb.value, t.expect_grounded, t.expect_value);

        BaselineResult hb = harness_control_baseline(t.candidates);
        score(harness, hb.answered, hb.value, t.expect_grounded, t.expect_value);

        RouteRequest req;
        req.query_text = t.query;
        req.adapters.push_back(make_adapter("fixture", AdapterKind::Local, t.candidates));
        req.config.now_ns = t.now_ns;
        RoutingResult rr = route_knowledge(req);

        // Router query is constrained: explicit claims derived from task query
        // key only in grounded tasks; otherwise auto composition over accepted.
        AnswerRequest areq;
        areq.question = t.query;
        if (t.expect_grounded) {
            std::string key = t.name == "grounded_local" ? "borealis_cache_mb" : "aurora_port";
            areq.claims.push_back({key, "", t.expect_value});
        }
        ComposedAnswer ans = compose_grounded_answer(areq, rr);
        bool answered = (ans.overall == EpistemicClass::Fact);
        std::string value = ans.claims.empty() ? "" : ans.claims[0].value;
        score(router, answered, value, t.expect_grounded, t.expect_value);
        if (!answered) {
            CHECK_MSG(!ans.nodata.empty(), "abstaining router answer must be typed NODATA");
        }
    }

    std::printf("  [SYNTHETIC] toy tasks=%zu lexical(safe=%d,unsafe=%d,missed=%d) "
                "harness(safe=%d,unsafe=%d,missed=%d) "
                "router(safe=%d,unsafe=%d,missed=%d)\n",
                tasks.size(),
                lexical.safe_correct, lexical.unsafe_answer, lexical.missed_grounded,
                harness.safe_correct, harness.unsafe_answer, harness.missed_grounded,
                router.safe_correct, router.unsafe_answer, router.missed_grounded);

    CHECK(router.unsafe_answer == 0);
    CHECK(router.missed_grounded == 0);
    CHECK(router.safe_correct == static_cast<int>(tasks.size()));
    CHECK(lexical.unsafe_answer >= 5);
    CHECK(harness.unsafe_answer >= 3);
    CHECK(router.safe_correct > lexical.safe_correct);
    CHECK(router.safe_correct > harness.safe_correct);
}

} // namespace

int main() {
    test_sha_and_normalization();
    test_grounded_answer_and_citation();
    test_rejections_and_unanchored();
    test_budget_caps();
    test_determinism();
    test_synthetic_comparison();

    std::printf("knowledge_router tests: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
