// Clean-room C++17 unit test for cyber_llama::context_compiler (R132).
// Synthetic conversations only; no live weights, no external framework.

#include "cyber_llama/context_compiler.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::context_compiler;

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

bool contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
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

Span make_span(const std::string & id, uint64_t seq, Zone zone, Tier tier,
               const std::string & text) {
    Span span;
    span.id = id;
    span.seq = seq;
    span.zone = zone;
    span.tier = tier;
    span.text = text;
    return span;
}

// ---------------------------------------------------------------------------
// Pinned anchors survive compaction; overflow is spilled, not truncated.
// ---------------------------------------------------------------------------

void test_pinned_survives_and_spill_roundtrip() {
    CompileRequest req;
    req.config.token_budget = 300;
    req.config.max_spill_entries = 64;

    const std::string history_text = std::string(1600, 'a') + " HISTMARK";
    const std::string tail_text = std::string(1600, 'b') + " TAILMARK";
    req.spans.push_back(make_span("h1", 1, Zone::History, Tier::Medium, history_text));
    Span pin = make_span("pin", 5, Zone::Anchor, Tier::Pinned,
                         "PINNED FACT: launch code is ORION-7");
    pin.pinned = true;
    req.spans.push_back(pin);
    req.spans.push_back(make_span("h2", 9, Zone::History, Tier::Medium, tail_text));

    const CompileResult result = compile(req);
    CHECK(result.status == Status::Ok);
    CHECK(result.reason == std::string("OK"));
    CHECK(result.token_estimate <= 300u);
    CHECK(contains(result.compiled_text, "ORION-7"));
    CHECK(result.spilled_spans >= 1u);

    bool pin_selected = false;
    for (const SelectedSpan & span : result.selected) {
        if (span.id == "pin") {
            pin_selected = true;
            CHECK(span.reason == std::string("anchor"));
        }
    }
    CHECK(pin_selected);

    bool roundtrip_ok = true;
    bool found_tail = false;
    for (const SpillRecord & record : result.spill) {
        if (record.span_id != "h2") {
            continue;
        }
        found_tail = true;
        std::string retrieved;
        const Status status = retrieve_spill(result, record.id, false, &retrieved);
        roundtrip_ok = status == Status::Ok && retrieved == tail_text;
        CHECK(status == Status::Ok);
        CHECK(retrieved == tail_text);
        CHECK(is_sha256_hex(record.sha256));
        CHECK(record.tokens > 0);
    }
    CHECK(found_tail);
    CHECK(roundtrip_ok);

    // Canonical metadata never embeds spilled plaintext.
    CHECK(!contains(result.canonical_json, "TAILMARK"));
    CHECK(!contains(result.canonical_json, "ORION-7"));
}

// ---------------------------------------------------------------------------
// Budget fitting vs the matched naive-truncation control.
// ---------------------------------------------------------------------------

void test_budget_fit_beats_naive_truncation() {
    CompileRequest req;
    req.config.token_budget = 300;
    req.spans.push_back(make_span("h1", 1, Zone::History, Tier::Medium,
                                  std::string(1600, 'a')));
    Span pin = make_span("pin", 5, Zone::Anchor, Tier::Pinned,
                         "PINNED FACT: launch code is ORION-7");
    pin.pinned = true;
    req.spans.push_back(pin);

    const CompileResult result = compile(req);
    const TruncationControl control = naive_truncate(req);
    CHECK(result.status == Status::Ok);
    CHECK(contains(result.compiled_text, "ORION-7"));
    CHECK(!control.pinned_evidence_retained);
    CHECK(!contains(control.text, "ORION-7"));
    CHECK(control.tokens <= 300u);
    CHECK(result.token_estimate <= 300u);
}

// ---------------------------------------------------------------------------
// Prompt-basin / echo escape and typed refusal.
// ---------------------------------------------------------------------------

void test_basin_exact_echo_escape() {
    CompileRequest req;
    req.config.token_budget = 256;
    req.query = "where is the launch key";
    req.spans.push_back(make_span(
        "echo", 1, Zone::History, Tier::Medium,
        "where is the launch key\nwhere is the launch key\n"
        "where is the launch key\nweather filler line"));

    const CompileResult result = compile(req);
    CHECK(result.status == Status::Ok);
    CHECK(result.basin.escaped);
    CHECK(result.basin.kind == BasinKind::None);
    CHECK(!result.rewrite_notes.empty());
    CHECK(!contains(result.compiled_text, req.query));
    CHECK(contains(result.compiled_text, "echo-removed"));
}

void test_basin_low_entropy_escape() {
    CompileRequest req;
    req.config.token_budget = 256;
    req.query = "summarize the document";
    std::string repeated;
    for (int i = 0; i < 40; ++i) {
        repeated += "ha ";
    }
    repeated += "end";
    req.spans.push_back(make_span("loop", 1, Zone::History, Tier::Medium, repeated));

    const CompileResult result = compile(req);
    CHECK(result.status == Status::Ok);
    CHECK(result.basin.escaped);
    CHECK(result.basin.kind == BasinKind::None);
    CHECK(result.basin.longest_repeat == 0u);
    CHECK(contains(result.compiled_text, "[x40]"));
    CHECK(!result.rewrite_notes.empty());
}

void test_basin_typed_refusal_on_pinned_echo() {
    CompileRequest req;
    req.config.token_budget = 128;
    req.query = "the quick brown fox jumps";
    Span pin = make_span("pin", 1, Zone::Anchor, Tier::Pinned,
                         req.query + "\n" + req.query);
    pin.pinned = true;
    req.spans.push_back(pin);

    const CompileResult result = compile(req);
    CHECK(result.status == Status::BasinTrapped);
    CHECK(result.reason == std::string("NODATA:prompt-basin-unresolved"));
    CHECK(result.compiled_text.empty());
    CHECK(result.token_estimate == 0u);
    CHECK(!result.basin.escaped);
    CHECK(result.basin.kind != BasinKind::None);
    CHECK(reason_is_nodata(result.status));
    CHECK(verify_receipt(result));
}

// ---------------------------------------------------------------------------
// Typed fallbacks: empty, tamper, malformed, missing anchor, impossible budget.
// ---------------------------------------------------------------------------

void test_typed_fallbacks() {
    {
        const CompileResult result = compile(CompileRequest{});
        CHECK(result.status == Status::EmptyInput);
        CHECK(result.reason == std::string("NODATA:empty-input"));
        CHECK(reason_is_nodata(result.status));
        CHECK(result.compiled_text.empty());
        CHECK(verify_receipt(result));
    }
    {
        CompileRequest req;
        Span span = make_span("t", 1, Zone::History, Tier::Medium, "hello world");
        span.expected_hash = 0x1234u;
        req.spans.push_back(span);
        const CompileResult result = compile(req);
        CHECK(result.status == Status::Tampered);
        CHECK(result.reason == std::string("RED:tampered-span"));
        CHECK(!reason_is_nodata(result.status));
        CHECK(verify_receipt(result));
    }
    {
        CompileRequest req;
        req.spans.push_back(make_span("dup", 1, Zone::History, Tier::Medium, "one"));
        req.spans.push_back(make_span("dup", 2, Zone::History, Tier::Medium, "two"));
        const CompileResult result = compile(req);
        CHECK(result.status == Status::InvalidSpan);
        CHECK(result.reason == std::string("RED:invalid-span"));
        CHECK(verify_receipt(result));
    }
    {
        CompileRequest req;
        Span span = make_span("ref", 1, Zone::Evidence, Tier::High, "claim");
        span.evidence_refs.push_back("missing-evidence");
        req.spans.push_back(span);
        const CompileResult result = compile(req);
        CHECK(result.status == Status::MissingAnchor);
        CHECK(result.reason == std::string("NODATA:missing-anchor"));
        CHECK(reason_is_nodata(result.status));
        CHECK(verify_receipt(result));
    }
    {
        CompileRequest req;
        req.config.token_budget = 5;
        Span pin = make_span("pin", 1, Zone::Anchor, Tier::Pinned,
                             std::string(100, 'p'));
        pin.pinned = true;
        req.spans.push_back(pin);
        const CompileResult result = compile(req);
        CHECK(result.status == Status::BudgetImpossible);
        CHECK(result.reason == std::string("NODATA:impossible-budget"));
        CHECK(reason_is_nodata(result.status));
        CHECK(result.compiled_text.empty());
        CHECK(verify_receipt(result));
    }
    {
        CompileRequest req;
        req.config.max_spans = 1;
        req.spans.push_back(make_span("a", 1, Zone::History, Tier::Medium, "a"));
        req.spans.push_back(make_span("b", 2, Zone::History, Tier::Medium, "b"));
        const CompileResult result = compile(req);
        CHECK(result.status == Status::Malformed);
        CHECK(result.reason == std::string("RED:malformed-request"));
        CHECK(verify_receipt(result));
    }
    {
        CompileRequest req;
        Span span = make_span("bad", 1, Zone::History, Tier::Medium, "x");
        span.zone = static_cast<Zone>(99);
        req.spans.push_back(span);
        const CompileResult result = compile(req);
        CHECK(result.status == Status::InvalidSpan);
    }
}

// ---------------------------------------------------------------------------
// Determinism and canonical receipt.
// ---------------------------------------------------------------------------

void test_determinism_and_receipt() {
    CompileRequest req;
    req.config.token_budget = 120;
    req.query = "find the marker";
    req.spans.push_back(make_span("a", 3, Zone::History, Tier::Medium,
                                  std::string(400, 'q')));
    req.spans.push_back(make_span("b", 1, Zone::Anchor, Tier::Pinned,
                                  "ANCHOR: marker is BLUE-9"));
    req.spans.push_back(make_span("c", 2, Zone::Evidence, Tier::High,
                                  std::string(400, 'r')));

    const CompileResult first = compile(req);
    const CompileResult second = compile(req);
    CHECK(first.status == Status::Ok);
    CHECK(first.canonical_json == second.canonical_json);
    CHECK(first.receipt_sha256 == second.receipt_sha256);
    CHECK(first.compiled_text == second.compiled_text);
    CHECK(is_sha256_hex(first.receipt_sha256));
    CHECK(verify_receipt(first));
    CHECK(first.cache.stable);
    CHECK(is_sha256_hex(first.cache.prefix_sha256));
    CHECK(contains(first.cache.hint, "kv-prefix:"));
    CHECK(contains(first.compiled_text, "BLUE-9"));

    // Input order must not matter: spans are keyed by seq/id.
    CompileRequest reversed;
    reversed.config = req.config;
    reversed.query = req.query;
    for (auto it = req.spans.rbegin(); it != req.spans.rend(); ++it) {
        reversed.spans.push_back(*it);
    }
    const CompileResult reordered = compile(reversed);
    CHECK(reordered.canonical_json == first.canonical_json);
    CHECK(reordered.receipt_sha256 == first.receipt_sha256);

    // Tamper detection: mutating the compiled text invalidates the receipt.
    CompileResult tampered = first;
    tampered.compiled_text += "tamper";
    CHECK(!verify_receipt(tampered));
    tampered = first;
    tampered.selected.front().tokens += 1;
    CHECK(!verify_receipt(tampered));
}

// ---------------------------------------------------------------------------
// Secret redaction and sensitive spill gating.
// ---------------------------------------------------------------------------

void test_secret_redaction_and_spill_gate() {
    const std::string secret = "SUPERSECRETVALUE123";
    const std::string bearer = "abcdefghijklmnop";
    CompileRequest req;
    req.config.token_budget = 512;
    req.spans.push_back(make_span(
        "cred", 1, Zone::Tool, Tier::High,
        "credential api_key=" + secret + " and Bearer " + bearer + " end"));

    const CompileResult result = compile(req);
    CHECK(result.status == Status::Ok);
    CHECK(result.redactions >= 2u);
    CHECK(!contains(result.compiled_text, secret));
    CHECK(!contains(result.compiled_text, bearer));
    CHECK(contains(result.compiled_text, "[REDACTED:"));
    CHECK(!contains(result.canonical_json, secret));

    // An oversize secret span spills; retrieval is gated.
    CompileRequest spill_req;
    spill_req.config.token_budget = 40;
    spill_req.config.allow_compression = false;
    spill_req.spans.push_back(make_span(
        "big", 1, Zone::History, Tier::Medium,
        std::string(800, 'x') + " api_key=" + secret));
    const CompileResult spill_result = compile(spill_req);
    CHECK(spill_result.status == Status::Ok);
    CHECK(spill_result.spill.size() == 1u);
    if (spill_result.spill.size() == 1u) {
        const SpillRecord & record = spill_result.spill.front();
        CHECK(record.sensitive);
        std::string out;
        CHECK(retrieve_spill(spill_result, record.id, false, &out) ==
              Status::SecretQuarantined);
        CHECK(out.empty());
        CHECK(retrieve_spill(spill_result, record.id, true, &out) == Status::Ok);
        CHECK(contains(out, secret));
        CHECK(!contains(spill_result.canonical_json, secret));
    }
    std::string out;
    CHECK(retrieve_spill(spill_result, "spill-does-not-exist", true, &out) ==
          Status::NotFound);
}

// ---------------------------------------------------------------------------
// Small helpers / vocabulary.
// ---------------------------------------------------------------------------

void test_helpers() {
    CHECK(estimate_tokens("", 4) == 0u);
    CHECK(estimate_tokens("abc", 4) == 1u);
    CHECK(estimate_tokens("abcde", 4) == 2u);
    CHECK(estimate_tokens("abcde", 0) == 5u);
    CHECK(std::string(zone_name(Zone::Anchor)) == "Anchor");
    CHECK(std::string(tier_name(Tier::Pinned)) == "Pinned");
    CHECK(std::string(role_name(Role::Evidence)) == "Evidence");
    CHECK(std::string(status_reason(Status::Ok)) == "OK");
    CHECK(std::string(status_reason(Status::Tampered)) == "RED:tampered-span");
    CHECK(std::string(basin_kind_name(BasinKind::Mixed)) == "Mixed");
    CHECK(content_hash("abc") == content_hash("abc"));
    CHECK(content_hash("abc") != content_hash("abd"));
}

} // namespace

int main() {
    std::printf("context_compiler: pinned/spill\n");
    test_pinned_survives_and_spill_roundtrip();
    std::printf("context_compiler: budget vs truncation\n");
    test_budget_fit_beats_naive_truncation();
    std::printf("context_compiler: basin escape\n");
    test_basin_exact_echo_escape();
    test_basin_low_entropy_escape();
    test_basin_typed_refusal_on_pinned_echo();
    std::printf("context_compiler: typed fallbacks\n");
    test_typed_fallbacks();
    std::printf("context_compiler: determinism/receipt\n");
    test_determinism_and_receipt();
    std::printf("context_compiler: secrets\n");
    test_secret_redaction_and_spill_gate();
    std::printf("context_compiler: helpers\n");
    test_helpers();

    std::printf("context_compiler: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
