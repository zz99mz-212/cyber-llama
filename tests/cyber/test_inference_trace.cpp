// Standalone C++17 unit test for cyber_llama::inference_trace (R157).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURE ONLY: every event, metric, payload and digest below is
// generated deterministically from indices and strings. This is NOT a live
// model run, NOT a benchmark and NOT evidence of production model quality.
// It exercises capture/replay equality, nested spans and clock invariants,
// redaction, bounded ring/spill behaviour, chain tamper/truncation/ordering
// rejection, determinism, query filtering and the matched no-trace control.
//
// Classical CPU prototype only: no quantum algorithm or speedup.

#include "cyber_llama/inference_trace.hpp"

#include <algorithm>
#include <chrono>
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

using namespace cyber_llama::inference_trace;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (const char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

Metrics make_metrics(uint32_t hop) {
    Metrics m;
    m.present = true;
    m.entropy = 0.5 + 0.01 * static_cast<double>(hop);
    m.top1_logit = 2.0 - 0.1 * static_cast<double>(hop);
    m.top1_prob = 0.75 - 0.01 * static_cast<double>(hop);
    m.margin = 1.5 + 0.05 * static_cast<double>(hop);
    m.token = 100u + hop;
    return m;
}

std::vector<std::string> split_lines(const std::string & jsonl) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < jsonl.size()) {
        const size_t nl = jsonl.find('\n', start);
        if (nl == std::string::npos) {
            lines.push_back(jsonl.substr(start));
            break;
        }
        lines.push_back(jsonl.substr(start, nl - start));
        start = nl + 1;
    }
    return lines;
}

std::string join_lines(const std::vector<std::string> & lines) {
    std::string out;
    for (const auto & line : lines) {
        out += line;
        out.push_back('\n');
    }
    return out;
}

// Re-seals a (possibly forged) event sequence so the hash chain is internally
// valid again. Used to show that semantic invariants still reject rewrites.
std::string rechain(const std::vector<TraceEvent> & events) {
    std::string out;
    std::string prev(64, '0');
    for (const TraceEvent & original : events) {
        TraceEvent e = original;
        e.prev_sha256 = prev;
        e.event_sha256 = event_sha256(e);
        prev = e.event_sha256;
        out += canonical_event_json(e);
        out.push_back('\n');
    }
    return out;
}

// Deterministic synthetic multi-hop trace with nested hop spans.
struct Captured {
    std::string jsonl;
    TraceSeal seal;
    std::vector<TraceEvent> events;
    uint64_t head = 0;
};

Captured capture(uint64_t trace_id, uint32_t hops = 4, bool redact = false,
                 RecorderConfig config = RecorderConfig()) {
    config.redact_payloads = redact;
    Recorder rec(trace_id, config);

    Captured out;
    const SpanOpenResult root = rec.open_span(0, "request");
    CHECK(root.result.ok());
    CHECK(root.span == 1);

    CHECK(rec.request(root.span, "prompt", "hello synthetic world").ok());
    for (uint32_t hop = 0; hop < hops; ++hop) {
        const Metrics m = make_metrics(hop);
        CHECK(rec.hop_start(root.span, hop, m).ok());

        const SpanOpenResult child = rec.open_span(root.span, "hop");
        CHECK(child.result.ok());
        CHECK(child.span == root.span + hop + 1);

        CHECK(rec.logits_metrics(child.span, hop, m).ok());
        CHECK(rec.tool_evidence(child.span, "tool", "evidence-for-hop").ok());
        CHECK(rec.steering_decision(child.span, "steer", "tighten").ok());
        CHECK(rec.verifier_judge(child.span, "verify", "agree").ok());
        CHECK(rec.close_span(child.span).ok());
        CHECK(rec.hop_end(root.span, hop, m).ok());
    }
    CHECK(rec.halt_decision(root.span, "halt", "max-hops").ok());
    CHECK(rec.scheduler_decision(root.span, "sched", "serial").ok());
    CHECK(rec.final(root.span, "answer", "42").ok());
    CHECK(rec.close_span(root.span).ok());

    out.events = rec.snapshot();
    out.jsonl = rec.export_jsonl();
    out.seal = rec.seal();
    out.head = rec.event_count();
    return out;
}

// ---------------------------------------------------------------------------

void test_sha256_vectors() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // One million 'a' crosses many 64-byte blocks.
    std::string mega(1000000, 'a');
    CHECK(sha256_hex(mega) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

void test_capture_replay_equality() {
    const Captured cap = capture(7);
    CHECK(!cap.events.empty());
    CHECK(is_hex64(cap.seal.head_sha256));
    CHECK(is_hex64(cap.seal.seal_sha256));
    CHECK(verify_seal(cap.seal));
    CHECK(cap.seal.events == cap.events.size());
    CHECK(cap.seal.spans == 5); // root + 4 hop spans
    CHECK(cap.seal.open_spans == 0);

    const ReplayReport report = replay_verify(cap.jsonl, &cap.seal);
    CHECK_MSG(report.status == TraceStatus::Ok, report.reason);
    CHECK(report.seal_checked);
    CHECK(report.seal_matches);
    CHECK(report.events_verified == cap.events.size());
    CHECK(report.spans == 5);
    CHECK(report.head_sha256 == cap.seal.head_sha256);
    CHECK(report.last_seq + 1 == cap.events.size());

    // Parsed events reproduce the exact canonical sequence and digests.
    const ParsedTrace parsed = parse_jsonl(cap.jsonl);
    CHECK(parsed.status == TraceStatus::Ok);
    CHECK(parsed.events.size() == cap.events.size());
    for (size_t i = 0; i < parsed.events.size(); ++i) {
        CHECK(canonical_event_json(parsed.events[i]) ==
              canonical_event_json(cap.events[i]));
        CHECK(parsed.events[i].event_sha256 == cap.events[i].event_sha256);
        CHECK(verify_event_sha256(parsed.events[i]));
    }

    // Without a seal a valid trace still verifies (seal not checked).
    const ReplayReport unsealed = replay_verify(cap.jsonl, nullptr);
    CHECK(unsealed.status == TraceStatus::Ok);
    CHECK(!unsealed.seal_checked);

    // Empty trace is typed absence unless an empty seal is supplied.
    const ReplayReport empty = replay_verify("", nullptr);
    CHECK(empty.status == TraceStatus::NoData);
    CHECK(empty.reason == "NODATA:empty-trace");

    Recorder bare(9);
    const ReplayReport empty_sealed = replay_verify("", bare.seal());
    CHECK(empty_sealed.status == TraceStatus::Ok);
    CHECK(empty_sealed.seal_matches);
    CHECK(empty_sealed.head_sha256 == std::string(64, '0'));
}

void test_nested_spans_and_clock() {
    Recorder rec(11);
    const SpanOpenResult root = rec.open_span(0, "root");
    CHECK(root.result.ok() && root.span == 1);
    const SpanOpenResult child = rec.open_span(root.span, "child");
    CHECK(child.result.ok() && child.span == 2);
    const SpanOpenResult grand = rec.open_span(child.span, "grand");
    CHECK(grand.result.ok() && grand.span == 3);
    CHECK(rec.record(EventKind::LogitsMetrics, grand.span, "deep", make_metrics(2)).ok());
    CHECK(rec.close_span(grand.span).ok());
    CHECK(rec.close_span(child.span).ok());
    CHECK(rec.close_span(root.span).ok());

    // Parent/child ids and monotonic seq/clock.
    const std::vector<TraceEvent> events = rec.snapshot();
    CHECK(events.size() == 7); // begin*3, metric, end*3
    CHECK(events[0].kind == EventKind::SpanBegin && events[0].parent == 0);
    CHECK(events[1].kind == EventKind::SpanBegin && events[1].parent == 1);
    CHECK(events[2].kind == EventKind::SpanBegin && events[2].parent == 2);
    CHECK(events[3].span == 3 && events[3].parent == 2);
    for (size_t i = 0; i < events.size(); ++i) {
        CHECK(events[i].seq == i);
        if (i > 0) CHECK(events[i].clock > events[i - 1].clock);
    }
    CHECK(replay_verify(rec.export_jsonl(), rec.seal()).status == TraceStatus::Ok);

    // Strictly nested: wrong parent, out-of-order close, event on closed span.
    Recorder bad(12);
    const SpanOpenResult r = bad.open_span(0, "r");
    const SpanOpenResult c = bad.open_span(r.span, "c");
    const SpanOpenResult wrong = bad.open_span(0, "sibling");
    CHECK(wrong.result.status == TraceStatus::Rejected);
    CHECK(wrong.result.reason == "RED:span-order");
    CHECK(wrong.span == 0);
    CHECK(bad.close_span(r.span).reason == "RED:span-order");
    CHECK(bad.close_span(c.span).ok());
    CHECK(bad.record(EventKind::Final, c.span, "late").reason == "RED:span-not-open");
    CHECK(bad.record(EventKind::Final, 99, "unknown").reason == "RED:span-not-open");
    CHECK(bad.close_span(r.span).ok());

    // Reserved lifecycle kinds cannot be injected through record().
    Recorder reserved(13);
    const SpanOpenResult rr = reserved.open_span(0, "r");
    CHECK(reserved.record(EventKind::SpanBegin, rr.span, "x").reason == "RED:reserved-kind");
    CHECK(reserved.record(EventKind::SpanEnd, rr.span, "x").reason == "RED:reserved-kind");

    // Invalid hop is rejected, the maximum hop is accepted.
    Recorder hops(14);
    const SpanOpenResult hr = hops.open_span(0, "r");
    CHECK(hops.hop_start(hr.span, kMaxHop + 1u).reason == "RED:invalid-hop");
    CHECK(hops.hop_start(hr.span, kMaxHop).ok());

    // Config clock step drives the logical clock; 0 is clamped to 1.
    RecorderConfig stepped_cfg;
    stepped_cfg.clock_step = 5;
    Recorder stepped(15, stepped_cfg);
    const SpanOpenResult sr = stepped.open_span(0, "r");
    CHECK(stepped.final(sr.span, "f", "done").ok());
    const std::vector<TraceEvent> se = stepped.snapshot();
    CHECK(se.size() == 2);
    CHECK(se[0].clock == 5 && se[1].clock == 10);
    CHECK(stepped.config().clock_step == 5);

    RecorderConfig zero_cfg;
    zero_cfg.clock_step = 0;
    Recorder zero(16, zero_cfg);
    CHECK(zero.config().clock_step == 1);
}

void test_typed_absences_and_bounds() {
    RecorderConfig cfg;
    cfg.max_payload_bytes = 16;
    cfg.max_events = 6;
    Recorder rec(21, cfg);
    const SpanOpenResult root = rec.open_span(0, "r");
    CHECK(root.result.ok());

    // Oversize payload and label.
    CHECK(rec.request(root.span, "p", std::string(32, 'x')).reason == "RED:oversize");
    CHECK(rec.request(root.span, std::string(32, 'l'), "ok").reason == "RED:oversize");
    CHECK(rec.request(root.span, "p", std::string(16, 'x')).ok());

    // Non-finite / out-of-range metrics are typed NODATA, never clamped silently.
    Metrics nan_metric = make_metrics(0);
    nan_metric.entropy = kNaN;
    CHECK(rec.logits_metrics(root.span, 0, nan_metric).reason == "NODATA:non-finite-metric");
    Metrics inf_metric = make_metrics(0);
    inf_metric.top1_logit = kInf;
    CHECK(rec.logits_metrics(root.span, 0, inf_metric).reason == "NODATA:non-finite-metric");
    Metrics prob_metric = make_metrics(0);
    prob_metric.top1_prob = 1.5;
    CHECK(rec.logits_metrics(root.span, 0, prob_metric).reason == "NODATA:metric-out-of-range");
    Metrics margin_metric = make_metrics(0);
    margin_metric.margin = -0.5;
    CHECK(rec.logits_metrics(root.span, 0, margin_metric).reason ==
          "NODATA:metric-out-of-range");

    // Event budget: 2 accepted so far (span_begin + request), 4 remain.
    for (int i = 0; i < 4; ++i) {
        CHECK(rec.request(root.span, "fill", "y").ok());
    }
    CHECK(rec.request(root.span, "over", "y").reason == "NODATA:event-limit");

    // Absent metrics serialize as typed absence, not fabricated zeros.
    Recorder plain(22);
    const SpanOpenResult pr = plain.open_span(0, "r");
    CHECK(plain.hop_start(pr.span, 0).ok());
    const std::vector<TraceEvent> pe = plain.snapshot();
    CHECK(pe.size() == 2);
    CHECK(!pe[1].metrics.present);
    CHECK(contains(canonical_event_json(pe[1]), "\"m\":false"));
    CHECK(!contains(canonical_event_json(pe[1]), "entropy"));
}

void test_redaction() {
    const std::string secret = "sk-live-synthetic-secret-value";
    RecorderConfig cfg;
    cfg.redact_payloads = true;
    Recorder rec(31, cfg);
    const SpanOpenResult root = rec.open_span(0, "r");
    CHECK(rec.request(root.span, "prompt", secret).ok());
    CHECK(rec.tool_evidence(root.span, "tool", secret).ok());
    CHECK(rec.close_span(root.span).ok());

    const std::string jsonl = rec.export_jsonl();
    CHECK(!contains(jsonl, secret));
    CHECK(!contains(jsonl, "synthetic-secret"));
    CHECK(contains(jsonl, "[REDACTED:len="));
    const ReplayReport report = replay_verify(jsonl, rec.seal());
    CHECK_MSG(report.status == TraceStatus::Ok, report.reason);

    // Deterministic, non-reversible and length-revealing.
    CHECK(redact_secret(secret) == redact_secret(secret));
    CHECK(redact_secret(secret) != redact_secret(secret + "!"));
    CHECK(contains(redact_secret(secret),
                   "len=" + std::to_string(secret.size())));

    // Without redaction the same payload is visible and the chain differs.
    Recorder raw(31);
    const SpanOpenResult rr = raw.open_span(0, "r");
    CHECK(raw.request(rr.span, "prompt", secret).ok());
    CHECK(raw.close_span(rr.span).ok());
    CHECK(contains(raw.export_jsonl(), secret));
    CHECK(raw.head_sha256() != rec.head_sha256());

    // Redaction happens before the size check: the stored form is the short
    // redaction token, so a long secret fits a small storage bound.
    RecorderConfig tiny;
    tiny.redact_payloads = true;
    tiny.max_payload_bytes = 64;
    Recorder red(32, tiny);
    const SpanOpenResult tr = red.open_span(0, "r");
    const std::string long_secret(200, 's');
    CHECK(red.request(tr.span, "p", long_secret).ok());
    CHECK(!contains(red.export_jsonl(), long_secret));
    CHECK(redact_secret(long_secret).size() <= 64);

    // Without redaction the same payload is rejected as oversize.
    RecorderConfig tight;
    tight.max_payload_bytes = 64;
    Recorder tight_rec(33, tight);
    const SpanOpenResult tr2 = tight_rec.open_span(0, "r");
    CHECK(tight_rec.request(tr2.span, "p", long_secret).reason == "RED:oversize");
}

void test_bounded_ring_spill() {
    RecorderConfig cfg;
    cfg.ring_capacity = 8;
    cfg.spill_capacity = 64;
    Recorder rec(41, cfg);
    const SpanOpenResult root = rec.open_span(0, "r");
    CHECK(root.result.ok());
    constexpr uint64_t kEvents = 40;
    for (uint64_t i = 0; i < kEvents; ++i) {
        CHECK(rec.request(root.span, "e", "payload").ok());
    }
    CHECK(rec.close_span(root.span).ok());
    // 1 span_begin + 40 requests + 1 span_end = 42 events; ring 8, spill 34.
    CHECK(rec.event_count() == kEvents + 2);
    CHECK(rec.dropped_count() == 0);
    CHECK(rec.buffered_count() == kEvents + 2);

    const ExportResult export_all = rec.export_trace();
    CHECK_MSG(export_all.result.ok(), export_all.result.reason);
    CHECK(export_all.dropped == 0);
    const std::vector<std::string> lines = split_lines(export_all.jsonl);
    CHECK(lines.size() == kEvents + 2);
    // No loss and still in order: first buffered event is seq 0.
    CHECK(parse_jsonl(export_all.jsonl).events.front().seq == 0);
    CHECK(replay_verify(export_all.jsonl, &export_all.seal).status == TraceStatus::Ok);

    // Overflow the bounded spill: events are dropped and reported, never hidden.
    RecorderConfig small;
    small.ring_capacity = 4;
    small.spill_capacity = 4;
    Recorder rec2(42, small);
    const SpanOpenResult r2 = rec2.open_span(0, "r");
    for (int i = 0; i < 20; ++i) {
        CHECK(rec2.request(r2.span, "e", "p").ok());
    }
    CHECK(rec2.event_count() == 21);
    CHECK(rec2.dropped_count() == 13);
    CHECK(rec2.buffered_count() == 8);
    const ExportResult export_dropped = rec2.export_trace();
    CHECK(export_dropped.result.status == TraceStatus::NoData);
    CHECK(export_dropped.result.reason == "NODATA:spill-overflow");
    CHECK(export_dropped.dropped == 13);
    CHECK(split_lines(export_dropped.jsonl).size() == 8);
    CHECK(export_dropped.seal.events == 21); // seal is honest about the loss
    const ReplayReport dropped_report = replay_verify(export_dropped.jsonl, &export_dropped.seal);
    CHECK(dropped_report.status == TraceStatus::Rejected);
}

void test_chain_tamper_truncation_order() {
    const Captured cap = capture(51, 3);
    CHECK(replay_verify(cap.jsonl, &cap.seal).status == TraceStatus::Ok);
    const std::vector<std::string> lines = split_lines(cap.jsonl);
    CHECK(lines.size() > 6);

    // 1. Payload tamper (valid JSON, changed content) -> chain tamper.
    {
        std::vector<std::string> t = lines;
        const std::string needle = "\"label\":\"hop\"";
        const size_t pos = t[3].find(needle);
        CHECK(pos != std::string::npos);
        t[3].replace(pos, needle.size(), "\"label\":\"hopx\"");
        const ReplayReport r = replay_verify(join_lines(t), &cap.seal);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:chain-tamper");
    }

    // 2. Digest tamper -> chain tamper (own digest no longer recomputes).
    {
        std::vector<std::string> t = lines;
        const std::string needle = "\"sha\":\"";
        const size_t pos = t[2].find(needle);
        CHECK(pos != std::string::npos);
        const size_t hex = pos + needle.size();
        t[2][hex] = t[2][hex] == '0' ? '1' : '0';
        const ReplayReport r = replay_verify(join_lines(t), &cap.seal);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:chain-tamper");
    }

    // 3. Removed middle line -> sequence gap.
    {
        std::vector<std::string> t = lines;
        t.erase(t.begin() + 3);
        const ReplayReport r = replay_verify(join_lines(t), &cap.seal);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:out-of-order");
    }

    // 4. Swapped lines -> sequence disorder.
    {
        std::vector<std::string> t = lines;
        std::swap(t[2], t[3]);
        const ReplayReport r = replay_verify(join_lines(t), &cap.seal);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:out-of-order");
    }

    // 5. Tail truncation over a valid complete prefix: invisible to the bare
    //    chain, caught by the seal.
    {
        Recorder two(52);
        for (int k = 0; k < 2; ++k) {
            const SpanOpenResult r = two.open_span(0, "root");
            CHECK(r.result.ok());
            CHECK(two.final(r.span, "f", "done").ok());
            CHECK(two.close_span(r.span).ok());
        }
        const std::string full = two.export_jsonl();
        const TraceSeal seal = two.seal();
        CHECK(replay_verify(full, seal).status == TraceStatus::Ok);
        std::vector<std::string> t = split_lines(full);
        CHECK(t.size() == 6); // 2 * (span_begin, final, span_end)
        t.resize(3);          // keep only the first complete root span
        const std::string truncated = join_lines(t);
        const ReplayReport bare = replay_verify(truncated, nullptr);
        CHECK_MSG(bare.status == TraceStatus::Ok, bare.reason); // documented limit
        const ReplayReport sealed = replay_verify(truncated, seal);
        CHECK(sealed.status == TraceStatus::Rejected);
        CHECK(sealed.reason == "RED:truncated");
    }

    // 6. Tampered seal (head flipped) -> seal tamper.
    {
        TraceSeal bad = cap.seal;
        bad.head_sha256[0] = bad.head_sha256[0] == '0' ? '1' : '0';
        CHECK(!verify_seal(bad));
        const ReplayReport r = replay_verify(cap.jsonl, &bad);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:seal-tamper");
    }

    // 7. Malformed / empty line -> malformed line.
    {
        const ReplayReport r = replay_verify(cap.jsonl + "not-json\n", &cap.seal);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:malformed-line");
        const ReplayReport r2 = replay_verify("\n" + cap.jsonl, &cap.seal);
        CHECK(r2.status == TraceStatus::Rejected);
        CHECK(r2.reason == "RED:malformed-line");
    }

    // 8. Unbalanced span (missing span_end) -> span unclosed.
    {
        std::vector<std::string> t = lines;
        t.pop_back(); // last line closes the root span
        const ReplayReport r = replay_verify(join_lines(t), nullptr);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:span-unclosed");
    }
}

void test_query_filter() {
    const Captured cap = capture(61, 4);
    Recorder rec(61);
    // Rebuild the same trace in a recorder to query live buffers.
    const SpanOpenResult root = rec.open_span(0, "request");
    CHECK(rec.request(root.span, "prompt", "hello synthetic world").ok());
    for (uint32_t hop = 0; hop < 4; ++hop) {
        const Metrics m = make_metrics(hop);
        CHECK(rec.hop_start(root.span, hop, m).ok());
        const SpanOpenResult child = rec.open_span(root.span, "hop");
        CHECK(rec.logits_metrics(child.span, hop, m).ok());
        CHECK(rec.tool_evidence(child.span, "tool", "evidence-for-hop").ok());
        CHECK(rec.steering_decision(child.span, "steer", "tighten").ok());
        CHECK(rec.verifier_judge(child.span, "verify", "agree").ok());
        CHECK(rec.close_span(child.span).ok());
        CHECK(rec.hop_end(root.span, hop, m).ok());
    }
    CHECK(rec.halt_decision(root.span, "halt", "max-hops").ok());
    CHECK(rec.scheduler_decision(root.span, "sched", "serial").ok());
    CHECK(rec.final(root.span, "answer", "42").ok());
    CHECK(rec.close_span(root.span).ok());
    CHECK(rec.export_jsonl() == cap.jsonl);

    SpanQuery by_root;
    by_root.match_span = true;
    by_root.span = root.span;
    const std::vector<TraceEvent> root_events = rec.query(by_root);
    CHECK(!root_events.empty());
    for (const auto & e : root_events) CHECK(e.span == root.span);

    SpanQuery with_desc = by_root;
    with_desc.include_descendants = true;
    CHECK(rec.query(with_desc).size() == cap.events.size());

    SpanQuery hops_only;
    hops_only.match_kind = true;
    hops_only.kind = EventKind::HopStart;
    CHECK(rec.query(hops_only).size() == 4);

    SpanQuery limited = by_root;
    limited.limit = 3;
    CHECK(rec.query(limited).size() == 3);

    SpanQuery clock_window;
    clock_window.min_clock_set = true;
    clock_window.min_clock = cap.events[5].clock;
    clock_window.max_clock_set = true;
    clock_window.max_clock = cap.events[9].clock;
    const std::vector<TraceEvent> window = rec.query(clock_window);
    CHECK(!window.empty());
    for (const auto & e : window) {
        CHECK(e.clock >= cap.events[5].clock && e.clock <= cap.events[9].clock);
    }

    SpanQuery other_trace;
    other_trace.match_trace = true;
    other_trace.trace = 999;
    CHECK(rec.query(other_trace).empty());
}

void test_semantic_forgery() {
    const Captured cap = capture(91, 2);
    const ParsedTrace parsed = parse_jsonl(cap.jsonl);
    CHECK(parsed.status == TraceStatus::Ok);

    // A full re-chain defeats the unkeyed hash chain, but semantic invariants
    // still reject impossible parent/trace/metric fields.
    {
        std::vector<TraceEvent> forged = parsed.events;
        size_t idx = 0;
        while (idx < forged.size() &&
               (forged[idx].kind == EventKind::SpanBegin ||
                forged[idx].kind == EventKind::SpanEnd)) {
            ++idx;
        }
        CHECK(idx < forged.size());
        forged[idx].parent = 999;
        const ReplayReport r = replay_verify(rechain(forged), nullptr);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:invalid-parent");
    }
    {
        std::vector<TraceEvent> forged = parsed.events;
        forged[3].trace = 12345;
        const ReplayReport r = replay_verify(rechain(forged), nullptr);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:invalid-trace");
    }
    {
        std::vector<TraceEvent> forged = parsed.events;
        size_t idx = 0;
        while (idx < forged.size() && !forged[idx].metrics.present) ++idx;
        CHECK(idx < forged.size());
        forged[idx].metrics.top1_prob = 2.0;
        const ReplayReport r = replay_verify(rechain(forged), nullptr);
        CHECK(r.status == TraceStatus::Rejected);
        CHECK(r.reason == "RED:invalid-metric");
    }
}

void test_determinism() {
    const Captured a = capture(71, 5);
    const Captured b = capture(71, 5);
    CHECK(a.jsonl == b.jsonl);
    CHECK(a.seal.seal_sha256 == b.seal.seal_sha256);
    CHECK(a.seal.head_sha256 == b.seal.head_sha256);
    for (size_t i = 0; i < a.events.size(); ++i) {
        CHECK(a.events[i].event_sha256 == b.events[i].event_sha256);
    }
    // A different trace id or hop metric changes the chain.
    const Captured c = capture(72, 5);
    CHECK(c.jsonl != a.jsonl);
    CHECK(c.seal.head_sha256 != a.seal.head_sha256);

    // Redacted capture is deterministic too, and replays equal.
    const Captured r1 = capture(73, 3, true);
    const Captured r2 = capture(73, 3, true);
    CHECK(r1.jsonl == r2.jsonl);
    CHECK(replay_verify(r1.jsonl, &r1.seal).status == TraceStatus::Ok);
}

void test_no_trace_control_overhead() {
    constexpr int kOps = 20000;
    RecorderConfig off_cfg;
    off_cfg.enabled = false;
    Recorder off(81, off_cfg);

    RecorderConfig on_cfg;
    on_cfg.ring_capacity = static_cast<size_t>(kOps) + 16;
    on_cfg.spill_capacity = 0;
    Recorder on(81, on_cfg);
    const SpanOpenResult root = on.open_span(0, "r");
    CHECK(root.result.ok());

    const Metrics m = make_metrics(1);

    const auto t_off0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kOps; ++i) {
        CHECK(off.record(EventKind::LogitsMetrics, 1, "off", m).ok());
    }
    const auto t_off1 = std::chrono::steady_clock::now();

    const auto t_on0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kOps; ++i) {
        CHECK(on.logits_metrics(root.span, 1, m).ok());
    }
    const auto t_on1 = std::chrono::steady_clock::now();

    const double off_us =
        std::chrono::duration<double, std::micro>(t_off1 - t_off0).count() / kOps;
    const double on_us =
        std::chrono::duration<double, std::micro>(t_on1 - t_on0).count() / kOps;
    std::printf("  [timing] no-trace control: %.4f us/op; traced: %.4f us/op\n",
                off_us, on_us);

    // Matched control: disabled recording keeps no state and costs a call.
    CHECK(off.event_count() == 0);
    CHECK(off.export_jsonl().empty());
    CHECK(off.seal().events == 0);
    CHECK(on.event_count() == static_cast<uint64_t>(kOps) + 1);

    // Loose sanity bounds, not a benchmark receipt.
    CHECK(off_us < 2.0);
    CHECK(on_us < 100.0);
    CHECK(off_us < on_us);
}

} // namespace

int main() {
    test_sha256_vectors();
    test_capture_replay_equality();
    test_nested_spans_and_clock();
    test_typed_absences_and_bounds();
    test_redaction();
    test_bounded_ring_spill();
    test_chain_tamper_truncation_order();
    test_semantic_forgery();
    test_query_filter();
    test_determinism();
    test_no_trace_control_overhead();

    std::printf("inference_trace: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
