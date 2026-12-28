// Clean-room C++17 unit tests for cyber_llama::reasoning_protocol.
// No external framework; links only the C++ standard library.

#include "cyber_llama/reasoning_protocol.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::reasoning_protocol;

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
#define CHECK_EQ(a, b) \
    g_tr.check((a) == (b), #a " == " #b, __FILE__, __LINE__)

const std::string kSession = "sess-1";
const std::string kModel = "server.model";
const std::string kVerifier = "server.verifier";
const std::string kJudge = "client.judge";
const std::string kTool = "server.tool";
const std::string kQuote = "Gallium melts at 29.76 C.";
const std::string kUri = "tool://local_kb/gallium";

Request make_request() {
    Request r;
    r.session_id = kSession;
    r.task = "What is the melting point of gallium?";
    r.budget.max_tokens = 500;
    r.budget.max_evidence_requests = 4;
    r.budget.max_frames = 32;
    r.allowed_tools = {"local_kb"};
    r.allow_web = false;
    r.hop_limits.max_hops = 2;
    r.hop_limits.max_claims = 4;
    r.hop_limits.max_citations = 4;
    r.verifier_policy.require_independent_judge = true;
    r.verifier_policy.require_distinct_verifier = true;
    r.timeout_ticks = 100;
    return r;
}

Event make_event(uint64_t seq, uint64_t tick, EventPayload payload,
                 const std::string & session = kSession) {
    Event e;
    e.protocol_version = kProtocolVersion;
    e.session_id = session;
    e.seq = seq;
    e.tick = tick;
    e.payload = std::move(payload);
    return e;
}

Event hop_start(uint64_t seq = 0, uint64_t tick = 0) {
    return make_event(seq, tick, HopStart{0, kModel, 100});
}

Event synthetic_evidence_request(uint64_t seq, uint64_t tick,
                                 const std::string & req_id,
                                 const std::string & tool = "local_kb") {
    return make_event(seq, tick,
                      EvidenceRequest{0, kModel, req_id, "tool", tool,
                                      "gallium melting point", 1});
}

Event synthetic_evidence_response(uint64_t seq, uint64_t tick,
                                  const std::string & req_id,
                                  const std::string & ev_id,
                                  const std::string & uri = kUri,
                                  const std::string & quote = kQuote) {
    return make_event(seq, tick,
                      EvidenceResponse{0, kTool, req_id, ev_id, uri, "a-1",
                                       quote, tick});
}

Event synthetic_claim(uint64_t seq, uint64_t tick,
                      const std::string & claim_id = "c-1",
                      const std::vector<std::string> & evidence_ids = {"ev-1"}) {
    return make_event(seq, tick,
                      Claim{0, kModel, claim_id,
                            "Gallium melts at about 29.76 C.", evidence_ids});
}

Event synthetic_verification(uint64_t seq, uint64_t tick,
                             const std::string & claim_id = "c-1",
                             const std::string & verdict = "supports",
                             const std::vector<std::string> & evidence_ids = {
                                 "ev-1"},
                             const std::string & producer = kModel,
                             const std::string & verifier = kVerifier,
                             const std::string & judge = kJudge) {
    return make_event(seq, tick,
                      Verification{claim_id, producer, verifier, judge,
                                   verdict, evidence_ids, "quote matches"});
}

Event synthetic_citation(uint64_t seq, uint64_t tick,
                         const std::string & citation_id = "cit-1",
                         const std::string & claim_id = "c-1",
                         const std::string & evidence_id = "ev-1",
                         const std::string & uri = kUri,
                         const std::string & qsha = quote_sha256_hex(kQuote)) {
    return make_event(seq, tick,
                      Citation{citation_id, claim_id, evidence_id, kModel, uri,
                               qsha});
}

Event synthetic_hop_end(uint64_t seq, uint64_t tick,
                        uint32_t tokens = 120, uint32_t evidence = 1,
                        uint64_t duration = 6, const std::string & status = "ok") {
    return make_event(seq, tick,
                      HopEnd{0, kModel, status, tokens, evidence, duration});
}

Event synthetic_final_ok(uint64_t seq, uint64_t tick) {
    return make_event(seq, tick,
                      FinalAnswer{"ok",
                                  "Gallium melts at about 29.76 C.",
                                  "",
                                  {"c-1"},
                                  {"cit-1"},
                                  kModel,
                                  kJudge});
}

std::vector<Event> synthetic_session() {
    std::vector<Event> v;
    v.push_back(hop_start(0, 0));
    v.push_back(synthetic_evidence_request(1, 1, "req-1"));
    v.push_back(synthetic_evidence_response(2, 2, "req-1", "ev-1"));
    v.push_back(synthetic_claim(3, 3));
    v.push_back(synthetic_verification(4, 4));
    v.push_back(synthetic_citation(5, 5));
    v.push_back(synthetic_hop_end(6, 6));
    v.push_back(synthetic_final_ok(7, 7));
    return v;
}

std::vector<Event> through_verification() {
    std::vector<Event> v;
    v.push_back(hop_start(0, 0));
    v.push_back(synthetic_evidence_request(1, 1, "req-1"));
    v.push_back(synthetic_evidence_response(2, 2, "req-1", "ev-1"));
    v.push_back(synthetic_claim(3, 3));
    v.push_back(synthetic_verification(4, 4));
    return v;
}

ProtocolError submit_all(SessionController & ctrl,
                         const std::vector<Event> & events) {
    for (const Event & e : events) {
        const ProtocolError err = ctrl.submit(e);
        if (err != ProtocolError::Ok) {
            return err;
        }
    }
    return ProtocolError::Ok;
}

void test_sha_and_names() {
    CHECK_EQ(sha256_hex("abc"),
             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK_EQ(sha256_hex(""), 
             "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK_EQ(sha256_hex("abc").size(), 64u);
    CHECK_EQ(quote_sha256_hex(kQuote), sha256_hex(kQuote));
    CHECK(std::string(protocol_error_name(ProtocolError::FabricatedCitation)) ==
          "fabricated-citation");
    CHECK(std::string(session_state_name(SessionState::TimedOut)) ==
          "timed_out");
}

void test_request_roundtrip() {
    Request r = make_request();
    CHECK(validate_request(r) == ProtocolError::Ok);
    std::string a;
    std::string b;
    CHECK(serialize_request(r, a) == ProtocolError::Ok);
    CHECK(serialize_request(r, b) == ProtocolError::Ok);
    CHECK_EQ(a, b);
    CHECK(a.find("\": ") == std::string::npos);
    CHECK(a.find(", ") == std::string::npos);
    Request parsed;
    CHECK(parse_request(a, parsed) == ProtocolError::Ok);
    CHECK_EQ(parsed.session_id, r.session_id);
    CHECK_EQ(parsed.task, r.task);
    CHECK_EQ(parsed.budget.max_tokens, r.budget.max_tokens);
    CHECK_EQ(parsed.budget.max_evidence_requests,
             r.budget.max_evidence_requests);
    CHECK_EQ(parsed.budget.max_frames, r.budget.max_frames);
    CHECK_EQ(parsed.allowed_tools.size(), 1u);
    CHECK_EQ(parsed.allowed_tools[0], "local_kb");
    CHECK_EQ(parsed.allow_web, r.allow_web);
    CHECK_EQ(parsed.hop_limits.max_hops, r.hop_limits.max_hops);
    CHECK_EQ(parsed.hop_limits.max_claims, r.hop_limits.max_claims);
    CHECK_EQ(parsed.hop_limits.max_citations, r.hop_limits.max_citations);
    CHECK_EQ(parsed.verifier_policy.require_independent_judge, true);
    CHECK_EQ(parsed.verifier_policy.require_distinct_verifier, true);
    CHECK_EQ(parsed.timeout_ticks, r.timeout_ticks);
    std::string c;
    CHECK(serialize_request(parsed, c) == ProtocolError::Ok);
    CHECK_EQ(a, c);

    Request bad = r;
    bad.session_id = "";
    CHECK(validate_request(bad) == ProtocolError::InvalidField);
    bad = r;
    bad.allowed_tools = {"zz_tool", "aa_tool"};
    CHECK(validate_request(bad) == ProtocolError::InvalidField);
    bad = r;
    bad.verifier_policy.require_independent_judge = false;
    CHECK(validate_request(bad) == ProtocolError::PolicyViolation);
    bad = r;
    bad.task = "use Bearer abcdefghijklmnop";
    CHECK(validate_request(bad) == ProtocolError::SecretDetected);
    bad = r;
    bad.budget.max_frames = 5000;
    CHECK(validate_request(bad) == ProtocolError::InvalidField);

    ProtocolLimits lim;
    lim.max_frames = 16;
    CHECK(validate_request(r, lim) != ProtocolError::Ok);
    lim.max_frame_bytes = 4;
    CHECK(validate_limits(lim) == ProtocolError::InvalidLimits);
}

bool event_roundtrip_ok(const Event & e) {
    std::string wire;
    if (serialize_event(e, wire) != ProtocolError::Ok) {
        return false;
    }
    Event parsed;
    if (parse_event(wire, parsed) != ProtocolError::Ok) {
        return false;
    }
    if (event_type_of(parsed.payload) != event_type_of(e.payload)) {
        return false;
    }
    std::string wire2;
    if (serialize_event(parsed, wire2) != ProtocolError::Ok) {
        return false;
    }
    return wire == wire2;
}

void test_event_roundtrip() {
    const auto session = synthetic_session();
    for (const Event & e : session) {
        CHECK(event_roundtrip_ok(e));
    }
    CHECK(event_roundtrip_ok(make_event(
        10, 10, EvidenceRequest{0, kModel, "req-2", "web", "",
                                "latest gallium data", 2})));
    CHECK(event_roundtrip_ok(make_event(
        11, 11, EvidenceResponse{0, kTool, "req-2", "ev-2",
                                 "https://example.org/gallium", "a-2",
                                 "Gallium: 29.76 C.", 11})));
    CHECK(event_roundtrip_ok(
        make_event(12, 12, Cancel{"client_cancel", "client.operator"})));
    CHECK(event_roundtrip_ok(make_event(
        13, 13, Backpressure{true, 3, 7, "server.scheduler"})));
    CHECK(event_roundtrip_ok(make_event(
        14, 14, FinalAnswer{"nodata", "", "NODATA:insufficient_evidence", {},
                            {}, kModel, kJudge})));
    CHECK(event_roundtrip_ok(make_event(
        15, 15, FinalAnswer{"red", "", "RED:policy_denied", {}, {}, kModel,
                            kJudge})));
    CHECK(event_roundtrip_ok(synthetic_hop_end(16, 16, 50, 0, 0, "red")));

    // Canonical key order: body < protocol_version < seq < session_id < tick
    // < type.
    std::string wire;
    CHECK(serialize_event(hop_start(), wire) == ProtocolError::Ok);
    CHECK(wire.find("\"body\":{") != std::string::npos);
    CHECK(wire.find("\"body\":{") < wire.find("\"protocol_version\":"));
    CHECK(wire.find("\"protocol_version\":") < wire.find("\"seq\":"));
    CHECK(wire.find("\"seq\":") < wire.find("\"session_id\":"));
    CHECK(wire.find("\"session_id\":") < wire.find("\"tick\":"));
    CHECK(wire.find("\"tick\":") < wire.find("\"type\":"));
}

void test_streaming_incremental() {
    const auto events = synthetic_session();
    std::string wire;
    for (const Event & e : events) {
        std::string frame;
        CHECK(encode_event_frame(e, frame) == ProtocolError::Ok);
        CHECK(!frame.empty() && frame.back() == '\n');
        wire += frame;
    }
    StreamDecoder dec;
    std::vector<Event> out;
    for (char c : wire) {
        const ProtocolError err = dec.feed(&c, 1, out);
        CHECK(err == ProtocolError::Ok);
    }
    CHECK_EQ(out.size(), events.size());
    CHECK(!dec.failed());
    CHECK_EQ(dec.buffered_bytes(), 0u);
    CHECK(dec.finish(out) == ProtocolError::Ok);
    for (size_t i = 0; i < out.size(); ++i) {
        std::string a;
        std::string b;
        CHECK(serialize_event(events[i], a) == ProtocolError::Ok);
        CHECK(serialize_event(out[i], b) == ProtocolError::Ok);
        CHECK_EQ(a, b);
    }

    // Multiple frames in a single chunk are still stream frames, not a batch.
    StreamDecoder dec2;
    std::vector<Event> out2;
    CHECK(dec2.feed(wire, out2) == ProtocolError::Ok);
    CHECK_EQ(out2.size(), events.size());
    CHECK(dec2.finish(out2) == ProtocolError::Ok);

    // Unterminated final frame is a typed error.
    StreamDecoder dec3;
    std::vector<Event> out3;
    std::string one;
    CHECK(serialize_event(hop_start(), one) == ProtocolError::Ok);
    CHECK(dec3.feed(one, out3) == ProtocolError::Ok);
    CHECK_EQ(out3.size(), 0u);
    CHECK(dec3.finish(out3) == ProtocolError::IncompleteFrame);
    CHECK(dec3.failed());
}

void test_malformed_oversized_batch() {
    Event good = hop_start();
    std::string wire;
    CHECK(serialize_event(good, wire) == ProtocolError::Ok);

    Event tmp;
    CHECK(parse_event("{", tmp) == ProtocolError::InvalidJson);
    CHECK(parse_event("{\"a\":1,}", tmp) == ProtocolError::InvalidJson);
    CHECK(parse_event("{\"a\":1} trailing", tmp) == ProtocolError::InvalidJson);
    CHECK(parse_event("{\"a\":1.5}", tmp) == ProtocolError::InvalidJson);
    CHECK(parse_event("{\"a\":1e3}", tmp) == ProtocolError::InvalidJson);
    CHECK(parse_event("{\"a\":-0}", tmp) == ProtocolError::NonCanonical);
    CHECK(parse_event("{\"a\":1,\"a\":2}", tmp) ==
          ProtocolError::DuplicateKey);
    CHECK(parse_event("[{\"a\":1},{\"a\":2}]", tmp) ==
          ProtocolError::BatchNotAllowed);
    CHECK(parse_event(
              "{\"body\":{}, \"protocol_version\":1, \"seq\":0, "
              "\"session_id\":\"sess-1\", \"tick\":0, \"type\":\"hop_start\"}",
              tmp) == ProtocolError::NonCanonical);
    CHECK(parse_event("{\"a\":\"\\ud800\"}", tmp) == ProtocolError::InvalidJson);
    CHECK(parse_event("{\"a\":\"\xff\"}", tmp) == ProtocolError::InvalidUtf8);

    const std::string type_field = "\"type\":\"hop_start\"";
    const size_t tpos = wire.find(type_field);
    CHECK(tpos != std::string::npos);
    std::string bad_type = wire.substr(0, tpos) + "\"type\":\"bogus_frame\"" +
                           wire.substr(tpos + type_field.size());
    CHECK(parse_event(bad_type, tmp) == ProtocolError::UnknownFrameType);

    // Canonical unknown field (zzz sorts after type) rejected.
    std::string unknown_field = wire;
    unknown_field.insert(unknown_field.size() - 1, ",\"zzz\":1");
    CHECK(parse_event(unknown_field, tmp) == ProtocolError::UnknownField);

    // Secret-looking body field rejected as SecretDetected, with value absent
    // from any error detail.
    std::string secret;
    CHECK(serialize_event(hop_start(), secret) == ProtocolError::Ok);
    const std::string body_open = "\"body\":{";
    const size_t bp = secret.find(body_open);
    CHECK(bp != std::string::npos);
    secret.insert(bp + body_open.size(),
                  "\"api_key\":\"sk-abcdefghijklmnop123456\",");
    CHECK(parse_event(secret, tmp) == ProtocolError::SecretDetected);

    Event secret_claim = synthetic_claim(0, 0);
    std::get<Claim>(secret_claim.payload).text =
        "use Bearer abcdefghijklmnop";
    CHECK(validate_event(secret_claim) == ProtocolError::SecretDetected);

    // Request parse rejects secret fields / values and batch arrays.
    std::string req_wire;
    Request r = make_request();
    CHECK(serialize_request(r, req_wire) == ProtocolError::Ok);
    std::string req_secret = req_wire;
    req_secret.insert(req_secret.find("\"budget\":"),
                      "\"api_key\":\"sk-abcdefghijklmnop123456\",");
    Request pr;
    CHECK(parse_request(req_secret, pr) == ProtocolError::SecretDetected);
    CHECK(parse_request("[" + req_wire + "]", pr) ==
          ProtocolError::BatchNotAllowed);

    // Oversized frame rejected by decoder before newline and with newline.
    ProtocolLimits small;
    small.max_frame_bytes = 128;
    small.max_frames = 8;
    StreamDecoder dec(small);
    std::vector<Event> out;
    std::string long_frame(200, 'a');
    CHECK(dec.feed(long_frame, out) == ProtocolError::FrameTooLarge);
    CHECK(dec.failed());
    CHECK(dec.feed(std::string(200, 'a') + "\n", out) ==
          ProtocolError::DecoderPoisoned);
    dec.reset();
    CHECK(!dec.failed());
    CHECK(dec.feed(std::string(200, 'a') + "\n", out) ==
          ProtocolError::FrameTooLarge);

    // Oversized hard-limit input and oversized claim text.
    CHECK(parse_event(std::string(70000, 'a'), tmp) ==
          ProtocolError::FrameTooLarge);
    Event huge = synthetic_claim(0, 0);
    std::get<Claim>(huge.payload).text = std::string(2000, 'x');
    std::string huge_wire;
    CHECK(serialize_event(huge, huge_wire) == ProtocolError::InvalidField);
    CHECK(parse_event(std::string("[]"), tmp) ==
          ProtocolError::BatchNotAllowed);

    // Decoder frame-count bound.
    ProtocolLimits two;
    two.max_frame_bytes = 4096;
    two.max_frames = 2;
    two.max_json_depth = 8;
    StreamDecoder dec2(two);
    std::vector<Event> out2;
    std::string frame;
    CHECK(encode_event_frame(hop_start(0, 0), frame) == ProtocolError::Ok);
    const std::string three = frame + frame + frame;
    CHECK(dec2.feed(three, out2) == ProtocolError::TooManyFrames);
    CHECK_EQ(out2.size(), 2u);
    CHECK(dec2.failed());

    // Malformed frame poisons the stream decoder.
    StreamDecoder dec3;
    std::vector<Event> out3;
    CHECK(dec3.feed(std::string("not-json\n"), out3) ==
          ProtocolError::InvalidJson);
    CHECK(dec3.failed());
    CHECK(dec3.feed(frame, out3) == ProtocolError::DecoderPoisoned);
}

void test_cancellation_and_timeout() {
    SessionController ctrl(make_request());
    CHECK(ctrl.start() == ProtocolError::Ok);
    CHECK(ctrl.is_active());
    CHECK(ctrl.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(ctrl.submit(make_event(1, 1, Cancel{"client_cancel",
                                              "client.operator"})) ==
          ProtocolError::Ok);
    CHECK(ctrl.state() == SessionState::Cancelled);
    CHECK(!ctrl.is_active());
    CHECK(ctrl.submit(synthetic_hop_end(2, 2)) == ProtocolError::Cancelled);
    CHECK(ctrl.submit(synthetic_final_ok(3, 3)) == ProtocolError::Cancelled);
    CHECK_EQ(ctrl.frames_accepted(), 2u);
    CHECK(ctrl.frames_rejected() >= 2u);
    Receipt rr = ctrl.receipt();
    CHECK_EQ(rr.outcome, "cancelled");
    CHECK(verify_receipt(rr));

    // Logical timeout by event tick.
    SessionController t1(make_request());
    CHECK(t1.start() == ProtocolError::Ok);
    CHECK(t1.submit(hop_start(0, 0)) == ProtocolError::Ok);
    std::string detail;
    CHECK(t1.submit(make_event(1, 101, Cancel{"client_cancel", "client.x"}),
                    &detail) == ProtocolError::Timeout);
    CHECK(t1.state() == SessionState::TimedOut);
    CHECK(t1.submit(make_event(2, 2, Cancel{"client_cancel", "client.x"})) ==
          ProtocolError::Timeout);
    CHECK_EQ(t1.receipt().outcome, "timed_out");
    CHECK(verify_receipt(t1.receipt()));

    // Logical timeout without a frame via check_timeout().
    SessionController t2(make_request());
    CHECK(t2.start() == ProtocolError::Ok);
    CHECK(t2.check_timeout(100) == ProtocolError::Ok);
    CHECK(t2.check_timeout(101) == ProtocolError::Timeout);
    CHECK(t2.state() == SessionState::TimedOut);
    CHECK(t2.check_timeout(50) == ProtocolError::Timeout);

    // Cancel with reason=timeout enters TimedOut.
    SessionController t3(make_request());
    CHECK(t3.start() == ProtocolError::Ok);
    CHECK(t3.submit(make_event(0, 0, Cancel{"timeout", kTool})) ==
          ProtocolError::Ok);
    CHECK(t3.state() == SessionState::TimedOut);
    CHECK(t3.submit(hop_start(1, 1)) == ProtocolError::Timeout);

    // Backpressure pauses non-control frames without failing the session.
    SessionController bp(make_request());
    CHECK(bp.start() == ProtocolError::Ok);
    CHECK(bp.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(bp.submit(make_event(
              1, 1, Backpressure{true, 5, 3, "server.scheduler"})) ==
          ProtocolError::Ok);
    CHECK(bp.submit(synthetic_evidence_request(2, 2, "req-1")) ==
          ProtocolError::Backpressure);
    CHECK(bp.state() == SessionState::Active);
    CHECK(bp.submit(make_event(
              2, 2, Backpressure{false, 0, 0, "server.scheduler"})) ==
          ProtocolError::Ok);
    CHECK(bp.submit(synthetic_evidence_request(3, 3, "req-1")) ==
          ProtocolError::Ok);
}

void test_nodata_reason_required() {
    Event base = make_event(
        2, 2, FinalAnswer{"nodata", "", "", {}, {}, kModel, kJudge});
    CHECK(validate_event(base) == ProtocolError::TypedReasonRequired);
    std::get<FinalAnswer>(base.payload).reason = "NODATA";
    CHECK(validate_event(base) == ProtocolError::TypedReasonRequired);
    std::get<FinalAnswer>(base.payload).reason = "NODATA:";
    CHECK(validate_event(base) == ProtocolError::TypedReasonRequired);
    std::get<FinalAnswer>(base.payload).reason = "RED:wrong_prefix";
    CHECK(validate_event(base) == ProtocolError::TypedReasonRequired);
    std::get<FinalAnswer>(base.payload).reason = "OK:not_a_denial";
    CHECK(validate_event(base) == ProtocolError::TypedReasonRequired);
    std::get<FinalAnswer>(base.payload).reason = "NODATA:insufficient";
    CHECK(validate_event(base) == ProtocolError::Ok);

    Event with_answer = make_event(
        2, 2, FinalAnswer{"nodata", "some answer", "NODATA:insufficient",
                          {}, {}, kModel, kJudge});
    CHECK(validate_event(with_answer) == ProtocolError::InvalidField);

    // A denial with claims/citations is rejected too.
    Event with_claim = make_event(
        2, 2, FinalAnswer{"red", "", "RED:policy_denied", {"c-1"}, {},
                          kModel, kJudge});
    CHECK(validate_event(with_claim) == ProtocolError::InvalidField);

    // Controller accepts a typed NODATA closure after a completed hop.
    SessionController ctrl(make_request());
    CHECK(ctrl.start() == ProtocolError::Ok);
    CHECK(ctrl.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(ctrl.submit(synthetic_hop_end(1, 1, 10, 0, 1, "nodata")) ==
          ProtocolError::Ok);
    CHECK(ctrl.submit(make_event(
              2, 2, FinalAnswer{"nodata", "", "NODATA:insufficient_evidence",
                                {}, {}, kModel, kJudge})) ==
          ProtocolError::Ok);
    CHECK(ctrl.state() == SessionState::Completed);
    CHECK_EQ(ctrl.receipt().outcome, "completed");
    CHECK_EQ(ctrl.receipt().verified_claims, 0u);
    CHECK(verify_receipt(ctrl.receipt()));

    // Missing reason in controller submission fails closed with typed error.
    SessionController ctrl2(make_request());
    CHECK(ctrl2.start() == ProtocolError::Ok);
    CHECK(ctrl2.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(ctrl2.submit(synthetic_hop_end(1, 1, 10, 0, 1, "red")) ==
          ProtocolError::Ok);
    CHECK(ctrl2.submit(make_event(
              2, 2, FinalAnswer{"red", "", "", {}, {}, kModel, kJudge})) ==
          ProtocolError::TypedReasonRequired);
    CHECK(ctrl2.state() == SessionState::Failed);
}

void test_grounding_and_independence() {
    // Unknown evidence referenced by claim.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        std::vector<Event> v;
        v.push_back(hop_start(0, 0));
        v.push_back(synthetic_evidence_request(1, 1, "req-1"));
        v.push_back(synthetic_evidence_response(2, 2, "req-1", "ev-1"));
        v.push_back(synthetic_claim(3, 3, "c-1", {"ev-missing"}));
        CHECK(submit_all(ctrl, v) == ProtocolError::UngroundedClaim);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Verification cites evidence outside the claim's grounding.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        std::vector<Event> v;
        v.push_back(hop_start(0, 0));
        v.push_back(synthetic_evidence_request(1, 1, "req-1"));
        v.push_back(synthetic_evidence_response(2, 2, "req-1", "ev-1"));
        v.push_back(synthetic_evidence_request(3, 3, "req-2"));
        v.push_back(synthetic_evidence_response(
            4, 4, "req-2", "ev-2", "tool://local_kb/other",
            "Gallium is a post-transition metal."));
        v.push_back(synthetic_claim(5, 5, "c-1", {"ev-1"}));
        v.push_back(synthetic_verification(6, 6, "c-1", "supports",
                                           {"ev-2"}));
        CHECK(submit_all(ctrl, v) == ProtocolError::UngroundedClaim);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Producer == judge is rejected syntactically and by the controller.
    {
        Event v = synthetic_verification(4, 4, "c-1", "supports", {"ev-1"},
                                         kModel, kVerifier, kModel);
        CHECK(validate_event(v) == ProtocolError::JudgeNotIndependent);
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        auto v2 = through_verification();
        v2.pop_back();
        v2.push_back(v);
        CHECK(submit_all(ctrl, v2) == ProtocolError::JudgeNotIndependent);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Verifier == judge rejected when distinct verifier is required.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        auto v = through_verification();
        v.pop_back();
        v.push_back(synthetic_verification(4, 4, "c-1", "supports", {"ev-1"},
                                           kModel, kJudge, kJudge));
        CHECK(submit_all(ctrl, v) == ProtocolError::JudgeNotIndependent);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Fabricated citation: wrong quote digest.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        auto v = through_verification();
        v.push_back(synthetic_citation(5, 5, "cit-1", "c-1", "ev-1", kUri,
                                       std::string(64, '0')));
        CHECK(submit_all(ctrl, v) == ProtocolError::FabricatedCitation);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Fabricated citation: source URI mismatch.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        auto v = through_verification();
        v.push_back(synthetic_citation(5, 5, "cit-1", "c-1", "ev-1",
                                       "tool://local_kb/other"));
        CHECK(submit_all(ctrl, v) == ProtocolError::FabricatedCitation);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Fabricated citation: unknown evidence id.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        auto v = through_verification();
        v.push_back(synthetic_citation(5, 5, "cit-1", "c-1", "ev-404"));
        CHECK(submit_all(ctrl, v) == ProtocolError::FabricatedCitation);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Final answer cannot cite an unverified/contradicted claim.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        std::vector<Event> v;
        v.push_back(hop_start(0, 0));
        v.push_back(synthetic_evidence_request(1, 1, "req-1"));
        v.push_back(synthetic_evidence_response(2, 2, "req-1", "ev-1"));
        v.push_back(synthetic_claim(3, 3));
        v.push_back(synthetic_verification(4, 4, "c-1", "insufficient"));
        v.push_back(synthetic_citation(5, 5));
        v.push_back(synthetic_hop_end(6, 6, 120, 1, 6));
        v.push_back(synthetic_final_ok(7, 7));
        CHECK(submit_all(ctrl, v) == ProtocolError::UngroundedClaim);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Final answer judge must match claim verification judge.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        auto v = through_verification();
        v.push_back(synthetic_citation(5, 5));
        v.push_back(synthetic_hop_end(6, 6));
        v.push_back(make_event(7, 7,
                               FinalAnswer{"ok", "Answer.", "", {"c-1"},
                                           {"cit-1"}, kModel,
                                           "client.other_judge"}));
        CHECK(submit_all(ctrl, v) == ProtocolError::JudgeNotIndependent);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Tool/web policy enforcement.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        CHECK(ctrl.submit(hop_start(0, 0)) == ProtocolError::Ok);
        CHECK(ctrl.submit(synthetic_evidence_request(1, 1, "req-1",
                                                     "db_admin")) ==
              ProtocolError::PolicyViolation);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        CHECK(ctrl.submit(hop_start(0, 0)) == ProtocolError::Ok);
        CHECK(ctrl.submit(make_event(
                  1, 1, EvidenceRequest{0, kModel, "req-1", "web", "",
                                        "gallium price", 1})) ==
              ProtocolError::PolicyViolation);
        CHECK(ctrl.state() == SessionState::Failed);
    }
    // Wrong URI scheme for a tool evidence response.
    {
        SessionController ctrl(make_request());
        CHECK(ctrl.start() == ProtocolError::Ok);
        std::vector<Event> v;
        v.push_back(hop_start(0, 0));
        v.push_back(synthetic_evidence_request(1, 1, "req-1"));
        v.push_back(synthetic_evidence_response(
            2, 2, "req-1", "ev-1", "https://evil.example/x"));
        CHECK(submit_all(ctrl, v) == ProtocolError::PolicyViolation);
        CHECK(ctrl.state() == SessionState::Failed);
    }
}

void test_sequence_and_budget_limits() {
    // Out-of-order sequence fails closed.
    SessionController ctrl(make_request());
    CHECK(ctrl.start() == ProtocolError::Ok);
    CHECK(ctrl.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(ctrl.submit(synthetic_hop_end(2, 2)) ==
          ProtocolError::InvalidSequence);
    CHECK(ctrl.state() == SessionState::Failed);

    // Hop limit enforced.
    Request r = make_request();
    r.hop_limits.max_hops = 1;
    SessionController hc(r);
    CHECK(hc.start() == ProtocolError::Ok);
    CHECK(hc.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(hc.submit(synthetic_hop_end(1, 1, 10, 0, 1)) ==
          ProtocolError::Ok);
    CHECK(hc.submit(make_event(2, 2, HopStart{1, kModel, 10})) ==
          ProtocolError::HopLimitExceeded);
    CHECK(hc.state() == SessionState::Failed);

    // Token budget enforced at hop_end.
    Request low = make_request();
    low.budget.max_tokens = 150;
    SessionController bc(low);
    CHECK(bc.start() == ProtocolError::Ok);
    CHECK(bc.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(bc.submit(synthetic_hop_end(1, 1, 151, 0, 1)) ==
          ProtocolError::BudgetExceeded);
    CHECK(bc.state() == SessionState::Failed);

    // Session id mismatch.
    SessionController sc(make_request());
    CHECK(sc.start() == ProtocolError::Ok);
    CHECK(sc.submit(make_event(0, 0, HopStart{0, kModel, 10},
                               "other-session")) ==
          ProtocolError::InvalidSession);
    CHECK(sc.state() == SessionState::Failed);

    // Frame budget enforced by controller.
    Request tiny = make_request();
    tiny.budget.max_frames = 1;
    ProtocolLimits lim;
    lim.max_frames = 8;
    SessionController tc(tiny, lim);
    CHECK(tc.start() == ProtocolError::Ok);
    CHECK(tc.submit(hop_start(0, 0)) == ProtocolError::Ok);
    CHECK(tc.submit(synthetic_hop_end(1, 1, 10, 0, 1)) ==
          ProtocolError::TooManyFrames);
    CHECK(tc.state() == SessionState::Failed);
}

void test_end_to_end_and_determinism() {
    const auto events = synthetic_session();

    // Direct synthetic end-to-end session.
    SessionController ctrl(make_request());
    CHECK(ctrl.start() == ProtocolError::Ok);
    CHECK(submit_all(ctrl, events) == ProtocolError::Ok);
    CHECK(ctrl.state() == SessionState::Completed);
    CHECK(!ctrl.is_active());
    CHECK_EQ(ctrl.frames_accepted(), events.size());
    CHECK_EQ(ctrl.frames_rejected(), 0u);
    CHECK_EQ(ctrl.last_tick(), 7u);
    Receipt r1 = ctrl.receipt();
    CHECK_EQ(r1.outcome, "completed");
    CHECK_EQ(r1.hops_started, 1u);
    CHECK_EQ(r1.hops_completed, 1u);
    CHECK_EQ(r1.evidence_units, 1u);
    CHECK_EQ(r1.verified_claims, 1u);
    CHECK(!r1.request_sha256.empty());
    CHECK(!r1.event_chain_sha256.empty());
    CHECK(!r1.final_frame_sha256.empty());
    CHECK(verify_receipt(r1));
    CHECK(ctrl.submit(synthetic_final_ok(8, 8)) ==
          ProtocolError::SessionClosed);

    // Receipt serialization round-trip and canonical determinism.
    std::string rj;
    CHECK(serialize_receipt(r1, rj) == ProtocolError::Ok);
    Receipt parsed;
    CHECK(parse_receipt(rj, parsed) == ProtocolError::Ok);
    CHECK_EQ(parsed.digest, r1.digest);
    CHECK_EQ(parsed.event_chain_sha256, r1.event_chain_sha256);
    CHECK_EQ(parsed.request_sha256, r1.request_sha256);
    CHECK_EQ(parsed.final_frame_sha256, r1.final_frame_sha256);
    CHECK_EQ(parsed.frames_accepted, r1.frames_accepted);
    CHECK(verify_receipt(parsed));

    // Identical replay yields identical receipt digest.
    SessionController ctrl2(make_request());
    CHECK(ctrl2.start() == ProtocolError::Ok);
    CHECK(submit_all(ctrl2, events) == ProtocolError::Ok);
    Receipt r2 = ctrl2.receipt();
    CHECK_EQ(r2.digest, r1.digest);
    CHECK_EQ(r2.event_chain_sha256, r1.event_chain_sha256);
    std::string rj2;
    CHECK(serialize_receipt(r2, rj2) == ProtocolError::Ok);
    CHECK_EQ(rj, rj2);

    // Changed tick yields a different transcript digest.
    SessionController ctrl3(make_request());
    CHECK(ctrl3.start() == ProtocolError::Ok);
    auto changed = events;
    changed[7] = synthetic_final_ok(7, 8);
    CHECK(submit_all(ctrl3, changed) == ProtocolError::Ok);
    Receipt r3 = ctrl3.receipt();
    CHECK(r3.digest != r1.digest);
    CHECK(r3.event_chain_sha256 != r1.event_chain_sha256);

    // Tampering with a receipt field breaks verification / parse.
    Receipt tampered = r1;
    tampered.frames_accepted += 1u;
    CHECK(!verify_receipt(tampered));
    std::string bad_out;
    CHECK(serialize_receipt(tampered, bad_out) ==
          ProtocolError::ReceiptDigestMismatch);
    Receipt not_parsed;
    CHECK(parse_receipt(rj, not_parsed) == ProtocolError::Ok);
    std::string tampered_json = rj;
    const std::string needle = "\"frames_accepted\":8";
    const size_t pos = tampered_json.find(needle);
    CHECK(pos != std::string::npos);
    tampered_json.replace(pos, needle.size(), "\"frames_accepted\":7");
    CHECK(parse_receipt(tampered_json, not_parsed) ==
          ProtocolError::ReceiptDigestMismatch);

    // Tampered event wire (quote digest) is caught by the controller.
    std::string cit_wire;
    CHECK(serialize_event(events[5], cit_wire) == ProtocolError::Ok);
    const std::string qsha = quote_sha256_hex(kQuote);
    const size_t qpos = cit_wire.find(qsha);
    CHECK(qpos != std::string::npos);
    std::string bad_cit_wire = cit_wire;
    bad_cit_wire[qpos] = (bad_cit_wire[qpos] == 'a') ? 'b' : 'a';
    Event bad_cit;
    CHECK(parse_event(bad_cit_wire, bad_cit) == ProtocolError::Ok);
    SessionController tc(make_request());
    CHECK(tc.start() == ProtocolError::Ok);
    auto prefix = through_verification();
    CHECK(submit_all(tc, prefix) == ProtocolError::Ok);
    CHECK(tc.submit(bad_cit) == ProtocolError::FabricatedCitation);
    CHECK(tc.state() == SessionState::Failed);

    // End-to-end through the streaming decoder with small chunked writes.
    std::string wire;
    for (const Event & e : events) {
        std::string frame;
        CHECK(encode_event_frame(e, frame) == ProtocolError::Ok);
        wire += frame;
    }
    StreamDecoder dec;
    std::vector<Event> decoded;
    for (size_t pos = 0; pos < wire.size(); pos += 5) {
        const size_t n = std::min<size_t>(5, wire.size() - pos);
        CHECK(dec.feed(wire.data() + pos, n, decoded) == ProtocolError::Ok);
    }
    CHECK(dec.finish(decoded) == ProtocolError::Ok);
    CHECK_EQ(decoded.size(), events.size());
    SessionController sc(make_request());
    CHECK(sc.start() == ProtocolError::Ok);
    CHECK(submit_all(sc, decoded) == ProtocolError::Ok);
    CHECK(sc.state() == SessionState::Completed);
    CHECK(verify_receipt(sc.receipt()));
    CHECK_EQ(sc.receipt().digest, r1.digest);
}

} // namespace

int main() {
    test_sha_and_names();
    test_request_roundtrip();
    test_event_roundtrip();
    test_streaming_incremental();
    test_malformed_oversized_batch();
    test_cancellation_and_timeout();
    test_nodata_reason_required();
    test_grounding_and_independence();
    test_sequence_and_budget_limits();
    test_end_to_end_and_determinism();

    std::printf("reasoning_protocol: passed=%d failed=%d\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
