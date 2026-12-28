// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module http_stream; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// SYNTHETIC clean-room tests for the R173 HTTP/SSE/NDJSON streaming prototype.
// Classical scalar CPU only; no sockets, no wall clock, no quantum claim.

#include "cyber_llama/http_stream.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace cyber_llama::http_stream;

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         #cond);                                               \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

namespace {

std::string hex_size(size_t n) {
    static const char digits[] = "0123456789abcdef";
    if (n == 0u) return "0";
    std::string out;
    while (n > 0u) {
        out.push_back(digits[n & 0x0fu]);
        n >>= 4u;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::string make_chunked_response(const std::vector<std::string> & chunks,
                                  const std::string & extra_headers = {}) {
    std::string wire = "HTTP/1.1 200 OK\r\n";
    wire += extra_headers;
    wire += "Transfer-Encoding: chunked\r\n\r\n";
    for (const std::string & chunk : chunks) {
        wire += hex_size(chunk.size());
        wire += "\r\n";
        wire += chunk;
        wire += "\r\n";
    }
    wire += "0\r\n\r\n";
    return wire;
}

struct HttpRun {
    Status feed_status = Status::Ok;
    Status finish_status = Status::Ok;
    int status_code = 0;
    bool chunked = false;
    std::string body;
    size_t consumed = 0u;
    std::vector<HttpHeader> headers;
    std::vector<HttpHeader> trailers;
};

HttpRun run_http_chunks(const std::string & wire,
                        const std::vector<size_t> & pattern,
                        const Limits & limits = Limits{}) {
    HttpResponseParser p(limits);
    HttpRun r;
    size_t pos = 0u;
    size_t ci = 0u;
    while (pos < wire.size()) {
        size_t take = wire.size() - pos;
        if (!pattern.empty()) {
            take = std::min(take, pattern[ci % pattern.size()]);
        }
        if (take == 0u) take = wire.size() - pos;
        const FeedResult fr = p.feed(wire.data() + pos, take);
        r.feed_status = fr.status;
        r.consumed += fr.consumed;
        pos += fr.consumed;
        p.drain_body(&r.body);
        if (fr.status == Status::Backpressure) {
            if (fr.consumed == 0u) {
                // Drain already happened; retrying is safe.
                continue;
            }
            continue;
        }
        if (fr.status != Status::Ok && fr.status != Status::NeedMoreData) {
            break;
        }
        if (fr.status == Status::Ok) break;
        ++ci;
    }
    r.finish_status = p.finish();
    r.status_code = p.status_code();
    r.chunked = p.chunked();
    r.headers = p.headers();
    r.trailers = p.trailers();
    p.drain_body(&r.body);
    return r;
}

struct SseRun {
    std::vector<SseEvent> events;
    Status feed_status = Status::Ok;
    Status finish_status = Status::Ok;
    size_t consumed = 0u;
    std::string last_id;
    uint64_t retry_ms = 0u;
    bool has_retry = false;
};

SseRun run_sse_chunks(const std::string & wire,
                      const std::vector<size_t> & pattern,
                      const Limits & limits = Limits{}) {
    SseParser p(limits);
    SseRun r;
    size_t pos = 0u;
    size_t ci = 0u;
    while (pos < wire.size()) {
        size_t take = wire.size() - pos;
        if (!pattern.empty()) {
            take = std::min(take, pattern[ci % pattern.size()]);
        }
        if (take == 0u) take = wire.size() - pos;
        const FeedResult fr = p.feed(wire.data() + pos, take);
        r.feed_status = fr.status;
        r.consumed += fr.consumed;
        pos += fr.consumed;
        SseEvent e;
        while (p.pop_event(&e)) r.events.push_back(e);
        if (fr.status == Status::Backpressure) {
            if (fr.consumed > 0u) ++ci;
            continue;
        }
        if (fr.status != Status::Ok) break;
        ++ci;
    }
    r.finish_status = p.finish();
    r.last_id = p.last_event_id();
    r.retry_ms = p.retry_ms();
    r.has_retry = p.has_retry();
    SseEvent e;
    while (p.pop_event(&e)) r.events.push_back(e);
    return r;
}

struct NdjsonRun {
    std::vector<std::string> frames;
    Status feed_status = Status::Ok;
    Status finish_status = Status::Ok;
    size_t consumed = 0u;
};

NdjsonRun run_ndjson_chunks(const std::string & wire,
                            const std::vector<size_t> & pattern,
                            const Limits & limits = Limits{}) {
    NdjsonParser p(limits);
    NdjsonRun r;
    size_t pos = 0u;
    size_t ci = 0u;
    while (pos < wire.size()) {
        size_t take = wire.size() - pos;
        if (!pattern.empty()) {
            take = std::min(take, pattern[ci % pattern.size()]);
        }
        if (take == 0u) take = wire.size() - pos;
        const FeedResult fr = p.feed(wire.data() + pos, take);
        r.feed_status = fr.status;
        r.consumed += fr.consumed;
        pos += fr.consumed;
        NdjsonFrame frame;
        while (p.pop_frame(&frame)) r.frames.push_back(frame.json);
        if (fr.status == Status::Backpressure) {
            if (fr.consumed > 0u) ++ci;
            continue;
        }
        if (fr.status != Status::Ok) break;
        ++ci;
    }
    r.finish_status = p.finish();
    NdjsonFrame frame;
    while (p.pop_frame(&frame)) r.frames.push_back(frame.json);
    return r;
}

std::vector<std::vector<size_t>> boundary_patterns() {
    return {{}, {1u}, {2u, 3u, 5u, 1u, 7u}, {4u}, {17u, 1u, 2u}};
}

bool same_event(const SseEvent & a, const SseEvent & b) {
    return a.event == b.event && a.data == b.data && a.id == b.id &&
           a.retry_ms == b.retry_ms && a.has_id == b.has_id &&
           a.has_retry == b.has_retry;
}

void test_identity_and_status() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(scope_note()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(scope_note()).find("no quantum") != std::string::npos ||
          std::string(scope_note()).find("no quantum/plasma") !=
              std::string::npos);
    CHECK(std::string(status_token(Status::Ok)) == "OK");
    CHECK(std::string(status_token(Status::NoDataMalformed)) ==
          "NODATA:malformed");
    CHECK(std::string(status_token(Status::RedTamper)) == "RED:tamper");
    CHECK(status_is_ok(Status::Ok));
    CHECK(!status_is_ok(Status::NeedMoreData));
    CHECK(status_is_nodata(Status::NoDataTruncated));
    CHECK(status_is_nodata(Status::NoDataUnavailable));
    CHECK(!status_is_nodata(Status::RedTamper));
    CHECK(status_is_red(Status::RedTamper));
    CHECK(status_is_red(Status::RedHttpStatus));
    std::printf("OK identity/status (synthetic, classical CPU)\n");
}

void test_validation() {
    CHECK(is_http_token("X-Test"));
    CHECK(is_http_token("content_length.v2"));
    CHECK(!is_http_token(""));
    CHECK(!is_http_token("Bad Name"));
    CHECK(!is_http_token("X:Y"));
    CHECK(!is_http_token("X\r\nY"));

    std::string detail;
    CHECK(validate_header_name("Content-Type", 128u, &detail) == Status::Ok);
    CHECK(validate_header_name("", 128u, &detail) ==
          Status::NoDataHeaderInjection);
    CHECK(validate_header_name("Bad Name", 128u, &detail) ==
          Status::NoDataHeaderInjection);
    CHECK(validate_header_name("Long-Name", 4u, &detail) ==
          Status::NoDataHeaderLimit);
    CHECK(validate_header_value("ok\tvalue", 128u, &detail) == Status::Ok);
    CHECK(validate_header_value("", 0u, &detail) == Status::Ok);
    CHECK(validate_header_value("bad\r\nEvil: 1", 128u, &detail) ==
          Status::NoDataHeaderInjection);
    CHECK(validate_header_value(std::string("bad\0x", 5u), 128u, &detail) ==
          Status::NoDataHeaderInjection);
    CHECK(validate_header_value(std::string("bad\x7f", 4u), 128u, &detail) ==
          Status::NoDataHeaderInjection);
    CHECK(validate_header_value("too-long", 3u, &detail) ==
          Status::NoDataHeaderLimit);

    CHECK(validate_body_field("ok\ttext", 64u, false, true, &detail) ==
          Status::Ok);
    CHECK(validate_body_field("a\nb", 64u, false, true, &detail) ==
          Status::NoDataFieldInjection);
    CHECK(validate_body_field("a\nb", 64u, true, true, &detail) == Status::Ok);
    CHECK(validate_body_field("a\rb", 64u, true, true, &detail) ==
          Status::NoDataFieldInjection);
    CHECK(validate_body_field(std::string("a\0b", 3u), 64u, true, true,
                              &detail) == Status::NoDataFieldInjection);
    CHECK(validate_body_field(std::string("a\x7f", 2u), 64u, true, true,
                              &detail) == Status::NoDataFieldInjection);
    CHECK(validate_body_field("12345", 4u, true, true, &detail) ==
          Status::NoDataFrameLimit);
    CHECK(validate_body_field("utf8-\xC3\xA9", 64u, false, true, &detail) ==
          Status::Ok);

    CHECK(validate_json_text("{\"a\":[1,true,null,\"x\"]}"));
    CHECK(validate_json_text("-0"));
    CHECK(validate_json_text("1.5e-2"));
    CHECK(validate_json_text(" \t[1,2] "));
    CHECK(!validate_json_text(""));
    CHECK(!validate_json_text("{bad}"));
    CHECK(!validate_json_text("01"));
    CHECK(!validate_json_text("1."));
    CHECK(!validate_json_text("1e"));
    CHECK(!validate_json_text("[1,]"));
    CHECK(!validate_json_text("\"unterminated"));
    CHECK(!validate_json_text("\"bad\\q\""));
    CHECK(!validate_json_text("\"\\u12G4\""));
    CHECK(!validate_json_text("\"raw\ttab\""));
    CHECK(!validate_json_text("true false"));
    CHECK(!validate_json_text("[[[[0]]]]", 3u));
    CHECK(validate_json_text("[[[0]]]", 3u));

    std::string out;
    CHECK(append_http_header("X-Test", "ok", &out) == Status::Ok);
    CHECK(out == "X-Test: ok\r\n");
    out.clear();
    CHECK(append_http_header("Bad Name", "ok", &out) ==
          Status::NoDataHeaderInjection);
    CHECK(out.empty());
    CHECK(append_http_header("X-Test", "ok\r\nEvil: 1", &out) ==
          Status::NoDataHeaderInjection);
    CHECK(out.empty());
    Limits tight;
    tight.max_header_line_bytes = 8u;
    CHECK(append_http_header("X-Test", "value", &out, tight) ==
          Status::NoDataHeaderLimit);
    CHECK(out.empty());
    // Exact clean header under line cap still works.
    CHECK(append_http_header("X", "y", &out) == Status::Ok);
    CHECK(out == "X: y\r\n");
    std::printf("OK validation/injection\n");
}

void test_sha_and_transcript() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    Sha256 sha;
    sha.update("a");
    sha.update("b");
    sha.update("c");
    const std::string d1 = sha.hex_digest();
    const std::string d2 = sha.hex_digest();
    CHECK(d1 == d2);
    CHECK(d1 == sha256_hex("abc"));
    sha.reset();
    sha.update("abc");
    CHECK(sha.hex_digest() == d1);
    std::string big(1000u, 'x');
    Sha256 chunked;
    for (size_t i = 0u; i < big.size(); i += 13u) {
        chunked.update(big.data() + i, std::min<size_t>(13u, big.size() - i));
    }
    CHECK(chunked.hex_digest() == sha256_hex(big));

    SseEvent e1;
    e1.event = "token";
    e1.data = "a\nb";
    e1.has_id = true;
    e1.id = "7";
    e1.has_retry = true;
    e1.retry_ms = 250u;
    SseEvent e2;
    e2.data = "";

    Transcript t1;
    CHECK(t1.append_event(e1) == Status::Ok);
    CHECK(t1.append_event(e2) == Status::Ok);
    CHECK(t1.append_ndjson("{\"a\":1}") == Status::Ok);
    CHECK(t1.append_marker("done", "yes") == Status::Ok);
    CHECK(t1.append_http_status(200, "OK") == Status::Ok);
    CHECK(t1.entries() == 5u);
    Transcript t2;
    CHECK(t2.append_event(e1) == Status::Ok);
    CHECK(t2.append_event(e2) == Status::Ok);
    CHECK(t2.append_ndjson("{\"a\":1}") == Status::Ok);
    CHECK(t2.append_marker("done", "yes") == Status::Ok);
    CHECK(t2.append_http_status(200, "OK") == Status::Ok);
    CHECK(t1.digest_sha256() == t2.digest_sha256());

    SseEvent tampered = e1;
    tampered.data = "a\nc";
    Transcript t3;
    CHECK(t3.append_event(tampered) == Status::Ok);
    CHECK(t3.append_event(e2) == Status::Ok);
    CHECK(t3.append_ndjson("{\"a\":1}") == Status::Ok);
    CHECK(t3.append_marker("done", "yes") == Status::Ok);
    CHECK(t3.append_http_status(200, "OK") == Status::Ok);
    CHECK(t3.digest_sha256() != t1.digest_sha256());

    // Field split cannot collide due to length-prefix tags.
    SseEvent a;
    a.data = "ab";
    SseEvent b;
    b.data = "c";
    SseEvent c;
    c.data = "a";
    SseEvent d;
    d.data = "bc";
    Transcript t4;
    Transcript t5;
    CHECK(t4.append_event(a) == Status::Ok);
    CHECK(t4.append_event(b) == Status::Ok);
    CHECK(t5.append_event(c) == Status::Ok);
    CHECK(t5.append_event(d) == Status::Ok);
    CHECK(t4.digest_sha256() != t5.digest_sha256());

    // Rejected event does not mutate transcript.
    const std::string before = t1.digest_sha256();
    SseEvent bad;
    bad.data = "line\r\nInjected";
    CHECK(t1.append_event(bad) == Status::NoDataFieldInjection);
    CHECK(t1.digest_sha256() == before);
    CHECK(t1.entries() == 5u);

    t1.reset();
    CHECK(t1.entries() == 0u);
    Transcript fresh;
    CHECK(t1.digest_sha256() == fresh.digest_sha256());
    std::printf("OK SHA-256/transcript determinism/tamper\n");
}

void test_http_content_length_and_chunk_invariance() {
    const std::string wire =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        "X-Test: yes\r\n"
        "Content-Length: 11\r\n"
        "\r\n"
        "{\"ok\":true}";
    for (const auto & pattern : boundary_patterns()) {
        const HttpRun r = run_http_chunks(wire, pattern);
        CHECK(r.feed_status == Status::Ok);
        CHECK(r.finish_status == Status::Ok);
        CHECK(r.status_code == 200);
        CHECK(r.body == "{\"ok\":true}");
        CHECK(r.consumed == wire.size());
        CHECK(r.headers.size() == 3u);
        CHECK(!r.chunked);
    }

    HttpResponseParser p;
    const std::string head =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/plain\r\n"
        "X-Mixed-Case: value\r\n"
        "Content-Length: 5\r\n"
        "\r\n";
    FeedResult fr = p.feed(head);
    CHECK(fr.status == Status::NeedMoreData);
    CHECK(fr.consumed == head.size());
    CHECK(p.headers_complete());
    CHECK(!p.complete());
    CHECK(p.status_code() == 200);
    CHECK(p.reason_phrase() == "OK");
    CHECK(p.has_content_length());
    CHECK(p.content_length() == 5u);
    CHECK(!p.chunked());
    CHECK(p.find_header("x-mixed-case") != nullptr);
    CHECK(*p.find_header("X-MIXED-CASE") == "value");
    CHECK(p.find_header("missing") == nullptr);

    fr = p.feed("helloEXTRA");
    CHECK(fr.status == Status::Ok);
    CHECK(fr.consumed == 5u); // trailing keepalive bytes stay unconsumed
    CHECK(p.complete());
    CHECK(p.body_available() == 5u);
    CHECK(p.body_bytes_received() == 5u);
    std::string body;
    CHECK(p.drain_body(&body) == 5u);
    CHECK(body == "hello");
    CHECK(p.body_available() == 0u);
    CHECK(p.feed("EXTRA").status == Status::Ok);
    CHECK(p.feed("EXTRA").consumed == 0u);
    CHECK(p.finish() == Status::Ok);

    p.reset();
    CHECK(!p.complete());
    CHECK(p.status_code() == 0);
    p.feed(head);
    p.feed("world");
    CHECK(p.complete());
    char buf[3];
    CHECK(p.take_body(buf, sizeof(buf)) == 3u);
    CHECK(std::string(buf, 3u) == "wor");
    CHECK(p.take_body(buf, sizeof(buf)) == 2u);
    CHECK(std::string(buf, 2u) == "ld");

    // Backpressure: queue cap 4 accepts partial body and leaves suffix pending.
    Limits small;
    small.max_queue_bytes = 4u;
    HttpResponseParser bp(small);
    const std::string body_wire =
        "HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n0123456789";
    const size_t head_len = body_wire.size() - 10u;
    fr = bp.feed(body_wire);
    CHECK(fr.status == Status::Backpressure);
    CHECK(fr.consumed == head_len + 4u);
    CHECK(bp.body_queue_full());
    CHECK(bp.body_available() == 4u);
    std::string collected;
    size_t pos = fr.consumed;
    bp.drain_body(&collected);
    while (pos < body_wire.size()) {
        fr = bp.feed(body_wire.data() + pos, body_wire.size() - pos);
        pos += fr.consumed;
        bp.drain_body(&collected);
        if (fr.status == Status::Backpressure) continue;
        CHECK(fr.status == Status::Ok);
        break;
    }
    CHECK(collected == "0123456789");
    CHECK(bp.complete());
    CHECK(bp.finish() == Status::Ok);

    // Pause/resume/cancel/disconnect.
    HttpResponseParser gate;
    gate.feed(head);
    gate.pause();
    CHECK(gate.paused());
    fr = gate.feed("hello");
    CHECK(fr.status == Status::Paused);
    CHECK(fr.consumed == 0u);
    gate.resume();
    fr = gate.feed("hello");
    CHECK(fr.status == Status::Ok);
    gate.cancel();
    CHECK(gate.cancelled());
    CHECK(gate.feed("x").status == Status::Cancelled);
    gate.reset();
    gate.disconnect();
    CHECK(gate.disconnected());
    CHECK(gate.feed("x").status == Status::Disconnected);

    // Limits.
    Limits hl;
    hl.max_header_bytes = 20u;
    HttpResponseParser hp(hl);
    CHECK(hp.feed(wire).status == Status::NoDataHeaderLimit);
    CHECK(hp.failed());

    Limits hc;
    hc.max_header_count = 1u;
    HttpResponseParser cp(hc);
    CHECK(cp.feed(wire).status == Status::NoDataHeaderLimit);

    Limits ll;
    ll.max_header_line_bytes = 10u;
    HttpResponseParser lp(ll);
    CHECK(lp.feed(wire).status == Status::NoDataHeaderLimit);

    Limits bl;
    bl.max_body_bytes = 4u;
    HttpResponseParser blp(bl);
    CHECK(blp.feed("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
              .status == Status::NoDataBodyLimit);

    // Close-delimited body: complete only at EOF.
    HttpResponseParser close_p;
    fr = close_p.feed("HTTP/1.1 200 OK\r\n\r\nabc");
    CHECK(fr.status == Status::NeedMoreData);
    CHECK(!close_p.complete());
    std::string close_body;
    close_p.drain_body(&close_body);
    CHECK(close_body == "abc");
    CHECK(close_p.finish() == Status::Ok);
    CHECK(close_p.complete());

    Limits close_lim;
    close_lim.max_body_bytes = 2u;
    HttpResponseParser close_cap(close_lim);
    CHECK(close_cap.feed("HTTP/1.1 200 OK\r\n\r\nabc").status ==
          Status::NoDataBodyLimit);

    // Truncated Content-Length.
    HttpResponseParser trunc;
    CHECK(trunc.feed("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhe").status ==
          Status::NeedMoreData);
    CHECK(trunc.finish() == Status::NoDataTruncated);
    CHECK(trunc.failed());
    CHECK(trunc.feed("llo").status == Status::NoDataTruncated);

    // No-body statuses.
    HttpResponseParser no_body;
    fr = no_body.feed("HTTP/1.1 204 No Content\r\n\r\nNEXT");
    CHECK(fr.status == Status::Ok);
    CHECK(fr.consumed == 27u);
    CHECK(no_body.complete());
    HttpResponseParser not_modified;
    fr = not_modified.feed(
        "HTTP/1.1 304 Not Modified\r\nContent-Length: 5\r\n\r\nNEXT");
    CHECK(fr.status == Status::Ok);
    CHECK(not_modified.complete());
    std::printf("OK HTTP Content-Length/chunk-boundary/limits\n");
}

void test_http_chunked() {
    const std::string wire = make_chunked_response({"hello", " world"});
    for (const auto & pattern : boundary_patterns()) {
        const HttpRun r = run_http_chunks(wire, pattern);
        CHECK(r.feed_status == Status::Ok);
        CHECK(r.finish_status == Status::Ok);
        CHECK(r.status_code == 200);
        CHECK(r.chunked);
        CHECK(!r.headers.empty());
        CHECK(r.body == "hello world");
        CHECK(r.consumed == wire.size());
    }

    const std::string trailer_wire =
        "HTTP/1.1 200 OK\r\n"
        "Transfer-Encoding: chunked\r\n"
        "\r\n"
        "3\r\nabc\r\n"
        "0\r\n"
        "X-Trailer: yes\r\n"
        "X-Two: 2\r\n"
        "\r\n";
    for (const auto & pattern : boundary_patterns()) {
        const HttpRun r = run_http_chunks(trailer_wire, pattern);
        CHECK(r.feed_status == Status::Ok);
        CHECK(r.body == "abc");
        CHECK(r.trailers.size() == 2u);
        if (r.trailers.size() == 2u) {
            CHECK(r.trailers[0].name == "X-Trailer");
            CHECK(r.trailers[0].value == "yes");
            CHECK(r.trailers[1].value == "2");
        }
    }

    // Chunked body backpressure over a tiny queue.
    Limits lim;
    lim.max_queue_bytes = 3u;
    HttpResponseParser bp(lim);
    std::string body;
    const std::string small_wire =
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
    size_t pos = 0u;
    while (pos < small_wire.size()) {
        const FeedResult fr =
            bp.feed(small_wire.data() + pos, small_wire.size() - pos);
        pos += fr.consumed;
        bp.drain_body(&body);
        if (fr.status == Status::Backpressure) continue;
        if (fr.status == Status::Ok) break;
        CHECK(fr.status == Status::NeedMoreData);
        if (fr.consumed == 0u) break;
    }
    CHECK(bp.finish() == Status::Ok);
    CHECK(body == "Wikipedia");

    // Every proper prefix is truncated at EOF.
    const std::string prefix_wire = make_chunked_response({"hello", " world"});
    for (size_t cut = 0u; cut < prefix_wire.size(); ++cut) {
        HttpResponseParser p;
        const FeedResult fr =
            p.feed(prefix_wire.data(), cut);
        if (fr.status != Status::Ok) {
            CHECK(p.finish() == Status::NoDataTruncated);
        } else {
            CHECK(false);
        }
    }

    // Limits.
    const std::string oversize_chunk =
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "5\r\nhello\r\n0\r\n\r\n";
    Limits chunk_lim;
    chunk_lim.max_chunk_bytes = 4u;
    HttpResponseParser cp(chunk_lim);
    CHECK(cp.feed(oversize_chunk).status == Status::NoDataBodyLimit);

    Limits body_lim;
    body_lim.max_body_bytes = 5u;
    HttpResponseParser blp(body_lim);
    CHECK(blp.feed("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                   "3\r\nabc\r\n3\r\nxyz\r\n0\r\n\r\n")
              .status == Status::NoDataBodyLimit);

    // Malformed chunk framing.
    const std::vector<std::string> malformed = {
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "Z\r\nabc\r\n0\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "0x3\r\nabc\r\n0\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "3;ext=1\r\nabc\r\n0\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "3\r\nabcXX0\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "3\nabc\r\n0\r\n\r\n",
    };
    for (const std::string & bad : malformed) {
        HttpResponseParser p;
        const FeedResult fr = p.feed(bad);
        CHECK(fr.status == Status::NoDataMalformed);
        CHECK(p.failed());
    }
    const std::string forbidden_trailer =
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        "0\r\nContent-Length: 1\r\n\r\n";
    HttpResponseParser ftp;
    CHECK(ftp.feed(forbidden_trailer).status == Status::NoDataSmuggling);
    std::printf("OK HTTP chunked/trailers/truncation/limits\n");
}

void test_http_malformed_and_smuggling() {
    const std::vector<std::pair<std::string, Status>> cases = {
        {"HTTP/1.0 200 OK\r\n\r\n", Status::NoDataUnsupported},
        {"HTTP/1.1 99 Bad\r\n\r\n", Status::NoDataMalformed},
        {"HTTP/1.1 100 Continue\r\n\r\n", Status::NoDataUnsupported},
        {"HTTP/1.1 200OK\r\n\r\n", Status::NoDataMalformed},
        {"HTTP/1.1 200 OK\nContent-Length: 0\n\n",
         Status::NoDataMalformed},
        {"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nBareLF\n",
         Status::NoDataMalformed},
        {"HTTP/1.1 200 OK\r\nX: a\r\n b\r\n\r\n",
         Status::NoDataHeaderInjection},
        {"HTTP/1.1 200 OK\r\nBad Name: a\r\n\r\n",
         Status::NoDataHeaderInjection},
        {"HTTP/1.1 200 OK\r\nX-A: a\x01" "b\r\n\r\n",
         Status::NoDataHeaderInjection},
        {"HTTP/1.1 200 OK\r\nContent-Length : 0\r\n\r\n",
         Status::NoDataSmuggling},
        {"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n"
         "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
         Status::NoDataSmuggling},
        {"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n"
         "hello",
         Status::NoDataSmuggling},
        {"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
         "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
         Status::NoDataSmuggling},
        {"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n",
         Status::NoDataUnsupported},
        {"HTTP/1.1 200 OK\r\nContent-Length: +5\r\n\r\nhello",
         Status::NoDataMalformed},
        {"HTTP/1.1 200 OK\r\nContent-Length: 5, 5\r\n\r\nhello",
         Status::NoDataMalformed},
        {"HTTP/1.1 200 OK\r\nContent-Length: -1\r\n\r\n",
         Status::NoDataMalformed},
        {"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999999999\r\n\r\n",
         Status::NoDataMalformed},
        {"HTTP/1.1 200 OK\r\nContent-Length: \r\n\r\n",
         Status::NoDataMalformed},
        {"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n",
         Status::NoDataSmuggling},
        {"HTTP/1.1 204 No Content\r\nTransfer-Encoding: chunked\r\n\r\n",
         Status::NoDataSmuggling},
        {"HTTP/1.1 304 Not Modified\r\nTransfer-Encoding: chunked\r\n\r\n",
         Status::NoDataSmuggling},
    };
    for (const auto & c : cases) {
        HttpResponseParser p;
        const FeedResult fr = p.feed(c.first);
        CHECK(fr.status == c.second);
        CHECK(p.failed());
    }
    // NUL / DEL in a header line are rejected as injection.
    std::string nul_header("HTTP/1.1 200 OK\r\nX-A: a");
    nul_header.push_back('\0');
    nul_header += "b\r\n\r\n";
    HttpResponseParser np;
    CHECK(np.feed(nul_header).status == Status::NoDataHeaderInjection);
    std::string del_header("HTTP/1.1 200 OK\r\nX-A: a");
    del_header.push_back('\x7f');
    del_header += "\r\n\r\n";
    HttpResponseParser dp;
    CHECK(dp.feed(del_header).status == Status::NoDataHeaderInjection);
    // Header value CRLF injection is structurally two headers (not a field
    // break in HTTP), while the server-side writer rejects it.
    std::string out;
    CHECK(append_http_header("X-A", "a\r\nX-B: b", &out) ==
          Status::NoDataHeaderInjection);
    CHECK(out.empty());
    std::printf("OK HTTP malformed/smuggling/injection\n");
}

void test_response_mapping() {
    ResponseMapping m = map_http_response(200, "anything");
    CHECK(m.status == Status::Ok);
    CHECK(m.token == "OK");
    CHECK(!m.retryable);

    m = map_http_response(503, "NODATA:model-loading\n");
    CHECK(m.status == Status::NoDataUnavailable);
    CHECK(m.token == "NODATA:model-loading");
    CHECK(m.nodata_reason == "model-loading");
    CHECK(m.retryable);
    CHECK(m.typed_nodata);
    CHECK(status_is_nodata(m.status));

    m = map_http_response(503, "  NODATA:queue_full.v2 \r\n");
    CHECK(m.token == "NODATA:queue_full.v2");
    CHECK(m.typed_nodata);

    m = map_http_response(503, "NODATA:not valid reason");
    CHECK(m.status == Status::NoDataUnavailable);
    CHECK(m.token == "NODATA:http-503");
    CHECK(!m.typed_nodata);
    CHECK(m.retryable);

    m = map_http_response(503, "");
    CHECK(m.token == "NODATA:http-503");
    CHECK(!m.typed_nodata);

    m = map_http_response(429, "");
    CHECK(m.status == Status::NoDataHttpStatus);
    CHECK(m.token == "NODATA:http-429");
    CHECK(m.retryable);

    m = map_http_response(502, "");
    CHECK(m.token == "NODATA:http-502");
    CHECK(m.retryable);
    m = map_http_response(504, "");
    CHECK(m.token == "NODATA:http-504");
    CHECK(m.retryable);
    m = map_http_response(500, "");
    CHECK(m.status == Status::NoDataHttpStatus);
    CHECK(m.token == "NODATA:http-500");
    CHECK(!m.retryable);

    m = map_http_response(400, "");
    CHECK(m.status == Status::RedHttpStatus);
    CHECK(m.token == "RED:http-400");
    CHECK(!m.retryable);
    m = map_http_response(302, "");
    CHECK(m.status == Status::RedHttpStatus);
    CHECK(m.token == "RED:http-302");
    m = map_http_response(99, "");
    CHECK(m.status == Status::NoDataProtocol);
    CHECK(m.token == "NODATA:http-status-invalid");

    // End-to-end 503 response parsing + typed body mapping.
    const std::string body = "NODATA:model-loading\n";
    const std::string wire =
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Content-Type: text/plain\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "\r\n" + body;
    const HttpRun r = run_http_chunks(wire, {1u});
    CHECK(r.feed_status == Status::Ok);
    CHECK(r.status_code == 503);
    CHECK(r.body == body);
    m = map_http_response(r.status_code, r.body);
    CHECK(m.token == "NODATA:model-loading");
    CHECK(m.typed_nodata);
    CHECK(m.retryable);
    std::printf("OK response status/error mapping (503 typed NODATA)\n");
}

void test_sse_parser_writer() {
    const std::string sse =
        ": comment\r\n"
        "event: token\r\n"
        "data: line1\r\n"
        "data: line2\r\n"
        "id: 7\r\n"
        "retry: 1500\r\n"
        "\r\n"
        ": keepalive\r\n"
        "\r\n"
        "data: hello\r\n"
        "\r\n"
        "event: done\r\n"
        "data:\r\n"
        "\r\n";
    for (const auto & pattern : boundary_patterns()) {
        const SseRun r = run_sse_chunks(sse, pattern);
        CHECK(r.feed_status == Status::Ok);
        CHECK(r.finish_status == Status::Ok);
        CHECK(r.consumed == sse.size());
        CHECK(r.events.size() == 3u);
        if (r.events.size() == 3u) {
            CHECK(r.events[0].event == "token");
            CHECK(r.events[0].data == "line1\nline2");
            CHECK(r.events[0].has_id);
            CHECK(r.events[0].id == "7");
            CHECK(r.events[0].has_retry);
            CHECK(r.events[0].retry_ms == 1500u);
            CHECK(r.events[1].event == "message");
            CHECK(r.events[1].data == "hello");
            CHECK(!r.events[1].has_id);
            CHECK(!r.events[1].has_retry);
            CHECK(r.events[2].event == "done");
            CHECK(r.events[2].data.empty());
        }
        CHECK(r.last_id == "7");
        CHECK(r.retry_ms == 1500u);
        CHECK(r.has_retry);
    }

    // LF and CR-only line endings; CRLF split exactly across feed calls.
    const std::string lf = "data: a\ndata: b\n\n";
    const std::string cr = "data: a\rdata: b\r\r";
    const SseRun lfr = run_sse_chunks(lf, {1u});
    const SseRun crr = run_sse_chunks(cr, {1u});
    CHECK(lfr.events.size() == 1u && lfr.events[0].data == "a\nb");
    CHECK(crr.events.size() == 1u && crr.events[0].data == "a\nb");

    SseParser split;
    FeedResult fr = split.feed("data: a\r");
    CHECK(fr.status == Status::Ok);
    fr = split.feed("\n\r");
    CHECK(fr.status == Status::Ok);
    fr = split.feed("\n");
    CHECK(fr.status == Status::Ok);
    SseEvent ev;
    CHECK(split.pop_event(&ev));
    CHECK(ev.data == "a");
    CHECK(!split.pop_event(&ev));
    split.feed("data: b\r\n\r\n");
    CHECK(split.pop_event(&ev));
    CHECK(ev.data == "b");

    // Comments and retry-only blocks do not dispatch.
    SseParser meta;
    meta.feed(": hello\nretry: 250\n\nid: 9\n\n");
    CHECK(meta.queued_events() == 0u);
    CHECK(meta.last_event_id() == "9");
    CHECK(meta.retry_ms() == 250u);
    meta.feed("data: x\n\n");
    CHECK(meta.pop_event(&ev));
    CHECK(ev.data == "x");
    CHECK(!ev.has_id); // id line was on a previous data-less block
    CHECK(!ev.has_retry);

    // Invalid retry ignored.
    SseParser bad_retry;
    bad_retry.feed("retry: abc\ndata: x\n\n");
    CHECK(bad_retry.retry_ms() == 0u);
    CHECK(bad_retry.pop_event(&ev));
    CHECK(ev.data == "x");
    CHECK(!ev.has_retry);

    // Finish discards an incomplete trailing event.
    SseParser inc;
    inc.feed("data: pending\n");
    CHECK(inc.finish() == Status::Ok);
    CHECK(inc.queued_events() == 0u);
    CHECK(inc.feed("data: ignored\n\n").status == Status::NoDataProtocol);

    // Frame limits and injection.
    Limits line_lim;
    line_lim.max_sse_line_bytes = 10u;
    SseParser lp(line_lim);
    CHECK(lp.feed("data: 1234567890\n\n").status == Status::NoDataFrameLimit);

    Limits event_lim;
    event_lim.max_sse_event_bytes = 5u;
    SseParser ep(event_lim);
    CHECK(ep.feed("data: 123456\n\n").status == Status::NoDataFrameLimit);

    // Exact decoded-size cap: writer/parser agree, one over is rejected.
    Limits exact_lim;
    exact_lim.max_sse_event_bytes = 4u;
    exact_lim.max_sse_line_bytes = 64u;
    SseEvent exact;
    exact.data = "abcd";
    std::string exact_wire;
    CHECK(write_sse_event(exact, &exact_wire, exact_lim) == Status::Ok);
    SseParser exact_p(exact_lim);
    CHECK(exact_p.feed(exact_wire).status == Status::Ok);
    CHECK(exact_p.pop_event(&ev));
    CHECK(ev.data == "abcd");
    SseParser over_p(exact_lim);
    CHECK(over_p.feed("data: abcde\n\n").status == Status::NoDataFrameLimit);
    // Multi-line decoded data "ab\ncd" is 5 bytes and includes the separator.
    Limits multi_lim;
    multi_lim.max_sse_event_bytes = 5u;
    SseParser multi_p(multi_lim);
    CHECK(multi_p.feed("data: ab\ndata: cd\n\n").status == Status::Ok);
    CHECK(multi_p.pop_event(&ev));
    CHECK(ev.data == "ab\ncd");
    Limits multi_lim_small;
    multi_lim_small.max_sse_event_bytes = 4u;
    SseParser multi_small(multi_lim_small);
    CHECK(multi_small.feed("data: ab\ndata: cd\n\n").status ==
          Status::NoDataFrameLimit);

    SseParser inj;
    std::string nul = "data: a";
    nul.push_back('\0');
    nul += "b\n\n";
    CHECK(inj.feed(nul).status == Status::NoDataFieldInjection);
    SseParser inj2;
    CHECK(inj2.feed("data: a\x0b" "b\n\n").status ==
          Status::NoDataFieldInjection);

    // Queue frame cap backpressure.
    Limits qf;
    qf.max_queue_frames = 1u;
    SseParser qp(qf);
    const std::string two = "data: one\n\ndata: two\n\n";
    fr = qp.feed(two);
    CHECK(fr.status == Status::Backpressure);
    CHECK(fr.consumed == 11u);
    CHECK(qp.queued_events() == 1u);
    CHECK(qp.pop_event(&ev));
    CHECK(ev.data == "one");
    fr = qp.feed(two.substr(fr.consumed));
    CHECK(fr.status == Status::Ok);
    CHECK(qp.pop_event(&ev));
    CHECK(ev.data == "two");

    // Queue byte cap (one event cannot ever fit).
    Limits qb;
    qb.max_queue_bytes = 10u;
    SseParser qbp(qb);
    CHECK(qbp.feed("data: abc\n\n").status == Status::NoDataQueueLimit);

    // Pause/resume/cancel/disconnect.
    SseParser gate;
    gate.pause();
    CHECK(gate.feed("data: x\n\n").status == Status::Paused);
    gate.resume();
    CHECK(gate.feed("data: x\n\n").status == Status::Ok);
    gate.pause();
    gate.cancel();
    CHECK(gate.feed("data: y\n\n").status == Status::Cancelled);
    CHECK(gate.pop_event(&ev) == false);
    gate.reset();
    gate.disconnect();
    CHECK(gate.feed("data: y\n\n").status == Status::Disconnected);

    // Writer validation and round-trip.
    SseEvent good;
    good.event = "token";
    good.data = "first line\nsecond line";
    good.has_id = true;
    good.id = "evt-42";
    good.has_retry = true;
    good.retry_ms = 777u;
    std::string encoded;
    CHECK(write_sse_event(good, &encoded) == Status::Ok);
    CHECK(encoded.find("event: token\n") != std::string::npos);
    CHECK(encoded.find("id: evt-42\n") != std::string::npos);
    CHECK(encoded.find("retry: 777\n") != std::string::npos);
    CHECK(encoded.find("data: first line\ndata: second line\n\n") !=
          std::string::npos);
    SseEvent empty_data;
    CHECK(write_sse_event(empty_data, &encoded) == Status::Ok);

    SseParser round;
    for (const auto & pattern : boundary_patterns()) {
        SseParser rp;
        size_t pos = 0u;
        size_t ci = 0u;
        while (pos < encoded.size()) {
            size_t take = encoded.size() - pos;
            if (!pattern.empty()) {
                take = std::min(take, pattern[ci % pattern.size()]);
            }
            if (take == 0u) take = encoded.size() - pos;
            const FeedResult r = rp.feed(encoded.data() + pos, take);
            pos += r.consumed;
            ++ci;
            if (r.status != Status::Ok) break;
        }
        SseEvent first;
        SseEvent second;
        CHECK(rp.pop_event(&first));
        CHECK(rp.pop_event(&second));
        CHECK(same_event(first, good));
        CHECK(second.event == "message");
        CHECK(second.data.empty());
        CHECK(!second.has_id);
        CHECK(!second.has_retry);
        CHECK(rp.finish() == Status::Ok);
    }
    (void) round;

    SseEvent bad = good;
    bad.data = "a\rb";
    std::string o;
    CHECK(write_sse_event(bad, &o) == Status::NoDataFieldInjection);
    CHECK(o.empty());
    bad = good;
    bad.event = "x\nInjected: 1";
    CHECK(write_sse_event(bad, &o) == Status::NoDataFieldInjection);
    bad = good;
    bad.id = "a\r\nb";
    CHECK(write_sse_event(bad, &o) == Status::NoDataFieldInjection);
    bad = good;
    bad.data = std::string("a\0b", 3u);
    CHECK(write_sse_event(bad, &o) == Status::NoDataFieldInjection);
    Limits wl;
    wl.max_sse_event_bytes = 4u;
    bad = good;
    bad.data = "12345";
    CHECK(write_sse_event(bad, &o, wl) == Status::NoDataFrameLimit);
    Limits wline;
    wline.max_sse_line_bytes = 8u;
    bad = good;
    bad.data = "abcdef";
    bad.has_id = false;
    bad.has_retry = false;
    bad.event = "message";
    CHECK(write_sse_event(bad, &o, wline) == Status::NoDataFrameLimit);
    std::printf("OK SSE parser/writer/comments/retry/backpressure\n");
}

void test_ndjson_parser_writer() {
    const std::vector<std::string> frames = {
        "{\"a\":1}",
        "[1,2,{\"b\":\"x\"}]",
        "\"str\"",
        "42",
        "true",
        "null",
    };
    std::string wire;
    for (const std::string & frame : frames) {
        CHECK(write_ndjson_frame(frame, &wire) == Status::Ok);
    }
    CHECK(wire.size() > 20u);
    for (const auto & pattern : boundary_patterns()) {
        const NdjsonRun r = run_ndjson_chunks(wire, pattern);
        CHECK(r.feed_status == Status::Ok);
        CHECK(r.finish_status == Status::Ok);
        CHECK(r.consumed == wire.size());
        CHECK(r.frames == frames);
    }

    // CRLF works across chunk boundaries.
    const std::string crlf = "{\"a\":1}\r\n{\"b\":2}\r\n";
    for (const auto & pattern : boundary_patterns()) {
        const NdjsonRun r = run_ndjson_chunks(crlf, pattern);
        CHECK(r.feed_status == Status::Ok);
        CHECK(r.finish_status == Status::Ok);
        CHECK(r.frames.size() == 2u);
        if (r.frames.size() == 2u) {
            CHECK(r.frames[0] == "{\"a\":1}");
            CHECK(r.frames[1] == "{\"b\":2}");
        }
    }

    // Truncated trailing line and bare CR.
    NdjsonParser trunc;
    CHECK(trunc.feed("{\"a\":1}").status == Status::Ok);
    CHECK(trunc.finish() == Status::NoDataTruncated);
    CHECK(trunc.failed());
    NdjsonParser cr;
    CHECK(cr.feed("{\"a\":1}\rx").status == Status::NoDataMalformed);
    NdjsonParser tr_cr;
    CHECK(tr_cr.feed("{\"a\":1}\r").status == Status::Ok);
    CHECK(tr_cr.finish() == Status::NoDataTruncated);

    // Malformed lines.
    const std::vector<std::string> malformed = {
        "\n",
        "{\"a\":1}\n\n",
        "{bad}\n",
        "{\"a\":1} trailing\n",
        "01\n",
        "[1,]\n",
    };
    for (const std::string & bad : malformed) {
        NdjsonParser p;
        const FeedResult fr = p.feed(bad);
        CHECK(fr.status == Status::NoDataMalformed);
        CHECK(p.failed());
    }
    NdjsonParser nulinj;
    std::string nul = "{\"a\":\"x";
    nul.push_back('\0');
    nul += "\"}\n";
    CHECK(nulinj.feed(nul).status == Status::NoDataFieldInjection);
    NdjsonParser delinj;
    CHECK(delinj.feed("{\"a\":1}\x7f\n").status ==
          Status::NoDataFieldInjection);

    // Depth bound.
    std::string deep;
    for (int i = 0; i < 65; ++i) deep.push_back('[');
    deep += "0";
    for (int i = 0; i < 65; ++i) deep.push_back(']');
    deep += "\n";
    NdjsonParser dp;
    CHECK(dp.feed(deep).status == Status::NoDataMalformed);

    // Line limit.
    Limits line_lim;
    line_lim.max_ndjson_line_bytes = 5u;
    NdjsonParser lp(line_lim);
    CHECK(lp.feed("{\"a\":1}\n").status == Status::NoDataFrameLimit);

    // Queue frame cap backpressure.
    Limits qf;
    qf.max_queue_frames = 1u;
    NdjsonParser qp(qf);
    const std::string two = "{\"a\":1}\n{\"b\":2}\n";
    FeedResult fr = qp.feed(two);
    CHECK(fr.status == Status::Backpressure);
    CHECK(fr.consumed == 8u);
    CHECK(qp.queued_frames() == 1u);
    NdjsonFrame frame;
    CHECK(qp.pop_frame(&frame));
    CHECK(frame.json == "{\"a\":1}");
    fr = qp.feed(two.substr(fr.consumed));
    CHECK(fr.status == Status::Ok);
    CHECK(qp.pop_frame(&frame));
    CHECK(frame.json == "{\"b\":2}");

    // Queue byte cap.
    Limits qb;
    qb.max_queue_bytes = 3u;
    NdjsonParser qbp(qb);
    CHECK(qbp.feed("{\"a\":1}\n").status == Status::NoDataQueueLimit);

    // Pause/resume/cancel/disconnect.
    NdjsonParser gate;
    gate.pause();
    CHECK(gate.feed("1\n").status == Status::Paused);
    gate.resume();
    CHECK(gate.feed("1\n").status == Status::Ok);
    gate.pause();
    gate.cancel();
    CHECK(gate.feed("2\n").status == Status::Cancelled);
    CHECK(!gate.pop_frame(&frame));
    gate.reset();
    gate.disconnect();
    CHECK(gate.feed("2\n").status == Status::Disconnected);

    // Finish then feed.
    NdjsonParser fin;
    CHECK(fin.feed("1\n").status == Status::Ok);
    CHECK(fin.finish() == Status::Ok);
    CHECK(fin.feed("2\n").status == Status::NoDataProtocol);
    CHECK(fin.pop_frame(&frame));
    CHECK(frame.json == "1");

    // Writer validation.
    std::string o;
    CHECK(write_ndjson_frame("", &o) == Status::NoDataMalformed);
    CHECK(write_ndjson_frame("{bad}", &o) == Status::NoDataMalformed);
    CHECK(write_ndjson_frame("{\"a\":1}\n", &o) ==
          Status::NoDataFieldInjection);
    CHECK(write_ndjson_frame(std::string("{\"a\":1}\0", 8u), &o) ==
          Status::NoDataFieldInjection);
    CHECK(write_ndjson_frame("{\"a\":1}\x7f", &o) ==
          Status::NoDataFieldInjection);
    CHECK(write_ndjson_frame("{\"a\":1} x", &o) == Status::NoDataMalformed);
    Limits wl;
    wl.max_ndjson_line_bytes = 4u;
    CHECK(write_ndjson_frame("12345", &o, wl) == Status::NoDataFrameLimit);
    CHECK(o.empty());
    CHECK(write_ndjson_frame("[1,2]", &o) == Status::Ok);
    CHECK(o == "[1,2]\n");
    std::printf("OK NDJSON parser/writer/JSON validation/backpressure\n");
}

void test_watchdog() {
    TimeoutPolicy p;
    p.header_ticks = 10u;
    p.idle_ticks = 4u;
    p.total_ticks = 30u;
    p.keepalive_interval_ticks = 3u;
    StreamWatchdog wd(p);
    CHECK(!wd.active());
    CHECK(wd.check(1000u) == Status::Ok);
    CHECK(!wd.keepalive_due(1000u));
    wd.start(100u);
    CHECK(wd.active());
    CHECK(wd.check(103u) == Status::Ok);
    CHECK(wd.keepalive_due(103u));
    CHECK(!wd.keepalive_due(102u));
    wd.note_keepalive_sent(103u);
    CHECK(!wd.keepalive_due(105u));
    CHECK(wd.keepalive_due(106u));
    CHECK(wd.check(104u) == Status::NoDataTimeoutIdle);
    wd.note_activity(104u);
    CHECK(wd.check(104u) == Status::Ok);
    wd.note_headers_complete(104u);
    CHECK(wd.headers_complete());
    CHECK(wd.check(110u) == Status::NoDataTimeoutIdle);
    wd.note_activity(110u);
    CHECK(wd.check(110u) == Status::Ok);
    wd.stop();
    CHECK(!wd.active());
    CHECK(wd.check(10000u) == Status::Ok);
    CHECK(!wd.keepalive_due(10000u));

    TimeoutPolicy hp;
    hp.header_ticks = 10u;
    hp.idle_ticks = 0u;
    hp.total_ticks = 0u;
    hp.keepalive_interval_ticks = 0u;
    StreamWatchdog header_wd(hp);
    header_wd.start(0u);
    CHECK(header_wd.check(9u) == Status::Ok);
    CHECK(header_wd.check(10u) == Status::NoDataTimeoutHeader);
    header_wd.note_headers_complete(5u);
    CHECK(header_wd.check(10u) == Status::Ok);

    TimeoutPolicy tp;
    tp.header_ticks = 0u;
    tp.idle_ticks = 0u;
    tp.total_ticks = 30u;
    tp.keepalive_interval_ticks = 0u;
    StreamWatchdog total_wd(tp);
    total_wd.start(0u);
    CHECK(total_wd.check(29u) == Status::Ok);
    CHECK(total_wd.check(30u) == Status::NoDataTimeoutTotal);

    TimeoutPolicy disabled;
    disabled.header_ticks = 0u;
    disabled.idle_ticks = 0u;
    disabled.total_ticks = 0u;
    disabled.keepalive_interval_ticks = 0u;
    StreamWatchdog off(disabled);
    off.start(0u);
    CHECK(off.check(100000u) == Status::Ok);
    CHECK(!off.keepalive_due(100000u));
    CHECK(std::string(status_token(Status::NoDataTimeoutHeader)) ==
          "NODATA:timeout-header");
    CHECK(std::string(status_token(Status::NoDataTimeoutIdle)) ==
          "NODATA:timeout-idle");
    CHECK(std::string(status_token(Status::NoDataTimeoutTotal)) ==
          "NODATA:timeout-total");
    std::printf("OK logical-tick timeouts/keepalive\n");
}

void test_composition() {
    // Server seam: SSE events over chunked HTTP, byte-by-byte into parsers.
    SseEvent e1;
    e1.event = "token";
    e1.data = "{\"delta\":\"hel\"}";
    e1.has_id = true;
    e1.id = "1";
    SseEvent e2;
    e2.event = "done";
    e2.data = "{\"delta\":\"lo\"}";
    std::string sse;
    CHECK(write_sse_event(e1, &sse) == Status::Ok);
    CHECK(write_sse_event(e2, &sse) == Status::Ok);
    std::vector<std::string> body_chunks;
    for (size_t i = 0u; i < sse.size(); i += 11u) {
        body_chunks.push_back(sse.substr(i, std::min<size_t>(11u, sse.size() - i)));
    }
    const std::string http_wire =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Transfer-Encoding: chunked\r\n"
        "\r\n" +
        [&]() {
            std::string chunks;
            for (const std::string & c : body_chunks) {
                chunks += hex_size(c.size()) + "\r\n" + c + "\r\n";
            }
            chunks += "0\r\n\r\n";
            return chunks;
        }();
    Limits lim;
    HttpResponseParser hp(lim);
    SseParser sp(lim);
    std::vector<SseEvent> got;
    size_t pos = 0u;
    while (pos < http_wire.size()) {
        const FeedResult fr = hp.feed(http_wire.data() + pos, 1u);
        CHECK(fr.status == Status::Ok || fr.status == Status::NeedMoreData);
        if (fr.status != Status::Ok && fr.status != Status::NeedMoreData) break;
        pos += fr.consumed;
        std::string body_piece;
        hp.drain_body(&body_piece);
        if (!body_piece.empty()) {
            CHECK(sp.feed(body_piece).status == Status::Ok);
        }
        SseEvent ev;
        while (sp.pop_event(&ev)) got.push_back(ev);
        if (fr.status == Status::Ok) break;
    }
    CHECK(hp.complete());
    CHECK(hp.finish() == Status::Ok);
    CHECK(sp.finish() == Status::Ok);
    CHECK(got.size() == 2u);
    if (got.size() == 2u) {
        CHECK(same_event(got[0], e1));
        CHECK(same_event(got[1], e2));
    }

    // Same parsed events via whole wire vs byte-by-byte give same transcript.
    const SseRun whole = run_sse_chunks(sse, {});
    const SseRun byte = run_sse_chunks(sse, {1u});
    CHECK(whole.events.size() == byte.events.size());
    Transcript tw;
    Transcript tb;
    for (const SseEvent & ev : whole.events) {
        CHECK(tw.append_event(ev) == Status::Ok);
    }
    for (const SseEvent & ev : byte.events) {
        CHECK(tb.append_event(ev) == Status::Ok);
    }
    CHECK(tw.digest_sha256() == tb.digest_sha256());

    // NDJSON over chunked HTTP as a second composition seam.
    std::string ndjson;
    CHECK(write_ndjson_frame("{\"delta\":1}", &ndjson) == Status::Ok);
    CHECK(write_ndjson_frame("{\"delta\":2}", &ndjson) == Status::Ok);
    const std::string ndjson_http =
        make_chunked_response({ndjson.substr(0u, 5u),
                               ndjson.substr(5u, ndjson.size() - 5u)});
    const HttpRun nr = run_http_chunks(ndjson_http, {1u});
    CHECK(nr.feed_status == Status::Ok);
    CHECK(nr.body == ndjson);
    const NdjsonRun nrr = run_ndjson_chunks(nr.body, {1u});
    CHECK(nrr.frames.size() == 2u);
    if (nrr.frames.size() == 2u) {
        CHECK(nrr.frames[0] == "{\"delta\":1}");
        CHECK(nrr.frames[1] == "{\"delta\":2}");
    }
    std::printf("OK composition (HTTP chunked -> SSE/NDJSON) + digest invariance\n");
}

} // namespace

int main() {
    std::printf("R173 http_stream synthetic test suite (classical CPU, no-quantum)\n");
    test_identity_and_status();
    test_validation();
    test_sha_and_transcript();
    test_http_content_length_and_chunk_invariance();
    test_http_chunked();
    test_http_malformed_and_smuggling();
    test_response_mapping();
    test_sse_parser_writer();
    test_ndjson_parser_writer();
    test_watchdog();
    test_composition();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d checks\n", g_failures);
        return 1;
    }
    std::printf("PASS: all R173 checks\n");
    return 0;
}
