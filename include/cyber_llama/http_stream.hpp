// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module http_stream; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic HTTP/SSE/NDJSON streaming transport prototype
// (clean-room, R173).
//
// Standalone, socket-free C++17 framing and backpressure layer for local
// inference streaming. Every parser is an incremental byte fed state machine:
// input may arrive one byte at a time or in arbitrary chunks without changing
// the parsed result.
//
// Components:
//   * strict bounded HTTP/1.1 response parser: status line, headers,
//     Content-Length, chunked transfer coding (with bounded trailers), body
//     queue, pause/resume/backpressure, cancel/disconnect, EOF validation;
//   * SSE event parser and writer: data/event/id/retry fields, multi-line data,
//     comments, CR/LF/CRLF endings and chunk-boundary-safe incremental feed;
//   * NDJSON frame reader/writer with strict single-line JSON value validation;
//   * bounded byte/frame queues with explicit pause/resume and backpressure;
//   * logical-tick keepalive and header/idle/total timeout watchdog;
//   * HTTP status/error mapping, including 503 typed `NODATA:<reason>` bodies;
//   * injection-safe header/body field validation and atomic header writer;
//   * self-contained FIPS 180-4 SHA-256 and canonical length-prefixed transcript
//     digest builder for deterministic receipts.
//
// No sockets, wall clock, randomness, filesystem, external libraries or
// secrets are used. All logic is classical scalar CPU computation: no quantum,
// plasma or physical-spacetime claim is made. Test fixtures are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace http_stream {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::string_view kTranscriptDomain =
    "cyber-llama-http-stream-transcript/1";

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating prototype/synthetic scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NeedMoreData = 1,
    Paused = 2,
    Backpressure = 3,
    Cancelled = 4,
    Disconnected = 5,
    NoDataEmpty = -1,
    NoDataMalformed = -2,
    NoDataTruncated = -3,
    NoDataHeaderLimit = -4,
    NoDataBodyLimit = -5,
    NoDataFrameLimit = -6,
    NoDataQueueLimit = -7,
    NoDataHeaderInjection = -8,
    NoDataSmuggling = -9,
    NoDataUnsupported = -10,
    NoDataProtocol = -11,
    NoDataTimeoutHeader = -12,
    NoDataTimeoutIdle = -13,
    NoDataTimeoutTotal = -14,
    NoDataHttpStatus = -15,
    NoDataUnavailable = -16,
    NoDataFieldInjection = -17,
    RedHttpStatus = -20,
    RedTamper = -21,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", a framing state, "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------

struct Limits {
    size_t max_header_bytes = 16384u;       // status line + headers + trailers
    size_t max_header_line_bytes = 4096u;   // one status/header/chunk-size line
    uint32_t max_header_count = 64u;        // header + trailer fields
    size_t max_body_bytes = 1u << 20;       // decoded body cap (1 MiB)
    size_t max_chunk_bytes = 1u << 18;      // one chunk data size (256 KiB)
    size_t max_sse_line_bytes = 8192u;      // one SSE line
    size_t max_sse_event_bytes = 65536u;    // accumulated data bytes per event
    size_t max_ndjson_line_bytes = 65536u;  // one JSON line
    size_t max_queue_bytes = 1u << 20;      // queued body or frame bytes
    uint32_t max_queue_frames = 128u;       // queued SSE/NDJSON frames
};

struct FeedResult {
    Status status = Status::Ok;
    size_t consumed = 0u;
};

// ---------------------------------------------------------------------------
// Field validation / safe header writer
// ---------------------------------------------------------------------------

bool is_http_token(std::string_view value) noexcept;

// RFC 7230 token name; rejects empty, whitespace, ':', CR, LF, NUL, CTL.
Status validate_header_name(std::string_view name, size_t max_bytes = 128u,
                            std::string * detail = nullptr);
// Visible ASCII plus SP/HTAB; rejects CR, LF, NUL, other CTL, DEL.
Status validate_header_value(std::string_view value, size_t max_bytes = 8192u,
                             std::string * detail = nullptr);
// Body field text. Rejects CR always, NUL/CTL/DEL, optional LF/tab. Bytes
// >= 0x80 pass through (UTF-8 semantic validation is a caller concern).
Status validate_body_field(std::string_view value, size_t max_bytes,
                           bool allow_newline = false, bool allow_tab = true,
                           std::string * detail = nullptr);
// Strict single JSON value (object/array/string/number/true/false/null), bounded
// nesting depth. Raw CR/LF outside JSON whitespace and raw control bytes inside
// strings are rejected. Bytes >= 0x80 pass through.
bool validate_json_text(std::string_view text, uint32_t max_depth = 64u,
                        std::string * detail = nullptr);
// Validates name/value and appends "Name: value\r\n" atomically.
Status append_http_header(std::string_view name, std::string_view value,
                          std::string * out, const Limits & limits = {});

// ---------------------------------------------------------------------------
// Bounded byte queue (used by the HTTP body reader; also useful directly)
// ---------------------------------------------------------------------------

class BoundedByteQueue {
  public:
    explicit BoundedByteQueue(size_t max_bytes = 0u);

    // Appends as much as fits; returns bytes accepted (0 when full or size 0).
    size_t push_some(const char * data, size_t size);
    // Copies up to max_bytes out and removes them; returns bytes removed.
    size_t pop(char * out, size_t max_bytes);
    // Removes up to max_bytes; returns bytes removed.
    size_t discard(size_t max_bytes);
    void clear() noexcept;

    size_t size() const noexcept;
    size_t capacity() const noexcept;
    size_t free_space() const noexcept;
    bool empty() const noexcept;
    bool full() const noexcept;

  private:
    std::string buffer_;
    size_t read_offset_ = 0u;
    size_t max_bytes_ = 0u;
    void compact_if_needed();
};

// ---------------------------------------------------------------------------
// Strict bounded HTTP/1.1 response parser
// ---------------------------------------------------------------------------

struct HttpHeader {
    std::string name;
    std::string value;
};

class HttpResponseParser {
  public:
    explicit HttpResponseParser(const Limits & limits = Limits{});

    // Incremental feed. consumed is the accepted prefix. Returns:
    //   Ok           response complete (trailing keepalive bytes unconsumed)
    //   NeedMoreData all supplied bytes consumed, response incomplete
    //   Backpressure body queue full; caller must drain then re-feed remaining
    //   Paused       explicit pause active; nothing consumed
    //   errors       latched failure, nothing further accepted
    FeedResult feed(std::string_view bytes);
    FeedResult feed(const char * data, size_t size);

    // Caller signals transport EOF. Completes close-delimited bodies; rejects
    // truncated status/headers/Content-Length/chunked bodies.
    Status finish();

    // Full parser reset (new response on a kept-alive connection).
    void reset();
    void pause();
    void resume();
    void cancel();
    void disconnect();

    bool paused() const noexcept;
    bool cancelled() const noexcept;
    bool disconnected() const noexcept;
    bool failed() const noexcept;
    Status failure_status() const noexcept;
    bool headers_complete() const noexcept;
    bool complete() const noexcept;

    int status_code() const noexcept;
    const std::string & reason_phrase() const noexcept;
    bool chunked() const noexcept;
    bool has_content_length() const noexcept;
    uint64_t content_length() const noexcept;
    uint64_t body_bytes_received() const noexcept;
    const std::vector<HttpHeader> & headers() const noexcept;
    const std::vector<HttpHeader> & trailers() const noexcept;
    const std::string * find_header(std::string_view name) const noexcept;

    size_t body_available() const noexcept;
    size_t body_queue_capacity() const noexcept;
    bool body_queue_full() const noexcept;
    // Copies up to max_bytes from the body queue into out (returns count).
    size_t take_body(char * out, size_t max_bytes);
    // Appends up to max_bytes (or all when max_bytes is omitted) to out.
    size_t drain_body(std::string * out, size_t max_bytes);
    size_t drain_body(std::string * out);

  private:
    enum class ParseState : uint8_t {
        StatusLine = 0,
        Headers = 1,
        BodyContentLength = 2,
        BodyUntilClose = 3,
        ChunkSize = 4,
        ChunkData = 5,
        ChunkDataCrlf = 6,
        ChunkTrailers = 7,
        Complete = 8,
    };

    Limits limits_;
    BoundedByteQueue body_;
    ParseState state_ = ParseState::StatusLine;
    bool headers_complete_ = false;
    bool complete_ = false;
    bool failed_ = false;
    Status failure_status_ = Status::Ok;
    bool paused_ = false;
    bool cancelled_ = false;
    bool disconnected_ = false;

    std::string line_buf_;
    bool line_saw_cr_ = false;
    uint64_t header_bytes_ = 0u;
    uint32_t header_count_ = 0u;

    int status_code_ = 0;
    std::string reason_;
    std::vector<HttpHeader> headers_;
    std::vector<HttpHeader> trailers_;
    bool chunked_ = false;
    bool has_content_length_ = false;
    uint64_t content_length_ = 0u;
    uint64_t body_bytes_received_ = 0u;
    uint64_t body_remaining_ = 0u;
    uint8_t chunk_crlf_pos_ = 0u;

    Status fail(Status status) noexcept;
    Status gate_status() const noexcept;
    Status carry_line_byte(char c, bool count_header_bytes, bool chunk_line);
    Status handle_complete_line();
    Status parse_status_line(std::string_view line);
    Status parse_header_line(std::string_view line, bool trailer);
    Status finalize_headers();
    Status parse_chunk_size_line(std::string_view line);
};

// ---------------------------------------------------------------------------
// SSE event parser / writer
// ---------------------------------------------------------------------------

struct SseEvent {
    std::string event = "message";
    std::string data;
    std::string id;
    uint64_t retry_ms = 0u;
    bool has_id = false;
    bool has_retry = false;
};

class SseParser {
  public:
    explicit SseParser(const Limits & limits = Limits{});

    // Incremental feed. Ok means all supplied bytes were consumed (or the
    // frame queue filled exactly at the end); Backpressure means the caller
    // must pop events before feeding the unconsumed suffix again.
    FeedResult feed(std::string_view bytes);
    FeedResult feed(const char * data, size_t size);

    // Orderly EOF. Per SSE semantics, an incomplete trailing event is
    // discarded (never dispatched).
    Status finish();
    void reset();
    void pause();
    void resume();
    void cancel();
    void disconnect();

    bool paused() const noexcept;
    bool cancelled() const noexcept;
    bool disconnected() const noexcept;
    bool failed() const noexcept;
    Status failure_status() const noexcept;
    bool finished() const noexcept;

    bool pop_event(SseEvent * out);
    size_t queued_events() const noexcept;
    size_t queued_bytes() const noexcept;
    bool queue_full() const noexcept;
    const std::string & last_event_id() const noexcept;
    uint64_t retry_ms() const noexcept;
    bool has_retry() const noexcept;

  private:
    Limits limits_;
    std::deque<SseEvent> queue_;
    size_t queued_bytes_ = 0u;

    std::string line_buf_;
    std::string data_buf_;
    bool has_data_ = false;
    std::string event_type_;
    bool pending_id_seen_ = false;
    std::string pending_id_;
    std::string last_event_id_;
    bool pending_retry_seen_ = false;
    uint64_t retry_ms_ = 0u;
    bool has_retry_ever_ = false;
    bool skip_lf_after_cr_ = false;

    bool paused_ = false;
    bool cancelled_ = false;
    bool disconnected_ = false;
    bool failed_ = false;
    bool finished_ = false;
    Status failure_status_ = Status::Ok;

    Status fail(Status status) noexcept;
    Status gate_status() const noexcept;
    bool queue_at_limit() const noexcept;
    Status event_fit_status() const;
    size_t projected_event_cost() const noexcept;
    SseEvent build_event() const;
    Status process_line();
    Status dispatch_event();
};

// Appends an encoded SSE event to out atomically. Multi-line data is split
// into one data: line per LF; event/id/retry lines precede data lines.
Status write_sse_event(const SseEvent & event, std::string * out,
                       const Limits & limits = {});

// ---------------------------------------------------------------------------
// NDJSON frame parser / writer
// ---------------------------------------------------------------------------

struct NdjsonFrame {
    std::string json;
};

class NdjsonParser {
  public:
    explicit NdjsonParser(const Limits & limits = Limits{});

    // Incremental feed. Lines are LF or CRLF terminated; a bare CR, blank
    // line, invalid JSON or incomplete trailing line is rejected.
    FeedResult feed(std::string_view bytes);
    FeedResult feed(const char * data, size_t size);

    // Orderly EOF. A non-empty unterminated line is NoDataTruncated.
    Status finish();
    void reset();
    void pause();
    void resume();
    void cancel();
    void disconnect();

    bool paused() const noexcept;
    bool cancelled() const noexcept;
    bool disconnected() const noexcept;
    bool failed() const noexcept;
    Status failure_status() const noexcept;
    bool finished() const noexcept;

    bool pop_frame(NdjsonFrame * out);
    size_t queued_frames() const noexcept;
    size_t queued_bytes() const noexcept;
    bool queue_full() const noexcept;

  private:
    Limits limits_;
    std::deque<NdjsonFrame> queue_;
    size_t queued_bytes_ = 0u;
    std::string line_buf_;
    bool pending_cr_ = false;

    bool paused_ = false;
    bool cancelled_ = false;
    bool disconnected_ = false;
    bool failed_ = false;
    bool finished_ = false;
    Status failure_status_ = Status::Ok;

    Status fail(Status status) noexcept;
    Status gate_status() const noexcept;
    bool queue_at_limit() const noexcept;
    Status line_fit_status(size_t line_len) const noexcept;
    Status finalize_line();
};

// Appends exactly "json\n" to out atomically after single-line JSON validation.
Status write_ndjson_frame(std::string_view json, std::string * out,
                          const Limits & limits = {});

// ---------------------------------------------------------------------------
// Logical-tick timeout / keepalive watchdog
// ---------------------------------------------------------------------------

struct TimeoutPolicy {
    uint64_t header_ticks = 100u;             // 0 disables
    uint64_t idle_ticks = 100u;               // 0 disables
    uint64_t total_ticks = 1000u;             // 0 disables
    uint64_t keepalive_interval_ticks = 25u;  // 0 disables
};

class StreamWatchdog {
  public:
    explicit StreamWatchdog(const TimeoutPolicy & policy = TimeoutPolicy{});

    void start(uint64_t now_tick);
    void stop() noexcept;
    void note_activity(uint64_t now_tick) noexcept;
    void note_headers_complete(uint64_t now_tick) noexcept;
    // Returns Ok, NoDataTimeoutHeader, NoDataTimeoutIdle or NoDataTimeoutTotal.
    Status check(uint64_t now_tick) const noexcept;
    bool keepalive_due(uint64_t now_tick) const noexcept;
    void note_keepalive_sent(uint64_t now_tick) noexcept;

    bool active() const noexcept;
    bool headers_complete() const noexcept;
    const TimeoutPolicy & policy() const noexcept;
    uint64_t start_tick() const noexcept;
    uint64_t last_activity_tick() const noexcept;
    uint64_t last_keepalive_tick() const noexcept;

  private:
    TimeoutPolicy policy_;
    bool active_ = false;
    bool headers_complete_ = false;
    uint64_t start_tick_ = 0u;
    uint64_t last_activity_tick_ = 0u;
    uint64_t last_keepalive_tick_ = 0u;
};

// ---------------------------------------------------------------------------
// HTTP response status / error mapping
// ---------------------------------------------------------------------------

struct ResponseMapping {
    int http_status = 0;
    Status status = Status::NoDataProtocol;
    std::string token = "NODATA:protocol";
    std::string nodata_reason;
    bool retryable = false;
    bool typed_nodata = false;
};

// 2xx -> OK. 503 with a bounded `NODATA:<reason>` body preserves that typed
// token; an untyped 503 maps to NODATA:http-503. 429/502/504 are retryable
// NODATA. Other 4xx/3xx are RED. Other 5xx are NODATA.
ResponseMapping map_http_response(int http_status, std::string_view body = {});

// ---------------------------------------------------------------------------
// SHA-256 / deterministic transcript receipt
// ---------------------------------------------------------------------------

class Sha256 {
  public:
    Sha256();
    void update(const void * data, size_t size);
    void update(std::string_view data);
    std::string hex_digest() const;
    void reset() noexcept;

  private:
    uint32_t h_[8];
    uint64_t total_bytes_;
    uint8_t buffer_[64];
    size_t buffer_len_;
    void compress(const uint8_t block[64]) noexcept;
};

std::string sha256_hex(std::string_view data);

// Canonical length-prefixed transcript. Field values are length-delimited and
// tagged, so no delimiter injection can make two transcripts collide.
class Transcript {
  public:
    explicit Transcript(std::string_view domain = kTranscriptDomain);

    Status append_event(const SseEvent & event, const Limits & limits = {});
    Status append_ndjson(std::string_view json, const Limits & limits = {});
    Status append_marker(std::string_view kind, std::string_view value,
                         const Limits & limits = {});
    Status append_http_status(int http_status, std::string_view token,
                              const Limits & limits = {});

    std::string digest_sha256() const;
    uint64_t entries() const noexcept;
    void reset();

  private:
    std::string domain_;
    Sha256 sha_;
    uint64_t entries_ = 0u;
    void begin();
    void append_field(char tag, std::string_view value);
    void append_u64(char tag, uint64_t value);
};

} // namespace http_stream
} // namespace cyber_llama
