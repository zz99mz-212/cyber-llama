// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module http_stream; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/http_stream.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace http_stream {
namespace {

constexpr size_t kSseQueueOverhead = 16u;

char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool equals_ieee(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

bool starts_with(std::string_view value, std::string_view prefix) noexcept {
    return value.size() >= prefix.size() &&
           value.substr(0u, prefix.size()) == prefix;
}

void set_detail(std::string * detail, const char * text) {
    if (detail != nullptr) *detail = text;
}

std::string_view trim_ows(std::string_view value) noexcept {
    size_t first = 0u;
    while (first < value.size() &&
           (value[first] == ' ' || value[first] == '\t')) {
        ++first;
    }
    size_t last = value.size();
    while (last > first &&
           (value[last - 1u] == ' ' || value[last - 1u] == '\t')) {
        --last;
    }
    return value.substr(first, last - first);
}

bool is_hex_digit(char c, uint32_t * out) noexcept {
    if (c >= '0' && c <= '9') {
        *out = static_cast<uint32_t>(c - '0');
        return true;
    }
    if (c >= 'a' && c <= 'f') {
        *out = static_cast<uint32_t>(c - 'a' + 10);
        return true;
    }
    if (c >= 'A' && c <= 'F') {
        *out = static_cast<uint32_t>(c - 'A' + 10);
        return true;
    }
    return false;
}

bool parse_decimal_u64(std::string_view text, uint64_t * out) noexcept {
    if (text.empty()) return false;
    uint64_t value = 0u;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        value = value * 10u + digit;
    }
    *out = value;
    return true;
}

class JsonValidator {
  public:
    JsonValidator(std::string_view text, uint32_t max_depth,
                  std::string * detail)
        : text_(text), max_depth_(max_depth), detail_(detail) {}

    bool validate() {
        skip_ws();
        if (!parse_value(0u)) return false;
        skip_ws();
        if (pos_ != text_.size()) return fail("trailing");
        return true;
    }

  private:
    std::string_view text_;
    size_t pos_ = 0u;
    uint32_t max_depth_ = 64u;
    std::string * detail_;

    bool fail(const char * reason) {
        if (detail_ != nullptr) *detail_ = reason;
        return false;
    }

    bool eof() const noexcept { return pos_ >= text_.size(); }
    char peek() const noexcept { return text_[pos_]; }

    void skip_ws() noexcept {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(uint32_t depth) {
        if (eof()) return fail("eof");
        const char c = peek();
        switch (c) {
        case '{':
            if (depth >= max_depth_) return fail("depth");
            return parse_object(depth + 1u);
        case '[':
            if (depth >= max_depth_) return fail("depth");
            return parse_array(depth + 1u);
        case '"':
            return parse_string();
        case 't':
            return parse_literal("true");
        case 'f':
            return parse_literal("false");
        case 'n':
            return parse_literal("null");
        default:
            if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
            return fail("value");
        }
    }

    bool parse_literal(std::string_view lit) {
        if (text_.size() - pos_ < lit.size()) return fail("literal");
        if (text_.substr(pos_, lit.size()) != lit) return fail("literal");
        pos_ += lit.size();
        return true;
    }

    bool parse_string() {
        if (eof() || peek() != '"') return fail("string");
        ++pos_;
        while (!eof()) {
            const unsigned char uc =
                static_cast<unsigned char>(text_[pos_]);
            if (uc == '"') {
                ++pos_;
                return true;
            }
            if (uc == '\\') {
                ++pos_;
                if (eof()) return fail("escape");
                const char esc = text_[pos_++];
                if (esc == '"' || esc == '\\' || esc == '/' || esc == 'b' ||
                    esc == 'f' || esc == 'n' || esc == 'r' || esc == 't') {
                    continue;
                }
                if (esc == 'u') {
                    if (text_.size() - pos_ < 4u) return fail("unicode");
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        uint32_t digit = 0u;
                        if (!is_hex_digit(text_[pos_ + i], &digit)) {
                            (void) digit;
                            return fail("unicode");
                        }
                    }
                    pos_ += 4u;
                    continue;
                }
                return fail("escape");
            }
            if (uc < 0x20u || uc == 0x7fu) return fail("control");
            ++pos_;
        }
        return fail("string-eof");
    }

    bool parse_number() {
        if (!eof() && peek() == '-') ++pos_;
        if (eof()) return fail("number");
        if (peek() == '0') {
            ++pos_;
        } else if (peek() >= '1' && peek() <= '9') {
            ++pos_;
            while (!eof() && peek() >= '0' && peek() <= '9') ++pos_;
        } else {
            return fail("number");
        }
        if (!eof() && peek() == '.') {
            ++pos_;
            if (eof() || peek() < '0' || peek() > '9') {
                return fail("fraction");
            }
            while (!eof() && peek() >= '0' && peek() <= '9') ++pos_;
        }
        if (!eof() && (peek() == 'e' || peek() == 'E')) {
            ++pos_;
            if (!eof() && (peek() == '+' || peek() == '-')) ++pos_;
            if (eof() || peek() < '0' || peek() > '9') {
                return fail("exponent");
            }
            while (!eof() && peek() >= '0' && peek() <= '9') ++pos_;
        }
        return true;
    }

    bool parse_object(uint32_t depth) {
        ++pos_; // '{'
        skip_ws();
        if (!eof() && peek() == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (eof()) return fail("object-eof");
            if (peek() != '"') return fail("object-key");
            if (!parse_string()) return false;
            skip_ws();
            if (eof() || peek() != ':') return fail("object-colon");
            ++pos_;
            skip_ws();
            if (!parse_value(depth)) return false;
            skip_ws();
            if (eof()) return fail("object-eof");
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            return fail("object-sep");
        }
    }

    bool parse_array(uint32_t depth) {
        ++pos_; // '['
        skip_ws();
        if (!eof() && peek() == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (eof()) return fail("array-eof");
            if (!parse_value(depth)) return false;
            skip_ws();
            if (eof()) return fail("array-eof");
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            return fail("array-sep");
        }
    }
};

size_t sse_event_cost(const SseEvent & event) noexcept {
    return kSseQueueOverhead + event.event.size() + event.data.size() +
           event.id.size();
}

bool parse_typed_nodata(std::string_view body, std::string * reason_out) {
    while (!body.empty() &&
           (body.front() == ' ' || body.front() == '\t' ||
            body.front() == '\r' || body.front() == '\n')) {
        body.remove_prefix(1u);
    }
    while (!body.empty() &&
           (body.back() == ' ' || body.back() == '\t' ||
            body.back() == '\r' || body.back() == '\n')) {
        body.remove_suffix(1u);
    }
    constexpr std::string_view kPrefix = "NODATA:";
    if (!starts_with(body, kPrefix)) return false;
    const std::string_view reason = body.substr(kPrefix.size());
    if (reason.empty() || reason.size() > 64u) return false;
    const char first = reason.front();
    if (!((first >= 'a' && first <= 'z') || (first >= '0' && first <= '9'))) {
        return false;
    }
    for (char c : reason) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    if (reason_out != nullptr) *reason_out = std::string(reason);
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Identity / status
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "R173 clean-room SYNTHETIC HTTP/SSE/NDJSON framing prototype; "
           "classical scalar CPU only, no quantum/plasma/spacetime claim; "
           "no sockets, wall clock, randomness or secrets";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "Ok";
    case Status::NeedMoreData: return "NeedMoreData";
    case Status::Paused: return "Paused";
    case Status::Backpressure: return "Backpressure";
    case Status::Cancelled: return "Cancelled";
    case Status::Disconnected: return "Disconnected";
    case Status::NoDataEmpty: return "NoDataEmpty";
    case Status::NoDataMalformed: return "NoDataMalformed";
    case Status::NoDataTruncated: return "NoDataTruncated";
    case Status::NoDataHeaderLimit: return "NoDataHeaderLimit";
    case Status::NoDataBodyLimit: return "NoDataBodyLimit";
    case Status::NoDataFrameLimit: return "NoDataFrameLimit";
    case Status::NoDataQueueLimit: return "NoDataQueueLimit";
    case Status::NoDataHeaderInjection: return "NoDataHeaderInjection";
    case Status::NoDataSmuggling: return "NoDataSmuggling";
    case Status::NoDataUnsupported: return "NoDataUnsupported";
    case Status::NoDataProtocol: return "NoDataProtocol";
    case Status::NoDataTimeoutHeader: return "NoDataTimeoutHeader";
    case Status::NoDataTimeoutIdle: return "NoDataTimeoutIdle";
    case Status::NoDataTimeoutTotal: return "NoDataTimeoutTotal";
    case Status::NoDataHttpStatus: return "NoDataHttpStatus";
    case Status::NoDataUnavailable: return "NoDataUnavailable";
    case Status::NoDataFieldInjection: return "NoDataFieldInjection";
    case Status::RedHttpStatus: return "RedHttpStatus";
    case Status::RedTamper: return "RedTamper";
    }
    return "Unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::NeedMoreData: return "NEED-MORE-DATA";
    case Status::Paused: return "PAUSED";
    case Status::Backpressure: return "BACKPRESSURE";
    case Status::Cancelled: return "CANCELLED";
    case Status::Disconnected: return "DISCONNECTED";
    case Status::NoDataEmpty: return "NODATA:empty";
    case Status::NoDataMalformed: return "NODATA:malformed";
    case Status::NoDataTruncated: return "NODATA:truncated";
    case Status::NoDataHeaderLimit: return "NODATA:header-limit";
    case Status::NoDataBodyLimit: return "NODATA:body-limit";
    case Status::NoDataFrameLimit: return "NODATA:frame-limit";
    case Status::NoDataQueueLimit: return "NODATA:queue-limit";
    case Status::NoDataHeaderInjection: return "NODATA:header-injection";
    case Status::NoDataSmuggling: return "NODATA:smuggling";
    case Status::NoDataUnsupported: return "NODATA:unsupported";
    case Status::NoDataProtocol: return "NODATA:protocol";
    case Status::NoDataTimeoutHeader: return "NODATA:timeout-header";
    case Status::NoDataTimeoutIdle: return "NODATA:timeout-idle";
    case Status::NoDataTimeoutTotal: return "NODATA:timeout-total";
    case Status::NoDataHttpStatus: return "NODATA:http-status";
    case Status::NoDataUnavailable: return "NODATA:unavailable";
    case Status::NoDataFieldInjection: return "NODATA:field-injection";
    case Status::RedHttpStatus: return "RED:http-status";
    case Status::RedTamper: return "RED:tamper";
    }
    return "NODATA:unknown";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= -20;
}
bool status_is_nodata(Status status) noexcept {
    const int32_t v = static_cast<int32_t>(status);
    return v < 0 && v > -20;
}

// ---------------------------------------------------------------------------
// Validation / safe writers
// ---------------------------------------------------------------------------

bool is_http_token(std::string_view value) noexcept {
    if (value.empty()) return false;
    for (char c : value) {
        const unsigned char uc = static_cast<unsigned char>(c);
        const bool alpha = (uc >= 'a' && uc <= 'z') ||
                           (uc >= 'A' && uc <= 'Z');
        const bool digit = uc >= '0' && uc <= '9';
        bool special = false;
        switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'':
        case '*': case '+': case '-': case '.': case '^': case '_':
        case '`': case '|': case '~':
            special = true;
            break;
        default:
            special = false;
            break;
        }
        if (!(alpha || digit || special)) return false;
    }
    return true;
}

Status validate_header_name(std::string_view name, size_t max_bytes,
                            std::string * detail) {
    if (name.size() > max_bytes) {
        set_detail(detail, "name-limit");
        return Status::NoDataHeaderLimit;
    }
    if (name.empty()) {
        set_detail(detail, "name-empty");
        return Status::NoDataHeaderInjection;
    }
    if (!is_http_token(name)) {
        set_detail(detail, "name-token");
        return Status::NoDataHeaderInjection;
    }
    return Status::Ok;
}

Status validate_header_value(std::string_view value, size_t max_bytes,
                             std::string * detail) {
    if (value.size() > max_bytes) {
        set_detail(detail, "value-limit");
        return Status::NoDataHeaderLimit;
    }
    for (char c : value) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc == '\t') continue;
        if (uc < 0x20u || uc > 0x7eu) {
            set_detail(detail, "value-char");
            return Status::NoDataHeaderInjection;
        }
    }
    return Status::Ok;
}

Status validate_body_field(std::string_view value, size_t max_bytes,
                           bool allow_newline, bool allow_tab,
                           std::string * detail) {
    if (value.size() > max_bytes) {
        set_detail(detail, "field-limit");
        return Status::NoDataFrameLimit;
    }
    for (char c : value) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc == '\r' || uc == '\0' || uc == 0x7fu) {
            set_detail(detail, "field-control");
            return Status::NoDataFieldInjection;
        }
        if (uc == '\n') {
            if (!allow_newline) {
                set_detail(detail, "field-newline");
                return Status::NoDataFieldInjection;
            }
            continue;
        }
        if (uc == '\t') {
            if (!allow_tab) {
                set_detail(detail, "field-tab");
                return Status::NoDataFieldInjection;
            }
            continue;
        }
        if (uc < 0x20u) {
            set_detail(detail, "field-control");
            return Status::NoDataFieldInjection;
        }
    }
    return Status::Ok;
}

bool validate_json_text(std::string_view text, uint32_t max_depth,
                        std::string * detail) {
    JsonValidator validator(text, max_depth, detail);
    return validator.validate();
}

Status append_http_header(std::string_view name, std::string_view value,
                          std::string * out, const Limits & limits) {
    if (out == nullptr) return Status::NoDataMalformed;
    Status s = validate_header_name(name, 128u);
    if (s != Status::Ok) return s;
    const size_t name_value_cap =
        std::min<size_t>(8192u, limits.max_header_line_bytes);
    s = validate_header_value(value, name_value_cap);
    if (s != Status::Ok) return s;
    std::string line;
    line.reserve(name.size() + value.size() + 4u);
    line.append(name.data(), name.size());
    line.append(": ");
    line.append(value.data(), value.size());
    line.append("\r\n");
    if (line.size() > limits.max_header_line_bytes) {
        return Status::NoDataHeaderLimit;
    }
    out->append(line);
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// BoundedByteQueue
// ---------------------------------------------------------------------------

BoundedByteQueue::BoundedByteQueue(size_t max_bytes) : max_bytes_(max_bytes) {}

size_t BoundedByteQueue::push_some(const char * data, size_t size) {
    if (data == nullptr || size == 0u) return 0u;
    const size_t free = free_space();
    if (free == 0u) return 0u;
    const size_t take = std::min(size, free);
    buffer_.append(data, take);
    return take;
}

void BoundedByteQueue::compact_if_needed() {
    if (read_offset_ == 0u) return;
    if (read_offset_ >= buffer_.size()) {
        buffer_.clear();
        read_offset_ = 0u;
        return;
    }
    if (read_offset_ >= 4096u || read_offset_ * 2u >= buffer_.size()) {
        buffer_.erase(0u, read_offset_);
        read_offset_ = 0u;
    }
}

size_t BoundedByteQueue::pop(char * out, size_t max_bytes) {
    if (out == nullptr || max_bytes == 0u) return 0u;
    const size_t available = size();
    if (available == 0u) return 0u;
    const size_t take = std::min(max_bytes, available);
    std::memcpy(out, buffer_.data() + read_offset_, take);
    read_offset_ += take;
    compact_if_needed();
    return take;
}

size_t BoundedByteQueue::discard(size_t max_bytes) {
    const size_t available = size();
    if (available == 0u || max_bytes == 0u) return 0u;
    const size_t take = std::min(max_bytes, available);
    read_offset_ += take;
    compact_if_needed();
    return take;
}

void BoundedByteQueue::clear() noexcept {
    buffer_.clear();
    read_offset_ = 0u;
}

size_t BoundedByteQueue::size() const noexcept {
    return buffer_.size() - read_offset_;
}

size_t BoundedByteQueue::capacity() const noexcept { return max_bytes_; }

size_t BoundedByteQueue::free_space() const noexcept {
    const size_t used = size();
    return used >= max_bytes_ ? 0u : max_bytes_ - used;
}

bool BoundedByteQueue::empty() const noexcept { return size() == 0u; }
bool BoundedByteQueue::full() const noexcept { return free_space() == 0u; }

// ---------------------------------------------------------------------------
// HttpResponseParser
// ---------------------------------------------------------------------------

HttpResponseParser::HttpResponseParser(const Limits & limits)
    : limits_(limits), body_(limits.max_queue_bytes) {}

Status HttpResponseParser::fail(Status status) noexcept {
    failed_ = true;
    failure_status_ = status;
    line_buf_.clear();
    body_.clear();
    return status;
}

Status HttpResponseParser::gate_status() const noexcept {
    if (cancelled_) return Status::Cancelled;
    if (disconnected_) return Status::Disconnected;
    if (failed_) return failure_status_;
    if (paused_) return Status::Paused;
    return Status::Ok;
}

void HttpResponseParser::reset() {
    body_.clear();
    state_ = ParseState::StatusLine;
    headers_complete_ = false;
    complete_ = false;
    failed_ = false;
    failure_status_ = Status::Ok;
    paused_ = false;
    cancelled_ = false;
    disconnected_ = false;
    line_buf_.clear();
    line_saw_cr_ = false;
    header_bytes_ = 0u;
    header_count_ = 0u;
    status_code_ = 0;
    reason_.clear();
    headers_.clear();
    trailers_.clear();
    chunked_ = false;
    has_content_length_ = false;
    content_length_ = 0u;
    body_bytes_received_ = 0u;
    body_remaining_ = 0u;
    chunk_crlf_pos_ = 0u;
}

void HttpResponseParser::pause() {
    if (!cancelled_ && !disconnected_ && !failed_) paused_ = true;
}

void HttpResponseParser::resume() { paused_ = false; }

void HttpResponseParser::cancel() {
    cancelled_ = true;
    paused_ = false;
    line_buf_.clear();
    body_.clear();
}

void HttpResponseParser::disconnect() {
    disconnected_ = true;
    paused_ = false;
    line_buf_.clear();
    body_.clear();
}

bool HttpResponseParser::paused() const noexcept { return paused_; }
bool HttpResponseParser::cancelled() const noexcept { return cancelled_; }
bool HttpResponseParser::disconnected() const noexcept { return disconnected_; }
bool HttpResponseParser::failed() const noexcept { return failed_; }
Status HttpResponseParser::failure_status() const noexcept {
    return failure_status_;
}
bool HttpResponseParser::headers_complete() const noexcept {
    return headers_complete_;
}
bool HttpResponseParser::complete() const noexcept {
    return complete_ || state_ == ParseState::Complete;
}
int HttpResponseParser::status_code() const noexcept { return status_code_; }
const std::string & HttpResponseParser::reason_phrase() const noexcept {
    return reason_;
}
bool HttpResponseParser::chunked() const noexcept { return chunked_; }
bool HttpResponseParser::has_content_length() const noexcept {
    return has_content_length_;
}
uint64_t HttpResponseParser::content_length() const noexcept {
    return content_length_;
}
uint64_t HttpResponseParser::body_bytes_received() const noexcept {
    return body_bytes_received_;
}
const std::vector<HttpHeader> & HttpResponseParser::headers() const noexcept {
    return headers_;
}
const std::vector<HttpHeader> & HttpResponseParser::trailers() const noexcept {
    return trailers_;
}

const std::string * HttpResponseParser::find_header(
    std::string_view name) const noexcept {
    for (const HttpHeader & h : headers_) {
        if (equals_ieee(h.name, name)) return &h.value;
    }
    return nullptr;
}

size_t HttpResponseParser::body_available() const noexcept {
    return body_.size();
}
size_t HttpResponseParser::body_queue_capacity() const noexcept {
    return body_.capacity();
}
bool HttpResponseParser::body_queue_full() const noexcept {
    return body_.full();
}

size_t HttpResponseParser::take_body(char * out, size_t max_bytes) {
    return body_.pop(out, max_bytes);
}

size_t HttpResponseParser::drain_body(std::string * out, size_t max_bytes) {
    if (out == nullptr || max_bytes == 0u) return 0u;
    const size_t take = std::min(max_bytes, body_.size());
    if (take == 0u) return 0u;
    const size_t old = out->size();
    out->resize(old + take);
    const size_t got = body_.pop(&(*out)[old], take);
    if (got < take) out->resize(old + got);
    return got;
}

size_t HttpResponseParser::drain_body(std::string * out) {
    if (out == nullptr) return 0u;
    return drain_body(out, body_.size());
}

Status HttpResponseParser::parse_status_line(std::string_view line) {
    constexpr std::string_view kPrefix = "HTTP/1.1 ";
    if (!starts_with(line, kPrefix)) {
        if (starts_with(line, "HTTP/")) return Status::NoDataUnsupported;
        return Status::NoDataMalformed;
    }
    if (line.size() < kPrefix.size() + 3u) return Status::NoDataMalformed;
    const size_t code_pos = kPrefix.size();
    for (size_t i = 0u; i < 3u; ++i) {
        const char c = line[code_pos + i];
        if (c < '0' || c > '9') return Status::NoDataMalformed;
    }
    const int code = (line[code_pos] - '0') * 100 +
                     (line[code_pos + 1u] - '0') * 10 +
                     (line[code_pos + 2u] - '0');
    std::string_view reason;
    const size_t after = code_pos + 3u;
    if (after < line.size()) {
        if (line[after] != ' ') return Status::NoDataMalformed;
        reason = line.substr(after + 1u);
    }
    for (char c : reason) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc != '\t' && (uc < 0x20u || uc == 0x7fu)) {
            return Status::NoDataHeaderInjection;
        }
    }
    if (code >= 100 && code < 200) return Status::NoDataUnsupported;
    if (code < 200 || code > 599) return Status::NoDataMalformed;
    status_code_ = code;
    reason_.assign(reason.data(), reason.size());
    return Status::Ok;
}

Status HttpResponseParser::parse_header_line(std::string_view line,
                                              bool trailer) {
    if (line.empty()) return Status::NoDataMalformed;
    if (line.front() == ' ' || line.front() == '\t') {
        return Status::NoDataHeaderInjection; // obs-fold rejected
    }
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
        return Status::NoDataHeaderInjection;
    }
    const std::string_view name = line.substr(0u, colon);
    if (name.empty()) return Status::NoDataHeaderInjection;
    const char last_name = name.back();
    if (last_name == ' ' || last_name == '\t') {
        return Status::NoDataSmuggling; // whitespace before colon
    }
    Status s = validate_header_name(name, 128u);
    if (s != Status::Ok) return s;
    const std::string_view value =
        trim_ows(line.substr(colon + 1u));
    s = validate_header_value(value, limits_.max_header_line_bytes);
    if (s != Status::Ok) return s;
    if (header_count_ >= limits_.max_header_count) {
        return Status::NoDataHeaderLimit;
    }
    ++header_count_;
    if (trailer) {
        if (equals_ieee(name, "content-length") ||
            equals_ieee(name, "transfer-encoding") ||
            equals_ieee(name, "trailer")) {
            return Status::NoDataSmuggling;
        }
        trailers_.push_back(
            HttpHeader{std::string(name), std::string(value)});
    } else {
        headers_.push_back(
            HttpHeader{std::string(name), std::string(value)});
    }
    return Status::Ok;
}

Status HttpResponseParser::finalize_headers() {
    bool have_cl = false;
    bool have_te = false;
    uint64_t cl = 0u;
    for (const HttpHeader & h : headers_) {
        if (equals_ieee(h.name, "content-length")) {
            if (have_cl) return Status::NoDataSmuggling;
            have_cl = true;
            if (!parse_decimal_u64(h.value, &cl)) {
                return Status::NoDataMalformed;
            }
        } else if (equals_ieee(h.name, "transfer-encoding")) {
            if (have_te) return Status::NoDataSmuggling;
            have_te = true;
            if (!equals_ieee(h.value, "chunked")) {
                return Status::NoDataUnsupported;
            }
        }
    }
    if (have_cl && have_te) return Status::NoDataSmuggling;

    headers_complete_ = true;
    chunked_ = false;
    has_content_length_ = have_cl;
    content_length_ = cl;

    if (status_code_ == 204 || status_code_ == 304) {
        if (have_te) return Status::NoDataSmuggling;
        if (status_code_ == 204 && have_cl) return Status::NoDataSmuggling;
        state_ = ParseState::Complete;
        complete_ = true;
        return Status::Ok;
    }
    if (have_te) {
        chunked_ = true;
        state_ = ParseState::ChunkSize;
        line_buf_.clear();
        line_saw_cr_ = false;
        return Status::Ok;
    }
    if (have_cl) {
        if (cl > static_cast<uint64_t>(limits_.max_body_bytes)) {
            return Status::NoDataBodyLimit;
        }
        if (cl == 0u) {
            state_ = ParseState::Complete;
            complete_ = true;
        } else {
            state_ = ParseState::BodyContentLength;
            body_remaining_ = cl;
        }
        return Status::Ok;
    }
    state_ = ParseState::BodyUntilClose;
    return Status::Ok;
}

Status HttpResponseParser::parse_chunk_size_line(std::string_view line) {
    if (line.empty()) return Status::NoDataMalformed;
    uint64_t value = 0u;
    for (char c : line) {
        uint32_t digit = 0u;
        if (!is_hex_digit(c, &digit)) {
            // Chunk extensions are deliberately unsupported/rejected.
            return Status::NoDataMalformed;
        }
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 16u) {
            return Status::NoDataMalformed;
        }
        value = value * 16u + digit;
    }
    if (value > static_cast<uint64_t>(limits_.max_chunk_bytes)) {
        return Status::NoDataBodyLimit;
    }
    const uint64_t max_body = static_cast<uint64_t>(limits_.max_body_bytes);
    if (value > max_body ||
        body_bytes_received_ > max_body - value) {
        return Status::NoDataBodyLimit;
    }
    if (value == 0u) {
        state_ = ParseState::ChunkTrailers;
        return Status::Ok;
    }
    body_remaining_ = value;
    state_ = ParseState::ChunkData;
    return Status::Ok;
}

Status HttpResponseParser::handle_complete_line() {
    switch (state_) {
    case ParseState::StatusLine: {
        Status s = parse_status_line(line_buf_);
        if (s != Status::Ok) return s;
        state_ = ParseState::Headers;
        return Status::Ok;
    }
    case ParseState::Headers: {
        if (line_buf_.empty()) return finalize_headers();
        return parse_header_line(line_buf_, false);
    }
    case ParseState::ChunkSize:
        return parse_chunk_size_line(line_buf_);
    case ParseState::ChunkTrailers: {
        if (line_buf_.empty()) {
            state_ = ParseState::Complete;
            complete_ = true;
            return Status::Ok;
        }
        return parse_header_line(line_buf_, true);
    }
    default:
        return Status::NoDataProtocol;
    }
}

Status HttpResponseParser::carry_line_byte(char c, bool count_header_bytes,
                                            bool chunk_line) {
    const auto account = [&]() noexcept -> bool {
        if (!count_header_bytes) return true;
        if (header_bytes_ >= limits_.max_header_bytes) return false;
        ++header_bytes_;
        return true;
    };

    if (line_saw_cr_) {
        if (c != '\n') return Status::NoDataMalformed;
        if (!account()) return Status::NoDataHeaderLimit;
        line_saw_cr_ = false;
        const Status s = handle_complete_line();
        line_buf_.clear();
        return s;
    }
    if (c == '\r') {
        if (!account()) return Status::NoDataHeaderLimit;
        line_saw_cr_ = true;
        return Status::Ok;
    }
    if (c == '\n') {
        return Status::NoDataMalformed; // bare LF rejected
    }

    const unsigned char uc = static_cast<unsigned char>(c);
    if (chunk_line) {
        if (uc == 0u || uc == 0x7fu || uc < 0x20u) {
            return Status::NoDataMalformed;
        }
    } else {
        if (uc == '\t') {
            // allowed in header values and reason phrases
        } else if (uc < 0x20u || uc == 0x7fu) {
            return Status::NoDataHeaderInjection;
        }
    }
    if (line_buf_.size() >= limits_.max_header_line_bytes) {
        return chunk_line ? Status::NoDataBodyLimit
                          : Status::NoDataHeaderLimit;
    }
    if (!account()) return Status::NoDataHeaderLimit;
    line_buf_.push_back(c);
    return Status::Ok;
}

FeedResult HttpResponseParser::feed(std::string_view bytes) {
    return feed(bytes.data(), bytes.size());
}

FeedResult HttpResponseParser::feed(const char * data, size_t size) {
    const Status gate = gate_status();
    if (gate != Status::Ok) return FeedResult{gate, 0u};
    if (size > 0u && data == nullptr) {
        return FeedResult{fail(Status::NoDataProtocol), 0u};
    }
    if (state_ == ParseState::Complete) return FeedResult{Status::Ok, 0u};
    if (size == 0u) return FeedResult{Status::NeedMoreData, 0u};

    size_t i = 0u;
    while (i < size) {
        if (state_ == ParseState::Complete) break;
        switch (state_) {
        case ParseState::StatusLine:
        case ParseState::Headers:
        case ParseState::ChunkSize:
        case ParseState::ChunkTrailers: {
            const bool count_header = state_ != ParseState::ChunkSize;
            const bool chunk_line = state_ == ParseState::ChunkSize;
            const Status s = carry_line_byte(data[i], count_header, chunk_line);
            ++i;
            if (s != Status::Ok) return FeedResult{fail(s), i};
            break;
        }
        case ParseState::BodyContentLength: {
            if (body_remaining_ == 0u) {
                state_ = ParseState::Complete;
                complete_ = true;
                break;
            }
            if (body_.free_space() == 0u) {
                return FeedResult{Status::Backpressure, i};
            }
            size_t take = size - i;
            if (static_cast<uint64_t>(take) > body_remaining_) {
                take = static_cast<size_t>(body_remaining_);
            }
            take = std::min(take, body_.free_space());
            if (take == 0u) return FeedResult{Status::Backpressure, i};
            const size_t pushed = body_.push_some(data + i, take);
            if (pushed == 0u) return FeedResult{Status::Backpressure, i};
            i += pushed;
            body_remaining_ -= static_cast<uint64_t>(pushed);
            body_bytes_received_ += static_cast<uint64_t>(pushed);
            if (body_remaining_ == 0u) {
                state_ = ParseState::Complete;
                complete_ = true;
            }
            break;
        }
        case ParseState::BodyUntilClose: {
            if (body_.free_space() == 0u) {
                return FeedResult{Status::Backpressure, i};
            }
            if (body_bytes_received_ >=
                static_cast<uint64_t>(limits_.max_body_bytes)) {
                return FeedResult{fail(Status::NoDataBodyLimit), i};
            }
            const uint64_t room =
                static_cast<uint64_t>(limits_.max_body_bytes) -
                body_bytes_received_;
            size_t take = std::min(size - i, body_.free_space());
            if (static_cast<uint64_t>(take) > room) {
                take = static_cast<size_t>(room);
            }
            if (take == 0u) return FeedResult{Status::Backpressure, i};
            const size_t pushed = body_.push_some(data + i, take);
            if (pushed == 0u) return FeedResult{Status::Backpressure, i};
            i += pushed;
            body_bytes_received_ += static_cast<uint64_t>(pushed);
            break;
        }
        case ParseState::ChunkData: {
            if (body_remaining_ == 0u) {
                state_ = ParseState::ChunkDataCrlf;
                chunk_crlf_pos_ = 0u;
                break;
            }
            if (body_.free_space() == 0u) {
                return FeedResult{Status::Backpressure, i};
            }
            size_t take = size - i;
            if (static_cast<uint64_t>(take) > body_remaining_) {
                take = static_cast<size_t>(body_remaining_);
            }
            take = std::min(take, body_.free_space());
            if (take == 0u) return FeedResult{Status::Backpressure, i};
            const size_t pushed = body_.push_some(data + i, take);
            if (pushed == 0u) return FeedResult{Status::Backpressure, i};
            i += pushed;
            body_remaining_ -= static_cast<uint64_t>(pushed);
            body_bytes_received_ += static_cast<uint64_t>(pushed);
            if (body_remaining_ == 0u) {
                state_ = ParseState::ChunkDataCrlf;
                chunk_crlf_pos_ = 0u;
            }
            break;
        }
        case ParseState::ChunkDataCrlf: {
            const char c = data[i];
            if (chunk_crlf_pos_ == 0u) {
                if (c != '\r') {
                    return FeedResult{fail(Status::NoDataMalformed), i};
                }
                chunk_crlf_pos_ = 1u;
                ++i;
            } else {
                if (c != '\n') {
                    return FeedResult{fail(Status::NoDataMalformed), i};
                }
                chunk_crlf_pos_ = 0u;
                state_ = ParseState::ChunkSize;
                ++i;
            }
            break;
        }
        case ParseState::Complete:
            break;
        }
    }
    if (failed_) return FeedResult{failure_status_, i};
    if (state_ == ParseState::Complete) {
        complete_ = true;
        return FeedResult{Status::Ok, i};
    }
    return FeedResult{Status::NeedMoreData, i};
}

Status HttpResponseParser::finish() {
    const Status gate = gate_status();
    if (gate != Status::Ok) return gate;
    if (state_ == ParseState::Complete) {
        complete_ = true;
        return Status::Ok;
    }
    if (state_ == ParseState::BodyUntilClose) {
        state_ = ParseState::Complete;
        complete_ = true;
        return Status::Ok;
    }
    return fail(Status::NoDataTruncated);
}

// ---------------------------------------------------------------------------
// SSE parser / writer
// ---------------------------------------------------------------------------

SseParser::SseParser(const Limits & limits) : limits_(limits) {}

Status SseParser::fail(Status status) noexcept {
    failed_ = true;
    failure_status_ = status;
    line_buf_.clear();
    data_buf_.clear();
    has_data_ = false;
    event_type_.clear();
    pending_id_seen_ = false;
    pending_id_.clear();
    pending_retry_seen_ = false;
    return status;
}

Status SseParser::gate_status() const noexcept {
    if (cancelled_) return Status::Cancelled;
    if (disconnected_) return Status::Disconnected;
    if (failed_) return failure_status_;
    if (paused_) return Status::Paused;
    return Status::Ok;
}

void SseParser::reset() {
    queue_.clear();
    queued_bytes_ = 0u;
    line_buf_.clear();
    data_buf_.clear();
    has_data_ = false;
    event_type_.clear();
    pending_id_seen_ = false;
    pending_id_.clear();
    last_event_id_.clear();
    pending_retry_seen_ = false;
    retry_ms_ = 0u;
    has_retry_ever_ = false;
    skip_lf_after_cr_ = false;
    paused_ = false;
    cancelled_ = false;
    disconnected_ = false;
    failed_ = false;
    finished_ = false;
    failure_status_ = Status::Ok;
}

void SseParser::pause() {
    if (!cancelled_ && !disconnected_ && !failed_ && !finished_) {
        paused_ = true;
    }
}

void SseParser::resume() { paused_ = false; }

void SseParser::cancel() {
    cancelled_ = true;
    paused_ = false;
    line_buf_.clear();
    data_buf_.clear();
    queue_.clear();
    queued_bytes_ = 0u;
}

void SseParser::disconnect() {
    disconnected_ = true;
    paused_ = false;
    line_buf_.clear();
    data_buf_.clear();
    queue_.clear();
    queued_bytes_ = 0u;
}

bool SseParser::paused() const noexcept { return paused_; }
bool SseParser::cancelled() const noexcept { return cancelled_; }
bool SseParser::disconnected() const noexcept { return disconnected_; }
bool SseParser::failed() const noexcept { return failed_; }
Status SseParser::failure_status() const noexcept { return failure_status_; }
bool SseParser::finished() const noexcept { return finished_; }

bool SseParser::queue_at_limit() const noexcept {
    if (limits_.max_queue_frames > 0u &&
        queue_.size() >= static_cast<size_t>(limits_.max_queue_frames)) {
        return true;
    }
    return queued_bytes_ > 0u && queued_bytes_ >= limits_.max_queue_bytes;
}

bool SseParser::queue_full() const noexcept { return queue_at_limit(); }

size_t SseParser::queued_events() const noexcept { return queue_.size(); }
size_t SseParser::queued_bytes() const noexcept { return queued_bytes_; }
const std::string & SseParser::last_event_id() const noexcept {
    return last_event_id_;
}
uint64_t SseParser::retry_ms() const noexcept { return retry_ms_; }
bool SseParser::has_retry() const noexcept { return has_retry_ever_; }

size_t SseParser::projected_event_cost() const noexcept {
    SseEvent e;
    e.event = event_type_.empty() ? std::string("message") : event_type_;
    if (has_data_) {
        e.data = data_buf_;
        if (!e.data.empty() && e.data.back() == '\n') e.data.pop_back();
    }
    if (pending_id_seen_) e.id = pending_id_;
    return sse_event_cost(e);
}

Status SseParser::event_fit_status() const {
    const size_t cost = projected_event_cost();
    if (limits_.max_queue_frames == 0u) return Status::NoDataQueueLimit;
    if (cost > limits_.max_queue_bytes) return Status::NoDataQueueLimit;
    if (queue_.size() >= static_cast<size_t>(limits_.max_queue_frames)) {
        return Status::Backpressure;
    }
    if (queued_bytes_ > limits_.max_queue_bytes - cost) {
        return Status::Backpressure;
    }
    return Status::Ok;
}

SseEvent SseParser::build_event() const {
    SseEvent e;
    e.event = event_type_.empty() ? std::string("message") : event_type_;
    e.data = data_buf_;
    if (!e.data.empty() && e.data.back() == '\n') e.data.pop_back();
    if (pending_id_seen_) {
        e.has_id = true;
        e.id = pending_id_;
    }
    if (pending_retry_seen_) {
        e.has_retry = true;
        e.retry_ms = retry_ms_;
    }
    return e;
}

Status SseParser::dispatch_event() {
    if (!has_data_) {
        event_type_.clear();
        pending_id_seen_ = false;
        pending_id_.clear();
        pending_retry_seen_ = false;
        data_buf_.clear();
        return Status::Ok;
    }
    const Status fit = event_fit_status();
    if (fit != Status::Ok) return fail(fit);
    SseEvent e = build_event();
    const size_t cost = sse_event_cost(e);
    queued_bytes_ += cost;
    queue_.push_back(std::move(e));
    data_buf_.clear();
    has_data_ = false;
    event_type_.clear();
    pending_id_seen_ = false;
    pending_id_.clear();
    pending_retry_seen_ = false;
    return Status::Ok;
}

Status SseParser::process_line() {
    if (line_buf_.empty()) return dispatch_event();
    if (line_buf_.front() == ':') return Status::Ok; // comment / keepalive

    std::string_view field;
    std::string_view value;
    const size_t colon = line_buf_.find(':');
    if (colon == std::string::npos) {
        field = line_buf_;
        value = std::string_view{};
    } else {
        field = std::string_view(line_buf_).substr(0u, colon);
        value = std::string_view(line_buf_).substr(colon + 1u);
        if (!value.empty() && value.front() == ' ') {
            value.remove_prefix(1u);
        }
    }

    if (field == "data") {
        // max_sse_event_bytes bounds decoded data (without the synthetic
        // trailing line-feed in data_buf_); a subsequent data line adds one
        // decoded LF separator.
        const size_t max_event = limits_.max_sse_event_bytes;
        if (value.size() > max_event) return Status::NoDataFrameLimit;
        if (has_data_ && data_buf_.size() > max_event - value.size()) {
            return Status::NoDataFrameLimit;
        }
        data_buf_.append(value.data(), value.size());
        data_buf_.push_back('\n');
        has_data_ = true;
    } else if (field == "event") {
        if (value.size() > limits_.max_sse_line_bytes) {
            return Status::NoDataFrameLimit;
        }
        event_type_.assign(value.data(), value.size());
    } else if (field == "id") {
        if (value.size() > limits_.max_sse_line_bytes) {
            return Status::NoDataFrameLimit;
        }
        last_event_id_.assign(value.data(), value.size());
        pending_id_.assign(value.data(), value.size());
        pending_id_seen_ = true;
    } else if (field == "retry") {
        uint64_t parsed = 0u;
        if (parse_decimal_u64(value, &parsed)) {
            retry_ms_ = parsed;
            has_retry_ever_ = true;
            pending_retry_seen_ = true;
        }
        // Invalid retry values are ignored, matching SSE reconnection rules.
    }
    return Status::Ok;
}

FeedResult SseParser::feed(std::string_view bytes) {
    return feed(bytes.data(), bytes.size());
}

FeedResult SseParser::feed(const char * data, size_t size) {
    const Status gate = gate_status();
    if (gate != Status::Ok) return FeedResult{gate, 0u};
    if (finished_) return FeedResult{Status::NoDataProtocol, 0u};
    if (size > 0u && data == nullptr) {
        return FeedResult{fail(Status::NoDataProtocol), 0u};
    }

    size_t i = 0u;
    while (i < size) {
        if (queue_at_limit()) return FeedResult{Status::Backpressure, i};
        char c = data[i];
        if (skip_lf_after_cr_) {
            skip_lf_after_cr_ = false;
            if (c == '\n') {
                ++i;
                continue;
            }
        }
        if (c == '\r' || c == '\n') {
            if (line_buf_.empty() && has_data_) {
                const Status fit = event_fit_status();
                if (fit == Status::Backpressure) {
                    return FeedResult{Status::Backpressure, i};
                }
                if (fit != Status::Ok) {
                    return FeedResult{fail(fit), i};
                }
            }
            const Status s = process_line();
            line_buf_.clear();
            if (s != Status::Ok) return FeedResult{fail(s), i};
            ++i;
            if (c == '\r') skip_lf_after_cr_ = true;
            continue;
        }
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc == 0u || uc == 0x7fu || (uc < 0x20u && uc != '\t')) {
            return FeedResult{fail(Status::NoDataFieldInjection), i};
        }
        if (line_buf_.size() >= limits_.max_sse_line_bytes) {
            return FeedResult{fail(Status::NoDataFrameLimit), i};
        }
        line_buf_.push_back(c);
        ++i;
    }
    return FeedResult{Status::Ok, i};
}

Status SseParser::finish() {
    const Status gate = gate_status();
    if (gate != Status::Ok) return gate;
    if (finished_) return Status::Ok;
    // SSE spec: incomplete trailing event at EOF is discarded, never dispatched.
    line_buf_.clear();
    data_buf_.clear();
    has_data_ = false;
    event_type_.clear();
    pending_id_seen_ = false;
    pending_id_.clear();
    pending_retry_seen_ = false;
    skip_lf_after_cr_ = false;
    finished_ = true;
    return Status::Ok;
}

bool SseParser::pop_event(SseEvent * out) {
    if (queue_.empty()) return false;
    const size_t cost = sse_event_cost(queue_.front());
    if (out != nullptr) *out = std::move(queue_.front());
    queue_.pop_front();
    queued_bytes_ -= std::min(queued_bytes_, cost);
    return true;
}

Status write_sse_event(const SseEvent & event, std::string * out,
                       const Limits & limits) {
    if (out == nullptr) return Status::NoDataMalformed;
    const std::string_view effective_event =
        event.event.empty() ? std::string_view("message")
                            : std::string_view(event.event);
    if (effective_event != "message") {
        Status s = validate_body_field(effective_event,
                                       limits.max_sse_line_bytes, false, false);
        if (s != Status::Ok) return s;
        if (7u + effective_event.size() > limits.max_sse_line_bytes) {
            return Status::NoDataFrameLimit;
        }
    }
    if (event.has_id) {
        Status s = validate_body_field(event.id, limits.max_sse_line_bytes,
                                       false, false);
        if (s != Status::Ok) return s;
        if (4u + event.id.size() > limits.max_sse_line_bytes) {
            return Status::NoDataFrameLimit;
        }
    }
    {
        Status s = validate_body_field(event.data, limits.max_sse_event_bytes,
                                       true, true);
        if (s != Status::Ok) return s;
    }

    std::string temp;
    if (effective_event != "message") {
        temp.append("event: ");
        temp.append(effective_event.data(), effective_event.size());
        temp.push_back('\n');
    }
    if (event.has_id) {
        temp.append("id: ");
        temp.append(event.id.data(), event.id.size());
        temp.push_back('\n');
    }
    if (event.has_retry) {
        temp.append("retry: ");
        temp.append(std::to_string(event.retry_ms));
        temp.push_back('\n');
    }
    const std::string & data = event.data;
    size_t start = 0u;
    for (;;) {
        const size_t nl = data.find('\n', start);
        const size_t seg_len =
            (nl == std::string::npos) ? (data.size() - start) : (nl - start);
        if (6u + seg_len > limits.max_sse_line_bytes) {
            return Status::NoDataFrameLimit;
        }
        temp.append("data: ");
        temp.append(data.data() + start, seg_len);
        temp.push_back('\n');
        if (nl == std::string::npos) break;
        start = nl + 1u;
    }
    temp.push_back('\n');
    out->append(temp);
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// NDJSON parser / writer
// ---------------------------------------------------------------------------

NdjsonParser::NdjsonParser(const Limits & limits) : limits_(limits) {}

Status NdjsonParser::fail(Status status) noexcept {
    failed_ = true;
    failure_status_ = status;
    line_buf_.clear();
    pending_cr_ = false;
    return status;
}

Status NdjsonParser::gate_status() const noexcept {
    if (cancelled_) return Status::Cancelled;
    if (disconnected_) return Status::Disconnected;
    if (failed_) return failure_status_;
    if (paused_) return Status::Paused;
    return Status::Ok;
}

void NdjsonParser::reset() {
    queue_.clear();
    queued_bytes_ = 0u;
    line_buf_.clear();
    pending_cr_ = false;
    paused_ = false;
    cancelled_ = false;
    disconnected_ = false;
    failed_ = false;
    finished_ = false;
    failure_status_ = Status::Ok;
}

void NdjsonParser::pause() {
    if (!cancelled_ && !disconnected_ && !failed_ && !finished_) {
        paused_ = true;
    }
}

void NdjsonParser::resume() { paused_ = false; }

void NdjsonParser::cancel() {
    cancelled_ = true;
    paused_ = false;
    line_buf_.clear();
    pending_cr_ = false;
    queue_.clear();
    queued_bytes_ = 0u;
}

void NdjsonParser::disconnect() {
    disconnected_ = true;
    paused_ = false;
    line_buf_.clear();
    pending_cr_ = false;
    queue_.clear();
    queued_bytes_ = 0u;
}

bool NdjsonParser::paused() const noexcept { return paused_; }
bool NdjsonParser::cancelled() const noexcept { return cancelled_; }
bool NdjsonParser::disconnected() const noexcept { return disconnected_; }
bool NdjsonParser::failed() const noexcept { return failed_; }
Status NdjsonParser::failure_status() const noexcept { return failure_status_; }
bool NdjsonParser::finished() const noexcept { return finished_; }

bool NdjsonParser::queue_at_limit() const noexcept {
    if (limits_.max_queue_frames > 0u &&
        queue_.size() >= static_cast<size_t>(limits_.max_queue_frames)) {
        return true;
    }
    return queued_bytes_ > 0u && queued_bytes_ >= limits_.max_queue_bytes;
}

bool NdjsonParser::queue_full() const noexcept { return queue_at_limit(); }
size_t NdjsonParser::queued_frames() const noexcept { return queue_.size(); }
size_t NdjsonParser::queued_bytes() const noexcept { return queued_bytes_; }

Status NdjsonParser::line_fit_status(size_t line_len) const noexcept {
    if (limits_.max_queue_frames == 0u) return Status::NoDataQueueLimit;
    if (line_len > limits_.max_queue_bytes) return Status::NoDataQueueLimit;
    if (queue_.size() >= static_cast<size_t>(limits_.max_queue_frames)) {
        return Status::Backpressure;
    }
    if (queued_bytes_ > limits_.max_queue_bytes - line_len) {
        return Status::Backpressure;
    }
    return Status::Ok;
}

Status NdjsonParser::finalize_line() {
    if (line_buf_.empty()) return Status::NoDataMalformed;
    if (!validate_json_text(line_buf_, 64u)) return Status::NoDataMalformed;
    NdjsonFrame frame;
    frame.json = line_buf_;
    queued_bytes_ += frame.json.size();
    queue_.push_back(std::move(frame));
    line_buf_.clear();
    return Status::Ok;
}

FeedResult NdjsonParser::feed(std::string_view bytes) {
    return feed(bytes.data(), bytes.size());
}

FeedResult NdjsonParser::feed(const char * data, size_t size) {
    const Status gate = gate_status();
    if (gate != Status::Ok) return FeedResult{gate, 0u};
    if (finished_) return FeedResult{Status::NoDataProtocol, 0u};
    if (size > 0u && data == nullptr) {
        return FeedResult{fail(Status::NoDataProtocol), 0u};
    }

    size_t i = 0u;
    while (i < size) {
        if (queue_at_limit()) return FeedResult{Status::Backpressure, i};
        const char c = data[i];
        if (pending_cr_) {
            if (c != '\n') {
                return FeedResult{fail(Status::NoDataMalformed), i};
            }
            if (line_buf_.empty()) {
                return FeedResult{fail(Status::NoDataMalformed), i};
            }
            const Status fit = line_fit_status(line_buf_.size());
            if (fit == Status::Backpressure) {
                return FeedResult{Status::Backpressure, i};
            }
            if (fit != Status::Ok) return FeedResult{fail(fit), i};
            const Status s = finalize_line();
            if (s != Status::Ok) return FeedResult{fail(s), i};
            pending_cr_ = false;
            ++i;
            continue;
        }
        if (c == '\r') {
            pending_cr_ = true;
            ++i;
            continue;
        }
        if (c == '\n') {
            if (line_buf_.empty()) {
                return FeedResult{fail(Status::NoDataMalformed), i};
            }
            const Status fit = line_fit_status(line_buf_.size());
            if (fit == Status::Backpressure) {
                return FeedResult{Status::Backpressure, i};
            }
            if (fit != Status::Ok) return FeedResult{fail(fit), i};
            const Status s = finalize_line();
            if (s != Status::Ok) return FeedResult{fail(s), i};
            ++i;
            continue;
        }
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc == 0u || uc == 0x7fu || (uc < 0x20u && uc != '\t')) {
            return FeedResult{fail(Status::NoDataFieldInjection), i};
        }
        if (line_buf_.size() >= limits_.max_ndjson_line_bytes) {
            return FeedResult{fail(Status::NoDataFrameLimit), i};
        }
        line_buf_.push_back(c);
        ++i;
    }
    return FeedResult{Status::Ok, i};
}

Status NdjsonParser::finish() {
    const Status gate = gate_status();
    if (gate != Status::Ok) return gate;
    if (finished_) return Status::Ok;
    if (pending_cr_ || !line_buf_.empty()) {
        return fail(Status::NoDataTruncated);
    }
    finished_ = true;
    return Status::Ok;
}

bool NdjsonParser::pop_frame(NdjsonFrame * out) {
    if (queue_.empty()) return false;
    const size_t len = queue_.front().json.size();
    if (out != nullptr) *out = std::move(queue_.front());
    queue_.pop_front();
    queued_bytes_ -= std::min(queued_bytes_, len);
    return true;
}

Status write_ndjson_frame(std::string_view json, std::string * out,
                          const Limits & limits) {
    if (out == nullptr) return Status::NoDataMalformed;
    if (json.empty()) return Status::NoDataMalformed;
    if (json.size() > limits.max_ndjson_line_bytes) {
        return Status::NoDataFrameLimit;
    }
    for (char c : json) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc == '\r' || uc == '\n' || uc == 0u || uc == 0x7fu ||
            (uc < 0x20u && uc != '\t')) {
            return Status::NoDataFieldInjection;
        }
    }
    if (!validate_json_text(json, 64u)) return Status::NoDataMalformed;
    out->append(json.data(), json.size());
    out->push_back('\n');
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Logical-tick watchdog
// ---------------------------------------------------------------------------

StreamWatchdog::StreamWatchdog(const TimeoutPolicy & policy)
    : policy_(policy) {}

void StreamWatchdog::start(uint64_t now_tick) {
    active_ = true;
    headers_complete_ = false;
    start_tick_ = now_tick;
    last_activity_tick_ = now_tick;
    last_keepalive_tick_ = now_tick;
}

void StreamWatchdog::stop() noexcept { active_ = false; }

void StreamWatchdog::note_activity(uint64_t now_tick) noexcept {
    if (active_) last_activity_tick_ = now_tick;
}

void StreamWatchdog::note_headers_complete(uint64_t now_tick) noexcept {
    if (active_) {
        headers_complete_ = true;
        last_activity_tick_ = now_tick;
    }
}

void StreamWatchdog::note_keepalive_sent(uint64_t now_tick) noexcept {
    if (active_) last_keepalive_tick_ = now_tick;
}

Status StreamWatchdog::check(uint64_t now_tick) const noexcept {
    if (!active_) return Status::Ok;
    // Deterministic priority when deadlines coincide: header, idle, total.
    if (!headers_complete_ && policy_.header_ticks > 0u &&
        now_tick >= start_tick_ &&
        now_tick - start_tick_ >= policy_.header_ticks) {
        return Status::NoDataTimeoutHeader;
    }
    if (policy_.idle_ticks > 0u && now_tick >= last_activity_tick_ &&
        now_tick - last_activity_tick_ >= policy_.idle_ticks) {
        return Status::NoDataTimeoutIdle;
    }
    if (policy_.total_ticks > 0u && now_tick >= start_tick_ &&
        now_tick - start_tick_ >= policy_.total_ticks) {
        return Status::NoDataTimeoutTotal;
    }
    return Status::Ok;
}

bool StreamWatchdog::keepalive_due(uint64_t now_tick) const noexcept {
    if (!active_ || policy_.keepalive_interval_ticks == 0u) return false;
    return now_tick >= last_keepalive_tick_ &&
           now_tick - last_keepalive_tick_ >=
               policy_.keepalive_interval_ticks;
}

bool StreamWatchdog::active() const noexcept { return active_; }
bool StreamWatchdog::headers_complete() const noexcept {
    return headers_complete_;
}
const TimeoutPolicy & StreamWatchdog::policy() const noexcept {
    return policy_;
}
uint64_t StreamWatchdog::start_tick() const noexcept { return start_tick_; }
uint64_t StreamWatchdog::last_activity_tick() const noexcept {
    return last_activity_tick_;
}
uint64_t StreamWatchdog::last_keepalive_tick() const noexcept {
    return last_keepalive_tick_;
}

// ---------------------------------------------------------------------------
// HTTP status mapping
// ---------------------------------------------------------------------------

ResponseMapping map_http_response(int http_status, std::string_view body) {
    ResponseMapping m;
    m.http_status = http_status;
    if (http_status >= 200 && http_status <= 299) {
        m.status = Status::Ok;
        m.token = "OK";
        return m;
    }
    if (http_status == 503) {
        m.status = Status::NoDataUnavailable;
        m.retryable = true;
        std::string reason;
        if (parse_typed_nodata(body, &reason)) {
            m.typed_nodata = true;
            m.nodata_reason = reason;
            m.token = "NODATA:" + reason;
        } else {
            m.token = "NODATA:http-503";
        }
        return m;
    }
    if (http_status == 429) {
        m.status = Status::NoDataHttpStatus;
        m.token = "NODATA:http-429";
        m.retryable = true;
        return m;
    }
    if (http_status == 502 || http_status == 504) {
        m.status = Status::NoDataHttpStatus;
        m.token = "NODATA:http-" + std::to_string(http_status);
        m.retryable = true;
        return m;
    }
    if (http_status >= 500 && http_status <= 599) {
        m.status = Status::NoDataHttpStatus;
        m.token = "NODATA:http-" + std::to_string(http_status);
        return m;
    }
    if (http_status >= 300 && http_status <= 499) {
        m.status = Status::RedHttpStatus;
        m.token = "RED:http-" + std::to_string(http_status);
        return m;
    }
    m.status = Status::NoDataProtocol;
    m.token = "NODATA:http-status-invalid";
    return m;
}

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t value, uint32_t bits) noexcept {
    return (value >> bits) | (value << (32u - bits));
}

} // namespace

Sha256::Sha256() { reset(); }

void Sha256::reset() noexcept {
    h_[0] = 0x6a09e667u;
    h_[1] = 0xbb67ae85u;
    h_[2] = 0x3c6ef372u;
    h_[3] = 0xa54ff53au;
    h_[4] = 0x510e527fu;
    h_[5] = 0x9b05688cu;
    h_[6] = 0x1f83d9abu;
    h_[7] = 0x5be0cd19u;
    total_bytes_ = 0u;
    buffer_len_ = 0u;
    std::memset(buffer_, 0, sizeof(buffer_));
}

void Sha256::compress(const uint8_t block[64]) noexcept {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4u]) << 24u) |
               (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
               (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u) |
               static_cast<uint32_t>(block[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^
                            rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^
                            rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = h_[0];
    uint32_t b = h_[1];
    uint32_t c = h_[2];
    uint32_t d = h_[3];
    uint32_t e = h_[4];
    uint32_t f = h_[5];
    uint32_t g = h_[6];
    uint32_t h = h_[7];
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t s1 =
            rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
        const uint32_t s0 =
            rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
}

void Sha256::update(const void * data, size_t size) {
    if (data == nullptr || size == 0u) return;
    const uint8_t * p = static_cast<const uint8_t *>(data);
    total_bytes_ += static_cast<uint64_t>(size);
    if (buffer_len_ > 0u) {
        const size_t need = 64u - buffer_len_;
        const size_t take = std::min(need, size);
        std::memcpy(buffer_ + buffer_len_, p, take);
        buffer_len_ += take;
        p += take;
        size -= take;
        if (buffer_len_ == 64u) {
            compress(buffer_);
            buffer_len_ = 0u;
        }
    }
    while (size >= 64u) {
        compress(p);
        p += 64u;
        size -= 64u;
    }
    if (size > 0u) {
        std::memcpy(buffer_, p, size);
        buffer_len_ = size;
    }
}

void Sha256::update(std::string_view data) {
    update(data.data(), data.size());
}

std::string Sha256::hex_digest() const {
    Sha256 copy = *this;
    const uint64_t bit_len = copy.total_bytes_ * 8u;
    size_t pad_len = 0u;
    if (copy.buffer_len_ < 56u) {
        pad_len = 56u - copy.buffer_len_;
    } else {
        pad_len = 120u - copy.buffer_len_;
    }
    uint8_t pad[128];
    std::memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    copy.update(pad, pad_len);
    uint8_t len_be[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        len_be[7u - i] = static_cast<uint8_t>(bit_len >> (8u * i));
    }
    copy.update(len_be, 8u);

    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(copy.h_[i] >> shift) & 0x0fu]);
        }
    }
    return out;
}

std::string sha256_hex(std::string_view data) {
    Sha256 sha;
    sha.update(data);
    return sha.hex_digest();
}

// ---------------------------------------------------------------------------
// Transcript
// ---------------------------------------------------------------------------

Transcript::Transcript(std::string_view domain) : domain_(domain) { begin(); }

void Transcript::begin() {
    sha_.reset();
    entries_ = 0u;
    append_field('T', domain_);
}

void Transcript::reset() { begin(); }

void Transcript::append_field(char tag, std::string_view value) {
    sha_.update(&tag, 1u);
    sha_.update(":");
    const std::string len = std::to_string(value.size());
    sha_.update(len);
    sha_.update(":");
    sha_.update(value);
    sha_.update("\n");
}

void Transcript::append_u64(char tag, uint64_t value) {
    const std::string text = std::to_string(value);
    append_field(tag, text);
}

Status Transcript::append_event(const SseEvent & event, const Limits & limits) {
    std::string scratch;
    const Status s = write_sse_event(event, &scratch, limits);
    if (s != Status::Ok) return s;
    const std::string_view effective_event =
        event.event.empty() ? std::string_view("message")
                            : std::string_view(event.event);
    append_field('E', effective_event);
    append_field('D', event.data);
    append_u64('I', event.has_id ? 1u : 0u);
    append_field('i', event.has_id ? std::string_view(event.id)
                                    : std::string_view());
    append_u64('R', event.has_retry ? 1u : 0u);
    append_u64('r', event.has_retry ? event.retry_ms : 0u);
    ++entries_;
    return Status::Ok;
}

Status Transcript::append_ndjson(std::string_view json,
                                 const Limits & limits) {
    std::string scratch;
    const Status s = write_ndjson_frame(json, &scratch, limits);
    if (s != Status::Ok) return s;
    append_field('N', json);
    ++entries_;
    return Status::Ok;
}

Status Transcript::append_marker(std::string_view kind,
                                 std::string_view value,
                                 const Limits & limits) {
    Status s = validate_body_field(kind, limits.max_header_line_bytes,
                                   false, false);
    if (s != Status::Ok) return s;
    s = validate_body_field(value, limits.max_body_bytes, false, true);
    if (s != Status::Ok) return s;
    append_field('M', kind);
    append_field('m', value);
    ++entries_;
    return Status::Ok;
}

Status Transcript::append_http_status(int http_status, std::string_view token,
                                      const Limits & limits) {
    if (http_status < 0 || http_status > 999) {
        return Status::NoDataProtocol;
    }
    Status s = validate_body_field(token, limits.max_header_line_bytes,
                                   false, false);
    if (s != Status::Ok) return s;
    append_u64('H', static_cast<uint64_t>(http_status));
    append_field('h', token);
    ++entries_;
    return Status::Ok;
}

std::string Transcript::digest_sha256() const { return sha_.hex_digest(); }
uint64_t Transcript::entries() const noexcept { return entries_; }

} // namespace http_stream
} // namespace cyber_llama
