// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module receipt_ledger; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic append-only SHA-chain receipt ledger prototype.
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/receipt_ledger.hpp for the contract.

#include "cyber_llama/receipt_ledger.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <istream>
#include <limits>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace receipt_ledger {

namespace {

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained
// ---------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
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

uint32_t rotr32(uint32_t value, uint32_t shift) noexcept {
    return (value >> shift) | (value << (32u - shift));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (uint32_t index = 0u; index < 16u; ++index) {
        const size_t base = static_cast<size_t>(index) * 4u;
        w[index] = (static_cast<uint32_t>(block[base]) << 24u) |
                   (static_cast<uint32_t>(block[base + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[base + 2u]) << 8u) |
                   static_cast<uint32_t>(block[base + 3u]);
    }
    for (uint32_t index = 16u; index < 64u; ++index) {
        const uint32_t s0 = rotr32(w[index - 15u], 7u) ^
                            rotr32(w[index - 15u], 18u) ^
                            (w[index - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[index - 2u], 17u) ^
                            rotr32(w[index - 2u], 19u) ^
                            (w[index - 2u] >> 10u);
        w[index] = w[index - 16u] + s0 + w[index - 7u] + s1;
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (uint32_t index = 0u; index < 64u; ++index) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + kSha256K[index] + w[index];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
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

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

// ---------------------------------------------------------------------------
// Canonical JSON helpers
// ---------------------------------------------------------------------------

void append_json_string(std::string & out, std::string_view value) {
    out.push_back('"');
    for (const char raw : value) {
        const unsigned char byte = static_cast<unsigned char>(raw);
        switch (byte) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (byte < 0x20u) {
                char buffer[8];
                std::snprintf(buffer, sizeof buffer, "\\u%04x",
                              static_cast<unsigned int>(byte));
                out += buffer;
            } else {
                out.push_back(raw);
            }
            break;
        }
    }
    out.push_back('"');
}

void append_u64(std::string & out, uint64_t value) {
    out += std::to_string(value);
}

bool is_ident_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '.' || c == '_' || c == ':' ||
           c == '/' || c == '-';
}

bool is_reason_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '.' || c == '_' || c == ':' ||
           c == '-';
}

bool is_wall_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '.' || c == '_' || c == ':' ||
           c == '-' || c == '+' || c == '/' || c == 'T' || c == 'Z';
}

bool all_chars(std::string_view value, bool (*predicate)(char)) noexcept {
    for (const char c : value) {
        if (!predicate(c)) return false;
    }
    return true;
}

bool is_hex_digit(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

// ---------------------------------------------------------------------------
// Strict row JSON parser (canonical subset, bounded)
// ---------------------------------------------------------------------------

enum RowField : uint32_t {
    kFieldSchema = 1u << 0,
    kFieldSeq = 1u << 1,
    kFieldKind = 1u << 2,
    kFieldSuite = 1u << 3,
    kFieldStatus = 1u << 4,
    kFieldReason = 1u << 5,
    kFieldPayload = 1u << 6,
    kFieldPrev = 1u << 7,
    kFieldTsLogical = 1u << 8,
    kFieldTsWall = 1u << 9,
    kFieldReceipt = 1u << 10,
};

constexpr uint32_t kAllRowFields =
    kFieldSchema | kFieldSeq | kFieldKind | kFieldSuite | kFieldStatus |
    kFieldReason | kFieldPayload | kFieldPrev | kFieldTsLogical |
    kFieldTsWall | kFieldReceipt;

class RowJsonParser {
  public:
    RowJsonParser(std::string_view text, const Limits & limits)
        : text_(text), limits_(limits) {}

    bool parse(Row * row, std::string * error, bool * truncated) {
        *truncated = false;
        std::string detail;
        bool ok = parse_object(row, &detail);
        if (ok && pos_ != text_.size()) {
            ok = false;
            detail = "trailing-bytes";
        }
        if (!ok) {
            *error = detail;
            *truncated = pos_ >= text_.size();
        }
        return ok;
    }

  private:
    bool need(size_t count) const noexcept {
        return count <= text_.size() - pos_;
    }

    bool parse_object(Row * row, std::string * error) {
        if (!need(1u) || text_[pos_] != '{') {
            *error = "expected-object";
            return false;
        }
        ++pos_;
        uint32_t seen = 0u;
        bool first = true;
        while (true) {
            if (!need(1u)) {
                *error = "truncated";
                return false;
            }
            if (text_[pos_] == '}') {
                ++pos_;
                break;
            }
            if (!first) {
                if (text_[pos_] != ',') {
                    *error = "expected-comma";
                    return false;
                }
                ++pos_;
                if (!need(1u)) {
                    *error = "truncated";
                    return false;
                }
            }
            first = false;

            std::string key;
            if (!parse_string(&key, error)) return false;
            if (!need(1u) || text_[pos_] != ':') {
                *error = need(1u) ? "expected-colon" : "truncated";
                return false;
            }
            ++pos_;

            if (key == "schema") {
                if (!mark(kFieldSchema, &seen, error)) return false;
                std::string value;
                if (!parse_string(&value, error)) return false;
                if (value != kSchemaId) {
                    *error = "schema-id";
                    return false;
                }
            } else if (key == "seq") {
                if (!mark(kFieldSeq, &seen, error)) return false;
                if (!parse_uint(&row->seq, error)) return false;
            } else if (key == "kind") {
                if (!mark(kFieldKind, &seen, error)) return false;
                if (!parse_string(&row->kind, error)) return false;
            } else if (key == "suite") {
                if (!mark(kFieldSuite, &seen, error)) return false;
                if (!parse_string(&row->suite, error)) return false;
            } else if (key == "status") {
                if (!mark(kFieldStatus, &seen, error)) return false;
                std::string value;
                if (!parse_string(&value, error)) return false;
                if (!row_status_from_name(value, &row->status)) {
                    *error = "row-status";
                    return false;
                }
            } else if (key == "reason") {
                if (!mark(kFieldReason, &seen, error)) return false;
                if (!parse_string(&row->reason, error)) return false;
            } else if (key == "payload_sha256") {
                if (!mark(kFieldPayload, &seen, error)) return false;
                if (!parse_string(&row->payload_sha256, error)) return false;
            } else if (key == "prev_receipt_sha256") {
                if (!mark(kFieldPrev, &seen, error)) return false;
                if (!parse_string(&row->prev_receipt_sha256, error)) {
                    return false;
                }
            } else if (key == "ts_logical") {
                if (!mark(kFieldTsLogical, &seen, error)) return false;
                if (!parse_uint(&row->ts_logical, error)) return false;
            } else if (key == "ts_wall") {
                if (!mark(kFieldTsWall, &seen, error)) return false;
                if (!parse_string(&row->ts_wall, error)) return false;
            } else if (key == "receipt_sha256") {
                if (!mark(kFieldReceipt, &seen, error)) return false;
                if (!parse_string(&row->receipt_sha256, error)) return false;
            } else {
                *error = "unknown-key";
                return false;
            }
        }
        if (seen != kAllRowFields) {
            *error = "missing-key";
            return false;
        }
        if (row->kind.size() > limits_.max_kind_bytes ||
            row->suite.size() > limits_.max_suite_bytes ||
            row->reason.size() > limits_.max_reason_bytes ||
            row->ts_wall.size() > limits_.max_ts_wall_bytes) {
            *error = "field-limit";
            return false;
        }
        return true;
    }

    bool mark(uint32_t bit, uint32_t * seen, std::string * error) {
        if ((*seen & bit) != 0u) {
            *error = "duplicate-key";
            return false;
        }
        *seen |= bit;
        return true;
    }

    bool parse_string(std::string * out, std::string * error) {
        if (!need(1u)) {
            *error = "truncated";
            return false;
        }
        if (text_[pos_] != '"') {
            *error = "expected-string";
            return false;
        }
        ++pos_;
        out->clear();
        while (true) {
            if (!need(1u)) {
                *error = "truncated";
                return false;
            }
            const char c = text_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (!need(1u)) {
                    *error = "truncated";
                    return false;
                }
                const char esc = text_[pos_++];
                switch (esc) {
                case '"':
                    out->push_back('"');
                    break;
                case '\\':
                    out->push_back('\\');
                    break;
                case '/':
                    out->push_back('/');
                    break;
                case 'b':
                    out->push_back('\b');
                    break;
                case 'f':
                    out->push_back('\f');
                    break;
                case 'n':
                    out->push_back('\n');
                    break;
                case 'r':
                    out->push_back('\r');
                    break;
                case 't':
                    out->push_back('\t');
                    break;
                case 'u': {
                    if (!need(4u)) {
                        *error = "truncated";
                        return false;
                    }
                    uint32_t code = 0u;
                    for (int digit = 0; digit < 4; ++digit) {
                        const char h = text_[pos_++];
                        uint32_t nibble = 0u;
                        if (h >= '0' && h <= '9') {
                            nibble = static_cast<uint32_t>(h - '0');
                        } else if (h >= 'a' && h <= 'f') {
                            nibble = static_cast<uint32_t>(h - 'a' + 10);
                        } else if (h >= 'A' && h <= 'F') {
                            nibble = static_cast<uint32_t>(h - 'A' + 10);
                        } else {
                            *error = "bad-unicode-escape";
                            return false;
                        }
                        code = (code << 4u) | nibble;
                    }
                    if (code > 0x7fu) {
                        *error = "non-ascii-escape";
                        return false;
                    }
                    out->push_back(static_cast<char>(code));
                    break;
                }
                default:
                    *error = "bad-escape";
                    return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                *error = "control-char";
                return false;
            } else {
                out->push_back(c);
            }
        }
    }

    bool parse_uint(uint64_t * out, std::string * error) {
        if (!need(1u)) {
            *error = "truncated";
            return false;
        }
        const size_t start = pos_;
        uint64_t value = 0u;
        while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
            const uint64_t digit =
                static_cast<uint64_t>(text_[pos_] - '0');
            if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
                *error = "uint-overflow";
                return false;
            }
            value = value * 10u + digit;
            ++pos_;
        }
        if (pos_ == start) {
            *error = "expected-uint";
            return false;
        }
        if (text_[start] == '0' && pos_ - start > 1u) {
            *error = "leading-zero";
            return false;
        }
        *out = value;
        return true;
    }

    std::string_view text_;
    Limits limits_;
    size_t pos_ = 0u;
};

// ---------------------------------------------------------------------------
// Report helpers
// ---------------------------------------------------------------------------

VerifyReport make_report(Status status, std::string detail) {
    VerifyReport report;
    report.status = status;
    report.reason = status_token(status);
    report.detail = std::move(detail);
    report.genesis_sha256 = genesis_sha256();
    return report;
}

} // namespace

// ---------------------------------------------------------------------------
// Scope / status
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic prototype: deterministic SHA-chain receipt ledger, "
           "classical scalar CPU only, no quantum speedup, no live-model "
           "accuracy claim, payloads hashed and never stored";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "Ok";
    case Status::OkAnchored:
        return "OkAnchored";
    case Status::NoDataAbsent:
        return "NoDataAbsent";
    case Status::NoDataEmpty:
        return "NoDataEmpty";
    case Status::NoDataMalformed:
        return "NoDataMalformed";
    case Status::NoDataTruncated:
        return "NoDataTruncated";
    case Status::NoDataLimit:
        return "NoDataLimit";
    case Status::NoDataInvalidRow:
        return "NoDataInvalidRow";
    case Status::RedTamper:
        return "RedTamper";
    case Status::RedGap:
        return "RedGap";
    case Status::RedReorder:
        return "RedReorder";
    case Status::RedDuplicate:
        return "RedDuplicate";
    case Status::RedChainBreak:
        return "RedChainBreak";
    case Status::RedGenesis:
        return "RedGenesis";
    case Status::RedTruncated:
        return "RedTruncated";
    }
    return "Unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "OK";
    case Status::OkAnchored:
        return "OK:anchored-tail";
    case Status::NoDataAbsent:
        return "NODATA:absent";
    case Status::NoDataEmpty:
        return "NODATA:empty";
    case Status::NoDataMalformed:
        return "NODATA:malformed";
    case Status::NoDataTruncated:
        return "NODATA:truncated";
    case Status::NoDataLimit:
        return "NODATA:limit";
    case Status::NoDataInvalidRow:
        return "NODATA:invalid-row";
    case Status::RedTamper:
        return "RED:tamper";
    case Status::RedGap:
        return "RED:gap";
    case Status::RedReorder:
        return "RED:reorder";
    case Status::RedDuplicate:
        return "RED:duplicate";
    case Status::RedChainBreak:
        return "RED:chain-break";
    case Status::RedGenesis:
        return "RED:genesis";
    case Status::RedTruncated:
        return "RED:truncated";
    }
    return "NODATA:unknown";
}

bool status_is_ok(Status status) noexcept {
    return status == Status::Ok || status == Status::OkAnchored;
}

bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0 &&
           static_cast<int32_t>(status) > -10;
}

bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= -10;
}

const char * row_status_name(RowStatus status) noexcept {
    switch (status) {
    case RowStatus::Ok:
        return "OK";
    case RowStatus::Skipped:
        return "SKIP";
    case RowStatus::NoData:
        return "NODATA";
    case RowStatus::Red:
        return "RED";
    }
    return "UNKNOWN";
}

bool row_status_from_name(std::string_view name, RowStatus * out) noexcept {
    if (name == "OK") {
        *out = RowStatus::Ok;
        return true;
    }
    if (name == "SKIP") {
        *out = RowStatus::Skipped;
        return true;
    }
    if (name == "NODATA") {
        *out = RowStatus::NoData;
        return true;
    }
    if (name == "RED") {
        *out = RowStatus::Red;
        return true;
    }
    return false;
}

std::string row_status_token(RowStatus status, std::string_view reason) {
    std::string token = row_status_name(status);
    if (status != RowStatus::Ok) {
        token.push_back(':');
        token.append(reason.data(), reason.size());
    }
    return token;
}

// ---------------------------------------------------------------------------
// Hashing / canonical row
// ---------------------------------------------------------------------------

bool is_hex_sha256(std::string_view value) noexcept {
    if (value.size() != kSha256HexBytes) return false;
    for (const char c : value) {
        if (!is_hex_digit(c)) return false;
    }
    return true;
}

std::string sha256_hex(std::string_view data) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

    size_t offset = 0u;
    while (data.size() - offset >= 64u) {
        uint8_t block[64];
        std::memcpy(block, data.data() + offset, sizeof block);
        sha256_compress(state, block);
        offset += 64u;
    }

    const size_t remainder = data.size() - offset;
    uint8_t tail[128] = {};
    if (remainder > 0u) {
        std::memcpy(tail, data.data() + offset, remainder);
    }
    tail[remainder] = 0x80u;
    const size_t tail_size = (remainder + 1u + 8u <= 64u) ? 64u : 128u;
    const uint64_t bit_length = static_cast<uint64_t>(data.size()) * 8u;
    for (size_t index = 0u; index < 8u; ++index) {
        tail[tail_size - 1u - index] =
            static_cast<uint8_t>(bit_length >> (8u * index));
    }
    sha256_compress(state, tail);
    if (tail_size == 128u) sha256_compress(state, tail + 64u);

    static const char * const kHex = "0123456789abcdef";
    std::string out;
    out.reserve(kSha256HexBytes);
    for (const uint32_t word : state) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(word >> static_cast<uint32_t>(shift)) & 0xfu]);
        }
    }
    return out;
}

std::string genesis_sha256() { return sha256_hex(kGenesisLabel); }

std::string canonical_row_preimage(const Row & row) {
    std::string out;
    out.reserve(320u);
    out += "{\"schema\":";
    append_json_string(out, kSchemaId);
    out += ",\"seq\":";
    append_u64(out, row.seq);
    out += ",\"kind\":";
    append_json_string(out, row.kind);
    out += ",\"suite\":";
    append_json_string(out, row.suite);
    out += ",\"status\":";
    append_json_string(out, row_status_name(row.status));
    out += ",\"reason\":";
    append_json_string(out, row.reason);
    out += ",\"payload_sha256\":";
    append_json_string(out, row.payload_sha256);
    out += ",\"prev_receipt_sha256\":";
    append_json_string(out, row.prev_receipt_sha256);
    out += ",\"ts_logical\":";
    append_u64(out, row.ts_logical);
    out += ",\"ts_wall\":";
    append_json_string(out, row.ts_wall);
    out.push_back('}');
    return out;
}

std::string row_json(const Row & row) {
    std::string out = canonical_row_preimage(row);
    out.pop_back(); // drop closing brace
    out += ",\"receipt_sha256\":";
    append_json_string(out, row.receipt_sha256);
    out.push_back('}');
    return out;
}

std::string compute_row_receipt_sha256(const Row & row) {
    return sha256_hex(canonical_row_preimage(row));
}

bool validate_row(const Row & row, const Limits & limits,
                  std::string * reason) {
    std::string detail;
    if (row.kind.empty() || row.kind.size() > limits.max_kind_bytes ||
        !all_chars(row.kind, is_ident_char)) {
        detail = "kind";
    } else if (row.suite.size() > limits.max_suite_bytes ||
               !all_chars(row.suite, is_ident_char)) {
        detail = "suite";
    } else if (row.status != RowStatus::Ok &&
               row.status != RowStatus::Skipped &&
               row.status != RowStatus::NoData &&
               row.status != RowStatus::Red) {
        detail = "status";
    } else if (row.status == RowStatus::Ok) {
        if (!row.reason.empty()) detail = "reason-unexpected";
    } else if (row.reason.empty() ||
               row.reason.size() > limits.max_reason_bytes ||
               !all_chars(row.reason, is_reason_char)) {
        detail = "reason";
    }
    // Independent checks: keep them outside the status branch above so an OK
    // row is still checked for hashes and timestamp shape.
    if (detail.empty() && !is_hex_sha256(row.payload_sha256)) {
        detail = "payload_sha256";
    }
    if (detail.empty() && !is_hex_sha256(row.prev_receipt_sha256)) {
        detail = "prev_receipt_sha256";
    }
    if (detail.empty() && !is_hex_sha256(row.receipt_sha256)) {
        detail = "receipt_sha256";
    }
    if (detail.empty() && (row.ts_wall.size() > limits.max_ts_wall_bytes ||
                           !all_chars(row.ts_wall, is_wall_char))) {
        detail = "ts_wall";
    }
    if (!detail.empty()) {
        if (reason != nullptr) *reason = detail;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Append / verify
// ---------------------------------------------------------------------------

std::string Ledger::head_sha256() const {
    if (rows.empty()) return genesis_sha256();
    return rows.back().receipt_sha256;
}

AppendResult append(Ledger & ledger, const AppendInput & input) {
    AppendResult result;
    if (ledger.rows.size() >= ledger.limits.max_rows) {
        result.status = Status::NoDataLimit;
        result.reason = status_token(Status::NoDataLimit);
        return result;
    }
    Row row;
    row.seq = static_cast<uint64_t>(ledger.rows.size());
    row.kind = input.kind;
    row.suite = input.suite;
    row.status = input.status;
    row.reason = input.reason;
    row.payload_sha256 = sha256_hex(input.payload);
    row.prev_receipt_sha256 = ledger.head_sha256();
    row.ts_logical = ledger.next_logical;
    row.ts_wall = input.ts_wall;
    row.receipt_sha256 = compute_row_receipt_sha256(row);

    std::string detail;
    if (!validate_row(row, ledger.limits, &detail)) {
        result.status = Status::NoDataInvalidRow;
        result.reason = status_token(Status::NoDataInvalidRow);
        return result;
    }
    ledger.rows.push_back(row);
    ++ledger.next_logical;
    result.status = Status::Ok;
    result.reason = status_token(Status::Ok);
    result.row = std::move(row);
    return result;
}

bool VerifyReport::ok() const noexcept { return status_is_ok(status); }
bool VerifyReport::red() const noexcept { return status_is_red(status); }
bool VerifyReport::nodata() const noexcept { return status_is_nodata(status); }

VerifyReport verify_rows(const std::vector<Row> & rows,
                         const VerifyOptions & options) {
    VerifyReport report;
    report.rows = rows.size();
    report.genesis_sha256 = genesis_sha256();
    const std::string anchor =
        options.anchor_prev.empty() ? report.genesis_sha256
                                   : options.anchor_prev;
    report.anchor_prev_sha256 = anchor;
    if (!is_hex_sha256(anchor)) {
        return make_report(Status::RedGenesis, "anchor-not-sha256");
    }
    report.anchor_prev_sha256 = anchor;

    const auto row_failure = [&report](Status status, uint64_t seq,
                                       std::string detail) {
        VerifyReport out = make_report(status, std::move(detail));
        out.rows = report.rows;
        out.anchor_prev_sha256 = report.anchor_prev_sha256;
        out.has_bad_seq = true;
        out.first_bad_seq = seq;
        return out;
    };

    if (rows.empty()) {
        report.head_sha256 = anchor;
        if (!options.allow_empty) {
            return make_report(Status::NoDataAbsent, "no-rows");
        }
        if (!options.expected_head.empty() &&
            anchor != options.expected_head) {
            return make_report(Status::RedTamper, "head-mismatch");
        }
        if (options.expected_rows != kNoExpectedRows &&
            options.expected_rows != 0u) {
            return make_report(Status::RedTruncated, "row-count-short");
        }
        report.status = Status::Ok;
        report.reason = status_token(Status::Ok);
        report.verified_from_seq = options.first_seq;
        return report;
    }

    // Pass 1: field validity and duplicate identity.
    std::vector<uint64_t> seqs;
    seqs.reserve(rows.size());
    std::vector<std::string> receipts;
    receipts.reserve(rows.size());
    for (size_t index = 0u; index < rows.size(); ++index) {
        const Row & row = rows[index];
        std::string detail;
        if (!validate_row(row, options.limits, &detail)) {
            return row_failure(Status::NoDataInvalidRow, row.seq,
                               "row:" + std::to_string(index) + ":" + detail);
        }
        if (std::find(seqs.begin(), seqs.end(), row.seq) != seqs.end()) {
            return row_failure(Status::RedDuplicate, row.seq,
                               "seq:" + std::to_string(row.seq));
        }
        if (std::find(receipts.begin(), receipts.end(),
                      row.receipt_sha256) != receipts.end()) {
            return row_failure(Status::RedDuplicate, row.seq,
                               "receipt:" + std::to_string(index));
        }
        seqs.push_back(row.seq);
        receipts.push_back(row.receipt_sha256);
    }

    // Pass 2: dense ordering. A pure permutation is a reorder; anything else
    // with holes is a gap (deleted row).
    std::vector<uint64_t> sorted = seqs;
    std::sort(sorted.begin(), sorted.end());
    bool permutation = true;
    for (size_t index = 0u; index < sorted.size(); ++index) {
        if (sorted[index] != options.first_seq + static_cast<uint64_t>(index)) {
            permutation = false;
            break;
        }
    }
    for (size_t index = 0u; index < seqs.size(); ++index) {
        const uint64_t expected = options.first_seq +
                                  static_cast<uint64_t>(index);
        if (seqs[index] != expected) {
            return row_failure(permutation ? Status::RedReorder
                                           : Status::RedGap,
                               seqs[index],
                               "position:" + std::to_string(index));
        }
    }

    // Pass 3: local digest and chain link.
    std::string previous = anchor;
    for (size_t index = 0u; index < rows.size(); ++index) {
        const Row & row = rows[index];
        if (row.receipt_sha256 != compute_row_receipt_sha256(row)) {
            return row_failure(Status::RedTamper, row.seq,
                               "row-digest:" + std::to_string(index));
        }
        if (row.prev_receipt_sha256 != previous) {
            return row_failure(Status::RedChainBreak, row.seq,
                               "prev:" + std::to_string(index));
        }
        previous = row.receipt_sha256;
    }

    report.head_sha256 = previous;
    report.verified_rows = rows.size();
    report.verified_from_seq = options.first_seq;

    if (!options.expected_head.empty() &&
        previous != options.expected_head) {
        return make_report(Status::RedTamper, "head-mismatch");
    }
    if (options.expected_rows != kNoExpectedRows) {
        if (rows.size() < options.expected_rows) {
            return make_report(Status::RedTruncated, "row-count-short");
        }
        if (rows.size() > options.expected_rows) {
            return make_report(Status::RedTamper, "row-count-long");
        }
    }

    report.status = Status::Ok;
    report.reason = status_token(Status::Ok);
    return report;
}

VerifyReport verify(const Ledger & ledger, const VerifyOptions & options) {
    return verify_rows(ledger.rows, options);
}

// ---------------------------------------------------------------------------
// Matched plain-list control
// ---------------------------------------------------------------------------

AppendResult plain_append(PlainList & list, const AppendInput & input) {
    AppendResult result;
    if (list.rows.size() >= list.limits.max_rows) {
        result.status = Status::NoDataLimit;
        result.reason = status_token(Status::NoDataLimit);
        return result;
    }
    Row row;
    row.seq = static_cast<uint64_t>(list.rows.size());
    row.kind = input.kind;
    row.suite = input.suite;
    row.status = input.status;
    row.reason = input.reason;
    row.payload_sha256 = sha256_hex(input.payload);
    row.prev_receipt_sha256 = genesis_sha256(); // ignored by plain_verify
    row.ts_logical = static_cast<uint64_t>(list.rows.size());
    row.ts_wall = input.ts_wall;
    row.receipt_sha256 = compute_row_receipt_sha256(row);

    std::string detail;
    if (!validate_row(row, list.limits, &detail)) {
        result.status = Status::NoDataInvalidRow;
        result.reason = status_token(Status::NoDataInvalidRow);
        return result;
    }
    list.rows.push_back(row);
    result.status = Status::Ok;
    result.reason = status_token(Status::Ok);
    result.row = std::move(row);
    return result;
}

VerifyReport plain_verify(const PlainList & list) {
    VerifyReport report;
    report.rows = list.rows.size();
    report.genesis_sha256 = genesis_sha256();
    report.anchor_prev_sha256 = report.genesis_sha256;
    for (size_t index = 0u; index < list.rows.size(); ++index) {
        const Row & row = list.rows[index];
        std::string detail;
        if (!validate_row(row, list.limits, &detail)) {
            return make_report(Status::NoDataInvalidRow,
                               "row:" + std::to_string(index) + ":" + detail);
        }
        // Row-local digest only. No seq, order, prev or head check: that is
        // exactly the weakness this control demonstrates.
        if (row.receipt_sha256 != compute_row_receipt_sha256(row)) {
            return make_report(Status::RedTamper,
                               "row-digest:" + std::to_string(index));
        }
    }
    report.head_sha256 = list.rows.empty()
                             ? report.genesis_sha256
                             : list.rows.back().receipt_sha256;
    report.verified_rows = list.rows.size();
    report.status = Status::Ok;
    report.reason = status_token(Status::Ok);
    return report;
}

// ---------------------------------------------------------------------------
// JSONL export / import
// ---------------------------------------------------------------------------

ExportResult export_jsonl(const std::vector<Row> & rows,
                          const Limits & limits) {
    ExportResult result;
    result.rows = 0u;
    if (rows.size() > limits.max_rows) {
        result.status = Status::NoDataLimit;
        result.reason = status_token(Status::NoDataLimit);
        return result;
    }
    std::string text;
    for (size_t index = 0u; index < rows.size(); ++index) {
        std::string detail;
        if (!validate_row(rows[index], limits, &detail)) {
            result.status = Status::NoDataInvalidRow;
            result.reason = status_token(Status::NoDataInvalidRow);
            return result;
        }
        const std::string line = row_json(rows[index]);
        if (line.size() > limits.max_row_json_bytes) {
            result.status = Status::NoDataLimit;
            result.reason = status_token(Status::NoDataLimit);
            return result;
        }
        if (text.size() + line.size() + 1u > limits.max_jsonl_bytes) {
            result.status = Status::NoDataLimit;
            result.reason = status_token(Status::NoDataLimit);
            return result;
        }
        text += line;
        text.push_back('\n');
    }
    result.status = Status::Ok;
    result.reason = status_token(Status::Ok);
    result.text = std::move(text);
    result.rows = rows.size();
    return result;
}

ExportResult export_jsonl(const Ledger & ledger, const Limits & limits) {
    return export_jsonl(ledger.rows, limits);
}

ImportResult import_jsonl(std::string_view text, const Limits & limits) {
    ImportResult result;
    result.ledger.limits = limits;
    if (text.empty()) {
        result.status = Status::NoDataAbsent;
        result.reason = status_token(Status::NoDataAbsent);
        result.verify = make_report(Status::NoDataAbsent, "empty-text");
        return result;
    }
    if (text.size() > limits.max_jsonl_bytes) {
        result.status = Status::NoDataLimit;
        result.reason = status_token(Status::NoDataLimit);
        result.verify = make_report(Status::NoDataLimit, "jsonl-bytes");
        return result;
    }

    size_t pos = 0u;
    size_t line_number = 0u;
    while (pos < text.size()) {
        const size_t newline = text.find('\n', pos);
        const bool last = newline == std::string_view::npos;
        const std::string_view line =
            last ? text.substr(pos) : text.substr(pos, newline - pos);
        pos = last ? text.size() : newline + 1u;
        if (line.empty()) {
            if (last) break;
            result.status = Status::NoDataMalformed;
            result.reason = status_token(Status::NoDataMalformed);
            result.verify = make_report(
                Status::NoDataMalformed,
                "blank-line:" + std::to_string(line_number));
            return result;
        }
        ++line_number;
        if (line.size() > limits.max_row_json_bytes) {
            result.status = Status::NoDataLimit;
            result.reason = status_token(Status::NoDataLimit);
            result.verify = make_report(Status::NoDataLimit,
                                        "row-bytes:" +
                                            std::to_string(line_number));
            return result;
        }
        if (result.ledger.rows.size() >= limits.max_rows) {
            result.status = Status::NoDataLimit;
            result.reason = status_token(Status::NoDataLimit);
            result.verify = make_report(Status::NoDataLimit, "row-count");
            return result;
        }

        Row row;
        std::string error;
        bool truncated = false;
        RowJsonParser parser(line, limits);
        if (!parser.parse(&row, &error, &truncated)) {
            result.status = truncated ? Status::NoDataTruncated
                                      : Status::NoDataMalformed;
            result.reason = status_token(result.status);
            result.verify = make_report(
                result.status,
                "line:" + std::to_string(line_number) + ":" + error);
            return result;
        }
        std::string detail;
        if (!validate_row(row, limits, &detail)) {
            result.status = Status::NoDataInvalidRow;
            result.reason = status_token(Status::NoDataInvalidRow);
            result.verify = make_report(
                Status::NoDataInvalidRow,
                "line:" + std::to_string(line_number) + ":" + detail);
            return result;
        }
        result.ledger.rows.push_back(std::move(row));
    }

    if (result.ledger.rows.empty()) {
        result.status = Status::NoDataAbsent;
        result.reason = status_token(Status::NoDataAbsent);
        result.verify = make_report(Status::NoDataAbsent, "no-rows");
        return result;
    }
    result.ledger.next_logical = result.ledger.rows.back().ts_logical + 1u;
    result.verify = verify(result.ledger);
    result.status = result.verify.status;
    result.reason = result.verify.reason;
    return result;
}

// ---------------------------------------------------------------------------
// Rotation / retention
// ---------------------------------------------------------------------------

RotateResult rotate(const Ledger & ledger, uint32_t max_rows_per_segment) {
    RotateResult result;
    if (max_rows_per_segment == 0u) {
        result.status = Status::NoDataInvalidRow;
        result.reason = status_token(Status::NoDataInvalidRow);
        return result;
    }
    const size_t chunk = static_cast<size_t>(max_rows_per_segment);
    for (size_t start = 0u; start < ledger.rows.size(); start += chunk) {
        if (result.segments.size() >= ledger.limits.max_segments) {
            result.status = Status::NoDataLimit;
            result.reason = status_token(Status::NoDataLimit);
            result.segments.clear();
            return result;
        }
        const size_t stop = std::min(start + chunk, ledger.rows.size());
        Segment segment;
        segment.rows.assign(ledger.rows.begin() + static_cast<std::ptrdiff_t>(start),
                            ledger.rows.begin() + static_cast<std::ptrdiff_t>(stop));
        segment.first_seq = segment.rows.front().seq;
        segment.last_seq = segment.rows.back().seq;
        segment.anchor_prev = start == 0u
                                  ? genesis_sha256()
                                  : ledger.rows[start - 1u].receipt_sha256;
        segment.head_sha256 = segment.rows.back().receipt_sha256;
        result.segments.push_back(std::move(segment));
    }
    result.status = Status::Ok;
    result.reason = status_token(Status::Ok);
    return result;
}

VerifyReport verify_segments(const std::vector<Segment> & segments,
                             const VerifyOptions & options) {
    if (segments.empty()) {
        return verify_rows({}, options);
    }
    const std::string anchor =
        options.anchor_prev.empty() ? genesis_sha256() : options.anchor_prev;
    std::string expected_anchor = anchor;
    uint64_t expected_seq = options.first_seq;
    std::vector<Row> flat;

    for (size_t index = 0u; index < segments.size(); ++index) {
        const Segment & segment = segments[index];
        if (segment.rows.empty()) {
            return make_report(Status::NoDataInvalidRow,
                               "empty-segment:" + std::to_string(index));
        }
        if (segment.first_seq != segment.rows.front().seq ||
            segment.last_seq != segment.rows.back().seq) {
            return make_report(Status::NoDataInvalidRow,
                               "segment-range:" + std::to_string(index));
        }
        if (segment.anchor_prev != expected_anchor) {
            return make_report(Status::RedChainBreak,
                               "segment-anchor:" + std::to_string(index));
        }
        if (segment.head_sha256 != segment.rows.back().receipt_sha256) {
            return make_report(Status::RedTamper,
                               "segment-head:" + std::to_string(index));
        }
        if (segment.first_seq != expected_seq) {
            return make_report(segment.first_seq > expected_seq
                                   ? Status::RedGap
                                   : Status::RedReorder,
                               "segment-seq:" + std::to_string(index));
        }
        flat.insert(flat.end(), segment.rows.begin(), segment.rows.end());
        expected_anchor = segment.head_sha256;
        expected_seq = segment.last_seq + 1u;
    }

    VerifyOptions inner = options;
    inner.anchor_prev = anchor;
    inner.first_seq = flat.front().seq;
    return verify_rows(flat, inner);
}

RetainResult apply_retention(const std::vector<Segment> & segments,
                            size_t keep_last_segments) {
    RetainResult result;
    if (segments.empty()) {
        result.status = Status::NoDataAbsent;
        result.reason = status_token(Status::NoDataAbsent);
        return result;
    }
    // Never drop the newest segment: the verification tail is always kept.
    size_t keep = keep_last_segments;
    if (keep == 0u) keep = 1u;
    if (keep > segments.size()) keep = segments.size();
    const size_t drop = segments.size() - keep;

    RetainedLedger & retained = result.retained;
    retained.segments.assign(
        segments.begin() + static_cast<std::ptrdiff_t>(drop), segments.end());
    if (drop == 0u) {
        retained.prefix_pruned = false;
        retained.anchor_prev = genesis_sha256();
        retained.pruned_through_seq = 0u;
        retained.pruned_rows = 0u;
        retained.pruned_head_sha256.clear();
    } else {
        const Segment & last_dropped = segments[drop - 1u];
        retained.prefix_pruned = true;
        retained.anchor_prev = last_dropped.head_sha256;
        retained.pruned_through_seq = last_dropped.last_seq;
        retained.pruned_head_sha256 = last_dropped.head_sha256;
        retained.pruned_rows = 0u;
        for (size_t index = 0u; index < drop; ++index) {
            retained.pruned_rows += segments[index].rows.size();
        }
    }
    result.status = Status::Ok;
    result.reason = status_token(Status::Ok);
    return result;
}

VerifyReport verify_retained(const RetainedLedger & retained,
                             const VerifyOptions & options) {
    if (retained.segments.empty()) {
        return make_report(Status::NoDataAbsent, "no-retained-segments");
    }
    VerifyOptions inner = options;
    if (inner.anchor_prev.empty()) {
        inner.anchor_prev = retained.prefix_pruned
                                ? retained.anchor_prev
                                : genesis_sha256();
    }
    if (!retained.segments.front().rows.empty()) {
        inner.first_seq = retained.segments.front().rows.front().seq;
    }
    VerifyReport report = verify_segments(retained.segments, inner);
    if (report.ok() && retained.prefix_pruned) {
        report.status = Status::OkAnchored;
        report.reason = status_token(Status::OkAnchored);
        report.prefix_pruned = true;
        report.verified_from_seq = retained.pruned_through_seq + 1u;
        report.pruned_through_seq = retained.pruned_through_seq;
        report.pruned_rows = retained.pruned_rows;
        report.pruned_head_sha256 = retained.pruned_head_sha256;
    }
    return report;
}

// ---------------------------------------------------------------------------
// Independent verify CLI / helper
// ---------------------------------------------------------------------------

CliResult verify_jsonl_cli(std::string_view jsonl, const Limits & limits) {
    CliResult result;
    const ImportResult imported = import_jsonl(jsonl, limits);
    std::string json = "{\"status\":";
    append_json_string(json, status_token(imported.status));
    json += ",\"rows\":";
    append_u64(json, static_cast<uint64_t>(imported.verify.rows));
    json += ",\"head_sha256\":";
    append_json_string(json, imported.verify.head_sha256);
    json += ",\"detail\":";
    append_json_string(json, imported.verify.detail);
    if (imported.verify.has_bad_seq) {
        json += ",\"first_bad_seq\":";
        append_u64(json, imported.verify.first_bad_seq);
    }
    if (imported.verify.prefix_pruned) {
        json += ",\"prefix_pruned\":true,\"pruned_through_seq\":";
        append_u64(json, imported.verify.pruned_through_seq);
    }
    json.push_back('}');
    result.json = std::move(json);
    result.exit_code = status_is_ok(imported.status)
                           ? 0
                           : (status_is_red(imported.status) ? 1 : 2);
    return result;
}

int verify_jsonl_cli(std::istream & in, std::ostream & out,
                     const Limits & limits) {
    std::string text;
    char buffer[4096];
    while (in) {
        in.read(buffer, static_cast<std::streamsize>(sizeof buffer));
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        text.append(buffer, static_cast<size_t>(got));
        if (text.size() > limits.max_jsonl_bytes) break;
    }
    const CliResult result = verify_jsonl_cli(text, limits);
    out << result.json << '\n';
    return result.exit_code;
}

} // namespace receipt_ledger
} // namespace cyber_llama

// Optional standalone verifier:
//   g++ -std=c++17 -O2 -DCYBER_RECEIPT_LEDGER_CLI_MAIN
//       src/cyber/receipt_ledger.cpp -o receipt-ledger-verify
#ifdef CYBER_RECEIPT_LEDGER_CLI_MAIN
int main(int argc, char ** argv) {
    cyber_llama::receipt_ledger::Limits limits;
    std::ifstream file;
    std::istream * in = &std::cin;
    if (argc > 1 && std::string(argv[1]) != "-") {
        file.open(argv[1], std::ios::binary);
        if (!file) {
            std::cout << "{\"status\":\"NODATA:absent\"}\n";
            return 2;
        }
        in = &file;
    }
    return cyber_llama::receipt_ledger::verify_jsonl_cli(*in, std::cout, limits);
}
#endif
