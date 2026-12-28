// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_adapter_bank; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (W13 per-loop low-rank adapter bank artifact and runtime design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// loop_adapter_bank.cpp - versioned, checksummed per-loop low-rank adapter
// bank artifact with a deterministic bounded-residual runtime application.
// Classical CPU arithmetic, C++17 standard library only.

#include "cyber_llama/loop_adapter_bank.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

namespace cyber_llama {
namespace loop_adapter {

namespace {

const char * const kHeader = "cyber-llama.loop-adapter-bank";

uint32_t rotr(uint32_t value, uint32_t shift) noexcept {
    return (value >> shift) | (value << (32u - shift));
}

const std::array<uint32_t, 64> & sha256_k() {
    static const std::array<uint32_t, 64> table = {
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
    return table;
}

Report fail(Status status, const char * reason, std::string detail = {}) {
    Report out;
    out.status = status;
    out.token = status_token(status, reason);
    out.detail = std::move(detail);
    return out;
}

Report ok(Bank bank) {
    Report out;
    out.status = Status::Ok;
    out.token = "OBSERVED";
    out.bank = std::move(bank);
    return out;
}

std::string hex_double(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%a", value);
    return std::string(buffer);
}

bool parse_hex_double(std::string_view text, double & out) noexcept {
    if (text.empty()) return false;
    const std::string copy(text);
    char * end = nullptr;
    errno = 0;
    const double value = std::strtod(copy.c_str(), &end);
    if (end == nullptr || end != copy.c_str() + copy.size()) return false;
    if (errno == ERANGE) return false;
    if (!std::isfinite(value)) return false;
    out = value;
    return true;
}

bool parse_u32(std::string_view text, uint32_t & out) noexcept {
    if (text.empty()) return false;
    uint64_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        value = value * 10u + static_cast<uint64_t>(c - '0');
        if (value > 0xFFFFFFFFull) return false;
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool finite(double value) noexcept { return std::isfinite(value); }

bool valid_provenance(const std::string & value) noexcept {
    return value == "none" || is_sha256_hex(value);
}

std::vector<std::string> split_lines(std::string_view text) {
    std::vector<std::string> lines;
    std::size_t begin = 0;
    while (begin < text.size()) {
        const std::size_t end = text.find('\n', begin);
        if (end == std::string_view::npos) {
            lines.emplace_back(text.substr(begin));
            break;
        }
        lines.emplace_back(text.substr(begin, end - begin));
        begin = end + 1;
    }
    return lines;
}

struct Tokenizer {
    std::string_view line;
    std::size_t index = 0;

    bool done() const noexcept { return index >= line.size(); }

    bool next(std::string_view & token) noexcept {
        while (index < line.size() && line[index] == ' ') ++index;
        if (index >= line.size()) return false;
        const std::size_t begin = index;
        while (index < line.size() && line[index] != ' ') ++index;
        token = line.substr(begin, index - begin);
        return true;
    }
};

std::size_t a_count(const Bank & bank) {
    return static_cast<std::size_t>(bank.n_loops) * bank.adapter_rank *
           bank.hidden_dim;
}

std::size_t b_count(const Bank & bank) {
    return static_cast<std::size_t>(bank.n_loops) * bank.hidden_dim *
           bank.adapter_rank;
}

bool scalar_shape_valid(const Bank & bank) noexcept {
    if (bank.schema_version < kMinSupportedVersion ||
        bank.schema_version > kMaxSupportedVersion) {
        return false;
    }
    if (bank.hidden_dim == 0 || bank.hidden_dim > kMaxHiddenDim) return false;
    if (bank.feature_dim == 0 || bank.feature_dim > kMaxFeatureDim) return false;
    if (bank.num_classes == 0 || bank.num_classes > kMaxClasses) return false;
    if (bank.n_loops == 0 || bank.n_loops > kMaxLoops) return false;
    if (bank.adapter_rank == 0 || bank.adapter_rank > kMaxRank) return false;
    if (!(bank.alpha > 0.0 && bank.alpha <= 1.0)) return false;
    if (!valid_provenance(bank.provenance_parameters_sha256)) return false;
    if (!valid_provenance(bank.provenance_config_sha256)) return false;
    if (!valid_provenance(bank.provenance_dataset_sha256)) return false;
    return true;
}

bool shape_valid(const Bank & bank) noexcept {
    if (!scalar_shape_valid(bank)) return false;
    if (bank.adapter_a.size() != a_count(bank)) return false;
    if (bank.adapter_b.size() != b_count(bank)) return false;
    return true;
}

bool weights_finite(const Bank & bank) noexcept {
    for (double value : bank.adapter_a) {
        if (!finite(value) || std::fabs(value) > kMaxAbsWeight) return false;
    }
    for (double value : bank.adapter_b) {
        if (!finite(value) || std::fabs(value) > kMaxAbsWeight) return false;
    }
    return true;
}

void append_vector(std::string & out, const std::vector<double> & values,
                   std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        out.push_back(' ');
        out += hex_double(values[i]);
    }
}

}  // namespace

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::NoData: return "nodata";
        case Status::Red: return "red";
    }
    return "red";
}

std::string status_token(Status status, const std::string & reason) {
    switch (status) {
        case Status::Ok: return "OBSERVED";
        case Status::NoData: return "NODATA:" + reason;
        case Status::Red: break;
    }
    return "RED:" + reason;
}

std::string sha256_hex(std::string_view bytes) {
    std::array<uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                0x1f83d9abu, 0x5be0cd19u};
    const std::array<uint32_t, 64> & k = sha256_k();
    const uint64_t bit_length = static_cast<uint64_t>(bytes.size()) * 8u;

    auto compress = [&](const uint8_t * block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::size_t offset = 0;
    while (bytes.size() - offset >= 64) {
        compress(reinterpret_cast<const uint8_t *>(bytes.data()) + offset);
        offset += 64;
    }
    uint8_t tail[128] = {};
    const std::size_t remaining = bytes.size() - offset;
    if (remaining != 0) {
        std::memcpy(tail, bytes.data() + offset, remaining);
    }
    tail[remaining] = 0x80u;
    const std::size_t padded = remaining + 1 + 8 <= 64 ? 64 : 128;
    for (int i = 0; i < 8; ++i) {
        tail[padded - 1 - i] =
            static_cast<uint8_t>((bit_length >> (8u * static_cast<uint64_t>(i))) & 0xFFu);
    }
    compress(tail);
    if (padded == 128) compress(tail + 64);

    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(digits[(word >> shift) & 0xFu]);
        }
    }
    return out;
}

bool is_sha256_hex(std::string_view value) noexcept {
    if (value.size() != 64) return false;
    for (char c : value) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

Report make_bank(uint32_t feature_dim, uint32_t hidden_dim, uint32_t num_classes,
                 uint32_t n_loops, uint32_t adapter_rank, double alpha,
                 const std::vector<double> & adapter_a,
                 const std::vector<double> & adapter_b,
                 const std::string & provenance_parameters_sha256,
                 const std::string & provenance_config_sha256,
                 const std::string & provenance_dataset_sha256) {
    Bank bank;
    bank.schema_version = kSchemaVersion;
    bank.feature_dim = feature_dim;
    bank.hidden_dim = hidden_dim;
    bank.num_classes = num_classes;
    bank.n_loops = n_loops;
    bank.adapter_rank = adapter_rank;
    bank.alpha = alpha;
    bank.adapter_a = adapter_a;
    bank.adapter_b = adapter_b;
    bank.provenance_parameters_sha256 = provenance_parameters_sha256;
    bank.provenance_config_sha256 = provenance_config_sha256;
    bank.provenance_dataset_sha256 = provenance_dataset_sha256;
    Report sealed = seal_bank(bank);
    if (!sealed.ok()) return sealed;
    return ok(sealed.bank);
}

std::string bank_body(const Bank & bank) {
    std::string out;
    out += kHeader;
    out.push_back(' ');
    out += std::to_string(bank.schema_version);
    out.push_back('\n');
    out += "feature_dim " + std::to_string(bank.feature_dim) + "\n";
    out += "hidden_dim " + std::to_string(bank.hidden_dim) + "\n";
    out += "num_classes " + std::to_string(bank.num_classes) + "\n";
    out += "n_loops " + std::to_string(bank.n_loops) + "\n";
    out += "adapter_rank " + std::to_string(bank.adapter_rank) + "\n";
    out += "alpha " + hex_double(bank.alpha) + "\n";
    out += "provenance_parameters_sha256 " + bank.provenance_parameters_sha256 + "\n";
    out += "provenance_config_sha256 " + bank.provenance_config_sha256 + "\n";
    out += "provenance_dataset_sha256 " + bank.provenance_dataset_sha256 + "\n";
    const std::size_t r = bank.adapter_rank;
    const std::size_t h = bank.hidden_dim;
    for (std::size_t p = 0; p < bank.n_loops; ++p) {
        out += "loop " + std::to_string(p) + " a";
        append_vector(out, bank.adapter_a, p * r * h, (p + 1) * r * h);
        out.push_back('\n');
        out += "loop " + std::to_string(p) + " b";
        append_vector(out, bank.adapter_b, p * h * r, (p + 1) * h * r);
        out.push_back('\n');
    }
    return out;
}

std::string bank_body_sha256(const Bank & bank) {
    return sha256_hex(bank_body(bank));
}

Report seal_bank(Bank & bank) {
    if (!shape_valid(bank)) {
        if (bank.schema_version < kMinSupportedVersion ||
            bank.schema_version > kMaxSupportedVersion) {
            return fail(Status::Red, "bank-version");
        }
        return fail(Status::Red, "bank-shape");
    }
    if (!weights_finite(bank)) {
        return fail(Status::Red, "bank-nonfinite");
    }
    const std::string body = bank_body(bank);
    bank.body_sha256 = sha256_hex(body);
    bank.bank_sha256 = sha256_hex(body + "body_sha256 " + bank.body_sha256 + "\n");
    return ok(bank);
}

std::string serialize_bank(const Bank & bank) {
    std::string out = bank_body(bank);
    out += "body_sha256 " + bank.body_sha256 + "\n";
    out += "bank_sha256 " + bank.bank_sha256 + "\n";
    return out;
}

Report verify_bank(const Bank & bank) {
    if (!shape_valid(bank)) {
        if (bank.schema_version < kMinSupportedVersion ||
            bank.schema_version > kMaxSupportedVersion) {
            return fail(Status::Red, "bank-version");
        }
        return fail(Status::Red, "bank-shape");
    }
    if (!weights_finite(bank)) {
        return fail(Status::Red, "bank-nonfinite");
    }
    const std::string body = bank_body(bank);
    const std::string expected_body = sha256_hex(body);
    if (bank.body_sha256 != expected_body) {
        return fail(Status::Red, "bank-tamper", "body_sha256 mismatch");
    }
    const std::string expected_bank =
            sha256_hex(body + "body_sha256 " + expected_body + "\n");
    if (bank.bank_sha256 != expected_bank) {
        return fail(Status::Red, "bank-tamper", "bank_sha256 mismatch");
    }
    return ok(bank);
}

Report deserialize_bank(std::string_view text) {
    if (text.empty()) {
        return fail(Status::NoData, "bank-empty");
    }
    if (text.size() > kMaxBankBytes) {
        return fail(Status::Red, "bank-shape", "artifact exceeds size limit");
    }
    std::vector<std::string> lines = split_lines(text);
    if (lines.empty()) {
        return fail(Status::NoData, "bank-empty");
    }

    Bank bank;
    std::size_t index = 0;

    // Header: "<kHeader> <version>".
    {
        if (index >= lines.size()) return fail(Status::Red, "bank-malformed");
        Tokenizer tokenizer{lines[index], 0};
        std::string_view word;
        std::string_view version;
        if (!tokenizer.next(word) || word != kHeader ||
            !tokenizer.next(version) || !tokenizer.done()) {
            return fail(Status::Red, "bank-malformed", "bad header");
        }
        uint32_t parsed = 0;
        if (!parse_u32(version, parsed)) {
            return fail(Status::Red, "bank-malformed", "bad version");
        }
        if (parsed < kMinSupportedVersion || parsed > kMaxSupportedVersion) {
            return fail(Status::Red, "bank-version");
        }
        bank.schema_version = parsed;
        ++index;
    }

    auto parse_fixed = [&](const char * key, auto && assign) -> Report {
        if (index >= lines.size()) {
            return fail(Status::Red, "bank-malformed", std::string("missing ") + key);
        }
        Tokenizer tokenizer{lines[index], 0};
        std::string_view name;
        std::string_view value;
        if (!tokenizer.next(name) || name != key || !tokenizer.next(value) ||
            !tokenizer.done()) {
            return fail(Status::Red, "bank-malformed", std::string("expected ") + key);
        }
        if (!assign(value)) {
            return fail(Status::Red, "bank-malformed",
                        std::string("invalid ") + key);
        }
        ++index;
        return ok(Bank{});
    };

    {
        Report error = parse_fixed("feature_dim", [&](std::string_view v) {
            return parse_u32(v, bank.feature_dim);
        });
        if (!error.ok()) return error;
        error = parse_fixed("hidden_dim", [&](std::string_view v) {
            return parse_u32(v, bank.hidden_dim);
        });
        if (!error.ok()) return error;
        error = parse_fixed("num_classes", [&](std::string_view v) {
            return parse_u32(v, bank.num_classes);
        });
        if (!error.ok()) return error;
        error = parse_fixed("n_loops", [&](std::string_view v) {
            return parse_u32(v, bank.n_loops);
        });
        if (!error.ok()) return error;
        error = parse_fixed("adapter_rank", [&](std::string_view v) {
            return parse_u32(v, bank.adapter_rank);
        });
        if (!error.ok()) return error;
        error = parse_fixed("alpha", [&](std::string_view v) {
            return parse_hex_double(v, bank.alpha);
        });
        if (!error.ok()) return error;
        error = parse_fixed("provenance_parameters_sha256", [&](std::string_view v) {
            bank.provenance_parameters_sha256 = std::string(v);
            return true;
        });
        if (!error.ok()) return error;
        error = parse_fixed("provenance_config_sha256", [&](std::string_view v) {
            bank.provenance_config_sha256 = std::string(v);
            return true;
        });
        if (!error.ok()) return error;
        error = parse_fixed("provenance_dataset_sha256", [&](std::string_view v) {
            bank.provenance_dataset_sha256 = std::string(v);
            return true;
        });
        if (!error.ok()) return error;
    }

    if (!scalar_shape_valid(bank)) {
        if (bank.schema_version < kMinSupportedVersion ||
            bank.schema_version > kMaxSupportedVersion) {
            return fail(Status::Red, "bank-version");
        }
        return fail(Status::Red, "bank-shape");
    }
    bank.adapter_a.assign(a_count(bank), 0.0);
    bank.adapter_b.assign(b_count(bank), 0.0);
    const std::size_t r = bank.adapter_rank;
    const std::size_t h = bank.hidden_dim;
    for (std::size_t p = 0; p < bank.n_loops; ++p) {
        for (int which = 0; which < 2; ++which) {
            if (index >= lines.size()) {
                return fail(Status::Red, "bank-malformed", "missing loop line");
            }
            Tokenizer tokenizer{lines[index], 0};
            std::string_view word;
            std::string_view loop_text;
            std::string_view tag;
            if (!tokenizer.next(word) || word != "loop" ||
                !tokenizer.next(loop_text) || !tokenizer.next(tag)) {
                return fail(Status::Red, "bank-malformed", "bad loop line");
            }
            uint32_t loop_value = 0;
            if (!parse_u32(loop_text, loop_value) || loop_value != p) {
                return fail(Status::Red, "bank-malformed", "loop order");
            }
            const std::size_t expected = which == 0 ? r * h : h * r;
            std::vector<double> values;
            values.reserve(expected);
            std::string_view token;
            while (tokenizer.next(token)) {
                double value = 0.0;
                if (!parse_hex_double(token, value)) {
                    return fail(Status::Red, "bank-malformed", "bad weight");
                }
                values.push_back(value);
            }
            if (values.size() != expected) {
                return fail(Status::Red, "bank-shape", "loop factor length");
            }
            if (which == 0) {
                if (tag != "a") return fail(Status::Red, "bank-malformed", "tag");
                for (std::size_t i = 0; i < expected; ++i) {
                    bank.adapter_a[p * r * h + i] = values[i];
                }
            } else {
                if (tag != "b") return fail(Status::Red, "bank-malformed", "tag");
                for (std::size_t i = 0; i < expected; ++i) {
                    bank.adapter_b[p * h * r + i] = values[i];
                }
            }
            ++index;
        }
    }

    // body_sha256 line.
    {
        if (index >= lines.size()) {
            return fail(Status::Red, "bank-malformed", "missing body_sha256");
        }
        Tokenizer tokenizer{lines[index], 0};
        std::string_view word;
        std::string_view value;
        if (!tokenizer.next(word) || word != "body_sha256" ||
            !tokenizer.next(value) || !tokenizer.done()) {
            return fail(Status::Red, "bank-malformed", "body_sha256 line");
        }
        bank.body_sha256 = std::string(value);
        ++index;
    }
    // bank_sha256 line.
    {
        if (index >= lines.size()) {
            return fail(Status::Red, "bank-malformed", "missing bank_sha256");
        }
        Tokenizer tokenizer{lines[index], 0};
        std::string_view word;
        std::string_view value;
        if (!tokenizer.next(word) || word != "bank_sha256" ||
            !tokenizer.next(value) || !tokenizer.done()) {
            return fail(Status::Red, "bank-malformed", "bank_sha256 line");
        }
        bank.bank_sha256 = std::string(value);
        ++index;
    }
    if (index != lines.size()) {
        return fail(Status::Red, "bank-malformed", "trailing lines");
    }

    Report verified = verify_bank(bank);
    if (!verified.ok()) return verified;
    // Exact canonical form (no whitespace/ordering slack): otherwise a
    // re-serialised-but-different artifact could hide bytes from the digest.
    if (serialize_bank(bank) != text) {
        return fail(Status::Red, "bank-malformed", "non-canonical encoding");
    }
    return ok(bank);
}

std::string bank_receipt_json(const Bank & bank) {
    std::string out = "{";
    out += "\"schema\":\"cyber-llama.loop-adapter-bank.receipt.v1\",";
    out += "\"version\":" + std::to_string(bank.schema_version) + ",";
    out += "\"feature_dim\":" + std::to_string(bank.feature_dim) + ",";
    out += "\"hidden_dim\":" + std::to_string(bank.hidden_dim) + ",";
    out += "\"num_classes\":" + std::to_string(bank.num_classes) + ",";
    out += "\"n_loops\":" + std::to_string(bank.n_loops) + ",";
    out += "\"adapter_rank\":" + std::to_string(bank.adapter_rank) + ",";
    out += "\"alpha\":\"" + hex_double(bank.alpha) + "\",";
    out += "\"body_sha256\":\"" + bank.body_sha256 + "\",";
    out += "\"bank_sha256\":\"" + bank.bank_sha256 + "\",";
    out += "\"provenance\":{\"parameters_sha256\":\"" +
           bank.provenance_parameters_sha256 + "\",\"config_sha256\":\"" +
           bank.provenance_config_sha256 + "\",\"dataset_sha256\":\"" +
           bank.provenance_dataset_sha256 + "\"}}";
    return out;
}

Report load_bank_file(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return fail(Status::NoData, "bank-missing", path);
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    if (!file.good() && !file.eof()) {
        return fail(Status::NoData, "bank-missing", path);
    }
    return deserialize_bank(buffer.str());
}

Report save_bank_file(const std::string & path, const Bank & bank) {
    Report verified = verify_bank(bank);
    if (!verified.ok()) return verified;
    const std::string text = serialize_bank(bank);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
        if (!file) {
            return fail(Status::NoData, "bank-io", path);
        }
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!file) {
            return fail(Status::NoData, "bank-io", path);
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return fail(Status::NoData, "bank-io", path);
    }
    return ok(bank);
}

Report apply_adapter(const Bank & bank, uint32_t loop_index,
                     const double * hidden, std::size_t count,
                     std::vector<double> & out) {
    Report verified = verify_bank(bank);
    if (!verified.ok()) return verified;
    if (loop_index >= bank.n_loops) {
        return fail(Status::NoData, "adapter-loop-out-of-range",
                    std::to_string(loop_index) + " >= " +
                            std::to_string(bank.n_loops));
    }
    if (count != bank.hidden_dim || (hidden == nullptr && count != 0)) {
        return fail(Status::Red, "adapter-dim-mismatch",
                    std::to_string(count) + " != " +
                            std::to_string(bank.hidden_dim));
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!finite(hidden[i])) {
            return fail(Status::Red, "bank-nonfinite", "input");
        }
    }
    const std::size_t h = bank.hidden_dim;
    const std::size_t r = bank.adapter_rank;
    const std::size_t a_base = static_cast<std::size_t>(loop_index) * r * h;
    const std::size_t b_base = static_cast<std::size_t>(loop_index) * h * r;
    std::vector<double> z(r, 0.0);
    for (std::size_t j = 0; j < r; ++j) {
        double acc = 0.0;
        for (std::size_t k = 0; k < h; ++k) {
            acc += bank.adapter_a[a_base + j * h + k] * hidden[k];
        }
        z[j] = acc;
    }
    out.assign(h, 0.0);
    for (std::size_t i = 0; i < h; ++i) {
        double acc = 0.0;
        for (std::size_t j = 0; j < r; ++j) {
            acc += bank.adapter_b[b_base + i * r + j] * z[j];
        }
        const double value = hidden[i] + std::tanh(acc);
        if (!finite(value)) {
            return fail(Status::Red, "bank-nonfinite", "output");
        }
        out[i] = value;
    }
    return ok(bank);
}

Report apply_adapter_inplace(const Bank & bank, uint32_t loop_index,
                             std::vector<double> & hidden) {
    std::vector<double> out;
    Report report = apply_adapter(bank, loop_index, hidden.data(), hidden.size(),
                                  out);
    if (!report.ok()) return report;
    hidden.swap(out);
    return report;
}

}  // namespace loop_adapter
}  // namespace cyber_llama
