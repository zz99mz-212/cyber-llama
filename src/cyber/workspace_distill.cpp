// -----------------------------------------------------------------------------
// Rights-gated workspace distillation dataset/protocol prototype
// (cyber-llama, clean-room, C++17 implementation).
//
// Deterministic: no threads, no wall-clock reads, no locale dependence, no
// network, no model calls. Filesystem reads are bounded to accepted roots.
// Secret findings are span offsets + span hashes; plaintext is never stored.
// -----------------------------------------------------------------------------

#include "cyber_llama/workspace_distill.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace distill {

namespace {

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Small deterministic helpers
// -----------------------------------------------------------------------------

std::string lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

bool contains_string(const std::vector<std::string> & values, const std::string & needle) {
    return std::find(values.begin(), values.end(), needle) != values.end();
}

std::string join_sorted(std::vector<std::string> values, char sep) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(sep);
        out += values[i];
    }
    return out;
}

void sort_unique(std::vector<std::string> & values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

std::string member_key(const std::string & source_id, const std::string & rel_path) {
    return source_id + "/" + rel_path;
}

std::pair<std::string, std::string> split_member_key(const std::string & member) {
    const std::size_t slash = member.find('/');
    if (slash == std::string::npos) return {member, std::string()};
    return {member.substr(0, slash), member.substr(slash + 1)};
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained and deterministic
// -----------------------------------------------------------------------------

struct Sha256 {
    std::uint32_t state[8];
    std::uint64_t bitlen = 0;
    unsigned char buffer[64];
    std::size_t buffer_len = 0;

    static std::uint32_t rotr(std::uint32_t x, unsigned n) {
        return (x >> n) | (x << (32u - n));
    }

    void init() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        buffer_len = 0;
    }

    void transform(const unsigned char * block) {
        static const std::uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ (~e & g);
            const std::uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const unsigned char * data, std::size_t len) {
        bitlen += static_cast<std::uint64_t>(len) * 8u;
        while (len > 0) {
            const std::size_t take = std::min<std::size_t>(64 - buffer_len, len);
            std::memcpy(buffer + buffer_len, data, take);
            buffer_len += take;
            data += take;
            len -= take;
            if (buffer_len == 64) {
                transform(buffer);
                buffer_len = 0;
            }
        }
    }

    std::string final_hex() {
        const std::uint64_t bits = bitlen;
        const unsigned char pad = 0x80;
        update(&pad, 1);
        const unsigned char zero = 0x00;
        while (buffer_len != 56) update(&zero, 1);
        unsigned char length_bytes[8];
        for (int i = 0; i < 8; ++i) {
            length_bytes[i] = static_cast<unsigned char>((bits >> (56 - i * 8)) & 0xffu);
        }
        update(length_bytes, 8);
        static const char hex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (std::uint32_t word : state) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(hex[(word >> shift) & 0xfu]);
            }
        }
        return out;
    }
};

std::string sha256_impl(std::string_view data) {
    Sha256 h;
    h.init();
    h.update(reinterpret_cast<const unsigned char *>(data.data()), data.size());
    return h.final_hex();
}

// -----------------------------------------------------------------------------
// Canonical JSON helpers
// -----------------------------------------------------------------------------

void json_string(std::string & out, std::string_view value) {
    out.push_back('"');
    for (unsigned char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void json_string_array(std::string & out, const std::vector<std::string> & values) {
    out.push_back('[');
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(',');
        json_string(out, values[i]);
    }
    out.push_back(']');
}

void json_uint(std::string & out, std::uint64_t value) {
    out += std::to_string(value);
}

// -----------------------------------------------------------------------------
// Rights helpers
// -----------------------------------------------------------------------------

bool is_proprietary_license(const std::string & license_id) {
    const std::string l = lower_ascii(license_id);
    return l.find("proprietary") != std::string::npos ||
           l.find("all rights reserved") != std::string::npos ||
           l.find("eula") != std::string::npos ||
           l.find("commercial") != std::string::npos;
}

bool is_missing_license(const std::string & license_id) {
    const std::string l = lower_ascii(license_id);
    return l.empty() || l == "unknown" || l == "none" || l == "no-license" ||
           l == "unlicensed" || l == "n/a";
}

bool metadata_has_secret(const SourceRootSpec & spec, const SecretScanner * scanner) {
    if (scanner == nullptr) return false;
    const std::string metadata =
        spec.id + "\n" + spec.root + "\n" + spec.license_id + "\n" + spec.quarantine_reason;
    return !scanner->scan(metadata).clean;
}

// -----------------------------------------------------------------------------
// Walker helpers
// -----------------------------------------------------------------------------

bool excluded_dir(const std::string & name, const WalkConfig & config) {
    return contains_string(config.excluded_dir_names, name);
}

bool hidden_name(const std::string & name) {
    return !name.empty() && name[0] == '.';
}

} // namespace

std::string sha256_hex(std::string_view data) {
    return sha256_impl(data);
}

// =============================================================================
// 1. Source registry
// =============================================================================

const char * rights_basis_name(RightsBasis basis) noexcept {
    switch (basis) {
        case RightsBasis::Unknown:         return "unknown";
        case RightsBasis::OwnerAuthorized: return "owner_authorized";
        case RightsBasis::Permissive:      return "permissive";
        case RightsBasis::Proprietary:     return "proprietary";
        case RightsBasis::NoLicense:       return "no_license";
        case RightsBasis::PublicDomain:    return "public_domain";
        case RightsBasis::OperatorOwned:   return "operator_owned";
    }
    return "unknown";
}

const char * source_disposition_name(SourceDisposition disposition) noexcept {
    switch (disposition) {
        case SourceDisposition::Accepted:    return "accepted";
        case SourceDisposition::Denied:      return "denied";
        case SourceDisposition::Quarantined: return "quarantined";
        case SourceDisposition::NoLicense:   return "no_license";
        case SourceDisposition::Unknown:     return "unknown";
        case SourceDisposition::Duplicate:   return "duplicate";
    }
    return "denied";
}

void SourceRegistry::add(SourceRootSpec spec) {
    roots_.push_back(std::move(spec));
}

const SourceRootSpec * SourceRegistry::find(std::string_view id) const {
    for (const SourceRootSpec & spec : roots_) {
        if (spec.id == id) return &spec;
    }
    return nullptr;
}

std::size_t SourceRegistry::size() const noexcept {
    return roots_.size();
}

SourceClassification SourceRegistry::classify_one(const SourceRootSpec & spec,
                                                  const SecretScanner * scanner) const {
    SourceClassification out;
    out.id = spec.id;
    out.license_id = spec.license_id;
    out.basis = spec.basis;

    const auto deny = [&](SourceDisposition disposition, const char * reason) {
        out.disposition = disposition;
        out.exportable = false;
        out.reason = reason;
        return out;
    };

    if (spec.id.empty() || spec.root.empty()) {
        return deny(SourceDisposition::Denied, "NODATA:invalid-source");
    }
    if (metadata_has_secret(spec, scanner)) {
        return deny(SourceDisposition::Denied, "NODATA:secret-in-source-metadata");
    }
    if (spec.quarantined) {
        return deny(SourceDisposition::Quarantined, "NODATA:source-quarantined");
    }
    if (spec.proprietary || spec.basis == RightsBasis::Proprietary ||
        is_proprietary_license(spec.license_id)) {
        return deny(SourceDisposition::Denied, "NODATA:proprietary-excluded");
    }
    if (is_missing_license(spec.license_id) || spec.basis == RightsBasis::NoLicense) {
        return deny(SourceDisposition::NoLicense, "NODATA:no-license");
    }
    if (spec.basis == RightsBasis::Unknown) {
        return deny(SourceDisposition::Unknown, "NODATA:rights-unknown");
    }
    if (spec.basis == RightsBasis::OwnerAuthorized || spec.basis == RightsBasis::OperatorOwned) {
        if (!spec.owner_authorized) {
            return deny(SourceDisposition::Denied, "NODATA:owner-authorization-required");
        }
        out.disposition = SourceDisposition::Accepted;
        out.exportable = true;
        out.reason = spec.basis == RightsBasis::OperatorOwned
            ? "OK:operator-owned"
            : "OK:owner-authorized";
        return out;
    }
    if (spec.basis == RightsBasis::Permissive || spec.basis == RightsBasis::PublicDomain) {
        out.disposition = SourceDisposition::Accepted;
        out.exportable = true;
        out.reason = spec.basis == RightsBasis::Permissive ? "OK:permissive" : "OK:public-domain";
        return out;
    }
    return deny(SourceDisposition::Denied, "NODATA:rights-unclassified");
}

std::vector<SourceClassification> SourceRegistry::classify(const SecretScanner * scanner) const {
    std::vector<SourceRootSpec> roots = roots_;
    std::sort(roots.begin(), roots.end(), [](const SourceRootSpec & a, const SourceRootSpec & b) {
        if (a.id != b.id) return a.id < b.id;
        return a.root < b.root;
    });

    std::vector<SourceClassification> out;
    out.reserve(roots.size());
    std::set<std::string> seen;
    for (const SourceRootSpec & spec : roots) {
        if (!seen.insert(spec.id).second) {
            SourceClassification dup;
            dup.id = spec.id;
            dup.license_id = spec.license_id;
            dup.disposition = SourceDisposition::Duplicate;
            dup.exportable = false;
            dup.reason = "NODATA:duplicate-source-id";
            out.push_back(std::move(dup));
            continue;
        }
        out.push_back(classify_one(spec, scanner));
    }
    return out;
}

// =============================================================================
// 2. Deterministic walker
// =============================================================================

const char * walk_status_name(WalkStatus status) noexcept {
    switch (status) {
        case WalkStatus::Ok:      return "ok";
        case WalkStatus::Skipped: return "skipped";
        case WalkStatus::Empty:   return "empty";
        case WalkStatus::Error:   return "error";
    }
    return "error";
}

WalkResult walk_source_root(const SourceRootSpec & root, const WalkConfig & config) {
    WalkResult result;
    std::error_code ec;

    if (root.root.empty() || !fs::is_directory(root.root, ec)) {
        result.nodata.push_back("NODATA:source-missing:" +
                                (root.id.empty() ? std::string("<unnamed>") : root.id));
        return result;
    }

    const fs::path base(root.root);
    std::vector<fs::path> paths;

    fs::recursive_directory_iterator it(
        base, fs::directory_options::skip_permission_denied, ec);
    const fs::recursive_directory_iterator end;
    if (ec) {
        result.nodata.push_back("NODATA:walk-error:" + root.id);
        return result;
    }

    while (it != end) {
        std::error_code entry_ec;
        const fs::directory_entry entry = *it;
        const fs::path path = entry.path();
        const std::string name = path.filename().string();

        if (entry.is_symlink(entry_ec)) {
            // Never follow symlinks (file or directory).
            if (entry.is_directory(entry_ec)) it.disable_recursion_pending();
        } else if (entry.is_directory(entry_ec)) {
            if (excluded_dir(name, config) || (!config.include_hidden && hidden_name(name))) {
                it.disable_recursion_pending();
            }
        } else if (entry.is_regular_file(entry_ec)) {
            paths.push_back(path);
        }

        it.increment(ec);
        if (ec) {
            result.nodata.push_back("NODATA:walk-error:" + root.id);
            break;
        }
    }

    std::sort(paths.begin(), paths.end(), [](const fs::path & a, const fs::path & b) {
        return a.generic_string() < b.generic_string();
    });

    for (const fs::path & path : paths) {
        WalkEntry entry;
        entry.source_id = root.id;
        entry.rel_path = fs::relative(path, base, ec).generic_string();
        if (ec) {
            entry.status = WalkStatus::Error;
            entry.reason = "NODATA:relative-path-error";
            result.entries.push_back(std::move(entry));
            ec.clear();
            continue;
        }
        entry.extension = lower_ascii(path.extension().string());

        const std::string name = path.filename().string();
        const std::uint64_t size = static_cast<std::uint64_t>(fs::file_size(path, ec));
        if (ec) {
            entry.status = WalkStatus::Error;
            entry.reason = "NODATA:stat-error";
            result.entries.push_back(std::move(entry));
            ec.clear();
            continue;
        }
        entry.size = size;

        if (!config.include_hidden && hidden_name(name)) {
            entry.status = WalkStatus::Skipped;
            entry.reason = "SKIP:hidden";
            result.entries.push_back(std::move(entry));
            continue;
        }
        if (!config.extension_allowlist.empty() &&
            !contains_string(config.extension_allowlist, entry.extension)) {
            entry.status = WalkStatus::Skipped;
            entry.reason = "SKIP:extension";
            result.entries.push_back(std::move(entry));
            continue;
        }
        if (size > config.max_file_bytes) {
            entry.status = WalkStatus::Skipped;
            entry.reason = "SKIP:too-large";
            result.entries.push_back(std::move(entry));
            continue;
        }
        if (size == 0) {
            entry.status = WalkStatus::Empty;
            entry.reason = "NODATA:empty-file";
            result.entries.push_back(std::move(entry));
            continue;
        }

        std::ifstream in(path, std::ios::binary);
        if (!in) {
            entry.status = WalkStatus::Error;
            entry.reason = "NODATA:read-error";
            result.entries.push_back(std::move(entry));
            continue;
        }
        entry.content.assign(std::istreambuf_iterator<char>(in),
                             std::istreambuf_iterator<char>());
        if (entry.content.empty()) {
            entry.status = WalkStatus::Empty;
            entry.reason = "NODATA:empty-file";
            result.entries.push_back(std::move(entry));
            continue;
        }
        entry.content_sha256 = sha256_hex(entry.content);
        result.entries.push_back(std::move(entry));
    }

    return result;
}

// =============================================================================
// 3. Secret scanner
// =============================================================================

namespace {

struct RawSpan {
    std::size_t begin = 0;
    std::size_t end = 0;
    const char * rule = "";
    int priority = 99;
};

bool token_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           c == '_' || c == '-' || c == '.' || c == '/' || c == '+' || c == '=';
}

bool upper_or_digit(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= '0' && u <= '9') || (u >= 'A' && u <= 'Z');
}

void scan_pem_headers(std::string_view content, std::vector<RawSpan> & raw) {
    const std::string marker = "-----BEGIN ";
    std::size_t pos = 0;
    while ((pos = content.find(marker, pos)) != std::string_view::npos) {
        std::size_t line_end = content.find('\n', pos);
        if (line_end == std::string_view::npos) line_end = content.size();
        const std::string_view line = content.substr(pos, line_end - pos);
        if (line.find("PRIVATE KEY-----") != std::string_view::npos) {
            raw.push_back({pos, line_end, "private-key-header", 0});
        }
        pos = line_end;
    }
}

void scan_prefixed_tokens(std::string_view content, std::vector<RawSpan> & raw) {
    for (std::size_t i = 0; i < content.size(); ++i) {
        // AWS access key id: AKIA + 16 upper/digit.
        if (i + 20 <= content.size() && content.compare(i, 4, "AKIA") == 0) {
            bool ok = true;
            for (std::size_t j = i + 4; j < i + 20; ++j) {
                if (!upper_or_digit(content[j])) { ok = false; break; }
            }
            if (ok && (i + 20 == content.size() || !token_char(content[i + 20]))) {
                raw.push_back({i, i + 20, "aws-access-key-id", 1});
                i += 19;
                continue;
            }
        }
        // GitHub tokens.
        if (content.compare(i, 4, "ghp_") == 0) {
            std::size_t j = i + 4;
            while (j < content.size() && token_char(content[j])) ++j;
            if (j - (i + 4) >= 20) { raw.push_back({i, j, "github-token", 2}); i = j - 1; continue; }
        }
        if (content.compare(i, 11, "github_pat_") == 0) {
            std::size_t j = i + 11;
            while (j < content.size() && token_char(content[j])) ++j;
            if (j - (i + 11) >= 20) { raw.push_back({i, j, "github-token", 2}); i = j - 1; continue; }
        }
        // OpenAI-style key.
        if (content.compare(i, 3, "sk-") == 0) {
            std::size_t j = i + 3;
            while (j < content.size() && token_char(content[j])) ++j;
            if (j - (i + 3) >= 20) { raw.push_back({i, j, "openai-key", 3}); i = j - 1; continue; }
        }
        // Slack token.
        if (content.compare(i, 3, "xox") == 0 && i + 5 <= content.size()) {
            const char kind = content[i + 3];
            if ((kind == 'b' || kind == 'a' || kind == 'p' || kind == 'r' || kind == 's') &&
                content[i + 4] == '-') {
                std::size_t j = i + 5;
                while (j < content.size() && token_char(content[j])) ++j;
                if (j - (i + 5) >= 10) { raw.push_back({i, j, "slack-token", 4}); i = j - 1; continue; }
            }
        }
        // Bearer token.
        if ((content.compare(i, 7, "Bearer ") == 0 || content.compare(i, 7, "bearer ") == 0)) {
            std::size_t j = i + 7;
            while (j < content.size() && token_char(content[j])) ++j;
            if (j - (i + 7) >= 20) { raw.push_back({i + 7, j, "bearer-token", 5}); i = j - 1; continue; }
        }
    }
}

bool placeholder_value(const std::string & lowered) {
    static const char * const kPlaceholders[] = {
        "example", "changeme", "placeholder", "your_", "redacted", "dummy",
        "xxxx", "todo", "none", "null", "<", "${",
    };
    for (const char * p : kPlaceholders) {
        if (lowered.find(p) != std::string::npos) return true;
    }
    bool all_same = !lowered.empty();
    for (std::size_t i = 1; i < lowered.size(); ++i) {
        if (lowered[i] != lowered[0]) { all_same = false; break; }
    }
    return all_same;
}

void scan_assignments(std::string_view content, std::vector<RawSpan> & raw) {
    static const char * const keys[] = {
        "api_key", "apikey", "api-key", "secret", "secret_key", "token",
        "access_token", "password", "passwd", "private_key", "client_secret",
    };
    for (std::size_t i = 0; i < content.size(); ++i) {
        if (i > 0) {
            const char prev = content[i - 1];
            if (token_char(prev)) continue;
        }
        for (const char * key : keys) {
            const std::size_t key_len = std::strlen(key);
            if (i + key_len > content.size()) continue;
            if (lower_ascii(content.substr(i, key_len)) != key) continue;
            std::size_t j = i + key_len;
            if (j < content.size() && token_char(content[j])) continue;
            while (j < content.size() && (content[j] == ' ' || content[j] == '\t')) ++j;
            if (j >= content.size() || (content[j] != '=' && content[j] != ':')) continue;
            ++j;
            while (j < content.size() &&
                   (content[j] == ' ' || content[j] == '\t' ||
                    content[j] == '"' || content[j] == '\'')) {
                ++j;
            }
            const std::size_t value_begin = j;
            while (j < content.size() && token_char(content[j])) ++j;
            if (j - value_begin < 8) continue;
            if (placeholder_value(lower_ascii(content.substr(value_begin, j - value_begin)))) continue;
            raw.push_back({value_begin, j, "credential-assignment", 6});
            break;
        }
    }
}

} // namespace

SecretScanResult RuleSecretScanner::scan(std::string_view content) const {
    SecretScanResult result;
    std::vector<RawSpan> raw;
    scan_pem_headers(content, raw);
    scan_prefixed_tokens(content, raw);
    scan_assignments(content, raw);

    std::sort(raw.begin(), raw.end(), [](const RawSpan & a, const RawSpan & b) {
        if (a.begin != b.begin) return a.begin < b.begin;
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.end > b.end;
    });

    std::vector<RawSpan> kept;
    std::size_t last_end = 0;
    for (const RawSpan & span : raw) {
        if (span.begin < last_end) continue;
        kept.push_back(span);
        last_end = span.end;
    }

    std::string redacted;
    std::size_t cursor = 0;
    for (const RawSpan & span : kept) {
        redacted.append(content.substr(cursor, span.begin - cursor));
        SecretSpan finding;
        finding.rule = span.rule;
        finding.begin = span.begin;
        finding.end = span.end;
        const std::ptrdiff_t prefix = static_cast<std::ptrdiff_t>(span.begin);
        finding.line = static_cast<std::uint32_t>(
            1 + std::count(content.begin(), content.begin() + prefix, '\n'));
        finding.span_sha256 = sha256_hex(content.substr(span.begin, span.end - span.begin));
        redacted += "[REDACTED:";
        redacted += span.rule;
        redacted += ":";
        redacted += finding.span_sha256.substr(0, 8);
        redacted += "]";
        result.spans.push_back(std::move(finding));
        cursor = span.end;
    }
    redacted.append(content.substr(cursor));

    result.clean = result.spans.empty();
    result.redacted = std::move(redacted);
    result.reason = result.clean
        ? std::string("OK:clean")
        : std::string("REDACTED:") + std::to_string(result.spans.size());
    return result;
}

const char * secret_policy_name(SecretPolicy policy) noexcept {
    switch (policy) {
        case SecretPolicy::Redact:   return "redact";
        case SecretPolicy::SkipFile: return "skip_file";
    }
    return "redact";
}

// =============================================================================
// 4. Dedup
// =============================================================================

DedupResult deduplicate(std::vector<PreparedFile> files) {
    std::sort(files.begin(), files.end(), [](const PreparedFile & a, const PreparedFile & b) {
        if (a.source_id != b.source_id) return a.source_id < b.source_id;
        return a.rel_path < b.rel_path;
    });

    DedupResult result;
    std::map<std::string, DedupGroup> groups;
    for (PreparedFile & file : files) {
        const std::string key = member_key(file.source_id, file.rel_path);
        DedupGroup & group = groups[file.content_sha256];
        if (group.kept.empty()) {
            group.content_sha256 = file.content_sha256;
            group.kept = key;
            result.kept.push_back(std::move(file));
        } else {
            group.dropped.push_back(key);
            ++result.dropped;
        }
    }
    for (auto & kv : groups) {
        if (!kv.second.dropped.empty()) {
            std::sort(kv.second.dropped.begin(), kv.second.dropped.end());
            result.groups.push_back(std::move(kv.second));
        }
    }
    return result;
}

// =============================================================================
// 5. Split grouping
// =============================================================================

const char * group_mode_name(GroupMode mode) noexcept {
    switch (mode) {
        case GroupMode::Repository:   return "repository";
        case GroupMode::TopDirectory: return "top_directory";
        case GroupMode::File:         return "file";
    }
    return "repository";
}

const char * split_kind_name(SplitKind split) noexcept {
    return split == SplitKind::Train ? "train" : "eval";
}

namespace {

std::string group_key_for(const PreparedFile & file, GroupMode mode) {
    switch (mode) {
        case GroupMode::Repository:
            return file.source_id;
        case GroupMode::TopDirectory: {
            const std::size_t slash = file.rel_path.find('/');
            const std::string top = slash == std::string::npos
                ? std::string(".")
                : file.rel_path.substr(0, slash);
            return file.source_id + "/" + top;
        }
        case GroupMode::File:
            return member_key(file.source_id, file.rel_path);
    }
    return file.source_id;
}

} // namespace

std::vector<SplitAssignment> assign_splits(const std::vector<PreparedFile> & files,
                                           const SplitConfig & config) {
    std::vector<PreparedFile> ordered = files;
    std::sort(ordered.begin(), ordered.end(), [](const PreparedFile & a, const PreparedFile & b) {
        if (a.source_id != b.source_id) return a.source_id < b.source_id;
        return a.rel_path < b.rel_path;
    });

    std::map<std::string, std::vector<std::string>> groups;
    for (const PreparedFile & file : ordered) {
        groups[group_key_for(file, config.group_mode)].push_back(
            member_key(file.source_id, file.rel_path));
    }

    const std::uint32_t eval_percent = std::min<std::uint32_t>(100, config.eval_percent);
    std::vector<SplitAssignment> out;
    out.reserve(groups.size());
    for (auto & kv : groups) {
        const std::string digest = sha256_hex(config.salt + "\n" + kv.first);
        const std::uint32_t bucket =
            ((static_cast<std::uint32_t>(static_cast<unsigned char>(digest[0])) << 8) |
             static_cast<std::uint32_t>(static_cast<unsigned char>(digest[1]))) % 100u;
        SplitAssignment assignment;
        assignment.group_key = kv.first;
        assignment.bucket = bucket;
        assignment.split = (eval_percent > 0 && bucket < eval_percent)
            ? SplitKind::Eval
            : SplitKind::Train;
        assignment.members = std::move(kv.second);
        out.push_back(std::move(assignment));
    }
    return out;
}

// =============================================================================
// 6. Task records
// =============================================================================

const char * grader_kind_name(GraderKind grader) noexcept {
    switch (grader) {
        case GraderKind::SchemaValid: return "schema_valid";
        case GraderKind::ExactMatch:  return "exact_match";
        case GraderKind::Rubric:      return "rubric";
        case GraderKind::UnitTest:    return "unit_test";
        case GraderKind::HumanReview: return "human_review";
        case GraderKind::NoData:      return "no_data";
    }
    return "no_data";
}

namespace {

GraderKind grader_for_extension(const std::string & extension, const TaskConfig & config) {
    if (!config.grader_by_extension) return config.default_grader;
    if (extension == ".cpp" || extension == ".c" || extension == ".h" ||
        extension == ".hpp" || extension == ".py") {
        return GraderKind::UnitTest;
    }
    if (extension == ".md" || extension == ".txt") return GraderKind::Rubric;
    if (extension == ".json" || extension == ".jsonl" || extension == ".tsv" ||
        extension == ".yaml" || extension == ".yml" || extension == ".toml") {
        return GraderKind::SchemaValid;
    }
    return config.default_grader;
}

std::string provenance_input(const TaskRecord & record) {
    return "workspace-distill-record-v1\n" + record.source_id + "\n" + record.rel_path +
           "\n" + record.content_sha256 + "\n" + record.license_id + "\n" +
           record.rights_basis + "\n" + split_kind_name(record.split) + "\n" + record.group;
}

std::string provenance_hex(const TaskRecord & record) {
    return sha256_hex(provenance_input(record));
}

} // namespace

std::vector<TaskRecord> build_task_records(const std::vector<PreparedFile> & files,
                                           const std::vector<SplitAssignment> & assignments,
                                           const SourceRegistry & registry,
                                           const TaskConfig & config) {
    std::map<std::string, SplitKind> member_split;
    std::map<std::string, std::string> member_group;
    for (const SplitAssignment & assignment : assignments) {
        for (const std::string & member : assignment.members) {
            member_split[member] = assignment.split;
            member_group[member] = assignment.group_key;
        }
    }

    std::vector<PreparedFile> ordered = files;
    std::sort(ordered.begin(), ordered.end(), [](const PreparedFile & a, const PreparedFile & b) {
        if (a.source_id != b.source_id) return a.source_id < b.source_id;
        return a.rel_path < b.rel_path;
    });

    std::vector<TaskRecord> records;
    for (const PreparedFile & file : ordered) {
        const std::string key = member_key(file.source_id, file.rel_path);
        const auto split_it = member_split.find(key);
        if (split_it == member_split.end()) continue;

        const SourceRootSpec * spec = registry.find(file.source_id);
        if (spec == nullptr) continue; // no rights basis -> no record

        TaskRecord record;
        record.source_id = file.source_id;
        record.rel_path = file.rel_path;
        record.split = split_it->second;
        record.group = member_group[key];
        record.content_sha256 = file.content_sha256;
        record.license_id = spec->license_id;
        record.rights_basis = rights_basis_name(spec->basis);
        record.redactions = file.redactions;
        record.grader = grader_for_extension(file.extension, config);

        const std::uint32_t span_end = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(file.size, std::numeric_limits<std::uint32_t>::max()));
        record.evidence.push_back(EvidenceRef{
            file.source_id, file.rel_path, file.content_sha256, 0, span_end});

        record.prompt = "Distill `" + file.rel_path + "` from source `" + file.source_id +
            "`: describe only behavior supported by the cited evidence; mark unsupported "
            "claims NODATA:insufficient-evidence.";
        record.expected_behavior = "A structured summary whose claims cite evidence spans in `" +
            file.rel_path + "`; no invented behavior; grader=" +
            grader_kind_name(record.grader) + ".";

        record.provenance_sha256 = provenance_hex(record);
        record.record_id = "task-" + record.provenance_sha256.substr(0, 16);
        records.push_back(std::move(record));
    }

    std::stable_sort(records.begin(), records.end(),
                     [](const TaskRecord & a, const TaskRecord & b) {
        const int a_split = a.split == SplitKind::Train ? 0 : 1;
        const int b_split = b.split == SplitKind::Train ? 0 : 1;
        if (a_split != b_split) return a_split < b_split;
        if (a.group != b.group) return a.group < b.group;
        if (a.rel_path != b.rel_path) return a.rel_path < b.rel_path;
        return a.record_id < b.record_id;
    });
    return records;
}

std::string record_to_json(const TaskRecord & record) {
    std::string out;
    out.reserve(512);
    out.push_back('{');
    out += "\"record_id\":";
    json_string(out, record.record_id);
    out += ",\"source_id\":";
    json_string(out, record.source_id);
    out += ",\"rel_path\":";
    json_string(out, record.rel_path);
    out += ",\"split\":";
    json_string(out, split_kind_name(record.split));
    out += ",\"group\":";
    json_string(out, record.group);
    out += ",\"prompt\":";
    json_string(out, record.prompt);
    out += ",\"evidence\":[";
    for (std::size_t i = 0; i < record.evidence.size(); ++i) {
        if (i != 0) out.push_back(',');
        const EvidenceRef & evidence = record.evidence[i];
        out.push_back('{');
        out += "\"source_id\":";
        json_string(out, evidence.source_id);
        out += ",\"rel_path\":";
        json_string(out, evidence.rel_path);
        out += ",\"sha256\":";
        json_string(out, evidence.sha256);
        out += ",\"span_begin\":";
        json_uint(out, evidence.span_begin);
        out += ",\"span_end\":";
        json_uint(out, evidence.span_end);
        out.push_back('}');
    }
    out += "],\"grader\":";
    json_string(out, grader_kind_name(record.grader));
    out += ",\"expected_behavior\":";
    json_string(out, record.expected_behavior);
    out += ",\"provenance_sha256\":";
    json_string(out, record.provenance_sha256);
    out += ",\"content_sha256\":";
    json_string(out, record.content_sha256);
    out += ",\"license_id\":";
    json_string(out, record.license_id);
    out += ",\"rights_basis\":";
    json_string(out, record.rights_basis);
    out += ",\"redactions\":";
    json_string_array(out, record.redactions);
    out += ",\"nodata\":";
    json_string(out, record.nodata);
    out.push_back('}');
    return out;
}

std::string canonical_jsonl(const std::vector<TaskRecord> & records) {
    std::string out;
    for (const TaskRecord & record : records) {
        out += record_to_json(record);
        out.push_back('\n');
    }
    return out;
}

// =============================================================================
// 7. Manifest, receipt, verification
// =============================================================================

std::string manifest_body_json(const DatasetManifest & manifest) {
    std::string out;
    out.reserve(1024);
    out.push_back('{');
    out += "\"schema\":";
    json_string(out, manifest.schema);
    out += ",\"dataset_id\":";
    json_string(out, manifest.dataset_id);
    out += ",\"record_count\":";
    json_uint(out, manifest.record_count);
    out += ",\"train_count\":";
    json_uint(out, manifest.train_count);
    out += ",\"eval_count\":";
    json_uint(out, manifest.eval_count);
    out += ",\"duplicate_count\":";
    json_uint(out, manifest.duplicate_count);
    out += ",\"source_count\":";
    json_uint(out, manifest.source_count);
    out += ",\"accepted_sources\":";
    json_uint(out, manifest.accepted_sources);

    out += ",\"rights_ledger\":[";
    for (std::size_t i = 0; i < manifest.rights_ledger.size(); ++i) {
        if (i != 0) out.push_back(',');
        const RightsLedgerEntry & entry = manifest.rights_ledger[i];
        out.push_back('{');
        out += "\"source_id\":";
        json_string(out, entry.source_id);
        out += ",\"license_id\":";
        json_string(out, entry.license_id);
        out += ",\"rights_basis\":";
        json_string(out, entry.rights_basis);
        out += ",\"disposition\":";
        json_string(out, entry.disposition);
        out += ",\"reason\":";
        json_string(out, entry.reason);
        out.push_back('}');
    }
    out += "],\"splits\":[";
    for (std::size_t i = 0; i < manifest.splits.size(); ++i) {
        if (i != 0) out.push_back(',');
        const SplitManifest & split = manifest.splits[i];
        out.push_back('{');
        out += "\"split\":";
        json_string(out, split.split);
        out += ",\"record_count\":";
        json_uint(out, split.record_count);
        out += ",\"record_ids\":";
        json_string_array(out, split.record_ids);
        out += ",\"records_sha256\":";
        json_string(out, split.records_sha256);
        out.push_back('}');
    }
    out += "],\"nodata\":";
    json_string_array(out, manifest.nodata);
    out += ",\"dataset_sha256\":";
    json_string(out, manifest.dataset_sha256);
    out.push_back('}');
    return out;
}

std::string manifest_to_json(const DatasetManifest & manifest) {
    std::string out = manifest_body_json(manifest);
    out.pop_back(); // drop the closing brace
    out += ",\"manifest_sha256\":";
    json_string(out, manifest.manifest_sha256);
    out.push_back('}');
    return out;
}

void seal_manifest(DatasetManifest & manifest, const std::string & jsonl) {
    manifest.dataset_sha256 = sha256_hex(jsonl);
    manifest.manifest_sha256 = sha256_hex(manifest_body_json(manifest));
}

DistillReceipt make_receipt(const DatasetManifest & manifest) {
    DistillReceipt receipt;
    receipt.dataset_id = manifest.dataset_id;
    receipt.manifest_sha256 = manifest.manifest_sha256;
    receipt.dataset_sha256 = manifest.dataset_sha256;
    receipt.record_count = manifest.record_count;
    receipt.train_count = manifest.train_count;
    receipt.eval_count = manifest.eval_count;
    receipt.duplicate_count = manifest.duplicate_count;
    receipt.nodata = manifest.nodata;
    return receipt;
}

std::string receipt_to_json(const DistillReceipt & receipt) {
    std::string out;
    out.reserve(512);
    out.push_back('{');
    out += "\"schema\":";
    json_string(out, receipt.schema);
    out += ",\"dataset_id\":";
    json_string(out, receipt.dataset_id);
    out += ",\"manifest_sha256\":";
    json_string(out, receipt.manifest_sha256);
    out += ",\"dataset_sha256\":";
    json_string(out, receipt.dataset_sha256);
    out += ",\"record_count\":";
    json_uint(out, receipt.record_count);
    out += ",\"train_count\":";
    json_uint(out, receipt.train_count);
    out += ",\"eval_count\":";
    json_uint(out, receipt.eval_count);
    out += ",\"duplicate_count\":";
    json_uint(out, receipt.duplicate_count);
    out += ",\"nodata\":";
    json_string_array(out, receipt.nodata);
    out.push_back('}');
    return out;
}

LeakCheck check_split_isolation(const std::vector<TaskRecord> & records) {
    LeakCheck result;
    std::map<std::string, std::pair<bool, bool>> content_splits;
    std::map<std::string, std::pair<bool, bool>> group_splits;
    std::set<std::string> record_ids;

    for (const TaskRecord & record : records) {
        if (!record_ids.insert(record.record_id).second) {
            result.leaks.push_back("LEAK:duplicate-record-id:" + record.record_id);
        }
        const bool eval = record.split == SplitKind::Eval;
        auto & content = content_splits[record.content_sha256];
        (eval ? content.second : content.first) = true;
        auto & group = group_splits[record.group];
        (eval ? group.second : group.first) = true;
    }

    for (const auto & kv : content_splits) {
        if (kv.second.first && kv.second.second) {
            result.leaks.push_back("LEAK:content:" + kv.first.substr(0, 12));
        }
    }
    for (const auto & kv : group_splits) {
        if (kv.second.first && kv.second.second) {
            result.leaks.push_back("LEAK:group:" + kv.first);
        }
    }
    std::sort(result.leaks.begin(), result.leaks.end());
    result.clean = result.leaks.empty();
    return result;
}

VerifyResult verify_dataset(const DatasetManifest & manifest,
                            const std::vector<TaskRecord> & records,
                            const std::string & jsonl) {
    VerifyResult result;
    const auto pass = [&result](const std::string & check) {
        result.checks.push_back("PASS:" + check);
    };
    const auto fail = [&result](const std::string & check) {
        result.failures.push_back("FAIL:" + check);
    };

    if (manifest.manifest_sha256 == sha256_hex(manifest_body_json(manifest))) {
        pass("manifest-sha256");
    } else {
        fail("manifest-sha256");
    }
    if (manifest.dataset_sha256 == sha256_hex(jsonl)) {
        pass("dataset-sha256");
    } else {
        fail("dataset-sha256");
    }
    if (jsonl == canonical_jsonl(records)) {
        pass("canonical-jsonl");
    } else {
        fail("canonical-jsonl");
    }

    std::uint32_t train = 0;
    std::uint32_t eval = 0;
    for (const TaskRecord & record : records) {
        if (record.split == SplitKind::Train) ++train; else ++eval;
    }
    if (manifest.record_count == static_cast<std::uint32_t>(records.size())) {
        pass("record-count");
    } else {
        fail("record-count");
    }
    if (manifest.train_count == train) pass("train-count"); else fail("train-count");
    if (manifest.eval_count == eval) pass("eval-count"); else fail("eval-count");

    for (const SplitManifest & split : manifest.splits) {
        if (split.split != "train" && split.split != "eval") {
            fail("split-name");
            continue;
        }
        const SplitKind kind = split.split == "train" ? SplitKind::Train : SplitKind::Eval;
        std::vector<std::string> ids;
        std::string lines;
        for (const TaskRecord & record : records) {
            if (record.split != kind) continue;
            ids.push_back(record.record_id);
            lines += record_to_json(record);
            lines.push_back('\n');
        }
        if (ids == split.record_ids) pass("split-record-ids:" + split.split);
        else fail("split-record-ids:" + split.split);
        if (split.record_count == static_cast<std::uint32_t>(ids.size())) {
            pass("split-count:" + split.split);
        } else {
            fail("split-count:" + split.split);
        }
        if (split.records_sha256 == sha256_hex(lines)) {
            pass("split-records-sha256:" + split.split);
        } else {
            fail("split-records-sha256:" + split.split);
        }
    }

    std::set<std::string> record_ids;
    for (const TaskRecord & record : records) {
        if (!record_ids.insert(record.record_id).second) fail("duplicate-record-id");
        const std::string expected_provenance = provenance_hex(record);
        if (record.provenance_sha256 != expected_provenance) fail("record-provenance");
        else pass("record-provenance");
        if (record.record_id != "task-" + expected_provenance.substr(0, 16)) {
            fail("record-id");
        } else {
            pass("record-id");
        }
        if (!record.nodata.empty()) fail("record-has-nodata");
        if (record.grader == GraderKind::NoData) fail("record-has-no-grader");
        if (record.evidence.empty()) fail("record-has-no-evidence");
        for (const EvidenceRef & evidence : record.evidence) {
            if (evidence.source_id != record.source_id ||
                evidence.rel_path != record.rel_path ||
                evidence.sha256 != record.content_sha256 ||
                evidence.span_end < evidence.span_begin) {
                fail("evidence-ref");
            }
        }
    }

    const LeakCheck leak = check_split_isolation(records);
    if (leak.clean) {
        pass("split-isolation");
    } else {
        for (const std::string & item : leak.leaks) {
            result.failures.push_back("FAIL:split-isolation:" + item);
        }
    }

    std::vector<std::string> canonical_nodata = manifest.nodata;
    sort_unique(canonical_nodata);
    if (canonical_nodata == manifest.nodata) pass("manifest-nodata-canonical");
    else fail("manifest-nodata-canonical");

    result.ok = result.failures.empty();
    return result;
}

// =============================================================================
// 8. End-to-end prototype pipeline
// =============================================================================

DistillResult distill_workspace(const std::vector<SourceRootSpec> & roots,
                                const DistillConfig & config,
                                const SecretScanner * scanner) {
    const RuleSecretScanner fallback_scanner;
    const SecretScanner & active_scanner = scanner != nullptr ? *scanner : fallback_scanner;

    DistillResult result;
    SourceRegistry registry;
    for (const SourceRootSpec & root : roots) registry.add(root);

    const std::vector<SourceClassification> classes = registry.classify(&active_scanner);
    result.manifest.source_count = static_cast<std::uint32_t>(classes.size());
    if (classes.empty()) result.nodata.push_back("NODATA:no-sources");

    std::uint32_t accepted = 0;
    for (const SourceClassification & classification : classes) {
        result.manifest.rights_ledger.push_back(RightsLedgerEntry{
            classification.id,
            classification.license_id,
            rights_basis_name(classification.basis),
            source_disposition_name(classification.disposition),
            classification.reason,
        });
        if (classification.exportable) {
            ++accepted;
        } else if (classification.reason.rfind("NODATA:", 0) == 0) {
            result.nodata.push_back(classification.reason + ":" + classification.id);
        }
    }
    result.manifest.accepted_sources = accepted;

    // Only accepted roots are ever opened. Denied/quarantined roots contribute
    // metadata-ledger lines and NODATA, never bytes.
    std::vector<PreparedFile> prepared;
    for (const SourceClassification & classification : classes) {
        if (!classification.exportable) continue;
        const SourceRootSpec * spec = registry.find(classification.id);
        if (spec == nullptr) continue;

        const std::size_t before = prepared.size();
        WalkResult walk = walk_source_root(*spec, config.walk);
        for (const std::string & line : walk.nodata) result.nodata.push_back(line);

        for (WalkEntry & entry : walk.entries) {
            if (entry.status != WalkStatus::Ok) {
                result.excluded.push_back(ExcludedFile{
                    entry.source_id, entry.rel_path,
                    entry.reason.empty() ? std::string("NODATA:unclassified") : entry.reason});
                continue;
            }

            const SecretScanResult scan = active_scanner.scan(entry.content);
            std::vector<std::string> redactions;
            std::string content = entry.content;
            if (!scan.clean) {
                for (const SecretSpan & span : scan.spans) redactions.push_back(span.rule);
                sort_unique(redactions);
                if (config.secret_policy == SecretPolicy::SkipFile) {
                    result.excluded.push_back(ExcludedFile{
                        entry.source_id, entry.rel_path,
                        "SKIP:secret:" + join_sorted(redactions, ',')});
                    continue;
                }
                content = scan.redacted;
            }

            PreparedFile file;
            file.source_id = entry.source_id;
            file.rel_path = entry.rel_path;
            file.extension = entry.extension;
            file.size = static_cast<std::uint64_t>(content.size());
            file.content_sha256 = sha256_hex(content);
            file.redactions = std::move(redactions);
            prepared.push_back(std::move(file));
        }

        if (prepared.size() == before) {
            result.nodata.push_back("NODATA:empty-source:" + classification.id);
        }
    }

    DedupResult dedup = deduplicate(std::move(prepared));
    result.manifest.duplicate_count = dedup.dropped;
    for (const DedupGroup & group : dedup.groups) {
        for (const std::string & dropped : group.dropped) {
            const auto parts = split_member_key(dropped);
            result.excluded.push_back(ExcludedFile{
                parts.first, parts.second, "SKIP:duplicate-content"});
        }
    }

    std::vector<PreparedFile> kept = std::move(dedup.kept);
    if (config.max_records > 0 && kept.size() > config.max_records) {
        kept.resize(config.max_records);
        result.nodata.push_back("NODATA:record-cap:" + std::to_string(config.max_records));
    }

    const std::vector<SplitAssignment> assignments = assign_splits(kept, config.split);
    result.records = build_task_records(kept, assignments, registry, config.task);

    const LeakCheck leak = check_split_isolation(result.records);
    if (!leak.clean) {
        for (const std::string & item : leak.leaks) {
            result.failures.push_back("RED:split-leak:" + item);
        }
    }

    result.jsonl = canonical_jsonl(result.records);
    result.manifest.dataset_id = config.dataset_id;
    result.manifest.record_count = static_cast<std::uint32_t>(result.records.size());

    const auto make_split = [&result](SplitKind kind) {
        SplitManifest split;
        split.split = split_kind_name(kind);
        std::string lines;
        for (const TaskRecord & record : result.records) {
            if (record.split != kind) continue;
            split.record_ids.push_back(record.record_id);
            lines += record_to_json(record);
            lines.push_back('\n');
        }
        split.record_count = static_cast<std::uint32_t>(split.record_ids.size());
        split.records_sha256 = sha256_hex(lines);
        return split;
    };
    const SplitManifest train = make_split(SplitKind::Train);
    const SplitManifest eval = make_split(SplitKind::Eval);
    result.manifest.train_count = train.record_count;
    result.manifest.eval_count = eval.record_count;
    result.manifest.splits = {train, eval};

    if (result.records.empty()) result.nodata.push_back("NODATA:empty-dataset");
    if (train.record_count == 0) result.nodata.push_back("NODATA:empty-train-split");
    if (eval.record_count == 0) result.nodata.push_back("NODATA:empty-eval-split");

    sort_unique(result.nodata);
    result.manifest.nodata = result.nodata;
    seal_manifest(result.manifest, result.jsonl);
    result.receipt = make_receipt(result.manifest);

    std::sort(result.excluded.begin(), result.excluded.end(),
              [](const ExcludedFile & a, const ExcludedFile & b) {
        if (a.source_id != b.source_id) return a.source_id < b.source_id;
        if (a.rel_path != b.rel_path) return a.rel_path < b.rel_path;
        return a.reason < b.reason;
    });

    return result;
}

} // namespace distill
} // namespace cyber_llama
