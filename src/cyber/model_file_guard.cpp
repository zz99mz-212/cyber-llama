// Clean-room C++17 implementation of cyber_llama::modelfile file access guard.
// POSIX/Linux only. Read-only toward inspected files; no external dependencies.

#include "cyber_llama/model_file_guard.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <deque>
#include <set>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

namespace cyber_llama {
namespace modelfile {

// ---------------------------------------------------------------------------
// Typed names / reasons
// ---------------------------------------------------------------------------

const char * guard_code_name(GuardCode code) noexcept {
    switch (code) {
        case GuardCode::Ok: return "Ok";
        case GuardCode::InvalidArgument: return "InvalidArgument";
        case GuardCode::InvalidPolicy: return "InvalidPolicy";
        case GuardCode::NotConfigured: return "NotConfigured";
        case GuardCode::PathEmpty: return "PathEmpty";
        case GuardCode::PathNotAbsolute: return "PathNotAbsolute";
        case GuardCode::PathTooLong: return "PathTooLong";
        case GuardCode::RootNotAbsolute: return "RootNotAbsolute";
        case GuardCode::RootNotDirectory: return "RootNotDirectory";
        case GuardCode::PathEscape: return "PathEscape";
        case GuardCode::SymlinkEscape: return "SymlinkEscape";
        case GuardCode::SymlinkLoop: return "SymlinkLoop";
        case GuardCode::SymlinkDisallowed: return "SymlinkDisallowed";
        case GuardCode::RootNotFound: return "RootNotFound";
        case GuardCode::NotFound: return "NotFound";
        case GuardCode::IoError: return "IoError";
        case GuardCode::NotRegular: return "NotRegular";
        case GuardCode::DirectoryRejected: return "DirectoryRejected";
        case GuardCode::FifoRejected: return "FifoRejected";
        case GuardCode::SocketRejected: return "SocketRejected";
        case GuardCode::DeviceRejected: return "DeviceRejected";
        case GuardCode::ExtensionNotAllowed: return "ExtensionNotAllowed";
        case GuardCode::SizeTooSmall: return "SizeTooSmall";
        case GuardCode::SizeTooLarge: return "SizeTooLarge";
        case GuardCode::HtmlDetected: return "HtmlDetected";
        case GuardCode::PermissionDenied: return "PermissionDenied";
        case GuardCode::NotOwnerReadable: return "NotOwnerReadable";
        case GuardCode::OwnerMismatch: return "OwnerMismatch";
        case GuardCode::WritableByGroupOrOther: return "WritableByGroupOrOther";
        case GuardCode::TooManyHardlinks: return "TooManyHardlinks";
        case GuardCode::OpenFailed: return "OpenFailed";
        case GuardCode::OpenRaceChanged: return "OpenRaceChanged";
        case GuardCode::ReadFailed: return "ReadFailed";
        case GuardCode::ChangedDuringRead: return "ChangedDuringRead";
    }
    return "Unknown";
}

const char * guard_status_reason(GuardCode code) noexcept {
    switch (code) {
        case GuardCode::Ok: return "OK";
        case GuardCode::InvalidArgument: return "RED:invalid-argument";
        case GuardCode::InvalidPolicy: return "RED:invalid-policy";
        case GuardCode::NotConfigured: return "RED:not-configured";
        case GuardCode::PathEmpty: return "RED:path-empty";
        case GuardCode::PathNotAbsolute: return "RED:path-not-absolute";
        case GuardCode::PathTooLong: return "RED:path-too-long";
        case GuardCode::RootNotAbsolute: return "RED:root-not-absolute";
        case GuardCode::RootNotDirectory: return "RED:root-not-directory";
        case GuardCode::PathEscape: return "RED:path-escape";
        case GuardCode::SymlinkEscape: return "RED:symlink-escape";
        case GuardCode::SymlinkLoop: return "RED:symlink-loop";
        case GuardCode::SymlinkDisallowed: return "RED:symlink-disallowed";
        case GuardCode::RootNotFound: return "NODATA:root-not-found";
        case GuardCode::NotFound: return "NODATA:not-found";
        case GuardCode::IoError: return "NODATA:io-error";
        case GuardCode::NotRegular: return "RED:not-regular";
        case GuardCode::DirectoryRejected: return "RED:directory";
        case GuardCode::FifoRejected: return "RED:fifo";
        case GuardCode::SocketRejected: return "RED:socket";
        case GuardCode::DeviceRejected: return "RED:device";
        case GuardCode::ExtensionNotAllowed: return "RED:extension-not-allowed";
        case GuardCode::SizeTooSmall: return "RED:size-too-small";
        case GuardCode::SizeTooLarge: return "RED:size-too-large";
        case GuardCode::HtmlDetected: return "RED:html-content";
        case GuardCode::PermissionDenied: return "RED:permission-denied";
        case GuardCode::NotOwnerReadable: return "RED:not-owner-readable";
        case GuardCode::OwnerMismatch: return "RED:owner-mismatch";
        case GuardCode::WritableByGroupOrOther: return "RED:writable-permission";
        case GuardCode::TooManyHardlinks: return "RED:too-many-hardlinks";
        case GuardCode::OpenFailed: return "RED:open-failed";
        case GuardCode::OpenRaceChanged: return "RED:open-race-changed";
        case GuardCode::ReadFailed: return "RED:read-failed";
        case GuardCode::ChangedDuringRead: return "RED:changed-during-read";
    }
    return "RED:unknown";
}

bool guard_code_is_nodata(GuardCode code) noexcept {
    return code == GuardCode::RootNotFound || code == GuardCode::NotFound ||
           code == GuardCode::IoError;
}

bool guard_code_is_red(GuardCode code) noexcept {
    return code != GuardCode::Ok && !guard_code_is_nodata(code);
}

// ---------------------------------------------------------------------------
// SHA-256 (clean-room)
// ---------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32U - n));
}

const uint32_t kSha256K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

struct Sha256 {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    Sha256() noexcept {
        h[0] = 0x6a09e667U; h[1] = 0xbb67ae85U;
        h[2] = 0x3c6ef372U; h[3] = 0xa54ff53aU;
        h[4] = 0x510e527fU; h[5] = 0x9b05688cU;
        h[6] = 0x1f83d9abU; h[7] = 0x5be0cd19U;
    }

    void compress(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) noexcept {
        total += static_cast<uint64_t>(len);
        size_t off = 0;
        if (buf_len > 0) {
            const size_t take = std::min(len, sizeof(buf) - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == sizeof(buf)) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len - off >= sizeof(buf)) {
            compress(data + off);
            off += sizeof(buf);
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    std::string hex() {
        const uint64_t bits = total * 8U;
        const uint8_t pad_one = 0x80U;
        update(&pad_one, 1);
        const uint8_t zero = 0;
        while (buf_len != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[7 - i] = static_cast<uint8_t>((bits >> (i * 8)) & 0xffU);
        }
        update(len_be, 8);
        static const char * digits = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(digits[(h[i] >> shift) & 0xfU]);
            }
        }
        return out;
    }
};

std::string lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

bool is_valid_extension_entry(const std::string & ext) {
    if (ext.size() < 2 || ext.size() > 16) {
        return false;
    }
    if (ext[0] != '.') {
        return false;
    }
    for (size_t i = 1; i < ext.size(); ++i) {
        const char c = ext[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::string extension_of(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    const size_t base = (slash == std::string::npos) ? 0 : slash + 1;
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || dot < base || dot == base) {
        return std::string();
    }
    if (dot + 1 >= path.size()) {
        return std::string();
    }
    return lower_ascii(path.substr(dot));
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (u < 0x20U) {
                    char tmp[8];
                    std::snprintf(tmp, sizeof(tmp), "\\u%04x", static_cast<unsigned>(u));
                    out += tmp;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

std::string path_from_components(const std::vector<std::string> & comps) {
    if (comps.empty()) {
        return "/";
    }
    std::string out;
    size_t reserve = 1;
    for (const auto & c : comps) {
        reserve += c.size() + 1;
    }
    out.reserve(reserve);
    for (const auto & c : comps) {
        out.push_back('/');
        out += c;
    }
    return out;
}

std::string join_abs(const std::vector<std::string> & dir, const std::string & comp) {
    std::string out = path_from_components(dir);
    if (out != "/") {
        out.push_back('/');
    }
    out += comp;
    return out;
}

std::vector<std::string> split_components(const std::string & normalized_abs) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < normalized_abs.size()) {
        while (i < normalized_abs.size() && normalized_abs[i] == '/') {
            ++i;
        }
        const size_t start = i;
        while (i < normalized_abs.size() && normalized_abs[i] != '/') {
            ++i;
        }
        if (i > start) {
            out.push_back(normalized_abs.substr(start, i - start));
        }
    }
    return out;
}

bool within_any_root(const std::string & path, const std::vector<std::string> & roots) {
    for (const auto & root : roots) {
        if (path_within_root(path, root)) {
            return true;
        }
    }
    return false;
}

GuardCode lstat_error_code(int err) noexcept {
    if (err == ENOENT || err == ENOTDIR) {
        return GuardCode::NotFound;
    }
    if (err == EACCES || err == EPERM) {
        return GuardCode::PermissionDenied;
    }
    if (err == ELOOP) {
        return GuardCode::SymlinkLoop;
    }
    return GuardCode::IoError;
}

GuardCode classify_non_regular(mode_t mode) noexcept {
    if (S_ISDIR(mode)) {
        return GuardCode::DirectoryRejected;
    }
    if (S_ISFIFO(mode)) {
        return GuardCode::FifoRejected;
    }
    if (S_ISSOCK(mode)) {
        return GuardCode::SocketRejected;
    }
    if (S_ISBLK(mode) || S_ISCHR(mode)) {
        return GuardCode::DeviceRejected;
    }
    return GuardCode::NotRegular;
}

struct ResolvedPath {
    std::string canonical;
    bool symlink_seen = false;
    uint64_t symlink_hops = 0;
};

GuardCode resolve_components(FileOps * ops,
                             const GuardPolicy & policy,
                             const std::string & normalized_abs,
                             const std::vector<std::string> * roots,
                             ResolvedPath * out) {
    std::deque<std::string> queue;
    for (const auto & c : split_components(normalized_abs)) {
        queue.push_back(c);
    }
    std::vector<std::string> cur;
    std::set<std::pair<uint64_t, uint64_t>> visited_symlinks;
    uint64_t hops = 0;
    uint64_t steps = 0;
    bool saw_symlink = false;

    while (!queue.empty()) {
        if (++steps > policy.max_resolve_steps) {
            return GuardCode::SymlinkLoop;
        }
        const std::string comp = queue.front();
        queue.pop_front();
        if (comp.empty() || comp == ".") {
            continue;
        }
        if (comp == "..") {
            if (cur.empty()) {
                return saw_symlink ? GuardCode::SymlinkEscape : GuardCode::PathEscape;
            }
            cur.pop_back();
            continue;
        }

        const std::string candidate = join_abs(cur, comp);
        if (candidate.size() > policy.max_path_bytes) {
            return GuardCode::PathTooLong;
        }
        struct stat st;
        std::memset(&st, 0, sizeof(st));
        int err = 0;
        if (ops->lstat_path(candidate.c_str(), &st, &err) != 0) {
            return lstat_error_code(err);
        }

        if (S_ISLNK(st.st_mode)) {
            saw_symlink = true;
            if (hops >= policy.max_symlink_hops) {
                return GuardCode::SymlinkLoop;
            }
            const std::pair<uint64_t, uint64_t> key(
                static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino));
            if (!visited_symlinks.insert(key).second) {
                return GuardCode::SymlinkLoop;
            }
            std::vector<char> buf(policy.max_path_bytes + 1, '\0');
            int rl_err = 0;
            const ssize_t n = ops->readlink_path(candidate.c_str(), buf.data(),
                                                 policy.max_path_bytes + 1, &rl_err);
            if (n < 0) {
                return lstat_error_code(rl_err);
            }
            if (static_cast<uint64_t>(n) > policy.max_path_bytes) {
                return GuardCode::PathTooLong;
            }
            if (n == 0) {
                return GuardCode::SymlinkEscape;
            }
            const std::string target(buf.data(), static_cast<size_t>(n));
            std::string target_norm;
            GuardCode lc = GuardCode::Ok;
            if (!target.empty() && target[0] == '/') {
                lc = normalize_path_lexical(target, policy.max_path_bytes, &target_norm);
            } else {
                const std::string parent = path_from_components(cur);
                const std::string combined = (parent == "/" ? "/" : parent + "/") + target;
                lc = normalize_path_lexical(combined, policy.max_path_bytes, &target_norm);
                if (lc == GuardCode::PathEscape) {
                    lc = GuardCode::SymlinkEscape;
                }
            }
            if (lc != GuardCode::Ok) {
                return lc;
            }
            if (roots != nullptr && !within_any_root(target_norm, *roots)) {
                return GuardCode::SymlinkEscape;
            }
            ++hops;
            std::deque<std::string> next_queue;
            for (const auto & tc : split_components(target_norm)) {
                next_queue.push_back(tc);
            }
            for (const auto & rest : queue) {
                next_queue.push_back(rest);
            }
            queue.swap(next_queue);
            cur.clear();
            continue;
        }

        if (!queue.empty() && !S_ISDIR(st.st_mode)) {
            return GuardCode::NotRegular;
        }
        cur.push_back(comp);
    }

    const std::string canonical = path_from_components(cur);
    if (canonical.size() > policy.max_path_bytes) {
        return GuardCode::PathTooLong;
    }
    if (roots != nullptr && !within_any_root(canonical, *roots)) {
        return saw_symlink ? GuardCode::SymlinkEscape : GuardCode::PathEscape;
    }
    out->canonical = canonical;
    out->symlink_seen = saw_symlink;
    out->symlink_hops = hops;
    return GuardCode::Ok;
}

bool write_all_fd(int fd, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

bool write_private_file(const std::string & path,
                        const void * data,
                        size_t len) {
    const int fd = ::open(path.c_str(),
                          O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC,
                          0600);
    if (fd < 0) {
        return false;
    }
    (void)::fchmod(fd, 0600);
    const bool ok = write_all_fd(fd, data, len);
    const int close_rc = ::close(fd);
    return ok && close_rc == 0;
}

bool ensure_quarantine_dir(const std::string & dir) {
    if (dir.empty() || dir[0] != '/') {
        return false;
    }
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        return false;
    }
    struct stat st;
    std::memset(&st, 0, sizeof(st));
    if (::lstat(dir.c_str(), &st) != 0) {
        return false;
    }
    return S_ISDIR(st.st_mode);
}

bool looks_like_html(const uint8_t * data, size_t len, uint64_t sniff_cap) {
    if (data == nullptr || len == 0 || sniff_cap == 0) {
        return false;
    }
    const size_t n = static_cast<size_t>(
        std::min<uint64_t>(static_cast<uint64_t>(len), sniff_cap));
    size_t i = 0;
    if (n >= 3 && data[0] == 0xEFU && data[1] == 0xBBU && data[2] == 0xBFU) {
        i = 3;
    }
    while (i < n) {
        const uint8_t c = data[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
            ++i;
        } else {
            break;
        }
    }
    if (i >= n) {
        return false;
    }
    const std::string head = lower_ascii(
        std::string(reinterpret_cast<const char *>(data + i), n - i));
    static const char * prefixes[] = {
        "<!doctype html", "<html", "<head", "<body", "<script"
    };
    for (const char * prefix : prefixes) {
        const size_t plen = std::strlen(prefix);
        if (head.size() >= plen && head.compare(0, plen, prefix) == 0) {
            // Require a delimiter after the tag name for "<html" style matches.
            if (prefix[0] == '<' && prefix[1] == '!' ) {
                return true;
            }
            if (head.size() == plen) {
                return true;
            }
            const char next = head[plen];
            if (next == '>' || next == ' ' || next == '\t' || next == '\r' ||
                next == '\n' || next == '/') {
                return true;
            }
        }
    }
    return false;
}

} // namespace

std::string sha256_hex(const uint8_t * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len > 0) {
        ctx.update(data, len);
    }
    return ctx.hex();
}

std::string sha256_hex(const std::string & data) {
    return sha256_hex(reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

GuardCode normalize_path_lexical(const std::string & path,
                                 uint64_t max_path_bytes,
                                 std::string * normalized) {
    if (path.empty()) {
        return GuardCode::PathEmpty;
    }
    if (path.find('\0') != std::string::npos) {
        return GuardCode::InvalidArgument;
    }
    if (static_cast<uint64_t>(path.size()) > max_path_bytes) {
        return GuardCode::PathTooLong;
    }
    if (path[0] != '/') {
        return GuardCode::PathNotAbsolute;
    }
    std::vector<std::string> comps;
    size_t i = 0;
    while (i < path.size()) {
        while (i < path.size() && path[i] == '/') {
            ++i;
        }
        const size_t start = i;
        while (i < path.size() && path[i] != '/') {
            ++i;
        }
        if (i == start) {
            continue;
        }
        const std::string comp = path.substr(start, i - start);
        if (comp == ".") {
            continue;
        }
        if (comp == "..") {
            if (comps.empty()) {
                return GuardCode::PathEscape;
            }
            comps.pop_back();
            continue;
        }
        comps.push_back(comp);
    }
    const std::string out = path_from_components(comps);
    if (static_cast<uint64_t>(out.size()) > max_path_bytes) {
        return GuardCode::PathTooLong;
    }
    if (normalized != nullptr) {
        *normalized = out;
    }
    return GuardCode::Ok;
}

bool path_within_root(const std::string & path, const std::string & root) noexcept {
    if (path.empty() || root.empty() || path[0] != '/' || root[0] != '/') {
        return false;
    }
    if (root == "/") {
        return true;
    }
    if (path == root) {
        return true;
    }
    if (path.size() <= root.size()) {
        return false;
    }
    if (path.compare(0, root.size(), root) != 0) {
        return false;
    }
    return path[root.size()] == '/';
}

FileIdentity identity_from_stat(const struct stat & st) noexcept {
    FileIdentity id;
    id.dev = static_cast<uint64_t>(st.st_dev);
    id.ino = static_cast<uint64_t>(st.st_ino);
    id.size = static_cast<uint64_t>(st.st_size < 0 ? 0 : st.st_size);
    id.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    id.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    id.mode = static_cast<uint32_t>(st.st_mode);
    id.uid = static_cast<uint32_t>(st.st_uid);
    id.gid = static_cast<uint32_t>(st.st_gid);
    id.nlink = static_cast<uint64_t>(st.st_nlink);
    id.valid = true;
    return id;
}

bool identity_same_object(const FileIdentity & a, const FileIdentity & b) noexcept {
    return a.valid && b.valid && a.dev == b.dev && a.ino == b.ino;
}

bool identity_unchanged(const FileIdentity & a, const FileIdentity & b) noexcept {
    return identity_same_object(a, b) && a.size == b.size &&
           a.mtime_sec == b.mtime_sec && a.mtime_nsec == b.mtime_nsec;
}

bool validate_policy(const GuardPolicy & policy, std::string * reason) {
    auto fail = [reason]() {
        if (reason != nullptr) {
            *reason = "RED:invalid-policy";
        }
        return false;
    };
    if (policy.max_path_bytes == 0 || policy.max_path_bytes > kHardMaxPathBytes) {
        return fail();
    }
    if (policy.max_symlink_hops > kHardMaxSymlinkHops) {
        return fail();
    }
    if (policy.max_resolve_steps == 0 || policy.max_resolve_steps > (1ULL << 20)) {
        return fail();
    }
    if (policy.max_inspect_bytes == 0 || policy.max_inspect_bytes > kHardMaxInspectBytes) {
        return fail();
    }
    if (policy.max_html_sniff_bytes == 0 ||
        policy.max_html_sniff_bytes > kHardMaxHtmlSniffBytes ||
        policy.max_html_sniff_bytes > policy.max_inspect_bytes) {
        return fail();
    }
    if (policy.max_quarantine_bytes == 0 ||
        policy.max_quarantine_bytes > kHardMaxQuarantineBytes) {
        return fail();
    }
    if (policy.max_size_bytes == 0 || policy.max_size_bytes > kHardMaxFileBytes ||
        policy.min_size_bytes > policy.max_size_bytes) {
        return fail();
    }
    if (policy.allowed_extensions.empty()) {
        return fail();
    }
    for (const auto & ext : policy.allowed_extensions) {
        if (!is_valid_extension_entry(ext)) {
            return fail();
        }
    }
    if (!policy.quarantine_dir.empty()) {
        if (policy.quarantine_dir[0] != '/' ||
            policy.quarantine_dir.find('\0') != std::string::npos ||
            static_cast<uint64_t>(policy.quarantine_dir.size()) > policy.max_path_bytes) {
            return fail();
        }
    }
    if (policy.max_hardlinks > (1ULL << 32)) {
        return fail();
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

std::string AuditReceipt::to_json() const {
    auto b = [](bool v) { return v ? "true" : "false"; };
    std::string out;
    out.reserve(512);
    out += "{";
    out += "\"version\":\"" + json_escape(version) + "\",";
    out += "\"decision\":\"" + std::string(allowed ? "ALLOW" : "DENY") + "\",";
    out += "\"status\":\"" + json_escape(status) + "\",";
    out += "\"code\":" + std::to_string(static_cast<int32_t>(code)) + ",";
    out += "\"path_sha256\":\"" + json_escape(path_sha256) + "\",";
    out += "\"extension\":\"" + json_escape(extension) + "\",";
    out += "\"size_bytes\":" + std::to_string(size_bytes) + ",";
    out += "\"bytes_read\":" + std::to_string(bytes_read) + ",";
    out += "\"content_sha256\":\"" + json_escape(content_sha256) + "\",";
    out += "\"content_sha256_scope\":\"" + json_escape(content_sha256_scope) + "\",";
    out += "\"dev\":" + std::to_string(identity.dev) + ",";
    out += "\"ino\":" + std::to_string(identity.ino) + ",";
    out += "\"mode\":" + std::to_string(identity.mode) + ",";
    out += "\"uid\":" + std::to_string(identity.uid) + ",";
    out += "\"gid\":" + std::to_string(identity.gid) + ",";
    out += "\"nlink\":" + std::to_string(identity.nlink) + ",";
    out += "\"mtime_sec\":" + std::to_string(identity.mtime_sec) + ",";
    out += "\"mtime_nsec\":" + std::to_string(identity.mtime_nsec) + ",";
    out += "\"symlink_hops\":" + std::to_string(symlink_hops) + ",";
    out += "\"symlink_seen\":" + std::string(b(symlink_seen)) + ",";
    out += "\"opened_readonly\":" + std::string(b(opened_readonly)) + ",";
    out += "\"toctou_rechecked\":" + std::string(b(toctou_rechecked)) + ",";
    out += "\"quarantine_stored\":" + std::string(b(quarantine.stored)) + ",";
    out += "\"quarantine_file\":\"" + json_escape(quarantine.file_name) + "\",";
    out += "\"quarantine_truncated\":" + std::string(b(quarantine.truncated));
    out += "}";
    return out;
}

// ---------------------------------------------------------------------------
// PosixFileOps
// ---------------------------------------------------------------------------

int PosixFileOps::lstat_path(const char * path, struct stat * st, int * out_errno) {
    if (::lstat(path, st) == 0) {
        return 0;
    }
    if (out_errno != nullptr) {
        *out_errno = errno;
    }
    return -1;
}

ssize_t PosixFileOps::readlink_path(const char * path, char * buf, size_t cap,
                                    int * out_errno) {
    const ssize_t n = ::readlink(path, buf, cap);
    if (n < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return n;
}

int PosixFileOps::open_root_dir(int * out_errno) {
    const int fd = ::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return fd;
}

int PosixFileOps::open_at_nofollow(int dirfd, const char * name, bool directory,
                                   int * out_errno) {
    int flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC;
    if (directory) {
        flags |= O_DIRECTORY;
    } else {
        flags |= O_NONBLOCK;
    }
    const int fd = ::openat(dirfd, name, flags);
    if (fd < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return fd;
}

int PosixFileOps::fstat_fd(int fd, struct stat * st, int * out_errno) {
    if (::fstat(fd, st) == 0) {
        return 0;
    }
    if (out_errno != nullptr) {
        *out_errno = errno;
    }
    return -1;
}

ssize_t PosixFileOps::pread_fd(int fd, void * buf, size_t len, uint64_t offset,
                               int * out_errno) {
    const ssize_t n = ::pread(fd, buf, len, static_cast<off_t>(offset));
    if (n < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return n;
}

int PosixFileOps::close_fd(int fd) {
    return ::close(fd);
}

// ---------------------------------------------------------------------------
// ModelFileGuard
// ---------------------------------------------------------------------------

ModelFileGuard::ModelFileGuard(const GuardPolicy & policy,
                               const std::vector<std::string> & allowed_roots,
                               FileOps * ops)
    : policy_(policy), ops_(ops != nullptr ? ops : &owned_ops_) {
    std::string reason;
    if (!validate_policy(policy_, &reason)) {
        config_code_ = GuardCode::InvalidPolicy;
        config_detail_ = reason;
        return;
    }
    allowed_extensions_.clear();
    for (const auto & ext : policy_.allowed_extensions) {
        allowed_extensions_.push_back(lower_ascii(ext));
    }
    std::string qnorm;
    if (!policy_.quarantine_dir.empty()) {
        if (normalize_path_lexical(policy_.quarantine_dir, policy_.max_path_bytes,
                                   &qnorm) != GuardCode::Ok) {
            config_code_ = GuardCode::InvalidPolicy;
            config_detail_ = "RED:invalid-policy";
            return;
        }
        policy_.quarantine_dir = qnorm;
    }
    if (allowed_roots.empty()) {
        config_code_ = GuardCode::InvalidPolicy;
        config_detail_ = "RED:invalid-policy";
        return;
    }

    for (const auto & raw_root : allowed_roots) {
        std::string norm_root;
        GuardCode lc = normalize_path_lexical(raw_root, policy_.max_path_bytes, &norm_root);
        if (lc == GuardCode::PathNotAbsolute || lc == GuardCode::PathEmpty) {
            config_code_ = GuardCode::RootNotAbsolute;
            config_detail_ = guard_status_reason(config_code_);
            return;
        }
        if (lc != GuardCode::Ok) {
            config_code_ = lc;
            config_detail_ = guard_status_reason(config_code_);
            return;
        }
        ResolvedPath resolved;
        GuardCode rc = resolve_components(ops_, policy_, norm_root, nullptr, &resolved);
        if (rc != GuardCode::Ok) {
            if (rc == GuardCode::NotFound) {
                config_code_ = GuardCode::RootNotFound;
            } else {
                config_code_ = rc;
            }
            config_detail_ = guard_status_reason(config_code_);
            return;
        }
        struct stat st;
        std::memset(&st, 0, sizeof(st));
        int err = 0;
        if (ops_->lstat_path(resolved.canonical.c_str(), &st, &err) != 0) {
            config_code_ = (err == ENOENT) ? GuardCode::RootNotFound
                                           : lstat_error_code(err);
            config_detail_ = guard_status_reason(config_code_);
            return;
        }
        if (!S_ISDIR(st.st_mode)) {
            config_code_ = GuardCode::RootNotDirectory;
            config_detail_ = guard_status_reason(config_code_);
            return;
        }
        bool duplicate = false;
        for (const auto & existing : canonical_roots_) {
            if (existing == resolved.canonical) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            canonical_roots_.push_back(resolved.canonical);
        }
    }
    config_code_ = GuardCode::Ok;
    config_detail_ = "OK";
}

GuardResult ModelFileGuard::check(const std::string & path) const {
    GuardResult r;
    std::string path_for_hash;
    bool read_performed = false;
    std::string content_sha;
    std::string content_scope = "none";

    auto finalize = [&](GuardCode code, const std::string & detail) -> GuardResult {
        r.code = code;
        r.reason = guard_status_reason(code);
        if (!detail.empty()) {
            r.detail = detail;
        }
        AuditReceipt rc;
        rc.allowed = (code == GuardCode::Ok);
        rc.code = code;
        rc.status = r.reason;
        rc.path_sha256 = path_for_hash.empty() ? std::string() : sha256_hex(path_for_hash);
        rc.extension = r.extension;
        rc.size_bytes = r.identity.valid ? r.identity.size : 0;
        rc.bytes_read = r.bytes_read;
        rc.content_sha256 = content_sha;
        rc.content_sha256_scope = content_scope;
        rc.identity = r.identity;
        rc.symlink_hops = r.symlink_hops;
        rc.symlink_seen = r.symlink_seen;
        rc.opened_readonly = r.opened_readonly;
        rc.toctou_rechecked = r.toctou_rechecked;
        rc.quarantine = r.quarantine;
        r.receipt = rc;
        (void)read_performed;
        return r;
    };

    auto quarantine = [&](GuardCode violation,
                          const std::vector<uint8_t> & buffer) -> QuarantineRecord {
        QuarantineRecord q;
        if (policy_.quarantine_dir.empty() || !policy_.quarantine_on_violation) {
            return q;
        }
        q.attempted = true;
        if (!ensure_quarantine_dir(policy_.quarantine_dir)) {
            q.error = "quarantine-dir-invalid";
            return q;
        }
        const std::string ph = path_for_hash.empty() ? std::string("nopath")
                                                     : sha256_hex(path_for_hash);
        const std::string stem = "mfg_" + ph.substr(0, 16) + "_" +
                                 std::to_string(static_cast<int32_t>(violation));
        q.file_name = stem + ".quarantine";
        q.receipt_name = stem + ".json";
        const std::string data_path = policy_.quarantine_dir + "/" + q.file_name;
        const std::string receipt_path = policy_.quarantine_dir + "/" + q.receipt_name;

        size_t qlen = buffer.size();
        if (static_cast<uint64_t>(qlen) > policy_.max_quarantine_bytes) {
            qlen = static_cast<size_t>(policy_.max_quarantine_bytes);
        }
        const uint8_t * qdata = qlen > 0 ? buffer.data() : nullptr;
        const std::string qsha = sha256_hex(qdata, qlen);
        if (!write_private_file(data_path, qdata, qlen)) {
            q.error = "quarantine-write-failed";
            return q;
        }
        q.stored = true;
        q.bytes = static_cast<uint64_t>(qlen);
        q.sha256 = qsha;
        q.truncated = (r.identity.valid && static_cast<uint64_t>(qlen) < r.identity.size);

        std::string meta;
        meta.reserve(384);
        meta += "{";
        meta += "\"version\":\"mfg-1\",";
        meta += "\"kind\":\"quarantine-receipt\",";
        meta += "\"path_sha256\":\"" + ph + "\",";
        meta += "\"status\":\"" + std::string(guard_status_reason(violation)) + "\",";
        meta += "\"code\":" + std::to_string(static_cast<int32_t>(violation)) + ",";
        meta += "\"extension\":\"" + json_escape(r.extension) + "\",";
        meta += "\"source_size_bytes\":" +
                std::to_string(r.identity.valid ? r.identity.size : 0) + ",";
        meta += "\"quarantined_bytes\":" + std::to_string(q.bytes) + ",";
        meta += "\"truncated\":" + std::string(q.truncated ? "true" : "false") + ",";
        meta += "\"content_sha256\":\"" + q.sha256 + "\",";
        meta += "\"data_file\":\"" + json_escape(q.file_name) + "\"";
        meta += "}";
        if (!write_private_file(receipt_path, meta.data(), meta.size())) {
            q.error = "quarantine-receipt-write-failed";
        }
        return q;
    };

    if (!configured()) {
        return finalize(config_code_ == GuardCode::Ok ? GuardCode::NotConfigured
                                                       : config_code_,
                        config_detail_);
    }

    std::string norm;
    GuardCode lc = normalize_path_lexical(path, policy_.max_path_bytes, &norm);
    if (lc != GuardCode::Ok) {
        if (lc == GuardCode::InvalidArgument || lc == GuardCode::PathEmpty ||
            lc == GuardCode::PathNotAbsolute || lc == GuardCode::PathTooLong) {
            // Do not hash invalid/relative input paths.
            return finalize(lc, "");
        }
        path_for_hash = norm;
        return finalize(lc, "");
    }
    // For early resolution failures, hash the normalized requested path when
    // available; once resolved, the canonical path is used.
    path_for_hash = norm;

    ResolvedPath resolved;
    GuardCode rc = resolve_components(ops_, policy_, norm, &canonical_roots_, &resolved);
    if (rc != GuardCode::Ok) {
        return finalize(rc, "");
    }
    r.canonical_path = resolved.canonical;
    r.symlink_seen = resolved.symlink_seen;
    r.symlink_hops = resolved.symlink_hops;
    path_for_hash = resolved.canonical;
    r.extension = extension_of(resolved.canonical);

    if (resolved.symlink_seen && !policy_.allow_symlinks) {
        return finalize(GuardCode::SymlinkDisallowed, "symlink-not-allowed");
    }

    struct stat lst;
    std::memset(&lst, 0, sizeof(lst));
    int lerr = 0;
    if (ops_->lstat_path(resolved.canonical.c_str(), &lst, &lerr) != 0) {
        return finalize(lstat_error_code(lerr), "");
    }
    r.identity = identity_from_stat(lst);
    if (!S_ISREG(lst.st_mode)) {
        return finalize(classify_non_regular(lst.st_mode), "");
    }

    // Open every component with openat(2) + O_NOFOLLOW; final open is
    // O_RDONLY|O_NOFOLLOW|O_NONBLOCK. This is the only way the guard touches
    // file content; no write/truncate operation is ever issued on the source.
    int root_err = 0;
    int dirfd = ops_->open_root_dir(&root_err);
    if (dirfd < 0) {
        return finalize(GuardCode::IoError, "root-open-failed");
    }
    int file_fd = -1;
    GuardCode open_code = GuardCode::Ok;
    std::string open_detail;
    const std::vector<std::string> comps = split_components(resolved.canonical);
    if (comps.empty()) {
        ops_->close_fd(dirfd);
        return finalize(GuardCode::DirectoryRejected, "");
    }
    for (size_t i = 0; i < comps.size(); ++i) {
        const bool last = (i + 1 == comps.size());
        int oerr = 0;
        const int next = ops_->open_at_nofollow(dirfd, comps[i].c_str(), !last, &oerr);
        if (next < 0) {
            if (oerr == EACCES || oerr == EPERM) {
                if ((lst.st_mode & S_IRUSR) == 0 && policy_.require_owner_read) {
                    open_code = GuardCode::NotOwnerReadable;
                } else {
                    open_code = GuardCode::PermissionDenied;
                }
            } else if (oerr == ENOENT) {
                open_code = GuardCode::NotFound;
            } else if (oerr == ELOOP || oerr == ENOTDIR) {
                open_code = GuardCode::OpenRaceChanged;
            } else {
                open_code = GuardCode::OpenFailed;
            }
            open_detail = "errno=" + std::to_string(oerr);
            break;
        }
        if (last) {
            file_fd = next;
        } else {
            ops_->close_fd(dirfd);
            dirfd = next;
        }
    }
    ops_->close_fd(dirfd);
    if (file_fd < 0) {
        return finalize(open_code == GuardCode::Ok ? GuardCode::OpenFailed : open_code,
                        open_detail);
    }
    r.opened_readonly = true;

    struct stat fst;
    std::memset(&fst, 0, sizeof(fst));
    int ferr = 0;
    if (ops_->fstat_fd(file_fd, &fst, &ferr) != 0) {
        ops_->close_fd(file_fd);
        return finalize(GuardCode::IoError, "fstat-failed");
    }
    const FileIdentity open_id = identity_from_stat(fst);
    if (!identity_unchanged(r.identity, open_id)) {
        ops_->close_fd(file_fd);
        return finalize(GuardCode::OpenRaceChanged, "open-identity-mismatch");
    }
    if (!S_ISREG(fst.st_mode)) {
        ops_->close_fd(file_fd);
        return finalize(classify_non_regular(fst.st_mode), "mode-changed");
    }
    r.identity = open_id;

    // Policy checks use the fstat identity of the opened descriptor.
    GuardCode policy_violation = GuardCode::Ok;
    std::string policy_detail;
    bool ext_ok = false;
    for (const auto & ext : allowed_extensions_) {
        if (r.extension == ext) {
            ext_ok = true;
            break;
        }
    }
    if (!ext_ok) {
        policy_violation = GuardCode::ExtensionNotAllowed;
        policy_detail = "extension-not-allowed";
    }
    const uint32_t mode = static_cast<uint32_t>(fst.st_mode);
    if (policy_violation == GuardCode::Ok && policy_.require_owner_read &&
        (mode & S_IRUSR) == 0) {
        policy_violation = GuardCode::NotOwnerReadable;
        policy_detail = "owner-read-missing";
    }
    if (policy_violation == GuardCode::Ok && policy_.reject_group_writable &&
        (mode & S_IWGRP) != 0) {
        policy_violation = GuardCode::WritableByGroupOrOther;
        policy_detail = "group-writable";
    }
    if (policy_violation == GuardCode::Ok && policy_.reject_world_writable &&
        (mode & S_IWOTH) != 0) {
        policy_violation = GuardCode::WritableByGroupOrOther;
        policy_detail = "world-writable";
    }
    if (policy_violation == GuardCode::Ok && policy_.require_owner_match) {
        const uint32_t expected = policy_.expected_uid != 0
                                      ? policy_.expected_uid
                                      : static_cast<uint32_t>(::geteuid());
        if (open_id.uid != expected) {
            policy_violation = GuardCode::OwnerMismatch;
            policy_detail = "owner-mismatch";
        }
    }
    if (policy_violation == GuardCode::Ok && policy_.max_hardlinks > 0 &&
        open_id.nlink > policy_.max_hardlinks) {
        policy_violation = GuardCode::TooManyHardlinks;
        policy_detail = "too-many-hardlinks";
    }
    if (policy_violation == GuardCode::Ok && open_id.size < policy_.min_size_bytes) {
        policy_violation = GuardCode::SizeTooSmall;
        policy_detail = "size-below-min";
    }
    if (policy_violation == GuardCode::Ok && open_id.size > policy_.max_size_bytes) {
        policy_violation = GuardCode::SizeTooLarge;
        policy_detail = "size-above-max";
    }

    // Bounded read: min(size, max_inspect_bytes), never beyond the cap.
    const uint64_t want64 = std::min<uint64_t>(open_id.size, policy_.max_inspect_bytes);
    const size_t want = static_cast<size_t>(want64);
    std::vector<uint8_t> buffer(want);
    size_t got = 0;
    while (got < want) {
        int perr = 0;
        const ssize_t n = ops_->pread_fd(file_fd, buffer.data() + got, want - got,
                                         static_cast<uint64_t>(got), &perr);
        if (n < 0) {
            if (perr == EINTR) {
                continue;
            }
            ops_->close_fd(file_fd);
            return finalize(GuardCode::ReadFailed, "errno=" + std::to_string(perr));
        }
        if (n == 0) {
            break;
        }
        got += static_cast<size_t>(n);
    }
    read_performed = true;
    r.bytes_read = static_cast<uint64_t>(got);
    content_sha = sha256_hex(buffer.data(), got);
    r.content_sha256 = content_sha;
    r.content_sha256_full = (open_id.size <= policy_.max_inspect_bytes &&
                             static_cast<uint64_t>(got) == open_id.size);
    content_scope = r.content_sha256_full ? "full" : "prefix";

    struct stat ast;
    std::memset(&ast, 0, sizeof(ast));
    int aerr = 0;
    const bool after_ok = (ops_->fstat_fd(file_fd, &ast, &aerr) == 0);
    ops_->close_fd(file_fd);
    r.toctou_rechecked = true;
    if (!after_ok) {
        return finalize(GuardCode::IoError, "fstat-after-failed");
    }
    const FileIdentity after_id = identity_from_stat(ast);
    if (!identity_unchanged(open_id, after_id) ||
        static_cast<uint64_t>(got) != want64) {
        return finalize(GuardCode::ChangedDuringRead, "post-read-identity-mismatch");
    }

    if (policy_violation != GuardCode::Ok) {
        r.quarantine = quarantine(policy_violation, buffer);
        return finalize(policy_violation, policy_detail);
    }
    if (looks_like_html(buffer.data(), got, policy_.max_html_sniff_bytes)) {
        r.quarantine = quarantine(GuardCode::HtmlDetected, buffer);
        return finalize(GuardCode::HtmlDetected, "html-prefix");
    }

    return finalize(GuardCode::Ok, "");
}

} // namespace modelfile
} // namespace cyber_llama
