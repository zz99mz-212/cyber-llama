// Deterministic file-backed KV/block cache journal store (clean-room, R197).
// C++17, standard library + POSIX file seam only. Classical CPU, no quantum.

#include "cyber_llama/kv_cache_store.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kv_cache_store {

// -----------------------------------------------------------------------------
// Small deterministic primitives: little-endian, CRC32 (IEEE), SHA-256
// -----------------------------------------------------------------------------

namespace {

void put_u16(uint8_t * p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}

uint16_t get_u16(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

void put_u32(uint8_t * p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

uint32_t get_u32(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void put_u64(uint8_t * p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

uint64_t get_u64(const uint8_t * p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void put_i32(uint8_t * p, int32_t v) noexcept {
    put_u32(p, static_cast<uint32_t>(v));
}

int32_t get_i32(const uint8_t * p) noexcept {
    return static_cast<int32_t>(get_u32(p));
}

const std::array<uint32_t, 256> & crc_table() noexcept {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return table;
}

uint32_t crc32_update_raw(uint32_t state, const uint8_t * data, size_t len) noexcept {
    const auto & table = crc_table();
    uint32_t c = state;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xffu] ^ (c >> 8);
    }
    return c;
}

class Sha256Ctx {
public:
    Sha256Ctx() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t * data, size_t len) noexcept {
        if (data == nullptr || len == 0) {
            return;
        }
        total_bytes_ += static_cast<uint64_t>(len);
        size_t pos = 0;
        if (buf_len_ > 0) {
            size_t need = 64 - buf_len_;
            size_t take = (len < need) ? len : need;
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            pos += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len - pos >= 64) {
            compress(data + pos);
            pos += 64;
        }
        if (pos < len) {
            buf_len_ = len - pos;
            std::memcpy(buf_, data + pos, buf_len_);
        }
    }

    Digest finish() noexcept {
        uint64_t bit_len = total_bytes_ * 8u;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        // Manually append length bytes so total_bytes_ accounting stays out of the way.
        std::memcpy(buf_ + 56, len_be, 8);
        compress(buf_);
        Digest out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i] & 0xffu);
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t * block) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

void sha_update_u16(Sha256Ctx & ctx, uint16_t v) noexcept {
    uint8_t b[2];
    put_u16(b, v);
    ctx.update(b, sizeof(b));
}

void sha_update_u32(Sha256Ctx & ctx, uint32_t v) noexcept {
    uint8_t b[4];
    put_u32(b, v);
    ctx.update(b, sizeof(b));
}

void sha_update_u64(Sha256Ctx & ctx, uint64_t v) noexcept {
    uint8_t b[8];
    put_u64(b, v);
    ctx.update(b, sizeof(b));
}

void sha_update_str(Sha256Ctx & ctx, const std::string & s) noexcept {
    ctx.update(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}

bool digest_eq(const Digest & a, const Digest & b) noexcept {
    return a == b;
}

void put_digest(uint8_t * p, const Digest & d) noexcept {
    std::memcpy(p, d.data(), d.size());
}

Digest get_digest(const uint8_t * p) noexcept {
    Digest d{};
    std::memcpy(d.data(), p, d.size());
    return d;
}

std::string to_hex(const uint8_t * data, size_t len) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[2 * i] = hex[(data[i] >> 4) & 0xfu];
        out[2 * i + 1] = hex[data[i] & 0xfu];
    }
    return out;
}

} // namespace

uint32_t crc32_ieee(const uint8_t * data, size_t len) noexcept {
    uint32_t state = crc32_update_raw(0xFFFFFFFFu, data, len);
    return state ^ 0xFFFFFFFFu;
}

Digest sha256(const uint8_t * data, size_t len) noexcept {
    Sha256Ctx ctx;
    ctx.update(data, len);
    return ctx.finish();
}

Digest sha256_empty() noexcept {
    return sha256(nullptr, 0);
}

std::string digest_hex(const Digest & digest) {
    return to_hex(digest.data(), digest.size());
}

const char * code_name(Code code) noexcept {
    switch (code) {
        case Code::Ok: return "Ok";
        case Code::InvalidConfig: return "InvalidConfig";
        case Code::InvalidArgument: return "InvalidArgument";
        case Code::IoError: return "IoError";
        case Code::CorruptFrame: return "CorruptFrame";
        case Code::TornTail: return "TornTail";
        case Code::NotFound: return "NotFound";
        case Code::AccessDenied: return "AccessDenied";
        case Code::SecretDetected: return "SecretDetected";
        case Code::QuotaExceeded: return "QuotaExceeded";
        case Code::LimitExceeded: return "LimitExceeded";
        case Code::RefUnderflow: return "RefUnderflow";
        case Code::Overflow: return "Overflow";
        case Code::IndexCorrupt: return "IndexCorrupt";
        case Code::Poisoned: return "Poisoned";
        case Code::InconsistentJournal: return "InconsistentJournal";
        case Code::Closed: return "Closed";
    }
    return "Unknown";
}

bool reason_is_red(const std::string & reason) noexcept {
    return reason.size() >= 4 && reason.compare(0, 4, "RED:") == 0;
}

bool reason_is_nodata(const std::string & reason) noexcept {
    return reason.size() >= 7 && reason.compare(0, 7, "NODATA:") == 0;
}

namespace {

// -----------------------------------------------------------------------------
// POSIX FileIo
// -----------------------------------------------------------------------------

std::string errno_text(const char * what, int e) {
    return std::string(what) + ": " + std::strerror(e);
}

bool write_all_fd(int fd, const uint8_t * data, size_t len, std::string & err) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = errno_text("write", errno);
            return false;
        }
        if (n == 0) {
            err = "write: zero progress";
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

std::string parent_dir_of(const std::string & path) {
    const size_t pos = path.find_last_of('/');
    if (pos == std::string::npos) {
        return ".";
    }
    if (pos == 0) {
        return "/";
    }
    return path.substr(0, pos);
}

bool fsync_dir_best(const std::string & dir, std::string & err) {
    int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        err = errno_text("open-dir", errno);
        return false;
    }
    int rc = 0;
    do {
        rc = ::fsync(fd);
    } while (rc < 0 && errno == EINTR);
    int saved = errno;
    ::close(fd);
    if (rc < 0) {
        err = errno_text("fsync-dir", saved);
        return false;
    }
    return true;
}

} // namespace

bool PosixFileIo::exists(const std::string & path, bool & out_exists, std::string & err) {
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0) {
        out_exists = true;
        return true;
    }
    if (errno == ENOENT) {
        out_exists = false;
        return true;
    }
    err = errno_text("stat", errno);
    return false;
}

bool PosixFileIo::make_dir(const std::string & path, std::string & err) {
    if (path.empty()) {
        err = "mkdir: empty path";
        return false;
    }
    if (::mkdir(path.c_str(), 0700) == 0) {
        return true;
    }
    if (errno == EEXIST) {
        struct stat st{};
        if (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            return true;
        }
        err = "mkdir: exists but not a directory";
        return false;
    }
    err = errno_text("mkdir", errno);
    return false;
}

bool PosixFileIo::file_size(const std::string & path, uint64_t & out_size, std::string & err) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        err = errno_text("stat", errno);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "stat: not a regular file";
        return false;
    }
    if (st.st_size < 0) {
        err = "stat: negative size";
        return false;
    }
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

bool PosixFileIo::read_file(const std::string & path, uint64_t max_bytes,
                            std::vector<uint8_t> & out, std::string & err) {
    uint64_t size = 0;
    if (!file_size(path, size, err)) {
        return false;
    }
    if (size > max_bytes) {
        err = "file-too-large";
        return false;
    }
    if (size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        err = "file-too-large";
        return false;
    }
    out.resize(static_cast<size_t>(size));
    if (size == 0) {
        return true;
    }
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = errno_text("open", errno);
        return false;
    }
    size_t off = 0;
    const size_t want = static_cast<size_t>(size);
    while (off < want) {
        ssize_t n = ::read(fd, out.data() + off, want - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = errno_text("read", errno);
            ::close(fd);
            return false;
        }
        if (n == 0) {
            err = "short-read";
            ::close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

bool PosixFileIo::read_file_range(const std::string & path, uint64_t offset, uint64_t len,
                                  std::vector<uint8_t> & out, std::string & err) {
    if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
        len > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        offset + len < offset) {
        err = "range-overflow";
        return false;
    }
    if (len > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - offset) {
        err = "range-overflow";
        return false;
    }
    out.resize(static_cast<size_t>(len));
    if (len == 0) {
        return true;
    }
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = errno_text("open", errno);
        return false;
    }
    size_t done = 0;
    const size_t want = static_cast<size_t>(len);
    while (done < want) {
        ssize_t n = ::pread(fd, out.data() + done, want - done,
                            static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = errno_text("pread", errno);
            ::close(fd);
            return false;
        }
        if (n == 0) {
            err = "short-read";
            ::close(fd);
            return false;
        }
        done += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

bool PosixFileIo::append_file(const std::string & path, const uint8_t * data, size_t len,
                              SyncMode sync, std::string & err) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = errno_text("open-append", errno);
        return false;
    }
    if (len > 0 && data == nullptr) {
        err = "append: null data";
        ::close(fd);
        return false;
    }
    if (!write_all_fd(fd, data, len, err)) {
        ::close(fd);
        return false;
    }
    if (sync != SyncMode::None) {
        int rc = 0;
        do {
            rc = (sync == SyncMode::Data) ? ::fdatasync(fd) : ::fsync(fd);
        } while (rc < 0 && errno == EINTR);
        if (rc < 0) {
            err = errno_text("fsync-append", errno);
            ::close(fd);
            return false;
        }
    }
    if (::close(fd) != 0) {
        err = errno_text("close-append", errno);
        return false;
    }
    return true;
}

bool PosixFileIo::write_file_atomic(const std::string & path, const uint8_t * data, size_t len,
                                    std::string & err) {
    if (len > 0 && data == nullptr) {
        err = "atomic: null data";
        return false;
    }
    const std::string tmp = path + ".tmp";
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = errno_text("open-tmp", errno);
        return false;
    }
    if (!write_all_fd(fd, data, len, err)) {
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    }
    int rc = 0;
    do {
        rc = ::fsync(fd);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        err = errno_text("fsync-tmp", errno);
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    }
    if (::close(fd) != 0) {
        err = errno_text("close-tmp", errno);
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = errno_text("rename", errno);
        ::unlink(tmp.c_str());
        return false;
    }
    const std::string dir = parent_dir_of(path);
    if (!fsync_dir_best(dir, err)) {
        return false;
    }
    return true;
}

bool PosixFileIo::truncate_file(const std::string & path, uint64_t size, std::string & err) {
    if (size > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        err = "truncate: size overflow";
        return false;
    }
    int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) {
        err = errno_text("open-truncate", errno);
        return false;
    }
    int rc = 0;
    do {
        rc = ::ftruncate(fd, static_cast<off_t>(size));
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        err = errno_text("ftruncate", errno);
        ::close(fd);
        return false;
    }
    do {
        rc = ::fsync(fd);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        err = errno_text("fsync-truncate", errno);
        ::close(fd);
        return false;
    }
    if (::close(fd) != 0) {
        err = errno_text("close-truncate", errno);
        return false;
    }
    return true;
}

bool PosixFileIo::remove_file(const std::string & path, std::string & err) {
    if (::unlink(path.c_str()) == 0) {
        return true;
    }
    if (errno == ENOENT) {
        return true;
    }
    err = errno_text("unlink", errno);
    return false;
}

// -----------------------------------------------------------------------------
// Validation, secrets, frame codec, index/receipt helpers
// -----------------------------------------------------------------------------

namespace {

constexpr size_t kFrameOffMagic         = 0;
constexpr size_t kFrameOffVersion       = 8;
constexpr size_t kFrameOffRecordType    = 10;
constexpr size_t kFrameOffKind          = 12;
constexpr size_t kFrameOffFlags         = 14;
constexpr size_t kFrameOffHeaderBytes   = 16;
constexpr size_t kFrameOffHeaderCrc     = 20;
constexpr size_t kFrameOffSeq           = 24;
constexpr size_t kFrameOffPayloadLen    = 32;
constexpr size_t kFrameOffKeyLen        = 40;
constexpr size_t kFrameOffSessionLen    = 44;
constexpr size_t kFrameOffOwnerLen      = 48;
constexpr size_t kFrameOffRightsLen     = 52;
constexpr size_t kFrameOffRefField      = 56;
constexpr size_t kFrameOffRecordCrc     = 60;
constexpr size_t kFrameOffPayloadSha    = 64;
constexpr size_t kFrameOffPayloadCrc    = 96;
constexpr size_t kFrameOffReserved1     = 100;
constexpr size_t kFrameOffReserved2     = 104;
constexpr size_t kFrameHeaderBodyStart  = kFrameHeaderBytes;

bool valid_component_text(const std::string & s) noexcept {
    if (s.empty()) {
        return false;
    }
    for (unsigned char c : s) {
        if (c < 0x21u || c > 0x7eu) {
            return false;
        }
    }
    return true;
}

bool valid_rights(const std::string & rights) noexcept {
    return rights == "public" || rights == "internal" || rights == "restricted";
}

Status make_status(Code code, const std::string & reason) {
    Status s;
    s.code = code;
    s.reason = reason;
    return s;
}

Status validate_key(const Config & cfg, const std::string & key) {
    if (!valid_component_text(key)) {
        return make_status(Code::InvalidArgument, "RED:invalid-key");
    }
    if (key.size() > cfg.max_key_bytes) {
        return make_status(Code::LimitExceeded, "RED:key-too-long");
    }
    return Status{};
}

Status validate_ownership(const Config & cfg, const Ownership & o) {
    if (o.session.empty() || o.owner.empty() || o.rights.empty()) {
        return make_status(Code::InvalidArgument, "RED:invalid-ownership");
    }
    if (!valid_component_text(o.session) || !valid_component_text(o.owner) ||
        !valid_component_text(o.rights)) {
        return make_status(Code::InvalidArgument, "RED:invalid-tag");
    }
    if (o.session.size() > cfg.max_tag_bytes || o.owner.size() > cfg.max_tag_bytes ||
        o.rights.size() > cfg.max_tag_bytes) {
        return make_status(Code::LimitExceeded, "RED:tag-too-long");
    }
    if (!valid_rights(o.rights)) {
        return make_status(Code::AccessDenied, "RED:rights-denied");
    }
    return Status{};
}

Status authorize(const Ownership & access, const Ownership & entry_owner) {
    if (access.session != entry_owner.session) {
        return make_status(Code::AccessDenied, "RED:cross-session");
    }
    if (access.owner != entry_owner.owner) {
        return make_status(Code::AccessDenied, "RED:cross-owner");
    }
    if (access.rights != entry_owner.rights) {
        return make_status(Code::AccessDenied, "RED:rights-denied");
    }
    return Status{};
}

bool valid_kind(ArtifactKind kind) noexcept {
    const uint16_t raw = static_cast<uint16_t>(kind);
    return raw >= 1 && raw <= 4;
}

bool find_bytes(const uint8_t * hay, size_t hay_len, const char * needle, size_t needle_len,
                bool case_insensitive) noexcept {
    if (needle_len == 0 || hay_len < needle_len) {
        return false;
    }
    for (size_t i = 0; i + needle_len <= hay_len; ++i) {
        bool match = true;
        for (size_t j = 0; j < needle_len; ++j) {
            unsigned char a = hay[i + j];
            unsigned char b = static_cast<unsigned char>(needle[j]);
            if (case_insensitive) {
                if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
                if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
            }
            if (a != b) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

bool is_token_char(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == '/' || c == '+';
}

bool is_upper_alnum(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

bool is_alnum_us(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

// Returns "" if no known secret-like shape is found, else a non-secret label.
std::string detect_secret(const uint8_t * data, size_t len) noexcept {
    if (data == nullptr || len == 0) {
        return std::string();
    }
    if (find_bytes(data, len, "PRIVATE KEY-----", 16, false)) {
        return "pem-private-key";
    }
    for (size_t i = 0; i + 4 <= len; ++i) {
        if (data[i] == 'A' && data[i + 1] == 'K' && data[i + 2] == 'I' && data[i + 3] == 'A' &&
            i + 20 <= len) {
            bool ok = true;
            for (size_t j = 4; j < 20; ++j) {
                if (!is_upper_alnum(data[i + j])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                return "aws-access-key";
            }
        }
    }
    static const char * const kPrefixes[] = {
        "ghp_", "gho_", "ghu_", "ghs_", "github_pat_", "xoxb-", "xoxp-", "xoxa-"
    };
    for (const char * prefix : kPrefixes) {
        const size_t plen = std::strlen(prefix);
        for (size_t i = 0; i + plen <= len; ++i) {
            if (std::memcmp(data + i, prefix, plen) != 0) {
                continue;
            }
            const size_t need = (prefix[0] == 'x') ? 10 : 20;
            if (i + plen + need <= len) {
                bool ok = true;
                for (size_t j = i + plen; j < i + plen + need; ++j) {
                    if (!is_alnum_us(data[j])) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    return "provider-token";
                }
            }
        }
    }
    for (size_t i = 0; i + 3 <= len; ++i) {
        if (data[i] == 's' && data[i + 1] == 'k' && data[i + 2] == '-') {
            if (i > 0 && is_alnum_us(data[i - 1])) {
                continue;
            }
            if (i + 3 + 20 <= len) {
                bool ok = true;
                for (size_t j = i + 3; j < i + 3 + 20; ++j) {
                    unsigned char c = data[j];
                    if (!(is_alnum_us(c) || c == '-')) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    return "api-key-token";
                }
            }
        }
    }
    if (find_bytes(data, len, "bearer ", 7, true)) {
        for (size_t i = 0; i + 7 <= len; ++i) {
            if (!find_bytes(data + i, 7, "bearer ", 7, true)) {
                continue;
            }
            const size_t start = i + 7;
            size_t run = 0;
            while (start + run < len && is_token_char(data[start + run])) {
                ++run;
            }
            if (run >= 16) {
                return "bearer-token";
            }
        }
    }
    static const char * const kAssignKeys[] = {
        "password", "passwd", "api_key", "apikey", "secret_key", "access_key",
        "client_secret", "private_key", "auth_token"
    };
    for (const char * key : kAssignKeys) {
        const size_t klen = std::strlen(key);
        for (size_t i = 0; i + klen <= len; ++i) {
            if (!find_bytes(data + i, klen, key, klen, true)) {
                continue;
            }
            size_t p = i + klen;
            while (p < len && (data[p] == ' ' || data[p] == '\t')) {
                ++p;
            }
            if (p >= len || (data[p] != '=' && data[p] != ':')) {
                continue;
            }
            ++p;
            while (p < len && (data[p] == ' ' || data[p] == '\t')) {
                ++p;
            }
            const uint8_t quote = (p < len && (data[p] == '"' || data[p] == '\'')) ? data[p] : 0;
            if (quote != 0) {
                ++p;
            }
            size_t run = 0;
            while (p + run < len) {
                unsigned char c = data[p + run];
                if (c <= 0x20u || c == '"' || c == '\'' || c == ';' || c == ',' || c == '}') {
                    break;
                }
                ++run;
            }
            if (run >= 8) {
                return "credential-assignment";
            }
        }
    }
    return std::string();
}

std::string detect_secret_in_fields(const std::string & key, const Ownership & own,
                                    const uint8_t * payload, size_t payload_len) {
    auto scan_str = [](const std::string & s) -> std::string {
        return detect_secret(reinterpret_cast<const uint8_t *>(s.data()), s.size());
    };
    std::string hit = scan_str(key);
    if (!hit.empty()) return hit;
    hit = scan_str(own.session);
    if (!hit.empty()) return hit;
    hit = scan_str(own.owner);
    if (!hit.empty()) return hit;
    hit = scan_str(own.rights);
    if (!hit.empty()) return hit;
    return detect_secret(payload, payload_len);
}

std::vector<uint8_t> encode_record(RecordType type, ArtifactKind kind, uint64_t seq,
                                   int32_t ref_field, const Ownership & own,
                                   const std::string & key, const uint8_t * payload,
                                   size_t payload_len) {
    const uint64_t meta_len = static_cast<uint64_t>(key.size()) +
                              static_cast<uint64_t>(own.session.size()) +
                              static_cast<uint64_t>(own.owner.size()) +
                              static_cast<uint64_t>(own.rights.size());
    const size_t body_len = static_cast<size_t>(meta_len) + (payload_len > 0 ? payload_len : 0);
    const size_t total = kFrameHeaderBytes + body_len;
    std::vector<uint8_t> out(total, 0);
    std::memcpy(out.data() + kFrameOffMagic, kJournalMagic, 8);
    put_u16(out.data() + kFrameOffVersion, kFormatVersion);
    put_u16(out.data() + kFrameOffRecordType, static_cast<uint16_t>(type));
    put_u16(out.data() + kFrameOffKind,
            static_cast<uint16_t>(type == RecordType::Put ? static_cast<uint16_t>(kind) : 0));
    put_u16(out.data() + kFrameOffFlags, 0);
    put_u32(out.data() + kFrameOffHeaderBytes, static_cast<uint32_t>(kFrameHeaderBytes));
    put_u32(out.data() + kFrameOffHeaderCrc, 0);
    put_u64(out.data() + kFrameOffSeq, seq);
    put_u64(out.data() + kFrameOffPayloadLen, static_cast<uint64_t>(payload_len));
    put_u32(out.data() + kFrameOffKeyLen, static_cast<uint32_t>(key.size()));
    put_u32(out.data() + kFrameOffSessionLen, static_cast<uint32_t>(own.session.size()));
    put_u32(out.data() + kFrameOffOwnerLen, static_cast<uint32_t>(own.owner.size()));
    put_u32(out.data() + kFrameOffRightsLen, static_cast<uint32_t>(own.rights.size()));
    put_i32(out.data() + kFrameOffRefField, ref_field);
    put_u32(out.data() + kFrameOffRecordCrc, 0);
    Digest payload_sha = sha256(payload, payload_len);
    put_digest(out.data() + kFrameOffPayloadSha, payload_sha);
    put_u32(out.data() + kFrameOffPayloadCrc,
            payload_len > 0 ? crc32_ieee(payload, payload_len) : 0u);
    put_u32(out.data() + kFrameOffReserved1, 0);
    // reserved2 already zero.
    uint32_t hcrc = crc32_ieee(out.data(), kFrameHeaderBytes);
    put_u32(out.data() + kFrameOffHeaderCrc, hcrc);
    size_t pos = kFrameHeaderBytes;
    std::memcpy(out.data() + pos, key.data(), key.size());
    pos += key.size();
    std::memcpy(out.data() + pos, own.session.data(), own.session.size());
    pos += own.session.size();
    std::memcpy(out.data() + pos, own.owner.data(), own.owner.size());
    pos += own.owner.size();
    std::memcpy(out.data() + pos, own.rights.data(), own.rights.size());
    pos += own.rights.size();
    if (payload_len > 0) {
        std::memcpy(out.data() + pos, payload, payload_len);
        pos += payload_len;
    }
    uint32_t st = 0xFFFFFFFFu;
    st = crc32_update_raw(st, out.data(), kFrameHeaderBytes);
    st = crc32_update_raw(st, out.data() + kFrameHeaderBytes, body_len);
    uint32_t rcrc = st ^ 0xFFFFFFFFu;
    put_u32(out.data() + kFrameOffRecordCrc, rcrc);
    return out;
}

struct DecodedFrame {
    RecordType  type = RecordType::Put;
    ArtifactKind kind = ArtifactKind::Artifact;
    uint64_t    seq = 0;
    int32_t     ref_field = 0;
    Ownership   ownership;
    std::string key;
    const uint8_t * payload = nullptr;
    size_t      payload_len = 0;
    uint64_t    total_bytes = 0;
    uint32_t    payload_crc32 = 0;
    Digest      payload_sha256{};
};

enum class DecodeNeed {
    Ok,
    Torn,
    Corrupt,
};

struct DecodeOutcome {
    DecodeNeed  need = DecodeNeed::Ok;
    Code        code = Code::Ok;
    std::string reason;
    DecodedFrame frame;
};

DecodeOutcome decode_frame(const Config & cfg, const uint8_t * data, size_t remaining) {
    DecodeOutcome out;
    if (remaining < kFrameHeaderBytes) {
        out.need = DecodeNeed::Torn;
        out.reason = "NODATA:torn-tail";
        return out;
    }
    if (std::memcmp(data, kJournalMagic, 8) != 0) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:bad-magic";
        return out;
    }
    if (get_u16(data + kFrameOffVersion) != kFormatVersion) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:unsupported-version";
        return out;
    }
    if (get_u32(data + kFrameOffHeaderBytes) != kFrameHeaderBytes) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:invalid-frame";
        return out;
    }
    if (get_u16(data + kFrameOffFlags) != 0 ||
        get_u32(data + kFrameOffReserved1) != 0) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:invalid-frame";
        return out;
    }
    for (size_t i = 0; i < 24; ++i) {
        if (data[kFrameOffReserved2 + i] != 0) {
            out.need = DecodeNeed::Corrupt;
            out.code = Code::CorruptFrame;
            out.reason = "RED:invalid-frame";
            return out;
        }
    }
    {
        uint8_t hdr[kFrameHeaderBytes];
        std::memcpy(hdr, data, kFrameHeaderBytes);
        const uint32_t stored_hcrc = get_u32(hdr + kFrameOffHeaderCrc);
        put_u32(hdr + kFrameOffHeaderCrc, 0);
        put_u32(hdr + kFrameOffRecordCrc, 0);
        if (crc32_ieee(hdr, kFrameHeaderBytes) != stored_hcrc) {
            out.need = DecodeNeed::Corrupt;
            out.code = Code::CorruptFrame;
            out.reason = "RED:header-checksum-mismatch";
            return out;
        }
    }
    const uint16_t type_raw = get_u16(data + kFrameOffRecordType);
    if (type_raw < 1 || type_raw > 4) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:invalid-frame";
        return out;
    }
    const RecordType type = static_cast<RecordType>(type_raw);
    const uint16_t kind_raw = get_u16(data + kFrameOffKind);
    if (type == RecordType::Put) {
        if (kind_raw < 1 || kind_raw > 4) {
            out.need = DecodeNeed::Corrupt;
            out.code = Code::CorruptFrame;
            out.reason = "RED:invalid-frame";
            return out;
        }
    } else if (kind_raw != 0) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:invalid-frame";
        return out;
    }
    const int32_t ref_field = get_i32(data + kFrameOffRefField);
    if (type == RecordType::Put) {
        if (ref_field < 1) {
            out.need = DecodeNeed::Corrupt;
            out.code = Code::CorruptFrame;
            out.reason = "RED:invalid-frame";
            return out;
        }
    } else if (type == RecordType::Tombstone) {
        if (ref_field != 0) {
            out.need = DecodeNeed::Corrupt;
            out.code = Code::CorruptFrame;
            out.reason = "RED:invalid-frame";
            return out;
        }
    } else if (type == RecordType::Retain) {
        if (ref_field <= 0) {
            out.need = DecodeNeed::Corrupt;
            out.code = Code::CorruptFrame;
            out.reason = "RED:invalid-frame";
            return out;
        }
    } else { // Release
        if (ref_field >= 0 || ref_field == std::numeric_limits<int32_t>::min()) {
            out.need = DecodeNeed::Corrupt;
            out.code = Code::CorruptFrame;
            out.reason = "RED:invalid-frame";
            return out;
        }
    }
    const uint64_t seq = get_u64(data + kFrameOffSeq);
    const uint64_t payload_len = get_u64(data + kFrameOffPayloadLen);
    const uint32_t key_len = get_u32(data + kFrameOffKeyLen);
    const uint32_t session_len = get_u32(data + kFrameOffSessionLen);
    const uint32_t owner_len = get_u32(data + kFrameOffOwnerLen);
    const uint32_t rights_len = get_u32(data + kFrameOffRightsLen);
    if (seq == 0 || key_len == 0 || key_len > cfg.max_key_bytes ||
        session_len == 0 || session_len > cfg.max_tag_bytes ||
        owner_len == 0 || owner_len > cfg.max_tag_bytes ||
        rights_len == 0 || rights_len > cfg.max_tag_bytes) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:invalid-frame";
        return out;
    }
    if (type != RecordType::Put && payload_len != 0) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:invalid-frame";
        return out;
    }
    if (payload_len > cfg.max_payload_bytes) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:frame-too-large";
        return out;
    }
    uint64_t total = static_cast<uint64_t>(kFrameHeaderBytes);
    const uint64_t check = total + key_len + session_len + owner_len + rights_len + payload_len;
    if (check < total || check > cfg.max_file_bytes ||
        check > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:frame-too-large";
        return out;
    }
    total = check;
    if (static_cast<uint64_t>(remaining) < total) {
        out.need = DecodeNeed::Torn;
        out.reason = "NODATA:torn-tail";
        return out;
    }
    const size_t body_len = static_cast<size_t>(total - kFrameHeaderBytes);
    uint8_t hdr[kFrameHeaderBytes];
    std::memcpy(hdr, data, kFrameHeaderBytes);
    put_u32(hdr + kFrameOffRecordCrc, 0);
    uint32_t st = 0xFFFFFFFFu;
    st = crc32_update_raw(st, hdr, kFrameHeaderBytes);
    st = crc32_update_raw(st, data + kFrameHeaderBytes, body_len);
    const uint32_t computed_rcrc = st ^ 0xFFFFFFFFu;
    if (computed_rcrc != get_u32(data + kFrameOffRecordCrc)) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:checksum-mismatch";
        return out;
    }
    const uint8_t * body = data + kFrameHeaderBytes;
    const uint8_t * payload = body + key_len + session_len + owner_len + rights_len;
    const uint32_t stored_pcrc = get_u32(data + kFrameOffPayloadCrc);
    const uint32_t computed_pcrc = payload_len > 0
        ? crc32_ieee(payload, static_cast<size_t>(payload_len)) : 0u;
    if (computed_pcrc != stored_pcrc) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:checksum-mismatch";
        return out;
    }
    const Digest stored_sha = get_digest(data + kFrameOffPayloadSha);
    const Digest computed_sha = sha256(payload_len > 0 ? payload : nullptr,
                                       static_cast<size_t>(payload_len));
    if (!digest_eq(stored_sha, computed_sha)) {
        out.need = DecodeNeed::Corrupt;
        out.code = Code::CorruptFrame;
        out.reason = "RED:sha-mismatch";
        return out;
    }
    out.need = DecodeNeed::Ok;
    out.frame.type = type;
    out.frame.kind = static_cast<ArtifactKind>(kind_raw);
    out.frame.seq = seq;
    out.frame.ref_field = ref_field;
    out.frame.key.assign(reinterpret_cast<const char *>(body), key_len);
    size_t pos = key_len;
    out.frame.ownership.session.assign(reinterpret_cast<const char *>(body + pos), session_len);
    pos += session_len;
    out.frame.ownership.owner.assign(reinterpret_cast<const char *>(body + pos), owner_len);
    pos += owner_len;
    out.frame.ownership.rights.assign(reinterpret_cast<const char *>(body + pos), rights_len);
    out.frame.payload = payload_len > 0 ? payload : nullptr;
    out.frame.payload_len = static_cast<size_t>(payload_len);
    out.frame.total_bytes = total;
    out.frame.payload_crc32 = stored_pcrc;
    out.frame.payload_sha256 = stored_sha;
    return out;
}

struct Entry {
    Ownership    ownership;
    ArtifactKind kind = ArtifactKind::Artifact;
    uint32_t     refs = 0;
    uint64_t     seq = 0;
    uint64_t     offset = 0;
    uint64_t     frame_bytes = 0;
    uint64_t     payload_bytes = 0;
    uint32_t     payload_crc32 = 0;
    Digest       payload_sha256{};
};

EntryInfo to_info(const std::string & key, const Entry & e) {
    EntryInfo info;
    info.key = key;
    info.ownership = e.ownership;
    info.kind = e.kind;
    info.refs = e.refs;
    info.seq = e.seq;
    info.offset = e.offset;
    info.frame_bytes = e.frame_bytes;
    info.payload_bytes = e.payload_bytes;
    info.payload_crc32 = e.payload_crc32;
    info.payload_sha256 = e.payload_sha256;
    return info;
}

Digest compute_state_digest(const std::map<std::string, Entry> & entries) {
    Sha256Ctx ctx;
    static const uint8_t magic[8] = {'C', 'K', 'V', 'S', 'T', 'A', 'T', 'E'};
    ctx.update(magic, sizeof(magic));
    sha_update_u32(ctx, kFormatVersion);
    sha_update_u32(ctx, static_cast<uint32_t>(entries.size()));
    for (const auto & kv : entries) {
        const std::string & key = kv.first;
        const Entry & e = kv.second;
        sha_update_u32(ctx, static_cast<uint32_t>(key.size()));
        sha_update_str(ctx, key);
        sha_update_u32(ctx, static_cast<uint32_t>(e.ownership.session.size()));
        sha_update_str(ctx, e.ownership.session);
        sha_update_u32(ctx, static_cast<uint32_t>(e.ownership.owner.size()));
        sha_update_str(ctx, e.ownership.owner);
        sha_update_u32(ctx, static_cast<uint32_t>(e.ownership.rights.size()));
        sha_update_str(ctx, e.ownership.rights);
        sha_update_u16(ctx, static_cast<uint16_t>(e.kind));
        sha_update_u16(ctx, 0);
        sha_update_u32(ctx, e.refs);
        sha_update_u64(ctx, e.payload_bytes);
        sha_update_u32(ctx, e.payload_crc32);
        ctx.update(e.payload_sha256.data(), e.payload_sha256.size());
    }
    return ctx.finish();
}

struct IndexSnapshot {
    std::vector<uint8_t> bytes;
    Digest state_digest{};
    uint32_t entry_count = 0;
};

IndexSnapshot build_index_snapshot(const std::map<std::string, Entry> & entries,
                                   uint64_t journal_bytes, uint64_t frame_count,
                                   uint64_t last_seq) {
    IndexSnapshot snap;
    snap.entry_count = static_cast<uint32_t>(entries.size());
    snap.state_digest = compute_state_digest(entries);
    std::vector<uint8_t> body;
    {
        // Reserve a deterministic upper bound estimate.
        size_t estimate = entries.size() * (64u + 32u);
        for (const auto & kv : entries) {
            estimate += kv.first.size() + kv.second.ownership.session.size() +
                        kv.second.ownership.owner.size() + kv.second.ownership.rights.size();
        }
        body.reserve(estimate);
    }
    auto append_u16 = [&body](uint16_t v) {
        uint8_t b[2];
        put_u16(b, v);
        body.insert(body.end(), b, b + 2);
    };
    auto append_u32 = [&body](uint32_t v) {
        uint8_t b[4];
        put_u32(b, v);
        body.insert(body.end(), b, b + 4);
    };
    auto append_u64 = [&body](uint64_t v) {
        uint8_t b[8];
        put_u64(b, v);
        body.insert(body.end(), b, b + 8);
    };
    auto append_str = [&body](const std::string & s) {
        body.insert(body.end(), reinterpret_cast<const uint8_t *>(s.data()),
                    reinterpret_cast<const uint8_t *>(s.data()) + s.size());
    };
    for (const auto & kv : entries) {
        const std::string & key = kv.first;
        const Entry & e = kv.second;
        append_u32(static_cast<uint32_t>(key.size()));
        append_u32(static_cast<uint32_t>(e.ownership.session.size()));
        append_u32(static_cast<uint32_t>(e.ownership.owner.size()));
        append_u32(static_cast<uint32_t>(e.ownership.rights.size()));
        append_u16(static_cast<uint16_t>(e.kind));
        append_u16(0);
        append_u32(e.refs);
        append_u64(e.payload_bytes);
        append_u64(e.frame_bytes);
        append_u64(e.seq);
        append_u64(e.offset);
        append_u32(e.payload_crc32);
        append_u32(0);
        body.insert(body.end(), e.payload_sha256.begin(), e.payload_sha256.end());
        body.insert(body.end(), key.begin(), key.end());
        append_str(e.ownership.session);
        append_str(e.ownership.owner);
        append_str(e.ownership.rights);
    }
    snap.bytes.assign(kIndexHeaderBytes, 0);
    std::memcpy(snap.bytes.data(), kIndexMagic, 8);
    put_u16(snap.bytes.data() + 8, kFormatVersion);
    put_u16(snap.bytes.data() + 10, 0);
    put_u32(snap.bytes.data() + 12, static_cast<uint32_t>(kIndexHeaderBytes));
    put_u32(snap.bytes.data() + 16, snap.entry_count);
    put_u32(snap.bytes.data() + 20, 0);
    put_u64(snap.bytes.data() + 24, static_cast<uint64_t>(body.size()));
    put_u64(snap.bytes.data() + 32, journal_bytes);
    put_u64(snap.bytes.data() + 40, frame_count);
    put_u64(snap.bytes.data() + 48, last_seq);
    put_u32(snap.bytes.data() + 56, crc32_ieee(body.data(), body.size()));
    put_u32(snap.bytes.data() + 60, 0);
    Digest body_sha = sha256(body.data(), body.size());
    put_digest(snap.bytes.data() + 64, body_sha);
    put_digest(snap.bytes.data() + 96, snap.state_digest);
    uint32_t hcrc = crc32_ieee(snap.bytes.data(), kIndexHeaderBytes);
    put_u32(snap.bytes.data() + 20, hcrc);
    snap.bytes.insert(snap.bytes.end(), body.begin(), body.end());
    return snap;
}

// Returns "" if structurally valid, else RED reason.
std::string validate_index_header_and_body(const std::vector<uint8_t> & data) {
    if (data.size() < kIndexHeaderBytes) {
        return "RED:index-corrupt";
    }
    if (std::memcmp(data.data(), kIndexMagic, 8) != 0 ||
        get_u16(data.data() + 8) != kFormatVersion ||
        get_u16(data.data() + 10) != 0 ||
        get_u32(data.data() + 12) != kIndexHeaderBytes ||
        get_u32(data.data() + 60) != 0) {
        return "RED:index-corrupt";
    }
    {
        uint8_t hdr[kIndexHeaderBytes];
        std::memcpy(hdr, data.data(), kIndexHeaderBytes);
        const uint32_t stored = get_u32(hdr + 20);
        put_u32(hdr + 20, 0);
        if (crc32_ieee(hdr, kIndexHeaderBytes) != stored) {
            return "RED:index-corrupt";
        }
    }
    const uint64_t body_len = get_u64(data.data() + 24);
    if (body_len != static_cast<uint64_t>(data.size() - kIndexHeaderBytes)) {
        return "RED:index-corrupt";
    }
    const uint8_t * body = data.data() + kIndexHeaderBytes;
    if (crc32_ieee(body, static_cast<size_t>(body_len)) != get_u32(data.data() + 56)) {
        return "RED:index-corrupt";
    }
    const Digest stored_sha = get_digest(data.data() + 64);
    if (!digest_eq(stored_sha, sha256(body, static_cast<size_t>(body_len)))) {
        return "RED:index-corrupt";
    }
    return std::string();
}

struct ReplayedState {
    std::map<std::string, Entry> entries;
    std::map<std::string, uint64_t> session_live_bytes;
    uint64_t journal_bytes = 0;
    uint64_t frame_count = 0;
    uint64_t last_seq = 0;
    uint64_t live_bytes = 0;
    uint64_t tombstones = 0;
};

void subtract_live(ReplayedState & st, const std::string & key, const Entry & e) {
    (void)key;
    st.live_bytes = (st.live_bytes >= e.frame_bytes) ? (st.live_bytes - e.frame_bytes) : 0;
    auto it = st.session_live_bytes.find(e.ownership.session);
    if (it != st.session_live_bytes.end()) {
        it->second = (it->second >= e.frame_bytes) ? (it->second - e.frame_bytes) : 0;
    }
}

bool replay_journal(const Config & cfg, const std::vector<uint8_t> & data,
                    ReplayedState & st, RecoveryReport & rep, Status & fail) {
    st = ReplayedState{};
    rep.torn_tail_discarded = false;
    rep.torn_tail_bytes = 0;
    rep.valid_prefix_bytes = 0;
    rep.frames_replayed = 0;
    rep.corrupt_offset = 0;
    rep.tail_reason = "OK";
    rep.corruption_reason.clear();

    size_t offset = 0;
    while (offset < data.size()) {
        const size_t remaining = data.size() - offset;
        DecodeOutcome dec = decode_frame(cfg, data.data() + offset, remaining);
        if (dec.need == DecodeNeed::Torn) {
            rep.torn_tail_discarded = true;
            rep.torn_tail_bytes = static_cast<uint64_t>(remaining);
            rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
            rep.frames_replayed = st.frame_count;
            rep.tail_reason = "NODATA:torn-tail";
            st.journal_bytes = static_cast<uint64_t>(offset);
            break;
        }
        if (dec.need == DecodeNeed::Corrupt) {
            rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
            rep.corrupt_offset = static_cast<uint64_t>(offset);
            rep.frames_replayed = st.frame_count;
            rep.corruption_reason = dec.reason;
            rep.tail_reason = "OK";
            fail = make_status(dec.code, dec.reason);
            return false;
        }
        const DecodedFrame & f = dec.frame;
        if (f.seq != st.last_seq + 1) {
            rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
            rep.corrupt_offset = static_cast<uint64_t>(offset);
            rep.frames_replayed = st.frame_count;
            rep.corruption_reason = "RED:sequence-gap";
            fail = make_status(Code::CorruptFrame, "RED:sequence-gap");
            return false;
        }
        Status ks = validate_key(cfg, f.key);
        Status os = validate_ownership(cfg, f.ownership);
        const char * sem_reason = nullptr;
        if (!ks.ok()) {
            sem_reason = ks.reason.c_str();
        } else if (!os.ok()) {
            sem_reason = os.reason.c_str();
        }
        if (sem_reason != nullptr) {
            rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
            rep.corrupt_offset = static_cast<uint64_t>(offset);
            rep.frames_replayed = st.frame_count;
            rep.corruption_reason = sem_reason;
            fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
            return false;
        }
        if (cfg.reject_secrets) {
            std::string hit = detect_secret_in_fields(f.key, f.ownership, f.payload, f.payload_len);
            if (!hit.empty()) {
                rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                rep.corrupt_offset = static_cast<uint64_t>(offset);
                rep.frames_replayed = st.frame_count;
                rep.corruption_reason = "RED:secret-detected:" + hit;
                fail = make_status(Code::SecretDetected, rep.corruption_reason);
                return false;
            }
        }
        if (f.type == RecordType::Put) {
            auto it = st.entries.find(f.key);
            if (it != st.entries.end()) {
                if (it->second.ownership != f.ownership) {
                    rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                    rep.corrupt_offset = static_cast<uint64_t>(offset);
                    rep.frames_replayed = st.frame_count;
                    rep.corruption_reason = "RED:journal-inconsistent";
                    fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
                    return false;
                }
                subtract_live(st, f.key, it->second);
                st.entries.erase(it);
            }
            if (!valid_kind(f.kind)) {
                rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                rep.corrupt_offset = static_cast<uint64_t>(offset);
                rep.frames_replayed = st.frame_count;
                rep.corruption_reason = "RED:journal-inconsistent";
                fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
                return false;
            }
            Entry e;
            e.ownership = f.ownership;
            e.kind = f.kind;
            e.refs = static_cast<uint32_t>(f.ref_field);
            e.seq = f.seq;
            e.offset = static_cast<uint64_t>(offset);
            e.frame_bytes = f.total_bytes;
            e.payload_bytes = static_cast<uint64_t>(f.payload_len);
            e.payload_crc32 = f.payload_crc32;
            e.payload_sha256 = f.payload_sha256;
            st.live_bytes += e.frame_bytes;
            st.session_live_bytes[e.ownership.session] += e.frame_bytes;
            if (e.refs > cfg.max_retained_refs) {
                rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                rep.corrupt_offset = static_cast<uint64_t>(offset);
                rep.frames_replayed = st.frame_count;
                rep.corruption_reason = "RED:journal-inconsistent";
                fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
                return false;
            }
            st.entries[f.key] = e;
        } else if (f.type == RecordType::Tombstone) {
            auto it = st.entries.find(f.key);
            if (it == st.entries.end() || it->second.ownership != f.ownership) {
                rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                rep.corrupt_offset = static_cast<uint64_t>(offset);
                rep.frames_replayed = st.frame_count;
                rep.corruption_reason = "RED:journal-inconsistent";
                fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
                return false;
            }
            subtract_live(st, f.key, it->second);
            st.entries.erase(it);
            ++st.tombstones;
        } else if (f.type == RecordType::Retain || f.type == RecordType::Release) {
            auto it = st.entries.find(f.key);
            if (it == st.entries.end() || it->second.ownership != f.ownership) {
                rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                rep.corrupt_offset = static_cast<uint64_t>(offset);
                rep.frames_replayed = st.frame_count;
                rep.corruption_reason = "RED:journal-inconsistent";
                fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
                return false;
            }
            if (f.type == RecordType::Retain) {
                const uint64_t delta = static_cast<uint64_t>(f.ref_field);
                if (static_cast<uint64_t>(it->second.refs) + delta > cfg.max_retained_refs) {
                    rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                    rep.corrupt_offset = static_cast<uint64_t>(offset);
                    rep.frames_replayed = st.frame_count;
                    rep.corruption_reason = "RED:journal-inconsistent";
                    fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
                    return false;
                }
                it->second.refs = static_cast<uint32_t>(it->second.refs + delta);
            } else {
                const uint64_t delta = static_cast<uint64_t>(-static_cast<int64_t>(f.ref_field));
                if (delta > it->second.refs) {
                    rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
                    rep.corrupt_offset = static_cast<uint64_t>(offset);
                    rep.frames_replayed = st.frame_count;
                    rep.corruption_reason = "RED:journal-inconsistent";
                    fail = make_status(Code::InconsistentJournal, rep.corruption_reason);
                    return false;
                }
                it->second.refs = static_cast<uint32_t>(it->second.refs - delta);
            }
        }
        st.last_seq = f.seq;
        st.frame_count = f.seq;
        st.journal_bytes = static_cast<uint64_t>(offset) + f.total_bytes;
        offset += static_cast<size_t>(f.total_bytes);
        rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
        rep.frames_replayed = st.frame_count;
    }
    if (!rep.torn_tail_discarded) {
        rep.valid_prefix_bytes = static_cast<uint64_t>(offset);
        rep.frames_replayed = st.frame_count;
        st.journal_bytes = static_cast<uint64_t>(offset);
    }
    if (st.entries.size() > cfg.max_blocks) {
        rep.corruption_reason = "RED:max-blocks-exceeded";
        fail = make_status(Code::LimitExceeded, rep.corruption_reason);
        return false;
    }
    if (st.live_bytes > cfg.quota_bytes) {
        rep.corruption_reason = "RED:quota-exceeded";
        fail = make_status(Code::QuotaExceeded, rep.corruption_reason);
        return false;
    }
    if (cfg.session_quota_bytes > 0) {
        for (const auto & kv : st.session_live_bytes) {
            if (kv.second > cfg.session_quota_bytes) {
                rep.corruption_reason = "RED:session-quota-exceeded";
                fail = make_status(Code::QuotaExceeded, rep.corruption_reason);
                return false;
            }
        }
    }
    return true;
}

Status validate_config(const Config & cfg) {
    if (cfg.root_dir.empty() || cfg.root_dir.size() > 1024 ||
        cfg.root_dir.find('\0') != std::string::npos) {
        return make_status(Code::InvalidConfig, "RED:invalid-config");
    }
    if (cfg.max_file_bytes < kFrameHeaderBytes || cfg.max_file_bytes > kMaxFileBytesHard ||
        cfg.max_payload_bytes == 0 || cfg.max_payload_bytes > kMaxPayloadBytesHard ||
        cfg.max_payload_bytes > cfg.max_file_bytes ||
        cfg.quota_bytes == 0 || cfg.quota_bytes > kMaxFileBytesHard ||
        cfg.max_blocks == 0 || cfg.max_blocks > kMaxBlocksHard ||
        cfg.max_key_bytes == 0 || cfg.max_key_bytes > kMaxKeyBytesHard ||
        cfg.max_tag_bytes == 0 || cfg.max_tag_bytes > kMaxTagBytesHard ||
        cfg.max_retained_refs == 0 || cfg.max_retained_refs > 2147483647u) {
        return make_status(Code::InvalidConfig, "RED:invalid-config");
    }
    return Status{};
}

std::string normalize_root(std::string root) {
    while (root.size() > 1 && root.back() == '/') {
        root.pop_back();
    }
    return root;
}

std::string join_root(const std::string & root, const std::string & name) {
    if (root == "/") {
        return "/" + name;
    }
    return root + "/" + name;
}

} // namespace

// -----------------------------------------------------------------------------
// KvCacheStore::Impl
// -----------------------------------------------------------------------------

struct KvCacheStore::Impl {
    Config cfg;
    OpenOptions opts;
    std::unique_ptr<FileIo> owned_io;
    FileIo * io = nullptr;
    std::string root;
    std::string journal_path;
    std::string index_path;

    bool opened = false;
    bool closed = false;
    bool poisoned = false;
    bool index_dirty = false;

    uint64_t journal_bytes = 0;
    uint64_t frame_count = 0;
    uint64_t last_seq = 0;
    uint64_t live_bytes = 0;
    uint64_t tombstones_seen = 0;

    std::map<std::string, Entry> entries;
    std::map<std::string, uint64_t> session_live_bytes;
    RecoveryReport recovery;
    std::string last_io_detail;

    std::string state_digest_hex() const {
        return digest_hex(compute_state_digest(entries));
    }

    IndexSnapshot snapshot() const {
        return build_index_snapshot(entries, journal_bytes, frame_count, last_seq);
    }

    std::string index_digest_hex() const {
        IndexSnapshot snap = snapshot();
        return digest_hex(sha256(snap.bytes.data(), snap.bytes.size()));
    }

    Status check_usable() const {
        if (poisoned) {
            return make_status(Code::Poisoned, "RED:poisoned");
        }
        if (closed || !opened) {
            return make_status(Code::Closed, "RED:closed");
        }
        return Status{};
    }

    Status persist_index_now() {
        IndexSnapshot snap = snapshot();
        std::string err;
        if (!io->write_file_atomic(index_path, snap.bytes.data(), snap.bytes.size(), err)) {
            index_dirty = true;
            last_io_detail = err;
            return make_status(Code::IoError, "RED:io-error");
        }
        index_dirty = false;
        return Status{};
    }

    void persist_index_best_effort() {
        if (!cfg.persist_index) {
            index_dirty = true;
            return;
        }
        (void)persist_index_now();
    }

    Status append_frame(const std::vector<uint8_t> & frame, uint64_t & offset_out) {
        if (frame.size() > cfg.max_file_bytes ||
            journal_bytes > cfg.max_file_bytes - frame.size()) {
            return make_status(Code::LimitExceeded, "RED:file-size-limit");
        }
        const uint64_t prior = journal_bytes;
        std::string err;
        const SyncMode sync = cfg.fsync_on_append ? SyncMode::Full : SyncMode::None;
        if (!io->append_file(journal_path, frame.data(), frame.size(), sync, err)) {
            last_io_detail = err;
            // Roll back any partial torn append so the live journal stays clean.
            std::string terr;
            if (!io->truncate_file(journal_path, prior, terr)) {
                poisoned = true;
                last_io_detail += "; rollback-failed: " + terr;
            }
            return make_status(Code::IoError, "RED:io-error");
        }
        offset_out = prior;
        journal_bytes = prior + static_cast<uint64_t>(frame.size());
        return Status{};
    }

    Status verify_entry_frame(const Entry & e, const std::string & key,
                              std::vector<uint8_t> & frame_buf) {
        if (e.frame_bytes > cfg.max_file_bytes) {
            return make_status(Code::CorruptFrame, "RED:frame-too-large");
        }
        std::string err;
        if (!io->read_file_range(journal_path, e.offset, e.frame_bytes, frame_buf, err)) {
            last_io_detail = err;
            if (err == "short-read" || err == "range-overflow") {
                return make_status(Code::CorruptFrame, "RED:truncated-frame");
            }
            return make_status(Code::IoError, "RED:io-error");
        }
        DecodeOutcome dec = decode_frame(cfg, frame_buf.data(), frame_buf.size());
        if (dec.need != DecodeNeed::Ok) {
            if (dec.need == DecodeNeed::Torn) {
                return make_status(Code::CorruptFrame, "RED:truncated-frame");
            }
            return make_status(dec.code, dec.reason);
        }
        const DecodedFrame & f = dec.frame;
        if (f.type != RecordType::Put || f.seq != e.seq || f.key != key ||
            f.ownership != e.ownership || f.kind != e.kind ||
            f.payload_len != e.payload_bytes || f.payload_crc32 != e.payload_crc32 ||
            !digest_eq(f.payload_sha256, e.payload_sha256) ||
            f.total_bytes != e.frame_bytes) {
            return make_status(Code::CorruptFrame, "RED:tamper-entry-mismatch");
        }
        return Status{};
    }
};

// -----------------------------------------------------------------------------
// Lifecycle
// -----------------------------------------------------------------------------

KvCacheStore::KvCacheStore() : impl_(new Impl()) {}

KvCacheStore::~KvCacheStore() {
    if (impl_) {
        (void)close();
    }
}

OpenResult KvCacheStore::open(const Config & cfg, const OpenOptions & opts, FileIo * io) {
    OpenResult result;
    RecoveryReport report;
    Status cfg_status = validate_config(cfg);
    if (!cfg_status.ok()) {
        result.status = cfg_status;
        result.recovery = report;
        return result;
    }
    std::unique_ptr<Impl> impl(new Impl());
    impl->cfg = cfg;
    impl->cfg.root_dir = normalize_root(cfg.root_dir);
    impl->opts = opts;
    if (io == nullptr) {
        impl->owned_io.reset(new PosixFileIo());
        impl->io = impl->owned_io.get();
    } else {
        impl->io = io;
    }
    impl->root = impl->cfg.root_dir;
    impl->journal_path = join_root(impl->root, kJournalFileName);
    impl->index_path = join_root(impl->root, kIndexFileName);

    std::string err;
    if (!impl->io->make_dir(impl->root, err)) {
        report.detail = err;
        result.status = make_status(Code::IoError, "RED:io-error");
        result.recovery = report;
        return result;
    }

    bool journal_exists = false;
    if (!impl->io->exists(impl->journal_path, journal_exists, err)) {
        report.detail = err;
        result.status = make_status(Code::IoError, "RED:io-error");
        result.recovery = report;
        return result;
    }
    std::vector<uint8_t> journal_data;
    if (journal_exists) {
        uint64_t jsize = 0;
        if (!impl->io->file_size(impl->journal_path, jsize, err)) {
            report.detail = err;
            result.status = make_status(Code::IoError, "RED:io-error");
            result.recovery = report;
            return result;
        }
        if (jsize > cfg.max_file_bytes) {
            report.detail = "journal exceeds max_file_bytes";
            result.status = make_status(Code::LimitExceeded, "RED:file-size-limit");
            result.recovery = report;
            return result;
        }
        if (!impl->io->read_file(impl->journal_path, cfg.max_file_bytes, journal_data, err)) {
            report.detail = err;
            result.status = (err == "file-too-large")
                ? make_status(Code::LimitExceeded, "RED:file-size-limit")
                : make_status(Code::IoError, "RED:io-error");
            result.recovery = report;
            return result;
        }
    }

    ReplayedState state;
    Status replay_fail;
    if (!replay_journal(impl->cfg, journal_data, state, report, replay_fail)) {
        result.status = replay_fail;
        result.recovery = report;
        return result;
    }
    if (report.torn_tail_discarded) {
        if (!opts.repair_torn_tail) {
            report.corruption_reason = "NODATA:torn-tail";
            result.status = make_status(Code::TornTail, "NODATA:torn-tail");
            result.recovery = report;
            return result;
        }
        if (!impl->io->truncate_file(impl->journal_path, report.valid_prefix_bytes, err)) {
            report.detail = err;
            result.status = make_status(Code::IoError, "RED:io-error");
            result.recovery = report;
            return result;
        }
        report.detail = "repaired torn tail by truncating to valid prefix";
    }

    if (!journal_exists) {
        if (!impl->io->write_file_atomic(impl->journal_path, nullptr, 0, err)) {
            report.detail = err;
            result.status = make_status(Code::IoError, "RED:io-error");
            result.recovery = report;
            return result;
        }
    }

    impl->entries = std::move(state.entries);
    impl->session_live_bytes = std::move(state.session_live_bytes);
    impl->journal_bytes = report.valid_prefix_bytes;
    impl->frame_count = state.frame_count;
    impl->last_seq = state.last_seq;
    impl->live_bytes = state.live_bytes;
    impl->tombstones_seen = state.tombstones;
    impl->recovery = report;

    const IndexSnapshot expected = impl->snapshot();
    bool index_exists = false;
    if (!impl->io->exists(impl->index_path, index_exists, err)) {
        impl->recovery.detail = err;
        result.status = make_status(Code::IoError, "RED:io-error");
        result.recovery = impl->recovery;
        result.store.reset();
        return result;
    }
    std::string index_problem;
    bool need_index_write = false;
    if (!index_exists) {
        index_problem = "NODATA:index-missing";
        need_index_write = true;
    } else {
        uint64_t isize = 0;
        if (!impl->io->file_size(impl->index_path, isize, err)) {
            index_problem = "RED:index-corrupt";
            impl->recovery.detail = err;
            need_index_write = true;
        } else {
            const uint64_t max_index_bytes =
                (cfg.max_file_bytes > kMaxFileBytesHard - kIndexHeaderBytes)
                    ? kMaxFileBytesHard
                    : cfg.max_file_bytes + kIndexHeaderBytes;
            if (isize > max_index_bytes) {
                index_problem = "RED:index-corrupt";
                impl->recovery.detail = "index exceeds bound";
                need_index_write = true;
            } else {
                std::vector<uint8_t> index_data;
                if (!impl->io->read_file(impl->index_path, max_index_bytes, index_data, err)) {
                    index_problem = "RED:index-corrupt";
                    impl->recovery.detail = err;
                    need_index_write = true;
                } else {
                    std::string structural = validate_index_header_and_body(index_data);
                    if (!structural.empty()) {
                        index_problem = structural;
                        need_index_write = true;
                    } else if (index_data != expected.bytes) {
                        index_problem = "RED:index-mismatch";
                        need_index_write = true;
                    } else {
                        index_problem = "OK";
                    }
                }
            }
        }
    }
    if (need_index_write && opts.strict_index) {
        impl->recovery.index_reason = index_problem;
        result.status = make_status(index_problem == "NODATA:index-missing"
                                        ? Code::NotFound
                                        : Code::IndexCorrupt,
                                    index_problem);
        result.recovery = impl->recovery;
        result.store.reset();
        return result;
    }
    if (need_index_write) {
        impl->recovery.index_reason = index_problem;
        impl->recovery.index_rebuilt = true;
        std::string werr;
        if (!impl->io->write_file_atomic(impl->index_path, expected.bytes.data(),
                                         expected.bytes.size(), werr)) {
            impl->recovery.detail = werr;
            result.status = make_status(Code::IoError, "RED:io-error");
            result.recovery = impl->recovery;
            result.store.reset();
            return result;
        }
        impl->index_dirty = false;
    } else {
        impl->recovery.index_reason = "OK";
        impl->recovery.index_rebuilt = false;
        impl->index_dirty = false;
    }
    impl->opened = true;
    result.status = Status{};
    result.recovery = impl->recovery;
    result.store.reset(new KvCacheStore());
    result.store->impl_ = std::move(impl);
    return result;
}

Status KvCacheStore::close() {
    if (!impl_ || impl_->closed) {
        return Status{};
    }
    Status s;
    if (!impl_->poisoned) {
        s = flush_index();
    }
    impl_->closed = true;
    return s;
}

bool KvCacheStore::closed() const noexcept { return !impl_ || impl_->closed; }
bool KvCacheStore::poisoned() const noexcept { return impl_ && impl_->poisoned; }
bool KvCacheStore::index_dirty() const noexcept { return impl_ && impl_->index_dirty; }
const RecoveryReport & KvCacheStore::recovery() const noexcept { return impl_->recovery; }

// -----------------------------------------------------------------------------
// Mutating operations
// -----------------------------------------------------------------------------

PutResult KvCacheStore::put(const Ownership & ownership, const std::string & key,
                            ArtifactKind kind, const std::vector<uint8_t> & payload) {
    PutResult res;
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        res.status = usable;
        return res;
    }
    Status ks = validate_key(impl_->cfg, key);
    if (!ks.ok()) {
        res.status = ks;
        return res;
    }
    Status os = validate_ownership(impl_->cfg, ownership);
    if (!os.ok()) {
        res.status = os;
        return res;
    }
    if (!valid_kind(kind)) {
        res.status = make_status(Code::InvalidArgument, "RED:invalid-kind");
        return res;
    }
    if (payload.size() > impl_->cfg.max_payload_bytes) {
        res.status = make_status(Code::LimitExceeded, "RED:payload-too-large");
        return res;
    }
    if (impl_->cfg.reject_secrets) {
        std::string hit = detect_secret_in_fields(key, ownership,
                                                  payload.empty() ? nullptr : payload.data(),
                                                  payload.size());
        if (!hit.empty()) {
            res.status = make_status(Code::SecretDetected, "RED:secret-detected:" + hit);
            return res;
        }
    }
    const uint64_t meta_len = static_cast<uint64_t>(key.size()) +
                              static_cast<uint64_t>(ownership.session.size()) +
                              static_cast<uint64_t>(ownership.owner.size()) +
                              static_cast<uint64_t>(ownership.rights.size());
    const uint64_t payload_len = static_cast<uint64_t>(payload.size());
    if (meta_len > std::numeric_limits<uint64_t>::max() - kFrameHeaderBytes - payload_len) {
        res.status = make_status(Code::Overflow, "RED:overflow");
        return res;
    }
    const uint64_t frame_bytes = static_cast<uint64_t>(kFrameHeaderBytes) + meta_len + payload_len;
    if (frame_bytes > impl_->cfg.max_file_bytes) {
        res.status = make_status(Code::LimitExceeded, "RED:frame-too-large");
        return res;
    }
    auto existing = impl_->entries.find(key);
    const bool replacing = existing != impl_->entries.end();
    Entry old_entry;
    if (replacing) {
        Status auth = authorize(ownership, existing->second.ownership);
        if (!auth.ok()) {
            res.status = auth;
            return res;
        }
        old_entry = existing->second;
    }
    if (!replacing && impl_->entries.size() + 1 > impl_->cfg.max_blocks) {
        res.status = make_status(Code::LimitExceeded, "RED:max-blocks-exceeded");
        return res;
    }
    const uint64_t old_frame = replacing ? old_entry.frame_bytes : 0;
    if (old_frame > impl_->live_bytes) {
        res.status = make_status(Code::InconsistentJournal, "RED:journal-inconsistent");
        return res;
    }
    const uint64_t new_live = impl_->live_bytes - old_frame + frame_bytes;
    if (new_live > impl_->cfg.quota_bytes) {
        res.status = make_status(Code::QuotaExceeded, "RED:quota-exceeded");
        return res;
    }
    uint64_t old_sess = 0;
    auto sit = impl_->session_live_bytes.find(ownership.session);
    if (sit != impl_->session_live_bytes.end()) {
        old_sess = sit->second;
    }
    if (replacing && old_entry.ownership.session == ownership.session) {
        if (old_entry.frame_bytes > old_sess) {
            res.status = make_status(Code::InconsistentJournal, "RED:journal-inconsistent");
            return res;
        }
        old_sess -= old_entry.frame_bytes;
    }
    const uint64_t new_sess = old_sess + frame_bytes;
    if (impl_->cfg.session_quota_bytes > 0 &&
        new_sess > impl_->cfg.session_quota_bytes) {
        res.status = make_status(Code::QuotaExceeded, "RED:session-quota-exceeded");
        return res;
    }
    if (impl_->journal_bytes > impl_->cfg.max_file_bytes - frame_bytes) {
        res.status = make_status(Code::LimitExceeded, "RED:file-size-limit");
        return res;
    }
    if (impl_->last_seq == std::numeric_limits<uint64_t>::max()) {
        res.status = make_status(Code::Overflow, "RED:overflow");
        return res;
    }
    const uint64_t seq = impl_->last_seq + 1;
    std::vector<uint8_t> frame = encode_record(
        RecordType::Put, kind, seq, 1, ownership, key,
        payload.empty() ? nullptr : payload.data(), payload.size());
    uint64_t offset = 0;
    Status app = impl_->append_frame(frame, offset);
    if (!app.ok()) {
        res.status = app;
        return res;
    }
    Entry entry;
    entry.ownership = ownership;
    entry.kind = kind;
    entry.refs = 1;
    entry.seq = seq;
    entry.offset = offset;
    entry.frame_bytes = frame_bytes;
    entry.payload_bytes = payload_len;
    entry.payload_crc32 = payload.empty() ? 0u : crc32_ieee(payload.data(), payload.size());
    entry.payload_sha256 = sha256(payload.empty() ? nullptr : payload.data(), payload.size());
    if (replacing) {
        if (old_entry.frame_bytes > impl_->live_bytes) {
            impl_->live_bytes = 0;
        } else {
            impl_->live_bytes -= old_entry.frame_bytes;
        }
        auto sit2 = impl_->session_live_bytes.find(old_entry.ownership.session);
        if (sit2 != impl_->session_live_bytes.end()) {
            sit2->second = (sit2->second >= old_entry.frame_bytes)
                ? (sit2->second - old_entry.frame_bytes) : 0;
        }
    }
    impl_->live_bytes += entry.frame_bytes;
    impl_->session_live_bytes[ownership.session] += entry.frame_bytes;
    impl_->entries[key] = entry;
    impl_->frame_count = seq;
    impl_->last_seq = seq;
    impl_->persist_index_best_effort();
    res.status = Status{};
    res.replaced = replacing;
    res.offset = offset;
    res.frame_bytes = frame_bytes;
    res.info = to_info(key, entry);
    return res;
}

Status KvCacheStore::get(const Ownership & access, const std::string & key,
                         std::vector<uint8_t> & payload_out, EntryInfo * info_out) const {
    payload_out.clear();
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        return usable;
    }
    Status ks = validate_key(impl_->cfg, key);
    if (!ks.ok()) {
        return ks;
    }
    Status os = validate_ownership(impl_->cfg, access);
    if (!os.ok()) {
        return os;
    }
    auto it = impl_->entries.find(key);
    if (it == impl_->entries.end()) {
        return make_status(Code::NotFound, "NODATA:not-found");
    }
    const Entry & e = it->second;
    Status auth = authorize(access, e.ownership);
    if (!auth.ok()) {
        return auth;
    }
    std::vector<uint8_t> frame_buf;
    Status ver = impl_->verify_entry_frame(e, key, frame_buf);
    if (!ver.ok()) {
        if (ver.code == Code::CorruptFrame) {
            impl_->poisoned = true;
            impl_->recovery.detail = ver.reason;
        }
        return ver;
    }
    DecodeOutcome dec = decode_frame(impl_->cfg, frame_buf.data(), frame_buf.size());
    if (dec.need != DecodeNeed::Ok) {
        impl_->poisoned = true;
        return make_status(Code::CorruptFrame,
                           dec.need == DecodeNeed::Torn ? "RED:truncated-frame" : dec.reason);
    }
    const DecodedFrame & f = dec.frame;
    if (f.payload_len > 0) {
        payload_out.assign(f.payload, f.payload + f.payload_len);
    }
    if (info_out != nullptr) {
        *info_out = to_info(key, e);
    }
    return Status{};
}

Status KvCacheStore::info(const Ownership & access, const std::string & key,
                          EntryInfo & info_out) const {
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        return usable;
    }
    Status ks = validate_key(impl_->cfg, key);
    if (!ks.ok()) {
        return ks;
    }
    Status os = validate_ownership(impl_->cfg, access);
    if (!os.ok()) {
        return os;
    }
    auto it = impl_->entries.find(key);
    if (it == impl_->entries.end()) {
        return make_status(Code::NotFound, "NODATA:not-found");
    }
    Status auth = authorize(access, it->second.ownership);
    if (!auth.ok()) {
        return auth;
    }
    info_out = to_info(key, it->second);
    return Status{};
}

Status KvCacheStore::list(const Ownership & access, std::vector<EntryInfo> & out) const {
    out.clear();
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        return usable;
    }
    Status os = validate_ownership(impl_->cfg, access);
    if (!os.ok()) {
        return os;
    }
    for (const auto & kv : impl_->entries) {
        if (kv.second.ownership == access) {
            out.push_back(to_info(kv.first, kv.second));
        }
    }
    return Status{};
}

Status KvCacheStore::remove(const Ownership & access, const std::string & key,
                            uint64_t * tombstone_offset) {
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        return usable;
    }
    Status ks = validate_key(impl_->cfg, key);
    if (!ks.ok()) {
        return ks;
    }
    Status os = validate_ownership(impl_->cfg, access);
    if (!os.ok()) {
        return os;
    }
    auto it = impl_->entries.find(key);
    if (it == impl_->entries.end()) {
        return make_status(Code::NotFound, "NODATA:not-found");
    }
    const Entry old_entry = it->second;
    Status auth = authorize(access, old_entry.ownership);
    if (!auth.ok()) {
        return auth;
    }
    if (impl_->last_seq == std::numeric_limits<uint64_t>::max()) {
        return make_status(Code::Overflow, "RED:overflow");
    }
    const uint64_t seq = impl_->last_seq + 1;
    std::vector<uint8_t> frame = encode_record(
        RecordType::Tombstone, ArtifactKind::Artifact, seq, 0, old_entry.ownership, key,
        nullptr, 0);
    if (frame.size() > impl_->cfg.max_file_bytes ||
        impl_->journal_bytes > impl_->cfg.max_file_bytes - frame.size()) {
        return make_status(Code::LimitExceeded, "RED:file-size-limit");
    }
    uint64_t offset = 0;
    Status app = impl_->append_frame(frame, offset);
    if (!app.ok()) {
        return app;
    }
    if (old_entry.frame_bytes > impl_->live_bytes) {
        impl_->live_bytes = 0;
    } else {
        impl_->live_bytes -= old_entry.frame_bytes;
    }
    auto sit = impl_->session_live_bytes.find(old_entry.ownership.session);
    if (sit != impl_->session_live_bytes.end()) {
        sit->second = (sit->second >= old_entry.frame_bytes)
            ? (sit->second - old_entry.frame_bytes) : 0;
    }
    impl_->entries.erase(it);
    impl_->frame_count = seq;
    impl_->last_seq = seq;
    ++impl_->tombstones_seen;
    impl_->persist_index_best_effort();
    if (tombstone_offset != nullptr) {
        *tombstone_offset = offset;
    }
    return Status{};
}

RefResult KvCacheStore::retain(const Ownership & access, const std::string & key, uint32_t delta) {
    RefResult res;
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        res.status = usable;
        return res;
    }
    Status ks = validate_key(impl_->cfg, key);
    if (!ks.ok()) {
        res.status = ks;
        return res;
    }
    Status os = validate_ownership(impl_->cfg, access);
    if (!os.ok()) {
        res.status = os;
        return res;
    }
    if (delta == 0) {
        res.status = make_status(Code::InvalidArgument, "RED:invalid-argument");
        return res;
    }
    auto it = impl_->entries.find(key);
    if (it == impl_->entries.end()) {
        res.status = make_status(Code::NotFound, "NODATA:not-found");
        return res;
    }
    Entry & e = it->second;
    Status auth = authorize(access, e.ownership);
    if (!auth.ok()) {
        res.status = auth;
        return res;
    }
    const uint64_t new_refs = static_cast<uint64_t>(e.refs) + static_cast<uint64_t>(delta);
    if (new_refs > impl_->cfg.max_retained_refs || delta > 2147483647u) {
        res.status = make_status(Code::LimitExceeded, "RED:ref-limit");
        return res;
    }
    if (impl_->last_seq == std::numeric_limits<uint64_t>::max()) {
        res.status = make_status(Code::Overflow, "RED:overflow");
        return res;
    }
    const uint64_t seq = impl_->last_seq + 1;
    std::vector<uint8_t> frame = encode_record(
        RecordType::Retain, ArtifactKind::Artifact, seq, static_cast<int32_t>(delta),
        e.ownership, key, nullptr, 0);
    if (impl_->journal_bytes > impl_->cfg.max_file_bytes - frame.size()) {
        res.status = make_status(Code::LimitExceeded, "RED:file-size-limit");
        return res;
    }
    uint64_t offset = 0;
    Status app = impl_->append_frame(frame, offset);
    if (!app.ok()) {
        res.status = app;
        return res;
    }
    e.refs = static_cast<uint32_t>(new_refs);
    impl_->frame_count = seq;
    impl_->last_seq = seq;
    impl_->persist_index_best_effort();
    res.status = Status{};
    res.refs = e.refs;
    return res;
}

RefResult KvCacheStore::release(const Ownership & access, const std::string & key, uint32_t delta) {
    RefResult res;
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        res.status = usable;
        return res;
    }
    Status ks = validate_key(impl_->cfg, key);
    if (!ks.ok()) {
        res.status = ks;
        return res;
    }
    Status os = validate_ownership(impl_->cfg, access);
    if (!os.ok()) {
        res.status = os;
        return res;
    }
    if (delta == 0) {
        res.status = make_status(Code::InvalidArgument, "RED:invalid-argument");
        return res;
    }
    auto it = impl_->entries.find(key);
    if (it == impl_->entries.end()) {
        res.status = make_status(Code::NotFound, "NODATA:not-found");
        return res;
    }
    Entry & e = it->second;
    Status auth = authorize(access, e.ownership);
    if (!auth.ok()) {
        res.status = auth;
        return res;
    }
    if (delta > e.refs) {
        res.status = make_status(Code::RefUnderflow, "RED:ref-underflow");
        res.refs = e.refs;
        return res;
    }
    if (delta > 2147483647u) {
        res.status = make_status(Code::InvalidArgument, "RED:invalid-argument");
        return res;
    }
    const uint64_t new_refs = static_cast<uint64_t>(e.refs) - static_cast<uint64_t>(delta);
    if (impl_->last_seq == std::numeric_limits<uint64_t>::max()) {
        res.status = make_status(Code::Overflow, "RED:overflow");
        return res;
    }
    const uint64_t seq = impl_->last_seq + 1;
    std::vector<uint8_t> frame = encode_record(
        RecordType::Release, ArtifactKind::Artifact, seq, -static_cast<int32_t>(delta),
        e.ownership, key, nullptr, 0);
    if (impl_->journal_bytes > impl_->cfg.max_file_bytes - frame.size()) {
        res.status = make_status(Code::LimitExceeded, "RED:file-size-limit");
        return res;
    }
    uint64_t offset = 0;
    Status app = impl_->append_frame(frame, offset);
    if (!app.ok()) {
        res.status = app;
        return res;
    }
    e.refs = static_cast<uint32_t>(new_refs);
    impl_->frame_count = seq;
    impl_->last_seq = seq;
    impl_->persist_index_best_effort();
    res.status = Status{};
    res.refs = e.refs;
    return res;
}

// -----------------------------------------------------------------------------
// Compaction / rebuild / persistence
// -----------------------------------------------------------------------------

CompactResult KvCacheStore::compact() {
    CompactResult res;
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        res.status = usable;
        return res;
    }
    res.frames_before = impl_->frame_count;
    res.bytes_before = impl_->journal_bytes;
    const uint64_t total_live = impl_->live_bytes;
    if (total_live > impl_->cfg.max_file_bytes ||
        total_live > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        res.status = make_status(Code::LimitExceeded, "RED:file-size-limit");
        return res;
    }
    std::vector<uint8_t> new_journal;
    new_journal.reserve(static_cast<size_t>(total_live));
    uint64_t seq = 0;
    std::vector<uint8_t> frame_buf;
    for (const auto & kv : impl_->entries) {
        const std::string & key = kv.first;
        const Entry & e = kv.second;
        Status ver = impl_->verify_entry_frame(e, key, frame_buf);
        if (!ver.ok()) {
            if (ver.code == Code::CorruptFrame) {
                impl_->poisoned = true;
                impl_->recovery.detail = ver.reason;
            }
            res.status = ver;
            return res;
        }
        DecodeOutcome dec = decode_frame(impl_->cfg, frame_buf.data(), frame_buf.size());
        if (dec.need != DecodeNeed::Ok) {
            impl_->poisoned = true;
            res.status = make_status(Code::CorruptFrame,
                                     dec.need == DecodeNeed::Torn ? "RED:truncated-frame"
                                                                  : dec.reason);
            return res;
        }
        ++seq;
        std::vector<uint8_t> frame = encode_record(
            RecordType::Put, e.kind, seq, static_cast<int32_t>(e.refs), e.ownership, key,
            dec.frame.payload, dec.frame.payload_len);
        new_journal.insert(new_journal.end(), frame.begin(), frame.end());
    }
    if (new_journal.size() > impl_->cfg.max_file_bytes) {
        res.status = make_status(Code::LimitExceeded, "RED:file-size-limit");
        return res;
    }
    std::string err;
    if (!impl_->io->write_file_atomic(impl_->journal_path,
                                      new_journal.empty() ? nullptr : new_journal.data(),
                                      new_journal.size(), err)) {
        impl_->last_io_detail = err;
        res.status = make_status(Code::IoError, "RED:io-error");
        return res;
    }
    uint64_t offset = 0;
    uint64_t re_seq = 0;
    for (auto & kv : impl_->entries) {
        Entry & e = kv.second;
        ++re_seq;
        e.seq = re_seq;
        e.offset = offset;
        offset += e.frame_bytes;
    }
    impl_->journal_bytes = static_cast<uint64_t>(new_journal.size());
    impl_->frame_count = re_seq;
    impl_->last_seq = re_seq;
    impl_->persist_index_best_effort();
    res.status = Status{};
    res.frames_after = impl_->frame_count;
    res.bytes_after = impl_->journal_bytes;
    res.live_blocks = static_cast<uint64_t>(impl_->entries.size());
    res.state_digest = impl_->state_digest_hex();
    res.index_digest = impl_->index_digest_hex();
    return res;
}

RebuildResult KvCacheStore::rebuild_index() {
    RebuildResult res;
    if (impl_->poisoned) {
        res.status = make_status(Code::Poisoned, "RED:poisoned");
        return res;
    }
    if (impl_->closed || !impl_->opened) {
        res.status = make_status(Code::Closed, "RED:closed");
        return res;
    }
    std::string err;
    bool exists = false;
    if (!impl_->io->exists(impl_->journal_path, exists, err)) {
        res.status = make_status(Code::IoError, "RED:io-error");
        return res;
    }
    if (!exists) {
        res.status = make_status(Code::NotFound, "NODATA:journal-missing");
        return res;
    }
    std::vector<uint8_t> data;
    if (!impl_->io->read_file(impl_->journal_path, impl_->cfg.max_file_bytes, data, err)) {
        res.status = (err == "file-too-large")
            ? make_status(Code::LimitExceeded, "RED:file-size-limit")
            : make_status(Code::IoError, "RED:io-error");
        return res;
    }
    ReplayedState state;
    RecoveryReport report;
    Status replay_fail;
    if (!replay_journal(impl_->cfg, data, state, report, replay_fail)) {
        res.status = replay_fail;
        res.recovery = report;
        return res;
    }
    if (report.torn_tail_discarded) {
        if (!impl_->opts.repair_torn_tail) {
            res.status = make_status(Code::TornTail, "NODATA:torn-tail");
            res.recovery = report;
            return res;
        }
        if (!impl_->io->truncate_file(impl_->journal_path, report.valid_prefix_bytes, err)) {
            res.status = make_status(Code::IoError, "RED:io-error");
            res.recovery = report;
            return res;
        }
    }
    impl_->entries = std::move(state.entries);
    impl_->session_live_bytes = std::move(state.session_live_bytes);
    impl_->journal_bytes = report.valid_prefix_bytes;
    impl_->frame_count = state.frame_count;
    impl_->last_seq = state.last_seq;
    impl_->live_bytes = state.live_bytes;
    impl_->tombstones_seen = state.tombstones;
    report.index_reason = "OK";
    report.index_rebuilt = true;
    report.corruption_reason.clear();
    Status p = impl_->persist_index_now();
    res.status = p;
    res.recovery = report;
    res.frames_replayed = report.frames_replayed;
    res.live_blocks = static_cast<uint64_t>(impl_->entries.size());
    res.journal_bytes = impl_->journal_bytes;
    res.state_digest = impl_->state_digest_hex();
    res.index_digest = impl_->index_digest_hex();
    if (p.ok()) {
        impl_->recovery = report;
    }
    return res;
}

Status KvCacheStore::flush_index() {
    if (!impl_) {
        return make_status(Code::Closed, "RED:closed");
    }
    Status usable = impl_->check_usable();
    if (!usable.ok()) {
        return usable;
    }
    return impl_->persist_index_now();
}

// -----------------------------------------------------------------------------
// Deterministic digests / receipt / accessors
// -----------------------------------------------------------------------------

std::string KvCacheStore::state_digest() const { return impl_->state_digest_hex(); }
std::string KvCacheStore::index_digest() const { return impl_->index_digest_hex(); }

Receipt KvCacheStore::receipt() const {
    Receipt r;
    r.state_digest = state_digest();
    r.index_digest = index_digest();
    r.journal_bytes = impl_->journal_bytes;
    r.frame_count = impl_->frame_count;
    r.live_blocks = static_cast<uint64_t>(impl_->entries.size());
    r.live_bytes = impl_->live_bytes;
    r.last_seq = impl_->last_seq;
    std::string text;
    text += "CKVCRCPT1\n";
    text += "state_digest=" + r.state_digest + "\n";
    text += "index_digest=" + r.index_digest + "\n";
    text += "journal_bytes=" + std::to_string(r.journal_bytes) + "\n";
    text += "frame_count=" + std::to_string(r.frame_count) + "\n";
    text += "live_blocks=" + std::to_string(r.live_blocks) + "\n";
    text += "live_bytes=" + std::to_string(r.live_bytes) + "\n";
    text += "last_seq=" + std::to_string(r.last_seq) + "\n";
    r.canonical_text = text;
    Digest d = sha256(reinterpret_cast<const uint8_t *>(text.data()), text.size());
    r.self_digest = digest_hex(d);
    return r;
}

uint64_t KvCacheStore::journal_bytes() const noexcept { return impl_->journal_bytes; }
uint64_t KvCacheStore::frame_count() const noexcept { return impl_->frame_count; }
uint64_t KvCacheStore::live_blocks() const noexcept {
    return static_cast<uint64_t>(impl_->entries.size());
}
uint64_t KvCacheStore::live_bytes() const noexcept { return impl_->live_bytes; }
uint64_t KvCacheStore::last_seq() const noexcept { return impl_->last_seq; }

uint64_t KvCacheStore::session_live_bytes(const std::string & session) const {
    auto it = impl_->session_live_bytes.find(session);
    return it == impl_->session_live_bytes.end() ? 0 : it->second;
}

} // namespace kv_cache_store
} // namespace cyber_llama
