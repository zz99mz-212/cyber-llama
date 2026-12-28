#pragma once

// -----------------------------------------------------------------------------
// Deterministic, read-only model / GGUF / cache-snapshot file access guard
// (clean-room C++17 prototype, POSIX/Linux).
//
// Purpose: decide whether a model-loading or cache/snapshot path is safe to
// open before handing it to a model loader or cache reader. The guard never
// writes to, truncates, renames or deletes the inspected file. It only opens
// the file read-only with O_NOFOLLOW/O_NONBLOCK, performs a bounded read for
// content sniffing and SHA-256 receipting, and optionally copies violating
// bytes into a separate quarantine directory.
//
// Safety properties:
//   - input and allowed roots must be absolute; paths are lexically normalized
//     ('.', '..', duplicate '/') and then component-resolved with real
//     lstat(2)/readlink(2) so symlink escapes and loops are detected;
//   - access is confined to one of the configured canonical allowed roots;
//   - symlinks are rejected by default and, even when allowed, must resolve
//     inside an allowed root;
//   - only regular files are accepted (directories, FIFOs, sockets, block and
//     character devices are rejected with specific typed reasons);
//   - extension allowlist, size min/max, permission checks and a bounded
//     HTML error-page sniff are enforced;
//   - openat(2) traversal uses O_NOFOLLOW at every component and O_NONBLOCK on
//     the final open; fstat before/after the bounded read plus dev/ino/size/
//     mtime comparison detects TOCTOU swaps and mutation during inspection;
//   - every outcome produces a typed RED:<reason> / NODATA:<reason> status and
//     a deterministic audit receipt containing SHA-256 hashes, never raw file
//     contents or secret material;
//   - violations may be quarantined (bounded copy + metadata receipt, 0600) in
//     a configured quarantine directory without touching the source path.
//
// Limitations: SHA-256 covers the bounded inspected prefix (min(size,
// max_inspect_bytes)), not the whole model when the file is larger than the
// cap; the prefix scope is recorded explicitly in the receipt. Lexical
// normalization happens before symlink resolution by design. Only POSIX
// (Linux) semantics are exercised by the prototype and its tests.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

namespace cyber_llama {
namespace modelfile {

// ---------------------------------------------------------------------------
// Status / typed reasons
// ---------------------------------------------------------------------------

enum class GuardCode : int32_t {
    Ok = 0,

    // configuration / argument errors
    InvalidArgument = 10,
    InvalidPolicy = 11,
    NotConfigured = 12,

    // path / root errors (RED:policy violation)
    PathEmpty = 20,
    PathNotAbsolute = 21,
    PathTooLong = 22,
    RootNotAbsolute = 23,
    RootNotDirectory = 24,
    PathEscape = 25,
    SymlinkEscape = 26,
    SymlinkLoop = 27,
    SymlinkDisallowed = 28,

    // absence / I/O (NODATA)
    RootNotFound = 30,
    NotFound = 31,
    IoError = 32,

    // file-type errors (RED)
    NotRegular = 40,
    DirectoryRejected = 41,
    FifoRejected = 42,
    SocketRejected = 43,
    DeviceRejected = 44,

    // policy errors (RED)
    ExtensionNotAllowed = 50,
    SizeTooSmall = 51,
    SizeTooLarge = 52,
    HtmlDetected = 53,
    PermissionDenied = 54,
    NotOwnerReadable = 55,
    OwnerMismatch = 56,
    WritableByGroupOrOther = 57,
    TooManyHardlinks = 58,
    OpenFailed = 59,

    // TOCTOU / read errors (RED)
    OpenRaceChanged = 60,
    ReadFailed = 61,
    ChangedDuringRead = 62,
};

// Stable short name, e.g. "Ok", "PathEscape".
const char * guard_code_name(GuardCode code) noexcept;

// Canonical typed reason string: "OK", "RED:<token>" or "NODATA:<token>".
const char * guard_status_reason(GuardCode code) noexcept;
bool guard_code_is_red(GuardCode code) noexcept;
bool guard_code_is_nodata(GuardCode code) noexcept;

// ---------------------------------------------------------------------------
// Policy / bounds
// ---------------------------------------------------------------------------

constexpr uint64_t kHardMaxPathBytes        = 4096ULL;
constexpr uint64_t kHardMaxSymlinkHops      = 64ULL;
constexpr uint64_t kHardMaxInspectBytes     = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kHardMaxHtmlSniffBytes   = 4096ULL;
constexpr uint64_t kHardMaxQuarantineBytes  = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t kHardMaxFileBytes        = 1ULL << 46; // 64 TiB
constexpr uint64_t kDefaultMaxFileBytes     = 64ULL * 1024ULL * 1024ULL * 1024ULL; // 64 GiB

struct GuardPolicy {
    // Size bounds for the source file.
    uint64_t min_size_bytes = 1ULL;
    uint64_t max_size_bytes = kDefaultMaxFileBytes;

    // Bounded read cap for sniffing and receipt hashing. The guard never reads
    // more than this many bytes from the file.
    uint64_t max_inspect_bytes = 1ULL * 1024ULL * 1024ULL;

    // HTML error-page sniff window within the inspected bytes.
    uint64_t max_html_sniff_bytes = 512ULL;

    // Quarantine copy cap (separate from the inspected prefix cap).
    uint64_t max_quarantine_bytes = 1ULL * 1024ULL * 1024ULL;
    std::string quarantine_dir; // empty => no quarantine writes
    bool quarantine_on_violation = true;

    // Path/symlink rules.
    uint64_t max_path_bytes = kHardMaxPathBytes;
    uint64_t max_symlink_hops = 16ULL;
    uint64_t max_resolve_steps = 8192ULL;
    bool allow_symlinks = false;

    // Extension allowlist (case-insensitive, must include the leading dot).
    // Defaults cover GGUF / weight files and common cache/snapshot artifacts.
    std::vector<std::string> allowed_extensions = {
        ".gguf", ".bin", ".safetensors", ".snapshot", ".kv", ".ksnap"
    };

    // Permission checks.
    bool require_owner_read = true;
    bool reject_group_writable = true;
    bool reject_world_writable = true;
    bool require_owner_match = false;
    uint64_t max_hardlinks = 0; // 0 => no hardlink-count limit
    uint32_t expected_uid = 0;  // used when require_owner_match is true; 0 => geteuid()
};

// Validates bounds and normalizes case-insensitive extension entries. Writes a
// "RED:<token>" reason on failure when non-null.
bool validate_policy(const GuardPolicy & policy, std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// File identity and audit receipt
// ---------------------------------------------------------------------------

struct FileIdentity {
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;
    uint32_t mode = 0;
    uint32_t uid = 0;
    uint32_t gid = 0;
    uint64_t nlink = 0;
    bool valid = false;
};

FileIdentity identity_from_stat(const struct stat & st) noexcept;
bool identity_same_object(const FileIdentity & a, const FileIdentity & b) noexcept;
bool identity_unchanged(const FileIdentity & a, const FileIdentity & b) noexcept;

struct QuarantineRecord {
    bool attempted = false;
    bool stored = false;
    bool truncated = false;
    uint64_t bytes = 0;
    std::string sha256;
    std::string file_name;    // relative name inside quarantine_dir
    std::string receipt_name; // relative metadata receipt name
    std::string error;        // empty or short token (no paths/secrets)
};

struct AuditReceipt {
    std::string version = "mfg-1";
    bool allowed = false;
    GuardCode code = GuardCode::Ok;
    std::string status = "OK"; // canonical "OK" / "RED:..." / "NODATA:..."

    std::string path_sha256;    // SHA-256 of canonical (or normalized) path
    std::string extension;
    uint64_t size_bytes = 0;
    uint64_t bytes_read = 0;
    std::string content_sha256;
    std::string content_sha256_scope = "none"; // none | full | prefix

    FileIdentity identity;
    uint64_t symlink_hops = 0;
    bool symlink_seen = false;
    bool opened_readonly = false;
    bool toctou_rechecked = false;

    QuarantineRecord quarantine;

    // Canonical JSON, stable key order, deterministic for identical inputs.
    std::string to_json() const;
};

struct GuardResult {
    GuardCode code = GuardCode::Ok;
    std::string reason = "OK";
    std::string canonical_path;
    std::string extension;
    FileIdentity identity;
    uint64_t bytes_read = 0;
    std::string content_sha256;
    bool content_sha256_full = false;
    uint64_t symlink_hops = 0;
    bool symlink_seen = false;
    bool opened_readonly = false;
    bool toctou_rechecked = false;
    QuarantineRecord quarantine;
    AuditReceipt receipt;
    std::string detail; // short diagnostic token, never a path or file content

    bool allowed() const noexcept { return code == GuardCode::Ok; }
    std::string receipt_json() const { return receipt.to_json(); }
};

// ---------------------------------------------------------------------------
// SHA-256 (clean-room, used for receipts; no external crypto dependency)
// ---------------------------------------------------------------------------

std::string sha256_hex(const uint8_t * data, size_t len);
std::string sha256_hex(const std::string & data);

// ---------------------------------------------------------------------------
// Lexical normalization helper (pure, no filesystem access)
// ---------------------------------------------------------------------------

// Normalizes an absolute path lexically: collapses "//", removes ".", resolves
// ".." and strips trailing slashes (except "/"). Fails with RED:path-empty,
// RED:path-not-absolute, RED:path-too-long or RED:path-escape when traversal
// would climb above "/".
GuardCode normalize_path_lexical(const std::string & path,
                                 uint64_t max_path_bytes,
                                 std::string * normalized);

// True when normalized absolute path is equal to or below root at a path
// component boundary. Both arguments are expected to be normalized.
bool path_within_root(const std::string & path, const std::string & root) noexcept;

// ---------------------------------------------------------------------------
// openat / no-follow abstraction seam
// ---------------------------------------------------------------------------

// Read-only filesystem operations seam. There are deliberately no write,
// rename, unlink or chmod methods in this interface. Tests can subclass this to
// simulate TOCTOU swaps and mutation during bounded reads.
struct FileOps {
    virtual ~FileOps() = default;

    // lstat(2). Returns 0 on success and -1 with errno in *out_errno on failure.
    virtual int lstat_path(const char * path, struct stat * st, int * out_errno) = 0;

    // readlink(2). Returns byte count on success, -1 with errno in *out_errno.
    virtual ssize_t readlink_path(const char * path, char * buf, size_t cap,
                                  int * out_errno) = 0;

    // Opens "/" read-only as a directory fd for openat traversal.
    virtual int open_root_dir(int * out_errno) = 0;

    // openat(dirfd, name, flags). Always O_RDONLY|O_NOFOLLOW|O_CLOEXEC; adds
    // O_DIRECTORY when directory=true, otherwise O_NONBLOCK.
    virtual int open_at_nofollow(int dirfd, const char * name, bool directory,
                                 int * out_errno) = 0;

    // fstat(2).
    virtual int fstat_fd(int fd, struct stat * st, int * out_errno) = 0;

    // pread(2) bounded read.
    virtual ssize_t pread_fd(int fd, void * buf, size_t len, uint64_t offset,
                             int * out_errno) = 0;

    virtual int close_fd(int fd) = 0;
};

// Default POSIX implementation of the read-only seam.
class PosixFileOps : public FileOps {
public:
    int lstat_path(const char * path, struct stat * st, int * out_errno) override;
    ssize_t readlink_path(const char * path, char * buf, size_t cap,
                          int * out_errno) override;
    int open_root_dir(int * out_errno) override;
    int open_at_nofollow(int dirfd, const char * name, bool directory,
                         int * out_errno) override;
    int fstat_fd(int fd, struct stat * st, int * out_errno) override;
    ssize_t pread_fd(int fd, void * buf, size_t len, uint64_t offset,
                     int * out_errno) override;
    int close_fd(int fd) override;
};

// ---------------------------------------------------------------------------
// ModelFileGuard
// ---------------------------------------------------------------------------

class ModelFileGuard {
public:
    // ops may be null, in which case an internal PosixFileOps instance is used.
    // The ops pointer must outlive the guard. Roots are normalized and resolved
    // (real lstat/readlink) at construction; configure result is exposed via
    // configured()/configuration_result().
    ModelFileGuard(const GuardPolicy & policy,
                   const std::vector<std::string> & allowed_roots,
                   FileOps * ops = nullptr);

    // Validates configuration and inspects path read-only. Deterministic for
    // identical filesystem state and policy. On violation, optionally writes a
    // bounded quarantine copy + metadata receipt to policy.quarantine_dir; the
    // source path is never modified.
    GuardResult check(const std::string & path) const;

    bool configured() const noexcept { return config_code_ == GuardCode::Ok; }
    GuardCode config_code() const noexcept { return config_code_; }
    const std::vector<std::string> & canonical_roots() const noexcept {
        return canonical_roots_;
    }
    const GuardPolicy & policy() const noexcept { return policy_; }

private:
    GuardPolicy policy_;
    std::vector<std::string> allowed_extensions_; // lowercased
    std::vector<std::string> canonical_roots_;
    FileOps * ops_ = nullptr;
    PosixFileOps owned_ops_;
    GuardCode config_code_ = GuardCode::Ok;
    std::string config_detail_;
};

} // namespace modelfile
} // namespace cyber_llama
