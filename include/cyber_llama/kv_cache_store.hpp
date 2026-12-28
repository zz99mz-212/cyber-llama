#pragma once

// -----------------------------------------------------------------------------
// Deterministic file-backed KV/block cache journal store (clean-room, R197).
//
// Prototype append-only store for compressed KV / prefix / codec artifacts:
//   - Binary journal frames with fixed 128-byte little-endian header carrying
//     magic, format version, record type, artifact kind, lengths, sequence,
//     header CRC32, record CRC32, payload CRC32 and payload SHA-256.
//     Record types: Put, Tombstone, Retain, Release.
//   - Append / get / list / delete-tombstone / retain / release / compact /
//     rebuild-index. Compaction rewrites only live records in sorted-key order
//     through an atomic temp+fsync+rename path, so logical state is preserved
//     while tombstones, superseded puts and ref frames are reclaimed.
//   - Crash recovery: a complete valid prefix is kept; an incomplete trailing
//     frame (torn write / truncation) is reported as typed NODATA:torn-tail and
//     truncated on open (repair_torn_tail). Magic/version/CRC/SHA/sequence or
//     semantic corruption is reported as typed RED and fails closed.
//   - Atomic file I/O is behind the FileIo seam; PosixFileIo implements bounded
//     reads, append+optional fsync, truncate, remove, and atomic
//     temp->fsync->rename->dir-fsync writes. Tests can inject faults.
//   - Bounded by config: per-frame payload, physical journal size, active live
//     bytes (quota), optional per-session quota, max active blocks, key/tag
//     lengths and refcount ceilings. Reads are bounded by max_file_bytes.
//   - Ownership tags: {session, owner, rights}. Reads/list/mutations require an
//     exact match on all three tags. Rights are default-deny: only
//     "public", "internal", "restricted" are accepted; UnknownQuarantine or an
//     unknown tag is rejected with RED:rights-denied.
//   - Secret-like content (PEM private keys, cloud/API token patterns, bearer
//     tokens, credential assignments) is rejected with RED:secret-detected
//     before any bytes are appended. This is a heuristic screen, not a DLP.
//   - Deterministic canonical state digest (logical live entries, sorted by
//     key, independent of journal offsets/sequence), index digest (SHA-256 of
//     the canonical index snapshot bytes) and receipt (self-SHA-256 over the
//     canonical receipt text).
//
// Classical CPU only, C++17 standard library + POSIX file seam; no external
// dependencies, no compression codec, no quantum claim. Single writer per
// store directory (no cross-process lock in this prototype).
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kv_cache_store {

// -----------------------------------------------------------------------------
// Format constants (public so integration and tests can inspect the wire form)
// -----------------------------------------------------------------------------

constexpr size_t   kSha256Bytes        = 32;
constexpr size_t   kFrameHeaderBytes   = 128;
constexpr size_t   kIndexHeaderBytes   = 128;
constexpr uint16_t kFormatVersion      = 1;
constexpr size_t   kMaxKeyBytesHard    = 4096;
constexpr size_t   kMaxTagBytesHard    = 512;
constexpr uint64_t kMaxFileBytesHard   = 1ull << 30;  // 1 GiB
constexpr uint64_t kMaxPayloadBytesHard = 256ull << 20; // 256 MiB
constexpr uint32_t kMaxBlocksHard      = 1u << 20;
constexpr const char * kJournalFileName = "kv_cache.journal";
constexpr const char * kIndexFileName   = "kv_cache.index";

constexpr uint8_t kJournalMagic[8] = {'C', 'K', 'V', 'C', 'S', 'J', '0', '1'};
constexpr uint8_t kIndexMagic[8]   = {'C', 'K', 'V', 'C', 'S', 'I', '0', '1'};

using Digest = std::array<uint8_t, kSha256Bytes>;

enum class RecordType : uint16_t {
    Put       = 1,
    Tombstone = 2,
    Retain    = 3,
    Release   = 4,
};

enum class ArtifactKind : uint16_t {
    KvBlock  = 1,
    Prefix   = 2,
    Codec    = 3,
    Artifact = 4,
};

// Typed status codes. Negative values are failures/rejections; Ok is 0.
enum class Code : int32_t {
    Ok                  = 0,
    InvalidConfig       = -1,  // RED:invalid-config
    InvalidArgument     = -2,  // RED:invalid-argument / invalid-key / invalid-ownership
    IoError             = -3,  // RED:io-error
    CorruptFrame        = -4,  // RED:bad-magic/unsupported-version/checksum/sha/...
    TornTail            = -5,  // NODATA:torn-tail
    NotFound            = -6,  // NODATA:not-found
    AccessDenied        = -7,  // RED:cross-session / cross-owner / rights-denied
    SecretDetected      = -8,  // RED:secret-detected
    QuotaExceeded       = -9,  // RED:quota-exceeded / session-quota-exceeded
    LimitExceeded       = -10, // RED:max-blocks-exceeded / payload-too-large / ...
    RefUnderflow        = -11, // RED:ref-underflow
    Overflow            = -12, // RED:overflow
    IndexCorrupt        = -13, // RED:index-corrupt / index-mismatch
    Poisoned            = -14, // RED:poisoned (after detected tamper/IO ambiguity)
    InconsistentJournal = -15, // RED:journal-inconsistent
    Closed              = -16, // RED:closed
};

const char * code_name(Code code) noexcept;
bool reason_is_red(const std::string & reason) noexcept;
bool reason_is_nodata(const std::string & reason) noexcept;

struct Status {
    Code        code   = Code::Ok;
    std::string reason = "OK";

    bool ok() const noexcept { return code == Code::Ok; }
};

// -----------------------------------------------------------------------------
// Ownership / access tags
// -----------------------------------------------------------------------------

struct Ownership {
    std::string session;
    std::string owner;   // tenant / principal
    std::string rights;  // "public" | "internal" | "restricted" (default-deny)

    bool operator==(const Ownership & other) const noexcept {
        return session == other.session && owner == other.owner && rights == other.rights;
    }
    bool operator!=(const Ownership & other) const noexcept { return !(*this == other); }
};

// -----------------------------------------------------------------------------
// Configuration and recovery reporting
// -----------------------------------------------------------------------------

struct Config {
    std::string root_dir;                       // directory for journal + index
    uint64_t max_file_bytes      = 64ull << 20; // physical journal bound
    uint64_t max_payload_bytes   = 16ull << 20; // per-record payload bound
    uint64_t quota_bytes         = 64ull << 20; // active live frame bytes (header+meta+payload)
    uint64_t session_quota_bytes = 0;           // 0 = disabled; else per-session live frame bytes
    uint32_t max_blocks          = 4096;        // active live entries
    uint32_t max_key_bytes       = 512;
    uint32_t max_tag_bytes       = 128;
    uint32_t max_retained_refs   = 65535;
    bool     reject_secrets      = true;
    bool     fsync_on_append     = true;
    bool     persist_index       = true;        // rewrite index after each mutation
};

struct OpenOptions {
    bool repair_torn_tail = true;  // truncate incomplete trailing frame to valid prefix
    bool strict_index     = false; // fail on missing/corrupt/mismatched persisted index
};

struct RecoveryReport {
    bool        torn_tail_discarded = false;
    bool        index_rebuilt       = false;
    uint64_t    torn_tail_bytes     = 0;
    uint64_t    valid_prefix_bytes  = 0;
    uint64_t    frames_replayed     = 0;
    uint64_t    corrupt_offset      = 0;
    std::string tail_reason;        // "OK" | "NODATA:torn-tail"
    std::string index_reason;       // "OK" | "NODATA:index-missing" | "RED:index-corrupt" | ...
    std::string corruption_reason;  // "" | "RED:*"
    std::string detail;             // non-secret diagnostic text (I/O detail)
};

// -----------------------------------------------------------------------------
// File I/O seam (default POSIX implementation; overridable for fault injection)
// -----------------------------------------------------------------------------

enum class SyncMode : uint8_t {
    None = 0,
    Data = 1, // fdatasync
    Full = 2, // fsync
};

class FileIo {
public:
    virtual ~FileIo() = default;

    virtual bool exists(const std::string & path, bool & out_exists, std::string & err) = 0;
    virtual bool make_dir(const std::string & path, std::string & err) = 0;
    virtual bool file_size(const std::string & path, uint64_t & out_size, std::string & err) = 0;

    // Bounded whole-file read: fails if the file exceeds max_bytes.
    virtual bool read_file(const std::string & path, uint64_t max_bytes,
                           std::vector<uint8_t> & out, std::string & err) = 0;

    // Bounded exact range read (pread).
    virtual bool read_file_range(const std::string & path, uint64_t offset, uint64_t len,
                                 std::vector<uint8_t> & out, std::string & err) = 0;

    // Append bytes at EOF, optionally syncing.
    virtual bool append_file(const std::string & path, const uint8_t * data, size_t len,
                             SyncMode sync, std::string & err) = 0;

    // Atomic replace: write <path>.tmp, fsync temp, rename over <path>, fsync dir.
    virtual bool write_file_atomic(const std::string & path, const uint8_t * data, size_t len,
                                   std::string & err) = 0;

    virtual bool truncate_file(const std::string & path, uint64_t size, std::string & err) = 0;
    virtual bool remove_file(const std::string & path, std::string & err) = 0;
};

class PosixFileIo : public FileIo {
public:
    bool exists(const std::string & path, bool & out_exists, std::string & err) override;
    bool make_dir(const std::string & path, std::string & err) override;
    bool file_size(const std::string & path, uint64_t & out_size, std::string & err) override;
    bool read_file(const std::string & path, uint64_t max_bytes,
                   std::vector<uint8_t> & out, std::string & err) override;
    bool read_file_range(const std::string & path, uint64_t offset, uint64_t len,
                         std::vector<uint8_t> & out, std::string & err) override;
    bool append_file(const std::string & path, const uint8_t * data, size_t len,
                     SyncMode sync, std::string & err) override;
    bool write_file_atomic(const std::string & path, const uint8_t * data, size_t len,
                           std::string & err) override;
    bool truncate_file(const std::string & path, uint64_t size, std::string & err) override;
    bool remove_file(const std::string & path, std::string & err) override;
};

// -----------------------------------------------------------------------------
// Public entry metadata, operation results and receipts
// -----------------------------------------------------------------------------

struct EntryInfo {
    std::string  key;
    Ownership    ownership;
    ArtifactKind kind          = ArtifactKind::Artifact;
    uint32_t     refs          = 0;
    uint64_t     seq           = 0;
    uint64_t     offset        = 0;
    uint64_t     frame_bytes   = 0;
    uint64_t     payload_bytes = 0;
    uint32_t     payload_crc32 = 0;
    Digest       payload_sha256{};
};

struct PutResult {
    Status    status;
    bool      replaced    = false;
    uint64_t  offset      = 0;
    uint64_t  frame_bytes = 0;
    EntryInfo info;
};

struct RefResult {
    Status   status;
    uint32_t refs = 0;
};

struct CompactResult {
    Status      status;
    uint64_t    frames_before = 0;
    uint64_t    frames_after  = 0;
    uint64_t    bytes_before  = 0;
    uint64_t    bytes_after   = 0;
    uint64_t    live_blocks   = 0;
    std::string state_digest;
    std::string index_digest;
};

struct RebuildResult {
    Status          status;
    RecoveryReport  recovery;
    uint64_t        frames_replayed = 0;
    uint64_t        live_blocks     = 0;
    uint64_t        journal_bytes   = 0;
    std::string     state_digest;
    std::string     index_digest;
};

struct Receipt {
    std::string state_digest;
    std::string index_digest;
    uint64_t    journal_bytes  = 0;
    uint64_t    frame_count    = 0;
    uint64_t    live_blocks    = 0;
    uint64_t    live_bytes     = 0;
    uint64_t    last_seq       = 0;
    std::string canonical_text; // text hashed for self_digest
    std::string self_digest;    // SHA-256(canonical_text), lowercase hex
};

// -----------------------------------------------------------------------------
// Store
// -----------------------------------------------------------------------------

class KvCacheStore;

struct OpenResult {
    Status                       status;
    std::unique_ptr<KvCacheStore> store;
    RecoveryReport               recovery;
};

class KvCacheStore {
public:
    ~KvCacheStore();
    KvCacheStore(const KvCacheStore &) = delete;
    KvCacheStore & operator=(const KvCacheStore &) = delete;

    // Opens or creates the store in cfg.root_dir. io==nullptr selects PosixFileIo.
    static OpenResult open(const Config & cfg,
                           const OpenOptions & opts = OpenOptions(),
                           FileIo * io = nullptr);

    // Append a Put record (initial refcount 1). Same key may be overwritten only
    // by the same ownership tags.
    PutResult put(const Ownership & ownership, const std::string & key,
                  ArtifactKind kind, const std::vector<uint8_t> & payload);

    // Verify the on-disk frame and return its payload.
    Status get(const Ownership & access, const std::string & key,
               std::vector<uint8_t> & payload_out, EntryInfo * info_out = nullptr) const;

    // Metadata only (no payload read).
    Status info(const Ownership & access, const std::string & key,
                EntryInfo & info_out) const;

    // Deterministic sorted-by-key list restricted to exact ownership match.
    Status list(const Ownership & access, std::vector<EntryInfo> & out) const;

    // Append a Tombstone record; key must exist and ownership must match.
    Status remove(const Ownership & access, const std::string & key,
                  uint64_t * tombstone_offset = nullptr);

    RefResult retain(const Ownership & access, const std::string & key, uint32_t delta = 1);
    RefResult release(const Ownership & access, const std::string & key, uint32_t delta = 1);

    // Rewrite live records in sorted-key order via atomic replacement.
    CompactResult compact();

    // Replay the journal from disk, replace in-memory state, rewrite index.
    RebuildResult rebuild_index();

    // Persist the current canonical index snapshot (atomic).
    Status flush_index();

    // Flush index and mark closed.
    Status close();

    bool closed() const noexcept;
    bool poisoned() const noexcept;
    bool index_dirty() const noexcept;

    const RecoveryReport & recovery() const noexcept;

    std::string state_digest() const;
    std::string index_digest() const;
    Receipt receipt() const;

    uint64_t journal_bytes() const noexcept;
    uint64_t frame_count() const noexcept;
    uint64_t live_blocks() const noexcept;
    uint64_t live_bytes() const noexcept;
    uint64_t last_seq() const noexcept;
    uint64_t session_live_bytes(const std::string & session) const;

private:
    explicit KvCacheStore();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Deterministic primitives (public for wire/receipt verification and tests)
// -----------------------------------------------------------------------------

uint32_t crc32_ieee(const uint8_t * data, size_t len) noexcept;
Digest sha256(const uint8_t * data, size_t len) noexcept;
Digest sha256_empty() noexcept;
std::string digest_hex(const Digest & digest);

} // namespace kv_cache_store
} // namespace cyber_llama
