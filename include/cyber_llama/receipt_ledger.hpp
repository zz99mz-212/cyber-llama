// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module receipt_ledger; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic append-only SHA-chain receipt ledger prototype
// (clean-room, R162).
//
// Standalone, model-agnostic C++17 prototype for recording inference,
// benchmark and self-check rows as a hash-chained, append-only ledger.
//
// Properties enforced by this module:
//   * canonical row schema: seq/index, kind, suite, status, NODATA/RED reason,
//     payload SHA-256 (the payload itself is never stored), prev receipt
//     SHA-256, receipt SHA-256, logical timestamp and optional wall timestamp;
//   * deterministic genesis anchor (no wall clock, no randomness);
//   * append computes the chain link from the current head and a monotonically
//     increasing logical clock; the optional wall timestamp is caller supplied;
//   * verification walks every row and reports typed OK / NODATA / RED for
//     absent, malformed, invalid, truncated, tampered, reordered, deleted
//     (gap), duplicated and chain-broken rows, with optional expected-head and
//     expected-row-count pinning so tail truncation is detectable;
//   * canonical JSONL export/import, bounded by row count, total bytes and
//     per-row bytes, with strict duplicate-key / unknown-key rejection;
//   * segment rotation and retention anchored at the pruned head: the retained
//     tail stays fully verifiable and the pruned prefix is reported as a
//     committed-but-not-reverified prefix (never silently lost);
//   * an independent verify CLI/helper (`verify_jsonl_cli`) plus an optional
//     standalone `main` compiled with -DCYBER_RECEIPT_LEDGER_CLI_MAIN;
//   * a matched plain-list no-chain control (`PlainList`) using the same row
//     schema and the same row-local digest, which demonstrates that reorder,
//     deletion, duplication and receipt-recomputed tampering go undetected
//     without the chain.
//
// There is NO randomness, wall clock in the ledger, filesystem, network,
// llama/ggml header, GPU or external library dependency. SHA-256 is a
// self-contained FIPS 180-4 implementation. All arithmetic is classical scalar
// CPU logic: no quantum, plasma or physical-spacetime claim is made. Test
// fixtures in the accompanying unit test are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace receipt_ledger {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::string_view kSchemaId = "cyber-llama-receipt-ledger/1";
inline constexpr std::string_view kGenesisLabel =
    "cyber-llama-receipt-ledger:v1:genesis";
inline constexpr size_t kSha256HexBytes = 64u;
inline constexpr uint64_t kNoExpectedRows =
    std::numeric_limits<uint64_t>::max();

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // Tail verified, but an older committed prefix was pruned by retention.
    OkAnchored = 1,
    NoDataAbsent = -1,
    NoDataEmpty = -2,
    NoDataMalformed = -3,
    NoDataTruncated = -4,
    NoDataLimit = -5,
    NoDataInvalidRow = -6,
    RedTamper = -10,
    RedGap = -11,
    RedReorder = -12,
    RedDuplicate = -13,
    RedChainBreak = -14,
    RedGenesis = -15,
    RedTruncated = -16,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "OK:anchored-tail", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// Row-level outcome stored inside a receipt row.
enum class RowStatus : int32_t {
    Ok = 0,
    Skipped = 1,
    NoData = -1,
    Red = -2,
};

const char * row_status_name(RowStatus status) noexcept;
bool row_status_from_name(std::string_view name, RowStatus * out) noexcept;
// "OK", "SKIP:<reason>", "NODATA:<reason>" or "RED:<reason>".
std::string row_status_token(RowStatus status, std::string_view reason);

// ---------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------

struct Limits {
    uint32_t max_rows = 4096u;              // >= 1
    size_t max_jsonl_bytes = 1u << 20;      // 1 MiB
    size_t max_row_json_bytes = 1024u;      // one exported row line
    size_t max_kind_bytes = 64u;
    size_t max_suite_bytes = 64u;
    size_t max_reason_bytes = 64u;
    size_t max_ts_wall_bytes = 32u;
    uint32_t max_segments = 256u;           // rotation bound
};

// ---------------------------------------------------------------------------
// Row schema
// ---------------------------------------------------------------------------

struct Row {
    uint64_t seq = 0u;              // dense index within the chain
    std::string kind;              // e.g. "inference", "benchmark", "self-check"
    std::string suite;             // optional suite/group label
    RowStatus status = RowStatus::Ok;
    std::string reason;            // required for NoData/Red/Skipped, empty for Ok
    std::string payload_sha256;    // SHA-256 of the caller payload (never stored)
    std::string prev_receipt_sha256; // previous row receipt or genesis anchor
    std::string receipt_sha256;    // SHA-256 of the canonical row preimage
    uint64_t ts_logical = 0u;      // monotonic logical clock (hashed)
    std::string ts_wall;           // optional caller wall stamp (hashed if set)
};

// Lowercase 64-character SHA-256 hex digest.
bool is_hex_sha256(std::string_view value) noexcept;

// Self-contained FIPS 180-4 SHA-256, lowercase hex.
std::string sha256_hex(std::string_view data);

// Deterministic chain anchor: SHA-256 of kGenesisLabel.
std::string genesis_sha256();

// Canonical JSON preimage of a row (everything except receipt_sha256).
std::string canonical_row_preimage(const Row & row);

// Canonical JSON of a full row (preimage fields + receipt_sha256).
std::string row_json(const Row & row);

// SHA-256 of canonical_row_preimage(row). This is the row-local digest.
std::string compute_row_receipt_sha256(const Row & row);

// Validate field shapes, bounded lengths and status/reason consistency.
// On failure returns false and, when non-null, sets *reason to a short detail
// such as "kind" or "reason-missing".
bool validate_row(const Row & row, const Limits & limits,
                  std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Append
// ---------------------------------------------------------------------------

struct AppendInput {
    std::string kind;
    std::string suite;
    RowStatus status = RowStatus::Ok;
    std::string reason;
    std::string payload; // hashed only; never persisted by this module
    std::string ts_wall; // optional
};

struct AppendResult {
    Status status = Status::NoDataInvalidRow;
    std::string reason = "NODATA:invalid-row";
    Row row;
};

struct Ledger {
    Limits limits;
    std::vector<Row> rows;
    uint64_t next_logical = 0u;

    // Genesis when empty, otherwise the last row receipt.
    std::string head_sha256() const;
};

// Append one row. The row's seq is rows.size(), prev is the current head,
// payload_sha256 is SHA-256 of the payload and ts_logical is next_logical.
AppendResult append(Ledger & ledger, const AppendInput & input);

// ---------------------------------------------------------------------------
// Verify
// ---------------------------------------------------------------------------

struct VerifyOptions {
    Limits limits;
    // Empty means the deterministic genesis anchor.
    std::string anchor_prev;
    // Empty means unpinned. Set it to detect tail truncation.
    std::string expected_head;
    uint64_t expected_rows = kNoExpectedRows;
    // Expected seq of the first row (0 for a full ledger, pruned+1 for a
    // retained tail).
    uint64_t first_seq = 0u;
    bool allow_empty = true;
};

struct VerifyReport {
    Status status = Status::NoDataEmpty;
    std::string reason = "NODATA:empty";
    std::string detail;
    size_t rows = 0u;
    size_t verified_rows = 0u;
    bool has_bad_seq = false;
    uint64_t first_bad_seq = 0u;
    std::string anchor_prev_sha256;
    std::string genesis_sha256;
    std::string head_sha256;
    bool prefix_pruned = false;
    uint64_t verified_from_seq = 0u;
    uint64_t pruned_through_seq = 0u;
    size_t pruned_rows = 0u;
    std::string pruned_head_sha256;

    bool ok() const noexcept;
    bool red() const noexcept;
    bool nodata() const noexcept;
};

// Verify an arbitrary row slice against anchor_prev (genesis by default).
VerifyReport verify_rows(const std::vector<Row> & rows,
                         const VerifyOptions & options = {});

VerifyReport verify(const Ledger & ledger,
                    const VerifyOptions & options = {});

// ---------------------------------------------------------------------------
// Matched plain-list no-chain control
// ---------------------------------------------------------------------------

// Same row schema, same canonical preimage and same row-local digest, but no
// chain link and no cross-row verification. Every plain row stores the genesis
// anchor in prev_receipt_sha256; plain_verify ignores it, so reorder, deletion,
// duplication and a tamper followed by receipt recomputation are undetected.
// This is a control, not a production path.
struct PlainList {
    Limits limits;
    std::vector<Row> rows;
};

AppendResult plain_append(PlainList & list, const AppendInput & input);
VerifyReport plain_verify(const PlainList & list);

// ---------------------------------------------------------------------------
// JSONL export / import
// ---------------------------------------------------------------------------

struct ExportResult {
    Status status = Status::NoDataEmpty;
    std::string reason = "NODATA:empty";
    std::string text;
    size_t rows = 0u;
};

ExportResult export_jsonl(const std::vector<Row> & rows,
                          const Limits & limits = {});
ExportResult export_jsonl(const Ledger & ledger, const Limits & limits = {});

struct ImportResult {
    Status status = Status::NoDataAbsent;
    std::string reason = "NODATA:absent";
    Ledger ledger;
    VerifyReport verify;
};

// Strict bounded import: canonical object fields only, no duplicate or unknown
// keys, no escapes outside the validated character sets. Parsed rows are then
// chain-verified. On a RED chain the parsed rows are returned for diagnosis but
// the status is RED.
ImportResult import_jsonl(std::string_view text, const Limits & limits = {});

// ---------------------------------------------------------------------------
// Rotation / retention
// ---------------------------------------------------------------------------

struct Segment {
    uint64_t first_seq = 0u;
    uint64_t last_seq = 0u;
    std::string anchor_prev; // head before this segment
    std::string head_sha256; // last receipt in this segment
    std::vector<Row> rows;
};

struct RotateResult {
    Status status = Status::NoDataEmpty;
    std::string reason = "NODATA:empty";
    std::vector<Segment> segments;
};

RotateResult rotate(const Ledger & ledger, uint32_t max_rows_per_segment);

VerifyReport verify_segments(const std::vector<Segment> & segments,
                             const VerifyOptions & options = {});

// A tail retained after pruning old segments. anchor_prev is the pruned head,
// so the retained rows remain fully verifiable even though the prefix cannot
// be re-verified (it is committed, not lost).
struct RetainedLedger {
    Limits limits;
    bool prefix_pruned = false;
    std::string anchor_prev;
    uint64_t pruned_through_seq = 0u;
    size_t pruned_rows = 0u;
    std::string pruned_head_sha256;
    std::vector<Segment> segments;
};

struct RetainResult {
    Status status = Status::NoDataAbsent;
    std::string reason = "NODATA:absent";
    RetainedLedger retained;
};

// keep_last_segments is clamped to [1, segments.size()]: retention never drops
// the newest segment (no lost verification tail).
RetainResult apply_retention(const std::vector<Segment> & segments,
                            size_t keep_last_segments);

VerifyReport verify_retained(const RetainedLedger & retained,
                             const VerifyOptions & options = {});

// ---------------------------------------------------------------------------
// Independent verify CLI / helper
// ---------------------------------------------------------------------------

struct CliResult {
    int exit_code = 2; // 0 OK, 1 RED, 2 NODATA
    std::string json;
};

CliResult verify_jsonl_cli(std::string_view jsonl, const Limits & limits = {});

// Reads at most limits.max_jsonl_bytes + 1 from the stream, writes one JSON
// verdict line and returns the exit code.
int verify_jsonl_cli(std::istream & in, std::ostream & out,
                     const Limits & limits = {});

} // namespace receipt_ledger
} // namespace cyber_llama
