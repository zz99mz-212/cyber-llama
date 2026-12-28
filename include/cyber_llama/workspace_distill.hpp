#pragma once

// -----------------------------------------------------------------------------
// Rights-gated workspace distillation dataset/protocol prototype
// (cyber-llama, clean-room, C++17).
//
// This module is a deterministic, I/O-bounded policy and dataset-construction
// layer. It never calls a model, never trains, and never emits source bytes:
// task records carry evidence *references* (source id, relative path, content
// SHA-256, span) plus a canonical manifest/receipt. Source content is read only
// from roots that the rights registry classifies as exportable.
//
// Laws mirrored from cyber-harness / cyber-llama AGENTS.md:
//   * Rights default-deny. Unknown, unlicensed, quarantined or proprietary
//     material is never exported, packed or trained on.
//   * Typed absence. Missing/denied data is NODATA:<reason>, never a zero, an
//     empty success or a guess.
//   * No secrets in the tree. Secret findings are span offsets + span hashes;
//     plaintext secret bytes are never stored in a finding, record or manifest.
//   * No claim without a receipt. The manifest is SHA-256 sealed and the
//     receipt binds dataset bytes + manifest bytes.
//
// Everything here is synthetic-fixture testable; the module makes no claim
// about real training data or model quality.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace distill {

// SHA-256 (FIPS 180-4), lowercase hex. Used for content binding, dedup keys,
// provenance and canonical manifest digests.
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// 1. Rights-gated source root registry
// -----------------------------------------------------------------------------

enum class RightsBasis : std::uint8_t {
    Unknown         = 0,
    OwnerAuthorized = 1,
    Permissive      = 2,
    Proprietary     = 3,
    NoLicense       = 4,
    PublicDomain    = 5,
    OperatorOwned   = 6,
};
const char * rights_basis_name(RightsBasis basis) noexcept;

// A source root is described by metadata only. `root` is a filesystem path;
// it is never copied into a dataset record or manifest.
struct SourceRootSpec {
    std::string id;
    std::string root;
    std::string license_id;                  // SPDX id or "unknown"/"none"/"proprietary"
    RightsBasis basis           = RightsBasis::Unknown;
    bool        owner_authorized = false;    // explicit operator authorization
    bool        proprietary      = false;    // commercial/proprietary material
    bool        quarantined      = false;
    std::string quarantine_reason;
};

enum class SourceDisposition : std::uint8_t {
    Accepted    = 0,
    Denied      = 1,
    Quarantined = 2,
    NoLicense   = 3,
    Unknown     = 4,
    Duplicate   = 5,
};
const char * source_disposition_name(SourceDisposition disposition) noexcept;

class SecretScanner; // defined in section 3

struct SourceClassification {
    std::string       id;
    std::string       license_id;
    SourceDisposition disposition = SourceDisposition::Denied;
    RightsBasis       basis       = RightsBasis::Unknown;
    bool              exportable  = false;
    std::string       reason; // typed: "OK:..." or "NODATA:<reason>"
};

class SourceRegistry {
public:
    void add(SourceRootSpec spec);
    const SourceRootSpec * find(std::string_view id) const;
    std::size_t size() const noexcept;

    // Classify every registered root, sorted by id. Duplicate ids are denied
    // after the first occurrence. When `scanner` is non-null the metadata is
    // secret-scanned; a finding denies the source without echoing the secret.
    std::vector<SourceClassification> classify(const SecretScanner * scanner = nullptr) const;

    // Classify one spec in isolation (no duplicate-id handling).
    SourceClassification classify_one(const SourceRootSpec & spec,
                                      const SecretScanner * scanner = nullptr) const;

private:
    std::vector<SourceRootSpec> roots_;
};

// -----------------------------------------------------------------------------
// 2. Deterministic, allowlisted file walker
// -----------------------------------------------------------------------------

struct WalkConfig {
    // Empty allowlist means "allow every extension".
    std::vector<std::string> extension_allowlist = {
        ".md", ".txt", ".h", ".hpp", ".cpp", ".c", ".py",
        ".json", ".jsonl", ".tsv", ".yaml", ".yml", ".toml",
    };
    std::vector<std::string> excluded_dir_names = {
        ".git", "build", "node_modules", ".venv", "__pycache__", "vendor",
    };
    std::uint64_t max_file_bytes = 1024 * 1024;
    bool          include_hidden = false;
};

enum class WalkStatus : std::uint8_t { Ok = 0, Skipped = 1, Empty = 2, Error = 3 };
const char * walk_status_name(WalkStatus status) noexcept;

struct WalkEntry {
    std::string source_id;
    std::string rel_path;        // generic '/'-separated path, relative to root
    std::string extension;       // lowercase, including the dot
    std::uint64_t size = 0;
    std::string content_sha256;
    // Populated ONLY for Ok entries walked from an accepted root.
    std::string content;
    WalkStatus  status = WalkStatus::Ok;
    std::string reason;          // typed "SKIP:..." / "NODATA:..."
};

struct WalkResult {
    std::vector<WalkEntry>   entries; // sorted by rel_path
    std::vector<std::string> nodata;  // source-level typed absence
};

// Deterministic recursive walk: lexicographic rel-path order, no symlink
// following, excluded directories pruned, hidden entries skipped unless
// configured, extension allowlist and byte cap enforced.
WalkResult walk_source_root(const SourceRootSpec & root, const WalkConfig & config);

// -----------------------------------------------------------------------------
// 3. Secret scanner interface (span-only findings, no plaintext output)
// -----------------------------------------------------------------------------

struct SecretSpan {
    std::string   rule;
    std::size_t   begin = 0;
    std::size_t   end   = 0;
    std::uint32_t line  = 1;
    std::string   span_sha256; // SHA-256 of the matched bytes, never the bytes
};

struct SecretScanResult {
    bool                     clean = true;
    std::vector<SecretSpan>  spans;
    std::string              redacted; // content with spans replaced by markers
    std::string              reason;   // "OK:clean" or "REDACTED:<n>"
};

class SecretScanner {
public:
    virtual ~SecretScanner() = default;
    virtual SecretScanResult scan(std::string_view content) const = 0;
};

// Built-in deterministic rule scanner: PEM private-key headers, cloud/API
// token prefixes and key/value credential assignments. Overlapping spans are
// resolved by rule specificity; the longest specific span wins.
class RuleSecretScanner final : public SecretScanner {
public:
    SecretScanResult scan(std::string_view content) const override;
};

enum class SecretPolicy : std::uint8_t { Redact = 0, SkipFile = 1 };
const char * secret_policy_name(SecretPolicy policy) noexcept;

// -----------------------------------------------------------------------------
// 4. Content hashing / exact dedup
// -----------------------------------------------------------------------------

struct PreparedFile {
    std::string              source_id;
    std::string              rel_path;
    std::string              extension;
    std::uint64_t            size = 0;              // post-redaction size
    std::string              content_sha256;        // post-redaction hash
    std::vector<std::string> redactions;            // rule names only
};

struct DedupGroup {
    std::string              content_sha256;
    std::string              kept;    // "source_id/rel_path"
    std::vector<std::string> dropped; // "source_id/rel_path"
};

struct DedupResult {
    std::vector<PreparedFile> kept;
    std::vector<DedupGroup>   groups; // sorted by content hash
    std::uint32_t             dropped = 0;
};

// Exact-content dedup, deterministic: files are ordered by
// (source_id, rel_path) and the first occurrence of each SHA-256 is kept.
DedupResult deduplicate(std::vector<PreparedFile> files);

// -----------------------------------------------------------------------------
// 5. Contamination-safe split grouping
// -----------------------------------------------------------------------------

enum class GroupMode : std::uint8_t { Repository = 0, TopDirectory = 1, File = 2 };
const char * group_mode_name(GroupMode mode) noexcept;

struct SplitConfig {
    GroupMode     group_mode   = GroupMode::Repository;
    std::uint32_t eval_percent = 20; // clamped to [0,100]
    std::string   salt         = "workspace-distill-v1";
};

enum class SplitKind : std::uint8_t { Train = 0, Eval = 1 };
const char * split_kind_name(SplitKind split) noexcept;

struct SplitAssignment {
    std::string              group_key;
    SplitKind                split = SplitKind::Train;
    std::uint32_t            bucket = 0; // 0..99
    std::vector<std::string> members;    // "source_id/rel_path"
};

// Every member of a group is assigned to exactly one split, so a repository
// (or directory/file group) can never leak across train/eval boundaries.
std::vector<SplitAssignment> assign_splits(const std::vector<PreparedFile> & files,
                                           const SplitConfig & config);

// -----------------------------------------------------------------------------
// 6. Deterministic task record schema
// -----------------------------------------------------------------------------

enum class GraderKind : std::uint8_t {
    SchemaValid = 0,
    ExactMatch  = 1,
    Rubric      = 2,
    UnitTest    = 3,
    HumanReview = 4,
    NoData      = 5,
};
const char * grader_kind_name(GraderKind grader) noexcept;

struct EvidenceRef {
    std::string   source_id;
    std::string   rel_path;
    std::string   sha256;
    std::uint32_t span_begin = 0;
    std::uint32_t span_end   = 0;
};

struct TaskRecord {
    std::string              record_id;
    std::string              source_id;
    std::string              rel_path;
    SplitKind                split = SplitKind::Train;
    std::string              group;
    std::string              prompt;
    std::vector<EvidenceRef> evidence;
    GraderKind               grader = GraderKind::SchemaValid;
    std::string              expected_behavior;
    std::string              provenance_sha256;
    std::string              content_sha256;
    std::string              license_id;
    std::string              rights_basis;
    std::vector<std::string> redactions;
    std::string              nodata; // MUST be empty for a real record
};

struct TaskConfig {
    bool       grader_by_extension = true;
    GraderKind default_grader      = GraderKind::SchemaValid;
};

// Builds one record per prepared file from an accepted root. No record is
// fabricated for a file that was not walked, denied, quarantined, skipped,
// redacted away or deduplicated.
std::vector<TaskRecord> build_task_records(const std::vector<PreparedFile> & files,
                                           const std::vector<SplitAssignment> & assignments,
                                           const SourceRegistry & registry,
                                           const TaskConfig & config = TaskConfig{});

// Canonical one-object-per-line JSONL. Key order is fixed and documented; no
// floats, no locale dependence, no source content.
std::string record_to_json(const TaskRecord & record);
std::string canonical_jsonl(const std::vector<TaskRecord> & records);

// -----------------------------------------------------------------------------
// 7. Manifest, receipt and verification
// -----------------------------------------------------------------------------

struct RightsLedgerEntry {
    std::string source_id;
    std::string license_id;
    std::string rights_basis;
    std::string disposition;
    std::string reason;
};

struct SplitManifest {
    std::string              split; // "train" or "eval"
    std::uint32_t            record_count = 0;
    std::vector<std::string> record_ids;       // curriculum order
    std::string              records_sha256;   // over that split's JSONL
};

struct DatasetManifest {
    std::string                    schema = "cyber-llama.workspace-distill.manifest.v1";
    std::string                    dataset_id;
    std::uint32_t                  record_count = 0;
    std::uint32_t                  train_count  = 0;
    std::uint32_t                  eval_count   = 0;
    std::uint32_t                  duplicate_count = 0;
    std::uint32_t                  source_count = 0;
    std::uint32_t                  accepted_sources = 0;
    std::vector<RightsLedgerEntry> rights_ledger; // sorted by source id
    std::vector<SplitManifest>     splits;        // train then eval
    std::vector<std::string>       nodata;        // sorted unique
    std::string                    dataset_sha256;
    std::string                    manifest_sha256;
};

// Canonical manifest JSON without the manifest_sha256 field (the sealed body).
std::string manifest_body_json(const DatasetManifest & manifest);
// Canonical manifest JSON including manifest_sha256.
std::string manifest_to_json(const DatasetManifest & manifest);
// Sets dataset_sha256 from `jsonl` and manifest_sha256 from the canonical body.
void seal_manifest(DatasetManifest & manifest, const std::string & jsonl);

struct DistillReceipt {
    std::string              schema = "cyber-llama.workspace-distill.receipt.v1";
    std::string              dataset_id;
    std::string              manifest_sha256;
    std::string              dataset_sha256;
    std::uint32_t            record_count = 0;
    std::uint32_t            train_count  = 0;
    std::uint32_t            eval_count   = 0;
    std::uint32_t            duplicate_count = 0;
    std::vector<std::string> nodata;
};

DistillReceipt make_receipt(const DatasetManifest & manifest);
std::string receipt_to_json(const DistillReceipt & receipt);

struct LeakCheck {
    bool                     clean = true;
    std::vector<std::string> leaks; // typed identifiers, never content
};
LeakCheck check_split_isolation(const std::vector<TaskRecord> & records);

struct VerifyResult {
    bool                     ok = false;
    std::vector<std::string> checks;   // "PASS:<check>"
    std::vector<std::string> failures; // "FAIL:<check>"
};
VerifyResult verify_dataset(const DatasetManifest & manifest,
                            const std::vector<TaskRecord> & records,
                            const std::string & jsonl);

// -----------------------------------------------------------------------------
// 8. End-to-end prototype pipeline
// -----------------------------------------------------------------------------

struct ExcludedFile {
    std::string source_id;
    std::string rel_path;
    std::string reason; // typed, never content
};

struct DistillConfig {
    WalkConfig   walk;
    SplitConfig  split;
    TaskConfig   task;
    SecretPolicy secret_policy = SecretPolicy::Redact;
    std::uint32_t max_records  = 0; // 0 = unlimited
    std::string  dataset_id    = "workspace-distill";
};

struct DistillResult {
    std::vector<TaskRecord>   records;  // curriculum order: train then eval
    std::vector<ExcludedFile> excluded; // sorted
    std::vector<std::string>  nodata;   // sorted unique
    std::vector<std::string>  failures; // fail-closed conditions
    DatasetManifest           manifest;
    std::string               jsonl;
    DistillReceipt            receipt;
};

DistillResult distill_workspace(const std::vector<SourceRootSpec> & roots,
                                const DistillConfig & config,
                                const SecretScanner * scanner = nullptr);

} // namespace distill
} // namespace cyber_llama
