#pragma once

// -----------------------------------------------------------------------------
// Deterministic experience-replay / preference store prototype
// (cyber-llama, clean-room, C++17).
//
// This module is a classical CPU, plan/export-only record store for synthetic
// or rights-cleared inference traces, verifier outcomes and preference pairs.
// It never mutates model weights, never runs inference and never claims a
// quantum speedup.
//
// Laws mirrored from cyber-harness / cyber-llama AGENTS.md:
//   * No claim without a receipt: records are canonical JSON sealed into a
//     SHA-256 hash chain; preference batches and training plans are sealed.
//   * Producer != judge: verified outcomes require a distinct judge identity.
//   * Typed absence: missing outcome/evidence is stored as "NODATA:<reason>",
//     and empty pair/curriculum results return Status::NoData with a reason.
//   * Rights default-deny: quarantined/unknown/proprietary/personal/secret
//     records are rejected before they can enter the store or a preference.
//   * No secrets in the tree: only SHA-256 digests of request/response and
//     evidence content are stored; secret-looking text is redacted to
//     "[REDACTED]" with only span offset/length/span-hash retained.
//
// Persistence is an append-only JSONL log with an atomic rewrite only for
// bounded-capacity eviction and explicit checkpoint rollback. A full-log
// truncation cannot be detected without an externally anchored receipt.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace experience {

constexpr uint32_t kExperienceStoreSchema = 1;
constexpr uint32_t kExperienceStoreAbiVersion = 1;

// Lowercase 64-character SHA-256 hex digest. Self-contained clean-room
// implementation used for content, chain, pair and plan sealing.
std::string sha256_hex(std::string_view data);
bool        is_sha256_hex(std::string_view value) noexcept;
std::string no_data(std::string_view reason);

enum class Status : std::uint8_t {
    Ok = 0,
    NoData,
    Invalid,
    Rejected,
    Duplicate,
    Contaminated,
    Tampered,
    NotFound,
    IoError,
    UnsupportedVersion,
};
const char * status_name(Status status) noexcept;
bool         status_ok(Status status) noexcept;

// -----------------------------------------------------------------------------
// 1. Typed vocabularies
// -----------------------------------------------------------------------------

enum class OutcomeStatus : std::uint8_t {
    Missing = 0,      // persisted as "NODATA:missing-outcome"
    Unverified = 1,   // persisted as "unverified"
    VerifiedSuccess = 2,
    VerifiedFailure = 3,
};
const char * outcome_status_name(OutcomeStatus status) noexcept;

enum class FailureClass : std::uint8_t {
    None = 0,
    WrongAnswer,
    Timeout,
    ToolError,
    ParseError,
    SafetyBlocked,
    ResourceLimit,
    Unknown,
};
const char * failure_class_name(FailureClass failure_class) noexcept;

enum class EvidenceKind : std::uint8_t {
    SourceSpan = 0,
    TestOutput,
    VerifierLog,
    Citation,
    Other,
};
const char * evidence_kind_name(EvidenceKind kind) noexcept;

enum class Split : std::uint8_t { Train = 0, Eval, Test, Unknown };
const char * split_name(Split split) noexcept;

enum class Role : std::uint8_t { Normal = 0, Control = 1 };
const char * role_name(Role role) noexcept;

enum class RightsBasis : std::uint8_t {
    Unknown = 0,
    OwnerAuthorized = 1,
    PublicDomain = 2,
    Permissive = 3,
    Proprietary = 4,
    NoLicense = 5,
    Quarantined = 6,
};
const char * rights_basis_name(RightsBasis basis) noexcept;

struct RightsFlags {
    RightsBasis basis = RightsBasis::Unknown;
    bool        owner_authorized = false;
    bool        exportable = false;
    bool        quarantined = false;
    std::string quarantine_reason;
};

struct PrivacyFlags {
    bool contains_personal_data = false;
    bool contains_secret_material = false;
    bool synthetic_only = true;
};

// Default-deny: explicit exportable flag, an allowed basis, no quarantine and
// no personal/secret privacy flag. `rights_exportable` only evaluates rights.
bool rights_exportable(const RightsFlags & rights) noexcept;

// -----------------------------------------------------------------------------
// 2. Secret redaction (no plaintext secret is ever returned in a finding)
// -----------------------------------------------------------------------------

struct SecretFinding {
    std::uint32_t offset = 0;
    std::uint32_t length = 0;
    std::string   span_sha256; // hash of the matched secret bytes only
    std::string   kind;
};

struct RedactionResult {
    std::string text;
    std::uint32_t redacted_count = 0;
    std::vector<SecretFinding> findings;
    bool had_secret() const noexcept { return redacted_count != 0; }
};

RedactionResult redact_string(std::string_view input);

// -----------------------------------------------------------------------------
// 3. Trace record schema
// -----------------------------------------------------------------------------

struct EvidenceRef {
    std::string  id;
    EvidenceKind kind = EvidenceKind::Other;
    std::string  content_sha256; // required 64-hex
    std::string  source_ref;     // relative path / URI / citation key, scrubbed
    bool         verified = false;
};

struct Outcome {
    OutcomeStatus status = OutcomeStatus::Missing;
    FailureClass  failure_class = FailureClass::None;
    bool          verifier_verified = false;
    std::string   verifier_ref; // optional verifier log ref / hash, scrubbed
};

struct TraceRecordInput {
    std::string request_hash;  // sha256 hex of raw request (raw never stored)
    std::string response_hash; // sha256 hex of raw response (raw never stored)
    std::string task_id;
    std::string producer_id;
    std::string judge_id;
    Outcome     outcome;
    std::uint64_t timestamp = 0;
    std::uint64_t epoch = 0;
    Split split = Split::Train;
    Role  role = Role::Normal;
    std::vector<EvidenceRef> evidence;
    std::vector<EvidenceRef> citations;
    RightsFlags  rights;
    PrivacyFlags privacy;
    std::string failure_detail_ref;
};

struct StoredRecord {
    std::uint64_t seq = 0;
    std::string prev_hash;
    std::string record_hash;  // chain hash
    std::string content_hash; // sha256(canonical_json)
    std::string canonical_json;

    std::string request_hash;
    std::string response_hash;
    std::string task_id;
    std::string producer_id;
    std::string judge_id;
    OutcomeStatus outcome_status = OutcomeStatus::Missing;
    FailureClass  failure_class = FailureClass::None;
    bool          verifier_verified = false;
    std::string   verifier_ref;
    std::uint64_t timestamp = 0;
    std::uint64_t epoch = 0;
    Split split = Split::Train;
    Role  role = Role::Normal;
    std::vector<EvidenceRef> evidence;
    std::vector<EvidenceRef> citations;
    RightsFlags  rights;
    PrivacyFlags privacy;
    std::string  failure_detail_ref;
    std::uint32_t redaction_count = 0;
    std::vector<std::string> redaction_hashes;
};

struct StoreConfig {
    std::size_t max_records = 0; // 0 = unbounded
    std::uint32_t store_version = 1;
};

struct Checkpoint {
    std::uint64_t seq = 0;
    std::string hash;
};

struct VerifyReport {
    bool          ok = false;
    Status        status = Status::NoData;
    std::size_t   checked = 0;
    std::uint64_t first_bad_seq = 0;
    std::uint64_t head_seq = 0;
    std::string   head_hash;
    std::string   detail;
};

// -----------------------------------------------------------------------------
// 4. Append-only store
// -----------------------------------------------------------------------------

class ExperienceStore {
public:
    ExperienceStore();
    explicit ExperienceStore(StoreConfig config);

    // Opens/verifies an existing log, or prepares a new one if the path does
    // not exist yet. Empty path = in-memory only. Fails closed on tamper,
    // malformed data or unsupported schema/store version.
    Status open(const std::string & path, std::string * detail = nullptr);

    // Validates rights/privacy/evidence, scrubs secrets, checks dedup and
    // cross-split contamination, seals the chain and persists (or evicts if
    // max_records is exceeded).
    Status append(const TraceRecordInput & input,
                  StoredRecord * out_record = nullptr,
                  std::string * detail = nullptr);

    // Roll back to a previously issued checkpoint. Checkpoints older than the
    // evicted base are NotFound. Rewrites the log atomically and bumps revision.
    Status rollback(const Checkpoint & checkpoint, std::string * detail = nullptr);

    Checkpoint checkpoint() const;
    VerifyReport verify() const;

    const std::vector<StoredRecord> & records() const noexcept { return records_; }
    std::size_t   size() const noexcept { return records_.size(); }
    std::uint64_t base_seq() const noexcept { return base_seq_; }
    const std::string & base_hash() const noexcept { return base_hash_; }
    std::uint64_t evicted_count() const noexcept { return evicted_count_; }
    std::uint64_t revision() const noexcept { return revision_; }
    std::uint32_t store_version() const noexcept { return config_.store_version; }
    std::size_t   max_records() const noexcept { return config_.max_records; }
    const std::string & path() const noexcept { return path_; }
    std::string state_digest() const;

private:
    void reset_all();
    void rebuild_index();
    std::string header_json() const;
    Status write_full(std::string * detail) const;
    Status append_line(const std::string & line, std::string * detail) const;
    Status load_file(std::string * detail);

    StoreConfig config_;
    std::string path_;
    bool file_exists_ = false;
    std::string base_hash_;
    std::uint64_t base_seq_ = 0;
    std::uint64_t evicted_count_ = 0;
    std::uint64_t revision_ = 0;
    std::vector<StoredRecord> records_;

    // Live-window dedup / contamination indexes, rebuilt after eviction or
    // rollback so they exactly reflect stored records.
    std::set<std::string> exact_pairs_;
    std::map<std::string, std::set<int>> request_splits_;
    std::map<std::string, std::set<int>> task_splits_;
};

// -----------------------------------------------------------------------------
// 5. Preference-pair construction and deterministic curriculum / plan
// -----------------------------------------------------------------------------

enum class PairType : std::uint8_t { SuccessVsFailure = 0, SuccessVsControl = 1 };
const char * pair_type_name(PairType type) noexcept;

enum class CurriculumStage : std::uint8_t {
    HashShuffled = 0,
    RecentFirst = 1,
    FailureBalanced = 2,
};
const char * curriculum_stage_name(CurriculumStage stage) noexcept;

struct PreferencePair {
    std::string pair_id;
    std::string pair_hash;
    std::string canonical_json;
    PairType pair_type = PairType::SuccessVsFailure;
    std::string request_hash;
    std::string task_id;
    std::string producer_id;
    std::string judge_id;
    Split split = Split::Train;
    std::uint64_t epoch = 0;
    FailureClass rejected_failure_class = FailureClass::None;
    std::string chosen_record_hash;
    std::string rejected_record_hash;
    std::string chosen_content_hash;
    std::string rejected_content_hash;
    std::string chosen_response_hash;
    std::string rejected_response_hash;
    std::string chosen_verifier_ref;
    std::string rejected_verifier_ref;
    std::vector<std::string> evidence_hashes;
};

struct PairConfig {
    bool include_controls = true;
    bool require_same_producer = true;
    bool require_same_judge = true;
    std::uint64_t max_epoch_span = 0; // 0 = unlimited
    std::size_t max_pairs = 0;        // 0 = unlimited
};

struct PairStats {
    std::size_t candidates = 0;
    std::size_t pairs = 0;
    std::size_t skipped_unverified = 0;
    std::size_t skipped_contaminated = 0;
    std::size_t skipped_duplicate = 0;
    std::size_t skipped_pairing = 0;
};

// Only verified-success vs verified-failure (or an explicit Control failure)
// sharing request_hash/task_id/split with verified evidence can form a pair.
Status build_preference_pairs(const ExperienceStore & store,
                              const PairConfig & config,
                              std::vector<PreferencePair> & out,
                              PairStats * stats = nullptr,
                              std::string * detail = nullptr);

struct CurriculumConfig {
    std::uint64_t seed = 0;
    CurriculumStage stage = CurriculumStage::HashShuffled;
    std::size_t limit = 0;  // 0 = all
    std::size_t offset = 0;
    bool allow_control = true;
    bool filter_split = false;
    Split split = Split::Train;
    bool use_epoch_range = false;
    std::uint64_t epoch_min = 0;
    std::uint64_t epoch_max = 0;
};

struct CurriculumBatch {
    std::vector<PreferencePair> pairs;
    std::uint64_t seed = 0;
    CurriculumStage stage = CurriculumStage::HashShuffled;
    std::string batch_hash;
    std::string canonical_json;
};

// Deterministic ordering/scoring from (seed, pair_hash); independent of input
// order. Empty selection returns Status::NoData with a typed reason.
Status build_curriculum(const std::vector<PreferencePair> & pairs,
                        const CurriculumConfig & config,
                        CurriculumBatch & out,
                        std::string * detail = nullptr);

struct TrainingPlan {
    std::uint32_t schema = kExperienceStoreSchema;
    std::uint64_t seed = 0;
    std::uint64_t epoch = 0;
    std::size_t   pair_count = 0;
    bool          weight_update_performed = false;
    std::string   plan_hash;
    std::string   canonical_json;
};

// Export-only plan receipt. Explicitly records weight_update_performed=false
// and weight_update_status="NODATA:weight-update-not-performed".
Status make_training_plan(const std::vector<PreferencePair> & pairs,
                          std::uint64_t seed,
                          std::uint64_t epoch,
                          TrainingPlan & out,
                          std::string * detail = nullptr);

} // namespace experience
} // namespace cyber_llama
