#pragma once

// -----------------------------------------------------------------------------
// R198 clean-room deterministic distillation dataset loader and curriculum
// prototype for cyber-llama (C++17, classical CPU only).
//
// Scope and honesty statement:
//   - This module consumes METADATA-ONLY distillation records and manifests. A
//     record carries identifiers, provenance/rights metadata, token counts and
//     content hashes; it never carries prompt or response text.
//   - Everything here is deterministic classical CPU code. There is no model,
//     no GPU, no network, no clock and no quantum mechanism. No quantum
//     speedup is claimed.
//   - Fail-closed result tokens:
//       Ok       -> "OBSERVED"
//       NoData   -> "NODATA:<reason>" (missing path/file/manifest, empty or
//                   insufficient dataset, declared skip, end of stream)
//       Rejected -> "RED:<reason>"    (malformed JSONL/JSON, schema violation,
//                   duplicate id/content, split leak, rights denial,
//                   provenance mismatch, digest/tamper mismatch, oversized
//                   record/file/line, record limit, secret pattern)
//   - Rights default-deny: only owner-authorized, permissive, public-domain and
//     operator-owned bases are exportable. Unknown, proprietary and no-license
//     material is rejected, never packed.
//   - Bounded streaming: the dataset is read line by line and only a light
//     metadata index (ids, hashes, counts, offsets) is retained. Record bodies
//     are re-read on demand by offset. The content text is never held for the
//     whole dataset.
//   - No secrets in the tree: findings are rule names and field names only;
//     matched bytes are never echoed into a token, detail or receipt.
//
// Record JSONL schema (one object per line, fixed canonical key order):
//   schema, record_id, source_id, group, family, split, difficulty,
//   prompt_tokens, response_tokens, license_id, rights_basis,
//   provenance_sha256, tags, content_sha256
//
// Manifest schema (single JSON object, fixed canonical key order):
//   schema, dataset_id, schema_version, record_count, splits, provenance,
//   nodata, dataset_sha256, manifest_sha256
//
// Checkpoint schema (single JSON object):
//   schema, epoch, shard_count, shard_index, seed, curriculum,
//   max_batch_tokens, max_records_per_batch, pad_to_budget, batch_cursor,
//   record_cursor, cursor_sha256, order_sha256, index_sha256, dataset_sha256,
//   checkpoint_sha256
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace curriculum {

// -----------------------------------------------------------------------------
// Shared constants and typed status
// -----------------------------------------------------------------------------

constexpr uint32_t kSchemaVersion = 1u;
constexpr std::size_t kDefaultMaxFileBytes = 64u * 1024u * 1024u;
constexpr std::size_t kHardMaxFileBytes = 1024u * 1024u * 1024u;
constexpr std::size_t kDefaultMaxLineBytes = 1u * 1024u * 1024u;
constexpr std::size_t kDefaultMaxRecords = 1000000u;
constexpr std::size_t kDefaultMaxJsonBytes = 16u * 1024u * 1024u;
constexpr std::size_t kDefaultMaxStringBytes = 4096u;
constexpr std::size_t kMaxJsonDepth = 16u;
constexpr uint64_t kDefaultMaxRecordTokens = 131072u;
constexpr uint64_t kDefaultMaxBatchTokens = 4096u;
constexpr uint64_t kDefaultSeed = 0x9e3779b97f4a7c15ull;

enum class Status : uint8_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(Status status) noexcept;

struct StatusToken {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;

    bool ok() const noexcept { return status == Status::Ok; }
};

StatusToken ok_token(std::string detail = {});
StatusToken nodata_token(std::string reason, std::string detail = {});
StatusToken red_token(std::string reason, std::string detail = {});

// -----------------------------------------------------------------------------
// SHA-256 and provenance/rights vocabulary
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view bytes);
bool is_sha256_hex(std::string_view value) noexcept;

enum class RightsBasis : uint8_t {
    Unknown = 0,
    OwnerAuthorized = 1,
    Permissive = 2,
    Proprietary = 3,
    NoLicense = 4,
    PublicDomain = 5,
    OperatorOwned = 6,
};

const char * rights_basis_name(RightsBasis basis) noexcept;
bool parse_rights_basis(std::string_view name, RightsBasis & out) noexcept;
bool rights_exportable(RightsBasis basis) noexcept;

enum class Disposition : uint8_t {
    Accepted = 0,
    Denied = 1,
    Quarantined = 2,
    NoLicense = 3,
    Unknown = 4,
    Duplicate = 5,
};

const char * disposition_name(Disposition disposition) noexcept;
bool parse_disposition(std::string_view name, Disposition & out) noexcept;

// -----------------------------------------------------------------------------
// Record schema and canonicalization
// -----------------------------------------------------------------------------

struct Record {
    std::string schema;
    std::string record_id;
    std::string source_id;
    std::string group;
    std::string family;
    std::string split;
    uint32_t difficulty = 0; // 0..100
    uint64_t prompt_tokens = 0;
    uint64_t response_tokens = 0;
    std::string license_id;
    std::string rights_basis;
    std::string provenance_sha256;
    std::string content_sha256;
    std::vector<std::string> tags; // sorted unique

    uint64_t token_count() const noexcept { return prompt_tokens + response_tokens; }
};

const char * record_schema() noexcept;
const char * manifest_schema() noexcept;
const char * checkpoint_schema() noexcept;
const char * receipt_schema() noexcept;

std::string canonical_record_body(const Record & record);
std::string canonical_record_json(const Record & record);
// Content identity excludes record identity and provenance: it binds family,
// difficulty, prompt/response token counts and tags. Two records with the same
// content identity share content_sha256 even when their ids or splits differ,
// which is what makes dedup and split-leakage checks meaningful.
std::string canonical_record_content(const Record & record);
std::string record_content_sha256(const Record & record);
std::string provenance_sha256(const std::string & source_id,
                              const std::string & license_id,
                              const std::string & rights_basis);

// Sets provenance_sha256 from the provenance tuple and content_sha256 from the
// canonical body. Does not validate the record.
void seal_record(Record & record);

// -----------------------------------------------------------------------------
// Manifest schema, parsing and sealing
// -----------------------------------------------------------------------------

struct JsonLimits {
    std::size_t max_bytes = kDefaultMaxJsonBytes;
    std::size_t max_depth = kMaxJsonDepth;
    std::size_t max_string_bytes = kDefaultMaxStringBytes;
};

struct SplitEntry {
    std::string split;
    uint64_t record_count = 0;
    std::string records_sha256;
};

struct ProvenanceEntry {
    std::string source_id;
    std::string license_id;
    std::string rights_basis;
    std::string disposition;
    std::string reason;
};

struct Manifest {
    std::string schema;
    std::string dataset_id;
    std::string schema_version;
    uint64_t record_count = 0;
    std::vector<SplitEntry> splits;           // sorted by split name
    std::vector<ProvenanceEntry> provenance; // sorted by source id
    std::vector<std::string> nodata;          // sorted unique
    std::string dataset_sha256;
    std::string manifest_sha256;
};

std::string manifest_body_json(const Manifest & manifest);
std::string manifest_to_json(const Manifest & manifest);
void seal_manifest(Manifest & manifest);

StatusToken parse_manifest_json(std::string_view bytes, Manifest & out,
                                const JsonLimits & limits = JsonLimits{});

StatusToken build_manifest(const std::string & dataset_id,
                           const std::vector<Record> & records,
                           Manifest & out);

// -----------------------------------------------------------------------------
// Dataset index and bounded loader
// -----------------------------------------------------------------------------

struct RecordMeta {
    std::string record_id;
    std::string source_id;
    std::string group;
    std::string family;
    std::string split;
    uint32_t difficulty = 0;
    uint64_t prompt_tokens = 0;
    uint64_t response_tokens = 0;
    std::string content_sha256;
    uint64_t ordinal = 0;     // accepted-record ordinal in file order
    uint64_t byte_offset = 0; // start of the JSONL line
    uint64_t line_bytes = 0;  // raw line length including newline

    uint64_t token_count() const noexcept { return prompt_tokens + response_tokens; }
};

struct DatasetIndex {
    std::string dataset_sha256;
    std::string index_sha256;
    std::vector<RecordMeta> records; // file order
};

struct SplitCount {
    std::string split;
    uint64_t record_count = 0;
};

struct LoadOptions {
    std::string path;          // empty => CYBER_LLAMA_DISTILL_DATA_PATH
    std::string manifest_path; // empty => CYBER_LLAMA_DISTILL_MANIFEST_PATH
    std::string expected_manifest_sha256; // empty => CYBER_LLAMA_DISTILL_MANIFEST_SHA256
    std::string expected_dataset_sha256;  // empty => CYBER_LLAMA_DISTILL_DATASET_SHA256
    std::size_t max_file_bytes = kDefaultMaxFileBytes;
    std::size_t max_line_bytes = kDefaultMaxLineBytes;
    std::size_t max_records = kDefaultMaxRecords;
    uint64_t max_record_tokens = kDefaultMaxRecordTokens;
    uint64_t min_records = 0;
    bool require_manifest = false;
    bool require_split_isolation = true;
    bool require_balanced_splits = false;
    bool allow_blank_lines = false;
    bool allow_empty_splits = false;
    // Skipped records are fully validated but excluded from the index and from
    // manifest counts; each skip is reported as NODATA:record-skipped.
    std::vector<std::string> skip_record_ids;
    std::vector<std::string> allowed_splits = {"train", "eval", "heldout"};
};

struct LoadReport {
    StatusToken result;
    Manifest manifest;
    bool manifest_present = false;
    DatasetIndex index;
    std::vector<SplitCount> split_counts; // sorted by split name
    std::vector<std::string> skipped;      // typed NODATA reasons
    std::vector<std::string> nodata;       // sorted unique
    uint64_t record_count = 0;
    uint64_t skipped_count = 0;
    uint64_t bytes_read = 0;
    std::string resolved_path;
    std::string resolved_manifest_path;
    std::string receipt_json;
    std::string receipt_sha256;

    bool ok() const noexcept { return result.ok(); }
};

// Bounded file load. Explicit path wins over the environment variable.
StatusToken load_dataset(const LoadOptions & options, LoadReport & out);

// Strict in-memory JSONL validation over the same streaming code path.
// `manifest` may be null when only record-level checks are wanted.
StatusToken validate_jsonl(std::string_view jsonl, const Manifest * manifest,
                           const LoadOptions & options, LoadReport & out);

// Re-read one record body by offset and re-verify its id/content digest.
StatusToken read_record(const std::string & path, const RecordMeta & meta,
                        Record & out, const LoadOptions & options = LoadOptions{});

std::string receipt_body_json(const LoadReport & report);
std::string make_receipt_json(const LoadReport & report);

// -----------------------------------------------------------------------------
// Deterministic curriculum, packing and checkpoint iterator
// -----------------------------------------------------------------------------

enum class CurriculumMode : uint8_t {
    Sequential = 0,
    Shuffled = 1,
    LengthBucketed = 2,
    DifficultyRamped = 3,
    FamilyRoundRobin = 4,
    Mixed = 5,
};

const char * curriculum_mode_name(CurriculumMode mode) noexcept;
bool parse_curriculum_mode(std::string_view name, CurriculumMode & out) noexcept;

enum class MaskKind : uint8_t {
    Pad = 0,
    Prompt = 1,
    Response = 2,
};

const char * mask_kind_name(MaskKind kind) noexcept;

struct MaskRun {
    MaskKind kind = MaskKind::Pad;
    uint64_t length = 0;
};

struct PackedSample {
    std::string record_id;
    uint64_t ordinal = 0;
    uint64_t prompt_tokens = 0;
    uint64_t response_tokens = 0;
    uint64_t batch_offset = 0; // token offset within the unpacked batch
};

struct PackedBatch {
    uint64_t batch_index = 0;
    uint32_t epoch = 0;
    uint32_t shard_count = 1;
    uint32_t shard_index = 0;
    uint64_t seed = 0;
    std::string curriculum;
    std::vector<PackedSample> samples;
    std::vector<MaskRun> mask_runs;
    uint64_t token_count = 0;
    uint64_t prompt_tokens = 0;
    uint64_t response_tokens = 0;
    uint64_t pad_tokens = 0;
    std::string batch_sha256;
};

struct IteratorConfig {
    CurriculumMode mode = CurriculumMode::Mixed;
    uint64_t seed = kDefaultSeed;
    bool shuffle = true;
    uint32_t shard_count = 1;
    uint32_t shard_index = 0;
    uint64_t max_batch_tokens = kDefaultMaxBatchTokens;
    uint32_t max_records_per_batch = 0; // 0 = unlimited
    bool pad_to_budget = false;
    uint32_t epoch = 0;
};

struct Checkpoint {
    std::string schema;
    uint32_t epoch = 0;
    uint32_t shard_count = 1;
    uint32_t shard_index = 0;
    uint64_t seed = 0;
    std::string curriculum;
    uint64_t max_batch_tokens = 0;
    uint32_t max_records_per_batch = 0;
    bool pad_to_budget = false;
    uint64_t batch_cursor = 0;  // next batch to emit
    uint64_t record_cursor = 0; // next position in shard order
    std::string cursor_sha256;
    std::string order_sha256;
    std::string index_sha256;
    std::string dataset_sha256;
    std::string checkpoint_sha256;
};

std::string checkpoint_body_json(const Checkpoint & checkpoint);
std::string checkpoint_to_json(const Checkpoint & checkpoint);
StatusToken parse_checkpoint_json(std::string_view bytes, Checkpoint & out,
                                  const JsonLimits & limits = JsonLimits{});

// The iterator never loads record bodies. It orders the metadata index, shards
// it round-robin, packs records atomically under a token budget, and records
// compact prompt/response/padding mask runs. Resume replays the deterministic
// batch stream and verifies the cursor digest before continuing.
class BatchIterator {
public:
    BatchIterator(const DatasetIndex & index, const IteratorConfig & config);

    StatusToken next(PackedBatch & out);
    StatusToken resume(const Checkpoint & checkpoint);
    Checkpoint checkpoint() const;

    const std::string & order_sha256() const noexcept { return order_sha256_; }
    uint64_t order_size() const noexcept { return order_.size(); }
    uint64_t batch_cursor() const noexcept { return batch_cursor_; }
    bool finished() const noexcept { return finished_; }

private:
    void build_order();
    std::string tie_key(uint64_t record_index) const;
    std::string initial_cursor() const;

    const DatasetIndex * index_ = nullptr;
    IteratorConfig config_;
    std::vector<uint64_t> order_; // indices into index_->records, shard order
    std::string order_sha256_;
    std::string cursor_sha256_;
    uint64_t batch_cursor_ = 0;
    uint64_t position_ = 0;
    bool finished_ = false;
};

} // namespace curriculum
} // namespace cyber_llama
