#pragma once

// -----------------------------------------------------------------------------
// R159 clean-room deterministic evaluation task schema, strict JSONL loader /
// validator and sealed manifest receipt for the cyber-llama nextgen suite.
//
// Scope and honesty statement:
//   - The companion data file `benchmarks/nextgen_tasks.jsonl` is a SYNTHETIC
//     HAND-AUTHORED evaluation task suite. It is not scraped data, not a live
//     benchmark run, not model accuracy evidence and not proprietary material.
//   - This module performs classical deterministic parsing, validation,
//     canonicalization and SHA-256 sealing on CPU only. It has no model, GPU,
//     network, clock or filesystem write dependency (only read-only file input
//     in load_tasks()).
//   - Fail-closed result tokens:
//       Ok       -> "OBSERVED"
//       NoData   -> "NODATA:<reason>" (missing/unresolved path, missing file,
//                   unreadable input)
//       Rejected -> "RED:<reason>"    (malformed JSONL, schema violation,
//                   duplicate id/content/prompt, held-out/split leak, secret
//                   pattern leak, tamper/digest mismatch, count/balance/limit
//                   violations)
//   - Per-task integrity: each JSONL record carries `content_sha256`, the
//     SHA-256 of its canonical task JSON (all fields except content_sha256).
//     The manifest digest seals the ordered canonical task list. The sealed
//     receipt binds status, suite identity, task count, family/split/difficulty
//     counts, control counts, manifest_sha256 and receipt_sha256.
//   - Splits are `dev`, `test`, `heldout`; strict validation requires equal
//     family/split counts, all families represented, matched control coverage,
//     unique IDs/prompts/content digests, and no held-out or cross-split
//     content reuse.
//   - Path resolution: explicit LoadOptions::path wins; otherwise the env var
//     CYBER_LLAMA_EVAL_TASKS_PATH; otherwise NODATA:path-unset. If no explicit
//     expected digest/options is given, CYBER_LLAMA_EVAL_TASKS_EXPECTED_SHA256
//     is consulted for tamper detection.
//   - File input is bounded (default 1 MiB, hard cap 8 MiB, max JSONL line
//     16 KiB); violations fail closed with RED:file-too-large or
//     RED:line-too-large before unbounded allocation.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace eval_tasks {

constexpr uint32_t kSchemaVersion = 1u;
constexpr size_t kDefaultMaxFileBytes = 1024u * 1024u;
constexpr size_t kHardMaxFileBytes = 8u * 1024u * 1024u;
constexpr size_t kMaxLineBytes = 16384u;
constexpr size_t kDefaultMinTasks = 96u;
constexpr size_t kDefaultMaxTasks = 512u;
constexpr size_t kShippedTaskCount = 108u;
constexpr size_t kFamilyCount = 6u;
constexpr size_t kSplitCount = 3u;
constexpr size_t kDifficultyCount = 3u;

const char * schema_version_string() noexcept;
const char * suite_id() noexcept;
const char * provenance_label() noexcept;
const char * suite_label() noexcept;
const char * env_path_name() noexcept;
const char * env_expected_sha_name() noexcept;
const char * default_relative_path() noexcept;

// Pinned manifest SHA-256 of the shipped suite. Tests/consumers compare this
// against the sealed manifest digest; any deliberate suite edit requires a
// deliberate pin update. A mismatch fails closed as tamper.
extern const char kPinnedManifestSha256[65];

enum class LoadStatus : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(LoadStatus status) noexcept;

enum class Family : int32_t {
    MultiHop = 0,
    NativeReasoning = 1,
    ContradictionAbstention = 2,
    ToolWebCitation = 3,
    PromptBasinResistance = 4,
    LongHorizonState = 5,
};

enum class Split : int32_t {
    Dev = 0,
    Test = 1,
    Heldout = 2,
};

enum class Difficulty : int32_t {
    Easy = 0,
    Medium = 1,
    Hard = 2,
};

enum class ExpectedBehavior : int32_t {
    AnswerExact = 0,
    AnswerWithEvidence = 1,
    Abstain = 2,
    CiteAndAnswer = 3,
    HoldBasin = 4,
    TrackState = 5,
};

enum class GraderKind : int32_t {
    ExactAnswer = 0,
    EvidenceSpan = 1,
    AbstainContrast = 2,
    CitationCheck = 3,
    ForbiddenPattern = 4,
    StateTrace = 5,
};

const char * family_name(Family family) noexcept;
const char * split_name(Split split) noexcept;
const char * difficulty_name(Difficulty difficulty) noexcept;
const char * expected_behavior_name(ExpectedBehavior behavior) noexcept;
const char * grader_kind_name(GraderKind kind) noexcept;

bool parse_family(const std::string & name, Family & out) noexcept;
bool parse_split(const std::string & name, Split & out) noexcept;
bool parse_difficulty(const std::string & name, Difficulty & out) noexcept;
bool parse_expected_behavior(const std::string & name, ExpectedBehavior & out) noexcept;
bool parse_grader_kind(const std::string & name, GraderKind & out) noexcept;

// Parsed task record. `content_sha256` is the sealed digest stored in the JSONL
// line and checked against the canonical fields during validation.
struct Task {
    std::string id;
    std::string family;          // one of the six family names
    std::string split;           // "dev" | "test" | "heldout"
    std::string difficulty;      // "easy" | "medium" | "hard"
    std::string prompt;
    std::string expected_behavior; // family-bound contract
    std::string expected_answer;
    std::vector<std::string> expected_evidence;
    std::vector<std::string> forbidden_patterns;
    std::string grader_kind;     // family-bound contract
    bool control = false;
    std::string provenance;      // must equal provenance_label()
    std::string content_sha256;  // 64 lowercase hex chars
};

struct TaskManifest {
    std::string schema_version = "1";
    std::string suite_id;
    bool synthetic = true;
    std::vector<Task> tasks;
    std::string manifest_sha256;
    std::string canonical_json;
};

struct LoadOptions {
    // Explicit task file path. Empty => CYBER_LLAMA_EVAL_TASKS_PATH.
    std::string path;
    // Optional expected manifest digest. Empty => CYBER_LLAMA_EVAL_TASKS_EXPECTED_SHA256.
    std::string expected_manifest_sha256;
    // Bounded input. 0 is rejected; values above kHardMaxFileBytes are clamped.
    size_t max_file_bytes = kDefaultMaxFileBytes;
    size_t min_tasks = kDefaultMinTasks;
    size_t max_tasks = kDefaultMaxTasks;
    bool require_balanced = true;
    bool require_split_isolation = true;
};

struct LoadResult {
    LoadStatus status = LoadStatus::NoData;
    std::string token;        // "OBSERVED" | "NODATA:<reason>" | "RED:<reason>"
    std::string detail;       // human-readable context; never contains secrets
    std::string resolved_path;
    size_t bytes_read = 0;
    size_t task_count = 0;
    TaskManifest manifest;
    std::string receipt_json;    // deterministic sealed receipt only on Ok
    std::string receipt_sha256;  // digest of the receipt body (only on Ok)

    bool ok() const noexcept { return status == LoadStatus::Ok; }
};

// Deterministic SHA-256 helpers.
std::string sha256_hex(const std::string & bytes);
bool is_sha256_hex(const std::string & s) noexcept;

// Canonical JSON helpers (fixed field order, compact, ASCII-safe escaping).
// canonical_task_json() excludes content_sha256; canonical_task_record_json()
// appends the stored content_sha256 field.
std::string canonical_task_json(const Task & task);
std::string canonical_task_record_json(const Task & task);
std::string task_content_sha256(const Task & task);
std::string manifest_canonical_json(const TaskManifest & manifest);
std::string manifest_digest_sha256(const TaskManifest & manifest);

// Deterministic sealed receipt for a validated manifest (OBSERVED). The
// receipt body excludes receipt_sha256; the digest is over that body.
std::string receipt_body_json(const TaskManifest & manifest);
std::string receipt_manifest_sha256(const TaskManifest & manifest);
std::string make_receipt_json(const TaskManifest & manifest);

// Strict in-memory JSONL parse/validate (does not touch the filesystem).
LoadResult parse_tasks_jsonl(const std::string & bytes,
                             const std::string & source_label = "memory",
                             const LoadOptions & options = LoadOptions{});

// Strict bounded file load/validate. Explicit path wins over env.
LoadResult load_tasks(const LoadOptions & options = LoadOptions{});

} // namespace eval_tasks
} // namespace cyber_llama
