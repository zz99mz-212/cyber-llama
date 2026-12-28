// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module session_snapshot; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic session snapshot / export / import / resume
// prototype (clean-room C++17, R169).
//
// A model-agnostic, dependency-free metadata snapshot for a chat/inference
// session. The snapshot records:
//   * session identity (tenant, session, ownership token) and version vector
//     (model id / model version / feature version / config version);
//   * turn summary and state counters;
//   * context anchors (hash-only references, never raw anchor text);
//   * KV prefix identity: owner, prefix id, immutable block content hashes and
//     the derived prefix digest;
//   * hop / halt / steering state, evidence records and citations;
//   * tool policy and use budgets;
//   * redaction hygiene flags and TTL / expiry via a caller-supplied logical
//     tick (there is no wall clock and no randomness in this module).
//
// Properties enforced by the implementation:
//   * canonical JSON (sorted keys, no whitespace) sealed with SHA-256 over the
//     canonical body excluding the checksum field;
//   * strict bounded parsing (input bytes, JSON depth, string length, collection
//     sizes, duplicate/unknown keys, integer-only numbers) with typed
//     NODATA:<reason> / RED:<reason> outcomes;
//   * schema version 2 is current; schema version 1 is migrated on import
//     (v1 predates expiry and citations and used the key "checksum");
//   * reference validation: KV blocks/prefix digest, evidence -> anchor
//     references, citation -> evidence/anchor references, unique ids, field
//     shapes and tool budgets;
//   * ownership validation: the KV owner must equal "<tenant>/<session>" and
//     resume requires an exact identity + ownership-token match;
//   * resume checks the snapshot against current model/feature/config versions
//     with typed stale vs incompatible outcomes and TTL expiry;
//   * raw-secret hygiene: secret-looking material is rejected on export and on
//     import, and quarantined material (quarantine == true) is never exported.
//
// This is a classical scalar CPU prototype. No quantum, plasma or physical
// spacetime claim is made. A green unit test is synthetic evidence, not a
// claim about live model inference or a production call path.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace session_snapshot {

inline constexpr uint32_t kSchemaVersion = 2u;
inline constexpr uint32_t kMinSupportedSchemaVersion = 1u;
inline constexpr size_t kSha256HexBytes = 64u;

inline constexpr std::string_view kSchemaIdV1 = "cyber-llama-session-snapshot/1";
inline constexpr std::string_view kSchemaIdV2 = "cyber-llama-session-snapshot/2";

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed outcomes
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,

    // Typed absence: the snapshot is not present or cannot be used as-is.
    NoDataMissing = -1,     // missing field / empty snapshot
    NoDataExpired = -2,     // TTL elapsed at the caller's logical tick
    NoDataStale = -3,       // snapshot version older than current version
    NoDataVersion = -4,     // unsupported schema version / export version

    // Refused / failed integrity or policy conditions.
    RedMalformed = -10,     // JSON syntax or non-integer number
    RedSchema = -11,        // wrong type, unknown/duplicate key, invalid shape
    RedChecksum = -12,      // checksum mismatch or malformed checksum
    RedTamper = -13,        // valid checksum but non-canonical/tampered text
    RedTruncated = -14,     // unexpected end of JSON input
    RedLimit = -15,         // byte/collection/string limit exceeded
    RedDepth = -16,         // JSON nesting depth limit exceeded
    RedUnresolvedRef = -17, // dangling citation/evidence/anchor/kv reference
    RedCrossSession = -18,  // ownership mismatch / cross-session leak
    RedSecret = -19,        // secret-looking or quarantined material
    RedIncompatible = -20,  // different model id or newer-than-current version
    RedBudget = -21,        // tool usage exceeds its stated budget
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------

struct Limits {
    size_t max_json_bytes = 1u << 20; // import input and export output cap
    uint32_t max_depth = 16u;         // root object counts as depth 1
    size_t max_string_bytes = 256u;   // every decoded string field
    size_t max_anchors = 256u;
    size_t max_blocks = 256u;
    size_t max_steering = 64u;
    size_t max_evidence = 256u;
    size_t max_citations = 256u;
    size_t max_tools = 64u;
    uint32_t max_keys_per_object = 32u;
    uint32_t max_array_items = 1024u;
};

// ---------------------------------------------------------------------------
// Schema value types
// ---------------------------------------------------------------------------

struct SessionIdentity {
    std::string tenant_id;
    std::string session_id;
    std::string owner_token;

    bool operator==(const SessionIdentity & other) const noexcept {
        return tenant_id == other.tenant_id && session_id == other.session_id &&
               owner_token == other.owner_token;
    }
    bool operator!=(const SessionIdentity & other) const noexcept {
        return !(*this == other);
    }
};

struct VersionVector {
    std::string model_id;
    std::string model_version;
    std::string feature_version;
    std::string config_version;

    bool operator==(const VersionVector & other) const noexcept {
        return model_id == other.model_id && model_version == other.model_version &&
               feature_version == other.feature_version &&
               config_version == other.config_version;
    }
    bool operator!=(const VersionVector & other) const noexcept {
        return !(*this == other);
    }
};

enum class TurnPhase : int32_t {
    Idle = 0,
    Generating = 1,
    ToolPending = 2,
    Completed = 3,
    Failed = 4,
};

const char * turn_phase_name(TurnPhase phase) noexcept;
bool parse_turn_phase(std::string_view name, TurnPhase * out) noexcept;

struct TurnState {
    uint64_t turn_index = 0;
    TurnPhase phase = TurnPhase::Idle;
    std::string summary;
    uint64_t user_turns = 0;
    uint64_t assistant_turns = 0;
    uint64_t tool_turns = 0;
    uint64_t last_event_seq = 0;

    bool operator==(const TurnState & other) const noexcept {
        return turn_index == other.turn_index && phase == other.phase &&
               summary == other.summary && user_turns == other.user_turns &&
               assistant_turns == other.assistant_turns &&
               tool_turns == other.tool_turns &&
               last_event_seq == other.last_event_seq;
    }
    bool operator!=(const TurnState & other) const noexcept { return !(*this == other); }
};

struct ContextAnchor {
    std::string id;
    std::string kind; // system|anchor|history|evidence|tool|scratch
    std::string content_sha256; // hash of the anchored content, never the text
    uint64_t seq = 0;
    uint64_t tokens = 0;
    bool pinned = false;
    bool redacted = false;

    bool operator==(const ContextAnchor & other) const noexcept {
        return id == other.id && kind == other.kind &&
               content_sha256 == other.content_sha256 && seq == other.seq &&
               tokens == other.tokens && pinned == other.pinned &&
               redacted == other.redacted;
    }
    bool operator!=(const ContextAnchor & other) const noexcept { return !(*this == other); }
};

struct KvState {
    std::string owner; // canonical "<tenant>/<session>"
    std::string prefix_id;
    std::string prefix_sha256; // derived via kv_prefix_digest()
    uint64_t generation = 0;
    uint64_t block_count = 0;
    std::vector<std::string> block_hashes;

    bool operator==(const KvState & other) const noexcept {
        return owner == other.owner && prefix_id == other.prefix_id &&
               prefix_sha256 == other.prefix_sha256 &&
               generation == other.generation && block_count == other.block_count &&
               block_hashes == other.block_hashes;
    }
    bool operator!=(const KvState & other) const noexcept { return !(*this == other); }
};

struct HopHaltState {
    uint32_t hop_index = 0;
    uint32_t max_hops = 1;
    bool halted = false;
    std::string halt_reason; // required when halted, empty otherwise

    bool operator==(const HopHaltState & other) const noexcept {
        return hop_index == other.hop_index && max_hops == other.max_hops &&
               halted == other.halted && halt_reason == other.halt_reason;
    }
    bool operator!=(const HopHaltState & other) const noexcept { return !(*this == other); }
};

struct SteeringEntry {
    std::string name;
    int32_t weight_milli = 0; // [-1000, 1000]

    bool operator==(const SteeringEntry & other) const noexcept {
        return name == other.name && weight_milli == other.weight_milli;
    }
    bool operator!=(const SteeringEntry & other) const noexcept { return !(*this == other); }
};

struct SteeringState {
    std::string mode = "none"; // none|additive
    std::vector<SteeringEntry> entries;

    bool operator==(const SteeringState & other) const noexcept {
        return mode == other.mode && entries == other.entries;
    }
    bool operator!=(const SteeringState & other) const noexcept { return !(*this == other); }
};

struct ControlState {
    HopHaltState hop;
    SteeringState steering;

    bool operator==(const ControlState & other) const noexcept {
        return hop == other.hop && steering == other.steering;
    }
    bool operator!=(const ControlState & other) const noexcept { return !(*this == other); }
};

struct EvidenceRecord {
    std::string id;
    std::string kind; // anchor|retrieval|tool|synthetic
    std::string source_sha256;
    std::string anchor_id; // optional reference into anchors
    uint64_t rank = 0;

    bool operator==(const EvidenceRecord & other) const noexcept {
        return id == other.id && kind == other.kind &&
               source_sha256 == other.source_sha256 && anchor_id == other.anchor_id &&
               rank == other.rank;
    }
    bool operator!=(const EvidenceRecord & other) const noexcept { return !(*this == other); }
};

struct CitationRecord {
    std::string id;
    std::string evidence_id; // must resolve in evidence
    std::string anchor_id;   // optional, must resolve in anchors when non-empty
    uint64_t start_byte = 0;
    uint64_t end_byte = 0; // must be >= start_byte
    std::string quote_sha256;

    bool operator==(const CitationRecord & other) const noexcept {
        return id == other.id && evidence_id == other.evidence_id &&
               anchor_id == other.anchor_id && start_byte == other.start_byte &&
               end_byte == other.end_byte && quote_sha256 == other.quote_sha256;
    }
    bool operator!=(const CitationRecord & other) const noexcept { return !(*this == other); }
};

struct ToolBudgetState {
    std::string policy = "deny-all"; // deny-all|allow-list
    std::vector<std::string> allowed_tools;
    uint64_t max_calls = 0;
    uint64_t calls_used = 0;
    uint64_t max_bytes = 0;
    uint64_t bytes_used = 0;

    bool operator==(const ToolBudgetState & other) const noexcept {
        return policy == other.policy && allowed_tools == other.allowed_tools &&
               max_calls == other.max_calls && calls_used == other.calls_used &&
               max_bytes == other.max_bytes && bytes_used == other.bytes_used;
    }
    bool operator!=(const ToolBudgetState & other) const noexcept { return !(*this == other); }
};

struct RedactionState {
    std::string policy = "strict"; // only "strict"
    uint64_t redacted_fields = 0;
    bool quarantine = false;

    bool operator==(const RedactionState & other) const noexcept {
        return policy == other.policy &&
               redacted_fields == other.redacted_fields &&
               quarantine == other.quarantine;
    }
    bool operator!=(const RedactionState & other) const noexcept { return !(*this == other); }
};

struct ExpiryState {
    uint64_t issued_tick = 0;
    uint64_t ttl_ticks = 0;    // 0 means no expiry
    uint64_t expires_tick = 0; // 0 when ttl_ticks == 0, else issued + ttl

    bool operator==(const ExpiryState & other) const noexcept {
        return issued_tick == other.issued_tick && ttl_ticks == other.ttl_ticks &&
               expires_tick == other.expires_tick;
    }
    bool operator!=(const ExpiryState & other) const noexcept { return !(*this == other); }
};

struct Snapshot {
    SessionIdentity identity;
    VersionVector versions;
    TurnState turn;
    std::vector<ContextAnchor> anchors;
    KvState kv;
    ControlState control;
    std::vector<EvidenceRecord> evidence;
    std::vector<CitationRecord> citations;
    ToolBudgetState tools;
    RedactionState redaction;
    ExpiryState expiry;

    bool operator==(const Snapshot & other) const noexcept {
        return identity == other.identity && versions == other.versions &&
               turn == other.turn && anchors == other.anchors && kv == other.kv &&
               control == other.control && evidence == other.evidence &&
               citations == other.citations && tools == other.tools &&
               redaction == other.redaction && expiry == other.expiry;
    }
    bool operator!=(const Snapshot & other) const noexcept { return !(*this == other); }
};

// ---------------------------------------------------------------------------
// Deterministic helpers
// ---------------------------------------------------------------------------

// Lowercase 64-character SHA-256 hex digest (self-contained FIPS 180-4).
bool is_hex_sha256(std::string_view value) noexcept;
std::string sha256_hex(std::string_view data);

// Canonical "<tenant>/<session>" owner key.
std::string canonical_owner(const SessionIdentity & identity);

// SHA-256 over "cyber-llama-kv-prefix/1\n" + prefix_id + "\n" + hashes.
std::string kv_prefix_digest(std::string_view prefix_id,
                             const std::vector<std::string> & block_hashes);

// Deterministic version-token ordering: dot-separated segments, numeric
// segments compare numerically (so "1.10" > "1.2"), other segments compare
// byte-wise. Returns -1, 0 or 1.
int compare_versions(std::string_view a, std::string_view b) noexcept;

// Conservative detector for raw secret material (API-key shapes, PEM private
// key headers, authorization/bearer tokens, password/secret assignments).
bool contains_secret(std::string_view text) noexcept;

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

struct ValidationResult {
    Status status = Status::Ok;
    std::string reason = "OK";
    std::string detail;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Validate structure, bounds, hashes, references, ownership, budgets,
// redaction hygiene, expiry consistency and absence of raw secrets.
ValidationResult validate_snapshot(const Snapshot & snapshot,
                                   const Limits & limits = {});

// ---------------------------------------------------------------------------
// Export / import
// ---------------------------------------------------------------------------

struct ExportOptions {
    // 1 exports the legacy schema (no expiry/citations + "checksum" key),
    // 2 exports the current schema. Other values are typed NoDataVersion.
    uint32_t schema_version = kSchemaVersion;
    Limits limits;
};

struct ExportResult {
    Status status = Status::RedSchema;
    std::string reason = "RED:schema";
    std::string detail;
    std::string json;
    std::string checksum_sha256;
    size_t bytes = 0;

    bool ok() const noexcept { return status == Status::Ok; }
};

ExportResult export_json(const Snapshot & snapshot, const ExportOptions & options = {});

struct ImportResult {
    Status status = Status::NoDataMissing;
    std::string reason = "NODATA:missing";
    std::string detail;
    Snapshot snapshot;
    uint32_t source_schema_version = 0;
    bool migrated = false;
    std::string checksum_sha256;

    bool ok() const noexcept { return status == Status::Ok; }
};

ImportResult import_json(std::string_view json, const Limits & limits = {});

// ---------------------------------------------------------------------------
// Resume
// ---------------------------------------------------------------------------

struct ResumeExpectation {
    SessionIdentity identity; // expected owner of the resumed session
    VersionVector versions;   // current server model/feature/config versions
    uint64_t now_tick = 0;    // caller's logical clock for TTL expiry
    Limits limits;
};

struct ResumeChecks {
    bool imported = false;
    bool references_ok = false;
    bool ownership_ok = false;
    bool model_ok = false;
    bool feature_ok = false;
    bool config_ok = false;
    bool expiry_ok = false;
    bool redaction_ok = false;

    std::string detail;
};

struct ResumeResult {
    Status status = Status::NoDataMissing;
    std::string reason = "NODATA:missing";
    std::string detail;
    Snapshot snapshot; // populated only on Ok
    ResumeChecks checks;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Import + verify + ownership + version + TTL checks. On any failure the
// returned snapshot is left empty (fail closed).
ResumeResult resume_json(std::string_view json, const ResumeExpectation & expected);

// Verify an already-constructed snapshot (structure, references, ownership,
// versions, TTL) and return it only on Ok.
ResumeResult resume_snapshot(const Snapshot & snapshot,
                             const ResumeExpectation & expected);

// Deterministic baseline for a matched no-snapshot / fresh-session control.
// issued_tick/ttl_ticks follow the ExpiryState rules (ttl 0 = no expiry).
Snapshot make_fresh_snapshot(const SessionIdentity & identity,
                             const VersionVector & versions,
                             uint64_t issued_tick = 0, uint64_t ttl_ticks = 0);

} // namespace session_snapshot
} // namespace cyber_llama
