#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic model/tensor provenance prototype (R165).
//
// C++17, dependency-free, classical CPU-only code. No GPU, network, model
// execution, quantized math, or quantum claims are involved: this module only
// hashes bytes, builds a manifest, and verifies integrity/provenance metadata.
//
// Capabilities:
//   - Streaming FIPS 180-4 SHA-256 (StreamingSha256) over arbitrary chunks and
//     bounded fixed-size reads from files/segments; files are never loaded in
//     full. Chunk size and byte limits are validated and hard-capped.
//   - Tensor/segment descriptors: name, offset, length, dtype, optional quant,
//     and lowercase 64-hex SHA-256 of the exact segment byte range.
//   - Deterministic Merkle root over indexed segment leaf hashes. Leaf hashes
//     bind descriptor fields + ordinal, are sorted lexicographically (as
//     specified) and combined with domain-separated node hashing. Reordering
//     descriptors changes the ordinals and therefore the root.
//   - Canonical manifest JSON (fixed key order, no whitespace, escaped strings)
//     with a SHA-256 digest over the canonical body, plus strict parsing.
//   - Detached verification against a file, against a JSON manifest string, or
//     against a candidate descriptor list. Failures are typed RED/NODATA:
//       NODATA:file-not-found, NODATA:file-too-large, NODATA:io-error,
//       NODATA:cache-miss,
//       RED:changed-segment, RED:truncated-file, RED:reordered-segment,
//       RED:duplicate-segment, RED:missing-segment, RED:unexpected-segment,
//       RED:segment-bounds, RED:segment-overlap, RED:merkle-mismatch,
//       RED:manifest-digest-mismatch, RED:secret-material, ...
//   - Optional provenance fields (source, license, rights, notes) and all
//     descriptor/identity strings are bounded and rejected (not redacted) when
//     credential-like secret material is detected. Error reasons never echo the
//     offending value.
//   - Bounded in-memory ManifestStore with deterministic FIFO eviction and
//     deterministic newline-delimited canonical JSON string serialization.
//
// Invariants / limitations:
//   - A manifest binds only the declared segment ranges and the declared file
//     size; unsegmented bytes are not hashed. Gaps between segments are allowed
//     (for example, a model header before tensor payloads).
//   - Segments must be in strictly ascending, non-overlapping offset order with
//     unique non-empty names and positive lengths.
//   - Secret detection is a conservative lexical pattern screen, not a DLP
//     engine. It rejects rather than rewrites.
//   - File offsets use standard C stdio long seeks; the intended target is
//     LP64 Linux (64-bit long), matching the shipped AVX2/CPU cyber-llama host.
//   - This file adds a standalone prototype surface only; it does not modify
//     any existing ABI, loader, probe, catalog, or harness behavior.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace model_provenance {

// ---------------------------------------------------------------------------
// Status and stable typed reasons
// ---------------------------------------------------------------------------

enum class ProvenanceStatus : int32_t {
    Ok                    = 0,
    InvalidArgument       = -1,
    FileNotFound          = -2,
    IoError               = -3,
    LimitExceeded         = -4,
    MalformedManifest     = -5,
    MalformedSegment      = -6,
    SchemaMismatch        = -7,
    SecretMaterial        = -8,
    SegmentBounds         = -9,
    SegmentOverlap        = -10,
    SegmentHashInvalid    = -11,
    EmptySegments         = -12,
    MerkleMismatch        = -13,
    ManifestDigestMismatch = -14,
    ChangedSegment        = -15,
    TruncatedFile         = -16,
    ReorderedSegment      = -17,
    DuplicateSegment      = -18,
    MissingSegment        = -19,
    UnexpectedSegment     = -20,
    FileSizeMismatch      = -21,
    DuplicateManifest     = -22,
    CacheMiss             = -23,
};

// Short stable name ("Ok", "ChangedSegment", ...) and canonical typed reason
// ("OK", "RED:changed-segment", "NODATA:file-not-found", ...).
const char * provenance_status_name(ProvenanceStatus status) noexcept;
const char * provenance_status_reason(ProvenanceStatus status) noexcept;
bool provenance_status_ok(ProvenanceStatus status) noexcept;

// ---------------------------------------------------------------------------
// Explicit bounds
// ---------------------------------------------------------------------------

struct ProvenanceLimits {
    // Per-read chunk size for streaming file/segment hashing.
    uint32_t hash_chunk_bytes = 64U * 1024U;
    // Maximum file/segment payload size accepted for hashing/verification.
    uint64_t max_file_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t max_segments = 16384ULL;
    uint64_t max_path_bytes = 4096ULL;
    uint64_t max_name_bytes = 1024ULL;
    uint64_t max_field_bytes = 4096ULL;   // source/license/rights
    uint64_t max_notes_bytes = 16384ULL;
    uint64_t max_dtype_bytes = 64ULL;
    uint64_t max_quant_bytes = 64ULL;
    uint64_t max_json_bytes = 8ULL * 1024ULL * 1024ULL;
    uint64_t max_cache_entries = 64ULL;
};

// Hard ceilings enforced even when a caller supplies larger values.
constexpr uint32_t kHardMaxHashChunkBytes = 4U * 1024U * 1024U;
constexpr uint64_t kHardMaxFileBytes      = (1ULL << 50); // 1 PiB
constexpr uint64_t kHardMaxSegments       = 65536ULL;
constexpr uint64_t kHardMaxPathBytes      = (1ULL << 20);
constexpr uint64_t kHardMaxNameBytes      = 64ULL * 1024ULL;
constexpr uint64_t kHardMaxFieldBytes     = (1ULL << 20);
constexpr uint64_t kHardMaxNotesBytes     = 4ULL * (1ULL << 20);
constexpr uint64_t kHardMaxJsonBytes      = 64ULL * (1ULL << 20);
constexpr uint64_t kHardMaxCacheEntries   = 4096ULL;

constexpr const char * kManifestSchema =
        "cyber-llama.model-provenance.manifest.v1";

// Returns false and writes the canonical reason to *reason when non-null if
// any limit is zero, above its hard ceiling, or otherwise unusable.
bool validate_limits(const ProvenanceLimits & limits,
                     std::string * reason = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Streaming SHA-256
// ---------------------------------------------------------------------------

class StreamingSha256 {
public:
    StreamingSha256() noexcept;
    void reset() noexcept;
    void update(const void * data, size_t len) noexcept;
    void update(std::string_view chunk) noexcept;
    // Finalizes if needed; repeated calls return the same lowercase hex digest.
    std::string final_hex();
    uint64_t bytes_updated() const noexcept;

private:
    void transform(const uint8_t block[64]) noexcept;

    uint32_t state_[8];
    uint64_t total_bytes_;
    uint8_t buffer_[64];
    size_t buffer_len_;
    bool finalized_;
    std::string digest_hex_;
};

// Lowercase 64-char SHA-256 hex.
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(std::string_view data);

struct HashResult {
    ProvenanceStatus status = ProvenanceStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    std::string sha256;
    uint64_t bytes_hashed = 0;
    uint64_t chunks_read = 0;

    bool ok() const noexcept { return status == ProvenanceStatus::Ok; }
};

// Streams an entire file in bounded chunks. No full-file buffering.
ProvenanceStatus hash_file(const std::string & path,
                           const ProvenanceLimits & limits,
                           HashResult * out);

// Streams [offset, offset + length) from a file in bounded chunks. Rejects
// overflow, missing files, files shorter than the range (TruncatedFile), and
// ranges beyond max_file_bytes.
ProvenanceStatus hash_file_segment(const std::string & path,
                                   uint64_t offset,
                                   uint64_t length,
                                   const ProvenanceLimits & limits,
                                   HashResult * out);

// Opens the file only to determine its size; enforces limits.max_file_bytes.
ProvenanceStatus probe_file_size(const std::string & path,
                                 const ProvenanceLimits & limits,
                                 uint64_t * out_size,
                                 std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Secret material screen
// ---------------------------------------------------------------------------

// Conservative lexical screen for credential-like material in provenance
// strings. Returns true if a pattern matches. Never returns or stores the
// matched bytes; callers reject with RED:secret-material.
bool contains_secret_material(std::string_view text) noexcept;

// ---------------------------------------------------------------------------
// Segment descriptor / Merkle
// ---------------------------------------------------------------------------

struct SegmentDescriptor {
    std::string name;   // non-empty, unique, bounded, no control characters
    uint64_t offset = 0;
    uint64_t length = 0; // positive; offset + length checked against overflow
    std::string dtype;   // e.g. "F32", "Q4_K"; bounded token-like string
    std::string quant;   // optional quantization tag; empty == NODATA:missing
    std::string sha256;  // lowercase 64-hex digest of the exact byte range
};

// Leaf digest binding descriptor fields and ordinal. `index` is the segment's
// position in the manifest (0-based).
std::string merkle_leaf_hash(const SegmentDescriptor & segment, uint32_t index);

// Sorts the supplied lowercase 64-hex leaf hashes lexicographically, then
// builds a binary Merkle tree with domain-separated node hashing; an odd node
// is promoted unchanged. Empty input has a fixed domain-separated root.
ProvenanceStatus merkle_root_from_leaf_hashes(
        const std::vector<std::string> & leaf_hashes,
        std::string * out_root,
        std::string * reason = nullptr);

// Computes indexed leaf hashes for the descriptors (as ordered), then calls
// merkle_root_from_leaf_hashes.
std::string manifest_merkle_root(
        const std::vector<SegmentDescriptor> & segments);

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------

struct ModelManifest {
    std::string schema = kManifestSchema;
    std::string model_name;
    std::string format = "gguf";
    uint64_t file_size = 0;

    // Optional provenance fields (empty => canonical "NODATA:missing").
    std::string source;
    std::string license;
    std::string rights;
    std::string notes;

    // Must be strictly ascending by offset, non-overlapping, unique names.
    std::vector<SegmentDescriptor> segments;

    std::string merkle_root;
    std::string manifest_sha256; // SHA-256 of canonical body JSON
};

struct ManifestInput {
    std::string model_name;
    std::string format = "gguf";
    uint64_t file_size = 0;
    std::string source;
    std::string license;
    std::string rights;
    std::string notes;
    // segment.sha256 must already be populated for make_manifest().
    std::vector<SegmentDescriptor> segments;
};

// Validates fields/layout/secret screen, computes merkle_root + manifest_sha256
// and writes *out only on success (out untouched on failure).
ProvenanceStatus make_manifest(const ManifestInput & input,
                               const ProvenanceLimits & limits,
                               ModelManifest * out,
                               std::string * reason = nullptr);

// Recomputes merkle_root + manifest_sha256 for an existing manifest after
// validating its fields/layout/segment hashes (existing seal fields ignored).
ProvenanceStatus seal_manifest(ModelManifest * manifest,
                               const ProvenanceLimits & limits,
                               std::string * reason = nullptr);

struct FileManifestRequest {
    std::string path;
    std::string model_name;
    std::string format = "gguf";
    std::string source;
    std::string license;
    std::string rights;
    std::string notes;
    // Layout only: sha256 members are ignored and recomputed from file bytes.
    std::vector<SegmentDescriptor> segments;
};

// Validates layout/metadata first, probes file size, hashes every declared
// segment with bounded streaming reads, then builds the sealed manifest.
ProvenanceStatus build_manifest_from_file(const FileManifestRequest & request,
                                          const ProvenanceLimits & limits,
                                          ModelManifest * out,
                                          std::string * reason = nullptr);

// Canonical JSON helpers.
//   body: no manifest_sha256 field, no whitespace, fixed key order.
//   to_json: body with the manifest_sha256 field inserted before the final '}'.
std::string manifest_body_json(const ModelManifest & manifest);
std::string manifest_to_json(const ModelManifest & manifest);

// Strict parser for canonical manifest JSON. Rejects duplicate/unknown keys,
// control characters, oversized input, count mismatches, and non-integer
// numeric fields. On success the parsed manifest is also verified (digest,
// Merkle root, layout, secret screen) before being written to *out.
ProvenanceStatus manifest_from_json(const std::string & json,
                                    const ProvenanceLimits & limits,
                                    ModelManifest * out,
                                    std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Detached verification
// ---------------------------------------------------------------------------

struct VerifyReport {
    ProvenanceStatus status = ProvenanceStatus::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    bool manifest_valid = false;
    bool digest_valid = false;
    bool merkle_valid = false;
    bool file_checked = false;
    uint64_t segments_checked = 0;
    uint64_t bytes_checked = 0;
    uint64_t first_failure_index = 0;
    std::string first_failure_segment;

    bool ok() const noexcept { return status == ProvenanceStatus::Ok; }
};

// Structural + digest + Merkle verification without touching a file.
ProvenanceStatus verify_manifest(const ModelManifest & manifest,
                                 const ProvenanceLimits & limits,
                                 VerifyReport * report = nullptr);

// Structural verification, file existence/size check (truncated/oversized
// typed RED), then bounded segment re-hash. Changed segment bytes yield
// RED:changed-segment.
ProvenanceStatus verify_manifest_against_file(
        const ModelManifest & manifest,
        const std::string & path,
        const ProvenanceLimits & limits,
        VerifyReport * report = nullptr);

// Compares a detached candidate descriptor list against a sealed manifest:
// RED:duplicate-segment, RED:missing-segment, RED:unexpected-segment,
// RED:reordered-segment, RED:changed-segment.
ProvenanceStatus verify_segments_against_manifest(
        const ModelManifest & manifest,
        const std::vector<SegmentDescriptor> & observed,
        const ProvenanceLimits & limits,
        VerifyReport * report = nullptr);

// Parses + verifies canonical manifest JSON, then verifies against the file.
ProvenanceStatus verify_manifest_json_against_file(
        const std::string & json,
        const std::string & path,
        const ProvenanceLimits & limits,
        VerifyReport * report = nullptr);

// ---------------------------------------------------------------------------
// Bounded in-memory manifest store (deterministic FIFO eviction)
// ---------------------------------------------------------------------------

class ManifestStore {
public:
    explicit ManifestStore(const ProvenanceLimits & limits = ProvenanceLimits());

    const ProvenanceLimits & limits() const noexcept { return limits_; }

    // Verifies the manifest before storing it. Replacing an existing digest
    // updates the value in place; a new digest evicts the oldest insertion when
    // at capacity. Returns InvalidArgument for invalid limits.
    ProvenanceStatus put(const ModelManifest & manifest,
                         std::string * reason = nullptr);
    ProvenanceStatus put_json(const std::string & json,
                              std::string * reason = nullptr);

    // Cache miss is typed NODATA:cache-miss.
    ProvenanceStatus get(const std::string & manifest_sha256,
                         ModelManifest * out,
                         std::string * reason = nullptr) const;

    bool contains(const std::string & manifest_sha256) const noexcept;
    bool erase(const std::string & manifest_sha256);
    void clear() noexcept;
    size_t size() const noexcept;

    // Lexicographically sorted digests (deterministic).
    std::vector<std::string> keys() const;

    // Deterministic serialization: canonical manifest JSON per entry, joined by
    // '\n', sorted by digest. Empty store serializes to "".
    ProvenanceStatus serialize(std::string * out,
                               std::string * reason = nullptr) const;
    // Fail-closed load: parses/verifies all entries into a temporary store and
    // swaps only on complete success; existing contents are preserved on error.
    ProvenanceStatus deserialize(const std::string & data,
                                 std::string * reason = nullptr);

private:
    ProvenanceLimits limits_;
    // Insertion order is deterministic FIFO order.
    std::vector<std::pair<std::string, ModelManifest>> entries_;
};

} // namespace model_provenance
} // namespace cyber_llama
