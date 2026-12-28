#pragma once

// -----------------------------------------------------------------------------
// Deterministic bounded latent working-memory prototype (cyber-llama, clean-room).
//
// This is a pure C++17, classical-CPU, in-process data structure. It performs
// no I/O, owns no threads, calls no model and does not touch llama.cpp KV or
// the C ABI. Incoming latent state vectors are compressed into a bounded set of
// slots using a deterministic low-rank sign projection, int8 quantization,
// keyframe encoding for high-salience state, exact anchors for pinned/evidence
// state, and attention/salience-weighted consolidation of similar state.
//
// Byte accounting is a deterministic logical model (fixed per-slot metadata,
// owned buffers and bounded spill-pointer ring), not allocator capacity, so
// receipts and budget checks are reproducible. Every compression carries a
// lossy squared-error account and an exact overflow SpillPointer into the
// caller's external exact stream. Missing, non-finite, over-budget, missing-id
// and tampered state fail closed with typed `NODATA:<reason>` or
// `RED:<reason>` status, never as an empty success or a zero score.
//
// All tests and examples are synthetic; no physical or quantum claim is made.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace working_memory {

// Internal prototype version. This is not the libllama C ABI version.
constexpr uint32_t kWorkingMemoryPrototypeVersion = 1;

// Logical fixed size of one slot's scalar metadata + SpillPointer fields,
// and of the stored 64-character content hash. Owned buffers are added on top.
constexpr uint64_t kSlotBaseBytes       = 128;
constexpr uint64_t kContentHashBytes    = 64;
constexpr uint64_t kSpillPointerBytes   = 48;

// -----------------------------------------------------------------------------
// 1. Typed status vocabulary and deterministic hashing
// -----------------------------------------------------------------------------

enum class Status : uint8_t {
    Ok = 0,
    NoData,        // NODATA:<reason>
    Missing,       // NODATA:<reason> (missing id / absent record)
    Invalid,       // RED:<reason>
    NonFinite,     // RED:<reason>
    ShapeMismatch, // RED:<reason>
    BudgetExceeded,// RED:<reason>
    Tampered,      // RED:<reason>
};

const char * status_name(Status status) noexcept;

struct StatusInfo {
    Status      status = Status::Ok;
    std::string reason;

    bool        ok() const noexcept { return status == Status::Ok; }
    std::string typed() const;
};

std::string typed_status(Status status, const std::string & reason);

// Lowercase 64-character SHA-256 hex digest (self-contained clean-room SHA-256).
std::string sha256_hex(std::string_view data);

// Deterministic helpers. All values are checked elsewhere for finiteness.
double   vec_norm_sq(const std::vector<float> & v) noexcept;
double   vec_dot(const std::vector<float> & a, const std::vector<float> & b) noexcept;
double   vec_cosine(const std::vector<float> & a,
                    const std::vector<float> & b) noexcept;
bool     vec_all_finite(const std::vector<float> & v) noexcept;
double   vec_sq_error(const std::vector<float> & a,
                      const std::vector<float> & b) noexcept;
// First 8 bytes (little-endian) of SHA-256 over the canonical float bit pattern.
uint64_t vector_fingerprint(const std::vector<float> & v) noexcept;

// -----------------------------------------------------------------------------
// 2. Configuration
// -----------------------------------------------------------------------------

struct Config {
    uint32_t dim                  = 128; // latent dimension
    uint32_t max_slots            = 16;  // hard slot cap
    uint64_t max_bytes            = 8192; // hard logical byte cap (slots + spill log)
    uint32_t sketch_rank          = 16;  // low-rank projection rank, 1..dim
    uint32_t max_summary_bytes    = 48;
    uint32_t max_key_bytes        = 32;
    uint32_t max_provenance_bytes = 32;
    uint32_t max_parents          = 8;   // bounded consolidation lineage
    uint32_t max_pinned           = 8;   // max protected (pinned or evidence) slots
    uint32_t max_spill_pointers   = 8;   // bounded exact-spill pointer ring
    double   keyframe_salience    = 0.75; // >= this salience uses keyframe int8
    double   merge_similarity     = 0.82; // cosine threshold for consolidation
    double   age_decay            = 0.002; // per stream tick, salience decay
    uint64_t projection_seed      = 0x9e3779b97f4a7c15ULL;
    bool     enable_consolidation = true;
    bool     enable_keyframes     = true;
};

StatusInfo validate_config(const Config & config);
std::string canonical_config_bytes(const Config & config);

// -----------------------------------------------------------------------------
// 3. Slots, encodings, spill pointers and receipts
// -----------------------------------------------------------------------------

enum class Encoding : uint8_t {
    LowRank      = 0, // rank int8 projected coordinates + scale (lossy sketch)
    KeyframeInt8 = 1, // dim int8 codes + scale (high-fidelity keyframe, lossy)
    AnchorFloat  = 2, // exact float32 vector (pinned anchor / evidence)
};

const char * encoding_name(Encoding encoding) noexcept;

struct SpillPointer {
    uint64_t generation          = 0;
    uint64_t source_id           = 0; // working-memory source id
    uint64_t stream_tick         = 0; // source logical tick
    uint64_t byte_offset         = 0; // exact record offset in caller's stream
    uint64_t exact_bytes         = 0; // dim * sizeof(float)
    uint64_t content_fingerprint = 0; // SHA-256 prefix of exact latent

    bool valid() const noexcept {
        return source_id != 0 && exact_bytes != 0;
    }
};

struct Slot {
    uint64_t id                       = 0;
    uint64_t created_tick             = 0;
    uint64_t last_touch_tick          = 0;
    uint64_t generation               = 0;
    uint64_t access_count             = 0;
    uint64_t merge_count              = 1;
    double   salience                 = 0.0; // [0, 1]
    double   source_weight            = 0.0; // accumulated attention weight
    double   recon_sq_error           = 0.0; // current slot decode error
    double   cumulative_loss_sq_error = 0.0; // all merged/encoded loss
    double   relative_recon_error     = 0.0; // sqrt(recon_sq / source energy)
    bool     pinned                   = false;
    bool     evidence                 = false;
    bool     keyframe                 = false;
    Encoding encoding                 = Encoding::LowRank;
    uint32_t rank                     = 0;
    float    scale                    = 1.0f;
    std::string key;
    std::string summary;
    std::string provenance;
    std::vector<int8_t>   codes;   // LowRank: rank entries; KeyframeInt8: dim
    std::vector<float>    anchor;  // AnchorFloat: dim exact floats
    std::vector<uint64_t> parents; // merged source ids, bounded
    SpillPointer spill;
    std::string  content_hash; // SHA-256 of canonical fields excluding this
};

uint64_t slot_bytes(const Slot & slot) noexcept;
// Logical bytes a naive exact-float control would spend on an input record.
uint64_t exact_record_bytes(const std::vector<float> & latent,
                            const std::string & key,
                            const std::string & summary,
                            const std::string & provenance) noexcept;

// Canonical little-endian serialization excluding content_hash, its SHA-256
// receipt, and sealing/verification helpers.
std::string canonical_slot_bytes(const Slot & slot);
std::string slot_receipt(const Slot & slot);
void        seal_slot(Slot & slot);
StatusInfo  verify_slot(const Slot & slot, const Config & config);

// -----------------------------------------------------------------------------
// 4. Incoming state, query and result records
// -----------------------------------------------------------------------------

struct StateInput {
    std::vector<float> latent;
    std::string        key;
    std::string        summary;
    std::string        provenance;
    double             salience = 0.5; // [0, 1]
    uint64_t           stream_tick = 0;
    bool               pinned = false; // exact, protected anchor
    bool               evidence = false; // exact, protected evidence anchor
    bool               has_external_offset = false;
    uint64_t           external_byte_offset = 0; // exact stream offset override
};

struct Query {
    std::vector<float> latent;
    uint32_t           top_k = 4;
    uint64_t           now_tick = 0; // logical time for salience/age scoring
    double             min_similarity = 0.0;
    bool               pinned_only = false;
    bool               include_protected = true;
};

struct Retrieved {
    uint64_t     id = 0;
    double       similarity = 0.0;
    double       score = 0.0;
    double       salience = 0.0;
    double       age = 0.0;
    double       effective_salience = 0.0;
    Encoding     encoding = Encoding::LowRank;
    bool         pinned = false;
    bool         evidence = false;
    bool         keyframe = false;
    std::string  key;
    std::string  summary;
    SpillPointer spill;
    std::vector<float> reconstruction;
    double       recon_sq_error = 0.0;
    double       relative_recon_error = 0.0;
    double       cumulative_loss_sq_error = 0.0;
};

struct AdmitResult {
    StatusInfo status;
    uint64_t   id = 0;
    bool       merged = false;
    uint64_t   merged_into = 0;
    Encoding   encoding = Encoding::LowRank;
    uint64_t   slot_bytes = 0;
    uint64_t   bytes_used = 0;
    uint32_t   evicted_count = 0;
    uint32_t   consolidated_count = 0;
    std::vector<SpillPointer> overflow_spills; // exact pointers for dropped state
    std::string receipt_sha256;
};

struct QueryResult {
    StatusInfo status;
    std::vector<Retrieved> hits;
    std::string receipt_sha256;
    uint64_t bytes_used = 0;
};

struct ReconstructResult {
    StatusInfo status;
    uint64_t   id = 0;
    std::vector<float> latent;
    double     recon_sq_error = 0.0;
    double     relative_recon_error = 0.0;
    double     cumulative_loss_sq_error = 0.0;
    Encoding   encoding = Encoding::LowRank;
    SpillPointer spill;
    std::string receipt_sha256;
};

struct ConsolidateResult {
    StatusInfo status;
    uint32_t   merged_count = 0;
    double     similarity = 0.0;
    uint64_t   kept_id = 0;
    uint64_t   absorbed_id = 0;
    SpillPointer absorbed_spill;
    std::string receipt_sha256;
};

struct Stats {
    uint64_t slot_count = 0;
    uint64_t bytes_used = 0;
    uint64_t max_bytes = 0;
    uint64_t max_slots = 0;
    uint64_t total_admitted = 0;
    uint64_t total_merged = 0;
    uint64_t total_evicted = 0;
    uint64_t total_consolidated = 0;
    uint64_t keyframe_slots = 0;
    uint64_t low_rank_slots = 0;
    uint64_t anchor_slots = 0;
    uint64_t protected_slots = 0;
    uint64_t spill_log_count = 0;
    double   total_recon_sq_error = 0.0;
    double   total_cumulative_loss_sq_error = 0.0;
    double   max_relative_recon_error = 0.0;
    uint64_t revision = 0;
};

// -----------------------------------------------------------------------------
// 5. Bounded working-memory manager
// -----------------------------------------------------------------------------

class WorkingMemory {
public:
    WorkingMemory();
    explicit WorkingMemory(const Config & config);

    // Resets all state. Fails closed with RED:invalid-config on bad config.
    StatusInfo init(const Config & config);
    StatusInfo reset();

    const Config & config() const noexcept { return config_; }
    StatusInfo     config_status() const;
    StatusInfo     verify_integrity() const;

    // Transactional admission. On any error the previous state is unchanged.
    StatusInfo admit(const StateInput & input, AdmitResult * out = nullptr);

    // Pure retrieval: does not mutate recency/access counters.
    QueryResult query(const Query & query) const;

    ReconstructResult reconstruct(uint64_t id) const;

    // Explicit eviction of an unprotected slot. Protected slots refuse with
    // RED:protected-slot; missing ids report NODATA:missing-id.
    StatusInfo evict(uint64_t id, SpillPointer * out_spill = nullptr);

    // Merge the most similar unprotected slot pair above merge_similarity.
    ConsolidateResult consolidate_once();

    std::vector<Slot> slots() const { return slots_; }
    bool              find_slot(uint64_t id, Slot * out = nullptr) const;
    const std::vector<SpillPointer> & spill_log() const noexcept { return spill_log_; }

    uint64_t bytes_used() const noexcept;
    uint32_t slot_count() const noexcept;
    Stats    stats() const;
    std::string receipt_sha256() const;

    // Deterministic binary snapshot with trailing SHA-256. Deserialization
    // verifies the root SHA and each slot receipt; tampered state is refused.
    std::string serialize_state() const;
    StatusInfo  deserialize_state(std::string_view bytes);

private:
    bool         config_ok_ = false;
    StatusInfo   config_status_;
    Config       config_;
    std::vector<Slot>           slots_;
    std::vector<SpillPointer>   spill_log_;
    uint64_t next_id_ = 1;
    uint64_t revision_ = 0;
    uint64_t total_admitted_ = 0;
    uint64_t total_merged_ = 0;
    uint64_t total_evicted_ = 0;
    uint64_t total_consolidated_ = 0;
};

// Encode/decode helpers exposed for verification/reconstruction tests.
std::vector<float> decode_slot(const Slot & slot, const Config & config);

} // namespace working_memory
} // namespace cyber_llama
