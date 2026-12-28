#pragma once

// -----------------------------------------------------------------------------
// cyber-llama symbolic reason core (prototype, R118).
//
// Clean-room, model-agnostic, deterministic C++17 reasoning substrate: a typed
// relation graph plus bounded multi-hop deduction with integer fixed-point
// confidence, explicit composition rules, contradiction/cycle handling,
// evidence anchors and a re-derivable proof certificate.
//
// Design notes:
//   * Relation vocabulary is a small clean-room subset (causal, temporal,
//     mereological, taxonomic, functional, evidential, conflict, identity).
//     Composition is an explicit checked table: an unlisted pair is UNKNOWN,
//     never an invented relation.
//   * Confidence is integer Q6 ppm (0..1,000,000). Path confidence is the
//     product of edge confidences and per-hop decay, truncated once per
//     multiplication, so the result is monotone and platform-stable.
//   * Search is bounded by hop budget, a global frontier cap and a per-node
//     path cap with a deterministic total order. Cycles are pruned per path.
//   * Every accepted edge carries provenance (source/anchor/digest). Missing
//     evidence is typed absence (`NODATA:evidence-missing`), never a guess.
//   * The verifier is a separate entry point: it re-parses the certificate,
//     re-checks the digest and graph binding, re-walks the claimed edge chain,
//     re-runs the deduction and requires byte-identical canonical output.
//
// All mechanisms are classical CPU logic over integers. No quantum speedup,
// physical spacetime, plasma or consciousness claim is made.
//
// This module is self-contained: it includes no llama/ggml header and has no
// dependency outside the C++ standard library.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace reason_core {

inline constexpr uint32_t kReasonCoreVersion = 1;
inline constexpr uint32_t kInvalidNode = 0xFFFFFFFFu;
inline constexpr int32_t kPpmScale = 1000000;

// -----------------------------------------------------------------------------
// 1. Relation vocabulary
// -----------------------------------------------------------------------------

enum class RelFamily : uint8_t {
    Unknown = 0,
    Identity,
    Causal,
    Temporal,
    Mereological,
    Taxonomic,
    Functional,
    Evidential,
    Conflict,
};

const char* rel_family_name(RelFamily family) noexcept;

enum class Relation : uint16_t {
    Unknown = 0,
    SameAs,
    Causes,
    Prevents,
    Enables,
    Before,
    After,
    During,
    PartOf,
    HasPart,
    IsA,
    Requires,
    UsedFor,
    EvidenceFor,
    EvidenceAgainst,
    Contradicts,
    IncompatibleWith,
    Count,
};

struct RelationSpec {
    Relation relation = Relation::Unknown;
    const char* name = "Unknown";
    RelFamily family = RelFamily::Unknown;
    int8_t sign = 0;        // +1 supporting, -1 opposing, 0 unknown
    bool transitive = false;
    bool symmetric = false;
    Relation inverse = Relation::Unknown;
};

const char* relation_name(Relation relation) noexcept;
Relation relation_from_name(std::string_view name) noexcept;
const RelationSpec* relation_spec(Relation relation) noexcept;
bool relation_valid(Relation relation) noexcept;

// -----------------------------------------------------------------------------
// 2. Relation composition
// -----------------------------------------------------------------------------

enum class ComposeStatus : uint8_t {
    Ok = 0,       // relation is known and usable
    Unknown = 1,  // no declared composition rule: abstain (typed no-data)
    Conflict = 2, // declared composition is contradictory
};

const char* compose_status_name(ComposeStatus status) noexcept;

struct ComposeResult {
    Relation relation = Relation::Unknown;
    ComposeStatus status = ComposeStatus::Unknown;
};

// Composition of `first` followed by `second` (A -first-> B -second-> C).
ComposeResult compose_relations(Relation first, Relation second) noexcept;

// -----------------------------------------------------------------------------
// 3. Graph with provenance
// -----------------------------------------------------------------------------

struct EvidenceAnchor {
    std::string source; // producer / store, e.g. "kb"
    std::string anchor; // citation, e.g. "kb#p1"
    std::string digest; // optional content digest (hex), bound when present
    bool empty() const noexcept;
};

struct Node {
    uint32_t id = kInvalidNode;
    std::string name;
};

struct Edge {
    uint32_t id = kInvalidNode;
    uint32_t from = kInvalidNode;
    uint32_t to = kInvalidNode;
    Relation relation = Relation::Unknown;
    int32_t confidence_ppm = 0;
    bool defeasible = false;
    EvidenceAnchor evidence;
};

// Deterministic directed multigraph. Nodes are deduplicated by name. Edges are
// kept in a canonical order (node names, relation, confidence, provenance) and
// re-indexed on every insertion, so the canonical digest does not depend on
// insertion order. Duplicate edges are rejected.
class ReasonGraph {
public:
    uint32_t add_node(std::string name);
    uint32_t find_node(std::string_view name) const noexcept;

    bool add_edge(uint32_t from, uint32_t to, Relation relation,
                  int32_t confidence_ppm, EvidenceAnchor evidence = {},
                  bool defeasible = false);

    void clear() noexcept;
    size_t node_count() const noexcept;
    size_t edge_count() const noexcept;
    const Node* node(uint32_t id) const noexcept;
    const Edge* edge(uint32_t id) const noexcept;

    // Canonical text (percent-escaped fields, no ids in edge keys) and its
    // SHA-256 hex digest. Stable across insertion orders.
    std::string canonical() const;
    std::string digest() const;

private:
    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
};

// -----------------------------------------------------------------------------
// 4. Knobs and verdicts
// -----------------------------------------------------------------------------

enum class ConflictPolicy : uint8_t {
    Flag = 0,          // any two opposing paths above the floor => CONFLICT
    PreferStronger = 1 // stronger path wins; the conflict is still reported
};

const char* conflict_policy_name(ConflictPolicy policy) noexcept;

struct ReasonKnobs {
    uint32_t hop_budget = 3;
    int32_t decay_ppm = 850000;   // per-hop multiplier
    int32_t min_conf_ppm = 100000; // confidence floor
    uint32_t frontier_cap = 4096;
    uint32_t max_paths_per_node = 4;
    bool composition_enabled = true;
    bool require_evidence = true;
    bool allow_defeasible = true;
    ConflictPolicy conflict_policy = ConflictPolicy::Flag;

    // Bounds-checked: hop_budget 0..64, decay/min_conf 0..1e6, frontier_cap
    // 1..65536, max_paths_per_node 1..1024; on failure fills *why and returns
    // false.
    bool valid(std::string* why = nullptr) const;
};

enum class ReasonStatus : uint8_t {
    Supported = 0,
    Contradicted = 1,
    Conflict = 2,
    Unknown = 3,
    NoData = 4,
    Refused = 5,
};

const char* reason_status_name(ReasonStatus status) noexcept;

struct ProofStep {
    uint32_t edge_id = kInvalidNode;
    uint32_t from = kInvalidNode;
    uint32_t to = kInvalidNode;
    Relation relation = Relation::Unknown;  // this edge
    Relation composed = Relation::Unknown;  // source -> to
    int32_t edge_confidence_ppm = 0;
    int32_t path_confidence_ppm = 0;
    bool defeasible = false;
    EvidenceAnchor evidence;
};

struct ReasonVerdict {
    ReasonStatus status = ReasonStatus::NoData;
    std::string reason; // stable token: OK:* / RED:* / NODATA:* / REFUSED:*

    uint32_t source = kInvalidNode;
    uint32_t target = kInvalidNode;
    std::string source_name;
    std::string target_name;

    uint32_t hops = 0;
    int32_t confidence_ppm = 0;
    Relation relation = Relation::Unknown; // composed relation of the primary path

    bool has_conflict = false;
    Relation conflict_relation = Relation::Unknown;
    int32_t conflict_confidence_ppm = 0;
    std::vector<uint32_t> conflict_edges;

    std::vector<ProofStep> path;

    // Deterministic search counters (reproduced by the verifier).
    uint32_t expansions = 0;
    uint32_t cycles_pruned = 0;
    uint32_t unknown_compositions = 0;
    uint32_t missing_evidence = 0;
    uint32_t paths_pruned = 0;

    // Typed deterministic summary, canonical certificate text and its SHA-256.
    std::string explanation;
    std::string certificate;
    std::string digest;
};

// -----------------------------------------------------------------------------
// 5. Entry points
// -----------------------------------------------------------------------------

ReasonVerdict reason_deduce(const ReasonGraph& graph, uint32_t source,
                            uint32_t target,
                            const ReasonKnobs& knobs = ReasonKnobs{});
ReasonVerdict reason_deduce(const ReasonGraph& graph, std::string_view source,
                            std::string_view target,
                            const ReasonKnobs& knobs = ReasonKnobs{});

struct VerifyResult {
    bool ok = false;
    std::string code;   // "ok" or a typed failure: digest/parse/graph/node/...
    std::string detail;
};

// Independent re-derivation: certificate digest, graph binding, node lookup,
// edge-chain recomputation, full deduction replay and canonical byte equality.
VerifyResult reason_verify(const ReasonGraph& graph, const ReasonVerdict& verdict);

// Deterministic receipt binding graph digest and verdict digest.
std::string reason_receipt(const ReasonGraph& graph, const ReasonVerdict& verdict);

// -----------------------------------------------------------------------------
// 6. Numeric helpers
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data);

// Saturating Q6 ppm product: (a * b) / 1e6, truncated, clamped to [0, 1e6].
int32_t mul_ppm(int32_t a, int32_t b) noexcept;

// Non-finite guard at the float boundary: rejects NaN and +/-Inf, clamps finite
// values to [0, 1e6] and truncates. Returns false (leaving *out untouched) for
// non-finite input or a null out pointer.
bool sanitize_ppm(double value, int32_t* out) noexcept;

} // namespace reason_core
} // namespace cyber_llama
