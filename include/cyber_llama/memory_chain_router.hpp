// Clean-room deterministic memory-centric multi-hop memory router (W13 N5 R&D).
// Synthetic classical CPU module; no quantum/physical claim, no live weights.
// It reads only record text/embeddings/timestamps/importance and query text,
// proposes a budgeted evidence pool by iterative hop expansion, selects with
// context_selector coverage/diversity, and gates the answer with an independent
// text-parsing chain verifier. No production call path is claimed.

#ifndef CYBER_LLAMA_MEMORY_CHAIN_ROUTER_HPP
#define CYBER_LLAMA_MEMORY_CHAIN_ROUTER_HPP

#include "cyber_llama/context_selector.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace memory_chain {

using SparseVector = context_selector::SparseVector;

struct Record {
    std::string id;
    std::string text;
    uint64_t    tokens = 0; // 0 = estimate from text (bytes/4)
    SparseVector embedding;
    uint64_t    timestamp = 0;
    double      importance = 0.5;
    bool        quarantine = false;
};

struct Query {
    std::string  id;
    std::string  seed_entity;
    std::string  question;
    SparseVector embedding;
    uint32_t     hops = 2; // exact chain length requested by the reader
    uint64_t     token_budget = 64;
    uint32_t     item_budget = 8;
    // Phase-2 MR3 optional temporal counterfactual cutoff (0 = current state).
    uint64_t     as_of = 0;
};

// Stale/updated fact handling for real-corpus evaluation (MR1).
enum class StalePolicy : uint32_t {
    Off = 0,               // legacy N5 behavior: timestamp is metadata only
    ExcludeSuperseded = 1, // drop a record whose (subject, relation) claim is
                           // contradicted by a strictly newer timestamp record
};

// Phase-2 MR2 relation-aware graph candidate generation modes. All default to
// Off so N5/MR1 legacy behavior and hashes are preserved unless opted in.
enum class GraphCandidateMode : uint32_t {
    Off = 0,          // legacy lexical hop expansion path
    BeamRelation = 1, // viability-pruned relation beam search + path scoring
    BfsRelation = 2,  // bounded exhaustive relation BFS over parsed triples
    PprRelation = 3,  // layered personalized-PageRank search over relation edges
    RandomPathRelation = 4, // MR3 same-gate deterministic random simple path
    RandomEdgeRelation = 5, // MR3 same-gate random edge walk (no viability)
};

// Phase-2 MR2/MR3 ambiguity/completeness/conflict gates.
enum class GraphGateMode : uint32_t {
    None = 0,             // selected-context verifier only (ablation)
    LocalAmbiguity = 1,   // bounded local path-node neighbor/viability check
    EndpointAmbiguity = 2,// full bounded endpoint-set uniqueness/completeness
    SoftMargin = 3,       // calibrated endpoint score-margin gate
    EndpointSetDp = 4,    // MR3 layered endpoint-set DP (walk superset proof)
};

struct Config {
    uint32_t max_hops = 3;
    uint32_t beam_per_hop = 3;
    uint32_t expansion_candidates = 2;
    uint32_t expansion_max_terms = 6;
    double   expansion_weight = 1.0;
    double   hop_decay = 0.7;
    bool     use_hop_expansion = true;
    bool     verify_chain = true;
    // Phase-2 MR1 ablations; defaults preserve N5 behavior exactly.
    bool     use_structural_selection = true;
    bool     use_chain_connectivity = true;
    bool     frontier_focus = true;
    StalePolicy stale_policy = StalePolicy::Off;
    context_selector::SelectorConfig selector;
    // Phase-2 MR2 extensions; defaults preserve N5/MR1 behavior exactly.
    GraphCandidateMode graph_candidates = GraphCandidateMode::Off;
    GraphGateMode graph_gate = GraphGateMode::None;
    bool     graph_filter_relation = true; // false = untyped wildcard edges
    bool     graph_infer_relation = true;  // infer relation sequence from question
    bool     graph_seed_resolution = true; // resolve path/slug alias if needed
    bool     graph_local_context = false;  // inspect local path-node window in gate
    bool     second_verifier = false;      // require independent verifier agreement
    bool     graph_abstain_with_hint = false; // attach sorted endpoint hints on abstain
    uint32_t graph_beam_width = 8;
    uint32_t graph_max_paths = 1024;
    uint32_t graph_gate_max_paths = 4096;
    double   graph_min_margin = 0.0;       // relative margin threshold (SoftMargin)
    double   graph_display_path_bonus = 0.25;
    // Phase-2 MR3 extensions; defaults preserve N5/MR1/MR2 behavior exactly.
    bool     graph_conflict_gate = false;   // path-layer claim-conflict abstain
    bool     graph_clean_path = false;      // penalize conflict-bearing records
    double   graph_conflict_penalty = 2.0;  // score penalty when graph_clean_path
    bool     graph_budget_prune = false;    // prune search prefixes over budget
    bool     graph_honor_as_of = false;     // honor Query::as_of cutoff
    bool     graph_parse_as_of = false;     // parse "as of <ts>" from question
    uint32_t graph_random_attempts = 32;    // MR3 random policy retries
    uint32_t graph_dp_max_states = 200000;  // MR3 endpoint DP entity cap
};

struct Triple {
    std::string subject;
    std::string relation;
    std::string object;
};

struct ChainVerdict {
    bool unique = false;
    std::string answer;
    std::string reason; // "OK" or "NODATA:<reason>"
    std::vector<Triple> triples;
    std::vector<std::string> endpoints;
};

struct RouteResult {
    bool        ok = false;
    std::string status = "NODATA:not-run";
    std::string answer;
    bool        verified = false;
    std::vector<std::string> selected_ids;
    std::vector<std::string> pool_ids;
    uint64_t tokens = 0;
    uint64_t bytes = 0;
    uint64_t evals = 0;
    uint32_t hops_used = 0;
    uint32_t expansions = 0;
    std::string receipt_sha256;
    // Phase-2 MR2 graph/gate diagnostics (default-initialized for legacy path).
    std::string resolved_seed;
    std::string relation_sequence;
    std::string gate_reason;
    bool        graph_used = false;
    bool        second_verifier_ok = false;
    bool        frontier_complete = true;
    uint32_t    endpoints = 0;
    double      endpoint_margin = 0.0;
    double      confidence = 0.0;
    std::vector<std::string> abstain_hints;
    // Phase-2 MR3 diagnostics (default-initialized for legacy path).
    bool        endpoint_dp_used = false;
    bool        endpoint_dp_exact = false;
    bool        path_claim_conflict = false;
};

// Deterministic lexical helpers shared by generator, router and reader.
std::vector<std::string> tokenize(const std::string & text);
uint32_t token_feature(const std::string & token) noexcept;
SparseVector features_from_tokens(const std::vector<std::string> & tokens);
SparseVector features_from_weighted(
    const std::vector<std::pair<std::string, double>> & weighted);
bool is_entity_token(const std::string & token) noexcept;
std::vector<Triple> parse_triples(const std::string & text);
std::vector<std::string> extract_entities(const std::string & text);

// Independent reader: build a graph from selected record text only, enumerate
// simple paths of exactly `hops` edges from `seed_entity`, and return the unique
// terminal entity (OK) or a typed NODATA reason. Quarantined records are ignored.
ChainVerdict verify_chain(const std::vector<Record> & records,
                          const std::vector<std::string> & selected_ids,
                          const std::string & seed_entity,
                          uint32_t hops);

// Second independent reader (MR2): distinct whitespace-stream FACT extractor,
// explicit selected-record conflict detection and exact-hop BFS. Used as a
// cross-evidence check; never shares state with verify_chain.
ChainVerdict verify_chain_second(const std::vector<Record> & records,
                                 const std::vector<std::string> & selected_ids,
                                 const std::string & seed_entity,
                                 uint32_t hops);

// Query decomposition helper (MR2): infer the ordered relation sequence asked
// by natural-language question text from the corpus relation vocabulary.
std::vector<std::string> infer_relation_sequence(
    const std::string & question,
    const std::vector<std::string> & known_relations,
    uint32_t hops);

RouteResult route(const std::vector<Record> & records,
                  const Query & query,
                  const Config & config);

} // namespace memory_chain
} // namespace cyber_llama

#endif
