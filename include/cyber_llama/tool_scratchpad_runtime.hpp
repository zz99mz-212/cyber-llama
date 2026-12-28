// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_p2t1 addition
// (module tool_scratchpad_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md).
// Origin: original-invention for deterministic token-scratchpad / tool-loop
// vs internal latent/compiled multi-hop regime R&D.
// Clean-room: authored for cyber-llama from standard permutation/affine/stack/
// constraint algebra and deterministic test design; no third-party code copied.
// Provenance note: author declaration observed on disk; not an independent
// legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// tool_scratchpad_runtime.hpp - P2-T1 deterministic regime simulator for
// externalized token-scratchpad / tool loops vs internal latent / compiled
// multi-hop under matched compute/token/byte accounting.
//
// SCOPE / CLAIM BOUNDARY
// ----------------------
// Classical CPU deterministic arithmetic over a synthetic task suite with
// planted exact ground truth. This is a mechanism/regime simulator, not a live
// language model, not a trained transformer, and not a natural-language
// reasoning claim. The simulated stochastic-decoding noise block is an explicit
// noise model, not a live model measurement. No quantum/GPU/physical claim.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tool_scratchpad {

inline constexpr uint32_t kN = 64;
inline constexpr uint32_t kRelations = 6;
inline constexpr uint32_t kDim = 64;
inline constexpr uint64_t kPassFlops = 2ULL * kDim * kDim;   // 8192
inline constexpr uint64_t kPassBytes = kDim * kDim * 8ULL;   // 32768
inline constexpr uint32_t kCompileBaseFlops = kDim * kDim;   // 4096
inline constexpr uint64_t kCacheWriteBytes = 32;
inline constexpr uint64_t kCacheReadBytes = 16;

const char * execution_class() noexcept;
const char * scope_note() noexcept;

// Deterministic SplitMix64 RNG.
struct Rng {
    uint64_t state = 0;
    explicit Rng(uint64_t seed);
    uint64_t next();
    uint32_t below(uint32_t n);
};

// Lexical token units: each alphanumeric run and each non-whitespace
// punctuation character counts as one token.
uint64_t lexical_token_units(const std::string & text);

struct Relations {
    uint32_t n_entities = 0;
    uint32_t n_relations = 0;
    std::vector<std::vector<uint32_t>> forward;
    std::vector<std::vector<uint32_t>> inverse;
};

Relations build_relations(uint32_t n_entities, uint32_t n_relations,
                          uint64_t seed);
uint32_t apply_relation(const Relations & rel, uint32_t entity,
                        int32_t relation, bool inverse);

struct Hop {
    int32_t relation = 0;
    bool inverse = false;
};

struct PermOp {
    // kind 0 = swap(a,b), 1 = rotate_left(a), 2 = reverse_full
    int32_t kind = 0;
    uint32_t a = 0;
    uint32_t b = 0;
};

uint32_t apply_perm_op(uint32_t pos, const PermOp & op);

struct StackOp {
    // kind 0 = push(value), 1 = pop
    int32_t kind = 0;
    uint32_t value = 0;
};

// Returns (sum_popped mod 64 + 3*depth) mod 64 for a valid op sequence.
uint32_t reference_stack_answer(const std::vector<StackOp> & ops,
                                uint32_t * out_sum = nullptr,
                                uint32_t * out_depth = nullptr);

struct Task {
    std::string id;
    std::string family;
    std::string split;
    uint32_t index = 0;      // global index within split
    uint32_t family_index = 0;
    uint32_t pair_id = 0;
    uint32_t variant = 0;    // 0 = A, 1 = B
    uint32_t k = 0;          // primary sequence length (cost formula)
    bool shared_prefix = false;

    // Expected answer (int/string/"INFEASIBLE"/"ABSTAIN").
    std::string expected;
    bool expects_abstain = false;
    bool planning_sat = true;

    // multi_hop
    uint32_t start = 0;
    std::vector<Hop> hops;
    // arithmetic
    uint32_t arith_x0 = 0;
    std::vector<std::pair<uint32_t, uint32_t>> arith_ops;
    // stateful_perm
    uint32_t perm_item = 0;
    std::vector<PermOp> perm_ops;
    // stateful_stack
    std::vector<StackOp> stack_ops;

    // retrieval / ambiguity
    std::vector<std::pair<std::string, std::string>> kb_facts;
    std::string query_key;      // normalized query / first key
    std::string raw_query;      // possibly malformed serialized query
    std::string amb_kind;       // unique/conflict/prefix/missing
    bool malformed = false;

    // planning
    uint32_t plan_n = 0;
    std::vector<std::pair<uint32_t, uint32_t>> plan_edges;
};

std::vector<Task> generate_tasks(const std::string & split, uint64_t seed,
                                 uint32_t per_type = 20);
const std::vector<std::string> & all_families();

// Split-level KB used by retrieval/ambiguity tasks: value(i) corresponds to
// index kb_next[i] (keys k<i> -> values v<kb_next[i]>).
struct SplitKB {
    std::vector<uint32_t> next;
};

SplitKB build_split_kb(uint64_t seed);

struct Cost {
    uint64_t dense_flops = 0;
    uint64_t dense_bytes = 0;
    uint64_t compile_flops = 0;
    uint64_t compile_bytes = 0;
    uint64_t token_units = 0;
    uint64_t trace_bytes = 0;
    uint64_t tool_calls = 0;
    uint64_t tool_bytes = 0;
    uint64_t cache_writes = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_bytes = 0;
    uint64_t steps = 0;
};

struct DenseMatrix {
    uint32_t dim = 0;
    std::vector<double> w; // row-major dim x dim
};

std::vector<double> one_hot(uint32_t dim, uint32_t index);
std::vector<double> matvec(const DenseMatrix & m, const std::vector<double> & x);
uint32_t argmax(const std::vector<double> & y);
DenseMatrix fit_ridge(const std::vector<std::vector<double>> & X,
                      const std::vector<std::vector<double>> & Y,
                      uint32_t dim, double lambda);
DenseMatrix identity_matrix(uint32_t dim);

// Build dense permutation matrix for an ordered op/hop sequence.
DenseMatrix dense_from_multi_hop(const Relations & rel,
                                 const std::vector<Hop> & hops);
DenseMatrix dense_from_arith(const std::vector<std::pair<uint32_t, uint32_t>> & ops);
DenseMatrix dense_from_perm_ops(const std::vector<PermOp> & ops);

// Topological order validation / reference order for planning.
bool is_valid_topological_order(const Task & task, const std::string & answer);
std::string reference_topological_order(const Task & task);

// Family models fit on DEV tasks only (ridge baselines, shared transition,
// dev-tuned loop iterations).
struct FamilyModels {
    DenseMatrix single_pass;
    DenseMatrix shared_transition;
    int best_safe_T = 1;
    bool have_ridge = false;
};

struct SplitContext {
    std::string split;
    uint64_t seed = 0;
    Relations relations;
    SplitKB kb;
    std::unordered_map<std::string, FamilyModels> models;
};

SplitContext build_dev_context(uint64_t dev_seed);

// Cache state for cached arms (persistent across a task workload).
struct CacheState {
    std::unordered_map<std::string, std::string> kv;
    uint64_t writes = 0;
    uint64_t hits = 0;
};

// Result of one arm on one task at one token budget.
struct ArmResult {
    std::string answer = "ABSTAIN";
    bool abstain = true;
    bool truncated = false;
    bool reference = false;
    std::string trace;
    Cost cost;
};

// Arm names (configured per family by driver/judge).
const std::vector<std::string> & arm_names_for_family(const std::string & family);

// Evaluate `arm` for `task` at token budget `budget`, given DEV models using
// `applied` (context/models for the task's split), and persistent cache.
ArmResult evaluate_arm(const SplitContext & ctx, const Task & task,
                       const std::string & arm, uint32_t budget,
                       CacheState * cache);

// Per-task call byte cost for tool arms.
uint64_t tool_call_bytes_for(const Task & task);

// Noise model parameter constants (simulated, not live).
inline constexpr double kNoiseSlipProb = 0.04;
inline constexpr double kNoiseDetectProb = 0.80;

} // namespace tool_scratchpad
} // namespace cyber_llama
