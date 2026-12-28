// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_n2 addition
// (module loopfree_multihop_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md).
// Origin: original-invention for deterministic loop-free compiled-hop R&D.
// Clean-room: authored for cyber-llama from standard permutation/matrix algebra
// and deterministic test design; no third-party code copied.
// Provenance note: author declaration observed on disk; not an independent
// legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// loopfree_multihop_runtime.hpp - deterministic loop-free compiled-hop R&D
// prototype (N2).
//
// SCOPE / CLAIM BOUNDARY
// ----------------------
// Classical CPU deterministic arithmetic over a synthetic relational task
// family with planted exact ground truth. This is a mechanism experiment, not
// a live language model, not a trained transformer, and not a natural-language
// reasoning claim. No quantum, GPU or physical-space claim is made.
//
// Mechanism under test: compile an ordered multi-hop sequence of relation
// permutations into ONE static dense weight matrix C = P_k ... P_1 (a static
// feature/weight composition), then run a single dense matvec y = C x (one
// inference pass, no runtime hop loop). Matched controls include single-hop,
// budget-matched ridge single-pass, shared recurrent loop, per-hop runtime
// loop, token-scratchpad/tool loop, and shuffled/random/decoy negatives.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace loopfree_hop {

const char * execution_class() noexcept;
const char * scope_note() noexcept;

// Deterministic SplitMix64 RNG (stable across platforms).
struct Rng {
    uint64_t state = 0;
    explicit Rng(uint64_t seed);
    uint64_t next();
    uint32_t below(uint32_t n);
};

struct Relations {
    uint32_t n_entities = 0;
    uint32_t n_relations = 0;
    // forward[r][e] = image of e under relation r
    std::vector<std::vector<uint32_t>> forward;
    // inverse[r][e] = preimage of e under relation r
    std::vector<std::vector<uint32_t>> inverse;
};

Relations build_relations(uint32_t n_entities, uint32_t n_relations,
                          uint64_t seed);
uint32_t apply_relation(const Relations & rel, uint32_t entity,
                        int32_t relation, bool inverse);

struct Hop {
    int32_t relation = -1;
    bool inverse = false;
};

struct Task {
    std::string id;
    std::string type;
    std::string split;
    uint32_t start = 0;
    uint32_t expected = 0;
    std::vector<Hop> hops;
    bool has_decoy = false;
    uint32_t decoy_expected = 0;
    std::vector<Hop> decoy_hops;

    uint32_t hops_count() const {
        return static_cast<uint32_t>(hops.size());
    }
};

// 8 types x per_type tasks. Split string is only stored in Task::split; the
// caller passes the frozen split seed.
std::vector<Task> generate_tasks(const std::string & split, uint64_t seed,
                                 uint32_t per_type = 15);
uint32_t reference_endpoint(const Relations & rel, uint32_t start,
                            const std::vector<Hop> & hops);

struct Cost {
    uint64_t compile_flops = 0;
    uint64_t compile_bytes = 0;
    uint64_t inference_flops = 0;
    uint64_t inference_bytes = 0;
    uint64_t steps = 0;
    uint64_t emitted_tokens = 0;
    uint64_t emitted_bytes = 0;

    Cost & operator+=(const Cost & other) {
        compile_flops += other.compile_flops;
        compile_bytes += other.compile_bytes;
        inference_flops += other.inference_flops;
        inference_bytes += other.inference_bytes;
        steps += other.steps;
        emitted_tokens += other.emitted_tokens;
        emitted_bytes += other.emitted_bytes;
        return *this;
    }
};

struct DenseMatrix {
    uint32_t dim = 0;
    std::vector<double> w; // row-major dim x dim
};

std::vector<double> one_hot(uint32_t dim, uint32_t index);
DenseMatrix dense_from_position(const std::vector<uint32_t> & position);
DenseMatrix dense_from_hops(const Relations & rel,
                            const std::vector<Hop> & hops, Cost * cost);
std::vector<DenseMatrix> build_relation_bank(const Relations & rel);
std::vector<double> matvec(const DenseMatrix & m,
                           const std::vector<double> & x, Cost * cost);
uint32_t argmax(const std::vector<double> & y);
uint64_t lexical_token_units(const std::string & text);

struct ArmResult {
    uint32_t predicted = 0;
    bool correct = false;
    Cost cost;
    std::string trace;
};

ArmResult run_compiled(const Relations & rel, const Task & task, uint32_t dim);
ArmResult run_single_pass_first_hop(const Relations & rel, const Task & task,
                                    uint32_t dim);
ArmResult run_runtime_hop_loop(const Relations & rel, const Task & task,
                               uint32_t dim,
                               const std::vector<DenseMatrix> * bank = nullptr);
ArmResult run_token_loop(const Relations & rel, const Task & task);
ArmResult run_shuffled_compile(const Relations & rel, const Task & task,
                               uint32_t dim, uint64_t task_seed);
ArmResult run_random_operator(const Task & task, uint32_t dim,
                              uint64_t task_seed);
ArmResult run_decoy_branch(const Relations & rel, const Task & task,
                           uint32_t dim);

// Ridge regression W = argmin ||X W - Y||^2 + lambda ||W||^2 on caller DEV rows.
// Deterministic normal-equation Gaussian elimination (X^T X + lambda I) W = X^T Y.
DenseMatrix fit_ridge(const std::vector<std::vector<double>> & X,
                      const std::vector<std::vector<double>> & Y,
                      uint32_t dim, double lambda);
ArmResult run_ridge_single_pass(const DenseMatrix & w, const Task & task,
                                uint32_t dim);
ArmResult run_shared_recurrent(const DenseMatrix & u, const Task & task,
                               uint32_t dim);

uint64_t fnv1a64(const std::string & text);
std::string fnv1a64_hex(const std::string & text);

} // namespace loopfree_hop
} // namespace cyber_llama
