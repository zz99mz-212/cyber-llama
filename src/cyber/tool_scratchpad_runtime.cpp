// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_p2t1 addition
// (module tool_scratchpad_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md).
// Origin: original-invention for deterministic token-scratchpad / tool-loop
// vs internal latent/compiled multi-hop regime R&D.
// Clean-room: authored for cyber-llama from standard permutation/affine/stack/
// constraint algebra and deterministic test design; no third-party code copied.
#include "cyber_llama/tool_scratchpad_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>

namespace cyber_llama {
namespace tool_scratchpad {

const char * execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic-regime-simulator";
}
const char * scope_note() noexcept {
    return "Synthetic deterministic task families with planted ground truth; "
           "mechanism/regime simulator, not a live language model, not a "
           "trained transformer, no quantum/GPU/physical claim. Simulated "
           "noise block is an explicit noise model, not live sampling.";
}

Rng::Rng(uint64_t seed) : state(seed) {}
uint64_t Rng::next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
uint32_t Rng::below(uint32_t n) {
    if (n == 0) return 0;
    return static_cast<uint32_t>(next() % static_cast<uint64_t>(n));
}

uint64_t lexical_token_units(const std::string & text) {
    uint64_t count = 0;
    bool in_alnum = false;
    for (unsigned char c : text) {
        const bool alnum = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
                           (c >= 'A' && c <= 'Z');
        const bool space = c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                           c == '\f' || c == '\v';
        if (alnum) {
            if (!in_alnum) ++count;
            in_alnum = true;
        } else {
            in_alnum = false;
            if (!space) ++count;
        }
    }
    return count;
}

Relations build_relations(uint32_t n_entities, uint32_t n_relations,
                          uint64_t seed) {
    Relations rel;
    rel.n_entities = n_entities;
    rel.n_relations = n_relations;
    rel.forward.resize(n_relations, std::vector<uint32_t>(n_entities));
    rel.inverse.resize(n_relations, std::vector<uint32_t>(n_entities));
    for (uint32_t r = 0; r < n_relations; ++r) {
        std::vector<uint32_t> perm(n_entities);
        for (uint32_t i = 0; i < n_entities; ++i) perm[i] = i;
        Rng rng(seed ^ (0x9E3779B97F4A7C15ULL * (r + 1)) ^
                0x5254524E44000000ULL);
        for (uint32_t i = n_entities; i > 1; --i) {
            const uint32_t j = rng.below(i);
            std::swap(perm[i - 1], perm[j]);
        }
        // Ensure non-identity.
        bool id = true;
        for (uint32_t i = 0; i < n_entities; ++i)
            if (perm[i] != i) id = false;
        if (id) std::swap(perm[0], perm[1]);
        for (uint32_t i = 0; i < n_entities; ++i) {
            rel.forward[r][i] = perm[i];
            rel.inverse[r][perm[i]] = i;
        }
    }
    return rel;
}

uint32_t apply_relation(const Relations & rel, uint32_t entity,
                        int32_t relation, bool inverse) {
    const uint32_t r = static_cast<uint32_t>(relation) % rel.n_relations;
    return inverse ? rel.inverse[r][entity] : rel.forward[r][entity];
}

uint32_t apply_perm_op(uint32_t pos, const PermOp & op) {
    if (op.kind == 0) {
        if (pos == op.a) return op.b;
        if (pos == op.b) return op.a;
        return pos;
    }
    if (op.kind == 1) {
        const uint32_t s = op.a % kN;
        return (pos + kN - s) % kN;
    }
    return (kN - 1) - pos;
}

uint32_t reference_stack_answer(const std::vector<StackOp> & ops,
                                uint32_t * out_sum, uint32_t * out_depth) {
    std::vector<uint32_t> stack;
    uint64_t sum = 0;
    for (const StackOp & op : ops) {
        if (op.kind == 0) {
            stack.push_back(op.value % kN);
        } else if (!stack.empty()) {
            sum += stack.back();
            stack.pop_back();
        }
    }
    if (out_sum) *out_sum = static_cast<uint32_t>(sum % kN);
    if (out_depth) *out_depth = static_cast<uint32_t>(stack.size());
    return static_cast<uint32_t>((sum % kN + 3ULL * (stack.size() % kN)) % kN);
}

SplitKB build_split_kb(uint64_t seed) {
    SplitKB kb;
    kb.next.resize(kN);
    for (uint32_t i = 0; i < kN; ++i) kb.next[i] = i;
    Rng rng(seed ^ 0x4B424B0000000000ULL);
    for (uint32_t i = kN; i > 1; --i) {
        const uint32_t j = rng.below(i);
        std::swap(kb.next[i - 1], kb.next[j]);
    }
    bool id = true;
    for (uint32_t i = 0; i < kN; ++i)
        if (kb.next[i] != i) id = false;
    if (id) std::swap(kb.next[0], kb.next[1]);
    return kb;
}

const std::vector<std::string> & all_families() {
    static const std::vector<std::string> f = {
            "multi_hop",    "arithmetic",   "retrieval",     "planning",
            "stateful_perm", "stateful_stack", "ambiguity"};
    return f;
}

namespace {

uint64_t mix_seed(uint64_t a, uint64_t b) {
    uint64_t z = a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6) + (a >> 2));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::string kname(uint32_t i) { return "k" + std::to_string(i); }
std::string vname(uint32_t i) { return "v" + std::to_string(i); }

void gen_stack_op(Rng & rng, uint32_t & depth, StackOp & out) {
    if (depth == 0 || rng.below(100) >= 45) {
        out.kind = 0;
        out.value = rng.below(kN);
        ++depth;
    } else {
        out.kind = 1;
        out.value = 0;
        --depth;
    }
}

PermOp gen_perm_op(Rng & rng) {
    PermOp op;
    op.kind = static_cast<int32_t>(rng.below(3));
    if (op.kind == 0) {
        op.a = rng.below(kN);
        op.b = rng.below(kN);
        if (op.a == op.b) op.b = (op.b + 1) % kN;
    } else if (op.kind == 1) {
        op.a = 1 + rng.below(kN - 1);
        op.b = 0;
    } else {
        op.a = 0;
        op.b = 0;
    }
    return op;
}

void gen_arith_op(Rng & rng, uint32_t & a, uint32_t & b) {
    static const uint32_t odds[3] = {1, 3, 5};
    a = odds[rng.below(3)];
    b = rng.below(kN);
}

std::string norm_query(const std::string & raw) {
    size_t b = 0, e = raw.size();
    while (b < e && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\n'))
        ++b;
    while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' ||
                     raw[e - 1] == '\n' || raw[e - 1] == '?'))
        --e;
    return raw.substr(b, e - b);
}

} // namespace

std::vector<Task> generate_tasks(const std::string & split, uint64_t seed,
                                 uint32_t per_type) {
    const Relations rel = build_relations(kN, kRelations, seed);
    const SplitKB kb = build_split_kb(seed);
    std::vector<Task> out;
    const uint32_t n_fam = static_cast<uint32_t>(all_families().size());
    for (uint32_t fam_id = 0; fam_id < n_fam; ++fam_id) {
        const std::string & family = all_families()[fam_id];
        for (uint32_t fi = 0; fi < per_type; ++fi) {
            Task t;
            t.family = family;
            t.split = split;
            t.family_index = fi;
            t.pair_id = fi / 2;
            t.variant = fi % 2;
            t.index = static_cast<uint32_t>(out.size());
            t.id = split + "-" + family + "-" + std::to_string(fi);
            const uint64_t pair_seed =
                    mix_seed(seed, 0x5041495200000000ULL + fam_id * 1000ULL +
                                      t.pair_id);
            const uint64_t var_seed =
                    mix_seed(pair_seed, 0x5641520000000000ULL + t.variant);
            Rng prng(pair_seed);
            Rng vrng(var_seed);

            if (family == "multi_hop") {
                t.k = 1 + (t.pair_id % 6);
                t.start = prng.below(kN);
                const uint32_t prefix_len = t.k - 1;
                std::vector<Hop> prefix;
                for (uint32_t i = 0; i < prefix_len; ++i) {
                    Hop h;
                    h.relation = static_cast<int32_t>(prng.below(kRelations));
                    h.inverse = prng.below(2) == 0;
                    prefix.push_back(h);
                }
                Hop last;
                last.relation = static_cast<int32_t>(vrng.below(kRelations));
                last.inverse = vrng.below(2) == 0;
                t.hops = prefix;
                t.hops.push_back(last);
                uint32_t cur = t.start;
                for (const Hop & h : t.hops)
                    cur = apply_relation(rel, cur, h.relation, h.inverse);
                t.expected = std::to_string(cur);
                t.shared_prefix = (t.variant == 1 && t.k >= 2);
            } else if (family == "arithmetic") {
                t.k = 1 + (t.pair_id % 8);
                t.arith_x0 = prng.below(kN);
                const uint32_t prefix_len = t.k - 1;
                for (uint32_t i = 0; i < prefix_len; ++i) {
                    uint32_t a, b;
                    gen_arith_op(prng, a, b);
                    t.arith_ops.emplace_back(a, b);
                }
                uint32_t a, b;
                gen_arith_op(vrng, a, b);
                t.arith_ops.emplace_back(a, b);
                uint32_t cur = t.arith_x0;
                for (auto & op : t.arith_ops)
                    cur = (op.first * cur + op.second) % kN;
                t.expected = std::to_string(cur);
                t.shared_prefix = (t.variant == 1 && t.k >= 2);
            } else if (family == "retrieval") {
                t.k = 1 + (t.pair_id % 3);
                if (t.variant == 1) t.k = 1 + ((t.pair_id + 1) % 3);
                const uint32_t start_idx = prng.below(kN);
                uint32_t idx = start_idx;
                for (uint32_t i = 0; i < t.k; ++i) {
                    const uint32_t nxt = kb.next[idx];
                    t.kb_facts.emplace_back(kname(idx), vname(nxt));
                    if (i + 1 == t.k) t.expected = vname(nxt);
                    else idx = nxt;
                }
                t.query_key = kname(start_idx);
                t.malformed = (fi % 5 == 4);
                t.raw_query = t.malformed ? (" " + t.query_key + "? ")
                                          : t.query_key;
                t.shared_prefix = (t.variant == 1);
            } else if (family == "planning") {
                t.plan_n = 4 + (t.pair_id % 4);
                t.k = t.plan_n;
                const bool unsat = (t.pair_id % 4 == 3);
                t.planning_sat = !unsat;
                // Hidden total order (nontrivial: item indices are shuffled so
                // the naive template 0..n-1 generally violates constraints).
                std::vector<uint32_t> hidden(t.plan_n);
                for (uint32_t i = 0; i < t.plan_n; ++i) hidden[i] = i;
                for (uint32_t i = t.plan_n; i > 1; --i) {
                    const uint32_t j = prng.below(i);
                    std::swap(hidden[i - 1], hidden[j]);
                }
                std::vector<std::pair<uint32_t, uint32_t>> edges;
                for (uint32_t i = 0; i + 1 < t.plan_n; ++i)
                    edges.emplace_back(hidden[i], hidden[i + 1]);
                const uint32_t extra = 1 + prng.below(3);
                for (uint32_t e = 0; e < extra; ++e) {
                    uint32_t a = vrng.below(t.plan_n);
                    uint32_t b = vrng.below(t.plan_n);
                    if (a > b) std::swap(a, b);
                    if (a == b) b = (b + 1) % t.plan_n;
                    if (a > b) std::swap(a, b);
                    if (a != b) edges.emplace_back(hidden[a], hidden[b]);
                }
                if (unsat) edges.emplace_back(hidden[t.plan_n - 1], hidden[0]);
                // Deduplicate while preserving order.
                for (auto & e : edges) {
                    bool dup = false;
                    for (auto & k : t.plan_edges)
                        if (k == e) dup = true;
                    if (!dup) t.plan_edges.push_back(e);
                }
                t.expected = t.planning_sat ? "VALID" : "INFEASIBLE";
                t.malformed = (fi % 5 == 4);
            } else if (family == "stateful_perm") {
                t.k = 2 + (t.pair_id % 9);
                t.perm_item = prng.below(kN);
                const uint32_t prefix_len = t.k - 1;
                for (uint32_t i = 0; i < prefix_len; ++i)
                    t.perm_ops.push_back(gen_perm_op(prng));
                t.perm_ops.push_back(gen_perm_op(vrng));
                uint32_t pos = t.perm_item;
                for (const PermOp & op : t.perm_ops)
                    pos = apply_perm_op(pos, op);
                t.expected = std::to_string(pos);
                t.shared_prefix = (t.variant == 1 && t.k >= 2);
            } else if (family == "stateful_stack") {
                t.k = 4 + (t.pair_id % 9);
                const uint32_t prefix_len = t.k - 2;
                uint32_t depth = 0;
                for (uint32_t i = 0; i < prefix_len; ++i) {
                    StackOp op;
                    gen_stack_op(prng, depth, op);
                    t.stack_ops.push_back(op);
                }
                for (uint32_t i = 0; i < 2; ++i) {
                    StackOp op;
                    gen_stack_op(vrng, depth, op);
                    t.stack_ops.push_back(op);
                }
                t.expected = std::to_string(reference_stack_answer(t.stack_ops));
                t.shared_prefix = (t.variant == 1 && t.k >= 4);
            } else if (family == "ambiguity") {
                t.k = 1;
                const uint32_t kind = fi % 4;
                if (kind == 0) {
                    const uint32_t i = vrng.below(kN);
                    t.query_key = kname(i);
                    const std::string val = vname(kb.next[i]);
                    t.kb_facts.emplace_back(t.query_key, val);
                    t.expected = val;
                    t.expects_abstain = false;
                    t.amb_kind = "unique";
                } else if (kind == 1) {
                    const uint32_t i = vrng.below(kN);
                    t.query_key = kname(i);
                    const std::string v1 = vname(kb.next[i]);
                    uint32_t j = (kb.next[i] + 7 + vrng.below(kN - 1)) % kN;
                    if (j == kb.next[i]) j = (j + 1) % kN;
                    const std::string v2 = vname(j);
                    t.kb_facts.emplace_back(t.query_key, v1);
                    t.kb_facts.emplace_back(t.query_key, v2);
                    t.expected = "ABSTAIN";
                    t.expects_abstain = true;
                    t.amb_kind = "conflict";
                } else if (kind == 2) {
                    const uint32_t d = vrng.below(6);
                    t.query_key = kname(d);
                    const std::string other = t.query_key + "0";
                    const std::string v1 = vname(kb.next[d]);
                    uint32_t j = (kb.next[d] + 11) % kN;
                    if (j == kb.next[d]) j = (j + 1) % kN;
                    const std::string v2 = vname(j);
                    t.kb_facts.emplace_back(t.query_key, v1);
                    t.kb_facts.emplace_back(other, v2);
                    t.expected = "ABSTAIN";
                    t.expects_abstain = true;
                    t.amb_kind = "prefix";
                } else {
                    const uint32_t i = vrng.below(kN);
                    t.query_key = "m" + std::to_string(i);
                    t.kb_facts.emplace_back(kname(i), vname(kb.next[i]));
                    t.expected = "ABSTAIN";
                    t.expects_abstain = true;
                    t.amb_kind = "missing";
                }
                t.raw_query = t.query_key;
                t.shared_prefix = false;
            }
            out.push_back(std::move(t));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Linear algebra helpers
// ---------------------------------------------------------------------------
std::vector<double> one_hot(uint32_t dim, uint32_t index) {
    std::vector<double> v(dim, 0.0);
    if (dim > 0) v[index % dim] = 1.0;
    return v;
}
std::vector<double> matvec(const DenseMatrix & m, const std::vector<double> & x) {
    std::vector<double> y(m.dim, 0.0);
    for (uint32_t r = 0; r < m.dim; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < m.dim; ++c)
            acc += m.w[static_cast<size_t>(r) * m.dim + c] * x[c];
        y[r] = acc;
    }
    return y;
}
uint32_t argmax(const std::vector<double> & y) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < y.size(); ++i)
        if (y[i] > y[best]) best = i;
    return best;
}
DenseMatrix identity_matrix(uint32_t dim) {
    DenseMatrix m;
    m.dim = dim;
    m.w.assign(static_cast<size_t>(dim) * dim, 0.0);
    for (uint32_t i = 0; i < dim; ++i) m.w[static_cast<size_t>(i) * dim + i] = 1.0;
    return m;
}
DenseMatrix fit_ridge(const std::vector<std::vector<double>> & X,
                      const std::vector<std::vector<double>> & Y,
                      uint32_t dim, double lambda) {
    const uint32_t ncols = dim;
    std::vector<double> A(static_cast<size_t>(ncols) * ncols, 0.0);
    std::vector<double> B(static_cast<size_t>(ncols) * ncols, 0.0);
    for (size_t n = 0; n < X.size(); ++n) {
        const auto & x = X[n];
        const auto & y = Y[n];
        for (uint32_t i = 0; i < ncols; ++i) {
            if (x[i] == 0.0) continue;
            for (uint32_t j = 0; j < ncols; ++j) {
                A[static_cast<size_t>(i) * ncols + j] += x[i] * x[j];
                B[static_cast<size_t>(i) * ncols + j] += x[i] * y[j];
            }
        }
    }
    for (uint32_t i = 0; i < ncols; ++i)
        A[static_cast<size_t>(i) * ncols + i] += lambda;
    // Augmented [A | B], Gauss-Jordan with partial pivoting.
    std::vector<double> M(static_cast<size_t>(ncols) * (2 * ncols), 0.0);
    for (uint32_t i = 0; i < ncols; ++i) {
        for (uint32_t j = 0; j < ncols; ++j) {
            M[static_cast<size_t>(i) * (2 * ncols) + j] =
                    A[static_cast<size_t>(i) * ncols + j];
            M[static_cast<size_t>(i) * (2 * ncols) + ncols + j] =
                    B[static_cast<size_t>(i) * ncols + j];
        }
    }
    const uint32_t width = 2 * ncols;
    for (uint32_t c = 0; c < ncols; ++c) {
        uint32_t piv = c;
        double best = std::fabs(M[static_cast<size_t>(c) * width + c]);
        for (uint32_t r = c + 1; r < ncols; ++r) {
            const double v = std::fabs(M[static_cast<size_t>(r) * width + c]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-12) continue;
        if (piv != c) {
            for (uint32_t j = 0; j < width; ++j)
                std::swap(M[static_cast<size_t>(c) * width + j],
                          M[static_cast<size_t>(piv) * width + j]);
        }
        const double diag = M[static_cast<size_t>(c) * width + c];
        for (uint32_t j = 0; j < width; ++j)
            M[static_cast<size_t>(c) * width + j] /= diag;
        for (uint32_t r = 0; r < ncols; ++r) {
            if (r == c) continue;
            const double f = M[static_cast<size_t>(r) * width + c];
            if (f == 0.0) continue;
            for (uint32_t j = 0; j < width; ++j)
                M[static_cast<size_t>(r) * width + j] -=
                        f * M[static_cast<size_t>(c) * width + j];
        }
    }
    DenseMatrix W;
    W.dim = dim;
    W.w.assign(static_cast<size_t>(dim) * dim, 0.0);
    // Normal equations rows are input features i and columns output features j;
    // matvec expects W[row=output j][col=input i].
    for (uint32_t i = 0; i < ncols; ++i)
        for (uint32_t j = 0; j < ncols; ++j)
            W.w[static_cast<size_t>(j) * dim + i] =
                    M[static_cast<size_t>(i) * width + ncols + j];
    return W;
}

DenseMatrix dense_from_multi_hop(const Relations & rel,
                                 const std::vector<Hop> & hops) {
    DenseMatrix m;
    m.dim = kDim;
    m.w.assign(static_cast<size_t>(kDim) * kDim, 0.0);
    for (uint32_t p = 0; p < kDim; ++p) {
        uint32_t cur = p;
        for (const Hop & h : hops)
            cur = apply_relation(rel, cur, h.relation, h.inverse);
        m.w[static_cast<size_t>(cur) * kDim + p] = 1.0;
    }
    return m;
}
DenseMatrix dense_from_arith(
        const std::vector<std::pair<uint32_t, uint32_t>> & ops) {
    DenseMatrix m;
    m.dim = kDim;
    m.w.assign(static_cast<size_t>(kDim) * kDim, 0.0);
    for (uint32_t p = 0; p < kDim; ++p) {
        uint32_t cur = p;
        for (auto & op : ops) cur = (op.first * cur + op.second) % kN;
        m.w[static_cast<size_t>(cur) * kDim + p] = 1.0;
    }
    return m;
}
DenseMatrix dense_from_perm_ops(const std::vector<PermOp> & ops) {
    DenseMatrix m;
    m.dim = kDim;
    m.w.assign(static_cast<size_t>(kDim) * kDim, 0.0);
    for (uint32_t p = 0; p < kDim; ++p) {
        uint32_t cur = p;
        for (const PermOp & op : ops) cur = apply_perm_op(cur, op);
        m.w[static_cast<size_t>(cur) * kDim + p] = 1.0;
    }
    return m;
}

bool is_valid_topological_order(const Task & task, const std::string & answer) {
    if (task.family != "planning" || !task.planning_sat) return false;
    std::vector<int> order;
    std::stringstream ss(answer);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) return false;
        try {
            size_t pos = 0;
            int val = std::stoi(item, &pos);
            if (pos != item.size()) return false;
            order.push_back(val);
        } catch (...) {
            return false;
        }
    }
    if (order.size() != task.plan_n) return false;
    std::vector<int> seen(task.plan_n, 0);
    for (int v : order) {
        if (v < 0 || v >= static_cast<int>(task.plan_n)) return false;
        if (seen[v]) return false;
        seen[v] = 1;
    }
    std::vector<int> pos(task.plan_n, 0);
    for (uint32_t i = 0; i < order.size(); ++i) pos[order[i]] = static_cast<int>(i);
    for (auto & e : task.plan_edges)
        if (pos[e.first] >= pos[e.second]) return false;
    return true;
}

std::string reference_topological_order(const Task & task) {
    const uint32_t n = task.plan_n;
    std::vector<int> indeg(n, 0);
    std::vector<std::vector<uint32_t>> adj(n);
    for (auto & e : task.plan_edges) {
        adj[e.first].push_back(e.second);
        ++indeg[e.second];
    }
    std::vector<int> used(n, 0);
    std::vector<uint32_t> order;
    for (uint32_t step = 0; step < n; ++step) {
        int pick = -1;
        for (uint32_t i = 0; i < n; ++i) {
            if (!used[i] && indeg[i] == 0) {
                pick = static_cast<int>(i);
                break;
            }
        }
        if (pick < 0) return "INFEASIBLE";
        used[pick] = 1;
        order.push_back(static_cast<uint32_t>(pick));
        for (uint32_t v : adj[pick]) --indeg[v];
    }
    std::string out;
    for (size_t i = 0; i < order.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(order[i]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// DEV model fitting / split context
// ---------------------------------------------------------------------------
namespace {

uint32_t task_input_index(const Task & t) {
    if (t.family == "multi_hop") return t.start;
    if (t.family == "arithmetic") return t.arith_x0;
    if (t.family == "stateful_perm") return t.perm_item;
    if (t.family == "stateful_stack") {
        if (!t.stack_ops.empty() && t.stack_ops[0].kind == 0)
            return t.stack_ops[0].value % kN;
        return 0;
    }
    return 0;
}
uint32_t expected_index(const Task & t) {
    try {
        return static_cast<uint32_t>(std::stoul(t.expected)) % kN;
    } catch (...) {
        return 0;
    }
}

std::string join_plan_order_local(const Task & task, uint32_t passes) {
    const uint32_t n = task.plan_n;
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    std::set<std::pair<uint32_t, uint32_t>> edges(task.plan_edges.begin(),
                                                  task.plan_edges.end());
    for (uint32_t pass = 0; pass < passes; ++pass) {
        bool swapped = false;
        for (uint32_t j = 0; j + 1 < n; ++j) {
            if (edges.count({order[j + 1], order[j]})) {
                std::swap(order[j], order[j + 1]);
                swapped = true;
            }
        }
        if (!swapped) break;
    }
    std::string out;
    for (uint32_t i = 0; i < n; ++i) {
        if (i) out += ",";
        out += std::to_string(order[i]);
    }
    return out;
}

bool local_repair_correct(const Task & task, uint32_t passes) {
    const std::string ans = join_plan_order_local(task, passes);
    if (task.planning_sat) return is_valid_topological_order(task, ans);
    return ans == "INFEASIBLE";
}

uint32_t shared_stack_answer(const Task & task, uint32_t T) {
    if (task.stack_ops.empty()) return 0;
    const StackOp first = task.stack_ops[0];
    std::vector<StackOp> ops;
    for (uint32_t i = 0; i < T; ++i) ops.push_back(first);
    return reference_stack_answer(ops);
}

} // namespace

SplitContext build_dev_context(uint64_t dev_seed) {
    SplitContext ctx;
    ctx.split = "dev";
    ctx.seed = dev_seed;
    ctx.relations = build_relations(kN, kRelations, dev_seed);
    ctx.kb = build_split_kb(dev_seed);
    const std::vector<Task> dev = generate_tasks("dev", dev_seed, 20);
    std::unordered_map<std::string, std::vector<Task>> by_family;
    for (const Task & t : dev) by_family[t.family].push_back(t);

    for (const std::string & family : all_families()) {
        FamilyModels fm;
        const auto & tasks = by_family[family];
        if (family == "multi_hop" || family == "arithmetic" ||
            family == "stateful_perm" || family == "stateful_stack") {
            std::vector<std::vector<double>> X, Y;
            for (const Task & t : tasks) {
                X.push_back(one_hot(kDim, task_input_index(t)));
                Y.push_back(one_hot(kDim, expected_index(t)));
            }
            fm.single_pass = fit_ridge(X, Y, kDim, 0.01);
            fm.have_ridge = true;
        }
        if (family == "multi_hop") {
            std::vector<std::vector<double>> X, Y;
            for (const Task & t : tasks) {
                uint32_t cur = t.start;
                for (const Hop & h : t.hops) {
                    const uint32_t nxt = apply_relation(
                            ctx.relations, cur, h.relation, h.inverse);
                    X.push_back(one_hot(kDim, cur));
                    Y.push_back(one_hot(kDim, nxt));
                    cur = nxt;
                }
            }
            fm.shared_transition = fit_ridge(X, Y, kDim, 0.01);
        } else if (family == "arithmetic") {
            std::vector<std::vector<double>> X, Y;
            for (const Task & t : tasks) {
                uint32_t cur = t.arith_x0;
                for (auto & op : t.arith_ops) {
                    const uint32_t nxt = (op.first * cur + op.second) % kN;
                    X.push_back(one_hot(kDim, cur));
                    Y.push_back(one_hot(kDim, nxt));
                    cur = nxt;
                }
            }
            fm.shared_transition = fit_ridge(X, Y, kDim, 0.01);
        } else if (family == "stateful_perm") {
            std::vector<std::vector<double>> X, Y;
            for (const Task & t : tasks) {
                for (const PermOp & op : t.perm_ops) {
                    for (uint32_t p = 0; p < kN; ++p) {
                        X.push_back(one_hot(kDim, p));
                        Y.push_back(one_hot(kDim, apply_perm_op(p, op)));
                    }
                }
            }
            fm.shared_transition = fit_ridge(X, Y, kDim, 0.01);
        }

        // DEV-tuned best_safe_loop T in 1..8.
        int best_T = 1;
        double best_acc = -1.0;
        for (int T = 1; T <= 8; ++T) {
            uint32_t correct = 0;
            for (const Task & t : tasks) {
                bool ok = false;
                if (family == "multi_hop" || family == "arithmetic" ||
                    family == "stateful_perm") {
                    std::vector<double> y =
                            one_hot(kDim, task_input_index(t));
                    for (int i = 0; i < T; ++i)
                        y = matvec(fm.shared_transition, y);
                    ok = argmax(y) == expected_index(t);
                } else if (family == "stateful_stack") {
                    ok = shared_stack_answer(t, static_cast<uint32_t>(T)) ==
                         expected_index(t);
                } else if (family == "planning") {
                    ok = local_repair_correct(t, static_cast<uint32_t>(T));
                } else {
                    // Retrieval/ambiguity internal abstain baseline: same for
                    // all T (accuracy 0 / expected-abstain fraction), choose 1.
                    ok = (t.expects_abstain);
                }
                if (ok) ++correct;
            }
            const double acc = tasks.empty()
                                       ? 0.0
                                       : static_cast<double>(correct) /
                                                 static_cast<double>(tasks.size());
            if (acc > best_acc) {
                best_acc = acc;
                best_T = T;
            }
        }
        fm.best_safe_T = best_T;
        ctx.models[family] = std::move(fm);
    }
    return ctx;
}

uint64_t tool_call_bytes_for(const Task & task) {
    if (task.family == "retrieval" || task.family == "ambiguity" ||
        task.family == "arithmetic")
        return 32;
    if (task.family == "planning")
        return 16 + 8ULL * task.plan_edges.size();
    return 0;
}

// ---------------------------------------------------------------------------
// Arm lists
// ---------------------------------------------------------------------------
const std::vector<std::string> & arm_names_for_family(
        const std::string & family) {
    static const std::vector<std::string> dense_common = {
            "oracle",
            "single_pass",
            "compiled_operator",
            "shared_loop",
            "best_safe_loop",
            "loop_perhop_runtime",
            "scratchpad",
            "scratchpad_compressed",
            "scratchpad_cached",
            "scratchpad_self_consistency",
            "scratchpad_verifier",
            "abstain_always",
            "random_control",
            "decoy_control",
            "shuffled_compiled_control"};
    static const std::vector<std::string> arith = [] {
        std::vector<std::string> v = dense_common;
        v.push_back("tool_direct");
        v.push_back("tool_schema_retry");
        v.push_back("tool_verifier");
        v.push_back("noise_model_k1");
        v.push_back("noise_model_sc3");
        v.push_back("noise_model_verifier_retry");
        return v;
    }();
    static const std::vector<std::string> multi_hop = [] {
        std::vector<std::string> v = dense_common;
        v.push_back("noise_model_k1");
        v.push_back("noise_model_sc3");
        v.push_back("noise_model_verifier_retry");
        return v;
    }();
    static const std::vector<std::string> tool_family = {
            "oracle",
            "single_pass",
            "compiled_operator",
            "shared_loop",
            "best_safe_loop",
            "loop_perhop_runtime",
            "scratchpad",
            "scratchpad_compressed",
            "scratchpad_cached",
            "scratchpad_self_consistency",
            "scratchpad_verifier",
            "tool_direct",
            "tool_schema_retry",
            "tool_cached",
            "tool_verifier",
            "abstain_always",
            "random_control",
            "decoy_control",
            "no_tool_control"};
    static const std::vector<std::string> planning = {
            "oracle",
            "single_pass",
            "compiled_operator",
            "shared_loop",
            "best_safe_loop",
            "loop_perhop_runtime",
            "scratchpad",
            "scratchpad_compressed",
            "scratchpad_cached",
            "scratchpad_self_consistency",
            "scratchpad_verifier",
            "tool_direct",
            "tool_schema_retry",
            "tool_verifier",
            "abstain_always",
            "random_control",
            "decoy_control",
            "no_tool_control"};
    if (family == "multi_hop") return multi_hop;
    if (family == "arithmetic") return arith;
    if (family == "retrieval" || family == "ambiguity") return tool_family;
    if (family == "planning") return planning;
    return dense_common;
}

// ---------------------------------------------------------------------------
// Trace / accumulation helpers
// ---------------------------------------------------------------------------
namespace {

struct StepChunk {
    std::string text;
    uint64_t tools = 0;
    uint64_t steps = 0;
    uint64_t hits = 0;
    std::string write_key;
    std::string write_val;
};

struct TracePlan {
    std::vector<StepChunk> chunks;
    std::string answer = "ABSTAIN";
    bool abstain = true;
    uint64_t dense_passes = 0;
    uint64_t compile_flops = 0;
    uint64_t compile_bytes = 0;
    bool reference = false;
};

struct Acc {
    uint32_t budget = 128;
    std::vector<std::string> chunks;
    uint64_t used = 0;
    bool full = true;
    uint64_t tool_calls = 0;
    uint64_t cache_writes = 0;
    uint64_t cache_hits = 0;
    uint64_t steps = 0;
    bool emit_chunk(const StepChunk & ch, CacheState * cache) {
        if (!full) return false;
        const uint64_t t = lexical_token_units(ch.text);
        if (used + t > budget) {
            full = false;
            return false;
        }
        used += t;
        chunks.push_back(ch.text);
        tool_calls += ch.tools;
        cache_hits += ch.hits;
        steps += ch.steps;
        if (!ch.write_key.empty()) {
            ++cache_writes;
            if (cache) cache->kv[ch.write_key] = ch.write_val;
        }
        return true;
    }
    bool emit_text(const std::string & text, uint64_t tools = 0,
                   uint64_t steps = 0, uint64_t hits = 0,
                   const std::string & wk = "", const std::string & wv = "",
                   CacheState * cache = nullptr) {
        StepChunk c;
        c.text = text;
        c.tools = tools;
        c.steps = steps;
        c.hits = hits;
        c.write_key = wk;
        c.write_val = wv;
        return emit_chunk(c, cache);
    }
};

ArmResult finish_acc(Acc & acc, const std::string & answer, bool abstain,
                     uint64_t dense_passes, uint64_t compile_flops,
                     uint64_t compile_bytes, uint64_t tool_call_bytes,
                     bool reference = false) {
    bool full = acc.full;
    if (full) {
        const std::string ans = abstain ? "ABSTAIN" : answer;
        if (!acc.emit_text("ANS " + ans)) full = false;
    }
    ArmResult r;
    r.reference = reference;
    r.truncated = !full;
    r.abstain = full ? abstain : true;
    r.answer = full ? (abstain ? "ABSTAIN" : answer) : "ABSTAIN";
    for (size_t i = 0; i < acc.chunks.size(); ++i) {
        if (i) r.trace += " ";
        r.trace += acc.chunks[i];
    }
    r.cost.compile_flops = compile_flops;
    r.cost.compile_bytes = compile_bytes;
    r.cost.dense_flops = compile_flops + dense_passes * kPassFlops;
    r.cost.dense_bytes = compile_bytes + dense_passes * kPassBytes;
    r.cost.token_units = lexical_token_units(r.trace);
    r.cost.trace_bytes = r.trace.size();
    r.cost.tool_calls = acc.tool_calls;
    r.cost.tool_bytes = acc.tool_calls * tool_call_bytes;
    r.cost.cache_writes = acc.cache_writes;
    r.cost.cache_hits = acc.cache_hits;
    r.cost.cache_bytes = acc.cache_writes * kCacheWriteBytes +
                         acc.cache_hits * kCacheReadBytes;
    r.cost.steps = acc.steps;
    return r;
}

ArmResult finish_plan(const TracePlan & plan, uint32_t budget,
                      uint64_t tool_call_bytes, CacheState * cache) {
    Acc acc;
    acc.budget = budget;
    for (const StepChunk & ch : plan.chunks) {
        if (!acc.emit_chunk(ch, cache)) break;
    }
    return finish_acc(acc, plan.answer, plan.abstain, plan.dense_passes,
                      plan.compile_flops, plan.compile_bytes, tool_call_bytes,
                      plan.reference);
}

ArmResult simple_result(const std::string & answer, bool abstain,
                        uint64_t dense_passes, uint64_t compile_flops,
                        uint64_t compile_bytes, uint32_t budget,
                        uint64_t tool_call_bytes, bool reference = false) {
    TracePlan p;
    p.answer = answer;
    p.abstain = abstain;
    p.dense_passes = dense_passes;
    p.compile_flops = compile_flops;
    p.compile_bytes = compile_bytes;
    p.reference = reference;
    return finish_plan(p, budget, tool_call_bytes, nullptr);
}

std::string serialize_hops_prefix(const std::vector<Hop> & hops, uint32_t len) {
    std::string s;
    for (uint32_t i = 0; i < len && i < hops.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(hops[i].relation);
        s += hops[i].inverse ? "i" : "f";
    }
    return s;
}
std::string serialize_arith_prefix(
        const std::vector<std::pair<uint32_t, uint32_t>> & ops, uint32_t len) {
    std::string s;
    for (uint32_t i = 0; i < len && i < ops.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(ops[i].first) + ":" +
             std::to_string(ops[i].second);
    }
    return s;
}
std::string serialize_perm_prefix(const std::vector<PermOp> & ops,
                                  uint32_t len) {
    std::string s;
    for (uint32_t i = 0; i < len && i < ops.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(ops[i].kind) + ":" + std::to_string(ops[i].a) +
             ":" + std::to_string(ops[i].b);
    }
    return s;
}
std::string serialize_stack_prefix(const std::vector<StackOp> & ops,
                                   uint32_t len) {
    std::string s;
    for (uint32_t i = 0; i < len && i < ops.size(); ++i) {
        if (i) s += ",";
        if (ops[i].kind == 0)
            s += "p" + std::to_string(ops[i].value);
        else
            s += "o";
    }
    return s;
}
std::string serialize_stack_state(const std::vector<uint32_t> & stack,
                                  uint32_t sum) {
    std::string s = std::to_string(sum % kN) + "|";
    for (size_t i = 0; i < stack.size(); ++i) {
        if (i) s += ".";
        s += std::to_string(stack[i]);
    }
    return s;
}
void deserialize_stack_state(const std::string & s, std::vector<uint32_t> & stack,
                             uint32_t & sum) {
    stack.clear();
    const size_t bar = s.find('|');
    if (bar == std::string::npos) {
        sum = 0;
        return;
    }
    sum = static_cast<uint32_t>(std::stoul(s.substr(0, bar))) % kN;
    const std::string rest = s.substr(bar + 1);
    size_t pos = 0;
    while (pos < rest.size()) {
        const size_t dot = rest.find('.', pos);
        const std::string tok =
                rest.substr(pos, dot == std::string::npos ? std::string::npos
                                                          : dot - pos);
        if (!tok.empty()) stack.push_back(static_cast<uint32_t>(std::stoul(tok)) % kN);
        if (dot == std::string::npos) break;
        pos = dot + 1;
    }
}
bool cache_lookup(CacheState * cache, const std::string & key, std::string & out) {
    if (!cache) return false;
    auto it = cache->kv.find(key);
    if (it == cache->kv.end()) return false;
    out = it->second;
    return true;
}
bool cache_has(CacheState * cache, const std::string & key) {
    return cache && cache->kv.find(key) != cache->kv.end();
}

// ---------------------------------------------------------------------------
// Scratchpad plan builders per family
// ---------------------------------------------------------------------------
TracePlan build_multi_hop_plan(const SplitContext & ctx, const Task & task,
                               int mode, CacheState * cache) {
    // mode 0 full, 1 compressed, 2 cached
    TracePlan p;
    uint32_t state = task.start;
    uint32_t start_i = 0;
    if (mode == 2 && cache && task.variant == 1 && task.k >= 2) {
        const std::string key = "mh|p" + std::to_string(task.pair_id) + "|" +
                                std::to_string(task.start) + "|" +
                                serialize_hops_prefix(task.hops, task.k - 1);
        std::string val;
        if (cache_lookup(cache, key, val)) {
            state = static_cast<uint32_t>(std::stoul(val)) % kN;
            StepChunk h;
            h.text = "HIT prefix " + std::to_string(state);
            h.hits = 1;
            p.chunks.push_back(h);
            start_i = task.k - 1;
        }
    }
    for (uint32_t i = start_i; i < task.k; ++i) {
        const Hop & h = task.hops[i];
        const uint32_t nxt =
                apply_relation(ctx.relations, state, h.relation, h.inverse);
        StepChunk c;
        if (mode == 1) {
            c.text = std::to_string(nxt);
        } else {
            c.text = "h" + std::to_string(i) + " r" +
                     std::to_string(h.relation) + (h.inverse ? "i" : "f") +
                     " " + std::to_string(nxt);
        }
        c.steps = 1;
        if (mode == 2 && cache) {
            const std::string wkey =
                    "mh|p" + std::to_string(task.pair_id) + "|" +
                    std::to_string(task.start) + "|" +
                    serialize_hops_prefix(task.hops, i + 1);
            if (!cache_has(cache, wkey)) {
                c.write_key = wkey;
                c.write_val = std::to_string(nxt);
            }
        }
        p.chunks.push_back(c);
        state = nxt;
    }
    p.answer = std::to_string(state);
    p.abstain = false;
    return p;
}

TracePlan build_arithmetic_plan(const SplitContext & ctx, const Task & task,
                                int mode, CacheState * cache) {
    (void)ctx;
    TracePlan p;
    uint32_t state = task.arith_x0;
    uint32_t start_i = 0;
    if (mode == 2 && cache && task.variant == 1 && task.k >= 2) {
        const std::string key = "ar|p" + std::to_string(task.pair_id) + "|" +
                                std::to_string(task.arith_x0) + "|" +
                                serialize_arith_prefix(task.arith_ops, task.k - 1);
        std::string val;
        if (cache_lookup(cache, key, val)) {
            state = static_cast<uint32_t>(std::stoul(val)) % kN;
            StepChunk h;
            h.text = "HIT prefix " + std::to_string(state);
            h.hits = 1;
            p.chunks.push_back(h);
            start_i = task.k - 1;
        }
    }
    for (uint32_t i = start_i; i < task.k; ++i) {
        const auto & op = task.arith_ops[i];
        const uint32_t nxt = (op.first * state + op.second) % kN;
        StepChunk c;
        c.text = (mode == 1) ? std::to_string(nxt)
                             : ("x " + std::to_string(nxt));
        c.steps = 1;
        if (mode == 2 && cache) {
            const std::string wkey =
                    "ar|p" + std::to_string(task.pair_id) + "|" +
                    std::to_string(task.arith_x0) + "|" +
                    serialize_arith_prefix(task.arith_ops, i + 1);
            if (!cache_has(cache, wkey)) {
                c.write_key = wkey;
                c.write_val = std::to_string(nxt);
            }
        }
        p.chunks.push_back(c);
        state = nxt;
    }
    p.answer = std::to_string(state);
    p.abstain = false;
    return p;
}

TracePlan build_perm_plan(const SplitContext & ctx, const Task & task, int mode,
                          CacheState * cache) {
    (void)ctx;
    TracePlan p;
    uint32_t pos = task.perm_item;
    uint32_t start_i = 0;
    if (mode == 2 && cache && task.variant == 1 && task.k >= 2) {
        const std::string key = "pm|p" + std::to_string(task.pair_id) + "|" +
                                std::to_string(task.perm_item) + "|" +
                                serialize_perm_prefix(task.perm_ops, task.k - 1);
        std::string val;
        if (cache_lookup(cache, key, val)) {
            pos = static_cast<uint32_t>(std::stoul(val)) % kN;
            StepChunk h;
            h.text = "HIT prefix " + std::to_string(pos);
            h.hits = 1;
            p.chunks.push_back(h);
            start_i = task.k - 1;
        }
    }
    for (uint32_t i = start_i; i < task.k; ++i) {
        const PermOp & op = task.perm_ops[i];
        const uint32_t nxt = apply_perm_op(pos, op);
        StepChunk c;
        if (mode == 1) {
            c.text = std::to_string(nxt);
        } else {
            c.text = "o" + std::to_string(op.kind) + " " +
                     std::to_string(op.a) + " " + std::to_string(op.b) + " p" +
                     std::to_string(nxt);
        }
        c.steps = 1;
        if (mode == 2 && cache) {
            const std::string wkey =
                    "pm|p" + std::to_string(task.pair_id) + "|" +
                    std::to_string(task.perm_item) + "|" +
                    serialize_perm_prefix(task.perm_ops, i + 1);
            if (!cache_has(cache, wkey)) {
                c.write_key = wkey;
                c.write_val = std::to_string(nxt);
            }
        }
        p.chunks.push_back(c);
        pos = nxt;
    }
    p.answer = std::to_string(pos);
    p.abstain = false;
    return p;
}

TracePlan build_stack_plan(const SplitContext & ctx, const Task & task, int mode,
                           CacheState * cache) {
    (void)ctx;
    TracePlan p;
    std::vector<uint32_t> stack;
    uint32_t sum = 0;
    uint32_t start_i = 0;
    if (mode == 2 && cache && task.variant == 1 && task.k >= 4) {
        const std::string key =
                "st|p" + std::to_string(task.pair_id) + "|" +
                serialize_stack_prefix(task.stack_ops, task.k - 2);
        std::string val;
        if (cache_lookup(cache, key, val)) {
            deserialize_stack_state(val, stack, sum);
            StepChunk h;
            h.text = "HIT " + std::to_string(sum) + " D" +
                     std::to_string(stack.size());
            h.hits = 1;
            p.chunks.push_back(h);
            start_i = task.k - 2;
        }
    }
    std::deque<uint32_t> last_pops;
    for (uint32_t i = start_i; i < task.k; ++i) {
        const StackOp & op = task.stack_ops[i];
        const uint32_t before_sum = sum;
        (void)before_sum;
        StepChunk c;
        if (op.kind == 0) {
            stack.push_back(op.value % kN);
            c.text = (mode == 1)
                             ? ("D" + std::to_string(stack.size()))
                             : ("P " + std::to_string(op.value % kN) + " D" +
                                std::to_string(stack.size()));
        } else {
            const uint32_t v = stack.empty() ? 0 : stack.back();
            if (!stack.empty()) stack.pop_back();
            sum = (sum + v) % kN;
            last_pops.push_back(v);
            if (last_pops.size() > 2) last_pops.pop_front();
            c.text = (mode == 1)
                             ? ("D" + std::to_string(stack.size()))
                             : ("O " + std::to_string(v) + " S" +
                                std::to_string(sum) + " D" +
                                std::to_string(stack.size()));
        }
        c.steps = 1;
        if (mode == 2 && cache) {
            const std::string wkey =
                    "st|p" + std::to_string(task.pair_id) + "|" +
                    serialize_stack_prefix(task.stack_ops, i + 1);
            if (!cache_has(cache, wkey)) {
                c.write_key = wkey;
                c.write_val = serialize_stack_state(stack, sum);
            }
        }
        p.chunks.push_back(c);
    }
    uint32_t local_sum = 0;
    for (uint32_t v : last_pops) local_sum = (local_sum + v) % kN;
    const uint32_t ans = (mode == 1)
                                 ? static_cast<uint32_t>(
                                           (local_sum + 3ULL * stack.size()) % kN)
                                 : static_cast<uint32_t>(
                                           (sum + 3ULL * stack.size()) % kN);
    p.answer = std::to_string(ans);
    p.abstain = false;
    return p;
}

std::string retrieval_lookup_raw(
        const Task & task, const std::string & key, bool & found) {
    for (auto & kv : task.kb_facts) {
        if (kv.first == key) {
            found = true;
            return kv.second;
        }
    }
    found = false;
    return "";
}

TracePlan build_retrieval_plan(const SplitContext & ctx, const Task & task,
                               int mode, CacheState * cache, bool verify_calls,
                               bool schema_retry) {
    (void)ctx;
    TracePlan p;
    std::string key = task.raw_query;
    std::string last_val;
    bool failed = false;
    for (uint32_t i = 0; i < task.k; ++i) {
        bool found = false;
        std::string val;
        if (mode == 2 && !verify_calls && !schema_retry && cache && i == 0) {
            // Cache lookup on raw key (cache arm shares raw schema behavior).
            std::string cval;
            if (cache_lookup(cache, "rt|p" + std::to_string(task.pair_id) + "|" + key, cval)) {
                StepChunk h;
                h.text = "HIT " + key + " RET " + cval;
                h.hits = 1;
                p.chunks.push_back(h);
                last_val = cval;
                if (i + 1 < task.k && last_val.size() > 1 &&
                    last_val[0] == 'v')
                    key = "k" + last_val.substr(1);
                continue;
            }
        }
        if (schema_retry && i == 0 && task.malformed) {
            StepChunk err;
            err.text = "CALL " + key + " ERR";
            err.tools = 1;
            err.steps = 1;
            p.chunks.push_back(err);
            key = norm_query(key);
        }
        val = retrieval_lookup_raw(task, key, found);
        StepChunk c;
        c.steps = 1;
        if (!found) {
            if (mode == 1 && !verify_calls && !schema_retry)
                c.text = "CALL " + key + " ERR";
            else if (verify_calls)
                c.text = "CALL " + key + " ERR";
            else if (schema_retry)
                c.text = "VALID CALL " + key + " ERR";
            else
                c.text = "step " + std::to_string(i) + " CALL " + key + " ERR";
            c.tools = 1;
            p.chunks.push_back(c);
            failed = true;
            break;
        }
        if (verify_calls) c.text = "CALL " + key + " RET " + val;
        else if (schema_retry)
            c.text = "VALID CALL " + key + " RET " + val;
        else if (mode == 1)
            c.text = "CALL " + key + " RET " + val;
        else
            c.text = "step " + std::to_string(i) + " CALL " + key + " RET " +
                     val;
        c.tools = 1;
        if (mode == 2 && !verify_calls && !schema_retry && cache) {
            const std::string wkey = "rt|p" + std::to_string(task.pair_id) + "|" + key;
            if (!cache_has(cache, wkey)) {
                c.write_key = wkey;
                c.write_val = val;
            }
        }
        p.chunks.push_back(c);
        if (verify_calls) {
            StepChunk v;
            v.text = "CALL verify " + key + " RET " + val;
            v.tools = 1;
            v.steps = 0;
            p.chunks.push_back(v);
        }
        last_val = val;
        if (i + 1 < task.k) {
            if (last_val.size() > 1 && last_val[0] == 'v')
                key = "k" + last_val.substr(1);
        }
    }
    if (failed) {
        p.answer = "ABSTAIN";
        p.abstain = true;
    } else {
        p.answer = last_val;
        p.abstain = false;
    }
    return p;
}

struct AmbMatch {
    bool any = false;
    std::string first_val;
    uint32_t count = 0;
};

AmbMatch ambiguity_match(const Task & task, const std::string & query) {
    AmbMatch m;
    for (auto & kv : task.kb_facts) {
        if (kv.first.size() >= query.size() &&
            kv.first.compare(0, query.size(), query) == 0) {
            if (!m.any) {
                m.any = true;
                m.first_val = kv.second;
            }
            ++m.count;
        }
    }
    return m;
}

TracePlan build_ambiguity_plan(const SplitContext & ctx, const Task & task,
                               int mode, CacheState * cache, bool verify,
                               bool schema) {
    (void)ctx;
    TracePlan p;
    const std::string q = task.raw_query;
    if (verify) {
        AmbMatch m = ambiguity_match(task, q);
        StepChunk find;
        find.tools = 1;
        find.steps = 1;
        if (m.any)
            find.text = "CALL " + q + " RET " + m.first_val;
        else
            find.text = "CALL " + q + " ERR";
        p.chunks.push_back(find);
        StepChunk check;
        check.tools = 1;
        check.text = "CALL check " + q + " RET " + std::to_string(m.count);
        p.chunks.push_back(check);
        if (m.count == 1) {
            p.answer = m.first_val;
            p.abstain = false;
        } else {
            p.answer = "ABSTAIN";
            p.abstain = true;
        }
        return p;
    }
    if (mode == 2 && cache) {
        std::string cval;
        if (cache_lookup(cache, "amb|" + q, cval)) {
            StepChunk h;
            h.text = "HIT " + q + " RET " + cval;
            h.hits = 1;
            p.chunks.push_back(h);
            p.answer = cval;
            p.abstain = false;
            return p;
        }
    }
    AmbMatch m = ambiguity_match(task, q);
    StepChunk c;
    c.tools = 1;
    c.steps = 1;
    if (!m.any) {
        if (schema) c.text = "VALID CALL " + q + " ERR";
        else if (mode == 1) c.text = "CALL " + q + " ERR";
        else c.text = "step 0 CALL " + q + " ERR";
        p.chunks.push_back(c);
        p.answer = "ABSTAIN";
        p.abstain = true;
        return p;
    }
    if (schema) c.text = "VALID CALL " + q + " RET " + m.first_val;
    else if (mode == 1) c.text = "CALL " + q + " RET " + m.first_val;
    else c.text = "step 0 CALL " + q + " RET " + m.first_val;
    if (mode == 2 && cache) {
        const std::string wkey = "amb|" + q;
        if (!cache_has(cache, wkey)) {
            c.write_key = wkey;
            c.write_val = m.first_val;
        }
    }
    p.chunks.push_back(c);
    p.answer = m.first_val;
    p.abstain = false;
    return p;
}

TracePlan build_planning_plan(const SplitContext & ctx, const Task & task,
                              int mode, CacheState * cache) {
    (void)ctx;
    TracePlan p;
    if (mode == 1) {
        const std::string ans = join_plan_order_local(task, 2 * task.plan_n);
        StepChunk c;
        c.text = "greedy";
        c.steps = 1;
        p.chunks.push_back(c);
        p.answer = ans;
        p.abstain = false;
        return p;
    }
    const uint32_t n = task.plan_n;
    std::vector<int> indeg(n, 0);
    std::vector<std::vector<uint32_t>> adj(n);
    for (auto & e : task.plan_edges) {
        adj[e.first].push_back(e.second);
        ++indeg[e.second];
    }
    std::vector<int> used(n, 0);
    std::vector<uint32_t> order;
    uint32_t mask = 0;
    bool cycle = false;
    for (uint32_t step = 0; step < n; ++step) {
        int pick = -1;
        for (uint32_t i = 0; i < n; ++i) {
            if (!used[i] && indeg[i] == 0) {
                pick = static_cast<int>(i);
                break;
            }
        }
        if (pick < 0) {
            cycle = true;
            StepChunk c;
            c.text = "cycle";
            c.steps = 1;
            p.chunks.push_back(c);
            break;
        }
        used[pick] = 1;
        mask |= (1u << pick);
        order.push_back(static_cast<uint32_t>(pick));
        StepChunk c;
        c.text = "pick " + std::to_string(pick);
        c.steps = 1;
        if (mode == 2 && cache) {
            const std::string wkey =
                    "pl|" + task.id + "|" + std::to_string(mask);
            if (!cache_has(cache, wkey)) {
                c.write_key = wkey;
                c.write_val = "1";
            }
        }
        p.chunks.push_back(c);
        for (uint32_t v : adj[pick]) --indeg[v];
    }
    if (cycle) {
        p.answer = "INFEASIBLE";
        p.abstain = false;
        return p;
    }
    std::string ans;
    for (size_t i = 0; i < order.size(); ++i) {
        if (i) ans += ",";
        ans += std::to_string(order[i]);
    }
    p.answer = ans;
    p.abstain = false;
    return p;
}

TracePlan build_scratchpad_base(const SplitContext & ctx, const Task & task,
                                int mode, CacheState * cache) {
    if (task.family == "multi_hop")
        return build_multi_hop_plan(ctx, task, mode, cache);
    if (task.family == "arithmetic")
        return build_arithmetic_plan(ctx, task, mode, cache);
    if (task.family == "stateful_perm")
        return build_perm_plan(ctx, task, mode, cache);
    if (task.family == "stateful_stack")
        return build_stack_plan(ctx, task, mode, cache);
    if (task.family == "retrieval")
        return build_retrieval_plan(ctx, task, mode, cache, false, false);
    if (task.family == "ambiguity")
        return build_ambiguity_plan(ctx, task, mode, cache, false, false);
    if (task.family == "planning")
        return build_planning_plan(ctx, task, mode, cache);
    return TracePlan{};
}

TracePlan build_scratchpad_verifier_plan(const SplitContext & ctx,
                                         const Task & task) {
    TracePlan p;
    if (task.family == "retrieval") {
        return build_retrieval_plan(ctx, task, 0, nullptr, true, false);
    }
    if (task.family == "ambiguity") {
        return build_ambiguity_plan(ctx, task, 0, nullptr, true, false);
    }
    p = build_scratchpad_base(ctx, task, 0, nullptr);
    const uint32_t checks =
            (task.family == "planning") ? task.plan_n : task.k;
    for (uint32_t i = 0; i < checks; ++i) {
        StepChunk c;
        c.text = "CHECK ok";
        p.chunks.push_back(c);
    }
    return p;
}

TracePlan build_self_consistency_plan(const SplitContext & ctx,
                                      const Task & task) {
    TracePlan base = build_scratchpad_base(ctx, task, 0, nullptr);
    TracePlan p;
    p.answer = base.answer;
    p.abstain = base.abstain;
    p.dense_passes = base.dense_passes;
    for (uint32_t s = 1; s <= 3; ++s) {
        StepChunk tag;
        tag.text = "S" + std::to_string(s);
        p.chunks.push_back(tag);
        for (const StepChunk & c : base.chunks) p.chunks.push_back(c);
    }
    return p;
}

// ---------------------------------------------------------------------------
// Decoy / random helpers
// ---------------------------------------------------------------------------
std::string random_answer_for(const Task & task, uint64_t split_seed) {
    Rng rng(mix_seed(split_seed, 0x52414E4400000000ULL +
                                       static_cast<uint64_t>(task.index) * 131));
    if (task.family == "planning") {
        std::vector<uint32_t> order(task.plan_n);
        for (uint32_t i = 0; i < task.plan_n; ++i) order[i] = i;
        for (uint32_t i = task.plan_n; i > 1; --i) {
            const uint32_t j = rng.below(i);
            std::swap(order[i - 1], order[j]);
        }
        std::string out;
        for (size_t i = 0; i < order.size(); ++i) {
            if (i) out += ",";
            out += std::to_string(order[i]);
        }
        return out;
    }
    if (task.family == "retrieval" || task.family == "ambiguity") {
        return vname(rng.below(kN));
    }
    return std::to_string(rng.below(kN));
}

std::string decoy_value_for(const Task & task) {
    std::string expected = task.expected;
    for (uint32_t tries = 0; tries < kN; ++tries) {
        const std::string cand = vname((63 + tries * 7) % kN);
        bool clash = (cand == expected);
        for (auto & kv : task.kb_facts)
            if (kv.second == cand) clash = true;
        if (!clash) return cand;
    }
    return "v0";
}

uint32_t lenient_stack(const std::vector<StackOp> & ops) {
    std::vector<uint32_t> stack;
    uint64_t sum = 0;
    for (const StackOp & op : ops) {
        if (op.kind == 0) {
            stack.push_back(op.value % kN);
        } else if (!stack.empty()) {
            sum += stack.back();
            stack.pop_back();
        }
    }
    return static_cast<uint32_t>((sum % kN + 3ULL * stack.size()) % kN);
}

TracePlan make_shuffled_or_decoy_plan(const SplitContext & ctx,
                                      const Task & task, bool decoy) {
    TracePlan p;
    p.dense_passes = 1;
    p.abstain = false;
    const uint64_t salt = 0x5032543153485546ULL;
    Rng rng(mix_seed(ctx.seed, salt ^ (static_cast<uint64_t>(task.index) * 2654435761ULL)));
    if (task.family == "multi_hop") {
        std::vector<Hop> hops = task.hops;
        if (decoy) {
            for (Hop & h : hops)
                h.relation = (h.relation + 1) % kRelations;
        } else {
            for (uint32_t i = hops.size(); i > 1; --i) {
                const uint32_t j = rng.below(i);
                std::swap(hops[i - 1], hops[j]);
            }
            bool same = true;
            for (size_t i = 0; i < hops.size(); ++i)
                if (hops[i].relation != task.hops[i].relation ||
                    hops[i].inverse != task.hops[i].inverse)
                    same = false;
            if (same)
                for (Hop & h : hops)
                    h.relation = (h.relation + 1) % kRelations;
        }
        uint32_t cur = task.start;
        for (const Hop & h : hops)
            cur = apply_relation(ctx.relations, cur, h.relation, h.inverse);
        if (decoy && std::to_string(cur) == task.expected)
            cur = (cur + 1) % kN;
        p.answer = std::to_string(cur);
    } else if (task.family == "arithmetic") {
        auto ops = task.arith_ops;
        if (decoy) {
            for (auto & op : ops)
                op.second = (op.second + 13) % kN;
        } else {
            for (uint32_t i = ops.size(); i > 1; --i) {
                const uint32_t j = rng.below(i);
                std::swap(ops[i - 1], ops[j]);
            }
            bool same = true;
            for (size_t i = 0; i < ops.size(); ++i)
                if (ops[i] != task.arith_ops[i]) same = false;
            if (same)
                for (auto & op : ops)
                    op.first = (op.first == 1) ? 3 : (op.first == 3 ? 5 : 1);
        }
        uint32_t cur = task.arith_x0;
        for (auto & op : ops) cur = (op.first * cur + op.second) % kN;
        if (decoy && std::to_string(cur) == task.expected)
            cur = (cur + 1) % kN;
        p.answer = std::to_string(cur);
    } else if (task.family == "stateful_perm") {
        auto ops = task.perm_ops;
        if (decoy) {
            for (auto & op : ops) op.kind = (op.kind + 1) % 3;
        } else {
            for (uint32_t i = ops.size(); i > 1; --i) {
                const uint32_t j = rng.below(i);
                std::swap(ops[i - 1], ops[j]);
            }
            bool same = true;
            for (size_t i = 0; i < ops.size(); ++i) {
                if (ops[i].kind != task.perm_ops[i].kind ||
                    ops[i].a != task.perm_ops[i].a ||
                    ops[i].b != task.perm_ops[i].b)
                    same = false;
            }
            if (same)
                for (auto & op : ops) op.kind = (op.kind + 1) % 3;
        }
        uint32_t pos = task.perm_item;
        for (const PermOp & op : ops) pos = apply_perm_op(pos, op);
        if (decoy && std::to_string(pos) == task.expected)
            pos = (pos + 1) % kN;
        p.answer = std::to_string(pos);
    } else if (task.family == "stateful_stack") {
        auto ops = task.stack_ops;
        if (decoy) {
            std::reverse(ops.begin(), ops.end());
        } else {
            for (uint32_t i = ops.size(); i > 1; --i) {
                const uint32_t j = rng.below(i);
                std::swap(ops[i - 1], ops[j]);
            }
            bool same = true;
            for (size_t i = 0; i < ops.size(); ++i)
                if (ops[i].kind != task.stack_ops[i].kind ||
                    ops[i].value != task.stack_ops[i].value)
                    same = false;
            if (same) {
                for (auto & op : ops) op.kind = op.kind == 0 ? 1 : 0;
            }
        }
        uint32_t ans = lenient_stack(ops);
        if (decoy && std::to_string(ans) == task.expected)
            ans = (ans + 1) % kN;
        p.answer = std::to_string(ans);
    } else if (task.family == "planning" && decoy) {
        std::string out;
        if (task.planning_sat) {
            // Reverse of a valid linear extension violates the chain edges for
            // n>=4; guaranteed invalid (not the expected answer).
            const std::string ref = reference_topological_order(task);
            std::vector<int> items;
            std::stringstream ss(ref);
            std::string tok;
            while (std::getline(ss, tok, ',')) items.push_back(std::stoi(tok));
            for (size_t i = 0; i < items.size(); ++i) {
                if (i) out += ",";
                out += std::to_string(items[items.size() - 1 - i]);
            }
        } else {
            // Unsatisfiable task expects INFEASIBLE; a permutation is wrong.
            for (uint32_t i = 0; i < task.plan_n; ++i) {
                if (i) out += ",";
                out += std::to_string(i);
            }
        }
        p.answer = out;
        p.dense_passes = 0;
    } else {
        p.answer = decoy_value_for(task);
        p.dense_passes = 0;
    }
    return p;
}

} // namespace

// ---------------------------------------------------------------------------
// Noise arms
// ---------------------------------------------------------------------------
namespace {

struct NoiseSampleOutcome {
    uint32_t state = 0;
    bool completed = true;
    bool detected = false;
};

bool emit_noise_chunk(Acc & acc, const std::string & text, uint64_t steps = 1) {
    return acc.emit_text(text, 0, steps);
}

NoiseSampleOutcome noise_sample(const SplitContext & ctx, const Task & task,
                                uint32_t sample_idx, bool with_verify, Acc & acc) {
    NoiseSampleOutcome out;
    const uint64_t base =
            mix_seed(ctx.seed, 0x4E4F495345000000ULL +
                                       static_cast<uint64_t>(task.index) *
                                               65537ULL +
                                       static_cast<uint64_t>(sample_idx) *
                                               1000003ULL);
    Rng step_rng(base);
    Rng det_rng(base ^ 0xD1B54A32D192ED03ULL);
    uint32_t state = (task.family == "multi_hop") ? task.start : task.arith_x0;
    for (uint32_t i = 0; i < task.k; ++i) {
        const bool slipped = step_rng.below(10000) < 400;
        if (task.family == "multi_hop") {
            int32_t rel = task.hops[i].relation;
            const bool inv = task.hops[i].inverse;
            if (slipped) rel = (rel + 1 + static_cast<int32_t>(
                                                      step_rng.below(kRelations - 1))) %
                               kRelations;
            const uint32_t nxt = apply_relation(ctx.relations, state, rel, inv);
            state = nxt;
            if (!emit_noise_chunk(acc, "h" + std::to_string(i) + " r" +
                                               std::to_string(rel) +
                                               (inv ? "i" : "f") + " " +
                                               std::to_string(nxt), 1)) {
                out.completed = false;
                return out;
            }
        } else {
            uint32_t a = task.arith_ops[i].first;
            uint32_t b = task.arith_ops[i].second;
            if (slipped) {
                a = (a == 1) ? 3 : 1;
                b = (b + 1 + step_rng.below(kN - 1)) % kN;
            }
            const uint32_t nxt = (a * state + b) % kN;
            state = nxt;
            if (!emit_noise_chunk(acc, "x " + std::to_string(nxt), 1)) {
                out.completed = false;
                return out;
            }
        }
        if (with_verify) {
            bool det = false;
            if (slipped) det = det_rng.below(10000) < 8000;
            if (det) out.detected = true;
            if (!emit_noise_chunk(acc, det ? "V slip" : "V ok", 0)) {
                out.completed = false;
                return out;
            }
        }
    }
    out.state = state;
    return out;
}

ArmResult eval_noise_arm(const SplitContext & ctx, const Task & task,
                         const std::string & arm, uint32_t budget,
                         uint64_t tool_call_bytes) {
    Acc acc;
    acc.budget = budget;
    if (arm == "noise_model_k1") {
        NoiseSampleOutcome s = noise_sample(ctx, task, 1, false, acc);
        if (!s.completed) return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
        return finish_acc(acc, std::to_string(s.state), false, 0, 0, 0,
                          tool_call_bytes);
    }
    if (arm == "noise_model_sc3") {
        std::vector<uint32_t> votes;
        for (uint32_t s = 1; s <= 3; ++s) {
            if (!acc.emit_text("S" + std::to_string(s))) {
                return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
            }
            NoiseSampleOutcome o = noise_sample(ctx, task, s, false, acc);
            if (!o.completed)
                return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
            votes.push_back(o.state);
        }
        std::map<uint32_t, int> counts;
        for (uint32_t v : votes) ++counts[v];
        uint32_t best = 0;
        int best_count = -1;
        for (auto & kv : counts) {
            if (kv.second > best_count) {
                best_count = kv.second;
                best = kv.first;
            }
        }
        if (best_count >= 2)
            return finish_acc(acc, std::to_string(best), false, 0, 0, 0,
                              tool_call_bytes);
        return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
    }
    // noise_model_verifier_retry
    NoiseSampleOutcome s1 = noise_sample(ctx, task, 1, true, acc);
    if (!s1.completed)
        return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
    if (!s1.detected)
        return finish_acc(acc, std::to_string(s1.state), false, 0, 0, 0,
                          tool_call_bytes);
    if (!acc.emit_text("RETRY"))
        return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
    NoiseSampleOutcome s2 = noise_sample(ctx, task, 2, true, acc);
    if (!s2.completed)
        return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
    if (!s2.detected)
        return finish_acc(acc, std::to_string(s2.state), false, 0, 0, 0,
                          tool_call_bytes);
    return finish_acc(acc, "ABSTAIN", true, 0, 0, 0, tool_call_bytes);
}

} // namespace

// ---------------------------------------------------------------------------
// Main arm evaluation
// ---------------------------------------------------------------------------
ArmResult evaluate_arm(const SplitContext & ctx, const Task & task,
                       const std::string & arm, uint32_t budget,
                       CacheState * cache) {
    const uint64_t tcb = tool_call_bytes_for(task);
    const auto & models_map = ctx.models;
    auto mit = models_map.find(task.family);
    const FamilyModels * fm =
            (mit == models_map.end()) ? nullptr : &mit->second;

    if (arm == "oracle") {
        TracePlan p;
        p.reference = true;
        if (task.family == "planning") {
            p.answer = reference_topological_order(task);
            p.abstain = false;
        } else if (task.expects_abstain) {
            p.answer = "ABSTAIN";
            p.abstain = true;
        } else {
            p.answer = task.expected;
            p.abstain = false;
        }
        return finish_plan(p, budget, tcb, nullptr);
    }
    if (arm == "abstain_always") {
        return simple_result("ABSTAIN", true, 0, 0, 0, budget, tcb);
    }
    if (arm == "random_control") {
        return simple_result(random_answer_for(task, ctx.seed), false, 0, 0, 0,
                             budget, tcb);
    }
    if (arm == "no_tool_control") {
        if (task.family == "retrieval" || task.family == "ambiguity")
            return simple_result("ABSTAIN", true, 1, 0, 0, budget, tcb);
        if (task.family == "planning") {
            Rng dummy(0);
            (void)dummy;
            std::string out;
            for (uint32_t i = 0; i < task.plan_n; ++i) {
                if (i) out += ",";
                out += std::to_string(i);
            }
            return simple_result(out, false, 1, 0, 0, budget, tcb);
        }
    }
    if (arm == "decoy_control") {
        if (task.family == "retrieval" || task.family == "ambiguity") {
            return simple_result(decoy_value_for(task), false, 0, 0, 0, budget,
                                 tcb);
        }
        TracePlan p = make_shuffled_or_decoy_plan(ctx, task, true);
        return finish_plan(p, budget, tcb, nullptr);
    }
    if (arm == "shuffled_compiled_control") {
        TracePlan p = make_shuffled_or_decoy_plan(ctx, task, false);
        p.compile_flops = static_cast<uint64_t>(task.k) * kDim +
                          kCompileBaseFlops;
        p.compile_bytes = kPassBytes;
        return finish_plan(p, budget, tcb, nullptr);
    }

    // Noise block.
    if (arm == "noise_model_k1" || arm == "noise_model_sc3" ||
        arm == "noise_model_verifier_retry") {
        return eval_noise_arm(ctx, task, arm, budget, tcb);
    }

    // Internal dense arms.
    if (arm == "single_pass" || arm == "compiled_operator" ||
        arm == "shared_loop" || arm == "best_safe_loop" ||
        arm == "loop_perhop_runtime") {
        if (task.family == "retrieval" || task.family == "ambiguity") {
            uint64_t passes = 1;
            const uint64_t cf =
                    (arm == "compiled_operator")
                            ? (static_cast<uint64_t>(task.k) * kDim +
                               kCompileBaseFlops)
                            : 0;
            const uint64_t cb = (arm == "compiled_operator") ? kPassBytes : 0;
            if (arm == "shared_loop") passes = 4;
            else if (arm == "best_safe_loop") {
                const int T = fm ? fm->best_safe_T : 1;
                passes = static_cast<uint64_t>(T);
            } else if (arm == "loop_perhop_runtime") {
                passes = task.k;
            }
            return simple_result("ABSTAIN", true, passes, cf, cb, budget, tcb);
        }
        if (task.family == "planning") {
            std::string ans;
            uint64_t passes = 1;
            uint64_t cf = 0, cb = 0;
            if (arm == "single_pass" || arm == "compiled_operator") {
                std::string out;
                for (uint32_t i = 0; i < task.plan_n; ++i) {
                    if (i) out += ",";
                    out += std::to_string(i);
                }
                ans = out;
                if (arm == "compiled_operator") {
                    cf = static_cast<uint64_t>(task.k) * kDim +
                         kCompileBaseFlops;
                    cb = kPassBytes;
                    passes = 1;
                }
            } else if (arm == "shared_loop") {
                ans = join_plan_order_local(task, 4);
                passes = 4;
            } else if (arm == "best_safe_loop") {
                const int T = fm ? fm->best_safe_T : 1;
                ans = join_plan_order_local(task, static_cast<uint32_t>(T));
                passes = static_cast<uint64_t>(T);
            } else {
                ans = reference_topological_order(task);
                passes = task.plan_n;
            }
            return simple_result(ans, false, passes, cf, cb, budget, tcb);
        }
        if (task.family == "stateful_stack") {
            uint64_t passes = 1;
            uint64_t cf = 0, cb = 0;
            std::string ans;
            if (arm == "shared_loop" || arm == "best_safe_loop") {
                const uint32_t T = (arm == "shared_loop")
                                           ? 4
                                           : static_cast<uint32_t>(fm ? fm->best_safe_T : 1);
                ans = std::to_string(shared_stack_answer(task, T));
                passes = T;
            } else if (arm == "loop_perhop_runtime") {
                ans = task.expected;
                passes = task.k;
            } else {
                uint32_t idx = task_input_index(task);
                if (!fm) {
                    ans = "0";
                } else {
                    auto y = matvec(fm->single_pass, one_hot(kDim, idx));
                    ans = std::to_string(argmax(y));
                }
                if (arm == "compiled_operator") {
                    cf = static_cast<uint64_t>(task.k) * kDim +
                         kCompileBaseFlops;
                    cb = kPassBytes;
                }
            }
            return simple_result(ans, false, passes, cf, cb, budget, tcb);
        }
        // Dense compositional families: multi_hop, arithmetic, stateful_perm.
        std::string ans;
        uint64_t passes = 1;
        uint64_t cf = 0, cb = 0;
        if (arm == "compiled_operator") {
            DenseMatrix m;
            if (task.family == "multi_hop")
                m = dense_from_multi_hop(ctx.relations, task.hops);
            else if (task.family == "arithmetic")
                m = dense_from_arith(task.arith_ops);
            else
                m = dense_from_perm_ops(task.perm_ops);
            auto y = matvec(m, one_hot(kDim, task_input_index(task)));
            ans = std::to_string(argmax(y));
            cf = static_cast<uint64_t>(task.k) * kDim + kCompileBaseFlops;
            cb = kPassBytes;
            passes = 1;
        } else if (arm == "single_pass" || arm == "shared_loop" ||
                   arm == "best_safe_loop") {
            uint32_t T = 1;
            if (arm == "shared_loop") T = 4;
            else if (arm == "best_safe_loop")
                T = static_cast<uint32_t>(fm ? fm->best_safe_T : 1);
            passes = T;
            if (!fm) {
                ans = "0";
            } else {
                std::vector<double> y =
                        one_hot(kDim, task_input_index(task));
                if (arm == "single_pass") {
                    ans = std::to_string(
                            argmax(matvec(fm->single_pass, y)));
                } else {
                    for (uint32_t i = 0; i < T; ++i)
                        y = matvec(fm->shared_transition, y);
                    ans = std::to_string(argmax(y));
                }
            }
        } else {
            // loop_perhop_runtime
            passes = task.k;
            if (task.family == "multi_hop") {
                uint32_t cur = task.start;
                for (const Hop & h : task.hops)
                    cur = apply_relation(ctx.relations, cur, h.relation,
                                         h.inverse);
                ans = std::to_string(cur);
            } else if (task.family == "arithmetic") {
                uint32_t cur = task.arith_x0;
                for (auto & op : task.arith_ops)
                    cur = (op.first * cur + op.second) % kN;
                ans = std::to_string(cur);
            } else {
                uint32_t pos = task.perm_item;
                for (const PermOp & op : task.perm_ops)
                    pos = apply_perm_op(pos, op);
                ans = std::to_string(pos);
            }
        }
        return simple_result(ans, false, passes, cf, cb, budget, tcb);
    }

    // Tool arms.
    if (arm == "tool_direct" || arm == "tool_schema_retry" ||
        arm == "tool_cached" || arm == "tool_verifier") {
        if (task.family == "arithmetic") {
            TracePlan p;
            p.answer = task.expected;
            p.abstain = false;
            StepChunk c;
            c.tools = 1;
            c.steps = 1;
            if (arm == "tool_schema_retry") {
                c.text = "VALID CALL calc RET " + task.expected;
                p.chunks.push_back(c);
            } else if (arm == "tool_verifier") {
                c.text = "CALL calc RET " + task.expected;
                p.chunks.push_back(c);
                StepChunk v;
                v.tools = 1;
                v.text = "CALL recheck RET " + task.expected;
                p.chunks.push_back(v);
            } else {
                c.text = "CALL calc RET " + task.expected;
                p.chunks.push_back(c);
            }
            return finish_plan(p, budget, tcb, nullptr);
        }
        if (task.family == "retrieval") {
            if (arm == "tool_schema_retry")
                return finish_plan(
                        build_retrieval_plan(ctx, task, 0, nullptr, false, true),
                        budget, tcb, nullptr);
            if (arm == "tool_verifier")
                return finish_plan(
                        build_retrieval_plan(ctx, task, 0, nullptr, true, false),
                        budget, tcb, nullptr);
            if (arm == "tool_cached") {
                // Same raw schema as scratchpad, minimal call trace.
                TracePlan base = build_retrieval_plan(ctx, task, 2, cache, false, false);
                TracePlan p;
                p.answer = base.answer;
                p.abstain = base.abstain;
                for (const StepChunk & ch : base.chunks) {
                    StepChunk c = ch;
                    // Strip the 'step i' prefix from full-chunk formatting.
                    const size_t pos = c.text.find("CALL ");
                    if (pos != std::string::npos && pos > 0)
                        c.text = c.text.substr(pos);
                    p.chunks.push_back(c);
                }
                return finish_plan(p, budget, tcb, cache);
            }
            // tool_direct
            TracePlan base = build_retrieval_plan(ctx, task, 1, nullptr, false, false);
            return finish_plan(base, budget, tcb, nullptr);
        }
        if (task.family == "ambiguity") {
            if (arm == "tool_schema_retry")
                return finish_plan(
                        build_ambiguity_plan(ctx, task, 0, nullptr, false, true),
                        budget, tcb, nullptr);
            if (arm == "tool_verifier")
                return finish_plan(
                        build_ambiguity_plan(ctx, task, 0, nullptr, true, false),
                        budget, tcb, nullptr);
            if (arm == "tool_cached") {
                TracePlan base = build_ambiguity_plan(ctx, task, 2, cache, false, false);
                TracePlan p = base;
                for (StepChunk & ch : p.chunks) {
                    const size_t pos = ch.text.find("CALL ");
                    if (pos != std::string::npos && pos > 0)
                        ch.text = ch.text.substr(pos);
                }
                return finish_plan(p, budget, tcb, cache);
            }
            return finish_plan(
                    build_ambiguity_plan(ctx, task, 1, nullptr, false, false),
                    budget, tcb, nullptr);
        }
        if (task.family == "planning") {
            TracePlan p;
            p.abstain = false;
            StepChunk c;
            c.tools = 1;
            c.steps = 1;
            const std::string ans = reference_topological_order(task);
            if (task.malformed) {
                c.text = "CALL plan ERR";
                p.chunks.push_back(c);
                if (arm == "tool_schema_retry") {
                    StepChunk c2;
                    c2.tools = 1;
                    c2.steps = 1;
                    c2.text = "VALID CALL plan RET " + ans;
                    p.chunks.push_back(c2);
                    p.answer = ans;
                } else {
                    p.answer = "ABSTAIN";
                    p.abstain = true;
                }
            } else {
                if (arm == "tool_schema_retry")
                    c.text = "VALID CALL plan RET " + ans;
                else
                    c.text = "CALL plan RET " + ans;
                p.chunks.push_back(c);
                if (arm == "tool_verifier") {
                    StepChunk v;
                    v.tools = 1;
                    v.text = "CALL check RET ok";
                    p.chunks.push_back(v);
                }
                p.answer = ans;
            }
            return finish_plan(p, budget, tcb, nullptr);
        }
    }

    // Scratchpad family.
    if (arm == "scratchpad") {
        TracePlan p = build_scratchpad_base(ctx, task, 0, nullptr);
        return finish_plan(p, budget, tcb, nullptr);
    }
    if (arm == "scratchpad_compressed") {
        TracePlan p = build_scratchpad_base(ctx, task, 1, nullptr);
        return finish_plan(p, budget, tcb, nullptr);
    }
    if (arm == "scratchpad_cached") {
        TracePlan p = build_scratchpad_base(ctx, task, 2, cache);
        return finish_plan(p, budget, tcb, cache);
    }
    if (arm == "scratchpad_self_consistency") {
        TracePlan p = build_self_consistency_plan(ctx, task);
        return finish_plan(p, budget, tcb, nullptr);
    }
    if (arm == "scratchpad_verifier") {
        TracePlan p = build_scratchpad_verifier_plan(ctx, task);
        return finish_plan(p, budget, tcb, nullptr);
    }

    // Unknown arm -> typed empty abstain (never a fake PASS).
    return simple_result("ABSTAIN", true, 0, 0, 0, budget, tcb);
}

} // namespace tool_scratchpad
} // namespace cyber_llama
