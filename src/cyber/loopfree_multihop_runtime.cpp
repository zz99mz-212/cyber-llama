// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_n2 addition
// (module loopfree_multihop_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md).
// Origin: original-invention for deterministic loop-free compiled-hop R&D.
// Clean-room: authored for cyber-llama from standard permutation/matrix algebra
// and deterministic test design; no third-party code copied.

#include "cyber_llama/loopfree_multihop_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace loopfree_hop {

const char * execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic-relational";
}

const char * scope_note() noexcept {
    return "Synthetic relational/symbolic deterministic mechanism experiment; "
           "no live language model, no trained transformer, no quantum/GPU/"
           "physical claim.";
}

Rng::Rng(uint64_t seed) : state(seed) {}

uint64_t Rng::next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint32_t Rng::below(uint32_t n) {
    if (n == 0) return 0;
    return static_cast<uint32_t>(next() % static_cast<uint64_t>(n));
}

Relations build_relations(uint32_t n_entities, uint32_t n_relations,
                          uint64_t seed) {
    Relations rel;
    rel.n_entities = n_entities;
    rel.n_relations = n_relations;
    Rng rng(seed);
    rel.forward.resize(n_relations);
    rel.inverse.resize(n_relations);
    for (uint32_t r = 0; r < n_relations; ++r) {
        std::vector<uint32_t> perm(n_entities);
        for (uint32_t i = 0; i < n_entities; ++i) perm[i] = i;
        // Fisher-Yates using SplitMix64. Resample the identity permutation so
        // each relation is a genuine non-trivial bijection.
        for (int attempt = 0; attempt < 8; ++attempt) {
            for (uint32_t i = 0; i < n_entities; ++i) perm[i] = i;
            for (uint32_t i = n_entities; i > 1; --i) {
                const uint32_t j = rng.below(i);
                std::swap(perm[i - 1], perm[j]);
            }
            bool identity = true;
            for (uint32_t i = 0; i < n_entities; ++i) {
                if (perm[i] != i) { identity = false; break; }
            }
            if (!identity) break;
        }
        std::vector<uint32_t> inv(n_entities, 0);
        for (uint32_t i = 0; i < n_entities; ++i) inv[perm[i]] = i;
        rel.forward[r] = std::move(perm);
        rel.inverse[r] = std::move(inv);
    }
    return rel;
}

uint32_t apply_relation(const Relations & rel, uint32_t entity,
                        int32_t relation, bool inverse) {
    if (relation < 0 || static_cast<uint32_t>(relation) >= rel.n_relations ||
        entity >= rel.n_entities) {
        return entity;
    }
    const auto & table = inverse ? rel.inverse[static_cast<uint32_t>(relation)]
                                 : rel.forward[static_cast<uint32_t>(relation)];
    return table[entity];
}

uint32_t reference_endpoint(const Relations & rel, uint32_t start,
                            const std::vector<Hop> & hops) {
    uint32_t e = start;
    for (const Hop & h : hops) e = apply_relation(rel, e, h.relation, h.inverse);
    return e;
}

namespace {

std::vector<std::string> task_types() {
    return {"single_hop",  "multi_hop_2",  "multi_hop_3",    "multi_hop_4",
            "reversal_2",  "reversal_3",   "overshadow_2",   "overshadow_3"};
}

uint32_t type_hops(const std::string & type) {
    if (type == "single_hop") return 1;
    if (type == "multi_hop_2" || type == "reversal_2" || type == "overshadow_2") return 2;
    if (type == "multi_hop_3" || type == "reversal_3" || type == "overshadow_3") return 3;
    if (type == "multi_hop_4") return 4;
    return 1;
}

uint64_t task_seed_for(const Task & task, uint64_t salt) {
    return fnv1a64(task.id) ^ salt ^ (static_cast<uint64_t>(task.expected) << 17);
}

} // namespace

std::vector<Task> generate_tasks(const std::string & split, uint64_t seed,
                                 uint32_t per_type) {
    const uint32_t kEntities = 64;
    const uint32_t kRelations = 6;
    const Relations rel = build_relations(kEntities, kRelations, seed);
    Rng rng(seed ^ 0x9e3779b97f4a7c15ULL);
    std::vector<Task> out;
    const std::vector<std::string> types = task_types();
    for (size_t ti = 0; ti < types.size(); ++ti) {
        const std::string & type = types[ti];
        const uint32_t hops_n = type_hops(type);
        for (uint32_t idx = 0; idx < per_type; ++idx) {
            Task t;
            t.id = split + "-" + type + "-" + std::to_string(idx);
            t.type = type;
            t.split = split;
            const uint32_t start = rng.below(kEntities);

            if (type == "single_hop" || type.rfind("multi_hop", 0) == 0) {
                t.start = start;
                for (uint32_t h = 0; h < hops_n; ++h) {
                    Hop hop;
                    hop.relation = static_cast<int32_t>(rng.below(kRelations));
                    hop.inverse = false;
                    t.hops.push_back(hop);
                }
                t.expected = reference_endpoint(rel, t.start, t.hops);
            } else if (type.rfind("reversal", 0) == 0) {
                std::vector<Hop> forward;
                for (uint32_t h = 0; h < hops_n; ++h) {
                    Hop hop;
                    hop.relation = static_cast<int32_t>(rng.below(kRelations));
                    hop.inverse = false;
                    forward.push_back(hop);
                }
                const uint32_t endpoint = reference_endpoint(rel, start, forward);
                t.start = endpoint;
                t.expected = start;
                for (uint32_t h = 0; h < hops_n; ++h) {
                    const Hop & fwd = forward[hops_n - 1 - h];
                    Hop rev;
                    rev.relation = fwd.relation;
                    rev.inverse = true;
                    t.hops.push_back(rev);
                }
            } else { // overshadow_k
                t.start = start;
                std::vector<Hop> true_hops;
                for (uint32_t h = 0; h < hops_n; ++h) {
                    Hop hop;
                    hop.relation = static_cast<int32_t>(rng.below(kRelations));
                    hop.inverse = false;
                    true_hops.push_back(hop);
                }
                t.hops = true_hops;
                t.expected = reference_endpoint(rel, t.start, true_hops);

                // Decoy shares hop 0, differs at hop 1, reuses later hops.
                uint32_t after0 = apply_relation(rel, t.start, true_hops[0].relation, false);
                uint32_t true_after1 = apply_relation(rel, after0, true_hops[1].relation, false);
                int32_t decoy_rel = true_hops[1].relation;
                for (uint32_t attempt = 0; attempt < 32; ++attempt) {
                    int32_t cand = static_cast<int32_t>(rng.below(kRelations));
                    if (cand == true_hops[1].relation) continue;
                    if (apply_relation(rel, after0, cand, false) != true_after1) {
                        decoy_rel = cand;
                        break;
                    }
                }
                std::vector<Hop> decoy = true_hops;
                decoy[1].relation = decoy_rel;
                const uint32_t decoy_end = reference_endpoint(rel, t.start, decoy);
                if (decoy_end == t.expected) {
                    // Guaranteed different because hop-1 images differ and the
                    // remaining hops are bijections; this branch is defensive.
                    decoy_rel = (decoy_rel + 1) % static_cast<int32_t>(kRelations);
                    if (decoy_rel == true_hops[1].relation)
                        decoy_rel = (decoy_rel + 1) % static_cast<int32_t>(kRelations);
                    decoy[1].relation = decoy_rel;
                }
                t.has_decoy = true;
                t.decoy_hops = decoy;
                t.decoy_expected = reference_endpoint(rel, t.start, t.decoy_hops);
            }
            out.push_back(std::move(t));
        }
    }
    return out;
}

std::vector<double> one_hot(uint32_t dim, uint32_t index) {
    std::vector<double> x(dim, 0.0);
    if (index < dim) x[index] = 1.0;
    return x;
}

DenseMatrix dense_from_position(const std::vector<uint32_t> & position) {
    DenseMatrix m;
    m.dim = static_cast<uint32_t>(position.size());
    m.w.assign(static_cast<size_t>(m.dim) * m.dim, 0.0);
    for (uint32_t col = 0; col < m.dim; ++col) {
        const uint32_t row = position[col];
        if (row < m.dim) m.w[static_cast<size_t>(row) * m.dim + col] = 1.0;
    }
    return m;
}

DenseMatrix dense_from_hops(const Relations & rel,
                            const std::vector<Hop> & hops, Cost * cost) {
    const uint32_t dim = rel.n_entities;
    std::vector<uint32_t> position(dim);
    for (uint32_t i = 0; i < dim; ++i) position[i] = i;
    for (const Hop & hop : hops) {
        for (uint32_t col = 0; col < dim; ++col) {
            position[col] = apply_relation(rel, position[col], hop.relation, hop.inverse);
        }
        if (cost != nullptr) {
            cost->compile_flops += static_cast<uint64_t>(dim);
        }
    }
    DenseMatrix m = dense_from_position(position);
    if (cost != nullptr) {
        const uint64_t entries = static_cast<uint64_t>(dim) * dim;
        cost->compile_flops += entries;
        cost->compile_bytes += entries * sizeof(double);
    }
    return m;
}

std::vector<DenseMatrix> build_relation_bank(const Relations & rel) {
    const uint32_t dim = rel.n_entities;
    std::vector<DenseMatrix> bank;
    bank.reserve(static_cast<size_t>(rel.n_relations) * 2u);
    for (uint32_t r = 0; r < rel.n_relations; ++r) {
        std::vector<uint32_t> pos(dim);
        for (uint32_t i = 0; i < dim; ++i) pos[i] = rel.forward[r][i];
        bank.push_back(dense_from_position(pos));
    }
    for (uint32_t r = 0; r < rel.n_relations; ++r) {
        std::vector<uint32_t> pos(dim);
        for (uint32_t i = 0; i < dim; ++i) pos[i] = rel.inverse[r][i];
        bank.push_back(dense_from_position(pos));
    }
    return bank;
}

std::vector<double> matvec(const DenseMatrix & m,
                           const std::vector<double> & x, Cost * cost) {
    const uint32_t dim = m.dim;
    std::vector<double> y(dim, 0.0);
    for (uint32_t row = 0; row < dim; ++row) {
        double acc = 0.0;
        const size_t base = static_cast<size_t>(row) * dim;
        for (uint32_t col = 0; col < dim; ++col) {
            acc += m.w[base + col] * (col < x.size() ? x[col] : 0.0);
        }
        y[row] = acc;
    }
    if (cost != nullptr) {
        const uint64_t entries = static_cast<uint64_t>(dim) * dim;
        cost->inference_flops += 2u * entries;
        cost->inference_bytes += entries * sizeof(double);
    }
    return y;
}

uint32_t argmax(const std::vector<double> & y) {
    uint32_t best = 0;
    double best_val = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < y.size(); ++i) {
        if (y[i] > best_val) {
            best_val = y[i];
            best = i;
        }
    }
    return best;
}

uint64_t lexical_token_units(const std::string & text) {
    uint64_t count = 0;
    bool in_alnum = false;
    for (unsigned char c : text) {
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                           (c >= '0' && c <= '9');
        if (alnum) {
            if (!in_alnum) ++count;
            in_alnum = true;
        } else {
            in_alnum = false;
            const bool space = (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                                c == '\f' || c == '\v');
            if (!space) ++count;
        }
    }
    return count;
}

ArmResult run_compiled(const Relations & rel, const Task & task, uint32_t dim) {
    ArmResult res;
    DenseMatrix m = dense_from_hops(rel, task.hops, &res.cost);
    if (m.dim != dim) dim = m.dim;
    const std::vector<double> x = one_hot(dim, task.start);
    const std::vector<double> y = matvec(m, x, &res.cost);
    res.predicted = argmax(y);
    res.correct = (res.predicted == task.expected);
    return res;
}

ArmResult run_single_pass_first_hop(const Relations & rel, const Task & task,
                                    uint32_t dim) {
    ArmResult res;
    uint32_t predicted = task.start;
    if (!task.hops.empty()) {
        const Hop & h = task.hops.front();
        std::vector<uint32_t> pos(rel.n_entities);
        for (uint32_t i = 0; i < rel.n_entities; ++i) {
            pos[i] = apply_relation(rel, i, h.relation, h.inverse);
        }
        DenseMatrix m = dense_from_position(pos);
        if (m.dim != dim) dim = m.dim;
        const std::vector<double> x = one_hot(dim, task.start);
        const std::vector<double> y = matvec(m, x, &res.cost);
        predicted = argmax(y);
    }
    res.predicted = predicted;
    res.correct = (predicted == task.expected);
    return res;
}

ArmResult run_runtime_hop_loop(const Relations & rel, const Task & task,
                               uint32_t dim,
                               const std::vector<DenseMatrix> * bank) {
    ArmResult res;
    std::vector<DenseMatrix> local_bank;
    if (bank == nullptr) {
        local_bank = build_relation_bank(rel);
        bank = &local_bank;
    }
    std::vector<double> x = one_hot(rel.n_entities, task.start);
    for (const Hop & h : task.hops) {
        const size_t index = h.inverse
                ? static_cast<size_t>(rel.n_relations) +
                          static_cast<size_t>(h.relation)
                : static_cast<size_t>(h.relation);
        if (index >= bank->size()) continue;
        x = matvec((*bank)[index], x, &res.cost);
    }
    res.predicted = argmax(x);
    res.correct = (res.predicted == task.expected);
    (void)dim;
    return res;
}

ArmResult run_token_loop(const Relations & rel, const Task & task) {
    ArmResult res;
    uint32_t e = task.start;
    std::string trace = "S=" + std::to_string(task.start) + ";";
    for (size_t i = 0; i < task.hops.size(); ++i) {
        const Hop & h = task.hops[i];
        e = apply_relation(rel, e, h.relation, h.inverse);
        trace += "h" + std::to_string(i) + ":r" + std::to_string(h.relation) +
                 (h.inverse ? "^-" : "+") + "->" + std::to_string(e) + ";";
        res.cost.steps += 1;
    }
    trace += "ANS=" + std::to_string(e);
    res.trace = trace;
    res.cost.emitted_tokens = lexical_token_units(trace);
    res.cost.emitted_bytes = trace.size();
    res.cost.inference_bytes = trace.size(); // symbolic byte output
    res.predicted = e;
    res.correct = (e == task.expected);
    return res;
}

ArmResult run_shuffled_compile(const Relations & rel, const Task & task,
                               uint32_t dim, uint64_t task_seed) {
    ArmResult res;
    std::vector<Hop> shuffled = task.hops;
    if (shuffled.size() > 1) {
        Rng rng(task_seed_for(task, task_seed));
        for (size_t i = shuffled.size(); i > 1; --i) {
            const size_t j = rng.below(static_cast<uint32_t>(i));
            std::swap(shuffled[i - 1], shuffled[j]);
        }
        bool same = true;
        for (size_t i = 0; i < shuffled.size(); ++i) {
            if (shuffled[i].relation != task.hops[i].relation ||
                shuffled[i].inverse != task.hops[i].inverse) {
                same = false;
                break;
            }
        }
        if (same) {
            // Shuffle can be a no-op on repeated-hop sequences; apply a
            // deterministic relation-id shift so the negative control is never
            // a no-op. (Pre-registered amendment 1, before confirm run.)
            const int32_t nr = static_cast<int32_t>(rel.n_relations);
            for (Hop & h : shuffled) {
                if (nr > 0) h.relation = (h.relation + 1) % nr;
            }
        }
    }
    DenseMatrix m = dense_from_hops(rel, shuffled, &res.cost);
    if (m.dim != dim) dim = m.dim;
    const std::vector<double> x = one_hot(dim, task.start);
    const std::vector<double> y = matvec(m, x, &res.cost);
    res.predicted = argmax(y);
    res.correct = (res.predicted == task.expected);
    return res;
}

ArmResult run_random_operator(const Task & task, uint32_t dim,
                              uint64_t task_seed) {
    ArmResult res;
    Rng rng(task_seed_for(task, task_seed));
    std::vector<uint32_t> pos(dim);
    for (uint32_t i = 0; i < dim; ++i) pos[i] = i;
    for (uint32_t i = dim; i > 1; --i) {
        const uint32_t j = rng.below(i);
        std::swap(pos[i - 1], pos[j]);
    }
    DenseMatrix m = dense_from_position(pos);
    const uint64_t entries = static_cast<uint64_t>(dim) * dim;
    res.cost.compile_flops += entries;
    res.cost.compile_bytes += entries * sizeof(double);
    const std::vector<double> x = one_hot(dim, task.start);
    const std::vector<double> y = matvec(m, x, &res.cost);
    res.predicted = argmax(y);
    res.correct = (res.predicted == task.expected);
    return res;
}

ArmResult run_decoy_branch(const Relations & rel, const Task & task,
                           uint32_t dim) {
    ArmResult res;
    std::vector<Hop> hops = task.has_decoy ? task.decoy_hops : task.hops;
    DenseMatrix m = dense_from_hops(rel, hops, &res.cost);
    if (m.dim != dim) dim = m.dim;
    const std::vector<double> x = one_hot(dim, task.start);
    const std::vector<double> y = matvec(m, x, &res.cost);
    res.predicted = argmax(y);
    res.correct = (res.predicted == task.expected);
    return res;
}

DenseMatrix fit_ridge(const std::vector<std::vector<double>> & X,
                      const std::vector<std::vector<double>> & Y,
                      uint32_t dim, double lambda) {
    DenseMatrix w;
    w.dim = dim;
    w.w.assign(static_cast<size_t>(dim) * dim, 0.0);
    if (dim == 0) return w;
    const size_t cols = static_cast<size_t>(dim) * 2u;
    std::vector<double> aug(static_cast<size_t>(dim) * cols, 0.0);
    auto at = [&](uint32_t r, size_t c) -> double & {
        return aug[static_cast<size_t>(r) * cols + c];
    };
    for (size_t i = 0; i < X.size() && i < Y.size(); ++i) {
        const std::vector<double> & x = X[i];
        const std::vector<double> & y = Y[i];
        for (uint32_t a = 0; a < dim; ++a) {
            const double xa = a < x.size() ? x[a] : 0.0;
            for (uint32_t b = 0; b < dim; ++b) {
                const double xb = b < x.size() ? x[b] : 0.0;
                at(a, b) += xa * xb;
            }
            for (uint32_t b = 0; b < dim; ++b) {
                const double yb = b < y.size() ? y[b] : 0.0;
                at(a, dim + b) += xa * yb;
            }
        }
    }
    for (uint32_t i = 0; i < dim; ++i) at(i, i) += lambda;
    // Gauss-Jordan with partial pivoting.
    for (uint32_t col = 0; col < dim; ++col) {
        uint32_t pivot = col;
        double best = std::fabs(at(col, col));
        for (uint32_t r = col + 1; r < dim; ++r) {
            const double v = std::fabs(at(r, col));
            if (v > best) { best = v; pivot = r; }
        }
        if (best < 1e-15) continue;
        if (pivot != col) {
            for (size_t c = 0; c < cols; ++c) std::swap(at(col, c), at(pivot, c));
        }
        const double diag = at(col, col);
        for (size_t c = 0; c < cols; ++c) at(col, c) /= diag;
        for (uint32_t r = 0; r < dim; ++r) {
            if (r == col) continue;
            const double factor = at(r, col);
            if (factor == 0.0) continue;
            for (size_t c = 0; c < cols; ++c) at(r, c) -= factor * at(col, c);
        }
    }
    for (uint32_t r = 0; r < dim; ++r) {
        for (uint32_t c = 0; c < dim; ++c) {
            w.w[static_cast<size_t>(r) * dim + c] = at(r, dim + c);
        }
    }
    return w;
}

ArmResult run_ridge_single_pass(const DenseMatrix & w, const Task & task,
                                uint32_t dim) {
    ArmResult res;
    const std::vector<double> x = one_hot(dim, task.start);
    const std::vector<double> y = matvec(w, x, &res.cost);
    res.predicted = argmax(y);
    res.correct = (res.predicted == task.expected);
    return res;
}

ArmResult run_shared_recurrent(const DenseMatrix & u, const Task & task,
                               uint32_t dim) {
    ArmResult res;
    std::vector<double> x = one_hot(dim, task.start);
    const uint32_t k = std::max<uint32_t>(1u, task.hops_count());
    for (uint32_t i = 0; i < k; ++i) {
        x = matvec(u, x, &res.cost);
    }
    res.predicted = argmax(x);
    res.correct = (res.predicted == task.expected);
    return res;
}

uint64_t fnv1a64(const std::string & text) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : text) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string fnv1a64_hex(const std::string & text) {
    static const char * hex = "0123456789abcdef";
    const uint64_t v = fnv1a64(text);
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<size_t>(i)] = hex[(v >> ((15 - i) * 4)) & 0xFULL];
    }
    return out;
}

} // namespace loopfree_hop
} // namespace cyber_llama
