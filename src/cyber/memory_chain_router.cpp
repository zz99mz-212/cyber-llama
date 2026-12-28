// Clean-room C++17 implementation of memory_chain_router (W13 N5 R&D).
// Deterministic CPU only; synthetic reasoning scope.

#include "cyber_llama/memory_chain_router.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace cyber_llama {
namespace memory_chain {

std::vector<std::string> tokenize(const std::string & text) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : text) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) || ch == '_') {
            cur.push_back(ch);
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
    return out;
}

uint32_t token_feature(const std::string & token) noexcept {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : token) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return static_cast<uint32_t>(h & 0xfffffu); // 20-bit feature space
}

SparseVector features_from_tokens(const std::vector<std::string> & tokens) {
    SparseVector v;
    v.reserve(tokens.size());
    for (const std::string & t : tokens) {
        v.push_back({token_feature(t), 1.0});
    }
    return context_selector::canonicalize_sparse(v);
}

SparseVector features_from_weighted(
    const std::vector<std::pair<std::string, double>> & weighted) {
    SparseVector v;
    v.reserve(weighted.size());
    for (const auto & w : weighted) {
        v.push_back({token_feature(w.first), w.second});
    }
    return context_selector::canonicalize_sparse(v);
}

bool is_entity_token(const std::string & token) noexcept {
    if (token.size() < 2 || token.size() > 12 || token[0] != 'E') {
        return false;
    }
    for (size_t i = 1; i < token.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(token[i]))) {
            return false;
        }
    }
    return true;
}

std::vector<Triple> parse_triples(const std::string & text) {
    const std::vector<std::string> toks = tokenize(text);
    std::vector<Triple> out;
    for (size_t i = 0; i + 3 < toks.size(); ++i) {
        if (toks[i] == "FACT") {
            Triple t;
            t.subject = toks[i + 1];
            t.relation = toks[i + 2];
            t.object = toks[i + 3];
            out.push_back(std::move(t));
        }
    }
    return out;
}

std::vector<std::string> extract_entities(const std::string & text) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const std::string & t : tokenize(text)) {
        if (is_entity_token(t) && seen.insert(t).second) {
            out.push_back(t);
        }
    }
    // Real-entity extension (MR1): triple subjects/objects are explicit
    // entities even when they are not legacy E<digits> tokens. For legacy
    // synthetic records every subject/object is already an E<digits> token,
    // so this appends nothing and preserves N5 behavior/order.
    for (const Triple & tr : parse_triples(text)) {
        if (!tr.subject.empty() && seen.insert(tr.subject).second) {
            out.push_back(tr.subject);
        }
        if (!tr.object.empty() && seen.insert(tr.object).second) {
            out.push_back(tr.object);
        }
    }
    return out;
}

namespace {

// Independent MR2 FACT parser: finds whitespace-bounded "FACT" markers and
// reads three whitespace-delimited fields with an istringstream. Deliberately
// a separate implementation from parse_triples() (which tokenizes punctuation
// and scans a token array).
std::vector<Triple> parse_triples_second(const std::string & text) {
    std::vector<Triple> out;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t hit = text.find("FACT", pos);
        if (hit == std::string::npos) break;
        const bool left_ok =
            hit == 0 ||
            !(std::isalnum(static_cast<unsigned char>(text[hit - 1])) ||
              text[hit - 1] == '_');
        const bool right_ok =
            hit + 4 >= text.size() ||
            !(std::isalnum(static_cast<unsigned char>(text[hit + 4])) ||
              text[hit + 4] == '_');
        if (!left_ok || !right_ok) {
            pos = hit + 4;
            continue;
        }
        std::istringstream tail(text.substr(hit + 4));
        std::string s, r, o;
        if (tail >> s >> r >> o) {
            if (!s.empty() && !r.empty() && !o.empty() && r != ".") {
                out.push_back({s, r, o});
            }
        }
        pos = hit + 4;
    }
    return out;
}

std::string slugify_path(const std::string & path) {
    std::string out;
    out.reserve(path.size());
    for (char ch : path) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) || ch == '_') {
            out.push_back(ch);
        } else {
            out.push_back('_');
        }
    }
    return out;
}

std::string extract_display_path(const std::string & question) {
    const std::string marker = "file ";
    size_t p = question.find(marker);
    if (p == std::string::npos) return std::string();
    p += marker.size();
    size_t e = p;
    while (e < question.size() &&
           !std::isspace(static_cast<unsigned char>(question[e])) &&
           question[e] != '(' && question[e] != ',' && question[e] != ';') {
        ++e;
    }
    return question.substr(p, e - p);
}

// MR3 deterministic RNG for random-path/random-edge matched policies.
uint64_t fnv1a64_str(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h;
}

struct RouterRng {
    uint64_t s;
    explicit RouterRng(uint64_t seed) : s(seed + 0x9e3779b97f4a7c15ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint64_t range(uint64_t n) { return n == 0 ? 0 : next() % n; }
};

// Extract real-corpus provenance signature "line <N> of <path>" if present.
std::string extract_provenance_sig(const std::string & text) {
    const std::vector<std::string> toks = tokenize(text);
    for (size_t i = 0; i + 3 < toks.size(); ++i) {
        if (toks[i] == "line" && toks[i + 2] == "of") {
            std::string out = "line:" + toks[i + 1] + "|of:" + toks[i + 3];
            return out;
        }
    }
    return std::string();
}

// Parse "as of <digits>" or "as of timestamp <digits>" from question text.
uint64_t parse_as_of_question(const std::string & question) {
    std::string low;
    low.reserve(question.size());
    for (char c : question) {
        low.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(c))));
    }
    const std::string marker = "as of ";
    size_t p = low.find(marker);
    if (p == std::string::npos) return 0;
    p += marker.size();
    if (low.compare(p, 10, "timestamp ") == 0) p += 10;
    while (p < question.size() &&
           std::isspace(static_cast<unsigned char>(question[p]))) {
        ++p;
    }
    uint64_t v = 0;
    size_t digits = 0;
    while (p < question.size() &&
           std::isdigit(static_cast<unsigned char>(question[p]))) {
        v = v * 10 + static_cast<uint64_t>(question[p] - '0');
        ++p;
        ++digits;
    }
    return digits ? v : 0;
}

} // namespace

ChainVerdict verify_chain_second(const std::vector<Record> & records,
                                 const std::vector<std::string> & selected_ids,
                                 const std::string & seed_entity,
                                 uint32_t hops) {
    ChainVerdict verdict;
    if (seed_entity.empty() || hops == 0) {
        verdict.reason = "NODATA:invalid-query";
        return verdict;
    }
    std::set<std::string> selected(selected_ids.begin(), selected_ids.end());
    struct Edge { std::string obj; std::string rec; };
    std::map<std::string, std::vector<Edge>> adj;
    std::map<std::pair<std::string, std::string>, std::set<std::string>> claims;
    for (const Record & rec : records) {
        if (!selected.count(rec.id) || rec.quarantine) continue;
        for (const Triple & t : parse_triples_second(rec.text)) {
            adj[t.subject].push_back({t.object, rec.id});
            claims[{t.subject, t.relation}].insert(t.object);
            verdict.triples.push_back(t);
        }
    }
    bool conflict = false;
    for (const auto & kv : claims) {
        if (kv.second.size() > 1) conflict = true;
    }
    for (auto & kv : adj) {
        std::sort(kv.second.begin(), kv.second.end(),
                  [](const Edge & a, const Edge & b) {
                      if (a.obj != b.obj) return a.obj < b.obj;
                      return a.rec < b.rec;
                  });
    }
    std::set<std::string> endpoints;
    std::set<std::string> path;
    auto bfs = [&](auto && self, const std::string & node, uint32_t depth) -> void {
        if (depth == hops) {
            endpoints.insert(node);
            return;
        }
        auto it = adj.find(node);
        if (it == adj.end()) return;
        path.insert(node);
        for (const Edge & e : it->second) {
            if (path.count(e.obj)) continue;
            self(self, e.obj, depth + 1);
        }
        path.erase(node);
    };
    bfs(bfs, seed_entity, 0);
    verdict.endpoints.assign(endpoints.begin(), endpoints.end());
    if (endpoints.empty()) {
        verdict.reason = "NODATA:chain-unverified";
        return verdict;
    }
    if (conflict) {
        verdict.reason = "NODATA:conflicting-evidence";
        return verdict;
    }
    if (endpoints.size() > 1) {
        verdict.reason = "NODATA:ambiguous-chain";
        return verdict;
    }
    verdict.unique = true;
    verdict.answer = *endpoints.begin();
    verdict.reason = "OK";
    return verdict;
}

std::vector<std::string> infer_relation_sequence(
    const std::string & question,
    const std::vector<std::string> & known_relations,
    uint32_t hops) {
    std::vector<std::string> out;
    if (hops == 0 || known_relations.empty()) return out;
    const std::set<std::string> known(known_relations.begin(), known_relations.end());
    std::vector<std::string> seq;
    std::set<std::string> seen;
    for (const std::string & tok : tokenize(question)) {
        if (known.count(tok) && seen.insert(tok).second) {
            seq.push_back(tok);
        }
    }
    if (seq.empty()) return out;
    out.reserve(hops);
    if (seq.size() == 1) {
        for (uint32_t d = 0; d < hops; ++d) out.push_back(seq[0]);
        return out;
    }
    for (uint32_t d = 0; d < hops; ++d) {
        out.push_back(d < seq.size() ? seq[d] : seq.back());
    }
    return out;
}

ChainVerdict verify_chain(const std::vector<Record> & records,
                          const std::vector<std::string> & selected_ids,
                          const std::string & seed_entity,
                          uint32_t hops) {
    ChainVerdict verdict;
    if (seed_entity.empty() || hops == 0) {
        verdict.reason = "NODATA:invalid-query";
        return verdict;
    }
    std::set<std::string> selected(selected_ids.begin(), selected_ids.end());
    std::map<std::string, std::vector<std::pair<std::string, std::string>>> adj;
    for (const Record & rec : records) {
        if (!selected.count(rec.id) || rec.quarantine) {
            continue;
        }
        for (const Triple & t : parse_triples(rec.text)) {
            adj[t.subject].push_back({t.object, rec.id});
            verdict.triples.push_back(t);
        }
    }

    std::set<std::string> endpoints;
    std::set<std::string> path;
    uint64_t paths = 0;
    auto dfs = [&](auto && self, const std::string & node, uint32_t depth,
                   std::string & terminal) -> void {
        if (depth == hops) {
            endpoints.insert(node);
            ++paths;
            if (paths == 1) {
                terminal = node;
            }
            return;
        }
        auto it = adj.find(node);
        if (it == adj.end()) {
            return;
        }
        path.insert(node);
        for (const auto & edge : it->second) {
            if (path.count(edge.first)) {
                continue;
            }
            self(self, edge.first, depth + 1, terminal);
        }
        path.erase(node);
    };
    std::string terminal;
    dfs(dfs, seed_entity, 0, terminal);

    verdict.endpoints.assign(endpoints.begin(), endpoints.end());
    if (endpoints.empty()) {
        verdict.reason = "NODATA:chain-unverified";
        return verdict;
    }
    if (endpoints.size() > 1) {
        verdict.reason = "NODATA:ambiguous-chain";
        return verdict;
    }
    verdict.unique = true;
    verdict.answer = *endpoints.begin();
    verdict.reason = "OK";
    return verdict;
}

namespace {

double clamp01(double x) {
    if (!std::isfinite(x)) return 0.0;
    return std::max(0.0, std::min(1.0, x));
}

std::string join_ids(const std::vector<std::string> & ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s.push_back(',');
        s += ids[i];
    }
    return s;
}

// ---------------------------------------------------------------------------
// Phase-2 MR2 relation-aware graph search + ambiguity gate helpers.
// Active only when Config::graph_candidates != Off; defaults preserve legacy.
// ---------------------------------------------------------------------------
struct GraphEdge {
    std::string obj;
    size_t rec = 0;
};

struct GraphPath {
    std::vector<size_t> recs;
    std::vector<std::string> nodes;
    std::string node;
    double lex = 0.0;
    double score = 0.0;
    uint64_t tokens = 0;
    std::string key;
};

bool path_fits_budget(const GraphPath & p, const Query & q) {
    return p.recs.size() <= q.item_budget && p.tokens <= q.token_budget;
}

bool path_less(const GraphPath & a, const GraphPath & b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.tokens != b.tokens) return a.tokens < b.tokens;
    return a.key < b.key;
}

RouteResult run_graph_route(const std::vector<Record> & records,
                            const std::vector<std::vector<Triple>> & record_triples,
                            const std::vector<bool> & stale_rec,
                            const Query & query,
                            const Config & config) {
    RouteResult out;
    out.graph_used = true;
    out.hops_used = query.hops;
    if (query.hops == 0) {
        out.status = "NODATA:invalid-query";
        return out;
    }
    // Build relation-labelled directed graph from parsed facts only.
    // relation -> subject -> edges (sorted deterministically).
    std::map<std::string, std::map<std::string, std::vector<GraphEdge>>> adj;
    std::map<std::string, std::vector<GraphEdge>> wild_adj;
    std::set<std::string> relations, all_entities;
    std::vector<uint64_t> rec_tokens(records.size(), 0);
    for (size_t i = 0; i < records.size(); ++i) {
        rec_tokens[i] = records[i].tokens != 0
                            ? records[i].tokens
                            : context_selector::estimate_tokens(records[i].text, 4);
        if (records[i].quarantine || stale_rec[i]) continue;
        if (query.as_of != 0 && records[i].timestamp > query.as_of) continue;
        for (const Triple & t : record_triples[i]) {
            if (t.subject.empty() || t.relation.empty() || t.object.empty()) continue;
            relations.insert(t.relation);
            all_entities.insert(t.subject);
            all_entities.insert(t.object);
            adj[t.relation][t.subject].push_back({t.object, i});
            wild_adj[t.subject].push_back({t.object, i});
        }
    }
    // MR3 clean-path marker: a record is conflict-bearing iff its own parsed
    // triples contain >1 distinct object for the same (subject,relation).
    // Legitimate multi-object graph branching across separate records is NOT
    // treated as a record-level conflict.
    std::vector<bool> conflict_rec(records.size(), false);
    if (config.graph_clean_path || config.graph_conflict_gate) {
        for (size_t i = 0; i < records.size(); ++i) {
            if (records[i].quarantine || stale_rec[i]) continue;
            if (query.as_of != 0 && records[i].timestamp > query.as_of) continue;
            std::map<std::pair<std::string, std::string>, std::set<std::string>>
                local_claims;
            for (const Triple & t : record_triples[i]) {
                if (t.subject.empty() || t.relation.empty() || t.object.empty())
                    continue;
                local_claims[{t.subject, t.relation}].insert(t.object);
            }
            for (const auto & kv : local_claims) {
                if (kv.second.size() > 1) {
                    conflict_rec[i] = true;
                    break;
                }
            }
        }
    }
    auto edge_sort = [&](std::vector<GraphEdge> & v) {
        std::sort(v.begin(), v.end(), [&](const GraphEdge & a, const GraphEdge & b) {
            if (a.obj != b.obj) return a.obj < b.obj;
            return records[a.rec].id < records[b.rec].id;
        });
    };
    for (auto & relkv : adj)
        for (auto & subkv : relkv.second) edge_sort(subkv.second);
    for (auto & kv : wild_adj) edge_sort(kv.second);

    const std::string display_path = extract_display_path(query.question);
    // Entity/file resolution: exact entity, then display path slug, then first
    // exact entity token in the question. Never guesses labels.
    std::string seed = query.seed_entity;
    if (config.graph_seed_resolution) {
        if (!all_entities.count(seed)) {
            if (!display_path.empty()) {
                const std::string slug = slugify_path(display_path);
                if (all_entities.count(slug)) seed = slug;
            }
            if (!all_entities.count(seed)) {
                for (const std::string & tok : tokenize(query.question)) {
                    if (all_entities.count(tok)) {
                        seed = tok;
                        break;
                    }
                }
            }
        }
    }
    out.resolved_seed = seed;

    // Query decomposition: infer ordered relation sequence from question.
    std::vector<std::string> rels;
    if (config.graph_infer_relation) {
        const std::vector<std::string> known(relations.begin(), relations.end());
        rels = infer_relation_sequence(query.question, known, query.hops);
    }
    if (config.graph_filter_relation) {
        if (rels.empty()) {
            out.status = "NODATA:relation-uninferred";
            return out;
        }
        if (rels.size() < query.hops) {
            while (rels.size() < query.hops) rels.push_back(rels.back());
        }
    } else {
        rels.assign(query.hops, std::string());
    }
    std::string rel_seq;
    for (size_t i = 0; i < rels.size(); ++i) {
        if (i) rel_seq.push_back('>');
        rel_seq += rels[i].empty() ? "*" : rels[i];
    }
    out.relation_sequence = rel_seq;

    static const std::vector<GraphEdge> kEmptyEdges;
    auto edges_for = [&](uint32_t layer, const std::string & node)
        -> const std::vector<GraphEdge> & {
        if (layer >= rels.size()) return kEmptyEdges;
        const std::string & rel = rels[layer];
        if (rel.empty()) {
            auto it = wild_adj.find(node);
            return it == wild_adj.end() ? kEmptyEdges : it->second;
        }
        auto rit = adj.find(rel);
        if (rit == adj.end()) return kEmptyEdges;
        auto sit = rit->second.find(node);
        if (sit == rit->second.end()) return kEmptyEdges;
        return sit->second;
    };

    // Backward viability DP: node can reach exact remaining sentence length.
    std::vector<std::map<std::string, bool>> viable(query.hops + 1);
    for (const std::string & e : all_entities) viable[query.hops][e] = true;
    for (int d = static_cast<int>(query.hops) - 1; d >= 0; --d) {
        for (const std::string & node : all_entities) {
            const auto & edges = edges_for(static_cast<uint32_t>(d), node);
            for (const GraphEdge & e : edges) {
                auto vit = viable[static_cast<uint32_t>(d) + 1].find(e.obj);
                if (vit != viable[static_cast<uint32_t>(d) + 1].end() && vit->second) {
                    viable[static_cast<uint32_t>(d)][node] = true;
                    break;
                }
            }
        }
    }
    auto is_viable = [&](uint32_t layer, const std::string & node) -> bool {
        if (layer > query.hops) return false;
        auto it = viable[layer].find(node);
        return it != viable[layer].end() && it->second;
    };

    std::vector<double> cos_cache(records.size(), -1.0);
    auto rec_lex = [&](size_t i) -> double {
        if (i >= records.size()) return 0.0;
        if (cos_cache[i] < 0.0) {
            cos_cache[i] = clamp01(
                context_selector::sparse_cosine(query.embedding, records[i].embedding));
        }
        return cos_cache[i];
    };
    auto rec_bonus = [&](size_t i) -> double {
        if (i >= records.size()) return 0.0;
        if (!display_path.empty() &&
            records[i].text.find(display_path) != std::string::npos) {
            return config.graph_display_path_bonus;
        }
        return 0.0;
    };
    auto rec_edge_score = [&](size_t i) -> double {
        double s = rec_lex(i) + rec_bonus(i);
        if (config.graph_clean_path && i < conflict_rec.size() &&
            conflict_rec[i]) {
            s -= config.graph_conflict_penalty;
        }
        return s;
    };
    auto path_key = [&](const std::vector<size_t> & recs) {
        std::string k;
        for (size_t i = 0; i < recs.size(); ++i) {
            if (i) k.push_back('>');
            k += records[recs[i]].id;
        }
        return k;
    };

    uint64_t evals = 0;
    bool search_truncated = false;
    const uint32_t path_cap = std::max(1u, config.graph_max_paths);
    std::vector<GraphPath> paths;

    auto make_initial = [&]() {
        GraphPath p;
        p.node = seed;
        p.nodes.push_back(seed);
        return p;
    };
    auto append_edge = [&](GraphPath p, const GraphEdge & e, double edge_score) {
        p.recs.push_back(e.rec);
        p.nodes.push_back(e.obj);
        p.node = e.obj;
        p.lex += edge_score;
        p.tokens += rec_tokens[e.rec];
        p.score = p.lex;
        return p;
    };

    if (config.graph_candidates == GraphCandidateMode::RandomPathRelation ||
        config.graph_candidates == GraphCandidateMode::RandomEdgeRelation) {
        const bool use_viability =
            config.graph_candidates == GraphCandidateMode::RandomPathRelation;
        RouterRng rng(fnv1a64_str(query.id + "|" + seed + "|" +
                                  std::to_string(query.hops) + "|" +
                                  (use_viability ? "rp" : "re")));
        const uint32_t attempts = std::max(1u, config.graph_random_attempts);
        bool found = false;
        for (uint32_t attempt = 0; attempt < attempts && !found; ++attempt) {
            GraphPath p = make_initial();
            std::set<std::string> visited;
            visited.insert(seed);
            bool ok = true;
            for (uint32_t d = 0; d < query.hops; ++d) {
                const auto & edges = edges_for(d, p.node);
                std::vector<const GraphEdge *> options;
                for (const GraphEdge & e : edges) {
                    ++evals;
                    if (visited.count(e.obj)) continue;
                    if (use_viability && !is_viable(d + 1, e.obj)) continue;
                    options.push_back(&e);
                }
                if (options.empty()) {
                    ok = false;
                    break;
                }
                const GraphEdge & pick = *options[rng.range(options.size())];
                p = append_edge(p, pick, rec_edge_score(pick.rec));
                visited.insert(pick.obj);
                if (p.tokens > query.token_budget ||
                    p.recs.size() > query.item_budget) {
                    ok = false;
                    break;
                }
            }
            if (!ok || p.recs.size() != query.hops) continue;
            if (!path_fits_budget(p, query)) continue;
            p.key = path_key(p.recs);
            paths.push_back(std::move(p));
            found = true;
        }
        if (!found) {
            out.status = "NODATA:random-path-budget";
            out.gate_reason = "no-random-path-within-attempts";
            out.evals = evals;
            out.receipt_sha256 = context_selector::sha256_hex(
                out.status + "|" + out.relation_sequence + "|" +
                out.resolved_seed + "|" + std::to_string(evals));
            return out;
        }
    } else if (config.graph_candidates == GraphCandidateMode::BfsRelation) {
        std::vector<GraphPath> frontier;
        frontier.push_back(make_initial());
        for (uint32_t d = 0; d < query.hops; ++d) {
            std::vector<GraphPath> next;
            for (const GraphPath & st : frontier) {
                const auto & edges = edges_for(d, st.node);
                for (const GraphEdge & e : edges) {
                    ++evals;
                    if (!is_viable(d + 1, e.obj)) continue;
                    if (std::find(st.nodes.begin(), st.nodes.end(), e.obj) != st.nodes.end())
                        continue;
                    if (config.graph_budget_prune &&
                        (st.tokens + rec_tokens[e.rec] > query.token_budget ||
                         st.recs.size() + 1 > query.item_budget))
                        continue;
                    next.push_back(append_edge(st, e, rec_edge_score(e.rec)));
                    if (next.size() > static_cast<size_t>(path_cap) * 8u) {
                        search_truncated = true;
                        break;
                    }
                }
                if (search_truncated) break;
            }
            if (next.size() > path_cap) {
                search_truncated = true;
                std::sort(next.begin(), next.end(), path_less);
                next.resize(path_cap);
            }
            frontier.swap(next);
            if (frontier.empty()) break;
        }
        if (!search_truncated) {
            for (GraphPath & p : frontier) {
                p.key = path_key(p.recs);
                paths.push_back(std::move(p));
            }
        } else {
            for (GraphPath & p : frontier) {
                p.key = path_key(p.recs);
                paths.push_back(std::move(p));
            }
        }
    } else if (config.graph_candidates == GraphCandidateMode::BeamRelation) {
        const uint32_t beam_w = std::max(1u, config.graph_beam_width);
        std::vector<GraphPath> frontier;
        frontier.push_back(make_initial());
        for (uint32_t d = 0; d < query.hops; ++d) {
            std::vector<GraphPath> candidates;
            for (const GraphPath & st : frontier) {
                const auto & edges = edges_for(d, st.node);
                for (const GraphEdge & e : edges) {
                    ++evals;
                    if (!is_viable(d + 1, e.obj)) continue;
                    if (std::find(st.nodes.begin(), st.nodes.end(), e.obj) != st.nodes.end())
                        continue;
                    if (config.graph_budget_prune &&
                        (st.tokens + rec_tokens[e.rec] > query.token_budget ||
                         st.recs.size() + 1 > query.item_budget))
                        continue;
                    GraphPath np = append_edge(st, e, rec_edge_score(e.rec));
                    // Path scoring: lexical + provenance match + endpoint
                    // viability prior (bounded lookahead, no labels).
                    np.score += 0.02 * static_cast<double>(query.hops - d);
                    np.key = path_key(np.recs);
                    candidates.push_back(std::move(np));
                    if (candidates.size() > static_cast<size_t>(path_cap) * 8u) {
                        search_truncated = true;
                        break;
                    }
                }
                if (search_truncated) break;
            }
            std::sort(candidates.begin(), candidates.end(), path_less);
            if (candidates.size() > beam_w) {
                candidates.resize(beam_w);
            }
            frontier.swap(candidates);
            if (frontier.empty()) break;
        }
        for (GraphPath & p : frontier) paths.push_back(std::move(p));
    } else if (config.graph_candidates == GraphCandidateMode::PprRelation) {
        // Layered personalized PageRank over relation-filtered edges. Mass is
        // propagated hop by hop; edge transition weights use lexical score +
        // small uniform floor, normalized per source node.
        std::map<std::string, double> mass_cur;
        mass_cur[seed] = 1.0;
        std::vector<std::map<std::string, double>> mass_layers(query.hops + 1);
        mass_layers[0] = mass_cur;
        struct ParentInfo {
            double contrib = -1.0;
            std::string prev;
            size_t rec = 0;
        };
        std::vector<std::map<std::string, ParentInfo>> parents(query.hops + 1);
        for (uint32_t d = 0; d < query.hops; ++d) {
            std::map<std::string, double> mass_next;
            for (const auto & kv : mass_cur) {
                if (kv.second <= 0.0) continue;
                const auto & edges = edges_for(d, kv.first);
                std::vector<std::pair<const GraphEdge *, double>> usable;
                double sumw = 0.0;
                for (const GraphEdge & e : edges) {
                    ++evals;
                    if (!is_viable(d + 1, e.obj)) continue;
                    if (config.graph_budget_prune &&
                        rec_tokens[e.rec] > query.token_budget)
                        continue;
                    const double w = std::max(1e-6, 0.05 + rec_edge_score(e.rec));
                    usable.push_back({&e, w});
                    sumw += w;
                }
                if (usable.empty() || sumw <= 0.0) continue;
                for (const auto & uw : usable) {
                    const GraphEdge & e = *uw.first;
                    const double contrib = kv.second * (uw.second / sumw);
                    mass_next[e.obj] += contrib;
                    auto pit = parents[d + 1].find(e.obj);
                    if (pit == parents[d + 1].end() ||
                        contrib > pit->second.contrib + 1e-15 ||
                        (std::fabs(contrib - pit->second.contrib) <= 1e-15 &&
                         records[e.rec].id < records[pit->second.rec].id)) {
                        ParentInfo pi;
                        pi.contrib = contrib;
                        pi.prev = kv.first;
                        pi.rec = e.rec;
                        parents[d + 1][e.obj] = pi;
                    }
                }
            }
            mass_cur = mass_next;
            mass_layers[d + 1] = mass_cur;
        }
        std::vector<std::pair<double, std::string>> eps;
        for (const auto & kv : mass_layers[query.hops]) {
            if (kv.second > 0.0) eps.push_back({kv.second, kv.first});
        }
        std::sort(eps.begin(), eps.end(), [](const auto & a, const auto & b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const uint32_t max_eps = std::max(1u, config.graph_beam_width);
        for (size_t k = 0; k < eps.size() && k < max_eps; ++k) {
            std::vector<size_t> recs(query.hops);
            std::vector<std::string> nodes(query.hops + 1);
            nodes[query.hops] = eps[k].second;
            std::string cur = eps[k].second;
            bool ok = true;
            for (uint32_t d = query.hops; d > 0; --d) {
                auto it = parents[d].find(cur);
                if (it == parents[d].end()) {
                    ok = false;
                    break;
                }
                recs[d - 1] = it->second.rec;
                nodes[d - 1] = it->second.prev;
                cur = it->second.prev;
            }
            if (!ok) continue;
            if (nodes[0] != seed) continue;
            {
                std::set<std::string> seen_nodes;
                bool simple = true;
                for (const std::string & nd : nodes) {
                    if (!seen_nodes.insert(nd).second) {
                        simple = false;
                        break;
                    }
                }
                if (!simple) continue;
            }
            GraphPath p;
            p.recs = recs;
            p.nodes = nodes;
            p.node = nodes.back();
            for (size_t r : recs) {
                p.lex += rec_edge_score(r);
                p.tokens += rec_tokens[r];
            }
            p.score = p.lex + eps[k].first;
            p.key = path_key(p.recs);
            paths.push_back(std::move(p));
        }
    }

    // Deduplicate pooled path evidence ids deterministically.
    std::sort(paths.begin(), paths.end(), path_less);
    if (paths.size() > static_cast<size_t>(path_cap)) {
        paths.resize(path_cap);
        search_truncated = true;
    }
    for (const GraphPath & p : paths) {
        for (size_t r : p.recs) {
            const std::string & id = records[r].id;
            if (std::find(out.pool_ids.begin(), out.pool_ids.end(), id) ==
                out.pool_ids.end()) {
                out.pool_ids.push_back(id);
            }
        }
    }

    if (paths.empty()) {
        out.status = "NODATA:no-chain";
        out.gate_reason = "no-graph-path";
        out.evals = evals;
        out.receipt_sha256 = context_selector::sha256_hex(
            out.status + "|" + out.relation_sequence + "|" + out.resolved_seed +
            "|" + std::to_string(evals));
        return out;
    }

    // Bounded endpoint-set collector (coverage/uniqueness/conflict detection).
    struct EndpointInfo {
        std::map<std::string, double> best_score;
        bool truncated = false;
        uint64_t evals = 0;
    };
    auto collect_endpoints = [&](uint32_t cap_paths) -> EndpointInfo {
        EndpointInfo info;
        const uint32_t cap = std::max(1u, cap_paths);
        if (config.graph_candidates == GraphCandidateMode::BfsRelation &&
            !search_truncated && !config.graph_budget_prune) {
            // Reuse exact complete BFS path set only when BFS paths were not
            // budget-pruned (budget-pruned candidate paths are not the full
            // endpoint set).
            for (const GraphPath & p : paths) {
                if (p.nodes.empty()) continue;
                const std::string & ep = p.nodes.back();
                auto it = info.best_score.find(ep);
                if (it == info.best_score.end() || p.score > it->second)
                    info.best_score[ep] = p.score;
            }
            return info;
        }
        std::vector<GraphPath> frontier;
        frontier.push_back(make_initial());
        for (uint32_t d = 0; d < query.hops; ++d) {
            std::vector<GraphPath> next;
            for (const GraphPath & st : frontier) {
                const auto & edges = edges_for(d, st.node);
                for (const GraphEdge & e : edges) {
                    ++info.evals;
                    if (!is_viable(d + 1, e.obj)) continue;
                    if (std::find(st.nodes.begin(), st.nodes.end(), e.obj) !=
                        st.nodes.end())
                        continue;
                    next.push_back(append_edge(st, e, rec_edge_score(e.rec)));
                    if (next.size() > static_cast<size_t>(cap) * 8u) {
                        info.truncated = true;
                        break;
                    }
                }
                if (info.truncated) break;
            }
            if (info.truncated) break;
            if (next.size() > cap) {
                info.truncated = true;
                break;
            }
            frontier.swap(next);
            if (frontier.empty()) break;
        }
        if (!info.truncated) {
            for (const GraphPath & p : frontier) {
                if (p.nodes.empty()) continue;
                const std::string & ep = p.nodes.back();
                auto it = info.best_score.find(ep);
                if (it == info.best_score.end() || p.score > it->second)
                    info.best_score[ep] = p.score;
            }
        }
        return info;
    };

    // Choose budget-feasible path: score desc, tokens asc, id key asc.
    const GraphPath * chosen = nullptr;
    for (const GraphPath & p : paths) {
        if (path_fits_budget(p, query)) {
            chosen = &p;
            break;
        }
    }
    if (chosen == nullptr) {
        out.status = "NODATA:budget-exceeded";
        out.gate_reason = "no-path-within-budget";
        out.evals = evals;
        out.receipt_sha256 = context_selector::sha256_hex(
            out.status + "|" + out.relation_sequence + "|" + out.resolved_seed +
            "|" + std::to_string(evals));
        return out;
    }
    out.selected_ids.clear();
    out.tokens = 0;
    out.bytes = 0;
    for (size_t r : chosen->recs) {
        out.selected_ids.push_back(records[r].id);
        out.tokens += rec_tokens[r];
        out.bytes += records[r].text.size();
    }
    const std::string chosen_endpoint = chosen->nodes.back();

    // First independent verifier over selected evidence.
    const ChainVerdict verdict =
        verify_chain(records, out.selected_ids, seed, query.hops);
    if (config.verify_chain) {
        if (verdict.unique) {
            out.ok = true;
            out.verified = true;
            out.answer = verdict.answer;
            out.status = "OK";
        } else {
            out.ok = false;
            out.verified = false;
            out.answer.clear();
            out.status = verdict.reason;
        }
    } else {
        if (!verdict.endpoints.empty()) {
            out.ok = true;
            out.verified = false;
            out.answer = verdict.endpoints.front();
            out.status = "OK";
        } else {
            out.status = "NODATA:no-path";
        }
    }

    // Ambiguity / completeness / conflict gate.
    bool gate_pass = true;
    std::string gate_reason;
    std::vector<std::string> hints;
    EndpointInfo epinfo;
    if (config.graph_gate != GraphGateMode::None) {
        if (config.graph_gate == GraphGateMode::LocalAmbiguity) {
            // Local path-node window: inspect every allowed outgoing edge at
            // each selected path node, and use viability + bounded local search
            // to see if an alternate branch reaches a different terminal.
            bool ambiguous = false;
            bool incomplete = false;
            std::set<std::string> local_endpoints;
            local_endpoints.insert(chosen_endpoint);
            for (uint32_t d = 0; d < query.hops && !ambiguous && !incomplete; ++d) {
                const std::string & node = chosen->nodes[d];
                const auto & edges = edges_for(d, node);
                for (const GraphEdge & e : edges) {
                    ++epinfo.evals;
                    if (d + 1 < chosen->nodes.size() &&
                        e.obj == chosen->nodes[d + 1] &&
                        e.rec == chosen->recs[d])
                        continue;
                    if (!is_viable(d + 1, e.obj)) continue;
                    // Bounded DFS over remaining layers from this local edge.
                    std::vector<GraphPath> stack;
                    GraphPath st;
                    st.node = e.obj;
                    st.nodes.assign(chosen->nodes.begin(),
                                    chosen->nodes.begin() + static_cast<long>(d) + 1);
                    st.nodes.push_back(e.obj);
                    st.recs = {e.rec};
                    stack.push_back(std::move(st));
                    uint32_t local_paths = 0;
                    while (!stack.empty() && !incomplete && !ambiguous) {
                        GraphPath cur = std::move(stack.back());
                        stack.pop_back();
                        const uint32_t consumed =
                            d + static_cast<uint32_t>(cur.recs.size());
                        if (consumed == query.hops) {
                            ++local_paths;
                            local_endpoints.insert(cur.node);
                            if (cur.node != chosen_endpoint) ambiguous = true;
                            if (local_paths > 256) incomplete = true;
                            continue;
                        }
                        const auto & ne = edges_for(consumed, cur.node);
                        for (const GraphEdge & ee : ne) {
                            ++epinfo.evals;
                            if (!is_viable(consumed + 1, ee.obj)) continue;
                            if (std::find(cur.nodes.begin(), cur.nodes.end(), ee.obj) !=
                                cur.nodes.end())
                                continue;
                            GraphPath nx = cur;
                            nx.nodes.push_back(ee.obj);
                            nx.recs.push_back(ee.rec);
                            nx.node = ee.obj;
                            stack.push_back(std::move(nx));
                            if (stack.size() > 512) {
                                incomplete = true;
                                break;
                            }
                        }
                    }
                }
            }
            out.endpoints = static_cast<uint32_t>(local_endpoints.size());
            if (incomplete) {
                gate_pass = false;
                gate_reason = "local-window-incomplete";
                out.status = "NODATA:incomplete-graph-search";
            } else if (ambiguous) {
                gate_pass = false;
                gate_reason = "local-window-ambiguous";
                out.status = "NODATA:ambiguous-chain";
            } else {
                gate_reason = "local-window-unique";
                out.endpoints = 1;
            }
            if (!gate_pass) {
                hints.assign(local_endpoints.begin(), local_endpoints.end());
            }
        } else if (config.graph_gate == GraphGateMode::EndpointSetDp) {
            // MR3 layered endpoint-set DP over exact relation layers. Walk
            // endpoint set is a superset of the simple-path endpoint set; if it
            // is a singleton AND a chosen simple path exists ending there, the
            // simple endpoint set is certified unique. Layer disjointness makes
            // the walk set exact for hints/completeness in acyclic layer graphs.
            out.endpoint_dp_used = true;
            std::vector<std::set<std::string>> layers(query.hops + 1);
            layers[0].insert(seed);
            bool dp_trunc = false;
            uint64_t dp_evals = 0;
            const size_t state_cap =
                std::max<size_t>(1u, config.graph_dp_max_states);
            for (uint32_t d = 0; d < query.hops && !dp_trunc; ++d) {
                for (const std::string & node : layers[d]) {
                    const auto & edges = edges_for(d, node);
                    for (const GraphEdge & e : edges) {
                        ++dp_evals;
                        layers[d + 1].insert(e.obj);
                        if (layers[d + 1].size() > state_cap) {
                            dp_trunc = true;
                            break;
                        }
                    }
                    if (dp_trunc) break;
                }
            }
            epinfo.evals += dp_evals;
            bool layers_disjoint = !dp_trunc;
            for (uint32_t a = 0; a <= query.hops && layers_disjoint; ++a) {
                for (uint32_t b = a + 1; b <= query.hops; ++b) {
                    for (const std::string & x : layers[a]) {
                        if (layers[b].count(x)) {
                            layers_disjoint = false;
                            break;
                        }
                    }
                    if (!layers_disjoint) break;
                }
            }
            const auto & dp_eps = layers[query.hops];
            out.endpoint_dp_exact = !dp_trunc && layers_disjoint;
            if (!dp_trunc) {
                for (const std::string & ep : dp_eps)
                    epinfo.best_score[ep] = 1.0;
            }
            out.endpoints = static_cast<uint32_t>(dp_eps.size());
            if (dp_trunc) {
                gate_pass = false;
                gate_reason = "dp-state-truncated";
                out.status = "NODATA:incomplete-graph-search";
                out.frontier_complete = false;
            } else if (dp_eps.empty()) {
                gate_pass = false;
                gate_reason = "endpoint-set-empty-dp";
                out.status = "NODATA:no-chain";
                out.frontier_complete = true;
            } else if (dp_eps.size() == 1) {
                const std::string unique_ep = *dp_eps.begin();
                if (out.answer != unique_ep || chosen_endpoint != unique_ep) {
                    gate_pass = false;
                    gate_reason = "selected-answer-mismatch-unique-endpoint";
                    out.status = "NODATA:cross-evidence-conflict";
                } else {
                    gate_reason = "unique-endpoint-dp";
                    out.endpoint_margin = 1.0;
                    out.confidence = 1.0;
                    out.frontier_complete = true;
                }
            } else if (out.endpoint_dp_exact) {
                // Exact simple-path endpoint set (layer-disjoint graph).
                gate_pass = false;
                gate_reason = "multiple-endpoints-dp";
                out.status = "NODATA:ambiguous-chain";
                out.frontier_complete = true;
                for (const std::string & ep : dp_eps) hints.push_back(ep);
            } else {
                // Walk set may over-approximate simple paths (cycles). Fall
                // back to bounded simple-path enumeration for exactness.
                EndpointInfo simple = collect_endpoints(config.graph_gate_max_paths);
                simple.evals += dp_evals;
                epinfo = simple;
                out.frontier_complete = !simple.truncated;
                out.endpoints = static_cast<uint32_t>(simple.best_score.size());
                if (simple.truncated) {
                    gate_pass = false;
                    gate_reason = "endpoint-search-truncated";
                    out.status = "NODATA:incomplete-graph-search";
                } else if (simple.best_score.empty()) {
                    gate_pass = false;
                    gate_reason = "endpoint-set-empty";
                    out.status = "NODATA:no-chain";
                } else if (simple.best_score.size() == 1) {
                    const std::string & unique_ep =
                        simple.best_score.begin()->first;
                    if (out.answer != unique_ep ||
                        chosen_endpoint != unique_ep) {
                        gate_pass = false;
                        gate_reason =
                            "selected-answer-mismatch-unique-endpoint";
                        out.status = "NODATA:cross-evidence-conflict";
                    } else {
                        gate_reason = "unique-endpoint";
                        out.endpoint_margin = 1.0;
                        out.confidence = 1.0;
                    }
                } else {
                    gate_pass = false;
                    gate_reason = "multiple-endpoints";
                    out.status = "NODATA:ambiguous-chain";
                    out.frontier_complete = true;
                    std::vector<std::string> eps;
                    for (const auto & kv : simple.best_score)
                        eps.push_back(kv.first);
                    std::sort(eps.begin(), eps.end());
                    hints.assign(eps.begin(), eps.end());
                }
            }
        } else {
            // EndpointAmbiguity / SoftMargin: bounded full endpoint set.
            epinfo = collect_endpoints(config.graph_gate_max_paths);
            out.frontier_complete = !epinfo.truncated;
            out.endpoints = static_cast<uint32_t>(epinfo.best_score.size());
            if (epinfo.truncated) {
                gate_pass = false;
                gate_reason = "endpoint-search-truncated";
                out.status = "NODATA:incomplete-graph-search";
            } else if (epinfo.best_score.empty()) {
                gate_pass = false;
                gate_reason = "endpoint-set-empty";
                out.status = "NODATA:no-chain";
            } else if (epinfo.best_score.size() == 1) {
                const std::string & unique_ep = epinfo.best_score.begin()->first;
                if (out.answer != unique_ep) {
                    gate_pass = false;
                    gate_reason = "selected-answer-mismatch-unique-endpoint";
                    out.status = "NODATA:cross-evidence-conflict";
                } else {
                    gate_reason = "unique-endpoint";
                    out.endpoint_margin = 1.0;
                    out.confidence = 1.0;
                }
            } else {
                // More than one reachable endpoint.
                std::vector<std::pair<double, std::string>> ranked;
                for (const auto & kv : epinfo.best_score)
                    ranked.push_back({kv.second, kv.first});
                std::sort(ranked.begin(), ranked.end(),
                          [](const auto & a, const auto & b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
                const double b1 = ranked[0].first;
                const double b2 = ranked[1].first;
                const double margin = (b1 - b2) / (std::fabs(b1) + 1e-9);
                out.endpoint_margin = margin;
                hints.clear();
                for (const auto & rk : ranked) hints.push_back(rk.second);
                if (config.graph_gate == GraphGateMode::SoftMargin &&
                    config.graph_min_margin < 2.0 &&
                    margin >= config.graph_min_margin &&
                    out.answer == ranked[0].second) {
                    gate_reason = "soft-margin-accepted";
                    out.confidence = clamp01(margin);
                    out.frontier_complete = true;
                } else {
                    gate_pass = false;
                    gate_reason = "multiple-endpoints";
                    out.status = "NODATA:ambiguous-chain";
                    out.frontier_complete = true;
                }
            }
        }
    }

    // MR3 path-evidence claim-conflict gate: if any record on the chosen path
    // internally contains conflicting claims for a (subject,relation), or two
    // chosen records conflict, or the chosen record's source-provenance
    // signature (line N of path) has conflicting active objects elsewhere in
    // the graph, abstain fail-closed even when the graph has a unique endpoint.
    if (config.graph_conflict_gate && gate_pass) {
        bool path_conflict = false;
        std::map<std::pair<std::string, std::string>, std::set<std::string>>
            path_claims;
        for (size_t r : chosen->recs) {
            if (r < conflict_rec.size() && conflict_rec[r]) {
                path_conflict = true;
                break;
            }
            if (query.as_of != 0 && records[r].timestamp > query.as_of) continue;
            for (const Triple & t : record_triples[r]) {
                if (t.subject.empty() || t.relation.empty() || t.object.empty())
                    continue;
                auto & objs = path_claims[{t.subject, t.relation}];
                objs.insert(t.object);
                if (objs.size() > 1) {
                    path_conflict = true;
                    break;
                }
            }
            if (path_conflict) break;
        }
        if (!path_conflict) {
            // Provenance-keyed active contradiction check.
            std::map<std::tuple<std::string, std::string, std::string>,
                     std::set<std::string>>
                prov_claims;
            for (size_t i = 0; i < records.size(); ++i) {
                if (records[i].quarantine || stale_rec[i]) continue;
                if (query.as_of != 0 && records[i].timestamp > query.as_of)
                    continue;
                const std::string sig = extract_provenance_sig(records[i].text);
                if (sig.empty()) continue;
                for (const Triple & t : record_triples[i]) {
                    if (t.subject.empty() || t.relation.empty() || t.object.empty())
                        continue;
                    prov_claims[{t.subject, t.relation, sig}].insert(t.object);
                }
            }
            for (size_t ri = 0; ri < chosen->recs.size() && !path_conflict; ++ri) {
                const size_t r = chosen->recs[ri];
                if (r >= records.size()) continue;
                const std::string sig = extract_provenance_sig(records[r].text);
                if (sig.empty()) continue;
                for (const Triple & t : record_triples[r]) {
                    if (t.subject.empty() || t.relation.empty() || t.object.empty())
                        continue;
                    auto pit = prov_claims.find({t.subject, t.relation, sig});
                    if (pit != prov_claims.end() && pit->second.size() > 1) {
                        path_conflict = true;
                        break;
                    }
                }
            }
        }
        if (path_conflict) {
            out.path_claim_conflict = true;
            gate_pass = false;
            gate_reason = "path-claim-conflict";
            out.status = "NODATA:conflicting-evidence";
            if (hints.empty() && config.graph_abstain_with_hint) {
                std::vector<std::string> eps;
                for (const auto & kv : epinfo.best_score)
                    eps.push_back(kv.first);
                if (eps.empty()) eps.push_back(chosen_endpoint);
                std::sort(eps.begin(), eps.end());
                hints.assign(eps.begin(), eps.end());
            }
        }
    }

    // Conflict detection on selected evidence + second independent verifier.
    bool second_ok = false;
    if (config.second_verifier) {
        const ChainVerdict v2 =
            verify_chain_second(records, out.selected_ids, seed, query.hops);
        second_ok = v2.unique && verdict.unique && v2.answer == verdict.answer;
        out.second_verifier_ok = second_ok;
        if (gate_pass && !second_ok) {
            gate_pass = false;
            gate_reason = (v2.reason == "NODATA:conflicting-evidence")
                              ? "second-verifier-conflict"
                              : "second-verifier-disagree";
            out.status = "NODATA:cross-evidence-conflict";
        }
    }

    out.gate_reason = gate_reason;
    if (!gate_pass) {
        out.ok = false;
        out.verified = false;
        out.answer.clear();
        if (config.graph_abstain_with_hint && !hints.empty()) {
            out.abstain_hints = hints;
        }
    } else if (out.ok) {
        out.verified = config.verify_chain;
        if (out.confidence == 0.0 && epinfo.best_score.empty()) out.confidence = 1.0;
    }
    if (gate_pass && out.ok) {
        // Recompute confidence with all verifiers agreeing.
        out.confidence = std::max(out.confidence, second_ok ? 1.0 : 0.5);
    }
    out.evals = evals + epinfo.evals;
    out.receipt_sha256 = context_selector::sha256_hex(
        out.status + "|" + out.answer + "|" + join_ids(out.selected_ids) + "|" +
        std::to_string(out.tokens) + "|" + std::to_string(evals) + "|" +
        out.relation_sequence + "|" + out.resolved_seed);
    return out;
}

} // namespace

RouteResult route(const std::vector<Record> & records,
                  const Query & query,
                  const Config & config) {
    RouteResult out;
    if (records.empty() || query.embedding.empty() || query.token_budget == 0 ||
        query.item_budget == 0) {
        out.status = "NODATA:empty-input";
        return out;
    }
    Query qeff = query;
    if (!config.graph_honor_as_of) {
        qeff.as_of = 0;
    } else if (qeff.as_of == 0 && config.graph_parse_as_of) {
        qeff.as_of = parse_as_of_question(qeff.question);
    }
    const bool temporal_cut = config.graph_honor_as_of && qeff.as_of != 0;

    // Cache parsed triples once and apply optional stale/updated resolution.
    std::vector<std::vector<Triple>> record_triples(records.size());
    for (size_t i = 0; i < records.size(); ++i) {
        if (records[i].quarantine) continue;
        if (temporal_cut && records[i].timestamp > qeff.as_of) continue;
        record_triples[i] = parse_triples(records[i].text);
    }
    std::vector<bool> stale_rec(records.size(), false);
    if (config.stale_policy == StalePolicy::ExcludeSuperseded) {
        std::map<std::pair<std::string, std::string>,
                 std::map<std::string, uint64_t>> best;
        for (size_t i = 0; i < records.size(); ++i) {
            if (records[i].quarantine) continue;
            for (const Triple & t : record_triples[i]) {
                auto & m = best[{t.subject, t.relation}];
                auto it = m.find(t.object);
                if (it == m.end() || records[i].timestamp > it->second) {
                    m[t.object] = records[i].timestamp;
                }
            }
        }
        for (size_t i = 0; i < records.size(); ++i) {
            if (records[i].quarantine) continue;
            for (const Triple & t : record_triples[i]) {
                const auto & m = best[{t.subject, t.relation}];
                for (const auto & kv : m) {
                    if (kv.first != t.object &&
                        kv.second > records[i].timestamp) {
                        stale_rec[i] = true;
                    }
                }
            }
        }
    }

    // Phase-2 MR2 graph candidate branch. Legacy path below is untouched when
    // graph_candidates == Off (N5/MR1 compatibility).
    if (config.graph_candidates != GraphCandidateMode::Off) {
        return run_graph_route(records, record_triples, stale_rec, qeff, config);
    }

    const uint32_t rounds = config.use_hop_expansion
                                ? std::max(1u, config.max_hops)
                                : 1u;
    const uint32_t beam = std::max(1u, config.beam_per_hop);
    const uint32_t expand_n = std::min(beam, std::max(1u, config.expansion_candidates));

    SparseVector active = context_selector::canonicalize_sparse(query.embedding);
    std::vector<double> best_score(records.size(), -1.0);
    std::vector<bool> in_pool(records.size(), false);
    std::vector<std::string> pool_ids;
    uint64_t evals = 0;
    uint32_t expansions = 0;
    uint32_t hops_used = 0;
    std::set<std::string> expanded_entities;
    expanded_entities.insert(query.seed_entity);

    for (uint32_t round = 0; round < rounds; ++round) {
        hops_used = round + 1;
        std::vector<std::pair<double, size_t>> ranked;
        ranked.reserve(records.size());
        for (size_t i = 0; i < records.size(); ++i) {
            if (records[i].quarantine || stale_rec[i]) {
                continue;
            }
            if (temporal_cut && records[i].timestamp > qeff.as_of) continue;
            const double s = context_selector::sparse_cosine(active, records[i].embedding);
            ++evals;
            if (s > best_score[i]) {
                best_score[i] = s;
            }
            ranked.push_back({s, i});
        }
        std::sort(ranked.begin(), ranked.end(),
                  [&](const auto & a, const auto & b) {
                      if (a.first != b.first) return a.first > b.first;
                      return records[a.second].id < records[b.second].id;
                  });
        for (size_t k = 0; k < ranked.size() && k < beam; ++k) {
            const size_t idx = ranked[k].second;
            if (!in_pool[idx]) {
                in_pool[idx] = true;
                pool_ids.push_back(records[idx].id);
            }
        }
        if (!config.use_hop_expansion || round + 1 >= rounds) {
            continue;
        }
        SparseVector add;
        uint32_t added = 0;
        const double decay = std::pow(config.hop_decay, static_cast<double>(round));
        for (size_t k = 0; k < ranked.size() && k < expand_n; ++k) {
            const Record & rec = records[ranked[k].second];
            for (const std::string & ent : extract_entities(rec.text)) {
                if (added >= config.expansion_max_terms) break;
                if (!expanded_entities.insert(ent).second) continue;
                add.push_back({token_feature(ent), config.expansion_weight * decay});
                ++added;
                ++expansions;
            }
            if (added >= config.expansion_max_terms) break;
        }
        if (!add.empty()) {
            // Hop-focused query: focus the next round on newly discovered
            // frontier entities instead of letting the seed/old terms dominate.
            // Ablation (frontier_focus=false): accumulate terms instead.
            if (config.frontier_focus) {
                active = context_selector::canonicalize_sparse(add);
            } else {
                SparseVector merged = active;
                merged.insert(merged.end(), add.begin(), add.end());
                active = context_selector::canonicalize_sparse(merged);
            }
        }
    }

    // Chain-connectivity score from the pool text graph only (no labels):
    // records lying on longer simple paths from the seed get higher structural
    // weight than dead-end decoys.
    std::unordered_map<std::string, size_t> by_id;
    for (size_t i = 0; i < records.size(); ++i) by_id[records[i].id] = i;
    std::map<std::string, std::vector<std::pair<std::string, size_t>>> pool_adj;
    std::vector<std::vector<Triple>> pool_triples(pool_ids.size());
    std::unordered_map<std::string, size_t> pool_pos;
    for (size_t i = 0; i < pool_ids.size(); ++i) pool_pos[pool_ids[i]] = i;
    for (size_t i = 0; i < pool_ids.size(); ++i) {
        auto it = by_id.find(pool_ids[i]);
        if (it == by_id.end()) continue;
        pool_triples[i] = parse_triples(records[it->second].text);
        for (const Triple & t : pool_triples[i]) {
            pool_adj[t.subject].push_back({t.object, i});
        }
    }
    std::vector<double> max_path_len(pool_ids.size(), 0.0);
    std::set<std::string> on_path;
    auto walk = [&](auto && self, const std::string & node, uint32_t depth,
                    uint32_t path_len_total, std::vector<size_t> & used) -> void {
        if (depth >= query.hops) {
            for (size_t idx : used) {
                if (static_cast<double>(path_len_total) > max_path_len[idx]) {
                    max_path_len[idx] = static_cast<double>(path_len_total);
                }
            }
            return;
        }
        auto it = pool_adj.find(node);
        if (it == pool_adj.end()) return;
        for (const auto & edge : it->second) {
            if (on_path.count(edge.first)) continue;
            on_path.insert(edge.first);
            used.push_back(edge.second);
            self(self, edge.first, depth + 1, path_len_total + 1, used);
            used.pop_back();
            on_path.erase(edge.first);
        }
    };
    std::vector<size_t> used_edges;
    on_path.insert(query.seed_entity);
    walk(walk, query.seed_entity, 0, 0, used_edges);
    on_path.clear();

    // Build selector candidates from the evidence pool only.
    context_selector::SelectRequest req;
    req.query = active;
    req.config = config.selector;
    req.config.token_budget = query.token_budget;
    req.config.item_budget = query.item_budget;
    for (const std::string & id : pool_ids) {
        auto it = by_id.find(id);
        if (it == by_id.end()) continue;
        const size_t idx = it->second;
        const Record & rec = records[idx];
        context_selector::Candidate c;
        c.id = rec.id;
        c.content = rec.text;
        c.embedding = rec.embedding;
        c.tokens = rec.tokens;
        c.importance = clamp01(rec.importance);
        c.freshness = 0.5;
        const double cos = clamp01(context_selector::sparse_cosine(active, rec.embedding));
        double chain_w = 0.0;
        auto pit = pool_pos.find(rec.id);
        if (config.use_chain_connectivity && pit != pool_pos.end() &&
            query.hops > 0) {
            chain_w = clamp01(max_path_len[pit->second] / static_cast<double>(query.hops));
        }
        c.relevance = clamp01(0.5 * cos + 0.5 * chain_w);
        const std::vector<Triple> triples = parse_triples(rec.text);
        c.fact_id = triples.empty() ? rec.id : triples.front().subject;
        if (config.use_structural_selection) {
            // Selector coverage uses the structural source-fact term only, so
            // filler-word novelty and object-token churn in decoys cannot buy
            // coverage gain; distinct fact sources are rewarded.
            SparseVector entity_emb;
            if (!triples.empty()) {
                entity_emb.push_back({token_feature(std::string("FACT:") + triples.front().subject), 1.0});
            } else {
                entity_emb.push_back({token_feature(std::string("REC:") + rec.id), 1.0});
            }
            c.embedding = context_selector::canonicalize_sparse(entity_emb);
        } else {
            c.embedding = rec.embedding;
        }
        req.candidates.push_back(std::move(c));
    }
    out.pool_ids = pool_ids;
    out.evals = evals;
    out.hops_used = hops_used;
    out.expansions = expansions;

    const context_selector::SelectionResult sel = context_selector::select(req);
    if (sel.status != context_selector::Status::Ok) {
        out.status = std::string("NODATA:selector:") +
                     context_selector::status_reason(sel.status);
        out.receipt_sha256 = context_selector::sha256_hex(
            out.status + "|" + join_ids(out.pool_ids) + "|" +
            std::to_string(evals));
        return out;
    }
    for (const context_selector::SelectionItem & item : sel.selected) {
        out.selected_ids.push_back(item.id);
        auto it = by_id.find(item.id);
        if (it != by_id.end()) {
            const Record & rec = records[it->second];
            out.tokens += rec.tokens != 0
                              ? rec.tokens
                              : context_selector::estimate_tokens(rec.text, 4);
            out.bytes += rec.text.size();
        }
    }

    const ChainVerdict verdict =
        verify_chain(records, out.selected_ids, query.seed_entity, query.hops);
    if (config.verify_chain) {
        if (verdict.unique) {
            out.ok = true;
            out.verified = true;
            out.answer = verdict.answer;
            out.status = "OK";
        } else {
            out.ok = false;
            out.verified = false;
            out.answer.clear();
            out.status = verdict.reason;
        }
    } else {
        // Ablation: unverified first-path reader (same selected context).
        if (!verdict.endpoints.empty()) {
            out.ok = true;
            out.verified = false;
            out.answer = verdict.endpoints.front();
            out.status = "OK";
        } else {
            out.status = "NODATA:no-path";
        }
    }
    out.receipt_sha256 = context_selector::sha256_hex(
        out.status + "|" + out.answer + "|" + join_ids(out.selected_ids) + "|" +
        std::to_string(out.tokens) + "|" + std::to_string(evals) + "|" +
        std::to_string(expansions));
    return out;
}

} // namespace memory_chain
} // namespace cyber_llama
