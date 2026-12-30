// P2-MR2 real-corpus memory-router graph/gate matched-control R&D driver.
// Evaluates relation-aware graph candidate search (BFS/beam/PPR), query
// decomposition, seed/path resolution, ambiguity/completeness/conflict gates
// and an independent second verifier on the P2-MR1 real corpus plus new harder
// held-out queries, with prior P2-MR1 arms, ablations, ceilings and matched
// random/shuffled-edge controls. Deterministic classical CPU; no live call here.

#include "cyber_llama/context_selector.hpp"
#include "cyber_llama/memory_chain_router.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace cyber_llama;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed + 0x9e3779b97f4a7c15ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    uint64_t range(uint64_t n) { return n == 0 ? 0 : next() % n; }
};

std::string jesc(const std::string & s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o.push_back(c);
                }
        }
    }
    return o;
}

std::string fmt(double x, int prec = 6) {
    if (!std::isfinite(x)) return "null";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << x;
    return oss.str();
}

double log_comb(int64_t n, int64_t k) {
    return std::lgamma(static_cast<double>(n) + 1.0) -
           std::lgamma(static_cast<double>(k) + 1.0) -
           std::lgamma(static_cast<double>(n - k) + 1.0);
}

double mcnemar_exact_two_sided(int64_t b, int64_t c) {
    const int64_t n = b + c;
    if (n == 0) return 1.0;
    const int64_t m = std::min(b, c);
    double sum = 0.0;
    for (int64_t k = 0; k <= m; ++k) {
        sum += std::exp(log_comb(n, k) - static_cast<double>(n) * std::log(2.0));
    }
    double p = 2.0 * sum;
    if (p > 1.0) p = 1.0;
    return p;
}

struct Wilson { double lo = 0, hi = 0; };
Wilson wilson(double k, double n) {
    Wilson w;
    if (n <= 0) return w;
    const double z = 1.959963984540054;
    const double p = k / n;
    const double den = 1.0 + z * z / n;
    const double centre = (p + z * z / (2.0 * n)) / den;
    const double half = z * std::sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den;
    w.lo = std::max(0.0, centre - half);
    w.hi = std::min(1.0, centre + half);
    return w;
}

std::pair<double, double> bootstrap_ci(const std::vector<double> & vals, uint64_t seed) {
    if (vals.empty()) return {0.0, 0.0};
    const int B = 2000;
    Rng rng(seed);
    std::vector<double> means;
    means.reserve(B);
    const size_t n = vals.size();
    for (int b = 0; b < B; ++b) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += vals[rng.range(n)];
        means.push_back(sum / static_cast<double>(n));
    }
    std::sort(means.begin(), means.end());
    return {means[static_cast<size_t>(0.025 * B)], means[static_cast<size_t>(0.975 * B)]};
}

std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

std::vector<std::string> split_tabs(const std::string & line) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : line) {
        if (c == '\t') { out.push_back(cur); cur.clear(); }
        else if (c != '\r') cur.push_back(c);
    }
    out.push_back(cur);
    return out;
}

struct RecordRow {
    memory_chain::Record rec;
    std::string id;
    uint64_t tokens = 0;
};

struct QueryTask {
    std::string qid;
    int family = 0;
    std::string split;
    std::string repo;
    std::string seed;
    uint32_t hops = 2;
    uint64_t token_budget = 0;
    uint32_t item_budget = 0;
    std::string truth;
    std::string question;
    std::string witness_ids;
    std::string entity;
    memory_chain::SparseVector embedding;
};

struct FamInfo {
    const char * name;
    int hops;
    bool abstain;
};
const FamInfo kMr1Fams[6] = {
    {"R1_2hop_include", 2, false},
    {"R2_3hop_include", 3, false},
    {"R3_ambiguous_include", 2, true},
    {"R4_nochain_include", 2, true},
    {"R5_stale_update", 2, false},
    {"R6_commit_2hop", 2, false},
};
const FamInfo kMr2Fams[8] = {
    {"R7_hub_2hop_include", 2, false},
    {"R8_deep_3hop_include", 3, false},
    {"R9_deep_4hop_include", 4, false},
    {"R10_ambiguous_3hop_include", 3, true},
    {"R11_deadend_3hop_include", 3, true},
    {"R12_stale_3hop_update", 3, false},
    {"R13_decoy_indegree_include", 2, true},
    {"R14_commit_3hop", 3, false},
};
int g_num_families = 6;
int g_dataset = 0; // 0 = mr1 corpus queries, 1 = mr2 harder queries
const FamInfo & fam_info(int f) {
    return g_dataset == 0 ? kMr1Fams[f] : kMr2Fams[f];
}
const char * family_name(int f) { return (f >= 0 && f < g_num_families) ? fam_info(f).name : "?"; }
bool family_abstain(int f) { return (f >= 0 && f < g_num_families) && fam_info(f).abstain; }
int family_hops(int f) { return (f >= 0 && f < g_num_families) ? fam_info(f).hops : 2; }

enum ArmKind {
    AK_ROUTER = 0, AK_SEL_DIRECT, AK_TOPK, AK_RANDOM, AK_RECENCY,
    AK_HEADTRUNC, AK_UNIFORM, AK_NOMEMORY, AK_FULL, AK_RANDOM_PATH,
    AK_SHUFFLED_EDGES,
};
enum GraphVariant {
    GV_BFS_GATE = 0, GV_BEAM_GATE, GV_PPR_GATE, GV_BFS_LOCAL,
    GV_BFS_NOGATE, GV_BEAM_NOGATE, GV_BFS_NOSECOND, GV_BFS_NOSTALE,
    GV_BFS_NORELATION, GV_BFS_NOVERIFY, GV_SOFT_BASE = 50,
    GV_MR1_FULL = 100, GV_MR1_NOSTALE, GV_MR1_NOSTRUCT,
    GV_MR1_NOCHAIN, GV_MR1_NOFOCUS, GV_MR1_NOVERIFY,
};
struct ArmSpec {
    std::string name;
    ArmKind kind = AK_ROUTER;
    int variant = 0;
    double margin = 2.0;
};
std::vector<ArmSpec> build_arms() {
    std::vector<ArmSpec> v;
    auto add = [&](const std::string & n, ArmKind k, int var, double margin = 2.0) {
        ArmSpec a; a.name = n; a.kind = k; a.variant = var; a.margin = margin;
        v.push_back(a);
    };
    add("M-MR2-Bfs-Gate2", AK_ROUTER, GV_BFS_GATE);
    add("M-MR2-Beam-Gate2", AK_ROUTER, GV_BEAM_GATE);
    add("M-MR2-Ppr-Gate2", AK_ROUTER, GV_PPR_GATE);
    add("M-MR2-Bfs-LocalGate", AK_ROUTER, GV_BFS_LOCAL);
    add("M-MR2-Bfs-NoGate", AK_ROUTER, GV_BFS_NOGATE);
    add("M-MR2-Beam-NoGate", AK_ROUTER, GV_BEAM_NOGATE);
    add("M-MR2-Bfs-NoSecond", AK_ROUTER, GV_BFS_NOSECOND);
    add("M-MR2-Bfs-NoStale", AK_ROUTER, GV_BFS_NOSTALE);
    add("M-MR2-Bfs-NoRelation", AK_ROUTER, GV_BFS_NORELATION);
    add("M-MR2-Bfs-NoVerify", AK_ROUTER, GV_BFS_NOVERIFY);
    const double margins[] = {0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 1.00};
    for (int i = 0; i < 7; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "M-MR2-Soft-%.2f", margins[i]);
        add(buf, AK_ROUTER, GV_SOFT_BASE + i, margins[i]);
    }
    add("M-MR1-Full", AK_ROUTER, GV_MR1_FULL);
    add("V-MR1-NoStale", AK_ROUTER, GV_MR1_NOSTALE);
    add("V-MR1-NoStructure", AK_ROUTER, GV_MR1_NOSTRUCT);
    add("V-MR1-NoChainConnectivity", AK_ROUTER, GV_MR1_NOCHAIN);
    add("V-MR1-NoFocus", AK_ROUTER, GV_MR1_NOFOCUS);
    add("V-MR1-NoVerify", AK_ROUTER, GV_MR1_NOVERIFY);
    add("C-SelectorDirect", AK_SEL_DIRECT, 0);
    add("C-TopK", AK_TOPK, 0);
    add("C-Random", AK_RANDOM, 0);
    add("C-Recency", AK_RECENCY, 0);
    add("C-HeadTrunc", AK_HEADTRUNC, 0);
    add("C-Uniform", AK_UNIFORM, 0);
    add("C-NoMemory", AK_NOMEMORY, 0);
    add("C-Full", AK_FULL, 0);
    add("C-GraphRandomPath", AK_RANDOM_PATH, 0);
    add("C-ShuffledEdges", AK_SHUFFLED_EDGES, 0);
    return v;
}
const std::vector<ArmSpec> kArms = build_arms();
int num_arms() { return static_cast<int>(kArms.size()); }
const char * arm_name(int a) {
    return (a >= 0 && a < num_arms()) ? kArms[a].name.c_str() : "?";
}
bool arm_is_router(int a) { return a >= 0 && a < num_arms() && kArms[a].kind == AK_ROUTER; }

memory_chain::Config mhr_config(uint32_t hops) {
    memory_chain::Config c;
    c.max_hops = hops;
    c.beam_per_hop = 3;
    c.expansion_candidates = 2;
    c.expansion_max_terms = 6;
    c.expansion_weight = 1.0;
    c.hop_decay = 0.7;
    c.use_hop_expansion = true;
    c.verify_chain = true;
    c.use_structural_selection = true;
    c.use_chain_connectivity = true;
    c.frontier_focus = true;
    c.stale_policy = memory_chain::StalePolicy::ExcludeSuperseded;
    c.selector.relevance_weight = 1.0;
    c.selector.coverage_weight = 2.0;
    c.selector.importance_weight = 0.05;
    c.selector.freshness_weight = 0.0;
    c.selector.redundancy_penalty = 0.5;
    c.selector.near_dup_threshold = 0.95;
    return c;
}

memory_chain::Config arm_config(const ArmSpec & spec, uint32_t hops) {
    if (spec.variant >= GV_MR1_FULL) {
        memory_chain::Config c = mhr_config(hops);
        switch (spec.variant) {
            case GV_MR1_NOSTALE: c.stale_policy = memory_chain::StalePolicy::Off; break;
            case GV_MR1_NOSTRUCT: c.use_structural_selection = false; break;
            case GV_MR1_NOCHAIN: c.use_chain_connectivity = false; break;
            case GV_MR1_NOFOCUS: c.frontier_focus = false; break;
            case GV_MR1_NOVERIFY: c.verify_chain = false; break;
            default: break;
        }
        return c;
    }
    memory_chain::Config c = mhr_config(hops);
    c.graph_candidates = memory_chain::GraphCandidateMode::BfsRelation;
    c.graph_gate = memory_chain::GraphGateMode::EndpointAmbiguity;
    c.second_verifier = true;
    c.graph_filter_relation = true;
    c.graph_infer_relation = true;
    c.graph_seed_resolution = true;
    c.graph_local_context = false;
    c.graph_abstain_with_hint = true;
    c.graph_beam_width = 8;
    c.graph_max_paths = 1024;
    c.graph_gate_max_paths = 4096;
    c.graph_min_margin = 2.0;
    c.stale_policy = memory_chain::StalePolicy::ExcludeSuperseded;
    switch (spec.variant) {
        case GV_BFS_GATE: break;
        case GV_BEAM_GATE:
            c.graph_candidates = memory_chain::GraphCandidateMode::BeamRelation; break;
        case GV_PPR_GATE:
            c.graph_candidates = memory_chain::GraphCandidateMode::PprRelation; break;
        case GV_BFS_LOCAL:
            c.graph_gate = memory_chain::GraphGateMode::LocalAmbiguity;
            c.graph_local_context = true; break;
        case GV_BFS_NOGATE:
            c.graph_gate = memory_chain::GraphGateMode::None; break;
        case GV_BEAM_NOGATE:
            c.graph_candidates = memory_chain::GraphCandidateMode::BeamRelation;
            c.graph_gate = memory_chain::GraphGateMode::None; break;
        case GV_BFS_NOSECOND:
            c.second_verifier = false; break;
        case GV_BFS_NOSTALE:
            c.stale_policy = memory_chain::StalePolicy::Off; break;
        case GV_BFS_NORELATION:
            c.graph_filter_relation = false;
            c.graph_infer_relation = false; break;
        case GV_BFS_NOVERIFY:
            c.verify_chain = false;
            c.graph_gate = memory_chain::GraphGateMode::None;
            c.second_verifier = false; break;
        default:
            if (spec.variant >= GV_SOFT_BASE && spec.variant < GV_SOFT_BASE + 7) {
                c.graph_gate = memory_chain::GraphGateMode::SoftMargin;
                c.graph_min_margin = spec.margin;
            }
            break;
    }
    return c;
}

struct ArmRun {
    std::vector<std::string> ids;
    uint64_t tokens = 0;
    uint64_t bytes = 0;
    uint64_t evals = 0;
    bool budget_ok = true;
    bool gated_ok = false;
    std::string gated_answer;
    std::string gated_status;
    std::string route_receipt;
    // MR2 diagnostics
    int endpoints = 0;
    bool frontier_complete = true;
    bool second_ok = false;
    int hints = 0;
    double confidence = 0.0;
    double margin = 0.0;
    std::string gate_reason;
    std::string relation_sequence;
    std::string resolved_seed;
};

struct ControlCtx {
    const std::vector<RecordRow> * recs = nullptr;
    const std::vector<memory_chain::Record> * recs_plain = nullptr;
    const std::vector<memory_chain::Record> * scrambled_plain = nullptr;
    const std::map<std::string, size_t> * idx = nullptr;
    std::map<std::string, std::map<std::string, std::vector<std::pair<std::string, size_t>>>> adj_rel;
    std::map<std::string, std::vector<std::pair<std::string, size_t>>> adj_all;
    std::vector<std::string> known_relations;
    std::vector<bool> stale_rec;
};

std::string ids_digest(const std::vector<std::string> & ids) {
    std::string s;
    for (const auto & id : ids) { s += id; s.push_back('|'); }
    return context_selector::sha256_hex(s);
}

context_selector::SelectRequest selector_request(const std::vector<RecordRow> & recs,
                                                const QueryTask & q) {
    context_selector::SelectRequest req;
    req.query = q.embedding;
    req.config = mhr_config(q.hops).selector;
    req.config.token_budget = q.token_budget;
    req.config.item_budget = q.item_budget;
    for (const auto & rr : recs) {
        if (rr.rec.quarantine) continue;
        const auto & r = rr.rec;
        context_selector::Candidate c;
        c.id = r.id;
        c.content = r.text;
        c.embedding = r.embedding;
        c.tokens = r.tokens;
        c.importance = r.importance;
        c.freshness = 0.5;
        const auto triples = memory_chain::parse_triples(r.text);
        c.fact_id = triples.empty() ? r.id : triples.front().object;
        req.candidates.push_back(std::move(c));
    }
    return req;
}

// Deterministic random-path control: same relation-filtered graph and budget,
// random simple path choice per query (seeded by qid), viability-pruned like
// the graph search so it is a matched-compute random-choice control.
uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
    return h;
}

ArmRun run_random_path_control(const ControlCtx & ctx, const QueryTask & q) {
    ArmRun out;
    if (!ctx.recs || !ctx.recs_plain) return out;
    const auto & recs = *ctx.recs;
    std::vector<std::string> rels =
        memory_chain::infer_relation_sequence(q.question, ctx.known_relations, q.hops);
    if (rels.empty()) {
        out.gated_status = "NODATA:relation-uninferred";
        return out;
    }
    while (rels.size() < q.hops) rels.push_back(rels.back());
    if (rels.size() > q.hops) rels.resize(q.hops);
    // Backward viability over relation-filtered graph.
    std::set<std::string> all_entities;
    for (const auto & kv : ctx.adj_all) {
        all_entities.insert(kv.first);
        for (const auto & e : kv.second) all_entities.insert(e.first);
    }
    std::vector<std::map<std::string, bool>> viable(q.hops + 1);
    for (const auto & e : all_entities) viable[q.hops][e] = true;
    auto edges_at = [&](uint32_t d, const std::string & node) -> const std::vector<std::pair<std::string, size_t>> & {
        static const std::vector<std::pair<std::string, size_t>> empty;
        auto rit = ctx.adj_rel.find(rels[d]);
        if (rit == ctx.adj_rel.end()) return empty;
        auto sit = rit->second.find(node);
        if (sit == rit->second.end()) return empty;
        return sit->second;
    };
    for (int d = static_cast<int>(q.hops) - 1; d >= 0; --d) {
        for (const auto & node : all_entities) {
            for (const auto & e : edges_at(static_cast<uint32_t>(d), node)) {
                auto it = viable[static_cast<uint32_t>(d) + 1].find(e.first);
                if (it != viable[static_cast<uint32_t>(d) + 1].end() && it->second) {
                    viable[static_cast<uint32_t>(d)][node] = true;
                    break;
                }
            }
        }
    }
    Rng rng(fnv1a64(q.qid + "|random-path"));
    // Retry a few random paths if budget overrun/dead-end, deterministic.
    for (int attempt = 0; attempt < 32; ++attempt) {
        std::string node = q.seed;
        std::set<std::string> visited;
        visited.insert(node);
        ArmRun cand;
        bool ok = true;
        for (uint32_t d = 0; d < q.hops; ++d) {
            std::vector<std::pair<std::string, size_t>> options;
            for (const auto & e : edges_at(d, node)) {
                ++out.evals;
                if (ctx.stale_rec[e.second]) continue;
                if (visited.count(e.first)) continue;
                auto it = viable[d + 1].find(e.first);
                if (it == viable[d + 1].end() || !it->second) continue;
                options.push_back(e);
            }
            if (options.empty()) { ok = false; break; }
            const auto & pick = options[rng.range(options.size())];
            node = pick.first;
            visited.insert(node);
            cand.ids.push_back(recs[pick.second].rec.id);
            cand.tokens += recs[pick.second].tokens;
            cand.bytes += recs[pick.second].rec.text.size();
        }
        if (!ok) continue;
        if (cand.tokens <= q.token_budget && cand.ids.size() <= q.item_budget) {
            cand.budget_ok = true;
            cand.gated_status = "CONTROL";
            return cand;
        }
    }
    out.budget_ok = true;
    out.gated_status = "NODATA:random-path-budget";
    return out;
}

ArmRun run_arm(int arm, const ControlCtx & ctx, const QueryTask & q) {
    const auto & recs = *ctx.recs;
    const auto & recs_plain = *ctx.recs_plain;
    const auto & idx = *ctx.idx;
    const ArmSpec & spec = kArms[arm];
    ArmRun out;
    auto add_record = [&](size_t i) {
        const auto & rr = recs[i];
        out.ids.push_back(rr.rec.id);
        out.tokens += rr.tokens;
        out.bytes += rr.rec.text.size();
    };
    if (spec.kind == AK_ROUTER) {
        memory_chain::Query mq;
        mq.id = q.qid;
        mq.seed_entity = q.seed;
        mq.question = q.question;
        mq.embedding = q.embedding;
        mq.hops = q.hops;
        mq.token_budget = q.token_budget;
        mq.item_budget = q.item_budget;
        const auto res = memory_chain::route(recs_plain, mq, arm_config(spec, q.hops));
        out.ids = res.selected_ids;
        out.tokens = res.tokens;
        out.bytes = res.bytes;
        out.evals = res.evals;
        out.budget_ok = out.tokens <= q.token_budget;
        out.gated_ok = res.ok;
        out.gated_answer = res.answer;
        out.gated_status = res.status;
        out.route_receipt = res.receipt_sha256;
        out.endpoints = static_cast<int>(res.endpoints);
        out.frontier_complete = res.frontier_complete;
        out.second_ok = res.second_verifier_ok;
        out.hints = static_cast<int>(res.abstain_hints.size());
        out.confidence = res.confidence;
        out.margin = res.endpoint_margin;
        out.gate_reason = res.gate_reason;
        out.relation_sequence = res.relation_sequence;
        out.resolved_seed = res.resolved_seed;
        return out;
    }
    switch (spec.kind) {
        case AK_SEL_DIRECT: {
            const auto req = selector_request(recs, q);
            const auto res = context_selector::select(req);
            for (const auto & item : res.selected) {
                auto it = idx.find(item.id);
                if (it != idx.end()) add_record(it->second);
            }
            out.evals = recs.size();
            break;
        }
        case AK_TOPK: {
            const auto req = selector_request(recs, q);
            const auto res = context_selector::select_control(req, context_selector::Control::TopK);
            for (const auto & item : res.selected) {
                auto it = idx.find(item.id);
                if (it != idx.end()) add_record(it->second);
            }
            out.evals = recs.size();
            break;
        }
        case AK_RANDOM: {
            const auto req = selector_request(recs, q);
            const auto res = context_selector::select_control(req, context_selector::Control::Random);
            for (const auto & item : res.selected) {
                auto it = idx.find(item.id);
                if (it != idx.end()) add_record(it->second);
            }
            out.evals = recs.size();
            break;
        }
        case AK_RECENCY: {
            std::vector<size_t> order(recs.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (recs[a].rec.timestamp != recs[b].rec.timestamp)
                    return recs[a].rec.timestamp > recs[b].rec.timestamp;
                return recs[a].rec.id < recs[b].rec.id;
            });
            for (size_t i : order) {
                ++out.evals;
                const auto & rr = recs[i];
                if (rr.rec.quarantine) continue;
                if (out.ids.size() >= q.item_budget) continue;
                if (out.tokens + rr.tokens > q.token_budget) continue;
                add_record(i);
            }
            break;
        }
        case AK_HEADTRUNC: {
            for (size_t i = 0; i < recs.size(); ++i) {
                ++out.evals;
                const auto & rr = recs[i];
                if (rr.rec.quarantine) continue;
                if (out.ids.size() >= q.item_budget) break;
                if (out.tokens + rr.tokens > q.token_budget) break;
                add_record(i);
            }
            break;
        }
        case AK_UNIFORM: {
            const size_t N = recs.size();
            const size_t slots = std::min<size_t>(q.item_budget, N);
            for (size_t k = 0; k < slots; ++k) {
                const size_t pos = (k * N) / slots;
                ++out.evals;
                const auto & rr = recs[pos];
                if (rr.rec.quarantine) continue;
                if (out.tokens + rr.tokens > q.token_budget) continue;
                bool dup = false;
                for (const auto & id : out.ids) if (id == rr.rec.id) dup = true;
                if (dup) continue;
                add_record(pos);
            }
            break;
        }
        case AK_NOMEMORY: out.evals = 0; break;
        case AK_FULL: {
            for (size_t i = 0; i < recs.size(); ++i) {
                ++out.evals;
                const auto & rr = recs[i];
                if (rr.rec.quarantine) continue;
                add_record(i);
            }
            break;
        }
        case AK_RANDOM_PATH:
            out = run_random_path_control(ctx, q);
            break;
        case AK_SHUFFLED_EDGES: {
            memory_chain::Query mq;
            mq.id = q.qid;
            mq.seed_entity = q.seed;
            mq.question = q.question;
            mq.embedding = q.embedding;
            mq.hops = q.hops;
            mq.token_budget = q.token_budget;
            mq.item_budget = q.item_budget;
            const auto rose = memory_chain::route(*ctx.scrambled_plain, mq,
                                                  arm_config(kArms[0], q.hops));
            out.ids = rose.selected_ids;
            out.tokens = rose.tokens;
            out.bytes = rose.bytes;
            out.evals = rose.evals;
            out.gated_status = rose.status;
            out.gate_reason = "shuffled-edge-control";
            break;
        }
        default: break;
    }
    out.budget_ok = out.tokens <= q.token_budget;
    return out;
}

char outcome_code(int oc) { return oc == 0 ? 'S' : (oc == 1 ? 'A' : 'F'); }
int classify(const memory_chain::ChainVerdict & v, const std::string & truth) {
    if (!v.unique) return 1;
    if (!truth.empty() && v.answer == truth) return 0;
    return 2;
}

struct Row {
    size_t qi = 0;
    int arm = 0;
    int outcome = 1;
    int context_outcome = 1;
    int gated_outcome = -1;
    uint64_t tokens = 0, bytes = 0, evals = 0;
    uint32_t selected = 0;
    bool deterministic = true;
    bool budget_ok = true;
    std::string digest;
    double latency_ns = 0.0;
    int endpoints = 0;
    bool frontier_complete = true;
    bool second_ok = false;
    int hints = 0;
    double confidence = 0.0;
    double margin = 0.0;
    std::string gate_reason;
};

memory_chain::SparseVector make_query_embedding(const QueryTask & q) {
    std::vector<std::pair<std::string, double>> w;
    for (const auto & t : memory_chain::tokenize(q.question)) {
        w.push_back({t, 1.0});
    }
    w.push_back({q.seed, 2.0});
    return memory_chain::features_from_weighted(w);
}

std::vector<bool> compute_stale_flags(const std::vector<memory_chain::Record> & recs) {
    std::vector<std::vector<memory_chain::Triple>> triples(recs.size());
    for (size_t i = 0; i < recs.size(); ++i) {
        if (!recs[i].quarantine) triples[i] = memory_chain::parse_triples(recs[i].text);
    }
    std::map<std::pair<std::string, std::string>, std::map<std::string, uint64_t>> best;
    for (size_t i = 0; i < recs.size(); ++i) {
        if (recs[i].quarantine) continue;
        for (const auto & t : triples[i]) {
            auto & m = best[{t.subject, t.relation}];
            auto it = m.find(t.object);
            if (it == m.end() || recs[i].timestamp > it->second)
                m[t.object] = recs[i].timestamp;
        }
    }
    std::vector<bool> stale(recs.size(), false);
    for (size_t i = 0; i < recs.size(); ++i) {
        if (recs[i].quarantine) continue;
        for (const auto & t : triples[i]) {
            const auto & m = best[{t.subject, t.relation}];
            for (const auto & kv : m) {
                if (kv.first != t.object && kv.second > recs[i].timestamp)
                    stale[i] = true;
            }
        }
    }
    return stale;
}

std::vector<memory_chain::Record> build_scrambled_edges(
    const std::vector<memory_chain::Record> & recs) {
    std::set<std::string> ents;
    for (const auto & r : recs) {
        if (r.quarantine) continue;
        for (const auto & t : memory_chain::parse_triples(r.text)) {
            ents.insert(t.subject); ents.insert(t.object);
        }
    }
    std::vector<std::string> ent_vec(ents.begin(), ents.end());
    std::vector<memory_chain::Record> out = recs;
    if (ent_vec.empty()) return out;
    Rng rng(0x5A17ED6E5ull);
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i].quarantine) continue;
        auto tr = memory_chain::parse_triples(out[i].text);
        if (tr.empty()) continue;
        std::ostringstream nt;
        for (const auto & t : tr) {
            const std::string & new_obj = ent_vec[rng.range(ent_vec.size())];
            nt << "FACT " << t.subject << " " << t.relation << " " << new_obj
               << " . shuffled-edge-structure-control";
        }
        out[i].text = nt.str();
        out[i].tokens = context_selector::estimate_tokens(out[i].text, 4);
        out[i].embedding =
            memory_chain::features_from_tokens(memory_chain::tokenize(out[i].text));
    }
    return out;
}

ControlCtx build_control_ctx(const std::vector<RecordRow> & recs,
                             const std::vector<memory_chain::Record> & plain,
                             const std::vector<memory_chain::Record> & scrambled,
                             const std::map<std::string, size_t> & idx) {
    ControlCtx ctx;
    ctx.recs = &recs;
    ctx.recs_plain = &plain;
    ctx.scrambled_plain = &scrambled;
    ctx.idx = &idx;
    ctx.stale_rec = compute_stale_flags(plain);
    std::set<std::string> rels;
    for (size_t i = 0; i < plain.size(); ++i) {
        if (plain[i].quarantine || ctx.stale_rec[i]) continue;
        for (const auto & t : memory_chain::parse_triples(plain[i].text)) {
            if (t.subject.empty() || t.relation.empty() || t.object.empty()) continue;
            rels.insert(t.relation);
            ctx.adj_rel[t.relation][t.subject].push_back({t.object, i});
            ctx.adj_all[t.subject].push_back({t.object, i});
        }
    }
    auto esort = [&](std::vector<std::pair<std::string, size_t>> & v) {
        std::sort(v.begin(), v.end(), [&](const auto & a, const auto & b) {
            if (a.first != b.first) return a.first < b.first;
            return plain[a.second].id < plain[b.second].id;
        });
    };
    for (auto & rk : ctx.adj_rel)
        for (auto & sk : rk.second) esort(sk.second);
    for (auto & kv : ctx.adj_all) esort(kv.second);
    ctx.known_relations.assign(rels.begin(), rels.end());
    return ctx;
}

} // namespace

int main(int argc, char ** argv) {
    std::string corpus_path = "/tmp/opencode/w13_nextgen_p2mr2/data/corpus.tsv";
    std::string queries_path = "/tmp/opencode/w13_nextgen_p2mr2/data/mr1_queries.tsv";
    std::string out_path;
    std::string split_filter = "all";
    std::string live_prompts_dir;
    std::string dataset = "mr1";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--corpus") corpus_path = next();
        else if (a == "--queries") queries_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--split") split_filter = next();
        else if (a == "--live-prompts-out") live_prompts_dir = next();
        else if (a == "--dataset") dataset = next();
    }
    g_dataset = (dataset == "mr2") ? 1 : 0;
    g_num_families = (dataset == "mr2") ? 8 : 6;
    using clock = std::chrono::steady_clock;
    const auto t_start = clock::now();

    const std::string corpus_text = read_file(corpus_path);
    const std::string queries_text = read_file(queries_path);

    // Load corpus.
    std::vector<RecordRow> recs;
    std::map<std::string, size_t> idx;
    {
        std::istringstream iss(corpus_text);
        std::string line;
        bool header = true;
        while (std::getline(iss, line)) {
            if (header) { header = false; continue; }
            if (line.empty()) continue;
            auto f = split_tabs(line);
            if (f.size() < 5) continue;
            memory_chain::Record r;
            r.id = f[0];
            r.timestamp = std::strtoull(f[1].c_str(), nullptr, 10);
            r.importance = std::strtod(f[2].c_str(), nullptr);
            r.quarantine = (f[3] == "1");
            r.text = f[4];
            r.tokens = context_selector::estimate_tokens(r.text, 4);
            r.embedding = memory_chain::features_from_tokens(memory_chain::tokenize(r.text));
            RecordRow rr;
            rr.rec = std::move(r);
            rr.id = rr.rec.id;
            rr.tokens = rr.rec.tokens;
            idx[rr.id] = recs.size();
            recs.push_back(std::move(rr));
        }
    }
    uint64_t total_corpus_tokens = 0, total_corpus_bytes = 0;
    for (const auto & rr : recs) {
        total_corpus_tokens += rr.tokens;
        total_corpus_bytes += rr.rec.text.size();
    }

    // Load queries.
    std::vector<QueryTask> all_queries;
    {
        std::istringstream iss(queries_text);
        std::string line;
        bool header = true;
        while (std::getline(iss, line)) {
            if (header) { header = false; continue; }
            if (line.empty()) continue;
            auto f = split_tabs(line);
            if (f.size() < 12) continue;
            QueryTask q;
            q.qid = f[0];
            q.family = std::atoi(f[1].c_str());
            q.split = f[2];
            q.repo = f[3];
            q.seed = f[4];
            q.hops = static_cast<uint32_t>(std::atoi(f[5].c_str()));
            q.token_budget = std::strtoull(f[6].c_str(), nullptr, 10);
            q.item_budget = static_cast<uint32_t>(std::atoi(f[7].c_str()));
            q.truth = f[8];
            q.question = f[9];
            q.witness_ids = f[10];
            q.entity = f[11];
            q.embedding = make_query_embedding(q);
            all_queries.push_back(std::move(q));
        }
    }
    std::vector<QueryTask> queries;
    for (const auto & q : all_queries) {
        if (split_filter == "all" || q.split == split_filter) queries.push_back(q);
    }

    // Evaluate all arms on all selected queries (twice for determinism).
    std::vector<Row> rows;
    rows.reserve(queries.size() * num_arms());
    // Cache full route results for live prompts (arm 0).
    struct QueryLiveInfo {
        std::string qid;
        uint64_t budget = 0;
        std::vector<std::string> selected;
        bool gated_ok = false;
        std::string gated_answer;
        std::string mode;
    };
    std::map<std::string, QueryLiveInfo> live_info;
    std::vector<memory_chain::Record> recs_plain;
    recs_plain.reserve(recs.size());
    for (const auto & rr : recs) recs_plain.push_back(rr.rec);
    const std::vector<memory_chain::Record> scrambled_plain =
        build_scrambled_edges(recs_plain);
    const ControlCtx ctx = build_control_ctx(recs, recs_plain, scrambled_plain, idx);

    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const QueryTask & q = queries[qi];
        for (int arm = 0; arm < num_arms(); ++arm) {
            const auto t0 = clock::now();
            ArmRun r1 = run_arm(arm, ctx, q);
            const auto t1 = clock::now();
            ArmRun r2 = run_arm(arm, ctx, q);
            const memory_chain::ChainVerdict v =
                memory_chain::verify_chain(recs_plain, r1.ids, q.seed, q.hops);
            Row row;
            row.qi = qi;
            row.arm = arm;
            row.context_outcome = classify(v, q.truth);
            row.outcome = row.context_outcome;
            if (arm_is_router(arm)) {
                // Router arm final outcome is its emitted/gated answer: a gated
                // abstention is an abstention even if the selected witness path
                // would independently form a chain. gated_outcome == outcome.
                if (!r1.gated_ok) row.gated_outcome = 1;
                else if (!q.truth.empty() && r1.gated_answer == q.truth) row.gated_outcome = 0;
                else row.gated_outcome = 2;
                row.outcome = row.gated_outcome;
                if (arm == 0) {
                    QueryLiveInfo li;
                    li.qid = q.qid;
                    li.budget = q.token_budget;
                    li.selected = r1.ids;
                    li.gated_ok = r1.gated_ok;
                    li.gated_answer = r1.gated_answer;
                    live_info[q.qid] = li;
                }
            }
            row.tokens = r1.tokens;
            row.bytes = r1.bytes;
            row.evals = r1.evals;
            row.selected = static_cast<uint32_t>(r1.ids.size());
            row.budget_ok = r1.budget_ok;
            row.digest = ids_digest(r1.ids).substr(0, 16);
            row.deterministic = (r1.ids == r2.ids) && (r1.tokens == r2.tokens) &&
                                (r1.bytes == r2.bytes) && (r1.evals == r2.evals) &&
                                (r1.gated_ok == r2.gated_ok) &&
                                (r1.gated_answer == r2.gated_answer) &&
                                (r1.route_receipt == r2.route_receipt);
            row.endpoints = r1.endpoints;
            row.frontier_complete = r1.frontier_complete;
            row.second_ok = r1.second_ok;
            row.hints = r1.hints;
            row.confidence = r1.confidence;
            row.margin = r1.margin;
            row.gate_reason = r1.gate_reason;
            row.deterministic = row.deterministic &&
                (r1.endpoints == r2.endpoints) &&
                (r1.hints == r2.hints) &&
                (r1.gate_reason == r2.gate_reason);
            row.latency_ns =
                static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            rows.push_back(std::move(row));
        }
    }

    // Optional live prompt set: first 2 confirm queries per family (sorted qid).
    std::string live_manifest_json = "null";
    if (!live_prompts_dir.empty()) {
        std::filesystem::create_directories(live_prompts_dir);
        std::map<int, int> per_fam;
        std::vector<std::string> qids;
        std::vector<const QueryTask *> live_q;
        for (const auto & q : all_queries) {
            if (q.split != "confirm") continue;
            if (per_fam[q.family] >= 2) continue;
            per_fam[q.family]++;
            live_q.push_back(&q);
        }
        std::sort(live_q.begin(), live_q.end(),
                  [](const QueryTask * a, const QueryTask * b) { return a->qid < b->qid; });
        std::ostringstream lm;
        lm << "[\n";
        bool first = true;
        for (const QueryTask * qp : live_q) {
            const QueryTask & q = *qp;
            const auto & li = live_info[q.qid];
            std::vector<std::string> arms;
            auto base_evidence = [&](const std::vector<std::string> & ids, uint64_t budget) {
                std::ostringstream ev;
                uint64_t used = 0;
                for (const auto & id : ids) {
                    auto it = idx.find(id);
                    if (it == idx.end()) continue;
                    const auto & rr = recs[it->second];
                    if (used + rr.tokens > budget) continue;
                    ev << "- " << rr.rec.text << "\n";
                    used += rr.tokens;
                }
                return std::pair<std::string, uint64_t>(ev.str(), used);
            };
            // L-Plain: corpus order up to 1800 est tokens.
            std::ostringstream plain;
            {
                uint64_t used = 0;
                for (const auto & rr : recs) {
                    if (used + rr.tokens > 1800) continue;
                    if (used >= 1800) break;
                    plain << "- " << rr.rec.text << "\n";
                    used += rr.tokens;
                    if (used >= 1800) break;
                }
            }
            // L-Trunc: corpus order within router budget.
            std::ostringstream trunc;
            {
                uint64_t used = 0;
                for (const auto & rr : recs) {
                    if (used + rr.tokens > q.token_budget) continue;
                    trunc << "- " << rr.rec.text << "\n";
                    used += rr.tokens;
                    if (used >= q.token_budget) break;
                }
            }
            auto retrieved_ev = base_evidence(li.selected, q.token_budget);
            auto diag = [&](const std::string & arm, const std::string & ev,
                            const std::string & extra) {
                std::ostringstream p;
                p << "You are answering a repository knowledge question from the evidence below.\n"
                  << "Evidence:\n" << ev << "\n"
                  << (extra.empty() ? "" : extra + "\n")
                  << "Question: " << q.question << "\n"
                  << "Answer with only the exact identifier or commit hash, or NODATA if the evidence does not establish it.\nAnswer:";
                const std::string pid = q.qid + "__" + arm;
                const std::string fname = pid + ".txt";
                const std::string full = (std::filesystem::path(live_prompts_dir) / fname).string();
                std::ofstream pf(full, std::ios::binary);
                const std::string ptxt = p.str();
                pf.write(ptxt.data(), static_cast<std::streamsize>(ptxt.size()));
                arms.push_back(arm);
                if (!first) lm << ",\n";
                first = false;
                lm << "  {\"prompt_id\": \"" << jesc(pid) << "\", \"arm\": \"" << jesc(arm)
                   << "\", \"qid\": \"" << jesc(q.qid) << "\", \"family\": " << q.family
                   << ", \"family_name\": \"" << family_name(q.family)
                   << "\", \"truth\": \"" << jesc(q.truth) << "\", \"path\": \"" << jesc(full)
                   << "\", \"est_tokens\": " << context_selector::estimate_tokens(ptxt, 4)
                   << ", \"router_gated_ok\": " << (li.gated_ok ? "true" : "false")
                   << ", \"router_gated_answer\": \"" << jesc(li.gated_answer) << "\""
                   << "}";
            };
            diag("L-Plain", plain.str(), "");
            diag("L-Trunc", trunc.str(), "");
            diag("L-Retrieved", retrieved_ev.first, "");
            diag("L-Gated", retrieved_ev.first,
                 "If the evidence does not uniquely verify the requested chain, answer NODATA. Do not guess.");
        }
        lm << "\n]\n";
        live_manifest_json = lm.str();
    }

    const auto t_end = clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // Aggregation helpers.
    auto rows_for = [&](int arm, int fam) {
        std::vector<const Row *> v;
        for (const auto & r : rows)
            if (r.arm == arm && (fam < 0 || queries[r.qi].family == fam)) v.push_back(&r);
        return v;
    };
    auto count_out = [&](const std::vector<const Row *> & v, int oc) {
        int n = 0;
        for (const auto * r : v) if (r->outcome == oc) ++n;
        return n;
    };
    auto mean_of = [&](const std::vector<const Row *> & v, auto fn) {
        double s = 0.0;
        for (const auto * r : v) s += fn(*r);
        return v.empty() ? 0.0 : s / static_cast<double>(v.size());
    };
    auto all_of = [&](const std::vector<const Row *> & v, auto fn) {
        for (const auto * r : v) if (!fn(*r)) return false;
        return true;
    };

    std::ostringstream out;
    out << "{\n";
    out << "  \"schema\": \"w13-nextgen-p2mr2-memory-router-graph-gate-payload/v1\",\n";
    out << "  \"title\": \"P2-MR2 real-corpus graph/gate memory-router matched-control payload\",\n";
    out << "  \"dataset\": \"" << jesc(dataset) << "\",\n";
    out << "  \"split_filter\": \"" << jesc(split_filter) << "\",\n";
    out << "  \"fixture\": {\n";
    out << "    \"corpus_path\": \"" << jesc(corpus_path) << "\",\n";
    out << "    \"queries_path\": \"" << jesc(queries_path) << "\",\n";
    out << "    \"corpus_sha256\": \"" << context_selector::sha256_hex(corpus_text) << "\",\n";
    out << "    \"queries_sha256\": \"" << context_selector::sha256_hex(queries_text) << "\",\n";
    out << "    \"corpus_bytes\": " << corpus_text.size() << ",\n";
    out << "    \"queries_bytes\": " << queries_text.size() << ",\n";
    out << "    \"records\": " << recs.size() << ",\n";
    out << "    \"total_corpus_tokens\": " << total_corpus_tokens << ",\n";
    out << "    \"total_corpus_bytes\": " << total_corpus_bytes << "\n";
    out << "  },\n";
    out << "  \"workload\": {\"queries_total_file\": " << all_queries.size()
        << ", \"queries_evaluated\": " << queries.size() << "},\n";
    out << "  \"arms\": [";
    for (int a = 0; a < num_arms(); ++a)
        out << (a ? ", " : "") << "\"" << arm_name(a) << "\"";
    out << "],\n";
    out << "  \"families\": [";
    for (int f = 0; f < g_num_families; ++f) {
        int n = 0;
        for (const auto & q : queries) if (q.family == f) ++n;
        out << (f ? ", " : "") << "{\"id\": " << f << ", \"name\": \"" << family_name(f)
            << "\", \"hops\": " << family_hops(f) << ", \"expected_abstain\": "
            << (family_abstain(f) ? "true" : "false") << ", \"n\": " << n << "}";
    }
    out << "],\n";

    // Per-family arm stats.
    out << "  \"per_family\": [\n";
    for (int f = 0; f < g_num_families; ++f) {
        out << "    {\"family\": " << f << ", \"name\": \"" << family_name(f)
            << "\", \"expected_abstain\": " << (family_abstain(f) ? "true" : "false")
            << ", \"arms\": [\n";
        for (int a = 0; a < num_arms(); ++a) {
            const auto v = rows_for(a, f);
            const int n = static_cast<int>(v.size());
            const int succ = count_out(v, 0);
            const int abst = count_out(v, 1);
            const int fals = count_out(v, 2);
            int csucc = 0, cabst = 0, cfals = 0;
            for (const auto * r : v) {
                if (r->context_outcome == 0) ++csucc;
                else if (r->context_outcome == 1) ++cabst;
                else ++cfals;
            }
            const Wilson ws = wilson(succ, n), wa = wilson(abst, n), wf = wilson(fals, n);
            out << "      {\"arm\": \"" << arm_name(a) << "\", \"n\": " << n
                << ", \"success\": " << succ << ", \"abstain\": " << abst
                << ", \"false_answer\": " << fals
                << ", \"context_success\": " << csucc
                << ", \"context_abstain\": " << cabst
                << ", \"context_false_answer\": " << cfals
                << ", \"success_rate\": " << fmt(n ? double(succ) / n : 0.0)
                << ", \"success_ci95\": [" << fmt(ws.lo) << ", " << fmt(ws.hi) << "]"
                << ", \"abstain_rate\": " << fmt(n ? double(abst) / n : 0.0)
                << ", \"abstain_ci95\": [" << fmt(wa.lo) << ", " << fmt(wa.hi) << "]"
                << ", \"false_rate\": " << fmt(n ? double(fals) / n : 0.0)
                << ", \"false_ci95\": [" << fmt(wf.lo) << ", " << fmt(wf.hi) << "]"
                << ", \"mean_tokens\": " << fmt(mean_of(v, [](const Row & r) { return double(r.tokens); }), 2)
                << ", \"mean_bytes\": " << fmt(mean_of(v, [](const Row & r) { return double(r.bytes); }), 2)
                << ", \"mean_evals\": " << fmt(mean_of(v, [](const Row & r) { return double(r.evals); }), 2)
                << ", \"mean_selected\": " << fmt(mean_of(v, [](const Row & r) { return double(r.selected); }), 2)
                << ", \"mean_latency_us\": " << fmt(mean_of(v, [](const Row & r) { return r.latency_ns / 1000.0; }), 2)
                << ", \"mean_endpoints\": " << fmt(mean_of(v, [](const Row & r) { return double(r.endpoints); }), 2)
                << ", \"mean_hints\": " << fmt(mean_of(v, [](const Row & r) { return double(r.hints); }), 2)
                << ", \"mean_confidence\": " << fmt(mean_of(v, [](const Row & r) { return r.confidence; }), 4)
                << ", \"mean_margin\": " << fmt(mean_of(v, [](const Row & r) { return r.margin; }), 4)
                << ", \"deterministic_all\": " << (all_of(v, [](const Row & r) { return r.deterministic; }) ? "true" : "false")
                << ", \"budget_ok_all\": " << (all_of(v, [](const Row & r) { return r.budget_ok; }) ? "true" : "false")
                << "}" << (a + 1 < num_arms() ? "," : "") << "\n";
        }
        out << "    ]}" << (f + 1 < g_num_families ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Gating ablation (router self-reported ok/answer vs truth) by family.
    out << "  \"gating_ablation\": [\n";
    bool first_gate = true;
    for (int a = 0; a < num_arms(); ++a) {
        if (!arm_is_router(a)) continue;
        if (!first_gate) out << ",\n";
        first_gate = false;
        out << "    {\"arm\": \"" << arm_name(a) << "\", \"families\": [";
        for (int f = 0; f < g_num_families; ++f) {
            int n = 0, s = 0, ab = 0, fa = 0;
            for (const auto & r : rows) {
                if (r.arm != a) continue;
                const QueryTask & q = queries[r.qi];
                if (q.family != f) continue;
                ++n;
                if (r.gated_outcome == 0) ++s;
                else if (r.gated_outcome == 1) ++ab;
                else ++fa;
            }
            out << (f ? ", " : "") << "{\"family\": " << f << ", \"n\": " << n
                << ", \"success\": " << s << ", \"abstain\": " << ab
                << ", \"false_answer\": " << fa << "}";
        }
        out << "]}";
    }
    out << "\n  ],\n";

    // Combined answerable and abstain aggregates per arm.
    auto combine_arms = [&](std::ostringstream & os, const std::vector<int> & fams) {
        os << "[";
        for (int a = 0; a < num_arms(); ++a) {
            std::vector<const Row *> v;
            for (const auto & r : rows) {
                int fam = queries[r.qi].family;
                if (r.arm != a) continue;
                if (std::find(fams.begin(), fams.end(), fam) == fams.end()) continue;
                v.push_back(&r);
            }
            const int n = static_cast<int>(v.size());
            const int s = count_out(v, 0), ab = count_out(v, 1), fa = count_out(v, 2);
            os << (a ? ", " : "") << "{\"arm\": \"" << arm_name(a) << "\", \"n\": " << n
               << ", \"success\": " << s << ", \"abstain\": " << ab << ", \"false_answer\": " << fa
               << ", \"success_rate\": " << fmt(n ? double(s) / n : 0.0)
               << ", \"abstain_rate\": " << fmt(n ? double(ab) / n : 0.0)
               << ", \"false_rate\": " << fmt(n ? double(fa) / n : 0.0)
               << ", \"mean_tokens\": " << fmt(mean_of(v, [](const Row & r) { return double(r.tokens); }), 2)
               << ", \"budget_ok_all\": " << (all_of(v, [](const Row & r) { return r.budget_ok; }) ? "true" : "false")
               << "}";
        }
        os << "]";
    };
    std::vector<int> ans_fams, abst_fams;
    for (int f = 0; f < g_num_families; ++f) {
        if (family_abstain(f)) abst_fams.push_back(f);
        else ans_fams.push_back(f);
    }
    auto print_fams = [](std::ostringstream & os, const std::vector<int> & fams) {
        os << "[";
        for (size_t i = 0; i < fams.size(); ++i) os << (i ? "," : "") << fams[i];
        os << "]";
    };
    out << "  \"combined\": {\"answerable_families\": ";
    print_fams(out, ans_fams);
    out << ", \"answerable\": ";
    combine_arms(out, ans_fams);
    out << ", \"abstain_families\": ";
    print_fams(out, abst_fams);
    out << ", \"abstain\": ";
    combine_arms(out, abst_fams);
    out << "},\n";

    // Paired comparisons.
    out << "  \"paired\": {\n";
    out << "    \"answerable_success\": [\n      ";
    auto paired_fams = [&](const std::string & name, const std::vector<int> & fams,
                           int armA, int armB, int metric) {
        struct P { int n = 0, a = 0, b = 0, ao = 0, bo = 0; double p = 1.0; double td = 0.0; double lo = 0.0, hi = 0.0; } out;
        std::map<size_t, const Row *> ma, mb;
        for (const auto & r : rows) {
            const int fam = queries[r.qi].family;
            if (std::find(fams.begin(), fams.end(), fam) == fams.end()) continue;
            if (r.arm == armA) ma[r.qi] = &r;
            if (r.arm == armB) mb[r.qi] = &r;
        }
        std::vector<double> deltas;
        for (const auto & kv : ma) {
            auto it = mb.find(kv.first);
            if (it == mb.end()) continue;
            const Row & ra = *kv.second;
            const Row & rb = *it->second;
            auto hit = [&](const Row & r) {
                if (metric == 1) return r.outcome == 1;
                if (metric == 2) return r.outcome == 2;
                return r.outcome == 0;
            };
            const bool ha = hit(ra), hb = hit(rb);
            ++out.n;
            if (ha) ++out.a;
            if (hb) ++out.b;
            if (ha && !hb) ++out.ao;
            if (!ha && hb) ++out.bo;
            deltas.push_back(double(ra.tokens) - double(rb.tokens));
        }
        out.p = mcnemar_exact_two_sided(out.ao, out.bo);
        for (double d : deltas) out.td += d;
        if (!deltas.empty()) out.td /= double(deltas.size());
        const auto ci = bootstrap_ci(deltas, 0xC0FFEEull + static_cast<uint64_t>(out.n) * 131u +
                                                     static_cast<uint64_t>(armA * 17 + armB));
        out.lo = ci.first; out.hi = ci.second;
        std::ostringstream os, ps;
        ps << std::scientific << std::setprecision(4) << out.p;
        const double ra = out.n ? double(out.a) / out.n : 0.0;
        const double rb = out.n ? double(out.b) / out.n : 0.0;
        os << "{\"name\": \"" << jesc(name) << "\", \"metric\": \""
           << (metric == 1 ? "abstain" : (metric == 2 ? "false_answer" : "success"))
           << "\", \"n\": " << out.n << ", \"a_hits\": " << out.a
           << ", \"b_hits\": " << out.b << ", \"a_rate\": " << fmt(ra)
           << ", \"b_rate\": " << fmt(rb) << ", \"delta_a_minus_b\": " << fmt(ra - rb)
           << ", \"discordant_a_only\": " << out.ao << ", \"discordant_b_only\": " << out.bo
           << ", \"mcnemar_exact_p\": " << ps.str()
           << ", \"token_delta_mean\": " << fmt(out.td, 3)
           << ", \"token_delta_ci95\": [" << fmt(out.lo, 3) << ", " << fmt(out.hi, 3) << "]}";
        return std::make_pair(os.str(), out.p);
    };
    std::vector<std::pair<std::string, double>> control_ps;
    auto is_primary_control = [&](const std::string & n) {
        if (n == "C-Full") return false; // ceiling, not budget matched
        if (n.rfind("C-", 0) == 0) return true;
        if (n.rfind("V-MR1-", 0) == 0) return true;
        if (n == "M-MR1-Full") return true;
        return false;
    };
    {
        std::vector<std::string> lines;
        for (int a = 1; a < num_arms(); ++a) {
            auto res = paired_fams(std::string("Primary vs ") + arm_name(a), ans_fams, 0, a, 0);
            lines.push_back(res.first);
            if (is_primary_control(arm_name(a))) control_ps.push_back({arm_name(a), res.second});
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"abstain_correct\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int a = 1; a < num_arms(); ++a) {
            auto res = paired_fams(std::string("Primary vs ") + arm_name(a), abst_fams, 0, a, 1);
            lines.push_back(res.first);
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"false_answers_abstain\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int a = 1; a < num_arms(); ++a) {
            auto res = paired_fams(std::string("Primary vs ") + arm_name(a), abst_fams, 0, a, 2);
            lines.push_back(res.first);
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"by_family\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int f = 0; f < g_num_families; ++f) {
            const int metric = family_abstain(f) ? 1 : 0;
            for (int a = 1; a < num_arms(); ++a) {
                auto res = paired_fams(std::string("F") + std::to_string(f) + " Primary vs " +
                                           arm_name(a), {f}, 0, a, metric);
                lines.push_back(res.first);
            }
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n";
    // Holm over preregistered primary budget-matched control set.
    {
        struct HP { std::string name; double raw; double adj; };
        std::vector<HP> v;
        for (const auto & p : control_ps) v.push_back({p.first, p.second, p.second});
        std::sort(v.begin(), v.end(), [](const HP & a, const HP & b) { return a.raw < b.raw; });
        double running = 0.0;
        for (size_t i = 0; i < v.size(); ++i) {
            double adj = std::min(1.0, v[i].raw * static_cast<double>(v.size() - i));
            running = std::max(running, adj);
            v[i].adj = running;
        }
        std::map<std::string, std::pair<double, double>> by_name;
        for (const auto & h : v) by_name[h.name] = {h.raw, h.adj};
        out << "    \"holm_primary_answerable_success\": [\n      ";
        bool first = true;
        for (const auto & p : control_ps) {
            std::ostringstream rs, as;
            rs << std::scientific << std::setprecision(4) << by_name[p.first].first;
            as << std::scientific << std::setprecision(4) << by_name[p.first].second;
            if (!first) out << ",\n      ";
            first = false;
            out << "{\"control\": \"" << p.first << "\", \"raw_p\": " << rs.str()
                << ", \"holm_adjusted_p\": " << as.str() << "}";
        }
        out << "\n    ],\n";
        // Holm over ablations+variants (all non-control, non-primary router arms).
        std::vector<std::pair<std::string, double>> ablation_ps;
        for (int a = 1; a < num_arms(); ++a) {
            if (!arm_is_router(a)) continue;
            if (is_primary_control(arm_name(a))) continue;
            auto res = paired_fams(std::string("Primary vs ") + arm_name(a), ans_fams, 0, a, 0);
            ablation_ps.push_back({arm_name(a), res.second});
        }
        std::vector<HP> av;
        for (const auto & p : ablation_ps) av.push_back({p.first, p.second, p.second});
        std::sort(av.begin(), av.end(), [](const HP & a, const HP & b) { return a.raw < b.raw; });
        running = 0.0;
        for (size_t i = 0; i < av.size(); ++i) {
            double adj = std::min(1.0, av[i].raw * static_cast<double>(av.size() - i));
            running = std::max(running, adj);
            av[i].adj = running;
        }
        std::map<std::string, std::pair<double, double>> an;
        for (const auto & h : av) an[h.name] = {h.raw, h.adj};
        out << "    \"holm_ablation_answerable_success\": [\n      ";
        bool first2 = true;
        for (const auto & p : ablation_ps) {
            std::ostringstream rs, as;
            rs << std::scientific << std::setprecision(4) << an[p.first].first;
            as << std::scientific << std::setprecision(4) << an[p.first].second;
            if (!first2) out << ",\n      ";
            first2 = false;
            out << "{\"arm\": \"" << p.first << "\", \"raw_p\": " << rs.str()
                << ", \"holm_adjusted_p\": " << as.str() << "}";
        }
        out << "\n    ]\n";
    }
    out << "  },\n";

    // Query table + per-query rows (consultable exact metrics).
    out << "  \"queries\": [\n";
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const auto & q = queries[qi];
        out << "    [" << qi << ",\"" << jesc(q.qid) << "\"," << q.family << ",\""
            << jesc(q.split) << "\",\"" << jesc(q.repo) << "\",\"" << jesc(q.seed)
            << "\"," << q.hops << "," << q.token_budget << "," << q.item_budget
            << ",\"" << jesc(q.truth) << "\",\"" << jesc(q.witness_ids) << "\"]"
            << (qi + 1 < queries.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"per_query_rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto & r = rows[i];
        out << "    [" << r.qi << "," << r.arm << ",\"" << outcome_code(r.outcome) << "\","
            << (r.gated_outcome < 0 ? std::string("null") : std::string("\"") + outcome_code(r.gated_outcome) + "\"")
            << "," << r.tokens << "," << r.bytes << "," << r.evals << "," << r.selected
            << "," << (r.deterministic ? 1 : 0) << "," << (r.budget_ok ? 1 : 0)
            << ",\"" << r.digest << "\""
            << "," << r.endpoints << "," << (r.frontier_complete ? 1 : 0)
            << "," << (r.second_ok ? 1 : 0) << "," << r.hints
            << "," << fmt(r.confidence, 4) << "," << fmt(r.margin, 4)
            << ",\"" << jesc(r.gate_reason) << "\",\"" << outcome_code(r.context_outcome) << "\"]"
            << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"live_prompts_manifest\": " << live_manifest_json << ",\n";
    out << "  \"runtime\": {\"total_ms\": " << fmt(total_ms, 1)
        << ", \"informational_only\": true}\n";
    out << "}\n";

    if (!out_path.empty()) {
        std::ofstream of(out_path, std::ios::binary);
        of << out.str();
    } else {
        std::cout << out.str();
    }
    return 0;
}
