// P2-MR3 real-corpus memory-router search/gate dominance R&D driver.
// Generic family/query loader; evaluates MR3 opt-in router extensions
// (endpoint-set DP gate, budget-pruned search, clean-path conflict scoring,
// provenance-conflict gate, temporal as-of counterfactuals, same-gate random
// path/edge matched controls) plus prior MR2/MR1 arms, ablations, ceilings,
// full-scope budget-validated hint metrics. Deterministic classical CPU only.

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

std::set<std::string> parse_csv_set(const std::string & s) {
    std::set<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') { if (!cur.empty()) out.insert(cur); cur.clear(); }
        else if (c != ' ' && c != '\t') cur.push_back(c);
    }
    if (!cur.empty()) out.insert(cur);
    return out;
}

// Dynamic family metadata loaded from families TSV.
std::vector<std::string> g_fam_name;
std::vector<int> g_fam_hops;
std::vector<bool> g_fam_abstain;
const char * family_name(int f) {
    return (f >= 0 && f < static_cast<int>(g_fam_name.size())) ? g_fam_name[f].c_str() : "?";
}
bool family_abstain(int f) {
    return f >= 0 && f < static_cast<int>(g_fam_abstain.size()) && g_fam_abstain[f];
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
    uint64_t as_of = 0;
    std::string hint_truth;
    std::set<std::string> hint_set;
    std::string provenance;
    memory_chain::SparseVector embedding;
};

struct ArmSpec {
    std::string name;
    int variant = 0;
    double penalty = 2.0;
};

// Variants (explicit values avoid collisions between calibration grid and
// prior/control arm variants).
enum Var {
    V_PRIMARY = 0, V_BEAM, V_PPR, V_RANDOM_PATH, V_RANDOM_EDGE,
    V_ENUM_GATE, V_NOCONFLICT, V_NOCLEAN, V_NOSECOND, V_NOSECOND_NOCONFLICT,
    V_NOSTALE, V_NOTEMPORAL, V_NOBUDGETPRUNE, V_NOGATE, V_NOVERIFY,
    V_NORELATION,
    V_CALIB_BASE = 100,
    V_MR2_FULL = 200, V_MR1_FULL = 201, V_CFULL = 202, V_SHUFFLED = 203,
};
const std::vector<ArmSpec> kArms = {
    {"M-MR3-BfsDpClean", V_PRIMARY, 2.0},
    {"M-MR3-BeamDpClean", V_BEAM, 2.0},
    {"M-MR3-PprDpClean", V_PPR, 2.0},
    {"C-SameGate-RandomPath", V_RANDOM_PATH, 0.0},
    {"C-SameGate-RandomEdge", V_RANDOM_EDGE, 0.0},
    {"M-MR3-BfsEnumClean", V_ENUM_GATE, 2.0},
    {"M-MR3-BfsDpNoConflictGate", V_NOCONFLICT, 2.0},
    {"M-MR3-BfsDpNoClean", V_NOCLEAN, 2.0},
    {"M-MR3-BfsDpNoSecond", V_NOSECOND, 2.0},
    {"M-MR3-BfsDpNoSecondNoConflict", V_NOSECOND_NOCONFLICT, 2.0},
    {"M-MR3-BfsDpNoStale", V_NOSTALE, 2.0},
    {"M-MR3-BfsDpNoTemporal", V_NOTEMPORAL, 2.0},
    {"M-MR3-BfsDpNoBudgetPrune", V_NOBUDGETPRUNE, 2.0},
    {"M-MR3-BfsDpNoGate", V_NOGATE, 2.0},
    {"M-MR3-BfsDpNoVerify", V_NOVERIFY, 2.0},
    {"M-MR3-BfsDpNoRelation", V_NORELATION, 2.0},
    {"M-MR3-Calib-P0.00", V_CALIB_BASE + 0, 0.00},
    {"M-MR3-Calib-P0.10", V_CALIB_BASE + 1, 0.10},
    {"M-MR3-Calib-P0.25", V_CALIB_BASE + 2, 0.25},
    {"M-MR3-Calib-P0.50", V_CALIB_BASE + 3, 0.50},
    {"M-MR3-Calib-P1.00", V_CALIB_BASE + 4, 1.00},
    {"M-MR3-Calib-P2.00", V_CALIB_BASE + 5, 2.00},
    {"M-MR2-Bfs-Gate2", V_MR2_FULL, 0.0},
    {"M-MR1-Full", V_MR1_FULL, 0.0},
    {"C-Full", V_CFULL, 0.0},
    {"C-ShuffledEdges", V_SHUFFLED, 0.0},
};
std::vector<int> g_active_arms;
double g_primary_penalty = 2.0;

bool arm_is_router(int a) {
    const int v = kArms[a].variant;
    return !(v == V_CFULL || v == V_SHUFFLED || v == V_MR1_FULL);
}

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

memory_chain::Config mr3_base_config(uint32_t hops, double penalty) {
    memory_chain::Config c = mhr_config(hops);
    c.graph_candidates = memory_chain::GraphCandidateMode::BfsRelation;
    c.graph_gate = memory_chain::GraphGateMode::EndpointSetDp;
    c.second_verifier = true;
    c.graph_filter_relation = true;
    c.graph_infer_relation = true;
    c.graph_seed_resolution = true;
    c.graph_local_context = false;
    c.graph_abstain_with_hint = true;
    c.graph_beam_width = 8;
    c.graph_max_paths = 128;
    c.graph_gate_max_paths = 128;
    c.graph_min_margin = 2.0;
    c.graph_display_path_bonus = 0.25;
    c.graph_conflict_gate = true;
    c.graph_clean_path = true;
    c.graph_conflict_penalty = penalty;
    c.graph_budget_prune = true;
    c.graph_honor_as_of = true;
    c.graph_parse_as_of = false;
    c.graph_random_attempts = 32;
    c.graph_dp_max_states = 200000;
    return c;
}

memory_chain::Config arm_config(const ArmSpec & spec, uint32_t hops) {
    if (spec.variant == V_MR1_FULL) {
        memory_chain::Config c = mhr_config(hops);
        return c;
    }
    if (spec.variant == V_MR2_FULL) {
        memory_chain::Config c = mhr_config(hops);
        c.graph_candidates = memory_chain::GraphCandidateMode::BfsRelation;
        c.graph_gate = memory_chain::GraphGateMode::EndpointAmbiguity;
        c.second_verifier = true;
        c.graph_filter_relation = true;
        c.graph_infer_relation = true;
        c.graph_seed_resolution = true;
        c.graph_abstain_with_hint = true;
        c.graph_beam_width = 8;
        c.graph_max_paths = 1024;
        c.graph_gate_max_paths = 4096;
        c.graph_min_margin = 2.0;
        return c;
    }
    double penalty = spec.penalty;
    if (spec.variant == V_PRIMARY) penalty = g_primary_penalty;
    if (spec.variant >= V_CALIB_BASE && spec.variant < V_CALIB_BASE + 6)
        penalty = spec.penalty;
    memory_chain::Config c = mr3_base_config(hops, penalty);
    switch (spec.variant) {
        case V_PRIMARY: break;
        case V_BEAM:
            c.graph_candidates = memory_chain::GraphCandidateMode::BeamRelation; break;
        case V_PPR:
            c.graph_candidates = memory_chain::GraphCandidateMode::PprRelation; break;
        case V_RANDOM_PATH:
            c.graph_candidates = memory_chain::GraphCandidateMode::RandomPathRelation;
            c.graph_clean_path = false;
            c.graph_conflict_penalty = 0.0;
            break;
        case V_RANDOM_EDGE:
            c.graph_candidates = memory_chain::GraphCandidateMode::RandomEdgeRelation;
            c.graph_clean_path = false;
            c.graph_conflict_penalty = 0.0;
            break;
        case V_ENUM_GATE:
            c.graph_gate = memory_chain::GraphGateMode::EndpointAmbiguity; break;
        case V_NOCONFLICT:
            c.graph_conflict_gate = false; break;
        case V_NOCLEAN:
            c.graph_clean_path = false; break;
        case V_NOSECOND:
            c.second_verifier = false; break;
        case V_NOSECOND_NOCONFLICT:
            c.second_verifier = false;
            c.graph_conflict_gate = false; break;
        case V_NOSTALE:
            c.stale_policy = memory_chain::StalePolicy::Off; break;
        case V_NOTEMPORAL:
            c.graph_honor_as_of = false;
            c.graph_parse_as_of = false; break;
        case V_NOBUDGETPRUNE:
            c.graph_budget_prune = false; break;
        case V_NOGATE:
            c.graph_gate = memory_chain::GraphGateMode::None;
            c.graph_conflict_gate = false;
            c.second_verifier = false; break;
        case V_NOVERIFY:
            c.verify_chain = false;
            c.graph_gate = memory_chain::GraphGateMode::None;
            c.graph_conflict_gate = false;
            c.second_verifier = false; break;
        case V_NORELATION:
            c.graph_filter_relation = false;
            c.graph_infer_relation = false; break;
        default:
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
    int endpoints = 0;
    bool frontier_complete = true;
    bool second_ok = false;
    int hints = 0;
    double confidence = 0.0;
    double margin = 0.0;
    std::string gate_reason;
    std::string relation_sequence;
    std::string resolved_seed;
    bool dp_used = false;
    bool dp_exact = false;
    bool path_conflict = false;
    std::vector<std::string> hint_ids;
};

std::string ids_digest(const std::vector<std::string> & ids) {
    std::string s;
    for (const auto & id : ids) { s += id; s.push_back('|'); }
    return context_selector::sha256_hex(s);
}

memory_chain::SparseVector make_query_embedding(const QueryTask & q) {
    std::vector<std::pair<std::string, double>> w;
    for (const auto & t : memory_chain::tokenize(q.question)) w.push_back({t, 1.0});
    w.push_back({q.seed, 2.0});
    return memory_chain::features_from_weighted(w);
}

std::vector<memory_chain::Record> build_scrambled(
    const std::vector<memory_chain::Record> & recs) {
    std::set<std::string> ents;
    for (const auto & r : recs) {
        if (r.quarantine) continue;
        for (const auto & t : memory_chain::parse_triples(r.text)) {
            ents.insert(t.subject); ents.insert(t.object);
        }
    }
    std::vector<std::string> ev(ents.begin(), ents.end());
    std::vector<memory_chain::Record> out = recs;
    if (ev.empty()) return out;
    Rng rng(0x5A17ED6E5ull);
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i].quarantine) continue;
        auto tr = memory_chain::parse_triples(out[i].text);
        if (tr.empty()) continue;
        std::ostringstream nt;
        for (const auto & t : tr) {
            const std::string & no = ev[rng.range(ev.size())];
            nt << "FACT " << t.subject << " " << t.relation << " " << no
               << " . shuffled-edge-structure-control";
        }
        out[i].text = nt.str();
        out[i].tokens = context_selector::estimate_tokens(out[i].text, 4);
        out[i].embedding =
            memory_chain::features_from_tokens(memory_chain::tokenize(out[i].text));
    }
    return out;
}

struct EvalCtx {
    const std::vector<RecordRow> * recs = nullptr;
    const std::vector<memory_chain::Record> * plain = nullptr;
    const std::vector<memory_chain::Record> * scrambled = nullptr;
    const std::map<std::string, size_t> * idx = nullptr;
};

ArmRun run_arm(const ArmSpec & spec, const EvalCtx & ctx, const QueryTask & q) {
    ArmRun out;
    if (spec.variant == V_CFULL) {
        for (const auto & rr : *ctx.recs) {
            if (rr.rec.quarantine) continue;
            ++out.evals;
            out.ids.push_back(rr.rec.id);
            out.tokens += rr.tokens;
            out.bytes += rr.rec.text.size();
        }
        out.budget_ok = out.tokens <= q.token_budget;
        out.gated_status = "CONTROL_BUDGET_VIOLATION_EXPECTED";
        return out;
    }
    if (spec.variant == V_SHUFFLED) {
        memory_chain::Query mq;
        mq.id = q.qid; mq.seed_entity = q.seed; mq.question = q.question;
        mq.embedding = q.embedding; mq.hops = q.hops;
        mq.token_budget = q.token_budget; mq.item_budget = q.item_budget;
        mq.as_of = q.as_of;
        const auto res = memory_chain::route(*ctx.scrambled, mq,
                                             arm_config(kArms[0], q.hops));
        out.ids = res.selected_ids;
        out.tokens = res.tokens;
        out.bytes = res.bytes;
        out.evals = res.evals;
        out.budget_ok = out.tokens <= q.token_budget;
        out.gated_status = "CONTROL_SHUFFLED";
        return out;
    }
    if (arm_is_router(static_cast<int>(&spec - kArms.data()))) {
        memory_chain::Query mq;
        mq.id = q.qid; mq.seed_entity = q.seed; mq.question = q.question;
        mq.embedding = q.embedding; mq.hops = q.hops;
        mq.token_budget = q.token_budget; mq.item_budget = q.item_budget;
        mq.as_of = q.as_of;
        const auto res = memory_chain::route(*ctx.plain, mq,
                                             arm_config(spec, q.hops));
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
        out.hint_ids = res.abstain_hints;
        out.confidence = res.confidence;
        out.margin = res.endpoint_margin;
        out.gate_reason = res.gate_reason;
        out.relation_sequence = res.relation_sequence;
        out.resolved_seed = res.resolved_seed;
        out.dp_used = res.endpoint_dp_used;
        out.dp_exact = res.endpoint_dp_exact;
        out.path_conflict = res.path_claim_conflict;
        return out;
    }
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
    bool hint_exact = false;
    double hint_recall = 0.0;
    double hint_precision = 0.0;
    double confidence = 0.0;
    double margin = 0.0;
    std::string gate_reason;
    bool dp_used = false;
    bool dp_exact = false;
    bool path_conflict = false;
    bool budget_ok_flag = true;
};

} // namespace

int main(int argc, char ** argv) {
    std::string corpus_path = "/tmp/opencode/w13_nextgen_p2mr3/data/corpus3.tsv";
    std::string queries_path = "/tmp/opencode/w13_nextgen_p2mr3/data/mr3_queries.tsv";
    std::string families_path = "/tmp/opencode/w13_nextgen_p2mr3/data/mr3_families.tsv";
    std::string out_path;
    std::string split_filter = "all";
    std::string arm_set = "full";
    double primary_penalty = 2.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--corpus") corpus_path = next();
        else if (a == "--queries") queries_path = next();
        else if (a == "--families") families_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--split") split_filter = next();
        else if (a == "--arm-set") arm_set = next();
        else if (a == "--primary-penalty") primary_penalty = std::strtod(next().c_str(), nullptr);
    }
    g_primary_penalty = primary_penalty;

    const std::string corpus_text = read_file(corpus_path);
    const std::string queries_text = read_file(queries_path);
    const std::string fam_text = read_file(families_path);
    {
        std::istringstream iss(fam_text);
        std::string line; bool header = true;
        while (std::getline(iss, line)) {
            if (header) { header = false; continue; }
            if (line.empty()) continue;
            auto f = split_tabs(line);
            if (f.size() < 4) continue;
            g_fam_name.push_back(f[1]);
            g_fam_hops.push_back(std::atoi(f[2].c_str()));
            g_fam_abstain.push_back(std::atoi(f[3].c_str()) != 0);
        }
    }

    // Determine active arm set.
    if (arm_set == "legacy_search") {
        const char * names[] = {
            "M-MR3-BfsDpClean", "M-MR3-BeamDpClean", "M-MR3-PprDpClean",
            "C-SameGate-RandomPath", "C-SameGate-RandomEdge",
            "M-MR3-BfsEnumClean", "M-MR3-BfsDpNoGate",
            "M-MR2-Bfs-Gate2", "M-MR1-Full", "C-Full",
        };
        for (int i = 0; i < static_cast<int>(kArms.size()); ++i) {
            for (const char * n : names) if (kArms[i].name == n) g_active_arms.push_back(i);
        }
    } else {
        for (int i = 0; i < static_cast<int>(kArms.size()); ++i) g_active_arms.push_back(i);
    }
    const int n_arms = static_cast<int>(g_active_arms.size());

    using clock = std::chrono::steady_clock;
    const auto t_start = clock::now();

    // Load corpus.
    std::vector<RecordRow> recs;
    std::map<std::string, size_t> idx;
    {
        std::istringstream iss(corpus_text);
        std::string line; bool header = true;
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
            RecordRow rr; rr.rec = std::move(r); rr.id = rr.rec.id; rr.tokens = rr.rec.tokens;
            idx[rr.id] = recs.size();
            recs.push_back(std::move(rr));
        }
    }
    uint64_t total_corpus_tokens = 0, total_corpus_bytes = 0;
    for (const auto & rr : recs) {
        total_corpus_tokens += rr.tokens;
        total_corpus_bytes += rr.rec.text.size();
    }
    std::vector<memory_chain::Record> recs_plain;
    recs_plain.reserve(recs.size());
    for (const auto & rr : recs) recs_plain.push_back(rr.rec);
    std::vector<memory_chain::Record> scrambled_plain = build_scrambled(recs_plain);

    // Load queries.
    std::vector<QueryTask> all_queries;
    {
        std::istringstream iss(queries_text);
        std::string line; bool header = true;
        while (std::getline(iss, line)) {
            if (header) { header = false; continue; }
            if (line.empty()) continue;
            auto f = split_tabs(line);
            if (f.size() < 14) continue;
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
            q.as_of = std::strtoull(f[12].c_str(), nullptr, 10);
            q.hint_truth = f[13];
            q.hint_set = parse_csv_set(q.hint_truth);
            if (f.size() > 14) q.provenance = f[14];
            q.embedding = make_query_embedding(q);
            all_queries.push_back(std::move(q));
        }
    }
    std::vector<QueryTask> queries;
    for (const auto & q : all_queries) {
        if (split_filter == "all" || q.split == split_filter) queries.push_back(q);
    }
    const int n_fams = static_cast<int>(g_fam_name.size());
    EvalCtx ctx;
    ctx.recs = &recs;
    ctx.plain = &recs_plain;
    ctx.scrambled = &scrambled_plain;
    ctx.idx = &idx;

    std::vector<Row> rows;
    rows.reserve(queries.size() * n_arms);

    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const QueryTask & q = queries[qi];
        for (int ai = 0; ai < n_arms; ++ai) {
            const int arm_global = g_active_arms[ai];
            const ArmSpec & spec = kArms[arm_global];
            const auto t0 = clock::now();
            ArmRun r1 = run_arm(spec, ctx, q);
            const auto t1 = clock::now();
            ArmRun r2 = run_arm(spec, ctx, q);
            const memory_chain::ChainVerdict v =
                memory_chain::verify_chain(recs_plain, r1.ids, q.seed, q.hops);
            Row row;
            row.qi = qi; row.arm = ai;
            row.context_outcome = classify(v, q.truth);
            row.outcome = row.context_outcome;
            if (arm_is_router(arm_global)) {
                if (!r1.gated_ok) row.gated_outcome = 1;
                else if (!q.truth.empty() && r1.gated_answer == q.truth) row.gated_outcome = 0;
                else row.gated_outcome = 2;
                row.outcome = row.gated_outcome;
            }
            row.tokens = r1.tokens; row.bytes = r1.bytes; row.evals = r1.evals;
            row.selected = static_cast<uint32_t>(r1.ids.size());
            row.budget_ok = r1.budget_ok;
            row.digest = ids_digest(r1.ids).substr(0, 16);
            std::set<std::string> emitted(r1.hint_ids.begin(), r1.hint_ids.end());
            row.hints = static_cast<int>(emitted.size());
            if (r1.hint_ids.empty()) {
                row.hint_exact = q.hint_set.empty();
                row.hint_recall = q.hint_set.empty() ? 1.0 : 0.0;
                row.hint_precision = q.hint_set.empty() ? 1.0 : 0.0;
            } else {
                size_t inter = 0;
                for (const auto & h : emitted) if (q.hint_set.count(h)) ++inter;
                row.hint_exact = (emitted == q.hint_set);
                row.hint_recall = q.hint_set.empty() ? 0.0 : double(inter) / double(q.hint_set.size());
                row.hint_precision = double(inter) / double(emitted.size());
            }
            row.deterministic = (r1.ids == r2.ids) && (r1.tokens == r2.tokens) &&
                (r1.bytes == r2.bytes) && (r1.evals == r2.evals) &&
                (r1.gated_ok == r2.gated_ok) && (r1.gated_answer == r2.gated_answer) &&
                (r1.route_receipt == r2.route_receipt) &&
                (r1.endpoints == r2.endpoints) && (r1.hints == r2.hints) &&
                (r1.gate_reason == r2.gate_reason) && (r1.hint_ids == r2.hint_ids) &&
                (r1.dp_used == r2.dp_used) && (r1.dp_exact == r2.dp_exact) &&
                (r1.path_conflict == r2.path_conflict);
            row.endpoints = r1.endpoints;
            row.frontier_complete = r1.frontier_complete;
            row.second_ok = r1.second_ok;
            row.confidence = r1.confidence;
            row.margin = r1.margin;
            row.gate_reason = r1.gate_reason;
            row.dp_used = r1.dp_used;
            row.dp_exact = r1.dp_exact;
            row.path_conflict = r1.path_conflict;
            row.latency_ns = static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            rows.push_back(std::move(row));
        }
    }
    const auto t_end = clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    auto rows_for = [&](int arm, int fam) {
        std::vector<const Row *> v;
        for (const auto & r : rows)
            if (r.arm == arm && (fam < 0 || queries[r.qi].family == fam)) v.push_back(&r);
        return v;
    };
    auto count_out = [&](const std::vector<const Row *> & v, int oc) {
        int n = 0; for (const auto * r : v) if (r->outcome == oc) ++n; return n;
    };
    auto mean_of = [&](const std::vector<const Row *> & v, auto fn) {
        double s = 0.0; for (const auto * r : v) s += fn(*r);
        return v.empty() ? 0.0 : s / static_cast<double>(v.size());
    };
    auto all_of = [&](const std::vector<const Row *> & v, auto fn) {
        for (const auto * r : v) {
            if (!fn(*r)) return false;
        }
        return true;
    };

    std::ostringstream out;
    out << "{\n";
    out << "  \"schema\": \"w13-nextgen-p2mr3-memory-router-search-gate-payload/v1\",\n";
    out << "  \"title\": \"P2-MR3 real-corpus + adversarial search/gate dominance payload\",\n";
    out << "  \"arm_set\": \"" << jesc(arm_set) << "\",\n";
    out << "  \"primary_penalty\": " << fmt(primary_penalty, 4) << ",\n";
    out << "  \"split_filter\": \"" << jesc(split_filter) << "\",\n";
    out << "  \"fixture\": {\n";
    out << "    \"corpus_path\": \"" << jesc(corpus_path) << "\",\n";
    out << "    \"queries_path\": \"" << jesc(queries_path) << "\",\n";
    out << "    \"families_path\": \"" << jesc(families_path) << "\",\n";
    out << "    \"corpus_sha256\": \"" << context_selector::sha256_hex(corpus_text) << "\",\n";
    out << "    \"queries_sha256\": \"" << context_selector::sha256_hex(queries_text) << "\",\n";
    out << "    \"families_sha256\": \"" << context_selector::sha256_hex(fam_text) << "\",\n";
    out << "    \"corpus_bytes\": " << corpus_text.size() << ",\n";
    out << "    \"queries_bytes\": " << queries_text.size() << ",\n";
    out << "    \"records\": " << recs.size() << ",\n";
    out << "    \"total_corpus_tokens\": " << total_corpus_tokens << ",\n";
    out << "    \"total_corpus_bytes\": " << total_corpus_bytes << "\n";
    out << "  },\n";
    out << "  \"workload\": {\"queries_total_file\": " << all_queries.size()
        << ", \"queries_evaluated\": " << queries.size() << "},\n";
    out << "  \"arms\": [";
    for (int a = 0; a < n_arms; ++a)
        out << (a ? ", " : "") << "\"" << jesc(kArms[g_active_arms[a]].name) << "\"";
    out << "],\n";
    out << "  \"families\": [";
    for (int f = 0; f < n_fams; ++f) {
        int n = 0; for (const auto & q : queries) if (q.family == f) ++n;
        out << (f ? ", " : "") << "{\"id\": " << f << ", \"name\": \"" << family_name(f)
            << "\", \"hops\": " << g_fam_hops[f] << ", \"expected_abstain\": "
            << (family_abstain(f) ? "true" : "false") << ", \"n\": " << n << "}";
    }
    out << "],\n";

    out << "  \"per_family\": [\n";
    for (int f = 0; f < n_fams; ++f) {
        out << "    {\"family\": " << f << ", \"name\": \"" << family_name(f)
            << "\", \"expected_abstain\": " << (family_abstain(f) ? "true" : "false")
            << ", \"arms\": [\n";
        for (int a = 0; a < n_arms; ++a) {
            const auto v = rows_for(a, f);
            const int n = static_cast<int>(v.size());
            const int succ = count_out(v, 0), abst = count_out(v, 1), fals = count_out(v, 2);
            int csucc = 0, cabst = 0, cfals = 0;
            for (const auto * r : v) {
                if (r->context_outcome == 0) ++csucc;
                else if (r->context_outcome == 1) ++cabst; else ++cfals;
            }
            const Wilson ws = wilson(succ, n), wa = wilson(abst, n), wf = wilson(fals, n);
            out << "      {\"arm\": \"" << jesc(kArms[g_active_arms[a]].name) << "\", \"n\": " << n
                << ", \"success\": " << succ << ", \"abstain\": " << abst
                << ", \"false_answer\": " << fals
                << ", \"context_success\": " << csucc << ", \"context_abstain\": " << cabst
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
                << ", \"hint_exact_rate\": " << fmt(mean_of(v, [](const Row & r) { return r.hint_exact ? 1.0 : 0.0; }), 4)
                << ", \"hint_recall_mean\": " << fmt(mean_of(v, [](const Row & r) { return r.hint_recall; }), 4)
                << ", \"hint_precision_mean\": " << fmt(mean_of(v, [](const Row & r) { return r.hint_precision; }), 4)
                << ", \"hint_emitted_rate\": " << fmt(mean_of(v, [](const Row & r) { return r.hints > 0 ? 1.0 : 0.0; }), 4)
                << ", \"dp_used_rate\": " << fmt(mean_of(v, [](const Row & r) { return r.dp_used ? 1.0 : 0.0; }), 4)
                << ", \"dp_exact_rate\": " << fmt(mean_of(v, [](const Row & r) { return r.dp_exact ? 1.0 : 0.0; }), 4)
                << ", \"path_conflict_rate\": " << fmt(mean_of(v, [](const Row & r) { return r.path_conflict ? 1.0 : 0.0; }), 4)
                << ", \"mean_confidence\": " << fmt(mean_of(v, [](const Row & r) { return r.confidence; }), 4)
                << ", \"mean_margin\": " << fmt(mean_of(v, [](const Row & r) { return r.margin; }), 4)
                << ", \"deterministic_all\": " << (all_of(v, [](const Row & r) { return r.deterministic; }) ? "true" : "false")
                << ", \"budget_ok_all\": " << (all_of(v, [](const Row & r) { return r.budget_ok; }) ? "true" : "false")
                << "}" << (a + 1 < n_arms ? "," : "") << "\n";
        }
        out << "    ]}" << (f + 1 < n_fams ? "," : "") << "\n";
    }
    out << "  ],\n";

    out << "  \"gating_ablation\": [\n";
    bool first_gate = true;
    for (int a = 0; a < n_arms; ++a) {
        if (!arm_is_router(g_active_arms[a])) continue;
        if (!first_gate) out << ",\n";
        first_gate = false;
        out << "    {\"arm\": \"" << jesc(kArms[g_active_arms[a]].name) << "\", \"families\": [";
        for (int f = 0; f < n_fams; ++f) {
            int n = 0, s = 0, ab = 0, fa = 0;
            for (const auto & r : rows) {
                if (r.arm != a) continue;
                const QueryTask & q = queries[r.qi];
                if (q.family != f) continue;
                ++n;
                if (r.gated_outcome == 0) ++s;
                else if (r.gated_outcome == 1) ++ab; else ++fa;
            }
            out << (f ? ", " : "") << "{\"family\": " << f << ", \"n\": " << n
                << ", \"success\": " << s << ", \"abstain\": " << ab
                << ", \"false_answer\": " << fa << "}";
        }
        out << "]}";
    }
    out << "\n  ],\n";

    auto combine_arms = [&](std::ostringstream & os, const std::vector<int> & fams) {
        os << "[";
        for (int a = 0; a < n_arms; ++a) {
            std::vector<const Row *> v;
            for (const auto & r : rows) {
                int fam = queries[r.qi].family;
                if (r.arm != a) continue;
                if (std::find(fams.begin(), fams.end(), fam) == fams.end()) continue;
                v.push_back(&r);
            }
            const int n = static_cast<int>(v.size());
            const int s = count_out(v, 0), ab = count_out(v, 1), fa = count_out(v, 2);
            os << (a ? ", " : "") << "{\"arm\": \"" << jesc(kArms[g_active_arms[a]].name)
               << "\", \"n\": " << n << ", \"success\": " << s
               << ", \"abstain\": " << ab << ", \"false_answer\": " << fa
               << ", \"success_rate\": " << fmt(n ? double(s) / n : 0.0)
               << ", \"abstain_rate\": " << fmt(n ? double(ab) / n : 0.0)
               << ", \"false_rate\": " << fmt(n ? double(fa) / n : 0.0)
               << ", \"mean_tokens\": " << fmt(mean_of(v, [](const Row & r) { return double(r.tokens); }), 2)
               << ", \"mean_evals\": " << fmt(mean_of(v, [](const Row & r) { return double(r.evals); }), 2)
               << ", \"mean_latency_us\": " << fmt(mean_of(v, [](const Row & r) { return r.latency_ns / 1000.0; }), 2)
               << ", \"hint_exact_rate\": " << fmt(mean_of(v, [](const Row & r) { return r.hint_exact ? 1.0 : 0.0; }), 4)
               << ", \"hint_recall_mean\": " << fmt(mean_of(v, [](const Row & r) { return r.hint_recall; }), 4)
               << ", \"hint_precision_mean\": " << fmt(mean_of(v, [](const Row & r) { return r.hint_precision; }), 4)
               << ", \"hint_emitted_rate\": " << fmt(mean_of(v, [](const Row & r) { return r.hints > 0 ? 1.0 : 0.0; }), 4)
               << ", \"budget_ok_all\": " << (all_of(v, [](const Row & r) { return r.budget_ok; }) ? "true" : "false")
               << "}";
        }
        os << "]";
    };
    std::vector<int> ans_fams, abst_fams;
    for (int f = 0; f < n_fams; ++f) {
        if (family_abstain(f)) abst_fams.push_back(f); else ans_fams.push_back(f);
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

    out << "  \"paired\": {\n";
    auto paired_fams = [&](const std::string & name, const std::vector<int> & fams,
                           int armA, int armB, int metric) {
        struct P { int n = 0, a = 0, b = 0, ao = 0, bo = 0; double p = 1.0; double td = 0.0; double lo = 0.0, hi = 0.0; } st;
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
            const Row & ra = *kv.second; const Row & rb = *it->second;
            auto hit = [&](const Row & r) {
                if (metric == 1) return r.outcome == 1;
                if (metric == 2) return r.outcome == 2;
                return r.outcome == 0;
            };
            const bool ha = hit(ra), hb = hit(rb);
            ++st.n; if (ha) ++st.a; if (hb) ++st.b;
            if (ha && !hb) ++st.ao;
            if (!ha && hb) ++st.bo;
            deltas.push_back(double(ra.tokens) - double(rb.tokens));
        }
        st.p = mcnemar_exact_two_sided(st.ao, st.bo);
        for (double d : deltas) st.td += d;
        if (!deltas.empty()) st.td /= double(deltas.size());
        const auto ci = bootstrap_ci(deltas, 0xC0FFEEull + static_cast<uint64_t>(st.n) * 131u +
                                             static_cast<uint64_t>(armA * 17 + armB));
        st.lo = ci.first; st.hi = ci.second;
        std::ostringstream os, ps;
        ps << std::scientific << std::setprecision(4) << st.p;
        const double ra = st.n ? double(st.a) / st.n : 0.0;
        const double rb = st.n ? double(st.b) / st.n : 0.0;
        os << "{\"name\": \"" << jesc(name) << "\", \"metric\": \""
           << (metric == 1 ? "abstain" : (metric == 2 ? "false_answer" : "success"))
           << "\", \"n\": " << st.n << ", \"a_hits\": " << st.a
           << ", \"b_hits\": " << st.b << ", \"a_rate\": " << fmt(ra)
           << ", \"b_rate\": " << fmt(rb) << ", \"delta_a_minus_b\": " << fmt(ra - rb)
           << ", \"discordant_a_only\": " << st.ao << ", \"discordant_b_only\": " << st.bo
           << ", \"mcnemar_exact_p\": " << ps.str()
           << ", \"token_delta_mean\": " << fmt(st.td, 3)
           << ", \"token_delta_ci95\": [" << fmt(st.lo, 3) << ", " << fmt(st.hi, 3) << "]}";
        return std::make_pair(os.str(), st.p);
    };
    auto is_primary_control = [&](const std::string & n) {
        if (n == "C-Full") return false;
        if (n.rfind("C-", 0) == 0) return true;
        if (n.rfind("M-MR2-", 0) == 0) return true;
        if (n.rfind("M-MR1-", 0) == 0) return true;
        if (n.rfind("V-MR1-", 0) == 0) return true;
        return false;
    };
    std::vector<std::pair<std::string, double>> control_ps;
    out << "    \"answerable_success\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int a = 1; a < n_arms; ++a) {
            auto res = paired_fams(std::string("Primary vs ") + kArms[g_active_arms[a]].name,
                                   ans_fams, 0, a, 0);
            lines.push_back(res.first);
            if (is_primary_control(kArms[g_active_arms[a]].name))
                control_ps.push_back({kArms[g_active_arms[a]].name, res.second});
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"abstain_correct\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int a = 1; a < n_arms; ++a) {
            auto res = paired_fams(std::string("Primary vs ") + kArms[g_active_arms[a]].name,
                                   abst_fams, 0, a, 1);
            lines.push_back(res.first);
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"false_answers_abstain\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int a = 1; a < n_arms; ++a) {
            auto res = paired_fams(std::string("Primary vs ") + kArms[g_active_arms[a]].name,
                                   abst_fams, 0, a, 2);
            lines.push_back(res.first);
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"by_family\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int f = 0; f < n_fams; ++f) {
            const int metric = family_abstain(f) ? 1 : 0;
            for (int a = 1; a < n_arms; ++a) {
                auto res = paired_fams(std::string("F") + std::to_string(f) + " Primary vs " +
                                           kArms[g_active_arms[a]].name, {f}, 0, a, metric);
                lines.push_back(res.first);
            }
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n";
    {
        struct HP { std::string name; double raw; double adj; };
        std::vector<HP> v;
        for (const auto & p : control_ps) v.push_back({p.first, p.second, p.second});
        std::sort(v.begin(), v.end(), [](const HP & a, const HP & b) { return a.raw < b.raw; });
        double running = 0.0;
        for (size_t i = 0; i < v.size(); ++i) {
            double adj = std::min(1.0, v[i].raw * static_cast<double>(v.size() - i));
            running = std::max(running, adj); v[i].adj = running;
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
            out << "{\"control\": \"" << jesc(p.first) << "\", \"raw_p\": " << rs.str()
                << ", \"holm_adjusted_p\": " << as.str() << "}";
        }
        out << "\n    ],\n";
        std::vector<std::pair<std::string, double>> ablation_ps;
        for (int a = 1; a < n_arms; ++a) {
            const std::string nm = kArms[g_active_arms[a]].name;
            if (nm.rfind("M-MR3-", 0) != 0) continue;
            if (nm.rfind("M-MR3-Calib-", 0) == 0) continue;
            auto res = paired_fams(std::string("Primary vs ") + nm, ans_fams, 0, a, 0);
            ablation_ps.push_back({nm, res.second});
        }
        std::vector<HP> av;
        for (const auto & p : ablation_ps) av.push_back({p.first, p.second, p.second});
        std::sort(av.begin(), av.end(), [](const HP & a, const HP & b) { return a.raw < b.raw; });
        running = 0.0;
        for (size_t i = 0; i < av.size(); ++i) {
            double adj = std::min(1.0, av[i].raw * static_cast<double>(av.size() - i));
            running = std::max(running, adj); av[i].adj = running;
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
            out << "{\"arm\": \"" << jesc(p.first) << "\", \"raw_p\": " << rs.str()
                << ", \"holm_adjusted_p\": " << as.str() << "}";
        }
        out << "\n    ]\n";
    }
    out << "  },\n";

    out << "  \"queries\": [\n";
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const auto & q = queries[qi];
        out << "    [" << qi << ",\"" << jesc(q.qid) << "\"," << q.family << ",\""
            << jesc(q.split) << "\",\"" << jesc(q.repo) << "\",\"" << jesc(q.seed)
            << "\"," << q.hops << "," << q.token_budget << "," << q.item_budget
            << ",\"" << jesc(q.truth) << "\",\"" << jesc(q.witness_ids) << "\","
            << q.as_of << ",\"" << jesc(q.hint_truth) << "\"]"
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
            << "," << (r.hint_exact ? 1 : 0) << "," << fmt(r.hint_recall, 4)
            << "," << fmt(r.hint_precision, 4)
            << "," << fmt(r.confidence, 4) << "," << fmt(r.margin, 4)
            << ",\"" << jesc(r.gate_reason) << "\",\"" << outcome_code(r.context_outcome) << "\""
            << "," << (r.dp_used ? 1 : 0) << "," << (r.dp_exact ? 1 : 0)
            << "," << (r.path_conflict ? 1 : 0) << "]"
            << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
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
