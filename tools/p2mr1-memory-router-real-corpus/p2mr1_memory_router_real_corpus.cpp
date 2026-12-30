// P2-MR1 real-corpus memory-centric reasoning matched-control R&D driver.
// Deterministic classical CPU evaluation over REAL owned-repository facts
// (include graph, git commit parents, git file history, verbatim docs prose)
// with independently extracted truth labels and matched budget controls.
// No live model call in this driver; live evaluation is a separate bounded tool.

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

const char * family_name(int f) {
    switch (f) {
        case 0: return "R1_2hop_include";
        case 1: return "R2_3hop_include";
        case 2: return "R3_ambiguous_include";
        case 3: return "R4_nochain_include";
        case 4: return "R5_stale_update";
        case 5: return "R6_commit_2hop";
    }
    return "?";
}
bool family_abstain(int f) { return f == 2 || f == 3; }
int family_hops(int f) { return f == 1 ? 3 : 2; }

const char * arm_name(int a) {
    static const char * names[] = {
        "M-MHR-Full", "V-NoStale", "V-NoStructure", "V-NoChainConnectivity",
        "V-NoFocus", "V-NoVerify", "C-SelectorDirect", "C-TopK", "C-Random",
        "C-Recency", "C-HeadTrunc", "C-Uniform", "C-NoMemory", "C-Full"};
    return (a >= 0 && a < 14) ? names[a] : "?";
}
const int kNumArms = 14;
bool arm_is_router(int a) { return a <= 5; }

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

memory_chain::Config arm_config(int arm, uint32_t hops) {
    memory_chain::Config c = mhr_config(hops);
    switch (arm) {
        case 1: c.stale_policy = memory_chain::StalePolicy::Off; break;
        case 2: c.use_structural_selection = false; break;
        case 3: c.use_chain_connectivity = false; break;
        case 4: c.frontier_focus = false; break;
        case 5: c.verify_chain = false; break;
        default: break;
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

ArmRun run_arm(int arm, const std::vector<RecordRow> & recs,
               const std::vector<memory_chain::Record> & recs_plain,
               const std::map<std::string, size_t> & idx,
               const QueryTask & q) {
    ArmRun out;
    auto add_record = [&](size_t i) {
        const auto & rr = recs[i];
        out.ids.push_back(rr.rec.id);
        out.tokens += rr.tokens;
        out.bytes += rr.rec.text.size();
    };
    if (arm_is_router(arm)) {
        memory_chain::Query mq;
        mq.id = q.qid;
        mq.seed_entity = q.seed;
        mq.question = q.question;
        mq.embedding = q.embedding;
        mq.hops = q.hops;
        mq.token_budget = q.token_budget;
        mq.item_budget = q.item_budget;
        const auto res = memory_chain::route(recs_plain, mq, arm_config(arm, q.hops));
        out.ids = res.selected_ids;
        out.tokens = res.tokens;
        out.bytes = res.bytes;
        out.evals = res.evals;
        out.budget_ok = out.tokens <= q.token_budget;
        out.gated_ok = res.ok;
        out.gated_answer = res.answer;
        out.gated_status = res.status;
        out.route_receipt = res.receipt_sha256;
        return out;
    }
    switch (arm) {
        case 6: { // C-SelectorDirect
            const auto req = selector_request(recs, q);
            const auto res = context_selector::select(req);
            for (const auto & item : res.selected) {
                auto it = idx.find(item.id);
                if (it != idx.end()) add_record(it->second);
            }
            out.evals = recs.size();
            break;
        }
        case 7: { // C-TopK
            const auto req = selector_request(recs, q);
            const auto res = context_selector::select_control(req, context_selector::Control::TopK);
            for (const auto & item : res.selected) {
                auto it = idx.find(item.id);
                if (it != idx.end()) add_record(it->second);
            }
            out.evals = recs.size();
            break;
        }
        case 8: { // C-Random
            const auto req = selector_request(recs, q);
            const auto res = context_selector::select_control(req, context_selector::Control::Random);
            for (const auto & item : res.selected) {
                auto it = idx.find(item.id);
                if (it != idx.end()) add_record(it->second);
            }
            out.evals = recs.size();
            break;
        }
        case 9: { // C-Recency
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
        case 10: { // C-HeadTrunc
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
        case 11: { // C-Uniform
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
        case 12: out.evals = 0; break; // C-NoMemory
        case 13: { // C-Full ceiling (ignores budget)
            for (size_t i = 0; i < recs.size(); ++i) {
                ++out.evals;
                const auto & rr = recs[i];
                if (rr.rec.quarantine) continue;
                add_record(i);
            }
            break;
        }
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
    int gated_outcome = -1;
    uint64_t tokens = 0, bytes = 0, evals = 0;
    uint32_t selected = 0;
    bool deterministic = true;
    bool budget_ok = true;
    std::string digest;
    double latency_ns = 0.0;
};

memory_chain::SparseVector make_query_embedding(const QueryTask & q) {
    std::vector<std::pair<std::string, double>> w;
    for (const auto & t : memory_chain::tokenize(q.question)) {
        w.push_back({t, 1.0});
    }
    w.push_back({q.seed, 2.0});
    return memory_chain::features_from_weighted(w);
}

} // namespace

int main(int argc, char ** argv) {
    std::string corpus_path = "/tmp/opencode/w13_nextgen_p2mr1/data/corpus.tsv";
    std::string queries_path = "/tmp/opencode/w13_nextgen_p2mr1/data/queries.tsv";
    std::string out_path;
    std::string split_filter = "all";
    std::string live_prompts_dir;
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
    }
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
    rows.reserve(queries.size() * kNumArms);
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

    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const QueryTask & q = queries[qi];
        for (int arm = 0; arm < kNumArms; ++arm) {
            const auto t0 = clock::now();
            ArmRun r1 = run_arm(arm, recs, recs_plain, idx, q);
            const auto t1 = clock::now();
            ArmRun r2 = run_arm(arm, recs, recs_plain, idx, q);
            const memory_chain::ChainVerdict v =
                memory_chain::verify_chain(recs_plain, r1.ids, q.seed, q.hops);
            Row row;
            row.qi = qi;
            row.arm = arm;
            row.outcome = classify(v, q.truth);
            if (arm_is_router(arm)) {
                // own-gating: if ok, answer is producer-declared; compare to truth
                if (!r1.gated_ok) row.gated_outcome = 1;
                else if (!q.truth.empty() && r1.gated_answer == q.truth) row.gated_outcome = 0;
                else row.gated_outcome = 2;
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
    out << "  \"schema\": \"w13-nextgen-p2mr1-memory-router-real-corpus-payload/v1\",\n";
    out << "  \"title\": \"P2-MR1 real-corpus memory-centric reasoning matched-control payload\",\n";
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
    for (int a = 0; a < kNumArms; ++a)
        out << (a ? ", " : "") << "\"" << arm_name(a) << "\"";
    out << "],\n";
    out << "  \"families\": [";
    for (int f = 0; f < 6; ++f) {
        int n = 0;
        for (const auto & q : queries) if (q.family == f) ++n;
        out << (f ? ", " : "") << "{\"id\": " << f << ", \"name\": \"" << family_name(f)
            << "\", \"hops\": " << family_hops(f) << ", \"expected_abstain\": "
            << (family_abstain(f) ? "true" : "false") << ", \"n\": " << n << "}";
    }
    out << "],\n";

    // Per-family arm stats.
    out << "  \"per_family\": [\n";
    for (int f = 0; f < 6; ++f) {
        out << "    {\"family\": " << f << ", \"name\": \"" << family_name(f)
            << "\", \"expected_abstain\": " << (family_abstain(f) ? "true" : "false")
            << ", \"arms\": [\n";
        for (int a = 0; a < kNumArms; ++a) {
            const auto v = rows_for(a, f);
            const int n = static_cast<int>(v.size());
            const int succ = count_out(v, 0);
            const int abst = count_out(v, 1);
            const int fals = count_out(v, 2);
            const Wilson ws = wilson(succ, n), wa = wilson(abst, n), wf = wilson(fals, n);
            out << "      {\"arm\": \"" << arm_name(a) << "\", \"n\": " << n
                << ", \"success\": " << succ << ", \"abstain\": " << abst
                << ", \"false_answer\": " << fals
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
                << ", \"deterministic_all\": " << (all_of(v, [](const Row & r) { return r.deterministic; }) ? "true" : "false")
                << ", \"budget_ok_all\": " << (all_of(v, [](const Row & r) { return r.budget_ok; }) ? "true" : "false")
                << "}" << (a + 1 < kNumArms ? "," : "") << "\n";
        }
        out << "    ]}" << (f < 5 ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Gating ablation (router self-reported ok/answer vs truth) by family.
    out << "  \"gating_ablation\": [\n";
    for (int a = 0; a <= 5; ++a) {
        out << "    {\"arm\": \"" << arm_name(a) << "\", \"families\": [";
        for (int f = 0; f < 6; ++f) {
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
        out << "]}" << (a < 5 ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Combined answerable and abstain aggregates per arm.
    auto combine_arms = [&](std::ostringstream & os, const std::vector<int> & fams) {
        os << "[";
        for (int a = 0; a < kNumArms; ++a) {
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
    out << "  \"combined\": {\"answerable_families\": [0,1,4,5], \"answerable\": ";
    combine_arms(out, {0, 1, 4, 5});
    out << ", \"abstain_families\": [2,3], \"abstain\": ";
    combine_arms(out, {2, 3});
    out << "},\n";

    // Paired comparisons.
    out << "  \"paired\": {\n";
    out << "    \"answerable_success\": [\n      ";
    auto paired_fams = [&](const std::string & name, const std::vector<int> & fams,
                           int armA, int armB, bool abstain_metric) {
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
                if (abstain_metric) return r.outcome == 1;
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
           << (abstain_metric ? "abstain" : "success")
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
    {
        std::vector<std::string> lines;
        for (int a = 1; a < kNumArms; ++a) {
            auto res = paired_fams(std::string("Full vs ") + arm_name(a), {0, 1, 4, 5}, 0, a, false);
            lines.push_back(res.first);
            if (a >= 6) control_ps.push_back({arm_name(a), res.second});
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"abstain_correct\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int a = 1; a < kNumArms; ++a) {
            auto res = paired_fams(std::string("Full vs ") + arm_name(a), {2, 3}, 0, a, true);
            lines.push_back(res.first);
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n    \"by_family\": [\n      ";
    {
        std::vector<std::string> lines;
        for (int f = 0; f < 6; ++f) {
            const bool abst = family_abstain(f);
            for (int a = 1; a < kNumArms; ++a) {
                auto res = paired_fams(std::string("F") + std::to_string(f) + " Full vs " +
                                           arm_name(a), {f}, 0, a, abst);
                lines.push_back(res.first);
            }
        }
        for (size_t i = 0; i < lines.size(); ++i) out << (i ? ",\n      " : "") << lines[i];
    }
    out << "\n    ],\n";
    // Holm over primary budget controls on answerable success.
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
            << ",\"" << r.digest << "\"]" << (i + 1 < rows.size() ? "," : "") << "\n";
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
