// P2-MR4 unit tests/cutwires: opt-in memory-router production seam, limits,
// fail-closed typed statuses, provenance/receipt tamper detection, bounded
// persistence, canary and HTTP/JSON adapter. Deterministic classical CPU only.

#include "cyber_llama/memory_router_production_http.hpp"
#include "cyber_llama/memory_router_production_seam.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::memory_router;

struct Runner {
    int passed = 0;
    int failed = 0;
    void check(bool cond, const char * expr, const char * file, int line) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr);
        }
    }
};
Runner g;
#define CHECK(expr) g.check((expr), #expr, __FILE__, __LINE__)

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string old;
    ScopedEnv(const char * n, const char * value) : name(n) {
        const char * cur = std::getenv(n);
        if (cur != nullptr) {
            had = true;
            old = cur;
        }
        if (value != nullptr) setenv(n, value, 1);
        else unsetenv(n);
    }
    ~ScopedEnv() {
        if (had) setenv(name.c_str(), old.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

cyber_llama::memory_chain::Record rec(const std::string & id, const std::string & text,
                         uint64_t ts = 10, double importance = 0.5) {
    cyber_llama::memory_chain::Record r;
    r.id = id;
    r.text = text;
    r.timestamp = ts;
    r.importance = importance;
    return r;
}

SeamRequest chain_request() {
    SeamRequest req;
    req.records.push_back(rec("r1", "FACT E1 includes E2 ."));
    req.records.push_back(rec("r2", "FACT E2 includes E3 ."));
    req.query.id = "q-chain";
    req.query.seed_entity = "E1";
    req.query.question = "Starting from E1 follow the includes relation for 2 hops. Which entity is reached?";
    req.query.hops = 2;
    req.query.token_budget = 64;
    req.query.item_budget = 4;
    return req;
}

SeamRequest ambiguous_request() {
    SeamRequest req;
    req.records.push_back(rec("a1", "FACT E1 includes E2 ."));
    req.records.push_back(rec("a2", "FACT E1 includes E3 ."));
    req.query.id = "q-amb";
    req.query.seed_entity = "E1";
    req.query.question = "Starting from E1 follow the includes relation for 1 hop. Which entity is reached?";
    req.query.hops = 1;
    req.query.token_budget = 64;
    req.query.item_budget = 4;
    return req;
}

SeamConfig enabled_config() {
    SeamConfig cfg;
    cfg.enabled = true;
    cfg.flag_state = FlagState::Enabled;
    cfg.flag_raw = "1";
    cfg.flag_reason = "OK:opt-in-enabled";
    cfg.preset_name = "mr3-primary";
    cfg.router = production_default_router_config(2);
    cfg.limits = SeamLimits{};
    return cfg;
}

bool has_prefix(const std::string & s, const char * p) {
    return s.rfind(p, 0) == 0;
}

void test_flag_and_canary() {
    {
        ScopedEnv e(kOptInEnv, nullptr);
        const FlagInfo f = opt_in_flag_from_env();
        CHECK(f.state == FlagState::Disabled);
        CHECK(f.reason == "NODATA:production-seam-disabled:flag-unset");
        CHECK(!opt_in_flag_enabled());
        const SeamConfig cfg = config_from_env();
        CHECK(!cfg.enabled);
    }
    {
        ScopedEnv e(kOptInEnv, "1");
        const FlagInfo f = opt_in_flag_from_env();
        CHECK(f.state == FlagState::Enabled);
        CHECK(opt_in_flag_enabled());
        const SeamConfig cfg = config_from_env();
        CHECK(cfg.enabled);
    }
    {
        ScopedEnv e(kOptInEnv, "0");
        CHECK(opt_in_flag_from_env().state == FlagState::Disabled);
        CHECK(!opt_in_flag_enabled());
        const SeamConfig cfg = config_from_env();
        CHECK(!cfg.enabled);
    }
    {
        ScopedEnv e(kOptInEnv, "2");
        const FlagInfo f = opt_in_flag_from_env();
        CHECK(f.state == FlagState::Invalid);
        CHECK(!opt_in_flag_enabled());
        CHECK(config_from_env().flag_reason == "NODATA:production-seam-disabled:flag-invalid");
    }
    {
        ScopedEnv e(kOptInEnv, "yes");
        CHECK(opt_in_flag_from_env().state == FlagState::Invalid);
    }
    const CanaryResult c = run_canary();
    CHECK(c.ok);
    CHECK(c.disabled_cutwire_ok);
    CHECK(c.enabled_path_ok);
    CHECK(c.receipt_ok);
    CHECK(c.tamper_detected);
    CHECK(c.status == "OK");
    CHECK(c.answer == "E3");
    CHECK(c.receipt_sha256.size() == 64u);
    CHECK(c.detail == "OK:canary");
}

void test_disabled_cutwire() {
    SeamConfig off = enabled_config();
    off.enabled = false;
    off.flag_state = FlagState::Disabled;
    off.flag_reason = "NODATA:production-seam-disabled:flag-unset";
    const SeamResult res = route_request(chain_request(), off);
    CHECK(!res.ok);
    CHECK(!res.denied);
    CHECK(res.disposition == Disposition::Disabled);
    CHECK(res.status == "NODATA:production-seam-disabled:flag-unset");
    CHECK(res.answer.empty());
    CHECK(res.hints.empty());
    CHECK(res.selected_ids.empty());
    CHECK(res.tokens == 0 && res.bytes == 0 && res.evals == 0);
    CHECK(res.receipt_sha256.size() == 64u);
    CHECK(verify_receipt(res));
    CHECK(verify_provenance(res));
}

void test_schema_and_limits() {
    SeamConfig cfg = enabled_config();
    const SeamRequest base = chain_request();

    {
        SeamRequest r = base;
        r.records.clear();
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && !res.ok && res.status == "NODATA:seam-schema:empty-records");
        CHECK(res.answer.empty() && res.hints.empty());
    }
    {
        SeamRequest r = base;
        r.records.push_back(rec("r1", "FACT E1 includes E9 ."));
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:duplicate-record-id");
        CHECK(res.answer.empty());
    }
    {
        SeamRequest r = base;
        r.records[0].id.clear();
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:record-id");
    }
    {
        SeamRequest r = base;
        r.records[0].importance = std::numeric_limits<double>::quiet_NaN();
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:importance-nonfinite");
    }
    {
        SeamRequest r = base;
        r.query.id.clear();
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:query-id");
    }
    {
        SeamRequest r = base;
        r.query.seed_entity.clear();
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:seed-entity");
    }
    {
        SeamRequest r = base;
        r.query.question.clear();
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:question");
    }
    {
        SeamRequest r = base;
        r.query.hops = 0;
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:hops");
    }
    {
        SeamRequest r = base;
        r.query.hops = 99;
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-limit:hops");
    }
    {
        SeamRequest r = base;
        r.query.token_budget = 0;
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:token-budget");
    }
    {
        SeamRequest r = base;
        r.query.token_budget = 999999;
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-limit:token-budget");
    }
    {
        SeamRequest r = base;
        r.query.item_budget = 0;
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-schema:item-budget");
    }
    {
        SeamRequest r = base;
        r.query.item_budget = 9999;
        const SeamResult res = route_request(r, cfg);
        CHECK(res.denied && res.status == "NODATA:seam-limit:item-budget");
    }
    {
        SeamConfig tight = cfg;
        tight.limits.max_records = 1;
        const SeamResult res = route_request(base, tight);
        CHECK(res.denied && res.status == "NODATA:seam-limit:records");
    }
    {
        SeamConfig tight = cfg;
        tight.limits.max_record_text_bytes = 4;
        const SeamResult res = route_request(base, tight);
        CHECK(res.denied && res.status == "NODATA:seam-limit:record-bytes");
    }
    {
        SeamConfig tight = cfg;
        tight.limits.max_total_text_bytes = 10;
        const SeamResult res = route_request(base, tight);
        CHECK(res.denied && res.status == "NODATA:seam-limit:total-bytes");
    }
    {
        SeamConfig tight = cfg;
        tight.limits.max_question_chars = 5;
        const SeamResult res = route_request(base, tight);
        CHECK(res.denied && res.status == "NODATA:seam-limit:question-bytes");
    }
    {
        SeamConfig bad = cfg;
        bad.limits.max_records = 0;
        const SeamResult res = route_request(base, bad);
        CHECK(res.denied && has_prefix(res.status, "NODATA:seam-config-invalid:"));
        CHECK(res.answer.empty());
    }
    {
        SeamConfig tight = cfg;
        tight.limits.max_estimated_memory_bytes = 1024;
        const SeamResult res = route_request(base, tight);
        CHECK(res.denied && res.status == "NODATA:seam-limit:memory-estimate");
        CHECK(res.answer.empty());
        CHECK(res.estimated_memory_bytes > 1024u);
    }
    {
        SeamConfig bad = cfg;
        bad.router.graph_max_paths = 999999;
        const SeamResult res = route_request(base, bad);
        CHECK(res.denied && res.status == "NODATA:seam-limit:router-paths");
    }
    {
        SeamConfig bad = cfg;
        bad.router.graph_gate_max_paths = 999999;
        const SeamResult res = route_request(base, bad);
        CHECK(res.denied && res.status == "NODATA:seam-limit:router-gate-paths");
    }
    {
        SeamConfig bad = cfg;
        bad.router.graph_dp_max_states = 999999;
        const SeamResult res = route_request(base, bad);
        CHECK(res.denied && res.status == "NODATA:seam-limit:router-dp-states");
    }
    {
        SeamConfig bad = cfg;
        bad.router.graph_conflict_penalty = std::numeric_limits<double>::infinity();
        const SeamResult res = route_request(base, bad);
        CHECK(res.denied && res.status == "NODATA:seam-schema:router-config-nonfinite");
    }
    {
        SeamConfig deadline = cfg;
        deadline.limits.max_elapsed_us = 1;
        SeamRequest big = base;
        for (int i = 0; i < 120; ++i) {
            big.records.push_back(rec("x" + std::to_string(i),
                                      "FACT E1 includes E" + std::to_string(100 + i) + " ."));
        }
        const SeamResult res = route_request(big, deadline);
        CHECK(res.denied && res.status == "NODATA:seam-deadline-exceeded");
        CHECK(res.answer.empty());
        CHECK(verify_receipt(res));
    }
}

void test_valid_route_and_tamper() {
    const SeamConfig cfg = enabled_config();
    const SeamRequest req = chain_request();
    const SeamResult res = route_request(req, cfg);
    CHECK(res.ok);
    CHECK(res.verified);
    CHECK(!res.denied);
    CHECK(res.disposition == Disposition::Answered);
    CHECK(res.status == "OK");
    CHECK(res.answer == "E3");
    CHECK(!res.selected_ids.empty());
    CHECK(res.tokens > 0);
    CHECK(res.bytes > 0);
    CHECK(res.evals > 0);
    CHECK(res.estimated_memory_bytes > 0);
    CHECK(res.provenance_json.find("cyber.memory_router.provenance.v1") != std::string::npos);
    CHECK(res.provenance_sha256.size() == 64u);
    CHECK(res.receipt_sha256.size() == 64u);
    CHECK(verify_receipt(res));
    CHECK(verify_provenance(res));
    CHECK(cyber_llama::context_selector::sha256_hex(res.provenance_json) == res.provenance_sha256);

    {
        SeamResult t = res;
        t.answer = "E4";
        CHECK(!verify_receipt(t));
    }
    {
        SeamResult t = res;
        t.status = "NODATA:tamper";
        CHECK(!verify_receipt(t));
    }
    {
        SeamResult t = res;
        t.hints.push_back("E3");
        CHECK(!verify_receipt(t));
    }
    {
        SeamResult t = res;
        t.selected_ids.push_back("r3");
        CHECK(!verify_receipt(t));
    }
    {
        SeamResult t = res;
        t.tokens += 1;
        CHECK(!verify_receipt(t));
    }
    {
        SeamResult t = res;
        t.bytes += 1;
        CHECK(!verify_receipt(t));
    }
    {
        SeamResult t = res;
        t.evals += 1;
        CHECK(!verify_receipt(t));
    }
    {
        SeamResult t = res;
        t.provenance_json.push_back(' ');
        CHECK(verify_receipt(t)); // receipt binds provenance_sha256, not the JSON copy
        CHECK(!verify_provenance(t));
    }
    {
        SeamResult t = res;
        t.router.receipt_sha256 = "0";
        CHECK(!verify_receipt(t));
    }
}

void test_abstain_and_hints() {
    const SeamConfig cfg = enabled_config();
    const SeamResult res = route_request(ambiguous_request(), cfg);
    CHECK(!res.ok);
    CHECK(!res.denied);
    CHECK(res.disposition == Disposition::Abstained);
    CHECK(has_prefix(res.status, "NODATA:"));
    CHECK(res.answer.empty());
    CHECK(!res.verified);
    CHECK(res.hints.size() == 2u);
    CHECK(res.hints[0] == "E2" && res.hints[1] == "E3");
    CHECK(res.receipt_sha256.size() == 64u);
    CHECK(verify_receipt(res));
    CHECK(verify_provenance(res));
    SeamResult t = res;
    t.hints.clear();
    CHECK(!verify_receipt(t));
}

void test_persistence() {
    const std::string dir = "/tmp/opencode/w13_nextgen_p2mr4/test_tmp";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string log = dir + "/seam_receipts.jsonl";
    {
        SeamConfig cfg = enabled_config();
        cfg.persist_receipts = true;
        cfg.receipt_log_path = log;
        const SeamResult res = route_request(chain_request(), cfg);
        CHECK(res.ok && res.answer == "E3");
        CHECK(res.receipt_persisted);
        CHECK(verify_receipt(res));
        std::ifstream in(log);
        std::string line;
        std::getline(in, line);
        CHECK(!line.empty());
        CHECK(line.find(res.receipt_sha256) != std::string::npos);
        std::string extra;
        CHECK(!std::getline(in, extra));
    }
    {
        SeamConfig cfg = enabled_config();
        cfg.persist_receipts = true;
        cfg.receipt_log_path = log;
        const SeamResult res = route_request(chain_request(), cfg);
        CHECK(res.receipt_persisted);
        std::ifstream in(log);
        int lines = 0;
        std::string line;
        while (std::getline(in, line)) ++lines;
        CHECK(lines == 2);
    }
    {
        SeamConfig cfg = enabled_config();
        cfg.persist_receipts = true;
        cfg.receipt_log_path = log;
        cfg.limits.max_persist_bytes = 10;
        const SeamResult res = route_request(chain_request(), cfg);
        CHECK(res.denied && res.status == "NODATA:seam-persist-limit:bytes");
        CHECK(res.answer.empty());
        CHECK(!res.receipt_persisted);
        CHECK(verify_receipt(res));
    }
    {
        SeamConfig cfg = enabled_config();
        cfg.persist_receipts = true;
        cfg.receipt_log_path = "/nonexistent-dir-p2mr4/seam.jsonl";
        const SeamResult res = route_request(chain_request(), cfg);
        CHECK(res.denied && res.status == "NODATA:seam-persist-failed:open");
        CHECK(res.answer.empty());
        CHECK(!res.receipt_persisted);
        CHECK(verify_receipt(res));
    }
    std::filesystem::remove_all(dir, ec);
}

std::string json_request(const std::string & question) {
    nlohmann::json j;
    j["records"] = nlohmann::json::array({
        {{"id", "r1"}, {"text", "FACT E1 includes E2 ."}, {"timestamp", 10}, {"importance", 0.5}},
        {{"id", "r2"}, {"text", "FACT E2 includes E3 ."}, {"timestamp", 10}, {"importance", 0.5}},
    });
    j["query"] = {{"id", "q-http"}, {"seed_entity", "E1"}, {"question", question},
                  {"hops", 2}, {"token_budget", 64}, {"item_budget", 4}};
    return j.dump();
}

void test_http_adapter() {
    const std::string q = "Starting from E1 follow the includes relation for 2 hops. Which entity is reached?";
    {
        ScopedEnv f(kOptInEnv, nullptr);
        const http::HttpResponse r = http::handle_request(json_request(q));
        CHECK(r.status == 404);
        nlohmann::json j = nlohmann::json::parse(r.body);
        CHECK(j["ok"] == false);
        CHECK(j["disposition"] == "disabled");
        CHECK(j["status"] == "NODATA:production-seam-disabled:flag-unset");
        CHECK(j["answer"] == "");
        CHECK(j["receipt_sha256"].get<std::string>().size() == 64u);
    }
    {
        ScopedEnv f(kOptInEnv, "1");
        const http::HttpResponse r = http::handle_request(json_request(q));
        CHECK(r.status == 200);
        nlohmann::json j = nlohmann::json::parse(r.body);
        CHECK(j["ok"] == true);
        CHECK(j["disposition"] == "answered");
        CHECK(j["status"] == "OK");
        CHECK(j["answer"] == "E3");
        CHECK(j["receipt_sha256"].get<std::string>().size() == 64u);
        CHECK(j["provenance_sha256"].get<std::string>().size() == 64u);
        CHECK(j["provenance"]["opt_in"] == true);
        CHECK(j["provenance"]["records"] == 2);
        CHECK(j["router"]["receipt_sha256"].get<std::string>().size() == 64u);

        const http::HttpResponse bad = http::handle_request("{not json");
        CHECK(bad.status == 400);
        CHECK(nlohmann::json::parse(bad.body)["status"] == "NODATA:seam-schema:invalid-json");

        nlohmann::json extra = nlohmann::json::parse(json_request(q));
        extra["unexpected"] = 1;
        const http::HttpResponse rextra = http::handle_request(extra.dump());
        CHECK(rextra.status == 400);
        CHECK(nlohmann::json::parse(rextra.body)["status"] == "NODATA:seam-schema:bad-envelope");

        nlohmann::json empty = nlohmann::json::parse(json_request(q));
        empty["records"] = nlohmann::json::array();
        const http::HttpResponse rempty = http::handle_request(empty.dump());
        CHECK(rempty.status == 400);
        CHECK(nlohmann::json::parse(rempty.body)["status"] == "NODATA:seam-schema:empty-records");

        nlohmann::json zero = nlohmann::json::parse(json_request(q));
        zero["query"]["hops"] = 0;
        const http::HttpResponse rzero = http::handle_request(zero.dump());
        CHECK(rzero.status == 400);
        CHECK(nlohmann::json::parse(rzero.body)["status"] == "NODATA:seam-schema:hops");

        nlohmann::json amb = nlohmann::json::parse(json_request(
            "Starting from E1 follow the includes relation for 1 hop. Which entity is reached?"));
        amb["records"] = nlohmann::json::array({
            {{"id", "a1"}, {"text", "FACT E1 includes E2 ."}},
            {{"id", "a2"}, {"text", "FACT E1 includes E3 ."}},
        });
        amb["query"]["hops"] = 1;
        const http::HttpResponse ramb = http::handle_request(amb.dump());
        CHECK(ramb.status == 200);
        nlohmann::json ja = nlohmann::json::parse(ramb.body);
        CHECK(ja["ok"] == false);
        CHECK(ja["disposition"] == "abstained");
        CHECK(ja["answer"] == "");
        CHECK(ja["hints"].size() == 2);
    }
    {
        ScopedEnv f(kOptInEnv, "1");
        ScopedEnv l(kReceiptLogEnv, "/nonexistent-dir-p2mr4/http.jsonl");
        const http::HttpResponse r = http::handle_request(json_request(q));
        CHECK(r.status == 503);
        nlohmann::json j = nlohmann::json::parse(r.body);
        CHECK(j["ok"] == false);
        CHECK(j["denied"] == true);
        CHECK(j["status"] == "NODATA:seam-persist-failed:open");
        CHECK(j["answer"] == "");
    }
    {
        ScopedEnv f(kOptInEnv, "1");
        const std::string huge = std::string(17u * 1024u * 1024u, ' ');
        const http::HttpResponse r = http::handle_request(huge);
        CHECK(r.status == 413);
        CHECK(nlohmann::json::parse(r.body)["status"] == "NODATA:seam-limit:request-bytes");
    }
    const std::string schema = detail::schema_json();
    CHECK(schema.find("cyber.memory_router.query_schema.v1") != std::string::npos);
    CHECK(schema.find("CYBER_MEMORY_ROUTER_PRODUCTION") != std::string::npos);
}

} // namespace

int main() {
    std::printf("test_memory_chain_router_production\n");
    test_flag_and_canary();
    test_disabled_cutwire();
    test_schema_and_limits();
    test_valid_route_and_tamper();
    test_abstain_and_hints();
    test_persistence();
    test_http_adapter();
    std::printf("test_memory_chain_router_production: %d passed, %d failed\n",
                g.passed, g.failed);
    return g.failed == 0 ? 0 : 1;
}
