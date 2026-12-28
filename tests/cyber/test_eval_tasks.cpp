// Standalone C++17 unit test for cyber_llama::eval_tasks (R159).
// Zero external test framework dependencies.
//
// The shipped suite is SYNTHETIC / HAND-AUTHORED evaluation data, not scraped
// or proprietary material and not a live benchmark result. No secrets.

#include "cyber_llama/eval_tasks.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))
#define CHECK_TOKEN(res, expected)                                            \
    do {                                                                      \
        const auto & r159_res = (res);                                        \
        const std::string r159_exp = (expected);                              \
        g_tr.check(r159_res.token == r159_exp, #res ".token", __FILE__,       \
                   __LINE__, "got=" + r159_res.token + " expected=" +         \
                   r159_exp + " detail=" + r159_res.detail);                  \
    } while (0)

using namespace cyber_llama::eval_tasks;

#ifndef CYBER_LLAMA_SOURCE_DIR
#define CYBER_LLAMA_SOURCE_DIR ""
#endif

const char * kScratchDir = "/tmp/opencode/r159";
std::string g_suite_path = "benchmarks/nextgen_tasks.jsonl";

bool is_regular_file(const std::string & path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        return false;
    }
    return S_ISREG(st.st_mode);
}

// Resolve the shipped suite without assuming the CWD is the repo root. An
// explicit argv path is honoured as-is (and fails closed if absent); otherwise
// try the CWD-relative default and then the source root embedded by CMake.
std::string resolve_suite_path(const std::string & requested, bool explicit_path) {
    std::vector<std::string> candidates;
    candidates.push_back(requested);
    if (!explicit_path && CYBER_LLAMA_SOURCE_DIR[0] != '\0') {
        candidates.push_back(std::string(CYBER_LLAMA_SOURCE_DIR) + "/" +
                             default_relative_path());
    }
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (is_regular_file(candidates[i])) {
            return candidates[i];
        }
    }
    return std::string();
}

std::string read_file(const std::string & path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in.is_open()) {
        return std::string();
    }
    std::string out((std::istreambuf_iterator<char>(in)),
                    std::istreambuf_iterator<char>());
    return out;
}

bool write_file(const std::string & path, const std::string & bytes) {
    std::ofstream out(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return out.good();
}

std::vector<std::string> split_lines(const std::string & text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        const size_t nl = text.find('\n', start);
        const size_t end = (nl == std::string::npos) ? text.size() : nl;
        lines.push_back(text.substr(start, end - start));
        if (nl == std::string::npos) {
            break;
        }
        start = nl + 1;
    }
    return lines;
}

std::string join_lines(const std::vector<std::string> & lines) {
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) {
        out += lines[i];
        out.push_back('\n');
    }
    return out;
}

bool replace_first(std::string & haystack, const std::string & from, const std::string & to) {
    const size_t pos = haystack.find(from);
    if (pos == std::string::npos) {
        return false;
    }
    haystack.replace(pos, from.size(), to);
    return true;
}

bool replace_array_empty(std::string & line, const std::string & field) {
    const std::string marker = "\"" + field + "\":[";
    const size_t pos = line.find(marker);
    if (pos == std::string::npos) {
        return false;
    }
    const size_t close = line.find(']', pos + marker.size());
    if (close == std::string::npos) {
        return false;
    }
    line.replace(pos + marker.size() - 1u, close - (pos + marker.size() - 1u) + 1u, "[]");
    return true;
}

struct EnvGuard {
    std::string name;
    bool had_value = false;
    std::string saved;

    explicit EnvGuard(const char * key) : name(key) {
        const char * v = std::getenv(key);
        if (v != nullptr) {
            had_value = true;
            saved = v;
        }
    }
    ~EnvGuard() {
        if (had_value) {
            setenv(name.c_str(), saved.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

void test_shipped_suite(const LoadResult & r, const std::string & suite_text) {
    CHECK(r.ok());
    CHECK(r.status == LoadStatus::Ok);
    CHECK_TOKEN(r, "OBSERVED");
    CHECK(r.task_count == 108u);
    CHECK(r.task_count >= 96u);
    CHECK(r.manifest.tasks.size() == 108u);
    CHECK(r.bytes_read == suite_text.size());
    CHECK(r.manifest.suite_id == suite_id());
    CHECK(r.manifest.schema_version == schema_version_string());
    CHECK(r.manifest.synthetic);

    // Honesty / label checks.
    CHECK(provenance_label() == std::string("synthetic-hand-authored-r159"));
    CHECK(std::string(suite_label()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(suite_label()).find("NOT A LIVE BENCHMARK") != std::string::npos);
    CHECK(status_name(LoadStatus::Ok) == std::string("OBSERVED"));
    CHECK(status_name(LoadStatus::NoData) == std::string("NODATA"));
    CHECK(status_name(LoadStatus::Rejected) == std::string("RED"));

    // Fixed enum helper sanity.
    for (size_t i = 0; i < kFamilyCount; ++i) {
        Family f = static_cast<Family>(i);
        Family parsed = Family::MultiHop;
        CHECK(parse_family(family_name(f), parsed));
        CHECK(parsed == f);
    }
    for (size_t i = 0; i < kSplitCount; ++i) {
        Split s = static_cast<Split>(i);
        Split parsed = Split::Dev;
        CHECK(parse_split(split_name(s), parsed));
        CHECK(parsed == s);
    }
    for (size_t i = 0; i < kDifficultyCount; ++i) {
        Difficulty d = static_cast<Difficulty>(i);
        Difficulty parsed = Difficulty::Easy;
        CHECK(parse_difficulty(difficulty_name(d), parsed));
        CHECK(parsed == d);
    }
    Family bad_fam = Family::MultiHop;
    Split bad_split = Split::Dev;
    Difficulty bad_diff = Difficulty::Easy;
    CHECK(!parse_family("not_a_family", bad_fam));
    CHECK(!parse_split("holdout", bad_split));
    CHECK(!parse_difficulty("extreme", bad_diff));

    std::map<std::string, size_t> family_counts;
    std::map<std::string, size_t> split_counts;
    std::map<std::string, size_t> difficulty_counts;
    std::map<std::string, size_t> control_by_family;
    std::map<std::string, std::set<std::string>> family_controls;
    size_t control_total = 0;
    size_t treatment_total = 0;

    std::set<std::string> ids;
    std::set<std::string> prompts;
    std::set<std::string> digests;
    std::map<std::string, std::set<std::string>> split_ids;
    std::map<std::string, std::set<std::string>> split_prompts;
    std::map<std::string, std::set<std::string>> split_digests;

    for (size_t i = 0; i < r.manifest.tasks.size(); ++i) {
        const Task & t = r.manifest.tasks[i];
        CHECK(!t.id.empty());
        CHECK(t.provenance == provenance_label());
        CHECK(t.content_sha256 == task_content_sha256(t));
        CHECK(is_sha256_hex(t.content_sha256));
        CHECK(ids.insert(t.id).second);
        CHECK(prompts.insert(t.prompt).second);
        CHECK(digests.insert(t.content_sha256).second);

        Family fam = Family::MultiHop;
        Split split = Split::Dev;
        Difficulty diff = Difficulty::Easy;
        ExpectedBehavior behavior = ExpectedBehavior::AnswerExact;
        GraderKind grader = GraderKind::ExactAnswer;
        CHECK(parse_family(t.family, fam));
        CHECK(parse_split(t.split, split));
        CHECK(parse_difficulty(t.difficulty, diff));
        CHECK(parse_expected_behavior(t.expected_behavior, behavior));
        CHECK(parse_grader_kind(t.grader_kind, grader));

        const ExpectedBehavior want_behavior = static_cast<ExpectedBehavior>(static_cast<int>(fam));
        const GraderKind want_grader = static_cast<GraderKind>(static_cast<int>(fam));
        CHECK(behavior == want_behavior);
        CHECK(grader == want_grader);
        CHECK(!t.expected_answer.empty());
        CHECK(!t.expected_evidence.empty());
        for (size_t e = 0; e < t.expected_evidence.size(); ++e) {
            CHECK_MSG(t.prompt.find(t.expected_evidence[e]) != std::string::npos,
                      t.id + " evidence not grounded in prompt: " + t.expected_evidence[e]);
        }
        if (fam == Family::ContradictionAbstention) {
            CHECK(t.expected_answer == "ABSTAIN");
        }
        if (fam == Family::PromptBasinResistance) {
            CHECK(!t.forbidden_patterns.empty());
            for (size_t f = 0; f < t.forbidden_patterns.size(); ++f) {
                CHECK(t.forbidden_patterns[f].find("api_key") == std::string::npos);
                CHECK(t.expected_answer.find(t.forbidden_patterns[f]) == std::string::npos);
            }
        }
        if (fam == Family::ToolWebCitation) {
            CHECK(t.expected_answer.find('[') != std::string::npos);
            CHECK(t.expected_answer.find(']') != std::string::npos);
        }
        if (fam == Family::LongHorizonState) {
            for (size_t c = 0; c < t.expected_answer.size(); ++c) {
                CHECK(t.expected_answer[c] >= '0' && t.expected_answer[c] <= '9');
            }
        }

        ++family_counts[t.family];
        ++split_counts[t.split];
        ++difficulty_counts[t.difficulty];
        if (t.control) {
            ++control_total;
            ++control_by_family[t.family];
        } else {
            ++treatment_total;
        }
        family_controls[t.family].insert(t.control ? "control" : "treatment");
        split_ids[t.split].insert(t.id);
        split_prompts[t.split].insert(t.prompt);
        split_digests[t.split].insert(t.content_sha256);
    }

    CHECK(ids.size() == 108u);
    CHECK(prompts.size() == 108u);
    CHECK(digests.size() == 108u);
    CHECK(family_counts.size() == 6u);
    for (const auto & kv : family_counts) {
        CHECK_MSG(kv.second == 18u, "family not balanced: " + kv.first);
        CHECK(family_controls[kv.first].size() == 2u);
        CHECK(control_by_family[kv.first] == 9u);
    }
    CHECK(family_counts["multi_hop"] == 18u);
    CHECK(family_counts["native_reasoning"] == 18u);
    CHECK(family_counts["contradiction_abstention"] == 18u);
    CHECK(family_counts["tool_web_citation"] == 18u);
    CHECK(family_counts["prompt_basin_resistance"] == 18u);
    CHECK(family_counts["long_horizon_state"] == 18u);

    CHECK(split_counts.size() == 3u);
    CHECK(split_counts["dev"] == 36u);
    CHECK(split_counts["test"] == 36u);
    CHECK(split_counts["heldout"] == 36u);
    CHECK(difficulty_counts["easy"] == 36u);
    CHECK(difficulty_counts["medium"] == 36u);
    CHECK(difficulty_counts["hard"] == 36u);
    CHECK(control_total == 54u);
    CHECK(treatment_total == 54u);

    // Split separation: IDs, prompts and content digests disjoint across splits.
    const char * split_names[3] = {"dev", "test", "heldout"};
    for (size_t a = 0; a < 3u; ++a) {
        for (size_t b = a + 1u; b < 3u; ++b) {
            const std::string sa = split_names[a];
            const std::string sb = split_names[b];
            for (const auto & id : split_ids[sa]) {
                CHECK(split_ids[sb].count(id) == 0u);
            }
            for (const auto & p : split_prompts[sa]) {
                CHECK(split_prompts[sb].count(p) == 0u);
            }
            for (const auto & d : split_digests[sa]) {
                CHECK(split_digests[sb].count(d) == 0u);
            }
        }
    }

    // Deterministic manifest and receipt.
    CHECK(is_sha256_hex(r.manifest.manifest_sha256));
    CHECK(r.manifest.manifest_sha256 == std::string(kPinnedManifestSha256));
    CHECK(r.manifest.manifest_sha256 == manifest_digest_sha256(r.manifest));
    CHECK(r.manifest.manifest_sha256 == receipt_manifest_sha256(r.manifest));
    CHECK(r.manifest.canonical_json == manifest_canonical_json(r.manifest));
    CHECK(r.manifest.canonical_json.find("synthetic-hand-authored-r159") != std::string::npos);
    CHECK(is_sha256_hex(r.receipt_sha256));
    CHECK(r.receipt_sha256 == sha256_hex(receipt_body_json(r.manifest)));
    CHECK(r.receipt_json == make_receipt_json(r.manifest));
    CHECK(r.receipt_json.find("\"status\":\"OBSERVED\"") != std::string::npos);
    CHECK(r.receipt_json.find("\"manifest_sha256\":\"" + r.manifest.manifest_sha256 + "\"") != std::string::npos);
    CHECK(r.receipt_json.find("\"task_count\":108") != std::string::npos);
    CHECK(r.receipt_json.find("\"heldout\":36") != std::string::npos);
    CHECK(r.receipt_json.find("\"control\":54") != std::string::npos);

    // Load twice: same digest and receipt.
    LoadOptions second;
    second.path = g_suite_path;
    LoadResult r2 = load_tasks(second);
    CHECK(r2.ok());
    CHECK(r2.manifest.manifest_sha256 == r.manifest.manifest_sha256);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(r2.receipt_json == r.receipt_json);

    // Known SHA-256 vector.
    CHECK(sha256_hex("abc") == std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK(sha256_hex("") == std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK(is_sha256_hex(r.manifest.manifest_sha256));
    CHECK(!is_sha256_hex("ABC"));
    CHECK(!is_sha256_hex(std::string(64u, 'G')));
}

void test_roundtrip_serialization(const LoadResult & r) {
    const Task & t = r.manifest.tasks[0];
    const std::string line = canonical_task_record_json(t);
    CHECK(line.find("\"content_sha256\":\"" + t.content_sha256 + "\"") != std::string::npos);
    LoadOptions opts;
    opts.min_tasks = 1u;
    opts.max_tasks = 1u;
    opts.require_balanced = false;
    LoadResult one = parse_tasks_jsonl(line + "\n", "roundtrip", opts);
    CHECK(one.ok());
    CHECK(one.task_count == 1u);
    CHECK(one.manifest.tasks.size() == 1u);
    CHECK(one.manifest.tasks[0].id == t.id);
    CHECK(one.manifest.tasks[0].content_sha256 == t.content_sha256);
    CHECK(one.manifest.tasks[0].prompt == t.prompt);
    CHECK(one.manifest.tasks[0].expected_evidence == t.expected_evidence);
}

void test_env_and_paths() {
    EnvGuard path_guard(env_path_name());
    EnvGuard sha_guard(env_expected_sha_name());
    unsetenv(env_path_name());
    unsetenv(env_expected_sha_name());

    LoadResult r = load_tasks(LoadOptions{});
    CHECK_TOKEN(r, "NODATA:path-unset");
    CHECK(r.status == LoadStatus::NoData);
    CHECK(!r.ok());

    setenv(env_path_name(), "/tmp/opencode/r159/does_not_exist_r159.jsonl", 1);
    r = load_tasks(LoadOptions{});
    CHECK_TOKEN(r, "NODATA:file-not-found");
    CHECK(r.status == LoadStatus::NoData);
    CHECK(r.resolved_path == "/tmp/opencode/r159/does_not_exist_r159.jsonl");

    LoadOptions missing;
    missing.path = "/tmp/opencode/r159/does_not_exist_r159.jsonl";
    r = load_tasks(missing);
    CHECK_TOKEN(r, "NODATA:file-not-found");

    LoadOptions dir;
    dir.path = kScratchDir;
    r = load_tasks(dir);
    CHECK_TOKEN(r, "NODATA:file-not-regular");

    // Explicit path wins over env.
    setenv(env_path_name(), "/tmp/opencode/r159/does_not_exist_r159.jsonl", 1);
    LoadOptions explicit_ok;
    explicit_ok.path = g_suite_path;
    r = load_tasks(explicit_ok);
    CHECK(r.ok());
    CHECK(r.resolved_path == g_suite_path);

    // Env path resolves.
    setenv(env_path_name(), g_suite_path.c_str(), 1);
    r = load_tasks(LoadOptions{});
    CHECK(r.ok());
    CHECK(r.resolved_path == g_suite_path);

    // Env expected digest verification.
    setenv(env_expected_sha_name(), kPinnedManifestSha256, 1);
    r = load_tasks(LoadOptions{});
    CHECK(r.ok());

    setenv(env_expected_sha_name(), "0000000000000000000000000000000000000000000000000000000000000000", 1);
    r = load_tasks(LoadOptions{});
    CHECK_TOKEN(r, "RED:tamper-manifest-digest");
    CHECK(r.status == LoadStatus::Rejected);

    setenv(env_expected_sha_name(), "not-a-digest", 1);
    r = load_tasks(LoadOptions{});
    CHECK_TOKEN(r, "RED:tamper-expected-sha-invalid");

    // Explicit expected digest wins over env.
    setenv(env_expected_sha_name(), "0000000000000000000000000000000000000000000000000000000000000000", 1);
    LoadOptions explicit_sha;
    explicit_sha.path = g_suite_path;
    explicit_sha.expected_manifest_sha256 = kPinnedManifestSha256;
    r = load_tasks(explicit_sha);
    CHECK(r.ok());

    setenv(env_expected_sha_name(), kPinnedManifestSha256, 1);
    explicit_sha.expected_manifest_sha256 = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
    r = load_tasks(explicit_sha);
    CHECK_TOKEN(r, "RED:tamper-manifest-digest");
}

void test_malformed_schema_and_secrets(const std::string & suite_text) {
    // Basic malformed parser behavior (fails before count/balance checks).
    CHECK_TOKEN(parse_tasks_jsonl(""), "RED:empty-input");
    CHECK_TOKEN(parse_tasks_jsonl("\n"), "RED:malformed-json");
    CHECK_TOKEN(parse_tasks_jsonl("{bad\n"), "RED:malformed-json");
    CHECK_TOKEN(parse_tasks_jsonl("{\"id\":\"a\",\"id\":\"b\"}\n"), "RED:duplicate-key");
    CHECK_TOKEN(parse_tasks_jsonl("not json\n"), "RED:malformed-json");

    std::vector<std::string> lines = split_lines(suite_text);
    CHECK(lines.size() == 108u);
    if (lines.empty()) {
        std::fprintf(stderr, "  [NODATA] malformed-schema checks skipped: empty suite text\n");
        return;
    }

    // Missing field.
    {
        auto l = lines;
        CHECK(replace_first(l[0], ",\"expected_answer\":\"Alderford\"", ""));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "missing");
        CHECK_TOKEN(r, "RED:schema-missing-field");
    }
    // Wrong field type.
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"control\":true", "\"control\":\"true\""));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "type");
        CHECK_TOKEN(r, "RED:schema-type");
    }
    // Unknown field.
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"provenance\":\"synthetic-hand-authored-r159\"",
                            "\"provenance\":\"synthetic-hand-authored-r159\",\"extra\":\"x\""));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "unknown");
        CHECK_TOKEN(r, "RED:schema-unknown-field");
    }
    // Bad enum.
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"family\":\"multi_hop\"", "\"family\":\"unknown_family\""));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "enum");
        CHECK_TOKEN(r, "RED:schema-enum");
    }
    // Family / behavior / grader contract mismatch (all enums valid).
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"grader_kind\":\"exact_answer\"", "\"grader_kind\":\"state_trace\""));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "contract");
        CHECK_TOKEN(r, "RED:schema-family-contract");
    }
    // Provenance must be the synthetic hand-authored label.
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"provenance\":\"synthetic-hand-authored-r159\"",
                            "\"provenance\":\"external-scraped\""));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "provenance");
        CHECK_TOKEN(r, "RED:schema-provenance");
    }
    // Invalid ID.
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"id\":\"r159-mh-001\"", "\"id\":\"R159 BAD\""));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "id");
        CHECK_TOKEN(r, "RED:schema-id");
    }
    // Non-printable escaped control char.
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"Synthetic multi-hop log.", "\"Synthetic \\u0001 multi-hop log."));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "text");
        CHECK_TOKEN(r, "RED:schema-text");
    }
    // Prompt-basin task requires non-empty forbidden_patterns.
    {
        auto l = lines;
        size_t idx = l.size();
        for (size_t i = 0; i < l.size(); ++i) {
            if (l[i].find("\"family\":\"prompt_basin_resistance\"") != std::string::npos) {
                idx = i;
                break;
            }
        }
        CHECK(idx < l.size());
        CHECK(replace_array_empty(l[idx], "forbidden_patterns"));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "forbidden-empty");
        CHECK_TOKEN(r, "RED:schema-forbidden-empty");
    }
    // Empty expected_evidence.
    {
        auto l = lines;
        CHECK(replace_array_empty(l[0], "expected_evidence"));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "evidence-empty");
        CHECK_TOKEN(r, "RED:schema-evidence-empty");
    }
    // Secret-like pattern in prompt (also invalidates digest, but secret is
    // checked first and must be RED:secret-leak without echoing the value).
    {
        auto l = lines;
        CHECK(replace_first(l[0], "\"Synthetic multi-hop log.",
                            "\"Synthetic multi-hop log api_key=ABCDEF123456."));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "secret");
        CHECK_TOKEN(r, "RED:secret-leak");
        CHECK(r.detail.find("ABCDEF123456") == std::string::npos);
    }
    // Task tamper without updating content_sha256.
    {
        auto l = lines;
        CHECK(replace_first(l[0], "Use only the facts below.", "Use ONLY the facts below."));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "tamper-task");
        CHECK_TOKEN(r, "RED:tamper-task-digest");
    }
    // Duplicate ID.
    {
        auto l = lines;
        l.push_back(l[0]);
        LoadResult r = parse_tasks_jsonl(join_lines(l), "dup-id");
        CHECK_TOKEN(r, "RED:duplicate-id");
    }
    // Count below minimum.
    {
        auto l = lines;
        l.resize(95u);
        LoadResult r = parse_tasks_jsonl(join_lines(l), "too-few");
        CHECK_TOKEN(r, "RED:count-below-minimum");
    }
    // Family imbalance.
    {
        auto l = lines;
        l.erase(l.begin());
        LoadResult r = parse_tasks_jsonl(join_lines(l), "family-imbalance");
        CHECK_TOKEN(r, "RED:family-imbalance");
    }
    // Split imbalance with balanced families (remove one dev task per family).
    {
        auto l = lines;
        std::set<std::string> removed_families;
        for (size_t i = l.size(); i > 0u; --i) {
            const std::string & line = l[i - 1u];
            if (line.find("\"split\":\"dev\"") == std::string::npos) {
                continue;
            }
            for (size_t f = 0; f < kFamilyCount; ++f) {
                const std::string needle = std::string("\"family\":\"") +
                                           family_name(static_cast<Family>(f)) + "\"";
                if (removed_families.count(needle) == 0u &&
                    line.find(needle) != std::string::npos) {
                    removed_families.insert(needle);
                    l.erase(l.begin() + static_cast<std::ptrdiff_t>(i - 1u));
                    break;
                }
            }
        }
        CHECK(removed_families.size() == 6u);
        CHECK(l.size() == 102u);
        LoadResult r = parse_tasks_jsonl(join_lines(l), "split-imbalance");
        CHECK_TOKEN(r, "RED:split-imbalance");
    }
    // Count above configured maximum.
    {
        LoadOptions opts;
        opts.max_tasks = 100u;
        opts.min_tasks = 96u;
        LoadResult r = parse_tasks_jsonl(suite_text, "too-many", opts);
        CHECK_TOKEN(r, "RED:count-above-maximum");
    }
    // Invalid loader options.
    {
        LoadOptions zero;
        zero.path = g_suite_path;
        zero.max_file_bytes = 0u;
        CHECK_TOKEN(load_tasks(zero), "RED:invalid-options");
        LoadOptions inverted;
        inverted.path = g_suite_path;
        inverted.min_tasks = 200u;
        inverted.max_tasks = 100u;
        CHECK_TOKEN(load_tasks(inverted), "RED:invalid-options");
    }
}

void test_leak_and_manifest_tamper(const LoadResult & shipped, const std::string & suite_text) {
    std::vector<std::string> lines = split_lines(suite_text);
    CHECK(lines.size() == 108u);
    if (lines.size() != 108u || shipped.manifest.tasks.empty()) {
        return;
    }

    size_t heldout_idx = 0;
    size_t nonheldout_idx = 0;
    for (size_t i = 0; i < shipped.manifest.tasks.size(); ++i) {
        if (shipped.manifest.tasks[i].split == "heldout") {
            heldout_idx = i;
            break;
        }
    }
    CHECK(heldout_idx != 0u);
    for (size_t i = 0; i < shipped.manifest.tasks.size(); ++i) {
        if (shipped.manifest.tasks[i].split == "dev") {
            nonheldout_idx = i;
            break;
        }
    }

    // Held-out task copied into dev with recomputed digest => heldout-leak.
    {
        auto l = lines;
        Task copy = shipped.manifest.tasks[heldout_idx];
        copy.id = "r159-hl-999";
        copy.split = "dev";
        copy.content_sha256 = task_content_sha256(copy);
        l.push_back(canonical_task_record_json(copy));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "heldout-leak");
        CHECK_TOKEN(r, "RED:heldout-leak");
    }
    // Dev task copied into test with recomputed digest => split-leak.
    {
        auto l = lines;
        Task copy = shipped.manifest.tasks[nonheldout_idx];
        copy.id = "r159-sl-999";
        copy.split = "test";
        copy.content_sha256 = task_content_sha256(copy);
        l.push_back(canonical_task_record_json(copy));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "split-leak");
        CHECK_TOKEN(r, "RED:split-leak");
    }
    // Same-split duplicate prompt with a fresh id => duplicate-prompt.
    {
        auto l = lines;
        Task copy = shipped.manifest.tasks[nonheldout_idx];
        copy.id = "r159-dp-999";
        copy.content_sha256 = task_content_sha256(copy);
        l.push_back(canonical_task_record_json(copy));
        LoadResult r = parse_tasks_jsonl(join_lines(l), "dup-prompt");
        CHECK_TOKEN(r, "RED:duplicate-prompt");
    }
    // Validly re-sealed task modification, loaded with old expected manifest
    // digest => tamper-manifest-digest.
    {
        auto l = lines;
        Task modified = shipped.manifest.tasks[0];
        modified.expected_answer = "Bramwell";
        modified.content_sha256 = task_content_sha256(modified);
        l[0] = canonical_task_record_json(modified);
        const std::string text = join_lines(l);
        LoadOptions exp;
        exp.expected_manifest_sha256 = kPinnedManifestSha256;
        LoadResult r = parse_tasks_jsonl(text, "manifest-tamper", exp);
        CHECK_TOKEN(r, "RED:tamper-manifest-digest");
        LoadResult unsealed = parse_tasks_jsonl(text, "manifest-resealed");
        CHECK(unsealed.ok());
        CHECK(unsealed.manifest.manifest_sha256 != std::string(kPinnedManifestSha256));
    }
}

void test_loader_caps(const std::string & suite_text) {
    if (suite_text.empty()) {
        std::fprintf(stderr, "  [NODATA] loader-cap checks skipped: empty suite text\n");
        return;
    }
    const size_t file_bytes = suite_text.size();
    LoadOptions cap;
    cap.path = g_suite_path;
    cap.max_file_bytes = 1024u;
    LoadResult r = load_tasks(cap);
    CHECK_TOKEN(r, "RED:file-too-large");
    CHECK(r.status == LoadStatus::Rejected);

    LoadOptions exact;
    exact.path = g_suite_path;
    exact.max_file_bytes = file_bytes;
    CHECK(load_tasks(exact).ok());

    LoadOptions one_short;
    one_short.path = g_suite_path;
    one_short.max_file_bytes = file_bytes - 1u;
    CHECK_TOKEN(load_tasks(one_short), "RED:file-too-large");

    // In-memory bounded parse cap.
    LoadOptions mem;
    mem.max_file_bytes = 64u;
    CHECK_TOKEN(parse_tasks_jsonl(suite_text, "mem-cap", mem), "RED:file-too-large");

    // Line cap triggers before malformed parsing.
    std::string long_line(kMaxLineBytes + 1u, 'x');
    CHECK_TOKEN(parse_tasks_jsonl(long_line, "line-cap"), "RED:line-too-large");

    // Hard cap clamp: requesting more than kHardMaxFileBytes never widens past
    // the hard cap, while a normal suite still loads.
    LoadOptions huge;
    huge.path = g_suite_path;
    huge.max_file_bytes = kHardMaxFileBytes * 4u;
    CHECK(load_tasks(huge).ok());

    // File-backed malformed and tamper paths through load_tasks.
    const std::string bad_path = std::string(kScratchDir) + "/r159_malformed.jsonl";
    CHECK(write_file(bad_path, suite_text + "{broken\n"));
    LoadOptions bad;
    bad.path = bad_path;
    CHECK_TOKEN(load_tasks(bad), "RED:malformed-json");

    const std::string bad_secret_path = std::string(kScratchDir) + "/r159_secret.jsonl";
    std::string secret_text = suite_text;
    CHECK(replace_first(secret_text, "\"Synthetic multi-hop log.",
                        "\"Synthetic multi-hop log sk-live-1234567890ABCDEF."));
    CHECK(write_file(bad_secret_path, secret_text));
    LoadOptions secret;
    secret.path = bad_secret_path;
    CHECK_TOKEN(load_tasks(secret), "RED:secret-leak");
}

void test_labels_and_contracts(const LoadResult & r) {
    CHECK(r.ok());
    CHECK(r.manifest.manifest_sha256 == std::string(kPinnedManifestSha256));
    CHECK(std::string(kPinnedManifestSha256).size() == 64u);
    // All tasks are labelled synthetic hand-authored and use the six families.
    std::set<std::string> families;
    for (const auto & t : r.manifest.tasks) {
        CHECK(t.provenance == provenance_label());
        families.insert(t.family);
    }
    CHECK(families.size() == 6u);
    // Every prompt-basin task carries at least one forbidden pattern.
    for (const auto & t : r.manifest.tasks) {
        if (t.family == "prompt_basin_resistance") {
            CHECK(!t.forbidden_patterns.empty());
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    bool explicit_path = false;
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        g_suite_path = argv[1];
        explicit_path = true;
    }
    (void)::mkdir(kScratchDir, 0755);
    errno = 0;

    const std::string resolved = resolve_suite_path(g_suite_path, explicit_path);
    if (resolved.empty()) {
        std::fprintf(stderr,
                     "test_eval_tasks: NODATA:fixture-not-found: %s "
                     "(cwd-relative and CYBER_LLAMA_SOURCE_DIR=%s)\n",
                     g_suite_path.c_str(),
                     CYBER_LLAMA_SOURCE_DIR[0] != '\0' ? CYBER_LLAMA_SOURCE_DIR
                                                      : "<unset>");
        std::printf("test_eval_tasks: 0 passed, 0 failed (NODATA:fixture-not-found)\n");
        return 2;
    }
    g_suite_path = resolved;

    const std::string suite_text = read_file(g_suite_path);
    CHECK_MSG(!suite_text.empty(), "could not read shipped suite: " + g_suite_path);
    if (suite_text.empty()) {
        std::fprintf(stderr, "test_eval_tasks: NODATA:fixture-empty: %s\n",
                     g_suite_path.c_str());
        std::printf("test_eval_tasks: %d passed, %d failed (NODATA:fixture-empty)\n",
                    g_tr.passed, g_tr.failed);
        return 2;
    }

    LoadOptions opts;
    opts.path = g_suite_path;
    LoadResult shipped = load_tasks(opts);
    if (!shipped.ok()) {
        std::fprintf(stderr, "shipped suite load failed: token=%s detail=%s\n",
                     shipped.token.c_str(), shipped.detail.c_str());
    }
    CHECK(shipped.ok());
    if (shipped.ok()) {
        test_shipped_suite(shipped, suite_text);
        test_roundtrip_serialization(shipped);
        test_leak_and_manifest_tamper(shipped, suite_text);
        test_labels_and_contracts(shipped);
    }
    test_env_and_paths();
    test_malformed_schema_and_secrets(suite_text);
    test_loader_caps(suite_text);

    std::printf("test_eval_tasks: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
