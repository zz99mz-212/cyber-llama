// Standalone C++17 unit test for cyber_llama::distill (workspace distillation).
// No network, no real secrets, no real training data. Every fixture is a
// clearly synthetic temporary repository created under the scratch directory.
//
// Covers: SHA-256, rights registry default-deny / owner authorization /
// quarantine / proprietary exclusion / missing license / secret metadata,
// deterministic allowlisted walking, span-only secret redaction, exact dedup,
// contamination-safe split grouping, canonical JSONL + sealed manifest +
// receipt, tamper detection, and no-fabricated-records behavior.

#include "cyber_llama/workspace_distill.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_runner;
#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::distill;

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

bool vector_has_prefix(const std::vector<std::string> & values, const std::string & prefix) {
    for (const std::string & value : values) {
        if (value.compare(0, prefix.size(), prefix) == 0) return true;
    }
    return false;
}

bool excluded_has_prefix(const std::vector<ExcludedFile> & values, const std::string & prefix) {
    for (const ExcludedFile & value : values) {
        if (value.reason.compare(0, prefix.size(), prefix) == 0) return true;
    }
    return false;
}

const TaskRecord * find_record(const std::vector<TaskRecord> & records,
                               const std::string & rel_path) {
    for (const TaskRecord & record : records) {
        if (record.rel_path == rel_path) return &record;
    }
    return nullptr;
}

const SourceClassification * find_classification(
    const std::vector<SourceClassification> & classes, const std::string & id) {
    for (const SourceClassification & classification : classes) {
        if (classification.id == id) return &classification;
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Synthetic temporary fixtures
// -----------------------------------------------------------------------------

fs::path g_base;

fs::path fresh_dir(const std::string & name) {
    const fs::path path = g_base / name;
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path, ec);
    return path;
}

void write_file(const fs::path & path, std::string_view content) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

struct Fixtures {
    fs::path authorized;
    fs::path authorized_second;
    fs::path quarantined;
    fs::path proprietary;
    fs::path no_license;
    fs::path unknown;
    fs::path empty;
    bool symlink_created = false;
};

const char * const kReadme =
    "# Synthetic authorized fixture\n\n"
    "Clearly synthetic text used only by workspace-distill tests.\n";
const char * const kSecretFile =
    "aws_access_key_id = AKIAIOSFODNN7EXAMPLE\n"
    "password = \"hunter2hunter2\"\n";
const char * const kQuarantineMarker = "QUARANTINE_ONLY_MARKER_123";
const char * const kProprietaryMarker = "PROPRIETARY_ONLY_MARKER_456";
const char * const kNoLicenseMarker = "NOLICENSE_ONLY_MARKER_789";
const char * const kUnknownMarker = "UNKNOWN_ONLY_MARKER_000";

Fixtures make_fixtures() {
    Fixtures fixtures;
    fixtures.authorized = fresh_dir("authorized");
    write_file(fixtures.authorized / "README.md", kReadme);
    write_file(fixtures.authorized / "docs/copy_of_readme.md", kReadme);
    write_file(fixtures.authorized / "docs/notes.txt", "synthetic notes\n");
    write_file(fixtures.authorized / "src/module.cpp",
               "// synthetic fixture\nint add(int a, int b) { return a + b; }\n");
    write_file(fixtures.authorized / "secret.txt", kSecretFile);
    write_file(fixtures.authorized / "empty.md", "");
    write_file(fixtures.authorized / "binary.bin", std::string("\x00\x01", 2));
    write_file(fixtures.authorized / "build/skip.md", "synthetic build output\n");
    write_file(fixtures.authorized / ".hidden/hidden.md", "synthetic hidden\n");

    std::error_code ec;
    fs::create_symlink("README.md", fixtures.authorized / "README.link.md", ec);
    fixtures.symlink_created = !ec && fs::is_symlink(fixtures.authorized / "README.link.md");

    fixtures.authorized_second = fresh_dir("authorized-2");
    write_file(fixtures.authorized_second / "alpha.md", "# Synthetic second repo alpha\n");
    write_file(fixtures.authorized_second / "beta.md", "# Synthetic second repo beta\n");

    fixtures.quarantined = fresh_dir("quarantined");
    write_file(fixtures.quarantined / "leak.md", std::string(kQuarantineMarker) + "\n");
    fixtures.proprietary = fresh_dir("proprietary");
    write_file(fixtures.proprietary / "leak.md", std::string(kProprietaryMarker) + "\n");
    fixtures.no_license = fresh_dir("no-license");
    write_file(fixtures.no_license / "leak.md", std::string(kNoLicenseMarker) + "\n");
    fixtures.unknown = fresh_dir("unknown");
    write_file(fixtures.unknown / "leak.md", std::string(kUnknownMarker) + "\n");
    fixtures.empty = fresh_dir("empty");
    return fixtures;
}

SourceRootSpec make_spec(const std::string & id, const fs::path & root,
                         const std::string & license, RightsBasis basis,
                         bool owner_authorized, bool proprietary = false,
                         bool quarantined = false) {
    SourceRootSpec spec;
    spec.id = id;
    spec.root = root.string();
    spec.license_id = license;
    spec.basis = basis;
    spec.owner_authorized = owner_authorized;
    spec.proprietary = proprietary;
    spec.quarantined = quarantined;
    return spec;
}

std::vector<SourceRootSpec> mixed_roots(const Fixtures & fixtures) {
    return {
        make_spec("fixture-authorized", fixtures.authorized, "Owner-Authorized-1.0",
                  RightsBasis::OwnerAuthorized, true),
        make_spec("fixture-quarantined", fixtures.quarantined, "MIT",
                  RightsBasis::Permissive, true, false, true),
        make_spec("fixture-proprietary", fixtures.proprietary, "Proprietary",
                  RightsBasis::Proprietary, true, true),
        make_spec("fixture-no-license", fixtures.no_license, "",
                  RightsBasis::OwnerAuthorized, true),
        make_spec("fixture-unknown", fixtures.unknown, "MIT", RightsBasis::Unknown, false),
    };
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_sha256() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abc") != sha256_hex("abd"));
    const std::string long_input(200, 'a');
    CHECK(sha256_hex(long_input) == sha256_hex(long_input));
    CHECK(sha256_hex(long_input).size() == 64);
}

void test_registry(const Fixtures & fixtures) {
    SourceRegistry registry;
    registry.add(make_spec("fixture-authorized", fixtures.authorized,
                           "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));
    registry.add(make_spec("fixture-quarantined", fixtures.quarantined, "MIT",
                           RightsBasis::Permissive, true, false, true));
    registry.add(make_spec("fixture-proprietary", fixtures.proprietary, "Proprietary",
                           RightsBasis::Proprietary, true, true));
    registry.add(make_spec("fixture-no-license", fixtures.no_license, "",
                           RightsBasis::OwnerAuthorized, true));
    registry.add(make_spec("fixture-unknown", fixtures.unknown, "MIT",
                           RightsBasis::Unknown, false));
    registry.add(make_spec("fixture-no-auth", fixtures.authorized, "MIT",
                           RightsBasis::OwnerAuthorized, false));
    registry.add(make_spec("fixture-operator", fixtures.authorized, "MIT",
                           RightsBasis::OperatorOwned, true));
    registry.add(make_spec("fixture-authorized", fixtures.authorized,
                           "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));

    RuleSecretScanner scanner;
    const std::vector<SourceClassification> classes = registry.classify(&scanner);

    const SourceClassification * authorized = find_classification(classes, "fixture-authorized");
    CHECK(authorized != nullptr);
    if (authorized != nullptr) {
        CHECK(authorized->exportable);
        CHECK(authorized->disposition == SourceDisposition::Accepted);
        CHECK(authorized->reason == "OK:owner-authorized");
    }
    const SourceClassification * quarantined = find_classification(classes, "fixture-quarantined");
    CHECK(quarantined != nullptr);
    if (quarantined != nullptr) {
        CHECK(!quarantined->exportable);
        CHECK(quarantined->disposition == SourceDisposition::Quarantined);
        CHECK(quarantined->reason == "NODATA:source-quarantined");
    }
    const SourceClassification * proprietary = find_classification(classes, "fixture-proprietary");
    CHECK(proprietary != nullptr);
    if (proprietary != nullptr) {
        // Owner authorization never overrides a proprietary classification.
        CHECK(!proprietary->exportable);
        CHECK(proprietary->reason == "NODATA:proprietary-excluded");
    }
    const SourceClassification * no_license = find_classification(classes, "fixture-no-license");
    CHECK(no_license != nullptr);
    if (no_license != nullptr) {
        CHECK(!no_license->exportable);
        CHECK(no_license->disposition == SourceDisposition::NoLicense);
        CHECK(no_license->reason == "NODATA:no-license");
    }
    const SourceClassification * unknown = find_classification(classes, "fixture-unknown");
    CHECK(unknown != nullptr);
    if (unknown != nullptr) {
        CHECK(!unknown->exportable);
        CHECK(unknown->reason == "NODATA:rights-unknown");
    }
    const SourceClassification * no_auth = find_classification(classes, "fixture-no-auth");
    CHECK(no_auth != nullptr);
    if (no_auth != nullptr) {
        CHECK(!no_auth->exportable);
        CHECK(no_auth->reason == "NODATA:owner-authorization-required");
    }
    const SourceClassification * operator_owned =
        find_classification(classes, "fixture-operator");
    CHECK(operator_owned != nullptr);
    if (operator_owned != nullptr) {
        CHECK(operator_owned->exportable);
        CHECK(operator_owned->reason == "OK:operator-owned");
    }

    std::uint32_t authorized_count = 0;
    for (const SourceClassification & classification : classes) {
        if (classification.id == "fixture-authorized") ++authorized_count;
    }
    CHECK(authorized_count == 2);
    std::uint32_t duplicates = 0;
    for (const SourceClassification & classification : classes) {
        if (classification.disposition == SourceDisposition::Duplicate) ++duplicates;
    }
    CHECK(duplicates == 1);

    // Default deny: an unspecified source carries no rights.
    SourceRegistry defaults;
    defaults.add(SourceRootSpec{});
    const auto default_classes = defaults.classify();
    CHECK(default_classes.size() == 1);
    CHECK(!default_classes[0].exportable);
    CHECK(default_classes[0].reason == "NODATA:invalid-source");

    // Secret-like metadata denies the source and never echoes the secret.
    SourceRegistry leaky;
    const std::string fake_token = "ghp_0123456789abcdefghij0123456789abcdef";
    leaky.add(make_spec("fixture-leaky", "/tmp/opencode/r113/leaky", fake_token,
                        RightsBasis::Permissive, false));
    const auto leaky_classes = leaky.classify(&scanner);
    CHECK(leaky_classes.size() == 1);
    if (!leaky_classes.empty()) {
        CHECK(!leaky_classes[0].exportable);
        CHECK(leaky_classes[0].reason == "NODATA:secret-in-source-metadata");
        CHECK(!contains(leaky_classes[0].reason, fake_token));
    }
}

void test_walker(const Fixtures & fixtures) {
    SourceRootSpec root;
    root.id = "fixture-authorized";
    root.root = fixtures.authorized.string();

    WalkConfig config;
    const WalkResult first = walk_source_root(root, config);
    const WalkResult second = walk_source_root(root, config);
    CHECK(first.entries.size() == second.entries.size());
    for (std::size_t i = 0; i < std::min(first.entries.size(), second.entries.size()); ++i) {
        CHECK(first.entries[i].rel_path == second.entries[i].rel_path);
        CHECK(first.entries[i].content_sha256 == second.entries[i].content_sha256);
        CHECK(first.entries[i].status == second.entries[i].status);
    }
    for (std::size_t i = 1; i < first.entries.size(); ++i) {
        CHECK(first.entries[i - 1].rel_path < first.entries[i].rel_path);
    }

    bool saw_binary_skip = false;
    bool saw_empty = false;
    bool saw_build = false;
    bool saw_hidden = false;
    bool saw_symlink = false;
    for (const WalkEntry & entry : first.entries) {
        if (entry.rel_path == "binary.bin") {
            saw_binary_skip = entry.status == WalkStatus::Skipped &&
                              entry.reason == "SKIP:extension" && entry.content.empty();
        }
        if (entry.rel_path == "empty.md") {
            saw_empty = entry.status == WalkStatus::Empty && entry.reason == "NODATA:empty-file";
        }
        if (entry.rel_path == "build/skip.md") saw_build = true;
        if (entry.rel_path == ".hidden/hidden.md") saw_hidden = true;
        if (entry.rel_path == "README.link.md") saw_symlink = true;
    }
    CHECK(saw_binary_skip);
    CHECK(saw_empty);
    CHECK(!saw_build);
    CHECK(!saw_hidden);
    CHECK(!saw_symlink);
    if (fixtures.symlink_created) {
        std::error_code ec;
        CHECK(fs::is_symlink(fixtures.authorized / "README.link.md", ec));
    }

    // Missing root is typed absence, not an empty success.
    SourceRootSpec missing;
    missing.id = "fixture-missing";
    missing.root = (g_base / "does-not-exist").string();
    const WalkResult missing_result = walk_source_root(missing, config);
    CHECK(missing_result.entries.empty());
    CHECK_MSG(vector_has_prefix(missing_result.nodata, "NODATA:source-missing:"),
              "missing root must be typed NODATA");
}

void test_secret_scanner() {
    RuleSecretScanner scanner;
    const SecretScanResult scanned = scanner.scan(kSecretFile);
    CHECK(!scanned.clean);
    CHECK(scanned.spans.size() >= 2);
    CHECK(!contains(scanned.redacted, "AKIAIOSFODNN7EXAMPLE"));
    CHECK(!contains(scanned.redacted, "hunter2hunter2"));
    CHECK(contains(scanned.redacted, "[REDACTED:"));
    for (const SecretSpan & span : scanned.spans) {
        CHECK(span.end > span.begin);
        CHECK(span.line >= 1);
        CHECK(span.span_sha256.size() == 64);
        CHECK(span.rule.find("AKIA") == std::string::npos);
    }

    const std::string clean_text = "plain synthetic prose with no credentials\n";
    const SecretScanResult clean = scanner.scan(clean_text);
    CHECK(clean.clean);
    CHECK(clean.spans.empty());
    CHECK(clean.redacted == clean_text);
    CHECK(clean.reason == "OK:clean");

    const SecretScanResult pem = scanner.scan(
        "-----BEGIN RSA PRIVATE KEY-----\nMIIE-synthetic-body\n-----END RSA PRIVATE KEY-----\n");
    CHECK(!pem.clean);
    CHECK(!contains(pem.redacted, "BEGIN RSA PRIVATE KEY"));
}

void test_pipeline_rights(const Fixtures & fixtures) {
    RuleSecretScanner scanner;
    DistillConfig config;
    config.dataset_id = "synthetic-distill-test";
    config.secret_policy = SecretPolicy::SkipFile;
    config.split.eval_percent = 50;

    const std::vector<SourceRootSpec> roots = mixed_roots(fixtures);
    const DistillResult result = distill_workspace(roots, config, &scanner);

    CHECK(result.failures.empty());
    CHECK(result.manifest.source_count == 5);
    CHECK(result.manifest.accepted_sources == 1);
    CHECK(result.records.size() == 3); // README, notes, module; duplicate + secret dropped
    CHECK(result.manifest.duplicate_count == 1);
    CHECK(excluded_has_prefix(result.excluded, "SKIP:secret:"));

    for (const TaskRecord & record : result.records) {
        CHECK(record.source_id == "fixture-authorized");
        CHECK(!record.evidence.empty());
        CHECK(record.nodata.empty());
        CHECK(record.grader != GraderKind::NoData);
    }

    const std::string manifest_json = manifest_to_json(result.manifest);
    CHECK(!contains(result.jsonl, "AKIAIOSFODNN7EXAMPLE"));
    CHECK(!contains(result.jsonl, "hunter2hunter2"));
    CHECK(!contains(manifest_json, "AKIAIOSFODNN7EXAMPLE"));
    CHECK(!contains(manifest_json, "hunter2hunter2"));

    // Denied roots are never walked: their markers cannot appear anywhere.
    CHECK(!contains(result.jsonl, kQuarantineMarker));
    CHECK(!contains(result.jsonl, kProprietaryMarker));
    CHECK(!contains(result.jsonl, kNoLicenseMarker));
    CHECK(!contains(result.jsonl, kUnknownMarker));
    CHECK(!contains(manifest_json, kQuarantineMarker));
    CHECK(!contains(manifest_json, kProprietaryMarker));
    CHECK(!contains(manifest_json, kNoLicenseMarker));
    CHECK(!contains(manifest_json, kUnknownMarker));
    for (const ExcludedFile & excluded : result.excluded) {
        CHECK(excluded.source_id == "fixture-authorized");
    }

    CHECK(vector_has_prefix(result.nodata, "NODATA:source-quarantined:fixture-quarantined"));
    CHECK(vector_has_prefix(result.nodata, "NODATA:proprietary-excluded:fixture-proprietary"));
    CHECK(vector_has_prefix(result.nodata, "NODATA:no-license:fixture-no-license"));
    CHECK(vector_has_prefix(result.nodata, "NODATA:rights-unknown:fixture-unknown"));

    const VerifyResult verified =
        verify_dataset(result.manifest, result.records, result.jsonl);
    CHECK(verified.ok);
    CHECK(check_split_isolation(result.records).clean);
    CHECK(result.receipt.manifest_sha256 == result.manifest.manifest_sha256);
    CHECK(result.receipt.dataset_sha256 == result.manifest.dataset_sha256);
    CHECK(contains(receipt_to_json(result.receipt), result.manifest.manifest_sha256));
}

void test_pipeline_redaction(const Fixtures & fixtures) {
    RuleSecretScanner scanner;
    DistillConfig config;
    config.dataset_id = "synthetic-distill-redact";
    config.secret_policy = SecretPolicy::Redact;

    std::vector<SourceRootSpec> roots;
    roots.push_back(make_spec("fixture-authorized", fixtures.authorized,
                              "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));
    const DistillResult result = distill_workspace(roots, config, &scanner);

    CHECK(result.records.size() == 4); // README, notes, module, redacted secret file
    const TaskRecord * secret_record = find_record(result.records, "secret.txt");
    CHECK(secret_record != nullptr);
    if (secret_record != nullptr) {
        CHECK(!secret_record->redactions.empty());
    }
    CHECK(!contains(result.jsonl, "AKIAIOSFODNN7EXAMPLE"));
    CHECK(!contains(result.jsonl, "hunter2hunter2"));
    CHECK(verify_dataset(result.manifest, result.records, result.jsonl).ok);
}

void test_split_isolation(const Fixtures & fixtures) {
    RuleSecretScanner scanner;
    DistillConfig config;
    config.dataset_id = "synthetic-distill-splits";
    config.secret_policy = SecretPolicy::SkipFile;
    config.split.eval_percent = 50;
    config.split.group_mode = GroupMode::TopDirectory;

    std::vector<SourceRootSpec> roots;
    roots.push_back(make_spec("fixture-authorized", fixtures.authorized,
                              "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));
    roots.push_back(make_spec("fixture-authorized-2", fixtures.authorized_second,
                              "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));

    const DistillResult result = distill_workspace(roots, config, &scanner);
    CHECK(result.failures.empty());
    CHECK(check_split_isolation(result.records).clean);

    std::map<std::string, std::string> group_split;
    std::set<std::string> content_hashes;
    for (const TaskRecord & record : result.records) {
        const auto it = group_split.find(record.group);
        if (it == group_split.end()) {
            group_split.emplace(record.group, split_kind_name(record.split));
        } else {
            CHECK(it->second == split_kind_name(record.split));
        }
        CHECK(content_hashes.insert(record.content_sha256).second);
    }

    // Forced extremes are deterministic and report the empty split honestly.
    DistillConfig all_train = config;
    all_train.split.eval_percent = 0;
    const DistillResult train_result = distill_workspace(roots, all_train, &scanner);
    for (const TaskRecord & record : train_result.records) {
        CHECK(record.split == SplitKind::Train);
    }
    CHECK(vector_has_prefix(train_result.nodata, "NODATA:empty-eval-split"));

    DistillConfig all_eval = config;
    all_eval.split.eval_percent = 100;
    const DistillResult eval_result = distill_workspace(roots, all_eval, &scanner);
    for (const TaskRecord & record : eval_result.records) {
        CHECK(record.split == SplitKind::Eval);
    }
    CHECK(vector_has_prefix(eval_result.nodata, "NODATA:empty-train-split"));
}

void test_determinism_and_tamper(const Fixtures & fixtures) {
    RuleSecretScanner scanner;
    DistillConfig config;
    config.dataset_id = "synthetic-distill-determinism";
    config.secret_policy = SecretPolicy::SkipFile;
    config.split.eval_percent = 50;

    std::vector<SourceRootSpec> roots;
    roots.push_back(make_spec("fixture-authorized", fixtures.authorized,
                              "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));

    const DistillResult a = distill_workspace(roots, config, &scanner);
    const DistillResult b = distill_workspace(roots, config, &scanner);
    CHECK(a.jsonl == b.jsonl);
    CHECK(a.manifest.dataset_sha256 == b.manifest.dataset_sha256);
    CHECK(a.manifest.manifest_sha256 == b.manifest.manifest_sha256);
    CHECK(receipt_to_json(a.receipt) == receipt_to_json(b.receipt));
    CHECK(verify_dataset(a.manifest, a.records, a.jsonl).ok);

    // Tampered dataset bytes.
    std::string tampered_jsonl = a.jsonl;
    if (!tampered_jsonl.empty()) {
        tampered_jsonl[0] = tampered_jsonl[0] == 'x' ? 'y' : 'x';
    }
    CHECK(!verify_dataset(a.manifest, a.records, tampered_jsonl).ok);

    // Tampered manifest count.
    DatasetManifest tampered_manifest = a.manifest;
    tampered_manifest.train_count += 1;
    CHECK(!verify_dataset(tampered_manifest, a.records, a.jsonl).ok);

    // Tampered manifest seal.
    DatasetManifest forged_seal = a.manifest;
    forged_seal.manifest_sha256 = std::string(64, '0');
    CHECK(!verify_dataset(forged_seal, a.records, a.jsonl).ok);

    // Tampered record.
    std::vector<TaskRecord> tampered_records = a.records;
    if (!tampered_records.empty()) {
        tampered_records[0].prompt += " tampered";
    }
    CHECK(!verify_dataset(a.manifest, tampered_records, a.jsonl).ok);
}

void test_no_fabrication(const Fixtures & fixtures) {
    RuleSecretScanner scanner;
    DistillConfig config;
    config.dataset_id = "synthetic-distill-empty";

    // Only denied roots: zero records, typed absence, valid empty manifest.
    std::vector<SourceRootSpec> denied;
    denied.push_back(make_spec("fixture-proprietary", fixtures.proprietary, "Proprietary",
                               RightsBasis::Proprietary, true, true));
    denied.push_back(make_spec("fixture-quarantined", fixtures.quarantined, "MIT",
                               RightsBasis::Permissive, true, false, true));
    const DistillResult denied_result = distill_workspace(denied, config, &scanner);
    CHECK(denied_result.records.empty());
    CHECK(denied_result.manifest.record_count == 0);
    CHECK(denied_result.jsonl.empty());
    CHECK(!denied_result.nodata.empty());
    CHECK(vector_has_prefix(denied_result.nodata, "NODATA:empty-dataset"));
    CHECK(verify_dataset(denied_result.manifest, denied_result.records,
                         denied_result.jsonl).ok);

    // No sources at all.
    const DistillResult none_result = distill_workspace({}, config, &scanner);
    CHECK(none_result.records.empty());
    CHECK(vector_has_prefix(none_result.nodata, "NODATA:no-sources"));

    // Authorized but empty directory: no admissible files, no records.
    std::vector<SourceRootSpec> empty_roots;
    empty_roots.push_back(make_spec("fixture-empty", fixtures.empty,
                                    "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));
    const DistillResult empty_result = distill_workspace(empty_roots, config, &scanner);
    CHECK(empty_result.records.empty());
    CHECK(vector_has_prefix(empty_result.nodata, "NODATA:empty-source:fixture-empty"));
    CHECK(verify_dataset(empty_result.manifest, empty_result.records,
                         empty_result.jsonl).ok);
}

void test_record_cap(const Fixtures & fixtures) {
    RuleSecretScanner scanner;
    DistillConfig config;
    config.dataset_id = "synthetic-distill-cap";
    config.secret_policy = SecretPolicy::Redact;
    config.max_records = 2;

    std::vector<SourceRootSpec> roots;
    roots.push_back(make_spec("fixture-authorized", fixtures.authorized,
                              "Owner-Authorized-1.0", RightsBasis::OwnerAuthorized, true));
    const DistillResult result = distill_workspace(roots, config, &scanner);
    CHECK(result.records.size() == 2);
    CHECK(vector_has_prefix(result.nodata, "NODATA:record-cap:2"));
    CHECK(verify_dataset(result.manifest, result.records, result.jsonl).ok);
}

} // namespace

int main(int argc, char ** argv) {
    const char * env_base = std::getenv("CYBER_DISTILL_TEST_DIR");
    g_base = env_base != nullptr ? fs::path(env_base)
                                : fs::path("/tmp/opencode/r113/test-fixtures");
    if (argc > 1) g_base = fs::path(argv[1]);
    std::error_code ec;
    fs::create_directories(g_base, ec);

    const Fixtures fixtures = make_fixtures();

    test_sha256();
    test_registry(fixtures);
    test_walker(fixtures);
    test_secret_scanner();
    test_pipeline_rights(fixtures);
    test_pipeline_redaction(fixtures);
    test_split_isolation(fixtures);
    test_determinism_and_tamper(fixtures);
    test_no_fabrication(fixtures);
    test_record_cap(fixtures);

    std::printf("workspace_distill: %d passed, %d failed\n",
                g_runner.passed, g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
