// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module privacy_filter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone unit tests for the clean-room deterministic privacy filter
// prototype (R184). ALL fixtures are SYNTHETIC (example.test domains, fake
// keys, test card numbers, the standard AWS documentation placeholder).
// Classical CPU checks only; no live model, GPU, network or wall clock.

#include "cyber_llama/privacy_filter.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace cyber_llama::privacy_filter;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::cerr << "FAIL line " << __LINE__ << ": " << #cond << "\n";      \
        }                                                                        \
    } while (0)

#define CHECK_EQ(a, b)                                                           \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!((a) == (b))) {                                                      \
            ++g_failures;                                                        \
            std::cerr << "FAIL line " << __LINE__ << ": " << #a << " != " << #b \
                      << "\n";                                                   \
        }                                                                        \
    } while (0)

// ---------------------------------------------------------------------------
// Synthetic fixtures
// ---------------------------------------------------------------------------

const char *const kEmail = "alice.synthetic@example.test";
const char *const kPhone1 = "+1 (415) 555-0199";
const char *const kPhone2 = "415-555-0199";
const char *const kPhone3 = "415.555.0199";
const char *const kPhone4 = "4155550199";
const char *const kIp1 = "10.0.0.7";
const char *const kIp2 = "192.168.1.20";
const char *const kApiKey = "sk-aB3dE5gH7jK9mN1pQ3sT5v";
const char *const kGithubKey = "ghp_0123456789abcdefghijklmnopqrstuvwxyz";
const char *const kAwsKey = "AKIAABCDEFGHIJKLMNOP";
const char *const kLowEntropyKey = "sk-aaaaaaaaaaaaaaaaaaaa";
const char *const kJwt =
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl";
const char *const kCard = "4111 1111 1111 1111";
const char *const kCardCompact = "4111111111111111";
const char *const kCardInvalid = "4111 1111 1111 1112";
const char *const kSsn = "123-45-6789";
const char *const kSsnAreaZero = "000-12-3456";
const char *const kSsnArea666 = "666-12-3456";
const char *const kSsnArea900 = "900-12-3456";
const char *const kUuid = "550e8400-e29b-41d4-a716-446655440000";
const char *const kHash64 =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
const char *const kPassword = "hunter2-synthetic";
const char *const kBasicToken = "U1lOVEhFVElDOnBhc3M=";
const char *const kUrlUser = "alice-synthetic";
const char *const kUrlPassword = "s3cr3t-synthetic";
const char *const kPath = "/home/synthetic-user/project/file.txt";
const char *const kUsername = "synthetic-user";
const char *const kPrivateKeyBody =
    "U1lOVEhFVElDIFBSSVZBVEUgS0VZIEJPRFkgTk9UIFJFQUw=";

std::string synthetic_private_key() {
    return std::string("-----BEGIN PRIVATE KEY-----\n") + kPrivateKeyBody +
           "\n-----END PRIVATE KEY-----";
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

bool has_plaintext(const std::string &haystack, std::string_view needle) {
    return haystack.find(needle) != std::string::npos;
}

size_t count_rule(const Result &result, Rule rule) {
    size_t count = 0;
    for (const Match &match : result.report.matches) {
        if (match.rule == rule) {
            ++count;
        }
    }
    return count;
}

std::string replace_first(std::string text, std::string_view from,
                          std::string_view to) {
    const size_t pos = text.find(from);
    if (pos == std::string::npos) {
        return text;
    }
    text.replace(pos, from.size(), to);
    return text;
}

std::string tamper_hex_after(std::string json, std::string_view marker) {
    const size_t pos = json.find(marker);
    if (pos == std::string::npos) {
        return json;
    }
    const size_t at = pos + marker.size();
    if (at < json.size()) {
        json[at] = json[at] == '0' ? '1' : '0';
    }
    return json;
}

Config config_with(Rule rule, Action action) {
    Config config = default_config();
    for (RuleConfig &entry : config.rules) {
        if (entry.rule == rule) {
            entry.action = action;
        }
    }
    return config;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_primitives() {
    CHECK_EQ(sha256_hex(""),
             std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca49"
                         "5991b7852b855"));
    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb4"
                         "10ff61f20015ad"));
    CHECK(sha256_hex("abc") == sha256_hex(std::string("abc")));

    CHECK(luhn_valid("4111111111111111"));
    CHECK(!luhn_valid("4111111111111112"));
    CHECK(luhn_valid("79927398713"));
    CHECK(!luhn_valid(""));
    CHECK(!luhn_valid("not-digits"));

    CHECK_EQ(entropy_millibits_per_char("aaaaaaaa"), 0u);
    CHECK_EQ(entropy_millibits_per_char("ab"), 1000u);
    CHECK_EQ(estimated_entropy_bits("ab"), uint64_t(2));
    CHECK_EQ(shannon_entropy_millibits(""), uint64_t(0));

    CHECK_EQ(std::string(status_token(Status::Ok)), std::string("OK"));
    CHECK_EQ(std::string(status_token(Status::RedDenied)),
             std::string("RED:denied"));
    CHECK_EQ(std::string(status_token(Status::NoDataEmpty)),
             std::string("NODATA:empty"));
    CHECK(status_is_red(Status::RedLimit));
    CHECK(status_is_red(Status::RedTamper));
    CHECK(!status_is_red(Status::NoDataEmpty));
    CHECK(status_is_nodata(Status::NoDataAbsent));
    CHECK(!status_is_nodata(Status::Ok));
    CHECK(!status_is_ok(Status::RedDenied));
    CHECK_EQ(std::string(execution_class()),
             std::string("classical-cpu-deterministic"));
    CHECK(std::string(execution_class()).find("quantum") == std::string::npos);
    CHECK(!std::string(scope_note()).empty());

    const Rule rules[] = {Rule::PrivateKey, Rule::Credential, Rule::ApiKey,
                          Rule::Email,      Rule::PaymentCard, Rule::Ssn,
                          Rule::IpAddress,  Rule::Phone,    Rule::Path,
                          Rule::Username};
    for (Rule rule : rules) {
        Rule out = Rule::Email;
        CHECK(rule_from_name(rule_name(rule), &out));
        CHECK(out == rule);
    }
    Rule rule_out = Rule::Email;
    CHECK(!rule_from_name("nope", &rule_out));
    const Action actions[] = {Action::Allow, Action::Redact, Action::Hash,
                              Action::Deny};
    for (Action action : actions) {
        Action out = Action::Allow;
        CHECK(action_from_name(action_name(action), &out));
        CHECK(out == action);
    }
    const ExportPolicy policies[] = {ExportPolicy::Public,
                                     ExportPolicy::Internal,
                                     ExportPolicy::Quarantine};
    for (ExportPolicy policy : policies) {
        ExportPolicy out = ExportPolicy::Internal;
        CHECK(export_policy_from_name(export_policy_name(policy), &out));
        CHECK(out == policy);
    }

    const size_t begin = 10;
    const size_t end = 30;
    const std::string redacted =
        placeholder_for(Rule::Email, begin, end, Action::Redact);
    CHECK(redacted.rfind("[[REDACTED:email:", 0) == 0);
    CHECK_EQ(redacted.size(),
             std::string("[[REDACTED:email:]]").size() + kRedactDigestHex);
    const std::string hashed =
        placeholder_for(Rule::Email, begin, end, Action::Hash);
    CHECK(hashed.rfind("[[HASHED:email:", 0) == 0);
    CHECK_EQ(hashed.size(),
             std::string("[[HASHED:email:]]").size() + kHashDigestHex);
    CHECK(placeholder_for(Rule::Email, begin, end, Action::Allow).empty());
    CHECK_EQ(span_sha256(Rule::Email, begin, end).size(), kSha256HexBytes);
    CHECK(span_sha256(Rule::Email, begin, end) !=
          span_sha256(Rule::Email, begin, end + 1));
    CHECK(placeholder_for(Rule::Email, begin, end, Action::Redact) ==
          placeholder_for(Rule::Email, begin, end, Action::Redact));
}

void test_email() {
    const Config config = default_config();
    const std::string input = "contact " + std::string(kEmail) + " now";
    const Result result = filter_text(input, config);
    CHECK(result.ok());
    CHECK_EQ(result.report.matches.size(), size_t(1));
    CHECK(result.report.matches[0].rule == Rule::Email);
    CHECK_EQ(result.report.matches[0].begin, input.find(kEmail));
    CHECK_EQ(result.report.matches[0].end,
             input.find(kEmail) + std::strlen(kEmail));
    CHECK(!has_plaintext(result.output, kEmail));
    CHECK(!has_plaintext(report_json(result.report), kEmail));
    CHECK(result.output.find("[[REDACTED:email:") != std::string::npos);
    CHECK_EQ(result.report.suppressed_benign, 0u);

    const Result two = filter_text(
        std::string(kEmail) + " and bob.synthetic@example.test", config);
    CHECK_EQ(two.report.matches.size(), size_t(2));
    CHECK(!has_plaintext(two.output, "bob.synthetic@example.test"));

    const Result no_tld = filter_text("alice.synthetic@example", config);
    CHECK(no_tld.ok());
    CHECK(no_tld.report.matches.empty());
}

void test_phone() {
    const Config config = default_config();
    const char *const numbers[] = {kPhone1, kPhone2, kPhone3, kPhone4};
    for (const char *number : numbers) {
        const std::string input = std::string("call ") + number + " please";
        const Result result = filter_text(input, config);
        CHECK(result.ok());
        CHECK_EQ(count_rule(result, Rule::Phone), size_t(1));
        CHECK(!has_plaintext(result.output, number));
    }
    const Result short_number = filter_text("build 12345", config);
    CHECK(short_number.ok());
    CHECK(short_number.report.matches.empty());
    const Result nine_digits = filter_text("id 123456789", config);
    CHECK(nine_digits.ok());
    CHECK(nine_digits.report.matches.empty());
}

void test_ip() {
    const Config config = default_config();
    const Result result =
        filter_text(std::string("host ") + kIp1 + " and " + kIp2, config);
    CHECK(result.ok());
    CHECK_EQ(count_rule(result, Rule::IpAddress), size_t(2));
    CHECK(!has_plaintext(result.output, kIp1));
    CHECK(!has_plaintext(result.output, kIp2));

    const Result v_prefix = filter_text("version v1.2.3.4", config);
    CHECK(v_prefix.report.matches.empty());

    const Result suffix = filter_text("release 1.2.3.4-beta", config);
    CHECK(suffix.report.matches.empty());
    CHECK(suffix.report.suppressed_benign >= 1u);

    const Result plain = filter_text("deploy 1.2.3.4", config);
    CHECK_EQ(count_rule(plain, Rule::IpAddress), size_t(1));

    const Result too_big = filter_text("host 999.1.1.1", config);
    CHECK(too_big.report.matches.empty());
}

void test_api_keys() {
    const Config config = default_config();
    const char *const keys[] = {kApiKey, kGithubKey, kAwsKey};
    for (const char *key : keys) {
        const std::string input = std::string("key=") + key;
        const Result result = filter_text(input, config);
        CHECK(result.ok());
        CHECK_EQ(count_rule(result, Rule::ApiKey), size_t(1));
        CHECK(!has_plaintext(result.output, key));
        CHECK(!has_plaintext(report_json(result.report), key));
    }

    const Result low = filter_text(std::string("key=") + kLowEntropyKey, config);
    CHECK(low.report.matches.empty());
    CHECK(low.report.suppressed_benign >= 1u);

    const Result short_key = filter_text("key=sk-abc", config);
    CHECK(short_key.report.matches.empty());

    const Result words = filter_text("task-manager risk-assessment", config);
    CHECK(words.report.matches.empty());

    const Result bearer =
        filter_text(std::string("Authorization: Bearer ") + kApiKey, config);
    CHECK_EQ(count_rule(bearer, Rule::Credential), size_t(1));
    CHECK(!has_plaintext(bearer.output, kApiKey));

    const Result jwt = filter_text(std::string("jwt ") + kJwt, config);
    CHECK_EQ(count_rule(jwt, Rule::ApiKey), size_t(1));
    CHECK(!has_plaintext(jwt.output, kJwt));
}

void test_private_key() {
    const Config config = default_config();
    const std::string key = synthetic_private_key();
    const Result result = filter_text("before\n" + key + "\nafter", config);
    CHECK(result.ok());
    CHECK_EQ(count_rule(result, Rule::PrivateKey), size_t(1));
    CHECK(!has_plaintext(result.output, "BEGIN PRIVATE KEY"));
    CHECK(!has_plaintext(result.output, kPrivateKeyBody));
    CHECK(!has_plaintext(report_json(result.report), "BEGIN PRIVATE KEY"));
    CHECK(result.output.find("[[REDACTED:private-key:") != std::string::npos);

    const Result unterminated =
        filter_text("x -----BEGIN PRIVATE KEY-----\nSYNTHETICBODY", config);
    CHECK(unterminated.ok());
    CHECK_EQ(count_rule(unterminated, Rule::PrivateKey), size_t(1));
    CHECK(!has_plaintext(unterminated.output, "SYNTHETICBODY"));

    Config tight = default_config();
    tight.limits.max_private_key_bytes = 64;
    const std::string oversized =
        "-----BEGIN PRIVATE KEY-----\n" + std::string(200, 'A');
    const Result overflow = filter_text(oversized, tight);
    CHECK(overflow.status == Status::RedLimit);
    CHECK(overflow.output.empty());
    CHECK(overflow.report.matches.empty());
}

void test_credentials() {
    const Config config = default_config();
    const Result assigned =
        filter_text(std::string("password=") + kPassword, config);
    CHECK_EQ(count_rule(assigned, Rule::Credential), size_t(1));
    CHECK(!has_plaintext(assigned.output, kPassword));
    CHECK(assigned.output.find("password=[[REDACTED:credential:") !=
          std::string::npos);

    const Result quoted =
        filter_text(std::string("password=\"") + kPassword + "\"", config);
    CHECK_EQ(count_rule(quoted, Rule::Credential), size_t(1));
    CHECK(!has_plaintext(quoted.output, kPassword));

    const Result client_secret =
        filter_text(std::string("client_secret: ") + kPassword, config);
    CHECK_EQ(count_rule(client_secret, Rule::Credential), size_t(1));
    CHECK(!has_plaintext(client_secret.output, kPassword));

    const Result basic =
        filter_text(std::string("Authorization: Basic ") + kBasicToken, config);
    CHECK_EQ(count_rule(basic, Rule::Credential), size_t(1));
    CHECK(!has_plaintext(basic.output, kBasicToken));

    const std::string url = std::string("https://") + kUrlUser + ":" +
                            kUrlPassword + "@example.test/path";
    const Result userinfo = filter_text(url, config);
    CHECK_EQ(count_rule(userinfo, Rule::Credential), size_t(1));
    CHECK(!has_plaintext(userinfo.output, kUrlPassword));
    CHECK(!has_plaintext(userinfo.output, kUrlUser));

    const Result comparison = filter_text("if (a == b) return;", config);
    CHECK(comparison.report.matches.empty());
    const Result empty_value = filter_text("password:", config);
    CHECK(empty_value.report.matches.empty());
}

void test_card_luhn() {
    const Config config = default_config();
    const Result valid = filter_text(std::string("card ") + kCard + " ok", config);
    CHECK_EQ(count_rule(valid, Rule::PaymentCard), size_t(1));
    CHECK_EQ(valid.report.rejected_luhn, 0u);
    CHECK(!has_plaintext(valid.output, kCard));
    CHECK(!has_plaintext(report_json(valid.report), kCard));

    const Result compact = filter_text(kCardCompact, config);
    CHECK_EQ(count_rule(compact, Rule::PaymentCard), size_t(1));
    CHECK(!has_plaintext(compact.output, kCardCompact));

    const std::string invalid_input =
        std::string("card ") + kCardInvalid + " ok";
    const Result invalid = filter_text(invalid_input, config);
    CHECK_EQ(count_rule(invalid, Rule::PaymentCard), size_t(0));
    CHECK_EQ(invalid.report.rejected_luhn, 1u);
    CHECK_EQ(invalid.output, invalid_input);
}

void test_ssn() {
    const Config config = default_config();
    const Result valid = filter_text(std::string("ssn ") + kSsn, config);
    CHECK_EQ(count_rule(valid, Rule::Ssn), size_t(1));
    CHECK(!has_plaintext(valid.output, kSsn));

    const char *const invalid_values[] = {kSsnAreaZero, kSsnArea666,
                                          kSsnArea900};
    for (const char *value : invalid_values) {
        const Result result = filter_text(std::string("ssn ") + value, config);
        CHECK_EQ(count_rule(result, Rule::Ssn), size_t(0));
        // The dashed 3-2-4 shape must not be re-labelled as a phone.
        CHECK_EQ(count_rule(result, Rule::Phone), size_t(0));
        CHECK(result.report.suppressed_benign >= 1u);
    }
    const Result nine = filter_text("id 123456789", config);
    CHECK(nine.report.matches.empty());
}

void test_paths_usernames() {
    const Config config = default_config();
    const Result path = filter_text(std::string("open ") + kPath + " now", config);
    CHECK_EQ(count_rule(path, Rule::Path), size_t(1));
    CHECK(path.report.matches[0].action == Action::Hash);
    CHECK(!has_plaintext(path.output, kPath));
    CHECK(path.output.find("[[HASHED:path:") != std::string::npos);
    CHECK(!has_plaintext(report_json(path.report), kPath));

    const Result users_path =
        filter_text("file /Users/synthetic/dev/main.cpp", config);
    CHECK_EQ(count_rule(users_path, Rule::Path), size_t(1));

    Config custom = default_config();
    custom.path_roots = {"/srv/data/"};
    const Result custom_hit = filter_text("x /srv/data/blob.bin", custom);
    CHECK_EQ(count_rule(custom_hit, Rule::Path), size_t(1));
    const Result custom_miss = filter_text(std::string("x ") + kPath, custom);
    CHECK_EQ(count_rule(custom_miss, Rule::Path), size_t(0));

    const Result username =
        filter_text(std::string("user=") + kUsername, config);
    CHECK_EQ(count_rule(username, Rule::Username), size_t(1));
    CHECK(!has_plaintext(username.output, kUsername));

    Config marker = default_config();
    marker.username_markers = {"operator:"};
    const Result custom_marker = filter_text("operator: synth-op", marker);
    CHECK_EQ(count_rule(custom_marker, Rule::Username), size_t(1));
    CHECK(!has_plaintext(custom_marker.output, "synth-op"));
}

void test_benign_false_positives() {
    const Config config = default_config();
    const char *const benign[] = {
        kUuid, kHash64, "v4.18.2", "1.2.3", "2024-12-22",
        "2024-12-22T10:00:00", "12345678901234567890", "123456789",
        "1.2.3.4.5",
    };
    for (const char *text : benign) {
        const Result result = filter_text(text, config);
        CHECK(result.ok());
        CHECK(result.report.matches.empty());
    }
    const Result date = filter_text("2024-12-22", config);
    CHECK_EQ(date.report.suppressed_benign, 1u);

    // A real IPv4 is still detected (the version control must not blind it).
    const Result ip = filter_text("1.2.3.4", config);
    CHECK_EQ(count_rule(ip, Rule::IpAddress), size_t(1));
}

void test_naive_control() {
    const Config config = default_config();
    const std::string input =
        std::string(kUuid) + " 2024-12-22 v1.2.3.4";
    const Result filtered = filter_text(input, config);
    CHECK(filtered.report.matches.empty());

    const std::vector<NaiveSpan> naive = naive_regex_scan(input);
    CHECK(!naive.empty());
    bool naive_ip = false;
    bool naive_phone = false;
    bool naive_token = false;
    for (const NaiveSpan &span : naive) {
        if (span.rule == Rule::IpAddress) {
            naive_ip = true;
        }
        if (span.rule == Rule::Phone) {
            naive_phone = true;
        }
        if (span.rule == Rule::ApiKey) {
            naive_token = true;
        }
    }
    CHECK(naive_ip);
    CHECK(naive_phone);
    CHECK(naive_token);

    // Matched behaviour where both agree: a real e-mail.
    const std::string mail = std::string("mail ") + kEmail;
    CHECK(!naive_regex_scan(mail).empty());
    const Result mail_filtered = filter_text(mail, config);
    CHECK_EQ(count_rule(mail_filtered, Rule::Email), size_t(1));
}

void test_actions_and_export() {
    const std::string mail = std::string("mail ") + kEmail;
    const Config allow = config_with(Rule::Email, Action::Allow);
    const Result allowed = filter_text(mail, allow);
    CHECK(allowed.ok());
    CHECK_EQ(allowed.report.matches.size(), size_t(1));
    CHECK(allowed.report.matches[0].action == Action::Allow);
    CHECK(allowed.report.matches[0].placeholder.empty());
    CHECK(has_plaintext(allowed.output, kEmail));
    CHECK(!has_plaintext(report_json(allowed.report), kEmail));

    const Result public_allowed = export_text(mail, allow, ExportPolicy::Public);
    CHECK(public_allowed.status == Status::RedDenied);
    CHECK(public_allowed.output.empty());
    CHECK(!public_allowed.report.export_allowed);
    CHECK(!has_plaintext(report_json(public_allowed.report), kEmail));

    const Result internal_allowed =
        export_text(mail, allow, ExportPolicy::Internal);
    CHECK(internal_allowed.ok());
    CHECK(has_plaintext(internal_allowed.output, kEmail));

    const Config hash = config_with(Rule::Email, Action::Hash);
    const Result hashed = filter_text(mail, hash);
    CHECK(hashed.ok());
    CHECK(hashed.output.find("[[HASHED:email:") != std::string::npos);
    CHECK(!has_plaintext(hashed.output, kEmail));

    const Config deny = config_with(Rule::Email, Action::Deny);
    const Result denied = filter_text(mail, deny);
    CHECK(denied.status == Status::RedDenied);
    CHECK(denied.output.empty());
    CHECK(!denied.report.export_allowed);
    CHECK(!has_plaintext(report_json(denied.report), kEmail));
    const Result denied_internal =
        export_text(mail, deny, ExportPolicy::Internal);
    CHECK(denied_internal.status == Status::RedDenied);

    const Result public_redacted =
        export_text(mail, default_config(), ExportPolicy::Public);
    CHECK(public_redacted.ok());
    CHECK(public_redacted.report.export_allowed);
    CHECK(!has_plaintext(public_redacted.output, kEmail));

    const Result quarantine =
        export_text(mail, default_config(), ExportPolicy::Quarantine);
    CHECK(quarantine.status == Status::RedDenied);
    CHECK(quarantine.output.empty());
    CHECK(!quarantine.report.export_allowed);

    const Result clean_public =
        export_text("hello world", default_config(), ExportPolicy::Public);
    CHECK(clean_public.ok());
    CHECK(clean_public.report.export_allowed);
    const Result clean_quarantine =
        export_text("hello world", default_config(), ExportPolicy::Quarantine);
    CHECK(clean_quarantine.status == Status::RedDenied);
}

void test_limits_and_errors() {
    const Config config = default_config();
    const Result empty = filter_text("", config);
    CHECK(empty.status == Status::NoDataEmpty);
    CHECK(empty.output.empty());

    Config no_rules = default_config();
    for (RuleConfig &rule : no_rules.rules) {
        rule.enabled = false;
    }
    const Result disabled = filter_text("hello", no_rules);
    CHECK(disabled.status == Status::NoDataNoRules);
    CHECK(disabled.output.empty());

    std::string detail;
    Config duplicate = default_config();
    duplicate.rules.push_back(duplicate.rules[0]);
    CHECK(validate_config(duplicate, &detail) == Status::RedMalformed);
    CHECK_EQ(detail, std::string("duplicate-rule"));
    const Result duplicate_scan = filter_text("hello", duplicate);
    CHECK(duplicate_scan.status == Status::RedMalformed);
    CHECK(duplicate_scan.output.empty());

    Config bad_limits = default_config();
    bad_limits.limits.max_matches = 0;
    CHECK(validate_config(bad_limits, &detail) == Status::RedMalformed);
    CHECK_EQ(detail, std::string("limits"));

    Config small = default_config();
    small.limits.max_input_bytes = 16;
    const Result oversized = filter_text(std::string(100, 'a'), small);
    CHECK(oversized.status == Status::RedLimit);
    CHECK_EQ(oversized.detail, std::string("input-bytes"));
    CHECK(oversized.output.empty());
    CHECK_EQ(oversized.report.input_bytes, uint64_t(100));

    Config shallow = default_config();
    shallow.limits.max_scan_depth = 4;
    const Result deep = filter_text("[[[[[[", shallow);
    CHECK(deep.status == Status::RedDepth);
    CHECK(deep.output.empty());

    Config one_match = default_config();
    one_match.limits.max_matches = 1;
    const Result many = filter_text(std::string(kEmail) + " " + kEmail + " x@y.test",
                                    one_match);
    CHECK(many.status == Status::RedLimit);
    CHECK_EQ(many.detail, std::string("matches"));
    CHECK(many.output.empty());

    Config tiny_token = default_config();
    tiny_token.limits.max_token_bytes = 8;
    const Result long_token = filter_text(std::string("password=") + std::string(20, 'x'),
                                          tiny_token);
    CHECK(long_token.status == Status::RedLimit);
    CHECK(long_token.output.empty());

    Config tiny_path = default_config();
    tiny_path.limits.max_path_bytes = 16;
    const Result long_path =
        filter_text("/home/abcdefghijklmnopqrstuvwxyz/file", tiny_path);
    CHECK(long_path.status == Status::RedLimit);
    CHECK(long_path.output.empty());
}

void test_report_verify() {
    const Result result = filter_text(
        std::string("mail ") + kEmail + " ip " + kIp1, default_config());
    CHECK(result.ok());
    const std::string json = report_json(result.report);
    std::string detail;
    CHECK(verify_report_json(json, Limits{}, &detail) == Status::Ok);
    CHECK(detail.empty());

    CHECK(verify_report_json("", Limits{}, &detail) == Status::NoDataAbsent);
    CHECK(verify_report_json("{not json", Limits{}, &detail) ==
          Status::RedMalformed);
    CHECK(verify_report_json(json.substr(0, json.size() - 1), Limits{}, &detail) ==
          Status::RedMalformed);

    std::string spaced = json;
    spaced.insert(1, " ");
    CHECK(verify_report_json(spaced, Limits{}, &detail) == Status::RedTamper);

    const std::string value_tampered =
        tamper_hex_after(json, "\"input_sha256\":\"");
    CHECK(value_tampered != json);
    CHECK(verify_report_json(value_tampered, Limits{}, &detail) ==
          Status::RedTamper);

    const std::string receipt_tampered =
        tamper_hex_after(json, "\"receipt_sha256\":\"");
    CHECK(receipt_tampered != json);
    CHECK(verify_report_json(receipt_tampered, Limits{}, &detail) ==
          Status::RedTamper);

    std::string placeholder_tampered = json;
    const size_t ph = placeholder_tampered.find("[[REDACTED:email:");
    CHECK(ph != std::string::npos);
    const size_t digest_at = ph + std::strlen("[[REDACTED:email:");
    placeholder_tampered[digest_at] =
        placeholder_tampered[digest_at] == '0' ? '1' : '0';
    CHECK(verify_report_json(placeholder_tampered, Limits{}, &detail) ==
          Status::RedSchema);

    std::string extra_key = json;
    extra_key.insert(1, "\"extra\":1,");
    CHECK(verify_report_json(extra_key, Limits{}, &detail) ==
          Status::RedSchema);

    std::string duplicate_key = json;
    duplicate_key.insert(1, "\"detail\":\"x\",");
    CHECK(verify_report_json(duplicate_key, Limits{}, &detail) ==
          Status::RedMalformed);

    Limits shallow;
    shallow.max_json_depth = 2;
    CHECK(verify_report_json(json, shallow, &detail) == Status::RedDepth);

    Limits tiny;
    tiny.max_report_json_bytes = 64;
    CHECK(verify_report_json(json, tiny, &detail) == Status::RedLimit);

    const std::string status_tampered =
        replace_first(json, "\"status\":\"OK\"", "\"status\":\"NODATA:absent\"");
    CHECK(status_tampered != json);
    CHECK(verify_report_json(status_tampered, Limits{}, &detail) ==
          Status::RedSchema);
}

void test_determinism() {
    const std::string input = std::string("a ") + kEmail + " b " + kIp1 +
                              " c /home/x/y";
    const Result first = filter_text(input, default_config());
    const Result second = filter_text(input, default_config());
    CHECK(first.output == second.output);
    CHECK(report_json(first.report) == report_json(second.report));
    CHECK(first.report.receipt_sha256 == second.report.receipt_sha256);
    CHECK(verify_report_json(report_json(first.report), Limits{}, nullptr) ==
          Status::Ok);

    const Result repeated =
        filter_text(std::string(kEmail) + " " + kEmail, default_config());
    CHECK_EQ(repeated.report.matches.size(), size_t(2));
    CHECK(repeated.report.matches[0].placeholder !=
          repeated.report.matches[1].placeholder);
}

void test_no_plaintext_sweep() {
    const std::string key = synthetic_private_key();
    const std::string input =
        std::string("email ") + kEmail + " phone " + kPhone2 + " ip " + kIp1 +
        " key " + kApiKey + " aws " + kAwsKey + " card " + kCard + " ssn " +
        kSsn + " pass password=" + kPassword + " url https://" + kUrlUser +
        ":" + kUrlPassword + "@example.test/x path " + kPath + " user user=" +
        kUsername + "\n" + key;
    const Result result = filter_text(input, default_config());
    CHECK(result.ok());
    const std::string report = report_json(result.report);
    const char *const secrets[] = {
        kEmail,      kPhone2,     kIp1,      kApiKey,     kAwsKey,
        kCard,       kSsn,        kPassword, kUrlUser,    kUrlPassword,
        kPath,       kUsername,   kPrivateKeyBody,
    };
    for (const char *secret : secrets) {
        CHECK(!has_plaintext(result.output, secret));
        CHECK(!has_plaintext(report, secret));
    }
    CHECK(!has_plaintext(result.output, "BEGIN PRIVATE KEY"));
    CHECK(!has_plaintext(report, "BEGIN PRIVATE KEY"));
}

} // namespace

int main() {
    test_primitives();
    test_email();
    test_phone();
    test_ip();
    test_api_keys();
    test_private_key();
    test_credentials();
    test_card_luhn();
    test_ssn();
    test_paths_usernames();
    test_benign_false_positives();
    test_naive_control();
    test_actions_and_export();
    test_limits_and_errors();
    test_report_verify();
    test_determinism();
    test_no_plaintext_sweep();

    std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    return 0;
}
