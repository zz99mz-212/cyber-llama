// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module privacy_filter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic privacy / PII / secret redaction and export policy
// prototype (clean-room C++17, R184).
//
// A model-agnostic, dependency-free filter for prompts, logs, traces and
// receipts. It reports and substitutes *spans only*: the audit report carries
// rule, span offsets and a SHA-256 digest derived from rule + span, never the
// matched text.
//
// Detectors (configurable per rule):
//   * private-key blocks (PEM / OpenSSH / PGP armored, bounded, fail-closed when
//     unterminated);
//   * credentials (password=/secret:/token= assignments, Authorization Basic,
//     URL userinfo);
//   * API keys / bearer tokens (known provider prefixes + entropy gate);
//   * e-mail addresses;
//   * payment cards (13-19 digits, separators allowed, Luhn required);
//   * SSN-like ids (dashed, with structural validity);
//   * IPv4 addresses;
//   * flexible phone numbers (+, separators, 7-15 digits);
//   * filesystem paths under configured roots;
//   * usernames after configured markers.
//
// Action modes per rule: allow (leave raw), redact (short placeholder), hash
// (longer placeholder), deny (fail closed, no output).
//
// Export policy: public / internal / quarantine. Public refuses raw or denied
// spans; internal refuses denied spans; quarantine refuses non-empty content.
//
// Properties enforced by the implementation:
//   * deterministic output: no randomness, no wall clock, no locale, no
//     filesystem or network access;
//   * placeholders are derived from rule + span offsets only, so a placeholder
//     can never contain raw secret material;
//   * false-positive controls for benign tokens (UUID, hex hashes, semantic
//     versions, dates, repeated characters, low-entropy tokens);
//   * bounded scan: input bytes, output bytes, token/path/username/private-key
//     bytes, match count, bracket depth and entropy thresholds;
//   * typed NODATA:<reason> / RED:<reason> outcomes for empty input, disabled
//     rules, invalid configuration, oversize input, depth overflow, denied
//     export and report tampering;
//   * canonical JSON audit report (sorted keys, no whitespace, integer-only
//     numbers) sealed with SHA-256 over the canonical body excluding the
//     receipt field, plus strict bounded verification on import;
//   * a matched naive std::regex control (`naive_regex_scan`) used to show what
//     an unvalidated regex scanner over- or under-reports on the same input.
//
// This is a classical scalar CPU prototype. No quantum, plasma or physical
// spacetime claim is made. Unit-test fixtures are SYNTHETIC and a green test is
// not a production call path.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace privacy_filter {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::string_view kSchemaId = "cyber-llama-privacy-filter/1";
inline constexpr std::string_view kPlaceholderDomain =
    "cyber-llama-privacy-placeholder/1";
inline constexpr size_t kSha256HexBytes = 64u;
inline constexpr size_t kRedactDigestHex = 12u;
inline constexpr size_t kHashDigestHex = 32u;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed outcomes
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,

    // Typed absence: nothing to scan or nothing to verify.
    NoDataEmpty = -1,   // empty input text
    NoDataNoRules = -2, // every rule disabled
    NoDataAbsent = -3,  // empty report JSON

    // Refused / failed integrity or policy conditions.
    RedMalformed = -10, // invalid configuration or non-canonical JSON token
    RedSchema = -11,    // wrong JSON type, key set or field shape
    RedLimit = -12,     // byte / match / bound exceeded
    RedDepth = -13,     // bracket or JSON nesting depth exceeded
    RedTamper = -14,    // receipt mismatch or non-canonical report text
    RedDenied = -15,    // deny action or export policy denied the content
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Rules, actions, export policy
// ---------------------------------------------------------------------------

enum class Rule : int32_t {
    PrivateKey = 1,
    Credential = 2,
    ApiKey = 3,
    Email = 4,
    PaymentCard = 5,
    Ssn = 6,
    IpAddress = 7,
    Phone = 8,
    Path = 9,
    Username = 10,
};

inline constexpr uint32_t kRuleCount = 10u;

const char * rule_name(Rule rule) noexcept;
bool rule_from_name(std::string_view name, Rule * out) noexcept;

enum class Action : int32_t {
    Allow = 0,
    Redact = 1,
    Hash = 2,
    Deny = 3,
};

const char * action_name(Action action) noexcept;
bool action_from_name(std::string_view name, Action * out) noexcept;

enum class ExportPolicy : int32_t {
    Public = 0,
    Internal = 1,
    Quarantine = 2,
};

const char * export_policy_name(ExportPolicy policy) noexcept;
bool export_policy_from_name(std::string_view name, ExportPolicy * out) noexcept;

// ---------------------------------------------------------------------------
// Bounds (all limits are fail-closed)
// ---------------------------------------------------------------------------

struct Limits {
    size_t max_input_bytes = 1u << 20;  // 1 MiB
    size_t max_output_bytes = 2u << 20; // placeholders may grow the text
    size_t max_token_bytes = 512;       // one key/token candidate
    size_t max_path_bytes = 4096;       // one path span
    size_t max_username_bytes = 256;    // one username span
    size_t max_private_key_bytes = 65536;
    size_t max_matches = 4096;          // selected spans, fail-closed above
    size_t max_report_json_bytes = 1u << 20;
    uint32_t max_scan_depth = 64; // bracket nesting in the scanned text
    uint32_t max_json_depth = 12; // report JSON nesting
    // Entropy gate for generic token payloads, in thousandths of a bit.
    uint32_t min_entropy_millibits_per_char = 2500; // >= 2.5 bits/char
    uint32_t min_entropy_bits = 64;
    size_t min_generic_token_bytes = 8; // payload after a known prefix
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct RuleConfig {
    Rule rule = Rule::Email;
    Action action = Action::Redact;
    bool enabled = true;
};

struct Config {
    Limits limits;
    std::vector<RuleConfig> rules;      // must not contain a duplicate rule
    std::vector<std::string> path_roots; // e.g. "/home/"
    std::vector<std::string> username_markers; // e.g. "user="
};

// All rules enabled: redact everywhere except Path (hash). Default roots:
// "/home/", "/Users/", "/root/", "C:\\Users\\", "C:/Users/".
Config default_config();

// Ok, or RedMalformed with a short detail ("duplicate-rule", "limits", ...).
Status validate_config(const Config & config, std::string * detail);

// ---------------------------------------------------------------------------
// Results and audit report
// ---------------------------------------------------------------------------

struct Match {
    Rule rule = Rule::Email;
    size_t begin = 0;
    size_t end = 0; // exclusive
    Action action = Action::Redact;
    std::string placeholder; // empty for Allow, digest-only otherwise
    std::string span_sha256; // full 64-hex digest of rule + span

    bool operator==(const Match & other) const noexcept;
    bool operator!=(const Match & other) const noexcept;
};

struct Report {
    Status status = Status::Ok;
    std::string detail;
    std::string schema = std::string(kSchemaId);
    ExportPolicy export_policy = ExportPolicy::Internal;
    bool export_allowed = true;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    std::string input_sha256;
    std::string output_sha256;
    uint32_t scan_depth_max = 0;
    uint32_t suppressed_benign = 0; // candidates dropped by FP controls
    uint32_t rejected_luhn = 0;     // card-like spans that failed Luhn
    std::vector<Match> matches;
    std::string receipt_sha256; // sealed over the canonical body
};

struct Result {
    Status status = Status::Ok;
    std::string detail;
    std::string output; // empty on deny / error
    Report report;

    bool ok() const noexcept { return status == Status::Ok; }
};

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

// Self-contained FIPS 180-4 SHA-256, lowercase hex.
std::string sha256_hex(std::string_view data);

// Total Shannon entropy of `data` in thousandths of a bit (deterministic
// fixed-point, no floating point).
uint64_t shannon_entropy_millibits(std::string_view data) noexcept;
// Entropy per byte in thousandths of a bit.
uint32_t entropy_millibits_per_char(std::string_view data) noexcept;
// Whole-bit estimate (millibits / 1000).
uint64_t estimated_entropy_bits(std::string_view data) noexcept;

// Luhn checksum over the decimal digits of `digits` (separators ignored).
bool luhn_valid(std::string_view digits) noexcept;

// SHA-256 of the placeholder domain + rule name + ":" + begin + ":" + end.
std::string span_sha256(Rule rule, size_t begin, size_t end);

// "[[REDACTED:<rule>:<12 hex>]]", "[[HASHED:<rule>:<32 hex>]]" or "" for Allow.
std::string placeholder_for(Rule rule, size_t begin, size_t end, Action action);

// ---------------------------------------------------------------------------
// Scanning
// ---------------------------------------------------------------------------

// Detect, resolve overlaps (longest span, then rule priority, then earliest)
// and apply per-rule actions. Report is always populated; output is empty when
// the status is RED.
Result filter_text(std::string_view input, const Config & config);

// filter_text + export policy gating. Quarantine refuses non-empty content;
// Public refuses raw (Allow) or Deny spans; Internal refuses Deny spans.
Result export_text(std::string_view input, const Config & config,
                   ExportPolicy policy);

// ---------------------------------------------------------------------------
// Audit report serialization / verification
// ---------------------------------------------------------------------------

// Canonical JSON body (sorted keys, no whitespace) excluding receipt_sha256.
std::string canonical_report_body(const Report & report);
// Canonical JSON including receipt_sha256 at its sorted position.
std::string report_json(const Report & report);
// SHA-256 of canonical_report_body(report).
std::string compute_report_receipt_sha256(const Report & report);

// Strict bounded verification: NoDataAbsent on empty, RedLimit when oversize,
// RedMalformed / RedDepth on invalid JSON, RedSchema on bad fields or
// placeholder/span-digest mismatch, RedTamper on non-canonical text or a
// receipt mismatch. On Ok the report was accepted as canonical and sealed.
Status verify_report_json(std::string_view json, const Limits & limits,
                          std::string * detail);

// ---------------------------------------------------------------------------
// Matched naive control (test/diagnostic only)
// ---------------------------------------------------------------------------

struct NaiveSpan {
    Rule rule = Rule::Email;
    size_t begin = 0;
    size_t end = 0;
};

// Unvalidated std::regex scan of the first 64 KiB: no Luhn, no entropy gate,
// no benign-token suppression, no overlap resolution. Demonstrates the
// over-reporting that filter_text controls for.
std::vector<NaiveSpan> naive_regex_scan(std::string_view input);

} // namespace privacy_filter
} // namespace cyber_llama
