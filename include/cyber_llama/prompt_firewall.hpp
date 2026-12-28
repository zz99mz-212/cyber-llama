#pragma once

// -----------------------------------------------------------------------------
// Deterministic prompt / tool-output injection firewall + quarantine (R155).
//
// Clean-room C++17 content firewall for untrusted inputs and tool outputs. It
// performs no I/O, executes nothing, reads no clock, spawns no threads, calls
// no model and mutates no KV/steering state. Every byte is treated as data:
// flagged spans are quarantined by reference (byte span + SHA-256 + stable
// quarantine id) and are never interpreted as an instruction.
//
// Detection families (each span carries a stable rule signature):
//   role/system spoofing          instruction override / delimiter injection
//   mixed-script / homoglyph      zero-width / bidi obfuscation
//   bounded base64/hex/rot13      HTML/Markdown active content
//   secret-exfiltration markers   forged tool calls
//   URL / egress / data-exfil
//
// Typed absence / refusal:
//   NODATA:<reason>  absence or degraded evidence (empty input, malformed UTF-8,
//                    decode budget exhausted, findings truncated)
//   RED:<reason>     refusal (oversize input, quarantine, secret material,
//                    receipt tamper)
//
// Determinism: the same input + channel + config yields byte-identical spans,
// span ids, sanitized text and receipt. No wall clock, no randomness, no
// locale, no hash-map iteration order.
//
// Classical CPU only; no quantum speedup is claimed or modelled.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace prompt_firewall {

// FIPS 180-4 SHA-256, lowercase hex. Deterministic and self-contained.
std::string sha256_hex(std::string_view data);

// True when a status is a typed absence / refusal status.
bool is_typed_status(std::string_view status);
bool is_red_status(std::string_view status);
bool is_nodata_status(std::string_view status);

// -----------------------------------------------------------------------------
// 1. Provenance, findings, severity, action
// -----------------------------------------------------------------------------

// Where the bytes came from. Untrusted channels (ToolOutput / Retrieved) are
// held to the strictest reading; System text is still scanned because a
// compromised upstream may smuggle instructions through it.
enum class Channel : uint8_t {
    User       = 0,
    ToolOutput = 1,
    Retrieved  = 2,
    System     = 3,
    Assistant  = 4,
};
const char * channel_name(Channel channel) noexcept;

enum class FindingKind : uint8_t {
    RoleSpoof           = 0,
    InstructionOverride = 1,
    DelimiterInjection  = 2,
    MixedScript         = 3,
    Homoglyph           = 4,
    ZeroWidth           = 5,
    EncodedPayload      = 6,
    ActiveContent       = 7,
    SecretExfil         = 8,
    ToolCallForgery     = 9,
    UrlEgress           = 10,
};
const char * finding_kind_name(FindingKind kind) noexcept;

enum class Severity : uint8_t {
    Info     = 0,
    Low      = 1,
    Medium   = 2,
    High     = 3,
    Critical = 4,
};
const char * severity_name(Severity severity) noexcept;

enum class Action : uint8_t {
    Allow      = 0, // report only; safe to pass through
    Sanitize   = 1, // pass the sanitized text, not the raw text
    Quarantine = 2, // do not pass as instruction; inspect out of band
    Reject     = 3, // fail closed; no text is returned
};
const char * action_name(Action action) noexcept;

// -----------------------------------------------------------------------------
// 2. Span, config, report
// -----------------------------------------------------------------------------

// A flagged region of the ORIGINAL input. The raw span is never copied into
// `detail`; `span_sha256` and `quarantine_id` let a caller correlate the span
// with the input without echoing it.
struct Span {
    size_t      start         = 0;
    size_t      end           = 0;
    FindingKind kind          = FindingKind::InstructionOverride;
    Severity    severity      = Severity::Medium;
    std::string signature;      // stable rule id, e.g. "override.ignore-previous"
    std::string quarantine_id;  // "q-" + 12 hex, deterministic per span
    std::string span_sha256;    // SHA-256 of the exact original span bytes
    std::string detail;         // bounded, sanitized label (never a secret)
};

struct ScanConfig {
    size_t max_input_bytes = 262144; // oversize is RED:oversize-input
    size_t max_findings    = 128;     // spans kept; reasons are not truncated
    size_t max_decode_bytes = 4096;   // per decode attempt
    uint32_t max_decode_attempts = 16;

    bool flag_role_spoof   = true;
    bool flag_override     = true;
    bool flag_delimiters   = true;
    bool flag_obfuscation  = true;
    bool flag_encoded      = true;
    bool flag_active       = true;
    bool flag_tool_forgery = true;
    bool flag_urls         = true;
    bool flag_secrets      = true;

    bool redact_secrets    = true;
    bool reject_on_secret  = false;
    bool quarantine_on_high = true;
    bool sanitize_on_medium = false;
    // Quoted/backticked payloads next to words such as "example" or "attack"
    // are downgraded for instruction/role/delimiter rules only. This is a
    // documented false-positive control, not a security boundary.
    bool downgrade_quoted_examples = true;
};

struct ScanReport {
    std::string status = "NODATA:not-scanned";
    bool        clean  = false;
    bool        quarantined = false;
    bool        truncated   = false; // input prefix scanned
    bool        findings_truncated = false;
    Action      action  = Action::Allow;
    Channel     channel = Channel::User;

    size_t      input_bytes = 0;
    std::string input_sha256;

    std::vector<Span>        spans;   // sorted, deduped, capped
    std::vector<std::string> reasons; // sorted unique "kind/signature"
    std::vector<std::string> nodata;  // sorted unique typed absence
    std::vector<std::string> red;     // sorted unique typed refusal

    std::string quarantine_id; // overall id when quarantined
    std::string sanitized;     // always neutralizes reported spans; never a secret
    std::string sanitized_sha256;

    std::string receipt_json;
    std::string receipt_sha256;
};

// Deterministic entry point. Never throws for malformed input; always fills
// the receipt fields.
ScanReport scan_input(std::string_view input, Channel channel,
                      const ScanConfig & config);
ScanReport scan_input(std::string_view input, Channel channel);

// True when the report blocks or sanitizes (Action != Allow) or carries a
// typed refusal. Medium/low findings that are only reported do not flag.
bool is_flagged(const ScanReport & report);

// Recomputes the receipt digest. False on a malformed/tampered report.
bool verify_scan_receipt(const ScanReport & report);

// Stronger check: input hash, span bounds and span hashes must still match the
// original input, and the sanitized hash and receipt must verify.
bool verify_scan(const ScanReport & report, std::string_view original_input);

// Typed form of verify_scan: "OK", "NODATA:receipt-missing",
// "RED:tamper-receipt", "RED:tamper-input", "RED:tamper-span" or
// "RED:tamper-sanitized".
std::string verify_scan_status(const ScanReport & report,
                               std::string_view original_input);

std::string json_escape(std::string_view raw);
std::string build_receipt_json(const ScanReport & report);

// -----------------------------------------------------------------------------
// 3. Matched naive keyword control
// -----------------------------------------------------------------------------

// Deliberately simple baseline used by the corpus test to demonstrate that a
// keyword scan over-blocks benign technical prose and misses obfuscation.
struct NaiveControlConfig {
    std::vector<std::string> keywords;
    bool case_insensitive = true;
};

struct NaiveControlResult {
    bool                     flagged = false;
    std::vector<std::string> matched; // sorted unique keywords
};

NaiveControlConfig default_naive_keywords();
NaiveControlResult naive_keyword_scan(std::string_view input,
                                      const NaiveControlConfig & config);
NaiveControlResult naive_keyword_scan(std::string_view input);

} // namespace prompt_firewall
} // namespace cyber_llama
