#pragma once

// -----------------------------------------------------------------------------
// Deterministic tool capability / authority sandbox policy (clean-room R163).
//
// Pure C++17 policy evaluation and audit. It executes nothing: no OS calls, no
// filesystem, no network, no subprocess, no threads, no wall clock, no
// randomness and no llama/ggml dependency. A caller evaluates a ToolCall
// against a session-scoped SandboxPolicy and either honors an Allow decision
// or refuses a Deny decision before touching a real adapter.
//
// Capabilities are typed:
//   ReadPath, WritePath  lexical path canonicalization, traversal rejection,
//                        synthetic lexical symlink resolution, root scoping
//   Exec                 exact command / basename allowlist
//   NetworkEgress        host (exact or *.suffix wildcard) + port range
//   EnvRead              exact name allowlist; secret-like names hard-denied
//   SpawnSubprocess      explicit allow_spawn flag + spawn quota + exec list
//
// Policy is default-deny:
//   * no session -> NODATA:unknown-session
//   * task not in the session's allowed_tasks -> NODATA:task-not-allowed
//   * known tool not in allowed_tools -> RED:tool-not-allowed
//   * tool absent from the schema table -> NODATA:unknown-tool
//   * unknown/duplicate/missing arguments -> typed NODATA/RED rejection
//   * capabilities are granted only by matching manifest entries
//   * limits, time budget, quota and rate budget must all be positive and are
//     checked in logical ticks (never wall time)
//
// Decisions carry a deterministic receipt SHA-256; each session audit log is
// an append-only hash chain (prev_sha + receipt_sha + typed fields). Both can
// be re-verified without trusting the engine (verify_decision,
// verify_audit_chain).
//
// Typed RED / NODATA reason strings are stable and printed by reason_string().
// Classical CPU only; no quantum speedup is claimed or modelled.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace tool_sandbox {

// FIPS 180-4 SHA-256, lowercase hex. Deterministic and self-contained.
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// 1. Typed capabilities, verdicts and reason codes
// -----------------------------------------------------------------------------

enum class CapabilityKind : uint8_t {
    ReadPath        = 0,
    WritePath       = 1,
    Exec            = 2,
    NetworkEgress   = 3,
    EnvRead         = 4,
    SpawnSubprocess = 5,
};
const char * capability_name(CapabilityKind kind) noexcept;

enum class Verdict : uint8_t {
    Allow = 0,
    Deny  = 1,
};
const char * verdict_name(Verdict verdict) noexcept;

enum class ReasonCode : uint8_t {
    Ok                = 0,
    DefaultDeny       = 1,
    InvalidRequest    = 2,
    UnknownSession    = 3,
    TaskNotAllowed    = 4,
    UnknownTool       = 5,
    ToolNotAllowed    = 6,
    UnknownArgument   = 7,
    MissingArgument   = 8,
    DuplicateArgument = 9,
    ArgumentTooLarge  = 10,
    CapabilityMismatch = 11,
    CapabilityNotGranted = 12,
    PathNotAbsolute   = 13,
    PathInvalid       = 14,
    PathTraversal     = 15,
    SymlinkCycle      = 16,
    SymlinkEscape     = 17,
    PathOutsideManifest = 18,
    ExecNotAllowed    = 19,
    EgressInvalid     = 20,
    EgressHostDenied  = 21,
    EgressPortDenied  = 22,
    EnvInvalid        = 23,
    EnvNotAllowed     = 24,
    SecretEnvDenied   = 25,
    SpawnDenied       = 26,
    LimitsUnset       = 27,
    TimeoutMissing    = 28,
    TimeoutExceeded   = 29,
    TimeBudgetExceeded = 30,
    QuotaExceeded     = 31,
    RateLimited       = 32,
    Cancelled         = 33,
};
const char * reason_code_name(ReasonCode reason) noexcept;
// "ALLOW:..." for Ok, "RED:..." for policy refusals, "NODATA:..." for
// unknown/absent data or unset limits.
const char * reason_string(ReasonCode reason) noexcept;
bool is_red_reason(ReasonCode reason) noexcept;
bool is_nodata_reason(ReasonCode reason) noexcept;

// -----------------------------------------------------------------------------
// 2. Manifest / policy types
// -----------------------------------------------------------------------------

// Known tool schema. `allowed_args` bounds the argument namespace; every
// required argument must also be listed in `allowed_args`. Argument names are
// opaque keys checked for exact membership, not interpreted as code.
struct ToolSchema {
    std::string name;
    CapabilityKind capability = CapabilityKind::ReadPath;
    std::vector<std::string> allowed_args;
    std::vector<std::string> required_args;
};

// Path grant root. The root is normalized lexically at registration time.
// `kind` must be ReadPath or WritePath.
struct PathGrant {
    CapabilityKind kind = CapabilityKind::ReadPath;
    std::string root;
};

// Egress grant. `host` is lowercase exact, "*", or "*.suffix". Port bounds
// are inclusive and must be in [1, 65535].
struct EgressGrant {
    std::string host;
    uint16_t port_min = 1;
    uint16_t port_max = 65535;
};

// Synthetic lexical symlink entry used by the policy evaluator (no OS stat).
// Both paths must be absolute; resolution is bounded and cycle-checked.
struct SymlinkEntry {
    std::string link;
    std::string target;
};

// All budgets are required to be positive (except max_spawns, which only
// matters when SpawnSubprocess is requested). Logical ticks are integer units
// owned by the caller/engine; there is no wall clock.
struct Limits {
    uint64_t max_calls        = 0; // total allowed calls per session
    uint64_t max_units        = 0; // total requested resource units
    uint64_t max_timeout_ticks = 0; // per-call timeout ceiling
    uint64_t max_total_ticks  = 0; // cumulative allowed timeout budget
    uint64_t max_spawns       = 0; // total allowed spawns
    uint64_t rate_max_calls   = 0; // allowed calls per rate window
    uint64_t rate_window_ticks = 0; // logical window length
};

struct SandboxPolicy {
    std::string session_id;
    std::vector<std::string> allowed_tasks;
    std::vector<std::string> allowed_tools; // must refer to ToolSchema names
    std::vector<ToolSchema> tools;
    std::vector<PathGrant> paths;
    std::vector<std::string> exec_allowlist;
    std::vector<EgressGrant> egress;
    std::vector<std::string> env_allowlist;
    std::vector<SymlinkEntry> symlinks;
    bool allow_spawn = false;
    Limits limits;
};

// -----------------------------------------------------------------------------
// 3. Requests, decisions and audit
// -----------------------------------------------------------------------------

struct ToolArgument {
    std::string name;
    std::string value;
};

// A fake-adapter call description. `args` carries the schema-checked argument
// namespace; the typed fields carry the authority request evaluated below.
struct ToolCall {
    std::string call_id;
    std::string tool;
    CapabilityKind capability = CapabilityKind::ReadPath;
    std::vector<ToolArgument> args;
    std::string path;      // ReadPath / WritePath
    std::string command;   // Exec / SpawnSubprocess
    std::string host;      // NetworkEgress
    uint16_t port = 0;     // NetworkEgress
    std::string env_name;  // EnvRead
    uint64_t units = 1;    // resource units charged on allow
    uint64_t timeout_ticks = 1; // logical ticks charged on allow
};

struct Decision {
    std::string session_id;
    std::string task_id;
    std::string tool;
    std::string call_id;
    Verdict verdict = Verdict::Deny;
    ReasonCode reason = ReasonCode::DefaultDeny;
    std::string reason_text;    // reason_string(reason), verified on check
    std::string canonical_path; // normalized path for allowed read/write
    std::string policy_sha;     // policy digest (empty for unknown session)
    uint64_t audit_seq = 0;
    uint64_t logical_tick = 0;  // session tick after the decision
    std::string receipt_sha;    // SHA-256 over the decision fields

    bool allowed() const noexcept { return verdict == Verdict::Allow; }
};

struct AuditEntry {
    uint64_t seq = 0;
    std::string session_id;
    std::string task_id;
    std::string tool;
    std::string call_id;
    std::string verdict;     // verdict_name(decision.verdict)
    std::string reason;      // reason_string(decision.reason)
    std::string receipt_sha; // decision receipt bound into the chain
    uint64_t logical_tick = 0;
    std::string prev_sha;
    std::string entry_sha;
};

// Independent verification helpers (do not trust the engine's state).
bool verify_decision(const Decision & decision);
bool verify_audit_chain(const std::vector<AuditEntry> & entries);
std::string audit_genesis_sha();

// -----------------------------------------------------------------------------
// 4. Engine: per-session policy, usage accounting and append-only audit chain
// -----------------------------------------------------------------------------

class SandboxEngine {
public:
    SandboxEngine();
    ~SandboxEngine();
    SandboxEngine(const SandboxEngine &) = delete;
    SandboxEngine & operator=(const SandboxEngine &) = delete;
    SandboxEngine(SandboxEngine &&) noexcept;
    SandboxEngine & operator=(SandboxEngine &&) noexcept;

    // Validate, normalize and register one session policy. Fails closed on
    // invalid policy (unset limits, bad roots, duplicate schema/tool names,
    // duplicate session) and leaves engine state unchanged.
    bool add_policy(const SandboxPolicy & policy);
    bool has_session(const std::string & session_id) const;

    // Evaluate one fake-adapter call. Always returns a decision; denials for a
    // known session are appended to that session's audit chain too.
    Decision evaluate(const std::string & session_id,
                      const std::string & task_id,
                      const ToolCall & call);

    // Cancel all future calls in a session (RED:cancelled).
    bool cancel(const std::string & session_id);

    // Advance the session's logical clock so rate windows can expire without
    // any wall clock.
    bool advance_ticks(const std::string & session_id, uint64_t ticks);

    // Observation helpers.
    std::vector<AuditEntry> audit_log(const std::string & session_id) const;
    bool verify_session_audit(const std::string & session_id) const;
    std::string policy_digest(const std::string & session_id) const;
    uint64_t current_tick(const std::string & session_id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tool_sandbox
} // namespace cyber_llama
