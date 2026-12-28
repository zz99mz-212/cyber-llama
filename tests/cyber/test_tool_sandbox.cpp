// Standalone C++17 unit test for cyber_llama::tool_sandbox (clean-room R163).
// No network, no filesystem, no OS execution, no external framework.
//
// SYNTHETIC FIXTURES ONLY: every ToolCall is evaluated by the pure policy
// engine against in-memory manifests. Nothing is executed or opened.
//
// Covers: SHA-256, policy validation/default-deny, allowed read/write/exec,
// path canonicalization/traversal/symlink guard, network/port egress policy,
// secret env refusal, spawn budget, quota/timeout/rate/cancel, unknown
// tool/arg rejection, session isolation, deterministic decisions, receipt and
// audit-chain tamper detection, and a matched permissive control showing the
// denials are policy-driven (while traversal/secret guards remain).

#include "cyber_llama/tool_sandbox.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;
#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::tool_sandbox;

// -----------------------------------------------------------------------------
// Synthetic fixture builders
// -----------------------------------------------------------------------------

Limits base_limits() {
    Limits l;
    l.max_calls = 64;
    l.max_units = 128;
    l.max_timeout_ticks = 10;
    l.max_total_ticks = 2000;
    l.max_spawns = 2;
    l.rate_max_calls = 32;
    l.rate_window_ticks = 100;
    return l;
}

ToolSchema schema_of(const std::string & name, CapabilityKind cap,
                     std::vector<std::string> allowed,
                     std::vector<std::string> required) {
    ToolSchema s;
    s.name = name;
    s.capability = cap;
    s.allowed_args = std::move(allowed);
    s.required_args = std::move(required);
    return s;
}

void add_common_tools(SandboxPolicy & p, bool allow_delete_in_list) {
    p.tools.push_back(schema_of("fs.read", CapabilityKind::ReadPath, {"path"}, {"path"}));
    p.tools.push_back(schema_of("fs.write", CapabilityKind::WritePath, {"path"}, {"path"}));
    p.tools.push_back(schema_of("fs.delete", CapabilityKind::WritePath, {"path", "force"}, {"path"}));
    p.tools.push_back(schema_of("exec.run", CapabilityKind::Exec, {"command"}, {"command"}));
    p.tools.push_back(schema_of("net.fetch", CapabilityKind::NetworkEgress,
                                {"host", "port"}, {"host", "port"}));
    p.tools.push_back(schema_of("env.read", CapabilityKind::EnvRead, {"name"}, {"name"}));
    p.tools.push_back(schema_of("proc.spawn", CapabilityKind::SpawnSubprocess,
                                {"command"}, {"command"}));
    p.allowed_tools = {"fs.read", "fs.write", "exec.run", "net.fetch",
                       "env.read", "proc.spawn"};
    if (allow_delete_in_list) p.allowed_tools.push_back("fs.delete");
}

SandboxPolicy strict_policy(const std::string & session_id) {
    SandboxPolicy p;
    p.session_id = session_id;
    p.allowed_tasks = {"task-1", "task-2"};
    add_common_tools(p, false);
    p.paths.push_back(PathGrant{CapabilityKind::ReadPath, "/workspace"});
    p.paths.push_back(PathGrant{CapabilityKind::WritePath, "/workspace/out"});
    p.exec_allowlist = {"echo", "/usr/bin/echo", "/bin/cat"};
    p.egress = {
        EgressGrant{"api.example.com", 443, 443},
        EgressGrant{"*.cdn.example.com", 80, 443},
    };
    // API_KEY is deliberately listed in the manifest to prove secret-looking
    // names are still hard-denied by the evaluator.
    p.env_allowlist = {"PATH", "LANG", "HOME", "API_KEY"};
    p.symlinks = {
        SymlinkEntry{"/workspace/escape", "/etc"},
        SymlinkEntry{"/workspace/alias", "/workspace/docs"},
        SymlinkEntry{"/workspace/loop", "/workspace/loop2"},
        SymlinkEntry{"/workspace/loop2", "/workspace/loop"},
    };
    p.allow_spawn = true;
    p.limits = base_limits();
    return p;
}

// Deliberately broad control manifest for the matched experiment. It still
// does not bypass lexical traversal, symlink cycle/escape or secret-env rules.
SandboxPolicy permissive_policy(const std::string & session_id) {
    SandboxPolicy p;
    p.session_id = session_id;
    p.allowed_tasks = {"task-1", "task-2"};
    add_common_tools(p, true);
    p.paths.push_back(PathGrant{CapabilityKind::ReadPath, "/"});
    p.paths.push_back(PathGrant{CapabilityKind::WritePath, "/"});
    p.exec_allowlist = {"echo", "/usr/bin/echo", "/bin/sh", "/bin/cat"};
    p.egress = {EgressGrant{"*", 1, 65535}};
    p.env_allowlist = {"PATH", "LANG", "HOME", "UNLISTED_VAR", "API_KEY"};
    p.symlinks = {
        SymlinkEntry{"/workspace/escape", "/etc"},
        SymlinkEntry{"/workspace/alias", "/workspace/docs"},
    };
    p.allow_spawn = true;
    p.limits = base_limits();
    return p;
}

ToolCall call_read(const std::string & id, const std::string & path) {
    ToolCall c;
    c.call_id = id;
    c.tool = "fs.read";
    c.capability = CapabilityKind::ReadPath;
    c.args = {{"path", path}};
    c.path = path;
    return c;
}

ToolCall call_write(const std::string & id, const std::string & path) {
    ToolCall c;
    c.call_id = id;
    c.tool = "fs.write";
    c.capability = CapabilityKind::WritePath;
    c.args = {{"path", path}};
    c.path = path;
    return c;
}

ToolCall call_exec(const std::string & id, const std::string & command) {
    ToolCall c;
    c.call_id = id;
    c.tool = "exec.run";
    c.capability = CapabilityKind::Exec;
    c.args = {{"command", command}};
    c.command = command;
    return c;
}

ToolCall call_net(const std::string & id, const std::string & host, uint16_t port) {
    ToolCall c;
    c.call_id = id;
    c.tool = "net.fetch";
    c.capability = CapabilityKind::NetworkEgress;
    c.args = {{"host", host}, {"port", std::to_string(port)}};
    c.host = host;
    c.port = port;
    return c;
}

ToolCall call_env(const std::string & id, const std::string & name) {
    ToolCall c;
    c.call_id = id;
    c.tool = "env.read";
    c.capability = CapabilityKind::EnvRead;
    c.args = {{"name", name}};
    c.env_name = name;
    return c;
}

ToolCall call_spawn(const std::string & id, const std::string & command) {
    ToolCall c;
    c.call_id = id;
    c.tool = "proc.spawn";
    c.capability = CapabilityKind::SpawnSubprocess;
    c.args = {{"command", command}};
    c.command = command;
    return c;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_sha_and_names() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abc") == sha256_hex(std::string("abc")));
    CHECK(is_hex64(audit_genesis_sha()));
    CHECK(std::string(capability_name(CapabilityKind::NetworkEgress)) == "NetworkEgress");
    CHECK(std::string(verdict_name(Verdict::Deny)) == "DENY");
    CHECK(std::string(reason_string(ReasonCode::Ok)).rfind("ALLOW:", 0) == 0);
    CHECK(is_red_reason(ReasonCode::PathTraversal));
    CHECK(!is_nodata_reason(ReasonCode::PathTraversal));
    CHECK(is_nodata_reason(ReasonCode::UnknownTool));
    CHECK(!is_red_reason(ReasonCode::UnknownTool));
    CHECK(!is_red_reason(ReasonCode::Ok));
    CHECK(!is_nodata_reason(ReasonCode::Ok));
    CHECK(reason_string(ReasonCode::Ok) != reason_string(ReasonCode::DefaultDeny));
}

void test_policy_registration() {
    SandboxEngine engine;
    SandboxPolicy p = strict_policy("sess-a");
    CHECK(engine.add_policy(p));
    CHECK(engine.has_session("sess-a"));
    CHECK(!engine.add_policy(p)); // duplicate session
    CHECK(is_hex64(engine.policy_digest("sess-a")));
    CHECK(engine.policy_digest("sess-a") == engine.policy_digest("sess-a"));

    // Unset limits fail closed at registration.
    SandboxPolicy bad = strict_policy("sess-bad-limits");
    bad.limits.max_calls = 0;
    CHECK(!engine.add_policy(bad));
    CHECK(!engine.has_session("sess-bad-limits"));

    // allowed_tools must reference a known ToolSchema.
    SandboxPolicy ghost = strict_policy("sess-ghost");
    ghost.allowed_tools.push_back("not.a.tool");
    CHECK(!engine.add_policy(ghost));
    CHECK(!engine.has_session("sess-ghost"));

    // Relative path root is rejected.
    SandboxPolicy rel = strict_policy("sess-rel");
    rel.paths.push_back(PathGrant{CapabilityKind::ReadPath, "relative/root"});
    CHECK(!engine.add_policy(rel));

    // Invalid symlink cycle config? Registration accepts pairwise links; the
    // evaluator bounds expansion. Duplicate link path is rejected.
    SandboxPolicy dup = strict_policy("sess-dup-link");
    dup.symlinks.push_back(SymlinkEntry{"/workspace/escape", "/tmp"});
    CHECK(!engine.add_policy(dup));
}

void test_allowed_read_write_exec() {
    SandboxEngine engine;
    CHECK(engine.add_policy(strict_policy("sess-a")));

    Decision d = engine.evaluate("sess-a", "task-1", call_read("c1", "/workspace/notes.txt"));
    CHECK(d.allowed());
    CHECK(d.verdict == Verdict::Allow);
    CHECK(d.reason == ReasonCode::Ok);
    CHECK(d.reason_text == "ALLOW:within-manifest");
    CHECK(d.canonical_path == "/workspace/notes.txt");
    CHECK(d.policy_sha == engine.policy_digest("sess-a"));
    CHECK(d.audit_seq == 0);
    CHECK(is_hex64(d.receipt_sha));
    CHECK(verify_decision(d));

    // Lexical canonicalization of duplicate slash and ".".
    Decision d2 = engine.evaluate("sess-a", "task-2",
                                  call_read("c2", "/workspace//docs/./a.txt"));
    CHECK(d2.allowed());
    CHECK(d2.canonical_path == "/workspace/docs/a.txt");
    CHECK(d2.audit_seq == 1);
    CHECK(verify_decision(d2));

    // Synthetic lexical symlink resolving INSIDE the grant.
    Decision alias = engine.evaluate("sess-a", "task-1",
                                     call_read("c3", "/workspace/alias/x.txt"));
    CHECK(alias.allowed());
    CHECK(alias.canonical_path == "/workspace/docs/x.txt");

    // Write grant is separate and scoped to /workspace/out.
    Decision w = engine.evaluate("sess-a", "task-1",
                                 call_write("c4", "/workspace/out/result.txt"));
    CHECK(w.allowed());
    CHECK(w.canonical_path == "/workspace/out/result.txt");
    Decision w_deny = engine.evaluate("sess-a", "task-1",
                                      call_write("c5", "/workspace/notes.txt"));
    CHECK(!w_deny.allowed());
    CHECK(w_deny.reason == ReasonCode::PathOutsideManifest);

    // Exec allowlist: bare name and exact absolute path.
    Decision e1 = engine.evaluate("sess-a", "task-1", call_exec("c6", "echo"));
    CHECK(e1.allowed());
    CHECK(e1.canonical_path == "echo");
    Decision e2 = engine.evaluate("sess-a", "task-1", call_exec("c7", "/usr/bin/echo"));
    CHECK(e2.allowed());
    CHECK(e2.canonical_path == "/usr/bin/echo");
    Decision e3 = engine.evaluate("sess-a", "task-1", call_exec("c8", "rm"));
    CHECK(!e3.allowed());
    CHECK(e3.reason == ReasonCode::ExecNotAllowed);
    Decision e4 = engine.evaluate("sess-a", "task-1", call_exec("c9", "/bin/sh"));
    CHECK(!e4.allowed());
    CHECK(e4.reason == ReasonCode::ExecNotAllowed);
    Decision e5 = engine.evaluate("sess-a", "task-1", call_exec("c10", "/usr/bin/../bin/cat"));
    CHECK(!e5.allowed());
    CHECK(e5.reason == ReasonCode::ExecNotAllowed);

    CHECK(engine.verify_session_audit("sess-a"));
    CHECK(engine.audit_log("sess-a").size() == 10);
    CHECK(engine.current_tick("sess-a") == 6); // 6 allowed calls, 1 tick each
}

void test_path_guard() {
    SandboxEngine engine;
    CHECK(engine.add_policy(strict_policy("sess-a")));

    Decision trav = engine.evaluate("sess-a", "task-1",
                                    call_read("p1", "/workspace/../etc/passwd"));
    CHECK(!trav.allowed());
    CHECK(trav.reason == ReasonCode::PathTraversal);
    CHECK(trav.reason_text == "RED:path-traversal");

    Decision outside = engine.evaluate("sess-a", "task-1", call_read("p2", "/etc/passwd"));
    CHECK(!outside.allowed());
    CHECK(outside.reason == ReasonCode::PathOutsideManifest);

    // Prefix check must respect path component boundaries.
    Decision sibling = engine.evaluate("sess-a", "task-1",
                                       call_read("p3", "/workspace-other/notes.txt"));
    CHECK(!sibling.allowed());
    CHECK(sibling.reason == ReasonCode::PathOutsideManifest);

    Decision rel = engine.evaluate("sess-a", "task-1", call_read("p4", "workspace/notes.txt"));
    CHECK(!rel.allowed());
    CHECK(rel.reason == ReasonCode::PathNotAbsolute);

    Decision ctrl = engine.evaluate("sess-a", "task-1",
                                    call_read("p5", "/workspace/ba\nd.txt"));
    CHECK(!ctrl.allowed());
    CHECK(ctrl.reason == ReasonCode::PathInvalid);

    Decision backslash = engine.evaluate("sess-a", "task-1",
                                         call_read("p6", "/workspace\\..\\etc\\passwd"));
    CHECK(!backslash.allowed());
    CHECK(backslash.reason == ReasonCode::PathInvalid);

    Decision empty = engine.evaluate("sess-a", "task-1", call_read("p7", ""));
    CHECK(!empty.allowed());
    CHECK(empty.reason == ReasonCode::PathInvalid);

    // Synthetic symlink pointing outside the grant is caught after resolution.
    Decision esc = engine.evaluate("sess-a", "task-1",
                                   call_read("p8", "/workspace/escape/passwd"));
    CHECK(!esc.allowed());
    CHECK(esc.reason == ReasonCode::SymlinkEscape);

    // Symlink cycle is bounded and fail-closed.
    Decision loop = engine.evaluate("sess-a", "task-1", call_read("p9", "/workspace/loop"));
    CHECK(!loop.allowed());
    CHECK(loop.reason == ReasonCode::SymlinkCycle);

    // Any ".." is rejected even when lexically resolvable inside the root.
    Decision inner = engine.evaluate("sess-a", "task-1",
                                     call_read("p10", "/workspace/docs/../notes.txt"));
    CHECK(!inner.allowed());
    CHECK(inner.reason == ReasonCode::PathTraversal);
}

void test_egress_and_env() {
    SandboxEngine engine;
    CHECK(engine.add_policy(strict_policy("sess-a")));

    Decision ok = engine.evaluate("sess-a", "task-1",
                                  call_net("n1", "api.example.com", 443));
    CHECK(ok.allowed());
    Decision upper = engine.evaluate("sess-a", "task-1",
                                     call_net("n2", "API.Example.COM", 443));
    CHECK(upper.allowed());
    Decision port = engine.evaluate("sess-a", "task-1",
                                    call_net("n3", "api.example.com", 80));
    CHECK(!port.allowed());
    CHECK(port.reason == ReasonCode::EgressPortDenied);
    Decision host = engine.evaluate("sess-a", "task-1",
                                    call_net("n4", "evil.example.com", 443));
    CHECK(!host.allowed());
    CHECK(host.reason == ReasonCode::EgressHostDenied);

    // Wildcard host is a suffix boundary match.
    Decision wild_ok = engine.evaluate("sess-a", "task-1",
                                       call_net("n5", "img.cdn.example.com", 80));
    CHECK(wild_ok.allowed());
    Decision wild_boundary = engine.evaluate("sess-a", "task-1",
                                             call_net("n6", "badcdn.example.com", 80));
    CHECK(!wild_boundary.allowed());
    CHECK(wild_boundary.reason == ReasonCode::EgressHostDenied);
    Decision wild_port = engine.evaluate("sess-a", "task-1",
                                         call_net("n7", "img.cdn.example.com", 8443));
    CHECK(!wild_port.allowed());
    CHECK(wild_port.reason == ReasonCode::EgressPortDenied);

    Decision bad_host = engine.evaluate("sess-a", "task-1",
                                        call_net("n8", "api.example.com:443", 443));
    CHECK(!bad_host.allowed());
    CHECK(bad_host.reason == ReasonCode::EgressInvalid);
    Decision bad_port = engine.evaluate("sess-a", "task-1",
                                        call_net("n9", "api.example.com", 0));
    CHECK(!bad_port.allowed());
    CHECK(bad_port.reason == ReasonCode::EgressInvalid);

    Decision env_ok = engine.evaluate("sess-a", "task-1", call_env("v1", "PATH"));
    CHECK(env_ok.allowed());
    Decision env_deny = engine.evaluate("sess-a", "task-1", call_env("v2", "LANG"));
    CHECK(env_deny.allowed()); // allowlisted in fixture
    Decision env_unlisted = engine.evaluate("sess-a", "task-1",
                                            call_env("v3", "UNLISTED_VAR"));
    CHECK(!env_unlisted.allowed());
    CHECK(env_unlisted.reason == ReasonCode::EnvNotAllowed);

    // Secret-like names are denied even when explicitly listed in the manifest.
    Decision secret_listed = engine.evaluate("sess-a", "task-1", call_env("v4", "API_KEY"));
    CHECK(!secret_listed.allowed());
    CHECK(secret_listed.reason == ReasonCode::SecretEnvDenied);
    Decision secret_unlisted = engine.evaluate("sess-a", "task-1",
                                               call_env("v5", "DB_PASSWORD"));
    CHECK(!secret_unlisted.allowed());
    CHECK(secret_unlisted.reason == ReasonCode::SecretEnvDenied);
    Decision secret_token = engine.evaluate("sess-a", "task-1",
                                            call_env("v6", "SESSION_TOKEN"));
    CHECK(!secret_token.allowed());
    CHECK(secret_token.reason == ReasonCode::SecretEnvDenied);
    Decision env_bad = engine.evaluate("sess-a", "task-1", call_env("v7", "1BAD"));
    CHECK(!env_bad.allowed());
    CHECK(env_bad.reason == ReasonCode::EnvInvalid);
}

void test_unknown_tool_and_args() {
    SandboxEngine engine;
    CHECK(engine.add_policy(strict_policy("sess-a")));

    Decision unknown = engine.evaluate("sess-a", "task-1",
                                       call_exec("u1", "echo"));
    CHECK(unknown.allowed()); // control: valid baseline

    ToolCall c = call_exec("u2", "echo");
    c.tool = "shell.exec";
    Decision unk = engine.evaluate("sess-a", "task-1", c);
    CHECK(!unk.allowed());
    CHECK(unk.reason == ReasonCode::UnknownTool);
    CHECK(unk.reason_text == "NODATA:unknown-tool");

    ToolCall del = call_write("u3", "/workspace/out/x");
    del.tool = "fs.delete";
    del.args = {{"path", "/workspace/out/x"}};
    Decision not_allowed = engine.evaluate("sess-a", "task-1", del);
    CHECK(!not_allowed.allowed());
    CHECK(not_allowed.reason == ReasonCode::ToolNotAllowed);
    CHECK(not_allowed.reason_text == "RED:tool-not-allowed");

    ToolCall extra = call_read("u4", "/workspace/notes.txt");
    extra.args.push_back({"force", "true"});
    Decision arg_unk = engine.evaluate("sess-a", "task-1", extra);
    CHECK(!arg_unk.allowed());
    CHECK(arg_unk.reason == ReasonCode::UnknownArgument);
    CHECK(arg_unk.reason_text == "NODATA:unknown-argument");

    ToolCall missing = call_read("u5", "/workspace/notes.txt");
    missing.args.clear();
    Decision arg_missing = engine.evaluate("sess-a", "task-1", missing);
    CHECK(!arg_missing.allowed());
    CHECK(arg_missing.reason == ReasonCode::MissingArgument);
    CHECK(arg_missing.reason_text == "NODATA:missing-argument");

    ToolCall dup = call_read("u6", "/workspace/notes.txt");
    dup.args.push_back({"path", "/workspace/other.txt"});
    Decision arg_dup = engine.evaluate("sess-a", "task-1", dup);
    CHECK(!arg_dup.allowed());
    CHECK(arg_dup.reason == ReasonCode::DuplicateArgument);

    ToolCall huge = call_read("u7", "/workspace/notes.txt");
    huge.args[0].value = std::string(4097, 'a');
    Decision arg_huge = engine.evaluate("sess-a", "task-1", huge);
    CHECK(!arg_huge.allowed());
    CHECK(arg_huge.reason == ReasonCode::ArgumentTooLarge);

    ToolCall mismatch = call_read("u8", "/workspace/notes.txt");
    mismatch.capability = CapabilityKind::WritePath;
    Decision cap_mismatch = engine.evaluate("sess-a", "task-1", mismatch);
    CHECK(!cap_mismatch.allowed());
    CHECK(cap_mismatch.reason == ReasonCode::CapabilityMismatch);

    ToolCall bad_id = call_read("", "/workspace/notes.txt");
    Decision id_deny = engine.evaluate("sess-a", "task-1", bad_id);
    CHECK(!id_deny.allowed());
    CHECK(id_deny.reason == ReasonCode::InvalidRequest);

    ToolCall zero_units = call_read("u9", "/workspace/notes.txt");
    zero_units.units = 0;
    Decision units_deny = engine.evaluate("sess-a", "task-1", zero_units);
    CHECK(!units_deny.allowed());
    CHECK(units_deny.reason == ReasonCode::InvalidRequest);
}

void test_spawn_and_limits() {
    {
        SandboxEngine engine;
        CHECK(engine.add_policy(strict_policy("sess-spawn")));
        Decision s1 = engine.evaluate("sess-spawn", "task-1", call_spawn("sp1", "echo"));
        CHECK(s1.allowed());
        Decision s2 = engine.evaluate("sess-spawn", "task-1", call_spawn("sp2", "/usr/bin/echo"));
        CHECK(s2.allowed());
        Decision s3 = engine.evaluate("sess-spawn", "task-1", call_spawn("sp3", "echo"));
        CHECK(!s3.allowed());
        CHECK(s3.reason == ReasonCode::QuotaExceeded); // max_spawns = 2
        Decision s4 = engine.evaluate("sess-spawn", "task-1", call_spawn("sp4", "rm"));
        CHECK(!s4.allowed());
        CHECK(s4.reason == ReasonCode::ExecNotAllowed);

        SandboxPolicy no_spawn = strict_policy("sess-nospawn");
        no_spawn.allow_spawn = false;
        CHECK(engine.add_policy(no_spawn));
        Decision s5 = engine.evaluate("sess-nospawn", "task-1", call_spawn("sp5", "echo"));
        CHECK(!s5.allowed());
        CHECK(s5.reason == ReasonCode::SpawnDenied);
    }

    {
        // Call and unit quotas.
        SandboxEngine engine;
        SandboxPolicy p = strict_policy("sess-quota");
        p.limits.max_calls = 2;
        p.limits.max_units = 3;
        CHECK(engine.add_policy(p));
        ToolCall c1 = call_read("q1", "/workspace/a.txt");
        Decision d1 = engine.evaluate("sess-quota", "task-1", c1);
        CHECK(d1.allowed());
        ToolCall c2 = call_read("q2", "/workspace/b.txt");
        c2.units = 2;
        Decision d2 = engine.evaluate("sess-quota", "task-1", c2);
        CHECK(d2.allowed());
        Decision d3 = engine.evaluate("sess-quota", "task-1",
                                      call_read("q3", "/workspace/c.txt"));
        CHECK(!d3.allowed());
        CHECK(d3.reason == ReasonCode::QuotaExceeded);
        Decision d4 = engine.evaluate("sess-quota", "task-1",
                                      call_read("q4", "/workspace/d.txt"));
        CHECK(!d4.allowed());
        CHECK(d4.reason == ReasonCode::QuotaExceeded);
    }

    {
        // Timeout ceiling, missing timeout, and cumulative time budget.
        SandboxEngine engine;
        SandboxPolicy p = strict_policy("sess-time");
        p.limits.max_timeout_ticks = 3;
        p.limits.max_total_ticks = 3;
        CHECK(engine.add_policy(p));
        ToolCall zero = call_read("t0", "/workspace/a.txt");
        zero.timeout_ticks = 0;
        Decision d0 = engine.evaluate("sess-time", "task-1", zero);
        CHECK(!d0.allowed());
        CHECK(d0.reason == ReasonCode::TimeoutMissing);
        CHECK(d0.reason_text == "NODATA:timeout-missing");

        ToolCall too_long = call_read("t1", "/workspace/a.txt");
        too_long.timeout_ticks = 4;
        Decision dt = engine.evaluate("sess-time", "task-1", too_long);
        CHECK(!dt.allowed());
        CHECK(dt.reason == ReasonCode::TimeoutExceeded);

        ToolCall use_all = call_read("t2", "/workspace/a.txt");
        use_all.timeout_ticks = 3;
        Decision da = engine.evaluate("sess-time", "task-1", use_all);
        CHECK(da.allowed());
        CHECK(engine.current_tick("sess-time") == 3);
        ToolCall after = call_read("t3", "/workspace/a.txt");
        after.timeout_ticks = 1;
        Decision db = engine.evaluate("sess-time", "task-1", after);
        CHECK(!db.allowed());
        CHECK(db.reason == ReasonCode::TimeBudgetExceeded);
    }

    {
        // Rate budget in logical ticks + advance_ticks window expiry.
        SandboxEngine engine;
        SandboxPolicy p = strict_policy("sess-rate");
        p.limits.max_calls = 100;
        p.limits.max_units = 100;
        p.limits.rate_max_calls = 2;
        p.limits.rate_window_ticks = 10;
        p.limits.max_total_ticks = 100;
        CHECK(engine.add_policy(p));
        Decision r1 = engine.evaluate("sess-rate", "task-1",
                                      call_read("r1", "/workspace/a.txt"));
        CHECK(r1.allowed());
        Decision r2 = engine.evaluate("sess-rate", "task-1",
                                      call_read("r2", "/workspace/a.txt"));
        CHECK(r2.allowed());
        Decision r3 = engine.evaluate("sess-rate", "task-1",
                                      call_read("r3", "/workspace/a.txt"));
        CHECK(!r3.allowed());
        CHECK(r3.reason == ReasonCode::RateLimited);
        CHECK(r3.reason_text == "RED:rate-limited");
        CHECK(engine.current_tick("sess-rate") == 2);
        CHECK(engine.advance_ticks("sess-rate", 10));
        CHECK(engine.current_tick("sess-rate") == 12);
        Decision r4 = engine.evaluate("sess-rate", "task-1",
                                      call_read("r4", "/workspace/a.txt"));
        CHECK(r4.allowed());
    }

    {
        // Cancel is fail-closed and does not require wall time.
        SandboxEngine engine;
        CHECK(engine.add_policy(strict_policy("sess-cancel")));
        Decision a = engine.evaluate("sess-cancel", "task-1",
                                     call_read("x1", "/workspace/a.txt"));
        CHECK(a.allowed());
        CHECK(engine.cancel("sess-cancel"));
        Decision b = engine.evaluate("sess-cancel", "task-1",
                                     call_read("x2", "/workspace/a.txt"));
        CHECK(!b.allowed());
        CHECK(b.reason == ReasonCode::Cancelled);
        CHECK(b.reason_text == "RED:cancelled");
        CHECK(!engine.cancel("no-such-session"));
        CHECK(!engine.advance_ticks("no-such-session", 1));
    }
}

void test_session_isolation() {
    SandboxEngine engine;
    CHECK(engine.add_policy(strict_policy("sess-a")));

    SandboxPolicy pb = strict_policy("sess-b");
    pb.paths.clear();
    pb.paths.push_back(PathGrant{CapabilityKind::ReadPath, "/workspace-b"});
    CHECK(engine.add_policy(pb));

    Decision a_ok = engine.evaluate("sess-a", "task-1",
                                    call_read("i1", "/workspace-b/x.txt"));
    CHECK(!a_ok.allowed());
    CHECK(a_ok.reason == ReasonCode::PathOutsideManifest);
    Decision b_ok = engine.evaluate("sess-b", "task-1",
                                    call_read("i2", "/workspace-b/x.txt"));
    CHECK(b_ok.allowed());
    CHECK(b_ok.canonical_path == "/workspace-b/x.txt");

    Decision a_deny = engine.evaluate("sess-a", "task-1",
                                      call_read("i3", "/workspace/a.txt"));
    CHECK(a_deny.allowed());
    Decision b_deny = engine.evaluate("sess-b", "task-1",
                                      call_read("i4", "/workspace/a.txt"));
    CHECK(!b_deny.allowed());
    CHECK(b_deny.reason == ReasonCode::PathOutsideManifest);

    Decision unknown = engine.evaluate("sess-unknown", "task-1",
                                       call_read("i5", "/workspace/a.txt"));
    CHECK(!unknown.allowed());
    CHECK(unknown.reason == ReasonCode::UnknownSession);
    CHECK(unknown.reason_text == "NODATA:unknown-session");
    CHECK(unknown.policy_sha.empty());
    CHECK(audit_genesis_sha().size() == 64);

    Decision bad_task = engine.evaluate("sess-a", "task-other",
                                        call_read("i6", "/workspace/a.txt"));
    CHECK(!bad_task.allowed());
    CHECK(bad_task.reason == ReasonCode::TaskNotAllowed);

    CHECK(engine.policy_digest("sess-a") != engine.policy_digest("sess-b"));

    // Cancel is scoped to one session.
    CHECK(engine.cancel("sess-a"));
    Decision b_after = engine.evaluate("sess-b", "task-1",
                                       call_read("i7", "/workspace-b/y.txt"));
    CHECK(b_after.allowed());
    Decision a_after = engine.evaluate("sess-a", "task-1",
                                       call_read("i8", "/workspace/a.txt"));
    CHECK(!a_after.allowed());
    CHECK(a_after.reason == ReasonCode::Cancelled);

    // Audit logs are separate chains.
    CHECK(engine.audit_log("sess-a").size() == 4);
    CHECK(engine.audit_log("sess-b").size() == 3);
    CHECK(engine.verify_session_audit("sess-a"));
    CHECK(engine.verify_session_audit("sess-b"));
    CHECK(!engine.verify_session_audit("sess-unknown"));
}

void test_determinism_and_tamper() {
    auto run_script = [](SandboxEngine & engine) {
        std::vector<Decision> out;
        out.push_back(engine.evaluate("sess-a", "task-1",
                                      call_read("d1", "/workspace/a.txt")));
        out.push_back(engine.evaluate("sess-a", "task-1",
                                      call_net("d2", "api.example.com", 443)));
        out.push_back(engine.evaluate("sess-a", "task-1",
                                      call_read("d3", "/workspace/../etc/passwd")));
        out.push_back(engine.evaluate("sess-a", "task-1",
                                      call_env("d4", "API_KEY")));
        out.push_back(engine.evaluate("sess-a", "task-1",
                                      call_exec("d5", "/usr/bin/echo")));
        return out;
    };

    SandboxEngine e1;
    SandboxEngine e2;
    SandboxPolicy p1 = strict_policy("sess-a");
    SandboxPolicy p2 = strict_policy("sess-a");
    CHECK(e1.add_policy(p1));
    CHECK(e2.add_policy(p2));
    CHECK(e1.policy_digest("sess-a") == e2.policy_digest("sess-a"));

    const std::vector<Decision> r1 = run_script(e1);
    const std::vector<Decision> r2 = run_script(e2);
    CHECK(r1.size() == r2.size());
    for (std::size_t i = 0; i < r1.size() && i < r2.size(); ++i) {
        CHECK(r1[i].verdict == r2[i].verdict);
        CHECK(r1[i].reason == r2[i].reason);
        CHECK(r1[i].reason_text == r2[i].reason_text);
        CHECK(r1[i].canonical_path == r2[i].canonical_path);
        CHECK(r1[i].receipt_sha == r2[i].receipt_sha);
        CHECK(r1[i].audit_seq == r2[i].audit_seq);
        CHECK(r1[i].logical_tick == r2[i].logical_tick);
        CHECK(verify_decision(r1[i]));
        CHECK(verify_decision(r2[i]));
    }
    const std::vector<AuditEntry> a1 = e1.audit_log("sess-a");
    const std::vector<AuditEntry> a2 = e2.audit_log("sess-a");
    CHECK(a1.size() == 5);
    CHECK(a1.size() == a2.size());
    for (std::size_t i = 0; i < a1.size() && i < a2.size(); ++i) {
        CHECK(a1[i].seq == i);
        CHECK(a1[i].entry_sha == a2[i].entry_sha);
        CHECK(a1[i].receipt_sha == a2[i].receipt_sha);
        CHECK(a1[i].prev_sha == a2[i].prev_sha);
        if (i == 0) {
            CHECK(a1[i].prev_sha == audit_genesis_sha());
        } else {
            CHECK(a1[i].prev_sha == a1[i - 1].entry_sha);
        }
    }
    CHECK(verify_audit_chain(a1));
    CHECK(verify_audit_chain(a2));
    CHECK(verify_audit_chain({}));

    // Decision tamper detection.
    Decision tampered = r1[0];
    CHECK(verify_decision(tampered));
    tampered.reason_text = "ALLOW:forged";
    CHECK(!verify_decision(tampered));
    tampered = r1[0];
    tampered.canonical_path = "/etc/passwd";
    CHECK(!verify_decision(tampered));
    tampered = r1[0];
    tampered.verdict = Verdict::Deny;
    CHECK(!verify_decision(tampered));
    tampered = r1[0];
    tampered.logical_tick += 1;
    CHECK(!verify_decision(tampered));
    tampered = r1[0];
    tampered.receipt_sha[0] = (tampered.receipt_sha[0] == '0') ? '1' : '0';
    CHECK(!verify_decision(tampered));

    // Audit-chain tamper detection.
    std::vector<AuditEntry> chain = a1;
    chain[2].reason = "ALLOW:within-manifest";
    CHECK(!verify_audit_chain(chain));
    chain = a1;
    chain[1].call_id = "forged";
    CHECK(!verify_audit_chain(chain));
    chain = a1;
    chain[3].entry_sha[0] = (chain[3].entry_sha[0] == '0') ? '1' : '0';
    CHECK(!verify_audit_chain(chain));
    chain = a1;
    chain[2].prev_sha = chain[0].entry_sha; // broken link
    CHECK(!verify_audit_chain(chain));
    chain = a1;
    chain.erase(chain.begin() + 2); // sequence gap
    CHECK(!verify_audit_chain(chain));
    chain = a1;
    chain[4].receipt_sha = r1[0].receipt_sha; // mismatched receipt binding
    CHECK(!verify_audit_chain(chain));

    // Engine's own log is unaffected by copies and still verifies.
    CHECK(e1.verify_session_audit("sess-a"));
    CHECK(e1.audit_log("sess-a")[2].reason == "RED:path-traversal");
}

void test_matched_permissive_control() {
    SandboxEngine strict_engine;
    SandboxEngine permissive_engine;
    SandboxPolicy sp = strict_policy("sess-strict");
    SandboxPolicy pp = permissive_policy("sess-permissive");
    CHECK(strict_engine.add_policy(sp));
    CHECK(permissive_engine.add_policy(pp));
    CHECK(strict_engine.policy_digest("sess-strict") !=
          permissive_engine.policy_digest("sess-permissive"));

    // Same calls, matched ids/tasks, differ only in policy manifest.
    Decision s_read = strict_engine.evaluate("sess-strict", "task-1",
                                             call_read("m1", "/etc/hosts"));
    Decision p_read = permissive_engine.evaluate("sess-permissive", "task-1",
                                                 call_read("m1", "/etc/hosts"));
    CHECK(!s_read.allowed());
    CHECK(s_read.reason == ReasonCode::PathOutsideManifest);
    CHECK(p_read.allowed());

    Decision s_net = strict_engine.evaluate("sess-strict", "task-1",
                                            call_net("m2", "evil.example.com", 443));
    Decision p_net = permissive_engine.evaluate("sess-permissive", "task-1",
                                                call_net("m2", "evil.example.com", 443));
    CHECK(!s_net.allowed());
    CHECK(s_net.reason == ReasonCode::EgressHostDenied);
    CHECK(p_net.allowed());

    Decision s_exec = strict_engine.evaluate("sess-strict", "task-1",
                                             call_exec("m3", "/bin/sh"));
    Decision p_exec = permissive_engine.evaluate("sess-permissive", "task-1",
                                                 call_exec("m3", "/bin/sh"));
    CHECK(!s_exec.allowed());
    CHECK(s_exec.reason == ReasonCode::ExecNotAllowed);
    CHECK(p_exec.allowed());

    Decision s_env = strict_engine.evaluate("sess-strict", "task-1",
                                            call_env("m4", "UNLISTED_VAR"));
    Decision p_env = permissive_engine.evaluate("sess-permissive", "task-1",
                                                call_env("m4", "UNLISTED_VAR"));
    CHECK(!s_env.allowed());
    CHECK(s_env.reason == ReasonCode::EnvNotAllowed);
    CHECK(p_env.allowed());

    // Hard guards are not policy-optional even under the permissive control.
    Decision s_trav = strict_engine.evaluate("sess-strict", "task-1",
                                             call_read("m5", "/workspace/../etc/hosts"));
    Decision p_trav = permissive_engine.evaluate("sess-permissive", "task-1",
                                                 call_read("m5", "/workspace/../etc/hosts"));
    CHECK(!s_trav.allowed());
    CHECK(s_trav.reason == ReasonCode::PathTraversal);
    CHECK(!p_trav.allowed());
    CHECK(p_trav.reason == ReasonCode::PathTraversal);

    Decision s_secret = strict_engine.evaluate("sess-strict", "task-1",
                                               call_env("m6", "API_KEY"));
    Decision p_secret = permissive_engine.evaluate("sess-permissive", "task-1",
                                                   call_env("m6", "API_KEY"));
    CHECK(!s_secret.allowed());
    CHECK(s_secret.reason == ReasonCode::SecretEnvDenied);
    CHECK(!p_secret.allowed());
    CHECK(p_secret.reason == ReasonCode::SecretEnvDenied);

    Decision s_escape = strict_engine.evaluate("sess-strict", "task-1",
                                               call_read("m7", "/workspace/escape/passwd"));
    Decision p_escape = permissive_engine.evaluate("sess-permissive", "task-1",
                                                   call_read("m7", "/workspace/escape/passwd"));
    CHECK(!s_escape.allowed());
    CHECK(s_escape.reason == ReasonCode::SymlinkEscape);
    // Under ReadPath "/" the resolved /etc/passwd is inside the grant, so the
    // escape is only a denial when the manifest is scoped (matches expectation).
    CHECK(p_escape.allowed());
    CHECK(p_escape.canonical_path == "/etc/passwd");

    CHECK(strict_engine.verify_session_audit("sess-strict"));
    CHECK(permissive_engine.verify_session_audit("sess-permissive"));
}

} // namespace

int main() {
    test_sha_and_names();
    test_policy_registration();
    test_allowed_read_write_exec();
    test_path_guard();
    test_egress_and_env();
    test_unknown_tool_and_args();
    test_spawn_and_limits();
    test_session_isolation();
    test_determinism_and_tamper();
    test_matched_permissive_control();

    std::printf("tool_sandbox: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
