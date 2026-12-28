// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module test_server_kv_cache_fuzz; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R350 bounded deterministic adversarial / differential fuzz verification for
// the server prompt-cache/checkpoint KV wrapper plus the typed KV-options path
// (R265/R280/R339/R293/R329 changes).
//
// Standalone C++17 test: no external test framework. All inputs are synthetic,
// deterministic and driven by an explicit seed. The test compiles only the
// additive wrapper section of tools/server/server-context.cpp via
// CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST and links the typed
// adapter/guard/entropy helpers in private scratch. No model, server or
// network is touched.
//
// Usage: test_server_kv_cache_fuzz [--seed N] [--max-option-cases N]
//          [--max-mutations N] [--time-budget-ms N] [--max-print N]

#define CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST 1
#include "../../tools/server/server-context.cpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_kv_cache_codec;
namespace skv = cyber_llama::serverkv;
namespace kvguard = cyber_llama::kvguard;
namespace kventropy = cyber_llama::kventropy;

// ---------------------------------------------------------------------------
// Deterministic PRNG (splitmix64)
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }
    size_t pick(size_t n) { return n == 0 ? 0 : static_cast<size_t>(next() % n); }
};

// ---------------------------------------------------------------------------
// Bookkeeping / bounded diagnostics
// ---------------------------------------------------------------------------

struct ModStats {
    const char * name = "";
    long checks = 0;
    long fails = 0;
    long cases = 0;
};

std::vector<ModStats> g_stats;
long g_checks = 0;
long g_failures = 0;
long g_mutations = 0;
long g_option_cases = 0;
long g_roundtrips = 0;
long g_resealed = 0;
long g_secret_checks = 0;
int g_max_print = 60;
int g_printed = 0;
uint64_t g_seed = 0x53525633524B4631ULL; // "SRV3RKF1"
uint64_t g_mutation_budget = 160;
uint64_t g_option_budget = 320;
std::chrono::steady_clock::time_point g_deadline;
bool g_time_capped = false;
std::string g_trace;
bool g_big_stack_valid = false;
std::vector<uint8_t> g_big_stack_raw;
std::vector<uint8_t> g_big_stack_stored;

ModStats & mod(const char * name) {
    for (ModStats & ms : g_stats) {
        if (std::strcmp(ms.name, name) == 0) return ms;
    }
    g_stats.push_back(ModStats{name, 0, 0, 0});
    return g_stats.back();
}

void fail(ModStats & ms, const std::string & msg) {
    ++ms.fails;
    ++g_failures;
    if (g_printed < g_max_print) {
        ++g_printed;
        std::fprintf(stderr, "  [FAIL %s] %s\n", ms.name, msg.c_str());
    }
}

bool check(ModStats & ms, bool cond, const std::string & msg) {
    ++ms.checks;
    ++g_checks;
    if (!cond) fail(ms, msg);
    return cond;
}

bool deadline_exceeded() {
    if (std::chrono::steady_clock::now() >= g_deadline) {
        g_time_capped = true;
        return true;
    }
    return false;
}

bool starts_with(const std::string & s, const char * p) {
    return s.rfind(p, 0) == 0;
}

bool typed_reason(const std::string & s) {
    return starts_with(s, "NODATA:") || starts_with(s, "RED:");
}

bool is_hex_sha(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool contains_marker(const std::string & s) {
    return s.find("Z9RAWMARK9") != std::string::npos ||
           s.find("sk-live") != std::string::npos ||
           s.find("ghp_") != std::string::npos ||
           s.find("hunter2") != std::string::npos;
}

void append_trace(const std::string & token) {
    if (g_trace.size() > 4u * 1024u * 1024u) return; // bounded trace buffer
    g_trace += token;
    g_trace.push_back('\n');
}

// ---------------------------------------------------------------------------
// Synthetic payloads
// ---------------------------------------------------------------------------

std::vector<uint8_t> gen_payload(size_t n, int kind, uint64_t seed) {
    std::vector<uint8_t> out(n, 0);
    Rng rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(kind + 1)));
    switch (kind % 7) {
        case 0: // structured compressible pattern (mirrors wiring fixture)
            for (size_t i = 0; i < n; ++i) {
                if ((i % 64) < 40) {
                    out[i] = static_cast<uint8_t>(((seed >> 8) + (i / 64) * 3) & 0xff);
                } else {
                    out[i] = static_cast<uint8_t>(((seed >> 16) ^ i) & 0x0f);
                }
            }
            break;
        case 1: // all zeros
            break;
        case 2: // short repeated cycle
        {
            std::vector<uint8_t> cycle(17);
            for (uint8_t & b : cycle) b = static_cast<uint8_t>(rng.next() & 0xffu);
            for (size_t i = 0; i < n; ++i) out[i] = cycle[i % cycle.size()];
            break;
        }
        case 3: // uniform random
            for (uint8_t & b : out) b = static_cast<uint8_t>(rng.next() & 0xffu);
            break;
        case 4: { // runs
            size_t i = 0;
            while (i < n) {
                const uint8_t v = static_cast<uint8_t>(rng.next() & 0xffu);
                const size_t run = 1u + rng.pick(19u);
                for (size_t j = 0; j < run && i < n; ++j, ++i) out[i] = v;
            }
            break;
        }
        case 5: // ramp + sparse spikes
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<uint8_t>(i & 0xffu);
                if (i % 997u == 0u) out[i] ^= 0x80u;
            }
            break;
        default: // alternating high/low
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<uint8_t>((i & 1u) ? (0xA5u ^ (i & 0x0fu))
                                                       : (0x5Au | ((i / 3u) & 0x0fu)));
            }
            break;
    }
    return out;
}

std::vector<uint8_t> pattern_bytes(size_t n, uint8_t seed = 0) {
    std::vector<uint8_t> out(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if ((i % 64) < 40) {
            out[i] = static_cast<uint8_t>((seed + (i / 64) * 3) & 0xff);
        } else {
            out[i] = static_cast<uint8_t>((seed ^ i) & 0x0f);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Small bytes helpers
// ---------------------------------------------------------------------------

uint32_t rd32le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t rd64le(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void wr32le(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

void wr64le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

// ---------------------------------------------------------------------------
// Config helpers
// ---------------------------------------------------------------------------

struct EnvArray {
    std::vector<std::string> storage;
    std::vector<const char *> ptrs;

    explicit EnvArray(const std::vector<std::string> & entries) : storage(entries) {
        ptrs.reserve(storage.size() + 1);
        for (const std::string & s : storage) ptrs.push_back(s.c_str());
        ptrs.push_back(nullptr);
    }

    const char * const * data() const { return ptrs.data(); }
};

Config resolve_cfg(const std::vector<std::string> & env_entries,
                   const std::string & profile = std::string(),
                   const std::vector<std::string> & request = std::vector<std::string>(),
                   bool envp_truncated = false) {
    EnvArray env(env_entries);
    return config_from_envp(env.data(), profile, request, envp_truncated);
}

const char * expected_typed_codec(Codec codec) {
    switch (codec) {
        case Codec::Lossless: return "lossless";
        case Codec::Kvql8:
        case Codec::Kvql4: return "kvql";
        case Codec::Shard: return "shard";
        case Codec::Astr: return "astr";
        case Codec::Stack: return "stack";
    }
    return "?";
}

void check_valid_config(ModStats & ms, const Config & cfg, Codec expected,
                        bool expect_requested, const std::string & label) {
    ++ms.cases;
    check(ms, cfg.valid, label + ": valid");
    check(ms, cfg.codec == expected,
          label + ": codec=" + codec_name(cfg.codec) + " expected=" + codec_name(expected));
    check(ms, cfg.requested == expect_requested,
          label + ": requested=" + std::to_string(cfg.requested ? 1 : 0));
    check(ms, cfg.reason == "OK", label + ": reason=" + cfg.reason);
    check(ms, cfg.status == "OK", label + ": status=" + cfg.status);
    check(ms, cfg.status_code == 0, label + ": status_code=" + std::to_string(cfg.status_code));
    check(ms, cfg.receipt_valid, label + ": receipt_valid");
    check(ms, starts_with(cfg.config_canonical, "schema=server_kv_options_v1\n"),
          label + ": canonical schema");
    check(ms, is_hex_sha(cfg.config_sha256), label + ": sha shape");
    check(ms, cfg.config_sha256 == skv::sha256_hex(cfg.config_canonical),
          label + ": sha matches canonical");
    check(ms, cfg.typed_codec == expected_typed_codec(expected),
          label + ": typed_codec=" + cfg.typed_codec);
    check(ms, is_enabled(cfg) == (expect_requested && expected != Codec::Lossless),
          label + ": enabled");
    check(ms, !cfg.applied_sources.empty(), label + ": sources non-empty");
    const std::string fields = config_log_fields(cfg);
    check(ms, fields.find("status=OK") != std::string::npos, label + ": log status");
    check(ms, fields.find("receipt_valid=1") != std::string::npos, label + ": log receipt");
    check(ms, fields.find("config_sha256=" + cfg.config_sha256) != std::string::npos,
          label + ": log sha");
    check(ms, !contains_marker(fields), label + ": no raw marker in log");
}

void check_reject_config(ModStats & ms, const Config & cfg, bool expect_requested,
                         const std::string & label, bool exercise_codec = true) {
    ++ms.cases;
    check(ms, !cfg.valid, label + ": invalid");
    check(ms, cfg.codec == Codec::Lossless, label + ": fail-closed codec lossless");
    check(ms, !is_enabled(cfg), label + ": disabled/inert");
    check(ms, cfg.requested == expect_requested,
          label + ": requested=" + std::to_string(cfg.requested ? 1 : 0) +
              " expected=" + std::to_string(expect_requested ? 1 : 0));
    check(ms, typed_reason(cfg.reason), label + ": typed reason='" + cfg.reason + "'");
    check(ms, cfg.status == cfg.reason, label + ": status mirrors reason");
    check(ms, cfg.status_code < 0, label + ": negative status code");
    check(ms, !cfg.receipt_valid, label + ": receipt invalid");
    check(ms, cfg.config_canonical.empty(), label + ": canonical empty on reject");
    check(ms, cfg.config_sha256.empty(), label + ": sha empty on reject");
    const std::string fields = config_log_fields(cfg);
    check(ms, fields.find("NODATA") != std::string::npos ||
                  fields.find("RED:") != std::string::npos,
          label + ": log fields typed status");
    check(ms, fields.find("receipt_valid=0") != std::string::npos,
          label + ": log receipt invalid");
    check(ms, fields.find("config_sha256=NODATA:no-receipt") != std::string::npos,
          label + ": log no-receipt token");
    check(ms, !contains_marker(fields) && !contains_marker(cfg.config_canonical) &&
                  !contains_marker(cfg.config_sha256),
          label + ": reject does not leak raw marker");
    if (exercise_codec) {
        const std::vector<uint8_t> raw = {1, 2, 3, 4, 5};
        std::vector<uint8_t> out = {9, 9, 9};
        std::string reason = "sentinel";
        const uint64_t err0 = g_errors_total.load();
        const bool enc = encode(raw, out, &reason, cfg);
        check(ms, !enc, label + ": encode fail-closed");
        check(ms, out.empty(), label + ": encode output cleared");
        check(ms, reason == cfg.reason && typed_reason(reason),
              label + ": encode typed reason");
        out = {8, 8, 8};
        reason = "sentinel";
        const bool dec = decode(raw, out, &reason, cfg);
        check(ms, !dec, label + ": decode fail-closed");
        check(ms, out.empty(), label + ": decode output cleared");
        check(ms, reason == cfg.reason && typed_reason(reason),
              label + ": decode typed reason");
        check(ms, g_errors_total.load() >= err0 + 2, label + ": errors counted");
    }
}

void check_parse_result(ModStats & ms, const skv::ParseResult & pr,
                        const std::string & label) {
    ++ms.cases;
    if (pr.ok()) {
        check(ms, pr.status == skv::StatusCode::Ok, label + ": parse ok status");
        check(ms, pr.reason == "OK", label + ": parse ok reason");
    } else {
        check(ms, pr.status != skv::StatusCode::Ok, label + ": parse reject status");
        check(ms, typed_reason(pr.reason), label + ": parse typed reason=" + pr.reason);
        check(ms, pr.reason == skv::status_reason(pr.status),
              label + ": parse reason matches status");
    }
}

void check_options_result(ModStats & ms, const skv::KvOptionsResult & res,
                          const std::string & label) {
    ++ms.cases;
    if (res.ok()) {
        check(ms, res.status == skv::StatusCode::Ok, label + ": status OK");
        check(ms, res.reason == "OK", label + ": reason OK");
        check(ms, starts_with(res.canonical, "schema=server_kv_options_v1\n"),
              label + ": canonical schema");
        check(ms, is_hex_sha(res.sha256), label + ": sha shape");
        check(ms, skv::verify_kv_options_receipt(res), label + ": receipt verifies");
    } else {
        check(ms, res.status != skv::StatusCode::Ok, label + ": reject status");
        check(ms, typed_reason(res.reason), label + ": typed reason=" + res.reason);
        check(ms, res.canonical.empty() && res.sha256.empty(),
              label + ": reject carries no receipt");
        std::string reason;
        check(ms, !skv::verify_kv_options_receipt(res, &reason),
              label + ": reject verify false");
        check(ms, reason == res.reason, label + ": reject verify own reason");
    }
}

// ---------------------------------------------------------------------------
// 1. Default inert pass-through and control configs
// ---------------------------------------------------------------------------

void test_default_controls() {
    ModStats & ms = mod("default_controls");

    const Config unset = config_from_envp(nullptr);
    check_valid_config(ms, unset, Codec::Lossless, false, "unset-null-envp");

    const Config empty_env = resolve_cfg({});
    check_valid_config(ms, empty_env, Codec::Lossless, false, "unset-empty-envp");
    check(ms, unset.config_sha256 == empty_env.config_sha256, "unset digests match");
    check(ms, unset.applied_sources == "default", "unset sources default");

    const skv::KvOptionsResult direct_lossless =
        skv::parse_and_resolve("", std::vector<std::pair<std::string, std::string>>{},
                               {"codec=lossless"});
    check_options_result(ms, direct_lossless, "direct-lossless");
    check(ms, direct_lossless.ok() && direct_lossless.sha256 == unset.config_sha256,
          "default digest equals typed lossless digest");

    const std::vector<size_t> sizes = {1u, 7u, 257u, 4096u, 262145u};
    for (size_t n : sizes) {
        const std::vector<uint8_t> raw = pattern_bytes(n, static_cast<uint8_t>(n));
        std::vector<uint8_t> out;
        std::string reason;
        check(ms, encode(raw, out, &reason, unset), "default encode ok");
        check(ms, out == raw, "default encode bit-identical");
        check(ms, reason == "OK", "default encode reason");
        out.clear();
        check(ms, decode(raw, out, &reason, unset), "default decode ok");
        check(ms, out == raw, "default decode bit-identical");
        check(ms, reason == "OK", "default decode reason");
        out.clear();
        check(ms, encode_with_codec(Codec::Lossless, raw, out, &reason),
              "lossless wrapper encode ok");
        check(ms, out == raw, "lossless wrapper bit-identical");
    }

    // Empty default state passes through.
    {
        const std::vector<uint8_t> raw;
        std::vector<uint8_t> out = {1, 2};
        std::string reason;
        check(ms, encode(raw, out, &reason, unset) && out.empty() && reason == "OK",
              "default empty encode pass-through");
        out = {1, 2};
        check(ms, decode(raw, out, &reason, unset) && out.empty() && reason == "OK",
              "default empty decode pass-through");
    }

    // Explicit lossless via legacy gate / typed env / profile / request.
    struct Variant {
        const char * name;
        Config cfg;
    };
    const std::vector<Variant> variants = {
        {"legacy-lossless", resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=lossless"})},
        {"typed-env-lossless",
         resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=lossless"})},
        {"profile-lossless", resolve_cfg({}, "codec=lossless\n")},
        {"request-lossless", resolve_cfg({}, "", {"codec=lossless"})},
        {"profile-json-lossless", resolve_cfg({}, "{\"codec\":\"lossless\"}")},
    };
    for (const Variant & v : variants) {
        check_valid_config(ms, v.cfg, Codec::Lossless, true, v.name);
        check(ms, v.cfg.config_sha256 == unset.config_sha256,
              std::string(v.name) + ": lossless digest stable");
        const std::vector<uint8_t> raw = pattern_bytes(513, 9);
        std::vector<uint8_t> out;
        std::string reason;
        check(ms, encode(raw, out, &reason, v.cfg) && out == raw,
              std::string(v.name) + ": encode pass-through");
        out.clear();
        check(ms, decode(raw, out, &reason, v.cfg) && out == raw,
              std::string(v.name) + ": decode pass-through");
    }

    // Process env path with all relevant variables unset (observed default).
    unsetenv("CYBER_LLAMA_KV_CACHE_CODEC");
    unsetenv("CYBER_LLAMA_SERVER_KV_CODEC");
    unsetenv("CYBER_LLAMA_SERVER_KV_PROFILE");
    const Config proc = config_from_env();
    check_valid_config(ms, proc, Codec::Lossless, false, "process-env-unset");
}

// ---------------------------------------------------------------------------
// 2. Codec matrix over small / odd / chunk-boundary / 1 MiB payloads
// ---------------------------------------------------------------------------

void test_codec_payload_matrix() {
    ModStats & ms = mod("codec_payload_matrix");
    struct CodecCase { Codec codec; const char * legacy_name; };
    const std::vector<CodecCase> codecs = {
        {Codec::Lossless, "lossless"},
        {Codec::Kvql8, "kvql8"},
        {Codec::Kvql4, "kvql4"},
        {Codec::Shard, "shard"},
        {Codec::Astr, "astr"},
        {Codec::Stack, "stack"},
    };
    const std::vector<size_t> sizes = {
        1u, 2u, 7u, 63u, 64u, 65u, 255u, 256u, 257u,
        4095u, 4096u, 4097u, 65537u, 262143u, 262144u, 262145u, 1048576u,
    };

    for (size_t ci = 0; ci < codecs.size(); ++ci) {
        const CodecCase & cc = codecs[ci];
        const std::string env = std::string("CYBER_LLAMA_KV_CACHE_CODEC=") + cc.legacy_name;
        const Config cfg = resolve_cfg({env});
        check_valid_config(ms, cfg, cc.codec, true,
                           std::string("matrix-") + cc.legacy_name);

        for (size_t si = 0; si < sizes.size(); ++si) {
            if (deadline_exceeded()) break;
            const size_t n = sizes[si];
            const int kind = (n == 1048576u) ? 0 : static_cast<int>((si + ci) % 7);
            const std::vector<uint8_t> raw =
                gen_payload(n, kind, g_seed ^ (static_cast<uint64_t>(ci) << 32) ^ si);
            if (cc.codec == Codec::Lossless) {
                std::vector<uint8_t> out;
                std::string reason;
                check(ms, encode(raw, out, &reason, cfg) && out == raw && reason == "OK",
                      "lossless encode raw size=" + std::to_string(n));
                out.clear();
                check(ms, decode(raw, out, &reason, cfg) && out == raw && reason == "OK",
                      "lossless decode raw size=" + std::to_string(n));
                ++g_roundtrips;
                continue;
            }

            std::vector<uint8_t> stored;
            std::string reason;
            const bool enc = encode(raw, stored, &reason, cfg);
            if (!check(ms, enc && reason == "OK",
                       std::string("encode ") + cc.legacy_name + " size=" +
                           std::to_string(n) + " reason=" + reason)) {
                continue;
            }
            check(ms, stored.size() > kPrefixBytes + kvguard::kEnvelopeHeaderBytes,
                  "wrapped envelope minimum size");
            check(ms, stored.size() >= kPrefixBytes &&
                          std::memcmp(stored.data(), kPrefix, kPrefixBytes) == 0,
                  "outer prefix magic");

            // Deterministic repeat encode for small/odd/chunk-boundary
            // payloads (large 1 MiB wire determinism is covered by replay
            // fixtures and keeps the sanitizer run bounded).
            if (n <= 4097u) {
                std::vector<uint8_t> stored2;
                std::string reason2;
                check(ms, encode(raw, stored2, &reason2, cfg) && reason2 == "OK" &&
                              stored2 == stored,
                      std::string("deterministic encode ") + cc.legacy_name +
                          " size=" + std::to_string(n));
            }
            if (cc.codec == Codec::Stack && n == 1048576u) {
                g_big_stack_valid = true;
                g_big_stack_raw = raw;
                g_big_stack_stored = stored;
            }

            std::vector<uint8_t> decoded;
            const bool dec = decode(stored, decoded, &reason, cfg);
            if (!check(ms, dec && reason == "OK",
                       std::string("decode ") + cc.legacy_name + " size=" +
                           std::to_string(n) + " reason=" + reason)) {
                continue;
            }
            check(ms, decoded == raw,
                  std::string("roundtrip ") + cc.legacy_name + " size=" +
                      std::to_string(n));
            ++g_roundtrips;

            // Permissive legacy decode is raw pass-through; strict rejects raw.
            std::vector<uint8_t> pass;
            std::string preason;
            check(ms, decode_allow_raw(raw, pass, true, &preason) && pass == raw,
                  "permissive raw pass-through");
            // Avoid raw payloads that coincidentally start with the prefix.
            if (raw.size() < kPrefixBytes ||
                std::memcmp(raw.data(), kPrefix, kPrefixBytes) != 0) {
                pass = {0x11, 0x22};
                check(ms, !decode_allow_raw(raw, pass, false, &preason) &&
                              pass.empty() && typed_reason(preason),
                      std::string("strict decode rejects raw ") + cc.legacy_name);
            }
        }
    }

    // Structured zeros should produce actual compression shrinkage.
    const std::vector<uint8_t> zeros(65536, 0);
    for (const CodecCase & cc : codecs) {
        if (cc.codec == Codec::Lossless) continue;
        std::vector<uint8_t> stored;
        std::string reason;
        check(ms, encode_with_codec(cc.codec, zeros, stored, &reason) && reason == "OK",
              std::string("zeros encode ") + cc.legacy_name);
        check(ms, stored.size() < zeros.size(),
              std::string("zeros compress shrink ") + cc.legacy_name);
        std::vector<uint8_t> back;
        check(ms, decode_allow_raw(stored, back, false, &reason) && back == zeros,
              std::string("zeros decode ") + cc.legacy_name);
    }

    // Empty state on enabled wrapper codecs: encode returns empty pass-through,
    // strict decode rejects typed truncated (documented observed edge).
    for (const CodecCase & cc : codecs) {
        if (cc.codec == Codec::Lossless) continue;
        std::vector<uint8_t> out;
        std::string reason;
        const std::vector<uint8_t> empty;
        check(ms, encode_with_codec(cc.codec, empty, out, &reason) &&
                      out.empty() && reason == "OK",
              std::string("empty encode ") + cc.legacy_name);
        out = {9, 8};
        check(ms, !decode_allow_raw(empty, out, false, &reason) && out.empty() &&
                      typed_reason(reason),
              std::string("empty strict decode rejects ") + cc.legacy_name);
    }
}

// ---------------------------------------------------------------------------
// 3. Targeted typed options / new codecs / bounds / secrets
// ---------------------------------------------------------------------------

const std::vector<std::string> & codec_name_pool() {
    static const std::vector<std::string> pool = {
        "lossless", "kvql8", "kvql4", "kvql", "shard", "astr", "stack",
        "pipeline", "rotentropy", "kv-rot-entropy", "kv_rot_entropy", "kvre",
        "mixedprec", "kv-mixed-precision", "kv_mixed_precision", "kvmp",
        "none", "ckv2", "mps", "kvec", "lattice", "dictionary", "pq",
        "tt", "autoencoder", "mixed", "bogus", "", "KVQL8", "sk-live-abc",
    };
    return pool;
}

void test_typed_options_targeted() {
    ModStats & ms = mod("typed_options_targeted");

    // R339 new typed codecs accepted by serverkv (aliases, defaults, receipt).
    const std::vector<std::string> rot_aliases = {
        "rotentropy", "kv-rot-entropy", "kv_rot_entropy", "kvre"};
    const std::vector<std::string> mp_aliases = {
        "mixedprec", "kv-mixed-precision", "kv_mixed_precision", "kvmp"};
    for (const std::string & alias : rot_aliases) {
        const skv::KvOptionsResult r =
            skv::parse_and_resolve("", {}, {"codec=" + alias});
        check_options_result(ms, r, "rot-alias-" + alias);
        check(ms, r.ok() && r.config.codec == skv::Codec::Rotentropy,
              "rot alias resolves Rotentropy");
        check(ms, r.ok() && r.config.bits == 8u && r.config.block == 32u &&
                      r.config.rank == 0u && r.config.pinned && !r.config.fallback,
              "rot defaults");
    }
    for (const std::string & alias : mp_aliases) {
        const skv::KvOptionsResult r =
            skv::parse_and_resolve("", {}, {"codec=" + alias});
        check_options_result(ms, r, "mp-alias-" + alias);
        check(ms, r.ok() && r.config.codec == skv::Codec::Mixedprec,
              "mixedprec alias resolves Mixedprec");
        check(ms, r.ok() && r.config.bits == 0u && r.config.rank == 0u &&
                      r.config.block == 64u && r.config.pinned && !r.config.fallback,
              "mixedprec defaults");
    }

    // New codecs via wrapper typed env/profile/request fail closed unsupported,
    // never enabled and never executed on opaque state bytes.
    for (const std::string & alias : rot_aliases) {
        const Config cfg = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=" + alias});
        check_reject_config(ms, cfg, true, "wrapper-rot-env-" + alias);
        check(ms, cfg.reason == "NODATA:unsupported-codec",
              "wrapper rot unsupported reason");
    }
    for (const std::string & alias : mp_aliases) {
        const Config cfg = resolve_cfg({}, "", {"codec=" + alias});
        check_reject_config(ms, cfg, true, "wrapper-mp-request-" + alias);
        check(ms, cfg.reason == "NODATA:unsupported-codec",
              "wrapper mp unsupported reason");
        const Config pcfg = resolve_cfg({}, "codec=" + alias + "\n");
        check_reject_config(ms, pcfg, true, "wrapper-mp-profile-" + alias);
    }
    {
        const Config legacy_rot = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=rotentropy"});
        check_reject_config(ms, legacy_rot, true, "legacy-rot");
        check(ms, legacy_rot.reason == "NODATA:unknown-kv-cache-codec",
              "legacy rot unknown reason");
        const Config legacy_mp = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=mixedprec"});
        check_reject_config(ms, legacy_mp, true, "legacy-mp");
        check(ms, legacy_mp.reason == "NODATA:unknown-kv-cache-codec",
              "legacy mp unknown reason");
    }

    // Wrapper codec aliases accepted via legacy env / typed env / profile /
    // request produce stable canonical receipt digests. Profile/request use
    // canonical serverkv names (kvql+bits, explicit stack list) while the
    // env gate additionally normalizes the R265 kvql8/kvql4/stack aliases.
    struct NameMap {
        const char * legacy;
        const char * typed_env;
        const char * profile_text;
        std::vector<std::string> request;
        Codec expected;
    };
    const std::vector<NameMap> maps = {
        {"lossless", "lossless", "codec=lossless\n", {"--codec=lossless"},
         Codec::Lossless},
        {"kvql8", "kvql8", "codec=kvql\nbits=8\n", {"codec=kvql", "bits=8"},
         Codec::Kvql8},
        {"kvql8", "kvql", "codec=kvql\nbits=8\n", {"codec=kvql", "bits=8"},
         Codec::Kvql8},
        {"kvql4", "kvql4", "codec=kvql\nbits=4\n", {"codec=kvql", "bits=4"},
         Codec::Kvql4},
        {"shard", "shard", "codec=shard\n", {"--codec=shard"}, Codec::Shard},
        {"astr", "astr", "codec=astr\n", {"codec=astr"}, Codec::Astr},
        {"stack", "stack", "codec=stack\nstack=kvql,shard,astr\n",
         {"--codec=stack"}, Codec::Stack},
    };
    for (const NameMap & nm : maps) {
        const Config legacy = resolve_cfg({std::string("CYBER_LLAMA_KV_CACHE_CODEC=") + nm.legacy});
        const Config typed = resolve_cfg({std::string("CYBER_LLAMA_SERVER_KV_CODEC=") + nm.typed_env});
        const Config profile = resolve_cfg({}, nm.profile_text);
        const Config request = resolve_cfg({}, "", nm.request);
        check_valid_config(ms, legacy, nm.expected, true,
                           std::string("alias-legacy-") + nm.legacy);
        check_valid_config(ms, typed, nm.expected, true,
                           std::string("alias-typed-") + nm.typed_env);
        check_valid_config(ms, profile, nm.expected, true,
                           std::string("alias-profile-") + nm.typed_env);
        check_valid_config(ms, request, nm.expected, true,
                           std::string("alias-request-") + nm.typed_env);
        check(ms, legacy.config_sha256 == typed.config_sha256 &&
                      typed.config_sha256 == profile.config_sha256 &&
                      profile.config_sha256 == request.config_sha256,
              std::string("alias digest parity ") + nm.legacy);
    }

    // Structured profile path uses canonical serverkv names; R265-only
    // profile aliases / missing stack list fail closed typed and inert (pinned
    // by existing R280 wiring test for stack).
    {
        const Config prof_kvql8 = resolve_cfg({}, "codec=kvql8\n");
        check_reject_config(ms, prof_kvql8, true, "profile-kvql8-failclosed");
        check(ms, prof_kvql8.reason == "NODATA:unsupported-codec",
              "profile kvql8 unsupported");
        const Config prof_stack = resolve_cfg({}, "codec=stack\n");
        check_reject_config(ms, prof_stack, true, "profile-stack-missing-list");
        check(ms, prof_stack.reason == "NODATA:missing-required",
              "profile stack missing-required");
    }

    // Explicit typed kvql bits=4 receipt matches legacy kvql4.
    {
        const Config typed4 = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=kvql",
                                           "CYBER_LLAMA_SERVER_KV_BITS=4"});
        const Config legacy4 = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=kvql4"});
        check_valid_config(ms, typed4, Codec::Kvql4, true, "typed-kvql-bits4");
        check_valid_config(ms, legacy4, Codec::Kvql4, true, "legacy-kvql4");
        check(ms, typed4.config_sha256 == legacy4.config_sha256,
              "kvql bits=4 digest matches legacy kvql4");
    }

    // Typed unsupported / lossy codecs stay inert lossless. Some composite
    // codecs fail earlier typed validation (e.g. mixed without a stack list is
    // RED:conflict) which is still fail-closed/inert.
    for (const char * name : {"none", "ckv2", "mps", "kvec", "lattice",
                              "dictionary", "pq", "tt", "autoencoder", "mixed"}) {
        const Config cfg = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=" + std::string(name)});
        check_reject_config(ms, cfg, true, std::string("unsupported-") + name);
        if (std::strcmp(name, "mixed") != 0) {
            check(ms, cfg.reason == "NODATA:unsupported-codec",
                  std::string("unsupported reason ") + name);
        } else {
            check(ms, cfg.reason == "RED:conflict", "mixed missing stack conflict");
        }
    }
    {
        const Config kvql6 = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=kvql",
                                          "CYBER_LLAMA_SERVER_KV_BITS=6"});
        check_reject_config(ms, kvql6, true, "kvql-bits6-unsupported");
        check(ms, kvql6.reason == "NODATA:unsupported-codec",
              "kvql6 unsupported reason");
        const Config conflict = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=kvql8",
                                             "CYBER_LLAMA_SERVER_KV_BITS=4"});
        check_reject_config(ms, conflict, true, "kvql8-bits4-conflict");
        check(ms, conflict.reason == "RED:conflict", "kvql8 conflict reason");
        const Config pipeline = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=pipeline"});
        check_reject_config(ms, pipeline, true, "pipeline-missing-stack");
        const Config pipe_stack = resolve_cfg(
            {"CYBER_LLAMA_SERVER_KV_CODEC=pipeline"},
            "",
            {"stack=kvql,shard"});
        // pipeline maps to Codec::Stack via parse_codec_name; valid chain.
        check_valid_config(ms, pipe_stack, Codec::Stack, true, "pipeline-stack");
    }

    // Bounds, conflicts, unsafe, duplicates, injection, secrets.
    const std::vector<std::pair<std::string, std::vector<std::string>>> rejects = {
        {"bits-out-of-range",
         {"CYBER_LLAMA_SERVER_KV_CODEC=shard", "CYBER_LLAMA_SERVER_KV_BITS=13"}},
        {"pinned-off",
         {"CYBER_LLAMA_SERVER_KV_CODEC=shard", "CYBER_LLAMA_SERVER_KV_PINNED=off"}},
        {"zero-budget-no-fallback",
         {"CYBER_LLAMA_SERVER_KV_CODEC=shard", "CYBER_LLAMA_SERVER_KV_ERROR_BUDGET=0",
          "CYBER_LLAMA_SERVER_KV_FALLBACK=off"}},
        {"conflict-qjl",
         {"CYBER_LLAMA_SERVER_KV_CODEC=shard", "CYBER_LLAMA_SERVER_KV_RANK=8",
          "CYBER_LLAMA_SERVER_KV_QJL=off",
          "CYBER_LLAMA_SERVER_KV_QJL_PROJECTIONS=8"}},
        {"dup-codec",
         {"CYBER_LLAMA_SERVER_KV_CODEC=shard", "CYBER_LLAMA_SERVER_KV_CODEC=astr"}},
        {"dup-legacy-typed",
         {"CYBER_LLAMA_KV_CACHE_CODEC=shard", "CYBER_LLAMA_SERVER_KV_CODEC=astr"}},
        {"env-injection-value",
         {"CYBER_LLAMA_SERVER_KV_CODEC=mps;rm -rf /"}},
        {"env-injection-subshell",
         {"CYBER_LLAMA_SERVER_KV_CODEC=$(id)"}},
        {"env-injection-backtick",
         {"CYBER_LLAMA_SERVER_KV_CODEC=`id`"}},
        {"env-injection-newline",
         {"CYBER_LLAMA_SERVER_KV_CODEC=mps\nCODEC=kvql"}},
        {"env-injection-name",
         {"CYBER_LLAMA_SERVER_KV_COD-EC=mps"}},
        {"env-injection-name-empty",
         {"CYBER_LLAMA_SERVER_KV_=mps"}},
        {"env-unknown-option",
         {"CYBER_LLAMA_SERVER_KV_BOGUS=1"}},
        {"env-secret-key",
         {"CYBER_LLAMA_SERVER_KV_API_KEY=Z9RAWMARK9"}},
        {"env-secret-value-sk",
         {"CYBER_LLAMA_SERVER_KV_CODEC=sk-live-Z9RAWMARK9"}},
        {"env-secret-value-ghp",
         {"CYBER_LLAMA_SERVER_KV_CODEC=ghp_Z9RAWMARK9"}},
        {"env-secret-value-password",
         {"CYBER_LLAMA_SERVER_KV_CODEC=password=Z9RAWMARK9"}},
        {"secret-request",
         {"plain=x"}},
        {"unsafe-profile-pinned",
         {}},
    };
    for (const auto & tc : rejects) {
        if (tc.first == "secret-request") {
            const Config cfg = resolve_cfg({}, "", {"api_key=Z9RAWMARK9"});
            check_reject_config(ms, cfg, true, tc.first);
            continue;
        }
        if (tc.first == "unsafe-profile-pinned") {
            const Config cfg = resolve_cfg({}, "codec=shard\npinned=off\n");
            check_reject_config(ms, cfg, true, tc.first);
            check(ms, cfg.reason == "RED:unsafe-config", "profile pinned reason");
            continue;
        }
        const Config cfg = resolve_cfg(tc.second);
        check_reject_config(ms, cfg, true, tc.first);
    }

    // Malformed / malformed legacy env presence flags (R350 definite small fix:
    // present-but-rejected legacy variable must report requested=true).
    {
        const Config noeq = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC"});
        check_reject_config(ms, noeq, true, "legacy-no-eq");
        const Config big = resolve_cfg(
            {"CYBER_LLAMA_KV_CACHE_CODEC=" + std::string(300, 'a')});
        check_reject_config(ms, big, true, "legacy-oversized");
        const Config secret = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=sk-live-Z9RAWMARK9"});
        check_reject_config(ms, secret, true, "legacy-secret");
        check(ms, secret.reason == "RED:secret-detected", "legacy secret reason");
        const Config empty_legacy = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC="});
        check_valid_config(ms, empty_legacy, Codec::Lossless, false, "legacy-empty");
        const Config unknown = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=not-a-codec"});
        check_reject_config(ms, unknown, true, "legacy-unknown");
        check(ms, unknown.reason == "NODATA:unknown-kv-cache-codec",
              "legacy unknown typed reason");
    }

    // Bounded input ceilings.
    {
        const Config over_value = resolve_cfg(
            {"CYBER_LLAMA_SERVER_KV_CODEC=" + std::string(300, 'a')});
        check_reject_config(ms, over_value, true, "env-value-over-256");
        check(ms, over_value.reason == "RED:over-budget", "env-value over-budget");

        const Config over_entry = resolve_cfg(
            {"CYBER_LLAMA_SERVER_KV_PINNED=" + std::string(1100, 'x')});
        check_reject_config(ms, over_entry, true, "env-entry-over-1024");
        check(ms, over_entry.reason == "RED:over-budget", "env-entry over-budget");

        const std::string huge_profile(skv::kMaxConfigTextBytes + 1u, 'x');
        const Config over_profile =
            resolve_cfg({"CYBER_LLAMA_SERVER_KV_PROFILE=" + huge_profile});
        check_reject_config(ms, over_profile, true, "profile-env-over-64k");
        check(ms, over_profile.reason == "RED:over-budget", "profile over-budget");

        const Config over_profile_arg = resolve_cfg({}, huge_profile);
        check_reject_config(ms, over_profile_arg, true, "profile-arg-over-64k");
        check(ms, over_profile_arg.reason == "RED:over-budget",
              "profile arg over-budget");

        std::vector<std::string> many_env;
        for (int i = 0; i < 65; ++i) {
            many_env.push_back("CYBER_LLAMA_SERVER_KV_PINNED=true");
        }
        const Config over_env_count = resolve_cfg(many_env);
        check_reject_config(ms, over_env_count, true, "env-count-65");
        check(ms, over_env_count.reason == "RED:over-budget", "env-count over-budget");

        std::vector<std::string> many_req;
        for (int i = 0; i < 65; ++i) {
            many_req.push_back("pinned=true");
        }
        const Config over_req_count = resolve_cfg({}, "", many_req);
        check_reject_config(ms, over_req_count, true, "request-count-65");
        check(ms, over_req_count.reason == "RED:over-budget",
              "request-count over-budget");

        // Profile duplicates fail closed typed before any 64-entry count cap
        // can be reached (distinct known keys are < 64 and unknown keys fail
        // earlier with NODATA:unknown-option).
        std::string many_profile_json = "{";
        for (int i = 0; i < 65; ++i) {
            if (i != 0) many_profile_json += ",";
            many_profile_json += "\"pinned\":true";
        }
        many_profile_json += "}";
        const Config dup_profile_json = resolve_cfg({}, many_profile_json);
        check_reject_config(ms, dup_profile_json, true, "json-profile-duplicate-65");
        check(ms, dup_profile_json.reason == "RED:duplicate-option",
              "json profile duplicate rejection");
        std::string many_profile_lines;
        for (int i = 0; i < 65; ++i) {
            many_profile_lines += "pinned=true\n";
        }
        const Config dup_profile_lines = resolve_cfg({}, many_profile_lines);
        check_reject_config(ms, dup_profile_lines, true, "line-profile-duplicate-65");
        check(ms, dup_profile_lines.reason == "RED:duplicate-option",
              "line profile duplicate rejection");

        const Config truncated = resolve_cfg({}, "", {}, true);
        check_reject_config(ms, truncated, false, "envp-truncated-flag");
        check(ms, truncated.reason == "RED:over-budget", "envp truncated over-budget");

        // Comment-only profile resolves default inert lossless receipt.
        const Config comment = resolve_cfg({}, "# only comments\n\n  \n");
        check_valid_config(ms, comment, Codec::Lossless, false, "profile-comments-only");
        check(ms, comment.applied_sources == "default", "comment profile sources default");
        const Config empty_profile_env =
            resolve_cfg({"CYBER_LLAMA_SERVER_KV_PROFILE="});
        check_valid_config(ms, empty_profile_env, Codec::Lossless, false,
                           "profile-env-empty");
    }

    // Raw options API (R257) edge inputs: NaN/Inf/negative salience/too many.
    {
        skv::RawKvOptions raw;
        raw.codec = "astr";
        raw.error_budget = std::numeric_limits<double>::quiet_NaN();
        const skv::KvOptionsResult nanres = skv::resolve_kv_options(nullptr, nullptr, &raw);
        check_options_result(ms, nanres, "raw-nan-budget");
        check(ms, !nanres.ok() && nanres.status == skv::StatusCode::NonFinite,
              "raw nan budget nonfinite");
        raw.error_budget = std::numeric_limits<double>::infinity();
        const skv::KvOptionsResult infres = skv::resolve_kv_options(nullptr, nullptr, &raw);
        check_options_result(ms, infres, "raw-inf-budget");
        check(ms, !infres.ok() && infres.status == skv::StatusCode::NonFinite,
              "raw inf budget nonfinite");
        raw.error_budget = 0.05;
        raw.salience = std::vector<float>{1.0f, -2.0f};
        const skv::KvOptionsResult negres = skv::resolve_kv_options(nullptr, nullptr, &raw);
        check_options_result(ms, negres, "raw-negative-salience");
        check(ms, !negres.ok() && negres.status == skv::StatusCode::OutOfRange,
              "raw negative salience out of range");
        raw.salience = std::vector<float>(static_cast<size_t>(skv::kMaxSalienceEntries) + 1u, 1.0f);
        const skv::KvOptionsResult bigsal = skv::resolve_kv_options(nullptr, nullptr, &raw);
        check_options_result(ms, bigsal, "raw-too-many-salience");
        check(ms, !bigsal.ok() && bigsal.status == skv::StatusCode::OverBudget,
              "raw too many salience over budget");
    }
}

// ---------------------------------------------------------------------------
// 4. Deterministic generated typed options fuzz
// ---------------------------------------------------------------------------

std::string json_escape_for_gen(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (char raw : in) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u || c >= 0x7fu) {
                    out += 'x';
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

struct GenOptionSet {
    std::vector<std::string> codec_names;
    std::vector<std::string> keys;
    std::vector<std::string> values;
    std::vector<std::string> env_suffixes;
};

const GenOptionSet & option_pool() {
    static const GenOptionSet pool = {
        codec_name_pool(),
        {"codec", "bits", "rank", "block", "block_size", "qjl", "use_qjl",
         "qjl_projections", "qjl_m", "error_budget", "max_relative_error",
         "max_rel_error", "fallback", "pinned", "protect_pinned", "salience",
         "salience_weights", "min_compression_ratio", "min_tokens", "min_dim",
         "rank_adaptive", "stack", "bogus", "api_key", "password", "secret",
         "quiet_hours_policy"},
        {"lossless", "kvql8", "kvql4", "kvql", "shard", "astr", "stack",
         "pipeline", "rotentropy", "kv-rot-entropy", "kvre", "mixedprec",
         "kv-mixed-precision", "kvmp", "none", "ckv2", "mps", "kvec",
         "lattice", "dictionary", "pq", "tt", "autoencoder", "mixed",
         "bogus", "", "0", "1", "2", "4", "6", "8", "12", "16", "24", "32",
         "64", "128", "256", "4096", "8192", "-1", "+4", "1.05", "0.05",
         "0.0", "0.3", "nan", "inf", "1e309", "abc", "true", "false", "on",
         "off", "yes", "no", "1,2", "[1,2]", "[]", "mps,kvec", "shard,astr",
         "lossless", "mps,lossless", "sk-Z9RAWMARK9", "ghp_Z9RAWMARK9",
         "password=Z9RAWMARK9", "mps;rm -rf /", "$(id)", "`id`",
         "line\nbreak", "has space", "x=y", "a|b"},
        {"CODEC", "BITS", "RANK", "BLOCK", "BLOCK_SIZE", "QJL", "USE_QJL",
         "QJL_PROJECTIONS", "QJL_M", "ERROR_BUDGET", "MAX_REL_ERROR",
         "FALLBACK", "PINNED", "PROTECT_PINNED", "SALIENCE",
         "MIN_COMPRESSION_RATIO", "MIN_TOKENS", "MIN_DIM", "RANK_ADAPTIVE",
         "STACK", "BOGUS", "API_KEY", "SECRET", "TOKEN", "COD-EC", "",
         "CODEC "},
    };
    return pool;
}

struct GenCase {
    std::vector<std::string> env;
    std::string profile;
    std::vector<std::string> request;
};

GenCase gen_option_case(Rng & rng) {
    const GenOptionSet & pool = option_pool();
    GenCase c;
    const int env_mode = static_cast<int>(rng.pick(5u));
    if (env_mode == 1) {
        const std::string & val = pool.values[rng.pick(pool.values.size())];
        c.env.push_back("CYBER_LLAMA_KV_CACHE_CODEC=" + val);
    } else if (env_mode == 2) {
        c.env.push_back("CYBER_LLAMA_KV_CACHE_CODEC");
    } else if (env_mode == 3) {
        c.env.push_back("CYBER_LLAMA_KV_CACHE_CODEC=" +
                        std::string(static_cast<size_t>(257u + rng.pick(64u)), 'a'));
    }
    const size_t n_env = rng.pick(5u);
    for (size_t i = 0; i < n_env; ++i) {
        const std::string & suffix = pool.env_suffixes[rng.pick(pool.env_suffixes.size())];
        std::string val = pool.values[rng.pick(pool.values.size())];
        if (rng.pick(17u) == 0u) {
            val = std::string(static_cast<size_t>(300u + rng.pick(800u)), 'v');
        } else if (rng.pick(23u) == 0u) {
            val = "sk-live-Z9RAWMARK9";
        }
        if (suffix == "PROFILE" && rng.pick(3u) == 0u) {
            val.clear();
        }
        c.env.push_back("CYBER_LLAMA_SERVER_KV_" + suffix + "=" + val);
    }
    if (rng.pick(4u) == 0u) {
        c.env.push_back("OPENAI_API_KEY=sk-Z9RAWMARK9");
    }
    if (rng.pick(5u) == 0u) {
        c.env.push_back("PATH=/usr/bin");
    }

    const int profile_mode = static_cast<int>(rng.pick(5u));
    if (profile_mode == 1) {
        const size_t n_lines = 1u + rng.pick(4u);
        for (size_t i = 0; i < n_lines; ++i) {
            if (rng.pick(6u) == 0u) {
                c.profile += "# comment " + std::to_string(i) + "\n";
                continue;
            }
            const std::string & key = pool.keys[rng.pick(pool.keys.size())];
            const std::string & val = pool.values[rng.pick(pool.values.size())];
            const char sep = (rng.pick(3u) == 0u) ? ':' : '=';
            std::string line = key + " " + std::string(1, sep) + " " + val;
            if (rng.pick(11u) == 0u) line = key + " " + val; // malformed
            if (rng.pick(19u) == 0u) line += " # trailing";
            c.profile += line + "\n";
        }
    } else if (profile_mode == 2) {
        const size_t n_keys = 1u + rng.pick(3u);
        c.profile = "{";
        for (size_t i = 0; i < n_keys; ++i) {
            if (i != 0) c.profile += ",";
            const std::string & key = pool.keys[rng.pick(pool.keys.size())];
            const std::string & val = pool.values[rng.pick(pool.values.size())];
            c.profile += "\"" + json_escape_for_gen(key) + "\":";
            const int vm = static_cast<int>(rng.pick(6u));
            if (vm <= 1) {
                c.profile += "\"" + json_escape_for_gen(val) + "\"";
            } else if (vm == 2) {
                c.profile += val; // raw scalar / malformed variant
            } else if (vm == 3) {
                c.profile += "[" + json_escape_for_gen(val) + "]";
            } else if (vm == 4) {
                c.profile += "true";
            } else {
                c.profile += "null";
            }
        }
        if (rng.pick(13u) == 0u) c.profile += ","; // malformed trailing comma
        c.profile += "}";
    } else if (profile_mode == 3) {
        c.profile = pool.keys[rng.pick(pool.keys.size())] + " " +
                    pool.values[rng.pick(pool.values.size())]; // malformed line
    }

    const size_t n_req = rng.pick(5u);
    for (size_t i = 0; i < n_req; ++i) {
        std::string token;
        if (rng.pick(2u) == 0u) token += "--";
        const std::string & key = pool.keys[rng.pick(pool.keys.size())];
        const std::string & val = pool.values[rng.pick(pool.values.size())];
        if (rng.pick(13u) == 0u) {
            token += key; // missing '='
        } else {
            token += key + "=" + val;
        }
        c.request.push_back(token);
    }
    return c;
}

bool case_has_source(const GenCase & c) {
    for (const std::string & e : c.env) {
        if (starts_with(e, "CYBER_LLAMA_SERVER_KV_")) return true;
        if (starts_with(e, "CYBER_LLAMA_KV_CACHE_CODEC")) {
            const size_t eq = e.find('=');
            if (eq == std::string::npos) return true;
            if (eq + 1 < e.size()) return true;
        }
    }
    if (!c.profile.empty()) return true;
    if (!c.request.empty()) return true;
    return false;
}

void run_generated_option_fuzz(ModStats & ms, Rng & rng, uint64_t iterations,
                               bool collect_trace) {
    const GenOptionSet & pool = option_pool();
    for (uint64_t it = 0; it < iterations; ++it) {
        if (deadline_exceeded()) break;
        ++g_option_cases;
        const GenCase c = gen_option_case(rng);
        const Config cfg = resolve_cfg(c.env, c.profile, c.request);
        const bool expected_source = case_has_source(c);

        if (cfg.valid) {
            check(ms, cfg.codec == Codec::Lossless || cfg.codec == Codec::Kvql8 ||
                          cfg.codec == Codec::Kvql4 || cfg.codec == Codec::Shard ||
                          cfg.codec == Codec::Astr || cfg.codec == Codec::Stack,
                  "fuzz valid codec mapped");
            check(ms, cfg.reason == "OK" && cfg.status == "OK" && cfg.status_code == 0,
                  "fuzz valid status");
            check(ms, cfg.receipt_valid, "fuzz valid receipt flag");
            check(ms, starts_with(cfg.config_canonical, "schema=server_kv_options_v1\n"),
                  "fuzz valid canonical schema");
            check(ms, is_hex_sha(cfg.config_sha256) &&
                          cfg.config_sha256 == skv::sha256_hex(cfg.config_canonical),
                  "fuzz valid sha");
            check(ms, cfg.typed_codec == expected_typed_codec(cfg.codec),
                  "fuzz valid typed_codec");
            check(ms, is_enabled(cfg) ==
                          (cfg.requested && cfg.codec != Codec::Lossless),
                  "fuzz valid enabled");
            const std::string fields = config_log_fields(cfg);
            check(ms, !contains_marker(fields) &&
                          !contains_marker(cfg.config_canonical),
                  "fuzz valid no marker");
            // Exercise the wrapper on every generated valid config.
            const std::vector<uint8_t> raw = pattern_bytes(64, static_cast<uint8_t>(it));
            std::vector<uint8_t> out;
            std::string reason;
            const bool enc = encode(raw, out, &reason, cfg);
            check(ms, enc && reason == "OK", "fuzz valid encode");
            if (enc) {
                std::vector<uint8_t> back;
                const bool dec = decode(out, back, &reason, cfg);
                check(ms, dec && reason == "OK" && back == raw,
                      "fuzz valid decode roundtrip");
                ++g_roundtrips;
            }
            if (collect_trace) {
                append_trace("V|" + cfg.config_sha256 + "|" +
                             std::to_string(cfg.requested ? 1 : 0));
            }
        } else {
            check(ms, !cfg.valid && cfg.codec == Codec::Lossless &&
                          !is_enabled(cfg) && !cfg.receipt_valid &&
                          cfg.config_canonical.empty() && cfg.config_sha256.empty(),
                  "fuzz reject fail-closed fields");
            check(ms, typed_reason(cfg.reason), "fuzz reject typed reason");
            check(ms, cfg.status == cfg.reason && cfg.status_code < 0,
                  "fuzz reject status fields");
            check(ms, cfg.requested == expected_source,
                  "fuzz reject requested=" + std::to_string(cfg.requested ? 1 : 0) +
                      " expected=" + std::to_string(expected_source ? 1 : 0));
            const std::string fields = config_log_fields(cfg);
            check(ms, !contains_marker(fields), "fuzz reject no marker");
            std::vector<uint8_t> out = {1, 2, 3};
            std::string reason = "sentinel";
            check(ms, !encode(std::vector<uint8_t>{1, 2}, out, &reason, cfg) &&
                          out.empty() && typed_reason(reason),
                  "fuzz reject encode fails closed");
            if (collect_trace) {
                append_trace("R|" + cfg.reason);
            }
        }

        // Parallel direct R257 parser/resolver fuzz (same generated inputs).
        const skv::ParseResult env_parsed =
            skv::parse_env_options([&]() {
                std::vector<std::pair<std::string, std::string>> pairs;
                for (const std::string & e : c.env) {
                    const size_t eq = e.find('=');
                    if (eq == std::string::npos) {
                        pairs.emplace_back(e, std::string());
                    } else {
                        pairs.emplace_back(e.substr(0, eq), e.substr(eq + 1));
                    }
                }
                return pairs;
            }());
        check_parse_result(ms, env_parsed, "fuzz-parse-env");
        const skv::ParseResult prof_parsed = skv::parse_structured_config(c.profile);
        check_parse_result(ms, prof_parsed, "fuzz-parse-profile");
        const skv::ParseResult req_parsed = skv::parse_typed_options(c.request);
        check_parse_result(ms, req_parsed, "fuzz-parse-request");
        const skv::KvOptionsResult resolved =
            skv::parse_and_resolve(c.profile,
                                   [&]() {
                                       std::vector<std::pair<std::string, std::string>> pairs;
                                       for (const std::string & e : c.env) {
                                           const size_t eq = e.find('=');
                                           if (eq == std::string::npos) {
                                               pairs.emplace_back(e, std::string());
                                           } else {
                                               pairs.emplace_back(e.substr(0, eq),
                                                                  e.substr(eq + 1));
                                           }
                                       }
                                       return pairs;
                                   }(),
                                   c.request);
        check_options_result(ms, resolved, "fuzz-resolve");
        if (!resolved.ok()) {
            check(ms, !contains_marker(resolved.reason), "fuzz resolve no marker");
        }
        if (collect_trace) {
            append_trace(std::string("S|") +
                         (resolved.ok() ? resolved.sha256 : resolved.reason) + "|" +
                         (env_parsed.ok() ? "1" : env_parsed.reason) + "|" +
                         (prof_parsed.ok() ? "1" : prof_parsed.reason) + "|" +
                         (req_parsed.ok() ? "1" : req_parsed.reason));
        }
        if (rng.pick(29u) == 0u) {
            // Occasionally run both pools with different keys to keep coverage.
            const std::string & key = pool.keys[rng.pick(pool.keys.size())];
            const std::string & val = pool.values[rng.pick(pool.values.size())];
            const skv::KvOptionsResult one =
                skv::parse_and_resolve("", {{std::string("CYBER_LLAMA_SERVER_KV_") + key, val}},
                                       {});
            check_options_result(ms, one, "fuzz-single-env");
        }
    }
}

void test_generated_option_fuzz() {
    ModStats & ms = mod("generated_option_fuzz");
    Rng rng(g_seed ^ 0x4F505446555A5A31ULL);
    run_generated_option_fuzz(ms, rng, g_option_budget, true);
}

// ---------------------------------------------------------------------------
// 5. Wrapper/header/guard/checksum/SHA/truncation mutations
// ---------------------------------------------------------------------------

struct ProbeResult {
    bool ok = false;
    bool out_cleared = false;
    std::vector<uint8_t> out;
    std::string reason;
};

ProbeResult decode_probe(const std::vector<uint8_t> & in, bool allow_raw = false) {
    ProbeResult r;
    std::vector<uint8_t> out = {0xAA, 0xBB, 0xCC};
    std::string reason = "sentinel";
    r.ok = decode_allow_raw(in, out, allow_raw, &reason);
    r.out_cleared = out.empty();
    r.out = out;
    r.reason = reason;
    return r;
}

void expect_decode_reject(ModStats & ms, const std::vector<uint8_t> & in,
                          const std::string & ctx) {
    ++g_mutations;
    ++ms.cases;
    const ProbeResult r = decode_probe(in, false);
    if (check(ms, !r.ok, ctx + ": accepted malformed")) {
        check(ms, typed_reason(r.reason), ctx + ": untyped reason='" + r.reason + "'");
        check(ms, r.out_cleared, ctx + ": output not cleared");
    }
}

struct WireLayout {
    size_t codec_len = 0;
    size_t config_len = 0;
    size_t meta_len = 0;
    size_t codec_off = 0;
    size_t config_off = 0;
    size_t meta_off = 0;
    size_t payload_off = 0;
    size_t payload_len = 0;
    size_t total = 0;
};

WireLayout wire_layout(const std::vector<uint8_t> & stored) {
    WireLayout l;
    l.total = stored.size();
    if (stored.size() < kPrefixBytes + kvguard::kEnvelopeHeaderBytes) return l;
    const uint8_t * env = stored.data() + kPrefixBytes;
    l.codec_len = rd32le(env + 8);
    l.config_len = rd32le(env + 12);
    l.meta_len = rd32le(env + 16);
    l.payload_len = static_cast<size_t>(rd64le(env + 32));
    l.codec_off = kPrefixBytes + kvguard::kEnvelopeHeaderBytes;
    l.config_off = l.codec_off + l.codec_len;
    l.meta_off = l.config_off + l.config_len;
    l.payload_off = l.meta_off + l.meta_len;
    return l;
}

void test_wire_mutations() {
    ModStats & ms = mod("wire_mutations");
    struct Fixture { Codec codec; const char * name; };
    const std::vector<Fixture> fixtures = {
        {Codec::Kvql8, "kvql8"},
        {Codec::Kvql4, "kvql4"},
        {Codec::Shard, "shard"},
        {Codec::Astr, "astr"},
        {Codec::Stack, "stack"},
    };

    for (size_t fi = 0; fi < fixtures.size(); ++fi) {
        const Fixture & fx = fixtures[fi];
        const std::vector<uint8_t> raw = pattern_bytes(4096u + fi * 37u,
                                                       static_cast<uint8_t>(fi + 3));
        std::vector<uint8_t> stored;
        std::string reason;
        if (!check(ms, encode_with_codec(fx.codec, raw, stored, &reason) &&
                           reason == "OK",
                   std::string("fixture encode ") + fx.name)) {
            continue;
        }
        const WireLayout lay = wire_layout(stored);
        check(ms, lay.payload_off + lay.payload_len == stored.size(),
              std::string(fx.name) + ": layout consistent");
        check(ms, lay.payload_len > 0 && lay.codec_len > 0 && lay.config_len > 0,
              std::string(fx.name) + ": sections non-empty");
        const ProbeResult base = decode_probe(stored);
        check(ms, base.ok && base.out == raw && base.reason == "OK",
              std::string(fx.name) + ": baseline decode");

        // Per-block selected transform tag should be nonzero for this
        // compressible fixture so inner KVEN integrity is exercised.
        if (lay.payload_len >= 1) {
            check(ms, stored[lay.payload_off] >= 1u && stored[lay.payload_off] <= 4u,
                  std::string(fx.name) + ": fixture payload tag nonzero");
        }

        // Prefix magic byte mutations (unsealed).
        for (size_t off = 0; off < kPrefixBytes; ++off) {
            for (uint8_t mask : {uint8_t(0x01), uint8_t(0x80)}) {
                if (deadline_exceeded()) break;
                std::vector<uint8_t> bad = stored;
                bad[off] ^= mask;
                expect_decode_reject(ms, bad,
                                     std::string(fx.name) + " prefix@" +
                                         std::to_string(off));
            }
        }

        // Every envelope header byte mutation (magic/version/flags/lengths/
        // guard owner/session/nonce/rights/checksum/SHA/reserved).
        for (size_t off = 0; off < kvguard::kEnvelopeHeaderBytes; ++off) {
            if (deadline_exceeded()) break;
            std::vector<uint8_t> bad = stored;
            bad[kPrefixBytes + off] ^= 0x5A;
            expect_decode_reject(ms, bad,
                                 std::string(fx.name) + " header@" +
                                     std::to_string(off));
        }

        // Codec id/config/block-table section byte mutations.
        std::vector<size_t> sections;
        for (size_t off = lay.codec_off; off < lay.codec_off + lay.codec_len; ++off)
            sections.push_back(off);
        for (size_t off = lay.config_off; off < lay.config_off + lay.config_len; ++off)
            sections.push_back(off);
        const size_t meta_first_block =
            std::min<size_t>(lay.meta_len, kvguard::kBlockMetaBytes);
        for (size_t off = lay.meta_off; off < lay.meta_off + meta_first_block; ++off)
            sections.push_back(off);
        // Sample payload bytes (first/last/middle/chunk boundary-ish).
        std::vector<size_t> payload_offs;
        payload_offs.push_back(lay.payload_off);
        if (lay.payload_len > 0) {
            payload_offs.push_back(lay.payload_off + lay.payload_len - 1u);
            payload_offs.push_back(lay.payload_off + lay.payload_len / 2u);
            payload_offs.push_back(lay.payload_off +
                                   std::min<size_t>(16u, lay.payload_len - 1u));
            payload_offs.push_back(lay.payload_off +
                                   std::min<size_t>(255u, lay.payload_len - 1u));
        }
        for (size_t off : sections) {
            if (deadline_exceeded()) break;
            std::vector<uint8_t> bad = stored;
            bad[off] ^= 0xFF;
            expect_decode_reject(ms, bad,
                                 std::string(fx.name) + " section@" +
                                     std::to_string(off));
        }
        for (size_t off : payload_offs) {
            if (deadline_exceeded()) break;
            std::vector<uint8_t> bad = stored;
            bad[off] ^= 0xFF;
            expect_decode_reject(ms, bad,
                                 std::string(fx.name) + " payload@" +
                                     std::to_string(off));
        }

        // Dense header/truncation sweep plus boundary fractions.
        std::vector<size_t> truncs;
        const size_t dense = std::min<size_t>(stored.size(), 160u);
        for (size_t n = 0; n < dense; ++n) truncs.push_back(n);
        const size_t boundaries[] = {
            kPrefixBytes, kPrefixBytes + kvguard::kEnvelopeHeaderBytes,
            lay.codec_off + lay.codec_len, lay.config_off + lay.config_len,
            lay.meta_off + lay.meta_len, lay.payload_off,
            stored.size() / 4u, stored.size() / 2u, (stored.size() * 3u) / 4u,
            stored.size() > 1u ? stored.size() - 1u : 0u,
            stored.size() > 2u ? stored.size() - 2u : 0u,
            stored.size() > 8u ? stored.size() - 8u : 0u,
            stored.size() > 13u ? stored.size() - 13u : 0u,
        };
        for (size_t b : boundaries) {
            if (b < stored.size()) truncs.push_back(b);
        }
        std::sort(truncs.begin(), truncs.end());
        truncs.erase(std::unique(truncs.begin(), truncs.end()), truncs.end());
        for (size_t n : truncs) {
            if (deadline_exceeded()) break;
            std::vector<uint8_t> bad(stored.begin(),
                                     stored.begin() + static_cast<long>(n));
            expect_decode_reject(ms, bad,
                                 std::string(fx.name) + " truncate@" +
                                     std::to_string(n));
        }

        // Trailing bytes and leading junk.
        for (size_t extra : {size_t(1), size_t(2), size_t(4), size_t(8), size_t(64)}) {
            for (uint8_t fill : {uint8_t(0x00), uint8_t(0xFF), uint8_t(0x7A)}) {
                if (deadline_exceeded()) break;
                std::vector<uint8_t> bad = stored;
                bad.insert(bad.end(), extra, fill);
                expect_decode_reject(ms, bad,
                                     std::string(fx.name) + " trailing+" +
                                         std::to_string(extra));
            }
        }
        for (size_t extra : {size_t(1), size_t(4), size_t(8)}) {
            std::vector<uint8_t> bad(extra, 0xA5);
            bad.insert(bad.end(), stored.begin(), stored.end());
            expect_decode_reject(ms, bad,
                                 std::string(fx.name) + " prepend+" +
                                     std::to_string(extra));
        }

        // Seeded random same-buffer mutations (bounded by --max-mutations).
        {
            Rng mrng(g_seed ^ 0x4D555441ULL ^ (static_cast<uint64_t>(fi) << 16));
            const uint64_t per_wire =
                std::max<uint64_t>(1u, g_mutation_budget / fixtures.size());
            for (uint64_t mi = 0; mi < per_wire; ++mi) {
                if (deadline_exceeded()) break;
                const int kind = static_cast<int>(mrng.pick(5u));
                std::vector<uint8_t> bad = stored;
                if (kind == 0 && !bad.empty()) {
                    bad[mrng.pick(bad.size())] ^=
                        static_cast<uint8_t>(1u + mrng.pick(255u));
                } else if (kind == 1 && !bad.empty()) {
                    const size_t pos = mrng.pick(bad.size());
                    bad[pos] = static_cast<uint8_t>(~bad[pos]);
                } else if (kind == 2 && bad.size() > 1u) {
                    bad.resize(mrng.pick(bad.size()));
                } else if (kind == 3) {
                    const size_t extra = 1u + mrng.pick(24u);
                    for (size_t j = 0; j < extra; ++j) {
                        bad.push_back(static_cast<uint8_t>(mrng.next() & 0xffu));
                    }
                } else {
                    const size_t extra = 1u + mrng.pick(16u);
                    std::vector<uint8_t> prefix(extra);
                    for (uint8_t & b : prefix) b = static_cast<uint8_t>(mrng.next() & 0xffu);
                    prefix.insert(prefix.end(), bad.begin(), bad.end());
                    bad.swap(prefix);
                }
                expect_decode_reject(ms, bad,
                                     std::string(fx.name) + " random-mut#" +
                                         std::to_string(mi));
            }
        }

        // Named checksum/SHA/guard-field tamper assertions (specific reasons).
        {
            std::vector<uint8_t> bad = stored;
            bad[kPrefixBytes + 80] ^= 0x01; // FNV checksum field
            const ProbeResult r = decode_probe(bad);
            check(ms, !r.ok && r.out_cleared && r.reason == "RED:checksum-mismatch",
                  std::string(fx.name) + ": checksum-mismatch named");

            bad = stored;
            bad[kPrefixBytes + 88] ^= 0x01; // SHA field
            const ProbeResult rsha = decode_probe(bad);
            check(ms, !rsha.ok && rsha.out_cleared && rsha.reason == "RED:sha-mismatch",
                  std::string(fx.name) + ": sha-mismatch named");
        }

        // Resealed semantic mutations (valid checksum+SHA over mutated bytes).
        auto resealed_check = [&](std::vector<uint8_t> env_bytes,
                                  const std::string & ctx) {
            if (env_bytes.size() < kvguard::kEnvelopeHeaderBytes) return;
            if (!kvguard::reseal_envelope(env_bytes)) {
                expect_decode_reject(ms, env_bytes, ctx + " unsealable");
                return;
            }
            ++g_resealed;
            std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
            wrapped.insert(wrapped.end(), env_bytes.begin(), env_bytes.end());
            expect_decode_reject(ms, wrapped, ctx);
        };

        // Header semantic fields (all fixed-size, resealable).
        const size_t env_hdr_fields[] = {
            0, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 120};
        for (size_t off : env_hdr_fields) {
            if (deadline_exceeded()) break;
            std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
            // Mutate one byte in the field; some length fields will reject
            // structure, semantic fields will reject in guard/wrapper.
            env[off] ^= 0x01;
            std::vector<uint8_t> wrapped;
            if (kvguard::reseal_envelope(env)) {
                ++g_resealed;
                wrapped.assign(kPrefix, kPrefix + kPrefixBytes);
                wrapped.insert(wrapped.end(), env.begin(), env.end());
                // Nonce (64) is allowed to vary (replay/duplicate disabled);
                // checksum (80) and SHA (88) fields are recomputed by reseal.
                if (off == 64u || off == 80u || off == 88u) {
                    const ProbeResult r = decode_probe(wrapped);
                    check(ms, r.ok && r.reason == "OK" && r.out == raw,
                          std::string(fx.name) + " reseal-header@" +
                              std::to_string(off) + " valid envelope");
                } else {
                    expect_decode_reject(ms, wrapped,
                                         std::string(fx.name) + " reseal-header@" +
                                             std::to_string(off));
                }
            } else {
                wrapped.assign(kPrefix, kPrefix + kPrefixBytes);
                wrapped.insert(wrapped.end(), env.begin(), env.end());
                expect_decode_reject(ms, wrapped,
                                     std::string(fx.name) + " reseal-header-unsealable@" +
                                         std::to_string(off));
            }
        }

        // Resealed config mutation (still canonical but wrong for codec).
        {
            std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
            const size_t cfg_rel = lay.config_off - kPrefixBytes;
            if (lay.config_len > 0) {
                env[cfg_rel] = static_cast<uint8_t>(env[cfg_rel] == '9' ? '8' : '9');
                resealed_check(std::move(env), std::string(fx.name) + " reseal-config");
            }
        }

        // Resealed payload mutations: inner codec integrity / tag checks must
        // still fail closed (fixtures selected nonzero tag).
        {
            std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
            const size_t pay_rel = lay.payload_off - kPrefixBytes;
            if (lay.payload_len >= 1) {
                env[pay_rel] = 0xFFu; // invalid tag
                resealed_check(env, std::string(fx.name) + " reseal-payload-tag");
            }
            if (lay.payload_len >= 2) {
                env[pay_rel + lay.payload_len - 1u] ^= 0xFFu;
                resealed_check(env, std::string(fx.name) + " reseal-payload-tail");
            }
        }

        // Resealed block-table field mutations (first block meta 24 bytes).
        {
            const size_t meta_rel = lay.meta_off - kPrefixBytes;
            // reserved field nonzero
            {
                std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
                wr32le(env.data() + meta_rel + 12, 1u);
                resealed_check(std::move(env), std::string(fx.name) + " reseal-meta-reserved");
            }
            // relative error NaN bits
            {
                std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
                wr64le(env.data() + meta_rel + 16, 0x7ff8000000000000ULL);
                resealed_check(std::move(env), std::string(fx.name) + " reseal-meta-errnan");
            }
            // relative error above limit
            {
                std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
                uint64_t bits = 0;
                const double v = 0.25;
                std::memcpy(&bits, &v, sizeof(bits));
                wr64le(env.data() + meta_rel + 16, bits);
                resealed_check(std::move(env), std::string(fx.name) + " reseal-meta-errhi");
            }
            // raw_len zero
            {
                std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
                wr32le(env.data() + meta_rel, 0u);
                resealed_check(std::move(env), std::string(fx.name) + " reseal-meta-raw0");
            }
            // dim mismatch
            {
                std::vector<uint8_t> env(stored.begin() + kPrefixBytes, stored.end());
                wr32le(env.data() + meta_rel + 8, 2u);
                resealed_check(std::move(env), std::string(fx.name) + " reseal-meta-dim");
            }
        }
    }

    // Raw huge 1 MiB wrapper: sparse integrity and truncation checks. Reuse
    // the 1 MiB Stack envelope built in the payload matrix when available.
    {
        std::vector<uint8_t> raw1m;
        std::vector<uint8_t> stored;
        if (g_big_stack_valid) {
            raw1m = g_big_stack_raw;
            stored = g_big_stack_stored;
        } else {
            raw1m = gen_payload(1048576u, 0, g_seed ^ 0x1A2B3CULL);
            std::string reason;
            if (!check(ms, encode_with_codec(Codec::Stack, raw1m, stored, &reason) &&
                               reason == "OK",
                       "1MiB stack encode")) {
                raw1m.clear();
            }
        }
        if (!raw1m.empty()) {
            const ProbeResult ok = decode_probe(stored);
            check(ms, ok.ok && ok.out == raw1m && ok.reason == "OK",
                  "1MiB stack decode roundtrip");
            std::vector<uint8_t> bad = stored;
            bad[kPrefixBytes + 88] ^= 0x80;
            expect_decode_reject(ms, bad, "1MiB sha tamper");
            bad = stored;
            bad[stored.size() / 2u] ^= 0x01;
            expect_decode_reject(ms, bad, "1MiB payload tamper");
            bad.assign(stored.begin(), stored.end() - 1);
            expect_decode_reject(ms, bad, "1MiB truncate -1");
            bad = stored;
            bad.push_back(0x00);
            expect_decode_reject(ms, bad, "1MiB trailing+1");
        }
    }

    // Garbage / zero-length / short-prefix inputs (codec-independent).
    {
        std::vector<uint8_t> out = {1, 2};
        std::string reason;
        check(ms, !decode_allow_raw(std::vector<uint8_t>{}, out, false, &reason) &&
                      out.empty() && reason == "RED:truncated",
              "strict empty decode rejects truncated");
        out = {1, 2};
        check(ms, decode_allow_raw(std::vector<uint8_t>{}, out, true, &reason) &&
                      out.empty() && reason == "OK",
              "permissive empty decode passes through");
        for (size_t len : {size_t(1), size_t(2), size_t(4), size_t(7)}) {
            std::vector<uint8_t> g(len, 0xC3);
            expect_decode_reject(ms, g, "short garbage len=" + std::to_string(len));
        }
        for (size_t len : {size_t(1), size_t(2), size_t(4), size_t(7)}) {
            std::vector<uint8_t> g(kPrefix, kPrefix + len);
            expect_decode_reject(ms, g, "short prefix len=" + std::to_string(len));
        }
        for (size_t len : {size_t(8), size_t(8 + 32), size_t(8 + 128), size_t(257),
                           size_t(4096)}) {
            std::vector<uint8_t> g(len, 0x00);
            if (len >= kPrefixBytes) {
                std::memcpy(g.data(), kPrefix, kPrefixBytes);
            }
            expect_decode_reject(ms, g, "prefix + zeros len=" + std::to_string(len));
            std::fill(g.begin(), g.end(), 0xFF);
            expect_decode_reject(ms, g, "all-ff len=" + std::to_string(len));
        }
        for (size_t len : {size_t(1), size_t(8), size_t(64), size_t(257), size_t(1024)}) {
            Rng rg(g_seed ^ (0x7171ULL + len));
            std::vector<uint8_t> g(len);
            for (uint8_t & b : g) b = static_cast<uint8_t>(rg.next() & 0xff);
            expect_decode_reject(ms, g, "random garbage len=" + std::to_string(len));
            // permissive pass-through
            std::vector<uint8_t> out;
            std::string reason;
            check(ms, decode_allow_raw(g, out, true, &reason) && out == g &&
                          reason == "OK",
                  "permissive garbage pass-through len=" + std::to_string(len));
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Synthesized guard-valid envelopes with malformed codec payloads
// ---------------------------------------------------------------------------

kvguard::GuardBlockSpec make_block(std::vector<uint8_t> payload,
                                   std::optional<uint32_t> raw_len = std::nullopt) {
    kvguard::GuardBlockSpec b;
    b.payload = std::move(payload);
    if (raw_len.has_value()) b.wire_raw_len = *raw_len;
    return b;
}

kvguard::EnvelopeSpec base_spec(Codec codec) {
    kvguard::EnvelopeSpec spec;
    spec.codec_id = codec_id_for(codec);
    spec.config = config_for(codec);
    spec.output_dim = 1;
    spec.owner_tag_value = kvguard::owner_tag(cache_owner());
    spec.session_id = kSessionId;
    spec.nonce = 0;
    spec.rights = kvguard::kRightRead | kvguard::kRightDecode;
    return spec;
}

void expect_envelope_reject(ModStats & ms, const kvguard::EnvelopeSpec & spec,
                            const std::string & label) {
    std::vector<uint8_t> env;
    std::string detail;
    if (!check(ms, kvguard::build_envelope(spec, env, &detail) == kvguard::GuardCode::Ok,
               label + ": build envelope")) {
        return;
    }
    std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
    wrapped.insert(wrapped.end(), env.begin(), env.end());
    expect_decode_reject(ms, wrapped, label);
}

void test_synthetic_guard_payloads() {
    ModStats & ms = mod("synthetic_guard_payloads");

    // Valid synthetic raw-fallback (tag 0) envelope decodes as sanity fixture.
    {
        kvguard::EnvelopeSpec spec = base_spec(Codec::Kvql8);
        const std::vector<uint8_t> chunk = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<uint8_t> payload;
        payload.push_back(0x00);
        payload.insert(payload.end(), chunk.begin(), chunk.end());
        kvguard::GuardBlockSpec b;
        b.payload = payload;
        b.wire_raw_len = static_cast<uint32_t>(chunk.size());
        spec.blocks.push_back(b);
        std::vector<uint8_t> env;
        check(ms, kvguard::build_envelope(spec, env) == kvguard::GuardCode::Ok,
              "synthetic valid build");
        std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
        wrapped.insert(wrapped.end(), env.begin(), env.end());
        const ProbeResult r = decode_probe(wrapped);
        check(ms, r.ok && r.reason == "OK" && r.out == chunk,
              "synthetic raw-fallback valid decode");
    }

    // Guard semantics: owner/session/rights/dimension/error/lengths.
    struct FieldCase {
        const char * label;
        void (*mutate)(kvguard::EnvelopeSpec &);
        const char * expected_reason;
    };
    auto set_owner = [](kvguard::EnvelopeSpec & s) { s.owner_tag_value ^= 1u; };
    auto set_session = [](kvguard::EnvelopeSpec & s) { s.session_id ^= 1u; };
    auto rights_read = [](kvguard::EnvelopeSpec & s) { s.rights = kvguard::kRightRead; };
    auto rights_unknown = [](kvguard::EnvelopeSpec & s) {
        s.rights = kvguard::kRightRead | kvguard::kRightDecode | (1ull << 40);
    };
    auto dim_zero = [](kvguard::EnvelopeSpec & s) { s.output_dim = 0u; };
    auto raw_len_zero = [](kvguard::EnvelopeSpec & s) {
        if (!s.blocks.empty()) s.blocks[0].wire_raw_len = 0u;
    };
    auto enc_len_zero = [](kvguard::EnvelopeSpec & s) {
        if (!s.blocks.empty()) s.blocks[0].wire_enc_len = 0u;
    };
    auto dim_bad = [](kvguard::EnvelopeSpec & s) {
        if (!s.blocks.empty()) s.blocks[0].wire_dim = 2u;
    };
    auto err_nan = [](kvguard::EnvelopeSpec & s) {
        if (!s.blocks.empty()) s.blocks[0].wire_relative_error =
            std::numeric_limits<double>::quiet_NaN();
    };
    auto err_high = [](kvguard::EnvelopeSpec & s) {
        if (!s.blocks.empty()) s.blocks[0].wire_relative_error = 0.25;
    };
    auto err_neg = [](kvguard::EnvelopeSpec & s) {
        if (!s.blocks.empty()) s.blocks[0].wire_relative_error = -0.1;
    };
    auto err_inf = [](kvguard::EnvelopeSpec & s) {
        if (!s.blocks.empty()) s.blocks[0].wire_relative_error =
            std::numeric_limits<double>::infinity();
    };
    auto version_bad = [](kvguard::EnvelopeSpec & s) { s.wire_version = 2u; };
    auto flags_bad = [](kvguard::EnvelopeSpec & s) { s.wire_flags = 1u; };
    auto reserved0_bad = [](kvguard::EnvelopeSpec & s) { s.wire_reserved0 = 1u; };
    auto reserved1_bad = [](kvguard::EnvelopeSpec & s) { s.wire_reserved1 = 1u; };
    auto magic_bad = [](kvguard::EnvelopeSpec & s) { s.wire_magic = std::string("XXG1"); };
    auto out_cap = [](kvguard::EnvelopeSpec & s) {
        s.wire_output_len = kMaxStateBytes + 1u;
    };
    auto payload_len_over = [](kvguard::EnvelopeSpec & s) {
        s.wire_payload_len = static_cast<uint64_t>(-1);
    };

    const std::vector<FieldCase> fcases = {
        {"owner", set_owner, "RED:unauthorized-session"},
        {"session", set_session, "RED:unauthorized-session"},
        {"rights-read-only", rights_read, "RED:rights-denied"},
        {"rights-unknown-bit", rights_unknown, "RED:rights-denied"},
        {"dim-zero", dim_zero, "RED:output-dim-exceeded"},
        {"raw-len-zero", raw_len_zero, "RED:block-length-invalid"},
        {"enc-len-zero", enc_len_zero, "RED:block-length-invalid"},
        {"block-dim", dim_bad, "RED:dim-mismatch"},
        {"err-nan", err_nan, "RED:non-finite-error"},
        {"err-high", err_high, "RED:error-bound-exceeded"},
        {"err-neg", err_neg, "RED:error-bound-exceeded"},
        {"err-inf", err_inf, "RED:non-finite-error"},
        {"version", version_bad, "RED:unsupported-version"},
        {"flags", flags_bad, "RED:non-canonical"},
        {"reserved0", reserved0_bad, "RED:non-canonical"},
        {"reserved1", reserved1_bad, "RED:non-canonical"},
        {"magic", magic_bad, "RED:bad-magic"},
        {"output-cap", out_cap, "RED:output-cap-exceeded"},
        {"payload-overflow", payload_len_over, "RED:allocation-overflow"},
    };
    for (const FieldCase & fc : fcases) {
        kvguard::EnvelopeSpec spec = base_spec(Codec::Kvql8);
        spec.blocks.push_back(make_block({0x00, 1, 2, 3, 4}, 4u));
        fc.mutate(spec);
        std::vector<uint8_t> env;
        if (!check(ms, kvguard::build_envelope(spec, env) == kvguard::GuardCode::Ok,
                   std::string("field build ") + fc.label)) {
            continue;
        }
        std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
        wrapped.insert(wrapped.end(), env.begin(), env.end());
        ++g_mutations;
        ++ms.cases;
        const ProbeResult r = decode_probe(wrapped);
        check(ms, !r.ok && r.out_cleared,
              std::string("guard field ") + fc.label + " rejected");
        check(ms, r.reason == fc.expected_reason,
              std::string("guard field ") + fc.label + " reason=" + r.reason +
                  " expected=" + fc.expected_reason);
    }

    // Wrong canonical config / mismatched codec id (guard accepts, wrapper
    // rejects).
    {
        kvguard::EnvelopeSpec spec = base_spec(Codec::Kvql8);
        spec.config = config_for(Codec::Kvql4);
        spec.blocks.push_back(make_block({0x00, 1, 2, 3, 4}, 4u));
        std::vector<uint8_t> env;
        check(ms, kvguard::build_envelope(spec, env) == kvguard::GuardCode::Ok,
              "wrong-config build");
        std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
        wrapped.insert(wrapped.end(), env.begin(), env.end());
        const ProbeResult r = decode_probe(wrapped);
        check(ms, !r.ok && r.out_cleared && r.reason == "RED:config-invalid",
              "wrapper rejects codec/config mismatch");
    }
    {
        kvguard::EnvelopeSpec spec = base_spec(Codec::Kvql8);
        spec.codec_id = "cyber.unknown.v1";
        spec.blocks.push_back(make_block({0x00, 1, 2, 3, 4}, 4u));
        expect_envelope_reject(ms, spec, "guard unknown codec id");
    }

    // Malformed payload tags / raw length mismatch / invalid KVEN wires.
    {
        // Tag not allowed for codec (Kvql8 expects tag1 or tag0).
        for (uint8_t tag : {uint8_t(2), uint8_t(3), uint8_t(4), uint8_t(5), uint8_t(0xFF)}) {
            kvguard::EnvelopeSpec spec = base_spec(Codec::Kvql8);
            spec.blocks.push_back(make_block({tag, 1, 2, 3, 4}, 4u));
            expect_envelope_reject(ms, spec,
                                   "tag-not-allowed-" + std::to_string(tag));
        }
        // Tag 0 raw length mismatch.
        {
            kvguard::EnvelopeSpec spec = base_spec(Codec::Kvql8);
            spec.blocks.push_back(make_block({0x00, 1, 2, 3}, 4u));
            expect_envelope_reject(ms, spec, "tag0-raw-short");
            spec = base_spec(Codec::Kvql8);
            spec.blocks.push_back(make_block({0x00, 1, 2, 3, 4, 5}, 4u));
            expect_envelope_reject(ms, spec, "tag0-raw-long");
        }
        // Truncated/empty/garbage KVEN payloads for tags 1..4.
        for (uint8_t tag = 1; tag <= 4; ++tag) {
            kvguard::EnvelopeSpec spec = base_spec(Codec::Stack);
            spec.blocks.push_back(make_block({tag}, 8u)); // empty inner wire
            expect_envelope_reject(ms, spec,
                                   "inner-empty-tag-" + std::to_string(tag));
            spec = base_spec(Codec::Stack);
            std::vector<uint8_t> junk = {tag};
            for (uint8_t b : {uint8_t('K'), uint8_t('V'), uint8_t('E'), uint8_t('N')})
                junk.push_back(b);
            junk.insert(junk.end(), 20, 0xAA);
            spec.blocks.push_back(make_block(junk, 16u));
            expect_envelope_reject(ms, spec,
                                   "inner-junk-tag-" + std::to_string(tag));
        }
    }
    // Build valid KVEN wires directly for mismatched-kind/length cases.
    {
        const std::vector<uint8_t> bytes(32, 0x03);
        std::vector<uint8_t> benign;
        std::string reason = "unused";
        check(ms, encode_transform_tag(1, bytes, benign, &reason),
              "transform tag1 encode");
        check(ms, encode_transform_tag(2, bytes, benign, &reason),
              "transform tag2 encode");
        check(ms, encode_transform_tag(3, bytes, benign, &reason),
              "transform tag3 encode");
        check(ms, encode_transform_tag(4, bytes, benign, &reason),
              "transform tag4 encode");

        // Correct tag1 wire but expected raw length differs from wire count.
        for (uint8_t tag : {uint8_t(1), uint8_t(2), uint8_t(3), uint8_t(4)}) {
            std::vector<uint8_t> wire;
            check(ms, encode_transform_tag(tag, bytes, wire, &reason),
                  "encode transform for mismatch tag" + std::to_string(tag));
            const std::vector<Codec> codecs_for_tag = {
                Codec::Kvql8, Codec::Kvql4, Codec::Shard, Codec::Astr, Codec::Stack};
            for (Codec cc : codecs_for_tag) {
                if (tag == 1 && !(cc == Codec::Kvql8 || cc == Codec::Stack)) continue;
                if (tag == 2 && !(cc == Codec::Kvql4 || cc == Codec::Stack)) continue;
                if (tag == 3 && !(cc == Codec::Shard || cc == Codec::Stack)) continue;
                if (tag == 4 && !(cc == Codec::Astr || cc == Codec::Stack)) continue;
                kvguard::EnvelopeSpec spec = base_spec(cc);
                std::vector<uint8_t> payload;
                payload.push_back(tag);
                payload.insert(payload.end(), wire.begin(), wire.end());
                // expected_bytes intentionally one larger than encoded count
                spec.blocks.push_back(make_block(payload, 33u));
                expect_envelope_reject(ms, spec,
                                       "wire-length-mismatch-tag" +
                                           std::to_string(tag) + "-" +
                                           codec_name(cc));
            }
        }
        // Cross-kind: tag4 (astr expects Residual32) fed a valid int8 KVEN wire.
        {
            std::vector<uint8_t> int8_wire;
            check(ms, encode_transform_tag(1, bytes, int8_wire, &reason),
                  "int8 wire for cross-kind");
            kvguard::EnvelopeSpec spec = base_spec(Codec::Astr);
            std::vector<uint8_t> payload = {4};
            payload.insert(payload.end(), int8_wire.begin(), int8_wire.end());
            spec.blocks.push_back(make_block(payload, 8u));
            expect_envelope_reject(ms, spec, "cross-kind-astr-int8");
        }
        // Cross-kind: tag1 (int8) fed int4 KVEN wire.
        {
            std::vector<uint8_t> int4_wire;
            check(ms, encode_transform_tag(2, bytes, int4_wire, &reason),
                  "int4 wire for cross-kind");
            kvguard::EnvelopeSpec spec = base_spec(Codec::Kvql8);
            std::vector<uint8_t> payload = {1};
            payload.insert(payload.end(), int4_wire.begin(), int4_wire.end());
            spec.blocks.push_back(make_block(payload, 16u));
            expect_envelope_reject(ms, spec, "cross-kind-kvql8-int4");
        }
        // Valid KVEN wires with exact expected raw length should decode.
        for (uint8_t tag : {uint8_t(1), uint8_t(2), uint8_t(3), uint8_t(4)}) {
            std::vector<uint8_t> wire;
            check(ms, encode_transform_tag(tag, bytes, wire, &reason),
                  "encode transform valid tag" + std::to_string(tag));
            const Codec cc = tag == 1 ? Codec::Kvql8
                           : tag == 2 ? Codec::Kvql4
                           : tag == 3 ? Codec::Shard
                                      : Codec::Astr;
            kvguard::EnvelopeSpec spec = base_spec(cc);
            std::vector<uint8_t> payload = {tag};
            payload.insert(payload.end(), wire.begin(), wire.end());
            spec.blocks.push_back(make_block(payload, static_cast<uint32_t>(bytes.size())));
            std::vector<uint8_t> env;
            if (check(ms, kvguard::build_envelope(spec, env) == kvguard::GuardCode::Ok,
                      "valid synthetic transform build")) {
                std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
                wrapped.insert(wrapped.end(), env.begin(), env.end());
                const ProbeResult r = decode_probe(wrapped);
                check(ms, r.ok && r.out == bytes && r.out_cleared == false,
                      "valid synthetic transform decode tag" + std::to_string(tag));
            }
        }
        // Multi-block with one malformed block must fail and clear output.
        {
            kvguard::EnvelopeSpec spec = base_spec(Codec::Stack);
            spec.blocks.push_back(make_block({0x00, 1, 2, 3, 4}, 4u));
            spec.blocks.push_back(make_block({0xFF, 9, 8, 7}, 4u));
            expect_envelope_reject(ms, spec, "multiblock-second-malformed");
            spec = base_spec(Codec::Stack);
            spec.blocks.push_back(make_block({0x00, 1, 2, 3, 4}, 4u));
            spec.blocks.push_back(make_block({0x00, 5, 6, 7, 8}, 4u));
            std::vector<uint8_t> env;
            check(ms, kvguard::build_envelope(spec, env) == kvguard::GuardCode::Ok,
                  "multiblock valid build");
            std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
            wrapped.insert(wrapped.end(), env.begin(), env.end());
            const ProbeResult r = decode_probe(wrapped);
            const std::vector<uint8_t> expect = {1, 2, 3, 4, 5, 6, 7, 8};
            check(ms, r.ok && r.out == expect && r.reason == "OK",
                  "multiblock valid decode");
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Config receipt tamper, metrics and no-secret/raw logging checks
// ---------------------------------------------------------------------------

void test_receipt_tamper_and_metrics() {
    ModStats & ms = mod("receipt_tamper_metrics");

    // R257/R339 receipt tamper checks.
    const skv::KvOptionsResult good =
        skv::parse_and_resolve("codec=kv-mixed-precision\nblock=64\n", {}, {});
    check_options_result(ms, good, "receipt-good");
    check(ms, good.ok(), "receipt good ok");
    if (good.ok()) {
        std::string reason;
        check(ms, skv::verify_kv_options_receipt(good, &reason) && reason == "OK",
              "receipt verify OK");

        skv::KvOptionsResult t1 = good;
        t1.canonical += "x";
        reason.clear();
        check(ms, !skv::verify_kv_options_receipt(t1, &reason) &&
                      reason == "RED:tamper",
              "receipt canonical tamper");
        skv::KvOptionsResult t2 = good;
        t2.sha256[0] = t2.sha256[0] == '0' ? '1' : '0';
        reason.clear();
        check(ms, !skv::verify_kv_options_receipt(t2, &reason) &&
                      reason == "RED:tamper",
              "receipt sha tamper");
        skv::KvOptionsResult t3 = good;
        t3.reason = "NODATA:tampered";
        reason.clear();
        check(ms, !skv::verify_kv_options_receipt(t3, &reason) &&
                      reason == "RED:tamper",
              "receipt reason tamper");
        skv::KvOptionsResult t4 = good;
        t4.status = skv::StatusCode::OverBudget;
        reason.clear();
        check(ms, !skv::verify_kv_options_receipt(t4, &reason) &&
                      reason == t4.reason,
              "non-ok tamper returns own reason");
        skv::KvOptionsResult t5 = good;
        t5.canonical.clear();
        t5.sha256.clear();
        reason.clear();
        check(ms, !skv::verify_kv_options_receipt(t5, &reason) &&
                      reason == "RED:tamper",
              "empty receipt tamper");
    }

    // Wrapper receipt matches direct typed resolver for each valid codec.
    {
        const Config shard = resolve_cfg({
            "CYBER_LLAMA_SERVER_KV_CODEC=shard",
            "CYBER_LLAMA_SERVER_KV_BITS=8",
            "CYBER_LLAMA_SERVER_KV_RANK=16",
            "CYBER_LLAMA_SERVER_KV_BLOCK=64",
        });
        check_valid_config(ms, shard, Codec::Shard, true, "receipt-shard");
        const skv::KvOptionsResult direct = skv::parse_and_resolve(
            "",
            {{"CYBER_LLAMA_SERVER_KV_CODEC", "shard"},
             {"CYBER_LLAMA_SERVER_KV_BITS", "8"},
             {"CYBER_LLAMA_SERVER_KV_RANK", "16"},
             {"CYBER_LLAMA_SERVER_KV_BLOCK", "64"}},
            {});
        check_options_result(ms, direct, "receipt-direct-shard");
        check(ms, direct.ok() && direct.sha256 == shard.config_sha256 &&
                      direct.canonical == shard.config_canonical,
              "wrapper/direct receipt parity");
    }

    // Secrets never leaked into log fields / meta snapshot / canonical.
    const std::vector<std::vector<std::string>> secret_envs = {
        {"CYBER_LLAMA_SERVER_KV_CODEC=sk-live-Z9RAWMARK9"},
        {"CYBER_LLAMA_SERVER_KV_API_KEY=Z9RAWMARK9"},
        {"CYBER_LLAMA_SERVER_KV_TOKEN=ghp_Z9RAWMARK9"},
        {"CYBER_LLAMA_KV_CACHE_CODEC=sk-live-Z9RAWMARK9"},
        {"CYBER_LLAMA_SERVER_KV_CODEC=shard",
         "CYBER_LLAMA_SERVER_KV_PASSWORD=hunter2"},
    };
    for (size_t i = 0; i < secret_envs.size(); ++i) {
        const Config cfg = resolve_cfg(secret_envs[i]);
        check_reject_config(ms, cfg, true, "secret-log-" + std::to_string(i));
        note_config(cfg);
        const ConfigMeta meta = config_meta_snapshot();
        check(ms, !contains_marker(meta.status) &&
                      !contains_marker(meta.typed_codec) &&
                      !contains_marker(meta.applied_sources) &&
                      !contains_marker(meta.sha256),
              "secret meta no leak");
        check(ms, meta.sha256.empty(), "secret meta sha empty");
        check(ms, g_config_valid.load() == 0, "secret config valid gauge 0");
        check(ms, g_config_sha256_present.load() == 0,
              "secret config sha present gauge 0");
        check(ms, g_config_status_code.load() == cfg.status_code,
              "secret status code gauge");
        ++g_secret_checks;
    }
    {
        const Config psecret =
            resolve_cfg({}, "codec=shard\napi_key=sk-live-Z9RAWMARK9\n");
        check_reject_config(ms, psecret, true, "secret-profile");
        note_config(psecret);
        const ConfigMeta meta = config_meta_snapshot();
        check(ms, !contains_marker(meta.status) && !contains_marker(meta.typed_codec) &&
                      !contains_marker(meta.applied_sources) && !contains_marker(meta.sha256),
              "profile secret meta no leak");
        ++g_secret_checks;
    }
    {
        const Config rsecret = resolve_cfg({}, "", {"api_key=Z9RAWMARK9"});
        check_reject_config(ms, rsecret, true, "secret-request-log");
        const std::string fields = config_log_fields(rsecret);
        check(ms, !contains_marker(fields), "request secret log no leak");
        ++g_secret_checks;
    }

    // Metrics / meta snapshot update and return to default.
    {
        const Config def = resolve_cfg({});
        note_config(def);
        check(ms, g_requested.load() == 0 && g_enabled.load() == 0 &&
                      g_codec_id.load() == 0 && g_config_valid.load() == 1 &&
                      g_config_status_code.load() == 0 &&
                      g_config_sha256_present.load() == 1,
              "metrics default state");
        const ConfigMeta dm = config_meta_snapshot();
        check(ms, dm.status == "OK" && dm.typed_codec == "lossless" &&
                      dm.sha256 == def.config_sha256 &&
                      prom_escape_label(dm.sha256) == dm.sha256,
              "meta default snapshot");

        const Config kvql4 = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=kvql4"});
        note_config(kvql4);
        check(ms, g_requested.load() == 1 && g_enabled.load() == 1 &&
                      g_codec_id.load() == static_cast<int32_t>(Codec::Kvql4) &&
                      g_config_valid.load() == 1 &&
                      g_config_sha256_present.load() == 1,
              "metrics kvql4 state");
        const ConfigMeta km = config_meta_snapshot();
        check(ms, km.status == "OK" && km.typed_codec == "kvql" &&
                      km.applied_sources == "env" &&
                      km.sha256 == kvql4.config_sha256,
              "meta kvql4 snapshot");

        const Config bad = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=shard",
                                        "CYBER_LLAMA_SERVER_KV_PINNED=off"});
        note_config(bad);
        check(ms, g_requested.load() == 1 && g_enabled.load() == 0 &&
                      g_config_valid.load() == 0 &&
                      g_config_status_code.load() == bad.status_code &&
                      g_config_sha256_present.load() == 0,
              "metrics reject state");
        const ConfigMeta bm = config_meta_snapshot();
        check(ms, bm.status == bad.reason && bm.sha256.empty(),
              "meta reject snapshot");
        note_config(def);
    }

    // Log fields bounded and typed (no raw environment/config values).
    {
        const Config huge_reject =
            resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=" + std::string(300, 'q')});
        const std::string fields = config_log_fields(huge_reject);
        check(ms, fields.size() < 512u, "log fields bounded");
        check(ms, fields.find(std::string(50, 'q')) == std::string::npos,
              "log fields no raw value substring");
        check(ms, fields.find("status=RED:over-budget") != std::string::npos ||
                      fields.find("status=RED:over-budget") != std::string::npos,
              "log fields typed over-budget status");
    }
}

// ---------------------------------------------------------------------------
// 8. Deterministic replay check
// ---------------------------------------------------------------------------

std::string replay_trace(uint64_t seed, uint64_t iterations) {
    Rng rng(seed ^ 0x5245504C415931ULL);
    const GenOptionSet & pool = option_pool();
    std::string trace;
    for (uint64_t i = 0; i < iterations; ++i) {
        const GenCase c = gen_option_case(rng);
        const Config cfg = resolve_cfg(c.env, c.profile, c.request);
        if (cfg.valid) {
            trace += "V|" + cfg.config_sha256 + "|" +
                     std::to_string(cfg.requested ? 1 : 0);
        } else {
            trace += "R|" + cfg.reason;
        }
        trace += "|";
        const std::string & key = pool.keys[rng.pick(pool.keys.size())];
        const std::string & val = pool.values[rng.pick(pool.values.size())];
        const skv::KvOptionsResult r =
            skv::parse_and_resolve("", {{"CYBER_LLAMA_SERVER_KV_" + key, val}}, {});
        trace += r.ok() ? r.sha256 : r.reason;
        trace.push_back('\n');
    }
    return trace;
}

void test_deterministic_replay() {
    ModStats & ms = mod("deterministic_replay");
    const uint64_t replay_iters = std::min<uint64_t>(g_option_budget, 80u);
    const std::string a = replay_trace(g_seed, replay_iters);
    const std::string b = replay_trace(g_seed, replay_iters);
    check(ms, a == b, "same seed same option trace");
    check(ms, !a.empty(), "replay trace non-empty");
    const std::string c = replay_trace(g_seed ^ 0x123456789ULL, replay_iters);
    check(ms, a != c, "different seed differs");
    check(ms, skv::sha256_hex(a).size() == 64u, "replay trace digest shape");

    // Full payload/wire determinism digest: same seed twice produces equal
    // traces (currently the global trace is accumulated only once; this checks
    // fixed key encode determinism across a fresh run).
    const uint64_t payload_seed = g_seed ^ 0xDE7E721ULL;
    for (int codec_i = 1; codec_i < 6; ++codec_i) {
        const Codec codec = static_cast<Codec>(codec_i);
        const std::vector<uint8_t> raw = gen_payload(4097u, codec_i, payload_seed);
        std::vector<uint8_t> s1, s2;
        std::string r1, r2;
        check(ms, encode_with_codec(codec, raw, s1, &r1) && r1 == "OK",
              "replay encode 1 codec=" + std::to_string(codec_i));
        check(ms, encode_with_codec(codec, raw, s2, &r2) && r2 == "OK",
              "replay encode 2 codec=" + std::to_string(codec_i));
        check(ms, s1 == s2, "replay same wire codec=" + std::to_string(codec_i));
    }
}

// ---------------------------------------------------------------------------
// CLI / main
// ---------------------------------------------------------------------------

void usage(const char * argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--seed N] [--max-option-cases N] "
                 "[--max-mutations N] [--time-budget-ms N] [--max-print N]\n",
                 argv0);
}

bool parse_u64_arg(const char * text, uint64_t & out) {
    if (text == nullptr || *text == '\0') return false;
    errno = 0;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(text, &end, 0);
    if (end == nullptr || *end != '\0' || errno == ERANGE) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    uint64_t time_budget_ms = 240000;
    uint64_t max_print = 60;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char * name, const char * & val) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "NODATA:invalid-arg:%s\n", name);
                return false;
            }
            val = argv[++i];
            return true;
        };
        const char * val = nullptr;
        if (arg == "--seed") {
            if (!need_val("--seed", val) || !parse_u64_arg(val, g_seed)) {
                std::fprintf(stderr, "NODATA:invalid-arg:--seed\n");
                return 3;
            }
        } else if (arg == "--max-option-cases") {
            if (!need_val("--max-option-cases", val) ||
                !parse_u64_arg(val, g_option_budget) || g_option_budget == 0u ||
                g_option_budget > 5000u) {
                std::fprintf(stderr, "NODATA:invalid-arg:--max-option-cases\n");
                return 3;
            }
        } else if (arg == "--max-mutations") {
            if (!need_val("--max-mutations", val) ||
                !parse_u64_arg(val, g_mutation_budget) || g_mutation_budget == 0u ||
                g_mutation_budget > 2000u) {
                std::fprintf(stderr, "NODATA:invalid-arg:--max-mutations\n");
                return 3;
            }
        } else if (arg == "--time-budget-ms") {
            if (!need_val("--time-budget-ms", val) ||
                !parse_u64_arg(val, time_budget_ms) || time_budget_ms == 0u ||
                time_budget_ms > 600000u) {
                std::fprintf(stderr, "NODATA:invalid-arg:--time-budget-ms\n");
                return 3;
            }
        } else if (arg == "--max-print") {
            if (!need_val("--max-print", val) ||
                !parse_u64_arg(val, max_print) || max_print > 10000u) {
                std::fprintf(stderr, "NODATA:invalid-arg:--max-print\n");
                return 3;
            }
        } else if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "NODATA:invalid-arg:%s\n", arg.c_str());
            usage(argv[0]);
            return 3;
        }
    }
    g_max_print = static_cast<int>(max_print);
    g_deadline = std::chrono::steady_clock::now() +
                 std::chrono::milliseconds(time_budget_ms);

    test_default_controls();
    test_codec_payload_matrix();
    test_typed_options_targeted();
    test_generated_option_fuzz();
    test_wire_mutations();
    test_synthetic_guard_payloads();
    test_receipt_tamper_and_metrics();
    test_deterministic_replay();

    long total_cases = 0;
    for (const ModStats & ms : g_stats) total_cases += ms.cases;
    const std::string trace_sha = skv::sha256_hex(g_trace);
    std::printf("TRACE_SHA256=%s\n", trace_sha.c_str());
    std::printf("server_kv_cache_fuzz: seed=0x%016llx checks=%ld failed=%ld cases=%ld "
                "option_cases=%ld roundtrips=%ld mutations=%ld resealed=%ld "
                "secret_checks=%ld\n",
                static_cast<unsigned long long>(g_seed), g_checks, g_failures,
                total_cases, g_option_cases, g_roundtrips, g_mutations, g_resealed,
                g_secret_checks);
    for (const ModStats & ms : g_stats) {
        std::printf("[module] %-28s checks=%ld cases=%ld fails=%ld\n",
                    ms.name, ms.checks, ms.cases, ms.fails);
    }
    if (g_time_capped) {
        std::fprintf(stderr, "NODATA:time-budget-exceeded\n");
        return 3;
    }
    return g_failures == 0 ? 0 : 1;
}
