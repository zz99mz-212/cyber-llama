
#include "server-context.h"
#include "server-common.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"

#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "cyber_llama_ext.h"
#include "cyber_llama/kv_codec_guard.hpp"
#include "cyber_llama/kv_seam_stats.h"
#include "cyber_llama/kv_entropy_codec.hpp"
#include "cyber_llama/server_kv_options.hpp"
#include "cyber_llama/server_reasoning_runtime.hpp"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <filesystem>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
extern char ** _environ;
#else
extern char ** environ;
#endif

using json = nlohmann::ordered_json;

// ---------------------------------------------------------------------------
// cyber-llama opt-in prompt-cache / context-checkpoint KV storage codec
//
// Opt-in only: CYBER_LLAMA_KV_CACHE_CODEC (legacy R265 gate) and/or the typed
// CYBER_LLAMA_SERVER_KV_* / CYBER_LLAMA_SERVER_KV_PROFILE configuration layer
// (R257/R280). When unset (default) or "lossless" serialized llama state bytes
// are stored verbatim with no wrapper, no logging and no behavior change ->
// default behavior is bit-identical.
//
// Bounded values:
//   lossless | kvql8 | kvql4 | shard | astr | stack
//
// Resolution goes through cyber_llama::serverkv::parse_and_resolve_envp with
// bounded profile < env < request precedence, typed RED/NODATA rejection for
// malformed, out-of-range, conflicting, unsafe or secret-bearing input, and a
// deterministic canonical SHA-256 config receipt. Invalid/unsafe configs fail
// closed to inert lossless pass-through. The typed resolver never executes a
// codec: only the six lossless byte-transform wrapper codecs below can be
// enabled, so float-only/lossy KV tensor codecs are never applied to opaque
// serialized llama state bytes.
//
// Non-lossless values wrap each serialized state blob in a self-describing
// "CYKV CACHE" header + kv_codec_guard (KVG1) envelope:
//   [0..8)    outer magic "CYKVCAC1"
//   [8..)     KVG1 envelope (canonical header, block table, FNV-1a checksum,
//             SHA-256, owner/session/rights, exact lengths, bounded sizes)
// Each block payload is a lossless byte-stream codec over the serialized state
// bytes (tag 0 raw fallback, 1 KVEN int8, 2 KVEN int4 nibble pair, 3 4-lane
// byte-shuffle + KVEN int8, 4 word-delta + KVEN residual32). "stack" tries the
// four transforms per block and keeps the smallest encoded payload with
// deterministic tie-break. The float-only KV tensor codecs (kv_quant_ladder,
// shard_kv, spectral_tensor_kv) are deliberately not applied to opaque
// serialized bytes; the guard + lossless KVEN byte transforms fit the
// save/load contract without losing a single state bit.
//
// Any malformed, truncated, tampered or non-matching envelope fails closed
// with a typed "NODATA:..." / "RED:..." reason; callers ignore/erase the cache
// entry and never crash. Errors during save leave the raw bytes untouched.
// ---------------------------------------------------------------------------
#if !defined(CYBER_LLAMA_SERVER_LOOP_DOLA_STANDALONE_TEST)
namespace cyber_kv_cache_codec {

namespace serverkv = cyber_llama::serverkv;

enum class Codec : int32_t {
    Lossless = 0,
    Kvql8    = 1,
    Kvql4    = 2,
    Shard    = 3,
    Astr     = 4,
    Stack    = 5,
};

struct Config {
    Codec codec = Codec::Lossless;
    bool requested = false;
    bool valid = true;
    std::string reason = "OK";
    // R280 typed serverkv resolution receipt / validation fields.
    // On rejection config_canonical/config_sha256 stay empty (typed no-receipt
    // semantics) and reason/status carry a fixed RED:*/NODATA:* token only --
    // raw env/profile/request values (and any secret-bearing input) are never
    // stored or logged.
    std::string status = "OK";
    int32_t status_code = 0;
    std::string typed_codec = "lossless";
    std::string applied_sources = "default";
    std::string config_canonical;
    std::string config_sha256;
    bool receipt_valid = true;
};

constexpr size_t   kChunkBytes         = 256u * 1024u;
constexpr uint64_t kMaxStateBytes      = 1ull << 30;                 // 1 GiB raw
constexpr uint64_t kMaxEnvelopeBytes   = kMaxStateBytes + (64ull << 20);
constexpr uint64_t kSessionId          = 0x43594B5643414348ull;     // "CYKVCACH"
constexpr size_t   kPrefixBytes        = 8;

static const uint8_t kPrefix[kPrefixBytes] = {'C','Y','K','V','C','A','C','1'};

// Global cumulative telemetry (always emitted by /metrics; zero when unset).
static std::atomic<int32_t>  g_requested{0};
static std::atomic<int32_t>  g_enabled{0};
static std::atomic<int32_t>  g_codec_id{0};
static std::atomic<uint64_t> g_saves_total{0};
static std::atomic<uint64_t> g_loads_total{0};
static std::atomic<uint64_t> g_errors_total{0};
static std::atomic<uint64_t> g_fallbacks_total{0};
static std::atomic<uint64_t> g_raw_bytes_total{0};
static std::atomic<uint64_t> g_stored_bytes_total{0};
static std::atomic<uint64_t> g_last_raw_bytes{0};
static std::atomic<uint64_t> g_last_stored_bytes{0};
static std::atomic<double>   g_last_ratio{0.0};
// R280 typed config validation + receipt telemetry (always emitted; valid
// default lossless when unconfigured, updated by note_config()).
static std::atomic<int32_t>  g_config_valid{1};
static std::atomic<int32_t>  g_config_status_code{0};
static std::atomic<int32_t>  g_config_sha256_present{0};
static std::mutex           g_config_meta_mu;
static std::string          g_config_status = "OK";
static std::string          g_config_typed_codec = "lossless";
static std::string          g_config_applied_sources = "default";
static std::string          g_config_sha256;

struct ConfigMeta {
    std::string status;
    std::string typed_codec;
    std::string applied_sources;
    std::string sha256;
};

static const char * codec_name(Codec codec) {
    switch (codec) {
        case Codec::Lossless: return "lossless";
        case Codec::Kvql8:    return "kvql8";
        case Codec::Kvql4:    return "kvql4";
        case Codec::Shard:    return "shard";
        case Codec::Astr:     return "astr";
        case Codec::Stack:    return "stack";
    }
    return "lossless";
}

static bool parse_codec_name(const char * name, Codec & out) {
    if (name == nullptr) {
        return false;
    }
    if (std::strcmp(name, "lossless") == 0) { out = Codec::Lossless; return true; }
    if (std::strcmp(name, "kvql8") == 0)    { out = Codec::Kvql8;    return true; }
    if (std::strcmp(name, "kvql4") == 0)    { out = Codec::Kvql4;    return true; }
    if (std::strcmp(name, "shard") == 0)    { out = Codec::Shard;    return true; }
    if (std::strcmp(name, "astr") == 0)     { out = Codec::Astr;     return true; }
    if (std::strcmp(name, "stack") == 0)    { out = Codec::Stack;    return true; }
    return false;
}

// ---------------------------------------------------------------------------
// R280 typed server KV-options bridge (R257 server_kv_options adapter)
//
// A bounded scan of the process environment (or an explicit envp for tests)
// gathers only CYBER_LLAMA_SERVER_KV_* entries (always bounded by count and
// entry length) plus the legacy CYBER_LLAMA_KV_CACHE_CODEC gate. The R257
// adapter resolves profile < env < request, validates bounds/conflicts/unsafe
// configurations/secrets and returns a canonical SHA-256 receipt. The bridge
// then maps only the six R265 lossless byte-transform codecs to the wrapper;
// every other typed codec (float-only/lossy tensor codecs and composites)
// fails closed as typed unsupported and stays inert lossless.
// ---------------------------------------------------------------------------

constexpr size_t kMaxEnvEntriesScanned = 65536;
constexpr size_t kMaxRelevantEnvEntries = cyber_llama::serverkv::kMaxOptionsPerLayer;
constexpr size_t kMaxEnvEntryBytes = 1024;
constexpr size_t kMaxProfileBytes = cyber_llama::serverkv::kMaxConfigTextBytes;

static std::string ascii_lower_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

static std::string ascii_upper_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'a' && c <= 'z') {
            c = static_cast<char>(c - 'a' + 'A');
        }
    }
    return out;
}

static std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    const auto is_ws = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
    };
    while (b < e && is_ws(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    while (e > b && is_ws(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

static bool ascii_equals_ci(const std::string & a, const char * b) {
    const size_t n = std::strlen(b);
    if (a.size() != n) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

static bool env_entry_split(const std::string & entry, std::string & name, std::string & value) {
    const size_t eq = entry.find('=');
    if (eq == std::string::npos) {
        name = entry;
        value.clear();
        return false;
    }
    name = entry.substr(0, eq);
    value = entry.substr(eq + 1);
    return true;
}

static bool env_name_has_suffix(const std::string & name, const char * upper_suffix) {
    static const char kPrefix[] = "CYBER_LLAMA_SERVER_KV_";
    const size_t plen = sizeof(kPrefix) - 1;
    if (name.size() < plen || name.compare(0, plen, kPrefix) != 0) {
        return false;
    }
    const std::string suffix = ascii_upper_copy(name.substr(plen));
    return suffix == upper_suffix;
}

static std::string normalize_option_key_lower(const std::string & raw_key) {
    std::string k = ascii_lower_copy(trim_ascii(raw_key));
    for (char & c : k) {
        if (c == '-') {
            c = '_';
        }
    }
    if (k == "block_size") return "block";
    if (k == "use_qjl") return "qjl";
    if (k == "qjl_m") return "qjl_projections";
    if (k == "max_relative_error" || k == "max_rel_error") return "error_budget";
    if (k == "protect_pinned") return "pinned";
    if (k == "salience_weights") return "salience";
    return k;
}

static Config make_reject_config(bool requested,
                                 cyber_llama::serverkv::StatusCode status,
                                 const char * override_reason = nullptr) {
    Config cfg;
    cfg.codec = Codec::Lossless;
    cfg.requested = requested;
    cfg.valid = false;
    cfg.reason = override_reason != nullptr
                     ? std::string(override_reason)
                     : std::string(cyber_llama::serverkv::status_reason(status));
    cfg.status = cfg.reason;
    cfg.status_code = static_cast<int32_t>(status);
    cfg.typed_codec = "lossless";
    cfg.applied_sources = "default";
    cfg.config_canonical.clear();
    cfg.config_sha256.clear();
    cfg.receipt_valid = false;
    return cfg;
}

static const char * config_sha_token(const Config & cfg) {
    return cfg.config_sha256.empty() ? "NODATA:no-receipt" : cfg.config_sha256.c_str();
}

static std::string config_log_fields(const Config & cfg) {
    const std::string typed = cfg.typed_codec.empty() ? std::string("none") : cfg.typed_codec;
    const std::string sources = cfg.applied_sources.empty() ? std::string("default") : cfg.applied_sources;
    return std::string("status=") + (cfg.status.empty() ? cfg.reason : cfg.status) +
           " status_code=" + std::to_string(cfg.status_code) +
           " typed_codec=" + typed +
           " receipt_valid=" + (cfg.receipt_valid ? "1" : "0") +
           " sources=" + sources +
           " config_sha256=" + config_sha_token(cfg);
}

static ConfigMeta config_meta_snapshot() {
    ConfigMeta meta;
    std::lock_guard<std::mutex> lock(g_config_meta_mu);
    meta.status = g_config_status;
    meta.typed_codec = g_config_typed_codec;
    meta.applied_sources = g_config_applied_sources;
    meta.sha256 = g_config_sha256;
    return meta;
}

static std::string prom_escape_label(const std::string & in) {
    std::string out;
    const size_t cap = std::min<size_t>(in.size(), 128u);
    out.reserve(cap);
    for (size_t i = 0; i < cap; ++i) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == ':' ||
            c == '.' || c == ',') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    return out;
}

struct ScannedEnvEntry {
    std::string text;
    bool normalize_codec = true;
};

// Extractable resolver: explicit bounded envp + profile + request overrides.
// Production config_from_env() supplies the process environment; tests use
// synthetic envp arrays without mutating/reading process-global state.
static Config config_from_envp(const char * const * envp,
                               const std::string & profile_in = std::string(),
                               const std::vector<std::string> & request_in = std::vector<std::string>(),
                               bool envp_truncated = false) {
    using StatusCode = cyber_llama::serverkv::StatusCode;

    bool saw_source = !profile_in.empty() || !request_in.empty();
    std::string profile_text = profile_in;
    std::vector<ScannedEnvEntry> entries;
    entries.reserve(kMaxRelevantEnvEntries + 8);

    bool legacy_present = false;
    std::string legacy_value;
    bool pre_reject = false;
    StatusCode pre_status = StatusCode::Ok;

    if (envp_truncated) {
        pre_reject = true;
        pre_status = StatusCode::OverBudget;
    }

    if (envp != nullptr && !pre_reject) {
        static const char kLegacy[] = "CYBER_LLAMA_KV_CACHE_CODEC";
        static const char kPrefix[] = "CYBER_LLAMA_SERVER_KV_";
        const size_t plen = sizeof(kPrefix) - 1;
        size_t scanned = 0;
        for (size_t i = 0; envp[i] != nullptr; ++i) {
            if (++scanned > kMaxEnvEntriesScanned) {
                pre_reject = true;
                pre_status = StatusCode::OverBudget;
                break;
            }
            const char * e = envp[i];
            if (e == nullptr) {
                continue;
            }
            const char * eq = std::strchr(e, '=');
            const size_t name_len = eq != nullptr
                                        ? static_cast<size_t>(eq - e)
                                        : std::strlen(e);

            if (name_len == sizeof(kLegacy) - 1 &&
                std::strncmp(e, kLegacy, name_len) == 0) {
                // A present legacy variable is a source even when its value is
                // malformed/oversized and the config is rejected below.
                saw_source = true;
                if (eq == nullptr) {
                    legacy_present = true;
                    legacy_value.clear();
                    continue;
                }
                const std::string val(eq + 1);
                if (!val.empty()) {
                    if (val.size() > cyber_llama::serverkv::kMaxOptionValueBytes) {
                        pre_reject = true;
                        pre_status = StatusCode::OverBudget;
                        break;
                    }
                    legacy_present = true;
                    legacy_value = val;
                }
                continue;
            }

            if (name_len < plen || std::strncmp(e, kPrefix, plen) != 0) {
                continue;
            }
            saw_source = true;

            // Intercept the structured profile entry before the bounded
            // per-option value cap (profiles may be up to 64 KiB).
            if (eq != nullptr && name_len > plen) {
                const std::string suffix(e + plen, name_len - plen);
                if (ascii_equals_ci(suffix, "PROFILE")) {
                    const std::string pv(eq + 1);
                    if (pv.size() > kMaxProfileBytes) {
                        pre_reject = true;
                        pre_status = StatusCode::OverBudget;
                        break;
                    }
                    profile_text = pv;
                    continue;
                }
            }

            const size_t elen = std::strlen(e);
            if (elen > kMaxEnvEntryBytes) {
                pre_reject = true;
                pre_status = StatusCode::OverBudget;
                break;
            }
            if (entries.size() >= kMaxRelevantEnvEntries) {
                // Push one extra entry so parse_envp reports typed over-budget.
                entries.push_back(ScannedEnvEntry{std::string(e, elen), true});
                break;
            }
            entries.push_back(ScannedEnvEntry{std::string(e, elen), true});
        }
    }

    bool legacy_unknown_name = false;
    if (!pre_reject && legacy_present) {
        Codec parsed = Codec::Lossless;
        const bool known = parse_codec_name(legacy_value.c_str(), parsed);
        ScannedEnvEntry e;
        e.text = std::string("CYBER_LLAMA_SERVER_KV_CODEC=") + legacy_value;
        e.normalize_codec = known;
        entries.push_back(std::move(e));
        legacy_unknown_name = !known;
    }

    int env_alias_expected_bits = 0;
    bool env_codec_stack = false;
    bool env_has_bits = false;

    if (!pre_reject) {
        for (const ScannedEnvEntry & e : entries) {
            std::string name;
            std::string val;
            if (!env_entry_split(e.text, name, val)) {
                continue;
            }
            if (env_name_has_suffix(name, "BITS")) {
                env_has_bits = true;
            }
        }
        std::vector<std::string> extra_env;
        for (ScannedEnvEntry & e : entries) {
            if (!e.normalize_codec) {
                continue;
            }
            std::string name;
            std::string val;
            if (!env_entry_split(e.text, name, val)) {
                continue;
            }
            if (!env_name_has_suffix(name, "CODEC")) {
                continue;
            }
            const std::string lower = ascii_lower_copy(trim_ascii(val));
            if (lower == "kvql8" || lower == "kvql4") {
                const int bits = lower == "kvql4" ? 4 : 8;
                e.text = name + "=kvql";
                env_alias_expected_bits = bits;
                if (!env_has_bits) {
                    extra_env.push_back("CYBER_LLAMA_SERVER_KV_BITS=" + std::to_string(bits));
                    env_has_bits = true;
                }
            } else if (lower == "stack") {
                env_codec_stack = true;
            }
        }
        for (std::string & x : extra_env) {
            entries.push_back(ScannedEnvEntry{std::move(x), false});
        }
    }

    // Request overrides: normalize the same kvql8/kvql4 and default-stack
    // aliases accepted by the legacy env gate.
    std::vector<std::string> req = request_in;
    int request_alias_expected_bits = 0;
    bool request_has_codec = false;
    bool request_codec_stack = false;
    bool request_has_bits = false;
    if (!pre_reject) {
        for (const std::string & raw_token : req) {
            std::string token = trim_ascii(raw_token);
            if (token.size() >= 2 && token[0] == '-' && token[1] == '-') {
                token = token.substr(2);
            }
            const size_t eq = token.find('=');
            if (eq == std::string::npos) {
                continue;
            }
            const std::string key = normalize_option_key_lower(token.substr(0, eq));
            if (key == "bits") {
                request_has_bits = true;
            }
        }
        const size_t n_req = req.size();
        for (size_t i = 0; i < n_req; ++i) {
            std::string token = trim_ascii(req[i]);
            if (token.size() >= 2 && token[0] == '-' && token[1] == '-') {
                token = token.substr(2);
            }
            const size_t eq = token.find('=');
            if (eq == std::string::npos) {
                continue;
            }
            const std::string key = normalize_option_key_lower(token.substr(0, eq));
            if (key != "codec") {
                continue;
            }
            request_has_codec = true;
            const std::string lower = ascii_lower_copy(trim_ascii(token.substr(eq + 1)));
            if (lower == "kvql8" || lower == "kvql4") {
                const int bits = lower == "kvql4" ? 4 : 8;
                req[i] = "codec=kvql";
                request_alias_expected_bits = bits;
                if (!request_has_bits) {
                    req.push_back("bits=" + std::to_string(bits));
                    request_has_bits = true;
                }
            } else if (lower == "stack") {
                request_codec_stack = true;
            }
        }
    }

    if (pre_reject) {
        return make_reject_config(saw_source, pre_status);
    }

    std::vector<const char *> bounded_envp;
    bounded_envp.reserve(entries.size() + 1);
    for (const ScannedEnvEntry & e : entries) {
        bounded_envp.push_back(e.text.c_str());
    }
    bounded_envp.push_back(nullptr);

    if (!saw_source) {
        // Unset default: resolve explicitly to typed lossless so the receipt
        // matches explicit lossless while runtime stays inert pass-through.
        req.push_back("codec=lossless");
    }

    serverkv::KvOptionsResult result =
        serverkv::parse_and_resolve_envp(profile_text, bounded_envp.data(), req);

    if (!result.ok() &&
        result.status == StatusCode::MissingRequired &&
        (env_codec_stack || request_codec_stack)) {
        // R265 accepted "stack" without a stack list (it tried all four
        // lossless byte transforms); default to the typed equivalent candidates.
        std::vector<std::string> retry = req;
        retry.push_back("stack=kvql,shard,astr");
        result = serverkv::parse_and_resolve_envp(profile_text, bounded_envp.data(), retry);
    }

    bool effective_requested = saw_source;
    if (result.ok() && result.applied_sources.empty()) {
        // A source was present but supplied only comments/whitespace: keep the
        // default inert lossless behavior with a valid receipt.
        std::vector<std::string> retry = req;
        retry.push_back("codec=lossless");
        result = serverkv::parse_and_resolve_envp(profile_text, bounded_envp.data(), retry);
        effective_requested = false;
    }

    if (!result.ok()) {
        if (legacy_unknown_name && result.status == StatusCode::UnsupportedCodec) {
            return make_reject_config(effective_requested, result.status,
                                      "NODATA:unknown-kv-cache-codec");
        }
        return make_reject_config(effective_requested, result.status);
    }

    std::string receipt_reason;
    if (!serverkv::verify_kv_options_receipt(result, &receipt_reason)) {
        return make_reject_config(effective_requested, StatusCode::TamperDetected,
                                  receipt_reason.empty() ? "RED:tamper" : receipt_reason.c_str());
    }

    if (legacy_unknown_name) {
        return make_reject_config(effective_requested, StatusCode::UnsupportedCodec,
                                  "NODATA:unknown-kv-cache-codec");
    }

    if (result.config.codec == serverkv::Codec::Kvql) {
        const int expected = request_has_codec ? request_alias_expected_bits
                                               : env_alias_expected_bits;
        if (expected != 0 && static_cast<int>(result.config.bits) != expected) {
            return make_reject_config(effective_requested, StatusCode::Conflict);
        }
    }

    Codec mapped = Codec::Lossless;
    switch (result.config.codec) {
        case serverkv::Codec::Lossless:
            mapped = Codec::Lossless;
            break;
        case serverkv::Codec::Kvql:
            if (result.config.bits == 4u) {
                mapped = Codec::Kvql4;
            } else if (result.config.bits == 8u) {
                mapped = Codec::Kvql8;
            } else {
                return make_reject_config(effective_requested, StatusCode::UnsupportedCodec);
            }
            break;
        case serverkv::Codec::Shard:
            mapped = Codec::Shard;
            break;
        case serverkv::Codec::Astr:
            mapped = Codec::Astr;
            break;
        case serverkv::Codec::Stack:
            mapped = Codec::Stack;
            break;
        default:
            // ANY typed codec without an R265 lossless storage wrapper
            // (none/ckv2/mps/kvec/lattice/dictionary/pq/tt/autoencoder/mixed)
            // is typed unsupported and fails closed inert/lossless.
            return make_reject_config(effective_requested, StatusCode::UnsupportedCodec);
    }

    Config cfg;
    cfg.codec = mapped;
    cfg.requested = effective_requested;
    cfg.valid = true;
    cfg.reason = "OK";
    cfg.status = "OK";
    cfg.status_code = 0;
    cfg.typed_codec = serverkv::codec_name(result.config.codec);
    cfg.config_canonical = result.canonical;
    cfg.config_sha256 = result.sha256;
    cfg.receipt_valid = true;
    if (!effective_requested || result.applied_sources.empty()) {
        cfg.applied_sources = "default";
    } else {
        std::string joined;
        for (size_t i = 0; i < result.applied_sources.size(); ++i) {
            if (i != 0) {
                joined.push_back(',');
            }
            joined += result.applied_sources[i];
        }
        cfg.applied_sources = joined;
    }
    return cfg;
}

static Config config_from_env() {
    // Safe bounded environ scan: copy at most kMaxEnvEntriesScanned pointers
    // plus sentinel; config_from_envp enforces the relevant-entry/value caps.
    const size_t cap = kMaxEnvEntriesScanned + 1;
    std::vector<const char *> envp;
    envp.reserve(cap + 1);
#if defined(_WIN32)
    char ** env = _environ;
#else
    char ** env = environ;
#endif
    bool truncated = false;
    if (env != nullptr) {
        size_t i = 0;
        for (; i < cap && env[i] != nullptr; ++i) {
            envp.push_back(env[i]);
        }
        truncated = env[i] != nullptr;
    }
    envp.push_back(nullptr);
    return config_from_envp(envp.data(), std::string(),
                            std::vector<std::string>(), truncated);
}

static void note_config(const Config & cfg) {
    g_requested.store(cfg.requested ? 1 : 0, std::memory_order_relaxed);
    const bool enabled = cfg.requested && cfg.valid && cfg.codec != Codec::Lossless;
    g_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
    g_codec_id.store(static_cast<int32_t>(cfg.codec), std::memory_order_relaxed);
    g_config_valid.store(cfg.valid ? 1 : 0, std::memory_order_relaxed);
    g_config_status_code.store(cfg.status_code, std::memory_order_relaxed);
    g_config_sha256_present.store((cfg.valid && !cfg.config_sha256.empty()) ? 1 : 0,
                                  std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(g_config_meta_mu);
        g_config_status = cfg.status.empty() ? cfg.reason : cfg.status;
        g_config_typed_codec = cfg.typed_codec.empty() ? std::string("none") : cfg.typed_codec;
        g_config_applied_sources = cfg.applied_sources.empty() ? std::string("default")
                                                               : cfg.applied_sources;
        g_config_sha256 = cfg.config_sha256;
    }
}

static double compression_ratio(uint64_t raw_bytes, uint64_t stored_bytes) {
    if (stored_bytes == 0) {
        return 0.0;
    }
    return static_cast<double>(raw_bytes) / static_cast<double>(stored_bytes);
}

static const char * codec_id_for(Codec codec) {
    switch (codec) {
        case Codec::Kvql8: return "cyber.kvql8.v1";
        case Codec::Kvql4: return "cyber.kvql4.v1";
        case Codec::Shard: return "cyber.shard.v1";
        case Codec::Astr:  return "cyber.astr.v1";
        case Codec::Stack: return "cyber.stack.v1";
        default:           return "cyber.lossless.v1";
    }
}

static std::string config_for(Codec codec) {
    std::string cfg = "chunk=";
    cfg += std::to_string(kChunkBytes);
    cfg += ";codec=";
    cfg += codec_name(codec);
    cfg += ";v=1";
    return cfg;
}

static cyber_llama::kvguard::OwnerKey cache_owner() {
    cyber_llama::kvguard::OwnerKey key;
    key.tenant  = "cyber-llama";
    key.session = "server-kv-cache";
    return key;
}

static cyber_llama::kvguard::GuardLimits cache_guard_limits() {
    cyber_llama::kvguard::GuardLimits lim;
    lim.max_envelope_bytes  = kMaxEnvelopeBytes;
    lim.max_output_bytes    = kMaxStateBytes;
    lim.max_expansion_ratio = 0; // bounded by output cap instead
    lim.max_output_dim      = 8;
    lim.max_output_count    = 1u << 20;
    lim.max_blocks          = 4096;
    lim.max_codec_id_len    = 64;
    lim.max_config_bytes    = 256;
    lim.max_relative_error  = 0.0; // lossless only
    return lim;
}

static cyber_llama::kvguard::GuardPolicy cache_guard_policy() {
    using namespace cyber_llama::kvguard;
    GuardPolicy policy;
    policy.limits = cache_guard_limits();
    policy.allowed_codecs = {
        "cyber.kvql8.v1",
        "cyber.kvql4.v1",
        "cyber.shard.v1",
        "cyber.astr.v1",
        "cyber.stack.v1",
    };
    policy.required_rights         = kRightRead | kRightDecode;
    policy.require_owner_match     = true;
    policy.enforce_replay          = false;
    policy.enforce_duplicate       = false;
    policy.max_replay_entries      = 0;
    policy.max_quarantine_entries  = 8;
    return policy;
}

static cyber_llama::kvguard::GuardContext cache_guard_context() {
    using namespace cyber_llama::kvguard;
    GuardContext ctx;
    ctx.owner = cache_owner();
    ctx.session_id = kSessionId;
    ctx.granted_rights = kRightsKnownMask;
    return ctx;
}

static bool fail_reason(std::string * reason, const char * text) {
    if (reason != nullptr) {
        *reason = text;
    }
    return false;
}

static bool fail_reason(std::string * reason, const std::string & text) {
    if (reason != nullptr) {
        *reason = text;
    }
    return false;
}

static cyber_llama::kventropy::KvEntropyConfig kven_config(size_t max_values) {
    using namespace cyber_llama::kventropy;
    KvEntropyConfig cfg;
    cfg.block_size  = 4096;
    cfg.row_width   = 0;
    cfg.mode        = KvEntropyMode::Auto;
    cfg.max_values  = static_cast<uint64_t>(max_values) + 16;
    const uint64_t cap = kKvEntropyHardMaxWireBytes < kMaxEnvelopeBytes
        ? kKvEntropyHardMaxWireBytes : kMaxEnvelopeBytes;
    cfg.max_wire_bytes = cap;
    return cfg;
}

static cyber_llama::kventropy::KvEntropyLimits kven_limits(size_t max_values) {
    using namespace cyber_llama::kventropy;
    KvEntropyLimits lim;
    lim.max_values     = static_cast<uint64_t>(max_values) + 16;
    const uint64_t cap = kKvEntropyHardMaxWireBytes < kMaxEnvelopeBytes
        ? kKvEntropyHardMaxWireBytes : kMaxEnvelopeBytes;
    lim.max_wire_bytes = cap;
    lim.max_block_size = kKvEntropyMaxBlockSize;
    lim.max_blocks     = 1u << 20;
    return lim;
}

static int8_t nibble_to_signed(uint8_t v) {
    v &= 0x0fu;
    return static_cast<int8_t>(v < 8u ? v : static_cast<int>(v) - 16);
}

static uint8_t signed_to_nibble(int8_t v) {
    return static_cast<uint8_t>(static_cast<int>(v) & 0x0f);
}

static bool kven_encode_int8_bytes(const std::vector<uint8_t> & bytes,
                                   std::vector<uint8_t> & wire,
                                   std::string * reason) {
    using namespace cyber_llama::kventropy;
    if (bytes.empty()) {
        return fail_reason(reason, "NODATA:empty-input");
    }
    std::vector<int8_t> vals(bytes.size());
    std::memcpy(vals.data(), bytes.data(), bytes.size());
    KvEntropyStats stats;
    const KvEntropyConfig cfg = kven_config(vals.size());
    const KvEntropyStatus st = kv_entropy_encode_int8(vals.data(), vals.size(), cfg, wire, &stats);
    if (st != KvEntropyStatus::Ok) {
        wire.clear();
        return fail_reason(reason, kv_entropy_status_reason(st));
    }
    return true;
}

static bool kven_decode_int8_bytes(const std::vector<uint8_t> & wire,
                                   size_t expected_bytes,
                                   std::vector<uint8_t> & out,
                                   std::string * reason) {
    using namespace cyber_llama::kventropy;
    std::vector<int8_t> vals;
    KvEntropyStats stats;
    const KvEntropyLimits lim = kven_limits(expected_bytes);
    const KvEntropyStatus st = kv_entropy_decode_int8(
        wire.data(), wire.size(), vals, &stats, lim);
    if (st != KvEntropyStatus::Ok) {
        out.clear();
        return fail_reason(reason, kv_entropy_status_reason(st));
    }
    if (vals.size() != expected_bytes) {
        out.clear();
        return fail_reason(reason, "RED:length-mismatch");
    }
    out.resize(vals.size());
    std::memcpy(out.data(), vals.data(), vals.size());
    return true;
}

static bool transform_encode_swap_nibbles(const std::vector<uint8_t> & chunk,
                                          std::vector<uint8_t> & wire,
                                          std::string * reason) {
    using namespace cyber_llama::kventropy;
    if (chunk.empty() || chunk.size() > std::numeric_limits<size_t>::max() / 2) {
        return fail_reason(reason, "NODATA:invalid-chunk");
    }
    std::vector<int8_t> vals(chunk.size() * 2);
    for (size_t i = 0; i < chunk.size(); ++i) {
        const uint8_t b = chunk[i];
        vals[2 * i]     = nibble_to_signed(static_cast<uint8_t>(b & 0x0fu));
        vals[2 * i + 1] = nibble_to_signed(static_cast<uint8_t>((b >> 4) & 0x0fu));
    }
    KvEntropyStats stats;
    const KvEntropyConfig cfg = kven_config(vals.size());
    const KvEntropyStatus st = kv_entropy_encode_int4(vals.data(), vals.size(), cfg, wire, &stats);
    if (st != KvEntropyStatus::Ok) {
        wire.clear();
        return fail_reason(reason, kv_entropy_status_reason(st));
    }
    return true;
}

static bool transform_decode_swap_nibbles(const std::vector<uint8_t> & wire,
                                          size_t expected_bytes,
                                          std::vector<uint8_t> & out,
                                          std::string * reason) {
    using namespace cyber_llama::kventropy;
    std::vector<int8_t> vals;
    KvEntropyStats stats;
    const KvEntropyLimits lim = kven_limits(expected_bytes * 2);
    const KvEntropyStatus st = kv_entropy_decode_int4(
        wire.data(), wire.size(), vals, &stats, lim);
    if (st != KvEntropyStatus::Ok) {
        out.clear();
        return fail_reason(reason, kv_entropy_status_reason(st));
    }
    if (vals.size() != expected_bytes * 2) {
        out.clear();
        return fail_reason(reason, "RED:length-mismatch");
    }
    out.resize(expected_bytes);
    for (size_t i = 0; i < expected_bytes; ++i) {
        const uint8_t lo = signed_to_nibble(vals[2 * i]);
        const uint8_t hi = signed_to_nibble(vals[2 * i + 1]);
        out[i] = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4));
    }
    return true;
}

static bool transform_encode_shard(const std::vector<uint8_t> & chunk,
                                   std::vector<uint8_t> & wire,
                                   std::string * reason) {
    if (chunk.empty()) {
        return fail_reason(reason, "NODATA:empty-input");
    }
    std::vector<uint8_t> shuffled(chunk.size());
    size_t pos = 0;
    for (size_t lane = 0; lane < 4; ++lane) {
        for (size_t i = lane; i < chunk.size(); i += 4) {
            shuffled[pos++] = chunk[i];
        }
    }
    return kven_encode_int8_bytes(shuffled, wire, reason);
}

static bool transform_decode_shard(const std::vector<uint8_t> & wire,
                                   size_t expected_bytes,
                                   std::vector<uint8_t> & out,
                                   std::string * reason) {
    std::vector<uint8_t> shuffled;
    if (!kven_decode_int8_bytes(wire, expected_bytes, shuffled, reason)) {
        return false;
    }
    out.assign(expected_bytes, 0);
    size_t pos = 0;
    for (size_t lane = 0; lane < 4; ++lane) {
        for (size_t i = lane; i < expected_bytes; i += 4) {
            out[i] = shuffled[pos++];
        }
    }
    return true;
}

static bool transform_encode_astr(const std::vector<uint8_t> & chunk,
                                  std::vector<uint8_t> & wire,
                                  std::string * reason) {
    using namespace cyber_llama::kventropy;
    const size_t n = chunk.size();
    if (n == 0) {
        return fail_reason(reason, "NODATA:empty-input");
    }
    if (n > std::numeric_limits<size_t>::max() - 3u) {
        return fail_reason(reason, "NODATA:invalid-chunk");
    }
    const size_t words = (n + 3u) / 4u;
    if (words > std::numeric_limits<size_t>::max() / 4u) {
        return fail_reason(reason, "NODATA:invalid-chunk");
    }
    const size_t padded_bytes = words * 4u;
    if (n > padded_bytes) {
        return fail_reason(reason, "NODATA:invalid-chunk");
    }
    std::vector<uint8_t> padded(padded_bytes, 0);
    if (n > 0 && n <= padded.size()) {
        std::memcpy(padded.data(), chunk.data(), n);
    }
    std::vector<int32_t> vals(words);
    uint32_t prev = 0;
    for (size_t i = 0; i < words; ++i) {
        const uint8_t * p = padded.data() + 4u * i;
        const uint32_t cur = static_cast<uint32_t>(p[0])
                           | (static_cast<uint32_t>(p[1]) << 8)
                           | (static_cast<uint32_t>(p[2]) << 16)
                           | (static_cast<uint32_t>(p[3]) << 24);
        const uint32_t delta = cur - prev;
        std::memcpy(&vals[i], &delta, sizeof(delta));
        prev = cur;
    }
    KvEntropyStats stats;
    const KvEntropyConfig cfg = kven_config(vals.size());
    const KvEntropyStatus st = kv_entropy_encode_residual32(vals.data(), vals.size(), cfg, wire, &stats);
    if (st != KvEntropyStatus::Ok) {
        wire.clear();
        return fail_reason(reason, kv_entropy_status_reason(st));
    }
    return true;
}

static bool transform_decode_astr(const std::vector<uint8_t> & wire,
                                  size_t expected_bytes,
                                  std::vector<uint8_t> & out,
                                  std::string * reason) {
    using namespace cyber_llama::kventropy;
    const size_t words = (expected_bytes + 3u) / 4u;
    std::vector<int32_t> vals;
    KvEntropyStats stats;
    const KvEntropyLimits lim = kven_limits(words);
    const KvEntropyStatus st = kv_entropy_decode(wire.data(), wire.size(), vals, &stats, lim);
    if (st != KvEntropyStatus::Ok) {
        out.clear();
        return fail_reason(reason, kv_entropy_status_reason(st));
    }
    if (stats.kind != KvEntropyValueKind::Residual32) {
        out.clear();
        return fail_reason(reason, "RED:malformed-header");
    }
    if (vals.size() != words) {
        out.clear();
        return fail_reason(reason, "RED:length-mismatch");
    }
    out.resize(expected_bytes);
    uint32_t prev = 0;
    for (size_t i = 0; i < words; ++i) {
        uint32_t delta = 0;
        std::memcpy(&delta, &vals[i], sizeof(delta));
        const uint32_t cur = prev + delta;
        const uint8_t p[4] = {
            static_cast<uint8_t>(cur & 0xffu),
            static_cast<uint8_t>((cur >> 8) & 0xffu),
            static_cast<uint8_t>((cur >> 16) & 0xffu),
            static_cast<uint8_t>((cur >> 24) & 0xffu),
        };
        const size_t base = i * 4u;
        for (size_t j = 0; j < 4u && base + j < expected_bytes; ++j) {
            out[base + j] = p[j];
        }
        prev = cur;
    }
    return true;
}

static bool encode_transform_tag(uint8_t tag,
                                 const std::vector<uint8_t> & chunk,
                                 std::vector<uint8_t> & wire,
                                 std::string * reason) {
    switch (tag) {
        case 1: return kven_encode_int8_bytes(chunk, wire, reason);
        case 2: return transform_encode_swap_nibbles(chunk, wire, reason);
        case 3: return transform_encode_shard(chunk, wire, reason);
        case 4: return transform_encode_astr(chunk, wire, reason);
        default: return fail_reason(reason, "RED:unknown-codec");
    }
}

static bool decode_transform_tag(uint8_t tag,
                                 const uint8_t * data,
                                 size_t len,
                                 size_t expected_bytes,
                                 std::vector<uint8_t> & out,
                                 std::string * reason) {
    if (data == nullptr || len == 0) {
        return fail_reason(reason, "RED:truncated");
    }
    const std::vector<uint8_t> wire(data, data + len);
    switch (tag) {
        case 1: return kven_decode_int8_bytes(wire, expected_bytes, out, reason);
        case 2: return transform_decode_swap_nibbles(wire, expected_bytes, out, reason);
        case 3: return transform_decode_shard(wire, expected_bytes, out, reason);
        case 4: return transform_decode_astr(wire, expected_bytes, out, reason);
        default:
            out.clear();
            return fail_reason(reason, "RED:unknown-codec");
    }
}

static bool tag_allowed_for_codec(Codec codec, uint8_t tag) {
    if (tag == 0) {
        return true; // raw per-block fallback is always safe
    }
    switch (codec) {
        case Codec::Kvql8: return tag == 1;
        case Codec::Kvql4: return tag == 2;
        case Codec::Shard: return tag == 3;
        case Codec::Astr:  return tag == 4;
        case Codec::Stack: return tag >= 1 && tag <= 4;
        default:           return false;
    }
}

static bool encode_chunk(Codec codec,
                         const std::vector<uint8_t> & chunk,
                         std::vector<uint8_t> & payload,
                         std::string * reason) {
    payload.clear();
    if (chunk.empty()) {
        return fail_reason(reason, "NODATA:empty-input");
    }

    uint8_t best_tag = 0;
    std::vector<uint8_t> best_wire;
    if (codec != Codec::Stack) {
        const uint8_t tag = (codec == Codec::Kvql8) ? 1u
                          : (codec == Codec::Kvql4) ? 2u
                          : (codec == Codec::Shard) ? 3u
                          : (codec == Codec::Astr)  ? 4u : 0u;
        if (tag != 0) {
            std::string treason;
            std::vector<uint8_t> wire;
            if (encode_transform_tag(tag, chunk, wire, &treason) &&
                wire.size() + 1u < chunk.size() + 1u) {
                best_tag = tag;
                best_wire = std::move(wire);
            }
        }
    } else {
        size_t best_size = chunk.size() + 1u;
        for (uint8_t tag = 1; tag <= 4; ++tag) {
            std::string treason;
            std::vector<uint8_t> wire;
            if (!encode_transform_tag(tag, chunk, wire, &treason)) {
                continue;
            }
            const size_t total = wire.size() + 1u;
            if (total < best_size) {
                best_size = total;
                best_tag = tag;
                best_wire = std::move(wire);
            }
        }
    }

    payload.reserve(1u + (best_tag == 0 ? chunk.size() : best_wire.size()));
    payload.push_back(best_tag);
    if (best_tag == 0) {
        payload.insert(payload.end(), chunk.begin(), chunk.end());
    } else {
        payload.insert(payload.end(), best_wire.begin(), best_wire.end());
    }
    return true;
}

static bool decode_chunk(Codec codec,
                         const std::vector<uint8_t> & payload,
                         size_t expected_bytes,
                         std::vector<uint8_t> & chunk,
                         std::string * reason) {
    chunk.clear();
    if (payload.empty()) {
        return fail_reason(reason, "RED:truncated");
    }
    const uint8_t tag = payload[0];
    if (!tag_allowed_for_codec(codec, tag)) {
        return fail_reason(reason, "RED:config-invalid");
    }
    if (tag == 0) {
        if (payload.size() - 1u != expected_bytes) {
            return fail_reason(reason, "RED:length-mismatch");
        }
        chunk.assign(payload.begin() + 1, payload.end());
        return true;
    }
    if (!decode_transform_tag(tag, payload.data() + 1, payload.size() - 1u,
                              expected_bytes, chunk, reason)) {
        return false;
    }
    if (chunk.size() != expected_bytes) {
        chunk.clear();
        return fail_reason(reason, "RED:length-mismatch");
    }
    return true;
}

static bool encode_with_codec(Codec codec,
                              const std::vector<uint8_t> & raw,
                              std::vector<uint8_t> & out,
                              std::string * reason) {
    using namespace cyber_llama::kvguard;
    out.clear();
    if (reason != nullptr) {
        *reason = "OK";
    }
    try {
        if (codec == Codec::Lossless) {
            out = raw;
            return true;
        }
        if (raw.empty()) {
            out = raw; // nothing to wrap
            return true;
        }
        if (static_cast<uint64_t>(raw.size()) > kMaxStateBytes) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, "NODATA:kv-cache-state-too-large");
        }

        EnvelopeSpec spec;
        spec.codec_id = codec_id_for(codec);
        spec.config = config_for(codec);
        spec.output_dim = 1;
        spec.owner_tag_value = owner_tag(cache_owner());
        spec.session_id = kSessionId;
        spec.nonce = 0;
        spec.rights = kRightRead | kRightDecode;

        bool any_compressed = false;
        for (size_t off = 0; off < raw.size(); off += kChunkBytes) {
            const size_t n = std::min(kChunkBytes, raw.size() - off);
            std::vector<uint8_t> chunk(raw.begin() + off, raw.begin() + off + n);
            std::vector<uint8_t> payload;
            std::string treason;
            if (!encode_chunk(codec, chunk, payload, &treason)) {
                g_errors_total.fetch_add(1, std::memory_order_relaxed);
                return fail_reason(reason, treason);
            }
            if (!payload.empty() && payload[0] != 0) {
                any_compressed = true;
            }
            GuardBlockSpec block;
            block.payload = std::move(payload);
            block.wire_raw_len = static_cast<uint32_t>(n);
            block.wire_enc_len = static_cast<uint32_t>(block.payload.size());
            block.wire_dim = 1;
            block.wire_relative_error = 0.0;
            spec.blocks.push_back(std::move(block));
        }

        std::vector<uint8_t> envelope;
        std::string detail;
        const GuardCode built = build_envelope(spec, envelope, &detail);
        if (built != GuardCode::Ok) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, guard_code_reason(built));
        }

        KvCodecGuard guard(cache_guard_policy());
        const GuardResult check = guard.inspect(envelope, cache_guard_context());
        if (!check.ok()) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, check.reason);
        }

        out.reserve(kPrefixBytes + envelope.size());
        out.insert(out.end(), kPrefix, kPrefix + kPrefixBytes);
        out.insert(out.end(), envelope.begin(), envelope.end());

        g_saves_total.fetch_add(1, std::memory_order_relaxed);
        if (!any_compressed) {
            g_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
        }
        const uint64_t raw_n = raw.size();
        const uint64_t stored_n = out.size();
        g_raw_bytes_total.fetch_add(raw_n, std::memory_order_relaxed);
        g_stored_bytes_total.fetch_add(stored_n, std::memory_order_relaxed);
        g_last_raw_bytes.store(raw_n, std::memory_order_relaxed);
        g_last_stored_bytes.store(stored_n, std::memory_order_relaxed);
        g_last_ratio.store(compression_ratio(raw_n, stored_n), std::memory_order_relaxed);
        return true;
    } catch (const std::exception & e) {
        out.clear();
        g_errors_total.fetch_add(1, std::memory_order_relaxed);
        return fail_reason(reason, std::string("RED:exception:") + e.what());
    } catch (...) {
        out.clear();
        g_errors_total.fetch_add(1, std::memory_order_relaxed);
        return fail_reason(reason, "RED:exception");
    }
}

static bool decode_allow_raw(const std::vector<uint8_t> & in,
                             std::vector<uint8_t> & out,
                             bool allow_raw,
                             std::string * reason) {
    using namespace cyber_llama::kvguard;
    out.clear();
    if (reason != nullptr) {
        *reason = "OK";
    }
    try {
        if (in.empty()) {
            if (allow_raw) {
                out.clear();
                return true;
            }
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, "RED:truncated");
        }
        const bool has_prefix = in.size() >= kPrefixBytes &&
            std::memcmp(in.data(), kPrefix, kPrefixBytes) == 0;
        if (!has_prefix) {
            if (allow_raw) {
                out = in;
                return true;
            }
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, "RED:bad-magic");
        }
        const size_t env_off = kPrefixBytes;
        const size_t env_len = in.size() - env_off;
        if (env_len < kEnvelopeHeaderBytes) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, "RED:truncated");
        }
        KvCodecGuard guard(cache_guard_policy());
        const GuardResult res = guard.inspect(in.data() + env_off, env_len, cache_guard_context());
        if (!res.ok()) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, res.reason);
        }

        Codec codec = Codec::Lossless;
        bool matched = false;
        for (Codec candidate : {Codec::Kvql8, Codec::Kvql4, Codec::Shard, Codec::Astr, Codec::Stack}) {
            if (res.codec_id == codec_id_for(candidate)) {
                codec = candidate;
                matched = true;
                break;
            }
        }
        if (!matched || res.config != config_for(codec)) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, "RED:config-invalid");
        }
        if (res.output_dim != 1 || res.block_count == 0 ||
            res.output_bytes > kMaxStateBytes) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, "RED:length-mismatch");
        }

        std::vector<uint8_t> decoded;
        decoded.reserve(static_cast<size_t>(res.output_bytes));
        for (const GuardBlock & block : res.blocks) {
            std::vector<uint8_t> chunk;
            std::string dreason;
            if (!decode_chunk(codec, block.payload, block.raw_len, chunk, &dreason)) {
                g_errors_total.fetch_add(1, std::memory_order_relaxed);
                return fail_reason(reason, dreason);
            }
            decoded.insert(decoded.end(), chunk.begin(), chunk.end());
        }
        if (decoded.size() != res.output_bytes) {
            g_errors_total.fetch_add(1, std::memory_order_relaxed);
            return fail_reason(reason, "RED:length-mismatch");
        }
        out = std::move(decoded);

        g_loads_total.fetch_add(1, std::memory_order_relaxed);
        const uint64_t raw_n = out.size();
        const uint64_t stored_n = in.size();
        g_raw_bytes_total.fetch_add(raw_n, std::memory_order_relaxed);
        g_stored_bytes_total.fetch_add(stored_n, std::memory_order_relaxed);
        g_last_raw_bytes.store(raw_n, std::memory_order_relaxed);
        g_last_stored_bytes.store(stored_n, std::memory_order_relaxed);
        g_last_ratio.store(compression_ratio(raw_n, stored_n), std::memory_order_relaxed);
        return true;
    } catch (const std::exception & e) {
        out.clear();
        g_errors_total.fetch_add(1, std::memory_order_relaxed);
        return fail_reason(reason, std::string("RED:exception:") + e.what());
    } catch (...) {
        out.clear();
        g_errors_total.fetch_add(1, std::memory_order_relaxed);
        return fail_reason(reason, "RED:exception");
    }
}

static bool encode(const std::vector<uint8_t> & raw,
                   std::vector<uint8_t> & out,
                   std::string * reason,
                   const Config & cfg) {
    if (!cfg.valid) {
        out.clear();
        g_errors_total.fetch_add(1, std::memory_order_relaxed);
        return fail_reason(reason, cfg.reason);
    }
    if (cfg.codec == Codec::Lossless) {
        out = raw;
        if (reason != nullptr) {
            *reason = "OK";
        }
        return true;
    }
    return encode_with_codec(cfg.codec, raw, out, reason);
}

static bool decode(const std::vector<uint8_t> & in,
                   std::vector<uint8_t> & out,
                   std::string * reason,
                   const Config & cfg) {
    if (!cfg.valid) {
        out.clear();
        g_errors_total.fetch_add(1, std::memory_order_relaxed);
        return fail_reason(reason, cfg.reason);
    }
    if (cfg.codec == Codec::Lossless) {
        out = in;
        if (reason != nullptr) {
            *reason = "OK";
        }
        return true;
    }
    return decode_allow_raw(in, out, /*allow_raw=*/false, reason);
}

static bool is_enabled(const Config & cfg) {
    return cfg.requested && cfg.valid && cfg.codec != Codec::Lossless;
}

} // namespace cyber_kv_cache_codec
#endif // CYBER_LLAMA_SERVER_LOOP_DOLA_STANDALONE_TEST

namespace cyber_llama {
namespace beyond_ar {

// Defined in src/cyber/beyond_ar.cpp (internal, not part of the frozen C ABI).
// Pure guarded DoLa-on-Loops contrast helper:
//   0 success, -1 invalid args/config, -2 shallow logits unavailable
//   (NODATA:dola-cross-pass-unavailable), -3 contrast engine error,
//   -4 guard violation (output untouched), -99 internal exception.
int32_t apply_loop_contrast_guarded(
        const float * logits_deep,
        const float * logits_shallow,
        int32_t       n_vocab,
        double        contrast_beta,
        double        plausibility_alpha,
        double        kl_max,
        float       * out_logits,
        double      * out_kl,
        double      * out_entropy_after,
        int32_t     * out_top_changed);

} // namespace beyond_ar
} // namespace cyber_llama

constexpr int HTTP_POLLING_SECONDS = 1;

namespace {

// ---------------------------------------------------------------------------
// cyber-llama adaptive loop depth (server decode loop seam)
//
// Opt-in only: CYBER_LLAMA_ADAPTIVE_DEPTH=1. When unset (default) the server
// never reads loop telemetry, never calls the adaptive router, and never
// touches the context loop config -> existing behavior is bit-identical.
//
// Per-token statistics are computed deterministically from the raw logits row
// before the sampler chain mutates it (finite-guarded). Any invalid/NaN/Inf
// sample or setter failure falls back to the configured base n_loops. All loop
// updates go through the frozen ABI v7 cyber_llama_set_loop_config() ->
// llama_context::set_cyber_loop_params() seam; no ABI symbols are added.
// ---------------------------------------------------------------------------

struct cyber_adaptive_stats {
    bool   valid   = false;
    double entropy = 0.0; // nats, max-shifted softmax Shannon entropy
    double flatness = 0.0; // normalized entropy H / log(n_finite) in [0, 1]
    double margin  = 0.0; // p(top1) - p(top2) in [0, 1]
};

cyber_adaptive_stats cyber_compute_adaptive_stats(const float * logits, int32_t n_vocab) {
    cyber_adaptive_stats st;

    if (!logits || n_vocab < 2) {
        return st;
    }

    double max_logit    = 0.0;
    double second_logit = -std::numeric_limits<double>::infinity();
    int32_t n_finite = 0;

    for (int32_t i = 0; i < n_vocab; ++i) {
        const float f = logits[i];
        if (std::isnan(f) || (std::isinf(f) && f > 0.0f)) {
            return st; // fail closed -> fallback to configured loops
        }
        if (!std::isfinite(f)) {
            continue; // allow -inf masks
        }
        const double v = static_cast<double>(f);
        if (n_finite == 0 || v > max_logit) {
            if (n_finite > 0) {
                second_logit = max_logit;
            }
            max_logit = v;
        } else if (v > second_logit) {
            second_logit = v;
        }
        ++n_finite;
    }

    if (n_finite < 2) {
        return st; // degenerate distribution -> fallback to configured loops
    }

    double sum_exp = 0.0;
    double weighted_shift = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float f = logits[i];
        if (!std::isfinite(f)) {
            continue;
        }
        const double s = static_cast<double>(f) - max_logit;
        const double e = std::exp(s);
        sum_exp        += e;
        weighted_shift += e * s;
    }

    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp) || !std::isfinite(weighted_shift)) {
        return st;
    }

    double entropy = std::log(sum_exp) - (weighted_shift / sum_exp);
    if (!std::isfinite(entropy) || entropy < 0.0) {
        entropy = 0.0;
    }
    const double max_entropy = std::log(static_cast<double>(n_finite));
    if (!std::isfinite(max_entropy) || max_entropy <= 0.0) {
        return st;
    }
    if (entropy > max_entropy) {
        entropy = max_entropy;
    }

    const double p1 = 1.0 / sum_exp;
    double p2 = 0.0;
    if (std::isfinite(second_logit)) {
        const double diff = second_logit - max_logit;
        if (diff <= 0.0) {
            p2 = std::exp(diff) / sum_exp;
        }
    }
    double margin = p1 - p2;
    if (!std::isfinite(margin) || margin < 0.0) {
        margin = 0.0;
    } else if (margin > 1.0) {
        margin = 1.0;
    }

    double flatness = entropy / max_entropy;
    if (!std::isfinite(flatness)) {
        return st;
    }
    flatness = std::max(0.0, std::min(1.0, flatness));

    st.valid    = true;
    st.entropy  = entropy;
    st.flatness = flatness;
    st.margin   = margin;
    return st;
}

bool cyber_adaptive_env_is_one(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "1") == 0;
}

const char * cyber_adaptive_getenv_first(const char * n0, const char * n1, const char * n2, const char * n3) {
    const char * names[4] = { n0, n1, n2, n3 };
    for (const char * name : names) {
        if (!name) {
            continue;
        }
        const char * v = std::getenv(name);
        if (v && *v != '\0') {
            return v;
        }
    }
    return nullptr;
}

bool cyber_adaptive_parse_int(const char * s, int32_t & out) {
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' ||
        v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool cyber_adaptive_parse_float(const char * s, float & out) {
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const float v = std::strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

bool cyber_dola_parse_double(const char * s, double & out) {
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

// ---------------------------------------------------------------------------
// cyber-llama DoLa-on-Loops (server sampling seam)
//
// Opt-in only: CYBER_LLAMA_DOLA=1. When unset (default) the server never
// touches logits, never calls the DoLa helper, and never emits any behavior
// change -> default behavior is bit-identical.
//
// Bounded defaults (validated fail-closed; malformed env disables the seam):
//   CYBER_LLAMA_DOLA_BETA               beta in [0, 2]     (default 0.5)
//   CYBER_LLAMA_DOLA_PLAUSIBILITY_ALPHA alpha in [0, 1]    (default 0.1)
//   CYBER_LLAMA_DOLA_ALPHA              alias for plausibility alpha
//   CYBER_LLAMA_DOLA_KL_MAX             kl_max in [0, 5]   (default 0.35)
//   CYBER_LLAMA_DOLA_SHALLOW_PASS       loop pass in [1, 7] (default 1)
//
// The shallow logits branch is materialized inside the looped graph via the
// additive internal C++ API llama_cyber_internal::dola_shallow_* (not part of
// the frozen cyber_llama_ext.h ABI). It captures the hidden state after
// shallow_pass complete loop passes and projects a read-only copy through the
// final norm + lm_head; no extra KV or recurrent/conv state writes are added.
// The server calls beyond_ar::apply_loop_contrast_guarded() with deep and
// shallow logits (finite guards, KL cap, plausibility mask, beta=0 identity)
// before common_sampler_sample(). If the tap is unavailable (loop/arch not
// enabled, invalid shallow pass, or model output head has a post-head
// transform), we emit NODATA:dola-cross-pass-unavailable and leave deep logits
// untouched; metrics expose attempted/applied/unavailable counts and shallow
// availability honestly.
// ---------------------------------------------------------------------------

constexpr double  kCyberDolaDefaultBeta  = 0.5;
constexpr double  kCyberDolaDefaultAlpha = 0.1;
constexpr double  kCyberDolaDefaultKlMax = 0.35;
constexpr int32_t kCyberDolaDefaultShallowPass = 1;

// Typed DoLa gate outcome. The numeric value is exported as the
// `cyber_dola_gate_status` gauge so a receipt can distinguish the K=1
// matched-control case (4: cross-pass contrast needs >=2 loop passes) from a
// genuinely broken DoLa seam. Semantics are unchanged: K=1 still disables DoLa.
enum class cyber_dola_gate_status : int32_t {
    Armed                       = 0,
    NotRequested                = 1,
    NoContext                   = 2,
    LoopTelemetryFailed         = 3,
    RequiresNativeMultiPassLoop = 4,
    ShallowPassExceedsLoops     = 5,
    ShallowCaptureUnavailable   = 6,
    ShallowPassInvalid          = 7,
    InvalidEnv                  = 8,
};

cyber_dola_gate_status cyber_dola_gate(int32_t mode, int32_t n_loops,
                                       int32_t native_supported, int32_t shallow_pass) {
    if (mode == 0 || native_supported == 0 || n_loops < 2) {
        return cyber_dola_gate_status::RequiresNativeMultiPassLoop;
    }
    if (shallow_pass < 1 || shallow_pass >= n_loops) {
        return cyber_dola_gate_status::ShallowPassExceedsLoops;
    }
    return cyber_dola_gate_status::Armed;
}

const char * cyber_dola_gate_reason(cyber_dola_gate_status status) {
    switch (status) {
        case cyber_dola_gate_status::Armed:                       return "OK:armed";
        case cyber_dola_gate_status::NotRequested:                return "NODATA:dola-not-requested";
        case cyber_dola_gate_status::NoContext:                   return "NODATA:dola-no-context";
        case cyber_dola_gate_status::LoopTelemetryFailed:         return "NODATA:dola-loop-telemetry-failed";
        case cyber_dola_gate_status::RequiresNativeMultiPassLoop: return "NODATA:dola-requires-enabled-native-multi-pass-loop";
        case cyber_dola_gate_status::ShallowPassExceedsLoops:     return "NODATA:dola-shallow-pass-exceeds-n-loops";
        case cyber_dola_gate_status::ShallowCaptureUnavailable:   return "NODATA:dola-shallow-capture-unavailable";
        case cyber_dola_gate_status::ShallowPassInvalid:          return "NODATA:dola-shallow-pass-invalid";
        case cyber_dola_gate_status::InvalidEnv:                  return "NODATA:dola-invalid-env";
    }
    return "NODATA:dola-unknown-gate-status";
}

// Deterministic configured core evaluations per decode for the current loop
// config (mirrors cyber_llama::loop::total_core_evaluations): mode 0 or a
// single pass -> 1, mode 1 (ANCHORED_BANACH_CORE) -> n_loops,
// mode 2 (HEUN_RK2_MIDPOINT) -> 2*n_loops,
// mode 3 (ACCELERATED_FIXED_POINT) -> n_loops (one eval/pass),
// mode 4 (RK4_RESIDUAL) -> 4*n_loops (four stages/pass),
// mode 5 (ADAPTIVE_TRUST_REGION) -> n_loops (one eval/pass).
int32_t cyber_loop_core_evaluations(int32_t mode, int32_t n_loops) {
    const int32_t n = std::max(1, std::min(8, n_loops));
    if (mode == 0 || n <= 1) {
        return 1;
    }
    if (mode == 1 || mode == 3 || mode == 5) {
        return n;
    }
    if (mode == 2) {
        return 2 * n;
    }
    if (mode == 4) {
        return 4 * n;
    }
    return 1;
}

// Strict single-scalar UTF-8 decode at byte offset i. Returns false for an
// invalid lead byte, truncated sequence, bad continuation, overlong form,
// surrogate or out-of-range code point.
bool cyber_utf8_decode_one(const std::string & s, size_t i, size_t & len) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        len = 1;
        return true;
    }
    int      n  = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) {
        n  = 2;
        cp = c & 0x1Fu;
    } else if ((c & 0xF0) == 0xE0) {
        n  = 3;
        cp = c & 0x0Fu;
    } else if ((c & 0xF8) == 0xF0) {
        n  = 4;
        cp = c & 0x07u;
    } else {
        return false;
    }
    if (i + static_cast<size_t>(n) > s.size()) {
        return false;
    }
    for (int k = 1; k < n; ++k) {
        const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
        if ((cc & 0xC0) != 0x80) {
            return false;
        }
        cp = (cp << 6) | (cc & 0x3Fu);
    }
    if ((n == 2 && cp < 0x80) ||
        (n == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ||
        (n == 4 && (cp < 0x10000 || cp > 0x10FFFF))) {
        return false;
    }
    len = static_cast<size_t>(n);
    return true;
}

// Bounded, allocation-only UTF-8 repair: every invalid byte is replaced with
// U+FFFD (EF BF BD). Valid input is returned byte-identical. Used only at the
// final non-stream response boundary so chat parsers never receive invalid
// UTF-8 (the rnj-1 malformed-output probe).
std::string cyber_utf8_sanitize(const std::string & in, size_t * out_replaced) {
    std::string out;
    out.reserve(in.size());
    size_t replaced = 0;
    for (size_t i = 0; i < in.size();) {
        size_t len = 0;
        if (cyber_utf8_decode_one(in, i, len)) {
            out.append(in, i, len);
            i += len;
        } else {
            out += "\xEF\xBF\xBD";
            ++replaced;
            ++i;
        }
    }
    if (out_replaced != nullptr) {
        *out_replaced = replaced;
    }
    return out;
}

} // namespace

#if !defined(CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST) && \
    !defined(CYBER_LLAMA_SERVER_LOOP_DOLA_STANDALONE_TEST)

static server_prompt_checkpoint server_get_checkpoint(llama_context * ctx, int id, int64_t n_tokens, llama_pos pos_min = -1, llama_pos pos_max = -1, bool compress = true) {
    if (pos_min == -1) {
        pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx), id);
    }
    if (pos_max == -1) {
        pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), id);
    }

    const size_t checkpoint_size = llama_state_seq_get_size_ext(ctx, id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

    auto cur = server_prompt_checkpoint {
        /*.pos_min  = */ pos_min,
        /*.pos_max  = */ pos_max,
        /*.n_tokens = */ n_tokens,
        /*.data     = */ std::vector<uint8_t>(checkpoint_size),
    };

    const size_t n = llama_state_seq_get_data_ext(ctx, cur.data.data(), checkpoint_size, id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (n != checkpoint_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", checkpoint_size, n);
    }

    // Opt-in compressed snapshot storage (inert when codec unset/lossless).
    if (compress) {
        const auto kv_cfg = cyber_kv_cache_codec::config_from_env();
        cyber_kv_cache_codec::note_config(kv_cfg);
        if (kv_cfg.requested) {
            if (!kv_cfg.valid) {
                SRV_ERR("cyber kv cache codec: op=checkpoint_save codec=env status=%s status_code=%d config_sha256=%s; keeping lossless pass-through\n",
                        kv_cfg.reason.c_str(), kv_cfg.status_code,
                        cyber_kv_cache_codec::config_sha_token(kv_cfg));
            } else if (cyber_kv_cache_codec::is_enabled(kv_cfg)) {
                const size_t raw_bytes = cur.data.size();
                std::vector<uint8_t> stored;
                std::string reason;
                if (cyber_kv_cache_codec::encode(cur.data, stored, &reason, kv_cfg)) {
                    const double ratio = cyber_kv_cache_codec::compression_ratio(raw_bytes, stored.size());
                    cur.data = std::move(stored);
                    SRV_WRN("cyber kv cache codec: op=checkpoint_save codec=%s raw_bytes=%zu stored_bytes=%zu ratio=%.4f status=OK config_sha256=%s\n",
                            cyber_kv_cache_codec::codec_name(kv_cfg.codec), raw_bytes,
                            cur.data.size(), ratio,
                            cyber_kv_cache_codec::config_sha_token(kv_cfg));
                } else {
                    SRV_ERR("cyber kv cache codec: op=checkpoint_save codec=%s raw_bytes=%zu status=%s config_sha256=%s (keeping raw state)\n",
                            cyber_kv_cache_codec::codec_name(kv_cfg.codec), raw_bytes, reason.c_str(),
                            cyber_kv_cache_codec::config_sha_token(kv_cfg));
                }
            }
        }
    }

    return cur;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

enum server_state {
    SERVER_STATE_LOADING_MODEL,  // Server is starting up, model not fully loaded yet
    SERVER_STATE_READY,          // Server is ready and model is loaded
};

struct server_slot {
    int id;

    llama_context * ctx = nullptr;

    common_context_seq_rm_type ctx_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // multimodal
    mtmd_context * mctx = nullptr;

    // speculative decoding
    llama_tokens spec_draft;
    std::vector<int32_t> spec_i_batch;
    server_prompt_checkpoint spec_ckpt;
    common_speculative_ptr spec;

    // TODO: move members that belong to the task (such as `generated_text`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx       = 0;  // context size per slot
    int32_t n_keep      = 0;
    int32_t n_decoded   = 0;
    int32_t n_remaining = -1;
    int32_t i_batch     = -1;

    int32_t n_prompt_tokens_cache     = 0;
    int32_t n_prompt_tokens_processed = 0;

    size_t last_nl_pos = 0;

    std::string  generated_text;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    void prompt_save(server_prompt_cache & prompt_cache) const {
        GGML_ASSERT(prompt.data.size() == 0);

        const size_t cur_size = llama_state_seq_get_size_ext(ctx, id, 0);

        SRV_WRN(" - saving prompt with length %d, total state size = %.3f MiB\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size);
        if (cur == nullptr) {
            return;
        }

        llama_state_seq_get_data_ext(ctx, cur->data.data(), cur_size, id, 0);

        // Opt-in compressed prompt-cache storage (inert when codec unset/lossless).
        const auto kv_cfg = cyber_kv_cache_codec::config_from_env();
        cyber_kv_cache_codec::note_config(kv_cfg);
        if (kv_cfg.requested) {
            if (!kv_cfg.valid) {
                SRV_ERR("cyber kv cache codec: op=prompt_save codec=env status=%s status_code=%d config_sha256=%s; keeping lossless pass-through\n",
                        kv_cfg.reason.c_str(), kv_cfg.status_code,
                        cyber_kv_cache_codec::config_sha_token(kv_cfg));
            } else if (cyber_kv_cache_codec::is_enabled(kv_cfg)) {
                const size_t raw_bytes = cur->data.size();
                std::vector<uint8_t> stored;
                std::string reason;
                if (cyber_kv_cache_codec::encode(cur->data, stored, &reason, kv_cfg)) {
                    const double ratio = cyber_kv_cache_codec::compression_ratio(raw_bytes, stored.size());
                    cur->data = std::move(stored);
                    SRV_WRN("cyber kv cache codec: op=prompt_save codec=%s raw_bytes=%zu stored_bytes=%zu ratio=%.4f status=OK config_sha256=%s\n",
                            cyber_kv_cache_codec::codec_name(kv_cfg.codec), raw_bytes,
                            cur->data.size(), ratio,
                            cyber_kv_cache_codec::config_sha_token(kv_cfg));
                } else {
                    SRV_ERR("cyber kv cache codec: op=prompt_save codec=%s raw_bytes=%zu status=%s config_sha256=%s (keeping raw state)\n",
                            cyber_kv_cache_codec::codec_name(kv_cfg.codec), raw_bytes, reason.c_str(),
                            cyber_kv_cache_codec::config_sha_token(kv_cfg));
                }
            }
        }
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens) {
        // Opt-in compressed prompt-cache storage: decode only the entry that
        // server_prompt_cache::load will select (same selection rule), so raw
        // and compressed entries never mix and defaults stay bit-identical.
        const auto kv_cfg = cyber_kv_cache_codec::config_from_env();
        cyber_kv_cache_codec::note_config(kv_cfg);
        if (kv_cfg.requested) {
            if (!kv_cfg.valid) {
                SLT_ERR(*this, "cyber kv cache codec: op=prompt_load codec=env status=%s status_code=%d config_sha256=%s; keeping lossless pass-through\n",
                        kv_cfg.reason.c_str(), kv_cfg.status_code,
                        cyber_kv_cache_codec::config_sha_token(kv_cfg));
            } else if (cyber_kv_cache_codec::is_enabled(kv_cfg)) {
                while (!prompt_cache.states.empty()) {
                    const int lcp_best = prompt.tokens.get_common_prefix(tokens);
                    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp_best) / prompt.tokens.size() : -1.0f;
                    float sim_best    = float(lcp_best) / tokens.size();
                    auto it_best = prompt_cache.states.end();
                    for (auto it = prompt_cache.states.begin(); it != prompt_cache.states.end(); ++it) {
                        const int lcp_cur = it->tokens.get_common_prefix(tokens);
                        const float f_keep_cur = float(lcp_cur) / it->tokens.size();
                        const float sim_cur    = float(lcp_cur) / tokens.size();
                        if (f_keep_cur < 0.25f) {
                            continue;
                        }
                        if (f_keep_best < f_keep_cur && sim_best < sim_cur) {
                            f_keep_best = f_keep_cur;
                            sim_best    = sim_cur;
                            it_best = it;
                        }
                    }
                    if (it_best == prompt_cache.states.end()) {
                        break;
                    }
                    std::vector<uint8_t> decoded;
                    std::string reason;
                    const size_t stored_bytes = it_best->data.size();
                    if (!cyber_kv_cache_codec::decode(it_best->data, decoded, &reason, kv_cfg)) {
                        SLT_ERR(*this, "cyber kv cache codec: op=prompt_load codec=%s stored_bytes=%zu status=%s config_sha256=%s; dropping cache entry\n",
                                cyber_kv_cache_codec::codec_name(kv_cfg.codec), stored_bytes, reason.c_str(),
                                cyber_kv_cache_codec::config_sha_token(kv_cfg));
                        prompt_cache.states.erase(it_best);
                        continue;
                    }
                    const size_t raw_bytes = decoded.size();
                    it_best->data = std::move(decoded);
                    SLT_WRN(*this, "cyber kv cache codec: op=prompt_load codec=%s raw_bytes=%zu stored_bytes=%zu ratio=%.4f status=OK config_sha256=%s\n",
                            cyber_kv_cache_codec::codec_name(kv_cfg.codec), raw_bytes, stored_bytes,
                            cyber_kv_cache_codec::compression_ratio(raw_bytes, stored_bytes),
                            cyber_kv_cache_codec::config_sha_token(kv_cfg));
                    break;
                }
            }
        }

        bool res = prompt_cache.load(prompt, tokens, ctx, id);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear(bool allow_processing) {
        if (!allow_processing) {
            GGML_ASSERT(!is_processing());
        }

        SLT_INF(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        llama_memory_seq_rm(llama_get_memory(ctx), id, -1, -1);
        prompt.tokens.clear();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // stats
    size_t n_sent_text = 0; // number of sent text character

    int64_t t_start_process_prompt;
    int64_t t_start_generation;

    double t_prompt_processing = 0.0; // ms
    double t_token_generation = 0.0;  // ms

    std::function<void(int /* id_slot */)> callback_on_release;

    // Speculative decoding stats
    int32_t n_draft_total = 0;      // Total draft tokens generated
    int32_t n_draft_accepted = 0;   // Draft tokens actually accepted

    // cyber-llama adaptive loop depth: requested n_loops for the next decode
    // step (0 = no decision yet / use configured base n_loops). Main-thread
    // owned like the rest of server_slot.
    int32_t cyber_adaptive_n_loops = 0;
    double  cyber_adaptive_last_entropy  = 0.0;
    double  cyber_adaptive_last_flatness = 0.0;
    double  cyber_adaptive_last_margin   = 0.0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        n_prompt_tokens_cache = 0;

        last_nl_pos    = 0;
        generated_text = "";
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        // clear speculative decoding stats
        n_draft_total = 0;
        n_draft_accepted = 0;

        // clear adaptive loop depth decision for the next task
        cyber_adaptive_n_loops = 0;
        cyber_adaptive_last_entropy  = 0.0;
        cyber_adaptive_last_flatness = 0.0;
        cyber_adaptive_last_margin   = 0.0;

        task_prev = std::move(task);
        task.reset();

        llama_set_sampler(ctx, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_INF(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
    // also we cannot split if the pooling would require any past tokens
    bool can_split() const {
        GGML_ASSERT(task);

        return
            !task->need_embd() ||
            (llama_get_memory(ctx) && llama_pooling_type(ctx) == LLAMA_POOLING_TYPE_LAST);
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        return task->type == other_slot.task->type && are_lora_equal(lora, other_slot.lora);
    }

    bool has_budget(const common_params & global_params) {
        GGML_ASSERT(task);

        if (task->params.n_predict == -1 && global_params.n_predict == -1) {
            return true; // limitless
        }

        n_remaining = -1;

        if (task->params.n_predict != -1) {
            n_remaining = task->params.n_predict - n_decoded;
        } else if (global_params.n_predict != -1) {
            n_remaining = global_params.n_predict - n_decoded;
        }

        return n_remaining > 0; // no budget
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        int n_draft_max = task->params.speculative.n_max;

        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        n_draft_max = std::min(n_draft_max, n_ctx - prompt.n_tokens() - 2);

        if (n_remaining > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        if (n_draft_max < task->params.speculative.n_min) {
            SLT_DBG(*this, "the max possible draft is too small: %d < %d - skipping speculative decoding\n", n_draft_max, task->params.speculative.n_min);
            n_draft_max = 0;
        }

        return n_draft_max;
    }

    void update_batch(llama_batch & batch) {
        const int n_draft_max = get_n_draft_max();
        if (n_draft_max > 0) {
            GGML_ASSERT(can_speculate());

            // generate draft tokens in speculative decoding mode
            // TODO: rework to have a single draft llama_context shared across all slots [TAG_SERVER_SPEC_REWORK]
            //       perform the speculative drafting for all sequences at the same time in a single batch
            const llama_tokens & tokens = prompt.tokens.get_text_tokens();

            const auto & params_spec = task->params.speculative;

            if (!spec_draft.empty()) {
                // we have a previous (partial) draft to reuse
                if (ctx_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
                    GGML_ASSERT(!spec_ckpt.empty());
                }
            } else {
                GGML_ASSERT(spec_i_batch.empty());

                // generate a new draft
                spec_draft = common_speculative_draft(spec.get(), params_spec, tokens, sampled);

                if (spec_draft.size() > (size_t) n_draft_max) {
                    SLT_WRN(*this, "draft size %d exceeds max %d, truncating\n", (int) spec_draft.size(), n_draft_max);
                    spec_draft.resize(n_draft_max);
                }

                if (spec_draft.size() < (size_t) params_spec.n_min) {
                    SLT_DBG(*this, "ignoring small draft: %d < %d\n", (int) spec_draft.size(), params_spec.n_min);
                    spec_draft.clear();
                }

                if (!spec_draft.empty() && ctx_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
                    const auto n_tokens = prompt.tokens.size();

                    spec_ckpt = server_get_checkpoint(ctx, this->id, n_tokens, -1, -1, /*compress=*/false);

                    SLT_DBG(*this, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %zu, size = %.3f MiB)\n",
                            spec_ckpt.pos_min, spec_ckpt.pos_max, n_tokens, (float) spec_ckpt.data.size() / 1024 / 1024);
                }
            }

            GGML_ASSERT(spec_draft.size() <= (size_t) n_draft_max);
        }

        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.n_tokens;

            common_batch_add(batch, sampled, prompt.tokens.pos_next(), { this->id }, true);

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.n_tokens);
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.n_tokens + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            common_batch_add(batch, sampled, pos0++, { this->id }, true);
            for (auto token : spec_draft) {
                common_batch_add(batch, token, pos0++, { this->id }, true);
            }
        }

        prompt.tokens.push_back(sampled);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used        =  ggml_time_us();
            t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            if (task->is_child()) {
                prompt_clear(false);
            }

            reset();

            callback_on_release(id);
        }
    }

    result_timings get_timings() const {
        result_timings timings;
        timings.cache_n = n_prompt_tokens_cache;

        timings.prompt_n            = n_prompt_tokens_processed;
        timings.prompt_ms           = t_prompt_processing;
        timings.prompt_per_token_ms = t_prompt_processing / n_prompt_tokens_processed;
        timings.prompt_per_second   = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        timings.predicted_n            = n_decoded;
        timings.predicted_ms           = t_token_generation;
        timings.predicted_per_token_ms = t_token_generation / n_decoded;
        timings.predicted_per_second   = 1e3 / t_token_generation * n_decoded;

        // Add speculative metrics
        if (n_draft_total > 0) {
            timings.draft_n          = n_draft_total;
            timings.draft_n_accepted = n_draft_accepted;
        }

        return timings;
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings() const {
        const double t_prompt        =       t_prompt_processing / n_prompt_tokens_processed;
        const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        const double t_gen        =       t_token_generation / n_decoded;
        const double n_gen_second = 1e3 / t_token_generation * n_decoded;

        SLT_INF(*this,
                "\n"
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_processing, n_prompt_tokens_processed, t_prompt, n_prompt_second,
                t_token_generation, n_decoded, t_gen, n_gen_second,
                t_prompt_processing + t_token_generation, n_prompt_tokens_processed + n_decoded);

        if (n_draft_total > 0) {
            const float draft_ratio = (float) n_draft_accepted / n_draft_total;
            SLT_CNT(*this,
                    "draft acceptance rate = %0.5f (%5d accepted / %5d generated)\n",
                    draft_ratio, n_draft_accepted, n_draft_total
            );
        }

        common_speculative_print_stats(spec.get());
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        if (cyber_adaptive_n_loops > 0) {
            res["cyber_adaptive_n_loops"] = cyber_adaptive_n_loops;
        }

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = {
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining},
                    {"n_decoded",      n_decoded},
                }
            };

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx, true);
                res["generated"] = generated_text.empty() ? debug_generated_text : generated_text;
            }
        }

        return res;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        llama_memory_seq_rm(llama_get_memory(ctx), other.id,     -1, -1);
        llama_memory_seq_cp(llama_get_memory(ctx), id, other.id, -1, -1);

        other.n_decoded   = n_decoded;
        other.n_remaining = n_remaining;
        other.i_batch     = i_batch;

        other.t_start_process_prompt    = t_start_process_prompt;
        other.t_prompt_processing       = t_prompt_processing;
        other.n_prompt_tokens_cache     = n_prompt_tokens_cache;
        other.n_prompt_tokens_processed = n_prompt_tokens_processed;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};



//
// server_metrics
//

struct server_metrics {
    int64_t t_start = 0;

    uint64_t n_prompt_tokens_processed_total = 0;
    uint64_t t_prompt_processing_total       = 0;
    uint64_t n_tokens_predicted_total        = 0;
    uint64_t t_tokens_generation_total       = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_prompt_tokens_processed = 0;
    uint64_t t_prompt_processing       = 0;

    uint64_t n_tokens_predicted  = 0;
    uint64_t t_tokens_generation = 0;

    uint64_t n_decode_total     = 0;
    uint64_t n_busy_slots_total = 0;

    void init() {
        t_start = ggml_time_us();
    }

    void on_prompt_eval(const server_slot & slot) {
        n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
        n_prompt_tokens_processed       += slot.n_prompt_tokens_processed;
        t_prompt_processing             += slot.t_prompt_processing;
        t_prompt_processing_total       += slot.t_prompt_processing;

        n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
    }

    void on_prediction(const server_slot & slot) {
        n_tokens_predicted_total   += slot.n_decoded;
        n_tokens_predicted         += slot.n_decoded;
        t_tokens_generation        += slot.t_token_generation;
        t_tokens_generation_total  += slot.t_token_generation;
    }

    void on_decoded(const std::vector<server_slot> & slots) {
        n_decode_total++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                n_busy_slots_total++;
            }
            n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }
    }

    void reset_bucket() {
        n_prompt_tokens_processed = 0;
        t_prompt_processing       = 0;
        n_tokens_predicted        = 0;
        t_tokens_generation       = 0;
    }
};


//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model = nullptr;
    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;

    // Cyber attention-KV seam / resident compressed storage telemetry snapshot
    // (safe when the context is null or sleeping; returns zeroed stats).
    llama_cyber_kv_seam_stats cyber_kv_seam_stats() const {
        llama_cyber_kv_seam_stats st {};
        if (ctx != nullptr) {
            llama_cyber_internal::kv_seam_stats(ctx, &st);
        }
        return st;
    }

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    // cyber-llama opt-in server reasoning / request-lifecycle wiring (R416 +
    // R295). Null until load_model() initializes it; when the feature is not
    // opted in every gate is a no-op Allow and the request path is unchanged.
    std::unique_ptr<cyber_llama::server_wiring::Runtime> cyber_wiring;

    // cyber-llama adaptive loop depth telemetry (thread-safe: decode thread
    // writes, HTTP /metrics thread reads). Defaults are the disabled state.
    std::atomic<int32_t>  cyber_adaptive_enabled{0};
    std::atomic<uint64_t> cyber_adaptive_decisions_total{0};
    std::atomic<uint64_t> cyber_adaptive_decisions_ok{0};
    std::atomic<uint64_t> cyber_adaptive_fallbacks_total{0};
    std::atomic<uint64_t> cyber_adaptive_apply_total{0};
    std::atomic<int32_t>  cyber_adaptive_last_n_loops{1};
    std::atomic<int32_t>  cyber_adaptive_min_loops{1};
    std::atomic<int32_t>  cyber_adaptive_max_loops{1};

    // cyber-llama DoLa-on-Loops telemetry (thread-safe; defaults disabled).
    std::atomic<int32_t>  cyber_dola_requested{0};
    std::atomic<int32_t>  cyber_dola_enabled{0};
    std::atomic<int32_t>  cyber_dola_cross_pass_available{0};
    std::atomic<uint64_t> cyber_dola_attempts_total{0};
    std::atomic<uint64_t> cyber_dola_applied_total{0};
    std::atomic<uint64_t> cyber_dola_unavailable_total{0};
    std::atomic<uint64_t> cyber_dola_fallbacks_total{0};
    std::atomic<uint64_t> cyber_dola_top_changed_total{0};
    std::atomic<double>   cyber_dola_beta{kCyberDolaDefaultBeta};
    std::atomic<double>   cyber_dola_plausibility_alpha{kCyberDolaDefaultAlpha};
    std::atomic<double>   cyber_dola_kl_max{kCyberDolaDefaultKlMax};
    std::atomic<double>   cyber_dola_last_kl{0.0};
    std::atomic<double>   cyber_dola_last_entropy_after{0.0};
    std::atomic<int32_t>  cyber_dola_unavailable_logged{0};
    std::atomic<int32_t>  cyber_dola_gate_code{static_cast<int32_t>(cyber_dola_gate_status::NotRequested)};
    std::atomic<int32_t>  cyber_dola_shallow_pass{kCyberDolaDefaultShallowPass};
    std::atomic<int32_t>  cyber_dola_shallow_status{-1};
    std::atomic<uint64_t> cyber_dola_backend_sampling_skips_total{0};
    std::atomic<uint64_t> cyber_dola_backend_disabled_total{0};
    std::atomic<uint64_t> cyber_dola_adaptive_below_shallow_total{0};
    std::atomic<uint64_t> cyber_dola_capture_disarmed_total{0};

    // cyber-llama loop overhead telemetry (decode thread samples the ABI v7
    // loop counters; /metrics reads the atomics).
    std::atomic<int32_t>  cyber_loop_mode{0};
    std::atomic<int32_t>  cyber_loop_n_loops{1};
    std::atomic<int32_t>  cyber_loop_native_supported{0};
    std::atomic<int32_t>  cyber_loop_core_evals{1};
    std::atomic<uint64_t> cyber_loop_core_passes_total{0};
    std::atomic<uint64_t> cyber_loop_core_passes_last_decode{0};
    std::atomic<uint64_t> cyber_loop_core_passes_max_decode{0};
    std::atomic<uint64_t> cyber_loop_decode_samples_total{0};
    std::atomic<uint64_t> cyber_loop_core_passes_sum{0};
    uint64_t              cyber_loop_core_passes_seen = 0; // decode thread only

    // final-response diagnostics (invalid UTF-8 / 1-token EOS empties).
    std::atomic<uint64_t> cyber_output_utf8_replaced_bytes_total{0};
    std::atomic<uint64_t> cyber_output_utf8_sanitized_responses_total{0};
    std::atomic<uint64_t> cyber_empty_eos_responses_total{0};

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx = nullptr;

    llama_batch batch {};

    llama_model_ptr model_dft;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // slots / clients
    std::vector<server_slot> slots;

    int slots_debug = 0;
    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    struct cyber_adaptive_depth_state {
        bool    env_requested   = false;
        bool    enabled         = false;
        int32_t mode            = 0;
        int32_t base_n_loops    = 1;
        int32_t min_loops       = 1;
        int32_t max_loops       = 1;
        int32_t core_start      = -1;
        int32_t core_end        = -1;
        float   alpha_0         = 0.35f;
        float   decay_gamma     = 0.65f;
        bool    norm_match      = true;
        bool    hybrid_attn_only = true;
        bool    native_supported = false;
        int32_t applied_n_loops = 1;
    };

    cyber_adaptive_depth_state cyber_adaptive;

    struct cyber_dola_state {
        bool   env_requested         = false;
        bool   enabled               = false; // armed hook (sampling seam active)
        bool   cross_pass_available  = false; // shallow pass logits available?
        int32_t shallow_pass         = kCyberDolaDefaultShallowPass;
        double beta                  = kCyberDolaDefaultBeta;
        double plausibility_alpha    = kCyberDolaDefaultAlpha;
        double kl_max                = kCyberDolaDefaultKlMax;
    };

    cyber_dola_state cyber_dola;

    json json_webui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    void destroy() {
        llama_init.reset();

        ctx = nullptr;
        model = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;

        for (server_slot & slot : slots) {
            if (slot.can_speculate()) {
                slot.spec.reset();
            }
        }

        llama_batch_free(batch);
    }

    // -- cyber-llama adaptive loop depth ------------------------------------

    void cyber_adaptive_init() {
        cyber_adaptive = cyber_adaptive_depth_state{};

        auto & st = cyber_adaptive;
        st.env_requested = cyber_adaptive_env_is_one("CYBER_LLAMA_ADAPTIVE_DEPTH");

        cyber_adaptive_enabled.store(0);
        cyber_adaptive_min_loops.store(1);
        cyber_adaptive_max_loops.store(1);
        cyber_adaptive_last_n_loops.store(1);

        if (!st.env_requested) {
            // default: completely inert, no telemetry / loop-config side effects
            return;
        }

        auto disable = [&](const char * reason) {
            st.enabled = false;
            cyber_adaptive_enabled.store(0);
            SRV_WRN("cyber adaptive depth disabled (%s); keeping configured loop config\n", reason);
        };

        if (!ctx || !vocab) {
            disable("NODATA:cyber-adaptive-depth-no-context");
            return;
        }

        int32_t  mode = 0;
        int32_t  n_loops = 1;
        int32_t  core_start = -1;
        int32_t  core_end = -1;
        int32_t  native_supported = 0;
        uint64_t total_core_passes = 0;
        const int32_t trc = cyber_llama_get_loop_telemetry(
                ctx, &mode, &n_loops, &core_start, &core_end,
                &native_supported, &total_core_passes);
        (void) total_core_passes;

        if (trc != 0) {
            disable("NODATA:cyber-adaptive-depth-loop-telemetry-failed");
            return;
        }

        st.mode             = mode;
        st.base_n_loops     = std::max(1, std::min(8, n_loops));
        st.core_start       = core_start;
        st.core_end         = core_end;
        st.native_supported = native_supported != 0;

        // Mirror the base alpha/gamma that llama_context seeded from env.
        {
            float parsed = 0.0f;
            const char * env_alpha = std::getenv("CYBER_LLAMA_LOOP_ALPHA");
            if (env_alpha && *env_alpha != '\0' && cyber_adaptive_parse_float(env_alpha, parsed) &&
                parsed > 0.0f && parsed <= 1.0f) {
                st.alpha_0 = parsed;
            }
            const char * env_gamma = std::getenv("CYBER_LLAMA_LOOP_GAMMA");
            if (env_gamma && *env_gamma != '\0' && cyber_adaptive_parse_float(env_gamma, parsed) &&
                parsed > 0.0f && parsed <= 1.0f) {
                st.decay_gamma = parsed;
            }
        }

        if (st.mode == 0 || !st.native_supported) {
            disable("NODATA:cyber-adaptive-depth-requires-enabled-native-loop-mode");
            return;
        }

        int32_t min_loops = 1;
        int32_t max_loops = st.base_n_loops;
        bool bounds_error = false;

        const char * env_min = cyber_adaptive_getenv_first(
                "CYBER_LLAMA_ADAPTIVE_MIN_LOOPS",
                "CYBER_LLAMA_ADAPTIVE_MIN_PASSES",
                "CYBER_LLAMA_LOOP_MIN_PASSES",
                "CYBER_LLAMA_LOOP_MIN");
        if (env_min) {
            int32_t v = 0;
            if (!cyber_adaptive_parse_int(env_min, v)) {
                bounds_error = true;
            } else {
                min_loops = std::max(1, std::min(8, v));
            }
        }

        const char * env_max = cyber_adaptive_getenv_first(
                "CYBER_LLAMA_ADAPTIVE_MAX_LOOPS",
                "CYBER_LLAMA_ADAPTIVE_MAX_PASSES",
                "CYBER_LLAMA_LOOP_MAX_PASSES",
                "CYBER_LLAMA_LOOP_MAX");
        if (env_max) {
            int32_t v = 0;
            if (!cyber_adaptive_parse_int(env_max, v)) {
                bounds_error = true;
            } else {
                max_loops = std::max(1, std::min(8, v));
            }
        }

        if (bounds_error || min_loops > max_loops) {
            disable("NODATA:cyber-adaptive-depth-invalid-bounds-env");
            return;
        }

        st.min_loops = min_loops;
        st.max_loops = max_loops;
        st.enabled   = true;
        st.applied_n_loops = st.base_n_loops;

        cyber_adaptive_enabled.store(1);
        cyber_adaptive_min_loops.store(st.min_loops);
        cyber_adaptive_max_loops.store(st.max_loops);
        cyber_adaptive_last_n_loops.store(st.applied_n_loops);

        SRV_INF("cyber adaptive depth enabled: mode=%d base_n_loops=%d min_loops=%d max_loops=%d core=[%d,%d) alpha_0=%.3f gamma=%.3f\n",
                st.mode, st.base_n_loops, st.min_loops, st.max_loops,
                st.core_start, st.core_end, st.alpha_0, st.decay_gamma);
    }

    // -- cyber-llama loop overhead telemetry --------------------------------

    bool cyber_loop_query_telemetry(int32_t & mode, int32_t & n_loops,
                                    int32_t & native_supported, uint64_t & total_core_passes) {
        mode = 0;
        n_loops = 1;
        native_supported = 0;
        total_core_passes = 0;
        if (!ctx) {
            return false;
        }
        int32_t  core_start = -1;
        int32_t  core_end   = -1;
        const int32_t rc = cyber_llama_get_loop_telemetry(
                ctx, &mode, &n_loops, &core_start, &core_end,
                &native_supported, &total_core_passes);
        return rc == 0;
    }

    void cyber_loop_telemetry_init() {
        cyber_loop_mode.store(0);
        cyber_loop_n_loops.store(1);
        cyber_loop_native_supported.store(0);
        cyber_loop_core_evals.store(1);
        cyber_loop_core_passes_total.store(0);
        cyber_loop_core_passes_last_decode.store(0);
        cyber_loop_core_passes_max_decode.store(0);
        cyber_loop_decode_samples_total.store(0);
        cyber_loop_core_passes_sum.store(0);
        cyber_loop_core_passes_seen = 0;

        int32_t  mode = 0;
        int32_t  n_loops = 1;
        int32_t  native_supported = 0;
        uint64_t total_core_passes = 0;
        if (!cyber_loop_query_telemetry(mode, n_loops, native_supported, total_core_passes)) {
            return;
        }
        cyber_loop_mode.store(mode);
        cyber_loop_n_loops.store(n_loops);
        cyber_loop_native_supported.store(native_supported);
        cyber_loop_core_evals.store(cyber_loop_core_evaluations(mode, n_loops));
        cyber_loop_core_passes_total.store(total_core_passes);
        cyber_loop_core_passes_seen = total_core_passes;
    }

    // Called on the decode thread after each successful llama_decode(). The
    // ABI counter is plain uint64 owned by the decode thread, so it is read
    // here and published through atomics for the HTTP /metrics thread.
    void cyber_loop_telemetry_sample() {
        int32_t  mode = 0;
        int32_t  n_loops = 1;
        int32_t  native_supported = 0;
        uint64_t total_core_passes = 0;
        if (!cyber_loop_query_telemetry(mode, n_loops, native_supported, total_core_passes)) {
            return;
        }

        const uint64_t prev  = cyber_loop_core_passes_seen;
        cyber_loop_core_passes_seen = total_core_passes;
        const uint64_t delta = total_core_passes >= prev ? total_core_passes - prev : 0;

        cyber_loop_mode.store(mode);
        cyber_loop_n_loops.store(n_loops);
        cyber_loop_native_supported.store(native_supported);
        cyber_loop_core_evals.store(cyber_loop_core_evaluations(mode, n_loops));
        cyber_loop_core_passes_total.store(total_core_passes);
        cyber_loop_core_passes_last_decode.store(delta);

        uint64_t prev_max = cyber_loop_core_passes_max_decode.load(std::memory_order_relaxed);
        while (delta > prev_max &&
               !cyber_loop_core_passes_max_decode.compare_exchange_weak(
                       prev_max, delta, std::memory_order_relaxed)) {
        }

        cyber_loop_decode_samples_total.fetch_add(1, std::memory_order_relaxed);
        cyber_loop_core_passes_sum.fetch_add(delta, std::memory_order_relaxed);
    }

    // -- cyber-llama DoLa-on-Loops (server sampling seam) -------------------

    void cyber_dola_init() {
        cyber_dola = cyber_dola_state{};
        cyber_dola_requested.store(0);
        cyber_dola_enabled.store(0);
        cyber_dola_cross_pass_available.store(0);
        cyber_dola_attempts_total.store(0);
        cyber_dola_applied_total.store(0);
        cyber_dola_unavailable_total.store(0);
        cyber_dola_fallbacks_total.store(0);
        cyber_dola_top_changed_total.store(0);
        cyber_dola_last_kl.store(0.0);
        cyber_dola_last_entropy_after.store(0.0);
        cyber_dola_unavailable_logged.store(0);
        cyber_dola_gate_code.store(static_cast<int32_t>(cyber_dola_gate_status::NotRequested));
        cyber_dola_shallow_pass.store(kCyberDolaDefaultShallowPass);
        cyber_dola_shallow_status.store(-1);
        cyber_dola_backend_sampling_skips_total.store(0);
        cyber_dola_backend_disabled_total.store(0);
        cyber_dola_adaptive_below_shallow_total.store(0);
        cyber_dola_capture_disarmed_total.store(0);
        cyber_dola_beta.store(kCyberDolaDefaultBeta);
        cyber_dola_plausibility_alpha.store(kCyberDolaDefaultAlpha);
        cyber_dola_kl_max.store(kCyberDolaDefaultKlMax);

        cyber_dola.env_requested = cyber_adaptive_env_is_one("CYBER_LLAMA_DOLA");
        if (!cyber_dola.env_requested) {
            return; // default off: completely inert, bit-identical behavior
        }
        cyber_dola_requested.store(1);

        auto disable = [&](cyber_dola_gate_status status, const char * reason) {
            cyber_dola.enabled = false;
            cyber_dola_enabled.store(0);
            cyber_dola_gate_code.store(static_cast<int32_t>(status));
            SRV_WRN("cyber dola disabled (%s); sampling stays on deep logits\n", reason);
        };

        double parsed = 0.0;
        const char * env_beta = std::getenv("CYBER_LLAMA_DOLA_BETA");
        if (env_beta && *env_beta != '\0') {
            if (!cyber_dola_parse_double(env_beta, parsed) || parsed < 0.0 || parsed > 2.0) {
                disable(cyber_dola_gate_status::InvalidEnv, "NODATA:dola-invalid-beta-env");
                return;
            }
            cyber_dola.beta = parsed;
        }

        const char * env_alpha = cyber_adaptive_getenv_first(
                "CYBER_LLAMA_DOLA_PLAUSIBILITY_ALPHA",
                "CYBER_LLAMA_DOLA_ALPHA",
                nullptr, nullptr);
        if (env_alpha) {
            if (!cyber_dola_parse_double(env_alpha, parsed) || parsed < 0.0 || parsed > 1.0) {
                disable(cyber_dola_gate_status::InvalidEnv, "NODATA:dola-invalid-plausibility-alpha-env");
                return;
            }
            cyber_dola.plausibility_alpha = parsed;
        }

        const char * env_kl = std::getenv("CYBER_LLAMA_DOLA_KL_MAX");
        if (env_kl && *env_kl != '\0') {
            if (!cyber_dola_parse_double(env_kl, parsed) || parsed < 0.0 || parsed > 5.0) {
                disable(cyber_dola_gate_status::InvalidEnv, "NODATA:dola-invalid-kl-max-env");
                return;
            }
            cyber_dola.kl_max = parsed;
        }

        const char * env_shallow = std::getenv("CYBER_LLAMA_DOLA_SHALLOW_PASS");
        if (env_shallow && *env_shallow != '\0') {
            int32_t sp = 0;
            if (!cyber_adaptive_parse_int(env_shallow, sp) || sp < 1 || sp > 7) {
                disable(cyber_dola_gate_status::InvalidEnv, "NODATA:dola-invalid-shallow-pass-env");
                return;
            }
            cyber_dola.shallow_pass = sp;
        }
        cyber_dola_shallow_pass.store(cyber_dola.shallow_pass);

        if (!ctx || !vocab) {
            disable(cyber_dola_gate_status::NoContext, "NODATA:dola-no-context");
            return;
        }

        int32_t  mode = 0;
        int32_t  n_loops = 1;
        int32_t  native_supported = 0;
        uint64_t total_core_passes = 0;
        if (!cyber_loop_query_telemetry(mode, n_loops, native_supported, total_core_passes)) {
            disable(cyber_dola_gate_status::LoopTelemetryFailed, "NODATA:dola-loop-telemetry-failed");
            return;
        }

        const cyber_dola_gate_status gate =
                cyber_dola_gate(mode, n_loops, native_supported, cyber_dola.shallow_pass);
        if (gate != cyber_dola_gate_status::Armed) {
            disable(gate, cyber_dola_gate_reason(gate));
            return;
        }

        const int32_t cfg_rc = llama_cyber_internal::dola_shallow_configure(
                ctx, 1, cyber_dola.shallow_pass);
        if (cfg_rc != 0) {
            if (cfg_rc == -3) {
                disable(cyber_dola_gate_status::ShallowPassInvalid, "NODATA:dola-shallow-pass-invalid");
            } else {
                disable(cyber_dola_gate_status::ShallowCaptureUnavailable, "NODATA:dola-shallow-capture-unavailable");
            }
            return;
        }

        // Capture is armed in the graph; actual shallow logits availability is
        // observed on the next decode (set in apply_before_sample).
        cyber_dola.cross_pass_available = false;
        cyber_dola.enabled              = true;

        cyber_dola_enabled.store(1);
        cyber_dola_cross_pass_available.store(0);
        cyber_dola_gate_code.store(static_cast<int32_t>(cyber_dola_gate_status::Armed));
        cyber_dola_shallow_status.store(-1);
        cyber_dola_beta.store(cyber_dola.beta);
        cyber_dola_plausibility_alpha.store(cyber_dola.plausibility_alpha);
        cyber_dola_kl_max.store(cyber_dola.kl_max);

        SRV_INF("cyber dola armed (beta=%.3f alpha=%.3f kl_max=%.3f, loop mode=%d n_loops=%d, shallow_pass=%d); shallow logits materialize on next decode\n",
                cyber_dola.beta, cyber_dola.plausibility_alpha, cyber_dola.kl_max,
                mode, n_loops, cyber_dola.shallow_pass);
    }

    // -- cyber-llama server reasoning / lifecycle wiring (opt-in) -----------
    //
    // Default OFF: no CYBER_LLAMA_SERVER_REASONING* / *_SCHEDULER* env means
    // every gate is a no-op Allow. Invalid opt-in config is retained as a
    // fail-closed Runtime whose every gate returns the typed config error.
    void cyber_wiring_init() {
        using cyber_llama::server_wiring::Mode;
        using cyber_llama::server_wiring::Runtime;

        cyber_llama::server_wiring::Config cfg =
            cyber_llama::server_wiring::config_from_env();

        // Mirror the existing sleep-window guard's local hour / quiet-hours
        // decision into the scheduler's sleep gate. rc >= 0 means the guard
        // would let the request through (outside the window, dev mode or the
        // explicit one-shot override), so the mirrored gate may too.
        {
            int32_t local_hour = -1;
            int32_t in_window = 0;
            char reason[128] = {};
            const int32_t rc = cyber_llama_check_sleep_window(
                    -1, -1, 0, &local_hour, &in_window, reason, sizeof(reason));
            if (local_hour >= 0 && local_hour <= 23) {
                cfg.local_hour = static_cast<uint32_t>(local_hour);
            }
            cfg.allow_quiet_hours = rc >= 0;
        }

        cyber_wiring = std::make_unique<Runtime>(cfg);
        const uint64_t now_ms = static_cast<uint64_t>(ggml_time_us() / 1000);
        cyber_wiring->start(now_ms, params_base.model.path);
        const auto & effective = cyber_wiring->config();

        if (!effective.valid) {
            SRV_ERR("cyber server wiring fail-closed: %s (reasoning=%s scheduler=%d)\n",
                    effective.error.c_str(),
                    cyber_llama::server_wiring::mode_name(effective.mode),
                    effective.scheduler_enabled ? 1 : 0);
        } else if (effective.mode != Mode::Off ||
                   effective.scheduler_enabled) {
            SRV_INF("cyber server wiring enabled: reasoning=%s scheduler=%d "
                    "config_sha256=%.16s\n",
                    cyber_llama::server_wiring::mode_name(effective.mode),
                    effective.scheduler_enabled ? 1 : 0,
                    effective.sha256.c_str());
        }
    }

    void cyber_dola_apply_before_sample(server_slot & slot, int32_t tok_idx) {
        if (!cyber_dola.enabled || !ctx || tok_idx < 0) {
            return;
        }

        const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
        if (n_vocab <= 0) {
            cyber_dola_fallbacks_total.fetch_add(1);
            return;
        }

        // Backend sampler already selected the token from its own candidate
        // slice; CPU-side logit contrast cannot alter that selection. The
        // server disables backend sampling when DoLa is armed, so this only
        // fires for requests that force it on.
        if (llama_get_sampled_token_ith(ctx, tok_idx) != LLAMA_TOKEN_NULL) {
            cyber_dola_backend_sampling_skips_total.fetch_add(1);
            cyber_dola_fallbacks_total.fetch_add(1);
            return;
        }

        float * logits = llama_get_logits_ith(ctx, tok_idx);
        if (!logits) {
            cyber_dola_fallbacks_total.fetch_add(1);
            return;
        }

        cyber_dola_attempts_total.fetch_add(1);

        // Read-only shallow-pass logits tap from the looped graph (same batch,
        // no extra decode, no KV/recurrent corruption). Unavailable on
        // unsupported head/arch or when adaptive depth dropped below the
        // configured shallow pass: fail closed to deep logits honestly.
        const float * logits_shallow = llama_cyber_internal::dola_shallow_logits_ith(ctx, tok_idx);
        if (!logits_shallow) {
            cyber_dola.cross_pass_available = false;
            cyber_dola_cross_pass_available.store(0);
            cyber_dola_unavailable_total.fetch_add(1);
            const int32_t tap_status = llama_cyber_internal::dola_shallow_status(ctx);
            cyber_dola_shallow_status.store(tap_status);
            if (cyber_dola_unavailable_logged.exchange(1) == 0) {
                SLT_WRN(slot, "cyber dola NODATA:dola-cross-pass-unavailable: no shallow-pass logits (tap_status=%d); sampling deep logits unchanged (beta=%.3f alpha=%.3f kl_max=%.3f shallow_pass=%d)\n",
                        tap_status, cyber_dola.beta, cyber_dola.plausibility_alpha,
                        cyber_dola.kl_max, cyber_dola.shallow_pass);
            }
            // Structural tap failure (-3/-4/-5) cannot recover in this
            // context: disarm the graph capture so the unused shallow lm_head
            // stops costing compute on every decode. -2 (adaptive depth
            // temporarily below the shallow pass) stays armed for recovery.
            if (tap_status != -2 && tap_status != -1) {
                const int32_t disarm_rc = llama_cyber_internal::dola_shallow_configure(
                        ctx, 0, cyber_dola.shallow_pass);
                cyber_dola.enabled = false;
                cyber_dola_enabled.store(0);
                cyber_dola_gate_code.store(static_cast<int32_t>(cyber_dola_gate_status::ShallowCaptureUnavailable));
                if (disarm_rc == 0) {
                    cyber_dola_capture_disarmed_total.fetch_add(1, std::memory_order_relaxed);
                }
                SLT_WRN(slot, "cyber dola disarmed shallow capture (tap_status=%d disarm_rc=%d); gate=NODATA:dola-shallow-capture-unavailable\n",
                        tap_status, disarm_rc);
            }
            return;
        }

        if (logits_shallow == logits) {
            cyber_dola.cross_pass_available = false;
            cyber_dola_cross_pass_available.store(0);
            cyber_dola_shallow_status.store(llama_cyber_internal::dola_shallow_status(ctx));
            cyber_dola_unavailable_total.fetch_add(1);
            return;
        }

        if (!cyber_dola.cross_pass_available) {
            cyber_dola.cross_pass_available = true;
            cyber_dola_cross_pass_available.store(1);
        }

        double  kl = 0.0;
        double  ent = 0.0;
        int32_t top_changed = 0;
        // out_logits aliases the deep row: apply_loop_contrast_guarded() computes
        // into its own scratch buffer, runs every finite/mask/KL guard, and only
        // then copies the result, so this is alias-safe and drops the previous
        // per-token std::vector + memcpy.
        const int32_t rc = cyber_llama::beyond_ar::apply_loop_contrast_guarded(
                logits, logits_shallow, n_vocab,
                cyber_dola.beta, cyber_dola.plausibility_alpha, cyber_dola.kl_max,
                logits, &kl, &ent, &top_changed);
        if (rc == 0) {
            cyber_dola_shallow_status.store(0);
            cyber_dola_applied_total.fetch_add(1);
            if (top_changed != 0) {
                cyber_dola_top_changed_total.fetch_add(1);
            }
            cyber_dola_last_kl.store(kl);
            cyber_dola_last_entropy_after.store(ent);
            SLT_DBG(slot, "cyber dola applied: beta=%.3f alpha=%.3f kl=%.6f entropy_after=%.6f top_changed=%d\n",
                    cyber_dola.beta, cyber_dola.plausibility_alpha, kl, ent, top_changed);
        } else if (rc == -2) {
            cyber_dola.cross_pass_available = false;
            cyber_dola_cross_pass_available.store(0);
            cyber_dola_shallow_status.store(llama_cyber_internal::dola_shallow_status(ctx));
            cyber_dola_unavailable_total.fetch_add(1);
        } else {
            cyber_dola_fallbacks_total.fetch_add(1);
            if (cyber_dola_unavailable_logged.exchange(1) == 0) {
                SLT_WRN(slot, "cyber dola fallback rc=%d (NODATA:dola-contrast-rejected); sampling deep logits unchanged\n", rc);
            }
        }
    }

    void cyber_adaptive_update_slot(server_slot & slot, int32_t tok_idx) {
        if (!cyber_adaptive.enabled || !ctx) {
            return;
        }

        const auto & st = cyber_adaptive;

        const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;

        const float * logits = nullptr;
        int32_t       n_logits = 0;

        // Prefer backend-sampled logits when present (count may be a candidate
        // subset), otherwise use the full raw logits row for this output.
        const float * sampled_logits = tok_idx >= 0 ? llama_get_sampled_logits_ith(ctx, tok_idx) : nullptr;
        if (sampled_logits) {
            const uint32_t count = llama_get_sampled_logits_count_ith(ctx, tok_idx);
            if (count > 0 && count <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
                logits   = sampled_logits;
                n_logits = static_cast<int32_t>(count);
            }
        } else if (tok_idx >= 0) {
            const float * raw_logits = llama_get_logits_ith(ctx, tok_idx);
            if (raw_logits && n_vocab > 0) {
                logits   = raw_logits;
                n_logits = n_vocab;
            }
        }

        const cyber_adaptive_stats stats = cyber_compute_adaptive_stats(logits, n_logits);

        int32_t n_loops = st.base_n_loops;
        bool    decided_ok = false;

        if (stats.valid) {
            int32_t decided = st.base_n_loops;
            const int32_t rc = cyber_llama_decide_adaptive_depth(
                    stats.entropy, stats.flatness, stats.margin,
                    st.min_loops, st.max_loops, &decided);
            if (rc == 0 && decided >= st.min_loops && decided <= st.max_loops) {
                n_loops    = decided;
                decided_ok = true;
            }
        }

        if (!decided_ok) {
            // Any error / non-finite / missing logits fail safe to the
            // configured base loop count.
            n_loops = st.base_n_loops;
        }

        slot.cyber_adaptive_n_loops      = n_loops;
        slot.cyber_adaptive_last_entropy  = stats.entropy;
        slot.cyber_adaptive_last_flatness = stats.flatness;
        slot.cyber_adaptive_last_margin   = stats.margin;

        cyber_adaptive_decisions_total.fetch_add(1);
        if (decided_ok) {
            cyber_adaptive_decisions_ok.fetch_add(1);
        } else {
            cyber_adaptive_fallbacks_total.fetch_add(1);
        }
        cyber_adaptive_last_n_loops.store(n_loops);

        SLT_DBG(slot, "cyber adaptive depth: entropy=%.6f flatness=%.6f margin=%.6f min=%d max=%d base=%d -> n_loops=%d (%s)\n",
                stats.entropy, stats.flatness, stats.margin,
                st.min_loops, st.max_loops, st.base_n_loops, n_loops,
                decided_ok ? "ok" : "fallback");
    }

    int32_t cyber_adaptive_target_loops() const {
        const auto & st = cyber_adaptive;
        int32_t target = 0;

        // The llama_context loop config is context-global (shared by slots),
        // while decisions are per-slot. For the common single-generating-slot
        // case this is exact; with concurrent generating slots, use the
        // maximum requested depth (conservative, deterministic, fail-safe).
        for (const auto & slot : slots) {
            if (slot.is_processing() && slot.state == SLOT_STATE_GENERATING && slot.cyber_adaptive_n_loops > 0) {
                target = std::max(target, slot.cyber_adaptive_n_loops);
            }
        }

        if (target <= 0) {
            target = st.base_n_loops;
        }
        return std::max(1, std::min(8, target));
    }

    void cyber_adaptive_apply_before_decode() {
        if (!cyber_adaptive.enabled || !ctx) {
            return;
        }

        const auto & st = cyber_adaptive;
        const int32_t want = cyber_adaptive_target_loops();

        if (want == st.applied_n_loops) {
            return;
        }

        // DoLa's shallow pass must stay strictly below the configured loop
        // depth; record (but do not silently override) adaptive decisions that
        // would make the armed DoLa tap unavailable for the next decode.
        if (cyber_dola.enabled && want <= cyber_dola.shallow_pass) {
            cyber_dola_adaptive_below_shallow_total.fetch_add(1, std::memory_order_relaxed);
            SRV_WRN("cyber adaptive depth n_loops=%d <= dola shallow_pass=%d; DoLa will report NODATA for this decode\n",
                    want, cyber_dola.shallow_pass);
        }

        auto apply_loops = [&](int32_t n_loops) -> int32_t {
            return cyber_llama_set_loop_config(
                    ctx,
                    st.mode,
                    n_loops,
                    st.core_start,
                    st.core_end,
                    st.alpha_0,
                    st.decay_gamma,
                    st.norm_match ? 1 : 0,
                    st.hybrid_attn_only ? 1 : 0);
        };

        cyber_adaptive_apply_total.fetch_add(1);

        int32_t rc = apply_loops(want);
        if (rc == 0) {
            cyber_adaptive.applied_n_loops = want;
            cyber_adaptive_last_n_loops.store(want);
            SRV_DBG("cyber adaptive depth applied: n_loops=%d (base=%d min=%d max=%d)\n",
                    want, st.base_n_loops, st.min_loops, st.max_loops);
            return;
        }

        cyber_adaptive_fallbacks_total.fetch_add(1);
        SRV_ERR("cyber adaptive depth apply failed: rc=%d want=%d base=%d; fail-safe to configured loops\n",
                rc, want, st.base_n_loops);

        if (want != st.base_n_loops) {
            rc = apply_loops(st.base_n_loops);
            if (rc == 0) {
                cyber_adaptive.applied_n_loops = st.base_n_loops;
                cyber_adaptive_last_n_loops.store(st.base_n_loops);
                return;
            }
            SRV_ERR("cyber adaptive depth fallback failed: rc=%d base=%d; disabling adaptive depth\n",
                    rc, st.base_n_loops);
        }

        cyber_adaptive.enabled = false;
        cyber_adaptive_enabled.store(0);
    }

    void slot_save_and_clear(server_slot & slot) {
        if (slot.prompt.n_tokens() == 0) {
            return;
        }
        SLT_INF(slot, "%s", "saving idle slot to prompt cache\n");
        SLT_DBG(slot, "%s", "__TEST_TAG_CLEAR_IDLE_SLOT__\n");
        slot.prompt_save(*prompt_cache);
        slot.prompt_clear(false);
        prompt_cache->update();
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        bool is_resume = sleeping;

        SRV_INF("loading model '%s'\n", params.model.path.c_str());

        params_base = params;

        llama_init = common_init_from_params(params_base);

        model = llama_init->model();
        ctx   = llama_init->context();

        if (model == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model);

        n_ctx = llama_n_ctx(ctx);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        // Opt-in cyber-llama adaptive loop depth (inert unless
        // CYBER_LLAMA_ADAPTIVE_DEPTH=1).
        cyber_loop_telemetry_init();
        cyber_adaptive_init();

        // Opt-in cyber-llama DoLa-on-Loops sampling seam (inert unless
        // CYBER_LLAMA_DOLA=1).
        cyber_dola_init();

        // Opt-in cyber-llama server reasoning / request-lifecycle wiring
        // (inert unless CYBER_LLAMA_SERVER_REASONING / _SCHEDULER is set).
        cyber_wiring_init();

        // Opt-in cyber-llama prompt-cache / checkpoint storage codec (inert
        // unless CYBER_LLAMA_KV_CACHE_CODEC is set to a non-lossless value).
        {
            const auto kv_cfg = cyber_kv_cache_codec::config_from_env();
            cyber_kv_cache_codec::note_config(kv_cfg);
            if (kv_cfg.requested) {
                if (!kv_cfg.valid) {
                    SRV_ERR("cyber kv cache codec disabled: %s %s; keeping lossless pass-through\n",
                            kv_cfg.reason.c_str(),
                            cyber_kv_cache_codec::config_log_fields(kv_cfg).c_str());
                } else {
                    SRV_WRN("cyber kv cache codec: codec=%s enabled=%d (lossless default) %s\n",
                            cyber_kv_cache_codec::codec_name(kv_cfg.codec),
                            cyber_kv_cache_codec::is_enabled(kv_cfg) ? 1 : 0,
                            cyber_kv_cache_codec::config_log_fields(kv_cfg).c_str());
                }
            }
        }

        // Opt-in cyber attention-KV seam / resident compressed storage flags
        // (validated fail-closed in llama_kv_cache; logged here for server ops).
        {
            const char * res_codec  = std::getenv("CYBER_LLAMA_KV_RESIDENT_CODEC");
            const char * seam_codec = std::getenv("CYBER_LLAMA_KV_SEAM_CODEC");
            if ((res_codec && *res_codec) || (seam_codec && *seam_codec)) {
                SRV_WRN("cyber kv attention seam/resident requested: resident_codec=%s seam_codec=%s (host-CPU !v_trans single-stream F16/F32 resident only; otherwise fail-closed)\n",
                        res_codec && *res_codec ? res_codec : "off",
                        seam_codec && *seam_codec ? seam_codec : "off");
            }
        }

        if (params_base.speculative.has_dft()) {
            // TODO speculative: move to common/speculative.cpp?
            SRV_INF("loading draft model '%s'\n", params_base.speculative.mparams_dft.path.c_str());

            const auto & params_spec = params_base.speculative;

            auto params_dft = params_base;

            params_dft.n_parallel   = 1;
            params_dft.n_ctx        = params_spec.n_ctx == 0 ? llama_n_ctx_seq(ctx) : params_spec.n_ctx;
            params_dft.n_batch      = llama_n_ctx_seq(ctx);
            params_dft.devices      = params_spec.devices;
            params_dft.model        = params_spec.mparams_dft;
            params_dft.n_gpu_layers = params_spec.n_gpu_layers;
            params_dft.cache_type_k = params_spec.cache_type_k;
            params_dft.cache_type_v = params_spec.cache_type_v;

            if (params_spec.cpuparams.n_threads > 0) {
                params_dft.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
                params_dft.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
            }

            params_dft.tensor_buft_overrides = params_spec.tensor_buft_overrides;

            auto mparams_dft = common_model_params_to_llama(params_dft);

            model_dft.reset(llama_model_load_from_file(params_dft.model.path.c_str(), mparams_dft));
            if (model_dft == nullptr) {
                SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                return false;
            }

            params_base.speculative.model_dft = model_dft.get();
            params_base.speculative.cparams_dft = common_context_params_to_llama(params_dft);
        }

        std::string & mmproj_path = params_base.mmproj.path;
        if (!mmproj_path.empty()) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            mtmd_context_params mparams = mtmd_context_params_default();

            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.media_marker     = get_media_marker();

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        if (!llama_memory_can_shift(llama_get_memory(ctx))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        // setup slots
        SRV_INF("initializing slots, n_slots = %d\n", params_base.n_parallel);

        const int n_ctx_train = llama_model_n_ctx_train(model);

        int n_ctx_slot = llama_n_ctx_seq(ctx);
        if (n_ctx_slot > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n", n_ctx_slot, n_ctx_train);
            n_ctx_slot = n_ctx_train;
        }

        slots.clear();

        const auto ctx_seq_rm_type = common_context_can_seq_rm(ctx);
        if (ctx_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_WRN("%s", "speculative decoding will use checkpoints\n");
        }

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id    = i;
            slot.ctx   = ctx;
            slot.n_ctx = n_ctx_slot;

            slot.ctx_seq_rm_type = ctx_seq_rm_type;

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            // try speculative decoding
            if (ctx_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
                slot.spec.reset(common_speculative_init(params_base.speculative, slot.ctx));

                if (slot.spec) {
                    SLT_INF(slot, "%s", "speculative decoding context initialized\n");
                }
            }

            SLT_INF(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.reset();
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("slots debug = %d\n", slots_debug);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx);
            batch = llama_batch_init(std::max(n_batch, params_base.n_parallel), 0, 1);
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_WRN("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_WRN("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_WRN("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_WRN("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_WRN("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.name.empty()) {
            model_name = params_base.model.name;
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx != nullptr);
        GGML_ASSERT(model != nullptr);
        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task) {
            process_single_task(std::move(task));
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (!params_base.kv_unified) {
                SRV_WRN("%s: --cache-idle-slots requires --kv-unified, disabling\n", __func__);
                params_base.cache_idle_slots = false;
            } else if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s: --cache-idle-slots requires --cache-ram, disabling\n", __func__);
                params_base.cache_idle_slots = false;
            } else {
                SRV_INF("%s: idle slots will be saved to prompt cache and cleared upon starting a new task\n", __func__);
                SRV_DBG("%s", "__TEST_TAG_CLEAR_IDLE_ENABLED__\n");
            }
        }

        // populate webui settings
        {
            if (!params_base.webui_config_json.empty()) {
                try {
                    json_webui_settings = json::parse(params_base.webui_config_json);
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse webui config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;

            try {
                chat_templates = common_chat_templates_init(model, params_base.chat_template);

                LOG_INF("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // thinking is enabled if:
            // 1. It's not explicitly disabled via --reasoning off
            // 2. The chat template supports it
            const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            const bool enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
            SRV_INF("%s: chat template, thinking = %d\n", __func__, enable_thinking);

            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
                /* allow_audio           */ mctx ? mtmd_support_audio (mctx) : false,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.reasoning_budget,
                /* reasoning_budget_msg  */ params_base.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* force_pure_content    */ params_base.force_pure_content_parser
            };
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        bool update_cache = false;

        // find the slot that has at least n% prompt similarity
        if (ret == nullptr && slot_prompt_similarity != 0.0f) {
            float sim_best = 0;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const float sim_cur = float(tokens.get_common_prefix(task.tokens)) / task.tokens.size();

                // select the current slot if the criteria match
                if (sim_cur > sim_best && sim_cur > slot_prompt_similarity) {
                    sim_best = sim_cur;

                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                const float f_keep = (sim_best*task.tokens.size()) / ret->prompt.tokens.size();

                SLT_INF(*ret, "selected slot by LCP similarity, sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        sim_best, slot_prompt_similarity, f_keep);

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5f) {
                    update_cache = true;
                }
            }
        }

        // find the slot that has been least recently used
        if (ret == nullptr) {
            int64_t t_last = -1;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                // select the current slot if the criteria match
                if (!ret || slot.t_last_used <= t_last) {
                    t_last = slot.t_last_used;
                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                SLT_INF(*ret, "selected slot by LRU, t_last = %" PRId64 "\n", t_last);

                update_cache = true;
            }
        }

        if (ret) {
            const auto & tokens = ret->prompt.tokens;

            update_cache = update_cache && prompt_cache;

            // cache prompts only for completion tasks
            update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

            if (update_cache) {
                SRV_WRN("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                // don't save the slot's state if its context is empty
                if (tokens.size() > 0) {
                    ret->prompt_save(*prompt_cache);
                }

                if (!ret->prompt_load(*prompt_cache, task.tokens)) {
                    ret->prompt_clear(false);
                }

                prompt_cache->update();

                SRV_WRN("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
        }

        return ret;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear(false);

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        // process per-request lora adapters
        if (!task.params.lora.empty()) {
            auto task_loras = construct_lora_list(task.params.lora);
            if (!are_lora_equal(task_loras, slot.lora)) {
                // if lora has changed, check to see if the cache should be cleared
                if (lora_should_clear_cache(slot.lora, task_loras)) {
                    SLT_INF(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task.params.lora.size());
                    slot.prompt.tokens.clear();
                } else {
                    SLT_INF(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
                }
                slot.lora = task_loras;
            }
        } else {
            slot.lora = params_base.lora_adapters;
        }

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        if (!task.tokens.validate(ctx)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_logits = task.params.sampling.n_probs > 0;

            bool backend_sampling = true;

            backend_sampling &= task.params.sampling.backend_sampling;

            // TODO: speculative decoding requires multiple samples per batch - not supported yet
            backend_sampling &= !(slot.can_speculate() && task.params.speculative.n_max > 0);

            // TODO: getting post/pre sampling logits is not yet supported with backend sampling
            backend_sampling &= !need_logits;

            // DoLa contrasts the deep row against the shallow-pass row on the
            // CPU before sampling; a backend sampler would have already
            // selected the token. Only affects the opt-in DoLa seam.
            if (backend_sampling && cyber_dola.enabled) {
                backend_sampling = false;
                cyber_dola_backend_disabled_total.fetch_add(1, std::memory_order_relaxed);
                SLT_INF(slot, "%s", "cyber dola armed: backend sampling disabled so the contrast runs before CPU sampling\n");
            }

            // TODO: tmp until backend sampling is fully implemented
            if (backend_sampling) {
                llama_set_sampler(ctx, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx, slot.id, nullptr);
            }

            SLT_INF(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
        } else {
            slot.smpl.reset();
        }

        slot.task = std::make_unique<const server_task>(std::move(task));

        slot.state = slot.task->is_child()
            ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
            : SLOT_STATE_STARTED;

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated_text += token_str;
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated_text) < slot.generated_text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

            const std::string str_test = slot.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated_text.erase(
                    slot.generated_text.begin() + pos + stop_pos,
                    slot.generated_text.end());
                pos = std::min(slot.n_sent_text, slot.generated_text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_decoded = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), slot.n_decoded, slot.n_ctx);
        }

        // check the limits
        if (slot.n_decoded > 0 && slot.has_next_token && !slot.has_budget(params_base)) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_decoded = %d, n_predict = %d\n", slot.n_decoded, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated_text.size() && (slot.generated_text[pos] == ' ' || slot.generated_text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated_text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated_text.erase(pos, std::string::npos);

                        SLT_DBG(slot, "stopped by indentation limit, n_decoded = %d, n_indent = %d\n", slot.n_decoded, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated_text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && (ggml_time_us() - slot.t_start_generation > 1000.0f*slot.task->params.t_max_predict_ms)) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_decoded = %d, t_max_predict_ms = %d ms\n", slot.n_decoded, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_decoded = %d, n_remaining = %d, next token: %5d '%s'\n", slot.n_decoded, slot.n_remaining, result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            // TODO: optimize this with min-p optimization
            std::vector<llama_token_data> cur = get_token_probabilities(ctx, idx);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    // if multimodal is enabled, send an error and return false
    bool check_no_mtmd(const int id_task) {
        if (mctx) {
            send_error(id_task, "This feature is not supported by multimodal", ERROR_TYPE_NOT_SUPPORTED);
            return false;
        }
        return true;
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.n_prompt_tokens_cache;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = (ggml_time_us() - slot.t_start_process_prompt) / 1000;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded             = slot.n_decoded;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->timings = slot.get_timings();
        }

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated_text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = "";
            res->tokens      = llama_tokens{};
        } else {
            // Final non-stream boundary: guarantee valid UTF-8 before the chat
            // parser sees it. Invalid generated bytes (byte-level BPE splits or
            // a degraded loop-mode model) previously escaped as a PEG parse
            // exception -> HTTP 500. Valid output is byte-identical.
            size_t replaced = 0;
            std::string sanitized = cyber_utf8_sanitize(slot.generated_text, &replaced);
            if (replaced > 0) {
                cyber_output_utf8_replaced_bytes_total.fetch_add(replaced, std::memory_order_relaxed);
                cyber_output_utf8_sanitized_responses_total.fetch_add(1, std::memory_order_relaxed);
                SLT_WRN(slot, "NODATA:invalid-utf8-output: replaced %d byte(s) with U+FFFD before chat parsing\n",
                        static_cast<int>(replaced));
                res->content = std::move(sanitized);
            } else {
                res->content = std::move(slot.generated_text);
            }
            res->tokens      = std::move(slot.generated_tokens);
        }

        // 1-token EOS empty response diagnostic (gemma-4 loop K=2 probe): the
        // looped model sampled EOS on the first token, so content is empty.
        if (!slot.task->params.stream && res->content.empty() &&
            slot.n_decoded <= 1 && slot.stop == STOP_TYPE_EOS) {
            cyber_empty_eos_responses_total.fetch_add(1, std::memory_order_relaxed);
            SLT_WRN(slot, "%s", "NODATA:empty-final-response: first sampled token was EOS; no content\n");
        }
        res->timings         = slot.get_timings();
        res->prompt          = slot.task->tokens.detokenize(ctx, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.n_decoded;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(ctx, i);
            } else {
                embd = llama_get_embeddings_seq(ctx, batch.seq_id[i][0]);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx, batch.seq_id[i][0]);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
            if (free_slots.size() >= n_slots_needed) {
                break;
            }
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_INF("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.data.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        const auto & cur = slot.prompt.checkpoints.emplace_back(server_get_checkpoint(ctx, slot.id, slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max));

        SLT_WRN(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.data.size() / 1024 / 1024);
    }

    void process_single_task(server_task && task) {
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                {
                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_slot = task.id_slot;
                    const int id_task = task.id;
                    const int cyber_task_id = task.id;

                    server_slot * slot = id_slot != -1 ? get_slot_by_id(id_slot) : get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else {
                        // Dispatch-time cyber gate (opt-in): a thermal/lifecycle
                        // denial after admission is enforced here, before the
                        // slot launches, instead of being a mirror only.
                        if ((task.type == SERVER_TASK_TYPE_COMPLETION ||
                             task.type == SERVER_TASK_TYPE_INFILL) &&
                            cyber_wiring &&
                            cyber_wiring->active()) {
                            std::string cyber_why;
                            const int64_t cyber_now_us = ggml_time_us();
                            if (!cyber_wiring->admit_slot_launch(
                                    static_cast<uint64_t>(cyber_now_us) * 1000ull,
                                    static_cast<uint64_t>(cyber_now_us) / 1000ull,
                                    cyber_task_id, slot->id, cyber_why)) {
                                send_error(task, cyber_why, ERROR_TYPE_UNAVAILABLE);
                                break; // typed refusal, never a silent launch
                            }
                        }
                        if (!launch_slot_with_task(*slot, std::move(task))) {
                            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                        if (cyber_wiring &&
                            cyber_wiring->active()) {
                            cyber_wiring->on_task_launch(cyber_task_id,
                                                                    slot->id);
                        }
                    }

                    if (params_base.cache_idle_slots) {
                        for (auto & s : slots) {
                            if (!s.is_processing()) {
                                slot_save_and_clear(s);
                            }
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // Map the per-task CANCEL onto the runtime request id and
                    // its lifecycle counters before releasing the slot.
                    if (cyber_wiring &&
                        cyber_wiring->active()) {
                        const int64_t cyber_now_us = ggml_time_us();
                        cyber_wiring->on_task_cancel(
                            static_cast<uint64_t>(cyber_now_us) * 1000ull,
                            static_cast<uint64_t>(cyber_now_us) / 1000ull,
                            task.id_target);
                    }
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    json slots_data = json::array();

                    int n_idle_slots       = 0;
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        json slot_data = slot.to_json(slots_debug == 0);

                        if (slot.is_processing()) {
                            n_processing_slots++;
                        } else {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot_data);
                    }
                    SRV_DBG("n_idle_slots = %d, n_processing_slots = %d\n", n_idle_slots, n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->slots_data          = std::move(slots_data);
                    res->n_idle_slots        = n_idle_slots;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->t_start             = metrics.t_start;

                    res->n_prompt_tokens_processed_total = metrics.n_prompt_tokens_processed_total;
                    res->t_prompt_processing_total       = metrics.t_prompt_processing_total;
                    res->n_tokens_predicted_total        = metrics.n_tokens_predicted_total;
                    res->t_tokens_generation_total       = metrics.t_tokens_generation_total;

                    res->n_tokens_max = metrics.n_tokens_max;

                    res->n_prompt_tokens_processed = metrics.n_prompt_tokens_processed;
                    res->t_prompt_processing       = metrics.t_prompt_processing;
                    res->n_tokens_predicted        = metrics.n_tokens_predicted;
                    res->t_tokens_generation       = metrics.t_tokens_generation;

                    res->n_decode_total          = metrics.n_decode_total;
                    res->n_busy_slots_total      = metrics.n_busy_slots_total;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    if (!check_no_mtmd(task.id)) {
                        break;
                    }

                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const size_t token_count = slot->prompt.tokens.size();
                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    const llama_tokens & tokens = slot->prompt.tokens.get_tokens();
                    const size_t nwrite = llama_state_seq_save_file(ctx, filepath.c_str(), slot->id, tokens.data(), token_count);

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = token_count;
                    res->n_bytes  = nwrite;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    if (!check_no_mtmd(task.id)) break;
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    llama_tokens tokens;
                    tokens.resize(slot->n_ctx);
                    size_t token_count = 0;
                    size_t nread = llama_state_seq_load_file(ctx, filepath.c_str(), slot->id, tokens.data(), tokens.size(), &token_count);
                    if (nread == 0) {
                        slot->prompt.tokens.clear(); // KV may already been invalidated?
                        send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    tokens.resize(token_count);
                    slot->prompt.tokens.clear();
                    slot->prompt.tokens.insert(tokens);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = token_count;
                    res->n_bytes  = nread;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    if (!check_no_mtmd(task.id)) {
                        break;
                    }
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear(false);

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_INF("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }
    }

    void update_slots() {
        // check if all slots are idle
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_INF("%s", "all slots are idle\n");

                return;
            }
        }

        {
            SRV_DBG("%s", "posting NEXT_RESPONSE\n");

            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        }

        // apply context-shift if needed
        // TODO: simplify and improve
        for (server_slot & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    continue;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    continue;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                const int n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                llama_memory_seq_rm (llama_get_memory(ctx), slot.id, n_keep            , n_keep + n_discard);
                llama_memory_seq_add(llama_get_memory(ctx), slot.id, n_keep + n_discard, slot.prompt.n_tokens(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.tokens.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        }

        // start populating the batch for this iteration
        common_batch_clear(batch);

        // track if given slot can be batched with slots already in the batch
        server_slot * slot_batched = nullptr;

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        // first, add sampled tokens from any ongoing sequences
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING) {
                continue;
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                continue;
            }

            slot.update_batch(batch);
        }

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx);
        int32_t n_ubatch = llama_n_ubatch(ctx);

        float  alora_scale       = -1.0f;
        size_t alora_disabled_id = 0;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.n_tokens == 0) {
            for (auto & slot : slots) {
                if (!slot.is_processing()) {
                    continue;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    continue;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    continue;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.n_tokens;

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.t_start_process_prompt = ggml_time_us();
                        slot.t_start_generation = 0;

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_INF(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            continue;
                        }

                        // TODO: support memory-less logits computation
                        if (slot.task->need_logits() && !llama_get_memory(ctx)) {
                            send_error(slot, "the current context does not logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            continue;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                continue;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                continue;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                continue;
                            }

                            if (slot.task->params.cache_prompt) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_INF(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            llama_memory_seq_rm (llama_get_memory(ctx), slot.id, head_p, head_c);
                                            llama_memory_seq_add(llama_get_memory(ctx), slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // note: when n_swa == 0, the model does not use SWA
                            const auto n_swa = std::max(0, llama_model_n_swa(model));

                            // the largest pos_min required for a checkpoint to be useful
                            const auto pos_min_thold = std::max(0, pos_next - n_swa);

                            if (n_past > 0 && n_past < slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - 4, 0);
                                    const int np1 = std::min<int>(n_past + 6, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                if (pos_min >= pos_min_thold) {
                                    SLT_WRN(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d, n_swa = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min, n_swa);

                                    // search for a context checkpoint
                                    const auto it = std::find_if(
                                        slot.prompt.checkpoints.rbegin(),
                                        slot.prompt.checkpoints.rend(),
                                        [&, func_name = __func__](const auto & cur) {
                                            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                            LOG_INF("slot %12.*s: id %2d | task %d | Checking checkpoint with [%d, %d] against %d...\n", 12,
                                                func_name, (slot).id, ((slot).task ? (slot).task->id : -1), cur.pos_min, cur.pos_max, pos_min_thold);
                                            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
                                        }
                                    );

                                    bool do_reset = it == slot.prompt.checkpoints.rend();

                                    std::vector<uint8_t> ckpt_raw;
                                    const std::vector<uint8_t> * ckpt_data = do_reset ? nullptr : &it->data;
                                    if (!do_reset) {
                                        const auto kv_cfg = cyber_kv_cache_codec::config_from_env();
                                        cyber_kv_cache_codec::note_config(kv_cfg);
                                        if (kv_cfg.requested) {
                                            if (!kv_cfg.valid) {
                                                SLT_ERR(slot, "cyber kv cache codec: op=checkpoint_load codec=env status=%s status_code=%d config_sha256=%s; ignoring checkpoint\n",
                                                        kv_cfg.reason.c_str(), kv_cfg.status_code,
                                                        cyber_kv_cache_codec::config_sha_token(kv_cfg));
                                                do_reset = true;
                                            } else if (cyber_kv_cache_codec::is_enabled(kv_cfg)) {
                                                std::string reason;
                                                const size_t stored_bytes = it->data.size();
                                                if (!cyber_kv_cache_codec::decode(it->data, ckpt_raw, &reason, kv_cfg)) {
                                                    SLT_ERR(slot, "cyber kv cache codec: op=checkpoint_load codec=%s stored_bytes=%zu status=%s config_sha256=%s; ignoring checkpoint\n",
                                                            cyber_kv_cache_codec::codec_name(kv_cfg.codec), stored_bytes, reason.c_str(),
                                                            cyber_kv_cache_codec::config_sha_token(kv_cfg));
                                                    do_reset = true;
                                                } else {
                                                    ckpt_data = &ckpt_raw;
                                                    SLT_WRN(slot, "cyber kv cache codec: op=checkpoint_load codec=%s raw_bytes=%zu stored_bytes=%zu ratio=%.4f status=OK config_sha256=%s\n",
                                                            cyber_kv_cache_codec::codec_name(kv_cfg.codec), ckpt_raw.size(), stored_bytes,
                                                            cyber_kv_cache_codec::compression_ratio(ckpt_raw.size(), stored_bytes),
                                                            cyber_kv_cache_codec::config_sha_token(kv_cfg));
                                                }
                                            }
                                        }
                                    }

                                    if (!do_reset) {
                                        // restore the context checkpoint
                                        const size_t checkpoint_size = ckpt_data->size();
                                        const size_t n = llama_state_seq_set_data_ext(ctx, ckpt_data->data(), checkpoint_size, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                                        if (n != checkpoint_size) {
                                            SLT_ERR(slot, "failed to restore context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, (float) checkpoint_size / 1024 / 1024);
                                            do_reset = true;
                                            //printf("[DEBUG] `do_reset` was set to `true` after failing to restore a checkpoint");
                                        } else {
                                            pos_next = std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
                                            n_past = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) it->n_tokens);
                                            SLT_WRN(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, n_past, (float) checkpoint_size / 1024 / 1024);
                                        }
                                    }

                                    if (do_reset) {
                                        SLT_WRN(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                        pos_next = 0;
                                        n_past = 0;
                                    }
                                }
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = *it;
                                    if (cur.pos_max > pos_next) {
                                        SLT_WRN(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.data.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.n_prompt_tokens_cache = n_past;
                        slot.n_prompt_tokens_processed = 0;

                        slot.prompt.tokens.keep_first(n_past);

                        // send initial 0% progress update if needed
                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream && slot.task->params.return_progress) {
                            send_partial_response(slot, {}, true);
                        }
                    }

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        if (batch.n_tokens + slot.task->n_tokens() > n_batch) {
                            continue;
                        }
                    }

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_INF(slot, "n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    if (!llama_memory_seq_rm(llama_get_memory(ctx), slot.id, p0, -1)) {
                        SLT_WRN(slot, "failed to truncate tokens with position >= %d - clearing the memory\n", p0);

                        slot.prompt_clear(true);

                        // there is no common part left
                        slot.n_prompt_tokens_cache = 0;
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA and we are not using `swa_full`
                    do_checkpoint = do_checkpoint && (
                            (slot.ctx_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) ||
                            (llama_model_n_swa(model) > 0 && !params_base.swa_full));

                    bool has_mtmd = false;

                    // check if we should process the image
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && input_tokens[slot.prompt.n_tokens()] == LLAMA_TOKEN_NULL) {
                        // process the image
                        size_t n_tokens_out = 0;
                        int32_t res = input_tokens.process_chunk(ctx, mctx, slot.prompt.n_tokens(), slot.prompt.tokens.pos_next(), slot.id, n_tokens_out);
                        if (res != 0) {
                            SLT_ERR(slot, "failed to process image, res = %d\n", res);
                            send_error(slot, "failed to process image", ERROR_TYPE_SERVER);
                            slot.release();
                            continue;
                        }

                        slot.n_prompt_tokens_processed += n_tokens_out;

                        // add the image chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(slot.prompt.n_tokens());
                            slot.prompt.tokens.push_back(chunk.get()); // copy
                        }

                        has_mtmd = true;
                    }

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.n_tokens < n_batch) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output
                        common_batch_add(batch,
                            cur_tok,
                            slot.prompt.tokens.pos_next(),
                            { slot.id },
                            slot.task->need_embd());
                        slot.prompt.tokens.push_back(cur_tok);

                        slot.n_prompt_tokens_processed++;

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.n_tokens - n_tokens_prev;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.n_tokens > 0);

                        // extract the logits only for the last token
                        batch.logits[batch.n_tokens - 1] = true;

                        slot.n_decoded = 0;
                        slot.i_batch   = batch.n_tokens - 1;

                        slot.init_sampler();
                        SLT_INF(slot, "prompt processing done, n_tokens = %d, batch.n_tokens = %d\n", slot.prompt.n_tokens(), batch.n_tokens);
                    } else {
                        if (slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch) {
                            // near the end of the prompt
                            do_checkpoint = do_checkpoint && true;
                        } else {
                            // only do non-end checkpoints if the "checkpoint every n tokens" option is set
                            do_checkpoint = do_checkpoint && params_base.checkpoint_every_nt > 0;

                            if (do_checkpoint) {
                                llama_pos last_checkpoint = 0;
                                if (!slot.prompt.checkpoints.empty()) {
                                    last_checkpoint = slot.prompt.checkpoints.back().n_tokens;
                                }

                                do_checkpoint = do_checkpoint && slot.prompt.n_tokens() - batch.n_tokens - last_checkpoint >= params_base.checkpoint_every_nt;

                                if (do_checkpoint) {
                                    SLT_INF(slot, "%d tokens since last checkpoint at %d, creating new checkpoint during processing at position %d\n", params_base.checkpoint_every_nt, last_checkpoint, slot.prompt.n_tokens());
                                }
                            }
                        }

                        SLT_INF(slot, "prompt processing progress, n_tokens = %d, batch.n_tokens = %d, progress = %f\n", slot.prompt.n_tokens(), batch.n_tokens, (float) slot.prompt.n_tokens() / slot.task->n_tokens());
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), slot.id);

                    // no need for empty or small checkpoints
                    do_checkpoint = do_checkpoint && (pos_min >= 0 && slot.prompt.n_tokens() >= 64);

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together
                    do_checkpoint = do_checkpoint && (slot.prompt.checkpoints.empty() || slot.prompt.n_tokens() - n_tokens_cur > slot.prompt.checkpoints.back().n_tokens + 64);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }

                if (batch.n_tokens >= n_batch) {
                    break;
                }
            }
        }

        SRV_DBG("decoding batch, n_tokens = %d\n", batch.n_tokens);

        if (slot_batched) {
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx, slot_batched->task->need_embd());
        }

        if (batch.n_tokens == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }
        } else {
            n_empty_consecutive = 0;
        }

        // Apply the next per-slot adaptive loop depth (if enabled) before the
        // next llama_decode(). Inert when CYBER_LLAMA_ADAPTIVE_DEPTH != 1.
        if (cyber_adaptive.enabled && ctx && batch.n_tokens > 0) {
            cyber_adaptive_apply_before_decode();
        }

        int32_t i_next = 0;

        // process the created batch of tokens
        for (int32_t i = 0; i < batch.n_tokens; i = i_next) {
            const int32_t n_tokens = std::min(n_batch, batch.n_tokens - i);

            llama_batch batch_view = {
                n_tokens,
                batch.token    + i,
                nullptr,
                batch.pos      + i,
                batch.n_seq_id + i,
                batch.seq_id   + i,
                batch.logits   + i,
            };

            const int ret = llama_decode(ctx, batch_view);

            metrics.on_decoded(slots);

            if (ret != 0) {
                {
                    std::string err;

                    if (n_batch == 1 && ret == 1) {
                        // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                        //       need to remove the tokens from the current batch too
                        err = "Context size has been exceeded.";
                    }

                    if (ret == -1) {
                        err = "Invalid input batch.";
                    }

                    if (ret < -1) {
                        // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                        err = "Compute error.";
                    }

                    // TODO: handle ret == 2 (abort) when we start aborting

                    if (!err.empty()) {
                        SRV_ERR("%s i = %d, n_batch = %d, ret = %d\n", err.c_str(), i, n_batch, ret);

                        for (auto & slot : slots) {
                            if (slot.is_processing()) {
                                send_error(slot, err);
                                slot.release();

                                // note: it's complicated to keep track of how much of the current batch has been
                                //       processed before the error occurred, so we simply clear the entire context
                                slot.prompt_clear(false);
                            }
                        }

                        break;
                    }
                }

                // retry with half the batch size to try to find a free slot in the KV cache
                if (!try_clear_idle_slots()) {
                    n_batch /= 2;
                }

                SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, i = %d, n_batch = %d, ret = %d\n", i, n_batch, ret);

                continue; // continue loop of n_batch
            }

            // move the head of the batch forward with the number of tokens we just processed
            i_next = i + n_tokens;

            // on successful decode, restore the original batch size
            n_batch = llama_n_batch(ctx);

            // Publish loop core-pass counters (read on the decode thread only).
            cyber_loop_telemetry_sample();

            // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
            for (auto & slot : slots) {
                if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                    std::vector<server_slot *> children;
                    for (auto & other : slots) {
                        if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                            children.push_back(&other);
                        }
                    }

                    // all children slots should already launched by launch_slots_with_parent_task()
                    // copy state to the child slots
                    for (auto & child : children) {
                        SLT_INF(slot, " - copying state to child %d\n", child->id);

                        GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);

                        slot.copy_state_to(*child);
                        child->state = SLOT_STATE_DONE_PROMPT;
                    }
                }
            }

            for (auto & slot : slots) {
                // optionally send prompt processing progress
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                    if (slot.task->params.stream && slot.task->params.return_progress) {
                        send_partial_response(slot, {}, true);
                    }
                }

                if (slot.i_batch < (int) i || slot.i_batch >= (int) (i + n_tokens)) {
                    continue; // continue loop of slots
                }

                if (slot.state == SLOT_STATE_DONE_PROMPT) {
                    if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                        // prompt evaluated for embedding
                        send_embedding(slot, batch_view);
                        slot.release();
                        slot.i_batch = -1;
                        continue; // continue loop of slots
                    }

                    if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                        send_rerank(slot, batch_view);
                        slot.release();
                        slot.i_batch = -1;
                        continue; // continue loop of slots
                    }

                    GGML_ASSERT(slot.task->need_sampling());

                    // prompt evaluated for next-token prediction
                    slot.state = SLOT_STATE_GENERATING;

                    if (slot.can_speculate()) {
                        common_speculative_begin(slot.spec.get(), slot.prompt.tokens.get_text_tokens());
                    }
                } else if (slot.state != SLOT_STATE_GENERATING) {
                    continue; // continue loop of slots
                }

                if (slot.can_speculate() && !slot.spec_draft.empty()) {
                    continue; // sample using speculative decoding
                }

                const int tok_idx = slot.i_batch - i;

                // Optional DoLa-on-Loops contrast before sampling (no-op unless
                // CYBER_LLAMA_DOLA=1; default off is bit-identical). Without a
                // shallow-pass logit tap this logs NODATA and leaves logits
                // untouched.
                cyber_dola_apply_before_sample(slot, tok_idx);

                // Adaptive depth reads the logits row BEFORE common_sampler_sample():
                // the sampler chain applies its filters to the logits in place, so
                // the previous post-sample placement measured the filtered
                // distribution instead of the model distribution. No-op unless
                // CYBER_LLAMA_ADAPTIVE_DEPTH=1.
                cyber_adaptive_update_slot(slot, tok_idx);

                llama_token id = common_sampler_sample(slot.smpl.get(), slot.ctx, tok_idx);

                slot.i_batch = -1;

                common_sampler_accept(slot.smpl.get(), id, true);

                // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
                const int64_t t_current = ggml_time_us();

                slot.n_decoded += 1;

                if (slot.n_decoded == 1) {
                    slot.t_start_generation = t_current;
                    slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                    metrics.on_prompt_eval(slot);
                }

                slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

                completion_token_output result;
                result.tok          = id;
                result.text_to_send = common_token_to_piece(slot.ctx, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

                if (slot.task->params.sampling.n_probs > 0) {
                    populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
                }

                if (!process_token(result, slot)) {
                    // release slot because of stop condition
                    slot.print_timings();
                    send_final_response(slot);
                    metrics.on_prediction(slot);
                    slot.release();

                    continue;
                }
            }

            // speculative decoding - main model sample and accept
            for (auto & slot : slots) {
                if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() || slot.spec_draft.empty()) {
                    continue;
                }

                // save the original draft size
                const size_t n_draft = slot.spec_draft.size();

                GGML_ASSERT(n_draft > 0);

                // verify and try to accept the draft
                int32_t cyber_last_spec_idx = -1;
                {
                    common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                    GGML_ASSERT(slot.spec_i_batch.size() == n_draft + 1);
                    auto accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx, slot.spec_i_batch, slot.spec_draft);
                    if (!accepted.empty() && accepted.size() <= slot.spec_i_batch.size()) {
                        cyber_last_spec_idx = slot.spec_i_batch[accepted.size() - 1];
                    }
                    slot.spec_i_batch.clear();

                    SLT_DBG(slot, "%s: n_draft=%zu, accepted=%zu\n", __func__, slot.spec_draft.size(), accepted.size());

                    GGML_ASSERT(accepted.size() >= 1);

                    // check for partial draft acceptance
                    if (accepted.size() < slot.spec_draft.size() + 1) {
                        if (slot.ctx_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
                            // partial acceptance is not supported by the context -> truncate the draft and restore the state
                            slot.spec_draft = std::move(accepted);

                            const auto & ckpt = slot.spec_ckpt;

                            SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n",
                                    ckpt.pos_min, ckpt.pos_max, ckpt.size());

                            const size_t n = llama_state_seq_set_data_ext(slot.ctx, ckpt.data.data(), ckpt.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                            if (n != ckpt.size()) {
                                GGML_ABORT("%s: failed to restore context checkpoint (pos_min=%d, pos_max=%d, size=%zu, get_data_ext->%zu, set_data_ext->%zu",
                                        __func__, ckpt.pos_min, ckpt.pos_max, ckpt.size(), ckpt.size(), n);
                            }

                            llama_memory_seq_rm(llama_get_memory(slot.ctx), slot.id, ckpt.pos_max + 1, -1);

                            slot.prompt.tokens.keep_first(ckpt.n_tokens);
                            slot.smpl = std::move(smpl_save);

                            continue;
                        }

                        LOG_DBG("%s: partial acceptance: %zu < %zu\n", __func__, accepted.size(), slot.spec_draft.size());
                    }

                    common_speculative_accept(slot.spec.get(), accepted.size() - 1);

                    slot.spec_draft = std::move(accepted);
                }

                const int64_t t_current = ggml_time_us();

                const auto ids = std::move(slot.spec_draft);

                slot.n_decoded += ids.size();
                slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

                // update how many tokens out of those tested were accepted
                slot.n_draft_accepted += ids.size() - 1;
                slot.n_draft_total += n_draft;

                // add accepted tokens to the prompt
                slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
                slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

                slot.sampled = ids.back(); // last accepted token
                SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

                // Update adaptive depth from the last sampled token's logits.
                cyber_adaptive_update_slot(slot, cyber_last_spec_idx);

                llama_memory_seq_rm(llama_get_memory(slot.ctx), slot.id, slot.prompt.n_tokens(), -1);

                for (size_t i = 0; i < ids.size(); ++i) {
                    completion_token_output result;

                    result.tok          = ids[i];
                    result.text_to_send = common_token_to_piece(slot.ctx, result.tok, accept_special_token(slot, result.tok));
                    result.prob         = 1.0f; // set later

                    // TODO: set result.probs

                    if (!process_token(result, slot)) {
                        slot.print_timings();
                        send_final_response(slot);
                        metrics.on_prediction(slot);
                        slot.release();

                        break;
                    }
                }

                SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) ids.size() - 1, (int) n_draft, slot.prompt.n_tokens());
            }
        }

        SRV_DBG("%s", "run slots completed\n");
    }

    int get_slot_n_ctx() {
        return slots.back().n_ctx;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    if (impl->cyber_wiring) {
        const uint64_t now_us = static_cast<uint64_t>(ggml_time_us());
        impl->cyber_wiring->shutdown(now_us * 1000ull, now_us / 1000ull);
    }
    impl->queue_tasks.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx, eos_id, true) : "";

    return server_context_meta {
        /* build_info             */ std::string(llama_build_info()),
        /* model_name             */ impl->model_name,
        /* model_aliases          */ impl->model_aliases,
        /* model_tags             */ impl->model_tags,
        /* model_path             */ impl->params_base.model.path,
        /* has_mtmd               */ impl->mctx != nullptr,
        /* has_inp_image          */ impl->chat_params.allow_image,
        /* has_inp_audio          */ impl->chat_params.allow_audio,
        /* json_webui_settings    */ impl->json_webui_settings,
        /* slot_n_ctx             */ impl->get_slot_n_ctx(),
        /* pooling_type           */ llama_pooling_type(impl->ctx),

        /* chat_params            */ impl->chat_params,
        /* chat_template_caps     */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str          */ bos_token_str,
        /* eos_token_str          */ eos_token_str,
        /* fim_pre_token          */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token          */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token          */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token          */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token          */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token          */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog         */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ llama_model_n_ctx_train(impl->model),
        /* model_n_embd_inp       */ llama_model_n_embd(impl->model),
        /* model_n_params         */ llama_model_n_params(impl->model),
        /* model_size             */ llama_model_size(impl->model),
    };
}



// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_http_res {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::on_sleeping_changed(std::function<void(bool)> callback) {
    impl->queue_tasks.on_sleeping_state(std::move(callback));
}

namespace {

// Typed, fail-closed parsing of the opt-in server evidence/verifier fields.
// Malformed fields are client errors (400 through the existing exception
// mapping); absent fields are simply absent and the runtime gate decides
// whether their absence is admissible (enforce: NODATA) or not.
[[noreturn]] void cyber_input_fail(const std::string & field,
                                  const std::string & detail) {
    throw std::invalid_argument("NODATA:invalid-request:" + field + ":" +
                                detail);
}

std::string cyber_req_string(const json & entry, const char * key,
                             const std::string & path) {
    if (!entry.contains(key) || !entry.at(key).is_string()) {
        cyber_input_fail(path, std::string(key) + "-missing-or-not-string");
    }
    return entry.at(key).get<std::string>();
}

double cyber_opt_number(const json & entry, const char * key, double fallback,
                        const std::string & path) {
    if (!entry.contains(key) || entry.at(key).is_null()) return fallback;
    if (!entry.at(key).is_number()) {
        cyber_input_fail(path, std::string(key) + "-not-number");
    }
    return entry.at(key).get<double>();
}

uint32_t cyber_opt_u32(const json & entry, const char * key, uint32_t fallback,
                       const std::string & path) {
    if (!entry.contains(key) || entry.at(key).is_null()) return fallback;
    if (!entry.at(key).is_number_unsigned() && !entry.at(key).is_number_integer()) {
        cyber_input_fail(path, std::string(key) + "-not-integer");
    }
    const int64_t value = entry.at(key).get<int64_t>();
    if (value < 0 || value > static_cast<int64_t>(UINT32_MAX)) {
        cyber_input_fail(path, std::string(key) + "-out-of-range");
    }
    return static_cast<uint32_t>(value);
}

bool cyber_opt_bool(const json & entry, const char * key, bool fallback,
                    const std::string & path) {
    if (!entry.contains(key) || entry.at(key).is_null()) return fallback;
    if (!entry.at(key).is_boolean()) {
        cyber_input_fail(path, std::string(key) + "-not-boolean");
    }
    return entry.at(key).get<bool>();
}

cyber_llama::verifier_cascade::IndependenceClass cyber_independence(
        const std::string & raw, const std::string & path) {
    std::string value;
    for (const char ch : raw) {
        value.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(ch))));
    }
    if (value == "correlated") return cyber_llama::verifier_cascade::IndependenceClass::Correlated;
    if (value == "shared-pipeline" || value == "sharedpipeline" || value == "shared") {
        return cyber_llama::verifier_cascade::IndependenceClass::SharedPipeline;
    }
    if (value == "independent") return cyber_llama::verifier_cascade::IndependenceClass::Independent;
    if (value == "external-oracle" || value == "externaloracle" || value == "oracle") {
        return cyber_llama::verifier_cascade::IndependenceClass::ExternalOracle;
    }
    cyber_input_fail(path, "unknown-independence");
}

cyber_llama::verifier_cascade::ObservationStatus cyber_observation_status(
        const std::string & raw, const std::string & path) {
    if (raw == "scored") return cyber_llama::verifier_cascade::ObservationStatus::Scored;
    if (raw == "abstain") return cyber_llama::verifier_cascade::ObservationStatus::Abstain;
    if (raw == "missing") return cyber_llama::verifier_cascade::ObservationStatus::Missing;
    if (raw == "error") return cyber_llama::verifier_cascade::ObservationStatus::Error;
    if (raw == "tamper") return cyber_llama::verifier_cascade::ObservationStatus::Tamper;
    cyber_input_fail(path, "unknown-observation-status");
}

cyber_llama::server_wiring::EvidenceInput cyber_evidence_input_from_json(
        const json & data) {
    using cyber_llama::server_wiring::EvidenceInput;
    using cyber_llama::server_reasoning::EvidenceItem;
    EvidenceInput out;

    if (data.contains("cyber_evidence")) {
        const json & arr = data.at("cyber_evidence");
        if (!arr.is_array()) cyber_input_fail("cyber-evidence", "not-array");
        if (arr.size() > 64u) cyber_input_fail("cyber-evidence", "too-many");
        for (const json & entry : arr) {
            if (!entry.is_object()) {
                cyber_input_fail("cyber-evidence", "item-not-object");
            }
            EvidenceItem item;
            item.id = cyber_req_string(entry, "id", "cyber-evidence");
            item.text = cyber_req_string(entry, "text", "cyber-evidence");
            if (item.id.empty()) cyber_input_fail("cyber-evidence", "id-empty");
            if (item.text.empty()) cyber_input_fail("cyber-evidence", "text-empty");
            if (entry.contains("url")) item.url = cyber_req_string(entry, "url", "cyber-evidence");
            if (entry.contains("title")) item.title = cyber_req_string(entry, "title", "cyber-evidence");
            if (entry.contains("anchor")) item.anchor = cyber_req_string(entry, "anchor", "cyber-evidence");
            if (entry.contains("claim_key")) item.claim_key = cyber_req_string(entry, "claim_key", "cyber-evidence");
            if (entry.contains("claim_value")) item.claim_value = cyber_req_string(entry, "claim_value", "cyber-evidence");
            item.reliability = cyber_opt_number(entry, "reliability", 1.0, "cyber-evidence");
            item.score = static_cast<int64_t>(cyber_opt_number(entry, "score", 10.0, "cyber-evidence"));
            item.published_ms = static_cast<uint64_t>(cyber_opt_number(entry, "published_ms", 0.0, "cyber-evidence"));
            item.permissive = cyber_opt_bool(entry, "permissive", true, "cyber-evidence");
            out.evidence.push_back(std::move(item));
        }
    }

    if (data.contains("cyber_verification")) {
        const json & v = data.at("cyber_verification");
        if (!v.is_object()) cyber_input_fail("cyber-verification", "not-object");

        auto & verification = out.verification;
        if (v.contains("judge_id")) {
            verification.policy.judge_id = cyber_req_string(v, "judge_id", "cyber-verification");
        }
        if (v.contains("policy")) {
            const json & p = v.at("policy");
            if (!p.is_object()) cyber_input_fail("cyber-verification-policy", "not-object");
            if (p.contains("judge_id")) {
                verification.policy.judge_id = cyber_req_string(p, "judge_id", "cyber-verification-policy");
            }
            if (p.contains("prefilter_ids")) {
                const json & ids = p.at("prefilter_ids");
                if (!ids.is_array()) cyber_input_fail("cyber-verification-policy", "prefilter-ids-not-array");
                for (const json & id : ids) {
                    if (!id.is_string()) cyber_input_fail("cyber-verification-policy", "prefilter-id-not-string");
                    verification.policy.prefilter_ids.push_back(id.get<std::string>());
                }
            }
            verification.policy.require_independent_judge =
                cyber_opt_bool(p, "require_independent_judge",
                               verification.policy.require_independent_judge,
                               "cyber-verification-policy");
            if (p.contains("min_judge_independence")) {
                verification.policy.min_judge_independence = cyber_independence(
                    cyber_req_string(p, "min_judge_independence", "cyber-verification-policy"),
                    "cyber-verification-policy");
            }
            verification.policy.min_calibration_trials =
                cyber_opt_u32(p, "min_calibration_trials",
                              verification.policy.min_calibration_trials,
                              "cyber-verification-policy");
            verification.policy.min_detection =
                cyber_opt_number(p, "min_detection",
                                 verification.policy.min_detection,
                                 "cyber-verification-policy");
            verification.policy.min_specificity =
                cyber_opt_number(p, "min_specificity",
                                 verification.policy.min_specificity,
                                 "cyber-verification-policy");
            verification.policy.ambiguity_margin =
                cyber_opt_number(p, "ambiguity_margin",
                                 verification.policy.ambiguity_margin,
                                 "cyber-verification-policy");
            verification.policy.family_alpha =
                cyber_opt_number(p, "family_alpha",
                                 verification.policy.family_alpha,
                                 "cyber-verification-policy");
            verification.policy.max_false_alarm_budget =
                cyber_opt_number(p, "max_false_alarm_budget",
                                 verification.policy.max_false_alarm_budget,
                                 "cyber-verification-policy");
            verification.policy.miss_budget =
                cyber_opt_number(p, "miss_budget",
                                 verification.policy.miss_budget,
                                 "cyber-verification-policy");
            verification.policy.dependency_penalty =
                cyber_opt_number(p, "dependency_penalty",
                                 verification.policy.dependency_penalty,
                                 "cyber-verification-policy");
            verification.policy.max_total_cost =
                cyber_opt_number(p, "max_total_cost",
                                 verification.policy.max_total_cost,
                                 "cyber-verification-policy");
            verification.policy.escalate_on_abstain =
                cyber_opt_bool(p, "escalate_on_abstain",
                               verification.policy.escalate_on_abstain,
                               "cyber-verification-policy");
        }

        if (v.contains("descriptors")) {
            const json & arr = v.at("descriptors");
            if (!arr.is_array()) cyber_input_fail("cyber-verifier-descriptor", "not-array");
            if (arr.size() > 16u) cyber_input_fail("cyber-verifier-descriptor", "too-many");
            for (const json & entry : arr) {
                if (!entry.is_object()) cyber_input_fail("cyber-verifier-descriptor", "item-not-object");
                cyber_llama::verifier_cascade::VerifierDescriptor d;
                d.id = cyber_req_string(entry, "id", "cyber-verifier-descriptor");
                d.plane = cyber_req_string(entry, "plane", "cyber-verifier-descriptor");
                d.code_sha256 = cyber_req_string(entry, "code_sha256", "cyber-verifier-descriptor");
                d.owner_id = cyber_req_string(entry, "owner_id", "cyber-verifier-descriptor");
                if (entry.contains("independence")) {
                    d.independence = cyber_independence(
                        cyber_req_string(entry, "independence", "cyber-verifier-descriptor"),
                        "cyber-verifier-descriptor");
                }
                d.cost = cyber_opt_number(entry, "cost", d.cost, "cyber-verifier-descriptor");
                d.detection = cyber_opt_number(entry, "detection", d.detection, "cyber-verifier-descriptor");
                d.specificity = cyber_opt_number(entry, "specificity", d.specificity, "cyber-verifier-descriptor");
                d.pass_threshold = cyber_opt_number(entry, "pass_threshold", d.pass_threshold, "cyber-verifier-descriptor");
                if (entry.contains("calibration") && entry.at("calibration").is_object()) {
                    const json & c = entry.at("calibration");
                    d.calibration.positive_trials = cyber_opt_u32(c, "positive_trials", 0, "cyber-verifier-calibration");
                    d.calibration.detected_positives = cyber_opt_u32(c, "detected_positives", 0, "cyber-verifier-calibration");
                    d.calibration.negative_trials = cyber_opt_u32(c, "negative_trials", 0, "cyber-verifier-calibration");
                    d.calibration.true_negatives = cyber_opt_u32(c, "true_negatives", 0, "cyber-verifier-calibration");
                } else {
                    d.calibration.positive_trials = cyber_opt_u32(entry, "positive_trials", 0, "cyber-verifier-descriptor");
                    d.calibration.detected_positives = cyber_opt_u32(entry, "detected_positives", 0, "cyber-verifier-descriptor");
                    d.calibration.negative_trials = cyber_opt_u32(entry, "negative_trials", 0, "cyber-verifier-descriptor");
                    d.calibration.true_negatives = cyber_opt_u32(entry, "true_negatives", 0, "cyber-verifier-descriptor");
                }
                verification.descriptors.push_back(std::move(d));
            }
        }

        if (v.contains("observations")) {
            const json & arr = v.at("observations");
            if (!arr.is_array()) cyber_input_fail("cyber-verifier-observation", "not-array");
            if (arr.size() > 32u) cyber_input_fail("cyber-verifier-observation", "too-many");
            for (const json & entry : arr) {
                if (!entry.is_object()) cyber_input_fail("cyber-verifier-observation", "item-not-object");
                cyber_llama::server_reasoning::VerifierObservationInput obs;
                obs.verifier_id = cyber_req_string(entry, "verifier_id", "cyber-verifier-observation");
                const std::string status =
                    entry.contains("status")
                        ? cyber_req_string(entry, "status", "cyber-verifier-observation")
                        : std::string("scored");
                obs.status = cyber_observation_status(status, "cyber-verifier-observation");
                if (obs.status == cyber_llama::verifier_cascade::ObservationStatus::Scored) {
                    if (!entry.contains("score") || !entry.at("score").is_number()) {
                        cyber_input_fail("cyber-verifier-observation", "score-missing");
                    }
                    obs.score = entry.at("score").get<double>();
                } else {
                    obs.score = cyber_opt_number(entry, "score", 0.0, "cyber-verifier-observation");
                }
                verification.observations.push_back(std::move(obs));
            }
        }
    }
    return out;
}

} // namespace


//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    // One stable gate id per HTTP request (also used for lifecycle accounting).
    const std::string cyber_request_id = completion_id;

    // ---- Optional cyber scheduling / observability hints (Layer 1) ----
    // Header hints win over JSON body hints. Parsing is best-effort: invalid or
    // out-of-range optional hints are ignored or clamped and never fail the
    // request. With no hints the effective priority stays at the default (1)
    // and the request follows stock FIFO behavior.
    struct cyber_sched_hints {
        bool        any         = false;
        int32_t     priority    = server_task::kPriorityDefault;
        int32_t     deadline_ms = 0;
        std::string session_id;
        std::string prefix_key;
        std::string task_class;
    };
    cyber_sched_hints hints;

    auto sanitize_hint = [](const std::string & in) -> std::string {
        std::string out;
        out.reserve(std::min(in.size(), server_task::kMetadataMaxLen));
        for (unsigned char c : in) {
            if (out.size() >= server_task::kMetadataMaxLen) {
                break;
            }
            if (c >= 0x20 && c < 0x7f) {
                out.push_back(static_cast<char>(c));
            } else if (c == '\t') {
                out.push_back(' ');
            }
            // drop CR/LF and other control or non-ASCII bytes
        }
        size_t b = 0;
        while (b < out.size() && out[b] == ' ') ++b;
        size_t e = out.size();
        while (e > b && out[e - 1] == ' ') --e;
        if (b == 0 && e == out.size()) {
            return out;
        }
        return out.substr(b, e - b);
    };
    auto clamp_hint_priority = [](int64_t v) -> int32_t {
        if (v < server_task::kPriorityMin) {
            return server_task::kPriorityMin;
        }
        if (v > server_task::kPriorityMax) {
            return server_task::kPriorityMax;
        }
        return static_cast<int32_t>(v);
    };
    auto clamp_hint_deadline = [](int64_t v) -> int32_t {
        if (v <= 0) {
            return 0;
        }
        if (v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return std::numeric_limits<int32_t>::max();
        }
        return static_cast<int32_t>(v);
    };
    auto parse_hint_int_string = [](const std::string & in, int64_t & out) -> bool {
        size_t b = 0;
        while (b < in.size() && (in[b] == ' ' || in[b] == '\t')) ++b;
        size_t e = in.size();
        while (e > b && (in[e - 1] == ' ' || in[e - 1] == '\t')) --e;
        if (b == e) {
            return false;
        }
        const std::string s = in.substr(b, e - b);
        errno = 0;
        char * end = nullptr;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0' || errno == ERANGE) {
            return false;
        }
        out = static_cast<int64_t>(v);
        return true;
    };
    auto parse_hint_json_int = [&parse_hint_int_string](const json & v, int64_t & out) -> bool {
        try {
            if (v.is_number_integer()) {
                if (v.is_number_unsigned()) {
                    const uint64_t u = v.get<uint64_t>();
                    out = u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                        ? std::numeric_limits<int64_t>::max()
                        : static_cast<int64_t>(u);
                } else {
                    out = v.get<int64_t>();
                }
                return true;
            }
            if (v.is_number_float()) {
                const double d = v.get<double>();
                if (!std::isfinite(d)) {
                    return false;
                }
                if (d <= -9.0e18) {
                    out = static_cast<int64_t>(-9000000000000000000LL);
                } else if (d >= 9.0e18) {
                    out = static_cast<int64_t>(9000000000000000000LL);
                } else {
                    out = static_cast<int64_t>(d);
                }
                return true;
            }
            if (v.is_string()) {
                return parse_hint_int_string(v.get<std::string>(), out);
            }
        } catch (...) {
        }
        return false;
    };
    auto json_hint_string = [&data](const char * key, std::string & out) -> bool {
        try {
            if (!data.is_object() || !data.contains(key)) {
                return false;
            }
            const auto & v = data.at(key);
            if (!v.is_string()) {
                return false;
            }
            out = v.get<std::string>();
            return true;
        } catch (...) {
            return false;
        }
    };
    auto header_hint = [&req](const char * name, std::string & out) -> bool {
        // req.headers keys preserve wire casing; compare ASCII case-insensitively.
        const size_t nlen = std::strlen(name);
        for (const auto & kv : req.headers) {
            if (kv.first.size() != nlen) {
                continue;
            }
            bool eq = true;
            for (size_t i = 0; i < nlen; ++i) {
                unsigned char a = static_cast<unsigned char>(kv.first[i]);
                unsigned char b = static_cast<unsigned char>(name[i]);
                if (a >= 'A' && a <= 'Z') {
                    a = static_cast<unsigned char>(a - 'A' + 'a');
                }
                if (b >= 'A' && b <= 'Z') {
                    b = static_cast<unsigned char>(b - 'A' + 'a');
                }
                if (a != b) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                out = kv.second;
                return true;
            }
        }
        return false;
    };

    // JSON body hints first.
    {
        std::string raw;
        if (json_hint_string("cyber_session_id", raw)) {
            std::string v = sanitize_hint(raw);
            if (!v.empty()) {
                hints.session_id = std::move(v);
                hints.any = true;
            }
        }
        if (json_hint_string("cyber_prefix_key", raw)) {
            std::string v = sanitize_hint(raw);
            if (!v.empty()) {
                hints.prefix_key = std::move(v);
                hints.any = true;
            }
        }
        if (json_hint_string("cyber_task_class", raw)) {
            std::string v = sanitize_hint(raw);
            if (!v.empty()) {
                hints.task_class = std::move(v);
                hints.any = true;
            }
        }
        if (data.is_object()) {
            try {
                if (data.contains("priority") && !data.at("priority").is_null()) {
                    int64_t v = 0;
                    if (parse_hint_json_int(data.at("priority"), v)) {
                        hints.priority = clamp_hint_priority(v);
                        hints.any = true;
                    }
                }
                if (data.contains("cyber_deadline_ms") &&
                    !data.at("cyber_deadline_ms").is_null()) {
                    int64_t v = 0;
                    if (parse_hint_json_int(data.at("cyber_deadline_ms"), v)) {
                        hints.deadline_ms = clamp_hint_deadline(v);
                        hints.any = true;
                    }
                }
            } catch (...) {
            }
        }
    }
    // HTTP header hints override JSON body hints (valid header only).
    {
        std::string raw;
        if (header_hint("x-cyber-session-id", raw)) {
            std::string v = sanitize_hint(raw);
            if (!v.empty()) {
                hints.session_id = std::move(v);
                hints.any = true;
            }
        }
        if (header_hint("x-cyber-prefix-key", raw)) {
            std::string v = sanitize_hint(raw);
            if (!v.empty()) {
                hints.prefix_key = std::move(v);
                hints.any = true;
            }
        }
        if (header_hint("x-cyber-task-class", raw)) {
            std::string v = sanitize_hint(raw);
            if (!v.empty()) {
                hints.task_class = std::move(v);
                hints.any = true;
            }
        }
        if (header_hint("x-cyber-priority", raw)) {
            int64_t v = 0;
            if (parse_hint_int_string(raw, v)) {
                hints.priority = clamp_hint_priority(v);
                hints.any = true;
            }
        }
        if (header_hint("x-cyber-deadline-ms", raw)) {
            int64_t v = 0;
            if (parse_hint_int_string(raw, v)) {
                hints.deadline_ms = clamp_hint_deadline(v);
                hints.any = true;
            }
        }
    }
    if (hints.any) {
        res->headers["X-Cyber-Priority"] = std::to_string(hints.priority);
        res->headers["X-Cyber-Queue-Policy"] = "priority-fifo";
        if (!hints.session_id.empty()) {
            res->headers["X-Cyber-Session-Id"] = hints.session_id;
        }
        if (!hints.prefix_key.empty()) {
            res->headers["X-Cyber-Prefix-Key"] = hints.prefix_key;
        }
        if (!hints.task_class.empty()) {
            res->headers["X-Cyber-Task-Class"] = hints.task_class;
        }
        if (hints.deadline_ms > 0) {
            res->headers["X-Cyber-Deadline-Ms"] = std::to_string(hints.deadline_ms);
        }
    }

    // Opt-in typed evidence / independent-verifier input. With the feature off
    // the fields are ignored exactly like any other unknown request field.
    cyber_llama::server_wiring::EvidenceInput cyber_evidence_input;
    if (ctx_server.cyber_wiring && ctx_server.cyber_wiring->active()) {
        cyber_evidence_input = cyber_evidence_input_from_json(data);
    }

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        // cyber-llama opt-in reasoning / admission gate (default OFF). The
        // tokenized prompt is rendered back to text so every prompt form
        // (string, token array, multimodal) is covered. A non-Allow decision is
        // fail-closed: the request never reaches a slot.
        if (ctx_server.cyber_wiring && ctx_server.cyber_wiring->active()) {
            std::string prompt_text;
            uint32_t prompt_tokens = 0;
            for (const server_tokens & input : inputs) {
                const llama_tokens & toks = input.get_tokens();
                prompt_tokens += static_cast<uint32_t>(toks.size());
                if (!prompt_text.empty()) prompt_text += "\n";
                for (llama_token tok : toks) {
                    prompt_text += common_token_to_piece(ctx_server.vocab, tok, false);
                }
            }
            const int32_t n_predict_req = json_value(data, "n_predict", -1);
            const uint32_t output_tokens =
                n_predict_req > 0
                    ? static_cast<uint32_t>(std::min<int32_t>(n_predict_req, 1 << 20))
                    : 512u;
            // Effective priority (header > JSON, clamped 0..8) drives both the
            // wiring gate and queue scheduling; stock default is 1.
            const int priority_req = hints.priority;
            const int64_t now_us = ggml_time_us();
            const auto cyber_request_decision =
                ctx_server.cyber_wiring->on_request(
                    static_cast<uint64_t>(now_us) * 1000ull,
                    static_cast<uint64_t>(now_us) / 1000ull,
                    cyber_request_id, prompt_text, prompt_tokens, output_tokens,
                    priority_req, cyber_evidence_input);
            if (!cyber_request_decision.allowed()) {
                const enum error_type type =
                    cyber_request_decision.kind ==
                            cyber_llama::server_wiring::DecisionKind::Red
                        ? ERROR_TYPE_PERMISSION
                        : (cyber_request_decision.reason.find("invalid-config") !=
                                   std::string::npos
                               ? ERROR_TYPE_SERVER
                               : ERROR_TYPE_UNAVAILABLE);
                SRV_WRN("cyber server wiring rejected request %s: %s\n",
                        cyber_request_id.c_str(),
                        cyber_request_decision.reason.c_str());
                res->error(format_error_response(cyber_request_decision.reason,
                                                 type));
                return res;
            }
            res->headers["X-Cyber-Reasoning-Request-Status"] =
                cyber_request_decision.adapter_status;
            res->headers["X-Cyber-Reasoning-Request-Receipt"] =
                cyber_request_decision.receipt_sha256;
            res->headers["X-Cyber-Scheduler-Request-Status"] =
                cyber_request_decision.scheduler_status;
        }

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();
            if (ctx_server.cyber_wiring && ctx_server.cyber_wiring->active()) {
                ctx_server.cyber_wiring->bind_task(task.id, cyber_request_id);
            }

            task.tokens = std::move(inputs[i]);
            task.params = server_task::params_from_json_cmpl(
                    ctx_server.vocab,
                    params,
                    meta->slot_n_ctx,
                    meta->logit_bias_eog,
                    data);
            task.id_slot = json_value(data, "id_slot", -1);

            // Apply bounded scheduling metadata; child tasks inherit these in
            // add_child(). Defaults keep no-hint requests byte-identical.
            task.priority    = hints.priority;
            task.session_id  = hints.session_id;
            task.prefix_key  = hints.prefix_key;
            task.deadline_ms = hints.deadline_ms;
            task.task_class  = hints.task_class;
            task.clamp_metadata();

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    const int child_id = rd.get_new_id();
                    if (ctx_server.cyber_wiring &&
                        ctx_server.cyber_wiring->active()) {
                        ctx_server.cyber_wiring->bind_task(child_id,
                                                           cyber_request_id);
                    }
                    task.add_child(task.id, child_id);
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        const int64_t cyber_now_us = ggml_time_us();
        const uint64_t cyber_now_ns = static_cast<uint64_t>(cyber_now_us) * 1000ull;
        const uint64_t cyber_now_ms = static_cast<uint64_t>(cyber_now_us) / 1000ull;
        if (all_results.is_terminated) {
            if (ctx_server.cyber_wiring) {
                ctx_server.cyber_wiring->on_cancel(cyber_now_ns, cyber_now_ms,
                                                  cyber_request_id);
            }
            return res; // connection is closed
        } else if (all_results.error) {
            if (ctx_server.cyber_wiring) {
                ctx_server.cyber_wiring->on_complete(cyber_now_ns, cyber_now_ms,
                                                    cyber_request_id, false);
            }
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            std::string cyber_response_status = "SKIPPED";
            std::string cyber_response_receipt;
            for (auto & res_result : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res_result.get()) != nullptr);
                if (ctx_server.cyber_wiring && ctx_server.cyber_wiring->active()) {
                    const auto * final_result =
                        dynamic_cast<server_task_result_cmpl_final*>(res_result.get());
                    const auto cyber_response_decision =
                        ctx_server.cyber_wiring->on_response(
                            cyber_now_ns, cyber_now_ms, cyber_request_id,
                            final_result->content);
                    cyber_response_status = cyber_response_decision.adapter_status;
                    cyber_response_receipt = cyber_response_decision.receipt_sha256;
                    if (!cyber_response_decision.allowed()) {
                        const enum error_type type =
                            cyber_response_decision.kind ==
                                    cyber_llama::server_wiring::DecisionKind::Red
                                ? ERROR_TYPE_PERMISSION
                                : (cyber_response_decision.reason.find(
                                           "invalid-config") != std::string::npos
                                       ? ERROR_TYPE_SERVER
                                       : ERROR_TYPE_UNAVAILABLE);
                        SRV_WRN("cyber server wiring rejected response %s: %s\n",
                                cyber_request_id.c_str(),
                                cyber_response_decision.reason.c_str());
                        ctx_server.cyber_wiring->on_complete(
                            cyber_now_ns, cyber_now_ms, cyber_request_id, false);
                        res->error(format_error_response(
                            cyber_response_decision.reason, type));
                        return res;
                    }
                }
                arr.push_back(res_result->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (ctx_server.cyber_wiring && ctx_server.cyber_wiring->active()) {
                res->headers["X-Cyber-Reasoning-Response-Status"] =
                    cyber_response_status;
                res->headers["X-Cyber-Reasoning-Response-Receipt"] =
                    cyber_response_receipt;
            }
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }
                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
            if (ctx_server.cyber_wiring) {
                ctx_server.cyber_wiring->on_complete(cyber_now_ns, cyber_now_ms,
                                                    cyber_request_id, true);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // Bounded rolling-window firewall for streamed content. The full
        // adapter runs on the request and on final non-stream text; streamed
        // deltas are scanned before they are forwarded so an injection cannot
        // be emitted wholesale.
        const auto cyber_result_content =
            [](server_task_result * result) -> const std::string * {
                if (auto * final = dynamic_cast<server_task_result_cmpl_final *>(result)) {
                    return &final->content;
                }
                if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result)) {
                    return &partial->content;
                }
                return nullptr;
            };

        if (ctx_server.cyber_wiring && ctx_server.cyber_wiring->active()) {
            if (const std::string * first_content =
                    cyber_result_content(first_result.get())) {
                const int64_t now_us = ggml_time_us();
                const auto cyber_first_decision =
                    ctx_server.cyber_wiring->on_stream_delta(
                        static_cast<uint64_t>(now_us) * 1000ull,
                        static_cast<uint64_t>(now_us) / 1000ull,
                        cyber_request_id, *first_content);
                if (!cyber_first_decision.allowed()) {
                    ctx_server.cyber_wiring->on_complete(
                        static_cast<uint64_t>(now_us) * 1000ull,
                        static_cast<uint64_t>(now_us) / 1000ull, cyber_request_id,
                        false);
                    res->error(format_error_response(
                        cyber_first_decision.reason, ERROR_TYPE_PERMISSION));
                    return res;
                }
            }
        }

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->next = [res_this = res.get(), res_type, &req,
                     cyber_wiring =
                         (ctx_server.cyber_wiring &&
                          ctx_server.cyber_wiring->active())
                             ? ctx_server.cyber_wiring.get()
                             : nullptr,
                     cyber_request_id,
                     cyber_result_content = cyber_result_content,
                     cyber_accounted = false](std::string & output) mutable -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            try {
                if (req.should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    if (!cyber_accounted && cyber_wiring != nullptr) {
                        const int64_t now_us = ggml_time_us();
                        cyber_wiring->on_cancel(
                            static_cast<uint64_t>(now_us) * 1000ull,
                            static_cast<uint64_t>(now_us) / 1000ull,
                            cyber_request_id);
                        cyber_accounted = true;
                    }
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    if (!cyber_accounted && cyber_wiring != nullptr) {
                        const int64_t now_us = ggml_time_us();
                        cyber_wiring->on_complete(
                            static_cast<uint64_t>(now_us) * 1000ull,
                            static_cast<uint64_t>(now_us) / 1000ull,
                            cyber_request_id, true);
                        cyber_accounted = true;
                    }
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                auto result = rd.next(req.should_stop);
                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(req.should_stop());
                    if (!cyber_accounted && cyber_wiring != nullptr) {
                        const int64_t now_us = ggml_time_us();
                        cyber_wiring->on_cancel(
                            static_cast<uint64_t>(now_us) * 1000ull,
                            static_cast<uint64_t>(now_us) / 1000ull,
                            cyber_request_id);
                        cyber_accounted = true;
                    }
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    if (!cyber_accounted && cyber_wiring != nullptr) {
                        const int64_t now_us = ggml_time_us();
                        cyber_wiring->on_complete(
                            static_cast<uint64_t>(now_us) * 1000ull,
                            static_cast<uint64_t>(now_us) / 1000ull,
                            cyber_request_id, false);
                        cyber_accounted = true;
                    }
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    if (cyber_wiring != nullptr) {
                        if (const std::string * content =
                                cyber_result_content(result.get())) {
                            const int64_t now_us = ggml_time_us();
                            const auto cyber_stream_decision =
                                cyber_wiring->on_stream_delta(
                                    static_cast<uint64_t>(now_us) * 1000ull,
                                    static_cast<uint64_t>(now_us) / 1000ull,
                                    cyber_request_id, *content);
                            if (!cyber_stream_decision.allowed()) {
                                output = format_error(
                                    res_type,
                                    format_error_response(
                                        cyber_stream_decision.reason,
                                        ERROR_TYPE_PERMISSION));
                                cyber_wiring->on_complete(
                                    static_cast<uint64_t>(now_us) * 1000ull,
                                    static_cast<uint64_t>(now_us) / 1000ull,
                                    cyber_request_id, false);
                                cyber_accounted = true;
                                return false;
                            }
                        }
                    }
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                if (!cyber_accounted && cyber_wiring != nullptr) {
                    const int64_t now_us = ggml_time_us();
                    cyber_wiring->on_complete(
                        static_cast<uint64_t>(now_us) * 1000ull,
                        static_cast<uint64_t>(now_us) / 1000ull, cyber_request_id,
                        false);
                    cyber_accounted = true;
                }

                // terminate on exception
                return false;
            }
        };
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    // Refuse a request that would wake a sleeping model during quiet hours.
    // Admin/vocab endpoints stay observable, but waking the server reloads the
    // weights: that is a local model load and is forbidden in [21:00,09:00)
    // without an explicit override or the development toggle. Returns nullptr
    // when there is nothing to refuse (not sleeping, or the window allows work).
    auto sleep_wake_refusal = [this]() -> std::unique_ptr<server_res_generator> {
        if (!queue_tasks.is_sleeping()) {
            return nullptr;
        }
        int32_t local_hour = -1;
        int32_t in_sleep_window = 0;
        char reason[128] = {};
        if (cyber_llama_check_sleep_window(-1, -1, 0, &local_hour, &in_sleep_window, reason, sizeof(reason)) >= 0) {
            return nullptr;
        }
        const char * reason_str = reason[0] ? reason : "NODATA:local-model-forbidden-quiet-hours";
        // bypass_sleep: build the response without waking the model
        auto res = create_response(true);
        res->status = 503;
        res->content_type = "application/json; charset=utf-8";
        res->data = std::string("{\"error\":\"") + reason_str + "\"}";
        SRV_WRN("sleep-window guard refused wake for request (local_hour=%d, reason=%s)\n",
                local_hour, reason_str);
        return res;
    };

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
        json all_metrics_def = json {
            {"counter", {{
                    {"name",  "prompt_tokens_total"},
                    {"help",  "Number of prompt tokens processed."},
                    {"value",  (uint64_t) res_task->n_prompt_tokens_processed_total}
            }, {
                    {"name",  "prompt_seconds_total"},
                    {"help",  "Prompt process time"},
                    {"value",  (uint64_t) res_task->t_prompt_processing_total / 1.e3}
            }, {
                    {"name",  "tokens_predicted_total"},
                    {"help",  "Number of generation tokens processed."},
                    {"value",  (uint64_t) res_task->n_tokens_predicted_total}
            }, {
                    {"name",  "tokens_predicted_seconds_total"},
                    {"help",  "Predict process time"},
                    {"value",  (uint64_t) res_task->t_tokens_generation_total / 1.e3}
            }, {
                    {"name",  "n_decode_total"},
                    {"help",  "Total number of llama_decode() calls"},
                    {"value",  res_task->n_decode_total}
            }, {
                    {"name",  "n_tokens_max"},
                    {"help",  "Largest observed n_tokens."},
                    {"value",  res_task->n_tokens_max}
            }, {
                    {"name",  "n_busy_slots_per_decode"},
                    {"help",  "Average number of busy slots per llama_decode() call"},
                    {"value",  (float) res_task->n_busy_slots_total / std::max((float) res_task->n_decode_total, 1.f)}
            }}},
            {"gauge", {{
                    {"name",  "prompt_tokens_seconds"},
                    {"help",  "Average prompt throughput in tokens/s."},
                    {"value",  res_task->n_prompt_tokens_processed ? 1.e3 / res_task->t_prompt_processing * res_task->n_prompt_tokens_processed : 0.}
            },{
                    {"name",  "predicted_tokens_seconds"},
                    {"help",  "Average generation throughput in tokens/s."},
                    {"value",  res_task->n_tokens_predicted ? 1.e3 / res_task->t_tokens_generation * res_task->n_tokens_predicted : 0.}
            },{
                    {"name",  "requests_processing"},
                    {"help",  "Number of requests processing."},
                    {"value",  (uint64_t) res_task->n_processing_slots}
            },{
                    {"name",  "requests_deferred"},
                    {"help",  "Number of requests deferred."},
                    {"value",  (uint64_t) res_task->n_tasks_deferred}
            }}}
        };

        std::stringstream prometheus;

        for (const auto & el : all_metrics_def.items()) {
            const auto & type        = el.key();
            const auto & metrics_def = el.value();

            for (const auto & metric_def : metrics_def) {
                const std::string name = metric_def.at("name");
                const std::string help = metric_def.at("help");

                auto value = json_value(metric_def, "value", 0.);
                prometheus << "# HELP llamacpp:" << name << " " << help  << "\n"
                            << "# TYPE llamacpp:" << name << " " << type  << "\n"
                            << "llamacpp:"        << name << " " << value << "\n";
            }
        }

        // cyber-llama adaptive loop depth telemetry (always emitted; zero/off
        // values when CYBER_LLAMA_ADAPTIVE_DEPTH is not enabled).
        {
            const auto emit_metric = [&](const char * type, const char * name, const char * help, const auto & value) {
                prometheus << "# HELP llamacpp:" << name << " " << help << "\n"
                           << "# TYPE llamacpp:" << name << " " << type << "\n"
                           << "llamacpp:"        << name << " " << value << "\n";
            };
            emit_metric("gauge",   "cyber_adaptive_depth_enabled", "1 if server-side adaptive loop depth is enabled, else 0", ctx_server.cyber_adaptive_enabled.load());
            emit_metric("counter", "cyber_adaptive_depth_decisions_total", "Total adaptive loop depth decisions made from previous-token statistics", ctx_server.cyber_adaptive_decisions_total.load());
            emit_metric("counter", "cyber_adaptive_depth_decisions_ok_total", "Adaptive loop depth decisions that succeeded", ctx_server.cyber_adaptive_decisions_ok.load());
            emit_metric("counter", "cyber_adaptive_depth_fallbacks_total", "Adaptive loop depth failures that fell back to configured loops", ctx_server.cyber_adaptive_fallbacks_total.load());
            emit_metric("counter", "cyber_adaptive_depth_apply_total", "Context loop config setter calls issued before decode", ctx_server.cyber_adaptive_apply_total.load());
            emit_metric("gauge",   "cyber_adaptive_depth_last_n_loops", "Last adaptive loop depth n_loops value", ctx_server.cyber_adaptive_last_n_loops.load());
            emit_metric("gauge",   "cyber_adaptive_depth_min_loops", "Configured adaptive loop depth minimum", ctx_server.cyber_adaptive_min_loops.load());
            emit_metric("gauge",   "cyber_adaptive_depth_max_loops", "Configured adaptive loop depth maximum", ctx_server.cyber_adaptive_max_loops.load());

            // cyber-llama loop overhead telemetry (sampled from ABI v7 loop
            // counters on the decode thread after every successful decode).
            {
                const uint64_t samples = ctx_server.cyber_loop_decode_samples_total.load();
                const uint64_t sum     = ctx_server.cyber_loop_core_passes_sum.load();
                const double   avg     = samples > 0 ? static_cast<double>(sum) / static_cast<double>(samples) : 0.0;
                emit_metric("gauge",   "cyber_loop_mode", "Configured native loop mode (0 off, 1 Banach core, 2 HEUN RK2 midpoint, 3 accelerated fixed-point, 4 RK4 residual, 5 adaptive trust region)", ctx_server.cyber_loop_mode.load());
                emit_metric("gauge",   "cyber_loop_n_loops", "Configured native loop passes", ctx_server.cyber_loop_n_loops.load());
                emit_metric("gauge",   "cyber_loop_native_supported", "1 if the loaded architecture supports native loop mode", ctx_server.cyber_loop_native_supported.load());
                emit_metric("gauge",   "cyber_loop_core_evaluations", "Configured core evaluations per decode (mode 1 -> n_loops, mode 2 -> 2*n_loops, mode 3 -> n_loops, mode 4 -> 4*n_loops, mode 5 -> n_loops)", ctx_server.cyber_loop_core_evals.load());
                emit_metric("counter", "cyber_loop_core_passes_total", "Accumulated core evaluations reported by the loop telemetry ABI", ctx_server.cyber_loop_core_passes_total.load());
                emit_metric("gauge",   "cyber_loop_core_passes_last_decode", "Core evaluations in the last successful llama_decode()", ctx_server.cyber_loop_core_passes_last_decode.load());
                emit_metric("gauge",   "cyber_loop_core_passes_max_decode", "Maximum core evaluations observed in one llama_decode()", ctx_server.cyber_loop_core_passes_max_decode.load());
                emit_metric("counter", "cyber_loop_decode_samples_total", "Successful llama_decode() calls sampled for loop overhead", samples);
                emit_metric("gauge",   "cyber_loop_core_passes_avg_decode", "Mean core evaluations per sampled llama_decode()", avg);
            }

            // cyber-llama DoLa-on-Loops telemetry (always emitted; zeros/off
            // when CYBER_LLAMA_DOLA is not enabled).
            emit_metric("gauge",   "cyber_dola_requested", "1 if CYBER_LLAMA_DOLA=1 requested the DoLa sampling seam", ctx_server.cyber_dola_requested.load());
            emit_metric("gauge",   "cyber_dola_enabled", "1 if the server DoLa sampling hook is armed, else 0", ctx_server.cyber_dola_enabled.load());
            emit_metric("gauge",   "cyber_dola_cross_pass_available", "1 if shallow-pass logits are available for cross-pass contrast, else 0", ctx_server.cyber_dola_cross_pass_available.load());
            emit_metric("gauge",   "cyber_dola_beta", "DoLa contrast beta", ctx_server.cyber_dola_beta.load());
            emit_metric("gauge",   "cyber_dola_plausibility_alpha", "DoLa adaptive plausibility alpha", ctx_server.cyber_dola_plausibility_alpha.load());
            emit_metric("gauge",   "cyber_dola_kl_max", "DoLa KL divergence budget in nats", ctx_server.cyber_dola_kl_max.load());
            emit_metric("counter", "cyber_dola_attempts_total", "Sampling steps reaching the DoLa seam", ctx_server.cyber_dola_attempts_total.load());
            emit_metric("counter", "cyber_dola_applied_total", "Sampling steps where guarded DoLa contrast was applied", ctx_server.cyber_dola_applied_total.load());
            emit_metric("counter", "cyber_dola_unavailable_total", "DoLa attempts with NODATA:dola-cross-pass-unavailable", ctx_server.cyber_dola_unavailable_total.load());
            emit_metric("counter", "cyber_dola_fallbacks_total", "DoLa attempts that fell back to unmodified deep logits", ctx_server.cyber_dola_fallbacks_total.load());
            emit_metric("counter", "cyber_dola_top_changed_total", "Applied DoLa steps where the top token changed", ctx_server.cyber_dola_top_changed_total.load());
            emit_metric("gauge",   "cyber_dola_last_kl", "Last applied DoLa KL divergence", ctx_server.cyber_dola_last_kl.load());
            emit_metric("gauge",   "cyber_dola_last_entropy_after", "Last applied DoLa entropy after contrast", ctx_server.cyber_dola_last_entropy_after.load());
            emit_metric("gauge",   "cyber_dola_gate_status", "DoLa gate outcome (0 armed, 1 not requested, 2 no context, 3 telemetry failed, 4 requires native multi-pass loop, 5 shallow pass >= loops, 6 shallow capture unavailable, 7 shallow pass invalid, 8 invalid env)", ctx_server.cyber_dola_gate_code.load());
            emit_metric("gauge",   "cyber_dola_requires_multi_pass", "1 if DoLa was requested but the loop has fewer than 2 passes (K=1 control is not DoLa-matched)", ctx_server.cyber_dola_gate_code.load() == static_cast<int32_t>(cyber_dola_gate_status::RequiresNativeMultiPassLoop) ? 1 : 0);
            emit_metric("gauge",   "cyber_dola_shallow_pass", "Configured shallow loop pass for the DoLa tap", ctx_server.cyber_dola_shallow_pass.load());
            emit_metric("gauge",   "cyber_dola_shallow_status", "Last shallow-tap status (-1 unset, 0 available, negative typed NODATA)", ctx_server.cyber_dola_shallow_status.load());
            emit_metric("counter", "cyber_dola_backend_sampling_skips_total", "DoLa attempts skipped because a backend sampler already selected the token", ctx_server.cyber_dola_backend_sampling_skips_total.load());
            emit_metric("counter", "cyber_dola_backend_disabled_total", "Tasks where backend sampling was disabled because DoLa was armed", ctx_server.cyber_dola_backend_disabled_total.load());
            emit_metric("counter", "cyber_dola_adaptive_below_shallow_total", "Adaptive-depth decisions at or below the DoLa shallow pass (DoLa unavailable for that decode)", ctx_server.cyber_dola_adaptive_below_shallow_total.load());
            emit_metric("counter", "cyber_dola_capture_disarmed_total", "DoLa shallow graph captures disarmed after a structural tap failure", ctx_server.cyber_dola_capture_disarmed_total.load());

            // final-response diagnostics (always emitted; zero on valid output).
            emit_metric("counter", "cyber_output_utf8_replaced_bytes_total", "Invalid UTF-8 bytes replaced with U+FFFD at the final non-stream response boundary", ctx_server.cyber_output_utf8_replaced_bytes_total.load());
            emit_metric("counter", "cyber_output_utf8_sanitized_responses_total", "Final non-stream responses whose content needed UTF-8 repair", ctx_server.cyber_output_utf8_sanitized_responses_total.load());
            emit_metric("counter", "cyber_empty_eos_responses_total", "Final non-stream responses that were empty because the first sampled token was EOS", ctx_server.cyber_empty_eos_responses_total.load());

            // cyber-llama prompt-cache / checkpoint storage codec telemetry
            // (always emitted; zero/off when CYBER_LLAMA_KV_CACHE_CODEC is unset).
            emit_metric("gauge",   "cyber_kv_cache_codec_requested", "1 if CYBER_LLAMA_KV_CACHE_CODEC requested a storage codec", cyber_kv_cache_codec::g_requested.load());
            emit_metric("gauge",   "cyber_kv_cache_codec_enabled", "1 if a non-lossless prompt-cache/checkpoint codec is active", cyber_kv_cache_codec::g_enabled.load());
            emit_metric("gauge",   "cyber_kv_cache_codec_id", "Active storage codec id (0 lossless, 1 kvql8, 2 kvql4, 3 shard, 4 astr, 5 stack)", cyber_kv_cache_codec::g_codec_id.load());
            emit_metric("counter", "cyber_kv_cache_codec_saves_total", "Serialized state blobs wrapped by the storage codec", cyber_kv_cache_codec::g_saves_total.load());
            emit_metric("counter", "cyber_kv_cache_codec_loads_total", "Serialized state blobs verified and decoded by the storage codec", cyber_kv_cache_codec::g_loads_total.load());
            emit_metric("counter", "cyber_kv_cache_codec_errors_total", "Storage codec typed errors (malformed/tamper/guard/limit)", cyber_kv_cache_codec::g_errors_total.load());
            emit_metric("counter", "cyber_kv_cache_codec_fallbacks_total", "Saves where all blocks used the raw lossless fallback lane", cyber_kv_cache_codec::g_fallbacks_total.load());
            emit_metric("counter", "cyber_kv_cache_codec_raw_bytes_total", "Total raw state bytes seen by the storage codec", cyber_kv_cache_codec::g_raw_bytes_total.load());
            emit_metric("counter", "cyber_kv_cache_codec_stored_bytes_total", "Total stored state bytes produced/consumed by the storage codec", cyber_kv_cache_codec::g_stored_bytes_total.load());
            emit_metric("gauge",   "cyber_kv_cache_codec_last_raw_bytes", "Last storage codec raw state size in bytes", cyber_kv_cache_codec::g_last_raw_bytes.load());
            emit_metric("gauge",   "cyber_kv_cache_codec_last_stored_bytes", "Last storage codec stored size in bytes", cyber_kv_cache_codec::g_last_stored_bytes.load());
            emit_metric("gauge",   "cyber_kv_cache_codec_last_ratio", "Last storage codec raw/stored byte ratio", cyber_kv_cache_codec::g_last_ratio.load());

            // R280 typed KV-options validation + receipt telemetry (always
            // emitted; default is valid lossless with a deterministic SHA).
            emit_metric("gauge",   "cyber_kv_cache_config_valid", "1 if resolved typed KV config passed validation and receipt verification", cyber_kv_cache_codec::g_config_valid.load());
            emit_metric("gauge",   "cyber_kv_cache_config_status_code", "Typed KV config status code (0 OK, negative typed reject)", cyber_kv_cache_codec::g_config_status_code.load());
            emit_metric("gauge",   "cyber_kv_cache_config_sha256_present", "1 if the resolved KV config carries a canonical SHA-256 receipt", cyber_kv_cache_codec::g_config_sha256_present.load());
            {
                const auto kv_meta = cyber_kv_cache_codec::config_meta_snapshot();
                prometheus << "# HELP llamacpp:cyber_kv_cache_config_receipt Typed resolved KV configuration receipt (label values are bounded fixed tokens)\n"
                           << "# TYPE llamacpp:cyber_kv_cache_config_receipt gauge\n"
                           << "llamacpp:cyber_kv_cache_config_receipt{status=\"" << cyber_kv_cache_codec::prom_escape_label(kv_meta.status)
                           << "\",typed_codec=\"" << cyber_kv_cache_codec::prom_escape_label(kv_meta.typed_codec)
                           << "\",sources=\"" << cyber_kv_cache_codec::prom_escape_label(kv_meta.applied_sources)
                           << "\",sha256=\"" << cyber_kv_cache_codec::prom_escape_label(kv_meta.sha256)
                           << "\"} 1\n";
            }

            // Cyber attention-KV seam / resident compressed storage telemetry
            // (always emitted; zero/off when not requested; live snapshot from
            // the production llama_kv_cache stats ABI).
            {
                const char * res_codec  = std::getenv("CYBER_LLAMA_KV_RESIDENT_CODEC");
                const char * seam_codec = std::getenv("CYBER_LLAMA_KV_SEAM_CODEC");
                const bool res_req  = res_codec  && *res_codec  && std::string(res_codec)  != "off";
                const bool seam_req = seam_codec && *seam_codec && std::string(seam_codec) != "off";
                const llama_cyber_kv_seam_stats st = ctx_server.cyber_kv_seam_stats();
                emit_metric("gauge",   "cyber_kv_resident_requested", "1 if CYBER_LLAMA_KV_RESIDENT_CODEC requested resident compressed KV", res_req ? 1 : 0);
                emit_metric("gauge",   "cyber_kv_seam_requested", "1 if CYBER_LLAMA_KV_SEAM_CODEC requested the shadow codec seam", seam_req ? 1 : 0);
                emit_metric("gauge",   "cyber_kv_seam_enabled", "1 if the attention-KV seam is active in the live context", st.enabled);
                emit_metric("gauge",   "cyber_kv_resident_enabled", "1 if resident compressed KV storage is active in the live context", st.resident);
                emit_metric("gauge",   "cyber_kv_resident_codec", "Active attention-KV codec id (0 off, 1 identity, 2 strkv, 3 kvmp, 4 kvre, 5 ptq)", st.codec);
                emit_metric("counter", "cyber_kv_seam_transform_calls_total", "Shadow seam row transforms executed", st.transform_calls);
                emit_metric("counter", "cyber_kv_seam_fallback_calls_total", "Shadow seam counted fallbacks", st.fallback_calls);
                emit_metric("counter", "cyber_kv_resident_write_cells_total", "Resident store cells written", st.resident_write_cells);
                emit_metric("counter", "cyber_kv_resident_read_calls_total", "Resident store read (decode) calls", st.resident_read_calls);
                emit_metric("counter", "cyber_kv_resident_encode_calls_total", "Resident block encode calls", st.resident_encode_calls);
                emit_metric("counter", "cyber_kv_resident_decode_calls_total", "Resident block decode calls", st.resident_decode_calls);
                emit_metric("counter", "cyber_kv_resident_fallback_calls_total", "Resident blocks stored via exact raw fallback", st.resident_fallback_calls);
                emit_metric("counter", "cyber_kv_resident_errors_total", "Resident store typed errors (fail-closed)", st.resident_errors);
                emit_metric("counter", "cyber_kv_resident_nonfinite_total", "Resident store non-finite detections", st.resident_nonfinite);
                emit_metric("gauge",   "cyber_kv_resident_bytes", "Current resident compressed KV store bytes (allocated blocks)", st.resident_bytes);
                emit_metric("gauge",   "cyber_kv_resident_stock_bytes", "Stock F16/F32 KV bytes for the same cache capacity", st.resident_stock_bytes);
                emit_metric("gauge",   "cyber_kv_resident_blocks_initialized", "Resident KV blocks initialized", st.resident_blocks_initialized);
                emit_metric("gauge",   "cyber_kv_resident_blocks_total", "Resident KV blocks total capacity", st.resident_blocks_total);
                emit_metric("gauge",   "cyber_kv_resident_rel_error_max", "Max resident block relative Frobenius error", st.resident_rel_error_max);
            }

            // Layer 1 priority-FIFO queue observability (always emitted; zero
            // when no prioritized inference task has been enqueued).
            emit_metric("counter", "cyber_llama_queue_priority_tasks_total", "Inference tasks enqueued with priority above default (1)", ctx_server.queue_tasks.priority_tasks_total());
            emit_metric("gauge",   "cyber_llama_queue_max_priority", "Highest inference task priority observed (0 = none yet; default priority is 1)", ctx_server.queue_tasks.max_priority());
        }

        // cyber-llama server reasoning / request-lifecycle wiring metrics
        // (always emitted; zero/off values when not opted in).
        if (ctx_server.cyber_wiring) {
            prometheus << ctx_server.cyber_wiring->render_metrics(
                "llamacpp:cyber_llama_server_wiring_");
        }

        res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->t_start);
        res->content_type = "text/plain; version=0.0.4";
        res->status = 200;
        res->data = prometheus.str();
        return res;
    };

    this->get_slots = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto * res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->slots_data);
        return res;
    };

    this->post_slots = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        task_params tparams;
        tparams.sampling = params.sampling;
        json default_generation_settings_for_props = json {
            { "params", tparams.to_json(true) },
            { "n_ctx",  meta->slot_n_ctx },
        };

        std::string tmpl_default = common_chat_templates_source(meta->chat_params.tmpls.get(), "");
        std::string tmpl_tools   = common_chat_templates_source(meta->chat_params.tmpls.get(), "tool_use");

        json props = {
            { "default_generation_settings", default_generation_settings_for_props },
            { "total_slots",                 params.n_parallel },
            { "model_alias",                 meta->model_name },
            { "model_path",                  meta->model_path },
            { "modalities",                  json {
                {"vision", meta->has_inp_image},
                {"audio",  meta->has_inp_audio},
            } },
            { "media_marker",                get_media_marker() },
            { "endpoint_slots",              params.endpoint_slots },
            { "endpoint_props",              params.endpoint_props },
            { "endpoint_metrics",            params.endpoint_metrics },
            { "webui",                       params.webui },
            { "webui_settings",              meta->json_webui_settings },
            { "chat_template",               tmpl_default },
            { "chat_template_caps",          meta->chat_template_caps },
            { "bos_token",                   meta->bos_token_str },
            { "eos_token",                   meta->eos_token_str },
            { "build_info",                  meta->build_info },
            { "is_sleeping",                 queue_tasks.is_sleeping() },
        };
        if (params.use_jinja) {
            if (!tmpl_tools.empty()) {
                props["chat_template_tool_use"] = tmpl_tools;
            }
        }
        res->ok(props);
        return res;
    };

    this->post_props = [this, sleep_wake_refusal](const server_http_req &) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR);
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);

        json prompt = body_parsed.at("prompt");
        llama_tokens tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true);
        res->ok({{"input_tokens", static_cast<int>(tokens.size())}});
        return res;
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        json models = {
            {"models", {
                {
                    {"name",  meta->model_name},
                    {"model", meta->model_name},
                    {"modified_at", ""},
                    {"size", ""},
                    {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                    {"type", "model"},
                    {"description", ""},
                    {"tags", {""}},
                    {"capabilities", meta->has_mtmd ? json({"completion","multimodal"}) : json({"completion"})},
                    {"parameters", ""},
                    {"details", {
                        {"parent_model", ""},
                        {"format", "gguf"},
                        {"family", ""},
                        {"families", {""}},
                        {"parameter_size", ""},
                        {"quantization_level", ""}
                    }}
                }
            }},
            {"object", "list"},
            {"data", {
                {
                    {"id",       meta->model_name},
                    {"aliases",  meta->model_aliases},
                    {"tags",     meta->model_tags},
                    {"object",   "model"},
                    {"created",  std::time(0)},
                    {"owned_by", "llamacpp"},
                    {"meta",     {
                        {"vocab_type",  meta->model_vocab_type},
                        {"n_vocab",     meta->model_vocab_n_tokens},
                        {"n_ctx_train", meta->model_n_ctx_train},
                        {"n_embd",      meta->model_n_embd_inp},
                        {"n_params",    meta->model_n_params},
                        {"size",        meta->model_size},
                    }},
                },
            }}
        };

        res->ok(models);
        return res;
    };

    this->post_tokenize = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens");
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
            res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);

        // if true, use TEI API format, otherwise use Jina API format
        // Jina: https://jina.ai/reranker/
        // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
        bool is_tei_format = body.contains("texts");

        json query;
        if (body.count("query") == 1) {
            query = body.at("query");
            if (!query.is_string()) {
                res->error(format_error_response("\"query\" must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        } else {
            res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::vector<std::string> documents = json_value(body, "documents",
                                             json_value(body, "texts", std::vector<std::string>()));
        if (documents.empty()) {
            res->error(format_error_response("\"documents\" must be a non-empty string array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        int top_n = json_value(body, "top_n", (int)documents.size());

        // create and queue the task
        json responses = json::array();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            tasks.reserve(documents.size());
            for (size_t i = 0; i < documents.size(); i++) {
                auto tmp = format_prompt_rerank(ctx_server.model, ctx_server.vocab, ctx_server.mctx, query, documents[i]);
                server_task task = server_task(SERVER_TASK_TYPE_RERANK);
                task.id     = rd.get_new_id();
                task.tokens = std::move(tmp);
                tasks.push_back(std::move(task));
            }
            rd.post_tasks(std::move(tasks));
        }

        // wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);

        // collect results
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
                responses.push_back(res->to_json());
            }
        }

        // write JSON response
        json root = format_response_rerank(
            body,
            meta->model_name,
            responses,
            is_tei_format,
            documents,
            top_n);

        res->ok(root);
        return res;
    };

    this->get_lora_adapters = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this, sleep_wake_refusal](const server_http_req & req) {
        if (auto refusal = sleep_wake_refusal()) {
            return refusal;
        }
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    auto tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = 2; // default to Euclidean/L2 norm
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize");
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

#endif // CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST || CYBER_LLAMA_SERVER_LOOP_DOLA_STANDALONE_TEST
