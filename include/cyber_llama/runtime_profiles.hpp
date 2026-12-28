#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic runtime-profile configuration store / validator
// prototype (clean-room, R161; KV compression policy settings added R269;
// KVMP v2 wire options added R377).
//
// Standalone C++17, classical scalar CPU only, no external dependencies, no
// randomness, no wall clock, no network, no writes. It models the runtime
// profile surface for nextgen inference, scheduler, loop, latent-hop, steering,
// DoLa contrast, context zones, quiet-hours policy and the KV compression
// policy seam (long_horizon_kv / server_kv_options):
//   * typed schema (bool / int / double / enum) with explicit safe bounds,
//     defaults and cross-field conflict rules (incl. the 1.25x loop KV cap,
//     0.88 VRAM fraction cap, 8 GiB active VRAM envelope, context zone sum);
//   * named profiles (built-in and file-defined) and per-model overrides;
//   * layered precedence: code default < named profile < file settings <
//     model override < env < explicit request;
//   * fail-closed validation of unknown keys, unsafe/experimental unknown
//     options, wrong types, non-finite numbers, out-of-range values, invalid
//     enums and cross-field conflicts;
//   * a read-only JSON-subset parser with byte-size and nesting-depth caps,
//     duplicate-key rejection, strict string escapes and bounded recursion;
//   * canonical deterministic JSON serialization + FIPS 180-4 SHA-256 profile
//     and receipt digests, provenance/source per field, tamper verification;
//   * merge / diff / full and partial rollback, with atomic failure semantics;
//   * quiet-hours fail-closed gate with distinct explicit-override and dev-mode
//     tokens (OK:sleep-window-override / OK:dev-mode), persisted profiles can
//     never enable an override or dev mode;
//   * secret-key/value/raw-file rejection (RED:secret-rejected, never echoing
//     the secret) and fail-closed typed NODATA/RED errors.
//
// No quantum, plasma, physical-spacetime, accelerated-inference or live-model
// accuracy claim is made. Test fixtures are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cyber_llama {
namespace runtime_profiles {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr size_t kDefaultMaxFileBytes = 64u * 1024u;
inline constexpr size_t kHardMaxFileBytes = 1024u * 1024u;
inline constexpr uint32_t kDefaultMaxJsonDepth = 16u;
inline constexpr uint32_t kHardMaxJsonDepth = 32u;
inline constexpr uint32_t kHardMaxProfiles = 64u;
inline constexpr uint32_t kHardMaxModelOverrides = 64u;
inline constexpr uint32_t kHardMaxPatchEntries = 128u;
inline constexpr double kHardMaxKvRatio = 1.25;
inline constexpr int64_t kHardMaxActiveVramBytes =
        8LL * 1024LL * 1024LL * 1024LL;
inline constexpr size_t kDefaultMaxHistory = 64u;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Honest scope note for the prototype and its synthetic fixtures.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed status / errors
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoDataUnknownKey = -1,
    NoDataTypeMismatch = -2,
    NoDataOutOfRange = -3,
    NoDataNonFinite = -4,
    NoDataInvalidEnum = -5,
    NoDataConflict = -6,
    NoDataParseError = -7,
    NoDataTruncated = -8,
    NoDataFileTooLarge = -9,
    NoDataDepthExceeded = -10,
    NoDataDuplicateKey = -11,
    NoDataFileUnreadable = -12,
    NoDataUnknownProfile = -13,
    NoDataMissingKey = -14,
    NoDataUnsupportedVersion = -15,
    NoDataInvalidArgument = -16,
    NoDataRollbackUnavailable = -17,
    NoDataNoProfile = -18,
    NoDataLimitExceeded = -19,
    RedUnsafeOption = -20,
    RedSecretRejected = -21,
    RedDigestMismatch = -22,
    RedQuietPolicyLayer = -23,
};

const char * status_name(Status status) noexcept;
// Base token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_base_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

struct Error {
    Status status = Status::Ok;
    // Full typed token, base token plus ":<key>" when key is non-empty.
    std::string token = "OK";
    std::string key;
    std::string detail;
    bool ok() const noexcept { return status == Status::Ok; }
};

// ---------------------------------------------------------------------------
// Typed values, schema and settings
// ---------------------------------------------------------------------------

enum class ValueKind : int32_t { Invalid = 0, Bool, Int, Double, Enum };

// Values are bool, int64, double or string (enum). monostate is invalid/null.
using Value = std::variant<std::monostate, bool, int64_t, double, std::string>;
using Patch = std::map<std::string, Value>;
using EnvMap = std::map<std::string, std::string>;

ValueKind value_kind(const Value & value) noexcept;
const char * value_kind_name(ValueKind kind) noexcept;

inline Value make_bool(bool value) { return Value(value); }
inline Value make_int(int64_t value) { return Value(value); }
inline Value make_double(double value) { return Value(value); }
inline Value make_string(std::string value) { return Value(std::move(value)); }

// Field keys are dotted lower_snake_case: inference.*, scheduler.*, loop.*,
// hop.*, steering.*, dola.*, context.*, kv.*.
bool is_known_setting_key(std::string_view key) noexcept;

// KV compression codec/policy names: lossless, ckv2, mps, kvec, kvql, astr,
// shard, composed, kv-rot-entropy, kv-mixed-precision. Unknown/empty names are
// neither lossless nor lossy.
bool kv_codec_is_lossless(std::string_view codec) noexcept;
bool kv_codec_is_lossy(std::string_view codec) noexcept;

// Environment variable mapped to a setting key:
//   "scheduler.max_parallel_sessions" ->
//   "CYBER_LLAMA_PROFILE_SCHEDULER_MAX_PARALLEL_SESSIONS"
// Returns empty string for unknown keys.
std::string env_var_for_key(std::string_view key);

struct Settings {
    // inference
    int32_t threads_decode = 8;
    int32_t threads_prefill = 8;
    int32_t n_ctx = 8192;
    int32_t n_batch = 2048;
    int32_t n_ubatch = 512;
    int32_t n_gpu_layers = 0;
    bool flash_attn = false;
    std::string kv_cache_type = "f16";
    int64_t seed = 0;
    double temperature = 0.7;
    double top_p = 0.95;
    int32_t top_k = 40;
    double repeat_penalty = 1.1;

    // scheduler
    int32_t max_parallel_sessions = 8;
    int32_t chunk_prefill_tokens = 512;
    int64_t vram_headroom_bytes = 512LL * 1024LL * 1024LL;
    double vram_usable_fraction = 0.88;
    int64_t max_total_vram_bytes = kHardMaxActiveVramBytes;
    int32_t quiet_start_hour = 21;
    int32_t quiet_end_hour = 9;
    std::string quiet_hours_policy = "fail_closed";
    std::string adaptive_tuner = "off";

    // loop (looped transformer)
    //
    // Loop stays OFF by default and is opt-in only: loop.enabled=false and
    // loop.mode="off" in the default profile. loop.n_loops stays 1 so that
    // enabling the loop requires an explicit depth choice (the schema rejects
    // loop.enabled with n_loops < 2). alpha_0/decay_gamma follow the matched
    // LFM2.5-1.2B NLL dial: alpha 0.01 converged to baseline parity while the
    // previously shipped alpha 0.35 was worse than the unlooped baseline for
    // modes 2/3/4 (R413, descriptive 2x64-window evidence only), and
    // norm_match=1 was worse than norm_match=0 for every integrator mode.
    bool loop_enabled = false;
    // loop.mode: off | anchored_banach_core | heun_rk2_midpoint |
    // accelerated_fixed_point | rk4_residual | adaptive_trust_region. Numeric
    // aliases 0..5 and short names (banach, heun/rk2/midpoint,
    // accelerated/nesterov/heavyball, rk4/rk4_residual,
    // adaptive/trust/trust_region/adaptive_trust) normalize to these canonical
    // names, matching cyber_llama::loop::LoopMode (mode 4 RK4_RESIDUAL added
    // R335; mode 5 ADAPTIVE_TRUST_REGION added with the v2 loop lane).
    std::string loop_mode = "off";
    int32_t loop_n_loops = 1;
    int32_t loop_core_start = -1;
    int32_t loop_core_end = -1;
    double loop_alpha_0 = 0.01;
    double loop_decay_gamma = 0.9;
    bool loop_norm_match = false;
    bool loop_adaptive_depth = false;
    double loop_max_kv_ratio = 1.25;

    // hop (latent multi-hop routing)
    bool hop_enabled = false;
    int32_t hop_max_hops = 2;
    double hop_min_delta_cos = 0.05;
    double hop_rms_ratio_min = 0.5;
    double hop_rms_ratio_max = 2.0;
    bool hop_rollback_on_reject = true;
    bool hop_require_hidden_taps = true;
    int32_t hop_budget_tokens = 512;

    // steering
    std::string steering_mode = "off";
    double steering_strength = 0.0;
    int32_t steering_layer_start = -1;
    int32_t steering_layer_end = -1;
    int32_t steering_max_prefix_tokens = 64;

    // dola (contrastive layer decoding)
    bool dola_enabled = false;
    int32_t dola_early_exit_layer = 16;
    double dola_alpha = 0.4;
    double dola_temperature = 0.7;
    int32_t dola_candidate_top_k = 8;

    // context (4-zone Context OS)
    int32_t context_reserve_tokens = 512;
    double context_zone_a_ratio = 0.25;
    double context_zone_b_ratio = 0.25;
    double context_zone_c_ratio = 0.30;
    double context_zone_d_ratio = 0.20;
    int32_t context_prefix_cache_entries = 16;

    // kv compression policy (long_horizon_kv / server_kv_options seam).
    // Default ckv2/lossless is bit-exact so existing profiles keep exact KV.
    // Lossy arms are explicit opt-in and require their codec-specific bounds,
    // pinned protection enabled, a non-zero error budget (or lossless
    // fallback) and fail-closed quiet-hours policy.
    std::string kv_codec = "ckv2"; // lossless|ckv2|mps|kvec|kvql|astr|shard|composed|kv-rot-entropy|kv-mixed-precision
    int32_t kv_bits = 0;           // 0 = unused/automatic; codec-specific bounds
    int32_t kv_rank = 0;           // 0 = unused; codec-specific 1..1024/64
    int32_t kv_block = 0;          // 0 = unused/automatic; 1..4096
    bool kv_qjl = false;
    int32_t kv_qjl_projections = 0; // 0..256; must agree with kv.qjl
    double kv_error_budget = 0.0;   // relative Frobenius budget in [0, 0.25]
    bool kv_fallback = false;       // lossless/fallback permitted (lossy only)
    std::string kv_salience = "off"; // off|uniform (ASTR/SHARD/composed only)
    bool kv_pinned = true;          // pinned anchors always protected when lossy

    // KVMP (kv-mixed-precision) wire options. Every default reproduces the
    // legacy v1 wire exactly (cyber_llama::kvmp::KvMpConfig defaults), so an
    // unset profile keeps byte-identical KV output and the same profile digest.
    // Non-default values are only valid for kv.codec=kv-mixed-precision; the
    // v2-only extras additionally require kv.wire_version=2, and all existing
    // lossy safety rules (pinned, error budget/fallback, fail-closed quiet
    // policy, power-of-two tile) still apply.
    int32_t kv_wire_version = 1;      // 1 = v1 wire (default), 2 = opt-in v2 wire
    bool kv_compact_metadata = false; // v2: packed widths + raw scale elision
    bool kv_allow_w10 = false;        // v2: extended 10-bit rung
    bool kv_allow_w12 = false;        // v2: extended 12-bit rung
    bool kv_allow_w16 = false;        // v2: extended 16-bit rung
    int32_t kv_allocator = 0;         // 0 = legacy greedy, 1 = byte-saving refine
};

// Schema manifest (sorted by key) with type, bounds, enum members and default.
std::string schema_manifest_json();

// ---------------------------------------------------------------------------
// Layers, provenance, documents
// ---------------------------------------------------------------------------

enum class Layer : int32_t {
    Default = 0,
    NamedProfile = 1,
    File = 2,
    ModelOverride = 3,
    Env = 4,
    Request = 5,
};

const char * layer_name(Layer layer) noexcept;

struct Provenance {
    Layer layer = Layer::Default;
    std::string source = "code-default";
};

struct Document {
    uint32_t schema_version = kSchemaVersion;
    std::string profile; // optional selected named profile
    std::string model;   // optional selected model id for overrides
    Patch settings;      // file top-level settings
    std::map<std::string, Patch> profiles;
    std::map<std::string, Patch> model_overrides;
    // Loader trace only; never included in profile/settings digests.
    std::string origin = "memory";
};

struct ResolveInputs {
    std::string profile; // empty -> document.profile, else "default"
    std::string model;   // empty -> document.model
    EnvMap env;          // full env map is acceptable; unrelated vars ignored
    Patch request_patch; // explicit request overrides (highest layer)
};

struct ResolvedProfile {
    uint32_t schema_version = kSchemaVersion;
    Settings settings;
    std::map<std::string, Provenance> provenance;
    std::string selected_profile = "default";
    std::string selected_model;
    std::string canonical_json;
    std::string profile_sha256;
    std::string receipt_sha256;
};

struct ProfileChange {
    std::string key;
    Value before;
    Value after;
    std::string before_layer;
    std::string after_layer;
    std::string before_source;
    std::string after_source;
};

template <typename T> struct Outcome {
    bool ok = false;
    T value{};
    Error error;
};

// ---------------------------------------------------------------------------
// Hashing / canonical serialization / verification
// ---------------------------------------------------------------------------

// Lowercase 64-character SHA-256 hex digest (self-contained FIPS 180-4).
std::string sha256_hex(std::string_view data);

// Canonical settings JSON: {"schema_version":1,"settings":{sorted keys}},
// doubles quantized to 6 decimal places, stable fixed formatting. Additive
// default-inert fields (KVMP v2 wire options) are omitted while they hold their
// default so every pre-existing profile keeps its exact digest; they appear as
// soon as they are set to a non-default value. The schema manifest always lists
// every field.
std::string canonical_settings_json(const Settings & settings);
std::string canonical_profile_json(const ResolvedProfile & profile);
std::string canonical_receipt_json(const ResolvedProfile & profile);
std::string compute_profile_sha256(const Settings & settings);
std::string compute_receipt_sha256(const ResolvedProfile & profile);

// Recompute canonical JSON, profile digest, provenance completeness, schema
// validation, conflict rules and receipt digest. Any single-field tamper fails
// closed with *error = "RED:digest-mismatch:...".
bool verify_profile(const ResolvedProfile & profile, std::string * error = nullptr);

// ---------------------------------------------------------------------------
// Read-only JSON-subset loader
// ---------------------------------------------------------------------------

// Parse a Document from a JSON-subset string. Only objects, strings, numbers,
// booleans and null are accepted; nested profile/override patches are objects.
// Caps: byte size <= min(max_bytes, kHardMaxFileBytes), depth <=
// min(max_depth, kHardMaxJsonDepth). Duplicate keys, trailing bytes, comments,
// invalid escapes and non-finite/out-of-range numbers are rejected.
Outcome<Document> parse_document_json(
        std::string_view json,
        size_t max_bytes = kDefaultMaxFileBytes,
        uint32_t max_depth = kDefaultMaxJsonDepth);

// Read-only file load with the same parser and caps. Reads at most cap+1 bytes;
// never writes, truncates or creates files.
Outcome<Document> load_document_file(
        const std::string & path,
        size_t max_bytes = kDefaultMaxFileBytes,
        uint32_t max_depth = kDefaultMaxJsonDepth);

// ---------------------------------------------------------------------------
// Resolution / merge / diff / rollback
// ---------------------------------------------------------------------------

// Built-in names: default, balanced, low-memory, latency, quality, cpu-safe.
Outcome<ResolvedProfile> resolve_profile(
        const Document & document,
        const ResolveInputs & inputs = {});

// Merge a patch onto an existing resolved profile. Keys from a lower-
// precedence layer than the existing provenance are ignored (higher layer
// wins); equal/higher layers override. Cross-field conflicts, unsafe/secret/
// unknown keys and the persisted-profile quiet-policy rule fail atomically with
// no output profile.
Outcome<ResolvedProfile> apply_patch(
        const ResolvedProfile & base,
        Layer layer,
        const std::string & source,
        const Patch & patch);

// Partial rollback: restore only the listed setting keys (value + provenance)
// from snapshot, keeping every other key from current. Atomic on conflict.
Outcome<ResolvedProfile> rollback_keys(
        const ResolvedProfile & current,
        const ResolvedProfile & snapshot,
        const std::vector<std::string> & keys);

// Value-level diff (before, after) sorted by key; excludes unchanged keys.
std::vector<ProfileChange> diff_profiles(
        const ResolvedProfile & before,
        const ResolvedProfile & after);

// ---------------------------------------------------------------------------
// Quiet-hours / dev-mode policy gate
// ---------------------------------------------------------------------------

struct QuietDecision {
    bool ok = false;
    bool in_quiet_window = false;
    bool allowed = false;
    // "OK" (not quiet), "OK:sleep-window-override", "OK:dev-mode",
    // "NODATA:local-model-forbidden-quiet-hours" or "NODATA:invalid-local-hour".
    std::string token = "NODATA:not-evaluated";
};

// Interval [quiet_start, quiet_end) local, midnight-wrap-safe; start == end
// disables the window (matching cyber_llama_check_sleep_window). Fail-closed
// for persisted/default policy; explicit override and dev mode return distinct
// authorisation tokens and never count as performance evidence.
QuietDecision evaluate_quiet_hours(
        const ResolvedProfile & profile,
        int local_hour) noexcept;

// ---------------------------------------------------------------------------
// Stateful store with history
// ---------------------------------------------------------------------------

class ProfileStore {
public:
    ProfileStore() = default;

    // Parse/load replaces the document and clears the current profile/history.
    // On error the previous store state is left unchanged.
    Error load_json(
            std::string_view json,
            size_t max_bytes = kDefaultMaxFileBytes,
            uint32_t max_depth = kDefaultMaxJsonDepth);
    Error load_file(
            const std::string & path,
            size_t max_bytes = kDefaultMaxFileBytes,
            uint32_t max_depth = kDefaultMaxJsonDepth);
    void set_document(const Document & document);
    void set_env(EnvMap env);

    const Document & document() const noexcept { return document_; }
    const EnvMap & env() const noexcept { return env_; }

    // Resolve from stored document + env, with inputs.env merged over stored
    // env. On success current is replaced and history is cleared; on error the
    // prior current/history are left untouched.
    Error resolve(const ResolveInputs & inputs = {});

    // Merge an explicit patch onto current (atomically; pushes a history
    // snapshot of current only on success).
    Error apply(
            Layer layer,
            const std::string & source,
            const Patch & patch);

    // Pop `steps` snapshots from history into current. steps == 0 is a no-op.
    Error rollback(size_t steps = 1);
    void clear_history() noexcept;

    bool has_current() const noexcept { return has_current_; }
    const ResolvedProfile & current() const noexcept { return current_; }
    size_t history_size() const noexcept { return history_.size(); }
    std::vector<ProfileChange> diff_from_previous() const;

private:
    Document document_;
    EnvMap env_;
    bool has_current_ = false;
    ResolvedProfile current_;
    std::vector<ResolvedProfile> history_;
};

} // namespace runtime_profiles
} // namespace cyber_llama
