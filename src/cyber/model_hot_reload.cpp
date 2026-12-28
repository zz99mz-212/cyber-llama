// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module model_hot_reload; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic model lifecycle/hot-swap state machine).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/model_hot_reload.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace cyber_llama {
namespace model_lifecycle {

namespace {

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4). Deterministic, no external deps.
// ---------------------------------------------------------------------------
constexpr uint32_t kSha256K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        const size_t o = static_cast<size_t>(i) * 4u;
        w[i] = (static_cast<uint32_t>(block[o]) << 24u) |
               (static_cast<uint32_t>(block[o + 1]) << 16u) |
               (static_cast<uint32_t>(block[o + 2]) << 8u) |
               static_cast<uint32_t>(block[o + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

// ---------------------------------------------------------------------------
// Canonical JSON helpers (fixed key order, minimal escaping)
// ---------------------------------------------------------------------------
std::string json_escape(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (char raw : value) {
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
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

std::string json_string(const std::string & value) {
    return "\"" + json_escape(value) + "\"";
}

std::string json_u64(uint64_t value) {
    return std::to_string(value);
}

std::string json_u32(uint32_t value) {
    return std::to_string(value);
}

std::string json_bool(bool value) {
    return value ? "true" : "false";
}

// ---------------------------------------------------------------------------
// Bounds and arithmetic
// ---------------------------------------------------------------------------
constexpr size_t kMaxStringBytes = 4096;

bool bounded_text(const std::string & value) noexcept {
    return value.size() <= kMaxStringBytes;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (out == nullptr) return false;
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    *out = a + b;
    return true;
}

bool manifest_total_bytes(const CandidateManifest & manifest, uint64_t * out) noexcept {
    uint64_t total = 0;
    if (!add_u64(manifest.weights_bytes, manifest.kv_bytes, &total)) return false;
    if (!add_u64(total, manifest.scratch_bytes, &total)) return false;
    *out = total;
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// SHA-256 public helpers
// ---------------------------------------------------------------------------
std::string sha256_hex(const void * data, size_t len) {
    if (data == nullptr && len != 0) return std::string();
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t remaining = len;
    while (remaining >= 64u) {
        sha256_compress(state, bytes);
        bytes += 64u;
        remaining -= 64u;
    }
    uint8_t tail[128] = {};
    if (remaining != 0) std::memcpy(tail, bytes, remaining);
    tail[remaining] = 0x80u;
    const size_t total = (remaining + 1u + 8u <= 64u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[total - 1u - static_cast<size_t>(i)] =
                static_cast<uint8_t>((bit_len >> (8u * static_cast<unsigned>(i))) & 0xffu);
    }
    sha256_compress(state, tail);
    if (total == 128u) sha256_compress(state, tail + 64u);

    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t word = 0; word < 8; ++word) {
        const uint32_t value = state[word];
        for (size_t byte = 0; byte < 4; ++byte) {
            const uint8_t b = static_cast<uint8_t>((value >> (24u - 8u * static_cast<unsigned>(byte))) & 0xffu);
            out[word * 8u + byte * 2u] = kHex[b >> 4u];
            out[word * 8u + byte * 2u + 1u] = kHex[b & 0x0fu];
        }
    }
    return out;
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

bool is_sha256_hex(const std::string & value) noexcept {
    if (value.size() != 64u) return false;
    for (char c : value) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// State machine
// ---------------------------------------------------------------------------
const char * lifecycle_state_name(LifecycleState state) noexcept {
    switch (state) {
        case LifecycleState::Empty: return "Empty";
        case LifecycleState::Staged: return "Staged";
        case LifecycleState::Verified: return "Verified";
        case LifecycleState::Active: return "Active";
        case LifecycleState::Draining: return "Draining";
        case LifecycleState::Failed: return "Failed";
        case LifecycleState::RolledBack: return "RolledBack";
        case LifecycleState::Retired: return "Retired";
    }
    return "Unknown";
}

bool is_terminal_state(LifecycleState state) noexcept {
    return state == LifecycleState::Failed || state == LifecycleState::RolledBack ||
           state == LifecycleState::Retired;
}

bool is_resident_state(LifecycleState state) noexcept {
    return state == LifecycleState::Staged || state == LifecycleState::Verified ||
           state == LifecycleState::Active || state == LifecycleState::Draining ||
           state == LifecycleState::Failed || state == LifecycleState::RolledBack;
}

bool lifecycle_transition_allowed(LifecycleState from, LifecycleState to) noexcept {
    switch (from) {
        case LifecycleState::Empty: return to == LifecycleState::Staged;
        case LifecycleState::Staged: return to == LifecycleState::Verified || to == LifecycleState::Failed;
        case LifecycleState::Verified: return to == LifecycleState::Active || to == LifecycleState::Failed;
        case LifecycleState::Active:
            return to == LifecycleState::Draining || to == LifecycleState::Failed ||
                   to == LifecycleState::RolledBack;
        case LifecycleState::Draining:
            return to == LifecycleState::Active || to == LifecycleState::Retired ||
                   to == LifecycleState::RolledBack || to == LifecycleState::Failed;
        case LifecycleState::Failed: return to == LifecycleState::Retired;
        case LifecycleState::RolledBack: return to == LifecycleState::Retired;
        case LifecycleState::Retired: return false;
    }
    return false;
}

const char * rights_level_name(RightsLevel level) noexcept {
    switch (level) {
        case RightsLevel::UnknownQuarantine: return "unknown-quarantine";
        case RightsLevel::Denied: return "denied";
        case RightsLevel::Allowed: return "allowed";
    }
    return "unknown-quarantine";
}

// ---------------------------------------------------------------------------
// Typed codes
// ---------------------------------------------------------------------------
const char * lifecycle_code_name(LifecycleCode code) noexcept {
    switch (code) {
        case LifecycleCode::Ok: return "Ok";
        case LifecycleCode::InvalidArgument: return "InvalidArgument";
        case LifecycleCode::InvalidConfig: return "InvalidConfig";
        case LifecycleCode::ManifestMissing: return "ManifestMissing";
        case LifecycleCode::LicenseUnknown: return "LicenseUnknown";
        case LifecycleCode::CapabilityUnknown: return "CapabilityUnknown";
        case LifecycleCode::CapabilityIncompatible: return "CapabilityIncompatible";
        case LifecycleCode::MemoryUnknown: return "MemoryUnknown";
        case LifecycleCode::ProvenanceMissing: return "ProvenanceMissing";
        case LifecycleCode::NoLastKnownGood: return "NoLastKnownGood";
        case LifecycleCode::ActivationTimeout: return "ActivationTimeout";
        case LifecycleCode::DrainPending: return "DrainPending";
        case LifecycleCode::Overflow: return "Overflow";
        case LifecycleCode::StaleHandle: return "StaleHandle";
        case LifecycleCode::InvalidTransition: return "InvalidTransition";
        case LifecycleCode::ManifestTamper: return "ManifestTamper";
        case LifecycleCode::PayloadTamper: return "PayloadTamper";
        case LifecycleCode::LicenseDenied: return "LicenseDenied";
        case LifecycleCode::RightsDenied: return "RightsDenied";
        case LifecycleCode::RightsQuarantined: return "RightsQuarantined";
        case LifecycleCode::VramExceeded: return "VramExceeded";
        case LifecycleCode::CapacityExceeded: return "CapacityExceeded";
        case LifecycleCode::DrainIncomplete: return "DrainIncomplete";
        case LifecycleCode::HealthCheckFailed: return "HealthCheckFailed";
        case LifecycleCode::DuplicateGeneration: return "DuplicateGeneration";
        case LifecycleCode::NotActive: return "NotActive";
        case LifecycleCode::InvalidLease: return "InvalidLease";
    }
    return "InvalidArgument";
}

const char * lifecycle_code_reason(LifecycleCode code) noexcept {
    switch (code) {
        case LifecycleCode::Ok: return "OK";
        case LifecycleCode::InvalidArgument: return "NODATA:invalid-argument";
        case LifecycleCode::InvalidConfig: return "NODATA:invalid-config";
        case LifecycleCode::ManifestMissing: return "NODATA:manifest-missing";
        case LifecycleCode::LicenseUnknown: return "NODATA:license-unknown";
        case LifecycleCode::CapabilityUnknown: return "NODATA:capability-unknown";
        case LifecycleCode::CapabilityIncompatible: return "NODATA:capability-incompatible";
        case LifecycleCode::MemoryUnknown: return "NODATA:memory-unknown";
        case LifecycleCode::ProvenanceMissing: return "NODATA:provenance-missing";
        case LifecycleCode::NoLastKnownGood: return "NODATA:no-last-known-good";
        case LifecycleCode::ActivationTimeout: return "NODATA:activation-timeout";
        case LifecycleCode::DrainPending: return "NODATA:drain-pending";
        case LifecycleCode::Overflow: return "NODATA:overflow";
        case LifecycleCode::StaleHandle: return "RED:stale-handle";
        case LifecycleCode::InvalidTransition: return "RED:invalid-transition";
        case LifecycleCode::ManifestTamper: return "RED:manifest-tamper";
        case LifecycleCode::PayloadTamper: return "RED:payload-tamper";
        case LifecycleCode::LicenseDenied: return "RED:license-denied";
        case LifecycleCode::RightsDenied: return "RED:rights-denied";
        case LifecycleCode::RightsQuarantined: return "RED:rights-quarantined";
        case LifecycleCode::VramExceeded: return "RED:vram-exceeded";
        case LifecycleCode::CapacityExceeded: return "RED:capacity-exceeded";
        case LifecycleCode::DrainIncomplete: return "RED:drain-incomplete";
        case LifecycleCode::HealthCheckFailed: return "RED:health-check-failed";
        case LifecycleCode::DuplicateGeneration: return "RED:duplicate-generation";
        case LifecycleCode::NotActive: return "RED:not-active";
        case LifecycleCode::InvalidLease: return "RED:invalid-lease";
    }
    return "NODATA:invalid-argument";
}

bool lifecycle_code_ok(LifecycleCode code) noexcept {
    return code == LifecycleCode::Ok;
}

const char * event_kind_name(EventKind kind) noexcept {
    switch (kind) {
        case EventKind::Staged: return "Staged";
        case EventKind::Verified: return "Verified";
        case EventKind::Activated: return "Activated";
        case EventKind::Drained: return "Drained";
        case EventKind::Restored: return "Restored";
        case EventKind::Retired: return "Retired";
        case EventKind::Failed: return "Failed";
        case EventKind::RolledBack: return "RolledBack";
        case EventKind::LeaseAcquired: return "LeaseAcquired";
        case EventKind::LeaseReleased: return "LeaseReleased";
    }
    return "Failed";
}

const char * health_verdict_name(HealthVerdict verdict) noexcept {
    switch (verdict) {
        case HealthVerdict::Healthy: return "healthy";
        case HealthVerdict::Degraded: return "degraded";
        case HealthVerdict::Failed: return "failed";
    }
    return "failed";
}

// ---------------------------------------------------------------------------
// Manifest canonical form
// ---------------------------------------------------------------------------
std::string candidate_manifest_canonical_json(const CandidateManifest & manifest) {
    std::string out = "{";
    out += "\"architecture\":" + json_string(manifest.architecture);
    out += ",\"context_tokens\":" + json_u32(manifest.context_tokens);
    out += ",\"hop_required\":" + json_bool(manifest.hop_required);
    out += ",\"kv_bytes\":" + json_u64(manifest.kv_bytes);
    out += ",\"kv_element_bits\":" + json_u32(manifest.kv_element_bits);
    out += ",\"license\":" + json_string(manifest.license);
    out += ",\"loop_required\":" + json_bool(manifest.loop_required);
    out += ",\"model_id\":" + json_string(manifest.model_id);
    out += ",\"model_version\":" + json_u32(manifest.model_version);
    out += ",\"payload_sha256\":" + json_string(manifest.payload_sha256);
    out += ",\"provenance_source\":" + json_string(manifest.provenance_source);
    out += ",\"rights\":" + json_string(rights_level_name(manifest.rights));
    out += ",\"scratch_bytes\":" + json_u64(manifest.scratch_bytes);
    out += ",\"weights_bytes\":" + json_u64(manifest.weights_bytes);
    out += "}";
    return out;
}

std::string candidate_manifest_sha256(const CandidateManifest & manifest) {
    return sha256_hex(candidate_manifest_canonical_json(manifest));
}

// ---------------------------------------------------------------------------
// Event and receipt canonical forms
// ---------------------------------------------------------------------------
std::string lifecycle_event_canonical_json(const LifecycleEvent & event) {
    std::string out = "{";
    out += "\"code\":" + json_string(lifecycle_code_name(event.code));
    out += ",\"from\":" + json_string(lifecycle_state_name(event.from_state));
    out += ",\"generation\":" + json_u64(event.generation);
    out += ",\"kind\":" + json_string(event_kind_name(event.kind));
    out += ",\"lease_count\":" + json_u64(event.lease_count);
    out += ",\"manifest_sha256\":" + json_string(event.manifest_sha256);
    out += ",\"reason\":" + json_string(event.reason);
    out += ",\"related_generation\":" + json_u64(event.related_generation);
    out += ",\"seq\":" + json_u64(event.seq);
    out += ",\"to\":" + json_string(lifecycle_state_name(event.to_state));
    out += "}";
    return out;
}

std::string lifecycle_receipt_body_json(const LifecycleReceipt & receipt) {
    std::string out = "{";
    out += "\"after\":" + json_string(lifecycle_state_name(receipt.after));
    out += ",\"before\":" + json_string(lifecycle_state_name(receipt.before));
    out += ",\"code\":" + json_string(lifecycle_code_name(receipt.code));
    out += ",\"generation\":" + json_u64(receipt.generation);
    out += ",\"last_known_good\":" + json_u64(receipt.last_known_good);
    out += ",\"lease_count\":" + json_u64(receipt.lease_count);
    out += ",\"manifest_sha256\":" + json_string(receipt.manifest_sha256);
    out += ",\"operation\":" + json_string(receipt.operation);
    out += ",\"payload_sha256\":" + json_string(receipt.payload_sha256);
    out += ",\"previous_generation\":" + json_u64(receipt.previous_generation);
    out += ",\"reason\":" + json_string(receipt.reason);
    out += ",\"seq\":" + json_u64(receipt.seq);
    out += "}";
    return out;
}

bool verify_lifecycle_receipt(const LifecycleReceipt & receipt) {
    const std::string body = lifecycle_receipt_body_json(receipt);
    if (receipt.canonical_json != body) return false;
    if (!is_sha256_hex(receipt.digest)) return false;
    return receipt.digest == sha256_hex(body);
}

// ---------------------------------------------------------------------------
// Configuration validation
// ---------------------------------------------------------------------------
bool validate_lifecycle_config(const LifecycleConfig & config, std::string * reason) noexcept {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) *reason = why;
        return false;
    };
    if (config.max_resident_generations == 0 || config.max_resident_generations > 1024) {
        return fail("NODATA:invalid-config:max-resident");
    }
    if (config.max_parallel_slots == 0 || config.max_parallel_slots > 8) {
        return fail("NODATA:invalid-config:max-slots");
    }
    if (config.max_event_log_entries == 0) {
        return fail("NODATA:invalid-config:event-log");
    }
    if (config.engine.known) {
        if (config.engine.max_context_tokens == 0 || config.engine.kv_element_bits_mask == 0) {
            return fail("NODATA:invalid-config:engine");
        }
        for (const std::string & arch : config.engine.supported_architectures) {
            if (arch.empty() || !bounded_text(arch)) {
                return fail("NODATA:invalid-config:architecture");
            }
        }
    }
    if (config.resources.known && config.resources.vram_reserved_bytes > config.resources.vram_capacity_bytes) {
        return fail("NODATA:invalid-config:resources");
    }
    for (const std::string & license : config.allowed_licenses) {
        if (license.empty() || !bounded_text(license)) {
            return fail("NODATA:invalid-config:license");
        }
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

// ---------------------------------------------------------------------------
// Manager implementation
// ---------------------------------------------------------------------------
struct LeaseRecord {
    uint64_t lease_id = 0;
    uint64_t generation = 0;
    bool released = false;
};

struct Record {
    GenerationInfo info;
    CandidateManifest manifest;
    std::vector<uint8_t> payload;
};

struct ModelLifecycleManager::Impl {
    LifecycleConfig config;
    bool config_ok = false;

    uint64_t next_generation = 1;
    uint64_t next_token = 1;
    uint64_t next_lease = 1;
    uint64_t next_event = 1;
    uint64_t next_receipt = 1;
    uint64_t active_generation = 0;
    uint64_t last_known_good = 0;
    uint64_t dropped_events = 0;

    std::map<uint64_t, Record> records;
    std::map<uint64_t, LeaseRecord> leases;
    std::vector<LifecycleEvent> events;
    std::vector<LifecycleReceipt> receipts;

    Record * find(ModelHandle handle) noexcept {
        auto it = records.find(handle.generation);
        if (it == records.end() || it->second.info.token != handle.token) return nullptr;
        return &it->second;
    }

    const Record * find(ModelHandle handle) const noexcept {
        auto it = records.find(handle.generation);
        if (it == records.end() || it->second.info.token != handle.token) return nullptr;
        return &it->second;
    }

    Record * find_generation(uint64_t generation) noexcept {
        auto it = records.find(generation);
        return it == records.end() ? nullptr : &it->second;
    }

    const Record * find_generation(uint64_t generation) const noexcept {
        auto it = records.find(generation);
        return it == records.end() ? nullptr : &it->second;
    }

    uint32_t resident_count() const noexcept {
        uint32_t count = 0;
        for (const auto & entry : records) {
            if (entry.second.info.state != LifecycleState::Retired) ++count;
        }
        return count;
    }

    void append_event(EventKind kind, LifecycleCode code, uint64_t generation,
                      uint64_t related, LifecycleState from, LifecycleState to,
                      uint64_t lease_count, const std::string & manifest_sha) {
        LifecycleEvent event;
        event.seq = next_event++;
        event.kind = kind;
        event.code = code;
        event.reason = lifecycle_code_reason(code);
        event.generation = generation;
        event.related_generation = related;
        event.from_state = from;
        event.to_state = to;
        event.lease_count = lease_count;
        event.manifest_sha256 = manifest_sha;
        events.push_back(event);
        const uint64_t cap = config.max_event_log_entries == 0 ? 1024 : config.max_event_log_entries;
        while (events.size() > cap) {
            events.erase(events.begin());
            ++dropped_events;
        }
    }

    LifecycleReceipt push_receipt(const std::string & operation, LifecycleCode code,
                                  uint64_t generation, uint64_t previous_generation,
                                  LifecycleState before, LifecycleState after,
                                  uint64_t lease_count, const std::string & manifest_sha,
                                  const std::string & payload_sha) {
        LifecycleReceipt receipt;
        receipt.seq = next_receipt++;
        receipt.operation = operation;
        receipt.code = code;
        receipt.reason = lifecycle_code_reason(code);
        receipt.generation = generation;
        receipt.previous_generation = previous_generation;
        receipt.last_known_good = last_known_good;
        receipt.before = before;
        receipt.after = after;
        receipt.lease_count = lease_count;
        receipt.manifest_sha256 = manifest_sha;
        receipt.payload_sha256 = payload_sha;
        receipt.canonical_json = lifecycle_receipt_body_json(receipt);
        receipt.digest = sha256_hex(receipt.canonical_json);
        receipts.push_back(receipt);
        return receipt;
    }

    LifecycleResult failure(const std::string & operation, LifecycleCode code,
                            uint64_t generation, uint64_t related,
                            LifecycleState before,
                            const std::string & manifest_sha,
                            const std::string & payload_sha) {
        const Record * rec = find_generation(generation);
        const uint64_t leases = rec == nullptr ? 0 : rec->info.lease_count;
        append_event(EventKind::Failed, code, generation, related, before, before, leases, manifest_sha);
        LifecycleResult result;
        result.code = code;
        result.reason = lifecycle_code_reason(code);
        result.receipt = push_receipt(operation, code, generation, related, before, before,
                                      leases, manifest_sha, payload_sha);
        return result;
    }

    LifecycleResult fail_generation(Record & rec, const std::string & operation,
                                    LifecycleCode code, uint64_t related,
                                    const std::string & payload_sha) {
        const LifecycleState before = rec.info.state;
        if (lifecycle_transition_allowed(before, LifecycleState::Failed)) {
            rec.info.state = LifecycleState::Failed;
        }
        append_event(EventKind::Failed, code, rec.info.generation, related, before,
                     rec.info.state, rec.info.lease_count, rec.info.manifest_sha256);
        LifecycleResult result;
        result.code = code;
        result.reason = lifecycle_code_reason(code);
        result.receipt = push_receipt(operation, code, rec.info.generation, related, before,
                                      rec.info.state, rec.info.lease_count,
                                      rec.info.manifest_sha256, payload_sha);
        return result;
    }

    void transition(Record & rec, LifecycleState to, EventKind kind,
                    LifecycleCode code, uint64_t related) {
        const LifecycleState from = rec.info.state;
        rec.info.state = to;
        append_event(kind, code, rec.info.generation, related, from, to,
                     rec.info.lease_count, rec.info.manifest_sha256);
    }

    LifecycleResult config_failure(const std::string & operation) {
        return failure(operation, LifecycleCode::InvalidConfig, 0, 0,
                       LifecycleState::Empty, std::string(), std::string());
    }

    LifecycleCode validate_manifest(const CandidateManifest & manifest) const noexcept {
        if (manifest.model_id.empty() || manifest.architecture.empty() ||
            manifest.context_tokens == 0 || manifest.payload_sha256.empty()) {
            return LifecycleCode::ManifestMissing;
        }
        if (!bounded_text(manifest.model_id) || !bounded_text(manifest.architecture) ||
            !bounded_text(manifest.license) || !bounded_text(manifest.provenance_source)) {
            return LifecycleCode::InvalidArgument;
        }
        if (!is_sha256_hex(manifest.payload_sha256)) {
            return LifecycleCode::InvalidArgument;
        }
        if (manifest.kv_element_bits != 4 && manifest.kv_element_bits != 8 &&
            manifest.kv_element_bits != 16 && manifest.kv_element_bits != 32) {
            return LifecycleCode::InvalidArgument;
        }
        const int32_t rights = static_cast<int32_t>(manifest.rights);
        if (rights < static_cast<int32_t>(RightsLevel::UnknownQuarantine) ||
            rights > static_cast<int32_t>(RightsLevel::Allowed)) {
            return LifecycleCode::InvalidArgument;
        }
        return LifecycleCode::Ok;
    }

    LifecycleCode check_capability(const CandidateManifest & manifest,
                                   const EngineProfile & engine) const noexcept {
        if (!engine.known) return LifecycleCode::CapabilityUnknown;
        if (engine.max_context_tokens == 0 || engine.kv_element_bits_mask == 0) {
            return LifecycleCode::CapabilityUnknown;
        }
        if (manifest.context_tokens > engine.max_context_tokens) {
            return LifecycleCode::CapabilityIncompatible;
        }
        const uint64_t bits = static_cast<uint64_t>(manifest.kv_element_bits);
        if (((engine.kv_element_bits_mask >> bits) & 1ull) == 0ull) {
            return LifecycleCode::CapabilityIncompatible;
        }
        if (manifest.loop_required && !engine.loop_supported) {
            return LifecycleCode::CapabilityIncompatible;
        }
        if (manifest.hop_required && !engine.hop_supported) {
            return LifecycleCode::CapabilityIncompatible;
        }
        if (!engine.supported_architectures.empty()) {
            bool found = false;
            for (const std::string & arch : engine.supported_architectures) {
                if (arch == manifest.architecture) {
                    found = true;
                    break;
                }
            }
            if (!found) return LifecycleCode::CapabilityIncompatible;
        }
        return LifecycleCode::Ok;
    }

    LifecycleCode check_license(const CandidateManifest & manifest,
                                const LifecycleConfig & cfg) const noexcept {
        if (manifest.license.empty()) return LifecycleCode::LicenseUnknown;
        if (cfg.allowed_licenses.empty()) return LifecycleCode::LicenseDenied;
        for (const std::string & allowed : cfg.allowed_licenses) {
            if (allowed == manifest.license) return LifecycleCode::Ok;
        }
        return LifecycleCode::LicenseDenied;
    }

    LifecycleCode check_rights(RightsLevel rights) const noexcept {
        switch (rights) {
            case RightsLevel::Allowed: return LifecycleCode::Ok;
            case RightsLevel::Denied: return LifecycleCode::RightsDenied;
            case RightsLevel::UnknownQuarantine: return LifecycleCode::RightsQuarantined;
        }
        return LifecycleCode::RightsQuarantined;
    }

    LifecycleCode check_resources(uint64_t candidate_total,
                                  const ResourceEnvelope & envelope,
                                  uint64_t resident_other) const noexcept {
        if (!envelope.known) return LifecycleCode::MemoryUnknown;
        if (envelope.vram_reserved_bytes > envelope.vram_capacity_bytes) {
            return LifecycleCode::VramExceeded;
        }
        uint64_t needed = 0;
        if (!add_u64(candidate_total, resident_other, &needed)) return LifecycleCode::Overflow;
        const uint64_t available = envelope.vram_capacity_bytes - envelope.vram_reserved_bytes;
        if (needed > available) return LifecycleCode::VramExceeded;
        return LifecycleCode::Ok;
    }

    LifecycleCode resident_bytes(uint64_t * out) const noexcept {
        uint64_t total = 0;
        for (const auto & entry : records) {
            if (entry.second.info.state == LifecycleState::Retired) continue;
            if (!add_u64(total, entry.second.info.total_bytes, &total)) {
                return LifecycleCode::Overflow;
            }
        }
        *out = total;
        return LifecycleCode::Ok;
    }

    LifecycleResult stage_candidate(const CandidateSpec & candidate) {
        if (!config_ok) return config_failure("stage");
        const CandidateManifest & manifest = candidate.manifest;
        LifecycleCode code = validate_manifest(manifest);
        if (code != LifecycleCode::Ok) {
            return failure("stage", code, 0, 0, LifecycleState::Empty, std::string(), std::string());
        }
        const std::string manifest_sha = candidate_manifest_sha256(manifest);
        const std::string payload_sha = sha256_hex(candidate.payload.data(), candidate.payload.size());
        if (!candidate.expected_manifest_sha256.empty()) {
            if (!is_sha256_hex(candidate.expected_manifest_sha256)) {
                return failure("stage", LifecycleCode::InvalidArgument, 0, 0,
                               LifecycleState::Empty, manifest_sha, payload_sha);
            }
            if (candidate.expected_manifest_sha256 != manifest_sha) {
                return failure("stage", LifecycleCode::ManifestTamper, 0, 0,
                               LifecycleState::Empty, manifest_sha, payload_sha);
            }
        }
        code = check_capability(manifest, config.engine);
        if (code != LifecycleCode::Ok) {
            return failure("stage", code, 0, 0, LifecycleState::Empty, manifest_sha, payload_sha);
        }
        if (config.require_provenance && manifest.provenance_source.empty()) {
            return failure("stage", LifecycleCode::ProvenanceMissing, 0, 0,
                           LifecycleState::Empty, manifest_sha, payload_sha);
        }
        for (const auto & entry : records) {
            const GenerationInfo & info = entry.second.info;
            if (info.state == LifecycleState::Retired) continue;
            if (info.model_id == manifest.model_id && info.model_version == manifest.model_version) {
                return failure("stage", LifecycleCode::DuplicateGeneration, 0,
                               info.generation, LifecycleState::Empty, manifest_sha, payload_sha);
            }
        }
        if (resident_count() >= config.max_resident_generations) {
            return failure("stage", LifecycleCode::CapacityExceeded, 0, 0,
                           LifecycleState::Empty, manifest_sha, payload_sha);
        }
        uint64_t total = 0;
        if (!manifest_total_bytes(manifest, &total)) {
            return failure("stage", LifecycleCode::Overflow, 0, 0,
                           LifecycleState::Empty, manifest_sha, payload_sha);
        }

        Record rec;
        rec.info.generation = next_generation++;
        rec.info.token = next_token++;
        rec.info.model_id = manifest.model_id;
        rec.info.model_version = manifest.model_version;
        rec.info.state = LifecycleState::Staged;
        rec.info.rights = manifest.rights;
        rec.info.license = manifest.license;
        rec.info.architecture = manifest.architecture;
        rec.info.manifest_sha256 = manifest_sha;
        rec.info.payload_sha256 = payload_sha;
        rec.info.weights_bytes = manifest.weights_bytes;
        rec.info.kv_bytes = manifest.kv_bytes;
        rec.info.scratch_bytes = manifest.scratch_bytes;
        rec.info.total_bytes = total;
        rec.manifest = manifest;
        rec.payload = candidate.payload;
        const uint64_t generation = rec.info.generation;
        records.emplace(generation, std::move(rec));
        Record & stored = records.at(generation);

        append_event(EventKind::Staged, LifecycleCode::Ok, generation, 0,
                     LifecycleState::Empty, LifecycleState::Staged, 0, manifest_sha);
        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        result.handle = ModelHandle{generation, stored.info.token};
        result.receipt = push_receipt("stage", LifecycleCode::Ok, generation, 0,
                                      LifecycleState::Empty, LifecycleState::Staged, 0,
                                      manifest_sha, payload_sha);
        return result;
    }

    LifecycleResult verify_candidate(ModelHandle handle) {
        if (!config_ok) return config_failure("verify");
        Record * rec = find(handle);
        if (rec == nullptr) {
            return failure("verify", LifecycleCode::StaleHandle, handle.generation, 0,
                           LifecycleState::Empty, std::string(), std::string());
        }
        if (rec->info.state != LifecycleState::Staged) {
            return failure("verify", LifecycleCode::InvalidTransition, rec->info.generation, 0,
                           rec->info.state, rec->info.manifest_sha256, rec->info.payload_sha256);
        }
        if (candidate_manifest_sha256(rec->manifest) != rec->info.manifest_sha256) {
            return fail_generation(*rec, "verify", LifecycleCode::ManifestTamper, 0,
                                   rec->info.payload_sha256);
        }
        const std::string payload_sha = sha256_hex(rec->payload.data(), rec->payload.size());
        if (payload_sha != rec->manifest.payload_sha256) {
            return fail_generation(*rec, "verify", LifecycleCode::PayloadTamper, 0, payload_sha);
        }
        LifecycleCode code = check_license(rec->manifest, config);
        if (code != LifecycleCode::Ok) {
            return fail_generation(*rec, "verify", code, 0, payload_sha);
        }
        code = check_rights(rec->manifest.rights);
        if (code != LifecycleCode::Ok) {
            return fail_generation(*rec, "verify", code, 0, payload_sha);
        }
        uint64_t resident = 0;
        code = resident_bytes(&resident);
        if (code != LifecycleCode::Ok) {
            return fail_generation(*rec, "verify", code, 0, payload_sha);
        }
        code = check_resources(rec->info.total_bytes, config.resources, resident - rec->info.total_bytes);
        if (code != LifecycleCode::Ok) {
            return fail_generation(*rec, "verify", code, 0, payload_sha);
        }

        const LifecycleState before = rec->info.state;
        transition(*rec, LifecycleState::Verified, EventKind::Verified, LifecycleCode::Ok, 0);
        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        result.handle = ModelHandle{rec->info.generation, rec->info.token};
        result.receipt = push_receipt("verify", LifecycleCode::Ok, rec->info.generation, 0,
                                      before, rec->info.state, rec->info.lease_count,
                                      rec->info.manifest_sha256, payload_sha);
        return result;
    }

    LifecycleResult activate(ModelHandle handle, const ActivationGate & gate) {
        if (!config_ok) return config_failure("activate");
        Record * candidate = find(handle);
        if (candidate == nullptr) {
            return failure("activate", LifecycleCode::StaleHandle, handle.generation, 0,
                           LifecycleState::Empty, std::string(), std::string());
        }
        if (candidate->info.state != LifecycleState::Verified) {
            return failure("activate", LifecycleCode::InvalidTransition, candidate->info.generation, 0,
                           candidate->info.state, candidate->info.manifest_sha256,
                           candidate->info.payload_sha256);
        }
        Record * previous = active_generation == 0 ? nullptr : find_generation(active_generation);
        if (previous != nullptr && previous->info.generation == candidate->info.generation) {
            previous = nullptr;
        }
        if (previous != nullptr && previous->info.state != LifecycleState::Active &&
            previous->info.state != LifecycleState::Draining) {
            return failure("activate", LifecycleCode::InvalidTransition, candidate->info.generation,
                           previous->info.generation, candidate->info.state,
                           candidate->info.manifest_sha256, candidate->info.payload_sha256);
        }
        const uint64_t previous_generation = previous == nullptr ? 0 : previous->info.generation;

        if (gate.timed_out) {
            return activation_failure(*candidate, previous, LifecycleCode::ActivationTimeout);
        }
        if (gate.health != HealthVerdict::Healthy) {
            return activation_failure(*candidate, previous, LifecycleCode::HealthCheckFailed);
        }
        if (gate.require_quiesced && previous != nullptr && previous->info.lease_count > 0) {
            return failure("activate", LifecycleCode::DrainPending, candidate->info.generation,
                           previous_generation, candidate->info.state,
                           candidate->info.manifest_sha256, candidate->info.payload_sha256);
        }

        const LifecycleState before = candidate->info.state;
        if (previous != nullptr && previous->info.state == LifecycleState::Active) {
            transition(*previous, LifecycleState::Draining, EventKind::Drained,
                       LifecycleCode::Ok, candidate->info.generation);
        }
        transition(*candidate, LifecycleState::Active, EventKind::Activated,
                   LifecycleCode::Ok, previous_generation);
        active_generation = candidate->info.generation;
        if (previous != nullptr) last_known_good = previous->info.generation;

        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        result.handle = ModelHandle{candidate->info.generation, candidate->info.token};
        result.receipt = push_receipt("activate", LifecycleCode::Ok, candidate->info.generation,
                                      previous_generation, before, candidate->info.state,
                                      candidate->info.lease_count, candidate->info.manifest_sha256,
                                      candidate->info.payload_sha256);
        return result;
    }

    LifecycleResult activation_failure(Record & candidate, Record * previous, LifecycleCode code) {
        const uint64_t related = previous == nullptr ? 0 : previous->info.generation;
        if (previous != nullptr && previous->info.state == LifecycleState::Draining) {
            transition(*previous, LifecycleState::Active, EventKind::Restored, code,
                       candidate.info.generation);
            active_generation = previous->info.generation;
        }
        return fail_generation(candidate, "activate", code, related, candidate.info.payload_sha256);
    }

    LifecycleResult begin_drain(ModelHandle handle) {
        if (!config_ok) return config_failure("drain");
        Record * rec = find(handle);
        if (rec == nullptr) {
            return failure("drain", LifecycleCode::StaleHandle, handle.generation, 0,
                           LifecycleState::Empty, std::string(), std::string());
        }
        if (rec->info.state != LifecycleState::Active) {
            return failure("drain", LifecycleCode::InvalidTransition, rec->info.generation, 0,
                           rec->info.state, rec->info.manifest_sha256, rec->info.payload_sha256);
        }
        const LifecycleState before = rec->info.state;
        transition(*rec, LifecycleState::Draining, EventKind::Drained, LifecycleCode::Ok, 0);
        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        result.handle = ModelHandle{rec->info.generation, rec->info.token};
        result.receipt = push_receipt("drain", LifecycleCode::Ok, rec->info.generation, 0, before,
                                      rec->info.state, rec->info.lease_count,
                                      rec->info.manifest_sha256, rec->info.payload_sha256);
        return result;
    }

    LifecycleResult retire(ModelHandle handle) {
        if (!config_ok) return config_failure("retire");
        Record * rec = find(handle);
        if (rec == nullptr) {
            return failure("retire", LifecycleCode::StaleHandle, handle.generation, 0,
                           LifecycleState::Empty, std::string(), std::string());
        }
        const LifecycleState state = rec->info.state;
        if (state != LifecycleState::Draining && state != LifecycleState::Failed &&
            state != LifecycleState::RolledBack) {
            return failure("retire", LifecycleCode::InvalidTransition, rec->info.generation, 0,
                           state, rec->info.manifest_sha256, rec->info.payload_sha256);
        }
        if (rec->info.lease_count > 0) {
            return failure("retire", LifecycleCode::DrainIncomplete, rec->info.generation, 0,
                           state, rec->info.manifest_sha256, rec->info.payload_sha256);
        }
        const LifecycleState before = state;
        transition(*rec, LifecycleState::Retired, EventKind::Retired, LifecycleCode::Ok, 0);
        if (active_generation == rec->info.generation) active_generation = 0;
        if (last_known_good == rec->info.generation) last_known_good = 0;
        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        result.handle = ModelHandle{rec->info.generation, rec->info.token};
        result.receipt = push_receipt("retire", LifecycleCode::Ok, rec->info.generation, 0, before,
                                      rec->info.state, rec->info.lease_count,
                                      rec->info.manifest_sha256, rec->info.payload_sha256);
        return result;
    }

    LifecycleResult rollback() {
        if (!config_ok) return config_failure("rollback");
        if (last_known_good == 0) {
            return failure("rollback", LifecycleCode::NoLastKnownGood, 0, 0,
                           LifecycleState::Empty, std::string(), std::string());
        }
        Record * good = find_generation(last_known_good);
        if (good == nullptr || good->info.state != LifecycleState::Draining) {
            return failure("rollback", LifecycleCode::NoLastKnownGood, last_known_good, 0,
                           good == nullptr ? LifecycleState::Empty : good->info.state,
                           good == nullptr ? std::string() : good->info.manifest_sha256,
                           good == nullptr ? std::string() : good->info.payload_sha256);
        }
        Record * current = active_generation == 0 ? nullptr : find_generation(active_generation);
        if (current != nullptr && current->info.generation == good->info.generation) {
            current = nullptr;
        }
        if (current != nullptr && current->info.state != LifecycleState::Active &&
            current->info.state != LifecycleState::Draining) {
            return failure("rollback", LifecycleCode::InvalidTransition, good->info.generation,
                           current->info.generation, good->info.state,
                           good->info.manifest_sha256, good->info.payload_sha256);
        }
        const uint64_t current_generation = current == nullptr ? 0 : current->info.generation;
        if (current != nullptr) {
            transition(*current, LifecycleState::RolledBack, EventKind::RolledBack,
                       LifecycleCode::Ok, good->info.generation);
        }
        const LifecycleState before = good->info.state;
        transition(*good, LifecycleState::Active, EventKind::Restored,
                   LifecycleCode::Ok, current_generation);
        active_generation = good->info.generation;
        last_known_good = 0;

        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        result.handle = ModelHandle{good->info.generation, good->info.token};
        result.receipt = push_receipt("rollback", LifecycleCode::Ok, good->info.generation,
                                      current_generation, before, good->info.state,
                                      good->info.lease_count, good->info.manifest_sha256,
                                      good->info.payload_sha256);
        return result;
    }

    LifecycleResult lease_generation(Record & rec, const std::string & operation) {
        if (rec.info.state != LifecycleState::Active && rec.info.state != LifecycleState::Draining) {
            return failure(operation, LifecycleCode::InvalidTransition, rec.info.generation, 0,
                           rec.info.state, rec.info.manifest_sha256, rec.info.payload_sha256);
        }
        LeaseRecord lease;
        lease.lease_id = next_lease++;
        lease.generation = rec.info.generation;
        const uint64_t lease_id = lease.lease_id;
        leases.emplace(lease_id, lease);
        ++rec.info.lease_count;
        ++rec.info.total_leases;
        append_event(EventKind::LeaseAcquired, LifecycleCode::Ok, rec.info.generation, 0,
                     rec.info.state, rec.info.state, rec.info.lease_count, rec.info.manifest_sha256);
        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        result.handle = ModelHandle{rec.info.generation, rec.info.token};
        result.lease = LeaseHandle{lease_id, rec.info.generation};
        result.receipt = push_receipt(operation, LifecycleCode::Ok, rec.info.generation, 0,
                                      rec.info.state, rec.info.state, rec.info.lease_count,
                                      rec.info.manifest_sha256, rec.info.payload_sha256);
        return result;
    }

    LifecycleResult acquire_lease(ModelHandle handle) {
        if (!config_ok) return config_failure("acquire-lease");
        Record * rec = find(handle);
        if (rec == nullptr) {
            return failure("acquire-lease", LifecycleCode::StaleHandle, handle.generation, 0,
                           LifecycleState::Empty, std::string(), std::string());
        }
        return lease_generation(*rec, "acquire-lease");
    }

    LifecycleResult acquire_request_lease() {
        if (!config_ok) return config_failure("request-lease");
        Record * rec = active_generation == 0 ? nullptr : find_generation(active_generation);
        if (rec == nullptr || rec->info.state != LifecycleState::Active) {
            return failure("request-lease", LifecycleCode::NotActive, active_generation, 0,
                           rec == nullptr ? LifecycleState::Empty : rec->info.state,
                           rec == nullptr ? std::string() : rec->info.manifest_sha256,
                           rec == nullptr ? std::string() : rec->info.payload_sha256);
        }
        return lease_generation(*rec, "request-lease");
    }

    LifecycleResult release_lease(LeaseHandle lease) {
        if (!config_ok) return config_failure("release-lease");
        auto it = leases.find(lease.lease_id);
        Record * rec = find_generation(lease.generation);
        if (it == leases.end() || it->second.released || it->second.generation != lease.generation) {
            return failure("release-lease", LifecycleCode::InvalidLease, lease.generation, 0,
                           rec == nullptr ? LifecycleState::Empty : rec->info.state,
                           rec == nullptr ? std::string() : rec->info.manifest_sha256,
                           rec == nullptr ? std::string() : rec->info.payload_sha256);
        }
        it->second.released = true;
        if (rec != nullptr && rec->info.lease_count > 0) --rec->info.lease_count;
        const uint64_t leases_left = rec == nullptr ? 0 : rec->info.lease_count;
        const LifecycleState state = rec == nullptr ? LifecycleState::Empty : rec->info.state;
        const std::string manifest_sha = rec == nullptr ? std::string() : rec->info.manifest_sha256;
        const std::string payload_sha = rec == nullptr ? std::string() : rec->info.payload_sha256;
        append_event(EventKind::LeaseReleased, LifecycleCode::Ok, lease.generation, 0,
                     state, state, leases_left, manifest_sha);
        LifecycleResult result;
        result.code = LifecycleCode::Ok;
        result.reason = lifecycle_code_reason(LifecycleCode::Ok);
        if (rec != nullptr) result.handle = ModelHandle{rec->info.generation, rec->info.token};
        result.lease = lease;
        result.receipt = push_receipt("release-lease", LifecycleCode::Ok, lease.generation, 0,
                                      state, state, leases_left, manifest_sha, payload_sha);
        return result;
    }
};

// ---------------------------------------------------------------------------
// Public manager surface
// ---------------------------------------------------------------------------
ModelLifecycleManager::ModelLifecycleManager(LifecycleConfig config)
        : impl_(new Impl()) {
    impl_->config = std::move(config);
    impl_->config_ok = validate_lifecycle_config(impl_->config, nullptr);
}

ModelLifecycleManager::~ModelLifecycleManager() = default;

const LifecycleConfig & ModelLifecycleManager::config() const noexcept {
    return impl_->config;
}

bool ModelLifecycleManager::config_valid() const noexcept {
    return impl_->config_ok;
}

LifecycleResult ModelLifecycleManager::stage_candidate(const CandidateSpec & candidate) {
    return impl_->stage_candidate(candidate);
}

LifecycleResult ModelLifecycleManager::verify_candidate(ModelHandle handle) {
    return impl_->verify_candidate(handle);
}

LifecycleResult ModelLifecycleManager::activate(ModelHandle handle, const ActivationGate & gate) {
    return impl_->activate(handle, gate);
}

LifecycleResult ModelLifecycleManager::begin_drain(ModelHandle handle) {
    return impl_->begin_drain(handle);
}

LifecycleResult ModelLifecycleManager::retire(ModelHandle handle) {
    return impl_->retire(handle);
}

LifecycleResult ModelLifecycleManager::rollback() {
    return impl_->rollback();
}

LifecycleResult ModelLifecycleManager::acquire_lease(ModelHandle handle) {
    return impl_->acquire_lease(handle);
}

LifecycleResult ModelLifecycleManager::acquire_request_lease() {
    return impl_->acquire_request_lease();
}

LifecycleResult ModelLifecycleManager::release_lease(LeaseHandle lease) {
    return impl_->release_lease(lease);
}

bool ModelLifecycleManager::inspect(ModelHandle handle, GenerationInfo * out) const {
    const Record * rec = impl_->find(handle);
    if (rec == nullptr) return false;
    if (out != nullptr) *out = rec->info;
    return true;
}

bool ModelLifecycleManager::find_active(ModelHandle * out) const {
    if (impl_->active_generation == 0) return false;
    const Record * rec = impl_->find_generation(impl_->active_generation);
    if (rec == nullptr || rec->info.state != LifecycleState::Active) return false;
    if (out != nullptr) *out = ModelHandle{rec->info.generation, rec->info.token};
    return true;
}

bool ModelLifecycleManager::find_last_known_good(ModelHandle * out) const {
    if (impl_->last_known_good == 0) return false;
    const Record * rec = impl_->find_generation(impl_->last_known_good);
    if (rec == nullptr || rec->info.state == LifecycleState::Retired) return false;
    if (out != nullptr) *out = ModelHandle{rec->info.generation, rec->info.token};
    return true;
}

uint32_t ModelLifecycleManager::resident_count() const noexcept {
    return impl_->resident_count();
}

uint64_t ModelLifecycleManager::next_generation_id() const noexcept {
    return impl_->next_generation;
}

const std::vector<LifecycleReceipt> & ModelLifecycleManager::receipts() const noexcept {
    return impl_->receipts;
}

const std::vector<LifecycleEvent> & ModelLifecycleManager::events() const noexcept {
    return impl_->events;
}

uint64_t ModelLifecycleManager::dropped_events() const noexcept {
    return impl_->dropped_events;
}

std::string ModelLifecycleManager::event_log_json() const {
    std::string out = "{\"dropped_events\":" + json_u64(impl_->dropped_events);
    out += ",\"events\":[";
    for (size_t i = 0; i < impl_->events.size(); ++i) {
        if (i != 0) out += ',';
        out += lifecycle_event_canonical_json(impl_->events[i]);
    }
    out += "],\"schema\":\"cyber-llama.model-lifecycle.event-log.v1\"}";
    return out;
}

std::string ModelLifecycleManager::event_log_sha256() const {
    return sha256_hex(event_log_json());
}

// ---------------------------------------------------------------------------
// RAII lease guard
// ---------------------------------------------------------------------------
GenerationLease::GenerationLease(ModelLifecycleManager & manager, LeaseHandle lease) noexcept
        : manager_(&manager), lease_(lease), armed_(lease.lease_id != 0) {}

GenerationLease::~GenerationLease() {
    if (armed_ && manager_ != nullptr) {
        (void)manager_->release_lease(lease_);
    }
}

GenerationLease::GenerationLease(GenerationLease && other) noexcept
        : manager_(other.manager_), lease_(other.lease_), armed_(other.armed_) {
    other.manager_ = nullptr;
    other.lease_ = LeaseHandle{};
    other.armed_ = false;
}

GenerationLease & GenerationLease::operator=(GenerationLease && other) noexcept {
    if (this != &other) {
        if (armed_ && manager_ != nullptr) {
            (void)manager_->release_lease(lease_);
        }
        manager_ = other.manager_;
        lease_ = other.lease_;
        armed_ = other.armed_;
        other.manager_ = nullptr;
        other.lease_ = LeaseHandle{};
        other.armed_ = false;
    }
    return *this;
}

LeaseHandle GenerationLease::release() noexcept {
    const LeaseHandle held = lease_;
    manager_ = nullptr;
    lease_ = LeaseHandle{};
    armed_ = false;
    return held;
}

bool GenerationLease::release_now() noexcept {
    if (!armed_ || manager_ == nullptr) {
        armed_ = false;
        return false;
    }
    const bool ok = manager_->release_lease(lease_).ok();
    manager_ = nullptr;
    lease_ = LeaseHandle{};
    armed_ = false;
    return ok;
}

} // namespace model_lifecycle
} // namespace cyber_llama
