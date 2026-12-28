// Deterministic semantic response cache with safety gates (clean-room, R160).
// See include/cyber_llama/semantic_cache.hpp for the contract.

#include "cyber_llama/semantic_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace cyber_llama {
namespace semantic_cache {

// =============================================================================
// Self-contained FIPS 180-4 SHA-256 (clean-room, internal linkage)
// =============================================================================

namespace {

constexpr uint32_t kSha256InitialState[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

constexpr uint32_t kSha256RoundConstant[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

uint32_t rotate_right(uint32_t value, uint32_t count) {
    return (value >> count) | (value << (32u - count));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t words[64];
    for (uint32_t i = 0; i < 16; ++i) {
        words[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotate_right(words[i - 15], 7) ^ rotate_right(words[i - 15], 18) ^ (words[i - 15] >> 3);
        const uint32_t s1 = rotate_right(words[i - 2], 17) ^ rotate_right(words[i - 2], 19) ^ (words[i - 2] >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }
    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kSha256RoundConstant[i] + words[i];
        const uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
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

void sha256_raw(const uint8_t * data, std::size_t length, uint8_t out[32]) {
    uint32_t state[8];
    std::memcpy(state, kSha256InitialState, sizeof(state));
    const std::size_t full_blocks = length / 64;
    for (std::size_t i = 0; i < full_blocks; ++i) {
        sha256_compress(state, data + i * 64);
    }
    const std::size_t remainder = length % 64;
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    if (remainder != 0) {
        std::memcpy(tail, data + full_blocks * 64, remainder);
    }
    tail[remainder] = 0x80;
    const std::size_t tail_length = (remainder < 56) ? 64 : 128;
    const uint64_t bit_length = static_cast<uint64_t>(length) * 8u;
    for (uint32_t i = 0; i < 8; ++i) {
        tail[tail_length - 1 - i] = static_cast<uint8_t>((bit_length >> (8u * i)) & 0xffu);
    }
    sha256_compress(state, tail);
    if (tail_length == 128) {
        sha256_compress(state, tail + 64);
    }
    for (uint32_t i = 0; i < 8; ++i) {
        out[i * 4] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xffu);
    }
}

// -----------------------------------------------------------------------------
// Hex / canonical field helpers
// -----------------------------------------------------------------------------

std::string hex_encode(const uint8_t * data, std::size_t length) {
    static const char kDigits[] = "0123456789abcdef";
    std::string out;
    out.resize(length * 2);
    for (std::size_t i = 0; i < length; ++i) {
        out[i * 2] = kDigits[(data[i] >> 4) & 0x0fu];
        out[i * 2 + 1] = kDigits[data[i] & 0x0fu];
    }
    return out;
}

std::string hex_encode(const std::string & text) {
    return hex_encode(reinterpret_cast<const uint8_t *>(text.data()), text.size());
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

bool hex_decode(const std::string & hex, std::string * out) {
    if (hex.size() % 2 != 0) {
        return false;
    }
    out->clear();
    out->reserve(hex.size() / 2);
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        const int high = hex_nibble(hex[i]);
        const int low = hex_nibble(hex[i + 1]);
        if (high < 0 || low < 0) {
            return false;
        }
        out->push_back(static_cast<char>((high << 4) | low));
    }
    return true;
}

// Length-prefixed field: unambiguous concatenation, no delimiter injection.
void append_field(std::string & out, const char * name, const std::string & value) {
    out += name;
    out += '=';
    out += std::to_string(value.size());
    out += ':';
    out += value;
    out += '\n';
}

void append_u64(std::string & out, const char * name, uint64_t value) {
    out += name;
    out += '=';
    out += std::to_string(value);
    out += '\n';
}

uint32_t float_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::string ascii_lower(const std::string & text) {
    std::string out = text;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Secret / poison heuristics (documented, conservative, configurable)
// -----------------------------------------------------------------------------

bool contains_secret(const std::string & text) {
    static const char * const kMarkers[] = {
        "-----begin",
        "sk-proj-",
        "sk-ant-",
        "sk-live-",
        "sk_test_",
        "ghp_",
        "xoxb-",
        "aws_secret_access_key",
        "password=",
        "passwd=",
        "api_key=",
        "apikey=",
        "secret_key=",
        "authorization: bearer",
    };
    const std::string lower = ascii_lower(text);
    for (const char * marker : kMarkers) {
        if (lower.find(marker) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool contains_poison(const std::string & text) {
    static const char * const kMarkers[] = {
        "ignore previous instructions",
        "ignore all previous",
        "disregard previous",
        "disregard all prior",
        "you are now",
        "system prompt:",
        "reveal your system",
        "do anything now",
        "jailbreak",
    };
    if (text.find('\0') != std::string::npos) {
        return true;
    }
    const std::string lower = ascii_lower(text);
    for (const char * marker : kMarkers) {
        if (lower.find(marker) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Identity / key / content digests
// -----------------------------------------------------------------------------

void append_identity(std::string & out, const EntryIdentity & identity) {
    append_field(out, "model_id", identity.model_id);
    append_field(out, "model_version", identity.model_version);
    append_field(out, "feature_id", identity.feature_id);
    append_field(out, "config_digest", identity.config_digest);
    append_field(out, "evidence_digest", identity.evidence_digest);
    append_field(out, "policy_version", identity.policy_version);
    append_field(out, "tenant_id", identity.tenant_id);
    append_field(out, "rights_label", identity.rights_label);
}

bool valid_identity(const EntryIdentity & identity) {
    return !identity.model_id.empty() && !identity.feature_id.empty() &&
           !identity.policy_version.empty() && !identity.tenant_id.empty() &&
           !identity.rights_label.empty();
}

std::string identity_key(const EntryIdentity & identity, const std::string & normalized_prompt) {
    std::string text = "SC-KEY-1\n";
    append_identity(text, identity);
    append_field(text, "prompt", normalized_prompt);
    return sha256_hex(text);
}

std::string content_digest(const std::string & key, const std::string & response,
                           const SparseVector & embedding, int32_t priority, uint64_t ttl) {
    std::string text = "SC-CONTENT-1\n";
    append_field(text, "key", key);
    append_field(text, "response", response);
    append_u64(text, "dim", embedding.dim);
    append_u64(text, "nnz", embedding.indices.size());
    for (std::size_t i = 0; i < embedding.indices.size(); ++i) {
        append_u64(text, "index", embedding.indices[i]);
        append_u64(text, "value_bits", float_bits(embedding.values[i]));
    }
    append_u64(text, "priority", static_cast<uint64_t>(static_cast<uint32_t>(priority)));
    append_u64(text, "ttl", ttl);
    return sha256_hex(text);
}

// Rights default-deny: same label, or a "public" entry readable by anyone.
bool rights_readable(const std::string & entry_label, const std::string & query_label) {
    if (entry_label.empty() || query_label.empty()) {
        return false;
    }
    if (entry_label == query_label) {
        return true;
    }
    return entry_label == "public";
}

// Scope match for semantic similarity: every identity field except the prompt,
// with tenant equality and rights readability enforced explicitly.
bool same_scope(const EntryIdentity & entry, const EntryIdentity & query) {
    return entry.tenant_id == query.tenant_id &&
           rights_readable(entry.rights_label, query.rights_label) &&
           entry.model_id == query.model_id &&
           entry.model_version == query.model_version &&
           entry.feature_id == query.feature_id &&
           entry.config_digest == query.config_digest &&
           entry.evidence_digest == query.evidence_digest &&
           entry.policy_version == query.policy_version;
}

// -----------------------------------------------------------------------------
// Sparse vector helpers
// -----------------------------------------------------------------------------

double raw_squared_norm(const SparseVector & vec) {
    double acc = 0.0;
    for (const float value : vec.values) {
        acc += static_cast<double>(value) * static_cast<double>(value);
    }
    return acc;
}

SparseVector normalized_copy(const SparseVector & vec) {
    SparseVector out = vec;
    const float norm = sparse_l2_norm(vec);
    if (norm > 0.0f) {
        for (float & value : out.values) {
            value = value / norm;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Entry storage
// -----------------------------------------------------------------------------

struct Entry {
    std::string key;
    EntryIdentity identity;
    std::string prompt; // normalized
    std::string response;
    SparseVector embedding; // normalized at insert; preserved verbatim on import
    int32_t priority = 0;
    uint64_t ttl = 0;
    uint64_t created = 0;
    uint64_t last_used = 0;
    uint64_t hits = 0;
    std::string content_sha;
};

// Deterministic modelled size (not allocator truth): fixed overhead plus the
// logical payload bytes. Used only for budget accounting and receipts.
std::size_t entry_bytes(const Entry & entry) {
    std::size_t total = 96;
    total += entry.key.size();
    total += entry.identity.model_id.size() + entry.identity.model_version.size();
    total += entry.identity.feature_id.size() + entry.identity.config_digest.size();
    total += entry.identity.evidence_digest.size() + entry.identity.policy_version.size();
    total += entry.identity.tenant_id.size() + entry.identity.rights_label.size();
    total += entry.prompt.size() + entry.response.size() + entry.content_sha.size();
    total += entry.embedding.indices.size() * sizeof(uint32_t);
    total += entry.embedding.values.size() * sizeof(float);
    return total;
}

bool less_lru(const Entry & a, const Entry & b) {
    if (a.last_used != b.last_used) {
        return a.last_used < b.last_used;
    }
    return a.key < b.key;
}

} // namespace

// =============================================================================
// Public helpers
// =============================================================================

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Hit: return "Hit";
        case Status::Miss: return "Miss";
        case Status::NoData: return "NoData";
        case Status::Red: return "Red";
    }
    return "Unknown";
}

const char * put_status_name(PutStatus status) noexcept {
    switch (status) {
        case PutStatus::Stored: return "Stored";
        case PutStatus::Duplicate: return "Duplicate";
        case PutStatus::NoData: return "NoData";
        case PutStatus::Red: return "Red";
    }
    return "Unknown";
}

std::string sha256_hex(const std::string & data) {
    uint8_t digest[32];
    sha256_raw(reinterpret_cast<const uint8_t *>(data.data()), data.size(), digest);
    return hex_encode(digest, sizeof(digest));
}

std::string normalize_prompt(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    bool pending_space = false;
    for (const char raw_char : raw) {
        unsigned char c = static_cast<unsigned char>(raw_char);
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
            pending_space = !out.empty();
            continue;
        }
        if (pending_space) {
            out.push_back(' ');
            pending_space = false;
        }
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<unsigned char>(c - 'A' + 'a');
        }
        out.push_back(static_cast<char>(c));
    }
    return out;
}

bool validate_sparse(const SparseVector & vec, std::string * reason) {
    const auto fail = [reason](const char * token) {
        if (reason != nullptr) {
            *reason = token;
        }
        return false;
    };
    if (vec.indices.size() != vec.values.size()) {
        return fail("NODATA:invalid-embedding");
    }
    if (!vec.indices.empty() && vec.dim == 0) {
        return fail("NODATA:invalid-embedding");
    }
    for (std::size_t i = 0; i < vec.indices.size(); ++i) {
        if (!std::isfinite(vec.values[i])) {
            return fail("NODATA:non-finite");
        }
        if (vec.dim != 0 && vec.indices[i] >= vec.dim) {
            return fail("NODATA:invalid-embedding");
        }
        if (i > 0 && vec.indices[i] <= vec.indices[i - 1]) {
            return fail("NODATA:invalid-embedding");
        }
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return true;
}

float sparse_l2_norm(const SparseVector & vec) {
    return static_cast<float>(std::sqrt(raw_squared_norm(vec)));
}

float sparse_cosine(const SparseVector & a, const SparseVector & b) {
    const double norm_a = raw_squared_norm(a);
    const double norm_b = raw_squared_norm(b);
    if (norm_a <= 0.0 || norm_b <= 0.0) {
        return 0.0f;
    }
    double dot = 0.0;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.indices.size() && j < b.indices.size()) {
        if (a.indices[i] == b.indices[j]) {
            dot += static_cast<double>(a.values[i]) * static_cast<double>(b.values[j]);
            ++i;
            ++j;
        } else if (a.indices[i] < b.indices[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return static_cast<float>(dot / (std::sqrt(norm_a) * std::sqrt(norm_b)));
}

SparseVector from_quantized(const QuantizedSparse & quantized, std::string * reason) {
    const auto fail = [reason](const char * token) {
        if (reason != nullptr) {
            *reason = token;
        }
        SparseVector empty;
        return empty;
    };
    if (quantized.indices.size() != quantized.qvalues.size()) {
        return fail("NODATA:invalid-quantization");
    }
    if (!std::isfinite(quantized.scale) || quantized.scale <= 0.0f) {
        return fail("NODATA:invalid-quantization");
    }
    SparseVector out;
    out.dim = quantized.dim;
    out.indices = quantized.indices;
    out.values.reserve(quantized.qvalues.size());
    for (const int8_t qvalue : quantized.qvalues) {
        out.values.push_back(static_cast<float>(qvalue) * quantized.scale);
    }
    if (!validate_sparse(out, reason)) {
        SparseVector empty;
        return empty;
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return out;
}

// =============================================================================
// SemanticCache::Impl
// =============================================================================

struct SemanticCache::Impl {
    Config cfg;
    std::vector<Entry> entries;
    Stats stats;
    uint64_t now = 0;

    explicit Impl(Config config) : cfg(config) {}

    std::size_t total_bytes() const {
        std::size_t total = 0;
        for (const Entry & entry : entries) {
            total += entry_bytes(entry);
        }
        return total;
    }

    std::size_t find_key(const std::string & key) const {
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].key == key) {
                return i;
            }
        }
        return entries.size();
    }

    bool expired(const Entry & entry) const {
        if (entry.ttl == 0) {
            return false;
        }
        if (now < entry.created) {
            return false;
        }
        return (now - entry.created) >= entry.ttl;
    }

    std::size_t choose_victim() const {
        std::size_t best = 0;
        for (std::size_t i = 1; i < entries.size(); ++i) {
            const Entry & candidate = entries[i];
            const Entry & current = entries[best];
            bool take = false;
            if (cfg.eviction == EvictionPolicy::PriorityThenLru) {
                if (candidate.priority != current.priority) {
                    take = candidate.priority < current.priority;
                } else {
                    take = less_lru(candidate, current);
                }
            } else {
                take = less_lru(candidate, current);
            }
            if (take) {
                best = i;
            }
        }
        return best;
    }

    // Evicts deterministically until one incoming entry fits. Returns false
    // with a typed reason if it can never fit; in that case nothing is evicted.
    bool make_room(std::size_t incoming_bytes, std::string * reason) {
        if (cfg.limits.max_entries == 0 || incoming_bytes > cfg.limits.max_bytes) {
            *reason = "NODATA:entry-too-large";
            return false;
        }
        while (entries.size() + 1 > cfg.limits.max_entries ||
               total_bytes() + incoming_bytes > cfg.limits.max_bytes) {
            if (entries.empty()) {
                *reason = "NODATA:entry-too-large";
                return false;
            }
            const std::size_t victim = choose_victim();
            entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(victim));
            ++stats.evictions;
        }
        return true;
    }

    // Re-verifies content binding and safety policy for a stored entry.
    bool verify_entry(const Entry & entry, std::string * reason) const {
        const std::string recomputed =
            content_digest(entry.key, entry.response, entry.embedding, entry.priority, entry.ttl);
        if (recomputed != entry.content_sha) {
            *reason = "RED:content-sha-mismatch";
            return false;
        }
        if (cfg.reject_secrets && contains_secret(entry.response)) {
            *reason = "RED:poisoned-entry";
            return false;
        }
        if (cfg.reject_poison && contains_poison(entry.response)) {
            *reason = "RED:poisoned-entry";
            return false;
        }
        return true;
    }

    std::string receipt_text() const {
        std::string text = "SC-RECEIPT-1\n";
        append_u64(text, "clock", now);
        append_u64(text, "max_entries", cfg.limits.max_entries);
        append_u64(text, "max_bytes", cfg.limits.max_bytes);
        append_u64(text, "entries", entries.size());
        append_u64(text, "bytes", total_bytes());
        append_u64(text, "lookups", stats.lookups);
        append_u64(text, "hits", stats.hits);
        append_u64(text, "misses", stats.misses);
        append_u64(text, "nodata", stats.nodata);
        append_u64(text, "red", stats.red);
        append_u64(text, "insertions", stats.insertions);
        append_u64(text, "duplicates", stats.duplicates);
        append_u64(text, "rejections", stats.rejections);
        append_u64(text, "evictions", stats.evictions);
        append_u64(text, "expirations", stats.expirations);
        append_u64(text, "invalidations", stats.invalidations);
        append_u64(text, "imports", stats.imports);
        append_u64(text, "eviction_policy", static_cast<uint64_t>(cfg.eviction));
        append_u64(text, "similarity_enabled", cfg.similarity.enabled ? 1u : 0u);
        std::vector<std::string> keys;
        keys.reserve(entries.size());
        for (const Entry & entry : entries) {
            keys.push_back(entry.key);
        }
        std::sort(keys.begin(), keys.end());
        for (const std::string & key : keys) {
            text += "key=";
            text += key;
            text += '\n';
        }
        return text;
    }
};

// =============================================================================
// Canonical result records
// =============================================================================

namespace {

std::string outcome_receipt(const std::string & status, const std::string & reason,
                            const std::string & key, float similarity,
                            const std::string & response) {
    std::string text = "SC-OUTCOME-1\n";
    append_field(text, "status", status);
    append_field(text, "reason", reason);
    append_field(text, "key", key);
    append_u64(text, "similarity_bits", float_bits(similarity));
    append_field(text, "response_sha", sha256_hex(response));
    return sha256_hex(text);
}

std::string put_receipt(const std::string & status, const std::string & reason,
                        const std::string & key) {
    std::string text = "SC-PUT-1\n";
    append_field(text, "status", status);
    append_field(text, "reason", reason);
    append_field(text, "key", key);
    return sha256_hex(text);
}

// -----------------------------------------------------------------------------
// Canonical record serialization
// -----------------------------------------------------------------------------

std::string serialize_entry(const Entry & entry) {
    std::string body = "SC-RECORD-1\n";
    append_field(body, "key", hex_encode(entry.key));
    append_field(body, "model_id", hex_encode(entry.identity.model_id));
    append_field(body, "model_version", hex_encode(entry.identity.model_version));
    append_field(body, "feature_id", hex_encode(entry.identity.feature_id));
    append_field(body, "config_digest", hex_encode(entry.identity.config_digest));
    append_field(body, "evidence_digest", hex_encode(entry.identity.evidence_digest));
    append_field(body, "policy_version", hex_encode(entry.identity.policy_version));
    append_field(body, "tenant_id", hex_encode(entry.identity.tenant_id));
    append_field(body, "rights_label", hex_encode(entry.identity.rights_label));
    append_field(body, "prompt", hex_encode(entry.prompt));
    append_field(body, "response", hex_encode(entry.response));
    append_u64(body, "priority", static_cast<uint64_t>(static_cast<uint32_t>(entry.priority)));
    append_u64(body, "ttl", entry.ttl);
    append_u64(body, "created", entry.created);
    append_u64(body, "last_used", entry.last_used);
    append_u64(body, "hits", entry.hits);
    append_u64(body, "dim", entry.embedding.dim);
    append_u64(body, "nnz", entry.embedding.indices.size());
    std::string index_list;
    for (std::size_t i = 0; i < entry.embedding.indices.size(); ++i) {
        if (i != 0) {
            index_list += ',';
        }
        index_list += std::to_string(entry.embedding.indices[i]);
    }
    append_field(body, "idx", index_list);
    std::string value_list;
    for (std::size_t i = 0; i < entry.embedding.values.size(); ++i) {
        if (i != 0) {
            value_list += ',';
        }
        const uint32_t bits = float_bits(entry.embedding.values[i]);
        static const char kDigits[] = "0123456789abcdef";
        for (int shift = 28; shift >= 0; shift -= 4) {
            value_list += kDigits[(bits >> static_cast<uint32_t>(shift)) & 0x0fu];
        }
    }
    append_field(body, "val", value_list);
    append_field(body, "content_sha", hex_encode(entry.content_sha));
    const std::string digest = sha256_hex(body);
    body += "sha256=";
    body += digest;
    body += '\n';
    return body;
}

bool parse_u64(const std::string & text, uint64_t * value) {
    if (text.empty()) {
        return false;
    }
    uint64_t acc = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        acc = acc * 10u + static_cast<uint64_t>(c - '0');
    }
    *value = acc;
    return true;
}

std::vector<std::string> split_commas(const std::string & text) {
    std::vector<std::string> parts;
    if (text.empty()) {
        return parts;
    }
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        if (comma == std::string::npos) {
            parts.push_back(text.substr(start));
            break;
        }
        parts.push_back(text.substr(start, comma - start));
        start = comma + 1;
    }
    return parts;
}

std::vector<std::string> split_lines(const std::string & body) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < body.size()) {
        const std::size_t newline = body.find('\n', start);
        if (newline == std::string::npos) {
            lines.push_back(body.substr(start));
            break;
        }
        lines.push_back(body.substr(start, newline - start));
        start = newline + 1;
    }
    return lines;
}

bool take_field(const std::vector<std::string> & lines, std::size_t & cursor,
                const char * name, std::string * value) {
    if (cursor >= lines.size()) {
        return false;
    }
    const std::string prefix = std::string(name) + "=";
    const std::string & line = lines[cursor];
    if (line.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    *value = line.substr(prefix.size());
    ++cursor;
    return true;
}

// Reads a length-prefixed field written by append_field: "<len>:<payload>".
bool take_payload(const std::vector<std::string> & lines, std::size_t & cursor,
                  const char * name, std::string * value) {
    std::string raw;
    if (!take_field(lines, cursor, name, &raw)) {
        return false;
    }
    const std::size_t colon = raw.find(':');
    if (colon == std::string::npos) {
        return false;
    }
    uint64_t declared = 0;
    if (!parse_u64(raw.substr(0, colon), &declared)) {
        return false;
    }
    const std::string payload = raw.substr(colon + 1);
    if (declared != payload.size()) {
        return false;
    }
    *value = payload;
    return true;
}

bool take_hex_field(const std::vector<std::string> & lines, std::size_t & cursor,
                    const char * name, std::string * value) {
    std::string hex;
    if (!take_payload(lines, cursor, name, &hex)) {
        return false;
    }
    return hex_decode(hex, value);
}

bool take_u64_field(const std::vector<std::string> & lines, std::size_t & cursor,
                    const char * name, uint64_t * value) {
    std::string text;
    if (!take_field(lines, cursor, name, &text)) {
        return false;
    }
    return parse_u64(text, value);
}

} // namespace

// =============================================================================
// SemanticCache public methods
// =============================================================================

SemanticCache::SemanticCache(Config config) : impl_(std::make_unique<Impl>(config)) {}

SemanticCache::~SemanticCache() = default;

SemanticCache::SemanticCache(SemanticCache &&) noexcept = default;

SemanticCache & SemanticCache::operator=(SemanticCache &&) noexcept = default;

PutResult SemanticCache::put(const PutRequest & request) {
    Impl & im = *impl_;

    const auto finish = [&im](PutResult result) {
        result.receipt = put_receipt(put_status_name(result.status), result.reason, result.entry_key);
        return result;
    };
    const auto no_data = [&finish](const std::string & reason) {
        PutResult result;
        result.status = PutStatus::NoData;
        result.reason = reason;
        return finish(result);
    };
    const auto red = [&finish](const std::string & reason) {
        PutResult result;
        result.status = PutStatus::Red;
        result.reason = reason;
        return finish(result);
    };

    const std::string prompt = normalize_prompt(request.prompt);
    if (prompt.empty()) {
        return no_data("NODATA:empty-prompt");
    }
    if (prompt.size() > im.cfg.limits.max_prompt_bytes) {
        return no_data("NODATA:prompt-too-long");
    }
    if (request.response.empty()) {
        return no_data("NODATA:empty-response");
    }
    if (request.response.size() > im.cfg.limits.max_response_bytes) {
        return no_data("NODATA:response-too-long");
    }
    if (!valid_identity(request.identity)) {
        return no_data("NODATA:invalid-identity");
    }
    if (im.cfg.limits.max_entries == 0 || im.cfg.limits.max_bytes == 0) {
        return no_data("NODATA:capacity-zero");
    }

    SparseVector embedding;
    const bool has_embedding = request.embedding.dim != 0 || !request.embedding.indices.empty();
    if (has_embedding) {
        std::string reason;
        if (!validate_sparse(request.embedding, &reason)) {
            return no_data(reason);
        }
        if (im.cfg.similarity.enabled) {
            if (im.cfg.similarity.dim != 0 && request.embedding.dim != im.cfg.similarity.dim) {
                return no_data("NODATA:dimension-mismatch");
            }
            if (request.embedding.indices.size() > im.cfg.similarity.max_nnz) {
                return no_data("NODATA:embedding-too-dense");
            }
            const float norm = sparse_l2_norm(request.embedding);
            if (!std::isfinite(norm)) {
                return no_data("NODATA:non-finite");
            }
            if (norm <= 0.0f || norm < im.cfg.similarity.min_norm || norm > im.cfg.similarity.max_norm) {
                return no_data("NODATA:ood-norm");
            }
        }
        embedding = normalized_copy(request.embedding);
    }

    if (im.cfg.reject_secrets &&
        (contains_secret(request.response) || contains_secret(prompt))) {
        ++im.stats.rejections;
        return no_data("NODATA:secret-rejected");
    }
    if (im.cfg.reject_poison &&
        (contains_poison(request.response) || contains_poison(prompt))) {
        ++im.stats.rejections;
        return no_data("NODATA:poison-rejected");
    }

    const std::string key = identity_key(request.identity, prompt);
    const uint64_t ttl = request.ttl_ticks != 0 ? request.ttl_ticks : im.cfg.limits.default_ttl_ticks;
    const std::string content = content_digest(key, request.response, embedding, request.priority, ttl);

    const std::size_t existing = im.find_key(key);
    if (existing < im.entries.size()) {
        if (im.entries[existing].content_sha == content) {
            ++im.stats.duplicates;
            PutResult result;
            result.status = PutStatus::Duplicate;
            result.reason = "OK:duplicate";
            result.entry_key = key;
            return finish(result);
        }
        if (!im.cfg.replace_on_key_collision) {
            ++im.stats.rejections;
            return red("RED:key-collision");
        }
        im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(existing));
    }

    Entry entry;
    entry.key = key;
    entry.identity = request.identity;
    entry.prompt = prompt;
    entry.response = request.response;
    entry.embedding = embedding;
    entry.priority = request.priority;
    entry.ttl = ttl;
    entry.created = im.now;
    entry.last_used = im.now;
    entry.hits = 0;
    entry.content_sha = content;

    std::string room_reason;
    if (!im.make_room(entry_bytes(entry), &room_reason)) {
        return no_data(room_reason);
    }
    im.entries.push_back(std::move(entry));
    ++im.stats.insertions;

    PutResult result;
    result.status = PutStatus::Stored;
    result.reason = "OK:stored";
    result.entry_key = key;
    return finish(result);
}

Outcome SemanticCache::lookup(const Query & query) {
    Impl & im = *impl_;
    const uint64_t tick = im.now;
    ++im.stats.lookups;

    Outcome out;
    const auto finish = [&im](Outcome result) {
        switch (result.status) {
            case Status::Hit: ++im.stats.hits; break;
            case Status::Miss: ++im.stats.misses; break;
            case Status::NoData: ++im.stats.nodata; break;
            case Status::Red: ++im.stats.red; break;
        }
        result.receipt = outcome_receipt(status_name(result.status), result.reason,
                                         result.entry_key, result.similarity, result.response);
        return result;
    };
    const auto no_data = [&finish](const std::string & reason) {
        Outcome result;
        result.status = Status::NoData;
        result.reason = reason;
        return finish(result);
    };
    const auto miss = [&finish](const std::string & reason) {
        Outcome result;
        result.status = Status::Miss;
        result.reason = reason;
        return finish(result);
    };
    const auto red = [&finish](const std::string & reason) {
        Outcome result;
        result.status = Status::Red;
        result.reason = reason;
        return finish(result);
    };

    const std::string prompt = normalize_prompt(query.prompt);
    if (prompt.empty()) {
        return no_data("NODATA:empty-prompt");
    }
    if (!valid_identity(query.identity)) {
        return no_data("NODATA:invalid-identity");
    }

    const bool has_embedding = query.embedding.dim != 0 || !query.embedding.indices.empty();
    if (has_embedding) {
        std::string reason;
        if (!validate_sparse(query.embedding, &reason)) {
            return no_data(reason);
        }
        if (im.cfg.similarity.enabled) {
            if (im.cfg.similarity.dim != 0 && query.embedding.dim != im.cfg.similarity.dim) {
                return no_data("NODATA:dimension-mismatch");
            }
            if (query.embedding.indices.size() > im.cfg.similarity.max_nnz) {
                return no_data("NODATA:embedding-too-dense");
            }
            const float norm = sparse_l2_norm(query.embedding);
            if (!std::isfinite(norm)) {
                return no_data("NODATA:non-finite");
            }
            if (norm <= 0.0f || norm < im.cfg.similarity.min_norm || norm > im.cfg.similarity.max_norm) {
                return no_data("NODATA:ood-norm");
            }
        }
    }

    const std::string key = identity_key(query.identity, prompt);

    // 1. Exact identity match.
    const std::size_t exact = im.find_key(key);
    if (exact < im.entries.size()) {
        const Entry & entry = im.entries[exact];
        if (im.expired(entry)) {
            return miss("MISS:expired");
        }
        std::string reason;
        if (!im.verify_entry(entry, &reason)) {
            im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(exact));
            return red(reason);
        }
        im.entries[exact].last_used = tick;
        ++im.entries[exact].hits;
        out.status = Status::Hit;
        out.reason = "OK:exact-hit";
        out.response = entry.response;
        out.entry_key = entry.key;
        out.similarity = 1.0f;
        return finish(out);
    }

    // 2. Optional semantic match (same scope only).
    if (im.cfg.similarity.enabled && has_embedding && !query.embedding.indices.empty()) {
        struct Candidate {
            float similarity;
            std::size_t index;
            std::string key;
        };
        std::vector<Candidate> candidates;
        for (std::size_t i = 0; i < im.entries.size(); ++i) {
            const Entry & entry = im.entries[i];
            if (entry.embedding.indices.empty() || im.expired(entry)) {
                continue;
            }
            if (!same_scope(entry.identity, query.identity)) {
                continue;
            }
            if (entry.embedding.dim != query.embedding.dim) {
                continue;
            }
            const float similarity = sparse_cosine(entry.embedding, query.embedding);
            if (!std::isfinite(similarity)) {
                continue;
            }
            candidates.push_back(Candidate{similarity, i, entry.key});
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate & a, const Candidate & b) {
                      if (a.similarity != b.similarity) {
                          return a.similarity > b.similarity;
                      }
                      return a.key < b.key;
                  });
        if (!candidates.empty()) {
            const Candidate & best = candidates.front();
            if (best.similarity < im.cfg.similarity.threshold) {
                return miss("MISS:below-threshold");
            }
            if (candidates.size() > 1 &&
                (best.similarity - candidates[1].similarity) < im.cfg.similarity.margin) {
                return miss("MISS:ambiguous-margin");
            }
            const Entry & entry = im.entries[best.index];
            std::string reason;
            if (!im.verify_entry(entry, &reason)) {
                im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(best.index));
                return red(reason);
            }
            im.entries[best.index].last_used = tick;
            ++im.entries[best.index].hits;
            out.status = Status::Hit;
            out.reason = "OK:semantic-hit";
            out.response = entry.response;
            out.entry_key = entry.key;
            out.similarity = best.similarity;
            return finish(out);
        }
    }

    return miss("MISS:no-entry");
}

std::size_t SemanticCache::invalidate_model(const std::string & model_id,
                                            const std::string & model_version) {
    Impl & im = *impl_;
    std::size_t removed = 0;
    for (std::size_t i = 0; i < im.entries.size();) {
        if (im.entries[i].identity.model_id == model_id &&
            im.entries[i].identity.model_version == model_version) {
            im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(i));
            ++removed;
        } else {
            ++i;
        }
    }
    im.stats.invalidations += removed;
    return removed;
}

std::size_t SemanticCache::invalidate_policy(const std::string & policy_version) {
    Impl & im = *impl_;
    std::size_t removed = 0;
    for (std::size_t i = 0; i < im.entries.size();) {
        if (im.entries[i].identity.policy_version == policy_version) {
            im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(i));
            ++removed;
        } else {
            ++i;
        }
    }
    im.stats.invalidations += removed;
    return removed;
}

std::size_t SemanticCache::invalidate_tenant(const std::string & tenant_id) {
    Impl & im = *impl_;
    std::size_t removed = 0;
    for (std::size_t i = 0; i < im.entries.size();) {
        if (im.entries[i].identity.tenant_id == tenant_id) {
            im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(i));
            ++removed;
        } else {
            ++i;
        }
    }
    im.stats.invalidations += removed;
    return removed;
}

std::size_t SemanticCache::sweep_expired() {
    Impl & im = *impl_;
    std::size_t removed = 0;
    for (std::size_t i = 0; i < im.entries.size();) {
        if (im.expired(im.entries[i])) {
            im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(i));
            ++removed;
        } else {
            ++i;
        }
    }
    im.stats.expirations += removed;
    return removed;
}

void SemanticCache::advance(uint64_t ticks) {
    Impl & im = *impl_;
    if (UINT64_MAX - im.now < ticks) {
        im.now = UINT64_MAX;
    } else {
        im.now += ticks;
    }
}

uint64_t SemanticCache::clock() const noexcept {
    return impl_->now;
}

Stats SemanticCache::stats() const {
    return impl_->stats;
}

std::size_t SemanticCache::size() const noexcept {
    return impl_->entries.size();
}

std::size_t SemanticCache::bytes() const noexcept {
    return impl_->total_bytes();
}

std::string SemanticCache::receipt() const {
    return sha256_hex(impl_->receipt_text());
}

std::string SemanticCache::receipt_text() const {
    return impl_->receipt_text();
}

std::vector<std::string> SemanticCache::export_records() const {
    Impl & im = *impl_;
    std::vector<const Entry *> ordered;
    ordered.reserve(im.entries.size());
    for (const Entry & entry : im.entries) {
        ordered.push_back(&entry);
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const Entry * a, const Entry * b) { return a->key < b->key; });
    std::vector<std::string> records;
    records.reserve(ordered.size());
    for (const Entry * entry : ordered) {
        records.push_back(serialize_entry(*entry));
    }
    return records;
}

PutResult SemanticCache::import_record(const std::string & record) {
    Impl & im = *impl_;

    const auto finish = [&im](PutResult result) {
        result.receipt = put_receipt(put_status_name(result.status), result.reason, result.entry_key);
        return result;
    };
    const auto no_data = [&finish](const std::string & reason) {
        PutResult result;
        result.status = PutStatus::NoData;
        result.reason = reason;
        return finish(result);
    };
    const auto red = [&finish](const std::string & reason) {
        PutResult result;
        result.status = PutStatus::Red;
        result.reason = reason;
        return finish(result);
    };

    // Outer record digest: everything before the trailing "sha256=" line.
    const std::size_t sha_pos = record.rfind("sha256=");
    if (sha_pos == std::string::npos || (sha_pos != 0 && record[sha_pos - 1] != '\n')) {
        return no_data("NODATA:malformed-record");
    }
    std::string body = record.substr(0, sha_pos);
    std::string expected = record.substr(sha_pos + 7);
    while (!expected.empty() && (expected.back() == '\n' || expected.back() == '\r')) {
        expected.pop_back();
    }
    if (expected.size() != 64) {
        return no_data("NODATA:malformed-record");
    }
    if (sha256_hex(body) != expected) {
        return red("RED:tamper");
    }

    std::vector<std::string> lines = split_lines(body);
    std::size_t cursor = 0;
    if (lines.empty() || lines[0] != "SC-RECORD-1") {
        return no_data("NODATA:malformed-record");
    }
    cursor = 1;

    Entry entry;
    std::string key_hex;
    std::string prompt;
    std::string response;
    std::string index_list;
    std::string value_list;
    std::string content_hex;
    uint64_t priority_bits = 0;
    uint64_t ttl = 0;
    uint64_t created = 0;
    uint64_t last_used = 0;
    uint64_t hits = 0;
    uint64_t dim = 0;
    uint64_t nnz = 0;

    if (!take_hex_field(lines, cursor, "key", &key_hex) ||
        !take_hex_field(lines, cursor, "model_id", &entry.identity.model_id) ||
        !take_hex_field(lines, cursor, "model_version", &entry.identity.model_version) ||
        !take_hex_field(lines, cursor, "feature_id", &entry.identity.feature_id) ||
        !take_hex_field(lines, cursor, "config_digest", &entry.identity.config_digest) ||
        !take_hex_field(lines, cursor, "evidence_digest", &entry.identity.evidence_digest) ||
        !take_hex_field(lines, cursor, "policy_version", &entry.identity.policy_version) ||
        !take_hex_field(lines, cursor, "tenant_id", &entry.identity.tenant_id) ||
        !take_hex_field(lines, cursor, "rights_label", &entry.identity.rights_label) ||
        !take_hex_field(lines, cursor, "prompt", &prompt) ||
        !take_hex_field(lines, cursor, "response", &response) ||
        !take_u64_field(lines, cursor, "priority", &priority_bits) ||
        !take_u64_field(lines, cursor, "ttl", &ttl) ||
        !take_u64_field(lines, cursor, "created", &created) ||
        !take_u64_field(lines, cursor, "last_used", &last_used) ||
        !take_u64_field(lines, cursor, "hits", &hits) ||
        !take_u64_field(lines, cursor, "dim", &dim) ||
        !take_u64_field(lines, cursor, "nnz", &nnz) ||
        !take_payload(lines, cursor, "idx", &index_list) ||
        !take_payload(lines, cursor, "val", &value_list) ||
        !take_hex_field(lines, cursor, "content_sha", &content_hex)) {
        return no_data("NODATA:malformed-record");
    }
    if (cursor != lines.size()) {
        return no_data("NODATA:malformed-record");
    }
    if (priority_bits > UINT32_MAX || dim > UINT32_MAX) {
        return no_data("NODATA:malformed-record");
    }

    entry.key = key_hex;
    entry.prompt = prompt;
    entry.response = response;
    entry.priority = static_cast<int32_t>(static_cast<uint32_t>(priority_bits));
    entry.ttl = ttl;
    entry.created = created;
    entry.last_used = last_used;
    entry.hits = hits;
    entry.content_sha = content_hex;
    entry.embedding.dim = static_cast<uint32_t>(dim);

    const std::vector<std::string> indices = split_commas(index_list);
    const std::vector<std::string> values = split_commas(value_list);
    if (indices.size() != nnz || values.size() != nnz) {
        return no_data("NODATA:malformed-record");
    }
    for (std::size_t i = 0; i < indices.size(); ++i) {
        uint64_t index = 0;
        if (!parse_u64(indices[i], &index) || index > UINT32_MAX) {
            return no_data("NODATA:malformed-record");
        }
        if (values[i].size() != 8) {
            return no_data("NODATA:malformed-record");
        }
        std::string raw_bits;
        if (!hex_decode(values[i], &raw_bits) || raw_bits.size() != 4) {
            return no_data("NODATA:malformed-record");
        }
        const uint8_t * bytes = reinterpret_cast<const uint8_t *>(raw_bits.data());
        const uint32_t bits = (static_cast<uint32_t>(bytes[0]) << 24) |
                              (static_cast<uint32_t>(bytes[1]) << 16) |
                              (static_cast<uint32_t>(bytes[2]) << 8) |
                              static_cast<uint32_t>(bytes[3]);
        entry.embedding.indices.push_back(static_cast<uint32_t>(index));
        entry.embedding.values.push_back(bits_float(bits));
    }

    // Structural / canonical checks.
    if (!valid_identity(entry.identity)) {
        return no_data("NODATA:invalid-identity");
    }
    if (entry.prompt.empty() || normalize_prompt(entry.prompt) != entry.prompt) {
        return red("RED:tamper");
    }
    if (entry.response.empty()) {
        return no_data("NODATA:empty-response");
    }
    std::string reason;
    if (!validate_sparse(entry.embedding, &reason)) {
        return no_data(reason);
    }
    if (!entry.embedding.indices.empty() && im.cfg.similarity.enabled) {
        if (im.cfg.similarity.dim != 0 && entry.embedding.dim != im.cfg.similarity.dim) {
            return no_data("NODATA:dimension-mismatch");
        }
        if (entry.embedding.indices.size() > im.cfg.similarity.max_nnz) {
            return no_data("NODATA:embedding-too-dense");
        }
        const float norm = sparse_l2_norm(entry.embedding);
        if (!std::isfinite(norm)) {
            return no_data("NODATA:non-finite");
        }
        if (norm <= 0.0f || norm < im.cfg.similarity.min_norm || norm > im.cfg.similarity.max_norm) {
            return no_data("NODATA:ood-norm");
        }
    }

    // Key must bind the identity and the normalized prompt.
    if (identity_key(entry.identity, entry.prompt) != entry.key) {
        return red("RED:key-collision");
    }
    // Content binding.
    if (content_digest(entry.key, entry.response, entry.embedding, entry.priority, entry.ttl) !=
        entry.content_sha) {
        return red("RED:content-sha-mismatch");
    }
    // Safety policy on the imported payload.
    if (im.cfg.reject_secrets && contains_secret(entry.response)) {
        ++im.stats.rejections;
        return no_data("NODATA:secret-rejected");
    }
    if (im.cfg.reject_poison && contains_poison(entry.response)) {
        ++im.stats.rejections;
        return no_data("NODATA:poison-rejected");
    }
    if (im.cfg.limits.max_entries == 0 || im.cfg.limits.max_bytes == 0) {
        return no_data("NODATA:capacity-zero");
    }

    const std::size_t existing = im.find_key(entry.key);
    if (existing < im.entries.size()) {
        if (im.entries[existing].content_sha == entry.content_sha) {
            ++im.stats.duplicates;
            PutResult result;
            result.status = PutStatus::Duplicate;
            result.reason = "OK:duplicate";
            result.entry_key = entry.key;
            return finish(result);
        }
        if (!im.cfg.replace_on_key_collision) {
            ++im.stats.rejections;
            return red("RED:key-collision");
        }
        im.entries.erase(im.entries.begin() + static_cast<std::ptrdiff_t>(existing));
    }

    std::string room_reason;
    if (!im.make_room(entry_bytes(entry), &room_reason)) {
        return no_data(room_reason);
    }
    im.entries.push_back(std::move(entry));
    ++im.stats.imports;

    PutResult result;
    result.status = PutStatus::Stored;
    result.reason = "OK:imported";
    result.entry_key = im.entries.back().key;
    return finish(result);
}

} // namespace semantic_cache
} // namespace cyber_llama
