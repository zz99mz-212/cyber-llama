// Deterministic fuzzy / content-defined KV prefix reuse. See the header for the
// contract. Classical scalar CPU only; C++17 standard library only.

#include "cyber_llama/fuzzy_prefix_cache.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace cyber_llama {
namespace fuzzy_prefix {

// -----------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (clean-room)
// -----------------------------------------------------------------------------

namespace {

constexpr uint32_t kSha256K[64] = {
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

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32 - n));
}

void sha256_compress(uint32_t h[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (size_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

unsigned ilog2(uint64_t v) noexcept {
    unsigned r = 0;
    while (v >>= 1) ++r;
    return r;
}

uint64_t boundary_mask(unsigned bits) noexcept {
    constexpr uint64_t kBase = 0x9E3779B97F4A7C15ull;
    if (bits >= 64) return ~0ull;
    return kBase & ((1ull << bits) - 1ull);
}

const std::array<uint64_t, 256> & gear_table() {
    static const std::array<uint64_t, 256> table = [] {
        std::array<uint64_t, 256> t{};
        uint64_t x = 0x1337C0DEull;
        for (size_t i = 0; i < t.size(); ++i) {
            t[i] = splitmix64(x);
            x += 0x9E3779B97F4A7C15ull;
        }
        return t;
    }();
    return table;
}

uint64_t fnv1a_tokens(const int32_t * tokens, size_t n) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(tokens[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8 * b)) & 0xffu;
            h *= 0x100000001b3ull;
        }
    }
    h ^= static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull;
    return h;
}

template <typename Fn>
void for_each_shingle(const std::vector<int32_t> & tokens, Fn && fn) {
    const size_t n = kShingleTokens;
    if (tokens.empty()) return;
    if (tokens.size() < n) {
        fn(fnv1a_tokens(tokens.data(), tokens.size()));
        return;
    }
    for (size_t i = 0; i + n <= tokens.size(); ++i) {
        fn(fnv1a_tokens(tokens.data() + i, n));
    }
}

uint64_t minhash_seed(size_t i) noexcept {
    return splitmix64(0x51ED270B00000000ull + static_cast<uint64_t>(i));
}

const char * const kHexDigits = "0123456789abcdef";

std::string hex_u64(uint64_t v) {
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[static_cast<size_t>(i)] = kHexDigits[v & 0xfu];
        v >>= 4;
    }
    return s;
}

void append_u32le(std::string & s, uint32_t v) {
    s.push_back(static_cast<char>(v & 0xffu));
    s.push_back(static_cast<char>((v >> 8) & 0xffu));
    s.push_back(static_cast<char>((v >> 16) & 0xffu));
    s.push_back(static_cast<char>((v >> 24) & 0xffu));
}

std::string token_hex(const std::vector<int32_t> & tokens) {
    std::string s;
    s.reserve(tokens.size() * 8);
    for (const int32_t t : tokens) {
        const uint32_t v = static_cast<uint32_t>(t);
        for (int b = 3; b >= 0; --b) {
            const uint8_t byte = static_cast<uint8_t>(v >> (8 * b));
            s.push_back(kHexDigits[byte >> 4]);
            s.push_back(kHexDigits[byte & 0xfu]);
        }
    }
    return s;
}

} // namespace

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[kDigestBytes]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const size_t full = len / 64;
    for (size_t i = 0; i < full; ++i) sha256_compress(h, data + i * 64);

    uint8_t tail[128] = {0};
    const size_t rem = len % 64;
    if (rem != 0) std::memcpy(tail, data + full * 64, rem);
    tail[rem] = 0x80u;
    const size_t tail_len = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ull;
    for (size_t i = 0; i < 8; ++i) {
        tail[tail_len - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
    }
    sha256_compress(h, tail);
    if (tail_len == 128) sha256_compress(h, tail + 64);
    for (size_t i = 0; i < 8; ++i) {
        out[i * 4] = static_cast<uint8_t>(h[i] >> 24);
        out[i * 4 + 1] = static_cast<uint8_t>(h[i] >> 16);
        out[i * 4 + 2] = static_cast<uint8_t>(h[i] >> 8);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i]);
    }
}

std::string hex_digest(const uint8_t digest[kDigestBytes]) {
    std::string s;
    s.reserve(kDigestBytes * 2);
    for (size_t i = 0; i < kDigestBytes; ++i) {
        s.push_back(kHexDigits[digest[i] >> 4]);
        s.push_back(kHexDigits[digest[i] & 0xfu]);
    }
    return s;
}

std::string sha256_hex(const std::string & data) {
    uint8_t digest[kDigestBytes];
    sha256_bytes(reinterpret_cast<const uint8_t *>(data.data()), data.size(), digest);
    return hex_digest(digest);
}

std::string hex_encode(const std::string & raw) {
    std::string s;
    s.reserve(raw.size() * 2);
    for (const char c : raw) {
        const uint8_t byte = static_cast<uint8_t>(c);
        s.push_back(kHexDigits[byte >> 4]);
        s.push_back(kHexDigits[byte & 0xfu]);
    }
    return s;
}

// -----------------------------------------------------------------------------
// Chunking / sketches
// -----------------------------------------------------------------------------

bool chunking_config_valid(const ChunkingConfig & cfg) noexcept {
    return cfg.min_tokens >= 1 && cfg.avg_tokens >= cfg.min_tokens &&
           cfg.avg_tokens >= 2 && cfg.max_tokens >= cfg.avg_tokens &&
           cfg.max_tokens <= kMaxChunkTokens;
}

std::array<uint8_t, kDigestBytes> chunk_digest(const std::vector<int32_t> & tokens) {
    std::string in = "cyber-llama/fuzzy-chunk/v1";
    in.push_back('\0');
    append_u32le(in, static_cast<uint32_t>(tokens.size()));
    for (const int32_t t : tokens) append_u32le(in, static_cast<uint32_t>(t));
    std::array<uint8_t, kDigestBytes> d{};
    sha256_bytes(reinterpret_cast<const uint8_t *>(in.data()), in.size(), d.data());
    return d;
}

std::string chunk_digest_hex(const std::vector<int32_t> & tokens) {
    const auto d = chunk_digest(tokens);
    return hex_digest(d.data());
}

ChunkingResult content_defined_chunks(const std::vector<int32_t> & tokens,
                                      const ChunkingConfig & cfg) {
    ChunkingResult r;
    if (!chunking_config_valid(cfg)) {
        r.status = Status::Red;
        r.reason = "RED:invalid-chunking";
        return r;
    }
    if (tokens.empty()) {
        r.status = Status::NoData;
        r.reason = "NODATA:empty-prompt";
        return r;
    }
    if (tokens.size() > kMaxPromptTokens) {
        r.status = Status::Red;
        r.reason = "RED:oversize";
        return r;
    }
    r.status = Status::Hit;
    r.reason = "OK:chunked";

    const auto & gear = gear_table();
    const size_t min_t = cfg.min_tokens;
    const size_t avg_t = cfg.avg_tokens;
    const size_t max_t = cfg.max_tokens;
    const unsigned bits = ilog2(avg_t);
    const uint64_t mask_s = boundary_mask(bits + 2);
    const uint64_t mask_l = boundary_mask(bits > 2 ? bits - 2 : bits);

    auto emit = [&r, &tokens](size_t start, size_t end) {
        Chunk c;
        c.offset = static_cast<uint32_t>(start);
        c.tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(start),
                        tokens.begin() + static_cast<std::ptrdiff_t>(end));
        c.digest = chunk_digest(c.tokens);
        c.minhash = minhash_signature(c.tokens);
        c.simhash = simhash64(c.tokens);
        r.chunks.push_back(std::move(c));
    };

    size_t start = 0;
    while (start < tokens.size()) {
        const size_t remaining = tokens.size() - start;
        if (remaining <= min_t) {
            emit(start, tokens.size());
            break;
        }
        const size_t limit = start + std::min(max_t, remaining);
        uint64_t h = 0;
        size_t end = start;
        for (size_t i = start; i < limit; ++i) {
            // Token ids are avalanched before the gear feed: raw ids from a
            // small vocabulary have zero high bytes, which would pin the low
            // rolling-hash bits to one gear entry and starve the boundary test.
            const uint32_t v = static_cast<uint32_t>(
                splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]))));
            h = (h << 1) + gear[v & 0xffu];
            h = (h << 1) + gear[(v >> 8) & 0xffu];
            h = (h << 1) + gear[(v >> 16) & 0xffu];
            h = (h << 1) + gear[(v >> 24) & 0xffu];
            const size_t len = i - start + 1;
            if (len < min_t) continue;
            const uint64_t mask = (len < avg_t) ? mask_s : mask_l;
            if ((h & mask) == 0) {
                end = i + 1;
                break;
            }
        }
        if (end == start) end = limit;
        emit(start, end);
        start = end;
    }
    return r;
}

std::array<uint64_t, kMinhashK> minhash_signature(const std::vector<int32_t> & tokens) {
    std::array<uint64_t, kMinhashK> sig;
    sig.fill(std::numeric_limits<uint64_t>::max());
    for_each_shingle(tokens, [&sig](uint64_t s) {
        for (size_t i = 0; i < kMinhashK; ++i) {
            const uint64_t v = splitmix64(s ^ minhash_seed(i));
            if (v < sig[i]) sig[i] = v;
        }
    });
    return sig;
}

uint64_t simhash64(const std::vector<int32_t> & tokens) {
    int64_t weight[64] = {0};
    bool any = false;
    for_each_shingle(tokens, [&weight, &any](uint64_t s) {
        any = true;
        for (size_t b = 0; b < 64; ++b) {
            weight[b] += ((s >> b) & 1ull) ? 1 : -1;
        }
    });
    if (!any) return 0;
    uint64_t out = 0;
    for (size_t b = 0; b < 64; ++b) {
        if (weight[b] > 0) out |= (1ull << b);
    }
    return out;
}

double minhash_jaccard(const std::array<uint64_t, kMinhashK> & a,
                       const std::array<uint64_t, kMinhashK> & b) noexcept {
    size_t equal = 0;
    for (size_t i = 0; i < kMinhashK; ++i) equal += (a[i] == b[i]) ? 1 : 0;
    return static_cast<double>(equal) / static_cast<double>(kMinhashK);
}

uint32_t hamming64(uint64_t a, uint64_t b) noexcept {
    return static_cast<uint32_t>(__builtin_popcountll(a ^ b));
}

uint32_t verified_common_prefix(const std::vector<int32_t> & a,
                                const std::vector<int32_t> & b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<uint32_t>(i);
}

VerifyClass classify_chunk_verify(const std::array<uint8_t, kDigestBytes> & recorded_key,
                                  const std::array<uint8_t, kDigestBytes> & stored_computed,
                                  const std::array<uint8_t, kDigestBytes> & requested_computed,
                                  bool stored_content_equals_requested) noexcept {
    // Precedence: the stored block must first be consistent with its own key
    // (Tamper). Only then does key equality matter: same key with different
    // content is a Collision, a different key is just another chunk.
    if (stored_computed != recorded_key) return VerifyClass::Tamper;
    if (recorded_key == requested_computed) {
        return stored_content_equals_requested ? VerifyClass::Match
                                               : VerifyClass::Collision;
    }
    return VerifyClass::ContentMismatch;
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Hit: return "Hit";
        case Status::Miss: return "Miss";
        case Status::NoData: return "NoData";
        case Status::Red: return "Red";
    }
    return "Unknown";
}

const char * verify_class_name(VerifyClass vc) noexcept {
    switch (vc) {
        case VerifyClass::Match: return "Match";
        case VerifyClass::ContentMismatch: return "ContentMismatch";
        case VerifyClass::Collision: return "Collision";
        case VerifyClass::Tamper: return "Tamper";
    }
    return "Unknown";
}

const char * reuse_mode_name(ReuseMode mode) noexcept {
    switch (mode) {
        case ReuseMode::NoReuse: return "NoReuse";
        case ReuseMode::LruPrompt: return "LruPrompt";
        case ReuseMode::ExactChunk: return "ExactChunk";
        case ReuseMode::FuzzyChunk: return "FuzzyChunk";
    }
    return "Unknown";
}

// -----------------------------------------------------------------------------
// Cache implementation
// -----------------------------------------------------------------------------

namespace {

struct Entry {
    uint64_t id = 0;
    std::string tenant;
    std::string rights;
    uint64_t session = 0;
    std::vector<int32_t> tokens;
    std::array<uint8_t, kDigestBytes> digest{};
    std::array<uint64_t, kMinhashK> minhash{};
    uint64_t simhash = 0;
    uint64_t bytes = 0;
    bool pinned = false;
    bool evidence = false;
    uint32_t priority = 0;
    uint64_t hits = 0;
    uint64_t last_used = 0;
    std::string seal;
};

bool rights_readable(const std::string & stored, const std::string & requested) noexcept {
    if (stored == "UnknownQuarantine" || requested == "UnknownQuarantine") return false;
    return stored == requested || stored == "public";
}

bool validate_owner(const Owner & o, std::string & reason) {
    if (o.tenant.empty()) {
        reason = "RED:invalid-tenant";
        return false;
    }
    if (o.tenant.size() > kComponentMax) {
        reason = "RED:invalid-tenant";
        return false;
    }
    if (o.rights.empty()) {
        reason = "RED:invalid-rights";
        return false;
    }
    if (o.rights.size() > kComponentMax) {
        reason = "RED:invalid-rights";
        return false;
    }
    return true;
}

std::string minhash_hex(const std::array<uint64_t, kMinhashK> & sig) {
    std::string s;
    for (size_t i = 0; i < kMinhashK; ++i) {
        if (i != 0) s.push_back('-');
        s += hex_u64(sig[i]);
    }
    return s;
}

std::string entry_seal(const Entry & e) {
    std::string s = "FP-ENTRY-1";
    s += "\ntenant=" + hex_encode(e.tenant);
    s += "\nrights=" + hex_encode(e.rights);
    s += "\nsession=" + std::to_string(e.session);
    s += "\ndigest=" + hex_digest(e.digest.data());
    s += "\nminhash=" + minhash_hex(e.minhash);
    s += "\nsimhash=" + hex_u64(e.simhash);
    s += "\npinned=" + std::string(e.pinned ? "1" : "0");
    s += "\nevidence=" + std::string(e.evidence ? "1" : "0");
    s += "\npriority=" + std::to_string(e.priority);
    s += "\ntokens=" + token_hex(e.tokens);
    return sha256_hex(s);
}

bool evict_before(const Entry & a, const Entry & b, EvictionPolicy policy) noexcept {
    if (policy == EvictionPolicy::PriorityThenLru && a.priority != b.priority) {
        return a.priority < b.priority;
    }
    if (a.last_used != b.last_used) return a.last_used < b.last_used;
    return a.id < b.id;
}

std::string pad_id(uint64_t id) {
    std::string s = std::to_string(id);
    if (s.size() < 20) s.insert(0, 20 - s.size(), '0');
    return s;
}

} // namespace

struct FuzzyPrefixCache::Impl {
    CacheConfig cfg;
    std::vector<Entry> entries;
    uint64_t next_id = 1;
    uint64_t tick = 0;
    Stats st;

    explicit Impl(const CacheConfig & c) : cfg(c) {}

    void refresh() {
        st.entries = static_cast<uint32_t>(entries.size());
        uint64_t bytes = 0;
        for (const auto & e : entries) bytes += e.bytes;
        st.live_bytes = bytes;
    }

    Entry * find_id(uint64_t id) {
        for (auto & e : entries) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    const Entry * find_id(uint64_t id) const {
        for (const auto & e : entries) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    struct EvictOutcome {
        uint32_t evicted = 0;
        uint64_t bytes = 0;
        bool blocked = false;
    };

    EvictOutcome evict_down(uint64_t target_bytes, uint32_t target_entries,
                            EvictionPolicy policy) {
        EvictOutcome out;
        while (entries.size() > static_cast<size_t>(target_entries) ||
               st.live_bytes > target_bytes) {
            size_t best = entries.size();
            for (size_t i = 0; i < entries.size(); ++i) {
                if (entries[i].pinned || entries[i].evidence) continue;
                if (best == entries.size() || evict_before(entries[i], entries[best], policy)) {
                    best = i;
                }
            }
            if (best == entries.size()) {
                out.blocked = true;
                break;
            }
            out.bytes += entries[best].bytes;
            entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(best));
            ++out.evicted;
            refresh();
        }
        st.evictions += out.evicted;
        return out;
    }

    InsertResult insert(const Owner & owner, const std::vector<int32_t> & tokens,
                        const InsertFlags & flags) {
        InsertResult r;
        std::string why;
        if (!validate_owner(owner, why)) {
            r.status = Status::Red;
            r.reason = why;
            ++st.insert_rejects;
            ++st.invalid;
            return r;
        }
        if (tokens.empty()) {
            r.status = Status::NoData;
            r.reason = "NODATA:empty-prompt";
            ++st.insert_rejects;
            return r;
        }
        if (tokens.size() > kMaxPromptTokens) {
            r.status = Status::Red;
            r.reason = "RED:oversize";
            ++st.insert_rejects;
            return r;
        }
        if (cfg.entry_capacity == 0) {
            r.status = Status::Red;
            r.reason = "RED:entry-capacity";
            ++st.insert_rejects;
            return r;
        }
        const uint64_t need =
            kEntryOverheadBytes + static_cast<uint64_t>(tokens.size()) * cfg.bytes_per_token;
        if (need > cfg.byte_budget) {
            r.status = Status::Red;
            r.reason = "RED:byte-budget";
            ++st.insert_rejects;
            return r;
        }

        const auto digest = chunk_digest(tokens);
        for (auto & e : entries) {
            if (e.digest == digest && e.tenant == owner.tenant && e.rights == owner.rights &&
                e.session == owner.session) {
                e.last_used = ++tick;
                r.status = Status::Hit;
                r.reason = "OK:deduped";
                r.entry_id = e.id;
                ++st.dedup_inserts;
                return r;
            }
        }

        const EvictOutcome ev =
            evict_down(cfg.byte_budget - need, cfg.entry_capacity - 1, EvictionPolicy::Lru);
        if (ev.blocked) {
            r.status = Status::Red;
            r.reason = "RED:overbudget";
            ++st.insert_rejects;
            return r;
        }

        Entry e;
        e.id = next_id++;
        e.tenant = owner.tenant;
        e.rights = owner.rights;
        e.session = owner.session;
        e.tokens = tokens;
        e.digest = digest;
        e.minhash = minhash_signature(tokens);
        e.simhash = simhash64(tokens);
        e.bytes = need;
        e.pinned = flags.pinned;
        e.evidence = flags.evidence;
        e.priority = flags.priority;
        e.last_used = ++tick;
        e.seal = entry_seal(e);
        entries.push_back(std::move(e));
        refresh();
        ++st.inserts;
        r.status = Status::Hit;
        r.reason = "OK:stored";
        r.entry_id = entries.back().id;
        return r;
    }

    LookupResult lookup(const Owner & owner, const std::vector<int32_t> & tokens,
                        bool allow_fuzzy) {
        LookupResult r;
        std::string why;
        if (!validate_owner(owner, why)) {
            r.status = Status::Red;
            r.reason = why;
            ++st.lookups;
            ++st.invalid;
            return r;
        }
        if (tokens.empty()) {
            r.status = Status::NoData;
            r.reason = "NODATA:empty-prompt";
            ++st.lookups;
            return r;
        }
        if (tokens.size() > kMaxPromptTokens) {
            r.status = Status::Red;
            r.reason = "RED:oversize";
            ++st.lookups;
            return r;
        }
        ++st.lookups;
        const uint64_t now = ++tick;
        const auto requested = chunk_digest(tokens);
        const auto requested_minhash = minhash_signature(tokens);

        bool same_tenant_seen = false;
        bool rights_blocked = false;
        bool other_tenant = false;
        bool other_session = false;

        for (auto & e : entries) {
            if (e.digest != requested) continue;
            if (e.tenant != owner.tenant) {
                other_tenant = true;
                continue;
            }
            if (cfg.session_scope == SessionScope::SameSession && e.session != owner.session) {
                other_session = true;
                continue;
            }
            same_tenant_seen = true;
            if (!rights_readable(e.rights, owner.rights)) {
                rights_blocked = true;
                continue;
            }
            if (e.seal != entry_seal(e)) {
                r.status = Status::Red;
                r.reason = "RED:tamper";
                ++st.tamper;
                return r;
            }
            const auto stored_computed = chunk_digest(e.tokens);
            const bool content_equal = e.tokens == tokens;
            const VerifyClass vc = classify_chunk_verify(e.digest, stored_computed, requested,
                                                         content_equal);
            if (vc == VerifyClass::Tamper) {
                r.status = Status::Red;
                r.reason = "RED:tamper";
                ++st.tamper;
                return r;
            }
            if (vc == VerifyClass::Collision) {
                r.status = Status::Red;
                r.reason = "RED:hash-collision";
                ++st.collisions;
                return r;
            }
            if (vc == VerifyClass::Match) {
                ++e.hits;
                e.last_used = now;
                r.status = Status::Hit;
                r.reason = "OK:exact-hit";
                r.entry_id = e.id;
                r.matched_tokens = static_cast<uint32_t>(tokens.size());
                r.reusable_bytes =
                    static_cast<uint64_t>(tokens.size()) * cfg.bytes_per_token;
                r.exact = true;
                r.verified = true;
                r.similarity = 1.0;
                ++st.exact_hits;
                st.reusable_bytes += r.reusable_bytes;
                return r;
            }
            // Equal keys with inconsistent stored bytes are never served.
            r.status = Status::Red;
            r.reason = "RED:tamper";
            ++st.tamper;
            return r;
        }

        if (same_tenant_seen && rights_blocked) {
            r.status = Status::Red;
            r.reason = "RED:rights-denied";
            ++st.rights_denied;
            return r;
        }
        if (other_session) {
            r.status = Status::Red;
            r.reason = "RED:cross-session";
            ++st.cross_session;
            return r;
        }
        if (other_tenant) {
            r.status = Status::Red;
            r.reason = "RED:cross-tenant";
            ++st.cross_tenant;
            return r;
        }

        if (!allow_fuzzy) {
            r.status = Status::Miss;
            r.reason = "MISS:no-entry";
            ++st.misses;
            return r;
        }

        Entry * best = nullptr;
        Entry * second = nullptr;
        double best_sim = -1.0;
        double second_sim = -1.0;
        for (auto & e : entries) {
            if (e.tenant != owner.tenant) continue;
            if (cfg.session_scope == SessionScope::SameSession && e.session != owner.session) {
                continue;
            }
            if (!rights_readable(e.rights, owner.rights)) continue;
            const double sim = minhash_jaccard(requested_minhash, e.minhash);
            if (sim > best_sim) {
                second_sim = best_sim;
                second = best;
                best_sim = sim;
                best = &e;
            } else if (sim > second_sim) {
                second_sim = sim;
                second = &e;
            }
        }
        if (best == nullptr) {
            r.status = Status::Miss;
            r.reason = "MISS:no-entry";
            ++st.misses;
            return r;
        }
        r.similarity = best_sim;
        r.margin = (second != nullptr) ? (best_sim - second_sim) : 1.0;
        if (best_sim < cfg.similarity_threshold) {
            r.status = Status::Miss;
            r.reason = "MISS:below-threshold";
            ++st.misses;
            ++st.below_threshold;
            return r;
        }
        if (second != nullptr && r.margin < cfg.similarity_margin) {
            r.status = Status::Miss;
            r.reason = "MISS:ambiguous-margin";
            ++st.misses;
            ++st.ambiguous;
            return r;
        }

        // Candidate nominated. Never reuse before exact verification.
        r.nominated = true;
        if (best->seal != entry_seal(*best) || chunk_digest(best->tokens) != best->digest) {
            r.status = Status::Red;
            r.reason = "RED:tamper";
            ++st.tamper;
            return r;
        }
        const uint32_t common = verified_common_prefix(tokens, best->tokens);
        const bool full = tokens.size() == best->tokens.size() && common == tokens.size();
        if ((best->pinned || best->evidence) && !full) {
            r.status = Status::Miss;
            r.reason = "MISS:protected-chunk";
            r.would_misreuse_unverified = true;
            ++st.misses;
            ++st.protected_rejects;
            ++st.fuzzy_would_misreuse;
            return r;
        }
        if (full) {
            ++best->hits;
            best->last_used = now;
            r.status = Status::Hit;
            r.reason = "OK:fuzzy-exact";
            r.entry_id = best->id;
            r.matched_tokens = static_cast<uint32_t>(tokens.size());
            r.reusable_bytes = static_cast<uint64_t>(tokens.size()) * cfg.bytes_per_token;
            r.exact = true;
            r.verified = true;
            ++st.fuzzy_hits;
            st.reusable_bytes += r.reusable_bytes;
            return r;
        }

        // Similarity nominated a block whose content differs: whole-block reuse
        // would be a false reuse. Only the verified common prefix is safe.
        r.would_misreuse_unverified = true;
        ++st.fuzzy_would_misreuse;
        if (cfg.allow_partial_prefix_reuse && common > 0) {
            ++best->hits;
            best->last_used = now;
            r.status = Status::Hit;
            r.reason = "OK:fuzzy-prefix-hit";
            r.entry_id = best->id;
            r.matched_tokens = common;
            r.reusable_bytes = static_cast<uint64_t>(common) * cfg.bytes_per_token;
            r.verified = true;
            ++st.fuzzy_hits;
            ++st.prefix_hits;
            st.reusable_bytes += r.reusable_bytes;
            return r;
        }
        r.status = Status::Miss;
        r.reason = "MISS:unverified-mismatch";
        ++st.misses;
        return r;
    }

    PromptReuse reuse_prompt(const Owner & owner, const std::vector<int32_t> & tokens,
                             bool insert_after) {
        PromptReuse r;
        const ChunkingResult cr = content_defined_chunks(tokens, cfg.chunking);
        if (!cr.ok()) {
            r.status = cr.status;
            r.reason = cr.reason;
            return r;
        }
        bool context_intact = true;
        for (const auto & ch : cr.chunks) {
            ++r.chunks;
            if (context_intact) {
                const LookupResult lr = lookup(owner, ch.tokens, true);
                r.per_chunk.push_back(lr);
                if (lr.ok()) {
                    r.reused_tokens += lr.matched_tokens;
                    r.reusable_bytes += lr.reusable_bytes;
                    if (lr.matched_tokens == ch.tokens.size()) {
                        ++r.reused_chunks;
                    } else {
                        ++r.prefix_reused_chunks;
                        context_intact = false;
                    }
                } else {
                    context_intact = false;
                }
            }
            if (insert_after) insert(owner, ch.tokens, {});
        }
        r.status = r.reused_tokens > 0 ? Status::Hit : Status::Miss;
        r.reason = r.reused_tokens > 0 ? "OK:prompt-reuse" : "MISS:no-prefix-reuse";
        return r;
    }

    OpResult set_pinned(uint64_t id, bool pinned) {
        Entry * e = find_id(id);
        if (e == nullptr) return {Status::NoData, "NODATA:not-found"};
        e->pinned = pinned;
        e->seal = entry_seal(*e);
        return {Status::Hit, pinned ? "OK:pinned" : "OK:unpinned"};
    }

    EntryView entry_view(uint64_t id) const {
        EntryView v;
        const Entry * e = find_id(id);
        if (e == nullptr) return v;
        v.found = true;
        v.id = e->id;
        v.tenant = e->tenant;
        v.rights = e->rights;
        v.session = e->session;
        v.tokens = static_cast<uint32_t>(e->tokens.size());
        v.bytes = e->bytes;
        v.pinned = e->pinned;
        v.evidence = e->evidence;
        v.priority = e->priority;
        v.hits = e->hits;
        v.last_used = e->last_used;
        v.digest_hex = hex_digest(e->digest.data());
        v.seal_hex = e->seal;
        return v;
    }

    EvictResult evict_to(uint64_t target_bytes, uint32_t target_entries,
                         EvictionPolicy policy) {
        EvictResult r;
        const EvictOutcome out = evict_down(target_bytes, target_entries, policy);
        r.evicted = out.evicted;
        r.bytes_freed = out.bytes;
        if (out.blocked) {
            r.status = Status::Red;
            r.reason = "RED:overbudget";
        } else {
            r.status = Status::Hit;
            r.reason = out.evicted > 0 ? "OK:evicted" : "OK:nothing-to-evict";
        }
        return r;
    }

    OpResult inject_entry_mutation(uint64_t id, EntryMutation mutation) {
        if (!cfg.allow_fault_injection) {
            return {Status::Red, "RED:fault-injection-disabled"};
        }
        Entry * e = find_id(id);
        if (e == nullptr) return {Status::NoData, "NODATA:not-found"};
        switch (mutation) {
            case EntryMutation::FlipFirstToken:
                if (!e->tokens.empty()) e->tokens[0] ^= 1;
                break;
            case EntryMutation::TruncateContent:
                if (!e->tokens.empty()) e->tokens.pop_back();
                break;
            case EntryMutation::RewriteRights:
                e->rights = "public";
                break;
        }
        return {Status::Hit, "OK:mutated"};
    }

    OpResult inject_digest_rewrite(uint64_t id, const std::vector<int32_t> & tokens) {
        if (!cfg.allow_fault_injection) {
            return {Status::Red, "RED:fault-injection-disabled"};
        }
        Entry * e = find_id(id);
        if (e == nullptr) return {Status::NoData, "NODATA:not-found"};
        e->digest = chunk_digest(tokens);
        e->seal = entry_seal(*e);
        return {Status::Hit, "OK:digest-rewritten"};
    }

    std::string canonical_state() const {
        std::map<std::string, std::string> kv;
        kv["capacity"] = std::to_string(cfg.entry_capacity);
        kv["byte-budget"] = std::to_string(cfg.byte_budget);
        kv["bytes-per-token"] = std::to_string(cfg.bytes_per_token);
        kv["threshold-milli"] =
            std::to_string(static_cast<long long>(cfg.similarity_threshold * 1000.0 + 0.5));
        kv["margin-milli"] =
            std::to_string(static_cast<long long>(cfg.similarity_margin * 1000.0 + 0.5));
        kv["partial-prefix"] = std::string(cfg.allow_partial_prefix_reuse ? "1" : "0");
        kv["session-scope"] = cfg.session_scope == SessionScope::SameSession ? "same" : "tenant";
        kv["chunk-min"] = std::to_string(cfg.chunking.min_tokens);
        kv["chunk-avg"] = std::to_string(cfg.chunking.avg_tokens);
        kv["chunk-max"] = std::to_string(cfg.chunking.max_tokens);
        kv["entries"] = std::to_string(st.entries);
        kv["live-bytes"] = std::to_string(st.live_bytes);

        const auto stat = [&kv](const char * name, uint64_t v) {
            kv[std::string("stat.") + name] = std::to_string(v);
        };
        stat("inserts", st.inserts);
        stat("dedup-inserts", st.dedup_inserts);
        stat("insert-rejects", st.insert_rejects);
        stat("evictions", st.evictions);
        stat("lookups", st.lookups);
        stat("exact-hits", st.exact_hits);
        stat("fuzzy-hits", st.fuzzy_hits);
        stat("prefix-hits", st.prefix_hits);
        stat("misses", st.misses);
        stat("below-threshold", st.below_threshold);
        stat("ambiguous", st.ambiguous);
        stat("cross-tenant", st.cross_tenant);
        stat("cross-session", st.cross_session);
        stat("rights-denied", st.rights_denied);
        stat("protected-rejects", st.protected_rejects);
        stat("tamper", st.tamper);
        stat("collisions", st.collisions);
        stat("invalid", st.invalid);
        stat("fuzzy-candidates", st.fuzzy_candidates);
        stat("fuzzy-would-misreuse", st.fuzzy_would_misreuse);
        stat("reusable-bytes", st.reusable_bytes);

        for (const auto & e : entries) {
            std::string v;
            v += "tenant=" + hex_encode(e.tenant);
            v += ",rights=" + hex_encode(e.rights);
            v += ",session=" + std::to_string(e.session);
            v += ",tokens=" + std::to_string(e.tokens.size());
            v += ",bytes=" + std::to_string(e.bytes);
            v += ",pinned=" + std::string(e.pinned ? "1" : "0");
            v += ",evidence=" + std::string(e.evidence ? "1" : "0");
            v += ",priority=" + std::to_string(e.priority);
            v += ",hits=" + std::to_string(e.hits);
            v += ",last-used=" + std::to_string(e.last_used);
            v += ",digest=" + hex_digest(e.digest.data());
            v += ",minhash=" + minhash_hex(e.minhash);
            v += ",simhash=" + hex_u64(e.simhash);
            v += ",seal=" + e.seal;
            kv["entry." + pad_id(e.id)] = v;
        }

        std::string out = "FP-CACHE-1";
        for (const auto & kvp : kv) {
            out += "\n" + kvp.first + "=" + kvp.second;
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// FuzzyPrefixCache public surface
// -----------------------------------------------------------------------------

FuzzyPrefixCache::FuzzyPrefixCache(const CacheConfig & cfg) : impl_(new Impl(cfg)) {}
FuzzyPrefixCache::~FuzzyPrefixCache() = default;
FuzzyPrefixCache::FuzzyPrefixCache(FuzzyPrefixCache &&) noexcept = default;
FuzzyPrefixCache & FuzzyPrefixCache::operator=(FuzzyPrefixCache &&) noexcept = default;

InsertResult FuzzyPrefixCache::insert(const Owner & owner, const std::vector<int32_t> & tokens,
                                      const InsertFlags & flags) {
    return impl_->insert(owner, tokens, flags);
}

LookupResult FuzzyPrefixCache::lookup(const Owner & owner, const std::vector<int32_t> & tokens,
                                      bool allow_fuzzy) {
    return impl_->lookup(owner, tokens, allow_fuzzy);
}

PromptReuse FuzzyPrefixCache::reuse_prompt(const Owner & owner,
                                           const std::vector<int32_t> & tokens,
                                           bool insert_after) {
    return impl_->reuse_prompt(owner, tokens, insert_after);
}

bool FuzzyPrefixCache::contains(uint64_t entry_id) const {
    return impl_->find_id(entry_id) != nullptr;
}

EntryView FuzzyPrefixCache::entry_view(uint64_t entry_id) const {
    return impl_->entry_view(entry_id);
}

OpResult FuzzyPrefixCache::set_pinned(uint64_t entry_id, bool pinned) {
    return impl_->set_pinned(entry_id, pinned);
}

EvictResult FuzzyPrefixCache::evict_to(uint64_t target_bytes, uint32_t target_entries,
                                       EvictionPolicy policy) {
    return impl_->evict_to(target_bytes, target_entries, policy);
}

EvictResult FuzzyPrefixCache::evict_all_unpinned() {
    return impl_->evict_to(0, 0, EvictionPolicy::Lru);
}

OpResult FuzzyPrefixCache::inject_entry_mutation(uint64_t entry_id, EntryMutation mutation) {
    return impl_->inject_entry_mutation(entry_id, mutation);
}

OpResult FuzzyPrefixCache::inject_digest_rewrite(uint64_t entry_id,
                                                 const std::vector<int32_t> & tokens) {
    return impl_->inject_digest_rewrite(entry_id, tokens);
}

Stats FuzzyPrefixCache::stats() const {
    return impl_->st;
}

std::string FuzzyPrefixCache::canonical_state() const {
    return impl_->canonical_state();
}

std::string FuzzyPrefixCache::canonical_digest() const {
    return sha256_hex(impl_->canonical_state());
}

const CacheConfig & FuzzyPrefixCache::config() const {
    return impl_->cfg;
}

// -----------------------------------------------------------------------------
// Synthetic trace controls
// -----------------------------------------------------------------------------

BenchResult run_synthetic_trace(const std::vector<TracePrompt> & trace, ReuseMode mode,
                                const CacheConfig & cfg) {
    BenchResult r;
    r.mode = mode;
    FuzzyPrefixCache cache(cfg);

    struct PromptEntry {
        std::string digest;
        uint64_t last_used = 0;
    };
    std::vector<PromptEntry> prompt_cache;
    uint64_t tick = 0;

    for (const auto & p : trace) {
        ++r.prompts;
        r.total_tokens += p.tokens.size();
        switch (mode) {
            case ReuseMode::NoReuse:
                break; // every token is prefilled
            case ReuseMode::LruPrompt: {
                const std::string d = chunk_digest_hex(p.tokens);
                bool hit = false;
                for (auto & pe : prompt_cache) {
                    if (pe.digest == d) {
                        pe.last_used = ++tick;
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    r.reused_tokens += p.tokens.size();
                    ++r.prompt_cache_hits;
                } else {
                    if (prompt_cache.size() >= static_cast<size_t>(cfg.entry_capacity) &&
                        !prompt_cache.empty()) {
                        size_t victim = 0;
                        for (size_t i = 1; i < prompt_cache.size(); ++i) {
                            if (prompt_cache[i].last_used < prompt_cache[victim].last_used) {
                                victim = i;
                            }
                        }
                        prompt_cache.erase(prompt_cache.begin() +
                                           static_cast<std::ptrdiff_t>(victim));
                    }
                    prompt_cache.push_back({d, ++tick});
                }
                break;
            }
            case ReuseMode::ExactChunk:
            case ReuseMode::FuzzyChunk: {
                const bool fuzzy = mode == ReuseMode::FuzzyChunk;
                const ChunkingResult cr = content_defined_chunks(p.tokens, cfg.chunking);
                if (!cr.ok()) break;
                bool context_intact = true;
                for (const auto & ch : cr.chunks) {
                    if (context_intact) {
                        const LookupResult lr = cache.lookup(p.owner, ch.tokens, fuzzy);
                        if (lr.nominated) {
                            ++r.fuzzy_candidates;
                            if (lr.exact) {
                                ++r.fuzzy_full_matches;
                            } else if (lr.would_misreuse_unverified) {
                                ++r.fuzzy_would_misreuse;
                            }
                        }
                        if (lr.ok()) {
                            r.reused_tokens += lr.matched_tokens;
                            if (lr.matched_tokens < ch.tokens.size()) context_intact = false;
                        } else {
                            context_intact = false;
                        }
                    }
                    cache.insert(p.owner, ch.tokens, {});
                }
                break;
            }
        }
    }

    r.prefill_tokens = r.total_tokens - r.reused_tokens;
    r.reusable_bytes = r.reused_tokens * cfg.bytes_per_token;
    r.savings_ratio = r.total_tokens != 0
                          ? static_cast<double>(r.reused_tokens) /
                                static_cast<double>(r.total_tokens)
                          : 0.0;
    r.false_reuse_rate = r.fuzzy_candidates != 0
                             ? static_cast<double>(r.fuzzy_would_misreuse) /
                                   static_cast<double>(r.fuzzy_candidates)
                             : 0.0;
    r.cache_stats = cache.stats();
    return r;
}

} // namespace fuzzy_prefix
} // namespace cyber_llama
