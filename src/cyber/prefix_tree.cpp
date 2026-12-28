// Deterministic prompt / KV prefix tree (radix block cache), clean-room C++17.
//
// See include/cyber_llama/prefix_tree.hpp for the contract. This translation
// unit contains a self-contained SHA-256 (FIPS 180-4), the chunk/owner hashing
// helpers, the radix tree with per-node session references, bounded LRU/priority
// eviction and a canonical state digest. Classical CPU code only.

#include "cyber_llama/prefix_tree.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace cyber_llama {
namespace prefix {

namespace {

// -----------------------------------------------------------------------------
// Little-endian helpers
// -----------------------------------------------------------------------------

void write_u32_le(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

std::string hex_u64(uint64_t v) {
    static const char * kHex = "0123456789abcdef";
    std::string         s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[static_cast<size_t>(i)] = kHex[v & 0xFu];
        v >>= 4;
    }
    return s;
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained streaming implementation
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

class Sha256 {
  public:
    Sha256() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        total_ += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == sizeof(buf_)) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    ChunkDigest final() {
        const uint64_t bit_len = total_ * 8u;
        uint8_t        tail[72];
        size_t         tail_len = 0;
        tail[tail_len++]        = 0x80u;
        const size_t after      = buf_len_ + 1u;
        const size_t rem        = after % 64u;
        const size_t zeros      = (rem <= 56u) ? (56u - rem) : (120u - rem);
        std::memset(tail + tail_len, 0, zeros);
        tail_len += zeros;
        for (int i = 0; i < 8; ++i) {
            tail[tail_len++] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        }
        update(tail, tail_len);

        ChunkDigest out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(4 * i + 0)] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(4 * i + 1)] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(4 * i + 2)] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[static_cast<size_t>(4 * i + 3)] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

  private:
    void compress(const uint8_t * block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24) | (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) | (static_cast<uint32_t>(block[4 * i + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0];
        uint32_t b = h_[1];
        uint32_t c = h_[2];
        uint32_t d = h_[3];
        uint32_t e = h_[4];
        uint32_t f = h_[5];
        uint32_t g = h_[6];
        uint32_t h = h_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1  = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch  = (e & f) ^ (~e & g);
            const uint32_t t1  = h + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0  = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = s0 + maj;
            h                  = g;
            g                  = f;
            f                  = e;
            e                  = d + t1;
            d                  = c;
            c                  = b;
            b                  = a;
            a                  = t1 + t2;
        }

        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8];
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
    uint64_t total_   = 0;
};

}  // namespace

// -----------------------------------------------------------------------------
// Hashing and classification
// -----------------------------------------------------------------------------

std::string prefix_digest_hex(const ChunkDigest & digest) {
    static const char * kHex = "0123456789abcdef";
    std::string         s(digest.size() * 2u, '0');
    for (size_t i = 0; i < digest.size(); ++i) {
        s[2 * i]     = kHex[(digest[i] >> 4) & 0xFu];
        s[2 * i + 1] = kHex[digest[i] & 0xFu];
    }
    return s;
}

ChunkDigest prefix_sha256(const uint8_t * data, size_t len) {
    Sha256 sha;
    if (data != nullptr && len > 0) {
        sha.update(data, len);
    }
    return sha.final();
}

std::string prefix_sha256_hex(const uint8_t * data, size_t len) {
    return prefix_digest_hex(prefix_sha256(data, len));
}

ChunkDigest prefix_chunk_digest(const int32_t * tokens, size_t n_tokens) {
    if (tokens == nullptr && n_tokens != 0) {
        return ChunkDigest{};
    }
    Sha256            sha;
    static const char kTag[] = "cyber-llama.prefix.chunk.v1";
    sha.update(reinterpret_cast<const uint8_t *>(kTag), sizeof(kTag) - 1u);

    uint8_t len_buf[4];
    write_u32_le(len_buf, static_cast<uint32_t>(n_tokens));
    sha.update(len_buf, sizeof(len_buf));

    uint8_t tok_buf[4];
    for (size_t i = 0; i < n_tokens; ++i) {
        write_u32_le(tok_buf, static_cast<uint32_t>(tokens[i]));
        sha.update(tok_buf, sizeof(tok_buf));
    }
    return sha.final();
}

std::string prefix_chunk_hash_hex(const int32_t * tokens, size_t n_tokens) {
    return prefix_digest_hex(prefix_chunk_digest(tokens, n_tokens));
}

PrefixVerify prefix_classify_chunk(const ChunkDigest & recorded_key,
                                   const ChunkDigest & stored_computed,
                                   const ChunkDigest & requested_computed,
                                   bool                stored_tokens_equal) noexcept {
    if (recorded_key != requested_computed) {
        // The index key does not identify what the caller asked for.
        return PrefixVerify::DigestMismatch;
    }
    if (!stored_tokens_equal) {
        if (stored_computed == requested_computed) {
            // Same digest, different bytes: a genuine hash collision.
            return PrefixVerify::Collision;
        }
        return PrefixVerify::TokenMismatch;
    }
    if (stored_computed != recorded_key) {
        // The stored bytes do not match their own recorded digest.
        return PrefixVerify::DigestMismatch;
    }
    return PrefixVerify::Match;
}

const char * prefix_verify_reason(PrefixVerify verify) noexcept {
    switch (verify) {
        case PrefixVerify::Match:
            return "match";
        case PrefixVerify::TokenMismatch:
            return "token-mismatch";
        case PrefixVerify::DigestMismatch:
            return "digest-mismatch";
        case PrefixVerify::Collision:
            return "hash-collision";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------

const char * prefix_code_reason(PrefixCode code) noexcept {
    switch (code) {
        case PrefixCode::Ok:
            return "OK";
        case PrefixCode::NotFound:
            return "NODATA:not-found";
        case PrefixCode::EmptyPrefix:
            return "NODATA:empty-prefix";
        case PrefixCode::SessionClosed:
            return "NODATA:session-closed";
        case PrefixCode::SessionCancelled:
            return "NODATA:session-cancelled";
        case PrefixCode::InvalidArgument:
            return "RED:invalid-argument";
        case PrefixCode::InvalidOwner:
            return "RED:invalid-owner";
        case PrefixCode::DuplicateSession:
            return "RED:duplicate-session";
        case PrefixCode::SessionCapacity:
            return "RED:session-capacity";
        case PrefixCode::QuotaExceeded:
            return "RED:quota-exceeded";
        case PrefixCode::NodeBudget:
            return "RED:node-budget";
        case PrefixCode::ByteBudget:
            return "RED:byte-budget";
        case PrefixCode::MaxDepth:
            return "RED:max-depth";
        case PrefixCode::Oversize:
            return "RED:oversize";
        case PrefixCode::HashCollision:
            return "RED:hash-collision";
        case PrefixCode::Tamper:
            return "RED:tamper";
        case PrefixCode::CrossSessionLeak:
            return "RED:cross-session-leak";
        case PrefixCode::NotEvictable:
            return "RED:not-evictable";
        case PrefixCode::FaultInjectionDisabled:
            return "RED:fault-injection-disabled";
    }
    return "RED:unknown";
}

bool prefix_code_ok(PrefixCode code) noexcept {
    return code == PrefixCode::Ok;
}

PrefixOutcome prefix_outcome(PrefixCode code) {
    PrefixOutcome out;
    out.code   = code;
    out.reason = prefix_code_reason(code);
    return out;
}

// -----------------------------------------------------------------------------
// OwnerKey
// -----------------------------------------------------------------------------

namespace {

bool owner_component_valid(const std::string & s) {
    return !s.empty() && s.size() <= kPrefixOwnerComponentMax && s.find('/') == std::string::npos;
}

}  // namespace

std::string OwnerKey::canonical() const {
    return tenant + "/" + session;
}

bool OwnerKey::valid() const {
    return owner_component_valid(tenant) && owner_component_valid(session);
}

bool OwnerKey::operator==(const OwnerKey & other) const {
    return tenant == other.tenant && session == other.session;
}

bool OwnerKey::operator<(const OwnerKey & other) const {
    return std::tie(tenant, session) < std::tie(other.tenant, other.session);
}

// -----------------------------------------------------------------------------
// Configuration validation
// -----------------------------------------------------------------------------

PrefixOutcome prefix_tree_config_valid(const TreeConfig & config) {
    if (config.chunk_tokens == 0 || config.chunk_tokens > kPrefixMaxChunkTokens) {
        return prefix_outcome(PrefixCode::InvalidArgument);
    }
    if (config.max_bytes == 0 || config.max_nodes == 0 || config.max_depth == 0 || config.max_sessions == 0) {
        return prefix_outcome(PrefixCode::InvalidArgument);
    }
    return prefix_outcome(PrefixCode::Ok);
}

// -----------------------------------------------------------------------------
// Tree implementation
// -----------------------------------------------------------------------------

struct PromptPrefixTree::Impl {
    struct Node {
        uint64_t                        id     = 0;
        uint64_t                        parent = 0;
        uint32_t                        depth  = 0;
        ChunkDigest                     key{};
        std::vector<int32_t>            tokens;
        std::set<uint64_t>              refs;  // sessions that may see this node
        uint64_t                        owner_session = 0;
        bool                            pinned        = false;
        uint32_t                        priority      = 0;
        uint64_t                        last_used     = 0;
        uint64_t                        hits          = 0;
        std::map<std::string, uint64_t> children;
    };

    struct Session {
        uint64_t              id = 0;
        OwnerKey              owner;
        std::string           token;
        uint64_t              quota_bytes = 0;
        uint64_t              generation  = 0;
        uint64_t              forked_from = 0;
        std::vector<uint64_t> path;
        bool                  open      = false;
        bool                  cancelled = false;
    };

    // One chunk of a request, resolved against the radix tree.
    struct ChunkRef {
        ChunkDigest key{};
        std::string hex;
        size_t      offset = 0;
        size_t      length = 0;
    };

    explicit Impl(const TreeConfig & cfg) : config(cfg) {
        Node root;
        root.id     = 0;
        root.parent = 0;
        root.depth  = 0;
        nodes.emplace(0, std::move(root));
    }

    TreeConfig                  config;
    std::map<uint64_t, Node>    nodes;
    std::map<uint64_t, Session> sessions;
    uint64_t                    next_node_id    = 1;
    uint64_t                    next_session_id = 1;
    uint64_t                    tick            = 0;
    uint64_t                    live_bytes      = 0;
    TreeStats                   stats;

    // --- basic accessors -----------------------------------------------------

    uint64_t live_nodes() const { return nodes.empty() ? 0u : static_cast<uint64_t>(nodes.size() - 1u); }

    Node * node(uint64_t id) {
        auto it = nodes.find(id);
        return it == nodes.end() ? nullptr : &it->second;
    }

    const Node * node(uint64_t id) const {
        auto it = nodes.find(id);
        return it == nodes.end() ? nullptr : &it->second;
    }

    Session * session(uint64_t id) {
        auto it = sessions.find(id);
        return it == sessions.end() ? nullptr : &it->second;
    }

    const Session * session(uint64_t id) const {
        auto it = sessions.find(id);
        return it == sessions.end() ? nullptr : &it->second;
    }

    static uint64_t bytes_for_tokens(size_t n_tokens) {
        return kPrefixNodeOverheadBytes + 4ull * static_cast<uint64_t>(n_tokens);
    }

    static uint64_t node_bytes(const Node & n) { return bytes_for_tokens(n.tokens.size()); }

    uint64_t open_session_count() const {
        uint64_t n = 0;
        for (const auto & kv : sessions) {
            if (kv.second.open) {
                ++n;
            }
        }
        return n;
    }

    bool owner_open(const OwnerKey & owner) const {
        for (const auto & kv : sessions) {
            if (kv.second.open && kv.second.owner == owner) {
                return true;
            }
        }
        return false;
    }

    std::string token_for(const OwnerKey & owner) const {
        std::vector<uint8_t> buf;
        const std::string    canonical = owner.canonical();
        buf.reserve(8u + canonical.size());
        for (int i = 0; i < 8; ++i) {
            buf.push_back(static_cast<uint8_t>((config.ownership_salt >> (8 * i)) & 0xFFu));
        }
        buf.insert(buf.end(), canonical.begin(), canonical.end());
        return prefix_digest_hex(prefix_sha256(buf.data(), buf.size()));
    }

    PrefixOutcome check_session(uint64_t id, Session ** out) {
        Session * s = session(id);
        if (s == nullptr) {
            return prefix_outcome(PrefixCode::NotFound);
        }
        if (s->cancelled) {
            return prefix_outcome(PrefixCode::SessionCancelled);
        }
        if (!s->open) {
            return prefix_outcome(PrefixCode::SessionClosed);
        }
        if (out != nullptr) {
            *out = s;
        }
        return prefix_outcome(PrefixCode::Ok);
    }

    PrefixOutcome check_session(uint64_t id, const Session ** out) const {
        const Session * s = session(id);
        if (s == nullptr) {
            return prefix_outcome(PrefixCode::NotFound);
        }
        if (s->cancelled) {
            return prefix_outcome(PrefixCode::SessionCancelled);
        }
        if (!s->open) {
            return prefix_outcome(PrefixCode::SessionClosed);
        }
        if (out != nullptr) {
            *out = s;
        }
        return prefix_outcome(PrefixCode::Ok);
    }

    // --- chunking ------------------------------------------------------------

    std::vector<ChunkRef> chunkify(const int32_t * tokens, size_t n_tokens) const {
        std::vector<ChunkRef> out;
        const size_t          chunk = static_cast<size_t>(config.chunk_tokens);
        for (size_t off = 0; off < n_tokens; off += chunk) {
            const size_t len = std::min(chunk, n_tokens - off);
            ChunkRef     c;
            c.offset = off;
            c.length = len;
            c.key    = prefix_chunk_digest(tokens + off, len);
            c.hex    = prefix_digest_hex(c.key);
            out.push_back(std::move(c));
        }
        return out;
    }

    // --- integrity -----------------------------------------------------------

    PrefixOutcome verify_node(const Node & nd, const ChunkRef & c, const int32_t * tokens) {
        const ChunkDigest stored =
            prefix_chunk_digest(nd.tokens.empty() ? nullptr : nd.tokens.data(), nd.tokens.size());
        const bool equal =
            nd.tokens.size() == c.length &&
            (c.length == 0 || std::memcmp(nd.tokens.data(), tokens + c.offset, c.length * sizeof(int32_t)) == 0);
        const PrefixVerify v = prefix_classify_chunk(nd.key, stored, c.key, equal);
        switch (v) {
            case PrefixVerify::Match:
                return prefix_outcome(PrefixCode::Ok);
            case PrefixVerify::Collision:
                ++stats.collisions;
                return prefix_outcome(PrefixCode::HashCollision);
            case PrefixVerify::DigestMismatch:
            case PrefixVerify::TokenMismatch:
                ++stats.tamper_events;
                return prefix_outcome(PrefixCode::Tamper);
        }
        ++stats.tamper_events;
        return prefix_outcome(PrefixCode::Tamper);
    }

    // --- path helpers --------------------------------------------------------

    uint64_t path_tokens(const std::vector<uint64_t> & path) const {
        uint64_t n = 0;
        for (uint64_t id : path) {
            const Node * nd = node(id);
            if (nd != nullptr) {
                n += static_cast<uint64_t>(nd->tokens.size());
            }
        }
        return n;
    }

    uint64_t path_bytes(const std::vector<uint64_t> & path) const {
        uint64_t n = 0;
        for (uint64_t id : path) {
            const Node * nd = node(id);
            if (nd != nullptr) {
                n += node_bytes(*nd);
            }
        }
        return n;
    }

    std::string path_hash(const std::vector<uint64_t> & path) const {
        Sha256            sha;
        static const char kTag[] = "cyber-llama.prefix.path.v1";
        sha.update(reinterpret_cast<const uint8_t *>(kTag), sizeof(kTag) - 1u);
        for (uint64_t id : path) {
            const Node * nd = node(id);
            if (nd != nullptr) {
                sha.update(nd->key.data(), nd->key.size());
            }
        }
        return prefix_digest_hex(sha.final());
    }

    uint64_t charged(const Session & s) const {
        uint64_t sum = 0;
        for (uint64_t id : s.path) {
            const Node * nd = node(id);
            if (nd == nullptr) {
                continue;
            }
            if (nd->owner_session == s.id || config.charge_inherited_prefix) {
                sum += node_bytes(*nd);
            }
        }
        return sum;
    }

    void release_path(Session & s) {
        for (uint64_t id : s.path) {
            Node * nd = node(id);
            if (nd != nullptr) {
                nd->refs.erase(s.id);
            }
        }
        s.path.clear();
    }

    // --- eviction ------------------------------------------------------------

    static bool better_victim(const Node & a, const Node & b, EvictionPolicy policy) {
        if (policy == EvictionPolicy::Priority && a.priority != b.priority) {
            return a.priority < b.priority;
        }
        if (a.last_used != b.last_used) {
            return a.last_used < b.last_used;
        }
        return a.id < b.id;
    }

    uint64_t pick_victim(EvictionPolicy policy, const std::set<uint64_t> & exclude) const {
        const Node * best = nullptr;
        for (const auto & kv : nodes) {
            const Node & nd = kv.second;
            if (nd.id == 0 || nd.pinned || !nd.refs.empty() || !nd.children.empty()) {
                continue;
            }
            if (exclude.count(nd.id) != 0) {
                continue;
            }
            if (best == nullptr || better_victim(nd, *best, policy)) {
                best = &nd;
            }
        }
        return best == nullptr ? 0u : best->id;
    }

    uint64_t remove_node(uint64_t id) {
        auto it = nodes.find(id);
        if (it == nodes.end() || id == 0) {
            return 0;
        }
        Node & nd        = it->second;
        auto   parent_it = nodes.find(nd.parent);
        if (parent_it != nodes.end()) {
            for (auto cit = parent_it->second.children.begin(); cit != parent_it->second.children.end(); ++cit) {
                if (cit->second == id) {
                    parent_it->second.children.erase(cit);
                    break;
                }
            }
        }
        const uint64_t bytes = node_bytes(nd);
        live_bytes -= bytes;
        ++stats.nodes_evicted;
        nodes.erase(it);
        return bytes;
    }

    EvictResult evict_loop(uint64_t                   target_bytes,
                           uint64_t                   target_nodes,
                           EvictionPolicy             policy,
                           const std::set<uint64_t> & exclude) {
        EvictResult result;
        ++stats.eviction_runs;
        for (;;) {
            if (live_bytes <= target_bytes && live_nodes() <= target_nodes) {
                result.outcome = prefix_outcome(PrefixCode::Ok);
                break;
            }
            const uint64_t victim = pick_victim(policy, exclude);
            if (victim == 0) {
                result.outcome = prefix_outcome(PrefixCode::NotEvictable);
                break;
            }
            const uint64_t bytes = remove_node(victim);
            result.evicted_ids.push_back(victim);
            ++result.evicted_nodes;
            result.reclaimed_bytes += bytes;
        }
        return result;
    }

    bool evict_for(uint64_t need_bytes, uint64_t need_nodes, const std::set<uint64_t> & exclude) {
        if (live_bytes + need_bytes <= config.max_bytes && live_nodes() + need_nodes <= config.max_nodes) {
            return true;
        }
        const uint64_t target_bytes = config.max_bytes > need_bytes ? config.max_bytes - need_bytes : 0u;
        const uint64_t target_nodes = static_cast<uint64_t>(config.max_nodes) > need_nodes ?
                                          static_cast<uint64_t>(config.max_nodes) - need_nodes :
                                          0u;
        evict_loop(target_bytes, target_nodes, config.eviction, exclude);
        return live_bytes + need_bytes <= config.max_bytes && live_nodes() + need_nodes <= config.max_nodes;
    }

    // --- canonical state -----------------------------------------------------

    static std::string join_tokens(const std::vector<int32_t> & tokens) {
        std::string s;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i != 0) {
                s += ',';
            }
            s += std::to_string(tokens[i]);
        }
        return s;
    }

    static std::string join_refs(const std::set<uint64_t> & refs) {
        std::string s;
        for (auto it = refs.begin(); it != refs.end(); ++it) {
            if (it != refs.begin()) {
                s += ',';
            }
            s += std::to_string(*it);
        }
        return s;
    }

    std::string canonical_state() const {
        std::string out;
        out += "prefix-tree v1\n";
        out += "config chunk=" + std::to_string(config.chunk_tokens);
        out += " max_bytes=" + std::to_string(config.max_bytes);
        out += " max_nodes=" + std::to_string(config.max_nodes);
        out += " max_depth=" + std::to_string(config.max_depth);
        out += " max_sessions=" + std::to_string(config.max_sessions);
        out += " sharing=" + std::to_string(config.allow_content_addressed_sharing ? 1 : 0);
        out += " auto_evict=" + std::to_string(config.auto_evict ? 1 : 0);
        out += " charge_inherited=" + std::to_string(config.charge_inherited_prefix ? 1 : 0);
        out += " eviction=" + std::to_string(config.eviction == EvictionPolicy::Lru ? 0 : 1);
        out += " salt=" + hex_u64(config.ownership_salt);
        out += "\n";

        for (const auto & kv : nodes) {
            const Node & nd = kv.second;
            out += "node id=" + std::to_string(nd.id);
            out += " parent=" + std::to_string(nd.parent);
            out += " depth=" + std::to_string(nd.depth);
            out += " key=" + prefix_digest_hex(nd.key);
            out += " tokens=" + join_tokens(nd.tokens);
            out += " refs=" + join_refs(nd.refs);
            out += " owner=" + std::to_string(nd.owner_session);
            out += " pinned=" + std::to_string(nd.pinned ? 1 : 0);
            out += " prio=" + std::to_string(nd.priority);
            out += " last=" + std::to_string(nd.last_used);
            out += " hits=" + std::to_string(nd.hits);
            out += " children=";
            for (const auto & cit : nd.children) {
                out += cit.first + ":" + std::to_string(cit.second) + ",";
            }
            out += "\n";
        }

        for (const auto & kv : sessions) {
            const Session & s = kv.second;
            out += "session id=" + std::to_string(s.id);
            out += " owner=" + s.owner.canonical();
            out += " token=" + s.token;
            out += " quota=" + std::to_string(s.quota_bytes);
            out += " gen=" + std::to_string(s.generation);
            out += " fork=" + std::to_string(s.forked_from);
            out += " open=" + std::to_string(s.open ? 1 : 0);
            out += " cancelled=" + std::to_string(s.cancelled ? 1 : 0);
            out += " charged=" + std::to_string(charged(s));
            out += " path=";
            for (uint64_t id : s.path) {
                out += std::to_string(id) + ",";
            }
            out += "\n";
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// PromptPrefixTree public API
// -----------------------------------------------------------------------------

PromptPrefixTree::PromptPrefixTree(const TreeConfig & config) : impl_(new Impl(config)) {}

PromptPrefixTree::~PromptPrefixTree()                                              = default;
PromptPrefixTree::PromptPrefixTree(PromptPrefixTree && other) noexcept             = default;
PromptPrefixTree & PromptPrefixTree::operator=(PromptPrefixTree && other) noexcept = default;

const TreeConfig & PromptPrefixTree::config() const {
    return impl_->config;
}

PrefixOutcome PromptPrefixTree::config_status() const {
    return prefix_tree_config_valid(impl_->config);
}

PrefixOutcome PromptPrefixTree::open_session(const OwnerKey & owner, uint64_t quota_bytes, uint64_t & session_id_out) {
    session_id_out          = 0;
    const PrefixOutcome cfg = config_status();
    if (!cfg.ok()) {
        return cfg;
    }
    if (!owner.valid()) {
        return prefix_outcome(PrefixCode::InvalidOwner);
    }
    if (impl_->open_session_count() >= impl_->config.max_sessions) {
        return prefix_outcome(PrefixCode::SessionCapacity);
    }
    if (impl_->owner_open(owner)) {
        return prefix_outcome(PrefixCode::DuplicateSession);
    }

    Impl::Session s;
    s.id           = impl_->next_session_id++;
    s.owner        = owner;
    s.token        = impl_->token_for(owner);
    s.quota_bytes  = quota_bytes;
    s.generation   = 0;
    s.open         = true;
    session_id_out = s.id;
    impl_->sessions.emplace(s.id, std::move(s));
    ++impl_->stats.sessions_opened;
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::close_session(uint64_t session_id) {
    Impl::Session * s = impl_->session(session_id);
    if (s == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    if (!s->open) {
        return prefix_outcome(s->cancelled ? PrefixCode::SessionCancelled : PrefixCode::SessionClosed);
    }
    impl_->release_path(*s);
    s->open = false;
    ++impl_->stats.sessions_closed;
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::cancel_session(uint64_t session_id) {
    Impl::Session * s = impl_->session(session_id);
    if (s == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    if (!s->open) {
        return prefix_outcome(s->cancelled ? PrefixCode::SessionCancelled : PrefixCode::SessionClosed);
    }
    impl_->release_path(*s);
    s->open      = false;
    s->cancelled = true;
    ++impl_->stats.sessions_closed;
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::insert(uint64_t        session_id,
                                       const int32_t * tokens,
                                       size_t          n_tokens,
                                       InsertResult *  out) {
    auto fail = [&](PrefixCode code) -> PrefixOutcome {
        const PrefixOutcome o = prefix_outcome(code);
        if (out != nullptr) {
            *out         = InsertResult{};
            out->outcome = o;
        }
        return o;
    };

    if (out != nullptr) {
        *out = InsertResult{};
    }
    const PrefixOutcome cfg = config_status();
    if (!cfg.ok()) {
        return fail(cfg.code);
    }
    Impl::Session *     s  = nullptr;
    const PrefixOutcome sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        return fail(sc.code);
    }
    if (n_tokens == 0) {
        return fail(PrefixCode::EmptyPrefix);
    }
    if (tokens == nullptr) {
        return fail(PrefixCode::InvalidArgument);
    }
    if (n_tokens > kPrefixMaxTokens) {
        return fail(PrefixCode::Oversize);
    }

    const std::vector<Impl::ChunkRef> chunks = impl_->chunkify(tokens, n_tokens);
    if (chunks.size() > impl_->config.max_depth) {
        return fail(PrefixCode::MaxDepth);
    }

    ++impl_->tick;

    // --- dry run: verify the existing prefix and size the new suffix ---------
    uint64_t              cur       = 0;
    uint64_t              new_bytes = 0;
    uint32_t              created   = 0;
    std::vector<uint64_t> existing_ids;
    existing_ids.reserve(chunks.size());

    for (size_t i = 0; i < chunks.size(); ++i) {
        auto it = impl_->nodes[cur].children.find(chunks[i].hex);
        if (it == impl_->nodes[cur].children.end()) {
            for (size_t j = i; j < chunks.size(); ++j) {
                ++created;
                new_bytes += Impl::bytes_for_tokens(chunks[j].length);
            }
            break;
        }
        Impl::Node &        child = impl_->nodes[it->second];
        const PrefixOutcome vo    = impl_->verify_node(child, chunks[i], tokens);
        if (!vo.ok()) {
            return fail(vo.code);
        }
        if (child.refs.count(session_id) == 0 && !impl_->config.allow_content_addressed_sharing) {
            ++impl_->stats.leak_denials;
            return fail(PrefixCode::CrossSessionLeak);
        }
        existing_ids.push_back(child.id);
        cur = child.id;
    }

    // --- quota (conservative, exact for the projected path) ------------------
    uint64_t projected_charge = new_bytes;
    for (uint64_t id : existing_ids) {
        const Impl::Node * nd = impl_->node(id);
        if (nd != nullptr && (nd->owner_session == session_id || impl_->config.charge_inherited_prefix)) {
            projected_charge += Impl::node_bytes(*nd);
        }
    }
    if (s->quota_bytes != 0 && projected_charge > s->quota_bytes) {
        return fail(PrefixCode::QuotaExceeded);
    }

    // --- budgets, with optional eviction of unpinned leaves -------------------
    const std::set<uint64_t> protect(existing_ids.begin(), existing_ids.end());
    if (impl_->config.auto_evict) {
        impl_->evict_for(new_bytes, created, protect);
    }
    if (impl_->live_nodes() + created > impl_->config.max_nodes) {
        return fail(PrefixCode::NodeBudget);
    }
    if (impl_->live_bytes + new_bytes > impl_->config.max_bytes) {
        return fail(PrefixCode::ByteBudget);
    }

    // --- commit --------------------------------------------------------------
    cur = 0;
    std::vector<uint64_t> new_path;
    new_path.reserve(chunks.size());
    uint32_t created_commit = 0;
    uint32_t shared_commit  = 0;

    for (const Impl::ChunkRef & c : chunks) {
        uint64_t nid = 0;
        auto     it  = impl_->nodes[cur].children.find(c.hex);
        if (it == impl_->nodes[cur].children.end()) {
            Impl::Node nd;
            nd.id     = impl_->next_node_id++;
            nd.parent = cur;
            nd.depth  = impl_->nodes[cur].depth + 1u;
            nd.key    = c.key;
            nd.tokens.assign(tokens + c.offset, tokens + c.offset + c.length);
            nd.owner_session = session_id;
            nd.last_used     = impl_->tick;
            nid              = nd.id;
            impl_->nodes.emplace(nid, std::move(nd));
            impl_->nodes[cur].children.emplace(c.hex, nid);
            impl_->live_bytes += Impl::bytes_for_tokens(c.length);
            ++impl_->stats.nodes_created;
            ++impl_->stats.chunks_created;
            ++created_commit;
        } else {
            nid                         = it->second;
            impl_->nodes[nid].last_used = impl_->tick;
            ++impl_->stats.chunks_shared;
            ++shared_commit;
        }
        impl_->nodes[nid].refs.insert(session_id);
        new_path.push_back(nid);
        cur = nid;
    }

    // Release references from the old path that the new path no longer holds.
    const std::set<uint64_t> keep(new_path.begin(), new_path.end());
    for (uint64_t old_id : s->path) {
        if (keep.count(old_id) == 0) {
            Impl::Node * nd = impl_->node(old_id);
            if (nd != nullptr) {
                nd->refs.erase(session_id);
            }
        }
    }
    s->path = new_path;

    impl_->stats.peak_nodes = std::max(impl_->stats.peak_nodes, impl_->live_nodes());
    impl_->stats.peak_bytes = std::max(impl_->stats.peak_bytes, impl_->live_bytes);
    ++impl_->stats.inserts;

    if (out != nullptr) {
        out->outcome       = prefix_outcome(PrefixCode::Ok);
        out->chunks        = static_cast<uint32_t>(chunks.size());
        out->tokens        = static_cast<uint32_t>(n_tokens);
        out->created_nodes = created_commit;
        out->shared_nodes  = shared_commit;
        out->charged_bytes = impl_->charged(*s);
        out->prefix_hash   = impl_->path_hash(s->path);
        out->node_ids      = s->path;
    }
    return prefix_outcome(PrefixCode::Ok);
}

MatchResult PromptPrefixTree::lookup(uint64_t session_id, const int32_t * tokens, size_t n_tokens) {
    MatchResult         result;
    const PrefixOutcome cfg = config_status();
    if (!cfg.ok()) {
        result.outcome = cfg;
        return result;
    }
    Impl::Session *     s  = nullptr;
    const PrefixOutcome sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        result.outcome = sc;
        return result;
    }
    if (n_tokens == 0) {
        result.outcome = prefix_outcome(PrefixCode::EmptyPrefix);
        return result;
    }
    if (tokens == nullptr) {
        result.outcome = prefix_outcome(PrefixCode::InvalidArgument);
        return result;
    }
    if (n_tokens > kPrefixMaxTokens) {
        result.outcome = prefix_outcome(PrefixCode::Oversize);
        return result;
    }

    const std::vector<Impl::ChunkRef> chunks = impl_->chunkify(tokens, n_tokens);
    ++impl_->tick;

    uint64_t cur = 0;
    for (const Impl::ChunkRef & c : chunks) {
        auto it = impl_->nodes[cur].children.find(c.hex);
        if (it == impl_->nodes[cur].children.end()) {
            break;
        }
        Impl::Node &        child = impl_->nodes[it->second];
        const PrefixOutcome vo    = impl_->verify_node(child, c, tokens);
        if (!vo.ok()) {
            result.outcome = vo;
            return result;
        }
        if (child.refs.count(s->id) == 0) {
            result.blocked_by_isolation = true;
            ++impl_->stats.isolation_blocks;
            break;
        }
        ++result.matched_chunks;
        result.matched_tokens += static_cast<uint32_t>(c.length);
        result.matched_bytes += Impl::node_bytes(child);
        result.node_ids.push_back(child.id);
        ++child.hits;
        child.last_used = impl_->tick;
        cur             = child.id;
    }

    result.complete = result.matched_chunks == chunks.size();
    result.outcome  = prefix_outcome(PrefixCode::Ok);

    ++impl_->stats.lookups;
    if (result.matched_chunks > 0) {
        ++impl_->stats.hits;
    } else {
        ++impl_->stats.misses;
    }
    impl_->stats.tokens_reused += result.matched_tokens;
    impl_->stats.bytes_reused += result.matched_bytes;
    return result;
}

PrefixOutcome PromptPrefixTree::clear(uint64_t session_id) {
    Impl::Session *     s  = nullptr;
    const PrefixOutcome sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        return sc;
    }
    impl_->release_path(*s);
    return prefix_outcome(PrefixCode::Ok);
}

ForkReceipt PromptPrefixTree::fork_session(uint64_t         parent_session,
                                           const OwnerKey & child_owner,
                                           uint64_t         child_quota) {
    ForkReceipt receipt;
    auto        fail = [&](PrefixCode code) {
        receipt.outcome = prefix_outcome(code);
        return receipt;
    };

    const PrefixOutcome cfg = config_status();
    if (!cfg.ok()) {
        return fail(cfg.code);
    }
    Impl::Session *     parent = nullptr;
    const PrefixOutcome sc     = impl_->check_session(parent_session, &parent);
    if (!sc.ok()) {
        return fail(sc.code);
    }
    if (!child_owner.valid()) {
        return fail(PrefixCode::InvalidOwner);
    }
    if (impl_->open_session_count() >= impl_->config.max_sessions) {
        return fail(PrefixCode::SessionCapacity);
    }
    if (impl_->owner_open(child_owner)) {
        return fail(PrefixCode::DuplicateSession);
    }

    ++impl_->tick;
    Impl::Session child;
    child.id          = impl_->next_session_id++;
    child.owner       = child_owner;
    child.token       = impl_->token_for(child_owner);
    child.quota_bytes = child_quota;
    child.generation  = parent->generation + 1u;
    child.forked_from = parent->id;
    child.path        = parent->path;
    child.open        = true;

    for (uint64_t id : child.path) {
        Impl::Node * nd = impl_->node(id);
        if (nd != nullptr) {
            nd->refs.insert(child.id);
            nd->last_used = impl_->tick;
        }
    }

    receipt.outcome        = prefix_outcome(PrefixCode::Ok);
    receipt.parent_session = parent->id;
    receipt.child_session  = child.id;
    receipt.shared_chunks  = static_cast<uint32_t>(child.path.size());
    receipt.parent_tokens  = static_cast<uint32_t>(impl_->path_tokens(parent->path));
    receipt.shared_bytes   = impl_->path_bytes(child.path);
    receipt.generation     = static_cast<uint32_t>(child.generation);
    receipt.prefix_hash    = impl_->path_hash(child.path);
    receipt.parent_token   = parent->token;
    receipt.child_token    = child.token;

    impl_->sessions.emplace(child.id, std::move(child));
    ++impl_->stats.forks;
    return receipt;
}

PrefixOutcome PromptPrefixTree::chunk_tokens(uint64_t session_id, uint64_t node_id, std::vector<int32_t> & out) const {
    out.clear();
    const Impl::Session * s  = nullptr;
    const PrefixOutcome   sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        return sc;
    }
    const Impl::Node * nd = impl_->node(node_id);
    if (nd == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    if (nd->refs.count(session_id) == 0) {
        ++impl_->stats.leak_denials;
        return prefix_outcome(PrefixCode::CrossSessionLeak);
    }
    const ChunkDigest stored = prefix_chunk_digest(nd->tokens.empty() ? nullptr : nd->tokens.data(), nd->tokens.size());
    if (stored != nd->key) {
        ++impl_->stats.tamper_events;
        return prefix_outcome(PrefixCode::Tamper);
    }
    out = nd->tokens;
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::node_view(uint64_t session_id, uint64_t node_id, NodeView & out) const {
    out                      = NodeView{};
    const Impl::Session * s  = nullptr;
    const PrefixOutcome   sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        return sc;
    }
    const Impl::Node * nd = impl_->node(node_id);
    if (nd == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    if (nd->refs.count(session_id) == 0) {
        ++impl_->stats.leak_denials;
        return prefix_outcome(PrefixCode::CrossSessionLeak);
    }
    out.id                      = nd->id;
    out.parent                  = nd->parent;
    out.depth                   = nd->depth;
    out.key_hex                 = prefix_digest_hex(nd->key);
    out.tokens                  = static_cast<uint32_t>(nd->tokens.size());
    out.bytes                   = Impl::node_bytes(*nd);
    out.refcount                = static_cast<uint32_t>(nd->refs.size());
    out.pinned                  = nd->pinned;
    out.priority                = nd->priority;
    out.last_used               = nd->last_used;
    out.hits                    = nd->hits;
    out.children                = static_cast<uint32_t>(nd->children.size());
    const Impl::Session * owner = impl_->session(nd->owner_session);
    if (owner != nullptr) {
        out.owner_token = owner->token;
    }
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::session_view(uint64_t session_id, SessionView & out) const {
    out                     = SessionView{};
    const Impl::Session * s = impl_->session(session_id);
    if (s == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    out.id            = s->id;
    out.owner         = s->owner;
    out.owner_token   = s->token;
    out.quota_bytes   = s->quota_bytes;
    out.charged_bytes = impl_->charged(*s);
    out.generation    = s->generation;
    out.forked_from   = s->forked_from;
    out.chunks        = static_cast<uint32_t>(s->path.size());
    out.tokens        = static_cast<uint32_t>(impl_->path_tokens(s->path));
    out.path          = s->path;
    out.open          = s->open;
    out.cancelled     = s->cancelled;
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::snapshot(uint64_t session_id, SnapshotView & out) const {
    out                     = SnapshotView{};
    const Impl::Session * s = impl_->session(session_id);
    if (s == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    out.session     = s->id;
    out.generation  = s->generation;
    out.forked_from = s->forked_from;
    out.owner       = s->owner.canonical();
    out.owner_token = s->token;
    out.prefix_hash = impl_->path_hash(s->path);
    out.chunks      = static_cast<uint32_t>(s->path.size());
    out.tokens      = static_cast<uint32_t>(impl_->path_tokens(s->path));
    out.bytes       = impl_->path_bytes(s->path);
    out.node_ids    = s->path;
    out.open        = s->open;
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::set_priority(uint64_t session_id, uint64_t node_id, uint32_t priority) {
    Impl::Session *     s  = nullptr;
    const PrefixOutcome sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        return sc;
    }
    Impl::Node * nd = impl_->node(node_id);
    if (nd == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    if (nd->refs.count(session_id) == 0) {
        ++impl_->stats.leak_denials;
        return prefix_outcome(PrefixCode::CrossSessionLeak);
    }
    nd->priority = priority;
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::pin(uint64_t session_id, uint64_t node_id, bool pinned) {
    Impl::Session *     s  = nullptr;
    const PrefixOutcome sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        return sc;
    }
    Impl::Node * nd = impl_->node(node_id);
    if (nd == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    if (nd->refs.count(session_id) == 0) {
        ++impl_->stats.leak_denials;
        return prefix_outcome(PrefixCode::CrossSessionLeak);
    }
    nd->pinned = pinned;
    return prefix_outcome(PrefixCode::Ok);
}

EvictResult PromptPrefixTree::evict(uint64_t target_bytes, uint32_t target_nodes, EvictionPolicy policy) {
    const PrefixOutcome cfg = config_status();
    if (!cfg.ok()) {
        EvictResult result;
        result.outcome = cfg;
        return result;
    }
    const std::set<uint64_t> exclude;
    return impl_->evict_loop(target_bytes, target_nodes, policy, exclude);
}

EvictResult PromptPrefixTree::evict_all_unpinned() {
    return evict(0, 0, impl_->config.eviction);
}

PrefixOutcome PromptPrefixTree::verify_integrity(uint64_t session_id) {
    Impl::Session *     s  = nullptr;
    const PrefixOutcome sc = impl_->check_session(session_id, &s);
    if (!sc.ok()) {
        return sc;
    }

    // Whole-tree byte accounting.
    uint64_t recomputed_bytes = 0;
    for (const auto & kv : impl_->nodes) {
        if (kv.first != 0) {
            recomputed_bytes += Impl::node_bytes(kv.second);
        }
    }
    if (recomputed_bytes != impl_->live_bytes) {
        ++impl_->stats.tamper_events;
        return prefix_outcome(PrefixCode::Tamper);
    }

    uint64_t expected_parent = 0;
    uint32_t expected_depth  = 1;
    for (uint64_t id : s->path) {
        Impl::Node * nd = impl_->node(id);
        if (nd == nullptr) {
            ++impl_->stats.tamper_events;
            return prefix_outcome(PrefixCode::Tamper);
        }
        if (nd->parent != expected_parent || nd->depth != expected_depth || nd->refs.count(session_id) == 0) {
            ++impl_->stats.tamper_events;
            return prefix_outcome(PrefixCode::Tamper);
        }
        const ChunkDigest stored =
            prefix_chunk_digest(nd->tokens.empty() ? nullptr : nd->tokens.data(), nd->tokens.size());
        if (stored != nd->key) {
            ++impl_->stats.tamper_events;
            return prefix_outcome(PrefixCode::Tamper);
        }
        bool               linked = false;
        const Impl::Node * parent = impl_->node(nd->parent);
        if (parent != nullptr) {
            for (const auto & cit : parent->children) {
                if (cit.second == id) {
                    linked = true;
                    break;
                }
            }
        }
        if (!linked) {
            ++impl_->stats.tamper_events;
            return prefix_outcome(PrefixCode::Tamper);
        }
        expected_parent = id;
        ++expected_depth;
    }
    return prefix_outcome(PrefixCode::Ok);
}

PrefixOutcome PromptPrefixTree::inject_node_mutation(uint64_t node_id, NodeMutation mutation) {
    if (!impl_->config.allow_integrity_fault_injection) {
        return prefix_outcome(PrefixCode::FaultInjectionDisabled);
    }
    Impl::Node * nd = impl_->node(node_id);
    if (nd == nullptr) {
        return prefix_outcome(PrefixCode::NotFound);
    }
    switch (mutation) {
        case NodeMutation::FlipStoredToken:
            if (nd->tokens.empty()) {
                return prefix_outcome(PrefixCode::InvalidArgument);
            }
            nd->tokens[0] ^= 1;
            return prefix_outcome(PrefixCode::Ok);
        case NodeMutation::ForceForeignDigest:
            {
                for (const auto & kv : impl_->nodes) {
                    if (kv.first != node_id && kv.second.key != nd->key) {
                        nd->key = kv.second.key;
                        return prefix_outcome(PrefixCode::Ok);
                    }
                }
                return prefix_outcome(PrefixCode::NotFound);
            }
    }
    return prefix_outcome(PrefixCode::InvalidArgument);
}

TreeStats PromptPrefixTree::stats() const {
    TreeStats out   = impl_->stats;
    out.live_nodes  = impl_->live_nodes();
    out.live_bytes  = impl_->live_bytes;
    uint64_t pinned = 0;
    for (const auto & kv : impl_->nodes) {
        if (kv.first != 0 && kv.second.pinned) {
            ++pinned;
        }
    }
    out.pinned_nodes = pinned;
    return out;
}

TreeReceipt PromptPrefixTree::receipt() const {
    TreeReceipt r;
    r.nodes                 = impl_->live_nodes();
    r.bytes                 = impl_->live_bytes;
    r.sessions              = impl_->open_session_count();
    r.hits                  = impl_->stats.hits;
    r.misses                = impl_->stats.misses;
    const std::string state = impl_->canonical_state();
    const ChunkDigest d     = prefix_sha256(reinterpret_cast<const uint8_t *>(state.data()), state.size());
    std::memcpy(r.digest, d.data(), sizeof(r.digest));
    return r;
}

std::string PromptPrefixTree::canonical_state() const {
    return impl_->canonical_state();
}

std::string PromptPrefixTree::canonical_digest() const {
    const std::string state = impl_->canonical_state();
    return prefix_sha256_hex(reinterpret_cast<const uint8_t *>(state.data()), state.size());
}

std::string prefix_receipt_canonical(const TreeReceipt & receipt) {
    std::string         digest_hex;
    static const char * kHex = "0123456789abcdef";
    for (size_t i = 0; i < kPrefixDigestBytes; ++i) {
        digest_hex.push_back(kHex[(receipt.digest[i] >> 4) & 0xFu]);
        digest_hex.push_back(kHex[receipt.digest[i] & 0xFu]);
    }
    // Sorted keys, no whitespace.
    return "bytes=" + std::to_string(receipt.bytes) + " digest=" + digest_hex +
           " hits=" + std::to_string(receipt.hits) + " misses=" + std::to_string(receipt.misses) +
           " nodes=" + std::to_string(receipt.nodes) + " sessions=" + std::to_string(receipt.sessions);
}

}  // namespace prefix
}  // namespace cyber_llama
