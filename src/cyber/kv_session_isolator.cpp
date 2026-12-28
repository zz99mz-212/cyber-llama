#include "cyber_llama/kv_session_isolator.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace cyber_llama {
namespace kv_session {

// =============================================================================
// Self-contained SHA-256 (FIPS 180-4). Kept private to this translation unit so
// the prototype has no dependency on any other cyber lane.
// =============================================================================
namespace {

constexpr uint32_t kSha256Round[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t total_len;
    uint8_t  buffer[64];
    size_t   buffer_len;
};

void sha256_init(Sha256Ctx & c) noexcept {
    c.state[0] = 0x6a09e667u;
    c.state[1] = 0xbb67ae85u;
    c.state[2] = 0x3c6ef372u;
    c.state[3] = 0xa54ff53au;
    c.state[4] = 0x510e527fu;
    c.state[5] = 0x9b05688cu;
    c.state[6] = 0x1f83d9abu;
    c.state[7] = 0x5be0cd19u;
    c.total_len  = 0;
    c.buffer_len = 0;
}

void sha256_compress(Sha256Ctx & c, const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c.state[0];
    uint32_t b = c.state[1];
    uint32_t cc = c.state[2];
    uint32_t d = c.state[3];
    uint32_t e = c.state[4];
    uint32_t f = c.state[5];
    uint32_t g = c.state[6];
    uint32_t h = c.state[7];
    for (size_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kSha256Round[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = cc;
        cc = b;
        b = a;
        a = t1 + t2;
    }
    c.state[0] += a;
    c.state[1] += b;
    c.state[2] += cc;
    c.state[3] += d;
    c.state[4] += e;
    c.state[5] += f;
    c.state[6] += g;
    c.state[7] += h;
}

void sha256_update(Sha256Ctx & c, const uint8_t * data, size_t len) noexcept {
    if (len == 0) {
        return; // data may be nullptr for the empty message
    }
    c.total_len += static_cast<uint64_t>(len);
    while (len > 0) {
        const size_t space = 64 - c.buffer_len;
        const size_t take  = std::min(space, len);
        std::memcpy(c.buffer + c.buffer_len, data, take);
        c.buffer_len += take;
        data += take;
        len -= take;
        if (c.buffer_len == 64) {
            sha256_compress(c, c.buffer);
            c.buffer_len = 0;
        }
    }
}

void sha256_final(Sha256Ctx & c, uint8_t out[32]) noexcept {
    const uint64_t bit_len = c.total_len * 8u;
    const uint8_t  pad     = 0x80u;
    sha256_update(c, &pad, 1);
    const uint8_t zero = 0;
    while (c.buffer_len != 56) {
        sha256_update(c, &zero, 1);
    }
    uint8_t len_be[8];
    for (size_t i = 0; i < 8; ++i) {
        len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    sha256_update(c, len_be, 8);
    for (size_t i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((c.state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((c.state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((c.state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(c.state[i] & 0xFFu);
    }
}

std::string sha256_hex_impl(const void * data, size_t len) {
    Sha256Ctx c;
    sha256_init(c);
    sha256_update(c, static_cast<const uint8_t *>(data), len);
    uint8_t digest[32];
    sha256_final(c, digest);
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[digest[i] >> 4];
        out[i * 2 + 1] = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

// -----------------------------------------------------------------------------
// Deterministic text/number formatting helpers.
// -----------------------------------------------------------------------------

std::string u64s(uint64_t v) {
    return std::to_string(static_cast<unsigned long long>(v));
}

std::string u32s(uint32_t v) {
    return std::to_string(static_cast<unsigned long long>(v));
}

const char * bools(bool v) noexcept {
    return v ? "true" : "false";
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 2);
    for (const unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string json_string(const std::string & in) {
    return std::string("\"") + json_escape(in) + "\"";
}

// Bounded, deterministic normalization of caller-supplied reasons.
std::string sanitize_reason(const std::string & in) {
    constexpr size_t kMaxReason = 160;
    std::string out;
    out.reserve(std::min(in.size(), kMaxReason));
    for (size_t i = 0; i < in.size() && i < kMaxReason; ++i) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        out.push_back(c < 0x20u ? '?' : static_cast<char>(c));
    }
    return out;
}

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

bool valid_component(const std::string & s) noexcept {
    if (s.empty() || s.size() > 128) {
        return false;
    }
    for (const unsigned char c : s) {
        if (c == '/' || c < 0x20u) {
            return false;
        }
    }
    return true;
}

bool valid_owner_key(const OwnerKey & key) noexcept {
    return valid_component(key.tenant) && valid_component(key.session);
}

} // namespace

// =============================================================================
// OwnerKey
// =============================================================================

std::string OwnerKey::canonical() const {
    return tenant + "/" + session;
}

bool OwnerKey::operator<(const OwnerKey & other) const {
    return canonical() < other.canonical();
}

bool OwnerKey::operator==(const OwnerKey & other) const {
    return tenant == other.tenant && session == other.session;
}

const char * isolator_code_reason(IsolatorCode code) noexcept {
    switch (code) {
        case IsolatorCode::Ok:              return "OK";
        case IsolatorCode::InvalidArgument: return "NODATA:invalid-argument";
        case IsolatorCode::NotFound:        return "NODATA:not-found";
        case IsolatorCode::Cancelled:       return "NODATA:cancelled";
        case IsolatorCode::Closed:          return "NODATA:closed";
        case IsolatorCode::Conflict:        return "RED:conflict";
        case IsolatorCode::Unauthorized:    return "RED:unauthorized";
        case IsolatorCode::Tamper:          return "RED:tamper";
        case IsolatorCode::Collision:       return "RED:collision";
        case IsolatorCode::QuotaExceeded:   return "RED:quota-exceeded";
        case IsolatorCode::BudgetExceeded:  return "RED:budget-exceeded";
        case IsolatorCode::Capacity:        return "RED:capacity";
    }
    return "RED:unknown";
}

// =============================================================================
// Implementation
// =============================================================================

struct KvSessionIsolator::Impl {
    struct Block {
        uint64_t             id           = 0;
        std::string          hash;
        std::vector<uint8_t> payload;
        uint64_t             bytes        = 0;
        uint32_t             visible_refs = 0;
        std::string          owner_token;
        bool                 shared       = false; // visible_refs > 1
        bool                 retired      = false;
        uint64_t             touch        = 0;     // last reference sequence
    };

    struct SessionData {
        OwnerKey             key;
        std::string          token;
        uint64_t             quota      = 0;
        uint64_t             generation = 0;
        bool                 open       = false;
        bool                 cancelled  = false;
        std::vector<uint64_t> visible;   // ordered visible prefix
        std::vector<uint8_t>  inherited; // 1 => block came from a shared prefix
        std::string          fork_prefix_hash;
    };

    struct JournalRecord {
        uint64_t    seq = 0;
        std::string kind;
        std::string owner;
        std::string detail;
        std::string prev_hash;
        std::string entry_hash;
    };

    struct RollbackRecord {
        uint64_t              seq = 0;
        std::string           owner;
        uint32_t              from_blocks = 0;
        uint32_t              to_blocks   = 0;
        std::string           from_prefix_hash;
        std::string           to_prefix_hash;
        std::string           reason;
        std::vector<uint64_t> before_ids;
        std::vector<uint8_t>  before_inherited;
        std::string           prev_hash;
        std::string           entry_hash;
    };

    IsolatorConfig                    cfg;
    std::map<std::string, SessionData> sessions; // keyed by canonical owner key
    std::map<uint64_t, Block>          blocks;   // append-only live/tombstone set
    std::map<std::string, uint64_t>    hash_index;
    std::map<std::string, uint64_t>    forced_collisions;
    std::vector<JournalRecord>        journal;
    std::string                       journal_head;
    std::vector<RollbackRecord>       rollbacks;
    std::string                       rollback_head;
    uint64_t                          next_block_id = 1;
    uint64_t                          touch_seq     = 0;
    Stats                             counters;

    explicit Impl(IsolatorConfig c) : cfg(c) {}

    // ---- typed outcomes ----------------------------------------------------
    static IsolatorOutcome succeed() {
        IsolatorOutcome o;
        o.code   = IsolatorCode::Ok;
        o.reason = "OK";
        return o;
    }

    static IsolatorOutcome fail(IsolatorCode code, const std::string & reason) {
        const char * prefix = "RED:";
        switch (code) {
            case IsolatorCode::InvalidArgument:
            case IsolatorCode::NotFound:
            case IsolatorCode::Cancelled:
            case IsolatorCode::Closed:
                prefix = "NODATA:";
                break;
            default:
                break;
        }
        IsolatorOutcome o;
        o.code   = code;
        o.reason = std::string(prefix) + reason;
        return o;
    }

    // ---- lookups -----------------------------------------------------------
    SessionData * session(const OwnerKey & key) {
        const auto it = sessions.find(key.canonical());
        return it == sessions.end() ? nullptr : &it->second;
    }

    const SessionData * session(const OwnerKey & key) const {
        const auto it = sessions.find(key.canonical());
        return it == sessions.end() ? nullptr : &it->second;
    }

    const Block * block(uint64_t id) const {
        const auto it = blocks.find(id);
        return it == blocks.end() ? nullptr : &it->second;
    }

    uint32_t open_session_count() const {
        uint32_t n = 0;
        for (const auto & entry : sessions) {
            if (entry.second.open) {
                ++n;
            }
        }
        return n;
    }

    IsolatorOutcome require_active(const OwnerKey & key, SessionData *& out) {
        out = nullptr;
        if (!valid_owner_key(key)) {
            return fail(IsolatorCode::InvalidArgument, "owner-key-invalid");
        }
        SessionData * s = session(key);
        if (s == nullptr) {
            return fail(IsolatorCode::NotFound, "session-not-found");
        }
        if (!s->open) {
            return fail(IsolatorCode::Closed, "session-closed");
        }
        if (s->cancelled) {
            return fail(IsolatorCode::Cancelled, "session-cancelled");
        }
        out = s;
        return succeed();
    }

    // ---- accounting --------------------------------------------------------
    uint64_t live_unique_bytes() const {
        uint64_t total = 0;
        for (const auto & entry : blocks) {
            if (!entry.second.retired) {
                total = sat_add(total, entry.second.bytes);
            }
        }
        return total;
    }

    uint64_t referenced_bytes() const {
        uint64_t total = 0;
        for (const auto & entry : blocks) {
            if (entry.second.visible_refs > 0) {
                total = sat_add(total, entry.second.bytes);
            }
        }
        return total;
    }

    uint64_t retired_bytes() const {
        uint64_t total = 0;
        for (const auto & entry : blocks) {
            if (entry.second.retired) {
                total = sat_add(total, entry.second.bytes);
            }
        }
        return total;
    }

    // Charged bytes: inherited shared-prefix blocks are free for the child
    // unless the config says otherwise; everything else counts fully.
    uint64_t charged_bytes(const SessionData & s) const {
        uint64_t total = 0;
        for (size_t i = 0; i < s.visible.size(); ++i) {
            if (i < s.inherited.size() && s.inherited[i] != 0 && !cfg.charge_shared_prefix_to_child) {
                continue;
            }
            if (const Block * b = block(s.visible[i])) {
                total = sat_add(total, b->bytes);
            }
        }
        return total;
    }

    uint64_t visible_bytes(const SessionData & s) const {
        uint64_t total = 0;
        for (const uint64_t id : s.visible) {
            if (const Block * b = block(id)) {
                total = sat_add(total, b->bytes);
            }
        }
        return total;
    }

    uint32_t inherited_count(const SessionData & s) const {
        uint32_t n = 0;
        for (const uint8_t flag : s.inherited) {
            if (flag != 0) {
                ++n;
            }
        }
        return n;
    }

    // ---- content identity --------------------------------------------------
    std::string derive_token(const OwnerKey & key) const {
        const std::string pre = "kv-owner-token-v1\ntenant=" + key.tenant +
                                "\nsession=" + key.session +
                                "\nsalt=" + u64s(cfg.ownership_salt);
        return sha256_hex_impl(pre.data(), pre.size());
    }

    std::string prefix_hash_ids(const std::vector<uint64_t> & ids, size_t n) const {
        std::string pre = "kv-prefix-v1\nblocks=" + u64s(static_cast<uint64_t>(n)) + "\n";
        for (size_t i = 0; i < n; ++i) {
            const Block * b = block(ids[i]);
            pre += (b == nullptr) ? std::string("missing") : b->hash;
            pre += '\n';
        }
        return sha256_hex_impl(pre.data(), pre.size());
    }

    std::string prefix_hash_of(const SessionData & s, size_t n) const {
        return prefix_hash_ids(s.visible, n);
    }

    // ---- append-only journal ----------------------------------------------
    static std::string journal_preimage(const JournalRecord & r) {
        return "kv-journal-v1\nseq=" + u64s(r.seq) + "\nkind=" + r.kind +
               "\nowner=" + r.owner + "\ndetail=" + r.detail + "\nprev=" + r.prev_hash;
    }

    void record(const std::string & kind, const std::string & owner, const std::string & detail) {
        JournalRecord r;
        r.seq    = static_cast<uint64_t>(journal.size());
        r.kind   = kind;
        r.owner  = owner;
        r.detail = detail;
        r.prev_hash = journal_head;
        const std::string pre = journal_preimage(r);
        r.entry_hash = sha256_hex_impl(pre.data(), pre.size());
        journal_head = r.entry_hash;
        journal.push_back(std::move(r));
    }

    // ---- append-only rollback descriptors ----------------------------------
    static std::string rollback_preimage(const RollbackRecord & r) {
        std::string pre = "kv-rollback-descriptor-v1\nseq=" + u64s(r.seq) +
                          "\nowner=" + r.owner +
                          "\nfrom=" + u32s(r.from_blocks) +
                          "\nto=" + u32s(r.to_blocks) +
                          "\nfrom_hash=" + r.from_prefix_hash +
                          "\nto_hash=" + r.to_prefix_hash +
                          "\nreason=" + r.reason + "\nids=";
        for (size_t i = 0; i < r.before_ids.size(); ++i) {
            if (i != 0) {
                pre += ',';
            }
            pre += u64s(r.before_ids[i]);
        }
        pre += "\ninherited=";
        for (const uint8_t flag : r.before_inherited) {
            pre += flag != 0 ? '1' : '0';
        }
        pre += "\nprev=" + r.prev_hash;
        return pre;
    }

    // Applies an append-only visible-prefix transition. `grow_ids` supplies the
    // full target prefix when growing (restore); when shrinking it is ignored.
    RollbackReceipt transition(SessionData & s,
                               size_t target,
                               const std::vector<uint64_t> & grow_ids,
                               const std::vector<uint8_t> & grow_inherited,
                               const std::string & reason) {
        RollbackReceipt r;
        const size_t from = s.visible.size();
        const std::vector<uint64_t> before_ids(s.visible.begin(), s.visible.end());
        const std::vector<uint8_t>  before_inh(s.inherited.begin(), s.inherited.end());

        std::vector<uint64_t> after_ids;
        if (target > from) {
            if (grow_ids.size() < target || grow_inherited.size() < target) {
                r.outcome = fail(IsolatorCode::InvalidArgument, "restore-metadata-short");
                return r;
            }
            for (size_t i = 0; i < from; ++i) {
                if (grow_ids[i] != s.visible[i]) {
                    r.outcome = fail(IsolatorCode::Conflict, "restore-diverged");
                    return r;
                }
            }
            for (size_t i = from; i < target; ++i) {
                const Block * b = block(grow_ids[i]);
                if (b == nullptr || b->retired) {
                    r.outcome = fail(IsolatorCode::NotFound, "block-retired");
                    return r;
                }
            }
            after_ids.assign(grow_ids.begin(), grow_ids.begin() + static_cast<std::ptrdiff_t>(target));
        } else {
            after_ids.assign(before_ids.begin(), before_ids.begin() + static_cast<std::ptrdiff_t>(target));
        }

        if (target > from) {
            for (size_t i = from; i < target; ++i) {
                ref_block(grow_ids[i]);
            }
            s.visible.assign(grow_ids.begin(), grow_ids.begin() + static_cast<std::ptrdiff_t>(target));
            s.inherited.assign(grow_inherited.begin(), grow_inherited.begin() + static_cast<std::ptrdiff_t>(target));
        } else {
            for (size_t i = target; i < from; ++i) {
                unref_block(s.visible[i]);
            }
            s.visible.resize(target);
            s.inherited.resize(target);
        }
        ++s.generation;

        RollbackRecord rec;
        rec.seq              = static_cast<uint64_t>(rollbacks.size());
        rec.owner            = s.key.canonical();
        rec.from_blocks      = static_cast<uint32_t>(from);
        rec.to_blocks        = static_cast<uint32_t>(target);
        rec.from_prefix_hash = prefix_hash_ids(before_ids, from);
        rec.to_prefix_hash   = prefix_hash_ids(after_ids, target);
        rec.reason           = reason;
        rec.before_ids       = before_ids;
        rec.before_inherited = before_inh;
        rec.prev_hash        = rollback_head;
        const std::string pre = rollback_preimage(rec);
        rec.entry_hash = sha256_hex_impl(pre.data(), pre.size());
        rollback_head  = rec.entry_hash;
        rollbacks.push_back(rec);

        record("rollback", rec.owner,
               "descriptor_seq=" + u64s(rec.seq) + ";descriptor_hash=" + rec.entry_hash +
               ";from=" + u32s(rec.from_blocks) + ";to=" + u32s(rec.to_blocks) +
               ";from_hash=" + rec.from_prefix_hash + ";to_hash=" + rec.to_prefix_hash +
               ";reason=" + rec.reason);

        r.outcome         = succeed();
        r.descriptor_seq  = rec.seq;
        r.descriptor_hash = rec.entry_hash;
        r.prefix_hash     = rec.to_prefix_hash;
        return r;
    }

    // ---- block reference counting -----------------------------------------
    void ref_block(uint64_t id) {
        auto it = blocks.find(id);
        if (it == blocks.end()) {
            return;
        }
        ++it->second.visible_refs;
        it->second.shared = it->second.visible_refs > 1;
        it->second.touch  = ++touch_seq;
    }

    void unref_block(uint64_t id) {
        auto it = blocks.find(id);
        if (it == blocks.end()) {
            return;
        }
        if (it->second.visible_refs > 0) {
            --it->second.visible_refs;
        }
        it->second.shared = it->second.visible_refs > 1;
        it->second.touch  = ++touch_seq;
    }

    // Resolves content to a block, creating it when absent. Budget is checked
    // here; quota is the caller's responsibility.
    IsolatorOutcome acquire_content(const std::string & hash,
                                    const uint8_t * data,
                                    size_t len,
                                    const std::string & owner_token,
                                    const std::string & owner,
                                    uint64_t & block_id,
                                    bool & reused) {
        block_id = 0;
        reused   = false;

        const auto forced = forced_collisions.find(hash);
        if (forced != forced_collisions.end()) {
            const Block * b = block(forced->second);
            if (b == nullptr || b->hash != hash) {
                ++counters.collisions;
                record("collision", owner,
                       "hash=" + hash + ";block=" + u64s(forced->second));
                return fail(IsolatorCode::Collision, "content-hash-collision");
            }
        }

        if (cfg.dedup_identical_blocks) {
            const auto hit = hash_index.find(hash);
            if (hit != hash_index.end()) {
                const Block * b = block(hit->second);
                if (b != nullptr && !b->retired) {
                    block_id = hit->second;
                    reused   = true;
                    return succeed();
                }
            }
        }

        const uint64_t live = live_unique_bytes();
        if (len > cfg.global_budget_bytes || live > cfg.global_budget_bytes - static_cast<uint64_t>(len)) {
            ++counters.budget_rejections;
            record("budget", owner,
                   "requested=" + u64s(static_cast<uint64_t>(len)) +
                   ";live=" + u64s(live) + ";budget=" + u64s(cfg.global_budget_bytes));
            return fail(IsolatorCode::BudgetExceeded, "global-budget");
        }

        Block b;
        b.id = next_block_id++;
        b.hash = hash;
        if (len != 0) {
            b.payload.assign(data, data + len);
        }
        b.bytes       = static_cast<uint64_t>(len);
        b.owner_token = owner_token;
        b.touch       = ++touch_seq;
        block_id      = b.id;
        hash_index[hash] = block_id;
        blocks.emplace(b.id, std::move(b));
        return succeed();
    }

    // ---- receipt -----------------------------------------------------------
    std::string receipt_json() const {
        std::string o;
        o.reserve(4096);
        o += '{';

        // blocks
        o += "\"blocks\":[";
        {
            bool first = true;
            for (const auto & entry : blocks) {
                const Block & b = entry.second;
                if (!first) {
                    o += ',';
                }
                first = false;
                o += "{\"bytes\":" + u64s(b.bytes);
                o += ",\"hash\":" + json_string(b.hash);
                o += ",\"id\":" + u64s(b.id);
                o += ",\"owner\":" + json_string(b.owner_token);
                o += ",\"refs\":" + u32s(b.visible_refs);
                o += ",\"retired\":" + std::string(bools(b.retired));
                o += ",\"shared\":" + std::string(bools(b.shared));
                o += '}';
            }
        }
        o += "],";

        // config
        o += "\"config\":{";
        o += "\"charge_shared_prefix_to_child\":" + std::string(bools(cfg.charge_shared_prefix_to_child));
        o += ",\"dedup_identical_blocks\":" + std::string(bools(cfg.dedup_identical_blocks));
        o += ",\"default_session_quota_bytes\":" + u64s(cfg.default_session_quota_bytes);
        o += ",\"global_budget_bytes\":" + u64s(cfg.global_budget_bytes);
        o += ",\"max_sessions\":" + u32s(cfg.max_sessions);
        o += ",\"ownership_salt\":\"0x" + [&] {
            static const char kHex[] = "0123456789abcdef";
            std::string h(16, '0');
            uint64_t v = cfg.ownership_salt;
            for (size_t i = 0; i < 16; ++i) {
                h[15 - i] = kHex[v & 0xFu];
                v >>= 4;
            }
            return h;
        }() + "\"";
        o += "},";

        // journal
        o += "\"journal\":[";
        {
            bool first = true;
            for (const auto & e : journal) {
                if (!first) {
                    o += ',';
                }
                first = false;
                o += "{\"detail\":" + json_string(e.detail);
                o += ",\"hash\":" + json_string(e.entry_hash);
                o += ",\"kind\":" + json_string(e.kind);
                o += ",\"owner\":" + json_string(e.owner);
                o += ",\"prev\":" + json_string(e.prev_hash);
                o += ",\"seq\":" + u64s(e.seq);
                o += '}';
            }
        }
        o += "],";

        // rollbacks
        o += "\"rollbacks\":[";
        {
            bool first = true;
            for (const auto & r : rollbacks) {
                if (!first) {
                    o += ',';
                }
                first = false;
                o += "{\"entry_hash\":" + json_string(r.entry_hash);
                o += ",\"from_blocks\":" + u32s(r.from_blocks);
                o += ",\"from_hash\":" + json_string(r.from_prefix_hash);
                o += ",\"owner\":" + json_string(r.owner);
                o += ",\"prev_hash\":" + json_string(r.prev_hash);
                o += ",\"reason\":" + json_string(r.reason);
                o += ",\"seq\":" + u64s(r.seq);
                o += ",\"to_blocks\":" + u32s(r.to_blocks);
                o += ",\"to_hash\":" + json_string(r.to_prefix_hash);
                o += '}';
            }
        }
        o += "],";

        o += "\"schema\":\"cyber-llama.kv-session-isolator.receipt.v1\",";

        // sessions
        o += "\"sessions\":[";
        {
            bool first = true;
            for (const auto & entry : sessions) {
                const SessionData & s = entry.second;
                if (!first) {
                    o += ',';
                }
                first = false;
                o += "{\"blocks\":[";
                for (size_t i = 0; i < s.visible.size(); ++i) {
                    if (i != 0) {
                        o += ',';
                    }
                    o += u64s(s.visible[i]);
                }
                o += "],\"cancelled\":" + std::string(bools(s.cancelled));
                o += ",\"charged_bytes\":" + u64s(charged_bytes(s));
                o += ",\"fork_prefix_hash\":" + json_string(s.fork_prefix_hash);
                o += ",\"generation\":" + u64s(s.generation);
                o += ",\"inherited_blocks\":" + u32s(inherited_count(s));
                o += ",\"key\":" + json_string(s.key.canonical());
                o += ",\"open\":" + std::string(bools(s.open));
                o += ",\"quota_bytes\":" + u64s(s.quota);
                o += ",\"token\":" + json_string(s.token);
                o += ",\"visible_bytes\":" + u64s(visible_bytes(s));
                o += '}';
            }
        }
        o += "],";

        // stats
        o += "\"stats\":{";
        o += "\"appends\":" + u64s(counters.appends);
        o += ",\"budget_rejections\":" + u64s(counters.budget_rejections);
        o += ",\"collisions\":" + u64s(counters.collisions);
        o += ",\"cow_replaces\":" + u64s(counters.cow_replaces);
        o += ",\"dedup_hits\":" + u64s(counters.dedup_hits);
        o += ",\"evictions\":" + u64s(counters.evictions);
        o += ",\"forks\":" + u64s(counters.forks);
        o += ",\"leak_attempts\":" + u64s(counters.leak_attempts);
        o += ",\"quota_rejections\":" + u64s(counters.quota_rejections);
        o += ",\"restores\":" + u64s(counters.restores);
        o += ",\"rollbacks\":" + u64s(counters.rollbacks);
        o += ",\"session_cancels\":" + u64s(counters.session_cancels);
        o += ",\"sessions_closed\":" + u64s(counters.sessions_closed);
        o += ",\"sessions_opened\":" + u64s(counters.sessions_opened);
        o += ",\"tamper_events\":" + u64s(counters.tamper_events);
        o += "},";

        // totals
        o += "\"totals\":{";
        o += "\"blocks\":" + u64s(static_cast<uint64_t>(blocks.size()));
        o += ",\"journal_entries\":" + u64s(static_cast<uint64_t>(journal.size()));
        o += ",\"referenced_block_bytes\":" + u64s(referenced_bytes());
        o += ",\"retired_block_bytes\":" + u64s(retired_bytes());
        o += ",\"sessions\":" + u64s(static_cast<uint64_t>(sessions.size()));
        o += ",\"unique_block_bytes\":" + u64s(live_unique_bytes());
        o += '}';

        o += '}';
        return o;
    }
};

// =============================================================================
// Public surface
// =============================================================================

KvSessionIsolator::KvSessionIsolator(IsolatorConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

KvSessionIsolator::~KvSessionIsolator() = default;
KvSessionIsolator::KvSessionIsolator(KvSessionIsolator &&) noexcept = default;
KvSessionIsolator & KvSessionIsolator::operator=(KvSessionIsolator &&) noexcept = default;

// ---- session lifecycle ------------------------------------------------------

IsolatorOutcome KvSessionIsolator::open_session(const OwnerKey & key, uint64_t quota_bytes) {
    Impl & m = *impl_;
    if (!valid_owner_key(key)) {
        return Impl::fail(IsolatorCode::InvalidArgument, "owner-key-invalid");
    }
    const std::string ck = key.canonical();
    const auto it = m.sessions.find(ck);
    if (it != m.sessions.end()) {
        return Impl::fail(IsolatorCode::Conflict,
                          it->second.open ? "duplicate-session" : "session-closed");
    }
    if (m.open_session_count() >= m.cfg.max_sessions) {
        m.record("capacity", ck, "open=" + u64s(m.open_session_count()) +
                                    ";max=" + u32s(m.cfg.max_sessions));
        return Impl::fail(IsolatorCode::Capacity, "session-capacity");
    }
    Impl::SessionData s;
    s.key   = key;
    s.token = m.derive_token(key);
    s.quota = quota_bytes != 0 ? quota_bytes : m.cfg.default_session_quota_bytes;
    s.open  = true;
    m.sessions.emplace(ck, std::move(s));
    m.record("open", ck, "token=" + m.sessions.at(ck).token + ";quota=" + u64s(m.sessions.at(ck).quota));
    ++m.counters.sessions_opened;
    return Impl::succeed();
}

IsolatorOutcome KvSessionIsolator::close_session(const OwnerKey & key) {
    Impl & m = *impl_;
    if (!valid_owner_key(key)) {
        return Impl::fail(IsolatorCode::InvalidArgument, "owner-key-invalid");
    }
    Impl::SessionData * s = m.session(key);
    if (s == nullptr) {
        return Impl::fail(IsolatorCode::NotFound, "session-not-found");
    }
    if (!s->open) {
        return Impl::fail(IsolatorCode::Closed, "session-closed");
    }
    for (const uint64_t id : s->visible) {
        m.unref_block(id);
    }
    s->open = false;
    ++s->generation;
    m.record("close", key.canonical(),
             "blocks=" + u64s(static_cast<uint64_t>(s->visible.size())) +
             ";bytes=" + u64s(m.visible_bytes(*s)));
    ++m.counters.sessions_closed;
    return Impl::succeed();
}

IsolatorOutcome KvSessionIsolator::cancel_session(const OwnerKey & key) {
    Impl & m = *impl_;
    if (!valid_owner_key(key)) {
        return Impl::fail(IsolatorCode::InvalidArgument, "owner-key-invalid");
    }
    Impl::SessionData * s = m.session(key);
    if (s == nullptr) {
        return Impl::fail(IsolatorCode::NotFound, "session-not-found");
    }
    if (!s->open) {
        return Impl::fail(IsolatorCode::Closed, "session-closed");
    }
    if (s->cancelled) {
        return Impl::succeed(); // idempotent, no duplicate journal entry
    }
    s->cancelled = true;
    ++s->generation;
    m.record("cancel", key.canonical(), "blocks=" + u64s(static_cast<uint64_t>(s->visible.size())));
    ++m.counters.session_cancels;
    return Impl::succeed();
}

bool KvSessionIsolator::has_open_session(const OwnerKey & key) const {
    const Impl::SessionData * s = impl_->session(key);
    return s != nullptr && s->open;
}

// ---- block operations -------------------------------------------------------

AppendReceipt KvSessionIsolator::append(const OwnerKey & key, const void * data, size_t len) {
    Impl & m = *impl_;
    AppendReceipt r;
    Impl::SessionData * s = nullptr;
    r.outcome = m.require_active(key, s);
    if (!r.outcome.ok()) {
        return r;
    }
    if (data == nullptr && len != 0) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "payload-null");
        return r;
    }
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    const std::string hash = sha256_hex_impl(bytes, len);

    const uint64_t charged = m.charged_bytes(*s);
    if (charged > s->quota || static_cast<uint64_t>(len) > s->quota - charged) {
        ++m.counters.quota_rejections;
        m.record("quota", key.canonical(),
                 "requested=" + u64s(static_cast<uint64_t>(len)) +
                 ";charged=" + u64s(charged) + ";quota=" + u64s(s->quota));
        r.outcome = Impl::fail(IsolatorCode::QuotaExceeded, "session-quota");
        return r;
    }

    uint64_t id = 0;
    bool reused = false;
    r.outcome = m.acquire_content(hash, bytes, len, s->token, key.canonical(), id, reused);
    if (!r.outcome.ok()) {
        return r;
    }
    m.ref_block(id);
    s->visible.push_back(id);
    s->inherited.push_back(0);
    ++s->generation;
    m.record("append", key.canonical(),
             "block=" + u64s(id) + ";hash=" + hash +
             ";bytes=" + u64s(static_cast<uint64_t>(len)) +
             ";reused=" + std::string(reused ? "1" : "0"));
    ++m.counters.appends;
    if (reused) {
        ++m.counters.dedup_hits;
    }
    r.block_id      = id;
    r.content_hash  = hash;
    r.charged_bytes = static_cast<uint64_t>(len);
    r.dedup_reused  = reused;
    return r;
}

AppendReceipt KvSessionIsolator::append_bytes(const OwnerKey & key, const std::vector<uint8_t> & data) {
    return append(key, data.data(), data.size());
}

CowReceipt KvSessionIsolator::cow_replace(const OwnerKey & key, uint32_t index, const void * data, size_t len) {
    Impl & m = *impl_;
    CowReceipt r;
    Impl::SessionData * s = nullptr;
    r.outcome = m.require_active(key, s);
    if (!r.outcome.ok()) {
        return r;
    }
    if (index >= s->visible.size()) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "index-out-of-range");
        return r;
    }
    if (data == nullptr && len != 0) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "payload-null");
        return r;
    }
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    const std::string hash = sha256_hex_impl(bytes, len);

    const uint64_t old_id = s->visible[index];
    const uint64_t charged = m.charged_bytes(*s);
    const uint64_t old_contrib =
        (s->inherited[index] != 0 && !m.cfg.charge_shared_prefix_to_child)
            ? 0
            : (m.block(old_id) != nullptr ? m.block(old_id)->bytes : 0);
    const uint64_t base = charged >= old_contrib ? charged - old_contrib : 0;
    if (base > s->quota || static_cast<uint64_t>(len) > s->quota - base) {
        ++m.counters.quota_rejections;
        m.record("quota", key.canonical(),
                 "requested=" + u64s(static_cast<uint64_t>(len)) +
                 ";charged=" + u64s(base) + ";quota=" + u64s(s->quota));
        r.outcome = Impl::fail(IsolatorCode::QuotaExceeded, "session-quota");
        return r;
    }

    uint64_t new_id = 0;
    bool reused = false;
    r.outcome = m.acquire_content(hash, bytes, len, s->token, key.canonical(), new_id, reused);
    if (!r.outcome.ok()) {
        return r;
    }
    m.ref_block(new_id);
    m.unref_block(old_id);
    s->visible[index] = new_id;
    s->inherited[index] = 0;
    ++s->generation;
    m.record("cow", key.canonical(),
             "index=" + u32s(index) + ";old=" + u64s(old_id) + ";new=" + u64s(new_id) +
             ";hash=" + hash + ";reused=" + std::string(reused ? "1" : "0"));
    ++m.counters.cow_replaces;
    r.new_block_id      = new_id;
    r.replaced_block_id = old_id;
    r.content_hash      = hash;
    return r;
}

// ---- shared-prefix fork -----------------------------------------------------

ForkReceipt KvSessionIsolator::fork_shared_prefix(const OwnerKey & parent,
                                                 const OwnerKey & child,
                                                 uint32_t         prefix_blocks,
                                                 uint64_t         child_quota_bytes) {
    Impl & m = *impl_;
    ForkReceipt r;
    Impl::SessionData * p = nullptr;
    r.outcome = m.require_active(parent, p);
    if (!r.outcome.ok()) {
        return r;
    }
    if (!valid_owner_key(child)) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "owner-key-invalid");
        return r;
    }
    if (child == parent) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "same-session");
        return r;
    }
    if (m.sessions.find(child.canonical()) != m.sessions.end()) {
        r.outcome = Impl::fail(IsolatorCode::Conflict, "duplicate-session");
        return r;
    }
    if (static_cast<size_t>(prefix_blocks) > p->visible.size()) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "prefix-out-of-range");
        return r;
    }
    if (m.open_session_count() >= m.cfg.max_sessions) {
        m.record("capacity", child.canonical(), "open=" + u64s(m.open_session_count()) +
                                                   ";max=" + u32s(m.cfg.max_sessions));
        r.outcome = Impl::fail(IsolatorCode::Capacity, "session-capacity");
        return r;
    }

    Impl::SessionData c;
    c.key   = child;
    c.token = m.derive_token(child);
    c.quota = child_quota_bytes != 0 ? child_quota_bytes : m.cfg.default_session_quota_bytes;
    c.open  = true;
    c.fork_prefix_hash = m.prefix_hash_of(*p, prefix_blocks);
    uint64_t shared_bytes = 0;
    for (size_t i = 0; i < static_cast<size_t>(prefix_blocks); ++i) {
        c.visible.push_back(p->visible[i]);
        c.inherited.push_back(1);
        if (const Impl::Block * b = m.block(p->visible[i])) {
            shared_bytes = sat_add(shared_bytes, b->bytes);
        }
    }
    r.prefix_hash  = c.fork_prefix_hash;
    r.parent_token = p->token;
    r.child_token  = c.token;
    r.shared_blocks = prefix_blocks;
    r.shared_bytes  = shared_bytes;
    const std::string ck = child.canonical();
    m.sessions.emplace(ck, std::move(c));
    for (size_t i = 0; i < static_cast<size_t>(prefix_blocks); ++i) {
        m.ref_block(m.sessions.at(ck).visible[i]);
    }
    m.record("fork", ck,
             "parent=" + parent.canonical() + ";prefix_blocks=" + u32s(prefix_blocks) +
             ";prefix_hash=" + r.prefix_hash + ";parent_token=" + r.parent_token +
             ";child_token=" + r.child_token + ";shared_bytes=" + u64s(shared_bytes));
    ++m.counters.forks;
    return r;
}

// ---- append-only rollback metadata ----------------------------------------

RollbackReceipt KvSessionIsolator::rollback(const OwnerKey & key, uint32_t to_blocks, const std::string & reason) {
    Impl & m = *impl_;
    RollbackReceipt r;
    Impl::SessionData * s = nullptr;
    r.outcome = m.require_active(key, s);
    if (!r.outcome.ok()) {
        return r;
    }
    if (static_cast<size_t>(to_blocks) > s->visible.size()) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "rollback-ahead");
        return r;
    }
    const std::string why = sanitize_reason(reason);
    if (why.empty()) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "reason-empty");
        return r;
    }
    r = m.transition(*s, static_cast<size_t>(to_blocks),
                     std::vector<uint64_t>(), std::vector<uint8_t>(), why);
    if (r.outcome.ok()) {
        ++m.counters.rollbacks;
    }
    return r;
}

RollbackReceipt KvSessionIsolator::restore_rollback_descriptor(const OwnerKey & key, uint64_t descriptor_seq) {
    Impl & m = *impl_;
    RollbackReceipt r;
    Impl::SessionData * s = nullptr;
    r.outcome = m.require_active(key, s);
    if (!r.outcome.ok()) {
        return r;
    }
    if (descriptor_seq >= m.rollbacks.size()) {
        r.outcome = Impl::fail(IsolatorCode::NotFound, "rollback-descriptor-not-found");
        return r;
    }
    const Impl::RollbackRecord & d = m.rollbacks[static_cast<size_t>(descriptor_seq)];
    if (d.owner != key.canonical()) {
        ++m.counters.leak_attempts;
        m.record("leak", key.canonical(),
                 "kind=restore;descriptor_seq=" + u64s(descriptor_seq) + ";owner=" + d.owner);
        r.outcome = Impl::fail(IsolatorCode::Unauthorized, "cross-session-restore");
        return r;
    }
    const std::string why = "restore:" + u64s(descriptor_seq);
    r = m.transition(*s, static_cast<size_t>(d.from_blocks), d.before_ids, d.before_inherited, why);
    if (r.outcome.ok()) {
        ++m.counters.restores;
    }
    return r;
}

bool KvSessionIsolator::rollback_descriptor(uint64_t seq, RollbackRecordView & out) const {
    const auto & rollbacks = impl_->rollbacks;
    if (seq >= rollbacks.size()) {
        return false;
    }
    const Impl::RollbackRecord & r = rollbacks[static_cast<size_t>(seq)];
    out.seq              = r.seq;
    out.owner            = r.owner;
    out.from_blocks      = r.from_blocks;
    out.to_blocks        = r.to_blocks;
    out.from_prefix_hash = r.from_prefix_hash;
    out.to_prefix_hash   = r.to_prefix_hash;
    out.reason           = r.reason;
    out.prev_hash        = r.prev_hash;
    out.entry_hash       = r.entry_hash;
    return true;
}

// ---- reads and verification ------------------------------------------------

ReadReceipt KvSessionIsolator::read_block(const OwnerKey & key, uint64_t block_id) {
    Impl & m = *impl_;
    ReadReceipt r;
    Impl::SessionData * s = nullptr;
    r.outcome = m.require_active(key, s);
    if (!r.outcome.ok()) {
        return r;
    }
    const Impl::Block * b = m.block(block_id);
    if (b == nullptr || b->retired) {
        r.outcome = Impl::fail(IsolatorCode::NotFound, "block-not-found");
        return r;
    }
    const bool member = std::find(s->visible.begin(), s->visible.end(), block_id) != s->visible.end();
    if (!member) {
        ++m.counters.leak_attempts;
        m.record("leak", key.canonical(), "kind=read;block=" + u64s(block_id));
        r.outcome = Impl::fail(IsolatorCode::Unauthorized, "cross-session-read");
        return r;
    }
    const std::string actual = sha256_hex_impl(b->payload.data(), b->payload.size());
    if (actual != b->hash) {
        ++m.counters.tamper_events;
        m.record("tamper", key.canonical(), "block=" + u64s(block_id) + ";expected=" + b->hash +
                                                ";actual=" + actual);
        r.outcome = Impl::fail(IsolatorCode::Tamper, "content-hash-mismatch");
        return r;
    }
    r.data         = b->payload;
    r.content_hash = b->hash;
    return r;
}

PrefixReadReceipt KvSessionIsolator::read_prefix(const OwnerKey & key, uint32_t n_blocks) {
    Impl & m = *impl_;
    PrefixReadReceipt r;
    Impl::SessionData * s = nullptr;
    r.outcome = m.require_active(key, s);
    if (!r.outcome.ok()) {
        return r;
    }
    if (static_cast<size_t>(n_blocks) > s->visible.size()) {
        r.outcome = Impl::fail(IsolatorCode::InvalidArgument, "prefix-out-of-range");
        return r;
    }
    for (size_t i = 0; i < static_cast<size_t>(n_blocks); ++i) {
        const uint64_t id = s->visible[i];
        const Impl::Block * b = m.block(id);
        if (b == nullptr || b->retired) {
            r.outcome = Impl::fail(IsolatorCode::NotFound, "block-not-found");
            return r;
        }
        const std::string actual = sha256_hex_impl(b->payload.data(), b->payload.size());
        if (actual != b->hash) {
            ++m.counters.tamper_events;
            m.record("tamper", key.canonical(), "block=" + u64s(id) + ";expected=" + b->hash +
                                                    ";actual=" + actual);
            r.outcome = Impl::fail(IsolatorCode::Tamper, "content-hash-mismatch");
            return r;
        }
        r.data.insert(r.data.end(), b->payload.begin(), b->payload.end());
        r.bytes = sat_add(r.bytes, b->bytes);
    }
    r.blocks      = n_blocks;
    r.prefix_hash = m.prefix_hash_of(*s, static_cast<size_t>(n_blocks));
    return r;
}

std::string KvSessionIsolator::prefix_hash(const OwnerKey & key, uint32_t n_blocks) const {
    const Impl::SessionData * s = impl_->session(key);
    if (s == nullptr || static_cast<size_t>(n_blocks) > s->visible.size()) {
        return std::string();
    }
    return impl_->prefix_hash_of(*s, static_cast<size_t>(n_blocks));
}

IsolatorOutcome KvSessionIsolator::verify_session(const OwnerKey & key) {
    Impl & m = *impl_;
    Impl::SessionData * s = m.session(key);
    if (s == nullptr) {
        return Impl::fail(IsolatorCode::NotFound, "session-not-found");
    }
    for (const uint64_t id : s->visible) {
        const Impl::Block * b = m.block(id);
        if (b == nullptr) {
            return Impl::fail(IsolatorCode::NotFound, "block-missing");
        }
        if (b->retired) {
            ++m.counters.tamper_events;
            m.record("tamper", key.canonical(), "block=" + u64s(id) + ";kind=referenced-retired");
            return Impl::fail(IsolatorCode::Tamper, "referenced-block-retired");
        }
        const std::string actual = sha256_hex_impl(b->payload.data(), b->payload.size());
        if (actual != b->hash) {
            ++m.counters.tamper_events;
            m.record("tamper", key.canonical(), "block=" + u64s(id) + ";expected=" + b->hash +
                                                    ";actual=" + actual);
            return Impl::fail(IsolatorCode::Tamper, "content-hash-mismatch");
        }
    }
    return Impl::succeed();
}

IsolatorOutcome KvSessionIsolator::verify_store() {
    Impl & m = *impl_;
    for (const auto & entry : m.blocks) {
        const Impl::Block & b = entry.second;
        if (b.retired) {
            if (b.visible_refs != 0) {
                return Impl::fail(IsolatorCode::Tamper, "retired-block-referenced");
            }
            continue;
        }
        const std::string actual = sha256_hex_impl(b.payload.data(), b.payload.size());
        if (actual != b.hash) {
            ++m.counters.tamper_events;
            m.record("tamper", "", "block=" + u64s(b.id) + ";expected=" + b.hash + ";actual=" + actual);
            return Impl::fail(IsolatorCode::Tamper, "content-hash-mismatch");
        }
    }
    std::map<uint64_t, uint32_t> expected;
    for (const auto & entry : m.sessions) {
        if (!entry.second.open) {
            continue;
        }
        for (const uint64_t id : entry.second.visible) {
            ++expected[id];
        }
    }
    for (const auto & entry : m.blocks) {
        const uint32_t want = expected.count(entry.first) != 0 ? expected[entry.first] : 0;
        if (entry.second.visible_refs != want) {
            return Impl::fail(IsolatorCode::Tamper, "refcount-mismatch");
        }
    }
    return Impl::succeed();
}

IsolatorOutcome KvSessionIsolator::verify_journal_chain() const {
    const Impl & m = *impl_;
    std::string prev;
    for (size_t i = 0; i < m.journal.size(); ++i) {
        const Impl::JournalRecord & e = m.journal[i];
        if (e.seq != static_cast<uint64_t>(i) || e.prev_hash != prev) {
            return Impl::fail(IsolatorCode::Tamper, "journal-chain-broken");
        }
        const std::string pre = Impl::journal_preimage(e);
        if (sha256_hex_impl(pre.data(), pre.size()) != e.entry_hash) {
            return Impl::fail(IsolatorCode::Tamper, "journal-entry-hash");
        }
        prev = e.entry_hash;
    }
    return Impl::succeed();
}

IsolatorOutcome KvSessionIsolator::verify_rollback_chain() const {
    const Impl & m = *impl_;
    std::string prev;
    for (size_t i = 0; i < m.rollbacks.size(); ++i) {
        const Impl::RollbackRecord & r = m.rollbacks[i];
        if (r.seq != static_cast<uint64_t>(i) || r.prev_hash != prev) {
            return Impl::fail(IsolatorCode::Tamper, "rollback-chain-broken");
        }
        const std::string pre = Impl::rollback_preimage(r);
        if (sha256_hex_impl(pre.data(), pre.size()) != r.entry_hash) {
            return Impl::fail(IsolatorCode::Tamper, "rollback-entry-hash");
        }
        prev = r.entry_hash;
    }
    return Impl::succeed();
}

// ---- quota and deterministic eviction --------------------------------------

QuotaReport KvSessionIsolator::session_quota_report(const OwnerKey & key) const {
    QuotaReport r;
    const Impl::SessionData * s = impl_->session(key);
    if (s == nullptr) {
        r.outcome = Impl::fail(IsolatorCode::NotFound, "session-not-found");
        return r;
    }
    r.charged_bytes = impl_->charged_bytes(*s);
    r.quota_bytes   = s->quota;
    r.headroom_bytes = r.charged_bytes >= r.quota_bytes ? 0 : r.quota_bytes - r.charged_bytes;
    if (r.charged_bytes > r.quota_bytes) {
        r.outcome = Impl::fail(IsolatorCode::QuotaExceeded, "session-quota");
    }
    return r;
}

EvictReceipt KvSessionIsolator::evict_unreferenced(uint64_t target_live_bytes) {
    Impl & m = *impl_;
    EvictReceipt r;
    struct Candidate {
        uint64_t touch;
        uint64_t id;
    };
    std::vector<Candidate> candidates;
    for (const auto & entry : m.blocks) {
        if (!entry.second.retired && entry.second.visible_refs == 0) {
            candidates.push_back(Candidate{entry.second.touch, entry.first});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate & a, const Candidate & b) {
        return a.touch != b.touch ? a.touch < b.touch : a.id < b.id;
    });
    for (const Candidate & c : candidates) {
        if (m.live_unique_bytes() <= target_live_bytes) {
            break;
        }
        Impl::Block & b = m.blocks.at(c.id);
        b.retired = true;
        b.payload.clear();
        b.payload.shrink_to_fit();
        const auto hit = m.hash_index.find(b.hash);
        if (hit != m.hash_index.end() && hit->second == b.id) {
            m.hash_index.erase(hit);
        }
        r.reclaimed_bytes = sat_add(r.reclaimed_bytes, b.bytes);
        ++r.evicted_blocks;
        r.evicted_ids.push_back(b.id);
    }
    if (!r.evicted_ids.empty()) {
        std::string ids;
        for (size_t i = 0; i < r.evicted_ids.size(); ++i) {
            if (i != 0) {
                ids += ',';
            }
            ids += u64s(r.evicted_ids[i]);
        }
        m.record("evict", "", "ids=" + ids + ";reclaimed=" + u64s(r.reclaimed_bytes) +
                                    ";target=" + u64s(target_live_bytes));
        m.counters.evictions += static_cast<uint64_t>(r.evicted_ids.size());
    }
    if (m.live_unique_bytes() > target_live_bytes) {
        r.outcome = Impl::fail(IsolatorCode::BudgetExceeded, "global-budget");
    }
    return r;
}

EvictReceipt KvSessionIsolator::evict_unreferenced_to_budget() {
    return evict_unreferenced(impl_->cfg.global_budget_bytes);
}

// ---- observability ---------------------------------------------------------

bool KvSessionIsolator::session_view(const OwnerKey & key, SessionView & out) const {
    const Impl::SessionData * s = impl_->session(key);
    if (s == nullptr) {
        return false;
    }
    out.key              = s->key;
    out.ownership_token  = s->token;
    out.quota_bytes      = s->quota;
    out.visible_bytes    = impl_->visible_bytes(*s);
    out.charged_bytes    = impl_->charged_bytes(*s);
    out.generation       = s->generation;
    out.inherited_blocks = impl_->inherited_count(*s);
    out.open             = s->open;
    out.cancelled        = s->cancelled;
    out.block_ids        = s->visible;
    return true;
}

bool KvSessionIsolator::block_view(uint64_t block_id, KvBlockRecord & out) const {
    const Impl::Block * b = impl_->block(block_id);
    if (b == nullptr) {
        return false;
    }
    out.id           = b->id;
    out.content_hash = b->hash;
    out.bytes        = b->bytes;
    out.visible_refs = b->visible_refs;
    out.owner_token  = b->owner_token;
    out.shared       = b->shared;
    out.retired      = b->retired;
    return true;
}

std::vector<JournalEntryView> KvSessionIsolator::journal() const {
    std::vector<JournalEntryView> out;
    out.reserve(impl_->journal.size());
    for (const auto & e : impl_->journal) {
        JournalEntryView v;
        v.seq        = e.seq;
        v.kind       = e.kind;
        v.owner      = e.owner;
        v.detail     = e.detail;
        v.prev_hash  = e.prev_hash;
        v.entry_hash = e.entry_hash;
        out.push_back(std::move(v));
    }
    return out;
}

Stats KvSessionIsolator::stats() const {
    return impl_->counters;
}

uint64_t KvSessionIsolator::unique_block_bytes() const {
    return impl_->live_unique_bytes();
}

uint64_t KvSessionIsolator::referenced_block_bytes() const {
    return impl_->referenced_bytes();
}

uint64_t KvSessionIsolator::retired_block_bytes() const {
    return impl_->retired_bytes();
}

std::string KvSessionIsolator::canonical_receipt_json() const {
    return impl_->receipt_json();
}

std::string KvSessionIsolator::receipt_sha256() const {
    const std::string json = impl_->receipt_json();
    return sha256_hex_impl(json.data(), json.size());
}

// ---- deterministic helpers -------------------------------------------------

std::string KvSessionIsolator::canonical_owner_key(const OwnerKey & key) {
    return key.canonical();
}

std::string KvSessionIsolator::sha256_hex(const void * data, size_t len) {
    return sha256_hex_impl(data, len);
}

// ---- test seams ------------------------------------------------------------

bool KvSessionIsolator::mutate_block_payload_for_test(uint64_t block_id, size_t offset, uint8_t xor_mask) {
    auto it = impl_->blocks.find(block_id);
    if (it == impl_->blocks.end() || it->second.retired || offset >= it->second.payload.size()) {
        return false;
    }
    it->second.payload[offset] = static_cast<uint8_t>(it->second.payload[offset] ^ xor_mask);
    return true;
}

bool KvSessionIsolator::force_hash_collision_for_test(const std::string & content_hash, uint64_t block_id) {
    const Impl::Block * b = impl_->block(block_id);
    if (b == nullptr || b->retired) {
        return false;
    }
    impl_->forced_collisions[content_hash] = block_id;
    return true;
}

} // namespace kv_session
} // namespace cyber_llama
