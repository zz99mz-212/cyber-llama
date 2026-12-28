#include "cyber_llama/kv_arena.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kv_arena {

// ---------------------------------------------------------------------------
// Typed reasons and owner keys
// ---------------------------------------------------------------------------

const char * arena_code_name(ArenaCode code) noexcept {
    switch (code) {
        case ArenaCode::Ok:              return "Ok";
        case ArenaCode::InvalidConfig:   return "InvalidConfig";
        case ArenaCode::InvalidArgument: return "InvalidArgument";
        case ArenaCode::InvalidHandle:   return "InvalidHandle";
        case ArenaCode::StaleHandle:     return "StaleHandle";
        case ArenaCode::DoubleFree:      return "DoubleFree";
        case ArenaCode::NotFound:        return "NotFound";
        case ArenaCode::Uncommitted:     return "Uncommitted";
        case ArenaCode::OutOfMemory:     return "OutOfMemory";
        case ArenaCode::QuotaExceeded:   return "QuotaExceeded";
        case ArenaCode::LimitExceeded:   return "LimitExceeded";
        case ArenaCode::Overflow:        return "Overflow";
        case ArenaCode::Tamper:          return "Tamper";
    }
    return "Unknown";
}

const char * arena_code_reason(ArenaCode code) noexcept {
    switch (code) {
        case ArenaCode::Ok:              return "OK";
        case ArenaCode::InvalidConfig:   return "RED:invalid-config";
        case ArenaCode::InvalidArgument: return "RED:invalid-argument";
        case ArenaCode::InvalidHandle:   return "RED:invalid-handle";
        case ArenaCode::StaleHandle:     return "RED:stale-handle";
        case ArenaCode::DoubleFree:      return "RED:double-free";
        case ArenaCode::NotFound:        return "NODATA:not-found";
        case ArenaCode::Uncommitted:     return "NODATA:uncommitted";
        case ArenaCode::OutOfMemory:     return "RED:oom";
        case ArenaCode::QuotaExceeded:   return "RED:quota-exceeded";
        case ArenaCode::LimitExceeded:   return "RED:limit-exceeded";
        case ArenaCode::Overflow:        return "RED:overflow";
        case ArenaCode::Tamper:          return "RED:tamper";
    }
    return "RED:unknown";
}

bool reason_is_nodata(const std::string & reason) noexcept {
    return reason == "NODATA" || reason.rfind("NODATA:", 0) == 0;
}

bool reason_is_red(const std::string & reason) noexcept {
    return reason == "RED" || reason.rfind("RED:", 0) == 0;
}

std::string ArenaOwner::canonical() const {
    std::string out;
    out.reserve(tenant.size() + 1 + session.size());
    out += tenant;
    out += '/';
    out += session;
    return out;
}

bool ArenaOwner::operator==(const ArenaOwner & other) const {
    return tenant == other.tenant && session == other.session;
}

bool ArenaOwner::operator<(const ArenaOwner & other) const {
    if (tenant != other.tenant) {
        return tenant < other.tenant;
    }
    return session < other.session;
}

namespace {

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (deterministic receipts)
// ---------------------------------------------------------------------------

const uint32_t kSha256K[64] = {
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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
          len_(0), buf_len_(0) {
        std::memset(buf_, 0, sizeof(buf_));
    }

    void update(const void * data, size_t n) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        len_ += static_cast<uint64_t>(n);
        while (n > 0) {
            const size_t take = std::min(n, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == sizeof(buf_)) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
    }

    void update(const std::string & text) {
        update(text.data(), text.size());
    }

    std::string hex() {
        const uint64_t bit_len = len_ * 8u;
        const uint8_t marker = 0x80;
        update(&marker, 1);
        const uint8_t zero = 0;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>(bit_len >> (56 - 8 * i));
        }
        update(len_be, sizeof(len_be));

        static const char * digits = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t word : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(digits[(word >> static_cast<uint32_t>(shift)) & 0xfu]);
            }
        }
        return out;
    }

private:
    void transform(const uint8_t * block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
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
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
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
    uint64_t len_;
    uint8_t  buf_[64];
    size_t   buf_len_;
};

void hash_u64(Sha256 & sha, uint64_t value) {
    uint8_t bytes[8];
    for (int i = 0; i < 8; ++i) {
        bytes[i] = static_cast<uint8_t>(value >> (8 * i));
    }
    sha.update(bytes, sizeof(bytes));
}

void hash_str(Sha256 & sha, const std::string & text) {
    hash_u64(sha, static_cast<uint64_t>(text.size()));
    sha.update(text.data(), text.size());
}

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

inline bool is_pow2(uint64_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

bool round_up_pow2(uint64_t v, uint64_t a, uint64_t & out) {
    if (!is_pow2(a)) {
        return false;
    }
    const uint64_t mask = a - 1;
    if (v > std::numeric_limits<uint64_t>::max() - mask) {
        return false;
    }
    out = (v + mask) & ~mask;
    return true;
}

bool valid_component(const std::string & s) {
    if (s.empty() || s.size() > 128) {
        return false;
    }
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '/' || u < 0x20u || u == 0x7fu) {
            return false;
        }
    }
    return true;
}

bool valid_owner(const ArenaOwner & owner) {
    return valid_component(owner.tenant) && valid_component(owner.session);
}

uint64_t checksum_bytes(const uint8_t * data, uint64_t len) {
    uint64_t hash = 14695981039346656037ull;
    for (uint64_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

ArenaOutcome make_outcome(ArenaCode code, std::string_view detail = std::string_view()) {
    if (code == ArenaCode::Ok) {
        return ArenaOutcome{ArenaCode::Ok, "OK"};
    }
    std::string reason = arena_code_reason(code);
    if (!detail.empty()) {
        reason += ':';
        reason.append(detail.data(), detail.size());
    }
    return ArenaOutcome{code, reason};
}

bool exceeds(uint64_t used, uint64_t add, uint64_t quota) {
    return add > quota || used > quota - add;
}

void usage_add(std::map<std::string, uint64_t> & table,
               const std::string & key, uint64_t delta) {
    if (delta == 0) {
        return;
    }
    table[key] += delta;
}

void usage_sub(std::map<std::string, uint64_t> & table,
               const std::string & key, uint64_t delta) {
    if (delta == 0) {
        return;
    }
    auto it = table.find(key);
    if (it == table.end()) {
        return;
    }
    if (it->second <= delta) {
        table.erase(it);
    } else {
        it->second -= delta;
    }
}

ArenaOutcome validate_config(const ArenaConfig & cfg) {
    if (cfg.capacity_bytes == 0 || cfg.capacity_bytes > kArenaHardMaxCapacityBytes) {
        return make_outcome(ArenaCode::InvalidConfig, "capacity");
    }
    if (!is_pow2(cfg.page_size) || cfg.page_size < 16 ||
        cfg.page_size > kArenaHardMaxPageBytes) {
        return make_outcome(ArenaCode::InvalidConfig, "page-size");
    }
    if (cfg.capacity_bytes % cfg.page_size != 0) {
        return make_outcome(ArenaCode::InvalidConfig, "capacity-not-page-multiple");
    }
    if (!is_pow2(cfg.alignment) || cfg.alignment > cfg.page_size) {
        return make_outcome(ArenaCode::InvalidConfig, "alignment");
    }
    if (cfg.max_blocks == 0 || cfg.max_blocks > kArenaHardMaxBlocks) {
        return make_outcome(ArenaCode::InvalidConfig, "max-blocks");
    }
    if (cfg.default_session_quota_bytes == 0) {
        return make_outcome(ArenaCode::InvalidConfig, "session-quota");
    }
    if (cfg.default_tenant_quota_bytes == 0) {
        return make_outcome(ArenaCode::InvalidConfig, "tenant-quota");
    }
    if (cfg.max_block_bytes > cfg.capacity_bytes) {
        return make_outcome(ArenaCode::InvalidConfig, "max-block-bytes");
    }
    return make_outcome(ArenaCode::Ok);
}

uint64_t effective_max_block(const ArenaConfig & cfg) {
    return cfg.max_block_bytes == 0 ? cfg.capacity_bytes : cfg.max_block_bytes;
}

} // namespace

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

struct KvArenaImpl {
    ArenaConfig  cfg;
    ArenaOutcome config_outcome = make_outcome(ArenaCode::Ok);
    bool         valid_config   = false;
    std::vector<uint8_t> backing;

    struct Slot {
        bool        used      = false;
        bool        active    = false;
        uint32_t    generation = 0;
        std::string owner_key;
        std::string tenant;
        uint64_t    offset    = 0;
        uint64_t    reserved  = 0;
        uint64_t    committed = 0;
        uint64_t    checksum  = 14695981039346656037ull;
    };
    std::vector<Slot> slots;

    struct Extent {
        uint64_t offset = 0;
        uint64_t size   = 0;
    };
    std::vector<Extent> free_extents;

    std::map<std::string, uint64_t> session_used;
    std::map<std::string, uint64_t> tenant_used;
    std::map<std::string, uint64_t> session_quota_overrides;
    std::map<std::string, uint64_t> tenant_quota_overrides;

    uint64_t reserved_bytes       = 0;
    uint64_t committed_bytes      = 0;
    uint64_t peak_reserved_bytes  = 0;
    uint64_t peak_committed_bytes = 0;

    uint64_t reserve_calls          = 0;
    uint64_t commit_calls           = 0;
    uint64_t grow_calls             = 0;
    uint64_t shrink_calls           = 0;
    uint64_t write_calls            = 0;
    uint64_t free_calls             = 0;
    uint64_t compact_calls          = 0;
    uint64_t failed_allocations     = 0;
    uint64_t oom_rejections         = 0;
    uint64_t quota_rejections       = 0;
    uint64_t limit_rejections       = 0;
    uint64_t stale_handle_rejects   = 0;
    uint64_t double_free_rejects    = 0;
    uint64_t invalid_handle_rejects = 0;
    uint64_t blocks_moved_total     = 0;
    uint64_t bytes_compacted_total  = 0;
    uint64_t tamper_events          = 0;
    bool     poisoned               = false;

    std::string trace;
};

namespace {

void log_line(KvArenaImpl & im, const std::string & line) {
    im.trace += line;
    im.trace.push_back('\n');
}

void note_reject(KvArenaImpl & im, ArenaCode code) {
    switch (code) {
        case ArenaCode::OutOfMemory:
            ++im.oom_rejections;
            ++im.failed_allocations;
            break;
        case ArenaCode::QuotaExceeded:
            ++im.quota_rejections;
            ++im.failed_allocations;
            break;
        case ArenaCode::LimitExceeded:
            ++im.limit_rejections;
            ++im.failed_allocations;
            break;
        case ArenaCode::StaleHandle:
            ++im.stale_handle_rejects;
            break;
        case ArenaCode::DoubleFree:
            ++im.double_free_rejects;
            break;
        case ArenaCode::InvalidHandle:
            ++im.invalid_handle_rejects;
            break;
        default:
            break;
    }
}

ArenaOutcome fail_op(KvArenaImpl & im, ArenaCode code, std::string_view detail,
                     const std::string & op, const std::string & args) {
    note_reject(im, code);
    ArenaOutcome outcome = make_outcome(code, detail);
    log_line(im, op + " " + args + " -> " + outcome.reason);
    return outcome;
}

void log_ok(KvArenaImpl & im, const std::string & op,
            const std::string & args, const std::string & extra = std::string()) {
    std::string line = op + " " + args + " -> OK";
    if (!extra.empty()) {
        line += ' ';
        line += extra;
    }
    log_line(im, line);
}

ArenaOutcome validate_handle(const KvArenaImpl & im, BlockHandle handle,
                             uint32_t & slot_index) {
    if (handle.id == 0 || handle.generation == 0 ||
        handle.id > im.slots.size()) {
        return make_outcome(ArenaCode::InvalidHandle);
    }
    const KvArenaImpl::Slot & slot = im.slots[handle.id - 1];
    if (!slot.used) {
        return make_outcome(ArenaCode::InvalidHandle);
    }
    if (slot.generation != handle.generation) {
        return make_outcome(ArenaCode::StaleHandle);
    }
    if (!slot.active) {
        return make_outcome(ArenaCode::DoubleFree);
    }
    slot_index = handle.id - 1;
    return make_outcome(ArenaCode::Ok);
}

size_t find_best_fit(const KvArenaImpl & im, uint64_t need) {
    size_t best = im.free_extents.size();
    for (size_t i = 0; i < im.free_extents.size(); ++i) {
        const auto & ext = im.free_extents[i];
        if (ext.size >= need &&
            (best == im.free_extents.size() ||
             ext.size < im.free_extents[best].size)) {
            best = i;
        }
    }
    return best;
}

uint64_t consume_extent(KvArenaImpl & im, size_t idx, uint64_t need) {
    auto & ext = im.free_extents[idx];
    const uint64_t offset = ext.offset;
    if (ext.size == need) {
        im.free_extents.erase(im.free_extents.begin() +
                              static_cast<std::ptrdiff_t>(idx));
    } else {
        ext.offset += need;
        ext.size -= need;
    }
    return offset;
}

bool consume_leading(KvArenaImpl & im, uint64_t offset, uint64_t bytes) {
    for (size_t i = 0; i < im.free_extents.size(); ++i) {
        if (im.free_extents[i].offset == offset) {
            if (im.free_extents[i].size < bytes) {
                return false;
            }
            im.free_extents[i].offset += bytes;
            im.free_extents[i].size -= bytes;
            if (im.free_extents[i].size == 0) {
                im.free_extents.erase(im.free_extents.begin() +
                                      static_cast<std::ptrdiff_t>(i));
            }
            return true;
        }
    }
    return false;
}

void add_free_extent(KvArenaImpl & im, uint64_t offset, uint64_t size) {
    if (size == 0) {
        return;
    }
    size_t idx = 0;
    while (idx < im.free_extents.size() &&
           im.free_extents[idx].offset < offset) {
        ++idx;
    }
    im.free_extents.insert(im.free_extents.begin() +
                               static_cast<std::ptrdiff_t>(idx),
                           KvArenaImpl::Extent{offset, size});
    if (idx > 0 &&
        im.free_extents[idx - 1].offset + im.free_extents[idx - 1].size ==
            offset) {
        im.free_extents[idx - 1].size += im.free_extents[idx].size;
        im.free_extents.erase(im.free_extents.begin() +
                              static_cast<std::ptrdiff_t>(idx));
        --idx;
    }
    if (idx + 1 < im.free_extents.size() &&
        im.free_extents[idx].offset + im.free_extents[idx].size ==
            im.free_extents[idx + 1].offset) {
        im.free_extents[idx].size += im.free_extents[idx + 1].size;
        im.free_extents.erase(im.free_extents.begin() +
                              static_cast<std::ptrdiff_t>(idx + 1));
    }
}

uint64_t largest_free_extent(const KvArenaImpl & im) {
    uint64_t largest = 0;
    for (const auto & ext : im.free_extents) {
        if (ext.size > largest) {
            largest = ext.size;
        }
    }
    return largest;
}

bool plan_slot(const KvArenaImpl & im, size_t & reuse_index, bool & append) {
    reuse_index = im.slots.size();
    append = false;
    for (size_t i = 0; i < im.slots.size(); ++i) {
        const auto & slot = im.slots[i];
        if (slot.used && !slot.active &&
            slot.generation < std::numeric_limits<uint32_t>::max()) {
            reuse_index = i;
            return true;
        }
    }
    if (im.slots.size() < static_cast<size_t>(im.cfg.max_blocks)) {
        append = true;
        return true;
    }
    return false;
}

BlockHandle install_slot(KvArenaImpl & im, size_t reuse_index, bool append,
                         const std::string & owner_key,
                         const std::string & tenant,
                         uint64_t offset, uint64_t reserved) {
    BlockHandle handle;
    if (append) {
        KvArenaImpl::Slot slot;
        slot.used = true;
        slot.active = true;
        slot.generation = 1;
        slot.owner_key = owner_key;
        slot.tenant = tenant;
        slot.offset = offset;
        slot.reserved = reserved;
        slot.committed = 0;
        slot.checksum = 14695981039346656037ull;
        im.slots.push_back(slot);
        handle.id = static_cast<uint32_t>(im.slots.size());
        handle.generation = 1;
    } else {
        auto & slot = im.slots[reuse_index];
        slot.used = true;
        slot.active = true;
        slot.generation += 1;
        slot.owner_key = owner_key;
        slot.tenant = tenant;
        slot.offset = offset;
        slot.reserved = reserved;
        slot.committed = 0;
        slot.checksum = 14695981039346656037ull;
        handle.id = static_cast<uint32_t>(reuse_index + 1);
        handle.generation = slot.generation;
    }
    return handle;
}

void recompute_checksum(KvArenaImpl & im, KvArenaImpl::Slot & slot) {
    if (slot.committed == 0) {
        slot.checksum = 14695981039346656037ull;
        return;
    }
    slot.checksum = checksum_bytes(im.backing.data() + slot.offset, slot.committed);
}

uint64_t session_quota_of(const KvArenaImpl & im, const std::string & key) {
    auto it = im.session_quota_overrides.find(key);
    if (it != im.session_quota_overrides.end()) {
        return it->second;
    }
    return im.cfg.default_session_quota_bytes;
}

uint64_t tenant_quota_of(const KvArenaImpl & im, const std::string & tenant) {
    auto it = im.tenant_quota_overrides.find(tenant);
    if (it != im.tenant_quota_overrides.end()) {
        return it->second;
    }
    return im.cfg.default_tenant_quota_bytes;
}

uint64_t map_get(const std::map<std::string, uint64_t> & table,
                 const std::string & key) {
    auto it = table.find(key);
    return it == table.end() ? 0 : it->second;
}

std::string compute_state_digest(const KvArenaImpl & im) {
    Sha256 sha;
    sha.update("KVARENA-STATE-1", 16);
    if (!im.valid_config) {
        hash_u64(sha, static_cast<uint64_t>(im.config_outcome.code));
        hash_str(sha, im.config_outcome.reason);
        return sha.hex();
    }
    hash_u64(sha, im.cfg.capacity_bytes);
    hash_u64(sha, im.cfg.page_size);
    hash_u64(sha, im.cfg.alignment);
    hash_u64(sha, effective_max_block(im.cfg));
    hash_u64(sha, im.cfg.max_blocks);
    hash_u64(sha, im.cfg.default_session_quota_bytes);
    hash_u64(sha, im.cfg.default_tenant_quota_bytes);
    hash_u64(sha, im.reserved_bytes);
    hash_u64(sha, im.committed_bytes);
    hash_u64(sha, im.peak_reserved_bytes);
    hash_u64(sha, im.peak_committed_bytes);
    hash_u64(sha, im.reserve_calls);
    hash_u64(sha, im.commit_calls);
    hash_u64(sha, im.grow_calls);
    hash_u64(sha, im.shrink_calls);
    hash_u64(sha, im.write_calls);
    hash_u64(sha, im.free_calls);
    hash_u64(sha, im.compact_calls);
    hash_u64(sha, im.failed_allocations);
    hash_u64(sha, im.oom_rejections);
    hash_u64(sha, im.quota_rejections);
    hash_u64(sha, im.limit_rejections);
    hash_u64(sha, im.stale_handle_rejects);
    hash_u64(sha, im.double_free_rejects);
    hash_u64(sha, im.invalid_handle_rejects);
    hash_u64(sha, im.blocks_moved_total);
    hash_u64(sha, im.bytes_compacted_total);
    hash_u64(sha, im.tamper_events);
    hash_u64(sha, im.poisoned ? 1u : 0u);

    hash_u64(sha, static_cast<uint64_t>(im.session_quota_overrides.size()));
    for (const auto & kv : im.session_quota_overrides) {
        hash_str(sha, kv.first);
        hash_u64(sha, kv.second);
    }
    hash_u64(sha, static_cast<uint64_t>(im.tenant_quota_overrides.size()));
    for (const auto & kv : im.tenant_quota_overrides) {
        hash_str(sha, kv.first);
        hash_u64(sha, kv.second);
    }
    hash_u64(sha, static_cast<uint64_t>(im.session_used.size()));
    for (const auto & kv : im.session_used) {
        hash_str(sha, kv.first);
        hash_u64(sha, kv.second);
    }
    hash_u64(sha, static_cast<uint64_t>(im.tenant_used.size()));
    for (const auto & kv : im.tenant_used) {
        hash_str(sha, kv.first);
        hash_u64(sha, kv.second);
    }
    hash_u64(sha, static_cast<uint64_t>(im.free_extents.size()));
    for (const auto & ext : im.free_extents) {
        hash_u64(sha, ext.offset);
        hash_u64(sha, ext.size);
    }

    std::vector<uint32_t> active;
    active.reserve(im.slots.size());
    for (size_t i = 0; i < im.slots.size(); ++i) {
        if (im.slots[i].active) {
            active.push_back(static_cast<uint32_t>(i));
        }
    }
    std::sort(active.begin(), active.end(),
              [&im](uint32_t lhs, uint32_t rhs) {
                  const auto & a = im.slots[lhs];
                  const auto & b = im.slots[rhs];
                  if (a.offset != b.offset) {
                      return a.offset < b.offset;
                  }
                  return lhs < rhs;
              });
    hash_u64(sha, static_cast<uint64_t>(active.size()));
    for (uint32_t idx : active) {
        const auto & slot = im.slots[idx];
        hash_u64(sha, static_cast<uint64_t>(idx + 1));
        hash_u64(sha, slot.generation);
        hash_str(sha, slot.owner_key);
        hash_u64(sha, slot.offset);
        hash_u64(sha, slot.reserved);
        hash_u64(sha, slot.committed);
        hash_u64(sha, slot.checksum);
        if (slot.committed > 0) {
            sha.update(im.backing.data() + slot.offset,
                       static_cast<size_t>(slot.committed));
        }
    }
    return sha.hex();
}

std::string compute_trace_digest(const KvArenaImpl & im) {
    Sha256 sha;
    sha.update(im.trace);
    return sha.hex();
}

} // namespace

// ---------------------------------------------------------------------------
// Construction / move
// ---------------------------------------------------------------------------

KvArena::KvArena(const ArenaConfig & config)
    : impl_(new KvArenaImpl()) {
    impl_->cfg = config;
    impl_->config_outcome = validate_config(config);
    if (impl_->config_outcome.ok()) {
        impl_->valid_config = true;
        impl_->backing.assign(static_cast<size_t>(config.capacity_bytes), 0);
        impl_->free_extents.push_back(
            KvArenaImpl::Extent{0, config.capacity_bytes});
    }
}

KvArena::~KvArena() = default;

KvArena::KvArena(KvArena && other) noexcept = default;
KvArena & KvArena::operator=(KvArena && other) noexcept = default;

ArenaOutcome KvArena::config_status() const {
    return impl_->config_outcome;
}

const ArenaConfig & KvArena::config() const {
    return impl_->cfg;
}

// ---------------------------------------------------------------------------
// reserve / commit / grow / shrink / free
// ---------------------------------------------------------------------------

ReserveReceipt KvArena::reserve(const ArenaOwner & owner, uint64_t bytes) {
    ReserveReceipt receipt;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    ++im.reserve_calls;
    const std::string args = "owner=" + owner.canonical() +
                             " bytes=" + std::to_string(bytes);
    if (im.poisoned) {
        receipt.outcome = fail_op(im, ArenaCode::Tamper, "poisoned", "reserve", args);
        return receipt;
    }
    if (!valid_owner(owner)) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "owner",
                                  "reserve", args);
        return receipt;
    }
    if (bytes == 0) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "size-zero",
                                  "reserve", args);
        return receipt;
    }
    uint64_t aligned = 0;
    if (!round_up_pow2(bytes, im.cfg.page_size, aligned)) {
        receipt.outcome = fail_op(im, ArenaCode::Overflow, "size",
                                  "reserve", args);
        return receipt;
    }
    if (bytes > effective_max_block(im.cfg)) {
        receipt.outcome = fail_op(im, ArenaCode::LimitExceeded, "block-size",
                                  "reserve", args);
        return receipt;
    }
    if (aligned > im.cfg.capacity_bytes) {
        receipt.outcome = fail_op(im, ArenaCode::OutOfMemory, "capacity",
                                  "reserve", args);
        return receipt;
    }

    const std::string key = owner.canonical();
    const uint64_t s_used = map_get(im.session_used, key);
    const uint64_t s_quota = session_quota_of(im, key);
    if (exceeds(s_used, aligned, s_quota)) {
        receipt.outcome = fail_op(im, ArenaCode::QuotaExceeded, "session",
                                  "reserve", args);
        return receipt;
    }
    const uint64_t t_used = map_get(im.tenant_used, owner.tenant);
    const uint64_t t_quota = tenant_quota_of(im, owner.tenant);
    if (exceeds(t_used, aligned, t_quota)) {
        receipt.outcome = fail_op(im, ArenaCode::QuotaExceeded, "tenant",
                                  "reserve", args);
        return receipt;
    }
    if (exceeds(im.reserved_bytes, aligned, im.cfg.capacity_bytes)) {
        receipt.outcome = fail_op(im, ArenaCode::OutOfMemory, "capacity",
                                  "reserve", args);
        return receipt;
    }

    size_t reuse_index = 0;
    bool append = false;
    if (!plan_slot(im, reuse_index, append)) {
        receipt.outcome = fail_op(im, ArenaCode::LimitExceeded, "blocks",
                                  "reserve", args);
        return receipt;
    }
    const size_t fit = find_best_fit(im, aligned);
    if (fit == im.free_extents.size()) {
        receipt.outcome = fail_op(im, ArenaCode::OutOfMemory, "fragmented",
                                  "reserve", args);
        return receipt;
    }
    const uint64_t offset = consume_extent(im, fit, aligned);
    const BlockHandle handle = install_slot(im, reuse_index, append, key,
                                            owner.tenant, offset, aligned);
    usage_add(im.session_used, key, aligned);
    usage_add(im.tenant_used, owner.tenant, aligned);
    im.reserved_bytes += aligned;
    if (im.reserved_bytes > im.peak_reserved_bytes) {
        im.peak_reserved_bytes = im.reserved_bytes;
    }
    receipt.outcome = make_outcome(ArenaCode::Ok);
    receipt.handle = handle;
    receipt.offset = offset;
    receipt.reserved_bytes = aligned;
    log_ok(im, "reserve", args,
           "off=" + std::to_string(offset) +
               " res=" + std::to_string(aligned) +
               " h=" + std::to_string(handle.id) + ":" +
               std::to_string(handle.generation));
    return receipt;
}

BlockReceipt KvArena::commit(BlockHandle handle, uint64_t bytes) {
    BlockReceipt receipt;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    ++im.commit_calls;
    const std::string args = "h=" + std::to_string(handle.id) + ":" +
                             std::to_string(handle.generation) +
                             " bytes=" + std::to_string(bytes);
    if (im.poisoned) {
        receipt.outcome = fail_op(im, ArenaCode::Tamper, "poisoned", "commit", args);
        return receipt;
    }
    uint32_t idx = 0;
    const ArenaOutcome handle_status = validate_handle(im, handle, idx);
    if (!handle_status.ok()) {
        receipt.outcome = fail_op(im, handle_status.code, "", "commit", args);
        return receipt;
    }
    if (bytes == 0) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "size-zero",
                                  "commit", args);
        return receipt;
    }
    uint64_t target = 0;
    if (!round_up_pow2(bytes, im.cfg.page_size, target)) {
        receipt.outcome = fail_op(im, ArenaCode::Overflow, "size",
                                  "commit", args);
        return receipt;
    }
    KvArenaImpl::Slot & slot = im.slots[idx];
    if (target > slot.reserved) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument,
                                  "commit-exceeds-reserved", "commit", args);
        return receipt;
    }
    receipt.handle = handle;
    receipt.offset = slot.offset;
    receipt.reserved_bytes = slot.reserved;
    if (target <= slot.committed) {
        receipt.outcome = make_outcome(ArenaCode::Ok);
        receipt.committed_bytes = slot.committed;
        log_ok(im, "commit", args, "noop=1");
        return receipt;
    }
    const uint64_t old_committed = slot.committed;
    if (target > old_committed) {
        std::memset(im.backing.data() + slot.offset + old_committed, 0,
                    static_cast<size_t>(target - old_committed));
    }
    slot.committed = target;
    im.committed_bytes += target - old_committed;
    if (im.committed_bytes > im.peak_committed_bytes) {
        im.peak_committed_bytes = im.committed_bytes;
    }
    recompute_checksum(im, slot);
    receipt.outcome = make_outcome(ArenaCode::Ok);
    receipt.committed_bytes = slot.committed;
    log_ok(im, "commit", args,
           "off=" + std::to_string(slot.offset) +
               " comm=" + std::to_string(slot.committed));
    return receipt;
}

BlockReceipt KvArena::grow(BlockHandle handle, uint64_t new_size) {
    BlockReceipt receipt;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    ++im.grow_calls;
    const std::string args = "h=" + std::to_string(handle.id) + ":" +
                             std::to_string(handle.generation) +
                             " size=" + std::to_string(new_size);
    if (im.poisoned) {
        receipt.outcome = fail_op(im, ArenaCode::Tamper, "poisoned", "grow", args);
        return receipt;
    }
    uint32_t idx = 0;
    const ArenaOutcome handle_status = validate_handle(im, handle, idx);
    if (!handle_status.ok()) {
        receipt.outcome = fail_op(im, handle_status.code, "", "grow", args);
        return receipt;
    }
    if (new_size == 0) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "size-zero",
                                  "grow", args);
        return receipt;
    }
    uint64_t target = 0;
    if (!round_up_pow2(new_size, im.cfg.page_size, target)) {
        receipt.outcome = fail_op(im, ArenaCode::Overflow, "size", "grow", args);
        return receipt;
    }
    KvArenaImpl::Slot & slot = im.slots[idx];
    if (target <= slot.committed) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "not-growth",
                                  "grow", args);
        return receipt;
    }
    if (new_size > effective_max_block(im.cfg)) {
        receipt.outcome = fail_op(im, ArenaCode::LimitExceeded, "block-size",
                                  "grow", args);
        return receipt;
    }
    const uint64_t new_reserved = std::max(slot.reserved, target);
    const uint64_t delta_reserved = new_reserved - slot.reserved;
    if (delta_reserved > 0) {
        const std::string key = slot.owner_key;
        const uint64_t s_quota = session_quota_of(im, key);
        if (exceeds(map_get(im.session_used, key), delta_reserved, s_quota)) {
            receipt.outcome = fail_op(im, ArenaCode::QuotaExceeded, "session",
                                      "grow", args);
            return receipt;
        }
        const uint64_t t_quota = tenant_quota_of(im, slot.tenant);
        if (exceeds(map_get(im.tenant_used, slot.tenant), delta_reserved, t_quota)) {
            receipt.outcome = fail_op(im, ArenaCode::QuotaExceeded, "tenant",
                                      "grow", args);
            return receipt;
        }
        if (exceeds(im.reserved_bytes, delta_reserved, im.cfg.capacity_bytes)) {
            receipt.outcome = fail_op(im, ArenaCode::OutOfMemory, "capacity",
                                      "grow", args);
            return receipt;
        }
    }

    const uint64_t old_offset = slot.offset;
    const uint64_t old_committed = slot.committed;
    bool relocated = false;
    if (delta_reserved > 0) {
        if (consume_leading(im, slot.offset + slot.reserved, delta_reserved)) {
            slot.reserved = new_reserved;
        } else {
            const size_t fit = find_best_fit(im, new_reserved);
            if (fit == im.free_extents.size()) {
                receipt.outcome = fail_op(im, ArenaCode::OutOfMemory,
                                          "fragmented", "grow", args);
                return receipt;
            }
            const uint64_t new_offset = consume_extent(im, fit, new_reserved);
            if (old_committed > 0) {
                std::memmove(im.backing.data() + new_offset,
                             im.backing.data() + old_offset,
                             static_cast<size_t>(old_committed));
            }
            if (target > old_committed) {
                std::memset(im.backing.data() + new_offset + old_committed, 0,
                            static_cast<size_t>(target - old_committed));
            }
            add_free_extent(im, old_offset, slot.reserved);
            slot.offset = new_offset;
            slot.reserved = new_reserved;
            relocated = true;
        }
        im.reserved_bytes += delta_reserved;
        if (im.reserved_bytes > im.peak_reserved_bytes) {
            im.peak_reserved_bytes = im.reserved_bytes;
        }
        usage_add(im.session_used, slot.owner_key, delta_reserved);
        usage_add(im.tenant_used, slot.tenant, delta_reserved);
    } else if (target > old_committed) {
        std::memset(im.backing.data() + slot.offset + old_committed, 0,
                    static_cast<size_t>(target - old_committed));
    }
    // In-place extension still needs zero-fill of newly committed bytes.
    if (!relocated && delta_reserved > 0 && target > old_committed) {
        std::memset(im.backing.data() + slot.offset + old_committed, 0,
                    static_cast<size_t>(target - old_committed));
    }
    slot.committed = target;
    im.committed_bytes += target - old_committed;
    if (im.committed_bytes > im.peak_committed_bytes) {
        im.peak_committed_bytes = im.committed_bytes;
    }
    recompute_checksum(im, slot);

    receipt.outcome = make_outcome(ArenaCode::Ok);
    receipt.handle = handle;
    receipt.offset = slot.offset;
    receipt.reserved_bytes = slot.reserved;
    receipt.committed_bytes = slot.committed;
    receipt.charge_delta = delta_reserved;
    receipt.old_offset = old_offset;
    receipt.relocated = relocated;
    log_ok(im, "grow", args,
           "off=" + std::to_string(slot.offset) +
               " res=" + std::to_string(slot.reserved) +
               " comm=" + std::to_string(slot.committed) +
               " delta=" + std::to_string(delta_reserved) +
               " reloc=" + (relocated ? "1" : "0"));
    return receipt;
}

BlockReceipt KvArena::shrink(BlockHandle handle, uint64_t new_size) {
    BlockReceipt receipt;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    ++im.shrink_calls;
    const std::string args = "h=" + std::to_string(handle.id) + ":" +
                             std::to_string(handle.generation) +
                             " size=" + std::to_string(new_size);
    if (im.poisoned) {
        receipt.outcome = fail_op(im, ArenaCode::Tamper, "poisoned", "shrink", args);
        return receipt;
    }
    uint32_t idx = 0;
    const ArenaOutcome handle_status = validate_handle(im, handle, idx);
    if (!handle_status.ok()) {
        receipt.outcome = fail_op(im, handle_status.code, "", "shrink", args);
        return receipt;
    }
    KvArenaImpl::Slot & slot = im.slots[idx];
    if (new_size >= slot.committed) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "not-shrink",
                                  "shrink", args);
        return receipt;
    }
    uint64_t target = 0;
    if (!round_up_pow2(new_size, im.cfg.page_size, target)) {
        receipt.outcome = fail_op(im, ArenaCode::Overflow, "size", "shrink", args);
        return receipt;
    }
    receipt.handle = handle;
    receipt.offset = slot.offset;
    receipt.reserved_bytes = slot.reserved;
    const uint64_t old_committed = slot.committed;
    if (target < old_committed) {
        std::memset(im.backing.data() + slot.offset + target, 0,
                    static_cast<size_t>(old_committed - target));
        slot.committed = target;
        im.committed_bytes -= old_committed - target;
        recompute_checksum(im, slot);
    }
    receipt.outcome = make_outcome(ArenaCode::Ok);
    receipt.committed_bytes = slot.committed;
    log_ok(im, "shrink", args,
           "comm=" + std::to_string(slot.committed) +
               " res=" + std::to_string(slot.reserved));
    return receipt;
}

FreeReceipt KvArena::free(BlockHandle handle) {
    FreeReceipt receipt;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    ++im.free_calls;
    const std::string args = "h=" + std::to_string(handle.id) + ":" +
                             std::to_string(handle.generation);
    if (im.poisoned) {
        receipt.outcome = fail_op(im, ArenaCode::Tamper, "poisoned", "free", args);
        return receipt;
    }
    uint32_t idx = 0;
    const ArenaOutcome handle_status = validate_handle(im, handle, idx);
    if (!handle_status.ok()) {
        receipt.outcome = fail_op(im, handle_status.code, "", "free", args);
        return receipt;
    }
    KvArenaImpl::Slot & slot = im.slots[idx];
    const uint64_t old_offset = slot.offset;
    const uint64_t old_reserved = slot.reserved;
    const uint64_t old_committed = slot.committed;
    const std::string key = slot.owner_key;
    const std::string tenant = slot.tenant;
    slot.active = false;
    slot.owner_key.clear();
    slot.tenant.clear();
    slot.offset = 0;
    slot.reserved = 0;
    slot.committed = 0;
    slot.checksum = 14695981039346656037ull;
    add_free_extent(im, old_offset, old_reserved);
    usage_sub(im.session_used, key, old_reserved);
    usage_sub(im.tenant_used, tenant, old_reserved);
    im.reserved_bytes -= old_reserved;
    im.committed_bytes -= old_committed;
    receipt.outcome = make_outcome(ArenaCode::Ok);
    receipt.offset = old_offset;
    receipt.released_bytes = old_reserved;
    receipt.free_extents = static_cast<uint32_t>(im.free_extents.size());
    receipt.largest_free_extent = largest_free_extent(im);
    log_ok(im, "free", args,
           "off=" + std::to_string(old_offset) +
               " rel=" + std::to_string(old_reserved) +
               " ext=" + std::to_string(im.free_extents.size()) +
               " largest=" + std::to_string(receipt.largest_free_extent));
    return receipt;
}

// ---------------------------------------------------------------------------
// data access
// ---------------------------------------------------------------------------

WriteReceipt KvArena::write(BlockHandle handle, uint64_t offset,
                            const uint8_t * data, uint64_t len) {
    WriteReceipt receipt;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    ++im.write_calls;
    const std::string args = "h=" + std::to_string(handle.id) + ":" +
                             std::to_string(handle.generation) +
                             " off=" + std::to_string(offset) +
                             " len=" + std::to_string(len);
    if (im.poisoned) {
        receipt.outcome = fail_op(im, ArenaCode::Tamper, "poisoned", "write", args);
        return receipt;
    }
    uint32_t idx = 0;
    const ArenaOutcome handle_status = validate_handle(im, handle, idx);
    if (!handle_status.ok()) {
        receipt.outcome = fail_op(im, handle_status.code, "", "write", args);
        return receipt;
    }
    if (data == nullptr || len == 0) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "data",
                                  "write", args);
        return receipt;
    }
    KvArenaImpl::Slot & slot = im.slots[idx];
    if (offset > slot.committed || len > slot.committed - offset) {
        receipt.outcome = fail_op(im, ArenaCode::InvalidArgument, "range",
                                  "write", args);
        return receipt;
    }
    std::memcpy(im.backing.data() + slot.offset + offset, data,
                static_cast<size_t>(len));
    recompute_checksum(im, slot);
    receipt.outcome = make_outcome(ArenaCode::Ok);
    receipt.bytes_written = len;
    receipt.checksum = slot.checksum;
    log_ok(im, "write", args,
           "csum=" + std::to_string(slot.checksum));
    return receipt;
}

ReadReceipt KvArena::read(BlockHandle handle) const {
    ReadReceipt receipt;
    const KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    if (im.poisoned) {
        receipt.outcome = make_outcome(ArenaCode::Tamper, "poisoned");
        return receipt;
    }
    uint32_t idx = 0;
    const ArenaOutcome handle_status = validate_handle(im, handle, idx);
    if (!handle_status.ok()) {
        receipt.outcome = handle_status;
        return receipt;
    }
    const KvArenaImpl::Slot & slot = im.slots[idx];
    if (slot.committed == 0) {
        receipt.outcome = make_outcome(ArenaCode::Uncommitted);
        return receipt;
    }
    const uint8_t * begin = im.backing.data() + slot.offset;
    receipt.data.assign(begin, begin + slot.committed);
    receipt.outcome = make_outcome(ArenaCode::Ok);
    return receipt;
}

BlockInfo KvArena::info(BlockHandle handle) const {
    BlockInfo info_out;
    const KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        info_out.outcome = im.config_outcome;
        return info_out;
    }
    if (handle.id == 0 || handle.generation == 0 ||
        handle.id > im.slots.size()) {
        info_out.outcome = make_outcome(ArenaCode::InvalidHandle);
        return info_out;
    }
    const KvArenaImpl::Slot & slot = im.slots[handle.id - 1];
    if (!slot.used) {
        info_out.outcome = make_outcome(ArenaCode::InvalidHandle);
        return info_out;
    }
    if (slot.generation != handle.generation) {
        info_out.outcome = make_outcome(ArenaCode::StaleHandle);
        return info_out;
    }
    if (!slot.active) {
        info_out.outcome = make_outcome(ArenaCode::NotFound);
        return info_out;
    }
    info_out.outcome = make_outcome(ArenaCode::Ok);
    info_out.handle = handle;
    info_out.owner = slot.owner_key;
    info_out.offset = slot.offset;
    info_out.reserved_bytes = slot.reserved;
    info_out.committed_bytes = slot.committed;
    info_out.content_checksum = slot.checksum;
    info_out.active = true;
    info_out.has_data = slot.committed > 0;
    return info_out;
}

// ---------------------------------------------------------------------------
// compaction
// ---------------------------------------------------------------------------

CompactionReceipt KvArena::compact() {
    CompactionReceipt receipt;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        receipt.outcome = im.config_outcome;
        return receipt;
    }
    const std::string args = "ext_before=" +
                             std::to_string(im.free_extents.size());
    if (im.poisoned) {
        ++im.compact_calls;
        receipt.outcome = fail_op(im, ArenaCode::Tamper, "poisoned", "compact", args);
        return receipt;
    }
    receipt.digest_before = compute_state_digest(im);
    ++im.compact_calls;
    receipt.free_extents_before = static_cast<uint32_t>(im.free_extents.size());

    std::vector<uint32_t> active;
    active.reserve(im.slots.size());
    uint64_t total_reserved = 0;
    for (size_t i = 0; i < im.slots.size(); ++i) {
        if (im.slots[i].active) {
            active.push_back(static_cast<uint32_t>(i));
            const uint64_t r = im.slots[i].reserved;
            if (r == 0 || r > im.cfg.capacity_bytes - total_reserved) {
                im.poisoned = true;
                ++im.tamper_events;
                receipt.outcome = make_outcome(ArenaCode::Tamper,
                                               "metadata-invariant");
                log_line(im, "compact " + args + " -> RED:tamper:metadata-invariant");
                return receipt;
            }
            total_reserved += r;
        }
    }
    std::sort(active.begin(), active.end(),
              [&im](uint32_t lhs, uint32_t rhs) {
                  const auto & a = im.slots[lhs];
                  const auto & b = im.slots[rhs];
                  if (a.offset != b.offset) {
                      return a.offset < b.offset;
                  }
                  return lhs < rhs;
              });

    uint64_t cursor = 0;
    uint64_t bytes_copied = 0;
    for (uint32_t idx : active) {
        KvArenaImpl::Slot & slot = im.slots[idx];
        const uint64_t new_offset = cursor;
        const uint64_t old_offset = slot.offset;
        if (new_offset != old_offset) {
            if (slot.committed > 0) {
                std::memmove(im.backing.data() + new_offset,
                             im.backing.data() + old_offset,
                             static_cast<size_t>(slot.committed));
            }
            if (slot.reserved > slot.committed) {
                std::memset(im.backing.data() + new_offset + slot.committed, 0,
                            static_cast<size_t>(slot.reserved - slot.committed));
            }
            MovedBlock moved;
            moved.id = idx + 1;
            moved.old_offset = old_offset;
            moved.new_offset = new_offset;
            moved.reserved_bytes = slot.reserved;
            moved.copied_bytes = slot.committed;
            receipt.moves.push_back(moved);
            bytes_copied += slot.committed;
            slot.offset = new_offset;
        }
        cursor += slot.reserved;
    }
    im.free_extents.clear();
    if (cursor < im.cfg.capacity_bytes) {
        im.free_extents.push_back(
            KvArenaImpl::Extent{cursor, im.cfg.capacity_bytes - cursor});
    }
    receipt.outcome = make_outcome(ArenaCode::Ok);
    receipt.blocks_moved = static_cast<uint64_t>(receipt.moves.size());
    receipt.bytes_copied = bytes_copied;
    receipt.free_extents_after = static_cast<uint32_t>(im.free_extents.size());
    receipt.free_bytes_after = im.cfg.capacity_bytes - cursor;
    im.blocks_moved_total += receipt.blocks_moved;
    im.bytes_compacted_total += bytes_copied;
    receipt.digest_after = compute_state_digest(im);
    log_ok(im, "compact", args,
           "moved=" + std::to_string(receipt.blocks_moved) +
               " bytes=" + std::to_string(bytes_copied) +
               " ext_after=" + std::to_string(im.free_extents.size()));
    return receipt;
}

// ---------------------------------------------------------------------------
// integrity / telemetry / receipts
// ---------------------------------------------------------------------------

IntegrityReport KvArena::verify_integrity() {
    IntegrityReport report;
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        report.outcome = im.config_outcome;
        return report;
    }
    bool bad = false;
    const auto fail = [&bad]() { bad = true; };

    std::vector<uint32_t> active;
    active.reserve(im.slots.size());
    std::map<std::string, uint64_t> expected_session;
    std::map<std::string, uint64_t> expected_tenant;
    uint64_t sum_reserved = 0;
    uint64_t sum_committed = 0;
    uint64_t bytes_checked = 0;

    for (size_t i = 0; i < im.slots.size(); ++i) {
        const KvArenaImpl::Slot & slot = im.slots[i];
        if (!slot.active) {
            continue;
        }
        active.push_back(static_cast<uint32_t>(i));
        if (slot.generation == 0 ||
            slot.reserved == 0 ||
            slot.reserved % im.cfg.page_size != 0 ||
            slot.committed > slot.reserved ||
            slot.committed % im.cfg.page_size != 0 ||
            slot.offset % im.cfg.alignment != 0 ||
            slot.offset % im.cfg.page_size != 0 ||
            slot.offset > im.cfg.capacity_bytes ||
            slot.reserved > im.cfg.capacity_bytes - slot.offset) {
            fail();
            continue;
        }
        if (slot.reserved > im.cfg.capacity_bytes - sum_reserved) {
            fail();
        } else {
            sum_reserved += slot.reserved;
        }
        if (slot.committed > im.cfg.capacity_bytes - sum_committed) {
            fail();
        } else {
            sum_committed += slot.committed;
        }
        expected_session[slot.owner_key] += slot.reserved;
        expected_tenant[slot.tenant] += slot.reserved;
        if (slot.committed > 0) {
            const uint64_t actual = checksum_bytes(
                im.backing.data() + slot.offset, slot.committed);
            if (actual != slot.checksum) {
                fail();
            }
            bytes_checked += slot.committed;
        }
    }

    std::sort(active.begin(), active.end(),
              [&im](uint32_t lhs, uint32_t rhs) {
                  const auto & a = im.slots[lhs];
                  const auto & b = im.slots[rhs];
                  if (a.offset != b.offset) {
                      return a.offset < b.offset;
                  }
                  return lhs < rhs;
              });
    uint64_t prev_end = 0;
    bool first = true;
    for (uint32_t idx : active) {
        const auto & slot = im.slots[idx];
        if (!first && slot.offset < prev_end) {
            fail();
        }
        if (slot.offset > im.cfg.capacity_bytes ||
            slot.reserved > im.cfg.capacity_bytes - slot.offset) {
            fail();
        } else {
            prev_end = slot.offset + slot.reserved;
        }
        first = false;
    }

    uint64_t sum_free = 0;
    uint64_t prev_free_end = 0;
    bool first_free = true;
    for (const auto & ext : im.free_extents) {
        if (ext.size == 0 || ext.offset % im.cfg.page_size != 0 ||
            ext.size % im.cfg.page_size != 0 ||
            ext.offset > im.cfg.capacity_bytes ||
            ext.size > im.cfg.capacity_bytes - ext.offset) {
            fail();
            continue;
        }
        if (!first_free && ext.offset <= prev_free_end) {
            fail();
        }
        if (ext.size > im.cfg.capacity_bytes - sum_free) {
            fail();
        } else {
            sum_free += ext.size;
        }
        prev_free_end = ext.offset + ext.size;
        first_free = false;
    }
    if (sum_free > im.cfg.capacity_bytes ||
        sum_reserved != im.cfg.capacity_bytes - sum_free) {
        fail();
    }
    // Extents and active blocks must be disjoint.
    size_t ai = 0;
    size_t fi = 0;
    while (ai < active.size() && fi < im.free_extents.size()) {
        const auto & slot = im.slots[active[ai]];
        const auto & ext = im.free_extents[fi];
        const uint64_t a_end = slot.offset + slot.reserved;
        const uint64_t f_end = ext.offset + ext.size;
        if (slot.offset < f_end && ext.offset < a_end) {
            fail();
            break;
        }
        if (a_end <= ext.offset) {
            ++ai;
        } else {
            ++fi;
        }
    }
    if (sum_reserved != im.reserved_bytes ||
        sum_committed != im.committed_bytes) {
        fail();
    }
    if (expected_session != im.session_used ||
        expected_tenant != im.tenant_used) {
        fail();
    }

    report.active_blocks = static_cast<uint64_t>(active.size());
    report.bytes_checked = bytes_checked;
    if (bad) {
        im.poisoned = true;
        ++im.tamper_events;
        report.outcome = make_outcome(ArenaCode::Tamper);
        report.tamper_events = im.tamper_events;
        report.digest = compute_state_digest(im);
        log_line(im, "verify -> RED:tamper");
        return report;
    }
    report.outcome = make_outcome(ArenaCode::Ok);
    report.tamper_events = im.tamper_events;
    report.digest = compute_state_digest(im);
    return report;
}

ArenaTelemetry KvArena::telemetry() const {
    ArenaTelemetry out;
    const KvArenaImpl & im = *impl_;
    out.capacity_bytes = im.cfg.capacity_bytes;
    out.page_size = im.cfg.page_size;
    out.alignment = im.cfg.alignment;
    out.effective_max_block_bytes = effective_max_block(im.cfg);
    out.max_blocks = im.cfg.max_blocks;
    out.poisoned = im.poisoned;
    out.tamper_events = im.tamper_events;
    if (!im.valid_config) {
        out.outcome = im.config_outcome;
        return out;
    }
    out.reserved_bytes = im.reserved_bytes;
    out.committed_bytes = im.committed_bytes;
    out.free_bytes = im.cfg.capacity_bytes - im.reserved_bytes;
    out.peak_reserved_bytes = im.peak_reserved_bytes;
    out.peak_committed_bytes = im.peak_committed_bytes;
    for (const auto & slot : im.slots) {
        if (!slot.active) {
            continue;
        }
        ++out.active_blocks;
        if (slot.committed > 0) {
            ++out.committed_blocks;
        } else {
            ++out.reserved_uncommitted_blocks;
        }
    }
    out.free_extents = static_cast<uint64_t>(im.free_extents.size());
    out.largest_free_extent = largest_free_extent(im);
    if (im.cfg.capacity_bytes > 0) {
        out.occupancy_ppm =
            (im.reserved_bytes * 1000000ull) / im.cfg.capacity_bytes;
        out.committed_ppm =
            (im.committed_bytes * 1000000ull) / im.cfg.capacity_bytes;
    }
    if (out.free_bytes > 0 && out.largest_free_extent <= out.free_bytes) {
        out.fragmentation_ppm =
            ((out.free_bytes - out.largest_free_extent) * 1000000ull) /
            out.free_bytes;
    }
    out.reserve_calls = im.reserve_calls;
    out.commit_calls = im.commit_calls;
    out.grow_calls = im.grow_calls;
    out.shrink_calls = im.shrink_calls;
    out.write_calls = im.write_calls;
    out.free_calls = im.free_calls;
    out.compact_calls = im.compact_calls;
    out.failed_allocations = im.failed_allocations;
    out.oom_rejections = im.oom_rejections;
    out.quota_rejections = im.quota_rejections;
    out.limit_rejections = im.limit_rejections;
    out.stale_handle_rejects = im.stale_handle_rejects;
    out.double_free_rejects = im.double_free_rejects;
    out.invalid_handle_rejects = im.invalid_handle_rejects;
    out.blocks_moved_total = im.blocks_moved_total;
    out.bytes_compacted_total = im.bytes_compacted_total;
    out.tamper_events = im.tamper_events;
    out.outcome = im.poisoned ? make_outcome(ArenaCode::Tamper, "poisoned")
                              : make_outcome(ArenaCode::Ok);
    return out;
}

OwnerUsage KvArena::owner_usage(const ArenaOwner & owner) const {
    OwnerUsage out;
    const KvArenaImpl & im = *impl_;
    out.owner = owner;
    if (!im.valid_config) {
        out.outcome = im.config_outcome;
        return out;
    }
    if (!valid_owner(owner)) {
        out.outcome = make_outcome(ArenaCode::InvalidArgument, "owner");
        return out;
    }
    const std::string key = owner.canonical();
    out.session_used = map_get(im.session_used, key);
    out.session_quota = session_quota_of(im, key);
    out.tenant_used = map_get(im.tenant_used, owner.tenant);
    out.tenant_quota = tenant_quota_of(im, owner.tenant);
    out.global_used = im.reserved_bytes;
    out.global_quota = im.cfg.capacity_bytes;
    out.outcome = make_outcome(ArenaCode::Ok);
    return out;
}

ArenaOutcome KvArena::set_session_quota(const ArenaOwner & owner, uint64_t bytes) {
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        return im.config_outcome;
    }
    const std::string args = "owner=" + owner.canonical() +
                             " quota=" + std::to_string(bytes);
    if (im.poisoned) {
        return fail_op(im, ArenaCode::Tamper, "poisoned", "set_session_quota", args);
    }
    if (!valid_owner(owner)) {
        return fail_op(im, ArenaCode::InvalidArgument, "owner",
                       "set_session_quota", args);
    }
    if (bytes == 0) {
        return fail_op(im, ArenaCode::InvalidArgument, "quota-zero",
                       "set_session_quota", args);
    }
    im.session_quota_overrides[owner.canonical()] = bytes;
    log_ok(im, "set_session_quota", args);
    return make_outcome(ArenaCode::Ok);
}

ArenaOutcome KvArena::set_tenant_quota(const std::string & tenant, uint64_t bytes) {
    KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        return im.config_outcome;
    }
    const std::string args = "tenant=" + tenant +
                             " quota=" + std::to_string(bytes);
    if (im.poisoned) {
        return fail_op(im, ArenaCode::Tamper, "poisoned", "set_tenant_quota", args);
    }
    if (!valid_component(tenant)) {
        return fail_op(im, ArenaCode::InvalidArgument, "tenant",
                       "set_tenant_quota", args);
    }
    if (bytes == 0) {
        return fail_op(im, ArenaCode::InvalidArgument, "quota-zero",
                       "set_tenant_quota", args);
    }
    im.tenant_quota_overrides[tenant] = bytes;
    log_ok(im, "set_tenant_quota", args);
    return make_outcome(ArenaCode::Ok);
}

std::string KvArena::state_digest() const {
    return compute_state_digest(*impl_);
}

std::string KvArena::trace_digest() const {
    return compute_trace_digest(*impl_);
}

ArenaReceipt KvArena::receipt() const {
    ArenaReceipt out;
    const KvArenaImpl & im = *impl_;
    if (!im.valid_config) {
        out.outcome = im.config_outcome;
        return out;
    }
    const ArenaTelemetry t = telemetry();
    out.outcome = t.outcome;
    out.capacity_bytes = t.capacity_bytes;
    out.reserved_bytes = t.reserved_bytes;
    out.committed_bytes = t.committed_bytes;
    out.free_bytes = t.free_bytes;
    out.peak_reserved_bytes = t.peak_reserved_bytes;
    out.active_blocks = t.active_blocks;
    out.committed_blocks = t.committed_blocks;
    out.free_extents = t.free_extents;
    out.largest_free_extent = t.largest_free_extent;
    out.occupancy_ppm = t.occupancy_ppm;
    out.fragmentation_ppm = t.fragmentation_ppm;
    out.reserve_calls = t.reserve_calls;
    out.commit_calls = t.commit_calls;
    out.grow_calls = t.grow_calls;
    out.shrink_calls = t.shrink_calls;
    out.free_calls = t.free_calls;
    out.compact_calls = t.compact_calls;
    out.failed_allocations = t.failed_allocations;
    out.quota_rejections = t.quota_rejections;
    out.stale_handle_rejects = t.stale_handle_rejects;
    out.double_free_rejects = t.double_free_rejects;
    out.tamper_events = t.tamper_events;
    out.poisoned = t.poisoned;
    out.state_digest = compute_state_digest(im);
    out.trace_digest = compute_trace_digest(im);
    return out;
}

bool KvArena::debug_flip_backing_byte(uint64_t offset, uint8_t mask) {
    KvArenaImpl & im = *impl_;
    if (!im.valid_config || offset >= im.cfg.capacity_bytes) {
        return false;
    }
    im.backing[static_cast<size_t>(offset)] ^= mask;
    return true;
}

} // namespace kv_arena
} // namespace cyber_llama
