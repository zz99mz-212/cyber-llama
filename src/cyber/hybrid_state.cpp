// Clean-room deterministic hybrid recurrent state manager. See the header for
// the contract. Classical scalar CPU arithmetic only; C++17 standard library.

#include "cyber_llama/hybrid_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace hybrid_state {

namespace {

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), used for canonical digests and the JSON receipt.
// ---------------------------------------------------------------------------

const char * const kHexDigits = "0123456789abcdef";

std::string to_hex(const uint8_t * data, std::size_t len) {
    std::string out;
    out.resize(len * 2);
    for (std::size_t i = 0; i < len; ++i) {
        out[2 * i]     = kHexDigits[data[i] >> 4];
        out[2 * i + 1] = kHexDigits[data[i] & 0x0fu];
    }
    return out;
}

struct Sha256 {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t block[64] = {0};
    std::size_t fill = 0;

    Sha256() {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, unsigned n) {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t * p) {
        static const uint32_t k[64] = {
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

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const int j = 4 * i;
            w[i] = (static_cast<uint32_t>(p[j]) << 24) |
                   (static_cast<uint32_t>(p[j + 1]) << 16) |
                   (static_cast<uint32_t>(p[j + 2]) << 8) |
                   static_cast<uint32_t>(p[j + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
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

    void update(const void * data, std::size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total += static_cast<uint64_t>(len);
        while (len > 0) {
            const std::size_t take = std::min(len, sizeof(block) - fill);
            std::memcpy(block + fill, p, take);
            fill += take;
            p += take;
            len -= take;
            if (fill == sizeof(block)) {
                compress(block);
                fill = 0;
            }
        }
    }

    std::string final_hex() {
        const uint64_t bits = total * 8u;
        uint8_t pad[72] = {0};
        pad[0] = 0x80u;
        const std::size_t padlen = (fill < 56) ? (56 - fill) : (120 - fill);
        update(pad, padlen);
        uint8_t lenbuf[8];
        for (int i = 0; i < 8; ++i) {
            lenbuf[7 - i] =
                static_cast<uint8_t>((bits >> (8 * static_cast<unsigned>(i))) & 0xffu);
        }
        update(lenbuf, sizeof(lenbuf));
        uint8_t out[32];
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
        return to_hex(out, sizeof(out));
    }
};

std::string sha256_hex_impl(const void * data, std::size_t len) {
    Sha256 h;
    if (data != nullptr && len > 0) {
        h.update(data, len);
    }
    return h.final_hex();
}

// ---------------------------------------------------------------------------
// Finite-value guard (decodes F16/BF16 without changing stored bytes)
// ---------------------------------------------------------------------------

float half_to_float(uint16_t half) {
    const uint32_t sign = (static_cast<uint32_t>(half) >> 15) & 0x1u;
    uint32_t exp = (static_cast<uint32_t>(half) >> 10) & 0x1fu;
    uint32_t mant = static_cast<uint32_t>(half) & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_to_float(uint16_t bf) {
    const uint32_t bits = static_cast<uint32_t>(bf) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool finite_payload(DType dtype, const void * data, uint64_t bytes) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    if (dtype == DType::F32) {
        for (uint64_t i = 0; i + 4 <= bytes; i += 4) {
            float v;
            std::memcpy(&v, p + i, sizeof(v));
            if (!std::isfinite(v)) {
                return false;
            }
        }
        return true;
    }
    if (dtype == DType::F16 || dtype == DType::BF16) {
        for (uint64_t i = 0; i + 2 <= bytes; i += 2) {
            uint16_t h;
            std::memcpy(&h, p + i, sizeof(h));
            const float v = (dtype == DType::F16) ? half_to_float(h) : bf16_to_float(h);
            if (!std::isfinite(v)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Internal storage
// ---------------------------------------------------------------------------

// Immutable-by-convention committed payload. Mutations clone first (COW).
struct StateBuffer {
    std::vector<uint8_t> bytes;
};

struct FullKey {
    uint32_t session = 0;
    uint32_t hop = 0;
    uint32_t layer = 0;
    SlotKind kind = SlotKind::Conv;

    bool operator<(const FullKey & other) const {
        if (session != other.session) return session < other.session;
        if (hop != other.hop) return hop < other.hop;
        if (layer != other.layer) return layer < other.layer;
        return static_cast<int32_t>(kind) < static_cast<int32_t>(other.kind);
    }
};

struct SlotRec {
    DType dtype = DType::F32;
    Shape shape;
    uint64_t bytes = 0;
    std::shared_ptr<StateBuffer> committed;
    uint32_t generation = 0;
    std::string digest;

    std::shared_ptr<StateBuffer> pending;
    bool has_pending = false;
    uint32_t pending_pass = 0;
    uint32_t pending_n_passes = 0;
    uint32_t pending_stage = 0;
    uint32_t pending_n_stages = 0;

    bool has_committed_once = false;
    uint32_t last_commit_pass = 0;
    uint32_t last_commit_stage = 0;
};

struct SnapshotEntry {
    SlotKey key;
    DType dtype = DType::F32;
    Shape shape;
    uint64_t bytes = 0;
    std::shared_ptr<StateBuffer> buffer;
    uint32_t generation = 0;
    std::string digest;
};

struct SnapshotRec {
    uint32_t session = 0;
    std::vector<SnapshotEntry> entries; // sorted by SlotKey
    std::string digest;
};

struct SessionRec {
    uint32_t id = 0;
    uint64_t token = 0;
};

std::shared_ptr<StateBuffer> make_zero_buffer(uint64_t bytes) {
    auto buf = std::make_shared<StateBuffer>();
    buf->bytes.resize(static_cast<std::size_t>(bytes), 0);
    return buf;
}

uint64_t saturating_add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) {
        return UINT64_MAX;
    }
    return a + b;
}

} // namespace

// ---------------------------------------------------------------------------
// Public free functions
// ---------------------------------------------------------------------------

std::size_t dtype_element_size(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:  return 4;
        case DType::F16:  return 2;
        case DType::BF16: return 2;
    }
    return 0;
}

const char * dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:  return "f32";
        case DType::F16:  return "f16";
        case DType::BF16: return "bf16";
    }
    return "invalid";
}

bool dtype_valid(DType dtype) noexcept {
    return dtype_element_size(dtype) != 0;
}

const char * slot_kind_name(SlotKind kind) noexcept {
    switch (kind) {
        case SlotKind::Conv:        return "conv";
        case SlotKind::Ssm:         return "ssm";
        case SlotKind::KvAttention: return "kv";
    }
    return "invalid";
}

bool slot_kind_valid(SlotKind kind) noexcept {
    switch (kind) {
        case SlotKind::Conv:
        case SlotKind::Ssm:
        case SlotKind::KvAttention:
            return true;
    }
    return false;
}

const char * state_code_reason(StateCode code) noexcept {
    switch (code) {
        case StateCode::Ok:               return "OK";
        case StateCode::InvalidArgument:  return "NODATA:invalid-argument";
        case StateCode::NotFound:         return "NODATA:not-found";
        case StateCode::ShapeMismatch:    return "RED:shape-mismatch";
        case StateCode::DtypeMismatch:    return "RED:dtype-mismatch";
        case StateCode::NonFinite:        return "RED:non-finite";
        case StateCode::CapacityExceeded: return "RED:capacity-exceeded";
        case StateCode::BudgetExceeded:   return "RED:budget-exceeded";
        case StateCode::ForbiddenCommit:  return "RED:forbidden-commit";
        case StateCode::AlreadyCommitted: return "RED:commit-duplicate";
        case StateCode::Tamper:           return "RED:tamper";
        case StateCode::Leaked:           return "RED:cross-session-leak";
        case StateCode::Conflict:         return "RED:conflict";
    }
    return "NODATA:unknown-code";
}

bool Shape::valid() const noexcept {
    if (dims.empty()) {
        return false;
    }
    for (const int64_t d : dims) {
        if (d <= 0) {
            return false;
        }
    }
    return element_count() != 0;
}

uint64_t Shape::element_count() const noexcept {
    if (dims.empty()) {
        return 0;
    }
    uint64_t total = 1;
    for (const int64_t d : dims) {
        if (d <= 0) {
            return 0;
        }
        const uint64_t u = static_cast<uint64_t>(d);
        if (total > UINT64_MAX / u) {
            return 0;
        }
        total *= u;
    }
    return total;
}

bool Shape::byte_size(DType dtype, uint64_t & out_bytes) const noexcept {
    const uint64_t elems = element_count();
    const std::size_t elem_size = dtype_element_size(dtype);
    if (elems == 0 || elem_size == 0) {
        return false;
    }
    const uint64_t es = static_cast<uint64_t>(elem_size);
    if (elems > UINT64_MAX / es) {
        return false;
    }
    out_bytes = elems * es;
    return true;
}

std::string Shape::canonical() const {
    std::string out = "[";
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i != 0) {
            out += ',';
        }
        out += std::to_string(dims[i]);
    }
    out += ']';
    return out;
}

bool SlotKey::operator<(const SlotKey & other) const noexcept {
    if (hop != other.hop) return hop < other.hop;
    if (layer != other.layer) return layer < other.layer;
    return static_cast<int32_t>(kind) < static_cast<int32_t>(other.kind);
}

bool SlotKey::operator==(const SlotKey & other) const noexcept {
    return hop == other.hop && layer == other.layer && kind == other.kind;
}

std::string SlotKey::canonical() const {
    return "hop=" + std::to_string(hop) + "/layer=" + std::to_string(layer) +
           "/kind=" + std::string(slot_kind_name(kind));
}

bool CommitHook::well_formed() const noexcept {
    return n_passes > 0 && n_stages > 0 && pass < n_passes && stage < n_stages;
}

bool CommitHook::is_final() const noexcept {
    return well_formed() && pass == n_passes - 1 && stage == n_stages - 1;
}

std::string CommitHook::canonical() const {
    return "pass=" + std::to_string(pass) + "/" + std::to_string(n_passes) +
           "/stage=" + std::to_string(stage) + "/" + std::to_string(n_stages);
}

// ---------------------------------------------------------------------------
// Manager implementation
// ---------------------------------------------------------------------------

struct HybridStateManager::Impl {
    HybridStateConfig config;
    std::map<uint32_t, SessionRec> sessions;
    std::map<FullKey, SlotRec> slots;
    std::map<uint64_t, SnapshotRec> snapshots;
    uint64_t next_snapshot_id = 1;
    HybridStats stats;

    explicit Impl(HybridStateConfig cfg) : config(cfg) {}

    // ---- access -----------------------------------------------------------
    StateCode resolve(const SessionAccess & access, SessionRec *& out) {
        out = nullptr;
        if (access.token == 0) {
            return StateCode::InvalidArgument;
        }
        const auto it = sessions.find(access.session);
        if (it == sessions.end()) {
            return StateCode::NotFound;
        }
        if (it->second.token != access.token) {
            ++stats.leak_rejections;
            return StateCode::Leaked;
        }
        out = &it->second;
        return StateCode::Ok;
    }

    StateCode resolve_const(const SessionAccess & access, const SessionRec *& out) const {
        out = nullptr;
        if (access.token == 0) {
            return StateCode::InvalidArgument;
        }
        const auto it = sessions.find(access.session);
        if (it == sessions.end()) {
            return StateCode::NotFound;
        }
        if (it->second.token != access.token) {
            return StateCode::Leaked;
        }
        out = &it->second;
        return StateCode::Ok;
    }

    bool token_in_use(uint64_t token, uint32_t except_session) const {
        for (const auto & kv : sessions) {
            if (kv.first != except_session && kv.second.token == token) {
                return true;
            }
        }
        return false;
    }

    // ---- accounting -------------------------------------------------------
    uint64_t live_unique_bytes() const {
        std::set<const StateBuffer *> seen;
        uint64_t total = 0;
        const auto add = [&](const std::shared_ptr<StateBuffer> & buf) {
            if (!buf) return;
            if (seen.insert(buf.get()).second) {
                total = saturating_add(total, static_cast<uint64_t>(buf->bytes.size()));
            }
        };
        for (const auto & kv : slots) {
            add(kv.second.committed);
            add(kv.second.pending);
        }
        for (const auto & kv : snapshots) {
            for (const auto & entry : kv.second.entries) {
                add(entry.buffer);
            }
        }
        return total;
    }

    uint64_t referenced_bytes() const {
        uint64_t total = 0;
        for (const auto & kv : slots) {
            if (kv.second.committed) {
                total = saturating_add(total, kv.second.bytes);
            }
            if (kv.second.pending) {
                total = saturating_add(total, kv.second.bytes);
            }
        }
        return total;
    }

    // ---- digests ----------------------------------------------------------
    std::string compute_slot_digest(const SlotKey & key,
                                    DType dtype,
                                    const Shape & shape,
                                    uint32_t generation,
                                    const StateBuffer * buffer) const {
        std::string header = "hybrid-state-slot|v1|";
        header += key.canonical();
        header += "|dtype=";
        header += dtype_name(dtype);
        header += "|shape=";
        header += shape.canonical();
        header += "|gen=";
        header += std::to_string(generation);
        header += "|bytes=";
        header += std::to_string(buffer ? static_cast<uint64_t>(buffer->bytes.size()) : 0);
        header += '|';

        Sha256 h;
        h.update(header.data(), header.size());
        if (buffer && !buffer->bytes.empty()) {
            h.update(buffer->bytes.data(), buffer->bytes.size());
        }
        return h.final_hex();
    }

    std::string payload_digest(uint32_t session) const {
        Sha256 h;
        const std::string prefix = "hybrid-state-payload|v1|";
        h.update(prefix.data(), prefix.size());
        for (const auto & kv : slots) {
            if (kv.first.session != session) {
                continue;
            }
            const SlotKey key{kv.first.hop, kv.first.layer, kv.first.kind};
            std::string row = key.canonical();
            row += "|dtype=";
            row += dtype_name(kv.second.dtype);
            row += "|shape=";
            row += kv.second.shape.canonical();
            row += "|gen=";
            row += std::to_string(kv.second.generation);
            row += "|digest=";
            row += kv.second.digest;
            row += ';';
            h.update(row.data(), row.size());
        }
        return h.final_hex();
    }

    std::string session_digest_for(uint32_t session) const {
        std::string header = "hybrid-state-session|v1|id=";
        header += std::to_string(session);
        header += "|payload=";
        header += payload_digest(session);
        return sha256_hex_impl(header.data(), header.size());
    }

    std::string snapshot_digest_for(const SnapshotRec & snap) const {
        Sha256 h;
        std::string header = "hybrid-state-snapshot|v1|session=";
        header += std::to_string(snap.session);
        header += "|n=";
        header += std::to_string(snap.entries.size());
        header += '|';
        h.update(header.data(), header.size());
        for (const auto & entry : snap.entries) {
            std::string row = entry.key.canonical();
            row += "|dtype=";
            row += dtype_name(entry.dtype);
            row += "|shape=";
            row += entry.shape.canonical();
            row += "|gen=";
            row += std::to_string(entry.generation);
            row += "|bytes=";
            row += std::to_string(entry.bytes);
            row += "|digest=";
            row += entry.digest;
            row += ';';
            h.update(row.data(), row.size());
        }
        return h.final_hex();
    }

    // ---- operations -------------------------------------------------------
    StateCode open_session(uint32_t session, uint64_t token) {
        if (token == 0) {
            return StateCode::InvalidArgument;
        }
        const auto it = sessions.find(session);
        if (it != sessions.end()) {
            if (it->second.token == token) {
                return StateCode::Ok;
            }
            ++stats.leak_rejections;
            return StateCode::Leaked;
        }
        if (token_in_use(token, session)) {
            ++stats.leak_rejections;
            return StateCode::Leaked;
        }
        SessionRec rec;
        rec.id = session;
        rec.token = token;
        sessions.emplace(session, rec);
        ++stats.sessions_opened;
        return StateCode::Ok;
    }

    StateCode close_session(const SessionAccess & access) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        for (auto it = slots.begin(); it != slots.end();) {
            it = (it->first.session == access.session) ? slots.erase(it) : std::next(it);
        }
        for (auto it = snapshots.begin(); it != snapshots.end();) {
            it = (it->second.session == access.session) ? snapshots.erase(it) : std::next(it);
        }
        sessions.erase(access.session);
        ++stats.sessions_closed;
        return StateCode::Ok;
    }

    StateCode reset_session(const SessionAccess & access) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        for (auto it = slots.begin(); it != slots.end();) {
            it = (it->first.session == access.session) ? slots.erase(it) : std::next(it);
        }
        for (auto it = snapshots.begin(); it != snapshots.end();) {
            it = (it->second.session == access.session) ? snapshots.erase(it) : std::next(it);
        }
        ++stats.resets;
        return StateCode::Ok;
    }

    StateCode open_slot(const SessionAccess & access,
                        const SlotKey & key,
                        DType dtype,
                        const Shape & shape) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        if (!dtype_valid(dtype) || !slot_kind_valid(key.kind)) {
            return StateCode::InvalidArgument;
        }
        uint64_t bytes = 0;
        if (!shape.valid() || !shape.byte_size(dtype, bytes)) {
            return StateCode::InvalidArgument;
        }
        const FullKey full{access.session, key.hop, key.layer, key.kind};
        if (slots.find(full) != slots.end()) {
            ++stats.conflicts;
            return StateCode::Conflict;
        }
        if (slots.size() >= config.max_slots) {
            ++stats.capacity_rejections;
            return StateCode::CapacityExceeded;
        }
        const uint64_t live = live_unique_bytes();
        if (live > config.budget_bytes || bytes > config.budget_bytes - live) {
            ++stats.budget_rejections;
            return StateCode::BudgetExceeded;
        }
        SlotRec rec;
        rec.dtype = dtype;
        rec.shape = shape;
        rec.bytes = bytes;
        rec.committed = make_zero_buffer(bytes);
        rec.generation = 0;
        rec.digest = compute_slot_digest(key, dtype, shape, 0, rec.committed.get());
        slots.emplace(full, std::move(rec));
        ++stats.slots_opened;
        return StateCode::Ok;
    }

    StateCode stage(const SessionAccess & access,
                    const SlotKey & key,
                    const CommitHook & hook,
                    const TensorView & view) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        const FullKey full{access.session, key.hop, key.layer, key.kind};
        const auto it = slots.find(full);
        if (it == slots.end()) {
            return StateCode::NotFound;
        }
        SlotRec & slot = it->second;

        if (!hook.well_formed() || view.data == nullptr) {
            return StateCode::InvalidArgument;
        }
        if (view.dtype != slot.dtype) {
            return StateCode::DtypeMismatch;
        }
        if (view.shape != slot.shape || view.bytes != slot.bytes) {
            return StateCode::ShapeMismatch;
        }
        if (!finite_payload(slot.dtype, view.data, slot.bytes)) {
            ++stats.nonfinite_rejections;
            return StateCode::NonFinite;
        }
        if (slot.has_pending &&
            (hook.pass < slot.pending_pass ||
             (hook.pass == slot.pending_pass && hook.stage < slot.pending_stage))) {
            return StateCode::ForbiddenCommit;
        }

        // The old shadow is replaced; release it for the budget check first so
        // a like-for-like restage never double-charges.
        const std::shared_ptr<StateBuffer> old_pending = slot.pending;
        const bool had_old = slot.has_pending;
        slot.pending.reset();
        slot.has_pending = false;
        const uint64_t live = live_unique_bytes();
        if (live > config.budget_bytes || slot.bytes > config.budget_bytes - live) {
            slot.pending = old_pending;
            slot.has_pending = had_old;
            ++stats.budget_rejections;
            return StateCode::BudgetExceeded;
        }

        auto buf = std::make_shared<StateBuffer>();
        buf->bytes.resize(static_cast<std::size_t>(slot.bytes));
        if (slot.bytes > 0) {
            std::memcpy(buf->bytes.data(), view.data, static_cast<std::size_t>(slot.bytes));
        }
        slot.pending = std::move(buf);
        slot.has_pending = true;
        slot.pending_pass = hook.pass;
        slot.pending_n_passes = hook.n_passes;
        slot.pending_stage = hook.stage;
        slot.pending_n_stages = hook.n_stages;
        ++stats.stages;
        return StateCode::Ok;
    }

    StateCode commit(const SessionAccess & access,
                     const SlotKey & key,
                     const CommitHook & hook) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        const FullKey full{access.session, key.hop, key.layer, key.kind};
        const auto it = slots.find(full);
        if (it == slots.end()) {
            return StateCode::NotFound;
        }
        SlotRec & slot = it->second;

        if (!hook.well_formed()) {
            ++stats.commit_rejections;
            return StateCode::InvalidArgument;
        }
        if (slot.has_committed_once && slot.last_commit_pass == hook.pass &&
            slot.last_commit_stage == hook.stage) {
            ++stats.commit_rejections;
            return StateCode::AlreadyCommitted;
        }
        if (!hook.is_final()) {
            ++stats.commit_rejections;
            return StateCode::ForbiddenCommit;
        }
        if (!slot.has_pending || slot.pending_pass != hook.pass ||
            slot.pending_n_passes != hook.n_passes ||
            slot.pending_stage != hook.stage ||
            slot.pending_n_stages != hook.n_stages) {
            ++stats.commit_rejections;
            return StateCode::ForbiddenCommit;
        }

        slot.committed = std::move(slot.pending);
        slot.pending.reset();
        slot.has_pending = false;
        ++slot.generation;
        slot.digest = compute_slot_digest(key, slot.dtype, slot.shape, slot.generation,
                                          slot.committed.get());
        slot.has_committed_once = true;
        slot.last_commit_pass = hook.pass;
        slot.last_commit_stage = hook.stage;
        ++stats.commits;
        return StateCode::Ok;
    }

    StateCode clear_slot(const SessionAccess & access, const SlotKey & key) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        const FullKey full{access.session, key.hop, key.layer, key.kind};
        const auto it = slots.find(full);
        if (it == slots.end()) {
            return StateCode::NotFound;
        }
        SlotRec & slot = it->second;
        if (!slot.committed) {
            return StateCode::Tamper;
        }
        if (slot.committed.use_count() > 1) {
            const uint64_t live = live_unique_bytes();
            if (live > config.budget_bytes || slot.bytes > config.budget_bytes - live) {
                ++stats.budget_rejections;
                return StateCode::BudgetExceeded;
            }
            slot.committed = make_zero_buffer(slot.bytes);
        } else {
            std::fill(slot.committed->bytes.begin(), slot.committed->bytes.end(), 0);
        }
        ++slot.generation;
        slot.digest = compute_slot_digest(key, slot.dtype, slot.shape, slot.generation,
                                          slot.committed.get());
        slot.pending.reset();
        slot.has_pending = false;
        slot.has_committed_once = false;
        ++stats.clears;
        return StateCode::Ok;
    }

    StateCode snapshot_session(const SessionAccess & access, uint64_t & snapshot_id) {
        snapshot_id = 0;
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        SnapshotRec snap;
        snap.session = access.session;
        for (const auto & kv : slots) {
            if (kv.first.session != access.session) {
                continue;
            }
            SnapshotEntry entry;
            entry.key = SlotKey{kv.first.hop, kv.first.layer, kv.first.kind};
            entry.dtype = kv.second.dtype;
            entry.shape = kv.second.shape;
            entry.bytes = kv.second.bytes;
            entry.buffer = kv.second.committed; // metadata only: shares the buffer
            entry.generation = kv.second.generation;
            entry.digest = kv.second.digest;
            snap.entries.push_back(std::move(entry));
        }
        snap.digest = snapshot_digest_for(snap);
        const uint64_t id = next_snapshot_id;
        if (id == 0) {
            ++stats.capacity_rejections;
            return StateCode::CapacityExceeded;
        }
        ++next_snapshot_id;
        snapshots.emplace(id, std::move(snap));
        snapshot_id = id;
        ++stats.snapshots;
        return StateCode::Ok;
    }

    StateCode restore_session(const SessionAccess & access, uint64_t snapshot_id) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        const auto snap_it = snapshots.find(snapshot_id);
        if (snap_it == snapshots.end()) {
            return StateCode::NotFound;
        }
        const SnapshotRec & snap = snap_it->second;
        if (snap.session != access.session) {
            ++stats.leak_rejections;
            return StateCode::Leaked;
        }
        if (snapshot_digest_for(snap) != snap.digest) {
            ++stats.tamper_events;
            return StateCode::Tamper;
        }
        for (const auto & entry : snap.entries) {
            if (compute_slot_digest(entry.key, entry.dtype, entry.shape, entry.generation,
                                    entry.buffer.get()) != entry.digest) {
                ++stats.tamper_events;
                return StateCode::Tamper;
            }
        }

        std::size_t own = 0;
        for (const auto & kv : slots) {
            own += (kv.first.session == access.session) ? 1u : 0u;
        }
        if (slots.size() - own + snap.entries.size() > config.max_slots) {
            ++stats.capacity_rejections;
            return StateCode::CapacityExceeded;
        }

        for (auto it = slots.begin(); it != slots.end();) {
            it = (it->first.session == access.session) ? slots.erase(it) : std::next(it);
        }
        for (const auto & entry : snap.entries) {
            SlotRec rec;
            rec.dtype = entry.dtype;
            rec.shape = entry.shape;
            rec.bytes = entry.bytes;
            rec.committed = entry.buffer;
            rec.generation = entry.generation;
            rec.digest = entry.digest;
            slots.emplace(FullKey{access.session, entry.key.hop, entry.key.layer,
                                  entry.key.kind},
                          std::move(rec));
        }
        ++stats.restores;
        return StateCode::Ok;
    }

    StateCode release_snapshot(const SessionAccess & access, uint64_t snapshot_id) {
        SessionRec * session = nullptr;
        const StateCode code = resolve(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        const auto it = snapshots.find(snapshot_id);
        if (it == snapshots.end()) {
            return StateCode::NotFound;
        }
        if (it->second.session != access.session) {
            ++stats.leak_rejections;
            return StateCode::Leaked;
        }
        snapshots.erase(it);
        return StateCode::Ok;
    }

    ForkReceipt fork_session(const SessionAccess & parent, uint32_t child,
                             uint64_t child_token) {
        ForkReceipt receipt;
        receipt.parent = parent.session;
        receipt.child = child;

        SessionRec * parent_rec = nullptr;
        const StateCode code = resolve(parent, parent_rec);
        if (code != StateCode::Ok) {
            receipt.code = code;
            return receipt;
        }
        if (child == parent.session || child_token == 0) {
            receipt.code = StateCode::InvalidArgument;
            return receipt;
        }
        if (sessions.find(child) != sessions.end()) {
            ++stats.conflicts;
            receipt.code = StateCode::Conflict;
            return receipt;
        }
        if (token_in_use(child_token, child)) {
            ++stats.leak_rejections;
            receipt.code = StateCode::Leaked;
            return receipt;
        }

        std::size_t parent_slots = 0;
        uint64_t shared_bytes = 0;
        for (const auto & kv : slots) {
            if (kv.first.session == parent.session) {
                ++parent_slots;
                shared_bytes = saturating_add(shared_bytes, kv.second.bytes);
            }
        }
        if (slots.size() + parent_slots > config.max_slots) {
            ++stats.capacity_rejections;
            receipt.code = StateCode::CapacityExceeded;
            return receipt;
        }

        SessionRec child_rec;
        child_rec.id = child;
        child_rec.token = child_token;
        sessions.emplace(child, child_rec);

        for (const auto & kv : slots) {
            if (kv.first.session != parent.session) {
                continue;
            }
            SlotRec copy = kv.second; // shared_ptr copy only, no payload copy
            copy.pending.reset();
            copy.has_pending = false;
            copy.has_committed_once = false;
            copy.last_commit_pass = 0;
            copy.last_commit_stage = 0;
            slots.emplace(FullKey{child, kv.first.hop, kv.first.layer, kv.first.kind},
                          std::move(copy));
        }

        receipt.code = StateCode::Ok;
        receipt.shared_slots = static_cast<uint32_t>(parent_slots);
        receipt.shared_bytes = shared_bytes;
        receipt.parent_digest = session_digest_for(parent.session);
        receipt.parent_payload_digest = payload_digest(parent.session);
        receipt.child_payload_digest = payload_digest(child);
        ++stats.forks;
        return receipt;
    }

    // ---- inspection -------------------------------------------------------
    bool slot_view(const SessionAccess & access, const SlotKey & key, SlotView & out) const {
        const SessionRec * session = nullptr;
        if (resolve_const(access, session) != StateCode::Ok) {
            return false;
        }
        const auto it = slots.find(FullKey{access.session, key.hop, key.layer, key.kind});
        if (it == slots.end()) {
            return false;
        }
        const SlotRec & slot = it->second;
        out.key = key;
        out.dtype = slot.dtype;
        out.shape = slot.shape;
        out.bytes = slot.bytes;
        out.generation = slot.generation;
        out.has_pending = slot.has_pending;
        out.pending_pass = slot.pending_pass;
        out.pending_n_passes = slot.pending_n_passes;
        out.pending_stage = slot.pending_stage;
        out.pending_n_stages = slot.pending_n_stages;
        out.shared = slot.committed && slot.committed.use_count() > 1;
        out.digest = slot.digest;
        return true;
    }

    std::vector<SlotView> session_slots(const SessionAccess & access) const {
        std::vector<SlotView> out;
        const SessionRec * session = nullptr;
        if (resolve_const(access, session) != StateCode::Ok) {
            return out;
        }
        for (const auto & kv : slots) {
            if (kv.first.session != access.session) {
                continue;
            }
            SlotView view;
            view.key = SlotKey{kv.first.hop, kv.first.layer, kv.first.kind};
            view.dtype = kv.second.dtype;
            view.shape = kv.second.shape;
            view.bytes = kv.second.bytes;
            view.generation = kv.second.generation;
            view.has_pending = kv.second.has_pending;
            view.pending_pass = kv.second.pending_pass;
            view.pending_n_passes = kv.second.pending_n_passes;
            view.pending_stage = kv.second.pending_stage;
            view.pending_n_stages = kv.second.pending_n_stages;
            view.shared = kv.second.committed && kv.second.committed.use_count() > 1;
            view.digest = kv.second.digest;
            out.push_back(std::move(view));
        }
        return out;
    }

    StateCode read_committed(const SessionAccess & access, const SlotKey & key,
                             std::vector<uint8_t> & out) const {
        out.clear();
        const SessionRec * session = nullptr;
        const StateCode code = resolve_const(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        const auto it = slots.find(FullKey{access.session, key.hop, key.layer, key.kind});
        if (it == slots.end() || !it->second.committed) {
            return StateCode::NotFound;
        }
        out = it->second.committed->bytes;
        return StateCode::Ok;
    }

    StateCode read_pending(const SessionAccess & access, const SlotKey & key,
                           std::vector<uint8_t> & out) const {
        out.clear();
        const SessionRec * session = nullptr;
        const StateCode code = resolve_const(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        const auto it = slots.find(FullKey{access.session, key.hop, key.layer, key.kind});
        if (it == slots.end() || !it->second.has_pending || !it->second.pending) {
            return StateCode::NotFound;
        }
        out = it->second.pending->bytes;
        return StateCode::Ok;
    }

    std::string slot_digest_for(const SessionAccess & access, const SlotKey & key) const {
        const SessionRec * session = nullptr;
        if (resolve_const(access, session) != StateCode::Ok) {
            return std::string();
        }
        const auto it = slots.find(FullKey{access.session, key.hop, key.layer, key.kind});
        return it == slots.end() ? std::string() : it->second.digest;
    }

    StateCode verify_integrity(const SessionAccess & access) const {
        const SessionRec * session = nullptr;
        const StateCode code = resolve_const(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        for (const auto & kv : slots) {
            if (kv.first.session != access.session) {
                continue;
            }
            const SlotKey key{kv.first.hop, kv.first.layer, kv.first.kind};
            if (!kv.second.committed) {
                return StateCode::Tamper;
            }
            if (compute_slot_digest(key, kv.second.dtype, kv.second.shape,
                                    kv.second.generation,
                                    kv.second.committed.get()) != kv.second.digest) {
                return StateCode::Tamper;
            }
        }
        return StateCode::Ok;
    }

    StateCode verify_isolation(const SessionAccess & access) const {
        const SessionRec * session = nullptr;
        const StateCode code = resolve_const(access, session);
        if (code != StateCode::Ok) {
            return code;
        }
        // Ownership tokens are unique across live sessions.
        for (const auto & kv : sessions) {
            if (kv.first != access.session && kv.second.token == session->token) {
                return StateCode::Leaked;
            }
        }

        // Shape/byte/digest consistency for the target session.
        for (const auto & kv : slots) {
            if (kv.first.session != access.session) {
                continue;
            }
            uint64_t expected = 0;
            if (!kv.second.shape.byte_size(kv.second.dtype, expected) ||
                expected != kv.second.bytes || !kv.second.committed ||
                static_cast<uint64_t>(kv.second.committed->bytes.size()) != kv.second.bytes) {
                return StateCode::Tamper;
            }
            const SlotKey key{kv.first.hop, kv.first.layer, kv.first.kind};
            if (compute_slot_digest(key, kv.second.dtype, kv.second.shape,
                                    kv.second.generation,
                                    kv.second.committed.get()) != kv.second.digest) {
                return StateCode::Tamper;
            }
        }

        // A buffer may be shared only by references to the same
        // (hop, layer, kind) across sessions (fork) or by a snapshot of the
        // same slot. Anything else is cross-session/hop leakage.
        struct Ref {
            FullKey key;
            std::string digest;
        };
        std::map<const StateBuffer *, std::vector<Ref>> groups;
        for (const auto & kv : slots) {
            if (!kv.second.committed) {
                continue;
            }
            groups[kv.second.committed.get()].push_back(Ref{kv.first, kv.second.digest});
        }
        for (const auto & kv : snapshots) {
            for (const auto & entry : kv.second.entries) {
                if (!entry.buffer) {
                    continue;
                }
                groups[entry.buffer.get()].push_back(
                    Ref{FullKey{kv.second.session, entry.key.hop, entry.key.layer,
                                entry.key.kind},
                        entry.digest});
            }
        }
        for (const auto & group : groups) {
            const std::vector<Ref> & refs = group.second;
            if (refs.size() < 2) {
                continue;
            }
            const FullKey & first = refs.front().key;
            const std::string & first_digest = refs.front().digest;
            for (const Ref & ref : refs) {
                if (ref.key.hop != first.hop || ref.key.layer != first.layer ||
                    ref.key.kind != first.kind || ref.digest != first_digest) {
                    return StateCode::Leaked;
                }
            }
        }

        // Pending buffers are private to their slot.
        std::set<const StateBuffer *> committed_or_snapshot;
        for (const auto & kv : slots) {
            if (kv.second.committed) {
                committed_or_snapshot.insert(kv.second.committed.get());
            }
        }
        for (const auto & kv : snapshots) {
            for (const auto & entry : kv.second.entries) {
                if (entry.buffer) {
                    committed_or_snapshot.insert(entry.buffer.get());
                }
            }
        }
        for (const auto & kv : slots) {
            if (!kv.second.pending) {
                continue;
            }
            if (kv.second.pending.use_count() > 1 ||
                committed_or_snapshot.count(kv.second.pending.get()) != 0) {
                return StateCode::Leaked;
            }
        }
        return StateCode::Ok;
    }

    bool mutate_committed_for_test(const SessionAccess & access, const SlotKey & key,
                                   uint64_t offset, uint8_t xor_mask) {
        SessionRec * session = nullptr;
        if (resolve(access, session) != StateCode::Ok) {
            return false;
        }
        const auto it = slots.find(FullKey{access.session, key.hop, key.layer, key.kind});
        if (it == slots.end() || !it->second.committed || offset >= it->second.bytes) {
            return false;
        }
        SlotRec & slot = it->second;
        if (slot.committed.use_count() > 1) {
            const uint64_t live = live_unique_bytes();
            if (live > config.budget_bytes || slot.bytes > config.budget_bytes - live) {
                ++stats.budget_rejections;
                return false;
            }
            auto clone = std::make_shared<StateBuffer>(*slot.committed);
            slot.committed = std::move(clone);
        }
        slot.committed->bytes[static_cast<std::size_t>(offset)] ^= xor_mask;
        return true;
    }

    // ---- receipt ----------------------------------------------------------
    std::string receipt_json() const {
        std::string j = "{";
        j += "\"budget_bytes\":";
        j += std::to_string(config.budget_bytes);
        j += ",\"capacity_slots\":";
        j += std::to_string(config.max_slots);
        j += ",\"referenced_bytes\":";
        j += std::to_string(referenced_bytes());

        j += ",\"sessions\":[";
        bool first_session = true;
        for (const auto & kv : sessions) {
            if (!first_session) {
                j += ',';
            }
            first_session = false;
            j += "{\"digest\":\"";
            j += session_digest_for(kv.first);
            j += "\",\"id\":";
            j += std::to_string(kv.first);
            j += ",\"payload_digest\":\"";
            j += payload_digest(kv.first);
            j += "\",\"slots\":[";
            bool first_slot = true;
            for (const auto & sk : slots) {
                if (sk.first.session != kv.first) {
                    continue;
                }
                if (!first_slot) {
                    j += ',';
                }
                first_slot = false;
                const SlotRec & slot = sk.second;
                j += "{\"bytes\":";
                j += std::to_string(slot.bytes);
                j += ",\"digest\":\"";
                j += slot.digest;
                j += "\",\"dtype\":\"";
                j += dtype_name(slot.dtype);
                j += "\",\"generation\":";
                j += std::to_string(slot.generation);
                j += ",\"hop\":";
                j += std::to_string(sk.first.hop);
                j += ",\"kind\":\"";
                j += slot_kind_name(sk.first.kind);
                j += "\",\"layer\":";
                j += std::to_string(sk.first.layer);
                j += ",\"pending\":";
                j += slot.has_pending ? "true" : "false";
                j += ",\"pending_n_passes\":";
                j += std::to_string(slot.pending_n_passes);
                j += ",\"pending_n_stages\":";
                j += std::to_string(slot.pending_n_stages);
                j += ",\"pending_pass\":";
                j += std::to_string(slot.pending_pass);
                j += ",\"pending_stage\":";
                j += std::to_string(slot.pending_stage);
                j += ",\"shape\":";
                j += slot.shape.canonical();
                j += ",\"shared\":";
                j += (slot.committed && slot.committed.use_count() > 1) ? "true" : "false";
                j += '}';
            }
            j += "]}";
        }
        j += ']';

        j += ",\"stats\":{";
        j += "\"budget_rejections\":" + std::to_string(stats.budget_rejections);
        j += ",\"capacity_rejections\":" + std::to_string(stats.capacity_rejections);
        j += ",\"clears\":" + std::to_string(stats.clears);
        j += ",\"commit_rejections\":" + std::to_string(stats.commit_rejections);
        j += ",\"commits\":" + std::to_string(stats.commits);
        j += ",\"conflicts\":" + std::to_string(stats.conflicts);
        j += ",\"forks\":" + std::to_string(stats.forks);
        j += ",\"leak_rejections\":" + std::to_string(stats.leak_rejections);
        j += ",\"nonfinite_rejections\":" + std::to_string(stats.nonfinite_rejections);
        j += ",\"resets\":" + std::to_string(stats.resets);
        j += ",\"restores\":" + std::to_string(stats.restores);
        j += ",\"sessions_closed\":" + std::to_string(stats.sessions_closed);
        j += ",\"sessions_opened\":" + std::to_string(stats.sessions_opened);
        j += ",\"slots_opened\":" + std::to_string(stats.slots_opened);
        j += ",\"snapshots\":" + std::to_string(stats.snapshots);
        j += ",\"stages\":" + std::to_string(stats.stages);
        j += ",\"tamper_events\":" + std::to_string(stats.tamper_events);
        j += '}';

        j += ",\"unique_bytes\":";
        j += std::to_string(live_unique_bytes());
        j += '}';
        return j;
    }
};

// ---------------------------------------------------------------------------
// HybridStateManager facade
// ---------------------------------------------------------------------------

HybridStateManager::HybridStateManager(HybridStateConfig config)
    : impl_(new Impl(config)) {}

HybridStateManager::~HybridStateManager() = default;
HybridStateManager::HybridStateManager(HybridStateManager &&) noexcept = default;
HybridStateManager & HybridStateManager::operator=(HybridStateManager &&) noexcept = default;

StateCode HybridStateManager::open_session(uint32_t session, uint64_t token) {
    return impl_->open_session(session, token);
}

StateCode HybridStateManager::close_session(const SessionAccess & access) {
    return impl_->close_session(access);
}

bool HybridStateManager::has_session(uint32_t session) const {
    return impl_->sessions.find(session) != impl_->sessions.end();
}

StateCode HybridStateManager::open_slot(const SessionAccess & access, const SlotKey & key,
                                        DType dtype, const Shape & shape) {
    return impl_->open_slot(access, key, dtype, shape);
}

StateCode HybridStateManager::stage(const SessionAccess & access, const SlotKey & key,
                                    const CommitHook & hook, const TensorView & view) {
    return impl_->stage(access, key, hook, view);
}

StateCode HybridStateManager::commit(const SessionAccess & access, const SlotKey & key,
                                     const CommitHook & hook) {
    return impl_->commit(access, key, hook);
}

StateCode HybridStateManager::clear_slot(const SessionAccess & access, const SlotKey & key) {
    return impl_->clear_slot(access, key);
}

StateCode HybridStateManager::reset_session(const SessionAccess & access) {
    return impl_->reset_session(access);
}

StateCode HybridStateManager::snapshot_session(const SessionAccess & access,
                                               uint64_t & snapshot_id) {
    return impl_->snapshot_session(access, snapshot_id);
}

StateCode HybridStateManager::restore_session(const SessionAccess & access,
                                              uint64_t snapshot_id) {
    return impl_->restore_session(access, snapshot_id);
}

StateCode HybridStateManager::release_snapshot(const SessionAccess & access,
                                               uint64_t snapshot_id) {
    return impl_->release_snapshot(access, snapshot_id);
}

ForkReceipt HybridStateManager::fork_session(const SessionAccess & parent, uint32_t child,
                                             uint64_t child_token) {
    return impl_->fork_session(parent, child, child_token);
}

bool HybridStateManager::slot_view(const SessionAccess & access, const SlotKey & key,
                                   SlotView & out) const {
    return impl_->slot_view(access, key, out);
}

std::vector<SlotView> HybridStateManager::session_slots(const SessionAccess & access) const {
    return impl_->session_slots(access);
}

StateCode HybridStateManager::read_committed(const SessionAccess & access, const SlotKey & key,
                                             std::vector<uint8_t> & out) const {
    return impl_->read_committed(access, key, out);
}

StateCode HybridStateManager::read_pending(const SessionAccess & access, const SlotKey & key,
                                           std::vector<uint8_t> & out) const {
    return impl_->read_pending(access, key, out);
}

std::string HybridStateManager::slot_digest(const SessionAccess & access,
                                            const SlotKey & key) const {
    return impl_->slot_digest_for(access, key);
}

std::string HybridStateManager::session_digest(const SessionAccess & access) const {
    const SessionRec * session = nullptr;
    if (impl_->resolve_const(access, session) != StateCode::Ok) {
        return std::string();
    }
    return impl_->session_digest_for(access.session);
}

std::string HybridStateManager::session_payload_digest(const SessionAccess & access) const {
    const SessionRec * session = nullptr;
    if (impl_->resolve_const(access, session) != StateCode::Ok) {
        return std::string();
    }
    return impl_->payload_digest(access.session);
}

StateCode HybridStateManager::verify_integrity(const SessionAccess & access) const {
    return impl_->verify_integrity(access);
}

StateCode HybridStateManager::verify_isolation(const SessionAccess & access) const {
    return impl_->verify_isolation(access);
}

uint64_t HybridStateManager::unique_bytes() const {
    return impl_->live_unique_bytes();
}

uint64_t HybridStateManager::referenced_bytes() const {
    return impl_->referenced_bytes();
}

uint64_t HybridStateManager::budget_bytes() const {
    return impl_->config.budget_bytes;
}

uint32_t HybridStateManager::slot_count() const {
    return static_cast<uint32_t>(impl_->slots.size());
}

uint32_t HybridStateManager::session_count() const {
    return static_cast<uint32_t>(impl_->sessions.size());
}

HybridStats HybridStateManager::stats() const {
    return impl_->stats;
}

HybridStateConfig HybridStateManager::config() const {
    return impl_->config;
}

std::string HybridStateManager::canonical_receipt_json() const {
    return impl_->receipt_json();
}

std::string HybridStateManager::receipt_digest() const {
    const std::string json = impl_->receipt_json();
    return sha256_hex_impl(json.data(), json.size());
}

std::string HybridStateManager::sha256_hex(const void * data, std::size_t len) {
    return sha256_hex_impl(data, len);
}

bool HybridStateManager::mutate_committed_for_test(const SessionAccess & access,
                                                   const SlotKey & key, uint64_t offset,
                                                   uint8_t xor_mask) {
    return impl_->mutate_committed_for_test(access, key, offset, xor_mask);
}

} // namespace hybrid_state
} // namespace cyber_llama
