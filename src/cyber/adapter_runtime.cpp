#include "cyber_llama/adapter_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace cyber_llama {
namespace adapter_runtime {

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
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                            (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                            (w[i - 2] >> 10);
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

void append_field(std::string & out, const char * key, const std::string & value) {
    out += key;
    out += '=';
    out += std::to_string(value.size());
    out += ':';
    out += value;
    out += ';';
}

void append_u64(std::string & out, const char * key, uint64_t value) {
    append_field(out, key, std::to_string(value));
}

ContentHash compute_receipt_digest(const Receipt & r) {
    std::string canon;
    canon.reserve(512);
    append_field(canon, "v", "1");
    append_u64(canon, "seq", r.sequence);
    append_field(canon, "op", r.operation);
    append_field(canon, "status_tag", r.status_tag);
    append_u64(canon, "session", r.session_id);
    append_u64(canon, "hslot", r.handle.slot);
    append_u64(canon, "hgen", r.handle.generation);
    append_u64(canon, "asession", r.activation.session_id);
    append_u64(canon, "aslot", r.activation.slot);
    append_u64(canon, "agen", r.activation.entry_generation);
    append_u64(canon, "aid", r.activation.activation_id);
    append_field(canon, "id", r.adapter_id);
    append_u64(canon, "ver", r.adapter_version);
    append_field(canon, "sha", hash_hex(r.content_sha256));
    append_u64(canon, "mem", r.memory_bytes);
    append_u64(canon, "used", r.used_bytes);
    append_u64(canon, "quota", r.quota_bytes);
    append_u64(canon, "tgen", r.target_generation);
    append_u64(canon, "evicted", r.evicted);
    return sha256(reinterpret_cast<const uint8_t *>(canon.data()), canon.size());
}

uint64_t to_u64(uint32_t layer_count, uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint64_t v = layer_count;
    const uint64_t f1 = a, f2 = b, f3 = c;
    const uint64_t lim = std::numeric_limits<uint64_t>::max();
    if (f1 != 0 && v > lim / f1) return 0;
    v *= f1;
    if (f2 != 0 && v > lim / f2) return 0;
    v *= f2;
    if (f3 != 0 && v > lim / f3) return 0;
    v *= f3;
    return v;
}

} // namespace

// ---------------------------------------------------------------------------
// Public helpers
// ---------------------------------------------------------------------------
const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::InvalidArgument: return "invalid-argument";
        case Status::Missing: return "missing";
        case Status::NotLoaded: return "not-loaded";
        case Status::NoHistory: return "no-history";
        case Status::StaleHandle: return "stale-handle";
        case Status::ShapeMismatch: return "shape-mismatch";
        case Status::LayerForbidden: return "layer-forbidden";
        case Status::ModelIncompatible: return "model-mismatch";
        case Status::Unauthorized: return "unauthorized";
        case Status::Tampered: return "tamper";
        case Status::OverBudget: return "overbudget";
        case Status::Conflict: return "conflict";
        case Status::MemoryMismatch: return "memory-mismatch";
    }
    return "invalid-argument";
}

const char * status_tag(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::InvalidArgument: return "RED:invalid-argument";
        case Status::Missing: return "NODATA:missing";
        case Status::NotLoaded: return "NODATA:not-loaded";
        case Status::NoHistory: return "NODATA:no-history";
        case Status::StaleHandle: return "RED:stale-handle";
        case Status::ShapeMismatch: return "RED:shape-mismatch";
        case Status::LayerForbidden: return "RED:layer-forbidden";
        case Status::ModelIncompatible: return "RED:model-mismatch";
        case Status::Unauthorized: return "RED:unauthorized";
        case Status::Tampered: return "RED:tamper";
        case Status::OverBudget: return "RED:overbudget";
        case Status::Conflict: return "RED:conflict";
        case Status::MemoryMismatch: return "RED:memory-mismatch";
    }
    return "RED:invalid-argument";
}

const char * kind_name(Kind kind) noexcept {
    switch (kind) {
        case Kind::Adapter: return "adapter";
        case Kind::SteeringVector: return "steering-vector";
        case Kind::DolaProfile: return "dola-profile";
    }
    return "unknown";
}

size_t expected_payload_bytes(Kind kind, const Shape & shape) noexcept {
    if (shape.hidden_size == 0 || shape.n_layers == 0) return 0;
    if (shape.layer_last <= shape.layer_first) return 0;
    if (shape.layer_last > shape.n_layers) return 0;
    const uint64_t layers = static_cast<uint64_t>(shape.layer_last - shape.layer_first);
    uint64_t bytes = 0;
    switch (kind) {
        case Kind::Adapter:
            if (shape.rank == 0) return 0;
            bytes = to_u64(static_cast<uint32_t>(layers), shape.rank, shape.hidden_size, 8u);
            break;
        case Kind::SteeringVector:
            if (shape.rank != 0) return 0;
            bytes = to_u64(static_cast<uint32_t>(layers), shape.hidden_size, 4u, 1u);
            break;
        case Kind::DolaProfile:
            if (shape.rank != 0) return 0;
            bytes = to_u64(static_cast<uint32_t>(layers), 16u, 1u, 1u);
            break;
        default:
            return 0;
    }
    if (bytes == 0) return 0;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return 0;
    return static_cast<size_t>(bytes);
}

ContentHash sha256(const uint8_t * data, size_t size) noexcept {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t offset = 0;
    while (size - offset >= 64u) {
        sha256_compress(state, data + offset);
        offset += 64u;
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = size - offset;
    if (rem != 0 && data != nullptr) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t total_len = (rem < 56u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(size) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[total_len - 1u - static_cast<size_t>(i)] =
                static_cast<uint8_t>((bit_len >> (8u * static_cast<uint32_t>(i))) & 0xffu);
    }
    sha256_compress(state, tail);
    if (total_len == 128u) {
        sha256_compress(state, tail + 64u);
    }
    ContentHash out{};
    for (int i = 0; i < 8; ++i) {
        out[static_cast<size_t>(i) * 4u + 0u] = static_cast<uint8_t>(state[i] >> 24u);
        out[static_cast<size_t>(i) * 4u + 1u] = static_cast<uint8_t>(state[i] >> 16u);
        out[static_cast<size_t>(i) * 4u + 2u] = static_cast<uint8_t>(state[i] >> 8u);
        out[static_cast<size_t>(i) * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xffu);
    }
    return out;
}

ContentHash sha256(const std::vector<uint8_t> & data) noexcept {
    return sha256(data.empty() ? nullptr : data.data(), data.size());
}

std::string hash_hex(const ContentHash & hash) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (size_t i = 0; i < hash.size(); ++i) {
        out[i * 2u] = kHex[(hash[i] >> 4u) & 0x0fu];
        out[i * 2u + 1u] = kHex[hash[i] & 0x0fu];
    }
    return out;
}

bool is_zero_hash(const ContentHash & hash) noexcept {
    uint8_t acc = 0;
    for (uint8_t b : hash) acc |= b;
    return acc == 0;
}

// ---------------------------------------------------------------------------
// Runtime implementation
// ---------------------------------------------------------------------------
struct ActiveBinding {
    AdapterHandle handle{};
    uint64_t activation_id = 0;
};

struct TargetState {
    std::vector<ActiveBinding> bindings;
    std::vector<std::vector<ActiveBinding>> history;
    uint64_t generation = 0;
};

struct Entry {
    Descriptor descriptor;
    ContentHash content_sha256{};
    std::vector<uint8_t> payload;
    uint64_t slot = 0;
    uint64_t generation = 1;
    bool evicted = false;
    bool loaded = false;
    uint64_t load_sequence = 0;
};

struct AdapterRuntime::Impl {
    ModelDescriptor model;
    uint64_t quota_bytes = 0;
    uint64_t used_bytes = 0;
    std::vector<Entry> entries;
    std::map<uint64_t, TargetState> targets;
    std::vector<Receipt> receipts;
    uint64_t next_activation_id = 1;
    uint64_t next_load_sequence = 1;
    uint64_t next_receipt_sequence = 1;
    bool model_ok = false;

    Impl(const ModelDescriptor & m, uint64_t quota) : model(m), quota_bytes(quota) {
        model_ok = !model.model_id.empty() && model.n_layers > 0 &&
                   model.hidden_size > 0 && quota_bytes > 0;
        for (uint32_t layer : model.forbidden_layers) {
            if (layer >= model.n_layers) model_ok = false;
        }
    }

    Entry * find_entry(uint64_t slot) noexcept {
        if (slot == 0 || slot > entries.size()) return nullptr;
        return &entries[static_cast<size_t>(slot - 1u)];
    }

    const Entry * find_entry(uint64_t slot) const noexcept {
        if (slot == 0 || slot > entries.size()) return nullptr;
        return &entries[static_cast<size_t>(slot - 1u)];
    }

    AdapterInfo info_from(const Entry & e) const {
        AdapterInfo info;
        info.descriptor = e.descriptor;
        info.descriptor.memory_bytes = e.descriptor.memory_bytes;
        info.content_sha256 = e.content_sha256;
        info.memory_bytes = e.descriptor.memory_bytes;
        info.handle.slot = e.slot;
        info.handle.generation = e.generation;
        info.loaded = e.loaded;
        info.load_sequence = e.load_sequence;
        return info;
    }

    Status validate_handle(AdapterHandle handle, Entry ** out) noexcept {
        if (handle.slot == 0 || handle.generation == 0) return Status::InvalidArgument;
        Entry * e = find_entry(handle.slot);
        if (e == nullptr) return Status::StaleHandle;
        if (e->evicted || e->generation != handle.generation) return Status::StaleHandle;
        if (out != nullptr) *out = e;
        return Status::Ok;
    }

    Status validate_handle_const(AdapterHandle handle, const Entry ** out) const noexcept {
        if (handle.slot == 0 || handle.generation == 0) return Status::InvalidArgument;
        const Entry * e = find_entry(handle.slot);
        if (e == nullptr) return Status::StaleHandle;
        if (e->evicted || e->generation != handle.generation) return Status::StaleHandle;
        if (out != nullptr) *out = e;
        return Status::Ok;
    }

    Status compatibility_status(const Descriptor & d) const noexcept {
        if (!model_ok) return Status::ModelIncompatible;
        if (!d.model_id.empty() && d.model_id != model.model_id) {
            return Status::ModelIncompatible;
        }
        const Shape & s = d.shape;
        if (s.n_layers != model.n_layers || s.hidden_size != model.hidden_size ||
            s.layer_first >= s.layer_last || s.layer_last > s.n_layers) {
            return Status::ShapeMismatch;
        }
        if (s.vocab_size != 0 && s.vocab_size != model.vocab_size) {
            return Status::ShapeMismatch;
        }
        switch (d.kind) {
            case Kind::Adapter:
                if (s.rank == 0) return Status::ShapeMismatch;
                break;
            case Kind::SteeringVector:
            case Kind::DolaProfile:
                if (s.rank != 0) return Status::ShapeMismatch;
                break;
            default:
                return Status::InvalidArgument;
        }
        for (uint32_t layer : model.forbidden_layers) {
            if (layer >= s.layer_first && layer < s.layer_last) {
                return Status::LayerForbidden;
            }
        }
        return Status::Ok;
    }

    bool entry_active(const Entry & e) const noexcept {
        for (const auto & kv : targets) {
            for (const ActiveBinding & b : kv.second.bindings) {
                if (b.handle.slot == e.slot) return true;
            }
        }
        return false;
    }

    Status validate_activation(ActivationHandle ah, TargetState ** out_target,
                               size_t * out_index) noexcept {
        if (ah.activation_id == 0 || ah.slot == 0 || ah.entry_generation == 0) {
            return Status::StaleHandle;
        }
        auto it = targets.find(ah.session_id);
        if (it == targets.end()) return Status::StaleHandle;
        TargetState & target = it->second;
        for (size_t i = 0; i < target.bindings.size(); ++i) {
            const ActiveBinding & b = target.bindings[i];
            if (b.activation_id != ah.activation_id) continue;
            if (b.handle.slot != ah.slot ||
                b.handle.generation != ah.entry_generation) {
                return Status::StaleHandle;
            }
            Entry * e = nullptr;
            const Status hs = validate_handle(b.handle, &e);
            if (hs != Status::Ok) return hs;
            if (e->generation != ah.entry_generation) return Status::StaleHandle;
            if (out_target != nullptr) *out_target = &target;
            if (out_index != nullptr) *out_index = i;
            return Status::Ok;
        }
        return Status::StaleHandle;
    }

    Descriptor descriptor_for_receipt(const Entry * e) const {
        return e != nullptr ? e->descriptor : Descriptor{};
    }

    Receipt make_receipt(const std::string & operation, Status status,
                         uint64_t session_id, AdapterHandle handle,
                         ActivationHandle activation, const Entry * entry,
                         uint64_t memory_bytes, uint64_t target_generation,
                         uint32_t evicted) {
        Receipt r;
        r.sequence = next_receipt_sequence++;
        r.operation = operation;
        r.status = status;
        r.status_tag = status_tag(status);
        r.session_id = session_id;
        r.handle = handle;
        r.activation = activation;
        if (entry != nullptr) {
            r.adapter_id = entry->descriptor.id;
            r.adapter_version = entry->descriptor.version;
            r.content_sha256 = entry->content_sha256;
            r.memory_bytes = entry->descriptor.memory_bytes;
        } else {
            r.memory_bytes = memory_bytes;
        }
        r.used_bytes = used_bytes;
        r.quota_bytes = quota_bytes;
        r.target_generation = target_generation;
        r.evicted = evicted;
        r.digest = compute_receipt_digest(r);
        receipts.push_back(r);
        return r;
    }

    uint64_t target_generation(uint64_t session_id) const noexcept {
        auto it = targets.find(session_id);
        return it == targets.end() ? 0u : it->second.generation;
    }

    Result finish_result(Result res, const std::string & operation,
                         uint64_t session_id, AdapterHandle handle,
                         const Entry * entry, uint64_t memory_bytes,
                         uint64_t target_generation_arg) {
        res.receipt = make_receipt(operation, res.status, session_id, handle,
                                   res.activation, entry, memory_bytes,
                                   target_generation_arg, res.evicted);
        return res;
    }
};

// ---------------------------------------------------------------------------
// AdapterRuntime
// ---------------------------------------------------------------------------
AdapterRuntime::AdapterRuntime(const ModelDescriptor & model, uint64_t quota_bytes)
        : impl_(new Impl(model, quota_bytes)) {}

AdapterRuntime::~AdapterRuntime() = default;

const ModelDescriptor & AdapterRuntime::model() const noexcept {
    return impl_->model;
}

uint64_t AdapterRuntime::quota_bytes() const noexcept {
    return impl_->quota_bytes;
}

uint64_t AdapterRuntime::used_bytes() const noexcept {
    return impl_->used_bytes;
}

bool AdapterRuntime::model_valid() const noexcept {
    return impl_->model_ok;
}

const std::vector<Receipt> & AdapterRuntime::receipts() const noexcept {
    return impl_->receipts;
}

Result AdapterRuntime::register_adapter(const Descriptor & descriptor,
                                        const std::vector<uint8_t> & payload) {
    Impl & im = *impl_;
    Result res;
    const ContentHash payload_hash = sha256(payload);
    Status status = Status::Ok;

    if (!im.model_ok) {
        status = Status::ModelIncompatible;
    } else if (descriptor.id.empty() || descriptor.version == 0) {
        status = Status::InvalidArgument;
    } else if (descriptor.kind != Kind::Adapter &&
               descriptor.kind != Kind::SteeringVector &&
               descriptor.kind != Kind::DolaProfile) {
        status = Status::InvalidArgument;
    } else if (descriptor.scope != Scope::Session &&
               descriptor.scope != Scope::Global) {
        status = Status::InvalidArgument;
    } else if (descriptor.rights != Rights::Allowed) {
        status = Status::Unauthorized;
    } else if (descriptor.license.empty()) {
        status = Status::InvalidArgument;
    } else {
        const Status cs = im.compatibility_status(descriptor);
        if (cs != Status::Ok) {
            status = cs;
        } else {
            const size_t expected = expected_payload_bytes(descriptor.kind,
                                                           descriptor.shape);
            if (expected == 0 || payload.size() != expected) {
                status = Status::ShapeMismatch;
            } else if (descriptor.memory_bytes != payload.size()) {
                status = Status::MemoryMismatch;
            } else if (!is_zero_hash(descriptor.content_sha256) &&
                       descriptor.content_sha256 != payload_hash) {
                status = Status::Tampered;
            }
        }
    }

    if (status == Status::Ok) {
        for (const Entry & e : im.entries) {
            if (!e.evicted && e.descriptor.id == descriptor.id &&
                e.descriptor.version == descriptor.version) {
                status = Status::Conflict;
                break;
            }
        }
    }

    res.status = status;
    if (status == Status::Ok) {
        Entry e;
        e.descriptor = descriptor;
        e.descriptor.content_sha256 = payload_hash;
        e.content_sha256 = payload_hash;
        e.payload = payload;
        e.slot = static_cast<uint64_t>(im.entries.size()) + 1u;
        e.generation = 1;
        im.entries.push_back(std::move(e));
        const Entry & stored = im.entries.back();
        res.handle.slot = stored.slot;
        res.handle.generation = stored.generation;
        res = im.finish_result(res, "register", 0, res.handle, &stored,
                               payload.size(), 0);
    } else {
        // Echo descriptor identity into receipt fields without an entry.
        const uint64_t mem = payload.size();
        Receipt r = im.make_receipt("register", status, 0, res.handle,
                                    res.activation, nullptr, mem, 0, 0);
        r.adapter_id = descriptor.id;
        r.adapter_version = descriptor.version;
        r.content_sha256 = payload_hash;
        r.digest = compute_receipt_digest(r);
        im.receipts.back() = r;
        res.receipt = r;
    }
    return res;
}

Result AdapterRuntime::load_adapter(AdapterHandle handle) {
    Impl & im = *impl_;
    Result res;
    Entry * entry = nullptr;
    Status status = im.validate_handle(handle, &entry);
    if (status == Status::Ok) {
        const ContentHash stored_hash = sha256(entry->payload);
        if (stored_hash != entry->content_sha256) {
            status = Status::Tampered;
        }
    }
    if (status == Status::Ok) {
        const uint64_t mem = entry->descriptor.memory_bytes;
        if (mem > im.quota_bytes) {
            status = Status::OverBudget;
        } else if (!entry->loaded) {
            uint64_t need = 0;
            if (mem > im.quota_bytes - im.used_bytes) {
                need = mem - (im.quota_bytes - im.used_bytes);
            }
            if (need > 0) {
                struct Candidate {
                    size_t index;
                    int32_t priority;
                    uint64_t load_sequence;
                    uint64_t slot;
                };
                std::vector<Candidate> candidates;
                for (size_t i = 0; i < im.entries.size(); ++i) {
                    const Entry & e = im.entries[i];
                    if (i == static_cast<size_t>(entry->slot - 1u)) continue;
                    if (!e.loaded || e.evicted) continue;
                    if (im.entry_active(e)) continue;
                    Candidate c{i, e.descriptor.priority, e.load_sequence, e.slot};
                    candidates.push_back(c);
                }
                std::sort(candidates.begin(), candidates.end(),
                          [](const Candidate & a, const Candidate & b) {
                              if (a.priority != b.priority) {
                                  return a.priority < b.priority;
                              }
                              if (a.load_sequence != b.load_sequence) {
                                  return a.load_sequence < b.load_sequence;
                              }
                              return a.slot < b.slot;
                          });
                uint64_t freed = 0;
                size_t take = 0;
                while (take < candidates.size() && freed < need) {
                    const Entry & e = im.entries[candidates[take].index];
                    freed += e.descriptor.memory_bytes;
                    ++take;
                }
                if (freed < need) {
                    status = Status::OverBudget;
                } else {
                    for (size_t k = 0; k < take; ++k) {
                        Entry & ev = im.entries[candidates[k].index];
                        ev.loaded = false;
                        ev.evicted = true;
                        ev.generation += 1;
                        im.used_bytes -= ev.descriptor.memory_bytes;
                        res.evicted += 1;
                    }
                    entry->loaded = true;
                    entry->load_sequence = im.next_load_sequence++;
                    im.used_bytes += mem;
                }
            } else {
                entry->loaded = true;
                entry->load_sequence = im.next_load_sequence++;
                im.used_bytes += mem;
            }
        }
    }
    res.status = status;
    if (status == Status::Ok) {
        res.handle = handle;
    }
    res = im.finish_result(res, "load", 0, handle, entry, 0,
                           im.target_generation(0));
    return res;
}

Result AdapterRuntime::load_adapter(AdapterHandle handle,
                                    const std::vector<uint8_t> & payload) {
    Impl & im = *impl_;
    Entry * entry = nullptr;
    Status pre = im.validate_handle(handle, &entry);
    if (pre == Status::StaleHandle || pre == Status::InvalidArgument) {
        Result res;
        res.status = pre;
        return im.finish_result(res, "load", 0, handle, nullptr, 0,
                                im.target_generation(0));
    }
    if (pre == Status::Ok) {
        const ContentHash supplied = sha256(payload);
        if (supplied != entry->content_sha256) {
            Result res;
            res.status = Status::Tampered;
            return im.finish_result(res, "load", 0, handle, entry,
                                    payload.size(), im.target_generation(0));
        }
        // Fall through to the canonical stored-payload load path.
        return load_adapter(handle);
    }
    return load_adapter(handle);
}

Result AdapterRuntime::activate(AdapterHandle handle, uint64_t session_id) {
    Impl & im = *impl_;
    Result res;
    Entry * entry = nullptr;
    Status status = im.validate_handle(handle, &entry);
    if (status == Status::Ok) {
        if (entry->descriptor.rights != Rights::Allowed) {
            status = Status::Unauthorized;
        } else if (sha256(entry->payload) != entry->content_sha256) {
            status = Status::Tampered;
        } else {
            const Status cs = im.compatibility_status(entry->descriptor);
            if (cs != Status::Ok) status = cs;
        }
    }
    if (status == Status::Ok) {
        const Scope scope = entry->descriptor.scope;
        if ((scope == Scope::Global && session_id != 0) ||
            (scope == Scope::Session && session_id == 0)) {
            status = Status::InvalidArgument;
        }
    }
    if (status == Status::Ok && !entry->loaded) {
        status = Status::NotLoaded;
    }
    if (status == Status::Ok) {
        auto it = im.targets.find(session_id);
        if (it != im.targets.end()) {
            for (const ActiveBinding & b : it->second.bindings) {
                const Entry * other = im.find_entry(b.handle.slot);
                if (other != nullptr &&
                    other->descriptor.kind == entry->descriptor.kind) {
                    status = Status::Conflict;
                    break;
                }
            }
        }
    }
    if (status == Status::Ok) {
        TargetState & target = im.targets[session_id];
        target.history.push_back(target.bindings);
        ActiveBinding binding;
        binding.handle.slot = entry->slot;
        binding.handle.generation = entry->generation;
        binding.activation_id = im.next_activation_id++;
        target.bindings.push_back(binding);
        target.generation += 1;
        res.activation.session_id = session_id;
        res.activation.slot = entry->slot;
        res.activation.entry_generation = entry->generation;
        res.activation.activation_id = binding.activation_id;
        res.handle = handle;
    }
    res.status = status;
    res = im.finish_result(res, "activate", session_id, handle, entry, 0,
                           im.target_generation(session_id));
    return res;
}

Result AdapterRuntime::swap(AdapterHandle incoming, uint64_t session_id) {
    return swap(incoming, session_id, ActivationHandle{});
}

Result AdapterRuntime::swap(AdapterHandle incoming, uint64_t session_id,
                            ActivationHandle expected_current) {
    Impl & im = *impl_;
    Result res;
    Entry * entry = nullptr;
    Status status = im.validate_handle(incoming, &entry);
    if (status == Status::Ok) {
        if (entry->descriptor.rights != Rights::Allowed) {
            status = Status::Unauthorized;
        } else if (sha256(entry->payload) != entry->content_sha256) {
            status = Status::Tampered;
        } else {
            const Status cs = im.compatibility_status(entry->descriptor);
            if (cs != Status::Ok) status = cs;
        }
    }
    if (status == Status::Ok) {
        const Scope scope = entry->descriptor.scope;
        if ((scope == Scope::Global && session_id != 0) ||
            (scope == Scope::Session && session_id == 0)) {
            status = Status::InvalidArgument;
        }
    }
    if (status == Status::Ok && !entry->loaded) {
        status = Status::NotLoaded;
    }

    TargetState * target = nullptr;
    size_t current_index = 0;
    bool has_current = false;
    if (status == Status::Ok) {
        auto it = im.targets.find(session_id);
        if (it == im.targets.end()) {
            status = Status::Missing;
        } else {
            target = &it->second;
            for (size_t i = 0; i < target->bindings.size(); ++i) {
                const Entry * other = im.find_entry(target->bindings[i].handle.slot);
                if (other != nullptr &&
                    other->descriptor.kind == entry->descriptor.kind) {
                    current_index = i;
                    has_current = true;
                    break;
                }
            }
            if (!has_current) status = Status::Missing;
        }
    }
    if (status == Status::Ok && expected_current.activation_id != 0) {
        TargetState * expected_target = nullptr;
        size_t expected_index = 0;
        const Status es = im.validate_activation(expected_current, &expected_target,
                                                  &expected_index);
        if (es != Status::Ok) {
            status = Status::StaleHandle;
        } else if (expected_target != target || expected_index != current_index) {
            status = Status::Conflict;
        }
    }
    if (status == Status::Ok) {
        const ActiveBinding & cur = target->bindings[current_index];
        if (cur.handle.slot == entry->slot) {
            status = Status::Conflict;
        }
    }
    if (status == Status::Ok) {
        target->history.push_back(target->bindings);
        ActiveBinding binding;
        binding.handle.slot = entry->slot;
        binding.handle.generation = entry->generation;
        binding.activation_id = im.next_activation_id++;
        target->bindings[current_index] = binding;
        target->generation += 1;
        res.activation.session_id = session_id;
        res.activation.slot = entry->slot;
        res.activation.entry_generation = entry->generation;
        res.activation.activation_id = binding.activation_id;
        res.handle = incoming;
    }
    res.status = status;
    res = im.finish_result(res, "swap", session_id, incoming, entry, 0,
                           im.target_generation(session_id));
    return res;
}

Result AdapterRuntime::deactivate(ActivationHandle handle) {
    Impl & im = *impl_;
    Result res;
    TargetState * target = nullptr;
    size_t index = 0;
    Status status = im.validate_activation(handle, &target, &index);
    if (status == Status::Ok) {
        target->history.push_back(target->bindings);
        target->bindings.erase(target->bindings.begin() +
                               static_cast<std::ptrdiff_t>(index));
        target->generation += 1;
        res.activation = handle;
    }
    res.status = status;
    const Entry * entry = im.find_entry(handle.slot);
    if (entry != nullptr && (entry->evicted ||
                             entry->generation != handle.entry_generation)) {
        entry = nullptr;
    }
    res = im.finish_result(res, "deactivate", handle.session_id,
                           AdapterHandle{handle.slot, handle.entry_generation},
                           entry, 0, im.target_generation(handle.session_id));
    return res;
}

Result AdapterRuntime::rollback(uint64_t session_id) {
    return rollback(session_id, ActivationHandle{});
}

Result AdapterRuntime::rollback(uint64_t session_id,
                                ActivationHandle expected_current) {
    Impl & im = *impl_;
    Result res;
    Status status = Status::Ok;
    TargetState * target = nullptr;
    if (expected_current.activation_id != 0) {
        TargetState * exp_target = nullptr;
        size_t exp_index = 0;
        const Status es = im.validate_activation(expected_current, &exp_target,
                                                  &exp_index);
        if (es != Status::Ok || expected_current.session_id != session_id) {
            status = Status::StaleHandle;
        } else {
            target = exp_target;
        }
    }
    if (status == Status::Ok && target == nullptr) {
        auto it = im.targets.find(session_id);
        if (it != im.targets.end()) {
            target = &it->second;
        }
    }
    if (status == Status::Ok) {
        if (target == nullptr || target->history.empty()) {
            status = Status::NoHistory;
        }
    }
    std::vector<ActiveBinding> restored;
    if (status == Status::Ok) {
        const std::vector<ActiveBinding> & snapshot = target->history.back();
        for (const ActiveBinding & b : snapshot) {
            Entry * e = nullptr;
            const Status hs = im.validate_handle(b.handle, &e);
            if (hs != Status::Ok || !e->loaded) {
                status = Status::StaleHandle;
                break;
            }
        }
        if (status == Status::Ok) {
            restored.reserve(snapshot.size());
            for (const ActiveBinding & b : snapshot) {
                ActiveBinding nb;
                nb.handle = b.handle;
                nb.activation_id = im.next_activation_id++;
                restored.push_back(nb);
            }
        }
    }
    if (status == Status::Ok) {
        target->history.pop_back();
        target->bindings = std::move(restored);
        target->generation += 1;
        if (target->bindings.size() == 1) {
            const ActiveBinding & b = target->bindings.front();
            res.activation.session_id = session_id;
            res.activation.slot = b.handle.slot;
            res.activation.entry_generation = b.handle.generation;
            res.activation.activation_id = b.activation_id;
        }
    }
    res.status = status;
    res = im.finish_result(res, "rollback", session_id, AdapterHandle{}, nullptr,
                           0, im.target_generation(session_id));
    return res;
}

ResolveResult AdapterRuntime::resolve(uint64_t session_id) {
    Impl & im = *impl_;
    ResolveResult out;
    bool entry_error = false;
    const TargetState * global_target = nullptr;
    const TargetState * session_target = nullptr;
    auto git = im.targets.find(0);
    if (git != im.targets.end()) global_target = &git->second;
    if (session_id != 0) {
        auto sit = im.targets.find(session_id);
        if (sit != im.targets.end()) session_target = &sit->second;
    } else {
        session_target = global_target;
    }

    for (int k = 0; k < 3 && !entry_error; ++k) {
        const Kind kind = static_cast<Kind>(k);
        struct Pick {
            bool valid = false;
            const Entry * entry = nullptr;
            ActivationHandle activation{};
            bool is_session = false;
        };
        Pick best;
        auto consider = [&](const TargetState * target, bool is_session) {
            if (target == nullptr) return;
            for (const ActiveBinding & b : target->bindings) {
                const Entry * e = im.find_entry(b.handle.slot);
                if (e == nullptr || e->evicted ||
                    e->generation != b.handle.generation || !e->loaded) {
                    entry_error = true;
                    return;
                }
                if (e->descriptor.kind != kind) continue;
                ActivationHandle ah;
                ah.session_id = is_session ? session_id : 0;
                ah.slot = e->slot;
                ah.entry_generation = e->generation;
                ah.activation_id = b.activation_id;
                bool take = !best.valid;
                if (!take) {
                    const Descriptor & nd = e->descriptor;
                    const Descriptor & bd = best.entry->descriptor;
                    if (nd.priority != bd.priority) {
                        take = nd.priority > bd.priority;
                    } else if (is_session != best.is_session) {
                        take = is_session;
                    } else {
                        take = b.activation_id > best.activation.activation_id;
                    }
                }
                if (take) {
                    best.valid = true;
                    best.entry = e;
                    best.activation = ah;
                    best.is_session = is_session;
                }
            }
        };
        // When session_id == 0, session_target aliases global_target; avoid
        // considering it twice (same pick either way).
        consider(global_target, false);
        if (session_id != 0) consider(session_target, true);
        if (best.valid) {
            ResolvedBinding rb;
            rb.info = im.info_from(*best.entry);
            rb.activation = best.activation;
            rb.scope = best.entry->descriptor.scope;
            out.bindings.push_back(rb);
        }
    }

    if (entry_error) {
        out.status = Status::StaleHandle;
        out.bindings.clear();
    } else {
        std::sort(out.bindings.begin(), out.bindings.end(),
                  [](const ResolvedBinding & a, const ResolvedBinding & b) {
                      if (a.info.descriptor.priority != b.info.descriptor.priority) {
                          return a.info.descriptor.priority >
                                 b.info.descriptor.priority;
                      }
                      const int ka = static_cast<int>(a.info.descriptor.kind);
                      const int kb = static_cast<int>(b.info.descriptor.kind);
                      if (ka != kb) return ka < kb;
                      return a.activation.activation_id <
                             b.activation.activation_id;
                  });
        out.status = Status::Ok;
    }
    out.receipt = im.make_receipt("resolve", out.status, session_id,
                                  AdapterHandle{}, ActivationHandle{}, nullptr, 0,
                                  im.target_generation(session_id), 0);
    return out;
}

Result AdapterRuntime::verify_integrity(AdapterHandle handle) {
    Impl & im = *impl_;
    Result res;
    Entry * entry = nullptr;
    Status status = im.validate_handle(handle, &entry);
    if (status == Status::Ok) {
        if (sha256(entry->payload) != entry->content_sha256) {
            status = Status::Tampered;
        }
    }
    res.status = status;
    if (status == Status::Ok) res.handle = handle;
    res = im.finish_result(res, "verify-integrity", 0, handle, entry, 0,
                           im.target_generation(0));
    return res;
}

Status AdapterRuntime::inspect(AdapterHandle handle, AdapterInfo * out) const {
    const Entry * entry = nullptr;
    const Status status = impl_->validate_handle_const(handle, &entry);
    if (status != Status::Ok) return status;
    if (out != nullptr) *out = impl_->info_from(*entry);
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// ActivationGuard
// ---------------------------------------------------------------------------
ActivationGuard::ActivationGuard(AdapterRuntime & runtime,
                                 ActivationHandle handle) noexcept
        : runtime_(&runtime), handle_(handle), armed_(handle.activation_id != 0) {}

ActivationGuard::~ActivationGuard() {
    if (armed_ && runtime_ != nullptr) {
        (void)runtime_->deactivate(handle_);
    }
}

ActivationGuard::ActivationGuard(ActivationGuard && other) noexcept
        : runtime_(other.runtime_), handle_(other.handle_), armed_(other.armed_) {
    other.runtime_ = nullptr;
    other.handle_ = ActivationHandle{};
    other.armed_ = false;
}

ActivationGuard & ActivationGuard::operator=(ActivationGuard && other) noexcept {
    if (this != &other) {
        if (armed_ && runtime_ != nullptr) {
            (void)runtime_->deactivate(handle_);
        }
        runtime_ = other.runtime_;
        handle_ = other.handle_;
        armed_ = other.armed_;
        other.runtime_ = nullptr;
        other.handle_ = ActivationHandle{};
        other.armed_ = false;
    }
    return *this;
}

ActivationHandle ActivationGuard::release() noexcept {
    ActivationHandle h = handle_;
    runtime_ = nullptr;
    handle_ = ActivationHandle{};
    armed_ = false;
    return h;
}

bool ActivationGuard::deactivate_now() noexcept {
    if (!armed_ || runtime_ == nullptr) {
        armed_ = false;
        return true;
    }
    const Result r = runtime_->deactivate(handle_);
    armed_ = false;
    runtime_ = nullptr;
    handle_ = ActivationHandle{};
    return r.status == Status::Ok || r.status == Status::StaleHandle;
}

} // namespace adapter_runtime
} // namespace cyber_llama
