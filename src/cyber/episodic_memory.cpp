// Clean-room deterministic episodic / semantic memory index.
// Pure C++17, no external dependencies, no I/O.
//
// All scoring, merging and receipt generation are deterministic functions of
// the stored entries and the query. Byte accounting is a logical model (fixed
// struct bytes plus owned buffer sizes), so it is reproducible across runs.

#include "cyber_llama/episodic_memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <utility>

namespace cyber_llama {
namespace episodic {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (clean-room, compact)
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t value, int bits) {
    return (value >> bits) | (value << (32 - bits));
}

class Sha256 {
public:
    Sha256() = default;

    void update(const unsigned char * data, size_t length) {
        total_bytes_ += length;
        while (length > 0) {
            const size_t take = std::min(length, sizeof(block_) - block_len_);
            std::memcpy(block_ + block_len_, data, take);
            block_len_ += take;
            data += take;
            length -= take;
            if (block_len_ == sizeof(block_)) {
                compress(block_);
                block_len_ = 0;
            }
        }
    }

    std::string final_hex() {
        const uint64_t bit_length = total_bytes_ * 8;
        const unsigned char marker = 0x80;
        update(&marker, 1);
        const unsigned char zero = 0;
        while (block_len_ != 56) {
            update(&zero, 1);
        }
        unsigned char length_bytes[8];
        for (int i = 0; i < 8; ++i) {
            length_bytes[i] = static_cast<unsigned char>((bit_length >> (56 - 8 * i)) & 0xff);
        }
        update(length_bytes, 8);

        static const char * digits = "0123456789abcdef";
        std::string hex;
        hex.reserve(64);
        for (uint32_t word : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                hex.push_back(digits[(word >> shift) & 0xf]);
            }
        }
        return hex;
    }

private:
    void compress(const unsigned char * data) {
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

        uint32_t words[64];
        for (int i = 0; i < 16; ++i) {
            words[i] = (static_cast<uint32_t>(data[4 * i]) << 24) |
                       (static_cast<uint32_t>(data[4 * i + 1]) << 16) |
                       (static_cast<uint32_t>(data[4 * i + 2]) << 8) |
                       static_cast<uint32_t>(data[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(words[i - 15], 7) ^ rotr32(words[i - 15], 18) ^ (words[i - 15] >> 3);
            const uint32_t s1 = rotr32(words[i - 2], 17) ^ rotr32(words[i - 2], 19) ^ (words[i - 2] >> 10);
            words[i] = words[i - 16] + s0 + words[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + k[i] + words[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    unsigned char block_[64] = {};
    size_t        block_len_ = 0;
    uint64_t      total_bytes_ = 0;
};

// -----------------------------------------------------------------------------
// Canonical little-endian serialization
// -----------------------------------------------------------------------------

void append_u32(std::string & out, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
    }
}

void append_u64(std::string & out, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
    }
}

void append_f32(std::string & out, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u32(out, bits);
}

void append_f64(std::string & out, double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u64(out, bits);
}

void append_bool(std::string & out, bool value) {
    out.push_back(value ? '\x01' : '\x00');
}

void append_str(std::string & out, std::string_view value) {
    append_u32(out, static_cast<uint32_t>(value.size()));
    if (!value.empty()) {
        out.append(value.data(), value.size());
    }
}

void append_feature(std::string & out, const FeatureVector & feature) {
    append_u32(out, feature.dim);
    out.push_back(static_cast<char>(feature.encoding));
    append_u32(out, static_cast<uint32_t>(feature.sparse.size()));
    for (const SparseTerm & term : feature.sparse) {
        append_u32(out, term.index);
        append_f32(out, term.value);
    }
    append_u32(out, static_cast<uint32_t>(feature.codes.size()));
    for (int8_t code : feature.codes) {
        out.push_back(static_cast<char>(code));
    }
    append_f32(out, feature.scale);
}

std::string canonical_config(const MemoryConfig & config) {
    std::string out;
    append_str(out, "episodic-config-v1");
    append_u32(out, config.max_entries);
    append_u64(out, config.max_bytes);
    append_u32(out, config.max_dim);
    append_u32(out, config.max_nnz);
    append_u32(out, config.max_payload_bytes);
    append_u32(out, config.max_key_bytes);
    append_u32(out, config.max_parents);
    append_u32(out, config.max_generation);
    append_f64(out, config.min_importance);
    append_f64(out, config.max_importance);
    append_u32(out, static_cast<uint32_t>(config.eviction));
    return out;
}

// -----------------------------------------------------------------------------
// Small numeric helpers
// -----------------------------------------------------------------------------

double clamp01(double value) {
    if (!(value == value)) {
        return 0.0;
    }
    if (value < 0.0) {
        return 0.0;
    }
    if (value > 1.0) {
        return 1.0;
    }
    return value;
}

std::string nodata_reason(const char * reason) {
    return std::string("NODATA:") + reason;
}

std::string nodata_id(const char * reason, uint64_t id) {
    return nodata_reason(reason) + ":" + std::to_string(id);
}

// -----------------------------------------------------------------------------
// Feature helpers
// -----------------------------------------------------------------------------

// Non-zero (index, value) terms in ascending index order for any encoding.
std::vector<SparseTerm> feature_terms(const FeatureVector & feature) {
    std::vector<SparseTerm> out;
    if (feature.encoding == VectorEncoding::Sparse) {
        out = feature.sparse;
        return out;
    }
    out.reserve(feature.dim);
    for (uint32_t i = 0; i < feature.dim; ++i) {
        const float value = feature.scale * static_cast<float>(feature.codes[i]);
        if (value != 0.0f) {
            out.push_back(SparseTerm{i, value});
        }
    }
    return out;
}

std::vector<SparseTerm> merge_terms(const std::vector<SparseTerm> & a,
                                    const std::vector<SparseTerm> & b,
                                    double weight_a,
                                    double weight_b,
                                    double weight_sum) {
    std::vector<SparseTerm> out;
    out.reserve(a.size() + b.size());
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() || j < b.size()) {
        if (j == b.size() || (i < a.size() && a[i].index < b[j].index)) {
            out.push_back(SparseTerm{a[i].index, static_cast<float>(a[i].value * weight_a / weight_sum)});
            ++i;
        } else if (i == a.size() || b[j].index < a[i].index) {
            out.push_back(SparseTerm{b[j].index, static_cast<float>(b[j].value * weight_b / weight_sum)});
            ++j;
        } else {
            const double value = (a[i].value * weight_a + b[j].value * weight_b) / weight_sum;
            out.push_back(SparseTerm{a[i].index, static_cast<float>(value)});
            ++i;
            ++j;
        }
    }
    return out;
}

// Keeps at most max_terms non-zero terms, preferring the largest magnitudes,
// then returns them in ascending index order.
std::vector<SparseTerm> prune_terms(std::vector<SparseTerm> terms, uint32_t max_terms) {
    terms.erase(std::remove_if(terms.begin(), terms.end(),
                               [](const SparseTerm & term) { return term.value == 0.0f; }),
                terms.end());
    if (terms.size() > max_terms) {
        std::sort(terms.begin(), terms.end(), [](const SparseTerm & a, const SparseTerm & b) {
            const float aa = std::fabs(a.value);
            const float bb = std::fabs(b.value);
            if (aa != bb) {
                return aa > bb;
            }
            return a.index < b.index;
        });
        terms.resize(max_terms);
    }
    std::sort(terms.begin(), terms.end(),
              [](const SparseTerm & a, const SparseTerm & b) { return a.index < b.index; });
    return terms;
}

FeatureVector merge_features(const FeatureVector & a,
                             const FeatureVector & b,
                             double weight_a,
                             double weight_b,
                             uint32_t max_nnz,
                             uint32_t max_dim) {
    FeatureVector out;
    if (a.dim == 0 || a.dim != b.dim || a.dim > max_dim) {
        return out;
    }
    out.dim = a.dim;

    double wa = weight_a;
    double wb = weight_b;
    if (!(wa > 0.0) && !(wb > 0.0)) {
        wa = 0.5;
        wb = 0.5;
    }
    const double weight_sum = wa + wb;
    std::vector<SparseTerm> terms = merge_terms(feature_terms(a), feature_terms(b), wa, wb, weight_sum);

    if (a.encoding == VectorEncoding::QuantizedInt8 && b.encoding == VectorEncoding::QuantizedInt8) {
        out.encoding = VectorEncoding::QuantizedInt8;
        float max_abs = 0.0f;
        for (const SparseTerm & term : terms) {
            max_abs = std::max(max_abs, std::fabs(term.value));
        }
        out.scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        out.codes.assign(out.dim, 0);
        for (const SparseTerm & term : terms) {
            long code = std::lround(static_cast<double>(term.value) / static_cast<double>(out.scale));
            code = std::max<long>(-127, std::min<long>(127, code));
            out.codes[term.index] = static_cast<int8_t>(code);
        }
    } else {
        out.encoding = VectorEncoding::Sparse;
        out.scale = 1.0f;
        out.sparse = prune_terms(std::move(terms), max_nnz);
    }
    return out;
}

void accumulate_feature(const FeatureVector & feature, double weight, std::vector<double> & acc) {
    if (feature.encoding == VectorEncoding::Sparse) {
        for (const SparseTerm & term : feature.sparse) {
            if (term.index < acc.size()) {
                acc[term.index] += static_cast<double>(term.value) * weight;
            }
        }
        return;
    }
    for (uint32_t i = 0; i < feature.dim && i < acc.size(); ++i) {
        const double value = static_cast<double>(feature.scale) * static_cast<double>(feature.codes[i]);
        acc[i] += value * weight;
    }
}

// Weighted mean of a group, emitted as a bounded sparse vector.
FeatureVector summarize_features(const std::vector<const MemoryEntry *> & group,
                                 uint32_t max_terms,
                                 uint32_t max_dim) {
    FeatureVector out;
    if (group.empty()) {
        return out;
    }
    const uint32_t dim = group.front()->features.dim;
    if (dim == 0 || dim > max_dim) {
        return out;
    }
    for (const MemoryEntry * entry : group) {
        if (entry->features.dim != dim) {
            return out;
        }
    }
    std::vector<double> acc(dim, 0.0);
    double weight_sum = 0.0;
    for (const MemoryEntry * entry : group) {
        const double weight = std::max(entry->importance, 1e-3);
        accumulate_feature(entry->features, weight, acc);
        weight_sum += weight;
    }
    if (!(weight_sum > 0.0)) {
        return out;
    }
    std::vector<SparseTerm> terms;
    terms.reserve(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        const double value = acc[i] / weight_sum;
        if (std::fabs(value) > 1e-12) {
            terms.push_back(SparseTerm{i, static_cast<float>(value)});
        }
    }
    out.dim = dim;
    out.encoding = VectorEncoding::Sparse;
    out.scale = 1.0f;
    out.sparse = prune_terms(std::move(terms), max_terms);
    return out;
}

std::vector<uint64_t> combine_parents(const MemoryEntry & a,
                                     const MemoryEntry & b,
                                     uint32_t cap) {
    std::vector<uint64_t> parents = a.parents;
    parents.insert(parents.end(), b.parents.begin(), b.parents.end());
    parents.push_back(a.id);
    parents.push_back(b.id);
    std::sort(parents.begin(), parents.end());
    parents.erase(std::unique(parents.begin(), parents.end()), parents.end());
    if (parents.size() > cap) {
        parents.resize(cap);
    }
    return parents;
}

std::string truncate(std::string value, uint32_t limit) {
    if (value.size() > limit) {
        value.resize(limit);
    }
    return value;
}

// -----------------------------------------------------------------------------
// Canonical recall receipt
// -----------------------------------------------------------------------------

std::string canonical_recall(const RecallQuery & query, const RecallResult & result) {
    std::string out;
    append_str(out, "episodic-recall-result-v1");
    append_feature(out, query.features);
    append_str(out, query.key_hint);
    append_str(out, query.claim_key);
    append_u32(out, query.top_k);
    append_u64(out, query.now);
    append_f64(out, query.min_score);
    append_bool(out, query.allow_quarantined);
    append_bool(out, query.allow_stale);
    append_f64(out, query.importance_weight);
    append_f64(out, query.recency_weight);
    append_f64(out, query.recency_half_life);
    append_f64(out, query.staleness_penalty);
    append_u32(out, static_cast<uint32_t>(result.hits.size()));
    for (const RecallHit & hit : result.hits) {
        append_u64(out, hit.entry_id);
        append_f64(out, hit.similarity);
        append_f64(out, hit.score);
        append_u32(out, static_cast<uint32_t>(hit.disposition));
        append_str(out, hit.receipt);
    }
    append_u32(out, static_cast<uint32_t>(result.rejected.size()));
    for (const RecallHit & hit : result.rejected) {
        append_u64(out, hit.entry_id);
        append_u32(out, static_cast<uint32_t>(hit.disposition));
        append_str(out, hit.reason);
    }
    append_u32(out, result.stats.considered);
    append_u32(out, result.stats.accepted);
    append_u32(out, result.stats.stale);
    append_u32(out, result.stats.conflict);
    append_u32(out, result.stats.quarantined);
    append_u32(out, result.stats.tampered);
    append_u32(out, result.stats.shape);
    append_u32(out, result.stats.below_score);
    append_u32(out, result.stats.truncated);
    return out;
}

} // namespace

// -----------------------------------------------------------------------------
// Status vocabulary
// -----------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::NoData: return "NoData";
        case Status::Invalid: return "Invalid";
        case Status::Tampered: return "Tampered";
        case Status::Conflict: return "Conflict";
        case Status::Quarantined: return "Quarantined";
        case Status::Stale: return "Stale";
        case Status::Evicted: return "Evicted";
        case Status::BudgetExceeded: return "BudgetExceeded";
        case Status::ShapeMismatch: return "ShapeMismatch";
    }
    return "NoData";
}

bool status_ok(Status status) noexcept {
    return status == Status::Ok;
}

std::string sha256_hex(std::string_view data) {
    Sha256 state;
    state.update(reinterpret_cast<const unsigned char *>(data.data()), data.size());
    return state.final_hex();
}

// -----------------------------------------------------------------------------
// Feature vectors
// -----------------------------------------------------------------------------

const char * vector_encoding_name(VectorEncoding encoding) noexcept {
    switch (encoding) {
        case VectorEncoding::Sparse: return "Sparse";
        case VectorEncoding::QuantizedInt8: return "QuantizedInt8";
    }
    return "Sparse";
}

uint64_t feature_bytes(const FeatureVector & vector) noexcept {
    return static_cast<uint64_t>(sizeof(FeatureVector)) +
           static_cast<uint64_t>(vector.sparse.size()) * sizeof(SparseTerm) +
           static_cast<uint64_t>(vector.codes.size()) * sizeof(int8_t);
}

bool feature_is_finite(const FeatureVector & vector) noexcept {
    if (!std::isfinite(vector.scale)) {
        return false;
    }
    for (const SparseTerm & term : vector.sparse) {
        if (!std::isfinite(term.value)) {
            return false;
        }
    }
    return true;
}

double feature_norm_sq(const FeatureVector & vector) noexcept {
    double sum = 0.0;
    if (vector.encoding == VectorEncoding::Sparse) {
        for (const SparseTerm & term : vector.sparse) {
            sum += static_cast<double>(term.value) * static_cast<double>(term.value);
        }
    } else {
        for (int8_t code : vector.codes) {
            const double value = static_cast<double>(vector.scale) * static_cast<double>(code);
            sum += value * value;
        }
    }
    return sum;
}

float feature_value(const FeatureVector & vector, uint32_t index) noexcept {
    if (index >= vector.dim) {
        return 0.0f;
    }
    if (vector.encoding == VectorEncoding::QuantizedInt8) {
        if (index >= vector.codes.size()) {
            return 0.0f;
        }
        return vector.scale * static_cast<float>(vector.codes[index]);
    }
    size_t lo = 0;
    size_t hi = vector.sparse.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (vector.sparse[mid].index < index) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < vector.sparse.size() && vector.sparse[lo].index == index) {
        return vector.sparse[lo].value;
    }
    return 0.0f;
}

double feature_cosine(const FeatureVector & a, const FeatureVector & b) noexcept {
    if (a.dim == 0 || a.dim != b.dim) {
        return 0.0;
    }
    if ((a.encoding == VectorEncoding::QuantizedInt8 && a.codes.size() != a.dim) ||
        (b.encoding == VectorEncoding::QuantizedInt8 && b.codes.size() != b.dim)) {
        return 0.0;
    }
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;

    if (a.encoding == VectorEncoding::Sparse && b.encoding == VectorEncoding::Sparse) {
        size_t i = 0;
        size_t j = 0;
        while (i < a.sparse.size() || j < b.sparse.size()) {
            if (j == b.sparse.size() || (i < a.sparse.size() && a.sparse[i].index < b.sparse[j].index)) {
                norm_a += static_cast<double>(a.sparse[i].value) * a.sparse[i].value;
                ++i;
            } else if (i == a.sparse.size() || b.sparse[j].index < a.sparse[i].index) {
                norm_b += static_cast<double>(b.sparse[j].value) * b.sparse[j].value;
                ++j;
            } else {
                dot += static_cast<double>(a.sparse[i].value) * b.sparse[j].value;
                norm_a += static_cast<double>(a.sparse[i].value) * a.sparse[i].value;
                norm_b += static_cast<double>(b.sparse[j].value) * b.sparse[j].value;
                ++i;
                ++j;
            }
        }
    } else if (a.encoding == VectorEncoding::QuantizedInt8 && b.encoding == VectorEncoding::QuantizedInt8) {
        for (uint32_t k = 0; k < a.dim; ++k) {
            const double va = static_cast<double>(a.scale) * a.codes[k];
            const double vb = static_cast<double>(b.scale) * b.codes[k];
            dot += va * vb;
            norm_a += va * va;
            norm_b += vb * vb;
        }
    } else {
        const FeatureVector & sparse = a.encoding == VectorEncoding::Sparse ? a : b;
        const FeatureVector & other = a.encoding == VectorEncoding::Sparse ? b : a;
        norm_a = feature_norm_sq(a);
        norm_b = feature_norm_sq(b);
        for (const SparseTerm & term : sparse.sparse) {
            dot += static_cast<double>(term.value) * feature_value(other, term.index);
        }
    }

    const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        return 0.0;
    }
    const double cosine = dot / denom;
    if (!std::isfinite(cosine)) {
        return 0.0;
    }
    return std::max(-1.0, std::min(1.0, cosine));
}

// -----------------------------------------------------------------------------
// Entries and configuration
// -----------------------------------------------------------------------------

uint64_t entry_bytes(const MemoryEntry & entry) noexcept {
    uint64_t bytes = sizeof(MemoryEntry);
    bytes += entry.key.size();
    bytes += entry.provenance.size();
    bytes += entry.payload.size();
    bytes += entry.claim_key.size();
    bytes += entry.claim_value.size();
    bytes += entry.quarantine_reason.size();
    bytes += static_cast<uint64_t>(entry.parents.size()) * sizeof(uint64_t);
    bytes += static_cast<uint64_t>(entry.features.sparse.size()) * sizeof(SparseTerm);
    bytes += static_cast<uint64_t>(entry.features.codes.size()) * sizeof(int8_t);
    return bytes;
}

const char * eviction_policy_name(EvictionPolicy policy) noexcept {
    switch (policy) {
        case EvictionPolicy::ImportanceAwareLru: return "ImportanceAwareLru";
        case EvictionPolicy::Lru: return "Lru";
        case EvictionPolicy::Fifo: return "Fifo";
        case EvictionPolicy::HnswLike: return "HnswLike";
    }
    return "ImportanceAwareLru";
}

bool config_valid(const MemoryConfig & config, std::string * reason) {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };
    if (config.max_entries == 0) return fail("max-entries-zero");
    if (config.max_bytes == 0) return fail("max-bytes-zero");
    if (config.max_dim == 0) return fail("max-dim-zero");
    if (config.max_nnz == 0) return fail("max-nnz-zero");
    if (config.max_key_bytes == 0) return fail("max-key-bytes-zero");
    if (!std::isfinite(config.min_importance) || !std::isfinite(config.max_importance)) {
        return fail("importance-not-finite");
    }
    if (config.min_importance < 0.0 || config.max_importance > 1.0 ||
        config.min_importance > config.max_importance) {
        return fail("importance-range-invalid");
    }
    switch (config.eviction) {
        case EvictionPolicy::ImportanceAwareLru:
        case EvictionPolicy::Lru:
        case EvictionPolicy::Fifo:
        case EvictionPolicy::HnswLike:
            break;
        default:
            return fail("eviction-policy-invalid");
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return true;
}

const char * entry_problem_name(EntryProblem problem) noexcept {
    switch (problem) {
        case EntryProblem::None: return "None";
        case EntryProblem::Shape: return "Shape";
        case EntryProblem::NonFinite: return "NonFinite";
        case EntryProblem::ContentHash: return "ContentHash";
        case EntryProblem::Bounds: return "Bounds";
        case EntryProblem::Time: return "Time";
        case EntryProblem::Importance: return "Importance";
    }
    return "None";
}

EntryValidation validate_features(const FeatureVector & features, const MemoryConfig & config) {
    EntryValidation result;
    result.ok = false;
    if (features.dim == 0) {
        result.problem = EntryProblem::Shape;
        result.reason = "empty-dim";
        return result;
    }
    if (features.dim > config.max_dim) {
        result.problem = EntryProblem::Bounds;
        result.reason = "dim-exceeds-max";
        return result;
    }
    if (!std::isfinite(features.scale)) {
        result.problem = EntryProblem::NonFinite;
        result.reason = "scale-not-finite";
        return result;
    }
    if (features.encoding == VectorEncoding::Sparse) {
        if (!features.codes.empty()) {
            result.problem = EntryProblem::Shape;
            result.reason = "sparse-has-codes";
            return result;
        }
        if (features.sparse.size() > config.max_nnz) {
            result.problem = EntryProblem::Bounds;
            result.reason = "nnz-exceeds-max";
            return result;
        }
        uint32_t previous = 0;
        bool first = true;
        for (const SparseTerm & term : features.sparse) {
            if (term.index >= features.dim) {
                result.problem = EntryProblem::Shape;
                result.reason = "term-index-out-of-range";
                return result;
            }
            if (!first && term.index <= previous) {
                result.problem = EntryProblem::Shape;
                result.reason = "terms-not-strictly-increasing";
                return result;
            }
            if (!std::isfinite(term.value)) {
                result.problem = EntryProblem::NonFinite;
                result.reason = "term-value-not-finite";
                return result;
            }
            previous = term.index;
            first = false;
        }
    } else if (features.encoding == VectorEncoding::QuantizedInt8) {
        if (!features.sparse.empty()) {
            result.problem = EntryProblem::Shape;
            result.reason = "quantized-has-sparse";
            return result;
        }
        if (features.codes.size() != features.dim) {
            result.problem = EntryProblem::Shape;
            result.reason = "codes-size-mismatch";
            return result;
        }
        if (!(features.scale > 0.0f)) {
            result.problem = EntryProblem::NonFinite;
            result.reason = "scale-not-positive";
            return result;
        }
    } else {
        result.problem = EntryProblem::Shape;
        result.reason = "unknown-encoding";
        return result;
    }
    result.ok = true;
    result.reason.clear();
    return result;
}

EntryValidation validate_entry(const MemoryEntry & entry, const MemoryConfig & config) {
    EntryValidation result = validate_features(entry.features, config);
    if (!result.ok) {
        return result;
    }
    auto fail = [&result](EntryProblem problem, const char * why) {
        result.ok = false;
        result.problem = problem;
        result.reason = why;
        return result;
    };
    if (entry.key.empty()) return fail(EntryProblem::Bounds, "empty-key");
    if (entry.key.size() > config.max_key_bytes) return fail(EntryProblem::Bounds, "key-exceeds-max");
    if (entry.payload.size() > config.max_payload_bytes) return fail(EntryProblem::Bounds, "payload-exceeds-max");
    if (entry.parents.size() > config.max_parents) return fail(EntryProblem::Bounds, "parents-exceed-max");
    if (entry.generation > config.max_generation) return fail(EntryProblem::Bounds, "generation-exceeds-max");
    if (!std::isfinite(entry.importance)) return fail(EntryProblem::NonFinite, "importance-not-finite");
    if (entry.importance < config.min_importance || entry.importance > config.max_importance) {
        return fail(EntryProblem::Importance, "importance-out-of-range");
    }
    if (entry.valid_to != 0 && entry.valid_to < entry.valid_from) {
        return fail(EntryProblem::Time, "valid-to-before-valid-from");
    }
    if (entry.quarantined && entry.quarantine_reason.empty()) {
        return fail(EntryProblem::Bounds, "quarantine-reason-missing");
    }
    if (!entry.content_hash.empty() && entry.content_hash != entry_receipt(entry)) {
        return fail(EntryProblem::ContentHash, "content-hash-mismatch");
    }
    result.ok = true;
    result.problem = EntryProblem::None;
    result.reason.clear();
    return result;
}

// -----------------------------------------------------------------------------
// Canonical receipts
// -----------------------------------------------------------------------------

std::string canonical_entry_bytes(const MemoryEntry & entry) {
    std::string out;
    append_str(out, "episodic-entry-v1");
    append_u64(out, entry.id);
    append_str(out, entry.key);
    append_str(out, entry.provenance);
    append_str(out, entry.payload);
    append_feature(out, entry.features);
    append_str(out, entry.claim_key);
    append_str(out, entry.claim_value);
    append_f64(out, entry.importance);
    append_u64(out, entry.timestamp);
    append_u64(out, entry.last_access);
    append_u64(out, entry.access_count);
    append_u64(out, entry.valid_from);
    append_u64(out, entry.valid_to);
    append_u64(out, entry.last_decay);
    append_u32(out, entry.generation);
    append_u32(out, static_cast<uint32_t>(entry.parents.size()));
    for (uint64_t parent : entry.parents) {
        append_u64(out, parent);
    }
    append_bool(out, entry.pinned);
    append_bool(out, entry.quarantined);
    append_str(out, entry.quarantine_reason);
    return out;
}

std::string entry_receipt(const MemoryEntry & entry) {
    return sha256_hex(canonical_entry_bytes(entry));
}

bool entry_hash_matches(const MemoryEntry & entry) {
    return !entry.content_hash.empty() && entry.content_hash == entry_receipt(entry);
}

void seal_entry(MemoryEntry & entry) {
    entry.content_hash = entry_receipt(entry);
}

// -----------------------------------------------------------------------------
// Recall
// -----------------------------------------------------------------------------

const char * hit_disposition_name(HitDisposition disposition) noexcept {
    switch (disposition) {
        case HitDisposition::Accepted: return "Accepted";
        case HitDisposition::RejectedStale: return "RejectedStale";
        case HitDisposition::RejectedConflict: return "RejectedConflict";
        case HitDisposition::RejectedQuarantined: return "RejectedQuarantined";
        case HitDisposition::RejectedTampered: return "RejectedTampered";
        case HitDisposition::RejectedShape: return "RejectedShape";
        case HitDisposition::RejectedScore: return "RejectedScore";
    }
    return "RejectedScore";
}

RecallResult recall_entries(const std::vector<MemoryEntry> & entries,
                            const RecallQuery & query,
                            const MemoryConfig & config) {
    RecallResult result;
    auto finish = [&query](RecallResult & out) -> RecallResult {
        out.receipt = sha256_hex(canonical_recall(query, out));
        return out;
    };

    const EntryValidation query_validation = validate_features(query.features, config);
    if (!query_validation.ok) {
        result.status = Status::NoData;
        result.nodata.push_back(nodata_reason("invalid-query") + ":" + query_validation.reason);
        return finish(result);
    }
    if (!(feature_norm_sq(query.features) > 0.0)) {
        result.status = Status::NoData;
        result.nodata.push_back(nodata_reason("zero-norm-query"));
        return finish(result);
    }
    if (query.top_k == 0) {
        result.status = Status::NoData;
        result.nodata.push_back(nodata_reason("invalid-query") + ":top-k-zero");
        return finish(result);
    }
    if (!std::isfinite(query.min_score) || query.importance_weight < 0.0 ||
        query.importance_weight > 1.0 || query.recency_weight < 0.0 ||
        query.recency_weight > 1.0 || query.staleness_penalty < 0.0 ||
        query.staleness_penalty > 1.0) {
        result.status = Status::NoData;
        result.nodata.push_back(nodata_reason("invalid-query") + ":weight-out-of-range");
        return finish(result);
    }
    if (query.now != 0 && query.recency_weight > 0.0 &&
        (!std::isfinite(query.recency_half_life) || !(query.recency_half_life > 0.0))) {
        result.status = Status::NoData;
        result.nodata.push_back(nodata_reason("invalid-query") + ":recency-half-life");
        return finish(result);
    }
    if (entries.empty()) {
        result.status = Status::NoData;
        result.nodata.push_back(nodata_reason("empty-index"));
        return finish(result);
    }

    std::vector<RecallHit> candidates;
    candidates.reserve(entries.size());

    for (const MemoryEntry & entry : entries) {
        ++result.stats.considered;
        RecallHit hit;
        hit.entry_id = entry.id;
        hit.receipt = entry.content_hash;

        const EntryValidation validation = validate_entry(entry, config);
        if (!validation.ok || entry.content_hash.empty()) {
            if (validation.problem == EntryProblem::ContentHash || entry.content_hash.empty()) {
                hit.disposition = HitDisposition::RejectedTampered;
                hit.reason = entry.content_hash.empty() ? nodata_id("unsealed-entry", entry.id)
                                                        : nodata_id("tampered-entry", entry.id);
                ++result.stats.tampered;
            } else if (validation.problem == EntryProblem::Shape) {
                hit.disposition = HitDisposition::RejectedShape;
                hit.reason = nodata_id("shape-mismatch", entry.id);
                ++result.stats.shape;
            } else {
                hit.disposition = HitDisposition::RejectedShape;
                hit.reason = nodata_id("invalid-entry", entry.id);
                ++result.stats.shape;
            }
            result.rejected.push_back(hit);
            continue;
        }

        if (entry.features.dim != query.features.dim) {
            hit.disposition = HitDisposition::RejectedShape;
            hit.reason = nodata_id("shape-mismatch", entry.id);
            ++result.stats.shape;
            result.rejected.push_back(hit);
            continue;
        }
        if (entry.quarantined && !query.allow_quarantined) {
            hit.disposition = HitDisposition::RejectedQuarantined;
            hit.reason = nodata_id("quarantined-entry", entry.id);
            ++result.stats.quarantined;
            result.rejected.push_back(hit);
            continue;
        }

        bool stale = false;
        if (query.now != 0) {
            if (entry.valid_from != 0 && query.now < entry.valid_from) {
                hit.disposition = HitDisposition::RejectedStale;
                hit.reason = nodata_id("not-yet-valid", entry.id);
                ++result.stats.stale;
                result.rejected.push_back(hit);
                continue;
            }
            if (entry.valid_to != 0 && query.now > entry.valid_to) {
                stale = true;
                if (!query.allow_stale) {
                    hit.disposition = HitDisposition::RejectedStale;
                    hit.reason = nodata_id("stale-entry", entry.id);
                    ++result.stats.stale;
                    result.rejected.push_back(hit);
                    continue;
                }
            }
        }

        if (!query.key_hint.empty() && entry.key.find(query.key_hint) == std::string::npos) {
            hit.disposition = HitDisposition::RejectedScore;
            hit.reason = nodata_id("key-mismatch", entry.id);
            ++result.stats.below_score;
            result.rejected.push_back(hit);
            continue;
        }
        if (!query.claim_key.empty() && entry.claim_key != query.claim_key) {
            hit.disposition = HitDisposition::RejectedScore;
            hit.reason = nodata_id("claim-mismatch", entry.id);
            ++result.stats.below_score;
            result.rejected.push_back(hit);
            continue;
        }

        const double similarity = feature_cosine(query.features, entry.features);
        if (!std::isfinite(similarity)) {
            hit.disposition = HitDisposition::RejectedShape;
            hit.reason = nodata_id("non-finite-similarity", entry.id);
            ++result.stats.shape;
            result.rejected.push_back(hit);
            continue;
        }

        const double importance = clamp01(entry.importance);
        const double importance_factor =
            1.0 - query.importance_weight + query.importance_weight * importance;
        double recency_factor = 1.0;
        if (query.now != 0 && query.recency_weight > 0.0) {
            const uint64_t reference = entry.last_access != 0 ? entry.last_access : entry.timestamp;
            const uint64_t age = query.now > reference ? query.now - reference : 0;
            const double age_term = 1.0 / (1.0 + static_cast<double>(age) / query.recency_half_life);
            recency_factor = 1.0 - query.recency_weight + query.recency_weight * age_term;
        }

        double score = similarity * importance_factor * recency_factor;
        if (stale) {
            score -= query.staleness_penalty;
        }

        hit.similarity = similarity;
        hit.score = score;
        hit.importance_factor = importance_factor;
        hit.recency_factor = recency_factor;

        if (score < query.min_score) {
            hit.disposition = HitDisposition::RejectedScore;
            hit.reason = nodata_id("below-min-score", entry.id);
            ++result.stats.below_score;
            result.rejected.push_back(hit);
            continue;
        }

        hit.disposition = HitDisposition::Accepted;
        candidates.push_back(hit);
    }

    // Conflict resolution per non-empty claim key.
    std::map<std::string, std::vector<size_t>> groups;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const MemoryEntry * entry = nullptr;
        for (const MemoryEntry & stored : entries) {
            if (stored.id == candidates[i].entry_id) {
                entry = &stored;
                break;
            }
        }
        if (entry != nullptr && !entry->claim_key.empty()) {
            groups[entry->claim_key].push_back(i);
        }
    }

    std::vector<bool> dropped(candidates.size(), false);
    for (const auto & group : groups) {
        const std::vector<size_t> & indexes = group.second;
        if (indexes.size() < 2) {
            continue;
        }
        auto better = [&entries, &candidates](size_t lhs, size_t rhs) {
            const MemoryEntry * a = nullptr;
            const MemoryEntry * b = nullptr;
            for (const MemoryEntry & stored : entries) {
                if (stored.id == candidates[lhs].entry_id) a = &stored;
                if (stored.id == candidates[rhs].entry_id) b = &stored;
            }
            const double ia = a != nullptr ? a->importance : 0.0;
            const double ib = b != nullptr ? b->importance : 0.0;
            if (ia != ib) return ia > ib;
            if (candidates[lhs].score != candidates[rhs].score) {
                return candidates[lhs].score > candidates[rhs].score;
            }
            const uint64_t ta = a != nullptr ? a->timestamp : 0;
            const uint64_t tb = b != nullptr ? b->timestamp : 0;
            if (ta != tb) return ta > tb;
            return candidates[lhs].entry_id < candidates[rhs].entry_id;
        };
        size_t best = indexes.front();
        for (size_t index : indexes) {
            if (better(index, best)) {
                best = index;
            }
        }
        const MemoryEntry * best_entry = nullptr;
        for (const MemoryEntry & stored : entries) {
            if (stored.id == candidates[best].entry_id) best_entry = &stored;
        }
        for (size_t index : indexes) {
            if (index == best) {
                continue;
            }
            dropped[index] = true;
            RecallHit & hit = candidates[index];
            const MemoryEntry * entry = nullptr;
            for (const MemoryEntry & stored : entries) {
                if (stored.id == hit.entry_id) entry = &stored;
            }
            const bool same_value = entry != nullptr && best_entry != nullptr &&
                                    entry->claim_value == best_entry->claim_value;
            hit.disposition = HitDisposition::RejectedConflict;
            hit.reason = nodata_id(same_value ? "duplicate-claim" : "conflict-entry", hit.entry_id);
            ++result.stats.conflict;
            result.rejected.push_back(hit);
        }
    }

    std::vector<RecallHit> accepted;
    accepted.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (!dropped[i]) {
            accepted.push_back(candidates[i]);
        }
    }

    std::sort(accepted.begin(), accepted.end(), [](const RecallHit & a, const RecallHit & b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.importance_factor != b.importance_factor) return a.importance_factor > b.importance_factor;
        if (a.similarity != b.similarity) return a.similarity > b.similarity;
        return a.entry_id < b.entry_id;
    });

    if (accepted.size() > query.top_k) {
        const size_t extra = accepted.size() - query.top_k;
        result.stats.truncated = static_cast<uint32_t>(extra);
        for (size_t i = query.top_k; i < accepted.size(); ++i) {
            RecallHit hit = accepted[i];
            hit.disposition = HitDisposition::RejectedScore;
            hit.reason = nodata_id("truncated", hit.entry_id);
            result.rejected.push_back(hit);
        }
        accepted.resize(query.top_k);
    }
    result.hits = std::move(accepted);
    result.stats.accepted = static_cast<uint32_t>(result.hits.size());

    std::sort(result.rejected.begin(), result.rejected.end(),
              [](const RecallHit & a, const RecallHit & b) { return a.entry_id < b.entry_id; });

    if (result.hits.empty()) {
        result.status = Status::NoData;
        result.nodata.push_back(nodata_reason("no-match"));
    } else {
        result.status = Status::Ok;
    }

    // Bounded typed reasons (deterministic order by entry id).
    constexpr size_t kMaxReasonLines = 32;
    for (size_t i = 0; i < result.rejected.size() && i < kMaxReasonLines; ++i) {
        result.nodata.push_back(result.rejected[i].reason);
    }
    if (result.rejected.size() > kMaxReasonLines) {
        result.nodata.push_back(nodata_reason("rejected-more") + ":" +
                                std::to_string(result.rejected.size() - kMaxReasonLines));
    }

    return finish(result);
}

// -----------------------------------------------------------------------------
// Policy configuration
// -----------------------------------------------------------------------------
bool policy_valid(const PolicyConfig & config, std::string * reason) {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };
    if (!std::isfinite(config.decay_half_life)) return fail("decay-half-life-not-finite");
    if (!std::isfinite(config.decay_floor) || config.decay_floor < 0.0 || config.decay_floor > 1.0) {
        return fail("decay-floor-out-of-range");
    }
    if (!std::isfinite(config.consolidate_similarity) ||
        config.consolidate_similarity < -1.0 || config.consolidate_similarity > 1.0) {
        return fail("consolidate-similarity-out-of-range");
    }
    if (config.summary_group_min < 2) return fail("summary-group-min-too-small");
    if (config.summary_max_terms == 0) return fail("summary-max-terms-zero");
    if (reason != nullptr) {
        reason->clear();
    }
    return true;
}

// -----------------------------------------------------------------------------
// MemoryIndex
// -----------------------------------------------------------------------------

MemoryIndex::MemoryIndex(MemoryConfig config) : config_(config) {
    sort_entries();
    recompute_bytes();
}

const MemoryConfig & MemoryIndex::config() const noexcept {
    return config_;
}

void MemoryIndex::set_eviction_policy(EvictionPolicy policy) noexcept {
    config_.eviction = policy;
}

EvictionPolicy MemoryIndex::eviction_policy() const noexcept {
    return config_.eviction;
}

void MemoryIndex::sort_entries() {
    std::sort(entries_.begin(), entries_.end(),
              [](const MemoryEntry & a, const MemoryEntry & b) { return a.id < b.id; });
}

void MemoryIndex::recompute_bytes() {
    uint64_t total = 0;
    for (const MemoryEntry & entry : entries_) {
        total += entry_bytes(entry);
    }
    bytes_ = total;
    stats_.bytes = bytes_;
    stats_.entries = static_cast<uint32_t>(entries_.size());
}

const MemoryEntry * MemoryIndex::find(uint64_t id) const noexcept {
    const auto it = std::lower_bound(entries_.begin(), entries_.end(), id,
                                    [](const MemoryEntry & entry, uint64_t value) {
                                        return entry.id < value;
                                    });
    if (it != entries_.end() && it->id == id) {
        return &(*it);
    }
    return nullptr;
}

MemoryEntry * MemoryIndex::find_mut(uint64_t id) noexcept {
    auto it = std::lower_bound(entries_.begin(), entries_.end(), id,
                               [](const MemoryEntry & entry, uint64_t value) {
                                   return entry.id < value;
                               });
    if (it != entries_.end() && it->id == id) {
        return &(*it);
    }
    return nullptr;
}

uint64_t MemoryIndex::select_victim(const std::vector<uint64_t> & candidates) const {
    if (candidates.empty()) {
        return kNoEntry;
    }
    std::vector<const MemoryEntry *> pool;
    pool.reserve(candidates.size());
    for (uint64_t id : candidates) {
        const MemoryEntry * entry = find(id);
        if (entry != nullptr && !entry->pinned) {
            pool.push_back(entry);
        }
    }
    if (pool.empty()) {
        return kNoEntry;
    }

    if (config_.eviction == EvictionPolicy::HnswLike) {
        // Bounded similarity graph: each entry links to its M nearest peers;
        // centrality is the sum of those edge similarities. Evict the least
        // central node (ties: oldest access, then id).
        constexpr size_t kNeighbors = 8;
        std::map<uint64_t, double> centrality;
        for (const MemoryEntry & entry : entries_) {
            std::vector<std::pair<double, uint64_t>> sims;
            sims.reserve(entries_.size());
            for (const MemoryEntry & other : entries_) {
                if (other.id == entry.id) continue;
                sims.emplace_back(feature_cosine(entry.features, other.features), other.id);
            }
            std::sort(sims.begin(), sims.end(), [](const auto & a, const auto & b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            const size_t take = std::min(kNeighbors, sims.size());
            double sum = 0.0;
            for (size_t i = 0; i < take; ++i) {
                sum += sims[i].first;
            }
            centrality[entry.id] = sum;
        }
        const MemoryEntry * victim = pool.front();
        for (const MemoryEntry * entry : pool) {
            const double ca = centrality[entry->id];
            const double cb = centrality[victim->id];
            if (ca != cb) {
                if (ca < cb) victim = entry;
            } else if (entry->last_access != victim->last_access) {
                if (entry->last_access < victim->last_access) victim = entry;
            } else if (entry->id < victim->id) {
                victim = entry;
            }
        }
        return victim->id;
    }

    const MemoryEntry * victim = pool.front();
    for (const MemoryEntry * entry : pool) {
        bool lower = false;
        if (config_.eviction == EvictionPolicy::ImportanceAwareLru) {
            if (entry->importance != victim->importance) {
                lower = entry->importance < victim->importance;
            } else if (entry->last_access != victim->last_access) {
                lower = entry->last_access < victim->last_access;
            } else {
                lower = entry->id < victim->id;
            }
        } else if (config_.eviction == EvictionPolicy::Lru) {
            if (entry->last_access != victim->last_access) {
                lower = entry->last_access < victim->last_access;
            } else {
                lower = entry->id < victim->id;
            }
        } else { // Fifo
            if (entry->timestamp != victim->timestamp) {
                lower = entry->timestamp < victim->timestamp;
            } else if (entry->last_access != victim->last_access) {
                lower = entry->last_access < victim->last_access;
            } else {
                lower = entry->id < victim->id;
            }
        }
        if (lower) {
            victim = entry;
        }
    }
    return victim->id;
}

InsertResult MemoryIndex::insert(MemoryEntry entry) {
    InsertResult result;
    std::string why;
    if (!config_valid(config_, &why)) {
        result.status = Status::NoData;
        result.reason = nodata_reason("invalid-config") + ":" + why;
        ++stats_.rejected;
        return result;
    }

    MemoryEntry candidate = entry;
    const EntryValidation validation = validate_entry(candidate, config_);
    if (!validation.ok) {
        if (validation.problem == EntryProblem::ContentHash) {
            result.status = Status::Tampered;
            result.reason = nodata_id("tampered-entry", candidate.id);
        } else if (validation.problem == EntryProblem::Shape) {
            result.status = Status::ShapeMismatch;
            result.reason = nodata_reason("invalid-shape") + ":" + validation.reason;
        } else {
            result.status = Status::Invalid;
            result.reason = nodata_reason("invalid-entry") + ":" + validation.reason;
        }
        ++stats_.rejected;
        return result;
    }

    if (candidate.last_access == 0 && candidate.timestamp != 0) {
        candidate.last_access = candidate.timestamp;
    }
    if (candidate.last_decay == 0) {
        candidate.last_decay = candidate.timestamp;
    }

    bool replacing = false;
    const MemoryEntry * replaced = nullptr;
    const bool auto_id = entry.id == 0;
    uint64_t assigned_id = 0;
    if (auto_id) {
        assigned_id = next_id_;
        while (find(assigned_id) != nullptr) {
            ++assigned_id;
        }
        candidate.id = assigned_id;
    } else {
        replaced = find(candidate.id);
        replacing = replaced != nullptr;
    }
    seal_entry(candidate);

    uint64_t simulated_bytes = bytes_;
    uint32_t simulated_count = static_cast<uint32_t>(entries_.size());
    if (replacing) {
        simulated_bytes -= entry_bytes(*replaced);
        --simulated_count;
    }
    const uint64_t candidate_bytes = entry_bytes(candidate);
    if (candidate_bytes > config_.max_bytes) {
        result.status = Status::BudgetExceeded;
        result.reason = nodata_reason("entry-exceeds-budget");
        ++stats_.rejected;
        return result;
    }
    simulated_bytes += candidate_bytes;
    ++simulated_count;

    std::vector<uint64_t> evicted;
    if (simulated_bytes > config_.max_bytes || simulated_count > config_.max_entries) {
        std::vector<uint64_t> remaining;
        remaining.reserve(entries_.size());
        for (const MemoryEntry & stored : entries_) {
            if (replacing && stored.id == candidate.id) {
                continue;
            }
            remaining.push_back(stored.id);
        }
        while ((simulated_bytes > config_.max_bytes || simulated_count > config_.max_entries) &&
               !remaining.empty()) {
            const uint64_t victim = select_victim(remaining);
            if (victim == kNoEntry) {
                break;
            }
            const MemoryEntry * stored = find(victim);
            if (stored == nullptr) {
                break;
            }
            simulated_bytes -= entry_bytes(*stored);
            --simulated_count;
            evicted.push_back(victim);
            remaining.erase(std::find(remaining.begin(), remaining.end(), victim));
        }
        if (simulated_bytes > config_.max_bytes || simulated_count > config_.max_entries) {
            result.status = Status::BudgetExceeded;
            bool all_pinned = !remaining.empty();
            for (uint64_t id : remaining) {
                const MemoryEntry * stored = find(id);
                if (stored != nullptr && !stored->pinned) {
                    all_pinned = false;
                    break;
                }
            }
            result.reason = all_pinned ? nodata_reason("budget-exhausted-pinned")
                                       : nodata_reason("budget-exhausted");
            ++stats_.rejected;
            return result;
        }
    }

    if (replacing) {
        entries_.erase(std::find_if(entries_.begin(), entries_.end(),
                                   [&candidate](const MemoryEntry & stored) {
                                       return stored.id == candidate.id;
                                   }));
    }
    for (uint64_t id : evicted) {
        entries_.erase(std::find_if(entries_.begin(), entries_.end(),
                                   [id](const MemoryEntry & stored) { return stored.id == id; }));
    }
    const uint64_t committed_id = candidate.id;
    entries_.push_back(std::move(candidate));
    sort_entries();
    recompute_bytes();
    next_id_ = std::max(next_id_, committed_id + 1);

    ++stats_.inserts;
    stats_.evictions += evicted.size();
    result.status = Status::Ok;
    result.entry_id = committed_id;
    result.evicted = std::move(evicted);
    return result;
}

Status MemoryIndex::erase(uint64_t id) {
    const auto it = std::lower_bound(entries_.begin(), entries_.end(), id,
                                    [](const MemoryEntry & entry, uint64_t value) {
                                        return entry.id < value;
                                    });
    if (it == entries_.end() || it->id != id) {
        return Status::NoData;
    }
    entries_.erase(it);
    recompute_bytes();
    return Status::Ok;
}

Status MemoryIndex::pin(uint64_t id, bool pinned) {
    MemoryEntry * entry = find_mut(id);
    if (entry == nullptr) {
        return Status::NoData;
    }
    entry->pinned = pinned;
    seal_entry(*entry);
    return Status::Ok;
}

Status MemoryIndex::quarantine(uint64_t id, std::string reason) {
    if (reason.empty()) {
        return Status::Invalid;
    }
    MemoryEntry * entry = find_mut(id);
    if (entry == nullptr) {
        return Status::NoData;
    }
    const MemoryEntry backup = *entry;
    entry->quarantined = true;
    entry->quarantine_reason = truncate(std::move(reason), config_.max_payload_bytes);
    seal_entry(*entry);
    recompute_bytes();
    // A quarantine annotation may grow the entry; keep the hard budget by
    // evicting other entries, or roll back when nothing else can be evicted.
    while (bytes_ > config_.max_bytes || entries_.size() > config_.max_entries) {
        std::vector<uint64_t> candidates;
        candidates.reserve(entries_.size());
        for (const MemoryEntry & stored : entries_) {
            if (stored.id != id) {
                candidates.push_back(stored.id);
            }
        }
        const uint64_t victim = select_victim(candidates);
        if (victim == kNoEntry) {
            MemoryEntry * restore = find_mut(id);
            if (restore != nullptr) {
                *restore = backup;
            }
            recompute_bytes();
            return Status::BudgetExceeded;
        }
        erase(victim);
    }
    return Status::Ok;
}

Status MemoryIndex::touch(uint64_t id, uint64_t now) {
    MemoryEntry * entry = find_mut(id);
    if (entry == nullptr) {
        return Status::NoData;
    }
    entry->last_access = now;
    ++entry->access_count;
    seal_entry(*entry);
    return Status::Ok;
}

RecallResult MemoryIndex::recall(const RecallQuery & query) const {
    RecallResult result = recall_entries(entries_, query, config_);
    ++stats_.recalls;
    stats_.recall_hits += result.hits.size();
    return result;
}

PolicyReport MemoryIndex::decay(uint64_t now, const PolicyConfig & policy) {
    PolicyReport report;
    report.before_receipt = receipt();
    std::string why;
    if (!policy_valid(policy, &why)) {
        report.nodata.push_back(nodata_reason("invalid-policy") + ":" + why);
        report.after_receipt = report.before_receipt;
        return report;
    }
    if (entries_.empty()) {
        report.nodata.push_back(nodata_reason("empty-index"));
        report.after_receipt = report.before_receipt;
        return report;
    }
    if (!(policy.decay_half_life > 0.0)) {
        report.nodata.push_back(nodata_reason("decay-disabled"));
        report.after_receipt = report.before_receipt;
        return report;
    }

    for (MemoryEntry & entry : entries_) {
        if (entry.pinned) {
            ++report.skipped;
            continue;
        }
        const uint64_t reference = entry.last_decay != 0 ? entry.last_decay : entry.timestamp;
        if (now <= reference) {
            ++report.skipped;
            continue;
        }
        const double elapsed = static_cast<double>(now - reference);
        const double factor = std::pow(0.5, elapsed / policy.decay_half_life);
        double next = entry.importance;
        if (entry.importance > policy.decay_floor) {
            next = policy.decay_floor + (entry.importance - policy.decay_floor) * factor;
        }
        next = std::min(next, entry.importance); // decay never increases importance
        next = clamp01(next);
        if (next < config_.min_importance) {
            next = std::min(entry.importance, config_.min_importance);
        }
        entry.last_decay = now;
        if (next < entry.importance) {
            entry.importance = next;
            ++report.decayed;
            ++stats_.decays;
        } else {
            ++report.skipped;
        }
        seal_entry(entry);
    }
    report.after_receipt = receipt();
    return report;
}

PolicyReport MemoryIndex::consolidate(uint64_t now, const PolicyConfig & policy) {
    PolicyReport report;
    report.before_receipt = receipt();
    std::string why;
    if (!policy_valid(policy, &why)) {
        report.nodata.push_back(nodata_reason("invalid-policy") + ":" + why);
        report.after_receipt = report.before_receipt;
        return report;
    }
    if (entries_.empty()) {
        report.nodata.push_back(nodata_reason("empty-index"));
        report.after_receipt = report.before_receipt;
        return report;
    }

    bool progress = true;
    uint32_t guard = 0;
    const uint32_t guard_limit = static_cast<uint32_t>(entries_.size()) + 1;
    while (progress && guard < guard_limit) {
        ++guard;
        progress = false;
        for (size_t i = 0; i < entries_.size() && !progress; ++i) {
            for (size_t j = i + 1; j < entries_.size(); ++j) {
                MemoryEntry & a = entries_[i];
                MemoryEntry & b = entries_[j];
                if (a.generation >= config_.max_generation ||
                    b.generation >= config_.max_generation) {
                    continue;
                }
                if (a.quarantined || b.quarantined) {
                    continue;
                }
                if (a.features.dim != b.features.dim) {
                    continue;
                }
                if (!policy.allow_cross_claim_merge) {
                    if (a.claim_key != b.claim_key) {
                        continue;
                    }
                    if (!a.claim_key.empty() && a.claim_value != b.claim_value) {
                        continue;
                    }
                }
                if (feature_cosine(a.features, b.features) < policy.consolidate_similarity) {
                    continue;
                }

                size_t survivor_index = i;
                size_t donor_index = j;
                if (entries_[j].importance > entries_[i].importance) {
                    survivor_index = j;
                    donor_index = i;
                }
                MemoryEntry merged = entries_[survivor_index];
                const MemoryEntry & donor = entries_[donor_index];

                merged.generation = std::max(merged.generation, donor.generation) + 1;
                merged.parents = combine_parents(merged, donor, config_.max_parents);
                merged.importance = clamp01(1.0 - (1.0 - merged.importance) * (1.0 - donor.importance));
                merged.timestamp = std::min(merged.timestamp, donor.timestamp);
                merged.last_access = std::max(merged.last_access, donor.last_access);
                if (now > merged.last_access) {
                    merged.last_access = now;
                }
                merged.access_count += donor.access_count;
                merged.pinned = merged.pinned || donor.pinned;
                merged.quarantined = false;
                merged.claim_key = !merged.claim_key.empty() ? merged.claim_key : donor.claim_key;
                if (merged.claim_value.empty()) {
                    merged.claim_value = donor.claim_value;
                }
                if (merged.provenance.empty()) {
                    merged.provenance = donor.provenance;
                }
                if (donor.payload.size() > merged.payload.size()) {
                    merged.payload = donor.payload;
                }
                merged.payload = truncate(std::move(merged.payload), config_.max_payload_bytes);
                merged.features = merge_features(merged.features, donor.features,
                                                 merged.importance, donor.importance,
                                                 config_.max_nnz, config_.max_dim);
                if (merged.features.dim == 0) {
                    continue;
                }
                merged.last_decay = std::max(merged.last_decay, donor.last_decay);
                merged.content_hash.clear();
                if (!validate_entry(merged, config_).ok) {
                    continue;
                }
                seal_entry(merged);

                entries_[survivor_index] = merged;
                entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(donor_index));
                ++report.consolidated;
                ++stats_.consolidations;
                progress = true;
                break;
            }
        }
    }

    sort_entries();
    recompute_bytes();
    // Merges are size-reducing in practice; enforce the budget defensively.
    while ((bytes_ > config_.max_bytes || entries_.size() > config_.max_entries)) {
        std::vector<uint64_t> all;
        all.reserve(entries_.size());
        for (const MemoryEntry & entry : entries_) {
            all.push_back(entry.id);
        }
        const uint64_t victim = select_victim(all);
        if (victim == kNoEntry) {
            report.nodata.push_back(nodata_reason("budget-exhausted-pinned"));
            break;
        }
        erase(victim);
        ++report.evicted;
        ++stats_.evictions;
    }
    if (report.consolidated == 0) {
        report.nodata.push_back(nodata_reason("no-consolidation"));
    }
    report.after_receipt = receipt();
    return report;
}

PolicyReport MemoryIndex::summarize(uint64_t now, const PolicyConfig & policy) {
    PolicyReport report;
    report.before_receipt = receipt();
    std::string why;
    if (!policy_valid(policy, &why)) {
        report.nodata.push_back(nodata_reason("invalid-policy") + ":" + why);
        report.after_receipt = report.before_receipt;
        return report;
    }
    if (entries_.empty()) {
        report.nodata.push_back(nodata_reason("empty-index"));
        report.after_receipt = report.before_receipt;
        return report;
    }

    std::map<std::string, std::vector<uint64_t>> groups;
    for (const MemoryEntry & entry : entries_) {
        if (entry.quarantined || entry.generation >= config_.max_generation) {
            continue;
        }
        std::string group_key = entry.claim_key.empty() ? entry.key : entry.claim_key;
        if (group_key.empty()) {
            continue;
        }
        if (!entry.claim_key.empty()) {
            group_key += '\x1f';
            group_key += entry.claim_value;
        }
        groups[group_key].push_back(entry.id);
    }

    for (const auto & group : groups) {
        const std::vector<uint64_t> & member_ids = group.second;
        if (member_ids.size() < policy.summary_group_min) {
            continue;
        }
        std::vector<const MemoryEntry *> members;
        members.reserve(member_ids.size());
        uint32_t max_generation = 0;
        uint64_t old_bytes = 0;
        bool missing = false;
        for (uint64_t id : member_ids) {
            const MemoryEntry * member = find(id);
            if (member == nullptr) {
                missing = true;
                break;
            }
            members.push_back(member);
            max_generation = std::max(max_generation, member->generation);
            old_bytes += entry_bytes(*member);
        }
        if (missing) {
            continue;
        }
        if (max_generation >= config_.max_generation) {
            ++report.skipped;
            report.nodata.push_back(nodata_reason("summary-generation-cap") + ":" + group.first);
            continue;
        }

        MemoryEntry summary;
        summary.key = (members.front()->claim_key.empty() ? members.front()->key
                                                          : members.front()->claim_key);
        if (!members.front()->claim_value.empty()) {
            summary.key += "=";
            summary.key += members.front()->claim_value;
        }
        summary.key = truncate(summary.key + "#summary", config_.max_key_bytes);
        summary.provenance = "summary:" + std::to_string(members.size());
        summary.payload = truncate("summary of " + std::to_string(members.size()) + " entries",
                                   config_.max_payload_bytes);
        summary.claim_key = members.front()->claim_key;
        summary.claim_value = members.front()->claim_value;
        summary.importance = 0.0;
        summary.timestamp = members.front()->timestamp;
        summary.last_access = now;
        summary.access_count = 0;
        summary.generation = max_generation + 1;
        summary.pinned = false;
        summary.quarantined = false;
        for (const MemoryEntry * member : members) {
            summary.importance = std::max(summary.importance, member->importance);
            summary.timestamp = std::min(summary.timestamp, member->timestamp);
            summary.last_access = std::max(summary.last_access, member->last_access);
            summary.access_count += member->access_count;
            summary.pinned = summary.pinned || member->pinned;
            summary.parents.push_back(member->id);
        }
        std::sort(summary.parents.begin(), summary.parents.end());
        if (summary.parents.size() > config_.max_parents) {
            summary.parents.resize(config_.max_parents);
        }
        summary.features = summarize_features(members, policy.summary_max_terms, config_.max_dim);
        if (summary.features.dim == 0) {
            ++report.skipped;
            report.nodata.push_back(nodata_reason("summary-features-empty") + ":" + group.first);
            continue;
        }

        const EntryValidation summary_validation = validate_entry(summary, config_);
        if (!summary_validation.ok) {
            ++report.skipped;
            report.nodata.push_back(nodata_reason("summary-invalid") + ":" +
                                    summary_validation.reason);
            continue;
        }

        const uint64_t new_bytes = entry_bytes(summary);
        if (new_bytes > old_bytes) {
            ++report.skipped;
            report.nodata.push_back(nodata_reason("summary-not-smaller") + ":" + group.first);
            continue;
        }

        summary.id = next_id_;
        ++next_id_;
        seal_entry(summary);

        // Member ids are stable; erase by id then append the summary.
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                      [&member_ids](const MemoryEntry & stored) {
                                          return std::binary_search(member_ids.begin(),
                                                                    member_ids.end(), stored.id);
                                      }),
                       entries_.end());
        entries_.push_back(std::move(summary));
        sort_entries();
        recompute_bytes();
        ++report.summarized;
        ++stats_.summaries;
    }

    if (report.summarized == 0 && report.nodata.empty()) {
        report.nodata.push_back(nodata_reason("no-summary"));
    }
    report.after_receipt = receipt();
    return report;
}

PolicyReport MemoryIndex::apply_policy(uint64_t now, const PolicyConfig & policy) {
    PolicyReport report;
    report.before_receipt = receipt();
    const PolicyReport decayed = decay(now, policy);
    const PolicyReport consolidated = consolidate(now, policy);
    const PolicyReport summarized = summarize(now, policy);
    report.decayed = decayed.decayed;
    report.consolidated = consolidated.consolidated;
    report.summarized = summarized.summarized;
    report.evicted = consolidated.evicted;
    report.skipped = decayed.skipped + consolidated.skipped + summarized.skipped;
    for (const auto * part : {&decayed, &consolidated, &summarized}) {
        report.nodata.insert(report.nodata.end(), part->nodata.begin(), part->nodata.end());
    }
    report.after_receipt = receipt();
    return report;
}

const std::vector<MemoryEntry> & MemoryIndex::entries() const noexcept {
    return entries_;
}

uint64_t MemoryIndex::bytes() const noexcept {
    return bytes_;
}

size_t MemoryIndex::size() const noexcept {
    return entries_.size();
}

const MemoryStats & MemoryIndex::stats() const noexcept {
    return stats_;
}

std::string MemoryIndex::receipt() const {
    std::vector<std::string> receipts;
    receipts.reserve(entries_.size());
    for (const MemoryEntry & entry : entries_) {
        receipts.push_back(entry_receipt(entry));
    }
    std::sort(receipts.begin(), receipts.end());
    std::string canonical = "episodic-index-v1\n";
    canonical += canonical_config(config_);
    for (const std::string & receipt_value : receipts) {
        canonical += receipt_value;
        canonical += '\n';
    }
    return sha256_hex(canonical);
}

bool MemoryIndex::audit(std::vector<std::string> * problems) const {
    bool ok = true;
    uint64_t total_bytes = 0;
    for (const MemoryEntry & entry : entries_) {
        const EntryValidation validation = validate_entry(entry, config_);
        if (!validation.ok) {
            ok = false;
            if (problems != nullptr) {
                problems->push_back(nodata_id("entry-invalid", entry.id) + ":" + validation.reason);
            }
        }
        if (!entry_hash_matches(entry)) {
            ok = false;
            if (problems != nullptr) {
                problems->push_back(nodata_id("tampered-entry", entry.id));
            }
        }
        total_bytes += entry_bytes(entry);
    }
    if (total_bytes != bytes_) {
        ok = false;
        if (problems != nullptr) {
            problems->push_back(nodata_reason("byte-accounting-mismatch"));
        }
    }
    if (entries_.size() > config_.max_entries || bytes_ > config_.max_bytes) {
        ok = false;
        if (problems != nullptr) {
            problems->push_back(nodata_reason("index-over-budget"));
        }
    }
    return ok;
}

} // namespace episodic
} // namespace cyber_llama
