// Deterministic model weight-merge / model-soup engine prototype.
// Classical CPU arithmetic over caller-supplied tensor descriptors only: no
// file, network, environment or secret access, and no quantum claim. See
// include/cyber_llama/weight_merge.hpp for the claim boundary.

#include "cyber_llama/weight_merge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace merge {
namespace {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

bool checked_mul(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool shape_elements(const std::vector<uint64_t> & shape, uint64_t * out) noexcept {
    uint64_t acc = 1;
    for (uint64_t dim : shape) {
        if (dim == 0 || !checked_mul(acc, dim, &acc)) {
            return false;
        }
    }
    *out = acc;
    return true;
}

bool valid_name(const std::string & s) noexcept {
    if (s.empty() || s.size() > kHardMaxNameBytes) {
        return false;
    }
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20 || c > 0x7e) {
            return false;
        }
    }
    return true;
}

bool is_lower_hex64(const std::string & s) noexcept {
    if (s.size() != 64) {
        return false;
    }
    for (char ch : s) {
        const bool digit = ch >= '0' && ch <= '9';
        const bool alpha = ch >= 'a' && ch <= 'f';
        if (!digit && !alpha) {
            return false;
        }
    }
    return true;
}

uint64_t fnv1a(const std::string & s) noexcept {
    uint64_t h = 1469598103934665603ull;
    for (char ch : s) {
        h ^= static_cast<uint64_t>(static_cast<unsigned char>(ch));
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

std::string u64_hex(uint64_t v) {
    static const char * const kHex = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[static_cast<size_t>(i)] = kHex[v & 0xfull];
        v >>= 4;
    }
    return s;
}

std::string double_bits_hex(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    return u64_hex(bits);
}

int sign_of(double v) noexcept {
    return v > 0.0 ? 1 : (v < 0.0 ? -1 : 0);
}

bool in_envelope(double v) noexcept {
    return std::isfinite(v) && std::fabs(v) <= kHardMaxAbsValue;
}

const char * method_name(MergeMethod m) noexcept {
    switch (m) {
        case MergeMethod::UniformSoup:  return "uniform-soup";
        case MergeMethod::WeightedSoup: return "weighted-soup";
        case MergeMethod::TaskVector:   return "task-vector";
        case MergeMethod::Dare:         return "dare";
        case MergeMethod::Slerp:        return "slerp";
    }
    return "unknown";
}

bool is_known_method(MergeMethod m) noexcept {
    switch (m) {
        case MergeMethod::UniformSoup:
        case MergeMethod::WeightedSoup:
        case MergeMethod::TaskVector:
        case MergeMethod::Dare:
        case MergeMethod::Slerp:
            return true;
    }
    return false;
}

bool is_quant_dtype(TensorDType d) noexcept {
    switch (d) {
        case TensorDType::Q8_0:
        case TensorDType::Q4_0:
        case TensorDType::Q4_K:
        case TensorDType::Q6_K:
            return true;
        default:
            return false;
    }
}

bool is_known_dtype(TensorDType d) noexcept {
    return d != TensorDType::Unknown;
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        total_ = 0;
        buf_len_ = 0;
    }

    void update(const void * data, size_t len) noexcept {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_ += static_cast<uint64_t>(len);
        size_t off = 0;
        while (off < len) {
            const size_t take = std::min(len - off, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, p + off, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == sizeof(buf_)) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
    }

    void update_byte(uint8_t b) noexcept { update(&b, 1); }

    std::string hex_digest() {
        const uint64_t bit_len = total_ * 8u;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8);

        static const char * const kHex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t word : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(word >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32 - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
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
            const size_t o = static_cast<size_t>(i) * 4;
            w[i] = (static_cast<uint32_t>(block[o]) << 24) |
                   (static_cast<uint32_t>(block[o + 1]) << 16) |
                   (static_cast<uint32_t>(block[o + 2]) << 8) |
                   static_cast<uint32_t>(block[o + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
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
    uint64_t total_;
    uint8_t buf_[64];
    size_t buf_len_;
};

// ---------------------------------------------------------------------------
// Request validation
// ---------------------------------------------------------------------------

struct Validated {
    std::vector<const ModelHeader *> models; // sorted by model_id
    std::vector<MemberWeight> members;       // sorted by model_id
    std::vector<std::map<std::string, const TensorDesc *>> index;
    std::vector<std::string> tensor_names; // sorted
    uint64_t elements_per_model = 0;
    uint64_t workspace_bytes = 0;
};

MergeStatus validate_limits(const MergeLimits & l) {
    if (l.max_members == 0 || l.max_members > kHardMaxMembers) {
        return MergeStatus::InvalidArgument;
    }
    if (l.max_tensors_per_model == 0 || l.max_tensors_per_model > kHardMaxTensorsPerModel) {
        return MergeStatus::InvalidArgument;
    }
    if (l.max_elements_per_tensor == 0 || l.max_elements_per_tensor > kHardMaxElementsPerTensor) {
        return MergeStatus::InvalidArgument;
    }
    if (l.max_total_elements == 0 || l.max_total_elements > kHardMaxTotalElements) {
        return MergeStatus::InvalidArgument;
    }
    if (l.max_workspace_bytes == 0 || l.max_workspace_bytes > kHardMaxWorkspaceBytes) {
        return MergeStatus::InvalidArgument;
    }
    return MergeStatus::Ok;
}

MergeStatus validate_recipe(const MergeRecipe & r) {
    if (!is_known_method(r.method)) {
        return MergeStatus::InvalidRecipe;
    }
    if (r.members.empty() || r.members.size() > kHardMaxMembers) {
        return MergeStatus::InvalidRecipe;
    }

    double weight_sum = 0.0;
    size_t base_count = 0;
    for (size_t i = 0; i < r.members.size(); ++i) {
        const MemberWeight & m = r.members[i];
        if (!valid_name(m.model_id)) {
            return MergeStatus::InvalidRecipe;
        }
        if (!std::isfinite(m.weight) || m.weight < 0.0 || m.weight > kHardMaxMemberWeight) {
            return MergeStatus::InvalidRecipe;
        }
        for (size_t j = 0; j < i; ++j) {
            if (r.members[j].model_id == m.model_id) {
                return MergeStatus::InvalidRecipe;
            }
        }
        weight_sum += m.weight;
        if (m.base) {
            ++base_count;
        }
    }
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
        return MergeStatus::InvalidRecipe;
    }
    if (!std::isfinite(r.trim_fraction) || r.trim_fraction < 0.0 || r.trim_fraction > 0.9) {
        return MergeStatus::InvalidRecipe;
    }
    if (!std::isfinite(r.density) || r.density <= 0.0 || r.density > 1.0) {
        return MergeStatus::InvalidRecipe;
    }
    if (!std::isfinite(r.rescale) || r.rescale <= 0.0 || r.rescale > kHardMaxRescale) {
        return MergeStatus::InvalidRecipe;
    }
    if (!std::isfinite(r.slerp_t) || r.slerp_t < 0.0 || r.slerp_t > 1.0) {
        return MergeStatus::InvalidRecipe;
    }

    switch (r.method) {
        case MergeMethod::TaskVector:
        case MergeMethod::Dare:
            if (base_count != 1) {
                return MergeStatus::InvalidRecipe;
            }
            break;
        case MergeMethod::Slerp:
            if (r.members.size() != 2) {
                return MergeStatus::MemberCount;
            }
            break;
        case MergeMethod::UniformSoup:
        case MergeMethod::WeightedSoup:
            break;
    }
    return MergeStatus::Ok;
}

MergeStatus validate_model(const ModelHeader & m, const MergeLimits & l, uint64_t * elements_out) {
    if (!valid_name(m.model_id) || !valid_name(m.family) || m.architecture_version == 0) {
        return MergeStatus::InvalidModel;
    }
    if (m.tensors.empty()) {
        return MergeStatus::InvalidModel;
    }
    if (m.tensors.size() > l.max_tensors_per_model) {
        return MergeStatus::BudgetExceeded;
    }

    std::map<std::string, bool> seen;
    uint64_t total = 0;
    for (const TensorDesc & t : m.tensors) {
        if (!valid_name(t.name) || t.shape.empty() || t.shape.size() > kHardMaxRankDims) {
            return MergeStatus::InvalidModel;
        }
        if (!seen.emplace(t.name, true).second) {
            return MergeStatus::DuplicateTensor;
        }
        uint64_t elems = 0;
        if (!shape_elements(t.shape, &elems) || elems == 0) {
            return MergeStatus::InvalidModel;
        }
        if (elems > l.max_elements_per_tensor) {
            return MergeStatus::BudgetExceeded;
        }
        if (!is_known_dtype(t.dtype)) {
            return MergeStatus::UnsupportedDtype;
        }
        if (is_quant_dtype(t.dtype)) {
            if (t.quant_block_elems == 0 || t.quant_block_bits == 0 || t.quant_block_bits > 64) {
                return MergeStatus::InvalidModel;
            }
            if (elems % t.quant_block_elems != 0) {
                return MergeStatus::InvalidModel;
            }
        } else if (t.quant_block_elems != 0 || t.quant_block_bits != 0) {
            return MergeStatus::InvalidModel;
        }
        if (!is_lower_hex64(t.data_sha256)) {
            return MergeStatus::MetadataInsufficient;
        }
        if (!t.values.empty()) {
            if (t.values.size() != elems) {
                return MergeStatus::ShapeMismatch;
            }
            for (double v : t.values) {
                if (!std::isfinite(v)) {
                    return MergeStatus::NonFiniteTensor;
                }
                if (std::fabs(v) > kHardMaxAbsValue) {
                    return MergeStatus::Overflow;
                }
            }
            if (tensor_content_sha256(t.values) != t.data_sha256) {
                return MergeStatus::ChecksumMismatch;
            }
        }
        if (total > std::numeric_limits<uint64_t>::max() - elems) {
            return MergeStatus::BudgetExceeded;
        }
        total += elems;
    }
    *elements_out = total;
    return MergeStatus::Ok;
}

MergeStatus validate_request(const MergeRequest & req, Validated * out) {
    MergeStatus st = validate_limits(req.limits);
    if (st != MergeStatus::Ok) {
        return st;
    }
    st = validate_recipe(req.recipe);
    if (st != MergeStatus::Ok) {
        return st;
    }
    if (req.models.empty() || req.models.size() > req.limits.max_members) {
        return MergeStatus::MemberCount;
    }

    // Per-model structural validation.
    std::vector<uint64_t> model_elements;
    model_elements.reserve(req.models.size());
    for (const ModelHeader & m : req.models) {
        uint64_t elems = 0;
        st = validate_model(m, req.limits, &elems);
        if (st != MergeStatus::Ok) {
            return st;
        }
        model_elements.push_back(elems);
    }

    // Deterministic order: model id ascending.
    out->models.clear();
    out->models.reserve(req.models.size());
    for (const ModelHeader & m : req.models) {
        out->models.push_back(&m);
    }
    std::sort(out->models.begin(), out->models.end(),
              [](const ModelHeader * a, const ModelHeader * b) { return a->model_id < b->model_id; });
    for (size_t i = 1; i < out->models.size(); ++i) {
        if (out->models[i - 1]->model_id == out->models[i]->model_id) {
            return MergeStatus::DuplicateModel;
        }
    }

    // Family / architecture agreement.
    const ModelHeader & ref = *out->models.front();
    for (const ModelHeader * m : out->models) {
        if (m->family != ref.family || m->architecture_version != ref.architecture_version) {
            return MergeStatus::ArchitectureMismatch;
        }
    }

    // Per-model tensor index and cross-model compatibility.
    out->index.clear();
    out->index.reserve(out->models.size());
    for (const ModelHeader * m : out->models) {
        std::map<std::string, const TensorDesc *> idx;
        for (const TensorDesc & t : m->tensors) {
            idx.emplace(t.name, &t);
        }
        out->index.push_back(std::move(idx));
    }

    const std::map<std::string, const TensorDesc *> & ref_idx = out->index.front();
    out->tensor_names.clear();
    for (const auto & kv : ref_idx) {
        out->tensor_names.push_back(kv.first);
    }

    for (size_t mi = 1; mi < out->index.size(); ++mi) {
        const auto & idx = out->index[mi];
        for (const auto & kv : ref_idx) {
            const auto it = idx.find(kv.first);
            if (it == idx.end()) {
                return MergeStatus::MissingTensor;
            }
            const TensorDesc & a = *kv.second;
            const TensorDesc & b = *it->second;
            if (a.shape != b.shape) {
                return MergeStatus::ShapeMismatch;
            }
            if (a.dtype != b.dtype) {
                return MergeStatus::DtypeMismatch;
            }
            if (a.quant_block_elems != b.quant_block_elems ||
                a.quant_block_bits != b.quant_block_bits) {
                return MergeStatus::QuantMismatch;
            }
        }
        for (const auto & kv : idx) {
            if (ref_idx.find(kv.first) == ref_idx.end()) {
                return MergeStatus::NameMismatch;
            }
        }
    }

    // Recipe membership must be a bijection with the supplied models.
    out->members = req.recipe.members;
    std::sort(out->members.begin(), out->members.end(),
              [](const MemberWeight & a, const MemberWeight & b) { return a.model_id < b.model_id; });
    for (const MemberWeight & mw : out->members) {
        bool found = false;
        for (const ModelHeader * m : out->models) {
            if (m->model_id == mw.model_id) {
                found = true;
                break;
            }
        }
        if (!found) {
            return MergeStatus::MissingModel;
        }
    }
    if (out->members.size() != out->models.size()) {
        return MergeStatus::InvalidRecipe;
    }
    for (size_t i = 0; i < out->models.size(); ++i) {
        if (out->members[i].model_id != out->models[i]->model_id) {
            return MergeStatus::InvalidRecipe;
        }
    }

    // Rights default-deny.
    for (const ModelHeader * m : out->models) {
        if (m->rights == RightsClass::UnknownQuarantine) {
            return MergeStatus::RightsQuarantined;
        }
    }

    // Budget: per-model elements, input footprint and merge workspace.
    out->elements_per_model = model_elements.front();
    if (out->elements_per_model > req.limits.max_total_elements) {
        return MergeStatus::BudgetExceeded;
    }
    uint64_t footprint = 0;
    if (!checked_mul(out->elements_per_model, static_cast<uint64_t>(out->models.size()), &footprint) ||
        footprint > req.limits.max_total_elements) {
        return MergeStatus::BudgetExceeded;
    }
    uint64_t lanes = 0;
    if (!checked_mul(static_cast<uint64_t>(out->models.size()) + 3u, 8u, &lanes) ||
        !checked_mul(out->elements_per_model, lanes, &out->workspace_bytes) ||
        out->workspace_bytes > req.limits.max_workspace_bytes) {
        return MergeStatus::BudgetExceeded;
    }

    // Payload presence is a typed NODATA, checked after structural validity.
    for (size_t mi = 0; mi < out->index.size(); ++mi) {
        for (const auto & kv : out->index[mi]) {
            if (kv.second->values.empty()) {
                return MergeStatus::PayloadMissing;
            }
        }
    }
    return MergeStatus::Ok;
}

// ---------------------------------------------------------------------------
// Per-tensor merge
// ---------------------------------------------------------------------------

struct Src {
    const TensorDesc * tensor;
    double weight;
    bool base;
    size_t ord; // position in sorted member order
};

void conflict_stats(const std::vector<const std::vector<double> *> & srcs,
                    uint64_t n, TensorStats * stats) {
    uint64_t conflicts = 0;
    for (uint64_t j = 0; j < n; ++j) {
        bool pos = false;
        bool neg = false;
        for (const std::vector<double> * s : srcs) {
            const double v = (*s)[static_cast<size_t>(j)];
            if (v > 0.0) {
                pos = true;
            } else if (v < 0.0) {
                neg = true;
            }
        }
        if (pos && neg) {
            ++conflicts;
        }
    }
    stats->sign_conflicts = conflicts;
    stats->disagreement = n > 0 ? static_cast<double>(conflicts) / static_cast<double>(n) : 0.0;
}

bool dare_keep(uint64_t seed, uint64_t name_hash, uint64_t ordinal,
               uint64_t elem, double density) noexcept {
    uint64_t x = seed;
    x ^= name_hash + 0x9E3779B97F4A7C15ull + (x << 6) + (x >> 2);
    x ^= (ordinal + 1u) * 0xBF58476D1CE4E5B9ull;
    x ^= (elem + 1u) * 0x94D049BB133111EBull;
    const uint64_t r = splitmix64(x);
    const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
    return u < density;
}

MergeStatus merge_soup(const std::vector<Src> & srcs, bool uniform,
                       std::vector<double> * out, TensorStats * stats) {
    const size_t n = out->size();
    double wsum = 0.0;
    for (const Src & s : srcs) {
        wsum += uniform ? 1.0 : s.weight;
    }
    if (!(wsum > 0.0) || !std::isfinite(wsum)) {
        return MergeStatus::InvalidRecipe;
    }
    for (size_t j = 0; j < n; ++j) {
        double acc = 0.0;
        for (const Src & s : srcs) {
            const double w = uniform ? 1.0 : s.weight;
            acc += w * s.tensor->values[j];
            if (!std::isfinite(acc)) {
                return MergeStatus::Overflow;
            }
        }
        const double v = acc / wsum;
        if (!in_envelope(v)) {
            return MergeStatus::Overflow;
        }
        (*out)[j] = v;
    }
    std::vector<const std::vector<double> *> raw;
    raw.reserve(srcs.size());
    for (const Src & s : srcs) {
        raw.push_back(&s.tensor->values);
    }
    conflict_stats(raw, n, stats);
    return MergeStatus::Ok;
}

MergeStatus merge_task_vector(const std::vector<Src> & srcs, const MergeRecipe & recipe,
                              std::vector<double> * out, TensorStats * stats) {
    const size_t n = out->size();
    const Src * base = nullptr;
    for (const Src & s : srcs) {
        if (s.base) {
            base = &s;
        }
    }
    if (base == nullptr) {
        return MergeStatus::InvalidRecipe;
    }

    std::vector<std::vector<double>> deltas;
    std::vector<double> weights;
    for (const Src & s : srcs) {
        if (s.base) {
            continue;
        }
        std::vector<double> d(n);
        for (size_t j = 0; j < n; ++j) {
            d[j] = s.tensor->values[j] - base->tensor->values[j];
            if (!std::isfinite(d[j])) {
                return MergeStatus::Overflow;
            }
        }
        deltas.push_back(std::move(d));
        weights.push_back(s.weight);
    }
    if (deltas.empty()) {
        return MergeStatus::InvalidRecipe;
    }

    // TIES-like magnitude trim: keep the largest ceil((1-trim)*n) entries.
    const uint64_t keep_count = std::max<uint64_t>(
        1, static_cast<uint64_t>(n) -
               static_cast<uint64_t>(std::floor(recipe.trim_fraction * static_cast<double>(n))));
    std::vector<uint64_t> order(n);
    std::iota(order.begin(), order.end(), uint64_t{0});
    for (std::vector<double> & d : deltas) {
        std::sort(order.begin(), order.end(), [&d](uint64_t a, uint64_t b) {
            const double ma = std::fabs(d[static_cast<size_t>(a)]);
            const double mb = std::fabs(d[static_cast<size_t>(b)]);
            if (ma != mb) {
                return ma > mb;
            }
            return a < b;
        });
        std::vector<uint8_t> keep(n, 0);
        for (uint64_t k = 0; k < keep_count; ++k) {
            keep[static_cast<size_t>(order[static_cast<size_t>(k)])] = 1;
        }
        for (size_t j = 0; j < n; ++j) {
            if (keep[j] == 0) {
                d[j] = 0.0;
            }
        }
    }

    std::vector<const std::vector<double> *> trimmed;
    trimmed.reserve(deltas.size());
    for (const std::vector<double> & d : deltas) {
        trimmed.push_back(&d);
    }
    conflict_stats(trimmed, n, stats);

    for (size_t j = 0; j < n; ++j) {
        double election = 0.0;
        for (size_t i = 0; i < deltas.size(); ++i) {
            election += weights[i] * static_cast<double>(sign_of(deltas[i][j]));
            if (!std::isfinite(election)) {
                return MergeStatus::Overflow;
            }
        }
        const int elected = sign_of(election);
        double num = 0.0;
        double den = 0.0;
        if (elected != 0) {
            for (size_t i = 0; i < deltas.size(); ++i) {
                if (sign_of(deltas[i][j]) == elected) {
                    num += weights[i] * deltas[i][j];
                    den += weights[i];
                    if (!std::isfinite(num) || !std::isfinite(den)) {
                        return MergeStatus::Overflow;
                    }
                }
            }
        }
        const double delta = den > 0.0 ? num / den : 0.0;
        const double v = base->tensor->values[j] + delta;
        if (!in_envelope(v)) {
            return MergeStatus::Overflow;
        }
        (*out)[j] = v;
    }
    return MergeStatus::Ok;
}

MergeStatus merge_dare(const std::vector<Src> & srcs, const MergeRecipe & recipe,
                       std::vector<double> * out, TensorStats * stats) {
    const size_t n = out->size();
    const Src * base = nullptr;
    for (const Src & s : srcs) {
        if (s.base) {
            base = &s;
        }
    }
    if (base == nullptr) {
        return MergeStatus::InvalidRecipe;
    }

    const uint64_t name_hash = fnv1a(base->tensor->name);
    std::vector<std::vector<double>> masked;
    std::vector<double> weights;
    uint64_t ordinal = 0;
    for (const Src & s : srcs) {
        if (s.base) {
            continue;
        }
        std::vector<double> d(n, 0.0);
        for (size_t j = 0; j < n; ++j) {
            if (dare_keep(recipe.seed, name_hash, ordinal, static_cast<uint64_t>(j), recipe.density)) {
                d[j] = (s.tensor->values[j] - base->tensor->values[j]) / recipe.density * recipe.rescale;
                if (!std::isfinite(d[j])) {
                    return MergeStatus::Overflow;
                }
            }
        }
        masked.push_back(std::move(d));
        weights.push_back(s.weight);
        ++ordinal;
    }
    if (masked.empty()) {
        return MergeStatus::InvalidRecipe;
    }

    std::vector<const std::vector<double> *> views;
    views.reserve(masked.size());
    double wsum = 0.0;
    for (size_t i = 0; i < masked.size(); ++i) {
        views.push_back(&masked[i]);
        wsum += weights[i];
    }
    if (!(wsum > 0.0) || !std::isfinite(wsum)) {
        return MergeStatus::InvalidRecipe;
    }
    conflict_stats(views, n, stats);

    for (size_t j = 0; j < n; ++j) {
        double acc = 0.0;
        for (size_t i = 0; i < masked.size(); ++i) {
            acc += weights[i] * masked[i][j];
            if (!std::isfinite(acc)) {
                return MergeStatus::Overflow;
            }
        }
        const double v = base->tensor->values[j] + acc / wsum;
        if (!in_envelope(v)) {
            return MergeStatus::Overflow;
        }
        (*out)[j] = v;
    }
    return MergeStatus::Ok;
}

MergeStatus merge_slerp(const std::vector<Src> & srcs, double t,
                        std::vector<double> * out, TensorStats * stats) {
    const size_t n = out->size();
    if (srcs.size() != 2) {
        return MergeStatus::MemberCount;
    }
    const std::vector<double> & a = srcs[0].tensor->values;
    const std::vector<double> & b = srcs[1].tensor->values;

    double dot = 0.0;
    double na2 = 0.0;
    double nb2 = 0.0;
    for (size_t j = 0; j < n; ++j) {
        dot += a[j] * b[j];
        na2 += a[j] * a[j];
        nb2 += b[j] * b[j];
        if (!std::isfinite(dot) || !std::isfinite(na2) || !std::isfinite(nb2)) {
            return MergeStatus::Overflow;
        }
    }
    const double na = std::sqrt(na2);
    const double nb = std::sqrt(nb2);
    if (!std::isfinite(na) || !std::isfinite(nb)) {
        return MergeStatus::Overflow;
    }

    double wa = 1.0 - t;
    double wb = t;
    if (na > 0.0 && nb > 0.0) {
        double cos_theta = dot / (na * nb);
        cos_theta = std::max(-1.0, std::min(1.0, cos_theta));
        if (cos_theta < 0.9995) {
            const double theta = std::acos(cos_theta);
            const double sin_theta = std::sin(theta);
            if (sin_theta > 0.0 && std::isfinite(sin_theta)) {
                wa = std::sin((1.0 - t) * theta) / sin_theta;
                wb = std::sin(t * theta) / sin_theta;
            }
        }
    }
    if (!std::isfinite(wa) || !std::isfinite(wb)) {
        return MergeStatus::Overflow;
    }

    for (size_t j = 0; j < n; ++j) {
        const double v = wa * a[j] + wb * b[j];
        if (!in_envelope(v)) {
            return MergeStatus::Overflow;
        }
        (*out)[j] = v;
    }
    std::vector<const std::vector<double> *> raw = {&a, &b};
    conflict_stats(raw, n, stats);
    return MergeStatus::Ok;
}

MergeStatus merge_one_tensor(const MergeRecipe & recipe, const MemberWeight * members,
                             const std::vector<std::map<std::string, const TensorDesc *>> & index,
                             const std::string & name, TensorResult * out) {
    std::vector<Src> srcs;
    srcs.reserve(index.size());
    for (size_t i = 0; i < index.size(); ++i) {
        const auto it = index[i].find(name);
        if (it == index[i].end()) {
            return MergeStatus::MissingTensor;
        }
        srcs.push_back(Src{it->second, members[i].weight, members[i].base, i});
    }
    const TensorDesc & ref = *srcs.front().tensor;
    uint64_t elems = 0;
    if (!shape_elements(ref.shape, &elems)) {
        return MergeStatus::InvalidModel;
    }
    out->name = name;
    out->shape = ref.shape;
    out->dtype = ref.dtype;
    out->values.assign(static_cast<size_t>(elems), 0.0);

    TensorStats stats;
    stats.elements = elems;
    MergeStatus st = MergeStatus::Ok;
    switch (recipe.method) {
        case MergeMethod::UniformSoup:
            st = merge_soup(srcs, true, &out->values, &stats);
            break;
        case MergeMethod::WeightedSoup:
            st = merge_soup(srcs, false, &out->values, &stats);
            break;
        case MergeMethod::TaskVector:
            st = merge_task_vector(srcs, recipe, &out->values, &stats);
            break;
        case MergeMethod::Dare:
            st = merge_dare(srcs, recipe, &out->values, &stats);
            break;
        case MergeMethod::Slerp:
            st = merge_slerp(srcs, recipe.slerp_t, &out->values, &stats);
            break;
    }
    if (st != MergeStatus::Ok) {
        return st;
    }

    // Descriptive stats over the merged payload and the raw members.
    double mn = out->values[0];
    double mx = out->values[0];
    double sum_abs = 0.0;
    double merged_sq = 0.0;
    uint64_t zeros = 0;
    for (double v : out->values) {
        mn = std::min(mn, v);
        mx = std::max(mx, v);
        sum_abs += std::fabs(v);
        merged_sq += v * v;
        if (v == 0.0) {
            ++zeros;
        }
    }
    double member_norm_sum = 0.0;
    for (const Src & s : srcs) {
        double sq = 0.0;
        for (double v : s.tensor->values) {
            sq += v * v;
        }
        member_norm_sum += std::sqrt(sq);
    }
    const double member_norm_mean = srcs.empty() ? 0.0 : member_norm_sum / static_cast<double>(srcs.size());
    stats.min_value = mn;
    stats.max_value = mx;
    stats.mean_abs = elems > 0 ? sum_abs / static_cast<double>(elems) : 0.0;
    stats.scale = member_norm_mean > 0.0 ? std::sqrt(merged_sq) / member_norm_mean : 0.0;
    stats.sparsity = elems > 0 ? static_cast<double>(zeros) / static_cast<double>(elems) : 0.0;
    out->stats = stats;
    return MergeStatus::Ok;
}

// ---------------------------------------------------------------------------
// Digests
// ---------------------------------------------------------------------------

std::string receipt_digest(const MergeReport & r) {
    std::string s = "merge-receipt-v1\n";
    s += "status=";
    s += r.reason;
    s += "\nrecipe=";
    s += r.recipe_digest;
    s += "\nmodel=";
    s += r.model_digest;
    s += "\ntensors=";
    s += std::to_string(r.tensors.size());
    s += "\nelements=";
    s += std::to_string(r.total_elements);
    s += "\n";
    return merge_sha256_hex(s);
}

} // namespace

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

const char * merge_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * weight_merge_boundary_notice() noexcept {
    return "classical-cpu-synthetic-prototype: no quantum speedup; merge quality is not claimed";
}

std::string merge_sha256_hex(const void * data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.hex_digest();
}

std::string merge_sha256_hex(const std::string & data) {
    return merge_sha256_hex(data.data(), data.size());
}

std::string tensor_content_sha256(const std::vector<double> & values) {
    Sha256 h;
    static constexpr char kTag[] = "tensor-f64-le-v1";
    h.update(kTag, sizeof(kTag) - 1);
    const uint64_t n = static_cast<uint64_t>(values.size());
    for (int i = 0; i < 8; ++i) {
        h.update_byte(static_cast<uint8_t>((n >> (8 * i)) & 0xffu));
    }
    for (double v : values) {
        uint64_t bits = 0;
        if (v != 0.0) { // canonicalize -0.0 to +0.0
            std::memcpy(&bits, &v, sizeof bits);
        }
        for (int i = 0; i < 8; ++i) {
            h.update_byte(static_cast<uint8_t>((bits >> (8 * i)) & 0xffu));
        }
    }
    return h.hex_digest();
}

const char * merge_status_token(MergeStatus status) noexcept {
    switch (status) {
        case MergeStatus::Ok:                   return "ok";
        case MergeStatus::InvalidArgument:      return "invalid-argument";
        case MergeStatus::InvalidRecipe:        return "invalid-recipe";
        case MergeStatus::InvalidModel:         return "invalid-model";
        case MergeStatus::ArchitectureMismatch: return "architecture-mismatch";
        case MergeStatus::DuplicateModel:       return "duplicate-model";
        case MergeStatus::DuplicateTensor:      return "duplicate-tensor";
        case MergeStatus::NameMismatch:         return "name-mismatch";
        case MergeStatus::MissingTensor:        return "missing-tensor";
        case MergeStatus::ShapeMismatch:        return "shape-mismatch";
        case MergeStatus::DtypeMismatch:        return "dtype-mismatch";
        case MergeStatus::QuantMismatch:        return "quant-mismatch";
        case MergeStatus::UnsupportedDtype:     return "unsupported-dtype";
        case MergeStatus::NonFiniteTensor:      return "non-finite";
        case MergeStatus::Overflow:             return "overflow";
        case MergeStatus::ChecksumMismatch:     return "checksum-mismatch";
        case MergeStatus::TamperDetected:       return "tamper-detected";
        case MergeStatus::RightsQuarantined:    return "rights-quarantined";
        case MergeStatus::BudgetExceeded:       return "budget-exceeded";
        case MergeStatus::MetadataInsufficient: return "metadata-insufficient";
        case MergeStatus::PayloadMissing:       return "payload-not-supplied";
        case MergeStatus::MemberCount:          return "member-count";
        case MergeStatus::MissingModel:         return "missing-model";
    }
    return "unknown";
}

const char * merge_status_reason(MergeStatus status) noexcept {
    switch (status) {
        case MergeStatus::Ok:                   return "OK";
        case MergeStatus::InvalidArgument:      return "RED:invalid-argument";
        case MergeStatus::InvalidRecipe:        return "RED:invalid-recipe";
        case MergeStatus::InvalidModel:         return "RED:invalid-model";
        case MergeStatus::ArchitectureMismatch: return "RED:architecture-mismatch";
        case MergeStatus::DuplicateModel:       return "RED:duplicate-model";
        case MergeStatus::DuplicateTensor:      return "RED:duplicate-tensor";
        case MergeStatus::NameMismatch:         return "RED:name-mismatch";
        case MergeStatus::MissingTensor:        return "RED:missing-tensor";
        case MergeStatus::ShapeMismatch:        return "RED:shape-mismatch";
        case MergeStatus::DtypeMismatch:        return "RED:dtype-mismatch";
        case MergeStatus::QuantMismatch:        return "RED:quant-mismatch";
        case MergeStatus::UnsupportedDtype:     return "RED:unsupported-dtype";
        case MergeStatus::NonFiniteTensor:      return "RED:non-finite";
        case MergeStatus::Overflow:             return "RED:overflow";
        case MergeStatus::ChecksumMismatch:     return "RED:checksum-mismatch";
        case MergeStatus::TamperDetected:       return "RED:tamper-detected";
        case MergeStatus::RightsQuarantined:    return "RED:rights-quarantined";
        case MergeStatus::BudgetExceeded:       return "RED:budget-exceeded";
        case MergeStatus::MetadataInsufficient: return "NODATA:metadata-insufficient";
        case MergeStatus::PayloadMissing:       return "NODATA:payload-not-supplied";
        case MergeStatus::MemberCount:          return "RED:member-count";
        case MergeStatus::MissingModel:         return "RED:missing-model";
    }
    return "RED:unknown";
}

uint32_t dtype_element_bits(TensorDType dtype) noexcept {
    switch (dtype) {
        case TensorDType::F32:  return 32;
        case TensorDType::F16:  return 16;
        case TensorDType::BF16: return 16;
        default:               return 0;
    }
}

const char * dtype_name(TensorDType dtype) noexcept {
    switch (dtype) {
        case TensorDType::F32:  return "f32";
        case TensorDType::F16:  return "f16";
        case TensorDType::BF16: return "bf16";
        case TensorDType::Q8_0: return "q8_0";
        case TensorDType::Q4_0: return "q4_0";
        case TensorDType::Q4_K: return "q4_k";
        case TensorDType::Q6_K: return "q6_k";
        case TensorDType::Unknown: return "unknown";
    }
    return "unknown";
}

std::string canonical_recipe_digest(const MergeRecipe & recipe) {
    std::string s = "merge-recipe-v1\n";
    s += "method=";
    s += method_name(recipe.method);
    s += "\n";
    std::vector<MemberWeight> members = recipe.members;
    std::sort(members.begin(), members.end(),
              [](const MemberWeight & a, const MemberWeight & b) { return a.model_id < b.model_id; });
    for (const MemberWeight & m : members) {
        s += "member ";
        s += m.model_id;
        s += " weight=";
        s += double_bits_hex(m.weight);
        s += " base=";
        s += m.base ? "1" : "0";
        s += "\n";
    }
    s += "trim=";
    s += double_bits_hex(recipe.trim_fraction);
    s += "\ndensity=";
    s += double_bits_hex(recipe.density);
    s += "\nrescale=";
    s += double_bits_hex(recipe.rescale);
    s += "\nseed=";
    s += u64_hex(recipe.seed);
    s += "\nslerp_t=";
    s += double_bits_hex(recipe.slerp_t);
    s += "\n";
    return merge_sha256_hex(s);
}

std::string canonical_model_digest(const MergeReport & report) {
    std::string s = "merge-model-v1\n";
    s += "method=";
    s += method_name(report.method);
    s += "\nfamily=";
    s += report.family;
    s += "\nmembers=";
    s += std::to_string(report.members_merged);
    s += "\n";
    for (const TensorResult & t : report.tensors) {
        s += "tensor ";
        s += t.name;
        s += " shape=";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i != 0) {
                s += "x";
            }
            s += std::to_string(t.shape[i]);
        }
        s += " dtype=";
        s += dtype_name(t.dtype);
        s += " sha=";
        s += t.merged_sha256;
        s += "\n";
    }
    return merge_sha256_hex(s);
}

bool verify_recipe_digest(const MergeRecipe & recipe, const std::string & digest) {
    return !digest.empty() && canonical_recipe_digest(recipe) == digest;
}

bool verify_model_digest(const MergeReport & report) {
    if (!report.ok() || report.model_digest.empty()) {
        return false;
    }
    for (const TensorResult & t : report.tensors) {
        if (tensor_content_sha256(t.values) != t.merged_sha256) {
            return false;
        }
    }
    return canonical_model_digest(report) == report.model_digest;
}

bool verify_receipt_digest(const MergeReport & report) {
    return !report.receipt_sha256.empty() && receipt_digest(report) == report.receipt_sha256;
}

MergeReport merge_models(const MergeRequest & request) {
    MergeReport report;
    report.method = request.recipe.method;
    report.recipe_digest = canonical_recipe_digest(request.recipe);

    auto fail = [&report](MergeStatus st) {
        report.status = st;
        report.reason = merge_status_reason(st);
        report.tensors.clear();
        report.model_digest.clear();
        report.total_elements = 0;
        report.members_merged = 0;
        report.peak_workspace_bytes = 0;
        report.receipt_sha256 = receipt_digest(report);
        return report;
    };

    Validated v;
    const MergeStatus st = validate_request(request, &v);
    if (st != MergeStatus::Ok) {
        return fail(st);
    }

    report.family = v.models.front()->family;
    report.members_merged = static_cast<uint64_t>(v.models.size());
    report.peak_workspace_bytes = v.workspace_bytes;

    for (const std::string & name : v.tensor_names) {
        TensorResult tr;
        const MergeStatus ts = merge_one_tensor(request.recipe, v.members.data(), v.index, name, &tr);
        if (ts != MergeStatus::Ok) {
            return fail(ts);
        }
        tr.merged_sha256 = tensor_content_sha256(tr.values);
        report.total_elements += tr.stats.elements;
        report.tensors.push_back(std::move(tr));
    }

    report.status = MergeStatus::Ok;
    report.reason = merge_status_reason(MergeStatus::Ok);
    report.model_digest = canonical_model_digest(report);
    report.receipt_sha256 = receipt_digest(report);
    return report;
}

ControlScores evaluate_controls(const MergeRequest & request, const MergeReport & report,
                                const std::vector<TensorDesc> & oracle) {
    ControlScores scores;
    if (!report.ok() || request.models.empty()) {
        return scores;
    }

    std::map<std::string, const std::vector<double> *> target;
    for (const TensorDesc & t : oracle) {
        if (!t.values.empty()) {
            target.emplace(t.name, &t.values);
        }
    }

    auto score_payload = [&target](const TensorResult & t) -> double {
        const auto it = target.find(t.name);
        if (it == target.end() || it->second->size() != t.values.size()) {
            return 0.0;
        }
        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        for (size_t j = 0; j < t.values.size(); ++j) {
            const double a = t.values[j];
            const double b = (*it->second)[j];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        if (na <= 0.0 || nb <= 0.0) {
            return (na == nb) ? 1.0 : 0.0;
        }
        double c = dot / (std::sqrt(na) * std::sqrt(nb));
        c = std::max(0.0, std::min(1.0, c));
        return c;
    };

    double merged_sum = 0.0;
    for (const TensorResult & t : report.tensors) {
        merged_sum += score_payload(t);
    }
    scores.merged = report.tensors.empty() ? 0.0
                                           : merged_sum / static_cast<double>(report.tensors.size());

    // No-merge control: the base model if the recipe names one, else the first.
    const ModelHeader * no_merge = &request.models.front();
    const ModelHeader * single_best = &request.models.front();
    double best_weight = -1.0;
    for (const MemberWeight & mw : request.recipe.members) {
        for (const ModelHeader & m : request.models) {
            if (m.model_id != mw.model_id) {
                continue;
            }
            if (mw.base) {
                no_merge = &m;
            }
            if (mw.weight > best_weight ||
                (mw.weight == best_weight && m.model_id < single_best->model_id)) {
                best_weight = mw.weight;
                single_best = &m;
            }
        }
    }

    auto score_model = [&target](const ModelHeader & m) -> double {
        double sum = 0.0;
        size_t count = 0;
        for (const TensorDesc & t : m.tensors) {
            const auto it = target.find(t.name);
            if (it == target.end() || it->second->size() != t.values.size() || t.values.empty()) {
                continue;
            }
            double dot = 0.0;
            double na = 0.0;
            double nb = 0.0;
            for (size_t j = 0; j < t.values.size(); ++j) {
                dot += t.values[j] * (*it->second)[j];
                na += t.values[j] * t.values[j];
                nb += (*it->second)[j] * (*it->second)[j];
            }
            if (na <= 0.0 || nb <= 0.0) {
                sum += (na == nb) ? 1.0 : 0.0;
            } else {
                double c = dot / (std::sqrt(na) * std::sqrt(nb));
                sum += std::max(0.0, std::min(1.0, c));
            }
            ++count;
        }
        return count == 0 ? 0.0 : sum / static_cast<double>(count);
    };

    scores.no_merge = score_model(*no_merge);
    scores.single_best = score_model(*single_best);
    scores.merged_beats_both = scores.merged > scores.no_merge && scores.merged > scores.single_best;
    return scores;
}

} // namespace merge
} // namespace cyber_llama
