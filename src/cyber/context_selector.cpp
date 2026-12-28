#include "cyber_llama/context_selector.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace context_selector {

namespace {

constexpr double kEps = 1e-12;

// ---------------------------------------------------------------------------
// SHA-256 (self-contained, deterministic)
// ---------------------------------------------------------------------------

class Sha256Digest {
public:
    Sha256Digest() { reset(); }

    void update(const unsigned char * data, size_t length) {
        length_ += length;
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

    void update(const std::string & text) {
        update(reinterpret_cast<const unsigned char *>(text.data()), text.size());
    }

    std::string hex() {
        const uint64_t bit_length = length_ * 8u;
        const unsigned char marker = 0x80;
        update(&marker, 1);
        const unsigned char zero = 0;
        while (block_len_ != 56) {
            update(&zero, 1);
        }
        unsigned char length_bytes[8];
        for (int i = 0; i < 8; ++i) {
            length_bytes[i] = static_cast<unsigned char>((bit_length >> (56 - 8 * i)) & 0xffu);
        }
        update(length_bytes, 8);

        static const char * digits = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t word : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(digits[(word >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void reset() {
        const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        std::memcpy(h_, iv, sizeof(h_));
        length_ = 0;
        block_len_ = 0;
        std::memset(block_, 0, sizeof(block_));
    }

    void compress(const unsigned char * p) {
        static const uint32_t k[64] = {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const size_t base = static_cast<size_t>(i) * 4u;
            w[i] = (static_cast<uint32_t>(p[base]) << 24) |
                   (static_cast<uint32_t>(p[base + 1]) << 16) |
                   (static_cast<uint32_t>(p[base + 2]) << 8) |
                   static_cast<uint32_t>(p[base + 3]);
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
    uint64_t length_;
    unsigned char block_[64];
    size_t block_len_;
};

std::string hex64(uint64_t value) {
    static const char * digits = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<size_t>(i)] = digits[value & 0xfu];
        value >>= 4;
    }
    return out;
}

// Locale-independent fixed 6-decimal formatting for the canonical receipt.
std::string fixed6(double value) {
    if (!std::isfinite(value)) {
        return std::isnan(value) ? "nan" : (value < 0.0 ? "-inf" : "inf");
    }
    if (value == 0.0) {
        value = 0.0; // normalize -0.0
    }
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os.setf(std::ios::fixed, std::ios::floatfield);
    os.precision(6);
    os << value;
    return os.str();
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

double clamp01(double v) {
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

uint64_t bucket_of(uint64_t timestamp, uint32_t width) {
    const uint64_t w = width == 0 ? 1u : width;
    return timestamp / w;
}

bool is_canonical(const SparseVector & v) {
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i - 1].dim >= v[i].dim) return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Status / names
// ---------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::EmptyInput: return "EmptyInput";
        case Status::InvalidCandidate: return "InvalidCandidate";
        case Status::NonFinite: return "NonFinite";
        case Status::MissingEmbedding: return "MissingEmbedding";
        case Status::BudgetImpossible: return "BudgetImpossible";
        case Status::Tampered: return "Tampered";
        case Status::Malformed: return "Malformed";
        case Status::ConflictUnresolved: return "ConflictUnresolved";
    }
    return "Unknown";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::EmptyInput: return "NODATA:empty-input";
        case Status::InvalidCandidate: return "RED:invalid-candidate";
        case Status::NonFinite: return "NODATA:non-finite";
        case Status::MissingEmbedding: return "NODATA:missing-embedding";
        case Status::BudgetImpossible: return "NODATA:budget-impossible";
        case Status::Tampered: return "RED:tampered";
        case Status::Malformed: return "RED:malformed";
        case Status::ConflictUnresolved: return "RED:conflict-unresolved";
    }
    return "NODATA:unknown-status";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }

bool reason_is_nodata(Status status) noexcept {
    switch (status) {
        case Status::EmptyInput:
        case Status::NonFinite:
        case Status::MissingEmbedding:
        case Status::BudgetImpossible:
            return true;
        default:
            return false;
    }
}

const char * pick_reason_name(PickReason reason) noexcept {
    switch (reason) {
        case PickReason::Pinned: return "Pinned";
        case PickReason::Relevance: return "Relevance";
        case PickReason::Coverage: return "Coverage";
        case PickReason::Diversity: return "Diversity";
        case PickReason::Balanced: return "Balanced";
    }
    return "Unknown";
}

const char * drop_reason_name(DropReason reason) noexcept {
    switch (reason) {
        case DropReason::Quarantine: return "Quarantine";
        case DropReason::ExactDuplicate: return "ExactDuplicate";
        case DropReason::NearDuplicate: return "NearDuplicate";
        case DropReason::TokenBudget: return "TokenBudget";
        case DropReason::ItemBudget: return "ItemBudget";
        case DropReason::SourceCap: return "SourceCap";
        case DropReason::Conflict: return "Conflict";
    }
    return "Unknown";
}

const char * control_name(Control control) noexcept {
    switch (control) {
        case Control::Diverse: return "diverse";
        case Control::TopK: return "top_k";
        case Control::Random: return "random";
        case Control::Full: return "full";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Sparse vector / hash / token helpers
// ---------------------------------------------------------------------------

SparseVector canonicalize_sparse(const SparseVector & v) {
    SparseVector sorted = v;
    std::sort(sorted.begin(), sorted.end(), [](const SparseTerm & a, const SparseTerm & b) {
        return a.dim < b.dim;
    });
    SparseVector out;
    out.reserve(sorted.size());
    for (const SparseTerm & term : sorted) {
        if (!out.empty() && out.back().dim == term.dim) {
            out.back().weight += term.weight;
        } else {
            out.push_back(term);
        }
    }
    out.erase(std::remove_if(out.begin(), out.end(),
                            [](const SparseTerm & t) { return t.weight == 0.0; }),
              out.end());
    return out;
}

double sparse_dot(const SparseVector & a, const SparseVector & b) noexcept {
    double sum = 0.0;
    if (is_canonical(a) && is_canonical(b)) {
        size_t i = 0;
        size_t j = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i].dim == b[j].dim) {
                sum += a[i].weight * b[j].weight;
                ++i;
                ++j;
            } else if (a[i].dim < b[j].dim) {
                ++i;
            } else {
                ++j;
            }
        }
        return sum;
    }
    for (const SparseTerm & x : a) {
        for (const SparseTerm & y : b) {
            if (x.dim == y.dim) sum += x.weight * y.weight;
        }
    }
    return sum;
}

double sparse_norm(const SparseVector & v) noexcept {
    return std::sqrt(sparse_dot(v, v));
}

double sparse_cosine(const SparseVector & a, const SparseVector & b) noexcept {
    const double na = sparse_norm(a);
    const double nb = sparse_norm(b);
    if (na <= kEps || nb <= kEps) return 0.0;
    const double cos = sparse_dot(a, b) / (na * nb);
    if (cos < 0.0) return 0.0;
    if (cos > 1.0) return 1.0;
    return cos;
}

uint64_t content_hash(const std::string & text) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : text) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
}

std::string sha256_hex(const std::string & data) {
    Sha256Digest digest;
    digest.update(data);
    return digest.hex();
}

uint64_t estimate_tokens(const std::string & text, uint32_t bytes_per_token) noexcept {
    if (text.empty()) return 0;
    const uint64_t bpt = bytes_per_token == 0 ? 1u : bytes_per_token;
    return (static_cast<uint64_t>(text.size()) + bpt - 1) / bpt;
}

// ---------------------------------------------------------------------------
// Selection internals
// ---------------------------------------------------------------------------

namespace {

struct Marginal {
    double gain = 0.0;
    double coverage = 0.0;
    double relevance = 0.0;
    double redundancy = 0.0;
    uint32_t conflicts = 0;
};

struct Prepared {
    Status status = Status::Ok;
    std::string reason;
    std::vector<Candidate> pool;
    std::vector<double> relevance;
    std::vector<uint64_t> tokens;
    std::vector<uint64_t> content_fnv;
    std::vector<int32_t> dup_of;
    std::vector<size_t> pinned;
};

Prepared prepare(const SelectRequest & request) {
    Prepared prep;
    const SelectorConfig & cfg = request.config;

    if (cfg.token_budget == 0) {
        prep.status = Status::BudgetImpossible;
        prep.reason = "NODATA:token-budget-zero";
        return prep;
    }
    if (cfg.item_budget == 0) {
        prep.status = Status::BudgetImpossible;
        prep.reason = "NODATA:item-budget-zero";
        return prep;
    }
    if (request.candidates.empty()) {
        prep.status = Status::EmptyInput;
        prep.reason = "NODATA:empty-input";
        return prep;
    }
    if (request.candidates.size() > cfg.max_candidates) {
        prep.status = Status::Malformed;
        prep.reason = "RED:too-many-candidates";
        return prep;
    }
    if (request.query.size() > cfg.max_sparse_terms) {
        prep.status = Status::Malformed;
        prep.reason = "RED:query-too-many-terms";
        return prep;
    }
    for (const SparseTerm & t : request.query) {
        if (!std::isfinite(t.weight)) {
            prep.status = Status::NonFinite;
            prep.reason = "NODATA:query-weight-non-finite";
            return prep;
        }
        if (t.weight < 0.0) {
            prep.status = Status::InvalidCandidate;
            prep.reason = "RED:query-negative-weight";
            return prep;
        }
        if (t.dim >= cfg.max_dim) {
            prep.status = Status::Malformed;
            prep.reason = "RED:query-dim-out-of-range";
            return prep;
        }
    }
    const SparseVector query = canonicalize_sparse(request.query);

    std::set<std::string> ids;
    prep.pool.reserve(request.candidates.size());
    for (const Candidate & c : request.candidates) {
        if (c.id.empty()) {
            prep.status = Status::InvalidCandidate;
            prep.reason = "RED:empty-id";
            return prep;
        }
        if (!ids.insert(c.id).second) {
            prep.status = Status::InvalidCandidate;
            prep.reason = "RED:duplicate-id";
            return prep;
        }
        if (!std::isfinite(c.importance) || !std::isfinite(c.freshness) ||
            !std::isfinite(c.relevance)) {
            prep.status = Status::NonFinite;
            prep.reason = "NODATA:candidate-score-non-finite";
            return prep;
        }
        if (c.importance < 0.0 || c.importance > 1.0 || c.freshness < 0.0 ||
            c.freshness > 1.0) {
            prep.status = Status::InvalidCandidate;
            prep.reason = "RED:candidate-score-out-of-range";
            return prep;
        }
        if (c.relevance < 0.0) {
            prep.status = Status::InvalidCandidate;
            prep.reason = "RED:candidate-negative-relevance";
            return prep;
        }
        if (c.embedding.size() > cfg.max_sparse_terms) {
            prep.status = Status::Malformed;
            prep.reason = "RED:candidate-too-many-terms";
            return prep;
        }
        for (const SparseTerm & t : c.embedding) {
            if (!std::isfinite(t.weight)) {
                prep.status = Status::NonFinite;
                prep.reason = "NODATA:embedding-weight-non-finite";
                return prep;
            }
            if (t.weight < 0.0) {
                prep.status = Status::InvalidCandidate;
                prep.reason = "RED:embedding-negative-weight";
                return prep;
            }
            if (t.dim >= cfg.max_dim) {
                prep.status = Status::Malformed;
                prep.reason = "RED:embedding-dim-out-of-range";
                return prep;
            }
        }

        Candidate copy = c;
        copy.embedding = canonicalize_sparse(c.embedding);
        if (cfg.require_embedding && copy.embedding.empty()) {
            prep.status = Status::MissingEmbedding;
            prep.reason = "NODATA:missing-embedding";
            return prep;
        }
        const uint64_t h = content_hash(c.content);
        if (c.expected_hash != 0 && c.expected_hash != h) {
            prep.status = Status::Tampered;
            prep.reason = "RED:tampered";
            return prep;
        }
        prep.pool.push_back(std::move(copy));
        prep.content_fnv.push_back(h);
        prep.tokens.push_back(c.tokens != 0
                                  ? c.tokens
                                  : estimate_tokens(c.content, cfg.bytes_per_token));
    }

    // Relevance: query cosine when a query is present, else the precomputed
    // relevance, else importance. Never fractional or non-finite.
    prep.relevance.assign(prep.pool.size(), 0.0);
    for (size_t i = 0; i < prep.pool.size(); ++i) {
        const Candidate & c = prep.pool[i];
        double rel = query.empty() ? 0.0 : sparse_cosine(c.embedding, query);
        rel = std::max(rel, clamp01(c.relevance));
        if (query.empty() && c.relevance <= 0.0) rel = c.importance;
        if (!std::isfinite(rel)) {
            prep.status = Status::NonFinite;
            prep.reason = "NODATA:relevance-non-finite";
            return prep;
        }
        prep.relevance[i] = rel;
    }

    // Exact-duplicate collapse. The survivor is the best by (pinned, not
    // quarantined, relevance, importance, input order).
    prep.dup_of.assign(prep.pool.size(), -1);
    std::vector<size_t> order(prep.pool.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    auto rank_key = [&](size_t i) {
        return std::make_tuple(prep.pool[i].pinned ? 0 : 1,
                               prep.pool[i].quarantine ? 1 : 0,
                               -prep.relevance[i],
                               -prep.pool[i].importance,
                               i);
    };
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return rank_key(a) < rank_key(b); });
    std::map<std::string, size_t> seen;
    for (size_t i : order) {
        if (prep.pool[i].content.empty()) continue;
        auto it = seen.find(prep.pool[i].content);
        if (it == seen.end()) {
            seen.emplace(prep.pool[i].content, i);
        } else {
            prep.dup_of[i] = static_cast<int32_t>(it->second);
        }
    }

    for (size_t i = 0; i < prep.pool.size(); ++i) {
        if (prep.pool[i].pinned && !prep.pool[i].quarantine && prep.dup_of[i] < 0) {
            prep.pinned.push_back(i);
        }
    }
    return prep;
}

SelectionStats compute_stats(const std::vector<SelectionItem> & items,
                             const std::vector<Candidate> & pool) {
    SelectionStats stats;
    stats.items = static_cast<uint32_t>(items.size());
    std::set<std::string> facts;
    std::set<uint32_t> dims;
    std::map<std::string, size_t> by_id;
    for (size_t i = 0; i < pool.size(); ++i) by_id[pool[i].id] = i;
    for (const SelectionItem & item : items) {
        stats.tokens += item.tokens;
        stats.relevance_sum += item.relevance;
        stats.gain_sum += item.marginal_gain;
        if (item.reason == PickReason::Pinned) ++stats.pinned_kept;
        auto found = by_id.find(item.id);
        if (found != by_id.end()) {
            const Candidate & c = pool[found->second];
            facts.insert(c.fact_id.empty() ? ("id:" + c.id) : c.fact_id);
            for (const SparseTerm & t : c.embedding) dims.insert(t.dim);
        } else {
            facts.insert("id:" + item.id);
        }
    }
    stats.distinct_facts = static_cast<uint32_t>(facts.size());
    stats.support_dims = static_cast<uint32_t>(dims.size());
    return stats;
}

PickReason classify(const Marginal & m) {
    if (m.coverage > m.relevance + 1e-12) return PickReason::Coverage;
    if (m.redundancy == 0.0 && m.coverage > 0.0) return PickReason::Diversity;
    return PickReason::Relevance;
}

void finalize(SelectionResult & result) {
    std::string digest_input;
    for (const SelectionItem & item : result.selected) {
        digest_input += item.id;
        digest_input.push_back('|');
        digest_input += hex64(item.content_fnv);
        digest_input.push_back('\n');
    }
    result.selection_digest = sha256_hex(digest_input);
    result.canonical_json = canonical_json(result);
    result.receipt_sha256 = sha256_hex(result.canonical_json);
}

} // namespace

// ---------------------------------------------------------------------------
// Canonical receipt
// ---------------------------------------------------------------------------

std::string canonical_json(const SelectionResult & result) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "{\"module\":\"context_selector\",\"version\":1";
    os << ",\"status\":" << static_cast<int>(result.status);
    os << ",\"status_name\":\"" << json_escape(status_name(result.status)) << '"';
    os << ",\"reason\":\"" << json_escape(result.reason) << '"';
    os << ",\"token_budget\":" << result.token_budget;
    os << ",\"item_budget\":" << result.item_budget;

    os << ",\"selected\":[";
    for (size_t i = 0; i < result.selected.size(); ++i) {
        const SelectionItem & item = result.selected[i];
        if (i != 0) os << ',';
        os << "{\"rank\":" << item.rank
           << ",\"id\":\"" << json_escape(item.id) << '"'
           << ",\"source\":\"" << json_escape(item.source) << '"'
           << ",\"tokens\":" << item.tokens
           << ",\"relevance\":" << fixed6(item.relevance)
           << ",\"gain\":" << fixed6(item.marginal_gain)
           << ",\"cumulative\":" << fixed6(item.cumulative_gain)
           << ",\"pick\":\"" << pick_reason_name(item.reason) << '"'
           << ",\"content_fnv\":\"" << hex64(item.content_fnv) << "\"}";
    }

    os << "],\"dropped\":[";
    for (size_t i = 0; i < result.dropped.size(); ++i) {
        if (i != 0) os << ',';
        os << "{\"id\":\"" << json_escape(result.dropped[i].id)
           << "\",\"drop\":\"" << drop_reason_name(result.dropped[i].reason) << "\"}";
    }

    os << "],\"conflicts\":[";
    for (size_t i = 0; i < result.conflicts.size(); ++i) {
        if (i != 0) os << ',';
        os << "{\"group\":\"" << json_escape(result.conflicts[i].group)
           << "\",\"a\":\"" << json_escape(result.conflicts[i].a_id)
           << "\",\"b\":\"" << json_escape(result.conflicts[i].b_id) << "\"}";
    }

    os << "],\"stats\":{\"items\":" << result.stats.items
       << ",\"tokens\":" << result.stats.tokens
       << ",\"distinct_facts\":" << result.stats.distinct_facts
       << ",\"support_dims\":" << result.stats.support_dims
       << ",\"relevance_sum\":" << fixed6(result.stats.relevance_sum)
       << ",\"gain_sum\":" << fixed6(result.stats.gain_sum)
       << ",\"pinned_kept\":" << result.stats.pinned_kept << '}';

    os << ",\"selection_digest\":\"" << json_escape(result.selection_digest) << '"';
    os << '}';
    return os.str();
}

std::string receipt_sha256(const SelectionResult & result) {
    return sha256_hex(canonical_json(result));
}

bool verify_receipt(const SelectionResult & result) {
    if (result.canonical_json != canonical_json(result)) return false;
    return result.receipt_sha256 == sha256_hex(result.canonical_json);
}

// ---------------------------------------------------------------------------
// Diverse selection
// ---------------------------------------------------------------------------

SelectionResult select(const SelectRequest & request) {
    SelectionResult result;
    result.token_budget = request.config.token_budget;
    result.item_budget = request.config.item_budget;

    Prepared prep = prepare(request);
    if (prep.status != Status::Ok) {
        result.status = prep.status;
        result.reason = prep.reason;
        finalize(result);
        return result;
    }

    const SelectorConfig & cfg = request.config;
    const std::vector<Candidate> & pool = prep.pool;
    const std::vector<double> & rel = prep.relevance;
    const std::vector<uint64_t> & tok = prep.tokens;
    const std::vector<int32_t> & dup_of = prep.dup_of;

    uint64_t pinned_tokens = 0;
    for (size_t idx : prep.pinned) pinned_tokens += tok[idx];
    if (prep.pinned.size() > cfg.item_budget || pinned_tokens > cfg.token_budget) {
        result.status = Status::BudgetImpossible;
        result.reason = "NODATA:pinned-exceeds-budget";
        finalize(result);
        return result;
    }

    std::map<uint32_t, double> covered;
    std::vector<size_t> selected_idx;
    std::map<std::string, uint32_t> source_count;
    std::map<uint64_t, uint32_t> bucket_count;
    std::map<std::string, std::vector<std::pair<size_t, int32_t>>> group_members;
    uint64_t tokens_used = 0;
    double cumulative = 0.0;

    auto bucket = [&](size_t i) { return bucket_of(pool[i].timestamp, cfg.date_bucket_seconds); };
    auto source_n = [&](size_t i) {
        auto it = source_count.find(pool[i].source);
        return it == source_count.end() ? 0u : it->second;
    };
    auto bucket_n = [&](size_t i) {
        auto it = bucket_count.find(bucket(i));
        return it == bucket_count.end() ? 0u : it->second;
    };

    auto coverage_gain = [&](const SparseVector & emb) {
        double gain = 0.0;
        for (const SparseTerm & t : emb) {
            auto it = covered.find(t.dim);
            const double have = it == covered.end() ? 0.0 : it->second;
            if (t.weight > have) gain += t.weight - have;
        }
        return gain;
    };

    auto marginal = [&](size_t i) {
        Marginal m;
        m.relevance = rel[i];
        m.coverage = coverage_gain(pool[i].embedding);
        double max_cos = 0.0;
        for (size_t s : selected_idx) {
            const double c = sparse_cosine(pool[i].embedding, pool[s].embedding);
            if (c > max_cos) max_cos = c;
        }
        m.redundancy = max_cos;
        uint32_t conflicts = 0;
        if (!pool[i].conflict_group.empty()) {
            auto it = group_members.find(pool[i].conflict_group);
            if (it != group_members.end()) {
                for (const auto & member : it->second) {
                    if (member.second != pool[i].stance) ++conflicts;
                }
            }
        }
        m.conflicts = conflicts;
        double gain = cfg.relevance_weight * m.relevance +
                      cfg.coverage_weight * m.coverage +
                      cfg.importance_weight * pool[i].importance +
                      cfg.freshness_weight * pool[i].freshness -
                      cfg.redundancy_penalty * m.redundancy -
                      cfg.source_penalty * static_cast<double>(source_n(i)) -
                      cfg.date_penalty * static_cast<double>(bucket_n(i)) -
                      cfg.conflict_penalty * static_cast<double>(conflicts);
        if (cfg.gain_per_token) {
            gain /= static_cast<double>(tok[i] == 0 ? 1 : tok[i]);
        }
        m.gain = gain;
        return m;
    };

    auto apply = [&](size_t i) {
        for (const SparseTerm & t : pool[i].embedding) {
            double & slot = covered[t.dim];
            if (t.weight > slot) slot = t.weight;
        }
        selected_idx.push_back(i);
        source_count[pool[i].source] += 1;
        bucket_count[bucket(i)] += 1;
        if (!pool[i].conflict_group.empty()) {
            group_members[pool[i].conflict_group].push_back({i, pool[i].stance});
        }
        tokens_used += tok[i];
    };

    auto push_item = [&](size_t i, const Marginal & m, PickReason reason) {
        SelectionItem item;
        item.id = pool[i].id;
        item.source = pool[i].source;
        item.tokens = tok[i];
        item.relevance = rel[i];
        item.marginal_gain = m.gain;
        cumulative += m.gain;
        item.cumulative_gain = cumulative;
        item.rank = static_cast<uint32_t>(result.selected.size());
        item.reason = reason;
        item.content_fnv = prep.content_fnv[i];
        result.selected.push_back(std::move(item));
    };

    // Pinned evidence is mandatory and selected first, in input order.
    for (size_t idx : prep.pinned) {
        const Marginal m = marginal(idx);
        apply(idx);
        push_item(idx, m, PickReason::Pinned);
    }

    // Deterministic pre-filter drops in pool order.
    for (size_t i = 0; i < pool.size(); ++i) {
        if (pool[i].quarantine) {
            result.dropped.push_back({pool[i].id, DropReason::Quarantine});
        } else if (dup_of[i] >= 0) {
            result.dropped.push_back({pool[i].id, DropReason::ExactDuplicate});
        }
    }

    std::vector<size_t> eligible;
    for (size_t i = 0; i < pool.size(); ++i) {
        if (pool[i].quarantine || dup_of[i] >= 0 || pool[i].pinned) continue;
        eligible.push_back(i);
    }

    bool any_budget_drop = false;

    if (cfg.lazy_greedy) {
        struct Entry {
            double bound;
            size_t idx;
            uint64_t stamp;
        };
        struct Cmp {
            bool operator()(const Entry & a, const Entry & b) const {
                if (a.bound != b.bound) return a.bound < b.bound; // max-heap
                return a.idx > b.idx; // lower index wins ties
            }
        };
        std::priority_queue<Entry, std::vector<Entry>, Cmp> heap;
        std::vector<uint64_t> stamp(pool.size(), 0);
        for (size_t i : eligible) heap.push({marginal(i).gain, i, stamp[i]});

        while (result.selected.size() < cfg.item_budget && !heap.empty()) {
            const Entry top = heap.top();
            heap.pop();
            if (top.stamp != stamp[top.idx]) continue;
            const size_t i = top.idx;
            if (tokens_used + tok[i] > cfg.token_budget) {
                result.dropped.push_back({pool[i].id, DropReason::TokenBudget});
                any_budget_drop = true;
                continue;
            }
            if (cfg.max_per_source != 0 && source_n(i) >= cfg.max_per_source) {
                result.dropped.push_back({pool[i].id, DropReason::SourceCap});
                continue;
            }
            const Marginal m = marginal(i);
            if (cfg.drop_conflicting && m.conflicts > 0) {
                result.dropped.push_back({pool[i].id, DropReason::Conflict});
                continue;
            }
            if (cfg.hard_dedup && m.redundancy >= cfg.near_dup_threshold) {
                result.dropped.push_back({pool[i].id, DropReason::NearDuplicate});
                continue;
            }
            if (heap.empty() || m.gain + 1e-12 >= heap.top().bound) {
                // Mirror the linear scan's tie rule: within epsilon, a lower
                // index wins, so only accept a tie if no lower index is next.
                bool accept = true;
                if (!heap.empty() && m.gain <= heap.top().bound + 1e-12 &&
                    std::abs(m.gain - heap.top().bound) <= 1e-12 &&
                    heap.top().idx < i) {
                    accept = false;
                }
                if (!accept) {
                    ++stamp[i];
                    heap.push({m.gain, i, stamp[i]});
                    continue;
                }
                // The recomputed gain is the true maximum. A non-positive max
                // means no remaining candidate can improve the objective.
                if (m.gain <= 0.0) break;
                apply(i);
                push_item(i, m, classify(m));
            } else {
                ++stamp[i];
                heap.push({m.gain, i, stamp[i]});
            }
        }
    } else {
        std::vector<char> alive(pool.size(), 0);
        for (size_t i : eligible) alive[i] = 1;
        while (result.selected.size() < cfg.item_budget) {
            size_t best = std::numeric_limits<size_t>::max();
            Marginal best_m;
            for (size_t i : eligible) {
                if (!alive[i]) continue;
                if (tokens_used + tok[i] > cfg.token_budget) {
                    alive[i] = 0;
                    result.dropped.push_back({pool[i].id, DropReason::TokenBudget});
                    any_budget_drop = true;
                    continue;
                }
                if (cfg.max_per_source != 0 && source_n(i) >= cfg.max_per_source) {
                    alive[i] = 0;
                    result.dropped.push_back({pool[i].id, DropReason::SourceCap});
                    continue;
                }
                const Marginal m = marginal(i);
                if (cfg.drop_conflicting && m.conflicts > 0) {
                    alive[i] = 0;
                    result.dropped.push_back({pool[i].id, DropReason::Conflict});
                    continue;
                }
                if (cfg.hard_dedup && m.redundancy >= cfg.near_dup_threshold) {
                    alive[i] = 0;
                    result.dropped.push_back({pool[i].id, DropReason::NearDuplicate});
                    continue;
                }
                if (m.gain <= 0.0) {
                    alive[i] = 0; // gains only decrease, so it can never win later
                    continue;
                }
                if (best == std::numeric_limits<size_t>::max() ||
                    m.gain > best_m.gain + 1e-12 ||
                    (std::abs(m.gain - best_m.gain) <= 1e-12 && i < best)) {
                    best = i;
                    best_m = m;
                }
            }
            if (best == std::numeric_limits<size_t>::max()) break;
            alive[best] = 0;
            apply(best);
            push_item(best, best_m, classify(best_m));
        }
    }

    // Conflict pairs among the selected set (deterministic, bounded).
    for (const auto & entry : group_members) {
        const auto & members = entry.second;
        for (size_t a = 0; a < members.size() && result.conflicts.size() < 256; ++a) {
            for (size_t b = a + 1; b < members.size() && result.conflicts.size() < 256; ++b) {
                if (members[a].second == members[b].second) continue;
                ConflictPair pair;
                pair.group = entry.first;
                pair.a_id = pool[members[a].first].id;
                pair.b_id = pool[members[b].first].id;
                result.conflicts.push_back(std::move(pair));
            }
        }
    }

    if (cfg.require_conflict_free && !result.conflicts.empty()) {
        result.status = Status::ConflictUnresolved;
        result.reason = "RED:conflict-unresolved";
    } else if (result.selected.empty() && any_budget_drop) {
        result.status = Status::BudgetImpossible;
        result.reason = "NODATA:no-candidate-fits-budget";
    } else {
        result.status = Status::Ok;
        result.reason = "OK";
    }

    result.stats = compute_stats(result.selected, pool);
    finalize(result);
    return result;
}

// ---------------------------------------------------------------------------
// Matched controls
// ---------------------------------------------------------------------------

SelectionResult select_control(const SelectRequest & request, Control control) {
    if (control == Control::Diverse) return select(request);

    SelectionResult result;
    result.token_budget = request.config.token_budget;
    result.item_budget = request.config.item_budget;

    Prepared prep = prepare(request);
    if (prep.status != Status::Ok) {
        result.status = prep.status;
        result.reason = prep.reason;
        finalize(result);
        return result;
    }

    const SelectorConfig & cfg = request.config;
    std::vector<size_t> order;
    for (size_t i = 0; i < prep.pool.size(); ++i) {
        if (prep.pool[i].quarantine || prep.dup_of[i] >= 0) continue;
        order.push_back(i);
    }

    if (control == Control::TopK) {
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (prep.relevance[a] != prep.relevance[b]) {
                return prep.relevance[a] > prep.relevance[b];
            }
            return prep.pool[a].id < prep.pool[b].id;
        });
    } else if (control == Control::Random) {
        uint64_t rng = cfg.random_seed == 0 ? 0x9e3779b97f4a7c15ull : cfg.random_seed;
        auto next = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        for (size_t i = order.size(); i > 1; --i) {
            const size_t j = static_cast<size_t>(next() % i);
            std::swap(order[i - 1], order[j]);
        }
    }

    uint64_t used = 0;
    for (size_t i : order) {
        if (control != Control::Full) {
            if (result.selected.size() >= cfg.item_budget) break;
            if (used + prep.tokens[i] > cfg.token_budget) continue;
        }
        used += prep.tokens[i];
        SelectionItem item;
        item.id = prep.pool[i].id;
        item.source = prep.pool[i].source;
        item.tokens = prep.tokens[i];
        item.relevance = prep.relevance[i];
        item.marginal_gain = prep.relevance[i];
        item.rank = static_cast<uint32_t>(result.selected.size());
        item.reason = PickReason::Relevance;
        item.content_fnv = prep.content_fnv[i];
        result.selected.push_back(std::move(item));
    }
    double running = 0.0;
    for (SelectionItem & item : result.selected) {
        running += item.marginal_gain;
        item.cumulative_gain = running;
    }
    result.stats = compute_stats(result.selected, prep.pool);
    result.status = Status::Ok;
    result.reason = "OK";
    finalize(result);
    return result;
}

ControlReport compare_controls(const SelectRequest & request) {
    ControlReport report;
    auto fill = [](ControlRow & row, const char * name, SelectionResult res) {
        row.name = name;
        row.status = res.status;
        row.stats = res.stats;
    };
    fill(report.diverse, "diverse", select(request));
    fill(report.top_k, "top_k", select_control(request, Control::TopK));
    fill(report.random, "random", select_control(request, Control::Random));
    fill(report.full, "full", select_control(request, Control::Full));

    const double full_facts = static_cast<double>(report.full.stats.distinct_facts);
    const double full_relevance = report.full.stats.relevance_sum;
    ControlRow * rows[4] = {&report.diverse, &report.top_k, &report.random, &report.full};
    for (ControlRow * row : rows) {
        row->coverage_ratio = full_facts > 0.0
                                  ? static_cast<double>(row->stats.distinct_facts) / full_facts
                                  : 0.0;
        row->relevance_ratio =
            full_relevance > 0.0 ? row->stats.relevance_sum / full_relevance : 0.0;
    }
    report.diverse_covers_at_least_top_k =
        report.diverse.stats.distinct_facts >= report.top_k.stats.distinct_facts;
    report.diverse_covers_more_than_top_k =
        report.diverse.stats.distinct_facts > report.top_k.stats.distinct_facts;
    return report;
}

} // namespace context_selector
} // namespace cyber_llama
