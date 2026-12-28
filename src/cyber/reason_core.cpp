#include "cyber_llama/reason_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <tuple>
#include <utility>

namespace cyber_llama {
namespace reason_core {

// =============================================================================
// Internal helpers: escaping, parsing, SHA-256
// =============================================================================

namespace {

bool is_unreserved(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~';
}

// Canonical field encoding: RFC 3986 unreserved bytes stay, everything else
// (including '%', '|', '=', ':' and newlines) becomes %XX with uppercase hex.
std::string escape_field(std::string_view value) {
    static const char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(value.size());
    for (char ch : value) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (is_unreserved(c)) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 0x0F]);
        }
    }
    return out;
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool unescape_field(std::string_view in, std::string* out) {
    if (out == nullptr) return false;
    out->clear();
    out->reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        const char c = in[i];
        if (c != '%') {
            out->push_back(c);
            continue;
        }
        if (i + 2 >= in.size()) return false;
        const int hi = hex_value(in[i + 1]);
        const int lo = hex_value(in[i + 2]);
        if (hi < 0 || lo < 0) return false;
        out->push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
    }
    return true;
}

std::vector<std::string> split_pipe(const std::string& line) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t sep = line.find('|', start);
        if (sep == std::string::npos) {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, sep - start));
        start = sep + 1;
    }
    return out;
}

std::vector<std::string> split_comma(const std::string& line) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t sep = line.find(',', start);
        if (sep == std::string::npos) {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, sep - start));
        start = sep + 1;
    }
    return out;
}

bool parse_u32(std::string_view text, uint32_t* out) {
    if (out == nullptr || text.empty()) return false;
    uint64_t acc = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        acc = acc * 10u + static_cast<uint64_t>(c - '0');
        if (acc > 0xFFFFFFFFull) return false;
    }
    *out = static_cast<uint32_t>(acc);
    return true;
}

bool parse_i32(std::string_view text, int32_t* out) {
    if (out == nullptr || text.empty()) return false;
    bool negative = false;
    size_t i = 0;
    if (text[0] == '-' || text[0] == '+') {
        negative = text[0] == '-';
        i = 1;
    }
    if (i >= text.size()) return false;
    uint64_t acc = 0;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (c < '0' || c > '9') return false;
        acc = acc * 10u + static_cast<uint64_t>(c - '0');
        if (acc > 2147483648ull) return false;
    }
    if (negative) {
        *out = static_cast<int32_t>(-static_cast<int64_t>(acc));
    } else {
        if (acc > 2147483647ull) return false;
        *out = static_cast<int32_t>(acc);
    }
    return true;
}

bool parse_bool(std::string_view text, bool* out) {
    if (out == nullptr) return false;
    if (text == "0") { *out = false; return true; }
    if (text == "1") { *out = true; return true; }
    return false;
}

const char* bool_text(bool value) { return value ? "1" : "0"; }

// ---- self-contained SHA-256 (FIPS 180-4) -----------------------------------

struct Sha256Ctx {
    uint32_t h[8];
    uint8_t block[64];
    size_t block_len;
    uint64_t total_len;

    Sha256Ctx() : block_len(0), total_len(0) {
        static const uint32_t kInit[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        for (int i = 0; i < 8; ++i) h[i] = kInit[i];
        std::memset(block, 0, sizeof(block));
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t* p) {
        static const uint32_t kRound[64] = {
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
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
                   (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(p[4 * i + 3]);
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
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + kRound[i] + w[i];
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
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* p, size_t n) {
        total_len += n;
        while (n > 0) {
            const size_t take = std::min(n, static_cast<size_t>(64) - block_len);
            std::memcpy(block + block_len, p, take);
            block_len += take;
            p += take;
            n -= take;
            if (block_len == 64) {
                compress(block);
                block_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bits = total_len * 8u;
        const uint8_t one = 0x80;
        update(&one, 1);
        const uint8_t zero = 0;
        while (block_len != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) {
            len[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
        }
        update(len, 8);
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = static_cast<uint8_t>(h[i] >> 24);
            out[4 * i + 1] = static_cast<uint8_t>(h[i] >> 16);
            out[4 * i + 2] = static_cast<uint8_t>(h[i] >> 8);
            out[4 * i + 3] = static_cast<uint8_t>(h[i]);
        }
    }
};

// ---- relation tables -------------------------------------------------------

const RelationSpec kRelationTable[] = {
    {Relation::SameAs, "SameAs", RelFamily::Identity, +1, true, true, Relation::SameAs},
    {Relation::Causes, "Causes", RelFamily::Causal, +1, true, false, Relation::Unknown},
    {Relation::Prevents, "Prevents", RelFamily::Causal, -1, false, false, Relation::Unknown},
    {Relation::Enables, "Enables", RelFamily::Causal, +1, false, false, Relation::Unknown},
    {Relation::Before, "Before", RelFamily::Temporal, +1, true, false, Relation::After},
    {Relation::After, "After", RelFamily::Temporal, +1, true, false, Relation::Before},
    {Relation::During, "During", RelFamily::Temporal, +1, true, false, Relation::Unknown},
    {Relation::PartOf, "PartOf", RelFamily::Mereological, +1, true, false, Relation::HasPart},
    {Relation::HasPart, "HasPart", RelFamily::Mereological, +1, true, false, Relation::PartOf},
    {Relation::IsA, "IsA", RelFamily::Taxonomic, +1, true, false, Relation::Unknown},
    {Relation::Requires, "Requires", RelFamily::Functional, +1, true, false, Relation::Unknown},
    {Relation::UsedFor, "UsedFor", RelFamily::Functional, +1, false, false, Relation::Unknown},
    {Relation::EvidenceFor, "EvidenceFor", RelFamily::Evidential, +1, false, false, Relation::Unknown},
    {Relation::EvidenceAgainst, "EvidenceAgainst", RelFamily::Evidential, -1, false, false, Relation::Unknown},
    {Relation::Contradicts, "Contradicts", RelFamily::Conflict, -1, false, true, Relation::Contradicts},
    {Relation::IncompatibleWith, "IncompatibleWith", RelFamily::Conflict, -1, false, true, Relation::IncompatibleWith},
};

struct ComposeEntry {
    Relation first;
    Relation second;
    Relation result;
    ComposeStatus status;
};

// Explicit, deliberately small composition table. Anything not listed is
// UNKNOWN. Entries are clean-room rules justified by their family semantics;
// they are not claimed to be logically complete.
const ComposeEntry kComposeTable[] = {
    // Causal chaining.
    {Relation::Causes, Relation::Causes, Relation::Causes, ComposeStatus::Ok},
    {Relation::Causes, Relation::Prevents, Relation::Prevents, ComposeStatus::Ok},
    {Relation::Causes, Relation::Enables, Relation::Enables, ComposeStatus::Ok},
    {Relation::Prevents, Relation::Causes, Relation::Prevents, ComposeStatus::Ok},
    {Relation::Enables, Relation::Causes, Relation::Enables, ComposeStatus::Ok},
    {Relation::Enables, Relation::Enables, Relation::Enables, ComposeStatus::Ok},
    // Temporal order/containment.
    {Relation::Before, Relation::Before, Relation::Before, ComposeStatus::Ok},
    {Relation::After, Relation::After, Relation::After, ComposeStatus::Ok},
    {Relation::During, Relation::During, Relation::During, ComposeStatus::Ok},
    {Relation::Before, Relation::During, Relation::Before, ComposeStatus::Ok},
    {Relation::During, Relation::Before, Relation::Before, ComposeStatus::Ok},
    {Relation::During, Relation::After, Relation::After, ComposeStatus::Ok},
    // Mereological transitivity.
    {Relation::PartOf, Relation::PartOf, Relation::PartOf, ComposeStatus::Ok},
    {Relation::HasPart, Relation::HasPart, Relation::HasPart, ComposeStatus::Ok},
    {Relation::PartOf, Relation::IsA, Relation::PartOf, ComposeStatus::Ok},
    // Taxonomic transitivity and property inheritance.
    {Relation::IsA, Relation::IsA, Relation::IsA, ComposeStatus::Ok},
    {Relation::IsA, Relation::Requires, Relation::Requires, ComposeStatus::Ok},
    {Relation::IsA, Relation::UsedFor, Relation::UsedFor, ComposeStatus::Ok},
    {Relation::IsA, Relation::HasPart, Relation::HasPart, ComposeStatus::Ok},
    {Relation::IsA, Relation::EvidenceFor, Relation::EvidenceFor, ComposeStatus::Ok},
    {Relation::IsA, Relation::EvidenceAgainst, Relation::EvidenceAgainst, ComposeStatus::Ok},
    {Relation::IsA, Relation::Contradicts, Relation::Contradicts, ComposeStatus::Ok},
    {Relation::IsA, Relation::IncompatibleWith, Relation::IncompatibleWith, ComposeStatus::Ok},
    {Relation::Requires, Relation::IsA, Relation::Requires, ComposeStatus::Ok},
    {Relation::Contradicts, Relation::IsA, Relation::Contradicts, ComposeStatus::Ok},
    {Relation::IncompatibleWith, Relation::IsA, Relation::IncompatibleWith, ComposeStatus::Ok},
    // Functional transitivity.
    {Relation::Requires, Relation::Requires, Relation::Requires, ComposeStatus::Ok},
    // Evidential contrast.
    {Relation::EvidenceFor, Relation::Contradicts, Relation::EvidenceAgainst, ComposeStatus::Ok},
    // Explicitly declared non-composition: two contradictions do not compose.
    {Relation::Contradicts, Relation::Contradicts, Relation::Unknown, ComposeStatus::Unknown},
};

} // namespace

std::string sha256_hex(std::string_view data) {
    Sha256Ctx ctx;
    ctx.update(reinterpret_cast<const uint8_t*>(data.data()), data.size());
    uint8_t out[32];
    ctx.finish(out);
    static const char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(64);
    for (int i = 0; i < 32; ++i) {
        hex.push_back(kHex[out[i] >> 4]);
        hex.push_back(kHex[out[i] & 0x0F]);
    }
    return hex;
}

// =============================================================================
// Numeric helpers
// =============================================================================

int32_t mul_ppm(int32_t a, int32_t b) noexcept {
    if (a <= 0 || b <= 0) return 0;
    const int64_t product = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    const int64_t scaled = product / static_cast<int64_t>(kPpmScale);
    if (scaled <= 0) return 0;
    if (scaled >= static_cast<int64_t>(kPpmScale)) return kPpmScale;
    return static_cast<int32_t>(scaled);
}

bool sanitize_ppm(double value, int32_t* out) noexcept {
    if (out == nullptr) return false;
    if (!std::isfinite(value)) return false;
    double clamped = value;
    if (clamped < 0.0) clamped = 0.0;
    if (clamped > static_cast<double>(kPpmScale)) clamped = static_cast<double>(kPpmScale);
    *out = static_cast<int32_t>(clamped);
    return true;
}

// =============================================================================
// Relation vocabulary
// =============================================================================

const char* rel_family_name(RelFamily family) noexcept {
    switch (family) {
        case RelFamily::Unknown: return "Unknown";
        case RelFamily::Identity: return "Identity";
        case RelFamily::Causal: return "Causal";
        case RelFamily::Temporal: return "Temporal";
        case RelFamily::Mereological: return "Mereological";
        case RelFamily::Taxonomic: return "Taxonomic";
        case RelFamily::Functional: return "Functional";
        case RelFamily::Evidential: return "Evidential";
        case RelFamily::Conflict: return "Conflict";
    }
    return "Unknown";
}

const RelationSpec* relation_spec(Relation relation) noexcept {
    for (const RelationSpec& spec : kRelationTable) {
        if (spec.relation == relation) return &spec;
    }
    return nullptr;
}

bool relation_valid(Relation relation) noexcept {
    return relation_spec(relation) != nullptr;
}

const char* relation_name(Relation relation) noexcept {
    const RelationSpec* spec = relation_spec(relation);
    return spec != nullptr ? spec->name : "Unknown";
}

Relation relation_from_name(std::string_view name) noexcept {
    for (const RelationSpec& spec : kRelationTable) {
        if (name == spec.name) return spec.relation;
    }
    return Relation::Unknown;
}

const char* compose_status_name(ComposeStatus status) noexcept {
    switch (status) {
        case ComposeStatus::Ok: return "Ok";
        case ComposeStatus::Unknown: return "Unknown";
        case ComposeStatus::Conflict: return "Conflict";
    }
    return "Unknown";
}

ComposeResult compose_relations(Relation first, Relation second) noexcept {
    if (!relation_valid(first) || !relation_valid(second)) {
        return ComposeResult{Relation::Unknown, ComposeStatus::Unknown};
    }
    if (first == Relation::SameAs) {
        return ComposeResult{second, ComposeStatus::Ok};
    }
    if (second == Relation::SameAs) {
        return ComposeResult{first, ComposeStatus::Ok};
    }
    for (const ComposeEntry& entry : kComposeTable) {
        if (entry.first == first && entry.second == second) {
            return ComposeResult{entry.result, entry.status};
        }
    }
    return ComposeResult{Relation::Unknown, ComposeStatus::Unknown};
}

// =============================================================================
// ReasonGraph
// =============================================================================

namespace {

bool edge_key_less(const Edge& a, const Edge& b, const std::vector<Node>& nodes) {
    const auto ka = std::make_tuple(
        nodes[a.from].name, nodes[a.to].name, static_cast<uint16_t>(a.relation),
        a.confidence_ppm, a.defeasible, a.evidence.source, a.evidence.anchor,
        a.evidence.digest);
    const auto kb = std::make_tuple(
        nodes[b.from].name, nodes[b.to].name, static_cast<uint16_t>(b.relation),
        b.confidence_ppm, b.defeasible, b.evidence.source, b.evidence.anchor,
        b.evidence.digest);
    return ka < kb;
}

} // namespace

bool EvidenceAnchor::empty() const noexcept {
    return source.empty() && anchor.empty() && digest.empty();
}

uint32_t ReasonGraph::add_node(std::string name) {
    if (name.empty()) return kInvalidNode;
    for (const Node& existing : nodes_) {
        if (existing.name == name) return existing.id;
    }
    Node node;
    node.id = static_cast<uint32_t>(nodes_.size());
    node.name = std::move(name);
    nodes_.push_back(std::move(node));
    return nodes_.back().id;
}

uint32_t ReasonGraph::find_node(std::string_view name) const noexcept {
    for (const Node& node : nodes_) {
        if (node.name == name) return node.id;
    }
    return kInvalidNode;
}

bool ReasonGraph::add_edge(uint32_t from, uint32_t to, Relation relation,
                           int32_t confidence_ppm, EvidenceAnchor evidence,
                           bool defeasible) {
    if (from >= nodes_.size() || to >= nodes_.size()) return false;
    if (!relation_valid(relation)) return false;
    if (confidence_ppm < 0 || confidence_ppm > kPpmScale) return false;

    Edge edge;
    edge.from = from;
    edge.to = to;
    edge.relation = relation;
    edge.confidence_ppm = confidence_ppm;
    edge.defeasible = defeasible;
    edge.evidence = std::move(evidence);

    const auto less = [this](const Edge& a, const Edge& b) {
        return edge_key_less(a, b, nodes_);
    };
    auto it = std::lower_bound(edges_.begin(), edges_.end(), edge, less);
    if (it != edges_.end() && !edge_key_less(edge, *it, nodes_) &&
        !edge_key_less(*it, edge, nodes_)) {
        return false; // exact duplicate
    }
    edges_.insert(it, std::move(edge));
    for (size_t i = 0; i < edges_.size(); ++i) {
        edges_[i].id = static_cast<uint32_t>(i);
    }
    return true;
}

void ReasonGraph::clear() noexcept {
    nodes_.clear();
    edges_.clear();
}

size_t ReasonGraph::node_count() const noexcept { return nodes_.size(); }
size_t ReasonGraph::edge_count() const noexcept { return edges_.size(); }

const Node* ReasonGraph::node(uint32_t id) const noexcept {
    return id < nodes_.size() ? &nodes_[id] : nullptr;
}

const Edge* ReasonGraph::edge(uint32_t id) const noexcept {
    return id < edges_.size() ? &edges_[id] : nullptr;
}

std::string ReasonGraph::canonical() const {
    std::string out;
    out += "reason_graph/v1\n";

    std::vector<std::string> names;
    names.reserve(nodes_.size());
    for (const Node& node : nodes_) names.push_back(escape_field(node.name));
    std::sort(names.begin(), names.end());

    out += "node_count=" + std::to_string(names.size()) + "\n";
    for (const std::string& name : names) {
        out += "node=" + name + "\n";
    }

    out += "edge_count=" + std::to_string(edges_.size()) + "\n";
    for (const Edge& edge : edges_) {
        out += "edge=";
        out += escape_field(nodes_[edge.from].name);
        out += '|';
        out += relation_name(edge.relation);
        out += '|';
        out += escape_field(nodes_[edge.to].name);
        out += '|';
        out += std::to_string(edge.confidence_ppm);
        out += '|';
        out += bool_text(edge.defeasible);
        out += '|';
        out += escape_field(edge.evidence.source);
        out += '|';
        out += escape_field(edge.evidence.anchor);
        out += '|';
        out += escape_field(edge.evidence.digest);
        out += '\n';
    }
    return out;
}

std::string ReasonGraph::digest() const {
    return sha256_hex(canonical());
}

// =============================================================================
// Knobs and status names
// =============================================================================

const char* conflict_policy_name(ConflictPolicy policy) noexcept {
    switch (policy) {
        case ConflictPolicy::Flag: return "Flag";
        case ConflictPolicy::PreferStronger: return "PreferStronger";
    }
    return "Unknown";
}

bool ReasonKnobs::valid(std::string* why) const {
    const auto fail = [why](const char* message) {
        if (why != nullptr) *why = message;
        return false;
    };
    if (hop_budget > 64) return fail("hop_budget out of range (0..64)");
    if (decay_ppm < 0 || decay_ppm > kPpmScale) return fail("decay_ppm out of range (0..1e6)");
    if (min_conf_ppm < 0 || min_conf_ppm > kPpmScale) return fail("min_conf_ppm out of range (0..1e6)");
    if (frontier_cap == 0 || frontier_cap > 65536) return fail("frontier_cap out of range (1..65536)");
    if (max_paths_per_node == 0 || max_paths_per_node > 1024) {
        return fail("max_paths_per_node out of range (1..1024)");
    }
    if (conflict_policy != ConflictPolicy::Flag &&
        conflict_policy != ConflictPolicy::PreferStronger) {
        return fail("conflict_policy invalid");
    }
    if (why != nullptr) why->clear();
    return true;
}

const char* reason_status_name(ReasonStatus status) noexcept {
    switch (status) {
        case ReasonStatus::Supported: return "SUPPORTED";
        case ReasonStatus::Contradicted: return "CONTRADICTED";
        case ReasonStatus::Conflict: return "CONFLICT";
        case ReasonStatus::Unknown: return "UNKNOWN";
        case ReasonStatus::NoData: return "NODATA";
        case ReasonStatus::Refused: return "REFUSED";
    }
    return "UNKNOWN";
}

// =============================================================================
// Bounded deduction internals
// =============================================================================

namespace {

struct PathState {
    uint32_t node = kInvalidNode;
    Relation composed = Relation::SameAs;
    int32_t confidence_ppm = kPpmScale;
    std::vector<uint32_t> edge_ids;
    std::vector<uint32_t> nodes; // source plus every visited node
};

// Deterministic total order: higher confidence, then shorter, then lower edge
// id sequence. Equal keys mean the same path.
bool path_better(const PathState& a, const PathState& b) {
    if (a.confidence_ppm != b.confidence_ppm) return a.confidence_ppm > b.confidence_ppm;
    if (a.edge_ids.size() != b.edge_ids.size()) return a.edge_ids.size() < b.edge_ids.size();
    return std::lexicographical_compare(a.edge_ids.begin(), a.edge_ids.end(),
                                       b.edge_ids.begin(), b.edge_ids.end());
}

void prune_frontier(std::vector<PathState>& paths, const ReasonKnobs& knobs,
                    uint32_t* pruned) {
    std::sort(paths.begin(), paths.end(), path_better);
    std::vector<PathState> kept;
    kept.reserve(std::min<size_t>(paths.size(), knobs.frontier_cap));
    std::map<std::pair<uint32_t, uint16_t>, uint32_t> relation_seen;
    std::map<uint32_t, uint32_t> node_seen;
    for (PathState& path : paths) {
        if (kept.size() >= static_cast<size_t>(knobs.frontier_cap)) {
            ++*pruned;
            continue;
        }
        const auto key = std::make_pair(path.node, static_cast<uint16_t>(path.composed));
        if (relation_seen[key] != 0) {
            ++*pruned;
            continue;
        }
        if (node_seen[path.node] >= knobs.max_paths_per_node) {
            ++*pruned;
            continue;
        }
        ++relation_seen[key];
        ++node_seen[path.node];
        kept.push_back(std::move(path));
    }
    paths = std::move(kept);
}

std::string node_name(const ReasonGraph& graph, uint32_t id) {
    const Node* node = graph.node(id);
    return node != nullptr ? node->name : std::string("?");
}

bool steps_from(const ReasonGraph& graph, const std::vector<uint32_t>& edge_ids,
                int32_t decay_ppm, std::vector<ProofStep>* out,
                Relation* composed_out, int32_t* confidence_out) {
    if (out == nullptr) return false;
    out->clear();
    Relation composed = Relation::SameAs;
    int32_t confidence = kPpmScale;
    for (uint32_t id : edge_ids) {
        const Edge* edge = graph.edge(id);
        if (edge == nullptr) return false;
        const ComposeResult cr = compose_relations(composed, edge->relation);
        if (cr.status == ComposeStatus::Unknown) return false;
        composed = cr.relation;
        confidence = mul_ppm(mul_ppm(confidence, edge->confidence_ppm), decay_ppm);
        ProofStep step;
        step.edge_id = id;
        step.from = edge->from;
        step.to = edge->to;
        step.relation = edge->relation;
        step.composed = composed;
        step.edge_confidence_ppm = edge->confidence_ppm;
        step.path_confidence_ppm = confidence;
        step.defeasible = edge->defeasible;
        step.evidence = edge->evidence;
        out->push_back(std::move(step));
    }
    if (composed_out != nullptr) *composed_out = composed;
    if (confidence_out != nullptr) *confidence_out = confidence;
    return true;
}

std::string join_edge_ids(const std::vector<uint32_t>& ids) {
    if (ids.empty()) return "-";
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += std::to_string(ids[i]);
    }
    return out;
}

std::string build_certificate(const ReasonGraph& graph, const ReasonKnobs& knobs,
                              const ReasonVerdict& verdict) {
    std::string body;
    body += "reason_core/cert/v1\n";
    body += "graph_digest=" + graph.digest() + "\n";
    body += "source=" + escape_field(verdict.source_name) + "\n";
    body += "target=" + escape_field(verdict.target_name) + "\n";
    body += "hop_budget=" + std::to_string(knobs.hop_budget) + "\n";
    body += "decay_ppm=" + std::to_string(knobs.decay_ppm) + "\n";
    body += "min_conf_ppm=" + std::to_string(knobs.min_conf_ppm) + "\n";
    body += "frontier_cap=" + std::to_string(knobs.frontier_cap) + "\n";
    body += "max_paths_per_node=" + std::to_string(knobs.max_paths_per_node) + "\n";
    body += "composition_enabled=";
    body += bool_text(knobs.composition_enabled);
    body += "\n";
    body += "require_evidence=";
    body += bool_text(knobs.require_evidence);
    body += "\n";
    body += "allow_defeasible=";
    body += bool_text(knobs.allow_defeasible);
    body += "\n";
    body += "conflict_policy=";
    body += conflict_policy_name(knobs.conflict_policy);
    body += "\n";
    body += "status=";
    body += reason_status_name(verdict.status);
    body += "\n";
    body += "reason=" + verdict.reason + "\n";
    body += "hops=" + std::to_string(verdict.hops) + "\n";
    body += "confidence_ppm=" + std::to_string(verdict.confidence_ppm) + "\n";
    body += "relation=" + std::string(relation_name(verdict.relation)) + "\n";
    body += "edge_ids=";
    {
        std::vector<uint32_t> ids;
        ids.reserve(verdict.path.size());
        for (const ProofStep& step : verdict.path) ids.push_back(step.edge_id);
        body += join_edge_ids(ids);
    }
    body += "\n";
    body += "conflict_relation=";
    body += relation_name(verdict.conflict_relation);
    body += "\n";
    body += "conflict_confidence_ppm=" + std::to_string(verdict.conflict_confidence_ppm) + "\n";
    body += "conflict_edge_ids=" + join_edge_ids(verdict.conflict_edges) + "\n";
    body += "expansions=" + std::to_string(verdict.expansions) + "\n";
    body += "cycles_pruned=" + std::to_string(verdict.cycles_pruned) + "\n";
    body += "unknown_compositions=" + std::to_string(verdict.unknown_compositions) + "\n";
    body += "missing_evidence=" + std::to_string(verdict.missing_evidence) + "\n";
    body += "paths_pruned=" + std::to_string(verdict.paths_pruned) + "\n";
    for (const ProofStep& step : verdict.path) {
        body += "step=";
        body += std::to_string(step.edge_id);
        body += '|';
        body += escape_field(node_name(graph, step.from));
        body += '|';
        body += escape_field(node_name(graph, step.to));
        body += '|';
        body += relation_name(step.relation);
        body += '|';
        body += std::to_string(step.edge_confidence_ppm);
        body += '|';
        body += relation_name(step.composed);
        body += '|';
        body += std::to_string(step.path_confidence_ppm);
        body += '|';
        body += bool_text(step.defeasible);
        body += '|';
        body += escape_field(step.evidence.source);
        body += '|';
        body += escape_field(step.evidence.anchor);
        body += '|';
        body += escape_field(step.evidence.digest);
        body += '\n';
    }
    return body + "cert_digest=" + sha256_hex(body) + "\n";
}

std::string make_explanation(const ReasonVerdict& verdict) {
    const std::string endpoints = verdict.source_name + " => " + verdict.target_name;
    switch (verdict.status) {
        case ReasonStatus::Supported:
            return "supported: " + endpoints + " relation=" +
                   relation_name(verdict.relation) + " hops=" +
                   std::to_string(verdict.hops) + " confidence_ppm=" +
                   std::to_string(verdict.confidence_ppm);
        case ReasonStatus::Contradicted:
            return "contradicted: " + endpoints + " relation=" +
                   relation_name(verdict.relation) + " hops=" +
                   std::to_string(verdict.hops) + " confidence_ppm=" +
                   std::to_string(verdict.confidence_ppm);
        case ReasonStatus::Conflict:
            return "conflict: " + endpoints + " primary_relation=" +
                   relation_name(verdict.relation) + " primary_confidence_ppm=" +
                   std::to_string(verdict.confidence_ppm) +
                   " opposing_relation=" + relation_name(verdict.conflict_relation) +
                   " opposing_confidence_ppm=" +
                   std::to_string(verdict.conflict_confidence_ppm);
        case ReasonStatus::Unknown:
            return "unknown: no path " + endpoints;
        case ReasonStatus::NoData:
            return "nodata: " + verdict.reason + ": " + endpoints;
        case ReasonStatus::Refused:
            return "refused: " + verdict.reason;
    }
    return "unknown";
}

void finalize_verdict(const ReasonGraph& graph, const ReasonKnobs& knobs,
                      ReasonVerdict* verdict,
                      const std::vector<uint32_t>& primary_edges,
                      const std::vector<uint32_t>& conflict_edges) {
    if (!primary_edges.empty()) {
        std::vector<ProofStep> steps;
        Relation composed = Relation::Unknown;
        int32_t confidence = 0;
        if (steps_from(graph, primary_edges, knobs.decay_ppm, &steps, &composed,
                       &confidence)) {
            verdict->path = std::move(steps);
            verdict->relation = composed;
            verdict->confidence_ppm = confidence;
            verdict->hops = static_cast<uint32_t>(primary_edges.size());
        }
    } else {
        verdict->path.clear();
        verdict->hops = 0;
    }

    verdict->conflict_edges = conflict_edges;
    if (!conflict_edges.empty()) {
        std::vector<ProofStep> steps;
        Relation composed = Relation::Unknown;
        int32_t confidence = 0;
        if (steps_from(graph, conflict_edges, knobs.decay_ppm, &steps, &composed,
                       &confidence)) {
            verdict->conflict_relation = composed;
            verdict->conflict_confidence_ppm = confidence;
        }
    }

    verdict->explanation = make_explanation(*verdict);
    verdict->certificate = build_certificate(graph, knobs, *verdict);
    // The receipt digest is the certificate's body digest (the value of its
    // cert_digest line), not a hash of the certificate including that line.
    const std::string marker = "cert_digest=";
    const size_t marker_pos = verdict->certificate.rfind(marker);
    if (marker_pos != std::string::npos) {
        verdict->digest = verdict->certificate.substr(marker_pos + marker.size());
        while (!verdict->digest.empty() && verdict->digest.back() == '\n') {
            verdict->digest.pop_back();
        }
    } else {
        verdict->digest.clear();
    }
}

} // namespace

// =============================================================================
// reason_deduce
// =============================================================================

ReasonVerdict reason_deduce(const ReasonGraph& graph, uint32_t source,
                            uint32_t target, const ReasonKnobs& knobs) {
    ReasonVerdict verdict;
    verdict.source = source;
    verdict.target = target;
    const Node* source_node = graph.node(source);
    const Node* target_node = graph.node(target);
    if (source_node != nullptr) verdict.source_name = source_node->name;
    if (target_node != nullptr) verdict.target_name = target_node->name;

    std::string why;
    if (!knobs.valid(&why)) {
        verdict.status = ReasonStatus::Refused;
        verdict.reason = "REFUSED:invalid-knobs";
        finalize_verdict(graph, knobs, &verdict, {}, {});
        return verdict;
    }
    if (source_node == nullptr || target_node == nullptr) {
        verdict.status = ReasonStatus::Refused;
        verdict.reason = "REFUSED:node-not-found";
        finalize_verdict(graph, knobs, &verdict, {}, {});
        return verdict;
    }
    if (source == target) {
        verdict.status = ReasonStatus::Supported;
        verdict.reason = "OK:identity";
        verdict.relation = Relation::SameAs;
        verdict.confidence_ppm = kPpmScale;
        finalize_verdict(graph, knobs, &verdict, {}, {});
        return verdict;
    }

    std::vector<PathState> frontier;
    {
        PathState start;
        start.node = source;
        start.composed = Relation::SameAs;
        start.confidence_ppm = kPpmScale;
        start.nodes.push_back(source);
        frontier.push_back(std::move(start));
    }

    PathState best_positive;
    PathState best_negative;
    bool positive_found = false;
    bool negative_found = false;

    uint32_t expansions = 0;
    uint32_t cycles_pruned = 0;
    uint32_t unknown_compositions = 0;
    uint32_t missing_evidence = 0;
    uint32_t paths_pruned = 0;

    for (uint32_t hop = 1; hop <= knobs.hop_budget && !frontier.empty(); ++hop) {
        std::vector<PathState> next;
        for (const PathState& path : frontier) {
            for (uint32_t edge_id = 0; edge_id < graph.edge_count(); ++edge_id) {
                const Edge* edge = graph.edge(edge_id);
                if (edge->from != path.node) continue;
                ++expansions;

                if (std::find(path.nodes.begin(), path.nodes.end(), edge->to) !=
                    path.nodes.end()) {
                    ++cycles_pruned;
                    continue;
                }
                if (!knobs.allow_defeasible && edge->defeasible) {
                    ++paths_pruned;
                    continue;
                }
                if (knobs.require_evidence && edge->evidence.empty()) {
                    ++missing_evidence;
                    continue;
                }

                ComposeResult composed;
                if (knobs.composition_enabled) {
                    composed = compose_relations(path.composed, edge->relation);
                } else {
                    composed = ComposeResult{edge->relation, ComposeStatus::Ok};
                }
                if (composed.status == ComposeStatus::Unknown) {
                    ++unknown_compositions;
                    continue;
                }

                const int32_t confidence =
                    mul_ppm(mul_ppm(path.confidence_ppm, edge->confidence_ppm),
                            knobs.decay_ppm);
                if (confidence <= 0) {
                    ++paths_pruned;
                    continue;
                }

                PathState candidate = path;
                candidate.node = edge->to;
                candidate.composed = composed.relation;
                candidate.confidence_ppm = confidence;
                candidate.edge_ids.push_back(edge_id);
                candidate.nodes.push_back(edge->to);

                const RelationSpec* spec = relation_spec(candidate.composed);
                const bool negative = spec != nullptr && spec->sign < 0;

                if (candidate.node == target) {
                    if (negative) {
                        if (!negative_found || path_better(candidate, best_negative)) {
                            best_negative = candidate;
                            negative_found = true;
                        }
                    } else {
                        if (!positive_found || path_better(candidate, best_positive)) {
                            best_positive = candidate;
                            positive_found = true;
                        }
                    }
                    continue;
                }
                next.push_back(std::move(candidate));
            }
        }
        prune_frontier(next, knobs, &paths_pruned);
        frontier = std::move(next);
    }
    const bool budget_limited = !frontier.empty();

    verdict.expansions = expansions;
    verdict.cycles_pruned = cycles_pruned;
    verdict.unknown_compositions = unknown_compositions;
    verdict.missing_evidence = missing_evidence;
    verdict.paths_pruned = paths_pruned;

    const bool positive_ok = positive_found &&
        best_positive.confidence_ppm >= knobs.min_conf_ppm;
    const bool negative_ok = negative_found &&
        best_negative.confidence_ppm >= knobs.min_conf_ppm;

    std::vector<uint32_t> primary_edges;
    std::vector<uint32_t> conflict_edges;

    if (positive_ok && negative_ok) {
        verdict.has_conflict = true;
        const bool positive_stronger = path_better(best_positive, best_negative);
        if (knobs.conflict_policy == ConflictPolicy::PreferStronger &&
            positive_stronger) {
            verdict.status = ReasonStatus::Supported;
            verdict.reason = "OK:supported-preferred";
            primary_edges = best_positive.edge_ids;
        } else {
            verdict.status = ReasonStatus::Conflict;
            verdict.reason = "RED:conflict";
            primary_edges = positive_stronger ? best_positive.edge_ids
                                              : best_negative.edge_ids;
        }
        conflict_edges = positive_stronger ? best_negative.edge_ids
                                           : best_positive.edge_ids;
    } else if (negative_ok) {
        verdict.status = ReasonStatus::Contradicted;
        verdict.reason = "RED:contradicted";
        primary_edges = best_negative.edge_ids;
        if (positive_found) {
            verdict.has_conflict = true;
            conflict_edges = best_positive.edge_ids;
        }
    } else if (positive_ok) {
        verdict.status = ReasonStatus::Supported;
        verdict.reason = "OK:supported";
        primary_edges = best_positive.edge_ids;
        if (negative_found) {
            verdict.has_conflict = true;
            conflict_edges = best_negative.edge_ids;
        }
    } else if (positive_found || negative_found) {
        verdict.status = ReasonStatus::NoData;
        verdict.reason = "NODATA:below-confidence-floor";
        const bool positive_best = positive_found &&
            (!negative_found || path_better(best_positive, best_negative));
        primary_edges = positive_best ? best_positive.edge_ids
                                      : best_negative.edge_ids;
    } else if (missing_evidence > 0) {
        verdict.status = ReasonStatus::NoData;
        verdict.reason = "NODATA:evidence-missing";
    } else if (unknown_compositions > 0) {
        verdict.status = ReasonStatus::NoData;
        verdict.reason = "NODATA:unknown-composition";
    } else if (budget_limited) {
        verdict.status = ReasonStatus::NoData;
        verdict.reason = "NODATA:hop-budget";
    } else {
        verdict.status = ReasonStatus::Unknown;
        verdict.reason = "UNKNOWN:no-path";
    }

    finalize_verdict(graph, knobs, &verdict, primary_edges, conflict_edges);
    return verdict;
}

ReasonVerdict reason_deduce(const ReasonGraph& graph, std::string_view source,
                            std::string_view target, const ReasonKnobs& knobs) {
    const uint32_t source_id = graph.find_node(source);
    const uint32_t target_id = graph.find_node(target);
    if (source_id == kInvalidNode || target_id == kInvalidNode) {
        ReasonVerdict verdict;
        verdict.source = source_id;
        verdict.target = target_id;
        verdict.source_name = std::string(source);
        verdict.target_name = std::string(target);
        verdict.status = ReasonStatus::Refused;
        verdict.reason = "REFUSED:node-not-found";
        finalize_verdict(graph, knobs, &verdict, {}, {});
        return verdict;
    }
    return reason_deduce(graph, source_id, target_id, knobs);
}

// =============================================================================
// reason_verify
// =============================================================================

VerifyResult reason_verify(const ReasonGraph& graph, const ReasonVerdict& verdict) {
    const auto fail = [](const char* code, std::string detail) {
        VerifyResult result;
        result.ok = false;
        result.code = code;
        result.detail = std::move(detail);
        return result;
    };

    if (verdict.certificate.empty()) return fail("parse", "empty certificate");

    const std::string& certificate = verdict.certificate;
    size_t end = certificate.size();
    while (end > 0 && certificate[end - 1] == '\n') --end;
    if (end == 0) return fail("parse", "empty certificate");
    const size_t last_newline = certificate.rfind('\n', end - 1);
    if (last_newline == std::string::npos) {
        return fail("parse", "missing cert_digest line");
    }
    const std::string digest_line =
        certificate.substr(last_newline + 1, end - last_newline - 1);
    const std::string body = certificate.substr(0, last_newline + 1);
    const std::string digest_prefix = "cert_digest=";
    if (digest_line.compare(0, digest_prefix.size(), digest_prefix) != 0) {
        return fail("parse", "last line is not cert_digest");
    }
    const std::string claimed_digest = digest_line.substr(digest_prefix.size());
    if (sha256_hex(body) != claimed_digest) {
        return fail("digest", "certificate body digest mismatch");
    }
    if (claimed_digest != verdict.digest) {
        return fail("digest", "verdict digest does not match certificate");
    }
    if (body.rfind("reason_core/cert/v1\n", 0) != 0) {
        return fail("parse", "missing certificate header");
    }

    std::map<std::string, std::string> fields;
    std::vector<std::string> step_lines;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t newline = body.find('\n', pos);
        if (newline == std::string::npos) newline = body.size();
        const std::string line = body.substr(pos, newline - pos);
        pos = newline + 1;
        if (line.empty() || line == "reason_core/cert/v1") continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) {
            return fail("parse", "malformed certificate line");
        }
        const std::string key = line.substr(0, eq);
        const std::string value = line.substr(eq + 1);
        if (key == "step") {
            step_lines.push_back(value);
        } else if (!fields.emplace(key, value).second) {
            return fail("parse", "duplicate certificate field " + key);
        }
    }

    const char* kRequired[] = {
        "graph_digest", "source", "target", "hop_budget", "decay_ppm",
        "min_conf_ppm", "frontier_cap", "max_paths_per_node",
        "composition_enabled", "require_evidence", "allow_defeasible",
        "conflict_policy", "status", "reason", "hops", "confidence_ppm",
        "relation", "edge_ids", "conflict_relation", "conflict_confidence_ppm",
        "conflict_edge_ids", "expansions", "cycles_pruned",
        "unknown_compositions", "missing_evidence", "paths_pruned",
    };
    for (const char* key : kRequired) {
        if (fields.find(key) == fields.end()) {
            return fail("parse", std::string("missing field ") + key);
        }
    }

    if (fields.at("graph_digest") != graph.digest()) {
        return fail("graph", "graph digest does not match the certificate");
    }

    std::string source_name;
    std::string target_name;
    if (!unescape_field(fields.at("source"), &source_name) ||
        !unescape_field(fields.at("target"), &target_name)) {
        return fail("parse", "bad source/target escaping");
    }
    const uint32_t source = graph.find_node(source_name);
    const uint32_t target = graph.find_node(target_name);
    if (source == kInvalidNode || target == kInvalidNode) {
        return fail("node", "source or target node is not in the graph");
    }

    ReasonKnobs knobs;
    if (!parse_u32(fields.at("hop_budget"), &knobs.hop_budget) ||
        !parse_i32(fields.at("decay_ppm"), &knobs.decay_ppm) ||
        !parse_i32(fields.at("min_conf_ppm"), &knobs.min_conf_ppm) ||
        !parse_u32(fields.at("frontier_cap"), &knobs.frontier_cap) ||
        !parse_u32(fields.at("max_paths_per_node"), &knobs.max_paths_per_node) ||
        !parse_bool(fields.at("composition_enabled"), &knobs.composition_enabled) ||
        !parse_bool(fields.at("require_evidence"), &knobs.require_evidence) ||
        !parse_bool(fields.at("allow_defeasible"), &knobs.allow_defeasible)) {
        return fail("parse", "malformed knob value");
    }
    const std::string policy = fields.at("conflict_policy");
    if (policy == "Flag") {
        knobs.conflict_policy = ConflictPolicy::Flag;
    } else if (policy == "PreferStronger") {
        knobs.conflict_policy = ConflictPolicy::PreferStronger;
    } else {
        return fail("parse", "unknown conflict_policy");
    }

    uint32_t claimed_hops = 0;
    int32_t claimed_confidence = 0;
    if (!parse_u32(fields.at("hops"), &claimed_hops) ||
        !parse_i32(fields.at("confidence_ppm"), &claimed_confidence)) {
        return fail("parse", "malformed hop/confidence value");
    }
    const Relation claimed_relation = relation_from_name(fields.at("relation"));
    if (fields.at("relation") != "Unknown" && claimed_relation == Relation::Unknown) {
        return fail("parse", "unknown relation name");
    }

    std::vector<uint32_t> edge_ids;
    if (fields.at("edge_ids") != "-") {
        for (const std::string& token : split_comma(fields.at("edge_ids"))) {
            uint32_t id = 0;
            if (!parse_u32(token, &id)) return fail("parse", "malformed edge id");
            edge_ids.push_back(id);
        }
    }

    // Independent chain re-derivation, one edge at a time.
    uint32_t current = source;
    Relation composed = Relation::SameAs;
    int32_t confidence = kPpmScale;
    for (uint32_t id : edge_ids) {
        const Edge* edge = graph.edge(id);
        if (edge == nullptr) return fail("chain", "edge id out of range");
        if (edge->from != current) return fail("chain", "edge chain is disconnected");
        if (knobs.require_evidence && edge->evidence.empty()) {
            return fail("anchor", "edge in proof has no evidence anchor");
        }
        ComposeResult step_composed;
        if (knobs.composition_enabled) {
            step_composed = compose_relations(composed, edge->relation);
        } else {
            step_composed = ComposeResult{edge->relation, ComposeStatus::Ok};
        }
        if (step_composed.status == ComposeStatus::Unknown) {
            return fail("relation", "unknown composition in proof chain");
        }
        composed = step_composed.relation;
        confidence = mul_ppm(mul_ppm(confidence, edge->confidence_ppm), knobs.decay_ppm);
        current = edge->to;
    }
    if (static_cast<uint32_t>(edge_ids.size()) != claimed_hops) {
        return fail("hops", "claimed hop count does not match edge chain");
    }
    if (!edge_ids.empty()) {
        if (current != target) {
            return fail("chain", "proof chain does not end at target");
        }
        if (claimed_relation != composed) {
            return fail("relation", "claimed composed relation does not match chain");
        }
        if (claimed_confidence != confidence) {
            return fail("confidence", "claimed confidence does not match chain");
        }
    } else if (source == target) {
        if (claimed_relation != Relation::SameAs || claimed_confidence != kPpmScale) {
            return fail("relation", "identity proof must be SameAs at full confidence");
        }
    }

    // Full replay through the public entry point.
    const ReasonVerdict fresh = reason_deduce(graph, source, target, knobs);
    if (fields.at("status") != reason_status_name(fresh.status)) {
        return fail("status", "status differs from re-derived verdict");
    }
    if (fields.at("reason") != fresh.reason) {
        return fail("reason", "reason token differs from re-derived verdict");
    }
    if (claimed_hops != fresh.hops) {
        return fail("hops", "hop count differs from re-derived verdict");
    }
    if (claimed_confidence != fresh.confidence_ppm) {
        return fail("confidence", "confidence differs from re-derived verdict");
    }
    if (claimed_relation != fresh.relation) {
        return fail("relation", "relation differs from re-derived verdict");
    }

    // The verdict struct itself must agree with the re-derived verdict, not
    // just the certificate text (a tampered struct with an intact certificate
    // is still a tampered verdict).
    if (verdict.source != source || verdict.target != target) {
        return fail("node", "verdict node ids differ from the certificate");
    }
    if (verdict.status != fresh.status || verdict.reason != fresh.reason ||
        verdict.hops != fresh.hops ||
        verdict.confidence_ppm != fresh.confidence_ppm ||
        verdict.relation != fresh.relation ||
        verdict.has_conflict != fresh.has_conflict ||
        verdict.conflict_relation != fresh.conflict_relation ||
        verdict.conflict_confidence_ppm != fresh.conflict_confidence_ppm ||
        verdict.conflict_edges != fresh.conflict_edges) {
        return fail("verdict", "verdict fields differ from the re-derived verdict");
    }
    if (verdict.path.size() != fresh.path.size()) {
        return fail("path", "proof path size differs from the re-derived verdict");
    }
    for (size_t i = 0; i < verdict.path.size(); ++i) {
        const ProofStep& got = verdict.path[i];
        const ProofStep& want = fresh.path[i];
        if (got.edge_id != want.edge_id || got.from != want.from ||
            got.to != want.to || got.relation != want.relation ||
            got.composed != want.composed ||
            got.edge_confidence_ppm != want.edge_confidence_ppm ||
            got.path_confidence_ppm != want.path_confidence_ppm ||
            got.defeasible != want.defeasible ||
            got.evidence.source != want.evidence.source ||
            got.evidence.anchor != want.evidence.anchor ||
            got.evidence.digest != want.evidence.digest) {
            return fail("path", "proof step differs from the re-derived verdict at " +
                                    std::to_string(i));
        }
    }

    // Step lines must be exactly the re-derived proof steps.
    if (step_lines.size() != fresh.path.size()) {
        return fail("step", "step count differs from re-derived verdict");
    }
    for (size_t i = 0; i < step_lines.size(); ++i) {
        const std::vector<std::string> parts = split_pipe(step_lines[i]);
        if (parts.size() != 11) return fail("step", "malformed step line");
        uint32_t edge_id = 0;
        int32_t edge_conf = 0;
        int32_t path_conf = 0;
        bool defeasible = false;
        std::string from;
        std::string to;
        std::string source_text;
        std::string anchor_text;
        std::string digest_text;
        if (!parse_u32(parts[0], &edge_id) ||
            !unescape_field(parts[1], &from) ||
            !unescape_field(parts[2], &to) ||
            !parse_i32(parts[4], &edge_conf) ||
            !parse_i32(parts[6], &path_conf) ||
            !parse_bool(parts[7], &defeasible) ||
            !unescape_field(parts[8], &source_text) ||
            !unescape_field(parts[9], &anchor_text) ||
            !unescape_field(parts[10], &digest_text)) {
            return fail("step", "malformed step field");
        }
        const ProofStep& expected = fresh.path[i];
        if (edge_id != expected.edge_id || from != node_name(graph, expected.from) ||
            to != node_name(graph, expected.to) ||
            parts[3] != relation_name(expected.relation) ||
            edge_conf != expected.edge_confidence_ppm ||
            parts[5] != relation_name(expected.composed) ||
            path_conf != expected.path_confidence_ppm ||
            defeasible != expected.defeasible ||
            source_text != expected.evidence.source ||
            anchor_text != expected.evidence.anchor ||
            digest_text != expected.evidence.digest) {
            return fail("step", "step differs from re-derived proof step " +
                                    std::to_string(i));
        }
    }

    if (certificate != fresh.certificate) {
        return fail("canonical",
                    "certificate differs from independently re-derived canonical output");
    }

    VerifyResult result;
    result.ok = true;
    result.code = "ok";
    return result;
}

std::string reason_receipt(const ReasonGraph& graph, const ReasonVerdict& verdict) {
    std::string body;
    body += "reason_receipt/v1\n";
    body += "graph_digest=" + graph.digest() + "\n";
    body += "verdict_digest=" + verdict.digest + "\n";
    body += "status=";
    body += reason_status_name(verdict.status);
    body += "\n";
    body += "reason=" + verdict.reason + "\n";
    body += "hops=" + std::to_string(verdict.hops) + "\n";
    body += "confidence_ppm=" + std::to_string(verdict.confidence_ppm) + "\n";
    return body + "receipt_digest=" + sha256_hex(body) + "\n";
}

} // namespace reason_core
} // namespace cyber_llama
