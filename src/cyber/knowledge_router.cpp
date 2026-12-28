// -----------------------------------------------------------------------------
// Deterministic grounded knowledge router implementation (C++17, clean-room).
// No network, no model mutation, no threads, no wall-clock reads.
// -----------------------------------------------------------------------------

#include "cyber_llama/knowledge_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace knowledge {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained, deterministic
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void init() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        buflen = 0;
    }

    void transform(const uint8_t * block) {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        uint64_t total_bits = bitlen + static_cast<uint64_t>(buflen) * 8u;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) buf[buflen++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
        transform(buf);
        static const char hex[] = "0123456789abcdef";
        std::string out;
        out.resize(64);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                uint8_t b = static_cast<uint8_t>((state[i] >> (24 - j * 8)) & 0xffu);
                out[static_cast<size_t>(i * 8 + j * 2)] = hex[b >> 4];
                out[static_cast<size_t>(i * 8 + j * 2 + 1)] = hex[b & 0x0fu];
            }
        }
        return out;
    }
};

// Canonical length-prefixed field serialization.
void put_field(std::string & out, std::string_view v) {
    out += std::to_string(v.size());
    out.push_back(':');
    out.append(v.data(), v.size());
    out.push_back(';');
}
void put_u64(std::string & out, uint64_t v) {
    out += std::to_string(v);
    out.push_back(';');
}

bool ascii_alnum(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}
bool is_space_char(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
bool is_control_or_space(unsigned char c) { return c <= 0x20u || c == 0x7fu; }

std::vector<std::string> split_norm_tokens(std::string_view raw) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : raw) {
        unsigned char uc = static_cast<unsigned char>(ch);
        if (ascii_alnum(uc)) {
            cur.push_back(ascii_lower(ch));
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

bool is_stopword(std::string_view t) {
    static const char * const stop[] = {
        "a", "an", "the", "of", "is", "are", "was", "were", "be", "been",
        "to", "in", "on", "for", "and", "or", "not", "what", "which", "who",
        "when", "where", "how", "why", "does", "do", "did", "with", "by",
        "at", "from", "that", "this", "it", "as", "if", "then", "than"};
    for (const char * s : stop) {
        if (t == s) return true;
    }
    return false;
}

std::string canonical_value(const EvidenceCandidate & c) {
    std::string raw = c.claim_value.empty() ? c.text : c.claim_value;
    return normalize_text(raw);
}

bool valid_uri(std::string_view uri, SourceKind source, std::string * reason = nullptr) {
    if (uri.empty()) { if (reason) *reason = "missing-uri"; return false; }
    for (unsigned char c : uri) {
        if (is_control_or_space(c)) { if (reason) *reason = "uri-whitespace"; return false; }
    }
    if (uri.find(':') == std::string_view::npos) {
        if (reason) *reason = "uri-no-scheme";
        return false;
    }
    if (source == SourceKind::Web) {
        if (uri.size() <= 8 || uri.substr(0, 8) != "https://") {
            if (reason) *reason = "web-requires-https";
            return false;
        }
        std::string_view rest = uri.substr(8);
        size_t slash = rest.find('/');
        std::string_view host = slash == std::string_view::npos ? rest : rest.substr(0, slash);
        if (host.empty()) { if (reason) *reason = "web-empty-host"; return false; }
    }
    return true;
}

bool is_sha_hex(std::string_view s) {
    if (s.size() != 64) return false;
    for (unsigned char c : s) {
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

struct ValidateOutcome {
    EvidenceDisposition disposition = EvidenceDisposition::Accepted;
    std::string reason;
    std::string nodata;
};

ValidateOutcome validate_candidate(const EvidenceCandidate & c,
                                   const RouterConfig & cfg) {
    ValidateOutcome out;
    if (c.quarantined) {
        out.disposition = EvidenceDisposition::Quarantined;
        out.reason = "quarantine:" + (c.quarantine_reason.empty() ? std::string("unspecified") : c.quarantine_reason);
        out.nodata = "NODATA:quarantined:" + (c.id.empty() ? c.claim_key : c.id);
        return out;
    }
    if (c.rights == Rights::Unknown || c.rights == Rights::Denied) {
        out.disposition = EvidenceDisposition::RejectedRights;
        out.reason = c.rights == Rights::Unknown ? "rights-unknown" : "rights-denied";
        out.nodata = std::string("NODATA:") + out.reason + ":" +
                     (c.id.empty() ? c.claim_key : c.id);
        return out;
    }
    if (c.id.empty() || c.claim_key.empty() || c.text.empty() ||
        c.content_sha256.empty() || !is_sha_hex(c.content_sha256)) {
        out.disposition = EvidenceDisposition::RejectedNoProvenance;
        out.reason = "missing-provenance";
        out.nodata = "NODATA:no-provenance:" + (c.id.empty() ? c.claim_key : c.id);
        return out;
    }
    std::string uri_reason;
    if (!valid_uri(c.source_uri, c.source, &uri_reason)) {
        out.disposition = EvidenceDisposition::RejectedNoProvenance;
        out.reason = "uri:" + uri_reason;
        out.nodata = "NODATA:no-provenance:" + c.id;
        return out;
    }
    if (sha256_hex(c.text) != c.content_sha256) {
        out.disposition = EvidenceDisposition::RejectedTampered;
        out.reason = "content-sha256-mismatch";
        out.nodata = "NODATA:tampered:" + c.id;
        return out;
    }
    if (cfg.now_ns > 0 && cfg.reject_stale) {
        if (c.valid_to_ns > 0 && cfg.now_ns > c.valid_to_ns) {
            out.disposition = EvidenceDisposition::RejectedStale;
            out.reason = "stale-past-valid-to";
            out.nodata = "NODATA:stale:" + c.claim_key;
            return out;
        }
        if (c.valid_from_ns > 0 && cfg.now_ns < c.valid_from_ns) {
            out.disposition = EvidenceDisposition::RejectedStale;
            out.reason = "not-yet-valid";
            out.nodata = "NODATA:stale:" + c.claim_key;
            return out;
        }
    }
    if (!std::isfinite(c.confidence) || c.confidence < cfg.min_confidence) {
        out.disposition = EvidenceDisposition::RejectedPolicy;
        out.reason = std::isfinite(c.confidence) ? "low-confidence" : "non-finite-confidence";
        out.nodata = "NODATA:policy-rejected:" + c.claim_key;
        return out;
    }
    return out;
}

bool candidate_less(const EvidenceCandidate & a, const EvidenceCandidate & b) {
    if (a.score_hint != b.score_hint) return a.score_hint > b.score_hint;
    if (a.verifiable_ground_truth != b.verifiable_ground_truth)
        return a.verifiable_ground_truth > b.verifiable_ground_truth;
    if (a.confidence != b.confidence) return a.confidence > b.confidence;
    return std::tie(a.claim_key, a.source_uri, a.content_sha256, a.id, a.text) <
           std::tie(b.claim_key, b.source_uri, b.content_sha256, b.id, b.text);
}

std::string record_digest(const EvidenceRecord & r) {
    std::string buf;
    put_field(buf, "evidence-record-v1");
    put_field(buf, r.candidate.id);
    put_field(buf, r.candidate.source_uri);
    put_field(buf, r.candidate.claim_key);
    put_field(buf, canonical_value(r.candidate));
    put_field(buf, r.candidate.content_sha256);
    put_u64(buf, static_cast<uint64_t>(r.disposition));
    put_field(buf, r.reason);
    put_field(buf, r.citation);
    return sha256_hex(buf);
}

void add_nodata(std::vector<std::string> & list, const std::string & line) {
    if (line.empty()) return;
    if (std::find(list.begin(), list.end(), line) == list.end()) list.push_back(line);
}

std::string ensure_nodata_prefix(std::string s) {
    if (s.empty()) return s;
    if (s.size() >= 7 && s.compare(0, 7, "NODATA:") == 0) return s;
    return "NODATA:" + s;
}

std::string serialize_records(const std::vector<EvidenceRecord> & records) {
    std::string buf;
    put_field(buf, "records-v1");
    put_u64(buf, records.size());
    for (const auto & r : records) put_field(buf, r.digest);
    return buf;
}

} // namespace

// -----------------------------------------------------------------------------
// Public utilities / names
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.init();
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.final_hex();
}

const char * rights_name(Rights rights) noexcept {
    switch (rights) {
        case Rights::Unknown: return "unknown";
        case Rights::Permissive: return "permissive";
        case Rights::ResearchOnly: return "research-only";
        case Rights::Denied: return "denied";
    }
    return "unknown";
}

const char * source_kind_name(SourceKind kind) noexcept {
    switch (kind) {
        case SourceKind::WorkspaceKG: return "workspace-kg";
        case SourceKind::Web: return "web";
        case SourceKind::BiTemporal: return "bitemporal";
        case SourceKind::Parametric: return "parametric";
        case SourceKind::Tool: return "tool";
    }
    return "unknown";
}

const char * adapter_kind_name(AdapterKind kind) noexcept {
    switch (kind) {
        case AdapterKind::Local: return "local";
        case AdapterKind::Web: return "web";
        case AdapterKind::Tool: return "tool";
    }
    return "unknown";
}

const char * disposition_name(EvidenceDisposition d) noexcept {
    switch (d) {
        case EvidenceDisposition::Accepted: return "accepted";
        case EvidenceDisposition::RejectedNoProvenance: return "rejected-no-provenance";
        case EvidenceDisposition::RejectedRights: return "rejected-rights";
        case EvidenceDisposition::RejectedTampered: return "rejected-tampered";
        case EvidenceDisposition::Quarantined: return "quarantined";
        case EvidenceDisposition::RejectedConflict: return "rejected-conflict";
        case EvidenceDisposition::RejectedStale: return "rejected-stale";
        case EvidenceDisposition::RejectedBudget: return "rejected-budget";
        case EvidenceDisposition::RejectedPolicy: return "rejected-policy";
        case EvidenceDisposition::RejectedDuplicate: return "rejected-duplicate";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Query normalization
// -----------------------------------------------------------------------------

std::string normalize_text(std::string_view raw) {
    std::string out;
    bool pending_space = false;
    for (char ch : raw) {
        unsigned char uc = static_cast<unsigned char>(ch);
        if (ascii_alnum(uc)) {
            if (pending_space && !out.empty()) out.push_back(' ');
            pending_space = false;
            out.push_back(ascii_lower(ch));
        } else if (is_space_char(uc) || !ascii_alnum(uc)) {
            pending_space = true;
        }
    }
    return out;
}

NormalizedQuery normalize_query(std::string_view raw) {
    NormalizedQuery q;
    q.original.assign(raw.data(), raw.size());
    std::vector<std::string> all = split_norm_tokens(raw);
    for (size_t i = 0; i < all.size(); ++i) {
        if (i) q.normalized.push_back(' ');
        q.normalized += all[i];
        if (!is_stopword(all[i])) q.tokens.push_back(all[i]);
    }
    q.terms = q.tokens;
    std::sort(q.terms.begin(), q.terms.end());
    q.terms.erase(std::unique(q.terms.begin(), q.terms.end()), q.terms.end());
    std::string buf;
    put_field(buf, "normalized-query-v1");
    put_field(buf, q.normalized);
    for (const auto & t : q.terms) put_field(buf, t);
    q.digest = sha256_hex(buf);
    return q;
}

// -----------------------------------------------------------------------------
// Citation validation
// -----------------------------------------------------------------------------

std::string format_citation(const EvidenceCandidate & candidate) {
    return "[" + candidate.id + " | " + candidate.source_uri +
           " | sha256:" + candidate.content_sha256 + "]";
}

CitationValidation validate_citation(std::string_view citation,
                                     const EvidenceCandidate & candidate) {
    CitationValidation out;
    if (candidate.id.empty() || candidate.claim_key.empty() || candidate.text.empty()) {
        out.reason = "candidate-missing-provenance";
        return out;
    }
    if (candidate.content_sha256.empty() || !is_sha_hex(candidate.content_sha256)) {
        out.reason = "candidate-missing-hash";
        return out;
    }
    std::string uri_reason;
    if (!valid_uri(candidate.source_uri, candidate.source, &uri_reason)) {
        out.reason = "candidate-uri:" + uri_reason;
        return out;
    }
    if (sha256_hex(candidate.text) != candidate.content_sha256) {
        out.reason = "candidate-content-tampered";
        return out;
    }
    const std::string expected = format_citation(candidate);
    if (citation.size() != expected.size() ||
        citation.compare(0, citation.size(), expected) != 0) {
        out.reason = "citation-mismatch";
        return out;
    }
    out.valid = true;
    out.reason = "ok";
    return out;
}

// -----------------------------------------------------------------------------
// Routing
// -----------------------------------------------------------------------------

RoutingResult route_knowledge(const RouteRequest & request) {
    RoutingResult result;
    result.query = normalize_query(request.query_text);
    const RouterConfig & cfg = request.config;

    if (result.query.normalized.empty()) {
        add_nodata(result.nodata, "NODATA:empty-query");
    }

    std::vector<EvidenceCandidate> offered;
    uint32_t offered_total = 0;
    uint32_t bytes_committed = 0;

    if (!result.query.normalized.empty()) {
        for (const AdapterSpec & adapter : request.adapters) {
            const std::string name = adapter.name.empty() ? std::string(adapter_kind_name(adapter.kind)) : adapter.name;
            if (!adapter.fn) {
                add_nodata(result.nodata, "NODATA:adapter-missing:" + name);
                continue;
            }
            if (result.stats.adapters_called >= cfg.budget.max_calls) {
                add_nodata(result.nodata, "NODATA:budget-calls:" + name);
                continue;
            }
            if (adapter.kind == AdapterKind::Web &&
                result.stats.web_calls >= cfg.budget.max_web_calls) {
                add_nodata(result.nodata, "NODATA:budget-web-calls:" + name);
                continue;
            }
            if (adapter.kind == AdapterKind::Tool &&
                result.stats.tool_calls >= cfg.budget.max_tool_calls) {
                add_nodata(result.nodata, "NODATA:budget-tool-calls:" + name);
                continue;
            }
            if (offered_total >= cfg.budget.max_candidates) {
                add_nodata(result.nodata, "NODATA:budget-candidates:" + name);
                continue;
            }
            if (bytes_committed >= cfg.budget.max_bytes) {
                add_nodata(result.nodata, "NODATA:budget-bytes:" + name);
                continue;
            }

            const uint32_t remain_candidates = cfg.budget.max_candidates - offered_total;
            const uint32_t remain_bytes = cfg.budget.max_bytes - bytes_committed;
            AdapterRequest areq;
            areq.query = result.query;
            areq.max_results = remain_candidates;
            areq.max_bytes = remain_bytes;

            result.stats.adapters_called++;
            if (adapter.kind == AdapterKind::Web) result.stats.web_calls++;
            else if (adapter.kind == AdapterKind::Tool) result.stats.tool_calls++;
            else result.stats.local_calls++;

            AdapterResult res = adapter.fn(areq);
            if (!res.nodata.empty()) add_nodata(result.nodata, ensure_nodata_prefix(res.nodata));

            uint64_t text_bytes = 0;
            for (const auto & c : res.candidates) text_bytes += c.text.size();
            uint64_t fetched = std::max<uint64_t>(res.bytes_fetched, text_bytes);
            if (fetched > remain_bytes) {
                add_nodata(result.nodata, "NODATA:budget-bytes:" + name);
                bytes_committed = cfg.budget.max_bytes;
                result.stats.bytes_fetched = cfg.budget.max_bytes;
                continue;
            }
            bytes_committed += static_cast<uint32_t>(fetched);
            result.stats.bytes_fetched = bytes_committed;

            std::sort(res.candidates.begin(), res.candidates.end(), candidate_less);
            if (res.candidates.size() > remain_candidates) {
                add_nodata(result.nodata, "NODATA:budget-candidates:" + name);
                res.candidates.resize(remain_candidates);
            }
            offered_total += static_cast<uint32_t>(res.candidates.size());
            for (auto & c : res.candidates) offered.push_back(std::move(c));
        }
    }

    std::sort(offered.begin(), offered.end(), candidate_less);

    result.records.reserve(offered.size());
    for (const auto & c : offered) {
        EvidenceRecord r;
        r.candidate = c;
        const ValidateOutcome v = validate_candidate(c, cfg);
        r.disposition = v.disposition;
        r.reason = v.reason;
        if (!v.nodata.empty()) add_nodata(result.nodata, v.nodata);
        result.records.push_back(std::move(r));
    }

    // Conflict grouping across preliminary accepted records.
    std::map<std::string, std::set<std::string>> values_by_key;
    for (const auto & r : result.records) {
        if (r.disposition == EvidenceDisposition::Accepted) {
            values_by_key[r.candidate.claim_key].insert(canonical_value(r.candidate));
        }
    }
    for (const auto & kv : values_by_key) {
        if (kv.second.size() > 1) {
            result.conflicts.push_back(kv.first);
            result.stats.conflicts++;
            add_nodata(result.nodata, "NODATA:conflict:" + kv.first);
            for (auto & r : result.records) {
                if (r.disposition == EvidenceDisposition::Accepted &&
                    r.candidate.claim_key == kv.first) {
                    r.disposition = EvidenceDisposition::RejectedConflict;
                    r.reason = "conflicting-values";
                }
            }
        }
    }

    // Deduplicate agreeing claims: keep the best-ranked record per claim key.
    std::set<std::string> seen_keys;
    for (auto & r : result.records) {
        if (r.disposition != EvidenceDisposition::Accepted) continue;
        if (!seen_keys.insert(r.candidate.claim_key).second) {
            r.disposition = EvidenceDisposition::RejectedDuplicate;
            r.reason = "duplicate-claim";
        }
    }

    // Evidence count/byte budget and citation validation.
    std::set<std::string> seen_citations;
    uint32_t accepted_count = 0;
    uint64_t accepted_bytes = 0;
    for (auto & r : result.records) {
        if (r.disposition != EvidenceDisposition::Accepted) continue;
        const uint64_t sz = r.candidate.text.size();
        if (accepted_count >= cfg.max_evidence ||
            accepted_bytes + sz > cfg.max_evidence_bytes) {
            r.disposition = EvidenceDisposition::RejectedBudget;
            r.reason = "evidence-budget";
            add_nodata(result.nodata, "NODATA:evidence-budget:" + r.candidate.claim_key);
            continue;
        }
        const CitationValidation cv = validate_citation(format_citation(r.candidate), r.candidate);
        if (!cv.valid) {
            r.disposition = EvidenceDisposition::RejectedTampered;
            r.reason = "citation-invalid:" + cv.reason;
            add_nodata(result.nodata, "NODATA:tampered:" + r.candidate.id);
            continue;
        }
        r.citation = format_citation(r.candidate);
        accepted_count++;
        accepted_bytes += sz;
        seen_citations.insert(r.citation);
    }
    result.citations.assign(seen_citations.begin(), seen_citations.end());

    result.stats.offered = static_cast<uint32_t>(result.records.size());
    result.stats.accepted = accepted_count;
    result.stats.quarantined = 0;
    for (auto & r : result.records) {
        if (r.disposition == EvidenceDisposition::Quarantined) result.stats.quarantined++;
        r.digest = record_digest(r);
    }
    result.stats.rejected = result.stats.offered - result.stats.accepted;

    // Cache / prefix reuse hints.
    if (!result.query.normalized.empty()) {
        result.cache.query_key = sha256_hex("query:" + result.query.normalized);
        result.cache.kv_prefix_key = sha256_hex("kv-prefix:" + result.query.normalized);
        result.cache.prefix_reuse_eligible = true;
        result.cache.stable_prefix_bytes = static_cast<uint32_t>(result.query.normalized.size());
    } else {
        result.cache.nodata = "NODATA:empty-query";
    }
    std::string accepted_digestbuf;
    put_field(accepted_digestbuf, "evidence-context-v1");
    put_field(accepted_digestbuf, result.query.normalized);
    if (accepted_count > 0) {
        put_u64(accepted_digestbuf, accepted_count);
        for (const auto & r : result.records) {
            if (r.disposition == EvidenceDisposition::Accepted) put_field(accepted_digestbuf, r.digest);
        }
        result.cache.evidence_context_key = sha256_hex(accepted_digestbuf);
        result.cache.evidence_reuse_eligible = true;
    } else {
        if (result.cache.nodata.empty()) result.cache.nodata = "NODATA:no-grounded-evidence";
    }

    // Canonical routing digest.
    std::string buf;
    put_field(buf, "knowledge-route-v1");
    put_field(buf, result.query.normalized);
    put_field(buf, result.query.digest);
    put_field(buf, serialize_records(result.records));
    for (const auto & c : result.conflicts) put_field(buf, c);
    for (const auto & c : result.citations) put_field(buf, c);
    for (const auto & n : result.nodata) put_field(buf, n);
    put_field(buf, result.cache.query_key);
    put_field(buf, result.cache.evidence_context_key);
    put_u64(buf, result.stats.accepted);
    put_u64(buf, result.stats.rejected);
    result.digest = sha256_hex(buf);
    return result;
}

std::vector<const EvidenceRecord *> accepted_records(const RoutingResult & result) {
    std::vector<const EvidenceRecord *> out;
    for (const auto & r : result.records) {
        if (r.disposition == EvidenceDisposition::Accepted) out.push_back(&r);
    }
    return out;
}

bool has_conflict(const RoutingResult & result, std::string_view claim_key) {
    for (const auto & k : result.conflicts) {
        if (k == claim_key) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Steering plan (descriptor only; never mutates model state)
// -----------------------------------------------------------------------------

SteeringPlan build_steering_plan(const RoutingResult & result,
                                 const SteeringPlanConfig & config) {
    SteeringPlan plan;
    plan.plan_only = true;
    plan.mutates_model = false;
    plan.target_claim_key = config.target_claim_key;
    plan.host_seam = "host.apply_subspace_cvec";

    const bool cfg_ok =
        config.n_layer > 0 && config.il_end < config.n_layer &&
        config.il_start <= config.il_end &&
        config.basis_count >= 1 && config.basis_count <= 64 &&
        std::isfinite(config.max_norm_ratio) && config.max_norm_ratio >= 0.0;
    if (!cfg_ok) {
        plan.nodata = "NODATA:steering-config-invalid";
    } else {
        plan.il_start = config.il_start;
        plan.il_end = config.il_end;
        plan.basis_count = config.basis_count;
        plan.max_norm_ratio = std::min(0.15, config.max_norm_ratio);
    }

    if (cfg_ok) {
        for (const auto & r : result.records) {
            if (r.disposition != EvidenceDisposition::Accepted) continue;
            if (!config.target_claim_key.empty() &&
                r.candidate.claim_key != config.target_claim_key) continue;
            plan.evidence_digests.push_back(r.digest);
        }
        if (plan.evidence_digests.empty()) {
            plan.nodata = "NODATA:no-grounded-evidence";
        } else {
            std::string dbuf;
            put_field(dbuf, "steering-direction-descriptor-v1");
            put_field(dbuf, config.target_claim_key);
            put_u64(dbuf, plan.il_start);
            put_u64(dbuf, plan.il_end);
            put_u64(dbuf, plan.basis_count);
            for (const auto & d : plan.evidence_digests) put_field(dbuf, d);
            plan.direction_sha256 = sha256_hex(dbuf);
            plan.valid = true;
            plan.nodata.clear();
        }
    }

    std::string buf;
    put_field(buf, "steering-plan-v1");
    put_u64(buf, plan.valid ? 1u : 0u);
    put_u64(buf, plan.plan_only ? 1u : 0u);
    put_u64(buf, plan.mutates_model ? 1u : 0u);
    put_u64(buf, plan.il_start);
    put_u64(buf, plan.il_end);
    put_u64(buf, plan.basis_count);
    put_field(buf, std::to_string(plan.max_norm_ratio));
    put_field(buf, plan.target_claim_key);
    for (const auto & d : plan.evidence_digests) put_field(buf, d);
    put_field(buf, plan.direction_sha256);
    put_field(buf, plan.host_seam);
    put_field(buf, plan.nodata);
    plan.digest = sha256_hex(buf);
    return plan;
}

// -----------------------------------------------------------------------------
// Grounded answer composition
// -----------------------------------------------------------------------------

const char * epistemic_class_name(EpistemicClass c) noexcept {
    switch (c) {
        case EpistemicClass::Fact: return "FACT";
        case EpistemicClass::Inconclusive: return "INCONCLUSIVE";
        case EpistemicClass::NoData: return "NODATA";
    }
    return "NODATA";
}

ComposedAnswer compose_grounded_answer(const AnswerRequest & request,
                                       const RoutingResult & routed,
                                       const AnswerPolicy & policy) {
    ComposedAnswer ans;
    std::map<std::string, const EvidenceRecord *> accepted;
    for (const auto & r : routed.records) {
        if (r.disposition == EvidenceDisposition::Accepted) accepted[r.candidate.claim_key] = &r;
    }

    std::vector<ClaimRequest> work;
    if (request.claims.empty()) {
        for (const auto & r : routed.records) {
            if (r.disposition != EvidenceDisposition::Accepted) continue;
            ClaimRequest cr;
            cr.claim_key = r.candidate.claim_key;
            cr.value = canonical_value(r.candidate);
            work.push_back(cr);
        }
    } else {
        work = request.claims;
    }

    bool claim_budget_dropped = false;
    if (work.size() > policy.max_claims) {
        work.resize(policy.max_claims);
        claim_budget_dropped = true;
        add_nodata(ans.nodata, "NODATA:claim-budget");
    }

    bool text_budget_dropped = false;
    std::vector<std::string> rendered_lines;
    size_t rendered_bytes = 0;

    for (const auto & cr : work) {
        ComposedClaim cc;
        cc.claim_key = cr.claim_key;
        std::string line;
        if (cr.claim_key.empty()) {
            cc.cls = EpistemicClass::Inconclusive;
            cc.note = "NODATA:empty-claim-key";
            add_nodata(ans.nodata, cc.note);
            line = "INCONCLUSIVE [] " + cc.note;
        } else {
            auto it = accepted.find(cr.claim_key);
            if (it == accepted.end()) {
                cc.cls = EpistemicClass::Inconclusive;
                const std::string key_reason = has_conflict(routed, cr.claim_key)
                    ? "NODATA:conflict:" + cr.claim_key
                    : "NODATA:unanchored-claim:" + cr.claim_key;
                cc.note = key_reason;
                add_nodata(ans.nodata, cc.note);
                line = "INCONCLUSIVE [" + cr.claim_key + "] " + cc.note;
            } else {
                const EvidenceRecord & r = *it->second;
                const std::string ev_value = canonical_value(r.candidate);
                if (!cr.value.empty() && normalize_text(cr.value) != ev_value) {
                    cc.cls = EpistemicClass::Inconclusive;
                    cc.note = "NODATA:evidence-mismatch:" + cr.claim_key;
                    add_nodata(ans.nodata, cc.note);
                    line = "INCONCLUSIVE [" + cr.claim_key + "] " + cc.note;
                } else {
                    cc.cls = EpistemicClass::Fact;
                    cc.value = r.candidate.claim_value.empty() ? r.candidate.text : r.candidate.claim_value;
                    cc.text = cc.value;
                    cc.evidence_ids.push_back(r.candidate.id);
                    cc.citations.push_back(r.citation);
                    cc.confidence = r.candidate.confidence;
                    line = "FACT [" + cr.claim_key + "] " + cc.value;
                    if (policy.include_citations) line += " " + r.citation;
                }
            }
        }
        if (rendered_bytes + (rendered_lines.empty() ? 0 : 1) + line.size() > policy.max_answer_bytes) {
            text_budget_dropped = true;
            add_nodata(ans.nodata, "NODATA:answer-budget");
            break;
        }
        rendered_bytes += (rendered_lines.empty() ? 0 : 1) + line.size();
        rendered_lines.push_back(line);

        std::string cbuf;
        put_field(cbuf, "composed-claim-v1");
        put_field(cbuf, cc.claim_key);
        put_field(cbuf, cc.text);
        put_field(cbuf, cc.value);
        put_u64(cbuf, static_cast<uint64_t>(cc.cls));
        put_field(cbuf, cc.note);
        for (const auto & id : cc.evidence_ids) put_field(cbuf, id);
        for (const auto & cit : cc.citations) put_field(cbuf, cit);
        cc.digest = sha256_hex(cbuf);
        ans.claims.push_back(std::move(cc));
    }

    for (const auto & c : ans.claims) {
        if (c.cls != EpistemicClass::Fact) continue;
        for (const auto & cit : c.citations) {
            if (std::find(ans.citations.begin(), ans.citations.end(), cit) == ans.citations.end())
                ans.citations.push_back(cit);
        }
    }

    for (size_t i = 0; i < rendered_lines.size(); ++i) {
        if (i) ans.text.push_back('\n');
        ans.text += rendered_lines[i];
    }

    uint32_t fact_count = 0;
    for (const auto & c : ans.claims) {
        if (c.cls == EpistemicClass::Fact) fact_count++;
    }
    const bool truncated = claim_budget_dropped || text_budget_dropped;
    if (fact_count > 0 && fact_count == ans.claims.size() && !truncated) {
        ans.overall = EpistemicClass::Fact;
        ans.grounded = true;
    } else if (!ans.claims.empty()) {
        ans.overall = EpistemicClass::Inconclusive;
        ans.grounded = false;
    } else {
        ans.overall = EpistemicClass::NoData;
        ans.grounded = false;
        add_nodata(ans.nodata, "NODATA:no-grounded-evidence");
        ans.text = "NODATA:no-grounded-evidence";
    }
    if (ans.overall == EpistemicClass::Fact && ans.text.empty()) {
        ans.text = "NODATA:answer-budget";
        ans.overall = EpistemicClass::Inconclusive;
        ans.grounded = false;
    }

    std::string buf;
    put_field(buf, "composed-answer-v1");
    put_field(buf, normalize_text(request.question));
    put_u64(buf, static_cast<uint64_t>(ans.overall));
    put_field(buf, ans.text);
    for (const auto & c : ans.claims) put_field(buf, c.digest);
    for (const auto & c : ans.citations) put_field(buf, c);
    for (const auto & n : ans.nodata) put_field(buf, n);
    ans.digest = sha256_hex(buf);
    return ans;
}

} // namespace knowledge
} // namespace cyber_llama
