#include "cyber_llama/refinement_loop.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace refinement_loop {

namespace {

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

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

std::string sha256_hex_impl(std::string_view data) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    std::string msg(data);
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    msg.push_back(static_cast<char>(0x80));
    while (msg.size() % 64u != 56u) {
        msg.push_back(static_cast<char>(0x00));
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xFFULL));
    }

    for (size_t off = 0; off < msg.size(); off += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const unsigned char * p = reinterpret_cast<const unsigned char *>(
                msg.data() + off + static_cast<size_t>(i) * 4u);
            w[i] = (static_cast<uint32_t>(p[0]) << 24) |
                   (static_cast<uint32_t>(p[1]) << 16) |
                   (static_cast<uint32_t>(p[2]) << 8) |
                   static_cast<uint32_t>(p[3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^
                                (w[i - 15] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^
                                (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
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

    static const char * kHex = "0123456789abcdef";
    std::string out(64u, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            const uint32_t shift = static_cast<uint32_t>((3 - j) * 8);
            const uint8_t byte = static_cast<uint8_t>((h[i] >> shift) & 0xFFu);
            out[static_cast<size_t>(i * 8 + j * 2)] = kHex[byte >> 4u];
            out[static_cast<size_t>(i * 8 + j * 2 + 1)] = kHex[byte & 0x0Fu];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Deterministic canonical JSON helpers
// ---------------------------------------------------------------------------

void append_json_string(std::string & out, const std::string & value) {
    out += '"';
    for (unsigned char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    out += '"';
}

std::string json_double(double v) {
    if (std::isnan(v)) return "\"nan\"";
    if (std::isinf(v)) return v > 0.0 ? "\"inf\"" : "\"-inf\"";
    if (std::fabs(v) < 0.5e-9) v = 0.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9f", v);
    return std::string(buf);
}

class JsonObj {
public:
    void add_string(const char * key, const std::string & value) {
        sep(key);
        append_json_string(buf_, value);
    }
    void add_raw(const char * key, const std::string & raw) {
        sep(key);
        buf_ += raw;
    }
    void add_bool(const char * key, bool value) {
        sep(key);
        buf_ += value ? "true" : "false";
    }
    void add_uint(const char * key, uint64_t value) {
        sep(key);
        buf_ += std::to_string(value);
    }
    void add_double(const char * key, double value) {
        sep(key);
        buf_ += json_double(value);
    }
    std::string done() {
        buf_ += '}';
        return buf_;
    }

private:
    void sep(const char * key) {
        if (!first_) buf_ += ',';
        first_ = false;
        buf_ += '"';
        buf_ += key;
        buf_ += "\":";
    }
    std::string buf_ = "{";
    bool first_ = true;
};

std::string canonical_evidence_json(const std::vector<EvidenceItem> & evidence) {
    std::string out = "[";
    for (size_t i = 0; i < evidence.size(); ++i) {
        if (i != 0) out += ',';
        JsonObj o;
        o.add_string("id", evidence[i].id);
        o.add_string("source", evidence[i].source);
        o.add_string("text", evidence[i].text);
        out += o.done();
    }
    out += ']';
    return out;
}

std::string evidence_refs_json(const std::vector<EvidenceRef> & refs) {
    std::string out = "[";
    for (size_t i = 0; i < refs.size(); ++i) {
        if (i != 0) out += ',';
        JsonObj o;
        o.add_string("evidence_id", refs[i].evidence_id);
        o.add_string("quote", refs[i].quote);
        out += o.done();
    }
    out += ']';
    return out;
}

std::string issues_json(const std::vector<CriticIssue> & issues) {
    std::string out = "[";
    for (size_t i = 0; i < issues.size(); ++i) {
        if (i != 0) out += ',';
        JsonObj o;
        o.add_string("id", issues[i].id);
        o.add_string("severity", severity_name(issues[i].severity));
        o.add_string("message", issues[i].message);
        o.add_raw("evidence", evidence_refs_json(issues[i].evidence));
        out += o.done();
    }
    out += ']';
    return out;
}

std::string compute_delta_sha256(const std::string & parent_sha256,
                                 const std::string & content_sha256,
                                 const std::vector<CriticIssue> & issues) {
    std::string payload = "refinement-delta-v1\nparent=";
    payload += parent_sha256;
    payload += "\ncandidate=";
    payload += content_sha256;
    payload += "\nissues=";
    payload += issues_json(issues);
    return sha256_hex_impl(payload);
}

std::string revision_json(const Revision & rev) {
    JsonObj o;
    o.add_uint("round", rev.round);
    o.add_string("parent_sha256", rev.parent_sha256);
    o.add_string("content_sha256", rev.content_sha256);
    o.add_string("delta_sha256", rev.delta_sha256);
    o.add_double("score", rev.score);
    o.add_bool("score_present", rev.score_present);
    o.add_double("delta_vs_parent", rev.delta_vs_parent);
    o.add_double("delta_vs_best", rev.delta_vs_best);
    o.add_bool("accepted", rev.accepted);
    o.add_bool("rejected", rev.rejected);
    o.add_bool("rollback", rev.rollback);
    o.add_uint("tokens_used", rev.tokens_used);
    o.add_raw("issues", issues_json(rev.issues));
    o.add_raw("evidence", evidence_refs_json(rev.evidence));
    return o.done();
}

std::string canonical_trace(const RunResult & res) {
    std::string revs = "[";
    for (size_t i = 0; i < res.revisions.size(); ++i) {
        if (i != 0) revs += ',';
        revs += revision_json(res.revisions[i]);
    }
    revs += ']';

    JsonObj cfg;
    cfg.add_string("producer_id", res.config.producer_id);
    cfg.add_string("critic_id", res.config.critic_id);
    cfg.add_string("verifier_id", res.config.verifier_id);
    cfg.add_uint("max_rounds", res.config.max_rounds);
    cfg.add_uint("stagnation_patience", res.config.stagnation_patience);
    cfg.add_uint("delta_patience", res.config.delta_patience);
    cfg.add_uint("oscillation_window", res.config.oscillation_window);
    cfg.add_double("score_epsilon", res.config.score_epsilon);
    cfg.add_uint("max_tokens", res.config.max_tokens);
    cfg.add_uint("max_time_ms", res.config.max_time_ms);
    cfg.add_uint("max_candidate_bytes", res.config.max_candidate_bytes);

    JsonObj counters;
    counters.add_uint("rounds_completed", res.rounds_completed);
    counters.add_uint("critic_rounds", res.critic_rounds);
    counters.add_uint("accepted_revisions", res.accepted_revisions);
    counters.add_uint("rejected_revisions", res.rejected_revisions);
    counters.add_uint("rollbacks", res.rollbacks);
    counters.add_uint("total_tokens", res.total_tokens);
    counters.add_uint("elapsed_ms", res.elapsed_ms);

    JsonObj best;
    best.add_uint("round", res.best_round);
    best.add_double("score", res.best_score);
    best.add_string("sha256", res.best_sha256);

    JsonObj root;
    root.add_uint("schema", kSchemaVersion);
    root.add_string("module", "refinement_loop");
    root.add_uint("version", 1);
    root.add_string("mode", run_mode_name(res.mode));
    root.add_string("status", status_token(res.status));
    root.add_string("stop_reason", stop_reason_token(res.stop_reason));
    root.add_bool("ok", res.ok);
    root.add_bool("has_best", res.has_best);
    root.add_raw("config", cfg.done());
    root.add_string("question_sha256", res.question_sha256);
    root.add_string("evidence_sha256", res.evidence_sha256);
    root.add_raw("counters", counters.done());
    root.add_raw("best", best.done());
    root.add_raw("revisions", revs);
    return root.done();
}

std::string canonical_receipt(const RunResult & res) {
    JsonObj root;
    root.add_uint("schema", kSchemaVersion);
    root.add_string("module", "refinement_loop");
    root.add_uint("version", 1);
    root.add_string("mode", run_mode_name(res.mode));
    root.add_string("status", status_token(res.status));
    root.add_string("stop_reason", stop_reason_token(res.stop_reason));
    root.add_string("best_text", res.best_text);
    root.add_string("best_sha256", res.best_sha256);
    root.add_double("best_score", res.best_score);
    root.add_uint("best_round", res.best_round);
    root.add_string("trace_sha256", res.trace_sha256);
    root.add_string("question_sha256", res.question_sha256);
    root.add_string("evidence_sha256", res.evidence_sha256);
    return root.done();
}

void finalize(RunResult & res) {
    res.ok = (res.status == Status::Ok && res.has_best);
    if (res.has_best) {
        res.best_sha256 = sha256_hex_impl(res.best_text);
    } else {
        res.best_text.clear();
        res.best_sha256.clear();
        res.best_score = 0.0;
        res.best_round = 0;
    }
    res.trace_canonical_json = canonical_trace(res);
    res.trace_sha256 = sha256_hex_impl(res.trace_canonical_json);
    res.receipt_canonical_json = canonical_receipt(res);
    res.receipt_sha256 = sha256_hex_impl(res.receipt_canonical_json);
}

void mark_error(RunResult & res, Status status) {
    res.status = status;
    res.stop_reason = StopReason::Error;
    res.ok = false;
    res.has_best = false;
    res.best_text.clear();
    res.best_sha256.clear();
    res.best_score = 0.0;
    res.best_round = 0;
}

RunResult fail_result(RunResult res, Status status) {
    mark_error(res, status);
    finalize(res);
    return res;
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

const std::string * find_evidence_text(const std::vector<EvidenceItem> & evidence,
                                       const std::string & id) {
    for (const EvidenceItem & item : evidence) {
        if (item.id == id) return &item.text;
    }
    return nullptr;
}

Status validate_config(const RefinementConfig & cfg, const Callbacks & cb) {
    auto bad_id = [](const std::string & id) {
        return id.empty() || id.size() > kMaxIdBytes;
    };
    if (bad_id(cfg.producer_id) || bad_id(cfg.critic_id) || bad_id(cfg.verifier_id)) {
        return Status::NoDataInvalidConfig;
    }
    if (cfg.critic_id == cfg.producer_id) {
        return Status::RejectedCriticNotIndependent;
    }
    if (cfg.verifier_id == cfg.producer_id || cfg.verifier_id == cfg.critic_id) {
        return Status::RejectedJudgeNotIndependent;
    }
    if (cfg.max_rounds < 1u || cfg.max_rounds > kHardMaxRounds) {
        return Status::NoDataInvalidConfig;
    }
    if (cfg.stagnation_patience < 1u || cfg.stagnation_patience > 32u) {
        return Status::NoDataInvalidConfig;
    }
    if (cfg.delta_patience < 1u || cfg.delta_patience > 32u) {
        return Status::NoDataInvalidConfig;
    }
    if (cfg.oscillation_window < 2u || cfg.oscillation_window > 32u) {
        return Status::NoDataInvalidConfig;
    }
    if (!std::isfinite(cfg.score_epsilon) || cfg.score_epsilon <= 0.0 ||
        cfg.score_epsilon > 0.5) {
        return Status::NoDataInvalidConfig;
    }
    if (cfg.max_candidate_bytes < 1u ||
        cfg.max_candidate_bytes > kHardMaxCandidateBytes) {
        return Status::NoDataInvalidConfig;
    }
    if (cfg.max_time_ms > 0u && cb.now_ms == nullptr) {
        return Status::NoDataMissingClock;
    }
    return Status::Ok;
}

Status validate_evidence(const std::vector<EvidenceItem> & evidence) {
    if (evidence.size() > kHardMaxEvidence) return Status::NoDataInvalidEvidence;
    for (size_t i = 0; i < evidence.size(); ++i) {
        const EvidenceItem & item = evidence[i];
        if (item.id.empty() || item.id.size() > kMaxIdBytes) {
            return Status::NoDataInvalidEvidence;
        }
        if (item.text.size() > kMaxEvidenceTextBytes) {
            return Status::NoDataInvalidEvidence;
        }
        for (size_t j = 0; j < i; ++j) {
            if (evidence[j].id == item.id) return Status::NoDataInvalidEvidence;
        }
    }
    return Status::Ok;
}

Status validate_draft_output(const DraftOutput & out, const RefinementConfig & cfg) {
    if (out.plane_id != cfg.producer_id) return Status::RejectedIdentityMismatch;
    if (out.text.empty() || out.text.size() > cfg.max_candidate_bytes) {
        return Status::RejectedInvalidOutput;
    }
    return Status::Ok;
}

Status validate_critic_output(const CriticOutput & out, const RefinementConfig & cfg) {
    if (out.plane_id.empty()) return Status::RejectedIdentityMismatch;
    if (out.plane_id == cfg.producer_id || out.plane_id == cfg.verifier_id) {
        return Status::RejectedCriticNotIndependent;
    }
    if (out.plane_id != cfg.critic_id) return Status::RejectedIdentityMismatch;
    return Status::Ok;
}

Status validate_issues(const std::vector<CriticIssue> & issues,
                       const RefinementRequest & req) {
    if (issues.size() > kHardMaxIssues) return Status::RejectedInvalidOutput;
    for (size_t i = 0; i < issues.size(); ++i) {
        const CriticIssue & issue = issues[i];
        if (issue.id.empty() || issue.id.size() > kMaxIdBytes) {
            return Status::RejectedInvalidOutput;
        }
        for (size_t j = 0; j < i; ++j) {
            if (issues[j].id == issue.id) return Status::RejectedInvalidOutput;
        }
        if (issue.message.empty() || issue.message.size() > 4096u) {
            return Status::RejectedInvalidOutput;
        }
        if (issue.severity != Severity::Low && issue.severity != Severity::Medium &&
            issue.severity != Severity::High) {
            return Status::RejectedInvalidOutput;
        }
        if (issue.evidence.empty()) return Status::RejectedUncitedIssue;
        if (issue.evidence.size() > kHardMaxRefsPerIssue) {
            return Status::RejectedInvalidOutput;
        }
        for (const EvidenceRef & ref : issue.evidence) {
            if (ref.evidence_id.empty() || ref.evidence_id.size() > kMaxIdBytes) {
                return Status::RejectedUngroundedCitation;
            }
            const std::string * text = find_evidence_text(req.evidence, ref.evidence_id);
            if (text == nullptr) return Status::RejectedUngroundedCitation;
            if (ref.quote.empty() || ref.quote.size() > kMaxQuoteBytes) {
                return Status::RejectedUngroundedCitation;
            }
            if (text->find(ref.quote) == std::string::npos) {
                return Status::RejectedUngroundedCitation;
            }
        }
    }
    return Status::Ok;
}

Status validate_verifier_output(const VerifierOutput & out,
                                const RefinementConfig & cfg) {
    if (out.judge_id.empty()) return Status::RejectedIdentityMismatch;
    if (out.judge_id == cfg.producer_id || out.judge_id == cfg.critic_id) {
        return Status::RejectedJudgeNotIndependent;
    }
    if (out.judge_id != cfg.verifier_id) return Status::RejectedIdentityMismatch;
    if (!out.score_present) return Status::NoDataVerifierScoreMissing;
    if (!std::isfinite(out.score)) return Status::RejectedNonFinite;
    if (out.score < 0.0 || out.score > 1.0) return Status::RejectedInvalidScore;
    return Status::Ok;
}

bool detect_oscillation(const std::string & content_sha256,
                        const std::vector<Revision> & revisions,
                        const std::vector<double> & history,
                        double candidate_delta,
                        uint32_t window,
                        double epsilon) {
    // A candidate identical to any earlier state (including the initial draft)
    // is a literal state oscillation (e.g. A -> B -> A).
    for (const Revision & rev : revisions) {
        if (rev.content_sha256 == content_sha256) return true;
    }
    // Score zig-zag: alternating signs on the last three meaningful deltas.
    std::vector<int> signs;
    for (double d : history) {
        if (std::fabs(d) > epsilon) signs.push_back(d > 0.0 ? 1 : -1);
    }
    if (std::fabs(candidate_delta) > epsilon) {
        signs.push_back(candidate_delta > 0.0 ? 1 : -1);
    }
    while (signs.size() > static_cast<size_t>(window)) {
        signs.erase(signs.begin());
    }
    if (signs.size() >= 3u) {
        const size_t n = signs.size();
        if (signs[n - 1] != signs[n - 2] && signs[n - 2] != signs[n - 3]) {
            return true;
        }
    }
    return false;
}

std::vector<EvidenceRef> flatten_issue_evidence(const std::vector<CriticIssue> & issues) {
    std::vector<EvidenceRef> out;
    for (const CriticIssue & issue : issues) {
        for (const EvidenceRef & ref : issue.evidence) out.push_back(ref);
    }
    return out;
}

enum class Gate { None, Canceled, Tokens, Time };

enum class EngineMode { Refinement, OneShot, NaiveFixed };

} // namespace

// ---------------------------------------------------------------------------
// Public labels / names
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "synthetic clean-room prototype; classical deterministic CPU logic only; "
           "no quantum claim; not a live-model accuracy claim or production call path";
}

std::string sha256_hex(std::string_view data) {
    return sha256_hex_impl(data);
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::NoDataMissingDrafter: return "NoDataMissingDrafter";
        case Status::NoDataMissingCritic: return "NoDataMissingCritic";
        case Status::NoDataMissingVerifier: return "NoDataMissingVerifier";
        case Status::NoDataInvalidConfig: return "NoDataInvalidConfig";
        case Status::NoDataMissingClock: return "NoDataMissingClock";
        case Status::NoDataInvalidEvidence: return "NoDataInvalidEvidence";
        case Status::NoDataBudgetExhausted: return "NoDataBudgetExhausted";
        case Status::NoDataCanceled: return "NoDataCanceled";
        case Status::NoDataVerifierScoreMissing: return "NoDataVerifierScoreMissing";
        case Status::NoDataCallbackFailed: return "NoDataCallbackFailed";
        case Status::RejectedCriticNotIndependent: return "RejectedCriticNotIndependent";
        case Status::RejectedJudgeNotIndependent: return "RejectedJudgeNotIndependent";
        case Status::RejectedIdentityMismatch: return "RejectedIdentityMismatch";
        case Status::RejectedUncitedIssue: return "RejectedUncitedIssue";
        case Status::RejectedUngroundedCitation: return "RejectedUngroundedCitation";
        case Status::RejectedNonFinite: return "RejectedNonFinite";
        case Status::RejectedInvalidScore: return "RejectedInvalidScore";
        case Status::RejectedInvalidOutput: return "RejectedInvalidOutput";
        case Status::RejectedTamper: return "RejectedTamper";
    }
    return "Unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::NoDataMissingDrafter: return "NODATA:missing-drafter";
        case Status::NoDataMissingCritic: return "NODATA:missing-critic";
        case Status::NoDataMissingVerifier: return "NODATA:missing-verifier";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataMissingClock: return "NODATA:missing-clock";
        case Status::NoDataInvalidEvidence: return "NODATA:invalid-evidence";
        case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Status::NoDataCanceled: return "NODATA:canceled";
        case Status::NoDataVerifierScoreMissing: return "NODATA:verifier-score-missing";
        case Status::NoDataCallbackFailed: return "NODATA:callback-failed";
        case Status::RejectedCriticNotIndependent: return "RED:critic-not-independent";
        case Status::RejectedJudgeNotIndependent: return "RED:judge-not-independent";
        case Status::RejectedIdentityMismatch: return "RED:identity-mismatch";
        case Status::RejectedUncitedIssue: return "RED:uncited-issue";
        case Status::RejectedUngroundedCitation: return "RED:ungrounded-citation";
        case Status::RejectedNonFinite: return "RED:nonfinite";
        case Status::RejectedInvalidScore: return "RED:invalid-score";
        case Status::RejectedInvalidOutput: return "RED:invalid-output";
        case Status::RejectedTamper: return "RED:tamper";
    }
    return "RED:unknown-status";
}

bool status_is_ok(Status status) noexcept {
    return status == Status::Ok;
}

bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) > 0;
}

const char * stop_reason_name(StopReason reason) noexcept {
    switch (reason) {
        case StopReason::None: return "None";
        case StopReason::ConvergedCriticClean: return "ConvergedCriticClean";
        case StopReason::DeltaConverged: return "DeltaConverged";
        case StopReason::Stagnant: return "Stagnant";
        case StopReason::Oscillation: return "Oscillation";
        case StopReason::MaxRounds: return "MaxRounds";
        case StopReason::BudgetTokens: return "BudgetTokens";
        case StopReason::BudgetTime: return "BudgetTime";
        case StopReason::Canceled: return "Canceled";
        case StopReason::OneShotControl: return "OneShotControl";
        case StopReason::FixedRoundsControl: return "FixedRoundsControl";
        case StopReason::Error: return "Error";
    }
    return "Unknown";
}

const char * stop_reason_token(StopReason reason) noexcept {
    switch (reason) {
        case StopReason::None: return "none";
        case StopReason::ConvergedCriticClean: return "converged";
        case StopReason::DeltaConverged: return "delta-converged";
        case StopReason::Stagnant: return "stagnant";
        case StopReason::Oscillation: return "oscillation";
        case StopReason::MaxRounds: return "max-rounds";
        case StopReason::BudgetTokens: return "budget-tokens";
        case StopReason::BudgetTime: return "budget-time";
        case StopReason::Canceled: return "canceled";
        case StopReason::OneShotControl: return "one-shot";
        case StopReason::FixedRoundsControl: return "fixed-rounds";
        case StopReason::Error: return "error";
    }
    return "unknown";
}

const char * severity_name(Severity severity) noexcept {
    switch (severity) {
        case Severity::Low: return "low";
        case Severity::Medium: return "medium";
        case Severity::High: return "high";
    }
    return "unknown";
}

const char * run_mode_name(RunMode mode) noexcept {
    switch (mode) {
        case RunMode::Refinement: return "refinement";
        case RunMode::OneShotControl: return "one-shot-control";
        case RunMode::NaiveFixedControl: return "naive-fixed-control";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

namespace {

RunResult run_engine(const RefinementRequest & req,
                     const Callbacks & cb,
                     EngineMode engine_mode,
                     uint32_t fixed_rounds) {
    RunResult res;
    if (engine_mode == EngineMode::Refinement) {
        res.mode = RunMode::Refinement;
    } else if (engine_mode == EngineMode::OneShot) {
        res.mode = RunMode::OneShotControl;
    } else {
        res.mode = RunMode::NaiveFixedControl;
    }
    res.config = req.config;
    res.question_sha256 = sha256_hex_impl(req.question);
    res.evidence_sha256 = sha256_hex_impl(canonical_evidence_json(req.evidence));

    if (cb.drafter == nullptr) return fail_result(res, Status::NoDataMissingDrafter);
    if (engine_mode != EngineMode::OneShot && cb.critic == nullptr) {
        return fail_result(res, Status::NoDataMissingCritic);
    }
    if (cb.verifier == nullptr) return fail_result(res, Status::NoDataMissingVerifier);

    Status st = validate_config(req.config, cb);
    if (st != Status::Ok) return fail_result(res, st);

    if (engine_mode == EngineMode::NaiveFixed) {
        if (fixed_rounds < 1u || fixed_rounds > kHardMaxRounds) {
            return fail_result(res, Status::NoDataInvalidConfig);
        }
        res.config.max_rounds = fixed_rounds;
    }

    st = validate_evidence(req.evidence);
    if (st != Status::Ok) return fail_result(res, st);

    uint64_t start_ms = 0;
    if (cb.now_ms != nullptr) start_ms = cb.now_ms(cb.user);
    uint64_t last_elapsed = 0;

    auto sample_clock = [&]() -> uint64_t {
        if (cb.now_ms == nullptr) return last_elapsed;
        const uint64_t now = cb.now_ms(cb.user);
        const uint64_t elapsed = now >= start_ms ? (now - start_ms) : 0;
        if (elapsed > last_elapsed) last_elapsed = elapsed;
        res.elapsed_ms = last_elapsed;
        return last_elapsed;
    };

    auto gate = [&](bool top) -> Gate {
        if (cb.canceled != nullptr && cb.canceled(cb.user)) return Gate::Canceled;
        (void)sample_clock();
        if (res.config.max_time_ms > 0u &&
            last_elapsed >= res.config.max_time_ms) {
            return Gate::Time;
        }
        if (res.config.max_tokens > 0u) {
            const uint64_t used = res.total_tokens;
            const uint64_t limit = res.config.max_tokens;
            if (top ? (used >= limit) : (used > limit)) return Gate::Tokens;
        }
        return Gate::None;
    };

    auto apply_gate = [&](Gate g) {
        if (g == Gate::Canceled) {
            if (res.has_best) {
                res.status = Status::Ok;
                res.stop_reason = StopReason::Canceled;
            } else {
                mark_error(res, Status::NoDataCanceled);
            }
        } else if (g == Gate::Tokens) {
            if (res.has_best) {
                res.status = Status::Ok;
                res.stop_reason = StopReason::BudgetTokens;
            } else {
                mark_error(res, Status::NoDataBudgetExhausted);
            }
        } else if (g == Gate::Time) {
            if (res.has_best) {
                res.status = Status::Ok;
                res.stop_reason = StopReason::BudgetTime;
            } else {
                mark_error(res, Status::NoDataBudgetExhausted);
            }
        }
    };

    auto finish = [&]() -> RunResult {
        finalize(res);
        return res;
    };

    // Initial draft.
    Gate g = gate(true);
    if (g != Gate::None) {
        apply_gate(g);
        return finish();
    }

    DraftInput din;
    din.round = 0u;
    din.is_revision = false;
    din.question = req.question;
    din.evidence = req.evidence;
    DraftOutput dout;
    if (!cb.drafter(cb.user, din, dout)) {
        return fail_result(res, Status::NoDataCallbackFailed);
    }
    res.total_tokens += dout.tokens_used;
    st = validate_draft_output(dout, res.config);
    if (st != Status::Ok) return fail_result(res, st);
    g = gate(false);
    if (g != Gate::None) {
        apply_gate(g);
        return finish();
    }

    // Initial independent verification.
    const std::string initial_sha = sha256_hex_impl(dout.text);
    VerifyInput vin;
    vin.round = 0u;
    vin.is_revision = false;
    vin.question = req.question;
    vin.candidate_text = dout.text;
    vin.candidate_sha256 = initial_sha;
    vin.evidence = req.evidence;
    VerifierOutput vout;
    if (!cb.verifier(cb.user, vin, vout)) {
        return fail_result(res, Status::NoDataCallbackFailed);
    }
    res.total_tokens += vout.tokens_used;
    st = validate_verifier_output(vout, res.config);
    if (st != Status::Ok) return fail_result(res, st);

    Revision r0;
    r0.round = 0u;
    r0.candidate_text = dout.text;
    r0.parent_sha256.clear();
    r0.content_sha256 = initial_sha;
    r0.delta_sha256 = compute_delta_sha256(r0.parent_sha256, r0.content_sha256, {});
    r0.score = vout.score;
    r0.score_present = true;
    r0.delta_vs_parent = 0.0;
    r0.delta_vs_best = 0.0;
    r0.accepted = true;
    r0.rejected = false;
    r0.rollback = false;
    r0.tokens_used = dout.tokens_used + vout.tokens_used;
    res.revisions.push_back(r0);

    res.has_best = true;
    res.best_text = dout.text;
    res.best_sha256 = initial_sha;
    res.best_score = vout.score;
    res.best_round = 0u;
    res.status = Status::Ok;

    g = gate(false);
    if (g != Gate::None) {
        apply_gate(g);
        return finish();
    }

    if (engine_mode == EngineMode::OneShot) {
        res.stop_reason = StopReason::OneShotControl;
        return finish();
    }

    const uint32_t loop_limit =
        (engine_mode == EngineMode::NaiveFixed) ? fixed_rounds : res.config.max_rounds;
    uint32_t stagnation = 0u;
    uint32_t delta_converged = 0u;
    std::vector<double> delta_history;

    for (uint32_t round = 1u; round <= loop_limit; ++round) {
        g = gate(true);
        if (g != Gate::None) {
            apply_gate(g);
            break;
        }

        // Critic evaluates the current best draft and must ground every issue.
        CritiqueInput cin;
        cin.round = round;
        cin.question = req.question;
        cin.candidate_text = res.best_text;
        cin.candidate_sha256 = res.best_sha256;
        cin.evidence = req.evidence;
        CriticOutput cout;
        if (!cb.critic(cb.user, cin, cout)) {
            return fail_result(res, Status::NoDataCallbackFailed);
        }
        res.total_tokens += cout.tokens_used;
        st = validate_critic_output(cout, res.config);
        if (st != Status::Ok) return fail_result(res, st);
        st = validate_issues(cout.issues, req);
        if (st != Status::Ok) return fail_result(res, st);
        res.critic_rounds += 1u;

        g = gate(false);
        if (g != Gate::None) {
            apply_gate(g);
            break;
        }

        if (cout.issues.empty()) {
            res.status = Status::Ok;
            res.stop_reason = StopReason::ConvergedCriticClean;
            break;
        }

        // Drafter proposes a revision for the grounded critique.
        DraftInput rdin;
        rdin.round = round;
        rdin.is_revision = true;
        rdin.question = req.question;
        rdin.best_text = res.best_text;
        rdin.best_sha256 = res.best_sha256;
        rdin.issues = cout.issues;
        rdin.evidence = req.evidence;
        DraftOutput rdout;
        if (!cb.drafter(cb.user, rdin, rdout)) {
            return fail_result(res, Status::NoDataCallbackFailed);
        }
        res.total_tokens += rdout.tokens_used;
        st = validate_draft_output(rdout, res.config);
        if (st != Status::Ok) return fail_result(res, st);

        g = gate(false);
        if (g != Gate::None) {
            apply_gate(g);
            break;
        }

        // Independent verifier/judge scores the candidate.
        const std::string cand_sha = sha256_hex_impl(rdout.text);
        VerifyInput rvin;
        rvin.round = round;
        rvin.is_revision = true;
        rvin.question = req.question;
        rvin.candidate_text = rdout.text;
        rvin.candidate_sha256 = cand_sha;
        rvin.parent_sha256 = res.best_sha256;
        rvin.issues = cout.issues;
        rvin.evidence = req.evidence;
        VerifierOutput rvout;
        if (!cb.verifier(cb.user, rvin, rvout)) {
            return fail_result(res, Status::NoDataCallbackFailed);
        }
        res.total_tokens += rvout.tokens_used;
        st = validate_verifier_output(rvout, res.config);
        if (st != Status::Ok) return fail_result(res, st);

        g = gate(false);
        if (g != Gate::None) {
            apply_gate(g);
            break;
        }

        Revision rev;
        rev.round = round;
        rev.candidate_text = rdout.text;
        rev.parent_sha256 = res.best_sha256;
        rev.content_sha256 = cand_sha;
        rev.issues = cout.issues;
        rev.evidence = flatten_issue_evidence(cout.issues);
        rev.delta_sha256 =
            compute_delta_sha256(rev.parent_sha256, rev.content_sha256, rev.issues);
        rev.score = rvout.score;
        rev.score_present = true;
        rev.delta_vs_parent = rvout.score - res.best_score;
        rev.delta_vs_best = rev.delta_vs_parent;
        rev.tokens_used = cout.tokens_used + rdout.tokens_used + rvout.tokens_used;
        res.rounds_completed += 1u;

        if (engine_mode == EngineMode::Refinement) {
            const bool oscillating = detect_oscillation(
                rev.content_sha256, res.revisions, delta_history, rev.delta_vs_parent,
                res.config.oscillation_window, res.config.score_epsilon);
            if (oscillating) {
                rev.accepted = false;
                rev.rejected = true;
                rev.rollback = true;
                res.revisions.push_back(rev);
                res.rejected_revisions += 1u;
                res.rollbacks += 1u;
                res.status = Status::Ok;
                res.stop_reason = StopReason::Oscillation;
                break;
            }

            if (rvout.score > res.best_score + res.config.score_epsilon) {
                rev.accepted = true;
                res.best_text = rdout.text;
                res.best_sha256 = rev.content_sha256;
                res.best_score = rvout.score;
                res.best_round = round;
                res.accepted_revisions += 1u;
                res.revisions.push_back(rev);
                delta_history.push_back(rev.delta_vs_parent);
                stagnation = 0u;
                delta_converged = 0u;
            } else {
                rev.accepted = false;
                rev.rejected = true;
                rev.rollback = true;
                res.revisions.push_back(rev);
                res.rejected_revisions += 1u;
                res.rollbacks += 1u;
                delta_history.push_back(rev.delta_vs_parent);
                if (std::fabs(rev.delta_vs_parent) <= res.config.score_epsilon) {
                    delta_converged += 1u;
                } else {
                    delta_converged = 0u;
                }
                stagnation += 1u;
                if (delta_converged >= res.config.delta_patience) {
                    res.status = Status::Ok;
                    res.stop_reason = StopReason::DeltaConverged;
                    break;
                }
                if (stagnation >= res.config.stagnation_patience) {
                    res.status = Status::Ok;
                    res.stop_reason = StopReason::Stagnant;
                    break;
                }
            }
        } else {
            // Naive fixed-round control: accept every revision without
            // monotonic selection, rollback, stagnation or oscillation checks.
            rev.accepted = true;
            rev.rejected = false;
            rev.rollback = false;
            res.best_text = rdout.text;
            res.best_sha256 = rev.content_sha256;
            res.best_score = rvout.score;
            res.best_round = round;
            res.accepted_revisions += 1u;
            res.revisions.push_back(rev);
        }
    }

    if (res.status == Status::Ok && res.stop_reason == StopReason::None) {
        res.stop_reason = (engine_mode == EngineMode::NaiveFixed)
                              ? StopReason::FixedRoundsControl
                              : StopReason::MaxRounds;
    }
    return finish();
}

} // namespace

RunResult run_refinement(const RefinementRequest & req, const Callbacks & cb) {
    return run_engine(req, cb, EngineMode::Refinement, 0u);
}

RunResult run_one_shot_control(const RefinementRequest & req, const Callbacks & cb) {
    return run_engine(req, cb, EngineMode::OneShot, 0u);
}

RunResult run_naive_fixed_round_control(const RefinementRequest & req,
                                        const Callbacks & cb,
                                        uint32_t fixed_rounds) {
    return run_engine(req, cb, EngineMode::NaiveFixed, fixed_rounds);
}

bool verify_receipt(const RunResult & result, std::string * reason) {
    auto fail_with = [&](const char * token) -> bool {
        if (reason != nullptr) *reason = token;
        return false;
    };

    for (const Revision & rev : result.revisions) {
        if (rev.content_sha256 != sha256_hex_impl(rev.candidate_text)) {
            return fail_with("RED:tamper-revision-content");
        }
        const std::string expected_delta =
            compute_delta_sha256(rev.parent_sha256, rev.content_sha256, rev.issues);
        if (rev.delta_sha256 != expected_delta) {
            return fail_with("RED:tamper-revision-delta");
        }
    }

    if (result.has_best) {
        if (result.best_sha256 != sha256_hex_impl(result.best_text)) {
            return fail_with("RED:tamper-best-text");
        }
    } else if (!result.best_text.empty() || !result.best_sha256.empty()) {
        return fail_with("RED:tamper-best-text");
    }

    const std::string trace = canonical_trace(result);
    if (trace != result.trace_canonical_json) {
        return fail_with("RED:tamper-trace-json");
    }
    if (sha256_hex_impl(trace) != result.trace_sha256) {
        return fail_with("RED:tamper-trace-sha256");
    }
    const std::string receipt = canonical_receipt(result);
    if (receipt != result.receipt_canonical_json) {
        return fail_with("RED:tamper-receipt-json");
    }
    if (sha256_hex_impl(receipt) != result.receipt_sha256) {
        return fail_with("RED:tamper-receipt-sha256");
    }
    const bool expected_ok = (result.status == Status::Ok && result.has_best);
    if (result.ok != expected_ok) {
        return fail_with("RED:tamper-ok-flag");
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

} // namespace refinement_loop
} // namespace cyber_llama
