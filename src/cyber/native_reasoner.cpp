#include "cyber_llama/native_reasoner.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace reasoner {
namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

uint64_t fnv_update(uint64_t h, const void* data, size_t n) {
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= kFnvPrime;
    }
    return h;
}

void hash_u8(uint64_t& h, uint8_t v) {
    const unsigned char b = static_cast<unsigned char>(v);
    h = fnv_update(h, &b, 1u);
}

void hash_u32(uint64_t& h, uint32_t v) {
    unsigned char le[4];
    for (int i = 0; i < 4; ++i) {
        le[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFu);
    }
    h = fnv_update(h, le, 4u);
}

void hash_u64(uint64_t& h, uint64_t v) {
    unsigned char le[8];
    for (int i = 0; i < 8; ++i) {
        le[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFu);
    }
    h = fnv_update(h, le, 8u);
}

void hash_field(uint64_t& h, const std::string& s) {
    hash_u64(h, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
        h = fnv_update(h, s.data(), s.size());
    }
}

uint64_t node_digest_value(const Node& n) {
    uint64_t h = kFnvOffset;
    hash_u32(h, n.id);
    hash_u8(h, static_cast<uint8_t>(n.kind));
    hash_u8(h, static_cast<uint8_t>(n.status));
    hash_field(h, n.text);
    hash_field(h, n.source);
    hash_field(h, n.anchor);
    return h;
}

uint64_t edge_digest_value(const Edge& e) {
    uint64_t h = kFnvOffset;
    hash_u32(h, e.id);
    hash_u32(h, e.from);
    hash_u32(h, e.to);
    hash_u8(h, static_cast<uint8_t>(e.kind));
    hash_field(h, e.source);
    hash_field(h, e.anchor);
    return h;
}

bool is_ascii_alnum(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9');
}

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
}

void add_unique_string(std::vector<std::string>& out, const std::string& value) {
    if (value.empty()) {
        return;
    }
    if (std::find(out.begin(), out.end(), value) == out.end()) {
        out.push_back(value);
    }
}

void add_unique_u32(std::vector<uint32_t>& out, uint32_t value) {
    if (std::find(out.begin(), out.end(), value) == out.end()) {
        out.push_back(value);
    }
}

struct Work {
    bool rule_expanded = false;
    bool wait_premises = false;
    uint32_t expanded_rule = kInvalidNode;
    uint32_t fired_rule = kInvalidNode;
    bool local_tried = false;
    bool web_tried = false;
    bool hyp_tried = false;
    std::vector<uint32_t> wait_premise_ids;
    std::vector<uint32_t> derived_from;
    std::vector<uint32_t> support_evidence_ids;
    std::vector<uint32_t> contra_evidence_ids;
    std::vector<std::string> support_verifiers;
    std::vector<std::string> contra_verifiers;
    std::vector<std::string> own_proof;
    std::vector<std::string> own_citations;
};

struct RunCtx {
    explicit RunCtx(const ReasonerRequest& r) : req(r), g(r.graph) {}

    const ReasonerRequest& req;
    ReasoningResult result;
    ReasonGraph g;
    std::vector<Work> work;
    std::vector<bool> rule_expanded;
    std::vector<std::string> trace;
    uint64_t start_us = 0;
    bool budget_failed = false;
    bool tamper_failed = false;
    std::string fail_reason;
};

enum class ActionType {
    FireRule,
    ExpandRule,
    EvidenceLocal,
    EvidenceWeb,
    Hypothesize,
    Terminalize,
};

struct Action {
    ActionType type = ActionType::Terminalize;
    uint32_t node_id = kInvalidNode;
    uint32_t rule_idx = kInvalidNode;
};

uint64_t now_us(RunCtx& c) {
    if (c.req.callbacks.clock != nullptr) {
        return c.req.callbacks.clock(c.req.callbacks.clock_ctx);
    }
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now);
    return static_cast<uint64_t>(us.count());
}

void trace_event(RunCtx& c, const std::string& line) {
    c.trace.push_back(line);
}

void fail_budget(RunCtx& c, const std::string& reason) {
    c.budget_failed = true;
    c.fail_reason = reason;
    trace_event(c, "budget:" + reason);
}

void fail_tamper(RunCtx& c, const std::string& reason) {
    c.tamper_failed = true;
    c.fail_reason = reason;
    c.result.metrics.tamper_rejections++;
    trace_event(c, "tamper:" + reason);
}

bool charge_tokens(RunCtx& c, const std::string& text) {
    const uint32_t cost = estimate_tokens(text);
    const uint64_t next = static_cast<uint64_t>(c.result.metrics.tokens_used) +
                          static_cast<uint64_t>(cost);
    if (next > static_cast<uint64_t>(c.req.budget.max_tokens)) {
        fail_budget(c, "NODATA:budget-tokens");
        return false;
    }
    c.result.metrics.tokens_used = static_cast<uint32_t>(next);
    return true;
}

bool check_time_budget(RunCtx& c) {
    const uint64_t now = now_us(c);
    const uint64_t elapsed = now >= c.start_us ? now - c.start_us : 0u;
    if (elapsed > c.req.budget.max_elapsed_us) {
        fail_budget(c, "NODATA:budget-time");
        return false;
    }
    return true;
}

uint32_t add_node_tracked(RunCtx& c, NodeKind kind, const std::string& text,
                          const std::string& source, const std::string& anchor) {
    const uint32_t id = c.g.add_node(kind, text, source, anchor);
    if (c.work.size() < c.g.nodes.size()) {
        c.work.resize(c.g.nodes.size());
    }
    return id;
}

uint32_t ensure_claim(RunCtx& c, const std::string& text,
                      const std::string& source, const std::string& anchor) {
    const Node* existing = c.g.find_node(NodeKind::Claim, text);
    if (existing != nullptr) {
        return existing->id;
    }
    return add_node_tracked(c, NodeKind::Claim, text, source, anchor);
}

uint32_t find_evidence_node(const RunCtx& c, const std::string& text,
                            const std::string& source,
                            const std::string& anchor) {
    for (size_t i = 0; i < c.g.nodes.size(); ++i) {
        const Node& n = c.g.nodes[i];
        if (n.kind == NodeKind::Evidence && n.text == text &&
            n.source == source && n.anchor == anchor) {
            return n.id;
        }
    }
    return kInvalidNode;
}

void add_edge_once(RunCtx& c, uint32_t from, uint32_t to, EdgeKind kind,
                   const std::string& source, const std::string& anchor) {
    for (const Edge& e : c.g.edges) {
        if (e.from == from && e.to == to && e.kind == kind &&
            e.source == source && e.anchor == anchor) {
            return;
        }
    }
    (void)c.g.add_edge(from, to, kind, source, anchor);
}

bool premise_supported(const RunCtx& c, const std::string& premise) {
    const Node* pn = c.g.find_node(NodeKind::Claim, premise);
    return pn != nullptr && pn->status == NodeStatus::Supported;
}

bool all_premises_supported(const RunCtx& c, const InferenceRule& rule) {
    for (const std::string& premise : rule.premises) {
        if (!premise_supported(c, premise)) {
            return false;
        }
    }
    return !rule.premises.empty();
}

bool find_action(RunCtx& c, uint32_t goal_id, Action* out) {
    (void)goal_id;
    for (size_t i = 0; i < c.g.nodes.size(); ++i) {
        Node& n = c.g.nodes[i];
        if (n.kind != NodeKind::Claim && n.kind != NodeKind::Hypothesis) {
            continue;
        }
        if (n.status != NodeStatus::Pending) {
            continue;
        }
        Work& w = c.work[i];

        if (w.wait_premises) {
            bool any_pending = false;
            for (uint32_t pid : w.wait_premise_ids) {
                const Node* pn = c.g.node(pid);
                if (pn != nullptr && pn->status == NodeStatus::Pending) {
                    any_pending = true;
                    break;
                }
            }
            if (any_pending) {
                continue;
            }
            w.wait_premises = false;
        }

        // 1. Fire any rule whose premises are all supported.
        for (size_t ri = 0; ri < c.req.rules.size(); ++ri) {
            const InferenceRule& rule = c.req.rules[ri];
            if (rule.conclusion != n.text) {
                continue;
            }
            if (all_premises_supported(c, rule)) {
                out->type = ActionType::FireRule;
                out->node_id = n.id;
                out->rule_idx = static_cast<uint32_t>(ri);
                return true;
            }
        }

        // 2. Expand one not-yet-expanded rule whose premises are not dead.
        for (size_t ri = 0; ri < c.req.rules.size(); ++ri) {
            const InferenceRule& rule = c.req.rules[ri];
            if (rule.conclusion != n.text || c.rule_expanded[ri]) {
                continue;
            }
            bool possible = true;
            for (const std::string& premise : rule.premises) {
                const Node* pn = c.g.find_node(NodeKind::Claim, premise);
                if (pn != nullptr &&
                    (pn->status == NodeStatus::Contradicted ||
                     pn->status == NodeStatus::NoData)) {
                    possible = false;
                    break;
                }
            }
            if (!possible) {
                continue;
            }
            out->type = ActionType::ExpandRule;
            out->node_id = n.id;
            out->rule_idx = static_cast<uint32_t>(ri);
            return true;
        }

        // 3. Local / tool evidence request.
        if (!w.local_tried) {
            if (c.req.callbacks.fetch_evidence != nullptr) {
                out->type = ActionType::EvidenceLocal;
                out->node_id = n.id;
                return true;
            }
            w.local_tried = true;
        }

        // 4. Optional web search request.
        if (!w.web_tried) {
            if (c.req.allow_web && c.req.callbacks.web_search != nullptr) {
                out->type = ActionType::EvidenceWeb;
                out->node_id = n.id;
                return true;
            }
            w.web_tried = true;
        }

        // 5. Optional hypothesis expansion (proposals remain untrusted).
        // Only pending claims expand into candidate hypotheses; Hypothesis
        // nodes are verified as candidates and are not recursively expanded.
        if (n.kind == NodeKind::Claim && !w.hyp_tried &&
            c.req.allow_hypotheses &&
            c.req.callbacks.hypothesize != nullptr &&
            c.result.metrics.hypothesis_expansions <
                c.req.budget.max_hypothesis_expansions) {
            out->type = ActionType::Hypothesize;
            out->node_id = n.id;
            return true;
        }

        // 6. No admissible step for this claim: typed NoData terminal.
        out->type = ActionType::Terminalize;
        out->node_id = n.id;
        return true;
    }
    return false;
}

void execute_fire_rule(RunCtx& c, const Action& a) {
    const InferenceRule& rule = c.req.rules[a.rule_idx];
    Node* node = c.g.mutable_node(a.node_id);
    if (node == nullptr || node->status != NodeStatus::Pending) {
        return;
    }
    Work& w = c.work[a.node_id];
    w.derived_from.clear();
    for (const std::string& premise : rule.premises) {
        const Node* pn = c.g.find_node(NodeKind::Claim, premise);
        if (pn != nullptr) {
            add_unique_u32(w.derived_from, pn->id);
        }
    }
    node->status = NodeStatus::Supported;
    w.fired_rule = a.rule_idx;

    std::string step = "rule " + rule.id + ": ";
    for (size_t i = 0; i < rule.premises.size(); ++i) {
        if (i > 0) {
            step += " & ";
        }
        step += rule.premises[i];
    }
    step += " => " + rule.conclusion + " @" + rule.anchor;
    w.own_proof.push_back(step);
    add_unique_string(w.own_citations, rule.anchor);

    for (uint32_t pid : w.derived_from) {
        add_edge_once(c, pid, a.node_id, EdgeKind::DerivedFrom, rule.source,
                      rule.anchor);
    }
    c.result.metrics.rules_fired++;
    trace_event(c, "rule-fired:" + rule.id + ":" + node->text);
}

void execute_expand_rule(RunCtx& c, const Action& a) {
    if (a.rule_idx >= c.req.rules.size()) {
        return;
    }
    const InferenceRule& rule = c.req.rules[a.rule_idx];
    if (c.rule_expanded[a.rule_idx]) {
        return;
    }
    c.rule_expanded[a.rule_idx] = true;
    c.work[a.node_id].rule_expanded = true;
    c.work[a.node_id].expanded_rule = a.rule_idx;
    c.work[a.node_id].wait_premise_ids.clear();
    for (const std::string& premise : rule.premises) {
        const uint32_t pid =
            ensure_claim(c, premise, "rule:" + rule.id, rule.anchor);
        add_unique_u32(c.work[a.node_id].wait_premise_ids, pid);
    }
    c.work[a.node_id].wait_premises = true;
    trace_event(c, "rule-expanded:" + rule.id + ":" +
                       c.g.nodes[a.node_id].text);
}

void execute_evidence(RunCtx& c, const Action& a, bool web) {
    const Node* node = c.g.node(a.node_id);
    if (node == nullptr || node->status != NodeStatus::Pending) {
        return;
    }
    const std::string claim = node->text;
    if (web) {
        if (c.result.metrics.web_requests >= c.req.budget.max_web_requests) {
            fail_budget(c, "NODATA:budget-web-requests");
            return;
        }
        c.result.metrics.web_requests++;
        c.work[a.node_id].web_tried = true;
    } else {
        if (c.result.metrics.evidence_requests >=
            c.req.budget.max_evidence_requests) {
            fail_budget(c, "NODATA:budget-evidence-requests");
            return;
        }
        c.result.metrics.evidence_requests++;
        c.work[a.node_id].local_tried = true;
    }

    EvidenceRequest er;
    er.claim_id = a.node_id;
    er.claim = claim;
    er.query = claim;
    er.kind = web ? EvidenceKind::Web : EvidenceKind::Local;
    er.attempt = 1;

    EvidenceResult res;
    if (web) {
        res = c.req.callbacks.web_search(c.req.callbacks.web_ctx, er);
    } else {
        res = c.req.callbacks.fetch_evidence(c.req.callbacks.fetch_ctx, er);
    }
    trace_event(c, std::string(web ? "web" : "local") + ":request:" + claim +
                       ":ok=" + (res.ok ? "1" : "0") +
                       ":spans=" + std::to_string(res.spans.size()));
    if (!res.ok || res.spans.empty()) {
        return;
    }

    bool any_support = false;
    bool any_contra = false;
    for (const EvidenceSpan& span : res.spans) {
        if (span.text.empty() || span.source.empty() || span.anchor.empty()) {
            c.result.metrics.malformed_records++;
            trace_event(c, "evidence-malformed:" + claim);
            continue;
        }
        const uint64_t digest = fnv1a64(span.text);
        if (span.content_digest != 0 && span.content_digest != digest) {
            fail_tamper(c, "RED:tamper-evidence-digest");
            return;
        }
        uint32_t ev_id = find_evidence_node(c, span.text, span.source,
                                            span.anchor);
        if (ev_id == kInvalidNode) {
            if (!charge_tokens(c, span.text)) {
                return;
            }
            ev_id = add_node_tracked(c, NodeKind::Evidence, span.text,
                                     span.source, span.anchor);
        }
        c.result.metrics.evidence_spans++;

        VerifyRequest vr;
        vr.claim_id = a.node_id;
        vr.claim = claim;
        vr.evidence = span;
        vr.evidence.content_digest = digest;
        vr.attempt = 1;
        c.result.metrics.verifier_calls++;
        VerifyResponse resp =
            c.req.callbacks.verify(c.req.callbacks.verify_ctx, vr);
        if (resp.verdict == TruthVerdict::Supported ||
            resp.verdict == TruthVerdict::Contradicted) {
            if (resp.verifier_id.empty() || resp.cited_anchor.empty() ||
                resp.cited_anchor != span.anchor) {
                c.result.metrics.rejected_verifications++;
                trace_event(c, "verifier-rejected:unanchored:" + claim);
                continue;
            }
        } else if (resp.verdict != TruthVerdict::Unknown) {
            c.result.metrics.rejected_verifications++;
            continue;
        } else {
            continue;
        }

        if (resp.verdict == TruthVerdict::Supported) {
            any_support = true;
            add_unique_u32(c.work[a.node_id].support_evidence_ids, ev_id);
            add_unique_string(c.work[a.node_id].support_verifiers,
                              resp.verifier_id);
            add_edge_once(c, ev_id, a.node_id, EdgeKind::Supports,
                          resp.verifier_id, resp.cited_anchor);
            trace_event(c, "verdict:supported:" + claim + ":" +
                               resp.cited_anchor + ":" + resp.verifier_id);
        } else {
            any_contra = true;
            add_unique_u32(c.work[a.node_id].contra_evidence_ids, ev_id);
            add_unique_string(c.work[a.node_id].contra_verifiers,
                              resp.verifier_id);
            add_edge_once(c, ev_id, a.node_id, EdgeKind::Contradicts,
                          resp.verifier_id, resp.cited_anchor);
            trace_event(c, "verdict:contradicted:" + claim + ":" +
                               resp.cited_anchor + ":" + resp.verifier_id);
        }
    }

    Node* n = c.g.mutable_node(a.node_id);
    if (n == nullptr || n->status != NodeStatus::Pending) {
        return;
    }
    if (any_contra) {
        n->status = NodeStatus::Contradicted;
        c.result.metrics.contradictions++;
        trace_event(c, "contradiction:" + claim);
    } else if (any_support) {
        n->status = NodeStatus::Supported;
        trace_event(c, "supported:" + claim);
    }
}

void execute_hypothesize(RunCtx& c, const Action& a) {
    const Node* node = c.g.node(a.node_id);
    if (node == nullptr || node->status != NodeStatus::Pending) {
        return;
    }
    const std::string claim = node->text;
    c.work[a.node_id].hyp_tried = true;
    c.result.metrics.hypothesis_expansions++;

    HypothesisRequest hr;
    hr.claim_id = a.node_id;
    hr.claim = claim;
    hr.question = c.req.question;
    HypothesisResult res =
        c.req.callbacks.hypothesize(c.req.callbacks.hypothesis_ctx, hr);
    trace_event(c, "hypothesize:" + claim +
                       ":ok=" + (res.ok ? "1" : "0") +
                       ":proposals=" + std::to_string(res.proposals.size()));
    if (!res.ok) {
        return;
    }
    for (const HypothesisProposal& prop : res.proposals) {
        if (prop.text.empty() || prop.source.empty() || prop.anchor.empty()) {
            c.result.metrics.malformed_records++;
            continue;
        }
        if (prop.text == claim) {
            continue;
        }
        if (c.g.find_node(NodeKind::Hypothesis, prop.text) != nullptr) {
            continue;
        }
        if (!charge_tokens(c, prop.text)) {
            return;
        }
        (void)add_node_tracked(c, NodeKind::Hypothesis, prop.text, prop.source,
                               prop.anchor);
        trace_event(c, "hypothesis-proposed:" + prop.text + ":" + prop.anchor);
    }
}

void execute_action(RunCtx& c, const Action& a) {
    switch (a.type) {
    case ActionType::FireRule:
        execute_fire_rule(c, a);
        break;
    case ActionType::ExpandRule:
        execute_expand_rule(c, a);
        break;
    case ActionType::EvidenceLocal:
        execute_evidence(c, a, false);
        break;
    case ActionType::EvidenceWeb:
        execute_evidence(c, a, true);
        break;
    case ActionType::Hypothesize:
        execute_hypothesize(c, a);
        break;
    case ActionType::Terminalize: {
        Node* n = c.g.mutable_node(a.node_id);
        if (n != nullptr && n->status == NodeStatus::Pending) {
            n->status = NodeStatus::NoData;
            trace_event(c, "nodata:" + n->text);
        }
        break;
    }
    }
}

void collect_node_proof(RunCtx& c, uint32_t id, std::vector<bool>& visited,
                        std::vector<std::string>& citations,
                        std::vector<std::string>& proof,
                        std::vector<std::string>& verifier_ids) {
    if (id >= c.g.nodes.size() || visited[id]) {
        return;
    }
    visited[id] = true;
    const Node& n = c.g.nodes[id];
    if (id >= c.work.size()) {
        return;
    }
    const Work& w = c.work[id];

    for (uint32_t pid : w.derived_from) {
        collect_node_proof(c, pid, visited, citations, proof, verifier_ids);
    }
    for (size_t k = 0; k < w.support_evidence_ids.size(); ++k) {
        const uint32_t eid = w.support_evidence_ids[k];
        const Node* en = c.g.node(eid);
        if (en == nullptr) {
            continue;
        }
        add_unique_string(citations, en->anchor);
        const std::string vid =
            k < w.support_verifiers.size() ? w.support_verifiers[k]
                                           : std::string();
        if (!vid.empty()) {
            add_unique_string(verifier_ids, vid);
        }
        std::string line = "evidence " + en->source + ":" + en->anchor +
                           " supports " + n.text;
        if (!vid.empty()) {
            line += " (verifier " + vid + ")";
        }
        proof.push_back(line);
    }
    for (const std::string& step : w.own_proof) {
        proof.push_back(step);
    }
    for (const std::string& cite : w.own_citations) {
        add_unique_string(citations, cite);
    }
    if (n.kind == NodeKind::Evidence) {
        add_unique_string(citations, n.anchor);
    }
}

void collect_contradiction(RunCtx& c, uint32_t id, std::vector<bool>& visited,
                           std::vector<std::string>& citations,
                           std::vector<std::string>& proof,
                           std::vector<std::string>& verifier_ids) {
    if (id >= c.g.nodes.size() || visited[id]) {
        return;
    }
    visited[id] = true;
    const Node& n = c.g.nodes[id];
    if (id >= c.work.size()) {
        return;
    }
    const Work& w = c.work[id];
    for (uint32_t pid : w.derived_from) {
        collect_contradiction(c, pid, visited, citations, proof, verifier_ids);
    }
    for (size_t k = 0; k < w.support_evidence_ids.size(); ++k) {
        const uint32_t eid = w.support_evidence_ids[k];
        const Node* en = c.g.node(eid);
        if (en == nullptr) {
            continue;
        }
        add_unique_string(citations, en->anchor);
        const std::string vid =
            k < w.support_verifiers.size() ? w.support_verifiers[k]
                                           : std::string();
        if (!vid.empty()) {
            add_unique_string(verifier_ids, vid);
        }
        proof.push_back("supported: " + n.text + " @ " + en->source + ":" +
                        en->anchor +
                        (vid.empty() ? std::string()
                                     : " (verifier " + vid + ")"));
    }
    for (size_t k = 0; k < w.contra_evidence_ids.size(); ++k) {
        const uint32_t eid = w.contra_evidence_ids[k];
        const Node* en = c.g.node(eid);
        if (en == nullptr) {
            continue;
        }
        add_unique_string(citations, en->anchor);
        const std::string vid =
            k < w.contra_verifiers.size() ? w.contra_verifiers[k]
                                          : std::string();
        if (!vid.empty()) {
            add_unique_string(verifier_ids, vid);
        }
        proof.push_back("contradicted: " + n.text + " @ " + en->source + ":" +
                        en->anchor +
                        (vid.empty() ? std::string()
                                     : " (verifier " + vid + ")"));
    }
}

void set_absence(ReasoningResult& r, RunStatus status, EpistemicClass ep,
                 Uncertainty unc, const std::string& reason) {
    r.status = status;
    r.reason = reason;
    Answer a;
    a.epistemic = ep;
    a.uncertainty = unc;
    a.verified = false;
    a.judge_approved = false;
    a.reason = reason;
    a.text = reason;
    r.answer = a;
}

std::string compute_trace_digest(const RunCtx& c) {
    std::string blob;
    for (const std::string& line : c.trace) {
        blob += line;
        blob.push_back('\n');
    }
    const ReasoningResult& r = c.result;
    blob += "status=";
    blob += run_status_name(r.status);
    blob += "\nreason=";
    blob += r.reason;
    blob += "\ntext=";
    blob += r.answer.text;
    blob += "\nstatement=";
    blob += r.answer.statement;
    for (const std::string& cite : r.answer.citations) {
        blob += "\ncite=";
        blob += cite;
    }
    for (const std::string& step : r.answer.proof_steps) {
        blob += "\nproof=";
        blob += step;
    }
    for (const std::string& vid : r.answer.verifier_ids) {
        blob += "\nverifier=";
        blob += vid;
    }
    return fnv1a64_hex(blob);
}

void seal_and_stamp(RunCtx& c) {
    std::string why;
    if (!c.g.seal(&why)) {
        set_absence(c.result, RunStatus::TamperRejected,
                    EpistemicClass::TamperRejected, Uncertainty::Integrity,
                    "RED:seal-failed");
        c.result.metrics.tamper_rejections++;
    }
    c.result.graph = c.g;
    const uint64_t end = now_us(c);
    c.result.metrics.elapsed_us =
        end >= c.start_us ? end - c.start_us : 0u;
    c.result.answer.reason = c.result.reason;
    c.result.trace_digest = compute_trace_digest(c);
}

ReasoningResult early_failure(const ReasonerRequest& req, RunStatus status,
                              EpistemicClass ep, Uncertainty unc,
                              const std::string& reason,
                              uint32_t tamper_rejections) {
    RunCtx c(req);
    c.result.mode = req.mode;
    set_absence(c.result, status, ep, unc, reason);
    c.result.graph = req.graph;
    c.result.metrics.tamper_rejections = tamper_rejections;
    trace_event(c, "fail:" + reason);
    c.result.trace_digest = compute_trace_digest(c);
    return c.result;
}

// -----------------------------------------------------------------------------
// Additive R271: non-deductive mode routing helpers
// -----------------------------------------------------------------------------

bool mode_enum_valid(ReasoningMode mode) {
    switch (mode) {
    case ReasoningMode::Deduction:
    case ReasoningMode::Abduction:
    case ReasoningMode::Counterfactual:
    case ReasoningMode::Analogy:
    case ReasoningMode::Defeasible:
    case ReasoningMode::Temporal:
        return true;
    }
    return false;
}

std::string cj_escape(const std::string& s) {
    static const char* kHex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20u) {
                out += "\\u00";
                out.push_back(kHex[(c >> 4) & 0x0Fu]);
                out.push_back(kHex[c & 0x0Fu]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

std::string canonical_certificate_json(const reason_modes::Certificate& cert) {
    std::string out = "{";
    bool first = true;
    auto field = [&](const char* key, const std::string& value) {
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += cj_escape(key);
        out.push_back(':');
        out += value;
    };
    field("mode", cj_escape(cert.mode));
    field("scope", cj_escape(cert.scope));
    field("claim", cj_escape(cert.claim));
    {
        std::string arr = "[";
        for (size_t i = 0; i < cert.steps.size(); ++i) {
            if (i > 0u) {
                arr.push_back(',');
            }
            arr += cj_escape(cert.steps[i]);
        }
        arr.push_back(']');
        field("steps", arr);
    }
    {
        std::string arr = "[";
        for (size_t i = 0; i < cert.witnesses.size(); ++i) {
            if (i > 0u) {
                arr.push_back(',');
            }
            const reason_modes::Witness& w = cert.witnesses[i];
            arr += "{";
            arr += "\"kind\":" + cj_escape(w.kind);
            arr += ",\"key\":" + cj_escape(w.key);
            arr += ",\"value\":" + cj_escape(w.value);
            arr += ",\"note\":" + cj_escape(w.note);
            arr += "}";
        }
        arr.push_back(']');
        field("witnesses", arr);
    }
    field("finite_domain_only", cert.finite_domain_only ? "true" : "false");
    field("unbounded_claim", cert.unbounded_claim ? "true" : "false");
    out.push_back('}');
    return out;
}

std::string certificate_digest_sha(const reason_modes::Certificate& cert) {
    return reason_modes::sha256_hex(canonical_certificate_json(cert));
}

std::string mode_status_typed_reason(ReasoningMode mode,
                                     reason_modes::Status status) {
    if (status == reason_modes::Status::Ok) {
        return std::string("OK:") + reasoning_mode_name(mode);
    }
    if (status == reason_modes::Status::InvalidArgument) {
        return std::string("NODATA:invalid-request:") +
               reasoning_mode_name(mode);
    }
    return reason_modes::status_reason(status);
}

RunStatus map_mode_run_status(reason_modes::Status status) {
    switch (status) {
    case reason_modes::Status::Ok:
        return RunStatus::Ok;
    case reason_modes::Status::InvalidArgument:
        return RunStatus::InvalidArgument;
    case reason_modes::Status::Underdetermined:
    case reason_modes::Status::NoExplanation:
    case reason_modes::Status::InsufficientEvidence:
    case reason_modes::Status::Unidentifiable:
        return RunStatus::NoData;
    case reason_modes::Status::Inconsistent:
    case reason_modes::Status::Conflict:
        return RunStatus::Contradiction;
    case reason_modes::Status::Tampered:
        return RunStatus::TamperRejected;
    case reason_modes::Status::BudgetExhausted:
        return RunStatus::BudgetExhausted;
    }
    return RunStatus::InvalidArgument;
}

EpistemicClass mode_success_epistemic(ReasoningMode mode) {
    switch (mode) {
    case ReasoningMode::Abduction:
        return EpistemicClass::HypothesisVerified;
    case ReasoningMode::Counterfactual:
        return EpistemicClass::CounterfactualEvaluated;
    case ReasoningMode::Analogy:
        return EpistemicClass::AnalogyMapped;
    case ReasoningMode::Defeasible:
        return EpistemicClass::DefeasibleConcluded;
    case ReasoningMode::Temporal:
        return EpistemicClass::TemporalEvaluated;
    case ReasoningMode::Deduction:
        break;
    }
    return EpistemicClass::NoData;
}

Uncertainty mode_success_uncertainty(ReasoningMode mode) {
    return mode == ReasoningMode::Abduction ? Uncertainty::Abduced
                                            : Uncertainty::None;
}

std::string witness_text(const reason_modes::Witness& w) {
    if (w.kind.empty() && w.key.empty() && w.value.empty() && w.note.empty()) {
        return "witness";
    }
    std::string text = w.kind + ":" + w.key + "=" + w.value;
    if (!w.note.empty()) {
        text += " [" + w.note + "]";
    }
    return text;
}

struct ModeEnvelope {
    reason_modes::Status status = reason_modes::Status::InvalidArgument;
    reason_modes::Certificate certificate;
    reason_modes::Receipt receipt;
    reason_modes::Control control;
    std::string input_sha256;
    std::vector<reason_modes::Witness> witnesses;
    std::vector<std::string> notes;
    std::vector<std::string> citations;
    bool engine_valid = false;
};

std::vector<std::string> mode_citations(const ModeEnvelope& env) {
    std::vector<std::string> out = env.citations;
    add_unique_string(out, "receipt:sha256:" + env.receipt.sha256);
    return out;
}

std::vector<std::string> mode_proof(const ModeEnvelope& env,
                                    ReasoningMode mode) {
    std::vector<std::string> out;
    const std::string mname = reasoning_mode_name(mode);
    out.push_back("mode:" + mname +
                  ":status=" + reason_modes::status_reason(env.status));
    if (!env.certificate.scope.empty()) {
        out.push_back("scope:" + env.certificate.scope);
    }
    for (const std::string& step : env.certificate.steps) {
        out.push_back(step);
    }
    for (const reason_modes::Witness& w : env.witnesses) {
        out.push_back("witness:" + witness_text(w));
    }
    for (const std::string& note : env.notes) {
        out.push_back("note:" + note);
    }
    return out;
}

uint32_t map_mode_graph(RunCtx& c, const ModeEnvelope& env,
                        NodeStatus goal_status, bool link_supports,
                        bool link_contradicts) {
    const std::string mname = reasoning_mode_name(c.req.mode);
    const std::string source = "reason_modes:" + mname;
    std::string goal_text = c.req.goal_claim;
    if (goal_text.empty()) {
        if (!env.certificate.claim.empty()) {
            goal_text = env.certificate.claim;
        } else {
            goal_text = "mode:" + mname;
        }
    }
    uint32_t goal_id = kInvalidNode;
    const Node* existing = c.g.find_node(NodeKind::Claim, goal_text);
    if (existing != nullptr) {
        goal_id = existing->id;
    } else {
        goal_id = c.g.add_node(NodeKind::Claim, goal_text, source,
                              "mode:" + mname + ":goal");
    }
    Node* goal = c.g.mutable_node(goal_id);
    if (goal != nullptr) {
        goal->status = goal_status;
    }

    const bool have_edge = link_supports || link_contradicts;
    const EdgeKind edge_kind =
        link_contradicts ? EdgeKind::Contradicts : EdgeKind::Supports;
    for (size_t i = 0; i < env.witnesses.size(); ++i) {
        const reason_modes::Witness& w = env.witnesses[i];
        const std::string anchor = "witness:" + mname + ":" + w.kind + ":" +
                                   w.key + "#" + std::to_string(i);
        const uint32_t ev_id = c.g.add_node(NodeKind::Evidence, witness_text(w),
                                            source, anchor);
        if (have_edge) {
            c.g.add_edge(ev_id, goal_id, edge_kind, source, anchor);
        }
    }
    const std::string cert_text =
        env.certificate.claim.empty() ? ("certificate:" + mname)
                                      : env.certificate.claim;
    const std::string receipt_anchor =
        "receipt:sha256:" + env.receipt.sha256;
    const uint32_t rid = c.g.add_node(NodeKind::Evidence, cert_text, source,
                                      receipt_anchor);
    if (have_edge) {
        c.g.add_edge(rid, goal_id, edge_kind, source, receipt_anchor);
    }
    return goal_id;
}

bool validate_rules(const std::vector<InferenceRule>& rules,
                    std::string* detail) {
    for (size_t i = 0; i < rules.size(); ++i) {
        const InferenceRule& r = rules[i];
        if (r.id.empty()) {
            *detail = "rule-id-empty";
            return false;
        }
        if (r.conclusion.empty() || r.source.empty() || r.anchor.empty()) {
            *detail = "rule-field-empty";
            return false;
        }
        if (r.premises.empty() || r.premises.size() > kMaxRulePremises) {
            *detail = "rule-premise-count";
            return false;
        }
        for (size_t j = 0; j < r.premises.size(); ++j) {
            if (r.premises[j].empty()) {
                *detail = "rule-premise-empty";
                return false;
            }
            for (size_t k = j + 1; k < r.premises.size(); ++k) {
                if (r.premises[j] == r.premises[k]) {
                    *detail = "rule-premise-duplicate";
                    return false;
                }
            }
        }
        for (size_t j = 0; j < i; ++j) {
            if (rules[j].id == r.id) {
                *detail = "rule-id-duplicate";
                return false;
            }
        }
    }
    return true;
}

ReasoningResult run_mode_reasoner(const ReasonerRequest& req) {
    if (!mode_enum_valid(req.mode)) {
        ReasoningResult r =
            early_failure(req, RunStatus::InvalidArgument,
                          EpistemicClass::Invalid, Uncertainty::Invalid,
                          "NODATA:unsupported-mode", 0);
        r.mode = req.mode;
        return r;
    }
    if (req.budget.max_steps < 1u || req.budget.max_tokens < 1u ||
        req.budget.max_elapsed_us < 1u) {
        return early_failure(req, RunStatus::InvalidArgument,
                             EpistemicClass::Invalid, Uncertainty::Invalid,
                             "NODATA:invalid-request:invalid-budget", 0);
    }
    if (req.graph.sealed) {
        std::string why;
        if (!req.graph.verify_integrity(&why)) {
            return early_failure(req, RunStatus::TamperRejected,
                                 EpistemicClass::TamperRejected,
                                 Uncertainty::Integrity, "RED:tamper-graph", 1);
        }
    } else if (!req.graph.nodes.empty() || !req.graph.edges.empty()) {
        return early_failure(req, RunStatus::InvalidArgument,
                             EpistemicClass::Invalid, Uncertainty::Invalid,
                             "NODATA:invalid-request:graph-not-sealed", 0);
    }

    RunCtx c(req);
    c.result.mode = req.mode;
    c.result.mode_status = reason_modes::Status::InvalidArgument;
    c.result.graph = req.graph;
    c.start_us = now_us(c);
    const std::string mname = reasoning_mode_name(req.mode);
    trace_event(c, "start:mode=" + mname + ":goal=" + req.goal_claim);
    c.result.metrics.steps = 1u;

    ModeEnvelope env;
    switch (req.mode) {
    case ReasoningMode::Abduction: {
        const reason_modes::AbductionResult mr =
            reason_modes::abduce(req.abduction, req.abduction_config);
        env.status = mr.status;
        env.certificate = mr.certificate;
        env.receipt = mr.receipt;
        env.control = mr.control;
        env.input_sha256 = mr.input_sha256;
        env.witnesses = mr.certificate.witnesses;
        env.notes = mr.notes;
        env.engine_valid =
            reason_modes::verify_abduction_result(mr) &&
            reason_modes::verify_receipt(mr.receipt);
        if (mr.status != reason_modes::Status::Tampered &&
            mr.status != reason_modes::Status::InvalidArgument) {
            for (const auto& obs : req.abduction.observations) {
                add_unique_string(env.citations, obs.provenance.anchor);
            }
            for (const auto& ex : mr.explanations) {
                for (const auto& p : ex.assumption_provenance) {
                    add_unique_string(env.citations, p.anchor);
                }
                for (const auto& p : ex.fired_rule_provenance) {
                    add_unique_string(env.citations, p.anchor);
                }
            }
        }
        break;
    }
    case ReasoningMode::Counterfactual: {
        const reason_modes::CounterfactualResult mr =
            reason_modes::evaluate_counterfactual(
                req.causal_model, req.interventions,
                req.counterfactual_config);
        env.status = mr.status;
        env.certificate = mr.certificate;
        env.receipt = mr.receipt;
        env.control = mr.control;
        env.input_sha256 = mr.input_sha256;
        env.witnesses = mr.certificate.witnesses;
        env.notes = mr.notes;
        env.engine_valid =
            reason_modes::verify_counterfactual_result(mr) &&
            reason_modes::verify_receipt(mr.receipt);
        if (mr.status != reason_modes::Status::Tampered &&
            mr.status != reason_modes::Status::InvalidArgument) {
            for (const auto& n : req.causal_model.nodes) {
                add_unique_string(env.citations, n.provenance.anchor);
            }
            for (const auto& m : req.causal_model.mechanisms) {
                add_unique_string(env.citations, m.provenance.anchor);
            }
            for (const auto& iv : req.interventions) {
                add_unique_string(env.citations, iv.provenance.anchor);
            }
            for (const auto& v : mr.values) {
                add_unique_string(env.citations, v.provenance.anchor);
            }
        }
        break;
    }
    case ReasoningMode::Analogy: {
        const reason_modes::AnalogyResult mr = reason_modes::evaluate_analogy(
            req.analogy_source, req.analogy_target, req.analogy_config);
        env.status = mr.status;
        env.certificate = mr.certificate;
        env.receipt = mr.receipt;
        env.control = mr.control;
        env.input_sha256 = mr.input_sha256;
        env.witnesses = mr.certificate.witnesses;
        env.notes = mr.notes;
        env.engine_valid = reason_modes::verify_analogy_result(mr) &&
                           reason_modes::verify_receipt(mr.receipt);
        if (mr.status != reason_modes::Status::Tampered &&
            mr.status != reason_modes::Status::InvalidArgument) {
            for (const auto& n : req.analogy_source.nodes) {
                add_unique_string(env.citations, n.provenance.anchor);
            }
            for (const auto& e : req.analogy_source.edges) {
                add_unique_string(env.citations, e.provenance.anchor);
            }
            for (const auto& n : req.analogy_target.nodes) {
                add_unique_string(env.citations, n.provenance.anchor);
            }
            for (const auto& e : req.analogy_target.edges) {
                add_unique_string(env.citations, e.provenance.anchor);
            }
        }
        break;
    }
    case ReasoningMode::Defeasible: {
        const reason_modes::DefeasibleResult mr =
            reason_modes::evaluate_defeasible(req.defeasible,
                                              req.defeasible_config);
        env.status = mr.status;
        env.certificate = mr.certificate;
        env.receipt = mr.receipt;
        env.control = mr.control;
        env.input_sha256 = mr.input_sha256;
        env.witnesses = mr.certificate.witnesses;
        env.notes = mr.notes;
        env.engine_valid =
            reason_modes::verify_defeasible_result(mr) &&
            reason_modes::verify_receipt(mr.receipt);
        if (mr.status != reason_modes::Status::Tampered &&
            mr.status != reason_modes::Status::InvalidArgument) {
            for (const auto& concl : mr.accepted) {
                for (const auto& p : concl.support_provenance) {
                    add_unique_string(env.citations, p.anchor);
                }
            }
            for (const auto& rule : req.defeasible.rules) {
                for (const auto& sid : mr.suppressed_rules) {
                    if (sid == rule.id) {
                        add_unique_string(env.citations,
                                          rule.provenance.anchor);
                    }
                }
            }
            if (mr.status == reason_modes::Status::Conflict ||
                mr.status == reason_modes::Status::BudgetExhausted) {
                for (const auto& f : req.defeasible.facts) {
                    add_unique_string(env.citations, f.provenance.anchor);
                }
                for (const auto& r : req.defeasible.rules) {
                    add_unique_string(env.citations, r.provenance.anchor);
                }
            }
        }
        break;
    }
    case ReasoningMode::Temporal: {
        const reason_modes::TemporalResult mr = reason_modes::evaluate_temporal(
            req.temporal, req.temporal_config);
        env.status = mr.status;
        env.certificate = mr.certificate;
        env.receipt = mr.receipt;
        env.control = mr.control;
        env.input_sha256 = mr.input_sha256;
        env.witnesses = mr.certificate.witnesses;
        env.notes = mr.notes;
        env.engine_valid = reason_modes::verify_temporal_result(mr) &&
                           reason_modes::verify_receipt(mr.receipt);
        if (mr.status != reason_modes::Status::Tampered &&
            mr.status != reason_modes::Status::InvalidArgument) {
            for (const auto& snap : mr.snapshots) {
                for (const auto& concl : snap.accepted) {
                    for (const auto& p : concl.support_provenance) {
                        add_unique_string(env.citations, p.anchor);
                    }
                }
            }
            if (env.citations.empty()) {
                for (const auto& cl : req.temporal.claims) {
                    add_unique_string(env.citations, cl.provenance.anchor);
                }
                for (const auto& ev : req.temporal.events) {
                    add_unique_string(env.citations, ev.provenance.anchor);
                }
            }
        }
        break;
    }
    case ReasoningMode::Deduction:
        break;
    }

    c.result.mode_status = env.status;
    c.result.certificate = env.certificate;
    c.result.receipt = env.receipt;
    c.result.witnesses = env.witnesses;
    c.result.control = env.control;
    c.result.input_sha256 = env.input_sha256;
    c.result.certificate_digest = certificate_digest_sha(env.certificate);
    c.result.metrics.evidence_spans =
        static_cast<uint32_t>(env.witnesses.size());
    trace_event(c, "mode:" + mname +
                       ":status=" +
                       reason_modes::status_reason(env.status));

    if (!env.engine_valid || !reason_modes::verify_receipt(env.receipt)) {
        set_absence(c.result, RunStatus::TamperRejected,
                    EpistemicClass::TamperRejected, Uncertainty::Integrity,
                    "RED:tamper-receipt");
        c.result.metrics.tamper_rejections++;
        (void)map_mode_graph(c, env, NodeStatus::NoData, false, false);
        c.result.answer.root_claim_id = kInvalidNode;
        seal_and_stamp(c);
        return c.result;
    }

    if (env.status != reason_modes::Status::Ok) {
        const RunStatus rs = map_mode_run_status(env.status);
        const std::string reason = mode_status_typed_reason(req.mode, env.status);
        EpistemicClass ep = EpistemicClass::NoData;
        Uncertainty unc = Uncertainty::NoData;
        NodeStatus gs = NodeStatus::NoData;
        bool contra = false;
        if (env.status == reason_modes::Status::Tampered) {
            ep = EpistemicClass::TamperRejected;
            unc = Uncertainty::Integrity;
            c.result.metrics.tamper_rejections++;
        } else if (env.status == reason_modes::Status::Inconsistent ||
                   env.status == reason_modes::Status::Conflict) {
            ep = EpistemicClass::Contradicted;
            unc = Uncertainty::Contradiction;
            gs = NodeStatus::Contradicted;
            contra = true;
        } else if (env.status == reason_modes::Status::BudgetExhausted) {
            ep = EpistemicClass::BudgetExhausted;
            unc = Uncertainty::Budget;
        } else if (env.status == reason_modes::Status::InvalidArgument) {
            ep = EpistemicClass::Invalid;
            unc = Uncertainty::Invalid;
        }
        set_absence(c.result, rs, ep, unc, reason);
        c.result.answer.citations = mode_citations(env);
        c.result.answer.proof_steps = mode_proof(env, req.mode);
        const uint32_t gid =
            map_mode_graph(c, env, gs, false, contra);
        c.result.answer.root_claim_id = gid;
        seal_and_stamp(c);
        return c.result;
    }

    auto fail_after_ok = [&](RunStatus rs, EpistemicClass ep,
                             Uncertainty unc,
                             const std::string& reason) -> ReasoningResult {
        set_absence(c.result, rs, ep, unc, reason);
        c.result.answer.citations = mode_citations(env);
        c.result.answer.proof_steps = mode_proof(env, req.mode);
        const uint32_t gid =
            map_mode_graph(c, env, NodeStatus::NoData, false, false);
        c.result.answer.root_claim_id = gid;
        seal_and_stamp(c);
        return c.result;
    };

    if (!check_time_budget(c)) {
        return fail_after_ok(RunStatus::BudgetExhausted,
                             EpistemicClass::BudgetExhausted,
                             Uncertainty::Budget, c.fail_reason);
    }

    const std::string statement =
        env.certificate.claim.empty() ? ("mode-result:" + mname)
                                      : env.certificate.claim;
    const std::vector<std::string> citations = mode_citations(env);
    const std::vector<std::string> proof = mode_proof(env, req.mode);

    for (const reason_modes::Witness& w : env.witnesses) {
        if (!charge_tokens(c, witness_text(w))) {
            return fail_after_ok(RunStatus::BudgetExhausted,
                                 EpistemicClass::BudgetExhausted,
                                 Uncertainty::Budget, c.fail_reason);
        }
    }

    bool judge_approved = false;
    bool gate_failed = false;
    std::string gate_reason;
    if (req.require_independent_judge) {
        if (req.callbacks.judge == nullptr) {
            gate_failed = true;
            gate_reason = "NODATA:independent-judge-unavailable";
        } else {
            JudgeRequest jr;
            jr.producer_id = kProducerId;
            jr.question = req.question.empty()
                              ? (std::string("mode:") + mname)
                              : req.question;
            jr.claim = statement;
            jr.candidate_class = mode_success_epistemic(req.mode);
            jr.citations = citations;
            jr.proof_steps = proof;
            jr.verifier_ids.clear();
            c.result.metrics.judge_calls++;
            JudgeResponse jresp =
                req.callbacks.judge(req.callbacks.judge_ctx, jr);
            trace_event(c, "judge:" + jresp.judge_id + ":" +
                               judge_verdict_name(jresp.verdict) + ":" +
                               statement);
            if (jresp.judge_id.empty()) {
                gate_failed = true;
                gate_reason = "NODATA:judge-id-missing";
            } else if (jresp.judge_id == kProducerId ||
                       jresp.judge_id ==
                           std::string(reason_modes::kReasonModesProducer)) {
                gate_failed = true;
                gate_reason = "NODATA:judge-not-independent";
            } else if (jresp.verdict == JudgeVerdict::Approved) {
                judge_approved = true;
            } else if (jresp.verdict == JudgeVerdict::Rejected) {
                gate_failed = true;
                gate_reason = "NODATA:independent-judge-rejected";
            } else {
                gate_failed = true;
                gate_reason = "NODATA:independent-judge-unknown";
            }
        }
    }
    if (gate_failed) {
        return fail_after_ok(RunStatus::GateRejected,
                             EpistemicClass::GateRejected, Uncertainty::Gate,
                             gate_reason);
    }

    std::string rendered = statement + " [mode: " + mname +
                           ", receipt: " + env.receipt.sha256 +
                           ", citations: ";
    for (size_t i = 0; i < citations.size(); ++i) {
        if (i > 0u) {
            rendered += ", ";
        }
        rendered += citations[i];
    }
    rendered += "]";
    if (!charge_tokens(c, rendered)) {
        return fail_after_ok(RunStatus::BudgetExhausted,
                             EpistemicClass::BudgetExhausted,
                             Uncertainty::Budget, c.fail_reason);
    }

    const uint32_t gid =
        map_mode_graph(c, env, NodeStatus::Supported, true, false);
    Answer& answer = c.result.answer;
    answer = Answer{};
    answer.epistemic = mode_success_epistemic(req.mode);
    answer.uncertainty = mode_success_uncertainty(req.mode);
    answer.verified = true;
    answer.judge_approved = judge_approved;
    answer.statement = statement;
    answer.text = rendered;
    answer.reason = mode_status_typed_reason(req.mode, env.status);
    answer.root_claim_id = gid;
    answer.citations = citations;
    answer.proof_steps = proof;
    answer.verifier_ids.clear();
    c.result.status = RunStatus::Ok;
    c.result.reason = answer.reason;
    seal_and_stamp(c);
    return c.result;
}

} // namespace

// -----------------------------------------------------------------------------
// Public name / utility functions
// -----------------------------------------------------------------------------

const char* node_kind_name(NodeKind kind) {
    switch (kind) {
    case NodeKind::Claim:
        return "claim";
    case NodeKind::Evidence:
        return "evidence";
    case NodeKind::Hypothesis:
        return "hypothesis";
    }
    return "unknown";
}

const char* edge_kind_name(EdgeKind kind) {
    switch (kind) {
    case EdgeKind::Supports:
        return "supports";
    case EdgeKind::Contradicts:
        return "contradicts";
    case EdgeKind::DerivedFrom:
        return "derived-from";
    }
    return "unknown";
}

const char* node_status_name(NodeStatus status) {
    switch (status) {
    case NodeStatus::Pending:
        return "pending";
    case NodeStatus::Supported:
        return "supported";
    case NodeStatus::Contradicted:
        return "contradicted";
    case NodeStatus::NoData:
        return "nodata";
    }
    return "unknown";
}

const char* evidence_kind_name(EvidenceKind kind) {
    switch (kind) {
    case EvidenceKind::Local:
        return "local";
    case EvidenceKind::Web:
        return "web";
    }
    return "unknown";
}

const char* truth_verdict_name(TruthVerdict verdict) {
    switch (verdict) {
    case TruthVerdict::Unknown:
        return "unknown";
    case TruthVerdict::Supported:
        return "supported";
    case TruthVerdict::Contradicted:
        return "contradicted";
    }
    return "unknown";
}

const char* judge_verdict_name(JudgeVerdict verdict) {
    switch (verdict) {
    case JudgeVerdict::Unknown:
        return "unknown";
    case JudgeVerdict::Approved:
        return "approved";
    case JudgeVerdict::Rejected:
        return "rejected";
    }
    return "unknown";
}

const char* run_status_name(RunStatus status) {
    switch (status) {
    case RunStatus::Ok:
        return "ok";
    case RunStatus::NoData:
        return "nodata";
    case RunStatus::Contradiction:
        return "contradiction";
    case RunStatus::BudgetExhausted:
        return "budget-exhausted";
    case RunStatus::TamperRejected:
        return "tamper-rejected";
    case RunStatus::InvalidArgument:
        return "invalid-argument";
    case RunStatus::GateRejected:
        return "gate-rejected";
    }
    return "unknown";
}

const char* epistemic_class_name(EpistemicClass cls) {
    switch (cls) {
    case EpistemicClass::Verified:
        return "verified";
    case EpistemicClass::HypothesisVerified:
        return "hypothesis-verified";
    case EpistemicClass::NoData:
        return "nodata";
    case EpistemicClass::Contradicted:
        return "contradicted";
    case EpistemicClass::BudgetExhausted:
        return "budget-exhausted";
    case EpistemicClass::TamperRejected:
        return "tamper-rejected";
    case EpistemicClass::GateRejected:
        return "gate-rejected";
    case EpistemicClass::Invalid:
        return "invalid";
    case EpistemicClass::CounterfactualEvaluated:
        return "counterfactual-evaluated";
    case EpistemicClass::AnalogyMapped:
        return "analogy-mapped";
    case EpistemicClass::DefeasibleConcluded:
        return "defeasible-concluded";
    case EpistemicClass::TemporalEvaluated:
        return "temporal-evaluated";
    }
    return "unknown";
}

const char* uncertainty_name(Uncertainty uncertainty) {
    switch (uncertainty) {
    case Uncertainty::None:
        return "none";
    case Uncertainty::Abduced:
        return "abduced";
    case Uncertainty::NoData:
        return "nodata";
    case Uncertainty::Contradiction:
        return "contradiction";
    case Uncertainty::Budget:
        return "budget";
    case Uncertainty::Integrity:
        return "integrity";
    case Uncertainty::Gate:
        return "gate";
    case Uncertainty::Invalid:
        return "invalid";
    }
    return "unknown";
}

const char* reasoning_mode_name(ReasoningMode mode) {
    switch (mode) {
    case ReasoningMode::Deduction:
        return "deduction";
    case ReasoningMode::Abduction:
        return "abduction";
    case ReasoningMode::Counterfactual:
        return "counterfactual";
    case ReasoningMode::Analogy:
        return "analogy";
    case ReasoningMode::Defeasible:
        return "defeasible";
    case ReasoningMode::Temporal:
        return "temporal";
    }
    return "unknown";
}

const char* reasoner_version() { return "native_reasoner/1"; }

uint64_t fnv1a64(const std::string& data) {
    return fnv_update(kFnvOffset, data.data(), data.size());
}

std::string fnv1a64_hex(const std::string& data) {
    static const char* kHex = "0123456789abcdef";
    const uint64_t h = fnv1a64(data);
    std::string out;
    out.reserve(16);
    for (int shift = 60; shift >= 0; shift -= 4) {
        out.push_back(kHex[(h >> shift) & 0xFu]);
    }
    return out;
}

uint32_t estimate_tokens(const std::string& text) {
    uint32_t count = 0;
    bool in_word = false;
    for (char c : text) {
        if (is_ascii_alnum(c)) {
            if (!in_word) {
                count++;
                in_word = true;
            }
        } else if (is_ascii_space(c)) {
            in_word = false;
        } else {
            count++;
            in_word = false;
        }
    }
    return count;
}

// -----------------------------------------------------------------------------
// ReasonGraph
// -----------------------------------------------------------------------------

uint32_t ReasonGraph::add_node(NodeKind kind, const std::string& text,
                               const std::string& source,
                               const std::string& anchor) {
    Node n;
    n.id = static_cast<uint32_t>(nodes.size());
    n.kind = kind;
    n.text = text;
    n.source = source;
    n.anchor = anchor;
    n.status = NodeStatus::Pending;
    n.digest = 0;
    nodes.push_back(n);
    sealed = false;
    seal_digest = 0;
    return nodes.back().id;
}

uint32_t ReasonGraph::add_edge(uint32_t from, uint32_t to, EdgeKind kind,
                               const std::string& source,
                               const std::string& anchor) {
    if (from >= nodes.size() || to >= nodes.size()) {
        return kInvalidNode;
    }
    Edge e;
    e.id = static_cast<uint32_t>(edges.size());
    e.from = from;
    e.to = to;
    e.kind = kind;
    e.source = source;
    e.anchor = anchor;
    e.digest = 0;
    edges.push_back(e);
    sealed = false;
    seal_digest = 0;
    return edges.back().id;
}

Node* ReasonGraph::mutable_node(uint32_t id) {
    if (id >= nodes.size()) {
        return nullptr;
    }
    return &nodes[id];
}

const Node* ReasonGraph::node(uint32_t id) const {
    if (id >= nodes.size()) {
        return nullptr;
    }
    return &nodes[id];
}

const Node* ReasonGraph::find_node(NodeKind kind, const std::string& text) const {
    for (const Node& n : nodes) {
        if (n.kind == kind && n.text == text) {
            return &n;
        }
    }
    return nullptr;
}

uint64_t ReasonGraph::recompute_digest() const {
    uint64_t h = kFnvOffset;
    hash_u64(h, static_cast<uint64_t>(nodes.size()));
    for (const Node& n : nodes) {
        hash_u64(h, node_digest_value(n));
    }
    hash_u64(h, static_cast<uint64_t>(edges.size()));
    for (const Edge& e : edges) {
        hash_u64(h, edge_digest_value(e));
    }
    return h;
}

bool ReasonGraph::seal(std::string* why) {
    for (size_t i = 0; i < edges.size(); ++i) {
        Edge& e = edges[i];
        if (e.from >= nodes.size() || e.to >= nodes.size()) {
            if (why != nullptr) {
                *why = "invalid-edge";
            }
            return false;
        }
        e.id = static_cast<uint32_t>(i);
        e.digest = edge_digest_value(e);
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        Node& n = nodes[i];
        n.id = static_cast<uint32_t>(i);
        n.digest = node_digest_value(n);
    }
    // Recompute after ids/digests were normalized.
    for (size_t i = 0; i < edges.size(); ++i) {
        edges[i].digest = edge_digest_value(edges[i]);
    }
    seal_digest = recompute_digest();
    sealed = true;
    return true;
}

bool ReasonGraph::verify_integrity(std::string* why) const {
    if (!sealed) {
        if (why != nullptr) {
            *why = "graph-not-sealed";
        }
        return false;
    }
    for (size_t i = 0; i < edges.size(); ++i) {
        const Edge& e = edges[i];
        if (e.from >= nodes.size() || e.to >= nodes.size()) {
            if (why != nullptr) {
                *why = "invalid-edge";
            }
            return false;
        }
        if (e.id != static_cast<uint32_t>(i) ||
            e.digest != edge_digest_value(e)) {
            if (why != nullptr) {
                *why = "edge-digest-mismatch";
            }
            return false;
        }
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        const Node& n = nodes[i];
        if (n.id != static_cast<uint32_t>(i) ||
            n.digest != node_digest_value(n)) {
            if (why != nullptr) {
                *why = "node-digest-mismatch";
            }
            return false;
        }
    }
    if (seal_digest != recompute_digest()) {
        if (why != nullptr) {
            *why = "seal-digest-mismatch";
        }
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Engine entry point
// -----------------------------------------------------------------------------

ReasoningResult run_reasoner(const ReasonerRequest& req) {
    if (req.mode != ReasoningMode::Deduction) {
        return run_mode_reasoner(req);
    }
    if (req.goal_claim.empty()) {
        return early_failure(req, RunStatus::InvalidArgument,
                             EpistemicClass::Invalid, Uncertainty::Invalid,
                             "NODATA:invalid-request:empty-goal", 0);
    }
    if (req.budget.max_steps < 1u || req.budget.max_tokens < 1u ||
        req.budget.max_elapsed_us < 1u) {
        return early_failure(req, RunStatus::InvalidArgument,
                             EpistemicClass::Invalid, Uncertainty::Invalid,
                             "NODATA:invalid-request:invalid-budget", 0);
    }
    if (!req.graph.sealed) {
        return early_failure(req, RunStatus::InvalidArgument,
                             EpistemicClass::Invalid, Uncertainty::Invalid,
                             "NODATA:invalid-request:graph-not-sealed", 0);
    }
    {
        std::string why;
        if (!req.graph.verify_integrity(&why)) {
            return early_failure(req, RunStatus::TamperRejected,
                                 EpistemicClass::TamperRejected,
                                 Uncertainty::Integrity, "RED:tamper-graph", 1);
        }
    }
    if (req.callbacks.verify == nullptr) {
        return early_failure(req, RunStatus::InvalidArgument,
                             EpistemicClass::Invalid, Uncertainty::Invalid,
                             "NODATA:invalid-request:verifier-missing", 0);
    }
    {
        std::string detail;
        if (!validate_rules(req.rules, &detail)) {
            return early_failure(req, RunStatus::InvalidArgument,
                                 EpistemicClass::Invalid, Uncertainty::Invalid,
                                 "NODATA:invalid-request:" + detail, 0);
        }
    }

    RunCtx c(req);
    c.result.graph = req.graph;
    c.start_us = now_us(c);

    const uint64_t input_seal = c.g.seal_digest;
    c.g.sealed = false;
    c.g.seal_digest = 0;
    c.work.assign(c.g.nodes.size(), Work{});
    for (Node& n : c.g.nodes) {
        if (n.kind != NodeKind::Evidence) {
            n.status = NodeStatus::Pending;
        }
        n.digest = 0;
    }
    for (Edge& e : c.g.edges) {
        e.digest = 0;
    }
    c.rule_expanded.assign(req.rules.size(), false);
    trace_event(c, "start:goal=" + req.goal_claim);
    trace_event(c, "input-seal:" + fnv1a64_hex(std::to_string(input_seal)));

    const uint32_t goal_id =
        ensure_claim(c, req.goal_claim, "request:goal", "goal:0");
    trace_event(c, "goal-node:" + std::to_string(goal_id));

    while (true) {
        const Node* goal = c.g.node(goal_id);
        if (goal == nullptr) {
            break;
        }
        if (goal->status == NodeStatus::Supported ||
            goal->status == NodeStatus::Contradicted) {
            break;
        }
        Action act;
        if (!find_action(c, goal_id, &act)) {
            break;
        }
        if (c.result.metrics.steps >= req.budget.max_steps) {
            fail_budget(c, "NODATA:budget-steps");
            break;
        }
        if (!check_time_budget(c)) {
            break;
        }
        c.result.metrics.steps++;
        execute_action(c, act);
        if (c.budget_failed || c.tamper_failed) {
            break;
        }
    }

    if (c.tamper_failed) {
        set_absence(c.result, RunStatus::TamperRejected,
                    EpistemicClass::TamperRejected, Uncertainty::Integrity,
                    c.fail_reason);
        seal_and_stamp(c);
        return c.result;
    }
    if (c.budget_failed) {
        set_absence(c.result, RunStatus::BudgetExhausted,
                    EpistemicClass::BudgetExhausted, Uncertainty::Budget,
                    c.fail_reason);
        seal_and_stamp(c);
        return c.result;
    }

    const Node* goal = c.g.node(goal_id);
    uint32_t candidate_id = kInvalidNode;
    EpistemicClass candidate_class = EpistemicClass::NoData;

    if (goal != nullptr && goal->status == NodeStatus::Supported) {
        candidate_id = goal_id;
        candidate_class = EpistemicClass::Verified;
    } else if (goal != nullptr && goal->status == NodeStatus::Contradicted) {
        std::vector<std::string> cites;
        std::vector<std::string> proof;
        std::vector<std::string> vids;
        std::vector<bool> visited(c.g.nodes.size(), false);
        collect_contradiction(c, goal_id, visited, cites, proof, vids);
        set_absence(c.result, RunStatus::Contradiction,
                    EpistemicClass::Contradicted, Uncertainty::Contradiction,
                    "NODATA:contradiction");
        c.result.answer.citations = cites;
        c.result.answer.proof_steps = proof;
        c.result.answer.verifier_ids = vids;
        c.result.answer.root_claim_id = goal_id;
        seal_and_stamp(c);
        return c.result;
    } else {
        std::vector<uint32_t> supported_hyps;
        std::vector<uint32_t> contradicted_hyps;
        for (size_t i = 0; i < c.g.nodes.size(); ++i) {
            const Node& n = c.g.nodes[i];
            if (n.kind != NodeKind::Hypothesis) {
                continue;
            }
            if (n.status == NodeStatus::Supported) {
                supported_hyps.push_back(n.id);
            } else if (n.status == NodeStatus::Contradicted) {
                contradicted_hyps.push_back(n.id);
            }
        }
        if (supported_hyps.size() == 1u) {
            candidate_id = supported_hyps[0];
            candidate_class = EpistemicClass::HypothesisVerified;
        } else if (supported_hyps.size() > 1u) {
            set_absence(c.result, RunStatus::NoData, EpistemicClass::NoData,
                        Uncertainty::NoData, "NODATA:ambiguous-hypotheses");
            seal_and_stamp(c);
            return c.result;
        } else if (!contradicted_hyps.empty()) {
            std::vector<std::string> cites;
            std::vector<std::string> proof;
            std::vector<std::string> vids;
            std::vector<bool> visited(c.g.nodes.size(), false);
            for (uint32_t hid : contradicted_hyps) {
                collect_contradiction(c, hid, visited, cites, proof, vids);
            }
            set_absence(c.result, RunStatus::Contradiction,
                        EpistemicClass::Contradicted,
                        Uncertainty::Contradiction, "NODATA:contradiction");
            c.result.answer.citations = cites;
            c.result.answer.proof_steps = proof;
            c.result.answer.verifier_ids = vids;
            c.result.answer.root_claim_id = contradicted_hyps[0];
            seal_and_stamp(c);
            return c.result;
        } else {
            set_absence(c.result, RunStatus::NoData, EpistemicClass::NoData,
                        Uncertainty::NoData, "NODATA:insufficient-evidence");
            seal_and_stamp(c);
            return c.result;
        }
    }

    std::vector<std::string> citations;
    std::vector<std::string> proof_steps;
    std::vector<std::string> verifier_ids;
    std::vector<bool> visited(c.g.nodes.size(), false);
    collect_node_proof(c, candidate_id, visited, citations, proof_steps,
                       verifier_ids);

    const Node* candidate = c.g.node(candidate_id);
    if (candidate == nullptr || citations.empty()) {
        set_absence(c.result, RunStatus::NoData, EpistemicClass::NoData,
                    Uncertainty::NoData, "NODATA:unanchored-proof");
        seal_and_stamp(c);
        return c.result;
    }

    bool judge_approved = false;
    bool gate_failed = false;
    std::string gate_reason;
    if (req.require_independent_judge) {
        if (req.callbacks.judge == nullptr) {
            gate_failed = true;
            gate_reason = "NODATA:independent-judge-unavailable";
        } else {
            JudgeRequest jr;
            jr.producer_id = kProducerId;
            jr.question = req.question;
            jr.claim = candidate->text;
            jr.candidate_class = candidate_class;
            jr.citations = citations;
            jr.proof_steps = proof_steps;
            jr.verifier_ids = verifier_ids;
            c.result.metrics.judge_calls++;
            JudgeResponse jresp =
                req.callbacks.judge(req.callbacks.judge_ctx, jr);
            trace_event(c, "judge:" + jresp.judge_id + ":" +
                               judge_verdict_name(jresp.verdict) + ":" +
                               candidate->text);
            if (jresp.judge_id.empty()) {
                gate_failed = true;
                gate_reason = "NODATA:judge-id-missing";
            } else if (jresp.judge_id == kProducerId) {
                gate_failed = true;
                gate_reason = "NODATA:judge-not-independent";
            } else {
                bool same_as_verifier = false;
                for (const std::string& vid : verifier_ids) {
                    if (vid == jresp.judge_id) {
                        same_as_verifier = true;
                        break;
                    }
                }
                if (same_as_verifier) {
                    gate_failed = true;
                    gate_reason = "NODATA:judge-not-independent";
                } else if (jresp.verdict == JudgeVerdict::Approved) {
                    judge_approved = true;
                } else if (jresp.verdict == JudgeVerdict::Rejected) {
                    gate_failed = true;
                    gate_reason = "NODATA:independent-judge-rejected";
                } else {
                    gate_failed = true;
                    gate_reason = "NODATA:independent-judge-unknown";
                }
            }
        }
    } else {
        judge_approved = false;
    }

    if (gate_failed) {
        set_absence(c.result, RunStatus::GateRejected,
                    EpistemicClass::GateRejected, Uncertainty::Gate,
                    gate_reason);
        seal_and_stamp(c);
        return c.result;
    }

    std::string rendered = candidate->text;
    rendered += " [citations: ";
    for (size_t i = 0; i < citations.size(); ++i) {
        if (i > 0) {
            rendered += ", ";
        }
        rendered += citations[i];
    }
    rendered += "]";

    if (!charge_tokens(c, rendered)) {
        set_absence(c.result, RunStatus::BudgetExhausted,
                    EpistemicClass::BudgetExhausted, Uncertainty::Budget,
                    "NODATA:budget-tokens");
        seal_and_stamp(c);
        return c.result;
    }

    Answer& answer = c.result.answer;
    answer = Answer{};
    answer.epistemic = candidate_class;
    answer.uncertainty = (candidate_class == EpistemicClass::HypothesisVerified)
                             ? Uncertainty::Abduced
                             : Uncertainty::None;
    answer.verified = true;
    answer.judge_approved = judge_approved;
    answer.statement = candidate->text;
    answer.text = rendered;
    answer.reason = (candidate_class == EpistemicClass::HypothesisVerified)
                        ? "OK:hypothesis-verified"
                        : "OK:verified";
    answer.root_claim_id = candidate_id;
    answer.citations = citations;
    answer.proof_steps = proof_steps;
    answer.verifier_ids = verifier_ids;
    c.result.status = RunStatus::Ok;
    c.result.reason = answer.reason;
    seal_and_stamp(c);
    return c.result;
}

ReasoningResult run_abduction_reasoner(const ReasonerRequest& request) {
    ReasonerRequest copy = request;
    copy.mode = ReasoningMode::Abduction;
    return run_reasoner(copy);
}

ReasoningResult run_counterfactual_reasoner(const ReasonerRequest& request) {
    ReasonerRequest copy = request;
    copy.mode = ReasoningMode::Counterfactual;
    return run_reasoner(copy);
}

ReasoningResult run_analogy_reasoner(const ReasonerRequest& request) {
    ReasonerRequest copy = request;
    copy.mode = ReasoningMode::Analogy;
    return run_reasoner(copy);
}

ReasoningResult run_defeasible_reasoner(const ReasonerRequest& request) {
    ReasonerRequest copy = request;
    copy.mode = ReasoningMode::Defeasible;
    return run_reasoner(copy);
}

ReasoningResult run_temporal_reasoner(const ReasonerRequest& request) {
    ReasonerRequest copy = request;
    copy.mode = ReasoningMode::Temporal;
    return run_reasoner(copy);
}

bool verify_reasoning_result(const ReasoningResult& result) {
    if (!mode_enum_valid(result.mode)) {
        return false;
    }
    if (result.mode == ReasoningMode::Deduction) {
        if (result.trace_digest.size() != 16u) {
            return false;
        }
        if (result.graph.sealed) {
            std::string why;
            if (!result.graph.verify_integrity(&why)) {
                return false;
            }
            return true;
        }
        return result.status == RunStatus::InvalidArgument ||
               result.status == RunStatus::TamperRejected;
    }
    if (!reason_modes::verify_receipt(result.receipt)) {
        return false;
    }
    if (result.certificate.mode !=
        std::string(reasoning_mode_name(result.mode))) {
        return false;
    }
    if (result.certificate_digest !=
        certificate_digest_sha(result.certificate)) {
        return false;
    }
    if (result.witnesses.size() != result.certificate.witnesses.size()) {
        return false;
    }
    for (size_t i = 0; i < result.witnesses.size(); ++i) {
        const reason_modes::Witness& a = result.witnesses[i];
        const reason_modes::Witness& b = result.certificate.witnesses[i];
        if (a.kind != b.kind || a.key != b.key || a.value != b.value ||
            a.note != b.note) {
            return false;
        }
    }
    if (!result.graph.sealed) {
        return false;
    }
    {
        std::string why;
        if (!result.graph.verify_integrity(&why)) {
            return false;
        }
    }
    if (result.mode_status != reason_modes::Status::Ok) {
        if (result.status != map_mode_run_status(result.mode_status)) {
            return false;
        }
        if (result.reason !=
            mode_status_typed_reason(result.mode, result.mode_status)) {
            return false;
        }
    } else if (result.status == RunStatus::Ok) {
        if (result.reason !=
            mode_status_typed_reason(result.mode, result.mode_status)) {
            return false;
        }
    } else if (result.status != RunStatus::GateRejected &&
               result.status != RunStatus::BudgetExhausted &&
               result.status != RunStatus::TamperRejected) {
        return false;
    }
    return true;
}

} // namespace reasoner
} // namespace cyber_llama
