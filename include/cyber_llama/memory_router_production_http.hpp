#pragma once

// -----------------------------------------------------------------------------
// memory_router_production_http.hpp - HTTP/JSON adapter for the P2-MR4 opt-in
// memory-router production seam.
//
// The handler is transport-independent: it accepts a raw request body and
// returns an HTTP status + JSON body. It is wired into the shipped
// llama-server binary by tools/server/server.cpp only when
// CYBER_MEMORY_ROUTER_PRODUCTION=1 at startup; default-off behavior is zero
// route registration. The handler re-checks the same opt-in flag fail-closed.
//
// Request schema (strict, unknown keys rejected):
//   {"records":[{"id":"...","text":"...","timestamp":uint?,
//                "importance":number?,"quarantine":bool?}, ...],
//    "query":{"id":"...","seed_entity":"...","question":"...",
//             "hops":uint,"token_budget":uint,"item_budget":uint,
//             "as_of":uint?}}
//
// Response is cyber.memory_router.production_result.v1 JSON with status,
// answer, hints, provenance, receipt_sha256 and router diagnostics.
// Typed absence/failure is never converted to a false answer.
// -----------------------------------------------------------------------------

#include "cyber_llama/memory_router_production_seam.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace memory_router {
namespace http {

struct HttpResponse {
    int status = 200;
    std::string body;
};

namespace detail {

inline bool only_keys(const nlohmann::json & obj,
                      const std::vector<std::string> & allowed) {
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        bool found = false;
        for (const std::string & k : allowed) {
            if (it.key() == k) { found = true; break; }
        }
        if (!found) return false;
    }
    return true;
}

inline HttpResponse make_error_response(const SeamConfig & cfg, int http_status,
                                        const std::string & status) {
    SeamResult res;
    memory_router::detail::deny_result(res, Disposition::Denied, status);
    memory_router::detail::finalize_provenance_and_receipt(
        cfg, res, 0, 0, "", "", "", "");
    return HttpResponse{http_status, memory_router::detail::result_json(res) + "\n"};
}

inline bool parse_uint(const nlohmann::json & v, uint64_t & out) {
    if (v.is_number_unsigned()) {
        out = v.get<uint64_t>();
        return true;
    }
    if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        if (s < 0) return false;
        out = static_cast<uint64_t>(s);
        return true;
    }
    return false;
}

inline bool parse_double(const nlohmann::json & v, double & out) {
    if (!v.is_number()) return false;
    out = v.get<double>();
    return std::isfinite(out);
}

inline int http_status_for(const SeamResult & res) {
    if (res.disposition == Disposition::Disabled) return 404;
    if (res.disposition != Disposition::Denied) return 200;
    if (res.status.find("seam-schema") != std::string::npos) return 400;
    if (res.status.find("seam-limit") != std::string::npos) return 413;
    if (res.status.find("seam-persist") != std::string::npos) return 503;
    if (res.status.find("seam-deadline") != std::string::npos) return 503;
    if (res.status.find("seam-config-invalid") != std::string::npos) return 500;
    return 400;
}

} // namespace detail

inline HttpResponse handle_request(const std::string & body) {
    SeamConfig cfg = config_from_env();
    if (!cfg.enabled) {
        // Disabled/invalid opt-in: no parsing or router work, typed NODATA.
        SeamResult res;
        memory_router::detail::deny_result(res, Disposition::Disabled, cfg.flag_reason);
        memory_router::detail::finalize_provenance_and_receipt(
            cfg, res, 0, 0, "", "", "", "");
        return HttpResponse{404, memory_router::detail::result_json(res) + "\n"};
    }
    if (body.empty()) {
        return detail::make_error_response(cfg, 400, "NODATA:seam-schema:empty-body");
    }
    if (body.size() > cfg.limits.max_request_json_bytes) {
        return detail::make_error_response(cfg, 413, "NODATA:seam-limit:request-bytes");
    }
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(body);
    } catch (...) {
        return detail::make_error_response(cfg, 400, "NODATA:seam-schema:invalid-json");
    }
    if (!j.is_object() ||
        !detail::only_keys(j, {"records", "query"}) ||
        !j.contains("records") || !j.contains("query") ||
        !j["records"].is_array() || !j["query"].is_object()) {
        return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-envelope");
    }
    const nlohmann::json & jq = j["query"];
    if (!detail::only_keys(jq, {"id", "seed_entity", "question", "hops",
                                "token_budget", "item_budget", "as_of"}) ||
        !jq.contains("id") || !jq["id"].is_string() ||
        !jq.contains("seed_entity") || !jq["seed_entity"].is_string() ||
        !jq.contains("question") || !jq["question"].is_string() ||
        !jq.contains("hops") || !jq.contains("token_budget") ||
        !jq.contains("item_budget")) {
        return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-query");
    }
    SeamRequest req;
    req.query.id = jq["id"].get<std::string>();
    req.query.seed_entity = jq["seed_entity"].get<std::string>();
    req.query.question = jq["question"].get<std::string>();
    uint64_t hops = 0, token_budget = 0, item_budget = 0, as_of = 0;
    if (!detail::parse_uint(jq["hops"], hops) || !detail::parse_uint(jq["token_budget"], token_budget) ||
        !detail::parse_uint(jq["item_budget"], item_budget) ||
        (jq.contains("as_of") && !detail::parse_uint(jq["as_of"], as_of))) {
        return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-query-types");
    }
    if (hops > 0xffffffffull || item_budget > 0xffffffffull) {
        return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-query-range");
    }
    req.query.hops = static_cast<uint32_t>(hops);
    req.query.token_budget = token_budget;
    req.query.item_budget = static_cast<uint32_t>(item_budget);
    req.query.as_of = as_of;

    const nlohmann::json & jr = j["records"];
    if (jr.size() > cfg.limits.max_records) {
        return detail::make_error_response(cfg, 413, "NODATA:seam-limit:records");
    }
    req.records.reserve(jr.size());
    for (const auto & jrec : jr) {
        if (!jrec.is_object() ||
            !detail::only_keys(jrec, {"id", "text", "timestamp", "importance", "quarantine"}) ||
            !jrec.contains("id") || !jrec["id"].is_string() ||
            !jrec.contains("text") || !jrec["text"].is_string()) {
            return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-record");
        }
        memory_chain::Record r;
        r.id = jrec["id"].get<std::string>();
        r.text = jrec["text"].get<std::string>();
        if (jrec.contains("timestamp")) {
            if (!detail::parse_uint(jrec["timestamp"], r.timestamp)) {
                return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-record-timestamp");
            }
        }
        if (jrec.contains("importance")) {
            if (!detail::parse_double(jrec["importance"], r.importance)) {
                return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-record-importance");
            }
        }
        if (jrec.contains("quarantine")) {
            if (!jrec["quarantine"].is_boolean()) {
                return detail::make_error_response(cfg, 400, "NODATA:seam-schema:bad-record-quarantine");
            }
            r.quarantine = jrec["quarantine"].get<bool>();
        }
        req.records.push_back(std::move(r));
    }

    cfg.preset_name = "mr3-primary";
    cfg.router = production_default_router_config(req.query.hops);
    const SeamResult res = route_request(req, cfg);
    return HttpResponse{detail::http_status_for(res),
                        memory_router::detail::result_json(res) + "\n"};
}

} // namespace http
} // namespace memory_router
} // namespace cyber_llama
