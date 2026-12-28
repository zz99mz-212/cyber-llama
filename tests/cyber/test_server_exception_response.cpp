// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_exception_response; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (regression test for server request-exception classification).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the request-exception classification used by
// ex_wrapper() in tools/server/server.cpp (error_type_from_exception() in
// tools/server/server-common.h).
//
// Regression (R414): a malformed JSON request body raised
// nlohmann::json::parse_error, which derives from std::exception but NOT from
// std::invalid_argument, so the server answered HTTP 500 server_error instead
// of a 4xx client error. Evidence:
// reports/receipts/cyber_llama_server_concurrency_smoke.json
// (invalid_malformed_json -> 500 server_error).
//
// This test pins the mapping only; the end-to-end HTTP status is covered by
// the live server smoke (malformed -> 4xx, valid -> 200).

#include "server-common.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

} // namespace

#define CHECK(expr) check((expr), #expr, __LINE__)

// Malformed JSON: nlohmann::json::parse_error -> 400 invalid_request.
static void test_malformed_json_is_client_error() {
    bool saw_exception = false;
    try {
        json parsed = json::parse("{\"messages\": [ this is not json");
        (void) parsed;
    } catch (const std::exception & e) {
        saw_exception = true;
        CHECK(dynamic_cast<const json::exception *>(&e) != nullptr);
        CHECK(dynamic_cast<const std::invalid_argument *>(&e) == nullptr);
        CHECK(error_type_from_exception(e) == ERROR_TYPE_INVALID_REQUEST);
        CHECK(std::string(e.what()).size() > 0);
    }
    CHECK(saw_exception);
}

// Well-formed JSON with the wrong shape: missing key (out_of_range) and wrong
// value type (type_error) are also client errors -> 400.
static void test_json_shape_errors_are_client_errors() {
    const json body = json::parse("{\"n\": 1}");

    bool saw_missing = false;
    try {
        (void) body.at("missing");
    } catch (const std::exception & e) {
        saw_missing = true;
        CHECK(error_type_from_exception(e) == ERROR_TYPE_INVALID_REQUEST);
    }
    CHECK(saw_missing);

    bool saw_type = false;
    try {
        (void) body.at("n").get<std::string>();
    } catch (const std::exception & e) {
        saw_type = true;
        CHECK(error_type_from_exception(e) == ERROR_TYPE_INVALID_REQUEST);
    }
    CHECK(saw_type);
}

// Non-JSON exceptions keep their old meaning: invalid_argument is a client
// error, everything else is a server error.
static void test_non_json_exceptions() {
    const std::invalid_argument invalid("bad argument");
    CHECK(error_type_from_exception(invalid) == ERROR_TYPE_INVALID_REQUEST);

    const std::runtime_error runtime("boom");
    CHECK(error_type_from_exception(runtime) == ERROR_TYPE_SERVER);

    const std::out_of_range range("index");
    CHECK(error_type_from_exception(range) == ERROR_TYPE_SERVER);
}

// Sanity: a valid request body parses without throwing.
static void test_valid_json_does_not_throw() {
    bool threw = false;
    try {
        const json body = json::parse(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}");
        CHECK(body.is_object());
        CHECK(body.contains("messages"));
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(!threw);
}

int main() {
    test_malformed_json_is_client_error();
    test_json_shape_errors_are_client_errors();
    test_non_json_exceptions();
    test_valid_json_does_not_throw();

    std::printf("%s: %d passed, %d failed\n",
                g_failed == 0 ? "PASS" : "FAIL", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
