// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module receipt_ledger; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Synthetic unit test for the deterministic append-only receipt ledger.
// Classical CPU only; no quantum claim. Fixtures are generated, not captured.

#include "cyber_llama/receipt_ledger.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rl = cyber_llama::receipt_ledger;

namespace {

int g_failures = 0;

void check(bool condition, const char * expression, int line) {
    if (!condition) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
        ++g_failures;
    }
}

#define CHECK(condition) check((condition), #condition, __LINE__)

rl::AppendInput make_input(size_t index) {
    rl::AppendInput input;
    const size_t lane = index % 3u;
    input.kind = lane == 0u ? "inference"
                           : (lane == 1u ? "benchmark" : "self-check");
    input.suite = (index % 2u == 0u) ? "synthetic-a" : "synthetic-b";
    if (index % 5u == 4u) {
        input.status = rl::RowStatus::NoData;
        input.reason = "fixture-absent";
    } else if (index % 7u == 6u) {
        input.status = rl::RowStatus::Red;
        input.reason = "fixture-red";
    } else if (index % 11u == 10u) {
        input.status = rl::RowStatus::Skipped;
        input.reason = "fixture-skip";
    } else {
        input.status = rl::RowStatus::Ok;
        input.reason.clear();
    }
    input.payload = "synthetic-payload-" + std::to_string(index);
    input.ts_wall.clear();
    return input;
}

rl::Ledger make_ledger(size_t count, rl::Limits limits = {}) {
    rl::Ledger ledger;
    ledger.limits = limits;
    for (size_t index = 0u; index < count; ++index) {
        const rl::AppendResult result = rl::append(ledger, make_input(index));
        CHECK(rl::status_is_ok(result.status));
    }
    return ledger;
}

rl::PlainList make_plain(size_t count) {
    rl::PlainList list;
    for (size_t index = 0u; index < count; ++index) {
        const rl::AppendResult result =
            rl::plain_append(list, make_input(index));
        CHECK(rl::status_is_ok(result.status));
    }
    return list;
}

std::string scratch_dir() {
    const char * env = std::getenv("RECEIPT_LEDGER_TEST_DIR");
    const std::string dir = env != nullptr ? env : "/tmp/opencode/r162";
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    return dir;
}

std::string flip_hex_after(std::string text, std::string_view marker) {
    size_t pos = text.find(marker);
    if (pos == std::string::npos) return text;
    pos += marker.size();
    while (pos < text.size()) {
        const char c = text[pos];
        if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
            text[pos] = (c == '0') ? '1' : '0';
            return text;
        }
        ++pos;
    }
    return text;
}

std::vector<std::string> split_lines(const std::string & text) {
    std::vector<std::string> lines;
    size_t pos = 0u;
    while (pos < text.size()) {
        const size_t newline = text.find('\n', pos);
        if (newline == std::string::npos) {
            lines.push_back(text.substr(pos));
            break;
        }
        lines.push_back(text.substr(pos, newline - pos));
        pos = newline + 1u;
    }
    return lines;
}

std::string join_lines(const std::vector<std::string> & lines) {
    std::string text;
    for (const std::string & line : lines) {
        text += line;
        text.push_back('\n');
    }
    return text;
}

// ---------------------------------------------------------------------------

void test_sha_and_genesis() {
    CHECK(rl::sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(rl::sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(rl::genesis_sha256() ==
          "4a2069b8bb5a7a381c7b4853d030f7f7015188bac960d5bbed27abd3a57178c9");
    CHECK(rl::genesis_sha256() == rl::sha256_hex(rl::kGenesisLabel));
    CHECK(rl::is_hex_sha256(rl::genesis_sha256()));
    CHECK(!rl::is_hex_sha256("ABC"));
    CHECK(!rl::is_hex_sha256(std::string(64, 'g')));
    CHECK(std::string(rl::execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(rl::scope_note()).find("no quantum") != std::string::npos);
    CHECK(std::string(rl::status_token(rl::Status::NoDataAbsent)) ==
          "NODATA:absent");
    CHECK(std::string(rl::status_token(rl::Status::RedTamper)) == "RED:tamper");
    CHECK(rl::status_is_ok(rl::Status::OkAnchored));
    CHECK(rl::status_is_nodata(rl::Status::NoDataTruncated));
    CHECK(rl::status_is_red(rl::Status::RedDuplicate));
}

void test_empty_ledger() {
    rl::Ledger empty;
    CHECK(empty.head_sha256() == rl::genesis_sha256());
    const rl::VerifyReport report = rl::verify(empty);
    CHECK(report.ok());
    CHECK(report.rows == 0u);
    CHECK(report.head_sha256 == rl::genesis_sha256());
    const rl::ExportResult exported = rl::export_jsonl(empty);
    CHECK(exported.status == rl::Status::Ok);
    CHECK(exported.text.empty());
    rl::VerifyOptions options;
    options.allow_empty = false;
    CHECK(rl::verify(empty, options).status == rl::Status::NoDataAbsent);
}

void test_append_and_verify() {
    const rl::Ledger ledger = make_ledger(7);
    CHECK(ledger.rows.size() == 7u);
    for (size_t index = 0u; index < ledger.rows.size(); ++index) {
        const rl::Row & row = ledger.rows[index];
        CHECK(row.seq == static_cast<uint64_t>(index));
        CHECK(row.ts_logical == static_cast<uint64_t>(index));
        CHECK(row.prev_receipt_sha256 ==
              (index == 0u ? rl::genesis_sha256()
                           : ledger.rows[index - 1u].receipt_sha256));
        CHECK(row.receipt_sha256 == rl::compute_row_receipt_sha256(row));
    }
    CHECK(ledger.head_sha256() == ledger.rows.back().receipt_sha256);

    const rl::VerifyReport report = rl::verify(ledger);
    CHECK(report.ok());
    CHECK(report.status == rl::Status::Ok);
    CHECK(report.rows == 7u);
    CHECK(report.verified_rows == 7u);
    CHECK(report.head_sha256 == ledger.head_sha256());

    // The payload is hashed, never stored.
    CHECK(rl::row_json(ledger.rows[0]).find("synthetic-payload-0") ==
          std::string::npos);
    CHECK(rl::canonical_row_preimage(ledger.rows[0]).find(
              "\"receipt_sha256\":") == std::string::npos);

    bool saw_nodata = false;
    bool saw_red = false;
    for (const rl::Row & row : ledger.rows) {
        if (row.status == rl::RowStatus::NoData) {
            saw_nodata = true;
            CHECK(!row.reason.empty());
            CHECK(rl::row_status_token(row.status, row.reason) ==
                  "NODATA:" + row.reason);
        }
        if (row.status == rl::RowStatus::Red) saw_red = true;
    }
    CHECK(saw_nodata);
    CHECK(saw_red);
}

void test_tamper_variants() {
    {
        rl::Ledger ledger = make_ledger(6);
        ledger.rows[2].payload_sha256 = rl::sha256_hex("tampered");
        const rl::VerifyReport report = rl::verify(ledger);
        CHECK(report.status == rl::Status::RedTamper);
        CHECK(report.red());
        CHECK(report.has_bad_seq);
        CHECK(report.first_bad_seq == 2u);
    }
    {
        // Tamper plus receipt recomputation: the local digest is consistent
        // but the next row's prev link is not.
        rl::Ledger ledger = make_ledger(6);
        ledger.rows[2].payload_sha256 = rl::sha256_hex("tampered");
        ledger.rows[2].receipt_sha256 =
            rl::compute_row_receipt_sha256(ledger.rows[2]);
        CHECK(rl::verify(ledger).status == rl::Status::RedChainBreak);
    }
    {
        rl::Ledger ledger = make_ledger(6);
        std::swap(ledger.rows[2], ledger.rows[3]);
        CHECK(rl::verify(ledger).status == rl::Status::RedReorder);
    }
    {
        rl::Ledger ledger = make_ledger(6);
        ledger.rows.erase(ledger.rows.begin() + 2);
        CHECK(rl::verify(ledger).status == rl::Status::RedGap);
    }
    {
        rl::Ledger ledger = make_ledger(6);
        ledger.rows.insert(ledger.rows.begin() + 2, ledger.rows[1]);
        CHECK(rl::verify(ledger).status == rl::Status::RedDuplicate);
    }
    {
        // Tail truncation is invisible without a pinned head.
        rl::Ledger ledger = make_ledger(5);
        const std::string head = ledger.head_sha256();
        ledger.rows.pop_back();
        CHECK(rl::verify(ledger).ok());
        rl::VerifyOptions options;
        options.expected_head = head;
        options.expected_rows = 5u;
        CHECK(rl::verify(ledger, options).red());
    }
    {
        // Genesis link tamper with a recomputed receipt.
        rl::Ledger ledger = make_ledger(3);
        ledger.rows[0].prev_receipt_sha256 = std::string(64, '0');
        ledger.rows[0].receipt_sha256 =
            rl::compute_row_receipt_sha256(ledger.rows[0]);
        CHECK(rl::verify(ledger).status == rl::Status::RedChainBreak);
    }
    {
        rl::Ledger ledger = make_ledger(3);
        rl::VerifyOptions options;
        options.anchor_prev = std::string(63, '0') + "x";
        CHECK(rl::verify(ledger, options).status == rl::Status::RedGenesis);
    }
    {
        rl::Ledger ledger = make_ledger(3);
        ledger.rows[1].kind = "bad kind";
        CHECK(rl::verify(ledger).status == rl::Status::NoDataInvalidRow);
    }
}

void test_plain_control() {
    rl::PlainList plain = make_plain(6);
    CHECK(rl::plain_verify(plain).ok());

    // Same tamper + receipt recomputation that the chain caught above.
    plain.rows[2].payload_sha256 = rl::sha256_hex("tampered");
    plain.rows[2].receipt_sha256 =
        rl::compute_row_receipt_sha256(plain.rows[2]);
    CHECK(rl::plain_verify(plain).ok()); // undetected by design

    std::swap(plain.rows[3], plain.rows[4]);
    CHECK(rl::plain_verify(plain).ok()); // reorder undetected

    plain.rows.erase(plain.rows.begin() + 1);
    CHECK(rl::plain_verify(plain).ok()); // deletion undetected

    plain.rows.insert(plain.rows.begin() + 1, plain.rows[0]);
    CHECK(rl::plain_verify(plain).ok()); // duplication undetected

    plain.rows[0].kind = "other"; // raw tamper without recompute
    CHECK(rl::plain_verify(plain).red());

    // Matched ledger control for the recomputed tamper.
    rl::Ledger ledger = make_ledger(6);
    ledger.rows[2].payload_sha256 = rl::sha256_hex("tampered");
    ledger.rows[2].receipt_sha256 =
        rl::compute_row_receipt_sha256(ledger.rows[2]);
    CHECK(rl::verify(ledger).status == rl::Status::RedChainBreak);
}

void test_jsonl_roundtrip() {
    const rl::Ledger ledger = make_ledger(8);
    const rl::ExportResult exported = rl::export_jsonl(ledger);
    CHECK(exported.status == rl::Status::Ok);
    CHECK(exported.rows == 8u);
    CHECK(!exported.text.empty());
    CHECK(exported.text.back() == '\n');

    const rl::ImportResult imported = rl::import_jsonl(exported.text);
    CHECK(imported.status == rl::Status::Ok);
    CHECK(imported.verify.ok());
    CHECK(imported.ledger.rows.size() == 8u);
    CHECK(imported.ledger.head_sha256() == ledger.head_sha256());
    CHECK(rl::export_jsonl(imported.ledger).text == exported.text);

    // Reopen from disk (scratch dir, never the source tree).
    const std::string path = scratch_dir() + "/receipt_ledger_roundtrip.jsonl";
    {
        std::ofstream out(path, std::ios::binary);
        CHECK(static_cast<bool>(out));
        out << exported.text;
    }
    std::ifstream in(path, std::ios::binary);
    CHECK(static_cast<bool>(in));
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    CHECK(text == exported.text);
    const rl::ImportResult reopened = rl::import_jsonl(text);
    CHECK(reopened.verify.ok());
    CHECK(reopened.ledger.head_sha256() == ledger.head_sha256());
    std::remove(path.c_str());

    // A row with a wall timestamp round-trips and stays hashed.
    rl::Ledger wall;
    rl::AppendInput input = make_input(0);
    input.ts_wall = "2026-12-22T00:00:00Z";
    CHECK(rl::status_is_ok(rl::append(wall, input).status));
    const rl::ImportResult wall_imported =
        rl::import_jsonl(rl::export_jsonl(wall).text);
    CHECK(wall_imported.verify.ok());
    CHECK(wall_imported.ledger.rows[0].ts_wall == input.ts_wall);
}

void test_import_rejections() {
    const rl::Ledger ledger = make_ledger(6);
    const std::string exported = rl::export_jsonl(ledger).text;
    const std::vector<std::string> lines = split_lines(exported);
    CHECK(lines.size() == 6u);

    CHECK(rl::import_jsonl("").status == rl::Status::NoDataAbsent);
    CHECK(rl::import_jsonl("not json\n").status == rl::Status::NoDataMalformed);
    CHECK(rl::import_jsonl("\n").status == rl::Status::NoDataMalformed);

    const std::string truncated = lines[0].substr(0, lines[0].size() - 8u);
    CHECK(rl::import_jsonl(truncated).status == rl::Status::NoDataTruncated);

    {
        std::string line = lines[0];
        const size_t pos = line.find("\"kind\":\"") + 8u;
        line[pos] = ' ';
        CHECK(rl::import_jsonl(line + "\n").status ==
              rl::Status::NoDataInvalidRow);
    }
    {
        std::vector<std::string> bad = lines;
        bad[2] = flip_hex_after(bad[2], "\"payload_sha256\":\"");
        CHECK(rl::import_jsonl(join_lines(bad)).status ==
              rl::Status::RedTamper);
    }
    {
        std::vector<std::string> bad = lines;
        std::swap(bad[1], bad[2]);
        CHECK(rl::import_jsonl(join_lines(bad)).status ==
              rl::Status::RedReorder);
    }
    {
        std::vector<std::string> bad = lines;
        bad.erase(bad.begin() + 2);
        CHECK(rl::import_jsonl(join_lines(bad)).status == rl::Status::RedGap);
    }
    {
        std::vector<std::string> bad = lines;
        bad.insert(bad.begin() + 2, bad[1]);
        CHECK(rl::import_jsonl(join_lines(bad)).status ==
              rl::Status::RedDuplicate);
    }
    {
        std::vector<std::string> bad = lines;
        bad.pop_back();
        // Unpinned tail truncation is not visible to the chain alone.
        CHECK(rl::import_jsonl(join_lines(bad)).verify.ok());
    }
    {
        std::string line = lines[0];
        line.insert(line.size() - 1u, ",\"seq\":0");
        CHECK(rl::import_jsonl(line + "\n").status ==
              rl::Status::NoDataMalformed);
    }
    {
        std::string line = lines[0];
        line.insert(line.size() - 1u, ",\"extra\":1");
        CHECK(rl::import_jsonl(line + "\n").status ==
              rl::Status::NoDataMalformed);
    }
    {
        rl::Limits limits;
        limits.max_jsonl_bytes = 100u;
        CHECK(rl::import_jsonl(exported, limits).status ==
              rl::Status::NoDataLimit);
    }
    {
        rl::Limits limits;
        limits.max_row_json_bytes = 32u;
        CHECK(rl::import_jsonl(exported, limits).status ==
              rl::Status::NoDataLimit);
    }
}

void test_limits_and_invalid_append() {
    rl::Limits limits;
    limits.max_rows = 3u;
    rl::Ledger ledger;
    ledger.limits = limits;
    for (size_t index = 0u; index < 3u; ++index) {
        CHECK(rl::status_is_ok(rl::append(ledger, make_input(index)).status));
    }
    CHECK(rl::append(ledger, make_input(0)).status == rl::Status::NoDataLimit);

    {
        rl::Ledger fresh;
        rl::AppendInput input = make_input(0);
        input.kind = std::string(200, 'a');
        CHECK(rl::append(fresh, input).status ==
              rl::Status::NoDataInvalidRow);
    }
    {
        rl::Ledger fresh;
        rl::AppendInput input = make_input(0);
        input.status = rl::RowStatus::NoData;
        input.reason.clear();
        CHECK(rl::append(fresh, input).status ==
              rl::Status::NoDataInvalidRow);
    }
    {
        rl::Ledger fresh;
        rl::AppendInput input = make_input(0);
        input.reason = "unexpected";
        CHECK(rl::append(fresh, input).status ==
              rl::Status::NoDataInvalidRow);
    }
    {
        rl::Ledger fresh;
        rl::AppendInput input = make_input(0);
        input.ts_wall = "not a timestamp";
        CHECK(rl::append(fresh, input).status ==
              rl::Status::NoDataInvalidRow);
    }
    {
        rl::Limits small;
        small.max_jsonl_bytes = 200u;
        CHECK(rl::export_jsonl(make_ledger(4), small).status ==
              rl::Status::NoDataLimit);
    }
    {
        rl::Limits tiny;
        tiny.max_row_json_bytes = 20u;
        CHECK(rl::export_jsonl(make_ledger(1), tiny).status ==
              rl::Status::NoDataLimit);
    }
}

void test_rotation_and_retention() {
    const rl::Ledger ledger = make_ledger(10);
    const rl::RotateResult rotated = rl::rotate(ledger, 3u);
    CHECK(rotated.status == rl::Status::Ok);
    CHECK(rotated.segments.size() == 4u);
    CHECK(rotated.segments[0].first_seq == 0u);
    CHECK(rotated.segments[0].anchor_prev == rl::genesis_sha256());
    CHECK(rotated.segments[0].rows.size() == 3u);
    CHECK(rotated.segments[3].rows.size() == 1u);
    CHECK(rotated.segments[3].head_sha256 == ledger.head_sha256());
    CHECK(rotated.segments[1].anchor_prev ==
          rotated.segments[0].head_sha256);

    const rl::VerifyReport full = rl::verify_segments(rotated.segments);
    CHECK(full.ok());
    CHECK(full.head_sha256 == ledger.head_sha256());

    CHECK(rl::rotate(ledger, 0u).status == rl::Status::NoDataInvalidRow);
    {
        rl::Ledger bounded = make_ledger(10);
        bounded.limits.max_segments = 2u;
        CHECK(rl::rotate(bounded, 3u).status == rl::Status::NoDataLimit);
    }
    {
        std::vector<rl::Segment> bad = rotated.segments;
        bad[2].rows[0].payload_sha256 = rl::sha256_hex("x");
        bad[2].rows[0].receipt_sha256 =
            rl::compute_row_receipt_sha256(bad[2].rows[0]);
        CHECK(rl::verify_segments(bad).red());
    }

    const rl::RetainResult retained = rl::apply_retention(rotated.segments, 2u);
    CHECK(retained.status == rl::Status::Ok);
    CHECK(retained.retained.prefix_pruned);
    CHECK(retained.retained.segments.size() == 2u);
    CHECK(retained.retained.anchor_prev == rotated.segments[1].head_sha256);
    CHECK(retained.retained.pruned_through_seq == rotated.segments[1].last_seq);
    CHECK(retained.retained.pruned_rows == 6u);

    const rl::VerifyReport tail = rl::verify_retained(retained.retained);
    CHECK(tail.ok());
    CHECK(tail.status == rl::Status::OkAnchored);
    CHECK(tail.head_sha256 == ledger.head_sha256());
    CHECK(tail.prefix_pruned);
    CHECK(tail.verified_from_seq == retained.retained.pruned_through_seq + 1u);
    CHECK(tail.pruned_head_sha256 == retained.retained.anchor_prev);

    {
        const rl::RetainResult all = rl::apply_retention(rotated.segments, 99u);
        CHECK(all.retained.segments.size() == 4u);
        CHECK(!all.retained.prefix_pruned);
        CHECK(rl::verify_retained(all.retained).status == rl::Status::Ok);
    }
    {
        // keep_last 0 is clamped to 1: the newest segment is never dropped.
        const rl::RetainResult one = rl::apply_retention(rotated.segments, 0u);
        CHECK(one.retained.segments.size() == 1u);
        CHECK(one.retained.prefix_pruned);
        CHECK(rl::verify_retained(one.retained).head_sha256 ==
              ledger.head_sha256());
    }
    {
        // Tamper on the retained tail with a recomputed receipt and segment
        // head: unpinned it is invisible (no downstream row), pinned head
        // catches it.
        rl::RetainedLedger bad = retained.retained;
        rl::Row & row = bad.segments.back().rows.back();
        row.payload_sha256 = rl::sha256_hex("x");
        row.receipt_sha256 = rl::compute_row_receipt_sha256(row);
        bad.segments.back().head_sha256 = row.receipt_sha256;
        CHECK(rl::verify_retained(bad).ok());
        rl::VerifyOptions options;
        options.expected_head = ledger.head_sha256();
        CHECK(rl::verify_retained(bad, options).red());
    }
    CHECK(rl::apply_retention({}, 1u).status == rl::Status::NoDataAbsent);
}

void test_determinism() {
    const rl::Ledger a = make_ledger(12);
    const rl::Ledger b = make_ledger(12);
    CHECK(a.head_sha256() == b.head_sha256());
    CHECK(rl::export_jsonl(a).text == rl::export_jsonl(b).text);

    rl::AppendInput input = make_input(0);
    input.ts_wall = "2026-12-22T00:00:00Z";
    rl::Ledger c;
    rl::Ledger d;
    CHECK(rl::status_is_ok(rl::append(c, input).status));
    CHECK(rl::status_is_ok(rl::append(d, input).status));
    CHECK(c.rows[0].receipt_sha256 == d.rows[0].receipt_sha256);

    input.ts_wall = "2026-12-22T00:00:01Z";
    rl::Ledger e;
    CHECK(rl::status_is_ok(rl::append(e, input).status));
    CHECK(e.rows[0].receipt_sha256 != c.rows[0].receipt_sha256);
}

void test_cli_helper() {
    const std::string exported = rl::export_jsonl(make_ledger(4)).text;
    const rl::CliResult ok = rl::verify_jsonl_cli(exported);
    CHECK(ok.exit_code == 0);
    CHECK(ok.json.find("\"status\":\"OK\"") != std::string::npos);

    std::vector<std::string> lines = split_lines(exported);
    lines[1] = flip_hex_after(lines[1], "\"payload_sha256\":\"");
    const rl::CliResult bad = rl::verify_jsonl_cli(join_lines(lines));
    CHECK(bad.exit_code == 1);
    CHECK(bad.json.find("RED:tamper") != std::string::npos);

    const rl::CliResult absent = rl::verify_jsonl_cli("");
    CHECK(absent.exit_code == 2);
    CHECK(absent.json.find("NODATA:absent") != std::string::npos);

    std::istringstream in(exported);
    std::ostringstream out;
    CHECK(rl::verify_jsonl_cli(in, out) == 0);
    CHECK(out.str().find("OK") != std::string::npos);

    rl::Limits limits;
    limits.max_jsonl_bytes = 10u;
    std::istringstream huge(std::string(100, 'x'));
    std::ostringstream sink;
    CHECK(rl::verify_jsonl_cli(huge, sink, limits) == 2);
    CHECK(sink.str().find("NODATA:limit") != std::string::npos);
}

} // namespace

int main() {
    test_sha_and_genesis();
    test_empty_ledger();
    test_append_and_verify();
    test_tamper_variants();
    test_plain_control();
    test_jsonl_roundtrip();
    test_import_rejections();
    test_limits_and_invalid_append();
    test_rotation_and_retention();
    test_determinism();
    test_cli_helper();

    if (g_failures == 0) {
        std::printf("OK: receipt_ledger tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
    return 1;
}
