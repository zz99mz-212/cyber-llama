// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module session_snapshot; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone unit tests for the clean-room deterministic session snapshot
// prototype (R169). Synthetic fixtures only; classical CPU checks; no live
// model, GPU, network, filesystem persistence or wall-clock dependency.

#include "cyber_llama/session_snapshot.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace cyber_llama::session_snapshot;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::cerr << "FAIL line " << __LINE__ << ": " << #cond << "\n";      \
        }                                                                        \
    } while (0)

#define CHECK_EQ(a, b)                                                           \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!((a) == (b))) {                                                     \
            ++g_failures;                                                        \
            std::cerr << "FAIL line " << __LINE__ << ": " << #a << " != " << #b \
                      << "\n";                                                   \
        }                                                                        \
    } while (0)

SessionIdentity sample_identity() {
    SessionIdentity id;
    id.tenant_id = "tenant-a";
    id.session_id = "session-01";
    id.owner_token = "owner-token-01";
    return id;
}

VersionVector sample_versions() {
    VersionVector v;
    v.model_id = "cyber-model-a";
    v.model_version = "1.4.0";
    v.feature_version = "1.2.0";
    v.config_version = "1.0.0";
    return v;
}

Snapshot make_sample_snapshot() {
    const SessionIdentity id = sample_identity();
    const VersionVector versions = sample_versions();
    Snapshot s = make_fresh_snapshot(id, versions, 1000, 500); // expires 1500

    s.turn.turn_index = 3;
    s.turn.phase = TurnPhase::Completed;
    s.turn.summary = "synthetic turn summary";
    s.turn.user_turns = 2;
    s.turn.assistant_turns = 2;
    s.turn.tool_turns = 1;
    s.turn.last_event_seq = 42;

    ContextAnchor a1;
    a1.id = "anchor-sys";
    a1.kind = "system";
    a1.content_sha256 = sha256_hex("system anchor content");
    a1.seq = 0;
    a1.tokens = 128;
    a1.pinned = true;
    a1.redacted = false;
    s.anchors.push_back(a1);

    ContextAnchor a2;
    a2.id = "anchor-doc";
    a2.kind = "history";
    a2.content_sha256 = sha256_hex("doc anchor content");
    a2.seq = 1;
    a2.tokens = 64;
    a2.pinned = false;
    a2.redacted = true;
    s.anchors.push_back(a2);

    s.kv.owner = canonical_owner(id);
    s.kv.prefix_id = "prefix-0001";
    s.kv.block_hashes.push_back(sha256_hex("block-0"));
    s.kv.block_hashes.push_back(sha256_hex("block-1"));
    s.kv.block_hashes.push_back(sha256_hex("block-2"));
    s.kv.block_count = s.kv.block_hashes.size();
    s.kv.generation = 7;
    s.kv.prefix_sha256 = kv_prefix_digest(s.kv.prefix_id, s.kv.block_hashes);

    s.control.hop.hop_index = 2;
    s.control.hop.max_hops = 4;
    s.control.hop.halted = true;
    s.control.hop.halt_reason = "budget";

    s.control.steering.mode = "additive";
    SteeringEntry se1;
    se1.name = "ethics";
    se1.weight_milli = 250;
    s.control.steering.entries.push_back(se1);
    SteeringEntry se2;
    se2.name = "style";
    se2.weight_milli = -125;
    s.control.steering.entries.push_back(se2);

    EvidenceRecord ev1;
    ev1.id = "ev-1";
    ev1.kind = "anchor";
    ev1.source_sha256 = sha256_hex("evidence-one");
    ev1.anchor_id = "anchor-sys";
    ev1.rank = 1;
    s.evidence.push_back(ev1);

    EvidenceRecord ev2;
    ev2.id = "ev-2";
    ev2.kind = "retrieval";
    ev2.source_sha256 = sha256_hex("evidence-two");
    ev2.anchor_id.clear();
    ev2.rank = 2;
    s.evidence.push_back(ev2);

    CitationRecord c1;
    c1.id = "cit-1";
    c1.evidence_id = "ev-1";
    c1.anchor_id = "anchor-sys";
    c1.start_byte = 0;
    c1.end_byte = 64;
    c1.quote_sha256 = sha256_hex("quote-1");
    s.citations.push_back(c1);

    CitationRecord c2;
    c2.id = "cit-2";
    c2.evidence_id = "ev-2";
    c2.anchor_id.clear();
    c2.start_byte = 64;
    c2.end_byte = 128;
    c2.quote_sha256 = sha256_hex("quote-2");
    s.citations.push_back(c2);

    s.tools.policy = "allow-list";
    s.tools.allowed_tools.push_back("calc");
    s.tools.allowed_tools.push_back("search");
    s.tools.max_calls = 8;
    s.tools.calls_used = 2;
    s.tools.max_bytes = 8192;
    s.tools.bytes_used = 1024;

    s.redaction.policy = "strict";
    s.redaction.redacted_fields = 3;
    s.redaction.quarantine = false;
    return s;
}

ResumeExpectation matching_expectation(uint64_t now_tick) {
    ResumeExpectation exp;
    exp.identity = sample_identity();
    exp.versions = sample_versions();
    exp.now_tick = now_tick;
    return exp;
}

bool replace_once(std::string & haystack, const std::string & needle,
                  const std::string & replacement) {
    const size_t pos = haystack.find(needle);
    if (pos == std::string::npos) {
        return false;
    }
    haystack.replace(pos, needle.size(), replacement);
    return true;
}

std::string flip_hex(std::string h) {
    if (h.empty()) {
        return h;
    }
    h[0] = (h[0] == '0') ? '1' : '0';
    return h;
}

// Recompute the v2 checksum after a same-schema text edit. Used only by tests
// to prove semantic validation still rejects corrupt references even when the
// checksum has been validly rewritten.
std::string reseal_v2(const std::string & full) {
    const std::string marker = "\"checksum_sha256\":\"";
    const size_t pos = full.find(marker);
    if (pos == std::string::npos) {
        return std::string();
    }
    const size_t val_start = pos + marker.size();
    if (full.size() < val_start + kSha256HexBytes + 1u) {
        return std::string();
    }
    const size_t before = full.rfind(',', pos);
    if (before == std::string::npos) {
        return std::string();
    }
    const size_t after = val_start + kSha256HexBytes + 1u;
    const std::string body = full.substr(0, before) + full.substr(after);
    const std::string checksum = sha256_hex(body);
    return full.substr(0, val_start) + checksum + "\"" + full.substr(after);
}

void test_helpers() {
    CHECK_EQ(sha256_hex(""),
             std::string("e3b0c44298fc1c149afbf4c8996fb924"
                         "27ae41e4649b934ca495991b7852b855"));
    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223"
                         "b00361a396177a9cb410ff61f20015ad"));
    CHECK(is_hex_sha256(sha256_hex("x")));
    CHECK(!is_hex_sha256("ABC"));
    CHECK(!is_hex_sha256(std::string(63u, 'a')));
    CHECK(!is_hex_sha256(std::string(65u, 'a')));

    CHECK(contains_secret("sk-live-0123456789abcdef"));
    CHECK(contains_secret("password=hunter2"));
    CHECK(contains_secret("password=\"hunter2\""));
    CHECK(contains_secret("api_key: abc123"));
    CHECK(contains_secret("Bearer abcdef0123456789"));
    CHECK(contains_secret("-----BEGIN PRIVATE KEY-----"));
    CHECK(!contains_secret("task-1"));
    CHECK(!contains_secret("risk-42"));
    CHECK(!contains_secret("[REDACTED]"));
    CHECK(!contains_secret("sk-1"));
    CHECK(!contains_secret("owner_token"));
    CHECK(!contains_secret(""));

    CHECK(compare_versions("1.2.0", "1.10.0") < 0);
    CHECK(compare_versions("1.10.0", "1.2.0") > 0);
    CHECK(compare_versions("2", "1") > 0);
    CHECK(compare_versions("1.4.0", "1.4.0") == 0);
    CHECK(compare_versions("1.0", "1") > 0);

    CHECK_EQ(std::string(execution_class()), std::string("classical-cpu-deterministic"));
    CHECK(std::string(scope_note()).find("no quantum") != std::string::npos);
    CHECK_EQ(std::string(status_token(Status::Ok)), std::string("OK"));
    CHECK_EQ(std::string(status_token(Status::NoDataExpired)),
             std::string("NODATA:expired"));
    CHECK_EQ(std::string(status_token(Status::RedCrossSession)),
             std::string("RED:cross-session-leak"));
    CHECK(status_is_nodata(Status::NoDataStale));
    CHECK(status_is_red(Status::RedChecksum));
    CHECK(!status_is_nodata(Status::RedChecksum));
    CHECK(turn_phase_name(TurnPhase::ToolPending) != nullptr);
}

void test_roundtrip_resume_and_fresh_control() {
    const Snapshot s = make_sample_snapshot();
    const ValidationResult base = validate_snapshot(s);
    CHECK(base.ok());
    CHECK_EQ(std::string(base.reason), std::string("OK"));

    const ExportResult e1 = export_json(s);
    CHECK(e1.ok());
    CHECK_EQ(std::string(e1.reason), std::string("OK"));
    CHECK(is_hex_sha256(e1.checksum_sha256));
    CHECK_EQ(e1.bytes, e1.json.size());
    CHECK(e1.json.find(':') != std::string::npos);
    CHECK(e1.json.find(": ") == std::string::npos);
    CHECK(e1.json.find(", ") == std::string::npos);
    CHECK(e1.json.find('\n') == std::string::npos);
    CHECK(e1.json.find("\"schema\":\"cyber-llama-session-snapshot/2\"") !=
          std::string::npos);
    CHECK(e1.json.find("\"checksum_sha256\":\"") != std::string::npos);
    CHECK(e1.json.find("synthetic turn summary") != std::string::npos);
    CHECK(!contains_secret(e1.json));

    const ExportResult e2 = export_json(s);
    CHECK(e2.ok());
    CHECK_EQ(e1.json, e2.json);
    CHECK_EQ(e1.checksum_sha256, e2.checksum_sha256);

    const ImportResult i1 = import_json(e1.json);
    CHECK(i1.ok());
    CHECK_EQ(std::string(i1.reason), std::string("OK"));
    CHECK(i1.snapshot == s);
    CHECK_EQ(i1.source_schema_version, 2u);
    CHECK(!i1.migrated);
    CHECK_EQ(i1.checksum_sha256, e1.checksum_sha256);

    const ImportResult i2 = import_json(e1.json);
    CHECK(i2.ok());
    CHECK(i2.snapshot == i1.snapshot);

    ResumeExpectation exp = matching_expectation(1499);
    const ResumeResult r1 = resume_json(e1.json, exp);
    CHECK(r1.ok());
    CHECK(r1.snapshot == s);
    CHECK(r1.checks.imported);
    CHECK(r1.checks.references_ok);
    CHECK(r1.checks.ownership_ok);
    CHECK(r1.checks.model_ok);
    CHECK(r1.checks.feature_ok);
    CHECK(r1.checks.config_ok);
    CHECK(r1.checks.expiry_ok);
    CHECK(r1.checks.redaction_ok);

    const ResumeResult r2 = resume_snapshot(s, exp);
    CHECK(r2.ok());
    CHECK(r2.snapshot == s);
    CHECK(r2.checks.references_ok);
    CHECK(r2.checks.ownership_ok);

    // Matched no-snapshot / fresh-session control: same identity and version
    // vector, deterministic baseline state, no inherited references.
    const SessionIdentity id = sample_identity();
    const VersionVector versions = sample_versions();
    const Snapshot fresh = make_fresh_snapshot(id, versions, 2000, 100);
    CHECK(validate_snapshot(fresh).ok());
    CHECK(fresh != s);
    CHECK(fresh.turn.phase == TurnPhase::Idle);
    CHECK_EQ(fresh.turn.turn_index, 0u);
    CHECK_EQ(fresh.turn.summary, std::string());
    CHECK(fresh.anchors.empty());
    CHECK_EQ(fresh.kv.block_count, 0u);
    CHECK(fresh.kv.block_hashes.empty());
    CHECK(fresh.evidence.empty());
    CHECK(fresh.citations.empty());
    CHECK_EQ(fresh.tools.policy, std::string("deny-all"));
    CHECK_EQ(fresh.tools.calls_used, 0u);
    CHECK_EQ(fresh.control.steering.mode, std::string("none"));
    CHECK(!fresh.control.hop.halted);

    const ExportResult fe = export_json(fresh);
    CHECK(fe.ok());
    CHECK(fe.json != e1.json);
    const ImportResult fi = import_json(fe.json);
    CHECK(fi.ok());
    CHECK(fi.snapshot == fresh);
    const ResumeExpectation fexp = matching_expectation(2001);
    const ResumeResult fr = resume_json(fe.json, fexp);
    CHECK(fr.ok());
    CHECK(fr.snapshot == fresh);
    CHECK_EQ(fr.snapshot.turn.turn_index, 0u);
    CHECK(fr.snapshot.anchors.empty());
    CHECK(fr.snapshot.evidence.empty());
}

void test_schema_migration() {
    Snapshot s = make_sample_snapshot();
    s.citations.clear();
    s.expiry = ExpiryState{};
    CHECK(validate_snapshot(s).ok());

    ExportOptions opts;
    opts.schema_version = 1;
    const ExportResult e1 = export_json(s, opts);
    CHECK(e1.ok());
    CHECK(e1.json.find("\"schema\":\"cyber-llama-session-snapshot/1\"") !=
          std::string::npos);
    CHECK(e1.json.find("\"checksum\":\"") != std::string::npos);
    CHECK(e1.json.find("checksum_sha256") == std::string::npos);
    CHECK(e1.json.find("\"expiry\"") == std::string::npos);
    CHECK(e1.json.find("\"citations\"") == std::string::npos);
    CHECK(e1.json.find(": ") == std::string::npos);
    CHECK(e1.json.find(", ") == std::string::npos);

    const ExportResult e2 = export_json(s, opts);
    CHECK(e2.ok());
    CHECK_EQ(e1.json, e2.json);

    const ImportResult imp = import_json(e1.json);
    CHECK(imp.ok());
    CHECK(imp.migrated);
    CHECK_EQ(imp.source_schema_version, 1u);
    CHECK(imp.snapshot == s);
    CHECK(imp.snapshot.expiry == ExpiryState{});
    CHECK(imp.snapshot.citations.empty());

    const ResumeExpectation exp = matching_expectation(100000);
    const ResumeResult resumed = resume_json(e1.json, exp);
    CHECK(resumed.ok());
    CHECK(resumed.snapshot == s);
    CHECK(resumed.checks.imported);

    const ImportResult unsupported =
        import_json("{\"schema\":\"cyber-llama-session-snapshot/3\"}");
    CHECK(unsupported.status == Status::NoDataVersion);
    CHECK_EQ(std::string(unsupported.reason),
             std::string("NODATA:unsupported-version"));

    ExportOptions bad_opts;
    bad_opts.schema_version = 3;
    const ExportResult bad_export = export_json(make_sample_snapshot(), bad_opts);
    CHECK(bad_export.status == Status::NoDataVersion);
}

void test_missing_stale_incompatible() {
    const Snapshot s = make_sample_snapshot();
    const ExportResult e = export_json(s);
    CHECK(e.ok());

    const ImportResult empty = import_json("");
    CHECK(empty.status == Status::NoDataMissing);
    CHECK_EQ(std::string(empty.reason), std::string("NODATA:missing"));

    const ImportResult whitespace = import_json("   \n\t");
    CHECK(whitespace.status == Status::NoDataMissing);

    // Remove the "turn" member while keeping otherwise valid JSON; the
    // missing-field check fires before the (now stale) checksum check.
    std::string no_turn = e.json;
    const size_t turn_pos = no_turn.find("\"turn\":{");
    CHECK(turn_pos != std::string::npos);
    size_t p = turn_pos + std::string("\"turn\":").size();
    int brace_depth = 0;
    for (; p < no_turn.size(); ++p) {
        if (no_turn[p] == '{') {
            ++brace_depth;
        } else if (no_turn[p] == '}') {
            --brace_depth;
            if (brace_depth == 0) {
                ++p;
                break;
            }
        }
    }
    CHECK(brace_depth == 0);
    const size_t comma = no_turn.rfind(',', turn_pos);
    CHECK(comma != std::string::npos);
    no_turn.erase(comma, p - comma);
    const ImportResult missing_turn = import_json(no_turn);
    CHECK(missing_turn.status == Status::NoDataMissing);
    CHECK_EQ(std::string(missing_turn.reason), std::string("NODATA:missing"));
    CHECK(missing_turn.detail.find("turn") != std::string::npos);

    // Stale snapshot versions.
    ResumeExpectation exp = matching_expectation(1000);
    exp.versions.model_version = "1.5.0";
    ResumeResult stale_model = resume_json(e.json, exp);
    CHECK(stale_model.status == Status::NoDataStale);
    CHECK_EQ(std::string(stale_model.reason), std::string("NODATA:stale"));
    CHECK_EQ(stale_model.detail, std::string("model"));
    CHECK(stale_model.snapshot.identity.session_id.empty());
    CHECK(stale_model.checks.imported);
    CHECK(stale_model.checks.ownership_ok);
    CHECK(!stale_model.checks.model_ok);

    exp = matching_expectation(1000);
    exp.versions.feature_version = "1.3.0";
    ResumeResult stale_feature = resume_json(e.json, exp);
    CHECK(stale_feature.status == Status::NoDataStale);
    CHECK_EQ(stale_feature.detail, std::string("feature"));
    CHECK(stale_feature.checks.model_ok);
    CHECK(!stale_feature.checks.feature_ok);

    exp = matching_expectation(1000);
    exp.versions.config_version = "1.1.0";
    ResumeResult stale_config = resume_json(e.json, exp);
    CHECK(stale_config.status == Status::NoDataStale);
    CHECK_EQ(stale_config.detail, std::string("config"));
    CHECK(!stale_config.checks.config_ok);

    // Incompatible model identity or newer snapshot versions.
    exp = matching_expectation(1000);
    exp.versions.model_id = "other-model";
    ResumeResult bad_model = resume_json(e.json, exp);
    CHECK(bad_model.status == Status::RedIncompatible);
    CHECK_EQ(std::string(bad_model.reason), std::string("RED:incompatible"));
    CHECK_EQ(bad_model.detail, std::string("model"));

    exp = matching_expectation(1000);
    exp.versions.model_version = "1.3.0";
    ResumeResult newer_snapshot = resume_json(e.json, exp);
    CHECK(newer_snapshot.status == Status::RedIncompatible);
    CHECK_EQ(newer_snapshot.detail, std::string("model"));

    exp = matching_expectation(1000);
    exp.versions.feature_version = "1.1.0";
    ResumeResult newer_feature = resume_json(e.json, exp);
    CHECK(newer_feature.status == Status::RedIncompatible);
    CHECK_EQ(newer_feature.detail, std::string("feature"));

    // Missing current-version context is typed NODATA, never a guess.
    exp = matching_expectation(1000);
    exp.versions.feature_version.clear();
    ResumeResult missing_expected = resume_json(e.json, exp);
    CHECK(missing_expected.status == Status::NoDataMissing);
    CHECK_EQ(std::string(missing_expected.reason), std::string("NODATA:missing"));
    CHECK(missing_expected.detail.find("feature_version") != std::string::npos);
    CHECK(missing_expected.checks.imported);

    exp = matching_expectation(1000);
    exp.versions.model_id.clear();
    ResumeResult missing_model = resume_json(e.json, exp);
    CHECK(missing_model.status == Status::NoDataMissing);
    CHECK(missing_model.detail.find("model_id") != std::string::npos);
}

void test_tamper_truncate_corrupt_refs() {
    const Snapshot s = make_sample_snapshot();
    const ExportResult e = export_json(s);
    CHECK(e.ok());

    // Content tamper without checksum rewrite.
    std::string tampered = e.json;
    CHECK(replace_once(tampered, "synthetic turn summary", "synthetic turn summarX"));
    const ImportResult it = import_json(tampered);
    CHECK(it.status == Status::RedChecksum);
    CHECK_EQ(std::string(it.reason), std::string("RED:checksum"));
    CHECK(it.snapshot.identity.session_id.empty());

    // Checksum field tamper.
    std::string bad_checksum = e.json;
    const std::string ck_marker = "\"checksum_sha256\":\"";
    const size_t ck_pos = bad_checksum.find(ck_marker);
    CHECK(ck_pos != std::string::npos);
    const size_t val_pos = ck_pos + ck_marker.size();
    bad_checksum[val_pos] = (bad_checksum[val_pos] == '0') ? '1' : '0';
    const ImportResult ic = import_json(bad_checksum);
    CHECK(ic.status == Status::RedChecksum);

    // Non-canonical whitespace with an unchanged checksum body.
    std::string spaced = e.json;
    spaced.insert(1u, " ");
    const ImportResult isp = import_json(spaced);
    CHECK(isp.status == Status::RedTamper);
    CHECK_EQ(std::string(isp.reason), std::string("RED:tamper"));

    // Truncated input.
    const std::string cut = e.json.substr(0, e.json.size() / 2u);
    const ImportResult icut = import_json(cut);
    CHECK(icut.status == Status::RedTruncated);
    CHECK_EQ(std::string(icut.reason), std::string("RED:truncated"));

    // Corrupt JSON syntax.
    std::string malformed = e.json;
    CHECK(replace_once(malformed, "\"id\":\"anchor-sys\"", "\"id\" \"anchor-sys\""));
    const ImportResult imal = import_json(malformed);
    CHECK(imal.status == Status::RedMalformed);
    CHECK_EQ(std::string(imal.reason), std::string("RED:malformed"));

    // Corrupt citation reference with a validly recomputed checksum.
    std::string corrupt_citation = e.json;
    CHECK(replace_once(corrupt_citation, "\"evidence_id\":\"ev-1\"",
                       "\"evidence_id\":\"ev-9\""));
    const std::string resealed_citation = reseal_v2(corrupt_citation);
    CHECK(!resealed_citation.empty());
    const ImportResult icite = import_json(resealed_citation);
    CHECK(icite.status == Status::RedUnresolvedRef);
    CHECK_EQ(std::string(icite.reason), std::string("RED:unresolved-reference"));
    CHECK(icite.detail.find("citations") != std::string::npos);

    // Corrupt KV prefix digest with a validly recomputed checksum.
    std::string corrupt_kv = e.json;
    const std::string old_digest = s.kv.prefix_sha256;
    const std::string new_digest = flip_hex(old_digest);
    CHECK(replace_once(corrupt_kv,
                       "\"prefix_sha256\":\"" + old_digest + "\"",
                       "\"prefix_sha256\":\"" + new_digest + "\""));
    const std::string resealed_kv = reseal_v2(corrupt_kv);
    CHECK(!resealed_kv.empty());
    const ImportResult ikv = import_json(resealed_kv);
    CHECK(ikv.status == Status::RedUnresolvedRef);
    CHECK(ikv.detail.find("kv.prefix_sha256") != std::string::npos);

    // Semantic rejection on export as well.
    Snapshot bad_cit = s;
    bad_cit.citations[0].evidence_id = "ev-missing";
    const ExportResult ebad_cit = export_json(bad_cit);
    CHECK(ebad_cit.status == Status::RedUnresolvedRef);
    CHECK(ebad_cit.detail.find("citations") != std::string::npos);

    Snapshot bad_kv = s;
    bad_kv.kv.prefix_sha256 = flip_hex(bad_kv.kv.prefix_sha256);
    const ExportResult ebad_kv = export_json(bad_kv);
    CHECK(ebad_kv.status == Status::RedUnresolvedRef);

    Snapshot bad_anchor_ref = s;
    bad_anchor_ref.evidence[0].anchor_id = "anchor-missing";
    const ValidationResult vbad_ev = validate_snapshot(bad_anchor_ref);
    CHECK(vbad_ev.status == Status::RedUnresolvedRef);
    CHECK(vbad_ev.detail.find("evidence.anchor_id") != std::string::npos);

    Snapshot dup_anchor = s;
    dup_anchor.anchors[1].id = dup_anchor.anchors[0].id;
    CHECK(validate_snapshot(dup_anchor).status == Status::RedSchema);
}

void test_cross_session_leak() {
    const Snapshot s = make_sample_snapshot();
    const ExportResult e = export_json(s);
    CHECK(e.ok());

    Snapshot leak = s;
    leak.kv.owner = "tenant-b/session-99";
    const ValidationResult vl = validate_snapshot(leak);
    CHECK(vl.status == Status::RedCrossSession);
    CHECK_EQ(vl.detail, std::string("kv.owner"));
    const ExportResult el = export_json(leak);
    CHECK(el.status == Status::RedCrossSession);
    CHECK_EQ(std::string(el.reason), std::string("RED:cross-session-leak"));

    std::string js = e.json;
    CHECK(replace_once(js, "\"owner\":\"tenant-a/session-01\"",
                       "\"owner\":\"tenant-b/session-99\""));
    const std::string resealed = reseal_v2(js);
    CHECK(!resealed.empty());
    const ImportResult il = import_json(resealed);
    CHECK(il.status == Status::RedCrossSession);
    CHECK_EQ(il.detail, std::string("kv.owner"));

    ResumeExpectation exp = matching_expectation(1000);
    exp.identity.session_id = "session-02";
    ResumeResult r1 = resume_json(e.json, exp);
    CHECK(r1.status == Status::RedCrossSession);
    CHECK_EQ(std::string(r1.reason), std::string("RED:cross-session-leak"));
    CHECK_EQ(r1.detail, std::string("session_id"));
    CHECK(r1.checks.imported);
    CHECK(!r1.checks.ownership_ok);
    CHECK(r1.snapshot.identity.session_id.empty());

    exp = matching_expectation(1000);
    exp.identity.owner_token = "other-owner-token";
    ResumeResult r2 = resume_json(e.json, exp);
    CHECK(r2.status == Status::RedCrossSession);
    CHECK_EQ(r2.detail, std::string("owner_token"));

    exp = matching_expectation(1000);
    exp.identity.tenant_id = "tenant-b";
    ResumeResult r3 = resume_json(e.json, exp);
    CHECK(r3.status == Status::RedCrossSession);
    CHECK_EQ(r3.detail, std::string("tenant_id"));
}

void test_ttl_and_budgets() {
    const Snapshot s = make_sample_snapshot();
    const ExportResult e = export_json(s);
    CHECK(e.ok());

    ResumeExpectation exp = matching_expectation(1499);
    CHECK(resume_json(e.json, exp).ok());
    exp = matching_expectation(1500);
    ResumeResult expired = resume_json(e.json, exp);
    CHECK(expired.status == Status::NoDataExpired);
    CHECK_EQ(std::string(expired.reason), std::string("NODATA:expired"));
    CHECK_EQ(expired.detail, std::string("ttl"));
    CHECK(expired.snapshot.identity.session_id.empty());
    CHECK(expired.checks.model_ok);
    CHECK(expired.checks.feature_ok);
    CHECK(expired.checks.config_ok);
    CHECK(!expired.checks.expiry_ok);

    exp = matching_expectation(std::numeric_limits<uint64_t>::max());
    CHECK(resume_json(e.json, exp).status == Status::NoDataExpired);

    // ttl_ticks == 0 means no expiry.
    Snapshot no_expiry = s;
    no_expiry.expiry.issued_tick = 5;
    no_expiry.expiry.ttl_ticks = 0;
    no_expiry.expiry.expires_tick = 0;
    const ExportResult en = export_json(no_expiry);
    CHECK(en.ok());
    const ResumeExpectation nexp =
        matching_expectation(std::numeric_limits<uint64_t>::max());
    const ResumeResult rn = resume_json(en.json, nexp);
    CHECK(rn.ok());
    CHECK(rn.snapshot == no_expiry);

    // Expiry consistency / overflow.
    Snapshot bad_expiry = s;
    bad_expiry.expiry.expires_tick = 1501;
    const ValidationResult ve = validate_snapshot(bad_expiry);
    CHECK(ve.status == Status::RedSchema);
    CHECK(ve.detail.find("expiry") != std::string::npos);
    CHECK(export_json(bad_expiry).status == Status::RedSchema);

    bad_expiry = s;
    bad_expiry.expiry.issued_tick = std::numeric_limits<uint64_t>::max();
    bad_expiry.expiry.ttl_ticks = 2;
    bad_expiry.expiry.expires_tick = 1;
    const ValidationResult vov = validate_snapshot(bad_expiry);
    CHECK(vov.status == Status::RedSchema);
    CHECK(vov.detail.find("expiry") != std::string::npos);

    // Tool budgets.
    Snapshot bad_tools = s;
    bad_tools.tools.bytes_used = 9000;
    const ValidationResult vb = validate_snapshot(bad_tools);
    CHECK(vb.status == Status::RedBudget);
    CHECK_EQ(std::string(vb.reason), std::string("RED:invalid-budget"));
    CHECK(vb.detail.find("tools.bytes") != std::string::npos);

    bad_tools = s;
    bad_tools.tools.calls_used = 9;
    const ValidationResult vc = validate_snapshot(bad_tools);
    CHECK(vc.status == Status::RedBudget);
    CHECK(vc.detail.find("tools.calls") != std::string::npos);

    bad_tools = s;
    bad_tools.tools.max_calls = 2; // calls_used == 2 is allowed
    CHECK(validate_snapshot(bad_tools).ok());

    bad_tools = s;
    bad_tools.tools.policy = "deny-all";
    CHECK(validate_snapshot(bad_tools).status == Status::RedSchema);
    bad_tools.tools.allowed_tools.clear();
    const ValidationResult vused = validate_snapshot(bad_tools);
    CHECK(vused.status == Status::RedBudget);
    CHECK_EQ(vused.detail, std::string("tools.usage"));

    // Hop / halt constraints.
    Snapshot bad_hop = s;
    bad_hop.control.hop.hop_index = 5;
    CHECK(validate_snapshot(bad_hop).status == Status::RedSchema);
    bad_hop = s;
    bad_hop.control.hop.max_hops = 0;
    CHECK(validate_snapshot(bad_hop).status == Status::RedSchema);
    bad_hop = s;
    bad_hop.control.hop.halted = false;
    CHECK(validate_snapshot(bad_hop).status == Status::RedSchema);
    bad_hop = s;
    bad_hop.control.hop.halt_reason.clear();
    CHECK(validate_snapshot(bad_hop).status == Status::RedSchema);

    // Steering constraints.
    Snapshot bad_steer = s;
    bad_steer.control.steering.mode = "none";
    CHECK(validate_snapshot(bad_steer).status == Status::RedSchema);
    bad_steer = s;
    bad_steer.control.steering.entries[0].weight_milli = 1001;
    CHECK(validate_snapshot(bad_steer).status == Status::RedSchema);
    bad_steer = s;
    std::swap(bad_steer.control.steering.entries[0],
              bad_steer.control.steering.entries[1]);
    const ValidationResult vorder = validate_snapshot(bad_steer);
    CHECK(vorder.status == Status::RedSchema);
    CHECK_EQ(vorder.detail, std::string("control.steering.order"));

    // Citation range.
    Snapshot bad_range = s;
    bad_range.citations[0].start_byte = 65;
    bad_range.citations[0].end_byte = 64;
    CHECK(validate_snapshot(bad_range).status == Status::RedSchema);
}

void test_redaction_and_secrets() {
    Snapshot s = make_sample_snapshot();
    s.turn.summary = "contact sk-live-0123456789abcdef now";
    const ValidationResult vs = validate_snapshot(s);
    CHECK(vs.status == Status::RedSecret);
    CHECK_EQ(std::string(vs.reason), std::string("RED:secret-detected"));
    CHECK(vs.detail.find("turn.summary") != std::string::npos);
    const ExportResult es = export_json(s);
    CHECK(es.status == Status::RedSecret);
    CHECK(es.json.empty());
    CHECK_EQ(es.bytes, 0u);

    Snapshot q = make_sample_snapshot();
    q.redaction.quarantine = true;
    const ValidationResult vq = validate_snapshot(q);
    CHECK(vq.status == Status::RedSecret);
    CHECK_EQ(vq.detail, std::string("redaction.quarantine"));
    CHECK(export_json(q).status == Status::RedSecret);

    Snapshot redacted = make_sample_snapshot();
    redacted.turn.summary = "[REDACTED] synthetic summary";
    redacted.redaction.redacted_fields = 2;
    const ExportResult ere = export_json(redacted);
    CHECK(ere.ok());
    CHECK(ere.json.find("[REDACTED]") != std::string::npos);
    CHECK(!contains_secret(ere.json));
    const ImportResult ire = import_json(ere.json);
    CHECK(ire.ok());
    CHECK(ire.snapshot == redacted);

    std::string secret_json = ere.json;
    CHECK(replace_once(secret_json, "[REDACTED] synthetic summary",
                       "sk-live-0123456789abcdef"));
    const ImportResult is = import_json(secret_json);
    CHECK(is.status == Status::RedSecret);
    CHECK_EQ(std::string(is.reason), std::string("RED:secret-detected"));

    std::string password_json = ere.json;
    CHECK(replace_once(password_json, "[REDACTED] synthetic summary",
                       "password=hunter2"));
    const ImportResult ip = import_json(password_json);
    CHECK(ip.status == Status::RedSecret);

    std::string pem_json = ere.json;
    CHECK(replace_once(pem_json, "[REDACTED] synthetic summary",
                       "-----BEGIN PRIVATE KEY-----"));
    const ImportResult ipem = import_json(pem_json);
    CHECK(ipem.status == Status::RedSecret);
}

void test_limits_and_depth() {
    const Snapshot s = make_sample_snapshot();
    const ExportResult e = export_json(s);
    CHECK(e.ok());

    Limits lim;
    ExportOptions eo;
    lim.max_json_bytes = 64;
    eo.limits = lim;
    const ExportResult small = export_json(s, eo);
    CHECK(small.status == Status::RedLimit);
    CHECK_EQ(std::string(small.reason), std::string("RED:limit"));
    CHECK(small.json.empty());

    lim = Limits{};
    lim.max_depth = 2;
    eo.limits = lim;
    CHECK(export_json(s, eo).status == Status::RedDepth);

    lim = Limits{};
    lim.max_depth = 3;
    eo.limits = lim;
    CHECK(export_json(s, eo).status == Status::RedDepth);

    lim = Limits{};
    lim.max_depth = 5;
    eo.limits = lim;
    CHECK(export_json(s, eo).status == Status::RedDepth);

    lim = Limits{};
    lim.max_depth = 6;
    eo.limits = lim;
    CHECK(export_json(s, eo).ok());

    lim = Limits{};
    lim.max_anchors = 1;
    eo.limits = lim;
    const ExportResult too_many_anchors = export_json(s, eo);
    CHECK(too_many_anchors.status == Status::RedLimit);
    CHECK(too_many_anchors.detail.find("anchors") != std::string::npos);

    lim = Limits{};
    lim.max_string_bytes = 8;
    eo.limits = lim;
    CHECK(export_json(s, eo).status == Status::RedLimit);

    lim = Limits{};
    lim.max_json_bytes = e.json.size() - 1u;
    const ImportResult big_input = import_json(e.json, lim);
    CHECK(big_input.status == Status::RedLimit);
    CHECK_EQ(std::string(big_input.reason), std::string("RED:limit"));

    lim = Limits{};
    lim.max_depth = 8;
    std::string deep(50u, '[');
    deep.append(50u, ']');
    const ImportResult deep_result = import_json(deep, lim);
    CHECK(deep_result.status == Status::RedDepth);
    CHECK_EQ(std::string(deep_result.reason), std::string("RED:depth"));

    lim = Limits{};
    lim.max_array_items = 4;
    const ImportResult long_array = import_json("[0,0,0,0,0]", lim);
    CHECK(long_array.status == Status::RedLimit);
    CHECK_EQ(long_array.detail, std::string("array-items"));

    lim = Limits{};
    lim.max_string_bytes = 16;
    const ImportResult long_string =
        import_json("{\"schema\":\"this-string-is-too-long\"}", lim);
    CHECK(long_string.status == Status::RedLimit);
    CHECK_EQ(long_string.detail, std::string("string"));

    lim = Limits{};
    lim.max_keys_per_object = 2;
    const ImportResult too_many_keys = import_json(e.json, lim);
    CHECK(too_many_keys.status == Status::RedLimit);
    CHECK_EQ(too_many_keys.detail, std::string("object-keys"));

    std::string extra_key = e.json;
    extra_key.insert(1u, "\"aaa\":0,");
    const ImportResult unknown = import_json(extra_key);
    CHECK(unknown.status == Status::RedSchema);
    CHECK(unknown.detail.find("unknown:aaa") != std::string::npos);

    std::string dup_key = e.json;
    dup_key.insert(1u, "\"schema\":\"cyber-llama-session-snapshot/2\",");
    const ImportResult duplicate = import_json(dup_key);
    CHECK(duplicate.status == Status::RedSchema);
    CHECK(duplicate.detail.find("duplicate-key:schema") != std::string::npos);

    const ImportResult root_array = import_json("[]");
    CHECK(root_array.status == Status::RedSchema);
    CHECK_EQ(root_array.detail, std::string("root"));

    const ImportResult non_integer = import_json(
        "{\"schema\":\"cyber-llama-session-snapshot/2\",\"x\":1.5}");
    CHECK(non_integer.status == Status::RedMalformed);
}

void test_extra_edge_cases() {
    // Empty prefix KV is valid for fresh snapshots.
    Snapshot fresh = make_fresh_snapshot(sample_identity(), sample_versions());
    const ValidationResult fv = validate_snapshot(fresh);
    CHECK(fv.ok());

    // Missing identity / version fields in a schema-shaped snapshot are typed
    // missing, not a false pass.
    ImportResult bad_schema = import_json("{\"schema\":\"bogus\"}");
    CHECK(bad_schema.status == Status::RedSchema);
    CHECK_EQ(std::string(bad_schema.reason), std::string("RED:schema"));

    // Import of a canonical v2 snapshot with a missing required member is
    // NODATA:missing (details point at identity).
    const Snapshot s = make_sample_snapshot();
    const ExportResult e = export_json(s);
    CHECK(e.ok());
    std::string no_identity = e.json;
    const size_t id_pos = no_identity.find("\"identity\":{");
    CHECK(id_pos != std::string::npos);
    size_t p = id_pos + std::string("\"identity\":").size();
    int depth = 0;
    for (; p < no_identity.size(); ++p) {
        if (no_identity[p] == '{') {
            ++depth;
        } else if (no_identity[p] == '}') {
            --depth;
            if (depth == 0) {
                ++p;
                break;
            }
        }
    }
    const size_t comma = no_identity.rfind(',', id_pos);
    CHECK(comma != std::string::npos);
    no_identity.erase(comma, p - comma);
    const ImportResult mi = import_json(no_identity);
    CHECK(mi.status == Status::NoDataMissing);
    CHECK(mi.detail.find("identity") != std::string::npos);
    CHECK(mi.snapshot.identity.tenant_id.empty());

    // Missing snapshot in resume is typed NODATA:missing.
    ResumeExpectation exp = matching_expectation(1000);
    const ResumeResult empty_resume = resume_json("", exp);
    CHECK(empty_resume.status == Status::NoDataMissing);
    CHECK(!empty_resume.checks.imported);

    // resume_snapshot rejects an invalid (tampered reference) snapshot.
    Snapshot bad = s;
    bad.citations[0].evidence_id = "ev-nope";
    const ResumeResult rb = resume_snapshot(bad, exp);
    CHECK(rb.status == Status::RedUnresolvedRef);
    CHECK(rb.snapshot.identity.session_id.empty());

    // Custom limits are honored on import.
    Limits tight;
    tight.max_anchors = 1;
    const ImportResult too_many = import_json(e.json, tight);
    CHECK(too_many.status == Status::RedLimit);
    CHECK(too_many.detail.find("anchors") != std::string::npos);

    // Secret in a non-summary field is rejected on export too.
    Snapshot secret_id = s;
    secret_id.anchors[0].id = "sk-live-0123456789abcdef";
    const ValidationResult vsid = validate_snapshot(secret_id);
    CHECK(vsid.status == Status::RedSecret);
    CHECK(vsid.detail.find("anchors.id") != std::string::npos);
}

} // namespace

int main() {
    test_helpers();
    test_roundtrip_resume_and_fresh_control();
    test_schema_migration();
    test_missing_stale_incompatible();
    test_tamper_truncate_corrupt_refs();
    test_cross_session_leak();
    test_ttl_and_budgets();
    test_redaction_and_secrets();
    test_limits_and_depth();
    test_extra_edge_cases();

    std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    return 0;
}
