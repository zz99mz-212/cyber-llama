// Standalone C++17 test for cyber_llama::curriculum distillation loader.
//
// All fixtures are SYNTHETIC metadata records generated in this file. There is
// no model, no GPU, no network and no real training data. Every algorithm under
// test is classical CPU code; no quantum mechanism or speedup is claimed.

#include "cyber_llama/distill_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cyber_llama::curriculum;

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;
    void check(bool condition, const char * expr, const char * file, int line,
               const std::string & message = "") {
        if (condition) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         message.empty() ? "" : " -- ", message.c_str());
        }
    }
};

TestRunner g_runner;

#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

bool contains(const std::string & value, const std::string & needle) {
    return value.find(needle) != std::string::npos;
}

std::string zeros() { return std::string(64, '0'); }

std::string flip_hex_after(std::string text, const std::string & marker) {
    const std::size_t marker_pos = text.find(marker);
    if (marker_pos == std::string::npos) return text;
    std::size_t pos = marker_pos + marker.size();
    while (pos < text.size() &&
           !std::isxdigit(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    if (pos < text.size()) text[pos] = text[pos] == '0' ? '1' : '0';
    return text;
}

// -----------------------------------------------------------------------------
// Synthetic record/manifest fixtures
// -----------------------------------------------------------------------------

Record make_record(const std::string & id, const std::string & split,
                   const std::string & group, const std::string & family,
                   uint32_t difficulty, uint64_t prompt, uint64_t response,
                   const std::string & source = "src-alpha",
                   const std::string & license = "Apache-2.0",
                   RightsBasis basis = RightsBasis::Permissive) {
    Record record;
    record.schema = record_schema();
    record.record_id = id;
    record.source_id = source;
    record.group = group;
    record.family = family;
    record.split = split;
    record.difficulty = difficulty;
    record.prompt_tokens = prompt;
    record.response_tokens = response;
    record.license_id = license;
    record.rights_basis = rights_basis_name(basis);
    record.tags = {"fixture", "synthetic"};
    seal_record(record);
    return record;
}

std::string join_records(const std::vector<Record> & records) {
    std::string out;
    for (const Record & record : records) {
        out += canonical_record_json(record);
        out.push_back('\n');
    }
    return out;
}

Manifest make_manifest(const std::vector<Record> & records) {
    Manifest manifest;
    const StatusToken token = build_manifest("r198-synthetic", records, manifest);
    CHECK_MSG(token.ok(), token.token + " " + token.detail);
    return manifest;
}

const Record * find_record(const std::vector<Record> & records, const std::string & id) {
    for (const Record & record : records) {
        if (record.record_id == id) return &record;
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Batch helpers
// -----------------------------------------------------------------------------

std::vector<PackedBatch> collect(BatchIterator & iterator) {
    std::vector<PackedBatch> batches;
    PackedBatch batch;
    for (;;) {
        const StatusToken token = iterator.next(batch);
        if (token.status == Status::NoData) break;
        CHECK_MSG(token.ok(), token.token + " " + token.detail);
        if (!token.ok()) break;
        batches.push_back(batch);
    }
    return batches;
}

std::vector<std::string> batch_sha_list(const std::vector<PackedBatch> & batches) {
    std::vector<std::string> out;
    for (const PackedBatch & batch : batches) out.push_back(batch.batch_sha256);
    return out;
}

std::vector<std::string> sample_ids(const std::vector<PackedBatch> & batches) {
    std::vector<std::string> out;
    for (const PackedBatch & batch : batches) {
        for (const PackedSample & sample : batch.samples) out.push_back(sample.record_id);
    }
    return out;
}

uint64_t mask_total(const PackedBatch & batch, bool include_pad) {
    uint64_t total = 0;
    for (const MaskRun & run : batch.mask_runs) {
        if (!include_pad && run.kind == MaskKind::Pad) continue;
        total += run.length;
    }
    return total;
}

uint32_t stage_of(uint32_t difficulty) {
    return std::min<uint32_t>(4u, difficulty * 5u / 101u);
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_sha256() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_sha256_hex(sha256_hex("synthetic")));
    CHECK(!is_sha256_hex(""));
    CHECK(!is_sha256_hex(std::string(64, 'z')));
}

void test_json_strictness() {
    Manifest manifest;
    CHECK(parse_manifest_json("{\"schema\":\"a\",\"schema\":\"b\"}", manifest).token ==
          "RED:manifest-malformed");
    CHECK(parse_manifest_json("{\"a\":1.5}", manifest).token ==
          "RED:manifest-malformed");
    CHECK(parse_manifest_json("{\"a\":1} trailing", manifest).token ==
          "RED:manifest-malformed");
    CHECK(parse_manifest_json("{\"a\":\"\\q\"}", manifest).token ==
          "RED:manifest-malformed");
    CHECK(parse_manifest_json("[]", manifest).token == "RED:manifest-schema");
}

void test_record_roundtrip() {
    Record record = make_record("rec-1", "train", "grp-1", "alpha", 10, 3, 4);
    const std::string body = canonical_record_body(record);
    const std::string line = canonical_record_json(record);
    CHECK(body.find("content_sha256") == std::string::npos);
    CHECK(line.find("content_sha256") != std::string::npos);
    CHECK(record.content_sha256 == record_content_sha256(record));
    CHECK(record.provenance_sha256 ==
          provenance_sha256(record.source_id, record.license_id, record.rights_basis));

    LoadOptions options;
    LoadReport report;
    const StatusToken token = validate_jsonl(line + "\n", nullptr, options, report);
    CHECK_MSG(token.ok(), token.token + " " + token.detail);
    CHECK(report.record_count == 1);
    CHECK(report.index.records.size() == 1);
    CHECK(report.index.records[0].record_id == "rec-1");
    CHECK(report.index.records[0].token_count() == 7);
    CHECK(report.index.records[0].byte_offset == 0);
    CHECK(report.index.records[0].line_bytes == line.size() + 1);
}

void test_manifest_roundtrip() {
    const std::vector<Record> records = {
        make_record("rec-1", "train", "grp-t1", "alpha", 5, 2, 3),
        make_record("rec-2", "train", "grp-t2", "beta", 55, 4, 2),
        make_record("rec-3", "eval", "grp-e1", "alpha", 85, 1, 5),
        make_record("rec-4", "eval", "grp-e2", "beta", 95, 3, 3),
    };
    const Manifest manifest = make_manifest(records);
    CHECK(manifest.record_count == 4);
    CHECK(manifest.splits.size() == 2);
    CHECK(manifest.provenance.size() == 1);
    CHECK(manifest.dataset_sha256 != manifest.manifest_sha256);

    Manifest parsed;
    const StatusToken token = parse_manifest_json(manifest_to_json(manifest), parsed);
    CHECK_MSG(token.ok(), token.token + " " + token.detail);
    CHECK(manifest_body_json(parsed) == manifest_body_json(manifest));
    CHECK(parsed.manifest_sha256 == manifest.manifest_sha256);

    const std::string tampered = flip_hex_after(manifest_to_json(manifest),
                                                "\"manifest_sha256\":\"");
    CHECK(parse_manifest_json(tampered, parsed).token == "RED:manifest-tamper");
}

void test_valid_dataset_and_receipt() {
    const std::vector<Record> records = {
        make_record("rec-1", "train", "grp-t1", "alpha", 5, 2, 3),
        make_record("rec-2", "train", "grp-t2", "beta", 55, 4, 2),
        make_record("rec-3", "eval", "grp-e1", "alpha", 85, 1, 5),
        make_record("rec-4", "eval", "grp-e2", "beta", 95, 3, 3),
    };
    const std::string jsonl = join_records(records);
    const Manifest manifest = make_manifest(records);
    LoadOptions options;
    LoadReport report;
    StatusToken token = validate_jsonl(jsonl, &manifest, options, report);
    CHECK_MSG(token.ok(), token.token + " " + token.detail);
    CHECK(report.record_count == 4);
    CHECK(report.split_counts.size() == 2);
    CHECK(report.split_counts[0].record_count == 2);
    CHECK(report.split_counts[1].record_count == 2);
    CHECK(is_sha256_hex(report.index.dataset_sha256));
    CHECK(is_sha256_hex(report.index.index_sha256));
    CHECK(is_sha256_hex(report.receipt_sha256));
    CHECK(contains(report.receipt_json, "receipt_sha256"));
    CHECK(report.index.records[1].byte_offset ==
          static_cast<uint64_t>(canonical_record_json(records[0]).size()) + 1u);

    LoadReport again;
    token = validate_jsonl(jsonl, &manifest, options, again);
    CHECK(token.ok());
    CHECK(again.receipt_sha256 == report.receipt_sha256);
    CHECK(again.index.dataset_sha256 == report.index.dataset_sha256);
    CHECK(again.index.index_sha256 == report.index.index_sha256);

    LoadOptions expected = options;
    expected.expected_manifest_sha256 = manifest.manifest_sha256;
    expected.expected_dataset_sha256 = report.index.dataset_sha256;
    LoadReport verified;
    CHECK(validate_jsonl(jsonl, &manifest, expected, verified).ok());

    LoadOptions wrong = options;
    wrong.expected_manifest_sha256 = zeros();
    LoadReport rejected;
    CHECK(validate_jsonl(jsonl, &manifest, wrong, rejected).token == "RED:tamper");
    wrong = options;
    wrong.expected_dataset_sha256 = zeros();
    CHECK(validate_jsonl(jsonl, &manifest, wrong, rejected).token == "RED:tamper");
}

DatasetIndex make_index(const std::vector<Record> & records) {
    const LoadOptions options;
    LoadReport report;
    const StatusToken token =
        validate_jsonl(join_records(records), nullptr, options, report);
    CHECK_MSG(token.ok(), token.token + " " + token.detail);
    return report.index;
}

IteratorConfig base_iterator_config(CurriculumMode mode) {
    IteratorConfig config;
    config.mode = mode;
    config.seed = 0x123456789abcdefull;
    config.shuffle = true;
    config.max_batch_tokens = 1000;
    return config;
}

void test_deterministic_batches() {
    std::vector<Record> records;
    for (int i = 0; i < 8; ++i) {
        records.push_back(make_record("rec-" + std::to_string(i),
                                      i % 2 == 0 ? "train" : "eval",
                                      "grp-" + std::to_string(i),
                                      i % 3 == 0 ? "alpha" : (i % 3 == 1 ? "beta" : "gamma"),
                                      static_cast<uint32_t>(i * 12), 2, 3));
    }
    const DatasetIndex index = make_index(records);

    IteratorConfig config = base_iterator_config(CurriculumMode::Shuffled);
    BatchIterator first(index, config);
    BatchIterator second(index, config);
    const std::vector<PackedBatch> batches_a = collect(first);
    const std::vector<PackedBatch> batches_b = collect(second);
    CHECK(batches_a.size() == batches_b.size());
    CHECK(batch_sha_list(batches_a) == batch_sha_list(batches_b));
    CHECK(first.order_sha256() == second.order_sha256());
    CHECK(first.order_size() == records.size());

    config.seed ^= 1;
    BatchIterator different(index, config);
    CHECK(different.order_sha256() != first.order_sha256());
    const std::vector<PackedBatch> batches_c = collect(different);
    CHECK(batch_sha_list(batches_a) != batch_sha_list(batches_c));
}

void test_sharding() {
    std::vector<Record> records;
    for (int i = 0; i < 9; ++i) {
        records.push_back(make_record("rec-" + std::to_string(i), "train",
                                      "grp-" + std::to_string(i),
                                      i % 3 == 0 ? "alpha" : (i % 3 == 1 ? "beta" : "gamma"),
                                      static_cast<uint32_t>(i * 7), 2, 3));
    }
    const DatasetIndex index = make_index(records);
    IteratorConfig config = base_iterator_config(CurriculumMode::Sequential);
    config.shard_count = 3;
    config.max_batch_tokens = 10;

    std::set<std::string> union_ids;
    for (uint32_t shard = 0; shard < 3; ++shard) {
        config.shard_index = shard;
        BatchIterator iterator(index, config);
        const std::vector<std::string> ids = sample_ids(collect(iterator));
        CHECK(ids.size() == 3);
        for (const std::string & id : ids) {
            CHECK(union_ids.insert(id).second);
        }

        BatchIterator again(index, config);
        CHECK(sample_ids(collect(again)) == ids);

        BatchIterator partial(index, config);
        PackedBatch first;
        CHECK(partial.next(first).ok());
        const Checkpoint checkpoint = partial.checkpoint();
        BatchIterator resumed(index, config);
        CHECK(resumed.resume(checkpoint).ok());
        std::vector<std::string> combined;
        for (const PackedSample & sample : first.samples) combined.push_back(sample.record_id);
        const std::vector<std::string> rest = sample_ids(collect(resumed));
        combined.insert(combined.end(), rest.begin(), rest.end());
        CHECK(combined == ids);
    }
    CHECK(union_ids.size() == records.size());
}

void test_curriculum_ordering() {    const std::vector<Record> records = {
        make_record("rec-a1", "train", "g-a1", "alpha", 5, 100, 50),
        make_record("rec-b1", "train", "g-b1", "beta", 40, 200, 100),
        make_record("rec-c1", "train", "g-c1", "gamma", 80, 50, 30),
        make_record("rec-a2", "eval", "g-a2", "alpha", 95, 250, 200),
        make_record("rec-b2", "eval", "g-b2", "beta", 0, 10, 10),
        make_record("rec-c2", "eval", "g-c2", "gamma", 50, 120, 100),
    };
    const DatasetIndex index = make_index(records);

    IteratorConfig config = base_iterator_config(CurriculumMode::Sequential);
    BatchIterator sequential(index, config);
    CHECK(sample_ids(collect(sequential)) ==
          std::vector<std::string>({"rec-a1", "rec-b1", "rec-c1", "rec-a2", "rec-b2", "rec-c2"}));

    config = base_iterator_config(CurriculumMode::DifficultyRamped);
    BatchIterator ramped(index, config);
    const std::vector<std::string> ramped_ids = sample_ids(collect(ramped));
    CHECK(ramped_ids.size() == records.size());
    for (std::size_t i = 1; i < ramped_ids.size(); ++i) {
        const Record * previous = find_record(records, ramped_ids[i - 1]);
        const Record * current = find_record(records, ramped_ids[i]);
        CHECK(previous != nullptr && current != nullptr);
        if (previous != nullptr && current != nullptr) {
            CHECK(previous->difficulty <= current->difficulty);
        }
    }

    config = base_iterator_config(CurriculumMode::LengthBucketed);
    BatchIterator bucketed(index, config);
    const std::vector<std::string> bucketed_ids = sample_ids(collect(bucketed));
    CHECK(bucketed_ids.size() == records.size());
    for (std::size_t i = 1; i < bucketed_ids.size(); ++i) {
        const Record * previous = find_record(records, bucketed_ids[i - 1]);
        const Record * current = find_record(records, bucketed_ids[i]);
        CHECK(previous != nullptr && current != nullptr);
        if (previous != nullptr && current != nullptr) {
            CHECK(previous->token_count() / 128 <= current->token_count() / 128);
        }
    }

    config = base_iterator_config(CurriculumMode::FamilyRoundRobin);
    BatchIterator families(index, config);
    const std::vector<std::string> family_ids = sample_ids(collect(families));
    CHECK(family_ids.size() == records.size());
    if (family_ids.size() >= 3) {
        const Record * a = find_record(records, family_ids[0]);
        const Record * b = find_record(records, family_ids[1]);
        const Record * c = find_record(records, family_ids[2]);
        CHECK(a != nullptr && b != nullptr && c != nullptr);
        if (a != nullptr && b != nullptr && c != nullptr) {
            CHECK(a->family != b->family);
            CHECK(b->family != c->family);
            CHECK(a->family != c->family);
        }
    }

    config = base_iterator_config(CurriculumMode::Mixed);
    BatchIterator mixed(index, config);
    const std::vector<std::string> mixed_ids = sample_ids(collect(mixed));
    CHECK(mixed_ids.size() == records.size());
    for (std::size_t i = 1; i < mixed_ids.size(); ++i) {
        const Record * previous = find_record(records, mixed_ids[i - 1]);
        const Record * current = find_record(records, mixed_ids[i]);
        CHECK(previous != nullptr && current != nullptr);
        if (previous != nullptr && current != nullptr) {
            CHECK(stage_of(previous->difficulty) <= stage_of(current->difficulty));
        }
    }
}

void test_packing_and_masks() {
    const std::vector<Record> records = {
        make_record("rec-1", "train", "g-1", "alpha", 10, 3, 4),
        make_record("rec-2", "train", "g-2", "beta", 20, 2, 5),
        make_record("rec-3", "train", "g-3", "gamma", 30, 2, 2),
        make_record("rec-4", "train", "g-4", "alpha", 40, 1, 3),
    };
    const DatasetIndex index = make_index(records);
    IteratorConfig config = base_iterator_config(CurriculumMode::Sequential);
    config.max_batch_tokens = 10;
    config.pad_to_budget = true;
    BatchIterator iterator(index, config);
    const std::vector<PackedBatch> batches = collect(iterator);
    CHECK(batches.size() == 3);
    for (const PackedBatch & batch : batches) {
        CHECK(batch.token_count <= 10u);
        CHECK(batch.pad_tokens == 10u - batch.token_count);
        CHECK(mask_total(batch, true) == 10u);
        CHECK(mask_total(batch, false) == batch.token_count);
        uint64_t prompt_sum = 0;
        uint64_t response_sum = 0;
        uint64_t offset = 0;
        for (const PackedSample & sample : batch.samples) {
            CHECK(sample.batch_offset == offset);
            offset += sample.prompt_tokens + sample.response_tokens;
            prompt_sum += sample.prompt_tokens;
            response_sum += sample.response_tokens;
        }
        CHECK(prompt_sum == batch.prompt_tokens);
        CHECK(response_sum == batch.response_tokens);
        CHECK(batch.prompt_tokens + batch.response_tokens == batch.token_count);
        if (!batch.mask_runs.empty()) {
            CHECK(batch.mask_runs.back().kind == MaskKind::Pad);
        }
    }
    CHECK(batches[0].samples.size() == 1);
    CHECK(batches[0].pad_tokens == 3u);
    CHECK(batches[1].samples.size() == 1);
    CHECK(batches[1].pad_tokens == 3u);
    CHECK(batches[2].samples.size() == 2);
    CHECK(batches[2].pad_tokens == 2u);

    config.max_records_per_batch = 1;
    BatchIterator single(index, config);
    const std::vector<PackedBatch> singles = collect(single);
    CHECK(singles.size() == records.size());
    for (const PackedBatch & batch : singles) {
        CHECK(batch.samples.size() == 1);
        CHECK(batch.pad_tokens == 10u - batch.token_count);
    }
}

void test_record_exceeds_budget() {
    const std::vector<Record> records = {
        make_record("rec-big", "train", "g-big", "alpha", 10, 8, 4),
    };
    const DatasetIndex index = make_index(records);
    IteratorConfig config = base_iterator_config(CurriculumMode::Sequential);
    config.max_batch_tokens = 10;
    BatchIterator iterator(index, config);
    PackedBatch batch;
    CHECK(iterator.next(batch).token == "RED:record-exceeds-budget");
}

void test_resume_checkpoint() {
    std::vector<Record> records;
    for (int i = 0; i < 7; ++i) {
        records.push_back(make_record("rec-" + std::to_string(i),
                                      i % 2 == 0 ? "train" : "eval",
                                      "grp-" + std::to_string(i),
                                      i % 2 == 0 ? "alpha" : "beta",
                                      static_cast<uint32_t>(i * 10), 2, 3));
    }
    const DatasetIndex index = make_index(records);
    IteratorConfig config = base_iterator_config(CurriculumMode::Mixed);
    config.max_batch_tokens = 11;

    BatchIterator full_iterator(index, config);
    const std::vector<PackedBatch> full = collect(full_iterator);

    BatchIterator partial(index, config);
    std::vector<PackedBatch> first;
    for (int i = 0; i < 2; ++i) {
        PackedBatch batch;
        CHECK(partial.next(batch).ok());
        first.push_back(batch);
    }
    const Checkpoint checkpoint = partial.checkpoint();
    CHECK(checkpoint.batch_cursor == 2);
    CHECK(is_sha256_hex(checkpoint.checkpoint_sha256));

    Checkpoint parsed;
    CHECK(parse_checkpoint_json(checkpoint_to_json(checkpoint), parsed).ok());
    CHECK(parsed.batch_cursor == checkpoint.batch_cursor);
    CHECK(parsed.cursor_sha256 == checkpoint.cursor_sha256);
    CHECK(parsed.checkpoint_sha256 == checkpoint.checkpoint_sha256);

    BatchIterator resumed(index, config);
    CHECK(resumed.resume(checkpoint).ok());
    const std::vector<PackedBatch> rest = collect(resumed);
    std::vector<PackedBatch> combined = first;
    combined.insert(combined.end(), rest.begin(), rest.end());
    CHECK(combined.size() == full.size());
    CHECK(batch_sha_list(combined) == batch_sha_list(full));

    BatchIterator end_iterator(index, config);
    const std::vector<PackedBatch> all = collect(end_iterator);
    CHECK(all.size() == full.size());
    const Checkpoint end = end_iterator.checkpoint();
    BatchIterator after_end(index, config);
    CHECK(after_end.resume(end).ok());
    PackedBatch beyond;
    CHECK(after_end.next(beyond).token == "NODATA:end-of-stream");

    Checkpoint bad_cursor = checkpoint;
    bad_cursor.cursor_sha256 = zeros();
    bad_cursor.checkpoint_sha256 = sha256_hex(checkpoint_body_json(bad_cursor));
    BatchIterator cursor_iterator(index, config);
    CHECK(cursor_iterator.resume(bad_cursor).token == "RED:checkpoint-cursor-mismatch");

    Checkpoint bad_config = checkpoint;
    bad_config.seed ^= 1;
    bad_config.checkpoint_sha256 = sha256_hex(checkpoint_body_json(bad_config));
    BatchIterator config_iterator(index, config);
    CHECK(config_iterator.resume(bad_config).token == "RED:checkpoint-mismatch");

    Checkpoint bad_dataset = checkpoint;
    bad_dataset.dataset_sha256 = zeros();
    bad_dataset.checkpoint_sha256 = sha256_hex(checkpoint_body_json(bad_dataset));
    BatchIterator dataset_iterator(index, config);
    CHECK(dataset_iterator.resume(bad_dataset).token == "RED:checkpoint-mismatch");

    const std::string tampered_json = flip_hex_after(checkpoint_to_json(checkpoint),
                                                     "\"checkpoint_sha256\":\"");
    Checkpoint tampered;
    CHECK(parse_checkpoint_json(tampered_json, tampered).token == "RED:checkpoint-tamper");
}

void test_rejections() {
    const Record base = make_record("rec-1", "train", "grp-1", "alpha", 10, 2, 3);
    const Record other = make_record("rec-2", "train", "grp-2", "beta", 20, 3, 4);
    const LoadOptions options;

    LoadReport report;
    CHECK(validate_jsonl(join_records({base, base}), nullptr, options, report).token ==
          "RED:duplicate-id");

    Record duplicate_content = base;
    duplicate_content.record_id = "rec-dup";
    seal_record(duplicate_content);
    CHECK(validate_jsonl(join_records({base, duplicate_content}), nullptr, options,
                         report).token == "RED:duplicate-content");

    const Record leak = make_record("rec-leak", "eval", "grp-1", "beta", 20, 3, 4);
    CHECK(validate_jsonl(join_records({base, leak}), nullptr, options, report).token ==
          "RED:split-leak-group");

    Record leak_content = base;
    leak_content.record_id = "rec-leak-content";
    leak_content.split = "eval";
    leak_content.group = "grp-other";
    seal_record(leak_content);
    CHECK(validate_jsonl(join_records({base, leak_content}), nullptr, options, report).token ==
          "RED:split-leak-content");

    Record tampered = base;
    tampered.content_sha256 = zeros();
    CHECK(validate_jsonl(join_records({tampered}), nullptr, options, report).token ==
          "RED:record-tamper");

    Record provenance = base;
    provenance.provenance_sha256 = zeros();
    provenance.content_sha256 = record_content_sha256(provenance);
    CHECK(validate_jsonl(join_records({provenance}), nullptr, options, report).token ==
          "RED:provenance-tamper");

    Record denied = make_record("rec-denied", "train", "grp-denied", "alpha", 10, 2, 3,
                                "src-denied", "Proprietary-1", RightsBasis::Proprietary);
    CHECK(validate_jsonl(join_records({denied}), nullptr, options, report).token ==
          "RED:rights-denied");

    Record secret = base;
    secret.record_id = "rec-secret";
    secret.tags = {"sk-abcdefghijklmnop", "synthetic"};
    seal_record(secret);
    const StatusToken secret_token =
        validate_jsonl(join_records({secret}), nullptr, options, report);
    CHECK(secret_token.token == "RED:secret-pattern");
    CHECK(!contains(secret_token.detail, "sk-abcdefghijklmnop"));

    LoadOptions short_line = options;
    short_line.max_line_bytes = 32;
    CHECK(validate_jsonl(join_records({base}), nullptr, short_line, report).token ==
          "RED:line-too-large");

    LoadOptions short_file = options;
    short_file.max_file_bytes = 16;
    CHECK(validate_jsonl(join_records({base}), nullptr, short_file, report).token ==
          "RED:file-too-large");

    LoadOptions token_limit = options;
    token_limit.max_record_tokens = 3;
    CHECK(validate_jsonl(join_records({base}), nullptr, token_limit, report).token ==
          "RED:record-oversize");

    LoadOptions record_limit = options;
    record_limit.max_records = 1;
    CHECK(validate_jsonl(join_records({base, other}), nullptr, record_limit, report).token ==
          "RED:record-limit-exceeded");

    const Manifest manifest = make_manifest({base});
    const Record missing_source = make_record("rec-2", "train", "grp-2", "beta", 20, 3, 4,
                                              "src-beta");
    CHECK(validate_jsonl(join_records({missing_source}), &manifest, options, report).token ==
          "RED:provenance-missing");

    Record changed_license = base;
    changed_license.license_id = "MIT";
    seal_record(changed_license);
    CHECK(validate_jsonl(join_records({changed_license}), &manifest, options, report).token ==
          "RED:provenance-mismatch");

    CHECK(validate_jsonl(join_records({base, other}), &manifest, options, report).token ==
          "RED:manifest-count-mismatch");

    Record changed_tokens = base;
    changed_tokens.response_tokens += 1;
    seal_record(changed_tokens);
    CHECK(validate_jsonl(join_records({changed_tokens}), &manifest, options, report).token ==
          "RED:split-tamper");

    Manifest changed_dataset = manifest;
    changed_dataset.dataset_sha256 = zeros();
    seal_manifest(changed_dataset);
    CHECK(validate_jsonl(join_records({base}), &changed_dataset, options, report).token ==
          "RED:dataset-tamper");
}

void test_absence_and_skips() {
    LoadOptions options;
    LoadReport report;
    CHECK(validate_jsonl("", nullptr, options, report).token == "NODATA:empty-dataset");

    const Record first = make_record("rec-1", "train", "grp-1", "alpha", 10, 2, 3);
    const Record second = make_record("rec-2", "train", "grp-2", "beta", 20, 3, 4);
    LoadOptions minimum = options;
    minimum.min_records = 3;
    CHECK(validate_jsonl(join_records({first, second}), nullptr, minimum, report).token ==
          "NODATA:insufficient-records");

    CHECK(validate_jsonl("\n" + join_records({first}), nullptr, options, report).token ==
          "RED:blank-line");
    LoadOptions blanks = options;
    blanks.allow_blank_lines = true;
    CHECK(validate_jsonl("\n" + join_records({first}), nullptr, blanks, report).ok());
    CHECK(report.skipped_count == 1);
    CHECK(report.record_count == 1);
    CHECK(std::find(report.nodata.begin(), report.nodata.end(), "NODATA:blank-line") !=
          report.nodata.end());

    LoadOptions skip = options;
    skip.skip_record_ids = {first.record_id};
    CHECK(validate_jsonl(join_records({first, second}), nullptr, skip, report).ok());
    CHECK(report.record_count == 1);
    CHECK(report.skipped_count == 1);
    CHECK(std::find(report.nodata.begin(), report.nodata.end(), "NODATA:record-skipped") !=
          report.nodata.end());
}

void test_file_loader_and_read_record() {
    const fs::path base("/tmp/opencode/r198");
    std::error_code ec;
    fs::create_directories(base, ec);
    const fs::path dir = base / "file_loader";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    const std::vector<Record> records = {
        make_record("rec-1", "train", "grp-t1", "alpha", 5, 2, 3),
        make_record("rec-2", "eval", "grp-e1", "beta", 55, 4, 2),
    };
    const std::string jsonl = join_records(records);
    const Manifest manifest = make_manifest(records);
    const fs::path data_path = dir / "dataset.jsonl";
    const fs::path manifest_path = dir / "manifest.json";
    {
        std::ofstream data(data_path, std::ios::binary);
        data << jsonl;
        std::ofstream meta(manifest_path, std::ios::binary);
        meta << manifest_to_json(manifest);
    }

    ::unsetenv("CYBER_LLAMA_DISTILL_DATA_PATH");
    ::unsetenv("CYBER_LLAMA_DISTILL_MANIFEST_PATH");
    ::unsetenv("CYBER_LLAMA_DISTILL_MANIFEST_SHA256");
    ::unsetenv("CYBER_LLAMA_DISTILL_DATASET_SHA256");

    LoadOptions options;
    LoadReport report;
    CHECK(load_dataset(options, report).token == "NODATA:path-unset");

    options.path = (dir / "missing.jsonl").string();
    CHECK(load_dataset(options, report).token == "NODATA:file-missing");

    options.path = data_path.string();
    options.require_manifest = true;
    CHECK(load_dataset(options, report).token == "NODATA:manifest-path-unset");

    options.require_manifest = false;
    options.manifest_path = manifest_path.string();
    StatusToken token = load_dataset(options, report);
    CHECK_MSG(token.ok(), token.token + " " + token.detail);
    CHECK(report.record_count == 2);
    CHECK(report.manifest_present);
    CHECK(report.bytes_read == jsonl.size());

    Record record;
    CHECK(read_record(data_path.string(), report.index.records[1], record).ok());
    CHECK(record.record_id == "rec-2");
    RecordMeta tampered = report.index.records[1];
    tampered.line_bytes += 1;
    CHECK(read_record(data_path.string(), tampered, record).token == "RED:record-tamper");
    tampered = report.index.records[1];
    tampered.byte_offset = 0;
    CHECK(read_record(data_path.string(), tampered, record).token == "RED:record-tamper");

    options.expected_manifest_sha256 = zeros();
    CHECK(load_dataset(options, report).token == "RED:tamper");
    options.expected_manifest_sha256.clear();
}

} // namespace

int main() {
    std::printf("distill_loader synthetic fixtures: classical CPU only, no quantum claim\n");
    test_sha256();
    test_json_strictness();
    test_record_roundtrip();
    test_manifest_roundtrip();
    test_valid_dataset_and_receipt();
    test_deterministic_batches();
    test_sharding();
    test_curriculum_ordering();
    test_packing_and_masks();
    test_record_exceeds_budget();
    test_resume_checkpoint();
    test_rejections();
    test_absence_and_skips();
    test_file_loader_and_read_record();
    std::printf("distill_loader: %d passed, %d failed\n", g_runner.passed, g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
