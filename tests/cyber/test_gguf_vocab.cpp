// Standalone synthetic C++17 deterministic unit suite for:
//   cyber_llama::gguf_vocab (bounded GGUF tokenizer-metadata -> token_codec
//   vocabulary/BPE adapter prototype)
//
// Synthetic GGUF byte fixtures are built locally; no external tokenizer
// library, model loader, llama/ggml symbol or GPU is used. The optional final
// section reads tokenizer metadata only (never tensor payload) from five
// in-repo vocab GGUFs and prints OBSERVED lines; when a file is absent it
// reports NODATA:file-absent. Zero external test framework dependencies.

#include "cyber_llama/gguf_probe.hpp"
#include "cyber_llama/gguf_vocab.hpp"
#include "cyber_llama/token_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using cyber_llama::gguf_probe::GgufType;
using cyber_llama::gguf_probe::ProbeLimits;
using cyber_llama::gguf_probe::ProbeResult;
using cyber_llama::gguf_probe::ProbeStatus;
using cyber_llama::gguf_vocab::AdapterLimits;
using cyber_llama::gguf_vocab::AdapterReceipt;
using cyber_llama::gguf_vocab::AdapterResult;
using cyber_llama::gguf_vocab::AdapterStatus;
using cyber_llama::gguf_vocab::ExtractResult;
using cyber_llama::gguf_vocab::TokenizerMetadata;
using cyber_llama::gguf_vocab::VocabKind;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

bool has_prefix(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!(digit || lower)) return false;
    }
    return true;
}

std::vector<std::string> byte_token_texts() {
    std::vector<std::string> out;
    out.reserve(256u);
    for (unsigned i = 0; i < 256u; ++i) {
        out.push_back(cyber_llama::gguf_vocab::byte_token_text(static_cast<uint8_t>(i)));
    }
    return out;
}

std::vector<int32_t> byte_token_types(int32_t type) {
    return std::vector<int32_t>(256u, type);
}

void append(std::vector<std::string> & dst, const std::vector<std::string> & src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

void append(std::vector<int32_t> & dst, const std::vector<int32_t> & src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

// ---------------------------------------------------------------------------
// Synthetic GGUF fixture builders
// ---------------------------------------------------------------------------

struct Buf {
    std::vector<uint8_t> b;

    void raw(const void * p, size_t n) {
        if (n == 0) return;
        const uint8_t * c = static_cast<const uint8_t *>(p);
        b.insert(b.end(), c, c + n);
    }
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) {
        for (unsigned i = 0; i < 4; ++i) u8(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
    void u64(uint64_t v) {
        for (unsigned i = 0; i < 8; ++i) u8(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void str(const std::string & s) {
        u64(s.size());
        raw(s.data(), s.size());
    }
};

struct Meta {
    Buf body;
    uint64_t count = 0;

    void key(const std::string & k) {
        body.str(k);
        ++count;
    }
    void add_str(const std::string & k, const std::string & v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::String));
        body.str(v);
    }
    void add_u32(const std::string & k, uint32_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::UInt32));
        body.u32(v);
    }
    void add_i32(const std::string & k, int32_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Int32));
        body.i32(v);
    }
    void add_f32(const std::string & k, float v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Float32));
        body.f32(v);
    }
    void add_u64(const std::string & k, uint64_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::UInt64));
        body.u64(v);
    }
    void begin_array(const std::string & k, uint32_t elem_type, uint64_t len) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Array));
        body.u32(elem_type);
        body.u64(len);
    }
    void add_str_array(const std::string & k, const std::vector<std::string> & vals) {
        begin_array(k, static_cast<uint32_t>(GgufType::String), vals.size());
        for (const auto & s : vals) body.str(s);
    }
    void add_i32_array(const std::string & k, const std::vector<int32_t> & vals) {
        begin_array(k, static_cast<uint32_t>(GgufType::Int32), vals.size());
        for (int32_t v : vals) body.i32(v);
    }
    void add_f32_array(const std::string & k, const std::vector<float> & vals) {
        begin_array(k, static_cast<uint32_t>(GgufType::Float32), vals.size());
        for (float v : vals) body.f32(v);
    }
};

void write_nested_array(Buf & b, uint32_t levels) {
    if (levels <= 1u) {
        b.u32(static_cast<uint32_t>(GgufType::UInt8));
        b.u64(1);
        b.u8(5);
    } else {
        b.u32(static_cast<uint32_t>(GgufType::Array));
        b.u64(1);
        write_nested_array(b, levels - 1u);
    }
}

void add_nested_array(Meta & m, const std::string & k, uint32_t levels) {
    m.key(k);
    m.body.u32(static_cast<uint32_t>(GgufType::Array));
    write_nested_array(m.body, levels);
}

std::vector<uint8_t> make_gguf(const Meta & m, uint32_t version = 3u,
                              uint64_t tensor_count = 0u) {
    Buf out;
    out.raw("GGUF", 4);
    out.u32(version);
    out.u64(tensor_count);
    out.u64(m.count);
    out.raw(m.body.b.data(), m.body.b.size());
    return out.b;
}

// Full tokenizer fixture mirrored into both a metadata struct and GGUF bytes.
struct TokenizerFixture {
    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    uint32_t bos = 0;
    uint32_t eos = 0;
    uint32_t pad = 0;
    uint32_t unk = 0;
    bool has_pad = false;
    bool has_unk = false;
    std::string model = "llama";

    TokenizerMetadata metadata() const {
        TokenizerMetadata md;
        md.tokens = tokens;
        md.scores = scores;
        md.token_types = token_types;
        md.merges = merges;
        md.bos_token_id = bos;
        md.eos_token_id = eos;
        if (has_pad) md.pad_token_id = pad;
        if (has_unk) md.unk_token_id = unk;
        md.model_type = model;
        return md;
    }

    std::vector<uint8_t> gguf() const {
        Meta m;
        m.add_str("general.architecture", "llama");
        m.add_str("tokenizer.ggml.model", model);
        m.add_str_array("tokenizer.ggml.tokens", tokens);
        if (!scores.empty()) m.add_f32_array("tokenizer.ggml.scores", scores);
        if (!token_types.empty()) m.add_i32_array("tokenizer.ggml.token_type", token_types);
        if (!merges.empty()) m.add_str_array("tokenizer.ggml.merges", merges);
        m.add_u32("tokenizer.ggml.bos_token_id", bos);
        m.add_u32("tokenizer.ggml.eos_token_id", eos);
        if (has_pad) m.add_u32("tokenizer.ggml.padding_token_id", pad);
        if (has_unk) m.add_u32("tokenizer.ggml.unknown_token_id", unk);
        // Unrelated values (including a nested array) must be skipped.
        add_nested_array(m, "test.nested", 3u);
        m.add_u64("test.u64", 0x1122334455667788ULL);
        m.add_str("general.name", "synthetic-tokenizer");
        return make_gguf(m);
    }
};

TokenizerFixture greedy_fixture() {
    TokenizerFixture f;
    f.tokens = {"hello", "world", " ", "!", "hell"};
    f.model = "word";
    f.bos = 0;
    f.eos = 1;
    return f;
}

TokenizerFixture bpe_fixture() {
    TokenizerFixture f;
    f.tokens = {"a", "b", "c", "ab", "abc"};
    f.token_types = {1, 1, 1, 1, 1};
    f.merges = {"a b", "ab c"};
    f.model = "gpt2";
    f.bos = 0;
    f.eos = 1;
    return f;
}

TokenizerFixture sentencepiece_fixture() {
    TokenizerFixture f;
    f.tokens = {"<unk>", "<s>", "</s>", "hello", "\xE2\x96\x81hello"};
    append(f.tokens, byte_token_texts());
    f.scores.assign(f.tokens.size(), 0.0f);
    f.scores[0] = -10.0f;
    f.scores[3] = -1.0f;
    f.token_types = {2, 3, 3, 1, 1};
    append(f.token_types, byte_token_types(6));
    f.model = "llama";
    f.bos = 1;
    f.eos = 2;
    f.unk = 0;
    f.has_unk = true;
    return f;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_status_and_type_mapping() {
    using namespace cyber_llama::gguf_vocab;
    using cyber_llama::token_codec::TokenType;

    CHECK(std::string(adapter_status_name(AdapterStatus::Ok)) == "Ok");
    CHECK(std::string(adapter_status_reason(AdapterStatus::Ok)) == "OK");
    CHECK(std::string(adapter_status_reason(AdapterStatus::NoData)) ==
          "NODATA:missing");
    CHECK(has_prefix(adapter_status_reason(AdapterStatus::MalformedMerge), "RED:"));
    CHECK(std::string(vocab_kind_name(VocabKind::Bpe)) == "bpe");
    CHECK(std::string(vocab_kind_name(VocabKind::SentencePiece)) == "sentencepiece");

    TokenType t = TokenType::Unused;
    CHECK(gguf_token_type_name(1) != nullptr);
    CHECK(std::string(gguf_token_type_name(6)) == "BYTE");
    CHECK(gguf_token_type_name(0) == nullptr);
    CHECK(gguf_token_type_name(7) == nullptr);

    CHECK(map_gguf_token_type(1, &t) && t == TokenType::Normal);
    CHECK(map_gguf_token_type(2, &t) && t == TokenType::Control);
    CHECK(map_gguf_token_type(3, &t) && t == TokenType::Control);
    CHECK(map_gguf_token_type(4, &t) && t == TokenType::Control);
    CHECK(map_gguf_token_type(5, &t) && t == TokenType::Unused);
    CHECK(map_gguf_token_type(6, &t) && t == TokenType::Byte);
    CHECK(!map_gguf_token_type(0, &t));
    CHECK(!map_gguf_token_type(7, &t));

    uint8_t b = 0;
    CHECK(byte_token_text(0x00) == "<0x00>");
    CHECK(byte_token_text(0xAB) == "<0xAB>");
    CHECK(parse_byte_token_text("<0xAB>", &b) && b == 0xABu);
    CHECK(!parse_byte_token_text("<0xab>", &b)); // canonical spelling is uppercase
    CHECK(!parse_byte_token_text("<171>", &b));
    CHECK(!parse_byte_token_text("", &b));

    std::string reason;
    CHECK(validate_adapter_limits(AdapterLimits{}, &reason));
    CHECK(reason == "OK");
    AdapterLimits bad;
    bad.max_tokens = 0;
    CHECK(!validate_adapter_limits(bad, &reason));
    CHECK(has_prefix(reason, "RED:"));
}

void test_extract_valid_and_skip() {
    const TokenizerFixture f = sentencepiece_fixture();
    const std::vector<uint8_t> bytes = f.gguf();
    const ExtractResult er = cyber_llama::gguf_vocab::extract_tokenizer_metadata(bytes);

    CHECK_MSG(er.ok(), er.reason + " " + er.detail);
    CHECK(er.status == AdapterStatus::Ok);
    CHECK(er.reason == "OK");
    CHECK(er.metadata.tokens.size() == f.tokens.size());
    CHECK(er.metadata.scores.size() == f.scores.size());
    CHECK(er.metadata.token_types.size() == f.token_types.size());
    CHECK(er.metadata.merges.empty());
    CHECK(er.metadata.model_type.has_value() && *er.metadata.model_type == "llama");
    CHECK(er.metadata.bos_token_id.has_value() && *er.metadata.bos_token_id == 1u);
    CHECK(er.metadata.eos_token_id.has_value() && *er.metadata.eos_token_id == 2u);
    CHECK(!er.metadata.pad_token_id.has_value());
    CHECK(er.metadata.unk_token_id.has_value() && *er.metadata.unk_token_id == 0u);
    CHECK(er.metadata_kv_count > 0);
    CHECK(er.bytes_consumed > 0);

    // BPE merges round-trip through the extractor.
    const TokenizerFixture bf = bpe_fixture();
    const ExtractResult ber =
            cyber_llama::gguf_vocab::extract_tokenizer_metadata(bf.gguf());
    CHECK_MSG(ber.ok(), ber.reason + " " + ber.detail);
    CHECK(ber.metadata.merges.size() == 2u);
    CHECK(ber.metadata.merges[0] == "a b");
    CHECK(ber.metadata.merges[1] == "ab c");

    // Empty metadata table: extraction succeeds, adaptation is typed absent.
    Meta empty;
    const ExtractResult eer =
            cyber_llama::gguf_vocab::extract_tokenizer_metadata(make_gguf(empty));
    CHECK(eer.ok());
    CHECK(eer.metadata.tokens.empty());
    const AdapterResult ar =
            cyber_llama::gguf_vocab::adapt_tokenizer_metadata(eer.metadata);
    CHECK(ar.status == AdapterStatus::NoData);
    CHECK(ar.reason == "NODATA:tokens-absent");
}

void test_extract_errors_and_limits() {
    using cyber_llama::gguf_vocab::extract_tokenizer_metadata;

    // Bad magic.
    {
        std::vector<uint8_t> bad = {'G', 'G', 'U', 'X', 3, 0, 0, 0};
        const ExtractResult r = extract_tokenizer_metadata(bad);
        CHECK(r.status == AdapterStatus::BadMagic);
        CHECK(r.reason == "RED:bad-magic");
    }
    // Truncated header.
    {
        const std::vector<uint8_t> tiny = {'G', 'G', 'U', 'F', 3, 0};
        const ExtractResult r = extract_tokenizer_metadata(tiny);
        CHECK(r.status == AdapterStatus::Truncated);
        CHECK(r.reason == "RED:truncated");
    }
    // Unsupported version.
    {
        Meta m;
        m.add_str("tokenizer.ggml.model", "llama");
        const ExtractResult r = extract_tokenizer_metadata(make_gguf(m, 1u));
        CHECK(r.status == AdapterStatus::UnsupportedVersion);
        CHECK(r.reason == "RED:unsupported-version");
    }
    // kv-count limit.
    {
        Meta m;
        m.add_str("general.architecture", "llama");
        m.add_str("general.name", "over-limit");
        AdapterLimits limits;
        limits.max_kv_count = 1;
        const ExtractResult r = extract_tokenizer_metadata(make_gguf(m), limits);
        CHECK(r.status == AdapterStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }
    // Declared kv count larger than the bytes present.
    {
        Meta m;
        m.add_str("general.architecture", "llama");
        std::vector<uint8_t> bytes = make_gguf(m);
        // Rewrite kv-count (offset 16) to 2 while only one entry exists.
        const uint64_t two = 2u;
        for (unsigned i = 0; i < 8; ++i) {
            bytes[16u + i] = static_cast<uint8_t>((two >> (8u * i)) & 0xffu);
        }
        const ExtractResult r = extract_tokenizer_metadata(bytes);
        CHECK(r.status == AdapterStatus::Truncated);
    }
    // Metadata byte limit.
    {
        const TokenizerFixture f = greedy_fixture();
        AdapterLimits limits;
        limits.max_metadata_bytes = 8;
        const ExtractResult r = extract_tokenizer_metadata(f.gguf(), limits);
        CHECK(r.status == AdapterStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }
    // Token count limit at extraction time.
    {
        const TokenizerFixture f = greedy_fixture();
        AdapterLimits limits;
        limits.max_tokens = 2;
        const ExtractResult r = extract_tokenizer_metadata(f.gguf(), limits);
        CHECK(r.status == AdapterStatus::LimitExceeded);
    }
    // Per-token byte limit.
    {
        const TokenizerFixture f = greedy_fixture();
        AdapterLimits limits;
        limits.max_token_bytes = 2;
        const ExtractResult r = extract_tokenizer_metadata(f.gguf(), limits);
        CHECK(r.status == AdapterStatus::LimitExceeded);
    }
    // Unsupported metadata type.
    {
        Meta m;
        m.key("test.weird");
        m.body.u32(99u);
        const ExtractResult r = extract_tokenizer_metadata(make_gguf(m));
        CHECK(r.status == AdapterStatus::UnsupportedType);
        CHECK(r.reason == "RED:unsupported-type");
    }
    // Token array declared as a string: rejected without misparsing.
    {
        Meta m;
        m.add_str("tokenizer.ggml.tokens", "not-an-array");
        const ExtractResult r = extract_tokenizer_metadata(make_gguf(m));
        CHECK(r.status == AdapterStatus::MalformedMetadata);
        CHECK(r.reason == "RED:malformed-metadata");
    }
    // Excessive array nesting is bounded.
    {
        Meta m;
        add_nested_array(m, "test.deep", 40u);
        const ExtractResult r = extract_tokenizer_metadata(make_gguf(m));
        CHECK(r.status == AdapterStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }
    // Invalid limits fail closed.
    {
        AdapterLimits limits;
        limits.max_metadata_bytes = 0;
        const ExtractResult r = extract_tokenizer_metadata(
                std::vector<uint8_t>{}, limits);
        CHECK(r.status == AdapterStatus::InvalidArgument);
        CHECK(r.reason == "RED:invalid-argument");
    }
}

void test_adapt_greedy() {
    const TokenizerFixture f = greedy_fixture();
    const AdapterResult ar =
            cyber_llama::gguf_vocab::adapt_tokenizer_metadata(f.metadata());
    CHECK_MSG(ar.ok(), ar.reason + " " + ar.detail);
    CHECK(ar.kind == VocabKind::Word);
    CHECK(ar.model_type == "word");
    CHECK(ar.vocab.size() == f.tokens.size());
    CHECK(ar.merges.empty());
    CHECK(ar.special.bos.has_value() && *ar.special.bos == 0u);
    CHECK(ar.special.eos.has_value() && *ar.special.eos == 1u);
    CHECK(!ar.special.pad.has_value());
    CHECK(!ar.special.unk.has_value());
    CHECK(ar.receipt.token_count == f.tokens.size());
    CHECK(ar.receipt.merge_count == 0);
    CHECK(is_hex64(ar.receipt.sha256));
    CHECK(contains(ar.receipt.canonical_json,
                   "\"format\":\"cyber_llama.gguf_vocab.v1\""));
    CHECK(contains(ar.receipt.canonical_json, "\"model_type\":\"word\""));
    CHECK(contains(ar.receipt.canonical_json, "\"pad\":\"NODATA:unset\""));

    const auto rr = cyber_llama::gguf_vocab::encode_decode_roundtrip(
            ar, "hello world!");
    CHECK_MSG(rr.ok(), rr.reason + " " + rr.detail);
    CHECK(rr.decoded == "hello world!");
    CHECK(!rr.tokens.empty());
    CHECK(rr.consumed_bytes == 12u);
}

void test_adapt_bpe_roundtrip() {
    using cyber_llama::token_codec::CodecMode;
    using cyber_llama::token_codec::TokenizerConfig;

    const TokenizerFixture f = bpe_fixture();
    const AdapterResult ar =
            cyber_llama::gguf_vocab::adapt_tokenizer_metadata(f.metadata());
    CHECK_MSG(ar.ok(), ar.reason + " " + ar.detail);
    CHECK(ar.kind == VocabKind::Bpe);
    CHECK(ar.merges.size() == 2u);
    CHECK(ar.merges[0].rank == 0u);
    CHECK(ar.merges[1].rank == 1u);
    CHECK(ar.receipt.merge_count == 2u);
    CHECK(contains(ar.receipt.canonical_json, "\"merges\":["));

    TokenizerConfig config;
    config.mode = CodecMode::BpeMergeRank;
    const auto rr = cyber_llama::gguf_vocab::encode_decode_roundtrip(ar, "abc", config);
    CHECK_MSG(rr.ok(), rr.reason + " " + rr.detail);
    CHECK(rr.decoded == "abc");
    CHECK(rr.tokens.size() == 1u);
    CHECK(rr.tokens[0] == 4u); // "abc"

    const auto rr2 = cyber_llama::gguf_vocab::encode_decode_roundtrip(ar, "ab", config);
    CHECK_MSG(rr2.ok(), rr2.reason + " " + rr2.detail);
    CHECK(rr2.tokens.size() == 1u && rr2.tokens[0] == 3u); // "ab"

    // No base token for 'z' and no byte fallback in this vocabulary.
    const auto bad = cyber_llama::gguf_vocab::encode_decode_roundtrip(ar, "z", config);
    CHECK(!bad.ok());
    CHECK(bad.reason == "RED:missing-byte-fallback");
}

void test_adapt_sentencepiece_byte_fallback() {
    using cyber_llama::token_codec::TokenizerConfig;

    const TokenizerFixture f = sentencepiece_fixture();
    const AdapterResult ar =
            cyber_llama::gguf_vocab::adapt_tokenizer_metadata(f.metadata());
    CHECK_MSG(ar.ok(), ar.reason + " " + ar.detail);
    CHECK(ar.kind == VocabKind::SentencePiece);
    CHECK(ar.has_byte_fallback);
    CHECK(ar.has_complete_byte_fallback);
    CHECK(ar.receipt.byte_tokens_present == 256u);
    CHECK(ar.receipt.has_complete_byte_fallback);
    CHECK(ar.receipt.bpe_base_bytes_present == 256u);
    CHECK(ar.special.unk.has_value() && *ar.special.unk == 0u);

    const auto rr = cyber_llama::gguf_vocab::encode_decode_roundtrip(ar, "hello");
    CHECK_MSG(rr.ok(), rr.reason + " " + rr.detail);
    CHECK(rr.decoded == "hello");
    CHECK(rr.tokens.size() == 1u && rr.tokens[0] == 3u);

    // Arbitrary UTF-8 and raw bytes round-trip through byte fallback.
    const std::string utf8 = "caf\xC3\xA9 \xE2\x9C\x93";
    const auto rru = cyber_llama::gguf_vocab::encode_decode_roundtrip(ar, utf8);
    CHECK_MSG(rru.ok(), rru.reason + " " + rru.detail);
    CHECK(rru.decoded == utf8);

    const std::string raw = "\x00\x01\xFF\x80";
    const auto rrr = cyber_llama::gguf_vocab::encode_decode_roundtrip(ar, raw);
    CHECK_MSG(rrr.ok(), rrr.reason + " " + rrr.detail);
    CHECK(rrr.decoded == raw);

    // Strict UTF-8 input rejects the incomplete sequence.
    TokenizerConfig strict;
    strict.strict_utf8_input = true;
    const auto rrs = cyber_llama::gguf_vocab::encode_decode_roundtrip(
            ar, std::string("\x80"), strict);
    CHECK(!rrs.ok());

    // Control tokens are parsed atomically and survive the roundtrip.
    const auto rrc = cyber_llama::gguf_vocab::encode_decode_roundtrip(
            ar, "hello<s>hello");
    CHECK_MSG(rrc.ok(), rrc.reason + " " + rrc.detail);
    CHECK(rrc.decoded == "hello<s>hello");
    CHECK(rrc.tokens.size() == 3u);

    // Requiring complete fallback passes here and fails on a partial vocab.
    AdapterLimits require_complete;
    require_complete.require_complete_byte_fallback = true;
    CHECK(cyber_llama::gguf_vocab::adapt_tokenizer_metadata(
                  f.metadata(), require_complete).ok());

    TokenizerMetadata partial = f.metadata();
    partial.tokens.resize(5u + 10u);
    partial.scores.resize(partial.tokens.size());
    partial.token_types.resize(partial.tokens.size());
    const AdapterResult pr = cyber_llama::gguf_vocab::adapt_tokenizer_metadata(
            partial, require_complete);
    CHECK(pr.status == AdapterStatus::ByteCoverage);
    CHECK(pr.reason == "RED:byte-coverage");
}

void test_adapt_validation_errors() {
    using namespace cyber_llama::gguf_vocab;

    const TokenizerFixture base = greedy_fixture();

    // Empty vocabulary is typed absence.
    {
        TokenizerMetadata md;
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::NoData);
        CHECK(r.reason == "NODATA:tokens-absent");
    }
    // A present but empty tokens array is distinguished from absence.
    {
        TokenizerMetadata md;
        md.tokens_present = true;
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::NoData);
        CHECK(r.reason == "NODATA:empty-vocab");
    }
    // Length mismatches.
    {
        TokenizerMetadata md = base.metadata();
        md.scores = {0.0f};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::LengthMismatch);
        CHECK(r.reason == "RED:length-mismatch");
    }
    {
        TokenizerMetadata md = base.metadata();
        md.token_types = {1};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::LengthMismatch);
    }
    {
        TokenizerMetadata md = base.metadata();
        md.ids = {0u, 1u};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::LengthMismatch);
    }
    // Duplicate ids (explicit ids only; GGUF index ids are unique).
    {
        TokenizerMetadata md = base.metadata();
        md.ids = {0u, 0u, 2u, 3u, 4u};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::DuplicateId);
        CHECK(r.reason == "RED:duplicate-id");
    }
    // Bad token type.
    {
        TokenizerMetadata md = base.metadata();
        md.token_types.assign(md.tokens.size(), 1);
        md.token_types[2] = 0;
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::BadTokenType);
        CHECK(r.reason == "RED:bad-token-type");
    }
    {
        TokenizerMetadata md = base.metadata();
        md.token_types.assign(md.tokens.size(), 1);
        md.token_types[2] = 7;
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::BadTokenType);
    }
    // Invalid UTF-8 in a Normal token is rejected by token_codec.
    {
        TokenizerMetadata md;
        md.tokens = {"ok", "\xFF"};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::VocabRejected);
        CHECK(has_prefix(r.reason, "RED:"));
    }
    // Non-finite score.
    {
        TokenizerMetadata md = base.metadata();
        md.scores.assign(md.tokens.size(), 0.0f);
        md.scores[1] = std::numeric_limits<float>::quiet_NaN();
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::MalformedMetadata);
        CHECK(r.reason == "RED:malformed-metadata");
    }
    // Model type must be valid UTF-8.
    {
        TokenizerMetadata md = base.metadata();
        md.model_type = std::string("\xFF");
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::MalformedMetadata);
        CHECK(r.reason == "RED:malformed-metadata");
    }
    // Byte token not spelled canonically.
    {
        TokenizerMetadata md;
        md.tokens = {"<0xff>"};
        md.token_types = {6};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::BadTokenType);
        CHECK(r.reason == "RED:bad-token-type");
    }
    // Duplicate byte value.
    {
        TokenizerMetadata md;
        md.tokens = {"<0x41>", "<0x41>"};
        md.token_types = {6, 6};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::ByteCoverage);
        CHECK(r.reason == "RED:byte-coverage");
    }
    // Special id outside the vocabulary.
    {
        TokenizerMetadata md = base.metadata();
        md.eos_token_id = 999u;
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::InvalidTokenId);
        CHECK(r.reason == "RED:invalid-token-id");
    }
    // Unresolved merge.
    {
        TokenizerMetadata md = bpe_fixture().metadata();
        md.merges = {"a zzz"};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::MalformedMerge);
        CHECK(r.reason == "RED:malformed-merge");
    }
    // Duplicate merge pair.
    {
        TokenizerMetadata md = bpe_fixture().metadata();
        md.merges = {"a b", "a b"};
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::MalformedMerge);
    }
    // Merge whose merged token is not Normal.
    {
        TokenizerMetadata md = bpe_fixture().metadata();
        md.token_types[4] = 3; // "abc" becomes Control
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.status == AdapterStatus::MalformedMerge);
    }
    // Explicit limits.
    {
        TokenizerMetadata md = base.metadata();
        AdapterLimits limits;
        limits.max_tokens = 2;
        const AdapterResult r = adapt_tokenizer_metadata(md, limits);
        CHECK(r.status == AdapterStatus::LimitExceeded);
    }
    {
        TokenizerMetadata md = bpe_fixture().metadata();
        AdapterLimits limits;
        limits.max_merges = 1;
        const AdapterResult r = adapt_tokenizer_metadata(md, limits);
        CHECK(r.status == AdapterStatus::LimitExceeded);
    }
    {
        TokenizerMetadata md = base.metadata();
        AdapterLimits limits;
        limits.max_token_bytes = 2;
        const AdapterResult r = adapt_tokenizer_metadata(md, limits);
        CHECK(r.status == AdapterStatus::LimitExceeded);
    }
    // Invalid limits.
    {
        TokenizerMetadata md = base.metadata();
        AdapterLimits limits;
        limits.max_merges = 0;
        const AdapterResult r = adapt_tokenizer_metadata(md, limits);
        CHECK(r.status == AdapterStatus::InvalidArgument);
    }
    // Empty model type is malformed; absent model type is typed in the receipt.
    {
        TokenizerMetadata md = base.metadata();
        md.model_type = std::string{};
        CHECK(adapt_tokenizer_metadata(md).status == AdapterStatus::MalformedMetadata);
    }
    {
        TokenizerMetadata md = base.metadata();
        md.model_type.reset();
        const AdapterResult r = adapt_tokenizer_metadata(md);
        CHECK(r.ok());
        CHECK(r.kind == VocabKind::Greedy);
        CHECK(contains(r.receipt.canonical_json, "\"model_type\":\"NODATA:model-type\""));
    }
    // bos == eos is allowed (real vocabularies do it).
    {
        TokenizerMetadata md = base.metadata();
        md.eos_token_id = md.bos_token_id;
        CHECK(adapt_tokenizer_metadata(md).ok());
    }
}

void test_probe_bridge() {
    using namespace cyber_llama::gguf_vocab;

    // Small vocabulary: the bounded probe stores every element, so the bridge
    // can adapt it.
    const TokenizerFixture small = greedy_fixture();
    ProbeLimits plimits;
    plimits.max_stored_array_elements = 4096;
    const ProbeResult probe =
            cyber_llama::gguf_probe::probe_buffer(small.gguf(), plimits);
    CHECK(probe.status == ProbeStatus::Ok);
    const AdapterResult ar = adapt_probe(probe);
    CHECK_MSG(ar.ok(), ar.reason + " " + ar.detail);
    CHECK(ar.vocab.size() == small.tokens.size());

    // 300 tokens exceed the default stored-array prefix: typed NODATA.
    TokenizerFixture big = greedy_fixture();
    big.tokens.clear();
    for (uint32_t i = 0; i < 300u; ++i) {
        big.tokens.push_back("t" + std::to_string(i));
    }
    const ProbeResult bprobe =
            cyber_llama::gguf_probe::probe_buffer(big.gguf(), ProbeLimits{});
    CHECK(bprobe.status == ProbeStatus::Ok);
    const AdapterResult br = adapt_probe(bprobe);
    CHECK(br.status == AdapterStatus::NoData);
    CHECK(br.reason == "NODATA:bounded-prefix");

    // Probe failure reasons propagate.
    const std::vector<uint8_t> bad = {'G', 'G', 'U', 'X'};
    const ProbeResult bade = cyber_llama::gguf_probe::probe_buffer(bad);
    CHECK(bade.status == ProbeStatus::BadMagic);
    const AdapterResult bar = adapt_probe(bade);
    CHECK(bar.reason == "RED:bad-magic");
    CHECK(contains(bar.detail, "probe:"));

    // Metadata entry with a declared count larger than its stored prefix is
    // rejected rather than silently truncated, even before adaptation.
    ProbeResult synthetic;
    synthetic.status = ProbeStatus::Ok;
    synthetic.reason = "OK";
    cyber_llama::gguf_probe::MetadataEntry e;
    e.key = "tokenizer.ggml.tokens";
    e.value.type = GgufType::Array;
    e.value.array_element_type = static_cast<uint32_t>(GgufType::String);
    e.value.array_count = 3;
    e.value.array_values.resize(2);
    synthetic.metadata.push_back(e);
    const AdapterResult sr = adapt_probe(synthetic);
    CHECK(sr.status == AdapterStatus::NoData);
    CHECK(sr.reason == "NODATA:bounded-prefix");
}

void test_receipt_tamper_determinism() {
    using namespace cyber_llama::gguf_vocab;

    const TokenizerFixture f = bpe_fixture();
    const AdapterResult a = adapt_tokenizer_metadata(f.metadata());
    const AdapterResult b = adapt_tokenizer_metadata(f.metadata());
    CHECK(a.ok() && b.ok());
    CHECK(a.receipt.sha256 == b.receipt.sha256);
    CHECK(a.receipt.canonical_json == b.receipt.canonical_json);
    CHECK(a.vocab.sha256() == b.vocab.sha256());

    std::string reason;
    std::string detail;
    CHECK(verify_adapter_receipt(a, a.receipt, &reason, &detail));
    CHECK(reason == "OK");

    AdapterReceipt tampered = a.receipt;
    tampered.sha256[0] = (tampered.sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_adapter_receipt(a, tampered, &reason, &detail));
    CHECK(reason == "RED:tamper");
    CHECK(detail == "sha256");

    AdapterReceipt tampered_count = a.receipt;
    tampered_count.token_count += 1u;
    CHECK(!verify_adapter_receipt(a, tampered_count, &reason, &detail));
    CHECK(reason == "RED:tamper");
    CHECK(detail == "token_count");

    AdapterReceipt tampered_base = a.receipt;
    tampered_base.bpe_base_bytes_present += 1u;
    CHECK(!verify_adapter_receipt(a, tampered_base, &reason, &detail));
    CHECK(detail == "bpe_base_bytes_present");

    AdapterResult altered = a;
    altered.merges[0].rank = 99u;
    CHECK(!verify_adapter_receipt(altered, a.receipt, &reason, &detail));
    CHECK(reason == "RED:tamper");

    // A failed adapter cannot produce a valid receipt.
    AdapterResult empty;
    CHECK(!verify_adapter_receipt(empty, a.receipt, &reason, &detail));
    CHECK(detail == "invalid-adapter");
}

// ---------------------------------------------------------------------------
// Optional OBSERVED section over in-repo vocab GGUFs (metadata only)
// ---------------------------------------------------------------------------

bool read_file_bounded(const std::string & path, size_t cap,
                       std::vector<uint8_t> * out, uint64_t * file_size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    out->clear();
    char chunk[65536];
    uint64_t total = 0;
    while (in && out->size() < cap) {
        const size_t want = std::min(sizeof(chunk), cap - out->size());
        in.read(chunk, static_cast<std::streamsize>(want));
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        total += static_cast<uint64_t>(got);
        out->insert(out->end(), chunk, chunk + got);
    }
    if (file_size != nullptr) {
        // Continue counting without retaining payload.
        while (in) {
            in.read(chunk, sizeof(chunk));
            const std::streamsize got = in.gcount();
            if (got <= 0) break;
            total += static_cast<uint64_t>(got);
        }
        *file_size = total;
    }
    return true;
}

std::string find_model_path(const std::string & name) {
    const char * prefixes[] = {"models/", "../models/", "../../models/",
                               "../../../models/"};
    for (const char * prefix : prefixes) {
        const std::string candidate = std::string(prefix) + name;
        std::ifstream in(candidate, std::ios::binary);
        if (in) {
            return candidate;
        }
    }
    return std::string();
}

void test_local_gguf_observed() {
    using namespace cyber_llama::gguf_vocab;

    const char * names[] = {
        "ggml-vocab-gpt-2.gguf",
        "ggml-vocab-llama-spm.gguf",
        "ggml-vocab-qwen2.gguf",
        "ggml-vocab-bert-bge.gguf",
        "ggml-vocab-phi-3.gguf",
    };

    for (const char * name : names) {
        const std::string path = find_model_path(name);
        if (path.empty()) {
            std::printf("OBSERVED %s: NODATA:file-absent\n", name);
            continue;
        }
        std::vector<uint8_t> bytes;
        uint64_t file_size = 0;
        if (!read_file_bounded(path, kHardMaxMetadataBytes + 24u, &bytes, &file_size)) {
            std::printf("OBSERVED %s: NODATA:io-error\n", name);
            continue;
        }
        const ExtractResult er = extract_tokenizer_metadata(bytes);
        CHECK_MSG(er.ok(), std::string(name) + ": " + er.reason + " " + er.detail);
        if (!er.ok()) {
            std::printf("OBSERVED %s: %s %s\n", name, er.reason.c_str(),
                        er.detail.c_str());
            continue;
        }
        const AdapterResult ar = adapt_tokenizer_metadata(er.metadata);
        CHECK_MSG(ar.ok(), std::string(name) + ": " + ar.reason + " " + ar.detail);
        if (!ar.ok()) {
            std::printf("OBSERVED %s: %s %s\n", name, ar.reason.c_str(),
                        ar.detail.c_str());
            continue;
        }
        const auto rr = encode_decode_roundtrip(ar, "hello");
        const auto rru = encode_decode_roundtrip(ar, "caf\xC3\xA9 \xE2\x9C\x93");
        std::printf("OBSERVED %s file=%llu tokens=%zu model=%s kind=%s merges=%zu "
                    "byte_tokens=%u complete_byte_fallback=%d bpe_base_bytes=%u "
                    "bos=%d eos=%d pad=%d unk=%d roundtrip_hello=%s roundtrip_utf8=%s\n",
                    name, static_cast<unsigned long long>(file_size),
                    er.metadata.tokens.size(),
                    ar.model_type.empty() ? "NODATA:model-type" : ar.model_type.c_str(),
                    vocab_kind_name(ar.kind), ar.merges.size(),
                    ar.receipt.byte_tokens_present,
                    ar.receipt.has_complete_byte_fallback ? 1 : 0,
                    ar.receipt.bpe_base_bytes_present,
                    ar.special.bos.has_value() ? static_cast<int>(*ar.special.bos) : -1,
                    ar.special.eos.has_value() ? static_cast<int>(*ar.special.eos) : -1,
                    ar.special.pad.has_value() ? static_cast<int>(*ar.special.pad) : -1,
                    ar.special.unk.has_value() ? static_cast<int>(*ar.special.unk) : -1,
                    rr.ok() ? "OK" : rr.reason.c_str(),
                    rru.ok() ? "OK" : rru.reason.c_str());
        // When a vocabulary declares a complete byte fallback, an arbitrary
        // UTF-8 roundtrip must succeed; BPE base-token coverage is reported
        // rather than asserted (token_codec seeds BPE from single-byte or byte
        // tokens only).
        if (ar.has_complete_byte_fallback) {
            CHECK_MSG(rru.ok(), std::string(name) + ": " + rru.reason);
        }
    }
}

} // namespace

int main() {
    std::printf("test_gguf_vocab (SYNTHETIC fixtures + optional OBSERVED local GGUF metadata)\n");
    test_status_and_type_mapping();
    test_extract_valid_and_skip();
    test_extract_errors_and_limits();
    test_adapt_greedy();
    test_adapt_bpe_roundtrip();
    test_adapt_sentencepiece_byte_fallback();
    test_adapt_validation_errors();
    test_probe_bridge();
    test_receipt_tamper_determinism();
    test_local_gguf_observed();

    std::printf("test_gguf_vocab: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
