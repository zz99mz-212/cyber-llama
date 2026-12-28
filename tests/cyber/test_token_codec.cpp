// Standalone synthetic C++17 deterministic unit suite for:
//   cyber_llama::token_codec (clean-room tokenizer / vocabulary codec prototype)
//
// ALL vocabularies and texts are SYNTHETIC fixtures; no external tokenizer
// library, model file, llama/ggml symbol or GPU is used. Zero external test
// framework dependencies. Classical CPU only; no quantum claims.

#include "cyber_llama/token_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using cyber_llama::token_codec::BpeMerge;
using cyber_llama::token_codec::CodecMode;
using cyber_llama::token_codec::DecodeResult;
using cyber_llama::token_codec::EncodeResult;
using cyber_llama::token_codec::TokenStatus;
using cyber_llama::token_codec::TokenType;
using cyber_llama::token_codec::TokenizerConfig;
using cyber_llama::token_codec::VocabBuildResult;
using cyber_llama::token_codec::VocabEntry;
using cyber_llama::token_codec::VocabLimits;
using cyber_llama::token_codec::VocabReceipt;
using cyber_llama::token_codec::Vocabulary;
using namespace cyber_llama::token_codec;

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

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!(digit || lower)) return false;
    }
    return true;
}

VocabEntry mk(uint32_t id, const std::string & text,
              TokenType type = TokenType::Normal, float score = 0.0f) {
    VocabEntry e;
    e.id = id;
    e.text = text;
    e.score = score;
    e.type = type;
    return e;
}

BpeMerge bm(uint32_t left, uint32_t right, uint32_t merged, uint32_t rank) {
    BpeMerge m;
    m.left = left;
    m.right = right;
    m.merged = merged;
    m.rank = rank;
    return m;
}

void add_byte_tokens(std::vector<VocabEntry> & v, uint32_t base_id) {
    static const char * hex = "0123456789ABCDEF";
    for (uint32_t b = 0; b < 256u; ++b) {
        std::string t = "<0x";
        t.push_back(hex[(b >> 4u) & 0x0Fu]);
        t.push_back(hex[b & 0x0Fu]);
        t.push_back('>');
        v.push_back(mk(base_id + b, t, TokenType::Byte));
    }
}

const uint32_t kMainByteBase = 1000u;
uint32_t main_byte_id(uint8_t b) {
    return kMainByteBase + static_cast<uint32_t>(b);
}

// Synthetic main vocabulary: normal/control/unused/byte entries.
// Normal ids 1..15 and 32; control 20..22; unused 30..31; bytes 1000..1255.
std::vector<VocabEntry> synthetic_main_entries() {
    std::vector<VocabEntry> v;
    v.push_back(mk(1, "a", TokenType::Normal, -0.1f));
    v.push_back(mk(2, "b", TokenType::Normal, -0.2f));
    v.push_back(mk(3, "c", TokenType::Normal, -0.3f));
    v.push_back(mk(4, "d", TokenType::Normal, -0.4f));
    v.push_back(mk(5, "ab", TokenType::Normal, -0.5f));
    v.push_back(mk(6, "bc", TokenType::Normal, -0.6f));
    v.push_back(mk(7, "abc", TokenType::Normal, -0.7f));
    v.push_back(mk(8, "hello", TokenType::Normal, -1.5f));
    v.push_back(mk(9, " world", TokenType::Normal, -2.0f));
    v.push_back(mk(10, "\xC3\xA9", TokenType::Normal, -0.25f));             // é
    v.push_back(mk(11, "\xF0\x9F\x98\x80", TokenType::Normal, -0.35f));     // 😀
    v.push_back(mk(12, "\xE4\xBD\xA0\xE5\xA5\xBD", TokenType::Normal));     // 你好
    v.push_back(mk(13, "a<|s|>b", TokenType::Normal));
    v.push_back(mk(14, "x", TokenType::Normal));
    v.push_back(mk(15, "\xC3\xA9\xF0\x9F\x98\x80", TokenType::Normal));     // é😀
    v.push_back(mk(20, "<|end|>", TokenType::Control));
    v.push_back(mk(21, "<|s|>", TokenType::Control));
    v.push_back(mk(22, "<|", TokenType::Control));
    v.push_back(mk(30, "", TokenType::Unused));
    v.push_back(mk(31, "unused_slot", TokenType::Unused));
    v.push_back(mk(32, "line\nbreak", TokenType::Normal));
    add_byte_tokens(v, kMainByteBase);
    return v;
}

VocabBuildResult build_main() {
    return build_vocabulary(synthetic_main_entries());
}

std::vector<VocabEntry> synthetic_bpe_entries() {
    std::vector<VocabEntry> v;
    v.push_back(mk(100, "ab", TokenType::Normal, -0.1f));
    v.push_back(mk(101, "bc", TokenType::Normal, -0.2f));
    v.push_back(mk(102, "abc", TokenType::Normal, -0.3f));
    v.push_back(mk(200, "\xF0\x9F\x98\x80", TokenType::Normal, -0.4f));
    v.push_back(mk(300, "<|s|>", TokenType::Control));
    add_byte_tokens(v, kMainByteBase);
    return v;
}

bool same_tokens(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b) {
    return a == b;
}

std::string tokens_str(const std::vector<uint32_t> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

// ---------------------------------------------------------------------------
// 1. Build, canonical receipt, determinism, tamper
// ---------------------------------------------------------------------------

void test_build_receipt_tamper() {
    std::printf("  [synthetic] build / canonical receipt / tamper\n");
    VocabBuildResult r = build_main();
    CHECK_MSG(r.ok(), r.detail);
    CHECK(r.status == TokenStatus::Ok);
    CHECK(r.reason == "OK");
    CHECK(r.vocab.valid());
    CHECK(!r.vocab.empty());
    CHECK(r.vocab.size() == 277u);
    CHECK(r.vocab.receipt().entry_count == 277u);
    CHECK(r.vocab.receipt().normal_count == 16u);
    CHECK(r.vocab.receipt().control_count == 3u);
    CHECK(r.vocab.receipt().unused_count == 2u);
    CHECK(r.vocab.receipt().byte_count == 256u);
    CHECK(r.vocab.receipt().byte_tokens_present == 256u);
    CHECK(r.vocab.receipt().has_complete_byte_fallback);
    CHECK(r.vocab.receipt().max_id == 1255u);
    CHECK(r.vocab.has_complete_byte_fallback());
    CHECK(is_hex64(r.vocab.sha256()));
    CHECK(r.vocab.sha256() == r.vocab.receipt().sha256);
    CHECK(r.vocab.canonical_json() == r.vocab.receipt().canonical_json);
    CHECK(contains(r.vocab.canonical_json(), "\"format\":\"cyber_llama.token_codec.v1\""));
    CHECK(contains(r.vocab.canonical_json(), "\"score\":-1.5"));
    CHECK(contains(r.vocab.canonical_json(), "\"type\":\"control\""));
    CHECK(contains(r.vocab.canonical_json(), "line\\nbreak"));
    CHECK(contains(r.vocab.canonical_json(), "\"text\":\"<0x41>\""));

    // Entries are sorted by ascending id.
    const auto & entries = r.vocab.entries();
    bool sorted = true;
    for (size_t i = 1; i < entries.size(); ++i) {
        if (entries[i - 1].id >= entries[i].id) sorted = false;
    }
    CHECK(sorted);

    const VocabEntry * hello = r.vocab.find_id(8);
    CHECK(hello != nullptr && hello->text == "hello");
    CHECK(r.vocab.find_id(9999) == nullptr);
    const VocabEntry * found = r.vocab.find_text(" world");
    CHECK(found != nullptr && found->id == 9 && found->type == TokenType::Normal);
    CHECK(r.vocab.find_text("missing") == nullptr);
    CHECK(r.vocab.byte_token_id('A') == 1065);
    CHECK(r.vocab.byte_token_id(0xFF) == 1255u);
    CHECK(r.vocab.find_id(static_cast<uint32_t>(r.vocab.byte_token_id(0x00)))->text == "<0x00>");

    // Order independence + repeat determinism.
    std::vector<VocabEntry> reversed = synthetic_main_entries();
    std::reverse(reversed.begin(), reversed.end());
    VocabBuildResult r2 = build_vocabulary(reversed);
    CHECK(r2.ok());
    CHECK(r2.vocab.sha256() == r.vocab.sha256());
    CHECK(r2.vocab.canonical_json() == r.vocab.canonical_json());
    VocabBuildResult r3 = build_main();
    CHECK(r3.ok());
    CHECK(r3.vocab.sha256() == r.vocab.sha256());

    // Receipt verification and tamper detection.
    std::string reason;
    std::string detail;
    CHECK(verify_vocab_receipt(r.vocab, r.vocab.receipt(), &reason, &detail));
    CHECK(reason == "OK");
    CHECK(detail == "OK");

    VocabReceipt bad_sha = r.vocab.receipt();
    bad_sha.sha256[0] = (bad_sha.sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_vocab_receipt(r.vocab, bad_sha, &reason, &detail));
    CHECK(reason == "RED:tamper");
    CHECK(detail == "sha256");

    VocabReceipt bad_json = r.vocab.receipt();
    bad_json.canonical_json += " ";
    CHECK(!verify_vocab_receipt(r.vocab, bad_json, &reason, &detail));
    CHECK(reason == "RED:tamper");
    CHECK(detail == "canonical_json");

    VocabReceipt bad_count = r.vocab.receipt();
    bad_count.entry_count += 1u;
    CHECK(!verify_vocab_receipt(r.vocab, bad_count, &reason, &detail));
    CHECK(reason == "RED:tamper");
    CHECK(detail == "entry_count");

    // Modified vocabulary text yields a different canonical hash.
    std::vector<VocabEntry> tampered = synthetic_main_entries();
    for (auto & e : tampered) {
        if (e.id == 8) e.text = "hallo";
    }
    VocabBuildResult r_tampered = build_vocabulary(tampered);
    CHECK(r_tampered.ok());
    CHECK(r_tampered.vocab.sha256() != r.vocab.sha256());
    CHECK(!verify_vocab_receipt(r_tampered.vocab, r.vocab.receipt(), &reason, &detail));
    CHECK(reason == "RED:tamper");
    CHECK(detail == "sha256");

    Vocabulary invalid_vocab;
    CHECK(!invalid_vocab.valid());
    CHECK(invalid_vocab.empty());
    CHECK(invalid_vocab.size() == 0u);
    CHECK(invalid_vocab.sha256().empty());
    CHECK(!verify_vocab_receipt(invalid_vocab, r.vocab.receipt(), &reason, &detail));
    CHECK(reason == "RED:tamper");
    CHECK(detail == "invalid-vocab");

    Vocabulary copy = r.vocab;
    CHECK(copy.valid() && copy.sha256() == r.vocab.sha256());
    Vocabulary moved = std::move(copy);
    CHECK(moved.valid() && moved.sha256() == r.vocab.sha256());
}

// ---------------------------------------------------------------------------
// 2. Greedy longest match, ties, round-trip, byte fallback, utf8
// ---------------------------------------------------------------------------

void test_greedy_roundtrip_and_utf8() {
    std::printf("  [synthetic] greedy longest-match / round-trip / utf8 / byte fallback\n");
    VocabBuildResult br = build_main();
    CHECK(br.ok());
    const Vocabulary & vocab = br.vocab;
    const TokenizerConfig cfg;

    EncodeResult e = encode(vocab, "hello world", cfg);
    CHECK(e.ok() && e.reason == "OK");
    CHECK(same_tokens(e.tokens, {8u, 9u}));
    CHECK(e.consumed_bytes == 11u);
    DecodeResult d = decode(vocab, e.tokens, cfg);
    CHECK(d.ok() && d.text == "hello world");
    CHECK(d.bytes_written == 11u);

    e = encode(vocab, "abc", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {7u}), tokens_str(e.tokens)); // longest, not ab+c
    CHECK(decode(vocab, e.tokens, cfg).text == "abc");

    e = encode(vocab, "abd", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {5u, 4u}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, cfg).text == "abd");

    e = encode(vocab, "hello worldhello", cfg);
    CHECK(e.ok());
    CHECK(same_tokens(e.tokens, {8u, 9u, 8u}));
    CHECK(decode(vocab, e.tokens, cfg).text == "hello worldhello");

    // Unicode: é😀你好, longest match prefers "é😀" (id 15) over 10+11.
    e = encode(vocab, "\xC3\xA9\xF0\x9F\x98\x80\xE4\xBD\xA0\xE5\xA5\xBD", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {15u, 12u}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, cfg).text == "\xC3\xA9\xF0\x9F\x98\x80\xE4\xBD\xA0\xE5\xA5\xBD");

    // Empty input is a well-formed empty sequence.
    e = encode(vocab, "", cfg);
    CHECK(e.ok());
    CHECK(e.tokens.empty());
    CHECK(e.consumed_bytes == 0u);
    d = decode(vocab, {}, cfg);
    CHECK(d.ok() && d.text.empty() && d.bytes_written == 0u);

    // Arbitrary bytes + incomplete UTF-8 round-trip via byte fallback.
    std::string raw = "a";
    raw.push_back(static_cast<char>(0xE2));
    raw.push_back(static_cast<char>(0x82));
    raw.push_back(static_cast<char>(0xFF));
    raw.push_back(static_cast<char>(0x00));
    raw.push_back(static_cast<char>(0x80));
    raw += "hello";
    e = encode(vocab, raw, cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {1u, main_byte_id(0xE2), main_byte_id(0x82),
                                     main_byte_id(0xFF), main_byte_id(0x00),
                                     main_byte_id(0x80), 8u}),
              tokens_str(e.tokens));
    d = decode(vocab, e.tokens, cfg);
    CHECK(d.ok() && d.text == raw);
    CHECK(d.bytes_written == raw.size());

    // Every byte value round-trips through encode/decode.
    std::string all_bytes;
    for (uint32_t b = 0; b < 256u; ++b) all_bytes.push_back(static_cast<char>(b));
    e = encode(vocab, all_bytes, cfg);
    CHECK(e.ok());
    d = decode(vocab, e.tokens, cfg);
    CHECK(d.ok() && d.text == all_bytes);

    // Strict input UTF-8: incomplete -> Truncated, malformed -> UnknownUtf8.
    TokenizerConfig strict_in = cfg;
    strict_in.strict_utf8_input = true;
    std::string incomplete = "a";
    incomplete.push_back(static_cast<char>(0xE2));
    incomplete.push_back(static_cast<char>(0x82));
    e = encode(vocab, incomplete, strict_in);
    CHECK(e.status == TokenStatus::Truncated);
    CHECK(e.reason == "RED:truncated");
    CHECK(e.tokens.empty());
    std::string malformed = "a";
    malformed.push_back(static_cast<char>(0xFF));
    e = encode(vocab, malformed, strict_in);
    CHECK(e.status == TokenStatus::UnknownUtf8);
    CHECK(e.reason == "RED:unknown-utf8");
    CHECK(e.tokens.empty());
    e = encode(vocab, "hello \xC3\xA9", strict_in);
    CHECK(e.ok());

    // Decode is byte-preserving by default; strict output rejects bad UTF-8.
    d = decode(vocab, {1u, main_byte_id(0xE2), main_byte_id(0x82)}, cfg);
    CHECK(d.ok());
    CHECK(d.text == incomplete);
    TokenizerConfig strict_out = cfg;
    strict_out.strict_utf8_output = true;
    d = decode(vocab, {1u, main_byte_id(0xE2), main_byte_id(0x82)}, strict_out);
    CHECK(d.status == TokenStatus::Truncated);
    CHECK(d.reason == "RED:truncated");
    CHECK(d.text.empty());
    d = decode(vocab, {main_byte_id(0xFF)}, strict_out);
    CHECK(d.status == TokenStatus::UnknownUtf8);
    CHECK(d.reason == "RED:unknown-utf8");
    d = decode(vocab, {8u}, strict_out);
    CHECK(d.ok() && d.text == "hello");

    // Byte fallback disabled: unknown byte fails closed; normal match still works.
    TokenizerConfig no_bytes = cfg;
    no_bytes.byte_fallback = false;
    e = encode(vocab, "hello", no_bytes);
    CHECK(e.ok() && same_tokens(e.tokens, {8u}));
    std::string one_unknown;
    one_unknown.push_back(static_cast<char>(0x01));
    e = encode(vocab, one_unknown, no_bytes);
    CHECK(e.status == TokenStatus::UnknownToken);
    CHECK(e.reason == "RED:unknown-token");
    CHECK(e.tokens.empty());

    // Missing byte fallback token with fallback enabled -> typed rejection.
    std::vector<VocabEntry> small;
    small.push_back(mk(1, "a"));
    VocabBuildResult small_br = build_vocabulary(small);
    CHECK(small_br.ok());
    CHECK(!small_br.vocab.has_complete_byte_fallback());
    std::string a_ctrl = "a";
    a_ctrl.push_back(static_cast<char>(0x01));
    e = encode(small_br.vocab, a_ctrl, cfg);
    CHECK(e.status == TokenStatus::MissingByteFallback);
    CHECK(e.reason == "RED:missing-byte-fallback");
    CHECK(e.tokens.empty());
    e = encode(small_br.vocab, a_ctrl, no_bytes);
    CHECK(e.status == TokenStatus::UnknownToken);
    CHECK(e.reason == "RED:unknown-token");

    // Unused entries decode their stored text; byte entries decode raw bytes.
    d = decode(vocab, {31u, 30u, 20u}, cfg);
    CHECK(d.ok());
    CHECK(d.text == "unused_slot<|end|>");
}

// ---------------------------------------------------------------------------
// 3. Special-token parsing, isolation and duplicate-text tie-breaks
// ---------------------------------------------------------------------------

void test_special_tokens_and_ties() {
    std::printf("  [synthetic] special tokens / isolation / tie-break determinism\n");
    VocabBuildResult br = build_main();
    CHECK(br.ok());
    const Vocabulary & vocab = br.vocab;
    const TokenizerConfig cfg;

    EncodeResult e = encode(vocab, "hello<|end|> world<|s|>", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {8u, 20u, 9u, 21u}), tokens_str(e.tokens));
    DecodeResult d = decode(vocab, e.tokens, cfg);
    CHECK(d.ok() && d.text == "hello<|end|> world<|s|>");

    // Longest special wins: "<|end|>" (20) over "<|" (22).
    e = encode(vocab, "<|end|>", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {20u}), tokens_str(e.tokens));
    e = encode(vocab, "<|x", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {22u, 14u}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, cfg).text == "<|x");

    // Isolation: a normal token containing the special text must not span it.
    e = encode(vocab, "a<|s|>b", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {1u, 21u, 2u}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, cfg).text == "a<|s|>b");

    // With special parsing off, controls are ordinary bytes/text and the
    // literal normal token can match the whole string.
    TokenizerConfig no_special = cfg;
    no_special.parse_special_tokens = false;
    e = encode(vocab, "a<|s|>b", no_special);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {13u}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, no_special).text == "a<|s|>b");

    e = encode(vocab, "hello<|end|> world", no_special);
    CHECK(e.ok());
    bool has_control = false;
    for (uint32_t id : e.tokens) {
        if (id == 20u || id == 21u || id == 22u) has_control = true;
    }
    CHECK(!has_control);
    CHECK(decode(vocab, e.tokens, no_special).text == "hello<|end|> world");

    // Duplicate token text resolves deterministically to the lowest id.
    std::vector<VocabEntry> ties;
    ties.push_back(mk(60, "ab"));
    ties.push_back(mk(42, "ab"));
    ties.push_back(mk(50, "<|s|>", TokenType::Control));
    ties.push_back(mk(40, "<|s|>", TokenType::Control));
    VocabBuildResult tb = build_vocabulary(ties);
    CHECK(tb.ok());
    CHECK(tb.vocab.find_text("ab") != nullptr && tb.vocab.find_text("ab")->id == 42u);
    CHECK(tb.vocab.find_text("<|s|>") != nullptr && tb.vocab.find_text("<|s|>")->id == 40u);
    e = encode(tb.vocab, "ab", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {42u}), tokens_str(e.tokens));
    e = encode(tb.vocab, "<|s|>", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {40u}), tokens_str(e.tokens));
    EncodeResult again = encode(tb.vocab, "<|s|>", cfg);
    CHECK(again.ok() && again.tokens == e.tokens);
    CHECK(decode(tb.vocab, e.tokens, cfg).text == "<|s|>");

    // Control token push budget is enforced after a flushed normal span.
    TokenizerConfig tight = cfg;
    tight.max_tokens = 1u;
    e = encode(vocab, "hello<|end|>", tight);
    CHECK(e.status == TokenStatus::BudgetExceeded);
    CHECK(e.reason == "RED:budget-exceeded");
    CHECK(e.tokens.empty());
}

// ---------------------------------------------------------------------------
// 4. BPE merge-rank mode
// ---------------------------------------------------------------------------

void test_bpe_mode() {
    std::printf("  [synthetic] BPE merge-rank behavior / validation\n");
    VocabBuildResult br = build_vocabulary(synthetic_bpe_entries());
    CHECK(br.ok());
    const Vocabulary & vocab = br.vocab;
    const uint32_t ba = main_byte_id('a');
    const uint32_t bb = main_byte_id('b');
    const uint32_t bc = main_byte_id('c');
    CHECK(ba == 1097u && bb == 1098u && bc == 1099u);

    TokenizerConfig cfg;
    cfg.mode = CodecMode::BpeMergeRank;
    cfg.merges = {
        bm(ba, bb, 100u, 0u),
        bm(bb, bc, 101u, 1u),
        bm(100u, bc, 102u, 2u),
    };
    EncodeResult e = encode(vocab, "abc", cfg);
    CHECK_MSG(e.ok(), e.reason + ":" + e.detail);
    CHECK_MSG(same_tokens(e.tokens, {102u}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, cfg).text == "abc");

    // Lower rank wins: b+c (rank 0) before a+b (rank 1), so [a, bc].
    TokenizerConfig cfg_rev;
    cfg_rev.mode = CodecMode::BpeMergeRank;
    cfg_rev.merges = {
        bm(bb, bc, 101u, 0u),
        bm(ba, bb, 100u, 1u),
        bm(100u, bc, 102u, 2u),
    };
    e = encode(vocab, "abc", cfg_rev);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {ba, 101u}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, cfg_rev).text == "abc");

    // Equal rank: leftmost pair wins deterministically.
    TokenizerConfig cfg_tie;
    cfg_tie.mode = CodecMode::BpeMergeRank;
    cfg_tie.merges = {
        bm(ba, bb, 100u, 5u),
        bm(bb, bc, 101u, 5u),
    };
    e = encode(vocab, "abc", cfg_tie);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {100u, bc}), tokens_str(e.tokens));
    EncodeResult e2 = encode(vocab, "abc", cfg_tie);
    CHECK(e2.ok() && e2.tokens == e.tokens);
    CHECK(decode(vocab, e.tokens, cfg_tie).text == "abc");

    // Specials are isolated from BPE spans (no merge can cross them).
    e = encode(vocab, "ab<|s|>c", cfg);
    CHECK(e.ok());
    CHECK_MSG(same_tokens(e.tokens, {100u, 300u, bc}), tokens_str(e.tokens));
    CHECK(decode(vocab, e.tokens, cfg).text == "ab<|s|>c");

    // BPE round-trips unicode and incomplete bytes through byte seeds.
    TokenizerConfig cfg_plain;
    cfg_plain.mode = CodecMode::BpeMergeRank;
    std::string raw = "\xF0\x9F\x98\x80";
    raw.push_back(static_cast<char>(0xE2));
    raw.push_back(static_cast<char>(0x82));
    e = encode(vocab, raw, cfg_plain);
    CHECK(e.ok());
    CHECK(e.tokens.size() == 6u);
    CHECK(decode(vocab, e.tokens, cfg_plain).text == raw);

    // Merge validation failures.
    std::string reason;
    std::string detail;
    std::vector<BpeMerge> bad = {bm(999999u, bb, 100u, 0u)};
    CHECK(validate_bpe_merges(vocab, bad, 1048576u, &reason, &detail) ==
          TokenStatus::MalformedMerge);
    CHECK(reason == "RED:malformed-merge");
    TokenizerConfig bad_cfg = cfg;
    bad_cfg.merges = bad;
    e = encode(vocab, "abc", bad_cfg);
    CHECK(e.status == TokenStatus::MalformedMerge);
    CHECK(e.reason == "RED:malformed-merge");
    CHECK(e.tokens.empty());

    bad = {bm(ba, bb, 102u, 0u)}; // semantic text mismatch: "ab" != "abc"
    CHECK(validate_bpe_merges(vocab, bad, 1048576u, &reason, &detail) ==
          TokenStatus::MalformedMerge);
    CHECK(detail == "text-mismatch");
    bad_cfg.merges = bad;
    CHECK(encode(vocab, "abc", bad_cfg).status == TokenStatus::MalformedMerge);

    bad = {bm(ba, bb, 100u, 0u), bm(ba, bb, 100u, 2u)};
    CHECK(validate_bpe_merges(vocab, bad, 1048576u, &reason, &detail) ==
          TokenStatus::MalformedMerge);
    CHECK(detail == "duplicate-pair");

    bad = {bm(300u, bc, 100u, 0u)}; // control token cannot participate
    CHECK(validate_bpe_merges(vocab, bad, 1048576u, &reason, &detail) ==
          TokenStatus::MalformedMerge);
    CHECK(detail == "left-type");

    bad_cfg.merges = cfg.merges;
    bad_cfg.max_merges = 1u;
    e = encode(vocab, "abc", bad_cfg);
    CHECK(e.status == TokenStatus::Oversize);
    CHECK(e.reason == "RED:oversize");
    CHECK(e.tokens.empty());

    bad_cfg.max_merges = 0u;
    e = encode(vocab, "abc", bad_cfg);
    CHECK(e.status == TokenStatus::InvalidArgument);
    CHECK(e.reason == "RED:invalid-argument");

    CHECK(validate_bpe_merges(Vocabulary{}, {}, 1048576u, &reason, &detail) ==
          TokenStatus::EmptyVocab);
    CHECK(reason == "NODATA:empty-vocab");

    // Missing BPE base token errors.
    std::vector<VocabEntry> small;
    small.push_back(mk(1, "a"));
    VocabBuildResult small_br = build_vocabulary(small);
    CHECK(small_br.ok());
    TokenizerConfig plain;
    plain.mode = CodecMode::BpeMergeRank;
    e = encode(small_br.vocab, "a", plain);
    CHECK(e.ok() && same_tokens(e.tokens, {1u})); // single-byte normal seed
    e = encode(small_br.vocab, "az", plain);
    CHECK(e.status == TokenStatus::MissingByteFallback);
    CHECK(e.reason == "RED:missing-byte-fallback");
    plain.byte_fallback = false;
    e = encode(small_br.vocab, "az", plain);
    CHECK(e.status == TokenStatus::UnknownToken);
    CHECK(e.reason == "RED:unknown-token");
}

// ---------------------------------------------------------------------------
// 5. Malformed vocab / UTF-8 / limits / encode-decode errors
// ---------------------------------------------------------------------------

void test_errors_and_caps() {
    std::printf("  [synthetic] malformed / duplicate / utf8 / truncation / oversize caps\n");

    // Empty vocabulary -> typed NODATA.
    VocabBuildResult br = build_vocabulary({});
    CHECK(!br.ok());
    CHECK(br.status == TokenStatus::EmptyVocab);
    CHECK(br.reason == "NODATA:empty-vocab");
    CHECK(!br.vocab.valid());

    // Duplicate ids -> RED.
    br = build_vocabulary({mk(1, "a"), mk(1, "b")});
    CHECK(br.status == TokenStatus::DuplicateId);
    CHECK(br.reason == "RED:duplicate-id");
    CHECK(br.detail == "duplicate-id:1");
    CHECK(!br.vocab.valid());

    // Malformed token fields.
    br = build_vocabulary({mk(1, "")});
    CHECK(br.status == TokenStatus::MalformedToken);
    CHECK(br.reason == "RED:malformed-token");
    br = build_vocabulary({mk(1, "a", TokenType::Normal,
                              std::numeric_limits<float>::quiet_NaN())});
    CHECK(br.status == TokenStatus::MalformedToken);
    CHECK(br.detail == "score-not-finite");
    br = build_vocabulary({mk(1, "a", TokenType::Normal,
                              std::numeric_limits<float>::infinity())});
    CHECK(br.status == TokenStatus::MalformedToken);
    br = build_vocabulary({mk(1, "a", static_cast<TokenType>(99))});
    CHECK(br.status == TokenStatus::MalformedToken);
    CHECK(br.detail == "token-type");
    br = build_vocabulary({mk(1, "<0x0a>", TokenType::Byte)});
    CHECK(br.status == TokenStatus::MalformedToken);
    CHECK(br.detail == "byte-token-text");
    br = build_vocabulary({mk(1, "<0xGG>", TokenType::Byte)});
    CHECK(br.status == TokenStatus::MalformedToken);
    br = build_vocabulary({mk(1, "A", TokenType::Byte)});
    CHECK(br.status == TokenStatus::MalformedToken);
    // Empty unused token is permitted.
    br = build_vocabulary({mk(1, "", TokenType::Unused)});
    CHECK(br.ok());

    // Malformed / truncated UTF-8 in token text.
    std::string bad_utf8 = "\xFF";
    std::string trunc_utf8 = "\xE2\x82";
    br = build_vocabulary({mk(1, bad_utf8)});
    CHECK(br.status == TokenStatus::UnknownUtf8);
    CHECK(br.reason == "RED:unknown-utf8");
    br = build_vocabulary({mk(1, trunc_utf8)});
    CHECK(br.status == TokenStatus::Truncated);
    CHECK(br.reason == "RED:truncated");
    br = build_vocabulary({mk(1, "\x80", TokenType::Control)});
    CHECK(br.status == TokenStatus::UnknownUtf8);

    // Limit validation and oversize rejections.
    VocabLimits zero_limits;
    zero_limits.max_entries = 0u;
    std::string reason;
    CHECK(!validate_vocab_limits(zero_limits, &reason));
    CHECK(reason == "RED:invalid-argument");
    VocabLimits good_limits;
    CHECK(validate_vocab_limits(good_limits, &reason));
    CHECK(reason == "OK");
    VocabLimits huge_limits;
    huge_limits.max_entries = kHardMaxEntries + 1u;
    CHECK(!validate_vocab_limits(huge_limits, &reason));
    CHECK(reason == "RED:invalid-argument");

    br = build_vocabulary({mk(1, "a"), mk(2, "b")}, zero_limits);
    CHECK(br.status == TokenStatus::InvalidArgument);
    CHECK(br.reason == "RED:invalid-argument");
    VocabLimits small_limits;
    small_limits.max_entries = 1u;
    br = build_vocabulary({mk(1, "a"), mk(2, "b")}, small_limits);
    CHECK(br.status == TokenStatus::Oversize);
    CHECK(br.reason == "RED:oversize");
    CHECK(br.detail == "entry-count");
    VocabLimits token_len_limits;
    token_len_limits.max_token_bytes = 2u;
    br = build_vocabulary({mk(1, "abc")}, token_len_limits);
    CHECK(br.status == TokenStatus::Oversize);
    CHECK(br.detail == "token-text-length");
    VocabLimits total_limits;
    total_limits.max_total_bytes = 3u;
    br = build_vocabulary({mk(1, "ab"), mk(2, "cd")}, total_limits);
    CHECK(br.status == TokenStatus::Oversize);
    CHECK(br.detail == "total-text-bytes");

    // UTF-8 validator direct checks.
    std::string detail;
    CHECK(validate_utf8("hello", &detail) == TokenStatus::Ok);
    CHECK(detail == "OK");
    CHECK(validate_utf8("\xC3\xA9\xF0\x9F\x98\x80\xE4\xBD\xA0\xE5\xA5\xBD", &detail) ==
          TokenStatus::Ok);
    CHECK(validate_utf8(trunc_utf8, &detail) == TokenStatus::Truncated);
    CHECK(detail == "incomplete-utf8-sequence");
    CHECK(validate_utf8("\xE2\x28\xA1", &detail) == TokenStatus::UnknownUtf8);
    CHECK(validate_utf8("\xC0\xAF", &detail) == TokenStatus::UnknownUtf8); // overlong
    CHECK(validate_utf8("\xED\xA0\x80", &detail) == TokenStatus::UnknownUtf8); // surrogate
    CHECK(validate_utf8("\xF4\x90\x80\x80", &detail) == TokenStatus::UnknownUtf8); // >U+10FFFF
    CHECK(validate_utf8("\x80", &detail) == TokenStatus::UnknownUtf8); // stray continuation
    CHECK(validate_utf8("\xF0\x9F\x98", &detail) == TokenStatus::Truncated);

    // Encode / decode caps and invalid arguments.
    VocabBuildResult main_br = build_main();
    CHECK(main_br.ok());
    const Vocabulary & vocab = main_br.vocab;
    const TokenizerConfig cfg;

    EncodeResult e = encode(Vocabulary{}, "hello", cfg);
    CHECK(e.status == TokenStatus::EmptyVocab);
    CHECK(e.reason == "NODATA:empty-vocab");
    CHECK(e.tokens.empty());

    TokenizerConfig cap = cfg;
    cap.max_input_bytes = 3u;
    e = encode(vocab, "hello", cap);
    CHECK(e.status == TokenStatus::Oversize);
    CHECK(e.reason == "RED:oversize");
    CHECK(e.detail == "input-bytes");
    CHECK(e.tokens.empty());

    TokenizerConfig budget = cfg;
    budget.max_tokens = 1u;
    e = encode(vocab, "hello world", budget);
    CHECK(e.status == TokenStatus::BudgetExceeded);
    CHECK(e.reason == "RED:budget-exceeded");
    CHECK(e.tokens.empty());
    CHECK(e.consumed_bytes == 0u);

    TokenizerConfig bad_cfg = cfg;
    bad_cfg.max_tokens = 0u;
    e = encode(vocab, "hello", bad_cfg);
    CHECK(e.status == TokenStatus::InvalidArgument);
    CHECK(e.reason == "RED:invalid-argument");
    bad_cfg = cfg;
    bad_cfg.max_input_bytes = 0u;
    CHECK(encode(vocab, "hello", bad_cfg).status == TokenStatus::InvalidArgument);
    bad_cfg = cfg;
    bad_cfg.max_merges = 0u;
    CHECK(encode(vocab, "hello", bad_cfg).status == TokenStatus::InvalidArgument);
    bad_cfg = cfg;
    bad_cfg.mode = static_cast<CodecMode>(9);
    e = encode(vocab, "hello", bad_cfg);
    CHECK(e.status == TokenStatus::InvalidArgument);
    CHECK(e.detail == "mode");

    DecodeResult d = decode(Vocabulary{}, {8u}, cfg);
    CHECK(d.status == TokenStatus::EmptyVocab);
    CHECK(d.reason == "NODATA:empty-vocab");
    CHECK(d.text.empty());

    d = decode(vocab, {8u, 999999u}, cfg);
    CHECK(d.status == TokenStatus::InvalidTokenId);
    CHECK(d.reason == "RED:invalid-token-id");
    CHECK(d.text.empty());

    TokenizerConfig dec_cap = cfg;
    dec_cap.max_decode_tokens = 1u;
    d = decode(vocab, {8u, 8u}, dec_cap);
    CHECK(d.status == TokenStatus::Oversize);
    CHECK(d.reason == "RED:oversize");
    CHECK(d.detail == "decode-tokens");

    dec_cap = cfg;
    dec_cap.max_decode_bytes = 4u;
    d = decode(vocab, {8u}, dec_cap); // "hello" = 5 bytes
    CHECK(d.status == TokenStatus::Oversize);
    CHECK(d.reason == "RED:oversize");
    CHECK(d.detail == "decode-bytes");
    CHECK(d.text.empty());
    dec_cap.max_decode_bytes = 5u;
    d = decode(vocab, {8u}, dec_cap);
    CHECK(d.ok() && d.text == "hello");

    dec_cap = cfg;
    dec_cap.max_decode_tokens = 0u;
    d = decode(vocab, {8u}, dec_cap);
    CHECK(d.status == TokenStatus::InvalidArgument);
    CHECK(d.reason == "RED:invalid-argument");
    dec_cap = cfg;
    dec_cap.max_decode_bytes = 0u;
    CHECK(decode(vocab, {8u}, dec_cap).status == TokenStatus::InvalidArgument);

    // Status names/reasons are stable typed tokens.
    CHECK(std::string(token_status_name(TokenStatus::Ok)) == "OK");
    CHECK(std::string(token_status_reason(TokenStatus::Ok)) == "OK");
    CHECK(std::string(token_status_reason(TokenStatus::EmptyVocab)) ==
          "NODATA:empty-vocab");
    CHECK(std::string(token_status_reason(TokenStatus::DuplicateId)) ==
          "RED:duplicate-id");
    CHECK(std::string(token_status_reason(TokenStatus::Tamper)) == "RED:tamper");
    CHECK(std::string(token_type_name(TokenType::Normal)) == "normal");
    CHECK(std::string(token_type_name(TokenType::Control)) == "control");
    CHECK(std::string(token_type_name(TokenType::Unused)) == "unused");
    CHECK(std::string(token_type_name(TokenType::Byte)) == "byte");
    CHECK(token_type_valid(0) && token_type_valid(3) && !token_type_valid(4));
    CHECK(std::string(codec_mode_name(CodecMode::GreedyLongest)) == "greedy-longest");
    CHECK(std::string(codec_mode_name(CodecMode::BpeMergeRank)) == "bpe-merge-rank");

    // Decode round-trip of control text remains byte-exact.
    d = decode(vocab, {20u}, cfg);
    CHECK(d.ok() && d.text == "<|end|>" && d.bytes_written == 7u);
}

} // namespace

int main() {
    std::printf("test_token_codec (SYNTHETIC fixtures, classical CPU, no external tokenizer)\n");
    test_build_receipt_tamper();
    test_greedy_roundtrip_and_utf8();
    test_special_tokens_and_ties();
    test_bpe_mode();
    test_errors_and_caps();

    std::printf("test_token_codec: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
